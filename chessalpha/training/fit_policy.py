"""Policy/value optimizer over checked, game-disjoint native replay shards."""

import copy
import math
from pathlib import Path

import torch

from ..bindings import Runtime
from . import optimizer, settings
from .policy import SHAPES, PolicyValue, loss, rcas_loss, rgsc_loss
from .registry import digest


def buffers(variant, n, pin=False, *, extra=False, rcas=False, rgsc=False):
    c, h, w, a = SHAPES[variant]
    specs = [
        ((n, c, h, w), torch.float32),
        ((n, a), torch.uint8),
        ((n, a), torch.float32),
        ((n,), torch.float32),
        ((n,), torch.uint8),
    ]
    if extra:
        specs.append(((n, 4 if rgsc else 3), torch.float32))
    if rcas:
        if not extra or variant != "xiangqi":
            raise ValueError("RCAS requires Xiangqi replay targets")
        specs.extend([((n, 6), torch.float32), ((n, a), torch.uint8)])
    return tuple(torch.empty(shape, dtype=dtype, pin_memory=pin) for shape, dtype in specs)


def mirror_positions(variant, x, mask, pi, selected):
    """Reflect the same rows in all history planes and both endpoints of each move."""
    _, height, width, _ = SHAPES[variant]
    regular = (height * width) ** 2
    if variant == "chess":
        # Four history frames of 13 planes precede the four castling flags.
        # The e-file king's start square has no reflected castling equivalent.
        selected = selected & ~x[:, 52:56, 0, 0].bool().any(dim=1)

    def actions(t):
        moves = t[:, :regular].reshape(-1, height, width, height, width)
        reflected = moves.flip((2, 4)).flatten(1)
        if variant == "chess":
            # The 22 promotion file pairs reverse in order. Keep Q/R/B/N intact.
            promotions = t[:, regular:].reshape(-1, 22, 4).flip(1).flatten(1)
            reflected = torch.cat((reflected, promotions), dim=1)
        return torch.where(selected[:, None], reflected, t)

    planes = torch.where(selected[:, None, None, None], x.flip(-1), x)
    return planes, actions(mask), actions(pi)


def mirror_rcas(labels, replies, selected):
    """Mirror the two candidate moves and the reply in root coordinates."""
    actions = labels[:, :3].long()
    src, dst = actions // 90, actions % 90
    reflected = (src + 8 - 2 * (src % 9)) * 90 + dst + 8 - 2 * (dst % 9)
    ids = torch.where(selected[:, None] & (actions >= 0), reflected, actions)
    legal = replies.reshape(-1, 10, 9, 10, 9).flip((2, 4)).flatten(1)
    return torch.cat((ids, labels[:, 3:]), dim=1), torch.where(selected[:, None], legal, replies)


def train(
    directories,
    variant,
    checkpoint,
    *,
    initial=None,
    architecture=None,
    device="auto",
    train_gpu=0,
    train_gpus=1,
    epochs=1,
    batch=64,
    seed=42,
    lr=0.001,
    amp=False,
    mirror=False,
    save_every=100,
    save_epochs=1,
    keep_checkpoints=1,
    history_root=None,
    updates_per_round=0,
    replay_capacity=0,
    shuffle_rows=512,
    threads=2,
    warmup_steps=0,
    weight_decay=0.01,
    grad_clip=0.0,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_eps=1e-8,
    policy_weight=1.0,
    value_weight=1.0,
    q_ratio=0.0,
    tree_weight=0.25,
    rcas_aux_weight=.5,
    moves_weight=0.1,
    ema_decay=0.0,
    lr_decay=0.96,
    progress=lambda **e: None,
    stop=lambda: False,
):
    checkpoint = Path(checkpoint)
    target, devices = optimizer.placement(device, train_gpu, train_gpus)
    device = target.type
    if (
        min(epochs, batch, threads, shuffle_rows) < 1
        or min(save_every, save_epochs, updates_per_round, replay_capacity) < 0
        or not math.isfinite(lr)
        or lr <= 0
        or not 0 < lr_decay < math.inf
        or not 0 <= rcas_aux_weight < math.inf
        or not 0 <= tree_weight < math.inf
        or not 0 <= q_ratio <= 1
        or not 0 <= moves_weight < math.inf
        or not 0 <= ema_decay < 1
        or min(policy_weight, value_weight) < 0
        or not 0 < policy_weight + value_weight < math.inf
    ):
        raise ValueError("invalid training configuration")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    mixed = amp and device == "cuda"
    net = PolicyValue(variant, **(architecture or {}))
    config = {
        **optimizer.options(
            warmup_steps, weight_decay, grad_clip, adam_beta1, adam_beta2, adam_eps
        ),
        "updates_per_round": updates_per_round,
        "replay_capacity": replay_capacity,
        "shuffle_rows": shuffle_rows,
        "policy_weight": policy_weight,
        "value_weight": value_weight,
        "q_ratio": q_ratio,
        "tree_weight": tree_weight,
        "moves_weight": moves_weight,
        "ema_decay": ema_decay,
        "lr_decay": lr_decay,
        "variant": variant,
        "architecture": net.architecture,
        "encoding": 1,
        "seed": seed,
        "batch": batch,
        "lr": lr,
        "mixed": mixed,
        "mirror": mirror,
        "initial": digest(initial) if initial else None,
        "manifests": [digest(Path(d) / "manifest.json") for d in directories],
    }
    learn_rcas = net.rcas is not None and rcas_aux_weight > 0
    if net.rcas is not None:
        config["rcas_aux_weight"] = rcas_aux_weight
    if initial and not checkpoint.exists():
        weights = torch.load(initial, map_location="cpu", weights_only=True)
        # Upgrade whole absent extensions only. A partial head must still fail
        # the strict checkpoint check, as must a missing backbone tensor.
        for prefix in ("rcas", "rgsc"):
            if getattr(net, prefix) is not None and not any(k.startswith(prefix) for k in weights):
                weights.update({k: v for k, v in net.state_dict().items() if k.startswith(prefix)})
        net.load_state_dict(weights)
    net.to(target)
    forward = optimizer.parallel(net, devices)
    # Clipping the joint norm would let a large initial regret error shrink
    # the main network's updates even though its features are detached.
    clip_groups = [[p for k, p in net.named_parameters() if not k.startswith("rgsc.")]]
    if net.rgsc is not None:
        clip_groups.append(list(net.rgsc.parameters()))
    ema = copy.deepcopy(net).requires_grad_(False) if ema_decay else None
    optim = optimizer.adam(net, config)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, lr_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    epoch = steps = seen = valid = q_rows = 0
    running = 0.0
    cursor = None
    metrics = {}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["schema"] != 1 or not optimizer.compatible(
            state["config"],
            config,
            {
                **optimizer.options(0, 0.01, 0.0, 0.9, 0.999, 1e-8),
                "architecture": settings.architecture({}),
                "mirror": False,
                "updates_per_round": 0,
                "replay_capacity": 0,
                "shuffle_rows": 512,
                "policy_weight": 1.0,
                "value_weight": 1.0,
                "q_ratio": 0.0,
                "tree_weight": 0.25,
                "moves_weight": 0.1,
                "ema_decay": 0.0,
                "lr_decay": 0.96,
            },
        ):
            raise ValueError("policy checkpoint configuration or sample set changed")
        net.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        q_rows = state.get("q_rows", 0)
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], target)
        epoch, steps, cursor = state["epoch"], state["steps"], state["cursor"]
        seen, valid, running, metrics = (
            state["seen"],
            state["valid"],
            state["running"],
            state["metrics"],
        )
        del state
    if (not updates_per_round and epoch > epochs) or (
        updates_per_round and steps > updates_per_round
    ):
        raise ValueError("checkpoint exceeds target epoch")

    writer = optimizer.Checkpoints(
        checkpoint, keep_checkpoints, steps if checkpoint.exists() else None, history_root
    )

    def save(position):
        writer.save(
            {
                "schema": 1,
                "config": config,
                "model": net.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "q_rows": q_rows,
                "optimizer": optim.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "steps": steps,
                "cursor": position,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(target) if device == "cuda" else None,
                "seen": seen,
                "valid": valid,
                "running": running,
                "metrics": metrics,
            }
        )

    # Negative remaining distance identifies internal, value-only tree samples.
    tensors = buffers(variant, batch, device == "cuda", extra=True, rcas=learn_rcas, rgsc=net.rgsc is not None)
    regret_rows = metrics.get("rgsc_rows", 0) if seen else 0
    reply_rows = metrics.get("rcas_reply_rows", 0) if seen else 0
    reviewed_rows = metrics.get("rcas_reviewed_rows", 0) if seen else 0
    with Runtime() as runtime:
        while steps < updates_per_round if updates_per_round else epoch < epochs:
            if stop():
                if steps:
                    save(cursor)
                raise InterruptedError
            if [digest(Path(d) / "manifest.json") for d in directories] != config["manifests"]:
                raise ValueError("manifest replaced during training")
            with runtime.policy_dataset(
                directories,
                variant,
                seed=(seed + epoch) & 0xFFFFFFFF,
                cursor=cursor,
                capacity=replay_capacity,
                shuffle_rows=shuffle_rows,
            ) as source:
                net.train()
                while n := source.read_into(*tensors):
                    internal = tensors[5][:n, 2] < 0
                    learn_q = (internal & (tree_weight > 0)) | (~internal & (q_ratio > 0))
                    searched = int(((tensors[5][:n, 0].abs() <= 1) & learn_q).sum())
                    if not (policy_weight and not internal.all()) and not (
                        value_weight and (searched or tensors[4][:n].any())
                    ):
                        if stop():
                            save(source.cursor())
                            raise InterruptedError
                        continue
                    x, mask, pi, z, known, extra, *aux = (t[:n].to(target, non_blocking=True) for t in tensors)
                    if mirror:
                        # The checkpoint already saves the RNG for this device.
                        selected = torch.rand(n, device=target) < 0.5
                        x, mask, pi = mirror_positions(variant, x, mask, pi, selected)
                        if learn_rcas:
                            aux = mirror_rcas(*aux, selected)
                    rate = optimizer.learning_rate(optim, config, steps)
                    optim.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, enabled=mixed):
                        outputs = forward(x)
                    outputs = tuple(t.float() for t in outputs)
                    if net.rgsc is not None:
                        outputs, prediction = outputs[:-1], outputs[-1]
                        count = int((tensors[5][:n, 3] >= 0).sum())
                    error = loss(
                        outputs[:-1] if net.rcas is not None else outputs,
                        mask,
                        pi,
                        z,
                        known,
                        policy_weight=policy_weight,
                        value_weight=value_weight,
                        extra=extra[:, :3],
                        q_ratio=q_ratio,
                        tree_weight=tree_weight,
                        moves_weight=moves_weight,
                    )
                    if learn_rcas:
                        error = error + rcas_aux_weight * rcas_loss(outputs[-1], outputs[0], *aux)
                    if net.rgsc is not None and count:
                        mse, ranking = rgsc_loss(prediction, extra[:, 3])
                        error = error + mse + ranking
                    number = error.item()
                    if not math.isfinite(number):
                        raise ValueError("non-finite policy loss")
                    scaler.scale(error).backward()
                    if grad_clip:
                        scaler.unscale_(optim)
                        for params in clip_groups:
                            torch.nn.utils.clip_grad_norm_(params, grad_clip)
                    old_scale = scaler.get_scale()
                    scaler.step(optim)
                    scaler.update()
                    if mixed and scaler.get_scale() < old_scale:
                        # A skipped AMP step must not consume the requested update budget.
                        if stop():
                            save(source.cursor())
                            raise InterruptedError
                        continue
                    steps += 1
                    if net.rgsc is not None:
                        regret_rows += count
                        if count >= 2:
                            labels = tensors[5][:n, 3]
                            labels = labels[labels >= 0]
                            if labels.max() > labels.min():
                                net.rgsc.updates.add_(1)
                    if learn_rcas:
                        reviewed = int((tensors[6][:n, 4] > 0).sum())
                        reviewed_rows += reviewed
                        reply_rows += int((tensors[6][:n, 2] >= 0).sum())
                        if reviewed:
                            net.rcas_updates.add_(1)
                            net.rcas_reviewed.add_(reviewed)
                    if ema is not None:
                        # Limit the influence of initial random weights on short rounds.
                        decay = min(ema_decay, (1 + steps) / (10 + steps))
                        with torch.no_grad():
                            for avg, live in zip(ema.state_dict().values(), net.state_dict().values()):
                                if avg.is_floating_point():
                                    avg.lerp_(live, 1 - decay)
                                else:
                                    avg.copy_(live)
                    q_rows += searched
                    seen += n
                    valid += int(tensors[4][:n].sum())
                    running += n * number
                    metrics = {
                        "epoch": epoch + 1,
                        "loss": running / seen,
                        "steps": steps,
                        "lr": rate,
                        "update_target": updates_per_round,
                        "seen": seen,
                        "value_rows": valid,
                        "q_rows": q_rows,
                        "device": device,
                        "train_devices": devices,
                        "amp": mixed,
                    }
                    if learn_rcas:
                        metrics.update(rcas_reply_rows=reply_rows, rcas_reviewed_rows=reviewed_rows,
                                       rcas_updates=int(net.rcas_updates))
                    if net.rgsc is not None:
                        metrics.update(rgsc_rows=regret_rows, rgsc_updates=int(net.rgsc.updates),
                                       rgsc_mse=mse.item() if count else None,
                                       rgsc_rank_loss=ranking.item() if count else None)
                    progress(**metrics)
                    halt = stop()
                    complete = steps == updates_per_round
                    if halt or complete or (save_every and steps % save_every == 0):
                        save(source.cursor())
                    if halt:
                        raise InterruptedError
                    if complete:
                        return (ema if ema is not None else net).cpu().eval(), metrics
            if not seen:
                if policy_weight == 0:
                    raise ValueError("仅训练价值时需要有胜负或和棋标签的局面")
                raise ValueError("empty policy dataset or no successful updates")
            if steps >= warmup_steps:
                scheduler.step()
            epoch += 1
            seen = valid = q_rows = reply_rows = reviewed_rows = 0
            running = 0.0
            cursor = None
            if (not updates_per_round and epoch == epochs) or (
                save_epochs and epoch % save_epochs == 0
            ):
                save(None)
    return (ema if ema is not None else net).cpu().eval(), metrics
