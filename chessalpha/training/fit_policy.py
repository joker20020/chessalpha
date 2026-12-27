"""Policy/value optimizer over checked, game-disjoint native replay shards."""

import math
from pathlib import Path

import torch

from ..bindings import Runtime
from .data import atomic_output
from .policy import SHAPES, PolicyValue, loss
from .registry import digest


def buffers(variant, n, pin=False):
    c, h, w, a = SHAPES[variant]
    return tuple(
        torch.empty(shape, dtype=dtype, pin_memory=pin)
        for shape, dtype in (
            ((n, c, h, w), torch.float32),
            ((n, a), torch.uint8),
            ((n, a), torch.float32),
            ((n,), torch.float32),
            ((n,), torch.uint8),
        )
    )


def train(
    directories,
    variant,
    checkpoint,
    *,
    initial=None,
    device="auto",
    epochs=1,
    batch=64,
    seed=42,
    lr=0.001,
    amp=False,
    save_every=100,
    progress=lambda **e: None,
    stop=lambda: False,
):
    checkpoint = Path(checkpoint)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("CUDA unavailable")
    if min(epochs, batch, save_every) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("invalid training configuration")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    mixed = amp and device == "cuda"
    config = {
        "variant": variant,
        "encoding": 1,
        "seed": seed,
        "batch": batch,
        "lr": lr,
        "mixed": mixed,
        "initial": digest(initial) if initial else None,
        "manifests": [digest(Path(d) / "manifest.json") for d in directories],
    }
    net = PolicyValue(variant)
    if initial and not checkpoint.exists():
        net.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    net.to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, 0.96)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    epoch = steps = seen = valid = 0
    running = 0.0
    cursor = None
    metrics = {}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["schema"] != 1 or state["config"] != config:
            raise ValueError("policy checkpoint configuration or sample set changed")
        net.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        epoch, steps, cursor = state["epoch"], state["steps"], state["cursor"]
        seen, valid, running, metrics = (
            state["seen"],
            state["valid"],
            state["running"],
            state["metrics"],
        )
        del state
    if epoch > epochs:
        raise ValueError("checkpoint exceeds target epoch")

    def save(position):
        with atomic_output(checkpoint) as tmp:
            torch.save(
                {
                    "schema": 1,
                    "config": config,
                    "model": net.state_dict(),
                    "optimizer": optim.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "steps": steps,
                    "cursor": position,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "seen": seen,
                    "valid": valid,
                    "running": running,
                    "metrics": metrics,
                },
                tmp,
            )

    tensors = buffers(variant, batch, device == "cuda")
    with Runtime() as runtime:
        while epoch < epochs:
            if stop():
                raise InterruptedError
            if [digest(Path(d) / "manifest.json") for d in directories] != config["manifests"]:
                raise ValueError("manifest replaced during training")
            with runtime.policy_dataset(
                directories, variant, seed=(seed + epoch) & 0xFFFFFFFF, cursor=cursor
            ) as source:
                net.train()
                while n := source.read_into(*tensors):
                    x, mask, pi, z, known = (t[:n].to(device) for t in tensors)
                    optim.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, enabled=mixed):
                        logits, pred = net(x)
                    error = loss((logits.float(), pred.float()), mask, pi, z, known)
                    number = error.item()
                    if not math.isfinite(number):
                        raise ValueError("non-finite policy loss")
                    scaler.scale(error).backward()
                    scaler.step(optim)
                    scaler.update()
                    steps += 1
                    seen += n
                    valid += int(known.sum().item())
                    running += n * number
                    metrics = {
                        "epoch": epoch + 1,
                        "loss": running / seen,
                        "steps": steps,
                        "seen": seen,
                        "value_rows": valid,
                        "device": device,
                        "amp": mixed,
                    }
                    progress(**metrics)
                    halt = stop()
                    if halt or steps % save_every == 0:
                        save(source.cursor())
                    if halt:
                        raise InterruptedError
            if not seen:
                raise ValueError("empty policy dataset")
            scheduler.step()
            epoch += 1
            seen = valid = 0
            running = 0.0
            cursor = None
            save(None)
    return net.cpu().eval(), metrics
