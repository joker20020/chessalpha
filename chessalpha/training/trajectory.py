"""On-policy updates for single trajectories and batched stone search targets."""
import json
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

from ..bindings import Runtime
from . import optimizer, paired, policy, registry, settings
from .data import atomic_output


@torch.no_grad()
def network(variant, *, initial=None, **shape):
    """Preserve pretrained features and complete the supervised heads before training."""
    old = policy.load_weights(variant, initial) if initial else None
    if old is not None:
        need_regret = shape.get("rgsc_heads") and old.rgsc is None
        shape = old.architecture.copy()
        if need_regret:
            shape["rgsc_heads"] = True
        if not need_regret and old.outcomes is not None and (variant != "xiangqi" or old.rcas is not None):
            return old
    shape.update(full_heads=True, rcas_heads=variant == "xiangqi")
    net = policy.PolicyValue(variant, **shape)
    if old is None:
        return net
    weights = old.state_dict()
    if not old.wdl:
        # The old tanh(x) is exactly the conditional W-L given no draw.
        for name in ("value.5.weight", "value.5.bias"):
            w = weights[name]
            weights[name] = torch.cat((w, torch.zeros_like(w), -w))
        weights["value.5.bias"][1] = -4.
        if old.action_wdl is not None:
            weights["action_wdl.adjustment"][0] = -1.
    if old.remaining is not None and old.outcomes is None:
        # ReLU(t) - ReLU(-t) = t, preserving the old positive prediction exactly.
        for name in ("remaining.2.weight", "remaining.2.bias"):
            w = weights.pop(name)
            dest = net.state_dict()[name]
            dest[:1].copy_(w)
            dest[1:2].copy_(-w)
        net.remaining[4].weight.zero_()
        net.remaining[4].weight[0, :2] = torch.tensor([1., -1.])
        net.remaining[4].bias.zero_()
    if old.action_wdl is not None and old.outcomes is None:
        # Begin with zero correction to an older paired model's logits.
        for head in net.outcomes.classes:
            head.qk.weight.chunk(2)[0].zero_()
            head.qk.bias.chunk(2)[0].zero_()
            if head.promotions is not None:
                head.promotions.bias.zero_()
    state = net.state_dict()
    state.update(weights)
    net.load_state_dict(state)
    return net


def training_optimizer(net, lr):
    # The first four RCAS channels have no review labels here. Do not decay them.
    groups = [{"params": [p for k, p in net.named_parameters()
                           if not k.startswith(("rcas.", "action_wdl."))]}]
    if net.rcas is not None:
        groups.append({"params": net.rcas.parameters(), "weight_decay": 0.})
    if net.action_wdl is not None:
        net.action_wdl.requires_grad_(False)
    return torch.optim.AdamW(groups, lr=lr)


def inputs(net, obs):
    # Do not materialize action WDL for every encoding during self-play.
    h = net.body(obs)
    return net.policy(h), h


def pack(ids):
    indices = pad_sequence(ids, batch_first=True, padding_value=-1)
    return indices.clamp_min(0), indices >= 0


@torch.no_grad()
def collect(net, games, limit, generator, *, check_wins=False, stop=lambda: False, progress=None,
            state=None):
    """One frozen behaviour distribution, one forward per live position."""
    net.eval()
    variant = net.variant
    if state is None:
        state = {}
    if not state:
        state.update(histories=[[] for _ in range(games)], traces=[[] for _ in range(games)],
                     active=list(range(games)), calls=0, batches=0, proofs=0, checked=0, ply=0)
    histories, traces, active = state["histories"], state["traces"], state["active"]
    calls, batches = state["calls"], state["batches"]
    proofs, checked = state["proofs"], state["checked"]
    with Runtime() as rt, ExitStack() as stack:
        boards = [stack.enter_context(rt.game(variant, moves=moves)) for moves in traces]
        device = next(net.parameters()).device
        for ply in range(state["ply"], limit):
            if progress and ply % 32 == 0:
                progress(games=games-len(active), requests=calls, proofs=proofs, ply=ply)
            if stop():
                state.update(active=active, calls=calls, batches=batches, proofs=proofs,
                             checked=checked, ply=ply)
                if progress:
                    progress(games=games-len(active), requests=calls, proofs=proofs, ply=ply)
                raise InterruptedError
            obs = torch.empty(len(active), *policy.SHAPES[variant][:3])
            moves, ids, live = [], [], []
            for i in active:
                if check_wins:
                    legal, wins = boards[i].encode_into(obs[len(live)], check_wins=True)
                    checked += len(legal)
                    if wins:
                        # An immediate win attains the maximum possible payoff.
                        # No network call or counterfactual estimate is needed.
                        moves_here = list(legal)
                        label = torch.tensor([float(m in wins)/len(wins) for m in moves_here])
                        a = int(torch.multinomial(label, 1, generator=generator))
                        name = moves_here[a]
                        boards[i].play(name)
                        histories[i].append((obs[len(live)].clone(), torch.tensor(list(legal.values())),
                                             label, a, True))
                        traces[i].append(name)
                        proofs += 1
                        continue
                else:
                    legal = boards[i].encode_into(obs[len(live)])
                if legal:
                    live.append(i)
                    moves.append(list(legal))
                    ids.append(torch.tensor(list(legal.values()), dtype=torch.long))
            if not live:
                break
            active = live
            obs = obs[:len(live)]
            indices, mask = pack(ids)
            logits, _ = inputs(net, obs.to(device))
            probs = logits.gather(1, indices.to(device)).cpu().masked_fill(~mask, -torch.inf).softmax(1)
            chosen = torch.multinomial(probs, 1, generator=generator).flatten().tolist()
            calls += len(live)
            batches += 1
            for j, (i, a) in enumerate(zip(live, chosen)):
                name = moves[j][a]
                boards[i].play(name)
                histories[i].append((obs[j], ids[j], probs[j, :len(ids[j])], a, False))
                traces[i].append(name)
        finished = [g.snapshot() for g in boards]

    rows, records = [], []
    for game, moves, end in zip(histories, traces, finished):
        result = end["result"]
        records.append(dict(moves=moves, result=result,
                            reason=end["reason"] if result != "*" else "truncated"))
        if result == "*":
            continue
        z = {"1-0": 1., "0-1": -1., "1/2-1/2": 0.}[result]
        for ply, sample in enumerate(game):
            rows.append((*sample, z if ply % 2 == 0 else -z, len(game)-ply))
    return rows, records, dict(requests=calls, batches=batches, rows=len(rows), proofs=proofs,
                               checked=checked,
                               decisive_rows=sum(r[-2] != 0 for r in rows),
                               results=dict(Counter(r["result"] for r in records)))


def batch(rows):
    obs, ids, probabilities, actions, proof, z, remaining = zip(*rows)
    indices, legal = pack(ids)
    return (torch.stack(obs), indices, legal, pad_sequence(probabilities, batch_first=True),
            torch.tensor(actions), torch.tensor(proof), torch.tensor(z), torch.tensor(remaining))


def response_targets(rows, indices, actions):
    """Reorient the opponent's next legal set to the original Xiangqi player."""
    labels = torch.zeros(len(indices), 6)
    labels[:, :2] = actions[:, None]
    labels[:, 2] = -1
    legal = torch.zeros(len(indices), 8100, dtype=torch.bool)
    for j, i in enumerate(indices):
        if rows[i][-1] == 1:
            continue
        following = rows[i+1]
        ids = following[1]
        src, dst = ids // 90, ids % 90
        # The native encoder mirrors ranks only when the player changes.
        replies = (src + 81 - 18*(src//9))*90 + dst + 81 - 18*(dst//9)
        legal[j, replies] = True
        labels[j, 2] = replies[following[3]]
    return labels, legal


def update(net, optimizer, rows, args, rng, *, stop=lambda: False, progress=None, state=None):
    device = next(net.parameters()).device
    net.train()
    if state is None:
        state = {}
    if not state:
        state.update(order=torch.randperm(len(rows), generator=rng).tolist(), seen=0, sums={})
    stats = Counter(state["sums"])
    order = state["order"]
    for k in range(state["seen"], len(rows), args.batch):
        if stop():
            raise InterruptedError
        indices = order[k:k+args.batch]
        search = getattr(args, "search", False)
        x, ids, mask, p, played, proof, z, remaining = batch([rows[i][:7] for i in indices])
        target = p if search else paired.trajectory_target(p, played, z.masked_fill(proof, 0.), step=args.step)
        stats["informative_rows"] += int(((mask.sum(1) > 1) & (z != 0)).sum())
        logits, value, moves_left, outcomes, *rcas = net(x.to(device))
        played_ids = ids.gather(1, played[:, None]).flatten()
        outputs = logits.gather(1, ids.to(device)), value, moves_left
        # Only the played action receives a realized outcome. Never label unplayed alternatives.
        selected = outcomes[torch.arange(len(x), device=device), played_ids.to(device)]
        action_ce = torch.nn.functional.cross_entropy(selected, (1-z).long().to(device))
        extra = torch.stack((torch.full_like(z, 2.), torch.full_like(z, -1.), remaining), dim=1)
        loss = policy.loss(outputs, mask.to(device), target.to(device), z.to(device),
                           torch.ones_like(z, dtype=torch.bool, device=device),
                           extra=extra.to(device), moves_weight=.1) + action_ce
        stats["action_ce"] += action_ce.item()*len(x)
        if net.rcas is not None:
            labels, legal = response_targets(rows, indices, played_ids)
            response = policy.rcas_loss(rcas[0], logits, labels.to(device), legal.to(device))
            loss = loss + .1 * response
            stats["rcas_reply_rows"] += int((labels[:, 2] >= 0).sum())
            stats["rcas_reviewed_rows"] = 0
        if getattr(args, "rgsc", False):
            regrets = torch.tensor([rows[i][7] for i in indices], device=device)
            mse, ranking = policy.rgsc_loss(rcas[-1], regrets)
            loss = loss + mse + ranking
            stats.update(rgsc_rows=len(indices))
            stats["rgsc_mse"] = mse.item()
            if len(indices) > 1 and regrets.max() > regrets.min():
                net.rgsc.updates.add_(1)
            stats["rgsc_updates"] = int(net.rgsc.updates)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        stats["loss"] += loss.item()*len(x)
        stats["steps"] += 1
        stats["policy_mass"] += float((target-p).abs().sum())/2
        state.update(seen=k+len(x), sums=dict(stats))
        if progress:
            progress(steps=stats["steps"], seen=k+len(x), loss=stats["loss"]/(k+len(x)))
    stats["loss"] /= len(rows)
    stats["action_ce"] /= len(rows)
    return dict(stats)


def go_examples(record, stop):
    """Replay the prefix before encoding each expert decision, including superko history."""
    from ..bindings.stones import RULES, StoneGame

    if (record["variant"] != "go" or record["rules"] != RULES["go"] or record["start"] != "startpos"
            or record["komi"] != 7.5 or record["split"] != "train"):
        raise ValueError("围棋棋谱规则或训练集划分不匹配")
    game = StoneGame("go")
    z = {"1-0": 1., "0-1": -1.}[record["result"]]
    moves = record["moves"]
    for ply, move in enumerate(moves):
        if stop():
            raise InterruptedError
        planes = torch.empty(6, 19, 19, dtype=torch.float32)
        actions = game.encode_into(planes)
        played = list(actions).index(move)
        ids = torch.tensor(list(actions.values()), dtype=torch.long)
        target = torch.zeros(len(ids))
        target[played] = 1.
        game.play(move)
        yield (planes, ids, target, played, False, z, len(moves)-ply)
        z = -z


def pretrain_epoch(home, net, opt, cfg, args, rng, number, progress, stop, cursor):
    from . import corpus

    start = time.perf_counter() - cursor.get("fit_s", 0.)
    folder = corpus.locate(home, cfg["dataset"])
    info = corpus.verify(folder)
    if cursor.setdefault("dataset_hash", info["sha256"]) != info["sha256"]:
        raise ValueError("围棋训练集已变更，无法恢复原任务")
    entries = [g for g in registry.read(folder/"manifest.json")["games"] if g["split"] == "train"]
    if not entries:
        raise ValueError("围棋训练集为空")
    if "order" not in cursor:
        cursor["order"] = torch.randperm(len(entries), generator=rng).tolist()[:cfg["limit"] or None]
    order = cursor["order"]
    total = sum(entries[i]["rows"] for i in order)
    progress(phase="train", epoch=number, epochs=cfg["epochs"], target=len(order),
             replay_rows=total, dataset=info["id"], dataset_name=info["name"])
    sums, results = Counter(cursor.get("sums", {})), Counter(cursor.get("results", {}))

    def report_batch(steps, seen, loss):
        seen_total = sums["rows"] + seen
        cursor["fit_s"] = time.perf_counter()-start
        progress(steps=sums["steps"]+steps, rows=seen_total, seen=seen_total,
                 loss=(sums["loss"]+loss*seen)/seen_total, fit_s=cursor["fit_s"])

    # Regenerate only this group from immutable game offsets. The saved
    # permutation and batch cursor skip every update already committed.
    with (folder/"games.jsonl").open("rb") as stream:
        for k in range(cursor.get("offset", 0), len(order), 8):
            rows, outcomes = [], []
            for i in order[k:k+8]:
                entry = entries[i]
                stream.seek(entry["offset"])
                record = json.loads(stream.read(entry["bytes"]))
                rows.extend(go_examples(record, stop))
                outcomes.append(record["result"])
            part = update(net, opt, rows, args, rng, stop=stop, progress=report_batch,
                          state=cursor.setdefault("update", {}))
            results.update(outcomes)
            sums.update(rows=len(rows), steps=part["steps"], informative_rows=part["informative_rows"],
                        loss=part["loss"]*len(rows), action_ce=part["action_ce"]*len(rows))
            cursor.pop("update")
            cursor.update(offset=k+len(outcomes), sums=dict(sums), results=dict(results),
                          fit_s=time.perf_counter()-start)
            progress(games=sum(results.values()), results=dict(results))
    return dict(sums, round=number, games=sum(results.values()), results=dict(results),
                seen=sums["rows"], loss=sums["loss"]/sums["rows"],
                action_ce=sums["action_ce"]/sums["rows"], fit_s=cursor["fit_s"])


def selfplay_round(net, opt, cfg, args, rng, number, pool, progress, stop, cursor):
    if "stats" not in cursor:
        start = time.perf_counter()
        generation = cursor.setdefault("generation", {})
        try:
            if args.search:
                from . import stone_play
                rows, games, stats = stone_play.collect(net, cfg, number, pool, stop, progress,
                                                       state=generation)
            else:
                rows, games, stats = collect(net, cfg["games"], cfg["plies"], rng,
                                             check_wins=cfg["check_wins"], stop=stop,
                                             progress=progress, state=generation)
        finally:
            cursor["collect_s"] = cursor.get("collect_s", 0.) + time.perf_counter()-start
        stats.update(round=number, games=len(games), collect_s=cursor["collect_s"],
                     truncated_rate=stats["results"].get("*", 0)/len(games))
        progress(**stats)
        if not rows:
            raise ValueError("本轮对局全部截断，请增加每局半回合上限后新建任务")
        cursor.pop("generation")
        cursor.update(stats=stats, rows=rows)
        del generation, games
    stats, rows = cursor["stats"], cursor["rows"]
    progress(phase="train", update_target=(len(rows)+args.batch-1)//args.batch)
    start = time.perf_counter()
    try:
        stats.update(update(net, opt, rows, args, rng, stop=stop, progress=progress,
                            state=cursor.setdefault("update", {})))
    finally:
        cursor["fit_s"] = cursor.get("fit_s", 0.) + time.perf_counter()-start
    stats.update(fit_s=cursor["fit_s"], seen=len(rows))
    return stats


def run_job(home, job, cfg, progress, stop):
    """Continue the current training phase and publish only the final candidate."""
    count = cfg["rounds"]
    key = f"{job.name}-{count}"
    destination = registry.version_dir(home, key)

    def journal(stats):
        number = stats["round"]
        registry.write(job/str(number)/"result.json",
                       dict(stats, candidate=key if number == count else None, eval_skipped=True))

    if destination.exists():
        info = registry.verify(home, key, "policy")
        journal(info["metrics"])
        progress(**info["metrics"], candidate=key, candidate_id=info["id"], eval_skipped=True)
        return
    torch.set_num_threads(cfg["train_threads"])
    device, devices = optimizer.placement(cfg["device"], 0, 1)
    torch.manual_seed(cfg["seed"])
    rng = torch.Generator().manual_seed(cfg["seed"]+1)
    initial = cfg["baseline"]["policy"]
    if initial:
        registry.verify(home, initial, "policy")
    path = registry.version_dir(home, initial)/"weights.pt" if initial else None
    net = network(home.name, initial=path, **settings.architecture(cfg)).to(device)
    opt = training_optimizer(net, cfg["lr"])
    search = cfg["kind"] == "rounds"
    supervised = cfg["kind"] == "policy"
    args = SimpleNamespace(batch=cfg["batch"], step=cfg["trajectory_step"], search=search or supervised,
                           rgsc=search and cfg["rgsc"])
    stones = home.name in ("go", "gomoku")
    legacy = job/"trajectory.pt"
    signature = registry.digest(job/"config.json")
    checkpoint = max((p for p in job.glob("*/train.pt") if p.parent.name.isdecimal()),
                     key=lambda p: int(p.parent.name), default=legacy)
    pool, cursor, status = {}, {}, {}
    completed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if checkpoint != legacy:
            if state.get("config") != signature or state.get("round") != int(checkpoint.parent.name):
                raise ValueError("训练检查点和任务配置不匹配")
            cursor, status = state["cursor"], state["status"]
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        completed = state["round"] - int(not state.get("finished", True))
        pool = state.get("regret_pool", {})
        if state.get("metrics"):
            stats = state["metrics"]
            if completed < count:
                journal(stats)
        del state

    if stop():
        raise InterruptedError
    for number in range(completed+1, count+1):
        if stones:
            target = job/str(number)/"train.pt"
            writer = optimizer.Checkpoints(target, cfg["keep_checkpoints"],
                                           status.get("steps") if target == checkpoint else None, job)

        def save(metrics=None):
            writer.save(dict(schema=1, config=signature, round=number, finished=metrics is not None,
                             model=net.state_dict(), optimizer=opt.state_dict(), rng=rng.get_state(),
                             torch_rng=torch.get_rng_state(), regret_pool=pool, metrics=metrics,
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                             steps=status["steps"], seen=status["seen"], status=status, cursor=cursor))

        def report(**data):
            status.update(data)
            progress(**data)
            if (stones and data.get("steps") and cfg["save_every"]
                    and data["steps"] % cfg["save_every"] == 0):
                save()

        if not cursor:
            status = dict(phase="train" if supervised else "generate", round=number, games=0, rows=0,
                          requests=0, proofs=0, ply=0, target=cfg["games"], seen=0, steps=0, loss=None,
                          lr=cfg["lr"], update_target=0, informative_rows=0, results={}, truncated_rate=None,
                          action_ce=None, rcas_reply_rows=None, eval_skipped=False)
        status.update(device=device.type, train_devices=devices)
        progress(**status)
        try:
            if stop():
                raise InterruptedError
            if supervised:
                stats = pretrain_epoch(home, net, opt, cfg, args, rng, number, report, stop, cursor)
            else:
                stats = selfplay_round(net, opt, cfg, args, rng, number, pool, report, stop, cursor)
        except InterruptedError:
            if stones:
                save()
            raise
        cursor = {}
        status.update(stats)
        progress(**stats)
        halt = stop()
        if stones:
            if halt or number == count or (cfg["save_epochs"] and number % cfg["save_epochs"] == 0):
                save(stats)
        elif number < count:
            with atomic_output(legacy) as tmp:
                torch.save(dict(round=number, model=net.state_dict(), optimizer=opt.state_dict(),
                                rng=rng.get_state(), metrics=stats, regret_pool=pool), tmp)
        if halt:
            raise InterruptedError
        if number < count:
            journal(stats)

    progress(phase="export")
    if stop():
        raise InterruptedError
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        folder = Path(tmp)
        net.cpu().eval()
        torch.save(net.state_dict(), folder/"weights.pt")
        checked = policy.export(net, folder/"model.onnx")
        if stop():
            raise InterruptedError
        method = cfg["algorithm"] if search else ("supervised" if supervised else "trajectory")
        info = dict(key=key, variant=home.name, kind="policy", training_method="rgsc" if args.rgsc else method,
                    algorithm=cfg["algorithm"] if search else None,
                    id=checked["policy_id"], validation=checked, created=time.time(),
                    metrics=stats, parent=cfg["baseline"], architecture=net.architecture,
                    sha256={k: registry.digest(folder/k) for k in registry.FILES["policy"]})
        registry.write(folder/"version.json", info)
        with registry.exclusive(home):
            destination.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(destination)
    progress(candidate=key, candidate_id=checked["policy_id"], eval_skipped=True)
    journal(stats)
