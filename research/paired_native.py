"""Run the paired correction on a local ChessAlpha policy and training shard.

Only reads the league. Checkpoints, audit records and ONNX stay in a new directory.
"""
import argparse
import json
import random
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from chessalpha.bindings import Runtime
from chessalpha.training import corpus, paired, validation


def setup(variant, model):
    global engine
    engine = Runtime(threads=1, batch_size=1, policies={variant: model})


def search(g, **options):
    with g.search(threads=1, **options) as job:
        if not job.wait(60000):
            raise TimeoutError("native search did not finish")
        row = job.poll()
    if row["state"] != "done" or not row["bestmove"]:
        raise RuntimeError(row["stop_reason"])
    return row


def rollouts(runtime, variant, history, root_turn, log, seed, limit, repeats=2,
             controller="ab", use_cache=True):
    # Cache deterministic network distributions or depth-limited searches.
    # Each branch draws its own actions, even when the predictions match.
    if controller not in ("policy", "ab"):
        raise ValueError("unknown rollout controller")
    cache = {}
    log.update(nodes=0, cached_nodes=0, hits=0, plies=0, outcomes=[], policy_calls=0)
    def play(action, swap, key):
        rng = random.Random(key)
        # Recreate from the start so repetition and long-check history are intact.
        with runtime.game(variant, **history) as g:
            g.play(action)
            path = [action]
            state = g.snapshot()
            nodes = 0
            for _ in range(limit):
                if state["result"] != "*":
                    break
                stronger = (state["turn"] == root_turn) ^ swap
                greedy = rng.random() < (.8 if stronger else .2)
                if controller == "policy":
                    token = tuple(path)
                    if not use_cache or token not in cache:
                        priors = g.policy()["priors"]
                        log["policy_calls"] += 1
                        if use_cache:
                            cache[token] = priors
                    else:
                        priors = cache[token]
                        log["hits"] += 1
                    # Consume the same number of random draws at each ply.
                    sample = rng.choices(list(priors), weights=list(priors.values()))[0]
                    move = max(priors, key=priors.get) if greedy else sample
                else:
                    depth = 2 if greedy else 1
                    token = (tuple(path), depth)
                    if not use_cache or token not in cache:
                        r = search(g, mode="ab", depth=depth)
                        move = r["bestmove"]
                        if use_cache:
                            cache[token] = move, r["nodes"]
                        nodes += r["nodes"]
                    else:
                        move, saved = cache[token]
                        log["cached_nodes"] += saved
                        log["hits"] += 1
                g.play(move)
                path.append(move)
                log["plies"] += 1
                state = g.snapshot()
            log["nodes"] += nodes
            score = state["result"]
            log["outcomes"].append(score)
            if score == "*":
                return None, nodes
            return (.5 if score == "1/2-1/2" else float((score == "1-0") == (root_turn == "w"))), nodes

    return paired.compare(*log["moves"], play, repeats=repeats, seed=seed, allow_unknown=True)


def branch(item):
    variant, p, seed, limit, explore, free, controller, use_cache = item
    rng = random.Random(seed ^ 0x9d3b77)
    rec = p.record
    history = dict(start=rec["start"], moves=rec["moves"][:p.ply], rules=rec["rules"])
    with engine.game(variant, **history) as g:
        extra = []
        requests = 0
        for _ in range(rng.randrange(free + 1)):
            priors = g.policy()["priors"]
            requests += 1
            move = (rng.choice(list(priors)) if rng.random() < explore else
                    rng.choices(list(priors), weights=list(priors.values()))[0])
            g.play(move)
            if g.snapshot()["result"] != "*":
                g.undo()
                break
            extra.append(move)
        history["moves"].extend(extra)
        root_turn = g.snapshot()["turn"]
        info = g.policy()
        a = max(info["priors"], key=info["priors"].get)
        b = paired.challenger(info["priors"], a, a, rng, explore)
        random_move = b != a
        if not random_move:
            result = search(g, mode="puct", profile="eval", simulations=8)
            if result["simulations"] != 8:
                raise RuntimeError("incomplete PUCT screening")
            requests += result["requests"]
            b = result["bestmove"]
    prefix = rec["moves"][p.ply:p.ply+len(extra)]
    log = dict(game=p.game_id, ply=p.ply, seed=seed, model=info["policy_id"], moves=[a, b],
               extra=extra, random_move=random_move, off_record=extra != prefix,
               record_move=rec["moves"][len(history["moves"])] if extra == prefix
               and len(history["moves"]) < len(rec["moves"]) else None, requests=requests+1)
    if a == b:
        return dict(log, status="agree"), None
    outcome = rollouts(engine, variant, history, root_turn, log, seed, limit,
                       controller=controller, use_cache=use_cache)
    log["requests"] += log["policy_calls"]
    ids = [info["actions"][m] for m in (a, b)]
    return dict(log, status="truncated" if "*" in log["outcomes"] else "complete",
                ids=ids, gap=outcome.gap, differences=outcome.differences, intervals=outcome.intervals,
                gain_factor=outcome.gain_factor, prior=[info["priors"][m] for m in (a, b)],
                turn=root_turn), (info["planes"], info["mask"])


def fit(args, batch):
    import torch
    from chessalpha.training import policy

    torch.set_num_threads(2)
    source = args.model/"paired.pt"
    net = policy.load_weights(args.variant, source if source.exists() else args.model/"weights.pt")
    net.enable_action_wdl()
    net.eval()
    x = torch.tensor([row[1][0] for row in batch]).reshape(len(batch), *policy.SHAPES[args.variant][:3])
    mask = torch.tensor([row[1][1] for row in batch], dtype=torch.bool)
    with torch.no_grad():
        features = torch.cat([net.body(part) for part in x.split(32)])
        state = net.value(features) if net.wdl else None
        ref = net.policy(features).masked_fill(~mask, -torch.inf).softmax(1)
    pairs = torch.tensor([r["ids"] for r, _ in batch])
    gaps = [r["gap"] for r, _ in batch]
    if not torch.allclose(ref.gather(1, pairs), torch.tensor([r["prior"] for r, _ in batch]),
                          atol=1.e-4, rtol=1.e-4):
        raise ValueError("checkpoint and ONNX priors disagree")
    labels = paired.target(ref, pairs, gaps, step=args.step)
    # Supervise both actions by observed WDL only, never score an unfinished line.
    outcomes = torch.zeros(len(batch), 2, 3)
    for i, (row, _) in enumerate(batch):
        for j, result in enumerate(row["outcomes"]):
            if result != "*":
                category = 1 if result == "1/2-1/2" else 0 if (result == "1-0") == (row["turn"] == "w") else 2
                outcomes[i, j % 2, category] += 1
    optimizer = torch.optim.Adam(net.policy.parameters(), lr=1e-5)

    def policy_loss():
        logits = net.policy(features).masked_fill(~mask, -1e9)
        return torch.nn.functional.kl_div(logits.log_softmax(1), labels, reduction="batchmean")

    initial_kl = best_kl = policy_loss().item()
    best = {k: v.detach().clone() for k, v in net.policy.state_dict().items()}
    for _ in range(32):
        optimizer.zero_grad()
        policy_loss().backward()
        optimizer.step()
        with torch.no_grad():
            value = policy_loss().item()
            if value < best_kl:
                best = {k: v.detach().clone() for k, v in net.policy.state_dict().items()}
                best_kl = value
    net.policy.load_state_dict(best)

    # With both inputs fixed this is five-dimensional ridge multinomial regression.
    # Subtract the same raw maximum as deployment, including unused action codes.
    with torch.no_grad():
        logits = net.policy(features)
        selected = torch.cat((logits.gather(1, pairs), logits.amax(1, keepdim=True)), dim=1)
    head = net.action_wdl
    initial_ce, final_ce = paired.fit_outcomes(head, selected, state, outcomes)
    with torch.no_grad():
        after = net.policy(features).masked_fill(~mask, -torch.inf).softmax(1)
    with (args.output/"updates.jsonl").open("x") as f:
        for i, (r, _) in enumerate(batch):
            top = int(after[i].argmax())
            print(json.dumps(dict(game=r["game"], after=after[i, pairs[i]].tolist(),
                                  new_top=top, chose_b=top == r["ids"][1])), file=f)
    torch.save(net.state_dict(), args.output/"paired.pt")
    # A plain state_dict remains compatible with the existing league trainer.
    torch.save({k: v for k, v in net.state_dict().items() if not k.startswith("action_wdl.")},
               args.output/"weights.pt")
    exported = policy.export(net, args.output/"model.onnx")
    return dict(before_kl=initial_kl, after_kl=best_kl, before_wdl_ce=initial_ce,
                after_wdl_ce=final_ce, calibration=head.adjustment.detach().tolist(), export=exported)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", choices=("chess", "xiangqi"), default="xiangqi")
    p.add_argument("--model", type=Path, required=True, help="directory with model.onnx and weights.pt")
    p.add_argument("--shard", required=True)
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--plies", type=int, default=160)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=8275)
    p.add_argument("--explore", type=float, default=.125)
    p.add_argument("--free-plies", type=int, default=2)
    p.add_argument("--controller", choices=("policy", "ab"), default="ab",
                   help="continue with the frozen policy on both sides or shallow alpha-beta")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--step", type=float, default=1., help="fraction of the maximum pair transfer")
    args = p.parse_args()
    if (not 0 < args.explore <= 1 or not 0 < args.step <= 1
            or min(args.count, args.plies, args.workers) < 1 or args.free_plies < 0):
        p.error("invalid sampling settings")
    folder = corpus.locate(Path("runs/league")/args.variant, args.shard)
    positions, meta = validation.sample(folder, args.variant, "sample", 12*args.count,
                                        args.seed, lambda: False)
    unique = {}
    for pos in positions:
        if (pos.record.get("split") == "train" and pos.ply >= 24
                and 4 <= len(pos.record["moves"]) - pos.ply <= 24):
            unique.setdefault(pos.game_id, pos)
    if len(unique) < args.count:
        raise ValueError("not enough eligible positions in the training split")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.variant, pos, args.seed+i, args.plies, args.explore, args.free_plies,
             args.controller, not args.no_cache)
            for i, pos in enumerate(list(unique.values())[:args.count])]
    logs, batch = [], []
    start = perf_counter()
    with (args.output/"audit.jsonl").open("x") as f, ProcessPoolExecutor(
            args.workers, initializer=setup, initargs=(args.variant, args.model/"model.onnx")) as pool:
        for log, sample in pool.map(branch, jobs):
            print(json.dumps(log), file=f, flush=True)
            logs.append(log)
            if sample is not None:
                batch.append((log, sample))
    summary = dict(sample_id=meta["sample_id"], config=vars(args), pairs=len(batch),
                   complete=sum(row["status"] == "complete" for row in logs),
                   off_record=sum(row["off_record"] for row in logs),
                   sampled=sum(row["random_move"] for row in logs),
                   nonzero=sum(row["gap"] != 0 for row, _ in batch),
                   truncated=sum(row["status"] == "truncated" for row in logs),
                   collection_seconds=perf_counter()-start,
                   **{key: sum(r.get(key, 0) for r in logs)
                      for key in ("nodes", "requests", "plies", "hits", "cached_nodes", "policy_calls")})
    if summary["nonzero"]:
        summary.update(fit(args, batch))
    report = json.dumps(summary, default=str, indent=2)
    (args.output/"summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
