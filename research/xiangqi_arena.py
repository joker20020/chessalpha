"""Matched-colour Xiangqi play against the project's unmodified classical Alpha-Beta."""
import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from chessalpha.bindings import Runtime
from chessalpha.training import arena, corpus, data

VARIANT = "xiangqi"


def openings(shard, pairs, seed):
    """Include startpos, then take distinct 8-ply boards in a seeded order."""
    if pairs == 1:
        return [dict(source="startpos", moves=[])]
    path = corpus.locate(Path("runs/league/xiangqi"), shard) / "samples.cashard"
    header = data.shard_header(path)
    valid = [e for e in header["games"] if e["split"] == "valid"]
    random.Random(seed).shuffle(valid)
    entries = [dict(source="startpos", moves=[])]
    seen = set()
    with Runtime() as rt, path.open("rb") as f:
        with rt.game(VARIANT) as start:
            initial = start.snapshot()
        base = f.seek(0, 2) - header["body_size"]
        for entry in valid:
            rec = data.shard_entry(f, base, entry, header)
            if (len(rec["moves"]) < 9 or rec["start"] != initial["fen"]
                    or rec["rules"] != initial["rules"]):
                continue
            moves = rec["moves"][:8]
            with rt.game(VARIANT, moves=moves) as g:
                state = g.snapshot()
            board = state["fen"].split()[0]
            mirror = "/".join(row[::-1] for row in board.split("/"))
            if state["result"] != "*" or board in seen:
                continue
            seen.update((board, mirror))
            entries.append(dict(source=entry["id"], moves=moves))
            if len(entries) == pairs:
                return entries
    raise ValueError("insufficient distinct validation openings")


def pick(scores, best, priors, scale=18., cap=90.):
    """Bound the cost of deviating from a completed classical search."""
    if scores[best] != max(scores.values()) or scores.keys() != priors.keys():
        raise ValueError("root scores and legal priors disagree")
    if abs(scores[best]) >= 32000 - 256:
        return best
    peak = max(priors.values())
    def rank(m):
        p = priors[m]
        penalty = min(cap, scale * (math.log(peak) - math.log(p))) if p > 0 else cap
        return (scores[m] - penalty, scores[m], m == best)
    return max(scores, key=rank)


def setup(args):
    global baseline, challenger
    baseline = Runtime(threads=args.threads)
    challenger = Runtime(threads=args.threads, policies={VARIANT: args.model},
                         batch_size=args.threads)


def choose(game, side, args):
    if side == "direct":
        result = arena.direct_policy(game)
        return dict(move=result["bestmove"], policy=result["policy_id"], reason="direct",
                    requests=result["requests"], visits=0, depth=0, ms=round(result["elapsed_ms"], 3))
    start = perf_counter()
    opts = dict(threads=args.threads, time_ms=args.ms)
    policy = None
    if side == "puct":
        opts.update(mode="puct", profile="eval", simulations=args.visits, ab_nodes=0)
    else:
        opts.update(mode="ab", depth=args.depth)
        if side == "prior":
            policy = game.policy()
            # Only the residual time is available to the search.
            remaining = args.ms - math.ceil((perf_counter()-start)*1000)
            if remaining <= 0:
                return dict(move=max(policy["priors"], key=policy["priors"].get),
                            ms=(perf_counter()-start)*1000, depth=0, reason="budget",
                            requests=1, policy=policy["policy_id"])
            opts.update(root_scores=True, time_ms=remaining)
    with game.search(**opts) as job:
        if not job.wait(args.ms+5000):
            raise TimeoutError("search did not return")
        result = job.poll()
    if result["state"] != "done" or result["model_id"] != "classical-v1" or not result["bestmove"]:
        raise RuntimeError(str(result)[:300])
    move = best = result["bestmove"]
    row = dict(depth=result["depth"], reason=result["stop_reason"], nodes=result["nodes"])
    if policy is not None:
        row.update(requests=1, policy=policy["policy_id"])
        scores = result.get("root_scores")
        if scores:
            move = pick(scores, best, policy["priors"], args.scale, args.cap)
            row.update(ab=best, gap=scores[best]-scores[move])
        else:
            move = max(policy["priors"], key=policy["priors"].get)
    elif side == "puct":
        if (result["b_nodes"] or result["b_triggers"] or result["d_nodes"]
                or result["plan"]["fusion"]["leaf"]["strategy"] != "network"
                or result["plan"]["fusion"]["final"]["strategy"] != "visits"):
            raise RuntimeError("unexpected tactical search in independent PUCT")
        row.update(visits=result["simulations"], requests=result["requests"], policy=result["policy_id"],
                   b_nodes=result["b_nodes"], d_nodes=result["d_nodes"])
    elif result.get("policy_id") or opts["mode"] != "ab":
        raise RuntimeError("unexpected baseline")
    return dict(row, move=move, ms=round((perf_counter()-start)*1000, 3))


def play(args, index, entry, red):
    prefix = entry["moves"]
    moves = []
    with (baseline.game(VARIANT, moves=prefix) as ab,
          challenger.game(VARIANT, moves=prefix) as net):
        state = ab.snapshot()
        for _ in range(args.plies):
            if state["result"] != "*":
                break
            candidate = (state["turn"] == "w") == red
            turn = choose(net if candidate else ab, args.route if candidate else "ab", args)
            if turn["move"] not in state["legal_moves"]:
                raise ValueError("illegal choice")
            moves.append(dict(turn, candidate=candidate))
            for g in (ab, net):
                g.play(turn["move"])
            state = ab.snapshot()
        other = net.snapshot()
        if (state["fen"], state["result"]) != (other["fen"], other["result"]):
            raise RuntimeError("positions diverged")
    result = state["result"]
    score = (None if result == "*" else .5 if result == "1/2-1/2" else
             float((result == "1-0") == red))
    return dict(index=index, red=red, opening=prefix, moves=moves, result=result,
                score=score, reason=state["reason"] if score is not None else "truncated",
                final=state["fen"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("runs/research/paired-xq-network/model.onnx"))
    p.add_argument("--route", choices=("prior", "puct", "direct"), default="puct")
    p.add_argument("--shard", default="d303241cb81e408da1e9227d257b688e")
    for name, default in dict(pairs=24, workers=12, ms=250, threads=2, depth=5, plies=512,
                              visits=128, seed=310127).items():
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--scale", type=float, default=18.)
    p.add_argument("--cap", type=float, default=90.)
    args = p.parse_args()
    if (min(args.pairs, args.workers, args.ms, args.threads, args.depth, args.plies, args.visits) < 1
            or not 0 < args.scale < math.inf or not 0 < args.cap < math.inf):
        p.error("invalid match settings")
    entries = openings(args.shard, args.pairs, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(args=vars(args), openings=entries)
    (args.output/"config.json").write_text(json.dumps(config, default=str, indent=2))
    start = perf_counter()
    with (ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args,)) as pool,
          (args.output/"games.jsonl").open("x") as f):
        jobs = [pool.submit(play, args, i, entry, red) for i, entry in enumerate(entries)
                for red in (True, False)]
        for job in as_completed(jobs):
            result = job.result()
            print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
            print(result["index"], result["red"], result["score"], len(result["moves"]),
                  round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
