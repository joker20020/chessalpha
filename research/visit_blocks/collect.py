"""Collect independent, reproducible serial PUCT prefixes. No model updates."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from chessalpha.bindings import Runtime
from chessalpha.training import corpus, validation

ROOT = Path("runs/league/xiangqi")
MODEL = "868375f563e24e23adaa6cfb79b53226-1"
DATA = "d303241cb81e408da1e9227d257b688e"


def setup(path):
    global engine
    engine = Runtime(threads=1, policies={"xiangqi": path}, batch_size=1)


def collect(item):
    seed, pos = item
    rec = pos.record
    results = {}
    actions = None
    with engine.game("xiangqi", start=rec["start"], moves=rec["moves"][:pos.ply],
                     rules=rec["rules"]) as game:
        # Rotate order to avoid systematically warming up at small budgets.
        budgets = list(range(8, 65, 8))
        k = seed % len(budgets)
        for n in budgets[k:] + budgets[:k]:
            start = perf_counter()
            with game.search(mode="puct", profile="selfplay", seed=seed, threads=1,
                             simulations=n, temperature=1., noise=.25, alpha=.3) as job:
                if not job.wait(60000):
                    raise TimeoutError("search timed out")
                r = job.poll()
            seconds = perf_counter() - start
            if r["state"] != "done" or not r["sample_valid"] or r["simulations"] != n:
                raise RuntimeError(r["stop_reason"])
            edges = r["visits"]
            if actions is not None and actions != [e["action"] for e in edges]:
                raise RuntimeError("action order changed")
            actions = [e["action"] for e in edges]
            results[n] = dict(visits=[e["n"] for e in edges], q=r["root_q"],
                              requests=r["requests"], seconds=seconds)
    return dict(id=pos.game_id, ply=pos.ply, seed=seed, model=r["policy_id"], trace=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "versions" / MODEL / "model.onnx")
    parser.add_argument("--dataset", default=DATA)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17031)
    args = parser.parse_args()
    positions, meta = validation.sample(corpus.locate(ROOT, args.dataset), "xiangqi",
                                        "valid", 4 * args.count, args.seed, lambda: False)
    unique = {}
    for p in positions:
        if p.move:
            unique.setdefault(p.game_id, p)
    if len(unique) < args.count:
        raise ValueError("too few distinct games")
    print(meta, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    items = enumerate(list(unique.values())[:args.count], start=args.seed)
    with args.output.open("x") as f, ProcessPoolExecutor(
        args.workers, initializer=setup, initargs=(args.model,)
    ) as pool:
        for i, row in enumerate(pool.map(collect, items), 1):
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if i % 32 == 0:
                f.flush()
                print(i, flush=True)


if __name__ == "__main__":
    main()
