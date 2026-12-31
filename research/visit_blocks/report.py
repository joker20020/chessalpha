"""Summarize real search prefixes or paired Connect Three training runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .sampling import blocks


def mean_ci(values):
    values = np.asarray(values)
    resampled = np.random.default_rng(412).choice(values, size=(10000, len(values)))
    lo, hi = np.quantile(resampled.mean(1), [.025, .975])
    return [round(x, 6) for x in (float(values.mean()), float(lo), float(hi))]


def audit(row, stride, greedy):
    trace = {int(n): s for n, s in row["trace"].items()}
    budget = max(trace)
    ref = trace[budget]
    pi = np.array(ref["visits"]) / budget
    greedy_move = int(pi.argmax())
    stops = range(stride, budget + 1, stride)
    parts = list(blocks(((trace[n]["visits"], n * trace[n]["q"]) for n in stops), budget, greedy))
    weights = np.array([b.size / budget for b in parts])
    policies = np.array([np.array(b.counts) / b.size for b in parts])
    if greedy and any(b.leader != greedy_move for b in parts):
        raise AssertionError("incorrect locked move")
    if not np.allclose(weights @ policies, pi, rtol=0, atol=1e-12):
        raise AssertionError("biased visit law")
    if abs(weights @ [b.q for b in parts] - ref["q"]) > 1e-12:
        raise AssertionError("biased Q")
    prefix = np.array([np.array(trace[b.stop]["visits"]) / b.stop for b in parts])
    return dict(visits=weights @ [b.stop for b in parts],
                requests=weights @ [trace[b.stop]["requests"] for b in parts],
                # Latencies are a projection from independent searches, not a pipeline benchmark.
                ms=1000 * weights @ [trace[b.stop]["seconds"] for b in parts],
                policy_mse=weights @ np.square(policies - pi).sum(axis=1),
                q_mse=weights @ np.square([b.q - ref["q"] for b in parts]),
                prefix_bias_tv=np.abs(weights @ prefix - pi).sum() / 2,
                prefix_mse=weights @ np.square(prefix - pi).sum(axis=1),
                fixed40_bias_tv=np.abs(np.array(trace[40]["visits"])/40 - pi).sum() / 2,
                fixed40_mse=np.square(np.array(trace[40]["visits"])/40 - pi).sum(),
                fixed40_switch=int(np.argmax(trace[40]["visits"]) != greedy_move))


def positions(rows):
    if len({r["id"] for r in rows}) != len(rows) or len({r["model"] for r in rows}) != 1:
        raise ValueError("expected independent games and a single model")
    print(len(rows), "positions", rows[0]["model"])
    for step in (64, 16, 8):
        for mode in ("sample", "greedy", "first20"):
            if step == 64 and mode != "sample":
                continue
            results = [audit(r, step, mode == "greedy" or (mode == "first20" and r["ply"] >= 20))
                       for r in rows]
            means = {k: round(float(np.mean([x[k] for x in results])), 6) for k in results[0]}
            print(step, mode, means)
            print("visit savings (%)", mean_ci([100*(1-x["visits"]/64) for x in results]))
    print("before ply 20", sum(r["ply"] < 20 for r in rows))


def training(rows):
    arms = ("full", "short", "prefix", "block")
    seeds = sorted({r["seed"] for r in rows})
    last = max(map(int, rows[0]["checkpoints"]))
    data = {(r["seed"], r["arm"]): r["checkpoints"][str(last)] for r in rows}
    if len(data) != len(rows) or len(rows) != len(arms) * len(seeds):
        raise ValueError("expected a complete set of paired runs")
    print("seeds", seeds[0], seeds[-1], "final search states", rows[0].get("final_search_positions", 512))
    for arm in arms:
        group = [data[s, arm] for s in seeds]
        print(arm, {k: round(float(np.mean([x[k] for x in group])), 4)
                    for k in ("visits", "games", "rows", "seconds")})
    for k in ("visits", "seconds"):
        full, block = (np.array([data[s, a][k] for s in seeds]) for a in ("full", "block"))
        print(k, "savings by ratio of means (%)", round(100 * (1 - block.mean()/full.mean()), 4))
    for key in ("policy", "puct8", "puct32"):
        if key not in rows[0]["checkpoints"][str(last)]:
            continue
        for metric in ("optimal", "regret"):
            scale = 100 if metric == "optimal" else 1
            scores = {a: scale*np.array([data[s, a][key][metric] for s in seeds]) for a in arms}
            print(key, metric, {a: round(float(scores[a].mean()), 6) for a in arms})
            print("block minus control", {a: mean_ci(scores["block"]-scores[a]) for a in arms[:-1]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    rows = [json.loads(line) for line in parser.parse_args().path.read_text().splitlines()]
    (positions if "trace" in rows[0] else training)(rows)
