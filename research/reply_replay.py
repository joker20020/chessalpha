"""Test whether changing a reply prior repairs the root move at fixed search cost.

This is an offline diagnostic on the existing Connect Three self-play benchmark.
The solver scores the decisions. Its values are never used to create labels.
"""
import argparse
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .visit_blocks import connect3 as game


def choose(s, pv, budget):
    counts, _ = next(game.search(s, pv, budget, budget))
    return counts.index(max(counts))


def rerun(s, pv, child, reply):
    prior = pv[0][child]
    pv[0][child] = [(p + int(a == reply)) / 2 for a, p in enumerate(prior)]
    try:
        return choose(s, pv, 8)
    finally:
        pv[0][child] = prior


def fit(model, examples, seed):
    if not examples:
        raise ValueError("no interventions accepted")
    net = copy.deepcopy(model)
    # Only update the policy rows of the existing output layer.
    last = net[-1]
    with torch.no_grad():
        features = net[:-1](game.X)
    optimizer = torch.optim.Adam(last.parameters(), lr=.003)
    rng = random.Random(seed)
    for _ in range(16):
        ids, labels = zip(*rng.choices(examples, k=64))
        ids = torch.tensor(ids)
        logits = last(features[ids])[:, :4].masked_fill(~game.legal[ids], -1e9)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return game.snapshot(net)


def split():
    # Keep mirror images in the same group. These are holdouts for the correction
    # phase only. Initial self-play can encounter any board.
    rng, groups = random.Random(407), {}
    held = []
    for x in game.X.int().tolist():
        mirror = [x[i ^ 3] for i in range(32)]
        key = tuple(min(x, mirror))
        if key not in groups:
            groups[key] = rng.random() < 1/3
        held.append(groups[key])
    return held


def run(seed):
    net = game.train((seed, "full", 32, 8192, False, 0), return_model=True)
    pv = game.snapshot(net)
    held = split()
    test = [int(s) for s in game.test if held[s]]
    labels = {name: [] for name in ("root", "reply", "selected_root", "selected_reply")}
    stats = dict(candidates=0, switched=0, improved=0, harmed=0, matched=0,
                 matched_better=0, matched_worse=0, placebo_matched=0,
                 non_immediate=0, non_immediate_better=0, non_immediate_worse=0,
                 matched_bad_reply=0, better_bad_reply=0, non_immediate_better_bad_reply=0)
    example = None
    for s, children in enumerate(game.moves):
        if held[s] or len(children) < 2:
            continue
        a = choose(s, pv, 8)
        child = children[a]
        if held[child] or len(game.moves[child]) < 2:
            continue
        target = choose(s, pv, 64)
        if a == target:
            continue
        b = choose(child, pv, 64)
        labels["root"].append((s, target))
        labels["reply"].append((child, b))
        result = rerun(s, pv, child, b)
        # A legal alternative distinguishes targeted changes from mere disruption.
        other = next(j for j in game.moves[child] if j != b)
        stats["placebo_matched"] += int(rerun(s, pv, child, other) == target)
        stats["candidates"] += 1
        stats["switched"] += int(result != a)
        change = int(game.regret[s, a] - game.regret[s, result])
        stats["improved"] += int(change > 0)
        stats["harmed"] += int(change < 0)
        if result != target:
            continue
        labels["selected_root"].append((s, target))
        labels["selected_reply"].append((child, b))
        stats["matched"] += 1
        stats["matched_better"] += int(change > 0)
        stats["matched_worse"] += int(change < 0)
        bad_reply = bool(game.regret[child, b])
        stats["matched_bad_reply"] += int(bad_reply)
        stats["better_bad_reply"] += int(change > 0 and bad_reply)
        if (any(game.terminal[j] == -1 for j in children.values()) or
                any(game.terminal[j] == -1 for j in game.moves[child].values())):
            continue
        stats["non_immediate"] += 1
        stats["non_immediate_better"] += int(change > 0)
        stats["non_immediate_worse"] += int(change < 0)
        stats["non_immediate_better_bad_reply"] += int(change > 0 and bad_reply)
        if not example and change == 2:
            x = game.X[s].int().tolist()
            board = ["".join("X" if x[k] else "O" if x[16+k] else "."
                             for k in range(j, j+4)) for j in (12, 8, 4, 0)]
            example = dict(board=board, old=a+1, reply=b+1, corrected=result+1,
                           prior=pv[0][child][b], state=s)
    scores = {}
    for name in ("base", *labels):
        model = pv if name == "base" else fit(net, labels[name], seed)
        scores[name] = {}
        for n in (8, 32):
            regrets = game.regret[test, [choose(s, model, n) for s in test]]
            scores[name][n] = dict(optimal=float(np.mean(regrets == 0)), loss=float(regrets.mean()))
    if seed == 301:
        flat = torch.nn.Linear(32, 5)
        torch.nn.init.zeros_(flat.weight)
        torch.nn.init.zeros_(flat.bias)
        uniform = game.snapshot(flat)
        scores["uniform"] = {}
        for n in (8, 32):
            regrets = game.regret[test, [choose(s, uniform, n) for s in test]]
            scores["uniform"][n] = dict(optimal=float(np.mean(regrets == 0)), loss=float(regrets.mean()))
    return dict(seed=seed, test=len(test), stats=stats, example=example, scores=scores)


def summarize(rows):
    from .visit_blocks.report import mean_ci

    print("seeds", len(rows), "held out", rows[0]["test"])
    print({k: sum(r["stats"][k] for r in rows) for k in rows[0]["stats"]})
    for n in ("8", "32"):
        if "uniform" in rows[0]["scores"]:
            print(n, "uniform", rows[0]["scores"]["uniform"][n]["optimal"]*100)
        score = {arm: np.array([r["scores"][arm][n]["optimal"]*100 for r in rows])
                 for arm in rows[0]["scores"] if arm != "uniform"}
        for name, values in score.items():
            print(n, name, round(values.mean(), 4), "vs base", mean_ci(values-score["base"]))
        print("selected vs all replies", mean_ci(score["selected_reply"] - score["reply"]))
        print("selected vs all roots", mean_ci(score["selected_root"] - score["root"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        args.path.parent.mkdir(parents=True, exist_ok=True)
        with args.path.open("x") as dst, ProcessPoolExecutor(args.workers, initializer=game.init) as pool:
            for row in pool.map(run, range(301, 301 + args.seeds)):
                print(json.dumps(row), file=dst, flush=True)
    summarize([json.loads(line) for line in args.path.read_text().splitlines()])
