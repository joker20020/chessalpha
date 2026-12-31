"""Paired continuations vs search distillation on an equal simulation budget."""
import argparse
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from chessalpha.training import paired
from .reply_replay import choose, split
from .visit_blocks import connect3 as game
from .visit_blocks.report import mean_ci


def counts(s, pv, visits):
    return next(game.search(s, pv, visits, visits))[0]


def continuation(root, controllers, action, swapped, seed):
    """The forced move costs no search. First reply belongs to the opponent."""
    rng = random.Random(seed)
    s, ply = game.moves[root][action], 1
    while game.terminal[s] is None:
        pv = controllers[(ply % 2) ^ swapped]
        visits = counts(s, pv, 4)
        a = rng.choices(range(4), weights=[n*n for n in visits])[0]
        s = game.moves[s][a]
        ply += 1
    z = game.terminal[s] * (-1 if ply % 2 else 1)
    return (1 + z)/2, 4*(ply-1)


def collect(pv, flat, train, seed, explore):
    rng = random.Random(1000 + seed)
    proposals = random.Random(5000 + seed)
    start = perf_counter()
    pairs, states = [], []
    screen_cost = sampled = 0
    for s in train:
        a = max(game.moves[s], key=pv[0][s].__getitem__)
        b = paired.challenger(game.moves[s], a, a, proposals, explore) if explore else a
        if b == a:
            b = choose(s, pv, 8)
            screen_cost += 8
        else:
            sampled += 1
        if a != b:
            pairs.append((a, b))
            states.append(s)
    screening = perf_counter()-start
    if not states:
        raise RuntimeError("no disagreement")
    start = perf_counter()
    trials = []
    for s, (a, b) in zip(states, pairs):
        def play(move, swap, key):
            return continuation(s, (pv, flat), move, swap, key)
        trials.append(paired.compare(a, b, play, seed=rng.getrandbits(64), repeats=2))
    cost = sum(t.cost for t in trials)
    ids = torch.tensor(states)
    prior = torch.tensor([pv[0][s] for s in states])
    labels = paired.target(prior, pairs, [t.gap for t in trials])
    mass = prior.gather(1, torch.tensor(pairs)).amin(1)
    factor = torch.tensor([t.gain_factor for t in trials])
    estimate = float((mass * factor).mean())
    naive = float((mass * torch.tensor([t.gap**2 for t in trials])).mean())
    branch_time = perf_counter()-start

    # Distribute the total continuation work evenly. The teacher does not get
    # information about the individual durations, outcomes or score differences.
    budget, extra = divmod(cost, len(states))
    if budget == 0:
        raise RuntimeError("insufficient work for the matched comparison")
    start = perf_counter()
    deep = torch.tensor([counts(s, pv, budget + int(i < extra)) for i, s in enumerate(states)])
    if int(deep.sum()) != cost:
        raise AssertionError("unmatched search budget")
    targets = dict(paired=labels, hard=torch.nn.functional.one_hot(deep.argmax(1), 4).float(),
                   visits=deep/deep.sum(1, keepdim=True))
    stats = dict(screen=screen_cost, sampled=sampled, cases=len(states), continuations=8*len(states),
                 extra=cost, deep_min=budget, deep_remainder=extra, gain=estimate, naive=naive,
                 screen_s=screening, branch_s=branch_time, deep_s=perf_counter()-start)
    return ids, targets, stats


def fit(net, ids, labels, seed):
    tuned = copy.deepcopy(net)
    # The reference and value estimator stay frozen. Only four policy rows move.
    with torch.no_grad():
        features = tuned[:-1](game.X[ids])
    last = tuned[-1]
    optimizer = torch.optim.Adam(last.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(seed)
    legal = game.legal[ids]
    for _ in range(64):
        batch = torch.randint(len(ids), (128,), generator=generator)
        logits = last(features[batch])[:, :4].masked_fill(~legal[batch], -1e9)
        loss = torch.nn.functional.cross_entropy(logits, labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return tuned


def duel(policies, starts, rival):
    """Scores of the paired learner. Both players use the same budget."""
    results = []
    for start in starts:
        for first in (0, 1):
            s, turn = start, first
            while game.terminal[s] is None:
                s = game.moves[s][policies[("paired", rival)[turn]](s)]
                turn ^= 1
            results.append(game.terminal[s] * (-1 if turn else 1))
    return dict(wins=results.count(1), draws=results.count(0), losses=results.count(-1),
                score=(1+sum(results)/len(results))/2)


def evaluate(models, test, starts, budget):
    from functools import cache
    policies = {k: cache(lambda s, pv=pv: choose(s, pv, budget)) for k, pv in models.items()}
    arena = {k: duel(policies, starts, k) for k in policies if k != "paired"}
    metrics = {}
    for key, policy in policies.items():
        losses = game.regret[test, [policy(s) for s in test]]
        metrics[key] = dict(optimal=float(np.mean(losses == 0)), regret=float(np.mean(losses)))
    return dict(arena=arena, metrics=metrics)


def run(config):
    seed, n, directory, explore = config
    net = game.train((seed, "full", 32, 8192, False, 0), return_model=True)
    pv = game.snapshot(net)
    flat = ([[(a in edges)/max(1, len(edges)) for a in range(4)] for edges in game.moves],
            [0.] * len(game.moves))
    held = split()
    train = random.Random(seed).sample([i for i, m in enumerate(game.moves)
                                       if not held[i] and len(m) >= 2], n)
    ids, targets, stats = collect(pv, flat, train, seed, explore)
    models = dict(base=pv, uniform=flat)
    for arm, labels in targets.items():
        start = perf_counter()
        tuned = fit(net, ids, labels, seed)
        stats[arm+"_fit_s"] = perf_counter()-start
        models[arm] = game.snapshot(tuned)
        if directory:
            torch.save(tuned.state_dict(), directory/f"{seed}-{arm}.pt")
    if directory:
        torch.save(net.state_dict(), directory/f"{seed}-base.pt")
    # The exact solver and held-out decision filter are used only after fitting.
    test = [int(i) for i in game.test if held[i]]
    # Distinct legal openings, mirror grouped with the holdout. No oracle selection.
    starts = random.Random(75).sample([i for i, m in enumerate(game.moves)
                                      if held[i] and len(m) >= 2 and
                                      4 <= int(game.X[i].sum()) <= 8], 512)
    result = dict(seed=seed, stats=stats, test=len(test), openings=len(starts))
    for budget in (8, 32):
        result[str(budget)] = evaluate(models, test, starts, budget)
    return result


def report(rows):
    print("training seeds", len(rows), "test positions", rows[0]["test"], "openings", rows[0]["openings"])
    print("means", {k: round(float(np.mean([r["stats"][k] for r in rows])), 6)
                    for k in rows[0]["stats"]})
    for key in ("gain", "naive"):
        print(key, mean_ci([r["stats"][key] for r in rows]))
    for b in ("8", "32"):
        rates = {k: 100*np.array([r[b]["metrics"][k]["optimal"] for r in rows])
                 for k in rows[0][b]["metrics"]}
        print(b, "optimal %", {k: round(float(x.mean()), 4) for k, x in rates.items()})
        for arm in rows[0][b]["arena"]:
            match = [r[b]["arena"][arm] for r in rows]
            print(b, "vs", arm, "optimal diff pp", mean_ci(rates["paired"]-rates[arm]),
                  "WDL", [sum(m[key] for m in match) for key in ("wins","draws","losses")],
                  "score %", mean_ci([100*m["score"] for m in match]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--first-seed", type=int, default=501)
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--positions", type=int, default=4096)
    p.add_argument("--explore", type=float, default=.125, help="0 disables the uniform challenger for ablation")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--save", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.report:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        jobs = [(s, args.positions, args.output if args.save else None, args.explore)
                for s in range(args.first_seed, args.first_seed+args.seeds)]
        with (args.output/"games.jsonl").open("x") as f, ProcessPoolExecutor(
            args.workers, initializer=game.init
        ) as pool:
            for row in pool.map(run, jobs):
                print(json.dumps(row), file=f, flush=True)
    report([json.loads(line) for line in (args.output/"games.jsonl").read_text().splitlines()])
