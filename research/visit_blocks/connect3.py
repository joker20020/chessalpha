"""Equal-visit self-play study on 4x4 Connect Three. The oracle is for evaluation only."""
import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .sampling import draw


def game_graph():
    lines = [(i, i + 4*dy + dx, i + 8*dy + 2*dx)
             for i in range(16) for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 1)]
             if 0 <= i % 4 + 2*dx < 4 and i // 4 + 2*dy < 4]
    boards, moves, terminal = [], [], []

    @cache
    def add(board):
        i = len(boards)
        boards.append(board)
        children = {}
        moves.append(children)
        lost = any(board[a] == board[b] == board[c] == -1 for a, b, c in lines)
        terminal.append(-1 if lost else 0 if 0 not in board else None)
        if terminal[i] is None:
            for a in range(4):
                if not board[12 + a]:
                    j = next(k for k in range(a, 16, 4) if not board[k])
                    child = [-v for v in board]
                    child[j] = -1
                    children[a] = add(tuple(child))
        return i

    add((0,) * 16)
    add.cache_clear()
    return boards, moves, terminal


def init():
    global X, moves, terminal, legal, regret, test, sample
    torch.set_num_threads(1)
    boards, moves, terminal = game_graph()
    b = torch.tensor(boards)
    X = torch.cat((b == 1, b == -1), dim=1).float()
    legal = torch.tensor([[a in children for a in range(4)] for children in moves])

    @cache
    def solve(i):
        if terminal[i] is not None:
            return terminal[i]
        return max(-solve(j) for j in moves[i].values())

    regret = np.zeros((len(boards), 4), dtype=np.int8)
    for i, children in enumerate(moves):
        for a, j in children.items():
            regret[i, a] = solve(i) + solve(j)
    test = np.flatnonzero(regret.max(axis=1) > 0)
    sample = random.Random(405).sample(test.tolist(), 512)


@torch.no_grad()
def snapshot(net):
    # Precompute one frozen table per round to make a many-seed CPU study practical.
    logits = net(X)
    prior = logits[:, :4].masked_fill(~legal, -1e9).softmax(1)
    return prior.tolist(), logits[:, 4].tanh().tolist()


def search(root, pv, budget, step, rng=None):
    priors, values = pv
    tree = {}

    def expand(s):
        p = priors[s]
        if s == root and rng is not None:
            noise = [rng.gammavariate(.5, 1.) if a in moves[s] else 0. for a in range(4)]
            z = sum(noise)
            p = [.75*x + .25*y/z for x, y in zip(p, noise)]
        # Each entry contains action, child state, prior, visits and value sum.
        tree[s] = [[a, j, p[a], 0, 0.] for a, j in moves[s].items()]

    expand(root)
    for n in range(1, budget + 1):
        s, path = root, []
        while s in tree:
            edges = tree[s]
            u = 1.5 * math.sqrt(1 + sum(e[3] for e in edges))
            e = max(edges, key=lambda e: (e[4]/e[3] if e[3] else 0.) + u*e[2]/(1+e[3]))
            path.append(e)
            s = e[1]
        v = terminal[s]
        if v is None:
            expand(s)
            v = values[s]
        for e in reversed(path):
            v = -v
            e[3] += 1
            e[4] += v
        if n % step == 0:
            counts = [0] * 4
            for a, _, _, count, _ in tree[root]:
                counts[a] = count
            yield counts, sum(e[4] for e in tree[root])


def evaluate(net, census=False):
    pv = snapshot(net)
    raw = np.asarray(pv[0])[test].argmax(1)
    positions = test.tolist() if census else sample
    metrics = {}
    for n in ([0, 8, 32] if census else [0, 32]):
        name, ids, actions = "policy", test, raw
        if n:
            name, ids = f"puct{n}", positions
            actions = [np.argmax(next(search(i, pv, n, n))[0]) for i in ids]
        errors = regret[ids, actions]
        metrics[name] = dict(optimal=float(np.mean(errors == 0)), regret=float(np.mean(errors)))
    return metrics


def train(config, *, return_model=False):
    seed, arm, rounds, per_round, census, fixed_games = config
    torch.manual_seed(seed)
    noise, tickets, play, replay = (random.Random(100*seed+i) for i in range(4))
    net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 5))
    optimizer = torch.optim.Adam(net.parameters(), lr=.003)
    visits = rows = games = 0
    data, checkpoints = [], {}
    elapsed = 0.
    for r in range(1, rounds + 1):
        start = perf_counter()
        pv = snapshot(net)
        # Finish the last game and charge the excess to the following round.
        while (games < r * fixed_games if fixed_games else visits < r * per_round):
            s, history = 0, []
            while terminal[s] is None:
                ticket = tickets.randrange(32)
                if arm == "block":
                    result = draw(search(s, pv, 32, 8, noise), 32, ticket)
                    counts, cost = result.counts, result.stop
                else:
                    cost = {"full": 32, "short": 20, "prefix": (ticket//8 + 1)*8}[arm]
                    counts, _ = next(search(s, pv, cost, cost, noise))
                visits += cost
                history.append((s, counts))
                s = moves[s][play.choices(range(4), weights=counts)[0]]
            z = terminal[s]
            for i, counts in reversed(history):
                z = -z
                data.append((i, counts, z))
            games += 1
            rows += len(history)
        data = data[-4096:]
        for _ in range(16):
            ids, counts, z = zip(*replay.choices(data, k=128))
            ids = torch.tensor(ids)
            pi = torch.tensor(counts, dtype=torch.float32)
            pi /= pi.sum(1, keepdim=True)
            out = net(X[ids])
            logp = out[:, :4].masked_fill(~legal[ids], -1e9).log_softmax(1)
            loss = -(pi*logp).sum(1).mean() + (out[:, 4].tanh() - torch.tensor(z)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        elapsed += perf_counter() - start
        if r in (rounds//4, rounds//2, rounds):
            checkpoints[r] = dict(visits=visits, rows=rows, games=games, seconds=elapsed,
                                  **evaluate(net, census and r == rounds))
    if return_model:
        return net
    return dict(seed=seed, arm=arm, decisions=len(test), states=len(moves), fixed_games=fixed_games,
                final_search_positions=len(test) if census else len(sample), checkpoints=checkpoints)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--census", action="store_true", help="evaluate final search on all nontrivial states")
    p.add_argument("--uniform", action="store_true", help="only evaluate uniform prior and zero value")
    p.add_argument("--games", type=int, default=0, help="games per round, overrides visit budget")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--visits", type=int, default=8192)
    args = p.parse_args()
    if min(args.workers, args.seeds, args.rounds, args.visits) < 1 or args.games < 0:
        p.error("workers, seeds, rounds and visits must be positive, games must be nonnegative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.uniform:
        init()
        net = nn.Linear(32, 5)
        nn.init.zeros_(net.weight)
        nn.init.zeros_(net.bias)
        with args.output.open("x") as f:
            print(json.dumps(evaluate(net, True)), file=f)
        return
    configs = [(s, arm, args.rounds, args.visits, args.census, args.games)
               for s in range(args.first_seed, args.first_seed + args.seeds)
               for arm in ("full", "short", "prefix", "block")]
    with args.output.open("x") as f, ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for row in pool.map(train, configs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row["seed"], row["arm"], row["checkpoints"][args.rounds], flush=True)


if __name__ == "__main__":
    main()
