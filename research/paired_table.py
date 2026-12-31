"""Finite-horizon sanity check of the tabular paired update on gravity Connect Three."""
import argparse
import json

import numpy as np
import torch

from chessalpha.training import paired
from .visit_blocks import connect3 as game


def gaps(rng, children, terminal, policy, first, repeats=2):
    """Sample complete paired games in parallel, sharing uniforms only within pairs."""
    greedy = np.eye(4)[policy.argmax(1)]
    cdf = np.cumsum([g * greedy + (1-g) * policy for g in (.2, .8)], axis=-1)
    cdf /= cdf[:, :, -1:]
    n = len(first)
    # Axes are repeat, role, root, forced alternative. The next player is the opponent.
    states = np.tile(first, (repeats, 2, 1, 1)).ravel()
    scores = np.empty(len(states))
    live = np.arange(len(states))
    for ply in range(1, 17):
        end = terminal[states]
        done = np.isfinite(end)
        scores[live[done]] = (1 + (-1)**ply * end[done])/2
        if done.all():
            delta = scores.reshape(repeats, 2, n, 2)
            return (delta[..., 0] - delta[..., 1]).mean((0, 1))
        live, states = live[~done], states[~done]
        role = (live // (2*n) % 2) ^ (1 - ply % 2)
        u = rng.random(repeats*2*n)[live // 2]
        action = (u[:, None] >= cdf[role, states, :3]).sum(1)
        states = children[states, action]
        if np.any(states < 0):
            raise AssertionError("illegal transition")
    raise AssertionError("Connect Three exceeded the game horizon")


def run(seed, rounds):
    game.init()
    rng = np.random.default_rng(seed)
    children = np.full((len(game.moves), 4), -1, dtype=int)
    for i, moves in enumerate(game.moves):
        for a, child in moves.items():
            children[i, a] = child
    legal = children >= 0
    terminal = np.array(game.terminal, dtype=float)
    roots = np.flatnonzero(legal.sum(1) > 1)
    policy = legal / legal.sum(1, keepdims=True).clip(min=1)
    policy[~legal.any(1)] = .25  # unused, keeps the CDF well-defined
    metrics = []
    for k in range(rounds+1):
        if k in (0, 1, 8, 32, 128, rounds):
            # This is the only point at which the minimax oracle enters.
            p = policy[game.test]
            bad = game.regret[game.test] > 0
            metrics.append(dict(round=k, suboptimal_mass=float((p * bad).sum(1).mean()),
                                greedy_error=float(bad[np.arange(len(p)), p.argmax(1)].mean())))
        if k == rounds:
            break
        a = policy[roots].argmax(1)
        random_keys = np.where(legal[roots], rng.random((len(roots), 4)), -1.)
        random_keys[np.arange(len(a)), a] = -1.
        b = random_keys.argmax(1)
        pairs = np.stack((a, b), 1)
        first = children[roots[:, None], pairs]
        diff = gaps(rng, children, terminal, policy, first)
        policy[roots] = paired.target(torch.from_numpy(policy[roots]), pairs, diff,
                                      step=.5/(1+k/32)**.75).numpy()
        # Remove accumulated floating-point drift near deterministic policies.
        policy[roots] /= policy[roots].sum(1, keepdims=True)
        if (policy[legal] <= 0).any() or not np.allclose(policy[roots].sum(1), 1):
            raise AssertionError("lost support or normalization")
    return dict(seed=seed, roots=len(roots), evaluation=len(game.test), metrics=metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=887)
    p.add_argument("--rounds", type=int, default=128)
    args = p.parse_args()
    print(json.dumps(run(args.seed, args.rounds), indent=2))
