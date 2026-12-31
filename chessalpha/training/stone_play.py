"""Batched PUCT / Gumbel self-play with optional regret-guided restarts."""

from collections import Counter
from random import Random

import torch

from ..bindings.stones import StoneGame
from ..bindings.stone_search import tree
from . import policy


class RegretPool:
    """Same priority, ranking and cold-start rules as pipeline/regret.hpp."""
    def __init__(self, cfg, entries):
        self.cfg = cfg
        self.entries = entries

    def sample(self, rng):
        if not self.entries or rng.random() >= self.cfg["rgsc_probability"]:
            return ()
        peak = max(self.entries.values())
        if not peak:
            return ()
        weights = [(r / peak)**(1/self.cfg["rgsc_temperature"]) for r in self.entries.values()]
        return rng.choices(list(self.entries), weights)[0]

    def record(self, opening, moves, targets, best):
        if opening:
            path, regret, source = opening, targets[0], "replay"
        elif best:
            _, regret, path = best
            source = "tree"
            if len(path) < len(moves) and tuple(moves[:len(path)]) == path:
                source, regret = "trajectory", targets[len(path)]
        elif len(moves) > 1:
            i = max(range(1, len(moves)), key=targets.__getitem__)
            path, regret, source = tuple(moves[:i]), targets[i], "bootstrap"
        else:
            return "none"
        if path in self.entries:
            if source != "tree":
                self.entries[path] += self.cfg["rgsc_alpha"] * (regret - self.entries[path])
        elif regret > 0 and not opening:
            self.entries[path] = regret
            if len(self.entries) > self.cfg["rgsc_capacity"]:
                del self.entries[min(self.entries, key=self.entries.get)]
        return source


def regret_targets(qs, rewards):
    total = 0.
    targets = [0.] * len(qs)
    for i in reversed(range(len(qs))):
        total += (qs[i] - rewards[i])**2
        targets[i] = total/(len(qs)-i)
    return targets


def _game(variant, cfg, rng, pool, start):
    opening = pool.sample(rng) if pool else ()
    game = StoneGame(variant, start=start, moves=opening)
    moves, samples, qs = [], [], []
    best = None

    def observe(board, pred):
        nonlocal best
        if board.history and "rgsc" in pred:
            value, rank = pred["rgsc"]
            if not best or rank > best[0]:
                best = rank, value, tuple(m for m, _, _ in board.history)

    while game.result == "*" and len(moves) < cfg["plies"]:
        planes, actions = game.observation()
        report = yield from tree(game, cfg, rng=rng, observe=observe if pool and not opening else None)
        target = torch.tensor([e["pi"] for e in report["visits"]])
        move = report["bestmove"]
        samples.append((torch.tensor(planes).view(*policy.SHAPES[variant][:3]),
                        torch.tensor(list(actions.values())), target, list(actions).index(move),
                        False, game.turn))
        moves.append(move)
        qs.append(report["value"])
        game.play(move)
    rows, source = [], "none"
    if game.result != "*":
        z = {"1-0": 1., "0-1": -1., "1/2-1/2": 0.}[game.result]
        rewards = [z if s[-1] == "w" else -z for s in samples]
        targets = regret_targets(qs, rewards)
        if pool:
            source = pool.record(opening, moves, targets, best)
        for i, sample in enumerate(samples):
            rows.append((*sample[:-1], rewards[i], len(samples)-i, targets[i]))
    return rows, dict(result=game.result, moves=moves, source=source, opening=opening)


@torch.no_grad()
def _predict(net, boards, ranked):
    planes, actions = zip(*(board.observation() for board in boards))
    x = torch.tensor(planes, device=next(net.parameters()).device).view(-1, *policy.SHAPES[net.variant][:3])
    h = net.body(x)
    logits = net.policy(h).cpu()
    wdl = net.value(h).softmax(1)
    values = (wdl[:, 0]-wdl[:, 2]).tolist()
    regrets = net.rgsc(h).tolist() if ranked else None
    for i, legal in enumerate(actions):
        p = logits[i, list(legal.values())].softmax(0).tolist()
        pred = dict(priors=dict(zip(legal, p)), value=values[i], policy_id="training")
        if ranked:
            pred["rgsc"] = regrets[i]
        yield pred


def collect(net, cfg, number, entries, stop, progress):
    net.eval()
    pool = RegretPool(cfg, entries) if cfg["rgsc"] else None
    ranked = bool(pool and int(net.rgsc.updates))
    rows, records = [], []
    batches = requests = 0
    # Use small waves so later games in this round can restart from earlier ones.
    width = min(cfg["batch"], cfg["games"], 32)
    if pool:
        width = min(width, max(1, cfg["games"]//2))
    for offset in range(0, cfg["games"], width):
        pending = {}
        for i in range(offset, min(offset+width, cfg["games"])):
            rng = Random(cfg["seed"] + number*cfg["games"] + i)
            job = _game(net.variant, cfg, rng, pool, cfg["starts"][i % len(cfg["starts"])])
            pending[job] = next(job)
        while pending:
            if stop():
                raise InterruptedError
            if batches % 128 == 0:
                progress(games=len(records), requests=requests, batches=batches, rows=len(rows))
            batches += 1
            requests += len(pending)
            predictions = _predict(net, list(pending.values()), ranked)
            for job, prediction in zip(list(pending), predictions):
                try:
                    pending[job] = job.send(prediction)
                except StopIteration as done:
                    samples, record = done.value
                    rows.extend(samples)
                    records.append(record)
                    del pending[job]
    stats = dict(requests=requests, batches=batches, rows=len(rows), algorithm=cfg["algorithm"],
                 moves=sum(len(g["moves"]) for g in records), results=dict(Counter(g["result"] for g in records)))
    if pool:
        sources = Counter(g["source"] for g in records)
        stats["rgsc_stats"] = dict(buffer=len(entries), labeled=len(rows),
                                   **{k: sources[k] for k in ("tree", "bootstrap", "trajectory", "replay")})
    return rows, records, stats
