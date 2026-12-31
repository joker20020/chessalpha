"""Measure learning on new Xiangqi winning moves without letting the model search."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from chessalpha.bindings import Runtime
from chessalpha.training import policy
from .trajectory import inputs, pack
from .visit_blocks.report import mean_ci


def board_key(snapshot):
    cells, color = snapshot["fen"].split()[:2]
    return min(cells, "/".join(row[::-1] for row in cells.split("/"))), color


def replay(rt, directory, seen):
    logs = list(map(json.loads, (directory/"log.jsonl").read_text().splitlines()))
    sums = {k: sum(l.get(k,0) for l in logs) for k in (
        "requests","batches","rows","checked","informative_rows","proofs","collect_s","fit_s",
        "calibration_requests","calibration_s")}
    games = Counter()
    moves = 0
    with (directory/"games.jsonl").open() as f:
        for line in f:
            game = json.loads(line)
            with rt.game("xiangqi") as g:
                for m in game["moves"]:
                    seen.add(board_key(g.snapshot()))
                    g.play(m)
                    moves += 1
                if game["result"] != g.snapshot()["result"]:
                    raise ValueError("game replay mismatch")
                games[game["result"]] += 1
    if sums["requests"]+sums["proofs"] != moves:
        raise ValueError("inference accounting mismatch")
    elapsed = sums["collect_s"]+sums["fit_s"]+sums["calibration_s"]
    return dict(sums, games=dict(games), seconds=elapsed, informative_per_s=sums["informative_rows"]/elapsed)


def independent_positions(rt, seen, count, seed):
    rng = random.Random(seed)
    positions = []
    obs = torch.empty(*policy.SHAPES["xiangqi"][:3])
    for _ in range(20*count):
        with rt.game("xiangqi") as g:
            for _ in range(768):
                legal, wins = g.encode_into(obs, check_wins=True)
                if not legal:
                    break
                if wins:
                    key = board_key(g.snapshot())
                    if key not in seen and len(wins) < len(legal):
                        seen.add(key)
                        positions.append((obs.clone(), torch.tensor(list(legal.values())),
                                          torch.tensor([m in wins for m in legal])))
                    break
                g.play(rng.choice(list(legal)))
        if len(positions) == count:
            return positions
    raise ValueError("insufficient new positions")


@torch.no_grad()
def measure(model, positions):
    net = policy.load_weights("xiangqi", model/"paired.pt").eval()
    obs, legal, wins = zip(*positions)
    ids, mask = pack(legal)
    win = torch.nn.utils.rnn.pad_sequence(wins, batch_first=True)
    logits = torch.cat([inputs(net,x)[0] for x in torch.stack(obs).split(64)])
    p = logits.gather(1,ids).masked_fill(~mask, -torch.inf).softmax(1)
    correct = win[torch.arange(len(p)),p.argmax(1)]
    return correct.double().numpy(), (p*win).sum(1).double().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--seed", type=int, default=193108)
    args = p.parse_args()
    torch.set_num_threads(2)
    seen = set()
    with Runtime() as rt:
        stats = {d.name: replay(rt,d,seen) for d in args.directories}
        excluded = len(seen)
        positions = independent_positions(rt,seen,args.count,args.seed)
    init = {}
    for d in args.directories:
        seed = json.loads((d/"config.json").read_text())["args"]["seed"]
        initial_hit, initial_mass = measure(d/"initial",positions)
        if seed in init and not all((a == b).all() for a,b in zip((initial_hit,initial_mass),init[seed])):
            raise ValueError("unmatched initial networks")
        init[seed] = initial_hit, initial_mass
        hits, mass = measure(d/"final",positions)
        stats[d.name].update(training_seed=seed, initial_hit=int(initial_hit.sum()),
                             initial_mass=float(initial_mass.mean()), hit=int(hits.sum()), mass=float(mass.mean()),
                             hit_gain=mean_ci(hits-initial_hit), mass_gain=mean_ci(mass-initial_mass))
    print(json.dumps(dict(seed=args.seed, count=args.count, excluded=excluded, runs=stats),indent=2))


if __name__ == "__main__":
    main()
