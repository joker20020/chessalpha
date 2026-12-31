"""Single-trajectory paired policy improvement, from random or pretrained weights."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from chessalpha.training import policy, settings
from chessalpha.training.trajectory import collect, inputs, network, pack, training_optimizer, update


def save(net, directory):
    directory.mkdir()
    state = net.state_dict()
    torch.save(state, directory/"paired.pt")
    torch.save(state, directory/"weights.pt")
    return policy.export(net, directory/"model.onnx")


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed+1)
    shape = dict(settings.PX0_NETWORK, model_channels=args.width, model_blocks=args.blocks)
    net = network(args.variant, initial=args.initial, **shape)
    args.output.mkdir(parents=True, exist_ok=False)
    initial = save(net, args.output/"initial")
    config = dict(args=vars(args), initial=initial, parameters=sum(p.numel() for p in net.parameters()))
    (args.output/"config.json").write_text(json.dumps(config, indent=2, default=str))
    optimizer = training_optimizer(net, args.lr)
    with (args.output/"log.jsonl").open("x") as log, (args.output/"games.jsonl").open("x") as f:
        for index in range(args.rounds):
            start = perf_counter()
            rows, games, stats = collect(net, args.games, args.plies, rng, check_wins=args.check_wins)
            stats.update(round=index+1, collect_s=perf_counter()-start)
            for game in games:
                print(json.dumps(dict(game, round=index+1)), file=f)
            f.flush()
            if not rows:
                raise ValueError("no completed games, increase the ply limit")
            start = perf_counter()
            stats.update(update(net, optimizer, rows, args, rng))
            stats["fit_s"] = perf_counter()-start
            if index == args.rounds-1:
                stats["export"] = save(net, args.output/"final")
            print(json.dumps(stats), file=log, flush=True)
            print(stats, flush=True)
            del rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--initial", type=Path, help="optional weights.pt or paired.pt")
    p.add_argument("--check-wins", action="store_true", help="adjudicate immediate wins before inference")
    p.add_argument("--variant", choices=tuple(policy.SHAPES), default="xiangqi")
    for name, value in dict(width=settings.PX0_NETWORK["model_channels"], blocks=settings.PX0_NETWORK["model_blocks"], threads=3, games=32, rounds=3, batch=128,
                            plies=768, seed=3827).items():
        p.add_argument("--"+name, type=int, default=value)
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--step", type=float, default=1.)
    args = p.parse_args()
    if (min(args.games, args.plies, args.threads, args.rounds, args.batch) <= 0
            or not 0 < args.lr <= 1 or not 0 < args.step <= 1):
        p.error("invalid trajectory settings")
    run(args)
