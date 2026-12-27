"""Command-line access to game snapshots and native perft."""

import argparse
import json
from pathlib import Path

from .bindings import EngineError, Runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("chess", "xiangqi"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fen", default="startpos")
    source.add_argument("--fen-file", type=Path, help="UTF-8 file containing one FEN")
    parser.add_argument("--moves", nargs="+", default=[])
    parser.add_argument("--undo", type=int, default=0, help="number of half-moves to take back")
    parser.add_argument("--perft", type=int, choices=range(7))
    parser.add_argument("--divide", action="store_true", help="report counts per root move")
    parser.add_argument("--search", type=int, metavar="DEPTH", help="search with Alpha-Beta")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--nnue", type=Path, help="CA-NNUE v1 deployment weights")
    parser.add_argument("--time-ms", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=0)
    parser.add_argument("--no-lmr", action="store_true")
    args = parser.parse_args()
    if args.divide and args.perft is None:
        parser.error("--divide requires --perft")
    if args.undo < 0:
        parser.error("--undo cannot be negative")
    try:
        fen = args.fen_file.read_text(encoding="utf-8-sig").strip() if args.fen_file else args.fen
        with (
            Runtime(
                threads=args.threads, models={args.variant: args.nnue} if args.nnue else {}
            ) as runtime,
            runtime.game(args.variant, start=fen, moves=args.moves) as game,
        ):
            for _ in range(args.undo):
                game.undo()
            result = game.snapshot()
            if args.perft is not None:
                result["perft"] = game.perft(args.perft, divide=args.divide)
            if args.search is not None:
                with game.search(
                    depth=args.search, time_ms=args.time_ms, nodes=args.nodes, lmr=not args.no_lmr
                ) as job:
                    while not job.wait(100):
                        pass
                    result["search"] = job.poll()
            print(json.dumps(result, indent=2))
    except (OSError, EngineError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
