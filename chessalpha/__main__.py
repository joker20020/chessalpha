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
    parser.add_argument("--search", type=int, metavar="DEPTH", help="AB or hybrid review depth")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--nnue", type=Path, help="CA-NNUE v1/v2/v3 deployment weights")
    parser.add_argument("--nnue-int8", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--time-ms", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=0)
    parser.add_argument("--no-lmr", action="store_true")
    parser.add_argument("--policy", type=Path, help="CA-PV ONNX model")
    parser.add_argument("--mode", choices=("ab", "puct", "hybrid"))
    parser.add_argument("--profile", choices=("play", "eval", "selfplay"), default="play")
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--virtual-loss", type=float, default=1)
    parser.add_argument("--moves-left-bonus", type=float, default=.03, help="prefer shorter wins and longer losses (0 to 0.2)")
    parser.add_argument("--draw-bias", type=float, default=0., help="root draw preference (-0.5 to 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap", action="store_true", help="allow uniform priors with static value"
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--batch-us", type=int, default=500)
    parser.add_argument("--inference-gpu", type=int, default=-1, help="visible CUDA index, -1 for CPU")
    parser.add_argument("--ab-nodes", type=int, default=100000)
    args = parser.parse_args()
    mode = args.mode or (
        "hybrid" if args.policy or args.bootstrap or args.profile == "selfplay" else "ab"
    )
    if mode == "ab" and (args.bootstrap or args.profile == "selfplay"):
        parser.error("selfplay and bootstrap require tree search")
    if mode != "ab" and args.nodes:
        parser.error("use --ab-nodes for hybrid search")
    if args.divide and args.perft is None:
        parser.error("--divide requires --perft")
    if args.undo < 0:
        parser.error("--undo cannot be negative")
    try:
        fen = args.fen_file.read_text(encoding="utf-8-sig").strip() if args.fen_file else args.fen
        with (
            Runtime(
                threads=args.threads,
                policies={args.variant: args.policy} if args.policy else {},
                batch_size=args.batch_size,
                batch_us=args.batch_us,
                inference_gpu=args.inference_gpu,
                models={args.variant: args.nnue} if args.nnue else {},
            ) as runtime,
            runtime.game(args.variant, start=fen, moves=args.moves) as game,
        ):
            for _ in range(args.undo):
                game.undo()
            result = game.snapshot()
            if args.perft is not None:
                result["perft"] = game.perft(args.perft, divide=args.divide)
            if args.search is not None or args.mode or mode != "ab":
                settings = (
                    {"nodes": args.nodes}
                    if mode == "ab"
                    else {
                        "profile": args.profile,
                        "simulations": args.simulations,
                        "virtual_loss": args.virtual_loss,
                        "fusion": {"tree": {"moves_left_bonus": args.moves_left_bonus, "draw_bias": args.draw_bias}},
                        "seed": args.seed,
                        "bootstrap": args.bootstrap,
                        "ab_nodes": args.ab_nodes,
                    }
                )
                if args.nnue_int8 is not None:
                    settings["nnue_int8"] = args.nnue_int8
                with game.search(
                    mode=mode,
                    depth=args.search if args.search is not None else 4,
                    time_ms=args.time_ms,
                    lmr=not args.no_lmr,
                    **settings,
                ) as job:
                    while not job.wait(100):
                        pass
                    result["search"] = job.poll()
                    if result["search"]["state"] == "failed":
                        raise EngineError(result["search"]["stop_reason"])
            print(json.dumps(result, indent=2))
    except (OSError, EngineError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
