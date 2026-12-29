"""Prepare games, train NNUE or export a checkpoint."""

import argparse
import json
from pathlib import Path

from . import settings
from .data import prepare


def report(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare", help="annotate JSON, JSONL, SQLite or CA-DATA shards")
    fit = commands.add_parser("train", help="fit a network and save a checkpoint")
    out = commands.add_parser("export", help="export and verify CA-NNUE v1/v2/v3")
    for p in (data, fit):
        p.add_argument("variant", choices=["chess", "xiangqi"])
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--seed", type=int, default=42)
    data.add_argument("source", type=Path)
    data.add_argument("output", type=Path)
    data.add_argument("--depth", type=int, default=3, help="0 uses results only")
    data.add_argument("--teacher", type=Path)
    data.add_argument("--cache", type=Path, help="reuse completed games from this SQLite file")
    data.add_argument("--label-games", type=int, default=0, help="limit labelled games, 0 for all")
    data.add_argument("--valid", type=float, default=0.1, help="validation game fraction")
    fit.add_argument("shard", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--batch", type=int, default=256)
    fit.add_argument("--epochs", type=int, default=10, help="target total epochs")
    fit.add_argument("--lr", type=float, default=0.003)
    fit.add_argument("--beta", type=float, default=0.7)
    fit.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    fit.add_argument("--train-gpu", type=int, default=0)
    fit.add_argument("--train-gpus", type=int, default=1)
    fit.add_argument("--resume", action="store_true")
    for key in settings.NNUE_KEYS:
        spec = settings.FIELDS[key]
        arg = {"type": int} if "min" in spec else {"action": argparse.BooleanOptionalAction}
        fit.add_argument("--" + key.replace("_", "-"), **arg, help=spec["label"])
    fit.add_argument("--save-every", type=int, default=0, help="also save every N optimizer steps")
    fit.add_argument(
        "--save-epochs", type=int, default=1, help="save every N epochs and at completion"
    )
    for key in settings.AB_KEYS:
        spec = settings.FIELDS[key]
        flag = "--" + key.replace("_", "-")
        if "min" in spec:
            data.add_argument(flag, type=int, default=spec["default"], help=spec["label"])
        else:
            data.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=spec["default"],
                help=spec["label"],
            )
    for key in (
        "keep_checkpoints",
        "warmup_steps",
        "weight_decay",
        "grad_clip",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
    ):
        spec = settings.FIELDS[key]
        fit.add_argument(
            "--" + key.replace("_", "-"),
            type=int if spec["integer"] else float,
            default=spec["default"],
            help=spec["label"],
        )
    out.add_argument("checkpoint", type=Path)
    out.add_argument("output", type=Path)
    args = vars(cli.parse_args())
    mode = args.pop("command")
    try:
        if mode == "prepare":
            search_options = {k: args.pop(k) for k in settings.AB_KEYS}
            summary = prepare(**args, search_options=search_options)
            summary["games"] = len(summary["games"])
            report(summary)
        else:
            from .nnue import export_checkpoint, train

            if mode == "train":
                shape = {k: args.pop(k) for k in settings.NNUE_KEYS}
                train(**args, architecture={k: v for k, v in shape.items() if v is not None}, progress=report)
            else:
                report(export_checkpoint(**args))
    except ImportError as exc:
        cli.error(f"install the train or cuda dependency group ({exc})")
    except (OSError, KeyError, RuntimeError, ValueError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
