"""Small paired CPU check of Gumbel with and without RGSC. Uses temporary jobs."""
import argparse
import json
from shutil import copyfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import UUID

from chessalpha.app.matches import Match
from chessalpha.training import league, registry


def trial(args, seed, guided):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        home = root / "xiangqi"
        shape = dict(model_channels=8, model_blocks=1, se_ratio=4, compact_policy=True,
                     policy_channels=4, value_channels=2, value_hidden=16, wdl=True, moves_left=True)
        if args.candidate != "scratch":
            # Copy one immutable local version, never create jobs in the live league.
            source = registry.version_dir(args.root / "xiangqi", args.candidate)
            destination = registry.version_dir(home, args.candidate)
            destination.mkdir(parents=True)
            for name in ("version.json", *registry.FILES["policy"]):
                copyfile(source / name, destination / name)
            registry.verify(home, args.candidate, "policy")
            shape = dict(lr=.0001)
        # The native seed includes the job ID. Match IDs across the two
        # isolated directories without changing the production ID generator.
        with patch.object(league, "uuid4", return_value=UUID(int=seed + 1)):
            uid = league.create(
                home, "rounds", candidate=args.candidate, algorithm="gumbel", rgsc=guided, **shape,
                rounds=args.rounds, games=args.games, active=1, threads=1, train_threads=1,
                simulations=args.simulations, plies=512, batch=32, updates_per_round=args.updates,
                skip_eval=True, warmup_steps=0, device="cpu", seed=seed,
            )
        start = perf_counter()
        result = league.execute(home, uid)
        elapsed = perf_counter() - start
        rounds = [registry.read(league.job_dir(home, uid) / str(i+1) / "result.json")
                  for i in range(args.rounds)]
        players = [dict(mode="puct", algorithm="gumbel", policy=result["candidate"],
                        simulations=args.simulations), dict(mode="ab", depth=1)]
        series = Match(root, dict(variant="xiangqi", games=2*args.pairs, threads=1, time_ms=3000,
                                  plies=256, players=players))
        series.start()
        try:
            series.worker.join()
            if series.data["state"] != "done":
                raise RuntimeError(series.data.get("error", "match did not finish"))
        finally:
            series.close()
        return dict(seed=seed, rgsc=guided, seconds=round(elapsed, 3),
                    **{k: sum(r[k] for r in rounds) for k in ("games", "rows", "steps", "simulations", "truncated")},
                    inferences=sum(sum(r["inference_rows"]) for r in rounds),
                    restarts=sum(r.get("rgsc_stats", {}).get("replay", 0) for r in rounds),
                    wins=series.data["wins"][0], losses=series.data["wins"][1],
                    draws=series.data["draws"], unfinished=series.data["truncated"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    counts = dict(seeds=6, rounds=3, games=8, simulations=8, updates=8, pairs=1)
    for key, default in counts.items():
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--candidate", default="scratch")
    parser.add_argument("--root", type=Path, default=league.default_root())
    args = parser.parse_args()
    if min(getattr(args, k) for k in counts) < 1 or args.pairs > 20:
        parser.error("all counts must be positive and pairs cannot exceed 20")
    # Warm up PyTorch/ORT and alternate execution order to limit timing bias.
    trial(argparse.Namespace(rounds=1, games=1, simulations=2, updates=1, pairs=1, candidate="scratch"), 675, True)
    for i in range(args.seeds):
        for guided in (bool(i % 2), not i % 2):
            print(json.dumps(trial(args, 676+i, guided)), flush=True)


if __name__ == "__main__":
    main()
