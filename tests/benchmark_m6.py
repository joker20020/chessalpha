"""Release measurements. Use one directory with <variant>.nnue and <variant>.onnx."""

import argparse
import itertools
import json
import math
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

from chessalpha.bindings import Runtime
from chessalpha.training.registry import digest, read

VARIANTS = ("chess", "xiangqi")
MODES = ("AB", "PUCT", "B", "B+D")
OPENINGS = {
    "chess": [[], ["e2e4", "c7c5"], ["d2d4", "d7d5", "c2c4", "e7e6"]],
    "xiangqi": [[], ["b2e2", "b9c7"], ["h2e2", "h9g7", "h0g2", "i9h9"]],
}
MATES = {
    "chess": [
        "7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
        "7k/5K2/8/8/8/8/8/R7 w - - 0 1",
        "8/8/8/8/8/5k2/4q3/7K b - - 0 1",
        "k7/8/1K6/8/8/8/6R1/8 w - - 0 1",
    ],
    "xiangqi": [
        "4k4/9/3R1R3/9/9/9/9/9/9/3K5 w - - 0 1",
        "4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1",
        "3k5/4a4/9/9/4R4/9/9/9/9/5K3 w - - 2 2",
        "5k3/9/3RR4/9/9/9/9/9/9/3K5 w - - 0 1",
    ],
}
END = {
    "chess": "8/4k3/8/2p5/3P4/5K2/8/8 w - - 0 1",
    "xiangqi": "4k4/9/9/5P3/9/9/9/3p5/9/3K5 w - - 0 1",
}


def runtime(folder, v, threads=8, batch=4, us=0):
    return Runtime(
        threads=threads,
        models={v: folder / (v + ".nnue")},
        policies={v: folder / (v + ".onnx")},
        batch_size=batch,
        batch_us=us,
    )


def play(game, mode, threads, ms=0):
    opts = {"mode": "ab", "depth": 64, "nodes": 0 if ms else 12000}
    if mode != "AB":
        opts = {
            "mode": "puct" if mode == "PUCT" else "hybrid",
            "profile": "play" if mode == "B+D" else "eval",
            "simulations": 1000000 if ms else 128,
        }
    start = time.perf_counter()
    with game.search(threads=threads, time_ms=ms, **opts) as job:
        if not job.wait(60000):
            raise TimeoutError(mode)
        r = job.poll()
    wall = round((time.perf_counter() - start) * 1000, 3)
    if r["state"] != "done" or r["bestmove"] not in game.snapshot()["legal_moves"]:
        raise ValueError((mode, wall, r["state"], r["stop_reason"], r["bestmove"]))
    result = {
        k: r[k]
        for k in (
            "bestmove",
            "champion",
            "nodes",
            "simulations",
            "elapsed_ms",
            "effective_batch",
            "d_reason",
            "stop_reason",
        )
        if k in r
    }
    if not ms:
        assert result.get("simulations", result["nodes"]) == (12000 if mode == "AB" else 128)
    return dict(result, mode=mode, threads=threads, wall_ms=wall)


def scaling(engine, v, reps):
    rows = []
    for i, moves in enumerate(OPENINGS[v]):
        with engine.game(v, moves=moves) as game:
            for mode in MODES:
                for n in (1, 2, 4, 8):
                    play(game, mode, n)
                for turn in range(reps):
                    for n in (1, 2, 4, 8) if turn % 2 == 0 else (8, 4, 2, 1):
                        rows.append(dict(position=i, rep=turn, **play(game, mode, n)))
    return rows


def selfplay(folder, v, reps):
    rows = []
    layouts = [(a, 1.0, 4, 0) for a in (8, 4, 2, 1)] + [
        (4, 0.0, 4, 0),
        (4, 2.0, 4, 0),
        (4, 1.0, 4, 250),
        (4, 1.0, 4, 500),
        (4, 1.0, 1, 0),
        (4, 1.0, 8, 0),
    ]
    starts = ["startpos", MATES[v][0], END[v], MATES[v][1]]
    for active, loss, batch, us in layouts:
        print(v, active, loss, batch, us, flush=True)
        with runtime(folder, v, batch=batch, us=us) as rt:
            for turn in range(-1, reps):
                with tempfile.TemporaryDirectory() as tmp:
                    t = time.perf_counter()
                    with rt.selfplay(
                        v,
                        tmp,
                        request_id="m6-" + str(turn),
                        games=8,
                        simulations=16,
                        starts=starts,
                        max_plies=16,
                        parallel={
                            "active_games": active,
                            "workers_per_tree": 8 // active,
                            "virtual_loss": loss,
                        },
                    ) as job:
                        if not job.wait(120000):
                            raise TimeoutError("generation")
                        r = job.poll()
                    elapsed = time.perf_counter() - t
                    if r["state"] != "done":
                        raise RuntimeError(r["stop_reason"])
                    manifest = read(Path(tmp) / "manifest.json")
                    assert r["games"] == 8 and manifest["complete"]
                    valid = sum(g["rows"] for g in manifest["games"] if g["result"] != "*")
                    if turn >= 0:
                        rows.append(
                            {
                                "active": active,
                                "loss": loss,
                                "batch": batch,
                                "us": us,
                                "rep": turn,
                                "seconds": round(elapsed, 6),
                                "rows": r["rows"],
                                "valid": valid,
                                "simulations": r["simulations"],
                                "known_per_hour": round(valid * 3600 / elapsed),
                                "rows_per_hour": round(r["rows"] * 3600 / elapsed),
                            }
                        )
    return rows


def quality(engine, v, ms):
    tactics = []
    for mode in MODES:
        with engine.game(v) as g:
            play(g, mode, 1)
        for i, fen in enumerate(MATES[v]):
            with engine.game(v, start=fen) as g:
                r = play(g, mode, 1, ms)

                def wins(move):
                    g.play(move)
                    ok = g.snapshot()["result"] in ("1-0", "0-1")
                    g.undo()
                    return ok

                tactics.append(
                    dict(
                        r,
                        position=i,
                        correct=wins(r["bestmove"]),
                        before=wins(r.get("champion", r["bestmove"])),
                    )
                )
    games = []
    for pair in itertools.combinations(MODES, 2):
        for start in ("startpos", END[v], MATES[v][0]):
            for seats in (pair, pair[::-1]):
                moves = []
                with engine.game(v, start=start) as g:
                    for ply in range(48):
                        r = play(g, seats[ply % 2], 1, ms)
                        moves.append(r)
                        g.play(r["bestmove"])
                        result = g.snapshot()["result"]
                        if result != "*":
                            break
                games.append({"start": start, "seats": seats, "result": result, "moves": moves})
    return {"ms": ms, "tactics": tactics, "games": games}


def summarize(report):
    result = {}
    for mode in MODES:

        def times(n, mode=mode):
            return [
                r["wall_ms"]
                for r in report.get("scaling", [])
                if r["threads"] == n and r["mode"] == mode
            ]

        data = {}
        if times(1):
            data["speedup"] = [round(sum(times(1)) / sum(times(n)), 3) for n in (1, 2, 4, 8)]
        if "quality" in report:
            q = report["quality"]
            tasks = [r for r in q["tactics"] if r["mode"] == mode]
            games = [g for g in q["games"] if mode in g["seats"]]
            rows = [r for g in games for r in g["moves"] if r["mode"] == mode]
            changes = [r for r in rows if r.get("champion", r["bestmove"]) != r["bestmove"]]
            wdl = [0] * 4
            for g in games:
                score = g["result"]
                idx = (
                    3
                    if score == "*"
                    else 1
                    if score == "1/2-1/2"
                    else 0
                    if (score == "1-0") == (g["seats"][0] == mode)
                    else 2
                )
                wdl[idx] += 1
            data.update(
                tactics=sum(r["correct"] for r in tasks),
                gain=sum(int(r["correct"]) - r["before"] for r in tasks),
                wdl_truncated=wdl,
                changes=len(changes),
                samples=len(rows),
                simulations=sum(r.get("simulations", 0) for r in rows),
                p95=sorted(r["wall_ms"] for r in rows)[math.ceil(0.95 * len(rows)) - 1],
                over_budget=sum(r["wall_ms"] > q["ms"] for r in rows),
                late=sum(r["wall_ms"] > q["ms"] + 5 for r in rows),
            )
        result[mode] = data
    groups = {}
    for r in report.get("selfplay", []):
        groups.setdefault(str((r["active"], r["loss"], r["batch"], r["us"])), []).append(r)
    result["selfplay"] = {
        k: [
            round(statistics.median(r[m] for r in group), 3)
            for m in ("seconds", "rows_per_hour", "known_per_hour")
        ]
        for k, group in groups.items()
    }
    return result


def save_report(output, variant, report):
    """One record per timing, including every move in a paired match."""
    report["summary"] = summarize(report)
    path = output / variant
    path.mkdir(exist_ok=True, parents=True)
    header = {k: report[k] for k in ("platform", "processors", "models", "summary")}
    header.update(
        openings=OPENINGS[variant],
        tactics=MATES[variant],
        budget_ms=report.get("quality", {}).get("ms"),
    )
    (path / "summary.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf8")
    tables = {k: report[k] for k in ("scaling", "selfplay") if k in report}
    if "quality" in report:
        q = report["quality"]
        tables["tactics"] = q["tactics"]
        tables["games"] = [{k: g[k] for k in ("start", "seats", "result")} for g in q["games"]]
        tables["moves"] = [
            dict(game=i, ply=j, **r)
            for i, g in enumerate(q["games"])
            for j, r in enumerate(g["moves"])
        ]
    for name, rows in tables.items():
        with (path / (name + ".jsonl")).open("w", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, default=Path("runs/m6/models"))
    cli.add_argument("--output", type=Path, default=Path("runs/m6/results"))
    cli.add_argument("--reps", type=int, default=3)
    cli.add_argument("--ms", type=int, default=35)
    cli.add_argument(
        "--tests",
        nargs="+",
        choices=("selfplay", "scaling", "quality"),
        default=["scaling", "selfplay", "quality"],
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        report = {
            "platform": platform.platform(),
            "processors": os.cpu_count(),
            "models": {s: digest(args.models / (v + s)) for s in (".nnue", ".onnx")},
        }
        for test in args.tests:
            print(v, test, flush=True)
            if test == "selfplay":
                report[test] = selfplay(args.models, v, args.reps)
            else:
                with runtime(args.models, v) as engine:
                    report[test] = (
                        scaling(engine, v, args.reps)
                        if test == "scaling"
                        else quality(engine, v, args.ms)
                    )
            save_report(args.output, v, report)
            print(report["summary"], flush=True)
