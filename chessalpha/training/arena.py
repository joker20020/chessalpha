"""Fixed openings, reversed colours and paired uncertainty for policy promotion."""

from contextlib import ExitStack
from time import perf_counter

from ..bindings import Runtime
from . import settings
from .registry import models, read, verify, write

TACTICS = {
    "chess": "7k/8/5KQ1/8/8/8/8/8 w - - 0 1",
    "xiangqi": "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1",
}


def direct_move(prediction):
    priors = prediction.get("priors")
    if not priors:
        raise ValueError("策略直出需要可用的策略模型和合法着法")
    return max(priors, key=priors.get)


def direct_policy(game):
    """One policy call on the current board, shared by matches and dataset evaluation."""
    start = perf_counter()
    prediction = game.policy()
    move = direct_move(prediction)
    return dict(state="done", bestmove=move, policy_id=prediction["policy_id"],
                model_id=prediction["policy_id"], root_q=prediction["value"],
                requests=1, simulations=0, wdl=prediction.get("wdl"),
                moves_left=prediction.get("moves_left"),
                rgsc=prediction.get("rgsc") if prediction.get("rgsc_ready") else None,
                action_wdl=prediction.get("action_wdl", {}).get(move),
                elapsed_ms=(perf_counter()-start)*1000)


def engine(home, selection, threads=1, config=None, *, initial=None):
    paths = models(home, selection)
    if initial is not None:
        paths["policy"] = initial
    return engine_from_paths(home, paths, threads, config)


def engine_from_paths(home, paths, threads, config=None):
    config = config or settings.defaults("policy")
    return Runtime(
        threads=threads,
        models={home.name: paths["nnue"]} if "nnue" in paths else {},
        policies={home.name: paths["policy"]} if "policy" in paths else {},
        batch_size=config["inference_batch"] or min(threads, 8),
        batch_us=config["batch_us"],
        inference_gpu=config["inference_gpu"],
        inference_gpus=config.get("inference_gpus", 1),
        queue_size=config["queue_size"],
    )


def identity(home, selection):
    return {
        kind: verify(home, key, kind)["id"] if key else default
        for kind, key, default in (
            ("policy", selection["policy"], "bootstrap"),
            ("nnue", selection["nnue"], "classical-v1"),
        )
    }


def openings(runtime, variant, count):
    # Interleave all first moves before revisiting one with a different reply.
    with runtime.game(variant) as game:
        lines = []
        firsts = sorted(m for m in game.snapshot()["legal_moves"] if m != "pass")
        for first in firsts[:count]:
            game.play(first)
            lines.extend(
                (i, first, move) for i, move in enumerate(sorted(game.snapshot()["legal_moves"])) if move != "pass"
            )
            game.undo()
    starts = [[a, b] for _, a, b in sorted(lines)[:count]]
    # Preserve the exact two-ply schedule for existing jobs. Extend it breadth
    # first for evaluations requesting more pairs than two-ply openings.
    cursor = 0
    while len(starts) < count:
        if cursor == len(starts):
            raise ValueError("not enough distinct openings")
        prefix = starts[cursor]
        cursor += 1
        with runtime.game(variant, moves=prefix) as game:
            for move in sorted(game.snapshot()["legal_moves"]):
                game.play(move)
                if game.snapshot()["result"] == "*":
                    starts.append([*prefix, move])
                game.undo()
                if len(starts) == count:
                    break
    return starts


def limits(mode, ms, simulations):
    if mode not in settings.FIELDS["eval_budget"]["choices"]:
        raise ValueError("评测预算无效")
    return (0 if mode == "simulations" else ms, 0 if mode == "time" else simulations)


def check_budget(report, mode, simulations):
    if mode == "simulations" and report.get("simulations") != simulations:
        raise RuntimeError(f'固定模拟未完成，实际 {report.get("simulations", 0)}/{simulations}，停止原因 {report["stop_reason"]}')
    if mode == "time" and (report.get("stop_reason") != "time" or not report.get("simulations")):
        raise RuntimeError(f'限时评测未完成有效搜索，停止原因 {report["stop_reason"]}，请检查时限和树内存')


def choose(game, ids, ms, stop, config, stats=None):
    if stop():
        raise InterruptedError
    # The tactical suite always passes zero ms and has its own visit count.
    mode = config.get("eval_budget", "both") if ms else "both"
    ms, count = limits(mode, ms, config["eval_simulations"] if ms else config["tactical_simulations"])
    with game.search(
        mode="puct" if config.get("selfplay_eval") == "pure" else "hybrid",
        profile="eval",
        bootstrap=ids["policy"] == "bootstrap",
        time_ms=ms,
        simulations=count,
        threads=config["eval_threads"],
        **settings.search(config, evaluation=True),
    ) as job:
        while not job.wait(100):
            if stop():
                raise InterruptedError
        report = job.poll()
    if (
        report["state"] != "done"
        or report["policy_id"] != ids["policy"]
        or report["model_id"] != (ids["policy"] if getattr(game, "variant", None) in ("go", "gomoku") else ids["nnue"])
        or report["plan"]["exploration"]
        or report["bestmove"] not in game.snapshot()["legal_moves"]
        or not report["simulations"]
    ):
        raise RuntimeError("invalid arena search: " + report["stop_reason"])
    check_budget(report, mode, count)
    if stats is not None:
        stats["moves"] += 1
        stats["simulations"] += report["simulations"]
        stats["elapsed_ms"] += report["elapsed_ms"]
    return report["bestmove"]


def duel(engines, ids, variant, opening, first, ms, plies, stop, config):
    with ExitStack() as stack:
        games = [stack.enter_context(e.game(variant, moves=opening)) for e in engines]
        moves = []
        stats = [dict(moves=0, simulations=0, elapsed_ms=0) for _ in engines]
        for i in range(plies):
            side = first ^ (i % 2)
            move = choose(games[side], ids[side], ms, stop, config, stats[side])
            moves.append(move)
            for game in games:
                game.play(move)
            snap = games[side].snapshot()
            if snap["result"] != "*":
                break
        result = snap["result"]
        score = 0.5 if result in ("*", "1/2-1/2") else float((result == "1-0") == (first == 1))
        return {
            "candidate_first": bool(first),
            "stats": stats,
            "moves": moves,
            "result": result,
            "score": score,
            "reason": snap["reason"] if result != "*" else "truncated",
        }


def summarize(pairs, tactical, min_pairs=100, min_score=0.5):
    import numpy as np

    games = [g for pair in pairs for g in pair["games"]]
    scores = [g["score"] for g in games]
    samples = np.array(scores).reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(42)
    # Limit peak memory without changing the seeded sequence of bootstrap draws.
    means = np.empty(4096)
    block = max(1, 1_000_000 // len(samples))
    for start in range(0, len(means), block):
        part = means[start:start+block]
        part[:] = rng.choice(samples, size=(len(part), len(samples))).mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975]).tolist()
    truncated = sum(g["result"] == "*" for g in games)
    return {
        "pairs": len(pairs),
        "wins": scores.count(1),
        "losses": scores.count(0),
        "draws": scores.count(0.5) - truncated,
        "truncated": truncated,
        "score": float(samples.mean()),
        "ci": [lower, upper],
        "tactical": tactical,
        "eligible": len(pairs) >= min_pairs
        and lower > min_score
        and not truncated
        and (not tactical or tactical[1] >= tactical[0]),
    }


def evaluate(home, baseline, candidate, path, config, progress, stop):
    variant = home.name
    entries = [baseline, {**baseline, "policy": candidate}]
    ids = [identity(home, s) for s in entries]
    with ExitStack() as stack:
        # Each side owns a runtime and only one tree. Waiting for a larger
        # batch than its worker count can consume an entire short move clock.
        evaluation = {
            **config,
            "inference_gpus": 1,
            "inference_batch": (config["inference_batch"] or 32) if config.get("algorithm", "") in ("athenan", "athenan_plus", "rcas")
                               else min(config["inference_batch"] or 8, config["eval_threads"]),
        }
        stones = variant in ("go", "gomoku")
        if stones:
            evaluation.update(inference_batch=min(64, config["inference_batch"] or 8), eval_threads=1)
        engines = [
            stack.enter_context(engine(home, s, evaluation["eval_threads"], evaluation))
            for s in entries
        ]
        tactical = []
        for runtime, model in zip(engines, ids):
            if stones:
                if model["policy"] != "bootstrap":
                    with runtime.game(variant) as game:
                        game.policy()  # Warm up the model before the first timed search.
            else:
                with runtime.game(variant, start=TACTICS[variant]) as game:
                    game.play(choose(game, model, 0, stop, config))
                    tactical.append(int(game.snapshot()["result"] == "1-0"))
        starts = openings(engines[0], variant, config["pairs"])
        spec = {
            "models": ids,
            "ms": config["eval_ms"],
            "plies": config["eval_plies"],
            "openings": starts,
        }
        if config.get("parameters", 1) > 1:
            spec.update(
                search=settings.search(config, evaluation=True),
                threads=config["eval_threads"],
                simulations=config["eval_simulations"],
                tactical_simulations=config["tactical_simulations"],
            )
        mode = config.get("eval_budget", "both")
        if mode != "both":
            spec["budget"] = mode
            spec["ms"], spec["simulations"] = limits(mode, config["eval_ms"], config["eval_simulations"])
        if config["inference_gpu"] >= 0:
            spec["inference_gpu"] = config["inference_gpu"]
            if stones or mode != "both":
                spec["inference_batch"] = evaluation["inference_batch"]
        log = read(path, {"spec": spec, "pairs": []})
        if log["spec"] != spec:
            raise ValueError("arena configuration changed")
        pairs = log["pairs"]
        for opening in starts[len(pairs) :]:
            games = [
                duel(engines, ids, variant, opening, f, config["eval_ms"], spec["plies"], stop, config)
                for f in (1, 0)
            ]
            pairs.append({"opening": opening, "games": games})
            write(path, log)
            progress(pairs_done=len(pairs))
    result = summarize(pairs, tactical, config["min_pairs"], config["min_score"])
    result["budget"] = mode
    games = [game for pair in pairs for game in pair["games"]]
    if all("stats" in game for game in games):
        result["stats"] = [
            {key: sum(g["stats"][side][key] for g in games) for key in ("moves", "simulations", "elapsed_ms")}
            for side in (0, 1)
        ]
    return result
