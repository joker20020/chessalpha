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
        for first in sorted(game.snapshot()["legal_moves"]):
            game.play(first)
            lines.extend(
                (i, first, move) for i, move in enumerate(sorted(game.snapshot()["legal_moves"]))
            )
            game.undo()
    if count > len(lines):
        raise ValueError("not enough distinct openings")
    return [[a, b] for _, a, b in sorted(lines)[:count]]


def choose(game, ids, ms, stop, config):
    if stop():
        raise InterruptedError
    with game.search(
        mode="puct" if config.get("selfplay_eval") == "pure" else "hybrid",
        profile="eval",
        bootstrap=ids["policy"] == "bootstrap",
        time_ms=ms,
        simulations=config["eval_simulations"] if ms else config["tactical_simulations"],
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
        or report["model_id"] != ids["nnue"]
        or report["plan"]["exploration"]
        or report["bestmove"] not in game.snapshot()["legal_moves"]
        or not report["simulations"]
    ):
        raise RuntimeError("invalid arena search: " + report["stop_reason"])
    return report["bestmove"]


def duel(engines, ids, variant, opening, first, ms, plies, stop, config):
    with ExitStack() as stack:
        games = [stack.enter_context(e.game(variant, moves=opening)) for e in engines]
        moves = []
        for i in range(plies):
            side = first ^ (i % 2)
            move = choose(games[side], ids[side], ms, stop, config)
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
    means = rng.choice(samples, size=(4096, len(samples))).mean(axis=1)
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
        and tactical[1] >= tactical[0],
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
        engines = [
            stack.enter_context(engine(home, s, config["eval_threads"], evaluation))
            for s in entries
        ]
        tactical = []
        for runtime, model in zip(engines, ids):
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
        if config["inference_gpu"] >= 0:
            spec["inference_gpu"] = config["inference_gpu"]
        log = read(path, {"spec": spec, "pairs": []})
        if log["spec"] != spec:
            raise ValueError("arena configuration changed")
        pairs = log["pairs"]
        for opening in starts[len(pairs) :]:
            games = [
                duel(engines, ids, variant, opening, f, spec["ms"], spec["plies"], stop, config)
                for f in (1, 0)
            ]
            pairs.append({"opening": opening, "games": games})
            write(path, log)
            progress(pairs_done=len(pairs))
    return summarize(pairs, tactical, config["min_pairs"], config["min_score"])
