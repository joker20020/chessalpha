"""Reproducible Alpha-Beta self-play for NNUE training, without a policy network."""

import json
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from ..bindings import Runtime
from . import settings
from .data import encode


def choose(report, rng, cfg, ply):
    if ply >= cfg["opening_plies"] or cfg["top_moves"] == 1 or abs(report["score"]) > 31744:
        return report["bestmove"]
    scores = report["root_scores"]
    ordered = sorted(scores, key=lambda m: (-scores[m], m))
    return rng.choice([
        move for move in ordered[:cfg["top_moves"]]
        if report["score"] - scores[move] <= cfg["score_margin"]
    ])


def play(runtime, index, cfg, stop):
    rng = random.Random(f'{cfg["seed"]}:{index}')
    start = cfg["starts"][index % len(cfg["starts"])]
    opts = {k: cfg[k] for k in settings.AB_KEYS}
    moves, scores = [], []
    with runtime.game(cfg["variant"], start=start) as game:
        snap = game.snapshot()
        initial = snap["fen"]
        # A truncated line also needs a teacher target for its last live position.
        while snap["result"] == "*":
            if stop():
                raise InterruptedError
            sample = len(moves) < min(cfg["opening_plies"], cfg["plies"])
            with game.search(mode="ab", threads=1, depth=cfg["depth"], nnue_int8=False,
                             root_scores=sample, **opts) as job:
                while not job.wait(100):
                    if stop():
                        raise InterruptedError
                report = job.poll()
            if report["state"] != "done" or report["depth"] != cfg["depth"]:
                raise RuntimeError("自博弈未完成指定搜索深度 · " + report["stop_reason"])
            scores.append(report["score"])
            if len(moves) == cfg["plies"]:
                break
            move = choose(report, rng, cfg, len(moves))
            game.play(move)
            moves.append(move)
            snap = game.snapshot()
        return dict(variant=cfg["variant"], start=initial, moves=moves, scores=scores,
                    result=snap["result"], teacher=snap["model_id"])


def generate(path, cfg, teacher, progress, stop):
    """Commit games in seed order so resuming with parallel workers is deterministic."""
    total = cfg["games"]
    completed = rows = truncated = 0
    last = 0
    abort = Event()

    def cancelled():
        return abort.is_set() or stop()

    def count(record):
        nonlocal completed, rows, truncated
        completed += 1
        rows += len(record["scores"])
        truncated += record["result"] == "*"

    def update():
        nonlocal last
        progress(phase="generate", games=completed, target=total, rows=rows,
                 resumed_games=resumed, truncated=truncated, truncated_rate=truncated / max(1, completed))
        last = time.monotonic()

    with path.open("a+b") as journal:
        journal.seek(0)
        while raw := journal.readline():
            if stop():
                raise InterruptedError
            if not raw.endswith(b"\n"):
                # A process exit can leave one incomplete final entry.
                journal.truncate(journal.tell() - len(raw))
                break
            count(json.loads(raw))
        resumed = completed
        update()
        if completed == total:
            return
        workers = min(cfg["threads"], total - completed)
        models = {cfg["variant"]: teacher} if teacher else {}
        pending = deque()
        with Runtime(threads=workers, models=models) as runtime, ThreadPoolExecutor(workers) as pool:
            try:
                while completed < total:
                    if stop():
                        raise InterruptedError
                    while len(pending) < 2 * workers and completed + len(pending) < total:
                        index = completed + len(pending)
                        pending.append(pool.submit(play, runtime, index, cfg, cancelled))
                    record = pending.popleft().result()
                    journal.write(encode(record) + b"\n")
                    journal.flush()
                    count(record)
                    if completed in (1, total) or time.monotonic() - last >= .4:
                        update()
            finally:
                abort.set()
                for future in pending:
                    future.cancel()
