"""Lightweight move review independent of the live engine and its model."""

from concurrent.futures import ThreadPoolExecutor
from math import tanh

from ..bindings import Runtime


def grade_move(report, move, variant, black):
    # Use the same value scale as hybrid search. Both scores belong to the
    # mover, while every point on the graph belongs to red/white.
    scale = 600 if variant == "xiangqi" else 400
    best = report["score"]
    played = report["root_scores"][move]
    before = 50 * (1 + tanh(best / scale))
    after = 50 * (1 + tanh(played / scale))
    loss = round(before - after, 1)
    if played == best:
        grade = "best"
    elif loss < 3:
        grade = "good"
    elif loss < 8:
        grade = "normal"
    elif loss < 18:
        grade = "mistake"
    else:
        grade = "blunder"
    return {
        "grade": grade,
        "best": report["bestmove"],
        "depth": report["depth"],
        "loss": loss,
        "before": round(100 - before if black else before, 1),
        "win": round(100 - after if black else after, 1),
    }


def evaluate(game):
    # Bound tactical extensions. Only compare a fully searched set of moves.
    for quiescence in (True, False):
        with game.search(
            mode="ab", depth=3, nodes=40000, tt_entries=8192,
            q_depth=4, quiescence=quiescence, root_scores=True,
        ) as job:
            job.wait()
            report = job.poll()
        if report["state"] == "done" and report.get("root_scores"):
            return report
    raise RuntimeError("无法完成着法评估")


class Review:
    """One background queue per session. The studio lock protects changes of line."""

    def __init__(self, lock):
        self.lock = lock
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")
        self.id = 0
        self.future = None

    def reset(self):
        self.id += 1
        self.cache = {}
        self.target = None
        if self.future:
            self.future.cancel()

    def request(self, leaf, line, game, start, tree, offset):
        if type(offset) is not int or not 0 <= offset <= len(line):
            raise ValueError("无效的复盘进度")
        if leaf != self.target:
            self.target = leaf
            if self.future:
                self.future.cancel()
            self.future = None
            # A cached node always has a fully reviewed prefix.
            if line and leaf not in self.cache:
                first = next(k for k, i in enumerate(line) if i not in self.cache)
                prefix = [tree[i]["move"] for i in line[:first]]
                steps = [(i, tree[i]["move"]) for i in line[first:]]
                snap = game.snapshot()
                self.future = self.pool.submit(
                    self._run, self.id, leaf, prefix, steps, snap["variant"], start, snap["rules"]
                )
        if self.future and self.future.done():
            self.future.result()
        return [self.cache[i] for i in line[offset:] if i in self.cache]

    def _run(self, generation, leaf, prefix, steps, variant, start, rules):
        with Runtime(threads=1) as runtime, runtime.game(
            variant, start=start, rules=rules, moves=prefix
        ) as game:
            black = game.snapshot()["turn"] == "b"
            for i, move in steps:
                row = grade_move(evaluate(game), move, variant, black)
                with self.lock:
                    if generation != self.id or leaf != self.target:
                        return
                    self.cache[i] = row
                game.play(move)
                black = not black

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
