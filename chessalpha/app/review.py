"""Configurable move review independent of the live engine and its model."""

from concurrent.futures import ThreadPoolExecutor
from math import tanh
from threading import Event

from ..bindings import Runtime
from ..training import registry
from . import matches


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
        "model_id": report.get("model_id"),
        "nnue_backend": report.get("nnue_backend"),
        "depth": report["depth"],
        "loss": loss,
        "before": round(100 - before if black else before, 1),
        "win": round(100 - after if black else after, 1),
    }


def evaluate(game, depth=3, cancelled=None, nnue_int8=True):
    # A fixed node budget could silently turn a depth-6 review into depth 2.
    with game.search(mode="ab", depth=depth, q_depth=8, root_scores=True, nnue_int8=nnue_int8) as job:
        while not job.wait(50):
            if cancelled is not None and cancelled.is_set():
                return None  # Job.close cancels and drains the native search.
        report = job.poll()
    if report["state"] != "done" or report["depth"] != depth or not report.get("root_scores"):
        raise RuntimeError("未完成指定复盘深度，请调低深度后重试")
    return report


class Review:
    """The studio lock protects the line and cache. Only the worker owns the runtime."""

    def __init__(self, lock, root, external):
        self.lock = lock
        self.root = root
        self.external = external
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")
        self.id = 0
        self.future = None
        self.runtime = None
        self.cancelled = Event()

    def cancel(self):
        self.cancelled.set()
        if self.future:
            self.future.cancel()
        self.future = None
        self.target = None

    def _release(self):
        if self.runtime:
            self.runtime.close()
            self.runtime = None

    def _clear(self):
        self.id += 1
        self.cache = {}
        self.cancel()
        if self.id > 1:
            self.pool.submit(self._release)

    def _model(self, key):
        if key == "classical":
            return "基础评估"
        if key == "external" and self.home.name in self.external:
            return "外部 NNUE"
        for model in matches.catalog(self.home):
            if model["kind"] == "nnue" and key == model["key"]:
                if (registry.version_dir(self.home, key) / registry.FILES["nnue"][0]).is_file():
                    return model["name"]
        raise ValueError("复盘模型不可用，请重新选择")

    def reset(self, variant):
        self._clear()
        self.home = registry.namespace(self.root, variant)
        try:
            saved = registry.read(self.home / "review.json", {})
            depth, key = saved.get("depth", 3), saved.get("nnue", "classical")
            if type(depth) is not int or not 1 <= depth <= 32 or not isinstance(key, str):
                raise ValueError
            fast = saved.get("nnue_int8", True)
            if type(fast) is not bool:
                raise ValueError
            self.config = dict(depth=depth, nnue=key, name=self._model(key), nnue_int8=fast)
        except (ValueError, AttributeError, OSError):
            self.config = dict(depth=3, nnue="classical", name="基础评估", nnue_int8=True,
                               warning="原复盘设置或模型不可用，已切回基础评估")

    def configure(self, depth, key, nnue_int8=True):
        if type(depth) is not int or not 1 <= depth <= 32:
            raise ValueError("复盘深度需要 1–32 之间的整数")
        if not isinstance(key, str):
            raise ValueError("请选择复盘模型")
        if type(nnue_int8) is not bool:
            raise ValueError("请选择有效的复盘推理精度")
        settings = dict(depth=depth, nnue=key, nnue_int8=nnue_int8)
        config = dict(**settings, name=self._model(key))
        registry.write(self.home / "review.json", settings)
        self._clear()
        self.config = config

    def request(self, leaf, line, game, start, tree, offset):
        if type(offset) is not int or not 0 <= offset <= len(line):
            raise ValueError("无效的复盘进度")
        # When a move extends the same branch, finish the expensive prefix
        # first. The next poll will schedule any newly appended moves.
        extending = self.future and not self.future.done() and self.target in line
        if leaf != self.target and not extending:
            self.cancel()
            self.target = leaf
            if line and leaf not in self.cache:
                first = next(k for k, i in enumerate(line) if i not in self.cache)
                prefix = [tree[i]["move"] for i in line[:first]]
                steps = [(i, tree[i]["move"]) for i in line[first:]]
                self.cancelled = Event()
                self.future = self.pool.submit(
                    self._run, self.cancelled, self.home, self.config, prefix, steps,
                    start, game.snapshot()["rules"],
                )
        if self.future and self.future.done():
            self.future.result()
        return [self.cache[i] for i in line[offset:] if i in self.cache]

    def _run(self, cancelled, home, config, prefix, steps, start, rules):
        variant, key = home.name, config["nnue"]
        if self.runtime is None:
            models = {}
            if key == "external":
                models[variant] = self.external[variant]
            elif key != "classical":
                models[variant] = registry.models(home, {"nnue": key})["nnue"]
            if cancelled.is_set():
                return
            self.runtime = Runtime(threads=1, models=models)
        with self.runtime.game(variant, start=start, rules=rules, moves=prefix) as game:
            black = game.snapshot()["turn"] == "b"
            for i, move in steps:
                if cancelled.is_set():
                    return
                report = evaluate(game, config["depth"], cancelled, config["nnue_int8"])
                with self.lock:
                    if cancelled.is_set():
                        return
                    self.cache[i] = grade_move(report, move, variant, black)
                game.play(move)
                black = not black

    def close(self):
        self.pool.shutdown(wait=True)
        self._release()
