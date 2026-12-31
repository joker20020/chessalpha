"""Grade a branch with the playing engine, in the mover's perspective."""

from concurrent.futures import ThreadPoolExecutor
from math import tanh
from threading import Event

from ..bindings import Runtime
from ..training import registry
from ..training.arena import direct_move
from . import matches, search


def _cp_value(score, variant):
    return tanh(score / (600 if variant == "xiangqi" else 400))


def _grade(report, best, played, black, algorithm, source):
    # Values are W - L. Only the plotted points use a fixed (first-seat) view.
    before, after = [50 * (1 + max(-1., min(1., q))) for q in (best, played)]
    loss = max(0., round(before - after, 1))
    if played >= best:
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
        "algorithm": algorithm,
        "source": source,
        "model_id": report.get("model_id"),
        "policy_id": report.get("policy_id"),
        "nnue_backend": report.get("nnue_backend"),
        "depth": report.get("depth", 0),
        "simulations": report.get("simulations", 0),
        "loss": loss,
        "before": round(100 - before if black else before, 1),
        "win": round(100 - after if black else after, 1),
    }


def grade_move(report, move, variant, black):
    return _grade(report, _cp_value(report["score"], variant),
                  _cp_value(report["root_scores"][move], variant), black, "ab", "root_scores")


def _search(game, options, cancelled):
    with game.search(**options) as job:
        while not job.wait(50):
            if cancelled is not None and cancelled.is_set():
                return None  # Job.close cancels and drains the native search.
        report = job.poll()
    if report["state"] != "done" or not report.get("bestmove"):
        raise RuntimeError("复盘搜索未完成，请检查搜索设置")
    return report


def evaluate(game, depth=3, cancelled=None, nnue_int8=True, options=None):
    # Score every legal move to the same completed depth, without a time cutoff.
    opts = dict(mode="ab", q_depth=8) if options is None else options.copy()
    opts.pop("nodes", None)
    opts.pop("time_ms", None)
    opts.update(threads=1, depth=depth, root_scores=True, nnue_int8=nnue_int8)
    report = _search(game, opts, cancelled)
    if report and (report["depth"] != depth or not report.get("root_scores")):
        raise RuntimeError("未完成指定复盘深度，请调低深度后重试")
    return report


def _tree_values(report, variant, move):
    best = report["bestmove"]
    if report.get("reviews"):
        scores = report["reviews"][-1]["scores"]
        if best in scores and move in scores:
            return {m: _cp_value(scores[m], variant) for m in (best, move)}, "verify"
    values = {}
    for edge in report["visits"]:
        if edge["n"] > 0 and edge["move"] in (best, move):
            values[edge["move"]] = edge["q"] if "q" in edge else edge["w"] / edge["n"]
    if "value" in report:
        values.setdefault(best, report["value"])
    return values, "tree"


def _assess(game, variant, move, black, config, options, cancelled, report=None, child=None):
    """Advance one ply. Return the rating and any search reusable on the next ply."""
    algorithm = config["algorithm"]
    if algorithm == "ab":
        report = evaluate(game, config["depth"], cancelled, config["nnue_int8"], options)
        if not report:
            return None, None
        game.play(move)
        return grade_move(report, move, variant, black), None
    if algorithm == "direct":
        prediction = game.policy()
        best = direct_move(prediction)
        report = dict(bestmove=best, depth=1, model_id=prediction["policy_id"],
                      policy_id=prediction["policy_id"])
        values = {m: w - l for m, (w, _, l) in prediction.get("action_wdl", {}).items()}
        source = "action_wdl"
    else:
        report = report or _search(game, options, cancelled)
        if not report:
            return None, None
        best = report["bestmove"]
        if algorithm == "pattern":
            values, source = {}, "pattern"
        else:
            values, source = _tree_values(report, variant, move)

    # Probe the recommendation first and leave the board on the actual move.
    for m in dict.fromkeys((best, move)):
        if cancelled.is_set():
            return None, None
        game.play(m)
        result = game.snapshot()["result"]
        if result != "*":
            values[m] = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}[result] * (-1 if black else 1)
            if m == move:
                source = "terminal"
        elif m not in values:
            if algorithm == "direct":
                values[m] = -game.policy()["value"]
                source = "child"
            else:
                if m == move:
                    child = child or _search(game, options, cancelled)
                    reply = child
                else:
                    reply = _search(game, options, cancelled)
                if not reply:
                    return None, None
                if algorithm == "pattern":
                    # Local pattern scores have no absolute win scale. Compare the
                    # move to the opponent's strongest reply, also scored locally.
                    scale = 85 if variant == "go" else 128
                    values[m] = tanh((report["root_scores"][m] - reply["score"]) / scale)
                else:
                    if "root_q" not in reply:
                        raise RuntimeError("复盘未取得搜索估值，请增加每手时间或模拟次数")
                    values[m] = -reply["root_q"]
                    source = "child"
        if m != move:
            game.undo()
    return _grade(report, values[best], values[move], black, algorithm, source), child


class Review:
    """The studio lock protects the line and cache. Only explicit AB overrides own a separate runtime."""

    def __init__(self, lock, root, external):
        self.lock = lock
        self.root = root
        self.external = external
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review")
        self.id = 0
        self.future = None
        self.runtime = None
        self.cancelled = Event()

    @property
    def threads(self):
        if self.config["nnue"] != "follow" or self.home.name in ("go", "gomoku"):
            return 0
        return 1 if self.config["algorithm"] == "ab" else self.play["threads"]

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
        self.reports = {}
        self.cancel()
        if self.id > 1:
            self.pool.submit(self._release)

    def _model(self, key):
        if key == "follow":
            return self.live_model
        if key == "classical":
            return "基础评估"
        if key == "external" and self.home.name in self.external:
            return "外部 NNUE"
        for model in matches.catalog(self.home):
            if model["kind"] == "nnue" and key == model["key"]:
                if (registry.version_dir(self.home, key) / registry.FILES["nnue"][0]).is_file():
                    return model["name"]
        raise ValueError("复盘模型不可用，请重新选择")

    def reset(self, snapshot, config, runtime, has_policy):
        self._clear()
        variant = snapshot["variant"]
        self.home = registry.namespace(self.root, variant)
        self.live, self.play, self.has_policy = runtime, config.copy(), has_policy
        self.live_model = "基础评估" if snapshot["model_id"] == "classical-v1" else snapshot["model_id"]
        mode = search.resolve_mode(config, has_policy)
        if variant in ("go", "gomoku"):
            algorithm = search.stone_route(config)
            if algorithm == "auto":
                algorithm = "direct" if has_policy else "pattern"
        else:
            algorithm = config.get("algorithm", "puct") if mode == "puct" else mode
        if algorithm != "ab":
            self.config = dict(algorithm=algorithm, depth=config["depth"], nnue="follow",
                               name="跟随对局", nnue_int8=config.get("nnue_int8", True))
            return
        try:
            saved = registry.read(self.home / "review.json", {})
            depth = saved.get("depth", 3)
            # Legacy settings always saved an independent model, even the default.
            key = saved["nnue"] if saved.get("override") is True else "follow"
            if type(depth) is not int or not 1 <= depth <= 32 or not isinstance(key, str):
                raise ValueError
            fast = (config if key == "follow" else saved).get("nnue_int8", True)
            if type(fast) is not bool:
                raise ValueError
            self.config = dict(algorithm="ab", depth=depth, nnue=key, name=self._model(key), nnue_int8=fast)
        except (ValueError, AttributeError, OSError, KeyError):
            self.config = dict(algorithm="ab", depth=3, nnue="classical", name="基础评估", nnue_int8=True,
                               warning="原复盘设置或模型不可用，已切回基础评估")

    def configure(self, depth, key, nnue_int8=True):
        if type(depth) is not int or not 1 <= depth <= 32:
            raise ValueError("复盘深度需要 1–32 之间的整数")
        if not isinstance(key, str):
            raise ValueError("请选择复盘模型")
        if type(nnue_int8) is not bool:
            raise ValueError("请选择有效的复盘推理精度")
        if self.config["algorithm"] != "ab":
            raise ValueError("当前算法跟随对局设置，请在搜索设置中调整")
        if key == "follow":
            nnue_int8 = self.play.get("nnue_int8", True)
        settings = dict(depth=depth, nnue=key, nnue_int8=nnue_int8)
        config = dict(**settings, algorithm="ab", name=self._model(key))
        registry.write(self.home / "review.json", dict(**settings, override=key != "follow"))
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
                steps = [(i, tree[i]["move"], tree[i]["parent"]) for i in line[first:]]
                self.cancelled = Event()
                self.future = self.pool.submit(
                    self._run, self.cancelled, self.home, self.config, prefix, steps,
                    start, game.snapshot()["rules"], self.live, self.play, self.has_policy,
                )
        if self.future and self.future.done():
            self.future.result()
        return [self.cache[i] for i in line[offset:] if i in self.cache]

    def _run(self, cancelled, home, config, prefix, steps, start, rules, live, play, has_policy):
        variant, key = home.name, config["nnue"]
        options = search.options(play, has_policy, variant)
        if key != "follow" and self.runtime is None:
            models = {}
            if key == "external":
                models[variant] = self.external[variant]
            elif key != "classical":
                models[variant] = registry.models(home, {"nnue": key})["nnue"]
            if cancelled.is_set():
                return
            self.runtime = Runtime(threads=1, models=models)
        with (live if key == "follow" else self.runtime).game(variant, start=start, rules=rules, moves=prefix) as game:
            black = game.snapshot()["turn"] == "b"
            child = None
            for i, move, parent in steps:
                # Prefer live searches. Carry only one extra report for a forced
                # move so long replays do not keep a second copy of every tree.
                with self.lock:
                    if cancelled.is_set():
                        return
                    previous = self.reports.get(parent, child)
                    child = self.reports.get(i)
                row, child = _assess(game, variant, move, black, config, options, cancelled, previous, child)
                with self.lock:
                    if cancelled.is_set():
                        return
                    self.cache[i] = row
                black = not black

    def close(self):
        self.pool.shutdown(wait=True)
        self._release()
