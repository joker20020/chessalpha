"""Independent, colour-reversed matches between two local engines."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from random import Random, SystemRandom
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from time import perf_counter

from ..training import arena, registry, settings
from . import checkpoints, gpu
from .library import labels, model_catalog

BASELINES = ("random", "fast_mcts")


def catalog(home):
    tags = labels(home)
    options = []
    for model in model_catalog(home, tags)["versions"]:
        key = model["key"]
        tag = tags.get("model." + key, {})
        if not tag.get("trash"):
            options.append({"key": key, "algorithm": model.get("algorithm"), "kind": model["kind"],
                            "training_method": model.get("training_method"),
                            "name": model["display"], "group": model["group"], "selected": model["selected"],
                            "created": model["created"], "imported": bool(model.get("imported")),
                            "id": model["id"], "note": tag.get("note", ""),
                            "architecture": model.get("architecture"),
                            "outputs": model.get("outputs") or model.get("validation", {}).get("outputs")})
    return options


def number(data, key, low, high):
    value = data.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} 需要 {low}–{high} 之间的整数")
    return value


def baseline_budget(value):
    """Keep long decimal inputs exact when the desktop reloads the configuration."""
    if value is None or value == "":
        return 0
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError("模拟次数须为非负整数，留空表示不限")
    digits = value.lstrip("0") or "0"
    return int(digits) if len(digits) < 16 else digits


def player(data, available, stones=False, shared_count=None):
    if stones and isinstance(data, dict) and data.get("mode") == "pattern":
        if data.get("nnue") or data.get("policy"):
            raise ValueError("棋形评估不使用模型")
        return dict(mode="pattern", nnue=None, policy=None, names={})
    if stones and isinstance(data, dict):
        if data.get("mode") not in ("random", "direct", "puct") or data.get("nnue"):
            raise ValueError("请选择棋形评估、策略直出、树搜索或随机落子")
        if data.get("mode") == "puct" and data.get("algorithm", "puct") not in ("puct", "gumbel"):
            raise ValueError("落子棋搜索只支持 PUCT 和 Gumbel")
    if not isinstance(data, dict) or data.get("mode") not in ("ab", "puct", "hybrid", "direct", *BASELINES):
        raise ValueError("请选择搜索方式")
    mode = data["mode"]
    if mode in BASELINES:
        if any(data.get(k) is not None for k in ("nnue", "policy")):
            raise ValueError("基线不使用模型")
        if mode == "fast_mcts":
            config = dict(mode=mode, nnue=None, policy=None, names={})
            budget = baseline_budget(data.get("simulations")) if shared_count is None else shared_count
            if budget or shared_count is not None:
                config["simulations"] = budget
            return config
        seed = number(data, "seed", 0, 2**31 - 1) if "seed" in data else SystemRandom().randrange(2**31)
        return dict(mode=mode, seed=seed, nnue=None, policy=None, names={})
    options = {"mode": mode}
    if mode in ("ab", "hybrid"):
        options["depth"] = number(data, "depth", 1, 32)
    if mode in ("puct", "hybrid"):
        options["simulations"] = number(data, "simulations", 1, 1000000) if shared_count is None else shared_count
    if mode == "puct":
        route = data.get("algorithm", "puct")
        if route not in settings.ALGORITHMS:
            raise ValueError("搜索路线无效")
        options["algorithm"] = route
        for k in settings.ROUTE_KEYS.get(route, ()):
            spec = settings.FIELDS[k]
            value = data.get(k, spec["default"])
            if "choices" in spec:
                if value not in spec["choices"]:
                    raise ValueError("双树调度无效")
            elif not settings.valid_number(spec, value):
                raise ValueError(spec["label"] + " 超出范围")
            options[k] = value
    selection = {}
    names = {}
    for kind in ("nnue", "policy"):
        key = data.get(kind)
        if key is not None:
            if isinstance(key, str) and key.startswith("pt:") and key not in available:
                raise ValueError("检查点已更新或清理，请刷新模型列表")
            if not isinstance(key, str) or key not in available or available[key]["kind"] != kind:
                raise ValueError("模型不可用，请重新选择")
            if kind == "policy" and mode == "ab":
                raise ValueError("Alpha-Beta 不使用策略模型")
            names[kind] = available[key]["name"]
        selection[kind] = key
    if mode == "direct":
        if not selection["policy"] or selection["nnue"]:
            raise ValueError("策略直出仅使用策略与价值模型，请选择一个策略模型")
        return {**options, **selection, "names": names}
    if mode == "puct" and selection["policy"] and selection["nnue"]:
        raise ValueError("独立搜索已使用网络价值输出，请取消 NNUE")
    if selection["nnue"]:
        options["nnue_int8"] = data.get("nnue_int8", True)
        if type(options["nnue_int8"]) is not bool:
            raise ValueError("请选择有效的 NNUE 推理精度")
    if selection["policy"]:
        for field in ("moves_left_bonus", "draw_bias"):
            spec = settings.FIELDS[field]
            value = data.get(field, spec["default"])
            if not settings.valid_number(spec, value):
                raise ValueError(spec["label"] + " 超出范围")
            options[field] = value
    return {**options, **selection, "names": names}


class Match:
    def __init__(self, root, params, interpreter=None):
        self.home = registry.namespace(root, params["variant"])
        stones = self.home.name in ("gomoku", "go")
        start = params.get("start", "startpos")
        if not isinstance(start, str) or not 1 <= len(start) <= 512:
            raise ValueError("无效起始局面")
        games = number(params, "games", 1, 40)
        if games > 1 and games % 2:
            raise ValueError("多局测试需要偶数局，以便互换先后手")
        players = params.get("players")
        if not isinstance(players, list) or len(players) != 2:
            raise ValueError("请配置两位 AI")
        searches = any(isinstance(p, dict) and p.get("mode") not in ("random", "direct", "pattern") for p in players)
        budget = params.get("budget", "both")
        if budget != "both":
            if not all(isinstance(p, dict) and (p.get("mode") in ("hybrid", "fast_mcts") or
                       p.get("mode") == "puct" and p.get("algorithm", "puct") in ("puct", "gumbel"))
                       for p in players):
                raise ValueError("独立评测预算需要双方均使用 PUCT、Gumbel 或混合搜索")
        count = number(params, "simulations", 1, 1000000) if budget == "simulations" else 0
        ms = number(params, "time_ms", 10, 60000) if searches and budget != "simulations" else 250
        ms, count = arena.limits(budget, ms, count)
        device = number(params, "inference_gpu", -1, 127) if "inference_gpu" in params else -1
        batch = number(params, "inference_batch", 0, 64) if "inference_batch" in params else 0
        model_players = [p for p in players if isinstance(p, dict) and p.get("mode") not in (*BASELINES, "pattern")]
        available = {m["key"]: m for m in catalog(self.home)} if model_players else {}
        needs_export = any(
            isinstance(p.get(k), str) and p[k].startswith("pt:")
            for p in model_players for k in ("policy", "nnue")
        )
        if needs_export:
            snapshots = checkpoints.catalog(self.home)
            available.update((key, m) for key, (_, m) in snapshots.items())
        self.config = {
            "variant": self.home.name,
            "start": start,
            "games": games,
            "threads": number(params, "threads", 1, 8) if searches and not stones else 1,
            "budget": budget, "time_ms": ms, "simulations": count,
            "inference_gpu": device, "inference_batch": batch,
            "plies": number(params, "plies", 1, 1024),
            "players": [player(p, available, stones, None if budget == "both" else count) for p in players],
        }
        if device >= 0 and not any(p["policy"] for p in self.config["players"]):
            raise ValueError("GPU 推理需要选择策略模型")
        self.condition = Condition()
        self.records = []
        self.worker = Thread(target=self._run, daemon=True)
        self.stopped = Event()
        self.data = {"state": "preparing", "config": self.config}
        self.resources = ExitStack()
        self.exports = {}
        self.paths = []
        try:
            if needs_export or device >= 0:
                if interpreter is None:
                    raise ValueError("GPU 推理需要 CUDA 训练组件" if device >= 0 else "测试检查点需要训练组件")
                self.python = interpreter()
            if needs_export:
                self.temp = TemporaryDirectory(dir=self.home, prefix=".match-")
                self.resources.callback(self.temp.cleanup)
                self._freeze(snapshots)
            elif device < 0:
                self._prepare()
        except Exception:
            self.resources.close()
            raise

    def _freeze(self, snapshots):
        # Pin both sides before returning from start, even if one is a rolling candidate.
        frozen = {}
        for p in self.config["players"]:
            paths = {}
            for kind in ("policy", "nnue"):
                key = p[kind]
                if not key:
                    continue
                if key not in frozen:
                    if key in snapshots:
                        source = snapshots[key][0]
                    else:
                        source = registry.models(self.home, {kind: key})[kind]
                    target = Path(self.temp.name) / f"{len(frozen)}{source.suffix}"
                    checkpoints.freeze(source, target, key)
                    frozen[key] = target
                    if key in snapshots:
                        self.exports[target] = kind
                paths[kind] = frozen[key]
            self.paths.append(paths)

    def _prepare(self):
        if self.exports:
            for source, kind in self.exports.items():
                output = checkpoints.convert(self.python, self.home.name, source, kind, self.stopped)
                for paths in self.paths:
                    if paths.get(kind) == source:
                        paths[kind] = output
        self.engines = {}
        for i, p in enumerate(self.config["players"]):
            if self.stopped.is_set():
                raise InterruptedError
            if p["mode"] == "random":
                continue
            threads = self.config["threads"]
            config = None
            if p.get("algorithm", "") in ("athenan", "athenan_plus", "rcas"):
                config = dict(settings.defaults("policy"), inference_batch=32)
            device = self.config["inference_gpu"]
            if device >= 0 and p["policy"]:
                paths = self.paths[i] if self.exports else registry.models(self.home, {k: p[k] for k in ("nnue", "policy")})
                batch = gpu.batch_limit(self.home.name, p.get("algorithm", p["mode"]), threads,
                                        self.config["inference_batch"])
                engine = gpu.Engine(self.python, self.home, paths, threads, device, batch)
            elif self.exports:
                engine = arena.engine_from_paths(self.home, self.paths[i], threads, config)
            else:
                engine = arena.engine(self.home, {k: p[k] for k in ("nnue", "policy")}, threads, config)
            self.engines[i] = self.resources.enter_context(engine)
        # Random players only need the legal moves from one shared rules board.
        if not self.engines:
            self.engines[0] = self.resources.enter_context(arena.engine_from_paths(self.home, {}, 1))
        runtime = next(iter(self.engines.values()))
        if self.exports:
            self.temp.cleanup()
        start, games = self.config["start"], self.config["games"]
        with runtime.game(self.home.name, start=start) as game:
            board = game.snapshot()
            if board["result"] != "*":
                raise ValueError("起始局面已终局")
        self.start_fen = board["fen"]
        self.openings = [[]] * max(1, games // 2)
        if start == "startpos" and games > 2:
            self.openings[1:] = arena.openings(runtime, self.home.name, games // 2 - 1)
        with self.condition:
            if self.stopped.is_set():
                raise InterruptedError
            self.data.update(
                state="running", board=board, first=0, game=1, results=[], wins=[0, 0],
                draws=0, truncated=0, stats=[
                    dict(moves=0, elapsed_ms=0, batch_sum=0,
                         inference_gpu=getattr(self.engines.get(i), "device", -1),
                         inference_batch=getattr(self.engines.get(i), "batch", 0)) for i in range(2)],
            )

    def start(self):
        try:
            self.worker.start()
        except Exception:
            self.resources.close()
            raise

    def active(self):
        with self.condition:
            return self.data["state"] in ("preparing", "running", "paused", "stopping")

    def close(self):
        if self.active():
            self.dispatch("stop", {})
        self.worker.join()

    def dispatch(self, action, params):
        with self.condition:
            state = self.data["state"]
            if action == "record":
                index = number(params, "index", 0, len(self.records) - 1)
                return self.records[index]
            if action == "stop":
                if self.active():
                    self.stopped.set()
                    self.data["state"] = "stopping"
            elif action == "pause" and state == "running":
                self.data["state"] = "paused"
            elif action == "resume" and state == "paused":
                self.data["state"] = "running"
            elif action != "status":
                raise ValueError("对局状态已变化")
            if action != "status":
                self.condition.notify_all()
            return deepcopy(self.data)

    def _run(self):
        try:
            with self.resources:
                if self.exports or self.config["inference_gpu"] >= 0:
                    self._prepare()
                for index in range(self.config["games"]):
                    self._game(index, self.openings[index // 2])
            state = "done"
        except InterruptedError:
            state = "stopped"
        except Exception as exc:
            with self.condition:
                self.data.update(state="failed", error=str(exc))
            return
        with self.condition:
            self.data["state"] = state

    def _ready(self):
        self.condition.wait_for(lambda: self.data["state"] != "paused")
        if self.data["state"] == "stopping":
            raise InterruptedError

    def _game(self, index, opening):
        first = index % 2  # Index of the player assigned white/red, even for a black-to-move FEN.
        moves = list(opening)
        # Keep each game's stream independent of earlier game lengths and AI slot.
        randoms = {
            side: Random(f"{p['seed']}:{index}:{side ^ first}")
            for side, p in enumerate(self.config["players"]) if p["mode"] == "random"
        }
        with ExitStack() as stack:
            games = {
                i: stack.enter_context(rt.game(self.home.name, start=self.start_fen, moves=opening))
                for i, rt in self.engines.items()
            }
            position = next(iter(games.values()))
            board = position.snapshot()
            with self.condition:
                self._ready()
                self.data.update(game=index + 1, first=first, board=board)
                for stats in self.data["stats"]:
                    stats.update(wdl=None, moves_left=None, searched=None, action_wdl=None, rgsc=None)
            for ply in range(1, self.config["plies"] + 1):
                side = first ^ int(board["turn"] == "b")
                if side in randoms:
                    with self.condition:
                        self._ready()
                    started = perf_counter()
                    move = randoms[side].choice(sorted(board["legal_moves"]))
                    report = dict(state="done", bestmove=move, model_id="random",
                                  elapsed_ms=(perf_counter() - started) * 1000)
                else:
                    report = self._choose(games[side], side)
                move = report["bestmove"]
                if report["state"] != "done" or move not in board["legal_moves"]:
                    raise RuntimeError(f"AI {'AB'[side]} 搜索失败，{report['stop_reason']}")
                for game in games.values():
                    game.play(move)
                moves.append(move)
                board = position.snapshot()
                with self.condition:
                    self._ready()
                    stats = self.data["stats"][side]
                    for k in ("requests", "simulations", "ubfm_expansions", "descent_expansions"):
                        if k in report:
                            stats[k] = stats.get(k, 0) + report[k]
                    stats["batch_sum"] += report.get("effective_batch", 1) * report.get("requests", 0)
                    stats["effective_batch"] = stats["batch_sum"] / max(1, stats.get("requests", 0))
                    stats["moves"] += 1
                    stats["elapsed_ms"] += report["elapsed_ms"]
                    stats.update(model_id=report["model_id"], policy_id=report.get("policy_id"))
                    for field in ("nnue_backend", "wdl", "moves_left", "searched", "action_wdl", "rgsc"):
                        stats[field] = report.get(field)
                    self.data["board"] = board
                    if board["result"] != "*" or ply == self.config["plies"]:
                        self._finish(first, board, moves)
                        return

    def _choose(self, game, side):
        p = self.config["players"][side]
        if p["mode"] == "direct":
            with self.condition:
                self._ready()
            return arena.direct_policy(game)
        options = {k: p[k] for k in ("mode", "depth", "simulations", "nnue_int8") if k in p}
        fast = p["mode"] == "fast_mcts"
        if fast:
            # Uniform priors, classical leaf values and no tactical AB or root review.
            # Start unvisited moves near the parent value even in lopsided positions.
            # Counts beyond the engine's int64 range cannot be reached within
            # one move's deadline. Use time-only search rather than truncating.
            count = p.get("simulations", 0)
            if isinstance(count, str):
                count = int(count) if len(count) <= 19 and int(count) < 2**63 else 0
            options.update(mode="puct", profile="eval", bootstrap=True, ab_nodes=0, simulations=count,
                           fusion={"tree": {"fpu_reduction": 0.05}})
        elif p["mode"] not in ("ab", "pattern"):
            options["bootstrap"] = p["policy"] is None
            if p.get("algorithm", "puct") != "puct":
                options["fusion"] = {"tree": settings.tree_options(p)}
            elif p["policy"]:
                if p["mode"] == "puct":
                    options.update(profile="eval", ab_nodes=0)
                options["fusion"] = {"tree": {k: p[k] for k in ("moves_left_bonus", "draw_bias")}}
        while True:
            with self.condition:
                self._ready()
            started = perf_counter()
            with game.search(threads=self.config["threads"], time_ms=self.config["time_ms"], **options) as job:
                while not job.wait(40):
                    with self.condition:
                        if self.data["state"] != "running":
                            break  # Closing the job cancels it. Resume restarts this turn.
                else:
                    report = job.poll()
                    if report["state"] == "failed":
                        raise RuntimeError(report.get("error", "搜索失败"))
                    arena.check_budget(report, self.config["budget"], self.config["simulations"])
                    if fast:
                        # For equal visits, ordering by the value sum is equivalent to mean Q.
                        if report.get("simulations") and report.get("visits"):
                            best = max(report["visits"], key=lambda edge: (edge["n"], edge["w"]))
                            report["bestmove"] = best["move"]
                    # Use the same sub-millisecond wall clock for both contestants.
                    report["elapsed_ms"] = (perf_counter() - started) * 1000
                    return report

    def _finish(self, first, board, moves):
        result = board["result"]
        winner = None
        if result == "*":
            self.data["truncated"] += 1
        elif result == "1/2-1/2":
            self.data["draws"] += 1
        else:
            winner = first ^ int(result == "0-1")
            self.data["wins"][winner] += 1
        self.data["results"].append(
            {
                "first": first,
                "winner": winner,
                "result": result,
                "plies": len(moves),
                "reason": "truncated" if result == "*" else board["reason"],
            }
        )
        colour = {"xiangqi": "红", "chess": "白"}.get(self.home.name, "黑")
        self.records.append(
            {
                "schema": 1,
                "variant": self.home.name,
                "rules": board["rules"],
                "title": f"AI 对局 第 {self.data['game']} 局 · {'AB'[first]} 执{colour}",
                "start": self.start_fen,
                "moves": list(enumerate(moves)),
                "cursor": len(moves),
            }
        )
