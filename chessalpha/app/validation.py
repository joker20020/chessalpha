"""Independent validation worker for the desktop and local benchmarks."""

import subprocess
import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

from . import checkpoints, library, matches
from ..training import arena, corpus, league, registry, settings, validation


def history(home):
    reports = registry.read(home / "validations.json", [])
    for report in reports:
        # Original reports only have a creation timestamp. Keep the ID stable
        # across refreshes without writing anything just to view the history.
        report.setdefault("id", f"legacy-{report['created']}")
    return reports


def remove_history(home, action, params):
    if params.get("confirm") is not True:
        raise ValueError("请先确认删除验证结果")
    with registry.exclusive(home / ".validation-history"):
        reports = history(home)
        ids = [r["id"] for r in reports]
        if action == "validation.delete" and ids.count(params.get("id")) == 1:
            reports.pop(ids.index(params["id"]))
        elif action == "validation.clear" and params.get("ids") == ids:
            reports.clear()
        else:
            raise ValueError("验证历史已变化，请重新核对后再操作")
        registry.write(home / "validations.json", reports)
        return reports


class Validation:
    def __init__(self, home, params, interpreter=None):
        self.home = home
        inference_gpu = matches.number(params, "inference_gpu", -1, 127) if "inference_gpu" in params else -1
        if inference_gpu >= 0:
            if not interpreter:
                raise ValueError("GPU 验证需要 CUDA 训练组件")
            self.python = interpreter()
        dataset = params["dataset"]
        self.folder = corpus.locate(home, dataset)
        tag = library.labels(home).get("dataset." + dataset, {})
        if tag.get("trash"):
            raise ValueError("请先恢复数据集")
        info = registry.read(self.folder / "summary.json")
        scope = params.get("scope", "valid" if info.get("shard") else "sample")
        if scope not in ("valid", "sample") or (scope == "valid" and not info.get("shard")):
            raise ValueError("验证范围无效")
        raw = params.get("players")
        routes = (*settings.ALGORITHMS, "ab", "direct")
        if not isinstance(raw, list) or not 1 <= len(raw) <= len(routes):
            raise ValueError(f"请选择 1–{len(routes)} 条验证路线")
        models = {m["key"]: m for m in matches.catalog(home)}
        self.snapshots = {}
        if any(isinstance(p, dict) and str(p.get("model")).startswith("pt:") for p in raw):
            if not interpreter:
                raise ValueError("验证检查点需要训练组件")
            self.python = interpreter()
            self.snapshots = checkpoints.catalog(home)
            models.update((key, m) for key, (_, m) in self.snapshots.items())
        players = []
        for p in raw:
            if not isinstance(p, dict) or p.get("algorithm") not in routes:
                raise ValueError("验证算法无效")
            route, model = p["algorithm"], p.get("model")
            ab = route == "ab"
            if route == "direct" and not model:
                raise ValueError("请为策略直出选择策略模型")
            budget = 1 if route == "direct" else matches.number(p, "budget", 1, 32 if ab else 1000000)
            kind = "nnue" if ab else "policy"
            if model is not None and (not isinstance(model, str) or model not in models or models[model]["kind"] != kind):
                raise ValueError("模型与验证算法不匹配，或模型已不可用")
            name = models[model]["name"] if model else "基础评估"
            player = dict(algorithm=route, model=model, name=name[:120], budget=budget)
            if not ab and route != "direct":
                options = matches.player(dict(p, mode="puct", simulations=budget, policy=model, nnue=None), models)
                player.update({k: options[k] for k in settings.ROUTE_KEYS.get(route, ())})
            players.append(player)
        if inference_gpu >= 0 and not any(p["model"] and p["algorithm"] != "ab" for p in players):
            raise ValueError("GPU 推理需要至少一条路线选用策略价值模型")
        self.config = dict(variant=home.name, dataset=dataset, name=tag.get("name") or info["name"],
                           players=players, scope=scope, limit=matches.number(params, "limit", 1, 100000),
                           seed=matches.number(params, "seed", 0, 2147483647),
                           threads=matches.number(params, "threads", 1, 8),
                           time_ms=matches.number(params, "time_ms", 0, 60000), inference_gpu=inference_gpu)
        self.stopped = Event()
        self.lock = Lock()
        self.status = dict(id=uuid4().hex, state="running", phase="prepare", config=self.config, completed=0,
                           results=[], excluded=0, created=time.time())
        self.worker = Thread(target=self.run, daemon=True)

    def update(self, **changes):
        with self.lock:
            self.status.update(changes)

    def snapshot(self):
        with self.lock:
            return deepcopy(self.status)

    def stop(self):
        with self.lock:
            if self.status["state"] == "running":
                self.stopped.set()
                self.status["state"] = "stopping"

    def close(self):
        self.stop()
        self.worker.join()

    def model_paths(self, stack):
        files = {}
        for player in self.config["players"]:
            key = player["model"]
            if key in files:
                continue
            if self.stopped.is_set():
                raise InterruptedError
            kind = "nnue" if player["algorithm"] == "ab" else "policy"
            paths = {}
            if key in self.snapshots:
                tmp = Path(stack.enter_context(TemporaryDirectory(dir=self.home, prefix=".validation-")))
                path = tmp / "input.pt"
                checkpoints.freeze(self.snapshots[key][0], path, key)
                paths[kind] = checkpoints.convert(self.python, self.home.name, path, kind, self.stopped)
            elif key:
                paths = registry.models(self.home, {kind: key})
            files[key] = {k: str(v) for k, v in paths.items()}
        return list(files.items())

    def gpu_worker(self, paths):
        # The desktop host does not load PyTorch or CUDA. Reuse the configured
        # training interpreter, without occupying the training job slot.
        with TemporaryDirectory(dir=self.home, prefix=".validation-") as temp:
            folder = Path(temp).resolve()
            registry.write(folder / "input.json", dict(config=self.config, paths=paths, home=str(self.home.resolve())))
            status = folder / "progress.json"
            with subprocess.Popen(
                [str(self.python), "-m", "chessalpha.app.validation", str(folder)],
                cwd=league.ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as proc:
                try:
                    while proc.poll() is None:
                        if self.stopped.wait(.2):
                            raise InterruptedError
                        self.update(**registry.read(status, {}))
                    result = registry.read(status, {})
                    if proc.returncode or not result.pop("finished", False):
                        raise ValueError(result.get("error", "GPU 验证失败，请检查训练组件或改用 CPU"))
                    self.update(**result)
                finally:
                    if proc.poll() is None:
                        proc.kill()

    def run(self):
        try:
            with ExitStack() as stack:
                paths = self.model_paths(stack)
                if self.config["inference_gpu"] >= 0:
                    self.gpu_worker(paths)
                else:
                    compute(self.home, self.config, paths, self.stopped.is_set, self.update)
            with self.lock:
                if self.stopped.is_set():
                    raise InterruptedError
                report = dict(self.status, state="done", phase="complete", elapsed=time.time()-self.status["created"])
                with registry.exclusive(self.home / ".validation-history"):
                    registry.write(self.home / "validations.json", [report, *history(self.home)[:9]])
                self.status = report
        except InterruptedError:
            self.update(state="stopped")
        except Exception as exc:
            self.update(state="failed", error=str(exc))


def compute(home, config, paths, stop, progress):
    folder = corpus.locate(home, config["dataset"])
    positions, meta = validation.sample(folder, home.name, config["scope"], config["limit"],
                                        config["seed"], stop)
    progress(phase="models", **meta)
    params = dict(settings.defaults("policy"), inference_batch=32, inference_gpu=config["inference_gpu"])
    with ExitStack() as stack:
        engines = {}
        for key, files in paths:
            if stop():
                raise InterruptedError
            engines[key] = stack.enter_context(arena.engine_from_paths(home, files, config["threads"], params))
        progress(phase="search")
        validation.evaluate(positions, engines, config, stop, progress)


def worker(folder):
    source = registry.read(folder / "input.json")
    output = folder / "progress.json"
    status = {}
    last = 0.

    def publish(**values):
        nonlocal last
        status.update(values)
        if time.monotonic() - last >= .25 or "phase" in values:
            registry.write(output, status)
            last = time.monotonic()

    try:
        compute(Path(source["home"]), source["config"], source["paths"], lambda: False, publish)
        registry.write(output, dict(status, finished=True))
    except Exception as exc:
        registry.write(output, {"error": str(exc)})


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
