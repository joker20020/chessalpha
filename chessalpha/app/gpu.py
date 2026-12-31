"""Persistent policy runtime in the CUDA training environment, outside the UI host."""

import json
import subprocess
import sys
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path
from threading import Lock

from ..training import arena, league, settings


def batch_limit(variant, route, threads, requested=0):
    # A single MCTS worker has at most one outstanding leaf. Minimax
    # submits all siblings together. Placement games reserve leaves in waves.
    if route == "direct":
        return 1
    if variant in ("go", "gomoku"):
        return requested or 8
    if route in ("athenan", "athenan_plus", "rcas"):
        return requested or 32
    return min(threads, requested or threads)


class Engine(AbstractContextManager):
    def __init__(self, python, home, paths, threads, device, batch):
        self.lock = Lock()
        self.device = device
        self.batch = batch
        self.proc = subprocess.Popen(
            [str(python), "-m", "chessalpha.app.gpu"], cwd=league.ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            self.call("init", home=str(home.resolve()), threads=threads, device=device, batch=batch,
                      paths={k: str(Path(p).resolve()) for k, p in paths.items()})
        except Exception:
            self.close()
            raise

    def call(self, command, **params):
        with self.lock:
            try:
                self.proc.stdin.write(json.dumps([command, params]) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (OSError, ValueError):
                line = ""
            if not line:
                raise RuntimeError("GPU 推理进程已退出，请检查 CUDA 训练组件或改用 CPU")
            result = json.loads(line)
            if "error" in result:
                raise RuntimeError(result["error"])
            return result["value"]

    def close(self):
        with self.lock:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def game(self, variant, **params):
        # One board per engine. Submitted jobs own their native snapshots.
        self.call("game", variant=variant, **params)
        try:
            yield self
        finally:
            self.call("release")

    def snapshot(self):
        return self.call("snapshot")

    def play(self, move):
        self.call("play", move=move)

    def undo(self):
        self.call("undo")

    def policy(self):
        return self.call("policy")

    def search(self, **options):
        return Job(self, self.call("search", **options))


class Job(AbstractContextManager):
    def __init__(self, engine, key):
        self.engine = engine
        self.key = key

    def wait(self, ms):
        return self.engine.call("wait", key=self.key, ms=ms)

    def poll(self):
        return dict(self.engine.call("poll", key=self.key), inference_gpu=self.engine.device,
                    inference_batch=self.engine.batch)

    def cancel(self):
        self.engine.call("cancel", key=self.key)

    def close(self):
        if self.engine.proc.poll() is None:
            self.engine.call("close", key=self.key)

    def __exit__(self, *_):
        self.close()


def worker():
    jobs = {}
    game = None
    with ExitStack() as stack:
        for line in sys.stdin:
            try:
                op, args = json.loads(line)
                value = None
                if op == "init":
                    config = dict(settings.defaults("policy"), inference_gpu=args["device"],
                                  inference_batch=args["batch"], batch_us=150 if args["batch"] > 1 else 0)
                    runtime = stack.enter_context(arena.engine_from_paths(
                        Path(args["home"]), args["paths"], args["threads"], config))
                    # Keep CUDA initialization and the first inference outside move clocks.
                    with runtime.game(Path(args["home"]).name) as warmup:
                        warmup.policy()
                elif op == "game":
                    game = runtime.game(**args)
                elif op == "release":
                    game.close()
                    game = None
                elif op == "play":
                    game.play(args["move"])
                elif op == "undo":
                    game.undo()
                elif op == "snapshot":
                    value = game.snapshot()
                elif op == "policy":
                    value = game.policy()
                elif op == "search":
                    job = game.search(**args)
                    value = id(job)
                    jobs[value] = job
                elif op == "close":
                    jobs.pop(args["key"]).close()
                elif op == "wait":
                    value = jobs[args["key"]].wait(args["ms"])
                elif op == "poll":
                    value = jobs[args["key"]].poll()
                elif op == "cancel":
                    jobs[args["key"]].cancel()
                else:
                    raise ValueError("未知推理操作")
                response = json.dumps({"value": value}, allow_nan=False)
            except Exception as exc:
                response = json.dumps({"error": str(exc)})
            print(response, flush=True)
        for job in jobs.values():
            job.close()
        if game is not None:
            game.close()


if __name__ == "__main__":
    worker()
