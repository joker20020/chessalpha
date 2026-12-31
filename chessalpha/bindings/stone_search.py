"""Native placement search, driven by ONNX or batched PyTorch self-play."""

import ctypes as C
import json
from contextlib import AbstractContextManager
from math import log
from threading import Event, Thread

from . import _Resource, _check
from .stones import StoneGame, actions_from_planes


def exploration(game, cfg, rng):
    # Preserve the per-game random stream, including regret-pool sampling.
    if rng is None:
        return dict(selfplay=False, temperature=0., noise=0.)
    temp = cfg.get("temperature", 1.) if len(game.history) < cfg.get("temperature_plies", 20) else 0.
    options = dict(selfplay=True, temperature=temp, noise=0.)
    if cfg.get("algorithm") == "gumbel":
        if temp:
            options["perturbation"] = [-temp * log(-log(max(1e-30, rng.random())))
                                       for _ in game.observation()[1]]
    else:
        if cfg.get("noise", 0) and not game._read(game._dll.ca_stones_read, 3):
            noise = [rng.gammavariate(cfg["alpha"], 1.) for _ in game.observation()[1]]
            norm = sum(noise)
            options.update(perturbation=[x / norm for x in noise], noise=cfg["noise"])
        if temp:
            options["draw"] = rng.random()
    return options


class _Tree(_Resource):
    def __init__(self, game, cfg, batch_size, *, rng=None, direct=False):
        self.width = batch_size
        self.coords = game.coords
        self.variant = game.variant
        self.go = game.go
        self.predict = game.predict
        self.stride = 2 + len(self.coords) + self.go
        self.planes = C.c_float * (6 * len(self.coords))
        dll = game._dll
        handle = C.c_void_p()
        keys = ("algorithm", "cpuct", "simulations", "time_ms", "tree_mb", "gumbel_candidates",
                "gumbel_scale", "request_id")
        options = {k: cfg[k] for k in keys if k in cfg}
        with game._lock:
            self.history = tuple(game.history)
            options.update(exploration(game, cfg, rng), batch=batch_size,
                           bootstrap=direct and (not game.predict or bool(cfg.get("bootstrap"))))
            raw = json.dumps(options, allow_nan=False).encode()
            if direct and game.runtime and not options["bootstrap"]:
                with game.runtime._lock:
                    _check(dll, dll.ca_stone_tree_create(game._open(), game.runtime._open(), raw, C.byref(handle)))
            else:
                _check(dll, dll.ca_stone_tree_create(game._open(), None, raw, C.byref(handle)))
        self._destroy = dll.ca_stone_tree_destroy
        self._own(dll, handle, self._destroy)

    def run(self):
        _check(self._dll, self._dll.ca_stone_tree_run(self._open()))
        return self.report()

    def cancel(self):
        with self._lock:
            if self._handle:
                _check(self._dll, self._dll.ca_stone_tree_cancel(self._handle))

    def report(self, compact=False):
        if compact:
            return self._read(self._dll.ca_stone_tree_read, -2, capacity=12288)
        return self._read(self._dll.ca_stone_tree_read, -1, capacity=65536)

    def inputs(self):
        buffer = (self.planes * self.width)()
        count = C.c_uint32()
        _check(self._dll, self._dll.ca_stone_tree_inputs(
            self._open(), buffer[0], C.sizeof(buffer) // C.sizeof(C.c_float),
            C.byref(count)))
        return [_Leaf(self, i, buffer[i]) for i in range(count.value)]

    def feed(self, leaves, predictions):
        if len(leaves) == 1 and "dense" in predictions[0]:
            # The detached CPU row is owned by the caller and read synchronously.
            data = predictions[0]["dense"]
            if data.shape != (self.stride,) or data.dtype != "float64" or not data.flags.c_contiguous:
                raise ValueError("invalid dense prediction")
            row = (C.c_double * self.stride).from_buffer(data)
            _check(self._dll, self._dll.ca_stone_tree_feed(self._open(), row, len(row), 1))
            return
        rows = (C.c_double * (len(leaves) * self.stride))()
        logits = "logits" in predictions[0]
        for i, (leaf, pred) in enumerate(zip(leaves, predictions, strict=True)):
            offset = self.stride * i
            rows[offset] = pred["value"]
            rows[offset+1] = pred.get("batch", 1)
            if logits:
                rows[offset+2:offset+self.stride] = pred["logits"]
            else:
                for move, action in leaf.actions.items():
                    rows[offset+2+action] = pred["priors"][move]
        _check(self._dll, self._dll.ca_stone_tree_feed(self._open(), rows, len(rows), logits))


class _Leaf:
    """An encoded network input. Read the selected path only for RGSC restarts."""
    def __init__(self, engine, row, planes):
        self.engine = engine
        self.row = row
        self.planes = planes
        self.variant = engine.variant
        self.predict = engine.predict
        self.go = engine.go
        self.coords = engine.coords

    @property
    def actions(self):
        return actions_from_planes(self.engine.coords, self.planes, self.go)

    @property
    def history(self):
        engine = self.engine
        path = engine._read(engine._dll.ca_stone_tree_read, self.row)
        return engine.history + tuple(("pass" if i == len(engine.coords) else engine.coords[i], None, None)
                                      for i in path)

    def observation(self):
        return self.planes[:], self.actions

    priors = staticmethod(StoneGame.priors)
    policy = StoneGame.policy


def _drive(engine, stop, observe, compact=False):
    first = None
    while True:
        if stop():
            raise InterruptedError
        leaves = engine.inputs()
        if not leaves:
            break
        single = first is None or engine.width == 1
        data = yield leaves[0] if single else leaves
        if stop():
            raise InterruptedError
        predictions = [data] if single else data
        if first is None:
            first = predictions[0]
        if observe:
            for leaf, pred in zip(leaves, predictions, strict=True):
                observe(leaf, pred)
        engine.feed(leaves, predictions)
    if compact:
        return engine.report(compact=True)
    report = engine.report()
    report.update(model_id=first["policy_id"], policy_id=first["policy_id"])
    for key in ("wdl", "moves_left"):
        if key in first:
            report[key] = first[key]
    if first.get("rgsc_ready"):
        report["rgsc"] = first["rgsc"]
    if first.get("action_wdl"):
        report["action_wdl"] = first["action_wdl"][report["bestmove"]]
    return report


def tree(game, cfg, *, rng=None, stop=lambda: False, observe=None, batch_size=1, compact=False):
    """Yield encoded inputs for cross-game inference, returning the native search report."""
    with _Tree(game, cfg, batch_size, rng=rng) as engine:
        return (yield from _drive(engine, stop, observe, compact))


class SearchJob(AbstractContextManager):
    """Snapshot synchronously so the caller can immediately play or close the board."""
    def __init__(self, game, options):
        cfg = {**options, **options.get("fusion", {}).get("tree", {})}
        if "strategy" in cfg:
            cfg["algorithm"] = cfg["strategy"]
        self.cancelled = Event()
        self.report = dict(state="running", depth=0, score=0, elapsed_ms=0, nodes=0, pv=[],
                           request_id=cfg.get("request_id", ""))
        network = game.predict and not cfg.get("bootstrap")
        custom = network and game.runtime is None
        width = game.leaf_batch if network and (game.runtime or game.predict_batch) else 1
        self.engine = _Tree(game, cfg, width, direct=not custom)
        self.worker = Thread(target=self._run, args=(custom, game.predict_batch), daemon=True)
        self.worker.start()

    def _run(self, custom, predict_batch):
        try:
            with self.engine:
                if not custom:
                    result = self.engine.run()
                else:
                    it = _drive(self.engine, self.cancelled.is_set, None)
                    try:
                        board = next(it)
                        while True:
                            data = predict_batch(board) if isinstance(board, list) else board.policy()
                            board = it.send(data)
                    except StopIteration as end:
                        result = end.value
                if self.cancelled.is_set():
                    raise InterruptedError
                self.report = result
        except InterruptedError:
            self.report = dict(self.report, state="cancelled")
        except Exception as exc:
            # A cancellation can also race with the native feed call.
            if self.cancelled.is_set():
                self.report = dict(self.report, state="cancelled")
            else:
                self.report = dict(self.report, state="failed", error=str(exc))

    def poll(self):
        return self.report.copy()

    def wait(self, timeout=None):
        self.worker.join(None if timeout is None else timeout/1000)
        return not self.worker.is_alive()

    def cancel(self):
        self.cancelled.set()
        self.engine.cancel()

    def close(self):
        self.cancel()
        self.wait()

    def __exit__(self, *args):
        self.close()
