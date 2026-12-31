"""Typed ctypes boundary for the native ChessAlpha game API."""

import ctypes as C
import json
import os
from pathlib import Path
from threading import Condition, RLock
from weakref import finalize

from ..build import library_path
from ..devices import gpu_ids

ABI_VERSION = 7
BUFFER_SMALL = 1


class EngineError(RuntimeError):
    """An unexpected native operation failed."""


class VersionError(EngineError):
    """The library or request has an incompatible version."""


class ModelError(EngineError):
    """The deployment model is incompatible or corrupt."""


class Tensor(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("byte_capacity", C.c_uint64),
        ("dtype", C.c_uint32),
        ("rank", C.c_uint32),
        ("shape", C.c_uint32 * 4),
    ]

    @classmethod
    def from_cpu(cls, tensor):
        if tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.requires_grad:
            raise ValueError("expected writable contiguous CPU tensor")
        dtype = {"torch.uint8": 1, "torch.int32": 2, "torch.float32": 3}.get(str(tensor.dtype))
        if not dtype or tensor.ndim > 4 or any(n > 0xFFFFFFFF for n in tensor.shape):
            raise ValueError("invalid batch type or dimensions")
        return cls(
            tensor.data_ptr(),
            tensor.numel() * tensor.element_size(),
            dtype,
            tensor.ndim,
            (*tensor.shape, *([1] * (4 - tensor.ndim))),
        )


class StateError(EngineError):
    """The operation is unavailable in this state."""


def load_library(path=None, *, expected=ABI_VERSION):
    if path is None:
        path = library_path(debug=os.environ.get("CHESSALPHA_DEBUG") == "1")
    dll = C.CDLL(str(Path(path).resolve()))
    handle, string = C.c_void_p, C.c_char_p
    output = [C.POINTER(C.c_char), C.c_uint64, C.POINTER(C.c_uint64)]
    dll.ca_abi_version.argtypes = []
    dll.ca_abi_version.restype = C.c_uint32
    version = dll.ca_abi_version()
    if version != expected:
        raise VersionError(f"ABI {version}, expected {expected}")
    dll.ca_last_error.argtypes = []
    dll.ca_last_error.restype = string
    signatures = {
        "ca_runtime_create": [string, C.POINTER(handle)],
        "ca_runtime_destroy": [handle],
        "ca_record_parse": [handle, string, *output],
        "ca_game_create": [handle, string, C.POINTER(handle)],
        "ca_game_destroy": [handle],
        "ca_game_play": [handle, string],
        "ca_game_undo": [handle],
        "ca_game_snapshot": [handle, *output],
        "ca_game_evaluate": [handle, *output],
        "ca_game_policy": [handle, *output],
        "ca_dataset_open": [handle, string, C.POINTER(handle)],
        "ca_dataset_next": [handle, C.POINTER(Tensor), C.c_uint32, C.POINTER(C.c_uint32)],
        "ca_dataset_cursor": [handle, *output],
        "ca_dataset_close": [handle],
        "ca_game_perft": [handle, C.c_uint32, C.c_uint32, *output],
        "ca_job_submit": [handle, handle, string, C.POINTER(handle)],
        "ca_job_poll": [handle, C.POINTER(C.c_uint32), *output],
        "ca_job_cancel": [handle],
        "ca_job_wait": [handle, C.c_uint32],
        "ca_job_destroy": [handle],
    }
    if hasattr(dll, "ca_stones_create"):
        signatures.update(
            ca_stones_create=[string, C.POINTER(handle)],
            ca_stones_destroy=[handle],
            ca_stones_move=[handle, C.c_int32],
            ca_stones_read=[handle, C.c_int32, *output],
            ca_stones_encode=[handle, C.POINTER(C.c_float), C.c_uint64],
            ca_stone_tree_create=[handle, handle, string, C.POINTER(handle)],
            ca_stone_tree_destroy=[handle],
            ca_stone_tree_run=[handle],
            ca_stone_tree_cancel=[handle],
            ca_stone_tree_read=[handle, C.c_int32, *output],
            ca_stone_tree_inputs=[handle, C.POINTER(C.c_float), C.c_uint64, C.POINTER(C.c_uint32)],
            ca_stone_tree_feed=[handle, C.POINTER(C.c_double), C.c_uint64, C.c_int32],
        )
    if hasattr(dll, "ca_placement_policy"):
        signatures["ca_placement_policy"] = [handle, string, C.POINTER(C.c_float), C.c_uint64, *output]
        if hasattr(dll, "ca_placement_batch"):
            signatures["ca_placement_batch"] = signatures["ca_placement_policy"]
    if hasattr(dll, "ca_game_encode"):
        signatures["ca_game_encode"] = [handle, C.POINTER(Tensor), C.c_uint32, *output]
    for name, args in signatures.items():
        function = getattr(dll, name)
        function.argtypes = args
        function.restype = C.c_int32
    return dll


def _check(dll, status):
    if status:
        error = {-1: ValueError, -2: VersionError, -3: StateError, -5: ModelError}.get(
            status, EngineError
        )
        raise error(dll.ca_last_error().decode("utf-8", "replace"))


class _Resource:
    def _own(self, dll, handle, destroy, owner=None):
        self._dll = dll
        self._handle = handle
        self._lock = RLock()
        # A game keeps its runtime alive through native destruction.
        self._cleanup = finalize(self, type(self)._release, destroy, handle, owner)

    @staticmethod
    def _release(destroy, handle, owner):
        destroy(handle)

    def _open(self):
        if not self._handle:
            raise StateError("resource closed")
        return self._handle

    def _read(self, function, *args, capacity=4096):
        with self._lock:
            needed = C.c_uint64()
            while True:
                dst = C.create_string_buffer(capacity)
                status = function(self._open(), *args, dst, capacity, C.byref(needed))
                if status == BUFFER_SMALL and needed.value > capacity:
                    capacity = needed.value
                    continue
                _check(self._dll, status)
                return json.loads(dst.value)

    def close(self):
        with self._lock:
            if self._handle:
                _check(self._dll, self._destroy(self._handle))
                self._cleanup.detach()
                self._handle = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()


def ort_path():
    override = os.getenv("CHESSALPHA_ORT")
    if override:
        return str(Path(override).resolve())
    from importlib.util import find_spec

    package = find_spec("onnxruntime")
    if package and package.origin:
        directory = Path(package.origin).parent / "capi"
        for pattern in ("onnxruntime.dll", "libonnxruntime.so*", "libonnxruntime*.dylib"):
            for file in directory.glob(pattern):
                return str(file.resolve())
    staged = library_path(debug=os.getenv("CHESSALPHA_DEBUG") == "1").parent
    for pattern in ("onnxruntime.dll", "libonnxruntime.so*", "libonnxruntime*.dylib"):
        for file in staged.glob(pattern):
            return str(file.resolve())
    raise ModelError("set CHESSALPHA_ORT to the ONNX Runtime shared library")


class Runtime(_Resource):
    def __init__(
        self,
        library=None,
        *,
        threads=1,
        models=None,
        policies=None,
        batch_size=None,
        queue_size=64,
        batch_us=500,
        inference_gpu=-1,
        inference_gpus=1,
    ):
        dll = load_library(library)
        handle = C.c_void_p()
        paths = {k: os.fspath(v) for k, v in (models or {}).items()}
        settings = {"schema": 1, "threads": threads, "models": paths}
        if type(inference_gpu) is not int or inference_gpu < -1:
            raise ValueError("invalid inference GPU index")
        self._leaf_batch = min(64, batch_size or min(8, threads)) if inference_gpu >= 0 else 1
        self._placement = set(policies or {}) & {"go", "gomoku"}
        if self._placement and not hasattr(dll, "ca_stone_tree_create"):
            raise VersionError("请重新构建引擎以启用围棋和五子棋原生搜索")
        if self._placement and not hasattr(dll, "ca_placement_policy"):
            raise VersionError("请重新构建引擎以启用围棋和五子棋策略")
        if policies:
            if inference_gpu >= 0:
                # Load the CUDA/cuDNN libraries shipped with the training environment
                # before the native runtime loads the ORT provider plugin.
                try:
                    import torch
                except ImportError as exc:
                    raise ModelError("CUDA 推理需要安装 cuda 依赖组") from exc
                try:
                    ids = gpu_ids(inference_gpu, inference_gpus, torch.cuda.device_count())
                except ValueError as exc:
                    raise ModelError(f"CUDA 推理设备配置错误，{exc}") from exc
                settings["inference_gpu"] = inference_gpu
                if len(ids) > 1:
                    settings["inference_gpus"] = len(ids)
            settings.update(
                policies={k: os.fspath(v) for k, v in policies.items()},
                ort=ort_path(),
                batch_us=batch_us,
                queue_size=queue_size,
            )
            if batch_size is not None:
                settings["batch_size"] = batch_size
        config = json.dumps(settings).encode()
        try:
            _check(dll, dll.ca_runtime_create(config, C.byref(handle)))
        except ModelError as exc:
            if policies and inference_gpu >= 0:
                raise ModelError(f"CUDA 推理初始化失败，请检查模型和 onnxruntime-gpu 环境。{exc}") from exc
            raise
        self._destroy = dll.ca_runtime_destroy
        self._own(dll, handle, self._destroy)

    def parse_record(self, variant, moves, *, start="startpos", result="*", pgn=False):
        payload = json.dumps(
            {
                "schema": 1,
                "variant": variant,
                "moves": moves,
                "start": start,
                "result": result,
                "pgn": pgn,
            }
        ).encode()
        return self._read(self._dll.ca_record_parse, payload, capacity=24576)

    def game(self, variant="chess", *, start="startpos", moves=(), rules=None):
        if variant in ("go", "gomoku"):
            from .stones import StoneGame
            with self._lock:
                self._open()
                return StoneGame(variant, start, moves, rules,
                                 self._placement_policy if variant in self._placement else None,
                                 leaf_batch=self._leaf_batch, runtime=self)
        config = {"schema": 1, "variant": variant, "start": start, "moves": list(moves)}
        if rules is not None:
            config["rules"] = rules
        return Game(self, config)

    def _placement_policy(self, variant, planes):
        data = (C.c_float * len(planes))(*planes)
        return self._read(self._dll.ca_placement_policy, variant.encode(), data, len(data), capacity=131072)

    def _placement_batch(self, boards):
        observations = [board.observation() for board in boards]
        flat = [x for planes, _ in observations for x in planes]
        data = (C.c_float * len(flat))(*flat)
        rows = self._read(self._dll.ca_placement_batch, boards[0].variant.encode(), data, len(data),
                          capacity=16384 * len(boards))
        for board, (_, actions), row in zip(boards, observations, rows, strict=True):
            row["priors"] = board.priors(row["logits"], actions)
        return rows

    def selfplay(self, variant, output, *, request_id, **options):
        with self._lock:
            return Job(
                self,
                dict(variant=variant, output=os.fspath(output), request_id=request_id, **options),
                kind="selfplay",
            )

    def policy_dataset(
        self, directories, variant, *, seed=0, cursor=None, capacity=0, shuffle_rows=512
    ):
        cfg = {
            "schema": 1,
            "paths": [os.fspath(d) for d in directories],
            "variant": variant,
            "seed": seed,
        }
        if capacity:
            cfg["capacity"] = capacity
        if shuffle_rows != 512:
            cfg["shuffle_rows"] = shuffle_rows
        if cursor is not None:
            cfg["cursor"] = cursor
        return Dataset(self, cfg)

    def dataset(self, path, variant, *, split="train", seed=0, beta=0.7, cursor=None, pika=None):
        cfg = {
            "schema": 1,
            "path": os.fspath(path),
            "variant": variant,
            "split": split,
            "seed": seed,
            "beta": beta,
        }
        if pika is not None:
            cfg["pika"] = pika
        if cursor is not None:
            cfg["cursor"] = cursor
        return Dataset(self, cfg)


class Dataset(_Resource):
    def __init__(self, runtime, config):
        dll = runtime._dll
        handle = C.c_void_p()
        with runtime._lock:
            _check(
                dll,
                dll.ca_dataset_open(runtime._open(), json.dumps(config).encode(), C.byref(handle)),
            )
            self._destroy = dll.ca_dataset_close
            self._own(dll, handle, self._destroy, runtime)

    def cursor(self):
        return self._read(self._dll.ca_dataset_cursor)

    def read_into(self, *tensors):
        buffers = (Tensor * len(tensors))(*(Tensor.from_cpu(t) for t in tensors))
        n = C.c_uint32()
        with self._lock:
            status = self._dll.ca_dataset_next(self._open(), buffers, len(tensors), C.byref(n))
            if status != 2:
                _check(self._dll, status)
        return n.value


class Game(_Resource):
    def __init__(self, runtime, config):
        self._runtime = runtime
        payload = json.dumps(config, ensure_ascii=False).encode("utf-8")
        dll = runtime._dll
        handle = C.c_void_p()
        with runtime._lock:
            _check(dll, dll.ca_game_create(runtime._open(), payload, C.byref(handle)))
            self._destroy = dll.ca_game_destroy
            self._own(dll, handle, self._destroy, runtime)

    def play(self, move: str):
        if not isinstance(move, str) or "\0" in move:
            raise ValueError("expected a coordinate move")
        with self._lock:
            _check(self._dll, self._dll.ca_game_play(self._open(), move.encode("utf-8")))

    def undo(self):
        with self._lock:
            _check(self._dll, self._dll.ca_game_undo(self._open()))

    def snapshot(self):
        return self._read(self._dll.ca_game_snapshot)

    def policy(self):
        return self._read(self._dll.ca_game_policy, capacity=512 * 1024)

    def encode_into(self, planes, *, check_wins=False):
        """Fill one CPU float32 observation. Optionally return (legal map, winning moves)."""
        if not hasattr(self._dll, "ca_game_encode"):
            raise VersionError("rebuild the native library for direct observation encoding")
        buffer = Tensor.from_cpu(planes)
        return self._read(self._dll.ca_game_encode, C.byref(buffer), int(check_wins))

    def evaluate(self):
        return self._read(self._dll.ca_game_evaluate)

    def annotate(self, moves, *, depth=4, **options):
        with self._lock:
            return Job(self, dict(moves=list(moves), depth=depth, **options), kind="annotate")

    def search(self, **options):
        with self._lock:
            return Job(self, options)

    def perft(self, depth: int, *, divide=False):
        if type(depth) is not int or not 0 <= depth <= 6:
            raise ValueError("perft depth must be an integer in 0..6")
        return self._read(self._dll.ca_game_perft, depth, int(bool(divide)), capacity=16384)


class Job(_Resource):
    """A snapshot search. Closing an unfinished job cancels and drains it."""

    def __init__(self, game, options, kind="search"):
        runtime = game if kind == "selfplay" else game._runtime
        dll = runtime._dll
        handle = C.c_void_p()
        data = json.dumps(dict(schema=1, kind=kind, **options)).encode()
        _check(
            dll,
            dll.ca_job_submit(
                runtime._open(), None if kind == "selfplay" else game._open(), data, C.byref(handle)
            ),
        )
        self._readers = 0
        self._destroy = dll.ca_job_destroy
        self._own(dll, handle, self._destroy, runtime)
        self._idle = Condition(self._lock)

    @staticmethod
    def _release(destroy, handle, owner):
        owner._dll.ca_job_cancel(handle)
        owner._dll.ca_job_wait(handle, 0xFFFFFFFF)
        destroy(handle)

    def cancel(self):
        with self._lock:
            _check(self._dll, self._dll.ca_job_cancel(self._open()))

    def wait(self, timeout_ms=0xFFFFFFFF):
        if not 0 <= timeout_ms <= 0xFFFFFFFF:
            raise ValueError("invalid timeout")
        # Pin the handle without blocking cancel or poll while the GIL is released.
        with self._idle:
            handle = self._open()
            self._readers += 1
        try:
            status = self._dll.ca_job_wait(handle, timeout_ms)
            if status == 3:
                return False
            _check(self._dll, status)
            return True
        finally:
            with self._idle:
                self._readers -= 1
                self._idle.notify_all()

    def poll(self):
        state = C.c_uint32()
        result = self._read(self._dll.ca_job_poll, C.byref(state))
        result["state"] = ("queued", "running", "done", "cancelled", "failed")[state.value]
        return result

    def close(self):
        with self._lock:
            if self._handle:
                self.cancel()
                self.wait()
                self._idle.wait_for(lambda: not self._readers)
                super().close()
