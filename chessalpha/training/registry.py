"""Immutable model artifacts and atomic selection, shared by trainer and desktop."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .data import atomic_output

FILES = {"policy": ("model.onnx", "weights.pt"), "nnue": ("model.nnue",)}
MODEL_TYPES = {".onnx": "policy", ".nnue": "nnue"}
EMPTY = {"policy": None, "nnue": None}


def read(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def write(path, data):
    with atomic_output(path) as temp:
        temp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf8")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("目录已有写入任务") from e
        yield


def namespace(root, variant):
    if variant not in ("chess", "xiangqi"):
        raise ValueError("未知棋种")
    return Path(root) / variant


def current(home):
    return read(home / "current.json", {"selected": EMPTY, "previous": None})


def version_dir(home, key):
    if not re.fullmatch(r"[0-9a-f]{32}-[1-9][0-9]{0,3}", key):
        raise ValueError("无效版本号")
    return home / "versions" / key


def import_model(home, source):
    """Publish an inference file only after the native engine accepts the staged copy."""
    from ..bindings import Runtime

    kind = MODEL_TYPES.get(source.suffix.lower())
    if not kind or not 0 < source.stat().st_size <= 512 * 1024**2:
        raise ValueError("请选择非空的 ONNX 或 NNUE 模型，最大 512 MiB")
    key = uuid4().hex + "-1"
    folder = version_dir(home, key)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        file = Path(tmp) / FILES[kind][0]
        shutil.copyfile(source, file)
        paths = {home.name: file}
        options = {"policies": paths} if kind == "policy" else {"models": paths}
        with Runtime(**options) as runtime, runtime.game(home.name) as game:
            identity = (
                game.policy()["policy_id"] if kind == "policy" else game.evaluate()["model_id"]
            )
        info = {
            "key": key,
            "variant": home.name,
            "kind": kind,
            "id": identity,
            "name": source.name,
            "created": time.time(),
            "imported": True,
            "metrics": {},
            "sha256": {file.name: digest(file)},
        }
        write(Path(tmp) / "version.json", info)
        Path(tmp).rename(folder)
    return key


def verify(home, key, kind):
    folder = version_dir(home, key)
    info = read(folder / "version.json")
    if not info or info["variant"] != home.name or info["kind"] != kind or info["key"] != key:
        raise ValueError("模型版本不匹配")
    files = FILES[kind][:1] if info.get("imported") else FILES[kind]
    for file in files:
        if digest(folder / file) != info["sha256"][file]:
            raise ValueError("模型校验失败")
    return info


def models(home, selection):
    paths = {}
    for kind, key in selection.items():
        if key:
            verify(home, key, kind)
            paths[kind] = version_dir(home, key) / FILES[kind][0]
    return paths


def select(home, key=None, *, expected=None):
    with exclusive(home):
        old = current(home)
        if expected is not None and old["selected"] != expected:
            return False
        if key:
            info = read(version_dir(home, key) / "version.json")
            if not info or info["kind"] not in FILES:
                raise ValueError("找不到版本")
            new = {**old["selected"], info["kind"]: key}
        else:
            new = old["previous"]
            if new is None:
                raise ValueError("无可回滚的版本")
        models(home, new)
        if new != old["selected"]:
            write(home / "current.json", {"selected": new, "previous": old["selected"]})
        return True


def catalog(home):
    versions = [read(file) for file in (home / "versions").glob("*/version.json")]
    return {**current(home), "versions": sorted(versions, key=lambda v: v["created"], reverse=True)}
