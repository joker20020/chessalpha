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
    if variant not in ("chess", "xiangqi", "go", "gomoku"):
        raise ValueError("未知棋种")
    return Path(root) / variant


def current(home):
    # Older manifests also stored a rollback slot. Only the explicit selection is active.
    state = read(home / "current.json", {"selected": EMPTY.copy()})
    return {"selected": state["selected"]}


def version_dir(home, key):
    if not re.fullmatch(r"[0-9a-f]{32}-[1-9][0-9]{0,3}", key):
        raise ValueError("无效版本号")
    return home / "versions" / key


def import_model(home, source):
    """Publish an inference file only after the native engine accepts the staged copy."""
    from ..bindings import Runtime

    kind = MODEL_TYPES.get(source.suffix.lower())
    if home.name in ("go", "gomoku") and kind != "policy":
        raise ValueError("围棋与五子棋仅支持策略 ONNX")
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
            result = game.policy() if kind == "policy" else game.evaluate()
            identity = result["policy_id" if kind == "policy" else "model_id"]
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
        if kind == "nnue":
            info["architecture"] = result["architecture"]
        else:
            info["outputs"] = [name for name in (
                "logits", "value", "draw", "moves_left", "rcas", "action_wdl", "rgsc"
            ) if name in result]
        write(Path(tmp) / "version.json", info)
        Path(tmp).rename(folder)
    return key


def export_model(home, key, directory):
    """Publish only the portable inference file. The caller owns the catalog lock."""
    folder = version_dir(home, key)
    info = read(folder / "version.json")
    if not info or info.get("kind") not in FILES:
        raise ValueError("找不到模型版本")
    kind = info["kind"]
    if info.get("variant") != home.name or info.get("key") != key:
        raise ValueError("模型版本不匹配")
    source = folder / FILES[kind][0]
    if not source.is_file() or source.is_symlink() or folder.is_symlink():
        raise ValueError("模型文件缺失或路径无效")
    expected = info["sha256"][source.name]
    output = directory / f"{home.name}-{kind}-{key}{source.suffix}"
    return publish_export(source, output, expected)


def publish_export(source, output, expected):
    if not 0 < source.stat().st_size <= 512 * 1024**2:
        raise ValueError("模型为空或超过桌面端 512 MiB 导入上限")
    if output.is_symlink() or (output.exists() and digest(output) != expected):
        raise ValueError("导出目录已有不同内容的同名文件，请先移走该文件")
    if output.exists():
        if digest(source) != expected:
            raise ValueError("模型校验失败")
        return output
    with atomic_output(output) as tmp:
        shutil.copyfile(source, tmp)
        if digest(tmp) != expected:
            raise ValueError("模型校验失败")
    return output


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


def select(home, key, *, expected=None):
    with exclusive(home):
        selected = current(home)["selected"]
        if expected is not None and selected != expected:
            return False
        info = read(version_dir(home, key) / "version.json")
        if not info or info["kind"] not in FILES:
            raise ValueError("找不到版本")
        new = {**selected, info["kind"]: key}
        models(home, new)
        if new != selected:
            write(home / "current.json", {"selected": new})
        return True


def unselect_locked(home, key):
    """Caller holds exclusive(home). Never clear a replacement selected by another client."""
    selected = current(home)["selected"]
    if not key or key not in selected.values():
        raise ValueError("此版本未被选用，请刷新模型列表")
    write(home / "current.json", {
        "selected": {kind: None if value == key else value for kind, value in selected.items()}
    })


def catalog(home):
    # A training worker may retire a folder between directory enumeration and read.
    versions = [info for file in (home / "versions").glob("*/version.json") if (info := read(file))]
    return {**current(home), "versions": sorted(versions, key=lambda v: v["created"], reverse=True)}
