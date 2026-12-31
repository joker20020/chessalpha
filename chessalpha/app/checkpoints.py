"""Read-only test inputs. Only the separate training interpreter opens PyTorch files."""

import hashlib
import os
import re
import shutil
import subprocess
import time

from ..training import league, registry, retention
from . import library


def identity(info):
    stamp = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)
    return hashlib.sha256(str(stamp).encode()).hexdigest()[:24]


def catalog(home):
    """Keep source paths private. A rolling train.pt gets a new key on replacement."""
    tags = library.labels(home)
    rows = []
    for status, _ in library.jobs(home):
        job = status.parent
        if tags.get("job." + job.name, {}).get("trash"):
            continue
        if not all(retention.plain(p, directory=True) for p in (home, job.parent, job)):
            continue
        cfg = registry.read(job / "config.json", {})
        if (cfg.get("uid") != job.name or cfg.get("variant") != home.name
                or cfg.get("kind") not in ("nnue", "policy", "rounds", "trajectory")):
            continue
        kind = "nnue" if cfg["kind"] == "nnue" else "policy"
        route = cfg.get("algorithm", "puct") if cfg["kind"] == "rounds" else None
        task = tags.get("job." + job.name, {}).get("name")
        family = library.ROUTE_NAMES.get(route) or ("NNUE" if kind == "nnue" else "策略与价值")
        if cfg.get("rgsc") or cfg.get("rgsc_replay"):
            route, family = "gumbel", "Gumbel + RGSC"
        group = " · ".join(filter(None, ("检查点", task, family, "#" + job.name[:8])))
        for folder in job.iterdir():
            if not re.fullmatch(r"[1-9][0-9]*", folder.name) or not retention.plain(folder, directory=True):
                continue
            for path in folder.glob("train.pt*"):
                match = re.fullmatch(r"train\.pt(?:\.step-([0-9]{12}))?", path.name)
                if not match or not retention.plain(path):
                    continue
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if not info.st_size:
                    continue
                step = match[1]
                saved = time.strftime("%H:%M:%S", time.localtime(info.st_mtime))
                title = f"第 {folder.name} 轮 · " + (f"第 {int(step)} 步" if step else f"本轮最新 {saved}")
                key = f"pt:{job.name}:{folder.name}:{step or 'latest'}:{identity(info)}"
                model = dict(key=key, kind=kind, job=job.name, round=int(folder.name),
                             created=info.st_mtime, group=group,
                             name=f"检查点 · {title} · {family} · #{job.name[:8]}")
                if route:
                    model["algorithm"] = route
                rows.append((step is not None, -info.st_mtime_ns, path, model))
    return {m["key"]: (p, m) for _, _, p, m in sorted(rows)}


def freeze(source, target, key):
    # Checkpoints are atomically replaced. Pin the exact inode before starting the exporter.
    try:
        os.link(source, target, follow_symlinks=False)
    except (OSError, NotImplementedError):
        with source.open("rb") as src, target.open("xb") as dst:
            if key.startswith("pt:") and identity(os.fstat(src.fileno())) != key.split(":")[-1]:
                raise ValueError("检查点已更新，请刷新模型列表")
            shutil.copyfileobj(src, dst)
    else:
        if target.is_symlink() or (key.startswith("pt:") and identity(target.stat()) != key.split(":")[-1]):
            raise ValueError("检查点已更新，请刷新模型列表")


def convert(python, variant, source, kind, stopped):
    if stopped.is_set():
        raise InterruptedError
    output = source.with_suffix(".onnx" if kind == "policy" else ".nnue")
    args = (["chessalpha.training.policy", variant, output, "--checkpoint", source]
            if kind == "policy" else ["chessalpha.training", "export", source, output])
    with subprocess.Popen(
        [str(python), "-m", *args], cwd=league.ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        deadline = time.monotonic() + 180
        while process.poll() is None:
            if stopped.wait(0.1) or time.monotonic() > deadline:
                process.kill()
                if stopped.is_set():
                    raise InterruptedError
                raise ValueError("检查点转换超时，请稍后重试")
        if process.returncode:
            raise ValueError("检查点转换失败，请确认训练组件可用，或改用已导出的模型")
    return output
