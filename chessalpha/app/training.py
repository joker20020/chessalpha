"""Serpens-side job control. Never import a training framework in the UI host."""

import base64
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

from ..training import corpus, league, registry, settings
from . import checkpoints, library, presets, storage


class Trainer:
    def __init__(self, db, *, project_runs=False):
        self.db = Path(db).resolve()
        self.process = None
        self.maintenance = None
        self.folder = None
        self.upload = None
        self.installed = (league.ROOT / "manifest.json").is_file() and (
            league.ROOT / "runtime/python.exe"
        ).is_file()
        self.root = league.default_root() if project_runs else self.db.parent / "training"

    @property
    def component(self):
        if not self.installed:
            return "dev"
        trainer = league.ROOT / "trainer"
        try:
            flavor = (trainer / "flavor.txt").read_text("ascii").strip()
            if flavor in ("cpu", "cuda") and (trainer / "python.exe").is_file():
                return flavor
        except OSError:
            pass
        return "missing"

    @property
    def installing(self):
        return self.maintenance is not None and self.maintenance.poll() is None

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def interpreter(self):
        python = (
            league.ROOT / "trainer/python.exe"
            if self.installed
            else Path(
                os.getenv(
                    "CHESSALPHA_TRAINER",
                    league.ROOT
                    / ".venv"
                    / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
                )
            )
        )
        if not python.is_file():
            raise ValueError(
                "未找到训练环境，请先在仓库根目录运行 uv sync --locked --group train"
            )
        return python

    def start(self, home, uid):
        python = self.interpreter()
        folder = league.job_dir(home, uid)
        (folder / "stop").unlink(missing_ok=True)
        status = registry.read(folder / "status.json")
        if not status or status["state"] == "done":
            raise ValueError("没有可恢复的任务")
        status.update(state="queued", phase="init", error=None)
        registry.write(folder / "status.json", status)
        registry.write(home / "desktop-job.json", uid)
        with (folder / "worker.log").open("ab") as log:
            self.process = subprocess.Popen(
                [
                    str(python),
                    "-m",
                    "chessalpha.training.league",
                    "--root",
                    str(self.root),
                    "--variant",
                    home.name,
                    "--resume",
                    uid,
                    "--worker",
                ],
                cwd=league.ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.folder = folder

    def discard_upload(self):
        if self.upload:
            _, file, _ = self.upload
            file.unlink(missing_ok=True)
            file.parent.rmdir()
            self.upload = None

    def transfer(self, home, action, p):
        if self.running:
            raise ValueError("请先等待当前任务结束")
        if self.installing:
            raise ValueError("请先完成训练组件安装")
        if action == "begin":
            name = p["name"]
            size = p["size"]
            if (
                not isinstance(name, str)
                or not name.lower().endswith(corpus.SUFFIXES + tuple(registry.MODEL_TYPES))
                or not 1 <= len(name) <= 160
                or any(c in name for c in '/\\:*?"<>|\0')
                or Path(name).is_reserved()
                or type(size) is not int
                or not 0 < size <= 1024**3
            ):
                raise ValueError("请选择支持的非空文件，单个文件上限 1 GiB")
            if home.name in ("go", "gomoku") and Path(name).suffix.lower() != ".onnx":
                raise ValueError("此棋种只支持导入策略 ONNX")
            if Path(name).suffix.lower() in registry.MODEL_TYPES:
                if size > 512 * 1024**2:
                    raise ValueError("模型文件不能超过 512 MiB")
            elif self.component == "missing":
                raise ValueError("请先安装训练组件")
            self.discard_upload()
            token = uuid4().hex
            file = home / "uploads" / token / name
            file.parent.mkdir(parents=True)
            file.touch()
            self.upload = (token, file, size)
            return {"token": token}
        if not self.upload or p["token"] != self.upload[0] or self.upload[1].parents[2] != home:
            raise ValueError("导入会话已失效")
        _, file, size = self.upload
        if action == "chunk":
            if len(p["data"]) > 360000 or file.stat().st_size != p["offset"]:
                raise ValueError("文件块顺序错误")
            chunk = base64.b64decode(p["data"], validate=True)
            if not chunk or len(chunk) + p["offset"] > size:
                raise ValueError("文件大小不符")
            with file.open("ab") as f:
                f.write(chunk)
            return {"received": file.stat().st_size}
        if file.stat().st_size != size:
            raise ValueError("文件不完整")
        if file.suffix.lower() in registry.MODEL_TYPES:
            try:
                return {"key": registry.import_model(home, file)}
            finally:
                self.discard_upload()
        if self.component == "missing":
            self.discard_upload()
            raise ValueError("请先安装训练组件")
        uid = league.create(home, "import", source=file, limit=p.get("limit", 0))
        folder = league.job_dir(home, uid)
        # Keep incomplete uploads with the resumable job so they share its lifecycle.
        target = folder / "upload"
        file.parent.rename(target)
        self.upload = None
        cfg = registry.read(folder / "config.json")
        registry.write(folder / "config.json", {**cfg, "source": str(target / file.name)})
        self.start(home, uid)
        return {"uid": uid}

    def dispatch(self, action, params):
        home = registry.namespace(self.root, params["variant"])
        if action == "storage":
            return storage.Plan(home).preview()
        if action == "cleanup":
            if self.running or self.installing or self.upload:
                raise ValueError("请先结束训练、安装或导入任务")
            return storage.cleanup(home, params)
        if action == "install":
            if not self.installed or self.running or self.installing or self.upload:
                raise ValueError("请先完成当前任务")
            self.maintenance = subprocess.Popen(
                [str(league.ROOT / "Maintenance.exe"), "--components"], cwd=league.ROOT
            )
            action = "status"
        if action in ("start", "resume"):
            if self.installing or self.component == "missing":
                raise ValueError("请先安装训练组件")
            options = params.get("options")
            if (
                self.component == "cpu"
                and isinstance(options, dict)
                and options.get("device") == "cuda"
            ):
                raise ValueError("请先切换至 CUDA 训练组件")
        if action == "presets":
            return presets.manage(home, params)
        if action == "parameters":
            return {
                "fields": settings.FIELDS,
                "px0": presets.PX0,
                "px0_stages": presets.px0_stages(),
                "algorithm_presets": presets.algorithm_presets(),
                "defaults": {k: settings.defaults(k) for k in (*settings.ALL, "trajectory")},
                "trajectory_fields": settings.TRAJECTORY_FIELDS,
                "quick": {k: settings.quick(k) for k in settings.ALL},
            }
        if action in ("begin", "chunk", "finish"):
            return self.transfer(home, action, params)
        if action in ("export", "open_exports"):
            directory = self.root.parent / "exports" / home.name
            if directory.is_symlink() or directory.parent.is_symlink():
                raise ValueError("导出目录不能是链接")
            if action == "open_exports":
                if not directory.is_dir():
                    raise ValueError("请先导出模型")
                if os.name == "nt":
                    os.startfile(directory)
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(directory)])
                return {}
            key = params.get("key")
            if not isinstance(key, str):
                raise ValueError("请选择要导出的模型")
            with ExitStack() as stack:
                with registry.exclusive(home):
                    if library.labels(home).get("model." + key, {}).get("trash"):
                        raise ValueError("请先恢复模型")
                    if params.get("include_moves_left") is not True:
                        return {"path": str(registry.export_model(home, key, directory))}
                    info = registry.verify(home, key, "policy")
                    if info.get("imported") or not info.get("architecture", {}).get("moves_left"):
                        raise ValueError("需要带剩余步数预测头的本地训练权重")
                    tmp = stack.enter_context(TemporaryDirectory(dir=home))
                    weights = Path(tmp) / "weights.pt"
                    checkpoints.freeze(registry.version_dir(home, key) / "weights.pt", weights, key)
                # A training worker can promote or prune versions during conversion.
                if registry.digest(weights) != info["sha256"]["weights.pt"]:
                    raise ValueError("模型校验失败")
                onnx = checkpoints.convert(self.interpreter(), home.name, weights, "policy", Event())
                output = directory / f"{home.name}-policy-{key}-moves.onnx"
                path = registry.publish_export(onnx, output, registry.digest(onnx))
            return {"path": str(path)}
        if action == "endings":
            return registry.read(corpus.locate(home, params["dataset"]) / "endings.json", [])
        if action == "inventory":
            return library.inventory(home, self.folder if self.running else None)
        if action == "rounds":
            folder = library.locate(home, "job", params["key"])
            return library.round_page(folder, params["page"], params.get("through"))
        if action == "detail":
            detail = library.detail(home, params["category"], params["key"])
            if params["category"] == "job":
                err = registry.read(league.job_dir(home, params["key"]) / "status.json").get(
                    "error"
                )
                if err:
                    detail["data"]["error"] = (
                        str(err)
                        .replace(str(self.db.parent), "…")
                        .replace(str(league.ROOT), "…")
                    )
            return detail
        if action == "preview":
            return library.preview(home, params["key"], params["index"])
        if action == "batch":
            if params.get("op") in ("trash", "purge") and (self.running or self.installing or self.upload):
                raise ValueError("请先结束训练、安装或导入任务")
            return library.batch(home, params, self.root.parent / "exports" / home.name)
        if action == "manage":
            if self.running and params["op"] not in ("edit", "restore"):
                raise ValueError("请先停止训练任务再清理")
            library.change(home, params["category"], params["key"], params["op"], params)
            action = "status"
        meta = library.labels(home)
        uid = registry.read(home / "desktop-job.json")
        if action in ("start", "resume"):
            if self.running:
                raise ValueError("已有训练任务正在运行")
            if action == "start":
                options = params.get("options", {})
                if (
                    params["kind"] == "import"
                    or not isinstance(options, dict)
                    or "source" in options
                ):
                    raise ValueError("训练参数无效")
                if options.get("replay") and not isinstance(options["replay"], str):
                    raise ValueError("回放编号无效")
                for category, key in (
                    ("model", options.get("candidate")),
                    ("model", options.get("teacher_key")),
                    ("model", options.get("selfplay_eval")),
                    ("dataset", options.get("dataset")),
                    ("job", (options.get("replay") or "").split("-")[0]),
                ):
                    if key and meta.get(f"{category}.{key}", {}).get("trash"):
                        raise ValueError("数据已移至回收站，请先恢复")
                uid = league.create(
                    home,
                    params["kind"],
                    source=self.db if params.get("records") else None,
                    **options,
                )
            else:
                uid = params.get("uid", uid)
                if uid:
                    if meta.get(f"job.{uid}", {}).get("trash"):
                        raise ValueError("请先恢复任务记录")
                    folder = library.locate(home, "job", uid)
                    with registry.exclusive(folder):
                        pass
            if not uid:
                raise ValueError("没有可恢复的任务")
            self.start(home, uid)
        elif action == "stop":
            if self.running:
                (self.folder / "stop").touch()
        elif action == "select":
            if not params.get("key"):
                raise ValueError("请选择版本")
            if meta.get("model." + params["key"], {}).get("trash"):
                raise ValueError("请先恢复模型")
            registry.select(home, params["key"])
        elif action == "unselect":
            with registry.exclusive(home):
                registry.unselect_locked(home, params.get("key"))
        elif action != "status":
            raise ValueError("未知训练操作")
        folder = league.job_dir(home, uid) if uid else None
        status = registry.read(folder / "status.json") if folder else None
        busy = self.running
        if (
            status
            and status["state"] in ("running", "queued")
            and not (busy and folder == self.folder)
        ):
            status.update(state="failed", error="进程已退出，请查看 worker.log 或恢复任务")
        if status and status.get("error"):
            status["error"] = (
                status["error"].replace(str(self.db.parent), "…").replace(str(league.ROOT), "…")
            )
        return {
            **library.visible(home, meta),
            "job": status,
            "busy": busy,
            "component": self.component,
            "installing": self.installing,
            "active": self.folder.parents[1].name if busy else None,
            "stopping": busy and (self.folder / "stop").exists(),
            "replay": registry.read(home / "latest-replay.json"),
        }

    def close(self):
        self.discard_upload()
        if self.running:
            (self.folder / "stop").touch()
            try:
                self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
