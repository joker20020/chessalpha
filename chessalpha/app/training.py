"""Serpens-side job control. Never import a training framework in the UI host."""

import base64
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from ..training import corpus, league, registry, settings


class Trainer:
    def __init__(self, db):
        self.db = Path(db).resolve()
        self.root = self.db.parent / "training"
        self.process = None
        self.folder = None
        self.upload = None

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self, home, uid):
        python = Path(
            os.getenv(
                "CHESSALPHA_TRAINER",
                league.ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
            )
        )
        if not python.is_file():
            raise ValueError("未找到训练环境，请先在仓库根目录运行 uv sync --locked --group train")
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
        if action == "begin":
            name = p["name"]
            size = p["size"]
            if (
                not isinstance(name, str)
                or not name.lower().endswith(corpus.SUFFIXES)
                or not 1 <= len(name) <= 160
                or any(c in name for c in '/\\:*?"<>|\0')
                or Path(name).is_reserved()
                or type(size) is not int
                or not 0 < size <= 1024**3
            ):
                raise ValueError("请选择支持的非空文件，单个文件上限 1 GiB")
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
        uid = league.create(home, "import", source=file, limit=p.get("limit", 0))
        self.upload = None
        self.start(home, uid)
        return {"uid": uid}

    def dispatch(self, action, params):
        home = registry.namespace(self.root, params["variant"])
        if action == "parameters":
            return {
                "fields": settings.FIELDS,
                "defaults": {k: settings.defaults(k) for k in settings.ALL},
            }
        if action in ("begin", "chunk", "finish"):
            return self.transfer(home, action, params)
        if action == "endings":
            return registry.read(corpus.locate(home, params["dataset"]) / "endings.json", [])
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
                uid = league.create(
                    home,
                    params["kind"],
                    source=self.db if params.get("records") else None,
                    **options,
                )
            if not uid:
                raise ValueError("没有可恢复的任务")
            self.start(home, uid)
        elif action == "stop":
            if self.running:
                (self.folder / "stop").touch()
        elif action == "select":
            if not params.get("key"):
                raise ValueError("请选择版本")
            registry.select(home, params["key"])
        elif action == "rollback":
            registry.select(home)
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
            **registry.catalog(home),
            "datasets": corpus.datasets(home),
            "job": status,
            "busy": busy,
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
