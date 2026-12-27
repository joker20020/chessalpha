"""Serpens-side job control. Never import a training framework in the UI host."""

import os
import subprocess
from pathlib import Path

from ..training import league, registry


class Trainer:
    def __init__(self, db):
        self.db = Path(db).resolve()
        self.root = self.db.parent / "training"
        self.process = None
        self.folder = None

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

    def dispatch(self, action, params):
        home = registry.namespace(self.root, params["variant"])
        uid = registry.read(home / "desktop-job.json")
        if action in ("start", "resume"):
            if self.running:
                raise ValueError("已有训练任务正在运行")
            if action == "start":
                options = params.get("options", {})
                if not isinstance(options, dict) or "source" in options:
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
            "job": status,
            "busy": busy,
            "active": self.folder.parents[1].name if busy else None,
            "stopping": busy and (self.folder / "stop").exists(),
            "replay": registry.read(home / "latest-replay.json"),
        }

    def close(self):
        if self.running:
            (self.folder / "stop").touch()
            try:
                self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
