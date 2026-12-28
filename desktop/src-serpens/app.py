"""Serpens IPC adapter. All persisted paths and engine handles stay in Python."""

import atexit
import os
from pathlib import Path

from serpens import App, AppPaths

from chessalpha.app.studio import Studio


def create_app():
    app = App()
    folder = os.getenv("CHESSALPHA_DATA")
    directory = Path(folder) if folder else AppPaths("chessalpha").app_data_dir()
    studio = Studio(directory / "games.sqlite3", project_runs=not folder)
    app.state["studio"] = studio
    atexit.register(studio.close)
    app.event("studio.progress", permission="studio:watch", scope="scope")

    @app.command(
        "studio.action",
        permission="studio:command",
        scope="scope",
        params={"scope": str, "action": str, "params": dict},
        with_context=True,
    )
    def command(*, scope, action, params, context):
        if action == "connect":
            window = context.window

            def disconnect():
                with studio.lock:
                    if not studio.closed:
                        studio.review.cancel()
                        studio._invalidate()

            window.on_close(disconnect)
            studio.emit = lambda data: window.emit(
                "studio.progress", {"scope": scope, "data": data}
            )
            action = "snapshot"
        try:
            return {"data": studio.dispatch(action, params)}
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
            return {"error": str(error)}

    return app


def verify(host):
    """Only read the UI. Never submit a move or change a saved game."""
    host.wait(
        lambda: host.windows["main"].run(
            "document.querySelectorAll('[data-square]').length === 90"
        ),
        "ChessAlpha board",
    )
    return {"xiangqi_squares": 90}
