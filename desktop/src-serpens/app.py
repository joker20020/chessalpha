"""Serpens IPC adapter. All persisted paths and engine handles stay in Python."""

import atexit
import json
import os
from pathlib import Path

from serpens import App, AppPaths
from serpens.ipc.protocol import MAX_MESSAGE_BYTES

from chessalpha.app.studio import Studio


def training_reply(data, resources):
    # Match Serpens' ASCII JSON size check, leaving room for the result envelope.
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False)
    limit = MAX_MESSAGE_BYTES - 2048
    if len(encoded) <= limit:
        return {"data": data}
    # Quoting a JSON fragment as a string can double its size. Keep one
    # document-local snapshot so reading it never reruns a training action.
    size = limit // 2
    handle = resources.add(encoded[i:i + size] for i in range(0, len(encoded), size))
    return {"training_reply": handle}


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
            if action == "training.read_reply":
                return {"data": context.resources.page(params["handle"], params["offset"], 1)}
            if action == "training.close_reply":
                context.resources.release(params["handle"])
                return {"data": True}
            data = studio.dispatch(action, params)
            if action.startswith(("training.", "validation.")) or action == "match.models":
                return training_reply(data, context.resources)
            return {"data": data}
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
