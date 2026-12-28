"""Bounded parallel Alpha-Beta labelling with a resumable cache of completed games."""
import hashlib
import json
import sqlite3
import time
from collections import deque
from contextlib import ExitStack, closing
from pathlib import Path


def annotate(runtime, games, order, header, cache, stop, progress):
    # Split assignment and game results don't affect the teacher's position scores.
    signature = json.dumps({k: header[k] for k in ("variant", "rules", "teacher", "depth", "search")},
                           sort_keys=True)
    prefix = hashlib.sha256(("ab-root-v1:" + signature).encode()).hexdigest()
    workers = header["threads"] if header["depth"] else 1
    with ExitStack() as stack:
        db = None
        if cache is not None:
            path = Path(cache)
            path.parent.mkdir(parents=True, exist_ok=True)
            db = stack.enter_context(closing(sqlite3.connect(path)))
            db.execute("CREATE TABLE IF NOT EXISTS labels (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
        pending = deque()
        ids = iter(order)
        cached = completed = 0
        last = time.monotonic()
        progress(processed=0, target=len(order), cached=0)
        try:
            while completed < len(order):
                if stop():
                    raise InterruptedError
                while len(pending) < 2 * workers:
                    gid = next(ids, None)
                    if gid is None:
                        break
                    key = prefix + gid
                    hit = db and db.execute("SELECT data FROM labels WHERE key=?", (key,)).fetchone()
                    job = None
                    if not hit:
                        g = games[gid]
                        with runtime.game(header["variant"], start=g["start"]) as game:
                            job = game.annotate(g["moves"], depth=header["depth"], threads=1,
                                                **header["search"])
                    pending.append((key, hit, job))
                key, hit, job = pending[0]
                if hit:
                    report = json.loads(hit[0])
                    cached += 1
                else:
                    while not job.wait(150):
                        if stop():
                            raise InterruptedError
                    report = job.poll()
                    if report["state"] != "done" or report["depth"] != header["depth"]:
                        raise ValueError(f"{order[completed]}: {report['stop_reason']}")
                    job.close()
                    if db:
                        data = {k: report[k] for k in ("result", "inputs", "scores")}
                        db.execute("INSERT OR REPLACE INTO labels VALUES (?,?)", (key, json.dumps(data)))
                pending.popleft()
                completed += 1
                now = time.monotonic()
                if completed in (1, len(order)) or now - last >= .5:
                    if db:
                        db.commit()
                    progress(processed=completed, target=len(order), cached=cached)
                    last = now
                if stop():
                    raise InterruptedError
                yield report
        finally:
            for _, _, job in pending:
                if job:
                    job.cancel()
            for _, _, job in pending:
                if job:
                    job.close()
            if db:
                db.commit()
