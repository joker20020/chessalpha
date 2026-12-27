"""Whole-game splits and native teacher annotation. No PyTorch dependency."""

import hashlib
import json
import os
import shutil
import sqlite3
import struct
import tempfile
import time
import zlib
from contextlib import closing, contextmanager
from pathlib import Path

from ..bindings import Runtime, StateError


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        # A short-lived WebView status reader can deny delete sharing on Windows.
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def records(path, variant):
    path = Path(path)
    if path.suffix.lower() in (".db", ".sqlite3"):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            sql = "SELECT * FROM games WHERE variant=?"
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='game_labels'"
            ).fetchone():
                sql += " AND NOT EXISTS (SELECT 1 FROM game_labels WHERE game=id AND trashed=1)"
            for game in db.execute(sql + " ORDER BY id", (variant,)):
                moves = db.execute(
                    "SELECT parent,move FROM moves WHERE game=? AND idx>0 ORDER BY idx",
                    (game["id"],),
                )
                yield dict(game, moves=[list(r) for r in moves])
        return
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".jsonl":
            for line in f:
                if line.strip():
                    yield json.loads(line)
        else:
            obj = json.load(f)
            yield from obj if isinstance(obj, list) else [obj]


def line(record):
    moves = record.get("moves", [])
    if record.get("schema", 1) != 1 or not isinstance(moves, list):
        raise ValueError("invalid game schema")
    if "cursor" not in record:
        if not all(isinstance(m, str) for m in moves):
            raise ValueError("expected coordinate moves")
        return moves
    cursor = record["cursor"]
    if type(cursor) is not int or not 0 <= cursor <= len(moves):
        raise ValueError("invalid game cursor")
    selected = []
    while cursor:
        parent, move = moves[cursor - 1]
        if type(parent) is not int or not 0 <= parent < cursor or not isinstance(move, str):
            raise ValueError("invalid game branch")
        selected.append(move)
        cursor = parent
    return selected[::-1]


def prepare(
    source,
    output,
    variant,
    *,
    depth=3,
    threads=1,
    valid=0.1,
    seed=42,
    teacher=None,
    stop=lambda: False,
    progress=lambda **event: None,
    search_options=None,
):
    if (
        not 0 <= valid < 1
        or not 0 <= depth <= 64
        or Path(source).resolve() == Path(output).resolve()
        or (teacher and Path(teacher).resolve() == Path(output).resolve())
    ):
        raise ValueError("invalid split, depth or output")
    games = {}
    with Runtime(threads=threads, models={variant: teacher} if teacher else {}) as runtime:
        for record in records(source, variant):
            if stop():
                raise InterruptedError
            if record["variant"] != variant:
                raise ValueError("mixed variants")
            moves = line(record)
            with runtime.game(
                variant, start=record.get("start", "startpos"), rules=record.get("rules")
            ) as game:
                snap = game.snapshot()
            gid = hashlib.sha256(encode([variant, snap["fen"], moves])).hexdigest()
            result = record.get("result", "*")
            if result not in ("*", "1-0", "0-1", "1/2-1/2"):
                raise ValueError("invalid game result")
            if snap["result"] != "*" and not moves:
                if result not in ("*", snap["result"]):
                    raise ValueError("result disagrees with replay")
                continue
            # Unlabeled games cannot occupy a split slot in result-only mode.
            if depth == 0 and result == "*":
                try:
                    with runtime.game(variant, start=snap["fen"], moves=moves) as end:
                        result = end.snapshot()["result"]
                except StateError as exc:
                    raise ValueError(f"{gid}: invalid game record") from exc
                if result == "*":
                    continue
            if gid in games and games[gid]["result"] != "*":
                if result not in ("*", games[gid]["result"]):
                    raise ValueError("conflicting duplicate results")
                continue
            games[gid] = {"start": snap["fen"], "moves": moves, "result": result}

        if not games:
            raise ValueError("empty source")
        order = sorted(games, key=lambda gid: hashlib.sha256(encode([seed, gid])).digest())
        nvalid = min(len(order) - 1, max(1, round(valid * len(order)))) if valid else 0
        header = {
            "schema": 1,
            "encoding": 1,
            "variant": variant,
            "rules": snap["rules"],
            "seed": seed,
            "teacher": snap["model_id"] if depth else None,
            "depth": depth,
            "threads": threads,
            "search": search_options or {},
            "games": [],
            "rows": {"train": 0, "valid": 0},
        }
        training_inputs = set()
        digest = hashlib.sha256()
        with tempfile.TemporaryFile() as body:
            for i, gid in enumerate(order):
                if i % 20 == 0 or i == len(order) - 1:
                    progress(processed=i, target=len(order))
                record = games[gid]
                split = "train" if i < len(order) - nvalid else "valid"
                with (
                    runtime.game(variant, start=record["start"]) as game,
                    game.annotate(record["moves"], depth=depth, **(search_options or {})) as job,
                ):
                    while not job.wait(200):
                        if stop():
                            raise InterruptedError
                    if stop():
                        raise InterruptedError
                    report = job.poll()
                if report["state"] != "done":
                    raise ValueError(f"{gid}: {report['stop_reason']}")
                if report["result"] != "*":
                    if record["result"] not in ("*", report["result"]):
                        raise ValueError("result disagrees with replay")
                    record["result"] = report["result"]
                keys = report["inputs"]
                keep = [True] * len(keys)
                if split == "train":
                    training_inputs.update(keys)
                else:
                    keep = [k not in training_inputs for k in keys]
                data = encode(dict(record, scores=report["scores"], keep=keep))
                header["games"].append(
                    {
                        "id": gid,
                        "split": split,
                        "offset": body.tell(),
                        "size": len(data),
                        "crc": zlib.crc32(data),
                        "rows": sum(keep),
                    }
                )
                header["rows"][split] += sum(keep)
                body.write(struct.pack("<I", len(data)))
                body.write(data)
                digest.update(data)
            if not header["rows"]["train"]:
                raise ValueError("no labeled training positions")
            header["body_size"] = body.tell()
            digest.update(encode(header))
            header["id"] = digest.hexdigest()
            raw = encode(header)
            body.seek(0)
            with atomic_output(output) as tmp:
                with tmp.open("wb") as dst:
                    dst.write(struct.pack("<8sII", b"CADATA1", len(raw), zlib.crc32(raw)))
                    dst.write(raw)
                    shutil.copyfileobj(body, dst)
                with runtime.dataset(tmp, variant):
                    pass
    return header
