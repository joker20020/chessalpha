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
from .labels import annotate
from .settings import MAX_DEPTH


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


def shard_header(path):
    with Path(path).open("rb") as file:
        prefix = file.read(16)
        if len(prefix) != 16:
            raise ValueError("truncated training shard header")
        magic, size, crc = struct.unpack("<8sII", prefix)
        if magic != b"CADATA1\0" or not 0 < size <= 64 * 1024**2:
            raise ValueError("invalid training shard header")
        raw = file.read(size)
        if len(raw) != size or zlib.crc32(raw) != crc:
            raise ValueError("invalid training shard header")
    return json.loads(raw)


def shard_info(path):
    """Read the split sizes from a native-validated shard without replaying its games."""
    header = shard_header(path)
    games = header["games"]
    rows = {"train": 0, "valid": 0}
    for game in games:
        rows[game["split"]] += game["rows"]
    return dict(games=len(games), rows=sum(rows.values()), teacher_depth=header["depth"],
                teacher=header.get("teacher")), rows


def shard_records(path, variant, limit, *, index=None):
    """Use the original whole-game split even when only labelling a pilot subset."""
    header = shard_header(path)
    if header["variant"] != variant:
        raise ValueError("mixed variants")
    games = header["games"] if index is None else header["games"][index:index+1]
    train = [g for g in games if g["split"] == "train"]
    valid = [g for g in games if g["split"] == "valid"]
    if limit and limit < len(games):
        nv = min(limit - 1, max(1, round(limit * len(valid) / len(games)))) if valid else 0
        train, valid = train[:limit - nv], valid[:nv]
    with Path(path).open("rb") as f:
        base = f.seek(0, 2) - header["body_size"]
        for entry in train + valid:
            yield shard_entry(f, base, entry, header)


def shard_entry(stream, base, entry, header):
    """Random access for a sampled game, with the same checks as sequential replay."""
    stream.seek(base + entry["offset"])
    size, = struct.unpack("<I", stream.read(4))
    if size != entry["size"] or not 0 < size <= 64 * 1024**2:
        raise ValueError("invalid training shard record")
    raw = stream.read(size)
    if len(raw) != size or zlib.crc32(raw) != entry["crc"]:
        raise ValueError("invalid training shard checksum")
    return dict(json.loads(raw), variant=header["variant"], rules=header["rules"], split=entry["split"])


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
    cache=None,
    label_games=0,
    from_selfplay=False,
):
    if (
        not 0 <= valid < 1
        or label_games < 0
        or (cache and Path(cache).resolve() in (Path(source).resolve(), Path(output).resolve()))
        or not 0 <= depth <= MAX_DEPTH
        or Path(source).resolve() == Path(output).resolve()
        or (teacher and Path(teacher).resolve() == Path(output).resolve())
    ):
        raise ValueError("invalid split, depth or output")
    games = {}
    with Runtime(threads=threads, models={variant: teacher} if teacher else {}) as runtime:
        shard = Path(source).suffix.lower() == ".cashard"
        if shard:
            with runtime.dataset(source, variant):
                pass
        source_games = shard_records(source, variant, label_games) if shard else records(source, variant)
        original_split = {}
        for record in source_games:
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
            if shard:
                if gid in original_split:
                    raise ValueError("duplicate game in training shard")
                original_split[gid] = record["split"]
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
            if from_selfplay:
                if record["teacher"] != snap["model_id"]:
                    raise ValueError("自博弈评估模型不一致")
                games[gid]["scores"] = record["scores"]

        if not games:
            raise ValueError("empty source")
        if shard:
            order = list(games)
        else:
            order = sorted(games, key=lambda gid: hashlib.sha256(encode([seed, gid])).digest())
            if label_games:
                order = order[:label_games]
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
            "search": {k: v for k, v in (search_options or {}).items()
                       if k != "nnue_int8" or (teacher and v)},
            "games": [],
            "rows": {"train": 0, "valid": 0},
        }
        training_inputs = set()
        digest = hashlib.sha256()
        # Only internal self-play journals carry trusted search scores. Replay at
        # depth zero to verify legality and compute the native split keys once.
        replay = {**header, "depth": 0} if from_selfplay else header
        reports = annotate(runtime, games, order, replay, cache, stop, progress)
        with tempfile.TemporaryFile() as body, closing(reports):
            for i, report in enumerate(reports):
                gid = order[i]
                record = games[gid]
                split = original_split.get(gid, "train" if i < len(order) - nvalid else "valid")
                if report["result"] != "*":
                    if record["result"] not in ("*", report["result"]):
                        raise ValueError("result disagrees with replay")
                    record["result"] = report["result"]
                keys = report["inputs"]
                if from_selfplay:
                    scores = record.pop("scores")
                    if len(scores) != len(keys) or any(type(s) is not int or abs(s) > 32000 for s in scores):
                        raise ValueError("自博弈局面与评分不匹配")
                    report["scores"] = scores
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
