"""Stream real game archives into immutable, replay-checked training datasets."""

import argparse
import bz2
import gzip
import hashlib
import io
import json
import re
import time
import zlib
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from ..bindings import Runtime
from . import data, registry

SAMPLES = Path(__file__).resolve().parents[2] / "runs" / "real" / "catalog"
SUFFIXES = (
    ".pgn",
    ".pgns",
    ".pgn.gz",
    ".pgn.bz2",
    ".pgn.zst",
    ".jsonl",
    ".json",
    ".db",
    ".sqlite3",
    ".cashard",
)
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}
TAG = re.compile(r'^\[(\w+)\s+"(.*)"\s*\]$')
LEX = re.compile(r"\{[^}]*\}|;[^\n]*|[(){}]|\$\d+|[^\s{}();$]+|\$")


def game(tags, body, variant):
    declared = tags.get("Game", tags.get("Variant", "")).lower()
    if declared and declared not in (
        ("chinese chess", "xiangqi", "chinese")
        if variant == "xiangqi"
        else ("chess", "standard", "normal")
    ):
        raise ValueError("棋种不匹配")
    start = tags.get("FEN", "startpos")
    outcome = tags.get("Result", "*")
    moves = []
    depth = 0
    finished = False
    for part in LEX.finditer(body):
        t = part.group()
        if t in ("{", "}"):
            raise ValueError("注释不完整")
        if t.startswith(("{", ";", "$")):
            continue
        if t == "(":
            depth += 1
            continue
        if t == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("变化分支不完整")
            continue
        if depth:
            continue
        t = re.sub(r"^(?:[0-9]+\.+|\.+)", "", t)
        if not t or t in ("!", "?", "!!", "!?", "?!", "??", "e.p."):
            continue
        if finished:
            raise ValueError("结果后还有着法")
        if t in RESULTS:
            if outcome != "*" and outcome != t:
                raise ValueError("头部和正文结果不同")
            outcome = t
            finished = True
        else:
            moves.append(t)
    if depth:
        raise ValueError("变化分支不完整")
    return {"variant": variant, "start": start, "result": outcome, "moves": moves}


def pgn_records(path, variant):
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix.lower(), open)
    if path.suffix.lower() == ".zst":
        import zstandard

        opener = zstandard.open
    with opener(path, "rb") as raw_file, io.BufferedReader(raw_file) as stream:
        tags = {}
        body = []
        size = 0
        pending = ""
        for raw in stream:
            try:
                line = raw.decode("utf-8-sig").strip()
            except UnicodeDecodeError:
                line = raw.decode("gb18030", errors="replace").strip()
            if not line or line.startswith("%"):
                continue
            # Some WXF names contain a literal newline before the closing quote.
            if pending:
                if line.startswith("[") or len(pending) > 4096:
                    raise ValueError("PGN 标签未闭合")
                line = pending + " " + line
                pending = ""
            if line.startswith("[") and not line.endswith("]"):
                pending = line
                continue
            tag = TAG.fullmatch(line)
            if tag:
                if body:
                    yield tags, "\n".join(body)
                    tags = {}
                    body = []
                    size = 0
                tags[tag[1]] = tag[2]
            else:
                size += len(line)
                if size > 2_000_000:
                    raise ValueError("单局过长，请检查 PGN 标头与分隔")
                body.append(line)
        if pending:
            raise ValueError("PGN 标签未闭合")
        if body or tags:
            yield tags, "\n".join(body)


@lru_cache(maxsize=16)
def _shard_teacher(path, mtime_ns):
    # Legacy catalog entries lack label provenance. Don't parse large headers on every UI poll.
    header = data.shard_header(path)
    return header["depth"], header.get("teacher")


def datasets(home):
    found = []
    for base in (home, SAMPLES / home.name):
        if base != home and base.resolve() == home.resolve():
            continue
        for path in (base / "datasets").glob("*/summary.json"):
            summary = registry.read(path)
            if summary and summary["variant"] == home.name:
                if summary.get("shard") and "teacher_depth" not in summary:
                    shard = path.parent / "samples.cashard"
                    try:
                        summary["teacher_depth"], summary["teacher"] = _shard_teacher(
                            shard, shard.stat().st_mtime_ns
                        )
                    except (OSError, ValueError, KeyError):
                        pass  # A damaged dataset must remain visible for removal.
                found.append(summary)
    return sorted(found, key=lambda s: s["created"], reverse=True)


def locate(home, key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("无效数据集编号")
    for base in (home, SAMPLES / home.name):
        folder = base / "datasets" / key
        summary = registry.read(folder / "summary.json")
        if summary and summary["variant"] == home.name and summary["id"] == key:
            return folder
    raise ValueError("找不到数据集，请重新导入")


def verify(folder):
    info = registry.read(folder / "summary.json")
    files = ("samples.cashard",) if info and info.get("shard") else ("games.jsonl", "manifest.json")
    if not info or any(registry.digest(folder / name) != info["sha256"][name] for name in files):
        raise ValueError("数据集校验失败，请重新导入")
    return info


def publish_shard(home, key, name, header, **metadata):
    """The summary is the publication marker for a fully written NNUE shard."""
    folder = home / "datasets" / key
    count = len(header["games"])
    rows = sum(g["rows"] for g in header["games"])
    summary = dict(
        variant=home.name, id=key, name=name, created=time.time(), games=count, rows=rows,
        known=rows, invalid=0, errors=[], shard=True, teacher_depth=header["depth"],
        teacher=header.get("teacher"), duplicates=0, total=count, endings=0, limit=0,
        sha256={"samples.cashard": registry.digest(folder / "samples.cashard")},
    )
    summary.update(metadata)
    registry.write(folder / "summary.json", summary)
    return summary


def ingest(
    home, source, *, key=None, name=None, limit=0, progress=lambda **e: None, stop=lambda: False
):
    variant = home.name
    key = key or uuid4().hex
    path = Path(source)
    if not path.name.lower().endswith(SUFFIXES) or limit < 0:
        raise ValueError("不支持的文件类型或导入局数")
    folder = home / "datasets" / key
    if (folder / "summary.json").exists():
        return verify(folder)
    if path.suffix.lower() == ".cashard":
        import shutil

        import torch

        target = folder / "samples.cashard"
        with data.atomic_output(target) as tmp, Runtime() as engine:
            shutil.copyfile(path, tmp)
            rows = 0
            for split in ("train", "valid"):
                with engine.dataset(tmp, variant, split=split) as reader:
                    x = torch.empty((256, 2, 32), dtype=torch.int32)
                    y = torch.empty(256)
                    while n := reader.read_into(x, y):
                        if stop():
                            raise InterruptedError
                        rows += n
                if not rows:
                    raise ValueError("NNUE 数据集缺少训练样本")
            header = data.shard_header(tmp)
            if rows != sum(g["rows"] for g in header["games"]):
                raise ValueError("NNUE 数据集样本数不一致")
        return publish_shard(home, key, name or path.name, header)
    is_pgn = path.name.lower().endswith((".pgn", ".pgns", ".pgn.gz", ".pgn.bz2", ".pgn.zst"))
    records = pgn_records(path, variant) if is_pgn else data.records(path, variant)
    seen = {}
    entries = []
    endings = []
    errors = []
    duplicates = invalid = unknown = rows = known = total = 0
    rules = variant + "-casual-v1"

    def update():
        progress(
            phase="import",
            games=len(entries),
            rows=rows,
            invalid=invalid,
            duplicates=duplicates,
            total=total,
        )

    update()
    with (
        Runtime() as engine,
        data.atomic_output(folder / "games.jsonl") as tmp,
        tmp.open("wb") as dst,
    ):
        for entry in records:
            if stop():
                raise InterruptedError
            total += 1
            if total % 100 == 0:
                update()
            try:
                record = game(*entry, variant) if is_pgn else entry
                if record.get("variant") != variant or record.get("rules", rules) != rules:
                    raise ValueError("棋种或规则不匹配")
                normalized = engine.parse_record(
                    variant,
                    data.line(record),
                    start=record.get("start", "startpos"),
                    result=record.get("result", "*"),
                    pgn=is_pgn,
                )
                ending = normalized.pop("ending")
                outcome = normalized["result"]
                gid = hashlib.sha256(
                    data.encode([variant, normalized["start"], normalized["moves"]])
                ).hexdigest()
                if gid in seen:
                    if seen[gid] != outcome and "*" not in (outcome, seen[gid]):
                        raise ValueError("重复棋谱的结果矛盾")
                    duplicates += 1
                    continue
                seen[gid] = outcome
            except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
                invalid += 1
                if len(errors) < 5:
                    errors.append(f"第 {total} 局 · {str(e)[:110]}")
                continue
            raw = data.encode(normalized)
            n = len(normalized["moves"])
            entries.append(
                {
                    "id": gid,
                    "index": len(entries),
                    "rows": n,
                    "result": outcome,
                    "offset": dst.tell(),
                    "bytes": len(raw),
                    "crc": zlib.crc32(raw),
                }
            )
            dst.write(raw + b"\n")
            rows += n
            unknown += outcome == "*"
            if outcome != "*":
                known += n
            if ending and len(endings) < 100:
                endings.append(dict(ending, number=total, result=outcome))
            if limit and len(entries) >= limit:
                break
        update()
        if not entries:
            raise ValueError("没有合法对局。" + (errors[0] if errors else "请核对文件和棋种"))
    meta = {
        "schema": 1,
        "encoding": 1,
        "variant": variant,
        "rules": rules,
        "games": len(entries),
        "source": "record-v1",
        "run": key,
    }
    registry.write(
        folder / "manifest.json",
        {"complete": True, "meta": meta, "rows": rows, "truncated": unknown, "games": entries},
    )
    registry.write(folder / "endings.json", endings)
    summary = {
        "variant": variant,
        "id": key,
        "name": name or path.name,
        "created": time.time(),
        "games": len(entries),
        "rows": rows,
        "known": known,
        "invalid": invalid,
        "errors": errors,
        "duplicates": duplicates,
        "total": total,
        "endings": len(endings),
        "limit": limit,
        "sha256": {n: registry.digest(folder / n) for n in ("games.jsonl", "manifest.json")},
    }
    registry.write(folder / "summary.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("variant", choices=("chess", "xiangqi"))
    cli.add_argument("source", type=Path)
    cli.add_argument("--root", type=Path, default=SAMPLES)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--name")
    args = cli.parse_args()
    print(
        json.dumps(
            ingest(
                registry.namespace(args.root, args.variant),
                args.source,
                limit=args.limit,
                name=args.name,
            ),
            ensure_ascii=False,
        )
    )
