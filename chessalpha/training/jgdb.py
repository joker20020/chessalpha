"""Build a replay-checked 19x19 professional subset of Joe's Go Database."""

import argparse
import hashlib
import os
import re
import tarfile
import tempfile
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from ..bindings.stones import RULES, StoneGame
from . import corpus, data, registry

URL = "https://data.pjreddie.com/files/jgdb.tar.gz"
SHA256 = "0e16a88b094d74fb86472a4169355fd28e385072ca2b43ff2cd5e2ae3b56fce1"
KEY = hashlib.sha256((SHA256 + ":pro-km75-v1").encode()).hexdigest()[:32]
SPLITS = {"train": "train", "val": "valid", "test": "test"}
ROOT = re.compile(rb"(?:[A-Z]+\[[^\[\]]*\])+")
MOVES = re.compile(rb"(?:;[BW]\[(?:[a-s]{2}|tt)?\])+")
RANK = re.compile(rb"[1-9]p")
RESULT = re.compile(rb"[BW]\+(?:R|[0-9]+\.5)")


def parse(raw):
    """Only accept the flat, comment-free SGF subset distributed in JGDB."""
    raw = b"".join(raw.split())
    if not raw.startswith(b"(;") or not raw.endswith(b")"):
        return None
    header, _, body = raw[2:-1].partition(b";")
    if not ROOT.fullmatch(header):
        return None
    tags = re.findall(rb"([A-Z]+)\[([^\]]*)\]", header)
    fields = dict(tags)
    if (len(tags) != len(fields) or fields.keys() - {b"BR", b"WR", b"KM", b"SZ", b"RE"}
            or fields.get(b"SZ", b"19") != b"19" or fields.get(b"KM") not in (b"7.5", b"7.50")
            or not all(RANK.fullmatch(fields.get(k, b"")) for k in (b"BR", b"WR"))
            or not RESULT.fullmatch(fields.get(b"RE", b""))):
        return None
    body = b";" + body
    if not MOVES.fullmatch(body):
        return None
    moves = []
    for i, (color, xy) in enumerate(re.findall(rb";([BW])\[([^\]]*)\]", body)):
        if color != (b"W" if i % 2 else b"B"):
            return None
        moves.append("pass" if xy in (b"", b"tt") else chr(xy[0]) + str(19 - (xy[1] - ord("a"))))
    # The publisher synthesized some final passes. Never teach them as expert choices.
    while moves and moves[-1] == "pass":
        moves.pop()
    if not 80 <= len(moves) <= 500:
        return None
    result = fields[b"RE"].decode()
    return dict(variant="go", rules=RULES["go"], start="startpos", komi=7.5, moves=moves,
                black_rank=fields[b"BR"].decode(), white_rank=fields[b"WR"].decode(),
                result="1-0" if result.startswith("B") else "0-1", sgf_result=result)


def fingerprint(moves):
    # Same 80-ply opening under a board symmetry also covers truncated duplicates.
    order = {}
    for move in moves[:80]:
        if move == "pass" or move in order:
            continue
        x, y = ord(move[0])-97, int(move[1:])-1
        order[move] = tuple(19*a+b for u, v in ((x, y), (y, x))
                            for a in (u, 18-u) for b in (v, 18-v))
    order["pass"] = (361,) * 8
    canonical = min(zip(*(order[m] for m in moves[:80])))
    return hashlib.sha256(data.encode(canonical)).hexdigest()


def replay(item):
    name, raw = item
    record = parse(raw)
    if record is None:
        return None
    try:
        StoneGame("go", moves=record["moves"])
    except ValueError:
        return False
    record.update(source=name, split=SPLITS[name.split("/")[2]])
    return fingerprint(record["moves"]), record


def candidates(path, counts):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".sgf"):
                continue
            if not re.fullmatch(r"jgdb/sgf/(train|val|test)/\d+/\d+\.sgf", member.name) or member.size > 65536:
                raise ValueError("unexpected JGDB member")
            raw = archive.extractfile(member).read()
            counts["archive_games"] += 1
            if b"KM[7.5" in raw:
                counts["km75_candidates"] += 1
                yield member.name, raw
            if len(archive.members) > 4096:
                archive.members.clear()


def prepare(path, home, workers=4):
    if registry.digest(path) != SHA256:
        raise ValueError("JGDB archive checksum mismatch")
    dest = home / "datasets" / KEY
    if dest.exists():
        return corpus.verify(dest)
    counts, unique = Counter(), {}
    with Pool(workers) as pool:
        for item in pool.imap(replay, candidates(path, counts), chunksize=16):
            if item is None:
                counts["filtered"] += 1
            elif item is False:
                counts["illegal"] += 1
            else:
                gid, game = item
                if gid in unique:
                    counts["duplicates"] += 1
                    # Preserve held-out examples over training games.
                    if ("train", "valid", "test").index(unique[gid]["split"]) >= (
                            "train", "valid", "test").index(game["split"]):
                        continue
                unique[gid] = game
    if {g["split"] for g in unique.values()} != set(SPLITS.values()):
        raise ValueError("missing split")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        entries, rows = [], 0
        splits = {s: Counter() for s in SPLITS.values()}
        with (folder/"games.jsonl").open("wb") as out:
            for gid, game in unique.items():
                n, raw = len(game["moves"]), data.encode(game)
                split = game["split"]
                splits[split].update(games=1, rows=n)
                splits[split][game["result"]] += 1
                entries.append(dict(id=gid, index=len(entries), rows=n, result=game["result"], split=split,
                                    offset=out.tell(), bytes=len(raw), crc=zlib.crc32(raw)))
                out.write(raw+b"\n")
                rows += n
        meta = dict(schema=1, variant="go", rules=RULES["go"], source="jgdb-pro-v1",
                    archive_url=URL, archive_sha256=SHA256, run=KEY, games=len(entries))
        registry.write(folder/"manifest.json", dict(complete=True, meta=meta, rows=rows, games=entries))
        summary = dict(variant="go", id=KEY, name="JGDB · 双方职业段位 · 19 路 · 贴 7.5 目",
                       created=time.time(), games=len(entries), rows=rows, known=rows,
                       invalid=counts["illegal"], errors=[], duplicates=counts["duplicates"],
                       total=counts["archive_games"], endings=0, limit=0, splits=splits, filters=counts,
                       sha256={n: registry.digest(folder/n) for n in ("games.jsonl", "manifest.json")})
        registry.write(folder/"summary.json", summary)
        folder.rename(dest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/league"))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    print(prepare(args.archive, args.root/"go", args.workers))
