"""Paired, seeded evaluation on existing replayable datasets. No optimizer or promotion."""

import hashlib
import json
import math
import random
import time
import zlib
from dataclasses import dataclass

from . import arena, corpus, data, registry, settings


@dataclass
class Position:
    record: dict
    ply: int
    game_id: str

    @property
    def move(self):
        moves = self.record["moves"]
        return moves[self.ply] if self.ply < len(moves) else None


def sample(folder, variant, scope, limit, seed, stop):
    """Sample kept rows, then seek only selected games. Retain the full history for search."""
    info = corpus.verify(folder)
    shard = info.get("shard", False)
    if scope == "valid" and not shard:
        raise ValueError("普通棋谱没有预留验证集，请选择棋谱抽样")
    if shard:
        file = folder / "samples.cashard"
        header = data.shard_header(file)
        entries = [g for g in header["games"] if scope == "sample" or g["split"] == "valid"]
    else:
        file = folder / "games.jsonl"
        header = registry.read(folder / "manifest.json")
        entries = header["games"]
    if (header if shard else header["meta"])["variant"] != variant:
        raise ValueError("验证集棋种不匹配")
    available = sum(e["rows"] for e in entries)
    if not available:
        raise ValueError("没有可用的验证局面。请使用有验证划分的数据集，或明确选择全库抽样。")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(available), min(limit, available)), reverse=True)
    positions = []
    offset = 0
    with file.open("rb") as stream:
        base = stream.seek(0, 2) - header["body_size"] if shard else 0
        for entry in entries:
            if stop():
                raise InterruptedError
            end = offset + entry["rows"]
            if indices[-1] < end:
                if shard:
                    record = data.shard_entry(stream, base, entry, header)
                    kept = [i for i, keep in enumerate(record["keep"]) if keep]
                else:
                    stream.seek(entry["offset"])
                    raw = stream.read(entry["bytes"])
                    if zlib.crc32(raw) != entry["crc"]:
                        raise ValueError("验证棋谱校验失败")
                    record = json.loads(raw)
                    kept = range(len(record["moves"]))
                if len(kept) != entry["rows"]:
                    raise ValueError("验证集索引与棋谱不一致")
                while indices and indices[-1] < end:
                    positions.append(Position(record, kept[indices.pop() - offset], entry["id"]))
                if not indices:
                    break
            offset = end
    rng.shuffle(positions)
    signature = hashlib.sha256(data.encode([(p.game_id, p.ply) for p in positions])).hexdigest()
    meta = dict(sample_id=signature, available=available, target=len(positions),
                games=len({p.game_id for p in positions}), teacher_depth=header.get("depth", 0),
                teacher=header.get("teacher"), dataset_hash=info["sha256"])
    return positions, meta


def search(game, player, config, stop):
    route = player["algorithm"]
    if route == "direct":
        report = arena.direct_policy(game)
        if stop():
            raise InterruptedError
        return dict(report, wall_ms=report["elapsed_ms"])
    args = dict(threads=config["threads"], time_ms=config["time_ms"])
    if route == "ab":
        args.update(mode="ab", depth=player["budget"], nnue_int8=False)
    else:
        args.update(mode="puct", profile="eval", bootstrap=not player["model"],
                    simulations=player["budget"], seed=config["seed"],
                    fusion={"tree": settings.tree_options(player)})
        if route == "puct" and player["model"]:
            args["ab_nodes"] = 0
    start = time.perf_counter()
    with game.search(**args) as job:
        while not job.wait(50):
            if stop():
                job.cancel()
                raise InterruptedError
        report = job.poll()
    if stop():
        raise InterruptedError
    if report["state"] != "done":
        raise RuntimeError("验证搜索失败，" + report["stop_reason"])
    # Native search can return a legal fallback move before finishing even
    # one root expansion. Do not award this move any credit.
    if not report.get("simulations", report["depth"]) or not report["bestmove"]:
        return None
    report["wall_ms"] = (time.perf_counter() - start) * 1000
    return report


class Metrics:
    def __init__(self, player, variant):
        self.player = player
        self.scale = 600 if variant == "xiangqi" else 400
        self.positions = self.moves = self.hits = self.known = self.labeled = 0
        self.ms = self.errors = self.teacher_errors = self.requests = 0
        self.model_id = None
        self.incomplete = 0
        self.rcas = dict(deep=0, changed=0, incomplete=0) if player["algorithm"] == "rcas" else None

    def add(self, position, report, black):
        self.positions += 1
        if self.rcas is not None:
            detail = report["rcas"]
            self.rcas["deep"] += detail["deep"]
            self.rcas["changed"] += detail.get("changed", False)
            self.rcas["incomplete"] += not detail["complete"]
        self.model_id = report.get("policy_id", report["model_id"])
        self.ms += report["wall_ms"]
        self.requests += report.get("requests", 0)
        if position.move:
            self.moves += 1
            self.hits += report["bestmove"] == position.move
        q = report.get("root_q")
        if q is None:
            q = math.tanh(report["score"] / self.scale)
        result = position.record["result"]
        if result != "*":
            z = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}[result]
            self.known += 1
            self.errors += (q - (-z if black else z)) ** 2
        if scores := position.record.get("scores"):
            self.labeled += 1
            self.teacher_errors += abs(q - math.tanh(scores[position.ply] / self.scale))

    def summary(self):
        n = self.positions
        return dict(**self.player, **({"rcas": self.rcas} if self.rcas else {}), positions=n, model_id=self.model_id, incomplete=self.incomplete,
                    moves=self.moves, hits=self.hits, known=self.known, labeled=self.labeled,
                    agreement=self.hits / self.moves if self.moves else None,
                    result_rmse=math.sqrt(self.errors / self.known) if self.known else None,
                    teacher_mae=self.teacher_errors / self.labeled if self.labeled else None,
                    mean_ms=self.ms / n if n else None, mean_requests=self.requests / n if n else None)


def evaluate(positions, engines, config, stop, progress):
    variant = config["variant"]
    metrics = [Metrics(player, variant) for player in config["players"]]
    missed = 0
    for index, position in enumerate(positions):
        reports = {}
        # Rotate the starting route to spread cold starts and scheduling effects.
        for i in range(len(metrics)):
            if stop():
                raise InterruptedError
            k = (index + i) % len(metrics)
            metric = metrics[k]
            engine = engines[metric.player["model"]]
            record = position.record
            with engine.game(variant, start=record["start"], moves=record["moves"][:position.ply],
                             rules=record.get("rules")) as game:
                if i == 0:
                    snap = game.snapshot()
                    if snap["result"] != "*" or (position.move and position.move not in snap["legal_moves"]):
                        raise ValueError("棋谱局面或参考着法无效")
                reports[k] = search(game, metric.player, config, stop)
                if reports[k] is None:
                    metric.incomplete += 1
        if None in reports.values():
            missed += 1
        else:
            for k, metric in enumerate(metrics):
                metric.add(position, reports[k], snap["turn"] == "b")
        progress(completed=index + 1, excluded=missed, results=[m.summary() for m in metrics])
    if missed == len(positions):
        raise ValueError("没有全部路线都完成搜索的局面。请提高限时，或设为 0 仅按搜索预算验证。")
