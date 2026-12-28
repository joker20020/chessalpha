"""Desktop inventory. Keep display labels separate from immutable artifacts."""

import json
import re
import shutil
from contextlib import nullcontext
from itertools import islice

from ..training import corpus, data as training_data, league, registry, settings
from ..training.registry import read, write

KINDS = {
    "job": ("jobs", "status.json"),
    "dataset": ("datasets", "summary.json"),
    "model": ("versions", "version.json"),
}
TITLES = {
    "nnue": "局面评估",
    "policy": "策略与价值",
    "generate": "生成棋谱",
    "rounds": "自博弈训练",
    "import": "导入棋谱",
    "nnue_play": "NNUE 自博弈",
    "label": "生成教师评分",
}


def labels(home):
    return read(home / "library.json", {})


def visible(home, meta):
    catalog = registry.catalog(home)
    for category, rows, key in (
        ("model", catalog["versions"], "key"),
        ("dataset", corpus.datasets(home), "id"),
    ):
        items = []
        for row in rows:
            tag = meta.get(category + "." + row[key], {})
            if not tag.get("trash"):
                items.append({**row, **tag})
        catalog["datasets" if category == "dataset" else "versions"] = items
    return catalog


def locate(home, category, key):
    if category == "model":
        folder = registry.version_dir(home, key)
    elif category == "job":
        folder = league.job_dir(home, key)
    elif category == "dataset":
        folder = corpus.locate(home, key)
    else:
        raise ValueError("未知数据类型")
    if not (folder / KINDS[category][1]).is_file():
        raise ValueError("该记录不存在")
    return folder


def jobs(home):
    for file in (home / "jobs").glob("*/status.json"):
        if re.fullmatch("[a-f0-9]{32}", file.parent.name):
            yield file, read(file)


def inventory(home, active):
    meta = labels(home)
    catalog = registry.catalog(home)
    result = []

    def add(category, key, title, created, **data):
        tag = meta.get(category + "." + key, {})
        result.append(
            dict(
                category=category,
                key=key,
                name=tag.get("name") or title,
                note=tag.get("note", ""),
                trash=tag.get("trash", False),
                created=created,
                **data,
            )
        )

    for file, status in jobs(home):
        uid = file.parent.name
        kind = status["kind"]
        state = status["state"]
        if state in ("running", "queued") and file.parent != active:
            try:
                with registry.exclusive(file.parent):
                    state = "failed"
            except RuntimeError:
                state = "running"
        add(
            "job",
            uid,
            TITLES[kind] + " · " + uid[:8],
            file.stat().st_mtime,
            kind=kind,
            state=state,
            rows=status.get("rows", status.get("train_rows")),
            loss=status.get("loss"),
            round=status.get("round"),
            rounds=status.get("rounds"),
        )
    for d in corpus.datasets(home):
        add(
            "dataset",
            d["id"],
            d["name"],
            d["created"],
            games=d["games"],
            rows=d["rows"],
            shared=not (home / "datasets" / d["id"] / "summary.json").is_file(),
            shard=d.get("shard", False),
            teacher_depth=d.get("teacher_depth"),
            teacher=d.get("teacher"),
        )
    for v in catalog["versions"]:
        key = v["key"]
        add(
            "model",
            key,
            v.get("name") or v["id"],
            v["created"],
            kind=v["kind"],
            architecture=v.get("architecture"),
            can_export_moves=bool(v.get("architecture", {}).get("moves_left") and
                                  "moves_left" not in v.get("validation", {}).get("outputs", [])),
            loss=v["metrics"].get("loss"),
            selected=key in catalog["selected"].values(),
        )
    return sorted(result, key=lambda r: r["created"], reverse=True)


def detail(home, category, key):
    folder = locate(home, category, key)
    data = read(folder / KINDS[category][1])
    total = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
    if category == "model":
        return {"bytes": total, "data": data, "blocked": job_dependency(home, category, key)}
    if category != "job":
        return {"bytes": total, "data": data}
    config = read(folder / "config.json")
    # Only return public controls, never the source file path or worker environment.
    options = {
        k: config[k]
        for k in (*settings.FIELDS, "device", "starts", "candidate", "dataset", "replay", "teacher_key", "selfplay_eval")
        if k in config
    }
    rounds = []
    for path in sorted(
        (p for p in folder.iterdir() if p.is_dir() and p.name.isdecimal()),
        key=lambda p: int(p.name),
    ):
        summary = read(path / "result.json", {})
        rounds.append(
            {
                **summary,
                "round": int(path.name),
                "replay": (path / "replay/manifest.json").is_file() and bool(summary.get("games")),
                "checkpoints": len(list(path.glob("train.pt*"))),
            }
        )
    data.pop("error", None)
    return {
        "bytes": total,
        "data": data,
        "options": options,
        "rounds": rounds,
        "baseline": config["baseline"],
    }


def preview(home, key, index):
    folder = locate(home, "dataset", key)
    info = read(folder / "summary.json")
    if type(index) is not int or not 1 <= index <= info["games"]:
        raise ValueError("请选择有效的实战棋谱编号")
    if info.get("shard"):
        record = next(training_data.shard_records(
            folder / "samples.cashard", home.name, 0, index=index - 1
        ), None)
    else:
        with (folder / "games.jsonl").open("rb") as f:
            raw = next(islice(f, index - 1, index), None)
        record = json.loads(raw) if raw else None
    if not record:
        raise ValueError("棋谱文件不完整")
    moves = record["moves"]
    return {
        "schema": 1,
        "title": (info["name"][:64] + f" · 第 {index} 局")[:80],
        "variant": home.name,
        "rules": record["rules"],
        "start": record["start"],
        "moves": [[i, m] for i, m in enumerate(moves)],
        "cursor": len(moves),
    }


def job_dependency(home, category, key):
    for path, status in jobs(home):
        if status["state"] == "done":
            continue
        uid = path.parent.name
        cfg = read(path.parent / "config.json")
        if (
            (
                category == "dataset"
                and (key == cfg.get("dataset") or (key == uid and cfg["kind"] in ("import", *settings.DATA_JOBS)))
            )
            or (
                category == "model"
                and (
                    key == cfg.get("candidate")
                    or key == cfg.get("teacher_key")
                    or key == cfg.get("selfplay_eval")
                    or key in cfg["baseline"].values()
                    or key.startswith(uid + "-")
                )
            )
            or (category == "job" and (cfg.get("replay") or "").startswith(key + "-"))
        ):
            return f"未完成任务 {uid[:8]} 仍依赖此项，请先完成或清理该任务"


def managed_folder(home, category, key, folder):
    # Keys have already been validated. Refuse linked roots and shared samples.
    expected = home.resolve() / KINDS[category][0] / key
    if (
        folder.resolve() != expected
        or home.is_symlink()
        or home.resolve() != home.parent.resolve() / home.name
    ):
        raise ValueError("共享示例或链接目录不能删除")
    return expected


def change(home, category, key, op, params, *, locked=False):
    folder = locate(home, category, key)
    with nullcontext() if locked else registry.exclusive(home):
        meta = labels(home)
        token = category + "." + key
        tag = meta.setdefault(token, {})
        if op == "edit":
            name = params.get("name", "")
            note = params.get("note", "")
            if (
                not isinstance(name, str)
                or not 1 <= len(name.strip()) <= 100
                or not isinstance(note, str)
                or len(note) > 500
            ):
                raise ValueError("名称需为 1–100 字，备注最多 500 字")
            tag.update(name=name.strip(), note=note.strip())
        elif op == "restore":
            tag["trash"] = False
        elif op in ("trash", "purge"):
            target = managed_folder(home, category, key, folder)
            if reason := job_dependency(home, category, key):
                raise ValueError(reason)
            if category == "model" and key in registry.current(home)["selected"].values():
                if op != "trash" or params.get("confirm") is not True or params.get("release") is not True:
                    raise ValueError("模型仍被选用，请刷新后确认取消选用")
                registry.unselect_locked(home, key)
            if category == "job":
                with registry.exclusive(target):
                    pass
            if op == "purge":
                if not tag.get("trash") or params.get("confirm") is not True:
                    raise ValueError("请先移入回收站并确认永久删除")
                shutil.rmtree(target)
                del meta[token]
            else:
                tag["trash"] = True
            if category == "job":
                for pointer in ("desktop-job.json", "latest-replay.json"):
                    path = home / pointer
                    if (read(path) or "").split("-")[0] == key:
                        path.unlink(missing_ok=True)
        else:
            raise ValueError("未知管理操作")
        write(home / "library.json", meta)
