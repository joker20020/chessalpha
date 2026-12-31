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
    "trajectory": "单轨迹成对策略改进",
    "import": "导入棋谱",
    "nnue_play": "NNUE 自博弈",
    "label": "生成教师评分",
}


def labels(home):
    return read(home / "library.json", {})


ROUTE_NAMES = {"puct": "PUCT", "gumbel": "Gumbel", "athenan": "Athénan", "athenan_plus": "Athénan+", "rcas": "RCAS"}


def network_title(kind, shape):
    if kind == "nnue":
        title = "Pikafish" if shape.get("nnue_pikafish") else "NNUE"
        widths = [shape.get(key) for key in ("nnue_width", "nnue_hidden", "nnue_hidden2")]
        if widths[0] and widths[1]:
            title += " " + "→".join(str(w) for w in widths if w)
        if shape.get("nnue_heads", 1) > 1:
            title += f" · {shape['nnue_heads']}头"
        return title
    if not shape.get("model_channels") or "model_blocks" not in shape:
        return ""
    block = "SE" if shape.get("se_ratio") else "ResNet"
    if not shape["model_blocks"]:
        return f"{shape['model_channels']}通道 · 无残差块"
    return f"{block} {shape['model_channels']}×{shape['model_blocks']}"


def model_catalog(home, meta, *, include_trash=False):
    """Decorate fresh catalog rows only. Never persist a generated name as a user rename."""
    catalog = registry.catalog(home)
    versions = catalog["versions"]
    uids = {v["key"].partition("-")[0] for v in versions}
    width = 8
    while width < 32 and len({uid[:width] for uid in uids}) < len(uids):
        width += 2
    configs = {}
    for m in versions:
        key = m["key"]
        tag = meta.get("model." + key, {})
        if tag.get("trash") and not include_trash:
            continue
        uid, _, number = key.partition("-")
        short = "#" + uid[:width]
        alias = tag.get("name") or m.get("name")
        shape = network_title(m["kind"], m.get("architecture") or {})
        if m.get("imported"):
            group = "外部导入"
            parts = [alias or m["id"], short, shape]
        else:
            # Old self-play manifests predate the algorithm field. Only infer PUCT
            # when the original job confirms this was a self-play run.
            if m["kind"] == "policy" and not m.get("algorithm") and re.fullmatch("[0-9a-f]{32}", uid):
                if uid not in configs:
                    try:
                        configs[uid] = read(league.job_dir(home, uid) / "config.json", {})
                    except (OSError, ValueError):
                        configs[uid] = {}
                cfg = configs[uid]
                if isinstance(cfg, dict) and cfg.get("kind") == "rounds":
                    m["algorithm"] = cfg.get("algorithm", "puct")
            route = ROUTE_NAMES.get(m.get("algorithm"))
            if m.get("training_method") == "rgsc":
                route = "Gumbel + RGSC"
            if m.get("training_method") == "trajectory":
                route = "单轨迹成对策略改进"
            if m.get("training_method") == "supervised" and home.name == "go":
                route = "棋谱预训练"
            task = meta.get("job." + uid, {}).get("name")
            family = "NNUE" if m["kind"] == "nnue" else route or "策略与价值"
            group = " · ".join(filter(None, (task, family, short)))
            stage = f"第{number}轮" if route or number != "1" else ""
            parts = [alias, stage, route, shape or ("" if route else family), short]
        m.update(display=" · ".join(filter(None, parts)), group=group,
                 selected=key in catalog["selected"].values())
    return catalog


def visible(home, meta):
    catalog = model_catalog(home, meta)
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
    catalog = model_catalog(home, meta, include_trash=True)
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
            algorithm=status.get("algorithm"),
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
            id=v["id"],
            alias=meta.get("model." + key, {}).get("name", ""),
            display=v["display"],
            group=v["group"],
            outputs=v.get("outputs") or v.get("validation", {}).get("outputs"),
            imported=bool(v.get("imported")),
            architecture=v.get("architecture"),
            algorithm=v.get("algorithm"),
            can_export_moves=bool(v.get("architecture", {}).get("moves_left") and
                                  "moves_left" not in v.get("validation", {}).get("outputs", [])),
            loss=v["metrics"].get("loss"),
            selected=v["selected"],
        )
    return sorted(result, key=lambda r: r["created"], reverse=True)


ROUNDS_PER_PAGE = 20


def round_page(folder, page=1, through=None):
    # Pin the newest round while paging so a live job cannot shift older rows.
    if type(page) is not int or page < 1:
        raise ValueError("无效轮次页码")
    if through is not None and (type(through) is not int or through < 1):
        raise ValueError("无效轮次范围")
    paths = sorted(
        (p for p in folder.iterdir() if p.name.isdecimal() and not p.is_symlink()
         and p.is_dir() and (through is None or int(p.name) <= through)),
        key=lambda p: int(p.name), reverse=True,
    )
    pages = max(1, (len(paths) + ROUNDS_PER_PAGE - 1) // ROUNDS_PER_PAGE)
    if page > pages:
        raise ValueError("轮次页码超出范围，请重新打开记录")
    start = (page - 1) * ROUNDS_PER_PAGE
    rounds = []
    for path in paths[start:start + ROUNDS_PER_PAGE]:
        summary = read(path / "result.json", {})
        rounds.append({
            **summary,
            "round": int(path.name),
            "replay": (path / "replay/manifest.json").is_file() and bool(summary.get("games")),
            "checkpoints": len(list(path.glob("train.pt*"))),
        })
    return {
        "rounds": rounds, "round_count": len(paths), "round_page": page,
        "round_pages": pages, "through": int(paths[0].name) if paths else None,
    }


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
    controls = (*settings.FIELDS, "device", "starts", "candidate", "dataset", "replay", "teacher_key", "selfplay_eval")
    if config["kind"] == "trajectory":
        controls = (*settings.TRAJECTORY_FIELDS, "device", "candidate")
    options = {k: config[k] for k in controls if k in config}
    data.pop("error", None)
    return {
        "bytes": total,
        "data": data,
        "options": options,
        **round_page(folder),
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


def batch(home, params, directory):
    """Validate the entire request first. Each distinct target can independently fail."""
    op, items = params.get("op"), params.get("items")
    if op not in ("trash", "restore", "purge", "note", "export"):
        raise ValueError("未知批量操作")
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise ValueError("每次请求需要 1–100 条记录")
    if op in ("trash", "purge") and params.get("confirm") is not True:
        raise ValueError("请先确认批量删除")
    note = params.get("note")
    if op == "note" and (not isinstance(note, str) or not 1 <= len(note.strip()) <= 500):
        raise ValueError("请填写 1–500 字的备注")
    targets = {}
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("无效的批量记录")
        category, key = row.get("category"), row.get("key")
        if not isinstance(category, str) or category not in KINDS or not isinstance(key, str):
            raise ValueError("无效的记录类型或编号")
        if op == "export" and category != "model":
            raise ValueError("只能批量导出模型")
        if category == "model":
            registry.version_dir(home, key)
        elif not re.fullmatch("[a-f0-9]{32}", key):
            raise ValueError("无效的记录编号")
        token = category + "." + key
        if token in targets:
            raise ValueError("批量操作中有重复记录")
        targets[token] = (category, key)

    failures = []
    with registry.exclusive(home):
        meta = labels(home)
        for token, (category, key) in targets.items():
            try:
                tag = meta.get(token, {})
                if bool(tag.get("trash")) != (op in ("restore", "purge")):
                    raise ValueError("记录的回收站状态已变化，请刷新")
                if op == "export":
                    registry.export_model(home, key, directory)
                elif op == "note":
                    locate(home, category, key)
                    combined = "\n".join(filter(None, (tag.get("note"), note.strip())))
                    if len(combined) > 500:
                        raise ValueError("追加后备注超过 500 字")
                    meta[token] = {**tag, "note": combined}
                else:
                    # Batch deletion never opts into releasing active models.
                    change(home, category, key, op, {"confirm": True}, locked=True)
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                failures.append({"category": category, "key": key, "error": str(exc)})
        if op == "note" and len(failures) < len(targets):
            write(home / "library.json", meta)
    result = {"succeeded": len(targets) - len(failures), "failures": failures}
    if op == "export" and result["succeeded"]:
        result["directory"] = str(directory)
    return result


def change(home, category, key, op, params, *, locked=False):
    folder = locate(home, category, key)
    with nullcontext() if locked else registry.exclusive(home):
        meta = labels(home)
        token = category + "." + key
        tag = meta.setdefault(token, {})
        if op == "edit":
            name = params.get("name")
            note = params.get("note", "")
            if (
                not isinstance(name, str)
                or len(name.strip()) > 100
                or (category != "model" and not name.strip())
                or not isinstance(note, str)
                or len(note) > 500
            ):
                raise ValueError("名称最多 100 字，仅模型名称可留空，备注最多 500 字")
            if name.strip():
                tag["name"] = name.strip()
            else:
                tag.pop("name", None)
            tag["note"] = note.strip()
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
