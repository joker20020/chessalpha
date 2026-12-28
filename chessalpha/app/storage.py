"""Preview and reclaim only explicitly recognised artifacts in one training namespace."""

import hashlib
import os
import re
import stat
from collections import defaultdict
from contextlib import ExitStack

from ..training import registry, retention
from . import library

GROUPS = ("temporary", "snapshots", "checkpoints", "models", "labels", "replays", "trash")
UID = re.compile(r"[a-f0-9]{32}")
REPLAY = re.compile(r"game-\d+\.capv|manifest\.json|generation\.json|\.writer")


def linked(info):
    # A Windows directory junction can be a reparse point without being a symlink.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def fingerprint(info):
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def check_root(home):
    for path in (home.parent, home, home / ".lock"):
        if os.path.lexists(path) and linked(path.lstat()):
            raise ValueError("不能清理链接目录")


def files(folder, unsafe):
    """Never descend through links. Exclude their parents from recursive purges."""
    with os.scandir(folder) as entries:
        for entry in entries:
            path = folder / entry.name
            try:
                info = entry.stat(follow_symlinks=False)
                if linked(info):
                    unsafe.update(path.parents)
                elif stat.S_ISDIR(info.st_mode):
                    yield from files(path, unsafe)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    yield path, fingerprint(info)
                else:
                    unsafe.update(path.parents)
            except FileNotFoundError:
                continue  # A running worker may atomically replace a status file.


class Plan:
    def __init__(self, home):
        self.groups = {key: {} for key in GROUPS}
        self.models = {}
        self.trash = {}
        self.trash_bytes = defaultdict(int)
        self.total = 0
        self.protected = 0
        check_root(home)
        if not home.exists():
            return
        unsafe = set()
        entries = dict(files(home, unsafe))
        self.total = sum(s[-1] for s in entries.values())
        for name in ("library.json", "current.json", "latest-replay.json", ".lock"):
            path = home / name
            if path.exists() and path not in entries:
                raise ValueError("存储管理文件异常，无法安全清理")
        meta = library.labels(home)
        latest = registry.read(home / "latest-replay.json")
        selected = registry.current(home)["selected"].values()
        blocked_labels = set()
        blocked_replays = {latest}
        completed = {}
        for path in entries:
            folder = path.parent
            if path.name != "status.json" or folder.parent != home / "jobs" or not UID.fullmatch(folder.name):
                continue
            config = folder / "config.json"
            if config not in entries:
                raise ValueError("任务缺少配置，无法确认存储依赖")
            state, cfg = registry.read(path), registry.read(config)
            if state.get("state") != "done":
                self.protected += 1
                blocked_labels.add(cfg.get("dataset") or folder.name)
                blocked_replays.add(cfg.get("replay"))
            elif folder not in unsafe:
                completed[folder] = cfg["kind"]

        trashed = set()
        for token, tag in meta.items():
            if not tag.get("trash"):
                continue
            category, _, key = token.partition(".")
            if category not in library.KINDS:
                continue
            parent, marker = library.KINDS[category]
            folder = home / parent / key
            if folder / marker not in entries or folder in unsafe:
                continue
            trashed.add(folder)
            if category == "job" and (folder not in completed or any(
                r and r.startswith(key + "-") for r in blocked_replays
            )):
                continue
            if category == "model" and key in selected:
                continue
            if library.job_dependency(home, category, key):
                continue
            library.managed_folder(home, category, key, library.locate(home, category, key))
            self.trash[folder] = (category, key)

        results = defaultdict(dict)
        replays = defaultdict(dict)
        for path, signature in entries.items():
            parts = path.relative_to(home).parts
            if len(parts) < 2:
                continue
            folder = home / parts[0] / parts[1]
            name = path.name
            if folder in self.trash:
                self.groups["trash"][path] = signature
                self.trash_bytes[folder] += signature[-1]
            elif parts[0] == "labels" and len(parts) == 2:
                if (UID.fullmatch(path.stem) and path.suffix == ".sqlite3"
                        and path.stem not in blocked_labels
                        and not any(path.with_name(name + s).exists() for s in ("-journal", "-wal", "-shm"))):
                    self.groups["labels"][path] = signature
            elif folder in completed and folder not in trashed:
                kind = completed[folder]
                if len(parts) == 3:
                    if name == "worker.log" or (
                        kind == "nnue_play" and name == "games.jsonl"
                        and home / "datasets" / folder.name / "samples.cashard" in entries
                        and home / "datasets" / folder.name / "summary.json" in entries
                    ):
                        self.groups["temporary"][path] = signature
                elif re.fullmatch("[1-9][0-9]{0,3}", parts[2]):
                    if len(parts) == 4:
                        if name == "result.json" and kind == "rounds":
                            result = registry.read(path, {})
                            key = f"{folder.name}-{parts[2]}"
                            if result.get("candidate") == key and home / "versions" / key not in trashed:
                                results[folder][int(parts[2])] = result
                        elif name == "train.pt":
                            self.groups["checkpoints"][path] = signature
                        elif re.fullmatch(r"train\.pt\.step-\d{12}", name):
                            self.groups["snapshots"][path] = signature
                        elif kind == "nnue" and name == "samples.bin":
                            self.groups["temporary"][path] = signature
                    elif (len(parts) == 5 and parts[3] == "replay" and kind in ("rounds", "generate")
                          and f"{folder.name}-{parts[2]}" not in blocked_replays):
                        replays[path.parent][path] = signature

        for batch in replays.values():
            if all(REPLAY.fullmatch(p.name) for p in batch):
                self.groups["replays"].update(batch)

        if results:
            protected = retention.protected_keys(home)
            for job, rows in results.items():
                cfg = registry.read(job / "config.json")
                for number, result in rows.items():
                    if not retention.is_pruned(home, job, number, result):
                        continue
                    # A file lock can interrupt deletion after the version was unpublished.
                    pending = job / str(number) / retention.RETIRED
                    if pending not in unsafe and pending.is_dir():
                        leftovers = list(pending.iterdir())
                        if all(p.name in retention.FILES and p in entries for p in leftovers):
                            self.groups["temporary"].update((p, entries[p]) for p in leftovers)
                candidates = retention.expired(home, job, cfg, rows, protected)
                for number, result in candidates.items():
                    folder = registry.version_dir(home, result["candidate"])
                    paths = [folder / name for name in retention.FILES]
                    if folder not in unsafe and all(path in entries for path in paths):
                        self.models[folder] = (job, number, result)
                        self.groups["models"].update((path, entries[path]) for path in paths)

    def preview(self):
        result = {"total": self.total, "protected": self.protected, "tokens": {}, "groups": {}}
        counts = {"trash": len(self.trash), "models": len(self.models)}
        for key, items in self.groups.items():
            digest = hashlib.sha256()
            for path, signature in sorted(items.items()):
                digest.update(repr((str(path), signature)).encode())
            result["tokens"][key] = digest.hexdigest()
            result["groups"][key] = {
                "bytes": sum(s[-1] for s in items.values()),
                "count": counts.get(key, len(items)),
            }
        return result


def cleanup(home, params):
    keys = params.get("groups")
    tokens = params.get("tokens")
    if (params.get("confirm") is not True or not isinstance(tokens, dict)
            or not isinstance(keys, list) or not keys or any(k not in GROUPS for k in keys)
            or len(keys) != len(set(keys))):
        raise ValueError("请勾选有效的清理项目并确认")
    check_root(home)
    with registry.exclusive(home):
        plan = Plan(home)
        view = plan.preview()
        if any(not plan.groups[k] or tokens.get(k) != view["tokens"][k] for k in keys):
            raise ValueError("存储内容已变化，请刷新后重新确认")
        removed = failed = 0
        jobs = defaultdict(list)
        for key in keys:
            if key in ("trash", "models"):
                continue
            for path, signature in plan.groups[key].items():
                job = None if key == "labels" else home / "jobs" / path.relative_to(home).parts[1]
                jobs[job].append((path, signature))
        for job, batch in jobs.items():
            with ExitStack() as stack:
                if job:
                    try:
                        stack.enter_context(registry.exclusive(job))
                        if registry.read(job / "status.json", {}).get("state") != "done":
                            failed += len(batch)
                            continue
                    except (OSError, RuntimeError):
                        failed += len(batch)
                        continue
                # Invalidate the replay entry before removing any of its game files.
                blocked = set()
                for path, signature in sorted(batch, key=lambda pair: pair[0].name != "manifest.json"):
                    try:
                        info = path.lstat()
                        if (path.parent in blocked or path.resolve() != path.absolute() or linked(info)
                                or info.st_nlink != 1 or fingerprint(info) != signature):
                            raise OSError("文件状态已变化")
                        path.unlink()
                        removed += signature[-1]
                    except OSError:
                        failed += 1
                        if path.name == "manifest.json":
                            blocked.add(path.parent)
        if "models" in keys:
            for folder, (job, number, result) in plan.models.items():
                try:
                    with registry.exclusive(job):
                        if registry.read(job / "status.json", {}).get("state") != "done":
                            raise ValueError("任务状态已变化")
                        paths = [folder / name for name in retention.FILES]
                        if any(fingerprint(p.lstat()) != plan.groups["models"][p] for p in paths):
                            raise ValueError("模型已变化")
                        retention.purge(home, job, number, result)
                        removed += sum(plan.groups["models"][p][-1] for p in paths)
                except (OSError, ValueError, RuntimeError):
                    failed += 1
        if "trash" in keys:
            for folder, (category, key) in plan.trash.items():
                try:
                    library.change(home, category, key, "purge", {"confirm": True}, locked=True)
                    removed += plan.trash_bytes[folder]
                except (OSError, ValueError, RuntimeError):
                    failed += 1
        return {"removed": removed, "failed": failed}
