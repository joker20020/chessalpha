"""Per-job policy retention. Only published models with a matching round can expire."""

import math
import os
import stat

from . import registry, settings

FILES = (*registry.FILES["policy"], "version.json")
RETIRED = ".retired-policy"


def is_pruned(home, job, number, result):
    key = f"{job.name}-{number}"
    return (result.get("model_pruned") is True and result.get("candidate") == key
            and result.get("round") == number and result.get("candidate_id") is not None
            and not os.path.lexists(registry.version_dir(home, key)))


def protected_keys(home):
    """Read live references while holding the registry lock at deletion time."""
    keep = set(registry.current(home)["selected"].values())
    for token, tag in registry.read(home / "library.json", {}).items():
        if token.startswith("model.") and (tag.get("name") or tag.get("note") or tag.get("trash")):
            keep.add(token[6:])
    for path in (home / "jobs").glob("*/config.json"):
        if registry.read(path.parent / "status.json", {}).get("state") != "done":
            config = registry.read(path)
            keep.add(config.get("candidate"))
            keep.add(config.get("baseline", {}).get("policy"))
    for path in (home / "presets").glob("*.json"):
        for preset in registry.read(path)["items"]:
            keep.add(preset.get("candidate"))
    return keep


def plain(path, *, directory=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    return kind and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def owned(home, job, number, result):
    """Reject foreign artifacts, linked paths, partial exports and unknown files."""
    key = f"{job.name}-{number}"
    folder = registry.version_dir(home, key)
    record = job / str(number) / "result.json"
    if (result.get("candidate") != key or result.get("round") != number
            or not result.get("candidate_id") or job != home / "jobs" / job.name):
        return False
    if any(not plain(p, directory=True) for p in (
        home.parent, home, job.parent, job, record.parent, folder.parent, folder
    )):
        return False
    if (not plain(record) or {p.name for p in folder.iterdir()} != set(FILES)
            or not all(plain(folder / name) for name in FILES)):
        return False
    info = registry.read(folder / "version.json", {})
    return (info.get("variant") == home.name and info.get("key") == key
            and info.get("kind") == "policy" and info.get("id") == result["candidate_id"]
            and not info.get("imported") and not info.get("name"))


def expired(home, job, cfg, results, protected):
    """Results are ordered by round, excluding warmup and already retired versions."""
    if cfg.get("kind") != "rounds" or cfg.get("uid") != job.name or cfg.get("variant") != home.name:
        return {}
    controls = {k: cfg[k] for k in ("keep_models", "keep_model_every", "keep_best_model") if k in cfg}
    policy = settings.normalize("rounds", controls)
    interval = policy["keep_model_every"]
    recent = policy["keep_models"]
    live = [n for n in sorted(results) if owned(home, job, n, results[n])]
    keep = set(live[-recent:])
    if interval:
        keep.update(n for n in live if n % interval == 0)
    # A promoted baseline can be needed again even after a manual change of selection.
    promoted = [n for n in live if results[n].get("promoted")]
    if promoted:
        keep.add(promoted[-1])
    if policy["keep_best_model"]:
        scored = []
        for n in live:
            arena = results[n].get("arena") or {}
            score = arena.get("score")
            if not arena.get("truncated") and isinstance(score, (int, float)) and math.isfinite(score):
                scored.append((score, n))
        if scored:
            keep.add(max(scored)[1])
    return {n: results[n] for n in live if n not in keep and f"{job.name}-{n}" not in protected}


def purge(home, job, number, result):
    """Caller owns both locks. Journal before atomically unpublishing the directory."""
    record = job / str(number) / "result.json"
    if not owned(home, job, number, result) or registry.read(record) != result:
        raise ValueError("候选模型或训练记录已变化")
    folder = registry.version_dir(home, result["candidate"])
    registry.verify(home, folder.name, "policy")
    retired = record.parent / RETIRED
    if os.path.lexists(retired):
        raise ValueError("存在未完成的清理")
    registry.write(record, {**result, "model_pruned": True})
    try:
        folder.rename(retired)
    except OSError:
        registry.write(record, result)
        raise
    for name in FILES:
        (retired / name).unlink()
    retired.rmdir()


class History:
    def __init__(self, home, job, config):
        self.home, self.job, self.cfg = home, job, config
        self.results = {}
        self.pruned = 0
        self.warning = None

    def remember(self, number, result, retired):
        if retired:
            self.pruned += 1
        elif self.cfg["auto_prune_models"]:
            self.results[number] = result

    def trim(self):
        if not self.cfg["auto_prune_models"] or len(self.results) <= self.cfg["keep_models"]:
            return
        self.warning = None
        try:
            with registry.exclusive(self.home):
                protected = protected_keys(self.home)
                candidates = expired(self.home, self.job, self.cfg, self.results, protected)
                for number, result in candidates.items():
                    try:
                        purge(self.home, self.job, number, result)
                    except (OSError, ValueError):
                        self.warning = "部分旧模型暂未清理，请在任务完成后重新扫描存储。"
                        if not is_pruned(self.home, self.job, number,
                                         registry.read(self.job / str(number) / "result.json", {})):
                            continue
                    del self.results[number]
                    self.pruned += 1
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            self.warning = "暂时无法核对模型依赖，已跳过本轮清理。"
