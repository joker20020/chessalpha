"""Durable training jobs with optional one-round lookahead. Importable without PyTorch."""

import argparse
import gc
import math
import re
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from . import arena, corpus, retention, settings
from .data import atomic_output, prepare
from .registry import (
    FILES,
    current,
    digest,
    exclusive,
    models,
    namespace,
    read,
    select,
    verify,
    version_dir,
    write,
)

KINDS = ("generate", "policy", "rounds", "trajectory", "nnue", "import", *settings.DATA_JOBS)
ROOT = Path(__file__).resolve().parents[2]


def default_root():
    """Share the project or installation root regardless of the launch directory."""
    return ROOT / "runs" / "league"


def job_dir(home, uid):
    if not re.fullmatch("[0-9a-f]{32}", uid):
        raise ValueError("无效任务 ID")
    return home / "jobs" / uid


def replay_dir(home, key):
    version_dir(home, key)
    uid, num = key.split("-")
    return job_dir(home, uid) / num / "replay"


def create(home, kind, *, source=None, **options):
    # Publish dependencies atomically with respect to selection and model retention.
    with exclusive(home):
        return _create(home, kind, source, options)


def _create(home, kind, source, options):
    stones = home.name in ("go", "gomoku")
    supervised = home.name == "go" and kind == "policy"
    if supervised:
        if not options.get("dataset"):
            raise ValueError("围棋预训练需要选择棋谱数据集")
        options = dict({"epochs": 1, "model_channels": 64, "model_blocks": 4, "batch": 64,
                        "lr": .0005}, **options)
        if options.get("fresh_policy") or not options.get("candidate"):
            options["candidate"] = "scratch"
    elif stones and kind not in ("trajectory", "rounds"):
        raise ValueError("围棋与五子棋支持单轨迹、PUCT 和 Gumbel 自博弈训练")
    if stones and kind == "rounds":
        options = dict({"simulations": 16, "gumbel_candidates": 8, "rounds": 3, "games": 8,
                        "model_channels": 64, "model_blocks": 4, "batch": 64,
                        "plies": 1024 if home.name == "go" else 225, "warmup_samples": 0}, **options)
        if options.get("dataset") or options.get("replay"):
            raise ValueError("落子棋搜索训练仅使用本轮自博弈数据")
        if options.get("algorithm", "puct") not in ("puct", "gumbel"):
            raise ValueError("落子棋搜索训练仅支持 PUCT 和 Gumbel")
        if options.get("rgsc") and options.get("starts", ["startpos"]) != ["startpos"]:
            raise ValueError("落子棋遗憾池重开需要标准起始局面")
    if kind not in KINDS:
        raise ValueError("训练任务类型无效")
    cfg = settings.normalize(kind, options)
    if home.name == "xiangqi" and kind in settings.POLICY and cfg["algorithm"] == "rcas":
        cfg["rcas_heads"] = options.get("rcas_heads", True)
    if cfg["rcas_heads"] and home.name != "xiangqi":
        raise ValueError("当前 RCAS 预测头只支持中国象棋")
    if (kind in settings.PLAY or kind == "nnue_play") and cfg["starts"] != ["startpos"]:
        from ..bindings import Runtime

        with Runtime() as rt:
            for start in cfg["starts"]:
                with rt.game(home.name, start=start) as game:
                    if game.snapshot()["result"] != "*":
                        raise ValueError("自博弈起始局面不能是终局")
    baseline = current(home)["selected"]
    if kind == "trajectory" or stones:
        if source:
            raise ValueError("自博弈训练无需棋谱")
        key = cfg["candidate"] or baseline["policy"] or "scratch"
        cfg["candidate"] = key
        baseline = {"policy": None if key == "scratch" else key, "nnue": None}
        if baseline["policy"]:
            info = verify(home, key, "policy")
            if info.get("imported"):
                raise ValueError("续训需要本地策略权重，外部 ONNX 仅支持推理")
            shape = settings.architecture(info.get("architecture") or {})
            for name in settings.MODEL_KEYS:
                cfg[name] = shape.get(name, settings.FIELDS[name]["default"])
        cfg.update(full_heads=True, wdl=True, moves_left=True, rcas_heads=home.name == "xiangqi")
        if stones:
            # Placement jobs historically publish one final candidate without
            # evaluation. Both the paired test and selection remain opt-in.
            skip = kind == "trajectory" or options.get("skip_eval", True)
            if not skip and cfg["algorithm"] not in ("puct", "gumbel"):
                raise ValueError("落子棋评测仅支持 PUCT 和 Gumbel")
            cfg.update(selfplay_eval="pure", skip_eval=skip, compact_policy=True, eval_threads=1,
                       auto_promote=not skip and options.get("auto_promote", False))
    if kind in settings.DATA_JOBS and source:
        raise ValueError("数据任务只接受数据集编号")
    if kind in ("nnue", *settings.DATA_JOBS):
        if cfg["use_teacher"] and not cfg["teacher_key"]:
            cfg["teacher_key"] = baseline["nnue"]
            if not cfg["teacher_key"]:
                raise ValueError("请先选用 NNUE 教师模型")
        if cfg["teacher_key"]:
            verify(home, cfg["teacher_key"], "nnue")
            cfg["use_teacher"] = True
        if kind in settings.DATA_JOBS:
            baseline = {"policy": None, "nnue": cfg["teacher_key"]}
    if kind in settings.PLAY:
        choice = cfg["selfplay_eval"]
        if choice == "current":
            choice = baseline["nnue"] or "classical"
        if choice not in ("pure", "classical"):
            verify(home, choice, "nnue")
        cfg["selfplay_eval"] = choice
    if cfg["candidate"] == "scratch" and kind in settings.PLAY:
        cfg["bootstrap"] = True
        initial = None
    else:
        initial = cfg["candidate"] or baseline["policy"]
    if initial and kind in settings.TREE and not stones:
        info = verify(home, initial, "policy")
        if kind in settings.POLICY and not cfg["fresh_policy"]:
            if info.get("imported"):
                raise ValueError("外部 ONNX 只能推理，请勾选从头训练新网络或选择可续训的策略模型")
            shape = settings.architecture(info.get("architecture", {}))
            if any(
                k in options and options[k] != shape.get(k, settings.FIELDS[k]["default"])
                for k in settings.MODEL_KEYS
            ):
                raise ValueError("初始模型的网络结构不同，请沿用原结构或勾选从头训练新网络")
            cfg.update(shape)
            # Without candidate following, later rounds can switch back to the baseline.
            if (
                kind == "rounds"
                and cfg["rounds"] > 1
                and not cfg["follow_candidate"]
                and baseline["policy"]
                and baseline["policy"] != initial
            ):
                other = verify(home, baseline["policy"], "policy")
                other_shape = settings.architecture(other.get("architecture", {}))
                if other.get("imported") or other_shape != shape:
                    raise ValueError("当前策略是外部 ONNX 或结构不同，请勾选下轮沿用实验候选")
    if kind in ("rounds", "generate") and not (
        baseline["policy"] or cfg["candidate"] or cfg["bootstrap"]
    ):
        raise ValueError("请指定策略模型或启用无权重引导")
    if kind == "import":
        if not source:
            raise ValueError("请先选择棋谱文件")
        cfg["source"] = str(Path(source).resolve())
    if cfg["dataset"]:
        if kind not in ("nnue", "policy", "label") or source or cfg["replay"]:
            raise ValueError("只能选择一种训练数据")
        directory = corpus.locate(home, cfg["dataset"])
        summary = read(directory / "summary.json")
        if supervised and not summary.get("splits", {}).get("train", {}).get("games"):
            raise ValueError("请选择包含训练集的围棋棋谱")
        if summary.get("shard"):
            if kind not in ("nnue", "label"):
                raise ValueError("已标注的 NNUE 数据集只能用于 NNUE 训练")
            source = directory / "samples.cashard"
        else:
            source = directory / "games.jsonl"
    elif kind == "policy":
        cfg["replay"] = cfg["replay"] or read(home / "latest-replay.json")
        if not cfg["replay"]:
            raise ValueError("请先完成一轮自博弈")
        replay = replay_dir(home, cfg["replay"])
        if "rgsc" in read(replay / "generation.json", {}):
            cfg["rgsc_heads"] = True
            cfg["rgsc_replay"] = True
    if kind in ("nnue", "label"):
        cfg["source"] = str(Path(source or ROOT / "examples" / (home.name + ".jsonl")).resolve())
        if kind == "nnue" and cfg["source"].lower().endswith(".cashard") and not cfg["relabel"]:
            if cfg["label_games"] or cfg["use_teacher"]:
                raise ValueError("请开启重新生成教师评分后设置标注参数")
    if kind not in settings.PLAY and kind != "trajectory":
        cfg["rounds"] = cfg["epochs"] if supervised else 1
    uid = uuid4().hex
    folder = job_dir(home, uid)
    write(
        folder / "config.json",
        dict(cfg, schema=1, parameters=2, baseline=baseline, uid=uid, variant=home.name, kind=kind),
    )
    write(
        folder / "status.json", {"uid": uid, "kind": kind, "state": "queued", "variant": home.name}
    )
    return uid


def play_selection(cfg, baseline, policy):
    # The registry snapshot is still needed for atomic promotion. The self-play
    # evaluator may deliberately differ from the user's active version.
    choice = cfg.get("selfplay_eval", "current")
    nnue = baseline["nnue"] if choice == "current" else choice
    return {"policy": policy, "nnue": None if nnue in ("classical", "pure") else nnue}


def generate(home, folder, selection, key, cfg, progress, stop):
    expected = arena.identity(home, selection)
    pure = cfg.get("selfplay_eval") == "pure"
    active = cfg["active"]
    search = settings.search(cfg)
    search["parallel"].update(
        active_games=active, workers_per_tree=cfg["workers_per_tree"] or cfg["threads"] // active
    )
    search.update(
        {
            k: cfg[k]
            for k in ("temperature", "temperature_plies", "alpha", "noise", "write_queue", "starts")
        }
    )
    if cfg.get("parameters", 1) == 1:
        # Preserve exact frozen manifests from before the new parameter schema.
        search = {
            "ab_nodes": cfg["ab_nodes"],
            "seed": cfg["seed"],
            "parallel": {"active_games": active, "workers_per_tree": cfg["threads"] // active},
        }
    if cfg.get("rgsc"):
        search["rgsc"] = {name: cfg["rgsc_" + name] for name in ("probability", "capacity", "temperature", "alpha")}
        search["rgsc"]["buffer"] = cfg.get("rgsc_buffer", [])
    initial = None
    if pure:
        search["mode"] = "puct"
        if not selection["policy"]:
            # Use the very same seeded initialization as fit_policy.train.
            # Self-play never falls back to static evaluation in this mode.
            import torch
            from . import policy

            torch.set_num_threads(cfg["train_threads"])
            torch.manual_seed(cfg["seed"])
            net = policy.PolicyValue(home.name, **settings.architecture(cfg))
            with tempfile.TemporaryDirectory(dir=folder.parent.parent) as tmp:
                path = Path(tmp) / "initial.onnx"
                # Trace the complete model but omit the untrained estimate as before.
                # Removing the module itself changes the ONNX ID of partial replays.
                expected["policy"] = policy.export(net, path, include_moves_left=False)["policy_id"]
                initial = arena.engine(home, selection, cfg["threads"], cfg, initial=path)
            del net
    progress(
        phase="generate",
        selfplay_eval=cfg.get("selfplay_eval", "current"), algorithm=cfg["algorithm"],
        policy_id=expected["policy"],
        model_id=expected["nnue"],
        target=cfg["games"],
        internal_rows=0,
        games=0,
        rows=0,
    )
    with (
        (initial or arena.engine(home, selection, cfg["threads"], cfg)) as runtime,
        runtime.selfplay(
            home.name,
            folder,
            request_id=key,
            games=cfg["games"],
            max_plies=cfg["plies"],
            bootstrap=not pure and not selection["policy"],
            simulations=cfg["simulations"],
            **search,
        ) as job,
    ):
        while not job.wait(250):
            if stop():
                raise InterruptedError
            snap = job.poll()
            replicas = len(snap.get("inference_rows", []))
            first = cfg["inference_gpu"]
            progress(
                inference_devices=list(range(first, first + replicas)) if first >= 0 else [],
                **{
                    k: snap[k]
                    for k in ("games", "rows", "truncated", "moves", "simulations", "inference_rows")
                    if k in snap
                }
            )
        snap = job.poll()
        if snap["state"] != "done":
            raise RuntimeError(snap["stop_reason"])
    manifest = read(folder / "manifest.json")
    if (
        not manifest["complete"]
        or manifest["meta"]["policy_id"] != expected["policy"]
        or manifest["meta"]["model_id"] != expected["nnue"]
    ):
        raise ValueError("generation model changed")
    batching = manifest["meta"]["batching"]
    first = batching.get("inference_gpu", -1)
    devices = list(range(first, first + len(snap.get("inference_rows", [])))) if first >= 0 else []
    return dict(
        statistics(manifest),
        inference_devices=devices,
        inference_rows=snap.get("inference_rows", []),
        moves=snap["moves"],
        simulations=snap["simulations"],
        reused=snap["reused"],
        truncated=snap["truncated"],
    )


def round_search(job, number, cfg):
    """Freeze search controls from the last sealed actor round."""
    if cfg.get("rgsc") and number > 1:
        previous = read(job / str(number - 1) / "replay/manifest.json")
        if not previous or not previous["complete"] or "rgsc_buffer" not in previous:
            raise ValueError("上一轮 RGSC 遗憾池缺失或自博弈未完成")
        return dict(cfg, rgsc_buffer=previous["rgsc_buffer"])
    if cfg.get("algorithm") != "rcas" or not cfg.get("rcas_target") or not cfg["rcas_gap"]:
        return cfg
    path = job / str(number) / "rcas.json"
    frozen = read(path)
    if frozen:
        return dict(cfg, rcas_gap=frozen["gap"])
    gap = cfg["rcas_gap"]
    if number > 1:
        prev = job / str(number - 1)
        gap = read(prev / "rcas.json", {"gap": gap})["gap"]
        manifest = read(prev / "replay/manifest.json", {})
        if manifest.get("complete"):
            games = manifest["games"]
            # Count actual plies, never counterexamples or tree samples.
            moves = sum(g["rows"] - g.get("internal", 0) for g in games)
            deep = sum(g["rcas"]["deep"] for g in games)
            incomplete = sum(g["rcas"]["incomplete"] for g in games)
            if moves >= 128 and incomplete < .05 * moves:
                error = deep / moves - cfg["rcas_target"]
                # Bound the response to one noisy round. Zero remains reserved
                # for explicitly forcing deep search on every nontrivial move.
                if abs(error) > .02:
                    gap = max(1, min(1000, gap + max(-20, min(20, round(error * 100)))))
    write(path, {"gap": gap})
    return dict(cfg, rcas_gap=gap)


def audit_estimates(samples):
    """Pre-search predictions plus inverse-propensity corrected residuals."""
    sums = dict.fromkeys(("eligible", "unsupported", "prior_sum", "residual", "weight", "weight2"), 0)
    for sample in samples:
        for key in sums:
            sums[key] += sample.get(key, 0)
    n = sums["eligible"]
    ess = sums["weight"] ** 2 / sums["weight2"] if sums["weight2"] else 0
    return dict(eligible=n, unsupported=sums["unsupported"], effective_samples=ess,
                estimated_gain=(sums["prior_sum"] + sums["residual"]) / n if n and ess else None)


def statistics(manifest):
    rows = manifest["rows"]
    count = len(manifest["games"])
    known = sum(g["rows"] - g.get("internal", 0) for g in manifest["games"] if g["result"] != "*")
    extra = {}
    if "rgsc_buffer" in manifest:
        sources = [g["rgsc"] for g in manifest["games"]]
        extra["rgsc_stats"] = dict(buffer=len(manifest["rgsc_buffer"]), labeled=known,
                                   **{k: sources.count(k) for k in ("bootstrap", "tree", "trajectory", "replay")})
    if "rcas" in manifest["games"][0]:
        extra["rcas"] = {k: sum(g["rcas"][k] for g in manifest["games"])
                         for k in ("deep", "audits", "audited_changes", "changed", "counterexamples", "incomplete")}
        extra["rcas"].update(audit_estimates(g["rcas"].get("estimator", {}) for g in manifest["games"]))
        extra["rcas"]["gap"] = manifest["meta"]["plan"]["fusion"]["tree"]["rcas_gap"]
    return {
        **extra,
        "rows": rows,
        "games": count,
        "internal_rows": sum(g.get("internal", 0) for g in manifest["games"]),
        "valid_rate": known / rows,
        "truncated_rate": manifest["truncated"] / count,
        "policy_id": manifest["meta"]["policy_id"],
        "model_id": manifest["meta"]["model_id"],
    }


def prepare_nnue(home, cfg, output, progress, stop):
    teacher = None
    if cfg["use_teacher"]:
        key = cfg.get("teacher_key") or cfg["baseline"]["nnue"]
        teacher = models(home, {"nnue": key})["nnue"]
    playing = cfg["kind"] == "nnue_play"
    if playing:
        from . import nnue_play

        source = job_dir(home, cfg["uid"]) / "games.jsonl"
        nnue_play.generate(source, cfg, teacher, progress, stop)
    else:
        source = cfg["source"]
    progress(phase="pack" if playing else "annotate", processed=0, target=None, cached=0,
             teacher_depth=cfg["depth"])
    return prepare(
        source, output, home.name, depth=cfg["depth"], valid=cfg["valid"], teacher=teacher,
        seed=cfg["seed"] if cfg.get("parameters") == 2 else 42,
        search_options={k: cfg[k] for k in settings.AB_KEYS},
        threads=cfg["threads"],
        cache=home / "labels" / ((cfg.get("dataset") or cfg["uid"]) + ".sqlite3")
        if cfg["depth"] and not playing else None,
        label_games=0 if playing else cfg["label_games"],
        stop=stop, progress=progress, from_selfplay=playing,
    )


def build_dataset(home, cfg, progress, stop):
    uid = cfg["uid"]
    folder = home / "datasets" / uid
    if (folder / "summary.json").exists():
        return corpus.verify(folder)
    playing = cfg["kind"] == "nnue_play"
    if playing:
        name = "NNUE 自博弈" if cfg["teacher_key"] else "基础评估自博弈"
    else:
        source = corpus.verify(corpus.locate(home, cfg["dataset"]))
        name = source.get("base_name", source["name"])[:48]
        progress(dataset_name=name)
    header = prepare_nnue(home, cfg, folder / "samples.cashard", progress, stop)
    if stop():
        raise InterruptedError
    count = len(header["games"])
    model = cfg["teacher_key"]
    version = f'{model[:6]}-{model.split("-")[1]}' if model else ""
    teacher = f"NNUE {version}" if model else "基础评估"
    title = name + (f" · {version}" if version else "") if playing else f"{name} · 教师评分 · {teacher}"
    return corpus.publish_shard(
        home, uid, f'{title} · 深度 {cfg["depth"]}', header,
        base_name=name,
        origin=cfg["kind"], source_dataset=cfg["dataset"], teacher_key=cfg["teacher_key"],
        train_rows=header["rows"]["train"], valid_rows=header["rows"]["valid"],
        duplicates=cfg["games"] - count if playing else 0,
        total=cfg["games"] if playing else count,
    )


def fit(home, folder, key, selection, replays, cfg, progress, stop):
    kind = "nnue" if cfg["kind"] == "nnue" else "policy"
    out = version_dir(home, key)
    if (out / "version.json").exists():
        return verify(home, key, kind)
    import torch

    if stop():
        raise InterruptedError
    checkpoint = folder / "train.pt"
    options = {k: cfg[k] for k in settings.OPTIMIZER}
    options.update(threads=cfg["train_threads"], history_root=folder.parent)
    progress(phase="train")
    if kind == "nnue":
        from . import nnue

        shard = (
            Path(cfg["source"])
            if cfg["source"].lower().endswith(".cashard") and not cfg["relabel"]
            else folder / "samples.bin"
        )
        if not shard.exists():
            prepare_nnue(home, cfg, shard, progress, stop)
        progress(phase="train")
        net, metrics = nnue.train(
            shard,
            home.name,
            checkpoint,
            **options,
            resume=checkpoint.exists(),
            architecture=settings.nnue_architecture(cfg),
            beta=cfg["beta"],
            batch_progress=progress,
            progress=lambda m: progress(**m, loss=m["train_loss"]),
            stop=stop,
        )
        metrics["loss"] = metrics["train_loss"]
        exporter = nnue.export
    else:
        from . import fit_policy, policy

        # A fresh network can learn from an external teacher. Later rounds still
        # inherit candidates produced by this job, including after a resume.
        if cfg["fresh_policy"] and not (selection["policy"] or "").startswith(cfg["uid"] + "-"):
            selection = {**selection, "policy": None}
        initial = None
        if selection["policy"]:
            verify(home, selection["policy"], kind)
            initial = version_dir(home, selection["policy"]) / "weights.pt"
        if cfg["kind"] == "rounds" and cfg["rounds"] > 1 and cfg["final_lr_ratio"] != 1:
            fraction = (int(folder.name) - 1) / (cfg["rounds"] - 1)
            low = cfg["final_lr_ratio"]
            options["lr"] *= low + (1 - low) * (1 + math.cos(math.pi * fraction)) / 2
        net, metrics = fit_policy.train(
            replays,
            home.name,
            checkpoint,
            **options,
            initial=initial,
            architecture=settings.architecture(cfg),
            amp=cfg["amp"],
            mirror=cfg["mirror"],
            updates_per_round=cfg["updates_per_round"],
            shuffle_rows=cfg["shuffle_rows"],
            replay_capacity=cfg["replay_capacity"] if cfg["kind"] == "rounds" else 0,
            lr_decay=cfg["lr_decay"],
            tree_weight=cfg["tree_weight"],
            rcas_aux_weight=cfg["rcas_aux_weight"],
            policy_weight=cfg["policy_weight"],
            value_weight=cfg["value_weight"],
            q_ratio=cfg["q_ratio"],
            moves_weight=cfg["moves_weight"],
            ema_decay=cfg["ema_decay"],
            progress=progress,
            stop=stop,
        )
        with atomic_output(out / "weights.pt") as tmp:
            torch.save(net.state_dict(), tmp)
        exporter = policy.export
    if stop():
        raise InterruptedError
    progress(phase="export", **metrics)
    check = exporter(net, out / FILES[kind][0])
    info = {
        "key": key,
        "variant": home.name,
        "kind": kind,
        "id": check.get("policy_id", check.get("model_id")),
        "validation": check,
        "metrics": metrics,
        "created": time.time(),
        "parent": selection,
        "dataset": cfg.get("dataset"),
        "sha256": {file: digest(out / file) for file in FILES[kind]},
    }
    if cfg["kind"] == "rounds":
        info["algorithm"] = cfg["algorithm"]
    if cfg.get("rgsc") or cfg.get("rgsc_replay"):
        info.update(algorithm="gumbel", training_method="rgsc")
    info["architecture"] = net.architecture
    write(out / "version.json", info)
    return info


class ReplayWindow:
    """Keep whole source paths. Native replay slices the oldest retained game."""

    def __init__(self, cfg):
        self.rounds = cfg["replay_rounds"]
        self.capacity = cfg["replay_capacity"]
        self.minimum = cfg["warmup_samples"] if cfg.get("adaptive_warmup") else 0
        self.sources = deque()
        self.total = 0

    def append(self, path, rows):
        self.sources.append((path, rows))
        self.total += rows
        while (self.rounds and len(self.sources) > self.rounds
               and self.total - self.sources[0][1] >= self.minimum) or (
            self.capacity and self.total - self.sources[0][1] >= self.capacity
        ):
            self.total -= self.sources.popleft()[1]
        return min(self.total, self.capacity or self.total)

    def paths(self):
        return [path for path, _ in self.sources]


class ReplayActor:
    """One round of lookahead. Learners only see sealed, immutable replay manifests."""

    def __init__(self, home, job, cfg, progress, stop):
        self.home, self.job, self.cfg = home, job, cfg
        self.progress, self.stop = progress, stop
        self.cancel = Event()
        self.pool = self.pending = None

    def collect(self, number, selection, progress):
        folder = self.job / str(number)
        replay = folder / "replay"
        key = f"{self.job.name}-{number}"
        journal = folder / "actor.json"
        saved = read(journal)
        if saved:
            selection = saved["selection"]
            if "result" in saved:
                if digest(replay / "manifest.json") != saved["manifest"]:
                    raise ValueError("预采样回放清单已变化")
                return saved["result"]
        cfg = round_search(self.job, number, self.cfg)
        stats = generate(self.home, replay, selection, key, cfg, progress,
                         lambda: self.cancel.is_set() or self.stop())
        if saved:
            stats["actor_selection"] = selection
            write(journal, {**saved, "result": stats, "manifest": digest(replay / "manifest.json")})
        return stats

    def start(self, number, selection):
        if not self.cfg["actor_learner"] or number > self.cfg["rounds"]:
            return
        # Random PUCT initialization uses the learner's global torch RNG.
        # Start the pipeline once a frozen policy is available.
        if self.cfg["selfplay_eval"] == "pure" and not selection["policy"]:
            return
        journal = self.job / str(number) / "actor.json"
        if not journal.exists():
            write(journal, {"selection": selection})

        def report(**data):
            self.progress(**{"actor_" + k: v for k, v in data.items() if k != "phase"})

        self.progress(actor_round=number, actor_games=0, actor_rows=0,
                      actor_target=self.cfg["games"], actor_policy_id=None,
                      actor_inference_devices=[], actor_inference_rows=[])
        if not self.pool:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-actor")

        def prefetch():
            stats = self.collect(number, selection, report)
            report(**{k: stats[k] for k in ("games", "rows", "inference_devices", "inference_rows")})

        self.pending = self.pool.submit(prefetch)

    def finish(self):
        if self.pending:
            if not self.pending.done():
                self.progress(phase="actor_wait")
            self.pending.result()
            self.pending = None
            self.progress(actor_round=None)

    def close(self):
        self.cancel.set()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)


def execute(home, uid):
    job = job_dir(home, uid)
    with exclusive(job):
        cfg = read(job / "config.json")
        if not cfg or (cfg["schema"], cfg["uid"], cfg["variant"]) != (1, uid, home.name):
            raise ValueError("任务配置不兼容")
        # Jobs before schema 2 predate tunable clipping, batch latency and arena limits.
        legacy = (
            {}
            if cfg.get("parameters")
            else {
                "grad_clip": 0.0,
                "batch_us": 500,
                "eval_simulations": 1000000,
                "follow_candidate": False,
                "warmup_steps": 0,
                "replay_capacity": 0,
                "replay_rounds": 2,
                "save_every": 100,
                "keep_checkpoints": 3,
                "lr": 0.003 if cfg["kind"] == "nnue" else 0.001,
            }
        )
        # Never enable destructive retention retroactively on existing job manifests.
        cfg = {**settings.defaults(cfg["kind"]), "starts": ["startpos"],
               "auto_prune_models": False, "moves_left_bonus": 0., "adaptive_warmup": False, **legacy, **cfg}
        history = retention.History(home, job, cfg)
        status = read(job / "status.json")
        stop = (job / "stop").exists
        start = time.monotonic()
        status_lock = Lock()

        def progress(**data):
            data.pop("model_pruned", None)  # Per-round journal marker, not persistent job status.
            with status_lock:
                status.update(data, elapsed=round(time.monotonic() - start, 2))
                write(job / "status.json", status)

        progress(state="running", phase="init", error=None, rounds=cfg["rounds"], actor_round=None)
        baseline = cfg["baseline"]
        scratch = cfg["candidate"] == "scratch"
        initial = None if scratch else cfg["candidate"] or baseline["policy"]
        selection = play_selection(cfg, baseline, initial)
        replays = []
        window = ReplayWindow(cfg)
        actor = ReplayActor(home, job, cfg, progress, stop)
        try:
            if cfg["kind"] == "trajectory" or home.name in ("go", "gomoku"):
                from .trajectory import run_job
                run_job(home, job, cfg, progress, stop)
                if home.name in ("go", "gomoku") and not cfg["skip_eval"]:
                    folder = job / str(cfg["rounds"])
                    key = status["candidate"]
                    progress(phase="arena", eval_skipped=False)
                    score = arena.evaluate(home, baseline, key, folder / "arena.json", cfg, progress, stop)
                    if stop():
                        raise InterruptedError
                    promoted = cfg["auto_promote"] and score["eligible"] and (
                        select(home, key, expected=baseline) or current(home)["selected"]["policy"] == key
                    )
                    result = dict(arena=score, eval_skipped=False, promoted=promoted)
                    write(folder / "result.json", {**read(folder / "result.json"), **result})
                    progress(**result)
                progress(state="done", phase="complete")
                return status
            if cfg["kind"] in settings.TRAIN and cfg["device"] != "cpu" and (
                cfg["device"] == "cuda" or cfg["train_gpu"] or cfg["train_gpus"] != 1
            ):
                from .optimizer import placement
                _, ids = placement(cfg["device"], cfg["train_gpu"], cfg["train_gpus"])
                progress(train_devices=ids)
            if cfg["kind"] in settings.DATA_JOBS:
                info = build_dataset(home, cfg, progress, stop)
                progress(state="done", phase="complete", dataset=uid, dataset_name=info["name"],
                         games=info["games"], rows=info["rows"], duplicates=info["duplicates"],
                         train_rows=info["train_rows"], valid_rows=info["valid_rows"],
                         teacher_depth=info["teacher_depth"], teacher=info["teacher"])
                return status
            if cfg["kind"] == "import":
                info = corpus.ingest(
                    home, cfg["source"], key=uid, limit=cfg["limit"], progress=progress, stop=stop
                )
                progress(
                    state="done",
                    phase="complete",
                    dataset=uid,
                    games=info["games"],
                    rows=info["rows"],
                )
                # The desktop stages its own copy below this job for restart.
                # The original selected by the user and CLI input paths are never removed.
                staged = Path(cfg["source"])
                if (
                    staged.parent == job / "upload"
                    and staged.resolve().parent == job.resolve() / "upload"
                ):
                    staged.unlink(missing_ok=True)
                return status
            dataset = None
            if cfg.get("dataset"):
                dataset = corpus.locate(home, cfg["dataset"])
                info = corpus.verify(dataset)
                progress(
                    dataset=cfg["dataset"],
                    dataset_name=info["name"],
                    games=info["games"],
                    rows=info["rows"],
                    valid_rate=info["known"] / info["rows"],
                )
            for num in range(1, cfg["rounds"] + 1):
                if stop():
                    raise InterruptedError
                folder = job / str(num)
                key = f"{uid}-{num}"
                kind = cfg["kind"]
                if kind == "policy":
                    replays = [dataset or replay_dir(home, cfg["replay"])]
                result = read(folder / "result.json")
                existing = bool(result)
                retired = False
                if result and result.get("candidate"):
                    retired = kind == "rounds" and retention.is_pruned(home, job, num, result)
                    if not retired:
                        verify(home, key, "nnue" if kind == "nnue" else "policy")
                if not result:
                    progress(
                        round=num,
                        arena=None,
                        loss=None,
                        valid_rate=info["known"] / info["rows"] if dataset else None,
                        truncated_rate=None,
                        rcas=None,
                        rgsc_stats=None,
                        rgsc_rows=None,
                        epoch=None,
                        device=None,
                        inference_devices=[],
                        inference_rows=[],
                        train_devices=[],
                        moves=0,
                        simulations=0,
                        truncated=0,
                        candidate_id=None,
                        selection=selection,
                        candidate=None,
                        pairs_done=0,
                        eval_skipped=False,
                        promoted=False,
                        steps=0,
                        q_rows=0,
                        lr=None,
                        warming_up=False,
                        seen=0,
                        replay_rows=None,
                        update_target=0,
                    )
                    result = {
                        "round": num,
                        "selection": selection,
                        "baseline": baseline,
                        "promoted": False,
                    }
                    if kind in ("rounds", "generate"):
                        result.update(actor.collect(num, selection, progress))
                        write(home / "latest-replay.json", key)
                    if kind == "rounds":
                        pool = window.append(folder / "replay", result["rows"])
                        replays = window.paths()
                        result.update(
                            replay_rows=pool,
                            replay_sources=[p.parent.name for p in replays],
                            warmup_samples=cfg["warmup_samples"],
                            warming_up=pool < cfg["warmup_samples"],
                        )
                        if result["warming_up"]:
                            write(folder / "result.json", result)
                            progress(phase="warmup", **result)
                            continue
                    if kind == "policy" and not dataset:
                        result.update(statistics(read(replays[0] / "manifest.json")))
                    progress(**result)
                    if stop():
                        raise InterruptedError
                    if kind == "rounds":
                        actor.start(num + 1, selection)
                    if kind != "generate":
                        version = fit(home, folder, key, selection, replays, cfg, progress, stop)
                        result.update(
                            candidate=key, candidate_id=version["id"], **version["metrics"]
                        )
                        progress(**result)
                    if kind in settings.POLICY:
                        import torch

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if stop():
                            raise InterruptedError
                        if cfg["skip_eval"]:
                            result.update(eval_skipped=True, arena=None)
                        else:
                            # Do not change contention mid-match for timed searches.
                            actor.finish()
                            progress(phase="arena")
                            score = arena.evaluate(
                                home, play_selection(cfg, baseline, baseline["policy"]), key,
                                folder / "arena.json", cfg, progress, stop
                            )
                            result["arena"] = score
                            if stop():
                                raise InterruptedError
                            if cfg["auto_promote"] and score["eligible"]:
                                result["promoted"] = select(home, key, expected=baseline) or (
                                    current(home)["selected"] == {**baseline, "policy": key}
                                )
                    write(folder / "result.json", result)
                    # Only retire older candidates once the actor has sealed its
                    # replay. On interruption it still needs that exact version.
                    actor.finish()
                elif kind == "rounds":
                    window.append(folder / "replay", result["rows"])
                    if result.get("warming_up"):
                        progress(phase="warmup", **result)
                        continue
                if kind == "rounds":
                    history.remember(num, result, retired)
                    if not existing or num == cfg["rounds"]:
                        history.trim()
                    progress(**result, pruned_models=history.pruned, retention_warning=history.warning)
                else:
                    progress(**result)
                if result["promoted"]:
                    baseline = {**baseline, "policy": key}
                if kind == "rounds":
                    fallback = None if scratch else baseline["policy"]
                    selection = play_selection(cfg, baseline, key if cfg["follow_candidate"] else fallback)
            progress(state="done", phase="warmup" if status.get("warming_up") else "complete")
        except (InterruptedError, KeyboardInterrupt):
            actor.close()
            progress(state="cancelled", actor_round=None)
        except Exception as e:
            actor.close()
            progress(state="failed", error=str(e), actor_round=None)
            raise
        else:
            actor.close()
        return status


def main():
    import json
    import signal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--variant", choices=("chess", "xiangqi", "go", "gomoku"), required=True)
    parser.add_argument("--kind", choices=KINDS, default="rounds")
    parser.add_argument("--resume")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    for k, f in settings.FIELDS.items():
        spec = {"default": argparse.SUPPRESS, "help": f["label"].replace("%", "%%")}
        if "choices" in f:
            spec.update(choices=f["choices"])
        elif "min" in f:
            spec.update(type=int if f["integer"] else float)
        else:
            spec.update(action=argparse.BooleanOptionalAction)
        parser.add_argument("--" + k.replace("_", "-"), **spec)
    parser.add_argument(
        "--start",
        dest="starts",
        action="append",
        default=argparse.SUPPRESS,
        help="repeat for additional selfplay FENs",
    )
    parser.add_argument("--teacher-key")
    parser.add_argument("--selfplay-eval", default="current", help="current、classical、pure 或 NNUE 版本编号")
    for k in ("source", "candidate", "replay", "dataset"):
        parser.add_argument("--" + k)
    opts = vars(parser.parse_args())
    home = namespace(opts.pop("root"), opts.pop("variant"))
    worker = opts.pop("worker")
    uid = opts.pop("resume") or create(home, **opts)
    stop_file = job_dir(home, uid) / "stop"
    if not worker:
        stop_file.unlink(missing_ok=True)
    print(f"job {uid}", flush=True)
    if worker or home.name not in ("go", "gomoku"):
        print(json.dumps(execute(home, uid)))
        return
    # Ctrl+C must not interrupt AdamW between a parameter write and the
    # matching cursor advance. Use the same cooperative stop as the GUI.
    previous = signal.signal(signal.SIGINT, lambda *_: stop_file.touch())
    try:
        print(json.dumps(execute(home, uid)))
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    main()
