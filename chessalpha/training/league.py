"""Durable single-worker training jobs. Importable without PyTorch by Serpens."""

import argparse
import gc
import re
import time
from pathlib import Path
from uuid import uuid4

from . import arena, corpus
from .data import atomic_output, prepare
from .registry import (
    FILES,
    current,
    digest,
    exclusive,
    namespace,
    read,
    select,
    verify,
    version_dir,
    write,
)

LIMITS = {
    "rounds": (2, 1, 9999),
    "games": (4, 1, 100000),
    "active": (2, 1, 32),
    "threads": (4, 1, 32),
    "plies": (160, 1, 2048),
    "simulations": (64, 1, 1000000),
    "ab_nodes": (100000, 0, 100000000),
    "batch": (32, 1, 1024),
    "epochs": (1, 1, 10000),
    "seed": (42, 0, 2147483647),
    "pairs": (1, 1, 400),
    "eval_ms": (50, 10, 60000),
    "eval_plies": (160, 1, 2048),
    "depth": (2, 0, 32),
    "limit": (0, 0, 200000),
}
FLAGS = ("bootstrap", "follow_candidate", "amp")
KINDS = ("generate", "policy", "rounds", "nnue", "import")
ROOT = Path(__file__).resolve().parents[2]


def job_dir(home, uid):
    if not re.fullmatch("[0-9a-f]{32}", uid):
        raise ValueError("无效任务 ID")
    return home / "jobs" / uid


def replay_dir(home, key):
    version_dir(home, key)
    uid, num = key.split("-")
    return job_dir(home, uid) / num / "replay"


def create(home, kind, *, source=None, **options):
    cfg = {k: v[0] for k, v in LIMITS.items()}
    cfg.update({k: False for k in FLAGS}, device="auto", candidate=None, replay=None, dataset=None)
    if kind not in KINDS or options.keys() - cfg.keys():
        raise ValueError("训练参数无效")
    cfg.update(options)
    for k, (_, lo, hi) in LIMITS.items():
        if type(cfg[k]) is not int or not lo <= cfg[k] <= hi:
            raise ValueError(f"{k} 范围为 {lo}–{hi}")
    if any(type(cfg[k]) is not bool for k in FLAGS) or cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("训练配置错误")
    if kind in ("rounds", "generate") and cfg["active"] > min(cfg["threads"], cfg["games"]):
        raise ValueError("并发局数不能超过线程数或总局数")
    baseline = current(home)["selected"]
    if cfg["candidate"]:
        verify(home, cfg["candidate"], "policy")
    if kind in ("rounds", "generate") and not (
        baseline["policy"] or cfg["candidate"] or cfg["bootstrap"]
    ):
        raise ValueError("请指定策略模型或启用无权重引导")
    if kind == "import":
        if not source:
            raise ValueError("请先选择棋谱文件")
        cfg["source"] = str(Path(source).resolve())
    if cfg["dataset"]:
        if kind not in ("nnue", "policy") or source or cfg["replay"]:
            raise ValueError("只能选择一种训练数据")
        directory = corpus.locate(home, cfg["dataset"])
        if read(directory / "summary.json").get("shard"):
            if kind != "nnue":
                raise ValueError("已标注的 NNUE 数据集只能用于 NNUE 训练")
            source = directory / "samples.cashard"
        else:
            source = directory / "games.jsonl"
    elif kind == "policy":
        cfg["replay"] = cfg["replay"] or read(home / "latest-replay.json")
        if not cfg["replay"]:
            raise ValueError("请先完成一轮自博弈")
        replay_dir(home, cfg["replay"])
    if kind == "nnue":
        cfg["source"] = str(Path(source or ROOT / "examples" / (home.name + ".jsonl")).resolve())
    if kind != "rounds":
        cfg["rounds"] = 1
    uid = uuid4().hex
    folder = job_dir(home, uid)
    write(
        folder / "config.json",
        dict(cfg, schema=1, baseline=baseline, uid=uid, variant=home.name, kind=kind),
    )
    write(
        folder / "status.json", {"uid": uid, "kind": kind, "state": "queued", "variant": home.name}
    )
    return uid


def generate(home, folder, selection, key, cfg, progress, stop):
    expected = arena.identity(home, selection)
    active = cfg["active"]
    progress(
        phase="generate",
        policy_id=expected["policy"],
        model_id=expected["nnue"],
        target=cfg["games"],
        games=0,
        rows=0,
    )
    with (
        arena.engine(home, selection, cfg["threads"]) as runtime,
        runtime.selfplay(
            home.name,
            folder,
            request_id=key,
            games=cfg["games"],
            max_plies=cfg["plies"],
            bootstrap=not selection["policy"],
            simulations=cfg["simulations"],
            ab_nodes=cfg["ab_nodes"],
            parallel={"active_games": active, "workers_per_tree": cfg["threads"] // active},
            seed=cfg["seed"],
        ) as job,
    ):
        while not job.wait(250):
            if stop():
                raise InterruptedError
            snap = job.poll()
            progress(
                **{
                    k: snap[k]
                    for k in ("games", "rows", "truncated", "moves", "simulations")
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
    write(home / "latest-replay.json", key)
    return dict(
        statistics(manifest),
        moves=snap["moves"],
        simulations=snap["simulations"],
        reused=snap["reused"],
        truncated=snap["truncated"],
    )


def statistics(manifest):
    rows = manifest["rows"]
    count = len(manifest["games"])
    known = sum(g["rows"] for g in manifest["games"] if g["result"] != "*")
    return {
        "rows": rows,
        "games": count,
        "valid_rate": known / rows,
        "truncated_rate": manifest["truncated"] / count,
        "policy_id": manifest["meta"]["policy_id"],
        "model_id": manifest["meta"]["model_id"],
    }


def fit(home, folder, key, selection, replays, cfg, progress, stop):
    kind = "nnue" if cfg["kind"] == "nnue" else "policy"
    out = version_dir(home, key)
    if (out / "version.json").exists():
        return verify(home, key, kind)
    import torch

    if stop():
        raise InterruptedError
    checkpoint = folder / "train.pt"
    options = {k: cfg[k] for k in ("device", "epochs", "seed", "batch")}
    progress(phase="train")
    if kind == "nnue":
        from . import nnue

        shard = (
            Path(cfg["source"])
            if cfg["source"].lower().endswith(".cashard")
            else folder / "samples.bin"
        )
        if not shard.exists():
            progress(phase="annotate")
            prepare(
                cfg["source"],
                shard,
                home.name,
                depth=cfg["depth"],
                threads=cfg["threads"],
                stop=stop,
                progress=progress,
            )
        progress(phase="train")
        net, metrics = nnue.train(
            shard,
            home.name,
            checkpoint,
            **options,
            resume=checkpoint.exists(),
            save_every=100,
            progress=lambda m: progress(**m, loss=m["train_loss"]),
            stop=stop,
        )
        metrics["loss"] = metrics["train_loss"]
        exporter = nnue.export
    else:
        from . import fit_policy, policy

        initial = (
            version_dir(home, selection["policy"]) / "weights.pt" if selection["policy"] else None
        )
        if initial:
            verify(home, selection["policy"], kind)
        net, metrics = fit_policy.train(
            replays,
            home.name,
            checkpoint,
            **options,
            initial=initial,
            amp=cfg["amp"],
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
    write(out / "version.json", info)
    return info


def execute(home, uid):
    job = job_dir(home, uid)
    with exclusive(job):
        cfg = read(job / "config.json")
        if not cfg or (cfg["schema"], cfg["uid"], cfg["variant"]) != (1, uid, home.name):
            raise ValueError("任务配置不兼容")
        status = read(job / "status.json")
        stop = (job / "stop").exists
        start = time.monotonic()

        def progress(**data):
            status.update(data, elapsed=round(time.monotonic() - start, 2))
            write(job / "status.json", status)

        progress(state="running", phase="init", error=None, rounds=cfg["rounds"])
        baseline = cfg["baseline"]
        selection = {**baseline, "policy": cfg["candidate"] or baseline["policy"]}
        replays = []
        try:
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
                if kind in ("rounds", "generate"):
                    replays.append(folder / "replay")
                elif kind == "policy":
                    replays.append(dataset or replay_dir(home, cfg["replay"]))
                result = read(folder / "result.json")
                if result and result.get("candidate"):
                    verify(home, key, "nnue" if kind == "nnue" else "policy")
                if not result:
                    progress(
                        round=num,
                        arena=None,
                        loss=None,
                        valid_rate=info["known"] / info["rows"] if dataset else None,
                        truncated_rate=None,
                        epoch=None,
                        device=None,
                        moves=0,
                        simulations=0,
                        truncated=0,
                        candidate_id=None,
                        selection=selection,
                        candidate=None,
                        pairs_done=0,
                        promoted=False,
                    )
                    result = {
                        "round": num,
                        "selection": selection,
                        "baseline": baseline,
                        "promoted": False,
                    }
                    if kind in ("rounds", "generate"):
                        result.update(
                            generate(home, replays[-1], selection, key, cfg, progress, stop)
                        )
                    if kind == "policy" and not dataset:
                        result.update(statistics(read(replays[0] / "manifest.json")))
                    progress(**result)
                    if stop():
                        raise InterruptedError
                    if kind != "generate":
                        version = fit(
                            home, folder, key, selection, replays[-2:], cfg, progress, stop
                        )
                        result.update(
                            candidate=key, candidate_id=version["id"], **version["metrics"]
                        )
                        progress(**result)
                    if kind in ("rounds", "policy"):
                        import torch

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        progress(phase="arena")
                        score = arena.evaluate(
                            home, baseline, key, folder / "arena.json", cfg, progress, stop
                        )
                        result["arena"] = score
                        if stop():
                            raise InterruptedError
                        if score["eligible"]:
                            result["promoted"] = select(home, key, expected=baseline) or (
                                current(home)["selected"] == {**baseline, "policy": key}
                            )
                    write(folder / "result.json", result)
                progress(**result)
                if result["promoted"]:
                    baseline = {**baseline, "policy": key}
                selection = {**baseline, "policy": key} if cfg["follow_candidate"] else baseline
            progress(state="done", phase="complete")
        except (InterruptedError, KeyboardInterrupt):
            progress(state="cancelled")
        except Exception as e:
            progress(state="failed", error=str(e))
            raise
        return status


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/league"))
    parser.add_argument("--variant", choices=("chess", "xiangqi"), required=True)
    parser.add_argument("--kind", choices=KINDS, default="rounds")
    parser.add_argument("--resume")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    for k, (_, lo, hi) in LIMITS.items():
        parser.add_argument(
            "--" + k.replace("_", "-"), type=int, default=argparse.SUPPRESS, help=f"{lo}..{hi}"
        )
    for k in FLAGS:
        parser.add_argument("--" + k.replace("_", "-"), action="store_true")
    for k in ("source", "candidate", "replay", "dataset"):
        parser.add_argument("--" + k)
    opts = vars(parser.parse_args())
    home = namespace(opts.pop("root"), opts.pop("variant"))
    worker = opts.pop("worker")
    uid = opts.pop("resume") or create(home, **opts)
    if not worker:
        (job_dir(home, uid) / "stop").unlink(missing_ok=True)
    print(f"job {uid}", flush=True)
    print(json.dumps(execute(home, uid)))


if __name__ == "__main__":
    main()
