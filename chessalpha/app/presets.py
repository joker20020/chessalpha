"""Named parameter sets scoped to a variant and task, independent of each job."""

from uuid import uuid4

from ..training import registry, settings


# The one-click architecture and all three stages share one network signature.
PX0 = dict(
    fresh_policy=True, **settings.PX0_NETWORK, q_ratio=0.25, moves_weight=0.1, mirror=True,
    ema_decay=0.99, final_lr_ratio=0.1, cpuct_factor=1.5, cpuct_base=19652, fpu_reduction=0.2,
)


def px0_stages():
    stages = []
    for index, (name, rounds, simulations, lr, end_lr, workers) in enumerate((
        ("起步", 32, 128, 0.0005, 0.0003, 1),
        ("强化", 96, 192, 0.0003, 0.00015, 2),
        ("精调", 128, 256, 0.00015, 0.00002, 2),
    ), 1):
        first = index == 1
        fields = {
            k: f["default"] for k, f in settings.FIELDS.items() if "rounds" in f["modes"]
        }
        fields.update(PX0)
        fields.update(
            rounds=rounds, games=128, simulations=simulations, temperature_plies=30,
            bootstrap=first, fresh_policy=first, follow_candidate=True,
            threads=32, active=32 // workers, workers_per_tree=workers,
            actor_learner=True, inference_gpu=0, inference_gpus=0, inference_batch=16,
            train_gpu=0, train_gpus=1, train_threads=4, amp=True, adaptive_warmup=True,
            replay_capacity=200000, replay_rounds=8, warmup_samples=65536, shuffle_rows=8192,
            epochs=1, batch=256, lr=lr, lr_decay=1.0, final_lr_ratio=end_lr / lr,
            warmup_steps=20, save_every=250, keep_checkpoints=2,
            skip_eval=True, auto_promote=False,
        )
        stages.append({
            "id": f"px0-{index}", "name": f"Px0 128×10 · {index} {name} · {simulations} 模拟",
            "stage": index, "device": "cuda", "starts": "", "fields": fields,
            "candidate": "scratch" if first else "", "selfplay_eval": "pure",
        })
    return stages


def algorithm_presets():
    entries = []
    for route, name, budget, workers, q, samples in (
        ("gumbel", "Gumbel AlphaZero · 16 候选", 128, 1, .25, 0),
        ("athenan", "Athénan · Descent 训练", 16, 1, 1., 8),
        ("athenan_plus", "Athénan+ · 双树并行", 24, 2, .5, 4),
        ("rcas", "RCAS · 战术筛查与反例回放", 24, 2, .25, 4),
    ):
        preset = px0_stages()[0]
        minimax = route != "gumbel"
        unit = "扩展" if minimax else "模拟"
        preset.update(id=route, name=f"{name} · {budget} {unit}")
        preset["fields"].update(
            algorithm=route, simulations=budget, workers_per_tree=workers,
            active=16 if minimax else 32, inference_batch=64 if minimax else 16,
            queue_size=256 if minimax else 64, eval_simulations=budget,
            tactical_simulations=budget * 2, eval_threads=workers,
            q_ratio=q, tree_samples=samples, warmup_samples=16384,
            tree_weight=1. if route == "athenan" else .25,
            policy_weight=0. if route == "athenan" else 1.,
            moves_weight=0. if route == "athenan" else .1,
            moves_left=route != "athenan", wdl=route != "athenan",
        )
        if route == "rcas":
            preset.update(candidate="", stage=0)
            preset["fields"].update(fresh_policy=False, rcas_heads=True, lr=.0001, rcas_target=.25, rcas_audit=.05, rcas_gap=100,
                                    rcas_depth=2, rcas_nodes=50000, rcas_margin=60)
        entries.append(preset)
    return entries


def play_options(home, data):
    result = {}
    for key, modes in (("candidate", ("", "scratch")),
                       ("selfplay_eval", ("current", "classical", "pure"))):
        if key not in data:
            continue
        value = data[key]
        if not isinstance(value, str):
            raise ValueError("无效的自博弈模型选项")
        if value not in modes:
            registry.version_dir(home, value)  # Validate the key without pinning a model.
        result[key] = value
    return result


def manage(home, p):
    kind = p.get("kind")
    if kind not in settings.ALL:
        raise ValueError("未知预设类型")
    path = home / "presets" / (kind + ".json")
    op = p.get("op", "list")
    with registry.exclusive(path.parent):
        book = registry.read(path, {"items": [], "migrated": False})
        items = book["items"]
        target = next((i for i in items if i["id"] == p.get("id")), None)
        if op == "list" or (op == "migrate" and book["migrated"]):
            return items
        if op in ("rename", "replace", "remove") and not target:
            raise ValueError("预设不存在，请刷新")
        if op in ("remove", "replace") and p.get("confirm") is not True:
            raise ValueError("请确认覆盖或删除")
        if op == "remove":
            items.remove(target)
        elif op in ("add", "migrate", "replace", "rename"):
            if op in ("add", "migrate"):
                target = {"id": uuid4().hex}
                items.append(target)
            if op != "replace":
                name = p.get("name", "")
                if op == "migrate":
                    name = "旧版预设"
                    while any(i.get("name") == name for i in items):
                        name += " ·"
                    book["migrated"] = True
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
                    raise ValueError("请填写 1–60 字的预设名")
                if any(
                    i != target and i["name"].casefold() == name.strip().casefold() for i in items
                ):
                    raise ValueError("预设名称重复，请换个名称或选择覆盖")
                target["name"] = name.strip()
            if op != "rename":
                data = p["data"]
                raw = data.get("starts") or ""
                if (
                    not isinstance(raw, str)
                    or len(raw) > 263168
                    or not isinstance(data.get("fields"), dict)
                ):
                    raise ValueError("无效预设")
                fields = {
                    k: v
                    for k, v in data["fields"].items()
                    if k in settings.FIELDS and kind in settings.FIELDS[k]["modes"]
                }
                device = data.get("device", "auto")
                settings.normalize(
                    kind,
                    {
                        **fields,
                        "device": device,
                        "starts": [s.strip() for s in raw.splitlines() if s.strip()]
                        or ["startpos"],
                    },
                )
                for key in ("candidate", "selfplay_eval", "stage"):
                    target.pop(key, None)
                if kind in settings.PLAY:
                    target.update(play_options(home, data))
                target.update(fields=fields, device=device, starts=raw)
        else:
            raise ValueError("未知预设操作")
        # Publish references under the same lock used to retire model versions.
        with registry.exclusive(home):
            registry.write(path, book)
        return items
