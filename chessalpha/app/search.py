"""Human play settings, with the same parameter ranges as native training searches."""

from ..training import settings

FIELDS = {}


def include(keys, *modes):
    for key in keys:
        FIELDS[key] = {**settings.FIELDS[key], "modes": modes}


FIELDS["nodes"] = {
    "group": "Alpha-Beta 搜索", "modes": ("ab",), "label": "每步节点上限 · 0 不限",
    "default": 0, "min": 0, "max": 2_000_000_000, "integer": True,
}
include(("cpuct", "cpuct_factor", "cpuct_base", "fpu_reduction", "tree_mb", "virtual_loss", "virtual_visits"), "hybrid", "puct")
include(("moves_left_bonus", "draw_bias"), "hybrid", "puct")
include(("ab_nodes", "leaf_depth", "leaf_nodes", "leaf_mix", "on_check", "on_capture",
         "on_threat", "on_disagreement", "disagreement"), "hybrid")
FIELDS["root_verify"] = {
    "group": "D 根节点复核", "modes": ("hybrid",), "label": "复核根节点候选", "default": True,
}
include(("verify_top", "verify_reserve", "verify_margin"), "hybrid")
include(settings.AB_KEYS, "ab", "hybrid")
FIELDS["nnue_int8"] = {
    "group": "Alpha-Beta 搜索", "modes": ("ab", "hybrid", "puct"),
    "label": "NNUE 隐藏层 INT8 加速", "default": True,
}
include(("algorithm", *settings.ROUTE_KEYS["gumbel"], *settings.ROUTE_KEYS["athenan_plus"], *settings.ROUTE_KEYS["rcas"]), "puct")
BASIC = {"inference_gpu", "inference_batch", "depth", "time_ms", "threads", "mode", "simulations", "bootstrap"}


def validate(config):
    if (
        not isinstance(config, dict)
        or not {"depth", "threads", "time_ms", "lmr"} <= config.keys()
        or config.keys() - BASIC - FIELDS.keys()
        or config.get("mode", "auto") not in ("auto", "ab", "hybrid", "puct")
        or type(config.get("bootstrap", False)) is not bool
    ):
        raise ValueError("搜索参数无效")
    for key, low, high in (("inference_gpu", -1, 127), ("inference_batch", 0, 64)):
        if key in config and (type(config[key]) is not int or not low <= config[key] <= high):
            raise ValueError(f"搜索参数 {key} 超出范围")
    for key, high in (("depth", 32), ("time_ms", 60000), ("threads", 8), ("simulations", 1000000)):
        value = config.get(key, 256)
        if type(value) is not int or not 1 <= value <= high:
            raise ValueError(f"搜索参数 {key} 超出范围")
    for key in config.keys() & FIELDS.keys():
        spec, value = FIELDS[key], config[key]
        if "choices" in spec:
            if value not in spec["choices"]:
                raise ValueError(spec["label"] + " 无效")
        elif "min" not in spec:
            if type(value) is not bool:
                raise ValueError(spec["label"] + " 必须为开关")
        elif not settings.valid_number(spec, value):
            raise ValueError(f'{spec["label"]} 应{settings.number_range(spec)}')


def resolve_mode(config, has_policy):
    mode = config.get("mode", "auto")
    return ("hybrid" if has_policy else "ab") if mode == "auto" else mode


def stone_route(config):
    route = config.get("algorithm", "puct") if config.get("mode") == "puct" else "auto"
    return route if route in ("puct", "gumbel") else "auto"


def options(config, has_policy, variant=None):
    """Resolve auto mode at search time. Never forward another engine's options."""
    if variant in ("go", "gomoku"):
        route = stone_route(config)
        if route == "auto":
            return {}
        return dict(mode="puct", algorithm=route, bootstrap=not has_policy, threads=1,
                    time_ms=config["time_ms"], simulations=config.get("simulations", 32),
                    **{k: config.get(k, FIELDS[k]["default"])
                       for k in ("cpuct", "gumbel_candidates", "gumbel_scale")})
    mode = resolve_mode(config, has_policy)
    auto = config.get("mode", "auto") == "auto"
    opts = {k: config[k] for k in ("threads", "time_ms", "depth")}
    opts["mode"] = mode
    values = {key: config.get(key, spec["default"]) for key, spec in FIELDS.items()}
    opts["nnue_int8"] = values["nnue_int8"]
    if mode == "ab":
        opts.update({k: values[k] for k in (*settings.AB_KEYS, "nodes")})
        return opts
    opts["bootstrap"] = not auto and config.get("bootstrap", False)
    if not opts["bootstrap"] and not has_policy:
        raise ValueError("当前棋种没有策略模型，请加载模型或显式启用无权重引导")
    opts["simulations"] = config.get("simulations", 256)
    if mode == "puct":
        opts.update(cpuct=values["cpuct"], tree_mb=values["tree_mb"])
        opts["fusion"] = {"tree": settings.tree_options(values)}
        opts["parallel"] = {k: values[k] for k in ("virtual_loss", "virtual_visits")}
    else:
        values["algorithm"] = "puct"
        verify = values["root_verify"] and values["ab_nodes"] > 0
        values.update(seed=42, eval_verify=verify, verify_depth=config["depth"])
        opts.update(settings.search(values, evaluation=True))
        if not verify:
            opts["fusion"]["final"] = {"strategy": "visits"}
    # A user-selected zero overrides the native play default.
    if values["algorithm"] == "puct":
        opts["fusion"].setdefault("tree", {})["moves_left_bonus"] = values["moves_left_bonus"]
    return opts
