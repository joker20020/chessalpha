"""Shared, typed training options for CLI, Serpens forms and resumable jobs."""

import math

TRAIN = ("nnue", "policy", "rounds")
PLAY = ("generate", "rounds")
POLICY = ("policy", "rounds")
TREE = ("generate", "policy", "rounds")
ALL = ("nnue", "generate", "policy", "rounds")
DATA_JOBS = ("nnue_play", "label")
FIELDS = {}
# These fields cross a signed C++ int boundary. Other counts need only a minimum.
INT_MAX = (1 << 31) - 1
MAX_DEPTH = 255  # native MAX_PLY - 1
FLOAT_MAX = math.nextafter(math.inf, 0.)
BELOW_ONE = math.nextafter(1., 0.)
POSITIVE = math.nextafter(0., 1.)


def group(title, modes, *specs):
    for name, label, default, *bounds in specs:
        entry = {"group": title, "modes": modes, "label": label, "default": default}
        if bounds:
            entry.update(min=bounds[0], integer=type(default) is int)
            if len(bounds) == 2:
                entry["max"] = bounds[1]
        FIELDS[name] = entry


group(
    "基本参数",
    PLAY,
    ("rounds", "自博弈轮数", 8, 1),
    ("games", "每轮局数", 32, 1, INT_MAX),
    ("plies", "每局最大半回合数", 512, 1, INT_MAX),
    ("simulations", "每步模拟数", 96, 1, INT_MAX),
    ("bootstrap", "允许无权重引导", False),
)
group("基本参数", TRAIN, ("epochs", "训练遍数", 2, 1))
group("基本参数", POLICY, ("amp", "CUDA 混合精度", False))
group("基本参数", POLICY, ("skip_eval", "跳过评测", False))
group("优化器", ("rounds",), ("final_lr_ratio", "末轮学习率倍率 · 余弦衰减", 1.0, POSITIVE))
group("基本参数", ("rounds",), ("follow_candidate", "下轮沿用实验候选", True))
group("并行与批推理", ("rounds",), ("actor_learner", "并行采样与训练 · Actor–Learner", False))
group("并行与批推理", TRAIN,
      ("train_gpu", "训练起始 GPU 编号", 0, 0, INT_MAX),
      ("train_gpus", "训练卡数 · 0 全部", 1, 0, INT_MAX))
group("并行与批推理", PLAY, ("inference_gpus", "自博弈推理卡数 · 0 全部", 1, 0, INT_MAX))
group("基本参数", ("import",), ("limit", "最多导入局数", 0, 0))
group(
    "NNUE 自博弈",
    ("nnue_play",),
    ("opening_plies", "开局采样步数", 12, 0),
    ("top_moves", "开局候选着法数", 5, 1),
    ("score_margin", "候选最大分差", 60, 0),
)

group(
    "NNUE 网络结构",
    ("nnue",),
    ("nnue_width", "每视角累加器宽度", 256, 1),
    ("nnue_hidden", "第一隐藏层宽度", 32, 1),
    ("nnue_hidden2", "第二隐藏层宽度 · 0 关闭", 0, 0),
    ("nnue_pikafish", "Pikafish 风格网络", False),
    ("nnue_heads", "按子力分配的输出头数", 8, 1, 16),
    ("nnue_material", "按进攻子力拆分输入桶", True),
    ("nnue_threats", "攻防关系特征", True),
    ("nnue_pairwise", "累加器成对相乘", True),
    ("nnue_dual", "截断与平方双激活", True),
    ("nnue_skip", "第一层分差跳连", True),
    ("nnue_psqt", "子力位置分支 PSQT", True),
    ("nnue_qat", "隐藏层 INT8 量化感知训练", False),
)
NNUE_KEYS = tuple(k for k, f in FIELDS.items() if f["group"] == "NNUE 网络结构")


def nnue_architecture(config):
    # Keep pre-v3 checkpoints and registry entries byte-for-byte compatible.
    keys = NNUE_KEYS if config.get("nnue_pikafish") else ("nnue_width", "nnue_hidden", "nnue_hidden2")
    return {k: config.get(k, FIELDS[k]["default"]) for k in keys}


group(
    "策略网络结构",
    POLICY,
    ("fresh_policy", "不继承初始权重，从头训练新网络", False),
    ("model_channels", "主干通道数", 64, 1),
    ("model_blocks", "残差块数", 6, 0),
    ("policy_channels", "策略头通道数", 8, 1),
    ("value_channels", "价值头通道数", 2, 1),
    ("value_hidden", "价值头隐藏层宽度", 128, 1),
    ("se_ratio", "SE 通道压缩比 · 0 关闭", 0, 0),
    ("compact_policy", "起点与终点注意力策略头", False),
    ("wdl", "胜和负三分类价值头", False),
    ("moves_left", "预测剩余半回合数", False),
)
MODEL_KEYS = tuple(k for k, f in FIELDS.items() if f["group"] == "策略网络结构" and k != "fresh_policy")


def architecture(config):
    # Omit disabled extensions to preserve the legacy checkpoint signature.
    return {
        k: config.get(k, FIELDS[k]["default"])
        for k in (*MODEL_KEYS, "rcas_heads")
        if k not in ("se_ratio", "compact_policy", "wdl", "moves_left", "rcas_heads") or config.get(k)
    } | {k: True for k in ("full_heads", "action_wdl", "rgsc_heads") if config.get(k)}


group(
    "更新与回放",
    POLICY,
    ("updates_per_round", "每轮更新次数 · 0 按遍", 0, 0),
    ("shuffle_rows", "打乱窗口 · 局面", 512, 1),
    ("mirror", "左右镜像增强 · 50%", False),
)
group(
    "更新与回放",
    ("rounds",),
    ("replay_capacity", "回放容量 · 局面，0 不限", 50000, 0),
    ("replay_rounds", "保留最近轮数 · 0 不限", 6, 0),
    ("warmup_samples", "回放预热 · 最少局面数", 0, 0),
    ("adaptive_warmup", "预热不足时自动扩展回放轮数", True),
)

group(
    "优化器",
    TRAIN,
    ("batch", "训练批大小", 128, 1, (1 << 32) - 1),
    ("lr", "目标学习率", 0.0005, POSITIVE),
    ("warmup_steps", "学习率预热更新次数", 50, 0),
    ("weight_decay", "权重衰减", 0.01, 0.0),
    ("grad_clip", "梯度范数上限 · 0 关闭", 1.0, 0.0),
    ("adam_beta1", "AdamW β₁", 0.9, 0.0, BELOW_ONE),
    ("adam_beta2", "AdamW β₂", 0.999, 0.0, BELOW_ONE),
    ("adam_eps", "AdamW ε", 1e-8, POSITIVE),
    ("train_threads", "PyTorch CPU 线程", 2, 1, INT_MAX),
)
group(
    "优化器",
    POLICY,
    ("q_ratio", "搜索价值 Q 占比", 0.0, 0.0, 1.0),
    ("moves_weight", "剩余步数损失权重", 0.1, 0.0),
    ("ema_decay", "EMA 衰减 · 0 关闭", 0.0, 0.0, BELOW_ONE),
    ("lr_decay", "每遍学习率倍率", 0.96, POSITIVE),
    ("policy_weight", "策略损失权重", 1.0, 0.0),
    ("value_weight", "价值损失权重", 1.0, 0.0),
)
group(
    "检查点",
    TRAIN,
    ("save_every", "每隔多少次更新保存 · 0 关闭", 500, 0),
    ("save_epochs", "每隔多少遍保存 · 0 关闭", 1, 0),
    ("keep_checkpoints", "保留训练检查点数", 2, 1),
)

group(
    "模型保留",
    ("rounds",),
    ("auto_prune_models", "自动清理过期候选模型", True),
    ("keep_models", "保留最近模型数", 2, 1),
    ("keep_model_every", "每隔多少轮保留 · 0 关闭", 10, 0),
    ("keep_best_model", "保留最佳评测模型", True),
)

group("基本参数", ("nnue",), ("relabel", "重新生成教师评分", False))
group(
    "NNUE 标注",
    ("nnue",),
    ("label_games", "标注局数上限 · 0 全部", 0, 0),
    ("depth", "教师搜索深度 · 0 仅用胜负", 2, 0, MAX_DEPTH),
    ("valid", "验证集比例", 0.1, 0.0, BELOW_ONE),
    ("beta", "教师分占比", 0.7, 0.0, 1.0),
    ("use_teacher", "用当前选用的 NNUE 标注", False),
)

group("并行与批推理", ALL, ("seed", "随机种子", 42, 0, 2147483647))
group("并行与批推理", ("nnue", "rounds", "generate"), ("threads", "搜索线程总数", 8, 1, INT_MAX))
group(
    "并行与批推理",
    PLAY,
    ("active", "并发局数", 2, 1, INT_MAX),
    ("workers_per_tree", "每树线程 · 0 自动分配", 0, 0, INT_MAX),
    ("write_queue", "待写入队列 · 局", 4, 1, INT_MAX),
)
group(
    "并行与批推理",
    TREE,
    ("inference_batch", "批推理上限 · 0 自动", 4, 0, INT_MAX),
    ("inference_gpu", "推理 GPU 编号 · -1 使用 CPU", -1, -1, INT_MAX),
    ("batch_us", "组批等待 · 微秒", 0, 0, INT_MAX),
    ("queue_size", "推理队列容量", 64, 1, INT_MAX),
)
group(
    "MCTS 搜索",
    TREE,
    ("cpuct_factor", "动态探索增量系数 · 0 关闭", 0.0, 0.0),
    ("cpuct_base", "动态探索基数", 19652, 1, INT_MAX),
    ("fpu_reduction", "首次访问估值折减 · 0 关闭", 0.0, 0.0),
    ("moves_left_bonus", "剩余步数偏好 · 0 关闭", 0.03, 0.0),
    ("draw_bias", "WDL 和棋偏好 · 0 中性", 0.0, -1.0, 1.0),
    ("cpuct", "PUCT 探索系数", 1.5, 0.0),
    ("tree_mb", "单树内存上限 · MiB", 128, 1, INT_MAX),
    ("virtual_visits", "计入虚访问", True),
    ("virtual_loss", "虚损失强度", 1.0, 0.0),
)
group(
    "MCTS 搜索",
    PLAY,
    ("noise", "根噪声占比 ε", 0.25, 0.0, 1.0),
    ("alpha", "Dirichlet α", 0.3, POSITIVE),
    ("temperature", "采样温度 τ", 1.0, 0.0),
    ("temperature_plies", "温度采样半回合数", 20, 0, INT_MAX),
)

group(
    "B 战术融合",
    TREE,
    ("ab_nodes", "每步 AB 总节点 · 0 关闭", 100000, 0, INT_MAX),
    ("leaf_nodes", "单次叶搜索节点", 512, 1, INT_MAX),
    ("leaf_depth", "叶搜索深度", 2, 1, MAX_DEPTH),
    ("leaf_mix", "AB 估值占比", 0.35, 0.0, 1.0),
    ("disagreement", "估值分歧阈值", 0.35, 0.0, 2.0),
    ("on_check", "被将时触发", True),
    ("on_capture", "吃子或升变时触发", True),
    ("on_threat", "可将军时触发", True),
    ("on_disagreement", "估值分歧时触发", True),
)
group(
    "Alpha-Beta 搜索",
    ALL,
    ("tt", "置换表", True),
    ("tt_entries", "每线程置换表条目数", 65536, 1, INT_MAX),
    ("ordering", "走法排序", True),
    ("pvs", "主变化搜索 PVS", True),
    ("quiescence", "静态搜索", True),
    ("q_depth", "静态搜索深度", 8, 1, MAX_DEPTH),
    ("lmr", "后期着法减深 LMR", True),
    ("lmr_depth", "LMR 最小深度", 3, 2, MAX_DEPTH),
    ("lmr_after", "LMR 跳过前几着", 3, 1, INT_MAX),
    ("lmr_reduction", "LMR 额外减深", 1, 1, INT_MAX),
    ("nnue_int8", "NNUE 隐藏层 INT8 推理", False),
)
group(
    "D 根节点复核",
    POLICY,
    ("eval_verify", "评测时启用 D 复核", False),
    ("verify_depth", "复核搜索深度", 4, 1, MAX_DEPTH),
    ("verify_top", "候选着法数", 3, 2, INT_MAX),
    ("verify_reserve", "预留预算占比", 0.25, 0.0, BELOW_ONE),
    ("verify_margin", "复核领先阈值", 0.25, 0.0, 2.0),
)
FIELDS["eval_budget"] = dict(group="评测与晋级", modes=POLICY, label="评测预算", default="both",
                             choices=("both", "simulations", "time"))
group(
    "评测与晋级",
    POLICY,
    ("pairs", "评测开局对数", 1, 1),
    ("eval_ms", "每步毫秒", 150, 1, INT_MAX),
    ("eval_plies", "每局半回合上限", 512, 1, INT_MAX),
    ("eval_threads", "评测搜索线程", 1, 1, INT_MAX),
    ("eval_simulations", "评测每步模拟上限", 64, 1, INT_MAX),
    ("tactical_simulations", "战术题模拟数", 96, 1, INT_MAX),
    ("auto_promote", "允许合格版本自动晋级", True),
    ("min_pairs", "晋级最低对数", 100, 1),
    ("min_score", "置信区间下界须超过", 0.5, 0.0, 1.0),
)

ALGORITHMS = ("puct", "gumbel", "athenan", "athenan_plus", "rcas")
DUAL_MODES = ("ubfm", "descent", "serial", "parallel", "adaptive")
FIELDS["algorithm"] = dict(group="基本参数", modes=TREE, label="搜索路线", default="puct", choices=ALGORITHMS)
FIELDS["dual_mode"] = dict(group="增强搜索", modes=TREE, label="双树调度", default="parallel", choices=DUAL_MODES)
group("Gumbel 搜索", TREE,
      ("gumbel_candidates", "根候选上限", 16, 2, INT_MAX),
      ("gumbel_scale", "价值缩放", 1., POSITIVE))
group("RGSC 遗憾引导", PLAY,
      ("rgsc", "RGSC 遗憾引导自博弈", False),
      ("rgsc_probability", "从遗憾池重开的概率", .5, 0., 1.),
      ("rgsc_capacity", "遗憾池容量 · 局面", 100, 1, INT_MAX),
      ("rgsc_temperature", "遗憾池采样温度", .1, POSITIVE),
      ("rgsc_alpha", "重开结果的更新权重", .5, 0., 1.))
group("增强搜索", TREE,
      ("descent_ratio", "Descent 预算占比", .35, 0., 1.),
      ("proof_bonus", "胜负证明引导", .03, 0.),
      ("policy_bonus", "策略引导强度", .35, 0.),
      ("uncertainty", "估值变化奖励", .15, 0.))
group("树内学习", PLAY, ("tree_samples", "每步内部样本上限", 4, 0, INT_MAX))
group("树内学习", POLICY, ("tree_weight", "内部价值损失权重", .25, 0.))
group("RCAS 学习", POLICY,
      ("rcas_heads", "风险、收益与条件应答预测", False),
      ("rcas_aux_weight", "RCAS 辅助损失权重", .5, 0.))
group("反驳搜索", TREE,
      ("rcas_guidance", "预测引导强度", 1., 0., 1.),
      ("rcas_depth", "战术筛查深度", 2, 2, MAX_DEPTH),
      ("rcas_nodes", "筛查节点上限", 50000, 1, INT_MAX),
      ("rcas_gap", "深搜触发分差", 100, 0, INT_MAX),
      ("rcas_margin", "换招最小优势", 60, 0, INT_MAX))
group("反驳搜索", PLAY,
      ("rcas_audit", "低风险随机抽检率", .05, 0., 1.),
      ("rcas_target", "目标深搜比例", 0., 0., 1.))
ROUTE_KEYS = {
    "rcas": ("rcas_depth", "rcas_nodes", "rcas_gap", "rcas_margin", "rcas_guidance"),
    "gumbel": ("gumbel_candidates", "gumbel_scale"),
    "athenan": (),
    "athenan_plus": ("dual_mode", "descent_ratio", "policy_bonus", "proof_bonus", "uncertainty"),
}

AB_KEYS = tuple(k for k, f in FIELDS.items() if f["group"] == "Alpha-Beta 搜索")
OPTIMIZER = (
    "train_gpu",
    "train_gpus",
    "lr",
    "batch",
    "epochs",
    "device",
    "seed",
    "save_every",
    "save_epochs",
    "keep_checkpoints",
    "warmup_steps",
    "weight_decay",
    "grad_clip",
    "adam_beta1",
    "adam_beta2",
    "adam_eps",
)


PX0_NETWORK = dict(model_channels=128, model_blocks=10, se_ratio=8, compact_policy=True,
                   policy_channels=32, value_channels=8, value_hidden=128, wdl=True, moves_left=True)
TRAJECTORY_FIELDS = ("rounds", "games", "plies", "batch", "lr", "train_threads", "seed",
                     "model_channels", "model_blocks", "se_ratio", "policy_channels", "value_channels",
                     "value_hidden", "check_wins", "trajectory_step",
                     "save_every", "save_epochs", "keep_checkpoints")
group("单轨迹自博弈", ("trajectory",),
      ("check_wins", "优先走一步胜着", True),
      ("trajectory_step", "策略改进步长", 1., POSITIVE, 1.))


def defaults(kind):
    values = {k: f["default"] for k, f in FIELDS.items()}
    if kind == "trajectory":
        values.update(rounds=3, games=32, plies=768, batch=128, lr=.0005, train_threads=3,
                      seed=3827, auto_prune_models=False, **PX0_NETWORK)
    if kind == "label":
        values.update(depth=4)
    if kind == "nnue_play":
        values.update(plies=256, games=32)
    if kind == "nnue":
        values.update(batch=512)
    if kind == "policy":
        values["epochs"] = 3
    if kind == "rounds":
        values["warmup_steps"] = 20
    if kind == "generate":
        values["rounds"] = 1
    return values


def quick(kind):
    return {
        **defaults(kind),
        "rounds": 1 if kind == "generate" else 2,
        "games": 4,
        "simulations": 16,
        "threads": 4,
        "epochs": 1,
        "batch": 32,
        "warmup_steps": 0,
        "eval_ms": 100,
        "eval_simulations": 32,
        "eval_plies": 160,
        "plies": 512,
        "save_every": 100,
        "replay_rounds": 2,
        "replay_capacity": 0,
    }


def valid_number(spec, value):
    if type(value) is not int and (spec["integer"] or type(value) is not float):
        return False
    if not spec["integer"] and not -FLOAT_MAX <= value <= FLOAT_MAX:
        return False
    return value >= spec["min"] and ("max" not in spec or value <= spec["max"])


def number_range(spec):
    low = spec["min"]
    if "max" not in spec:
        return "大于 0" if low == POSITIVE else f"不小于 {low}"
    if spec["max"] == BELOW_ONE:
        return f"不小于 {low} 且小于 1"
    return f"{low}–{spec['max']}"


def normalize(kind, options):
    cfg = defaults(kind)
    cfg.update(device="auto", selfplay_eval="current", teacher_key=None, candidate=None, replay=None, dataset=None, starts=["startpos"])
    extra = options.keys() - cfg.keys()
    if extra:
        raise ValueError("未知参数 " + ", ".join(sorted(extra)))
    cfg.update(options)
    for k, f in FIELDS.items():
        val = cfg[k]
        if "choices" in f:
            if val not in f["choices"]:
                raise ValueError(f["label"] + " 无效")
        elif "min" not in f:
            if type(val) is not bool:
                raise ValueError(f["label"] + " 必须为开关")
        elif not valid_number(f, val):
            raise ValueError(f"{f['label']} ({k}) 需为{number_range(f)}的{'整数' if f['integer'] else '数值'}")
    route = cfg["algorithm"]
    if cfg["eval_budget"] != "both" and route not in ("puct", "gumbel"):
        raise ValueError("独立评测预算仅适用于 PUCT 和 Gumbel")
    if cfg["rgsc"] and (kind not in PLAY or route != "gumbel"):
        raise ValueError("RGSC 仅适用于 Gumbel AlphaZero 自博弈")
    if cfg["rgsc"]:
        cfg["rgsc_heads"] = True
    if kind in TREE and route != "puct":
        cfg["selfplay_eval"] = "pure"
        if "q_ratio" not in options:
            cfg["q_ratio"] = 0.5 if route == "athenan_plus" else 0.25
        if route == "athenan" and kind == "rounds":
            cfg.update(policy_weight=0., q_ratio=1., moves_weight=0., tree_weight=1.)
    if kind == "nnue" and cfg["nnue_pikafish"]:
        if "nnue_width" not in options:
            cfg["nnue_width"] = 512
        if "nnue_hidden2" not in options:
            cfg["nnue_hidden2"] = 32
        if cfg["nnue_pairwise"] and cfg["nnue_width"] % 2:
            raise ValueError("启用成对相乘时，累加器宽度必须为偶数")
        if cfg["nnue_skip"] and cfg["nnue_hidden"] < 2:
            raise ValueError("启用分差跳连时，第一隐藏层至少需要 2 个单元")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("设备无效")
    if kind == "trajectory":
        if cfg["replay"] or cfg["dataset"] or cfg["starts"] != ["startpos"]:
            raise ValueError("单轨迹自博弈从标准初始局面开始，无需棋谱或回放")
        if cfg["candidate"] is None:
            cfg["candidate"] = "scratch"
        if not isinstance(cfg["candidate"], str) or not cfg["candidate"]:
            raise ValueError("请选择从零训练或指定本地策略权重")
    if cfg["teacher_key"] is not None and (
        kind not in (*DATA_JOBS, "nnue") or not isinstance(cfg["teacher_key"], str)
        or not cfg["teacher_key"] or not cfg["depth"]
    ):
        raise ValueError("教师模型或搜索深度无效")
    if kind == "nnue" and cfg["relabel"] and not cfg["depth"]:
        raise ValueError("重新标注需要大于 0 的教师搜索深度")
    if kind in DATA_JOBS:
        if not cfg["depth"]:
            raise ValueError("搜索深度至少为 1")
        if cfg["replay"] or (kind == "label") != bool(cfg["dataset"]):
            raise ValueError("生成教师评分需选择一个数据集，自博弈无需输入数据集")
        if cfg["candidate"] is not None:
            raise ValueError("NNUE 模型编号无效")
    choice = cfg["selfplay_eval"]
    pure_eval = kind == "policy" and route != "puct" and choice == "pure"
    if not isinstance(choice, str) or not choice or (kind not in PLAY and choice != "current" and not pure_eval):
        raise ValueError("自博弈评估器无效")
    if kind in PLAY:
        if "active" not in options:
            cfg["active"] = min(
                cfg["active"], cfg["games"], cfg["threads"] // (cfg["workers_per_tree"] or 1)
            )
            if not cfg["active"]:
                raise ValueError("每树线程不能超过搜索线程总数")
        if cfg["active"] > min(cfg["threads"], cfg["games"]):
            raise ValueError("并发局数不能超过线程数或每轮局数")
        if cfg["active"] * cfg["workers_per_tree"] > cfg["threads"]:
            raise ValueError("并发局数 × 每树线程不能超过搜索线程总数")
    if kind in PLAY or kind == "nnue_play":
        starts = cfg["starts"]
        if (
            not isinstance(starts, list)
            or not starts
            or not all(isinstance(s, str) and 0 < len(s) <= 256 for s in starts)
        ):
            raise ValueError("起始局面至少需要 1 条 FEN")
    if kind == "rounds":
        window = cfg["rounds"] if cfg["adaptive_warmup"] else cfg["replay_rounds"] or cfg["rounds"]
        cap = cfg["games"] * cfg["plies"] * min(window, cfg["rounds"])
        if route.startswith("athenan") or route == "rcas":
            cap *= 1 + min(cfg["tree_samples"], cfg["simulations"] - 1)
        if cfg["warmup_samples"] > min(cap, cfg["replay_capacity"] or cap):
            raise ValueError("回放预热数量超过当前容量或轮数可产生的最大局面数")
    if kind in POLICY and cfg["skip_eval"]:
        cfg["auto_promote"] = False
    if kind in POLICY and not (cfg["value_weight"] or cfg["policy_weight"]):
        raise ValueError("策略和价值损失权重不能同时为零")
    return cfg


def tree_options(cfg):
    route = cfg.get("algorithm", "puct")
    if route != "puct":
        options = {"strategy": route, **{k: cfg.get(k, FIELDS[k]["default"]) for k in ROUTE_KEYS[route]}}
        if (route.startswith("athenan") or route == "rcas") and "tree_samples" in cfg:
            options["tree_samples"] = cfg["tree_samples"]
        if route == "rcas" and "rcas_audit" in cfg:
            options["rcas_audit"] = cfg["rcas_audit"]
        return options
    options = {}
    if cfg.get("cpuct_factor") or cfg.get("fpu_reduction"):
        options.update({k: cfg[k] for k in ("cpuct_factor", "cpuct_base", "fpu_reduction")})
    for k in ("moves_left_bonus", "draw_bias"):
        if cfg.get(k):
            options[k] = cfg[k]
    return options


def search(cfg, *, evaluation=False):
    leaf = {
        k: cfg[k]
        for k in ("disagreement", "on_check", "on_capture", "on_threat", "on_disagreement")
    }
    leaf.update(depth=cfg["leaf_depth"], mix=cfg["leaf_mix"], nodes=cfg["leaf_nodes"])
    fusion = {"leaf": leaf}
    pure = cfg.get("selfplay_eval") == "pure"
    if pure:
        fusion = {}
    if tree := tree_options(cfg):
        fusion["tree"] = tree
    if evaluation and cfg["eval_verify"] and not pure:
        fusion["final"] = {
            "strategy": "root_verify",
            "depth": cfg["verify_depth"],
            "top_k": cfg["verify_top"],
            "reserve": cfg["verify_reserve"],
            "margin": cfg["verify_margin"],
        }
    return {
        # Keep legacy FP32 generation and arena manifests identical for resume.
        **{k: cfg[k] for k in AB_KEYS + ("cpuct", "ab_nodes", "tree_mb", "seed")
           if k != "nnue_int8" or (cfg.get(k) and not pure)},
        **({"ab_nodes": 0} if pure else {}),
        "fusion": fusion,
        "parallel": {"virtual_visits": cfg["virtual_visits"], "virtual_loss": cfg["virtual_loss"]},
    }
