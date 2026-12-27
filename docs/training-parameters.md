# 训练参数与三轮示例

先按 [README](../README.md) 编译 ABI 7 并安装训练依赖。桌面端在「训练」选棋种和任务，再展开「高级设置」。鼠标悬停在数字标签上可查看参数名和范围。每个棋种的每类任务可以保存一份本机预设，包含起始局面和设备。载入时请另选数据集及初始模型。恢复已创建的任务会使用原配置，调整参数后请新建任务。

## 跑通一次自博弈

1. 选择「自博弈训练」，设 3 轮、每轮 2 局、每步 6 次模拟、每局最多 4 个半回合。勾选「无权重时允许从零启动」和「下轮使用上一轮实验模型」。
2. 在「更新与回放」设每轮更新 5 次、回放容量 11、保留最近轮数 0、回放预热 10。在「优化器」设训练批大小 4、学习率预热 3。
3. 在「检查点」设更新间隔 2、遍数间隔 0、保留 3 份。在「评测与晋级」设评测步限 4。点「开始训练」。
4. 从标准开局每轮生成 8 个局面。首轮只生成数据，第二和第三轮各取最近 11 个局面，各更新 5 次。最后一轮可在状态栏看到更新次数和学习率。如此短的对局会截断，只用于检查流程。要训练价值头，请延长步限并观察有效胜负标签比例。

下面是同一流程的 PowerShell 示例。中国象棋改为 `--variant xiangqi`。有 NVIDIA 环境时可将依赖组 `train` 换为 `cuda`，并用 `--device cuda --amp` 开启策略训练混合精度。

```powershell
uv run --locked --group train python -m chessalpha.training.league --variant chess --kind rounds --root runs/params --device cpu --rounds 3 --games 2 --simulations 6 --plies 4 --bootstrap --follow-candidate --updates-per-round 5 --replay-capacity 11 --replay-rounds 0 --warmup-samples 10 --batch 4 --warmup-steps 3 --save-every 2 --save-epochs 0 --keep-checkpoints 3 --eval-plies 4
```

## 如何控制训练量

| 目标 | 命令行选项及默认值 | 实际行为 |
| --- | --- | --- |
| 自博弈 | `--rounds 2 --games 4 --plies 160 --simulations 64` | 局数按轮计算。一方走一次算一个半回合。只生成棋谱默认 1 轮。可重复传 `--start "FEN"`，按局号轮换起始局面 |
| 更新量 | `--updates-per-round 0 --epochs 1` | 策略训练填正数后只计成功的优化器更新，遍历完会重新打乱继续，每遍最后一批可能较小。NNUE 按遍训练 |
| 经验回放 | `--replay-rounds 2 --replay-capacity 0` | 先筛选本任务最近的轮次，再按生成顺序保留最新 N 个局面，两个限制均可设 0 取消。容量只约束参与训练的样本，不删除原始棋谱 |
| 回放预热 | `--warmup-samples 0` | 每轮生成后检查实际可用局面数。未达门槛会跳过该轮训练、导出与评测。不会自动增加轮数，结束时可能没有候选模型 |
| 批量与打乱 | `--batch 32 --shuffle-rows 512` | 批大小按训练局面计。策略数据先打乱对局，按整局重放至窗口再打乱局面。边界对局从头重放以保留历史特征 |
| 学习率 | `--lr 0.001 --warmup-steps 0 --lr-decay 0.96` | NNUE 默认 0.003。设预热 W 次时，每轮第 i 次更新使用目标学习率乘以 min(i/W, 1)。策略训练在达到目标后的遍末乘以衰减倍率，1 表示不衰减 |
| 优化器 | `--weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --grad-clip 0` | AdamW，梯度范数上限 0 表示不裁剪。PyTorch 默认使用 2 个 CPU 线程，可调 `--train-threads` |
| 损失 | `--policy-weight 1 --value-weight 1` | 分别缩放策略交叉熵、有效结果的价值均方误差，不能同时为零。仅训练价值时需要已知结果 |
| NNUE 标注 | `--depth 2 --valid 0.1 --beta 0.7` | 深度 0 只学胜负。桌面选择有结果的实战数据时默认深度 0。启用 `--use-teacher` 使用选中的 NNUE。已标注分片直接训练，不重新划分和标注 |
| 检查点 | `--save-every 100 --save-epochs 1 --keep-checkpoints 3` | 每 N 次更新或每 N 遍保存，设 0 关闭对应定时保存。训练正常完成也会写入。保留数包含最新文件，按整个任务跨轮计算 |

每轮训练建立新的优化器和学习率计划。勾选沿用实验模型会继承上一轮训练出的网络权重。默认按正式晋级结果选择下一轮模型。中断恢复则继续原轮次的优化器、随机状态与采样位置。

## 搜索与评测

- **并行和推理**　`--threads 4 --active 2 --workers-per-tree 0`。每树线程为 0 时按搜索线程总数除以并发局数向下取整。并发局数不能超过每轮局数，总分配不能超过搜索线程数。`--write-queue 4` 按局计。`--inference-batch 0 --batch-us 500 --queue-size 64` 控制 ONNX 推理批上限、等待微秒和请求队列。自动批大小为线程数与 8 中的较小值，评测还限制在单方评测线程数以内。无权重引导阶段不使用策略网络推理。
- **MCTS**　`--cpuct 1.5 --tree-mb 128 --virtual-visits --virtual-loss 1`。内存按树计。自博弈探索使用 `--noise 0.25 --alpha 0.3 --temperature 1 --temperature-plies 20`。评测不加噪声。`--seed 42` 是基础种子，任务 ID、轮次、局号及并行调度也会影响结果。
- **B 战术叶搜索**　`--ab-nodes 100000 --leaf-nodes 512 --leaf-depth 2 --leaf-mix 0.35 --disagreement 0.35`。可分别关闭被将、吃子或升变、将军机会和估值分歧触发器，使用 `--no-on-check`、`--no-on-capture`、`--no-on-threat`、`--no-on-disagreement`。
- **Alpha-Beta**　默认开启置换表、排序、PVS、静态搜索和 LMR。用 `--no-tt`、`--no-ordering`、`--no-pvs`、`--no-quiescence`、`--no-lmr` 单独关闭。可调 `--tt-entries 65536 --q-depth 8 --lmr-depth 3 --lmr-after 3 --lmr-reduction 1`。置换表条目按搜索线程计。教师、叶搜索和复核共用这些选项。
- **D 根节点复核**　自博弈固定使用 B。评测双方默认使用 B，可通过 `--eval-verify` 同时开启 D。细项为 `--verify-depth 4 --verify-top 3 --verify-reserve 0.25 --verify-margin 0.25`。
- **评测与晋级**　`--pairs 1 --eval-ms 50 --eval-plies 160 --eval-threads 1 --eval-simulations 1000000 --tactical-simulations 96`。前两项分别为开局对数和每步毫秒。正式晋级要求无截断、战术成绩无退步、至少 `--min-pairs 100` 对且置信下界超过 `--min-score 0.5`。可提高门槛或通过 `--no-auto-promote` 关闭自动晋级。

## 核对与恢复

命令行运行 `python -m chessalpha.training.league --help` 可列出选项。[参数定义](../chessalpha/training/settings.py)同时供桌面表单、命令行与任务校验使用。[M5 运行说明](m5-validation.md)介绍数据目录与模型选择。

在 `<根目录>/<棋种>/jobs/<任务ID>/` 查看 `config.json` 和 `status.json`。各轮目录下的 `replay/generation.json` 记录实际批推理和搜索配置，`result.json` 记录回放来源、预热状态及结果。最新训练状态保存为 `train.pt`，历史快照带 `.step-…` 后缀。滚动清理只处理检查点，导出的模型版本和历史棋谱仍占磁盘。桌面点「恢复任务」或在原根目录和棋种下使用 `--resume 任务ID`。
