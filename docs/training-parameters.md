# 训练参数与三轮示例

先按 [README](../README.md) 编译 ABI 7 并安装训练依赖。桌面端在「训练与模型」选棋种和任务，再展开「高级设置与预设」。鼠标悬停在数字标签上可查看参数名和范围。每个棋种和任务可分别保存多份命名预设，包含起始局面和设备。填写名称点「另存为新预设」，选中已有条目后可载入、重命名、覆盖或删除。覆盖和删除都要确认。旧版单槽预设会在首次访问对应任务时迁移。载入时请另选数据集。新保存的自博弈预设会恢复初始策略与评估器，旧预设中未记录的选择保持不变。恢复已创建的任务会使用原配置，调整参数后请新建任务。

## 选择训练规模

- 「恢复常规参数」用于持续训练。建议先用有结果的实战数据训练策略模型，选用后进行自博弈。每轮沿用实验候选默认开启，正式晋级仍按评测门槛决定。8 轮共 256 局，按实际对局长度和推理速度可能需要数小时。建议先用少量局数试跑检查设备和磁盘。
- 「快速测试」将自博弈调到 2 轮、每轮 4 局、每步 16 次模拟，使用 4 个搜索线程、训练批大小 32、1 遍。只生成棋谱时为 1 轮。两套内置参数都可继续修改后另存。
- [数据管理与本机验证](data-management.md)说明如何找到历史任务、查看训练指标和使用实战候选。

## 自定义 NNUE 结构

选择「训练与模型 → 局面评估 → 修改结构」，或在「高级设置与预设」展开「NNUE 网络结构」。预览的首个数字是两个视角拼接后的总宽度。权重大小按 FP32 估算，不包含续训检查点、梯度或优化器状态。

| 参数 | 命令行选项 | 范围 | 默认值 |
|---|---|---:|---:|
| 每视角累加器宽度 | `--nnue-width` | 1–1024 | 256 |
| 第一隐藏层宽度 | `--nnue-hidden` | 1–256 | 32 |
| 第二隐藏层宽度 | `--nnue-hidden2` | 0–256 | 0，关闭 |

例如，填入 384、48、16 得到 768 → 48 → 16 → 1。可在 `python -m chessalpha.training train` 或 `python -m chessalpha.training.league --kind nnue` 的现有训练命令中追加 `--nnue-width 384 --nnue-hidden 48 --nnue-hidden2 16`。加宽网络会增加 CPU 搜索时的评估开销。比较棋力时，建议在「AI 对局」中固定每步时间和线程数，交换先后手测试。

结构可随预设保存。恢复任务、从检查点导出时会沿用原结构，改变结构需新开训练任务。默认结构导出为 CA-NNUE v1，基础网络的自定义结构使用 v2。旧版桌面端需要更新原生库才能加载 v2。

### Pikafish 风格网络

在「训练与模型 → 局面评估」选择「Pikafish 风格」，点「修改结构」。两种棋都支持以下快捷设置。点击后仍可修改数值和开关，用「我的预设」保存。切换架构会分别保留当前编辑的宽度。默认进入基础 NNUE，首次切换到新架构时使用均衡档。

| 快捷设置 | 每视角宽度 | 隐藏层 | 子力输出头 | 中国象棋权重约 |
|---|---:|---|---:|---:|
| 轻量 | 256 | 32、32 | 4 | 86 MiB |
| 均衡 | 512 | 32、32 | 8 | 173 MiB |
| 大型 | 1024 | 32、32 | 16 | 347 MiB |

容量按默认功能估算。输出头各有独立的隐藏层和输出层，搜索时只执行匹配当前子力的一组。头数越多，每个头分到的样本通常越少。可先用轻量档或均衡档，固定时间与线程进行换先对局再决定是否加宽。

| 参数 | 作用 | 新架构默认 |
|---|---|---|
| `--nnue-pikafish` | 训练 CA-NNUE v3，支持中国象棋和国际象棋 | 需显式开启 |
| `--nnue-heads` | 子力输出头数 1–16，1 为全局共享 | 8 |
| `--nnue-material` | 按己方进攻子力有无拆分王位输入桶 | 开 |
| `--nnue-threats` | 编码攻击和保护关系 | 开 |
| `--nnue-pairwise` | 视角内两半逐元素相乘，宽度需为偶数 | 开 |
| `--nnue-dual` | 每层拼接截断激活和其平方 | 开 |
| `--nnue-skip` | 第一层最后两个线性输出的差直达最终评分，第一层宽度至少为 2 | 开 |
| `--nnue-psqt` | 启用可学习的双视角特征分差分支 | 开 |
| `--nnue-qat` | 训练和验证时模拟隐藏层 INT8 计算 | 关 |

开关可使用 `--no-nnue-…` 关闭。例如 `--no-nnue-threats` 关闭攻防关系。第二隐藏层可设为 0。显示的层宽指线性层输出维度，双激活会使下一层接收的维度翻倍。

复用已有评分分片的命令如下。先将路径换成自己的数据集路径和新检查点路径。

```bash
python -m chessalpha.training train xiangqi runs/samples.cashard runs/pika.pt --nnue-pikafish --nnue-width 512 --nnue-hidden 32 --nnue-hidden2 32 --nnue-heads 8 --nnue-qat --batch 512 --epochs 3 --lr 0.0005 --beta 0.85 --device auto
python -m chessalpha.training export runs/pika.pt runs/pika.nnue
```

使用 `--resume` 时保留原训练参数，网络结构可省略。新架构需新建训练任务，旧权重无法直接转换。对弈、AI 对局双方、复盘均可独立设置 INT8，默认开启。QAT 保留 FP32 主权重，不会缩小导出文件。模型导入、导出和推理均使用本项目的 CA-NNUE v3，不能直接读取官方 Pikafish 权重。

## NNUE 教师标注与全量入口

**仅生成数据**可使用「训练记录 → 数据集」的「NNUE 自博弈」与「生成教师评分」。两者都支持指定同棋种的 NNUE 版本，包括导入的权重。任务创建后固定该版本，生成过程中不会切换模型。生成结果保存在 `runs/league/<棋种>/datasets/<任务ID>/samples.cashard`，任务记录与输出数据集可以分别管理。

命令行示例如下。把 `MODEL_KEY` 替换为完整 NNUE 版本号，把 `DATASET_ID` 替换为已有数据集编号或第一条命令的任务 ID。省略 `--teacher-key` 默认用基础评估，加 `--use-teacher` 可以使用当前选用的 NNUE。

```bash
python -m chessalpha.training.league --variant xiangqi --kind nnue_play --teacher-key MODEL_KEY --depth 2 --games 32 --plies 256 --threads 8 --opening-plies 12 --top-moves 5 --score-margin 60
python -m chessalpha.training.league --variant xiangqi --kind label --dataset DATASET_ID --teacher-key MODEL_KEY --depth 4 --threads 8 --label-games 1300
```

**标注后接着训练**可直接在「局面评估」启用搜索标注并选择「教师模型」。对应的 `--kind nnue` 也接受 `--teacher-key`。

在「训练与模型 → 局面评估」选择已有的 `.cashard`。界面会标明其标签是「仅胜负和」还是已有教师评分。直接训练使用分片内的标签。仅胜负和的数据没有教师评分，因此隐藏教师分占比。

- 要给已有分片增加或更新评分，勾选「重新生成教师评分」。默认用基础评估做深度 4 的 Alpha-Beta 搜索，先标注 1,300 局。教师分占比 0.85 表示有两种标签的局面用 85% 的教师目标和 15% 的实战结果训练。这个比例只影响训练目标，对弈时只使用选定的评估器。
- **全量标注**时选择原始分片，把「标注局数」设为 0。不要选择试标子集作为全量输入。训练集与验证集沿用原分片的整局划分，输出写入该任务的轮次目录，原分片不变。标注结束后任务会自动训练。
- 在「高级设置与预设」调整线程数和 Alpha-Beta 选项。每局由一个线程搜索，多局并行。选择 NNUE 教师时会固定任务创建时选用的权重，默认使用 FP32。教师标注、NNUE 自博弈及使用 NNUE 的融合自博弈可在 Alpha-Beta 参数中勾选「NNUE 隐藏层 INT8 推理」（命令行 `--nnue-int8`），默认关闭。对弈的 INT8 开关不改变标注精度。
- 进度栏按棋局显示标注进度。已完成的评分缓存在棋种目录的 `labels` 下。停止后可恢复任务，未完成的棋局会重新标注。同一数据集扩展至全量时可复用相同棋局、教师、深度及搜索参数的缓存。训练阶段按所有遍数的训练和验证局面数累计进度。

以下示例单独生成新分片，适用于两种棋。全量时保留同一输入和缓存，将 `--label-games` 改为 0 并为输出另取文件名。导入新分片后直接训练即可。

```bash
python -m chessalpha.training prepare xiangqi runs/source.cashard runs/d4-pilot.cashard --depth 4 --threads 8 --label-games 1300 --cache runs/labels.sqlite3
```

## 切换残差块类型

在「训练与模型 → 策略与价值」或「自博弈训练」的主面板，找到「残差块类型」。**ResNet** 使用普通残差块。**SE-ResNet** 会在每个残差块内加入通道注意力，首次切换时压缩比为 8，可填 1–64 的整数。要调整残差块数，展开「高级设置与预设 → 策略网络结构」。块数为 0 时两种类型都不生效。

续训时会显示并锁定初始模型的类型。要切换，请勾选「不继承初始权重，从头训练新网络」，原模型仍会保留。命令行沿用 `--se-ratio 0` 表示 ResNet，正整数表示 SE-ResNet。

## Px0 风格配置

中国象棋和国际象棋均可使用。这里使用项目自有的平面编码、动作表和 ONNX 接口，不直接加载官方 Px0 权重。

1. 在「训练与模型 → 自博弈训练」或「只生成棋谱」选择**初始策略**。选「从零开始」可忽略全局策略。已有策略可用来产生第一批数据，勾选「下轮使用上一轮实验模型」后会使用新候选继续自博弈。
2. 选择**自博弈评估**。默认跟随当前选用，在创建任务时锁定实际版本。也可强制使用基础评估或指定 NNUE，供无策略时的静态评估和融合搜索的战术叶节点使用。纯 PUCT 关闭 AB 探测和复核，未指定策略时以固定种子创建随机网络。恢复任务仍使用原配置。选择特定版本后保存预设会记录版本号，模型不可用时需重新选择。
3. 在「自博弈训练」或「策略与价值」点**应用 Px0 风格配置**。这会开启从头训练新网络，不继承初始策略权重，保留数据来源、自博弈评估、设备、局数和评测开关。要续训已有 Px0 风格模型，选择该模型并取消「不继承初始权重」。更换网络结构需要新建训练任务。
4. 需要检查棋力时，在「AI 对局」让两个候选均使用纯 PUCT，统一模拟预算和每步限时，使用多种开局并交换先后手。跳过评测不会自动选用新模型。

| 选项 | 风格配置 | 说明 |
|---|---|---|
| 主干 | `--model-channels 128 --model-blocks 10 --se-ratio 8` | 每个残差块进行通道重标定，压缩比 0 关闭 |
| 策略头 | `--compact-policy --policy-channels 32` | 按起点、终点特征的缩放点积打分，国际象棋另有 88 个升变输出 |
| 价值头 | `--wdl --value-channels 8 --value-hidden 128 --q-ratio 0.25` | 胜和负三分类，混合终局与搜索监督 |
| 剩余步数 | `--moves-left --moves-weight 0.1` | 辅助训练，截断局不计入。导出后可显示预计剩余步数 |
| 权重与学习率 | `--ema-decay 0.99 --final-lr-ratio 0.1` | 每轮内做指数滑动平均，跨轮按余弦降低目标学习率。独立策略训练仅用 EMA |
| 搜索偏好 | `--moves-left-bonus 0.03 --draw-bias 0` | 步数偏好范围 0–0.2，鼓励快赢、延缓失败。和棋偏好范围 −0.5–0.5，正值求和，负值避和。仅对应输出存在时生效 |
| 搜索 | `--cpuct-factor 1.5 --cpuct-base 19652 --fpu-reduction 0.2` | 动态探索和首次访问估值。增量系数和折减设为 0 可分别关闭 |
| 增强 | `--mirror` | 沿用棋种对应的镜像规则 |

### Px0 三阶段预设

在「自博弈训练 → 高级设置与预设」选择 Px0 128×10 的阶段并点「载入」。三档均使用上面的网络和搜索选项，预设同时设置对局规模、设备和学习率。载入后无需再点「应用 Px0 风格配置」，该按钮会开启从头训练。

| 阶段 | 轮数 × 每轮局数 | 每步模拟 | 并发局数 × 每树线程 | 目标学习率从首轮到末轮 |
|---|---:|---:|---:|---:|
| 1 起步 | 32 × 128 | 128 | 32 × 1 | 0.0005 → 0.0003 |
| 2 强化 | 96 × 128 | 192 | 16 × 2 | 0.0003 → 0.00015 |
| 3 精调 | 128 × 128 | 256 | 16 × 2 | 0.00015 → 0.00002 |

- 三档默认使用纯 PUCT、镜像增强、训练批 256、每轮 1 遍、Q 占比 0.25 和 EMA 0.99。可在载入后改用基础评估或指定 NNUE，并另存个人预设。
- CUDA 下三档都开启 Actor–Learner。所有可见 GPU 参与自博弈推理，每卡推理批上限为 16。GPU 0 同时负责混合精度训练。只有一张卡时采样和训练共享这张卡。显存紧张时，载入阶段后点「并行与批推理 → 单卡串行」。安装 CPU 版训练组件的桌面端按 CPU 串行载入。
- 个人预设与内置阶段分组显示，同名时两份都保留。载入内置阶段会重新应用该阶段的并行配置。需要长期保留手动调整时，请另存为个人预设。
- 起步从随机网络开始。强化和精调分别新建任务，载入预设后，在「初始策略」指定上一阶段导出的同结构候选。界面会核对结构。三档默认跳过评测，任务内每轮沿用新候选，任务间不会自动晋级或切换对战模型。
- 每个新任务独立预热 65,536 个局面，通常用最近 8 轮、最多 20 万个局面训练。默认在局面不足时自动扩展轮数。磁盘上的历史回放可在存储清理页另行管理。

以下命令用独立目录试跑两轮。短步限仅用于验证流程。替换为 `--selfplay-eval classical`、`--selfplay-eval current` 或同一训练目录下的 NNUE 版本编号即可使用融合模式。使用已训练策略可将 `--candidate scratch` 换成策略版本编号。

```bash
python -m chessalpha.training.league --root runs/px0-test --variant xiangqi --kind rounds --candidate scratch --selfplay-eval pure --rounds 2 --games 4 --plies 16 --simulations 16 --epochs 1 --batch 16 --model-channels 128 --model-blocks 10 --se-ratio 8 --compact-policy --policy-channels 32 --wdl --value-channels 8 --value-hidden 128 --q-ratio 0.25 --moves-left --moves-weight 0.1 --ema-decay 0.99 --final-lr-ratio 0.1 --cpuct-factor 1.5 --cpuct-base 19652 --fpu-reduction 0.2 --mirror --skip-eval
```

## 跑通一次自博弈

1. 选择「自博弈训练」，设 3 轮、每轮 2 局、每步 6 次模拟、每局最多 4 个半回合。在「并行与批推理」把并发局数设为 2。勾选「无权重时允许从零启动」和「下轮使用上一轮实验模型」。
2. 在「更新与回放」设每轮更新 5 次、回放容量 11、保留最近轮数 0、回放预热 10。在「优化器」设训练批大小 4、学习率预热 3。
3. 在「检查点」设更新间隔 2、遍数间隔 0、保留 3 份。在「评测与晋级」设评测步限 4。点「开始训练」。
4. 从标准开局每轮生成 8 个局面。首轮只生成数据，第二和第三轮各取最近 11 个局面，各更新 5 次。最后一轮可在状态栏看到更新次数和学习率。如此短的对局会截断，只用于检查流程。要训练价值头，请延长步限并观察有效胜负标签比例。

下面是同一流程的 PowerShell 示例。中国象棋改为 `--variant xiangqi`。有 NVIDIA 环境时可将依赖组 `train` 换为 `cuda`，并用 `--device cuda --amp` 开启策略训练混合精度。

```powershell
uv run --locked --group train python -m chessalpha.training.league --variant chess --kind rounds --root runs/params --device cpu --rounds 3 --games 2 --simulations 6 --plies 4 --bootstrap --follow-candidate --updates-per-round 5 --replay-capacity 11 --replay-rounds 0 --warmup-samples 10 --batch 4 --warmup-steps 3 --save-every 2 --save-epochs 0 --keep-checkpoints 3 --eval-plies 4
```

## GPU 推理与镜像增强

在 Linux 或 Windows x86-64 上用 `uv sync --locked --group cuda` 安装含 CUDA 的 ONNX Runtime，再用 `uv run --locked --group cuda python -m chessalpha.build` 编译原生引擎。不要在同一个环境中混装 `onnxruntime` 和 `onnxruntime-gpu`。

在「并行与批推理」设置推理 GPU 编号。默认 `-1` 使用 CPU，`0` 选择第一张可见显卡。编号按 `CUDA_VISIBLE_DEVICES` 过滤后的顺序计算。显式选择的 GPU 不可用时，加载策略模型会报错。自博弈与配对评测共用此选项，融合模式下首次无权重引导仍由 CPU 搜索，纯 PUCT 的随机初始网络使用指定推理设备。训练设备由 `--device` 单独控制。默认按生成、训练和评测的顺序运行。

CUDA 推理用零填充未满的批次，保持输入形状固定，只返回实际请求的结果。导入的策略模型应对各局面独立预测。建议从每树 1 线程、并发 16 局、批上限 8 或 16 开始测试。批上限过大会增加填充开销。

以下命令在同一张显卡上进行两轮短测。若系统有两张可见显卡，可改为 `--inference-gpu 1`，让第一张卡训练、第二张卡推理。正式训练时增加局数和步限，观察有效胜负标签比例。

```bash
uv run --locked --group cuda python -m chessalpha.training.league --root runs/gpu-test --kind rounds --variant xiangqi --bootstrap --device cuda --amp --inference-gpu 0 --mirror --threads 16 --active 16 --workers-per-tree 1 --inference-batch 16 --batch-us 0 --games 16 --rounds 2 --simulations 32 --plies 32 --eval-plies 8 --epochs 1 --batch 128 --no-auto-promote
```

国际象棋把上例的 `--variant xiangqi` 换成 `--variant chess`。在任一棋种的「自博弈训练」或「策略与价值」中打开「更新与回放 → 左右镜像增强」（`--mirror`）。每次读取符合条件的样本后，以 50% 概率同步翻转所有历史局面、合法走法掩码和策略分布的起点与终点。胜负标签、回放文件和每遍样本数保持不变。默认关闭。中断恢复沿用原设置和随机状态。

国际象棋中，任一方仍有王车易位权的局面保持原样，即使当前易位路线被阻挡。双方均失去易位权后，镜像会同步翻转吃过路兵目标格、升变前后的兵线，并保留升变的棋子类型。

## 单机 Actor–Learner 与多卡配置

在「自博弈训练 → 高级设置与预设 → 并行与批推理」中选择 CUDA 快捷设置，或分别调整采样与训练的起始 GPU 和卡数。两个棋种共用此配置。起始编号必须有效，卡数超过可见数量时自动缩减，卡数 0 从起始编号用到最后一张卡。只有一张卡时不创建训练副本。纯 CPU 可使用 `--device cpu --inference-gpu -1`。

| 使用场景 | 附加参数（CUDA 推理从 GPU 0 开始） |
| --- | --- |
| 单卡串行，优先节省显存 | `--device cuda --inference-gpu 0` |
| 单卡重叠采样与训练 | `--device cuda --inference-gpu 0 --actor-learner` |
| 所有卡采样，第一张卡训练 | `--device cuda --inference-gpu 0 --inference-gpus 0 --train-gpus 1 --actor-learner` |
| 两卡分工，GPU 0 采样，GPU 1 训练 | `--device cuda --inference-gpu 0 --train-gpu 1 --actor-learner` |
| 采样和训练各使用所有卡 | `--device cuda --inference-gpu 0 --inference-gpus 0 --train-gpus 0 --actor-learner` |

- 自博弈为每张推理卡加载一份相同的 ONNX 模型。空闲的卡从共享队列领取一批局面。`--inference-batch` 为每卡每批上限。配对评测会等待预采样结束，只使用起始推理卡。
- 开启 `--actor-learner` 后，训练第 N 轮时用训练前的固定模型生成第 N+1 轮。只预取一轮，跟随候选时采样权重最多落后一轮。预热阶段和从零开始的纯 PUCT 首轮保持串行。训练只读取已完成的回放。下一轮的 `actor.json` 记录实际采样模型和完整清单的摘要，恢复时可复用已完成的回放，未完成时仍用原模型续采。要求每轮立即使用刚训练出的模型时关闭此开关。
- 策略网络和 NNUE 的训练支持单机 PyTorch DataParallel。全局批次 `--batch` 会拆给各卡，预测汇总后计算损失。主卡保存优化器、权重和检查点，可在单卡上继续训练。多卡有复制和通信开销，建议先对比每轮耗时。同卡重叠会同时占用推理和训练显存，显存紧张时先关闭并行采样，再减小训练批量。
- 任务页会显示训练卡号、各卡推理局面数及下一轮采样进度。`result.json` 的 `selection` 记录本轮用于学习的选择，`actor_selection` 记录预采样时实际使用的选择。

## 如何控制训练量

| 目标 | 命令行选项及默认值 | 实际行为 |
| --- | --- | --- |
| 自博弈 | `--rounds 8 --games 32 --plies 512 --simulations 96` | 局数按轮计算。一方走一次算一个半回合。只生成棋谱默认 1 轮。可重复传 `--start "FEN"`，按局号轮换起始局面 |
| 更新量 | `--updates-per-round 0 --epochs 2` | 策略训练填正数后只计成功的优化器更新，遍历完会重新打乱继续，每遍最后一批可能较小。NNUE 按遍训练，默认 2 遍。独立策略训练默认 3 遍 |
| 经验回放 | `--replay-rounds 6 --replay-capacity 50000` | 先筛选本任务最近的轮次，再按生成顺序保留最新 N 个局面，两个限制均可设 0 取消。容量只约束参与训练的样本，不删除原始棋谱 |
| 回放预热 | `--warmup-samples 0` | 未达门槛时跳过训练、导出与评测。新任务默认按需保留更多历史轮次，仍受容量上限约束，不增加任务总轮数。用 `--no-adaptive-warmup` 严格限制回放轮数。旧任务恢复时沿用原设置 |
| 批量与打乱 | `--batch 128 --shuffle-rows 512` | 批大小按训练局面计。NNUE 默认批大小 512。策略数据先打乱对局，按整局重放至窗口再打乱局面。边界对局从头重放以保留历史特征 |
| 学习率 | `--lr 0.0005 --warmup-steps 50 --lr-decay 0.96` | 自博弈每轮预热 20 次，独立训练预热 50 次。设预热 W 次时，每轮第 i 次更新使用目标学习率乘以 min(i/W, 1)。策略训练在达到目标后的遍末乘以衰减倍率，1 表示不衰减 |
| 优化器 | `--weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --grad-clip 1` | AdamW，梯度范数上限 0 表示不裁剪。PyTorch 默认使用 2 个 CPU 线程，可调 `--train-threads` |
| 损失 | `--policy-weight 1 --value-weight 1` | 分别缩放策略交叉熵、有效结果的价值均方误差，不能同时为零。仅训练价值时需要已知结果 |
| NNUE 标注 | `--depth 4 --beta 0.85 --relabel --label-games 1300` | 训练任务默认复用已有分片。加 `--relabel` 重标并保留原划分。启用 `--use-teacher` 使用选中的 NNUE。原始棋谱可用 `--valid 0.1` 设置验证集比例 |
| 检查点 | `--save-every 500 --save-epochs 1 --keep-checkpoints 2` | 每 N 次更新或每 N 遍保存，设 0 关闭对应定时保存。训练正常完成也会写入。保留数包含最新文件，按整个任务跨轮计算 |
| 候选模型 | `--auto-prune-models --keep-models 2 --keep-model-every 10 --keep-best-model` | 仅限多轮自博弈训练。每轮完成后按本任务的保留规则永久删除过期版本，历史回放和轮次报告保留 |

每轮训练建立新的优化器和学习率计划。勾选沿用实验模型会继承上一轮训练出的网络权重。默认按正式晋级结果选择下一轮模型。中断恢复则继续原轮次的优化器、随机状态与采样位置。

### 分别管理检查点和候选模型

在「自博弈训练 → 高级设置与预设」中，「检查点」控制续训用的 `train.pt` 和分步快照。「模型保留」控制 `versions/` 内各轮候选的推理文件与训练权重。两者分别计数。

- 默认保留最近 2 个候选、轮次为 10 的倍数的候选，以及没有截断对局且评测得分最高的候选。同分取较新一轮。跳过评测时不产生最佳评测模型。预热轮次没有候选。
- 例如，32 轮训练从第 4 轮开始导出、跳过评测且没有额外保护时，默认保留第 10、20、30、31、32 轮。想仅滚动保留最近 2 个，可设 `--keep-models 2 --keep-model-every 0 --no-keep-best-model`。
- 当前选用、最近晋级、有名称或备注、被预设或未完成任务引用的版本仍受保护。需要长期保存的候选可在训练记录中命名。自动清理不会处理其他任务、导入模型、NNUE 或回收站。
- 使用 `--no-auto-prune-models` 可保留所有候选。旧任务恢复时沿用原配置，缺少自动清理设置时默认关闭。任务完成后可在[存储清理](data-management.md#存储清理)预览并确认清理。

## 搜索与评测

在「自博弈训练」或「策略与价值」中勾选「跳过评测」，或在上例中追加 `--skip-eval`。这会跳过战术测试和配对对局，关闭自动晋级。每轮仍保存并校验候选模型，训练记录会显示「跳过评测」。多轮训练建议保持「下轮使用上一轮实验模型」开启，否则会沿用原基准。保留默认设置或使用 `--no-skip-eval` 可正常评测。`--no-auto-promote` 单独使用时仍会评测。

- **并行和推理**　`--threads 8 --active 2 --workers-per-tree 0`。每树线程为 0 时按搜索线程总数除以并发局数向下取整。并发局数不能超过每轮局数，总分配不能超过搜索线程数。`--write-queue 4` 按局计。`--inference-batch 4 --batch-us 0 --queue-size 64` 控制 ONNX 推理批上限、等待微秒和请求队列。手动设批上限为 0 时启用自动模式，批大小为线程数与 8 中的较小值，评测还限制在单方评测线程数以内。融合模式下的无权重引导阶段不使用策略网络推理。
- **MCTS**　`--cpuct 1.5 --tree-mb 128 --virtual-visits --virtual-loss 1`。内存按树计。自博弈探索使用 `--noise 0.25 --alpha 0.3 --temperature 1 --temperature-plies 20`。评测不加噪声。`--seed 42` 是基础种子，任务 ID、轮次、局号及并行调度也会影响结果。
- **B 战术叶搜索**　`--ab-nodes 100000 --leaf-nodes 512 --leaf-depth 2 --leaf-mix 0.35 --disagreement 0.35`。可分别关闭被将、吃子或升变、将军机会和估值分歧触发器，使用 `--no-on-check`、`--no-on-capture`、`--no-on-threat`、`--no-on-disagreement`。
- **Alpha-Beta**　默认开启置换表、排序、PVS、静态搜索和 LMR。用 `--no-tt`、`--no-ordering`、`--no-pvs`、`--no-quiescence`、`--no-lmr` 单独关闭。可调 `--tt-entries 65536 --q-depth 8 --lmr-depth 3 --lmr-after 3 --lmr-reduction 1`。置换表条目按搜索线程计。教师、叶搜索和复核共用这些选项。
- **D 根节点复核**　自博弈支持 B 和纯 PUCT，均不做 D 复核。融合模式评测双方默认使用 B，可通过 `--eval-verify` 同时开启 D。细项为 `--verify-depth 4 --verify-top 3 --verify-reserve 0.25 --verify-margin 0.25`。
- **评测与晋级**　`--pairs 1 --eval-ms 150 --eval-plies 512 --eval-threads 1 --eval-simulations 64 --tactical-simulations 96`。前两项分别为开局对数和每步毫秒。正式晋级要求无截断、战术成绩无退步、至少 `--min-pairs 100` 对且置信下界超过 `--min-score 0.5`。可提高门槛或通过 `--no-auto-promote` 关闭自动晋级。

## 核对与恢复

命令行运行 `python -m chessalpha.training.league --help` 可列出选项。[参数定义](../chessalpha/training/settings.py)同时供桌面表单、命令行与任务校验使用。[M5 运行说明](m5-validation.md)介绍数据目录与模型选择。

在 `<根目录>/<棋种>/jobs/<任务ID>/` 查看 `config.json` 和 `status.json`。各轮目录下的 `replay/generation.json` 记录实际批推理和搜索配置，`result.json` 记录回放来源、预热状态及结果。最新训练状态保存为 `train.pt`，历史快照带 `.step-…` 后缀。自动清理过的候选会在对应轮次的 `result.json` 中标记 `model_pruned`，恢复时仍会校验其余版本。桌面点「恢复任务」或在原根目录和棋种下使用 `--resume 任务ID`。
