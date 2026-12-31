# 用自己的棋谱训练和练残局

## 第一次训练

1. 从顶部打开「训练与模型」，在右侧选中国象棋或国际象棋。第一次用「局面评估」，训练 NNUE。
2. 在「选择训练数据」中直接选用已有数据集，核对下方的局数和样本数。如需新文件，点「导入新数据」，设置棋谱导入范围，再点击虚线区域选择文件或将文件拖入其中。大棋谱可先试「前 128 局」。导入成功后会自动选中该数据集，展开「导入详情」可查看重复和跳过原因。点击「返回已有数据」可保留原选择。
3. 保留「自动选择」和 1 遍，点「开始训练」。可以关闭面板继续下棋，重新打开查看进度。退出应用会停止任务，中断后可恢复最近的任务。上传阶段请保持面板打开。
4. 训练完成会自动导出和校验。点第 3 区对应模型的「选用」，再点「新开一局」。当前棋盘会被替换，重要对局请先保存。要换回旧版，在对应版本旁点「选用」。
5. 想让 AI 学棋手如何落子，改选「策略与价值」并选同一数据集。训练出的策略模型与 NNUE 可以同时选用。搜索方式为「自动」时，加载策略后使用 B+D。

| 目标 | 数据 | 模型如何学习 |
|---|---|---|
| 局面评估 | 已导入棋谱、应用内已保存对局或已标注分片 | 有结果的棋谱默认学习胜负。可指定教师模型和搜索深度，学习各局面的 Alpha-Beta 评分 |
| NNUE 自博弈 | 基础评估或当前棋种的 NNUE | 保存逐局着法、搜索分和实战结果，生成可直接训练的 NNUE 分片 |
| 策略与价值 | 实战棋谱或最近一批自博弈 | 实战棋谱用实际着法的独热标签，结果未知时屏蔽价值损失。自博弈按真实访问比例训练 |
| 只生成棋谱 | 可无模型，首次需勾选允许从零启动 | AI 自己下棋，使用 B 融合搜索并记录访问数 |
| 自博弈训练 | 可无外部棋谱 | [M5 闭环](m5-validation.md)自动生成、训练、导出、评测。小规模候选需要手动选用 |

## 在数据集页生成 NNUE 样本

进入「数据管理 → 数据集」并选择棋种。以下两种任务都会新增一份独立的 `.cashard`，保留原数据和默认对战模型。生成后可以点击「训练 NNUE」带入新数据集，核对参数后再开始训练。打开数据集详情还可以按局复盘。

1. **NNUE 自博弈**。选择双方共用的 NNUE 或基础评估，设置深度、并行线程、局数、每局步数、验证集比例和随机种子。也可以从「训练与模型 → 局面评估 → NNUE 自博弈」进入。展开「开局多样性与起始局面」可填写多行 FEN，按局轮换。默认前 12 步从前 5 个候选中随机选取分差不超过 60 的走法，遇到已搜出的杀棋或采样结束后走最佳着法。每方走一次计一步。关闭开局采样且仅提供一个起点时，重复对局可能只保留一局。
2. **生成教师评分**。选择已有棋谱或 NNUE 分片，再选择基础评估或任意可用的同棋种 NNUE。也可从数据集详情进入，自动带入该数据集。默认深度 4、最多 1,300 局，局数填 0 处理全部。已有分片沿用原来的整局划分，普通棋谱可设置验证集比例和随机种子。教师分占比在训练时调整，同一份评分可供多次训练使用。

自博弈保留每个局面搜索得到的最佳分，包括因步数上限截断时的最后一个非终局。截断局保留未知结果，训练只使用教师分。生成时按整局去重，并从验证集中排除与训练集重复的局面。后台可停止、恢复，已写入的整局会复用。详见[命令行用法](training-parameters.md#nnue-教师标注与全量入口)。

## 支持的文件

- 国际象棋支持标准 PGN 的 SAN 主线，含易位、吃过路兵、升变和消歧。跳过评论、变化与 NAG。中国象棋支持 ICCS 坐标 PGN / PGNS，例如 `1. H2-E2 B9-C7`。支持 PGN 的 `.pgn.zst`、`.pgn.bz2`、`.pgn.gz` 压缩形式。请先将中文纵线记谱、XQF 等转换为 ICCS。
- `.jsonl` 每行一局，`.json` 可为单局或数组。使用 `variant`、`moves`、可选的 `start` 和 `result`。着法用引擎坐标。带分支的应用棋谱沿保存的光标读取。结果可以是 `1-0`、`0-1`、`1/2-1/2` 或 `*`。
- `.sqlite3`、`.db` 使用本项目棋谱表结构。导入外部副本前请先关闭写入该库的应用。当前应用自己的对局可直接选「本地已保存棋谱」。
- `.cashard` 为已标注 NNUE 分片，导入时检查训练集与验证集，保留原切分，始终完整导入，限 NNUE 使用。可直接训练，也可通过[重新生成教师评分](training-parameters.md#nnue-教师标注与全量入口)选择部分或全部棋局做深度标注。
- 文件选择器单次接收一个不超过 1 GiB 的文件。导入按局核对走法、结果和重复记录。当前休闲规则在三次重复、无进展等情形可比比赛记录更早判终局，继续行棋的该局会被跳过。跳过不等于原始比赛存在违规。
- 文件经分块传输到训练目录。导入的本地数据集默认放在 `runs/league/<棋种>/datasets/<ID>/`。导入进程会保留上传副本以支持重试。使用下文命令生成的共享数据集在 `runs/real/catalog`。训练面板同时列出这两个位置的数据集。

```json
{"variant":"chess","moves":["f2f3","e7e5","g2g4","d8h4"],"result":"0-1"}
```

```json
{"variant":"xiangqi","moves":["h2e2","b9c7","h0g2","h9g7"],"result":"*"}
```

## 残局

「残局」有三个入口。内置题库两种棋各 4 题，按你的落子次数判断目标，允许不同的获胜着法。提示优先使用参考路线，偏离时可请求引擎分析。中国象棋将死或困毙均获胜，国际象棋困毙为和棋。

「实战残局」从已导入的棋谱中提取国际象棋至多 10 子、中国象棋至多 12 子且未被将军的局面。每局最多提取一个，每个数据集最多展示 100 个。你执先行方，AI 陪练。实战局面不保证必胜。「自定义」可粘贴完整六字段 FEN，校验后预览。FEN 不包含更早的重复局面历史。此功能不依赖外部残局库，也不提供完备的理论胜和负裁定。

## 数据来源与重现

本地下载了 [Lichess 开放数据库](https://database.lichess.org/) 2013 年 1 月标准等级分对局（CC0）和 [CGLemon 整理的世界象棋联合会棋谱](https://github.com/CGLemon/chinese-chess-PGN)（[WXF 下载目录](https://drive.google.com/drive/folders/1NScafJyq3qVG7HO77U_4rVQJxbyRKe0O)）。后者未见明确的再分发许可。本次只在本机使用，第三方棋谱、模型及其衍生数据均未加入 Git。

从新克隆的仓库开始时，先按照 [README](../README.md) 构建 ABI 7 和训练环境，将文件保存到 `runs/real` 下。以下命令可生成在训练和残局界面可选的数据集。这里使用 CUDA 组，CPU 环境换成 `train`。

```powershell
New-Item -ItemType Directory -Force runs/real
Invoke-WebRequest 'https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst' -OutFile runs/real/lichess.pgn.zst
Invoke-WebRequest 'https://drive.usercontent.google.com/download?id=1XYJ2mdUj23ARZ7JJd3C0UyW4KZW5aoZP&export=download&confirm=t' -OutFile runs/real/WXF-41743games.pgns
uv run --locked --group cuda python -m chessalpha.training.corpus chess runs/real/lichess.pgn.zst --limit 128 --name "Lichess · 128 局入门"
uv run --locked --group cuda python -m chessalpha.training.corpus xiangqi runs/real/WXF-41743games.pgns --limit 128 --name "WXF · 128 局入门"
```

省略 `--limit` 导入全量。每次导入创建新 ID，同次导入内去重。CLI 可传 `--dataset` 复用返回的 ID。用 `--kind nnue --depth 0` 进行纯胜负训练，或 `--kind policy` 进行模仿训练。命令示例中的变量取导入结果的 `id`。

```powershell
uv run --locked --group cuda python -m chessalpha.training.league --variant chess --dataset $id --kind nnue --depth 0 --epochs 1 --batch 128 --device cpu
uv run --locked --group cuda python -m chessalpha.training.league --variant chess --dataset $id --kind policy --epochs 1 --batch 128 --device cuda --amp --eval-plies 8 --eval-ms 25
```

## 本机实测

| 数据源 | 原始局数 | 去重剔除 | 校验跳过 | 有效局数 | 逐步样本 |
|---|---:|---:|---:|---:|---:|
| Lichess | 121,332 | 611 | 1,916 | 118,805 | 7,941,667 |
| WXF | 41,743 | 334 | 3,754 | 37,655 | 3,083,667 |

两份完整数据集都通过文件摘要校验和 C++ 随机读取 256 行测试。分别取前 128 局有效棋谱、批大小 128、训练 1 遍。NNUE 使用 CPU、纯胜负、按整局划分训练和验证集。策略价值网络使用 RTX 4060 Laptop GPU 和混合精度，短评测仅验证对弈通路。

| 棋种 | 实战着法 | NNUE 训练 / 验证损失 | 策略价值训练损失 | 两个模型同时加载后的残局 B+D 合法落子 |
|---|---:|---:|---:|---|
| 国际象棋 | 8,070 | 0.8718 / 0.8645 | 3.9721 | g5g6 |
| 中国象棋 | 11,177 | 0.4125 / 0.7450 | 3.5992 | e3d5 |

上述实验验证了数据和训练管线，未进行全量训练或正式棋力评估。WebView2 另通过文件输入控件分块导入真实 PGN 并训练，核对选用版本后的搜索模型 ID。双棋种残局已测试提示、过关、重试、换题、实战来源和自定义 FEN。

## 围棋棋谱预训练

在「训练与模型」选择「围棋 → 棋谱预训练」，选择 JGDB 数据集。也可从「数据管理 → 围棋 → 数据集」查看棋谱。每遍最多局数设为 0 使用全部训练局，填正数则每遍随机抽取相应局数，最多取完整训练集。建议先用 1 局检查设备。点击「暂停训练」等待保存完成，再点「恢复任务」。恢复时会校验数据集，沿用该遍已抽取的棋局顺序和批次顺序。只需重新编码当前组的棋谱，已完成的更新会跳过。详见[检查点与恢复](training-parameters.md#围棋与五子棋的自博弈)。

数据来自 [Joe’s Go Database](https://www.pjreddie.com/projects/jgdb/)。发布者将数据集列为公有领域，并说明原始处理可能引入错误。原包含 535,721 个 SGF 文件。以下子集仅根据棋谱段位标签筛选，未独立核实棋手身份。

- 19 路、贴 7.5 目、无让子，双方段位均标为 1p 至 9p。保留认输或明确半目制分差的胜负，去掉末尾停手，避免学习发布者补入的停手。保留 80 至 500 手。
- 按本项目围棋规则逐手复盘。对前 80 手做旋转、镜像规范化，以同一开局序列为一组，只留一局。保留原始分组，跨集重复时依次优先测试集、验证集、训练集。此规则也可能合并 80 手之后才分歧的对局。
- 从符合贴目初筛的 40,120 局中排除 11,290 局不符合筛选条件的记录、4 局无法合法复盘的记录及 11,637 局重复记录。训练集 16,150 局共 3,468,465 手，验证集 503 局，测试集 536 局。
- 只读取训练集。用落子前的合法动作监督策略头，以原谱胜负按行棋方视角监督局面和实走着法的胜和负，剩余步数取到保留棋谱末尾的手数。原谱缺少完整计分规则，胜负沿用原谱。训练完成后可选择本地策略权重继续 PUCT、Gumbel AlphaZero 或 RGSC 自博弈。

在仓库根目录执行以下命令可重新准备数据。下载和处理产物保存在本地的 `runs/` 下。转换器只接受对应版本的压缩包，会核对 SHA-256。已有数据集时校验后复用。

```bash
mkdir -p runs/league/go/pretrain/jgdb
curl -fL https://data.pjreddie.com/files/jgdb.tar.gz -o runs/league/go/pretrain/jgdb/jgdb.tar.gz
uv run python -m chessalpha.training.jgdb runs/league/go/pretrain/jgdb/jgdb.tar.gz
```

预处理结果在 `runs/league/go/datasets/ff7bf9321a3dfc27bac842d7a2643f9e/`。其中 `games.jsonl` 保存棋谱，`manifest.json` 保存索引、划分和来源，`summary.json` 保存统计与校验值。使用自定义 `CHESSALPHA_DATA` 的桌面环境可给转换器追加 `--root "$CHESSALPHA_DATA/training"`。
