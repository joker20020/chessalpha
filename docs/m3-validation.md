# M3　NNUE 使用与验收

[构建和命令行示例](../README.md) · [实现计划](implementation-plan.md) · [训练规范](training.md) · [原生接口](../native/include/chessalpha.h)

## 从棋谱生成样本

`python -m chessalpha.training prepare` 支持 JSON 单局、JSON 数组、每行一局的 JSONL，以及桌面端的 SQLite 文件（.db 或 .sqlite3）。文本文件应只包含指定棋种。SQLite 按棋种筛选，以只读事务获取一致快照。对含分支的桌面棋谱，仅提取从根到保存时游标的路径。支持的普通记录示例如下。

```json
{"variant":"chess","start":"startpos","moves":["f2f3","e7e5","g2g4","d8h4"],"result":"0-1"}
```

`start` 可填六段 FEN，省略时用开局。可省略 `moves` 来标注单个局面。`result` 为先手视角的 `1-0`、`0-1`、`1/2-1/2` 或 `*`，缺省未知。重放到终局时以原生裁定核对结果，拒绝非法着法、终局后继续走棋和冲突结果。未到终局的记录可提供认输等外部结果。

- `--depth` 默认 3。C++ 对每个非终局局面运行指定深度的 Alpha-Beta，包括截断棋谱最后的局面。标注复用原生搜索线程池，按局提交，取消或失败时不收录部分结果。默认使用基础评估，`--teacher` 指定冻结权重。
- `--depth 0` 只用结果，跳过无标签记录。双方视角和混合目标由 C++ 计算。国际象棋尺度 400，中国象棋 600。两类标签都存在时默认教师占 70%，用训练参数 `--beta` 调节。只有一类标签时使用全部有效信号。
- 单个分片内按棋种、规范 FEN、完整路径去重，按种子打乱整局 ID 后切分。`--valid` 默认为 0.1。有至少两局且比例大于零时，双方各至少分配一局。验证集移除与训练集相同的双视角输入，含共有开局和转置局面。若没有剩余验证样本，`valid_loss` 显示 `null`。不同来源应先合并再切分。
- 样本准备阶段在内存中保存对局路径和训练输入指纹，训练时按分片读取。超大棋库需按内存容量规划。M3 训练命令每次接受一个分片。

## 文件及恢复

[写入器](../chessalpha/training/data.py)使用同目录临时文件和原子替换。[原生读取器](../native/pipeline/dataset.hpp)核对版本、棋种、规则、索引、长度及 CRC，最多缓存 16 局打乱样本。张量由 Python 分配，`ctypes.CDLL` 调用期间释放 GIL，C++ 将索引与目标直接写入连续 CPU 缓冲区。末批可不足一批。

| 产物 | 格式 |
|---|---|
| `.cashard` | 小端 `<8sII` 为 CADATA1 加零、头长度和头 CRC32。JSON 头含版本、分片 ID、规则、教师、深度、线程数、种子、正文长度、分组和逐局索引。每条正文为 uint32 长度和带独立 CRC32 的 JSON 记录，偏移相对正文起点 |
| `.pt` | PyTorch 参数、AdamW 状态、随机数状态、分片 SHA-256、训练配置、已完成轮数、优化步数、轮内游标和累计指标。使用 `weights_only=True` 加载 |
| `.nnue` | CA-NNUE v1。小端 `<8s12I` 为 CA-NNUE 加零、版本、端序标记、棋种、特征版本、输入数、累加器宽、隐藏宽、激活、类型、分值单位、负载字节数和 CRC32。校验覆盖前 11 个整数和全部 FP32 负载 |

[训练器](../chessalpha/training/nnue.py)默认每轮保存，`--save-epochs N` 改变间隔，结束时总会保存。可用 `--save-every N` 在轮内保存。`--resume` 的 `--epochs` 指总轮数，需保持棋种、分片、种子、批大小、学习率与混合系数一致。C++ 以相同种子重放至已消费行数，恢复时间随本轮已读行数增长。

导出将分值尺度折入最后一层，先由 [C++ 加载器](../native/inference/nnue.hpp)核验，再用特殊局面与随机走退对照 PyTorch。分值偏差超过 0.1 分或累加器任一元素偏差超过 0.001 时拒绝覆盖已有文件。运行时按棋种持有不可变权重，搜索与标注的报告携带模型 ID。置换表按搜索任务和工作线程独立分配，模型切换需创建新运行时。桌面端重启后读取新路径。当前仅支持自有 v1 权重。

## 验收结果

Windows x64、GCC 15.2、Python 3.11.3、PyTorch 2.8.0+cu126、RTX 4060 Laptop。采用 [国际象棋](../examples/chess.jsonl) 和 [中国象棋](../examples/xiangqi.jsonl) 各六个局面，双线程基础教师搜索深度 2，种子 42，学习率 0.003，整批训练 80 轮，不划验证集。误差单位为引擎分，国际象棋一兵约 100 分。

| 棋种 | 设备 | 首轮损失 | 第 80 轮损失 | 检查局面数 | PyTorch 与 C++ 最大偏差 | 增量与全量最大偏差 |
|---|---|---:|---:|---:|---:|---:|
| 国际象棋 | CPU | 0.798252 | 0.010109 | 936 | 0.000229 | 0.000103 |
| 国际象棋 | CUDA | 0.798252 | 0.010109 | 936 | 0.000214 | 0.000130 |
| 中国象棋 | CPU | 0.714852 | 0.026964 | 815 | 0.000275 | 0.000168 |
| 中国象棋 | CUDA | 0.714852 | 0.026964 | 815 | 0.000275 | 0.000191 |

检查局面包括随机走子至终局或最多 512 个半回合、全部撤销、双侧易位、吃子升变、吃过路兵、炮吃子及将帅跨桶。累加器逐元素最大误差小于 0.000001。小样本过拟合只验证训练机制，不能据此评价泛化或棋力。

### 回归项目

- Debug 和 Release 各通过原生规则测试及 44 项 Python 测试。原生随机走退覆盖国际象棋 3766 手、中国象棋 3950 手。无训练依赖时自动跳过依赖 PyTorch 的测试。
- [M3 自动化用例](../tests/test_nnue.py)检查整局去重、开局泄漏、结果方向、教师混合、分支和数据库重放、错误张量、尾批、游标与损坏分片。两个棋种均在轮内模拟中断，CPU 续训参数逐项等于连续训练。CUDA 另测断点续训与部署。
- 分别破坏魔数、版本、棋种、特征、维度、校验和、长度与浮点数，确认拒载。模拟导出误差超限，确认旧权重不变。相同路径替换正负常量模型后，交替使用新旧运行时做搜索和教师标注，验证无跨版本评分复用。
- 两个棋种分别从 CUDA 第 40 轮恢复到第 80 轮，导出权重并用四线程重新标注。无 PyTorch 的桌面虚拟环境在基础评估与 NNUE 两种配置下通过 [Serpens + WebView2 回归](../desktop/test_desktop.py)，覆盖 AI 落子、棋谱保存重放、分析、刷新、取消和关窗。

### 复现

按 README 准备桌面端和模型后，在仓库根目录执行。以下为 CUDA 环境，可替换成 `--group train` 运行 CPU 测试。

```powershell
uv run --locked --group cuda python -m chessalpha.build --test
uv run --locked --group cuda python -m unittest discover -v
uv run --locked --group cuda python -m chessalpha.build --debug --test
$env:CHESSALPHA_DEBUG = "1"
uv run --locked --group cuda python -m unittest discover -v
Remove-Item Env:CHESSALPHA_DEBUG
npm.cmd --prefix desktop test
$env:CHESSALPHA_CHESS_NNUE = (Resolve-Path runs/chess.nnue).Path
$env:CHESSALPHA_XIANGQI_NNUE = (Resolve-Path runs/xiangqi.nnue).Path
npm.cmd --prefix desktop test
```
