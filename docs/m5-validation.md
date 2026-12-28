# M5 自博弈、训练和版本管理

[实现计划](implementation-plan.md) · [模型与样本格式](training.md) · [桌面端入口](../README.md)

## 使用

在仓库根目录执行。以下命令使用 CUDA 12.6 版 PyTorch，同时可以运行 CPU 训练。仅使用 CPU 时把 `--group cuda` 改为 `--group train`，把 `--device cuda --amp` 改为 `--device cpu`。

```powershell
uv sync --locked --group cuda
uv run --locked --group cuda python -m chessalpha.build --test
uv sync --project desktop/src-serpens --locked
npm.cmd --prefix desktop ci
npm.cmd --prefix desktop run dev
```

保留两套 uv 环境。桌面进程从 `desktop/src-serpens/.venv` 加载 Serpens 和可编辑的主项目。它通过 ctypes 直接调用 ABI 5 引擎和构建时放在引擎旁的 ONNX Runtime。训练时，宿主用根目录 `.venv` 的解释器启动子进程，也可通过 `CHESSALPHA_TRAINER` 指定训练 Python 解释器。只开一个桌面训练任务，棋盘可继续使用。Windows 安装包和独立训练组件属于 M6。

顶部「训练与模型」面板中选定棋种后可执行以下操作。

| 操作 | 输入和结果 |
|---|---|
| 训练闭环 | 无模型时显式允许冷启动。每轮生成、训练、导出、校验和评测。勾选「下轮沿用实验候选」允许使用未晋级的上一轮候选，不改变当前发布版本 |
| 自博弈 | 只生成样本。总搜索线程数除以并发局数向下取整得到每树线程数。可指定初始策略，NNUE 使用当前选定版本 |
| 策略价值 | 从同棋种最近一次完整的自博弈批次训练。可选择初始策略权重，未选用且无当前权重时随机初始化 |
| NNUE | 用本地已保存棋谱或内置示例标注、训练并校验部署文件。空棋谱库需先保存相应棋种的对局。示例仅验证流程 |
| 停止与恢复 | 停止会取消未完成对局，在完整训练批次后保存断点。可关闭面板或重载页面，重新打开可看到后台任务。每个棋种可恢复最近的中断任务。退出应用时请求停止并等待进程，超时后强制回收 |
| 选用与取消选用 | 选用时校验文件摘要。可独立切换策略模型和 NNUE，或取消选用其中一个。现有对局继续使用原版本。选择「自动」搜索即可用策略网络进行 B+D 对弈 |

桌面端和训练 CLI 默认把训练数据存入项目根目录或 Windows 安装目录下的 `runs/league/<棋种>`。显式设置 `CHESSALPHA_DATA` 时，桌面端使用应用数据目录的 `training/<棋种>`，CLI 可用 `--root` 指向对应的 `training` 目录。环境变量指定的 M3/M4 外部权重是对弈的备用模型。训练和评测使用版本库中明确选用的模型。

## 复现两轮小规模闭环

```powershell
$common = @("--root","runs/long","--rounds","2","--bootstrap","--follow-candidate",
  "--games","3","--active","3","--threads","6","--plies","384","--simulations","4",
  "--ab-nodes","512","--batch","64","--pairs","1","--eval-ms","20","--eval-plies","8")
uv run --locked --group cuda python -m chessalpha.training.league --variant chess --device cpu @common
uv run --locked --group cuda python -m chessalpha.training.league --variant xiangqi --device cuda --amp @common
```

每次新建任务输出 32 位十六进制任务 ID。每轮版本键为 `任务ID-轮号`，与引擎按文件内容计算的模型 ID 分开保存。以下选项用于控制实验。

- `--kind generate|policy|nnue|rounds` 分别选择自博弈、策略价值、NNUE 和完整闭环。默认执行闭环。NNUE 用 `--source` 指定 SQLite 棋谱库或 JSONL，未指定时使用示例。
- `--candidate 版本键` 明确指定第一轮的策略候选，`--follow-candidate` 指定后续轮次沿用实验候选。当前默认启用，可用 `--no-follow-candidate` 改为下一轮使用正式晋级的版本或保留原基线。独立策略训练可用 `--replay 任务ID-轮号` 指定样本批次。
- `--resume 任务ID` 在同一根目录及棋种下恢复，沿用已保存配置。运行期间可通过面板停止桌面任务，CLI 可按 Ctrl+C 或在任务目录创建空的 `stop` 文件。终止时未提交的工作从上一个安全断点重做。

## 实现和恢复边界

以下描述对应 M5 初版的默认设置。可在[训练参数](training-parameters.md)中查看搜索、预热、回放和保存策略的调整方法。

1. C++ 的 [自博弈生产器](../native/pipeline/selfplay.hpp)使用固定搜索池，多局共享推理队列，每树沿用并行 PUCT 的虚访问与虚损失。冷启动为合法均匀先验加基础静态估值。根噪声 ε 为 0.25，Dirichlet α 为 0.3，前 20 个半回合温度为 1。生成只用 B，禁止 D。种子由任务与轮次标识、基础种子、局号和步号派生。固定单线程和同一任务标识可以复现。新任务 ID 和并行调度会使结果变化。
2. 有界写队列默认容纳 4 局。写入前逐步核对合法性、真实访问、在途预占、结果和行棋方视角。每局原子提交，未完成局不入库。`jobs/<任务ID>/<轮号>/replay/` 包含冻结配置、逐局 CAPV 分片和清单。恢复时独占该目录，验证已有分片后只补缺失局。损坏或配置冲突会中止。
3. [原生读取器](../native/pipeline/replay.hpp)默认混合当前和上一轮样本，按局打乱并重放，按窗口打乱局面，填充预分配的五个张量。π 为真实访问比例，价值标签 z 取当前行棋方视角。截断仍训练策略，价值有效率为未截断样本数除以全部局面数，截断率按局计算。
4. [训练器](../chessalpha/training/fit_policy.py)使用 AdamW 和按遍衰减的学习率，CPU 走 FP32，CUDA 可选 AMP。默认每 100 步、每遍结束及收到停止请求的完整批次保存 `train.pt`，包含优化器、调度器、缩放器、随机状态、清单摘要和采样游标。导出前释放训练资源，策略网络以动态批次 ONNX 部署。数值检查通过后，`versions/<版本键>/version.json` 登记部署文件、继续训练权重及 SHA-256。已登记的模型可直接恢复评测。
5. [评测器](../chessalpha/training/arena.py)使用每个棋种的将杀题做回归，并检查模型 ID 和每步合法性。以排序后的两步开局集配对，先覆盖不同首着，交换先后手，单线程等时，关闭噪声和温度。每完成一对更新 `arena.json`。截断局按半分显示并单列，阻止自动晋级。以开局对为单位重采样 4,096 次，计算 95% 区间。至少 100 对、下界严格大于 0.5、无截断且战术成绩无退步才自动晋级。提交时若基线已被手工切换，不覆盖用户选择。
6. [版本库](../chessalpha/training/registry.py)在写锁内按棋种原子更新 `current.json`，旧版本可从模型列表再次选用。训练任务的 `config.json` 固定起始基线，`status.json` 供桌面重连，`result.json` 标记轮次完成，桌面子进程日志位于任务目录的 `worker.log`。

## 验证结果

Windows x64，PyTorch 2.8.0+cu126，GeForce RTX 4060 Laptop GPU。以下为同一组长局生成实验，每轮 3 局，每步仅 4 次模拟。第二轮指标中的训练样本包含上一轮回放，表中的新增局面按当轮单独统计。

| 棋种与设备 | 轮次 | 生成策略 ID | 新增局面 | 截断局 | 训练时有效价值样本 / 总样本 | 损失 |
|---|---:|---|---:|---:|---:|---:|
| 国际象棋 CPU | 1 | bootstrap | 802 | 0 | 802 / 802 | 3.3181 |
| 国际象棋 CPU | 2 | ca-pv-v1-chess-2822678113 | 792 | 1 | 1210 / 1594 | 3.4236 |
| 中国象棋 CUDA AMP | 1 | bootstrap | 677 | 1 | 293 / 677 | 3.9535 |
| 中国象棋 CUDA AMP | 2 | ca-pv-v1-xiangqi-1634316243 | 1041 | 2 | 566 / 1718 | 3.4156 |

核对 12 个不同对局 ID 和 3,312 步。两种棋的第二轮加载 ID 都与首轮导出一致。每步访问总数等于已完成模拟数，π 归一，D 节点数和在途数均为零。真实终局包括将死和无进展和棋。另跑短局验证了整批价值标签缺失仍可训练。每轮仅评测一对，未自动晋级，无法据此判断棋力提升。

```powershell
uv run --locked --group cuda python -m chessalpha.build --test
uv run --locked --group cuda python -m unittest discover
uv run --locked --group cuda python -m chessalpha.build --debug --test
$env:CHESSALPHA_DEBUG="1"
uv run --locked --group cuda python -m unittest discover
$env:CHESSALPHA_DEBUG="0"
$env:CHESSALPHA_TEST_TRAINING="1"
npm.cmd --prefix desktop test
```

Debug 和 Release 分别通过原生规则、MCTS 测试和 59 项 Python 回归。覆盖真实双轮训练、断点恢复逐参数一致、故障注入后复用已导出的模型、重复和损坏样本拒绝、晋级条件与回滚。另在未安装 PyTorch 的桌面环境通过 9 项会话与自博弈测试。WebView2 通过 Vue 操作验证停止、恢复、页面重载、两种模型导出、选用、回滚和后台进程退出，并核对新局搜索实际返回的两个模型 ID。
