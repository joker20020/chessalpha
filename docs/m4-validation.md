# M4　并行 PUCT 与融合搜索验收

[运行示例](../README.md) · [计划](implementation-plan.md) · [搜索规则](search.md) · [共享树协议](parallel-search.md)

## 功能范围

两个棋种共用 C++ 搜索与组批框架。Python 负责配置、PyTorch 网络、模型导出和界面通信。M4 可从已有对局执行一次对弈或自博弈选着，生成真实访问分布。多局自动推进、训练分片写入、策略价值迭代训练和训练面板属于 M5。

| 配置 | 叶评估 | 最终选着 |
|---|---|---|
| `mode=ab` | 基础评估或 NNUE | 独立 Alpha-Beta |
| `mode=puct` | 策略价值网络 | 访问冠军 |
| `mode=hybrid, profile=play` | B 选择性战术搜索 | D 复核 |
| `mode=hybrid, profile=eval` | B | 访问冠军，便于对照 |
| `mode=hybrid, profile=selfplay` | B，根先验加噪声 | 前 20 个半回合按温度抽样，随后按访问数选择。拒绝 D |

加载对应策略模型时默认使用 B+D，缺少模型时自动模式使用独立 Alpha-Beta。显式选择 PUCT 或融合搜索时，须提供策略网络或主动启用 `bootstrap=True`。引导模式使用均匀先验和静态估值。对弈关闭探索噪声。仅用随机权重或引导模式无法推断模型棋力。

## 网络与部署

[原生编码](../native/inference/features.hpp)按当前行棋方方向重建最近四帧，包括易位、升变和吃过路兵。按 [v1 编码](training.md)生成国际象棋 60×8×8 或中国象棋 66×10×9 平面。中国象棋的连续将军标志要求一方最近两次走子均将军。合法动作在当前视角编号，网络输出宽度分别为 4184、8100。`Game.policy()` 是检查平面、掩码、动作和网络输出的诊断接口。搜索内层直接处理 C++ 数组。

[PyTorch 基线](../chessalpha/training/policy.py)包含 64 通道、6 个残差块、策略和价值双头，支持带合法掩码的策略交叉熵及带有效标志的价值损失。导出动态批次 ONNX，输入 `planes`，输出 `logits` 和 `value`。自定义元数据 `chessalpha` 指定 `ca-pv-v1-chess` 或 `ca-pv-v1-xiangqi`。导出门槛为合法概率与价值最大绝对误差不超过 1e−4，通过后才原子替换。当前固定 PyTorch 2.8.0 和 opset 17，使用 TorchScript 导出器。该版本会输出后续版本切换导出器的弃用提示。

[C++ 推理](../native/inference/onnx.hpp)使用 ONNX Runtime CPU 后端。根环境安装 `policy`、`train` 或 `cuda` 组后重新构建，可将运行库放到引擎旁。也可用 `CHESSALPHA_ORT` 指定动态库。运行时首次创建策略会话时加载 ORT，模型按棋种、编码版本和文件校验值标识。源代码中包含微软 [ONNX Runtime v1.20.1 C API 头文件](https://github.com/microsoft/onnxruntime/blob/v1.20.1/include/onnxruntime/core/session/onnxruntime_c_api.h)与 [MIT 许可证](../native/third_party/onnxruntime/LICENSE)，测试时加载 1.23.2 动态库。

## 搜索与样本

```python
from chessalpha.bindings import Runtime

with Runtime(threads=8, policies={"chess": "runs/chess.onnx"}, batch_size=4) as runtime:
    with runtime.game("chess", moves=["e2e4"]) as game:
        with game.search(
            mode="hybrid", profile="play",
            limits={"simulations": 256, "time_ms": 1500, "ab_nodes": 100000, "tree_mb": 128},
            parallel={"workers_per_tree": 4, "virtual_loss": 1.0},
            fusion={
                "leaf": {"strategy": "tactical_leaf", "depth": 2, "nodes": 512, "mix": 0.35},
                "final": {"strategy": "root_verify", "top_k": 3, "reserve": 0.25, "margin": 0.25},
            },
        ) as job:
            job.wait()
            result = job.poll()
            print(result["bestmove"], result["simulations"], result["d_reason"])
```

- [扩展接口](../native/search/fusion.hpp)按 `prior`、`tree`、`leaf`、`coordinator`、`final` 分派。A、C、E、F 的策略标识仅预留，提交时返回字段路径。自博弈可省略 `fusion` 使用默认配置。
- [调度器](../native/runtime/scheduler.hpp)向每个运行任务分配完整工作配额。要跨局组批，可在同一 Runtime 并发提交多项搜索，设置每局线程数，使总和不超过运行时线程数。已获配额的任务运行至本步结束。等待队列按提交顺序调度。
- [共享树](../native/search/tree.hpp)按路径存节点，根展开不计模拟。预算票和预占分开记录。先获回传准入的路径完成回传，其他中止路径只撤销预占。冻结前检查全树令牌、在途数及真实访问总和。`tree_mb` 限制树的节点及边数据，不含线程私有 TT、模型和分配器开销。
- [推理服务](../native/inference/batcher.hpp)按模型实例隔离有界队列。请求持有自己的输入和完成通知，推理线程不接触树节点。默认队列容量 64，最大批量为运行时线程数与 8 中较小者，组批等待上限 500 微秒。可设置 `queue_size`、`batch_size`、`batch_us`。停止搜索可提前放弃结果，已进入 ORT 的批次在服务内完成。
- [B 与 D](../native/search/hybrid.hpp)共用 AB 配额，静态节点也计入。B 每叶只使用最后完整深度的评分，无完整层则使用原价值。D 在冻结后按真实访问选择最多三个候选，整轮完成才更新共同深度。挑战者最近两轮均达到领先阈值才改选。分值与主变化取自最终候选，`visits` 不受 D 影响。
- `simulations` 是完成数，`in_flight` 是未结算票数，`effective_batch` 是请求所处批量的平均值，`cross_game` 计跨根组批请求数。`nodes` 记录 AB 总节点，`qnodes` 是其中的静态节点。`b_rate`、`b_reasons`、`b_skipped` 记录触发比例、原因和未采用次数。`champion`、`reviews`、`d_depth`、`d_reason` 记录复核前冠军、完整轮次、共同深度及决策原因。
- 自博弈结果只有在任务成功、`sample_valid=true` 时可用。策略目标为 `visits[].pi`，由真实访问数除以完成模拟数得到。零访问、残余预占、展开未完成、取消及复核过的结果不可用于自博弈训练。超时且零访问时，仅对弈可返回合法兜底着法。

## 实测

Windows x64、GCC 15.2、Python 3.11.3、PyTorch 2.8.0+cu126、RTX 4060 Laptop。根目录与桌面端分别使用自己的 uv 虚拟环境。Debug 和 Release 均通过原生规则测试、MCTS 并发测试与 51 项 Python 测试。另连续运行 Release 版原生 MCTS 测试 10 次，全部通过。

| 检查 | 结果 |
|---|---|
| 网络基线 | 两棋种分别在 CPU、CUDA 做反向传播与参数更新。种子 42 随机基线各对照 6 个局面，PyTorch 与 C++ 最大误差均为 1.49×10⁻⁸。错误棋种拒载，替换模型文件不改变已创建的会话 |
| 串行对照 | 单线程 80 次模拟与独立 Python 参考逐边核对 N、W、价值和首选。另测真实终局符号、空合法集及全部 88 个升变编号 |
| 预算竞争 | 1、2、4、8 线程分别运行 1、3、257 次模拟，两棋种共 24 组。完成数与访问和均等于上限，AB 不超额，在途数归零 |
| 虚损失与冲突 | N=4、W=2、I=1、L=1 得临时 Q=0.2。提交后 N=5、W=2.8，撤销保持原统计。强制 8 线程抢同一叶，7 条冲突路径退票并等待 |
| 中止、异常和旧根 | 用闩锁和故障注入检查预占、组批、队列满、设备推理、B、回传准入前后、D、非有限输出和迟到回包。已放弃的请求不能写入新根 |
| 跨局组批 | 同一模型的四个独立搜索对照单请求根分布与价值。固定输出后端另测同批失败及可取消等待 |
| 复核与自博弈 | 两层稳定领先、只领先一次、深度不齐、单候选均符合决策规则。关闭 D 对照验证原始 N、W 不变。自博弈拒绝 D 和无效样本 |
| 桌面及 CLI | 不安装 torch、onnx、onnxruntime Python 包的桌面环境通过无模型与双模型 WebView2 回归。实测四线程双棋种 CLI 各执行对弈、自博弈 128 次模拟，访问守恒，自博弈 D 节点为零 |

对照局面均为功能测试。有限模拟下，纯 PUCT 的访问冠军可能不同于已发现的一步杀着。测试分别检查终局边价值和访问冠军规则，不把小样本结果解释为棋力提升。

### 复现

先按 README 构建两个环境并准备示例权重。运行以下命令，桌面回归可分别在未设模型路径和设置模型路径后执行。

```powershell
uv run --locked --group cuda python -m chessalpha.build --test
uv run --locked --group cuda python -m unittest discover -v
uv run --locked --group cuda python -m chessalpha.build --debug --test
$env:CHESSALPHA_DEBUG = "1"
uv run --locked --group cuda python -m unittest discover -v
Remove-Item Env:CHESSALPHA_DEBUG
npm.cmd --prefix desktop test
```

详见[原生并发用例](../tests/native/mcts.cpp)、[跨端及搜索用例](../tests/test_mcts.py)和[桌面回归](../desktop/test_desktop.py)。
