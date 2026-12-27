# M2 验收记录

[运行说明](../README.md) · [实现计划](implementation-plan.md) · [当前 C ABI](../native/include/chessalpha.h)

## 验证范围

在 Windows x64、GCC 15.2、Python 3.11.3、uv 0.10.2、Node.js 24 和 Serpens 0.5.1 上验证。Debug 与 Release 均通过原生测试和 32 项 Python 测试。WebView2 桌面回归使用 Release 库及独立临时数据库。

| 计划 | 实现 | 检查 |
|---|---|---|
| 2.1 | [估值与搜索](../native/search/alpha_beta.hpp) | 两棋种起始局面和残局对照三层全枚举，验证完整窗口、上下界、将杀分与主变化。另用开启静态搜索的串行基线对照并行结果 |
| 2.2 | [调度器](../native/runtime/scheduler.hpp)、[绑定](../chessalpha/bindings/__init__.py) | 复制带历史的局面，原局撤销或关闭不影响已提交任务。测试等待超时、排队和运行中取消、节点限额、重复取消及销毁顺序 |
| 2.3 | 固定线程池与根候选并行 | 同一深度关闭 LMR，按原始根着法序破平。四档线程的评估及首选一致 |
| 2.4 | [Serpens 宿主](../desktop/src-serpens/app.py)和 [Vue 界面](../desktop/src/App.vue) | 真实 WebView2 内检查权限拒绝、双棋盘、翻转、设置、AI 回应、停止搜索、主变化及落子 |
| 2.5 | [对局服务](../chessalpha/app/studio.py)和 [SQLite 棋谱](../chessalpha/app/records.py) | 中国象棋从残局走至困毙，国际象棋从标准开局走至将死。验证保存重放、分支、导入失败原子性、分析配置、数据库重开、版本冲突、撤销切换、刷新和关窗取消 |

### 复现命令

先按 README 安装两套 uv 环境与 npm 依赖。重新编译前需关闭占用同一 DLL 的应用。

```powershell
uv run --locked python -m chessalpha.build --debug --test
$env:CHESSALPHA_DEBUG = '1'
uv run --locked python -m unittest discover -v
$env:CHESSALPHA_DEBUG = '0'
uv run --locked python -m chessalpha.build --test
uv run --locked python -m unittest discover -v
uv run --locked python -m tests.benchmark_m2
npm.cmd --prefix desktop test
```

## 固定深度并行基准

用[本地脚本](../tests/benchmark_m2.py)在每个棋种初始局面预热，每组重复三次，取节点数、耗时各自的中位数。开启排序、TT、PVS 和静态搜索，关闭 LMR，不限时间与节点。时间包含本次搜索分配线程私有表的开销，不含创建运行时和等待队列。节点含静态搜索，不计根分发本身。

| 棋种与深度 | 线程 | 着法 | 分值 | 节点数 | 节点倍率 | 耗时 ms | 加速比 |
|---|---:|---|---:|---:|---:|---:|---:|
| 国际象棋 5 | 1 | g1f3 | 16 | 55,000 | 1.00 | 128 | 1.00 |
| 国际象棋 5 | 2 | g1f3 | 16 | 60,227 | 1.10 | 58 | 2.21 |
| 国际象棋 5 | 4 | g1f3 | 16 | 60,308 | 1.10 | 35 | 3.66 |
| 国际象棋 5 | 8 | g1f3 | 16 | 65,074 | 1.18 | 32 | 4.00 |
| 中国象棋 4 | 1 | b0c2 | 0 | 154,788 | 1.00 | 336 | 1.00 |
| 中国象棋 4 | 2 | b0c2 | 0 | 173,729 | 1.12 | 199 | 1.69 |
| 中国象棋 4 | 4 | b0c2 | 0 | 185,056 | 1.20 | 121 | 2.78 |
| 中国象棋 4 | 8 | b0c2 | 0 | 201,404 | 1.30 | 84 | 4.00 |

每个工作线程的 TT、杀手与历史表独立，任务分配顺序不同会改变内部排序和节点数。当前数据只反映这台机器和两个起始局面，实际耗时随系统负载波动。

## LMR 战术回归

单线程分别开启和关闭 LMR。两组均命中四题。表中减深次数只统计开启时执行的试探。第一题没有实际减深，不能据此推断 LMR 对任意局面均保持最优着法。

| 局面 | 深度 | 两组首选 | 分值 | 关闭时节点 | 开启时节点 | 减深次数 |
|---|---:|---|---:|---:|---:|---:|
| 国际象棋一步杀 | 6 | g6g7 | 31999 | 31,516 | 31,516 | 0 |
| 国际象棋车吃后 | 6 | d1d4 | 525 | 72,773 | 34,921 | 1,443 |
| 中国象棋一步杀 | 5 | a6e6 | 31999 | 83,559 | 83,520 | 1 |
| 中国象棋炮打车 | 5 | a2a7 | 251 | 16,584 | 16,542 | 40 |

## 接口及边界

- ABI 2 新增 `ca_job_submit / poll / wait / cancel / destroy`。配置 JSON 仍用 schema 1。运行时 `threads` 为 1–32，任务的线程数不得超过池上限。同一运行时按队列依次处理搜索，每个搜索内部并行。桌面端池上限 8，默认使用 4 线程。
- Python 通过 `game.search(depth=5, threads=4, time_ms=1500, nodes=0)` 提交任务。时间、节点为 0 表示不限制对应维度。可单独传布尔参数 `tt`、`ordering`、`pvs`、`lmr`、`quiescence`。深度 0 的非终局结果是尚无完整迭代时的合法备选。取消时不自动落子。
- 桌面侧按局面版本与任务标识检查落子，按事件序号丢弃旧快照。刷新保留进程内棋谱并取消旧搜索，关闭前需手动保存。SQLite 保留分支、游标、规则、搜索参数和节点分析。交换 JSON 仅含复盘所需信息，导入限制 2,000 手，仍受 Serpens 单条 IPC 消息大小约束。
- M2 使用子力及位置启发评估。策略网络、NNUE、强化学习和独立安装包不在本次验收范围内。
