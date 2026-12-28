# ChessAlpha 架构设计

**版本 0.6 · M5 已完成 · Windows x64 优先**

已实现[双棋种规则与绑定](m1-validation.md)、[传统搜索、任务调度与桌面端](m2-validation.md)、[NNUE 训练和部署](m3-validation.md)以及[并行融合 MCTS 与策略价值推理](m4-validation.md)。[M5 自博弈训练与版本管理](m5-validation.md)已接入同一桌面端。参见[搜索算法](search.md)、[模型与训练](training.md)和 [C ABI 草案](contracts/chessalpha.h)。

## 1. 主要决策

| 问题 | 方案 | 直接影响 |
|---|---|---|
| 两个棋种怎么共用引擎 | C++20 编译两套规则模板实例，共用搜索、调度与数据管道 | 每个根任务选一次棋种，内层走法循环无需跨语言分派 |
| 桌面应用如何组织 | Python Serpens 宿主，Vue 3 + TypeScript + Vite 前端 | 通过 Serpens 命令和事件通信，前端只接触可序列化数据 |
| 融合搜索如何选着 | 对弈 B+D，先选择性战术叶搜索，再并行复核根候选。自博弈只用 B | [策略扩展接口](hybrid-options.md)保留 A、C、E、F。独立 Alpha-Beta 与纯 PUCT 保持可用 |
| 如何并行 | C++ 共享树、虚损失、跨局推理组批、根着法并行 | [并行设计](parallel-search.md)定义线程所有权、预算及中断恢复 |
| 如何解决 GIL 限制 | Python 用 `ctypes.CDLL` 提交整次任务，原生线程池执行 | 棋步生成、递归、树遍历、特征提取、采样和部署推理都留在 C++ |
| 模型怎样训练 | 两棋种各有 NNUE 与策略价值网络，用 PyTorch 在 CPU 或 CUDA 上训练 | 四套独立权重，共用训练代码和发布流程 |
| 如何复用现有引擎思路 | 自研搜索和可增量更新的 NNUE，提供评估器与格式适配接口 | 首版不承诺读取 Stockfish 或 Pikafish 官方权重 |
| Python 如何管理 | uv 管理两个开发环境。桌面宿主独立，根项目按需选择 CPU 或 CUDA 训练依赖组 | 只下棋时无需安装 PyTorch。原生编译器和推理运行库另行管理 |

## 2. 运行时结构

```mermaid
flowchart TB
    subgraph desktop["桌面应用 · Serpens"]
        UI["Vue 3 + TypeScript · WebView2"]
        HOST["Python Serpens · 命令、事件、权限"]
        APP["应用服务 · 对局版本、任务生命周期、记录"]
        UI -->|"invoke"| HOST
        HOST -->|"进度和状态事件"| UI
        HOST --> APP
        APP --> DB[("SQLite 棋谱和任务索引")]
    end
    subgraph jobs["后台作业 · 独立 Python 进程"]
        RUN["CLI / 自博弈与评测调度"]
        TRAIN["PyTorch 训练 · CPU / CUDA"]
    end
    APP -->|"启动、取消、读取进度"| RUN
    APP -->|"启动、取消、读取进度"| TRAIN
    APP --> ABI
    RUN --> ABI
    TRAIN -->|"批量读取张量"| ABI
    subgraph native["每个进程各自加载 C++ 动态库"]
        ABI["稳定 C ABI · ctypes"]
        ABI --> GAME["规则、局面、历史、编码"]
        ABI --> TASK["原生任务队列与线程池"]
        ABI --> DATA["样本解码与批处理"]
        TASK --> AB["迭代加深 / PVS / TT / LMR / 静态搜索"]
        TASK --> TREE["并行 PUCT · 虚损失"]
        TREE -->|"B · 战术叶探测"| AB
        TREE -->|"对弈 · 冻结真实访问数"| VERIFY["D · 并行根复核"]
        VERIFY --> AB
        TREE -->|"自博弈 · 按真实访问数抽样"| SAMPLE["对局与标签"]
        TREE --> PV["跨树策略价值批量推理"]
        AB --> NN["增量 NNUE / 基础评估"]
        AB --> GAME
        TREE --> GAME
        DATA --> GAME
    end
    SAMPLE --> SHARDS[("不可变样本分片")]
    SHARDS --> DATA
    TRAIN -->|"导出、校验、评测"| REG[("版本化模型目录")]
    REG --> NN
    REG --> PV
```

图中同一个动态库在各进程内独立加载。进程间只交换配置、任务事件、文件路径和版本号。指针、显存句柄和置换表均归创建它们的进程所有。

### 拟建目录与职责

| 路径 | 责任 |
|---|---|
| `native/rules/{chess,xiangqi}/` | 走法、攻击检测、特殊规则、记谱转换与终局 |
| `native/core/` | 局面历史、撤销栈、哈希、动作与特征编码 |
| `native/search/` | AB、PUCT、根并行、共享树、在途路径与真实统计 |
| `native/search/fusion/` | 任务预设、策略注册、B 战术探测、D 根复核、扩展钩子 |
| `native/runtime/` | 线程池、对局调度、工作配额、截止时间与取消传播 |
| `native/inference/` | NNUE 累加器、模型读取器、策略价值推理后端与组批 |
| `native/pipeline/` | 并行自博弈、教师标注、评测、分片与批量读取 |
| `native/api.cpp`、`native/include/` | 导出函数、参数校验、句柄与错误隔离 |
| `chessalpha/bindings/` | ctypes 类型声明、上下文管理器和异常映射 |
| `chessalpha/app/` | 对局服务、任务管理与棋谱库，供 CLI 和桌面宿主复用 |
| `desktop/src-serpens/` | Python 入口、命令注册、事件转发、权限与打包配置 |
| `desktop/src/` | Vue 棋盘、分析面板、棋谱库、训练监控和 TypeScript 命令封装 |
| `chessalpha/training/`、`chessalpha/cli.py` | PyTorch 模型、训练与恢复、导出、无人值守任务编排 |
| `tests/{native,bindings,fixtures,e2e}/` | 原生测试、跨语言契约、局面与模型金样、闭环测试 |
| `runs/<variant>/<run_id>/` | 配置、进度、分片、检查点和评测报告。排除在版本控制外 |

## 3. 双棋种核心

引擎以 `Position<Rules>` 表示当前快照，以 `History` 表示从起始局面开始的可用历史。规则实现提供 `generate_legal`、`make/unmake`、`in_check`、`adjudicate`、`encode_action`、`encode_features`。走法携带起终点、升变种类和特殊标记。撤销记录保存被吃子、原权利、计数器、哈希及累加器变更。合法性与判定由原生核心统一执行，训练、GUI 和复盘不得另写一套规则。

| 约定 | 国际象棋 chess | 中国象棋 xiangqi |
|---|---|---|
| 坐标 | a1–h8，白方在下，升变追加 q/r/b/n | a0–i9，红方在下，红方用 w 表示 |
| 重点规则 | 王车易位、吃过路兵、四种升变、被将与钉住 | 九宫、将帅照面、蹩马腿、塞象眼、炮架、过河兵 |
| 无合法着法 | 被将判负，否则和棋 | 困毙和被将无解均判负 |
| 首版对弈配置 | chess-casual-v1，三次重复或连续 100 半回合无吃子且无兵移动时自动和棋，识别常见子力不足 | xiangqi-casual-v1，三次重复时单方连续将军判该方负，其余判和，120 半回合无吃子判和 |

国际象棋计数器在吃子或兵移动时清零。先判无合法着法，再判其他终局。上表为软件的休闲对弈约定，国际象棋未覆盖全部申诉流程，中国象棋未实现完整比赛长捉裁决。规则配置需写入棋谱与样本，未来可并列增加比赛规则。自博弈达到训练步数上限单独标记截断。

局面输入支持起始 FEN 和完整坐标着法序列。FEN 单独导入缺少此前的重复历史，界面需提示。重复键包括棋种、子位、行棋方、易位权和实际可用的过路兵权。计数器、重复路径和连续将军记录由历史单独维护。搜索缓存处理见[搜索设计](search.md)。

## 4. 业务流程与并发

### 棋谱数据集与残局

[棋谱导入与训练](datasets.md)通过 Serpens 分块写入独立的上传目录。后端分配 ID，前端不提供本地路径。训练进程流式读取 PGN，调用 `ca_record_parse` 解析 SAN 和 ICCS 并逐步验证，原子发布带校验摘要的数据集。NNUE 复用标注器，策略网络使用原生 Dataset 从实战动作构造独热标签，MCTS 仍只使用真实访问比例。残局入口支持内置限步题、数据集提取和自定义 FEN。每次开始练习复用现有 Game 与搜索生命周期。

### Serpens + Vue 桌面端

按 [Serpens Vue 模板](https://github.com/joker20020/serpens/blob/main/docs/development.md)规划。前端使用 npm 锁定依赖，Python 由 uv 管理。已将仓库根目录的 Python 核心打包为本地依赖，桌面宿主按模板在 `desktop/src-serpens/` 使用独立 uv 环境，训练依赖留在根项目。发布时将原生库及其依赖作为资源显式纳入安装包，验收时在无源码目录的环境验证 DLL 加载。

**打包后的统一入口（M5–M6）**　用户从同一个桌面界面选择模型、对弈、管理训练和验证导出结果。两套开发环境不需要复制到目标机器。桌面宿主直接加载原生推理库，训练组件提供独立可启动的程序、Python 运行时和匹配的 PyTorch 依赖。安装器提供训练组件的安装选择。未安装时界面提示如何补装，已安装时无需手动切换环境、运行 uv 或使用命令行。

开发时由宿主定位根环境的训练解释器。发布后按安装清单定位训练程序和原生库，启动前检查接口版本、设备能力和模型格式。训练进程将断点、指标和已验证的部署文件写入用户数据目录。界面可将导出的模型用于新对局，正在运行的任务保留原模型。训练进程异常退出时保留上次有效模型及断点，桌面端仍可独立推理。

Vue 通过 `@serpens-app/api/core` 的 `invoke` 调用 Python 的 `@app.command`。在 `capabilities.toml` 中按窗口、来源和作用域配置权限。前端仅传递业务 ID、坐标和经校验的搜索参数。禁止暴露任意 Python 调用、原生指针和任意文件执行能力。M2 由 `studio.action` 接收带 `scope`、`action` 和 `params` 的请求。宿主以锁串行处理同一局面的读写，向当前文档发出 `studio.progress` 事件。

| 入口 | 数据与行为 |
|---|---|
| `new / snapshot / play / undo / goto` | 返回局面、合法着法和版本号。写操作携带预期版本，冲突时重新取快照 |
| `search / cancel / snapshot` | 启动立即返回任务 ID。主动取消必须传到 `ca_job_cancel`，仅停止前端等待无法终止原生任务 |
| `search.parameters / configure` | 按引擎提供参数范围和默认值。切换本局 NNUE 时重放当前分支，保留重复局面判断所需的历史 |
| `studio.progress` | 推送局面版本、序号、搜索统计和终态。AI 落子后前一位置的分析保存在对应棋谱节点 |
| `save / load / list / import` | 保存、载入、列出或校验导入棋谱树 |
| `training.start / stop / status / resume` | 宿主调度独立进程。训练面板每 600 ms 读取状态，重连后读取同一任务。关闭应用时停止并回收进程 |
| `training.select / unselect` | 只接受本地注册的模型版本，校验后切换当前清单，新局加载 |
| `training.export / open_exports` | 校验并复制单个推理文件到指定棋种的导出目录，支持打开该目录。模型导入导出均可独立于训练组件使用 |

对局页以棋盘为主，侧栏提供引擎模式、时间预算与候选着法。分析页按着法展示网络先验、MCTS 访问占比、AB 评估和最终选择，未评估的字段显示空值。训练页分开展示每小时有效样本数和对战得分，便于比较不同融合策略。

### 对局和分析

1. Vue 管理绘制和用户输入。Serpens 命令通过单一对局执行队列访问原生对局句柄，同一局的走子、撤销和搜索快照严格串行。耗时搜索在 C++ 工作线程执行。提供人机、双人、AI 对战、提示、悔棋、翻转和复盘。
2. 每次走子、悔棋、切换棋种或加载棋谱均更新对局版本号。提交搜索时 C++ 复制局面与历史快照，固定模型版本，立即返回任务句柄。
3. Python 每次等待原生任务至多 90 ms，合并统计后通过 Serpens 事件发给 Vue。页面重新加载时先订阅，再读取快照，按序号去重。只接收与当前对局版本、任务 ID 匹配的结果，落子前由对局服务再校验合法性。
4. 悔棋或切换局面时发出取消信号，后台回收任务。主线程禁止阻塞等待搜索退出。关闭应用时先停止提交，再取消、等待、释放，最后卸载运行时。

### 自博弈、训练与资源

后台任务可由 GUI 或 CLI 启动。Windows 使用独立进程启动策略，入口显式保护。作业写入进度事件文件，支持停止标记及断点恢复。Python 不逐步操控自博弈，不为单个叶节点传递张量。

- **CPU**。对弈允许多个线程在同一棵树上用虚损失协调选边。自博弈优先并行多局，每棵树也可配置多个工作线程。工作线程独占局面副本、TT、累加栈与搜索栈。只读权重按进程共享。B 在当前线程执行，D 在探索结束后复用线程池，禁止递归提交并等待同一池的子任务。
- **推理**。策略价值网络由 C++ 推理队列按模型版本、棋种和设备组批，满批或到达最大等待时间即执行。队列有上限，取消和超时必须唤醒等待者。CPU 单局允许直接推理。NNUE 直接在 CPU 内层增量评估。
- **GPU**。当前机器有 20 个逻辑处理器及约 8 GiB 显存。单卡默认交替执行自博弈与训练。交互优先低等待时间，自博弈优先每小时有效样本数。线程及组批起测值见[并行配置](parallel-search.md)。
- **内存**。总上界按共享权重 + 工作线程数 × 线程私有区 + 活跃对局数 × 每树上限 + 队列与批次缓冲 + 训练缓存估算。多线程共享一棵树时只计算一次树内存。达到树上限则停止新增模拟并收尾。

### 棋谱和实验管理

SQLite 由桌面应用管理，核心表为 `games`、`moves`、`analyses`、`runs` 和 `models`。棋谱记录棋种、规则、起始 FEN、双方、结果与结束原因。每步按父节点关联，复盘可建立分支。分析绑定局面历史标识、搜索配置与模型版本。后台作业写自己的目录，桌面服务按事件更新索引，避免多个进程争写数据库。

首版用带版本的 JSON 交换两种棋谱，支持 FEN 复制与导入。导入先在临时对局中逐步校验，全部成功后提交事务。PGN/SAN 和中文着法作为后续适配层。训练大样本存分片，SQLite 仅索引路径与概要。

## 5. 跨语言契约

[当前头文件](../native/include/chessalpha.h)定义 ABI 7 与当前已导出的符号，含教师任务、模型诊断和 Dataset 接口。公共符号采用 C 链接、cdecl 和定宽整数。Python 启动时先比对 ABI 版本，为每个符号声明 `argtypes` 与 `restype`。禁止跨库传递 STL 对象、C++ 异常或让另一端释放内存。

| 资源 | 创建与所有权 | 生命周期 |
|---|---|---|
| Runtime | 每进程创建，拥有工作线程与已校验的模型集合 | 模型版本切换时创建新实例，旧任务结束后释放旧实例 |
| Game | 归应用服务单线程使用 | 每次提交复制快照，允许原局继续前进 |
| Job | 搜索、自博弈、教师标注通用句柄。评测器逐步提交搜索 | queued → running → done / cancelled / failed。取消幂等，终态后释放 |
| Dataset | 每个训练读取器独享 | 写入调用方预分配的连续 CPU 张量，返回前完成写入，不留存指针 |

低频配置与快照用有版本的 UTF-8 JSON，所有路径按 UTF-8 处理。输入字符串只在调用期间有效。变长结果使用调用方缓冲区，空间不足时返回所需长度并允许重试。异步错误随任务状态返回，同步错误提供当前线程错误信息。线程池捕获所有异常并转换成错误码，模型不兼容时明确报错。

### 接口交互示例

M4 运行时可接受 `{"schema":1,"threads":4,"models":{"chess":"runs/chess.nnue"}}`。教师请求使用 `{"schema":1,"kind":"annotate","depth":3,"moves":["e2e4"]}`，传入起始 Game。策略网络用 `policies` 对象按棋种加载，`ort` 指定 ONNX Runtime 动态库绝对路径。M4 支持 `kind=search` 下的单步自博弈。M5 整局 `kind=selfplay` 传入空 Game。示例需至少 8 个搜索线程。同一局面的历史由引擎重放，不接受由客户端直接传入的哈希或合法着法表。

传给 `ca_game_create` 的局面示例

```json
{
  "schema": 1, "variant": "xiangqi", "rules": "xiangqi-casual-v1",
  "start": "startpos", "moves": ["b2e2", "b9c7"]
}
```

传给 `ca_job_submit` 的融合搜索请求示例

```json
{
  "schema": 1, "kind": "search", "request_id": "game-7-rev-2",
  "mode": "hybrid", "profile": "play", "limits": {"time_ms": 1500, "simulations": 256, "ab_nodes": 100000},
  "fusion": {
    "leaf": {"strategy": "tactical_leaf", "depth": 2, "nodes": 512, "mix": 0.35},
    "final": {"strategy": "root_verify", "top_k": 3, "reserve": 0.25, "margin": 0.25}
  },
  "parallel": {"workers_per_tree": 4, "virtual_loss": 1.0},
  "exploration": false
}
```

自博弈任务示例。预算按每局每步独立计算。运行时为本示例提供至少 8 个搜索工作线程。每步不预留 D 的预算。

```json
{
  "schema": 1, "kind": "selfplay", "request_id": "round-1",
  "variant": "chess", "rules": "chess-casual-v1",
  "mode": "hybrid", "profile": "selfplay", "games": 32, "seed": 42, "bootstrap": true,
  "max_plies": 320, "output": "runs/chess/round-1",
  "limits": {"simulations": 256, "ab_nodes": 100000},
  "fusion": {
    "leaf": {"strategy": "tactical_leaf", "depth": 2, "nodes": 512, "mix": 0.35},
    "final": {"strategy": "visit_sample"}
  },
  "parallel": {"active_games": 8, "workers_per_tree": 1, "virtual_loss": 1.0},
  "exploration": true
}
```

`ca_job_poll` 返回状态和单次一致的进度快照。M4 融合结果包含 `request_id`、`model_id`、`policy_id`、`bestmove`、`pv`、`elapsed_ms`、`nodes`、`simulations`、`visits` 和 `stop_reason`，另记录生效策略、在途数、B 触发率、复核前首选、D 共同深度和改选原因。失败时提供停止原因，取消时不得自动落子。M5 整局任务提供 `games`、`target`、`reused`、`rows`、`truncated`、`moves` 和 `simulations` 等统计。输出目录的 `manifest.json` 列出已提交分片。

## 6. 实施顺序与验收

| 阶段 | 可交付结果 | 必须通过 |
|---|---|---|
| M1 规则与绑定 | uv 构建、双棋种规则、对局 API、最小 CLI | 国际象棋初始 perft 深度 1–4 为 20 / 400 / 8902 / 197281，中国象棋为 44 / 1920 / 79666 / 3290240。另测特殊着、困毙、重复与随机回退一致性 |
| M2 搜索与桌面 | 基础评估、Alpha-Beta、Serpens + Vue 双棋盘、棋谱和分析 | 固定深度对照朴素搜索，验证窗口、TT 和将杀距离。验证权限、页面重载、取消后无旧结果落子、棋谱往返一致 |
| M3 NNUE | 标注、训练、导出与增量推理 | 两棋种各跑一次小数据过拟合和恢复，随机走退后增量与全量结果一致，部署输出对齐 |
| M4 融合搜索 | 策略价值网络、推理队列、并行 PUCT、虚损失、B 与 D | 同一叶只展开一次，异常与取消后在途数归零。验证 B+D 改选边界及 B 单独运行时无复核 |
| M5 自博弈闭环 | 并行生成、训练、评测、发布、版本选择和训练面板 | 两棋种分别完成两轮小规模闭环，第二轮确实读取第一轮指定权重，故障中断后无重复分片 |
| M6 性能与打包 | CPU 基准、可选 CUDA、Windows 发布包 | 记录硬件、构建标志、峰值内存、吞吐与交互延迟。在无训练依赖的干净环境完成对局 |

交付顺序与逐项验收见[实现计划](implementation-plan.md)。同树并行与跨局组批列入首版。SIMD 量化和共享 TT 依据后续性能剖析决定。棋力用固定预算、交换先后手的对战报告衡量。
