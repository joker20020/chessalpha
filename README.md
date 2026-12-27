# ChessAlpha

面向中国象棋和国际象棋的本地对弈、分析与训练软件。当前 M2 支持 C++ 多线程 Alpha-Beta 搜索、Python ctypes、Serpens + Vue 3 桌面端与 SQLite 棋谱管理。无需模型即可对弈。NNUE、MCTS 和训练功能计划在 M3–M5 实现。

## 构建与运行

需要 uv、Python 3.11+ 和支持 C++20 的 g++。Windows 已验证 MSYS2 UCRT64。默认编译器为 PATH 中的 g++，可通过 CXX 指定其他兼容编译器。构建期的 JSON 头文件由 uv 锁定。命令行运行时只用 Python 标准库和编译好的动态库。

### 桌面端

在 Windows x64 上另需 Node.js 24、npm 和 WebView2。首次从仓库根目录运行以下命令。M1 用户需要重编原生库以升级到 ABI 2。

```powershell
uv sync --locked
uv run --locked python -m chessalpha.build
uv sync --project desktop/src-serpens --locked
npm.cmd --prefix desktop ci
npm.cmd --prefix desktop run dev
```

以后启动只需最后一行。前端用 npm 锁定依赖，Serpens 宿主由独立 uv 环境加载根项目的可编辑包。当前从源码运行，重新构建 DLL 前需关闭桌面应用。

默认打开中国象棋，人执红方。点击棋子后选择落点，可在侧栏切换先后手、本地双人和 AI 对战。分析局面只显示评估与主变化，AI 走棋会执行所选着法。搜索设置可调整线程、深度、限时和 LMR。局面分以行棋方视角显示，正数有利，M 表示将杀距离。

点击着法回到历史节点后可另走分支。点保存将整棵棋谱及节点分析写入本机应用数据目录的 `games.sqlite3`，可用 `CHESSALPHA_DATA` 覆盖目录。切换棋种、新对局或关闭前请保存所需棋谱。棋谱库可交换包含分支的 JSON，FEN 可单独导入或复制。

### 命令行与测试

```powershell
uv sync --locked
uv run --locked python -m chessalpha.build --test
uv run --locked python -m unittest discover -v
uv run --locked python -m chessalpha chess --moves e2e4 e7e5 --undo 1
uv run --locked python -m chessalpha xiangqi --moves b2e2 b9c7
uv run --locked python -m chessalpha xiangqi --perft 4 --divide
uv run --locked python -m chessalpha chess --search 6 --threads 4 --time-ms 1500
uv run --locked python -m tests.benchmark_m2
npm.cmd --prefix desktop test
```

命令行输出 JSON，包含 FEN、轮到哪方、合法着法、将军状态、局面哈希和终局原因。可用 `--fen` 或 `--fen-file` 指定起始局面。国际象棋使用 a1–h8 和 q/r/b/n 升变后缀，中国象棋使用 a0–i9，红方为 w。

```python
from chessalpha.bindings import Runtime

with Runtime(threads=4) as runtime, runtime.game("xiangqi") as game:
    game.play("b2e2")
    print(game.snapshot()["fen"])
    game.undo()
    print(game.perft(3, divide=True)["nodes"])  # 79666
    with game.search(depth=5, time_ms=1500) as job:
        if job.wait(3000):
            print(job.poll())
```

参阅 [M1 规则验收](docs/m1-validation.md)、[M2 搜索与桌面验收](docs/m2-validation.md)和[当前 C 头文件](native/include/chessalpha.h)。

## 后续设计

**首版选型**　对弈使用 B+D（选择性战术叶搜索与根候选复核），自博弈使用 B。共享树通过虚损失协调并行搜索，跨局请求合并推理。其他融合方案保留扩展接口。

从[实现计划与验收清单](docs/implementation-plan.md)开始，了解开发顺序和多线程测试矩阵。

| 阅读顺序 | 文档 |
|---|---|
| 1 | [总体架构、模块分工、实施阶段与验收标准](docs/architecture.md) |
| 2 | [Alpha-Beta 优化和融合 MCTS](docs/search.md) |
| 3 | [多线程搜索、虚损失与组批](docs/parallel-search.md) |
| 4 | [融合方案与扩展接口](docs/hybrid-options.md) |
| 5 | [NNUE、策略价值网络与自博弈训练](docs/training.md) |
| 6 | [供 Python ctypes 调用的 C 接口草案](docs/contracts/chessalpha.h) |
