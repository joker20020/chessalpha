# ChessAlpha

面向中国象棋和国际象棋的本地对弈、分析与训练软件。M1 已实现双棋种 C++ 规则、Python ctypes 绑定与命令行。搜索、Serpens + Vue 3 桌面端和训练模块在后续阶段开发。

## 构建与运行

需要 uv、Python 3.11+ 和支持 C++20 的 g++。Windows 已验证 MSYS2 UCRT64。默认编译器为 PATH 中的 g++，可通过 CXX 指定其他兼容编译器。构建期的 JSON 头文件由 uv 锁定，运行时仅需 Python 标准库及编译好的动态库。

```powershell
uv sync --locked
uv run --locked python -m chessalpha.build --test
uv run --locked python -m unittest discover -v
uv run --locked python -m chessalpha chess --moves e2e4 e7e5 --undo 1
uv run --locked python -m chessalpha xiangqi --moves b2e2 b9c7
uv run --locked python -m chessalpha xiangqi --perft 4 --divide
```

命令行输出 JSON，包含 FEN、轮到哪方、合法着法、将军状态、局面哈希和终局原因。可用 `--fen` 或 `--fen-file` 指定起始局面。国际象棋使用 a1–h8 和 q/r/b/n 升变后缀，中国象棋使用 a0–i9，红方为 w。

```python
from chessalpha.bindings import Runtime

with Runtime() as runtime, runtime.game("xiangqi") as game:
    game.play("b2e2")
    print(game.snapshot()["fen"])
    game.undo()
    print(game.perft(3, divide=True)["nodes"])  # 79666
```

参阅 [M1 验收和接口说明](docs/m1-validation.md)与[当前 C 头文件](native/include/chessalpha.h)。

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
