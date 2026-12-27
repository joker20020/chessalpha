# M1 验收记录

已在 Windows x64、MSYS2 UCRT64 GCC 15.2、uv 0.10.2、Python 3.11.3 环境验证。Release 与 Debug 分别输出到 `build/release/` 和 `build/debug/`。两套构建均通过[原生测试](../tests/native/rules.cpp)及 21 项 Python 测试。公开头文件通过 GCC C11 和 G++ C++20 严格语法检查。

## 复现

在仓库根目录的 PowerShell 运行以下命令。测试时关闭同名库的其他使用进程，避免 Windows 阻止替换 DLL。

```powershell
uv sync --locked
uv run --locked python -m chessalpha.build --test
uv run --locked python -m unittest discover -v
uv run --locked python -m chessalpha.build --debug --test
$env:CHESSALPHA_DEBUG = '1'
uv run --locked python -m unittest discover -v
$env:CHESSALPHA_DEBUG = '0'
```

## 结果

| 初始局面 | 深度 1 | 深度 2 | 深度 3 | 深度 4 | 深度 5 |
|---|---:|---:|---:|---:|---:|
| 国际象棋 | 20 | 400 | 8,902 | 197,281 | 4,865,609 |
| 中国象棋 | 44 | 1,920 | 79,666 | 3,290,240 | 133,312,995 |

深度 1–4 为两个构建的自动化验收范围。深度 5 是本次额外运行的 Release 验证，分根结果合计一致。可使用 `uv run python -m chessalpha chess --perft 5 --divide` 或将棋种替换为 `xiangqi` 查看各根着法明细。

- 每个构建各完成国际象棋 3,766 次、中国象棋 3,950 次随机走子及逐步撤销。逐步对照全量哈希、FEN 重建、棋盘、行棋权、计数器、历史和合法着法。
- [特殊规则测试](../tests/bindings/test_rules.py)覆盖易位穿越受攻击格、吃过路兵与钉住、四种升变、将杀、困毙、三次重复、连续将军、九宫、将帅照面、蹩马腿、塞象眼、炮架、过河兵及无进展计数。另核对 Kiwipete 深度 3 的 97,862 个节点和原生残局深度 4 的 43,238 个节点。
- [绑定回归](../tests/bindings/test_api.py)覆盖错误 ABI 与 schema、无效局面、非法着法、短缓冲重试、同一运行时下独立对局的并发调用、UTF-8 文件和中文 DLL 路径、提前关闭父资源、关闭后访问、重复创建释放 200 轮。

## 接口与限制

- 以[实际 C 接口](../native/include/chessalpha.h)为准。运行时参数为 `{"schema":1}`，对局配置要求 schema 1 及 variant，可选 rules、start 和 moves。调用者先释放对局再释放运行时。每个原生句柄仅销毁一次，禁止销毁与同句柄调用并发。Python 上下文管理器会自动释放资源。
- [Python 绑定](../chessalpha/bindings/__init__.py)使用 ctypes.CDLL。相同对局的访问加锁，不同对局可并行。对局哈希以十六进制字符串传输。快照 result 为 `*`、`1-0`、`0-1` 或 `1/2-1/2`。已终局不能继续走子，可以撤销。
- FEN 采用六字段格式，中国象棋使用 K/A/B/N/R/C/P，也接受象 E、马 H、红方 r 的输入别名。校验格式与主要局面约束，不证明任意 FEN 可从开局到达。仅有 FEN 时无法重建此前的重复记录，需提供起始局面和着法序列。
- 使用[休闲规则](architecture.md)。中国象棋单方长将判负，其余三次重复判和，未实现完整比赛长捉裁定。国际象棋按设计自动判定常见和棋。perft 深度范围为 0–6，只计算合法着法树，忽略重复、无进展及子力不足的自动和棋。高深度计算同步执行。
- 本阶段没有 AI 搜索、桌面 GUI 或模型训练。独立对局并发验证不涉及后续共享搜索树或虚损失。
