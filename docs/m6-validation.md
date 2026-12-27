# M6 · 基准与 Windows 发布验收

[安装及用户操作](windows.md) · [国际象棋原始数据](benchmarks/m6/chess/) · [中国象棋原始数据](benchmarks/m6/xiangqi/) · [压力测试逐轮数据](benchmarks/m6/stress.jsonl)

## 运行条件

Windows x64 10.0.26300，Core i9-13900H，20 个逻辑处理器，可用物理内存 31.6 GiB。GeForce RTX 4060 Laptop GPU 8188 MiB，驱动 566.07。使用 MSYS2 UCRT64 g++ 15.2.0、C++20、Release `-O3 -DNDEBUG -static`，CPython 3.11.3、uv 0.10.2、PyTorch 2.8.0 CPU / cu126、ONNX Runtime 1.23.2 CPU、Serpens 0.5.1 和 WebView2 159.0.4402.78。显卡用于训练。基准以 CPU 实际部署路径运行。

模型为之前从 Lichess 和 WXF 训练的本机候选。每个棋种的 `summary.json` 保存模型 SHA-256、局面和汇总。数据、训练权重和分发二进制均不纳入 Git。测量期间有后台压缩和磁盘活动，机器未锁频。中国象棋第 4 道战术题原局面不合法，替换并验证有一步胜着后重跑了该棋种的整组质量测试。原始行保留各次运行的差异。

## 固定工作量的加速比

每个棋种 3 个开局。每个开局、模式、线程数先预热一次，正式测量 3 次，交替正序和倒序。AB 每次固定 12,000 节点，其他算法固定 128 次有效模拟。逐次检查预算和走法合法性。加速比为同模式 9 次单线程墙钟时间总和除以对应总和，包含任务提交、等待、轮询、释放。B+D 的根复核耗时也计入。不同算法的工作单位不可直接比较。

| 棋种 | 模式 | 1 线程 | 2 线程 | 4 线程 | 8 线程 |
|---|---|---:|---:|---:|---:|
| 国际 | AB | 1 | 1.921 | 3.421 | 4.453 |
| 国际 | PUCT | 1 | 1.038 | 1.109 | 1.179 |
| 国际 | B | 1 | 1.603 | 2.233 | 2.508 |
| 国际 | B+D | 1 | 1.569 | 2.302 | 2.606 |
| 中国 | AB | 1 | 1.842 | 3.060 | 3.961 |
| 中国 | PUCT | 1 | 1.070 | 1.407 | 1.733 |
| 中国 | B | 1 | 1.501 | 1.960 | 2.448 |
| 中国 | B+D | 1 | 1.507 | 1.907 | 2.188 |

## 自博弈吞吐与默认值

B 搜索共 8 线程，每组 8 局，每步 16 次模拟，每局上限 16 个半回合。初始局面、两道战术题和残局混合，每组预热一次再跑三次。下表为各次按实际用时换算后的中位数。全部样本可用于策略训练，只有非截断对局计入有结果样本。短局和局面选择显著影响指标，不可据此预测完整一小时对弈产量。

| 并发局数 × 每树线程 | 虚损失 | 等待 μs | 批上限 | 国际全部/小时 | 国际有结果/小时 | 中国全部/小时 | 中国有结果/小时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 × 1 | 1 | 0 | 4 | 278207 | 24882 | 119717 | 31470 |
| 4 × 2 | 1 | 0 | 4 | 277930 | 39470 | 129545 | 25097 |
| 2 × 4 | 1 | 0 | 4 | 286541 | 90056 | 135477 | 51903 |
| 1 × 8 | 1 | 0 | 4 | 254797 | 84133 | 125710 | 29931 |
| 4 × 2 | 0 | 0 | 4 | 290912 | 7762 | 109034 | 33752 |
| 4 × 2 | 2 | 0 | 4 | 290736 | 40733 | 149719 | 33196 |
| 4 × 2 | 1 | 250 | 4 | 265811 | 37772 | 144837 | 25282 |
| 4 × 2 | 1 | 500 | 4 | 240061 | 33876 | 68735 | 12912 |
| 4 × 2 | 1 | 0 | 1 | 89284 | 12065 | 48255 | 15401 |
| 4 × 2 | 1 | 0 | 8 | 106856 | 14440 | 72491 | 13912 |

新任务使用 8 线程、2 局并发、每树自动分配、虚损失 1、批上限 4、等待 0 μs。桌面对弈保留默认 4 线程，批上限 4，等待改成 0 μs。单线程仍可配置，保存的任务和显式参数保持原值。批上限 8 在此 CPU 上退化明显。虚损失 2 只在 4 × 2 下测量，不足以确定对 2 × 4 也有收益。

## 等时质量

各模式使用单线程、每步 35 ms，四种模式两两交手，三个起始局面各交换先后手，合计每棋种 36 局。每个模式参与 18 局。48 个半回合未结束记为截断。另测 4 道一步胜题，逐题实际执行走法判断结果。改选收益为最终命中数减复核前访问领先着命中数。对局行的改选次数独立计数。P95 用向上取整分位数，墙钟时间包含跨语言调用和在途推理收尾，同时列严格超预算率和超出 5 ms 的比例。

| 棋种 | 模式 | 战术命中 | 胜/和/负/截断 | 有效模拟总数/走子数 | 改选次数 | 战术净增 | P95 ms | >35 ms | >40 ms |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| 国际 | AB | 4/4 | 3/8/0/7 | —/236 | 0 | 0 | 35.759 | 93.2% | 0% |
| 国际 | PUCT | 0/4 | 0/9/1/8 | 5403/254 | 0 | 0 | 38.388 | 100% | 0.4% |
| 国际 | B | 0/4 | 0/7/1/10 | 3025/296 | 0 | 0 | 38.331 | 100% | 0.3% |
| 国际 | B+D | 0/4 | 0/8/1/9 | 2638/273 | 6 | 0 | 36.254 | 64.8% | 0% |
| 中国 | AB | 4/4 | 8/0/3/7 | —/212 | 0 | 0 | 36.368 | 92.0% | 0.9% |
| 中国 | PUCT | 1/4 | 4/0/8/6 | 1652/202 | 0 | 0 | 41.190 | 100% | 19.8% |
| 中国 | B | 1/4 | 4/0/8/6 | 1141/217 | 0 | 0 | 41.098 | 100% | 12.9% |
| 中国 | B+D | 0/4 | 7/0/4/7 | 1088/245 | 12 | 0 | 36.189 | 26.9% | 0% |

在这组短时限和小模型上，AB 的一步胜命中率最高。B+D 的复核只检查短名单，未测出战术净收益。对局样本小且截断多，不能据此断言某算法棋力更强。需要严格计时的调用方应预留收尾时间。原始 `games.jsonl` 的行号从 0 开始，对应 `moves.jsonl` 的 game 字段。

## 压力与回归

- Debug 和 Release 均通过双棋种原生规则、随机走子与撤销、MCTS 并发测试，Python 各 78 项通过。规则 perft 深度 4 国际 197281、中国 3290240。
- Windows 进程启用堆损坏终止，逐轮调用 HeapValidate，采集线程快照、句柄、专用字节和工作集。短测初期线程由 5 升至 7，继续采样后回落。延长到 50 轮预热加 50 轮测量，保留全部 100 行。每轮双棋种各切换两套 NNUE 和策略权重，核对模型 ID。每次创建运行时后执行 3 组长搜索并发等待与取消、短 AB 完成、未完成 PUCT 直接关闭。共 400 次创建与销毁，3600 个搜索任务。
- 预热末到结束，线程 4 → 2，句柄 195 → 195，专用内存 37.23 → 38.11 MiB。测量段线程 2–4，句柄 195–197，专用内存约 31.54–38.21 MiB。堆检查通过，未见持续增长。两套初始权重必须不同。
- 本机 MinGW 未提供 ASan、TSan 运行库，未安装可运行的 WSL 发行版。堆采样和并发断言不能排除所有越界或数据竞争。

## 安装包验收

开发机使用仓库内全新安装目录，移除测试进程 PATH 中的开发工具，仅保留 Windows 和 System32。重定向临时文件、WebView2 用户目录和棋谱库。启动安装目录的 EXE 后，使用同一包内解释器执行编译后的 WebView2 自动化用例。测试断言桌面端找不到系统 Python、uv、torch，模块搜索路径均在安装目录内，应用模块以字节码分发。测试所用模型来自外部指定文件。安装用静默参数，训练操作使用真实控件。

| 路径 | 结果 |
|---|---|
| 仅桌面端 | 启动检查返回 90 个棋盘格。两种棋均完成对弈、保存和复盘，验证 JSON 往返、分支、残局、NNUE 和策略加载，训练按钮禁用且提供安装入口 |
| CPU | PyTorch 2.8.0+cpu。自博弈停止与恢复、生成 256 个局面、策略训练第 24 次更新后停止、恢复至 100 次。导入 PGN，训练 NNUE，导出、选用和回滚成功 |
| CUDA | PyTorch 2.8.0+cu126 可识别 GPU。相同流程在第 38 次更新后停止并恢复至 100 次。策略与 NNUE 均核对工作进程设备字段。新对局的混合推理实际返回所选两个模型的 ID |
| 失败处理 | 错误组件校验失败，原 CPU 组件保留。安装磁盘空间不足时清除暂存目录。分别在缺少组件的状态下安装 CPU 和 CUDA 验证 |

**验收边界**　本机没有可用的全新 Windows 虚拟机。以上是同机隔离验证，尚需在完全未装开发环境的独立 Windows 上复验系统运行库和驱动前提。未自动点击系统文件选择框，未验证安装器签名或跨版本升级。包未签名，尚未上传到 GitHub Releases。

## 复现

在 Windows x64、CPython 3.11、uv、MSYS2 UCRT64 g++、Node.js 24 和 .NET Framework 4.8 环境，从仓库根运行。三个锁文件分别为根与桌面的 uv.lock 和 desktop/package-lock.json。日常开发仍使用两个环境，build/m6-cpu 仅用于构建 CPU 组件。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:TEMP = $env:TMP = (New-Item -Force -ItemType Directory build/m6/tmp).FullName
uv sync --locked --python 3.11 --group cuda
uv sync --locked --project desktop/src-serpens --python 3.11
.venv/Scripts/python.exe -m chessalpha.build --test
.venv/Scripts/python.exe -m chessalpha.build --debug --test
foreach ($debug in '0','1') {
    $env:CHESSALPHA_DEBUG = $debug
    .venv/Scripts/python.exe -m unittest discover -v
}
$env:CHESSALPHA_DEBUG = '0'
npm.cmd --prefix desktop ci
npm.cmd --prefix desktop run build
Push-Location desktop
node stage.mjs
Pop-Location
$env:UV_PROJECT_ENVIRONMENT = Join-Path $PWD 'build/m6-cpu'
uv sync --locked --group train --no-install-project --python .venv/Scripts/python.exe
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.venv/Scripts/python.exe release/windows.py
```

若分步构建，用 `--parts cpu` 和 `--parts cuda` 生成可选 ZIP，最后运行 `--parts desktop`。安装器会将同目录已生成的组件摘要编译进去。重建 ZIP 后也需重建安装器。生成的 `dist/SHA256SUMS.txt` 用于核对文件。

基准需要自备同版本模型。目录内放 `chess.nnue`、`chess.onnx`、`xiangqi.nnue`、`xiangqi.onnx`。下例压力测试的两个路径分别放不同的一套权重。安装测试使用全新短路径，需足够空间同时容纳已安装组件和解压中的新组件。

```powershell
.venv/Scripts/python.exe -m tests.benchmark_m6 --models runs/m6/models
.venv/Scripts/python.exe -m tests.stress_m6 runs runs/m6/models
$target = Join-Path $PWD 'build/m6-installed'
$setup = Join-Path $PWD 'dist/ChessAlpha-Setup.exe'
$install = Start-Process $setup -ArgumentList '--install',('"{0}"' -f $target) -PassThru -Wait
if ($install.ExitCode) { throw 'desktop install failed' }
.venv/Scripts/python.exe release/verify.py $target missing
foreach ($device in 'cpu','cuda') {
    $zip = Join-Path $PWD "dist/ChessAlpha-Train-$device.zip"
    $install = Start-Process $setup -ArgumentList '--train',('"{0}"' -f $target),('"{0}"' -f $zip) -PassThru -Wait
    if ($install.ExitCode) { throw 'component install failed' }
    .venv/Scripts/python.exe release/verify.py $target $device
}
```
