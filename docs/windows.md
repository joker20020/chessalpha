# Windows 桌面版

## 安装与首次启动

面向 Windows 10/11 x64。需要 WebView2 Evergreen、.NET Framework 4.8 和 Microsoft Visual C++ 2015–2022 x64 运行库。安装包自带隔离的 Python 3.11 和推理 DLL，不需要安装 Python、uv、Node.js 或 PyTorch。发布物未签名，请核对来源和同批 SHA256SUMS.txt。

1. 运行 `ChessAlpha-Setup.exe`，选择有写入权限且路径较短的本地目录。将在此创建 `ChessAlpha`，已有同名目录时不会覆盖。无需管理员权限。
2. 打开新目录里的 `ChessAlpha.exe`。可以右键创建快捷方式。选择棋种并开局，落子后点击「保存」存入棋谱库。默认使用经典评估和 Alpha-Beta，支持双人、AI、局面分析、棋谱 JSON 交换和残局。安装包不附带实战权重或第三方训练数据。
3. 只想下棋可以停在这里。训练或导入训练集时，点击「训练与模型」→「安装训练组件」，选同批 `ChessAlpha-Train-cpu.zip` 或 `ChessAlpha-Train-cuda.zip`，无需提前解压。也可以双击安装目录里的 `Maintenance.exe`。校验通过才会安装。两个版本择一，CUDA 版也支持 CPU。
4. 普通电脑选 CPU。NVIDIA 显卡需有支持 CUDA 12.6 的驱动才可用 GPU 训练。建议为 CPU 版预留至少 2 GB，CUDA 版至少 6 GB，另留数据和检查点空间。更换组件时先结束训练，旧组件会保留到新组件完成解压。更换不会转换已有任务的设备设置。原先指定 CUDA 的任务要在 CUDA 环境恢复。
5. 诊断时可在安装目录的 PowerShell 运行 `Start-Process .\ChessAlpha.exe -ArgumentList '--verify','startup.json' -Wait`，查看生成的报告。它会检查 WebView2 和中国象棋棋盘。

## 免训练使用模型

1. 在源电脑打开「训练与模型」，选择棋种，找到要迁移的版本，点「导出模型」→「打开文件夹」。默认导出到安装目录的 `runs\exports\xiangqi` 或 `runs\exports\chess`。
2. 将策略价值模型 `.onnx` 或局面评估模型 `.nnue` 复制到目标电脑。打开「训练与模型」，选相同棋种，点「导入模型」，选择可信且符合 ChessAlpha 格式的文件，单个最大 512 MiB。两种模型可各选一个版本。
3. 点「选用」→「新开一局」。自动模式优先使用已加载的策略模型进行融合搜索。如只想使用 NNUE，点「引擎分析」旁的齿轮，选择「Alpha-Beta」和本局 NNUE 版本，再点「应用到下次搜索」。仅对弈和交换模型无需安装训练组件。

## 第一次训练

- 先选「训练与模型」→「局面评估」，从下拉框选择已有数据或内置示例。若要导入文件，点「导入新数据」，设置棋谱范围后点击或拖放文件。国际象棋可用带结果的 PGN。选择「快速测试」，设备选 CPU 或 CUDA，再点「开始训练」。内置少量样本适合验证流程。
- 想从自博弈开始，可先选「只生成棋谱」，在「高级设置与预设」选择「快速测试」，勾选「无权重时允许从零启动」。完成后选择「策略与价值」和最近一批自博弈数据。常规训练建议用有胜负或和棋结果的完整对局。截断局没有价值标签。
- 训练过程中点击「暂停训练」，等状态变为已暂停。用「恢复任务」从最近保存的进度继续。「训练记录」可查看历史任务和数据。训练完成会导出并校验 NNUE 或 ONNX。点击对应版本「选用」，新开一局，搜索方式选「自动」，再点「分析」。启用策略网络时使用 B+D。部署推理使用 C++ 和 CPU ONNX Runtime。

## 保存与迁移

- 默认在 `ChessAlpha.exe` 所在目录保存训练数据。中国象棋模型位于 `runs\league\xiangqi\versions`，国际象棋模型位于 `runs\league\chess\versions`。同一棋种的 `jobs` 目录保存检查点和回放。棋谱库仍在 `%APPDATA%\chessalpha\games.sqlite3`。
- **升级或卸载前请停止训练、关闭应用并备份整个 `runs` 目录。** 删除安装目录会同时删除其中的模型。升级时安装到新目录，再将备份的 `runs` 复制到新安装目录。若旧版数据位于 `%APPDATA%\chessalpha\training`，将整个 `training` 文件夹复制为新安装目录的 `runs\league`。请勿覆盖已有任务。
- 如果启动前设置了 `CHESSALPHA_DATA`，桌面端仍使用指定目录下的 `games.sqlite3` 和 `training`。

## 从外部加载权重

支持 ChessAlpha 自有 NNUE 和导出的策略价值 ONNX。只需提供已有的文件，未设置的棋种使用内置评估。在安装目录用 PowerShell 设置以下环境变量后启动。若在训练面板选用了版本，选用的同类模型优先。

```powershell
$env:CHESSALPHA_CHESS_NNUE = (Resolve-Path .\models\chess.nnue).Path
$env:CHESSALPHA_CHESS_POLICY = (Resolve-Path .\models\chess.onnx).Path
$env:CHESSALPHA_XIANGQI_NNUE = (Resolve-Path .\models\xiangqi.nnue).Path
$env:CHESSALPHA_XIANGQI_POLICY = (Resolve-Path .\models\xiangqi.onnx).Path
.\ChessAlpha.exe
```

仅加载可信模型。官方 Stockfish、Pikafish 权重和任意第三方 ONNX 不兼容。
