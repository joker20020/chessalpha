# ChessAlpha

本地四棋种对弈、分析与训练软件。桌面端使用 Serpens 和 Vue 3，棋谱保存在 SQLite。顶部切换棋种，左侧导航可直接进入棋盘、AI 对局、残局练习、棋谱库、训练与模型、训练记录和数据管理。

| 棋种 | 对局方式 | 训练方式 |
| --- | --- | --- |
| 中国象棋、国际象棋 | Alpha-Beta、NNUE、PUCT、融合搜索、策略直出等 | 棋谱预训练、搜索自博弈、单轨迹自博弈 |
| 围棋、五子棋 | PUCT、Gumbel AlphaZero、棋形评估、策略直出、随机基线 | 单轨迹、PUCT、Gumbel AlphaZero，可启用 RGSC 遗憾引导。围棋另支持棋谱预训练 |

## Windows 安装版

打开 `dist/ChessAlpha-Setup.exe`，选择安装位置后启动 `ChessAlpha.exe`。训练面板可安装同批 CPU 或 CUDA 训练组件。详见[安装与操作](docs/windows.md)和[M6 测试数据及打包步骤](docs/m6-validation.md)。仓库保存源码与依赖锁，安装包由本地构建生成。

## 从源码构建与运行

需要 uv、Python 3.11+ 和支持 C++20 的 g++。Windows 已验证 MSYS2 UCRT64。默认编译器为 PATH 中的 g++，可通过 CXX 指定其他兼容编译器。构建期的 JSON 头文件由 uv 锁定。命令行运行时只用 Python 标准库和编译好的动态库。

### 桌面端

在 Windows x64 上另需 Node.js 24、npm 和 WebView2。首次从仓库根目录运行以下命令。本版需要重新编译原生库以使用 ABI 7。

```powershell
uv sync --locked
uv run --locked python -m chessalpha.build
uv sync --project desktop/src-serpens --locked
npm.cmd --prefix desktop ci
npm.cmd --prefix desktop run dev
```

以后启动只需最后一行。前端用 npm 锁定依赖，Serpens 宿主由独立 uv 环境加载根项目的可编辑包。重新构建 DLL 前需关闭桌面应用。

默认打开中国象棋，人执红方。点击棋子后选择落点，可在侧栏切换先后手、本地双人和 AI 对战。分析局面只显示评估与主变化，AI 走棋会执行所选着法。局面分以行棋方视角显示，正数有利，M 表示将杀距离。

在中国象棋和国际象棋中，点「引擎分析」旁的齿轮打开「搜索设置」。自动模式在本局有 ONNX 策略模型时使用融合 MCTS，否则使用 Alpha-Beta。要单独测试 NNUE，选「Alpha-Beta」并在「本局局面评估」中选择对应版本。展开「高级搜索参数」可按引擎调整节点预算、置换表、PVS、LMR、虚损失和根节点复核等。点「应用到下次搜索」即可继续当前对局。详见[人机对战设置](docs/search.md#人机对战设置)。

四种棋的[着法评级与胜率曲线](docs/search.md#着法评级与胜率曲线)默认跟随主棋盘的算法和模型。切换搜索设置后，程序自动重算当前分支。悬停在着法上可查看估值来源、推荐走法和损失。Alpha-Beta 默认复盘 3 层，可点击「着法记录」旁的齿轮调整深度或单独指定复盘模型。

两种象棋棋盘上的蓝色空心圈标记上一步的起点，箭头指向四角框出的落点。走棋方名字旁也会显示起止坐标。选中棋子后，绿点表示可走的空位，红圈标出可吃的棋子。翻转棋盘或回看棋谱时，标记会随局面更新。

点击着法回到历史节点后可另走分支。点保存将整棵棋谱及节点分析写入本机应用数据目录的 `games.sqlite3`，可用 `CHESSALPHA_DATA` 覆盖目录。切换棋种、新对局或关闭前请保存所需棋谱。棋谱库可交换包含分支的 JSON，FEN 可单独导入或复制。

棋谱库支持按名称、备注、棋种和结果查找，支持收藏、另存副本、批量移入回收站和恢复。左侧「训练记录」直达历史任务。「数据管理」独立管理数据集、模型、回收站和存储。选择棋种，点记录右侧「详情与管理」。详见[数据管理与实测](docs/data-management.md)。

### 围棋与五子棋

围棋与五子棋的规则、局面编码、PUCT 和 Gumbel 搜索均由 C++20 执行。升级后请运行 `python -m chessalpha.build --test` 并重启桌面端，详见[原生搜索说明](docs/search.md#围棋与五子棋原生搜索)。

点击交叉点落子，黑先白后。红圈标记上一手。棋盘坐标从左下角 a1 开始，列按连续小写字母排列，包含 i。支持翻转、悔棋、分支复盘、保存与 JSON 导入导出。着法记录跟随实际搜索、策略网络或棋形评估。棋形分差只提供启发式估计。

- 围棋采用 19 路盘，黑贴 7.5 目。按气提子，禁止自杀，落子后不得重现本局已有的棋盘布局。停一手不受同形限制。连续两次停手后自动判断死活并数子。红叉标记判死的子，结算时移除，棋谱保留原盘。每方得分为剩余棋子数加上仅接触己方的连通空点数，白方另加贴目。复杂劫争、双活疑形等未定棋块原样保留。对结果有争议时可悔棋继续下。详见[死活和数子](docs/search.md#围棋死活和数子)。
- 五子棋采用 15 路自由规则。横、竖或斜向连续五子及以上即胜，无禁手。满盘无人获胜为和棋。
- 「摆谱」支持连续放置黑白子。项目内部沿用六字段局面编码，X 表示黑子，x 表示白子，数字表示连续空位。行棋方 w 表示第一方黑，b 表示第二方白。中间两个字段为 `- -`，最后两个数字为连续停手次数和回合号。只导入局面会丢失劫争历史，完整复盘请使用棋谱 JSON。
- 主棋盘点击「引擎分析」旁的齿轮，可选 PUCT 或 Gumbel AlphaZero，调整模拟上限和限时。未加载网络时使用棋形引导。AI 对局允许双方单独选择路线及策略模型。
- 在「训练与模型 → 围棋 → 棋谱预训练」选择职业棋谱，可用实战落子和胜负训练策略与价值网络。数据准备与筛选标准见[围棋棋谱预训练](docs/datasets.md#围棋棋谱预训练)。
- 在「训练与模型」选择单轨迹、PUCT 或 Gumbel AlphaZero。选择 Gumbel 后可勾选「RGSC 遗憾引导自博弈」。支持从零开始或继承本地权重。截断局不参与更新。训练完成后点「对局测试」即可使用相应路线测试候选。网络、动作编码及命令行示例见[训练参数](docs/training-parameters.md)。

### 摆谱

点击主棋盘右侧 FEN 旁的「摆谱」，或在「新对局」中进入。四种棋均可从当前局面、标准开局、空盘或粘贴的 FEN 开始。

- 点击右侧棋子，再点棋盘连续放子，或直接拖到目标位置。「移动」允许自由移子并覆盖目标位置。右键移除棋子，也可以选「移除」后点棋盘。
- 可撤销、重做或翻转棋盘。键盘操作时用 Tab 进入棋盘，方向键选格，回车或空格确认，Delete 移除。
- 选择先行方，国际象棋还可设置易位权。手动改子或改变先手会清除吃过路兵目标格，并重置半回合及回合计数。需要指定这些字段时可在最后读取完整 FEN。
- 引擎检查局面后即可「应用局面」。应用后进入本地双人模式，逐手录入双方走法，点「着法记录」旁的「保存」写入棋谱库。可回到先前着法另录分支，也可切换人机或分析局面。

取消摆谱会保留原对局。应用不同局面会新建棋谱，请先保存原有记录。若局面未变，将继续当前棋谱并保留分支。

### AI 对局

点击左侧「AI 对局」。在两种象棋中分别为 A、B 选择策略直出、Alpha-Beta、MCTS B+D、独立算法、快速 MCTS 或随机走子。可从「训练与模型」中已生成或导入的模型里独立选择版本。未加载模型时可用基础评估和无权重引导。比较两个策略模型时，建议两边都选纯 PUCT，保持相同的模拟上限。比较 NNUE 时，两边都选 Alpha-Beta 并设为相同深度。搜索限时和线程数不影响策略直出或随机走子。

选择「策略直出 · 无搜索」并指定策略模型，每步只调用一次网络，落子取合法着中概率最高的一着。支持逐着胜和负输出的模型会同时显示局面和所选着法的预测。要在同一批棋谱上对照网络与搜索效果，可进入「数据管理 → 算法验证」，勾选「策略直出」和 PUCT，指定共用策略模型。

四个棋种加载策略模型后，均可在主棋盘「搜索设置」和「AI 对局」中将「策略推理」切换到「GPU · CUDA」。默认使用 CPU。请先安装 CUDA 训练组件，并按可见设备编号选择显卡。批量填 0 自动选择。两种象棋的 PUCT 和 Gumbel 可用 4–8 个搜索线程合并叶子请求。围棋与五子棋在同一棵树内一次选出多个待评估局面，默认最多 8 个。策略直出每次只推理一个局面。

比较两份权重时，双方都选独立 PUCT 或 Gumbel，在「评测预算」分别跑两组换边对局。先选「固定模拟次数」让双方每步完成同样次数的模拟，再选「固定时间」观察实际每步模拟数与耗时。时限按搜索计时，最后一批推理、进程通信及结果收集可能带来少量超时。比分页的有效批量按各次请求实际所在批次的大小取平均，填充行不计入。原有「双上限」保留各自次数和共同限时，先到为准。

「快速 MCTS · 基线」使用共享搜索树的 PUCT，合法着法采用均匀先验，叶节点使用基础局面评估。双方可以分别填写「每步模拟次数」，没有预设的最大输入值。留空或填 0 时只按时间搜索。填写正整数后，所有线程（1–8）合计完成指定次数或达到每步限时就走子，以先达到的条件为准。超出 64 位有符号整数范围的输入会原样保留，搜索按每步限时停止。

搜索树达到内存上限时会保留根节点的累计统计，回收子树后继续搜索。按根节点访问次数选招，次数相同时优先选择平均估值较高的着法。该基线不加载模型，不进行 Alpha-Beta 战术搜索或根节点复核。比分页显示实际平均模拟次数和用时。

选择「随机走子 · 基线」后，该方每步等概率抽取一个合法着法，无需模型或搜索。随机种子留空时自动生成，可在比分栏查看。重新配置时会沿用种子，清空可重新抽取。相同种子、局次、执色和局面序列会产生相同的随机选择，搜索方受限时和线程调度影响，整局结果可能变化。建议用多局换边测试基本棋力，并结合截断局数判断结果。

常规训练时可在任务进度旁点「测试最新检查点」，或在已导出的模型旁点「对局测试」。系统会预填 AI A，默认由 AI B 用基础评估对战。也可以在「AI 对局」点「刷新模型」，为双方选择具体轮次的检查点或快照。检查点需要训练组件临时转换，测试不改变全局选用版本，也不占用新的模型名额。

单局由 A 执第一方（红、白或黑）。多局测试每两局交换执色。标准开局的第一组从初始局面开始，之后每组预走不同的一对着法，预走不占步限。也可从当前棋盘的 FEN 或指定 FEN 开始，每组都用该局面，不继承此前的重复局面记录。

胜方得 1 分，和棋各得 0.5 分。达到步限仍未结束的对局记为截断，中途停止的未完成局不计分。关闭面板后测试可在后台继续。点逐局结果可将该局载入主棋盘复盘和保存。重新开始测试或退出应用会清除上次测试结果。测试不改变已选用的模型或训练晋级状态。

### 残局练习

点击左侧「残局练习」。围棋提供提子练习，五子棋提供连五练习。两种象棋各有四道入门题，还可切到「实战残局」选择来源数据集，或在「自定义」中输入 FEN 并预览。你先走，AI 陪练。开始练习会替换当前棋盘，重要对局请先保存。

### 训练面板与自博弈

进入「训练与模型 → 自博弈训练 → 单轨迹成对策略改进 · 无树搜索」。可随机初始化，也可选择本地策略权重继续训练。默认采用 128 通道、10 个 SE 残差块，保留策略、局面胜和负、剩余步数、逐着胜和负，中国象棋另有风险、收益与条件应答头。中国象棋和国际象棋单轨迹训练按轮保存，围棋和五子棋可在[训练中途暂停并恢复](docs/training-parameters.md#围棋与五子棋的自博弈)。最后一轮发布候选。点击「对局测试」自动配好独立 PUCT 对基础 Alpha-Beta，也可将 AI A 改为「策略直出 · 无搜索」。外部 ONNX 可直接导入并测试，续训需要本地训练权重。

[中国象棋从零自博弈与基础 Alpha-Beta 对局](docs/xiangqi-zero.md)记录了无需棋谱的训练方法、训练效率和独立 PUCT 的换先测试。

中国象棋和国际象棋都可以在「训练与模型 → 自博弈训练 → Gumbel AlphaZero」勾选 [RGSC 遗憾引导自博弈](docs/rgsc.md)。支持从零训练和本地策略续训。模型用遗憾值与排序两个预测头挑选重开局面，训练结束后可直接点「对局测试」与基础 Alpha-Beta 换先对弈。

[从预训练网络继续成对自博弈](docs/paired-play.md)提供独立的命令行实验、逐着胜和负预测、收敛条件和复现记录。该实验不会自动更换联赛模型。

中国象棋支持[RCAS 反驳搜索和预测头](docs/rcas.md)。可在「策略与价值」选用实战棋谱，打开「RCAS 预测头」预训练策略、价值和条件应答。再到「自博弈训练」选择 RCAS 路线，载入预设后选择该候选继续训练风险和收益。已有策略权重可以直接升级，外部 ONNX 仅用于推理。

需要训练时，先在仓库根目录执行下面的命令。选择 NVIDIA CUDA 12.6 环境时，将两处 `train` 换成 `cuda`。构建时会把 ONNX Runtime 动态库放到引擎旁，桌面端无需安装 PyTorch。

```powershell
uv sync --locked --group train
uv run --locked --group train python -m chessalpha.build
npm.cmd --prefix desktop run dev
```

**第一次使用**　点「训练与模型」→ 选棋种和「局面评估」→ 从下拉框选择已有数据，或点「导入新数据」→ 保留自动设备和默认遍数 →「开始训练」。校验通过后，点对应模型的「选用」→「新开一局」。新克隆的仓库不包含第三方数据，见[下载与导入实战棋谱](docs/datasets.md)。

新建自博弈任务时，在「高级设置与预设 → 模型保留」配置候选模型。默认按任务保留最近 2 个版本、每 10 轮的版本、最佳评测模型及受保护版本。检查点数量单独设置。已完成的旧任务可在「数据管理 → 存储清理 → 过期候选模型」预览并手动清理。

点「导入新数据」后，可点击选取或拖入国际象棋 PGN、中国象棋 ICCS 棋谱、JSONL、JSON、项目棋谱库或已标注的 NNUE 数据集。选择「策略与价值」可直接模仿导入的实战棋谱，也可使用自博弈数据。在「高级设置与预设」按任务调整训练批大小、批推理、检查点、搜索和评测参数。可按棋种和任务分别管理多份命名预设。常规配置适合持续训练，首次验证建议点「快速测试」。

「自博弈训练」的树搜索路线包含自博弈、策略价值训练、导出校验和配对评测。首次无权重时勾选「无权重时允许从零启动」。默认勾选「下轮使用上一轮实验模型」，每轮继续训练上一轮候选。模型列表中的「选用」和「取消选用」对新对局生效，搜索方式可设为「自动」。「局面评估」任务可使用本地棋谱或内置验证示例。

桌面端和 `chessalpha.training.league` 默认共用 `runs/league/`。源码版以项目根目录为准，Windows 安装版以 `ChessAlpha.exe` 所在目录为准。中国象棋使用 `xiangqi/`，国际象棋使用 `chess/`。每个棋种的模型位于 `versions/<版本号>/`，训练检查点位于 `jobs/<任务号>/<轮次>/train.pt`。这些文件已由 Git 忽略。[迁移和备份说明](docs/data-management.md)

「自博弈训练」和「只生成棋谱」可分别选择初始策略与自博弈评估。融合搜索可以跟随当前选用、指定基础评估或任一同棋种 NNUE。纯 PUCT 只使用策略价值网络。要独立从零训练，选择「从零开始 · 不用已有策略」和「纯 PUCT」，然后点「应用 Px0 风格配置」。已有模型及对战设置保持不变。详见 [Px0 风格配置](docs/training-parameters.md#px0-风格配置)。

要控制自博弈训练量，先设「自博弈轮数」和「每轮局数」，再打开「高级设置与预设 → 更新与回放」。每轮更新次数填正数会替代训练遍数。回放预热按局面数计算，学习率预热在「优化器」中按更新次数计算。详见[训练参数与三轮示例](docs/training-parameters.md)。

使用 `cuda` 组重新安装依赖并编译后，可在「并行与批推理」将推理 GPU 编号设为 `0`，让自博弈和评测使用第一张可见显卡。默认 `-1` 使用 CPU。两种棋均可在「更新与回放」开启左右镜像增强。国际象棋仅翻转双方都已失去王车易位权的局面。[双卡设置与命令示例](docs/training-parameters.md#gpu-推理与镜像增强)

在「自博弈训练」或「策略与价值」勾选「跳过评测」（`--skip-eval`），将省去战术测试和配对对局。校验通过的候选模型仍会保存，可手动选用或用于下一轮训练。跳过评测时不会自动晋级。

[运行命令、恢复方式和双棋种实测](docs/m5-validation.md)包含 CLI 参数、数据目录与晋级门槛。安装版训练组件与开发环境相互独立。

### 导入、导出和自定义模型

只下棋的桌面端无需安装训练组件。打开「训练与模型」，选择棋种，在目标版本旁点「导出模型」→「打开文件夹」。也可以从「训练记录」的模型详情导出。默认保存到 `runs/exports/xiangqi` 或 `runs/exports/chess`。若设置了 `CHESSALPHA_DATA`，则保存在该目录下的 `exports/<棋种>`。导出文件只含推理权重，不含训练数据和续训检查点。

在「训练与模型」中选好棋种，点「选用模型 → 导入模型」。选择可信的单文件 `.onnx` 或 `.nnue`（最大 512 MiB）。引擎会检查棋种并在开局局面试运行，验证通过后保存独立副本。点「选用」并新开一局即可使用。要切换到旧版本，直接在对应版本旁点「选用」。导入不会改动当前对局。

- **外部策略模型**可使用任意内部网络结构，须符合 [v1 局面与动作编码](docs/m4-validation.md#网络与部署)。输入和输出均为动态批次的 float32 张量。输入名为 `planes`，输出为未做 softmax 的 `logits` 和范围为 [-1, 1] 的行棋方 `value`。ONNX 自定义元数据必须包含下表的 `chessalpha` 值。使用 PyTorch 时，可让模型设置 `variant` 属性并返回 `(logits, value)`，再调用 `chessalpha.training.policy.export(model, path)` 写入元数据并校验。
- **外部 NNUE** 支持项目的 CA-NNUE v1、v2、v3 格式，可用于对弈或教师标注。默认结构继续导出 v1。自定义基础结构导出 v2，Pikafish 风格导出 v3。接收端需支持相应版本，无法直接加载 Pikafish 官方权重。

| 棋种 | planes | logits | value | chessalpha |
|---|---|---|---|---|
| 中国象棋 | N×66×10×9 | N×8100 | N×1 | ca-pv-v1-xiangqi |
| 国际象棋 | N×60×8×8 | N×4184 | N×1 | ca-pv-v1-chess |

在「策略与价值」或「自博弈训练」主面板的「残差块类型」中，可直接切换 ResNet 和 SE-ResNet。选择 SE-ResNet 后可修改 SE 压缩比。展开「高级设置与预设 → 策略网络结构」可调整主干通道数、残差块数、两个输出头的通道数及价值头隐藏层宽度。默认依次为 64、6、8、2、128。续训会沿用初始权重的结构。想更换结构时勾选「不继承初始权重，从头训练新网络」。外部 ONNX 只有推理图，可以用它生成棋谱，再用此选项训练新网络。勾选「下轮使用上一轮实验模型」后，新网络的权重会继续传给下一轮。

命令行小规模示例（需要下文的训练依赖和原生库）。导出已有的 `weights.pt` 或 `train.pt` 时使用 `python -m chessalpha.training.policy xiangqi output.onnx --checkpoint 文件路径`，网络尺寸自动识别。

```bash
uv run --locked --group cuda python -m chessalpha.training.league --variant xiangqi --kind rounds --root runs/custom --device cuda --amp --bootstrap --fresh-policy --model-channels 32 --model-blocks 3 --policy-channels 4 --value-channels 2 --value-hidden 64 --rounds 2 --games 4 --simulations 16
```

### 训练和使用 NNUE

打开「训练与模型 → 局面评估」，选择「基础 NNUE」或「[Pikafish 风格](docs/training-parameters.md#pikafish-风格网络)」，再点「修改结构」。新架构支持镜像王位、攻防特征、按子力选择输出头、成对相乘、双激活、跳连、PSQT 和隐藏层量化感知训练。两种棋均可调整每视角累加器宽度和一至两层隐藏层，界面同步显示拼接后的结构及权重体积。默认每视角 256 维，拼接后为 512 → 32 → 1。详见[自定义 NNUE 结构](docs/training-parameters.md#自定义-nnue-结构)。

根目录 `.venv` 用于编译、标注和训练，`desktop/src-serpens/.venv` 仅运行桌面端。两个环境都由 uv 管理。以下示例使用 CPU，若需 NVIDIA CUDA 12.6 版 PyTorch，将命令中的 `--group train` 统一替换为 `--group cuda`，设备选择 `--device cuda` 或 `auto`。两个组互斥。执行普通 `uv sync` 会移除未选中的训练依赖。

```powershell
uv sync --locked --group train
uv run --locked --group train python -m chessalpha.build --test
uv run --locked --group train python -m unittest discover
foreach ($v in "chess","xiangqi") {
    uv run --locked --group train python -m chessalpha.training prepare $v "examples/$v.jsonl" "runs/$v.cashard" --depth 2 --threads 2 --valid 0
    uv run --locked --group train python -m chessalpha.training train $v "runs/$v.cashard" "runs/$v.pt" --device cpu --epochs 80 --save-epochs 20
    uv run --locked --group train python -m chessalpha.training export "runs/$v.pt" "runs/$v.nnue"
    uv run --locked --group train python -m chessalpha $v --nnue "runs/$v.nnue" --search 3 --threads 2
}
```

每个示例仅含六个局面，用于验证过拟合。正式训练请换用独立棋谱并保留验证集。训练命令追加 `--resume` 并提高 `--epochs` 即可继续。用 `--save-every 500` 每 500 个优化步骤额外保存一次断点。可用 `prepare --teacher 路径` 让已导出的同棋种模型参与教师搜索。详细格式、切分与验收结果见 [M3 使用与验证](docs/m3-validation.md)。

桌面端在启动时读取以下可选变量。仅设置一个时，另一个棋种仍使用基础评估。模型不兼容时启动报错。清除对应变量并重新启动即可恢复基础评估。

```powershell
$env:CHESSALPHA_CHESS_NNUE = (Resolve-Path runs/chess.nnue).Path
$env:CHESSALPHA_XIANGQI_NNUE = (Resolve-Path runs/xiangqi.nnue).Path
npm.cmd --prefix desktop run dev
```

### 并行 MCTS 与策略价值模型

首次体验可以不安装 PyTorch。明确传入 `--bootstrap` 后，引擎使用均匀先验和静态估值。以下两条命令分别演示对弈 B+D 和单步自博弈 B。

```powershell
uv run --locked python -m chessalpha chess --mode hybrid --bootstrap --threads 4 --simulations 256
uv run --locked python -m chessalpha xiangqi --profile selfplay --bootstrap --threads 4 --simulations 256
```

使用 ONNX 模型时，先选好根环境的依赖组。下面的 `cuda` 可换成 `train`。仅部署已有模型时可选 `policy` 组编译，无需训练依赖。编译会将 ONNX Runtime 动态库放在引擎库旁，桌面 venv 不需要安装 PyTorch 或 ONNX Runtime 的 Python 包。

```powershell
uv sync --locked --group cuda
uv run --locked --group cuda python -m chessalpha.build --test
foreach ($v in "chess","xiangqi") {
    uv run --locked --group cuda python -m chessalpha.training.policy $v "runs/$v.onnx" --init-seed 42
    uv run --locked --group cuda python -m chessalpha $v --policy "runs/$v.onnx" --threads 4 --simulations 128 --search 3
}
$env:CHESSALPHA_CHESS_POLICY = (Resolve-Path runs/chess.onnx).Path
$env:CHESSALPHA_XIANGQI_POLICY = (Resolve-Path runs/xiangqi.onnx).Path
npm.cmd --prefix desktop run dev
```

`--init-seed` 生成随机模型，仅用于验证。导出训练过的 `PolicyValue.state_dict()` 可改用 `--checkpoint 文件路径`。策略模型与 NNUE 可同时启用，前者输出先验和价值，后者用于 B、D 及独立 Alpha-Beta。桌面搜索设置可选择自动、B+D、纯 PUCT 或独立 Alpha-Beta，也可显式启用无权重引导。详见 [M4 参数、边界与验收](docs/m4-validation.md)。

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

参阅 [M1 规则验收](docs/m1-validation.md)、[M2 搜索与桌面验收](docs/m2-validation.md)、[M3 训练与部署验收](docs/m3-validation.md)、[M4 融合搜索验收](docs/m4-validation.md)、[M5 自博弈训练验收](docs/m5-validation.md)和[当前 C 头文件](native/include/chessalpha.h)。

## 架构与后续设计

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
