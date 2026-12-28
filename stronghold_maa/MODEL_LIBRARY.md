# 模型管理指南

[公开目录](https://github.com/bluenight258/arknights-stronghold-models) · [下载组件](https://github.com/bluenight258/arknights-stronghold-models/releases) · [回到源码运行指南](../README.md#开发者源码运行指南)

首次使用请安装主程序依赖。模型库处理决策模型，OCR、游戏资源与模拟器连接沿用原流程。安装和校验无需连接游戏。

## 作战台

[当前公开目录](https://github.com/bluenight258/arknights-stronghold-models/releases/tag/models-v0.8.37-2.8.01-r3)提供 9 个模型包和 10 个配置，涵盖 AlphaArk 和 MetaV3。旧目录中已下架的三款 Tiny3 不再出现在列表中。升级保留原文件和登记记录，旧预设请重新选用其他模型。

1. 打开模型选择框右侧的 **模型库**，也可以从 **局内详情 → 模型库** 进入。
2. 本分支的作战台启动时自动检查 GitHub，窗口可见时每 30 分钟检查一次。点 **检查更新** 可立即刷新。已发布的 0.8.37 原包仍需手动检查正式目录。
3. 按名称、引擎或 ID 搜索。点击 **安装** 后，程序复用已校验的组件，下载剩余文件。遇到网络中断可以重试，已缓存的完整组件会保留。
4. 点击 **选用**。V4 阿米娅特化 S62 IT64（alphaark_carry_v4_amiya）和复奏特化 S54 IT24（alphaark_carry_v4_bonus）可独立安装并同时保留。单人和联机沿用各自的选择记录。MetaV3 一次安装提供上限版、兜底版两个入口。
5. **校验** 检查本机模型和配套文件。安装过多个版本后，可切换至保留在本机的版本。运行中请先停止实机任务。

### 识别模型更新

- **可更新** 显示已安装的正式包与云端版本，例如 `1 → 2`。**模型包** 中的 **新上架** 表示正式目录新增了模型。只有点 **安装** 或 **更新** 才会下载权重。自动检查不会切换当前模型。
- **社区** 单独展示[社区权重清单](https://github.com/bluenight258/arknights-stronghold-models/blob/main/community/weights_manifest.json)。新收录或版本、权重文件有变化时，模型库入口会亮红点。点击 **社区动态标为已读** 可清除这批提醒，正式包的可用更新仍保留。仅修改说明或重新生成时间不会重复提醒。
- 社区条目可查看适配要求和复制项目地址。标有 **已有同源权重** 的条目可以定位到本机登记的模型。需要其他引擎或用于视觉识别的模型不能直接用于作战决策。
- 自动检查仅读取公开的 `v4/catalog.json` 和 `community/weights_manifest.json`，不上传模型文件、配置或设备信息。某个来源失败时保留其上次有效清单，5 分钟后重试。两个来源分别校验。窗口隐藏期间暂停定时请求，恢复显示时补查到期的目录。
- 完全离线使用时，可以在启动前设置环境变量 `STRONGHOLD_OFFLINE=1` 关闭自动检查。点击 **检查更新** 仍会主动联网。模型库的本地导入、校验和选用不需要连接 GitHub。

如果原来已有同版本文件，点 **核验并登记** 可保留原件并建立本机记录。文件有差异、缺失，或模型目录中混入额外文件时拒绝替换。请先备份并把该模型完整移至其他目录，或直接在一份新的源码目录试用。原有手工安装的受支持原生模型仍可使用。通用 ONNX 请通过「本地导入」登记。

## 选择程序版本

**程序更新** 从[主仓库的 GitHub Releases](https://github.com/bluenight258/arknights-stronghold-ai/releases)读取程序版本。程序版本仍需手动检查。**模型库** 独立检查模型目录，不会自动安装程序或模型。

1. 点作战台右上角 **程序更新**。小窗口也可以从 **设备与偏好 → 程序更新** 进入。点 **检查更新**，选定程序版本，查看适用游戏版本、发布日期和更新说明，再选择安装包或便携 ZIP。
2. 确认下载。可在下载期间取消。文件放在用户主目录下的 `Downloads/StrongholdAI/<发布标签>/`，按 GitHub 发布记录核对大小及 SHA-256，不覆盖已有同名文件。
3. 停止实机任务，备份预设和模型库。再次确认后程序会复核文件。Windows 安装包会启动安装向导，请使用新的空目录。便携 ZIP 仅解压到新建的 `Portable` 目录，需要手动启动。选择历史版本时也请保留原程序和数据。

列表从最近 100 条发布记录中筛选带有 SHA-256 和受支持文件名的 Windows x64 正式包。草稿、预发布和纯模型附件不显示。历史完整版可能内置已下架模型，也可能没有上述入口。同一版本号的完整版与按需版功能可能不同，请核对下载内容。

## 本地导入

打开 **模型库 → 本地导入**，选择以下任意一种文件。

- 选择单个 `.shmodel` 包。预览会显示名称、作者自述、版本、文件和整包 SHA-256。与作者通过可信途径提供的摘要核对后，再按 **确认导入**。
- 选择一个 `.onnx`，需要配套网络时同时选中同名 `.facing.npz` 和 `.item.npz`。检查 ID、版本号和适用玩法。只选主模型会按不带附属网络的版本安装。

文件经本机回环连接交给本地服务处理，无需 GitHub 账号，不会上传到公开库。确认后会用 CPU 试运行模型。文件摘要有助于发现损坏或变动，作者字段由打包者填写，两者都无法证明来源可信。不要导入来历不明的文件。

本地模型统一使用 `local_` 前缀，不占用公开模型的 ID。不同作者请选用不同 ID，例如 `teamname_demo`。相同 ID、不同版本可以离线切换。相同版本若文件内容不同会中止。默认单人和联机均可选用。可限定为「仅单人」或「仅联机」，模型只出现在支持的分区。旧包未标注时按通用处理。请先确认作者使用了对应的游戏规则和动作语义。

## 命令行

在源码根目录运行。Windows 便携包可用包内的 `runtime\python\python.exe` 代替 `python`。下面的示例命令各自独立。

```powershell
python -X utf8 stronghold_maa/model_library.py sync
python -X utf8 stronghold_maa/model_library.py list
python -X utf8 stronghold_maa/model_library.py install unified_metav3
python -X utf8 stronghold_maa/model_library.py verify unified_metav3
python -X utf8 stronghold_maa/model_library.py use unified_metav3 8.3.5.4
```

`list` 仅读取本机记录。在线 `install` 在首次使用时获取目录，此后使用最近一次成功同步的版本。更新前请运行 `sync`。用 `use` 指定 `versions` 列出的历史版本，无需联网。

### 离线安装

[R3](https://github.com/bluenight258/arknights-stronghold-models/releases/tag/models-v0.8.37-2.8.01-r3) 新增两个 V4 组件，沿用 [R2](https://github.com/bluenight258/arknights-stronghold-models/releases/tag/models-v8.3.5.4-2.8.01-r2) 的 11 个组件。把两版共 13 个组件 ZIP 和 R3 的 catalog.json、SHA256SUMS 放在同一个目录，保留文件名。只安装 V4 时，可只取 R2 的 shared-data.zip、runtime-alphaark_carry_v2.zip 和所需 V4 ZIP。离线安装只读取此目录和已校验缓存。首次离线使用支持 R2、R3，已登记高版本目录不能降级。

```powershell
python -X utf8 stronghold_maa/model_library.py install alphaark_carry_v23 --from-dir D:\StrongholdModels
```

组件按内容去重。一个 ZIP 可能只包含采购网络，也可能含有多个模型共享的文件。请使用安装命令还原路径。

### 导入可信的通用 ONNX

```powershell
python -X utf8 stronghold_maa/model_library.py import-onnx D:\AI\agent.onnx --id demo --version 1 --name 我的模型
python -X utf8 stronghold_maa/model_library.py verify local_demo
```

同目录的 `agent.facing.npz` 和 `agent.item.npz` 会随主模型一起检查。成功后在工作台点「重新扫描模型」。新训练结果使用同一 ID 和新版本号，回退示例为 `python -X utf8 stronghold_maa/model_library.py use local_demo 1`。

| 适配器 | 接口和限制 |
|---|---|
| `onnx` | V6、V7、V8 通用策略，支持观测与动作维度 879/28、1227/56、2119/56。安装前执行一次 CPU 推理，核对同名附属网络。|
| `alphaark` | Windows x64，使用受信任的 CPU 引擎。保留原始内部清单、配套表、权重和原有版本约束。只接受已适配的原生配置。|

### 打包和检查社区模型

以下示例从源码根目录操作。`pack-onnx` 会先校验并试运行，只打包主模型和同名的两个可选附属网络，输出文件需要尚不存在。命令打印整包摘要。发布前请检查来源、分发许可和模型内嵌元数据。

```powershell
python -X utf8 stronghold_maa/model_library.py pack-onnx D:\AI\agent.onnx D:\AI\demo.shmodel --id team_demo --version 1.0 --name 我的模型 --author 示例团队 --description 适用于单人及联机的V8策略
python -X utf8 stronghold_maa/model_library.py check-package D:\AI\demo.shmodel
python -X utf8 stronghold_maa/model_library.py import-package D:\AI\demo.shmodel
```

`pack-onnx` 和 `import-onnx` 均支持 `--play-mode both`、`--play-mode solo` 或 `--play-mode coop`。玩法限制保存在版本里，更改限制需换用新版本号。切回旧版时会恢复旧版的玩法和接口。实机启动前还会核对已登记的 ONNX 与附属网络的摘要。

`check-package` 在临时目录验证并执行一次推理，不写入模型库。`check-package`、`import-package` 均可在命令后加 `--sha256` 和作者提供的 64 位小写摘要。

`.shmodel` 是一个标准 ZIP，所有文件位于根目录。文件名严格限定为 `model.json`、`model.onnx` 和可选的 `model.facing.npz`、`model.item.npz`。采购网络依赖朝向网络。限单文件 256 MiB、解压总量 512 MiB、清单 8 KiB。清单字段如下。

| 字段 | 规则 |
|---|---|
| `schema`、`game`、`adapter` | 依次为数字 `1`、字符串 `2.8.01`、`onnx` |
| `id`、`version` | ID 使用小写英文、数字、下划线或连字符，首位是字母或数字，最多 46 位。版本可含大写英文和点，最多 64 位 |
| `name`、`description`、`author` | 名称最多 80 字符，描述最多 400 字符，作者最多 80 字符，可留空字符串 |
| `play_mode` | 可选字段，取值为 `both`、`solo` 或 `coop`，默认 `both` |
| `files` | 模型和附属网络的文件名到各自 SHA-256 小写摘要的映射，清单自身除外 |

公开模型库采用独立的发布流程。本地导入不会申请上架。提交评审时请说明游戏版本、训练和评测条件、适用模式、接口语义、许可与完整摘要，避免提交训练目录或个人截图。

### 通用 ONNX 接口

输入和输出各有两个张量，名称和各自的排列顺序可不同。按以下形状匹配，批次维需支持单条推理。输入宽度和动作数必须固定，与上表中的一组匹配。

| 张量 | 类型 | 形状 |
|---|---|---|
| 观测 | float32 | [批次, 观测维度] |
| 动作掩码 | bool、uint8、int32、int64 或 float32 | [批次, 动作数]，合法为 1，禁止为 0 |
| 动作分数 | float32 | [批次, 动作数]，分数越高越优先 |
| 价值 | float32 | [批次] 或 [批次, 1] |

导入、校验和实际推理使用同一个适配器。已安装版本的接口信息随版本存入 SQLite，可用 `list` 查看。此前登记的 ONNX 可通过「校验」补齐信息。未登记的旧模型仍保留原兼容路径。

通过输入输出检查只说明接口可用。模型还需要使用相同的特征、动作编码和适用模式。只导入来源可信的文件。训练用的 PyTorch 检查点需先导出为兼容格式。客户端不会按目录里的任意命令启动程序。

## 存储与恢复

以下路径都相对 `stronghold_maa/`。切换程序目录前请先停止任务并备份这两个目录。

- `model_library/models.sqlite3` 记录目录快照、安装版本、当前版本与切换事务。`model_library/objects/` 按 SHA-256 缓存文件，供其他模型及离线回退复用。
- `models/` 保持运行器原有布局。工作文件使用独立副本，修改一款模型不会连带改写历史权重或另一款模型。缓存与工作副本会同时占用磁盘空间。
- 先在临时目录校验，再持有与实机启动器相同的文件锁切换。切换中断后，下次写入模型库或启动实机任务时尝试自动恢复。请保留 `model_library/activation/`，恢复报错时不要手工删除。
- 模型库、安装目录和训练检查点均不应进入主仓库。若本地提交中已经跟踪权重，忽略规则不会清除它们。发布前请检查 `git diff --stat origin/main...HEAD` 及待推送历史。

## 构建按需版

在 Windows x64 发布环境中准备项目运行依赖、PySide6、OCR 文件、干员头像和原有桌面构建所需资源。干员头像位于 `stronghold_maa/data/operator_avatars/`，OCR 位于 `stronghold_maa/resource/base/model/ocr/`，可以从同版公开安装目录取得。按需版构建不读取开发目录中的 `models/` 或 `model_library/`。在仓库根目录运行以下命令。

```powershell
python -X utf8 stronghold_maa/scripts/build_portable_release.py --on-demand
python -X utf8 stronghold_maa/scripts/build_windows_installer.py dist/StrongholdAI-V0.8.37-OnDemand-Portable-win64.zip --makensis "C:\Program Files (x86)\NSIS\makensis.exe"
```

第二步可选，使用 NSIS 3 生成当前用户的安装程序。按需版独立命名，安装目录、开始菜单和卸载记录与同版本的完整版分开。安装程序只列出随包交付的文件，用户后来下载的模型和数据库不会加入卸载文件表。原有 `--full-experience` 构建继续提供内置模型版。

从新的可写目录启动，首次无需安装决策模型即可运行「离线自检」。也可以执行 `runtime\python\python.exe -X utf8 stronghold_maa/model_library.py selfcheck`，检查工作台及 OCR 文件，逐一校验已登记的模型，再确认它们可以在工作台中选择。无需连接设备。未登记的手工模型不在校验范围内。

## 程序发布约定

程序版本由 `stronghold_maa/VERSION` 统一提供，本次起采用 0.8.xx 三段测试版号，Windows 文件元数据自动补第四段零。0.8.37 及后续测试版排在旧 8.x 系列前面。旧版 8.3.6.0 仍需从列表手动选择 0.8.37。为新按需版准备 GitHub Release 时，标签格式为 `v<程序版本>-<游戏版本>`。例如，程序版本为 `0.8.37`、游戏版本为 `2.8.01` 时，标签为 `v0.8.37-2.8.01`。按需版的文件名如下。

- `StrongholdAI-V0.8.37-OnDemand-Setup-win64.exe`
- `StrongholdAI-V0.8.37-OnDemand-Portable-win64.zip`

以上为命名示例，实际文件以正式发布页为准。发布新程序版本时请使用新的版本号和标签，保留历史文件。发布者应核对构建产物、校验文件与 GitHub 记录的 SHA-256。内置更新器只接受主仓库中带有效摘要的已知程序文件，不运行发布说明里的链接。模型更新仍在独立仓库发布。

## 离线模型安装器

解压 `StrongholdAI-V0.8.37-Offline-Models-R3-win64.zip` 到单独的新目录。退出作战台，运行其中的 Models-R3-Setup，选择能直接看到 `runtime`、`stronghold_maa` 和启动脚本的程序目录。

- 选择 8.3.6.0 按需版时，安装器使用原有运行环境和经过校验的程序差异，在旁边生成 `StrongholdAI-V0.8.37-OnDemand-Portable`。请预留 2.2 GB。原目录的模型、预设和记录保持原样。新版只安装这次勾选的模型。
- 选择 0.8.37 按需版时，直接向该目录安装选中的模型。若同名文件被手动修改，安装器会停止，保留已有内容。各模型包独立校验和登记。中途发生错误后，先前已完成的包仍可使用。
- 安装完成后进入 0.8.37 目录运行「离线自检」和「启动桌面端控制台」，从模型库选择想用的配置。默认使用兼容渲染，也可用「启动桌面端控制台(硬件加速).bat」切换。

## 群内完整版

群文件统一提供一个带模型的完整版 ZIP，附上使用说明。新用户直接完整解压到新的可写目录，先运行「离线自检.bat」，再运行「启动桌面端控制台.bat」。打开「模型库」点「选用」即可，无需下载其他模型文件。已有同版本程序和全部模型的用户不必重复下载。GitHub 继续分别发布按需版和模型组件。

从同一版本的公开按需便携 ZIP、同名校验文件、完整公开模型目录和模型仓库的许可文件组装。脚本会在新的临时目录安装并逐个验证模型，生成全新的登记库。打包时只加入公开目录列出的文件、对应缓存、登记库、许可和说明。请勿从使用中的工作目录压缩分发。

```powershell
python -X utf8 stronghold_maa/scripts/build_full_portable.py --program dist/StrongholdAI-V0.8.37-OnDemand-Portable-win64.zip --assets release-r3 --notices D:\ModelRepo --out dist/group
```

发布前在新目录离线解压自检，核对「模型库」的已安装数量和各配置，至少在单人、联机各选用一次。发包时说明版本、适配的游戏版本、已包含模型、解压与启动步骤，以及相同版本是否需要重新下载。

## 给维护者

保留模型库根目录原有的 R2 目录供 8.3.6.0 使用。0.8.37 从 v4/catalog.json 获取 R3，避免旧客户端遇到无法识别的原生模型。构建 R3 时，将已校验的 R2 离线文件和两份获准发布的推理导出放在独立输入目录，运行下方命令。脚本只读取指定的经济网络、配置和摆位权重，并核对各自的 SHA-256。新发布只上传两个新增组件和 R3 目录、校验清单，共用组件依然由 R2 提供。验证发布文件后再更新模型仓库 v4 目录。

```powershell
python -X utf8 stronghold_maa/scripts/build_carry_v4_catalog.py --r2 release-r2 --runs exports --out release-r3
```

制作 Windows 离线安装器时，需要已发布的 8.3.6.0 便携 ZIP、新版便携 ZIP 及其同名校验文件、完整 R3 组件目录、模型仓库的声明文件和 NSIS。以下示例从主仓库根目录执行。

```powershell
python -X utf8 stronghold_maa/scripts/build_offline_models.py --previous dist/StrongholdAI-V8.3.6.0-OnDemand-Portable-win64.zip --program dist/StrongholdAI-V0.8.37-OnDemand-Portable-win64.zip --assets release-r3 --notices D:\ModelRepo --out dist/offline --makensis "C:\Program Files (x86)\NSIS\makensis.exe"
```

以下是从已审核的旧安装包重建基础目录的方法。

[目录描述示例](https://github.com/bluenight258/arknights-stronghold-models/blob/main/release.json) 与 [生成的目录](https://github.com/bluenight258/arknights-stronghold-models/blob/main/catalog.json) 在独立模型仓库。Git 中仅维护说明、目录和校验值。ZIP 上传到该仓库的 Releases。

1. 准备审查过的发布目录和逐文件 SHA-256 清单，键为 `stronghold_maa/models/...`，值为小写摘要。核对来源、许可、声明和对应源码。不要将训练工作区直接作为发布输入。
2. 编辑 `release.json`，递增 `sequence`，填写新标签、来源和模型描述。每个 ID 对应独立的版本，缺省时采用顶层 `version`。已有 ID 和版本号对应的文件应保持不变。新通用 ONNX 使用与文件名相同的小写 ID，不带扩展名。`local_` 仅供本机导入。
3. 从主仓库根目录生成发布资产。最后一个参数为新的空目录。

```powershell
python -X utf8 stronghold_maa/scripts/build_model_catalog.py D:\Public\stronghold_maa\models D:\Public\inventory.json D:\ModelRepo\release.json D:\Output
```

4. 校验生成目录和下载组件，在隔离环境逐项安装。先准备同标签 Release 并验证资产，再更新模型仓库默认分支的 `catalog.json` 和 `SHA256SUMS`，保留旧版本。
5. 新的原生程序和全新推理协议需要在主仓库审查。在 `agent/model_registry.py` 声明原生模型包与可选配置的映射（一个包可提供多种配置）。分别补充 `agent/model_catalog.py` 的信任约束、`agent/model_adapters.py` 的校验、实际运行器和路由测试。更新模型目录无法绕过现有原生权重或引擎校验。

本地回归命令为 `python -m pytest -q stronghold_maa/tests/test_model_library.py stronghold_maa/tests/test_policy_adapter.py stronghold_maa/tests/test_model_packages.py stronghold_maa/tests/e2e/test_local_models.py stronghold_maa/tests/e2e/test_workbench.py stronghold_maa/tests/test_program_updates.py stronghold_maa/tests/e2e/test_program_updates_ui.py`。完整离线回归套件还会使用未随源码分发的历史模型与截图。
