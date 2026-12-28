# Arknights Stronghold AI — 《明日方舟》卫戍协议 V0.8.37 测试版 (2.8.01) · 实机工作台与 RL 训练框架

> **本工具免费提供。** 请从[项目发布页](https://github.com/bluenight258/arknights-stronghold-ai/releases)领取，无需购买激活码或加入付费群。 [代码许可与模型使用范围](#许可证与声明)

> 基于 **AlphaArk 引擎实机适配 + PPO 强化学习 + 规则专家引擎 + MaaFramework + PySide6** 构建的《明日方舟》「卫戍协议：盟约」单人/联机实机全自动托管工作台与离线仿真训练框架，支持 **2.8.01（V3_1_1）** 版本数据。

---

## Windows 64 位使用指南

V0.8.37 按需版带桌面作战台、悬浮窗、Python 和 OCR。可以直接运行纯规则脚本。要使用 AI 决策，请在作战台安装模型。程序和模型可以分别更新，均由你手动选择。

### 1. 下载和启动

[V0.8.37 安装版 EXE](https://github.com/bluenight258/arknights-stronghold-ai/releases/download/v0.8.37-2.8.01/StrongholdAI-V0.8.37-OnDemand-Setup-win64.exe) · [便携版 ZIP](https://github.com/bluenight258/arknights-stronghold-ai/releases/download/v0.8.37-2.8.01/StrongholdAI-V0.8.37-OnDemand-Portable-win64.zip) · [更新说明与 SHA-256](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v0.8.37-2.8.01)

1. 停止旧版任务，退出工作台并备份预设和模型。选择一个新的空目录安装 EXE 或完整解压 ZIP。保留旧目录，方便切回。
2. 从开始菜单运行「卫戍协议助手 V0.8.37 按需版 → 离线自检」。便携版依次双击「离线自检.bat」和「启动桌面端控制台.bat」。
3. 在「作战台 → 模型库」点「检查更新」，按需安装并选用模型。单人和联机分别记住选择。想换程序版本，点右上角「程序更新 → 检查更新」。

**0.8.37 测试版**　从 V8.3.6.0 更新时，请在「程序更新」下拉列表手选 V0.8.37。旧版会按数字把它列在历史版本后面。新版默认使用兼容渲染，提供「启动桌面端控制台(花屏兼容).bat」和「启动桌面端控制台(硬件加速).bat」两种启动方式。

**联机自动连打**　先在游戏中选好联合模拟、难度和搜寻方式。在作战台选择「自动托管 → 联机模式」并打开「自动连打」，结算后会核对大厅按钮再搜寻队友。关闭连打后本局结算即停止。遇到重连或限制提示时请查看游戏并按提示处理。

**旧版用户**　没有「程序更新」入口时，请先下载上面的按需版。需要预装决策模型和实验性 Node.js 抓包后端时，可使用 [V8.3.5.4 完整版](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.3.5.4-2.8.01)。新按需版保留 OCR 和原生抓包，未捆绑 Node.js 后端。详见[模型与更新指南](stronghold_maa/MODEL_LIBRARY.md)。

**V8.3.5.4 实机更新**　单人和联机的「通用 AI 模型」新增「AlphaArk · 四策略兜底 V2.3 IT64（999 层）」。推荐复奏、阿米娅、私募基金（小贾斯汀）和重点监护（华法琳）。原版兜底 V2 IT20、MetaV3 血狼版和兜底版、幻雨高叠层版仍可独立选择。工作台分别记住单人和联机选项，换策略不会更换权重。

V8.3.5.4 同时纳入可露希尔主题的抓包适配、单人空场恢复和移动回执自检。移动回执迟到时，每席每回合最多借用一次计划内的独立移动核对站位。交易、装备和余额仍需相应回执或局部画面证据。[查看模型与复核说明](stronghold_maa/README.md#模型与开局设置)

**联机六选一**　核对自己的顺位，跳过队友拿走的卡片，等待遮挡选项的动画结束。收到本机选卡回执后继续。淘汰后进入观战，等待结算。

**自动刷角标**　在「作战台」选择「自动托管」，开局策略设为「自动」，打开「自动刷角标」即可连打。只有彩标算满级，金标、无标和 NEW 仍可刷。开关默认关闭。[查看选策规则](stronghold_maa/README.md#自动刷角标)

**拖动前收店**　抓包和 OCR 都会在自动拖动前确认商店已收起。需要重新看牌或买牌时会再展开，纯 OCR 下开合会更频繁。

**V8.3.3 抓包复核**　原生抓包遇到回执超时会核对画面。涉及干员时按需点开详情查名，结合卡位、余额或装备判断结果。已经生效的操作不会重复执行。画面核实成功但抓包仍未同步时，本回合由 OCR 接续，后续回合同步后恢复抓包。修正了远见折扣、至简等干员重复减价、商店缩放和连续免费选牌的处理。

**遇障强制继续**　新配置默认开启。无法核实的操作会跳过，必要时保留当前阵容直接就绪。画面被遮挡或触控通道断开时等待恢复。手动暂停、停止和就绪前暂停仍然有效。可在「人工接管」中分别调整强制继续和详情查名。

AlphaArk 原版和低换位版沿用经济 v0.3.2、摆位 v0.2.0。原版、兜底 V2 与 V2.3、MetaV3 和幻雨支持普通回合的「深度思考」。在「设备与偏好 → 战斗推演摆位」可关闭或设置思考等级。自动档单人深入、联机快速，也可指定快速（40 次 / 1 秒）、均衡（160 次 / 4 秒）、深入（400 次 / 10 秒）。联机会为实际摆位和就绪预留时间。

MuMu 能识别但点不动时，先检查游戏是否被广告遮挡，再停止任务并改用「原生 ADB（兼容模式）」。

### 2. 选择实机模型

[当前模型库](https://github.com/bluenight258/arknights-stronghold-models)提供 9 个 AlphaArk 与 MetaV3 模型包，共 10 个配置。打开「作战台 → 对局设置」，先选单人或联机，再从对应下拉框选择模型。

本分支的作战台会在启动时和窗口可见期间定期检查正式目录与社区权重清单。入口红点提示新动态。「可更新」列出正式包版本变化，「社区」可查看其他项目和适配要求。不会自动下载或切换权重。设置 `STRONGHOLD_OFFLINE=1` 可关闭自动检查，详见[模型管理指南](stronghold_maa/MODEL_LIBRARY.md#识别模型更新)。

| 模型标识 | 适用场景 | 版本与说明 |
| :--- | :--- | :--- |
| **`alphaark`**<br>（原版 v0.3.2 · 推荐首选） | 单人 20 难 / 联机通用 · **已解除复奏锁定**（默认优先复奏 `band_bonus`，支持全策略） | 原版经济决策 `v0.3.2` + 站位生成 `v0.2.0` / 评分 `v0.1.0`（五阶自选池含莫菲丝/赤刃明霄陈），兼容旧版 `v0.3.1` 经济与 `v0.2.0` 摆位、`v0.3.0` 经济与 `v0.1.0` 摆位。沿用上游 V3_1_1 规则与战斗修正，实机默认跳过装备「投机骰子」；此前版本已完成多轮规程 20 难实机验收（含高难冰图 `m11`），v0.3.2 为新经济权重，实机表现以实际对局为准。 |
| **`alphaark_bloodwolf`**<br>（P2 速杀超叠新版 · 强力推荐） | 单人 20 难 / 联机通用 · **已解除复奏锁定**（原生直跑全策略，主打高叠层 + 速杀首领） | 升级至 **`p2_speedstack net_007` + P2 引擎**（解除 300 层观测硬截断至 999 层、屏蔽无效连携枚举、支持全策略直跑）。512 局配对盲测（真实摆位评分）：**R14 通关率 92.2% / R15 隐藏首领通关率 85.4% / 远见+奇迹双电表均值 209.7 层（P90 333 层、最高 525 层）**。 |
| **`alphaark_stable`** | 希望减少换位 | 采用原版经济与摆位组件，增加换位惩罚并抑制来回交换。 |
| **`alphaark_carry_v4_amiya`** | V4 阿米娅 S62 IT64 | 单人和联机。优先阿米娅、重点监护，独立经济和摆位权重。 |
| **`alphaark_carry_v4_bonus`** | V4 复奏 S54 IT24 | 单人和联机。优先复奏、私募基金，独立经济和摆位权重。 |
| **`alphaark_carry_v23`** | 四策略兜底 V2.3 | IT64 经济与摆位，原生 GELU 双网，999 层。支持单人和联机。 |
| **`alphaark_carry_v2`** | 原版 999 层兜底 V2 | IT20 经济和摆位权重，使用 GELU 双网。可搭配复奏或阿米娅。 |
| **`unified_metav3`** | MetaV3 血狼版（上限） | 保留原 3.19M 权重，支持 ReLU 和 999 层盟约输入。与 P2 血狼版分开列出。 |
| **`unified_metav3_carry`** | MetaV3 兜底版 V6.1 | 单独加载 IT24 权重，可手动切回上限版。 |
| **`alphaark_rain_hs5`** | 幻雨之秋高叠层 999 | 由幻雨之秋提供 hs-iter5 经济权重，沿用原版摆位。 |
| **本地导入 ONNX** | 单人、联机或两者 | 支持兼容的 V6、V7、V8 接口，可搭配朝向和采购网络。详见[导入说明](stronghold_maa/MODEL_LIBRARY.md#本地导入)。 |

> 表中的离线盲测数据来自仿真环境。实际对局还受画面识别、触控延迟、队友和禁用组配置影响。使用 AlphaArk 系列时请关闭自定义预设阵容。联机可手动匹配后开启局内托管。

### 3. AlphaArk 上游出处与开源许可声明

- **原始项目与推理权重出处**：**[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark)**（固定基于 commit [`7fe74d65d6de1d714be5e34b2bdf54d84c04758b`](https://github.com/Archettto/alpha-ark/tree/7fe74d65d6de1d714be5e34b2bdf54d84c04758b)，原始推理权重来自 **[AlphaArk v0.3.2 Release](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.2)**，站位生成器为 `placement-v0.2.0`、评分器为 `placement-scorer-v0.1.0.bin`），提供了核心游戏引擎、候选动作生成、经济决策网络、站位生成器与站位评分算法。上游 v0.3.2 只更新了经济模型 `econ-v0.3.2`，同时包含自 v0.3.1 起的引擎规则与战斗修正。
- **上游仿真规则与 V3_1_1 数据出处**：**[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)**（搭配 AlphaArk 固定的 V3_1_1 数据补丁）。
- **许可证与非商业约定**：
  - AlphaArk 与 Stronghold-Protocol 的引擎代码按 **GPL-3.0-or-later** 提供；含该引擎的便携包随附对应的修改后 Rust 源码包（`AlphaArk-source.zip` 及多策略扩展补丁源码）、`LICENSE`、`NOTICE.md`、`upstream-LICENSE` 与 `upstream-NOTICE.md`。
  - AlphaArk 原版模型权重（`econ-v0.3.2`、`placement-v0.2.0.genrs`、`placement-scorer-v0.1.0.bin` 等）及其评测报告采用 **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** 许可。未经另行授权不得商用，包括将权重搭售或用于收费服务。转发时请保留原作者署名、许可和随附声明。
  - 本实机适配由社区制作，未经 AlphaArk 原作者或游戏官方背书；游戏角色、立绘、文本与静态数据的权利归原权利人所有。
  - **投机骰子处置**：官方游戏中装备「投机骰子」会消耗该装备并要求三选一替换当前策略，上游经济网络只在少数策略上训练、无法代选，因此上游 v0.3.2 默认禁止装备它（`SH_EQUIP_BAN=chess_item_5_06:chess_`）。本工作台在引擎和策略层都做了同样的限制，实机流程会跳过装备该物品；是否购买仍由模型排序决定。

---

## 作战台与核心特性

桌面端与 Web 端共用「作战台」。选好单人或联机模式和开局策略，按需开启「自动连打」，再启动托管。主区显示实时日志与对局状态，棋盘可从右上角打开悬浮窗查看。「预设」「校准」「纠错」各有独立页面。详见[作战台使用说明](stronghold_maa/README.md#作战台)。

使用[雷电 9](stronghold_maa/README.md#雷电-9) 时，开启本地 ADB 调试，在「设备与偏好 → 设备连接」选择「雷电 9（增强截图）」。多开时点选对应实例，再运行「画面自检」。夜神、蓝叠等模拟器可选择[通用 ADB](stronghold_maa/README.md#通用-adb)。

- **多引擎决策大脑（单人 / 联机通用，单页秒切）**
  - **AlphaArk 系列**　可从模型库安装 `alphaark`（原版 v0.3.2，兼容 v0.3.1 和 v0.3.0）与 `alphaark_bloodwolf`（P2 速杀超叠新版），均已解除复奏锁定，纯 CPU 本地进程毫秒级推理。
  - **自选模型和纯规则引擎**。可在「模型库」中导入可信的 ONNX。无需模型即可使用 [gpt6.3Astra规则脚本](stronghold_maa/README.md#astra) 与[奈奈纯规则脚本](stronghold_maa/README.md#nana)。
  - **联机模式深度改造（体验态）**：支持 `mode_multi_abyss` 低延时管线、禁误进单人护栏、4 人轮选策略与有序备选顺位、6 选项动态悬赏/奖励布局聚类与置灰过滤，以及官方回合倒计时预算安全收口。
- **全自动实机闭环、高危格回核提速与锁策略保护**
  - **仅高危格回核·提速**：左侧「启动前重置记忆」旁新增一键开关（`board_verify_mode="high_risk"`），正常两帧确认或已现场核验的棋盘格跳过回合初重复点查，仅复核高危/异常格；回合初若 HUD 人口与场上记录不符则自动升级全量回核兜底。
  - **锁定人工策略刷**：勾选后人工指定开局策略优先级严格高于 AI / 备选顺位 / 强制继续，未刷到或被队友抢选即安全暂停，绝不私自改选。
  - 支持从结算页/大厅自动返回主页 → 独立模拟 → 开始模拟 → 禁用确认 → 自动选策 → R1–R15 隐藏首领全自动连打，内置跨日数据同步与今日配给弹窗自动处理；涵盖冰面低对比棋盘离场核验、干员查名顺手同步已穿戴装备与跨回合满装预拦截、被遮挡装备槽点查确认、首领关 `+0.5` 列透视偏移对齐、卖出触发免费选卡直通与状态自动对账自愈。
  - **遇障强制继续与安全遮罩开关**：控制台内置「关闭安全遮罩 · 遇障强制继续」开关（绿色便携版默认开启）与一键「强制继续（跳过卡点）」按钮，可在无人值守挂机遇到偶发遮罩或校验异常时自动清理残留弹窗/详情并继续推进或强制开打，同时随时支持切回严格安全暂停。
- **实时日志、棋盘悬浮窗与回放台**
  - 日志支持按决策、结算、警告和错误筛选，按 `/` 搜索内容或时间。向上滚动暂停跟随，保留当前位置，点击新消息提示回到最新一行。
  - 第 14、15 回合悬浮窗可识别右侧蓝色终点并调整路线、格子与朝向。按 `Ctrl+Shift+L` 解锁后可手动切换方位，换回合自动复位，仅影响显示。联机抓包缺少方位信息时，显示中的悬浮窗会低频读取前台游戏窗口做本地识别，不保存或上传画面。
  - 桌面悬浮窗在游戏上方显示路线与建议。作战台的「局内详情」可查看当前阵容、装备和最近的结算记录。
  - 内置 `live_log_visualizer` 本地日志可视化演示台，可实时追踪或导入历史 `.log` 逐回合复盘。
- **自定义「预设阵容」可视化摆阵与免打字记忆纠错**
  - 「预设」支持按干员名和阵营选人、拖放候补与 `assist`/`strict` 双模式锁位。「纠错」保留可编辑的棋盘，可按格修正干员和装备。
- **零本地 PyTorch 推理**
  - 实机端仅依赖轻量 CPU 推理（AlphaArk CPU 进程 + `onnxruntime`），支持 MuMu 12（ADB `EmulatorExtras`）、雷电 9（增强截图与分段触控）、通用 ADB 与 PC 官服（Win32 `FramePool + Seize`）。

---

## 目录结构

```text
arknights-stronghold-ai/
├── 一键启动卫戍V7实机桌面端.bat        # 源码运行入口：无黑框启动 PySide6 独立桌面控制台
├── 一键启动卫戍实机命令行.bat          # CLI 命令行交互直连入口
├── stronghold_maa/                    # 实机自动化代理 + Web 服务 + PRTS 桌面前端
│   ├── desktop_app.py                 # PySide6 (QMainWindow + QWebEngineView) 桌面外壳
│   ├── web_ui.py                      # 本地 HTTP/JSON 控制服务与 REST API
│   ├── run_live.py                    # MaaFramework 原生直连 CLI 启动器
│   ├── interface.json                 # MFAAvalonia Project Interface V2 声明
│   ├── frontend/                      # 实时日志与状态组件源码、构建与测试
│   ├── ui/                            # 工作台页面、开局配置、工具页与静态资源
│   ├── agent/                         # main / alphaark_* / onnx_brain / classic_shop / vision / geometry / actions
│   │                                  # 以及抓包桥接 packet_bridge.py / packet_adapter.py
│   ├── packet_sidecar/                # 可选抓包 sidecar（TypeScript + Node，需按 README 自行构建；dist/ 与 bin/ak-cap.exe 不入库）
│   ├── alphaark/                      # AlphaArk Windows CPU 适配源码（alphaark_cpu.rs）与离线自检脚本
│   ├── resource/                      # Pipeline JSON、流程模板图、61 策略头像库、OCR 词表
│   ├── scripts/                       # 绿色便携包构建审计脚本（build_portable_release.py）、AlphaArk 构建脚本等
│   └── tests/                         # 单元测试、Tier 5 对抗测试与 E2E 测试
├── live_log_visualizer/               # 本地实机日志可视化与逐局回放 Web 服务
├── nana_placement/                    # 独立纯规则摆位器、血狼规则代理与 AlphaArk 多策略微调脚本
├── stronghold_rl_ai/                  # V3_1_1 (2.8.01) 离线仿真环境、RulePolicy 与 V7/V8 PPO 训练管线
└── third_party/                       # （本地可选，已 gitignore）第三方开源参考库物理隔离目录
```

---

## 开发者源码运行指南

如果你不下载绿色便携包、希望直接从源码运行或参与开发：

### 1. 克隆仓库并安装依赖（Python 3.11 到 3.14，无需 PyTorch）

```powershell
git clone https://github.com/bluenight258/arknights-stronghold-ai.git
cd arknights-stronghold-ai
pip install -r stronghold_maa/requirements.txt PySide6
```

### 2. 准备模型与 OCR 资源

**选择程序版本**　新版作战台右上角点「程序更新 → 检查更新」，从[主仓库 Releases](https://github.com/bluenight258/arknights-stronghold-ai/releases)选择 Windows 安装包或便携 ZIP。下载后会核对 SHA-256，再次确认才会打开安装程序或解压到新目录。历史安装包可能没有更新入口。详见[选择程序版本](stronghold_maa/MODEL_LIBRARY.md#选择程序版本)。

**按需版与源码版可从[独立模型库](https://github.com/bluenight258/arknights-stronghold-models)按需安装。** 打开作战台模型选择框旁的「模型库」，点「检查更新」，安装后点「选用」。不启动游戏也可以完成安装和校验。现有完整安装包仍可离线使用，旧版本没有此下载入口。

```powershell
python -X utf8 stronghold_maa/model_library.py sync
python -X utf8 stronghold_maa/model_library.py install alphaark_carry_v23
python -X utf8 stronghold_maa/model_library.py verify alphaark_carry_v23
```

使用自训模型时，点「模型库 → 本地导入」，选择兼容的 ONNX 和同名附属网络，或打开可信的 `.shmodel` 模型包。可在本机切换版本，文件不会上传到公开库。打包、接口要求和离线安装见[模型管理指南](stronghold_maa/MODEL_LIBRARY.md)。

维护者可使用 [按需版构建命令](stronghold_maa/MODEL_LIBRARY.md#构建按需版) 单独生成含 OCR 和运行环境的桌面客户端。源码运行时，OCR 仍按下述方法单独准备。

- **复用旧版资源**　使用 [V8.3.5.4 完整安装包](https://github.com/bluenight258/arknights-stronghold-ai/releases/download/v8.3.5.4-2.8.01/StrongholdAI-V8.3.5.4-Setup-win64.exe)。从源码启动时，可从同版安装目录复制 `stronghold_maa/models/` 和 `stronghold_maa/resource/base/model/ocr/` 到对应位置。
- **V8 完整 ONNX / 4 人叠层 Wave 22 权重**：可在历史 **[GitHub Release `v8.0-2.8.01`](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.0-2.8.01)** 按需下载 `models_solo_v8_2801.zip`、`models_coop_wave22.zip` 与 `ocr_resource_ppocrv4.zip` 解压至仓库根目录。
- **纯规则零权重启动**：无需下载模型，在控制台「推理引擎」直接选 **奈奈纯规则脚本** 或 **Astra 规则脚本** 即可运行。

### 3. 启动控制台或命令行

- **独立桌面窗口**：双击 `一键启动卫戍V7实机桌面端.bat`，或执行 `python -X utf8 stronghold_maa/desktop_app.py`
- **浏览器 Web 模式**：`python -X utf8 stronghold_maa/web_ui.py --port 8765`
- **命令行直连（推荐 AlphaArk）**：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode auto --brain onnx --model alphaark
  ```
- **自行打包绿色便携版（带隐私安全审计）**：
  ```powershell
  python -X utf8 stronghold_maa/scripts/build_portable_release.py --complete
  ```

### 4. 可选抓包后端（Windows）

默认选择 OCR。控制台的「抓包加速」提供两种后端，选择会保存在本机并在下次启动任务时生效。

| 后端 | 使用条件 | 行为 |
| --- | --- | --- |
| 原生 · Python | 现有原生组件 | 支持自动、ETW、Npcap、离线回放和自定义源。无需 Node.js。 |
| Node.js · 实验 | V8.3.5.4 完整包内置运行时、辅助程序和数据 | 支持实机自动、ETW、Npcap。整备数据缺失或过期时回退 OCR。 |

用户选择 Node.js 时只启动该后端。程序会在启动前提示缺失的组件。结算后清除旧局状态，下一局继续使用已选策略和连打设置。仅在本地有权限的设备上使用。

- 用发行包可直接切换到「抓包加速 → Node.js · 实验」。使用 ETW 时请从管理员入口启动。安装包不安装 Npcap 驱动。
- 回执超时后点开详情查名、核实动作结果并交还抓包的流程适用于原生后端。Node.js 后端使用快照和画面识别。
- 从源码运行 Node.js 后端时，先按[组件说明](stronghold_maa/packet_sidecar/README.md)准备依赖。命令行可使用下列参数启动只读自检。

```powershell
python -X utf8 stronghold_maa/run_live.py --mode check --perception-mode packet_fast --packet-engine node --packet-source live://auto
```

- 原版 AlphaArk 支持 v0.3.2、v0.3.1 和 v0.3.0，低换位版支持 v0.3.2 和 v0.3.0，血狼和变形者继续使用原有专用组件，详见[模型版本与校验](stronghold_maa/alphaark/README.md)。

---

## 离线自检与单元测试

- **AlphaArk 离线自检**（无需连接模拟器）：
  ```powershell
  python -X utf8 stronghold_maa/alphaark/selfcheck.py
  ```
- **桌面端无头冷启动自检**：
  ```powershell
  python -X utf8 stronghold_maa/desktop_app.py --headless --port 0
  ```
- **运行实机代理全量单元测试**：
  ```powershell
  cd stronghold_maa
  python -X utf8 -m unittest discover -s tests -p "test_*.py" -q
  ```
- **查看预测-实战校准账本**（默认写入 `stronghold_maa/debug/battle_calibration.jsonl`，可用 `SH_BATTLE_CALIBRATION_PATH` 改路径或设为 `0` 关闭）：
  ```powershell
  cd stronghold_maa
  python -X utf8 -m agent.battle_calibration
  ```
- **生成/对比真实录包战斗推演回归基线**：
  ```powershell
  cd stronghold_maa
  python -X utf8 -m agent.battle_sim_regression debug/live_capture --seeds 3 --write-baseline debug/battle_sim_baseline.json
  python -X utf8 -m agent.battle_sim_regression debug/live_capture --seeds 3 --compare debug/battle_sim_baseline.json
  ```

---

## 许可证与声明

项目原创程序代码采用 [GNU AGPLv3](LICENSE)（`AGPL-3.0-only`）。分发可执行程序时须依协议提供对应源码。修改后提供远程交互服务时，所有远程用户都应能从显著入口免费获取运行版本的对应源码。

项目发布页提供的版本永久免费。AGPL 允许合规收费，AlphaArk 原模型权重和评测报告另受 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 限制。请勿将含这些权重的安装包用于未经授权的商业转售。

已有独立许可的代码、依赖、模型及游戏素材保留原有条款。GPLv3 与 AGPLv3 可以组合使用，各部分仍遵守各自许可。详见 [许可与署名](NOTICE.md) 和 [GPLv3 正文](LICENSES/GPL-3.0.txt)。

感谢 [YifanHere 的 PR #16](https://github.com/bluenight258/arknights-stronghold-ai/pull/16)。该贡献及其改编的抓包组件保留 GPL-3.0-or-later。另见 [抓包模块说明](stronghold_maa/packet_sidecar/NOTICE.md)、[AlphaArk 说明](stronghold_maa/alphaark/NOTICE.md) 与 [上游声明](upstream-NOTICE.md)。

网页构建步骤见[前端说明](stronghold_maa/frontend/README.md)。原生采集器的[对应源码](stronghold_maa/native/stronghold_cap/ak-cap.c)及编译参数随仓库提供。 可选 Node.js 后端的源码与依赖版本见[独立构建说明](stronghold_maa/packet_sidecar/README.md)。

## 致谢与声明

- **AlphaArk 引擎与原始权重**：致谢 **[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark)**（v0.3.2，代码 GPL-3.0-or-later，模型权重 CC BY-NC 4.0）与 **[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)**（GPL-3.0-or-later）；
- **抓包 sidecar 上游**：致谢 **[c-x-b / arknights-live](https://github.com/c-x-b/arknights-live)**（v0.2.8，GPL-3.0-or-later）；
- **实机底层与识别**：基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework)、[MaaAgentBinary](https://github.com/MaaXYZ/MaaAgentBinary) 与 PP-OCRv4（Apache License 2.0）；
- **静态游戏数据参考**：2.8.01 静态游戏数据参考自上游社区项目（StrongholdAssistant / ASP Assistant / ArknightsGameData），本仓库不包含任何第三方完整仓库副本；
- 本项目是非官方同人工具，未经游戏官方背书。请遵守游戏及相关平台服务条款。
