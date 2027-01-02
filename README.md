# Arknights Stronghold AI — 《明日方舟》卫戍协议 V0.8.45 (2.8.01) · 实机工作台与 RL 训练框架

> **本工具免费提供。** 请从[项目发布页](https://github.com/bluenight258/arknights-stronghold-ai/releases)领取，无需购买激活码或加入付费群。 [代码许可与模型使用范围](#许可证与声明)

> 基于 **AlphaArk 引擎实机适配 + PPO 强化学习 + 规则专家引擎 + MaaFramework + PySide6** 构建的《明日方舟》「卫戍协议：盟约」单人/联机实机全自动托管工作台与离线仿真训练框架，支持 **2.8.01（V3_1_1）** 版本数据。

---

## Windows 64 位使用指南

**V0.8.45 核心升级**　本版将内置唯一主槽 **啊噗噜派 0.7** 升级为 **Idea #25 全量修复 v4.3 三栖融合经济网 + Phase 2 战略蓝图规划师 102D v2（战力特质 + 小盟约 + 经济 EV，默认 `max_auto_bonds=3`）+ 部分预设自动补全**；新增工作台**「作战记录」**（胜率总览 + 逐回合复盘）、修复日志决策过滤正则与深思卡片布局溢出，并落地 `#32` 至 `#50` 共 **19 项实机丝滑操作与高危缺陷修复**（工作台保持零硬编码玩法限制）。**本版仅提供含模型完整绿色便携版 ZIP（不构建 EXE 安装程序）。**

### 1. 下载和启动

适用于游戏 2.8.01。旧版 [0.8.44](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v0.8.44-2.8.01) 与 [0.8.43](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v0.8.43-2.8.01) 仍可下载。

[V0.8.45 完整版便携 ZIP（含模型 · 推荐）](https://github.com/bluenight258/arknights-stronghold-ai/releases/download/v0.8.45-2.8.01/StrongholdAI-V0.8.45-FullExperience-Portable-win64.zip) · [SHA-256 校验文件](https://github.com/bluenight258/arknights-stronghold-ai/releases/download/v0.8.45-2.8.01/StrongholdAI-V0.8.45-FullExperience-Portable-win64.zip.sha256) · [V0.8.45 完整更新说明](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v0.8.45-2.8.01)

- **完整版便携 ZIP（本版唯一发行包）**　完整解压到新的可写短路径目录，先双击「模型自检.cmd」离线核对 159 项预装组件与啊噗噜派 0.7（v4.3 经济 + Phase 2 蓝图规划师 102D v2 + 142 干员目录 + V8-DeID 摆位）推理，再双击「启动桌面端控制台.bat」（抓包请使用「启动桌面端控制台(管理员·抓包推荐).bat」）。
- **从 0.8.37 至 0.8.44 更新**　点右上角「程序更新 → 检查更新」，选择 `V0.8.45` 便携 ZIP；下载校验后解压至新目录即可，保留旧目录与个人预设。

### 啊噗噜派 0.7 · 636 局官方最强态大样本跑分与三栖融合成果

#### 1) 636 局官方最强态评测（OFF 满血冲分 · `greedy=1` · `K=0`）

| 评测范围 | 局数 | 均分 | 中位数 | 存活率 | 死亡率 | 常规通关（FA） | 隐藏通关（HC） | 30 分以上 | 35 分以上 | 40 分以上 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 核心 4 策略（复奏 / 基金 / 阿米娅 / 监护） | 400 | **38.43** | **40.77** | **99.75%** | 0.25% | **96.25%** | **89.00%** | 92.25% | 86.25% | 61.25% |
| 全 59 个官方策略（每策略 4 局） | 236 | **34.29** | **39.51** | **97.03%** | 2.97% | **88.98%** | **73.31%** | 75.85% | 68.64% | 44.07% |
| **合并总计（636 局大样本）** | **636** | **36.89** | **40.47** | **98.74%** | **1.26%** | **93.55%** | **83.18%** | **86.16%** | **79.72%** | **54.87%** |

- **核心 4 策略分项（各 100 局）**：复奏 `band_bonus` **40.27**（99% FA / 95% HC）、私募基金 `band_fund` **38.78**（97% FA / 89% HC）、阿米娅 `band_amiya` **38.30**（98% FA / 91% HC）、重点监护 `band_takecare` **36.38**（91% FA / 81% HC）。
- **7 个未见留出策略（28 局）**：均分 **33.49**、存活 **96.43%**、FA **92.86%**、HC **67.86%**。

#### 2) v4.3 三栖融合经济网（Idea #25 全量修复 · 单权重零退化）

- **满血冲分（OFF）**：冻结满血冠军主干严格零漂移（`max_diff = 0.000000`），256 局闭环实测 **均分 38.43 / 存活 100.0% / 险地 96.88% / 绝境 90.62% / 35+ 胜率 83.59%**；
- **全量物理特征修复（零工作台硬编码玩法限制）**：内置 77 条需激活才叠层条件表、召唤物 `K_TOKEN` 归零不计入盟约叠层、双栖/奇迹唯一人头 `Ch4` 强保卡、强/弱连续偏好阈值 `0.15`、电表倒转正现金流买/卖通道、R7 买/卖滞回护栏及萨尔贡防误卖场上卡修复；
- **纯盟约与零样本预设实测**：零样本投资人激活 **87.5%**（57.9 层 / 均分 32.51）、零样本不屈 **62.5%**（109.5 层）、零样本乌萨斯/伊比利亚 **100%**；8 组零样本真血预设平均蓝图完成度 **75.7%**（OFF 仅 3.0%），其中 `fast6_unitonly` **88.2%**（0% 死亡）、`low_reroll_kjerag` **87.5%**（100% 激活）、`holdout_ursus` **84.3%**（100% 激活）。

#### 3) Phase 2 战略蓝图规划师 102D v2（战力特质 + 小盟约 + 经济 EV · 143K 参数）

- 默认自动规划上限升级为 `max_auto_bonds = 3`，支持**部分预设自动补全**（仅勾选少量干员未选盟约时自动调用 `complete_user_blueprint_with_planner` 补齐配套盟约与队友）；
- **7 组未见留出分队盲测（1,560 帧）**：小盟约 F1 由 v1 近 `0%` 暴涨至 **65.93%**，主盟约 Top-1 **90.51%**、Top-2 **97.37%**、核心干员 P@5 **71.05%**、留出上场判断 **99.44%**；
- **256 局真实引擎闭环（`max_auto_bonds = 3`）**：**均分 36.81 / 存活 99.22% / 险地 96.09% / 绝境 82.03% / 35+ 胜率 78.12%**（较 86D 版均分 +1.25、险地 +4.68%、35+ 胜率 +3.90%）；DirectML FP32 耗时仅 **`2.0 ms`**。

#### 4) 桌面端全新「预设与蓝图」工作台

- 顶栏「预设与蓝图」全面取代旧「摆位复盘」页，内置 **142 名常驻卡池干员** 检索、费用 / 盟约 / 战力特质筛选、1 张 / 满金（按实际 `merge_count` 适配星极 2 张合成等特例）、上场标记、目标商店本数（自动物理节奏 / 2–6 本）与一键锁定 AI 推荐核心；
- 右侧实时展示 Phase 2 规划师主路线、置信度、转阵记录、6 项资金缺口与命中率 KPI（完成度 / 缺牌 / 买牌 / 升本 / 期望 D 牌 / 本级加权命中）以及逐卡缺牌账本表。

**共用设置**　单人和联机共用引擎、基础模型、备选策略和摆位偏好。切换入口会改变大厅、轮选和观战流程。六选一会自动区分单排或双排，等待队友时不操作。

**联机自动连打**　先在游戏中选好联合模拟、难度和搜寻方式。在作战台选择「自动托管 → 联机模式」并打开「自动连打」，结算后会核对大厅按钮再搜寻队友。关闭连打后本局结算即停止。遇到重连或限制提示时请查看游戏并按提示处理。

**旧版用户**　没有「程序更新」入口时，请从上方下载。需要实验性 Node.js 抓包后端时，可使用 [V8.3.5.4 完整版](https://github.com/bluenight258/arknights-stronghold-ai/releases/tag/v8.3.5.4-2.8.01)。新按需版保留 OCR 和原生抓包，未捆绑 Node.js 后端。详见[模型与更新指南](stronghold_maa/MODEL_LIBRARY.md)。

**外部大模型接入**　从「对局设置」打开接入窗口。支持 Codex、Antigravity 和 Claude Code 的本地 MCP 配置，也可以直接连接兼容 Chat Completions 的 API。详见[接入和校准说明](stronghold_maa/README.md#作战台)。

V8.3.5.4 同时纳入可露希尔主题的抓包适配、单人空场恢复和移动回执自检。0.8.42 默认仅用未受影响的干员在原格保持原朝向尝试获取站位回执，每席每回合最多一次。站位回执不能确认买卖、装备或扣款。[查看模型与复核说明](stronghold_maa/README.md#模型与开局设置)

**联机六选一**　核对自己的顺位，跳过队友拿走的卡片，等待遮挡选项的动画结束。收到本机选卡回执后继续。淘汰后进入观战，等待结算。

**局中设置**　可以随时关闭自动刷角标。关闭自动连打会一并关闭刷角标，本局结束后停在战报页。缪尔赛思买后即卖默认开启，含免费领取。准备门槛默认关闭，点击日志上方的「决策顺序」可查看托管实际选择和跳过原因。[查看开关和生效条件](stronghold_maa/README.md#局中开关和决策顺序)

**自动刷角标**　在「作战台」选择「自动托管」，开局策略设为「自动」，打开「自动刷角标」即可连打。只有彩标算满级，金标、无标和 NEW 仍可刷。开关默认关闭。[查看选策规则](stronghold_maa/README.md#自动刷角标)

**拖动前收店**　抓包和 OCR 都会在自动拖动前确认商店已收起。需要重新看牌或买牌时会再展开，纯 OCR 下开合会更频繁。

**抓包复核**　原生抓包超时会按需检查卡位、余额、装备或详情。卡在选中状态时，核实原卡、价格和余额后只补一次确认。已经生效的操作不会重复执行。若手动调整过阵容，可点「强制继续」复核卖出请求。确认原请求失效后会按新库存重新决策，本回合暂停自动卖人。证据不足时继续等本人回执或下一回合。

**遇障强制继续**　新配置默认开启。无法核实的操作会跳过，必要时保留当前阵容直接就绪。画面被遮挡或触控通道断开时等待恢复。手动暂停、停止和就绪前暂停仍然有效。可在「人工接管」中分别调整强制继续和详情查名。

支持战斗推演的模型可在左侧「操作偏好」开启深度思考，滑动选择「保血」「均衡」或「叠层」。在「设备与偏好」调整推演预算。联机会为实际摆位和就绪预留时间。

MuMu 能识别但点不动时，先检查游戏是否被广告遮挡，再停止任务并改用「原生 ADB（兼容模式）」。

### 2. 选择实机模型

从「对局设置」选择基础模型，随后按需调整经济和摆位权重。[模型库](stronghold_maa/MODEL_LIBRARY.md)负责安装和验证。在两种模式下选择同一模型时共用文件。自动换模型只影响当局，下局恢复首选。

作战台会在启动时和窗口可见期间定期检查正式目录与社区权重清单。入口红点提示新动态。「可更新」列出正式包版本变化，「社区」可查看其他项目和适配要求。不会自动下载或切换权重。设置 `STRONGHOLD_OFFLINE=1` 可关闭自动检查，详见[模型管理指南](stronghold_maa/MODEL_LIBRARY.md#识别模型更新)。

0.8.42 默认选 AlphaArk 0.4.0。已保存的在架模型沿用上次选择。旧版的 Solo20 和智能自动路由退出选择器，偏好被禁时临时换模仍可单独开启。

| 模型标识 | 适用场景 | 说明 |
| :--- | :--- | :--- |
| `uabq_gf_split` | 单人、联机 | **啊噗噜派 0.7（V8.2-Champion-IT17 三栖融合经济 v4.3 + Phase 2 蓝图规划师 102D v2 + V8-DeID IT20 摆位）**：冻结主干零漂移（OFF 256 局 38.43 / 100% 存活），支持满血冲分、纯盟约叠层、零样本预设执行与部分预设自动补全。 |
| `alphaark_r4gain` | 单人、联机 | 幻雨之秋 · 0.4.0 R4gain 经济权重 + 官方 0.4.0 摆位。 |
| `alphaark_v040` | 单人、联机 | 官方 0.4.0 经济网络与 GenRS5 摆位，按对局选择层数表。 |
| `siracusa_v23` | 单人、联机 | 叙拉古与铃兰固定搭配。普通回合用 gen3，首领回合根据核心信息选 told1 或 lead2。 |
| `victoria_v1` | 单人、联机 | 固定保留维多利亚，选变形同构（变形者集群）。建议自选莫菲丝，作者以模拟评测为主。 |
| `metav3_split_d2` | 单人、联机 | MetaV3-Split D2，偏好复奏与阿米娅。兼容 GenRS4 时默认优先使用其摆位。 |
| `alphaark_rain_hs5` | 单人、联机 | 幻雨之秋高叠层经济权重，可选兼容的摆位。 |
| 本地导入 ONNX | 单人、联机 | 支持兼容的 V6、V7、V8 接口，可搭配朝向和采购网络。详见[导入说明](stronghold_maa/MODEL_LIBRARY.md#本地导入)。 |

> 兼容表示接口已接通。实战效果取决于训练分布、画面识别、触控延迟、队友和禁用组配置。使用 AlphaArk 系列时请关闭自定义预设阵容。联机可手动匹配后开启局内托管。

### 3. AlphaArk 上游出处与开源许可声明

- **引擎与权重出处**　[Archettto / AlphaArk](https://github.com/Archettto/alpha-ark/tree/74913c77c39fb62aa1d7f22954b843c08bc1e6d1) 提供游戏引擎、候选生成、经济及摆位网络。[v0.4.0](https://github.com/Archettto/alpha-ark/releases/tag/v0.4.0) 使用 `econ-v0.4.0`、`placement-v0.3.0.genrs` 和两种模式的叠层表。[v0.3.2](https://github.com/Archettto/alpha-ark/releases/tag/v0.3.2) 是旧版配置及权重的来源。
- **上游仿真规则与 V3_1_1 数据出处**：**[sganggs / Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa)**（搭配 AlphaArk 固定的 V3_1_1 数据补丁）。
- **许可证与非商业约定**：
  - AlphaArk 与 Stronghold-Protocol 的引擎代码按 **GPL-3.0-or-later** 提供；含该引擎的便携包随附对应的修改后 Rust 源码包（`AlphaArk-source.zip` 及多策略扩展补丁源码）、`LICENSE`、`NOTICE.md`、`upstream-LICENSE` 与 `upstream-NOTICE.md`。
  - AlphaArk 原版模型权重（`econ-v0.4.0`、`placement-v0.3.0.genrs`、`econ-v0.3.2`、`placement-v0.2.0.genrs`、`placement-scorer-v0.1.0.bin` 等）及其评测报告采用 **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** 许可。未经另行授权不得商用，包括将权重搭售或用于收费服务。转发时请保留原作者署名、许可和随附声明。
  - 本实机适配由社区制作，未经 AlphaArk 原作者或游戏官方背书；游戏角色、立绘、文本与静态数据的权利归原权利人所有。
  - **投机骰子处置**：官方游戏中装备「投机骰子」会消耗该装备并要求三选一替换当前策略，上游经济网络只在少数策略上训练、无法代选，因此上游 v0.3.2 默认禁止装备它（`SH_EQUIP_BAN=chess_item_5_06:chess_`）。本工作台在引擎和策略层都做了同样的限制，实机流程会跳过装备该物品；是否购买仍由模型排序决定。

---

## 作战台与核心特性

桌面端与 Web 端共用「作战台」。选好单人或联机入口和开局策略，按需开启「自动连打」，再启动托管。点「展开日志」查看运行记录，点「返回设置」收起。棋盘可从右上角打开悬浮窗。详见[作战台使用说明](stronghold_maa/README.md#作战台)。

使用[雷电 9 / 14](stronghold_maa/README.md#雷电-9--14) 时，开启本地 ADB 调试，在「设备与偏好 → 设备连接」选择「雷电 9 / 14（增强截图）」。多开时点选对应实例，再运行「画面自检」。夜神、蓝叠等模拟器可选择[通用 ADB](stronghold_maa/README.md#通用-adb)。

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
- **阵容预设与识别区域校准**
  - 「预设」支持按干员名和阵营选人、拖放候补与 `assist`/`strict` 双模式锁位。「校准」提供 AI 试读和手动区域调整。
- **零本地 PyTorch 推理**
  - 实机端仅依赖轻量 CPU 推理（AlphaArk CPU 进程 + `onnxruntime`），支持 MuMu 12（ADB `EmulatorExtras`）、雷电 9 / 14（增强截图与分段触控）、通用 ADB 与 PC 官服（Win32 `FramePool + Seize`）。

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
