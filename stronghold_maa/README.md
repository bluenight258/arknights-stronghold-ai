# StrongholdMAA — 卫戍协议 V7 (2.8.01) 实机自动化代理

本项目基于 **MaaFramework** 与 **ONNX Runtime** 构建《明日方舟》「卫戍协议：盟约」实机自动化代理，完整适配 **V7（1227 维观测 / 56 维动作逐格选位）** 与 **2.8.01 版本数据**（向下兼容 V6 `879/28` 与纯规则专家引擎），并提供 CLI 直连、本地 Web 控制台及 MFAAvalonia 接口三种使用方式。

## 核心能力
- **零本地 PyTorch 依赖**：通过 [`agent/onnx_brain.py`](agent/onnx_brain.py) 使用 `onnxruntime` 在 CPU 上毫秒级推理十阵营 V7 专精模型与通用兜底模型 `models/best.onnx`，未加载模型或切到 `rule` 模式时无缝使用 2.8.01 `RulePolicy / TeacherPolicy` 纯规则引擎；
- **完整适配 2.8.01 版本数据**：同步最新干员池与商店出池过滤（`inShopPool` 剔除已出商店卡池的 `乌有` / `矩`，支持新增 `截云` / `诗怀雅` / `镜匠`）、新增开局策略（`band_kjerag2`「不融信念(耶拉)」、`band_clementia`「崇高牺牲(克莱门莎)」、「打包速递(拜松)」`band_closeout`），并验证 `m12` 无高台地形边界安全；
- **默认不避开任何阵营**：已取消早期的「默认避开阿戈尔」设定（`DEFAULT_AVOID_COVENANTS` 为空），需要避开特定核心阵营时可通过前端多选或 `--avoid-covenants` 参数按需配置；
- **MuMu 12 / PC 官服原生低延迟接入**：在 [`interface.json`](interface.json) 与 [`run_live.py`](run_live.py) 中支持 MuMu 12（ADB `EmulatorExtras`，约 10ms/帧）与 PC 官服桌面端（Win32 `FramePool + Seize`），内置 `D` 刷店 / `X` 卖牌快捷键与纯触控降级；
- **严格地形与站位规则 + AI 记忆热覆盖**：复用 `TacticalPlacer` 与单应矩阵投影（[`agent/geometry.py`](agent/geometry.py)）遵守高台/地面/封锁格/4 种特殊地形与飞行对空规则，并支持 `apply_memory_override` 与同回合防 OCR 冲刷锁。

---

## 快速上手

### 1. 安装依赖并同步 5090 V7 模型
1. 双击 [`scripts/install_agent_deps.bat`](scripts/install_agent_deps.bat) 安装 `maafw`、`onnxruntime`、`opencv-python`、`numpy` 等运行依赖；
2. 双击 [`scripts/sync_model_from_5090.bat`](scripts/sync_model_from_5090.bat) 从 5090 拉取 Wave 16 (2.8.01 精修) 与 Wave 14/15 十阵营 V7 模型及 `models/best.onnx`。

### 2. 三种启动方式
- **命令行直连（[`run_live.py`](run_live.py)）**：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode dry --model auto
  python -X utf8 stronghold_maa/run_live.py --mode auto --model models/ursus_v7_grid.onnx
  ```
- **本地 Web 控制台（[`web_ui.py`](web_ui.py) + [`ui/index.html`](ui/index.html)）**：可视化设备探测、策略与避开阵营设置、实时画面叠加层与 AI 记忆纠错；
- **MFAAvalonia 外壳（[`interface.json`](interface.json)）**：将本目录接入 MFAAvalonia，选择 **V7 强化学习 ONNX 模型** 或 **纯规则专家引擎** 后启动任务。

## 目录结构
```text
stronghold_maa/
├── run_live.py                      # MaaFramework 原生直连 CLI 启动器（V7 / 2.8.01）
├── web_ui.py                        # 本地 HTTP/JSON 控制服务与 REST API
├── ui/
│   └── index.html                   # PRTS 控制台单页前端
├── interface.json                   # Project Interface V2（MFAAvalonia 菜单与选项声明）
├── resource/base/pipeline/
│   └── stronghold.json              # MaaFramework 原生 Pipeline + OCR 节点
├── agent/
│   ├── main.py                      # AgentServer 入口与主控调度器
│   ├── geometry.py                  # 官方 16:9 透视单应矩阵投影 + 展开/收起镜头补偿 + 定朝向向量
│   ├── vision.py                    # MaaFramework 原生 OCR + 商店/备战/装备/详情栏视觉识别
│   ├── actions.py                   # MaaFramework 原生原子触控与快捷键（支持 dry_run）
│   └── onnx_brain.py                # onnxruntime V7/V6 推理 + 影子环境同步 + 记忆热覆盖
├── models/                          # 十阵营 V7 模型与通用兜底模型 best.onnx
├── scripts/                         # 一键装依赖 & 从 5090 同步十阵营 V7 模型脚本
└── tests/test_stronghold_maa.py     # 全链路离线单元测试
```
