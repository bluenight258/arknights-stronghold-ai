# StrongholdMAA — 卫戍协议 V8/V7 (2.8.01) 实机自动化代理

本项目基于 **MaaFramework**、**ONNX Runtime** 与 **PySide6** 构建《明日方舟》「卫戍协议：盟约」实机自动化代理，完整适配 **V8（2119 维 96-Token 观测 / 56 维逐格选位动作）**、**V7（1227 维 / 56 动作）** 与 **2.8.01 (`act3autochess@V3_1_1`) 官方数据**（向下兼容 V6 `879/28` 与纯规则专家引擎），并与任何第三方参考仓库完全解耦、100% 自包含可独立运行。

## 核心能力
- **零本地 PyTorch 依赖**：通过 [`agent/onnx_brain.py`](agent/onnx_brain.py) 使用 `onnxruntime` 在 CPU 上毫秒级推理 V8/V7 通才、十阵营联机/单人专精模型与 `pivot_coop` 动态转型接力，未加载模型或切到 `rule` 模式时无缝使用 2.8.01 `RulePolicy / TeacherPolicy` 纯规则引擎；
- **完整适配 2.8.01 版本数据与召唤物处理**：内置全部官方干员、装备、盟约、地图、波次与 35 项召唤物档案（`stronghold_rl_ai/data/summons.json`），支持整备区召唤物自动识别、防误卖保护与回合末自动补摆；
- **回合末棋盘闭环复核与主动修复**：针对本回合操作过的棋盘格逐格核对实机干员名称，检出漏摆/换人失败/误摆后在有限预算内主动补摆或纠偏，防止影子状态与实机长期漂移；
- **默认不避开任何阵营**：`DEFAULT_AVOID_COVENANTS` 默认为空，需要避开特定核心阵营时可通过前端多选或 `--avoid-covenants` 按需配置；
- **MuMu 12 / PC 官服原生低延迟接入**：在 [`interface.json`](interface.json) 与 [`run_live.py`](run_live.py) 中支持 MuMu 12（ADB `EmulatorExtras`，约 10ms/帧）与 PC 官服桌面端（Win32 `FramePool + Seize`），内置 `D` 刷店 / `X` 卖牌快捷键与纯触控降级；
- **严格地形与站位规则 + 自定义预设 + AI 记忆热覆盖**：复用 `TacticalPlacer` 与单应矩阵投影（[`agent/geometry.py`](agent/geometry.py)），支持 [`agent/preset_store.py`](agent/preset_store.py) 预设锁位、[`agent/roi_store.py`](agent/roi_store.py) 自定义 ROI 与实时 AI 记忆热覆盖。

---

## 快速上手

### 1. 安装依赖
1. 双击 [`scripts/install_agent_deps.bat`](scripts/install_agent_deps.bat)（或执行 `pip install -r stronghold_maa/requirements.txt PySide6`）安装运行依赖；
2. 将模型权重放至 `models/`（及联机专精放至 `models/coop/`），或按需使用 [`scripts/sync_model_from_5090.bat`](scripts/sync_model_from_5090.bat) 同步训练机权重。

### 2. 四种启动方式
- **独立桌面端（推荐）**：双击仓库根目录 `一键启动卫戍V7实机桌面端.bat`，或执行 `python -X utf8 stronghold_maa/desktop_app.py`；
- **本地 Web 控制台（[`web_ui.py`](web_ui.py) + [`ui/index.html`](ui/index.html)）**：`python -X utf8 stronghold_maa/web_ui.py --port 8765`；
- **命令行直连（[`run_live.py`](run_live.py)）**：
  ```powershell
  python -X utf8 stronghold_maa/run_live.py --mode check
  python -X utf8 stronghold_maa/run_live.py --mode dry --model auto
  python -X utf8 stronghold_maa/run_live.py --mode auto --model models/generalist_v7_2801.onnx
  ```
- **MFAAvalonia 外壳（[`interface.json`](interface.json)）**：将本目录接入 MFAAvalonia 启动任务。

## 目录结构
```text
stronghold_maa/
├── desktop_app.py                   # PySide6 独立桌面控制台外壳
├── web_ui.py                        # 本地 HTTP/JSON 控制服务与 REST API
├── run_live.py                      # MaaFramework 原生直连 CLI 启动器
├── interface.json                   # Project Interface V2（MFAAvalonia 菜单声明）
├── ui/index.html                    # PRTS 控制台单页前端
├── agent/
│   ├── main.py                      # AgentServer 入口、主控调度、召唤物处理与闭环修复
│   ├── geometry.py                  # 官方 16:9 透视单应矩阵投影 + 展开/收起镜头补偿
│   ├── vision.py                    # MaaFramework 原生 OCR + 商店/整备/装备/详情栏/地图识别
│   ├── actions.py                   # MaaFramework 原生原子触控与快捷键（支持 dry_run）
│   ├── onnx_brain.py                # onnxruntime V8/V7/V6 推理 + 影子环境同步 + 记忆热覆盖
│   ├── preset_store.py              # 自定义预设阵容读写与锁位映射
│   └── roi_store.py                 # 自定义 ROI 标定配置读写
├── data/operator_avatars/           # 自包含本地干员彩色头像（可选，已 gitignore）
├── resource/                        # Pipeline JSON、流程模板图、61 策略头像库、OCR 权重
├── models/                          # 通才与专精 ONNX 权重（不纳入 Git）
├── scripts/                         # 依赖安装、模型同步与离线策略头像库构建脚本
└── tests/                           # 全链路单元测试、对抗测试与 E2E 测试套件
```
