# 《明日方舟·卫戍协议 V3_1_1》离线仿真与 V8/V7 强化学习训练工程（stronghold_rl_ai）

本项目是基于 CN 2.8.01（`act3autochess@V3_1_1`）官方解包数据构建的**离线高速高保真仿真器与强化学习训练工程**，所有静态数据自包含在 [`data/`](data/) 目录内，Python 依赖见 [requirements.txt](requirements.txt)。

## 核心架构与特性
- **官方 V3_1_1 / 2.8.01 全量仿真引擎（[`env.py`](env.py) + [`combat_sim.py`](combat_sim.py)）**：
  - 支持单人高难（`mode_single_20`，通关判定 R14 终局 Boss、R15 隐秘核心为奖励波次）与联机终极模拟（`mode_multi_abyss` / 4 人叠层 Boss）；
  - 完整对齐官方 10 核心 + 16 次要盟约、61 种策略（含 15 种纯被动 AI 可选策略）、217 名干员技能与召唤物档案（[`data/summons.json`](data/summons.json)）、70 种装备及精锐二合一、10 张官方地图与 4 种特殊地形。
- **V8 96-Token Entity Transformer 架构（[`model.py`](model.py) + [`v8_algo.py`](v8_algo.py)）**：
  - V8 观测 `2119` 维（96 枚语义实体 Token，前 1227 维沿用 V7 布局，支持从 V7 权重热启动，迁移后需重新评测），56 维严格掩码动作空间（开局选策 + 商店/经济/装备 + 28 格逐格选位）；
  - 集成 Round-Level GAE、CRN 同种子分组降噪、Phase-Balanced 阶段权重、无偏 Symlog HL-Gauss 分布价值头、Adaptive Boss Curriculum、Elite Trajectory SIL 优先回放与锚点 KL 约束。
- **规则专家、动态转型与多教师蒸馏管线**：
  - [`rule_policy.py`](rule_policy.py) 与 [`teacher.py`](teacher.py)：高胜率 2.8.01 纯规则专家策略与行为克隆教师；
  - [`pivot_policy.py`](pivot_policy.py) + [`eval_pivot_hybrid.py`](eval_pivot_hybrid.py)：基于发牌与 Ban 表的动态阵营转型与多专精接力评测；
  - [`distill_teachers.py`](distill_teachers.py) + [`distill_pivot_generalist.py`](distill_pivot_generalist.py)：十阵营专精离线轨迹采集与全能通才蒸馏。

## 目录结构
```text
stronghold_rl_ai/
├── env.py                       # 卫戍协议 V3_1_1 强化学习环境与观测/动作编码
├── combat_sim.py                # 官方地形 TacticalPlacer、局部前瞻搜索与波次战斗仿真器
├── model.py                     # V7/V8 Entity Transformer 网络与 ONNX (opset 17) 导出
├── v8_algo.py                   # Round-GAE、CRN、HL-Gauss、自适应课程与 SIL 精英回放
├── rule_policy.py / teacher.py  # 2.8.01 纯规则专家策略与 Dream-BC 规则教师
├── pivot_policy.py              # 动态转型与多专精接力决策器
├── train.py                     # Dream-BC + 多进程并行 PPO 主训练入口
├── dream_bc.py                  # 高分胜局筛选与行为克隆冷启动模块
├── batch_train_factions.py      # 十阵营批量编排训练与 ONNX 导出
├── distill_teachers.py          # 十专精教师离线蒸馏工具
├── distill_pivot_generalist.py  # Pivot 通才混合蒸馏与微调管线
├── eval_policy.py               # 单模型 / 规则对比评测脚本
├── eval_pivot_hybrid.py         # Pivot 动态接力评测脚本
├── replay_match.py              # 同种子 100 局复盘与逐回合战报生成
├── export_onnx.py               # 离线 .pt 到 .onnx 转换脚本
├── run_v8_ablation_5090.py      # V8 核心算法同种子 A/B 消融实验脚本
├── data/                        # 自包含 2.8.01 官方静态数据（含 summons.json）
├── SIMULATOR_RULES.md           # 模拟器规则核对文档
├── test_env_and_model.py        # 仿真环境、规则与模型单元测试
├── test_pivot_policy.py         # Pivot 转型决策单元测试
├── test_training_regressions.py # 续训、折扣、蒸馏、评测与实机配置回归测试
└── test_v8_nextgen.py           # V8 观测、算法与消融契约单元测试
```

## 常用命令

```powershell
# 1. 运行离线单元测试（无 PyTorch 环境自动跳过 Torch 专项并完成全量环境/算法校验）
python -X utf8 -m unittest discover -s stronghold_rl_ai -p "test_*.py" -q

# 2. 在 GPU 训练机启动 V8 自主择阵单人 20 难 PPO 训练
python -X utf8 stronghold_rl_ai/train.py --enable-v8-obs --difficulty-mode mode_single_20 --stack-boss-reward --negative-hp-penalty --r14-primary-clear --out-dir runs/v8_solo20

# 3. 批量训练十阵营专精或导出 ONNX
python -X utf8 stronghold_rl_ai/batch_train_factions.py --help
python -X utf8 stronghold_rl_ai/export_onnx.py --ckpt runs/v8_solo20/checkpoints/best.pt
```

## 续训与实验复现

从项目根目录运行。新训练可用 `--seed 42` 固定初始化和训练采样种子。每次评测后，`latest.pt` 保存模型、优化器、采样环境、课程、SIL 轨迹和随机数状态。`--snapshot-interval 50` 会每 50 轮额外保存轻量里程碑 `upd_XXXX.pt`（如需让里程碑快照也携带完整续训状态，可附加 `--snapshot-full-state`）。

```powershell
python -X utf8 stronghold_rl_ai/train.py --resume runs/v8_solo20/checkpoints/latest.pt
```

使用原来的并行环境数和进程数续训。`--ppo-updates` 表示总目标轮数，改变这个值也会改变后续的学习率曲线。旧断点和 `best.pt`、`best_clear.pt` 不包含完整对局状态。更换训练环境或迁移架构时用 `--init-from` 并选择新的输出目录。

同种子消融实验按批次分别写日志。正式运行需要可用的 V7 热启动权重，找不到默认候选时用 `--init-from` 指定。V8 回合折扣蒸馏无法复用只有逐步回报的旧缓存，请移除 `--reuse-dataset` 重新采集。
