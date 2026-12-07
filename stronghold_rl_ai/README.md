# 《明日方舟·卫戍协议》V5 终极顶配·自主选策略 Entity Transformer AI（stronghold_rl_ai）

本项目是基于官方真实游戏数据构建的**离线高速高保真强化学习训练工程**，采用「规则老师冷启动（Behavior Cloning）+ 带合法动作掩码的多核并行 PPO 强化学习」两阶段架构。

## V5 终极顶配核心特性
- **第 0 步自主开局选策略 + 15 大官方纯被动开局策略（`data/strategies.json`）**：
  - 开局看完本局 5+5 Ban 阵营与随机地图后，由 AI 在 3 个候选策略中自主挑选 1 个（动作 `25..27`，仅 Turn 0 开放）。
  - 完整实现 15 个纯被动策略（无拖拽主动指令）：众志合一(阿米娅)、坚不可摧(歌利亚)、利滚利(坎诺特)、统御号令(伊奥莱塔)、以己之长(陈)、全力熔铸(奥达)、外勤医疗(Touch)、优等生(Pith)、二重奏(复奏)、得闲饮茶(老鲤)、自发制造(洛洛)、沙洲梦魇(娜仁图亚)、雪域礼赠(休露丝)、业务指标(玛恩纳)、量体裁衣(裁度)。
- **顶配 Entity Transformer 神经网络（~11M 参数 / ~43 MB）**：
  - 将 335 维观测拆解为 33 枚语义实体 Token（全局/经济、Ban 位、地图与地形、波次预告、15 维已选策略、商店 6 卡、整备区 10 位、3 枚候选策略等），经 4 层 8 头 Pre-LN Multi-Head Self-Attention 深度交互，再由实体指针头与残差融合头联合输出 28 维严格掩码动作与价值估计。
  - RTX 5090 高速训练，导出 `best.onnx` 后在普通 RTX 4060 / 笔记本上单步推理仍保持 `<1.5 ms`。
- **多核并行采样引擎（`SubprocVecEnv`）**：
  - `--env-workers 8 --num-envs 64` 多进程并发步进，显著提升采样吞吐与 5090 GPU 利用率。
- **完整继承 V4 正统 26 盟约 + 联机终极模拟（`mode_multi_abyss`）**：
  - 严格锁定 77 位官方真实叠层干员（杜绝非叠层盟约刷层），精准结算全 26 盟约逐单位加成；
  - 全部 10 张官方地图 + 4 种特殊地形（红地板/蓝箭头/沼泽/隐匿）+ 全部 18 种飞行怪与严格对空判定 + 装备区二合一精锐装备。

## 快速使用（5090 训练机 `D:\stronghold_rl_ai`）

```bash
# 1. 运行全部 8 项 V5 单元测试（含 PyTorch Entity Transformer 与 ONNX 导出校验）
python -X utf8 test_env_and_model.py

# 2. 启动 RTX 5090 V5 顶配通宵训练（1200 轮 / 1966 万步，输出到 runs/v5_strategy_attention）
run_overnight_v5.bat

# 3. 自动生成 100 局同种子对比、15 策略选用率/胜率与逐回合地图站位复盘
python -X utf8 replay_match.py --checkpoint runs/v5_strategy_attention/checkpoints/best.pt --episodes 100 --out runs/v5_strategy_attention/replay_report.txt
```
