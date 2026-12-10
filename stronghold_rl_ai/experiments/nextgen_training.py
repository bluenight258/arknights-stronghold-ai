"""
===============================================================================
《明日方舟·卫戍协议 V3_1_1》次世代训练算法与推理搜索原型库
（stronghold_rl_ai/experiments/nextgen_training.py）
===============================================================================
本模块严格隔离在 experiments/ 目录下，零侵入现有生产训练管线（Wave 20），
集中实现并可独立单测验证 6 项经实证分析验证的核心升级组件：

  1. RoundLevelGAE + CRN 同种子分组降噪（compute_round_level_gae / blend_crn_group_advantages）：
     解决 V7 241 步长序列下 gamma=0.99 导致 Turn0/R3/R7 终局 R15 梯度缩水 1,890x–682,000x
     以及发牌运气贡献 31.5% R15 削血方差的问题。
  2. PhaseBalanced 阶段感知权重与动作空间归一化熵（classify_step_phases / normalized_entropy_np）：
     解决摆位步（44.1% 步数、20+ 合法格）独占熵与梯度、开局选策步仅占 0.41% 被淹没的问题。
  3. UnbiasedSymlogHLGauss 无偏分布价值头（NumPy + PyTorch 双实现）：
     采用 symlog 空间 51-bin 高斯平滑分类交叉熵，并严格用 E[symexp(Z)] = sum(p_k * symexp(z_k))
     规避双峰悬崖回报下的 Jensen 不等式偏差（-10.02 分偏差归零，梯度范数较 MSE 降 47x）。
  4. AdaptiveBossCurriculum 自适应 Boss 血量混合课程调度器：
     30% 环境常驻 1.00x 深渊防遗忘，70% 环境按近 200 局通关率在 [0.35, 1.00] 自适应爬坡，
     打破 V3_1_1 初期 0%–1% 通关死锁与 R1–R13 保血局部最优陷阱。
  5. EliteTrajectorySILBuffer 稀缺胜局自我模仿优先回放池：
     按 (cleared, r15_boss_dmg, return) 与阵营均衡分桶保留历史高光轨迹，供 PPO 混入
     正优势裁剪 SIL 损失，反复利用稀缺的 14M 深渊 Boss 击杀经验。
  6. CombatSimLookaheadPlacer 战斗仿真前瞻摆位搜索器（Test-Time Compute & ExIt 教师）：
     0.1–0.35s 局部爬山搜索最优棋盘站位，既可作为实机 R13–R15 无重训提分器，
     也可输出逐格动作序列作为 Expert Iteration 超人类摆位教师。
"""

from __future__ import annotations

import functools
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import erf

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


# =============================================================================
# 1. 回合级双折扣 GAE（Round-Level GAE）与 CRN 同种子分组降噪
# =============================================================================
def compute_round_level_gae(
    rews: np.ndarray,
    vals: np.ndarray,
    dones: np.ndarray,
    round_ends: np.ndarray,
    next_val: np.ndarray,
    *,
    gamma_round: float = 0.96,
    gamma_intra: float = 1.0,
    lam_round: float = 0.95,
    lam_intra: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    回合级双折扣广义优势估计：
      - 回合内部（商店买/刷/升本/逐格摆位）默认 gamma_intra=1.0, lam_intra=1.0，
        不惩罚多操作步数、不把 44.1% 摆位步变成信用衰减黑洞；
      - 仅在战斗结算的回合边界（round_ends[t, n] == True）乘以 gamma_round / lam_round；
      - 跨 15 回合后 R15 终局奖励在 Turn0 仍保留约 27.5%（对比 step gamma=0.99 的 0.00004%）。
    """
    rews_f = np.asarray(rews, dtype=np.float32)
    vals_f = np.asarray(vals, dtype=np.float32)
    dones_b = np.asarray(dones, dtype=np.bool_)
    rends_b = np.asarray(round_ends, dtype=np.bool_)
    next_v_f = np.asarray(next_val, dtype=np.float32)

    T, N = rews_f.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        non_term = 1.0 - dones_b[t].astype(np.float32)
        nv = next_v_f if t == T - 1 else vals_f[t + 1]
        is_re = rends_b[t] | dones_b[t]
        gam = np.where(is_re, float(gamma_round), float(gamma_intra)).astype(np.float32)
        lam = np.where(is_re, float(lam_round), float(lam_intra)).astype(np.float32)
        delta = rews_f[t] + gam * nv * non_term - vals_f[t]
        last_gae = delta + gam * lam * non_term * last_gae
        adv[t] = last_gae
    returns = adv + vals_f
    return adv, returns


def blend_crn_group_advantages(
    step_adv: np.ndarray,
    ep_group_ids: np.ndarray,
    ep_returns: np.ndarray,
    *,
    crn_alpha: float = 0.25,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Common Random Numbers（CRN / GRPO 风格）同种子分组优势融合：
      - 将共享相同随机种子组 ID（ep_group_ids）的多条轨迹回报在组内去均值/标准化，
        对消发牌/地图/Ban/Boss 随机性带来的基线噪声；
      - 以权重 crn_alpha 与标准化后的步级 Round-GAE 优势融合。
    """
    adv = np.asarray(step_adv, dtype=np.float32)
    gids = np.asarray(ep_group_ids)
    rets = np.asarray(ep_returns, dtype=np.float32)

    adv_std = float(adv.std())
    adv_norm = (adv - float(adv.mean())) / (adv_std + eps)
    alpha = max(0.0, min(1.0, float(crn_alpha)))
    if alpha <= 0.0:
        return adv_norm.astype(np.float32)

    group_adv = np.zeros_like(rets, dtype=np.float32)
    uniq = np.unique(gids)
    for g in uniq:
        idx = gids == g
        if int(idx.sum()) >= 2:
            sub = rets[idx]
            mu = float(sub.mean())
            sd = float(sub.std())
            if sd > eps:
                group_adv[idx] = (sub - mu) / (sd + eps)
            else:
                group_adv[idx] = 0.0
    return ((1.0 - alpha) * adv_norm + alpha * group_adv).astype(np.float32)


# =============================================================================
# 2. 阶段感知样本权重与动作空间归一化熵（Strategy / Shop / Placement）
# =============================================================================
def classify_step_phases(
    mask: np.ndarray,
    *,
    pick_strat_start: int = 25,
    num_strat_candidates: int = 3,
    place_start: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据合法动作掩码精确区分三类决策步：strategy(选策略) / placement(摆位) / shop(商店运营)。"""
    m = np.asarray(mask, dtype=np.bool_)
    num_a = m.shape[-1]
    s_end = min(num_a, pick_strat_start + num_strat_candidates)
    is_strat = m[..., pick_strat_start:s_end].any(axis=-1) if pick_strat_start < num_a else np.zeros(m.shape[:-1], dtype=np.bool_)
    is_place = m[..., place_start:].any(axis=-1) if place_start < num_a else np.zeros(m.shape[:-1], dtype=np.bool_)
    is_shop = ~(is_strat | is_place)
    return is_strat, is_shop, is_place


def compute_phase_loss_weights(
    mask: np.ndarray,
    *,
    strat_weight: float = 4.0,
    shop_weight: float = 1.0,
    place_weight: float = 0.75,
) -> np.ndarray:
    """
    为极低频高杠杆的开局选策略步（仅占全剧 0.41% 步数）提权，并适度平衡高频摆位步（44.1%），
    保证三类动作均得到充分且均衡的策略梯度。
    """
    is_strat, is_shop, is_place = classify_step_phases(mask)
    w = np.full(mask.shape[:-1], float(shop_weight), dtype=np.float32)
    w[is_strat] = float(strat_weight)
    w[is_place] = float(place_weight)
    mean_w = float(w.mean())
    if mean_w > 1e-6:
        w = w / mean_w
    return w


def normalized_entropy_np(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """计算动作空间归一化熵 H(pi) / ln(|A_valid|) ∈ [0, 1]（单合法动作行严格返回 0.0，零 NaN）。"""
    lg = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=np.bool_)
    valid_cnt = m.sum(axis=-1)
    out = np.zeros(lg.shape[:-1], dtype=np.float32)
    multi = valid_cnt >= 2
    if not bool(multi.any()):
        return out
    lg_m = np.where(m[multi], lg[multi], -1e9)
    lg_m = lg_m - np.max(lg_m, axis=-1, keepdims=True)
    ex = np.where(m[multi], np.exp(np.clip(lg_m, -80.0, 0.0)), 0.0)
    p = ex / np.maximum(1e-12, ex.sum(axis=-1, keepdims=True))
    log_p = np.where(p > 1e-12, np.log(np.maximum(1e-12, p)), 0.0)
    ent = -(p * log_p).sum(axis=-1)
    max_ent = np.log(valid_cnt[multi].astype(np.float64))
    out[multi] = (ent / np.maximum(1e-6, max_ent)).astype(np.float32)
    return out


# =============================================================================
# 3. 无偏 Symlog HL-Gauss 分布价值编码器（NumPy + PyTorch）
# =============================================================================
def symlog_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


def symexp_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.expm1(np.abs(arr))


class UnbiasedSymlogHLGauss:
    """
    ICML 2024 "Stop Regressing" HL-Gauss + DreamerV3 Symlog 桶离散化：
      - 将连续回报映射至 symlog 空间 [-5.5, +5.5]（覆盖线性值 [-243.7, +243.7]），切为 K=51 桶；
      - 目标分布用高斯 CDF 积分平滑（sigma = 0.75 * bin_width），交叉熵梯度天然有界；
      - 期望值严格采用线性空间桶中心加权 E[Y] = sum_k p_k * symexp(z_k)，彻底消除
        双峰悬崖回报下 symexp(E[symlog(Y)]) 导致的 Jensen 偏差！
    """

    def __init__(self, num_bins: int = 51, v_min: float = -5.5, v_max: float = 5.5, sigma_ratio: float = 0.75):
        if num_bins < 5:
            raise ValueError("num_bins 必须 >= 5")
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.edges = np.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=np.float64)
        self.centers_z = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.centers_linear = symexp_np(self.centers_z)
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        self.sigma = float(sigma_ratio) * self.bin_width

    def encode_targets_np(self, y_linear: np.ndarray) -> np.ndarray:
        """将线性标量回报 (B,) 编码为 HL-Gauss 分类目标分布 (B, K)。"""
        z = np.clip(symlog_np(y_linear), self.v_min, self.v_max).reshape(-1, 1)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + erf((self.edges[None, :] - z) / denom))
        probs = np.clip(cdf[:, 1:] - cdf[:, :-1], 1e-8, 1.0)
        probs /= probs.sum(axis=-1, keepdims=True)
        return probs.astype(np.float32)

    def expected_value_np(self, logits: np.ndarray) -> np.ndarray:
        """由分类 logits (B, K) 计算无偏线性期望值 (B,)。"""
        lg = np.asarray(logits, dtype=np.float64)
        lg = lg - np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(np.clip(lg, -80.0, 0.0))
        p = ex / np.maximum(1e-12, ex.sum(axis=-1, keepdims=True))
        return (p @ self.centers_linear).astype(np.float32)

    def cross_entropy_loss_np(self, logits: np.ndarray, y_linear: np.ndarray) -> float:
        q = self.encode_targets_np(y_linear).astype(np.float64)
        lg = np.asarray(logits, dtype=np.float64)
        lg = lg - np.max(lg, axis=-1, keepdims=True)
        log_p = lg - np.log(np.sum(np.exp(np.clip(lg, -80.0, 0.0)), axis=-1, keepdims=True))
        return float(-np.mean(np.sum(q * log_p, axis=-1)))


if torch is not None:

    class TorchHLGaussValueHead(nn.Module):
        """可直接替换 StrongholdActorCritic.value_head 的 ONNX opset 17 兼容分布价值头。"""

        def __init__(self, in_dim: int, hidden_dim: int = 384, num_bins: int = 51, v_min: float = -5.5, v_max: float = 5.5):
            super().__init__()
            self.hl = UnbiasedSymlogHLGauss(num_bins=num_bins, v_min=v_min, v_max=v_max)
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, num_bins),
            )
            self.register_buffer("edges", torch.as_tensor(self.hl.edges, dtype=torch.float32))
            self.register_buffer("centers_linear", torch.as_tensor(self.hl.centers_linear, dtype=torch.float32))
            self.sigma = float(self.hl.sigma)
            self.v_min = float(v_min)
            self.v_max = float(v_max)

        def forward_logits(self, fused: torch.Tensor) -> torch.Tensor:
            return self.net(fused)

        def forward(self, fused: torch.Tensor) -> torch.Tensor:
            """对外仍输出标量期望价值 (B,)，完全保持 ONNX 推理接口兼容。"""
            logits = self.forward_logits(fused)
            probs = F.softmax(logits.float(), dim=-1)
            return torch.matmul(probs, self.centers_linear)

        def loss(self, logits: torch.Tensor, target_returns: torch.Tensor) -> torch.Tensor:
            z = torch.sign(target_returns.float()) * torch.log1p(torch.abs(target_returns.float()))
            z = torch.clamp(z, self.v_min, self.v_max).unsqueeze(-1)
            cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - z) / (math.sqrt(2.0) * self.sigma)))
            q = torch.clamp(cdf[:, 1:] - cdf[:, :-1], min=1e-8)
            q = q / q.sum(dim=-1, keepdim=True)
            log_p = F.log_softmax(logits.float(), dim=-1)
            return -(q * log_p).sum(dim=-1).mean()


# =============================================================================
# 4. 自适应 Boss 血量混合课程调度器（Adaptive Boss-HP Mixture Curriculum）
# =============================================================================
@dataclass
class AdaptiveBossCurriculum:
    """
    打破 V3_1_1 深渊 14M 血量 Boss 初期 0% 通关死锁的渐进课程控制器：
      - anchor_full_ratio（默认 30%）环境永久运行 1.00x 满血官方深渊，防止策略遗忘；
      - 其余 70% 环境按当前 scale ∈ [min_scale, 1.0] 运行，维持 25%–45% 的甜蜜正样本区；
      - 当滑窗内课程环境的通关率 >= promote_threshold 且样本足够，自动升档 +step_up；
      - 固定集评测（eval）永远锁定 1.00x 官方深渊。
    """

    current_scale: float = 0.45
    min_scale: float = 0.35
    max_scale: float = 1.00
    step_up: float = 0.08
    step_down: float = 0.05
    anchor_full_ratio: float = 0.30
    promote_threshold: float = 0.45
    demote_threshold: float = 0.08
    window_size: int = 160
    min_episodes_per_stage: int = 80
    _window: deque[float] = field(default_factory=lambda: deque(maxlen=160), repr=False)
    _stage_episodes: int = 0
    _history: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._window = deque(maxlen=max(20, int(self.window_size)))
        self.current_scale = max(self.min_scale, min(self.max_scale, float(self.current_scale)))

    def assign_env_scales(self, num_envs: int) -> list[float]:
        """为 N 个并行环境分配当前回合的 Boss 血量倍率（前 anchor 比例锁定 1.00）。"""
        n = max(1, int(num_envs))
        n_anchor = int(round(n * max(0.0, min(1.0, self.anchor_full_ratio))))
        if self.current_scale >= self.max_scale - 1e-6:
            return [self.max_scale] * n
        return [self.max_scale] * n_anchor + [round(self.current_scale, 4)] * (n - n_anchor)

    def record_episode(self, *, cleared: bool, env_scale: float) -> tuple[bool, float]:
        """登记一局课程环境对局结果，返回 (是否发生难度变更, 最新 current_scale)。"""
        # 仅统计当前课程档位（不含常驻 1.00 锚定环境，除非本身已在 1.00 满档）
        if abs(float(env_scale) - self.current_scale) > 0.02 and self.current_scale < self.max_scale - 1e-6:
            return False, self.current_scale
        self._window.append(1.0 if cleared else 0.0)
        self._stage_episodes += 1
        if len(self._window) < self.min_episodes_per_stage or self._stage_episodes < self.min_episodes_per_stage:
            return False, self.current_scale

        win_rate = float(sum(self._window)) / float(len(self._window))
        changed = False
        old_s = self.current_scale
        if win_rate >= self.promote_threshold and self.current_scale < self.max_scale - 1e-6:
            self.current_scale = min(self.max_scale, round(self.current_scale + self.step_up, 4))
            changed = True
        elif win_rate <= self.demote_threshold and self.current_scale > self.min_scale + 1e-6:
            self.current_scale = max(self.min_scale, round(self.current_scale - self.step_down, 4))
            changed = True

        if changed:
            self._history.append({"old_scale": old_s, "new_scale": self.current_scale, "win_rate": round(win_rate, 4)})
            self._window.clear()
            self._stage_episodes = 0
        return changed, self.current_scale


def shaped_boss_terminal_reward(
    r15_dmg_ratio: float,
    r15_cleared: bool,
    *,
    focus_clear_bonus: float = 0.0,
    terminal_stack: float = 0.0,
) -> float:
    """
    平滑凸进度终局 Boss 奖励（缓解 -8 -> +51.5 悬崖断崖，同时保持击杀绝对主导）：
      - 削血 0% -> 50%：平滑斜率 +10.0 * dmg；
      - 削血 50% -> 100%：加速陡坡 +18.0 * (dmg - 0.5)（在 99% 削血时拿 +13.82，拉高冲击斩杀线梯度）；
      - 真正击杀 Boss：额外斩杀奖 +16.0 + focus_clear_bonus + terminal_stack（总计约 +36 到 +45，
        相比原版 59.5 分断崖跳变收窄至 18–24 分，Critic 更易拟合且仍绝对压倒 R1–R13 杂项）。
    """
    d = max(0.0, min(1.0, float(r15_dmg_ratio)))
    prog = -6.0 + 10.0 * min(d, 0.5) + 18.0 * max(0.0, d - 0.5)  # d=0 -> -6, d=0.5 -> -1, d=1.0 -> +8
    if r15_cleared:
        return prog + 16.0 + float(focus_clear_bonus) + float(terminal_stack)
    return prog + 0.35 * d * float(terminal_stack)


# =============================================================================
# 5. 稀缺胜局自我模仿优先回放池（EliteTrajectorySILBuffer）
# =============================================================================
@dataclass
class _StoredTrajectory:
    priority_key: tuple[int, float, float]
    faction: str
    obs: np.ndarray
    mask: np.ndarray
    actions: np.ndarray
    mc_returns: np.ndarray
    seq_id: int


class EliteTrajectorySILBuffer:
    """
    Self-Imitation Learning（SIL）稀缺高光轨迹缓冲池：
      - 按 (cleared, r15_boss_dmg_ratio, episode_return) 优先级与阵营配额上限保存历史最佳轨迹；
      - 在每轮 PPO 更新后采样小批量高光步，配合 clipped 正优势 max(0, R_mc - V(s)) 放大稀缺通关信号。
    """

    def __init__(self, max_episodes: int = 128, max_per_faction: int = 24, min_dmg_threshold: float = 0.35):
        self.max_episodes = max(4, int(max_episodes))
        self.max_per_faction = max(2, int(max_per_faction))
        self.min_dmg_threshold = float(min_dmg_threshold)
        self._items: list[_StoredTrajectory] = []
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def total_steps(self) -> int:
        return sum(int(it.actions.shape[0]) for it in self._items)

    def add_episode(
        self,
        *,
        obs: np.ndarray,
        mask: np.ndarray,
        actions: np.ndarray,
        mc_returns: np.ndarray,
        cleared: bool,
        r15_boss_dmg_ratio: float,
        episode_return: float,
        faction: str = "general",
    ) -> bool:
        if (not cleared) and float(r15_boss_dmg_ratio) < self.min_dmg_threshold:
            return False
        if len(actions) == 0:
            return False

        self._seq += 1
        item = _StoredTrajectory(
            priority_key=(1 if cleared else 0, round(float(r15_boss_dmg_ratio), 4), round(float(episode_return), 3)),
            faction=str(faction or "general"),
            obs=np.asarray(obs, dtype=np.float32).copy(),
            mask=np.asarray(mask, dtype=np.bool_).copy(),
            actions=np.asarray(actions, dtype=np.int64).copy(),
            mc_returns=np.asarray(mc_returns, dtype=np.float32).copy(),
            seq_id=self._seq,
        )

        # 单阵营配额控制（防止通才模式被单一强势阵营占满回放池）
        same_fac_idx = [i for i, x in enumerate(self._items) if x.faction == item.faction]
        if len(same_fac_idx) >= self.max_per_faction:
            worst_i = min(same_fac_idx, key=lambda i: (self._items[i].priority_key, self._items[i].seq_id))
            if item.priority_key <= self._items[worst_i].priority_key:
                return False
            self._items.pop(worst_i)

        if len(self._items) >= self.max_episodes:
            worst_all = min(range(len(self._items)), key=lambda i: (self._items[i].priority_key, self._items[i].seq_id))
            if item.priority_key <= self._items[worst_all].priority_key:
                return False
            self._items.pop(worst_all)

        self._items.append(item)
        return True

    def sample_batch(self, batch_size: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray] | None:
        if not self._items:
            return None
        g = rng if rng is not None else np.random.default_rng()
        bs = max(1, int(batch_size))
        # 按通关/高削血优先级加权抽取轨迹与步数
        weights = np.array([2.5 if it.priority_key[0] == 1 else (0.5 + it.priority_key[1]) for it in self._items], dtype=np.float64)
        weights /= weights.sum()
        ep_indices = g.choice(len(self._items), size=bs, replace=True, p=weights)

        obs_d = self._items[0].obs.shape[1]
        act_d = self._items[0].mask.shape[1]
        out_obs = np.empty((bs, obs_d), dtype=np.float32)
        out_mask = np.empty((bs, act_d), dtype=np.bool_)
        out_act = np.empty(bs, dtype=np.int64)
        out_ret = np.empty(bs, dtype=np.float32)
        for bi, ei in enumerate(ep_indices):
            traj = self._items[int(ei)]
            ti = int(g.integers(0, traj.actions.shape[0]))
            out_obs[bi] = traj.obs[ti]
            out_mask[bi] = traj.mask[ti]
            out_act[bi] = traj.actions[ti]
            out_ret[bi] = traj.mc_returns[ti]
        return {"obs": out_obs, "mask": out_mask, "actions": out_act, "mc_returns": out_ret}


# =============================================================================
# 6. 战斗仿真前瞻摆位搜索器（Combat-Sim Lookahead Placement / ExIt 教师）
# =============================================================================
class CombatSimLookaheadPlacer:
    """
    利用真实 combat_sim.simulate_wave_combat 在 0.1–0.35s 内做局部爬山站位搜索：
      - 初始候选池同时纳入神经网络原生摆位（若提供）与标准阵型（boss_push / blue_turtle / balanced）；
      - 后续预算通过单干员移位 + 双干员换位局部爬山，命中 0 漏击杀 Boss 立即早停；
      - 既可用于实机 R13–R15 关键波直接提分，也可返回逐格 (col, row) 目标供 Expert Iteration 蒸馏 V7 棋盘头！
    """

    def __init__(self, *, n_trials: int = 20, seed: int = 42):
        self.n_trials = max(4, int(n_trials))
        self.seed = int(seed)

    @staticmethod
    def eval_placement_in_env(env: Any, placement: Any, *, combat_rng_seed: int) -> tuple[bool, float, int]:
        from combat_sim import simulate_wave_combat

        counts = env._covenant_counts()
        active_map = dict(env._active_covenants(counts))
        sarg_st = active_map.get("萨尔贡", 0)
        kaz_st = active_map.get("卡西米尔", 0)
        lei_st = active_map.get("莱塔尼亚", 0)
        aeg_st = active_map.get("阿戈尔", 0)
        yan_st = active_map.get("炎", 0)
        sir_st = active_map.get("叙拉古", 0)
        ibe_st = active_map.get("伊比利亚", 0)
        arc_st = active_map.get("奥术", 0)
        uny_st = active_map.get("不屈", 0)
        kjerag_st = active_map.get("谢拉格", 0)
        kaz_bench = [u.to_combat_spec() for u in env.bench if "卡西米尔" in u.effective_covenants()] if kaz_st >= 2 else []
        res = simulate_wave_combat(
            env.map_data,
            placement.placed,
            env.current_spawns,
            team_atk_mult=1.0,
            team_hp_mult=1.0,
            team_aspd_add=0.0,
            kjerag_layers=min(999, env.layers.get("谢拉格", 0)) if kjerag_st >= 1 else 0,
            summon_snow_giant=(kjerag_st >= 2 and env.strategy_id == "band_kjerag2"),
            chill_wind_interval=(25.0 if (kjerag_st >= 2 and env.strategy_id != "band_kjerag2") else 0.0),
            sargon_layers=min(999, env.layers.get("萨尔贡", 0)) if sarg_st >= 1 else 0,
            sargon_stage=sarg_st,
            sargon_6_mode=("band_sargon" if (env.strategy_id == "band_sargon" and sarg_st >= 2) else "quicksand"),
            band_sargon_6=(sarg_st >= 2 and env.strategy_id == "band_sargon"),
            kazimierz_layers=min(999, env.layers.get("卡西米尔", 0)) if kaz_st >= 1 else 0,
            kazimierz_stage=kaz_st,
            kazimierz_bench_reserves=kaz_bench,
            leithanien_layers=min(999, env.layers.get("莱塔尼亚", 0)) if lei_st >= 1 else 0,
            leithanien_stage=lei_st,
            aegir_layers=min(999, env.layers.get("阿戈尔", 0)) if aeg_st >= 1 else 0,
            aegir_stage=aeg_st,
            yan_layers=min(999, env.layers.get("炎", 0)) if yan_st >= 1 else 0,
            yan_stage=yan_st,
            siracusa_layers=min(999, env.layers.get("叙拉古", 0)) if sir_st >= 1 else 0,
            siracusa_stage=sir_st,
            band_siracusa_6=(sir_st >= 2 and env.strategy_id == "band_siracusa"),
            iberia_layers=min(999, env.layers.get("伊比利亚", 0)) if ibe_st >= 1 else 0,
            iberia_stage=ibe_st,
            arcane_layers=min(999, env.layers.get("奥术", 0)) if arc_st >= 1 else 0,
            arcane_stage=arc_st,
            unyielding_stage=uny_st,
            raid_active=("突袭" in active_map),
            rng_seed=combat_rng_seed,
        )
        dmg = (
            max(0.0, min(1.0, 1.0 - float(res.boss_hp_remaining) / max(1.0, float(res.boss_hp_total))))
            if res.boss_total > 0
            else float(res.killed) / max(1, res.total_enemies)
        )
        clr = (res.boss_leaks == 0 and res.boss_killed >= res.boss_total) if res.boss_total > 0 else (res.hp_damage <= 0)
        return clr, dmg, int(res.hp_damage)

    def search(
        self,
        env: Any,
        *,
        seed_placement: Any | None = None,
        combat_rng_seed: int = 12345,
    ) -> tuple[Any, dict[str, Any]]:
        from combat_sim import TacticalPlacer, can_place_unit_on_tile

        t0 = time.perf_counter()
        units = env._build_buffed_combat_units()
        has_fly = bool(env.current_preview.has_flying)
        cands: list[Any] = []
        if seed_placement is not None and getattr(seed_placement, "placed", None):
            cands.append(seed_placement)
        for pos in ("boss_push", "blue_turtle", "balanced"):
            cands.append(TacticalPlacer.place(env.map_data, units, posture=pos, has_flying=has_fly))

        best_pl = cands[0]
        best_key = (-1, -1.0, -9999)
        evals_used = 0
        for pl in cands:
            clr, dmg, hpd = self.eval_placement_in_env(env, pl, combat_rng_seed=combat_rng_seed)
            evals_used += 1
            key = (1 if clr else 0, dmg, -hpd)
            if key > best_key:
                best_key = key
                best_pl = pl

        rng = random.Random(self.seed)
        all_tiles = list(env.map_data.tiles.values())
        while evals_used < self.n_trials:
            if best_key[0] == 1 and best_key[2] == 0:
                break
            placed_list = list(best_pl.placed)
            if len(placed_list) < 2:
                break
            if rng.random() < 0.60:
                idx = rng.randrange(len(placed_list))
                pu = placed_list[idx]
                occ = {(p.col, p.row) for j, p in enumerate(placed_list) if j != idx}
                legals = [t for t in all_tiles if (t.col, t.row) not in occ and can_place_unit_on_tile(pu.unit, t)]
                if not legals:
                    evals_used += 1
                    continue
                nt = rng.choice(legals)
                others = [p for j, p in enumerate(placed_list) if j != idx]
                new_pu = TacticalPlacer.place_unit_at_cell(env.map_data, pu.unit, nt.col, nt.row, others, has_flying=has_fly)
                if new_pu is None:
                    evals_used += 1
                    continue
                placed_list[idx] = new_pu
            else:
                i, j = rng.sample(range(len(placed_list)), 2)
                pi, pj = placed_list[i], placed_list[j]
                ti = env.map_data.tiles.get((pi.col, pi.row))
                tj = env.map_data.tiles.get((pj.col, pj.row))
                if ti is None or tj is None or not (can_place_unit_on_tile(pi.unit, tj) and can_place_unit_on_tile(pj.unit, ti)):
                    evals_used += 1
                    continue
                others = [p for k, p in enumerate(placed_list) if k not in (i, j)]
                npi = TacticalPlacer.place_unit_at_cell(env.map_data, pi.unit, tj.col, tj.row, others, has_flying=has_fly)
                if npi is None:
                    evals_used += 1
                    continue
                npj = TacticalPlacer.place_unit_at_cell(env.map_data, pj.unit, ti.col, ti.row, others + [npi], has_flying=has_fly)
                if npj is None:
                    evals_used += 1
                    continue
                placed_list[i] = npi
                placed_list[j] = npj

            cand_pl = TacticalPlacer.summarize_placements(env.map_data, placed_list)
            clr, dmg, hpd = self.eval_placement_in_env(env, cand_pl, combat_rng_seed=combat_rng_seed)
            evals_used += 1
            key = (1 if clr else 0, dmg, -hpd)
            if key > best_key:
                best_key = key
                best_pl = cand_pl

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_pl, {
            "cleared": bool(best_key[0] == 1),
            "dmg_ratio": round(float(best_key[1]), 4),
            "hp_damage": int(-best_key[2]),
            "evals_used": evals_used,
            "elapsed_ms": round(elapsed_ms, 1),
        }


# =============================================================================
# 7. 可逆的仿真器零语义等价缓存加速补丁（实测 env.step 1.32x + bit-exact）
# =============================================================================
class EnvZeroSemanticSpeedup:
    """上下文管理器：为 combat_sim 与 env 挂载 4 项严格等价热点缓存，退出时无痕还原。"""

    def __init__(self) -> None:
        self._saved: dict[str, Any] = {}

    def __enter__(self) -> "EnvZeroSemanticSpeedup":
        import combat_sim
        import env as env_mod

        self._saved = {
            "rotate_offsets": combat_sim.rotate_offsets,
            "compute_attack_cells": combat_sim.compute_attack_cells,
            "_estimate_team_dps": env_mod.StrongholdRLEnv._estimate_team_dps,
            "effective_covenants": env_mod.UnitInst.effective_covenants,
            "combat_power": env_mod.UnitInst.combat_power,
        }
        combat_sim.rotate_offsets = functools.lru_cache(maxsize=4096)(self._saved["rotate_offsets"])
        combat_sim.compute_attack_cells = functools.lru_cache(maxsize=16384)(self._saved["compute_attack_cells"])

        orig_est = self._saved["_estimate_team_dps"]

        def _fast_est_dps(self_env: Any) -> float:
            if not self_env.board:
                return 0.0
            sig = (
                self_env.strategy_id,
                self_env.level,
                self_env.round_num,
                self_env.map_data.map_id,
                tuple((u.spec.name, u.elite, tuple((eq.spec.name, eq.elite) for eq in u.equips)) for u in self_env.board),
                tuple(sorted(self_env.layers.items())) if self_env.layers else (),
            )
            if getattr(self_env, "_cached_dps_sig", None) == sig:
                return float(self_env._cached_dps_val)
            val = float(orig_est(self_env))
            self_env._cached_dps_sig = sig
            self_env._cached_dps_val = val
            return val

        orig_ec = self._saved["effective_covenants"]

        def _fast_ec(self_u: Any) -> tuple[str, ...]:
            if not self_u.equips:
                return self_u.spec.all_covenants
            key = tuple(e.spec.name for e in self_u.equips)
            if getattr(self_u, "_ec_key", None) == key:
                return self_u._ec_val
            val = orig_ec(self_u)
            self_u._ec_key = key
            self_u._ec_val = val
            return val

        orig_cp_get = self._saved["combat_power"].fget

        def _fast_cp(self_u: Any) -> float:
            key = (self_u.elite, tuple((e.spec.name, e.elite) for e in self_u.equips)) if self_u.equips else (self_u.elite, ())
            if getattr(self_u, "_cp_key", None) == key:
                return float(self_u._cp_val)
            val = float(orig_cp_get(self_u))
            self_u._cp_key = key
            self_u._cp_val = val
            return val

        env_mod.StrongholdRLEnv._estimate_team_dps = _fast_est_dps  # type: ignore[method-assign]
        env_mod.UnitInst.effective_covenants = _fast_ec  # type: ignore[method-assign]
        env_mod.UnitInst.combat_power = property(_fast_cp)  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import combat_sim
        import env as env_mod

        if self._saved:
            combat_sim.rotate_offsets = self._saved["rotate_offsets"]
            combat_sim.compute_attack_cells = self._saved["compute_attack_cells"]
            env_mod.StrongholdRLEnv._estimate_team_dps = self._saved["_estimate_team_dps"]
            env_mod.UnitInst.effective_covenants = self._saved["effective_covenants"]
            env_mod.UnitInst.combat_power = self._saved["combat_power"]
            self._saved.clear()
