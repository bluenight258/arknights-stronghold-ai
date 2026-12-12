"""
===============================================================================
《明日方舟·卫戍协议 V3_1_1》V8 下一代强化学习算法生产组件库（v8_algo.py）
===============================================================================
纯 NumPy + SciPy 实现（零 PyTorch 强依赖），供 train.py 与离线/单测直接复用：
  1. compute_round_level_gae：回合级双折扣 GAE（回合内 gamma=1.0，仅战斗边界折扣）。
  2. blend_crn_group_advantages：CRN 同种子分组优势去噪融合，对消发牌/地图/Boss 随机方差。
  3. classify_step_phases / compute_phase_loss_weights / normalized_entropy_np：
     开局选策略 / 商店运营 / 逐格摆位 三阶段平衡加权与动作空间归一化熵。
  4. UnbiasedSymlogHLGauss：无偏 Symlog 51-bin HL-Gauss 编码/期望/损失参考实现。
  5. AdaptiveBossCurriculum：30% 常驻满血锚定 + 70% 自适应 Boss 血量渐进课程调度器。
  6. EliteTrajectorySILBuffer + compute_discounted_mc_returns：
     稀缺胜局/高削血轨迹自我模仿优先回放池（支持阵营均衡配额）。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
try:
    from scipy.special import erf
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    # 仅 NumPy 参考实现需要 erf，离线环境可直接使用标准库。
    erf = np.vectorize(math.erf, otypes=[float])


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
      - 回合内部（商店买/刷/升本/逐格摆位）默认 gamma_intra=1.0, lam_intra=1.0；
      - 仅在战斗结算的回合边界（round_ends[t, n] == True 或 dones[t, n] == True）乘以 gamma_round / lam_round；
      - 15 回合后 R15 终局奖励在 Turn0 仍保留约 27.5% 的信用信号。
    """
    rews_f = np.asarray(rews, dtype=np.float32)
    vals_f = np.asarray(vals, dtype=np.float32)
    dones_b = np.asarray(dones, dtype=np.bool_)
    rends_b = np.asarray(round_ends, dtype=np.bool_)
    next_v_f = np.asarray(next_val, dtype=np.float32)

    t_steps, n_envs = rews_f.shape
    adv = np.zeros((t_steps, n_envs), dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)
    for t in reversed(range(t_steps)):
        non_term = 1.0 - dones_b[t].astype(np.float32)
        nv = next_v_f if t == t_steps - 1 else vals_f[t + 1]
        is_re = rends_b[t] | dones_b[t]
        gam = np.where(is_re, float(gamma_round), float(gamma_intra)).astype(np.float32)
        lam = np.where(is_re, float(lam_round), float(lam_intra)).astype(np.float32)
        delta = rews_f[t] + gam * nv * non_term - vals_f[t]
        last_gae = delta + gam * lam * non_term * last_gae
        adv[t] = last_gae
    returns = adv + vals_f
    return adv, returns


def compute_discounted_mc_returns(
    rews: np.ndarray,
    round_ends: np.ndarray | None = None,
    *,
    gamma_round: float = 0.96,
    gamma_intra: float = 1.0,
) -> np.ndarray:
    """按回合边界折扣计算整局完整轨迹的蒙特卡洛回报 R_mc，供 SIL 精英回放池使用。"""
    r = np.asarray(rews, dtype=np.float32)
    n = r.shape[0]
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    re = np.asarray(round_ends, dtype=np.bool_) if round_ends is not None else np.zeros(n, dtype=np.bool_)
    running = 0.0
    for t in range(n - 1, -1, -1):
        gam = float(gamma_round) if bool(re[t]) else float(gamma_intra)
        running = float(r[t]) + gam * running
        out[t] = running
    return out


def compute_training_returns(
    rewards: list[float], round_ends: list[bool], round_gamma: float | None, *, step_gamma: float = 0.99,
) -> np.ndarray:
    """BC、SIL 与 PPO 共用折扣单位。常规模式每步折扣，Round-GAE 仅跨回合折扣。"""
    if len(rewards) != len(round_ends):
        raise ValueError("奖励与回合边界长度不一致")
    if round_gamma is None:
        return compute_discounted_mc_returns(rewards, gamma_intra=step_gamma)
    return compute_discounted_mc_returns(rewards, round_ends, gamma_round=round_gamma)


def blend_crn_group_advantages(
    step_adv: np.ndarray,
    ep_group_ids: np.ndarray,
    ep_returns: np.ndarray,
    *,
    episode_ids: np.ndarray | None = None,
    crn_alpha: float = 0.25,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Common Random Numbers（CRN / GRPO 风格）同种子分组优势融合：
      - 将共享相同随机种子组 ID（ep_group_ids >= 0）的完整轨迹在组内去均值/标准化；
      - 未完成或无同组对比的步（ep_group_ids < 0 或组内样本 < 2）保持纯 adv_norm；
      - 以权重 crn_alpha 与标准化后的步级优势融合。
    """
    adv = np.asarray(step_adv, dtype=np.float32)
    gids = np.asarray(ep_group_ids)
    rets = np.asarray(ep_returns, dtype=np.float64)
    # 未传 episode_ids 时保留每行一条轨迹的接口；PPO 传递每步所属的唯一局号。
    ids = np.arange(adv.size).reshape(adv.shape) if episode_ids is None else np.asarray(episode_ids)
    if not (adv.shape == gids.shape == rets.shape == ids.shape):
        raise ValueError("CRN 输入数组形状必须一致")

    adv_std = float(adv.std())
    adv_norm = (adv - float(adv.mean())) / (adv_std + eps)
    alpha = max(0.0, min(1.0, float(crn_alpha)))
    if alpha <= 0.0:
        return adv_norm.astype(np.float32)

    out = adv_norm.copy()
    valid_groups = np.unique(gids[gids >= 0])
    for g in valid_groups:
        idx = gids == g
        # 每局只计一次，之后广播至本次 rollout 内该局的所有步。
        _, first, inverse = np.unique(ids[idx], return_index=True, return_inverse=True)
        sub = rets[idx][first]
        if sub.size < 2 or np.ptp(sub) <= eps:
            continue
        sd = float(sub.std())
        if sd > eps:
            g_adv = (sub - sub.mean()) / (sd + eps)
            out[idx] = (1.0 - alpha) * adv_norm[idx] + alpha * g_adv[inverse.reshape(-1)]
    return out.astype(np.float32)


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
    """根据合法动作掩码精确区分三类决策步：strategy(选策略) / shop(商店运营) / placement(摆位)。"""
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
    """为低频高杠杆的开局选策略步提权，并平衡高频摆位步与商店运营步的梯度占比。"""
    is_strat, _is_shop, is_place = classify_step_phases(mask)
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
# 3. 无偏 Symlog HL-Gauss 分布价值参考编码器
# =============================================================================
def symlog_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


def symexp_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.expm1(np.abs(arr))


class UnbiasedSymlogHLGauss:
    """无偏 Symlog 51-bin HL-Gauss：严格以线性空间桶中心计算期望 E[symexp(Z)] = sum(p_k * symexp(z_k))。"""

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
        z = np.clip(symlog_np(y_linear), self.v_min, self.v_max).reshape(-1, 1)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + erf((self.edges[None, :] - z) / denom))
        probs = np.clip(cdf[:, 1:] - cdf[:, :-1], 1e-8, 1.0)
        probs /= probs.sum(axis=-1, keepdims=True)
        return probs.astype(np.float32)

    def expected_value_np(self, logits: np.ndarray) -> np.ndarray:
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


# =============================================================================
# 4. 自适应 Boss 血量混合课程调度器（Adaptive Boss-HP Mixture Curriculum）
# =============================================================================
@dataclass
class AdaptiveBossCurriculum:
    """
    打破 V3_1_1 深渊 14M Boss 初期 0% 通关死锁的渐进课程控制器：
      - anchor_full_ratio（默认 30%）环境永久锁定 1.00x 满血官方深渊，防止遗忘；
      - 其余 70% 环境运行在 current_scale ∈ [min_scale, 1.0]；
      - 课程环境滑窗通关率 >= promote_threshold 时自动升档 +step_up，过低时温和回退。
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

    def assign_env_scales(self, num_envs: int, crn_group_size: int = 1) -> list[float]:
        """为 N 个并行环境分配当前 Boss 血量倍率；若开启 CRN 分组则按整组对齐，保证同组种子共享同一难度！"""
        n = max(1, int(num_envs))
        if self.current_scale >= self.max_scale - 1e-6:
            return [self.max_scale] * n
        g = max(1, int(crn_group_size))
        n_anchor = int(round(n * max(0.0, min(1.0, self.anchor_full_ratio))))
        if g > 1:
            n_anchor = (n_anchor // g) * g
            if n_anchor == 0 and self.anchor_full_ratio > 0.0 and n >= 2 * g:
                n_anchor = g
        return [self.max_scale] * n_anchor + [round(self.current_scale, 4)] * (n - n_anchor)

    def record_episode(self, *, cleared: bool, env_scale: float) -> tuple[bool, float]:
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
    """Self-Imitation Learning 稀缺胜局与高削血轨迹优先回放池（支持阵营配额平衡）。"""

    def __init__(self, max_episodes: int = 128, max_per_faction: int = 32, min_dmg_threshold: float = 0.35):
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
