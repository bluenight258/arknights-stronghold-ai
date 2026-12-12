"""
===============================================================================
《明日方舟·卫戍协议》V5 顶配 Entity Transformer + 多核并行 PPO 训练主程序
===============================================================================
V5 架构升级：
  - 大脑：~11M 参数 Entity Transformer（4 层 8 头自注意力 + 实体指针融合头，RTX 4060 推理 ~1ms）
  - 采样：新增 SubprocVecEnv 多核并行仿真器（--env-workers 8），吞吐暴涨 5~8 倍并充分喂饱 RTX 5090！
  - 玩法：15 大官方纯被动开局策略 + 第 0 步看 Ban 自主选策略 + 联机终极模拟 + 飞行对空 + 4 种特殊地形 + 26 盟约真实逐单位加成！
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from combat_sim import TacticalPlacer, search_lookahead_placement
from dream_bc import DREAM_BLUEPRINTS, collect_dream_bc_dataset
from env import (
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    BOARD_COLS,
    NUM_ACTIONS,
    NUM_STRAT_CANDIDATES,
    OBS_DIM,
    StrongholdRLEnv,
    TOTAL_ROUNDS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
    normalize_faction_name,
)
from v8_algo import (
    AdaptiveBossCurriculum,
    EliteTrajectorySILBuffer,
    blend_crn_group_advantages,
    compute_training_returns,
    compute_phase_loss_weights,
    compute_round_level_gae,
)
if torch is not None:
    from model import StrongholdActorCritic, predict_single
else:
    StrongholdActorCritic = Any  # type: ignore[misc,assignment]
    predict_single = None  # type: ignore[assignment]
from teacher import TeacherPolicy


def _torch_normalized_entropy(logits: Any, mask: Any) -> Any:
    """动作空间归一化熵 H(pi) / ln(|A_valid|) ∈ [0, 1]（PyTorch 可微版，单合法动作严格归零无 NaN）。"""
    m = mask.bool()
    valid_cnt = m.sum(dim=-1)
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=logits.device)
    lg_m = torch.where(m, logits.float(), neg_large)
    log_p = F.log_softmax(lg_m, dim=-1)
    p = torch.where(m, log_p.exp(), torch.zeros_like(log_p))
    ent = -(p * torch.where(m, log_p, torch.zeros_like(log_p))).sum(dim=-1)
    max_ent = torch.log(torch.clamp(valid_cnt.float(), min=2.0))
    return torch.where(valid_cnt >= 2, ent / max_ent, torch.zeros_like(ent))


def compute_stack_boss_eval_score(
    ev_d: dict[str, Any],
    *,
    is_generalist: bool = False,
    stage2_focus_weight: float = 0.0,
    r14_primary_clear: bool = False,
) -> float:
    """
    4 人叠层 + Boss 决战（stack_boss_reward）选模评分（单次通关率绝对主导）：
      - 彻底修复旧版 stack_m * 0.65（688 层占 447 分）把通关率（120 分）淹没的问题；
      - +1% 通关率 = +2.2 分（约等同 +73 层），层数仅作同通关率时的轻量决胜项；
      - 通才模式不歧视双 3 核 / 精准奥术灵巧流派，同时兼顾 3 核与 6 核活跃阵营多样性防坍缩；
      - r14_primary_clear=True 时，以「真存活 R14 正式通关率（clear_rate）」为核心主导，兼顾含锁血 R14 击杀率与 R15 隐秘核心奖励击杀率。
    """
    boss_cr = float(ev_d.get("clear_rate", 0.0))
    r14_cr = float(ev_d.get("r14_clear_rate", 0.0))
    r15_cr = float(ev_d.get("r15_clear_rate", 0.0))
    boss_dmg = float(ev_d.get("r14_boss_dmg_ratio", 0.0) if r14_primary_clear else ev_d.get("r15_boss_dmg_ratio", 0.0))
    if is_generalist:
        stack_raw = min(650.0, float(ev_d.get("avg_core_layers", 0.0)))
    else:
        stack_raw = min(650.0, float(ev_d.get("avg_focus_layers", 0.0)))
    avg_leaks = float(ev_d.get("avg_leaks", 0.0))
    def_seal = float(ev_d.get("defender_sealed_rate", 0.0))
    waste = float(ev_d.get("avg_gold_wasted", 0.0))
    if r14_primary_clear:
        score = (
            boss_cr * 220.0
            + r14_cr * 55.0
            + r15_cr * 45.0
            + boss_dmg * 18.0
            + stack_raw * 0.03
            - min(6.0, avg_leaks * 0.06)
            - max(0.0, def_seal - 0.01) * 150.0
            - max(0.0, waste - 4.0) * 0.35
        )
    else:
        score = (
            boss_cr * 220.0
            + r14_cr * 25.0
            + boss_dmg * 18.0
            + stack_raw * 0.03
            - min(6.0, avg_leaks * 0.06)
            - max(0.0, def_seal - 0.01) * 150.0
            - max(0.0, waste - 4.0) * 0.35
        )
    if is_generalist:
        c3_map = ev_d.get("core_3c_rates") or {}
        c6_map = ev_d.get("core_6c_rates") or {}
        active_3c = sum(1 for v in c3_map.values() if float(v) >= 0.05)
        active_6c = sum(1 for v in c6_map.values() if float(v) >= 0.03)
        score += min(active_6c, 8) * 1.2 + min(active_3c, 8) * 0.8
    else:
        s2_r = float(ev_d.get("focus_stage2_rate", 0.0))
        score += s2_r * (18.0 if float(stage2_focus_weight) > 0.0 else 0.0)
    return score


def _clear_rate_rank_key(
    ev_d: dict[str, Any],
    *,
    r14_primary_clear: bool = False,
) -> tuple[float, float, float, float]:
    """纯单次通关率优先排序键（用于独立维护 best_clear.pt / best_clear.onnx，防止丢失峰值通关权重）。"""
    if r14_primary_clear:
        return (
            float(ev_d.get("clear_rate", -1.0)),
            float(ev_d.get("r14_clear_rate", -1.0)),
            float(ev_d.get("r15_clear_rate", -1.0)),
            float(ev_d.get("avg_reward", -1e9)),
        )
    return (
        float(ev_d.get("clear_rate", -1.0)),
        float(ev_d.get("r14_clear_rate", -1.0)),
        float(ev_d.get("r15_boss_dmg_ratio", -1.0)),
        float(ev_d.get("avg_reward", -1e9)),
    )


def compute_generalist_eval_score(ev_d: dict[str, Any], stage2_focus_weight: float) -> float:
    """全能通才防坍缩综合选模评分：兼顾通关率、纯6核率、活跃6核阵营数(>=3%)及封锁格/废金惩罚。"""
    clear_r = float(ev_d.get("clear_rate", 0.0))
    avg_rew = float(ev_d.get("avg_reward", 0.0))
    pure6 = float(ev_d.get("pure_6core_rate", 0.0))
    def_seal = float(ev_d.get("defender_sealed_rate", 0.0))
    waste = float(ev_d.get("avg_gold_wasted", 0.0))
    core6_map = ev_d.get("core_6c_rates") or {}
    active_6core = sum(1 for v in core6_map.values() if float(v) >= 0.03)
    return (
        clear_r * 100.0
        + avg_rew * 0.5
        + pure6 * 20.0 * float(stage2_focus_weight)
        + min(active_6core, 6) * 1.5
        - max(0.0, def_seal - 0.01) * 200.0
        - max(0.0, waste - 2.0) * 3.0
    )


def compute_segmented_anchor_kl(
    student_logits: Any,
    anchor_logits: Any,
    mask: Any,
    obs: Any,
    *,
    base_coef: float = 1.0,
    early_mult: float = 0.15,
) -> Any:
    """
    计算分段参考 KL 防遗忘锚定项 KL(p_anchor || p_student)：
      - 严格在合法 mask 子空间内计算，防止非法槽 0 * (-inf) -> NaN；
      - round_num <= 2 或开局选策步（mask[:, 25:28].any）权重乘 early_mult，放手让 PPO 进化自主择阵；
      - round_num >= 3 权重保持 1.0，稳住 10 阵营中后期 6 核肌肉记忆与 0 封锁格摆位。
    """
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=student_logits.device)
    s_masked = torch.where(mask, student_logits.float(), neg_large)
    a_masked = torch.where(mask, anchor_logits.float(), neg_large)
    log_p_s = F.log_softmax(s_masked, dim=-1)
    log_p_a = F.log_softmax(a_masked, dim=-1)
    p_a = torch.where(mask, log_p_a.exp(), torch.zeros_like(log_p_a))
    diff = torch.where(mask, log_p_a - log_p_s, torch.zeros_like(log_p_a))
    kl_per_step = (p_a * diff).sum(dim=-1).clamp_min(0.0)
    is_early_round = obs[:, 0] <= (2.5 / float(TOTAL_ROUNDS))
    strat_end = min(mask.shape[-1], ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES)
    is_strat_pick = mask[:, ACT_PICK_STRAT_START:strat_end].any(dim=-1)
    seg_w = torch.where(
        is_early_round | is_strat_pick,
        torch.full_like(kl_per_step, float(early_mult)),
        torch.ones_like(kl_per_step),
    )
    return float(base_coef) * (kl_per_step * seg_w).mean()


@dataclass
class EvalStats:
    episodes: int
    clear_rate: float
    avg_round: float
    avg_hp: float
    avg_reward: float
    avg_elites: float
    avg_layers: float
    avg_level: float
    avg_gold_wasted: float
    avg_frozen_exempt_gold: float = 0.0
    avg_frozen_exempt_rounds: float = 0.0
    avg_equip_worn: float = 0.0
    avg_core_layers: float = 0.0
    avg_zhuli_layers: float = 0.0
    focus_stage2_rate: float = 0.0
    avg_focus_layers: float = 0.0
    avg_ranged_deaths: float = 0.0
    pure_6core_rate: float = 0.0
    dual_3core_rate: float = 0.0
    flex_mix_rate: float = 0.0
    defender_sealed_rate: float = 0.0
    ranged_high_rate: float = 0.0
    r14_clear_rate: float = 0.0
    r15_clear_rate: float = 0.0
    r14_boss_dmg_ratio: float = 0.0
    r15_boss_dmg_ratio: float = 0.0
    avg_virtual_hp: float = 0.0
    avg_leaks: float = 0.0
    avg_hp_damage: float = 0.0
    would_die_rate: float = 0.0
    avg_ethan_flips: float = 0.0
    avg_ethan_focus_hits: float = 0.0
    clear_rate_lcb: float = 0.0
    core_3c_rates: dict[str, float] = field(default_factory=dict)
    core_6c_rates: dict[str, float] = field(default_factory=dict)
    top_strategies: dict[str, int] = field(default_factory=dict)


def _parse_csv_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(x.strip() for x in str(raw).replace("，", ",").split(",") if x.strip())


def _collect_teacher_chunk(
    args: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """单个工作进程采集一批规则老师示范轨迹（含折扣回报，用于同步预训练价值头）。"""
    (
        seed_start,
        count,
        data_dir,
        focus_faction,
        exclude_factions,
        allowed_strategies,
        enable_tile_placement,
        force_strategy,
        force_strategy_prob,
        stage2_focus_weight,
        *rest,
    ) = args
    upgrade_elite_gate = bool(rest[0]) if len(rest) >= 1 else False
    pure_outcome_reward = bool(rest[1]) if len(rest) >= 2 else False
    stack_boss_reward = bool(rest[2]) if len(rest) >= 3 else False
    enable_v8_obs = bool(rest[3]) if len(rest) >= 4 else False
    smooth_boss_reward = bool(rest[4]) if len(rest) >= 5 else False
    difficulty_mode = str(rest[5]) if len(rest) >= 6 else "mode_multi_abyss"
    negative_hp_penalty = bool(rest[6]) if len(rest) >= 7 else False
    r14_primary_clear = bool(rest[7]) if len(rest) >= 8 else False
    round_gamma = rest[8] if len(rest) >= 9 else None
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
    )
    teacher = TeacherPolicy()

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []

    for i in range(count):
        obs, info = env.reset(seed=seed_start + i)
        ep_obs: list[np.ndarray] = []
        ep_masks: list[np.ndarray] = []
        ep_acts: list[int] = []
        ep_rews: list[float] = []
        ep_boundaries: list[bool] = []
        done = False
        while not done:
            mask = info["action_mask"]
            act = teacher.select_action(env)
            ep_obs.append(obs)
            ep_masks.append(mask)
            ep_acts.append(act)
            obs, rew, done, _, info = env.step(act)
            ep_rews.append(rew)
            ep_boundaries.append(info["round_ended"])

        ep_rets = compute_training_returns(ep_rews, ep_boundaries, round_gamma)
        obs_list.extend(ep_obs)
        mask_list.extend(ep_masks)
        act_list.extend(ep_acts)
        ret_list.extend(ep_rets)

    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(mask_list, dtype=np.bool_),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
    )


class _EvalAccumulator:
    """串行与批量向量化评测共享的统一统计汇总器，确保 EvalStats 字段与数值 100% 一致。"""

    def __init__(self, core_covenants: tuple[str, ...]):
        self.clears = 0
        self.rounds: list[int] = []
        self.hps: list[int] = []
        self.rewards: list[float] = []
        self.elites: list[int] = []
        self.layers: list[int] = []
        self.core_layers: list[int] = []
        self.zhuli_layers: list[int] = []
        self.focus_stage2 = 0
        self.focus_layers: list[int] = []
        self.levels: list[int] = []
        self.wasted: list[int] = []
        self.frozen_exempt_gold: list[int] = []
        self.frozen_exempt_rounds: list[int] = []
        self.equips: list[int] = []
        self.ranged_deaths: list[int] = []
        self.r14_clears = 0
        self.r15_clears = 0
        self.r14_boss_dmgs: list[float] = []
        self.r15_boss_dmgs: list[float] = []
        self.virtual_hps: list[int] = []
        self.leaks_list: list[int] = []
        self.hp_dmg_list: list[int] = []
        self.would_dies = 0
        self.ethan_flips_list: list[int] = []
        self.ethan_hits_list: list[int] = []
        self.pure_6c = 0
        self.dual_3c = 0
        self.flex_mix = 0
        self.def_pl_tot = 0
        self.def_sl_tot = 0
        self.rng_pl_tot = 0
        self.rng_hi_tot = 0
        self.core_3c_cnt: dict[str, int] = {c: 0 for c in core_covenants}
        self.core_6c_cnt: dict[str, int] = {c: 0 for c in core_covenants}
        self.strat_cnt: dict[str, int] = {}

    def record(self, info: dict[str, Any], ep_rew: float) -> None:
        if info["cleared"]:
            self.clears += 1
        self.rounds.append(info["round"])
        self.hps.append(info["hp"])
        self.rewards.append(ep_rew)
        self.elites.append(info["elites"])
        self.layers.append(info["total_layers"])
        self.core_layers.append(info.get("core_layers", 0))
        self.zhuli_layers.append(info.get("zhuli_layers", 0))
        if info.get("focus_stage", 0) >= 2:
            self.focus_stage2 += 1
        self.focus_layers.append(info.get("focus_layers", 0))
        self.levels.append(info["level"])
        self.wasted.append(info["gold_wasted"])
        self.frozen_exempt_gold.append(int(info.get("frozen_exempt_gold", 0)))
        self.frozen_exempt_rounds.append(int(info.get("frozen_exempt_rounds", 0)))
        self.equips.append(info.get("equip_worn", 0))
        self.ranged_deaths.append(info.get("ranged_deaths", 0))
        if info.get("r14_boss_cleared", False):
            self.r14_clears += 1
        if info.get("r15_boss_cleared", False):
            self.r15_clears += 1
        self.r14_boss_dmgs.append(float(info.get("r14_boss_dmg_ratio", 0.0)))
        self.r15_boss_dmgs.append(float(info.get("r15_boss_dmg_ratio", 0.0)))
        self.virtual_hps.append(int(info.get("virtual_hp", info.get("hp", 0))))
        self.leaks_list.append(int(info.get("leaks", 0)))
        self.hp_dmg_list.append(int(info.get("hp_damage_taken", 0)))
        if info.get("would_have_died", False):
            self.would_dies += 1
        self.ethan_flips_list.append(int(info.get("ethan_flips", 0)))
        self.ethan_hits_list.append(int(info.get("ethan_focus_hits", 0)))
        c_stages: dict[str, int] = info.get("core_stages") or {}
        n_s2 = sum(1 for st in c_stages.values() if st >= 2)
        n_s1 = sum(1 for st in c_stages.values() if st >= 1)
        if n_s2 >= 1:
            self.pure_6c += 1
        elif n_s1 >= 2:
            self.dual_3c += 1
        else:
            self.flex_mix += 1
        for cname, st in c_stages.items():
            if st >= 1:
                self.core_3c_cnt[cname] = self.core_3c_cnt.get(cname, 0) + 1
            if st >= 2:
                self.core_6c_cnt[cname] = self.core_6c_cnt.get(cname, 0) + 1
        sid = str(info.get("strategy") or "")
        if sid:
            self.strat_cnt[sid] = self.strat_cnt.get(sid, 0) + 1
        self.def_pl_tot += int(info.get("defender_placements", 0))
        self.def_sl_tot += int(info.get("defender_sealed", 0))
        self.rng_pl_tot += int(info.get("ranged_placements", 0))
        self.rng_hi_tot += int(info.get("ranged_high", 0))

    def finalize(self, num_episodes: int) -> EvalStats:
        denom = max(1, int(num_episodes))
        cr = self.clears / denom
        se = math.sqrt(max(0.0, cr * (1.0 - cr)) / float(denom))
        cr_lcb = max(0.0, cr - 0.5 * se)
        top_strats = dict(sorted(self.strat_cnt.items(), key=lambda kv: kv[1], reverse=True)[:5])
        return EvalStats(
            episodes=num_episodes,
            clear_rate=cr,
            avg_round=float(np.mean(self.rounds)),
            avg_hp=float(np.mean(self.hps)),
            avg_reward=float(np.mean(self.rewards)),
            avg_elites=float(np.mean(self.elites)),
            avg_layers=float(np.mean(self.layers)),
            avg_level=float(np.mean(self.levels)),
            avg_gold_wasted=float(np.mean(self.wasted)),
            avg_frozen_exempt_gold=float(np.mean(self.frozen_exempt_gold)),
            avg_frozen_exempt_rounds=float(np.mean(self.frozen_exempt_rounds)),
            avg_equip_worn=float(np.mean(self.equips)),
            avg_core_layers=float(np.mean(self.core_layers)),
            avg_zhuli_layers=float(np.mean(self.zhuli_layers)),
            focus_stage2_rate=self.focus_stage2 / denom,
            avg_focus_layers=float(np.mean(self.focus_layers)),
            avg_ranged_deaths=float(np.mean(self.ranged_deaths)),
            pure_6core_rate=self.pure_6c / denom,
            dual_3core_rate=self.dual_3c / denom,
            flex_mix_rate=self.flex_mix / denom,
            defender_sealed_rate=self.def_sl_tot / max(1, self.def_pl_tot),
            ranged_high_rate=self.rng_hi_tot / max(1, self.rng_pl_tot),
            r14_clear_rate=self.r14_clears / denom,
            r15_clear_rate=self.r15_clears / denom,
            r14_boss_dmg_ratio=float(np.mean(self.r14_boss_dmgs)),
            r15_boss_dmg_ratio=float(np.mean(self.r15_boss_dmgs)),
            avg_virtual_hp=float(np.mean(self.virtual_hps)),
            avg_leaks=float(np.mean(self.leaks_list)),
            avg_hp_damage=float(np.mean(self.hp_dmg_list)),
            would_die_rate=self.would_dies / denom,
            avg_ethan_flips=float(np.mean(self.ethan_flips_list)),
            avg_ethan_focus_hits=float(np.mean(self.ethan_hits_list)),
            clear_rate_lcb=cr_lcb,
            core_3c_rates={k: round(v / denom, 4) for k, v in self.core_3c_cnt.items()},
            core_6c_rates={k: round(v / denom, 4) for k, v in self.core_6c_cnt.items()},
            top_strategies=top_strats,
        )


def evaluate_teacher(
    data_dir: Path,
    num_episodes: int = 100,
    seed_base: int = 90000,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    stage2_focus_weight: float = 0.0,
    greedy_stack_mode: bool = False,
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    smooth_boss_reward: bool = False,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
) -> EvalStats:
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
        boss_hp_scale=1.0,
    )
    teacher = TeacherPolicy()
    return _evaluate_loop(env, lambda o, m, e: teacher.select_action(e), num_episodes, seed_base)


def evaluate_model(
    model: StrongholdActorCritic,
    device: torch.device,
    data_dir: Path,
    num_episodes: int = 100,
    seed_base: int = 90000,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    stage2_focus_weight: float = 0.0,
    greedy_stack_mode: bool = False,
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    smooth_boss_reward: bool = False,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
    eval_batch_envs: int = 32,
    use_bf16: bool = False,
) -> EvalStats:
    """固定种子评测（默认 32 环境批量推理提速 10–25x，且永远锁定 boss_hp_scale=1.0 满血）。"""
    env_kwargs = dict(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
        boss_hp_scale=1.0,
    )
    was_training = model.training
    model.eval()
    try:
        batch_n = max(1, min(int(eval_batch_envs), int(num_episodes)))
        if batch_n <= 1:
            env = StrongholdRLEnv(**env_kwargs)
            return _evaluate_loop(env, lambda o, m, e: predict_single(model, o, m, device, deterministic=True), num_episodes, seed_base)

        envs = [StrongholdRLEnv(**env_kwargs) for _ in range(batch_n)]
        acc = _EvalAccumulator(envs[0].catalog.core_covenants)
        obs_dim = envs[0].obs_dim
        num_actions = envs[0].num_actions
        cur_obs = np.zeros((batch_n, obs_dim), dtype=np.float32)
        cur_mask = np.zeros((batch_n, num_actions), dtype=np.bool_)
        ep_rews = np.zeros(batch_n, dtype=np.float64)
        active = np.ones(batch_n, dtype=np.bool_)
        next_ep = 0
        for i in range(batch_n):
            o, info = envs[i].reset(seed=seed_base + next_ep)
            next_ep += 1
            cur_obs[i] = o
            cur_mask[i] = info["action_mask"]

        amp_ok = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        with torch.no_grad():
            while bool(active.any()):
                idx_act = np.flatnonzero(active)
                obs_t = torch.from_numpy(cur_obs[idx_act]).to(device)
                mask_t = torch.from_numpy(cur_mask[idx_act]).to(device)
                if amp_ok:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = model(obs_t, mask_t)
                else:
                    logits, _ = model(obs_t, mask_t)
                acts = torch.argmax(logits, dim=-1).cpu().numpy()
                for local_k, slot_i in enumerate(idx_act):
                    o, r, done, _, info = envs[int(slot_i)].step(int(acts[local_k]))
                    ep_rews[slot_i] += float(r)
                    if done:
                        acc.record(info, float(ep_rews[slot_i]))
                        ep_rews[slot_i] = 0.0
                        if next_ep < num_episodes:
                            o_new, info_new = envs[int(slot_i)].reset(seed=seed_base + next_ep)
                            next_ep += 1
                            cur_obs[slot_i] = o_new
                            cur_mask[slot_i] = info_new["action_mask"]
                        else:
                            active[slot_i] = False
                    else:
                        cur_obs[slot_i] = o
                        cur_mask[slot_i] = info["action_mask"]
        return acc.finalize(num_episodes)
    finally:
        if was_training:
            model.train()


def _evaluate_loop(env: StrongholdRLEnv, policy_fn: Any, num_episodes: int, seed_base: int) -> EvalStats:
    acc = _EvalAccumulator(env.catalog.core_covenants)
    for i in range(num_episodes):
        obs, info = env.reset(seed=seed_base + i)
        ep_rew = 0.0
        done = False
        while not done:
            act = policy_fn(obs, info["action_mask"], env)
            obs, rew, done, _, info = env.step(act)
            ep_rew += rew
        acc.record(info, ep_rew)
    return acc.finalize(num_episodes)


class VectorizedEnvs:
    """单进程向量环境（支持 V8 观测、CRN 同种子分组、动态 Boss 课程与回合边界信号）。"""

    def __init__(
        self,
        num_envs: int,
        data_dir: Path,
        seed_base: int = 1000,
        focus_faction: str | None = None,
        exclude_factions: tuple[str, ...] = (),
        allowed_strategies: tuple[str, ...] = (),
        stage2_focus_weight: float = 0.0,
        greedy_stack_mode: bool = False,
        enable_tile_placement: bool = False,
        enable_v8_obs: bool = False,
        force_strategy: str | None = None,
        force_strategy_prob: float = 0.0,
        upgrade_elite_gate: bool = False,
        pure_outcome_reward: bool = False,
        stack_boss_reward: bool = False,
        smooth_boss_reward: bool = False,
        difficulty_mode: str = "mode_multi_abyss",
        negative_hp_penalty: bool = False,
        r14_primary_clear: bool = False,
        boss_hp_scale: float = 1.0,
        crn_group_size: int = 1,
        group_id_base: int = 0,
    ):
        from collections import deque as _deque

        self.envs = [
            StrongholdRLEnv(
                data_dir=data_dir,
                seed=seed_base + i,
                focus_faction=focus_faction,
                exclude_factions=exclude_factions,
                allowed_strategies=allowed_strategies or None,
                stage2_focus_weight=stage2_focus_weight,
                greedy_stack_mode=greedy_stack_mode,
                enable_tile_placement=enable_tile_placement or enable_v8_obs,
                enable_v8_obs=enable_v8_obs,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                upgrade_elite_gate=upgrade_elite_gate,
                pure_outcome_reward=pure_outcome_reward,
                stack_boss_reward=stack_boss_reward,
                smooth_boss_reward=smooth_boss_reward,
                difficulty_mode=difficulty_mode,
                negative_hp_penalty=negative_hp_penalty,
                r14_primary_clear=r14_primary_clear,
                boss_hp_scale=boss_hp_scale,
            )
            for i in range(num_envs)
        ]
        self.num_envs = num_envs
        if self.envs:
            self.obs_dim = self.envs[0].obs_dim
            self.num_actions = self.envs[0].num_actions
        elif enable_v8_obs:
            self.obs_dim = V8_OBS_DIM
            self.num_actions = V8_NUM_ACTIONS
        elif enable_tile_placement:
            self.obs_dim = V7_OBS_DIM
            self.num_actions = V7_NUM_ACTIONS
        else:
            self.obs_dim = OBS_DIM
            self.num_actions = NUM_ACTIONS
        self._next_seed = seed_base + num_envs
        self._group_size = max(1, int(crn_group_size)) if num_envs >= max(2, int(crn_group_size)) else 1
        self._next_group_id = int(group_id_base)
        self._target_scales = [float(boss_hp_scale)] * num_envs
        self._pending_seeds: list[Any] = [_deque() for _ in range(num_envs)]
        self._cur_group_ids = np.full(num_envs, -1, dtype=np.int64)
        self.ep_returns = np.zeros(num_envs, dtype=np.float32)
        self.last_round_ends = np.zeros(num_envs, dtype=np.bool_)
        self.last_wave_leaked = np.zeros(num_envs, dtype=np.bool_)
        self.last_seed_groups = np.full(num_envs, -1, dtype=np.int64)
        self.last_boss_scales = np.full(num_envs, float(boss_hp_scale), dtype=np.float32)

    def state_dict(self) -> dict[str, Any]:
        # 同时保存未结束的对局、独立 RNG、CRN 种子队列和待生效的课程倍率。
        return dict(vars(self))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for key in ("num_envs", "obs_dim", "num_actions", "_group_size"):
            if state.get(key) != getattr(self, key):
                raise ValueError(f"续训环境配置不匹配: {key}")
        if len(state["envs"]) != self.num_envs or set(state) != set(vars(self)):
            raise ValueError("续训环境状态不完整或版本不匹配")
        vars(self).update(state)

    def _alloc_seed_for_slot(self, slot_i: int) -> tuple[int, int, float]:
        g = self._group_size
        if g <= 1:
            sd = self._next_seed
            self._next_seed += 1
            return -1, sd, self._target_scales[slot_i]
        if not self._pending_seeds[slot_i]:
            grp_idx = slot_i // g
            s0 = grp_idx * g
            s1 = min(self.num_envs, s0 + g)
            gid = self._next_group_id
            self._next_group_id += 1
            sd = self._next_seed
            self._next_seed += 1
            for k in range(s0, s1):
                self._pending_seeds[k].append((gid, sd, self._target_scales[s0]))
        return self._pending_seeds[slot_i].popleft()

    def set_boss_hp_scales(self, scales: list[float]) -> None:
        # 将倍率与同组种子一起分配，早结束的槽位不会改变同组其他局的难度。
        if len(scales) != self.num_envs:
            raise ValueError("课程倍率数量与环境数不匹配")
        self._target_scales = list(scales)

    def reset_all(self) -> tuple[np.ndarray, np.ndarray]:
        obs_arr = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        mask_arr = np.zeros((self.num_envs, self.num_actions), dtype=np.bool_)
        for q in self._pending_seeds:
            q.clear()
        for i, env in enumerate(self.envs):
            gid, sd, scale = self._alloc_seed_for_slot(i)
            env.set_boss_hp_scale(scale)
            o, info = env.reset(seed=sd)
            self._cur_group_ids[i] = gid
            obs_arr[i] = o
            mask_arr[i] = info["action_mask"]
            self.last_boss_scales[i] = env.boss_hp_scale
        self.ep_returns.fill(0.0)
        self.last_round_ends.fill(False)
        self.last_wave_leaked.fill(False)
        self.last_seed_groups[:] = self._cur_group_ids
        return obs_arr, mask_arr

    def step_all(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_arr = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        mask_arr = np.zeros((self.num_envs, self.num_actions), dtype=np.bool_)
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        finished: list[dict[str, Any]] = []

        self.last_seed_groups[:] = self._cur_group_ids
        for i, env in enumerate(self.envs):
            o, r, done, _, info = env.step(int(actions[i]))
            rews[i] = r
            dones[i] = done
            self.last_round_ends[i] = bool(info.get("round_ended", False))
            self.last_wave_leaked[i] = bool(info.get("wave_leaked", False))
            self.last_boss_scales[i] = float(info.get("boss_hp_scale", env.boss_hp_scale))
            self.ep_returns[i] += r
            if done:
                info["episode_return"] = float(self.ep_returns[i])
                info["env_idx"] = i
                info["seed_group_id"] = int(self._cur_group_ids[i])
                info["boss_hp_scale"] = float(env.boss_hp_scale)
                finished.append(info)
                self.ep_returns[i] = 0.0
                gid, sd, scale = self._alloc_seed_for_slot(i)
                env.set_boss_hp_scale(scale)
                o, info_new = env.reset(seed=sd)
                self._cur_group_ids[i] = gid
                obs_arr[i] = o
                mask_arr[i] = info_new["action_mask"]
            else:
                obs_arr[i] = o
                mask_arr[i] = info["action_mask"]

        return obs_arr, mask_arr, rews, dones, finished

    def close(self) -> None:
        pass


def _env_worker_loop(
    conn: Any,
    count: int,
    data_dir_str: str,
    seed_base: int,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    stage2_focus_weight: float = 0.0,
    greedy_stack_mode: bool = False,
    enable_tile_placement: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    enable_v8_obs: bool = False,
    smooth_boss_reward: bool = False,
    boss_hp_scale: float = 1.0,
    crn_group_size: int = 1,
    group_id_base: int = 0,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
) -> None:
    """多核并行采样工作进程：独立承载 count 个物理塔防仿真环境，吃满多核 CPU 喂饱 RTX 5090。"""
    vec = VectorizedEnvs(
        num_envs=count,
        data_dir=Path(data_dir_str),
        seed_base=seed_base,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
        boss_hp_scale=boss_hp_scale,
        crn_group_size=crn_group_size,
        group_id_base=group_id_base,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                o, m = vec.reset_all()
                conn.send((o, m, vec.last_seed_groups.copy(), vec.last_boss_scales.copy()))
            elif cmd == "step":
                o, m, r, d, fin = vec.step_all(payload)
                conn.send((
                    o,
                    m,
                    r,
                    d,
                    fin,
                    vec.last_round_ends.copy(),
                    vec.last_wave_leaked.copy(),
                    vec.last_seed_groups.copy(),
                    vec.last_boss_scales.copy(),
                ))
            elif cmd == "state":
                conn.send(vec.state_dict())
            elif cmd == "restore":
                try:
                    vec.load_state_dict(payload)
                except (KeyError, ValueError, TypeError) as exc:
                    conn.send(str(exc))
                else:
                    conn.send(None)
            elif cmd == "set_scales":
                vec.set_boss_hp_scales(payload)
                conn.send(True)
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocVecEnv:
    """多进程并行仿真器（Windows spawn 安全，支持 V8 / CRN 同组对齐 / 动态 Boss 课程）。"""

    def __init__(
        self,
        num_envs: int,
        num_workers: int,
        data_dir: Path,
        seed_base: int = 20000,
        focus_faction: str | None = None,
        exclude_factions: tuple[str, ...] = (),
        allowed_strategies: tuple[str, ...] = (),
        stage2_focus_weight: float = 0.0,
        greedy_stack_mode: bool = False,
        enable_tile_placement: bool = False,
        enable_v8_obs: bool = False,
        force_strategy: str | None = None,
        force_strategy_prob: float = 0.0,
        upgrade_elite_gate: bool = False,
        pure_outcome_reward: bool = False,
        stack_boss_reward: bool = False,
        smooth_boss_reward: bool = False,
        difficulty_mode: str = "mode_multi_abyss",
        negative_hp_penalty: bool = False,
        r14_primary_clear: bool = False,
        boss_hp_scale: float = 1.0,
        crn_group_size: int = 1,
    ):
        self.num_envs = num_envs
        g = max(1, int(crn_group_size))
        # 开启 CRN 时按整组切分到各 worker，避免跨进程拆组
        if g > 1 and num_envs >= g:
            max_w = max(1, num_envs // g)
            self.num_workers = max(1, min(num_workers, max_w))
            n_groups = num_envs // g
            rem_envs = num_envs - n_groups * g
            g_base = n_groups // self.num_workers
            g_rem = n_groups % self.num_workers
            counts = [(g_base + (1 if wi < g_rem else 0)) * g for wi in range(self.num_workers)]
            counts[-1] += rem_envs
        else:
            self.num_workers = max(1, min(num_workers, num_envs))
            base = num_envs // self.num_workers
            rem = num_envs % self.num_workers
            counts = [base + (1 if wi < rem else 0) for wi in range(self.num_workers)]

        ctx = mp.get_context("spawn")
        self.conns: list[Any] = []
        self.procs: list[Any] = []
        self.slices: list[tuple[int, int]] = []
        self.last_round_ends = np.zeros(num_envs, dtype=np.bool_)
        self.last_wave_leaked = np.zeros(num_envs, dtype=np.bool_)
        self.last_seed_groups = np.full(num_envs, -1, dtype=np.int64)
        self.last_boss_scales = np.full(num_envs, float(boss_hp_scale), dtype=np.float32)

        cursor = 0
        try:
            for wi, cnt in enumerate(counts):
                parent_c, child_c = ctx.Pipe()
                try:
                    p = ctx.Process(
                        target=_env_worker_loop,
                        args=(
                            child_c,
                            cnt,
                            str(data_dir),
                            seed_base + wi * 100000,
                            focus_faction,
                            exclude_factions,
                            allowed_strategies,
                            stage2_focus_weight,
                            greedy_stack_mode,
                            enable_tile_placement,
                            force_strategy,
                            force_strategy_prob,
                            upgrade_elite_gate,
                            pure_outcome_reward,
                            stack_boss_reward,
                            enable_v8_obs,
                            smooth_boss_reward,
                            boss_hp_scale,
                            g,
                            wi * 1000000,
                            difficulty_mode,
                            negative_hp_penalty,
                            r14_primary_clear,
                        ),
                        daemon=True,
                    )
                    p.start()
                except Exception:
                    try:
                        parent_c.close()
                    except Exception:
                        pass
                    try:
                        child_c.close()
                    except Exception:
                        pass
                    raise
                child_c.close()
                self.conns.append(parent_c)
                self.procs.append(p)
                self.slices.append((cursor, cursor + cnt))
                cursor += cnt
        except Exception:
            self.close()
            raise

    def set_boss_hp_scales(self, scales: list[float]) -> None:
        for c, (s0, s1) in zip(self.conns, self.slices):
            sub = [float(scales[i]) if i < len(scales) else float(scales[-1] if scales else 1.0) for i in range(s0, s1)]
            c.send(("set_scales", sub))
        for c in self.conns:
            c.recv()

    def reset_all(self) -> tuple[np.ndarray, np.ndarray]:
        for c in self.conns:
            c.send(("reset", None))
        obs_list, mask_list, gid_list, sc_list = [], [], [], []
        for c in self.conns:
            o, m, gids, scs = c.recv()
            obs_list.append(o)
            mask_list.append(m)
            gid_list.append(gids)
            sc_list.append(scs)
        self.last_round_ends.fill(False)
        self.last_wave_leaked.fill(False)
        self.last_seed_groups = np.concatenate(gid_list, axis=0)
        self.last_boss_scales = np.concatenate(sc_list, axis=0)
        return np.concatenate(obs_list, axis=0), np.concatenate(mask_list, axis=0)

    def step_all(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for c, (s0, s1) in zip(self.conns, self.slices):
            c.send(("step", actions[s0:s1]))
        obs_list, mask_list, rew_list, done_list = [], [], [], []
        re_list, lk_list, gid_list, sc_list = [], [], [], []
        finished: list[dict[str, Any]] = []
        for c, (s0, _s1) in zip(self.conns, self.slices):
            o, m, r, d, fin, re_arr, lk_arr, gid_arr, sc_arr = c.recv()
            obs_list.append(o)
            mask_list.append(m)
            rew_list.append(r)
            done_list.append(d)
            re_list.append(re_arr)
            lk_list.append(lk_arr)
            gid_list.append(gid_arr)
            sc_list.append(sc_arr)
            for item in fin:
                item["env_idx"] = int(item.get("env_idx", 0)) + s0
            finished.extend(fin)
        self.last_round_ends = np.concatenate(re_list, axis=0)
        self.last_wave_leaked = np.concatenate(lk_list, axis=0)
        self.last_seed_groups = np.concatenate(gid_list, axis=0)
        self.last_boss_scales = np.concatenate(sc_list, axis=0)
        return (
            np.concatenate(obs_list, axis=0),
            np.concatenate(mask_list, axis=0),
            np.concatenate(rew_list, axis=0),
            np.concatenate(done_list, axis=0),
            finished,
        )

    def state_dict(self) -> dict[str, Any]:
        for c in self.conns:
            c.send(("state", None))
        return {"slices": self.slices.copy(), "workers": [c.recv() for c in self.conns]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("slices") != self.slices or len(state["workers"]) != len(self.conns):
            raise ValueError("续训进程划分与保存时不一致")
        workers = state["workers"]
        for c, worker in zip(self.conns, workers):
            c.send(("restore", worker))
        errors = [c.recv() for c in self.conns]
        if any(errors):
            raise ValueError(f"恢复采样进程失败: {errors}")
        for key in ("last_round_ends", "last_wave_leaked", "last_seed_groups", "last_boss_scales"):
            setattr(self, key, np.concatenate([w[key] for w in workers]))

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
            finally:
                try:
                    c.close()
                except Exception:
                    pass
        for p in self.procs:
            try:
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        self.conns.clear()
        self.procs.clear()


class TrainLogger:
    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.text_path = log_dir / "train.log"
        self.metrics_path = log_dir / "metrics.jsonl"
        self._fp = self.text_path.open("a", encoding="utf-8")

    def info(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._fp.write(line + "\n")
        self._fp.flush()

    def metric(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._fp.close()


def _capture_rng_state(device: Any, sil_rng: np.random.Generator) -> dict[str, Any]:
    state = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "sil": sil_rng.bit_generator.state,
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any], device: Any, sil_rng: np.random.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    sil_rng.bit_generator.state = state["sil"]
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        torch.save(payload, candidate)
        candidate.replace(path)


def save_checkpoint(
    model: StrongholdActorCritic,
    optimizer: Any,
    path: Path,
    meta: dict[str, Any],
    export_onnx_path: Path | None = None,
    *,
    training_state: dict[str, Any] | None = None,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "obs_dim": model.obs_dim,
        "num_actions": model.num_actions,
        "hidden_dim": model.hidden_dim,
        "num_blocks": model.num_blocks,
        "use_hl_gauss_value": bool(getattr(model, "use_hl_gauss_value", False)),
        "hl_num_bins": int(getattr(model, "hl_num_bins", 51)),
        "use_aux_heads": bool(getattr(model, "use_aux_heads", False)),
        "use_simba_norm": bool(getattr(model, "use_simba_norm", False)),
        "meta": meta,
    }
    if training_state is not None:
        payload["training_state"] = training_state
    _write_checkpoint(path, payload)
    if export_onnx_path is not None:
        try:
            model.export_onnx(export_onnx_path)
        except Exception as exc:
            raise RuntimeError(f"权重已保存至 {path}，ONNX 导出失败: {export_onnx_path}") from exc


def run_bc_pretraining(
    model: StrongholdActorCritic,
    device: torch.device,
    data_dir: Path,
    bc_episodes: int,
    bc_epochs: int,
    batch_size: int,
    lr: float,
    workers: int,
    logger: TrainLogger,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    stage2_focus_weight: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    smooth_boss_reward: bool = False,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
    round_gamma: float | None = None,
) -> None:
    if bc_episodes <= 0 or bc_epochs <= 0:
        return
    t0 = time.perf_counter()
    logger.info(
        f"[Stage 1 模仿学习 BC] 正在用规则老师采集 {bc_episodes} 局示范轨迹（workers={workers} | 专精={focus_faction or '通才'} | 6核权重={stage2_focus_weight:.2f} | 升本门控={upgrade_elite_gate} | 纯胜负={pure_outcome_reward} | 叠层Boss={stack_boss_reward} | 混采={force_strategy or '无'}@{force_strategy_prob:.2f} | V7逐格={enable_tile_placement} | V8实体={enable_v8_obs}）..."
    )

    if workers > 1 and bc_episodes >= 40:
        per = max(1, math.ceil(bc_episodes / workers))
        chunks = []
        rem = bc_episodes
        seed_cursor = 10000
        while rem > 0:
            cnt = min(per, rem)
            chunks.append(
                (
                    seed_cursor,
                    cnt,
                    str(data_dir),
                    focus_faction,
                    exclude_factions,
                    allowed_strategies,
                    enable_tile_placement or enable_v8_obs,
                    force_strategy,
                    force_strategy_prob,
                    stage2_focus_weight,
                    upgrade_elite_gate,
                    pure_outcome_reward,
                    stack_boss_reward,
                    enable_v8_obs,
                    smooth_boss_reward,
                    difficulty_mode,
                    negative_hp_penalty,
                    r14_primary_clear,
                    round_gamma,
                )
            )
            seed_cursor += cnt
            rem -= cnt
        with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            results = list(ex.map(_collect_teacher_chunk, chunks))
        obs_all = np.concatenate([r[0] for r in results], axis=0)
        mask_all = np.concatenate([r[1] for r in results], axis=0)
        act_all = np.concatenate([r[2] for r in results], axis=0)
        ret_all = np.concatenate([r[3] for r in results], axis=0)
    else:
        obs_all, mask_all, act_all, ret_all = _collect_teacher_chunk(
            (
                10000,
                bc_episodes,
                str(data_dir),
                focus_faction,
                exclude_factions,
                allowed_strategies,
                enable_tile_placement or enable_v8_obs,
                force_strategy,
                force_strategy_prob,
                stage2_focus_weight,
                upgrade_elite_gate,
                pure_outcome_reward,
                stack_boss_reward,
                enable_v8_obs,
                smooth_boss_reward,
                difficulty_mode,
                negative_hp_penalty,
                r14_primary_clear,
                round_gamma,
            )
        )

    n_samples = len(act_all)
    logger.info(f"[Stage 1 BC] 采集完成：共 {n_samples:,} 条状态-动作样本（耗时 {time.perf_counter() - t0:.1f}s），开始监督预训练...")

    obs_t = torch.from_numpy(obs_all).to(device)
    mask_t = torch.from_numpy(mask_all).to(device)
    act_t = torch.from_numpy(act_all).to(device)
    ret_t = torch.from_numpy(ret_all).to(device)

    bc_bs = min(batch_size, 512)
    sample_w: torch.Tensor | None = None
    if stage2_focus_weight > 0.0 and n_samples > 100:
        ret_std = float(ret_t.std().item())
        if ret_std > 1e-4:
            sample_w = torch.clamp(1.0 + (ret_t - ret_t.mean()) / ret_std * 0.30, 0.70, 1.75)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, bc_epochs), eta_min=lr * 0.15)
    model.train()
    for epoch in range(1, bc_epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_acc = 0.0
        batches = 0
        for start in range(0, n_samples, bc_bs):
            idx = perm[start : start + bc_bs]
            if getattr(model, "use_hl_gauss_value", False):
                logits, values, v_logits, _ = model.forward_train(obs_t[idx], mask_t[idx])
                v_loss = model.hl_gauss_value_loss(v_logits, ret_t[idx])
            else:
                logits, values = model(obs_t[idx], mask_t[idx])
                v_loss = F.smooth_l1_loss(values, ret_t[idx], beta=5.0)
            if sample_w is not None:
                pi_loss = (F.cross_entropy(logits, act_t[idx], reduction="none") * sample_w[idx]).mean()
            else:
                pi_loss = F.cross_entropy(logits, act_t[idx])
            loss = pi_loss + 0.05 * v_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_pi_loss += float(pi_loss.item())
            total_v_loss += float(v_loss.item())
            total_acc += float((logits.argmax(dim=-1) == act_t[idx]).float().mean().item())
            batches += 1
        sched.step()

        if epoch == 1 or epoch == bc_epochs or epoch % max(1, bc_epochs // 4) == 0:
            logger.info(
                f"  [BC Epoch {epoch:02d}/{bc_epochs:02d}] "
                f"策略Loss={total_pi_loss / batches:.4f} | 价值Loss={total_v_loss / batches:.3f} | "
                f"模仿准确率={100.0 * total_acc / batches:.1f}%"
            )


def run_dream_bc_injection(
    model: StrongholdActorCritic,
    device: torch.device,
    data_dir: Path,
    faction: str,
    episodes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    allowed_strategies: tuple[str, ...],
    logger: TrainLogger,
    exclude_factions: tuple[str, ...] = (),
    stage2_focus_weight: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    smooth_boss_reward: bool = False,
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    migrated_tile_head: bool = False,
    v6_ref_state: dict[str, torch.Tensor] | None = None,
    kl_weight: float = 3.20,
    round_gamma: float | None = None,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
) -> None:
    """用定制理论最胡毕业阵容录像对模型做轻度 BC 注入（支持同维可调 KL 保护与 V6->V7 分阶段 KL 及 V8 2119 维实体观测）。"""
    if episodes <= 0 or epochs <= 0 or faction not in DREAM_BLUEPRINTS:
        return
    t0 = time.perf_counter()
    split_v7_kl = bool((enable_tile_placement or enable_v8_obs) and migrated_tile_head and (not enable_v8_obs))
    kl_w = max(0.0, float(kl_weight))
    logger.info(
        f"[定制胡局 BC 注入] 正在为「{faction}」生成 {episodes} 局理论最胡毕业示范录像"
        f"（混采={force_strategy or '无'}@{force_strategy_prob:.2f} | V7逐格={enable_tile_placement} | V8实体={enable_v8_obs} | V6->V7分段KL={split_v7_kl} | KL权重={kl_w:.2f}）..."
    )
    obs_all, mask_all, act_all, ret_all, dstats = collect_dream_bc_dataset(
        data_dir=data_dir,
        faction=faction,
        episodes=episodes,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        stage2_focus_weight=stage2_focus_weight,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
        round_gamma=round_gamma,
    )
    n_samples = len(act_all)
    logger.info(
        f"[定制胡局 BC] 采集完成（耗时 {time.perf_counter() - t0:.1f}s）：{dstats['episodes']} 局 / {n_samples:,} 步 | "
        f"通关率={100 * dstats['clear_rate']:.1f}% | 6核达成率={100 * dstats['stage2_rate']:.1f}% | "
        f"均本={dstats['avg_level']:.2f} | 均{faction}层={dstats['avg_focus_layers']:.1f}"
    )
    if n_samples == 0:
        return

    import copy

    obs_t = torch.from_numpy(obs_all).to(device)
    mask_t = torch.from_numpy(mask_all).to(device)
    act_t = torch.from_numpy(act_all).to(device)
    ret_t = torch.from_numpy(ret_all).to(device)

    v6_ref_model: StrongholdActorCritic | None = None
    if (
        split_v7_kl
        and v6_ref_state is not None
        and "policy_global.weight" in v6_ref_state
        and tuple(v6_ref_state["policy_global.weight"].shape[:1]) == (NUM_ACTIONS,)
    ):
        v6_ref_model = StrongholdActorCritic(
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            hidden_dim=model.hidden_dim,
            num_blocks=model.num_blocks,
        ).to(device)
        v6_ref_model.load_state_dict(v6_ref_state)
        v6_ref_model.eval()
        for p_v6 in v6_ref_model.parameters():
            p_v6.requires_grad_(False)

    base_model: StrongholdActorCritic | None = None
    if split_v7_kl or kl_w > 0.0:
        base_model = copy.deepcopy(model).eval()
        for p_b in base_model.parameters():
            p_b.requires_grad_(False)

    if split_v7_kl and getattr(model, "has_tile_head", False):
        tile_prefixes = ("enc_place_unit.", "enc_tile.", "tile_pos_emb", "ptr_tile_q.", "ptr_tile_unit_q.")
        v7_new_params = [p for n, p in model.named_parameters() if n.startswith(tile_prefixes)]
        base_params = [p for n, p in model.named_parameters() if not n.startswith(tile_prefixes)]
        opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr},
                {"params": v7_new_params, "lr": lr * 4.5},
            ],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_acc = 0.0
        shop_correct = 0
        shop_total = 0
        place_correct = 0
        place_total = 0
        batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            act_mb = act_t[idx]
            if getattr(model, "use_hl_gauss_value", False):
                logits, values, v_logits, _ = model.forward_train(obs_t[idx], mask_t[idx])
                v_loss = model.hl_gauss_value_loss(v_logits, ret_t[idx])
            else:
                logits, values = model(obs_t[idx], mask_t[idx])
                v_loss = F.smooth_l1_loss(values, ret_t[idx], beta=5.0)
            log_probs = F.log_softmax(logits, dim=-1)

            if split_v7_kl:
                shop_m = act_mb < ACT_PLACE_START
                place_m = ~shop_m
                loss = 0.02 * v_loss
                pi_report = 0.0
                if shop_m.any():
                    with torch.no_grad():
                        if v6_ref_model is not None:
                            obs_v6 = obs_t[idx][shop_m, :OBS_DIM]
                            mask_v6 = mask_t[idx][shop_m, :NUM_ACTIONS].clone()
                            end_ok = mask_v6[:, ACT_END_BALANCED]
                            mask_v6[:, ACT_END_FRONTPUSH] = end_ok
                            mask_v6[:, ACT_END_TURTLE] = end_ok
                            v6_logits, _ = v6_ref_model(obs_v6, mask_v6)
                            v6_probs = F.softmax(v6_logits, dim=-1)
                            shop_target_probs = torch.zeros_like(log_probs[shop_m])
                            shop_target_probs[:, :NUM_ACTIONS] = v6_probs
                            shop_target_probs[:, ACT_END_BALANCED] = v6_probs[
                                :, [ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE]
                            ].sum(dim=-1)
                            shop_target_probs[:, ACT_END_FRONTPUSH] = 0.0
                            shop_target_probs[:, ACT_END_TURTLE] = 0.0
                        else:
                            b_logits, _ = base_model(obs_t[idx][shop_m], mask_t[idx][shop_m])
                            shop_target_probs = F.softmax(b_logits, dim=-1)
                    pi_shop = F.cross_entropy(logits[shop_m], act_mb[shop_m])
                    kl_shop = F.kl_div(log_probs[shop_m], shop_target_probs, reduction="batchmean")
                    w_s = float(shop_m.sum().item()) / float(len(idx))
                    loss = loss + w_s * (0.30 * pi_shop + 1.80 * kl_shop)
                    pi_report += w_s * float(pi_shop.item())
                if place_m.any():
                    pi_place = F.cross_entropy(logits[place_m], act_mb[place_m])
                    w_p = float(place_m.sum().item()) / float(len(idx))
                    loss = loss + w_p * (1.00 * pi_place)
                    pi_report += w_p * float(pi_place.item())
                pi_loss_val = pi_report
            else:
                pi_loss = F.cross_entropy(logits, act_mb)
                if kl_w > 0.0 and base_model is not None:
                    with torch.no_grad():
                        base_logits, _ = base_model(obs_t[idx], mask_t[idx])
                        base_probs = F.softmax(base_logits, dim=-1)
                    kl_anchor = F.kl_div(log_probs, base_probs, reduction="batchmean")
                    pi_w = 0.15 if kl_w >= 2.0 else 0.45
                    loss = pi_w * pi_loss + kl_w * kl_anchor + 0.02 * v_loss
                else:
                    loss = pi_loss + 0.02 * v_loss
                pi_loss_val = float(pi_loss.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            preds = logits.argmax(dim=-1)
            total_pi_loss += pi_loss_val
            total_v_loss += float(v_loss.item())
            total_acc += float((preds == act_mb).float().mean().item())
            if split_v7_kl:
                s_m = act_mb < ACT_PLACE_START
                p_m = ~s_m
                if s_m.any():
                    shop_correct += int((preds[s_m] == act_mb[s_m]).sum().item())
                    shop_total += int(s_m.sum().item())
                if p_m.any():
                    place_correct += int((preds[p_m] == act_mb[p_m]).sum().item())
                    place_total += int(p_m.sum().item())
            batches += 1

        extra_acc = (
            f" (运营Acc={100.0 * shop_correct / max(1, shop_total):.1f}% | 摆位Acc={100.0 * place_correct / max(1, place_total):.1f}%)"
            if split_v7_kl
            else ""
        )
        logger.info(
            f"  [Dream-BC Epoch {epoch:02d}/{epochs:02d}] "
            f"策略Loss={total_pi_loss / batches:.4f} | 价值Loss={total_v_loss / batches:.3f} | "
            f"模仿准确率={100.0 * total_acc / batches:.1f}%{extra_acc}"
        )
    del base_model


def _run_exit_placement_distill(
    model: StrongholdActorCritic,
    device: torch.device,
    data_dir: Path,
    *,
    seed_base: int,
    episodes: int,
    n_trials: int,
    lr: float,
    batch_size: int,
    logger: TrainLogger,
    env_kwargs: dict[str, Any],
) -> int:
    """
    Expert Iteration（ExIt）前瞻摆位搜索蒸馏：
      - 用当前模型跑到 R10–R15 摆位前，运行 Combat-Sim 前瞻局部爬山搜索；
      - 仅当搜索摆位严格优于模型原生摆位时，采集对应逐格摆位 (obs, mask, act) 样本并轻量 CE 蒸馏，
        把推理期前瞻搜索优势永久沉淀进 V7/V8 棋盘指针头！
    """
    if episodes <= 0 or n_trials <= 0 or not getattr(model, "has_tile_head", False):
        return 0
    t0 = time.perf_counter()
    env = StrongholdRLEnv(data_dir=data_dir, **env_kwargs, boss_hp_scale=1.0)
    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    improved_waves = 0
    checked_waves = 0

    was_training = model.training
    model.eval()
    try:
        for ei in range(episodes):
            obs, info = env.reset(seed=seed_base + ei)
            done = False
            while not done:
                mask = info["action_mask"]
                act = predict_single(model, obs, mask, device, deterministic=True)
                # 即将进入 R10–R15 或 Boss 波逐格摆位时，介入 ExIt 搜索对比
                if (
                    (not env.in_placement_phase)
                    and act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE)
                    and (env.round_num >= 10 or env.current_preview.is_boss)
                    and len(env.board) >= 3
                ):
                    obs, _r, done, _, info = env.step(act)
                    if done or not env.in_placement_phase:
                        continue
                    checked_waves += 1
                    units = list(env._pending_place_units)
                    if len(units) < 2:
                        continue
                    # 1) 模拟策略原生逐格摆位（无副作用备份环境摆位状态）
                    saved_placed = list(env._placed_this_wave)
                    policy_placed = []
                    for u_idx, _cu in enumerate(units):
                        p_obs = env.get_obs()
                        p_mask = env.action_mask()
                        p_act = predict_single(model, p_obs, p_mask, device, deterministic=True)
                        row, col = divmod(max(0, p_act - ACT_PLACE_START), BOARD_COLS)
                        pu = TacticalPlacer.sanitize_and_place_unit(
                            env.map_data,
                            units[u_idx],
                            col,
                            row,
                            policy_placed,
                            has_flying=env.current_preview.has_flying,
                        )
                        if pu is not None:
                            policy_placed.append(pu)
                            env._placed_this_wave = list(policy_placed)
                    env._placed_this_wave = saved_placed
                    seed_pl = TacticalPlacer.summarize_placements(env.map_data, policy_placed)

                    # 2) Combat-Sim 前瞻搜索
                    best_pl, meta = search_lookahead_placement(
                        env.map_data,
                        units,
                        env.current_spawns,
                        seed_placement=seed_pl,
                        has_flying=env.current_preview.has_flying,
                        combat_kwargs=env.build_combat_kwargs(),
                        n_trials=n_trials,
                        search_seed=seed_base + ei * 31 + env.round_num,
                        combat_rng_seed=seed_base + ei * 97 + env.round_num * 13,
                    )
                    # 3) 若搜索结果严格优于原生摆位，采集逐格监督样本并按最优摆位继续推进该局
                    if meta.get("improved_over_seed", False) and best_pl.placed:
                        improved_waves += 1
                        # 将 best_pl.placed 按干员名队列映射到 _pending_place_units 顺序
                        by_name_cells: dict[str, list[tuple[int, int]]] = {}
                        for bp in best_pl.placed:
                            by_name_cells.setdefault(bp.unit.name, []).append((bp.col, bp.row))
                        while env.in_placement_phase and not done:
                            cur_idx = len(env._placed_this_wave)
                            if cur_idx >= len(env._pending_place_units):
                                break
                            cur_u = env._pending_place_units[cur_idx]
                            p_obs = env.get_obs()
                            p_mask = env.action_mask()
                            target_cells = by_name_cells.get(cur_u.name)
                            if target_cells:
                                tc, tr = target_cells.pop(0)
                                t_act = ACT_PLACE_START + tr * BOARD_COLS + tc
                            else:
                                t_act = predict_single(model, p_obs, p_mask, device, deterministic=True)
                            if 0 <= t_act < len(p_mask) and bool(p_mask[t_act]):
                                obs_list.append(p_obs)
                                mask_list.append(p_mask)
                                act_list.append(t_act)
                                act_exec = t_act
                            else:
                                act_exec = predict_single(model, p_obs, p_mask, device, deterministic=True)
                            obs, _r, done, _, info = env.step(act_exec)
                    else:
                        # 按原生策略继续摆完
                        while env.in_placement_phase and not done:
                            p_act = predict_single(model, obs, info["action_mask"], device, deterministic=True)
                            obs, _r, done, _, info = env.step(p_act)
                else:
                    obs, _r, done, _, info = env.step(act)

        n_samples = len(act_list)
        if n_samples >= 8:
            obs_t = torch.from_numpy(np.asarray(obs_list, dtype=np.float32)).to(device)
            mask_t = torch.from_numpy(np.asarray(mask_list, dtype=np.bool_)).to(device)
            act_t = torch.from_numpy(np.asarray(act_list, dtype=np.int64)).to(device)
            model.train()
            ex_opt = torch.optim.AdamW(model.parameters(), lr=max(1e-5, lr * 0.5), weight_decay=1e-4)
            ex_bs = min(batch_size, 256)
            last_loss = 0.0
            for _ in range(2):
                perm = torch.randperm(n_samples, device=device)
                for st in range(0, n_samples, ex_bs):
                    mb = perm[st : st + ex_bs]
                    lg, _ = model(obs_t[mb], mask_t[mb])
                    ce = F.cross_entropy(lg, act_t[mb])
                    ex_opt.zero_grad(set_to_none=True)
                    ce.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    ex_opt.step()
                    last_loss = float(ce.item())
            logger.info(
                f"🧭 [ExIt 摆位蒸馏] 检视={checked_waves}波 | 搜索超越={improved_waves}波 | "
                f"蒸馏样本={n_samples} | CE={last_loss:.4f} | 耗时={time.perf_counter() - t0:.1f}s"
            )
        else:
            logger.info(
                f"🧭 [ExIt 摆位蒸馏] 检视={checked_waves}波 | 搜索超越={improved_waves}波 | "
                f"样本不足({n_samples})跳过更新 | 耗时={time.perf_counter() - t0:.1f}s"
            )
        return n_samples
    finally:
        if was_training:
            model.train()


def main() -> int:
    parser = argparse.ArgumentParser(description="《明日方舟·卫戍协议》V5 顶配 Entity Transformer 强化学习训练程序")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"), help="游戏静态数据目录")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs" / "v5_strategy_attention"), help="模型与日志输出目录")
    parser.add_argument("--seed", type=int, default=0, help="模型初始化、抽样、洗牌与并行训练环境种子")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="训练设备")
    parser.add_argument("--hidden-dim", type=int, default=384, help="Entity Transformer d_model 维度（384 ≈ 11M 参数）")
    parser.add_argument("--num-blocks", type=int, default=4, help="Transformer 自注意力层数")
    parser.add_argument("--bc-episodes", type=int, default=1000, help="Stage 1 模仿学习采集局数")
    parser.add_argument("--bc-epochs", type=int, default=10, help="Stage 1 模仿学习训练轮数")
    parser.add_argument("--bc-workers", type=int, default=4, help="Stage 1 采集进程数")
    parser.add_argument("--ppo-updates", type=int, default=1200, help="Stage 2 PPO 更新总轮数")
    parser.add_argument("--num-envs", type=int, default=64, help="并行仿真环境数")
    parser.add_argument("--env-workers", type=int, default=8, help="多核采样工作进程数（1=单进程，8=多核榨干CPU与5090）")
    parser.add_argument("--steps-per-env", type=int, default=256, help="每次更新每环境采样步数")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="每次更新 PPO 复训轮数")
    parser.add_argument("--minibatch-size", type=int, default=1024, help="PPO 小批量大小")
    parser.add_argument("--lr", type=float, default=2.2e-4, help="PPO 初始学习率")
    parser.add_argument("--eval-interval", type=int, default=40, help="每隔多少轮 PPO 做一次固定集评测")
    parser.add_argument("--eval-episodes", type=int, default=100, help="每次评测的对局数")
    parser.add_argument("--resume", default=None, help="从 latest.pt 或 upd_*.pt 恢复训练；旧版权重只能部分恢复")
    parser.add_argument("--init-from", default=None, help="从已有权重 .pt 热启动微调（新环境/新经济规则，轮次与学习率从头开始）")
    parser.add_argument("--focus-faction", "--faction", dest="focus_faction", default=None, help="单阵营绝活专精训练目标（如 乌萨斯/萨尔贡/炎/伊比利亚/维多利亚；锁定永不被Ban）")
    parser.add_argument("--exclude-factions", default="", help="训练时强制 Ban 掉的核心阵营，逗号分隔（默认空，允许其他阵营打工）")
    parser.add_argument("--allowed-strategies", default="", help="锁定训练用开局策略池，逗号分隔（如 band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta,band_cannot）")
    parser.add_argument("--force-strategy", default="", help="指定高优混合采样开局策略 ID（如 band_closeout 拜松打包速递）")
    parser.add_argument("--force-strategy-prob", type=float, default=0.0, help="每局在3候选策略中保底刷出 --force-strategy 的混合比例（如 0.7 表示 70%% 该策略 + 30%% 常规被动）")
    parser.add_argument("--warm-bc-episodes", type=int, default=0, help="热启动后用最新规则专家采集真实商店示范微调局数（0=关闭）")
    parser.add_argument("--warm-bc-epochs", type=int, default=3, help="热启动规则专家示范微调轮数")
    parser.add_argument("--warm-bc-lr", type=float, default=1.0e-4, help="热启动规则专家示范微调学习率")
    parser.add_argument("--warm-bc-workers", type=int, default=6, help="热启动规则专家示范采集进程数")
    parser.add_argument("--dream-bc-episodes", type=int, default=0, help="定制理论最胡毕业阵容 BC 注入局数（0=关闭，推荐 250~400）")
    parser.add_argument("--dream-bc-epochs", type=int, default=4, help="定制胡局 BC 轻度注入轮数（推荐 3~5，防止洗掉原能力）")
    parser.add_argument("--dream-bc-lr", type=float, default=1.5e-4, help="定制胡局 BC 轻度注入学习率")
    parser.add_argument("--dream-bc-kl-weight", type=float, default=3.20, help="定制胡局 BC 同维 KL 锚定权重（默认 3.20；配合 --warm-bc-first 冷启动推荐 0.35~0.80）")
    parser.add_argument("--warm-bc-first", action="store_true", help="热启动预热顺序开关：开启时先跑 Warm-BC 再跑 Dream-BC（默认关闭，沿用 Dream->Warm 顺序）")
    parser.add_argument("--stage2-focus-weight", type=float, default=0.0, help="6核大阵专精权重（如大乌萨斯设 1.0：激活 4→5→6 核平滑每波奖、6核通关大奖与择优加权）")
    parser.add_argument("--upgrade-elite-gate", action="store_true", help="开启抗裸升本精锐门控：stage2_focus_weight 升本额外奖励要求 L4>=1、L5>=2、L6>=3 精锐（默认关闭）")
    parser.add_argument("--vf-warmup-updates", type=int, default=0, help="PPO 前 N 轮仅更新价值头 value_head、完全冻结策略与主干，平滑吸收 Warm-BC 后奖励尺度切换（默认 0=关闭）")
    parser.add_argument("--pure-outcome-reward", action="store_true", help="开启纯胜负零引导自悟模式：清零一切阵营/升本/合精锐/穿装/叠层/摆位/废钱人工塑形，仅保留纯粹波次守线与胜负通关奖励（默认关闭）")
    parser.add_argument("--ent-coef-start", type=float, default=None, help="PPO 起始熵系数（默认常规 0.009，pure-outcome-reward 下默认 0.015）")
    parser.add_argument("--ent-coef-end", type=float, default=None, help="PPO 终止熵系数（默认 0.002）")
    parser.add_argument("--target-kl", type=float, default=None, help="PPO 早停 KL 阈值（默认常规 0.018，pure-outcome-reward 下默认 0.025）")
    parser.add_argument("--greedy-stack-mode", action="store_true", help="「一瘤到底」极限叠层模式：无视回合掉血与远程阵亡惩罚，全力冲核心/专精叠层（助力仍为0）")
    parser.add_argument("--stack-boss-reward", action="store_true", help="「极限叠层 + Boss 决战」模式：R1–R14 锁 1 血兜底、漏怪仅极微弱扣分，主攻核心叠层与 R14/R15 Boss 击杀通关（默认关闭）")
    parser.add_argument("--enable-tile-placement", action="store_true", help="开启 V7「模型逐格选位(1227维/56动作) + 规则自动定朝向」架构")
    parser.add_argument("--enable-v8-obs", "--v8-obs", action="store_true", help="开启 V8 全实体完整观测(2119维/56动作/96 Tokens，自动启用逐格选位)")
    parser.add_argument("--v8-recipe", action="store_true", help="一键开启 V8 下一代黄金训练配方（V8实体观测 + Round-GAE + 无偏HL-Gauss + 辅助头 + 阶段均衡 + 平滑Boss奖 + 课程 + CRN + SIL + BF16）")
    parser.add_argument("--round-gae", action="store_true", help="启用回合级双折扣 GAE（回合内 gamma=1.0，仅战斗边界折扣）")
    parser.add_argument("--gamma-round", type=float, default=0.96, help="Round-GAE 回合边界折扣因子（默认 0.96）")
    parser.add_argument("--lam-round", type=float, default=0.95, help="Round-GAE 回合边界 lambda（默认 0.95）")
    parser.add_argument("--hl-gauss-value", action="store_true", help="启用无偏 Symlog 51-bin HL-Gauss 分布价值头（天然免 0.20 价值裁剪）")
    parser.add_argument("--hl-num-bins", type=int, default=51, help="HL-Gauss 离散桶数量（默认 51）")
    parser.add_argument("--no-value-clip", action="store_true", help="关闭 PPO 0.20 标量价值裁剪（大跨度回报场景推荐）")
    parser.add_argument("--use-aux-heads", action="store_true", help="启用 3 路训练期辅助监督头（R15 削血 / 核心叠层 / 漏怪，导出 ONNX 自动剥离）")
    parser.add_argument("--aux-coef", type=float, default=0.15, help="训练期辅助监督头损失权重（默认 0.15）")
    parser.add_argument("--use-simba-norm", action="store_true", help="在融合残差块启用 SimBa 风格可学习残差缩放门")
    parser.add_argument("--phase-balance", action="store_true", help="启用选策/商店/摆位三阶段样本均衡加权与动作空间归一化熵")
    parser.add_argument("--strat-loss-weight", type=float, default=4.0, help="阶段均衡：开局选策略步权重（默认 4.0）")
    parser.add_argument("--place-loss-weight", type=float, default=0.75, help="阶段均衡：逐格摆位步权重（默认 0.75）")
    parser.add_argument("--crn-group-size", type=int, default=None, help="CRN 同种子分组大小（默认 1=关闭；v8-recipe 默认 4）")
    parser.add_argument("--crn-alpha", type=float, default=0.25, help="CRN 同组去噪优势融合比例（默认 0.25）")
    parser.add_argument("--boss-curriculum", action="store_true", help="启用自适应 Boss 血量混合课程（30%% 满血锚定 + 70%% 动态爬坡）")
    parser.add_argument("--no-boss-curriculum", action="store_true", help="强制关闭自适应 Boss 血量课程（覆盖 --v8-recipe 默认开启，全程 1.00x 满血）")
    parser.add_argument("--boss-scale-start", type=float, default=0.45, help="Boss 血量课程起始倍率（默认 0.45）")
    parser.add_argument("--smooth-boss-reward", action="store_true", help="启用平滑凸进度 R15 终局 Boss 奖励并软化 stack_boss 低血倍率")
    parser.add_argument(
        "--difficulty-mode",
        default="mode_multi_abyss",
        choices=("mode_multi_abyss", "mode_single_20", "mode_multi_hard", "mode_multi_normal", "mode_multi_funny"),
        help="波次与 Boss 血池难度模式（默认 mode_multi_abyss；单人 20 难请传 mode_single_20）",
    )
    parser.add_argument(
        "--negative-hp-penalty",
        action="store_true",
        help="配合 --stack-boss-reward 锁 1 血练后期，同时追踪有符号虚拟血量（允许变为负数）并对跨 0 与负血掉血持续重罚",
    )
    parser.add_argument(
        "--r14-primary-clear",
        action="store_true",
        help="按官方单人口径：R14 最终攻势打过 Boss 即正式通关（含真存活大奖），R15 隐秘核心作为额外高额奖励内容",
    )
    parser.add_argument("--sil-buffer-size", type=int, default=None, help="SIL 稀缺胜局/高削血轨迹回放池容量（默认 0=关闭；v8-recipe 默认 128）")
    parser.add_argument("--sil-coef", type=float, default=0.15, help="SIL 自我模仿损失权重（默认 0.15）")
    parser.add_argument("--sil-batches", type=int, default=4, help="每轮 PPO 后执行的 SIL 小批量步数（默认 4）")
    parser.add_argument("--exit-placement-interval", type=int, default=0, help="每隔多少轮执行一次 ExIt 前瞻摆位搜索蒸馏（0=关闭，推荐 40）")
    parser.add_argument("--exit-episodes", type=int, default=12, help="每次 ExIt 前瞻蒸馏采样的对局数（默认 12）")
    parser.add_argument("--exit-trials", type=int, default=20, help="每次 ExIt 前瞻摆位搜索预算（默认 20）")
    parser.add_argument("--amp-bf16", action="store_true", help="在支持的 CUDA 显卡（如 RTX 5090）上启用 BF16 混合精度加速")
    parser.add_argument("--eval-batch-envs", type=int, default=32, help="固定集批量并行评测环境数（默认 32；1=串行）")
    parser.add_argument("--anchor-ckpt", default=None, help="冻结参考权重 .pt 路径（用于阶段2分段 KL 防遗忘锚定，默认关闭）")
    parser.add_argument("--anchor-kl-coef", type=float, default=0.0, help="参考 KL 起始权重（如 0.015；0=关闭）")
    parser.add_argument("--anchor-kl-end", type=float, default=0.002, help="参考 KL 终止权重（随轮次线性衰减）")
    parser.add_argument("--anchor-early-mult", type=float, default=0.15, help="R1–R2 与开局选策步的参考 KL 缩放系数（放手进化自主择阵）")
    parser.add_argument("--snapshot-interval", type=int, default=0, help="每隔多少轮保存一份历史里程碑快照 upd_XXXX.pt（0=关闭）")
    parser.add_argument("--snapshot-full-state", action="store_true", help="让 upd_XXXX.pt 也附带完整续训状态（含 SIL 缓存与采样环境，默认仅 latest.pt 保存以节省磁盘）")
    parser.add_argument("--smoke", action="store_true", help="快速冒烟测试模式（几秒跑完验证全流程）")
    args = parser.parse_args()
    if torch is None:
        raise RuntimeError("当前 Python 环境未安装 PyTorch，无法运行 train.py 训练，请在已安装 torch 的环境中执行。")

    resume_state = None
    if args.resume:
        # 在构造模型和采样器前还原训练配置，命令行仍可指定设备、目录和目标轮数等。
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_state = ckpt.pop("training_state", None)
        if resume_state is not None:
            if resume_state.get("version") != 1:
                raise ValueError("不支持的断点版本")
            parser.set_defaults(**resume_state["args"])
            args = parser.parse_args()

    if args.v8_recipe:
        args.enable_v8_obs = True
        args.enable_tile_placement = True
        args.round_gae = True
        args.hl_gauss_value = True
        args.no_value_clip = True
        args.use_aux_heads = True
        args.phase_balance = True
        args.smooth_boss_reward = True
        args.boss_curriculum = True
        args.amp_bf16 = True
        if args.crn_group_size is None:
            args.crn_group_size = 4
        if args.sil_buffer_size is None:
            args.sil_buffer_size = 128
    if args.no_boss_curriculum:
        args.boss_curriculum = False
    if args.enable_v8_obs:
        args.enable_tile_placement = True
    if args.crn_group_size is None:
        args.crn_group_size = 1
    if args.sil_buffer_size is None:
        args.sil_buffer_size = 0

    if not 0 <= args.seed < 2**64:
        parser.error("--seed 必须为无符号 64 位整数")
    if args.eval_interval <= 0 or args.eval_episodes <= 0:
        parser.error("--eval-interval 和 --eval-episodes 必须为正数")
    if args.r14_primary_clear and args.greedy_stack_mode:
        parser.error("--r14-primary-clear 与 --greedy-stack-mode 不兼容")
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    round_gamma = float(args.gamma_round) if args.round_gae else None
    focus_faction = normalize_faction_name(args.focus_faction)
    exclude_factions = tuple(x for x in (normalize_faction_name(s) for s in _parse_csv_tuple(args.exclude_factions)) if x)
    allowed_strategies = _parse_csv_tuple(args.allowed_strategies)
    force_strategy = str(args.force_strategy).strip() or None
    force_strategy_prob = (
        max(0.0, min(1.0, float(args.force_strategy_prob) if float(args.force_strategy_prob) > 0.0 else 1.0))
        if force_strategy
        else 0.0
    )

    if args.smoke:
        if args.bc_episodes > 0:
            args.bc_episodes = min(args.bc_episodes, 20)
            args.bc_epochs = min(args.bc_epochs, 2)
            args.bc_workers = 1
        if args.warm_bc_episodes > 0:
            args.warm_bc_episodes = min(args.warm_bc_episodes, 8)
            args.warm_bc_epochs = min(args.warm_bc_epochs, 1)
            args.warm_bc_workers = 1
        if args.dream_bc_episodes > 0:
            args.dream_bc_episodes = min(args.dream_bc_episodes, 6)
            args.dream_bc_epochs = min(args.dream_bc_epochs, 1)
        if args.vf_warmup_updates > 0:
            args.vf_warmup_updates = min(args.vf_warmup_updates, 1)
        args.ppo_updates = 4
        args.num_envs = 8
        args.env_workers = 1
        args.steps_per_env = 64
        args.minibatch_size = 128
        args.eval_interval = 2
        args.eval_episodes = 12
        args.eval_batch_envs = min(args.eval_batch_envs, 8)
        if args.crn_group_size > 1:
            args.crn_group_size = min(args.crn_group_size, 4)
        if args.exit_placement_interval > 0:
            args.exit_placement_interval = 2
            args.exit_episodes = min(args.exit_episodes, 2)
            args.exit_trials = min(args.exit_trials, 8)

    if resume_state is not None:
        # 更改这些设置会导致观测、环境或已累计的轨迹与接下来的训练不兼容。
        fixed = (
            "num_envs", "env_workers", "crn_group_size", "seed", "focus_faction", "exclude_factions",
            "allowed_strategies", "stage2_focus_weight", "greedy_stack_mode", "enable_tile_placement",
            "enable_v8_obs", "force_strategy", "force_strategy_prob", "upgrade_elite_gate",
            "pure_outcome_reward", "stack_boss_reward", "smooth_boss_reward", "difficulty_mode",
            "negative_hp_penalty", "r14_primary_clear", "sil_buffer_size", "boss_curriculum",
            "round_gae", "gamma_round", "hl_gauss_value", "use_aux_heads",
        )

        def _norm_fixed(key: str, raw: Any) -> Any:
            if key == "focus_faction":
                return normalize_faction_name(raw)
            if key == "exclude_factions":
                return tuple(x for x in (normalize_faction_name(s) for s in _parse_csv_tuple(raw)) if x)
            if key == "allowed_strategies":
                return _parse_csv_tuple(raw)
            return raw

        changed = [k for k in fixed if _norm_fixed(k, getattr(args, k)) != _norm_fixed(k, resume_state["args"][k])]
        if changed:
            parser.error(f"续训配置与断点不匹配 {changed}，如需改变环境请用 --init-from")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    logger = TrainLogger(out_dir / "logs")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_bf16 = bool(args.amp_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(f"🚀 已启用 GPU 加速：{gpu_name} ({gpu_mem:.1f} GB VRAM) | PyTorch {torch.__version__} | BF16={use_bf16}")
    else:
        logger.info(f"💻 当前使用 CPU 训练 | PyTorch {torch.__version__}")

    if args.enable_v8_obs:
        obs_dim = V8_OBS_DIM
        num_actions = V8_NUM_ACTIONS
    elif args.enable_tile_placement:
        obs_dim = V7_OBS_DIM
        num_actions = V7_NUM_ACTIONS
    else:
        obs_dim = OBS_DIM
        num_actions = NUM_ACTIONS

    model = StrongholdActorCritic(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        use_hl_gauss_value=bool(args.hl_gauss_value),
        hl_num_bins=int(args.hl_num_bins),
        use_aux_heads=bool(args.use_aux_heads),
        use_simba_norm=bool(args.use_simba_norm),
    ).to(device)
    arch_tag = (
        "V8 全实体 96-Token Entity Transformer"
        if args.enable_v8_obs
        else ("V7 逐格选位 Entity Transformer" if args.enable_tile_placement else "V6.5 顶配 Entity Transformer")
    )
    logger.info(
        f"🧠 {arch_tag} 初始化完成：OBS_DIM={obs_dim}, NUM_ACTIONS={num_actions}, "
        f"tokens={model.total_tokens}, d_model={args.hidden_dim}, layers={args.num_blocks}, "
        f"HL-Gauss={model.use_hl_gauss_value}({model.hl_num_bins}b), Aux={model.use_aux_heads}, SimBa={model.use_simba_norm}, "
        f"参数量={model.param_count():,} (约 {model.param_count() * 4 / 1024 / 1024:.2f} MB)"
    )

    def _calc_eval_score_from_dict(ev_d: dict[str, Any]) -> float:
        if args.greedy_stack_mode:
            stack_m = float(ev_d.get("avg_focus_layers", 0.0)) if focus_faction else float(ev_d.get("avg_core_layers", 0.0))
            return stack_m * 1.0 + float(ev_d.get("avg_layers", 0.0)) * 0.1
        if args.stack_boss_reward:
            return compute_stack_boss_eval_score(
                ev_d,
                is_generalist=(focus_faction is None),
                stage2_focus_weight=float(args.stage2_focus_weight),
                r14_primary_clear=bool(args.r14_primary_clear),
            )
        if args.pure_outcome_reward:
            return float(ev_d.get("clear_rate", 0.0)) * 100.0 + float(ev_d.get("avg_reward", 0.0)) * 0.5
        if focus_faction is None and args.stage2_focus_weight > 0.0:
            return compute_generalist_eval_score(ev_d, args.stage2_focus_weight)
        return (
            float(ev_d.get("clear_rate", 0.0)) * 100.0
            + float(ev_d.get("avg_reward", 0.0)) * 0.5
            + float(ev_d.get("focus_stage2_rate", 0.0)) * 25.0 * args.stage2_focus_weight
        )

    def _calc_eval_score(ev_s: EvalStats) -> float:
        return _calc_eval_score_from_dict(asdict(ev_s))

    def _build_ckpt_meta(
        stage: str,
        eval_stats: EvalStats,
        *,
        update: int | None = None,
        env_steps: int | None = None,
    ) -> dict[str, Any]:
        meta_d: dict[str, Any] = {
            "stage": stage,
            "enable_tile_placement": args.enable_tile_placement,
            "enable_v8_obs": args.enable_v8_obs,
            "use_hl_gauss_value": bool(model.use_hl_gauss_value),
            "hl_num_bins": int(model.hl_num_bins),
            "use_aux_heads": bool(model.use_aux_heads),
            "use_simba_norm": bool(model.use_simba_norm),
            "seed": args.seed,
            "gamma_round": float(args.gamma_round),
            "lam_round": float(args.lam_round),
            "round_gae": bool(args.round_gae),
            "phase_balance": bool(args.phase_balance),
            "crn_group_size": int(args.crn_group_size),
            "boss_curriculum": bool(args.boss_curriculum),
            "smooth_boss_reward": bool(args.smooth_boss_reward),
            "difficulty_mode": str(args.difficulty_mode),
            "negative_hp_penalty": bool(args.negative_hp_penalty),
            "r14_primary_clear": bool(args.r14_primary_clear),
            "sil_buffer_size": int(args.sil_buffer_size),
            "upgrade_elite_gate": args.upgrade_elite_gate,
            "vf_warmup_updates": args.vf_warmup_updates,
            "pure_outcome_reward": args.pure_outcome_reward,
            "greedy_stack_mode": args.greedy_stack_mode,
            "stack_boss_reward": args.stack_boss_reward,
            "stage2_focus_weight": args.stage2_focus_weight,
            "focus_faction": focus_faction,
            "exclude_factions": list(exclude_factions),
            "allowed_strategies": list(allowed_strategies),
            "force_strategy": force_strategy,
            "force_strategy_prob": force_strategy_prob,
            "eval": asdict(eval_stats),
        }
        if update is not None:
            meta_d["update"] = update
        if env_steps is not None:
            meta_d["env_steps"] = env_steps
        return meta_d

    def _format_ecology_line(ev_s: EvalStats) -> str:
        c3_top = sorted([(k, v) for k, v in ev_s.core_3c_rates.items() if v > 0.0], key=lambda x: x[1], reverse=True)
        c6_top = sorted([(k, v) for k, v in ev_s.core_6c_rates.items() if v > 0.0], key=lambda x: x[1], reverse=True)
        active_6c = sum(1 for v in ev_s.core_6c_rates.values() if float(v) >= 0.03)
        c3_s = " ".join(f"{k}:{100*v:.0f}%" for k, v in c3_top[:5]) or "无"
        c6_s = " ".join(f"{k}:{100*v:.0f}%" for k, v in c6_top[:6]) or "无"
        st_s = " ".join(f"{k}:{v}" for k, v in list(ev_s.top_strategies.items())[:3]) or "无"
        return (
            f"   🌱 [自悟生态] 纯6核={100*ev_s.pure_6core_rate:.1f}% (活跃阵营={active_6c}) | 双3核={100*ev_s.dual_3core_rate:.1f}% | 混搭={100*ev_s.flex_mix_rate:.1f}% | "
            f"重装踩封锁={100*ev_s.defender_sealed_rate:.1f}% | 远程上高台={100*ev_s.ranged_high_rate:.1f}% | "
            f"3核Top=[{c3_s}] | 6核Top=[{c6_s}] | 策略Top=[{st_s}]"
        )

    logger.info(
        f"🎯 训练配置：架构={'V8全实体(2119)' if args.enable_v8_obs else ('V7逐格选位(1227)' if args.enable_tile_placement else 'V6.5阵型(879)')} | "
        f"专精阵营={focus_faction or '全阵营通才'}（锁定不被Ban） | "
        f"强制Ban={list(exclude_factions) or '无'} | 锁定策略池={list(allowed_strategies) or '全15策略'} | "
        f"特化混采={f'{force_strategy}@{force_strategy_prob:.2f}' if force_strategy else '无'} | "
        f"6核权重={args.stage2_focus_weight:.2f} | 难度={args.difficulty_mode} | 叠层Boss={args.stack_boss_reward} | 负血续罚={args.negative_hp_penalty} | R14主通关={args.r14_primary_clear} | 平滑Boss奖={args.smooth_boss_reward} | "
        f"RoundGAE={args.round_gae} | HL-Gauss={args.hl_gauss_value} | PhaseBal={args.phase_balance} | "
        f"CRN={args.crn_group_size} | BossCurr={args.boss_curriculum}({args.boss_scale_start:.2f}) | "
        f"SIL={args.sil_buffer_size} | ExIt={args.exit_placement_interval} | EvalBatch={args.eval_batch_envs}"
    )

    def _sb_tag(ev_s: EvalStats) -> str:
        if not args.stack_boss_reward:
            return ""
        if args.r14_primary_clear:
            return (
                f" | R14全过={100 * ev_s.r14_clear_rate:.1f}% R15隐秘={100 * ev_s.r15_clear_rate:.1f}%"
                f" | 均虚血={ev_s.avg_virtual_hp:+.1f} | R14削={100 * ev_s.r14_boss_dmg_ratio:.1f}% R15削={100 * ev_s.r15_boss_dmg_ratio:.1f}%"
                f" | 漏={ev_s.avg_leaks:.1f}(原死={100 * ev_s.would_die_rate:.0f}%)"
                f" | 伊桑={ev_s.avg_ethan_flips:.2f}(中{ev_s.avg_ethan_focus_hits:.2f})"
            )
        return (
            f" | R14过={100 * ev_s.r14_clear_rate:.1f}% R15削血={100 * ev_s.r15_boss_dmg_ratio:.1f}%"
            f" | 漏={ev_s.avg_leaks:.1f}(原死={100 * ev_s.would_die_rate:.0f}%)"
            f" | 伊桑={ev_s.avg_ethan_flips:.2f}(中{ev_s.avg_ethan_focus_hits:.2f})"
        )

    teacher_stats = evaluate_teacher(
        data_dir,
        num_episodes=args.eval_episodes,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies,
        stage2_focus_weight=args.stage2_focus_weight,
        greedy_stack_mode=args.greedy_stack_mode,
        enable_tile_placement=args.enable_tile_placement,
        enable_v8_obs=args.enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=args.upgrade_elite_gate,
        pure_outcome_reward=args.pure_outcome_reward,
        stack_boss_reward=args.stack_boss_reward,
        smooth_boss_reward=args.smooth_boss_reward,
        difficulty_mode=args.difficulty_mode,
        negative_hp_penalty=args.negative_hp_penalty,
        r14_primary_clear=args.r14_primary_clear,
    )
    logger.info(
        f"📏 V6.5 规则老师基准线（{teacher_stats.episodes} 局）："
        f"通关率={100 * teacher_stats.clear_rate:.1f}% | 6核率={100 * teacher_stats.focus_stage2_rate:.1f}% | 平均回合={teacher_stats.avg_round:.2f}/{TOTAL_ROUNDS} | "
        f"均本={teacher_stats.avg_level:.2f} | 均血={teacher_stats.avg_hp:.1f} | 均回报={teacher_stats.avg_reward:.2f} | "
        f"均精锐={teacher_stats.avg_elites:.2f} | 均装={teacher_stats.avg_equip_worn:.2f} | 核层={teacher_stats.avg_core_layers:.1f} | 助力={teacher_stats.avg_zhuli_layers:.1f} | "
        f"废金={teacher_stats.avg_gold_wasted:.2f} | 锁免={teacher_stats.avg_frozen_exempt_rounds:.2f}次({teacher_stats.avg_frozen_exempt_gold:.1f}金){_sb_tag(teacher_stats)}"
    )
    if args.pure_outcome_reward or focus_faction is None:
        logger.info(_format_ecology_line(teacher_stats))
    logger.metric({"stage": "teacher_baseline", **asdict(teacher_stats)})

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    start_update = 0
    total_env_steps = 0
    best_score = -1e9
    best_clear_key: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1e9)

    if args.resume:
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state"):
            optimizer.load_state_dict(ckpt["optimizer_state"])
        elif resume_state is not None:
            raise ValueError("续训断点缺少优化器状态")
        else:
            logger.info("警告：此权重没有优化器状态，已创建新优化器。")
        if resume_state is None:
            logger.info("警告：该断点没有完整采样状态，将重新初始化环境、课程、SIL 和随机数。")
        meta = ckpt.get("meta") or {}
        del ckpt
        start_update = int(meta.get("update", 0))
        total_env_steps = int(meta.get("env_steps", 0))
        # 优先继承已有 best.pt 的历史最优分，避免续训覆盖历史最佳模型（与 _calc_eval_score 共享同一计分逻辑）
        existing_best = ckpt_dir / "best.pt"
        if existing_best.is_file():
            try:
                b_ckpt = torch.load(existing_best, map_location="cpu", weights_only=False)
                b_ev = (b_ckpt.get("meta") or {}).get("eval") or {}
                if "clear_rate" in b_ev and "avg_reward" in b_ev:
                    best_score = _calc_eval_score_from_dict(b_ev)
            except Exception as exc:
                logger.info(f"警告：读取历史最优记录失败 {exc}")
        if best_score < -1e8:
            r_ev = meta.get("eval") or {}
            if "clear_rate" in r_ev and "avg_reward" in r_ev:
                best_score = _calc_eval_score_from_dict(r_ev)
        best_clear_pt = ckpt_dir / "best_clear.pt"
        if best_clear_pt.is_file():
            try:
                bc_ckpt = torch.load(best_clear_pt, map_location="cpu", weights_only=False)
                bc_ev = (bc_ckpt.get("meta") or {}).get("eval") or {}
                if "clear_rate" in bc_ev:
                    best_clear_key = _clear_rate_rank_key(bc_ev, r14_primary_clear=bool(args.r14_primary_clear))
            except Exception as exc:
                logger.info(f"警告：读取历史最优记录失败 {exc}")
        if best_clear_key[0] < 0.0:
            r_ev_c = meta.get("eval") or {}
            if "clear_rate" in r_ev_c:
                best_clear_key = _clear_rate_rank_key(r_ev_c, r14_primary_clear=bool(args.r14_primary_clear))
        if resume_state is not None:
            best_score = max(best_score, resume_state["best_score"])
            best_clear_key = max(best_clear_key, resume_state["best_clear_key"])
        logger.info(
            f"♻️ 已载入断点权重：{args.resume} | 接力轮次={start_update}/{args.ppo_updates} | "
            f"累计步数={total_env_steps:,} | 历史最优分={best_score:.2f}"
        )
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        n_copied, n_new = model.load_pretrained_compatible(ckpt["model_state"])
        if n_new > 0:
            logger.info(
                f"🧬 已执行跨版本权重迁移加载（{ckpt.get('obs_dim')}/{ckpt.get('num_actions')} -> {obs_dim}/{num_actions}）："
                f"无损继承 {n_copied} 个主干张量，初始化/扩展 {n_new} 个 V7 棋盘选位张量！"
            )
        # 预热顺序：默认沿用 Dream-BC -> Warm-BC；开启 --warm-bc-first 时先跑 Warm-BC（建立真实商店 6 核分布）再跑轻 KL Dream-BC！
        def _run_init_dream_bc() -> None:
            if args.dream_bc_episodes > 0 and focus_faction:
                run_dream_bc_injection(
                    model=model,
                    device=device,
                    data_dir=data_dir,
                    faction=focus_faction,
                    episodes=args.dream_bc_episodes,
                    epochs=args.dream_bc_epochs,
                    batch_size=args.minibatch_size,
                    lr=args.dream_bc_lr,
                    allowed_strategies=allowed_strategies,
                    logger=logger,
                    exclude_factions=exclude_factions,
                    stage2_focus_weight=args.stage2_focus_weight,
                    upgrade_elite_gate=args.upgrade_elite_gate,
                    pure_outcome_reward=args.pure_outcome_reward,
                    stack_boss_reward=args.stack_boss_reward,
                    smooth_boss_reward=args.smooth_boss_reward,
                    enable_tile_placement=args.enable_tile_placement,
                    enable_v8_obs=args.enable_v8_obs,
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    migrated_tile_head=bool(args.enable_tile_placement and n_new > 0 and (not args.enable_v8_obs)),
                    v6_ref_state=ckpt["model_state"] if (args.enable_tile_placement and n_new > 0 and (not args.enable_v8_obs)) else None,
                    kl_weight=args.dream_bc_kl_weight,
                    round_gamma=round_gamma,
                    difficulty_mode=args.difficulty_mode,
                    negative_hp_penalty=args.negative_hp_penalty,
                    r14_primary_clear=args.r14_primary_clear,
                )

        def _run_init_warm_bc() -> None:
            if args.warm_bc_episodes > 0:
                run_bc_pretraining(
                    model=model,
                    device=device,
                    data_dir=data_dir,
                    bc_episodes=args.warm_bc_episodes,
                    bc_epochs=args.warm_bc_epochs,
                    batch_size=args.minibatch_size,
                    lr=args.warm_bc_lr,
                    workers=args.warm_bc_workers,
                    logger=logger,
                    focus_faction=focus_faction,
                    exclude_factions=exclude_factions,
                    allowed_strategies=allowed_strategies,
                    enable_tile_placement=args.enable_tile_placement,
                    enable_v8_obs=args.enable_v8_obs,
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    stage2_focus_weight=args.stage2_focus_weight,
                    upgrade_elite_gate=args.upgrade_elite_gate,
                    pure_outcome_reward=args.pure_outcome_reward,
                    stack_boss_reward=args.stack_boss_reward,
                    smooth_boss_reward=args.smooth_boss_reward,
                    difficulty_mode=args.difficulty_mode,
                    negative_hp_penalty=args.negative_hp_penalty,
                    round_gamma=round_gamma,
                    r14_primary_clear=args.r14_primary_clear,
                )

        if args.warm_bc_first:
            _run_init_warm_bc()
            _run_init_dream_bc()
        else:
            _run_init_dream_bc()
            _run_init_warm_bc()
        init_eval = evaluate_model(
            model,
            device,
            data_dir,
            num_episodes=args.eval_episodes,
            focus_faction=focus_faction,
            exclude_factions=exclude_factions,
            allowed_strategies=allowed_strategies,
            stage2_focus_weight=args.stage2_focus_weight,
            greedy_stack_mode=args.greedy_stack_mode,
            enable_tile_placement=args.enable_tile_placement,
            enable_v8_obs=args.enable_v8_obs,
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
            smooth_boss_reward=args.smooth_boss_reward,
            difficulty_mode=args.difficulty_mode,
            negative_hp_penalty=args.negative_hp_penalty,
            r14_primary_clear=args.r14_primary_clear,
            eval_batch_envs=args.eval_batch_envs,
            use_bf16=use_bf16,
        )
        logger.info(
            f"🔥 已从已有权重热启动微调：{args.init_from} | 初始基线（{init_eval.episodes} 局）："
            f"通关率={100 * init_eval.clear_rate:.1f}% | 6核率={100 * init_eval.focus_stage2_rate:.1f}% | "
            f"专精层={init_eval.avg_focus_layers:.1f} | 均回={init_eval.avg_round:.2f}/{TOTAL_ROUNDS} | "
            f"均本={init_eval.avg_level:.2f} | 均血={init_eval.avg_hp:.1f} | 均回报={init_eval.avg_reward:.2f} | "
            f"精锐={init_eval.avg_elites:.2f} | 均装={init_eval.avg_equip_worn:.2f} | 远死={init_eval.avg_ranged_deaths:.2f} | "
            f"核层={init_eval.avg_core_layers:.1f} | 助力={init_eval.avg_zhuli_layers:.1f} | "
            f"废金={init_eval.avg_gold_wasted:.2f} | 锁免={init_eval.avg_frozen_exempt_rounds:.2f}次({init_eval.avg_frozen_exempt_gold:.1f}金){_sb_tag(init_eval)}"
        )
        if args.pure_outcome_reward or focus_faction is None:
            logger.info(_format_ecology_line(init_eval))
        logger.metric({"stage": "init_eval", "update": 0, **asdict(init_eval)})
        best_score = _calc_eval_score(init_eval)
        best_clear_key = _clear_rate_rank_key(asdict(init_eval), r14_primary_clear=bool(args.r14_primary_clear))
        init_meta = _build_ckpt_meta("init", init_eval)
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best.pt",
            init_meta,
            ckpt_dir / "best.onnx",
        )
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best_clear.pt",
            init_meta,
            ckpt_dir / "best_clear.onnx",
        )
    else:
        if args.dream_bc_episodes > 0 and focus_faction:
            run_dream_bc_injection(
                model=model,
                device=device,
                data_dir=data_dir,
                faction=focus_faction,
                episodes=args.dream_bc_episodes,
                epochs=args.dream_bc_epochs,
                batch_size=args.minibatch_size,
                lr=args.dream_bc_lr,
                allowed_strategies=allowed_strategies,
                logger=logger,
                exclude_factions=exclude_factions,
                stage2_focus_weight=args.stage2_focus_weight,
                upgrade_elite_gate=args.upgrade_elite_gate,
                pure_outcome_reward=args.pure_outcome_reward,
                stack_boss_reward=args.stack_boss_reward,
                smooth_boss_reward=args.smooth_boss_reward,
                enable_tile_placement=args.enable_tile_placement,
                enable_v8_obs=args.enable_v8_obs,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                kl_weight=0.0,
                round_gamma=round_gamma,
                difficulty_mode=args.difficulty_mode,
                negative_hp_penalty=args.negative_hp_penalty,
                r14_primary_clear=args.r14_primary_clear,
            )
        run_bc_pretraining(
            model=model,
            device=device,
            data_dir=data_dir,
            bc_episodes=args.bc_episodes,
            bc_epochs=args.bc_epochs,
            batch_size=args.minibatch_size,
            lr=6e-4,
            workers=args.bc_workers,
            logger=logger,
            focus_faction=focus_faction,
            exclude_factions=exclude_factions,
            allowed_strategies=allowed_strategies,
            enable_tile_placement=args.enable_tile_placement,
            enable_v8_obs=args.enable_v8_obs,
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            stage2_focus_weight=args.stage2_focus_weight,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
            smooth_boss_reward=args.smooth_boss_reward,
            difficulty_mode=args.difficulty_mode,
            negative_hp_penalty=args.negative_hp_penalty,
            round_gamma=round_gamma,
            r14_primary_clear=args.r14_primary_clear,
        )
        bc_eval = evaluate_model(
            model,
            device,
            data_dir,
            num_episodes=args.eval_episodes,
            focus_faction=focus_faction,
            exclude_factions=exclude_factions,
            allowed_strategies=allowed_strategies,
            stage2_focus_weight=args.stage2_focus_weight,
            greedy_stack_mode=args.greedy_stack_mode,
            enable_tile_placement=args.enable_tile_placement,
            enable_v8_obs=args.enable_v8_obs,
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
            smooth_boss_reward=args.smooth_boss_reward,
            difficulty_mode=args.difficulty_mode,
            negative_hp_penalty=args.negative_hp_penalty,
            r14_primary_clear=args.r14_primary_clear,
            eval_batch_envs=args.eval_batch_envs,
            use_bf16=use_bf16,
        )
        is_zero_scratch = (args.bc_episodes <= 0) and (args.dream_bc_episodes <= 0)
        init_tag = "🌱 白纸随机初始评测（0-BC 零先验）" if is_zero_scratch else "🎯 BC 预训练后评测"
        logger.info(
            f"{init_tag}（{bc_eval.episodes} 局）："
            f"通关率={100 * bc_eval.clear_rate:.1f}% | 平均回合={bc_eval.avg_round:.2f}/{TOTAL_ROUNDS} | "
            f"均本={bc_eval.avg_level:.2f} | 均血={bc_eval.avg_hp:.1f} | 均回报={bc_eval.avg_reward:.2f} | "
            f"精锐={bc_eval.avg_elites:.2f} | 均装={bc_eval.avg_equip_worn:.2f} | 核层={bc_eval.avg_core_layers:.1f} | 助力={bc_eval.avg_zhuli_layers:.1f} | "
            f"废金={bc_eval.avg_gold_wasted:.2f} | 锁免={bc_eval.avg_frozen_exempt_rounds:.2f}次({bc_eval.avg_frozen_exempt_gold:.1f}金)"
        )
        if args.pure_outcome_reward or focus_faction is None:
            logger.info(_format_ecology_line(bc_eval))
        stage_tag = "zero_init" if is_zero_scratch else "bc"
        logger.metric({"stage": f"{stage_tag}_eval", "update": 0, **asdict(bc_eval)})
        best_score = _calc_eval_score(bc_eval)
        best_clear_key = _clear_rate_rank_key(asdict(bc_eval), r14_primary_clear=bool(args.r14_primary_clear))
        bc_meta = _build_ckpt_meta(stage_tag, bc_eval)
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best.pt",
            bc_meta,
            ckpt_dir / "best.onnx",
        )
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best_clear.pt",
            bc_meta,
            ckpt_dir / "best_clear.onnx",
        )

    if args.ppo_updates <= 0:
        logger.info(f"✅ ppo_updates=0 热启动预检与模型导出完成：{ckpt_dir / 'best.pt'}")
        logger.close()
        return 0

    vec_envs: Any = None
    try:
        common_env_kwargs = dict(
            focus_faction=focus_faction,
            exclude_factions=exclude_factions,
            allowed_strategies=allowed_strategies,
            stage2_focus_weight=args.stage2_focus_weight,
            greedy_stack_mode=args.greedy_stack_mode,
            enable_tile_placement=args.enable_tile_placement,
            enable_v8_obs=args.enable_v8_obs,
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
            smooth_boss_reward=args.smooth_boss_reward,
            difficulty_mode=args.difficulty_mode,
            negative_hp_penalty=args.negative_hp_penalty,
            r14_primary_clear=args.r14_primary_clear,
        )
        if args.env_workers > 1 and args.num_envs >= args.env_workers:
            vec_envs = SubprocVecEnv(
                num_envs=args.num_envs,
                num_workers=args.env_workers,
                data_dir=data_dir,
                seed_base=20000 + args.seed * 10000000 + start_update * 100,
                crn_group_size=int(args.crn_group_size),
                **common_env_kwargs,
            )
            logger.info(
                f"⚡ 已启用多核并行采样引擎 SubprocVecEnv：workers={vec_envs.num_workers} | envs={args.num_envs} | "
                f"V7逐格={args.enable_tile_placement} | V8实体={args.enable_v8_obs} | CRN={args.crn_group_size}"
            )
        else:
            vec_envs = VectorizedEnvs(
                num_envs=args.num_envs,
                data_dir=data_dir,
                seed_base=20000 + args.seed * 10000000 + start_update * 100,
                crn_group_size=int(args.crn_group_size),
                **common_env_kwargs,
            )

        curriculum: AdaptiveBossCurriculum | None = None
        if args.boss_curriculum and resume_state is None:
            curriculum = AdaptiveBossCurriculum(current_scale=float(args.boss_scale_start))
            init_scales = curriculum.assign_env_scales(args.num_envs, crn_group_size=int(args.crn_group_size))
            vec_envs.set_boss_hp_scales(init_scales)
            n_anc = sum(1 for sc in init_scales if sc >= 0.999)
            logger.info(
                f"📈 [自适应 Boss 课程] 已启动：初始 scale={curriculum.current_scale:.2f} | "
                f"常驻满血锚定环境={n_anc}/{args.num_envs} | 课程环境={args.num_envs - n_anc}/{args.num_envs}"
            )

        sil_buffer: EliteTrajectorySILBuffer | None = (
            EliteTrajectorySILBuffer(max_episodes=int(args.sil_buffer_size)) if int(args.sil_buffer_size) > 0 else None
        )
        sil_rng = np.random.default_rng(20260412 + args.seed)

        if resume_state is None:
            obs_np, mask_np = vec_envs.reset_all()
        else:
            vec_envs.load_state_dict(resume_state.pop("env"))
            obs_np, mask_np = resume_state.pop("obs_mask")
            curriculum = resume_state.pop("curriculum")
            sil_buffer = resume_state.pop("sil_buffer")

        T = args.steps_per_env
        N = args.num_envs
        batch_total = T * N
        gamma = 0.99
        gae_lambda = 0.95
        clip_coef = 0.20
        vf_coef = 0.50

        buf_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
        buf_mask = np.zeros((T, N, num_actions), dtype=np.bool_)
        buf_act = np.zeros((T, N), dtype=np.int64)
        buf_logp = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.bool_)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_round_end = np.zeros((T, N), dtype=np.bool_)
        buf_wave_leaked = np.zeros((T, N), dtype=np.float32)
        buf_wave_valid = np.zeros((T, N), dtype=np.bool_)

        # 轻量化整局缓存（仅在启用 SIL 时跨 rollout 累计整局轨迹）
        ep_sil_obs: list[list[np.ndarray]] = [[] for _ in range(N)]
        ep_sil_mask: list[list[np.ndarray]] = [[] for _ in range(N)]
        ep_sil_act: list[list[int]] = [[] for _ in range(N)]
        ep_sil_rew: list[list[float]] = [[] for _ in range(N)]
        ep_sil_re: list[list[bool]] = [[] for _ in range(N)]

        recent_clears: list[float] = []
        recent_rounds: list[float] = []
        recent_returns: list[float] = []
        train_start = time.perf_counter()

        logger.info(
            f"🔥 [Stage 2 PPO 强化学习启动] start={start_update + 1}..{args.ppo_updates} | envs={N} (workers={args.env_workers}) | "
            f"steps/env={T} | 每轮样本={batch_total:,} | 目标总步数={args.ppo_updates * batch_total:,}"
        )

        anchor_model: Any = None
        if args.anchor_ckpt and float(args.anchor_kl_coef) > 0.0:
            anc_path = Path(args.anchor_ckpt)
            if not anc_path.is_file():
                raise FileNotFoundError(f"参考锚定权重不存在：{anc_path}")
            anc_ckpt = torch.load(anc_path, map_location=device, weights_only=False)
            anc_obs = int(anc_ckpt.get("obs_dim", obs_dim))
            anc_act = int(anc_ckpt.get("num_actions", num_actions))
            anc_hd = int(anc_ckpt.get("hidden_dim", 384))
            anc_nb = int(anc_ckpt.get("num_blocks", 4))
            if (anc_obs, anc_act, anc_hd, anc_nb) != (obs_dim, num_actions, args.hidden_dim, args.num_blocks):
                raise ValueError(
                    f"anchor_ckpt 架构不匹配：ckpt=({anc_obs},{anc_act},{anc_hd},{anc_nb}) vs "
                    f"student=({obs_dim},{num_actions},{args.hidden_dim},{args.num_blocks})"
                )
            anchor_model = StrongholdActorCritic(
                obs_dim=obs_dim,
                num_actions=num_actions,
                hidden_dim=args.hidden_dim,
                num_blocks=args.num_blocks,
                use_hl_gauss_value=bool(anc_ckpt.get("use_hl_gauss_value", False)),
                hl_num_bins=int(anc_ckpt.get("hl_num_bins", 51)),
                use_aux_heads=bool(anc_ckpt.get("use_aux_heads", False)),
                use_simba_norm=bool(anc_ckpt.get("use_simba_norm", False)),
            ).to(device)
            anchor_model.load_pretrained_compatible(anc_ckpt["model_state"])
            anchor_model.eval()
            for p_anc in anchor_model.parameters():
                p_anc.requires_grad_(False)
            logger.info(
                f"⚓ 已挂载分段参考 KL 防遗忘锚定：{anc_path} | coef={args.anchor_kl_coef:.4f}->{args.anchor_kl_end:.4f} | early_mult={args.anchor_early_mult:.2f}"
            )

        if resume_state is not None:
            ep_sil_obs, ep_sil_mask, ep_sil_act, ep_sil_rew, ep_sil_re = resume_state["partial_sil"]
            recent_clears, recent_rounds, recent_returns = resume_state["recent"]
            _restore_rng_state(resume_state["rng"], device, sil_rng)
            resume_state = None
            logger.info("已恢复采样环境、课程、SIL、未结束对局与随机数。")

        vf_frozen_policy = False
        for update in range(start_update + 1, args.ppo_updates + 1):
            upd_t0 = time.perf_counter()
            in_vf_warmup = args.vf_warmup_updates > 0 and update <= args.vf_warmup_updates
            if in_vf_warmup and not vf_frozen_policy:
                for p_name, p_param in model.named_parameters():
                    p_param.requires_grad_(p_name.startswith("value_head."))
                vf_frozen_policy = True
                logger.info(f"🧊 [VF 价值头预热] PPO 1..{args.vf_warmup_updates} 轮冻结主干与策略头，仅校准 value_head！")
            elif (not in_vf_warmup) and vf_frozen_policy:
                for p_param in model.parameters():
                    p_param.requires_grad_(True)
                vf_frozen_policy = False
                logger.info(f"🔥 [VF 价值头预热完成] 从第 {update} 轮起解冻全参数进入完整 PPO 联合优化！")
            frac = 1.0 - (update - 1) / max(1, args.ppo_updates)
            lr_now = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (1.0 - frac))))
            ent_start = float(args.ent_coef_start) if args.ent_coef_start is not None else (0.015 if args.pure_outcome_reward else 0.009)
            ent_end = float(args.ent_coef_end) if args.ent_coef_end is not None else 0.002
            ent_coef = ent_end + (ent_start - ent_end) * frac
            target_kl = float(args.target_kl) if args.target_kl is not None else (0.025 if args.pure_outcome_reward else 0.018)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            buf_ep_gid = np.full((T, N), -1, dtype=np.int64)
            buf_ep_ret = np.zeros((T, N), dtype=np.float32)
            buf_aux_dmg = np.zeros((T, N), dtype=np.float32)
            buf_aux_layers = np.zeros((T, N), dtype=np.float32)
            buf_aux_ep_valid = np.zeros((T, N), dtype=np.bool_)
            buf_wave_leaked.fill(0.0)
            buf_wave_valid.fill(False)
            rollout_ep_steps: list[list[int]] = [[] for _ in range(N)]
            rollout_round_steps: list[list[int]] = [[] for _ in range(N)]

            model.eval()
            for t in range(T):
                buf_obs[t] = obs_np
                buf_mask[t] = mask_np
                obs_t = torch.from_numpy(obs_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act_t, logp_t, val_t = model.act(obs_t, mask_t, deterministic=False)
                else:
                    act_t, logp_t, val_t = model.act(obs_t, mask_t, deterministic=False)

                act_np = act_t.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp_t.float().cpu().numpy()
                buf_val[t] = val_t.float().cpu().numpy()

                if sil_buffer is not None:
                    for ei in range(N):
                        ep_sil_obs[ei].append(obs_np[ei].copy())
                        ep_sil_mask[ei].append(mask_np[ei].copy())
                        ep_sil_act[ei].append(int(act_np[ei]))

                obs_np, mask_np, rews, dones, finished = vec_envs.step_all(act_np)
                re_step = vec_envs.last_round_ends
                lk_step = vec_envs.last_wave_leaked
                buf_rew[t] = rews
                buf_done[t] = dones
                buf_round_end[t] = re_step
                total_env_steps += N

                for ei in range(N):
                    rollout_ep_steps[ei].append(t)
                    rollout_round_steps[ei].append(t)
                    if sil_buffer is not None:
                        ep_sil_rew[ei].append(float(rews[ei]))
                        ep_sil_re[ei].append(bool(re_step[ei]))
                    if bool(re_step[ei]):
                        lk_val = 1.0 if bool(lk_step[ei]) else 0.0
                        for rt in rollout_round_steps[ei]:
                            buf_wave_leaked[rt, ei] = lk_val
                            buf_wave_valid[rt, ei] = True
                        rollout_round_steps[ei].clear()

                for fin in finished:
                    ei = int(fin.get("env_idx", -1))
                    ep_ret = float(fin["episode_return"])
                    recent_clears.append(1.0 if fin["cleared"] else 0.0)
                    recent_rounds.append(float(fin["round"]))
                    recent_returns.append(ep_ret)
                    if len(recent_clears) > 200:
                        recent_clears.pop(0)
                        recent_rounds.pop(0)
                        recent_returns.pop(0)

                    if 0 <= ei < N:
                        gid = int(fin.get("seed_group_id", -1))
                        r14_dmg = float(fin.get("r14_boss_dmg_ratio", 0.0))
                        r15_dmg = float(fin.get("r15_boss_dmg_ratio", 0.0))
                        aux_boss_dmg = (0.7 * r14_dmg + 0.3 * r15_dmg) if args.r14_primary_clear else r15_dmg
                        sil_boss_dmg = r14_dmg if args.r14_primary_clear else r15_dmg
                        core_lay_norm = min(1.0, float(fin.get("core_layers", 0)) / 600.0)
                        for st_t in rollout_ep_steps[ei]:
                            buf_ep_gid[st_t, ei] = gid
                            buf_ep_ret[st_t, ei] = ep_ret
                            buf_aux_dmg[st_t, ei] = aux_boss_dmg
                            buf_aux_layers[st_t, ei] = core_lay_norm
                            buf_aux_ep_valid[st_t, ei] = True
                        rollout_ep_steps[ei].clear()
                        rollout_round_steps[ei].clear()

                        if sil_buffer is not None and ep_sil_act[ei]:
                            mc_r = compute_training_returns(ep_sil_rew[ei], ep_sil_re[ei], round_gamma)
                            fac_key = focus_faction or str(fin.get("strategy") or "general")
                            sil_buffer.add_episode(
                                obs=np.asarray(ep_sil_obs[ei], dtype=np.float32),
                                mask=np.asarray(ep_sil_mask[ei], dtype=np.bool_),
                                actions=np.asarray(ep_sil_act[ei], dtype=np.int64),
                                mc_returns=mc_r,
                                cleared=bool(fin["cleared"]),
                                r15_boss_dmg_ratio=sil_boss_dmg,
                                episode_return=ep_ret,
                                faction=fac_key,
                            )
                            ep_sil_obs[ei].clear()
                            ep_sil_mask[ei].clear()
                            ep_sil_act[ei].clear()
                            ep_sil_rew[ei].clear()
                            ep_sil_re[ei].clear()

                    if curriculum is not None:
                        changed, new_sc = curriculum.record_episode(
                            cleared=bool(fin["cleared"]),
                            env_scale=float(fin.get("boss_hp_scale", 1.0)),
                        )
                        if changed:
                            new_scales = curriculum.assign_env_scales(N, crn_group_size=int(args.crn_group_size))
                            vec_envs.set_boss_hp_scales(new_scales)
                            logger.info(
                                f"📈 [自适应 Boss 课程调整 @{update:04d}] boss_hp_scale -> {new_sc:.2f}"
                            )

            with torch.no_grad():
                obs_n_t = torch.from_numpy(obs_np).to(device)
                mask_n_t = torch.from_numpy(mask_np).to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, next_val_t = model(obs_n_t, mask_n_t)
                else:
                    _, next_val_t = model(obs_n_t, mask_n_t)
                next_val = next_val_t.float().cpu().numpy()

            if args.round_gae:
                adv, returns = compute_round_level_gae(
                    buf_rew,
                    buf_val,
                    buf_done,
                    buf_round_end,
                    next_val,
                    gamma_round=float(args.gamma_round),
                    lam_round=float(args.lam_round),
                )
            else:
                adv = np.zeros((T, N), dtype=np.float32)
                last_gae = np.zeros(N, dtype=np.float32)
                for t in reversed(range(T)):
                    non_terminal = 1.0 - buf_done[t].astype(np.float32)
                    next_v = next_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + gamma * next_v * non_terminal - buf_val[t]
                    last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
                    adv[t] = last_gae
                returns = adv + buf_val

            adv_flat = adv.reshape(batch_total)
            if int(args.crn_group_size) > 1:
                adv_flat = blend_crn_group_advantages(
                    adv_flat,
                    buf_ep_gid.reshape(batch_total),
                    buf_ep_ret.reshape(batch_total),
                    # 同一 gid 内，每个环境槽位只对应一局。
                    episode_ids=np.tile(np.arange(N), T),
                    crn_alpha=float(args.crn_alpha),
                )
            else:
                adv_flat = (adv_flat - float(adv_flat.mean())) / (float(adv_flat.std()) + 1e-8)

            if args.phase_balance:
                phase_w_np = compute_phase_loss_weights(
                    buf_mask.reshape(batch_total, num_actions),
                    strat_weight=float(args.strat_loss_weight),
                    place_weight=float(args.place_loss_weight),
                )
            else:
                phase_w_np = np.ones(batch_total, dtype=np.float32)

            b_obs = torch.from_numpy(buf_obs.reshape(batch_total, obs_dim)).to(device)
            b_mask = torch.from_numpy(buf_mask.reshape(batch_total, num_actions)).to(device)
            b_act = torch.from_numpy(buf_act.reshape(batch_total)).to(device)
            b_logp = torch.from_numpy(buf_logp.reshape(batch_total)).to(device)
            b_adv = torch.from_numpy(adv_flat.astype(np.float32)).to(device)
            b_ret = torch.from_numpy(returns.reshape(batch_total)).to(device)
            b_val_old = torch.from_numpy(buf_val.reshape(batch_total)).to(device)
            b_phase_w = torch.from_numpy(phase_w_np).to(device)
            b_aux_dmg = torch.from_numpy(buf_aux_dmg.reshape(batch_total)).to(device) if model.use_aux_heads else None
            b_aux_lay = torch.from_numpy(buf_aux_layers.reshape(batch_total)).to(device) if model.use_aux_heads else None
            b_aux_ep_v = torch.from_numpy(buf_aux_ep_valid.reshape(batch_total)).to(device) if model.use_aux_heads else None
            b_aux_lk = torch.from_numpy(buf_wave_leaked.reshape(batch_total)).to(device) if model.use_aux_heads else None
            b_aux_lk_v = torch.from_numpy(buf_wave_valid.reshape(batch_total)).to(device) if model.use_aux_heads else None

            model.train()
            anchor_kl_now = (
                float(args.anchor_kl_end) + (float(args.anchor_kl_coef) - float(args.anchor_kl_end)) * frac
                if (anchor_model is not None and float(args.anchor_kl_coef) > 0.0)
                else 0.0
            )
            pi_losses, v_losses, entropies, approx_kls, aux_losses = [], [], [], [], []
            for _ in range(args.ppo_epochs):
                epoch_kls: list[float] = []
                perm = torch.randperm(batch_total, device=device)
                for start in range(0, batch_total, args.minibatch_size):
                    mb = perm[start : start + args.minibatch_size]
                    mb_obs = b_obs[mb]
                    mb_mask = b_mask[mb]
                    mb_act = b_act[mb]
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            new_logp, entropy, new_val, v_logits, aux_out, s_logits = model.evaluate_actions_full(mb_obs, mb_mask, mb_act)
                    else:
                        new_logp, entropy, new_val, v_logits, aux_out, s_logits = model.evaluate_actions_full(mb_obs, mb_mask, mb_act)

                    if anchor_model is not None and (not in_vf_warmup) and anchor_kl_now > 0.0:
                        with torch.no_grad():
                            a_logits, _ = anchor_model(mb_obs, mb_mask)
                        anc_kl_term = compute_segmented_anchor_kl(
                            s_logits,
                            a_logits,
                            mb_mask,
                            mb_obs,
                            base_coef=anchor_kl_now,
                            early_mult=float(args.anchor_early_mult),
                        )
                    else:
                        anc_kl_term = 0.0

                    log_ratio = new_logp.float() - b_logp[mb]
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        approx_kls.append(approx_kl)
                        epoch_kls.append(approx_kl)

                    mb_adv = b_adv[mb]
                    mb_w = b_phase_w[mb]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_per = torch.max(pg1, pg2)
                    pg_loss = (pg_per * mb_w).sum() / torch.clamp(mb_w.sum(), min=1e-6)

                    if model.use_hl_gauss_value and v_logits is not None:
                        v_loss = model.hl_gauss_value_loss(v_logits, b_ret[mb])
                    elif in_vf_warmup or args.no_value_clip:
                        v_loss = 0.5 * ((new_val.float() - b_ret[mb]) ** 2).mean()
                    else:
                        v_clipped = b_val_old[mb] + torch.clamp(new_val.float() - b_val_old[mb], -clip_coef, clip_coef)
                        v_loss = 0.5 * torch.max((new_val.float() - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()

                    if args.phase_balance:
                        norm_ent = _torch_normalized_entropy(s_logits, mb_mask)
                        ent_loss = (norm_ent * mb_w).sum() / torch.clamp(mb_w.sum(), min=1e-6)
                    else:
                        ent_loss = entropy.float().mean()

                    aux_loss_t = torch.tensor(0.0, device=device)
                    if model.use_aux_heads and aux_out is not None and (not in_vf_warmup):
                        aux_f = aux_out.float()
                        ep_v_mb = b_aux_ep_v[mb]
                        if bool(ep_v_mb.any()):
                            aux_loss_t = aux_loss_t + F.binary_cross_entropy_with_logits(aux_f[ep_v_mb, 0], b_aux_dmg[mb][ep_v_mb])
                            aux_loss_t = aux_loss_t + F.mse_loss(torch.sigmoid(aux_f[ep_v_mb, 1]), b_aux_lay[mb][ep_v_mb])
                        lk_v_mb = b_aux_lk_v[mb]
                        if bool(lk_v_mb.any()):
                            aux_loss_t = aux_loss_t + 0.5 * F.binary_cross_entropy_with_logits(aux_f[lk_v_mb, 2], b_aux_lk[mb][lk_v_mb])

                    loss = (
                        (vf_coef * v_loss)
                        if in_vf_warmup
                        else (pg_loss + vf_coef * v_loss - ent_coef * ent_loss + float(args.aux_coef) * aux_loss_t + anc_kl_term)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    pi_losses.append(0.0 if in_vf_warmup else float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_loss.item()))
                    if model.use_aux_heads:
                        aux_losses.append(float(aux_loss_t.item()))
                if (not in_vf_warmup) and epoch_kls and float(np.mean(epoch_kls)) > target_kl:
                    break

            # SIL 稀缺胜局/高削血轨迹自我模仿回放更新（仅正优势裁剪样本产生梯度）
            if sil_buffer is not None and (not in_vf_warmup) and len(sil_buffer) >= 4 and int(args.sil_batches) > 0:
                sil_bs = min(args.minibatch_size, 512)
                for _ in range(int(args.sil_batches)):
                    sb = sil_buffer.sample_batch(sil_bs, rng=sil_rng)
                    if sb is None:
                        break
                    s_obs_t = torch.from_numpy(sb["obs"]).to(device)
                    s_mask_t = torch.from_numpy(sb["mask"]).to(device)
                    s_act_t = torch.from_numpy(sb["actions"]).to(device)
                    s_ret_t = torch.from_numpy(sb["mc_returns"]).to(device)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            s_logp, _s_ent, s_val, s_v_logits, _, _ = model.evaluate_actions_full(s_obs_t, s_mask_t, s_act_t)
                    else:
                        s_logp, _s_ent, s_val, s_v_logits, _, _ = model.evaluate_actions_full(s_obs_t, s_mask_t, s_act_t)
                    sil_adv = torch.clamp(s_ret_t - s_val.float().detach(), min=0.0, max=25.0)
                    if float(sil_adv.max().item()) <= 1e-5:
                        continue
                    sil_pi = -(s_logp.float() * sil_adv).mean()
                    if model.use_hl_gauss_value and s_v_logits is not None:
                        sil_v = model.hl_gauss_value_loss(s_v_logits, s_ret_t, weights=(sil_adv > 0.0).float())
                    else:
                        sil_v = 0.5 * (sil_adv * (s_val.float() - s_ret_t) ** 2).mean() / torch.clamp(sil_adv.mean(), min=1.0)
                    sil_loss = float(args.sil_coef) * (sil_pi + 0.25 * sil_v)
                    optimizer.zero_grad(set_to_none=True)
                    sil_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            # ExIt 前瞻摆位搜索周期蒸馏（将 Combat-Sim 前瞻优势沉淀进 V7/V8 棋盘头）
            if (
                int(args.exit_placement_interval) > 0
                and (not in_vf_warmup)
                and model.has_tile_head
                and (update % int(args.exit_placement_interval) == 0)
            ):
                _run_exit_placement_distill(
                    model,
                    device,
                    data_dir,
                    seed_base=500000 + update * 100,
                    episodes=int(args.exit_episodes),
                    n_trials=int(args.exit_trials),
                    lr=lr_now,
                    batch_size=args.minibatch_size,
                    logger=logger,
                    env_kwargs=common_env_kwargs,
                )

            sps = batch_total / max(1e-6, time.perf_counter() - upd_t0)
            if update == 1 or update % 5 == 0 or update == args.ppo_updates:
                tr_clr = 100.0 * float(np.mean(recent_clears)) if recent_clears else 0.0
                tr_rnd = float(np.mean(recent_rounds)) if recent_rounds else 0.0
                tr_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                extra_tags = ""
                if aux_losses:
                    extra_tags += f" aux={np.mean(aux_losses):.3f}"
                if curriculum is not None:
                    extra_tags += f" bsc={curriculum.current_scale:.2f}"
                if sil_buffer is not None:
                    extra_tags += f" sil={len(sil_buffer)}"
                logger.info(
                    f"[PPO {update:04d}/{args.ppo_updates:04d}] 步数={total_env_steps:,} ({sps:.0f} sps) | "
                    f"训练近200局 通关={tr_clr:5.1f}% 均回={tr_rnd:5.2f} 均回报={tr_ret:6.2f} | "
                    f"pi={np.mean(pi_losses):.4f} vf={np.mean(v_losses):.3f} ent={np.mean(entropies):.3f} kl={np.mean(approx_kls):.4f}{extra_tags}"
                )
                logger.metric(
                    {
                        "stage": "ppo_train",
                        "update": update,
                        "env_steps": total_env_steps,
                        "sps": round(sps, 1),
                        "train_clear_rate": round(tr_clr / 100.0, 4),
                        "train_avg_round": round(tr_rnd, 3),
                        "train_avg_return": round(tr_ret, 3),
                        "pi_loss": round(float(np.mean(pi_losses)), 5),
                        "vf_loss": round(float(np.mean(v_losses)), 5),
                        "entropy": round(float(np.mean(entropies)), 5),
                        "approx_kl": round(float(np.mean(approx_kls)), 5),
                        "aux_loss": round(float(np.mean(aux_losses)), 5) if aux_losses else 0.0,
                        "boss_hp_scale": round(curriculum.current_scale, 4) if curriculum is not None else 1.0,
                        "sil_episodes": len(sil_buffer) if sil_buffer is not None else 0,
                        "lr": lr_now,
                    }
                )

            snapshot_due = args.snapshot_interval > 0 and update % args.snapshot_interval == 0
            if snapshot_due or update % args.eval_interval == 0 or update == args.ppo_updates:
                ev = evaluate_model(
                    model,
                    device,
                    data_dir,
                    num_episodes=args.eval_episodes,
                    focus_faction=focus_faction,
                    exclude_factions=exclude_factions,
                    allowed_strategies=allowed_strategies,
                    stage2_focus_weight=args.stage2_focus_weight,
                    greedy_stack_mode=args.greedy_stack_mode,
                    enable_tile_placement=args.enable_tile_placement,
                    enable_v8_obs=args.enable_v8_obs,
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    upgrade_elite_gate=args.upgrade_elite_gate,
                    pure_outcome_reward=args.pure_outcome_reward,
                    stack_boss_reward=args.stack_boss_reward,
                    smooth_boss_reward=args.smooth_boss_reward,
                    difficulty_mode=args.difficulty_mode,
                    negative_hp_penalty=args.negative_hp_penalty,
                    r14_primary_clear=args.r14_primary_clear,
                    eval_batch_envs=args.eval_batch_envs,
                    use_bf16=use_bf16,
                )
                score = _calc_eval_score(ev)
                is_best = score > best_score
                clear_key = _clear_rate_rank_key(asdict(ev), r14_primary_clear=bool(args.r14_primary_clear))
                is_best_clear = clear_key > best_clear_key
                ckpt_meta = _build_ckpt_meta("ppo", ev, update=update, env_steps=total_env_steps)
                best_score = max(best_score, score)
                best_clear_key = max(best_clear_key, clear_key)
                # 先写完整断点。即使随后 ONNX 导出失败，最新一轮也能继续训练。
                state = {
                    "version": 1,
                    "args": {k: v for k, v in vars(args).items() if k not in
                             ("resume", "init_from", "device", "smoke")},
                    "env": vec_envs.state_dict(),
                    "obs_mask": (obs_np, mask_np),
                    "curriculum": curriculum,
                    "sil_buffer": sil_buffer,
                    "partial_sil": (ep_sil_obs, ep_sil_mask, ep_sil_act, ep_sil_rew, ep_sil_re),
                    "recent": (recent_clears, recent_rounds, recent_returns),
                    "rng": _capture_rng_state(device, sil_rng),
                    "best_score": best_score,
                    "best_clear_key": best_clear_key,
                }
                save_checkpoint(model, optimizer, ckpt_dir / "latest.pt", ckpt_meta, training_state=state)
                if snapshot_due:
                    save_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir / f"upd_{update:04d}.pt",
                        ckpt_meta,
                        training_state=(state if args.snapshot_full_state else None),
                    )
                if is_best:
                    save_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir / "best.pt",
                        ckpt_meta,
                        ckpt_dir / "best.onnx",
                    )
                if is_best_clear:
                    save_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir / "best_clear.pt",
                        ckpt_meta,
                        ckpt_dir / "best_clear.onnx",
                    )
                _restore_rng_state(state["rng"], device, sil_rng)
                del state
                delta_clr = (ev.clear_rate - teacher_stats.clear_rate) * 100.0
                focus_tag = (
                    f" | 专精[{focus_faction}] 6核={100 * ev.focus_stage2_rate:.1f}% 层={ev.avg_focus_layers:.1f}"
                    if focus_faction
                    else ""
                )
                tag_parts: list[str] = []
                if is_best:
                    tag_parts.append("🌟 综合新纪录 best.pt/onnx")
                if is_best_clear:
                    tag_parts.append("🏅 通关率新高 best_clear.pt/onnx")
                tag = " | ".join(tag_parts)
                logger.info(
                    f"📊 [固定集评测 @{update:04d}] 通关率={100 * ev.clear_rate:5.1f}% ({delta_clr:+5.1f}% vs 老师) | "
                    f"均回={ev.avg_round:.2f}/{TOTAL_ROUNDS} | 均本={ev.avg_level:.2f} | 均血={ev.avg_hp:.1f} | "
                    f"均回报={ev.avg_reward:.2f} | 精锐={ev.avg_elites:.2f} | 均装={ev.avg_equip_worn:.2f} | 远死={ev.avg_ranged_deaths:.2f} | "
                    f"核层={ev.avg_core_layers:.1f} | 助力={ev.avg_zhuli_layers:.1f} | "
                    f"废金={ev.avg_gold_wasted:.2f} | 锁免={ev.avg_frozen_exempt_rounds:.2f}次({ev.avg_frozen_exempt_gold:.1f}金){focus_tag}{_sb_tag(ev)} {tag}"
                )
                if args.pure_outcome_reward or focus_faction is None:
                    logger.info(_format_ecology_line(ev))
                logger.metric({"stage": "ppo_eval", "update": update, "env_steps": total_env_steps, "is_best": is_best, **asdict(ev)})

        elapsed = time.perf_counter() - train_start
        logger.info(f"✅ 全部训练完成！总耗时 {elapsed / 60:.1f} 分钟 | 最优模型：{ckpt_dir / 'best.pt'}")
        return 0
    finally:
        if vec_envs is not None:
            vec_envs.close()
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
