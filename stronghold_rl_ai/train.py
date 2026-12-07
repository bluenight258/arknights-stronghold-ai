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

from dream_bc import DREAM_BLUEPRINTS, collect_dream_bc_dataset
from env import (
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    NUM_ACTIONS,
    NUM_STRAT_CANDIDATES,
    OBS_DIM,
    StrongholdRLEnv,
    TOTAL_ROUNDS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    normalize_faction_name,
)
if torch is not None:
    from model import StrongholdActorCritic, predict_single
else:
    StrongholdActorCritic = Any  # type: ignore[misc,assignment]
    predict_single = None  # type: ignore[assignment]
from teacher import TeacherPolicy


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
    r15_boss_dmg_ratio: float = 0.0
    avg_leaks: float = 0.0
    avg_hp_damage: float = 0.0
    would_die_rate: float = 0.0
    avg_ethan_flips: float = 0.0
    avg_ethan_focus_hits: float = 0.0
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
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        enable_tile_placement=enable_tile_placement,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
    )
    teacher = TeacherPolicy()
    gamma = 0.99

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
        done = False
        while not done:
            mask = info["action_mask"]
            act = teacher.select_action(env)
            ep_obs.append(obs)
            ep_masks.append(mask)
            ep_acts.append(act)
            obs, rew, done, _, info = env.step(act)
            ep_rews.append(rew)

        g = 0.0
        ep_rets = [0.0] * len(ep_rews)
        for t in range(len(ep_rews) - 1, -1, -1):
            g = ep_rews[t] + gamma * g
            ep_rets[t] = g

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
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
) -> EvalStats:
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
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
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
) -> EvalStats:
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
    )
    was_training = model.training
    model.eval()
    stats = _evaluate_loop(env, lambda o, m, e: predict_single(model, o, m, device, deterministic=True), num_episodes, seed_base)
    if was_training:
        model.train()
    return stats


def _evaluate_loop(env: StrongholdRLEnv, policy_fn: Any, num_episodes: int, seed_base: int) -> EvalStats:
    clears = 0
    rounds: list[int] = []
    hps: list[int] = []
    rewards: list[float] = []
    elites: list[int] = []
    layers: list[int] = []
    core_layers: list[int] = []
    zhuli_layers: list[int] = []
    focus_stage2 = 0
    focus_layers: list[int] = []
    levels: list[int] = []
    wasted: list[int] = []
    frozen_exempt_gold: list[int] = []
    frozen_exempt_rounds: list[int] = []
    equips: list[int] = []
    ranged_deaths: list[int] = []
    r14_clears = 0
    r15_boss_dmgs: list[float] = []
    leaks_list: list[int] = []
    hp_dmg_list: list[int] = []
    would_dies = 0
    ethan_flips_list: list[int] = []
    ethan_hits_list: list[int] = []
    pure_6c = 0
    dual_3c = 0
    flex_mix = 0
    def_pl_tot = 0
    def_sl_tot = 0
    rng_pl_tot = 0
    rng_hi_tot = 0
    core_3c_cnt: dict[str, int] = {c: 0 for c in env.catalog.core_covenants}
    core_6c_cnt: dict[str, int] = {c: 0 for c in env.catalog.core_covenants}
    strat_cnt: dict[str, int] = {}

    for i in range(num_episodes):
        obs, info = env.reset(seed=seed_base + i)
        ep_rew = 0.0
        done = False
        while not done:
            act = policy_fn(obs, info["action_mask"], env)
            obs, rew, done, _, info = env.step(act)
            ep_rew += rew
        if info["cleared"]:
            clears += 1
        rounds.append(info["round"])
        hps.append(info["hp"])
        rewards.append(ep_rew)
        elites.append(info["elites"])
        layers.append(info["total_layers"])
        core_layers.append(info.get("core_layers", 0))
        zhuli_layers.append(info.get("zhuli_layers", 0))
        if info.get("focus_stage", 0) >= 2:
            focus_stage2 += 1
        focus_layers.append(info.get("focus_layers", 0))
        levels.append(info["level"])
        wasted.append(info["gold_wasted"])
        frozen_exempt_gold.append(int(info.get("frozen_exempt_gold", 0)))
        frozen_exempt_rounds.append(int(info.get("frozen_exempt_rounds", 0)))
        equips.append(info.get("equip_worn", 0))
        ranged_deaths.append(info.get("ranged_deaths", 0))
        if info.get("r14_boss_cleared", False):
            r14_clears += 1
        r15_boss_dmgs.append(float(info.get("r15_boss_dmg_ratio", 0.0)))
        leaks_list.append(int(info.get("leaks", 0)))
        hp_dmg_list.append(int(info.get("hp_damage_taken", 0)))
        if info.get("would_have_died", False):
            would_dies += 1
        ethan_flips_list.append(int(info.get("ethan_flips", 0)))
        ethan_hits_list.append(int(info.get("ethan_focus_hits", 0)))
        c_stages: dict[str, int] = info.get("core_stages") or {}
        n_s2 = sum(1 for st in c_stages.values() if st >= 2)
        n_s1 = sum(1 for st in c_stages.values() if st >= 1)
        if n_s2 >= 1:
            pure_6c += 1
        elif n_s1 >= 2:
            dual_3c += 1
        else:
            flex_mix += 1
        for cname, st in c_stages.items():
            if st >= 1:
                core_3c_cnt[cname] = core_3c_cnt.get(cname, 0) + 1
            if st >= 2:
                core_6c_cnt[cname] = core_6c_cnt.get(cname, 0) + 1
        sid = str(info.get("strategy") or "")
        if sid:
            strat_cnt[sid] = strat_cnt.get(sid, 0) + 1
        def_pl_tot += int(info.get("defender_placements", 0))
        def_sl_tot += int(info.get("defender_sealed", 0))
        rng_pl_tot += int(info.get("ranged_placements", 0))
        rng_hi_tot += int(info.get("ranged_high", 0))

    denom = max(1, num_episodes)
    top_strats = dict(sorted(strat_cnt.items(), key=lambda kv: kv[1], reverse=True)[:5])
    return EvalStats(
        episodes=num_episodes,
        clear_rate=clears / denom,
        avg_round=float(np.mean(rounds)),
        avg_hp=float(np.mean(hps)),
        avg_reward=float(np.mean(rewards)),
        avg_elites=float(np.mean(elites)),
        avg_layers=float(np.mean(layers)),
        avg_level=float(np.mean(levels)),
        avg_gold_wasted=float(np.mean(wasted)),
        avg_frozen_exempt_gold=float(np.mean(frozen_exempt_gold)),
        avg_frozen_exempt_rounds=float(np.mean(frozen_exempt_rounds)),
        avg_equip_worn=float(np.mean(equips)),
        avg_core_layers=float(np.mean(core_layers)),
        avg_zhuli_layers=float(np.mean(zhuli_layers)),
        focus_stage2_rate=focus_stage2 / denom,
        avg_focus_layers=float(np.mean(focus_layers)),
        avg_ranged_deaths=float(np.mean(ranged_deaths)),
        pure_6core_rate=pure_6c / denom,
        dual_3core_rate=dual_3c / denom,
        flex_mix_rate=flex_mix / denom,
        defender_sealed_rate=def_sl_tot / max(1, def_pl_tot),
        ranged_high_rate=rng_hi_tot / max(1, rng_pl_tot),
        r14_clear_rate=r14_clears / denom,
        r15_boss_dmg_ratio=float(np.mean(r15_boss_dmgs)),
        avg_leaks=float(np.mean(leaks_list)),
        avg_hp_damage=float(np.mean(hp_dmg_list)),
        would_die_rate=would_dies / denom,
        avg_ethan_flips=float(np.mean(ethan_flips_list)),
        avg_ethan_focus_hits=float(np.mean(ethan_hits_list)),
        core_3c_rates={k: round(v / denom, 4) for k, v in core_3c_cnt.items()},
        core_6c_rates={k: round(v / denom, 4) for k, v in core_6c_cnt.items()},
        top_strategies=top_strats,
    )


class VectorizedEnvs:
    """单进程向量环境（--env-workers 1 或冒烟模式使用）。"""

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
        force_strategy: str | None = None,
        force_strategy_prob: float = 0.0,
        upgrade_elite_gate: bool = False,
        pure_outcome_reward: bool = False,
        stack_boss_reward: bool = False,
    ):
        self.envs = [
            StrongholdRLEnv(
                data_dir=data_dir,
                seed=seed_base + i,
                focus_faction=focus_faction,
                exclude_factions=exclude_factions,
                allowed_strategies=allowed_strategies or None,
                stage2_focus_weight=stage2_focus_weight,
                greedy_stack_mode=greedy_stack_mode,
                enable_tile_placement=enable_tile_placement,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                upgrade_elite_gate=upgrade_elite_gate,
                pure_outcome_reward=pure_outcome_reward,
                stack_boss_reward=stack_boss_reward,
            )
            for i in range(num_envs)
        ]
        self.num_envs = num_envs
        self.obs_dim = self.envs[0].obs_dim if self.envs else (V7_OBS_DIM if enable_tile_placement else OBS_DIM)
        self.num_actions = self.envs[0].num_actions if self.envs else (V7_NUM_ACTIONS if enable_tile_placement else NUM_ACTIONS)
        self._next_seed = seed_base + num_envs
        self.ep_returns = np.zeros(num_envs, dtype=np.float32)

    def reset_all(self) -> tuple[np.ndarray, np.ndarray]:
        obs_arr = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        mask_arr = np.zeros((self.num_envs, self.num_actions), dtype=np.bool_)
        for i, env in enumerate(self.envs):
            o, info = env.reset(seed=self._next_seed)
            self._next_seed += 1
            obs_arr[i] = o
            mask_arr[i] = info["action_mask"]
        self.ep_returns.fill(0.0)
        return obs_arr, mask_arr

    def step_all(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_arr = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        mask_arr = np.zeros((self.num_envs, self.num_actions), dtype=np.bool_)
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        finished: list[dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            o, r, done, _, info = env.step(int(actions[i]))
            rews[i] = r
            dones[i] = done
            self.ep_returns[i] += r
            if done:
                info["episode_return"] = float(self.ep_returns[i])
                finished.append(info)
                self.ep_returns[i] = 0.0
                o, info_new = env.reset(seed=self._next_seed)
                self._next_seed += 1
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
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(vec.reset_all())
            elif cmd == "step":
                conn.send(vec.step_all(payload))
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocVecEnv:
    """多进程并行仿真器（Windows spawn 安全），将 CPU 物理仿真吞吐提升 5~8 倍！"""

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
        force_strategy: str | None = None,
        force_strategy_prob: float = 0.0,
        upgrade_elite_gate: bool = False,
        pure_outcome_reward: bool = False,
        stack_boss_reward: bool = False,
    ):
        self.num_envs = num_envs
        self.num_workers = max(1, min(num_workers, num_envs))
        ctx = mp.get_context("spawn")
        self.conns: list[Any] = []
        self.procs: list[Any] = []
        self.slices: list[tuple[int, int]] = []

        base = num_envs // self.num_workers
        rem = num_envs % self.num_workers
        cursor = 0
        try:
            for wi in range(self.num_workers):
                cnt = base + (1 if wi < rem else 0)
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

    def reset_all(self) -> tuple[np.ndarray, np.ndarray]:
        for c in self.conns:
            c.send(("reset", None))
        obs_list, mask_list = [], []
        for c in self.conns:
            o, m = c.recv()
            obs_list.append(o)
            mask_list.append(m)
        return np.concatenate(obs_list, axis=0), np.concatenate(mask_list, axis=0)

    def step_all(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for c, (s0, s1) in zip(self.conns, self.slices):
            c.send(("step", actions[s0:s1]))
        obs_list, mask_list, rew_list, done_list = [], [], [], []
        finished: list[dict[str, Any]] = []
        for c in self.conns:
            o, m, r, d, fin = c.recv()
            obs_list.append(o)
            mask_list.append(m)
            rew_list.append(r)
            done_list.append(d)
            finished.extend(fin)
        return (
            np.concatenate(obs_list, axis=0),
            np.concatenate(mask_list, axis=0),
            np.concatenate(rew_list, axis=0),
            np.concatenate(done_list, axis=0),
            finished,
        )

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


def save_checkpoint(
    model: StrongholdActorCritic,
    optimizer: Any,
    path: Path,
    meta: dict[str, Any],
    export_onnx_path: Path | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "obs_dim": model.obs_dim,
            "num_actions": model.num_actions,
            "hidden_dim": model.hidden_dim,
            "num_blocks": model.num_blocks,
            "meta": meta,
        },
        path,
    )
    if export_onnx_path is not None:
        try:
            model.export_onnx(export_onnx_path)
        except Exception:
            pass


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
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    stage2_focus_weight: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
) -> None:
    if bc_episodes <= 0 or bc_epochs <= 0:
        return
    t0 = time.perf_counter()
    logger.info(
        f"[Stage 1 模仿学习 BC] 正在用规则老师采集 {bc_episodes} 局示范轨迹（workers={workers} | 专精={focus_faction or '通才'} | 6核权重={stage2_focus_weight:.2f} | 升本门控={upgrade_elite_gate} | 纯胜负={pure_outcome_reward} | 叠层Boss={stack_boss_reward} | 混采={force_strategy or '无'}@{force_strategy_prob:.2f} | V7逐格={enable_tile_placement}）..."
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
                    enable_tile_placement,
                    force_strategy,
                    force_strategy_prob,
                    stage2_focus_weight,
                    upgrade_elite_gate,
                    pure_outcome_reward,
                    stack_boss_reward,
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
                enable_tile_placement,
                force_strategy,
                force_strategy_prob,
                stage2_focus_weight,
                upgrade_elite_gate,
                pure_outcome_reward,
                stack_boss_reward,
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
            logits, values = model(obs_t[idx], mask_t[idx])
            if sample_w is not None:
                pi_loss = (F.cross_entropy(logits, act_t[idx], reduction="none") * sample_w[idx]).mean()
            else:
                pi_loss = F.cross_entropy(logits, act_t[idx])
            v_loss = F.smooth_l1_loss(values, ret_t[idx], beta=5.0)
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
    enable_tile_placement: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    migrated_tile_head: bool = False,
    v6_ref_state: dict[str, torch.Tensor] | None = None,
    kl_weight: float = 3.20,
) -> None:
    """用定制理论最胡毕业阵容录像对模型做轻度 BC 注入（支持同维可调 KL 保护与 V6->V7 分阶段 KL：运营步锁真实 V6 KL 保 6 核脑，摆位步 0-KL 全力训新指针头！）。"""
    if episodes <= 0 or epochs <= 0 or faction not in DREAM_BLUEPRINTS:
        return
    t0 = time.perf_counter()
    split_v7_kl = bool(enable_tile_placement and migrated_tile_head)
    kl_w = max(0.0, float(kl_weight))
    logger.info(
        f"[定制胡局 BC 注入] 正在为「{faction}」生成 {episodes} 局理论最胡毕业示范录像"
        f"（混采={force_strategy or '无'}@{force_strategy_prob:.2f} | V7逐格={enable_tile_placement} | V6->V7分段KL={split_v7_kl} | KL权重={kl_w:.2f}）..."
    )
    obs_all, mask_all, act_all, ret_all, dstats = collect_dream_bc_dataset(
        data_dir=data_dir,
        faction=faction,
        episodes=episodes,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies,
        enable_tile_placement=enable_tile_placement,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        stage2_focus_weight=stage2_focus_weight,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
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

    # 冻结注入前底座快照做 KL 锚定正则：若从 V6(879/28) 迁移至 V7(1227/56)，直接构建原版 48-token V6 教师锚定运营分布，零池化偏移继承 70% 胜率运营脑！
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
            logits, values = model(obs_t[idx], mask_t[idx])
            log_probs = F.log_softmax(logits, dim=-1)
            v_loss = F.smooth_l1_loss(values, ret_t[idx], beta=5.0)

            if split_v7_kl:
                # V6(879/28) -> V7(1227/56) 分阶段 KL 锚定：
                #   1) 运营动作 (act < 28)：锚定原版 48-token V6 底座 (0.30*pi + 1.80*kl)，无损对齐 77-token 主干并锁死 70% 胜率运营脑；
                #   2) 逐格摆位 (act >= 28)：全新棋盘指针头 kl_anchor 严格置 0，纯 1.0*pi 全力学会重装站路径/远程上高台！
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
                    # 无前置预训练底座（kl_w == 0）时禁止锚定随机噪声，使用纯 1.0*pi_loss 正常监督学习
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


def main() -> int:
    parser = argparse.ArgumentParser(description="《明日方舟·卫戍协议》V5 顶配 Entity Transformer 强化学习训练程序")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"), help="游戏静态数据目录")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs" / "v5_strategy_attention"), help="模型与日志输出目录")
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
    parser.add_argument("--resume", default=None, help="从已有 checkpoint .pt 无损断点续训（继承轮次与优化器）")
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
    parser.add_argument("--anchor-ckpt", default=None, help="冻结参考权重 .pt 路径（用于阶段2分段 KL 防遗忘锚定，默认关闭）")
    parser.add_argument("--anchor-kl-coef", type=float, default=0.0, help="参考 KL 起始权重（如 0.015；0=关闭）")
    parser.add_argument("--anchor-kl-end", type=float, default=0.002, help="参考 KL 终止权重（随轮次线性衰减）")
    parser.add_argument("--anchor-early-mult", type=float, default=0.15, help="R1–R2 与开局选策步的参考 KL 缩放系数（放手进化自主择阵）")
    parser.add_argument("--snapshot-interval", type=int, default=0, help="每隔多少轮保存一份历史里程碑快照 upd_XXXX.pt（0=关闭）")
    parser.add_argument("--smoke", action="store_true", help="快速冒烟测试模式（几秒跑完验证全流程）")
    args = parser.parse_args()
    if torch is None:
        raise RuntimeError("当前 Python 环境未安装 PyTorch，无法运行 train.py 训练，请在已安装 torch 的环境中执行。")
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

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    logger = TrainLogger(out_dir / "logs")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(f"🚀 已启用 GPU 加速：{gpu_name} ({gpu_mem:.1f} GB VRAM) | PyTorch {torch.__version__}")
    else:
        logger.info(f"💻 当前使用 CPU 训练 | PyTorch {torch.__version__}")

    obs_dim = V7_OBS_DIM if args.enable_tile_placement else OBS_DIM
    num_actions = V7_NUM_ACTIONS if args.enable_tile_placement else NUM_ACTIONS
    model = StrongholdActorCritic(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
    ).to(device)
    arch_tag = "V7 逐格选位 Entity Transformer" if args.enable_tile_placement else "V6.5 顶配 Entity Transformer"
    logger.info(
        f"🧠 {arch_tag} 初始化完成：OBS_DIM={obs_dim}, NUM_ACTIONS={num_actions}, "
        f"tokens={model.total_tokens}, d_model={args.hidden_dim}, layers={args.num_blocks}, "
        f"参数量={model.param_count():,} (~{model.param_count() * 4 / 1024 / 1024:.2f} MB)"
    )

    def _calc_eval_score_from_dict(ev_d: dict[str, Any]) -> float:
        if args.greedy_stack_mode:
            stack_m = float(ev_d.get("avg_focus_layers", 0.0)) if focus_faction else float(ev_d.get("avg_core_layers", 0.0))
            return stack_m * 1.0 + float(ev_d.get("avg_layers", 0.0)) * 0.1
        if args.stack_boss_reward:
            boss_cr = float(ev_d.get("clear_rate", 0.0))
            r14_cr = float(ev_d.get("r14_clear_rate", 0.0))
            boss_dmg = float(ev_d.get("r15_boss_dmg_ratio", 0.0))
            stack_m = float(ev_d.get("avg_focus_layers", 0.0)) if focus_faction else float(ev_d.get("avg_core_layers", 0.0))
            s2_r = float(ev_d.get("focus_stage2_rate", 0.0))
            avg_leaks = float(ev_d.get("avg_leaks", 0.0))
            return (
                boss_cr * 120.0
                + r14_cr * 25.0
                + boss_dmg * 15.0
                + stack_m * 0.65
                + s2_r * 20.0
                - min(5.0, avg_leaks * 0.08)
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
        f"🎯 训练配置：架构={'V7逐格选位' if args.enable_tile_placement else 'V6.5阵型'} | 专精阵营={focus_faction or '全阵营通才'}（锁定不被Ban） | "
        f"强制Ban={list(exclude_factions) or '无'} | 锁定策略池={list(allowed_strategies) or '全15策略'} | "
        f"特化混采={f'{force_strategy}@{force_strategy_prob:.2f}' if force_strategy else '无'} | "
        f"一瘤到底={args.greedy_stack_mode} | 6核权重={args.stage2_focus_weight:.2f} | 升本精锐门控={args.upgrade_elite_gate} | "
        f"VF预热={args.vf_warmup_updates} | 纯胜负零引导={args.pure_outcome_reward} | 叠层Boss={args.stack_boss_reward} | 助力奖励=0"
    )

    def _sb_tag(ev_s: EvalStats) -> str:
        if not args.stack_boss_reward:
            return ""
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
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=args.upgrade_elite_gate,
        pure_outcome_reward=args.pure_outcome_reward,
        stack_boss_reward=args.stack_boss_reward,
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

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state"):
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception:
                pass
        meta = ckpt.get("meta") or {}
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
            except Exception:
                pass
        if best_score < -1e8:
            r_ev = meta.get("eval") or {}
            if "clear_rate" in r_ev and "avg_reward" in r_ev:
                best_score = _calc_eval_score_from_dict(r_ev)
        logger.info(
            f"♻️ 已无损断点续训恢复：{args.resume} | 接力轮次={start_update}/{args.ppo_updates} | "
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
                    enable_tile_placement=args.enable_tile_placement,
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    migrated_tile_head=bool(args.enable_tile_placement and n_new > 0),
                    v6_ref_state=ckpt["model_state"] if (args.enable_tile_placement and n_new > 0) else None,
                    kl_weight=args.dream_bc_kl_weight,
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
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    stage2_focus_weight=args.stage2_focus_weight,
                    upgrade_elite_gate=args.upgrade_elite_gate,
                    pure_outcome_reward=args.pure_outcome_reward,
                    stack_boss_reward=args.stack_boss_reward,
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
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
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
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best.pt",
            _build_ckpt_meta("init", init_eval),
            ckpt_dir / "best.onnx",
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
                enable_tile_placement=args.enable_tile_placement,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                kl_weight=0.0,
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
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            stage2_focus_weight=args.stage2_focus_weight,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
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
            force_strategy=force_strategy,
            force_strategy_prob=force_strategy_prob,
            upgrade_elite_gate=args.upgrade_elite_gate,
            pure_outcome_reward=args.pure_outcome_reward,
            stack_boss_reward=args.stack_boss_reward,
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
        save_checkpoint(
            model,
            optimizer,
            ckpt_dir / "best.pt",
            _build_ckpt_meta(stage_tag, bc_eval),
            ckpt_dir / "best.onnx",
        )

    if args.ppo_updates <= 0:
        logger.info(f"✅ ppo_updates=0 热启动预检与模型导出完成：{ckpt_dir / 'best.pt'}")
        logger.close()
        return 0

    vec_envs: Any = None
    try:
        if args.env_workers > 1 and args.num_envs >= args.env_workers:
            vec_envs = SubprocVecEnv(
                num_envs=args.num_envs,
                num_workers=args.env_workers,
                data_dir=data_dir,
                seed_base=20000 + start_update * 100,
                focus_faction=focus_faction,
                exclude_factions=exclude_factions,
                allowed_strategies=allowed_strategies,
                stage2_focus_weight=args.stage2_focus_weight,
                greedy_stack_mode=args.greedy_stack_mode,
                enable_tile_placement=args.enable_tile_placement,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                upgrade_elite_gate=args.upgrade_elite_gate,
                pure_outcome_reward=args.pure_outcome_reward,
                stack_boss_reward=args.stack_boss_reward,
            )
            logger.info(
                f"⚡ 已启用多核并行采样引擎 SubprocVecEnv：workers={args.env_workers} | envs={args.num_envs} | "
                f"V7逐格={args.enable_tile_placement} | stage2_focus_weight={args.stage2_focus_weight:.2f} | "
                f"upgrade_elite_gate={args.upgrade_elite_gate} | vf_warmup={args.vf_warmup_updates} | pure_outcome={args.pure_outcome_reward} | greedy_stack={args.greedy_stack_mode} | stack_boss={args.stack_boss_reward}"
            )
        else:
            vec_envs = VectorizedEnvs(
                num_envs=args.num_envs,
                data_dir=data_dir,
                seed_base=20000 + start_update * 100,
                focus_faction=focus_faction,
                exclude_factions=exclude_factions,
                allowed_strategies=allowed_strategies,
                stage2_focus_weight=args.stage2_focus_weight,
                greedy_stack_mode=args.greedy_stack_mode,
                enable_tile_placement=args.enable_tile_placement,
                force_strategy=force_strategy,
                force_strategy_prob=force_strategy_prob,
                upgrade_elite_gate=args.upgrade_elite_gate,
                pure_outcome_reward=args.pure_outcome_reward,
                stack_boss_reward=args.stack_boss_reward,
            )

        obs_np, mask_np = vec_envs.reset_all()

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
            ).to(device)
            anchor_model.load_pretrained_compatible(anc_ckpt["model_state"])
            anchor_model.eval()
            for p_anc in anchor_model.parameters():
                p_anc.requires_grad_(False)
            logger.info(
                f"⚓ 已挂载分段参考 KL 防遗忘锚定：{anc_path} | coef={args.anchor_kl_coef:.4f}->{args.anchor_kl_end:.4f} | early_mult={args.anchor_early_mult:.2f}"
            )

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
            # V6.4 稳态 PPO 熵调度（常规 0.009->0.002, kl=0.018；纯白纸零引导模式自动 0.015->0.002, kl=0.025 防前期熵塌陷）
            ent_start = float(args.ent_coef_start) if args.ent_coef_start is not None else (0.015 if args.pure_outcome_reward else 0.009)
            ent_end = float(args.ent_coef_end) if args.ent_coef_end is not None else 0.002
            ent_coef = ent_end + (ent_start - ent_end) * frac
            target_kl = float(args.target_kl) if args.target_kl is not None else (0.025 if args.pure_outcome_reward else 0.018)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            model.eval()
            for t in range(T):
                buf_obs[t] = obs_np
                buf_mask[t] = mask_np
                obs_t = torch.from_numpy(obs_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
                act_t, logp_t, val_t = model.act(obs_t, mask_t, deterministic=False)

                act_np = act_t.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp_t.cpu().numpy()
                buf_val[t] = val_t.cpu().numpy()

                obs_np, mask_np, rews, dones, finished = vec_envs.step_all(act_np)
                buf_rew[t] = rews
                buf_done[t] = dones
                total_env_steps += N

                for fin in finished:
                    recent_clears.append(1.0 if fin["cleared"] else 0.0)
                    recent_rounds.append(float(fin["round"]))
                    recent_returns.append(float(fin["episode_return"]))
                    if len(recent_clears) > 200:
                        recent_clears.pop(0)
                        recent_rounds.pop(0)
                        recent_returns.pop(0)

            with torch.no_grad():
                _, next_val_t = model(torch.from_numpy(obs_np).to(device), torch.from_numpy(mask_np).to(device))
                next_val = next_val_t.cpu().numpy()

            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                non_terminal = 1.0 - buf_done[t].astype(np.float32)
                next_v = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_v * non_terminal - buf_val[t]
                last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
                adv[t] = last_gae
            returns = adv + buf_val

            b_obs = torch.from_numpy(buf_obs.reshape(batch_total, obs_dim)).to(device)
            b_mask = torch.from_numpy(buf_mask.reshape(batch_total, num_actions)).to(device)
            b_act = torch.from_numpy(buf_act.reshape(batch_total)).to(device)
            b_logp = torch.from_numpy(buf_logp.reshape(batch_total)).to(device)
            b_adv = torch.from_numpy(adv.reshape(batch_total)).to(device)
            b_ret = torch.from_numpy(returns.reshape(batch_total)).to(device)
            b_val_old = torch.from_numpy(buf_val.reshape(batch_total)).to(device)

            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            model.train()
            anchor_kl_now = (
                float(args.anchor_kl_end) + (float(args.anchor_kl_coef) - float(args.anchor_kl_end)) * frac
                if (anchor_model is not None and float(args.anchor_kl_coef) > 0.0)
                else 0.0
            )
            pi_losses, v_losses, entropies, approx_kls = [], [], [], []
            for _ in range(args.ppo_epochs):
                epoch_kls: list[float] = []
                perm = torch.randperm(batch_total, device=device)
                for start in range(0, batch_total, args.minibatch_size):
                    mb = perm[start : start + args.minibatch_size]
                    mb_obs = b_obs[mb]
                    mb_mask = b_mask[mb]
                    mb_act = b_act[mb]
                    if anchor_model is not None and (not in_vf_warmup) and anchor_kl_now > 0.0:
                        s_logits, new_val = model(mb_obs, mb_mask)
                        dist_s = torch.distributions.Categorical(logits=s_logits)
                        new_logp = dist_s.log_prob(mb_act)
                        entropy = dist_s.entropy()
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
                        new_logp, entropy, new_val = model.evaluate_actions(mb_obs, mb_mask, mb_act)
                        anc_kl_term = 0.0
                    log_ratio = new_logp - b_logp[mb]
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        approx_kls.append(approx_kl)
                        epoch_kls.append(approx_kl)

                    mb_adv = b_adv[mb]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if in_vf_warmup:
                        # VF 预热期必须取消 clip_coef=0.20 价值裁剪，否则 value_head 每轮最大只能移动 0.20，无法吸收大尺度回报切换！
                        v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    else:
                        v_clipped = b_val_old[mb] + torch.clamp(new_val - b_val_old[mb], -clip_coef, clip_coef)
                        v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()

                    loss = (vf_coef * v_loss) if in_vf_warmup else (pg_loss + vf_coef * v_loss - ent_coef * ent_loss + anc_kl_term)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    pi_losses.append(0.0 if in_vf_warmup else float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_loss.item()))
                if (not in_vf_warmup) and epoch_kls and float(np.mean(epoch_kls)) > target_kl:
                    break

            sps = batch_total / max(1e-6, time.perf_counter() - upd_t0)
            if update == 1 or update % 5 == 0 or update == args.ppo_updates:
                tr_clr = 100.0 * float(np.mean(recent_clears)) if recent_clears else 0.0
                tr_rnd = float(np.mean(recent_rounds)) if recent_rounds else 0.0
                tr_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                logger.info(
                    f"[PPO {update:04d}/{args.ppo_updates:04d}] 步数={total_env_steps:,} ({sps:.0f} sps) | "
                    f"训练近200局 通关={tr_clr:5.1f}% 均回={tr_rnd:5.2f} 均回报={tr_ret:6.2f} | "
                    f"pi={np.mean(pi_losses):.4f} vf={np.mean(v_losses):.3f} ent={np.mean(entropies):.3f} kl={np.mean(approx_kls):.4f}"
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
                        "lr": lr_now,
                    }
                )

            if update % args.eval_interval == 0 or update == args.ppo_updates:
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
                    force_strategy=force_strategy,
                    force_strategy_prob=force_strategy_prob,
                    upgrade_elite_gate=args.upgrade_elite_gate,
                    pure_outcome_reward=args.pure_outcome_reward,
                    stack_boss_reward=args.stack_boss_reward,
                )
                score = _calc_eval_score(ev)
                is_best = score > best_score
                ckpt_meta = _build_ckpt_meta("ppo", ev, update=update, env_steps=total_env_steps)
                if is_best:
                    best_score = score
                    save_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir / "best.pt",
                        ckpt_meta,
                        ckpt_dir / "best.onnx",
                    )
                save_checkpoint(
                    model,
                    optimizer,
                    ckpt_dir / "latest.pt",
                    ckpt_meta,
                )
                if args.snapshot_interval > 0 and update % args.snapshot_interval == 0:
                    save_checkpoint(
                        model,
                        optimizer,
                        ckpt_dir / f"upd_{update:04d}.pt",
                        ckpt_meta,
                    )
                delta_clr = (ev.clear_rate - teacher_stats.clear_rate) * 100.0
                focus_tag = (
                    f" | 专精[{focus_faction}] 6核={100 * ev.focus_stage2_rate:.1f}% 层={ev.avg_focus_layers:.1f}"
                    if focus_faction
                    else ""
                )
                tag = "🌟 新纪录！已保存 best.pt / best.onnx" if is_best else ""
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
