"""
卫戍协议 V7/V6 规则老师（TeacherPolicy）：
已全面接入全十阵营纯规则专家引擎 StrongholdRulePolicy，同时保留旧版 LegacyTeacherPolicy 供基线对比！
支持：
  - V7 逐格选位（enable_tile_placement=True，返回精确棋盘格动作 28..55）与 V6 阵型模式无缝双兼容；
  - Turn 0 看 Ban 选 15 大纯被动策略、全十阵营专属构筑、双阶段 5 精锐绝技 + 6 核大阵、
    经济倒转与零装备黑洞、100% 医疗与对空保底及公开地形择优摆阵。
"""

from __future__ import annotations

import numpy as np

from combat_sim import TacticalPlacer
from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_REFRESH,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    BOARD_COLS,
    NUM_STRAT_CANDIDATES,
    STRAT_META,
    StrongholdRLEnv,
)
from rule_policy import STRATEGY_PRIOR, StrongholdRulePolicy

# 兼容旧引用：保留策略基础先验映射
_STRAT_PRIOR: dict[str, float] = dict(STRATEGY_PRIOR)


class TeacherPolicy(StrongholdRulePolicy):
    """新一代高胜率规则老师：直接继承 StrongholdRulePolicy，与 train.py / eval_policy.py / onnx_brain.py 100% 接口兼容。"""

    def __init__(self, *, debug: bool = False):
        super().__init__(debug=debug)


class LegacyTeacherPolicy:
    """旧版基础启发式老师（仅用于历史对照评测，生产训练与实机统一使用 TeacherPolicy）。"""

    def select_action(self, env: StrongholdRLEnv) -> int:
        mask = env.action_mask()

        if getattr(env, "in_placement_phase", False):
            if len(env._placed_this_wave) < len(env._pending_place_units):
                cur_u = env._pending_place_units[len(env._placed_this_wave)]
                rec = TacticalPlacer.recommend_cell_for_unit(
                    env.map_data,
                    cur_u,
                    env._placed_this_wave,
                    posture="blue_turtle",
                    has_flying=env.current_preview.has_flying,
                    has_healer=any(u.is_healer for u in env._pending_place_units),
                )
                if rec is not None:
                    act_tile = ACT_PLACE_START + rec.row * BOARD_COLS + rec.col
                    if act_tile < len(mask) and mask[act_tile]:
                        return act_tile
            valid = np.flatnonzero(mask)
            return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

        focus_cov = getattr(env, "focus_faction", None)
        if env.in_strategy_pick:
            best_act = ACT_PICK_STRAT_START
            best_score = -1e9
            for i in range(min(NUM_STRAT_CANDIDATES, len(env.strategy_candidates))):
                act = ACT_PICK_STRAT_START + i
                if not mask[act]:
                    continue
                sid = env.strategy_candidates[i]
                linked = STRAT_META[sid][3]
                sc = _STRAT_PRIOR.get(sid, 70.0)
                if linked is not None:
                    if focus_cov and linked == focus_cov:
                        sc += 28.0
                    else:
                        sc += (-120.0 if linked in env.banned_core else 12.0)
                if sc > best_score:
                    best_score = sc
                    best_act = act
            return best_act

        reserve = 5 if (env.strategy_id == "band_cannot" and env.round_num < 14) else 0

        if env.in_promo_shop:
            best_act = -1
            best_score = -1e9
            board_cov = env._covenant_counts(env.board)
            core_set = set(env.catalog.core_covenants)
            for s in range(6):
                if not mask[ACT_BUY_START + s]:
                    continue
                card = env.shop[s]
                score = card.tier * 10.0
                if card.op_spec is not None:
                    op = card.op_spec
                    copies = env._count_non_elite(op.name)
                    if copies >= 2:
                        score += 65.0
                    elif copies == 1:
                        score += 20.0
                    for c in op.all_covenants:
                        if c == "助力":
                            continue
                        is_core = c in core_set
                        th = 3 if is_core else env.catalog.cov_threshold.get(c, 2)
                        if board_cov.get(c, 0) + 1 == th:
                            score += 36.0 if is_core else 14.0
                        elif is_core and board_cov.get(c, 0) + 1 == 6:
                            score += 65.0
                        elif board_cov.get(c, 0) > 0:
                            score += 12.0 if is_core else 4.0
                    if focus_cov and focus_cov in op.core_covenants:
                        score += 24.0
                    score += op.normal_power * 0.6
                if score > best_score:
                    best_score = score
                    best_act = ACT_BUY_START + s
            if best_act >= 0:
                return best_act
            sell_act = self._pick_weakest_sell(env, mask)
            return sell_act if sell_act >= 0 else ACT_END_BALANCED

        if env.equip_bag and (mask[ACT_EQUIP_DPS] or mask[ACT_EQUIP_TANK]):
            top_eq = env.equip_bag[0]
            if top_eq.spec.defensive_score(top_eq.elite) > top_eq.spec.offensive_score(top_eq.elite) and mask[ACT_EQUIP_TANK]:
                return ACT_EQUIP_TANK
            if mask[ACT_EQUIP_DPS]:
                return ACT_EQUIP_DPS
            if mask[ACT_EQUIP_TANK]:
                return ACT_EQUIP_TANK

        board_cov = env._covenant_counts(env.board)
        all_names = {u.spec.name for u in env._all_units()}
        has_healer = any(u.spec.is_healer for u in env.board) or (env.strategy_id == "band_amedic")
        anti_air_cnt = sum(1 for u in env.board if u.spec.anti_air and not u.spec.is_healer)
        high_def_wave = env.current_preview.avg_def >= 550.0
        has_flying_wave = env.current_preview.has_flying
        linked_strat_cov = STRAT_META.get(env.strategy_id, (0, "", 26, None, False, False))[3]
        core_set = set(env.catalog.core_covenants)

        scored_buys: list[tuple[float, int, int]] = []
        for s in range(6):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            eff_price = env._effective_card_price(card)
            if env.money - eff_price < reserve and not (card.op_spec and env._count_non_elite(card.name) >= 2):
                continue
            score = 0.0
            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                copies = env._count_non_elite(op.name)
                if copies >= 2:
                    score += 88.0 + op.tier * 8.0
                elif copies == 1 and op.tier >= max(2, env.level - 1):
                    score += 30.0 + op.tier * 4.0
                if op.name not in all_names:
                    for c in op.all_covenants:
                        if c == "助力":
                            continue
                        is_core = c in core_set
                        th = 3 if is_core else env.catalog.cov_threshold.get(c, 2)
                        c_now = board_cov.get(c, 0)
                        if c_now + 1 == th:
                            score += 48.0 if is_core else 14.0
                        elif is_core and c_now + 1 == 6:
                            score += 75.0
                        elif c_now > 0:
                            score += 16.0 if is_core else 4.0
                if focus_cov and focus_cov in op.core_covenants:
                    score += 24.0
                if linked_strat_cov and linked_strat_cov in op.core_covenants:
                    score += 18.0
                if high_def_wave and op.is_arts:
                    score += 12.0
                if (has_flying_wave or env.round_num >= 4) and op.anti_air and not op.is_healer and anti_air_cnt < 3:
                    score += 22.0 if has_flying_wave else 10.0
                if not has_healer and op.is_healer and env.round_num >= 4:
                    score += 24.0
                if len(env.board) < env.deploy_cap:
                    score += 24.0 + op.normal_power * 0.8
                else:
                    score += op.normal_power * 0.45 + op.tier * 3.5
                if op.is_banker and len(env.bench) < BENCH_CAPACITY - 2 and env.round_num <= 9:
                    score += 14.0
            elif card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                if eq.is_coin or eq.is_id_card:
                    score += 28.0
                elif any(e.spec.name == eq.name and not e.elite for e in env.equip_bag):
                    score += 34.0 + eq.tier * 3.0
                elif len(env.board) >= env.deploy_cap:
                    score += 14.0 + eq.tier * 3.0
            scored_buys.append((score, eff_price, act))

        scored_buys.sort(key=lambda x: x[0], reverse=True)
        if scored_buys and scored_buys[0][0] >= 44.0:
            return scored_buys[0][2]

        target_lvl = min(6, 1 + env.round_num // 2)
        if mask[ACT_UPGRADE] and len(env.board) >= 2 and env.level < max(4, target_lvl):
            if env.money - env.upgrade_cost >= reserve:
                return ACT_UPGRADE

        if scored_buys and scored_buys[0][0] >= 20.0:
            return scored_buys[0][2]

        if mask[ACT_REFRESH]:
            if env.free_refreshes > 0:
                return ACT_REFRESH
            if env.level >= 4 and env.money - env.refresh_cost >= reserve + 2 and env.refreshes_this_round < 6:
                return ACT_REFRESH

        if env.bench and env.level >= 4:
            for card in env.shop:
                if card.bought or not card.name or card.kind != "operator" or card.op_spec is None:
                    continue
                if env._count_non_elite(card.name) >= 2 and env.money < env._effective_card_price(card):
                    sell_act = self._pick_weakest_sell(env, mask, exclude_name=card.name)
                    if sell_act >= 0:
                        return sell_act

        if scored_buys and env.money > reserve:
            return scored_buys[0][2]
        if mask[ACT_UPGRADE] and env.money - env.upgrade_cost >= reserve:
            return ACT_UPGRADE

        if mask[ACT_FREEZE] and not env.frozen:
            for card in env.shop:
                if not card.bought and card.kind == "operator" and card.name and env._count_non_elite(card.name) >= 2:
                    return ACT_FREEZE

        if getattr(env, "enable_tile_placement", False):
            return ACT_END_BALANCED
        pv = env.current_preview
        if pv.is_boss or pv.max_atk >= 950.0 or (pv.enemy_count >= 25 and pv.ranged_ratio < 0.25 and not pv.has_flying):
            return ACT_END_TURTLE
        if pv.ranged_ratio >= 0.45:
            return ACT_END_FRONTPUSH
        return ACT_END_BALANCED

    @staticmethod
    def _pick_weakest_sell(env: StrongholdRLEnv, mask: np.ndarray, exclude_name: str | None = None) -> int:
        best_act = -1
        best_key = (999, 999, 999, 999.0)
        total_healers = sum(1 for u in env._all_units() if u.spec.is_healer)
        for i, u in enumerate(env.bench):
            act = ACT_SELL_START + i
            if not mask[act]:
                continue
            if exclude_name and u.spec.name == exclude_name:
                continue
            protect_healer = 1 if (u.spec.is_healer and total_healers <= 1) else 0
            key = (protect_healer, 1 if u.elite else 0, 0 if u.spec.is_banker else 1, u.spec.tier * 10.0 + u.combat_power)
            if key < best_key:
                best_key = key
                best_act = act
        return best_act
