"""
===============================================================================
AI 战斗结果预测与玩家手操辅助引擎（battle_advisor.py）
===============================================================================

职责：
  1. 战斗结果预测（BattleAdvisor.predict_battle）：
     - 复用 stronghold_rl_ai/combat_sim.py 与 StrongholdRLEnv.build_combat_kwargs()；
     - 严格调用 WaveCatalog.groups_by_round 与 WaveCatalog._build_wave(..., 1.0)；
     - 支持 exact_wave（已知波次敌人）与 round_forecast_ensemble（未知波次前 4 组加权）；
     - 配合 LRU 缓存与 dt=0.5s 离散仿真，确保常态刷新 < 45ms；
  2. 玩家手操辅助建议（BattleAdvisor.advise_hand_play）：
     - 零拷贝安全与零状态污染；
     - 情况 A：OnnxStrongholdBrain（含可用 session）-> fork_for_preview() + session.run 取 Top-3 + plan_board_deployment()；
     - 情况 B：AlphaArkBrain（is_alphaark=True）-> 严禁 deepcopy 与 observe()，直构只读 Seat 调用 runner.request("rank" / "layout")；
     - 情况 C：规则引擎（TeacherPolicy / AstraRulePolicy / NanaFullRulePolicy / session is None）-> fork_for_preview() Rank #1 + 只读启发式与仿真差分补充 Rank #2–#3；
  3. 共享情绪状态计算（compute_exusiai_mood）：输出 "idle" | "battle" | "alert" | "victory"。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from functools import partial
from types import SimpleNamespace
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from combat_sim import (  # noqa: E402
    FACINGS,
    CombatResult,
    CombatUnitSpec,
    EnemySpawn,
    MapData,
    PlacedUnit,
    TacticalPlacer,
    can_place_unit_on_tile,
    compute_attack_cells,
    round_time_limit,
    simulate_wave_combat,
)
from env import (  # noqa: E402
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
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    BOARD_COLS,
    BOARD_TILE_COUNT,
    EQ_PRICE_BY_TIER,
    MAX_EQUIPS_PER_UNIT,
    OP_PRICE_BY_TIER,
    SHOP_SLOTS,
    TWO_MERGE_ELITE_OPS,
    EquipInst,
    UnitInst,
    cap_round_hp_damage,
)


# ---------------------------------------------------------------------------
# 共享数据类（SPEC.md §5.3 B.1）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WaveOutcome:
    enemy_key: str
    enemy_name: str
    leaks: int
    hp_damage: int
    killed: int
    total_enemies: int
    flying_leaks: int
    boss_hp_remaining: float
    duration_sec: float
    operator_deaths: int = 0
    samples: int = 1
    clear_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enemy_key": self.enemy_key,
            "enemy_name": self.enemy_name,
            "leaks": int(self.leaks),
            "hp_damage": int(self.hp_damage),
            "killed": int(self.killed),
            "total_enemies": int(self.total_enemies),
            "flying_leaks": int(self.flying_leaks),
            "boss_hp_remaining": round(float(self.boss_hp_remaining), 2),
            "duration_sec": round(float(self.duration_sec), 2),
            "operator_deaths": int(self.operator_deaths),
            "samples": int(self.samples),
            "clear_rate": round(float(self.clear_rate), 4),
        }


@dataclass(frozen=True)
class ThreatItem:
    code: str       # "flying_uncovered" | "boss_frontline" | "lane_leak_pressure" | "ranged_exposed" | "overtime_risk"
    severity: str   # "high" | "medium" | "low"
    message: str
    lane: str = ""  # "upper" | "lower" | "both" | ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "lane": self.lane,
        }


@dataclass(frozen=True)
class EnemyLeakStat:
    enemy_key: str
    enemy_name: str
    expected_leaks: float
    leak_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "enemy_key": self.enemy_key,
            "enemy_name": self.enemy_name,
            "expected_leaks": round(float(self.expected_leaks), 4),
            "leak_rate": round(float(self.leak_rate), 4),
        }


@dataclass(frozen=True)
class OperatorDeathStat:
    slot: int
    name: str
    expected_deaths: float
    death_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": int(self.slot),
            "name": self.name,
            "expected_deaths": round(float(self.expected_deaths), 4),
            "death_rate": round(float(self.death_rate), 4),
        }


@dataclass(frozen=True)
class BattlePrediction:
    round_num: int
    win_prob: float
    expected_hp_loss: float
    projected_hp_after: float
    projected_clear_prob: float
    combat_power_score: float
    key_threats: list[ThreatItem]
    wave_outcomes: list[WaveOutcome]
    sim_basis: str  # "exact_wave" | "round_forecast_ensemble"
    expected_leaks: float = 0.0
    expected_operator_deaths: float = 0.0
    wave_match: str = ""  # "enemy_counts" | "base_counts" | "primary_key" | "round_ensemble"
    seed_count: int = 1
    win_prob_ci_low: float | None = None
    win_prob_ci_high: float | None = None
    assumptions: tuple[str, ...] = ()
    top_leaks: tuple[EnemyLeakStat, ...] = ()
    operator_risks: tuple[OperatorDeathStat, ...] = ()
    avg_unit_skill_casts: tuple[float, ...] = ()
    avg_unit_kill_witness: tuple[float, ...] = ()
    avg_unit_freeze_witness: tuple[float, ...] = ()
    avg_unit_stun_witness: tuple[float, ...] = ()
    avg_unit_elem_burst_witness: tuple[float, ...] = ()
    avg_unit_ally_deploy_witness: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_num": int(self.round_num),
            "win_prob": round(float(self.win_prob), 4),
            "expected_hp_loss": round(float(self.expected_hp_loss), 2),
            "projected_hp_after": round(float(self.projected_hp_after), 2),
            "projected_clear_prob": round(float(self.projected_clear_prob), 4),
            "combat_power_score": round(float(self.combat_power_score), 2),
            "key_threats": [t.to_dict() for t in self.key_threats],
            "wave_outcomes": [w.to_dict() for w in self.wave_outcomes],
            "sim_basis": self.sim_basis,
            "expected_leaks": round(float(self.expected_leaks), 4),
            "expected_operator_deaths": round(float(self.expected_operator_deaths), 4),
            "wave_match": self.wave_match,
            "seed_count": int(self.seed_count),
            "win_prob_ci": (
                [round(float(self.win_prob_ci_low), 4), round(float(self.win_prob_ci_high), 4)]
                if self.win_prob_ci_low is not None and self.win_prob_ci_high is not None
                else None
            ),
            "assumptions": list(self.assumptions),
            "top_leaks": [item.to_dict() for item in self.top_leaks],
            "operator_risks": [item.to_dict() for item in self.operator_risks],
        }


@dataclass(frozen=True)
class BoardArrow:
    from_kind: str  # "shop" | "bench" | "board" | "equip"
    from_slot: int | None = None
    from_cell: tuple[int, int] | None = None
    to_cell: tuple[int, int] | None = None
    facing: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_kind": self.from_kind,
            "from_slot": int(self.from_slot) if self.from_slot is not None else None,
            "from_cell": list(self.from_cell) if self.from_cell is not None else None,
            "to_cell": list(self.to_cell) if self.to_cell is not None else None,
            "facing": self.facing,
        }


@dataclass(frozen=True)
class AdviceAction:
    rank: int
    kind: str       # "buy" | "sell" | "upgrade" | "refresh" | "freeze" | "deploy" | "reposition" | "equip" | "end"
    title: str
    confidence: float
    score_delta: float
    reason: str
    board_arrow: BoardArrow | None = None
    win_prob_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "kind": self.kind,
            "title": self.title,
            "confidence": round(float(self.confidence), 4),
            "score_delta": round(float(self.score_delta), 4),
            "reason": self.reason,
            "board_arrow": self.board_arrow.to_dict() if self.board_arrow is not None else None,
            "win_prob_delta": round(float(self.win_prob_delta), 4) if self.win_prob_delta is not None else None,
        }


@dataclass(frozen=True)
class HandPlayAdvice:
    round_num: int
    engine_name: str
    advices: list[AdviceAction]
    recommended_placements: list[dict[str, Any]]
    ready_probability: float | None = None
    ready_rank: int | None = None
    notice: str = ""

    def to_dict(self) -> dict[str, Any]:
        result = {
            "round_num": int(self.round_num),
            "engine_name": self.engine_name,
            "advices": [a.to_dict() for a in self.advices],
            "recommended_placements": [dict(p) for p in self.recommended_placements],
        }
        if self.ready_probability is not None:
            result.update(ready_probability=self.ready_probability, ready_rank=self.ready_rank)
        if self.notice:
            result["notice"] = self.notice
        return result


# ---------------------------------------------------------------------------
# 工具函数与心情判定
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, float(val)))


def _softmax(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    t = max(1e-3, float(temperature))
    clean = [float(x) / t if math.isfinite(float(x)) else -1e6 for x in scores]
    m = max(clean)
    exps = [math.exp(max(-40.0, min(40.0, x - m))) for x in clean]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        n = len(scores)
        return [1.0 / n] * n
    return [e / total for e in exps]


def compute_exusiai_mood(
    prediction: BattlePrediction | Mapping[str, Any] | None,
    *,
    round_num: int = 1,
    is_battle: bool = False,
    has_units: bool | None = None,
) -> str:
    """确定性计算能天使 Q 版立绘心情状态："idle" | "battle" | "alert" | "victory"。"""
    if prediction is None:
        return "battle" if is_battle else "idle"

    if isinstance(prediction, BattlePrediction):
        win_prob = float(prediction.win_prob)
        projected_hp_after = float(prediction.projected_hp_after)
        threats = list(prediction.key_threats)
        eff_round = int(prediction.round_num or round_num)
        power_score = float(prediction.combat_power_score)
        expected_loss = float(prediction.expected_hp_loss)
    else:
        win_prob = float(prediction.get("win_prob", 0.0) or 0.0)
        projected_hp_after = float(prediction.get("projected_hp_after", 1.0) or 0.0)
        threats = list(prediction.get("key_threats") or ())
        eff_round = int(prediction.get("round_num") or round_num or 1)
        power_score = float(prediction.get("combat_power_score", 0.0) or 0.0)
        expected_loss = float(prediction.get("expected_hp_loss", 0.0) or 0.0)

    units_present = (power_score > 0.0) if has_units is None else bool(has_units)

    has_high_threat = any(
        (t.severity if isinstance(t, ThreatItem) else str(t.get("severity") or "")) == "high"
        for t in threats
    )
    has_med_threat = any(
        (t.severity if isinstance(t, ThreatItem) else str(t.get("severity") or "")) == "medium"
        for t in threats
    )

    if has_high_threat or win_prob < 0.45 or projected_hp_after <= 0.0:
        return "alert"
    if is_battle:
        return "battle"
    if units_present and win_prob >= 0.85 and expected_loss <= 0.5 and not has_med_threat:
        return "victory"
    if has_med_threat or eff_round >= 10 or (units_present and win_prob < 0.85):
        return "battle"
    return "idle"


def _infer_dominant_lane(spawns: Sequence[EnemySpawn], *, flying_only: bool = False, boss_only: bool = False) -> str:
    upper = 0
    lower = 0
    for sp in spawns:
        if flying_only and not sp.enemy.flying:
            continue
        if boss_only and not sp.enemy.is_boss:
            continue
        if sp.gate == "upper":
            upper += 1
        elif sp.gate == "lower":
            lower += 1
    total = upper + lower
    if total == 0:
        return ""
    if upper > 0 and lower == 0:
        return "upper"
    if lower > 0 and upper == 0:
        return "lower"
    if upper / total >= 0.7:
        return "upper"
    if lower / total >= 0.7:
        return "lower"
    return "both"


def _lane_label(lane: str) -> str:
    if lane == "upper":
        return "上"
    if lane == "lower":
        return "下"
    if lane == "both":
        return "双"
    return "本"


def _primary_wave_enemy(spawns: Sequence[EnemySpawn], wave_enemy_key: str | None = None) -> tuple[str, str]:
    if not spawns:
        return str(wave_enemy_key or "unknown"), str(wave_enemy_key or "未知波次")
    if wave_enemy_key:
        for sp in spawns:
            if sp.enemy.key == wave_enemy_key:
                return sp.enemy.key, sp.enemy.name
    for sp in spawns:
        if sp.enemy.is_boss:
            return sp.enemy.key, sp.enemy.name
    counts: dict[str, tuple[int, EnemySpawn]] = {}
    for sp in spawns:
        k = sp.enemy.key
        prev_cnt, _ = counts.get(k, (0, sp))
        counts[k] = (prev_cnt + 1, sp)
    best_sp = max(
        counts.values(),
        key=lambda item: (
            1 if item[1].enemy.is_boss else 0,
            1 if item[1].enemy.flying else 0,
            item[0] * item[1].enemy.hp,
        ),
    )[1]
    return best_sp.enemy.key, best_sp.enemy.name


def _normalize_wave_enemy_counts(
    wave_enemies: Sequence[Mapping[str, Any]] | None,
) -> tuple[tuple[str, int], ...] | None:
    """把实时出怪预览归一成 (敌人 ID, 总数) 列表；无效或缺字段时返回 None。"""
    if not wave_enemies:
        return None
    totals: dict[str, int] = {}
    for raw in wave_enemies:
        if not isinstance(raw, Mapping):
            return None
        eid = str(raw.get("id") or raw.get("enemy") or "").strip()
        try:
            count = int(raw.get("count") or 0)
        except (TypeError, ValueError):
            return None
        if not eid or count <= 0:
            continue
        totals[eid] = totals.get(eid, 0) + count
    if not totals:
        return None
    return tuple(sorted(totals.items()))


def _wave_group_enemy_counts(acts: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, int], ...]:
    totals: dict[str, int] = {}
    for act in acts:
        if not isinstance(act, Mapping):
            continue
        eid = str(act.get("enemy") or "").strip()
        if not eid:
            continue
        try:
            count = int(act.get("count") or 1)
        except (TypeError, ValueError):
            count = 1
        totals[eid] = totals.get(eid, 0) + max(0, count)
    return tuple(sorted((k, v) for k, v in totals.items() if v > 0))


def _wave_group_actions_signature(acts: Sequence[Mapping[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    """用于识别同数量碰撞组是否只是参数完全相同的重复项。"""
    return tuple(
        tuple(sorted((str(k), repr(v)) for k, v in act.items()))
        for act in acts
        if isinstance(act, Mapping)
    )


def _append_synthesized_spawns(
    waves: Any,
    base_spawns: tuple[EnemySpawn, ...],
    extra_counts: Sequence[tuple[str, int]] | None,
    round_num: int,
    is_boss_round: bool,
    *,
    live_enemy_effect_ids: Sequence[str] | None = None,
    round_buff_override: Sequence[float] | Mapping[str, Any] | None = None,
) -> tuple[EnemySpawn, ...]:
    """按官方波次窗口估算，将悬赏追加敌人或联机首领动态小怪注入到基础刷怪时间轴中。"""
    if not extra_counts:
        return base_spawns
    enemies_raw = getattr(waves, "enemies_raw", None)
    if not isinstance(enemies_raw, Mapping):
        return base_spawns
    deadline = None if is_boss_round else round_time_limit(round_num)
    ground_times = [s.spawn_time for s in base_spawns if not s.enemy.flying]
    fly_times = [s.spawn_time for s in base_spawns if s.enemy.flying]
    used_gates = sorted({s.gate for s in base_spawns if s.gate in ("lower", "upper")}) or ["lower"]

    added: list[EnemySpawn] = []
    for ek, cnt in extra_counts:
        if cnt <= 0 or ek not in enemies_raw:
            continue
        try:
            tmpl = waves._build_enemy(
                ek,
                round_num,
                is_boss_round,
                live_enemy_effect_ids=live_enemy_effect_ids,
                round_buff_override=round_buff_override,
            )
        except Exception:
            continue
        ref_times = fly_times if tmpl.flying else ground_times
        if not ref_times:
            ref_times = [s.spawn_time for s in base_spawns]
        if is_boss_round:
            t_start = 4.0
            t_end = 88.0
        else:
            safe_cap = (deadline - 14.0) if deadline is not None else 45.0
            t_start = min(ref_times) if ref_times else 4.0
            t_start = max(3.0, min(t_start, max(4.0, safe_cap - 6.0)))
            t_end = max(ref_times) if ref_times else max(t_start + 8.0, safe_cap)
            t_end = max(t_start + 4.0, min(t_end, max(t_start + 4.0, safe_cap)))
        span = max(0.0, t_end - t_start)
        eff_cnt = min(40, int(cnt))
        for idx in range(eff_cnt):
            if eff_cnt == 1:
                st = t_start + 0.5 * span
            else:
                st = t_start + (idx + 0.5) * span / float(eff_cnt)
            if deadline is not None and st > deadline - 1.0:
                st = max(3.0, deadline - 10.0)
            gate = used_gates[idx % len(used_gates)]
            added.append(EnemySpawn(round(st, 3), gate, tmpl, round_num))
    if not added:
        return base_spawns
    merged = list(base_spawns)
    merged.extend(added)
    merged.sort(key=lambda s: s.spawn_time)
    return tuple(merged)


def _combat_result_cleared(res: CombatResult) -> bool:
    return (
        res.leaks == 0
        and res.boss_leaks == 0
        and (res.boss_total == 0 or res.boss_killed >= res.boss_total)
    )


def _wilson_interval_95(successes: int, n: int) -> tuple[float, float] | None:
    if n <= 0:
        return None
    z = 1.96
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _normalize_facing(raw: Any) -> str:
    val = str(raw or "right").strip().lower()
    mapping = {"r": "right", "右": "right", "l": "left", "左": "left", "u": "up", "上": "up", "d": "down", "下": "down"}
    val = mapping.get(val, val)
    return val if val in FACINGS else "right"


# ---------------------------------------------------------------------------
# 核心顾问引擎：BattleAdvisor
# ---------------------------------------------------------------------------


class BattleAdvisor:
    """只读 AI 战斗预测与玩家手操辅助引擎。"""

    DEFAULT_SEEDS = 3
    REFERENCE_ID = "uabq_gf_split"
    REFERENCE_NAME = "啊噗噜派 0.6"
    _PREVIEW_FIELDS = (
        "counts", "fielded", "benched", "links", "froze", "advice_limits", "avoid_covenants",
        "_match_banned_core", "_match_banned_add", "_equipment_slot", "upgrade_blocked_round",
        "_strategy_skill_blocked_round", "stand_in_map", "stand_in_variants",
    )

    def __init__(self, *, cache_size: int = 256, default_seeds: int = DEFAULT_SEEDS,
                 use_reference: bool = False) -> None:
        self._cache_size = max(16, int(cache_size))
        self.default_seeds = max(1, min(30, int(default_seeds)))
        self._pred_cache: OrderedDict[tuple[Any, ...], BattlePrediction] = OrderedDict()
        self._lock = threading.Lock()
        self._use_reference = use_reference
        self._reference = None
        self._reference_lock = threading.Lock()
        self._reference_retry_at = 0.0

    def _reference_preview(self, active: Any) -> Any:
        """Use the bundled runner and catalog, copying only this turn's live constraints."""
        from .alphaark_policy import AlphaArkBrain, BUNDLED_POLICIES

        if getattr(active, "variant", None) == self.REFERENCE_ID and getattr(active, "is_alphaark", False):
            return active
        if self.REFERENCE_ID not in BUNDLED_POLICIES:
            return None
        with self._reference_lock:
            if self._reference is None:
                if time.monotonic() < self._reference_retry_at:
                    raise RuntimeError("等待建议模型重新加载")
                self._reference_retry_at = time.monotonic() + 30
                # AlphaArkBrain supports several aliases. A missing optional
                # policy must never silently resolve to the default runner.
                candidate = AlphaArkBrain(variant=self.REFERENCE_ID)
                if candidate.variant != self.REFERENCE_ID:
                    raise RuntimeError("建议模型不可用")
                self._reference = candidate
            preview = copy(self._reference)
        # No preview writes to the runner's match ledger. Preserve safety vetoes
        # and the observed card order without importing an unrelated model's plans.
        for key in self._PREVIEW_FIELDS:
            if hasattr(active, key):
                setattr(preview, key, copy(getattr(active, key)))
        return preview

    def clear_cache(self) -> None:
        with self._lock:
            self._pred_cache.clear()

    # ------------------------------------------------------------------
    # 1. 战斗结果预测（BattlePrediction）
    # ------------------------------------------------------------------

    def _coerce_placed_units(
        self,
        env: Any,
        placed_units: Sequence[PlacedUnit] | Mapping[tuple[int, int], Any] | Sequence[Mapping[str, Any]] | None,
    ) -> tuple[PlacedUnit, ...]:
        if placed_units is None:
            last_pl = getattr(env, "last_placement", None)
            if last_pl is not None and getattr(last_pl, "placed", None):
                return tuple(last_pl.placed)
            board = getattr(env, "board", None) or ()
            if board:
                specs = env._build_buffed_combat_units() if hasattr(env, "_build_buffed_combat_units") else [u.to_combat_spec() for u in board]
                pv = getattr(env, "current_preview", None)
                has_fly = bool(getattr(pv, "has_flying", False))
                return TacticalPlacer.place(env.map_data, list(specs), posture="balanced", has_flying=has_fly).placed
            return ()

        if isinstance(placed_units, Mapping):
            items: list[tuple[tuple[int, int], Any]] = sorted(placed_units.items())
            out: list[PlacedUnit] = []
            for cell, entry in items:
                pu = self._entry_to_placed(env, cell[0], cell[1], entry)
                if pu is not None:
                    out.append(pu)
            return tuple(out)

        seq = list(placed_units)
        if not seq:
            return ()
        if all(isinstance(x, PlacedUnit) for x in seq):
            return tuple(seq)  # type: ignore[arg-type]

        out = []
        for item in seq:
            if isinstance(item, PlacedUnit):
                out.append(item)
            elif isinstance(item, Mapping):
                col = int(item.get("col", 0))
                row = int(item.get("row", 0))
                pu = self._entry_to_placed(env, col, row, item)
                if pu is not None:
                    out.append(pu)
        return tuple(out)

    @staticmethod
    def _live_unit(env: Any, record: Mapping[str, Any]) -> UnitInst | None:
        """Decode the same gear representation from packet and OCR observations."""
        if record.get("is_summon"):
            return None
        op = env.catalog.operators.get(str(record.get("name") or "").strip())
        if op is None:
            return None
        gear = []
        for value in record.get("equip_items") or record.get("equips") or ():
            if isinstance(value, Mapping):
                name, elite = str(value.get("name") or "").strip(), bool(value.get("elite"))
            else:
                name, elite = str(value).strip(), False
            if name.endswith("★"):
                name, elite = name[:-1].strip(), True
            eq = env.catalog.equipments.get(name)
            if eq is not None:
                gear.append(EquipInst(eq, elite=elite))
                if len(gear) >= MAX_EQUIPS_PER_UNIT:
                    break
        return UnitInst(op, elite=bool(record.get("elite")), equips=gear)

    @classmethod
    def live_formation(
        cls,
        env: Any,
        board: Mapping[tuple[int, int], Mapping[str, Any]],
        bench: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[Any, tuple[PlacedUnit, ...]]:
        """Use one read-only roster for team effects, reserve bonuses and simulation."""
        rows = []
        for cell, record in sorted(board.items()):
            if cell not in env.map_data.tiles:
                continue
            unit = cls._live_unit(env, record)
            if unit is not None:
                rows.append((cell, record.get("facing"), unit))
        if not rows:
            return env, ()
        # The policy can still hold a different roster between observe() calls.
        # Never change it, even transiently, or attach gear by operator name.
        shadow = copy(env)
        if shadow is env:
            raise ValueError("无法独立构建预测阵容")
        shadow.board = [row[2] for row in rows]
        if bench is not None:
            shadow.bench = [unit for row in bench if (unit := cls._live_unit(env, row)) is not None]

        by_index = {}
        if callable(getattr(shadow, "_build_buffed_combat_units", None)):
            for spec in shadow._build_buffed_combat_units():
                idx = spec.board_index
                if idx == -1:  # Automatic ally, no observed square.
                    continue
                if idx in by_index or not 0 <= idx < len(rows) or spec.name != rows[idx][2].spec.name:
                    raise ValueError("预测阵容与当前棋盘身份不一致")
                by_index[idx] = spec
            if len(by_index) != len(rows):
                raise ValueError("预测缺少已确认的场上干员")
        else:
            by_index = {i: unit.to_combat_spec() for i, unit in enumerate(shadow.board)}

        placed = []
        for i, (cell, facing, _) in enumerate(rows):
            piece = cls._entry_to_placed(shadow, *cell, {"unit": by_index[i], "facing": facing})
            if piece is None:
                raise ValueError("无法确定预测干员的格子")
            placed.append(piece)
        return shadow, tuple(placed)

    @staticmethod
    def _observed_bench(live_state: Any) -> list[dict[str, Any]] | None:
        slots = getattr(live_state, "live_bench_slots", None)
        if slots is None:
            return None
        meta = getattr(live_state, "live_bench_meta", {}) or {}
        summons = getattr(live_state, "live_bench_summon_slots", ()) or ()
        return [{**(meta.get(slot) or {}), "name": name} for slot, name in slots if slot not in summons]

    @staticmethod
    def _entry_to_placed(env: Any, col: int, row: int, entry: Any) -> PlacedUnit | None:
        map_data: MapData = env.map_data
        tile = map_data.tiles.get((int(col), int(row)))
        if tile is None:
            return None
        facing = "right"
        unit_spec: CombatUnitSpec | None = None
        if isinstance(entry, CombatUnitSpec):
            unit_spec = entry
        elif isinstance(entry, UnitInst):
            unit_spec = entry.to_combat_spec()
        elif isinstance(entry, str):
            op = env.catalog.operators.get(entry.strip())
            if op is not None:
                unit_spec = UnitInst(op).to_combat_spec()
        elif isinstance(entry, Mapping):
            facing = _normalize_facing(entry.get("facing", "right"))
            if isinstance(entry.get("unit"), CombatUnitSpec):
                unit_spec = entry["unit"]
            elif isinstance(entry.get("unit_inst"), UnitInst):
                unit_spec = entry["unit_inst"].to_combat_spec()
            else:
                unit = BattleAdvisor._live_unit(env, entry)
                if unit is not None:
                    unit_spec = unit.to_combat_spec()
        if unit_spec is None:
            return None
        atk_cells = compute_attack_cells(tile.col, tile.row, unit_spec.range_offsets, facing)
        sk_offs = getattr(unit_spec, "skill_range_offsets", ()) or ()
        sk_cells = compute_attack_cells(tile.col, tile.row, sk_offs, facing) if sk_offs else frozenset()
        return PlacedUnit(
            unit=unit_spec,
            col=tile.col,
            row=tile.row,
            facing=facing,
            is_high=tile.is_high,
            attack_cells=atk_cells,
            is_sealed_ground=tile.is_sealed_ground,
            special_terrain=tile.special_terrain,
            skill_attack_cells=sk_cells,
        )

    @staticmethod
    def _build_combat_kwargs_safe(env: Any, r: int, cur_hp: float) -> dict[str, Any]:
        if hasattr(env, "build_combat_kwargs"):
            ckw = dict(env.build_combat_kwargs())
        else:
            ckw = {}
        ckw["round_num"] = r
        ckw["target_hp"] = int(max(1, round(cur_hp)))
        ckw.setdefault("team_atk_mult", 1.0)
        ckw.setdefault("team_hp_mult", 1.0)
        ckw.setdefault("team_aspd_add", 0.0)
        return ckw

    @staticmethod
    def _normalize_enemy_effect_ids(raw: Any) -> tuple[str, ...]:
        if raw is None or isinstance(raw, (str, bytes)):
            if isinstance(raw, str) and raw.strip():
                return (raw.strip(),)
            return ()
        if not isinstance(raw, Sequence):
            return ()
        out: list[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                eid = str(item.get("effect_id") or item.get("id") or "").strip()
            else:
                eid = str(item or "").strip()
            if eid:
                out.append(eid)
        return tuple(out)

    @staticmethod
    def _normalize_enemy_buff_summary(raw: Any) -> dict[str, Any] | tuple[float, float, float, float] | None:
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            nested = raw.get("summary") or raw.get("buff") or raw.get("cumulative")
            src = nested if isinstance(nested, Mapping) else raw
            has_num = any(
                k in src for k in ("atk_mult", "atk", "hp_mult", "hp", "aspd_add", "aspd", "mspd_mult", "mspd", "speed_mult")
            )
            if not has_num:
                return None
            out: dict[str, Any] = {
                "atk_mult": float(src.get("atk_mult", src.get("atk", 1.0))),
                "hp_mult": float(src.get("hp_mult", src.get("hp", 1.0))),
                "aspd_add": float(src.get("aspd_add", src.get("aspd", 0.0))),
                "mspd_mult": float(src.get("mspd_mult", src.get("mspd", src.get("speed_mult", 1.0)))),
            }
            raw_excl = src.get("enemy_exclude") or raw.get("enemy_exclude")
            if isinstance(raw_excl, Mapping):
                clean_excl: dict[str, tuple[str, ...]] = {}
                for k, v in raw_excl.items():
                    if isinstance(v, (list, tuple, set, frozenset)):
                        vals = tuple(sorted({str(x).strip() for x in v if str(x or "").strip()}))
                        if vals:
                            clean_excl[str(k)] = vals
                if clean_excl:
                    out["enemy_exclude"] = clean_excl
            return out
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
            try:
                return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
            except (TypeError, ValueError):
                return None
        return None

    @classmethod
    def _extract_enemy_effects_from_source(cls, source: Any) -> tuple[tuple[str, ...], Any]:
        """从 PacketMatchState、LiveScreenState、字典快照或控制器对象只读提取实时敌人强化词条与汇总倍率。"""
        if source is None:
            return (), None
        effs: tuple[str, ...] = ()
        summary: Any = None
        if isinstance(source, Mapping):
            containers: list[Mapping[str, Any]] = [source]
            for nested_key in ("match", "packet", "packet_state", "ocr", "round_sync"):
                sub = source.get(nested_key)
                if isinstance(sub, Mapping):
                    containers.append(sub)
            for c in containers:
                if not effs:
                    for k in ("enemy_effects", "live_enemy_effects", "active_enemy_effects"):
                        effs = cls._normalize_enemy_effect_ids(c.get(k))
                        if effs:
                            break
                if summary is None:
                    for k in ("enemy_buff_summary", "live_enemy_buff_summary", "round_buff_override"):
                        raw_sum = c.get(k)
                        summary = cls._normalize_enemy_buff_summary(raw_sum)
                        if summary is not None:
                            if not effs and isinstance(raw_sum, Mapping):
                                effs = cls._normalize_enemy_effect_ids(raw_sum.get("effect_ids"))
                            break
            return effs, summary

        # 对象属性只读 BFS 遍历（最多 4 层，兼容 StrongholdAgentController / BackgroundPacketBridge /
        # PacketFastController / PacketMatchState / LiveScreenState / PcapReplaySource /
        # PassiveSocketSnifferSource / StrongholdBinaryDecoder）
        _SUB_ATTRS = (
            "state",
            "packet_state",
            "_packet_state",
            "_packet_bridge",
            "pf",
            "source",
            "_packet_source",
            "decoder",
            "_decoder",
            "_proto_decoder",
        )
        objs: list[Any] = [source]
        seen_ids: set[int] = {id(source)}
        frontier: list[Any] = [source]
        for _depth in range(4):
            if not frontier or len(objs) >= 32:
                break
            next_frontier: list[Any] = []
            for cur in frontier:
                for sub_attr in _SUB_ATTRS:
                    sub = getattr(cur, sub_attr, None)
                    if sub is not None and id(sub) not in seen_ids:
                        seen_ids.add(id(sub))
                        objs.append(sub)
                        next_frontier.append(sub)
                        if len(objs) >= 32:
                            break
                if len(objs) >= 32:
                    break
            frontier = next_frontier

        for obj in objs:
            if not effs:
                for attr in ("enemy_effects", "live_enemy_effects", "active_enemy_effects", "_enemy_effects"):
                    raw_eff = getattr(obj, attr, None)
                    if callable(raw_eff):
                        try:
                            raw_eff = raw_eff()
                        except Exception:
                            raw_eff = None
                    effs = cls._normalize_enemy_effect_ids(raw_eff)
                    if effs:
                        break
            if summary is None:
                for attr in ("enemy_buff_summary", "live_enemy_buff_summary", "round_buff_override", "_enemy_buff_summary"):
                    raw_sum = getattr(obj, attr, None)
                    if callable(raw_sum):
                        try:
                            raw_sum = raw_sum()
                        except Exception:
                            raw_sum = None
                    summary = cls._normalize_enemy_buff_summary(raw_sum)
                    if summary is not None:
                        if not effs and isinstance(raw_sum, Mapping):
                            effs = cls._normalize_enemy_effect_ids(raw_sum.get("effect_ids"))
                        break
        return effs, summary

    @classmethod
    def _resolve_live_enemy_effects(
        cls,
        env: Any,
        enemy_effects: Sequence[str] | None,
        enemy_buff_summary: Mapping[str, Any] | Sequence[float] | None,
        live_state: Any,
    ) -> tuple[tuple[str, ...], Any]:
        effs = cls._normalize_enemy_effect_ids(enemy_effects)
        summary = cls._normalize_enemy_buff_summary(enemy_buff_summary)
        if not effs or summary is None:
            st_effs, st_sum = cls._extract_enemy_effects_from_source(live_state)
            if not effs and st_effs:
                effs = st_effs
            if summary is None and st_sum is not None:
                summary = st_sum
        if not effs or summary is None:
            env_effs, env_sum = cls._extract_enemy_effects_from_source(env)
            if not effs and env_effs:
                effs = env_effs
            if summary is None and env_sum is not None:
                summary = env_sum
        return effs, summary

    @staticmethod
    def _enemy_buff_override_fp(summary: Any) -> Any:
        if summary is None:
            return None
        if isinstance(summary, tuple):
            return tuple(round(float(x), 6) for x in summary)
        if isinstance(summary, Mapping):
            excl = summary.get("enemy_exclude")
            excl_fp = (
                tuple((str(k), tuple(v)) for k, v in sorted(excl.items()))
                if isinstance(excl, Mapping)
                else ()
            )
            return (
                round(float(summary.get("atk_mult", 1.0)), 6),
                round(float(summary.get("hp_mult", 1.0)), 6),
                round(float(summary.get("aspd_add", 0.0)), 6),
                round(float(summary.get("mspd_mult", 1.0)), 6),
                excl_fp,
            )
        return None

    @classmethod
    def _freeze_fp_value(cls, val: Any) -> Any:
        if val is None or isinstance(val, (bool, int, float, str, bytes)):
            return val
        if isinstance(val, CombatUnitSpec):
            return cls._unit_spec_fp(val)
        if isinstance(val, PlacedUnit):
            return cls._placed_unit_fp(val, {})
        if isinstance(val, (frozenset, set)):
            return frozenset(cls._freeze_fp_value(x) for x in val)
        if isinstance(val, Mapping):
            return tuple(
                (str(k), cls._freeze_fp_value(v))
                for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
            )
        if isinstance(val, Sequence):
            return tuple(cls._freeze_fp_value(x) for x in val)
        if is_dataclass(val) and not isinstance(val, type):
            try:
                hash(val)
                return val
            except TypeError:
                return tuple((f.name, cls._freeze_fp_value(getattr(val, f.name))) for f in fields(val))
        try:
            hash(val)
            return val
        except TypeError:
            return (type(val).__qualname__, repr(val))

    @classmethod
    def _unit_spec_fp(cls, unit: Any) -> Any:
        if isinstance(unit, CombatUnitSpec):
            covs = unit.unit_covs
            norm_covs = (
                tuple(sorted(str(c) for c in covs))
                if not isinstance(covs, tuple) or len(covs) > 1
                else covs
            )
            roffs = (
                unit.range_offsets
                if isinstance(unit.range_offsets, tuple)
                else tuple(tuple(x) for x in (unit.range_offsets or ()))
            )
            sk_roffs = (
                unit.skill_range_offsets
                if isinstance(unit.skill_range_offsets, tuple)
                else tuple(tuple(x) for x in (unit.skill_range_offsets or ()))
            )
            if (
                unit.board_index != -1
                or unit.range_id != ""
                or norm_covs != covs
                or roffs is not unit.range_offsets
                or sk_roffs is not unit.skill_range_offsets
            ):
                unit = replace(
                    unit,
                    board_index=-1,
                    range_id="",
                    unit_covs=norm_covs,
                    range_offsets=roffs,
                    skill_range_offsets=sk_roffs,
                )
            try:
                hash(unit)
                return unit
            except TypeError:
                return tuple((f.name, cls._freeze_fp_value(getattr(unit, f.name))) for f in fields(unit))
        return cls._freeze_fp_value(unit)

    @classmethod
    def _placed_unit_fp(
        cls,
        p: PlacedUnit,
        special_map: Mapping[tuple[int, int], str],
    ) -> tuple[Any, ...]:
        col = int(p.col)
        row = int(p.row)
        facing = _normalize_facing(p.facing)
        eff_special = str(p.special_terrain or special_map.get((col, row), "") or "")
        raw_atk = p.attack_cells
        atk_cells = (
            raw_atk
            if isinstance(raw_atk, frozenset)
            else frozenset(tuple(c) for c in (raw_atk or ()))
        )
        raw_sk = p.skill_attack_cells
        if raw_sk:
            eff_sk_cells = (
                raw_sk
                if isinstance(raw_sk, frozenset)
                else frozenset(tuple(c) for c in raw_sk)
            )
        else:
            u_sk_offs = getattr(p.unit, "skill_range_offsets", None) or ()
            if u_sk_offs:
                sk_offs_t = u_sk_offs if isinstance(u_sk_offs, tuple) else tuple(tuple(x) for x in u_sk_offs)
                eff_sk_cells = compute_attack_cells(col, row, sk_offs_t, facing)
            else:
                eff_sk_cells = atk_cells
        return (
            col,
            row,
            facing,
            bool(p.is_high),
            bool(p.is_sealed_ground),
            eff_special,
            atk_cells,
            eff_sk_cells,
            cls._unit_spec_fp(p.unit),
        )

    @classmethod
    def _cache_fingerprint(
        cls,
        env: Any,
        placed: tuple[PlacedUnit, ...],
        r: int,
        wave_enemy_key: str | None,
        cur_hp: float,
        cur_max_hp: float,
        ckw: Mapping[str, Any],
        max_waves: int = 4,
        live_enemy_effect_ids: tuple[str, ...] = (),
        buff_override_fp: Any = None,
        wave_enemies_fp: tuple[tuple[str, int], ...] | None = None,
        seed_count: int = 1,
    ) -> tuple[Any, ...]:
        map_data = getattr(env, "map_data", None)
        special_map = getattr(map_data, "special_terrain_map", None) or {}
        units_fp = tuple(cls._placed_unit_fp(p, special_map) for p in placed)
        ckw_fp = tuple(
            (str(k), cls._freeze_fp_value(v))
            for k, v in sorted(ckw.items(), key=lambda kv: str(kv[0]))
            if k != "rng_seed"
        )
        waves = getattr(getattr(env, "catalog", None), "waves", None)
        waves_fp = (
            id(waves),
            str(getattr(waves, "difficulty_mode", "") or ""),
            bool(getattr(waves, "disable_enemy_speed_buffs", False)),
        )
        limit = max(1, min(4, int(max_waves)))
        return (
            waves_fp,
            str(getattr(map_data, "map_id", "") or ""),
            int(r),
            str(wave_enemy_key or "").strip(),
            wave_enemies_fp,
            round(float(cur_hp), 4),
            round(float(cur_max_hp), 4),
            limit,
            tuple(live_enemy_effect_ids),
            cls._freeze_fp_value(buff_override_fp),
            int(seed_count),
            units_fp,
            ckw_fp,
        )

    def predict_battle(
        self,
        env: Any,
        placed_units: Sequence[PlacedUnit] | Mapping[tuple[int, int], Any] | Sequence[Mapping[str, Any]] | None = None,
        *,
        wave_enemy_key: str | None = None,
        wave_enemies: Sequence[Mapping[str, Any]] | None = None,
        seed_count: int | None = None,
        hp: int | float | None = None,
        max_hp: int | float | None = None,
        round_num: int | None = None,
        max_waves: int = 4,
        enemy_effects: Sequence[str] | None = None,
        enemy_buff_summary: Mapping[str, Any] | Sequence[float] | None = None,
        live_state: Any = None,
        boss_id: str | None = None,
    ) -> BattlePrediction:
        """
        基于 combat_sim.simulate_wave_combat(..., dt=0.5) 只读推演当前棋盘战斗胜率、扣血与关键威胁。
        当 wave_enemies 能唯一匹配真实波次时，按 seed_count 个随机种子聚合通关概率并给出 Wilson 区间。
        支持读取实时 enemy_effects（aceffect_enemy_* 列表）或 enemy_buff_summary（及 PacketMatchState/快照）
        透传至 WaveCatalog 实时词条覆盖接口；无实时词条时平滑回退到静态 garrison_spawns.json。
        """
        raw_round = round_num if round_num is not None else getattr(env, "round_num", None)
        r = max(1, min(15, int(1 if raw_round is None else (raw_round or 1))))
        raw_hp = hp if hp is not None else getattr(env, "hp", None)
        cur_hp = 25.0 if raw_hp is None else float(raw_hp)
        if not math.isfinite(cur_hp):
            cur_hp = 25.0
        cur_hp = max(0.0, cur_hp)
        raw_max_hp = max_hp if max_hp is not None else getattr(env, "max_hp", None)
        base_max_hp = 25.0 if raw_max_hp is None else float(raw_max_hp)
        if not math.isfinite(base_max_hp) or base_max_hp <= 0.0:
            base_max_hp = 25.0
        cur_max_hp = max(1.0, base_max_hp) if max_hp is not None else max(1.0, cur_hp, base_max_hp)
        if (live_state is not None and isinstance(placed_units, Mapping) and placed_units
                and all(isinstance(x, Mapping) and "name" in x and "unit" not in x and "unit_inst" not in x
                        for x in placed_units.values())):
            env, placed = self.live_formation(env, placed_units, self._observed_bench(live_state))
        else:
            # Layout search and packet projection already supply complete combat specs.
            placed = self._coerce_placed_units(env, placed_units)
        ckw = self._build_combat_kwargs_safe(env, r, cur_hp)
        limit = max(1, min(4, int(max_waves)))
        live_eff_ids, buff_override = self._resolve_live_enemy_effects(
            env, enemy_effects, enemy_buff_summary, live_state
        )
        buff_ov_fp = self._enemy_buff_override_fp(buff_override)
        normalized_wave = _normalize_wave_enemy_counts(wave_enemies)
        has_extras = any(isinstance(row, Mapping) and row.get("extra") for row in (wave_enemies or ()))
        # 联机悬赏追加的敌人没有独立路线表。基础波次与追加敌人分开聚合：
        # 先用基础波次精确命中静态模板，再把追加敌人按官方窗口估算注入时间轴，避免漏算高危悬赏怪。
        base_wave = normalized_wave
        extra_wave = None
        if has_extras and normalized_wave:
            base_wave = _normalize_wave_enemy_counts(
                [row for row in wave_enemies if not row.get("extra")]
            )
            extra_wave = _normalize_wave_enemy_counts(
                [row for row in wave_enemies if isinstance(row, Mapping) and row.get("extra")]
            )
        eff_boss_id = str(boss_id or "").strip() or None
        if eff_boss_id is None and live_state is not None and r >= 14:
            raw_bid = (
                getattr(live_state, "hidden_boss_id", None)
                if r >= 15
                else getattr(live_state, "boss_id", None)
            )
            if isinstance(raw_bid, str) and raw_bid.strip():
                eff_boss_id = raw_bid.strip()
        try:
            requested_seeds = self.default_seeds if seed_count is None else int(seed_count)
        except (TypeError, ValueError):
            requested_seeds = self.default_seeds
        requested_seeds = max(1, min(30, requested_seeds))

        fp = self._cache_fingerprint(
            env,
            placed,
            r,
            wave_enemy_key,
            cur_hp,
            cur_max_hp,
            ckw,
            max_waves=limit,
            live_enemy_effect_ids=live_eff_ids,
            buff_override_fp=buff_ov_fp,
            wave_enemies_fp=normalized_wave,
            seed_count=requested_seeds,
        ) + (has_extras, base_wave, extra_wave, eff_boss_id)
        with self._lock:
            cached = self._pred_cache.get(fp)
            if cached is not None:
                self._pred_cache.move_to_end(fp)
                return cached

        waves = env.catalog.waves
        raw_groups = list(waves.groups_by_round.get(r) or waves.groups_by_round.get(13) or ())
        ek = str(wave_enemy_key or "").strip() or None
        wave_match = "round_ensemble"
        boss_extra_mobs: tuple[tuple[str, int], ...] | None = None
        chosen: list[tuple[float, list[dict[str, Any]], bool]] = []

        # 1) 首领波优先按报文中的真实 boss_id / hidden_boss_id 精确命中，绝不回退成无关首领瞎猜
        endgame_by_boss = getattr(waves, "endgame_by_boss", None) or {}
        if r >= 14 and eff_boss_id and (r, eff_boss_id) in endgame_by_boss:
            boss_group = endgame_by_boss[(r, eff_boss_id)]
            chosen = [boss_group]
            wave_match = "boss_id"
            sim_basis = "exact_wave"
            if base_wave:
                tpl_counts = dict(_wave_group_enemy_counts(boss_group[1]))
                add_mobs = []
                for mob_k, mob_cnt in base_wave:
                    diff = int(mob_cnt) - int(tpl_counts.get(mob_k, 0))
                    if diff > 0 and mob_k in getattr(waves, "enemies_raw", {}):
                        add_mobs.append((mob_k, diff))
                if add_mobs:
                    boss_extra_mobs = tuple(add_mobs)

        if not chosen:
            count_matched = []
            if base_wave:
                count_matched = [
                    g for g in raw_groups if _wave_group_enemy_counts(g[1]) == base_wave
                ]
            if count_matched:
                # 无论是否含追加怪，先按出怪签名去重（保留最高权重），杜绝重复模拟同一波次浪费时间
                dedup_by_sig: dict[Any, tuple[float, list[dict[str, Any]], bool]] = {}
                for g in count_matched:
                    sig = _wave_group_actions_signature(g[1])
                    prev = dedup_by_sig.get(sig)
                    if prev is None or float(g[0]) > float(prev[0]):
                        dedup_by_sig[sig] = g
                dedup_matched = sorted(dedup_by_sig.values(), key=lambda g: float(g[0]), reverse=True)
                if has_extras:
                    chosen = dedup_matched[:limit]
                    sim_basis = "round_forecast_ensemble"
                    wave_match = "base_counts"
                elif len(dedup_matched) == 1:
                    chosen = [dedup_matched[0]]
                    sim_basis = "exact_wave"
                    wave_match = "enemy_counts"
                else:
                    count_matched = []
            if not chosen:
                matched = [
                    g for g in raw_groups if ek and any(str(a.get("enemy") or "") == ek for a in g[1])
                ]
                if matched:
                    dedup_m: dict[Any, tuple[float, list[dict[str, Any]], bool]] = {}
                    for g in matched:
                        sig = _wave_group_actions_signature(g[1])
                        prev = dedup_m.get(sig)
                        if prev is None or float(g[0]) > float(prev[0]):
                            dedup_m[sig] = g
                    sim_basis = "round_forecast_ensemble" if has_extras else "exact_wave"
                    wave_match = "primary_key"
                    chosen = sorted(dedup_m.values(), key=lambda g: float(g[0]), reverse=True)[:limit]
                else:
                    sim_basis = "round_forecast_ensemble"
                    wave_match = "round_ensemble"
                    chosen = sorted(raw_groups, key=lambda g: float(g[0]), reverse=True)[:limit]

        # 只有按敌人数量或真实首领 ID 唯一确定的波次才有“随机种子意义上的通关概率”
        effective_seeds = (
            requested_seeds
            if (wave_match in ("enemy_counts", "boss_id") and len(chosen) == 1)
            else 1
        )
        assumptions: list[str] = []
        if wave_match == "boss_id":
            if getattr(waves, "difficulty_mode", "") == "mode_multi_abyss":
                assumptions.append("已匹配本局真实首领，联机首领为多人共享血池，此处按单席输出份额推演")
            if boss_extra_mobs:
                assumptions.append("已将报文中的首领波动态小怪按估算时间轴纳入推演")
        elif wave_match != "enemy_counts":
            if wave_match == "base_counts":
                if extra_wave:
                    assumptions.append("已按基础波次匹配并将悬赏追加敌人按官方窗口估算纳入推演")
                else:
                    assumptions.append("已按敌人种类和数量匹配基础波次，追加敌人按估算处理")
            elif has_extras:
                assumptions.append("本轮有追加敌人，已将可识别的追加敌人按估算时间轴纳入推演")
            elif normalized_wave:
                assumptions.append("实机波次数量与静态波次表未能唯一定位，已回退到主力敌人键或回合加权估算")
            elif ek:
                assumptions.append("未拿到完整真实波次，按主力敌人键匹配候选波次估算")
            else:
                assumptions.append("当前回合真实波次未知，按本回合候选波次加权估算")
            if wave_match == "primary_key" and len(chosen) > 1:
                assumptions.append(f"主力敌人键命中 {len(chosen)} 组候选波次，按权重加权估算")
        if requested_seeds > 1 and effective_seeds == 1:
            assumptions.append("未获得可唯一定位的真实波次，通关概率仅用单种子估算")
        wave_outcomes: list[WaveOutcome] = []
        sim_records: list[tuple[float, tuple[EnemySpawn, ...], Any, CombatResult, bool]] = []
        base_map: MapData = env.map_data
        leak_acc = 0.0
        death_acc = 0.0
        win_acc = 0.0
        hp_loss_acc = 0.0
        kill_ratio_acc = 0.0
        cleared_samples = 0
        total_samples = 0
        leak_by_enemy_acc: dict[str, float] = {}
        leak_seen_acc: dict[str, float] = {}
        enemy_names: dict[str, str] = {}
        death_by_slot_acc = [0.0] * len(placed)
        death_seen_by_slot_acc = [0.0] * len(placed)
        skill_casts_acc = [0.0] * len(placed)
        kill_witness_acc = [0.0] * len(placed)
        freeze_witness_acc = [0.0] * len(placed)
        stun_witness_acc = [0.0] * len(placed)
        elem_burst_acc = [0.0] * len(placed)
        ally_deploy_acc = [0.0] * len(placed)

        for idx, (weight, acts, is_boss_round) in enumerate(chosen):
            if live_eff_ids or buff_override is not None:
                try:
                    spawns, preview = waves._build_wave(
                        r,
                        acts,
                        is_boss_round,
                        1.0,
                        live_enemy_effect_ids=live_eff_ids or None,
                        round_buff_override=buff_override,
                    )
                except TypeError:
                    spawns, preview = waves._build_wave(r, acts, is_boss_round, 1.0)
            else:
                spawns, preview = waves._build_wave(r, acts, is_boss_round, 1.0)
            extra_to_inject = extra_wave
            if boss_extra_mobs:
                extra_to_inject = tuple([*(extra_wave or ()), *boss_extra_mobs])
            if extra_to_inject:
                spawns = _append_synthesized_spawns(
                    waves,
                    spawns,
                    extra_to_inject,
                    r,
                    is_boss_round,
                    live_enemy_effect_ids=live_eff_ids or None,
                    round_buff_override=buff_override,
                )
            wave_map = base_map.for_wave(spawns)
            for spawn in spawns:
                enemy_names[spawn.enemy.key] = spawn.enemy.name
            runs: list[CombatResult] = []
            for sample_idx in range(effective_seeds):
                wave_ckw = dict(ckw)
                wave_ckw["rng_seed"] = 2026 + r * 37 + idx * 13 + sample_idx * 1009
                runs.append(simulate_wave_combat(wave_map, placed, spawns, dt=0.5, **wave_ckw))
            first = runs[0]
            seed_cleared = sum(1 for res in runs if _combat_result_cleared(res))
            clear_rate = seed_cleared / max(1, len(runs))
            e_key, e_name = _primary_wave_enemy(spawns, ek)
            wave_outcomes.append(
                WaveOutcome(
                    enemy_key=e_key,
                    enemy_name=e_name,
                    leaks=int(first.leaks),
                    hp_damage=int(first.hp_damage),
                    killed=int(first.killed),
                    total_enemies=int(first.total_enemies),
                    flying_leaks=int(first.flying_leaks),
                    boss_hp_remaining=float(first.boss_hp_remaining),
                    duration_sec=float(first.duration_sec),
                    operator_deaths=int(getattr(first, "operator_deaths", 0)),
                    samples=len(runs),
                    clear_rate=clear_rate,
                )
            )
            eff_weight = max(1e-4, float(weight))
            n_runs = max(1, len(runs))
            for res in runs:
                for enemy_key, leak_count in getattr(res, "leak_witness", ()) or ():
                    if leak_count <= 0:
                        continue
                    leak_by_enemy_acc[enemy_key] = (
                        leak_by_enemy_acc.get(enemy_key, 0.0) + eff_weight * float(leak_count) / n_runs
                    )
                    leak_seen_acc[enemy_key] = (
                        leak_seen_acc.get(enemy_key, 0.0) + eff_weight / n_runs
                    )
                witness = getattr(res, "unit_death_witness", ()) or ()
                for slot_idx, count in enumerate(witness[: len(placed)]):
                    if count <= 0:
                        continue
                    death_by_slot_acc[slot_idx] += eff_weight * float(count) / n_runs
                    death_seen_by_slot_acc[slot_idx] += eff_weight / n_runs
                for attr_name, acc_buf in (
                    ("unit_skill_casts", skill_casts_acc),
                    ("unit_kill_witness", kill_witness_acc),
                    ("unit_freeze_witness", freeze_witness_acc),
                    ("unit_stun_witness", stun_witness_acc),
                    ("unit_elem_burst_witness", elem_burst_acc),
                    ("unit_ally_deploy_witness", ally_deploy_acc),
                ):
                    vec = getattr(res, attr_name, ()) or ()
                    for slot_idx, val in enumerate(vec[: len(placed)]):
                        if val > 0:
                            acc_buf[slot_idx] += eff_weight * float(val) / n_runs
            leak_acc += eff_weight * sum(float(res.leaks) for res in runs) / n_runs
            death_acc += eff_weight * sum(float(getattr(res, "operator_deaths", 0)) for res in runs) / n_runs
            win_acc += eff_weight * clear_rate
            hp_loss_acc += eff_weight * sum(
                float(cap_round_hp_damage(r, int(res.hp_damage), is_boss_round=is_boss_round))
                for res in runs
            ) / n_runs
            kill_ratio_acc += eff_weight * sum(
                float(res.killed) / max(1, int(res.total_enemies)) for res in runs
            ) / n_runs
            sim_records.append((eff_weight, spawns, preview, first, bool(is_boss_round)))
            cleared_samples += seed_cleared
            total_samples += n_runs

        total_w = sum(rec[0] for rec in sim_records) or 1.0
        win_prob = _clamp(win_acc / total_w, 0.0, 1.0)
        expected_hp_loss = max(0.0, hp_loss_acc / total_w)
        expected_leaks = max(0.0, leak_acc / total_w)
        expected_operator_deaths = max(0.0, death_acc / total_w)
        projected_hp_after = max(0.0, cur_hp - expected_hp_loss)
        avg_kill_ratio = _clamp(kill_ratio_acc / total_w, 0.0, 1.0)
        win_ci = (
            _wilson_interval_95(cleared_samples, total_samples)
            if wave_match in ("enemy_counts", "boss_id") and effective_seeds > 1 and total_samples > 0
            else None
        )
        leak_stats = [
            EnemyLeakStat(
                enemy_key=enemy_key,
                enemy_name=enemy_names.get(enemy_key, enemy_key),
                expected_leaks=acc / total_w,
                leak_rate=leak_seen_acc.get(enemy_key, 0.0) / total_w,
            )
            for enemy_key, acc in leak_by_enemy_acc.items()
            if acc > 0.0
        ]
        leak_stats.sort(key=lambda item: (-item.expected_leaks, -item.leak_rate, item.enemy_key))
        top_leaks = tuple(leak_stats[:5])
        risk_stats: list[OperatorDeathStat] = []
        for slot_idx in range(min(len(placed), len(death_by_slot_acc))):
            expected_deaths = death_by_slot_acc[slot_idx] / total_w
            death_rate = death_seen_by_slot_acc[slot_idx] / total_w
            if expected_deaths <= 0.0 and death_rate <= 0.0:
                continue
            risk_stats.append(OperatorDeathStat(
                slot=slot_idx,
                name=placed[slot_idx].unit.name,
                expected_deaths=expected_deaths,
                death_rate=death_rate,
            ))
        risk_stats.sort(key=lambda item: (-item.expected_deaths, -item.death_rate, item.slot))
        operator_risks = tuple(risk_stats[:5])

        # 战力评分 [0, 100]
        if not placed:
            combat_power_score = 0.0
        else:
            power_sum = sum(max(0.4, float(p.unit.priority_score)) for p in placed)
            round_target = 2.0 + r * 2.2
            roster_ratio = _clamp(power_sum / round_target, 0.0, 1.0)
            combat_power_score = _clamp(
                100.0 * (0.45 * win_prob + 0.30 * avg_kill_ratio + 0.25 * roster_ratio),
                0.0,
                100.0,
            )

        # 本局通关预测概率 [0, 1]
        hp_after_ratio = _clamp(projected_hp_after / cur_max_hp, 0.0, 1.0)
        round_prog = _clamp(r / 15.0, 0.0, 1.0)
        deploy_fill = _clamp(len(placed) / max(1.0, min(8.0, 2.0 + r * 0.45)), 0.0, 1.0)
        elite_cnt = sum(1 for p in placed if p.unit.elite)
        elite_fill = _clamp(elite_cnt / max(1.0, min(6.0, 1.0 + r * 0.35)), 0.0, 1.0)
        lineup_strength = 0.55 * deploy_fill + 0.45 * elite_fill

        if cur_hp <= 0.0 or (r >= 15 and projected_hp_after <= 0.0):
            projected_clear_prob = 0.0
        elif projected_hp_after <= 0.0:
            projected_clear_prob = _clamp(0.05 * win_prob, 0.0, 0.10)
        else:
            raw_clear = (
                0.45 * win_prob
                + 0.28 * hp_after_ratio
                + 0.17 * lineup_strength
                + 0.10 * round_prog
            )
            if hp_after_ratio < 0.45:
                raw_clear *= 0.40 + 0.60 * (hp_after_ratio / 0.45)
            if not placed:
                raw_clear = min(raw_clear, 0.25 * hp_after_ratio)
            projected_clear_prob = _clamp(raw_clear, 0.0, 1.0)

        # 威胁分析（严格依据 CombatResult 实测字段与 EnemySpawn.gate）
        key_threats = self._analyze_threats(
            r=r,
            placed=placed,
            sim_records=sim_records,
            win_prob=win_prob,
            expected_hp_loss=expected_hp_loss,
            cur_hp=cur_hp,
        )

        pred = BattlePrediction(
            round_num=r,
            win_prob=round(win_prob, 4),
            expected_hp_loss=round(expected_hp_loss, 2),
            projected_hp_after=round(projected_hp_after, 2),
            projected_clear_prob=round(projected_clear_prob, 4),
            combat_power_score=round(combat_power_score, 2),
            key_threats=key_threats,
            wave_outcomes=wave_outcomes,
            sim_basis=sim_basis,
            expected_leaks=round(expected_leaks, 4),
            expected_operator_deaths=round(expected_operator_deaths, 4),
            wave_match=wave_match,
            seed_count=int(effective_seeds),
            win_prob_ci_low=round(win_ci[0], 4) if win_ci is not None else None,
            win_prob_ci_high=round(win_ci[1], 4) if win_ci is not None else None,
            assumptions=tuple(assumptions),
            top_leaks=top_leaks,
            operator_risks=operator_risks,
            avg_unit_skill_casts=tuple(round(v / total_w, 4) for v in skill_casts_acc),
            avg_unit_kill_witness=tuple(round(v / total_w, 4) for v in kill_witness_acc),
            avg_unit_freeze_witness=tuple(round(v / total_w, 4) for v in freeze_witness_acc),
            avg_unit_stun_witness=tuple(round(v / total_w, 4) for v in stun_witness_acc),
            avg_unit_elem_burst_witness=tuple(round(v / total_w, 4) for v in elem_burst_acc),
            avg_unit_ally_deploy_witness=tuple(round(v / total_w, 4) for v in ally_deploy_acc),
        )
        with self._lock:
            self._pred_cache[fp] = pred
            if len(self._pred_cache) > self._cache_size:
                self._pred_cache.popitem(last=False)
        return pred

    @staticmethod
    def _analyze_threats(
        *,
        r: int,
        placed: tuple[PlacedUnit, ...],
        sim_records: Sequence[tuple[float, tuple[EnemySpawn, ...], Any, CombatResult, bool]],
        win_prob: float,
        expected_hp_loss: float,
        cur_hp: float,
    ) -> list[ThreatItem]:
        threats: list[ThreatItem] = []
        anti_air_cnt = sum(1 for p in placed if p.unit.anti_air and not p.unit.is_healer)

        max_fly_leaks = max((res.flying_leaks for _, _, _, res, _ in sim_records), default=0)
        any_flying_wave = any(getattr(pv, "has_flying", False) for _, _, pv, _, _ in sim_records)
        flying_spawns = [sp for _, sps, _, res, _ in sim_records if res.flying_leaks > 0 or any(s.enemy.flying for s in sps) for sp in sps]

        if max_fly_leaks > 0 or (any_flying_wave and anti_air_cnt == 0):
            fly_lane = _infer_dominant_lane(flying_spawns, flying_only=True)
            sev = "high" if (max_fly_leaks > 0 or anti_air_cnt == 0) else "medium"
            msg = (
                f"第 {r} 波含飞行怪，当前对空火力不足（预计漏飞 {max_fly_leaks}）"
                if max_fly_leaks > 0
                else f"第 {r} 波含飞行怪，当前缺少对空高台干员"
            )
            threats.append(ThreatItem(code="flying_uncovered", severity=sev, message=msg, lane=fly_lane))

        boss_recs = [
            (sps, res) for _, sps, _, res, _ in sim_records
            if res.boss_total > 0 and (res.boss_leaks > 0 or res.boss_hp_remaining > 0.0)
        ]
        if boss_recs:
            max_boss_leaks = max(res.boss_leaks for _, res in boss_recs)
            avg_boss_rem = sum(res.boss_hp_remaining for _, res in boss_recs) / len(boss_recs)
            avg_boss_tot = sum(max(1.0, res.boss_hp_total) for _, res in boss_recs) / len(boss_recs)
            boss_sps = [sp for sps, _ in boss_recs for sp in sps]
            b_lane = _infer_dominant_lane(boss_sps, boss_only=True) or "both"
            sev = "high" if (max_boss_leaks > 0 or avg_boss_rem > 0.35 * avg_boss_tot) else "medium"
            msg = f"第 {r} 波首领未击破（残余血量约 {int(round(avg_boss_rem))}），前排承压或输出不足"
            threats.append(ThreatItem(code="boss_frontline", severity=sev, message=msg, lane=b_lane))

        leak_recs = [(sps, res) for _, sps, _, res, _ in sim_records if res.leaks > 0]
        if leak_recs:
            avg_leaks = sum(res.leaks for _, res in leak_recs) / len(leak_recs)
            leak_sps = [sp for sps, _ in leak_recs for sp in sps]
            l_lane = _infer_dominant_lane(leak_sps)
            sev = "high" if (expected_hp_loss >= max(5.0, cur_hp * 0.35) or win_prob < 0.5) else "medium"
            lane_txt = _lane_label(l_lane)
            msg = f"{lane_txt}路防线存在漏怪风险（预计漏怪 {avg_leaks:.1f}，扣血 {expected_hp_loss:.1f}）"
            threats.append(ThreatItem(code="lane_leak_pressure", severity=sev, message=msg, lane=l_lane))

        max_ranged_deaths = max((res.ranged_deaths for _, _, _, res, _ in sim_records), default=0)
        if max_ranged_deaths > 0:
            sev = "high" if max_ranged_deaths >= 2 else "medium"
            msg = f"预计 {max_ranged_deaths} 名高台/远程干员阵亡，建议后撤或前排掩护"
            threats.append(ThreatItem(code="ranged_exposed", severity=sev, message=msg, lane=""))

        max_ot = max((res.overtime_damage for _, _, _, res, _ in sim_records), default=0)
        r_limit = round_time_limit(r) or 120.0
        near_limit = any(
            (not is_boss_r) and res.leaks > 0 and res.duration_sec >= r_limit - 1.0
            for _, _, _, res, is_boss_r in sim_records
        )
        if max_ot > 0 or near_limit:
            sev = "medium" if max_ot > 0 else "low"
            msg = (
                f"领袖战超时压力（预计超时扣血 {max_ot}），需补充爆发输出"
                if max_ot > 0
                else "输出节奏偏慢，接近回合时限"
            )
            threats.append(ThreatItem(code="overtime_risk", severity=sev, message=msg, lane=""))

        return threats

    # ------------------------------------------------------------------
    # 2. 玩家手操辅助建议（HandPlayAdvice）
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_owner_view(owner_or_snapshot: Any, brain: Any, live_state: Any) -> dict[str, Any]:
        """从 StrongholdAgentController 实例或字典快照中无副作用抽取只读视图。"""
        if isinstance(owner_or_snapshot, Mapping):
            snap = owner_or_snapshot
            match = snap.get("match") if isinstance(snap.get("match"), Mapping) else snap
            ocr = snap.get("ocr") if isinstance(snap.get("ocr"), Mapping) else snap
            board_cells = (snap.get("board") or {}).get("cells", []) if isinstance(snap.get("board"), Mapping) else (snap.get("board_cells") or [])
            board_records: dict[tuple[int, int], str] = {}
            board_meta: dict[tuple[int, int], dict[str, Any]] = {}
            occupied_cells: set[tuple[int, int]] = set()
            summon_cells: dict[tuple[int, int], str] = {}
            for c in board_cells:
                if not isinstance(c, Mapping):
                    continue
                col, row = int(c.get("col", 0)), int(c.get("row", 0))
                cell = (col, row)
                if c.get("summon"):
                    summon_cells[cell] = str(c.get("name") or "召唤物")
                    occupied_cells.add(cell)
                    continue
                nm = str(c.get("name") or "").strip()
                if nm:
                    board_records[cell] = nm
                    board_meta[cell] = {
                        "name": nm,
                        "elite": bool(c.get("elite", False)),
                        "facing": _normalize_facing(c.get("facing", "right")),
                        "equips": list(c.get("equips") or ()),
                        "uncertain": bool(c.get("uncertain", False)),
                    }
                    occupied_cells.add(cell)
                elif c.get("occupied"):
                    occupied_cells.add(cell)

            bench_slots: list[tuple[int, str]] = []
            bench_meta: dict[int, dict[str, Any]] = {}
            bench_occ: set[int] = set()
            bench_summons: dict[int, dict[str, Any]] = {}
            for b in snap.get("bench_slots") or ():
                if not isinstance(b, Mapping):
                    continue
                sl = int(b.get("slot", 0))
                if b.get("is_summon"):
                    bench_summons[sl] = dict(b)
                    continue
                nm = str(b.get("name") or "").strip()
                if b.get("occupied", bool(nm)):
                    bench_occ.add(sl)
                    if nm:
                        bench_slots.append((sl, nm))
                        bench_meta[sl] = {
                            "name": nm,
                            "elite": bool(b.get("elite", False)),
                            "equips": list(b.get("equips") or ()),
                            "uncertain": bool(b.get("uncertain", False)),
                        }

            equip_cache: dict[int, Any] = {}
            equip_status: dict[int, str] = {}
            equip_occ: set[int] = set()
            for eq in snap.get("equip_slots") or ():
                if not isinstance(eq, Mapping):
                    continue
                sl = int(eq.get("slot", 0))
                nm = str(eq.get("name") or "").strip()
                if eq.get("occupied", bool(nm)):
                    equip_occ.add(sl)
                    if nm:
                        equip_cache[sl] = type(
                            "_EqReading",
                            (),
                            {
                                "slot": sl,
                                "kind": "equipment",
                                "name": nm,
                                "elite": bool(eq.get("elite", False)),
                            },
                        )()
                        equip_status[sl] = str(eq.get("inspect_status") or "confirmed")

            snap_effs, snap_sum = BattleAdvisor._extract_enemy_effects_from_source(snap)
            if not snap_effs or snap_sum is None:
                st_effs, st_sum = BattleAdvisor._extract_enemy_effects_from_source(live_state)
                if not snap_effs:
                    snap_effs = st_effs
                if snap_sum is None:
                    snap_sum = st_sum
            return {
                "map_id": str(match.get("map_id") or getattr(brain.env.map_data, "map_id", "") or ""),
                "strategy_id": str(match.get("strategy_id") or getattr(brain.env, "strategy_id", "") or ""),
                "banned_core": set(match.get("banned_core") or ()),
                "banned_add": set(match.get("banned_add") or ()),
                "layers": dict(match.get("layers") or ocr.get("covenant_layers") or {}),
                "board_unit_records": board_records,
                "board_unit_meta": board_meta,
                "occupied_board_cells": occupied_cells,
                "summon_board_cells": summon_cells,
                "live_bench_slots": bench_slots,
                "live_bench_meta": bench_meta,
                "live_bench_summon_slots": bench_summons,
                "bench_occ": bench_occ,
                "equip_occ": equip_occ,
                "equip_cache": equip_cache,
                "equip_status": equip_status,
                "equip_readings": (),
                "confirmed_occluded_equip_slots": set(),
                "occluded_equip_probe_slots": set(),
                "locked_fields": set(),
                "auto_equip": bool(snap.get("auto_equip", True)),
                "enemy_effects": snap_effs,
                "enemy_buff_summary": snap_sum,
            }

        # StrongholdAgentController / 任意只读对象
        owner = owner_or_snapshot
        auto_equip = True
        if owner is not None and hasattr(owner, "read_manual_control"):
            try:
                auto_equip = bool(owner.read_manual_control().get("auto_equip", True))
            except Exception:
                auto_equip = True
        locked_fields = set(getattr(brain, "_override_locked_fields", ()) or ())
        if owner is not None:
            locked_fields |= set(getattr(owner, "_override_locked_fields", ()) or ())
        owner_effs, owner_sum = BattleAdvisor._extract_enemy_effects_from_source(owner)
        if not owner_effs or owner_sum is None:
            st_effs, st_sum = BattleAdvisor._extract_enemy_effects_from_source(live_state)
            if not owner_effs:
                owner_effs = st_effs
            if owner_sum is None:
                owner_sum = st_sum
        return {
            "map_id": str(getattr(owner, "match_map_id", None) or getattr(brain.env.map_data, "map_id", "") or ""),
            "strategy_id": str(getattr(owner, "match_strategy_id", None) or getattr(brain.env, "strategy_id", "") or ""),
            "banned_core": set(getattr(owner, "match_banned_core", ()) or ()),
            "banned_add": set(getattr(owner, "match_banned_add", ()) or ()),
            "layers": dict(getattr(owner, "match_layers", {}) or {}),
            "board_unit_records": dict(getattr(owner, "board_unit_records", {}) or {}),
            "board_unit_meta": dict(getattr(owner, "board_unit_meta", {}) or {}),
            "occupied_board_cells": set(getattr(owner, "occupied_board_cells", ()) or ()),
            "summon_board_cells": dict(getattr(owner, "summon_board_cells", {}) or {}),
            "live_bench_slots": list(getattr(owner, "live_bench_slots", ()) or ()),
            "live_bench_meta": dict(getattr(owner, "live_bench_meta", {}) or {}),
            "live_bench_summon_slots": dict(getattr(owner, "live_bench_summon_slots", {}) or {}),
            "bench_occ": set(getattr(owner, "_last_detected_bench_occ", ()) or ()),
            "equip_occ": set(getattr(owner, "_last_detected_equip_occ", ()) or ()),
            "equip_cache": dict(getattr(owner, "_inspected_equip_cache", {}) or {}),
            "equip_status": dict(getattr(owner, "_equip_inspect_status", {}) or {}),
            "equip_readings": tuple(getattr(owner, "_last_equip_readings", ()) or ()),
            "confirmed_occluded_equip_slots": set(getattr(owner, "_confirmed_occluded_equip_slots", ()) or ()),
            "occluded_equip_probe_slots": set(getattr(owner, "_occluded_equip_probe_slots", ()) or ()),
            "locked_fields": locked_fields,
            "auto_equip": auto_equip,
            "enemy_effects": owner_effs,
            "enemy_buff_summary": owner_sum,
        }

    @staticmethod
    def _ensure_live_state(brain: Any, live_state: Any) -> Any:
        if live_state is not None:
            return live_state
        from .vision import LiveScreenState, ShopSlotReading

        env = brain.env
        raw_hp = getattr(env, "hp", None)
        if raw_hp is None or isinstance(raw_hp, bool):
            hp_val = 25
        elif isinstance(raw_hp, float) and not math.isfinite(raw_hp):
            hp_val = 25
        else:
            hp_val = max(0, int(raw_hp))
        shop_cards = {}
        for s, c in enumerate(getattr(env, "shop", ()) or ()):
            if c.name:
                shop_cards[s] = ShopSlotReading(
                    slot=s,
                    name=c.name,
                    kind=c.kind,
                    bought=bool(c.bought),
                    price=int(c.price),
                    confidence=1.0,
                )
        return LiveScreenState(
            width=1280,
            height=720,
            is_rest_phase=True,
            shop_expanded=True,
            in_promo_pick=bool(getattr(env, "in_promo_shop", False)),
            round_num=int(getattr(env, "round_num", 1) or 1),
            money=int(getattr(env, "money", 0) or 0),
            level=int(getattr(env, "level", 1) or 1),
            upgrade_cost=int(getattr(env, "upgrade_cost", 5) or 0),
            refresh_cost=int(getattr(env, "refresh_cost", 1) or 0),
            free_refreshes=int(getattr(env, "free_refreshes", 0) or 0),
            frozen=bool(getattr(env, "frozen", False)),
            hp=hp_val,
            remaining_deploy=max(0, int(getattr(env, "deploy_cap", 8)) - len(getattr(env, "board", ()))),
            shop_cards=shop_cards,
        )

    @staticmethod
    def _diff_placements(
        current_records: Mapping[tuple[int, int], str],
        current_meta: Mapping[tuple[int, int], Mapping[str, Any]],
        bench_slots: Sequence[tuple[int, str]],
        planned: Sequence[PlacedUnit],
    ) -> tuple[list[dict[str, Any]], list[tuple[PlacedUnit, BoardArrow]]]:
        """对比当前实机棋盘与推荐摆位，生成 recommended_placements 与调位/部署箭头。"""
        # 建立旧棋盘占位映射（支持同名多张）
        old_cells_by_name: dict[str, list[tuple[int, int, str]]] = {}
        for cell, nm in sorted(current_records.items()):
            f_old = _normalize_facing((current_meta.get(cell) or {}).get("facing", "right"))
            old_cells_by_name.setdefault(nm, []).append((cell[0], cell[1], f_old))

        bench_by_name: dict[str, list[int]] = {}
        for slot, nm in bench_slots:
            bench_by_name.setdefault(nm, []).append(int(slot))

        exact_matched: set[int] = set()
        used_old_cells: set[tuple[int, int]] = set()
        for idx, pu in enumerate(planned):
            cell = (pu.col, pu.row)
            if current_records.get(cell) == pu.unit.name:
                exact_matched.add(idx)
                used_old_cells.add(cell)

        # 移除已被原地匹配占用的旧格
        remaining_old_by_name: dict[str, list[tuple[int, int, str]]] = {}
        for nm, lst in old_cells_by_name.items():
            rem = [entry for entry in lst if (entry[0], entry[1]) not in used_old_cells]
            if rem:
                remaining_old_by_name[nm] = rem

        rec_list: list[dict[str, Any]] = []
        move_arrows: list[tuple[PlacedUnit, BoardArrow]] = []
        for idx, pu in enumerate(planned):
            nm = pu.unit.name
            cell = (pu.col, pu.row)
            if idx in exact_matched:
                old_f = _normalize_facing((current_meta.get(cell) or {}).get("facing", "right"))
                facing_changed = (pu.facing != old_f)
                rec_list.append(
                    {
                        "name": nm,
                        "col": int(pu.col),
                        "row": int(pu.row),
                        "facing": pu.facing,
                        "is_move": bool(facing_changed),
                    }
                )
                if facing_changed:
                    move_arrows.append(
                        (
                            pu,
                            BoardArrow(
                                from_kind="board",
                                from_cell=cell,
                                to_cell=cell,
                                facing=pu.facing,
                            ),
                        )
                    )
                continue

            old_cands = remaining_old_by_name.get(nm)
            if old_cands:
                ox, oy, _ = old_cands.pop(0)
                rec_list.append(
                    {
                        "name": nm,
                        "col": int(pu.col),
                        "row": int(pu.row),
                        "facing": pu.facing,
                        "is_move": True,
                    }
                )
                move_arrows.append(
                    (
                        pu,
                        BoardArrow(
                            from_kind="board",
                            from_cell=(ox, oy),
                            to_cell=cell,
                            facing=pu.facing,
                        ),
                    )
                )
                continue

            b_cands = bench_by_name.get(nm)
            b_slot = b_cands.pop(0) if b_cands else None
            rec_list.append(
                {
                    "name": nm,
                    "col": int(pu.col),
                    "row": int(pu.row),
                    "facing": pu.facing,
                    "is_move": True,
                }
            )
            move_arrows.append(
                (
                    pu,
                    BoardArrow(
                        from_kind="bench",
                        from_slot=b_slot,
                        to_cell=cell,
                        facing=pu.facing,
                    ),
                )
            )
        return rec_list, move_arrows

    def _advise_reference(self, active, view, st, rnd, blocked, rejected_equips):
        try:
            reference = self._reference_preview(active)
            if reference is None:
                return HandPlayAdvice(rnd, self.REFERENCE_NAME, [], [],
                                      notice="未安装啊噗噜派 0.6。含模型完整版提供战斗建议。")
            return self._advise_alphaark(reference, view, st, rnd, self.REFERENCE_NAME,
                                         blocked=blocked, rejected_equips=rejected_equips)
        except Exception:
            return HandPlayAdvice(rnd, self.REFERENCE_NAME, [], [],
                                  notice="啊噗噜派 0.6 暂时无法给出建议，等待下一次局面更新。")

    def advise_hand_play(
        self,
        brain: Any,
        owner_or_snapshot: Any,
        live_state: Any,
        *,
        locked_board: dict[tuple[int, int], str] | None = None,
        blocked=(),
        rejected_equips=(),
        submit=None,
    ) -> HandPlayAdvice | None:
        """
        为玩家手操提供 Top-3 可执行动作建议与棋盘落位指引。
        保证对传入的 brain / owner_or_snapshot / live_state 严格只读、零副作用。
        """
        st = self._ensure_live_state(brain, live_state)
        view = self._extract_owner_view(owner_or_snapshot, brain, st)
        eff_locked = dict(locked_board) if locked_board is not None else dict(view["board_unit_records"])
        rnd = 15 if getattr(st, "is_question_round", False) else int(getattr(st, "round_num", None) or getattr(brain.env, "round_num", 1) or 1)
        rnd = max(1, min(15, rnd))
        engine_name = str(getattr(brain, "active_engine_name", type(brain).__name__))

        if self._use_reference:
            if submit is not None and getattr(brain, "variant", None) != self.REFERENCE_ID:
                # Copy only plain constraint/HUD data. The worker never receives the
                # live controller, policy, executor, or a mutable match environment.
                active = SimpleNamespace(**{k: getattr(brain, k) for k in self._PREVIEW_FIELDS
                                             if hasattr(brain, k)})
                env = brain.env
                fields = ("level", "money", "hp", "upgrade_cost", "frozen", "layers", "strategy_id", "deploy_cap")
                view["match_env"] = SimpleNamespace(
                    map_data=SimpleNamespace(map_id=getattr(getattr(env, "map_data", None), "map_id", "")),
                    **{k: getattr(env, k) for k in fields if hasattr(env, k)})
                args = deepcopy((active, view, st, rnd, blocked, rejected_equips))
                submit(partial(self._advise_reference, *args))
                return None
            view["match_env"] = brain.env
            return self._advise_reference(brain, view, st, rnd, blocked, rejected_equips)
        if getattr(brain, "is_alphaark", False):
            return self._advise_alphaark(brain, view, st, rnd, engine_name,
                                         blocked=blocked, rejected_equips=rejected_equips)

        # 情况 A & 情况 C：先通过 fork_for_preview() 取得隔离预览副本
        preview_brain = brain.fork_for_preview()
        self._sync_preview_brain(preview_brain, view, st)

        if getattr(preview_brain, "session", None) is not None and getattr(preview_brain, "pivot_mode", None) is None:
            return self._advise_onnx(preview_brain, view, st, eff_locked, rnd, engine_name)
        return self._advise_rule_or_fallback(preview_brain, view, st, eff_locked, rnd, engine_name)

    def _sync_preview_brain(self, preview_brain: Any, view: Mapping[str, Any], st: Any) -> None:
        if view["strategy_id"] and hasattr(preview_brain, "set_strategy"):
            preview_brain.set_strategy(view["strategy_id"])
        if view["map_id"] and hasattr(preview_brain, "set_map"):
            preview_brain.set_map(view["map_id"])
        if (view["banned_core"] or view["banned_add"]) and hasattr(preview_brain, "set_banned_covenants"):
            preview_brain.set_banned_covenants(view["banned_core"], view["banned_add"])
        if view["layers"] and "layers" not in getattr(preview_brain, "_override_locked_fields", ()):
            for cov, val in view["layers"].items():
                if cov in preview_brain.env.catalog.cov_index:
                    preview_brain.env.layers[cov] = max(0, int(val))
        if hasattr(preview_brain, "sync_live_state"):
            preview_brain.sync_live_state(
                st,
                map_id=view["map_id"] or None,
                banned_core=view["banned_core"] or None,
                banned_add=view["banned_add"] or None,
            )
        if view["board_unit_records"] and hasattr(preview_brain, "reconcile_shadow_board_from_live"):
            preview_brain.reconcile_shadow_board_from_live(
                view["board_unit_records"],
                view["board_unit_meta"],
            )
        # 确保 bench 同步至预览副本（若用户未 lock bench 且 live_bench_slots 非空）
        if view["live_bench_slots"] and "bench" not in getattr(preview_brain, "_override_locked_fields", ()):
            new_bench: list[UnitInst] = []
            for slot, nm in view["live_bench_slots"]:
                spec = preview_brain.env.catalog.operators.get(nm)
                if spec is None:
                    continue
                meta = view["live_bench_meta"].get(slot) or {}
                elite = bool(meta.get("elite", False))
                eqs: list[EquipInst] = []
                for raw_eq in meta.get("equips") or ():
                    eq_obj = preview_brain._parse_equip_item(raw_eq)
                    if eq_obj is not None and len(eqs) < MAX_EQUIPS_PER_UNIT:
                        eqs.append(eq_obj)
                new_bench.append(UnitInst(spec=spec, elite=elite, equips=eqs))
                if len(new_bench) >= BENCH_CAPACITY:
                    break
            if new_bench:
                preview_brain.env.bench = new_bench

    # ------------------------------------------------------------------
    # 情况 A：ONNX 模型直出 Top-3 logits + 棋盘摆位推演
    # ------------------------------------------------------------------

    def _advise_onnx(
        self,
        preview_brain: Any,
        view: Mapping[str, Any],
        st: Any,
        locked_board: dict[tuple[int, int], str],
        rnd: int,
        engine_name: str,
    ) -> HandPlayAdvice:
        mask = preview_brain._apply_avoid_mask(preview_brain.env.action_mask())
        num_actions = int(getattr(preview_brain, "model_num_actions", len(mask)))
        if mask.shape[0] > num_actions:
            mask = mask[:num_actions]
        elif mask.shape[0] < num_actions:
            mask = np.pad(mask, (0, num_actions - mask.shape[0]), constant_values=False)
        if not mask.any() and ACT_END_BALANCED < mask.shape[0]:
            mask[ACT_END_BALANCED] = True

        obs = preview_brain._build_model_obs()
        try:
            logits, value = preview_brain.session.run(
                None,
                {
                    "obs": obs[None, :],
                    "action_mask": mask[None, :].astype(np.bool_),
                },
            )
            scores_arr = np.asarray(logits)[0]
            if not np.isfinite(scores_arr[mask]).any():
                raise ValueError("ONNX 输出全非有限数值")
        except Exception:
            preview_brain.session = None
            return self._advise_rule_or_fallback(preview_brain, view, st, locked_board, rnd, engine_name)

        legal = [int(a) for a in np.flatnonzero(mask)]
        legal.sort(key=lambda a: float(scores_arr[a]), reverse=True)
        legal_scores = [float(scores_arr[a]) for a in legal]
        probs = _softmax(legal_scores)
        prob_map = {act: prob for act, prob in zip(legal, probs)}

        end_scores = [float(scores_arr[a]) for a in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE) if a < len(mask) and bool(mask[a])]
        end_best = max(end_scores) if end_scores else None

        # 计算推荐摆位与战力胜率差分
        rec_placements, move_arrows, win_prob_delta = self._compute_placement_advice(
            preview_brain, view, st, locked_board, rnd
        )

        top_acts = legal[:3]
        advices: list[AdviceAction] = []
        for rank_idx, act in enumerate(top_acts, start=1):
            sc = float(scores_arr[act])
            if rank_idx == 1:
                delta = (sc - float(scores_arr[top_acts[1]])) if len(top_acts) >= 2 else 0.0
            else:
                ref = end_best if end_best is not None else float(scores_arr[legal[-1]])
                delta = sc - ref
            kind, title, arrow = self._describe_env_action(preview_brain, act, st, view)
            wp_delta: float | None = None
            if kind == "end" and move_arrows:
                arrow = move_arrows[0][1]
                wp_delta = win_prob_delta
            advices.append(
                AdviceAction(
                    rank=rank_idx,
                    kind=kind,
                    title=title,
                    confidence=round(float(prob_map.get(act, 1.0 / max(1, len(top_acts)))), 4),
                    score_delta=round(float(delta), 4),
                    reason=f"ONNX 合法动作 Logit 排序 #{rank_idx}（logit={sc:.2f}）",
                    board_arrow=arrow,
                    win_prob_delta=wp_delta,
                )
            )

        # 若棋盘存在高收益调位/部署而前 3 动作中尚无棋盘箭头，在未满 3 条时补充部署建议
        if move_arrows and len(advices) < 3 and not any(a.board_arrow and a.board_arrow.to_cell is not None for a in advices):
            pu, arr = move_arrows[0]
            kind_m = "reposition" if arr.from_kind == "board" else "deploy"
            verb = "移防" if kind_m == "reposition" else "部署"
            advices.append(
                AdviceAction(
                    rank=len(advices) + 1,
                    kind=kind_m,
                    title=f"{verb} {pu.unit.name} -> ({pu.col},{pu.row}) 朝{self._facing_cn(pu.facing)}",
                    confidence=0.25,
                    score_delta=0.0,
                    reason="棋盘战术摆位器推荐落点",
                    board_arrow=arr,
                    win_prob_delta=win_prob_delta,
                )
            )

        return HandPlayAdvice(
            round_num=rnd,
            engine_name=engine_name,
            advices=advices[:3],
            recommended_placements=rec_placements,
        )

    # ------------------------------------------------------------------
    # 情况 B：AlphaArkBrain（严禁 deepcopy / observe / "state" op）
    # ------------------------------------------------------------------

    def _build_alphaark_readonly_seat(
        self,
        brain: Any,
        view: Mapping[str, Any],
        st: Any,
        rnd: int,
    ) -> tuple[Any, dict[str, Any], set[int], str]:
        from .alphaark_policy import BAND, FACING, Seat

        e = view.get("match_env", brain.env)
        catalog = brain.env.catalog
        mid = view["map_id"] or e.map_data.map_id or ""
        mp = catalog.maps.get(mid)
        promo = bool(getattr(st, "in_promo_pick", False))
        level = int(getattr(st, "level", None) or getattr(e, "level", 1) or 1)
        money = int(getattr(st, "money", None) if getattr(st, "money", None) is not None else getattr(e, "money", 0))
        hp = int(getattr(st, "hp", None) if getattr(st, "hp", None) is not None else getattr(e, "hp", 25))
        upgrade = getattr(st, "upgrade_cost", None)
        if upgrade is None:
            upgrade = getattr(e, "upgrade_cost", 999) if level < 6 else 999
        free_ref = int(getattr(st, "free_refreshes", 0) or int(getattr(st, "refresh_cost", 1) == 0))
        frozen = bool(getattr(st, "frozen", False) if getattr(st, "frozen", None) is not None else getattr(e, "frozen", False))
        counts = dict(getattr(brain, "counts", None) or {"steps": 0, "buys": 0, "sells": 0, "refreshes": 0})
        bans = sorted(
            set(getattr(brain, "_match_banned_core", set()) or set())
            | set(getattr(brain, "_match_banned_add", set()) or set())
            | set(view["banned_core"])
            | set(view["banned_add"])
        )
        layers_src = view["layers"] or getattr(e, "layers", {})
        layers = {str(k): int(v) for k, v in layers_src.items() if int(v) > 0}
        links = dict(getattr(brain, "links", None) or {})
        q = dict(
            round=rnd,
            map=mid,
            band=view["strategy_id"] or getattr(e, "strategy_id", "") or BAND,
            hp=hp,
            level=level,
            money=money,
            upgrade=int(upgrade),
            free=free_ref,
            frozen=frozen,
            cap=int(getattr(e, "deploy_cap", 8)),
            bans=bans,
            layers=layers,
            seed=1009 * rnd + int(counts.get("steps", 0)),
            promo=promo,
            board=[],
            bench=[],
            bag=[],
            shop=[],
            froze=bool(getattr(brain, "froze", False)),
            fielded=sorted(getattr(brain, "fielded", ()) or ()),
            benched=sorted(getattr(brain, "benched", ()) or ()),
            linked=sorted(links),
            links=[list(v) for v in sorted(links.items())],
            **counts,
        )
        seat = Seat(q)
        locked = set(view["locked_fields"])
        ops_set = getattr(brain, "ops", frozenset())
        gear_set = getattr(brain, "gear", frozenset())

        def _make_unit_row(name: str, uid: int, meta: Mapping[str, Any]) -> dict[str, Any] | None:
            items = []
            for item in meta.get("equip_items") or meta.get("equips") or ():
                entry = item if isinstance(item, Mapping) else {"name": str(item)}
                eq_nm = str(entry.get("name") or "").strip()
                if eq_nm.endswith("★"):
                    eq_nm = eq_nm[:-1].strip()
                if eq_nm not in gear_set:
                    continue
                items.append({"name": eq_nm, "elite": bool(entry.get("elite", False))})
            return {"name": name, "uid": uid, "elite": bool(meta.get("elite", False)), "items": items}

        # 1) 只读棋盘
        blocked_cells = set(view["occupied_board_cells"]) | set(view["summon_board_cells"])
        for cell, name in sorted(view["board_unit_records"].items()):
            if cell in view["summon_board_cells"]:
                continue
            meta = view["board_unit_meta"].get(cell, {})
            if (
                name not in ops_set
                or name not in catalog.operators
                or meta.get("uncertain")
                or meta.get("name") not in (None, "", name)
            ):
                blocked_cells.add(cell)
                seat.notes.append(f"场上 {cell}「{name or '?'}」待核对")
                continue
            if mp is not None and cell not in mp.tiles:
                continue
            u_row = _make_unit_row(name, 200 + cell[1] * 7 + cell[0], meta)
            if u_row is None:
                continue
            direction = str(meta.get("facing", "")).lower()
            seat.add("board", dict(u_row, cell=list(cell), dir=direction if direction in FACING else "right"))
            blocked_cells.discard(cell)
        seat.unknown_board = blocked_cells - set(view["summon_board_cells"])
        if mp is not None:
            q["tiles"] = [[c, r, tile.is_high] for (c, r), tile in sorted(mp.tiles.items()) if (c, r) not in blocked_cells]

        # 2) 只读整备区
        occ_b = set(view["bench_occ"])
        if "bench" in locked or promo:
            occ_b.update(slot for slot, _ in view["live_bench_slots"])
        for slot, name in sorted(view["live_bench_slots"]):
            meta = view["live_bench_meta"].get(slot, {})
            if slot not in occ_b or slot in view["live_bench_summon_slots"] or meta.get("is_summon"):
                continue
            if (
                name not in ops_set
                or name not in catalog.operators
                or meta.get("uncertain")
                or meta.get("name") not in (None, "", name)
            ):
                seat.notes.append(f"整备 #{slot}「{name or '?'}」待核对")
                continue
            u_row = _make_unit_row(name, 100 + slot, meta)
            if u_row is not None:
                seat.add("bench", dict(u_row, slot=slot))
        q["unknown_bench"] = sorted(occ_b.difference(x["slot"] for x in q["bench"]))

        # 3) 只读装备背包
        bag = set(view["equip_occ"])
        for slot in sorted(bag):
            rd = view["equip_cache"].get(slot)
            if (
                rd is not None
                and getattr(rd, "kind", None) == "equipment"
                and getattr(rd, "name", "") in gear_set
                and view["equip_status"].get(slot) not in {"failed", "uncertain"}
            ):
                seat.add("bag", dict(name=rd.name, slot=slot, uid=300 + slot, elite=bool(getattr(rd, "elite", False))))
        q["unknown_bag"] = sorted(bag.difference(x["slot"] for x in q["bag"]))

        # 4) 只读商店（不写 brain._equipment_slot）
        width = int(getattr(st, "shop_capacity", None) or (4 if level == 1 else 5 if level < 4 else 6))
        width = max(4, min(6, width))
        columns = list(range(6 - width, 6))
        eq_slot_local = getattr(brain, "_equipment_slot", None)
        shop_cards = getattr(st, "shop_cards", {}) or {}
        uncertain_shop = set(getattr(st, "uncertain_shop_slots", ()) or ())
        if not promo:
            items = [
                pos for pos, rd in shop_cards.items()
                if pos in columns and getattr(rd, "slot", pos) == pos and getattr(rd, "kind", "") == "equipment"
                and not getattr(rd, "uncertain", False) and pos not in uncertain_shop
                and getattr(rd, "name", "") in gear_set
            ]
            if len(items) == 1:
                eq_slot_local = items[0]
            item_col = eq_slot_local if eq_slot_local in columns else columns[0]
            if item_col in columns:
                columns.remove(item_col)
                columns.append(item_col)

        for pos, rd in sorted(shop_cards.items()):
            if getattr(rd, "bought", False):
                continue
            r_kind = getattr(rd, "kind", "")
            r_name = getattr(rd, "name", "")
            if (
                pos in uncertain_shop
                or getattr(rd, "uncertain", False)
                or getattr(rd, "slot", pos) != pos
                or pos not in range(6)
                or r_kind not in ("operator", "equipment")
                or r_name not in (ops_set if r_kind == "operator" else gear_set)
            ):
                continue
            if promo:
                idx = len(seat.slots)
            else:
                idx = columns.index(pos) if pos in columns else -1
                if idx < 0 or (r_kind == "equipment") != (idx == width - 1):
                    continue
            if idx in seat.slots:
                continue
            seat.slots[idx] = pos
            row_s: dict[str, Any] = {"idx": idx, "kind": r_kind, "name": r_name}
            if (
                getattr(brain, "variant", None) == "alphaark_bloodwolf"
                and q["band"] == "band_kjerag"
                and r_kind == "operator"
                and getattr(rd, "price", None) is not None
            ):
                row_s["price"] = int(rd.price)
            q["shop"].append(row_s)
        q["width"] = max(1, len(seat.slots)) if promo else width
        order = getattr(brain, "_diy_order", None)
        if order is not None:
            order.apply(q, getattr(st, "local_diy_slots", None), seat.notes)
        q["strategy_skill_ready"] = (q["band"] == "band_gain" and getattr(st, "strategy_skill_ready", None) is True
                                     and getattr(brain, "_strategy_skill_blocked_round", None) != rnd)
        return seat, q, locked, mid

    def _advise_alphaark(
        self,
        brain: Any,
        view: Mapping[str, Any],
        st: Any,
        rnd: int,
        engine_name: str,
        *,
        blocked=(),
        rejected_equips=(),
    ) -> HandPlayAdvice:
        seat, q, locked, _mid = self._build_alphaark_readonly_seat(brain, view, st, rnd)
        auto_equip = bool(view["auto_equip"])
        avoid_covs = set(getattr(brain, "avoid_covenants", set()) or set())
        upgrade_blocked_round = getattr(brain, "upgrade_blocked_round", None)
        links = dict(getattr(brain, "links", {}) or {})
        shop_cards = getattr(st, "shop_cards", {}) or {}

        # 线程安全只读请求 layout（若有棋盘与地图）
        rec_placements: list[dict[str, Any]] = []
        move_arrows: list[tuple[PlacedUnit, BoardArrow]] = []
        layout_cache: dict[int | None, dict[str, Any]] = {}
        if q.get("tiles") and q.get("board") and not q.get("promo"):
            try:
                layout_reply = brain.runner.request("layout", dict(q))
                layout_cache[None] = layout_reply
                mp = brain.env.catalog.maps.get(q["map"])
                planned_units: list[PlacedUnit] = []
                for p in layout_reply.get("plan") or ():
                    uid = p.get("uid")
                    cell = tuple(p.get("cell") or ())
                    face = _normalize_facing(p.get("dir", "right"))
                    if uid not in seat.pieces or len(cell) != 2 or mp is None or cell not in mp.tiles:
                        continue
                    piece = seat.pieces[uid]
                    op = brain.env.catalog.operators.get(piece["name"])
                    if op is None:
                        continue
                    eqs = [
                        EquipInst(brain.env.catalog.equipments[it["name"]], elite=bool(it.get("elite")))
                        for it in piece.get("items") or ()
                        if it.get("name") in brain.env.catalog.equipments
                    ]
                    cs = UnitInst(op, elite=bool(piece.get("elite")), equips=eqs).to_combat_spec()
                    tile = mp.tiles[cell]
                    sk_offs = getattr(cs, "skill_range_offsets", ()) or ()
                    planned_units.append(
                        PlacedUnit(
                            unit=cs,
                            col=cell[0],
                            row=cell[1],
                            facing=face,
                            is_high=tile.is_high,
                            attack_cells=compute_attack_cells(cell[0], cell[1], cs.range_offsets, face),
                            is_sealed_ground=tile.is_sealed_ground,
                            special_terrain=tile.special_terrain,
                            skill_attack_cells=compute_attack_cells(cell[0], cell[1], sk_offs, face) if sk_offs else frozenset(),
                        )
                    )
                rec_placements, move_arrows = self._diff_placements(
                    view["board_unit_records"],
                    view["board_unit_meta"],
                    view["live_bench_slots"],
                    planned_units,
                )
            except Exception:
                rec_placements, move_arrows = [], []

        try:
            result = brain.runner.request("rank", dict(q))
        except Exception as exc:
            if self._use_reference:
                return HandPlayAdvice(rnd, engine_name, [], rec_placements,
                                      notice="啊噗噜派 0.6 暂时无法排序，等待下一次局面更新。")
            return HandPlayAdvice(
                round_num=rnd,
                engine_name=engine_name,
                advices=[
                    AdviceAction(
                        rank=1,
                        kind="end",
                        title="等待 AlphaArk 可用局面",
                        confidence=1.0,
                        score_delta=0.0,
                        reason=f"AlphaArk 只读请求跳过：{exc}",
                    )
                ],
                recommended_placements=rec_placements,
            )

        from .alphaark_ready import ranked_probabilities

        ranked = list(result.get("ranked") or ())
        # Compute over every executable alternative, including those beyond the
        # three visible cards. Never request placement for these eligibility checks.
        eligible = getattr(brain, "eligible_probabilities", None)
        all_probs = None
        if not q["promo"] or self._use_reference:
            if callable(eligible):
                locks, vetoes, rejected = brain.current_advice_limits(q)
                all_probs = eligible(
                    ranked, seat, st, locked=locked.union(locks), auto_equip=auto_equip,
                    blocked=set(blocked).union(vetoes), rejected_equips=set(rejected_equips).union(rejected))
            else:
                probs = ranked_probabilities(ranked)
                if probs:
                    all_probs = dict(enumerate(probs))
        valid_choices: list[tuple[dict[str, Any], str, str, BoardArrow | None]] = []

        for index, row in enumerate(ranked):
            if all_probs is not None and index not in all_probs:
                continue
            kind = str(row.get("kind") or "")
            if q["promo"] and kind != "offer":
                continue
            if kind in ("offer", "buy"):
                pos = seat.slots.get(row.get("idx"))
                if pos is None or pos not in shop_cards or q["promo"] != (kind == "offer"):
                    continue
                card = shop_cards[pos]
                if card.kind == "operator":
                    op_sp = brain.env.catalog.operators.get(card.name)
                    if op_sp is not None and avoid_covs.intersection(op_sp.core_covenants):
                        continue
                    if "bench" in locked:
                        continue
                if card.kind == "equipment" and "equip_bag" in locked:
                    continue
                price = int(row.get("price", 0)) if kind == "buy" else 0
                if price < 0 or price > q["money"]:
                    continue
                if kind == "buy" and card.price is not None and int(card.price) != price:
                    continue
                verb = "免费领取" if q["promo"] else "购买"
                valid_choices.append(
                    (
                        row,
                        "buy",
                        f"{verb} #{pos} {card.name} ({price}金)",
                        BoardArrow(from_kind="shop", from_slot=int(pos)),
                    )
                )
            elif kind == "refresh":
                cost = 0 if q["free"] else (st.refresh_cost if getattr(st, "refresh_cost", None) is not None else 1)
                if q["money"] < cost or "shop" in locked:
                    continue
                valid_choices.append((row, "refresh", f"刷新商店 ({cost}金)", None))
            elif kind == "level":
                if upgrade_blocked_round == q["round"] or "level" in locked or getattr(st, "upgrade_cost", None) is None or q["level"] >= 6:
                    continue
                if q["money"] < q["upgrade"]:
                    continue
                valid_choices.append((row, "upgrade", f"升至 {q['level'] + 1} 本 ({q['upgrade']}金)", None))
            elif kind == "freeze":
                if getattr(st, "frozen", None) is not False or "frozen" in locked:
                    continue
                valid_choices.append((row, "freeze", "冻结商店", None))
            elif kind in ("sell", "bench", "field"):
                uid = row.get("uid")
                if uid not in seat.pieces:
                    continue
                p = seat.pieces[uid]
                on_board = "cell" in p
                if "board" in locked and (on_board or kind == "field"):
                    continue
                if "bench" in locked and (not on_board or kind == "bench"):
                    continue
                if kind == "sell":
                    if on_board and len(q["board"]) <= 1:
                        continue
                    arrow = (
                        BoardArrow(from_kind="board", from_cell=tuple(p["cell"]))
                        if on_board
                        else BoardArrow(from_kind="bench", from_slot=int(p["slot"]))
                    )
                    loc = f"场上 {tuple(p['cell'])}" if on_board else f"整备 #{p['slot']}"
                    valid_choices.append((row, "sell", f"卖出{loc} {p['name']}", arrow))
                elif kind == "bench" and on_board:
                    if len(q["bench"]) + len(q["unknown_bench"]) >= 10:
                        continue
                    valid_choices.append(
                        (
                            row,
                            "reposition",
                            f"撤回场上 {tuple(p['cell'])} {p['name']}",
                            BoardArrow(from_kind="board", from_cell=tuple(p["cell"])),
                        )
                    )
                elif kind == "field" and not on_board:
                    if getattr(st, "remaining_deploy", None) == 0 or len(q["board"]) + len(seat.unknown_board) >= q["cap"]:
                        continue
                    if not q.get("tiles"):
                        continue
                    try:
                        q_field = dict(q)
                        q_field["field_uid"] = uid
                        plan_reply = brain.runner.request("layout", q_field)
                        plan_item = (plan_reply.get("plan") or ())[0]
                        to_cell = (int(plan_item["cell"][0]), int(plan_item["cell"][1]))
                        face = _normalize_facing(plan_item.get("dir", "right"))
                    except Exception:
                        continue
                    valid_choices.append(
                        (
                            row,
                            "deploy",
                            f"上场整备 #{p['slot']} {p['name']} -> {to_cell} 朝{self._facing_cn(face)}",
                            BoardArrow(from_kind="bench", from_slot=int(p["slot"]), to_cell=to_cell, facing=face),
                        )
                    )
            elif kind == "equip":
                it_uid, tgt_uid = row.get("item"), row.get("target")
                if it_uid not in seat.pieces or tgt_uid not in seat.pieces:
                    continue
                eq = seat.pieces[it_uid]
                tgt = seat.pieces[tgt_uid]
                if not auto_equip or "equip_bag" in locked or ({"board"} if "cell" in tgt else {"bench"}) & locked:
                    continue
                to_cell = tuple(tgt["cell"]) if "cell" in tgt else None
                valid_choices.append(
                    (
                        row,
                        "equip",
                        f"穿戴 #{eq['slot']} {eq['name']} -> {tgt['name']}",
                        BoardArrow(from_kind="equip", from_slot=int(eq["slot"]), to_cell=to_cell),
                    )
                )
            elif kind == "link":
                s_uid, t_uid = row.get("source"), row.get("target")
                if s_uid not in seat.pieces or t_uid not in seat.pieces:
                    continue
                if links.get(s_uid) == t_uid:
                    continue
                src, dst = seat.pieces[s_uid], seat.pieces[t_uid]
                to_cell = tuple(dst["cell"]) if "cell" in dst else None
                from_cell = tuple(src["cell"]) if "cell" in src else None
                valid_choices.append(
                    (
                        row,
                        "reposition",
                        f"摆位关联 {src['name']} -> {dst['name']}",
                        BoardArrow(from_kind="board" if from_cell else "bench", from_cell=from_cell, to_cell=to_cell),
                    )
                )
            elif kind == "strategy_skill" and q["strategy_skill_ready"]:
                tgt = seat.pieces.get(row.get("target_uid"))
                if tgt and ("cell" in tgt or "slot" in tgt):
                    loc = f"场上 {tuple(tgt['cell'])}" if "cell" in tgt else f"整备 #{tgt['slot']}"
                    valid_choices.append((row, kind, f"对{loc} {tgt['name']} 释放御守之力", None))
            elif kind == "end":
                valid_choices.append((row, "end", "结束整备，准备战斗", move_arrows[0][1] if move_arrows else None))

            if len(valid_choices) >= 8:
                break

        if not valid_choices:
            if self._use_reference:
                return HandPlayAdvice(rnd, engine_name, [], rec_placements,
                                      notice="当前没有已核实的可执行建议。")
            valid_choices.append(({"logit": 0.0, "kind": "end"}, "end", "结束整备，准备战斗", move_arrows[0][1] if move_arrows else None))

        top_valid = valid_choices[:3]
        logits_v = [float(item[0].get("logit", 0.0)) for item in top_valid]
        eligible_order = list(all_probs or ())
        ready_idx = next((i for i in eligible_order if ranked[i].get("kind") == "end"), None)
        show_ready = ready_idx is not None
        if show_ready or (self._use_reference and all_probs):
            probs = [all_probs[ranked.index(item[0])] for item in top_valid]
        else:
            probs = _softmax(logits_v)
        end_logit = next((float(item[0].get("logit", 0.0)) for item in valid_choices if item[1] == "end"), None)

        advices: list[AdviceAction] = []
        for rank_idx, (row, a_kind, title, arrow) in enumerate(top_valid, start=1):
            lg = float(row.get("logit", 0.0))
            if rank_idx == 1:
                delta = (lg - logits_v[1]) if len(logits_v) >= 2 else 0.0
            else:
                ref = end_logit if end_logit is not None else logits_v[-1]
                delta = lg - ref
            advices.append(
                AdviceAction(
                    rank=rank_idx,
                    kind=a_kind,
                    title=title,
                    confidence=round(float(probs[rank_idx - 1]), 4),
                    score_delta=round(float(delta), 4),
                    reason=f"{engine_name} 可执行候选第 {rank_idx} 名",
                    board_arrow=arrow,
                    win_prob_delta=None,
                )
            )

        return HandPlayAdvice(
            round_num=rnd,
            engine_name=engine_name,
            advices=advices,
            recommended_placements=rec_placements,
            ready_probability=all_probs[ready_idx] if show_ready else None,
            ready_rank=eligible_order.index(ready_idx) + 1 if show_ready else None,
        )

    # ------------------------------------------------------------------
    # 情况 C：规则引擎（Teacher / Astra / Nana / Pivot 等核 / 无 session 兜底）
    # ------------------------------------------------------------------

    def _advise_rule_or_fallback(
        self,
        preview_brain: Any,
        view: Mapping[str, Any],
        st: Any,
        locked_board: dict[tuple[int, int], str],
        rnd: int,
        engine_name: str,
    ) -> HandPlayAdvice:
        mask = preview_brain._apply_avoid_mask(preview_brain.env.action_mask())
        legal = [int(a) for a in np.flatnonzero(mask)]
        if not legal:
            legal = [ACT_END_BALANCED]
            mask[ACT_END_BALANCED] = True

        # Rank #1：优先从规则引擎读取真实首选
        act1: int | None = None
        reason1 = "规则引擎首选决策"
        if not getattr(preview_brain, "model_only", False):
            try:
                act1, _ = preview_brain.predict_live_action(set())
                reason1 = str((getattr(preview_brain, "last_decision", {}) or {}).get("reason") or reason1)
            except Exception:
                act1 = None

        rec_placements, move_arrows, win_prob_delta = self._compute_placement_advice(
            preview_brain, view, st, locked_board, rnd
        )

        # 为全部合法动作计算只读价值启发式 + 战力差分评分
        scored_actions: list[tuple[float, int, str]] = []
        for a in legal:
            sc, rsn = self._score_legal_action_heuristic(preview_brain, a)
            scored_actions.append((sc, a, rsn))

        if act1 is None or act1 not in legal:
            scored_actions.sort(key=lambda item: item[0], reverse=True)
            act1 = scored_actions[0][1]
            reason1 = scored_actions[0][2]

        score_by_act = {a: sc for sc, a, _ in scored_actions}
        reason_by_act = {a: rsn for _, a, rsn in scored_actions}

        others = [item for item in scored_actions if item[1] != act1]
        others.sort(key=lambda item: item[0], reverse=True)

        # 确保 Rank #1 得分不低于 Rank #2
        s1_raw = float(score_by_act.get(act1, 0.0))
        s2_top = float(others[0][0]) if others else 0.0
        s1 = max(s1_raw, s2_top + 0.5)

        chosen: list[tuple[int, float, str]] = [(act1, s1, reason1)]
        for sc, a, rsn in others[:2]:
            chosen.append((a, float(sc), rsn))

        scores_list = [c[1] for c in chosen]
        probs = _softmax(scores_list)
        end_score = max(
            (score_by_act[a] for a in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE) if a in score_by_act),
            default=0.0,
        )

        advices: list[AdviceAction] = []
        for rank_idx, (act, sc, rsn) in enumerate(chosen, start=1):
            if rank_idx == 1:
                delta = (sc - chosen[1][1]) if len(chosen) >= 2 else (sc - end_score)
            else:
                delta = sc - end_score
            kind, title, arrow = self._describe_env_action(preview_brain, act, st, view)
            wp_delta: float | None = None
            if kind == "end" and move_arrows:
                arrow = move_arrows[0][1]
                wp_delta = win_prob_delta
            elif kind == "buy" and win_prob_delta is not None and abs(win_prob_delta) > 0.0:
                wp_delta = None
            advices.append(
                AdviceAction(
                    rank=rank_idx,
                    kind=kind,
                    title=title,
                    confidence=round(float(probs[rank_idx - 1]), 4),
                    score_delta=round(float(delta), 4),
                    reason=rsn,
                    board_arrow=arrow,
                    win_prob_delta=wp_delta,
                )
            )

        # 若仍不足 3 条且存在明确的部署/调位箭头，补充部署/移防建议
        if move_arrows and len(advices) < 3 and not any(a.board_arrow and a.board_arrow.to_cell is not None for a in advices):
            pu, arr = move_arrows[0]
            kind_m = "reposition" if arr.from_kind == "board" else "deploy"
            verb = "移防" if kind_m == "reposition" else "部署"
            advices.append(
                AdviceAction(
                    rank=len(advices) + 1,
                    kind=kind_m,
                    title=f"{verb} {pu.unit.name} -> ({pu.col},{pu.row}) 朝{self._facing_cn(pu.facing)}",
                    confidence=round(0.25 if len(advices) == 1 else 0.15, 4),
                    score_delta=round(float(win_prob_delta or 0.0), 4),
                    reason="依据 combat_sim 阵型推演建议调整站位",
                    board_arrow=arr,
                    win_prob_delta=win_prob_delta,
                )
            )

        return HandPlayAdvice(
            round_num=rnd,
            engine_name=engine_name,
            advices=advices[:3],
            recommended_placements=rec_placements,
        )

    def _compute_placement_advice(
        self,
        preview_brain: Any,
        view: Mapping[str, Any],
        st: Any,
        locked_board: dict[tuple[int, int], str],
        rnd: int,
    ) -> tuple[list[dict[str, Any]], list[tuple[PlacedUnit, BoardArrow]], float | None]:
        try:
            planned = tuple(
                preview_brain.plan_board_deployment(
                    posture="boss_push" if rnd >= 14 else "balanced",
                    locked_board=locked_board or None,
                    enable_lookahead=False,
                    live_meta=view["board_unit_meta"] or None,
                )
                or ()
            )
        except Exception:
            planned = ()

        if not planned:
            return [], [], None

        rec_placements, move_arrows = self._diff_placements(
            view["board_unit_records"],
            view["board_unit_meta"],
            view["live_bench_slots"],
            planned,
        )

        win_prob_delta: float | None = None
        if move_arrows and view["board_unit_records"]:
            try:
                cur_entries = [
                    {
                        "col": c[0],
                        "row": c[1],
                        "name": nm,
                        "elite": bool((view["board_unit_meta"].get(c) or {}).get("elite", False)),
                        "facing": (view["board_unit_meta"].get(c) or {}).get("facing", "right"),
                        "equips": (view["board_unit_meta"].get(c) or {}).get("equips") or (),
                    }
                    for c, nm in sorted(view["board_unit_records"].items())
                ]
                before_pred = self.predict_battle(
                    preview_brain.env,
                    cur_entries,
                    wave_enemy_key=getattr(st, "wave_enemy_key", None),
                    wave_enemies=getattr(st, "wave_enemies", None),
                    round_num=rnd,
                    enemy_effects=view.get("enemy_effects") or None,
                    enemy_buff_summary=view.get("enemy_buff_summary"),
                    live_state=st,
                )
                after_pred = self.predict_battle(
                    preview_brain.env,
                    planned,
                    wave_enemy_key=getattr(st, "wave_enemy_key", None),
                    wave_enemies=getattr(st, "wave_enemies", None),
                    round_num=rnd,
                    enemy_effects=view.get("enemy_effects") or None,
                    enemy_buff_summary=view.get("enemy_buff_summary"),
                    live_state=st,
                )
                win_prob_delta = round(float(after_pred.win_prob - before_pred.win_prob), 4)
            except Exception:
                win_prob_delta = None
        return rec_placements, move_arrows, win_prob_delta

    @staticmethod
    def _score_legal_action_heuristic(preview_brain: Any, act: int) -> tuple[float, str]:
        env = preview_brain.env
        counts = env._covenant_counts() if hasattr(env, "_covenant_counts") else {}
        active_covs = {c for c, _ in env._active_covenants(counts)} if hasattr(env, "_active_covenants") else set()
        focus = getattr(preview_brain, "focus_faction", None) or getattr(env, "focus_faction", None)
        most_cov = env._most_common_covenant() if hasattr(env, "_most_common_covenant") else None
        target_cov = focus or most_cov
        is_cannot_save = (getattr(env, "strategy_id", "") == "band_cannot") and (int(env.round_num) < 14)

        if ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS:
            slot = act - ACT_BUY_START
            card = env.shop[slot]
            eff_p = int(env._effective_card_price(card)) if hasattr(env, "_effective_card_price") else int(card.price)
            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                non_elites = env._count_non_elite(op.name) if hasattr(env, "_count_non_elite") else 0
                will_merge = non_elites >= need_m
                has_pair = non_elites >= 1
                score = float(op.normal_power) / max(1.0, float(eff_p)) * 0.45
                reasons: list[str] = []
                if will_merge:
                    score += 3.5 + 0.4 * op.tier
                    reasons.append("可直合精锐")
                elif has_pair:
                    score += 1.4 + 0.15 * op.tier
                    reasons.append("凑对子听牌")
                if target_cov and (target_cov in op.core_covenants or "调和" in op.all_covenants):
                    score += 1.8
                    reasons.append(f"契合【{target_cov}】")
                elif active_covs.intersection(op.all_covenants):
                    score += 0.9
                    reasons.append("契合当前已激活盟约")
                if is_cannot_save and (env.money - eff_p) < 5 and not will_merge:
                    score -= 1.8
                    reasons.append("坎诺特保利息扣分")
                return score, ("，".join(reasons) or f"补充 {op.tier} 阶战力「{op.name}」")
            if card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                score = max(eq.offensive_score(False), eq.defensive_score(False)) * 0.5
                if eq.is_coin:
                    score += 1.8
                    return score, "盟约之币即时回本/叠层"
                if eq.name in ("人事部文档", "精打细算玩偶", "见钱眼开玩偶", "驮兽储蓄罐"):
                    score += 1.5
                    return score, f"正期望功能道具「{eq.name}」"
                return score, f"补充装备「{eq.name}」"

        if act == ACT_UPGRADE:
            cost = int(env.upgrade_cost)
            score = 2.1 if cost <= 4 else (1.4 if env.money >= cost + 2 else 0.8)
            if len(env.board) < 2 and env.round_num <= 2:
                score -= 0.7
            if is_cannot_save and (env.money - cost) < 5:
                score -= 1.2
            return score, f"升至 {env.level + 1} 本扩大卡槽与高阶概率"

        if act == ACT_REFRESH:
            if getattr(env, "free_refreshes", 0) > 0:
                return 1.9, "使用免费刷新搜牌"
            return (0.45 if env.money >= 4 else -0.3), "刷新商店寻找关键卡"

        if act in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            if env.equip_bag:
                best = max(
                    max(e.spec.offensive_score(e.elite), e.spec.defensive_score(e.elite))
                    for e in env.equip_bag
                )
                return 1.5 + best * 0.3, "穿戴背包装备立即提升场上战力"
            return 0.5, "穿戴背包装备"

        if ACT_SELL_START <= act < ACT_SELL_START + BENCH_CAPACITY:
            idx = act - ACT_SELL_START
            if idx < len(env.bench):
                u = env.bench[idx]
                if u.spec.name == "伊桑":
                    return 2.6, "售出伊桑抽取同阵营体系卡"
                if u.spec.name in ("波登可", "褐果", "吉星"):
                    return 1.3, f"售出理财卡「{u.spec.name}」兑现收益"
                return (-0.6 if u.elite or u.spec.tier >= 3 else -0.2), f"售出整备 #{idx}「{u.spec.name}」回笼资金"
            return -0.8, "售出整备位干员"

        if act == ACT_FREEZE:
            return (-0.4 if env.frozen else 0.15), "锁店保留下回合关键卡"

        if act == ACT_SELL_EQUIP:
            return -0.9, "清理多余低阶装备"

        if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
            return 0.0, "保留当前阵容与经济，进入战斗"

        return -0.5, "备选合法操作"

    @staticmethod
    def _facing_cn(facing: str | None) -> str:
        return {"right": "右", "left": "左", "up": "上", "down": "下"}.get(str(facing or "right"), "右")

    @staticmethod
    def _describe_env_action(
        preview_brain: Any,
        act: int,
        st: Any,
        view: Mapping[str, Any],
    ) -> tuple[str, str, BoardArrow | None]:
        env = preview_brain.env
        if ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS:
            slot = act - ACT_BUY_START
            card = env.shop[slot]
            eff_p = 0 if getattr(env, "in_promo_shop", False) else (
                int(env._effective_card_price(card)) if hasattr(env, "_effective_card_price") else int(card.price)
            )
            verb = "免费领取" if getattr(env, "in_promo_shop", False) else "购买"
            return "buy", f"{verb} #{slot} {card.name} ({eff_p}金)", BoardArrow(from_kind="shop", from_slot=slot)

        if act == ACT_UPGRADE:
            return "upgrade", f"升至 {env.level + 1} 本 ({env.upgrade_cost}金)", None

        if act == ACT_REFRESH:
            free = int(getattr(env, "free_refreshes", 0) or 0)
            title = "免费刷新商店" if free > 0 else f"刷新商店 ({env.refresh_cost}金)"
            return "refresh", title, None

        if act == ACT_FREEZE:
            return "freeze", ("解冻商店" if env.frozen else "冻结商店"), None

        if ACT_SELL_START <= act < ACT_SELL_START + BENCH_CAPACITY:
            idx = act - ACT_SELL_START
            nm = env.bench[idx].spec.name if idx < len(env.bench) else f"#{idx}"
            return "sell", f"卖出整备 #{idx} {nm}", BoardArrow(from_kind="bench", from_slot=idx)

        if act in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            role = "主力输出" if act == ACT_EQUIP_DPS else "前排主坦"
            eq_slot = 0 if env.equip_bag else None
            return "equip", f"为{role}穿戴装备", BoardArrow(from_kind="equip", from_slot=eq_slot) if eq_slot is not None else None

        if act == ACT_SELL_EQUIP:
            return "sell", "清理多余装备", BoardArrow(from_kind="equip", from_slot=0)

        if ACT_PICK_STRAT_START <= act < ACT_PICK_STRAT_START + 3:
            idx = act - ACT_PICK_STRAT_START
            return "buy", f"选择开局策略 #{idx + 1}", None

        if ACT_PLACE_START <= act < ACT_PLACE_START + BOARD_TILE_COUNT:
            row, col = divmod(act - ACT_PLACE_START, BOARD_COLS)
            return "deploy", f"部署至 ({col},{row})", BoardArrow(from_kind="bench", to_cell=(col, row))

        if act == ACT_END_FRONTPUSH:
            return "end", "结束整备[前压集火]", None
        if act == ACT_END_TURTLE:
            return "end", "结束整备[蓝门铁桶]", None
        return "end", "结束整备，准备战斗", None
