"""
===============================================================================
奈奈新一代纯规则物理联合摆位引擎 V4（nana_placement/placer.py）
===============================================================================

严格纯规则与零作弊声明：
  1. 零神经网络权重、零训练参数，100% 确定性纯规则推理；
  2. 严格仅使用公开可见信息（地图地形与路径、己方干员公开属性与攻击范围、下波公开预告
     WavePreview、当前回合与公开激活盟约/层数、可选实机锁格 locked_board）；
  3. 绝不窥探隐藏刷怪表 env.current_spawns、绝不窥探 env.rng、绝不调用 combat_sim 战斗前瞻！

V4 核心设计（结合 V1 Boss 统治力 + V2/V3 紧密双路锚点与预投影提速 + 4 项实测物理修正）：
  - 预计算每 (unit, cell, facing) 的路径/技能/双飞行航线投影，按职责精准保留所有有效朝向；
  - 严格保留防线完整铁律、未阻挡就近索敌后排几何保护（含零远程预告的 Boss 波护后排）；
  - 物理 Boss 早接驱动 × 主阻挡集火占比平滑乘积（高集火时大力前压早接，孤立单坦绝不送头）；
  - 精准分路溢路退避（仅按所在分路判定是否位于阻挡者下游）与温和防孤立卡怪惩罚；
  - 完整建模全阵营公开空间机制（6维多利亚八邻共享、灵巧攻速、叙拉古正装、精准狙击镜、
    阿戈尔精确 2-phase BFS 吞噬链、初雪/灵知/鸿雪光环、玛恩纳、萨尔贡流沙、莎草/佩佩/银灰/Mon3tr/旅骨等）。
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _ensure_rl_import() -> None:
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
        if (cand / "combat_sim.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return


_ensure_rl_import()

from combat_sim import (  # noqa: E402
    BOARD_COLS,
    BOARD_ROWS,
    FACINGS,
    INFECTION_ASPD_ADD,
    INFECTION_ATK,
    SPEEDUP_ASPD_ADD,
    CombatUnitSpec,
    MapData,
    PlacedUnit,
    TacticalPlacer,
    WavePreview,
    behind_cell_of,
    can_place_unit_on_tile,
    compute_attack_cells,
    front_cell_of,
)

# ---------------------------------------------------------------------------
# 官方公开机制常量表
# ---------------------------------------------------------------------------
AEGIR_VIP_NO_EAT: frozenset[str] = frozenset({
    "浊心斯卡蒂", "克莱门莎", "魔王", "Mon3tr", "夜莺", "莎草", "安哲拉",
    "纯烬艾雅法拉", "流明", "乌啾", "瑰盐", "圣聆初雪",
})
AEGIR_FODDER_OK: frozenset[str] = frozenset({
    "归溟幽灵鲨", "幽灵鲨", "深巡", "斯卡蒂", "水月", "歌蕾蒂娅",
})
AEGIR_CARRY_EATERS: frozenset[str] = frozenset({
    "乌尔比安", "克莱门莎", "斯卡蒂", "幽灵鲨", "安哲拉",
})
COMBAT_STACKERS: frozenset[str] = frozenset({
    "初雪", "圣聆初雪", "艾丝黛尔", "泡泡", "鸿雪", "森蚺", "佩佩",
    "野鬃", "砾", "瑕光", "锏", "地灵", "黑键", "纯烬艾雅法拉",
    "斯卡蒂", "安哲拉", "浊心斯卡蒂", "流明", "伺夜", "荒芜拉普兰德", "余", "烛煌",
})
KJERAG_SKILLFUL_STACKERS: frozenset[str] = frozenset({
    "初雪", "圣聆初雪", "佩佩", "锏", "荒芜拉普兰德", "纯烬艾雅法拉",
})
DIRECTIONAL_TRAIT_NAMES: frozenset[str] = frozenset({"凛御银灰", "旅骨"})


# ---------------------------------------------------------------------------
# 正交消融配置表（清晰透明，全部纯物理机制开关）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlacerConfig:
    top_k: int = 2
    max_passes: int = 2
    # 防线与溢路
    unblocked_lane_pen: float = 300.0
    free_safe_unused_pen: float = 130.0
    upstream_route_ranged_pen: float = 122.0   # 严格保持高罚，绝不把远程塞到阻挡上游送死！
    downstream_route_ranged_pen: float = 16.0
    steal_unique_merge_pen: float = 48.0
    # 集火与防孤立卡怪（经 5090 消融验证：自然咽喉火力权重已足够，关闭额外人工孤立罚项可全面提升防空与 R14/R15 通关）
    use_gentle_conc: bool = False
    isolated_thresh: float = 0.28
    isolated_pen_scale: float = 75.0
    merge_compact_bonus: float = 9.0
    close_dual_bonus: float = 5.5
    split_dual_pen: float = 8.0
    # Boss 早接物理窗（温和早接驱动 × 主阻挡集火占比平滑乘积，既防超时又绝不让单坦送头）
    boss_uptime_weight: float = 22.0
    use_boss_dps_product: bool = True
    # 远程索敌（Boss 波即使 ranged_ratio==0 仍可能有远程/范围技能威胁后排，默认 False 铁律护后排）
    ranged_threat_only_when_positive: bool = False
    # 飞行双航线与群体纵深加强
    fly_min_lane_weight: float = 4.6
    swarm_backup_bonus: float = 6.0
    melee_support_behind_bonus: float = 5.5
    # 沼泽避让
    mire_base_pen: float = 12.0


PRESETS: dict[str, PlacerConfig] = {
    "default": PlacerConfig(
        top_k=2, max_passes=2,
        use_gentle_conc=False,
        use_boss_dps_product=True,
        boss_uptime_weight=22.0,
        ranged_threat_only_when_positive=False,
        fly_min_lane_weight=4.6,
        swarm_backup_bonus=6.0,
        melee_support_behind_bonus=5.5,
    ),
    "deep": PlacerConfig(
        top_k=3, max_passes=2,
        use_gentle_conc=False,
        use_boss_dps_product=True,
        boss_uptime_weight=22.0,
        ranged_threat_only_when_positive=False,
        fly_min_lane_weight=4.6,
        swarm_backup_bonus=6.0,
        melee_support_behind_bonus=5.5,
    ),
    "fast": PlacerConfig(
        top_k=1, max_passes=1,
        use_gentle_conc=False,
        use_boss_dps_product=True,
        boss_uptime_weight=22.0,
        ranged_threat_only_when_positive=False,
        fly_min_lane_weight=4.6,
        swarm_backup_bonus=6.0,
        melee_support_behind_bonus=5.5,
    ),
}


# ---------------------------------------------------------------------------
# 阶段 0：地图拓扑预计算与缓存（纯几何，零地图 ID 硬编码）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MapTopology:
    map_id: str
    upper_seq: tuple[tuple[int, int], ...]
    lower_seq: tuple[tuple[int, int], ...]
    upper_set: frozenset[tuple[int, int]]
    lower_set: frozenset[tuple[int, int]]
    merge_set: frozenset[tuple[int, int]]
    upper_only: frozenset[tuple[int, int]]
    lower_only: frozenset[tuple[int, int]]
    has_two_lanes: bool
    unique_merge_cell: tuple[int, int] | None
    upper_fly: frozenset[tuple[int, int]]
    lower_fly: frozenset[tuple[int, int]]
    fly_all: frozenset[tuple[int, int]]
    dwell_weight: dict[tuple[int, int], float]
    all_tiles: tuple[tuple[int, int], ...]
    safe_tiles: tuple[tuple[int, int], ...]
    safe_tile_set: frozenset[tuple[int, int]]
    route_tiles: tuple[tuple[int, int], ...]
    route_tile_set: frozenset[tuple[int, int]]
    adj4: dict[tuple[int, int], frozenset[tuple[int, int]]]
    adj8: dict[tuple[int, int], frozenset[tuple[int, int]]]
    euclid_dist: dict[tuple[tuple[int, int], tuple[int, int]], float]
    manhat_dist: dict[tuple[tuple[int, int], tuple[int, int]], int]
    tile_support: dict[tuple[int, int], float]
    anchors_normal: tuple[tuple[tuple[int, int], ...], ...]
    anchors_boss: tuple[tuple[tuple[int, int], ...], ...]


def _extract_poly_route_cells(map_data: MapData, poly: tuple[tuple[float, float], ...]) -> tuple[tuple[int, int], ...]:
    seq: list[tuple[int, int]] = []
    for x, y in poly:
        c, r = int(math.floor(x)), int(math.floor(y))
        t = map_data.tiles.get((c, r))
        if t is not None and t.on_route:
            if not seq or seq[-1] != (c, r):
                seq.append((c, r))
    return tuple(seq)


def _sample_fly_route_cells(poly: tuple[tuple[float, float], ...]) -> frozenset[tuple[int, int]]:
    if len(poly) < 2:
        return frozenset()
    s, e = poly[0], poly[-1]
    out: set[tuple[int, int]] = set()
    for i in range(33):
        t = i / 32.0
        c = int(math.floor(s[0] + (e[0] - s[0]) * t))
        r = int(math.floor(s[1] + (e[1] - s[1]) * t))
        if 0 <= c < BOARD_COLS and 0 <= r < BOARD_ROWS:
            out.add((c, r))
    return frozenset(out)


_TOPO_CACHE: dict[tuple[str, int, int], MapTopology] = {}


def get_map_topology(map_data: MapData) -> MapTopology:
    key = (map_data.map_id, len(map_data.tiles), id(map_data))
    cached = _TOPO_CACHE.get(key)
    if cached is not None:
        return cached
    topo = _build_map_topology(map_data)
    if len(_TOPO_CACHE) > 64:
        _TOPO_CACHE.clear()
    _TOPO_CACHE[key] = topo
    return topo


def _build_map_topology(map_data: MapData) -> MapTopology:
    upper_seq = _extract_poly_route_cells(map_data, map_data.upper_route)
    lower_seq = _extract_poly_route_cells(map_data, map_data.lower_route)
    upper_set = frozenset(upper_seq)
    lower_set = frozenset(lower_seq)
    merge_set = upper_set & lower_set
    upper_only = upper_set - merge_set
    lower_only = lower_set - merge_set
    has_two_lanes = bool(upper_only and lower_only)
    unique_merge_cell = next(iter(merge_set)) if len(merge_set) == 1 else None

    upper_fly = _sample_fly_route_cells(map_data.upper_fly_route)
    lower_fly = _sample_fly_route_cells(map_data.lower_fly_route)
    fly_all = map_data.fly_cell_set

    dwell: dict[tuple[int, int], float] = {}
    for cell in map_data.route_cell_set:
        t = map_data.tiles.get(cell)
        if t is None:
            dwell[cell] = 0.85
            continue
        w = 1.65 if t.route_hits >= 2 else 1.0
        if t.special_terrain == "mire":
            w *= 1.35
        elif t.special_terrain == "speedup":
            w *= 0.72
        elif t.special_terrain == "hide":
            w *= 0.35
        dwell[cell] = w

    all_tiles = tuple(sorted(map_data.tiles.keys()))
    safe_tiles = tuple(
        sorted(
            (c for c, t in map_data.tiles.items() if t.is_high or t.is_sealed_ground),
            key=lambda c: (0 if map_data.tiles[c].is_high else 1, map_data.tiles[c].dist_to_blue, c),
        )
    )
    safe_tile_set = frozenset(safe_tiles)
    route_tiles = tuple(
        sorted(
            (c for c, t in map_data.tiles.items() if t.on_route),
            key=lambda c: (map_data.tiles[c].dist_to_blue, -map_data.tiles[c].route_hits, c),
        )
    )
    route_tile_set = frozenset(route_tiles)

    adj4: dict[tuple[int, int], frozenset[tuple[int, int]]] = {}
    adj8: dict[tuple[int, int], frozenset[tuple[int, int]]] = {}
    euclid_dist: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
    manhat_dist: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for a in all_tiles:
        a4, a8 = [], []
        for b in all_tiles:
            dc = abs(a[0] - b[0])
            dr = abs(a[1] - b[1])
            md = dc + dr
            euclid_dist[(a, b)] = math.hypot(dc, dr)
            manhat_dist[(a, b)] = md
            if md == 1:
                a4.append(b)
            if max(dc, dr) == 1:
                a8.append(b)
        adj4[a] = frozenset(a4)
        adj8[a] = frozenset(a8)

    tile_support: dict[tuple[int, int], float] = {}
    for cell in route_tiles:
        sc = 0.0
        for st in safe_tiles:
            d = euclid_dist[(cell, st)]
            if d <= 2.65:
                t_s = map_data.tiles[st]
                w = 1.45 if t_s.is_high else 1.10
                if t_s.special_terrain in ("speedup", "hide"):
                    w *= 1.22
                elif t_s.special_terrain == "mire":
                    w *= 0.55
                sc += w / max(0.85, d)
        tile_support[cell] = sc

    merge_non_mire = sorted(
        (c for c in merge_set if map_data.tiles[c].special_terrain != "mire"),
        key=lambda c: map_data.tiles[c].dist_to_blue,
    ) or sorted(merge_set, key=lambda c: map_data.tiles[c].dist_to_blue)

    normal_anchors: list[tuple[tuple[int, int], ...]] = []
    seen_a: set[tuple[tuple[int, int], ...]] = set()

    def _add_anc(dst: list[tuple[tuple[int, int], ...]], seen: set[tuple[tuple[int, int], ...]], anc: tuple[tuple[int, int], ...]) -> None:
        if anc and anc not in seen:
            seen.add(anc)
            dst.append(anc)

    if merge_non_mire:
        _add_anc(normal_anchors, seen_a, (merge_non_mire[0],))
        best_m = max(merge_non_mire, key=lambda c: tile_support.get(c, 0.0) - map_data.tiles[c].dist_to_blue * 0.12)
        _add_anc(normal_anchors, seen_a, (best_m,))
        if len(merge_non_mire) >= 2:
            _add_anc(normal_anchors, seen_a, (merge_non_mire[1],))
        if len(merge_non_mire) >= 4:
            _add_anc(normal_anchors, seen_a, (merge_non_mire[len(merge_non_mire) // 2],))

    if has_two_lanes:
        up_cands = [c for c in upper_only if map_data.tiles[c].special_terrain != "mire" and map_data.tiles[c].dist_to_blue <= 7.5] or list(upper_only)
        lo_cands = [c for c in lower_only if map_data.tiles[c].special_terrain != "mire" and map_data.tiles[c].dist_to_blue <= 7.5] or list(lower_only)
        pair_scored: list[tuple[float, tuple[int, int], tuple[int, int]]] = []
        for lc in lo_cands:
            for uc in up_cands:
                d_pair = euclid_dist[(lc, uc)]
                if d_pair > 3.2:
                    continue
                shared_sup = 0.0
                for st in safe_tiles:
                    dl = euclid_dist[(lc, st)]
                    du = euclid_dist[(uc, st)]
                    if dl <= 2.65 and du <= 2.65:
                        shared_sup += 2.2 / max(0.9, 0.5 * (dl + du))
                psc = shared_sup * 3.0 + 0.5 * (tile_support.get(lc, 0.0) + tile_support.get(uc, 0.0)) - d_pair * 2.8
                avg_db = 0.5 * (map_data.tiles[lc].dist_to_blue + map_data.tiles[uc].dist_to_blue)
                psc -= abs(avg_db - 3.5) * 0.35
                pair_scored.append((psc, lc, uc))
        pair_scored.sort(key=lambda x: x[0], reverse=True)
        picked_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for _, lc, uc in pair_scored:
            if all(euclid_dist[(lc, pl)] + euclid_dist[(uc, pu)] >= 2.2 for pl, pu in picked_pairs):
                picked_pairs.append((lc, uc))
                _add_anc(normal_anchors, seen_a, (lc, uc))
                if len(picked_pairs) >= 3:
                    break
        if unique_merge_cell is not None and lo_cands:
            best_lo_mid = max(lo_cands, key=lambda c: tile_support.get(c, 0.0) - abs(map_data.tiles[c].dist_to_blue - 4.0) * 0.4)
            _add_anc(normal_anchors, seen_a, (unique_merge_cell, best_lo_mid))

    boss_anchors: list[tuple[tuple[int, int], ...]] = []
    seen_b: set[tuple[tuple[int, int], ...]] = set()
    if lower_seq:
        non_mire_lo = [c for c in lower_seq if map_data.tiles[c].special_terrain != "mire"] or list(lower_seq)
        n_lo = max(1, len(lower_seq) - 1)
        lo_idx = {c: idx for idx, c in enumerate(lower_seq)}
        lo_ranked = sorted(
            non_mire_lo,
            key=lambda c: tile_support.get(c, 0.0) * 1.45 + (1.0 - lo_idx[c] / float(n_lo)) * 1.6 + (0.9 if c in merge_set else 0.0),
            reverse=True,
        )
        for c in lo_ranked[:3]:
            _add_anc(boss_anchors, seen_b, (c,))
        best_sup_lo = max(non_mire_lo, key=lambda c: tile_support.get(c, 0.0) + (0.6 if c in merge_set else 0.0))
        _add_anc(boss_anchors, seen_b, (best_sup_lo,))
        idx_early = min(len(lower_seq) - 1, max(1, int(round(0.35 * n_lo))))
        c_early = lower_seq[idx_early]
        if map_data.tiles[c_early].special_terrain == "mire" and idx_early + 1 < len(lower_seq):
            c_early = lower_seq[idx_early + 1]
        _add_anc(boss_anchors, seen_b, (c_early,))
    for a in normal_anchors[:4]:
        _add_anc(boss_anchors, seen_b, a)

    return MapTopology(
        map_id=map_data.map_id,
        upper_seq=upper_seq,
        lower_seq=lower_seq,
        upper_set=upper_set,
        lower_set=lower_set,
        merge_set=merge_set,
        upper_only=upper_only,
        lower_only=lower_only,
        has_two_lanes=has_two_lanes,
        unique_merge_cell=unique_merge_cell,
        upper_fly=upper_fly,
        lower_fly=lower_fly,
        fly_all=fly_all,
        dwell_weight=dwell,
        all_tiles=all_tiles,
        safe_tiles=safe_tiles,
        safe_tile_set=safe_tile_set,
        route_tiles=route_tiles,
        route_tile_set=route_tile_set,
        adj4=adj4,
        adj8=adj8,
        euclid_dist=euclid_dist,
        manhat_dist=manhat_dist,
        tile_support=tile_support,
        anchors_normal=tuple(normal_anchors) or ((route_tiles[0],) if route_tiles else ()),
        anchors_boss=tuple(boss_anchors) or tuple(normal_anchors),
    )


# ---------------------------------------------------------------------------
# 干员画像与预投影高速缓存（消除评分内循环全部冗余集合运算）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UnitProfile:
    idx: int
    unit: CombatUnitSpec
    eff_dps: float
    dps_weight: float
    eff_tank: float
    eff_hps: float
    squishiness: float
    is_pure_healer: bool
    is_real_blocker: bool
    wants_contact: bool
    skill_uptime: float
    has_distinct_skill_range: bool
    is_stacker: bool
    stacker_val: float
    victoria_share_val: float
    debuff_aura_val: float
    is_aegir_vip: bool
    is_aegir_fodder: bool
    is_aegir_carry: bool
    is_directional: bool
    unique_facings: tuple[str, ...]
    has_reach_melee: bool  # 1-1 / 2-1 / 3-1 等可站在主坦身后输出主坦格的近战


@dataclass(frozen=True)
class CachedPlacement:
    """将 PlacedUnit 与其在当前地图上的路径/对空/隐匿/驻场首领投影预先绑定，加速评分 3x。"""

    pu: PlacedUnit
    route_hits: frozenset[tuple[int, int]]
    sk_route_hits: frozenset[tuple[int, int]]
    fly_up_hits: frozenset[tuple[int, int]]
    fly_lo_hits: frozenset[tuple[int, int]]
    fly_all_hits: frozenset[tuple[int, int]]
    hide_route_hits: int
    leader_atk_hit: bool = False
    leader_sk_hit: bool = False
    leader_cov: int = 0


@dataclass
class WaveContext:
    map_data: MapData
    topo: MapTopology
    units: list[CombatUnitSpec]
    profiles: list[UnitProfile]
    preview: WavePreview
    public_ctx: dict[str, Any]
    cfg: PlacerConfig
    round_num: int
    is_boss: bool
    has_flying: bool
    ranged_ratio: float
    aegir_stage: int
    sargon_stage: int
    siracusa_stage: int
    sira_stealth_active: bool
    aegir_lay: int
    sell_vals: dict[str, int]
    has_any_healer: bool
    n_avail_real_blockers: int
    n_non_melee: int
    has_healer_any: bool
    cp_cache: dict[tuple[int, tuple[int, int], str], CachedPlacement]
    useful_facings: dict[tuple[int, tuple[int, int]], tuple[str, ...]]
    legal_tiles: tuple[tuple[tuple[int, int], ...], ...]
    leader_cells: frozenset[tuple[int, int]] = frozenset()
    can_hit_leader: tuple[bool, ...] = ()


def _build_wave_context(
    map_data: MapData,
    units: list[CombatUnitSpec],
    preview: WavePreview,
    public_ctx: dict[str, Any],
    cfg: PlacerConfig,
) -> WaveContext:
    topo = get_map_topology(map_data)
    round_num = int(public_ctx.get("round_num", 1))
    active_map: dict[str, int] = public_ctx.get("active_map") or {}
    layers: dict[str, int] = public_ctx.get("layers") or {}
    sell_vals: dict[str, int] = public_ctx.get("sell_vals") or {}

    avg_def = max(0.0, float(preview.avg_def))
    avg_res = max(0.0, min(95.0, float(preview.avg_res)))
    max_atk = max(120.0, float(preview.max_atk))
    is_boss = bool(preview.is_boss)
    has_flying = bool(preview.has_flying)
    ranged_ratio = float(preview.ranged_ratio)

    if round_num >= 15:
        stack_round_scale = 0.0
    elif round_num == 14:
        stack_round_scale = 0.12
    elif round_num >= 12:
        stack_round_scale = 0.55
    else:
        stack_round_scale = 1.0

    aegir_stage = int(active_map.get("阿戈尔", 0))
    sargon_stage = int(active_map.get("萨尔贡", 0))
    siracusa_stage = int(active_map.get("叙拉古", 0))
    band_siracusa_6 = (str(public_ctx.get("strategy_id", "")) == "band_siracusa") and (siracusa_stage >= 2)
    sira_stealth_active = (siracusa_stage >= 2) and (not band_siracusa_6)

    raw_dps_list: list[float] = []
    temp_data: list[dict[str, Any]] = []

    for i, u in enumerate(units):
        is_pure_healer = bool(u.is_healer and not u.incantation_medic)
        eff_aspd = max(20.0, min(600.0, float(u.aspd)))
        iv = max(0.15, float(u.interval) / (eff_aspd / 100.0))
        hit_atk = max(20.0, float(u.atk) * float(u.skill_factor))
        panel_atk = max(20.0, float(u.atk))

        eff_def = avg_def * (1.0 - float(u.def_ignore_ratio))
        eff_res = avg_res * (1.0 - float(u.res_ignore_ratio))

        if is_pure_healer:
            eff_dps = 0.0
            eff_hps = (hit_atk / iv) * (1.0 + 0.55 * (max(1, u.max_targets) - 1))
            if u.periodic_skill_iv > 0.0 and u.periodic_skill_mult > 1.0:
                eff_hps *= 1.25
        else:
            eff_hps = 0.0
            if u.skill_true_dmg and u.periodic_skill_dur > 0.0:
                dmg_base = hit_atk * 0.85
            elif u.weakness_damage:
                dmg_base = max(max(hit_atk * 0.05, hit_atk - eff_def), max(hit_atk * 0.05, hit_atk * (1.0 - eff_res / 100.0)))
            elif u.is_arts or u.incantation_medic:
                dmg_base = max(hit_atk * 0.05, hit_atk * (1.0 - eff_res / 100.0))
            else:
                dmg_base = max(hit_atk * 0.05, hit_atk - eff_def)

            if u.extra_arts_ratio > 0.0:
                ea = panel_atk * u.extra_arts_ratio
                dmg_base += max(ea * 0.05, ea * (1.0 - eff_res / 100.0))

            dmg_base *= max(0.5, float(u.dmg_deal_mult))
            if u.is_kjerag:
                dmg_base *= (1.30 + 0.004 * layers.get("谢拉格", 0))
            if u.equip_crit_prob > 0.0:
                dmg_base *= (1.0 + 0.30 * u.equip_crit_prob)
            if u.extra_true_ratio > 0.0:
                dmg_base += panel_atk * u.extra_true_ratio
            if u.is_kazimierz and active_map.get("卡西米尔", 0) >= 2:
                dmg_base += panel_atk * 0.38
            if u.is_yan and active_map.get("炎", 0) >= 2:
                dmg_base += panel_atk * 0.35
            if u.is_iberia and active_map.get("伊比利亚", 0) >= 2:
                dmg_base += panel_atk * 0.45

            tgt_mult = 1.0 + (0.18 if is_boss else 0.45) * max(0, int(u.max_targets) - 1)
            eff_dps = (dmg_base / iv) * tgt_mult

            if u.periodic_skill_iv > 0.0:
                if u.periodic_skill_dur > 0.0:
                    up = u.periodic_skill_dur / max(1.0, u.periodic_skill_iv + u.periodic_skill_dur)
                    sk_boost = (
                        max(1.0, u.skill_atk_mult)
                        * (1.0 + max(0.0, u.skill_aspd_add) / max(60.0, eff_aspd))
                        * (1.0 + (0.20 if is_boss else 0.40) * max(0, (u.skill_targets_override or u.max_targets) - u.max_targets))
                    )
                    eff_dps = (eff_dps * up * sk_boost * 1.15) if u.liberator_mode else (eff_dps * (1.0 - up + up * sk_boost))
                elif u.periodic_skill_mult > 0.0:
                    sk_raw = panel_atk * u.periodic_skill_mult
                    sk_d = (
                        max(sk_raw * 0.05, sk_raw * (1.0 - eff_res / 100.0))
                        if u.periodic_skill_arts
                        else max(sk_raw * 0.05, sk_raw - eff_def)
                    )
                    sk_tgts = 1.0 + (0.15 if is_boss else 0.40) * max(0, int(u.periodic_skill_targets) - 1)
                    eff_dps += (sk_d * sk_tgts) / max(2.0, float(u.periodic_skill_iv))

            if u.ursus_block_arts_ratio > 0.0:
                ub = panel_atk * u.ursus_block_arts_ratio
                eff_dps += max(ub * 0.05, ub * (1.0 - eff_res / 100.0)) * 0.85
            if u.incantation_medic:
                eff_hps = eff_dps * 0.50

        e_dmg = (0.72 * max(max_atk * 0.05, max_atk - float(u.defense)) + 0.28 * max(max_atk * 0.05, max_atk * (1.0 - float(u.res) / 100.0))) * max(0.35, float(u.dmg_taken_mult))
        hits_to_die = float(u.hp) / max(40.0, e_dmg)
        tank_bonus = 1.0
        if u.skill_unkillable or u.victoria_sturdy_dur > 0.0 or u.cheat_death_freeze_dur > 0.0:
            tank_bonus += 0.55
        if u.deploy_shields > 0:
            tank_bonus += 0.25
        if u.regen_flat >= 60.0 or u.skill_self_regen_pct > 0.0 or u.skill_lifesteal > 0.0:
            tank_bonus += 0.25
        if u.is_aegir and aegir_stage >= 2:
            tank_bonus += 0.35
        eff_tank = hits_to_die * tank_bonus * (1.0 + 0.14 * max(0, int(u.block)))
        squishiness = max(0.0, min(4.0, 5.5 / max(0.8, hits_to_die))) * (1.35 if u.no_heal else 1.0)

        is_real_blocker = bool(u.is_melee and not is_pure_healer and not u.liberator_mode and (u.block > 0 or u.deploy_extra_block > 0))
        wants_contact = bool(
            is_real_blocker
            and (
                u.is_defender
                or u.block >= 3
                or u.duelist_sp_mode
                or u.sp_on_hit
                or u.ursus_block_arts_ratio > 0.0
                or u.reflect_phys_def_ratio > 0.0
                or u.reflect_chill_dur > 0.0
                or u.name in ("乌尔比安", "幽灵鲨", "森蚺", "泡泡", "车尔尼", "余", "黍", "角峰", "极光", "斥罪", "维娜·维多利亚")
            )
        )

        if u.periodic_skill_iv > 0.0 and u.periodic_skill_dur > 0.0:
            sk_up = max(0.25, min(0.85, u.periodic_skill_dur / max(1.0, u.periodic_skill_iv + u.periodic_skill_dur)))
        elif u.periodic_skill_iv > 0.0 and u.skill_range_offsets:
            sk_up = 0.35
        else:
            sk_up = 0.0
        has_dist_sk = bool(u.skill_range_offsets and tuple(u.skill_range_offsets) != tuple(u.range_offsets))
        is_stacker = u.name in COMBAT_STACKERS
        stack_val = (1.5 if u.elite else 1.0) * stack_round_scale if is_stacker else 0.0

        vic_share_val = (
            u.victoria_share_atk_pct * 1.15
            + u.victoria_share_aspd * 0.011
            + u.victoria_share_extra_arts * 0.85
            + u.victoria_share_extra_true * 1.45
            + u.victoria_share_crit_prob * 0.35
            + u.victoria_share_lifesteal * 0.80
        ) if u.victoria_share_dur > 0.0 else 0.0

        debuff_val = (
            ((1.0 - u.aura_def_mult) * 1.2 if u.aura_def_mult < 0.999 else 0.0)
            + (u.aura_res_sub / 60.0 if u.aura_res_sub > 0.0 else 0.0)
            + u.aura_fragile_base * 1.4
            + u.aura_fragile_chilled * 0.9
            + u.aura_fragile_frozen * 1.2
        )

        is_dir = bool(
            u.front_ally_sp_on_skill > 0.0
            or u.siracusa_suit_adj_aspd > 0.0
            or u.witness_stun_8adj
            or (aegir_stage >= 1 and u.is_aegir)
            or u.name in DIRECTIONAL_TRAIT_NAMES
        )
        if is_dir:
            uniq_f = FACINGS
        else:
            seen_rot: set[tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]]] = set()
            uf: list[str] = []
            for f in FACINGS:
                r1 = compute_attack_cells(3, 1, u.range_offsets, f)
                r2 = compute_attack_cells(3, 1, u.skill_range_offsets, f) if has_dist_sk else r1
                sig_r = (r1, r2)
                if sig_r not in seen_rot:
                    seen_rot.add(sig_r)
                    uf.append(f)
            uniq_f = tuple(uf)

        has_reach_melee = bool(u.is_melee and not is_pure_healer and len(u.range_offsets) >= 2)
        raw_dps_list.append(eff_dps)
        temp_data.append({
            "idx": i,
            "unit": u,
            "eff_dps": eff_dps,
            "eff_tank": eff_tank,
            "eff_hps": eff_hps,
            "squishiness": squishiness,
            "is_pure_healer": is_pure_healer,
            "is_real_blocker": is_real_blocker,
            "wants_contact": wants_contact,
            "skill_uptime": sk_up,
            "has_distinct_skill_range": has_dist_sk,
            "is_stacker": is_stacker,
            "stacker_val": stack_val,
            "victoria_share_val": vic_share_val,
            "debuff_aura_val": debuff_val,
            "is_aegir_vip": bool(is_pure_healer or (not u.is_melee) or u.name in AEGIR_VIP_NO_EAT),
            "is_aegir_fodder": bool(u.name in AEGIR_FODDER_OK),
            "is_aegir_carry": bool(u.name in AEGIR_CARRY_EATERS),
            "is_directional": is_dir,
            "unique_facings": uniq_f,
            "has_reach_melee": has_reach_melee,
        })

    total_dps = max(100.0, sum(raw_dps_list))
    mean_dps = total_dps / max(1, sum(1 for d in raw_dps_list if d > 0.0))
    profiles = [
        UnitProfile(
            dps_weight=(0.35 + 0.65 * min(4.5, d["eff_dps"] / max(1.0, mean_dps))) if d["eff_dps"] > 0.0 else 0.0,
            **d,
        )
        for d in temp_data
    ]

    # 预计算全部合法格的 CachedPlacement 与有效非空朝向剪枝表！
    cp_cache: dict[tuple[int, tuple[int, int], str], CachedPlacement] = {}
    useful_facings: dict[tuple[int, tuple[int, int]], tuple[str, ...]] = {}
    legal_tiles_list: list[tuple[tuple[int, int], ...]] = []
    route_set = map_data.route_cell_set
    fly_up = topo.upper_fly
    fly_lo = topo.lower_fly
    fly_all = map_data.fly_cell_set
    leader_cells = getattr(map_data, "leader_cells", frozenset()) or frozenset()
    tiles = map_data.tiles
    all_tile_set = set(topo.all_tiles)
    can_hit_leader_list: list[bool] = []

    for i, u in enumerate(units):
        pr = profiles[i]
        lt: list[tuple[int, int]] = []
        unit_can_hit_leader = False
        for cell in topo.all_tiles:
            tile = tiles[cell]
            if not can_place_unit_on_tile(u, tile):
                continue
            lt.append(cell)
            col, row = cell
            good_f: list[str] = []
            seen_eff_sig: set[Any] = set()
            for f in FACINGS:
                atk_c = compute_attack_cells(col, row, u.range_offsets, f)
                sk_c = compute_attack_cells(col, row, u.skill_range_offsets, f) if u.skill_range_offsets else atk_c
                pu = PlacedUnit(
                    unit=u,
                    col=col,
                    row=row,
                    facing=f,
                    is_high=tile.is_high,
                    attack_cells=atk_c,
                    is_sealed_ground=tile.is_sealed_ground,
                    special_terrain=tile.special_terrain,
                    skill_attack_cells=sk_c,
                )
                r_hits = atk_c & route_set
                sk_r_hits = (sk_c & route_set) if pr.has_distinct_skill_range else r_hits
                aa_c = (atk_c | sk_c) if u.skill_anti_air else atk_c
                f_up = (aa_c & fly_up) if (has_flying and (u.anti_air or u.skill_anti_air)) else frozenset()
                f_lo = (aa_c & fly_lo) if (has_flying and (u.anti_air or u.skill_anti_air)) else frozenset()
                f_all = (atk_c & fly_all) if (has_flying and u.anti_air) else frozenset()
                hide_h = (
                    sum(1 for c in (r_hits | sk_r_hits) if (tc := tiles.get(c)) is not None and tc.special_terrain == "hide")
                    if u.reveals_invis
                    else 0
                )
                l_atk = bool(
                    leader_cells
                    and not pr.is_pure_healer
                    and not u.attacks_only_during_skill
                    and not leader_cells.isdisjoint(atk_c)
                )
                l_sk = bool(
                    leader_cells
                    and not pr.is_pure_healer
                    and u.periodic_skill_iv > 0.0
                    and not leader_cells.isdisjoint(sk_c)
                )
                l_cov = int(l_atk) + int(l_sk)
                if l_cov > 0:
                    unit_can_hit_leader = True
                cp_cache[(i, cell, f)] = CachedPlacement(
                    pu=pu,
                    route_hits=r_hits,
                    sk_route_hits=sk_r_hits,
                    fly_up_hits=f_up,
                    fly_lo_hits=f_lo,
                    fly_all_hits=f_all,
                    hide_route_hits=hide_h,
                    leader_atk_hit=l_atk,
                    leader_sk_hit=l_sk,
                    leader_cov=l_cov,
                )
                # Full 模式朝向剪枝：保留全部方向性/友军互动型干员朝向，仅剔除无任何敌/友/首领投影的空朝向
                if f in pr.unique_facings:
                    if pr.is_directional:
                        good_f.append(f)
                    elif pr.is_pure_healer or u.incantation_medic or u.witness_aegir_deploy_in_range:
                        eff_h = atk_c & all_tile_set
                        sig_h = (eff_h, eff_h, l_atk, l_sk)
                        if (eff_h or l_cov > 0) and sig_h not in seen_eff_sig:
                            seen_eff_sig.add(sig_h)
                            good_f.append(f)
                    else:
                        eff_a = r_hits | f_up | f_lo
                        eff_s = sk_r_hits | f_up | f_lo
                        sig_d = (eff_a, eff_s, l_atk, l_sk)
                        if (eff_a or eff_s or l_cov > 0) and sig_d not in seen_eff_sig:
                            seen_eff_sig.add(sig_d)
                            good_f.append(f)
            useful_facings[(i, cell)] = tuple(good_f) if good_f else (pr.unique_facings[0],)
        legal_tiles_list.append(tuple(lt))
        can_hit_leader_list.append(unit_can_hit_leader)

    return WaveContext(
        map_data=map_data,
        topo=topo,
        units=units,
        profiles=profiles,
        preview=preview,
        public_ctx=public_ctx,
        cfg=cfg,
        round_num=round_num,
        is_boss=is_boss,
        has_flying=has_flying,
        ranged_ratio=ranged_ratio,
        aegir_stage=aegir_stage,
        sargon_stage=sargon_stage,
        siracusa_stage=siracusa_stage,
        sira_stealth_active=sira_stealth_active,
        aegir_lay=int(layers.get("阿戈尔", 0)),
        sell_vals=sell_vals,
        has_any_healer=any(pr.is_pure_healer or pr.unit.incantation_medic for pr in profiles),
        n_avail_real_blockers=sum(1 for pr in profiles if pr.is_real_blocker),
        n_non_melee=sum(1 for pr in profiles if (not pr.unit.is_melee) or pr.is_pure_healer),
        has_healer_any=any(u.is_healer for u in units),
        cp_cache=cp_cache,
        useful_facings=useful_facings,
        legal_tiles=tuple(legal_tiles_list),
        leader_cells=leader_cells,
        can_hit_leader=tuple(can_hit_leader_list),
    )


def _make_placed_unit(map_data: MapData, unit: CombatUnitSpec, col: int, row: int, facing: str) -> PlacedUnit:
    tile = map_data.tiles[(col, row)]
    atk_cells = compute_attack_cells(col, row, unit.range_offsets, facing)
    sk_cells = compute_attack_cells(col, row, unit.skill_range_offsets, facing) if unit.skill_range_offsets else atk_cells
    return PlacedUnit(
        unit=unit,
        col=col,
        row=row,
        facing=facing,
        is_high=tile.is_high,
        attack_cells=atk_cells,
        is_sealed_ground=tile.is_sealed_ground,
        special_terrain=tile.special_terrain,
        skill_attack_cells=sk_cells,
    )


# ---------------------------------------------------------------------------
# 极速前缀增量 V7 还原器（100% 比特级对齐 env.py / TacticalPlacer）
# ---------------------------------------------------------------------------
def _fast_place_at_cell_cp(
    ctx: WaveContext,
    u_idx: int,
    cell: tuple[int, int],
    occupied: set[tuple[int, int]],
    blocker_cells: set[tuple[int, int]],
    ranged_cells: set[tuple[int, int]],
    covered_route: set[tuple[int, int]],
    covered_fly: set[tuple[int, int]],
    skill_ally_cells: set[tuple[int, int]],
) -> CachedPlacement:
    u = ctx.units[u_idx]
    tiles = ctx.map_data.tiles
    col, row = cell
    cp_cache = ctx.cp_cache
    has_flying = ctx.has_flying

    best_cp: CachedPlacement | None = None
    best_rank: tuple[int, float] = (-1, -1e9)
    is_pure_h = u.is_healer and (not u.incantation_medic)
    is_sa = u.name == "凛御银灰"

    for facing in FACINGS:
        cp = cp_cache[(u_idx, cell, facing)]
        atk_cells = cp.pu.attack_cells
        tie_bias = 0.10 if facing == "right" else 0.0

        front_sp_bonus = 0.0
        if u.front_ally_sp_on_skill > 0.0:
            fc_sp = front_cell_of(col, row, facing)
            if fc_sp in skill_ally_cells:
                front_sp_bonus = 22.0
            elif fc_sp in occupied:
                front_sp_bonus = 12.0

        pepe_back_bonus = 0.0
        if u.witness_stun_8adj:
            bc_pp = behind_cell_of(col, row, facing)
            if bc_pp in occupied:
                pepe_back_bonus = 8.0
            else:
                bt_pp = tiles.get(bc_pp)
                if bt_pp is not None and (bt_pp.is_high or bt_pp.is_sealed_ground):
                    pepe_back_bonus = 5.0

        sa_facing_bonus = 0.0
        if is_sa:
            fc_sa = front_cell_of(col, row, facing)
            if fc_sa not in occupied:
                ft_sa = tiles.get(fc_sa)
                if ft_sa is not None and (ft_sa.is_high or ft_sa.is_sealed_ground):
                    sa_facing_bonus = 9.0

        if is_pure_h:
            sc = (
                len(atk_cells & blocker_cells) * 24.0
                + len(atk_cells & ranged_cells) * 14.0
                + len(atk_cells & occupied) * 5.0
                + front_sp_bonus
                + tie_bias
            )
        else:
            r_hits = cp.route_hits
            new_h = len(r_hits - covered_route)
            near_b = 6.0 if (atk_cells & blocker_cells) else 0.0
            ally_h = (len(atk_cells & blocker_cells) * 8.0) if u.incantation_medic else 0.0
            fly_b = (len(cp.fly_all_hits) * 6.5 + len(cp.fly_all_hits - covered_fly) * 4.0) if (has_flying and u.anti_air) else 0.0
            sc = (
                len(r_hits) * 5.5
                + new_h * 2.5
                + near_b
                + ally_h
                + fly_b
                + front_sp_bonus
                + pepe_back_bonus
                + sa_facing_bonus
                + tie_bias
            )

        rank = (cp.leader_cov, sc)
        if rank > best_rank:
            best_rank = rank
            best_cp = cp

    assert best_cp is not None
    return best_cp


def _triggers_env_guard(ctx: WaveContext, u_idx: int, cell: tuple[int, int], occupied: set[tuple[int, int]]) -> bool:
    u = ctx.units[u_idx]
    tiles = ctx.map_data.tiles
    tile = tiles[cell]
    legal = ctx.legal_tiles[u_idx]

    if (not u.is_melee) and tile.on_route and (not tile.is_high) and (not tile.is_sealed_ground):
        for c in legal:
            if c not in occupied:
                t = tiles[c]
                if t.is_high or t.is_sealed_ground or (not t.on_route):
                    return True

    if (not ctx.is_boss) and (not ctx.leader_cells) and cell[0] >= 5 and tile.dist_to_blue >= 6.0:
        is_heavy = u.is_defender or u.block >= 3
        for c in legal:
            if c not in occupied and c[0] <= 4:
                t = tiles[c]
                if u.is_melee:
                    if t.on_route if is_heavy else (t.on_route or t.is_sealed_ground):
                        return True
                elif t.is_high or t.is_sealed_ground or (not t.on_route):
                    return True

    if tile.special_terrain == "infection" and (not ctx.has_healer_any) and u.regen_flat < 50.0:
        for c in legal:
            if c not in occupied:
                t = tiles[c]
                if t.special_terrain != "infection" and (u.is_melee or t.is_high or t.is_sealed_ground or (not t.on_route)):
                    return True

    if (u.is_defender or u.block >= 3) and tile.is_sealed_ground:
        for c in legal:
            if c not in occupied:
                t = tiles[c]
                if t.on_route and (not t.is_high) and (not t.is_sealed_ground):
                    return True

    return False


def _realize_cp_sequence_fast(
    ctx: WaveContext,
    cells: list[tuple[int, int]],
    *,
    guard_enabled: bool,
    prefix_cps: list[CachedPlacement] | None = None,
    start_idx: int = 0,
) -> list[CachedPlacement]:
    n = len(ctx.units)
    map_data = ctx.map_data
    tiles = map_data.tiles
    cp_cache = ctx.cp_cache

    cps: list[CachedPlacement] = list(prefix_cps[:start_idx]) if (prefix_cps and start_idx > 0) else []
    occupied: set[tuple[int, int]] = set()
    blocker_cells: set[tuple[int, int]] = set()
    ranged_cells: set[tuple[int, int]] = set()
    covered_route: set[tuple[int, int]] = set()
    covered_fly: set[tuple[int, int]] = set()
    skill_ally_cells: set[tuple[int, int]] = set()

    for cp in cps:
        p = cp.pu
        pc = (p.col, p.row)
        occupied.add(pc)
        if (not p.is_high) and (not p.is_sealed_ground) and tiles[pc].on_route and (not p.unit.is_healer):
            blocker_cells.add(pc)
        if (not p.unit.is_melee) or p.is_high:
            ranged_cells.add(pc)
        if not p.unit.is_healer:
            covered_route.update(cp.route_hits)
            if p.unit.anti_air:
                covered_fly.update(cp.fly_all_hits)
        if p.unit.periodic_skill_iv > 0.0 and not p.unit.sp_on_attack:
            skill_ally_cells.add(pc)

    fb_posture = "boss_push" if ctx.is_boss else "blue_turtle"

    for i in range(start_idx, n):
        u = ctx.units[i]
        c = cells[i]
        cp: CachedPlacement | None = None
        if c not in occupied and (i, c, "right") in cp_cache:
            if guard_enabled and _triggers_env_guard(ctx, i, c, occupied):
                pu_fb = TacticalPlacer.recommend_cell_for_unit(
                    map_data, u, [x.pu for x in cps], posture=fb_posture, has_flying=ctx.has_flying, has_healer=ctx.has_healer_any
                )
                if pu_fb is not None:
                    cp = cp_cache.get((i, (pu_fb.col, pu_fb.row), pu_fb.facing))
            else:
                cp = _fast_place_at_cell_cp(
                    ctx, i, c, occupied, blocker_cells, ranged_cells, covered_route, covered_fly, skill_ally_cells
                )
        if cp is None:
            pu_fb = TacticalPlacer.recommend_cell_for_unit(
                map_data, u, [x.pu for x in cps], posture=fb_posture, has_flying=ctx.has_flying, has_healer=ctx.has_healer_any
            )
            if pu_fb is not None:
                cp = cp_cache.get((i, (pu_fb.col, pu_fb.row), pu_fb.facing))
        if cp is not None:
            cps.append(cp)
            p = cp.pu
            pc = (p.col, p.row)
            occupied.add(pc)
            if (not p.is_high) and (not p.is_sealed_ground) and tiles[pc].on_route and (not u.is_healer):
                blocker_cells.add(pc)
            if (not u.is_melee) or p.is_high:
                ranged_cells.add(pc)
            if not u.is_healer:
                covered_route.update(cp.route_hits)
                if u.anti_air:
                    covered_fly.update(cp.fly_all_hits)
            if u.periodic_skill_iv > 0.0 and not u.sp_on_attack:
                skill_ally_cells.add(pc)

    return cps


# ---------------------------------------------------------------------------
# 核心全局物理评分函数 V3（使用 CachedPlacement 零冗余集合交集）
# ---------------------------------------------------------------------------
def _eval_aegir_devour_chain(cps: list[CachedPlacement], profiles: list[UnitProfile], aegir_stage: int) -> float:
    if aegir_stage < 1 or len(cps) < 2:
        return 0.0
    tile_to_idx: dict[tuple[int, int], int] = {(cp.pu.col, cp.pu.row): i for i, cp in enumerate(cps)}
    eaters = sorted(
        (i for i, cp in enumerate(cps) if cp.pu.unit.is_aegir),
        key=lambda i: (cps[i].pu.row, cps[i].pu.col, i),
    )
    if not eaters:
        return 0.0

    marked_by: dict[int, set[int]] = {}
    marks: list[tuple[int, int]] = []
    for m_i in eaters:
        mine: list[int] = []
        seen: set[int] = {m_i}
        queue: list[int] = [m_i]
        guard = 0
        while queue and guard < 32:
            guard += 1
            cur_x = queue.pop(0)
            p_x = cps[cur_x].pu
            t_i = tile_to_idx.get(front_cell_of(p_x.col, p_x.row, p_x.facing))
            if t_i is None or t_i in seen:
                continue
            if m_i in marked_by.get(t_i, ()):
                continue
            seen.add(t_i)
            mine.append(t_i)
            if cps[t_i].pu.unit.is_aegir:
                queue.append(t_i)
        marked_by[m_i] = set(mine)
        for t_i in mine:
            marks.append((m_i, t_i))

    if not marks:
        return 0.0

    score = 0.0
    hp_left = [float(cp.pu.unit.hp) for cp in cps]
    killed_set: set[int] = set()
    devoured_once: set[int] = set()
    aegir_revives_avail = 3 if aegir_stage >= 2 else 0

    for m_i, vic_i in marks:
        if vic_i in killed_set:
            continue
        p_e = cps[m_i].pu
        p_v = cps[vic_i].pu
        pr_e = profiles[m_i]
        pr_v = profiles[vic_i]

        dmg = max(250.0, 5000.0 - float(p_v.unit.defense))
        hp_left[vic_i] -= dmg
        dies = hp_left[vic_i] <= 0.0

        if pr_v.is_aegir_vip:
            score -= 195.0 if dies else 95.0
            if dies:
                killed_set.add(vic_i)
            continue

        if p_v.unit.name == "乌尔比安" and p_e.unit.name != "克莱门莎":
            score -= 115.0 if dies else 35.0
            if dies:
                killed_set.add(vic_i)
            continue

        if dies:
            killed_set.add(vic_i)
            if p_v.unit.is_aegir and aegir_revives_avail > 0:
                aegir_revives_avail -= 1
                if pr_e.is_aegir_carry or pr_e.dps_weight >= 1.2:
                    score += 34.0 + p_v.unit.tier * 3.0 + (12.0 if p_v.unit.aegir_death_sp_8adj > 0 else 0.0)
                else:
                    score += 12.0 + p_v.unit.tier * 2.0
            else:
                score -= 80.0 + pr_v.dps_weight * 25.0
        else:
            if vic_i not in devoured_once:
                devoured_once.add(vic_i)
                if pr_e.is_aegir_carry or pr_e.dps_weight >= 1.1:
                    score += 24.0 + p_v.unit.tier * 2.5
                else:
                    score += 8.0
    return score


def score_layout_cp(ctx: WaveContext, cps: list[CachedPlacement]) -> float:
    n = len(cps)
    if n == 0:
        return -1e6

    cfg = ctx.cfg
    tiles = ctx.map_data.tiles
    topo = ctx.topo
    profiles = ctx.profiles
    is_boss = ctx.is_boss
    has_flying = ctx.has_flying
    ranged_ratio = ctx.ranged_ratio
    round_num = ctx.round_num
    aegir_stage = ctx.aegir_stage
    sargon_stage = ctx.sargon_stage
    has_any_healer = ctx.has_any_healer

    leader_cells = ctx.leader_cells
    can_hit_leader = ctx.can_hit_leader
    cell_to_idx: dict[tuple[int, int], int] = {}
    blocker_cells: dict[tuple[int, int], int] = {}
    healer_indices: list[int] = []
    reveal_cells: set[tuple[int, int]] = set()
    aura_list: list[tuple[frozenset[tuple[int, int]], float]] = []
    occupied_safe = 0

    for i, cp in enumerate(cps):
        p = cp.pu
        cell = (p.col, p.row)
        cell_to_idx[cell] = i
        pr = profiles[i]
        tile = tiles[cell]
        if tile.is_high or tile.is_sealed_ground:
            occupied_safe += 1
        elif tile.on_route and pr.is_real_blocker:
            blocker_cells[cell] = i
        if pr.is_pure_healer:
            healer_indices.append(i)
        if p.unit.reveals_invis:
            reveal_cells.update(cp.route_hits)
            if pr.has_distinct_skill_range:
                reveal_cells.update(cp.sk_route_hits)
        if pr.debuff_aura_val > 0.0:
            aura_cov = cp.route_hits | (p.attack_cells & leader_cells) if leader_cells else cp.route_hits
            aura_list.append((aura_cov, pr.debuff_aura_val))

    has_free_safe_tile = occupied_safe < len(topo.safe_tiles)

    # 双路截停点与未阻挡接近段
    u_first = -1
    u_approach: list[tuple[int, int]] = []
    u_blks: list[tuple[int, int]] = []
    for si, c in enumerate(topo.upper_seq):
        if c in blocker_cells:
            if u_first < 0:
                u_first = si
            u_blks.append(c)
        elif u_first < 0:
            u_approach.append(c)

    l_first = -1
    l_approach: list[tuple[int, int]] = []
    l_blks: list[tuple[int, int]] = []
    for si, c in enumerate(topo.lower_seq):
        if c in blocker_cells:
            if l_first < 0:
                l_first = si
            l_blks.append(c)
        elif l_first < 0:
            l_approach.append(c)

    score = 0.0

    # 1) 防线完整性（绝对最高优先）
    if ctx.n_avail_real_blockers > 0:
        if is_boss:
            if not l_blks:
                score -= cfg.unblocked_lane_pen * 1.15
            if topo.has_two_lanes and not u_blks and ctx.preview.enemy_count >= 4:
                score -= 70.0 if (ctx.n_avail_real_blockers >= 2 or topo.merge_set) else 18.0
        else:
            if not l_blks:
                score -= cfg.unblocked_lane_pen
            if topo.has_two_lanes and not u_blks:
                score -= cfg.unblocked_lane_pen if (ctx.n_avail_real_blockers >= 2 or topo.merge_set) else 95.0

    front_blockers: set[tuple[int, int]] = set()
    if l_blks:
        front_blockers.add(l_blks[0])
    if u_blks:
        front_blockers.add(u_blks[0])

    if cfg.use_gentle_conc and l_blks and u_blks:
        c_l0, c_u0 = l_blks[0], u_blks[0]
        if c_l0 == c_u0:
            score += cfg.merge_compact_bonus
        else:
            d_ul = topo.euclid_dist[(c_l0, c_u0)]
            if d_ul <= 1.5:
                score += cfg.close_dual_bonus
            elif d_ul >= 2.55:
                score -= (d_ul - 2.3) * cfg.split_dual_pen

    # 2) 主杀伤格权重与纵深双坦奖励
    primary_choke_cells: set[tuple[int, int]] = set()
    killzone_weights: dict[tuple[int, int], float] = {}
    is_swarm = (not is_boss) and (ctx.preview.enemy_count >= 12)

    if l_blks:
        c0 = l_blks[0]
        primary_choke_cells.add(c0)
        killzone_weights[c0] = killzone_weights.get(c0, 0.0) + (6.2 if is_boss else (3.6 if c0 in topo.merge_set else 2.5))
        for bk in l_blks[1:3]:
            primary_choke_cells.add(bk)
            killzone_weights[bk] = killzone_weights.get(bk, 0.0) + (2.6 if is_boss else 1.4)
            if is_swarm and cfg.swarm_backup_bonus > 0.0 and topo.euclid_dist[(c0, bk)] <= 1.5:
                score += cfg.swarm_backup_bonus
        if is_boss and (not cfg.use_boss_dps_product) and len(topo.lower_seq) >= 2:
            score += (1.0 - (l_first / float(len(topo.lower_seq) - 1))) * cfg.boss_uptime_weight

    if u_blks:
        c0_u = u_blks[0]
        primary_choke_cells.add(c0_u)
        killzone_weights[c0_u] = killzone_weights.get(c0_u, 0.0) + ((1.6 if is_boss else 2.5) if c0_u not in killzone_weights else 1.4)
        for bk in u_blks[1:2]:
            primary_choke_cells.add(bk)
            killzone_weights[bk] = killzone_weights.get(bk, 0.0) + 0.9

    for lane_app, lane_mult in ((l_approach, 1.25 if is_boss else 1.0), (u_approach, 0.45 if is_boss else 1.0)):
        la_len = len(lane_app)
        for idx_a, cell in enumerate(lane_app):
            dw = topo.dwell_weight.get(cell, 1.0)
            t_a = tiles.get(cell)
            if t_a is not None and t_a.special_terrain == "hide" and cell in reveal_cells:
                dw = 1.15
            prox = 0.55 + 0.45 * ((idx_a + 1) / float(max(1, la_len)))
            killzone_weights[cell] = killzone_weights.get(cell, 0.0) + 0.72 * dw * prox * lane_mult

    if not primary_choke_cells:
        for cell, dw in topo.dwell_weight.items():
            t_c = tiles.get(cell)
            w_c = dw * (1.2 if (not is_boss or cell in topo.lower_set) else 0.35)
            if t_c is not None and t_c.special_terrain == "hide" and cell in reveal_cells:
                w_c *= 2.4
            killzone_weights[cell] = w_c

    # 3) 治疗覆盖矩阵
    heal_cover_hps: dict[tuple[int, int], float] = {}
    for hi in healer_indices:
        hp_p = cps[hi].pu
        hps = profiles[hi].eff_hps
        sp_h = hp_p.special_terrain
        if sp_h == "speedup":
            hps *= 1.22
        elif sp_h == "infection":
            hps *= 1.38
        elif sp_h == "mire":
            hps *= 0.65
        for c in hp_p.attack_cells:
            heal_cover_hps[c] = heal_cover_hps.get(c, 0.0) + hps
    for i, cp in enumerate(cps):
        if cp.pu.unit.incantation_medic:
            hps = profiles[i].eff_hps * 0.75
            for c in cp.pu.attack_cells:
                heal_cover_hps[c] = heal_cover_hps.get(c, 0.0) + hps

    # 4) 友方光环预汇总
    skillful_sources = [
        (cps[i].pu.col, cps[i].pu.row, cps[i].pu.unit.skillful_aura_aspd, cps[i].pu.unit.skillful_aura_wide)
        for i in range(n)
        if cps[i].pu.unit.skillful_aura_aspd > 0.0
    ]
    vic_sources = [
        (i, cps[i].pu.col, cps[i].pu.row, profiles[i].victoria_share_val)
        for i in range(n)
        if profiles[i].victoria_share_val > 0.0
    ]
    suit_bonus_by_cell: dict[tuple[int, int], float] = {}
    for cp in cps:
        p = cp.pu
        sa = p.unit.siracusa_suit_adj_aspd
        if sa > 0.0:
            c, r, f = p.col, p.row, p.facing
            lr = ((c, r - 1), (c, r + 1)) if f in ("left", "right") else ((c - 1, r), (c + 1, r))
            for nb in lr:
                suit_bonus_by_cell[nb] = suit_bonus_by_cell.get(nb, 0.0) + sa

    aegir_adj4_bonus: dict[int, float] = {}
    if ctx.aegir_lay > 0:
        ag_l = ctx.aegir_lay
        for cp in cps:
            p = cp.pu
            u = p.unit
            tot_g = (
                (float(ag_l // u.aegir_deploy_aspd_div) * 0.008 if u.aegir_deploy_aspd_div > 0 else 0.0)
                + ((ag_l // u.aegir_deploy_atk_div) * 0.009 if u.aegir_deploy_atk_div > 0 else 0.0)
                + (min(0.50, (ag_l // u.aegir_slow_aura_div) * 0.01) * 0.35 if u.aegir_slow_aura_div > 0 else 0.0)
            )
            if tot_g > 0.0:
                c_src = (p.col, p.row)
                for nb in topo.adj4[c_src] | {c_src}:
                    ni = cell_to_idx.get(nb)
                    if ni is not None:
                        aegir_adj4_bonus[ni] = aegir_adj4_bonus.get(ni, 0.0) + tot_g

    mlynar_cells: set[tuple[int, int]] = set()
    sargon_cover_cnt: dict[tuple[int, int], int] = {}
    for cp in cps:
        u = cp.pu.unit
        if u.mlynar_true_aura_ratio > 0.0:
            mlynar_cells.update(cp.sk_route_hits)
            if leader_cells:
                mlynar_cells.update(cp.pu.skill_attack_cells & leader_cells)
        if sargon_stage >= 2 and u.is_sargon and u.periodic_skill_iv > 0.0:
            for c in cp.sk_route_hits:
                sargon_cover_cnt[c] = sargon_cover_cnt.get(c, 0) + 1

    # 5) 逐格精准评分
    fly_up_dps = 0.0
    fly_lo_dps = 0.0
    covered_fly_up: set[tuple[int, int]] = set()
    covered_fly_lo: set[tuple[int, int]] = set()
    total_killzone_dps_score = 0.0
    dps_w_on_cell: dict[tuple[int, int], float] = {c: 0.0 for c in front_blockers}
    total_eff_dps_w = 0.0

    min_u_blk_dist = min((tiles[c].dist_to_blue for c in u_blks), default=99.0)
    min_l_blk_dist = min((tiles[c].dist_to_blue for c in l_blks), default=99.0)
    unblocked_any_set = set(u_approach) | set(l_approach)

    for i, cp in enumerate(cps):
        p = cp.pu
        u = p.unit
        pr = profiles[i]
        cell = (p.col, p.row)
        tile = tiles[cell]
        sp = p.special_terrain
        is_healed = heal_cover_hps.get(cell, 0.0) > 0.0

        # 5a. 地形职责与护后排铁律
        if pr.is_pure_healer or (not u.is_melee):
            if tile.is_high:
                score += 18.0
            elif tile.is_sealed_ground:
                score += 15.0
            elif tile.on_route:
                if has_free_safe_tile:
                    score -= cfg.free_safe_unused_pen + pr.dps_weight * 20.0
                elif cell in unblocked_any_set or (not blocker_cells):
                    score -= cfg.upstream_route_ranged_pen + pr.dps_weight * 22.0
                else:
                    if cell == topo.unique_merge_cell and ctx.n_avail_real_blockers >= 1:
                        score -= cfg.steal_unique_merge_pen
                    else:
                        # 仅按所在分路判定是否位于对应分路阻挡者下游，避免双路图误罚安全下路后方格
                        in_u = cell in topo.upper_set
                        in_l = cell in topo.lower_set
                        if in_u and in_l:
                            safe_downstream = tile.dist_to_blue < min(min_u_blk_dist, min_l_blk_dist)
                        elif in_l:
                            safe_downstream = tile.dist_to_blue < min_l_blk_dist
                        elif in_u:
                            safe_downstream = tile.dist_to_blue < min_u_blk_dist
                        else:
                            safe_downstream = True
                        score -= cfg.downstream_route_ranged_pen if safe_downstream else 44.0
        else:
            if tile.is_sealed_ground:
                if u.is_defender or u.block >= 3:
                    score -= 95.0
                elif pr.wants_contact:
                    score -= 52.0
                elif u.liberator_mode:
                    score += 14.0
                else:
                    score -= 6.0
            elif tile.is_high:
                score += 8.0 if not pr.wants_contact else -25.0
            elif tile.on_route:
                if u.liberator_mode and cell in primary_choke_cells:
                    score -= 35.0
                elif pr.wants_contact and cell in primary_choke_cells:
                    score += 22.0 + pr.eff_tank * 1.4
                elif pr.is_real_blocker and cell in primary_choke_cells:
                    score += 12.0 + pr.eff_tank * 1.1
                if cell in front_blockers:
                    score += min(18.0, pr.eff_tank * 1.6)
                    if has_any_healer:
                        score += 18.0 if is_healed else -34.0
                elif cell in primary_choke_cells:
                    if is_healed:
                        score += 10.0
                    # 1-1/2-1/3-1 长手近战站在主坦身后且攻击范围覆盖主坦格 -> 免近战白打输出！
                    if cfg.melee_support_behind_bonus > 0.0 and pr.has_reach_melee and (cp.route_hits & front_blockers):
                        score += cfg.melee_support_behind_bonus * min(2.0, pr.dps_weight)

        # 5b. 4 种特殊地形
        if sp == "speedup":
            score += 10.0 if pr.is_pure_healer else (6.0 + pr.dps_weight * 11.5)
        elif sp == "hide":
            if pr.is_pure_healer or (not u.is_melee):
                score += 14.0 + ranged_ratio * 18.0 + (8.0 if (is_boss and (ranged_ratio > 0 or not cfg.ranged_threat_only_when_positive)) else 0.0)
            else:
                score += 4.0
        elif sp == "mire":
            score -= 22.0 if pr.is_pure_healer else (cfg.mire_base_pen + pr.dps_weight * 15.0)
        elif sp == "infection":
            self_sustain = (u.regen_flat >= 65.0) or (u.equip_lifesteal + u.skill_lifesteal >= 0.04)
            if is_healed or self_sustain:
                if pr.is_pure_healer:
                    score += 4.0 if (cell in p.attack_cells or self_sustain) else -18.0
                else:
                    score += 10.0 + pr.dps_weight * 18.0
            else:
                score -= (42.0 + pr.squishiness * 12.0) if (not u.is_melee or pr.is_pure_healer) else 24.0

        # 5c. 光环乘区
        eff_mult = 1.0
        if sp == "speedup":
            eff_mult *= (u.aspd + SPEEDUP_ASPD_ADD) / max(30.0, u.aspd)
        elif sp == "infection":
            eff_mult *= INFECTION_ATK * ((u.aspd + INFECTION_ASPD_ADD) / max(30.0, u.aspd))
        elif sp == "mire":
            eff_mult *= max(0.45, (u.aspd - 35.0) / max(30.0, u.aspd))

        if skillful_sources:
            best_sk_aspd = 0.0
            pc, pr_r = p.col, p.row
            for sc, sr, sv, wide in skillful_sources:
                ok = (max(abs(pc - sc), abs(pr_r - sr)) <= 1) if wide else ((abs(pc - sc) + abs(pr_r - sr)) <= 1)
                if ok and sv > best_sk_aspd:
                    best_sk_aspd = sv
            if best_sk_aspd > 0.0:
                eff_mult *= (u.aspd + best_sk_aspd) / max(50.0, u.aspd)
                score += pr.dps_weight * min(16.0, best_sk_aspd * 0.14)

        s_aspd = suit_bonus_by_cell.get(cell, 0.0)
        if s_aspd > 0.0:
            eff_mult *= (u.aspd + s_aspd) / max(50.0, u.aspd)
            score += pr.dps_weight * (s_aspd * 0.28)

        if vic_sources:
            vic_recv = 0.0
            pc, pr_r = p.col, p.row
            for si, sc, sr, sv in vic_sources:
                if si != i and max(abs(pc - sc), abs(pr_r - sr)) <= 1:
                    vic_recv += sv
            if vic_recv > 0.0:
                eff_mult *= (1.0 + min(2.0, vic_recv * 0.75))
                score += pr.dps_weight * min(32.0, vic_recv * 22.0)

        ag_b = aegir_adj4_bonus.get(i, 0.0)
        if ag_b > 0.0:
            eff_mult *= (1.0 + min(0.8, ag_b))
            score += pr.dps_weight * min(14.0, ag_b * 18.0)

        # 5d. 医疗与输出投射（只遍历预投影的 route_hits / sk_route_hits！）
        if pr.is_pure_healer:
            blk_cov_w = 0.0
            for bc in blocker_cells:
                if bc in p.attack_cells:
                    blk_cov_w += 26.0 if bc in front_blockers else 15.0
            rng_cov_cnt = 0
            inf_cov_cnt = 0
            for j, cpj in enumerate(cps):
                if j != i and (cpj.pu.col, cpj.pu.row) in p.attack_cells:
                    if (not cpj.pu.unit.is_melee) or cpj.pu.special_terrain == "infection":
                        rng_cov_cnt += 1
                    if cpj.pu.special_terrain == "infection":
                        inf_cov_cnt += 1
            score += blk_cov_w + rng_cov_cnt * 7.5 + inf_cov_cnt * 14.0
            if blk_cov_w == 0.0 and blocker_cells:
                score -= 48.0
        else:
            unit_eff_w = pr.dps_weight * eff_mult
            total_eff_dps_w += unit_eff_w
            base_cov = 0.0
            choke_cov = 0.0
            distant_bonus = 0.0
            pc, pr_r = p.col, p.row

            sk_active_w = pr.skill_uptime if pr.has_distinct_skill_range else 0.0
            base_share = 0.0 if (u.liberator_mode and pr.has_distinct_skill_range) else (1.0 - sk_active_w)

            for c in cp.route_hits:
                w = killzone_weights.get(c, 0.0)
                if w > 0.0:
                    dm = u.distant_dmg_mult if (u.distant_dmg_mult > 1.0 and (abs(c[0] - pc) + abs(c[1] - pr_r)) >= 3) else 1.0
                    nm = u.non_moving_atk_mult if (u.non_moving_atk_mult > 1.0 and c in primary_choke_cells) else 1.0
                    ml = 1.18 if (u.is_kazimierz and c in mlynar_cells) else 1.0
                    cw = w * dm * nm * ml
                    base_cov += cw
                    if c in primary_choke_cells:
                        choke_cov += cw
                        if base_share > 0.0 and c in dps_w_on_cell:
                            dps_w_on_cell[c] += unit_eff_w * base_share * dm * nm * ml
                    if dm > 1.0 and c in primary_choke_cells:
                        distant_bonus += (dm - 1.0) * 14.0 * pr.dps_weight

            if pr.has_distinct_skill_range and sk_active_w > 0.0:
                sk_cov = 0.0
                sk_choke = 0.0
                sk_share = 1.0 if u.liberator_mode else sk_active_w
                for c in cp.sk_route_hits:
                    w = killzone_weights.get(c, 0.0)
                    if w > 0.0:
                        dm = u.distant_dmg_mult if (u.distant_dmg_mult > 1.0 and (abs(c[0] - pc) + abs(c[1] - pr_r)) >= 3) else 1.0
                        cw = w * dm
                        sk_cov += cw
                        if c in primary_choke_cells:
                            sk_choke += cw
                            if c in dps_w_on_cell:
                                dps_w_on_cell[c] += unit_eff_w * sk_share * dm
                eff_cov = base_share * base_cov + sk_share * sk_cov
                eff_choke = base_share * choke_cov + sk_share * sk_choke
            else:
                eff_cov = base_cov
                eff_choke = choke_cov

            if eff_cov <= 1e-6 and cp.leader_cov == 0:
                score -= 55.0 + pr.dps_weight * 32.0
            elif eff_choke <= 1e-6 and primary_choke_cells and cp.leader_cov == 0:
                score -= (28.0 if is_boss else 8.0) * pr.dps_weight

            leader_fire = 0.0
            if leader_cells:
                if cp.leader_cov > 0:
                    l_basic_w = (
                        (0.0 if u.attacks_only_during_skill else (1.0 - sk_active_w))
                        if cp.leader_atk_hit
                        else 0.0
                    )
                    l_skill_w = (
                        (
                            1.0
                            if (u.liberator_mode or u.attacks_only_during_skill)
                            else max(sk_active_w, 0.35 if u.periodic_skill_iv > 0.0 else 0.0)
                        )
                        if cp.leader_sk_hit
                        else 0.0
                    )
                    l_frac = min(1.35, l_basic_w + l_skill_w)
                    l_hit_cells = (p.attack_cells | p.skill_attack_cells) & leader_cells
                    l_dm = 1.0
                    if u.distant_dmg_mult > 1.0 and l_hit_cells:
                        min_l_dist = min(abs(lc[0] - pc) + abs(lc[1] - pr_r) for lc in l_hit_cells)
                        if min_l_dist >= 3:
                            l_dm = u.distant_dmg_mult
                            distant_bonus += (l_dm - 1.0) * 16.0 * pr.dps_weight
                    l_nm = u.non_moving_atk_mult if u.non_moving_atk_mult > 1.0 else 1.0
                    l_ml = 1.18 if (u.is_kazimierz and not mlynar_cells.isdisjoint(l_hit_cells)) else 1.0
                    leader_fire = unit_eff_w * (52.0 * cp.leader_cov + 40.0 * l_frac) * l_dm * l_nm * l_ml
                elif i < len(can_hit_leader) and can_hit_leader[i]:
                    # 驻场静止首领关：本干员有合法落位能打到首领却未覆盖，施加强惩罚避免背对或够不到首领
                    in_front_block = cell in front_blockers
                    miss_scale = 0.45 if in_front_block else 1.0
                    score -= (48.0 + pr.dps_weight * 44.0) * miss_scale

            unit_fire = unit_eff_w * (eff_cov * 3.8 + eff_choke * (4.2 if is_boss else 2.2)) + leader_fire
            total_killzone_dps_score += unit_fire
            score += unit_fire + distant_bonus

            if u.incantation_medic:
                score += sum(1 for bc in blocker_cells if bc in p.attack_cells) * 11.0

            if has_flying and (u.anti_air or u.skill_anti_air):
                fu = cp.fly_up_hits
                fl = cp.fly_lo_hits
                if fu:
                    covered_fly_up.update(fu)
                if fl:
                    covered_fly_lo.update(fl)
                aa_scale = 0.55 if (u.skill_anti_air and not u.anti_air) else 1.0
                fly_up_dps += len(fu) * unit_eff_w * aa_scale
                fly_lo_dps += len(fl) * unit_eff_w * aa_scale

        # 5e. 个人空间联动
        if u.front_ally_sp_on_skill > 0.0:
            fi = cell_to_idx.get(front_cell_of(p.col, p.row, p.facing))
            if fi is not None:
                fu_spec = cps[fi].pu.unit
                score += (18.0 + profiles[fi].dps_weight * 10.0) if (fu_spec.periodic_skill_iv > 0.0 and not fu_spec.sp_on_attack) else 5.0

        if u.witness_stun_8adj:
            score += len((topo.adj8[cell] | {cell}) & primary_choke_cells) * (10.0 + pr.stacker_val * 6.0)
            bi = cell_to_idx.get(behind_cell_of(p.col, p.row, p.facing))
            if bi is not None and pr.stacker_val > 0.0:
                score += 14.0 * pr.stacker_val

        if u.name == "凛御银灰" and round_num <= 14:
            fi = cell_to_idx.get(front_cell_of(p.col, p.row, p.facing))
            if fi is not None:
                fn = cps[fi].pu.unit.name
                if fn in KJERAG_SKILLFUL_STACKERS:
                    score += 26.0 * (1.0 if round_num <= 12 else 0.4)
                elif profiles[fi].is_stacker:
                    score += 10.0

        if u.name == "Mon3tr" and round_num <= 13:
            m3_val = 0.0
            for nb in topo.adj8[cell]:
                ni = cell_to_idx.get(nb)
                if ni is not None and profiles[ni].stacker_val > 0.0:
                    m3_val += profiles[ni].stacker_val * (10.0 if u.elite else 6.0)
            score += min(28.0, m3_val)

        if u.name == "旅骨" and round_num <= 13:
            fi = cell_to_idx.get(front_cell_of(p.col, p.row, p.facing))
            if fi is not None:
                score += ctx.sell_vals.get(cps[fi].pu.unit.name, 1) * (5.0 if u.elite else 3.0)

        if u.witness_aegir_deploy_in_range and round_num <= 14:
            allies_in_rng = sum((2.0 if cpj.pu.unit.is_aegir else 1.0) for cpj in cps if (cpj.pu.col, cpj.pu.row) in p.attack_cells)
            score += allies_in_rng * (4.5 if round_num <= 12 else 1.5)

        if u.aegir_death_sp_8adj > 0.0:
            aegir_adj = sum(
                1 for nb in topo.adj8[cell]
                if (ni := cell_to_idx.get(nb)) is not None and cps[ni].pu.unit.is_aegir and cps[ni].pu.unit.periodic_skill_iv > 0.0
            )
            score += aegir_adj * 7.5

        if u.skill_hit_heal_ratio > 0.0:
            score += sum(1 for nb in topo.adj8[cell] if nb in blocker_cells) * 7.0

        if u.witness_freeze or u.witness_kill_in_range or u.leithanien_drum_sp > 0.0 or u.kill_reduce_redeploy_sec > 0.0:
            cov_r = (cp.route_hits | cp.sk_route_hits) if pr.has_distinct_skill_range else cp.route_hits
            w_scale = (
                (12.0 * pr.stacker_val if (u.witness_freeze or u.witness_kill_in_range) else 0.0)
                + (8.0 if u.leithanien_drum_sp > 0.0 else 0.0)
                + (6.0 if u.kill_reduce_redeploy_sec > 0.0 else 0.0)
            )
            score += len(cov_r & primary_choke_cells) * w_scale

        if u.witness_elem_burst_mode == "adj8":
            score += len((topo.adj8[cell] | {cell}) & primary_choke_cells) * (10.0 * max(0.3, pr.stacker_val))
        elif u.witness_elem_burst_mode == "range":
            cov_r = (cp.route_hits | cp.sk_route_hits) if pr.has_distinct_skill_range else cp.route_hits
            score += len(cov_r & primary_choke_cells) * (10.0 * max(0.3, pr.stacker_val))

        if u.irene_kill_sp_12 > 0.0:
            score += sum(1 for c in primary_choke_cells if topo.manhat_dist[(cell, c)] <= 2) * 8.5

        if u.reveals_invis:
            cov_r = (cp.route_hits | cp.sk_route_hits) if pr.has_distinct_skill_range else cp.route_hits
            score += cp.hide_route_hits * 12.0 + len(cov_r & primary_choke_cells) * 5.0

    # 6) 温和孤立卡怪惩罚 & 物理 Boss 输出窗（不歪曲对空/光环！）
    denom_dps = max(0.5, total_eff_dps_w)
    if front_blockers:
        if cfg.use_gentle_conc:
            for fb in front_blockers:
                fr = min(1.0, dps_w_on_cell.get(fb, 0.0) / denom_dps)
                if fr < cfg.isolated_thresh:
                    score -= (cfg.isolated_thresh + 0.04 - fr) * cfg.isolated_pen_scale
        if is_boss and cfg.use_boss_dps_product and l_blks and len(topo.lower_seq) >= 2:
            l0_frac = min(1.0, dps_w_on_cell.get(l_blks[0], 0.0) / denom_dps)
            early_frac = 1.0 - (l_first / float(len(topo.lower_seq) - 1))
            score += early_frac * (0.35 + 0.65 * l0_frac) * cfg.boss_uptime_weight

    # 7) 团队协同与对空双线
    aura_targets = primary_choke_cells | leader_cells if leader_cells else primary_choke_cells
    for a_cells, d_val in aura_list:
        if a_cells & aura_targets:
            score += d_val * min(45.0, total_killzone_dps_score * 0.22 + 12.0)

    if sargon_stage >= 2 and sargon_cover_cnt:
        qs_score = 0.0
        for c, cnt in sargon_cover_cnt.items():
            if c in primary_choke_cells:
                qs_score += cnt * 9.0
            elif c in killzone_weights:
                qs_score += cnt * 3.0
        score += min(65.0, qs_score)

    if has_flying:
        fly_scale = 1.0 + ctx.preview.flying_ratio * 1.65
        score += (len(covered_fly_up) * 4.5 + len(covered_fly_lo) * 4.5) * fly_scale
        score += (min(fly_up_dps, fly_lo_dps) * cfg.fly_min_lane_weight + max(fly_up_dps, fly_lo_dps) * 1.4) * fly_scale
        if topo.upper_fly and not covered_fly_up:
            score -= 38.0 * fly_scale
        if topo.lower_fly and not covered_fly_lo:
            score -= 38.0 * fly_scale

    # 8) 敌方远程「未阻挡就近索敌」几何保护
    threat_ranged = (ranged_ratio > 1e-6) if cfg.ranged_threat_only_when_positive else (ranged_ratio >= 0.08 or is_boss)
    if threat_ranged and (u_approach or l_approach):
        rng_rad = 4.2 if is_boss else 2.85
        ranged_pen_weight = (18.0 if is_boss else (26.0 * max(0.18, ranged_ratio)))
        visible_ops: list[tuple[int, tuple[int, int], bool, float]] = []
        for i, cp in enumerate(cps):
            p = cp.pu
            if p.special_terrain == "hide":
                continue
            if ctx.sira_stealth_active and p.unit.is_siracusa:
                continue
            is_shield = profiles[i].is_real_blocker or (p.unit.is_melee and profiles[i].eff_tank >= 4.0)
            visible_ops.append((i, (p.col, p.row), is_shield, profiles[i].squishiness))

        if visible_ops:
            exposed_pen = 0.0
            euclid = topo.euclid_dist
            for lane_app, l_w in ((l_approach, 1.3 if is_boss else 1.0), (u_approach, 0.45 if is_boss else 1.0)):
                for cell in lane_app:
                    best_d = rng_rad
                    tgt_idx = -1
                    tgt_is_shield = True
                    tgt_sq = 0.0
                    for oi, ocell, is_sh, sq in visible_ops:
                        d = euclid[(cell, ocell)]
                        if d <= best_d + 1e-6:
                            best_d = d
                            tgt_idx = oi
                            tgt_is_shield = is_sh
                            tgt_sq = sq
                    if tgt_idx >= 0 and (not tgt_is_shield):
                        t_cell = (cps[tgt_idx].pu.col, cps[tgt_idx].pu.row)
                        healed_fac = 0.55 if heal_cover_hps.get(t_cell, 0.0) > 0.0 else 1.25
                        exposed_pen += l_w * tgt_sq * healed_fac
            score -= exposed_pen * ranged_pen_weight * 0.42

    # 9) 阿戈尔精确 BFS 吞噬链
    if aegir_stage >= 1:
        score += _eval_aegir_devour_chain(cps, profiles, aegir_stage)

    return score


# ---------------------------------------------------------------------------
# 阶段 1：多锚点构造种子生成器
# ---------------------------------------------------------------------------
def _best_cp_quick(
    ctx: WaveContext,
    u_idx: int,
    cell: tuple[int, int],
    choke_cells: set[tuple[int, int]],
    blocker_cells: set[tuple[int, int]],
    all_occ: set[tuple[int, int]],
) -> CachedPlacement:
    pr = ctx.profiles[u_idx]
    u = ctx.units[u_idx]
    best_cp: CachedPlacement | None = None
    best_sc = -1e9
    for f in ctx.useful_facings[(u_idx, cell)]:
        cp = ctx.cp_cache[(u_idx, cell, f)]
        sc = 0.05 if f == "right" else 0.0
        if pr.is_pure_healer:
            sc += len(cp.pu.attack_cells & blocker_cells) * 26.0 + len(cp.pu.attack_cells & all_occ) * 8.0
        else:
            sc += len(cp.route_hits & choke_cells) * 18.0 + len(cp.route_hits) * 4.5
            if pr.has_distinct_skill_range:
                sc += len(cp.sk_route_hits & choke_cells) * 14.0 + len(cp.sk_route_hits) * 3.0
            if ctx.leader_cells and cp.leader_cov > 0:
                sc += cp.leader_cov * 95.0 + (24.0 if cp.leader_atk_hit else 0.0) + (20.0 if cp.leader_sk_hit else 0.0)
            if ctx.has_flying and (u.anti_air or u.skill_anti_air):
                sc += (len(cp.fly_up_hits) + len(cp.fly_lo_hits)) * 8.5
            if u.incantation_medic:
                sc += len(cp.pu.attack_cells & blocker_cells) * 9.0
        if u.front_ally_sp_on_skill > 0.0 and front_cell_of(cell[0], cell[1], f) in all_occ:
            sc += 18.0
        if sc > best_sc:
            best_sc = sc
            best_cp = cp
    assert best_cp is not None
    return best_cp


def _construct_seed_from_anchor(
    ctx: WaveContext,
    anchor: tuple[tuple[int, int], ...],
    *,
    strict_tile_only: bool,
    guard_enabled: bool,
    locked_idx_to_cp: dict[int, CachedPlacement] | None = None,
    extra_occupied: set[tuple[int, int]] | None = None,
) -> list[CachedPlacement]:
    n = len(ctx.units)
    tiles = ctx.map_data.tiles
    topo = ctx.topo
    profiles = ctx.profiles
    locked = locked_idx_to_cp or {}
    assigned: dict[int, CachedPlacement] = dict(locked)
    occupied: set[tuple[int, int]] = {(cp.pu.col, cp.pu.row) for cp in locked.values()}
    if extra_occupied:
        occupied.update(extra_occupied)
    blocker_cells: set[tuple[int, int]] = {
        (cp.pu.col, cp.pu.row)
        for idx, cp in locked.items()
        if (not cp.pu.is_high) and (not cp.pu.is_sealed_ground) and tiles[(cp.pu.col, cp.pu.row)].on_route and profiles[idx].is_real_blocker
    }
    choke_set: set[tuple[int, int]] = set(anchor) | blocker_cells
    is_boss = ctx.is_boss
    has_flying = ctx.has_flying

    rem_blockers = [i for i in range(n) if i not in assigned and profiles[i].is_real_blocker]
    rem_blockers.sort(
        key=lambda i: (1 if profiles[i].wants_contact else 0, profiles[i].eff_tank, ctx.units[i].block, profiles[i].eff_dps),
        reverse=True,
    )
    rem_healers = [i for i in range(n) if i not in assigned and profiles[i].is_pure_healer]
    rem_healers.sort(key=lambda i: profiles[i].eff_hps, reverse=True)
    rem_dps = [i for i in range(n) if i not in assigned and i not in rem_blockers and i not in rem_healers]
    rem_dps.sort(
        key=lambda i: (1 if (has_flying and ctx.units[i].anti_air) else 0, profiles[i].eff_dps, profiles[i].debuff_aura_val),
        reverse=True,
    )

    n_non_melee_rem = sum(1 for i in range(n) if i not in assigned and (not ctx.units[i].is_melee or profiles[i].is_pure_healer))
    free_safe = sum(1 for c in topo.safe_tiles if c not in occupied)
    conserve_safe = free_safe <= n_non_melee_rem + 1

    anchor_queue = [c for c in anchor if c not in occupied and c in tiles]
    anchor_center = anchor[0] if anchor else (topo.route_tiles[0] if topo.route_tiles else (0, 3))

    for bi_rank, idx in enumerate(rem_blockers):
        u = ctx.units[idx]
        pr = profiles[idx]
        chosen: CachedPlacement | None = None

        if bi_rank < len(anchor_queue):
            ac = anchor_queue[bi_rank]
            if (idx, ac, "right") in ctx.cp_cache and (not (strict_tile_only and guard_enabled and _triggers_env_guard(ctx, idx, ac, occupied))):
                chosen = _best_cp_quick(ctx, idx, ac, choke_set, blocker_cells, occupied)

        if chosen is None:
            best_sc = -1e9
            best_c: tuple[int, int] | None = None
            u_cov = any(bc in topo.upper_set for bc in blocker_cells)
            l_cov = any(bc in topo.lower_set for bc in blocker_cells)
            for cell in ctx.legal_tiles[idx]:
                if cell in occupied:
                    continue
                if strict_tile_only and guard_enabled and _triggers_env_guard(ctx, idx, cell, occupied):
                    continue
                tile = tiles[cell]
                if tile.on_route:
                    d_anc = topo.euclid_dist[(cell, anchor_center)]
                    sc = 42.0 - d_anc * 10.5 + tile.route_hits * 9.0 + topo.tile_support.get(cell, 0.0) * 1.6
                    if tile.dist_to_blue <= tiles[anchor_center].dist_to_blue:
                        sc += 8.0
                    if topo.has_two_lanes:
                        if (not l_cov) and cell in topo.lower_set:
                            sc += 42.0
                        if (not u_cov) and cell in topo.upper_set:
                            sc += 36.0
                elif tile.is_sealed_ground:
                    sc = -65.0 if (u.is_defender or u.block >= 3 or pr.wants_contact or conserve_safe) else (12.0 - topo.euclid_dist[(cell, anchor_center)] * 5.0)
                else:
                    sc = -25.0
                if tile.special_terrain == "mire":
                    sc -= 20.0
                elif tile.special_terrain == "speedup":
                    sc += 8.0
                elif tile.special_terrain == "infection" and (not ctx.has_any_healer) and u.regen_flat < 60.0:
                    sc -= 22.0
                if sc > best_sc:
                    best_sc = sc
                    best_c = cell
            if best_c is not None:
                chosen = _best_cp_quick(ctx, idx, best_c, choke_set, blocker_cells, occupied)

        if chosen is not None:
            assigned[idx] = chosen
            cc = (chosen.pu.col, chosen.pu.row)
            occupied.add(cc)
            if (not chosen.pu.is_high) and (not chosen.pu.is_sealed_ground) and tiles[cc].on_route:
                blocker_cells.add(cc)
                choke_set.add(cc)

    reserved_healer_cell: tuple[int, int] | None = None
    reserved_heal_cells: frozenset[tuple[int, int]] = frozenset()
    if rem_healers and blocker_cells:
        h_idx = rem_healers[0]
        best_hs = -1e9
        for cell in ctx.legal_tiles[h_idx]:
            if cell in occupied:
                continue
            if strict_tile_only and guard_enabled and _triggers_env_guard(ctx, h_idx, cell, occupied):
                continue
            tile = tiles[cell]
            cp = _best_cp_quick(ctx, h_idx, cell, choke_set, blocker_cells, occupied)
            hit_b = len(cp.pu.attack_cells & blocker_cells)
            if hit_b == 0:
                continue
            hs = hit_b * 30.0 + (24.0 if tile.is_high else (19.0 if tile.is_sealed_ground else -28.0))
            if tile.special_terrain == "hide":
                hs += 14.0
            elif tile.special_terrain == "speedup":
                hs += 10.0
            elif tile.special_terrain == "mire":
                hs -= 22.0
            if hs > best_hs:
                best_hs = hs
                reserved_healer_cell = cell
                reserved_heal_cells = cp.pu.attack_cells

    min_blk_dist = min((tiles[c].dist_to_blue for c in blocker_cells), default=0.0)
    max_blk_col = max((c[0] for c in blocker_cells), default=3)
    for idx in rem_dps:
        u = ctx.units[idx]
        pr = profiles[idx]
        best_cp: CachedPlacement | None = None
        best_sc = -1e9
        has_free_s_now = any(c not in occupied for c in topo.safe_tiles)
        for cell in ctx.legal_tiles[idx]:
            if cell in occupied:
                continue
            if strict_tile_only and guard_enabled and _triggers_env_guard(ctx, idx, cell, occupied):
                continue
            tile = tiles[cell]
            cp = _best_cp_quick(ctx, idx, cell, choke_set, blocker_cells, occupied)
            sc = 0.0
            if reserved_healer_cell is not None and cell == reserved_healer_cell:
                sc -= 30.0
            if not u.is_melee:
                if tile.is_high:
                    sc += 36.0
                elif tile.is_sealed_ground:
                    sc += 31.0
                elif tile.on_route:
                    if has_free_s_now:
                        sc -= 95.0
                    elif cell == topo.unique_merge_cell and ctx.n_avail_real_blockers >= 1:
                        sc -= 55.0
                    else:
                        sc += -8.0 if (blocker_cells and tile.dist_to_blue < min_blk_dist) else -65.0
                if (not ctx.cfg.ranged_threat_only_when_positive) or ctx.ranged_ratio > 1e-6:
                    if not (ctx.leader_cells and cp.leader_cov > 0):
                        if cell[0] <= max_blk_col:
                            sc += 7.0
                        elif cell[0] > max_blk_col + 1:
                            sc -= 10.0 * (cell[0] - max_blk_col - 1)
            else:
                if tile.is_sealed_ground:
                    sc += 18.0
                elif tile.on_route:
                    sc += 12.0 - topo.euclid_dist[(cell, anchor_center)] * 4.5

            sp = tile.special_terrain
            if sp == "speedup":
                sc += 12.0 + pr.dps_weight * 6.5
            elif sp == "hide":
                sc += 16.0
            elif sp == "mire":
                sc -= 20.0
            elif sp == "infection":
                sc += (14.0 + pr.dps_weight * 8.0) if ((cell in reserved_heal_cells) or u.regen_flat >= 65.0) else -30.0

            cov_r = (cp.route_hits | cp.sk_route_hits) if pr.has_distinct_skill_range else cp.route_hits
            sc += len(cov_r & choke_set) * (22.0 if is_boss else 14.0) + len(cov_r) * 4.5
            if ctx.leader_cells and cp.leader_cov > 0:
                sc += cp.leader_cov * 110.0 + (26.0 if cp.leader_atk_hit else 0.0) + (22.0 if cp.leader_sk_hit else 0.0)
            if u.distant_dmg_mult > 1.0 and choke_set:
                if any(topo.manhat_dist[(cell, c)] >= 3 for c in (cov_r & choke_set)):
                    sc += 18.0
            if has_flying and (u.anti_air or u.skill_anti_air):
                sc += (len(cp.fly_up_hits) + len(cp.fly_lo_hits)) * 9.0
            if sc > best_sc:
                best_sc = sc
                best_cp = cp
        if best_cp is not None:
            assigned[idx] = best_cp
            occupied.add((best_cp.pu.col, best_cp.pu.row))

    for idx in rem_healers:
        best_cp = None
        best_sc = -1e9
        has_free_s_now = any(c not in occupied for c in topo.safe_tiles)
        for cell in ctx.legal_tiles[idx]:
            if cell in occupied:
                continue
            if strict_tile_only and guard_enabled and _triggers_env_guard(ctx, idx, cell, occupied):
                continue
            tile = tiles[cell]
            cp = _best_cp_quick(ctx, idx, cell, choke_set, blocker_cells, occupied)
            if tile.is_high:
                sc = 34.0
            elif tile.is_sealed_ground:
                sc = 28.0
            else:
                sc = -95.0 if has_free_s_now else (-8.0 if (blocker_cells and tile.dist_to_blue < min_blk_dist) else -60.0)
            sc += len(cp.pu.attack_cells & blocker_cells) * 28.0 + len(cp.pu.attack_cells & occupied) * 9.0
            if tile.special_terrain == "hide":
                sc += 15.0
            elif tile.special_terrain == "speedup":
                sc += 12.0
            elif tile.special_terrain == "mire":
                sc -= 20.0
            if sc > best_sc:
                best_sc = sc
                best_cp = cp
        if best_cp is not None:
            assigned[idx] = best_cp
            occupied.add((best_cp.pu.col, best_cp.pu.row))

    cells_ordered: list[tuple[int, int]] = []
    for i in range(n):
        if i in assigned:
            cells_ordered.append((assigned[i].pu.col, assigned[i].pu.row))
        else:
            occ = set(cells_ordered)
            fb = next((c for c in ctx.legal_tiles[i] if c not in occ), topo.all_tiles[0])
            cells_ordered.append(fb)

    if strict_tile_only:
        return _realize_cp_sequence_fast(ctx, cells_ordered, guard_enabled=guard_enabled)
    out: list[CachedPlacement] = []
    occ_f = set(occupied)
    for i in range(n):
        if i in assigned:
            out.append(assigned[i])
        else:
            fb = next((c for c in ctx.legal_tiles[i] if c not in occ_f), None)
            if fb is not None:
                occ_f.add(fb)
                out.append(_best_cp_quick(ctx, i, fb, choke_set, blocker_cells, occ_f))
    return out


# ---------------------------------------------------------------------------
# 阶段 2：极速 1-opt 移位 + 2-opt 换位 + 朝向精修
# ---------------------------------------------------------------------------
def _refine_layout_full(
    ctx: WaveContext,
    cps_init: list[CachedPlacement],
    *,
    locked_indices: set[int],
    extra_occupied: set[tuple[int, int]] | None = None,
    max_passes: int = 2,
) -> tuple[list[CachedPlacement], float]:
    cur = list(cps_init)
    cur_sc = score_layout_cp(ctx, cur)
    n = len(cur)
    if n == 0:
        return cur, cur_sc

    profiles = ctx.profiles
    cp_cache = ctx.cp_cache
    useful_f = ctx.useful_facings
    ext_occ = extra_occupied or set()
    movable = [i for i in range(n) if i not in locked_indices]
    movable.sort(key=lambda i: (profiles[i].eff_dps + profiles[i].eff_hps * 1.2 + profiles[i].eff_tank * 40.0), reverse=True)

    for _ in range(max_passes):
        improved = False

        # (A) 1-opt 移位 + 有效非空朝向精修
        for i in movable:
            occ_other = {(cur[j].pu.col, cur[j].pu.row) for j in range(n) if j != i} | ext_occ
            best_cp = cur[i]
            best_sc = cur_sc
            for cell in ctx.legal_tiles[i]:
                if cell in occ_other:
                    continue
                for f in useful_f[(i, cell)]:
                    cand_cp = cp_cache[(i, cell, f)]
                    cur[i] = cand_cp
                    sc = score_layout_cp(ctx, cur)
                    if sc > best_sc + 1e-5:
                        best_sc = sc
                        best_cp = cand_cp
            cur[i] = best_cp
            if best_sc > cur_sc + 1e-5:
                cur_sc = best_sc
                improved = True

        # (B) 2-opt 换位精修
        m_len = len(movable)
        for a_k in range(m_len):
            i = movable[a_k]
            for b_k in range(a_k + 1, m_len):
                j = movable[b_k]
                cpi, cpj = cur[i], cur[j]
                ci = (cpi.pu.col, cpi.pu.row)
                cj = (cpj.pu.col, cpj.pu.row)
                if (i, cj, "right") not in cp_cache or (j, ci, "right") not in cp_cache:
                    continue
                ui_f = useful_f[(i, cj)]
                uj_f = useful_f[(j, ci)]
                cur[j] = cp_cache[(j, ci, uj_f[0])]
                best_i_cp = cp_cache[(i, cj, ui_f[0])]
                best_i_sc = -1e18
                for fi in ui_f:
                    c_cand = cp_cache[(i, cj, fi)]
                    cur[i] = c_cand
                    s = score_layout_cp(ctx, cur)
                    if s > best_i_sc:
                        best_i_sc = s
                        best_i_cp = c_cand
                cur[i] = best_i_cp
                best_j_cp = cp_cache[(j, ci, uj_f[0])]
                best_j_sc = -1e18
                for fj in uj_f:
                    c_cand = cp_cache[(j, ci, fj)]
                    cur[j] = c_cand
                    s = score_layout_cp(ctx, cur)
                    if s > best_j_sc:
                        best_j_sc = s
                        best_j_cp = c_cand
                if best_j_sc > cur_sc + 1e-5:
                    cur[i], cur[j] = best_i_cp, best_j_cp
                    cur_sc = best_j_sc
                    improved = True
                else:
                    cur[i], cur[j] = cpi, cpj

        if not improved:
            break

    return cur, cur_sc


def _refine_layout_tile_only(
    ctx: WaveContext,
    cells_init: list[tuple[int, int]],
    *,
    guard_enabled: bool,
    max_passes: int = 2,
) -> tuple[list[tuple[int, int]], list[CachedPlacement], float]:
    cur_cells = list(cells_init)
    cur_cps = _realize_cp_sequence_fast(ctx, cur_cells, guard_enabled=guard_enabled)
    cur_sc = score_layout_cp(ctx, cur_cps)
    n = len(ctx.units)
    if n == 0:
        return cur_cells, cur_cps, cur_sc

    profiles = ctx.profiles
    cp_cache = ctx.cp_cache
    order = list(range(n))
    order.sort(key=lambda i: (profiles[i].eff_dps + profiles[i].eff_hps * 1.2 + profiles[i].eff_tank * 40.0), reverse=True)

    for _ in range(max_passes):
        improved = False

        for i in order:
            occ_other = {cur_cells[j] for j in range(n) if j != i}
            occ_before_i = {cur_cells[j] for j in range(i)}
            best_cell = cur_cells[i]
            best_cps = cur_cps
            best_sc = cur_sc
            prefix_i = cur_cps
            for cell in ctx.legal_tiles[i]:
                if cell in occ_other or cell == cur_cells[i]:
                    continue
                if guard_enabled and _triggers_env_guard(ctx, i, cell, occ_before_i):
                    continue
                cand_cells = list(cur_cells)
                cand_cells[i] = cell
                cand_cps = _realize_cp_sequence_fast(
                    ctx, cand_cells, guard_enabled=guard_enabled, prefix_cps=prefix_i, start_idx=i
                )
                sc = score_layout_cp(ctx, cand_cps)
                if sc > best_sc + 1e-5:
                    best_sc = sc
                    best_cell = cell
                    best_cps = cand_cps
            if best_cell != cur_cells[i]:
                cur_cells[i] = best_cell
                cur_cps = best_cps
                cur_sc = best_sc
                improved = True

        for a_k in range(n):
            i = order[a_k]
            for b_k in range(a_k + 1, n):
                j = order[b_k]
                ci, cj = cur_cells[i], cur_cells[j]
                if (i, cj, "right") not in cp_cache or (j, ci, "right") not in cp_cache:
                    continue
                cand_cells = list(cur_cells)
                cand_cells[i], cand_cells[j] = cj, ci
                s_idx = i if i < j else j
                cand_cps = _realize_cp_sequence_fast(
                    ctx, cand_cells, guard_enabled=guard_enabled, prefix_cps=cur_cps, start_idx=s_idx
                )
                sc = score_layout_cp(ctx, cand_cps)
                if sc > cur_sc + 1e-5:
                    cur_cells = cand_cells
                    cur_cps = cand_cps
                    cur_sc = sc
                    improved = True

        if not improved:
            break

    final_cells = [(cp.pu.col, cp.pu.row) for cp in cur_cps]
    if len(final_cells) == n:
        cur_cells = final_cells
    return cur_cells, cur_cps, cur_sc


# ---------------------------------------------------------------------------
# 对外统一公开接口
# ---------------------------------------------------------------------------
def _map_placed_to_unit_cells(units: list[CombatUnitSpec], placed: tuple[PlacedUnit, ...]) -> list[tuple[int, int]] | None:
    if len(placed) != len(units):
        return None
    by_name: dict[str, list[tuple[int, int]]] = {}
    for p in placed:
        by_name.setdefault(p.unit.name, []).append((p.col, p.row))
    mapped: list[tuple[int, int]] = []
    for u in units:
        q = by_name.get(u.name)
        if not q:
            return None
        mapped.append(q.pop(0))
    return mapped


def plan_wave_tiles_for_env(
    *,
    map_data: MapData,
    units: list[CombatUnitSpec],
    preview: WavePreview,
    public_ctx: dict[str, Any] | None = None,
    variant: str = "default",
    strict_tile_only: bool = True,
    guard_enabled: bool = False,
) -> dict[int, tuple[int, int]]:
    """V7/V8 逐格摆位公开接口（返回 step_idx -> (col, row)，严格公开信息、零作弊、零神经网络）。"""
    if not units:
        return {}
    cfg = PRESETS.get(variant, PRESETS["default"])
    ctx = _build_wave_context(map_data, units, preview, public_ctx or {}, cfg)
    anchors = ctx.topo.anchors_boss if ctx.is_boss else ctx.topo.anchors_normal

    seed_cell_lists: list[list[tuple[int, int]]] = []
    seen_sigs: set[tuple[tuple[int, int], ...]] = set()

    def _add_seed(cells: list[tuple[int, int]] | None) -> None:
        if not cells or len(cells) != len(units):
            return
        sig = tuple(cells)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            seed_cell_lists.append(cells)

    for anc in anchors:
        cps = _construct_seed_from_anchor(ctx, anc, strict_tile_only=True, guard_enabled=guard_enabled)
        if len(cps) == len(units):
            _add_seed([(cp.pu.col, cp.pu.row) for cp in cps])

    for pos in (("boss_push", "blue_turtle", "balanced") if ctx.is_boss else ("blue_turtle", "balanced")):
        tp = TacticalPlacer.place(map_data, units, posture=pos, has_flying=ctx.has_flying)
        _add_seed(_map_placed_to_unit_cells(units, tp.placed))

    if not seed_cell_lists:
        return {}

    scored_seeds: list[tuple[float, list[tuple[int, int]]]] = []
    for cells in seed_cell_lists:
        cps = _realize_cp_sequence_fast(ctx, cells, guard_enabled=guard_enabled)
        scored_seeds.append((score_layout_cp(ctx, cps), cells))
    scored_seeds.sort(key=lambda x: x[0], reverse=True)

    best_cells = scored_seeds[0][1]
    best_sc = -1e18
    for _, sc_cells in scored_seeds[: cfg.top_k]:
        ref_cells, _ref_cps, ref_sc = _refine_layout_tile_only(
            ctx, sc_cells, guard_enabled=guard_enabled, max_passes=cfg.max_passes
        )
        if ref_sc > best_sc:
            best_sc = ref_sc
            best_cells = ref_cells

    return {i: best_cells[i] for i in range(len(best_cells))}


def plan_wave_full(
    *,
    map_data: MapData,
    units: list[CombatUnitSpec],
    preview: WavePreview,
    public_ctx: dict[str, Any] | None = None,
    locked_board: dict[tuple[int, int], str] | None = None,
    locked_facings: dict[tuple[int, int], str] | None = None,
    locked_elites: dict[tuple[int, int], bool] | None = None,
    variant: str = "default",
) -> tuple[PlacedUnit, ...]:
    """全自由 (col, row, facing) 纯规则摆位接口（兼容 combat_sim 与实机 MAA 的占位、朝向和精锐状态）。"""
    if not units:
        return ()
    cfg = PRESETS.get(variant, PRESETS["default"])
    ctx = _build_wave_context(map_data, units, preview, public_ctx or {}, cfg)
    topo = ctx.topo

    locked_idx_to_cp: dict[int, CachedPlacement] = {}
    extra_occupied: set[tuple[int, int]] = set()
    if locked_board:
        used_idx: set[int] = set()
        for (lc, lr), lname in locked_board.items():
            if (lc, lr) not in map_data.tiles:
                continue
            cands = [
                i for i, u in enumerate(units)
                if i not in used_idx and u.name == lname and (i, (lc, lr), "right") in ctx.cp_cache
            ]
            want_elite = (locked_elites or {}).get((lc, lr))
            m_idx = cands[0] if cands else None
            if isinstance(want_elite, bool):
                m_idx = next((i for i in cands if units[i].elite == want_elite), m_idx)
            if m_idx is not None:
                lf = (locked_facings or {}).get((lc, lr))
                if lf in FACINGS and (m_idx, (lc, lr), lf) in ctx.cp_cache:
                    locked_idx_to_cp[m_idx] = ctx.cp_cache[(m_idx, (lc, lr), lf)]
                else:
                    locked_idx_to_cp[m_idx] = _best_cp_quick(
                        ctx, m_idx, (lc, lr), set(topo.merge_set or topo.route_tiles[:2]), set(), set(locked_board.keys())
                    )
                used_idx.add(m_idx)
            else:
                extra_occupied.add((lc, lr))
    locked_indices = set(locked_idx_to_cp.keys())

    anchors = topo.anchors_boss if ctx.is_boss else topo.anchors_normal
    candidates: list[tuple[float, list[CachedPlacement]]] = []
    partial_best: list[CachedPlacement] = []
    seen_sigs: set[tuple[tuple[int, int], ...]] = set()

    for anc in anchors:
        cps = _construct_seed_from_anchor(
            ctx, anc, strict_tile_only=False, guard_enabled=False,
            locked_idx_to_cp=locked_idx_to_cp, extra_occupied=extra_occupied,
        )
        if len(cps) != len(units):
            if len(cps) > len(partial_best):
                partial_best = cps
            continue
        sig = tuple((cp.pu.col, cp.pu.row) for cp in cps)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        candidates.append((score_layout_cp(ctx, cps), cps))

    if not locked_indices and not extra_occupied:
        for pos in (("boss_push", "blue_turtle", "balanced") if ctx.is_boss else ("blue_turtle", "balanced")):
            tp = TacticalPlacer.place(map_data, units, posture=pos, has_flying=ctx.has_flying)
            if len(tp.placed) == len(units):
                by_name: dict[str, list[PlacedUnit]] = {}
                for p in tp.placed:
                    by_name.setdefault(p.unit.name, []).append(p)
                ordered_cps: list[CachedPlacement] = []
                ok = True
                for i, u in enumerate(units):
                    q = by_name.get(u.name)
                    if not q:
                        ok = False
                        break
                    p_m = q.pop(0)
                    cp_m = ctx.cp_cache.get((i, (p_m.col, p_m.row), p_m.facing))
                    if cp_m is None:
                        ok = False
                        break
                    ordered_cps.append(cp_m)
                if ok:
                    sig = tuple((cp.pu.col, cp.pu.row) for cp in ordered_cps)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        candidates.append((score_layout_cp(ctx, ordered_cps), ordered_cps))

    if not candidates:
        if extra_occupied or locked_indices:
            return tuple(cp.pu for cp in partial_best)
        return TacticalPlacer.place(map_data, units, posture="blue_turtle", has_flying=ctx.has_flying).placed

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_cps = candidates[0][1]
    best_sc = -1e18
    for _, cand_cps in candidates[: cfg.top_k]:
        ref_cps, ref_sc = _refine_layout_full(
            ctx, cand_cps, locked_indices=locked_indices, extra_occupied=extra_occupied, max_passes=cfg.max_passes
        )
        if ref_sc > best_sc:
            best_sc = ref_sc
            best_cps = ref_cps

    return tuple(cp.pu for cp in best_cps)
