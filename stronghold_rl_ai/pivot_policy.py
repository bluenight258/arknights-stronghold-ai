"""
===============================================================================
《明日方舟·卫戍协议：盟约》动态看核心转型策略引擎（Pivot Policy Engine）
===============================================================================

核心思路（通用前中期运营 + 命中未禁高阶核心锚点后无缝交棒专精 RL 模型）：
  1. 转型前（PivotRuleTeacher）：
     - 选策偏好通用经济/战力/碰牌策略，不盲绑被 Ban 阵营；
     - 严格执行「先上本后碰牌」铁律：利用 env.py 官方 min(6, level + 1) 晋升规则，
       在凑齐立即三合一（星极二合一）时，钱够则先升本再碰牌；缺 1–2 金可卖低价值
       非对子打工卡凑齐；缺 1–3 金且健康血量/叠层模式则锁店待下回合先升后碰；
     - R1–R5 零无意义付费 D 牌刷新，健康速 4 / 速 5，抓高战力打工卡与留对子等碰；
     - 排除 7 张纯经济/通用外挂卡（老鲤/异客/温蒂/流明/远牙/归溟幽灵鲨/水月），
       杜绝打工经济卡误触发转型。
  2. 转型判定（detect_pivot_faction）：
     - 命中任意未禁阵营的 PIVOT_CORE_CARDS 锚点卡立即综合决胜锁定主阵营；
     - 若多阵营共享锚点（锏三核 / 烛煌双核 / 薇薇安娜双核），按锚点权重、精锐加成、
       已拥有同阵营不重复人数、当前层数、策略关联阵营与模型池先验加权决胜；
     - 兜底防空转：R5 层数与人数达标兜底转型；R8 强制综合最高分阵营转型。
  3. 交棒与防误卖护栏（HybridPivotPolicy + apply_transition_sell_guard）：
     - 锁定主阵营后同步 env.focus_faction 并立刻交棒给对应阵营专精模型；
     - 永久拦截卖出锁定阵营核心锚点卡；转型后过渡窗口内拦截卖出锁定阵营唯一同名卡或精锐卡；
     - 放行「伊桑」即买即卖抽牌机制；被拦截时按 logits 降序选择次优合法安全动作。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Iterable

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_PICK_STRAT_START,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    NUM_STRAT_CANDIDATES,
    SHOP_SLOTS,
    STRAT_META,
    TOTAL_ROUNDS,
    TWO_MERGE_ELITE_OPS,
    ShopCard,
    StrongholdRLEnv,
    UnitInst,
    normalize_faction_name,
)
from rule_policy import (
    EARLY_FLEX_HELPERS,
    StrongholdRulePolicy,
    THREE_TARGET_HEALERS,
    TRUE_FLEX_GODS,
)

# =============================================================================
# 公共常量与契约表
# =============================================================================

# 绝不作为转型锚点的纯经济/通用高阶外挂卡（可正常抓来打工或生息）
EXCLUDED_PIVOT_ECON_CARDS: frozenset[str] = frozenset(
    {
        "老鲤",
        "异客",
        "温蒂",
        "流明",
        "远牙",
        "归溟幽灵鲨",
        "水月",
    }
)

# 10 大核心阵营精选核心锚点表（权重：T6=3.0, T5=2.0, T4=1.5）
# 所有干员中文名均严格核实存在于 data/operators.json 且不含 EXCLUDED_PIVOT_ECON_CARDS
PIVOT_CORE_CARDS: dict[str, dict[str, float]] = {
    "乌萨斯": {
        "塔露拉": 3.0,
        "冻河": 2.0,
        "怒潮凛冬": 2.0,
        "赫拉格": 1.5,
        "维伊": 1.5,
    },
    "炎": {
        "夕": 3.0,
        "烛煌": 3.0,
        "黍": 2.0,
        "重岳": 2.0,
        "令": 2.0,
        "望": 2.0,
        "余": 1.5,
        "仇白": 1.5,
    },
    "谢拉格": {
        "锏": 3.0,
        "圣聆初雪": 2.0,
        "凛御银灰": 2.0,
        "银灰": 2.0,
        "灵知": 1.5,
    },
    "卡西米尔": {
        "耀骑士临光": 3.0,
        "锏": 3.0,
        "焰尾": 2.0,
        "薇薇安娜": 2.0,
        "玛恩纳": 1.5,
    },
    "萨尔贡": {
        "真言": 3.0,
        "佩佩": 2.0,
        "鸿雪": 2.0,
        "娜仁图亚": 2.0,
        "百炼嘉维尔": 2.0,
        "森蚺": 1.5,
    },
    "叙拉古": {
        "荒芜拉普兰德": 3.0,
        "贝洛内": 2.0,
        "铃兰": 2.0,
        "予愿安洁莉娜": 2.0,
        "缄默德克萨斯": 2.0,
        "斥罪": 1.5,
        "安洁莉娜": 1.5,
    },
    "莱塔尼亚": {
        "锏": 3.0,
        "纯烬艾雅法拉": 2.0,
        "薇薇安娜": 2.0,
        "止颂": 2.0,
        "黑键": 1.5,
        "艾雅法拉": 1.5,
    },
    "阿戈尔": {
        "浊心斯卡蒂": 3.0,
        "克莱门莎": 3.0,
        "乌尔比安": 2.0,
        "歌蕾蒂娅": 2.0,
    },
    "伊比利亚": {
        "引星棘刺": 3.0,
        "棘刺": 2.0,
        "艾丽妮": 2.0,
    },
    "维多利亚": {
        "酒神": 3.0,
        "烛煌": 3.0,
        "维娜·维多利亚": 2.0,
        "涤火杰西卡": 1.5,
        "白铁": 1.5,
    },
}

# 4 人联机叠层池（Wave 18 实测 R15 过 Boss 率）先验权重
WAVE18_FACTION_PRIOR: dict[str, float] = {
    "乌萨斯": 0.71,
    "卡西米尔": 0.68,
    "叙拉古": 0.67,
    "维多利亚": 0.67,
    "谢拉格": 0.65,
    "炎": 0.60,
    "萨尔贡": 0.58,
    "莱塔尼亚": 0.57,
    "伊比利亚": 0.44,
    "阿戈尔": 0.35,
}

# 单人兜底生存池先验权重（平衡区间 0.50–0.70）
SOLO_FACTION_PRIOR: dict[str, float] = {
    "乌萨斯": 0.70,
    "萨尔贡": 0.69,
    "谢拉格": 0.65,
    "阿戈尔": 0.61,
    "莱塔尼亚": 0.59,
    "炎": 0.57,
    "维多利亚": 0.55,
    "叙拉古": 0.54,
    "伊比利亚": 0.52,
    "卡西米尔": 0.50,
}

_FACTION_SLUGS: dict[str, str] = {
    "乌萨斯": "ursus",
    "炎": "yan",
    "谢拉格": "kjerag",
    "卡西米尔": "kazimierz",
    "萨尔贡": "sargon",
    "叙拉古": "siracusa",
    "莱塔尼亚": "leithanien",
    "阿戈尔": "aegir",
    "伊比利亚": "iberia",
    "维多利亚": "victoria",
}

FACTION_TO_COOP_ONNX: dict[str, str] = {
    fac: f"coop/{slug}_v7_sb.onnx" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_SOLO_ONNX: dict[str, str] = {
    fac: f"{slug}_v7_grid.onnx" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_WAVE18_PT: dict[str, str] = {
    fac: f"runs/v7_2801_sb_{slug}/checkpoints/best.pt" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_WAVE19_PT: dict[str, str] = {
    fac: f"runs/v7_2801_sb_p2_{slug}/checkpoints/best.pt" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_WAVE21_PT: dict[str, str] = {
    fac: f"runs/v8_v311_sb_{slug}/checkpoints/best.pt" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_WAVE22_PT: dict[str, str] = {
    fac: f"runs/v8_v311_w22_{slug}/checkpoints/best.pt" for fac, slug in _FACTION_SLUGS.items()
}
FACTION_TO_W22_STAGING_ONNX: dict[str, str] = {
    fac: f"staging_v8_w22/{slug}_v8_w22.onnx" for fac, slug in _FACTION_SLUGS.items()
}

# 转型前通用开局策略先验：优先经济/碰牌/通用战力，不盲绑阵营
_PIVOT_STRAT_PRIOR_COOP: dict[str, float] = {
    "band_bonus": 136.0,     # 二重奏：首合成双晋升三选一，与「先上本后碰牌」绝配
    "band_cannot": 130.0,    # 利滚利：稳定留息速本
    "band_pith": 126.0,      # 优等生：全核心 +1 人，转任何阵营都易 6 核
    "band_ioleta": 124.0,    # 统御号令：高血 + 精锐攻血
    "band_amiya": 122.0,     # 众志合一：5 盟约全员攻血
    "band_amedic": 120.0,    # 外勤医疗：白嫖群奶稳血
    "band_weakness": 118.0,  # 以己之长：弱点破防 + 精锐攻速
    "band_smith": 114.0,     # 全力熔铸：白嫖本级装备
    "band_sarkazb": 112.0,   # 坚不可摧：40 血超大容错
    "band_lmlee": 110.0,     # 得闲饮茶：叠层模式锁 1 血，R3 送 2 阶与 4 阶（有机会直出锚点）
    "band_closeout": 106.0,  # 打包速递
    "band_siracusa": 104.0,  # 量体裁衣：首刷返 1 金无视 Ban 表
    "band_sargon": 92.0,
    "band_kjerag2": 90.0,
    "band_clementia": 88.0,
    "band_kjerag": 86.0,
    "band_mlynar": 84.0,
    "band_victoria": 82.0,
}

_PIVOT_STRAT_PRIOR_SOLO: dict[str, float] = {
    "band_amedic": 134.0,    # 单人生存断档稳血
    "band_ioleta": 128.0,
    "band_sarkazb": 126.0,
    "band_amiya": 123.0,
    "band_cannot": 121.0,
    "band_weakness": 119.0,
    "band_pith": 117.0,
    "band_bonus": 115.0,     # 18 血在单人模式略脆但双晋升收益依然可观
    "band_smith": 110.0,
    "band_siracusa": 104.0,
    "band_closeout": 102.0,
    "band_sargon": 94.0,
    "band_kjerag2": 90.0,
    "band_clementia": 88.0,
    "band_kjerag": 86.0,
    "band_mlynar": 82.0,
    "band_victoria": 80.0,
    "band_lmlee": 74.0,      # R2 空城高危，但仍高于被 Ban 阵营策略
}

# 反查表：干员名 -> 所属锚点阵营列表
_ANCHOR_TO_FACTIONS: dict[str, tuple[str, ...]] = {}
for _fac_k, _tbl_v in PIVOT_CORE_CARDS.items():
    for _op_n in _tbl_v:
        _prev = _ANCHOR_TO_FACTIONS.get(_op_n, ())
        _ANCHOR_TO_FACTIONS[_op_n] = _prev + (_fac_k,)

# 早期优质理财/过渡打工干员加分
_ECON_TEMPO_BONUS: dict[str, float] = {
    "真理": 14.0,    # 1 金购入 1 金售出，零损跨回合存钱
    "至简": 14.0,    # 1 金购入 1 金售出，零损跨回合存钱
    "铸铁": 13.0,    # 售出返 2 金
    "波登可": 10.0,  # 售出下回合 +1 金
    "褐果": 10.0,    # 售出下回合 +1 金
    "海沫": 11.0,    # 每回合涨售价至多 4 金
    "宴": 10.0,      # 每回合涨售价至多 3 金
    "老鲤": 16.0,    # 强力经济引擎（不触发转型）
    "异客": 18.0,    # 每回合送币/茶/拟态物质（不触发转型）
    "温蒂": 12.0,    # 售出返 3 金（不触发转型）
    "流明": 12.0,    # 优质群奶（不触发转型）
    "星极": 16.0,    # 2 张即合精锐白嫖高阶晋升三选一
    "伊桑": 11.0,    # 可卖抽同盟约牌
}


# =============================================================================
# 内部兼容辅助函数
# =============================================================================


def _normalize_faction_set(items: Iterable[str] | None) -> set[str]:
    out: set[str] = set()
    if not items:
        return out
    for raw in items:
        norm = normalize_faction_name(str(raw))
        if norm:
            out.add(norm)
    return out


def _get_banned_covenants(env: Any, *extra_avoids: Iterable[str] | None) -> set[str]:
    """同时兼容 env.banned_core 与外部测试可能挂载的 env.banned_covenants。"""
    banned: set[str] = set()
    bc = getattr(env, "banned_core", None)
    if bc:
        banned.update(str(x) for x in bc)
    legacy = getattr(env, "banned_covenants", None)
    if legacy:
        banned.update(str(x) for x in legacy)
    for ext in extra_avoids:
        if ext:
            banned.update(_normalize_faction_set(ext))
    return banned


def _get_layers(env: Any) -> dict[str, int]:
    """同时兼容 env.layers 与 env.covenant_layers。"""
    layers = getattr(env, "layers", None)
    if isinstance(layers, dict):
        return layers
    alt = getattr(env, "covenant_layers", None)
    if isinstance(alt, dict):
        return alt
    return {}


def _get_all_units(env: Any) -> list[UnitInst]:
    fn = getattr(env, "_all_units", None)
    if callable(fn):
        return list(fn())
    return list(getattr(env, "board", ())) + list(getattr(env, "bench", ()))


def _unit_covenants(u: UnitInst) -> tuple[str, ...]:
    fn = getattr(u, "effective_covenants", None)
    if callable(fn):
        return tuple(fn())
    return tuple(getattr(u.spec, "all_covenants", ()))


def _effective_price(env: Any, card: ShopCard) -> int:
    fn = getattr(env, "_effective_card_price", None)
    if callable(fn):
        return int(fn(card))
    return int(card.price)


def _count_non_elite(env: Any, name: str) -> int:
    fn = getattr(env, "_count_non_elite", None)
    if callable(fn):
        return int(fn(name))
    return sum(1 for u in _get_all_units(env) if u.spec.name == name and not u.elite)


def _ensure_legal(action: int, mask: np.ndarray) -> int:
    n = int(mask.shape[0])
    a = int(action)
    if 0 <= a < n and bool(mask[a]):
        return a
    if ACT_END_BALANCED < n and bool(mask[ACT_END_BALANCED]):
        return ACT_END_BALANCED
    valid = np.flatnonzero(mask)
    return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED


def _is_unbanned_anchor(name: str, banned: set[str]) -> bool:
    if not name or name in EXCLUDED_PIVOT_ECON_CARDS:
        return False
    facs = _ANCHOR_TO_FACTIONS.get(name)
    if not facs:
        return False
    return any(f not in banned for f in facs)


def _linked_strategy_faction(env: Any) -> str | None:
    sid = str(getattr(env, "strategy_id", "") or "")
    meta = STRAT_META.get(sid)
    return meta[3] if meta is not None else None


# =============================================================================
# 过渡期防误卖护栏
# =============================================================================


def _sell_block_reason(
    env: Any,
    action: int,
    locked_faction: str | None,
    pivot_round: int | None,
    transition_guard_rounds: int,
) -> str:
    """检查单个动作是否触发防误卖护栏；未触发返回空字符串。"""
    if not locked_faction:
        return ""
    if not (ACT_SELL_START <= action < ACT_SELL_START + BENCH_CAPACITY):
        return ""
    bench = getattr(env, "bench", ())
    idx = action - ACT_SELL_START
    if idx < 0 or idx >= len(bench):
        return ""
    unit = bench[idx]
    name = unit.spec.name

    # 伊桑即买即卖抽牌机制：始终放行
    if name == "伊桑":
        return ""

    # 1. 永久拦截：锁定阵营的核心锚点卡
    core_map = PIVOT_CORE_CARDS.get(locked_faction)
    if core_map and name in core_map:
        return f"permanent_core_anchor:{locked_faction}:{name}"

    # 2. 过渡期拦截：锁定后 transition_guard_rounds 回合内，保护锁定阵营的唯一同名卡与精锐卡
    guard_win = max(0, int(transition_guard_rounds))
    round_now = int(getattr(env, "round_num", 1))
    if pivot_round is not None and round_now <= int(pivot_round) + guard_win:
        covs = _unit_covenants(unit)
        spec_covs = tuple(getattr(unit.spec, "all_covenants", ()))
        if locked_faction in covs or locked_faction in spec_covs:
            same_cnt = sum(1 for u in _get_all_units(env) if u.spec.name == name)
            if unit.elite or same_cnt <= 1:
                tag = "elite" if unit.elite else "unique"
                return f"transition_faction_{tag}:{locked_faction}:{name}"

    return ""


def apply_transition_sell_guard(
    env: StrongholdRLEnv,
    action: int,
    mask: np.ndarray,
    *,
    locked_faction: str | None,
    pivot_round: int | None,
    logits: np.ndarray | None = None,
    transition_guard_rounds: int = 2,
    fallback_action: int | None = None,
) -> tuple[int, bool, str]:
    """
    对卖出整备区干员动作施加防误卖护栏。

    规则：
      - 卖出「伊桑」直接放行（配合伊桑秒卖抽体系卡机制）；
      - 卖出属于 PIVOT_CORE_CARDS[locked_faction] 的核心锚点卡 -> 永久拦截；
      - 处于转型过渡窗口（env.round_num <= pivot_round + transition_guard_rounds）内，
        卖出属于 locked_faction 且为唯一同名非重复卡或精锐卡 -> 过渡拦截；
      - 被拦截后优先从 logits 降序挑选第一个合法且安全的动作；无 logits 时依次尝试
        fallback_action、ACT_END_BALANCED、任意合法安全动作；若全部合法动作均被拦截，
        则优雅降级放行原动作以保证绝不卡死或输出非法动作。

    返回：(safe_action, was_blocked, reason)
    """
    mask_arr = np.asarray(mask, dtype=np.bool_).reshape(-1)
    n_act = int(mask_arr.shape[0])
    act = int(action)
    if not (0 <= act < n_act and bool(mask_arr[act])):
        act = _ensure_legal(act, mask_arr)

    norm_locked = normalize_faction_name(locked_faction) if locked_faction else None
    reason = _sell_block_reason(env, act, norm_locked, pivot_round, transition_guard_rounds)
    if not reason:
        return act, False, ""

    # 1. 优先按 logits 降序找首个合法且不被护栏拦截的动作
    if logits is not None:
        logits_arr = np.asarray(logits, dtype=np.float64).reshape(-1)
        limit = min(n_act, int(logits_arr.shape[0]))
        ranked = sorted(
            (
                (float(logits_arr[i]) if np.isfinite(logits_arr[i]) else -1e30, -i, i)
                for i in range(limit)
                if bool(mask_arr[i])
            ),
            reverse=True,
        )
        for _score, _neg_i, cand in ranked:
            if not _sell_block_reason(env, cand, norm_locked, pivot_round, transition_guard_rounds):
                return int(cand), True, reason

    # 2. 无 logits 或 logits 覆盖范围内无安全动作时，尝试 fallback_action
    if fallback_action is not None:
        fb = int(fallback_action)
        if 0 <= fb < n_act and bool(mask_arr[fb]):
            if not _sell_block_reason(env, fb, norm_locked, pivot_round, transition_guard_rounds):
                return fb, True, reason

    # 3. 尝试 ACT_END_BALANCED
    if ACT_END_BALANCED < n_act and bool(mask_arr[ACT_END_BALANCED]):
        return ACT_END_BALANCED, True, reason

    # 4. 尝试任意合法安全动作
    for cand_idx in np.flatnonzero(mask_arr):
        c_int = int(cand_idx)
        if not _sell_block_reason(env, c_int, norm_locked, pivot_round, transition_guard_rounds):
            return c_int, True, reason

    # 5. 所有合法动作均被拦截（例如满格晋升商店且整备区全是核心锚点）：优雅降级放行原动作
    return act, False, f"graceful_allow_no_safe_alt({reason})"


# =============================================================================
# 转型前规则老师（PivotRuleTeacher）
# =============================================================================


class PivotRuleTeacher:
    """
    通用前中期「先上本后碰牌 + 看核心转型」规则老师。

    转型前保持阵营弹性、健康速 4/速 5、零 R1–R5 无意义 D 牌、执行先升后碰铁律；
    一旦命中未禁核心锚点（或触发 R5 层数兜底 / R8 回合兜底），锁定 locked_faction
    并委托 StrongholdRulePolicy 沿该主阵营运营。
    """

    def __init__(
        self,
        *,
        pool: str = "coop",
        avoid_covenants: Iterable[str] | None = None,
        fallback_layer_round: int = 5,
        fallback_layer_min_unique: int = 4,
        fallback_layer_min_layers: int = 20,
        force_pivot_round: int = 8,
        max_pairs_held: int = 4,
    ) -> None:
        self.pool: str = "solo" if str(pool).strip().lower() == "solo" else "coop"
        self.avoid_covenants: frozenset[str] = frozenset(_normalize_faction_set(avoid_covenants))
        self.fallback_layer_round: int = int(fallback_layer_round)
        self.fallback_layer_min_unique: int = int(fallback_layer_min_unique)
        self.fallback_layer_min_layers: int = int(fallback_layer_min_layers)
        self.force_pivot_round: int = int(force_pivot_round)
        self.max_pairs_held: int = max(1, int(max_pairs_held))

        self._rule_helper: StrongholdRulePolicy = StrongholdRulePolicy()
        self.locked_faction: str | None = None
        self.pivot_round: int | None = None
        self.pivot_trigger_card: str | None = None
        self.pivot_reason: str = ""
        self.last_action_tag: str = ""
        self._last_round_seen: int = 0
        self.stats: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        """重置单局状态与统计计数器。"""
        self.locked_faction = None
        self.pivot_round = None
        self.pivot_trigger_card = None
        self.pivot_reason = ""
        self.last_action_tag = ""
        self._last_round_seen = 0
        self._rule_helper.reset_episode_state()
        self.stats = {
            "upgrade_before_triple": 0,
            "sell_for_upgrade_triple": 0,
            "freeze_for_upgrade_triple": 0,
            "triple_buys": 0,
            "promo_anchors": 0,
            "shop_anchors": 0,
            "sell_for_anchor": 0,
            "freeze_for_anchor": 0,
            "level_ups": 0,
            "pair_buys": 0,
            "tempo_buys": 0,
            "econ_consumables": 0,
            "ethan_flips": 0,
            "clean_bench": 0,
            "refreshes": 0,
        }

    def _prior_map(self) -> dict[str, float]:
        return SOLO_FACTION_PRIOR if self.pool == "solo" else WAVE18_FACTION_PRIOR

    def _score_faction_context(
        self,
        env: Any,
        fac: str,
        all_units: list[UnitInst],
        layers_map: dict[str, int],
        linked_cov: str | None,
    ) -> tuple[float, int, int, int]:
        """计算某阵营的基础上下文得分与人数/层数/精锐统计。"""
        unique_names = {u.spec.name for u in all_units if fac in _unit_covenants(u)}
        n_unique = len(unique_names)
        n_elites = sum(1 for u in all_units if fac in _unit_covenants(u) and u.elite)
        fac_layers = int(layers_map.get(fac, 0))
        strat_bonus = 1.2 if linked_cov == fac else 0.0
        prior_bonus = float(self._prior_map().get(fac, 0.50)) * 1.5
        score = n_unique * 0.9 + fac_layers * 0.03 + strat_bonus + prior_bonus
        return score, n_unique, fac_layers, n_elites

    def detect_pivot_faction(
        self,
        env: StrongholdRLEnv,
        *,
        avoid: Iterable[str] | None = None,
        allow_fallback: bool = True,
    ) -> tuple[str | None, str | None, str]:
        """
        检测当前是否应当锁定转型主阵营。

        返回：(faction_or_none, trigger_card_or_none, reason)
        reason 取值："" | "anchor" | "fallback_layers" | "fallback_round"
        """
        banned = _get_banned_covenants(env, self.avoid_covenants, avoid)
        eligible = [fac for fac in PIVOT_CORE_CARDS if fac not in banned]
        if not eligible:
            return None, None, ""

        all_units = _get_all_units(env)
        layers_map = _get_layers(env)
        linked_cov = _linked_strategy_faction(env)
        prior_map = self._prior_map()

        # 1. 锚点核心卡检测（严格排除 EXCLUDED_PIVOT_ECON_CARDS）
        anchor_cands: list[tuple[float, float, float, str, str]] = []
        ctx_cache: dict[str, tuple[float, int, int, int]] = {}
        for fac in eligible:
            base_sc, n_uniq, fac_l, n_el = self._score_faction_context(
                env, fac, all_units, layers_map, linked_cov
            )
            ctx_cache[fac] = (base_sc, n_uniq, fac_l, n_el)
            core_tbl = PIVOT_CORE_CARDS[fac]
            hits = [
                u
                for u in all_units
                if u.spec.name in core_tbl and u.spec.name not in EXCLUDED_PIVOT_ECON_CARDS
            ]
            if not hits:
                continue
            anchor_sum = sum(float(core_tbl[u.spec.name]) + (1.0 if u.elite else 0.0) for u in hits)
            total_sc = anchor_sum + base_sc
            best_hit = max(
                hits,
                key=lambda u: (
                    float(core_tbl[u.spec.name]) + (1.0 if u.elite else 0.0),
                    1 if u.elite else 0,
                    int(u.spec.tier),
                    u.spec.name,
                ),
            )
            anchor_cands.append((total_sc, anchor_sum, float(prior_map.get(fac, 0.0)), fac, best_hit.spec.name))

        if anchor_cands:
            best = max(anchor_cands, key=lambda x: (x[0], x[1], x[2], x[3]))
            return best[3], best[4], "anchor"

        if not allow_fallback:
            return None, None, ""

        round_now = int(getattr(env, "round_num", 1))

        # 2. R5 层数与人数达标兜底转型
        if round_now >= self.fallback_layer_round:
            layer_cands: list[tuple[float, int, int, float, str]] = []
            for fac in eligible:
                base_sc, n_uniq, fac_l, n_el = ctx_cache[fac]
                if n_uniq >= self.fallback_layer_min_unique and fac_l >= self.fallback_layer_min_layers:
                    layer_cands.append(
                        (base_sc + n_el * 1.0, fac_l, n_uniq, float(prior_map.get(fac, 0.0)), fac)
                    )
            if layer_cands:
                best_l = max(layer_cands)
                return best_l[4], None, "fallback_layers"

        # 3. R8 强制综合最高分兜底转型
        if round_now >= self.force_pivot_round:
            best_f = max(
                eligible,
                key=lambda fac: (
                    ctx_cache[fac][0] + ctx_cache[fac][3] * 1.0,
                    ctx_cache[fac][1],
                    ctx_cache[fac][2],
                    float(prior_map.get(fac, 0.0)),
                    fac,
                ),
            )
            return best_f, None, "fallback_round"

        return None, None, ""

    def _score_anchor_card(self, env: StrongholdRLEnv, name: str, banned: set[str]) -> float:
        """为晋升商店或普通商店中的未禁核心锚点卡打分。"""
        if not name or name in EXCLUDED_PIVOT_ECON_CARDS:
            return -1e9
        facs = [f for f in _ANCHOR_TO_FACTIONS.get(name, ()) if f not in banned]
        if not facs:
            return -1e9
        all_units = _get_all_units(env)
        layers_map = _get_layers(env)
        linked_cov = _linked_strategy_faction(env)
        best_sc = -1e9
        for fac in facs:
            w = float(PIVOT_CORE_CARDS[fac][name])
            base_sc, _nu, _fl, _ne = self._score_faction_context(env, fac, all_units, layers_map, linked_cov)
            sc = w * 10.0 + base_sc * 4.5
            if sc > best_sc:
                best_sc = sc
        # 多阵营摇摆核心（如 锏/烛煌/薇薇安娜）额外弹性加分
        if len(facs) >= 2:
            best_sc += 2.5 * (len(facs) - 1)
        # 买入即可合成精锐大核的额外加分
        need_m = 1 if name in TWO_MERGE_ELITE_OPS else 2
        if _count_non_elite(env, name) >= need_m:
            best_sc += 18.0
        elif _count_non_elite(env, name) == 1:
            best_sc += 6.0
        return best_sc

    def _pick_opening_strategy(self, env: StrongholdRLEnv, mask: np.ndarray, banned: set[str]) -> int:
        is_safe_early = bool(getattr(env, "stack_boss_reward", False)) or self.pool == "coop"
        prior_tbl = _PIVOT_STRAT_PRIOR_COOP if is_safe_early else _PIVOT_STRAT_PRIOR_SOLO
        force_sid = getattr(env, "force_strategy", None)
        best_act = ACT_PICK_STRAT_START
        best_sc = -1e9
        cands = getattr(env, "strategy_candidates", ())
        for i in range(min(NUM_STRAT_CANDIDATES, len(cands))):
            act = ACT_PICK_STRAT_START + i
            if act >= len(mask) or not bool(mask[act]):
                continue
            sid = str(cands[i])
            meta = STRAT_META.get(sid)
            s_hp = meta[2] if meta is not None else 25
            linked = meta[3] if meta is not None else None
            sc = float(prior_tbl.get(sid, 78.0))
            if linked is not None:
                if linked in banned:
                    if sid == "band_siracusa":
                        # 裁度首刷返 1 金无视叙拉古 Ban 表
                        sc -= 6.0
                    else:
                        sc = 32.0 + s_hp * 0.8
                else:
                    sc += float(self._prior_map().get(linked, 0.50)) * 6.0
            if force_sid and sid == force_sid:
                sc += 200.0
            if sc > best_sc:
                best_sc = sc
                best_act = act
        return _ensure_legal(best_act, mask)

    def _compute_pre_pivot_reserve(self, env: StrongholdRLEnv) -> int:
        """坎诺特（利滚利）在 R1–R13 尽量保留 5 金吃利息（极早期空场除外）。"""
        if getattr(env, "strategy_id", "") != "band_cannot":
            return 0
        if env.round_num >= 14:
            return 0
        if (not getattr(env, "stack_boss_reward", False)) and env.hp <= 15:
            return 0
        if env.round_num <= 2 and len(env.board) < 2:
            return 0
        return 5

    def _find_disposable_bench_indices(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        banned: set[str],
        *,
        protect_names: set[str] | None = None,
        allow_high_tier_econ: bool = False,
        allow_pairs_emergency: bool = False,
    ) -> list[tuple[int, UnitInst, float]]:
        """
        列出整备区可安全出售的低价值打工卡，按「越值得先卖」升序排列。
        默认严禁出售：精锐、对子、未禁核心锚点、伊桑、通用神卡、高阶唯一战力卡、protect_names。
        """
        prot = protect_names or set()
        all_units = _get_all_units(env)
        non_elite_cnt: dict[str, int] = {}
        for u in all_units:
            if not u.elite:
                non_elite_cnt[u.spec.name] = non_elite_cnt.get(u.spec.name, 0) + 1

        max_power = max((u.combat_power for u in all_units), default=0.0)
        candidates: list[tuple[int, UnitInst, float]] = []
        for idx, u in enumerate(env.bench):
            act = ACT_SELL_START + idx
            if act >= len(mask) or not bool(mask[act]):
                continue
            name = u.spec.name
            if name in prot:
                continue
            if name == "伊桑":
                continue
            if _is_unbanned_anchor(name, banned):
                continue
            if u.elite and not allow_pairs_emergency:
                continue
            if name in TRUE_FLEX_GODS and not allow_pairs_emergency:
                continue
            is_pair = non_elite_cnt.get(name, 0) >= 2
            if is_pair and not allow_pairs_emergency:
                continue
            # 保护唯一高阶强力单卡（但 温蒂/铸铁 在凑钱时允许兑现）
            is_cashout_op = name in ("温蒂", "铸铁", "海沫", "宴", "波登可", "褐果")
            if u.spec.tier >= 4 and not (allow_high_tier_econ and is_cashout_op) and not allow_pairs_emergency:
                continue
            if (not allow_pairs_emergency) and u.combat_power >= max_power * 0.98 and u.spec.tier >= 3 and len(all_units) <= 4:
                continue

            # keep_value 越低越先卖
            keep_val = float(u.spec.tier) * 10.0 + float(u.combat_power) * 0.25
            if u.elite:
                keep_val += 120.0
            if is_pair:
                keep_val += 70.0
            if name in TRUE_FLEX_GODS:
                keep_val += 100.0
            if name in THREE_TARGET_HEALERS:
                keep_val += 25.0
            if name in EARLY_FLEX_HELPERS:
                keep_val += 12.0
            if name in ("星极",):
                keep_val += 18.0
            if name in ("波登可", "褐果", "铸铁", "真理", "至简"):
                keep_val -= 6.0  # 理财卡卖掉损耗极低，优先兑现
            if all(c in banned for c in u.spec.core_covenants if c in PIVOT_CORE_CARDS) and u.spec.core_covenants:
                keep_val -= 8.0
            candidates.append((idx, u, keep_val))

        candidates.sort(key=lambda item: (item[2], item[1].sell_value(), item[0]))
        return candidates

    def _pick_sell_for_gold_gap(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        banned: set[str],
        gap: int,
        *,
        protect_names: set[str],
        max_sells: int = 2,
    ) -> int:
        """若出售 1 张（或至多 max_sells 张）低价值打工卡可补齐 gap 金，返回首张卖出动作，否则 -1。"""
        if gap <= 0 or not env.bench or len(env.board) < 1:
            return -1
        cands = self._find_disposable_bench_indices(
            env,
            mask,
            banned,
            protect_names=protect_names,
            allow_high_tier_econ=True,
            allow_pairs_emergency=False,
        )
        if not cands:
            return -1
        # 1. 优先恰好 1 张凑齐（尽量不超卖 3 金 温蒂 去补 1 金缺口）
        single_exact = [c for c in cands if c[1].sell_value() == gap]
        if single_exact:
            return ACT_SELL_START + single_exact[0][0]
        single_enough = [c for c in cands if c[1].sell_value() >= gap]
        if single_enough:
            single_enough.sort(key=lambda c: (c[1].sell_value(), c[2], c[0]))
            return ACT_SELL_START + single_enough[0][0]
        # 2. 若 1 张不够且允许卖至多 max_sells 张（例如 2 张 1 金低费打工卡凑 2 金）
        if max_sells >= 2 and len(cands) >= 2:
            # 确认前 max_sells 张的总售价（按售价降序检验可达性）足以补齐 gap
            by_val = sorted(cands, key=lambda c: (-c[1].sell_value(), c[2], c[0]))
            if sum(c[1].sell_value() for c in by_val[:max_sells]) >= gap:
                # 若全是最弱的 1 金卡，直接卖 keep_val 最低的那张
                if sum(c[1].sell_value() for c in cands[:max_sells]) >= gap:
                    return ACT_SELL_START + cands[0][0]
                return ACT_SELL_START + by_val[0][0]
        return -1

    def _score_tempo_operator(
        self,
        env: StrongholdRLEnv,
        card: ShopCard,
        eff_price: int,
        banned: set[str],
        non_elite_cnt: dict[str, int],
        num_pairs_held: int,
    ) -> tuple[float, bool]:
        """为转型前普通商店/晋升商店的打工卡与对子卡打分，返回 (score, is_pair_buy)。"""
        op = card.op_spec
        if op is None:
            return -1e9, False
        name = op.name
        sc = float(op.tier) * 7.5 + float(op.normal_power) * 0.65

        # 通用顶级神卡
        if name in TRUE_FLEX_GODS:
            sc += float(TRUE_FLEX_GODS[name]) * 0.9

        # 早期优质打工/理财卡
        if name in EARLY_FLEX_HELPERS:
            sc += float(EARLY_FLEX_HELPERS[name]) * 0.55
        if name in _ECON_TEMPO_BONUS:
            sc += float(_ECON_TEMPO_BONUS[name])

        # 凑对子等上本后碰牌
        have_cnt = non_elite_cnt.get(name, 0)
        is_pair_buy = False
        if have_cnt == 1 and name not in TWO_MERGE_ELITE_OPS:
            if num_pairs_held < self.max_pairs_held:
                is_pair_buy = True
                sc += 30.0
                if op.tier <= 2:
                    sc += 8.0
                if op.anti_air or op.is_healer:
                    sc += 5.0
            else:
                sc += 4.0  # 对子位已满，小幅保留不强追

        # 补齐场上基础功能位（前排阻挡 / 对空 / 群奶）
        board = env.board
        if len(board) < min(env.deploy_cap, 4 + env.level // 2):
            sc += 12.0
        n_blockers = sum(
            1 for u in board if u.spec.is_melee and (u.spec.e_block if u.elite else u.spec.n_block) >= 2
        )
        n_aa = sum(1 for u in board if u.spec.anti_air)
        n_healers = sum(1 for u in board if u.spec.is_healer)
        if n_blockers < 2 and op.is_melee and op.n_block >= 2:
            sc += 11.0
        if (n_aa < 2 or env.current_preview.has_flying) and op.anti_air:
            sc += 10.0
        if n_healers == 0 and op.is_healer:
            sc += 16.0 if name in THREE_TARGET_HEALERS else 10.0

        # 优先未禁核心阵营且略偏向已有少量铺垫的阵营（方便保血与 R5 兜底）
        all_u = _get_all_units(env)
        unbanned_cores = [c for c in op.core_covenants if c not in banned and c in PIVOT_CORE_CARDS]
        if unbanned_cores:
            best_syn = 0.0
            for fc in unbanned_cores:
                same_fac = len({u.spec.name for u in all_u if fc in _unit_covenants(u) and u.spec.name != name})
                prior_w = float(self._prior_map().get(fc, 0.50))
                syn = prior_w * 4.0 + min(3, same_fac) * 4.2
                if same_fac == 2:
                    syn += 6.0  # 补出 3 核前期战力质变
                if syn > best_syn:
                    best_syn = syn
            sc += best_syn
        elif op.core_covenants:
            # 仅属于被 Ban 核心阵营的卡略扣分（仍允许凑便宜对子）
            sc -= 5.0

        # 避免场上出现两名不同名【独行】互锁
        if "独行" in op.all_covenants:
            solo_names = {u.spec.name for u in board if "独行" in _unit_covenants(u)}
            if solo_names and name not in solo_names:
                sc -= 14.0

        # 价格性价比微调（1 金卡天然划算）
        if eff_price <= 1:
            sc += 10.0
        else:
            sc -= float(eff_price) * 1.6

        return sc, is_pair_buy

    def _pick_pre_pivot_promo(self, env: StrongholdRLEnv, mask: np.ndarray, banned: set[str]) -> int:
        buy_slots = [
            s
            for s in range(SHOP_SLOTS)
            if (ACT_BUY_START + s) < len(mask)
            and bool(mask[ACT_BUY_START + s])
            and not env.shop[s].bought
            and env.shop[s].name
        ]
        # 场上+整备区全满导致无法拿晋升卡：先卖最弱非对子打工卡腾位
        if not buy_slots:
            cands = self._find_disposable_bench_indices(env, mask, banned, allow_pairs_emergency=False)
            if not cands:
                cands = self._find_disposable_bench_indices(env, mask, banned, allow_pairs_emergency=True)
            if cands:
                self.stats["clean_bench"] += 1
                self.last_action_tag = "clean_bench"
                return ACT_SELL_START + cands[0][0]
            self.last_action_tag = "clean_bench"
            return _ensure_legal(ACT_END_BALANCED, mask)

        # 优先抓取最高分未禁 PIVOT_CORE_CARDS 锚点卡
        best_anchor_slot = -1
        best_anchor_sc = -1e9
        for s in buy_slots:
            card = env.shop[s]
            if card.kind == "operator" and card.op_spec is not None and _is_unbanned_anchor(card.name, banned):
                sc = self._score_anchor_card(env, card.name, banned)
                if sc > best_anchor_sc:
                    best_anchor_sc = sc
                    best_anchor_slot = s
        if best_anchor_slot >= 0:
            self.stats["promo_anchors"] += 1
            self.last_action_tag = "promo_anchor"
            return ACT_BUY_START + best_anchor_slot

        # 否则抓最高战力 / 神卡 / 立即合成 / 凑对卡
        all_u = _get_all_units(env)
        non_elite_cnt: dict[str, int] = {}
        for u in all_u:
            if not u.elite:
                non_elite_cnt[u.spec.name] = non_elite_cnt.get(u.spec.name, 0) + 1
        num_pairs = sum(1 for n, cnt in non_elite_cnt.items() if cnt >= 2 and n not in TWO_MERGE_ELITE_OPS)

        best_slot = buy_slots[0]
        best_sc = -1e9
        for s in buy_slots:
            card = env.shop[s]
            if card.kind == "operator" and card.op_spec is not None:
                sc, _ = self._score_tempo_operator(env, card, 0, banned, non_elite_cnt, num_pairs)
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if non_elite_cnt.get(card.name, 0) >= need_m:
                    sc += 45.0
            else:
                sc = float(card.tier) * 5.0
            if sc > best_sc:
                best_sc = sc
                best_slot = s
        self.last_action_tag = "promo_tempo"
        return ACT_BUY_START + best_slot

    def _check_upgrade_before_triple(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        banned: set[str],
    ) -> tuple[int, set[int]]:
        """
        执行「先上本后碰牌」铁律。

        返回：(action_or_neg1, reserved_frozen_slots)
        其中 reserved_frozen_slots 记录已锁店保留、严禁本回合提前买掉的碰牌槽位。
        """
        reserved: set[int] = set()
        triples: list[tuple[ShopCard, int]] = []
        for s in range(SHOP_SLOTS):
            card = env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None or not card.name:
                continue
            need = 2 if card.name in TWO_MERGE_ELITE_OPS else 3
            if _count_non_elite(env, card.name) >= need - 1:
                triples.append((card, _effective_price(env, card)))

        if not triples:
            return -1, reserved

        # 优先按价格升序、等阶降序、精锐战力降序检查
        triples.sort(key=lambda item: (item[1], -item[0].tier, -float(item[0].op_spec.elite_power)))

        # 情况 A：钱同时够上本 + 碰牌 -> 无条件立刻先升本！
        if env.level < 6 and bool(mask[ACT_UPGRADE]):
            if any(env.money >= env.upgrade_cost + eff_p for _, eff_p in triples):
                self.stats["upgrade_before_triple"] += 1
                self.last_action_tag = "upgrade_before_triple"
                return ACT_UPGRADE, reserved

        # 情况 B：env.level <= 4 且缺 1–2 金凑齐上本 + 碰牌 -> 卖低价值非对子打工卡凑钱
        triple_names = {c.name for c, _ in triples}
        if env.level <= 4:
            for card, eff_p in triples:
                gap = env.upgrade_cost + eff_p - env.money
                if 1 <= gap <= 2:
                    sell_act = self._pick_sell_for_gold_gap(
                        env,
                        mask,
                        banned,
                        gap,
                        protect_names=triple_names,
                        max_sells=2,
                    )
                    if sell_act >= 0:
                        self.stats["sell_for_upgrade_triple"] += 1
                        self.last_action_tag = "sell_for_upgrade_triple"
                        return sell_act, reserved

        # 情况 C：env.level <= 4 且 R<=7 且缺 1–3 金且血量健康/叠层模式 -> 锁店等下回合先升后碰
        healthy_wait = bool(getattr(env, "stack_boss_reward", False)) or int(env.hp) >= 10
        if env.level <= 4 and env.round_num <= 7 and healthy_wait:
            wait_triples = [
                (card, eff_p)
                for card, eff_p in triples
                if 1 <= (env.upgrade_cost + eff_p - env.money) <= 3
            ]
            if wait_triples:
                if (not env.frozen) and bool(mask[ACT_FREEZE]):
                    self.stats["freeze_for_upgrade_triple"] += 1
                    self.last_action_tag = "freeze_for_upgrade_triple"
                    return ACT_FREEZE, reserved
                if env.frozen:
                    # 已经锁店保护：绝不在同回合提前碰掉或解锁刷新！
                    for card, _ in wait_triples:
                        reserved.add(card.slot)
                    # 若还有其他不值得等待的碰牌且可买，仍可跳过等待卡；通常直接返回 -1 让后续保留这些槽位
                    other_triples = [(c, p) for c, p in triples if c.slot not in reserved]
                    triples = other_triples

        # 否则（已 6 本、或本级升本费差太远无法等待）：若买得起立刻碰牌拿高阶晋升！
        # 优先碰锚点/高阶卡
        triples_buy = sorted(
            triples,
            key=lambda item: (
                1 if _is_unbanned_anchor(item[0].name, banned) else 0,
                item[0].tier,
                float(item[0].op_spec.elite_power),
                -item[1],
            ),
            reverse=True,
        )
        for card, _eff_p in triples_buy:
            act = ACT_BUY_START + card.slot
            if act < len(mask) and bool(mask[act]):
                self.stats["triple_buys"] += 1
                self.last_action_tag = "triple_buy"
                return act, reserved

        # 买不起碰牌本身且未冻结时，若就差 1–2 金也顺手保留槽位等待后续判断
        return -1, reserved

    def _pick_pre_pivot_consumable_and_equip(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        banned: set[str],
        reserve: int,
    ) -> int:
        # 1. 商店高收益消耗品（人事部文档 / 盟约之币 / 拟态物质 / 储蓄罐 / 理财玩偶）
        all_u = _get_all_units(env)
        has_good_pair = any(
            (not u.elite) and _count_non_elite(env, u.spec.name) >= 2 and (u.spec.tier >= 2 or _is_unbanned_anchor(u.spec.name, banned))
            for u in all_u
        )
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if act >= len(mask) or not bool(mask[act]):
                continue
            card = env.shop[s]
            if card.bought or card.kind != "equipment" or card.eq_spec is None:
                continue
            name = card.eq_spec.name
            eff_p = _effective_price(env, card)
            if name == "盟约之币" and eff_p <= 1:
                self.stats["econ_consumables"] += 1
                self.last_action_tag = "econ_consumable"
                return act
            if name == "人事部文档" and env.deploy_cap < 9:
                self.stats["econ_consumables"] += 1
                self.last_action_tag = "econ_consumable"
                return act
            if name == "拟态物质" and has_good_pair and env.money - eff_p >= max(0, reserve - 1):
                self.stats["econ_consumables"] += 1
                self.last_action_tag = "econ_consumable"
                return act
            if name == "驮兽储蓄罐" and eff_p <= 2 and env.money - eff_p >= max(0, reserve - 1):
                self.stats["econ_consumables"] += 1
                self.last_action_tag = "econ_consumable"
                return act
            if name == "精打细算玩偶" and env.round_num <= 8 and env.money - eff_p >= max(0, reserve - 1):
                self.stats["econ_consumables"] += 1
                self.last_action_tag = "econ_consumable"
                return act

        # 2. 整备区「伊桑」顺手翻牌（L>=2 且当前人数最多盟约为未禁核心盟约时秒卖抽体系卡）
        if env.level >= 2 and env.bench:
            mc_fn = getattr(env, "_most_common_covenant", None)
            top_c = mc_fn(exclude_name="伊桑", prefer_active=True) if callable(mc_fn) else None
            if top_c and top_c in PIVOT_CORE_CARDS and top_c not in banned:
                for idx, u in enumerate(env.bench):
                    act_s = ACT_SELL_START + idx
                    if u.spec.name == "伊桑" and act_s < len(mask) and bool(mask[act_s]):
                        self.stats["ethan_flips"] += 1
                        self.last_action_tag = "ethan_flip"
                        return act_s

        # 3. 背包已有装备处理（销毁禁疗毒装 + 免费穿戴，不乱买商店杂装）
        if env.equip_bag:
            has_healer = any(u.spec.is_healer for u in env.board)
            if bool(mask[ACT_SELL_EQUIP]):
                weak_idx = min(
                    range(len(env.equip_bag)),
                    key=lambda i: (env.equip_bag[i].elite, env.equip_bag[i].spec.tier),
                )
                weak_eq = env.equip_bag[weak_idx]
                is_no_heal = weak_eq.spec.e_no_heal if weak_eq.elite else weak_eq.spec.n_no_heal
                if is_no_heal and (has_healer or env.round_num >= 4):
                    self.last_action_tag = "equip"
                    return ACT_SELL_EQUIP
                if weak_eq.spec.name == "源石溶剂" and (not has_healer) and env.round_num <= 6:
                    self.last_action_tag = "equip"
                    return ACT_SELL_EQUIP
            if env.board and (bool(mask[ACT_EQUIP_DPS]) or bool(mask[ACT_EQUIP_TANK])):
                # 估算即将穿戴的装备偏向（与 env._equip_from_bag 默认取最高阶装备一致）
                top_eq = max(env.equip_bag, key=lambda e: (e.elite, e.spec.tier))
                off_s = float(top_eq.spec.offensive_score(top_eq.elite))
                def_s = float(top_eq.spec.defensive_score(top_eq.elite))
                if off_s >= def_s and bool(mask[ACT_EQUIP_DPS]):
                    self.last_action_tag = "equip"
                    return ACT_EQUIP_DPS
                if bool(mask[ACT_EQUIP_TANK]):
                    self.last_action_tag = "equip"
                    return ACT_EQUIP_TANK
                if bool(mask[ACT_EQUIP_DPS]):
                    self.last_action_tag = "equip"
                    return ACT_EQUIP_DPS

        return -1

    def _pick_shop_anchor(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        banned: set[str],
        reserved_slots: set[int],
    ) -> int:
        anchors: list[tuple[float, int, ShopCard, int]] = []
        for s in range(SHOP_SLOTS):
            if s in reserved_slots:
                continue
            card = env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None or not card.name:
                continue
            if _is_unbanned_anchor(card.name, banned):
                sc = self._score_anchor_card(env, card.name, banned)
                anchors.append((sc, s, card, _effective_price(env, card)))
        if not anchors:
            return -1
        anchors.sort(key=lambda x: (-x[0], x[3], x[1]))
        _sc, slot, card, eff_p = anchors[0]
        buy_act = ACT_BUY_START + slot
        if buy_act < len(mask) and bool(mask[buy_act]):
            self.stats["shop_anchors"] += 1
            self.last_action_tag = "shop_anchor"
            return buy_act

        # 钱够但满格 -> 卖 1 张最弱非对子打工卡腾位
        if env.money >= eff_p and len(env.board) >= env.deploy_cap and len(env.bench) >= BENCH_CAPACITY:
            cands = self._find_disposable_bench_indices(env, mask, banned, protect_names={card.name})
            if cands:
                self.stats["clean_bench"] += 1
                self.last_action_tag = "clean_bench"
                return ACT_SELL_START + cands[0][0]

        # 差 1–3 金 -> 卖非对子低价值打工卡凑钱抢锚点
        gap = eff_p - env.money
        if 1 <= gap <= 3:
            sell_act = self._pick_sell_for_gold_gap(
                env,
                mask,
                banned,
                gap,
                protect_names={card.name},
                max_sells=2,
            )
            if sell_act >= 0:
                self.stats["sell_for_anchor"] += 1
                self.last_action_tag = "sell_for_anchor"
                return sell_act

        # 仍买不起且未冻结 -> 锁店留到下回合买！
        if (not env.frozen) and bool(mask[ACT_FREEZE]) and env.round_num < TOTAL_ROUNDS:
            self.stats["freeze_for_anchor"] += 1
            self.last_action_tag = "freeze_for_anchor"
            return ACT_FREEZE

        if env.frozen:
            reserved_slots.add(slot)
        return -1

    def _should_pre_pivot_upgrade(self, env: StrongholdRLEnv, mask: np.ndarray, reserve: int) -> bool:
        if env.level >= 6 or not bool(mask[ACT_UPGRADE]):
            return False

        # 坎诺特利息保护：非关键升本节点保留 >= 5 金；若升本费已足够低且到节奏回合允许小幅破息升本
        if reserve > 0 and env.money - env.upgrade_cost < reserve:
            key_cannot_node = (
                (env.level == 1 and env.round_num >= 2 and env.upgrade_cost <= 4)
                or (env.level == 2 and env.round_num >= 4 and env.upgrade_cost <= 5)
                or (env.level == 3 and env.round_num >= 5 and env.upgrade_cost <= 6)
                or (env.level == 4 and env.round_num >= 7 and env.upgrade_cost <= 7)
            )
            if not key_cannot_node:
                return False

        n_board = len(env.board)
        lvl = env.level
        rnd = env.round_num
        is_sb = bool(getattr(env, "stack_boss_reward", False))

        if is_sb:
            # 联机叠层锁 1 血：健康速 4 / 速 5，尽早解锁 T5/T6 晋升与高阶锚点商店概率
            if lvl == 1:
                return n_board >= 1 or rnd >= 2
            if lvl == 2:
                return n_board >= 2 or rnd >= 3
            if lvl == 3:
                return n_board >= 3 or rnd >= 4
            if lvl == 4:
                return n_board >= 4 or rnd >= 6
            if lvl == 5:
                return rnd >= 7 and n_board >= 5
            return False

        # 单人真实血量生存：稳住前排人数与血线后再速本
        hp = int(env.hp)
        if lvl == 1:
            return n_board >= 2 or (rnd >= 2 and hp >= 18)
        if lvl == 2:
            return (n_board >= 3 and hp >= 14) or (rnd >= 4 and n_board >= 2)
        if lvl == 3:
            return (n_board >= 4 and hp >= 14) or (rnd >= 5 and n_board >= 3)
        if lvl == 4:
            return (n_board >= 5 and hp >= 15) or (rnd >= 7 and n_board >= 4 and hp >= 12)
        if lvl == 5:
            return rnd >= 8 and n_board >= 6 and hp >= 16
        return False

    def _run_post_pivot_rule(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        """已锁定阵营后委托 StrongholdRulePolicy 沿 locked_faction 决策。"""
        prev_focus = env.focus_faction
        env.focus_faction = self.locked_faction
        try:
            act = self._rule_helper.select_action(env)
        finally:
            env.focus_faction = prev_focus
        self.last_action_tag = "post_pivot_rule"
        return _ensure_legal(act, mask)

    def select_action(self, env: StrongholdRLEnv, *, allow_pivot_update: bool = True) -> int:
        """为当前状态选择一个 100% 合法的动作。"""
        mask = env.action_mask()

        # (0) V7 逐格摆位阶段：复用成熟四步协同前瞻规划
        if getattr(env, "in_placement_phase", False):
            act = self._rule_helper._pick_v7_placement_tile(env, mask)
            self.last_action_tag = "place_tile"
            return _ensure_legal(act, mask)

        # 跨局复用时的自动重置保护
        if env.round_num < self._last_round_seen or (
            env.in_strategy_pick and self._last_round_seen > 0
        ):
            self.reset()
        self._last_round_seen = int(env.round_num)

        banned = _get_banned_covenants(env, self.avoid_covenants)

        # (1) 开局 3 选 1 策略
        if env.in_strategy_pick:
            act = self._pick_opening_strategy(env, mask, banned)
            self.last_action_tag = "pick_strat"
            return act

        # 转型检测
        if self.locked_faction is None and allow_pivot_update:
            fac, card, reason = self.detect_pivot_faction(env)
            if fac is not None:
                self.locked_faction = fac
                self.pivot_round = int(env.round_num)
                self.pivot_trigger_card = card
                self.pivot_reason = reason

        # 已锁定主阵营 -> 复用 StrongholdRulePolicy
        if self.locked_faction is not None:
            return self._run_post_pivot_rule(env, mask)

        # (2) 晋升三选一商店（0 金）
        if env.in_promo_shop:
            return _ensure_legal(self._pick_pre_pivot_promo(env, mask, banned), mask)

        # (3) 「先上本后碰牌」铁律
        triple_act, reserved_slots = self._check_upgrade_before_triple(env, mask, banned)
        if triple_act >= 0:
            return _ensure_legal(triple_act, mask)

        reserve = self._compute_pre_pivot_reserve(env)

        # (4) 紧急消耗品、伊桑翻牌与已有装备穿戴/毒装销毁
        eco_eq_act = self._pick_pre_pivot_consumable_and_equip(env, mask, banned, reserve)
        if eco_eq_act >= 0:
            return _ensure_legal(eco_eq_act, mask)

        # (5) 普通商店出现未禁 PIVOT_CORE_CARDS 锚点卡
        anchor_act = self._pick_shop_anchor(env, mask, banned, reserved_slots)
        if anchor_act >= 0:
            return _ensure_legal(anchor_act, mask)

        # (6) 健康速 4 / 速 5 升本节奏
        if self._should_pre_pivot_upgrade(env, mask, reserve):
            self.stats["level_ups"] += 1
            self.last_action_tag = "level_up"
            return ACT_UPGRADE

        # (7) 抓高战力打工卡 / 留对子等碰（R1–R5 零无意义付费刷新）
        all_u = _get_all_units(env)
        non_elite_cnt: dict[str, int] = {}
        for u in all_u:
            if not u.elite:
                non_elite_cnt[u.spec.name] = non_elite_cnt.get(u.spec.name, 0) + 1
        num_pairs_held = sum(
            1 for n, cnt in non_elite_cnt.items() if cnt >= 2 and n not in TWO_MERGE_ELITE_OPS
        )

        scored_ops: list[tuple[float, bool, int, int]] = []  # (score, is_pair, eff_price, slot)
        for s in range(SHOP_SLOTS):
            if s in reserved_slots:
                continue
            act_b = ACT_BUY_START + s
            if act_b >= len(mask) or not bool(mask[act_b]):
                continue
            card = env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None:
                continue
            eff_p = _effective_price(env, card)
            if env.money - eff_p < reserve:
                continue
            sc, is_pair = self._score_tempo_operator(
                env, card, eff_p, banned, non_elite_cnt, num_pairs_held
            )
            scored_ops.append((sc, is_pair, eff_p, s))

        scored_ops.sort(key=lambda x: (-x[0], x[2], x[3]))
        if scored_ops:
            top_sc, top_pair, _top_p, top_slot = scored_ops[0]
            # 强力对子 / 神卡 / 优质打工卡直接拿
            buy_threshold = 24.0 if env.round_num <= 4 else 28.0
            if top_pair or top_sc >= buy_threshold:
                if top_pair:
                    self.stats["pair_buys"] += 1
                    self.last_action_tag = "pair_buy"
                else:
                    self.stats["tempo_buys"] += 1
                    self.last_action_tag = "tempo_buy"
                return ACT_BUY_START + top_slot

        # 非冻结状态下：免费刷新直接用；R6–R7 仅在余钱充足（>= 4 金可买高阶锚点）时轻量搜 1–2 次
        if (not env.frozen) and bool(mask[ACT_REFRESH]):
            if env.free_refreshes > 0:
                self.stats["refreshes"] += 1
                self.last_action_tag = "refresh"
                return ACT_REFRESH
            if (
                env.round_num >= 6
                and env.level >= 4
                and env.paid_refreshes_this_round < 2
                and env.money - env.refresh_cost >= max(reserve, 4)
            ):
                self.stats["refreshes"] += 1
                self.last_action_tag = "refresh"
                return ACT_REFRESH

        # 避免余钱在回合末被系统清零：非 band_cannot 时将无法吃息的余钱存成「见钱眼开玩偶」或整备区干员
        if reserve == 0:
            for s in range(SHOP_SLOTS):
                if s in reserved_slots:
                    continue
                act_b = ACT_BUY_START + s
                card = env.shop[s]
                if (
                    act_b < len(mask)
                    and bool(mask[act_b])
                    and not card.bought
                    and card.kind == "equipment"
                    and card.eq_spec is not None
                    and card.eq_spec.name == "见钱眼开玩偶"
                ):
                    self.stats["econ_consumables"] += 1
                    self.last_action_tag = "econ_consumable"
                    return act_b
            if scored_ops:
                # 优先用 1 金卡或最高分可买卡把废金转成至少 1 金的整备区资产
                best_bank = max(
                    scored_ops,
                    key=lambda x: (1 if x[2] <= 1 else 0, 1 if x[1] else 0, x[0]),
                )
                if best_bank[1]:
                    self.stats["pair_buys"] += 1
                    self.last_action_tag = "pair_buy"
                else:
                    self.stats["tempo_buys"] += 1
                    self.last_action_tag = "tempo_buy"
                return ACT_BUY_START + best_bank[3]

        # (8) 手牌满且商店存在明显更优的对子/神卡/高阶战力卡 -> 仅卖最弱非对子非锚点单卡腾位
        if len(env.board) >= env.deploy_cap and len(env.bench) >= BENCH_CAPACITY:
            best_blocked_sc = -1e9
            best_blocked_pair = False
            best_blocked_name = ""
            for s in range(SHOP_SLOTS):
                if s in reserved_slots:
                    continue
                card = env.shop[s]
                if card.bought or card.kind != "operator" or card.op_spec is None:
                    continue
                eff_p = _effective_price(env, card)
                if env.money - eff_p < reserve:
                    continue
                sc, is_pair = self._score_tempo_operator(
                    env, card, eff_p, banned, non_elite_cnt, num_pairs_held
                )
                if sc > best_blocked_sc:
                    best_blocked_sc = sc
                    best_blocked_pair = is_pair
                    best_blocked_name = card.name
            if best_blocked_name and (best_blocked_pair or best_blocked_sc >= 52.0):
                disposables = self._find_disposable_bench_indices(
                    env, mask, banned, protect_names={best_blocked_name}
                )
                if disposables and best_blocked_sc > disposables[0][2] + 18.0:
                    self.stats["clean_bench"] += 1
                    self.last_action_tag = "clean_bench"
                    return ACT_SELL_START + disposables[0][0]

        # 坎诺特回合末差 1 金满 5 金吃息 -> 卖 1 张低费非对子非锚点散卡
        if getattr(env, "strategy_id", "") == "band_cannot" and env.round_num < 14 and env.money == 4:
            disposables = self._find_disposable_bench_indices(env, mask, banned)
            cheap_disp = [d for d in disposables if d[1].spec.tier <= 2 and d[1].sell_value() >= 1]
            if cheap_disp:
                self.stats["clean_bench"] += 1
                self.last_action_tag = "clean_bench"
                return ACT_SELL_START + cheap_disp[0][0]

        # (9) 结束休整
        self.last_action_tag = "end_rest"
        if getattr(env, "enable_tile_placement", False):
            return _ensure_legal(ACT_END_BALANCED, mask)
        end_act = ACT_END_TURTLE if (env.current_preview.is_boss and bool(mask[ACT_END_TURTLE])) else ACT_END_BALANCED
        return _ensure_legal(end_act, mask)


# =============================================================================
# 混合交棒策略（HybridPivotPolicy）
# =============================================================================

SpecialistFn = Callable[
    [str, StrongholdRLEnv, np.ndarray, np.ndarray],
    tuple[int, np.ndarray | None] | None,
]


class HybridPivotPolicy:
    """
    两阶段混合策略：
      - Phase 1（pivot_teacher）：运行 PivotRuleTeacher 通用运营与「先上本后碰牌」；
      - Phase 2（specialist / rule_fallback）：一旦触发 locked_faction，立即同步
        env.focus_faction（若 sync_env_focus=True），并在当步交棒给对应阵营专精模型
        specialist_fn(locked_faction, env, obs, mask) -> (action, logits_or_none)；
        全程套用 apply_transition_sell_guard 防止交棒过渡期误卖核心锚点与主阵营卡。
    """

    def __init__(
        self,
        specialist_fn: SpecialistFn | None = None,
        *,
        pool: str = "coop",
        teacher: PivotRuleTeacher | None = None,
        transition_guard_rounds: int = 2,
        sync_env_focus: bool = True,
        avoid_covenants: Iterable[str] | None = None,
    ) -> None:
        self.specialist_fn: SpecialistFn | None = specialist_fn
        self.pool: str = "solo" if str(pool).strip().lower() == "solo" else "coop"
        self.avoid_covenants: frozenset[str] = frozenset(_normalize_faction_set(avoid_covenants))
        self.teacher: PivotRuleTeacher = (
            teacher
            if teacher is not None
            else PivotRuleTeacher(pool=self.pool, avoid_covenants=self.avoid_covenants)
        )
        self.transition_guard_rounds: int = max(0, int(transition_guard_rounds))
        self.sync_env_focus: bool = bool(sync_env_focus)
        self._fallback_rule: StrongholdRulePolicy = StrongholdRulePolicy()

        self.locked_faction: str | None = None
        self.pivot_round: int | None = None
        self.pivot_trigger_card: str | None = None
        self.pivot_reason: str = ""
        self._last_round_seen: int = 0
        self._guard_blocked_count: int = 0
        self._teacher_steps: int = 0
        self._specialist_steps: int = 0
        self._fallback_steps: int = 0

    def reset(self) -> None:
        """重置单局状态、内部老师与统计计数。"""
        self.teacher.reset()
        self._fallback_rule.reset_episode_state()
        self.locked_faction = None
        self.pivot_round = None
        self.pivot_trigger_card = None
        self.pivot_reason = ""
        self._last_round_seen = 0
        self._guard_blocked_count = 0
        self._teacher_steps = 0
        self._specialist_steps = 0
        self._fallback_steps = 0

    @property
    def stats(self) -> dict[str, int]:
        merged = dict(self.teacher.stats)
        merged["guard_blocked"] = self._guard_blocked_count
        merged["teacher_steps"] = self._teacher_steps
        merged["specialist_steps"] = self._specialist_steps
        merged["fallback_steps"] = self._fallback_steps
        return merged

    def _run_fallback_rule(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        prev_focus = env.focus_faction
        if self.locked_faction:
            env.focus_faction = self.locked_faction
        try:
            act = self._fallback_rule.select_action(env)
        finally:
            if not self.sync_env_focus:
                env.focus_faction = prev_focus
        return _ensure_legal(act, mask)

    def select_action(
        self,
        env: StrongholdRLEnv,
        obs: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """执行单步混合决策，返回 (legal_action, meta)。"""
        if env.round_num < self._last_round_seen or (
            env.in_strategy_pick and self._last_round_seen > 0
        ):
            self.reset()
        self._last_round_seen = int(env.round_num)

        mask_arr = (
            np.asarray(env.action_mask(), dtype=np.bool_).reshape(-1)
            if mask is None
            else np.asarray(mask, dtype=np.bool_).reshape(-1)
        )

        # 若外部手动锁定了 teacher.locked_faction，保持同步
        if self.locked_faction is None and self.teacher.locked_faction is not None:
            self.locked_faction = self.teacher.locked_faction
            self.pivot_round = self.teacher.pivot_round
            self.pivot_trigger_card = self.teacher.pivot_trigger_card
            self.pivot_reason = self.teacher.pivot_reason

        just_pivoted = False
        in_place = bool(getattr(env, "in_placement_phase", False))
        if self.locked_faction is None and (not env.in_strategy_pick) and (not in_place):
            fac, card, reason = self.teacher.detect_pivot_faction(env, avoid=self.avoid_covenants)
            if fac is not None:
                self.locked_faction = fac
                self.pivot_round = int(env.round_num)
                self.pivot_trigger_card = card
                self.pivot_reason = reason
                self.teacher.locked_faction = fac
                self.teacher.pivot_round = self.pivot_round
                self.teacher.pivot_trigger_card = card
                self.teacher.pivot_reason = reason
                just_pivoted = True
                if self.sync_env_focus:
                    env.focus_faction = fac

        # Phase 1：尚未锁定阵营，运行 PivotRuleTeacher
        if self.locked_faction is None:
            act = _ensure_legal(self.teacher.select_action(env, allow_pivot_update=False), mask_arr)
            self._teacher_steps += 1
            meta: dict[str, Any] = {
                "phase": "pivot_teacher",
                "locked_faction": None,
                "just_pivoted": False,
                "pivot_round": None,
                "pivot_trigger_card": None,
                "pivot_reason": "",
                "action_tag": self.teacher.last_action_tag,
                "guard_blocked": False,
                "guard_reason": "",
                "teacher_logits": None,
            }
            return act, meta

        # Phase 2：已锁定阵营（含本步刚刚触发转型），立即交棒专精模型或平滑回退规则
        refresh_focus = self.sync_env_focus and (just_pivoted or env.focus_faction != self.locked_faction)
        if refresh_focus:
            env.focus_faction = self.locked_faction

        spec_res: tuple[int, np.ndarray | None] | None = None
        if self.specialist_fn is not None:
            obs_arr = (
                np.asarray(env.get_obs(), dtype=np.float32)
                if obs is None or refresh_focus
                else np.asarray(obs, dtype=np.float32)
            )
            spec_res = self.specialist_fn(self.locked_faction, env, obs_arr, mask_arr)

        if spec_res is not None:
            if isinstance(spec_res, tuple):
                raw_act = int(spec_res[0])
                logits = spec_res[1]
            else:
                raw_act = int(spec_res)
                logits = None

            if not (0 <= raw_act < int(mask_arr.shape[0]) and bool(mask_arr[raw_act])):
                if logits is not None:
                    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
                    valid_idx = [int(i) for i in np.flatnonzero(mask_arr) if i < lg.shape[0]]
                    if valid_idx:
                        raw_act = max(
                            valid_idx,
                            key=lambda i: (float(lg[i]) if np.isfinite(lg[i]) else -1e30, -i),
                        )
                    else:
                        raw_act = self._run_fallback_rule(env, mask_arr)
                else:
                    raw_act = self._run_fallback_rule(env, mask_arr)

            # 仅当无 logits 且原动作确实会被拦截时才懒算规则兜底动作
            fb_act: int | None = None
            if logits is None and _sell_block_reason(
                env, raw_act, self.locked_faction, self.pivot_round, self.transition_guard_rounds
            ):
                fb_act = self._run_fallback_rule(env, mask_arr)

            safe_act, was_blocked, guard_reason = apply_transition_sell_guard(
                env,
                raw_act,
                mask_arr,
                locked_faction=self.locked_faction,
                pivot_round=self.pivot_round,
                logits=logits,
                transition_guard_rounds=self.transition_guard_rounds,
                fallback_action=fb_act,
            )
            safe_act = _ensure_legal(safe_act, mask_arr)
            if was_blocked:
                self._guard_blocked_count += 1
            self._specialist_steps += 1
            teacher_logits_out: np.ndarray | None = None
            if logits is not None:
                lg_out = np.asarray(logits, dtype=np.float32).reshape(-1)
                if lg_out.shape[0] == int(mask_arr.shape[0]):
                    teacher_logits_out = lg_out
            meta = {
                "phase": "specialist",
                "locked_faction": self.locked_faction,
                "just_pivoted": just_pivoted,
                "pivot_round": self.pivot_round,
                "pivot_trigger_card": self.pivot_trigger_card,
                "pivot_reason": self.pivot_reason,
                "action_tag": "specialist_guard_override" if was_blocked else "specialist",
                "guard_blocked": was_blocked,
                "guard_reason": guard_reason,
                "teacher_logits": teacher_logits_out,
            }
            return safe_act, meta

        # 无可用专精权重：平滑回退 StrongholdRulePolicy 并同样经过防误卖护栏
        raw_fb = self._run_fallback_rule(env, mask_arr)
        safe_act, was_blocked, guard_reason = apply_transition_sell_guard(
            env,
            raw_fb,
            mask_arr,
            locked_faction=self.locked_faction,
            pivot_round=self.pivot_round,
            logits=None,
            transition_guard_rounds=self.transition_guard_rounds,
            fallback_action=ACT_END_BALANCED,
        )
        safe_act = _ensure_legal(safe_act, mask_arr)
        if was_blocked:
            self._guard_blocked_count += 1
        self._fallback_steps += 1
        meta = {
            "phase": "rule_fallback",
            "locked_faction": self.locked_faction,
            "just_pivoted": just_pivoted,
            "pivot_round": self.pivot_round,
            "pivot_trigger_card": self.pivot_trigger_card,
            "pivot_reason": self.pivot_reason,
            "action_tag": "rule_fallback_guard_override" if was_blocked else "rule_fallback",
            "guard_blocked": was_blocked,
            "guard_reason": guard_reason,
            "teacher_logits": None,
        }
        return safe_act, meta


__all__ = [
    "EXCLUDED_PIVOT_ECON_CARDS",
    "PIVOT_CORE_CARDS",
    "WAVE18_FACTION_PRIOR",
    "SOLO_FACTION_PRIOR",
    "FACTION_TO_COOP_ONNX",
    "FACTION_TO_SOLO_ONNX",
    "FACTION_TO_WAVE18_PT",
    "FACTION_TO_WAVE19_PT",
    "FACTION_TO_WAVE21_PT",
    "FACTION_TO_WAVE22_PT",
    "FACTION_TO_W22_STAGING_ONNX",
    "apply_transition_sell_guard",
    "PivotRuleTeacher",
    "HybridPivotPolicy",
]
