"""Convert the workbench's *observed* pieces into one AlphaArk seat.

This module does not run an RL step, synthesize a shop, sort a lineup or invoke
the workbench's policy. Slots and IDs are deliberately kept separate: even two
identical operators can have different items and different target positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import copy, deepcopy
import json
from pathlib import Path
import re
import time
import unicodedata
from typing import Any, Sequence

from .alphaark_ready import ranked_probabilities
from .model_catalog import shared_data
from .model_registry import (
    ALPHAARK_MODEL_ID as ID, ALPHAARK_STABLE_ID as STABLE_ID,
    ALPHAARK_BLOODWOLF_ID as BLOODWOLF_ID, ALPHAARK_DAMAZTIC_ID as DAMAZTIC_ID,
    ALPHAARK_CARRY_V2_ID as CARRY_V2_ID, ALPHAARK_CARRY_V23_ID as CARRY_V23_ID,
    UNIFIED_METAV3_ID, UNIFIED_CARRY_ID, NATIVE_CARRY_IDS, UNIFIED_IDS,
    COMMUNITY_NATIVE_IDS, COMMUNITY_NATIVE_PREFERRED,
    CARRY_V4_PREFERRED, NATIVE_PROFILES,
)
from .alphaark_community import COMMUNITY_ROOTS, community_runtimes
from .alphaark_rain import RAIN_ID, RAIN_LABEL, RAIN_ROOT, rain_runtime
from .alphaark_runtime import (
    AlphaArkError,
    BLOODWOLF_ROOT,
    CARRY_V2_ROOT,
    CARRY_V23_ROOT,
    CARRY_V4_ROOTS,
    DAMAZTIC_ROOT,
    ROOT,
    STABLE_ROOT,
    UNIFIED_METAV3_ROOT,
    bloodwolf_runtime,
    carry_v2_runtime,
    carry_v23_runtime,
    carry_v4_runtimes,
    damaztic_runtime,
    runtime,
    stable_runtime,
    unified_carry_runtime,
    unified_metav3_runtime,
)
from .onnx_brain import (
    ACT_BUY_START, ACT_FREEZE, ACT_REFRESH, ACT_UPGRADE, OP_PRICE_BY_TIER, SPECIAL_ONE_GOLD_OPS,
    EquipInst, OnnxStrongholdBrain, PlacedUnit, UnitInst, compute_attack_cells,
)
from .alphaark_sim_rerank import (
    DEFAULT_LAYOUT_SEARCH_EVALS,
    DEFAULT_LAYOUT_SEARCH_ROUNDS,
    DEFAULT_LAYOUT_SEARCH_SECONDS,
    DEFAULT_LAYOUT_VALIDATION_SEEDS,
    DEFAULT_LAYOUT_VALIDATION_TOP_K,
    LayoutControl,
    prediction_metrics,
    prediction_score,
)

LABEL = "AlphaArk · 经济 v0.3.2 / 摆位 v0.2.0 / 评分 v0.1.0"
STABLE_LABEL = "AlphaArk · 原版低换位（原版权重 / 极小换位惩罚 + 防互换）"
BLOODWOLF_LABEL = "AlphaArk · 血狼电表倒转超叠版（P2 速杀超叠 / 原版摆位+评分）"
DAMAZTIC_LABEL = "AlphaArk · 血狼变形者集群专精版（同构体广度微调 / 原版摆位+评分）"
UNIFIED_METAV3_LABEL = "UnifiedBrain-MetaV3 · 血狼版（上限） · CPU"
UNIFIED_CARRY_LABEL = "UnifiedBrain-MetaV3 · 兜底版 V6.1 IT24 · CPU"
CARRY_V23_LABEL = "AlphaArk · 四策略兜底 V2.3 IT64（999 层 / 原版双网）"
CARRY_V2_LABEL = "AlphaArk · 原版999层兜底V2（终极模拟3倍波 / 原版双网）"
# 原版低换位衍生版定稿参数（5090 256 局 no_link 与 gate=0.00–0.25 配对曲线 + 6 图 R4–R11 残局实测标定）
STABLE_MOVE_PENALTY = 0.05
STABLE_TURN_PENALTY = 0.04
STABLE_CYCLE_PENALTY = 0.03
STABLE_NO_LINK = True
BAND = "band_bonus"
DAMAZTIC_BAND = "band_damaztic"
# 保留旧 14 非复奏策略元组供外部导入兼容
BLOODWOLF_BANDS: tuple[str, ...] = (
    "band_harold",
    "band_damaztic",
    "band_amiya",
    "band_sarkazb",
    "band_ioleta",
    "band_jesica",
    "band_weakness",
    "band_bond",
    "band_kjerag",
    "band_mlynar",
    "band_smith",
    "band_lmlee",
    "band_pepe",
    "band_cannot",
)
# 原版与新版血狼默认开局策略顺位（复奏优先，但支持全策略运行与自由顺延）
ALPHAARK_DEFAULT_BANDS: tuple[str, ...] = (
    BAND,
    "band_amiya",
    "band_ioleta",
    "band_sarkazb",
    "band_weakness",
    "band_cannot",
    "band_smith",
    "band_lmlee",
    "band_harold",
    "band_damaztic",
    "band_jesica",
    "band_kjerag",
    "band_mlynar",
    "band_pepe",
    "band_bond",
)
BLOODWOLF_DEFAULT_BAND = BAND
FACING = {"left", "right", "up", "down"}
_LAYOUT_FACING_ORDER = ("right", "down", "left", "up")
UNSUPPORTED_VERSION_REASON_CODE = "unsupported_version_entry"
ALPHAARK_SUPPORTED_MAPS: frozenset[str] = frozenset(
    {"m01", "m02", "m03", "m04", "m05", "m06", "m09", "m10", "m11", "m12"}
)
_PLACEHOLDER_ID_RE = re.compile(r"^#\d+$")
_ACT_AUTOCHESS_PREFIX_RE = re.compile(r"^act\d+autochess_", re.IGNORECASE)
_MAP_ID_CANDIDATE_RE = re.compile(r"^m\d+$", re.IGNORECASE)


class AlphaArkOfferFull(AlphaArkError):
    """满员时模型只能跳过，但实机没有跳过按钮。"""


class AlphaArkPriceMismatch(AlphaArkError):
    reason_code = "shop_price_conflict"

    def __init__(self, slot, name, observed, expected):
        super().__init__(f"「{name}」画面价格 {observed} 与模型价格 {expected} 不一致，请核实后再购买")
        self.slot = slot
        self.name = name
        self.observed = observed
        self.expected = expected


class AlphaArkUnsupportedEntryError(AlphaArkError):
    """新版本表外未知条目异常（模型词表未收录，重拍无法恢复，应直接清晰提示人工接管）。"""

    reason_code: str = UNSUPPORTED_VERSION_REASON_CODE

    def __init__(
        self,
        message: str,
        *,
        entry_kind: str = "unknown",
        entries: tuple[str, ...] | list[str] | set[str] = (),
        reason_code: str = UNSUPPORTED_VERSION_REASON_CODE,
    ):
        super().__init__(message)
        self.reason_code = str(reason_code or UNSUPPORTED_VERSION_REASON_CODE)
        self.entry_kind = str(entry_kind or "unknown")
        self.entries = tuple(dict.fromkeys(str(x).strip() for x in (entries or ()) if str(x).strip()))


# Confirmed in live play. These effects need a free equip slot before
# consumption. A full recipient opens the destructive replacement dialog.
NEEDS_FREE_SLOT_ON_USE = frozenset({"驮兽储蓄罐", "人事部文档", "随身身份牌", "一次性促销券"})


def equip_capacity(name: str) -> int:
    return 6 if name == "暴躁铁皮" else 2


@dataclass
class Seat:
    state: dict
    slots: dict[int, int] = field(default_factory=dict)  # native index -> physical shop column
    pieces: dict[int, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    unknown_board: set[tuple[int, int]] = field(default_factory=set)
    layout_control: LayoutControl = field(default_factory=LayoutControl, repr=False, compare=False)

    def identity(self, uid: int) -> dict:
        if uid not in self.pieces:
            raise AlphaArkError("引擎返回了过期的干员或装备编号")
        return self.pieces[uid]

    def add(self, area: str, row: dict, *, display_name: str | None = None):
        uid = row["uid"]
        if uid in self.pieces:
            raise AlphaArkError("整备区或场上出现重复编号")
        # The native model sees its original vocabulary. Touches and receipts
        # look up this same UID in the display ledger, never by a translated name.
        self.pieces[uid] = (dict(row, name=display_name, canonical_name=row["name"], is_stand_in=True)
                            if display_name and display_name != row["name"] else row)
        self.state[area].append(row)


@dataclass
class Choice:
    kind: str
    label: str
    raw: dict
    slot: int | None = None
    placement: dict | None = None
    ready_review: str = ""


@dataclass(frozen=True)
class ProtoRankedCard:
    opt_idx: int
    oid: str
    kind: str  # "bounty" | "tactic" | "item"
    name: str
    desc: str
    coin: int
    tier: int
    is_golden: bool
    logit: float
    rank: int
    enemy_key: str = ""
    payout: str = ""


_OFFICIAL_CHOICE_TABLES_CACHE: dict[Path, dict[str, dict[str, Any]]] = {}
_SKILL_CHANGE_OID_PREFIXES: tuple[str, ...] = (
    "band_skill",
    "aceffect_band_",
    "eff_band",
    "skill_change",
)


def _resolve_choice_data_root(asset_root: Path | None = None) -> Path:
    if asset_root is not None:
        if (asset_root / "data" / "choices.json").is_file() and (asset_root / "data" / "items.json").is_file():
            return asset_root
    return shared_data(ROOT.parent, "choices.json", "items.json").parent


def _load_official_choice_tables(asset_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """只读加载并缓存官方 choices.json / items.json（及可选 effects.json）索引表。"""
    root = _resolve_choice_data_root(asset_root)
    cached = _OFFICIAL_CHOICE_TABLES_CACHE.get(root)
    if cached is not None:
        return cached
    bounty_by_id: dict[str, dict[str, Any]] = {}
    tactic_by_id: dict[str, dict[str, Any]] = {}
    event_by_id: dict[str, dict[str, Any]] = {}
    item_by_id: dict[str, dict[str, Any]] = {}
    item_by_effect_id: dict[str, str] = {}
    effect_by_id: dict[str, dict[str, Any]] = {}

    try:
        choices_path = root / "data" / "choices.json"
        if choices_path.is_file():
            raw_choices = json.loads(choices_path.read_bytes())
            if isinstance(raw_choices, dict):
                raw_events = raw_choices.get("events")
                if isinstance(raw_events, dict):
                    for eid, ev in raw_events.items():
                        if isinstance(ev, dict):
                            event_by_id[str(eid)] = dict(ev)
                raw_cards = raw_choices.get("cards")
                if isinstance(raw_cards, dict):
                    for row in raw_cards.get("bounty") or ():
                        if isinstance(row, dict) and row.get("effectId"):
                            bounty_by_id[str(row["effectId"])] = dict(row)
                    for row in raw_cards.get("tactic") or ():
                        if isinstance(row, dict) and row.get("effectId"):
                            tactic_by_id[str(row["effectId"])] = dict(row)
    except Exception:
        pass

    try:
        items_path = root / "data" / "items.json"
        if items_path.is_file():
            raw_items = json.loads(items_path.read_bytes())
            if isinstance(raw_items, dict):
                for item_key, row in raw_items.items():
                    if not isinstance(row, dict):
                        continue
                    cid = str(row.get("id") or item_key).strip()
                    if not cid:
                        continue
                    item_by_id[cid] = dict(row)
                    eff_id = str(row.get("effectId") or "").strip()
                    if eff_id:
                        item_by_effect_id[eff_id] = cid
                # 对 24 条未直接入 items.json 的冗余 eff_acgarm* 做 eff_acgarm -> eff_acarm 安全回退映射到唯一 chess_item_*
                for eff_id, cid in list(item_by_effect_id.items()):
                    if eff_id.startswith("eff_acarm"):
                        g_eff = "eff_acgarm" + eff_id[len("eff_acarm"):]
                        if g_eff not in item_by_effect_id:
                            item_by_effect_id[g_eff] = cid
    except Exception:
        pass

    try:
        effects_path = root / "data" / "effects.json"
        if effects_path.is_file():
            raw_effects = json.loads(effects_path.read_bytes())
            if isinstance(raw_effects, dict):
                for eff_id, row in raw_effects.items():
                    if isinstance(row, dict):
                        effect_by_id[str(eff_id)] = row
    except Exception:
        pass

    tables = {
        "bounty_by_id": bounty_by_id,
        "tactic_by_id": tactic_by_id,
        "item_by_id": item_by_id,
        "item_by_effect_id": item_by_effect_id,
        "event_by_id": event_by_id,
        "effect_by_id": effect_by_id,
    }
    if bounty_by_id or tactic_by_id or item_by_id or event_by_id:
        _OFFICIAL_CHOICE_TABLES_CACHE[root] = tables
    return tables


def _is_skill_change_event(event_id: str | None, event_by_id: dict[str, dict[str, Any]]) -> bool:
    eid = str(event_id or "").strip()
    if not eid:
        return False
    if eid.lower().startswith("skill_change"):
        return True
    ev = event_by_id.get(eid)
    if isinstance(ev, dict):
        if str(ev.get("choiceType") or "").strip().upper() == "SKILL_CHANGE":
            return True
        if str(ev.get("effectType") or "").strip().upper() == "BAND_SKILL":
            return True
        if str(ev.get("type") or "").strip().lower() == "skill_change":
            return True
    return False


def _is_skill_change_oid(oid: str, effect_by_id: dict[str, dict[str, Any]] | None = None) -> bool:
    low = oid.lower()
    if low.startswith(_SKILL_CHANGE_OID_PREFIXES):
        return True
    if effect_by_id:
        eff = effect_by_id.get(oid)
        if isinstance(eff, dict) and str(eff.get("effectType") or "").strip().upper() == "BAND_SKILL":
            return True
    return False


def _describe_proto_decision_card_from_tables(
    oid: Any,
    event_id: str | None,
    tables: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    clean_oid = str(oid or "").strip()
    bounty_by_id = tables.get("bounty_by_id") or {}
    tactic_by_id = tables.get("tactic_by_id") or {}
    item_by_id = tables.get("item_by_id") or {}
    item_by_effect_id = tables.get("item_by_effect_id") or {}
    event_by_id = tables.get("event_by_id") or {}
    effect_by_id = tables.get("effect_by_id") or {}

    if _is_skill_change_event(event_id, event_by_id) or _is_skill_change_oid(clean_oid, effect_by_id):
        eff = effect_by_id.get(clean_oid) if clean_oid else None
        return {
            "oid": clean_oid,
            "kind": "skill_change",
            "card_id": "",
            "name": str((eff or {}).get("name") or clean_oid),
            "desc": str((eff or {}).get("desc") or ""),
            "coin": 0,
            "tier": 0,
            "is_golden": False,
            "enemy_key": "",
            "payout": "",
            "supported": False,
            "is_skill_change": True,
        }

    if clean_oid in bounty_by_id:
        row = bounty_by_id[clean_oid]
        return {
            "oid": clean_oid,
            "kind": "bounty",
            "card_id": str(row.get("effectId") or clean_oid),
            "name": str(row.get("name") or clean_oid),
            "desc": str(row.get("desc") or ""),
            "coin": int(row.get("coin") or 0),
            "tier": int(row.get("tier") or 1),
            "is_golden": False,
            "enemy_key": str(row.get("enemyKey") or ""),
            "payout": str(row.get("payout") or ""),
            "supported": True,
            "is_skill_change": False,
        }

    if clean_oid in tactic_by_id:
        row = tactic_by_id[clean_oid]
        return {
            "oid": clean_oid,
            "kind": "tactic",
            "card_id": str(row.get("effectId") or clean_oid),
            "name": str(row.get("name") or clean_oid),
            "desc": str(row.get("desc") or ""),
            "coin": 0,
            "tier": int(row.get("tier") or 1),
            "is_golden": False,
            "enemy_key": "",
            "payout": "",
            "supported": True,
            "is_skill_change": False,
        }

    item_id = ""
    if clean_oid in item_by_id:
        item_id = clean_oid
    elif clean_oid in item_by_effect_id:
        item_id = str(item_by_effect_id[clean_oid] or "")
    elif clean_oid.startswith("eff_acgarm"):
        fallback_eff = "eff_acarm" + clean_oid[len("eff_acgarm"):]
        item_id = str(item_by_effect_id.get(fallback_eff) or "")

    if item_id and item_id in item_by_id:
        row = item_by_id[item_id]
        return {
            "oid": clean_oid,
            "kind": "item",
            "card_id": item_id,  # 强制归一为 chess_item_*，严禁把 eff_acarm* 传给 op="card"
            "name": str(row.get("name") or item_id),
            "desc": str(row.get("desc") or ""),
            "coin": 0,
            "tier": int(row.get("tier") or 1),
            "is_golden": bool(row.get("isGolden")),
            "enemy_key": "",
            "payout": "",
            "supported": True,
            "is_skill_change": False,
        }

    eff = effect_by_id.get(clean_oid) if clean_oid else None
    return {
        "oid": clean_oid,
        "kind": "unknown",
        "card_id": "",
        "name": str((eff or {}).get("name") or clean_oid),
        "desc": str((eff or {}).get("desc") or ""),
        "coin": 0,
        "tier": 0,
        "is_golden": False,
        "enemy_key": "",
        "payout": "",
        "supported": False,
        "is_skill_change": False,
    }


def describe_proto_decision_card(oid: str, event_id: str | None = None) -> dict[str, Any]:
    """模块级只读查询：把协议抉择卡 oid 无损翻译为可读元信息（支持非 AlphaArk 大脑直接调用，绝不抛异常）。"""
    try:
        tables = _load_official_choice_tables(ROOT)
        return _describe_proto_decision_card_from_tables(oid, event_id, tables)
    except Exception:
        clean_oid = str(oid or "").strip()
        return {
            "oid": clean_oid,
            "kind": "unknown",
            "card_id": "",
            "name": clean_oid,
            "desc": "",
            "coin": 0,
            "tier": 0,
            "is_golden": False,
            "enemy_key": "",
            "payout": "",
            "supported": False,
            "is_skill_change": False,
        }


def _norm_reward_text(s: str | None) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(s or ""))).lower()


def _extract_bounty_enemy_core(desc_norm: str) -> str:
    m = re.search(r"添加\d+只(.+?)(?:将其|若各自|但不获得|$)", desc_norm)
    return m.group(1) if m else ""


def _extract_reward_coin(text_norm: str) -> int | None:
    m = re.search(r"获得(\d+)资金", text_norm)
    if m:
        return int(m.group(1))
    if "不获得资金" in text_norm:
        return 0
    return None


class AlphaArkBrain(OnnxStrongholdBrain):
    """Inherit the public OCR ledger and control interface only."""

    is_alphaark = True

    def __init__(
        self,
        *,
        data_dir=None,
        runner=None,
        variant: str = ID,
        difficulty_mode: str | None = None,
    ):
        clean_diff = str(difficulty_mode or "").strip() or None
        super().__init__(
            brain_mode="onnx",
            model_path=None,
            data_dir=data_dir,
            difficulty_mode=clean_diff,
        )
        self.teacher = None
        self.enable_battle_sim_rerank = True
        self.battle_sim_search_evals = DEFAULT_LAYOUT_SEARCH_EVALS
        self.battle_sim_search_seconds = DEFAULT_LAYOUT_SEARCH_SECONDS
        self.battle_sim_search_rounds = DEFAULT_LAYOUT_SEARCH_ROUNDS
        self.battle_sim_validation_seeds = DEFAULT_LAYOUT_VALIDATION_SEEDS
        self.battle_sim_validation_top_k = DEFAULT_LAYOUT_VALIDATION_TOP_K
        self.last_layout_rerank: dict[str, Any] | None = None
        self._layout_live_context: dict[str, Any] = {}
        self.enable_lookahead_placement = False
        self.auto_flip_ethan = False
        if variant == DAMAZTIC_ID:
            self.variant = DAMAZTIC_ID
            self._asset_root = DAMAZTIC_ROOT
            default_runner = damaztic_runtime
            init_band = DAMAZTIC_BAND
        elif variant == BLOODWOLF_ID:
            self.variant = BLOODWOLF_ID
            self._asset_root = BLOODWOLF_ROOT
            default_runner = bloodwolf_runtime
            init_band = BAND
        elif variant == STABLE_ID:
            self.variant = STABLE_ID
            self._asset_root = STABLE_ROOT
            default_runner = stable_runtime
            init_band = BAND
        elif variant in CARRY_V4_PREFERRED:
            self.variant = variant
            self._asset_root = CARRY_V4_ROOTS[variant]
            default_runner = carry_v4_runtimes[variant]
            init_band = CARRY_V4_PREFERRED[variant][0]
        elif variant in NATIVE_CARRY_IDS:
            self.variant = variant
            v23 = variant == CARRY_V23_ID
            self._asset_root = CARRY_V23_ROOT if v23 else CARRY_V2_ROOT
            default_runner = carry_v23_runtime if v23 else carry_v2_runtime
            init_band = BAND
        elif variant == RAIN_ID:
            self.variant = RAIN_ID
            self._asset_root = RAIN_ROOT
            default_runner = rain_runtime
            init_band = BAND
        elif variant in COMMUNITY_NATIVE_IDS:
            self.variant = variant
            self._asset_root = COMMUNITY_ROOTS[variant]
            default_runner = community_runtimes[variant]
            init_band = COMMUNITY_NATIVE_PREFERRED.get(variant, (BAND,))[0]
        elif variant in UNIFIED_IDS:
            self.variant = variant
            use_carry = variant == UNIFIED_CARRY_ID
            self._asset_root = UNIFIED_METAV3_ROOT / "carry_v61" if use_carry else UNIFIED_METAV3_ROOT
            default_runner = unified_carry_runtime if use_carry else unified_metav3_runtime
            init_band = BAND
        else:
            self.variant = ID
            self._asset_root = ROOT
            default_runner = runtime
            init_band = BAND
        self.runner = default_runner if runner is None else runner
        self.device_info = self.runner.request("status")
        names = self.runner.request("catalog")
        self.ops = frozenset(names["operators"])
        self.gear = frozenset(names["items"])
        self.supported_maps = self._load_supported_maps(names)
        self.diy_names = self._load_diy()
        self.stand_in_map: dict[str, str] = {}
        self.stand_in_variants: dict[str, tuple[str, ...]] = {}
        choice_tables = _load_official_choice_tables(self._asset_root)
        self.bounty_by_id: dict[str, dict[str, Any]] = dict(choice_tables["bounty_by_id"])
        self.tactic_by_id: dict[str, dict[str, Any]] = dict(choice_tables["tactic_by_id"])
        self.item_by_id: dict[str, dict[str, Any]] = dict(choice_tables["item_by_id"])
        self.item_by_effect_id: dict[str, str] = dict(choice_tables["item_by_effect_id"])
        self.event_by_id: dict[str, dict[str, Any]] = dict(choice_tables["event_by_id"])
        self._effect_by_id: dict[str, dict[str, Any]] = dict(choice_tables["effect_by_id"])
        self._new_round(None)
        self.set_strategy(init_band)

    @staticmethod
    def _normalize_map_id(raw_map_id: str | None) -> str:
        text = str(raw_map_id or "").strip()
        if not text:
            return ""
        return _ACT_AUTOCHESS_PREFIX_RE.sub("", text)

    @staticmethod
    def _is_placeholder_id(name: str | None) -> bool:
        return bool(_PLACEHOLDER_ID_RE.match(str(name or "").strip()))

    def _is_unsupported_operator(self, name: str | None) -> bool:
        clean = str(name or "").strip()
        if not clean or clean in self.ops:
            return False
        return self._is_placeholder_id(clean) or (clean in self.env.catalog.operators)

    def _is_unsupported_equipment(self, name: str | None) -> bool:
        clean = str(name or "").strip()
        if not clean or clean in self.gear:
            return False
        return self._is_placeholder_id(clean) or (clean in self.env.catalog.equipments)

    def _load_supported_maps(self, names: dict[str, Any]) -> frozenset[str]:
        raw_maps = names.get("maps") if isinstance(names, dict) else None
        if isinstance(raw_maps, (list, tuple, set)):
            parsed = {
                norm
                for item in raw_maps
                if (norm := self._normalize_map_id(str(item)))
            }
            if parsed:
                return frozenset(parsed)
        for root_dir in (self._asset_root, ROOT):
            stages_path = root_dir / "data" / "stages.json"
            if not stages_path.is_file():
                continue
            try:
                stages = json.loads(stages_path.read_bytes())
            except Exception:
                continue
            if isinstance(stages, dict):
                parsed = {
                    norm
                    for key in stages
                    if (norm := self._normalize_map_id(str(key))) and _MAP_ID_CANDIDATE_RE.match(norm)
                }
                if parsed:
                    return frozenset(parsed)
        return ALPHAARK_SUPPORTED_MAPS

    def _record_unsupported_entry(
        self,
        *,
        entry_kind: str,
        entries: tuple[str, ...] | list[str] | set[str],
        message: str,
        detail: dict[str, Any] | None = None,
    ) -> AlphaArkUnsupportedEntryError:
        err = AlphaArkUnsupportedEntryError(
            message,
            entry_kind=entry_kind,
            entries=entries,
            reason_code=UNSUPPORTED_VERSION_REASON_CODE,
        )
        prev = dict(getattr(self, "last_decision", None) or {})
        self.last_decision = {
            **prev,
            "round": int(getattr(self.env, "round_num", 0) or 0),
            "action": "pause_takeover",
            "label": "版本表外条目停手",
            "reason": message,
            "reason_code": err.reason_code,
            "entry_kind": err.entry_kind,
            "unsupported_entries": list(err.entries),
            "engine": self.variant,
            **({"unsupported_detail": dict(detail)} if detail else {}),
        }
        return err

    def _validate_supported_map(self, mid: str, *, raw_map_id: str = "") -> None:
        if not mid:
            return
        in_catalog = mid in self.env.catalog.maps
        if mid not in self.supported_maps and (in_catalog or bool(_MAP_ID_CANDIDATE_RE.match(mid))):
            raise self._record_unsupported_entry(
                entry_kind="map",
                entries=(mid,),
                message=(
                    f"地图「{mid}」不在当前 AlphaArk 模型支持地图集合中"
                    f"（新版本地图未收录，reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                    "已停止自动操作，请人工接管"
                ),
                detail={
                    "map_id": mid,
                    "raw_map_id": raw_map_id or mid,
                    "in_catalog": in_catalog,
                    "supported_maps": sorted(self.supported_maps),
                },
            )
        if not in_catalog:
            raise AlphaArkError("地图与当前版本不匹配")

    @property
    def active_engine_name(self):
        if self.variant == DAMAZTIC_ID:
            return DAMAZTIC_LABEL
        if self.variant == STABLE_ID:
            return STABLE_LABEL
        if self.variant in CARRY_V4_PREFERRED:
            return NATIVE_PROFILES[self.variant].display_name
        if self.variant in NATIVE_CARRY_IDS:
            return CARRY_V23_LABEL if self.variant == CARRY_V23_ID else CARRY_V2_LABEL
        if self.variant == RAIN_ID:
            return RAIN_LABEL
        if self.variant in COMMUNITY_NATIVE_IDS:
            return NATIVE_PROFILES[self.variant].display_name
        if self.variant == UNIFIED_CARRY_ID:
            return UNIFIED_CARRY_LABEL
        if self.variant == UNIFIED_METAV3_ID:
            return UNIFIED_METAV3_LABEL
        if self.variant == BLOODWOLF_ID:
            return BLOODWOLF_LABEL
        if getattr(self, "device_info", {}).get("econ") == "0.3.0":
            return "AlphaArk · 经济 v0.3.0 / 摆位与评分 v0.1.0"
        return LABEL

    def set_strategy(self, strategy_id: str) -> None:
        """支持 AlphaArk 全量策略（含复奏及任意 band_* 策略），避免被工作台 STRAT_META 白名单静默丢弃。"""
        sid = str(strategy_id or "").strip()
        if sid in BLOODWOLF_BANDS or sid == BAND:
            self.env.strategy_id = sid
            self.env.in_strategy_pick = False
            return
        super().set_strategy(sid)
        if sid.startswith("band_") and getattr(self.env, "strategy_id", None) != sid:
            self.env.strategy_id = sid
            self.env.in_strategy_pick = False

    def _load_diy(self):
        """Add missing T5 forms to this ledger only, without changing other models' vocabularies."""
        missing = self.ops - self.env.catalog.operators.keys()
        if not missing:
            return ()
        from env import OperatorSpec

        diy_path = self._asset_root / "diy_v3_1_1.json"
        if self.variant in COMMUNITY_NATIVE_IDS:
            profile_path = self._asset_root / "runner_profile.json"
            if profile_path.is_file():
                try:
                    prof = json.loads(profile_path.read_bytes())
                    custom_diy = str(prof.get("diy_file") or "").strip()
                    if custom_diy and (self._asset_root / custom_diy).is_file():
                        diy_path = self._asset_root / custom_diy
                except (OSError, ValueError):
                    pass
        table = json.loads(diy_path.read_bytes())
        bond_map = {
            "yanShip": "炎", "sargonShip": "萨尔贡", "victoriaShip": "维多利亚",
            "kjeragShip": "谢拉格", "egirShip": "阿戈尔", "siracusaShip": "叙拉古",
            "kazimierzShip": "卡西米尔", "ursusShip": "乌萨斯", "iberiaShip": "伊比利亚",
            "lethaniaShip": "莱塔尼亚",
        }
        catalog = copy(self.env.catalog)
        catalog.operators = dict(catalog.operators)
        added = []
        for tier_key, tier_obj in (table.get("tiers") or {}).items():
            if not isinstance(tier_obj, dict):
                continue
            tier_val = int(tier_key) if str(tier_key).isdigit() else 5
            for rec in tier_obj.get("cands") or ():
                name = rec.get("name")
                if not name or name not in missing or name in catalog.operators:
                    continue
                forms = rec.get("forms") or ()
                if not forms:
                    continue
                base = forms[0]["rec"]
                covs = tuple(bond_map[k] for k in base["bonds"] if k in bond_map)
                fields = {}
                for form in forms:
                    row = form["rec"]
                    stats = row["stats"]
                    prefix = "e_" if row["isGolden"] else "n_"
                    attrs = dict(atk=stats["atk"], hp=stats["maxHp"], res=stats["res"], block=stats["blockCnt"],
                                 aspd=stats["aspd"], interval=stats["bat"], range_id=row["rangeId"],
                                 range_offsets=tuple((c, -r) for r, c in row["rangeGrid"]), skill_factor=1.0,
                                 stack_rules=())
                    attrs["def"] = stats["def"]
                    fields.update({prefix+k: v for k, v in attrs.items()})
                # This record is used for display and legality only. The original engine
                # evaluates the equipped skills, attributes and placement of each form.
                catalog.operators[name] = OperatorSpec(
                    name=name, tier=tier_val, profession=base["profession"], sub_profession=base["subProfessionId"],
                    core_covenants=covs, additional_covenants=(), all_covenants=covs, is_diy=True,
                    is_melee=base["position"] == "MELEE", is_healer=False, is_arts=base["dmgType"] == "arts",
                    anti_air=base["canHitFly"], max_targets=1, normal_power=0, elite_power=0,
                    is_banker=False, **fields)
                added.append(name)
        self.env.catalog = catalog
        return tuple(added)

    def operator_name(self, display, entry=None) -> str:
        """Resolve only a type-1 packet slot or a name in this seat's packet map."""
        if not display or self._is_placeholder_id(display):
            return display
        if isinstance(entry, dict):
            marked = entry.get("is_stand_in")
            if "char_type" in entry:
                marked = type(entry["char_type"]) is int and entry["char_type"] == 1
            canonical = entry.get("canonical_name")
        else:
            marked = getattr(entry, "is_stand_in", None)
            canonical = getattr(entry, "canonical_name", None)
        aliases = getattr(self, "stand_in_map", {})
        if marked is not True and (marked is not None or display not in aliases):
            return display
        target = canonical if marked is True and canonical else aliases.get(display)
        if isinstance(target, str) and target in self.ops and target in self.env.catalog.operators:
            return target
        # Never substitute an unverified mapping, even if the display name also
        # happens to be a different, supported operator.
        return ""

    def _load_stand_ins(self, state):
        aliases = getattr(state, "stand_in_map", None)
        if isinstance(aliases, dict):
            self.stand_in_map = {k: v for k, v in aliases.items()
                                 if isinstance(k, str) and k and isinstance(v, str) and v}
            self.stand_in_variants = dict(getattr(state, "stand_in_variants", None) or {})
            for name in self.stand_in_variants:
                self.stand_in_map.pop(name, None)

    def sync_live_state(self, state, map_id=None, banned_core=None, banned_add=None):
        self._load_stand_ins(state)
        # Do not overwrite the live screen or its shop entries. The receipt,
        # price check, and OCR fallback must continue to see the original text.
        view = state
        for pos, card in (getattr(state, "shop_cards", None) or {}).items():
            if card.kind != "operator" or card.bought:
                continue
            name = self.operator_name(card.name, card)
            if name == card.name:
                continue
            if view is state:
                view = copy(state)
                view.shop_cards = state.shop_cards.copy()
            view.shop_cards[pos] = copy(card)
            view.shop_cards[pos].name = name
        super().sync_live_state(view, map_id=map_id, banned_core=banned_core, banned_add=banned_add)

    def activate_vision(self, vision):
        # Register actual type-1 names for this seat only. A backup's rarity is
        # not its shop tier; use the original chess slot's spec.
        tiers = dict.fromkeys(self.diy_names, 5)
        for name in getattr(self, "stand_in_map", {}):
            target = self.operator_name(name)
            if target and target != name:
                tiers[name] = self.env.catalog.operators[target].tier
        for name, variants in getattr(self, "stand_in_variants", {}).items():
            known = [self.env.catalog.operators[n].tier for n in variants
                     if n in self.ops and n in self.env.catalog.operators]
            if known:
                # A shared token can be read, but a mixed tier cannot prove a promotion.
                tiers[name] = known[0] if len(known) == len(variants) and len(set(known)) == 1 else 0
        if not tiers and not hasattr(vision, "_pre_alphaark_names"):
            return
        if not hasattr(vision, "_pre_alphaark_names"):
            vision._pre_alphaark_names = vision.matcher, vision._op_tiers
        elif getattr(vision, "_alphaark_tiers", None) == tiers:
            return
        base, base_tiers = vision._pre_alphaark_names
        matcher = deepcopy(base)
        for name, tier in tiers.items():
            matcher.register_shop_operator(name, tier)
        vision.matcher, vision._op_tiers = matcher, {**base_tiers, **tiers}
        vision._alphaark_tiers = tiers

    def set_custom_preset(self, preset):
        if preset:
            raise AlphaArkError("AlphaArk 不使用工作台阵容脚本，请先关闭预设")
        self.custom_preset = None

    def _advance_shadow_layers(self, rounds_elapsed):
        # OCR and explicit corrections are the only sources of persistent layers.
        return

    def _refresh_wave_preview(self, round_num, enemy_key=None):
        # Do not simulate an enemy wave when the screen gives no spawn list.
        return

    def predict_opening_strategy(self, candidate_ids, *, preferred_ids=()):
        cands = list(candidate_ids or ())
        if self.variant == DAMAZTIC_ID:
            if DAMAZTIC_BAND not in cands:
                raise AlphaArkError("未找到变形者集群专精版要求的「变形者集群」策略（band_damaztic），请手动选择")
            return DAMAZTIC_BAND, 0.0
        if not cands:
            raise AlphaArkError("未识别到可选的开局策略，请手动选择")
        for pid in preferred_ids or ():
            if pid in cands:
                return pid, 0.0
        preferred_defaults = COMMUNITY_NATIVE_PREFERRED.get(self.variant) or CARRY_V4_PREFERRED.get(self.variant, (BAND,))
        for sid in preferred_defaults:
            if sid in cands:
                return sid, 0.0
        for bid in ALPHAARK_DEFAULT_BANDS:
            if bid in cands:
                return bid, 0.0
        return cands[0], 0.0

    def _predict_action_impl(self):
        raise AlphaArkError("AlphaArk 必须使用实机观测，禁止调用工作台策略")

    predict_action = _predict_action_impl

    def predict_live_action(self, blocked):
        return self._predict_action_impl()

    def _new_round(self, rnd):
        self._round = rnd
        self.counts = {"steps": 0, "buys": 0, "sells": 0, "refreshes": 0}
        self._paid_slots: set[int] = set()
        self._equipment_slot: int | None = None
        self.froze = False
        self.fielded: set[int] = set()
        self.benched: set[int] = set()
        self.links: dict[int, int] = {}
        self._placed: tuple = ()
        self.last_seat: Seat | None = None
        self.advice_limits = None
        self.last_layout: dict = {}
        if getattr(self, "_strategy_skill_blocked_round", None) != rnd:
            self._strategy_skill_blocked_round = None

    def reset_for_new_match(self):
        super().reset_for_new_match()
        self.stand_in_map = {}
        self.stand_in_variants = {}
        self._new_round(None)
        if self.variant == DAMAZTIC_ID:
            self.set_strategy(DAMAZTIC_BAND)
        else:
            preferred_defaults = COMMUNITY_NATIVE_PREFERRED.get(self.variant) or CARRY_V4_PREFERRED.get(self.variant, (BAND,))
            self.set_strategy(preferred_defaults[0])

    def plan_board_deployment(self, *args, **kwargs):
        return self._placed

    def preview_correction(self, owner):
        """Re-evaluate a user-corrected camera snapshot. Never run the live executor."""
        from .vision import LiveScreenState

        st = deepcopy(owner._last_live_state) if owner._last_live_state is not None else LiveScreenState(1280, 720)
        locked = set(self._override_locked_fields) | set(owner._override_locked_fields)
        owner._reconcile_live_state_with_locks(st, self)
        if "shop" in locked:
            st.shop_expanded = True
        self.sync_live_state(st, map_id=owner.match_map_id)
        seat = self.observe(owner, st, locked)
        # Manual locks describe the supplied observations. This is advice only.
        choice = self.decide(seat, st, auto_equip=owner.read_manual_control()["auto_equip"])
        return dict(action=self.last_decision["rank"], desc=choice.label, engine=self.active_engine_name,
                    confidence=0, logit=round(self.last_decision["logit"], 4), is_v7=False,
                    native_action=choice.kind)

    def _choice_tables_dict(self) -> dict[str, dict[str, Any]]:
        return {
            "bounty_by_id": self.bounty_by_id,
            "tactic_by_id": self.tactic_by_id,
            "item_by_id": self.item_by_id,
            "item_by_effect_id": self.item_by_effect_id,
            "event_by_id": self.event_by_id,
            "effect_by_id": self._effect_by_id,
        }

    class _ProtoCardDescriber:
        """支持类调用 AlphaArkBrain.describe_proto_decision_card(...) 与实例调用 brain.describe_proto_decision_card(...)。"""

        def __get__(self, instance: Any, owner: Any = None):
            if instance is None:
                return describe_proto_decision_card

            def _bound(oid: str, event_id: str | None = None) -> dict[str, Any]:
                try:
                    return _describe_proto_decision_card_from_tables(oid, event_id, instance._choice_tables_dict())
                except Exception:
                    return describe_proto_decision_card(oid, event_id)

            return _bound

    describe_proto_decision_card = _ProtoCardDescriber()

    def resolve_proto_decision_card(
        self,
        oid: str,
        event_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        将协议下发的抉择卡 oid 无损解析为 (card_payload_for_cpu, meta_dict)：
          - 悬赏（135）-> kind="bounty", id=effectId + 完整 enemyKey/coin/payout/tier；
          - 战术（31） -> kind="tactic", id=effectId, tacticKind=kind；
          - 装备（116）-> 强制归一为 chess_item_* 作为 id（绝不把 eff_acarm* 原样传给 op="card"）；
          - SKILL_CHANGE -> 记录 entry_kind="skill_change" 并抛 AlphaArkUnsupportedEntryError；
          - 未收录 oid -> 记录 entry_kind="reward" 并抛 AlphaArkUnsupportedEntryError。
        """
        clean_oid = str(oid or "").strip()
        clean_ev = str(event_id or "").strip() or None
        meta = self.describe_proto_decision_card(clean_oid, clean_ev)

        if meta.get("is_skill_change"):
            entry_token = clean_oid or clean_ev or "skill_change"
            raise self._record_unsupported_entry(
                entry_kind="skill_change",
                entries=(entry_token,),
                message=(
                    f"「更换指令」事件（event_id={clean_ev or '?'}，oid={clean_oid or '?'}）"
                    f"不在当前 AlphaArk 词表与动作空间支持范围内（reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                    "已停止自动推理，请人工接管"
                ),
                detail={
                    "oid": clean_oid,
                    "event_id": clean_ev or "",
                    "name": meta.get("name", ""),
                    "is_skill_change": True,
                },
            )

        if not meta.get("supported"):
            entry_token = clean_oid or clean_ev or "unknown_reward"
            raise self._record_unsupported_entry(
                entry_kind="reward",
                entries=(entry_token,),
                message=(
                    f"抉择选项「{entry_token}」（event_id={clean_ev or '?'}）未收录于 AlphaArk 官方 "
                    f"choices/items 词表（reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                    "已停止自动推理，请人工接管"
                ),
                detail={
                    "oid": clean_oid,
                    "event_id": clean_ev or "",
                    "name": meta.get("name", ""),
                },
            )

        kind = str(meta["kind"])
        card_id = str(meta["card_id"])
        if kind == "bounty":
            row = self.bounty_by_id[card_id]
            payload = dict(row, id=str(row["effectId"]), kind="bounty")
            return payload, meta
        if kind == "tactic":
            row = self.tactic_by_id[card_id]
            payload = dict(row, id=str(row["effectId"]), kind="tactic", tacticKind=row.get("kind"))
            return payload, meta
        if kind == "item":
            if not card_id.startswith("chess_item_") or card_id not in self.item_by_id:
                raise self._record_unsupported_entry(
                    entry_kind="reward",
                    entries=(clean_oid or card_id,),
                    message=(
                        f"装备选项「{clean_oid}」无法唯一映射到 chess_item_* 词表"
                        f"（reason={UNSUPPORTED_VERSION_REASON_CODE}），已停止自动推理"
                    ),
                    detail={"oid": clean_oid, "event_id": clean_ev or "", "card_id": card_id},
                )
            row = self.item_by_id[card_id]
            payload = {
                "kind": "item",
                "id": card_id,
                "name": str(row.get("name") or card_id),
                "tier": int(row.get("tier") or 1),
                "desc": str(row.get("desc") or ""),
                "isGolden": bool(row.get("isGolden")),
            }
            return payload, meta

        raise self._record_unsupported_entry(
            entry_kind="reward",
            entries=(clean_oid or "unknown_reward",),
            message=f"未知抉择卡类型 {kind!r}（oid={clean_oid!r}，reason={UNSUPPORTED_VERSION_REASON_CODE}）",
            detail={"oid": clean_oid, "event_id": clean_ev or "", "kind": kind},
        )

    def _fallback_card_state_from_env(self) -> dict[str, Any]:
        """当 last_seat 缺失时，从 env 补全 round/level/money/hp/map/band/board/bench/bag，降低空棋盘退化。"""
        e = self.env
        rnd = max(1, min(15, int(getattr(e, "round_num", 1) or 1)))
        lvl = max(1, min(6, int(getattr(e, "level", 1) or 1)))
        money = max(0, int(getattr(e, "money", 0) or 0))
        hp = max(0, int(getattr(e, "hp", 30) or 0))
        band = str(getattr(e, "strategy_id", "") or BAND)
        if not band.startswith("band_"):
            band = BAND

        raw_mid = str(getattr(getattr(e, "map_data", None), "map_id", "") or "")
        mid = self._normalize_map_id(raw_mid)
        if mid not in self.supported_maps:
            mid = ""

        board_rows: list[dict[str, Any]] = []
        used_cells: set[tuple[int, int]] = set()
        used_uids: set[int] = set()

        def _extract_unit_items(unit_obj: Any) -> list[dict[str, Any]]:
            out_items: list[dict[str, Any]] = []
            for eq in getattr(unit_obj, "equips", None) or ():
                eq_spec = getattr(eq, "spec", None)
                eq_name = str(getattr(eq_spec, "name", "") or "").strip()
                if eq_name and eq_name in self.gear:
                    out_items.append({"name": eq_name, "elite": bool(getattr(eq, "elite", False))})
            return out_items

        # 优先复用最近一次已确认摆位（含精确格位与朝向）
        for p in (getattr(self, "_placed", None) or ()):
            u_obj = getattr(p, "unit", None)
            u_name = str(getattr(u_obj, "name", "") or "").strip()
            col = getattr(p, "col", None)
            row = getattr(p, "row", None)
            if (
                not u_name
                or u_name not in self.ops
                or col is None
                or row is None
                or not (0 <= int(col) <= 6 and 0 <= int(row) <= 3)
            ):
                continue
            cell = (int(col), int(row))
            if cell in used_cells:
                continue
            uid = self.board_uid(cell)
            if uid in used_uids:
                continue
            used_cells.add(cell)
            used_uids.add(uid)
            face = str(getattr(p, "facing", "right") or "right").lower()
            board_rows.append(
                {
                    "uid": uid,
                    "name": u_name,
                    "elite": bool(getattr(u_obj, "elite", False)),
                    "items": [],
                    "cell": [cell[0], cell[1]],
                    "dir": face if face in FACING else "right",
                }
            )
            if len(board_rows) >= 12:
                break

        # 若无 _placed 坐标但 env.board 有干员，从地图合法格分配无冲突占位，确保阵容/盟约/装备特征生效
        if not board_rows and getattr(e, "board", None):
            mp = getattr(e, "map_data", None)
            tiles_map = getattr(mp, "tiles", None) if mp is not None else None
            if isinstance(tiles_map, dict) and tiles_map:
                high_cells = sorted(c for c, t in tiles_map.items() if getattr(t, "is_high", False) and 0 <= c[0] <= 6 and 0 <= c[1] <= 3)
                ground_cells = sorted(c for c, t in tiles_map.items() if not getattr(t, "is_high", False) and 0 <= c[0] <= 6 and 0 <= c[1] <= 3)
            else:
                high_cells = [(c, r) for r in range(2) for c in range(7)]
                ground_cells = [(c, r) for r in range(2, 4) for c in range(7)]
            for u in list(getattr(e, "board", ()) or ())[:12]:
                spec = getattr(u, "spec", None)
                u_name = str(getattr(spec, "name", "") or "").strip()
                if not u_name or u_name not in self.ops:
                    continue
                prefer = ground_cells if bool(getattr(spec, "is_melee", True)) else high_cells
                fallback = high_cells if prefer is ground_cells else ground_cells
                chosen_cell = next((c for c in prefer if c not in used_cells), None)
                if chosen_cell is None:
                    chosen_cell = next((c for c in fallback if c not in used_cells), None)
                if chosen_cell is None:
                    break
                uid = self.board_uid(chosen_cell)
                used_cells.add(chosen_cell)
                used_uids.add(uid)
                board_rows.append(
                    {
                        "uid": uid,
                        "name": u_name,
                        "elite": bool(getattr(u, "elite", False)),
                        "items": _extract_unit_items(u),
                        "cell": [chosen_cell[0], chosen_cell[1]],
                        "dir": "right",
                    }
                )

        bench_rows: list[dict[str, Any]] = []
        for slot_idx, u in enumerate(list(getattr(e, "bench", ()) or ())[:10]):
            spec = getattr(u, "spec", None)
            u_name = str(getattr(spec, "name", "") or "").strip()
            if not u_name or u_name not in self.ops:
                continue
            bench_rows.append(
                {
                    "uid": 100 + slot_idx,
                    "slot": slot_idx,
                    "name": u_name,
                    "elite": bool(getattr(u, "elite", False)),
                    "items": _extract_unit_items(u),
                }
            )

        bag_rows: list[dict[str, Any]] = []
        for slot_idx, eq in enumerate(list(getattr(e, "equip_bag", ()) or ())[:5]):
            eq_spec = getattr(eq, "spec", None)
            eq_name = str(getattr(eq_spec, "name", "") or "").strip()
            if not eq_name or eq_name not in self.gear:
                continue
            bag_rows.append(
                {
                    "uid": 300 + slot_idx,
                    "slot": slot_idx,
                    "name": eq_name,
                    "elite": bool(getattr(eq, "elite", False)),
                }
            )

        raw_cap = int(getattr(e, "deploy_cap", 8) or 8)
        cap = max(len(board_rows), max(1, min(12, raw_cap)))
        layers = {
            str(k): int(v)
            for k, v in (getattr(e, "layers", None) or {}).items()
            if int(v or 0) > 0
        }
        bans = sorted(
            (getattr(self, "_match_banned_core", None) or set())
            | (getattr(self, "_match_banned_add", None) or set())
        )
        return {
            "round": rnd,
            "level": lvl,
            "money": money,
            "hp": hp,
            "map": mid,
            "band": band,
            "cap": cap,
            "bans": bans,
            "layers": layers,
            "board": board_rows,
            "bench": bench_rows,
            "bag": bag_rows,
        }

    def rank_reward_cards_from_proto(
        self,
        seat: Any,
        options_with_idx: Sequence[tuple[int, str]],
        *,
        event_id: str | None = None,
    ) -> list[ProtoRankedCard]:
        """
        基于协议直读选项 (opt_idx, oid) 列表调用 AlphaArk `op="card"` 执行无损全量排序。
        支持 1..=6 个候选；兼容 Seat / dict / None（自动回退 last_seat 或 env 状态）。
        """
        opts = [(int(idx), str(oid or "").strip()) for idx, oid in (options_with_idx or ())]
        if not 1 <= len(opts) <= 6:
            raise AlphaArkError(f"奖励候选数量必须在 1–6 范围内，当前收到 {len(opts)} 项")
        if len({idx for idx, _ in opts}) != len(opts):
            raise AlphaArkError("奖励候选存在重复 opt_idx，无法安全推理")

        cpu_cards: list[dict[str, Any]] = []
        resolved_metas: list[tuple[int, dict[str, Any]]] = []
        for opt_idx, oid in opts:
            payload, meta = self.resolve_proto_decision_card(oid, event_id=event_id)
            cpu_cards.append(payload)
            resolved_metas.append((opt_idx, meta))

        if isinstance(seat, Seat):
            base_state = dict(seat.state)
        elif isinstance(seat, dict):
            base_state = dict(seat)
        elif seat is not None and isinstance(getattr(seat, "state", None), dict):
            base_state = dict(seat.state)
        elif self.last_seat is not None:
            base_state = dict(self.last_seat.state)
        else:
            base_state = self._fallback_card_state_from_env()

        q = dict(base_state)
        raw_mid = str(q.get("map") or "").strip()
        if raw_mid:
            norm_mid = self._normalize_map_id(raw_mid)
            self._validate_supported_map(norm_mid, raw_map_id=raw_mid)
            q["map"] = norm_mid
        q["round"] = max(1, min(15, int(q.get("round") or getattr(self.env, "round_num", 1) or 1)))
        q["level"] = max(1, min(6, int(q.get("level") or getattr(self.env, "level", 1) or 1)))
        board_len = len(q.get("board") or ())
        cur_cap = int(q.get("cap") or getattr(self.env, "deploy_cap", 8) or 8)
        q["cap"] = max(board_len, max(1, min(12, cur_cap)))
        q.update(cards=cpu_cards, shop=[], promo=False)

        reply = self.runner.request("card", q)
        raw_ranked = reply.get("ranked") if isinstance(reply, dict) else None
        if not isinstance(raw_ranked, list) or not raw_ranked:
            raise AlphaArkError("奖励决策无效，未点击")

        out: list[ProtoRankedCard] = []
        seen_card_indices: set[int] = set()
        for row in raw_ranked:
            if not isinstance(row, dict) or row.get("kind") != "card":
                continue
            card_pos = row.get("idx")
            if not isinstance(card_pos, int) or card_pos not in range(len(opts)) or card_pos in seen_card_indices:
                continue
            seen_card_indices.add(card_pos)
            opt_idx, meta = resolved_metas[card_pos]
            out.append(
                ProtoRankedCard(
                    opt_idx=opt_idx,
                    oid=str(meta["oid"]),
                    kind=str(meta["kind"]),
                    name=str(meta["name"]),
                    desc=str(meta["desc"]),
                    coin=int(meta["coin"]),
                    tier=int(meta["tier"]),
                    is_golden=bool(meta["is_golden"]),
                    logit=float(row.get("logit", 0.0)),
                    rank=len(out),
                    enemy_key=str(meta.get("enemy_key") or ""),
                    payout=str(meta.get("payout") or ""),
                )
            )

        if not out:
            raise AlphaArkError("奖励决策无效，未点击")

        # 若兼容测试桩仅返回部分候选，按原序补齐未出现候选，保证覆盖全部传入项
        for card_pos in range(len(opts)):
            if card_pos in seen_card_indices:
                continue
            opt_idx, meta = resolved_metas[card_pos]
            out.append(
                ProtoRankedCard(
                    opt_idx=opt_idx,
                    oid=str(meta["oid"]),
                    kind=str(meta["kind"]),
                    name=str(meta["name"]),
                    desc=str(meta["desc"]),
                    coin=int(meta["coin"]),
                    tier=int(meta["tier"]),
                    is_golden=bool(meta["is_golden"]),
                    logit=float("-inf"),
                    rank=len(out),
                    enemy_key=str(meta.get("enemy_key") or ""),
                    payout=str(meta.get("payout") or ""),
                )
            )

        top = out[0]
        self.last_decision = {
            "round": q["round"],
            "action": "card",
            "label": f"选奖 #{top.opt_idx}「{top.name}」",
            "reason": f"AlphaArk 协议直读选奖排序（{len(out)} 候选，event={event_id or '-'}）",
            "rank": 1,
            "logit": float(top.logit),
            "value": float(reply.get("value", 0.0)) if isinstance(reply, dict) else 0.0,
            "phase": "card",
            "tokens": int(reply.get("tokens", 0)) if isinstance(reply, dict) else 0,
            "engine": self.variant,
        }
        return out

    def pick_reward(self, reading):
        # Workbench labels can be ordered by its heuristic. Restore screen order
        # before inferring and never pass its score to the network.
        raw_opts = [o for o in (reading.options or ()) if getattr(o, "available", True)]
        options = sorted(raw_opts, key=lambda x: x.col_idx)
        is_coop_layout = str(getattr(reading, "layout", "") or "").startswith("coop_")
        min_needed = 1 if is_coop_layout else 2
        if len(options) < min_needed or len({o.col_idx for o in options}) != len(options):
            raise AlphaArkError("奖励候选不完整，请手动选择")
        if reading.kind == "bounty":
            rows = [dict(c, id=c["effectId"], kind="bounty") for c in self.bounty_by_id.values()]
        else:
            rows = [
                dict(c, id=c["effectId"], kind="tactic", tacticKind=c.get("kind"))
                for c in self.tactic_by_id.values()
            ]
            items = self.item_by_id
            rows.extend(
                dict(
                    kind="item",
                    id=c["id"],
                    name=c["name"],
                    tier=c.get("tier") or 1,
                    desc=c.get("desc", ""),
                    isGolden=bool(c.get("isGolden")),
                )
                for c in items.values()
                if c.get("name")
                and (not c.get("isGolden") or c["name"] != items.get(c.get("baseId"), {}).get("name"))
            )

        from difflib import SequenceMatcher

        norm = _norm_reward_text

        def disambiguate_bounty_pool(pool, text_n):
            """针对 15 组重名悬赏卡按敌怪核心名、奖励金币与回合词做稳健消歧。"""
            if len(pool) <= 1:
                return pool
            obs_coin = _extract_reward_coin(text_n)
            obs_core = _extract_bounty_enemy_core(text_n)
            cands = list(pool)
            if obs_coin is not None:
                coin_hits = [r for r in cands if int(r.get("coin", -1)) == obs_coin]
                if len(coin_hits) == 1:
                    return coin_hits
                if coin_hits:
                    cands = coin_hits

            # 1) 敌怪核心名精确命中（精准区分「萨卡兹枯朽战士」与「萨卡兹枯朽战士组长」等前缀嵌套重名）
            if obs_core:
                exact_core = [
                    r for r in cands
                    if _extract_bounty_enemy_core(norm(r.get("desc", ""))) == obs_core
                ]
                if len(exact_core) == 1:
                    return exact_core

            # 2) 敌怪核心名子串命中（优先最长匹配，避开前 14 字模板「为自身接下来两场作战添加1只」）
            sub_hits = []
            for r in cands:
                ec = _extract_bounty_enemy_core(norm(r.get("desc", "")))
                if len(ec) >= 2 and ec in text_n:
                    sub_hits.append((len(ec), r))
            if sub_hits:
                max_len = max(x[0] for x in sub_hits)
                best_sub = [x[1] for x in sub_hits if x[0] == max_len]
                if len(best_sub) == 1:
                    return best_sub
                cands = best_sub

            # 3) 敌怪核心名相似度 + 回合数线索联合打分（容忍 OCR 单字错认如「无畏盟」vs「无胄盟」）
            obs_two_rounds = "接下来两场" in text_n
            obs_one_round = ("下场战斗" in text_n or "下场作战" in text_n) and not obs_two_rounds
            if obs_core and len(obs_core) >= 2:
                scored = []
                for r in cands:
                    desc_n = norm(r.get("desc", "")).replace("击倒者", "击倒")
                    ec = _extract_bounty_enemy_core(desc_n)
                    if not ec:
                        continue
                    core_ratio = SequenceMatcher(None, obs_core, ec).ratio()
                    round_bonus = 0.0
                    cand_two = "接下来两场" in desc_n
                    cand_one = ("下场战斗" in desc_n or "下场作战" in desc_n) and not cand_two
                    if (obs_two_rounds and cand_two) or (obs_one_round and cand_one):
                        round_bonus = 0.08
                    elif (obs_two_rounds and cand_one) or (obs_one_round and cand_two):
                        round_bonus = -0.10
                    scored.append((core_ratio + round_bonus, core_ratio, r))
                scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                if (
                    scored
                    and scored[0][1] >= 0.72
                    and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.12)
                ):
                    return [scored[0][2]]
            return cands

        def best_by_desc(pool, text_n):
            stripped = re.sub(r"^.*?(?=为自身|之后)", "", text_n)
            obs_coin = _extract_reward_coin(text_n)
            scored = []
            for r in pool:
                desc_n = norm(r.get("desc", "")).replace("击倒者", "击倒")
                if len(desc_n) < 6:
                    continue
                if reading.kind == "bounty" and obs_coin is not None and int(r.get("coin", -1)) != obs_coin:
                    continue
                nm = norm(r.get("name", ""))
                body = (text_n.replace(nm, "", 1) if nm and nm in text_n else stripped).replace("击倒者", "击倒")
                ratio = SequenceMatcher(None, body, desc_n).ratio()
                if reading.kind == "bounty":
                    obs_core = _extract_bounty_enemy_core(body)
                    cand_core = _extract_bounty_enemy_core(desc_n)
                    if obs_core and cand_core:
                        core_sim = SequenceMatcher(None, obs_core, cand_core).ratio()
                        if core_sim < 0.60:
                            continue
                        ratio = ratio * 0.55 + core_sim * 0.45
                scored.append((ratio, r))
            scored.sort(key=lambda item: item[0], reverse=True)
            if (
                scored
                and scored[0][0] >= 0.82
                and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.025)
            ):
                return [scored[0][1]]
            return []

        cards = []
        for opt in options:
            text = norm(getattr(opt, "raw_text", "") or opt.label)
            matches = [r for r in rows if norm(r["name"]) and norm(r["name"]) in text]
            if matches:
                longest = max(len(norm(r["name"])) for r in matches)
                matches = [r for r in matches if len(norm(r["name"])) == longest]
            if reading.kind == "bounty" and len(matches) == 1:
                desc_only = re.sub(r"^.*?(?=为自身|之后)", "", text).replace("击倒者", "击倒")
                cand_desc = norm(matches[0].get("desc", "")).replace("击倒者", "击倒")
                if len(desc_only) >= 12 and len(cand_desc) >= 6:
                    if SequenceMatcher(None, desc_only, cand_desc).ratio() < 0.70:
                        matches = []
            if reading.kind == "bounty" and len(matches) > 1:
                matches = disambiguate_bounty_pool(matches, text)
            if len(matches) != 1:
                if reading.kind != "bounty":
                    m14 = [
                        r for r in (matches or rows)
                        if len(norm(r.get("desc"))) >= 6 and norm(r.get("desc"))[:14] in text
                    ]
                    if len(m14) == 1:
                        matches = m14
            if len(matches) != 1:
                hit = best_by_desc(matches, text) if matches else []
                if not hit:
                    hit = best_by_desc(rows, text)
                if hit:
                    matches = hit
            if len(matches) != 1:
                raw_txt = str(getattr(opt, "raw_text", "") or "").strip()
                label_txt = str(getattr(opt, "label", "") or "").strip()
                display_txt = raw_txt or label_txt or f"列#{opt.col_idx + 1}"
                if len(matches) == 0:
                    entry_token = (
                        label_txt
                        if (label_txt and not label_txt.startswith("奖励卡#"))
                        else display_txt
                    )
                    print(
                        f"  [奖励版本未收录] 列#{opt.col_idx+1} kind={reading.kind} label={label_txt!r} "
                        f"raw={raw_txt!r} reason={UNSUPPORTED_VERSION_REASON_CODE}",
                        flush=True,
                    )
                    raise self._record_unsupported_entry(
                        entry_kind="reward",
                        entries=(entry_token,),
                        message=(
                            f"奖励第 {opt.col_idx+1} 列无法唯一匹配（模型词表 choices/items 未收录该条目，"
                            f"原文本={display_txt!r}，reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                            "未套用工作台评分，请人工接管手动选择"
                        ),
                        detail={
                            "col": opt.col_idx + 1,
                            "kind": str(getattr(reading, "kind", "") or ""),
                            "label": label_txt,
                            "raw_text": raw_txt,
                        },
                    )
                print(
                    f"  [奖励匹配失败] 列#{opt.col_idx+1} kind={reading.kind} raw={raw_txt!r} candidates={len(matches)}",
                    flush=True,
                )
                raise AlphaArkError(f"奖励第 {opt.col_idx+1} 列无法唯一匹配，未套用工作台评分，请手动选择")
            cards.append(matches[0])
        q = dict(self.last_seat.state) if self.last_seat is not None else self._fallback_card_state_from_env()
        q.update(cards=cards, shop=[], promo=False)
        ranked = self.runner.request("card", q)["ranked"]
        if not ranked or ranked[0]["kind"] != "card" or ranked[0]["idx"] not in range(len(options)):
            raise AlphaArkError("奖励决策无效，未点击")
        return options[ranked[0]["idx"]]

    def apply_shadow_action(self, action: int):
        """Only verified purchase receipts get here. Never simulate a purchase or merge."""
        slot = action - ACT_BUY_START
        if not 0 <= slot < len(self.env.shop):
            raise AlphaArkError("工作台不能代替 AlphaArk 推进回合")
        self.env.shop[slot].bought = True
        if self.last_seat is not None and not self.last_seat.state["promo"]:
            self._paid_slots.add(slot)
        self.record("buy")

    def record(self, kind: str, *, uid: int | None = None, dest: int | None = None):
        self.counts["steps"] += 1
        if kind in ("buy", "sell", "refresh"):
            key = {"buy": "buys", "sell": "sells", "refresh": "refreshes"}[kind]
            self.counts[key] += 1
        if kind == "freeze":
            self.froze = True
        if kind == "refresh":
            self._paid_slots.clear()
            self._equipment_slot = None
        if kind == "link":
            self.links[uid] = dest
        elif uid is not None:
            # Identities are addresses in the next camera frame. Do not transfer a sold
            # piece's locks or links to the next occupant of the same square.
            self.fielded.discard(uid)
            self.benched.discard(uid)
            self.links = {s: t for s, t in self.links.items() if uid not in (s, t)}
            if kind == "field":
                self.fielded.add(dest)
            if kind == "bench":
                self.benched.add(dest)
        self.env.steps_this_round = self.counts["steps"]
        self.env.refreshes_this_round = self.counts["refreshes"]

    def record_reposition(self, source, landed, *, rejected_equips=None):
        """Transfer per-piece memory after a confirmed move into a vacant square.

        The layout plan keeps the original UIDs until it finishes, but a fresh
        observation assigns UIDs by square. Use the actual source on every hop,
        including buffers. A rotation changes neither identity nor action counts.
        """
        old, new = self.board_uid(source), self.board_uid(landed)
        if old == new:
            return
        self.links = {
            new if src == old else src: new if dst == old else dst
            for src, dst in self.links.items() if new not in (src, dst)
        }
        self.fielded.discard(new)
        if old in self.fielded:
            self.fielded.remove(old)
            self.fielded.add(new)
        if rejected_equips:
            moved = {(slot, new if uid == old else uid)
                     for slot, uid in rejected_equips if uid != new}
            rejected_equips.clear()
            rejected_equips.update(moved)

    @staticmethod
    def board_uid(cell):
        return 200 + cell[1] * 7 + cell[0]

    def _unit(self, name, uid, meta):
        items = []
        for item in meta.get("equip_items") or meta.get("equips") or []:
            entry = item if isinstance(item, dict) else {"name": str(item)}
            item_name = str(entry.get("name") or "").strip()
            if item_name not in self.gear:
                if self._is_unsupported_equipment(item_name):
                    is_placeholder = self._is_placeholder_id(item_name)
                    kind_desc = "新版本表外装备占位" if is_placeholder else "新版本装备"
                    raise self._record_unsupported_entry(
                        entry_kind="equipment",
                        entries=(item_name,),
                        message=(
                            f"干员「{name}」携带了{kind_desc}「{item_name}」"
                            f"（当前 AlphaArk 模型词表未收录，reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                            "已停止自动操作，请人工接管"
                        ),
                        detail={
                            "operator": name,
                            "uid": uid,
                            "item": item_name,
                            "is_placeholder": is_placeholder,
                        },
                    )
                raise AlphaArkError(f"「{name}」的装备无法映射，请检查详情")
            items.append({"name": item_name, "elite": bool(entry.get("elite"))})
        return dict(name=name, uid=uid, elite=bool(meta.get("elite")), items=items)

    def _mirror_unit(self, row):
        name = row.get("canonical_name") if row.get("is_stand_in") is True else row["name"]
        unit = UnitInst(self.env.catalog.operators[name], elite=row["elite"])
        unit.equips = [EquipInst(self.env.catalog.equipments[x["name"]], elite=x["elite"])
                       for x in row["items"] if x["name"] in self.env.catalog.equipments]
        return unit

    def _read_roster(self, seat, owner, locked):
        q = seat.state
        blocked = set(owner.occupied_board_cells) | set(owner.summon_board_cells)
        mp = self.env.catalog.maps.get(q["map"])
        for cell, name in sorted(owner.board_unit_records.items()):
            meta = owner.board_unit_meta.get(cell, {})
            if cell in owner.summon_board_cells:
                continue
            canonical = self.operator_name(name, meta)
            if (canonical not in self.ops or canonical not in self.env.catalog.operators or meta.get("uncertain")
                    or meta.get("name") not in (None, "", name)):
                blocked.add(cell)
                if (not meta.get("uncertain") and meta.get("name") in (None, "", name)
                        and self._is_unsupported_operator(name)):
                    tag = "新版本表外占位干员" if self._is_placeholder_id(name) else "新版本干员"
                    seat.notes.append(f"场上 {cell} 的「{name}」为{tag}（模型词表未收录，已保留占位）")
                else:
                    seat.notes.append(f"场上 {cell} 的「{name or '?'}」身份待核对")
                continue
            if mp is not None and cell not in mp.tiles:
                raise AlphaArkError(f"记录的「{name}」不在当前地图内，请重新识别地图")
            unit = self._unit(canonical, self.board_uid(cell), meta)
            direction = str(meta.get("facing", "")).lower()
            seat.add("board", dict(unit, cell=list(cell), dir=direction if direction in FACING else "right"),
                     display_name=name)
            blocked.discard(cell)
        seat.unknown_board = blocked - set(owner.summon_board_cells)
        if mp is not None:
            q["tiles"] = [[c, r, tile.is_high] for (c, r), tile in sorted(mp.tiles.items()) if (c, r) not in blocked]
        occ = set(owner._last_detected_bench_occ)
        if "bench" in locked or q["promo"]:
            occ.update(slot for slot, _ in owner.live_bench_slots)
        for slot, name in sorted(owner.live_bench_slots):
            meta = owner.live_bench_meta.get(slot, {})
            if slot not in occ or slot in owner.live_bench_summon_slots or meta.get("is_summon"):
                continue
            canonical = self.operator_name(name, meta)
            if (canonical not in self.ops or canonical not in self.env.catalog.operators or meta.get("uncertain")
                    or meta.get("name") not in (None, "", name)):
                if (not meta.get("uncertain") and meta.get("name") in (None, "", name)
                        and self._is_unsupported_operator(name)):
                    tag = "新版本表外占位干员" if self._is_placeholder_id(name) else "新版本干员"
                    seat.notes.append(f"整备 #{slot} 的「{name}」为{tag}（模型词表未收录，已保留占位）")
                else:
                    seat.notes.append(f"整备 #{slot} 的「{name or '?'}」待核对")
                continue
            seat.add("bench", dict(self._unit(canonical, 100 + slot, meta), slot=slot), display_name=name)
        q["unknown_bench"] = sorted(occ.difference(x["slot"] for x in q["bench"]))
        bag = set(owner._last_detected_equip_occ)
        occluded_now: set[int] = set()
        probe_occluded: set[int] = set()
        if "equip_bag" in locked:
            bag = set(owner._locked_equip_slots())
        else:
            occluded_now = {
                int(r.slot)
                for r in getattr(owner, "_last_equip_readings", ())
                if getattr(r, "occluded", False)
            }
            if occluded_now:
                confirmed_occ = set(getattr(owner, "_confirmed_occluded_equip_slots", ()))
                probe_set = set(getattr(owner, "_occluded_equip_probe_slots", ()))
                cached_occ = {
                    s
                    for s, rd in owner._inspected_equip_cache.items()
                    if rd is not None
                    and rd.kind == "equipment"
                    and rd.name in self.gear
                    and owner._equip_inspect_status.get(s) not in {"failed", "uncertain"}
                }
                known_occluded = occluded_now & (confirmed_occ | probe_set | cached_occ)
                probe_occluded = occluded_now & probe_set
                bag |= known_occluded
        for slot in sorted(bag):
            if slot in probe_occluded:
                continue
            rd = owner._inspected_equip_cache.get(slot)
            if (rd is not None and rd.kind == "equipment"
                    and owner._equip_inspect_status.get(slot) not in {"failed", "uncertain"}):
                if rd.name in self.gear:
                    seat.add("bag", dict(name=rd.name, slot=slot, uid=300 + slot, elite=bool(rd.elite)))
                elif self._is_unsupported_equipment(rd.name):
                    tag = "新版本表外占位装备" if self._is_placeholder_id(rd.name) else "新版本装备"
                    seat.notes.append(f"装备袋 #{slot} 的「{rd.name}」为{tag}（模型词表未收录，已保留占位）")
        q["unknown_bag"] = sorted(bag.difference(x["slot"] for x in q["bag"]))
        if "board" not in locked:
            self.env.board = [self._mirror_unit(p) for p in q["board"]]
        if "bench" not in locked:
            self.env.bench = [self._mirror_unit(p) for p in q["bench"]]
        if "equip_bag" not in locked:
            self.env.equip_bag = [EquipInst(self.env.catalog.equipments[x["name"]], elite=x["elite"])
                                  for x in q["bag"] if x["name"] in self.env.catalog.equipments]

    def _shop_base_price(self, card, layers):
        """The CPU bridge accepts a slot base price, before its own on-price effects.

        A fresh rank request has no persistent visi:disc counter. Supply just
        that earned discount. Keep the observed price independent for _candidate.
        """
        if card.kind != "operator" or card.price is None:
            return None
        canonical = self.operator_name(card.name, card)
        if canonical in SPECIAL_ONE_GOLD_OPS:
            return None
        spec = self.env.catalog.operators.get(canonical)
        if spec is None:
            return None
        if "远见" in spec.all_covenants:
            count = int(layers.get("远见", layers.get("visiShip", 0)) or 0)
            discount = int(count >= 80) + int(count >= 150)
            base = OP_PRICE_BY_TIER.get(spec.tier)
            if base is not None and discount:
                return max(0, base - discount)
        # 雪域礼赠 only changes the first Kjerag purchase. The live tag
        # distinguishes it from subsequent purchases in the same round.
        if (self.env.strategy_id == "band_kjerag" and "谢拉格" in spec.core_covenants
                and card.price == 1):
            return 1
        return None

    def _read_shop(self, seat, st):
        self._load_stand_ins(st)
        q = seat.state
        promo = q["promo"]
        width = int(st.shop_capacity or (4 if q["level"] == 1 else 5 if q["level"] < 4 else 6))
        if not 4 <= width <= 6:
            raise AlphaArkError("商店列数不在 4–6 范围内")
        # An expanded or frozen shop can add a new operator LEFT of the
        # retained item. Keep physical holes and translate the item to the
        # engine's last index, remembering its column if it is sold.
        columns = list(range(6 - width, 6))
        if not promo:
            items = [pos for pos, rd in st.shop_cards.items()
                     if pos in columns and rd.slot == pos and rd.kind == "equipment"
                     and not rd.uncertain and pos not in st.uncertain_shop_slots
                     and rd.name in self.gear and self.env.shop[pos].name == rd.name
                     and self.env.shop[pos].kind == rd.kind]
            if len(items) > 1:
                raise AlphaArkError("商店出现多个装备列，无法核实槽位")
            if items:
                self._equipment_slot = items[0]
            item_col = self._equipment_slot if self._equipment_slot in columns else columns[0]
            columns.remove(item_col)
            columns.append(item_col)
        unsupported_shop_entries: list[str] = []
        for pos, rd in sorted(st.shop_cards.items()):
            if rd.bought:
                continue
            canonical = self.operator_name(rd.name, rd) if rd.kind == "operator" else rd.name
            if (pos in st.uncertain_shop_slots or rd.uncertain or rd.slot != pos or pos not in range(6)
                    or rd.kind not in ("operator", "equipment")
                    or canonical not in (self.ops if rd.kind == "operator" else self.gear)):
                if (pos not in st.uncertain_shop_slots and not rd.uncertain and rd.slot == pos and pos in range(6)
                        and ((rd.kind == "operator" and ((rd.name and not canonical) or self._is_unsupported_operator(rd.name)))
                             or (rd.kind == "equipment" and self._is_unsupported_equipment(rd.name)))):
                    if rd.kind == "operator":
                        tag = "新版本表外占位干员" if self._is_placeholder_id(rd.name) else "新版本干员"
                    else:
                        tag = "新版本表外占位装备" if self._is_placeholder_id(rd.name) else "新版本装备"
                    clean_nm = str(rd.name).strip()
                    unsupported_shop_entries.append(clean_nm)
                    seat.notes.append(f"跳过商店 #{pos}「{clean_nm}」：{tag}（模型词表未收录）")
                else:
                    seat.notes.append(f"跳过未确认卡位 #{pos}「{rd.name}」")
                continue
            shadow = self.env.shop[pos]
            if shadow.bought or (shadow.kind, shadow.name) != (rd.kind, canonical):
                seat.notes.append(f"商店 #{pos}「{rd.name}」与识别记录不符")
                continue
            if promo:
                idx = len(seat.slots)
            else:
                idx = columns.index(pos) if pos in columns else -1
                if idx < 0 or (rd.kind == "equipment") != (idx == width - 1):
                    seat.notes.append(f"卡位 #{pos} 与商店等级不符")
                    continue
            if idx in seat.slots:
                raise AlphaArkError("商店槽位冲突，无法反查点击位置")
            seat.slots[idx] = pos
            row = dict(idx=idx, kind=rd.kind, name=canonical)
            base_price = None if promo else self._shop_base_price(rd, q.get("layers", {}))
            if base_price is not None:
                row["price"] = base_price
            q["shop"].append(row)
        q["width"] = max(1, len(seat.slots)) if promo else width
        unbought_cards = [c for c in st.shop_cards.values() if not c.bought]
        all_unbought_unsupported = bool(
            unsupported_shop_entries
            and unbought_cards
            and len(unsupported_shop_entries) == len(unbought_cards)
            and not st.uncertain_shop_slots
        )
        if promo and not seat.slots:
            if all_unbought_unsupported:
                uniq_entries = tuple(dict.fromkeys(unsupported_shop_entries))
                entries_txt = "、".join(uniq_entries)
                raise self._record_unsupported_entry(
                    entry_kind="shop",
                    entries=uniq_entries,
                    message=(
                        f"晋升页候选全部为新版本表外条目「{entries_txt}」"
                        f"（当前 AlphaArk 模型词表未收录，reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                        "无法安全推理，请人工接管"
                    ),
                    detail={"promo": True, "entries": list(uniq_entries)},
                )
            raise AlphaArkError("晋升页未识别到可核实的卡牌")
        if not promo and not seat.slots:
            # An OCR miss looks exactly like an empty shop. Require a receipt or
            # an explicit sold marker for every slot before accepting a sellout.
            sold = (
                self._paid_slots
                | {pos for pos, card in st.shop_cards.items() if card.bought}
                | set(getattr(st, "sold_shop_slots", ()) or ())
            )
            if (st.uncertain_shop_slots or any(not c.bought for c in st.shop_cards.values())
                    or not set(range(6 - width, 6)).issubset(sold)):
                if all_unbought_unsupported:
                    uniq_entries = tuple(dict.fromkeys(unsupported_shop_entries))
                    entries_txt = "、".join(uniq_entries)
                    raise self._record_unsupported_entry(
                        entry_kind="shop",
                        entries=uniq_entries,
                        message=(
                            f"商店未售卡牌全部为新版本表外条目「{entries_txt}」"
                            f"（当前 AlphaArk 模型词表未收录，reason={UNSUPPORTED_VERSION_REASON_CODE}），"
                            "无法安全推理，已阻止刷新与就绪，请人工接管"
                        ),
                        detail={"promo": False, "entries": list(uniq_entries)},
                    )
                raise AlphaArkError("商店卡牌均未确认，已阻止刷新与就绪")

    def observe(self, owner, st, locked=(), *, map_id=None):
        self._load_stand_ins(st)
        e = self.env
        raw_wave_key = getattr(st, "wave_enemy_key", None)
        wave_key = raw_wave_key.strip() if isinstance(raw_wave_key, str) and raw_wave_key.strip() else None
        raw_wave_enemies = getattr(st, "wave_enemies", None) or ()
        wave_enemies: list[dict[str, Any]] = []
        if isinstance(raw_wave_enemies, (list, tuple)):
            for item in raw_wave_enemies:
                if not isinstance(item, dict):
                    continue
                eid = str(item.get("id") or item.get("enemy") or "").strip()
                try:
                    cnt = int(item.get("count") or 0)
                except (TypeError, ValueError):
                    continue
                if eid and cnt > 0:
                    row = dict(item)
                    row["id"] = eid
                    row["count"] = cnt
                    wave_enemies.append(row)
        raw_effects = getattr(owner, "enemy_effects", None) or ()
        if isinstance(raw_effects, str):
            raw_effects = (raw_effects,)
        try:
            effect_ids = tuple(str(x).strip() for x in raw_effects if str(x).strip())
        except TypeError:
            effect_ids = ()
        raw_buff = getattr(owner, "enemy_buff_summary", None)
        try:
            buff_summary = dict(raw_buff) if raw_buff else None
        except (TypeError, ValueError):
            buff_summary = None
        self._layout_live_context = {
            "wave_enemy_key": wave_key,
            "wave_enemies": wave_enemies,
            "enemy_effects": effect_ids,
            "enemy_buff_summary": buff_summary,
        }
        rnd = 15 if st.is_question_round else st.round_num
        if rnd is None or not 1 <= rnd <= 15:
            raise AlphaArkError("未确认回合")
        if not st.in_promo_pick and (st.money is None or st.level is None or not st.shop_expanded):
            raise AlphaArkError("未确认余额、等级或商店展开状态，未执行交易或就绪")
        if self._round != rnd:
            self._new_round(rnd)
        raw_mid = e.map_data.map_id if "map_id" in locked else (map_id or owner.match_map_id or "")
        mid = self._normalize_map_id(raw_mid)
        if mid:
            self._validate_supported_map(mid, raw_map_id=str(raw_mid or ""))
        q = dict(round=rnd, map=mid, band=e.strategy_id or BAND, hp=int(e.hp),
                 level=int(st.level or e.level), money=int(st.money if st.money is not None else e.money),
                 upgrade=st.upgrade_cost if st.upgrade_cost is not None else 999,
                 free=int(st.free_refreshes or int(st.refresh_cost == 0)), frozen=bool(st.frozen),
                 cap=int(e.deploy_cap), bans=sorted(self._match_banned_core | self._match_banned_add),
                 layers={k: int(v) for k, v in e.layers.items() if v > 0}, seed=1009 * rnd + self.counts["steps"],
                 promo=bool(st.in_promo_pick), board=[], bench=[], bag=[], shop=[], **self.counts)
        seat = Seat(q)
        seat.layout_control = LayoutControl(
            read_control=getattr(owner, "read_manual_control", None),
            is_coop=(getattr(e, "difficulty_mode", "") == "mode_multi_abyss"
                     or getattr(owner, "_play_mode", "") == "coop"),
        )
        self._read_roster(seat, owner, locked)
        self._read_shop(seat, st)
        skill_blocked = (
            getattr(self, "_strategy_skill_blocked_round", None) == rnd
            or getattr(owner, "_strategy_skill_blocked_round", None) == rnd
        )
        q["strategy_skill_ready"] = bool(
            not skill_blocked
            and q["band"] == "band_gain"
            and getattr(st, "strategy_skill_ready", None) is True
        )
        q.update(froze=self.froze, fielded=sorted(self.fielded), benched=sorted(self.benched),
                 linked=sorted(self.links), links=[list(v) for v in sorted(self.links.items())])
        self.last_seat = seat
        self._placed = ()
        return seat

    @staticmethod
    def _layout_plan_signature(plan_rows):
        return tuple(sorted(
            (int(p["uid"]), int(p["cell"][0]), int(p["cell"][1]), str(p["dir"]))
            for p in plan_rows
        ))

    def _layout_battle_units(self, seat):
        """Build the same team stats as combat, exactly once for this search."""
        board = seat.state["board"]
        # The environment also supplies combat kwargs. Never mix a stale roster
        # with the current formation, even for two copies of the same operator.
        if self.env.board != [self._mirror_unit(seat.identity(row["uid"])) for row in board]:
            raise AlphaArkError("推演阵容与当前场上干员或装备不一致")
        units = {}
        for spec in self.env._build_buffed_combat_units():
            idx = spec.board_index
            if idx == -1:  # Automatic allies such as Touch have no draggable UID.
                continue
            if not 0 <= idx < len(board):
                raise AlphaArkError("推演干员来源无效")
            row = board[idx]
            if spec.name != row["name"] or row["uid"] in units:
                raise AlphaArkError("推演干员身份不一致")
            units[row["uid"]] = spec
        if len(units) != len(board):
            raise AlphaArkError("推演阵容缺少干员")
        return units

    def _layout_candidate_placed(self, seat, plan_rows, mp, expected, allowed, unit_cache):
        remain = set(expected)
        occupied: set[tuple[int, int]] = set()
        placed = []
        for raw in plan_rows:
            if not isinstance(raw, dict):
                raise AlphaArkError("候选摆位格式无效")
            cell_raw = raw.get("cell")
            if not isinstance(cell_raw, (list, tuple)) or len(cell_raw) != 2:
                raise AlphaArkError("候选摆位含有未确认的身份、格子或朝向")
            uid = raw.get("uid")
            face = str(raw.get("dir") or "")
            try:
                cell = (int(cell_raw[0]), int(cell_raw[1]))
            except (TypeError, ValueError) as exc:
                raise AlphaArkError("候选摆位含有未确认的身份、格子或朝向") from exc
            if uid not in remain or cell not in allowed or cell in occupied or face not in FACING:
                raise AlphaArkError("候选摆位含有未确认的身份、格子或朝向")
            remain.remove(uid)
            occupied.add(cell)
            unit = unit_cache[uid]
            tile = mp.tiles[cell]
            placed.append(PlacedUnit(
                unit=unit, col=cell[0], row=cell[1], facing=face, is_high=tile.is_high,
                attack_cells=compute_attack_cells(*cell, unit.range_offsets, face),
                is_sealed_ground=tile.is_sealed_ground, special_terrain=tile.special_terrain,
                skill_attack_cells=compute_attack_cells(*cell, unit.skill_range_offsets, face)
                if unit.skill_range_offsets else frozenset(),
            ))
        if remain:
            raise AlphaArkError("候选摆位结果缺少干员")
        return tuple(placed)

    def _predict_layout_candidate(self, placed, q, seed_count: int = 1):
        advisor = getattr(self, "_battle_advisor", None)
        if advisor is None:
            from .battle_advisor import BattleAdvisor
            advisor = BattleAdvisor()
            self._battle_advisor = advisor
        live = getattr(self, "_layout_live_context", None) or {}
        raw_round = q.get("round")
        round_num = int(raw_round if raw_round is not None else (getattr(self.env, "round_num", 1) or 1))
        raw_hp = q.get("hp")
        hp = int(raw_hp if raw_hp is not None else (getattr(self.env, "hp", 25) or 0))
        kwargs: dict[str, Any] = {
            "wave_enemy_key": live.get("wave_enemy_key") or None,
            "round_num": round_num,
            "hp": hp,
            "seed_count": int(seed_count),
        }
        if live.get("wave_enemies"):
            kwargs["wave_enemies"] = live["wave_enemies"]
        effects = live.get("enemy_effects") or ()
        if effects:
            kwargs["enemy_effects"] = effects
        summary = live.get("enemy_buff_summary") or None
        if summary:
            kwargs["enemy_buff_summary"] = summary
        return advisor.predict_battle(self.env, placed, **kwargs)

    @staticmethod
    def _layout_current_board_plan(seat, allowed):
        """Build plan rows for the actual observed board, or None when incomplete."""
        board = (seat.state or {}).get("board")
        if not isinstance(board, list) or not board:
            return None
        rows = []
        seen_uids: set[int] = set()
        seen_cells: set[tuple[int, int]] = set()
        for raw in board:
            if not isinstance(raw, dict):
                return None
            try:
                uid = int(raw["uid"])
                cell_raw = raw["cell"]
                cell = (int(cell_raw[0]), int(cell_raw[1]))
            except (KeyError, IndexError, TypeError, ValueError):
                return None
            face = str(raw.get("dir") or "")
            if uid in seen_uids or cell in seen_cells or cell not in allowed or face not in FACING:
                return None
            seen_uids.add(uid)
            seen_cells.add(cell)
            rows.append({"uid": uid, "cell": [cell[0], cell[1]], "dir": face})
        return rows

    @staticmethod
    def _layout_entry_by_uid(entry):
        rows = entry.get("plan") or ()
        placed = entry.get("placed") or ()
        if len(rows) != len(placed):
            return None
        mapping = {}
        for row, unit in zip(rows, placed):
            if not isinstance(row, dict):
                return None
            try:
                uid = int(row["uid"])
            except (KeyError, TypeError, ValueError):
                return None
            if uid in mapping:
                return None
            mapping[uid] = (row, unit)
        return mapping

    @staticmethod
    def _layout_entry_perfect(entry) -> bool:
        score = entry.get("score") or ()
        return (
            len(score) >= 3
            and float(score[0]) >= 1.0
            and float(score[1]) >= 0.0
            and float(score[2]) >= 0.0
        )

    def _search_layout_candidates(self, seat, evaluated, start_entry, *, max_evals, max_seconds):
        """Improve the best layout with bounded local search.

        Neighbourhoods, in order: per-operator recombination of the engine's
        candidates, pairwise cell swaps, in-place facing changes, and moving a
        single operator to any legal tile with any facing. Every accepted move
        must strictly improve the current-round simulation score.
        """
        meta = {"used": False, "evals": 0, "improved": False, "reason": "disabled"}
        try:
            budget = max(0, int(max_evals))
            seconds = float(max_seconds)
        except (TypeError, ValueError):
            return start_entry, [], meta
        if budget <= 0 or seconds <= 0.0:
            return start_entry, [], meta
        if self._layout_entry_perfect(start_entry):
            return start_entry, [], {
                "used": False, "evals": 0, "improved": False, "reason": "already_perfect",
            }
        deadline = time.monotonic() + seconds
        sources = sorted(evaluated, key=lambda e: e.get("score") or (), reverse=True)
        best = start_entry
        search_entries = []
        tried_sigs = {e.get("sig") for e in evaluated if e.get("sig") is not None}
        evals = 0
        errors = 0
        first_error = ""
        reason = "local_optimum"
        stop = False
        mp = self.env.catalog.maps.get(str((seat.state or {}).get("map") or ""))
        if mp is None:
            return start_entry, [], {"used": True, "evals": 0, "improved": False, "reason": "invalid_layout"}
        expected = {
            int(p["uid"]) for p in (seat.state.get("board") or ())
            if isinstance(p, dict) and "uid" in p
        }
        allowed = {(int(c), int(r)) for c, r, _ in (seat.state.get("tiles") or ())}
        unit_cache: dict[int, Any] = {}
        for source in evaluated:
            rows = source.get("plan") or ()
            placed = source.get("placed") or ()
            if len(rows) != len(placed):
                continue
            for row, unit in zip(rows, placed):
                try:
                    unit_cache.setdefault(int(row["uid"]), unit.unit)
                except (KeyError, TypeError, ValueError, AttributeError):
                    pass
        try:
            from combat_sim import can_place_unit_on_tile
        except Exception:
            try:
                from stronghold_rl_ai.combat_sim import can_place_unit_on_tile
            except Exception:
                can_place_unit_on_tile = None

        def tile_ok(unit, cell):
            tile = mp.tiles.get(cell)
            if tile is None:
                return False
            if can_place_unit_on_tile is None:
                return True
            try:
                return bool(can_place_unit_on_tile(unit, tile))
            except Exception:
                return False

        def evaluate_plan(plan):
            nonlocal evals, errors, first_error, reason, stop
            try:
                sig = self._layout_plan_signature(plan)
            except Exception:
                return None
            if sig in tried_sigs:
                return None
            if seat.layout_control.interrupted():
                reason = "interrupted"
                stop = True
                return None
            if time.monotonic() >= deadline:
                reason = "time_limit"
                stop = True
                return None
            if evals >= budget:
                reason = "eval_limit"
                stop = True
                return None
            try:
                placed = self._layout_candidate_placed(seat, plan, mp, expected, allowed, unit_cache)
            except Exception:
                return None
            tried_sigs.add(sig)
            evals += 1
            try:
                pred = self._predict_layout_candidate(placed, seat.state)
            except Exception as exc:
                errors += 1
                if not first_error:
                    first_error = f"{type(exc).__name__}: {exc}"
                return None
            return {
                "plan": plan,
                "sig": sig,
                "engine_index": None,
                "picked": False,
                "source": "local_search",
                "placed": tuple(placed),
                "score": prediction_score(pred),
                "metrics": prediction_metrics(pred),
            }

        def build_plan(overrides):
            plan = []
            for row in best["plan"]:
                uid = int(row["uid"])
                if uid in overrides:
                    cell, face = overrides[uid]
                    plan.append({"uid": uid, "cell": [int(cell[0]), int(cell[1])], "dir": face})
                else:
                    plan.append(dict(row, cell=list(row["cell"])))
            return plan

        def accept(entry):
            nonlocal best
            entry["ordinal"] = len(evaluated) + len(search_entries) + 1
            search_entries.append(entry)
            best = entry

        while not stop:
            if time.monotonic() >= deadline:
                reason = "time_limit"
                break
            if evals >= budget:
                reason = "eval_limit"
                break
            best_by_uid = self._layout_entry_by_uid(best)
            if best_by_uid is None:
                reason = "invalid_layout"
                break
            # 1) Recombine per-operator placements from every engine candidate.
            pass_best = None
            for source in sources:
                if stop:
                    break
                if source is best or source.get("sig") == best.get("sig"):
                    continue
                source_by_uid = self._layout_entry_by_uid(source)
                if source_by_uid is None:
                    continue
                for uid, (best_row, _best_unit) in best_by_uid.items():
                    if stop:
                        break
                    alternative = source_by_uid.get(uid)
                    if alternative is None:
                        continue
                    alt_row, _alt_unit = alternative
                    if (
                        list(alt_row.get("cell") or ()),
                        str(alt_row.get("dir") or ""),
                    ) == (
                        list(best_row.get("cell") or ()),
                        str(best_row.get("dir") or ""),
                    ):
                        continue
                    new_plan = []
                    new_cells = []
                    for row in best["plan"]:
                        if int(row["uid"]) == uid:
                            new_plan.append(dict(alt_row, cell=list(alt_row["cell"])))
                        else:
                            new_plan.append(dict(row, cell=list(row["cell"])))
                    for row in new_plan:
                        try:
                            new_cells.append((int(row["cell"][0]), int(row["cell"][1])))
                        except (KeyError, IndexError, TypeError, ValueError):
                            new_cells = []
                            break
                    if len(set(new_cells)) != len(new_plan):
                        continue
                    if not tile_ok(best_by_uid[uid][1].unit, tuple(alt_row["cell"])):
                        continue
                    entry = evaluate_plan(new_plan)
                    if entry is None:
                        if stop:
                            break
                        continue
                    if entry["score"] > best["score"] and (
                        pass_best is None or entry["score"] > pass_best["score"]
                    ):
                        pass_best = entry
                    if self._layout_entry_perfect(entry):
                        pass_best = entry
                        break
                if stop or (pass_best is not None and self._layout_entry_perfect(pass_best)):
                    break
            if pass_best is not None:
                accept(pass_best)
                if self._layout_entry_perfect(best):
                    reason = "perfect"
                    break
                continue
            if stop:
                break
            # 2) Swap the cells of two operators, keeping each one's facing.
            uids = list(best_by_uid)
            for pos, uid_a in enumerate(uids):
                if stop:
                    break
                row_a, unit_a = best_by_uid[uid_a]
                cell_a = (int(row_a["cell"][0]), int(row_a["cell"][1]))
                face_a = str(row_a["dir"])
                for uid_b in uids[pos + 1:]:
                    if stop:
                        break
                    row_b, unit_b = best_by_uid[uid_b]
                    cell_b = (int(row_b["cell"][0]), int(row_b["cell"][1]))
                    face_b = str(row_b["dir"])
                    if not tile_ok(unit_a.unit, cell_b) or not tile_ok(unit_b.unit, cell_a):
                        continue
                    entry = evaluate_plan(build_plan({uid_a: (cell_b, face_a), uid_b: (cell_a, face_b)}))
                    if entry is None:
                        continue
                    if entry["score"] > best["score"] and (
                        pass_best is None or entry["score"] > pass_best["score"]
                    ):
                        pass_best = entry
            if pass_best is not None:
                accept(pass_best)
                if self._layout_entry_perfect(best):
                    reason = "perfect"
                    break
                continue
            if stop:
                break
            # 3) Re-aim one operator in place.
            for uid, (row, _placed_unit) in best_by_uid.items():
                if stop:
                    break
                cell = (int(row["cell"][0]), int(row["cell"][1]))
                for face in _LAYOUT_FACING_ORDER:
                    if face == str(row["dir"]):
                        continue
                    entry = evaluate_plan(build_plan({uid: (cell, face)}))
                    if entry is None:
                        continue
                    if entry["score"] > best["score"] and (
                        pass_best is None or entry["score"] > pass_best["score"]
                    ):
                        pass_best = entry
            if pass_best is not None:
                accept(pass_best)
                if self._layout_entry_perfect(best):
                    reason = "perfect"
                    break
                continue
            if stop:
                break
            # 4) Move one operator to any free legal tile, trying every facing.
            moved = False
            for uid, (row, placed_unit) in best_by_uid.items():
                if stop or moved:
                    break
                current_cell = (int(row["cell"][0]), int(row["cell"][1]))
                current_face = str(row["dir"])
                occupied_by_others = {
                    (int(other_row["cell"][0]), int(other_row["cell"][1]))
                    for other_uid, (other_row, _other_unit) in best_by_uid.items()
                    if other_uid != uid
                }
                for cell in sorted(allowed - occupied_by_others):
                    if stop or moved:
                        break
                    if not tile_ok(placed_unit.unit, cell):
                        continue
                    for face in _LAYOUT_FACING_ORDER:
                        if cell == current_cell and face == current_face:
                            continue
                        entry = evaluate_plan(build_plan({uid: (cell, face)}))
                        if entry is None:
                            continue
                        if entry["score"] > best["score"]:
                            accept(entry)
                            moved = True
                            if self._layout_entry_perfect(best):
                                reason = "perfect"
                                stop = True
                            break
                    if self._layout_entry_perfect(best):
                        break
            if moved:
                if reason == "perfect" or stop:
                    break
                continue
            break
        meta = {"used": True, "evals": evals, "improved": bool(search_entries), "reason": reason}
        if errors:
            meta["errors"] = errors
        if first_error:
            meta["error"] = first_error[:200]
        return best, search_entries, meta

    def _rerank_layout_candidates(self, seat, reply, mp, *, started, unit_cache):
        raw_candidates = reply.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            return {"used": False, "reason": "no_candidates"}
        control = seat.layout_control
        if control.interrupted(force=True):
            return {"used": False, "reason": "disabled"}
        try:
            budget_evals = int(getattr(self, "battle_sim_search_evals", DEFAULT_LAYOUT_SEARCH_EVALS))
            budget_seconds = float(getattr(self, "battle_sim_search_seconds", DEFAULT_LAYOUT_SEARCH_SECONDS))
        except (TypeError, ValueError):
            budget_evals, budget_seconds = 0, 0.0
        if budget_seconds <= 0:
            return {"used": False, "reason": "disabled"}
        # Start the clock before the first prediction. Zero local-search steps
        # still allows the original candidate comparison.
        search_deadline = control.deadline(seat.state.get("round"), started, budget_seconds)
        if time.monotonic() >= search_deadline:
            expired = control.is_coop and control.turn_started is not None and search_deadline <= started
            return {"used": False, "reason": "coop_expired" if expired else "engine_time"}
        eval_limit = budget_evals if budget_evals > 0 else DEFAULT_LAYOUT_SEARCH_EVALS
        eval_limit = min(eval_limit, control.search_limits()[0])
        candidate_evals = 0
        original_plan = reply.get("plan")
        try:
            original_sig = self._layout_plan_signature(original_plan or ())
        except Exception:
            original_sig = None
        entries = []
        seen: dict[tuple, dict] = {}
        for pos, raw in enumerate(raw_candidates):
            if not isinstance(raw, dict) or not isinstance(raw.get("plan"), list):
                continue
            plan_rows = raw["plan"]
            try:
                sig = self._layout_plan_signature(plan_rows)
            except Exception:
                continue
            raw_index = raw.get("index")
            engine_index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else pos
            picked = bool(raw.get("picked"))
            if sig in seen:
                if picked and not seen[sig]["picked"]:
                    seen[sig]["plan"] = plan_rows
                    seen[sig]["picked"] = True
                    seen[sig]["engine_index"] = engine_index
                continue
            entry = {"plan": plan_rows, "sig": sig, "engine_index": engine_index, "picked": picked}
            entries.append(entry)
            seen[sig] = entry
        original_entry = next((e for e in entries if original_sig is not None and e["sig"] == original_sig), None)
        if original_entry is None:
            original_entry = next((e for e in entries if e.get("picked")), None)
        expected = {
            int(p["uid"]) for p in (seat.state.get("board") or ())
            if isinstance(p, dict) and "uid" in p
        }
        allowed = {(int(c), int(r)) for c, r, _ in (seat.state.get("tiles") or ())}
        current_entry = None
        current_plan = self._layout_current_board_plan(seat, allowed)
        if current_plan is not None:
            try:
                current_sig = self._layout_plan_signature(current_plan)
            except Exception:
                current_sig = None
            if current_sig is not None:
                current_entry = next((e for e in entries if e["sig"] == current_sig), None)
                if current_entry is None:
                    current_entry = {
                        "plan": current_plan,
                        "sig": current_sig,
                        "engine_index": None,
                        "picked": False,
                    }
                    entries.append(current_entry)
                    seen[current_sig] = current_entry
                current_entry["current_board"] = True
        baseline_entry = current_entry or original_entry
        if baseline_entry is None:
            return {"used": False, "reason": "original_candidate_missing"}
        baseline_entry["baseline"] = True
        unit_cache.update(self._layout_battle_units(seat))
        evaluated = []
        errors = 0
        first_error = ""
        # Score the actual board first even if it was appended after 16 plans.
        # Keep the original ordinal order in diagnostics and tie breaking.
        order = {e["sig"]: i for i, e in enumerate(entries)}
        scoring_started = time.monotonic()
        for entry in sorted(entries, key=lambda e: (e is not baseline_entry, e is not original_entry)):
            if control.interrupted():
                return {"used": False, "reason": "interrupted"}
            if candidate_evals >= eval_limit or time.monotonic() >= search_deadline:
                break
            try:
                placed = self._layout_candidate_placed(
                    seat, entry["plan"], mp, expected, allowed, unit_cache
                )
                candidate_evals += 1
                pred = self._predict_layout_candidate(placed, seat.state)
            except Exception as exc:
                errors += 1
                if not first_error:
                    first_error = f"{type(exc).__name__}: {exc}"
                continue
            evaluated.append({
                **entry,
                "placed": placed,
                "score": prediction_score(pred),
                "metrics": prediction_metrics(pred),
            })
        evaluated.sort(key=lambda entry: order[entry["sig"]])
        if len(evaluated) < 2:
            if (evaluated and evaluated[0].get("current_board") and len(entries) > 1
                    and (candidate_evals >= eval_limit or time.monotonic() >= search_deadline)):
                # There was no time to prove any move better than the live board.
                reply["plan"] = current_plan
                reply["picked"] = None
                return {"used": False, "reason": "current_only"}
            result: dict[str, Any] = {
                "used": False,
                "reason": "prediction_failed" if errors else "not_enough_candidates",
            }
            if first_error:
                result["error"] = first_error
            return result
        baseline_eval = next((e for e in evaluated if e.get("baseline")), None)
        if baseline_eval is None and current_entry is not None and original_entry is not None:
            baseline_eval = next((e for e in evaluated if e["sig"] == original_entry["sig"]), None)
            if baseline_eval is not None:
                baseline_entry = original_entry
                baseline_entry["baseline"] = True
        if baseline_eval is None:
            return {"used": False, "reason": "original_candidate_failed", "error": first_error}
        current_eval = next((e for e in evaluated if e.get("current_board")), None)
        for ordinal, entry in enumerate(evaluated, 1):
            entry["ordinal"] = ordinal
        max_entry = evaluated[0]
        for entry in evaluated[1:]:
            if entry["score"] > max_entry["score"]:
                max_entry = entry
        pre_search = baseline_eval if max_entry["score"] <= baseline_eval["score"] else max_entry
        validation_meta: dict[str, Any] | None = None
        try:
            validation_seeds = max(
                1,
                min(30, int(getattr(self, "battle_sim_validation_seeds", DEFAULT_LAYOUT_VALIDATION_SEEDS))),
            )
        except (TypeError, ValueError):
            validation_seeds = 1
        try:
            validation_top_k = max(
                1,
                int(getattr(self, "battle_sim_validation_top_k", DEFAULT_LAYOUT_VALIDATION_TOP_K)),
            )
        except (TypeError, ValueError):
            validation_top_k = 1
        validation_reserved_evals = 0
        validation_deadline = search_deadline
        validation_seconds = 0.0
        if (
            validation_seeds > 1
            and str(pre_search["metrics"].get("wave_match") or "") == "enemy_counts"
        ):
            # 初选也占用上限。余量只够验证一个候选时，无法公平比较两个摆位。
            available = max(0, eval_limit - candidate_evals)
            validation_top_k = min(validation_top_k, available // validation_seeds)
            # 只预留模拟次数仍可能被本地搜索耗尽时间。按初选单次耗时估算每组复核，
            # 留出一次不能中断的模拟和耗时波动，联机就绪截止时间保持不变。
            now = time.monotonic()
            per_seed = max(0.0, now - scoring_started) / len(evaluated)
            validation_seconds = per_seed * validation_seeds
            if validation_seconds > 0.0:
                remaining = max(0.0, validation_deadline - now)
                validation_top_k = min(validation_top_k, int(remaining / validation_seconds))
            if validation_top_k >= 2:
                validation_reserved_evals = validation_top_k * validation_seeds
                search_deadline -= 1.25 * validation_seconds * validation_top_k + per_seed
        search_meta = {"used": False, "evals": 0, "improved": False, "reason": "disabled"}
        chosen = pre_search
        first_search_entry = pre_search
        search_entries: list[dict[str, Any]] = []
        pool: list[dict[str, Any]] = list(evaluated)
        candidates_total = len(evaluated)
        search_rounds = 0
        recursive_rounds = 0
        recursion_stop = ""
        recursion_error = ""
        initial_evals = candidate_evals
        search_enabled = budget_evals > 0
        budget_evals = max(0, eval_limit - candidate_evals - validation_reserved_evals)
        budget_seconds = search_deadline - time.monotonic()
        if search_enabled and budget_evals > 0 and budget_seconds > 0.0:
            try:
                chosen, search_entries, search_meta = self._search_layout_candidates(
                    seat, evaluated, pre_search,
                    max_evals=budget_evals,
                    max_seconds=budget_seconds,
                )
            except Exception as exc:
                chosen = pre_search
                search_entries = []
                search_meta = {
                    "used": True,
                    "evals": 0,
                    "improved": False,
                    "reason": "search_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            search_rounds = 1
            first_search_entry = chosen
            pool = list(evaluated) + list(search_entries)
            try:
                max_rounds = max(1, int(getattr(self, "battle_sim_search_rounds", DEFAULT_LAYOUT_SEARCH_ROUNDS)))
            except (TypeError, ValueError):
                max_rounds = 1
            try:
                base_seed = int((seat.state or {}).get("seed") or 0)
            except (TypeError, ValueError):
                base_seed = 0
            if control.is_coop:
                max_rounds = 1  # Avoid a second blocking engine call in a timed turn.
            last_round_meta = search_meta
            total_search_evals = int(search_meta.get("evals", 0) or 0)
            while (
                search_rounds < max_rounds
                and not self._layout_entry_perfect(chosen)
                and last_round_meta.get("reason") == "local_optimum"
            ):
                remaining_evals = budget_evals - total_search_evals
                remaining_seconds = search_deadline - time.monotonic()
                if control.interrupted():
                    return {"used": False, "reason": "interrupted"}
                if remaining_evals <= 0 or remaining_seconds <= 0.25:
                    recursion_stop = "no_budget"
                    break
                next_batch = recursive_rounds + 1
                # Treat the current best layout as the board while keeping the real
                # baseline above, and use a fresh seed so the engine samples new plans.
                q_next = deepcopy(seat.state)
                targets = {}
                for row in chosen["plan"]:
                    try:
                        targets[int(row["uid"])] = (
                            [int(row["cell"][0]), int(row["cell"][1])],
                            str(row["dir"]),
                        )
                    except (KeyError, IndexError, TypeError, ValueError):
                        pass
                for row in q_next.get("board") or []:
                    if not isinstance(row, dict):
                        continue
                    try:
                        uid = int(row["uid"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    target = targets.get(uid)
                    if target is not None:
                        row["cell"], row["dir"] = target
                q_next["seed"] = base_seed + next_batch
                try:
                    fresh_reply = self.runner.request("layout", q_next)
                    raw_fresh = fresh_reply.get("candidates") if isinstance(fresh_reply, dict) else None
                    if not isinstance(raw_fresh, list) or not raw_fresh:
                        raise AlphaArkError("递归搜索未返回候选")
                except Exception as exc:
                    recursion_error = f"{type(exc).__name__}: {exc}"
                    recursion_stop = "engine_refresh_failed"
                    break
                seen_sigs = {e.get("sig") for e in pool if e.get("sig") is not None}
                next_ordinal = max(
                    (int(e.get("ordinal", 0) or 0) for e in pool), default=0
                ) + 1
                fresh_entries = []
                fresh_errors = 0
                fresh_first_error = ""
                for pos, raw in enumerate(raw_fresh):
                    if control.interrupted():
                        return {"used": False, "reason": "interrupted"}
                    if time.monotonic() >= search_deadline or total_search_evals >= budget_evals:
                        break
                    if not isinstance(raw, dict) or not isinstance(raw.get("plan"), list):
                        continue
                    try:
                        sig = self._layout_plan_signature(raw["plan"])
                    except Exception:
                        continue
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    try:
                        placed = self._layout_candidate_placed(
                            seat, raw["plan"], mp, expected, allowed, unit_cache
                        )
                        budget_evals -= 1
                        candidate_evals += 1
                        pred = self._predict_layout_candidate(placed, seat.state)
                    except Exception as exc:
                        fresh_errors += 1
                        if not fresh_first_error:
                            fresh_first_error = f"{type(exc).__name__}: {exc}"
                        continue
                    raw_index = raw.get("index")
                    engine_index = (
                        raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                        else pos
                    )
                    entry = {
                        "plan": raw["plan"],
                        "sig": sig,
                        "engine_index": engine_index,
                        "engine_batch": next_batch,
                        "picked": bool(raw.get("picked")),
                        "source": "engine_candidate",
                        "placed": placed,
                        "score": prediction_score(pred),
                        "metrics": prediction_metrics(pred),
                        "ordinal": next_ordinal,
                    }
                    next_ordinal += 1
                    fresh_entries.append(entry)
                if not fresh_entries:
                    if fresh_errors:
                        recursion_error = fresh_first_error or f"递归候选预测失败 {fresh_errors} 组"
                    else:
                        recursion_error = "递归候选已全部评估过"
                    recursion_stop = "no_candidates"
                    break
                pool.extend(fresh_entries)
                candidates_total += len(fresh_entries)
                remaining_evals = budget_evals - total_search_evals
                remaining_seconds = search_deadline - time.monotonic()
                previous_best = chosen
                round_start = previous_best
                for entry in fresh_entries:
                    if entry["score"] > round_start["score"]:
                        round_start = entry
                if remaining_evals <= 0 or remaining_seconds <= 0.0:
                    chosen = round_start
                    recursion_stop = "no_budget"
                    break
                recursive_rounds = next_batch
                try:
                    chosen, round_search_entries, round_meta = self._search_layout_candidates(
                        seat, pool, round_start,
                        max_evals=remaining_evals,
                        max_seconds=remaining_seconds,
                    )
                except Exception as exc:
                    chosen = round_start
                    round_search_entries = []
                    round_meta = {
                        "used": True,
                        "evals": 0,
                        "improved": False,
                        "reason": "search_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                pool.extend(round_search_entries)
                search_rounds += 1
                total_search_evals += int(round_meta.get("evals", 0) or 0)
                last_round_meta = round_meta
                if chosen["score"] <= previous_best["score"]:
                    chosen = previous_best
                    recursion_stop = "no_improvement"
                    break
                if self._layout_entry_perfect(chosen):
                    recursion_stop = "perfect"
                    break
                if search_rounds >= max_rounds:
                    recursion_stop = "round_limit"
                    break
            if recursive_rounds > 0:
                aggregated = dict(search_meta)
                aggregated["evals"] = total_search_evals
                aggregated["improved"] = chosen["score"] > pre_search["score"]
                aggregated["reason"] = last_round_meta.get("reason", aggregated.get("reason"))
                aggregated["rounds"] = search_rounds
                if recursion_stop:
                    aggregated["recursive_stop"] = recursion_stop
                if recursion_error:
                    aggregated["recursive_error"] = recursion_error[:200]
                search_meta = aggregated
        elif budget_seconds <= 0.0:
            search_meta["reason"] = "time_limit"
        elif search_enabled and budget_evals <= 0:
            search_meta["reason"] = "eval_limit"
        if control.interrupted():
            return {"used": False, "reason": "interrupted"}
        if validation_reserved_evals and str(chosen["metrics"].get("wave_match") or "") == "enemy_counts":
            by_sig: dict[str, dict[str, Any]] = {}
            for entry in pool:
                sig = entry.get("sig")
                if sig and sig not in by_sig:
                    by_sig[sig] = entry
            ranked = sorted(by_sig.values(), key=lambda e: e.get("score", ()), reverse=True)
            selected_entries: list[dict[str, Any]] = []
            selected_sigs: set[str] = set()
            for entry in [baseline_eval, chosen, *ranked]:
                sig = entry.get("sig")
                if not sig or sig in selected_sigs:
                    continue
                selected_sigs.add(sig)
                selected_entries.append(entry)
                if len(selected_entries) >= validation_top_k:
                    break
            validated: list[dict[str, Any]] = []
            validation_errors = 0
            validation_evals = 0
            for entry in selected_entries:
                if control.interrupted():
                    return {"used": False, "reason": "interrupted"}
                now = time.monotonic()
                # 至少需要当前阵和一个对手。余量不够时保留已经得到的搜索结果。
                needed = max(1, 2 - len(validated))
                if now >= validation_deadline or now + needed * validation_seconds > validation_deadline:
                    break
                if validation_evals + validation_seeds > validation_reserved_evals:
                    break
                validation_evals += validation_seeds
                try:
                    placed = entry.get("placed")
                    if placed is None:
                        placed = self._layout_candidate_placed(
                            seat, entry["plan"], mp, expected, allowed, unit_cache
                        )
                    pred = self._predict_layout_candidate(
                        placed, seat.state, seed_count=validation_seeds
                    )
                    validated.append({
                        **entry,
                        "placed": placed,
                        "score": prediction_score(pred),
                        "metrics": prediction_metrics(pred),
                    })
                except Exception:
                    validation_errors += 1
            if control.interrupted():
                return {"used": False, "reason": "interrupted"}
            validated_by_sig = {v["sig"]: v for v in validated}
            baseline_validated = validated_by_sig.get(baseline_eval["sig"])
            chosen_validated = validated_by_sig.get(chosen["sig"])
            if baseline_validated is not None and chosen_validated is not None:
                effective_counts = [int(v["metrics"].get("seed_count", 1) or 1) for v in validated]
                if len(validated) >= 2 and all(n == validation_seeds for n in effective_counts):
                    previous_chosen = chosen
                    best = max(validated, key=lambda e: e["score"])
                    final_chosen = best if best["score"] > baseline_validated["score"] else baseline_validated
                    chosen = final_chosen
                    baseline_eval = baseline_validated
                    if current_eval is not None and current_eval["sig"] in validated_by_sig:
                        current_eval = validated_by_sig[current_eval["sig"]]
                    search_meta["improved"] = bool(chosen["score"] > baseline_eval["score"])
                    validation_meta = {
                        "seed_count": max(effective_counts),
                        "top_k": validation_top_k,
                        "evals": validation_evals,
                        "before": previous_chosen["metrics"],
                        "selected_candidate": chosen["ordinal"],
                        "selected_changed": chosen["sig"] != previous_chosen["sig"],
                        "candidates": [
                            {"ordinal": v["ordinal"], "metrics": v["metrics"]} for v in validated
                        ],
                        "errors": validation_errors,
                    }
        baseline_source = "current_board" if baseline_entry.get("current_board") else "engine_picked"
        picked_source = (
            "local_search" if chosen.get("source") == "local_search"
            else "current_board" if chosen.get("current_board")
            else "engine_candidate"
        )
        changed = chosen["sig"] != baseline_eval["sig"]
        reply["plan"] = [dict(p, cell=list(p["cell"])) for p in chosen["plan"]]
        reply["picked"] = (
            chosen.get("engine_index")
            if chosen.get("engine_batch") in (None, 0)
            else None
        )
        result = {
            "used": True,
            "candidates": candidates_total,
            "initial_evals": initial_evals,
            "candidate_evals": candidate_evals,
            "level": control.level,
            "eval_limit": eval_limit,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "current_included": current_eval is not None,
            "baseline_source": baseline_source,
            "original_candidate": baseline_eval["ordinal"],
            "picked_candidate": chosen["ordinal"],
            "original_engine_index": baseline_eval.get("engine_index"),
            "picked_engine_index": chosen.get("engine_index"),
            "picked_source": picked_source,
            "search_before_candidate": pre_search["ordinal"],
            "changed": bool(changed),
            "original": baseline_eval["metrics"],
            "search_before": pre_search["metrics"],
            "picked": chosen["metrics"],
            "search": search_meta,
        }
        if recursive_rounds > 0:
            result["first_search"] = first_search_entry["metrics"]
            if chosen.get("engine_batch") not in (None, 0):
                result["picked_engine_batch"] = chosen.get("engine_batch")
        if current_eval is not None:
            result["current"] = current_eval["metrics"]
        if validation_meta is not None:
            result["validation"] = validation_meta
        return result

    def layout(self, seat, incoming: int | None = None):
        q = seat.state.copy()
        raw_mid = str(q.get("map") or "")
        mid = self._normalize_map_id(raw_mid)
        if mid:
            self._validate_supported_map(mid, raw_map_id=raw_mid)
            q["map"] = mid
        if not q.get("tiles"):
            raise AlphaArkError("地图尚未确认，请在工作台选择本局地图后继续")
        if incoming is not None:
            q["field_uid"] = incoming
        if self.variant in (STABLE_ID, *NATIVE_CARRY_IDS, *UNIFIED_IDS, *COMMUNITY_NATIVE_IDS):
            q.update(
                move_penalty=STABLE_MOVE_PENALTY,
                turn_penalty=STABLE_TURN_PENALTY,
                cycle_penalty=STABLE_CYCLE_PENALTY,
                include_current=True,
                match_identical=True,
                incremental_field=True,
            )
        started = time.monotonic()
        reply = self.runner.request("layout", q)
        expected = {incoming} if incoming is not None else {p["uid"] for p in q["board"]}
        occupied = {tuple(p["cell"]) for p in q["board"]} if incoming is not None else set()
        mp = self.env.catalog.maps[q["map"]]
        allowed = {(c, r) for c, r, _ in q["tiles"]}
        self.last_layout_rerank = None
        unit_cache: dict[int, Any] = {}
        if incoming is None and self.variant in (ID, RAIN_ID, *NATIVE_CARRY_IDS, *UNIFIED_IDS) and self.enable_battle_sim_rerank:
            try:
                meta = self._rerank_layout_candidates(seat, reply, mp, started=started, unit_cache=unit_cache)
            except Exception as exc:
                meta = {
                    "used": False,
                    "reason": "layout_rerank_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if meta is not None:
                self.last_layout_rerank = meta
                reply["sim_rerank"] = meta
        placed = []
        for p in reply["plan"]:
            cell = tuple(p["cell"])
            uid = p["uid"]
            face = p["dir"]
            if uid not in expected or cell not in allowed or cell in occupied or face not in FACING:
                raise AlphaArkError("摆位含有未确认的身份、格子或朝向")
            expected.remove(uid)
            occupied.add(cell)
            unit = unit_cache.get(uid)
            if unit is None:
                unit = self._mirror_unit(seat.identity(uid)).to_combat_spec()
            tile = mp.tiles[cell]
            placed.append(PlacedUnit(
                unit=unit, col=cell[0], row=cell[1], facing=face, is_high=tile.is_high,
                attack_cells=compute_attack_cells(*cell, unit.range_offsets, face),
                is_sealed_ground=tile.is_sealed_ground, special_terrain=tile.special_terrain,
                skill_attack_cells=compute_attack_cells(*cell, unit.skill_range_offsets, face)
                if unit.skill_range_offsets else frozenset(),
            ))
        if expected:
            raise AlphaArkError("摆位结果缺少干员，已终止拖动")
        self._placed = tuple(placed)
        self.last_layout = reply
        return reply

    def _candidate(self, row, seat, st, locked, blocked, auto_equip, rejected_equips=(), *, check_only=False):
        kind = row["kind"]
        q = seat.state
        if q["promo"] and kind != "offer":
            return "晋升遮挡，无法安全执行其它操作"
        if kind in ("sell", "field", "bench", "equip", "link") and any(
            ("unverified", row[key]) in blocked for key in ("uid", "item", "target", "source")
            if isinstance(row.get(key), int)
        ):
            return "该格未核实，跳过涉及该格的操作"
        if kind in ("offer", "buy"):
            pos = seat.slots.get(row["idx"])
            if pos is None or q["promo"] != (kind == "offer"):
                raise AlphaArkError("引擎返回的商品位置无效")
            card = st.shop_cards[pos]
            if ACT_BUY_START + pos in blocked:
                return f"卡位 #{pos} 已屏蔽"
            label = card.name
            if card.kind == "operator":
                canonical = self.operator_name(card.name, card)
                if canonical not in self.ops or canonical not in self.env.catalog.operators:
                    return f"卡位 #{pos} 干员身份未确认"
                if canonical != card.name:
                    label = f"{card.name}（补位→{canonical}）"
                if self.avoid_covenants.intersection(self.env.catalog.operators[canonical].core_covenants):
                    return f"「{card.name}」在用户避开名单中"
                if "bench" in locked:
                    return "整备区已锁定"
                if kind == "buy" and (len(q["bench"]) + len(q["unknown_bench"]) >= 10 or bool(getattr(st, "hand_full", False))):
                    return "整备区已满（含召唤物占位），无法购买干员"
            if card.kind == "equipment":
                if "equip_bag" in locked:
                    return "装备栏已锁定"
                if kind == "buy" and len(q["bag"]) + len(q["unknown_bag"]) >= 5:
                    return "装备栏已满，无法购买装备"
            price = int(row["price"]) if kind == "buy" else 0
            if price < 0 or price > q["money"]:
                return "余额不足"
            if kind == "buy" and card.price is not None and int(card.price) != price:
                raise AlphaArkPriceMismatch(pos, card.name, card.price, price)
            verb = "免费领取" if q["promo"] else "购买"
            return Choice(kind, f"{verb} #{pos}「{label}」({price}金)", row, slot=pos)
        if kind == "refresh":
            cost = 0 if q["free"] else (st.refresh_cost if st.refresh_cost is not None else 1)
            if ACT_REFRESH in blocked or q["money"] < cost or "shop" in locked:
                return "刷新被屏蔽、余额不足或商店已锁定"
            return Choice(kind, f"刷新商店({cost}金)", row)
        if kind == "level":
            if (ACT_UPGRADE in blocked or self.upgrade_blocked_round == q["round"]
                    or "level" in locked or st.upgrade_cost is None or q["level"] >= 6):
                return "升本不可用或费用未确认"
            return Choice(kind, f"升至 {q['level'] + 1} 本({q['upgrade']}金)", row)
        if kind == "freeze":
            if ACT_FREEZE in blocked or st.frozen is not False or "frozen" in locked:
                return "冻结状态未确认或已冻结"
            return Choice(kind, "冻结商店", row)
        if kind in ("sell", "bench", "field"):
            p = seat.identity(row["uid"])
            on_board = "cell" in p
            if "board" in locked and (on_board or kind == "field"):
                return "棋盘已锁定"
            if "bench" in locked and (not on_board or kind == "bench"):
                return "整备区已锁定"
            loc = f"场上 {tuple(p['cell'])}" if on_board else f"整备 #{p['slot']}"
            if kind == "sell":
                if on_board and len(q["board"]) <= 1:
                    return "禁止卖出场上最后一名已确认干员"
                return Choice(kind, f"卖出{loc}「{p['name']}」", row)
            if kind == "bench" and on_board:
                if len(q["bench"]) + len(q["unknown_bench"]) >= 10:
                    return "整备区没有空位"
                return Choice(kind, f"撤回{loc}「{p['name']}」", row)
            if kind == "field" and not on_board:
                if st.remaining_deploy == 0 or len(q["board"]) + len(seat.unknown_board) >= q["cap"]:
                    return "部署人数已满"
                if check_only:
                    return None  # Eligible without planning or changing layout memory.
                plan = self.layout(seat, row["uid"])["plan"][0]
                return Choice(kind, f"上场{loc}「{p['name']}」→ {plan['cell']} {plan['dir']}",
                              row, slot=p["slot"], placement=plan)
            raise AlphaArkError("上场或撤回来源不匹配")
        if kind == "equip":
            eq, tgt = seat.identity(row["item"]), seat.identity(row["target"])
            if eq["name"] == "投机骰子":
                return "投机骰子会替换当前策略，已禁止装备"
            if not auto_equip or "equip_bag" in locked or ({"board"} if "cell" in tgt else {"bench"}) & locked:
                return "穿装关闭或目标已锁定"
            if (eq["slot"], None) in rejected_equips:
                return f"装备 #{eq['slot']} 本回合消耗情况不明，暂不重复使用"
            if (eq["name"] in NEEDS_FREE_SLOT_ON_USE
                    and len(tgt.get("items") or ()) >= equip_capacity(tgt.get("canonical_name", tgt["name"]))):
                return f"「{tgt['name']}」满装，使用「{eq['name']}」需要空装备位"
            if (eq["slot"], row["target"]) in rejected_equips:
                return f"装备 #{eq['slot']} 对「{tgt['name']}」已拒收（目标可能满装），跳过"
            loc = str(tgt["cell"]) if "cell" in tgt else f"整备 #{tgt['slot']}"
            return Choice(kind, f"使用装备 #{eq['slot']}「{eq['name']}」→「{tgt['name']}」{loc}", row, slot=eq["slot"])
        if kind == "link":
            src, dst = seat.identity(row["source"]), seat.identity(row["target"])
            if self.links.get(row["source"]) == row["target"]:
                return "该摆位关联已建立"
            return Choice(kind, f"摆位关联「{src['name']}」→「{dst['name']}」", row)
        if kind == "strategy_skill":
            if "strategy_skill" in blocked or not q.get("strategy_skill_ready"):
                return "本回合御守之力未就绪或已冷却"
            target_uid = row.get("target_uid")
            if not isinstance(target_uid, int) or isinstance(target_uid, bool):
                return "主动技目标编号无效"
            if ("unverified", target_uid) in blocked or ("strategy_skill", target_uid) in blocked:
                return "主动技目标未核实或已屏蔽"
            tgt = seat.identity(target_uid)
            if "cell" in tgt:
                if "board" in locked:
                    return "棋盘已锁定"
                loc = f"场上 {tuple(tgt['cell'])}"
            elif "slot" in tgt:
                if "bench" in locked:
                    return "整备区已锁定"
                loc = f"整备 #{tgt['slot']}"
            else:
                return "主动技目标位置无效"
            return Choice(kind, f"对「{tgt['name']}」释放御守之力({loc})", row, slot=tgt.get("slot"))
        if kind == "end":
            return Choice(kind, "结束采购，规划站位", row)
        return f"当前客户端无法执行 {kind}"

    def _ranked_candidates(self, ranked, seat, st, locked, blocked, auto_equip, rejected_equips,
                           *, check_only=False):
        """Use the same eligibility rules for review, advice and execution."""
        locked = set(locked)
        skip_substitute_sales = False
        for i, row in enumerate(ranked):
            # An unverified preferred sale never authorizes a different sale.
            if row.get("kind") == "sell":
                if ("unverified", row.get("uid")) in blocked:
                    skip_substitute_sales = True
                if skip_substitute_sales:
                    yield i, "原出售目标未核实，本次不改卖其他干员"
                    continue
            try:
                choice = self._candidate(row, seat, st, locked, blocked, auto_equip,
                                         rejected_equips, check_only=check_only)
            except (AlphaArkError, KeyError, TypeError, ValueError, IndexError, OverflowError):
                if not check_only:
                    raise  # Real selection still performs price and identity reconciliation.
                choice = "候选数据未通过核对"
            yield i, choice

    @staticmethod
    def _advice_key(q):
        # A slot or UID may be reused on the next action. Keep transient vetoes
        # out of the next shop, changed formation, next round and next match.
        return (q["round"], q.get("steps"), q.get("money"), q.get("promo"),
                tuple((row.get("uid", row.get("idx")), row["name"])
                      for area in ("board", "bench", "bag", "shop") for row in q.get(area, ())))

    def current_advice_limits(self, q):
        limits = self.advice_limits
        if limits and limits[0] == self._advice_key(q):
            return limits[1:]
        return (), (), ()

    def eligible_probabilities(self, ranked, seat, st, *, locked=(), blocked=(),
                               auto_equip=True, rejected_equips=(), reasons=None):
        """Return T=1 probabilities keyed by original rank, without running layout."""
        full = ranked_probabilities(ranked)
        if full is None:
            return None
        allowed = []
        for i, choice in self._ranked_candidates(
                ranked, seat, st, locked, blocked, auto_equip, rejected_equips, check_only=True):
            if isinstance(choice, str):
                if reasons is not None:
                    reasons.append(f"{ranked[i]['kind']} {choice}")
            else:
                allowed.append(i)
        # Re-center at the best *available* score. Dividing raw probabilities
        # by their remaining mass can underflow when a held item dominates.
        probs = full if len(allowed) == len(ranked) else ranked_probabilities([ranked[i] for i in allowed])
        return dict(zip(allowed, probs or ()))

    def decide(self, seat, st, *, locked=(), blocked=(), auto_equip=True, rejected_equips=(),
               ready_review_pct=0):
        rank_state = seat.state
        if self.variant == STABLE_ID and STABLE_NO_LINK:
            rank_state = {**seat.state, "no_link": True}
        result = self.runner.request("rank", rank_state)
        if result.get("phase") != ("offer" if seat.state["promo"] else "econ"):
            raise AlphaArkError("当前商店与模型的决策阶段不符")
        # Preserve the exact per-target OCR/packet exclusions for a read-only
        # advice refresh on this same position. Never reuse them for execution.
        self.advice_limits = ((self._advice_key(seat.state), frozenset(locked), frozenset(blocked),
                               frozenset(rejected_equips))
                              if locked or blocked or rejected_equips else None)
        reasons = list(seat.notes)
        selected = deferred_end = None
        review = ""
        probabilities = None
        for i, choice in self._ranked_candidates(
                result["ranked"], seat, st, locked, blocked, auto_equip, rejected_equips):
            row = result["ranked"][i]
            if isinstance(choice, str):
                reasons.append(f"{row['kind']} {choice}")
                continue
            if (choice.kind == "end" and result["phase"] == "econ" and ready_review_pct
                    and not getattr(st, "is_ready", False) and not getattr(st, "is_battle", False)):
                # Defer only End. Every other candidate follows the exact same
                # validation and ordering as the ordinary decision path above.
                if deferred_end is not None:
                    continue
                probabilities = self.eligible_probabilities(
                    result["ranked"], seat, st, locked=locked, blocked=blocked,
                    auto_equip=auto_equip, rejected_equips=rejected_equips, reasons=reasons)
                if probabilities and i in probabilities:
                    review = f"结束采购 {probabilities[i]:.2%}（门槛 {ready_review_pct}%）"
                    excluded = len(result["ranked"]) - len(probabilities)
                    if excluded:
                        review += f"，已排除 {excluded} 个不可执行候选"
                    if probabilities[i] < ready_review_pct / 100:
                        deferred_end = (i, choice)
                        continue
                    review += "，没有其他可执行动作，正常准备" if len(probabilities) == 1 else "，达到门槛"
            selected = (i, choice)
            break

        if deferred_end is not None:
            if selected is None:
                selected = deferred_end
                review += "，没有其他可执行动作，正常准备"
            else:
                rank, alternative = selected
                review += f"，改选第 {rank + 1} 名（{probabilities[rank]:.2%}）{alternative.label}，执行后重新决策"
        if selected is not None:
            i, choice = selected
            row = result["ranked"][i]
            if review:
                choice.ready_review = review
                reasons.append("[准备复核] " + review)
            self.last_decision = dict(
                round=seat.state["round"], action=choice.kind, label=choice.label,
                reason="AlphaArk 原版候选排序" + (" / " + " / ".join(dict.fromkeys(reasons)) if reasons else ""),
                rank=i + 1, logit=float(row["logit"]), value=float(result["value"]),
                phase=result["phase"], tokens=result["tokens"], engine=ID,
            )
            return choice
        if (seat.state["promo"] and st.hand_full and result["ranked"]
                and any(c.get("kind") == "operator" for c in seat.state["shop"])
                and all(row["kind"] == "skipOffer" for row in result["ranked"])):
            raise AlphaArkOfferFull("免费晋升时整备区已满，模型仅返回跳过选卡")
        raise AlphaArkError("没有可安全执行的原版候选动作。" + " / ".join(reasons))

    def promo_bench_sale(self, seat, st, *, locked, blocked):
        """只预演一笔整备出售。先确认腾位后有合法的免费选项，绝不按旧卡号直接买。"""
        q = seat.state
        if (not q["promo"] or not st.hand_full or not seat.slots
                or not any(c.get("kind") == "operator" for c in q["shop"])
                or {"bench", "shop", "money"} & set(locked) or self.custom_preset
                or len(q["bench"]) + len(q["unknown_bench"]) != 10):
            return None
        # 晋升模型在满员时没有卖牌动作。单独对当前名单做一次经济排序：
        # 新编译的 unified_metav3 支持 waiting_offer=True + SH_OFFER_LOCK=1，与训练期 ECON_OFFER_WAIT+ECON_OFFER_FEAT 100% 对齐；
        # 旧预编译包保持原请求结构兼容不变。
        if self.variant in (*UNIFIED_IDS, *NATIVE_CARRY_IDS):
            economy = dict(q, promo=False, waiting_offer=True)
        else:
            economy = dict(q, promo=False, shop=[], width=6 if q["level"] >= 4 else 4 if q["level"] == 1 else 5)
        if self.variant == STABLE_ID and STABLE_NO_LINK:
            economy["no_link"] = True
        ranked = self.runner.request("rank", economy)
        if ranked.get("phase") != "econ":
            return None
        bench = {p["uid"]: p for p in q["bench"]}
        for row in ranked["ranked"]:
            piece = bench.get(row.get("uid"))
            if (row["kind"] != "sell" or not piece or piece["elite"] or piece["items"]
                    or piece["name"] == "伊桑"
                    or ("unverified", piece["uid"]) in blocked):
                continue
            # 伊桑离场会再补一张牌。场上、未知、召唤物、精锐、带装及本批晋升未核实干员均不能用于腾位。
            after = dict(q, bench=[p for p in q["bench"] if p["uid"] != piece["uid"]])
            offers = self.runner.request("rank", after)
            if offers.get("phase") != "offer":
                return None
            for option in offers["ranked"]:
                if option["kind"] != "offer" or option.get("idx") not in seat.slots:
                    continue
                pick = self._candidate(option, seat, st, set(locked), blocked, False)
                if isinstance(pick, Choice):
                    card = st.shop_cards[pick.slot]
                    if card.kind == "operator" and card.price == 0 and not card.uncertain and not card.bought:
                        return seat.identity(piece["uid"]), pick
            # 同一组晋升卡不可选时不能继续尝试牺牲其他干员。
            break
        return None


AlphaArkPolicy = AlphaArkBrain
