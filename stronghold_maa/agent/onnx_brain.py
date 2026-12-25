"""
===============================================================================
本地零 PyTorch 依赖 ONNX 强化学习决策大脑（onnx_brain.py）
===============================================================================
核心特性：
  - 使用 onnxruntime 在普通 CPU 上 <1ms 推理 5090 训练好的 V7 (1227/56) / V6 (879/28) ONNX 模型；
  - 维护与实机同步的影子环境（StrongholdRLEnv），将实时 OCR 读到的回合、资金、等级、
    升级费、冻结状态、商店 6 张真实卡面及记忆手动覆盖实时注入，输出严格带合法动作掩码的最优决策；
  - 原始决策只接受合法模型输出。规则辅助与纯规则引擎保留原有决策流程；
  - 同时复用 TacticalPlacer（严格遵守地面禁上高台 H / 高台任意放 / 封锁地面 / 4 种官方特殊地形 / 对空），
    将 V7 逐格选位或阵型策略翻译为精确的棋盘 (col, row, facing) 实机落位指令！
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
import copy
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .coop_support import BLOODWOLF_SUPPORTED_SET
from .decision import (
    ASSISTED, DECISION_LABELS, MODEL, DecisionUnavailable, decision_mode as resolve_decision_mode, infer_legal,
)
from .preset_store import PRIORITY_WEIGHT, VALID_FACINGS
from .strategy_catalog import ALL_STRATEGY_IDS
if TYPE_CHECKING:
    from .vision import LiveScreenState

# 自动定位 stronghold_rl_ai 共享规则与数据目录
_ROOT = Path(__file__).resolve().parent.parent
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from combat_sim import (  # noqa: E402
    FACINGS,
    CombatUnitSpec,
    PlacedUnit,
    TacticalPlacer,
    can_place_unit_on_tile,
    compute_attack_cells,
    search_lookahead_placement,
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
    BOSS_ROUND_START,
    EQ_PRICE_BY_TIER,
    EQUIP_BAG_CAPACITY,
    MAX_EQUIPS_PER_UNIT,
    NUM_ACTIONS,
    OBS_DIM,
    OP_PRICE_BY_TIER,
    RECRUITMENT_ITEMS,
    SHOP_SLOTS,
    SPECIAL_ONE_GOLD_OPS,
    STRAT_META,
    EquipInst,
    ShopCard,
    StrongholdRLEnv,
    TWO_MERGE_ELITE_OPS,
    UnitInst,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
)
from teacher import TeacherPolicy  # noqa: E402
from astra_placement import DEFAULT_TRIALS as ASTRA_TRIALS, plan_placement as plan_astra_placement  # noqa: E402
from astra_rules import AstraRulePolicy  # noqa: E402

_NANA_DIR = _WORKSPACE / "nana_placement"
try:
    if _NANA_DIR.is_dir() and str(_WORKSPACE) not in sys.path:
        sys.path.insert(0, str(_WORKSPACE))
    from nana_placement.full_rule_agent import NanaFullRulePolicy  # noqa: E402
    from nana_placement.placer import plan_wave_full as plan_nana_wave_full  # noqa: E402

    _HAS_NANA_FULL_RULE = True
except ImportError:
    NanaFullRulePolicy = None  # type: ignore[assignment,misc]
    plan_nana_wave_full = None  # type: ignore[assignment]
    _HAS_NANA_FULL_RULE = False

try:
    from pivot_policy import (  # noqa: E402
        FACTION_TO_COOP_ONNX,
        FACTION_TO_SOLO_ONNX,
        PIVOT_CORE_CARDS,
        PivotRuleTeacher,
        apply_transition_sell_guard,
    )

    _HAS_PIVOT_POLICY = True
except ImportError:
    FACTION_TO_COOP_ONNX = {}
    FACTION_TO_SOLO_ONNX = {}
    PIVOT_CORE_CARDS = {}
    PivotRuleTeacher = None  # type: ignore[assignment,misc]
    apply_transition_sell_guard = None  # type: ignore[assignment]
    _HAS_PIVOT_POLICY = False

try:
    from facing_policy import FacingPolicy  # noqa: E402
except ImportError:
    FacingPolicy = None  # type: ignore[assignment,misc]

try:
    from item_head import ItemHead  # noqa: E402
except ImportError:
    ItemHead = None  # type: ignore[assignment,misc]

try:
    from item_policy import opportunity as item_policy_opportunity  # noqa: E402
except ImportError:
    item_policy_opportunity = None  # type: ignore[assignment]

# 动态转型接力虚拟模型标识（非真实 .onnx 文件，按局内核心锚点自动热切对应阵营专精模型）
VIRTUAL_PIVOT_MODEL_KEYS: tuple[str, str] = ("pivot_coop", "pivot_solo")
# 统一禁止购买与穿戴的装备（投机骰子会替换策略卡死全自动托管）及尾款兜底需过滤的毒装
BANNED_EQUIPS: frozenset[str] = frozenset({"投机骰子"})
TOXIC_RESCUE_EQUIPS: frozenset[str] = frozenset({
    "投机骰子",
    "虹彩活血饮料",
    "雪祀之衣",
    "不屈弹射器",
})


def _load_facing_policy_cls() -> Any:
    """解析自主朝向策略类 FacingPolicy（优先使用模块属性以便单测替换，未导入时动态从 stronghold_rl_ai 导入）。"""
    if FacingPolicy is not None:
        return FacingPolicy
    if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
        sys.path.insert(0, str(_RL_DIR))
    import importlib

    mod = importlib.import_module("facing_policy")
    cls = getattr(mod, "FacingPolicy", None)
    if cls is None:
        raise ImportError("facing_policy 模块缺少 FacingPolicy")
    return cls


def _load_item_head_cls() -> Any:
    """解析检索采购辅助头类 ItemHead（优先使用模块属性以便单测替换，未导入时动态从 stronghold_rl_ai 导入）。"""
    if ItemHead is not None:
        return ItemHead
    if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
        sys.path.insert(0, str(_RL_DIR))
    import importlib

    mod = importlib.import_module("item_head")
    cls = getattr(mod, "ItemHead", None)
    if cls is None:
        raise ImportError("item_head 模块缺少 ItemHead")
    return cls


def _load_item_opportunity_fn() -> Any:
    """解析检索采购机会检测函数 item_policy.opportunity（支持单测替换与动态导入）。"""
    if item_policy_opportunity is not None:
        return item_policy_opportunity
    if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
        sys.path.insert(0, str(_RL_DIR))
    import importlib

    mod = importlib.import_module("item_policy")
    fn = getattr(mod, "opportunity", None)
    if not callable(fn):
        raise ImportError("item_policy 模块缺少可调用的 opportunity")
    return fn


def _ensure_pivot_policy_imported() -> bool:
    """确保已加载 stronghold_rl_ai/pivot_policy.py（兼容延迟落盘时动态重试导入）。"""
    global FACTION_TO_COOP_ONNX, FACTION_TO_SOLO_ONNX, PIVOT_CORE_CARDS
    global PivotRuleTeacher, apply_transition_sell_guard, _HAS_PIVOT_POLICY
    if _HAS_PIVOT_POLICY and PivotRuleTeacher is not None and apply_transition_sell_guard is not None:
        return True
    if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
        sys.path.insert(0, str(_RL_DIR))
    try:
        import importlib

        mod = importlib.import_module("pivot_policy")
        FACTION_TO_COOP_ONNX = getattr(mod, "FACTION_TO_COOP_ONNX")
        FACTION_TO_SOLO_ONNX = getattr(mod, "FACTION_TO_SOLO_ONNX")
        PIVOT_CORE_CARDS = getattr(mod, "PIVOT_CORE_CARDS")
        PivotRuleTeacher = getattr(mod, "PivotRuleTeacher")
        apply_transition_sell_guard = getattr(mod, "apply_transition_sell_guard")
        _HAS_PIVOT_POLICY = True
        return True
    except Exception:
        return False


def parse_pivot_model_mode(raw: str | Path | None) -> str | None:
    """解析动态转型接力虚拟模型标识（兼容 Path、models/pivot_*、大小写、空白与绝对路径）。"""
    if raw is None:
        return None
    txt = str(raw).strip().replace("\\", "/").rstrip("/")
    if not txt or "\x00" in txt:
        return None
    last = txt.rsplit("/", 1)[-1].strip().lower()
    if last == "pivot_coop":
        return "coop"
    if last == "pivot_solo":
        return "solo"
    return None


def route_decision_mode(brain: str, model_path: str, requested: Any = None) -> str:
    """Only ordinary ONNX models have a selectable decision mode."""
    if brain != "onnx" or model_path in ("alphaark", "alphaark_stable", "alphaark_bloodwolf", "alphaark_damaztic"):
        return ASSISTED
    return resolve_decision_mode(requested, pivot=parse_pivot_model_mode(model_path) is not None)


def _resolve_pivot_models_dir(raw: str | Path | None) -> Path:
    """解析动态转型接力热切模型根目录（默认 stronghold_maa/models，兼容绝对路径测试目录）。"""
    default_dir = _ROOT / "models"
    if raw is None:
        return default_dir
    try:
        p = Path(str(raw).strip())
    except Exception:
        return default_dir
    if p.is_absolute():
        parent = p.parent
        if parent.name.lower() == "coop" and parent.parent.name.lower() == "models" and parent.parent.is_dir():
            return parent.parent
        if parent.name.lower() == "models" and parent.is_dir():
            return parent
        if (parent / "models").is_dir():
            return parent / "models"
        if parent.is_dir():
            return parent
    return default_dir


ASTRA_LABEL = "gpt6.3Astra规则脚本"
NANA_LABEL = "奈奈纯规则脚本"
RULE_BRAIN_MODES = ("rule", "astra", "nana")
RULE_MODEL_PREFIXES = tuple(f"{mode}:" for mode in RULE_BRAIN_MODES)


def parse_rule_focus_faction(raw: str | None, valid_cores: set[str] | tuple[str, ...]) -> str | None:
    """解析纯规则模式的可选专精阵营（支持直接传阵营名或 'rule:乌萨斯'，'auto'/空串返回 None 表示通才）。"""
    if not raw:
        return None
    txt = str(raw).strip()
    if txt.lower().startswith(RULE_MODEL_PREFIXES):
        txt = txt.split(":", 1)[1].strip()
    if not txt or txt.lower() in ("auto", "general", "none", "通才", "自动"):
        return None
    return txt if txt in valid_cores else None


def _safe_int(val: Any) -> int | None:
    """安全将外部输入转换为 int；遇到 None、布尔或非法字符串/非有限数值时返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


def _slot_sort_key(item: Any) -> int:
    """为包含可选 slot 键的列表项提供安全排序键。"""
    s = _safe_int(item.get("slot")) if isinstance(item, dict) else None
    return s if s is not None else 999


def resolve_data_dir() -> Path:
    for cand in (_ROOT / "data", _RL_DIR / "data"):
        if (cand / "garrison_maps.json").is_file() and (cand / "operators.json").is_file():
            return cand
    raise FileNotFoundError("未找到卫戍协议 data/ 数据目录（需要 garrison_maps.json / operators.json 等）")


DEFAULT_AVOID_COVENANTS: frozenset[str] = frozenset()
_MODEL_FILE_FACTION_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ursus", "乌萨斯"),
    ("sargon", "萨尔贡"),
    ("siracusa", "叙拉古"),
    ("victoria", "维多利亚"),
    ("leithanien", "莱塔尼亚"),
    ("kjerag", "谢拉格"),
    ("yan", "炎"),
    ("kazimierz", "卡西米尔"),
    ("iberia", "伊比利亚"),
    ("aegir", "阿戈尔"),
)


def _infer_model_focus_hint(path: Path | None) -> str | None:
    """根据 ONNX 模型文件名前缀推断专精阵营提示（仅用于伊桑动态抽卡对齐，绝不改动 self.focus_faction）。"""
    if path is None:
        return None
    stem = path.stem.lower()
    if not stem or stem.startswith(("generalist", "best")):
        return None
    for prefix, faction in _MODEL_FILE_FACTION_PREFIXES:
        if stem == prefix or stem.startswith(prefix + "_") or stem.startswith(prefix + "-"):
            return faction
    return None


EXTRA_ACTIVE_STRATEGIES: dict[str, tuple[str, int, str | None, bool, bool]] = {
    "band_closeout": ("打包速递(拜松)", 23, "炎", True, False),
    "band_kjerag2": ("不融信念(耶拉)", 23, "谢拉格", True, True),
    "band_clementia": ("崇高牺牲(克莱门莎)", 26, "阿戈尔", False, True),
}

VALID_STRATEGY_IDS: frozenset[str] = (
    ALL_STRATEGY_IDS
    | frozenset(STRAT_META)
    | frozenset(EXTRA_ACTIVE_STRATEGIES)
    | BLOODWOLF_SUPPORTED_SET
)


class OnnxStrongholdBrain:
    """将实时画面状态映射为 879/335/1227 维观测，并用 ONNX 模型或纯规则专家引擎给出每步动作与摆位方案。"""

    def __init__(
        self,
        *,
        brain_mode: str = "onnx",
        model_path: str | Path | None = None,
        data_dir: Path | None = None,
        avoid_covenants: Any = None,
        focus_faction: str | None = None,
        difficulty_mode: str | None = None,
        decision_mode: str | None = None,
    ):
        self.data_dir = data_dir or resolve_data_dir()
        # 单人和联机均可能使用 V8，维数无法区分模式。沿用控制台的模型分区。
        if brain_mode in ("astra", "nana") and not str(model_path or "").lower().startswith(RULE_MODEL_PREFIXES):
            # 模型下拉框可能保留上次选择，不能让它影响 Astra 或奈奈纯规则的难度与阵营。
            model_path = None
        pool = parse_pivot_model_mode(model_path)
        self.decision_mode = (
            resolve_decision_mode(decision_mode, pivot=pool is not None)
            if brain_mode == "onnx" and not getattr(self, "is_alphaark", False) else ASSISTED
        )
        self.model_only = self.decision_mode == MODEL
        parts = str(model_path or "").lower().replace(chr(92), "/").split("/")
        coop = pool == "coop" or (pool is None and ("coop" in parts or "staging_v8_w22" in parts
                or parts[-1].endswith(("_v7_sb.onnx", "_v8_w22.onnx"))))
        mode = difficulty_mode or ("mode_multi_abyss" if coop else "mode_single_20")
        self.env = StrongholdRLEnv(data_dir=self.data_dir, seed=2026, difficulty_mode=mode)
        self.env.external_recruitment = True
        self._reset_shadow_env()
        if brain_mode == "astra" and mode == "mode_single_20":
            self.teacher: Any = AstraRulePolicy()
        elif brain_mode == "nana" and mode == "mode_single_20" and _HAS_NANA_FULL_RULE and NanaFullRulePolicy is not None:
            self.teacher = NanaFullRulePolicy(placement_variant="default")
        else:
            self.teacher = TeacherPolicy()
        self.brain_mode = brain_mode
        self.session: Any = None
        self.model_obs_dim: int = OBS_DIM
        self.model_num_actions: int = NUM_ACTIONS
        self.is_v7_tile_model: bool = False
        self.is_v8_model: bool = False
        self._facing_policy: Any = None
        self._facing_policy_path: Path | None = None
        self.facing_policy_error: str = ""
        self.last_facing_note: str = ""
        self._item_head: Any = None
        self._item_head_path: Path | None = None
        self.item_head_error: str = ""
        self.last_item_action_note: str = ""
        self.last_item_score_error: str = ""
        self._live_item_head_enabled: bool | None = None
        self._live_item_head_units: list[UnitInst] | None = None
        self._live_item_head_blocked_slots: frozenset[int] = frozenset()
        self.enable_lookahead_placement: bool = not self.model_only
        self.lookahead_trials: int = ASTRA_TRIALS if isinstance(self.teacher, AstraRulePolicy) else 16
        self.last_lookahead_note: str = ""
        self._astra_plan_cache = None
        self._nana_plan_cache: tuple[Any, tuple[PlacedUnit, ...], str] | None = None
        self._enemy_preview_known = False
        self.model_loaded_path: Path | None = None
        self._last_synced_round: int = 1
        self._preview_round = 0
        self._refresh_wave_preview(1)
        self._upg_cache: tuple[int, int, int] | None = None
        self.upgrade_blocked_round: int | None = None
        self.avoid_covenants: set[str] = set()
        self._match_banned_core: set[str] = set()
        self._match_banned_add: set[str] = set()
        self.focus_faction: str | None = None
        self._model_focus_hint: str | None = None
        self.auto_flip_ethan: bool = not self.model_only
        self._ethan_flip_round: int = 0
        self._ethan_flips_this_round: int = 0
        self._pending_ethan_flip_cov: str | None = None
        self.last_ethan_action_note: str = ""
        self.custom_preset: dict[str, Any] | None = None
        self.last_preset_action_note: str = ""
        self.last_decision: dict[str, Any] = {}
        # 动态转型接力状态（pivot_coop / pivot_solo）：前期规则等核，命中核心锚点后热切专精 ONNX
        self.pivot_mode: str | None = None
        self._pivot_teacher: Any = None
        self._pivot_sess_cache: dict[str, dict[str, Any]] = {}
        self._pivot_locked_faction: str | None = None
        self._pivot_round: int | None = None
        self._pivot_trigger_card: str | None = None
        self._pivot_reason: str = ""
        self._pivot_active_model_rel: str | None = None
        self._pivot_last_round_seen: int = 1
        self._pivot_failed_factions: set[str] = set()
        self._models_dir: Path = _ROOT / "models"
        self.pivot_transition_guard_rounds: int = 2
        self.last_pivot_action_note: str = ""
        self.last_pivot_action_tag: str = ""
        self._override_locked_fields: set[str] = set()
        self._override_round: int | None = None
        self._override_ocr_round: int | None = None
        self._last_live_ocr_round: int = 0
        self._last_live_hand_full: bool = False

        inferred_focus = focus_faction
        if inferred_focus is None and model_path is not None and str(model_path).lower().startswith(RULE_MODEL_PREFIXES):
            inferred_focus = str(model_path)
        self.set_focus_faction(inferred_focus)
        # 清空 env.reset(seed=2026) 生成的随机假 Ban，避免局中接管未经过禁选页时被随机假 Ban 污染观测与卡池！
        self.set_banned_covenants(set(), set())
        self.set_avoid_covenants(DEFAULT_AVOID_COVENANTS if avoid_covenants is None else avoid_covenants)

        if brain_mode == "onnx" and model_path is not None:
            p_mode = parse_pivot_model_mode(model_path)
            if p_mode is not None:
                self._init_pivot_mode(p_mode, model_path)
            else:
                self._try_load_onnx(Path(model_path))

    def set_focus_faction(self, focus_faction: str | None) -> None:
        """设置纯规则引擎的可选专精阵营（None 表示通才看 Ban 自动选阵）。"""
        parsed = parse_rule_focus_faction(focus_faction, self.env.catalog.core_covenants)
        self.focus_faction = parsed
        self.env.focus_faction = parsed
        if hasattr(self.teacher, "reset_episode_state"):
            self.teacher.reset_episode_state()

    def set_custom_preset(self, preset: dict[str, Any] | None) -> None:
        """热加载或清空自定义预设阵容（None 表示关闭预设指导，恢复纯 AI/规则自主决策）。"""
        if not self.model_only and isinstance(preset, dict) and ((preset.get("units") or ()) or (preset.get("reserve_ops") or ())):
            self.custom_preset = dict(preset)
        else:
            self.custom_preset = None

    def _preset_slot_map(self) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
        """返回 (board_slots_by_name, reserve_name_set)。"""
        p = self.custom_preset
        if not p:
            return {}, set()
        by_name: dict[str, list[dict[str, Any]]] = {}
        for u in p.get("units") or ():
            if not isinstance(u, dict):
                continue
            nm = str(u.get("name") or "").strip()
            if not nm:
                continue
            by_name.setdefault(nm, []).append(u)
        for nm in by_name:
            by_name[nm].sort(
                key=lambda x: (-PRIORITY_WEIGHT.get(str(x.get("priority") or "must"), 1), int(x.get("row", 0)), int(x.get("col", 0)))
            )
        res = {str(x).strip() for x in (p.get("reserve_ops") or ()) if str(x).strip()}
        return by_name, res

    def _is_preset_board_unit(self, name: str) -> bool:
        if not self.custom_preset or not name:
            return False
        return any(str(u.get("name") or "") == name for u in (self.custom_preset.get("units") or ()))

    def _preset_copy_demand(self, name: str) -> tuple[int, int, str]:
        """
        评估干员在当前预设中的买牌需求，返回 (bucket, pri_weight, reason)：
          6=缺少必拿棋盘干员, 5=棋盘干员直接合精锐, 4=缺少优先棋盘干员,
          3=缺少补位棋盘干员, 2=追精锐额外胚子, 1=缺少候补买牌干员, 0=不需要。
        """
        p = self.custom_preset
        if not p or not name:
            return 0, 0, ""
        by_name, res_set = self._preset_slot_map()
        all_u = self.env._all_units()
        owned_elite = sum(1 for u in all_u if u.spec.name == name and u.elite)
        owned_non = sum(1 for u in all_u if u.spec.name == name and not u.elite)
        owned_total = owned_elite + owned_non
        merge_need = 1 if name in TWO_MERGE_ELITE_OPS else 2

        slots = by_name.get(name)
        if slots:
            target_copies = len(slots)
            top_pri_str = str(slots[0].get("priority") or "must")
            top_pri = PRIORITY_WEIGHT.get(top_pri_str, 1)
            want_elite_cnt = sum(1 for s in slots if bool(s.get("elite_goal", False)))
            buy_extra = bool(p.get("buy_extra_copies", True))
            if owned_total < target_copies:
                bkt = 6 if top_pri_str == "must" else (4 if top_pri_str == "high" else 3)
                return bkt, top_pri, f"预设缺卡({top_pri_str})"
            if owned_non >= merge_need and (want_elite_cnt > owned_elite or buy_extra):
                return 5, top_pri, "预设直合精锐★"
            if want_elite_cnt > owned_elite and owned_non < merge_need:
                return 2, top_pri, "预设追精锐胚子"
            return 0, top_pri, ""

        if name in res_set and owned_total < 1:
            return 1, 0, "预设候补卡"
        return 0, 0, ""

    def _is_preset_protected_unit(self, name: str) -> bool:
        """判断整备区中的指定干员是否仍受当前预设保护（禁止 AI 误卖）。"""
        p = self.custom_preset
        if not p or not name:
            return False
        by_name, res_set = self._preset_slot_map()
        all_u = self.env._all_units()
        owned_elite = sum(1 for u in all_u if u.spec.name == name and u.elite)
        owned_non = sum(1 for u in all_u if u.spec.name == name and not u.elite)
        owned_total = owned_elite + owned_non
        slots = by_name.get(name)
        if slots:
            if owned_total <= len(slots):
                return True
            want_elite_cnt = sum(1 for s in slots if bool(s.get("elite_goal", False)))
            if want_elite_cnt > owned_elite:
                return True
            if bool(p.get("buy_extra_copies", True)) and owned_non >= 2:
                return True
            return False
        if name in res_set and owned_total <= 1:
            return True
        return False

    def _find_weakest_non_preset_bench_sell(self, mask: np.ndarray, *, min_gain: int = 0) -> int | None:
        """在整备区找出最弱的未穿装非预设干员售出动作，找不到返回 None。"""
        best_act: int | None = None
        best_key: tuple[int, int, float, int] | None = None
        for idx, u in enumerate(self.env.bench):
            a_id = ACT_SELL_START + idx
            if a_id >= mask.shape[0] or not bool(mask[a_id]):
                continue
            if u.equips or u.sell_value() < min_gain or self._is_preset_protected_unit(u.spec.name):
                continue
            if u.spec.name == "伊桑":
                continue
            key = (1 if u.elite else 0, int(u.spec.tier), float(u.spec.normal_power), idx)
            if best_key is None or key < best_key:
                best_key = key
                best_act = a_id
        return best_act

    def _find_preset_buy_action(self, mask: np.ndarray) -> tuple[int, str] | None:
        """按预设阵容需求检出当前商店/晋升三选一的最优买牌动作（或在开启自动腾位时先卖最弱非预设卡）。"""
        p = self.custom_preset
        if not p or getattr(self.env, "in_placement_phase", False) or self.env.steps_this_round >= 38:
            return None
        mode = str(p.get("mode") or "assist")
        auto_sell = bool(p.get("auto_sell_non_preset", False))
        shop_len = min(SHOP_SLOTS, len(self.env.shop))

        best_buy: tuple[tuple[int, int, int, int, int], int, str] | None = None
        blocked_high: tuple[int, int, str, int] | None = None

        for s in range(shop_len):
            card = self.env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None or not card.name:
                continue
            bkt, pri_w, reason = self._preset_copy_demand(card.name)
            if bkt <= 0:
                continue
            a_id = ACT_BUY_START + s
            eff_price = 0 if self.env.in_promo_shop else int(self.env._effective_card_price(card))
            if a_id < mask.shape[0] and bool(mask[a_id]):
                # 非严格模式下，坎诺特 R1-R13 吃利息期不因低优补位/胚子/候补打破 5 金线
                if (
                    not self.env.in_promo_shop
                    and mode != "strict"
                    and self.env.strategy_id == "band_cannot"
                    and self.env.round_num < 14
                    and bkt < 5
                    and (self.env.money - eff_price) < 5
                ):
                    continue
                score = (bkt, pri_w, int(card.tier), -eff_price, -s)
                if best_buy is None or score > best_buy[0]:
                    best_buy = (score, a_id, f"[预设阵容·{p.get('name', '自定义')}] 买入卡位#{s}「{card.name}」({reason}, {eff_price}金)")
            elif (
                not self.env.in_promo_shop
                and auto_sell
                and bkt >= 4
                and (eff_price > self.env.money or (len(self.env.bench) >= BENCH_CAPACITY and len(self.env.board) >= self.env.deploy_cap))
            ):
                # 只把一步可完成的售出方案纳入优先级，避免高价目标挡住可买的次选。
                sale = self._find_weakest_non_preset_bench_sell(mask, min_gain=eff_price - self.env.money)
                if sale is not None and (blocked_high is None or (bkt, int(card.tier)) > blocked_high[:2]):
                    blocked_high = (bkt, int(card.tier), card.name, sale)

        if best_buy is not None:
            return best_buy[1], best_buy[2]
        if blocked_high is not None:
            _, _, want_nm, sell_act = blocked_high
            idx = sell_act - ACT_SELL_START
            unit = self.env.bench[idx]
            return sell_act, f"[预设阵容·腾位凑钱] 售出整备#{idx}「{unit.spec.name}」收回 {unit.sell_value()} 金，准备购买「{want_nm}」"
        return None

    def _guard_preset_sell(
        self,
        act: int,
        mask: np.ndarray,
        masked_logits: np.ndarray | None = None,
    ) -> tuple[int, str | None]:
        """拦截 AI 误卖仍在预设保护名单内的整备区干员。"""
        if not self.custom_preset:
            return act, None
        if not (ACT_SELL_START <= act < ACT_SELL_START + len(self.env.bench)):
            return act, None
        u = self.env.bench[act - ACT_SELL_START]
        if not self._is_preset_protected_unit(u.spec.name):
            return act, None
        # 满整备晋升也须尊重保护。没有替代动作时停止自动采购。
        alt_mask = mask.copy()
        for idx, bu in enumerate(self.env.bench):
            sa = ACT_SELL_START + idx
            if sa < alt_mask.shape[0] and self._is_preset_protected_unit(bu.spec.name):
                alt_mask[sa] = False
        if not alt_mask.any():
            return ACT_END_BALANCED, f"[预设阵容·禁卖保护] 无可安全出售的替补，保留「{u.spec.name}」"
        if masked_logits is not None:
            alt_logits = np.where(alt_mask, masked_logits, -1e9)
            alt_act = int(np.argmax(alt_logits))
            if 0 <= alt_act < alt_mask.shape[0] and bool(alt_mask[alt_act]) and not bool(np.all(alt_logits <= -1e8)):
                return alt_act, f"[预设阵容·禁卖保护] 已拦截误卖「{u.spec.name}」，改执行 {self.action_name(alt_act)}"
        weak_sell = self._find_weakest_non_preset_bench_sell(alt_mask) if self.env.in_promo_shop else None
        if weak_sell is not None:
            return weak_sell, f"[预设阵容·禁卖保护] 已拦截误卖「{u.spec.name}」，改卖非预设替补#{weak_sell - ACT_SELL_START}"
        if ACT_END_BALANCED < alt_mask.shape[0] and bool(alt_mask[ACT_END_BALANCED]):
            return ACT_END_BALANCED, f"[预设阵容·禁卖保护] 已拦截误卖「{u.spec.name}」，保留该干员并结束采购"
        valid = np.flatnonzero(alt_mask)
        if len(valid) > 0:
            return int(valid[0]), f"[预设阵容·禁卖保护] 已拦截误卖「{u.spec.name}」"
        return act, None

    def _apply_preset_strict_guard(self, act: int, mask: np.ndarray) -> tuple[int, str | None]:
        """严格优先模式：当缺口预设卡在当前本数已可刷出时，避免把金币浪费在无关过渡卡或直接留废金结束回合。"""
        p = self.custom_preset
        if (
            not p
            or str(p.get("mode") or "assist") != "strict"
            or self.env.in_promo_shop
            or getattr(self.env, "in_placement_phase", False)
            or self.env.steps_this_round >= 28
        ):
            return act, None
        by_name, _res = self._preset_slot_map()
        missing_tiers: list[int] = []
        for nm in by_name:
            bkt, _pw, _rs = self._preset_copy_demand(nm)
            if bkt >= 3:
                sp = self.env.catalog.operators.get(nm)
                if sp is not None:
                    missing_tiers.append(int(sp.tier))
        if not missing_tiers:
            return act, None
        min_tier = min(missing_tiers)
        max_tier = max(missing_tiers)
        ref_cost = int(self.env.refresh_cost)
        if int(getattr(self.env, "free_refreshes", 0) or 0) > 0:
            ref_cost = 0
        can_refresh = not self.env.frozen and ACT_REFRESH < mask.shape[0] and bool(mask[ACT_REFRESH])
        can_upgrade = ACT_UPGRADE < mask.shape[0] and bool(mask[ACT_UPGRADE])
        cannot_guard = self.env.strategy_id == "band_cannot" and self.env.round_num < 14
        min_keep = 5 if cannot_guard else 3

        # 若准备买一张非预设付费干员（且非直合精锐、场上已有基本过渡人数、且当前本数已能刷出缺口卡）-> 优先升本或刷店找预设卡
        if (
            ACT_BUY_START <= act < ACT_BUY_START + len(self.env.shop)
            and len(self.env.board) >= min(3, max(1, int(self.env.deploy_cap)))
            and min_tier <= self.env.level
        ):
            card = self.env.shop[act - ACT_BUY_START]
            if card.kind == "operator" and card.op_spec is not None and not card.bought:
                eff_p = int(self.env._effective_card_price(card))
                bkt, _pw, _rs = self._preset_copy_demand(card.name)
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                is_merge = self.env._count_non_elite(card.name) >= need_m
                if bkt <= 0 and eff_p > 0 and not is_merge and card.name != "伊桑":
                    if max_tier > self.env.level and can_upgrade and (self.env.money - self.env.upgrade_cost) >= (5 if cannot_guard else 0):
                        return ACT_UPGRADE, f"[预设阵容·严格模式] 跳过无关卡「{card.name}」，优先升本解锁 {max_tier} 阶目标"
                    if can_refresh and (self.env.money - ref_cost) >= min_keep:
                        return ACT_REFRESH, f"[预设阵容·严格模式] 跳过无关卡「{card.name}」，刷新寻找预设干员"

        # 准备直接结束回合时，若本数足够且手有余钱 -> 主动搜牌找预设卡
        if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE) and not self.env.frozen:
            if max_tier > self.env.level and can_upgrade and self.env.round_num < 15 and (self.env.money - self.env.upgrade_cost) >= (5 if cannot_guard else 0):
                return ACT_UPGRADE, f"[预设阵容·严格模式] 用余钱升本以解锁 {max_tier} 阶预设干员"
            if min_tier <= self.env.level and can_refresh and (self.env.money - ref_cost) >= min_keep:
                return ACT_REFRESH, f"[预设阵容·严格模式] 仍有 {len(missing_tiers)} 名预设缺卡可刷出，继续刷新搜牌"
        return act, None

    def _apply_preset_roster_priority(self) -> None:
        """在自动选阵后确保已拥有的预设棋盘干员优先留在影子 board 中（不突破 deploy_cap）。"""
        p = self.custom_preset
        if not p or not self.env.bench:
            return
        by_name, res_set = self._preset_slot_map()
        if not by_name and not res_set:
            return
        cap = max(1, int(self.env.deploy_cap))
        combined = list(self.env.board) + list(self.env.bench)
        # 逐槽分配预设优先级，避免同名多张非需求胚子挤掉其他主力
        remain_slots = {nm: len(sl) for nm, sl in by_name.items()}
        pri_by_name = {nm: PRIORITY_WEIGHT.get(str(sl[0].get("priority") or "must"), 1) for nm, sl in by_name.items()}
        # 先把精锐排前，确保同名时精锐优先拿预设名额
        combined.sort(key=lambda u: (1 if u.elite else 0, len(u.equips), int(u.spec.tier), float(u.spec.normal_power)), reverse=True)
        tagged: list[tuple[tuple[int, int, int, int, float], UnitInst]] = []
        for u in combined:
            nm = u.spec.name
            if remain_slots.get(nm, 0) > 0:
                remain_slots[nm] -= 1
                p_rank = 2 + pri_by_name.get(nm, 1)  # 3..5
            elif nm in res_set:
                p_rank = 1
            else:
                p_rank = 0
            tagged.append(((p_rank, 1 if u.elite else 0, len(u.equips), int(u.spec.tier), float(u.spec.normal_power)), u))
        tagged.sort(key=lambda kv: kv[0], reverse=True)
        self.env.board = [u for _, u in tagged[:cap]]
        self.env.bench = [u for _, u in tagged[cap:]]

    def get_preset_target_cells(self, unit_name: str) -> list[tuple[int, int, str]]:
        """返回指定干员在当前启用预设中的目标坐标与朝向列表。"""
        p = self.custom_preset
        if not p or not unit_name or not bool(p.get("lock_positions", True)):
            return []
        by_name, _ = self._preset_slot_map()
        out: list[tuple[int, int, str]] = []
        for u in by_name.get(unit_name, ()):
            f = str(u.get("facing") or "right")
            if f not in VALID_FACINGS:
                f = "right"
            out.append((int(u.get("col", 0)), int(u.get("row", 0)), f))
        return out

    def _clear_item_head(self) -> None:
        """清空当前绑定的检索采购辅助头状态，防止切模型、转型、纯规则或丢 session 时残留污染。"""
        self._item_head = None
        self._item_head_path = None
        self.item_head_error = ""
        self.last_item_action_note = ""
        self.last_item_score_error = ""

    def _clear_facing_policy(self) -> None:
        """清空当前绑定的自主朝向策略与配套检索采购头状态，防止切模型、转型、纯规则或丢 session 时残留污染。"""
        self._facing_policy = None
        self._facing_policy_path = None
        self.facing_policy_error = ""
        self._clear_item_head()

    def _sync_env_v7_mode(self) -> None:
        self.is_v8_model = (
            self.session is not None
            and self.model_obs_dim == V8_OBS_DIM
            and self.model_num_actions == V8_NUM_ACTIONS
        )
        self.is_v7_tile_model = (
            self.session is not None
            and self.model_obs_dim in (V7_OBS_DIM, V8_OBS_DIM)
            and self.model_num_actions == V7_NUM_ACTIONS
        )
        if (
            self.brain_mode != "onnx"
            or self.pivot_mode is not None
            or self.session is None
            or not self.is_v7_tile_model
        ):
            self._clear_facing_policy()
        elif not self.is_v8_model or self._facing_policy is None:
            self._clear_item_head()
        self.env.enable_v8_obs = self.is_v8_model
        self.env.enable_tile_placement = self.is_v7_tile_model
        if self.is_v8_model:
            self.env.obs_dim = V8_OBS_DIM
            self.env.num_actions = V8_NUM_ACTIONS
        elif self.is_v7_tile_model:
            self.env.obs_dim = V7_OBS_DIM
            self.env.num_actions = V7_NUM_ACTIONS
        else:
            self.env.obs_dim = OBS_DIM
            self.env.num_actions = NUM_ACTIONS

    def _try_load_facing_sidecar(self, base_model_path: Path) -> None:
        """仅在单一 V7/V8 逐格主模型加载成功且同名 .facing.npz 存在时尝试加载自主朝向策略。"""
        self._clear_facing_policy()
        if (
            self.brain_mode != "onnx"
            or self.pivot_mode is not None
            or self.session is None
            or not self.is_v7_tile_model
        ):
            return
        sidecar_path = base_model_path.with_suffix(".facing.npz")
        if sidecar_path == base_model_path or not sidecar_path.is_file():
            return
        try:
            policy_cls = _load_facing_policy_cls()
            policy = policy_cls.load(sidecar_path, base_path=base_model_path)
            if policy is None or not callable(getattr(policy, "orient", None)):
                raise TypeError(f"FacingPolicy.load 返回了无效策略对象: {type(policy).__name__}")
            self._facing_policy = policy
            self._facing_policy_path = sidecar_path
            self.facing_policy_error = ""
        except Exception as exc:
            self._clear_facing_policy()
            self.facing_policy_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[StrongholdMAA 警告] 加载自主朝向模型失败（已保持默认朝向）：{sidecar_path} | {exc}",
                flush=True,
            )

    def _try_load_item_sidecar(self, base_model_path: Path) -> None:
        """仅在独立 V8 ONNX 且已成功加载匹配的朝向网络、且同名 .item.npz 存在时加载检索采购头；失败只回退原采购，不丢朝向。"""
        self._clear_item_head()
        if (
            self.brain_mode != "onnx"
            or self.pivot_mode is not None
            or self.session is None
            or not self.is_v8_model
        ):
            return
        sidecar_path = base_model_path.with_suffix(".item.npz")
        if sidecar_path == base_model_path or not sidecar_path.is_file():
            return
        if not self.uses_model_facing() or self._facing_policy_path is None:
            self.item_head_error = "未加载匹配的自主朝向模型，已跳过检索采购模型"
            print(
                f"[StrongholdMAA 警告] 跳过加载检索采购模型（需先成功加载匹配的自主朝向模型）：{sidecar_path}",
                flush=True,
            )
            return
        try:
            head_cls = _load_item_head_cls()
            head = head_cls.load(
                sidecar_path,
                base_path=base_model_path,
                facing_path=self._facing_policy_path,
            )
            if head is None or not callable(getattr(head, "score", None)):
                raise TypeError(f"ItemHead.load 返回了无效对象: {type(head).__name__}")
            self._item_head = head
            self._item_head_path = sidecar_path
            self.item_head_error = ""
        except Exception as exc:
            self._clear_item_head()
            self.item_head_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[StrongholdMAA 警告] 加载检索采购模型失败（已保持原采购逻辑，自主朝向保留）：{sidecar_path} | {exc}",
                flush=True,
            )

    def _reset_onnx_model_state(self) -> None:
        """复位主 ONNX 会话及相关维度与自主朝向策略状态。"""
        self.session = None
        self.model_loaded_path = None
        self._model_focus_hint = None
        self.model_obs_dim = OBS_DIM
        self.model_num_actions = NUM_ACTIONS
        self.is_v7_tile_model = False
        self._clear_facing_policy()
        self._sync_env_v7_mode()

    def _try_load_onnx(self, path: Path) -> None:
        resolved = path if path.is_absolute() else (_ROOT / path)
        if resolved.suffix.lower() == ".npz":
            print(f"[StrongholdMAA 警告] 拒绝将 .npz 附属权重当作 ONNX 主模型加载：{resolved}", flush=True)
            self._reset_onnx_model_state()
            return
        if not resolved.is_file():
            self._reset_onnx_model_state()
            return
        try:
            import onnxruntime as ort

            try:
                sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
            except Exception:
                # 兼容 Windows 中文目录路径下 onnxruntime C++ 无法直接按路径打开文件的问题
                sess = ort.InferenceSession(resolved.read_bytes(), providers=["CPUExecutionProvider"])
            obs_dim = OBS_DIM
            num_actions = NUM_ACTIONS
            inp_shape = sess.get_inputs()[0].shape
            if len(inp_shape) >= 2 and isinstance(inp_shape[1], int):
                obs_dim = int(inp_shape[1])
            mask_shape = sess.get_inputs()[1].shape if len(sess.get_inputs()) > 1 else []
            if len(mask_shape) >= 2 and isinstance(mask_shape[1], int):
                num_actions = int(mask_shape[1])
            self.model_obs_dim = obs_dim
            self.model_num_actions = num_actions
            self.session = sess
            self.model_loaded_path = resolved
            self._model_focus_hint = _infer_model_focus_hint(resolved)
            self._clear_facing_policy()
            self._sync_env_v7_mode()
            self._try_load_facing_sidecar(resolved)
            self._try_load_item_sidecar(resolved)
        except Exception as exc:
            outcome = "已阻止推理" if self.model_only else "将回退规则老师"
            print(f"[StrongholdMAA 警告] 加载 ONNX 模型失败（{outcome}）：{resolved} | {exc}", flush=True)
            self._reset_onnx_model_state()

    def _init_pivot_mode(self, mode: str, raw_model_path: str | Path | None = None) -> None:
        """初始化动态转型接力模式（不把 pivot_coop/pivot_solo 当作磁盘 .onnx 文件加载）。"""
        self.pivot_mode = mode
        self._models_dir = _resolve_pivot_models_dir(raw_model_path)
        self._pivot_locked_faction = None
        self._pivot_round = None
        self._pivot_trigger_card = None
        self._pivot_reason = ""
        self._pivot_active_model_rel = None
        self._pivot_failed_factions.clear()
        self.last_pivot_action_note = ""
        self.last_pivot_action_tag = ""
        self._pivot_last_round_seen = max(1, int(getattr(self.env, "round_num", 1) or 1))
        self.session = None
        self.model_loaded_path = None
        self._model_focus_hint = None
        self.model_obs_dim = OBS_DIM
        self.model_num_actions = NUM_ACTIONS
        self.is_v7_tile_model = False
        self._sync_env_v7_mode()
        if _ensure_pivot_policy_imported() and PivotRuleTeacher is not None:
            self._pivot_teacher = PivotRuleTeacher(pool=mode, avoid_covenants=set(self.avoid_covenants))
        else:
            self._pivot_teacher = None
            print(
                f"[转型接力 警告] 未找到 pivot_policy 模块（mode={mode}），暂回退至默认规则老师",
                flush=True,
            )

    def _sync_pivot_teacher_avoid(self) -> None:
        """将当前主动避开阵营同步到 PivotRuleTeacher 实例。"""
        if self._pivot_teacher is not None and hasattr(self._pivot_teacher, "avoid_covenants"):
            self._pivot_teacher.avoid_covenants = set(self.avoid_covenants)

    def _reset_pivot_state(self) -> None:
        """复位动态转型接力单局锁定状态（保留 _pivot_sess_cache 以便后续对局秒级热切）。"""
        self._pivot_locked_faction = None
        self._pivot_round = None
        self._pivot_trigger_card = None
        self._pivot_reason = ""
        self._pivot_active_model_rel = None
        self._pivot_failed_factions.clear()
        self.last_pivot_action_note = ""
        self.last_pivot_action_tag = ""
        self._pivot_last_round_seen = 1
        if self.pivot_mode is None:
            return
        self.session = None
        self.model_loaded_path = None
        self._model_focus_hint = None
        self.model_obs_dim = OBS_DIM
        self.model_num_actions = NUM_ACTIONS
        self.is_v7_tile_model = False
        self._sync_env_v7_mode()
        if self._pivot_teacher is not None:
            self._pivot_teacher.reset()
            self._sync_pivot_teacher_avoid()

    def get_pivot_status(self) -> dict[str, Any]:
        """返回动态转型接力当前运行状态快照，供测试、日志与前端透视读取。"""
        return {
            "pivot_mode": self.pivot_mode,
            "locked_faction": self._pivot_locked_faction,
            "pivot_round": self._pivot_round,
            "pivot_trigger_card": self._pivot_trigger_card,
            "pivot_reason": self._pivot_reason,
            "active_model_rel": self._pivot_active_model_rel,
            "last_action_tag": self.last_pivot_action_tag,
            "last_action_note": self.last_pivot_action_note,
            "cached_factions": sorted(self._pivot_sess_cache.keys()),
            "last_round_seen": int(self._pivot_last_round_seen),
        }

    def _load_pivot_faction_session(self, faction: str) -> bool:
        """按锁定阵营热加载并缓存对应专精 ONNX 会话；文件缺失或异常时优雅降级返回 False。"""
        cached = self._pivot_sess_cache.get(faction)
        if cached is not None:
            self.session = cached["session"]
            self.model_obs_dim = int(cached["obs_dim"])
            self.model_num_actions = int(cached["num_actions"])
            self.model_loaded_path = cached["path"]
            self._pivot_active_model_rel = str(cached["rel_path"])
            self._model_focus_hint = faction
            self._sync_env_v7_mode()
            return True

        table = FACTION_TO_COOP_ONNX if self.pivot_mode == "coop" else FACTION_TO_SOLO_ONNX
        raw_rel = table.get(faction) if isinstance(table, dict) else None
        if not raw_rel:
            if faction not in self._pivot_failed_factions:
                self._pivot_failed_factions.add(faction)
                print(
                    f"[转型接力 警告] 阵营【{faction}】在 {self.pivot_mode} 模型映射表中无对应条目，降级为聚焦规则老师",
                    flush=True,
                )
            self.session = None
            self.model_loaded_path = None
            self._pivot_active_model_rel = None
            self._model_focus_hint = faction
            self._sync_env_v7_mode()
            return False

        sub_rel = str(raw_rel).strip().replace("\\", "/").lstrip("/")
        if sub_rel.startswith("models/"):
            sub_rel = sub_rel[len("models/") :]
        resolved = self._models_dir / sub_rel
        display_rel = f"models/{sub_rel}"
        if not resolved.is_file():
            if faction not in self._pivot_failed_factions:
                self._pivot_failed_factions.add(faction)
                print(
                    f"[转型接力 警告] 阵营【{faction}】专精模型缺失（降级为聚焦规则老师）：{resolved}",
                    flush=True,
                )
            self.session = None
            self.model_loaded_path = None
            self._pivot_active_model_rel = None
            self._model_focus_hint = faction
            self._sync_env_v7_mode()
            return False

        try:
            import onnxruntime as ort

            try:
                sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
            except Exception:
                # 兼容 Windows 中文目录路径下 onnxruntime C++ 无法直接按路径打开文件的问题
                sess = ort.InferenceSession(resolved.read_bytes(), providers=["CPUExecutionProvider"])
            obs_dim = OBS_DIM
            num_actions = NUM_ACTIONS
            inp_shape = sess.get_inputs()[0].shape
            if len(inp_shape) >= 2 and isinstance(inp_shape[1], int):
                obs_dim = int(inp_shape[1])
            mask_shape = sess.get_inputs()[1].shape if len(sess.get_inputs()) > 1 else []
            if len(mask_shape) >= 2 and isinstance(mask_shape[1], int):
                num_actions = int(mask_shape[1])
            self._pivot_sess_cache[faction] = {
                "session": sess,
                "obs_dim": obs_dim,
                "num_actions": num_actions,
                "path": resolved,
                "rel_path": display_rel,
                "short_rel": sub_rel,
            }
            self._pivot_failed_factions.discard(faction)
            self.session = sess
            self.model_obs_dim = obs_dim
            self.model_num_actions = num_actions
            self.model_loaded_path = resolved
            self._pivot_active_model_rel = display_rel
            self._model_focus_hint = faction
            self._sync_env_v7_mode()
            return True
        except Exception as exc:
            if faction not in self._pivot_failed_factions:
                self._pivot_failed_factions.add(faction)
                print(
                    f"[转型接力 警告] 热加载【{faction}】专精模型失败（降级为聚焦规则老师）：{resolved} | {exc}",
                    flush=True,
                )
            self.session = None
            self.model_loaded_path = None
            self._pivot_active_model_rel = None
            self._model_focus_hint = faction
            self.model_obs_dim = OBS_DIM
            self.model_num_actions = NUM_ACTIONS
            self.is_v7_tile_model = False
            self._sync_env_v7_mode()
            return False

    def uses_astra_placement(self) -> bool:
        """当前是否由 Astra 单人 +20 纯规则引擎负责战前试摆。"""
        return bool(
            self.brain_mode == "astra"
            and self.session is None
            and isinstance(self.teacher, AstraRulePolicy)
        )

    def uses_nana_placement(self) -> bool:
        """当前是否由奈奈纯规则全接管脚本负责战前布阵。"""
        return bool(
            self.brain_mode == "nana"
            and self.session is None
            and _HAS_NANA_FULL_RULE
            and NanaFullRulePolicy is not None
            and isinstance(self.teacher, NanaFullRulePolicy)
            and plan_nana_wave_full is not None
        )

    def uses_model_facing(self) -> bool:
        """当前是否启用了单一 V7/V8 逐格主模型配套的自主朝向策略。"""
        return bool(
            self.brain_mode == "onnx"
            and self.pivot_mode is None
            and self.session is not None
            and self.is_v7_tile_model
            and self._facing_policy is not None
        )

    def uses_model_items(self) -> bool:
        """当前是否启用了独立 V8 主模型配套的定向检索采购辅助头（须同时已启用匹配的自主朝向）。"""
        return bool(
            not self.model_only and self.uses_model_facing()
            and self.is_v8_model
            and self._item_head is not None
        )

    @property
    def active_engine_name(self) -> str:
        if self.pivot_mode is not None:
            pool_lbl = "4人叠层" if self.pivot_mode == "coop" else "单人V7"
            if self._pivot_locked_faction:
                r_tag = f"R{self._pivot_round}" if self._pivot_round is not None else "R?"
                if self.session is not None and self.model_loaded_path is not None:
                    return f"PivotHandoff({pool_lbl}·锁定[{self._pivot_locked_faction}]->{self.model_loaded_path.name}, {r_tag})"
                return f"PivotHandoff({pool_lbl}·锁定[{self._pivot_locked_faction}]·规则降级, {r_tag})"
            return f"PivotHandoff({pool_lbl}·规则等核中)"
        if self.session is not None:
            v7_tag = ", V7逐格选位" if self.is_v7_tile_model else ""
            if self.uses_model_facing():
                v7_tag = f", {'V8' if self.is_v8_model else 'V7'}逐格选位, 自主朝向"
                if self.uses_model_items():
                    v7_tag += ", 检索采购"
            name = self.model_loaded_path.name if self.model_loaded_path else "ONNX"
            return f"ONNX({name}, obs={self.model_obs_dim}, act={self.model_num_actions}{v7_tag}) · {DECISION_LABELS[self.decision_mode]}"
        if self.model_only:
            return "ONNX 未加载 · AI 原始决策"
        fac_tag = f"专精·{self.focus_faction}" if self.focus_faction else "通才全阵营"
        if self.brain_mode == "astra" and isinstance(self.teacher, AstraRulePolicy):
            return ASTRA_LABEL
        if self.brain_mode == "nana" and NanaFullRulePolicy is not None and isinstance(self.teacher, NanaFullRulePolicy):
            return f"{NANA_LABEL}({fac_tag})"
        if self.brain_mode == "rule":
            return f"RulePolicy(纯规则·{fac_tag})"
        return f"RuleTeacher(纯规则引擎·{fac_tag})"

    def set_strategy(self, strategy_id: str) -> None:
        """将实机已选的开局策略同步进影子环境（放行全部 61 官方策略，未建模策略安全映射为全 0 正交编码）。"""
        sid = str(strategy_id or "").strip()
        if sid in VALID_STRATEGY_IDS:
            self.env.strategy_id = sid
            self.env.in_strategy_pick = False

    def sync_closeout_sweep(self, op_names: list[str], cost_paid: int = 0) -> None:
        """实机触发『打包速递(拜松)』一键扫店后，将收入囊中的干员与扣费同步至影子环境。"""

        self.env.money = max(0, int(self.env.money) - max(0, int(cost_paid)))
        for card in self.env.shop:
            if not card.bought and card.kind == "operator":
                card.bought = True
        for nm in op_names:
            spec = self.env.catalog.operators.get(nm)
            if spec is None:
                continue
            need_m = 1 if spec.name in TWO_MERGE_ELITE_OPS else 2
            non_elites = [u for u in (self.env.board + self.env.bench) if u.spec.name == spec.name and not u.elite]
            if len(non_elites) >= need_m:
                kept = non_elites[0]
                kept.elite = True
                for extra in non_elites[1:need_m]:
                    if extra in self.env.bench:
                        self.env.bench.remove(extra)
                    elif extra in self.env.board:
                        self.env.board.remove(extra)
                    for eq_u in extra.equips:
                        if len(kept.equips) < MAX_EQUIPS_PER_UNIT:
                            kept.equips.append(eq_u)
                        elif len(self.env.equip_bag) < EQUIP_BAG_CAPACITY:
                            self.env.equip_bag.append(eq_u)
            elif len(self.env.board) < self.env.deploy_cap:
                self.env.board.append(UnitInst(spec=spec, elite=False))
            elif len(self.env.bench) < BENCH_CAPACITY:
                self.env.bench.append(UnitInst(spec=spec, elite=False))
        self.env._auto_select_roster()

    def set_map(self, map_id: str) -> None:
        """将实机识别到或手动指定的官方地图同步进影子环境（精准对齐高台/地面/障碍格规划）。"""
        if map_id and map_id in self.env.catalog.maps:
            self.env.map_data = self.env.catalog.maps[map_id]

    def predict_opening_strategy(
        self,
        candidate_ids: list[str],
        *,
        preferred_ids: tuple[str, ...] = (),
    ) -> tuple[str, float]:
        """
        在实机「2/3选择策略」界面，调用当前 ONNX 大脑（动作 25/26/27）自主挑选 AI 最想玩的开局策略！
          - 优先在 AI 完整建模的 15 大纯被动策略中由神经网络根据本局 Ban 表真实打分；
          - 若同时传入 preferred_ids（如小乌萨斯专精策略池），在分数接近或无建模策略时兜底偏好；
          - 若场上全是未建模主动策略，安全挑出最稳健的高血/强过渡策略，绝不卡死在选策页！
        """
        if self.model_only:
            # The model encodes three candidate slots. Preserve screen order and
            # never force a faction favourite or an unrepresented strategy.
            candidates = list(dict.fromkeys(s for s in candidate_ids if s in STRAT_META))[:3]
            if not candidates:
                raise DecisionUnavailable("未识别到模型支持的开局策略，请手动选择")
            previous = self.env.in_strategy_pick, self.env.strategy_candidates
            try:
                self.env.in_strategy_pick = True
                self.env.strategy_candidates = candidates
                action, value = self._model_action(stage="开局选策")
                index = action - ACT_PICK_STRAT_START
                if not 0 <= index < len(candidates):
                    raise DecisionUnavailable("模型选策槽位与候选不符，请手动选择")
                return candidates[index], value
            finally:
                self.env.in_strategy_pick, self.env.strategy_candidates = previous
        if not candidate_ids:
            return "", 0.0
        if len(candidate_ids) == 1:
            return candidate_ids[0], 0.0

        # 炎国专精或偏好首推『打包速递(拜松)』时，只要候选池出现 band_closeout 且炎未被禁，最高优先级直接锁定！
        yan_blocked = ("炎" in self.env.banned_core) or ("炎" in self.avoid_covenants)
        if (
            "band_closeout" in candidate_ids
            and not yan_blocked
            and ((preferred_ids and preferred_ids[0] == "band_closeout") or self.focus_faction == "炎")
        ):
            return "band_closeout", 10.0

        blocked_covs = set(self.env.banned_core) | set(self.avoid_covenants)
        passive_cands = [
            sid
            for sid in candidate_ids
            if sid in STRAT_META and (STRAT_META[sid][3] is None or STRAT_META[sid][3] not in blocked_covs)
        ]
        # 2.8.01 谢拉格语义：仅 band_kjerag2（不融信念·耶拉）会召唤强化版「不眠雪山」；
        # band_kjerag（雪域礼赠·休露丝）已改为纯经济策略且不再替换雪山巨人，保留正常评分！
        m_loaded_nm = self.model_loaded_path.name.lower() if self.model_loaded_path is not None else ""
        is_kjerag_mode = (self.focus_faction == "谢拉格") or ("kjerag" in m_loaded_nm) or ("谢拉格" in m_loaded_nm)
        kjerag_blocked = "谢拉格" in blocked_covs
        if is_kjerag_mode and not kjerag_blocked:
            if "band_kjerag2" in candidate_ids and (not preferred_ids or preferred_ids[0] == "band_kjerag2"):
                return "band_kjerag2", 10.0
            if not preferred_ids:
                preferred_ids = (
                    "band_kjerag2",
                    "band_ioleta",
                    "band_amedic",
                    "band_pith",
                    "band_kjerag",
                    "band_amiya",
                    "band_weakness",
                    "band_bonus",
                    "band_cannot",
                )
        if passive_cands:
            if len(passive_cands) == 1:
                return passive_cands[0], 1.0
            # 保存当前影子环境状态，临时切入 Turn-0 选策略态让 ONNX/老师给候选策略打真实分数
            prev_in_pick = bool(getattr(self.env, "in_strategy_pick", False))
            prev_cands = list(getattr(self.env, "strategy_candidates", []))
            prev_strat = str(getattr(self.env, "strategy_id", ""))
            prev_focus = self.env.focus_faction
            try:
                self.env.in_strategy_pick = True
                # 若专精阵营被 Ban 或主动避开，选策时同步降级为通才，避免阻塞 Astra/规则的动态选策
                if self.focus_faction and self.focus_faction in blocked_covs:
                    self.env.focus_faction = None
                else:
                    self.env.focus_faction = self.focus_faction
                # 若超过 3 个被动候选，先取优先度最高的 3 个对齐模型 3 候选槽位
                ranked_passive = list(passive_cands)
                if preferred_ids and len(ranked_passive) > 3:
                    ranked_passive.sort(key=lambda s: (0 if s in preferred_ids else 1, preferred_ids.index(s) if s in preferred_ids else 99))
                eval_cands = ranked_passive[:3]
                self.env.strategy_candidates = list(eval_cands)
                if self.avoid_covenants:
                    self.env.banned_core = set(self.env.banned_core) | self.avoid_covenants
                mask = self.env.action_mask()
                if self.session is None:
                    act = self.teacher.select_action(self.env)
                    idx = max(0, min(len(eval_cands) - 1, act - ACT_PICK_STRAT_START))
                    return eval_cands[idx], 1.0

                obs = self._build_model_obs()
                if mask.shape[0] > self.model_num_actions:
                    mask = mask[: self.model_num_actions]
                elif mask.shape[0] < self.model_num_actions:
                    mask = np.pad(mask, (0, self.model_num_actions - mask.shape[0]), constant_values=False)
                try:
                    logits, value = self.session.run(
                        None,
                        {"obs": obs[None, :], "action_mask": mask[None, :].astype(np.bool_)},
                    )
                except Exception as exc:
                    print(f"[StrongholdMAA 警告] ONNX 开局选策异常（已自动回退规则老师）：{exc}", flush=True)
                    self.session = None
                    self.model_loaded_path = None
                    self.is_v7_tile_model = False
                    self._sync_env_v7_mode()
                    act = self.teacher.select_action(self.env)
                    idx = max(0, min(len(eval_cands) - 1, act - ACT_PICK_STRAT_START))
                    return eval_cands[idx], 1.0
                scores = np.where(mask, logits[0], -1e9)
                # 仅在合法的候选策略槽位内选最高分（若同时在专精偏好池里给予温和 tie-break 引导）
                best_idx = 0
                best_sc = -1e9
                for ci, sid in enumerate(eval_cands):
                    a_id = ACT_PICK_STRAT_START + ci
                    sc = float(scores[a_id]) if a_id < scores.shape[0] else -1e9
                    if preferred_ids and sid in preferred_ids:
                        sc += 0.35
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = ci
                val = float(value[0]) if np.ndim(value) > 0 else float(value)
                return eval_cands[best_idx], val
            finally:
                self.env.in_strategy_pick = prev_in_pick
                self.env.strategy_candidates = prev_cands
                self.env.strategy_id = prev_strat
                self.env.focus_faction = prev_focus

        # 场上全是未建模主动策略时的兜底偏好（优先拜松/乌萨斯/通用强过渡策略，绝不卡死）
        fallback_order = (
            "band_closeout",
            "band_ursus",
            "band_jesica",
            "band_takecare",
            "band_high",
            "band_upgrade",
            "band_copy",
            "band_ducklord",
        )
        for fid in fallback_order:
            if fid in candidate_ids:
                return fid, 0.0
        return candidate_ids[0], 0.0

    def _sync_effective_bans(self) -> None:
        """合并本局真实 Ban 与主动避开阵营，同步更新 env.banned_core/banned_add 与 allowed_ops_by_tier。"""
        valid_core = set(self._match_banned_core) | set(self.avoid_covenants)
        valid_add = set(self._match_banned_add)
        self.env.banned_core = valid_core
        self.env.banned_add = valid_add
        for t in range(1, 7):
            allowed = []
            for op in self.env.catalog.ops_by_tier[t]:
                if op.core_covenants:
                    banned = all(c in valid_core for c in op.core_covenants)
                elif op.additional_covenants:
                    banned = all(c in valid_add for c in op.additional_covenants)
                else:
                    banned = False
                if not banned:
                    allowed.append(op)
            self.env.allowed_ops_by_tier[t] = allowed or list(self.env.catalog.ops_by_tier[t])

    def set_avoid_covenants(self, covenants: Any) -> None:
        """设置实机自动避开的核心阵营（默认为空集；显式传入时同步点亮观测 Ban 灯并在买牌掩码层硬拦截）。"""
        core_set = set(self.env.catalog.core_covenants)
        if covenants is None:
            valid = set()
        elif isinstance(covenants, str):
            raw = [x.strip() for x in covenants.replace("，", ",").split(",") if x.strip()]
            valid = {c for c in raw if c in core_set}
        elif isinstance(covenants, (list, tuple, set, frozenset)):
            valid = {str(c).strip() for c in covenants if str(c).strip() in core_set}
        else:
            return
        self.avoid_covenants = set() if self.model_only else valid
        self._sync_effective_bans()
        self._sync_pivot_teacher_avoid()

    def set_banned_covenants(self, banned_core: set[str], banned_add: set[str] | None = None) -> None:
        """将实机读取到的本局 Ban 阵营同步进影子环境（独立保存本局真实 Ban 并自动合并避开阵营）。"""
        self._match_banned_core = {c for c in banned_core if c in self.env.catalog.core_covenants}
        self._match_banned_add = {c for c in (banned_add or set()) if c in self.env.catalog.additional_covenants}
        self._sync_effective_bans()

    def _refresh_wave_preview(self, round_num: int, enemy_key: str | None = None) -> None:
        """同回合沿用预览。若有实际敌人 ID，优先按该 ID 缩小候选范围。"""
        r_clamped = max(1, min(15, int(round_num)))
        if self._preview_round != r_clamped or self.env.current_preview is None or enemy_key:
            spawns, preview = self.env.catalog.waves.forecast_wave(r_clamped, enemy_key)
            self.env.current_spawns = spawns
            self.env.current_preview = preview
            self._enemy_preview_known = bool(enemy_key and any(s.enemy.key == enemy_key for s in spawns))
            self._preview_round = r_clamped

    def begin_rest_turn(self, round_num: int | None = None) -> None:
        """每次进入新休整回合时重置影子环境回合内步数与刷新计数器，防止多回合累加触发 45 步/12 刷上限锁死中后期！"""
        r_parsed = _safe_int(round_num)
        r_in = max(1, min(15, r_parsed)) if r_parsed is not None else None
        if r_in is not None and "round" in self._override_locked_fields:
            unlock_ceil = max(self._override_round or 0, self._override_ocr_round or 0)
            if r_in <= unlock_ceil:
                if self._override_round is not None and r_in <= self._override_round:
                    if self._override_ocr_round is None:
                        self._override_ocr_round = r_in
                    elif self._override_ocr_round > self._override_round:
                        self._override_ocr_round = self._override_round
                self.last_decision = {}
                self.env.done = False
                self.env.steps_this_round = 0
                self.env.refreshes_this_round = 0
                self.env.in_strategy_pick = False
                self.upgrade_blocked_round = None
                self._last_live_hand_full = False
                if hasattr(self.env, "paid_refreshes_this_round"):
                    self.env.paid_refreshes_this_round = 0
                if hasattr(self.env, "freeze_toggles_this_shop"):
                    self.env.freeze_toggles_this_shop = 0
                if hasattr(self.env, "_closeout_used_this_round"):
                    self.env._closeout_used_this_round = False
                if hasattr(self.env, "_kjerag_discounted_this_round"):
                    self.env._kjerag_discounted_this_round = False
                return
            self.clear_memory_override()

        if r_in is not None and r_in < self._last_synced_round:
            # 检测到开启了新一局（回合数回退），完整重置影子环境并保留策略、专精阵营与避开名单（清空随机假 Ban！）
            self.clear_memory_override()
            prev_strat = getattr(self.env, "strategy_id", None)
            prev_avoid = set(self.avoid_covenants)
            prev_focus = self.focus_faction
            self._reset_shadow_env()
            if prev_strat:
                self.set_strategy(prev_strat)
            self.set_focus_faction(prev_focus)
            self.set_banned_covenants(set(), set())
            self.set_avoid_covenants(prev_avoid)
            self._upg_cache = None
            self.upgrade_blocked_round = None
            self._last_live_hand_full = False
            self._preview_round = 0
            if self.pivot_mode is not None:
                self._reset_pivot_state()
                self._pivot_last_round_seen = r_in
        elif r_in is not None and r_in > self._last_synced_round:
            if self._override_round is not None:
                unlock_ceil = max(
                    self._override_round,
                    (self._override_ocr_round or 0) if "round" in self._override_locked_fields else 0,
                )
                if r_in > unlock_ceil:
                    self.clear_memory_override()
            # 跨回合同步估算被动休整/战斗叠层（含折桠/乌啾转永久乌萨斯层），避免影子环境整局 0 层误导模型在低本死刷！
            self._advance_shadow_layers(r_in - self._last_synced_round)
        self.env.done = False
        self.last_decision = {}
        self.env.steps_this_round = 0
        self.env.refreshes_this_round = 0
        if hasattr(self.env, "paid_refreshes_this_round"):
            self.env.paid_refreshes_this_round = 0
        if hasattr(self.env, "freeze_toggles_this_shop"):
            self.env.freeze_toggles_this_shop = 0
        if hasattr(self.env, "_closeout_used_this_round"):
            self.env._closeout_used_this_round = False
        if hasattr(self.env, "_kjerag_discounted_this_round"):
            self.env._kjerag_discounted_this_round = False
        if r_in is not None and "round" not in self._override_locked_fields:
            self._last_synced_round = r_in
            self._refresh_wave_preview(r_in)

    def _reset_shadow_env(self) -> None:
        self.last_decision = {}
        self.env.reset(seed=2026)
        if self.env.in_strategy_pick:
            self.env.step(ACT_PICK_STRAT_START)
        # 初始化策略会发模拟商店卡。未识别或未手动指定的槽位不能进入实机购买候选。
        self.env.shop = [
            ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True)
            for s in range(SHOP_SLOTS)
        ]

    def reset_for_new_match(self) -> None:
        """实机一局结算后调用：完整重置影子环境（保留专精阵营与避开名单，清空上局策略/Ban/升本缓存）。"""
        self.clear_memory_override()
        self._override_ocr_round = None
        self._last_live_ocr_round = 0
        prev_avoid = set(self.avoid_covenants)
        prev_focus = self.focus_faction
        self._reset_shadow_env()
        self.set_focus_faction(prev_focus)
        self.set_avoid_covenants(prev_avoid)
        self.set_banned_covenants(set(), set())
        self._upg_cache = None
        self.upgrade_blocked_round = None
        self._last_live_hand_full = False
        self._last_synced_round = 1
        self._preview_round = 0
        self._refresh_wave_preview(1)
        if self.pivot_mode is not None:
            self._reset_pivot_state()

    def clear_memory_override(self, fields: Any = None) -> None:
        """解除全部或指定的记忆覆盖锁，允许后续 OCR 正常同步。"""
        if fields is None:
            self._override_locked_fields.clear()
            self._override_round = None
            self._override_ocr_round = None
            return
        if isinstance(fields, str):
            fields_iter = [fields]
        elif isinstance(fields, (list, tuple, set, frozenset)):
            fields_iter = fields
        else:
            return
        for f in fields_iter:
            self._override_locked_fields.discard(str(f))
        if "round" not in self._override_locked_fields:
            self._override_ocr_round = None
        if not self._override_locked_fields:
            self._override_round = None
            self._override_ocr_round = None

    def _parse_equip_item(self, item: Any) -> EquipInst | None:
        """解析手动覆盖或快照中的单件装备（支持字符串或 {name, elite}，自动识别末尾 '★' 精锐标记）。"""
        eq_name = ""
        eq_elite = False
        if isinstance(item, str):
            eq_name = item.strip()
        elif isinstance(item, dict):
            eq_name = str(item.get("name") or "").strip()
            eq_elite = bool(item.get("elite", False))
        if eq_name.endswith("★"):
            eq_name = eq_name[:-1].strip()
            eq_elite = True
        if not eq_name:
            return None
        eq_spec = self.env.catalog.equipments.get(eq_name)
        if eq_spec is None:
            return None
        return EquipInst(spec=eq_spec, elite=eq_elite)

    def apply_memory_override(self, override: dict[str, Any]) -> dict[str, Any]:
        """
        将前端或热同步通道传入的记忆修正原子写入影子环境，并按当前回合加锁防同回合 OCR 冲刷：
          依赖顺序：map_id -> round -> 标量(money/level/hp/upgrade_cost/refresh_cost/free_refreshes/frozen/deploy_cap)
                   -> strategy_id -> avoid_covenants / banned_core / banned_add -> layers
                   -> board（含 last_placement 重建，不调 _auto_select_roster）-> bench -> equip_bag -> shop。
        """
        if not isinstance(override, dict):
            raise TypeError("override must be a dict")

        had_round_lock = "round" in self._override_locked_fields
        eff_prev_ocr = max(
            int(self._override_ocr_round or 0),
            int(self._last_live_ocr_round or 0),
        )
        for clr_key in ("clear_override", "unlock"):
            clr_val = override.get(clr_key)
            if clr_val:
                self.clear_memory_override(None if isinstance(clr_val, bool) else clr_val)

        has_round_in_ovr = (override.get("round") is not None) or (override.get("round_num") is not None)
        if (
            (not has_round_in_ovr)
            and ("round" not in self._override_locked_fields)
            and had_round_lock
            and eff_prev_ocr > 0
        ):
            r_restore = max(1, min(15, int(eff_prev_ocr)))
            self.env.round_num = r_restore
            self._last_synced_round = r_restore
            self._refresh_wave_preview(r_restore)
            self._override_round = r_restore if self._override_locked_fields else None

        # 1. map_id
        if override.get("map_id") is not None:
            mid = str(override["map_id"]).strip()
            if mid in self.env.catalog.maps:
                self.env.map_data = self.env.catalog.maps[mid]
                self._override_locked_fields.add("map_id")

        # 2. round / round_num
        r_raw = override.get("round") if override.get("round") is not None else override.get("round_num")
        r_val = _safe_int(r_raw)
        if r_val is not None:
            if self._override_ocr_round is None and self._last_synced_round > 0:
                self._override_ocr_round = int(self._last_synced_round)
            r_clamped = max(1, min(15, r_val))
            self.env.round_num = r_clamped
            self._last_synced_round = r_clamped
            self.env.done = False
            self._refresh_wave_preview(r_clamped)
            self._override_locked_fields.add("round")

        # 3. 标量状态
        m_val = _safe_int(override.get("money"))
        if m_val is not None:
            self.env.money = max(0, m_val)
            self._override_locked_fields.add("money")
        lv_val = _safe_int(override.get("level"))
        if lv_val is not None:
            self.env.level = max(1, min(6, lv_val))
            self._override_locked_fields.add("level")
        hp_parsed = _safe_int(override.get("hp"))
        if hp_parsed is not None:
            hp_val = max(0, hp_parsed)
            self.env.hp = hp_val
            if hp_val > self.env.max_hp:
                self.env.max_hp = hp_val
            self._override_locked_fields.add("hp")
        uc_parsed = _safe_int(override.get("upgrade_cost"))
        if uc_parsed is not None:
            uc_val = max(0, uc_parsed)
            self.env.upgrade_cost = uc_val
            self._upg_cache = (int(self.env.round_num), int(self.env.level), uc_val)
            if self.upgrade_blocked_round == self.env.round_num:
                self.upgrade_blocked_round = None
            self._override_locked_fields.add("upgrade_cost")
        rc_val = _safe_int(override.get("refresh_cost"))
        if rc_val is not None:
            self.env.refresh_cost = max(0, rc_val)
            self._override_locked_fields.add("refresh_cost")
        fr_val = _safe_int(override.get("free_refreshes"))
        if fr_val is not None:
            self.env.free_refreshes = max(0, fr_val)
            self._override_locked_fields.add("free_refreshes")
        if override.get("frozen") is not None:
            self.env.frozen = bool(override["frozen"])
            self._override_locked_fields.add("frozen")
        dc_val = _safe_int(override.get("deploy_cap"))
        if dc_val is not None:
            self.env._deploy_cap = max(1, min(12, dc_val))
            self._override_locked_fields.add("deploy_cap")

        # 4. strategy_id
        if override.get("strategy_id") is not None:
            sid = str(override["strategy_id"]).strip()
            if sid == "":
                self.env.strategy_id = ""
                self.env.in_strategy_pick = False
                self._override_locked_fields.add("strategy_id")
            elif sid in VALID_STRATEGY_IDS:
                self.set_strategy(sid)
                self._override_locked_fields.add("strategy_id")

        # 5. avoid_covenants / banned_core / banned_add
        _valid_set_types = (str, list, tuple, set, frozenset)
        raw_avoid = override.get("avoid_covenants")
        if "avoid_covenants" in override and raw_avoid is not None and isinstance(raw_avoid, _valid_set_types):
            self.set_avoid_covenants(raw_avoid)
            self._override_locked_fields.add("avoid_covenants")

        def _parse_str_set(raw_val: Any) -> set[str]:
            if isinstance(raw_val, str):
                return {x.strip() for x in raw_val.replace("，", ",").split(",") if x.strip()}
            return {str(x).strip() for x in raw_val if str(x).strip()}

        has_bc = (
            "banned_core" in override
            and override["banned_core"] is not None
            and isinstance(override["banned_core"], _valid_set_types)
        )
        has_ba = (
            "banned_add" in override
            and override["banned_add"] is not None
            and isinstance(override["banned_add"], _valid_set_types)
        )
        if has_bc or has_ba:
            new_bc = _parse_str_set(override["banned_core"]) if has_bc else set(self._match_banned_core)
            new_ba = _parse_str_set(override["banned_add"]) if has_ba else set(self._match_banned_add)
            self.set_banned_covenants(new_bc, new_ba)
            if has_bc:
                self._override_locked_fields.add("banned_core")
            if has_ba:
                self._override_locked_fields.add("banned_add")

        # 6. layers
        if override.get("layers") is not None and isinstance(override["layers"], dict):
            if override.get("layers_replace"):
                for cov in self.env.layers:
                    self.env.layers[cov] = 0
            for cov, cnt in override["layers"].items():
                cov_name = str(cov).strip()
                cnt_val = _safe_int(cnt)
                if cov_name in self.env.catalog.cov_index and cnt_val is not None:
                    self.env.layers[cov_name] = max(0, cnt_val)
            self._override_locked_fields.add("layers")
            self._sync_layer_milestones()

        # 7. board（不调用 _auto_select_roster，直接重建 env.board 与 env.last_placement）
        _facing_alias = {
            "right": "right",
            "r": "right",
            "右": "right",
            "left": "left",
            "l": "left",
            "左": "left",
            "down": "down",
            "d": "down",
            "下": "down",
            "up": "up",
            "u": "up",
            "上": "up",
        }
        raw_board = override.get("board")
        if isinstance(raw_board, (list, tuple)):
            new_board: list[UnitInst] = []
            placed_units: list[PlacedUnit] = []
            for entry in raw_board:
                if not isinstance(entry, dict):
                    continue
                if "occupied" in entry and not entry.get("occupied"):
                    continue
                op_name = str(entry.get("name") or "").strip()
                if not op_name:
                    continue
                spec = self.env.catalog.operators.get(op_name)
                if spec is None:
                    continue
                elite = bool(entry.get("elite", False))
                eq_insts: list[EquipInst] = []
                raw_eqs = entry.get("equips")
                if isinstance(raw_eqs, (list, tuple)):
                    for eq_raw in raw_eqs:
                        eq_obj = self._parse_equip_item(eq_raw)
                        if eq_obj is not None:
                            eq_insts.append(eq_obj)
                            if len(eq_insts) >= MAX_EQUIPS_PER_UNIT:
                                break
                u = UnitInst(spec=spec, elite=elite, equips=eq_insts)
                new_board.append(u)

                col = _safe_int(entry.get("col"))
                row = _safe_int(entry.get("row"))
                if col is not None and row is not None:
                    tile = self.env.map_data.tiles.get((col, row))
                    if tile is not None:
                        raw_f = str(entry.get("facing") or "right").strip().lower()
                        facing = _facing_alias.get(raw_f, "right")
                        if facing not in FACINGS:
                            facing = "right"
                        cs = u.to_combat_spec()
                        atk_cells = compute_attack_cells(col, row, cs.range_offsets, facing)
                        sk_atk_cells = (
                            compute_attack_cells(col, row, cs.skill_range_offsets, facing)
                            if cs.skill_range_offsets
                            else frozenset()
                        )
                        placed_units.append(
                            PlacedUnit(
                                unit=cs,
                                col=col,
                                row=row,
                                facing=facing,
                                is_high=tile.is_high,
                                attack_cells=atk_cells,
                                is_sealed_ground=tile.is_sealed_ground,
                                special_terrain=tile.special_terrain,
                                skill_attack_cells=sk_atk_cells,
                            )
                        )
            self.env.board = new_board
            self.env.last_placement = TacticalPlacer.summarize_placements(self.env.map_data, placed_units)
            self._override_locked_fields.add("board")

        # 8. bench（按 slot 排序，跳过空名/未占槽，截断至 BENCH_CAPACITY，不调用 _auto_select_roster）
        raw_bench = override.get("bench")
        if isinstance(raw_bench, (list, tuple)):
            bench_items = list(raw_bench)
            if any(isinstance(x, dict) and x.get("slot") is not None for x in bench_items):
                bench_items.sort(key=_slot_sort_key)
            new_bench: list[UnitInst] = []
            for entry in bench_items:
                if not isinstance(entry, dict):
                    continue
                if "occupied" in entry and not entry.get("occupied"):
                    continue
                op_name = str(entry.get("name") or "").strip()
                if not op_name:
                    continue
                spec = self.env.catalog.operators.get(op_name)
                if spec is None:
                    continue
                elite = bool(entry.get("elite", False))
                eq_insts = []
                raw_eqs = entry.get("equips")
                if isinstance(raw_eqs, (list, tuple)):
                    for eq_raw in raw_eqs:
                        eq_obj = self._parse_equip_item(eq_raw)
                        if eq_obj is not None:
                            eq_insts.append(eq_obj)
                            if len(eq_insts) >= MAX_EQUIPS_PER_UNIT:
                                break
                new_bench.append(UnitInst(spec=spec, elite=elite, equips=eq_insts))
                if len(new_bench) >= BENCH_CAPACITY:
                    break
            self.env.bench = new_bench
            self._override_locked_fields.add("bench")

        # 9. equip_bag（按 slot 排序，跳过空名/未占槽，截断至 EQUIP_BAG_CAPACITY）
        raw_bag = override.get("equip_bag")
        if isinstance(raw_bag, (list, tuple)):
            bag_items = list(raw_bag)
            if any(isinstance(x, dict) and x.get("slot") is not None for x in bag_items):
                bag_items.sort(key=_slot_sort_key)
            new_bag: list[EquipInst] = []
            for entry in bag_items:
                if not isinstance(entry, (dict, str)):
                    continue
                if isinstance(entry, dict) and "occupied" in entry and not entry.get("occupied"):
                    continue
                eq_obj = self._parse_equip_item(entry)
                if eq_obj is not None:
                    new_bag.append(eq_obj)
                    if len(new_bag) >= EQUIP_BAG_CAPACITY:
                        break
            self.env.equip_bag = new_bag
            self._override_locked_fields.add("equip_bag")

        # 10. shop（对齐 6 槽，支持 cost/price/bought/kind）
        raw_shop = override.get("shop")
        if isinstance(raw_shop, (list, tuple)):
            if (
                override.get("shop_replace")
                or (len(raw_shop) == 0 and override.get("shop_replace") is not False)
                or len(self.env.shop) != SHOP_SLOTS
            ):
                new_shop = [
                    ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True)
                    for s in range(SHOP_SLOTS)
                ]
            else:
                new_shop = [
                    ShopCard(
                        slot=s,
                        kind=c.kind,
                        name=c.name,
                        tier=c.tier,
                        price=c.price,
                        bought=c.bought,
                        op_spec=c.op_spec,
                        eq_spec=c.eq_spec,
                    )
                    for s, c in enumerate(self.env.shop[:SHOP_SLOTS])
                ]
            shop_entries = list(raw_shop)
            for entry in shop_entries:
                if not isinstance(entry, dict) or entry.get("slot") is None:
                    continue
                slot = _safe_int(entry.get("slot"))
                if slot is None or not (0 <= slot < SHOP_SLOTS):
                    continue
                card_name = str(entry.get("name") or "").strip()
                is_bought = bool(entry.get("bought", False)) or not card_name
                if is_bought:
                    new_shop[slot] = ShopCard(slot=slot, kind="operator", name="", tier=1, price=99, bought=True)
                    continue
                raw_kind = str(entry.get("kind") or "auto").strip().lower()
                raw_cost = entry.get("cost") if entry.get("cost") is not None else entry.get("price")
                parsed_cost = _safe_int(raw_cost)
                op_spec = self.env.catalog.operators.get(card_name) if raw_kind != "equipment" else None
                eq_spec = self.env.catalog.equipments.get(card_name) if raw_kind != "operator" else None
                if raw_kind == "equipment" or (raw_kind == "auto" and op_spec is None and eq_spec is not None):
                    if eq_spec is not None:
                        eq_default_price = int(getattr(eq_spec, "price", 0) or 0) or EQ_PRICE_BY_TIER.get(eq_spec.tier, eq_spec.tier)
                        price = parsed_cost if parsed_cost is not None else eq_default_price
                        new_shop[slot] = ShopCard(
                            slot=slot,
                            kind="equipment",
                            name=eq_spec.name,
                            tier=eq_spec.tier,
                            price=max(0, price),
                            bought=False,
                            eq_spec=eq_spec,
                        )
                    else:
                        new_shop[slot] = ShopCard(slot=slot, kind="operator", name="", tier=1, price=99, bought=True)
                elif op_spec is not None:
                    if parsed_cost is not None:
                        price = parsed_cost
                    elif op_spec.name in SPECIAL_ONE_GOLD_OPS:
                        price = 1
                    else:
                        price = OP_PRICE_BY_TIER.get(op_spec.tier, 3)
                    new_shop[slot] = ShopCard(
                        slot=slot,
                        kind="operator",
                        name=op_spec.name,
                        tier=op_spec.tier,
                        price=max(0, price),
                        bought=False,
                        op_spec=op_spec,
                    )
                else:
                    new_shop[slot] = ShopCard(slot=slot, kind="operator", name="", tier=1, price=99, bought=True)
            self.env.shop = new_shop
            self._override_locked_fields.add("shop")

        if self._override_locked_fields:
            self._override_round = int(self.env.round_num)

        return {
            "ok": True,
            "round": int(self.env.round_num),
            "money": int(self.env.money),
            "level": int(self.env.level),
            "hp": int(self.env.hp),
            "upgrade_cost": int(self.env.upgrade_cost),
            "refresh_cost": int(self.env.refresh_cost),
            "free_refreshes": int(self.env.free_refreshes),
            "frozen": bool(self.env.frozen),
            "deploy_cap": int(self.env.deploy_cap),
            "strategy_id": str(self.env.strategy_id),
            "map_id": str(self.env.map_data.map_id),
            "banned_core": sorted(self.env.banned_core),
            "banned_add": sorted(self.env.banned_add),
            "avoid_covenants": sorted(self.avoid_covenants),
            "layers": {k: int(v) for k, v in self.env.layers.items() if int(v) > 0},
            "board_count": len(self.env.board),
            "bench_count": len(self.env.bench),
            "equip_count": len(self.env.equip_bag),
            "shop_count": sum(1 for c in self.env.shop if not c.bought and c.name),
            "locked_fields": sorted(self._override_locked_fields),
            "override_round": self._override_round,
        }

    def _sync_layer_milestones(self) -> None:
        """同步盟约层数里程碑（远见80/150减费、奇迹100保底等），且不向实机装备袋虚构合成随机装备。"""
        env = self.env
        if not hasattr(env, "_update_layer_milestones"):
            return
        if hasattr(env, "_victoria_hammers_given"):
            env._victoria_hammers_given = max(
                int(getattr(env, "_victoria_hammers_given", 0) or 0),
                int(env.layers.get("维多利亚", 0) or 0) // 25,
            )
        if hasattr(env, "_kjerag_ices_given"):
            env._kjerag_ices_given = max(
                int(getattr(env, "_kjerag_ices_given", 0) or 0),
                int(env.layers.get("谢拉格", 0) or 0) // 100,
            )
        env._update_layer_milestones()

    def _advance_shadow_layers(self, rounds_elapsed: int) -> None:
        """实机进入下一回合时，按影子阵容估算上回合休整与战斗产生的盟约层数增量。"""
        if "layers" in self._override_locked_fields:
            return
        steps = max(1, min(3, int(rounds_elapsed)))
        # 叠层按刚打完的真实阵容结算。重新选人会把上一回合弹回的干员虚记上场。
        for _ in range(steps):
            counts = self.env._covenant_counts()
            active = dict(self.env._active_covenants(counts))
            active_set = set(active.keys())
            if not active_set:
                continue
            self.env._apply_stack_rules("rest", self.env._all_units(), active_set)
            self.env._apply_stack_rules("combat", self.env.board, active_set)
            if "乌萨斯" in active:
                ursus_cnt = sum(1 for u in self.env.board if "乌萨斯" in u.spec.core_covenants or "调和" in u.spec.all_covenants)
                conv = 0
                for u in self.env.board:
                    if u.spec.name == "折桠":
                        conv += 4 if u.elite else 2
                    elif u.spec.name == "乌啾":
                        conv += (2 if u.elite else 1) * max(1, ursus_cnt)
                if conv > 0:
                    self.env.layers["乌萨斯"] = self.env.layers.get("乌萨斯", 0) + min(24, conv)
        self._sync_layer_milestones()

    def sync_live_state(
        self,
        state: LiveScreenState,
        map_id: str | None = None,
        banned_core: set[str] | None = None,
        banned_add: set[str] | None = None,
    ) -> None:
        """将实机识别到的回合/资金/等级/冻结/Ban 阵营/商店 6 卡同步到影子环境（尊重同回合手动覆盖锁）。"""
        eff_round = (
            15
            if getattr(state, "is_question_round", False) and state.round_num is None
            else state.round_num
        )
        if self._override_round is not None and eff_round is not None:
            r_in = max(1, min(15, int(eff_round)))
            if "round" not in self._override_locked_fields:
                if r_in != self._override_round:
                    self.clear_memory_override()
            else:
                unlock_ceil = max(self._override_round, self._override_ocr_round or 0)
                if r_in <= self._override_round:
                    if self._override_ocr_round is None:
                        self._override_ocr_round = r_in
                    elif self._override_ocr_round > self._override_round:
                        self._override_ocr_round = self._override_round
                elif r_in > unlock_ceil:
                    self.clear_memory_override()
        if eff_round is not None:
            r_live_in = max(1, min(15, int(eff_round)))
            if "round" in self._override_locked_fields:
                self._last_live_ocr_round = max(self._last_live_ocr_round, r_live_in)
            else:
                self._last_live_ocr_round = r_live_in

        if banned_core is not None or banned_add is not None:
            use_bc = (
                self._match_banned_core
                if "banned_core" in self._override_locked_fields
                else (banned_core if banned_core is not None else self._match_banned_core)
            )
            use_ba = (
                self._match_banned_add
                if "banned_add" in self._override_locked_fields
                else (banned_add if banned_add is not None else self._match_banned_add)
            )
            self.set_banned_covenants(use_bc, use_ba)
        if map_id and map_id in self.env.catalog.maps and "map_id" not in self._override_locked_fields:
            self.env.map_data = self.env.catalog.maps[map_id]
        if eff_round is not None and "round" not in self._override_locked_fields:
            if eff_round != self._last_synced_round:
                self.begin_rest_turn(eff_round)
            self.env.round_num = max(1, min(15, int(eff_round)))
            self._refresh_wave_preview(self.env.round_num, getattr(state, "wave_enemy_key", None))
        live_layers = getattr(state, "covenant_layers", None)
        if isinstance(live_layers, dict) and live_layers and "layers" not in self._override_locked_fields:
            for cov_k, cov_v in live_layers.items():
                if cov_k in self.env.catalog.cov_index:
                    self.env.layers[cov_k] = max(0, int(cov_v))
        self._sync_layer_milestones()
        # 防御性兜底：影子环境永远不因单回合未调 ACT_END 而在实机中后期被 45 步上限锁死
        self.env.done = False
        if self.env.steps_this_round >= 38:
            self.env.steps_this_round = 0
        if state.money is not None and "money" not in self._override_locked_fields:
            self.env.money = max(0, state.money)
        if state.level is not None and "level" not in self._override_locked_fields:
            self.env.level = max(1, min(6, state.level))
        if state.upgrade_cost is not None and "upgrade_cost" not in self._override_locked_fields:
            if not getattr(state, "upgrade_pending", False):
                new_cost = max(0, int(state.upgrade_cost))
                cur_rl = (int(self.env.round_num), int(self.env.level))
                if (
                    self._upg_cache is not None
                    and (self._upg_cache[0], self._upg_cache[1]) == cur_rl
                    and self._upg_cache[2] >= 1
                    and new_cost < self._upg_cache[2] - 3
                ):
                    print(
                        f"  [升本费纠偏] 读到 {new_cost} 金疑似误读，沿用 {self._upg_cache[2]} 金",
                        flush=True,
                    )
                    self.env.upgrade_cost = self._upg_cache[2]
                else:
                    self.env.upgrade_cost = new_cost
                    self._upg_cache = (cur_rl[0], cur_rl[1], new_cost)
        if state.refresh_cost is not None and "refresh_cost" not in self._override_locked_fields:
            self.env.refresh_cost = max(0, state.refresh_cost)
        if "free_refreshes" not in self._override_locked_fields:
            self.env.free_refreshes = max(0, state.free_refreshes)
        if state.frozen is not None and "frozen" not in self._override_locked_fields:
            self.env.frozen = state.frozen
        self._last_live_hand_full = bool(getattr(state, "hand_full", False))

        # 同步商店 6 卡位（支持晋升 0 元 3 选 1 弹窗与 OCR 真实卡面标价；非晋升弹窗下 0 金误读统一回退官方默认价）
        if (state.shop_expanded or state.in_promo_pick) and "shop" not in self._override_locked_fields:
            new_shop: list[ShopCard] = []
            for s in range(SHOP_SLOTS):
                rd = state.shop_cards.get(s)
                if rd is None or rd.bought:
                    new_shop.append(ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True))
                elif rd.kind == "equipment" and rd.name in self.env.catalog.equipments:
                    eq = self.env.catalog.equipments[rd.name]
                    eq_official = int(getattr(eq, "price", 0) or 0) or EQ_PRICE_BY_TIER.get(eq.tier, eq.tier)
                    eq_price = 0 if state.in_promo_pick else eq_official
                    new_shop.append(ShopCard(slot=s, kind="equipment", name=eq.name, tier=eq.tier, price=eq_price, eq_spec=eq))
                elif rd.name in self.env.catalog.operators:
                    op = self.env.catalog.operators[rd.name]
                    # 晋升免费三选一强制 0 金；常规商店严格锁定 2.8.01 官方基准原价，减费统一由 env._effective_card_price() 计算，
                    # 彻底杜绝 OCR 错读/跨卡吸价把 3 金干员压成 1–2 金（导致「2 块钱去买 3 块钱」）或对远见/雪域折后价二次重复打折！
                    if state.in_promo_pick:
                        op_price = 0
                    elif op.name in SPECIAL_ONE_GOLD_OPS:
                        op_price = 1
                    else:
                        op_price = OP_PRICE_BY_TIER.get(op.tier, 3)
                    new_shop.append(ShopCard(slot=s, kind="operator", name=op.name, tier=op.tier, price=op_price, op_spec=op))
                    # 若某单核心阵营干员实际出现在商店中且不在主动避开名单内，说明该核心阵营本局未被 Ban，自动纠偏！
                    if (
                        "banned_core" not in self._override_locked_fields
                        and len(op.core_covenants) == 1
                        and op.core_covenants[0] in self.env.banned_core
                        and op.core_covenants[0] not in self.avoid_covenants
                    ):
                        self._match_banned_core.discard(op.core_covenants[0])
                        self._sync_effective_bans()
                else:
                    new_shop.append(ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True))
            if state.in_promo_pick:
                if self.env._saved_shop_before_promo is None:
                    self.env._saved_shop_before_promo = list(self.env.shop)
            else:
                self.env._saved_shop_before_promo = None
            self.env.shop = new_shop

    @staticmethod
    def _adapt_obs_for_model(obs: np.ndarray, target_dim: int) -> np.ndarray:
        """
        安全对齐观测向量维度：
          - V6/V6.2 (879 维) 模型：原生 879 维 100% 直通；
          - 旧版 V5 (335 维) 模型：按段结构化降维（90 全局/盟约/阵容 + 6*14 商店 + 10*6 整备 + 101 地图/策略），
            同时把 999 层归一化还原回 V5 的 80 层归一化比例，彻底杜绝暴力截断导致特征错位！
        """
        if obs.shape[0] == target_dim:
            return obs
        if obs.shape[0] == 879 and target_dim in (265, 335):
            head = obs[:90].copy()
            # 还原全局总叠层与 26 盟约叠层到 V5 的 80 层/200 层尺度
            head[13] = min(1.0, float(head[13]) * (999.0 / 200.0))
            head[52:78] = np.minimum(1.0, head[52:78] * (999.0 / 80.0))
            shop_v5 = np.concatenate([obs[90 + s * 48 : 90 + s * 48 + 14] for s in range(6)])
            bench_base = 90 + 6 * 48
            bench_v5 = np.concatenate([obs[bench_base + i * 40 : bench_base + i * 40 + 6] for i in range(10)])
            tail = obs[bench_base + 10 * 40 :]  # 31(地图/波次/装备/反馈) + 70(策略) = 101
            v5_obs = np.concatenate([head, shop_v5, bench_v5, tail]).astype(np.float32)
            return v5_obs[:target_dim]
        if obs.shape[0] > target_dim:
            return obs[:target_dim]
        return np.pad(obs, (0, target_dim - obs.shape[0]))

    def _apply_avoid_mask(self, mask: np.ndarray) -> np.ndarray:
        """双保险动作屏蔽：常规商店中屏蔽纯属「自动避开阵营」的干员卡位，并过滤实机无效冻结点击！"""
        filtered = mask.copy()
        if self.avoid_covenants and not self.env.in_promo_shop:
            for s in range(min(SHOP_SLOTS, len(self.env.shop))):
                act = ACT_BUY_START + s
                if not filtered[act]:
                    continue
                card = self.env.shop[s]
                if card.kind == "operator" and card.op_spec is not None:
                    cores = card.op_spec.core_covenants
                    if cores and all(c in self.avoid_covenants for c in cores):
                        filtered[act] = False
        # 统一禁止购买与穿戴「投机骰子」（会替换开局策略并卡死自动托管）
        if not self.env.in_promo_shop:
            for s in range(min(SHOP_SLOTS, len(self.env.shop))):
                act = ACT_BUY_START + s
                if act < filtered.shape[0] and filtered[act]:
                    card = self.env.shop[s]
                    if card.kind == "equipment" and card.name in BANNED_EQUIPS:
                        filtered[act] = False
        if self.env.equip_bag and all(e.spec.name in BANNED_EQUIPS for e in self.env.equip_bag):
            if ACT_EQUIP_DPS < filtered.shape[0]:
                filtered[ACT_EQUIP_DPS] = False
            if ACT_EQUIP_TANK < filtered.shape[0]:
                filtered[ACT_EQUIP_TANK] = False
        if self.env.frozen and not self.env.in_promo_shop:
            filtered[ACT_REFRESH] = False
        # 实机去噪：屏蔽无意义的冻结开关（商店无未买卡、已冻结防重复解冻、或手里资金 >= 4 仍在大买特刷时冻了马上会被刷掉）
        if ACT_FREEZE < filtered.shape[0] and filtered[ACT_FREEZE]:
            has_unbought = any((not c.bought) and c.name for c in self.env.shop)
            if (not has_unbought) or self.env.frozen or self.env.money >= 4:
                filtered[ACT_FREEZE] = False
        return filtered if filtered.any() else mask

    def block_upgrade_this_round(self) -> None:
        """实机升本失败时在本回合剩余步骤内封锁升本动作，避免无效连点。"""
        self.upgrade_blocked_round = int(self.env.round_num)

    def remove_shadow_unit(self, name: str, *, from_bench: bool = False, elite: bool | None = None) -> bool:
        """实机满员换人卖掉场上干员时，同步从影子环境移除该干员并退回装备，避免影子残留误导后续搜卡。"""
        if not name:
            return False
        # 实机腾位只可能出售整备区实例，不能删除同名场上干员或提前自动补位。
        containers = (self.env.bench,) if from_bench else (self.env.board, self.env.bench)
        for container in containers:
            matches = [u for u in container if u.spec.name == name
                       and (elite is None or bool(u.elite) == elite)]
            if matches:
                target = min(matches, key=lambda u: 1 if u.elite else 0)
                container.remove(target)
                for eq_u in target.equips:
                    if len(self.env.equip_bag) < EQUIP_BAG_CAPACITY:
                        self.env.equip_bag.append(eq_u)
                if not from_bench:
                    self.env._auto_select_roster()
                return True
        return False

    def sync_verified_board_cell(
        self,
        *,
        old_name: str = "",
        new_name: str = "",
        elite: bool | None = None,
        equips: list[str] | None = None,
        bounce_to_bench: bool = False,
    ) -> bool:
        """
        根据回合末实机点格详情核验结果，将影子环境的场上/整备阵容纠正为真实状态：
          - 名字一致：仅按实测补齐精锐态与装备；
          - 实测为空 (old_name -> "")：从 env.board 移除误记干员（部署/换人弹回时优先放回 env.bench 保留总数）；
          - 名字不符或撤移未生效 (old_name -> new_name)：移出旧误记干员，优先从 env.bench 迁出真实干员上场，
            无匹配时按图鉴补建，全程尊重手动 board 锁定。
        """
        if "board" in self._override_locked_fields:
            return False
        old_nm = str(old_name or "").strip()
        new_nm = str(new_name or "").strip()

        def _apply_verified_attrs(unit: UnitInst) -> None:
            if elite is not None:
                unit.elite = bool(elite)
            if equips and not unit.equips:
                for eq_raw in equips:
                    eq_obj = self._parse_equip_item(eq_raw)
                    if eq_obj is not None and len(unit.equips) < MAX_EQUIPS_PER_UNIT:
                        unit.equips.append(eq_obj)

        # 1) 干员名一致：同步精锐与装备属性
        if old_nm and new_nm and old_nm == new_nm:
            matches = [u for u in self.env.board if u.spec.name == new_nm]
            if not matches:
                return False
            target = matches[0]
            _apply_verified_attrs(target)
            return True

        changed = False
        removed_from_board = False
        # 2) 先移出误记的旧场上干员
        if old_nm:
            old_matches = [u for u in self.env.board if u.spec.name == old_nm]
            if old_matches:
                old_u = min(old_matches, key=lambda u: 1 if u.elite else 0)
                self.env.board.remove(old_u)
                removed_from_board = True
                changed = True
                if bounce_to_bench and len(self.env.bench) < BENCH_CAPACITY:
                    self.env.bench.append(old_u)
                else:
                    for eq_u in old_u.equips:
                        if len(self.env.equip_bag) < EQUIP_BAG_CAPACITY:
                            self.env.equip_bag.append(eq_u)

        # 3) 补上实测真实的场上干员（优先从整备区迁出，保持总持卡数守恒）
        if new_nm:
            bench_matches = [u for u in self.env.bench if u.spec.name == new_nm]
            if bench_matches:
                if elite is not None:
                    picked = min(bench_matches, key=lambda u: 0 if bool(u.elite) == bool(elite) else 1)
                else:
                    picked = min(bench_matches, key=lambda u: 1 if u.elite else 0)
                self.env.bench.remove(picked)
                _apply_verified_attrs(picked)
                self.env.board.append(picked)
                changed = True
            else:
                spec = self.env.catalog.operators.get(new_nm)
                can_add = removed_from_board or (len(self.env.board) < max(1, int(self.env.deploy_cap)))
                if spec is not None and can_add:
                    new_u = UnitInst(spec=spec, elite=bool(elite) if elite is not None else False)
                    _apply_verified_attrs(new_u)
                    self.env.board.append(new_u)
                    changed = True
                elif new_nm:
                    existing = [u for u in self.env.board if u.spec.name == new_nm]
                    if existing:
                        _apply_verified_attrs(existing[0])
                        changed = True
        return changed

    def reconcile_shadow_board_from_live(
        self,
        board_unit_records: dict[tuple[int, int], str],
        board_unit_meta: dict[tuple[int, int], dict[str, Any]] | None = None,
        *,
        verified_empty: bool = False,
        existing_only: bool = False,
    ) -> bool:
        """
        将影子环境的 env.board / env.bench 与实机已确认站位（board_unit_records）逐名对齐：
          - 防止 env._auto_select_roster() 把实机仍在整备区未拖上场的干员虚记为「已在场」，导致影子站位与实机严重脱节；
          - 保留既有精锐态与装备属性，未上场的影子干员退回 env.bench（受 BENCH_CAPACITY 上限保护）；
          - 手动锁定任一区域时不挪动干员。采购期 existing_only 只移动已有实例，不补造干员。
        """
        if {"board", "bench"} & self._override_locked_fields:
            return False
        if not board_unit_records:
            # 只有 HUD 确认全空且整备仍在时才撤销规划器的预排阵容。
            if (not verified_empty
                    or len(self.env.bench) + len(self.env.board) > BENCH_CAPACITY):
                return False
            self.env.bench.extend(self.env.board)
            self.env.board = []
            self.env.last_placement = TacticalPlacer.summarize_placements(self.env.map_data, [])
            return True
        meta_map = board_unit_meta or {}
        live_entries: list[tuple[tuple[int, int], str, dict[str, Any]]] = []
        for cell, raw_nm in sorted(board_unit_records.items()):
            nm = str(raw_nm or "").strip()
            if not nm or nm not in self.env.catalog.operators:
                continue
            live_entries.append((cell, nm, dict(meta_map.get(cell) or {})))
        if not live_entries:
            return False

        pool_board = list(self.env.board)
        pool_bench = list(self.env.bench)
        # 在任何对象被改写前验证容量。缺失格不能导致超过整备上限的干员被截掉。
        held = Counter(u.spec.name for u in pool_board + pool_bench)
        placed = Counter(name for _, name, _ in live_entries)
        if sum((held - placed).values()) > BENCH_CAPACITY:
            return False
        if existing_only:
            if len(live_entries) != len(board_unit_records) or placed - held:
                return False
            # 已知精锐的副本先匹配，避免未知格提前占走唯一同名精锐。
            live_entries.sort(key=lambda item: not isinstance(item[2].get("elite"), bool))
        new_board: list[UnitInst] = []
        placed_units: list[PlacedUnit] = []

        def _pop_match(pool: list[UnitInst], name: str, want_elite: bool | None) -> UnitInst | None:
            cands = [i for i, u in enumerate(pool) if u.spec.name == name and (
                not existing_only or want_elite is None or bool(u.elite) == want_elite
            )]
            if not cands:
                return None
            if want_elite is not None:
                cands.sort(key=lambda idx: 0 if bool(pool[idx].elite) == bool(want_elite) else 1)
            return pool.pop(cands[0])

        for (col, row), nm, meta in live_entries:
            want_elite = meta.get("elite") if isinstance(meta.get("elite"), bool) else None
            u = _pop_match(pool_board, nm, want_elite)
            if u is None:
                u = _pop_match(pool_bench, nm, want_elite)
            if u is None:
                if existing_only:
                    return False
                spec = self.env.catalog.operators[nm]
                u = UnitInst(spec=spec, elite=bool(want_elite) if want_elite is not None else False)
            elif not existing_only and want_elite is not None:
                u.elite = bool(want_elite)
            raw_eqs = meta.get("equip_items") or meta.get("equips") or []
            if not existing_only:
                max_eq = 6 if u.spec.name == "暴躁铁皮" else MAX_EQUIPS_PER_UNIT
                if raw_eqs:
                    parsed_eqs: list[EquipInst] = []
                    for eq_raw in raw_eqs:
                        eq_obj = self._parse_equip_item(eq_raw)
                        if eq_obj is not None and len(parsed_eqs) < max_eq:
                            parsed_eqs.append(eq_obj)
                    if parsed_eqs:
                        cur_sig = [(e.spec.name, bool(e.elite)) for e in u.equips]
                        new_sig = [(e.spec.name, bool(e.elite)) for e in parsed_eqs]
                        if cur_sig != new_sig:
                            u.equips = parsed_eqs
                elif meta.get("source") == "packet" and (
                    "equip_items" in meta or "equips" in meta
                ):
                    if u.equips:
                        u.equips = []
            new_board.append(u)
            tile = self.env.map_data.tiles.get((col, row))
            if tile is not None:
                facing = str(meta.get("facing") or "right").strip().lower()
                if facing not in FACINGS:
                    facing = "right"
                cs = u.to_combat_spec()
                atk_cells = compute_attack_cells(col, row, cs.range_offsets, facing)
                sk_atk_cells = (
                    compute_attack_cells(col, row, cs.skill_range_offsets, facing)
                    if cs.skill_range_offsets
                    else frozenset()
                )
                placed_units.append(
                    PlacedUnit(
                        unit=cs,
                        col=col,
                        row=row,
                        facing=facing,
                        is_high=tile.is_high,
                        attack_cells=atk_cells,
                        is_sealed_ground=tile.is_sealed_ground,
                        special_terrain=tile.special_terrain,
                        skill_attack_cells=sk_atk_cells,
                    )
                )

        # 原先在 env.board 但实机并未在场的干员，安全放回 env.bench 保留所有权
        rem_bench = pool_bench + pool_board

        self.env.board = new_board
        self.env.bench = rem_bench
        self._sync_layer_milestones()
        if placed_units:
            self.env.last_placement = TacticalPlacer.summarize_placements(self.env.map_data, placed_units)
        return True

    @contextmanager
    def live_item_head_context(
        self,
        *,
        enabled: bool,
        units: list[UnitInst] | None = None,
        blocked_slots: set[int] | frozenset[int] | None = None,
    ):
        """单步临时注入实盘检索采购开关、已确认在场接收者名单与不可买卡位，退出时无条件还原防残留。"""
        prev_enabled = self._live_item_head_enabled
        prev_units = self._live_item_head_units
        prev_blocked = self._live_item_head_blocked_slots
        self._live_item_head_enabled = bool(enabled)
        self._live_item_head_units = list(units) if units is not None else None
        self._live_item_head_blocked_slots = frozenset(int(s) for s in (blocked_slots or ()))
        try:
            yield
        finally:
            self._live_item_head_enabled = prev_enabled
            self._live_item_head_units = prev_units
            self._live_item_head_blocked_slots = prev_blocked

    def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
        """实机本步不可用动作，规则老师、转型和 ONNX 都从同一掩码读。"""
        if self.model_only:
            return self.predict_action(blocked=blocked)
        if not blocked:
            return self.predict_action()
        env = self.env
        previous = env.__dict__.get("action_mask")
        original = env.action_mask

        def live_mask():
            mask = original().copy()
            for action in blocked:
                if 0 <= action < len(mask):
                    mask[action] = False
            if not mask.any():
                mask[ACT_END_TURTLE] = True
            return mask

        # 凑钱、冻结和预设的候选搜索也会直接读商店。临时隐藏已失败的卡位，
        # 避免卖出替补后仍然无法购买。保留卡位编号和原始识别结果。
        hidden = [card for card in env.shop if ACT_BUY_START + card.slot in blocked and not card.bought]
        env.action_mask = live_mask
        try:
            for card in hidden:
                card.bought = True
            return self.predict_action()
        finally:
            for card in hidden:
                card.bought = False
            if previous is None:
                del env.action_mask
            else:
                env.action_mask = previous

    def _model_action(self, *, blocked=(), stage: str = "采购") -> tuple[int, float]:
        raw_mask = self.env.action_mask().copy()
        if not self.env.in_promo_shop:
            for s in range(min(SHOP_SLOTS, len(self.env.shop))):
                act_b = ACT_BUY_START + s
                if act_b < len(raw_mask) and raw_mask[act_b]:
                    card = self.env.shop[s]
                    if card.kind == "equipment" and card.name in BANNED_EQUIPS:
                        raw_mask[act_b] = False
        if self.env.equip_bag and all(e.spec.name in BANNED_EQUIPS for e in self.env.equip_bag):
            if ACT_EQUIP_DPS < len(raw_mask):
                raw_mask[ACT_EQUIP_DPS] = False
            if ACT_EQUIP_TANK < len(raw_mask):
                raw_mask[ACT_EQUIP_TANK] = False
        if (
            stage == "采购"
            and self.env.in_promo_shop
            and self._last_live_hand_full
            and not any(
                raw_mask[a] and a not in blocked
                for a in range(ACT_BUY_START, min(ACT_BUY_START + SHOP_SLOTS, len(raw_mask)))
            )
        ):
            # 实机手牌已满但影子环境仍有空位时，对齐 env.action_mask 的晋升满手牌语义，
            # 开放待部署区售出动作交由模型自行挑人腾位，不代选也不报无合法动作。
            for i in range(len(self.env.bench)):
                act_sell = ACT_SELL_START + i
                if act_sell < len(raw_mask):
                    raw_mask[act_sell] = True
        return infer_legal(self.session, self._build_model_obs(), raw_mask,
                           self.model_num_actions, blocked=blocked, stage=stage)

    def predict_action(self, *, blocked=()) -> tuple[int, float]:
        """Record the actual decision. Only assisted mode may run the teacher."""
        self._sync_layer_milestones()
        if self.model_only:
            excluded = set(blocked)
            if self.upgrade_blocked_round == self.env.round_num:
                excluded.add(ACT_UPGRADE)
            self.last_decision = {}
            action, value = self._model_action(blocked=excluded)
            label = self._action_label(action)
            self.last_decision = {
                "round": int(self.env.round_num), "action": action, "label": label,
                "decision_mode": MODEL, "model_action": action, "blocked": sorted(excluded),
                "reason": "AI 原始决策 · 选择模型评分最高的合法动作",
            }
            return action, value
        env = self.env
        prev_cost = env.upgrade_cost
        self.teacher.last_reason = ""
        if self.upgrade_blocked_round == env.round_num:
            env.upgrade_cost = max(99, env.money + 1)
        try:
            action, value = self._predict_action_impl()
        finally:
            env.upgrade_cost = prev_cost
        label = self._action_label(action)
        fallback_reason = (
            f"ONNX 模型决策（检索采购评分异常已回退：{self.last_item_score_error}）"
            if (self.session is not None and self.last_item_score_error)
            else ("ONNX 模型决策" if self.session is not None else "规则决策")
        )
        self.last_decision = {
            "round": int(env.round_num), "action": int(action), "label": label,
            "decision_mode": self.decision_mode if self.brain_mode == "onnx" else self.brain_mode,
            "reason": (self.last_preset_action_note or self.last_ethan_action_note
                       or self.last_item_action_note
                       or self.last_pivot_action_note or self.teacher.last_reason or fallback_reason),
        }
        return action, value

    def _action_label(self, action: int) -> str:
        env = self.env
        label = self.action_name(action)
        if ACT_BUY_START <= action < ACT_BUY_START + len(env.shop):
            label += " " + env.shop[action - ACT_BUY_START].name
        elif ACT_SELL_START <= action < ACT_SELL_START + len(env.bench):
            label += " " + env.bench[action - ACT_SELL_START].spec.name
        return label

    def _select_rule_action(self, mask: np.ndarray, *, pivot: bool = False) -> int:
        """统一规则和转型规则的可用动作。在计算卖牌预算之前排除受保护的整备位。"""
        env = self.env
        legal = mask.copy()
        if self.custom_preset:
            for idx, unit in enumerate(env.bench):
                if self._is_preset_protected_unit(unit.spec.name):
                    legal[ACT_SELL_START + idx] = False
        if not legal.any():
            self.last_preset_action_note = "[预设阵容·禁卖保护] 无可安全出售的替补，暂停采购"
            return ACT_END_BALANCED

        # 非法购买有可能只是差钱，不能全部隐藏。只有明确避开的卡与禁用装备不参与选阵与凑钱。
        hidden = []
        if not env.in_promo_shop:
            for card in env.shop:
                if card.bought:
                    continue
                if card.kind == "equipment" and card.name in BANNED_EQUIPS:
                    hidden.append(card)
                    continue
                if self.avoid_covenants and card.op_spec is not None:
                    cores = card.op_spec.core_covenants
                    if cores and all(c in self.avoid_covenants for c in cores):
                        hidden.append(card)
        previous = env.__dict__.get("action_mask")
        env.action_mask = legal.copy
        try:
            for card in hidden:
                card.bought = True
            if pivot:
                act = int(self._pivot_teacher.select_action(env, allow_pivot_update=False))
            else:
                act = self.teacher.select_action(env)
        finally:
            for card in hidden:
                card.bought = False
            if previous is None:
                del env.action_mask
            else:
                env.action_mask = previous
        if 0 <= act < len(legal) and legal[act]:
            return act
        self.teacher.last_reason = "原动作不可用，改用合法动作"
        for alternate in (ACT_END_TURTLE, ACT_END_BALANCED):
            if legal[alternate]:
                return alternate
        return int(np.flatnonzero(legal)[0])

    def _predict_action_with_teacher(self, mask: np.ndarray) -> tuple[int, float]:
        return self._select_rule_action(mask), 1.0

    def _refresh_ethan_round_counter(self) -> None:
        cur_r = int(getattr(self.env, "round_num", 1) or 1)
        if cur_r != self._ethan_flip_round:
            self._ethan_flip_round = cur_r
            self._ethan_flips_this_round = 0
            self._pending_ethan_flip_cov = None

    def _effective_ethan_target_covenant(self) -> str | None:
        """返回允许触发伊桑动态翻牌的目标核心阵营（专精模型须与专精一致；通才模型须已激活至少 3 人一阶核心）。"""
        if not self.auto_flip_ethan or self.env.level < 2:
            return None
        virt_cov = self.env.ethan_virtual_covenant()
        if not virt_cov or virt_cov in self.avoid_covenants:
            return None
        pinned = self.focus_faction or self._model_focus_hint
        if pinned and pinned not in self.env.banned_core and pinned not in self.avoid_covenants:
            return virt_cov if virt_cov == pinned else None
        counts = self.env._covenant_counts()
        return virt_cov if counts.get(virt_cov, 0) >= 3 else None

    def _can_safely_flip_ethan_bench(self) -> bool:
        """确认买入伊桑后会直接进整备区且留有空位，避免占空上阵、满整备卡死或误凑三合一。"""
        if any(u.spec.name == "伊桑" for u in self.env.bench):
            return False
        if self.env._count_non_elite("伊桑") >= 2:
            return False
        if len(self.env.board) < self.env.deploy_cap:
            return False
        if len(self.env.bench) >= BENCH_CAPACITY - 1:
            return False
        return True

    def _find_instant_sell_ethan_action(self, mask: np.ndarray) -> tuple[int, str] | None:
        """最高优先即卖拦截：整备区存在未穿装伊桑且当前最高人数核心阵营匹配时，立刻售出抽体系卡。"""
        if (
            not self.auto_flip_ethan
            or self.env.level < 2
            or self.env.in_promo_shop
            or getattr(self.env, "in_placement_phase", False)
            or self.env.steps_this_round >= 40
            or not self.env.bench
        ):
            return None
        self._refresh_ethan_round_counter()
        if self._ethan_flips_this_round >= 4:
            return None
        target_cov = self._effective_ethan_target_covenant()
        if target_cov is None and self._pending_ethan_flip_cov:
            virt_now = self.env.ethan_virtual_covenant()
            pinned = self.focus_faction or self._model_focus_hint
            pinned_active = bool(pinned and pinned not in self.env.banned_core and pinned not in self.avoid_covenants)
            if (
                virt_now
                and virt_now not in self.avoid_covenants
                and virt_now == self._pending_ethan_flip_cov
                and (not pinned_active or virt_now == pinned)
            ):
                target_cov = virt_now
        if target_cov is None:
            return None
        for idx, unit in enumerate(self.env.bench):
            act_id = ACT_SELL_START + idx
            if (
                unit.spec.name == "伊桑"
                and not unit.equips
                and not self._is_preset_board_unit("伊桑")
                and not self._is_preset_protected_unit("伊桑")
                and act_id < mask.shape[0]
                and bool(mask[act_id])
            ):
                return act_id, target_cov
        return None

    def _find_ethan_buy_action(self, mask: np.ndarray) -> tuple[int, str] | None:
        """在刷新前或回合末尾款时检出可安全即买即卖的伊桑卡位（不抢 0 费卡、三合一、未拥有本家核心/调和与坎诺特利息）。"""
        if (
            not self.auto_flip_ethan
            or self.env.level < 2
            or self.env.in_promo_shop
            or getattr(self.env, "in_placement_phase", False)
            or self.env.steps_this_round >= 38
        ):
            return None
        self._refresh_ethan_round_counter()
        if self._ethan_flips_this_round >= 4:
            return None
        target_cov = self._effective_ethan_target_covenant()
        if target_cov is None or not self._can_safely_flip_ethan_bench():
            return None

        ethan_slot: int | None = None
        ethan_price = 0
        shop_len = min(SHOP_SLOTS, len(self.env.shop))
        for s in range(shop_len):
            a_id = ACT_BUY_START + s
            if a_id >= mask.shape[0] or not bool(mask[a_id]):
                continue
            card = self.env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None or card.name != "伊桑":
                continue
            eff_price = int(self.env._effective_card_price(card))
            if eff_price <= 3 and eff_price <= self.env.money:
                if (
                    self.env.strategy_id == "band_cannot"
                    and self.env.round_num < 14
                    and (self.env.money - eff_price) < 5
                ):
                    continue
                ethan_slot = s
                ethan_price = eff_price
                break
        if ethan_slot is None:
            return None

        owned_names = {u.spec.name for u in self.env._all_units()}
        for s in range(shop_len):
            if s == ethan_slot:
                continue
            a_id = ACT_BUY_START + s
            if a_id >= mask.shape[0] or not bool(mask[a_id]):
                continue
            other = self.env.shop[s]
            if other.bought:
                continue
            other_price = int(self.env._effective_card_price(other))
            if other_price > self.env.money:
                continue
            if other_price == 0:
                return None
            if other.kind == "operator" and other.op_spec is not None:
                need_m = 1 if other.name in TWO_MERGE_ELITE_OPS else 2
                if self.env._count_non_elite(other.name) >= need_m:
                    return None
                if other.name not in owned_names and (
                    target_cov in other.op_spec.core_covenants or "调和" in other.op_spec.all_covenants
                ):
                    return None
        _ = ethan_price
        return ACT_BUY_START + ethan_slot, target_cov

    def _find_ethan_promo_fallback(self, mask: np.ndarray) -> tuple[int, str] | None:
        """0 元三选一晋升商店兜底：仅当 3 张卡里没有目标核心、调和或直接三合一时，改拿伊桑随后即卖抽体系卡。"""
        if not self.auto_flip_ethan or not self.env.in_promo_shop or self.env.level < 2:
            return None
        self._refresh_ethan_round_counter()
        if self._ethan_flips_this_round >= 4:
            return None
        target_cov = self._effective_ethan_target_covenant()
        if target_cov is None or not self._can_safely_flip_ethan_bench():
            return None
        ethan_act: int | None = None
        for s in range(min(SHOP_SLOTS, len(self.env.shop))):
            a_id = ACT_BUY_START + s
            if a_id >= mask.shape[0] or not bool(mask[a_id]):
                continue
            card = self.env.shop[s]
            if card.bought or card.kind != "operator" or card.op_spec is None:
                continue
            if card.name == "伊桑":
                ethan_act = a_id
                continue
            need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
            if self.env._count_non_elite(card.name) >= need_m:
                return None
            if target_cov in card.op_spec.core_covenants or "调和" in card.op_spec.all_covenants:
                return None
        if ethan_act is None:
            return None
        return ethan_act, target_cov

    def _predict_action_with_pivot_teacher(self, mask: np.ndarray) -> tuple[int, str]:
        """调用 PivotRuleTeacher 执行单步规则决策（不自动改写锁定状态，严格遵守避开阵营与动作掩码）。"""
        if self._pivot_teacher is None:
            act_fb, _ = self._predict_action_with_teacher(mask)
            return act_fb, "默认规则老师"
        action = self._select_rule_action(mask, pivot=True)
        return action, str(getattr(self._pivot_teacher, "last_action_tag", "") or "")

    def _apply_pivot_sell_guard(
        self,
        act: int,
        mask: np.ndarray,
        logits: np.ndarray | None,
    ) -> tuple[int, bool, str]:
        """转型后过渡期防误卖护栏：拦截卖出核心锚点或唯一同阵营卡。"""
        if (
            self.pivot_mode is None
            or self._pivot_locked_faction is None
            or self._pivot_round is None
            or apply_transition_sell_guard is None
        ):
            return act, False, ""
        guarded, blocked, reason = apply_transition_sell_guard(
            self.env,
            int(act),
            mask,
            locked_faction=self._pivot_locked_faction,
            pivot_round=int(self._pivot_round),
            logits=logits,
            transition_guard_rounds=int(self.pivot_transition_guard_rounds),
        )
        g_act = int(guarded)
        if g_act < 0 or g_act >= mask.shape[0] or not bool(mask[g_act]):
            if ACT_END_BALANCED < mask.shape[0] and bool(mask[ACT_END_BALANCED]):
                g_act = ACT_END_BALANCED
            else:
                valid = np.flatnonzero(mask)
                g_act = int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED
        return g_act, bool(blocked), str(reason or "")

    def _build_model_obs(self) -> np.ndarray:
        """构造与当前 ONNX 维度对齐的观测；V8 单阵营专精推理时临时对齐 env.focus_faction，防止商店 is_focus_new 特征漂移。"""
        eff_focus: str | None = None
        if self.is_v8_model:
            cand = self.focus_faction or self._model_focus_hint
            if cand and (cand not in self.env.banned_core) and (cand not in self.avoid_covenants):
                eff_focus = cand
        prev_focus = self.env.focus_faction
        need_swap = self.is_v8_model and (eff_focus is not None) and (prev_focus != eff_focus)
        if need_swap:
            self.env.focus_faction = eff_focus
        try:
            raw = self.env.get_obs().astype(np.float32)
        finally:
            if need_swap:
                self.env.focus_faction = prev_focus
        return self._adapt_obs_for_model(raw, self.model_obs_dim)

    def _predict_action_impl(self) -> tuple[int, float]:
        """返回 (最优合法动作 ID, 策略置信度/价值参考)。"""
        if self.model_only:
            return self._model_action()
        self.last_ethan_action_note = ""
        self.last_preset_action_note = ""
        self.last_item_action_note = ""
        self.last_item_score_error = ""
        self.last_pivot_action_note = ""
        self.last_pivot_action_tag = ""
        if self.avoid_covenants:
            self.env.banned_core = set(self.env.banned_core) | self.avoid_covenants
        # 纯规则专精阵营若被本局 Ban 掉或列入主动避开名单，自动降级为通才动态选阵防死锁
        if self.focus_faction and (self.focus_faction in self.env.banned_core or self.focus_faction in self.avoid_covenants):
            self.env.focus_faction = None
        else:
            self.env.focus_faction = self.focus_faction

        # 动态转型接力（pivot_coop / pivot_solo）：新局回合回退自动复位 + 核心锚点检测 + 专精热切
        handoff_note = ""
        if self.pivot_mode is not None:
            cur_r = max(1, int(getattr(self.env, "round_num", 1) or 1))
            if cur_r < self._pivot_last_round_seen:
                self._reset_pivot_state()
            self._pivot_last_round_seen = cur_r
            if self._pivot_teacher is None and _ensure_pivot_policy_imported() and PivotRuleTeacher is not None:
                self._pivot_teacher = PivotRuleTeacher(
                    pool=self.pivot_mode,
                    avoid_covenants=set(self.avoid_covenants),
                )
            self._sync_pivot_teacher_avoid()

            if self._pivot_teacher is not None:
                if self._pivot_locked_faction is None:
                    det_fac, det_card, det_reason = self._pivot_teacher.detect_pivot_faction(
                        self.env,
                        avoid=self.avoid_covenants,
                    )
                    if det_fac:
                        self._pivot_locked_faction = str(det_fac)
                        self._pivot_round = cur_r
                        self._pivot_trigger_card = str(det_card) if det_card else None
                        self._pivot_reason = str(det_reason or "anchor")
                        self._pivot_teacher.locked_faction = self._pivot_locked_faction
                        self._pivot_teacher.pivot_round = self._pivot_round
                        self._pivot_teacher.pivot_trigger_card = self._pivot_trigger_card
                        self._pivot_teacher.pivot_reason = self._pivot_reason
                        self._model_focus_hint = self._pivot_locked_faction
                        loaded_ok = self._load_pivot_faction_session(self._pivot_locked_faction)
                        card_desc = f"「{self._pivot_trigger_card}」" if self._pivot_trigger_card else "阵容兜底"
                        if loaded_ok and self._pivot_active_model_rel:
                            short_rel = self._pivot_active_model_rel
                            if short_rel.startswith("models/"):
                                short_rel = short_rel[len("models/") :]
                            handoff_note = (
                                f"[转型接力] R{cur_r} 命中核心卡{card_desc}({self._pivot_reason}) "
                                f"-> 锁定【{self._pivot_locked_faction}】并热切 {short_rel}"
                            )
                        else:
                            handoff_note = (
                                f"[转型接力] R{cur_r} 命中核心卡{card_desc}({self._pivot_reason}) "
                                f"-> 锁定【{self._pivot_locked_faction}】（模型缺失或加载失败，降级为聚焦规则老师）"
                            )
                        self.last_pivot_action_note = handoff_note
                        print(handoff_note, flush=True)
                elif self.session is None and self._pivot_locked_faction not in self._pivot_failed_factions:
                    self._load_pivot_faction_session(self._pivot_locked_faction)

                # 阶段 A：尚未锁定阵营 -> 由 PivotRuleTeacher 执行规则等核（先上本后碰牌/留对子/抓战力）
                if self._pivot_locked_faction is None:
                    mask_pre = self._apply_avoid_mask(self.env.action_mask())
                    ethan_sell_pre = self._find_instant_sell_ethan_action(mask_pre)
                    if ethan_sell_pre is not None:
                        sell_act, sell_cov = ethan_sell_pre
                        note = f"[伊桑即买即卖] 等效阵营={sell_cov}，立刻售出整备位#{sell_act - ACT_SELL_START}「伊桑」抽取体系卡"
                        self.last_ethan_action_note = note
                        print(note, flush=True)
                        return sell_act, 1.0
                    preset_buy_pre = self._find_preset_buy_action(mask_pre)
                    if preset_buy_pre is not None:
                        p_act, p_note = preset_buy_pre
                        self.last_preset_action_note = p_note
                        print(p_note, flush=True)
                        return p_act, 1.0
                    act_pre, tag_pre = self._predict_action_with_pivot_teacher(mask_pre)
                    self.last_pivot_action_tag = tag_pre
                    act_pre, sell_note_pre = self._guard_preset_sell(act_pre, mask_pre, None)
                    if sell_note_pre:
                        self.last_preset_action_note = sell_note_pre
                        print(sell_note_pre, flush=True)
                    act_pre, strict_note_pre = self._apply_preset_strict_guard(act_pre, mask_pre)
                    if strict_note_pre:
                        self.last_preset_action_note = strict_note_pre
                        print(strict_note_pre, flush=True)
                    tag_txt = f" {tag_pre}" if tag_pre else ""
                    pre_note = f"[转型接力·等核]{tag_txt} -> {self.action_name(act_pre)}"
                    self.last_pivot_action_note = pre_note
                    print(pre_note, flush=True)
                    return act_pre, 1.0

                # 阶段 B 降级：已锁定阵营但对应 ONNX 不可用 -> 聚焦规则老师 + 过渡期防误卖护栏
                if self.session is None:
                    mask_deg = self._apply_avoid_mask(self.env.action_mask())
                    ethan_sell_deg = self._find_instant_sell_ethan_action(mask_deg)
                    if ethan_sell_deg is not None:
                        sell_act, sell_cov = ethan_sell_deg
                        note = f"[伊桑即买即卖] 等效阵营={sell_cov}，立刻售出整备位#{sell_act - ACT_SELL_START}「伊桑」抽取体系卡"
                        self.last_ethan_action_note = note
                        print(note, flush=True)
                        return sell_act, 1.0
                    preset_buy_deg = self._find_preset_buy_action(mask_deg)
                    if preset_buy_deg is not None:
                        p_act, p_note = preset_buy_deg
                        self.last_preset_action_note = p_note
                        print(p_note, flush=True)
                        return p_act, 1.0
                    prev_env_focus = self.env.focus_faction
                    self.env.focus_faction = self._pivot_locked_faction
                    try:
                        act_deg, tag_deg = self._predict_action_with_pivot_teacher(mask_deg)
                    finally:
                        self.env.focus_faction = prev_env_focus
                    self.last_pivot_action_tag = tag_deg
                    act_deg, was_g, g_reason = self._apply_pivot_sell_guard(act_deg, mask_deg, None)
                    act_deg, sell_note_deg = self._guard_preset_sell(act_deg, mask_deg, None)
                    if sell_note_deg:
                        self.last_preset_action_note = sell_note_deg
                        print(sell_note_deg, flush=True)
                    act_deg, strict_note_deg = self._apply_preset_strict_guard(act_deg, mask_deg)
                    if strict_note_deg:
                        self.last_preset_action_note = strict_note_deg
                        print(strict_note_deg, flush=True)
                    tag_txt = f" {tag_deg}" if tag_deg else ""
                    guard_txt = f" [护栏拦截卖出:{g_reason}]" if was_g else ""
                    deg_note = f"[转型接力·规则降级·{self._pivot_locked_faction}]{tag_txt}{guard_txt} -> {self.action_name(act_deg)}"
                    self.last_pivot_action_note = f"{handoff_note} | {deg_note}" if handoff_note else deg_note
                    print(deg_note, flush=True)
                    return act_deg, 1.0

        mask = self._apply_avoid_mask(self.env.action_mask())
        if self.session is None:
            preset_buy_r = self._find_preset_buy_action(mask)
            if preset_buy_r is not None:
                p_act, p_note = preset_buy_r
                self.last_preset_action_note = p_note
                print(p_note, flush=True)
                return p_act, 1.0
            act_r, val_r = self._predict_action_with_teacher(mask)
            act_r, sell_note_r = self._guard_preset_sell(act_r, mask, None)
            if sell_note_r:
                self.last_preset_action_note = sell_note_r
                print(sell_note_r, flush=True)
            act_r, strict_note_r = self._apply_preset_strict_guard(act_r, mask)
            if strict_note_r:
                self.last_preset_action_note = strict_note_r
                print(strict_note_r, flush=True)
            return act_r, val_r

        obs = self._build_model_obs()
        if mask.shape[0] > self.model_num_actions:
            mask = mask[: self.model_num_actions]
        elif mask.shape[0] < self.model_num_actions:
            mask = np.pad(mask, (0, self.model_num_actions - mask.shape[0]), constant_values=False)

        if not mask.any() and ACT_END_BALANCED < mask.shape[0]:
            mask[ACT_END_BALANCED] = True

        try:
            logits, value = self.session.run(
                None,
                {
                    "obs": obs[None, :],
                    "action_mask": mask[None, :].astype(np.bool_),
                },
            )
        except Exception as exc:
            print(f"[StrongholdMAA 警告] ONNX 推理异常（已自动回退规则老师）：{exc}", flush=True)
            if self.pivot_mode is not None and self._pivot_locked_faction is not None:
                self._pivot_sess_cache.pop(self._pivot_locked_faction, None)
                self._pivot_failed_factions.add(self._pivot_locked_faction)
                self._pivot_active_model_rel = None
                self.session = None
                self.model_loaded_path = None
                self._model_focus_hint = self._pivot_locked_faction
                self.is_v7_tile_model = False
                self.is_v8_model = False
                self._sync_env_v7_mode()
            else:
                self.session = None
                self.model_loaded_path = None
                self._model_focus_hint = None
                self.is_v7_tile_model = False
                self.is_v8_model = False
                self._sync_env_v7_mode()
            # 会话已卸载，走与正常规则模式相同的完整预设、转型和禁卖检查。
            return self._predict_action_impl()
        val = float(value[0]) if np.ndim(value) > 0 else float(value)
        # 伊桑即买即卖最高优先拦截（置于 session.run 成功之后，确保 ORT 异常回退逻辑不受影响）
        ethan_sell = self._find_instant_sell_ethan_action(mask)
        if ethan_sell is not None:
            sell_act, sell_cov = ethan_sell
            note = f"[伊桑即买即卖] 等效阵营={sell_cov}，立刻售出整备位#{sell_act - ACT_SELL_START}「伊桑」抽取体系卡"
            self.last_ethan_action_note = note
            print(note, flush=True)
            return sell_act, val
        # 自定义预设阵容买牌优先级拦截（支持正常商店与 0 元晋升三选一）
        preset_buy = self._find_preset_buy_action(mask)
        if preset_buy is not None:
            p_act, p_note = preset_buy
            self.last_preset_action_note = p_note
            print(p_note, flush=True)
            return p_act, val
        if self.env.in_promo_shop:
            ethan_promo = self._find_ethan_promo_fallback(mask)
            if ethan_promo is not None:
                promo_act, promo_cov = ethan_promo
                note = f"[伊桑动态阵营] 晋升三选一无本家核心/调和/三合一，改拿卡位#{promo_act - ACT_BUY_START}「伊桑」(目标={promo_cov})"
                self.last_ethan_action_note = note
                print(note, flush=True)
                return promo_act, val
        masked_logits = np.where(mask, logits[0], -1e9)
        act = int(np.argmax(masked_logits))
        if (
            act < 0
            or act >= mask.shape[0]
            or (not bool(mask[act]))
            or bool(np.all(masked_logits <= -1e8))
        ):
            if ACT_END_BALANCED < mask.shape[0] and bool(mask[ACT_END_BALANCED]):
                act = ACT_END_BALANCED
            else:
                valid = np.flatnonzero(mask)
                act = int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED
        # 晋升免费三选一强兜底：绝不允许在还有 0 金晋级卡可领时跳过或结束回合！
        if self.env.in_promo_shop and not (ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS):
            legal_promo = [
                ACT_BUY_START + s
                for s in range(SHOP_SLOTS)
                if (ACT_BUY_START + s) < mask.shape[0]
                and bool(mask[ACT_BUY_START + s])
                and s < len(self.env.shop)
                and (not self.env.shop[s].bought)
            ]
            if legal_promo:
                act = max(
                    legal_promo,
                    key=lambda a: (int(self.env.shop[a - ACT_BUY_START].tier), float(logits[0][a])),
                )
        # 动态转型接力过渡期防误卖护栏（锁定后前 2 回合拦截误卖核心锚点/唯一同阵营卡）
        if self.pivot_mode is not None and self._pivot_locked_faction is not None and self._pivot_round is not None:
            g_act, was_guarded, g_reason = self._apply_pivot_sell_guard(act, mask, masked_logits)
            if was_guarded:
                act = g_act
                g_note = (
                    f"[转型接力·防误卖护栏] R{int(self.env.round_num)} 锁定【{self._pivot_locked_faction}】"
                    f"拦截卖出({g_reason}) -> 改选 {self.action_name(act)}"
                )
                self.last_pivot_action_note = (
                    f"{self.last_pivot_action_note} | {g_note}" if self.last_pivot_action_note else g_note
                )
                print(g_note, flush=True)
        # 预设阵容禁卖保护与严格搜牌护栏
        act, sell_guard_note = self._guard_preset_sell(act, mask, masked_logits)
        if sell_guard_note:
            self.last_preset_action_note = sell_guard_note
            print(sell_guard_note, flush=True)
        act, strict_note = self._apply_preset_strict_guard(act, mask)
        if strict_note:
            self.last_preset_action_note = strict_note
            print(strict_note, flush=True)
        # 实机零成本白嫖升本兜底：绝不打断模型买当前商店牌/合成/卖牌的节奏，
        # 仅当模型准备刷新商店或结束本回合且升本费已跌至 0 元时，顺手免费升阶（刷新还能直接刷出更高阶卡池！）
        if (
            act in (ACT_REFRESH, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE)
            and not self.env.in_promo_shop
            and self.env.level < 6
            and self.env.upgrade_cost == 0
            and ACT_UPGRADE < mask.shape[0]
            and bool(mask[ACT_UPGRADE])
        ):
            return ACT_UPGRADE, val
        # 模型准备刷新商店前，若商店内有可安全翻牌的伊桑且无更高优先本家卡，先买入下步即卖抽体系卡
        if act == ACT_REFRESH:
            ethan_buy = self._find_ethan_buy_action(mask)
            if ethan_buy is not None:
                buy_act, buy_cov = ethan_buy
                note = f"[伊桑动态阵营] 刷店前顺手买入卡位#{buy_act - ACT_BUY_START}「伊桑」(等效={buy_cov})，下步即卖抽卡"
                self.last_ethan_action_note = note
                print(note, flush=True)
                return buy_act, val
        if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
            rescued = self._rescue_end_of_round_waste(mask)
            if rescued is not None:
                return rescued, val
        act = self._maybe_select_model_item(act, mask)
        return act, val

    def _maybe_select_model_item(self, act: int, mask: np.ndarray) -> int:
        """在模型准备刷新或结束时，用配套 ItemHead 对合法定向检索道具单次评分；仅分数严格 >0 时改买该卡位。"""
        if not self.uses_model_items():
            return act
        if act not in (ACT_REFRESH, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
            return act
        if self._live_item_head_enabled is False:
            return act
        if "equip_bag" in self._override_locked_fields or "shop" in self._override_locked_fields:
            return act
        if self.last_preset_action_note or self.last_ethan_action_note:
            return act
        if self.custom_preset is not None and str(self.custom_preset.get("mode") or "assist") == "strict":
            return act
        units = self._live_item_head_units if self._live_item_head_units is not None else self.env.board
        if not units:
            return act
        eval_mask = mask.copy()
        for slot_idx in self._live_item_head_blocked_slots:
            a_blk = ACT_BUY_START + int(slot_idx)
            if 0 <= a_blk < eval_mask.shape[0]:
                eval_mask[a_blk] = False
        try:
            opp_fn = _load_item_opportunity_fn()
            choice = opp_fn(self.env, act, eval_mask, units=units)
        except Exception as exc:
            self.last_item_score_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[StrongholdMAA 警告] 检索采购机会判定异常（已保持原动作 {self.action_name(act)}）：{self.last_item_score_error}",
                flush=True,
            )
            return act
        if choice is None:
            return act
        try:
            if not isinstance(choice, (tuple, list)) or len(choice) != 2:
                raise TypeError(f"opportunity 返回格式无效: {choice!r}")
            slot_raw, event = choice
            if isinstance(slot_raw, bool) or not isinstance(slot_raw, (int, np.integer)):
                raise TypeError(f"opportunity 返回非法槽位动作: {slot_raw!r}")
            slot_act = int(slot_raw)
            if (
                not (ACT_BUY_START <= slot_act < ACT_BUY_START + SHOP_SLOTS)
                or slot_act >= eval_mask.shape[0]
                or not bool(eval_mask[slot_act])
            ):
                raise ValueError(f"opportunity 返回不可买动作: {slot_act}")
            if not isinstance(event, Mapping):
                raise TypeError(f"opportunity 返回非法事件对象: {type(event).__name__}")
            raw_score = self._item_head.score(event)
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float, np.number)):
                raise TypeError(f"ItemHead.score 返回非法类型: {type(raw_score).__name__}")
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError(f"ItemHead.score 返回非有限分数: {raw_score!r}")
        except Exception as exc:
            self.last_item_score_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[StrongholdMAA 警告] 检索采购评分异常（已保持原动作 {self.action_name(act)}）：{self.last_item_score_error}",
                flush=True,
            )
            return act
        if score > 0.0:
            orig_label = self.action_name(act)
            item_name = str(event.get("item") or "")
            slot_idx = slot_act - ACT_BUY_START
            self.last_item_action_note = (
                f"[检索采购] 买入卡位#{slot_idx}「{item_name}」(score={score:.3f}, 原动作={orig_label})"
            )
            print(self.last_item_action_note, flush=True)
            return slot_act
        return act

    def _rescue_end_of_round_waste(self, mask: np.ndarray) -> int | None:
        """
        回合末尾款防浪费与未穿装备兜底（仅当模型准备直接结束回合时触发）：
          1. 背包仍有未穿装备且场上还有未满 2 件的空槽位 -> 先自动穿装，杜绝装备烂在包里；
          2. 非「利滚利(坎诺特)」利息期且手里仍留余钱 -> 按「三合一/正期望神器 -> 健康低费升本 -> 本家缺卡凑6核 -> 决赛高阶装备」顺序防白扔金币。
        """
        if self.env.in_promo_shop or self.env.steps_this_round >= 38:
            return None

        # 1. 背包未穿装备优先穿给主力（过滤投机骰子与毒装）
        if self.env.equip_bag:
            equippable_bag = [
                e
                for e in self.env.equip_bag
                if e.spec.name not in TOXIC_RESCUE_EQUIPS
                and not getattr(e.spec, "n_no_heal", False)
                and getattr(e.spec, "n_block", 0) >= 0
                and getattr(e.spec, "n_hp", 0) >= 0
            ]
            can_dps = ACT_EQUIP_DPS < mask.shape[0] and bool(mask[ACT_EQUIP_DPS])
            can_tank = ACT_EQUIP_TANK < mask.shape[0] and bool(mask[ACT_EQUIP_TANK])
            if equippable_bag and (can_dps or can_tank):
                best_off = max(e.spec.offensive_score(e.elite) for e in equippable_bag)
                best_def = max(e.spec.defensive_score(e.elite) for e in equippable_bag)
                if best_def > best_off + 0.05 and can_tank:
                    return ACT_EQUIP_TANK
                return ACT_EQUIP_DPS if can_dps else ACT_EQUIP_TANK

        # 非坎诺特利息期才清理余钱（坎诺特 R1-R13 需保留 5 金吃利息）
        if self.env.strategy_id == "band_cannot" and self.env.round_num < 14:
            return None
        if self.env.money <= 0:
            return None

        use_model_items = self.uses_model_items()
        positive_ev_consumables = {
            "人事部文档",
            "盟约之币",
            "驮兽储蓄罐",
            "精打细算玩偶",
            "寻呼模块",
            "简易通讯机",
        }
        if use_model_items:
            positive_ev_consumables.difference_update(RECRUITMENT_ITEMS)
        if self.env.round_num < 15:
            positive_ev_consumables.add("见钱眼开玩偶")

        # 2a. 立即三合一合成或正期望消耗品/神器
        for s in range(min(SHOP_SLOTS, len(self.env.shop))):
            a_id = ACT_BUY_START + s
            if a_id >= mask.shape[0] or not bool(mask[a_id]):
                continue
            card = self.env.shop[s]
            if card.kind == "operator" and card.op_spec is not None:
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                if self.env._count_non_elite(card.name) >= need_m:
                    return a_id
            elif card.kind == "equipment" and card.name in positive_ev_consumables:
                return a_id

        # 2b. 余钱足以低成本升本且未到 15 回合，优先花掉废钱冲 5-6 本
        if (
            self.env.round_num < 15
            and ACT_UPGRADE < mask.shape[0]
            and bool(mask[ACT_UPGRADE])
            and len(self.env.board) >= 4
            and (self.env.upgrade_cost <= 3 or self.env.round_num >= 9)
        ):
            return ACT_UPGRADE

        # 2c. 补抓尚未拥有的专精/锁定/主流阵营或调和干员凑 6 核
        target_cov = self.focus_faction or self._pivot_locked_faction or self.env._most_common_covenant()
        owned_names = {u.spec.name for u in self.env._all_units()}
        if target_cov:
            for s in range(min(SHOP_SLOTS, len(self.env.shop))):
                a_id = ACT_BUY_START + s
                if a_id >= mask.shape[0] or not bool(mask[a_id]):
                    continue
                card = self.env.shop[s]
                if card.kind == "operator" and card.op_spec is not None and card.name not in owned_names:
                    if target_cov in card.op_spec.core_covenants or "调和" in card.op_spec.all_covenants:
                        return a_id

        # 2c-bis. 尾款安全买入伊桑（下步自动触发最高优先即卖抽目标核心阵营卡）
        ethan_buy = self._find_ethan_buy_action(mask)
        if ethan_buy is not None:
            buy_act, buy_cov = ethan_buy
            note = f"[伊桑动态阵营] 尾款买入卡位#{buy_act - ACT_BUY_START}「伊桑」(等效={buy_cov})，下步即卖抽卡"
            self.last_ethan_action_note = note
            print(note, flush=True)
            return buy_act

        # 2d. 决赛回合 (R13+) 且场上还有装备空位 -> 用尾款购入最高阶装备提升即战力（过滤投机骰子与毒装）
        if self.env.round_num >= 13 and any(
            len(u.equips) < (6 if u.spec.name == "暴躁铁皮" else MAX_EQUIPS_PER_UNIT) for u in self.env.board
        ):
            best_eq_act = -1
            best_eq_tier = -1
            for s in range(min(SHOP_SLOTS, len(self.env.shop))):
                a_id = ACT_BUY_START + s
                if a_id >= mask.shape[0] or not bool(mask[a_id]):
                    continue
                card = self.env.shop[s]
                if card.bought:
                    continue
                if card.kind == "equipment" and card.eq_spec is not None and card.tier > best_eq_tier:
                    if card.name in TOXIC_RESCUE_EQUIPS:
                        continue
                    if (
                        getattr(card.eq_spec, "n_no_heal", False)
                        or getattr(card.eq_spec, "n_block", 0) < 0
                        or getattr(card.eq_spec, "n_hp", 0) < 0
                    ):
                        continue
                    if use_model_items and card.name in RECRUITMENT_ITEMS:
                        continue
                    best_eq_tier = card.tier
                    best_eq_act = a_id
            if best_eq_act >= 0:
                return best_eq_act

        return None

    def fork_for_preview(self) -> OnnxStrongholdBrain:
        """独立复制推演状态。只共享只读目录、不可复制的 ONNX 推理会话、只读朝向策略与只读检索采购头。"""
        shared = [self.env.catalog, self.session, self._facing_policy, self._item_head]
        shared.extend(item.get("session") for item in self._pivot_sess_cache.values())
        forked = copy.deepcopy(self, {id(obj): obj for obj in shared if obj is not None})
        forked._live_item_head_enabled = None
        forked._live_item_head_units = None
        forked._live_item_head_blocked_slots = frozenset()
        return forked

    def apply_shadow_action(self, action: int) -> None:
        """在影子环境中同步推进非终结动作，确保多步连买/升本/穿装状态一致（拦截拜松单步误触发全店扫货；锁定阵容时不触发自动重排）。"""
        if action in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
            return
        self._refresh_ethan_round_counter()
        buying_ethan = False
        buying_ethan_cov: str | None = None
        selling_ethan = False
        if ACT_BUY_START <= action < ACT_BUY_START + len(self.env.shop):
            _sc = self.env.shop[action - ACT_BUY_START]
            if not _sc.bought and _sc.kind == "operator" and _sc.name == "伊桑":
                buying_ethan = True
                buying_ethan_cov = self._effective_ethan_target_covenant() or self.env.ethan_virtual_covenant()
        elif ACT_SELL_START <= action < ACT_SELL_START + len(self.env.bench):
            _bu = self.env.bench[action - ACT_SELL_START]
            if _bu.spec.name == "伊桑":
                selling_ethan = True
        roster_locked = ("board" in self._override_locked_fields) or ("bench" in self._override_locked_fields)
        had_instance_auto_select = "_auto_select_roster" in self.env.__dict__
        prev_instance_auto_select = self.env.__dict__.get("_auto_select_roster")
        promo_sell_override = False
        if (
            bool(getattr(self.env, "in_promo_shop", False))
            and ACT_SELL_START <= action < ACT_SELL_START + len(self.env.bench)
        ):
            cur_mask = self.env.action_mask()
            if 0 <= action < len(cur_mask) and not bool(cur_mask[action]):
                promo_sell_override = True
        had_instance_action_mask = "action_mask" in self.env.__dict__
        prev_instance_action_mask = self.env.__dict__.get("action_mask")
        if promo_sell_override:
            base_action_mask = self.env.action_mask

            def _promo_sell_action_mask():
                m = base_action_mask().copy()
                if 0 <= action < len(m):
                    m[action] = True
                return m

            self.env.action_mask = _promo_sell_action_mask  # type: ignore[method-assign]
        if roster_locked:
            self.env._auto_select_roster = lambda: None  # type: ignore[method-assign]
        try:
            if getattr(self.env, "strategy_id", "") == "band_closeout" and hasattr(self.env, "_closeout_used_this_round"):
                prev_used = bool(self.env._closeout_used_this_round)
                self.env._closeout_used_this_round = True
                try:
                    self.env.step(action)
                finally:
                    self.env._closeout_used_this_round = prev_used
            else:
                self.env.step(action)
        finally:
            if promo_sell_override:
                if had_instance_action_mask:
                    self.env.action_mask = prev_instance_action_mask  # type: ignore[method-assign]
                else:
                    self.env.__dict__.pop("action_mask", None)
            if roster_locked:
                if had_instance_auto_select:
                    self.env._auto_select_roster = prev_instance_auto_select  # type: ignore[method-assign]
                else:
                    self.env.__dict__.pop("_auto_select_roster", None)
        if buying_ethan:
            self._pending_ethan_flip_cov = buying_ethan_cov
        elif selling_ethan:
            self._ethan_flips_this_round += 1
            self._pending_ethan_flip_cov = None
        if action == ACT_REFRESH:
            self.clear_memory_override(["shop"])

    def _maybe_refine_with_lookahead(
        self,
        base_placed: tuple[PlacedUnit, ...],
        *,
        posture: str,
        locked_board: dict[tuple[int, int], str] | None,
        enable_lookahead: bool | None,
        lookahead_trials: int | None,
    ) -> tuple[PlacedUnit, ...]:
        """在关键波次试摆，仅接纳保留出战名单及锁格且优于原阵型的方案。"""
        self.last_lookahead_note = ""
        use_la = self.enable_lookahead_placement if enable_lookahead is None else bool(enable_lookahead)
        trials = int(self.lookahead_trials if lookahead_trials is None else lookahead_trials)
        if (not use_la) or trials <= 0 or len(base_placed) < 2:
            return base_placed
        is_critical_wave = (
            posture == "boss_push"
            or int(self.env.round_num) >= 12
            or bool(getattr(self.env.current_preview, "is_boss", False))
        )
        if not is_critical_wave:
            return base_placed
        spawns = getattr(self.env, "current_spawns", None)
        if not spawns:
            return base_placed
        try:
            seed_pl = TacticalPlacer.summarize_placements(self.env.map_data, list(base_placed))
            locked_cells: set[tuple[int, int]] | None = None
            if locked_board:
                base_cells = {(p.col, p.row) for p in base_placed}
                locked_cells = {c for c in locked_board.keys() if c in base_cells}
            # 若所有格均已锁定，没有可调整自由度则跳过
            if locked_cells and len(locked_cells) >= len(base_placed):
                return base_placed
            started = time.perf_counter()
            best_pl, meta = search_lookahead_placement(
                self.env.map_data,
                [p.unit for p in base_placed],
                spawns,
                seed_placement=seed_pl,
                has_flying=bool(self.env.current_preview.has_flying),
                combat_kwargs=self.env.build_combat_kwargs(),
                n_trials=trials,
                search_seed=2026 + int(self.env.round_num) * 37,
                combat_rng_seed=9100 + int(self.env.round_num) * 19,
                locked_cells=locked_cells,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            if not meta.get("improved", meta.get("improved_over_seed", False)):
                return base_placed
            proposed = best_pl.placed
            # 搜索只重排传入的干员。按实例核对，以区分同名但装备不同的卡。
            if sorted(id(p.unit) for p in proposed) != sorted(id(p.unit) for p in base_placed):
                return base_placed
            cells = {(p.col, p.row): p for p in proposed}
            if len(cells) != len(proposed):
                return base_placed
            if locked_board:
                original = {(p.col, p.row): p for p in base_placed}
                if any(cells.get(cell) != original.get(cell) for cell in locked_board):
                    return base_placed
        except Exception as exc:
            self.last_lookahead_note = f"[前瞻摆位回退] R{self.env.round_num} {type(exc).__name__}"
            return base_placed

        # 搜索器不提供计时字段。诊断信息缺失时也应保留已验证的改进。
        self.last_lookahead_note = (
            f"[前瞻摆位优化] R{self.env.round_num} 评估{meta.get('evals_used', '?')}次({elapsed_ms:.0f}ms)"
        )
        if isinstance(meta.get("dmg_ratio"), (int, float)):
            self.last_lookahead_note += (
                f" | 通关={'是' if meta.get('cleared') else '否'} 削血={100.0 * meta['dmg_ratio']:.1f}%"
                f" 掉血={meta.get('hp_damage', '?')}"
            )
        return proposed

    def _match_live_locks(
        self, specs: list[CombatUnitSpec],
        locked_board: dict[tuple[int, int], str],
        live_meta: dict[tuple[int, int], dict[str, Any]],
    ) -> dict[tuple[int, int], tuple[CombatUnitSpec, str | None]]:
        """先绑定实际在场的每张卡，再给预设和试摆分配剩余卡。"""
        previous = {(p.col, p.row): p for p in getattr(self.env.last_placement, "placed", ())}
        requests = []
        for cell, name in locked_board.items():
            tile = self.env.map_data.tiles.get(cell)
            if not name or tile is None:
                continue
            meta = live_meta.get(cell) or {}
            if not isinstance(meta, dict) or (meta.get("name") and meta["name"] != name):
                meta = {}
            old = previous.get(cell)
            if old and old.unit.name != name:
                old = None
            elite = meta.get("elite")
            priority = 0 if isinstance(elite, bool) else 1 if old is not None else 2
            if not isinstance(elite, bool):
                elite = old.unit.elite if old is not None else None
            raw_facing = meta.get("facing")
            facing = raw_facing.strip().lower() if isinstance(raw_facing, str) else None
            if facing not in FACINGS:
                facing = old.facing if old is not None and old.facing in FACINGS else None
            requests.append((priority, cell, name, elite, facing))

        # 同名卡可能少于识别到的格数。先完成精锐状态一致的匹配，再用余下副本补位。
        pool = list(specs)
        matched = {}
        pending = []
        for _, cell, name, elite, facing in sorted(requests, key=lambda req: req[0]):
            tile = self.env.map_data.tiles[cell]
            index = next((i for i, u in enumerate(pool)
                          if u.name == name and u.elite == elite and can_place_unit_on_tile(u, tile)), None)
            if index is None:
                pending.append((cell, name, facing))
            else:
                matched[cell] = pool.pop(index), facing
        for cell, name, facing in pending:
            tile = self.env.map_data.tiles[cell]
            index = next((i for i, u in enumerate(pool)
                          if u.name == name and can_place_unit_on_tile(u, tile)), None)
            if index is not None:
                matched[cell] = pool.pop(index), facing
        return matched

    def _fixed_live_placement(
        self,
        remaining: list[CombatUnitSpec],
        pinned: list[PlacedUnit],
        matched: dict[tuple[int, int], tuple[CombatUnitSpec, str | None]],
    ) -> tuple[list[PlacedUnit], list[CombatUnitSpec]]:
        """保留实机位置和朝向，分离尚未上场的干员。"""
        env = self.env
        fixed = list(pinned)
        pinned_cells = {(p.col, p.row) for p in fixed}
        assigned = {id(unit) for unit, _ in matched.values()}
        units = TacticalPlacer.sort_units_for_placement([u for u in remaining if id(u) not in assigned])
        for cell, (unit, facing) in matched.items():
            if cell in pinned_cells:
                continue
            placed = TacticalPlacer.place_unit_at_cell(
                env.map_data, unit, *cell, fixed, has_flying=env.current_preview.has_flying,
            )
            if placed is None:
                continue
            if facing in FACINGS:
                placed = PlacedUnit(
                    unit, *cell, facing, placed.is_high,
                    compute_attack_cells(*cell, unit.range_offsets, facing),
                    placed.is_sealed_ground, placed.special_terrain,
                    compute_attack_cells(*cell, unit.skill_range_offsets or unit.range_offsets, facing),
                )
            fixed.append(placed)
        return fixed, units

    def _plan_astra_tiles(
        self,
        remaining: list[CombatUnitSpec],
        pinned: list[PlacedUnit],
        locked_board: dict[tuple[int, int], str] | None,
        matched: dict[tuple[int, int], tuple[CombatUnitSpec, str | None]],
        enable_lookahead: bool | None,
        lookahead_trials: int | None,
    ) -> tuple[PlacedUnit, ...]:
        """保留预设、已知朝向和未识别占位，只试摆尚未部署的干员。"""
        env = self.env
        fixed, units = self._fixed_live_placement(remaining, pinned, matched)
        enabled = self.enable_lookahead_placement if enable_lookahead is None else enable_lookahead
        trials = self.lookahead_trials if lookahead_trials is None else int(lookahead_trials)
        budget = max(0, trials) if enabled else 0
        options = env.build_combat_kwargs() if budget and units else {}
        reserved = set(locked_board or ())
        # The controller may request the same board repeatedly while waiting
        # for the next screenshot. Reuse it only while all combat inputs match.
        key = (env.map_data, env.round_num, env.hp, env.current_preview, self._enemy_preview_known,
               tuple(units), tuple(fixed), reserved, options, budget)
        if self._astra_plan_cache is not None and key == self._astra_plan_cache[0]:
            plan = self._astra_plan_cache[1]
        else:
            plan = plan_astra_placement(
                env.map_data, units, env.current_preview, env.round_num, catalog=env.catalog.waves,
                combat_kwargs=options, hp=env.hp, fixed=tuple(fixed), reserved=reserved,
                trials=budget, uncertain=not self._enemy_preview_known,
            )
            self._astra_plan_cache = (key, plan)
        self.last_lookahead_note = (
            f"[{ASTRA_LABEL}] R{env.round_num} {plan.reason}，固定 {len(fixed)} 人，试摆 {plan.trials} 次"
        )
        return plan.placed

    def _confirmed_live_roster(
        self, confirmed: list[tuple[str, dict[str, Any]]],
    ) -> tuple[list[UnitInst], list[UnitInst]]:
        """按实机已确认的在场和待拖动名单构建一次性阵容，允许同名多张。"""
        pool = self.env.board + self.env.bench
        roster: list[UnitInst] = []
        for name, meta in confirmed:
            spec = self.env.catalog.operators.get(name)
            if spec is None:
                continue
            if not isinstance(meta, dict) or (meta.get("name") and meta["name"] != name):
                meta = {}
            elite = meta.get("elite")
            indices = [i for i, u in enumerate(pool) if u.spec.name == name]
            if indices:
                index = next((i for i in indices if pool[i].elite == elite), indices[0])
                unit = copy.copy(pool.pop(index))
            else:
                unit = UnitInst(spec)
            if isinstance(elite, bool):
                unit.elite = elite
            equips = [self._parse_equip_item(item) for item in meta.get("equips") or ()]
            verified = [eq for eq in equips if eq is not None]
            if verified:
                unit.equips = verified[:MAX_EQUIPS_PER_UNIT]
            roster.append(unit)
            if len(roster) >= self.env.deploy_cap:
                break
        # 整备区的远见、奇迹、投资人和卡西米尔替补仍影响战斗，保留原顺序。
        return roster, pool

    def _extract_nana_public_ctx(self) -> dict[str, Any]:
        """仅提取 100% 实机公开可见的摆位上下文，绝不访问隐藏刷怪表或 RNG。"""
        env = self.env
        counts = env._covenant_counts()
        active_map = dict(env._active_covenants(counts))
        sell_vals: dict[str, int] = {}
        for bu in env.board:
            sell_vals[bu.spec.name] = max(sell_vals.get(bu.spec.name, 0), int(bu.sell_value()))
        return {
            "round_num": int(env.round_num),
            "hp": int(env.hp),
            "level": int(env.level),
            "strategy_id": str(env.strategy_id or ""),
            "active_map": active_map,
            "layers": {k: int(v) for k, v in env.layers.items() if v > 0},
            "sell_vals": sell_vals,
            "difficulty_mode": str(getattr(env, "difficulty_mode", "mode_single_20")),
        }

    def _plan_nana_tiles(
        self,
        rem_specs: list[CombatUnitSpec],
        pinned_placed: list[PlacedUnit],
        locked_board: dict[tuple[int, int], str] | None,
        matched: dict[tuple[int, int], tuple[CombatUnitSpec, str | None]],
    ) -> tuple[PlacedUnit, ...] | None:
        """使用奈奈 V4 纯规则物理引擎生成完整 (col, row, facing) 阵型（支持锁格/保留在场朝向/预设锁位/防重格）。"""
        if plan_nana_wave_full is None:
            return None
        if not rem_specs:
            self.last_lookahead_note = (
                f"[{NANA_LABEL}] R{self.env.round_num} 全员均由预设锁位固定（{len(pinned_placed)} 人）"
                if pinned_placed
                else f"[{NANA_LABEL}] R{self.env.round_num} 暂无待摆干员"
            )
            return tuple(pinned_placed)

        env = self.env
        variant = "default"
        tag = NANA_LABEL
        pub_ctx = self._extract_nana_public_ctx()

        pinned_cells = {(p.col, p.row) for p in pinned_placed}
        # 预设与未匹配的实机格只作占位，不能再由规划器按同名抢走别格已绑定的副本。
        effective_locked = dict.fromkeys(locked_board or {}, "")
        effective_locked.update(dict.fromkeys(pinned_cells, ""))
        locked_facings = {}
        locked_elites = {}
        for cell, (unit, facing) in matched.items():
            if cell in pinned_cells:
                continue
            effective_locked[cell] = unit.name
            locked_elites[cell] = unit.elite
            if facing in FACINGS:
                locked_facings[cell] = facing
        # 同名同星级的副本仍可能装备不同，按已绑定的锁格顺序传给摆位器。
        prioritized = [matched[cell][0] for cell, name in effective_locked.items() if name]
        claimed = {id(unit) for unit in prioritized}
        ordered_rem = prioritized + [unit for unit in rem_specs if id(unit) not in claimed]
        pv = env.current_preview
        # 锁格顺序决定同名副本归属，不能排序后缓存。保留完整属性，防止沿用旧装备/精锐状态。
        cache_key = (
            env.map_data, variant, pv, pub_ctx, tuple(ordered_rem),
            tuple(effective_locked.items()), locked_facings, locked_elites, tuple(pinned_placed),
        )
        if self._nana_plan_cache is not None and self._nana_plan_cache[0] == cache_key:
            self.last_lookahead_note = self._nana_plan_cache[2]
            return self._nana_plan_cache[1]

        t0 = time.perf_counter()
        try:
            placed_rem = plan_nana_wave_full(
                map_data=env.map_data,
                units=ordered_rem,
                preview=pv,
                public_ctx=pub_ctx,
                locked_board=effective_locked or None,
                locked_facings=locked_facings or None,
                locked_elites=locked_elites or None,
                variant=variant,
            )
        except Exception as exc:
            self.last_lookahead_note = f"[{tag}] R{env.round_num} 摆位异常，回退默认摆位"
            print(f"[StrongholdMAA 警告] {self.last_lookahead_note}：{exc}", flush=True)
            if not locked_board:
                return None
            # 异常时仍须保留全部实机锁格，尤其是没有名字的占位和召唤物。
            fixed, free = self._fixed_live_placement(rem_specs, pinned_placed, matched)
            reserved = set(locked_board) | pinned_cells
            for unit in free:
                for cell in env.map_data.tiles:
                    if cell in reserved:
                        continue
                    placed = TacticalPlacer.place_unit_at_cell(
                        env.map_data, unit, *cell, fixed, has_flying=pv.has_flying,
                    )
                    if placed is not None:
                        fixed.append(placed)
                        reserved.add(cell)
                        break
            return tuple(fixed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        merged = tuple(pinned_placed) + tuple(placed_rem)
        note = (
            f"[{tag}] R{env.round_num} 纯规则联合摆位完成（{len(merged)} 人，"
            f"锁格 {len(effective_locked)}，耗时 {elapsed_ms:.1f}ms）"
        )
        self.last_lookahead_note = note
        self._nana_plan_cache = (cache_key, merged, note)
        return merged

    @staticmethod
    def _with_facing(placed: PlacedUnit, facing: str) -> PlacedUnit:
        """返回仅更新朝向与对应攻距覆盖格的新 PlacedUnit，不改动格位或单位属性。"""
        unit = placed.unit
        atk_cells = compute_attack_cells(placed.col, placed.row, unit.range_offsets, facing)
        sk_cells = (
            compute_attack_cells(placed.col, placed.row, unit.skill_range_offsets, facing)
            if unit.skill_range_offsets
            else atk_cells
        )
        return PlacedUnit(
            unit=unit,
            col=placed.col,
            row=placed.row,
            facing=facing,
            is_high=placed.is_high,
            attack_cells=atk_cells,
            is_sealed_ground=placed.is_sealed_ground,
            special_terrain=placed.special_terrain,
            skill_attack_cells=sk_cells,
        )

    @staticmethod
    def _make_locked_unknown_sentinel(tile: Any, col: int, row: int) -> tuple[CombatUnitSpec, PlacedUnit]:
        """构造未知实机占位哨兵，防止规划器将新干员重叠落到已被未识别友方/召唤物占据的格位。"""
        sentinel_spec = CombatUnitSpec(
            name="__LOCKED_UNKNOWN__",
            tier=1,
            elite=False,
            is_melee=not tile.is_high,
            is_healer=False,
            is_arts=False,
            atk=1.0,
            hp=1.0,
            defense=0.0,
            res=0.0,
            interval=1.0,
            aspd=100.0,
            block=0,
            skill_factor=1.0,
            regen_flat=0.0,
            no_heal=False,
            range_id="0-1",
            range_offsets=((0, 0),),
            priority_score=0.0,
        )
        sentinel_placed = PlacedUnit(
            unit=sentinel_spec,
            col=col,
            row=row,
            facing="right",
            is_high=tile.is_high,
            attack_cells=frozenset(),
            is_sealed_ground=tile.is_sealed_ground,
            special_terrain=tile.special_terrain,
        )
        return sentinel_spec, sentinel_placed

    @classmethod
    def _validate_oriented_placement(
        cls,
        base_placed: tuple[PlacedUnit, ...],
        raw_oriented: Any,
        *,
        locked_cells: frozenset[tuple[int, int]],
    ) -> tuple[PlacedUnit, ...]:
        """校验 orient 返回结果严格保持格位、干员、顺序与锁格朝向不变，并确保攻距覆盖与朝向一致。"""
        if not isinstance(raw_oriented, (tuple, list)):
            raise TypeError(f"orient 返回类型无效: {type(raw_oriented).__name__}")
        if len(raw_oriented) != len(base_placed):
            raise ValueError(f"orient 返回人数不匹配: {len(raw_oriented)} != {len(base_placed)}")
        validated: list[PlacedUnit] = []
        for idx, (old_p, new_p) in enumerate(zip(base_placed, raw_oriented)):
            if not isinstance(new_p, PlacedUnit):
                raise TypeError(f"orient 第 {idx} 项不是 PlacedUnit: {type(new_p).__name__}")
            if (new_p.col, new_p.row) != (old_p.col, old_p.row):
                raise ValueError(
                    f"orient 擅自改动第 {idx} 项格位: ({old_p.col},{old_p.row}) -> ({new_p.col},{new_p.row})"
                )
            if new_p.unit != old_p.unit:
                raise ValueError(
                    f"orient 擅自改动第 {idx} 项干员: {old_p.unit.name} -> {new_p.unit.name}"
                )
            if (
                new_p.is_high != old_p.is_high
                or new_p.is_sealed_ground != old_p.is_sealed_ground
                or new_p.special_terrain != old_p.special_terrain
            ):
                raise ValueError(f"orient 擅自改动第 {idx} 项地形属性")
            if not isinstance(new_p.facing, str) or new_p.facing not in FACINGS:
                raise ValueError(f"orient 返回非法朝向: {new_p.facing!r}")
            cell = (old_p.col, old_p.row)
            if cell in locked_cells:
                if new_p.facing != old_p.facing:
                    raise ValueError(
                        f"orient 擅自改动锁格 {cell} 朝向: {old_p.facing} -> {new_p.facing}"
                    )
                validated.append(old_p)
                continue
            expected_atk = compute_attack_cells(old_p.col, old_p.row, old_p.unit.range_offsets, new_p.facing)
            expected_sk = (
                compute_attack_cells(old_p.col, old_p.row, old_p.unit.skill_range_offsets, new_p.facing)
                if old_p.unit.skill_range_offsets
                else expected_atk
            )
            if (
                new_p.facing == old_p.facing
                and new_p.attack_cells == old_p.attack_cells
                and new_p.skill_attack_cells == old_p.skill_attack_cells
            ):
                validated.append(old_p)
            elif new_p.attack_cells == expected_atk and (
                new_p.skill_attack_cells == expected_sk
                or (not old_p.unit.skill_range_offsets and new_p.skill_attack_cells == frozenset())
            ):
                validated.append(new_p)
            else:
                validated.append(cls._with_facing(old_p, new_p.facing))
        return tuple(validated)

    def _apply_model_facing(
        self,
        placed: tuple[PlacedUnit, ...],
        *,
        locked_cells: frozenset[tuple[int, int]],
    ) -> tuple[PlacedUnit, ...]:
        """在合法落格和前瞻完成后，对最终布阵批量调用一次自主朝向策略，异常或非法输出时安全回退。"""
        if not placed or not self.uses_model_facing():
            return placed
        policy = self._facing_policy
        rnd = int(self.env.round_num)
        if self._preview_round == rnd and self.env.current_preview is not None:
            has_flying = bool(self.env.current_preview.has_flying)
        else:
            _, pub_pv = self.env.catalog.waves.forecast_wave(max(1, min(15, rnd)), None)
            has_flying = bool(pub_pv.has_flying)
        try:
            raw_oriented = policy.orient(
                self.env.map_data,
                placed,
                round_num=rnd,
                has_flying=has_flying,
                locked_cells=locked_cells,
            )
            validated = self._validate_oriented_placement(placed, raw_oriented, locked_cells=locked_cells)
        except Exception as exc:
            if self.model_only:
                raise DecisionUnavailable(f"模型朝向推理失败，未替换朝向。{exc}") from exc
            self.last_facing_note = f"[模型自主朝向回退] R{rnd} {type(exc).__name__}: {exc}"
            self.last_lookahead_note = (
                f"{self.last_lookahead_note} | {self.last_facing_note}"
                if self.last_lookahead_note
                else self.last_facing_note
            )
            print(f"[StrongholdMAA 警告] {self.last_facing_note}", flush=True)
            return placed
        changed = sum(1 for old_p, new_p in zip(placed, validated) if new_p.facing != old_p.facing)
        self.last_facing_note = (
            f"[模型自主朝向] R{rnd} 覆盖 {len(validated)} 人（调整 {changed}，锁格 {len(locked_cells)}）"
        )
        self.last_lookahead_note = (
            f"{self.last_lookahead_note} | {self.last_facing_note}"
            if self.last_lookahead_note
            else self.last_facing_note
        )
        return validated

    def _plan_boss_push_with_locks(
        self,
        specs: list[CombatUnitSpec],
        *,
        pinned_placed: list[PlacedUnit],
        locked_board: dict[tuple[int, int], str] | None,
        matched_live: dict[tuple[int, int], tuple[CombatUnitSpec, str | None]],
    ) -> tuple[PlacedUnit, ...]:
        """启用自主朝向策略时的 boss_push 落格：严守预设锁格、已有真实格与未知占位，其余干员按 boss_push 落位。"""
        has_flying = bool(self.env.current_preview.has_flying) if self.env.current_preview is not None else False
        if not pinned_placed and not locked_board:
            return TacticalPlacer.place(
                self.env.map_data,
                specs,
                posture="boss_push",
                has_flying=has_flying,
            ).placed
        fixed: list[PlacedUnit] = list(pinned_placed)
        used: set[tuple[int, int]] = {(p.col, p.row) for p in fixed}
        assigned_ids: set[int] = {id(p.unit) for p in fixed}
        for (lc, lr), (unit, known_facing) in matched_live.items():
            if (lc, lr) in used or id(unit) in assigned_ids:
                continue
            pu_lock = TacticalPlacer.place_unit_at_cell(
                self.env.map_data,
                unit,
                lc,
                lr,
                fixed,
                has_flying=has_flying,
            )
            if pu_lock is not None:
                if known_facing in FACINGS:
                    pu_lock = self._with_facing(pu_lock, known_facing)
                fixed.append(pu_lock)
                used.add((lc, lr))
                assigned_ids.add(id(unit))
        sentinels: list[PlacedUnit] = []
        if locked_board:
            for lc, lr in locked_board.keys():
                if (lc, lr) in used:
                    continue
                tile = self.env.map_data.tiles.get((lc, lr))
                if tile is None:
                    continue
                _, sentinel_pu = self._make_locked_unknown_sentinel(tile, lc, lr)
                sentinels.append(sentinel_pu)
                used.add((lc, lr))
        free_specs = [u for u in specs if id(u) not in assigned_ids]
        if free_specs:
            base_summary = TacticalPlacer.place(
                self.env.map_data,
                free_specs,
                posture="boss_push",
                has_flying=has_flying,
            )
            placed_with_sentinels = list(fixed) + sentinels
            for pu in base_summary.placed:
                if (pu.col, pu.row) not in used:
                    fixed.append(pu)
                    placed_with_sentinels.append(pu)
                    used.add((pu.col, pu.row))
                else:
                    alt = TacticalPlacer.sanitize_and_place_unit(
                        self.env.map_data,
                        pu.unit,
                        pu.col,
                        pu.row,
                        placed_with_sentinels,
                        posture="boss_push",
                        has_flying=has_flying,
                    )
                    if alt is None:
                        alt = TacticalPlacer.recommend_cell_for_unit(
                            self.env.map_data,
                            pu.unit,
                            placed_with_sentinels,
                            posture="boss_push",
                            has_flying=has_flying,
                        )
                    if alt is not None and (alt.col, alt.row) not in used:
                        fixed.append(alt)
                        placed_with_sentinels.append(alt)
                        used.add((alt.col, alt.row))
        return tuple(fixed)

    def plan_board_deployment(
        self,
        posture: str = "blue_turtle",
        locked_board: dict[tuple[int, int], str] | None = None,
        *,
        enable_lookahead: bool | None = None,
        lookahead_trials: int | None = None,
        confirmed_roster: list[tuple[str, dict[str, Any]]] | None = None,
        live_meta: dict[tuple[int, int], dict[str, Any]] | None = None,
    ) -> tuple[PlacedUnit, ...]:
        """预览排阵不能改变待执行的卖牌索引，也不能提前把待部署的单位记为上场。"""
        self.last_lookahead_note = ""
        self.last_facing_note = ""
        board, bench, original_map = self.env.board, self.env.bench, self.env.map_data
        try:
            # 首领波（R14/R15）无论模型类型（V7/V8、V6、Pivot/Rule、Astra、Nana）一律补齐驻场首领受击格，
            # 仅基于本回合公开预告或回合预测，不窥探抽样波次。
            rnd = self.env.round_num
            if rnd >= BOSS_ROUND_START:
                if self._preview_round == rnd and self._enemy_preview_known:
                    spawns = self.env.current_spawns
                else:
                    spawns, _ = self.env.catalog.waves.forecast_wave(rnd, None)
                self.env.map_data = original_map.for_wave(spawns)
            return self._plan_board_deployment(
                posture, locked_board, live_meta=live_meta, confirmed_roster=confirmed_roster,
                enable_lookahead=enable_lookahead, lookahead_trials=lookahead_trials,
            )
        finally:
            self.env.board, self.env.bench = board, bench
            self.env.map_data = original_map

    def _plan_board_deployment(
        self,
        posture: str = "blue_turtle",
        locked_board: dict[tuple[int, int], str] | None = None,
        *,
        live_meta: dict[tuple[int, int], dict[str, Any]] | None = None,
        confirmed_roster: list[tuple[str, dict[str, Any]]] | None = None,
        enable_lookahead: bool | None = None,
        lookahead_trials: int | None = None,
    ) -> tuple[PlacedUnit, ...]:
        """
        生成遵守全部官方地形与对空规则的精确棋盘落位与朝向：
          - 自定义预设锁位优先保留；
          - Astra 与奈奈按已确认的在场及待拖动名单试摆，保留已锁定干员、已知朝向与未知占位；
          - 其他模式的 boss_push 使用 TacticalPlacer(..., posture="boss_push")；
          - V7 / V8 模型 (obs=1227/2119, act=56)：先锁入已在场干员真实占位（若合法），再由 ONNX 逐格选位并经护栏校验；
          - Boss 波或 R12–R15 关键高压波自动启用轻量 Combat-Sim 前瞻优化（严守已锁格，失败无痕回退）；
          - 若当前单一 V7/V8 主模型加载了配套自主朝向策略，在合法落格和前瞻完成后对最终布阵调用一次 orient。
        """
        use_astra = self.uses_astra_placement()
        use_nana = self.uses_nana_placement()
        use_model_facing = self.uses_model_facing()
        respect_live_locks = use_astra or use_nana
        honor_live_locks = respect_live_locks or use_model_facing or self.model_only
        if honor_live_locks and confirmed_roster is not None:
            self.env.board, self.env.bench = self._confirmed_live_roster(confirmed_roster)
        elif "board" not in self._override_locked_fields and "bench" not in self._override_locked_fields:
            self.env._auto_select_roster()
            if self.custom_preset is not None:
                self._apply_preset_roster_priority()
        specs = self.env._build_buffed_combat_units()

        # 若启用了自定义预设阵容且开启了 lock_positions，优先将已拥有的预设干员精确锁在主人指定的 (col, row, facing)
        pinned_placed: list[PlacedUnit] = []
        pinned_cells: set[tuple[int, int]] = set()
        rem_specs = list(specs)
        norm_locked = (
            {(int(lc), int(lr)): str(lname or "") for (lc, lr), lname in locked_board.items()}
            if ((use_nana or use_model_facing or self.model_only) and locked_board)
            else locked_board
        )
        matched = (
            self._match_live_locks(specs, norm_locked or {}, live_meta or {})
            if honor_live_locks
            else {}
        )
        claimed = {id(unit) for unit, _ in matched.values()}
        if self.custom_preset is not None and bool(self.custom_preset.get("lock_positions", True)):
            by_name, _ = self._preset_slot_map()
            map_data = self.env.map_data
            # 优先放精锐、优先级更高的预设干员
            for u_entry in (self.custom_preset.get("units") or ()):
                if not isinstance(u_entry, dict):
                    continue
                nm = str(u_entry.get("name") or "").strip()
                col = int(u_entry.get("col", 0))
                row = int(u_entry.get("row", 0))
                facing = str(u_entry.get("facing") or "right")
                if facing not in VALID_FACINGS:
                    facing = "right"
                if not nm or (col, row) in pinned_cells:
                    continue
                cell = (col, row)
                tile = map_data.tiles.get(cell)
                if tile is None:
                    continue
                if honor_live_locks and norm_locked and cell in norm_locked:
                    if cell not in matched or matched[cell][0].name != nm:
                        continue
                    match_idx = next((i for i, sp in enumerate(rem_specs) if sp is matched[cell][0]), None)
                    if matched[cell][1] in FACINGS:
                        facing = matched[cell][1]
                else:
                    match_idx = max(
                        (i for i, sp in enumerate(rem_specs) if sp.name == nm and id(sp) not in claimed),
                        key=lambda i: rem_specs[i].elite, default=None,
                    )
                if match_idx is None:
                    continue
                sp = rem_specs[match_idx]
                if not can_place_unit_on_tile(sp, tile):
                    continue
                atk_cells = compute_attack_cells(col, row, sp.range_offsets, facing)
                sk_offs = getattr(sp, "skill_range_offsets", ()) or ()
                sk_cells = compute_attack_cells(col, row, sk_offs, facing) if sk_offs else frozenset()
                pinned_placed.append(
                    PlacedUnit(
                        unit=sp,
                        col=col,
                        row=row,
                        facing=facing,
                        is_high=tile.is_high,
                        attack_cells=atk_cells,
                        is_sealed_ground=tile.is_sealed_ground,
                        special_terrain=tile.special_terrain,
                        skill_attack_cells=sk_cells,
                    )
                )
                pinned_cells.add((col, row))
                rem_specs.pop(match_idx)

        if use_astra:
            return self._plan_astra_tiles(
                rem_specs, pinned_placed, locked_board, matched, enable_lookahead, lookahead_trials,
            )

        if use_nana:
            nana_placed = self._plan_nana_tiles(rem_specs, pinned_placed, norm_locked, matched)
            if nana_placed is not None:
                return nana_placed

        if self.model_only:
            if self.session is None:
                raise DecisionUnavailable("未加载模型，未执行规则摆位")
            if not self.is_v7_tile_model:
                # V6 emits a formation, not per-cell actions.
                return TacticalPlacer.place(
                    self.env.map_data, specs, posture=posture,
                    has_flying=self.env.current_preview.has_flying,
                ).placed
            placed = self._plan_v7_model_tiles(
                fallback_posture=posture, locked_board=norm_locked, specs=specs,
                matched_live=matched, preserve_known_facing=True,
            )
            if use_model_facing and placed:
                locked_cells = frozenset((p.col, p.row) for p in placed if (p.col, p.row) in matched)
                return self._apply_model_facing(placed, locked_cells=locked_cells)
            return placed

        if use_model_facing:
            if posture == "boss_push":
                placed = self._plan_boss_push_with_locks(
                    specs,
                    pinned_placed=pinned_placed,
                    locked_board=norm_locked,
                    matched_live=matched,
                )
            elif rem_specs:
                placed = self._plan_v7_model_tiles(
                    fallback_posture=posture,
                    locked_board=norm_locked,
                    specs=specs,
                    pinned_placed=pinned_placed,
                    matched_live=matched,
                    preserve_known_facing=True,
                )
            else:
                placed = tuple(pinned_placed)

            effective_lock_board: dict[tuple[int, int], str] | None = None
            if norm_locked or pinned_placed:
                effective_lock_board = dict(norm_locked or {})
                for p in pinned_placed:
                    effective_lock_board[(p.col, p.row)] = p.unit.name
            placed = self._maybe_refine_with_lookahead(
                placed,
                posture=posture,
                locked_board=effective_lock_board,
                enable_lookahead=enable_lookahead,
                lookahead_trials=lookahead_trials,
            )
            if not self.uses_model_facing() or not placed:
                return placed
            placed_cells = {(p.col, p.row) for p in placed}
            locked_cells = frozenset(
                (pinned_cells | set(norm_locked.keys() if norm_locked else ())) & placed_cells
            )
            return self._apply_model_facing(placed, locked_cells=locked_cells)

        if pinned_placed:
            if not rem_specs:
                return tuple(pinned_placed)
            # 其余非预设/非法格回退干员由原有摆位器在剩余合法格中补全，严禁与预设格重叠
            base_summary = TacticalPlacer.place(
                self.env.map_data,
                rem_specs,
                posture=posture,
                has_flying=self.env.current_preview.has_flying,
            )
            merged: list[PlacedUnit] = list(pinned_placed)
            used = set(pinned_cells)
            has_flying = self.env.current_preview.has_flying
            for pu in base_summary.placed:
                if (pu.col, pu.row) not in used:
                    merged.append(pu)
                    used.add((pu.col, pu.row))
                else:
                    alt = TacticalPlacer.sanitize_and_place_unit(
                        self.env.map_data,
                        pu.unit,
                        pu.col,
                        pu.row,
                        merged,
                        has_flying=has_flying,
                    )
                    if alt is not None and (alt.col, alt.row) not in used:
                        merged.append(alt)
                        used.add((alt.col, alt.row))
            return tuple(merged)

        if posture == "boss_push":
            summary = TacticalPlacer.place(
                self.env.map_data,
                specs,
                posture="boss_push",
                has_flying=self.env.current_preview.has_flying,
            )
            return self._maybe_refine_with_lookahead(
                summary.placed,
                posture=posture,
                locked_board=locked_board,
                enable_lookahead=enable_lookahead,
                lookahead_trials=lookahead_trials,
            )
        if self.session is not None and self.is_v7_tile_model:
            v7_placed = self._plan_v7_model_tiles(fallback_posture=posture, locked_board=locked_board)
            return self._maybe_refine_with_lookahead(
                v7_placed,
                posture=posture,
                locked_board=locked_board,
                enable_lookahead=enable_lookahead,
                lookahead_trials=lookahead_trials,
            )
        summary = TacticalPlacer.place(
            self.env.map_data,
            specs,
            posture=posture,
            has_flying=self.env.current_preview.has_flying,
        )
        return self._maybe_refine_with_lookahead(
            summary.placed,
            posture=posture,
            locked_board=locked_board,
            enable_lookahead=enable_lookahead,
            lookahead_trials=lookahead_trials,
        )

    def _plan_v7_model_tiles(
        self,
        *,
        fallback_posture: str = "blue_turtle",
        locked_board: dict[tuple[int, int], str] | None = None,
        specs: list[CombatUnitSpec] | None = None,
        pinned_placed: list[PlacedUnit] | None = None,
        matched_live: dict[tuple[int, int], tuple[CombatUnitSpec, str | None]] | None = None,
        preserve_known_facing: bool = False,
    ) -> tuple[PlacedUnit, ...]:
        """在影子环境内无副作用运行 V7 逐格选位推理（感知实机已占格 + 规则护栏纠偏 + 自动定朝向）。"""
        prev_in_place = self.env.in_placement_phase
        prev_pending = list(self.env._pending_place_units)
        prev_placed = list(self.env._placed_this_wave)
        try:
            raw_units = list(specs) if specs is not None else self.env._build_buffed_combat_units()
            ordered_units = TacticalPlacer.sort_units_for_placement(raw_units)
            if not ordered_units:
                return ()
            has_healer = any(u.is_healer for u in ordered_units)
            has_flying = bool(self.env.current_preview.has_flying) if self.env.current_preview is not None else False

            locked_specs: list[Any] = []
            locked_placed: list[PlacedUnit] = []
            unplaced_specs = list(ordered_units)
            pinned_cells: set[tuple[int, int]] = set()
            if pinned_placed:
                pinned_ids = {id(p.unit) for p in pinned_placed}
                locked_specs.extend(p.unit for p in pinned_placed)
                locked_placed.extend(pinned_placed)
                pinned_cells = {(p.col, p.row) for p in pinned_placed}
                unplaced_specs = [u for u in unplaced_specs if id(u) not in pinned_ids]

            if locked_board:
                occupied_lock = set(locked_board.keys()) | pinned_cells
                for (lc, lr), lname in locked_board.items():
                    if (lc, lr) in pinned_cells:
                        continue
                    tile = self.env.map_data.tiles.get((lc, lr))
                    if tile is None:
                        continue
                    if preserve_known_facing:
                        live_entry = (matched_live or {}).get((lc, lr))
                        if live_entry is None:
                            sentinel_spec, sentinel_pu = self._make_locked_unknown_sentinel(tile, lc, lr)
                            locked_specs.append(sentinel_spec)
                            locked_placed.append(sentinel_pu)
                            continue
                        u, known_facing = live_entry
                        match_idx = next((idx for idx, cand in enumerate(unplaced_specs) if id(cand) == id(u)), None)
                        if match_idx is None:
                            sentinel_spec, sentinel_pu = self._make_locked_unknown_sentinel(tile, lc, lr)
                            locked_specs.append(sentinel_spec)
                            locked_placed.append(sentinel_pu)
                            continue
                        pu_lock = TacticalPlacer.place_unit_at_cell(
                            self.env.map_data,
                            u,
                            lc,
                            lr,
                            locked_placed,
                            has_flying=has_flying,
                        )
                        if pu_lock is None and self.model_only:
                            raise DecisionUnavailable(f"在场干员 {u.name} 的位置 ({lc},{lr}) 无法核实，未重新分配该格")
                        if pu_lock is not None:
                            if known_facing in FACINGS:
                                pu_lock = self._with_facing(pu_lock, known_facing)
                            locked_specs.append(u)
                            locked_placed.append(pu_lock)
                            unplaced_specs.pop(match_idx)
                        continue
                    match_idx = next((idx for idx, u in enumerate(unplaced_specs) if u.name == lname), None)
                    if match_idx is None:
                        # 实机该格已被未记名/不在影子账本中的友方单位占据：用占位哨兵锁格，防止 V7 把新干员重叠摆上去！
                        sentinel_spec, sentinel_pu = self._make_locked_unknown_sentinel(tile, lc, lr)
                        locked_specs.append(sentinel_spec)
                        locked_placed.append(sentinel_pu)
                        continue
                    u = unplaced_specs[match_idx]
                    if not can_place_unit_on_tile(u, tile):
                        occupied_lock.discard((lc, lr))
                        continue
                    # 仅当场上有空高台/封锁格却把远程锁在路径格上时才不锁定，交由护栏重新安置到高台
                    if (not u.is_melee) and tile.on_route and (not tile.is_high) and (not tile.is_sealed_ground):
                        has_safe_alt = any(
                            (tc, tr) not in occupied_lock and can_place_unit_on_tile(u, tt)
                            and (tt.is_high or tt.is_sealed_ground or (not tt.on_route))
                            for (tc, tr), tt in self.env.map_data.tiles.items()
                        )
                        if has_safe_alt:
                            occupied_lock.discard((lc, lr))
                            continue
                    # 重装/3阻挡干员若误站在封锁地面格且场上还有未占用的合法路径格，跳过锁定交由护栏移回路径阻挡格
                    op_spec = self.env.catalog.operators.get(u.name)
                    is_def_unit = bool(
                        getattr(u, "is_defender", False)
                        or u.block >= 3
                        or (op_spec is not None and op_spec.profession == "重装")
                    )
                    if is_def_unit and tile.is_sealed_ground:
                        has_route_alt = any(
                            (tc, tr) not in occupied_lock and can_place_unit_on_tile(u, tt) and tt.on_route
                            for (tc, tr), tt in self.env.map_data.tiles.items()
                        )
                        if has_route_alt:
                            occupied_lock.discard((lc, lr))
                            continue
                    pu_lock = TacticalPlacer.place_unit_at_cell(
                        self.env.map_data,
                        u,
                        lc,
                        lr,
                        locked_placed,
                        has_flying=has_flying,
                    )
                    if pu_lock is not None:
                        locked_specs.append(u)
                        locked_placed.append(pu_lock)
                        unplaced_specs.pop(match_idx)

            self.env.in_placement_phase = True
            self.env._pending_place_units = locked_specs + unplaced_specs
            self.env._placed_this_wave = list(locked_placed)

            for cur_u in unplaced_specs:
                cur_idx = len(self.env._placed_this_wave)
                if cur_idx >= len(self.env._pending_place_units):
                    break
                mask = self.env.action_mask()
                tile_slice = mask[ACT_PLACE_START : ACT_PLACE_START + BOARD_TILE_COUNT]
                if not tile_slice.any():
                    # 当前干员无合法空格时弹出待摆队列项，防止后续干员特征与掩码错位 1 格！
                    self.env._pending_place_units.pop(cur_idx)
                    continue
                if self.model_only:
                    # Choose once. A legal tile must survive unchanged, even on a boss wave.
                    act, _ = self._model_action(stage="逐格摆位")
                    row, col = divmod(act - ACT_PLACE_START, BOARD_COLS)
                    pu = TacticalPlacer.place_unit_at_cell(
                        self.env.map_data, cur_u, col, row, self.env._placed_this_wave, has_flying=has_flying,
                    )
                    if pu is None or (pu.col, pu.row) != (col, row):
                        raise DecisionUnavailable(f"{cur_u.name} 模型落点 ({col},{row}) 无法确认，未改放其他格")
                    self.env._placed_this_wave.append(pu)
                    continue
                obs = self._build_model_obs()
                if mask.shape[0] > self.model_num_actions:
                    mask = mask[: self.model_num_actions]
                elif mask.shape[0] < self.model_num_actions:
                    mask = np.pad(mask, (0, self.model_num_actions - mask.shape[0]), constant_values=False)
                try:
                    logits, _ = self.session.run(
                        None,
                        {"obs": obs[None, :], "action_mask": mask[None, :].astype(np.bool_)},
                    )
                except Exception as exc:
                    print(f"[StrongholdMAA 警告] V7 逐格摆位 ONNX 异常（已自动回退规则摆位）：{exc}", flush=True)
                    if self.pivot_mode is not None and self._pivot_locked_faction is not None:
                        self._pivot_sess_cache.pop(self._pivot_locked_faction, None)
                        self._pivot_failed_factions.add(self._pivot_locked_faction)
                        self._pivot_active_model_rel = None
                    self.session = None
                    self.model_loaded_path = None
                    self.is_v7_tile_model = False
                    self._sync_env_v7_mode()
                    return TacticalPlacer.place(
                        self.env.map_data,
                        self.env._build_buffed_combat_units(),
                        posture=fallback_posture,
                        has_flying=has_flying,
                    ).placed
                masked_logits = np.where(mask, logits[0], -1e9)
                act = int(np.argmax(masked_logits))
                pu: PlacedUnit | None = None
                if ACT_PLACE_START <= act < ACT_PLACE_START + BOARD_TILE_COUNT:
                    row, col = divmod(act - ACT_PLACE_START, BOARD_COLS)
                    pu = TacticalPlacer.sanitize_and_place_unit(
                        self.env.map_data,
                        cur_u,
                        col,
                        row,
                        self.env._placed_this_wave,
                        posture=fallback_posture,
                        has_flying=has_flying,
                        has_healer=has_healer,
                    )
                if pu is None:
                    pu = TacticalPlacer.recommend_cell_for_unit(
                        self.env.map_data,
                        cur_u,
                        self.env._placed_this_wave,
                        posture=fallback_posture,
                        has_flying=has_flying,
                        has_healer=has_healer,
                    )
                cur_op_spec = self.env.catalog.operators.get(cur_u.name)
                cur_is_def = bool(
                    getattr(cur_u, "is_defender", False)
                    or cur_u.block >= 3
                    or (cur_op_spec is not None and cur_op_spec.profession == "重装")
                )
                if cur_is_def and pu is not None and pu.is_sealed_ground:
                    occ_now = {(p.col, p.row) for p in self.env._placed_this_wave}
                    route_alts = [
                        tt
                        for (tc, tr), tt in self.env.map_data.tiles.items()
                        if (tc, tr) not in occ_now and can_place_unit_on_tile(cur_u, tt) and tt.on_route
                    ]
                    if route_alts:
                        best_rt = min(route_alts, key=lambda t: (t.dist_to_blue, -t.route_hits))
                        pu_rt = TacticalPlacer.place_unit_at_cell(
                            self.env.map_data,
                            cur_u,
                            best_rt.col,
                            best_rt.row,
                            self.env._placed_this_wave,
                            has_flying=has_flying,
                        )
                        if pu_rt is not None:
                            pu = pu_rt
                if pu is not None:
                    self.env._placed_this_wave.append(pu)
                else:
                    self.env._pending_place_units.pop(cur_idx)
            return tuple(p for p in self.env._placed_this_wave if p.unit.name != "__LOCKED_UNKNOWN__")
        finally:
            self.env.in_placement_phase = prev_in_place
            self.env._pending_place_units = prev_pending
            self.env._placed_this_wave = prev_placed

    @staticmethod
    def action_name(action: int) -> str:
        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            return f"买商店卡位#{action - ACT_BUY_START}"
        if action == ACT_UPGRADE:
            return "升级商店"
        if action == ACT_REFRESH:
            return "刷新商店"
        if action == ACT_FREEZE:
            return "切换冻结"
        if ACT_SELL_START <= action < ACT_SELL_START + 10:
            return f"卖整备区#{action - ACT_SELL_START}"
        if action == ACT_EQUIP_DPS:
            return "给主C穿攻装"
        if action == ACT_EQUIP_TANK:
            return "给主坦穿防装"
        if action == ACT_SELL_EQUIP:
            return "卖多余装备"
        if action == ACT_END_BALANCED:
            return "结束休整[均衡高台/V7逐格摆位]"
        if action == ACT_END_FRONTPUSH:
            return "结束休整[前压集火]"
        if action == ACT_END_TURTLE:
            return "结束休整[蓝门铁桶]"
        if ACT_PICK_STRAT_START <= action < ACT_PICK_STRAT_START + 3:
            return f"开局选策略#{action - ACT_PICK_STRAT_START}"
        if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
            row, col = divmod(action - ACT_PLACE_START, BOARD_COLS)
            return f"摆位->({col},{row})"
        return f"动作#{action}"
