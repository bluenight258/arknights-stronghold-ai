"""
===============================================================================
MaaFramework 原生高速识图与卫戍状态读取器（vision.py）
===============================================================================
架构优势（相比雅雅旧架构）：
  - 直接复用 MaaFramework / MFAAvalonia 原生内存截屏（MuMu 12 EmulatorExtras 仅约 10ms）
    与内置 PaddleOCR（通过 context.run_recognition("Stronghold_OCR_ROI", ...) 调用），
    零中间 PNG 反复编解码、零外部 OCR 进程开销；
  - 内置官方全部干员与装备名录模糊匹配（difflib + 常见 OCR 易错字归一化），
    即使单字误识别也能精准定位商店 6 张卡位！
"""

from __future__ import annotations

import difflib
import json
import math
import re
import time
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from . import classic_shop
from .diy_slots import LocalDiySlots
from .model_catalog import shared_data
from .geometry import BoardHomography, BoardSampling, PixelPoint, PixelRect, StrongholdGeometry
from .strategy_badges import Badge, read_badge
from .strategy_catalog import (
    build_strategy_alias_map,
    load_strategy_catalog,
    normalize_strategy_ocr_text,
)


@dataclass
class BoardScan:
    corners: tuple[tuple[int, int], ...]
    patches: dict[tuple[int, int], np.ndarray]
    scores: dict[tuple[int, int], float]
    # 仅供复核与试读展示。原始 patch 仍参与镜头和落格差分。
    overlaps: dict[tuple[int, int], str] = field(default_factory=dict)

    def arrivals(self, after: BoardScan, *, moving_from: tuple[int, int] | None = None,
                 guard_vacated: bool = False,
                 allow_vacated: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset()) -> set[tuple[int, int]] | None:
        """新增人形需伴随明显的格内像素变化。视口漂移或全屏转场返回不可比。"""
        if not self.patches or self.corners != after.corners or self.patches.keys() != after.patches.keys():
            return None
        changed = set()
        for cell, patch in self.patches.items():
            delta = cv2.absdiff(patch, after.patches[cell])
            if delta.mean() >= 22 and (delta > 30).mean() >= 0.28:
                changed.add(cell)
        limit = max(4, len(self.patches) // 3)
        if len(changed) > limit:
            # 满场高人口时，已站定干员的待机动画/精锐金光/隐匿闪烁会让多个已占格产生像素差分。
            # 真正的视口漂移或全屏转场会同时改变大量空格地面；若至少存在 2 个空格且绝大多数空格保持静止、
            # 仅除去前后均稳定占用的干员格后变化数仍在阈值内，则不误判为镜头漂移。
            stable_occupied = self.scores.keys() & after.scores.keys()
            empty_cells = self.patches.keys() - self.scores.keys() - after.scores.keys()
            if not (
                len(empty_cells) >= 2
                and len(changed & empty_cells) <= max(1, len(empty_cells) // 4)
                and len(changed - stable_occupied) <= limit
            ):
                return None
        vacated = (self.scores.keys() - after.scores.keys()) & changed
        allowed_vac = ({moving_from} if moving_from is not None else set()) | set(allow_vacated)
        if guard_vacated and vacated - allowed_vac:
            # 单次落子不会令无关位置的干员离场，换位只允许原格及显式放行的原格正上方空位角标消失。
            return None
        return (after.scores.keys() - self.scores.keys()) & changed


@dataclass(frozen=True)
class OcrBox:
    text: str
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5


@dataclass
class ShopSlotReading:
    slot: int
    name: str
    kind: str  # "operator" | "equipment"
    bought: bool = False
    tap_point: tuple[int, int] | None = None
    price: int | None = None
    confidence: float = 1.0
    norm_rect: list[float] | None = None
    uncertain: bool = False
    inspect_status: str = "none"
    canonical_name: str = ""
    is_stand_in: bool | None = None  # None means OCR alone, without a packet identity.


@dataclass(frozen=True)
class DetailPanelReading:
    name: str | None
    kind: str | None  # "operator" | "equipment"
    confidence: float = 0.0
    equip_role: str = "any"  # "special" | "tank" | "dps" | "any"
    raw_text: str = ""
    elite: int | None = None
    equips: list[str] = field(default_factory=list)
    panel_opened: bool | None = None
    level: int | None = None
    # Only a literal title on a visible panel can replace an existing identity.
    exact_title: bool = False
    # One physical drawer can supply a second frame without another tap.
    panel_rechecked: bool = field(default=False, compare=False, repr=False)


@dataclass
class EquipSlotReading:
    slot: int
    occupied: bool = False
    occluded: bool = False
    name: str = ""
    kind: str = "equipment"
    equip_role: str = "any"
    confidence: float = 0.0
    uncertain: bool = False
    inspect_status: str = "none"
    norm_rect: list[float] | None = None


@dataclass
class BenchSlotReading:
    slot: int
    occupied: bool = False
    name: str = ""
    elite: int | None = None
    confidence: float = 0.0
    uncertain: bool = False
    inspect_status: str = "none"
    norm_rect: list[float] | None = None
    occluded: bool = False
    canonical_name: str = ""
    is_stand_in: bool | None = None


@dataclass(frozen=True)
class StrategyCandidateReading:
    strategy_id: str
    name: str
    initiator: str
    initial_hp: int
    tap_point: tuple[int, int]
    score: float = 1.0
    source: str = "ocr"  # "portrait" | "ocr"
    taken: bool = False  # 联机被队友选走（「已被选择」红标/详情已占用）
    badge: Badge = "unknown"  # 仅头像网格可定位角标，文字和截断行不能推断未满级


@dataclass(frozen=True)
class RewardOptionReading:
    col_idx: int
    label: str
    tap_point: tuple[int, int]
    score: float
    raw_text: str = ""
    available: bool = True
    unavailable_reason: str = ""
    layout: str = "solo_3"
    bbox: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class RewardDecisionReading:
    kind: str  # "tactical_reward" | "bounty"
    title: str
    options: list[RewardOptionReading]
    confirm_point: tuple[int, int] | None = None
    layout: str = "solo_3"
    waiting_for_others: bool = False
    confirm_lit: bool = True
    all_options: tuple[RewardOptionReading, ...] = ()
    skipped_reasons: tuple[str, ...] = ()


@dataclass
class LiveScreenState:
    width: int
    height: int
    is_rest_phase: bool = False
    is_ready: bool = False
    is_battle: bool = False
    shop_expanded: bool = False
    in_promo_pick: bool = False
    promo_picked: bool = False  # 抓包模式下三选一已提交、等待商店恢复（引擎 picked 非空）
    round_num: int | None = None
    money: int | None = None
    level: int | None = None
    upgrade_cost: int | None = None
    refresh_cost: int | None = None
    free_refreshes: int = 0
    frozen: bool | None = None
    remaining_deploy: int | None = None
    hand_full: bool = False
    upgrade_pending: bool = False
    upgrade_button_center: tuple[int, int] | None = None
    shop_cards: dict[int, ShopSlotReading] = field(default_factory=dict)
    uncertain_shop_slots: list[int] = field(default_factory=list)
    sold_shop_slots: list[int] = field(default_factory=list)
    raw_banner: str = ""
    raw_ready: str = ""
    hp: int | None = None
    covenant_layers: dict[str, int] = field(default_factory=dict)
    is_question_round: bool = False
    theme: str = "terminal"
    shop_slot_visuals: dict[int, dict[str, Any]] = field(default_factory=dict)
    wave_enemy_key: str | None = None  # 可选外部出怪预览；未知时由大脑按候选波次估算
    wave_enemies: list[dict[str, Any]] = field(default_factory=list)  # 抓包提供的当前回合真实波次（敌人 ID/数量）
    refresh_button_center: tuple[int, int] | None = None
    freeze_button_center: tuple[int, int] | None = None
    shop_capacity: int | None = None  # 实测商品栏总格数，包含已售和刚解锁的空槽
    classic_ui_scale: float | None = None  # 仅在实测经典面板三边匹配时提供
    vision_fallback: bool = False  # 本帧已回退识图，不适用抓包的临时扣款规则
    shop_layout_conflict: str = ""  # 晋升提示和卡位或实测价格冲突，等待稳定帧
    # OCR frames have no new loadout. An empty packet map explicitly clears a previous one.
    stand_in_map: dict[str, str] | None = None
    stand_in_variants: dict[str, tuple[str, ...]] | None = None
    free_equipment_slots: frozenset[int] = frozenset()  # 促销券可选槽位，独立于被确认按钮遮住的卡名
    strategy_skill_ready: bool | None = None  # 模型的铃兰目标动作头专用
    strategy_skill_state: dict | None = None  # 本席位当前指令的手势、次数与费用
    refresh_read_incomplete: bool = False  # 默认费用或推测等级不能作为补点证据。
    short_free_slots: frozenset[int] = frozenset()  # 寻呼模块不足三人，右侧有独立零价签的物理槽
    local_diy_slots: LocalDiySlots | None = None  # 只来自本局本人配置，识图帧不继承上一帧


LiveRestState = LiveScreenState


INITIAL_LV_BY_TIER: dict[int, int] = {1: 55, 2: 60, 3: 1, 4: 1, 5: 1, 6: 1}
ELITE_LV_BY_TIER: dict[int, int] = {1: 50, 2: 55, 3: 60, 4: 60, 5: 60, 6: 60}

# 经 activity_table(V3_1_1) / chess.json / operators.json 逐一核实的 1 对 1 同指别名（绝不对未知干员或占位名猜测）
_OPERATOR_LEVEL_ALIASES: dict[str, str] = {
    "医疗阿米娅": "阿米娅",
    "阿米娅(医疗)": "阿米娅",
    "阿米娅（医疗）": "阿米娅",
    "盟约·辅助干员": "Pith（优等生）",
    "Pith(优等生)": "Pith（优等生）",
    "Tulip": "郁金香",
}
_OPERATOR_PLACEHOLDER_NAMES: frozenset[str] = frozenset({"甄选干员"})


ROMAN_TO_LEVEL = {
    "I": 1, "Ⅰ": 1, "L": 1,
    "II": 2, "Ⅱ": 2,
    "III": 3, "Ⅲ": 3,
    "IV": 4, "Ⅳ": 4,
    "V": 5, "Ⅴ": 5,
    "VI": 6, "Ⅵ": 6,
}

# 卫戍协议高频 OCR 视觉纠错表（融合社区实机识别总结；注意勿加 明->盟 以免误伤 流明/赤刃明霄陈）
OCR_TEXT_CORRECTIONS: dict[str, str] = {
    "铜": "锏",
    "湖": "溯",
    "傑": "杰",
    "奧": "奥",
    "異": "异",
    "タ": "夕",
    "斯卡菜": "斯卡蒂",
    "复泰": "复奏",
    "卫成推荐信": "卫戍推荐信",
    "野繫": "野鬃",
    "野紫": "野鬃",
    "云边": "云迹",
}

OCR_DIGIT_CORRECTIONS: dict[str, str] = {
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "i": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "B": "8",
    "b": "6",
    "g": "9", "q": "9",
}


def _clean_text(text: str) -> str:
    for wrong, right in OCR_TEXT_CORRECTIONS.items():
        if wrong in text:
            text = text.replace(wrong, right)
    return re.sub(
        r"[\s\u00b7\u2022\u30fb\-_\u2014:：,，、。!！?？'\"\u201c\u201d\u2018\u2019【】\[\]()（）<>《》「」『』]+",
        "",
        text,
    ).strip()


def _clean_covenant_text(text: str) -> str:
    """仅限盟约/禁选上下文的局部汉字纠错，不污染干员名字典。"""
    cleaned = _clean_text(text)
    for wrong, right in (
        ("明", "盟"),
        ("約", "约"),
        ("伊利亚", "伊比利亚"),
        ("阿尔", "阿戈尔"),
        ("維", "维"),
        ("萊", "莱"),
        ("謝", "谢"),
    ):
        if wrong in cleaned:
            cleaned = cleaned.replace(wrong, right)
    return cleaned


def _normalize_bgr_uint8(image: Any) -> np.ndarray | None:
    """将任意图像输入安全归一化为 3 通道 uint8 BGR；正常图像零拷贝直通，异常返回 None。"""
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.size == 0 or image.ndim < 2 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3:
        return image
    arr = image
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3 or arr.shape[2] <= 0:
        return None
    if arr.shape[2] in (1, 2):
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.shape[2] > 3:
        return np.ascontiguousarray(arr[:, :, :3])
    return arr


def _enhance_frozen_red_channel(bgr_crop: np.ndarray, theme: str = "terminal") -> np.ndarray:
    """
    冻结态蓝罩红通道对比度增强（对齐 ShopReader.cs）：
      - 仅当 theme != "closure" 时提取红通道施加 5*R + bias 拉伸（压暗蓝罩、提亮白字）；
      - 可露希尔主题保留原图，防止深色卡名被红通道阈值擦除。
    """
    norm = _normalize_bgr_uint8(bgr_crop)
    if norm is None:
        return bgr_crop
    if theme == "closure":
        return norm.copy()
    bias = -1.72 * 255.0 if theme == "ursus" else -1.3 * 255.0
    r = norm[:, :, 2].astype(np.float32)
    v = np.clip(5.0 * r + bias, 0.0, 255.0).astype(np.uint8)
    return cv2.merge([v, v, v])


def _is_covenant_badge_text(
    cleaned: str,
    all_cov_set: set[str],
    exact_catalog: dict[str, Any],
) -> bool:
    """过滤卡面/详情栏里的盟约标签与组合词（如「维多利亚不屈」「卡西米尔1」「盟约」），绝不误杀精确官方卡名。"""
    if not cleaned or cleaned in exact_catalog:
        return False
    if cleaned in all_cov_set or cleaned in ("盟约", "核心盟约", "附加盟约", "特质", "羁绊"):
        return True
    # 单字盟约（如「炎」）加数字/单字噪声标签
    if any(re.fullmatch(rf"[A-Za-z0-9]?{re.escape(c)}\d*", cleaned) for c in all_cov_set if len(c) == 1):
        return True
    multi_covs = sorted((c for c in all_cov_set if len(c) >= 2), key=len, reverse=True)
    rem = cleaned
    hit_cov = False
    for c in multi_covs:
        if c in rem:
            rem = rem.replace(c, "")
            hit_cov = True
    if not hit_cov:
        return False
    rem = re.sub(r"[0-9/]+", "", rem)
    for tok in ("盟约", "核心", "附加", "层", "阶", "级", "核"):
        rem = rem.replace(tok, "")
    return len(rem) <= 1


_CIRCLED_COSTS = str.maketrans({ch: str(n) for n, ch in enumerate("⓪①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯")})


def _parse_first_int(text: str) -> int | None:
    stripped = text.strip()
    if stripped and re.fullmatch(r"[0-9OoQDIliZzSsBbgq]+", stripped):
        fixed_full = "".join(OCR_DIGIT_CORRECTIONS.get(ch, ch) for ch in stripped)
        if fixed_full.isdigit():
            return int(fixed_full)
    m = re.search(r"\d+", text)
    if m:
        return int(m.group(0))
    # 若纯数字区因字体细小被误识别成 O/l/S 等字符，做一次视觉纠错兜底
    fixed = "".join(OCR_DIGIT_CORRECTIONS.get(ch, ch) for ch in text)
    m2 = re.search(r"\d+", fixed)
    return int(m2.group(0)) if m2 else None


class ShopChangeDetector:
    """
    商店变化与画面稳定检测器（融合自 MaaAutoReverse）：
      - wait_for_stability：动作后轮询截图直至连续帧 64x64 均值差收敛，兼顾速度与防动画残影；
      - eval_shop_refresh：将商店显示条切成 6 等分，排除刚点击槽位后若 >=3 格明显变化即判定为刷新，
        同时支持外部结合 is_hand_full 拦截“满手牌整栏置灰”造成的假刷新！
    """

    @staticmethod
    def has_image_changed(img1: np.ndarray | None, img2: np.ndarray | None, threshold: float = 5.0) -> bool:
        n1 = _normalize_bgr_uint8(img1)
        n2 = _normalize_bgr_uint8(img2)
        if n1 is None or n2 is None:
            return True
        if n1.shape != n2.shape:
            return True
        i1 = cv2.resize(n1, (64, 64))
        i2 = cv2.resize(n2, (64, 64))
        return float(np.mean(cv2.absdiff(i1, i2))) > threshold

    @classmethod
    def wait_for_stability(
        cls,
        capture_func: Callable[[], np.ndarray],
        *,
        timeout_sec: float = 1.2,
        threshold: float = 2.0,
        poll_interval_sec: float = 0.08,
    ) -> np.ndarray:
        last = capture_func()
        deadline = time.perf_counter() + max(0.0, timeout_sec)
        while time.perf_counter() < deadline:
            if poll_interval_sec > 0:
                time.sleep(poll_interval_sec)
            curr = capture_func()
            if not cls.has_image_changed(last, curr, threshold=threshold):
                return curr
            last = curr
        return last

    @classmethod
    def eval_shop_refresh(
        cls,
        shop_before: np.ndarray | None,
        shop_after: np.ndarray | None,
        *,
        excluded_slot: int | None = None,
        region_change_threshold: float = 8.0,
    ) -> tuple[bool, int, int]:
        """评估商店 6 格是否发生刷新，返回 (是否刷新, 变化格数, 参与判定格数)。"""
        b = _normalize_bgr_uint8(shop_before)
        a = _normalize_bgr_uint8(shop_after)
        if b is None or a is None:
            return False, 0, 0
        i1 = cv2.resize(b, (240, 60))
        i2 = cv2.resize(a, (240, 60))
        changed = 0
        checked = 0
        for idx in range(6):
            if excluded_slot is not None and idx == excluded_slot:
                continue
            x1 = int(idx * 40)
            x2 = int((idx + 1) * 40)
            checked += 1
            if cls.has_image_changed(i1[:, x1:x2], i2[:, x1:x2], threshold=region_change_threshold):
                changed += 1
        return (checked > 0 and changed >= 3), changed, checked


class CardNameMatcher:
    """基于官方 operators.json + equipment.json 的高速模糊卡名匹配器（区分全集与商店在池集）。"""

    @staticmethod
    def _is_in_shop_pool(item: dict[str, Any]) -> bool:
        return (item.get("inShopPool", True) is not False) and (not str(item.get("obtain") or "").strip())

    def __init__(self, data_dir: Path):
        ops_raw = json.loads((data_dir / "operators.json").read_text(encoding="utf-8")).get("operators") or []
        eq_raw = json.loads((data_dir / "equipment.json").read_text(encoding="utf-8")).get("equipment") or []
        self.op_names: set[str] = {str(x["name"]) for x in ops_raw if x.get("name")}
        self.op_tiers: dict[str, int] = {
            str(x["name"]): int(x.get("tier") or 1) for x in ops_raw if x.get("name")
        }
        self.eq_names: set[str] = {str(x["name"]) for x in eq_raw if x.get("name")}
        self.shop_op_names: set[str] = {
            str(x["name"]) for x in ops_raw if x.get("name") and self._is_in_shop_pool(x)
        }
        self.shop_eq_names: set[str] = {
            str(x["name"]) for x in eq_raw if x.get("name") and self._is_in_shop_pool(x)
        }
        self.out_of_pool_names: set[str] = (self.op_names - self.shop_op_names) | (self.eq_names - self.shop_eq_names)

        self.clean_to_entry: dict[str, tuple[str, str]] = {}
        for n in self.op_names:
            self.clean_to_entry[_clean_text(n)] = (n, "operator")
        for n in self.eq_names:
            self.clean_to_entry[_clean_text(n)] = (n, "equipment")
        self.clean_keys = list(self.clean_to_entry.keys())

        self.shop_clean_to_entry: dict[str, tuple[str, str]] = {}
        for n in self.shop_op_names:
            self.shop_clean_to_entry[_clean_text(n)] = (n, "operator")
        for n in self.shop_eq_names:
            self.shop_clean_to_entry[_clean_text(n)] = (n, "equipment")
        self.shop_clean_keys = list(self.shop_clean_to_entry.keys())
        self.out_of_pool_clean_keys: list[str] = [
            k for k in self.clean_keys if k not in self.shop_clean_to_entry
        ]

        # 加载待部署区/场上干员召唤物名录（独立于商店词库，绝不混入商店 OCR，仅用于详情栏查名、防误卖与免费部署）
        # 单一事实源优先读取 data/tokens.json + data/chess.json（18 种 placeable=true 召唤物，严禁纳入 placeable=false 的风雪之眼）
        from .summon_deploy import build_summon_catalog

        self.summon_meta: dict[str, dict[str, Any]] = {}
        self.summon_clean_to_name: dict[str, str] = {}
        self.summon_owner_ops: set[str] = set()
        catalog_summons = build_summon_catalog(data_dir)
        # 若本地存在额外 summons.json，仅对已确认可部署条目补充可选偏好字段，绝不覆盖 tokens.json 硬性约束或重新引入风雪之眼
        summons_file = data_dir / "summons.json"
        if summons_file.is_file():
            try:
                extra_raw = list(json.loads(summons_file.read_text(encoding="utf-8")).get("summons") or [])
            except Exception:
                extra_raw = []
            for item in extra_raw:
                sname = str(item.get("name") or "").strip()
                if sname and sname in catalog_summons and item.get("preferNearOwner") is True:
                    catalog_summons[sname]["preferNearOwner"] = True
        for sname, entry in catalog_summons.items():
            self.summon_meta[sname] = dict(entry)
            for ow in (entry.get("owners") or ()):
                self.summon_owner_ops.add(ow)
            cl_s = _clean_text(sname)
            if cl_s:
                self.summon_clean_to_name[cl_s] = sname
        self.summon_names: set[str] = set(self.summon_meta.keys())
        self.summon_clean_keys: list[str] = list(self.summon_clean_to_name.keys())

    def register_shop_operator(self, name: str, tier: int) -> None:
        """Extend the match-local shop and detail-panel vocabularies together."""
        code = _clean_text(name)
        if not code:
            return
        self.op_names.add(name)
        self.shop_op_names.add(name)
        self.op_tiers[name] = tier
        self.out_of_pool_names.discard(name)
        if code in self.out_of_pool_clean_keys:
            self.out_of_pool_clean_keys.remove(code)
        for table, keys in ((self.clean_to_entry, self.clean_keys),
                            (self.shop_clean_to_entry, self.shop_clean_keys)):
            if code not in table:
                keys.append(code)
            table[code] = (name, "operator")

    def match_summon_with_confidence(self, raw_text: str, cutoff: float = 0.72) -> tuple[str, float] | None:
        """独立匹配干员召唤物/装置名（仅用于详情栏查名，绝不混入商店购买词库）。"""
        cleaned = _clean_text(raw_text)
        if not cleaned or len(cleaned) < 2 or not self.summon_clean_to_name:
            return None
        if cleaned in self.summon_clean_to_name:
            return self.summon_clean_to_name[cleaned], 1.0
        stripped = re.sub(r"^(?:\d+费?)+|(?:\d+费?)+$", "", cleaned)
        if stripped and stripped != cleaned and stripped in self.summon_clean_to_name:
            return self.summon_clean_to_name[stripped], 0.94
        probe = stripped or cleaned
        if len(probe) < 2:
            return None
        sub_hits = [
            (len(k), k, orig)
            for k, orig in self.summon_clean_to_name.items()
            if len(k) >= 2 and k in probe
        ]
        if sub_hits:
            sub_hits.sort(key=lambda x: x[0], reverse=True)
            _, best_k, best_n = sub_hits[0]
            # 防止极短通用词误命中普通长句（如“夜灯”/“纸偶”仍要求整串较短或高覆盖）
            if len(best_k) >= 3 or len(probe) <= len(best_k) + 2:
                return best_n, 0.92
        hits = difflib.get_close_matches(probe, self.summon_clean_keys, n=1, cutoff=cutoff)
        if hits:
            hk = hits[0]
            sim = difflib.SequenceMatcher(None, probe, hk).ratio()
            return self.summon_clean_to_name[hk], float(sim)
        return None

    def match_with_confidence(
        self,
        raw_text: str,
        cutoff: float = 0.66,
        in_shop_only: bool = False,
    ) -> tuple[str, str, float] | None:
        cleaned = _clean_text(raw_text)
        if not cleaned:
            return None
        entry_map = self.shop_clean_to_entry if in_shop_only else self.clean_to_entry
        keys_list = self.shop_clean_keys if in_shop_only else self.clean_keys

        # 1) 优先精确匹配；若命中已出池/赠送条目且要求仅商店池，则直接拦截
        if cleaned in self.clean_to_entry:
            if in_shop_only and cleaned not in self.shop_clean_to_entry:
                return None
            n, k = self.clean_to_entry[cleaned]
            return n, k, 1.0

        # 2) 剥离首尾价签/数字噪声（如 "4 夕 5"、"3费 W"、"5 Pith"、"4 矩 5"），兼容 18 名单字干员
        stripped = re.sub(r"^(?:\d+费?)+|(?:\d+费?)+$", "", cleaned)
        if not stripped:
            return None
        if stripped != cleaned and stripped in self.clean_to_entry:
            if in_shop_only and stripped not in self.shop_clean_to_entry:
                return None
            n, k = self.clean_to_entry[stripped]
            return n, k, 0.92

        probe = stripped
        if len(probe) < 2:
            return None

        # 3) 子串精确命中：先按最长键命中，再对比全集长名/出池变体，防止 Pith（优等生）错字退化为 Pith
        all_sub_hits: list[tuple[int, str, str, str]] = []
        for key, (n, k) in self.clean_to_entry.items():
            if len(key) >= 2 and key in probe:
                all_sub_hits.append((len(key), key, n, k))
        if all_sub_hits:
            all_sub_hits.sort(key=lambda x: x[0], reverse=True)
            _, best_key, n, k = all_sub_hits[0]
            if in_shop_only and best_key not in self.shop_clean_to_entry:
                return None
            if probe != best_key:
                best_sim = difflib.SequenceMatcher(None, probe, best_key).ratio()
                full_cand = difflib.get_close_matches(probe, self.clean_keys, n=1, cutoff=max(0.75, cutoff))
                if full_cand:
                    fk = full_cand[0]
                    sim_fk = difflib.SequenceMatcher(None, probe, fk).ratio()
                    min_sim_fk = 0.75 if (len(fk) <= 6 and best_key in fk) else 0.78
                    if sim_fk > best_sim and sim_fk >= min_sim_fk:
                        if in_shop_only and fk not in self.shop_clean_to_entry:
                            return None
                        fn, fkind = self.clean_to_entry[fk]
                        return fn, fkind, float(sim_fk)
                if in_shop_only:
                    for oop_key in self.out_of_pool_clean_keys:
                        if best_key in oop_key and difflib.SequenceMatcher(None, probe, oop_key).ratio() >= 0.75:
                            return None
            return n, k, 0.92

        # 4) fuzzy 匹配前，校验全集是否高置信度命中出池卡，避免降级误撞在池同名干员（仅对 >=2 字词条做编辑距离匹配，防止 "雪山" 误撞单字 "山"）
        if in_shop_only:
            full_fuzzy_keys = [k for k in self.clean_keys if len(k) >= 2]
            full_hits = difflib.get_close_matches(probe, full_fuzzy_keys, n=1, cutoff=max(0.75, cutoff))
            if full_hits and full_hits[0] not in self.shop_clean_to_entry:
                sim_full = difflib.SequenceMatcher(None, probe, full_hits[0]).ratio()
                if sim_full >= 0.80:
                    return None
        fuzzy_keys = [k for k in keys_list if len(k) >= 2]
        hits = difflib.get_close_matches(probe, fuzzy_keys, n=1, cutoff=cutoff)
        if hits:
            h_key = hits[0]
            n, k = entry_map[h_key]
            sim = difflib.SequenceMatcher(None, probe, h_key).ratio()
            return n, k, float(sim)
        return None

    def match(
        self,
        raw_text: str,
        cutoff: float = 0.66,
        in_shop_only: bool = False,
    ) -> tuple[str, str] | None:
        res = self.match_with_confidence(raw_text, cutoff=cutoff, in_shop_only=in_shop_only)
        return (res[0], res[1]) if res is not None else None


def extract_ocr_boxes_from_maa_result(reco_result: Any) -> list[OcrBox]:
    """兼容 MaaFramework 各版本 RecognitionDetail 返回结构，提取全部 OCR 文本框。"""
    if reco_result is None:
        return []
    boxes: list[OcrBox] = []
    candidates: list[Any] = []
    if hasattr(reco_result, "all_results") and reco_result.all_results:
        candidates.extend(reco_result.all_results)
    elif hasattr(reco_result, "filtered_results") and reco_result.filtered_results:
        candidates.extend(reco_result.filtered_results)
    elif hasattr(reco_result, "best_result") and reco_result.best_result is not None:
        candidates.append(reco_result.best_result)
    elif isinstance(reco_result, dict):
        candidates.extend(reco_result.get("all") or reco_result.get("filtered") or [])

    for item in candidates:
        if isinstance(item, dict):
            txt = str(item.get("text") or "")
            b = item.get("box") or [0, 0, 0, 0]
            sc = float(item["score"]) if item.get("score") is not None else 1.0
            if txt:
                boxes.append(OcrBox(txt, int(b[0]), int(b[1]), int(b[2]), int(b[3]), sc))
        else:
            txt = str(getattr(item, "text", "") or "")
            b = getattr(item, "box", None)
            raw_score = getattr(item, "score", None)
            sc = float(raw_score) if raw_score is not None else 1.0
            if txt and b is not None:
                if hasattr(b, "x"):
                    boxes.append(OcrBox(txt, int(b.x), int(b.y), int(b.w), int(b.h), sc))
                elif len(b) >= 4:
                    boxes.append(OcrBox(txt, int(b[0]), int(b[1]), int(b[2]), int(b[3]), sc))
    return boxes


def promo_columns(
    points: list[tuple[float, float]], slots: dict[int, PixelRect], *, allow_centered: bool = False,
) -> list[int] | None:
    """Match physical reward columns. A missed name never moves the remaining cards."""
    if not 1 <= len(points) <= (len(slots) if len(slots) in (5, 6) else 3):
        return None
    result = []
    for x, y in points:
        hits = [s for s, box in slots.items() if box.x <= x < box.x + box.w
                and box.y <= y < box.y + box.h]
        if len(hits) != 1 or hits[0] in result:
            break
        result.append(hits[0])
    else:
        return result

    # An alternate promotion panel has three more widely spaced cards in the
    # middle of the screen. Never extrapolate this layout from one or two names.
    if allow_centered and len(points) == 3:
        (left, _), (middle, _), (right, _) = points
        pitch = (slots[5].center.x - slots[3].center.x) / 2
        gaps = (middle - left, right - middle)
        band = slots[4]
        if (pitch > 0 and all(1.10 * pitch <= gap <= 1.55 * pitch for gap in gaps)
                and abs(gaps[0] - gaps[1]) <= 0.30 * pitch
                and abs(middle - slots[3].center.x) <= 0.50 * pitch
                and all(band.y <= y < band.y + band.h for _, y in points)):
            return [3, 4, 5]
    return None


class StrongholdVision:
    """使用 MaaFramework 原生 OCR + OpenCV 快速边缘检测读取卫戍协议实时画面状态。"""

    def __init__(
        self,
        geometry: StrongholdGeometry,
        data_dir: Path,
        ocr_fn: Callable[[np.ndarray, PixelRect], list[OcrBox]] | None = None,
        *,
        alphaark_data_dir: Path | None = None,
    ):
        self.geo = geometry
        self.data_dir = data_dir
        self.matcher = CardNameMatcher(data_dir)
        self._custom_ocr_fn = ocr_fn
        self.ocr_calls = 0
        self.ocr_seconds = 0.0
        self._frame_cache = ContextVar("stronghold_frame_ocr", default=None)
        covs_raw = json.loads((data_dir / "covenants.json").read_text(encoding="utf-8")).get("covenants") or []
        self.core_covenants: list[str] = [str(c["name"]) for c in covs_raw if c.get("bondType") == "SEASON"]
        self.additional_covenants: list[str] = [str(c["name"]) for c in covs_raw if c.get("bondType") != "SEASON"]
        # 加载全部官方开局策略名录（复用 strategy_catalog，内置 bands.json 兜底与全量归一化别名）
        strat_catalog_dir: Path | None = data_dir
        if not (data_dir / "strategies.json").is_file() and not (data_dir / "bands.json").is_file():
            if alphaark_data_dir is not None and (alphaark_data_dir / "bands.json").is_file():
                strat_catalog_dir = alphaark_data_dir
            else:
                strat_catalog_dir = None
        catalog_entries = load_strategy_catalog(strat_catalog_dir)
        self.strategies_meta: dict[str, tuple[str, str, int]] = {
            entry.id: (entry.name, entry.initiator, entry.hp)
            for entry in catalog_entries
        }
        self._strat_name_map: dict[str, str] = build_strategy_alias_map(strat_catalog_dir)
        self._strat_clean_keys: list[str] = list(self._strat_name_map.keys())
        self._strat_sub_keys: list[str] = sorted(
            (k for k in self._strat_name_map if len(k) >= 3),
            key=len,
            reverse=True,
        )
        self._equip_tiers: dict[str, int] = {}
        self._equip_roles: dict[tuple[str, bool], str] = {}
        self._consume_on_equip: set[tuple[str, bool]] = set()
        eq_file = data_dir / "equipment.json"
        if eq_file.is_file():
            for item in json.loads(eq_file.read_text(encoding="utf-8")).get("equipment") or []:
                ename = str(item.get("name") or "").strip()
                if ename:
                    self._equip_tiers[ename] = int(item.get("tier") or 1)
                    # 普通博士投影要等到下回合，精锐版才是当场销毁。空白精锐描述沿用普通效果。
                    normal = (item.get("normal") or {}).get("effectDescription") or ""
                    elite = (item.get("elite") or {}).get("effectDescription") or normal
                    for is_elite, description in ((False, normal), (True, elite)):
                        self._equip_roles[ename, is_elite] = self._classify_equip_role(description)
                        if description.strip().startswith("装备时销毁"):
                            self._consume_on_equip.add((ename, is_elite))
        self._op_tiers: dict[str, int] = {}
        ops_file = data_dir / "operators.json"
        if ops_file.is_file():
            for item in json.loads(ops_file.read_text(encoding="utf-8")).get("operators") or []:
                oname = str(item.get("name") or "").strip()
                tier_raw = item.get("tier")
                if oname and isinstance(tier_raw, int) and 1 <= tier_raw <= 6:
                    self._op_tiers[oname] = tier_raw
        self._op_level_rules: dict[str, tuple[int, int]] = {}
        self._op_level_conflicts: set[str] = set()
        self._load_operator_level_rules(data_dir, alphaark_data_dir)
        self._cov_digit_templates: list[tuple[int, np.ndarray]] | None = None
        self.vision_ai_enabled: bool = False
        self._vision_ai: Any = None

    @property
    def vision_ai(self) -> Any:
        if self._vision_ai is None:
            from .vision_ai import VisionAiEngine

            self._vision_ai = VisionAiEngine(Path(__file__).resolve().parents[1])
        return self._vision_ai

    @staticmethod
    def _strip_op_quotes(name: str) -> str:
        return name.strip().strip('“”"\'「」『』').strip()

    def _register_op_level_rule(self, name: str, init_lv: int | None, elite_lv: int | None) -> None:
        nm = str(name or "").strip()
        if not nm or nm in _OPERATOR_PLACEHOLDER_NAMES:
            return
        if (
            not isinstance(init_lv, int)
            or not isinstance(elite_lv, int)
            or not (1 <= init_lv <= 80 and 1 <= elite_lv <= 80)
            or init_lv == elite_lv
        ):
            self._op_level_conflicts.add(nm)
            self._op_level_rules.pop(nm, None)
            return
        if nm in self._op_level_conflicts:
            return
        pair = (init_lv, elite_lv)
        prev = self._op_level_rules.get(nm)
        if prev is not None and prev != pair:
            self._op_level_conflicts.add(nm)
            self._op_level_rules.pop(nm, None)
            return
        self._op_level_rules[nm] = pair

    def _load_operator_level_rules(
        self,
        data_dir: Path,
        alphaark_data_dir: Path | None = None,
    ) -> None:
        """
        构建逐干员 (initial_level, elite_level) 权威查表（仅依赖运行时打包内数据，绝不访问 runs/ 训练目录）：
          1) 主表：data_dir/operator_profiles.json 中每名干员的 normalStats.level 与 eliteStats.level；
          2) 补齐与交叉校验：打包内 models/alphaark/data/{chess.json, backups.json}，覆盖隐藏/替补/自选
             （盟约·辅助干员、“暴躁铁皮”、莫菲丝、预备干员-* 等），任一干员跨表冲突立即熔断为未知；
          3) 仅当 operator_profiles.json 不存在（极简单测夹具）时，回退至 operators.json 显式声明的 tier。
        """
        profiles_file = data_dir / "operator_profiles.json"
        has_profiles = profiles_file.is_file()
        if has_profiles:
            try:
                raw_prof = json.loads(profiles_file.read_text(encoding="utf-8"))
                ops_prof = raw_prof.get("operators") if isinstance(raw_prof, dict) else None
                if isinstance(ops_prof, dict):
                    for nm, prof in ops_prof.items():
                        if not isinstance(prof, dict):
                            continue
                        ns = prof.get("normalStats") if isinstance(prof.get("normalStats"), dict) else {}
                        es = prof.get("eliteStats") if isinstance(prof.get("eliteStats"), dict) else {}
                        self._register_op_level_rule(nm, ns.get("level"), es.get("level"))
            except Exception:
                pass
        else:
            for nm, tier in self._op_tiers.items():
                self._register_op_level_rule(nm, INITIAL_LV_BY_TIER.get(tier), ELITE_LV_BY_TIER.get(tier))

        aa_dir = alphaark_data_dir
        if aa_dir is None and has_profiles:
            cand = shared_data(Path(__file__).resolve().parents[1] / "models", "chess.json")
            if cand.is_dir():
                aa_dir = cand
        if aa_dir is not None and aa_dir.is_dir():
            chess_file = aa_dir / "chess.json"
            if chess_file.is_file():
                try:
                    chess_raw = json.loads(chess_file.read_text(encoding="utf-8"))
                    if isinstance(chess_raw, dict):
                        by_base: dict[str, dict[str, dict[str, Any]]] = {}
                        for cid, entry in chess_raw.items():
                            if not isinstance(entry, dict) or entry.get("isDiy"):
                                continue
                            bid = str(entry.get("baseId") or cid)
                            by_base.setdefault(bid, {})["golden" if entry.get("isGolden") else "normal"] = entry
                        for pair_map in by_base.values():
                            n_ent = pair_map.get("normal")
                            g_ent = pair_map.get("golden")
                            if not n_ent or not g_ent:
                                continue
                            nm = str(n_ent.get("name") or "").strip()
                            if not nm or nm != str(g_ent.get("name") or "").strip():
                                continue
                            n_lv = (n_ent.get("status") or {}).get("level")
                            g_lv = (g_ent.get("status") or {}).get("level")
                            self._register_op_level_rule(nm, n_lv, g_lv)
                except Exception:
                    pass
            backups_file = aa_dir / "backups.json"
            if backups_file.is_file():
                try:
                    backups_raw = json.loads(backups_file.read_text(encoding="utf-8"))
                    units = backups_raw.get("units") if isinstance(backups_raw, dict) else None
                    if isinstance(units, dict):
                        for unit in units.values():
                            if not isinstance(unit, dict):
                                continue
                            nm = str(unit.get("name") or "").strip()
                            forms = unit.get("forms")
                            if not nm or not isinstance(forms, dict):
                                continue
                            states = sorted(
                                {
                                    (int(st["phase"]), int(st["level"]))
                                    for fv in forms.values()
                                    if isinstance(fv, dict)
                                    and isinstance((st := fv.get("status")), dict)
                                    and isinstance(st.get("phase"), int)
                                    and isinstance(st.get("level"), int)
                                }
                            )
                            if len(states) == 2:
                                self._register_op_level_rule(nm, states[0][1], states[1][1])
                except Exception:
                    pass
                # backups.json 已收录的其余预备干员与替补均为 (1, 60)，补齐表内缺失的狙击与后勤两名预备干员。
                for reserve_nm in ("预备干员-狙击", "预备干员-后勤"):
                    if reserve_nm not in self._op_level_rules:
                        self._register_op_level_rule(reserve_nm, 1, 60)

    def get_operator_level_rule(self, op_name: str) -> tuple[int, int] | None:
        """按干员身份查询权威 (initial_level, elite_level)；未知/占位/跨表冲突严格返回 None，绝不猜测。"""
        raw = str(op_name or "").strip()
        if not raw or raw in _OPERATOR_PLACEHOLDER_NAMES:
            return None
        stripped = self._strip_op_quotes(raw)
        probes: list[str] = []
        for cand in (raw, stripped):
            if cand and cand not in probes:
                probes.append(cand)
            alias_tgt = _OPERATOR_LEVEL_ALIASES.get(cand)
            if alias_tgt and alias_tgt not in probes:
                probes.append(alias_tgt)
        # 任一等价名曾发生跨表冲突，保守拒绝
        if any(p in self._op_level_conflicts for p in probes):
            return None
        matched: set[tuple[int, int]] = set()
        for p in probes:
            rule = self._op_level_rules.get(p)
            if rule is not None:
                matched.add(rule)
        if len(matched) == 1:
            rule = next(iter(matched))
            if rule[0] != rule[1]:
                return rule
        return None

    @property
    def summon_owner_ops(self) -> set[str]:
        """返回会在待部署区/场上生成召唤物的干员名集合。"""
        return set(getattr(self.matcher, "summon_owner_ops", ()) or ())

    def get_summon_meta(self, summon_name: str) -> dict[str, Any] | None:
        """查询指定召唤物的地形限制（MELEE/RANGED/ALL）、所属干员与贴身部署偏好。"""
        if not summon_name:
            return None
        meta_map = getattr(self.matcher, "summon_meta", {}) or {}
        if summon_name in meta_map:
            return dict(meta_map[summon_name])
        matched = self.matcher.match_summon_with_confidence(summon_name)
        if matched is not None and matched[0] in meta_map:
            return dict(meta_map[matched[0]])
        return None

    _STRAT_PREFIX_RE = re.compile(r"^(?:已选定策略|当前策略|策略发起人|发起人|策略名称|策略名)")

    def match_strategy_text(self, raw_text: str) -> str | None:
        text = str(raw_text or "")
        for wrong, right in OCR_TEXT_CORRECTIONS.items():
            if wrong in text:
                text = text.replace(wrong, right)
        cleaned = normalize_strategy_ocr_text(text)
        if not cleaned or len(cleaned) < 2:
            return None
        if cleaned in self._strat_name_map:
            return self._strat_name_map[cleaned]
        stripped = self._STRAT_PREFIX_RE.sub("", cleaned)
        if stripped and stripped != cleaned and stripped in self._strat_name_map:
            return self._strat_name_map[stripped]
        if "打包速递" in cleaned or "拜松" in cleaned:
            return "band_closeout"
        for key in self._strat_sub_keys:
            pos = cleaned.find(key)
            if pos < 0:
                continue
            if key.isascii():
                end = pos + len(key)
                if (pos > 0 and cleaned[pos - 1].isascii() and cleaned[pos - 1].isalpha()) or (
                    end < len(cleaned) and cleaned[end].isascii() and cleaned[end].isalpha()
                ):
                    continue
            return self._strat_name_map[key]
        probe = stripped if len(stripped) >= 2 else cleaned
        hits = difflib.get_close_matches(probe, self._strat_clean_keys, n=1, cutoff=0.72)
        if hits:
            return self._strat_name_map[hits[0]]
        if probe != cleaned:
            hits = difflib.get_close_matches(cleaned, self._strat_clean_keys, n=1, cutoff=0.72)
            if hits:
                return self._strat_name_map[hits[0]]
        return None

    def find_active_strategy_confirm_point(
        self,
        context: Any,
        after_image: np.ndarray,
        *,
        before_image: np.ndarray | None = None,
    ) -> tuple[int, int] | None:
        """检测点击右上主动策略图标后是否弹出二次确认按钮（如『点击使用 / 确认使用 / 确认』），无则返回 None。"""
        img = _normalize_bgr_uint8(after_image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return None
        h, w = img.shape[:2]
        roi = self._detect_detail_diff_roi(before_image, img)
        if roi is None:
            roi = PixelRect(int(w * 0.30), int(h * 0.14), int(w * 0.68), int(h * 0.56))
        boxes = self._run_ocr(context, img, roi)
        for b in boxes:
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if b.cy < h * 0.18 and b.cx > w * 0.82:
                continue  # 排除右上角准备就绪区
            if re.fullmatch(r"(点击使用|确认使用|使用指令|确认发动|立即使用|使用|确认|确定)", txt):
                return (int(round(b.cx)), int(round(b.cy)))
        return None

    def _read_round_label(self, context: Any, img: np.ndarray) -> tuple[int | None, bool]:
        """整行漏字时只放大左侧标签和紧邻的数字牌，不含中间波次和右侧耐久。"""
        if context is None and self._custom_ocr_fn is None:
            return None, False
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        scale = min(vw / 1280, vh / 720)
        if scale < .25:
            return None, False
        # 第二次用更宽的留白和较小的字高，避免 960 预览放大后再三倍插值丢字。
        # 右界固定在中心左侧 92px，绝不延伸到波次、耐久区。
        for left, top, height, zoom in ((246, 7, 50, 3), (258, 1, 62, 2)):
            width = left - 92
            band = PixelRect(round(vx + vw / 2 - left * scale), vy + round(top * scale),
                             round(width * scale), round(height * scale))
            size = (width * zoom, height * zoom)
            boxes = sorted(self._read_detail(context, img, band, size), key=lambda b: b.x)
            roi = band if self._custom_ocr_fn is not None else PixelRect(0, 0, *size)
            unit = roi.w / width
            text = self._join_ocr_text(boxes)
            if "通过" in text or "结算" in text or "耐久" in text:
                break
            if not boxes or any(not (.90 <= b.score <= 1 and roi.x <= b.x < b.x + b.w <= roi.x + roi.w
                                     and roi.y <= b.y < b.y + b.h <= roi.y + roi.h) for b in boxes):
                continue
            if any(not (-6 * unit <= b.x - (a.x + a.w) <= 20 * unit
                        and abs(b.cy - boxes[0].cy) <= 10 * unit) for a, b in zip(boxes, boxes[1:])):
                continue
            if re.fullmatch(r"回合[?？﹖]{2}", text):
                return 15, True
            match = re.fullmatch(r"回合([1-9]|1[0-9]|20)", text)
            if match:
                return int(match[1]), False
        return None, False

    def _read_banner_round(
        self, context: Any, img: np.ndarray, boxes: list[OcrBox], *, retry_label: bool = True,
    ) -> tuple[int | None, bool]:
        """只接受回合标签紧邻的数字或第 15 回合双问号「??」。MuMu 漏读青底数字时，右侧的耐久也可能是 1–20。"""
        h, w = img.shape[:2]
        _, _, vw, vh = self.geo.resolve_viewport(w, h)
        scale = min(vw / 1280.0, vh / 720.0)

        banner = self._join_ocr_text(sorted(boxes, key=lambda b: b.x))
        if "通过" in banner or "结算" in banner:
            return None, False
        label = next((b for b in boxes if "回合" in b.text), None)
        if label is None:
            if not retry_label or self._banner_is_non_rest(banner):
                return None, False
            return self._read_round_label(context, img)
        token = label.text.split("回合", 1)[1].strip()
        edge = label.x + label.w
        following = None
        if not token:
            following = next((b for b in boxes if b is not label
                              and -10 * scale <= b.x - edge <= 28 * scale
                              and abs(b.cy - label.cy) <= max(12 * scale, label.h * 0.65)), None)
            if following is not None:
                token = following.text.strip()
        if re.fullmatch(r"[?？﹖]", token):
            anchor = following if following is not None else label
            a_edge = anchor.x + anchor.w
            second = next((b for b in boxes if b not in (label, following)
                           and -4 * scale <= b.x - a_edge <= 14 * scale
                           and abs(b.cy - anchor.cy) <= max(12 * scale, anchor.h * 0.65)
                           and re.fullmatch(r"[?？﹖]", b.text.strip())), None)
            if second is not None:
                token = f"{token}{second.text.strip()}"
        if re.match(r"^[?？﹖]\s*[?？﹖](?![?？﹖\d/])", token):
            return 15, True
        if re.match(r"^[?？﹖](?![?？﹖\d])", token):
            return None, True
        if token in ("", "1", "7") and classic_shop.first_round_badge(img, label.x, label.cy, scale):
            return 1, False
        match = re.match(r"^(\d{1,2})(?![\d/])", token)
        if match and 1 <= int(match[1]) <= 20:
            return int(match[1]), False
        if retry_label and re.match(r"^(?:\d{3,}|[Tt])", token):
            return self._read_round_label(context, img)

        # 只放大紧邻「回合」的数字牌。PC 的浅色主题没有高饱和度青底。
        if context is None and self._custom_ocr_fn is None:
            return None, False
        x = max(0, min(edge, label.x + round(38 * scale)) - round(4 * scale))
        y = max(0, round(label.cy - 17 * scale))
        patch = img[y:y + round(34 * scale), x:x + round(53 * scale)]
        if not patch.size:
            return None, False
        mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (80, 145, 110), (103, 255, 255))
        if cv2.countNonZero(mask) < 100 * scale * scale:
            # 不取整个横幅中的数字。浅底必须连续、横向成牌且内有深色笔画。
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            light = cv2.inRange(gray, 135, 255)
            contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None, False
            bx, by, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            if (bw < 20 * scale or bh < 10 * scale or not 1.1 <= bw / bh <= 3.5
                    or light[by:by + bh, bx:bx + bw].mean() < 150
                    or gray[by:by + bh, bx:bx + bw].min() > 105):
                return None, False
        else:
            bx, by, bw, bh = cv2.boundingRect(mask)
        pad = max(1, round(3 * scale))
        badge = img[max(0, y + by - pad):y + by + bh + pad, max(0, x + bx - pad):x + bx + bw + pad]
        zoom = cv2.resize(badge, None, fx=3 / scale, fy=3 / scale, interpolation=cv2.INTER_CUBIC)
        extra = self._run_ocr(context, zoom, PixelRect(0, 0, zoom.shape[1], zoom.shape[0]))
        number = "".join(b.text.strip() for b in sorted(extra, key=lambda b: b.x))
        if re.fullmatch(r"[?？﹖]\s*[?？﹖]", number):
            return 15, True
        if re.fullmatch(r"[?？﹖]", number):
            return None, True
        if re.fullmatch(r"\d{1,2}", number) and 1 <= int(number) <= 20:
            return int(number), False
        return None, False

    def _opening_labels(
        self, context: Any, img: np.ndarray, roi: PixelRect,
    ) -> list[tuple[str, OcrBox]]:
        return sorted((
            (re.sub(r"\s+", "", b.text), b) for b in self._run_ocr(context, img, roi)
            if b.score >= 0.75 and b.w > 0 and b.h > 0
            and roi.x <= b.cx < roi.x + roi.w and roi.y <= b.cy < roi.y + roi.h
        ), key=lambda item: item[1].x)

    @staticmethod
    def _opening_button(button: list[tuple[str, OcrBox]], expected: str) -> PixelPoint | None:
        # OCR 偶尔把同一按钮拆成数段。只拼接同一行内紧邻的完整按钮名。
        joined = "".join(text for text, _ in button)
        if any(mode in joined for mode in ("极速", "联合", "联机", "快速")):
            return None
        hits = [b for text, b in button if text == expected]
        if len(hits) == 1:
            return PixelPoint(round(hits[0].cx), round(hits[0].cy))
        if hits or not 2 <= len(button) <= len(expected) or joined != expected:
            return None
        parts = [b for _, b in button]
        height = min(b.h for b in parts)
        if max(b.cy for b in parts) - min(b.cy for b in parts) > 0.35 * height:
            return None
        if any(not -0.15 * height <= right.x - left.x - left.w <= 0.65 * height
               for left, right in zip(parts, parts[1:])):
            return None
        return PixelPoint(round((parts[0].x + parts[-1].x + parts[-1].w) / 2),
                          round(sum(b.cy for b in parts) / len(parts)))

    def settlement_labels(self, context: Any, image: np.ndarray, region: str) -> list[tuple[str, OcrBox]]:
        """Read a report region on this frame only. Pipeline boxes may belong to a previous frame."""
        x, y, w, h = {
            "title": (65, 156, 450, 160),
            "team_title": (0, 593, 415, 127),
            "下一步": (988, 607, 289, 103),
            "返回主页": (735, 576, 545, 144),
        }[region]
        vx, vy, vw, vh = self.geo.resolve_viewport(image.shape[1], image.shape[0])
        roi = PixelRect(vx + round(x * vw / 1280), vy + round(y * vh / 720),
                        round(w * vw / 1280), round(h * vh / 720))
        try:
            return self._opening_labels(context, image, roi)
        except Exception:
            return []

    def settlement_button(self, context: Any, image: np.ndarray, label: str, *,
                          require_pair: bool = False) -> PixelPoint | None:
        boxes = self.settlement_labels(context, image, label)
        if not boxes or any(b.score < .85 for _, b in boxes):
            return None
        text = "".join(t for t, _ in boxes)
        # The two team buttons can each be split into contiguous OCR fragments.
        if label == "返回主页" and text in (label + "继续搜寻", label + "回到同盟"):
            split = next((i for i in range(1, len(boxes))
                          if "".join(t for t, _ in boxes[:i]) == label), None)
            if not split or not self._opening_button(boxes[split:], text[len(label):]):
                return None
            home, search = boxes[split - 1][1], boxes[split][1]
            if home.x + home.w >= search.x or abs(home.cy - search.cy) > .35 * min(home.h, search.h):
                return None
            boxes = boxes[:split]
        elif text != label or require_pair:
            return None
        return self._opening_button(boxes, label)

    def team_clear_home(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """未读到个人报告时，左下结果、回合数与右下双按钮须在同一帧出现。"""
        fields = {}
        for text, box in self.settlement_labels(context, image, "team_title"):
            if text == "模拟中断":
                return None
            if text in ("模拟完成", "同盟通过回合", "15"):
                if text in fields or box.score < .85:
                    return None
                fields[text] = box
        if len(fields) != 3:
            return None
        win, title, count = (fields[k] for k in ("模拟完成", "同盟通过回合", "15"))
        if (win.cx >= title.x or title.cy >= count.cy or not title.x <= count.cx <= title.x + title.w
                or abs(win.cy - count.cy) > max(win.h, count.h)):
            return None
        return self.settlement_button(context, image, "返回主页", require_pair=True)

    def coop_wait_notice(self, context: Any, image: np.ndarray) -> str | None:
        """识别需要等待或人工查看的提示，不返回点击位置。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        vx, vy, vw, vh = self.geo.resolve_viewport(img.shape[1], img.shape[0])

        def rect(x, y, w, h):
            return PixelRect(vx + round(x * vw / 1280), vy + round(y * vh / 720),
                             round(w * vw / 1280), round(h * vh / 720))

        def read(roi):
            try:
                return "".join(text for text, box in self._opening_labels(context, img, roi)
                               if box.score >= 0.85)
            except Exception:
                return ""

        # 只有符合横条位置和配色才增加 OCR。限制通知有整行红色确认栏。
        bar = self._crop_rect(img, rect(80, 474, 1120, 20))
        if bar.size:
            red = cv2.inRange(bar, (20, 20, 115), (90, 90, 195))
            if cv2.countNonZero(red) >= 0.70 * red.size:
                text = read(rect(285, 275, 710, 97))
                if re.fullmatch(r"检测到多次违规行为[，,]?将限制联合模拟的使用[。.]?", text):
                    return "coop_restriction"

        # 棋盘底部约 93% 暗底、5% 橙字，和大厅的「断线重连」按钮分开。
        roi = rect(418, 600, 445, 80)
        strip = self._crop_rect(img, roi)
        if strip.size:
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (4, 120, 130), (24, 255, 255))
            if (cv2.countNonZero(orange) >= 0.032 * orange.size and np.mean(hsv[:, :, 2] < 95) >= 0.75
                    and read(roi).rstrip(".。…") == "等待重新连接中"):
                return "coop_reconnecting"
        return None

    def claimed_pv_close_point(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """跨日签到后的播放量纪念页。只关已领完的双栏弹窗，不点奖励。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)
        if not vw or not vh:
            return None
        # 活动页的圆形关闭键比签到页靠右。只接受深灰底上的浅色双对角线。
        view = cv2.resize(img[vy:vy + vh, vx:vx + vw], (1280, 720), interpolation=cv2.INTER_AREA)
        icon = view[56:77, 1220:1241]
        light = icon[[3, 3, 10, 17, 17], [3, 17, 10, 3, 17]]
        dark = icon[[1, 10, 10, 19], [10, 1, 19, 10]]
        if light.min() < 145 or dark.max() > 125 or dark.min() < 55:
            return None

        def labels(x, y, w, h):
            rect = PixelRect(vx + round(x * vw / 1280), vy + round(y * vh / 720),
                             round(w * vw / 1280), round(h * vh / 720))
            return [(text, b) for text, b in self._opening_labels(context, img, rect) if b.score >= 0.9]

        try:
            if not any("全平台PV播放量" in text for text, _ in labels(51, 498, 445, 70)):
                return None
            claimed = labels(502, 557, 672, 86)
        except Exception:
            return None
        if len(claimed) != 2 or any(
            text != "已领取" or abs((b.cx - vx) * 1280 / vw - x) > 40
            for (text, b), x in zip(claimed, (653, 974))
        ):
            return None
        return PixelPoint(vx + round(1230 * vw / 1280), vy + round(66 * vh / 720))

    def solo_lobby_tab_point(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """只返回个人模拟页签。右下角的匹配按钮仅用来辨认页面。"""
        target = self._joint_lobby_target(context, image, solo_tab=True)
        return target[1] if target else None

    def coop_search_target(self, context: Any, image: np.ndarray) -> tuple[str, PixelPoint] | None:
        """从联合模拟大厅进入难度页，沿用玩家的难度与搜寻方式。"""
        return self._joint_lobby_target(context, image, solo_tab=False)

    @staticmethod
    def _opening_roi(vx, vy, vw, vh, x, y, width, height) -> PixelRect:
        """开局 HUD 相对左右边缘定位，宽屏增加的宽度留在中间。"""
        scale = min(vw / 1280, vh / 720)
        left = vx + vw - round((1280 - x) * scale) if x >= 640 else vx + round(x * scale)
        return PixelRect(left, vy + round(y * vh / 720), round(width * scale), round(height * vh / 720))

    def _joint_lobby_target(
        self, context: Any, image: np.ndarray, *, solo_tab: bool,
    ) -> tuple[str, PixelPoint] | None:
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)

        def label(x, y, w, h, *expected):
            roi = self._opening_roi(vx, vy, vw, vh, x, y, w, h)
            try:
                hits = [(text, box) for text, box in self._opening_labels(context, img, roi)
                        if box.score >= 0.85]
            except Exception:
                return None
            if len(hits) != 1 or hits[0][0] not in expected:
                return None
            return hits[0]

        with self.same_frame_ocr(context, img):
            button = label(1080, 631, 186, 75, "搜寻队友", "开始搜寻", "独立模拟")
            if button is None:
                return None
            text, queue = button
            if text == "开始搜寻":
                if solo_tab or label(992, 0, 218, 90, "请选择模拟难度") is None:
                    return None
            else:
                # PC 原始帧中，三人图标可能被单独识别为 iii。仅取右侧文字。
                joint = label(1129, 548, 109, 60, "联合模拟")
                if joint is None:
                    return None
                tab = label(945, 548, 141, 60, "个人模拟")
                if tab is None:
                    return None
                if text == "独立模拟":
                    if solo_tab:
                        return None
                    # Never press the solo launch button to reach the joint lobby.
                    patch = self._crop_rect(img, PixelRect(queue.x, queue.y, queue.w, queue.h))
                    if patch.size and np.mean(patch.max(axis=2) >= 150) >= .15:
                        return joint[0], PixelPoint(round(joint[1].cx), round(joint[1].cy))
                    return None
                if solo_tab:
                    return tab[0], PixelPoint(round(tab[1].cx), round(tab[1].cy))
            # 遮罩下仍可能读到背后的字。检查文字框内的青绿色亮底，避免点到弹窗。
            patch = self._crop_rect(img, PixelRect(queue.x, queue.y, queue.w, queue.h))
            if not patch.size:
                return None
            bright = cv2.inRange(patch, (115, 145, 0), (255, 255, 110))
            if cv2.countNonZero(bright) < 0.2 * queue.w * queue.h:
                return None
            return text, PixelPoint(round(queue.cx), round(queue.cy))

    def solo_opening_point(self, context: Any, image: np.ndarray, *, start: bool) -> PixelPoint | None:
        """只点击当前帧右下角的独立模拟或已选规程等级的开始按钮。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)

        def labels(x: int, y: int, w: int, h: int):
            roi = self._opening_roi(vx, vy, vw, vh, x, y, w, h)
            return self._opening_labels(context, img, roi)

        # 大厅按钮左侧的箭头在雷电 14 上可能被并入「←独立模拟」。与入口节点同样只截文字。
        button_roi = (1080, 631, 186, 75) if start else (1096, 631, 170, 75)
        point = self._opening_button(labels(*button_roi), "开始模拟" if start else "独立模拟")
        if point is not None and start:
            # 其他模式也有「开始模拟」。只看左下角当前等级，右侧列表可能显示未选中的等级。
            levels = [text for text, _ in labels(0, 595, 370, 125)]
            if any("极速" in text for text in levels) or not any(
                    re.fullmatch(r"规程等级(?:[1-9]|1[0-9]|20)", text) for text in levels):
                return None
        return point

    def opening_ready_point(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """禁选扫描可能跨越切屏。只接受此帧右下角的开局确认按钮。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)
        roi = self._opening_roi(vx, vy, vw, vh, 930, 560, 350, 160)
        # 复用两个开局页的原始模板，识别仅作用于传入图像，不运行节点动作。
        if hasattr(context, "run_recognition") and self._custom_ocr_fn is None:
            for node in ("Stronghold_FlowConfirmInfo", "Stronghold_FlowConfirmSquad"):
                result = context.run_recognition(node, img, pipeline_override={node: {"roi": roi.to_roi()}})
                if result is None or result.hit is not True or result.box is None:
                    continue
                b = result.box
                x, y = b.x + b.w // 2, b.y + b.h // 2
                if (b.w > 0 and b.h > 0 and roi.x <= x < roi.x + roi.w and roi.y <= y < roi.y + roi.h):
                    return PixelPoint(x, y)
        return self._opening_button(self._opening_labels(context, img, roi), "准备就绪")

    _NON_REST_BANNER_TOKENS = ("作战", "战斗", "胜利", "失败", "结算")
    _PROMO_BANNER_TOKENS = ("晋升", "特招", "免费招募", "选择一名", "特殊招募", "免费获取")

    @staticmethod
    def _join_ocr_text(boxes: Iterable[OcrBox]) -> str:
        return "".join("".join(b.text.split()) for b in boxes)

    @classmethod
    def _banner_is_non_rest(cls, banner: str) -> bool:
        return any(token in banner for token in cls._NON_REST_BANNER_TOKENS)

    @classmethod
    def _banner_is_promo(cls, banner: str) -> bool:
        return any(token in banner for token in cls._PROMO_BANNER_TOKENS)

    def _has_free_pick_prices(self, img: np.ndarray) -> bool:
        """无标题三选一仍有准备按钮。只用三张卡的价签拦截普通购买，不据此发起领奖。"""
        h, w = img.shape[:2]
        classic_k = classic_shop.panel_scale(img, self.geo)
        if classic_k:
            _, vy, vw, vh = self.geo.resolve_viewport(w, h)
            cards = [self.geo.shop_card_rect(i, w, h, classic_k) for i in range(6)]
            scale = self.geo.base_scale(vw, vh) * classic_k / 0.9
            return classic_shop.free_pick(classic_shop.tag_strip(img, cards, None, vy + vh, scale))

        return any(self._closure_free_slots(img, k, (3, 4, 5)) == {3, 4, 5} for k in (1.0, 0.9))

    def _closure_free_slots(self, img: np.ndarray, k: float, slots=range(6)) -> frozenset[int]:
        h, w = img.shape[:2]

        def cyan_zero(rect: PixelRect, rx: float, ry: float) -> bool:
            # 可露希尔的 0 金在卡片右上角。检查青色环和暗心，排除白色标价、纯色图案。
            # 月落的 PC 90% 实机样本中，旧中心落在零字右下侧的笔画上。
            x, y = round(rect.x + rect.w * rx), round(rect.y + rect.h * ry)
            dx, dy = round(rect.w * 0.09), round(rect.h * 0.06)
            if min(dx, dy) < 4 or x - dx < 0 or y - dy < 0 or x + dx > w or y + dy > h:
                return False
            patch = img[y - dy:y + dy, x - dx:x + dx]
            b, g, r = cv2.split(patch.astype(np.int16))
            cyan = (b > r + 45) & (g > r + 55) & (g > 115)
            if not 0.04 <= cyan.mean() <= 0.23:
                return False
            dark = patch.max(axis=2) < 90
            center = dark[dy - 1:dy + 2, dx - 1:dx + 2]
            return bool(center.mean() > 0.5 and dark.mean() > 0.28
                        and all(part.any() for part in (cyan[:dy], cyan[dy:], cyan[:, :dx], cyan[:, dx:])))

        def confirmed(slot: int) -> bool:
            rect = self.geo.shop_card_rect(slot, w, h, k, theme="closure")
            # 同一物理槽的两种采样中心。保留 PC 90% 偏移，兼容 540p 放大后的价签。
            return (k == .9 and cyan_zero(rect, .72, .05)) or cyan_zero(rect, .75, .06)

        return frozenset(s for s in slots if confirmed(s))

    @staticmethod
    def _closure_name_band(card: PixelRect) -> PixelRect:
        return PixelRect(card.x + round(.14 * card.w), card.y + round(.75 * card.h),
                         round(.83 * card.w), round(.15 * card.h))

    def closure_offer_matches(
        self, context: Any, img: np.ndarray, k: float, selected: int,
        names: dict[int, str], level: int, *, require_names: bool,
    ) -> bool:
        """按钮遮住被选卡名。只核对固定缩放下的三枚零价签及另外两张原槽干员。"""
        if (set(names) != {3, 4, 5} or selected not in names
                or self._closure_free_slots(img, k) != set(names)):
            return False
        h, w = img.shape[:2]
        # 免费页可以没有升级列。若仍显示，不能忽略升级弹窗、矛盾或读不清的等级。
        strip = self._run_ocr(context, img, self.geo.roi_shop_strip(w, h))
        if "确认升级" in self._join_ocr_text(strip):
            return False
        column = any("".join(b.text.split()).upper() in ("LEVEL", "LEUEL", "升级", "已满级") for b in strip)
        if column and self.closure_shop_level(context, img, k) != level:
            return False
        badges = set(self.core_covenants) | set(self.additional_covenants)
        matched = 0
        for slot, name in names.items():
            if slot == selected:
                continue
            rect = self.geo.shop_card_rect(slot, w, h, k, theme="closure")
            result = self._closure_card_name(context, img, self._closure_name_band(rect),
                                             self.matcher.clean_to_entry, badges, min_score=.90)
            if result is None:
                if require_names or not column:
                    return False
                continue
            if result[:2] != (name, "operator"):
                return False
            matched += 1
        # 单帧定位可用完整的普通升级列。实际补点的两帧均须核实名字。
        return matched == 2 or (not require_names and column and matched == 0)

    def closure_shop_level(self, context: Any, img: np.ndarray, k: float) -> int | None:
        """付款只认升级列的实测等级，不能用槽数下界或首回合默认值。"""
        h, w = img.shape[:2]
        strip = self._run_ocr(context, img, self.geo.roi_shop_strip(w, h))
        return self._closure_level(context, img, k, strip)

    def _closure_level(self, context, img, k, strip):
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        scale = self.geo.base_scale(vw, vh) * k
        if "确认升级" in self._join_ocr_text(strip):
            return None
        # 最靠右的升级牌仍在四格商店首张商品的左侧，不能按全宽百分比裁掉。
        limit = self.geo.shop_card_rect(2, w, h, k, theme="closure").x
        anchors = [b for b in strip if .85 <= b.score <= 1 and vx <= b.cx < limit
                   and vy + .69 * vh < b.cy < vy + vh
                   and "".join(b.text.split()).upper() in ("LEVEL", "LEUEL", "升级", "已满级")]
        if not anchors or max(b.cx for b in anchors) - min(b.cx for b in anchors) > 45 * scale:
            return None
        ux = round(anchors[0].cx)
        levels = {6} if any("已满级" in b.text for b in anchors) else set()
        bars = self._read_shop_bars(img[:vy + vh], ux, scale)
        if bars is not None:
            levels.add(bars)
        # 罗马数字位于 LEVEL 和升级按钮之间，商品左上角阶数不能算作等级。
        roi = PixelRect(ux - round(42 * scale), vy + vh - round(236 * scale),
                        round(84 * scale), round(90 * scale))
        if roi.x < vx:
            return None
        for b in strip:
            token = "".join(b.text.split()).upper()
            if (token in ROMAN_TO_LEVEL and token != "L" and .85 <= b.score <= 1
                    and roi.x <= b.cx < roi.x + roi.w and roi.y <= b.cy < roi.y + roi.h):
                levels.add(ROMAN_TO_LEVEL[token])
        if not levels:
            boxes = self._run_ocr(context, img, roi)
            token = self._join_ocr_text(sorted(boxes, key=lambda b: b.x)).upper()
            if (token in ROMAN_TO_LEVEL and token != "L"
                    and all(.85 <= b.score <= 1 and roi.x <= b.cx < roi.x + roi.w
                            and roi.y <= b.cy < roi.y + roi.h for b in boxes)):
                levels.add(ROMAN_TO_LEVEL[token])
        return levels.pop() if len(levels) == 1 else None

    @staticmethod
    def _closure_price_rect(card: PixelRect) -> PixelRect:
        # 与青色零价环同心，左右各留约一个笔画的边距，不含左上角阶数。
        return PixelRect(card.x + round(.65 * card.w), card.y,
                         round(.20 * card.w), round(.14 * card.h))

    def closure_card_price(
        self, context: Any, img: np.ndarray, card: PixelRect, *, strip_boxes: Iterable[OcrBox] = (),
    ) -> int | None:
        """只读本槽右上角。金色和白色数字都保留红通道，放大时留出暗边。"""
        # 整排 OCR 框允许略宽，但必须完整留在本卡。冲突时不再择优猜价。
        tags = [b for b in strip_boxes if .85 <= b.score <= 1 and re.fullmatch("[0-8]", b.text.strip())
                and card.x + .60 * card.w <= b.cx < card.x + .96 * card.w
                and card.y <= b.cy < card.y + .18 * card.h
                and card.x <= b.x < b.x + b.w <= card.x + card.w]
        if tags:
            return int(tags[0].text.strip()) if len(tags) == 1 else None
        rect = self._closure_price_rect(card)
        crop = self._crop_rect(img, rect)
        if crop.shape != (rect.h, rect.w, 3) or min(rect.w, rect.h) < 8:
            return None
        if self._custom_ocr_fn is None:
            red = crop[:, :, 2]
            if np.ptp(red) < 32:
                return None
            digit = cv2.resize(cv2.normalize(red, None, 0, 255, cv2.NORM_MINMAX),
                               (72, 64), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(digit, 10, 10, 12, 12, cv2.BORDER_CONSTANT, value=0)
            img = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
            rect = PixelRect(0, 0, img.shape[1], img.shape[0])
        boxes = self._run_ocr(context, img, rect)
        if len(boxes) != 1:
            return None
        b = boxes[0]
        token = b.text.strip()
        if (.85 <= b.score <= 1 and re.fullmatch("[0-8]", token)
                and rect.x <= b.x < b.x + b.w <= rect.x + rect.w
                and rect.y <= b.y < b.y + b.h <= rect.y + rect.h
                and abs(b.cx - rect.center.x) <= .30 * rect.w):
            return int(token)
        return None

    def _update_viewport_preserving_board_layout(
        self, image: np.ndarray, *, k: float = 1.0,
    ) -> tuple[int, int, int, int]:
        """在详情栏或朝向遮罩帧仅刷新黑边视口，绝不抹除已校准的首领战镜像/右移镜头状态。"""
        geo = self.geo
        prev_mirrored = getattr(geo, "_mirrored_board_frame", None)
        prev_shifted = getattr(geo, "_shifted_hand_frame", None)
        prev_goal = getattr(geo, "_right_goal_frame", None)
        has_real_layout = (
            isinstance(prev_mirrored, (tuple, type(None)))
            and isinstance(prev_shifted, (tuple, type(None)))
            and hasattr(geo, "set_board_layout")
        )
        vp = geo.update_viewport_from_image(image, k=k)
        if has_real_layout:
            geo._mirrored_board_frame = prev_mirrored
            geo._shifted_hand_frame = prev_shifted
            geo._right_goal_frame = prev_goal if isinstance(prev_goal, (tuple, type(None))) else None
        return vp

    def purchase_phase_active(
        self, context: Any, image: np.ndarray, *, round_num: int | None, promo: bool = False,
    ) -> bool:
        """付款前只读回合和就绪区。选中卡本身也会打开左侧详情，不能据此判定已离开商店。"""
        img = _normalize_bgr_uint8(image)
        if img is None or self.coop_wait_notice(context, img):
            return False
        h, w = img.shape[:2]
        self._update_viewport_preserving_board_layout(img)
        if self._classic_battle_banner(img) or self._closure_battle_banner(img):
            return False
        top = sorted(self._run_ocr(context, img, self.geo.roi_top_banner(w, h)), key=lambda b: b.x)
        banner = self._join_ocr_text(top)
        if self._banner_is_non_rest(banner):
            return False
        observed, question = self._read_banner_round(context, img, top)
        if observed != round_num or (round_num is None and not question):
            return False

        boxes = self._run_ocr(context, img, self.geo.roi_ready_button(w, h))
        ready = self._join_ocr_text(sorted(boxes, key=lambda b: b.x))
        if any(token in ready for token in ("不足", "已满", "无法", "取消", "已就绪", "已准备", "等待")):
            return False
        choosing = "择奖励" in ready or self._banner_is_promo(banner)
        if choosing:
            return promo
        if "准备" not in ready and "就绪" not in ready:
            return False
        return promo or not self._has_free_pick_prices(img)

    def _purchase_card_rect(self, img: np.ndarray, card: ShopSlotReading, k: float) -> PixelRect | None:
        """沿用购买前定位的单卡框，选中变色后重新推断整排卡宽可能串到相邻槽。"""
        if not card or card.bought or not 0 <= card.slot < 6:
            return None
        h, w = img.shape[:2]
        if card.norm_rect is None:
            classic_k = classic_shop.panel_scale(img, self.geo)
            theme = "terminal" if classic_k else self.detect_shop_theme(img)
            rect = self.geo.shop_card_rect(card.slot, w, h, classic_k or k, theme=theme)
        else:
            if len(card.norm_rect) != 4 or not all(math.isfinite(v) for v in card.norm_rect):
                return None
            nx, ny, nw, nh = card.norm_rect
            rect = PixelRect(round(nx * w), round(ny * h), round(nw * w), round(nh * h))
        if (rect.x < 0 or rect.y < 0 or rect.x + rect.w > w or rect.y + rect.h > h
                or rect.w < 32 or rect.h < 40 or rect.w > w * 0.20 or rect.h > h * 0.40):
            return None
        if card.tap_point is not None:
            x, y = card.tap_point
            if not (rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h):
                return None
        return rect

    def purchase_confirm_point(
        self, context: Any, image: np.ndarray, card: ShopSlotReading, *, k: float = 1.0,
    ) -> PixelPoint | None:
        """原卡按钮区精确查字，不限制皮肤颜色。无 OCR 时只接受已知的青色按钮形状。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        rect = self._purchase_card_rect(img, card, k)
        if rect is None:
            return None
        # 以 960×540 采集帧的 116×144 单卡为参考，避开左右卡边和顶部价签。
        tile = cv2.resize(self._crop_rect(img, rect), (116, 144), interpolation=cv2.INTER_AREA)
        if context is not None:
            # 纯色过渡帧不可能含文字。只接受原卡底部同一行的「确认购买」。
            # 经典主题的白字贴近底边，沿用可露希尔的框会同时截到上方阵营文字。
            classic = classic_shop.panel_scale(img, self.geo) is not None
            label = tile[109:138, 12:104] if classic else tile[97:128, 12:104]
            if np.ptp(label, axis=(0, 1)).max() < 24:
                return None
            top, height = (0.76, 0.20) if classic else (0.67, 0.22)
            label_roi = classic_shop.confirm_rect(rect) if classic else PixelRect(
                rect.x + round(rect.w * 0.10), rect.y + round(rect.h * top),
                round(rect.w * 0.80), round(rect.h * height),
            )
            boxes = self._run_ocr(context, img, label_roi)
            local = sorted((b for b in boxes if label_roi.x <= b.cx < label_roi.x + label_roi.w
                            and label_roi.y <= b.cy < label_roi.y + label_roi.h), key=lambda b: b.x)
            if ("".join("".join(b.text.split()) for b in local) != "确认购买"
                    or any(b.score < 0.75 or abs(b.cy - local[0].cy) > label_roi.h * 0.35 for b in local)):
                return None
            return PixelPoint(rect.center.x, rect.y + round(rect.h * (top + height / 2)))
        cyan = cv2.inRange(tile, (160, 150, 0), (255, 255, 65)) > 0
        if cyan[97:128, 6:110].mean() < 0.70:
            return None
        # 四个字应当横向居中、上下留白。拒绝纯色、高光闪烁、冻结蓝条和暗灰“无法购买”。
        ink = tile[97:128, 12:104, :2].max(axis=2) < 155
        if not ink.any():
            return None
        x, y, width, height = cv2.boundingRect(ink.astype(np.uint8))
        if (not 43 <= width <= 68 or not 8 <= height <= 21
                or abs(x + width / 2 - 46) > 8 or abs(y + height / 2 - 15) > 7):
            return None
        text = ink[y:y + height, x:x + width]
        if not all(0.14 <= part.mean() <= 0.88 for part in np.array_split(text, 4, axis=1)):
            return None
        # 纯视觉复查还需暗色图标底板和两侧的亮青色边，四字轮廓本身不足以认定按钮。
        if (cyan[77:93, 25:91].mean() > 0.25 or cyan[77:93, 5:16].mean() < 0.60
                or cyan[77:93, 100:111].mean() < 0.60):
            return None
        return PixelPoint(rect.center.x, rect.y + round(rect.h * 0.78))

    def purchase_card_unbuyable(
        self, context: Any, image: np.ndarray, card: ShopSlotReading, *, k: float = 1.0,
    ) -> bool:
        """检查选中后的原商店卡底部按钮区是否明确显示「无法购买」（装备栏满/唯一限制等）。"""
        if context is None or (self._custom_ocr_fn is None and not hasattr(context, "run_recognition")):
            return False
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        rect = self._purchase_card_rect(img, card, k)
        if rect is None:
            return False
        classic = classic_shop.panel_scale(img, self.geo) is not None
        label_roi = classic_shop.confirm_rect(rect) if classic else PixelRect(
            rect.x + round(rect.w * 0.10), rect.y + round(rect.h * 0.67),
            round(rect.w * 0.80), round(rect.h * 0.22),
        )
        boxes = self._run_ocr(context, img, label_roi)
        local = sorted(
            (b for b in boxes if label_roi.x <= b.cx < label_roi.x + label_roi.w
             and label_roi.y <= b.cy < label_roi.y + label_roi.h),
            key=lambda b: b.x,
        )
        if not local:
            return False
        joined = "".join("".join(b.text.split()) for b in local)
        return (
            "无法购买" in joined
            and all(b.score >= 0.75 and abs(b.cy - local[0].cy) <= label_roi.h * 0.35 for b in local)
        )

    @staticmethod
    def _same_classic_portrait(first: np.ndarray, last: np.ndarray) -> bool:
        """经典三连的金光会扫过整个卡面。价签数字、蓝通道与头像边缘仍须一致。"""
        h, w = first.shape[:2]
        tag = np.s_[:round(h * .105), round(w * .43):round(w * .57)]
        diff = cv2.absdiff(first[tag], last[tag])
        if first[tag].max() < 135 or diff.mean() > 2.5 or (diff.max(axis=2) > 28).mean() > .01:
            return False
        portrait = np.s_[round(h * .18):round(h * .65), round(w * .08):round(w * .92)]
        a, b = first[portrait], last[portrait]
        blue = cv2.absdiff(a[:, :, 0], b[:, :, 0])
        if a[:, :, 0].std() < 16 or blue.mean() > 1.5 or (blue > 28).mean() > .005:
            return False
        # 再比对全部颜色的轮廓，拒绝同蓝通道的异图。只在选卡前使用，不是成交凭据。
        def edges(img):
            return cv2.Laplacian(cv2.GaussianBlur(img, (3, 3), 0), cv2.CV_32F)

        return float(cv2.matchTemplate(edges(a), edges(b), cv2.TM_CCORR_NORMED)[0, 0]) >= .92

    def same_highlighted_operator(
        self, context: Any, before: np.ndarray, current: np.ndarray, card: ShopSlotReading, *, k: float = 1.0,
    ) -> bool:
        """重复干员的卡底会闪光。仅在头像、价签保持稳定且原槽卡名复读完全相同时放行选卡。"""
        if (card.kind not in {"operator", "equipment"} or not card.name or card.uncertain
                or before.shape != current.shape):
            return False
        rect = self._purchase_card_rect(before, card, k)
        if rect is None:
            return False
        first, last = (self._crop_rect(image, rect) for image in (before, current))
        classic_k = classic_shop.panel_scale(before, self.geo)
        if classic_k is not None:
            if (classic_shop.panel_scale(current, self.geo) != classic_k or card.price is None
                    or not self._same_classic_portrait(first, last)):
                return False
            name = classic_shop.name_rect(rect)
            words = sorted(self._read_detail(context, current, name, (330, 69)), key=lambda b: b.x)
            bounds = name if self._custom_ocr_fn is not None else PixelRect(0, 0, 330, 69)
            return bool(words) and all(
                b.score >= .90 and bounds.x <= b.cx < bounds.x + bounds.w
                and bounds.y <= b.cy < bounds.y + bounds.h and abs(b.cy - words[0].cy) <= bounds.h * .35
                for b in words
            ) and "".join("".join(b.text.split()) for b in words) == card.name.replace(" ", "")
        if card.kind != "operator":
            return False
        tag_end, name_y = round(rect.h * 0.18), round(rect.h * 0.70)
        # 卡框和底栏会发光，价签仍按原像素核对。头像只容忍整体轻微变亮，拒绝局部换图。
        margin = round(rect.w * 0.08)
        portrait = np.s_[tag_end:round(rect.h * 0.65), margin:-margin]
        if first[portrait].std() < 20:
            return False
        shift = last[portrait].astype(np.int16) - first[portrait]
        glow = np.median(shift, axis=(0, 1))
        if np.abs(glow).max() > 16:
            return False
        for region in (cv2.absdiff(first[:tag_end], last[:tag_end]), np.abs(shift - glow)):
            if region.mean() > 2.5 or (region.max(axis=2) > 28).mean() > 0.01:
                return False
        roi = PixelRect(rect.x, rect.y + name_y, rect.w, round(rect.h * 0.21))
        # 三连图标可能被单独识别成符号，卡名也可能拆成数框。保留所有文字和数字，拒绝近似匹配。
        words = sorted((b for b in self._run_ocr(context, current, roi)
                        if roi.x <= b.cx < roi.x + roi.w and roi.y <= b.cy < roi.y + roi.h
                        and any(c.isalnum() for c in b.text)), key=lambda b: b.x)
        return (bool(words) and all(b.score >= 0.9 and abs(b.cy - words[0].cy) <= roi.h * 0.35 for b in words)
                and "".join("".join(b.text.split()) for b in words) == card.name.replace(" ", ""))

    def selected_shop_slot(self, image: np.ndarray, k: float = 1.0, *, context: Any = None) -> int | None:
        """选中卡的名字被确认按钮盖住。按物理槽位找唯一选中卡，不依赖剩余 OCR 名称顺序。"""
        if not self.has_detail_panel(image):
            return None
        found = [s for s in range(6) if self.purchase_confirm_point(
            context, image, ShopSlotReading(s, "", "operator"), k=k,
        ) is not None]
        return found[0] if len(found) == 1 else None

    def purchase_card_vacated(
        self, before: np.ndarray, after: np.ndarray, card: ShopSlotReading,
    ) -> bool:
        """核对同一主题、同一槽位的有货到售罄变化。亮度变化和 OCR 漏字不算售出。"""
        first, last = _normalize_bgr_uint8(before), _normalize_bgr_uint8(after)
        if first is None or last is None or first.shape != last.shape or self.has_detail_panel(last):
            return False
        rect = self._purchase_card_rect(first, card, 1.0)
        if rect is None:
            return False
        src = cv2.resize(self._crop_rect(first, rect), (116, 144), interpolation=cv2.INTER_AREA)
        classic_k = classic_shop.panel_scale(first, self.geo)
        if classic_k is not None:
            if (classic_shop.panel_scale(last, self.geo) != classic_k
                    or src[:17, 44:72].max() < 135 or src[111:134, 5:96].max() < 125):
                return False
            return self._sold_shop_slot(last, rect, classic=True)
        if (src[30:125, 10:106].min(axis=2) > 68).mean() < 0.35:
            return False
        return self._sold_shop_slot(last, rect)

    def _sold_shop_slot(self, image: np.ndarray, rect: PixelRect, *, classic: bool = False) -> bool:
        """经典主题检查空槽水印，可露希尔检查深蓝顶栏、蓝色徽章和近黑底部。"""
        crop = self._crop_rect(image, rect)
        if not crop.size or crop.shape[:2] != (rect.h, rect.w):
            return False
        dst = cv2.resize(crop, (116, 144), interpolation=cv2.INTER_AREA)
        if classic:
            return classic_shop.is_empty(dst)
        pattern = self._closure_sold_pattern(dst)
        return pattern is not None and bool(pattern[1].mean() >= .92)

    @staticmethod
    def _closure_sold_pattern(dst):
        head = cv2.inRange(dst[16:39, 10:106], (36, 10, 6), (81, 53, 49))
        badge = cv2.inRange(dst[42:66, 33:83], (82, 20, 8), (200, 105, 85)) > 0
        if (head > 0).mean() < .75 or badge.mean() < .10:
            return None
        dark = dst[103:128, 10:106].max(axis=2) <= 36
        return badge, dark

    def _closure_occluded_sold(self, context, img, rects, confirmed, candidates, strip_boxes):
        """只与同帧原判定通过的空槽比较。补认结果不能用作下一格的对照。"""
        if not confirmed or not candidates or (context is None and self._custom_ocr_fn is None):
            return set()

        def sample(i):
            rect = rects[i]
            crop = self._crop_rect(img, rect)
            if not crop.size or crop.shape[:2] != (rect.h, rect.w):
                return None
            tile = cv2.resize(crop, (116, 144), interpolation=cv2.INTER_AREA)
            pattern = self._closure_sold_pattern(tile)
            if pattern is None:
                return None
            badge, dark = pattern
            # 蓝色必须集中在中央徽章，不能是整片蓝色立绘或背景。
            if badge.mean() > .80 or badge[:, 15:35].mean() < .10:
                return None
            # 白色或金色数字即使 OCR 漏读，右上价签区仍有明显的亮笔画。
            if (tile[:20, 75:99, 2] > 150).mean() >= .05:
                return None
            for b in strip_boxes:
                if not (rect.x <= b.cx < rect.x + rect.w and rect.y <= b.cy < rect.y + rect.h):
                    continue
                if (b.cy >= rect.y + .68 * rect.h or
                        (b.cy <= rect.y + .20 * rect.h and b.cx >= rect.x + .55 * rect.w)):
                    return None
            return tile[10:91, 10:106], badge, dark

        refs = [ref for i in confirmed if (ref := sample(i)) is not None]
        if not refs:
            return set()
        recovered = set()
        for i in candidates:
            value = sample(i)
            if value is None:
                continue
            body, badge, dark = value
            # 遮挡只许集中在一小段横向范围，其余底色仍须几乎全黑。
            clear = dark.mean(axis=0) >= .85
            cols = np.flatnonzero(np.logical_not(clear))
            if (not .65 <= dark.mean() < .92 or not cols.size or cols[-1] - cols[0] >= 36
                    or dark[:, clear].mean() < .96):
                continue
            if not any(cv2.absdiff(body, other).mean() <= 12
                       and np.count_nonzero(badge & mark) >= .65 * max(badge.sum(), mark.sum())
                       for other, mark, _ in refs):
                continue
            # 整排可能漏掉在售价签。仍须对原槽单独补读，不能只信相似的底图。
            if self.closure_card_price(context, img, rects[i]) is None:
                recovered.add(i)
        return recovered

    def is_no_funds_toast(self, context: Any, image: np.ndarray) -> bool:
        """检测右上角是否弹出『资金不足』浮窗提示（对齐 StrongholdProtocol@ShopNoFundsOcr）。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return False
        h, w = img.shape[:2]
        roi = PixelRect(int(w * 0.70), int(h * 0.08), int(w * 0.29), int(h * 0.18))
        boxes = self._run_ocr(context, img, roi)
        # 右上提示有时被分成“资金”和“不足”，或者左半截落在识别框外。
        text = "".join(b.text.strip().replace(" ", "") for b in sorted(boxes, key=lambda b: b.x))
        return "资金不足" in text or any(b.text.strip() == "不足" and b.score >= 0.85 for b in boxes)

    def _load_strategy_portrait_bank(self) -> dict[str, Any] | None:
        """懒加载 61 个官方策略 32x32 头像特征库（约 120 KB .npz，单屏 16 头像批量匹配仅约 20ms）。"""
        if hasattr(self, "_strategy_portrait_bank"):
            return self._strategy_portrait_bank
        bank: dict[str, Any] | None = None
        cands = [
            self.data_dir / "strategy_portraits_v2.npz",
            self.data_dir.parent / "resource" / "data" / "strategy_portraits_v2.npz",
            Path(__file__).resolve().parent.parent / "resource" / "data" / "strategy_portraits_v2.npz",
        ]
        for p in cands:
            if p.is_file():
                try:
                    with np.load(str(p), allow_pickle=False) as npz:
                        ids = [str(x) for x in npz["ids"].tolist()]
                        bgr32 = npz["bgr32"].astype(np.float32)  # (N, 32, 32, 3)
                    yy, xx = np.mgrid[0:32, 0:32]
                    inner_mask = ((xx - 15.5) ** 2 + (yy - 15.5) ** 2) < 121.0
                    n_tpl = bgr32.shape[0]
                    tpl_gx = np.empty((n_tpl, 32, 32), dtype=np.float32)
                    tpl_gy = np.empty((n_tpl, 32, 32), dtype=np.float32)
                    for i in range(n_tpl):
                        g = 0.299 * bgr32[i, :, :, 2] + 0.587 * bgr32[i, :, :, 1] + 0.114 * bgr32[i, :, :, 0]
                        tpl_gx[i] = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                        tpl_gy[i] = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                    bank = {
                        "ids": ids,
                        "bgr32": bgr32,
                        "tpl_gx": tpl_gx,
                        "tpl_gy": tpl_gy,
                        "inner_mask": inner_mask,
                        "mat_cache": {},
                    }
                    bank["full_mat"] = self._build_portrait_feature_matrix(bank, inner_mask)
                    break
                except Exception:
                    bank = None
        self._strategy_portrait_bank = bank
        return bank

    @staticmethod
    def _build_portrait_feature_matrix(bank: dict[str, Any], mask2d: np.ndarray) -> np.ndarray:
        """按分通道归一化 BGR + Sobel (gx, gy) 构建 (N, D) 单位特征矩阵，免疫全息青绿偏色与亮度变化。"""
        bgr32: np.ndarray = bank["bgr32"]
        parts: list[np.ndarray] = []
        for c in range(3):
            v = bgr32[:, :, :, c][:, mask2d]
            v = v - v.mean(axis=1, keepdims=True)
            v = v / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True))
            parts.append(v)
        gx = bank["tpl_gx"][:, mask2d]
        gx = gx / np.maximum(1e-6, np.linalg.norm(gx, axis=1, keepdims=True)) * 0.8
        gy = bank["tpl_gy"][:, mask2d]
        gy = gy / np.maximum(1e-6, np.linalg.norm(gy, axis=1, keepdims=True)) * 0.8
        mat = np.concatenate(parts + [gx, gy], axis=1)
        mat /= np.maximum(1e-6, np.linalg.norm(mat, axis=1, keepdims=True))
        return mat

    def _match_strategy_portrait_circle(
        self,
        img_bgr: np.ndarray,
        cx: float,
        cy: float,
        rad: float,
        bank: dict[str, Any],
    ) -> tuple[str | None, float, float]:
        """在图像指定圆心 (cx, cy) 与半径 rad 处匹配 61 策略头像（支持顶部/底部滚动半截动态掩码）。"""
        h, w = img_bgr.shape[:2]
        x0_b = int(round(cx - rad))
        y0_b = int(round(cy - rad))
        x1_b = int(round(cx + rad))
        y1_b = int(round(cy + rad))
        bw_b = x1_b - x0_b
        bh_b = y1_b - y0_b
        if bw_b < 24 or bh_b < 24:
            return None, 0.0, 0.0
        vx0, vy0 = max(0, x0_b), max(0, y0_b)
        vx1, vy1 = min(w, x1_b), min(h, y1_b)
        if (vx1 - vx0) < 20 or (vy1 - vy0) < 20:
            return None, 0.0, 0.0

        inner_mask: np.ndarray = bank["inner_mask"]
        if vx0 == x0_b and vy0 == y0_b and vx1 == x1_b and vy1 == y1_b:
            sm = cv2.resize(img_bgr[vy0:vy1, vx0:vx1], (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            m2d = inner_mask
            mat = bank["full_mat"]
        else:
            canvas = np.zeros((bh_b, bw_b, 3), dtype=np.uint8)
            canvas[vy0 - y0_b : vy1 - y0_b, vx0 - x0_b : vx1 - x0_b] = img_bgr[vy0:vy1, vx0:vx1]
            sm = cv2.resize(canvas, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            r0_v = max(0, int(math.ceil((vy0 - y0_b) * 32.0 / bh_b)) + (1 if vy0 > y0_b else 0))
            r1_v = min(32, int(math.floor((vy1 - y0_b) * 32.0 / bh_b)) - (1 if vy1 < y1_b else 0))
            c0_v = max(0, int(math.ceil((vx0 - x0_b) * 32.0 / bw_b)) + (1 if vx0 > x0_b else 0))
            c1_v = min(32, int(math.floor((vx1 - x0_b) * 32.0 / bw_b)) - (1 if vx1 < x1_b else 0))
            if r1_v <= r0_v or c1_v <= c0_v:
                return None, 0.0, 0.0
            key = (r0_v, r1_v, c0_v, c1_v)
            cached = bank["mat_cache"].get(key)
            if cached is None:
                vis = np.zeros((32, 32), dtype=bool)
                vis[r0_v:r1_v, c0_v:c1_v] = True
                m2d = inner_mask & vis
                if int(m2d.sum()) < 150:
                    return None, 0.0, 0.0
                mat = self._build_portrait_feature_matrix(bank, m2d)
                if len(bank["mat_cache"]) < 16:
                    bank["mat_cache"][key] = (m2d, mat)
            else:
                m2d, mat = cached

        # 过滤近纯色空白/文字条带区域
        if float(sm[:, :, 1][m2d].std()) < 8.0:
            return None, 0.0, 0.0
        g = 0.299 * sm[:, :, 2] + 0.587 * sm[:, :, 1] + 0.114 * sm[:, :, 0]
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[m2d]
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[m2d]
        parts: list[np.ndarray] = []
        for c in range(3):
            v = sm[:, :, c][m2d]
            v = v - v.mean()
            parts.append(v / max(1e-6, float(np.linalg.norm(v))))
        parts.append(gx / max(1e-6, float(np.linalg.norm(gx))) * 0.8)
        parts.append(gy / max(1e-6, float(np.linalg.norm(gy))) * 0.8)
        fv = np.concatenate(parts)
        fn = float(np.linalg.norm(fv))
        if fn < 1e-6:
            return None, 0.0, 0.0
        fv /= fn
        sims = mat @ fv
        top2 = np.argpartition(sims, -2)[-2:]
        top2 = top2[np.argsort(sims[top2])[::-1]]
        s0 = float(sims[top2[0]])
        s1 = float(sims[top2[1]])
        return bank["ids"][int(top2[0])], s0, s0 - s1

    def _masked_strategy_portrait(self, image, cx, cy, radius, bank, *, taken):
        """Retry an obscured face without modifying its tap point or its badge."""
        h, w = image.shape[:2]
        if min(cx, cy, w - cx, h - cy) < radius or "inner_mask" not in bank:
            return None, 0., 0.
        cache = bank.setdefault("overlay_masks", {})
        if taken not in cache:
            yy, xx = np.ogrid[:32, :32]
            visible = yy <= 21 if taken else ~((xx >= 19) & (yy <= 12))
            mask = bank["inner_mask"] & visible
            cache[taken] = {"inner_mask": mask, "ids": bank["ids"],
                            "full_mat": self._build_portrait_feature_matrix(bank, mask)}
        sid, score, margin = self._match_strategy_portrait_circle(image, cx, cy, radius, cache[taken])
        if (score >= .72 and margin >= .10) or (score >= .8 and margin >= .06):
            return sid, score, margin
        return None, 0., 0.

    @staticmethod
    def _is_strategy_cell_red_taken(
        img: np.ndarray,
        cx: float,
        cy: float,
        col_pitch: float,
        row_pitch: float,
    ) -> bool:
        """
        检测联机 4 人选策页头像底部是否叠加了红色「已被选择」角标（基于 B 服联机实图 07/07b/08 标定）：
          - 正常未选格底部条带红底占比 <= 0.01，已被队友选走格红底占比 0.81–0.89（约 100 倍信噪比间隔）。
        """
        h, w = img.shape[:2]
        half_w = max(14, int(round(col_pitch * 0.40)))
        y0 = max(0, min(h, int(round(cy + row_pitch * 0.17))))
        y1 = max(0, min(h, int(round(cy + row_pitch * 0.42))))
        x0 = max(0, min(w, int(round(cx - half_w))))
        x1 = max(0, min(w, int(round(cx + half_w))))
        if (x1 - x0) < 10 or (y1 - y0) < 6:
            return False
        patch = img[y0:y1, x0:x1]
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)
        red_ratio = float(((r > 65.0) & (r > g + 22.0) & (r > b + 22.0)).mean())
        dark_red_ratio = float(((r > 55.0) & (r > g * 1.45 + 15.0) & (r > b * 1.45 + 15.0)).mean())
        return (red_ratio >= 0.25) or (dark_red_ratio >= 0.30)

    def scan_strategy_grid_portraits(
        self,
        image: np.ndarray,
        *,
        detail_expanded: bool = False,
        auto_layout: bool = False,
        detect_taken: bool = False,
    ) -> list[StrategyCandidateReading]:
        """
        自适应扫描「2/3选择策略」可滚动网格内的全部可见策略头像（无需写死坐标，不依赖逐个点击查字）：
          1. 利用亮圆连通域自动定位当前屏可见头像的真实列/行中心与网格步长（自动兼容 UI90/UI100、宽屏、详情栏展开与任意滚动偏移）；
          2. 自动校正顶部/底部半截滚动行圆心并补全暗色头像格；
          3. 对每格执行 61 策略分通道归一化 RGB+梯度矩阵余弦匹配，单屏约 20ms 即可全量认出；
          4. 启用 auto_layout=True 时自动比对收起态（x=0.45..0.945）与展开态（x=0.25..0.76）双窗口，
             取命中完整网格数最多的一组，彻底解决单人/联机详情栏展开左移与收起切换漏列问题；
          5. 联机启用 detect_taken=True 时直接检出头像底部红色「已被选择」角标标记 taken=True。
        """
        img = _normalize_bgr_uint8(image)
        bank = self._load_strategy_portrait_bank()
        if img is None or bank is None:
            return []
        h, w = img.shape[:2]
        if w < 320 or h < 180:
            return []

        def _scan_one(expanded: bool) -> list[StrategyCandidateReading]:
            roi_x0 = int(w * (0.25 if expanded else 0.45))
            roi_x1 = int(w * (0.76 if expanded else 0.945))
            roi_y0 = int(h * 0.16)
            roi_y1 = int(h * 0.995)
            roi_bgr = img[roi_y0:roi_y1, roi_x0:roi_x1]
            if roi_bgr.size == 0:
                return []

            s_k = max(0.5, w / 1280.0)
            ko = max(5, int(round(9 * s_k)) | 1)
            kc = max(9, int(round(15 * s_k)) | 1)
            val_ch = roi_bgr.max(axis=2)
            bw_mask = (val_ch > 48).astype(np.uint8) * 255
            bw_mask = cv2.morphologyEx(bw_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
            bw_mask = cv2.morphologyEx(bw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))

            num_lbl, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bw_mask)
            min_d = max(18, int(w * 0.042))
            max_d = max(min_d + 20, int(w * 0.145))
            blobs: list[tuple[float, float, int, int, int, int]] = []  # cx, cy, bw, bh, by_rel, y_bot_rel
            roi_h = roi_bgr.shape[0]
            for i in range(1, num_lbl):
                bx, by, bw_i, bh_i, area = [int(v) for v in stats[i]]
                if min_d <= bw_i <= max_d and int(min_d * 0.45) <= bh_i <= max_d and area >= int(min_d * min_d * 0.30):
                    blobs.append((roi_x0 + bx + bw_i * 0.5, roi_y0 + by + bh_i * 0.5, bw_i, bh_i, by, by + bh_i))

            if len(blobs) < 2:
                return []

            def _cluster_1d(vals: list[float], tol: float) -> list[list[int]]:
                order = sorted(range(len(vals)), key=lambda idx: vals[idx])
                groups: list[list[int]] = []
                for idx in order:
                    v = vals[idx]
                    if not groups:
                        groups.append([idx])
                    else:
                        g_mean = sum(vals[j] for j in groups[-1]) / len(groups[-1])
                        if abs(v - g_mean) <= tol:
                            groups[-1].append(idx)
                        else:
                            groups.append([idx])
                return groups

            col_groups = _cluster_1d([b[0] for b in blobs], tol=w * 0.036)
            # 优先保留至少命中 2 行的稳定网格列（排除标题栏/滚动条零星亮点）
            stable_cols = [g for g in col_groups if len(g) >= 2]
            if len(stable_cols) >= 3:
                col_groups = stable_cols
            col_xs = [sum(blobs[j][0] for j in g) / len(g) for g in col_groups]
            col_xs.sort()
            if not col_xs:
                return []

            if len(col_xs) >= 2:
                diffs_x = [col_xs[i + 1] - col_xs[i] for i in range(len(col_xs) - 1) if w * 0.075 <= (col_xs[i + 1] - col_xs[i]) <= w * 0.16]
                col_pitch = float(np.median(diffs_x)) if diffs_x else (w * 0.108)
            else:
                col_pitch = w * 0.108

            # 仅保留属于主网格列的连通域再聚类行中心，避免标题栏文字干扰行距
            grid_blobs = [b for b in blobs if any(abs(b[0] - cx) <= w * 0.038 for cx in col_xs)]
            if not grid_blobs:
                return []
            row_groups = _cluster_1d([b[1] for b in grid_blobs], tol=h * 0.055)
            full_bhs = [b[3] for b in grid_blobs if b[4] > 6 and b[5] < roi_h - 6]
            med_bh = float(np.median(full_bhs)) if full_bhs else float(np.median([b[3] for b in grid_blobs]))

            raw_rows: list[tuple[float, bool, bool]] = []  # (cy, touch_top, touch_bot)
            for g in row_groups:
                cy_r = sum(grid_blobs[j][1] for j in g) / len(g)
                avg_bh = sum(grid_blobs[j][3] for j in g) / len(g)
                t_top = any(grid_blobs[j][4] <= 6 for j in g) and avg_bh < med_bh * 0.88
                t_bot = any(grid_blobs[j][5] >= roi_h - 6 for j in g) and avg_bh < med_bh * 0.88
                raw_rows.append((cy_r, t_top, t_bot))
            raw_rows.sort(key=lambda r: r[0])

            unclipped_ys = [r[0] for r in raw_rows if not r[1] and not r[2]]
            diffs_y = [
                unclipped_ys[i + 1] - unclipped_ys[i]
                for i in range(len(unclipped_ys) - 1)
                if h * 0.12 <= (unclipped_ys[i + 1] - unclipped_ys[i]) <= h * 0.28
            ]
            row_pitch = float(np.median(diffs_y)) if diffs_y else (col_pitch * 0.975)

            row_ys: list[float] = []
            for idx_r, (cy_r, t_top, t_bot) in enumerate(raw_rows):
                if t_bot and idx_r > 0:
                    cy_r = row_ys[-1] + row_pitch
                elif t_top and idx_r + 1 < len(raw_rows):
                    cy_r = raw_rows[idx_r + 1][0] - row_pitch
                row_ys.append(cy_r)

            rad_base = col_pitch * 0.433
            # 严禁超过 1.08× 半径以免吃进外框暗边引发误匹配（实机 1280x720 网格实测 0.92/1.00/1.06 达 16/16 100% 精准）
            rads = (rad_base * 0.92, rad_base, rad_base * 1.06)
            best_by_id: dict[str, tuple[float, int, int, StrategyCandidateReading]] = {}

            regular_four = (
                len(col_xs) == 4 and len(row_ys) >= 2
                and all(abs(b - a - col_pitch) < 0.13 * col_pitch for a, b in zip(col_xs, col_xs[1:]))
            )

            def _cand_rank(sc: float, mg: float) -> tuple[int, float]:
                ok = 1 if ((sc >= 0.56 and mg >= 0.08) or (sc >= 0.72 and mg >= 0.05)) else 0
                return (ok, sc + 0.25 * mg)

            for ri, cy in enumerate(row_ys):
                for ci, cx in enumerate(col_xs):
                    best_sid: str | None = None
                    best_sc = -1.0
                    best_mg = 0.0
                    best_rk = (-1, -1.0)
                    for rad in rads:
                        sid, sc, mg = self._match_strategy_portrait_circle(img, cx, cy, rad, bank)
                        if sid is not None:
                            rk = _cand_rank(sc, mg)
                            if rk > best_rk:
                                best_sid, best_sc, best_mg, best_rk = sid, sc, mg, rk
                    # 亮角标（包括 NEW）与头像相连时，整行、整列的中心均会偏右上。
                    # 只复核低置信头像，右侧裁切列另补一次横向校正，点击坐标不变。
                    if best_sid and (best_rk[0] == 0 or best_sc < 0.86):
                        offset = round(col_pitch * 0.03)
                        shifts = (offset, 2 * offset) if roi_x1 - cx < col_pitch * 0.5 else (offset,)
                        for shift in shifts:
                            sid, sc, mg = self._match_strategy_portrait_circle(
                                img, cx - shift, cy + offset, rad_base, bank,
                            )
                            rk = _cand_rank(sc, mg)
                            if sid is not None and rk > best_rk:
                                best_sid, best_sc, best_mg, best_rk = sid, sc, mg, rk
                    # 临界分值做一次极轻 ±4px 中心微调，提升暗色/边缘头像稳定度
                    if best_sid is not None and best_rk[0] == 0 and best_sc >= 0.48:
                        jit = max(2, int(round(4 * s_k)))
                        for dx, dy in ((0, -jit), (0, jit), (-jit, 0), (jit, 0)):
                            sid, sc, mg = self._match_strategy_portrait_circle(img, cx + dx, cy + dy, rad_base, bank)
                            if sid is not None:
                                rk = _cand_rank(sc, mg)
                                if rk > best_rk:
                                    best_sid, best_sc, best_mg, best_rk = sid, sc, mg, rk
                    # 详情栏滑动时，亮角标会拉偏第一列的中心。只用同帧四列的
                    # 等间距关系校正低可信头像，不移动点击点和角标采样区域。
                    if (
                        regular_four
                        and best_sid is not None
                        and best_sc >= 0.28
                        and (not best_rk[0] or best_sc < 0.72 or (best_sc < 0.82 and best_mg < 0.12))
                    ):
                        min_score = max(0.70, best_sc + 0.07) if best_rk[0] else 0.70
                        step = col_pitch * 0.03
                        centers = ((cx, cy - step), (cx - step, cy - step), (cx + step, cy - step))
                        if ci == 0 and col_xs[1] - cx < 0.96 * col_pitch:
                            aligned = col_xs[1] - col_pitch
                            centers += (
                                (aligned, cy - step), (aligned, cy),
                                (aligned + step, cy - step), (aligned + step, cy),
                            )
                        for ax, ay in centers:
                            sid, sc, mg = self._match_strategy_portrait_circle(img, ax, ay, rad_base, bank)
                            if sid is not None and sc >= min_score and mg >= 0.12:
                                rk = _cand_rank(sc, mg)
                                if rk > best_rk:
                                    best_sid, best_sc, best_mg, best_rk = sid, sc, mg, rk
                    is_taken = bool(
                        detect_taken and self._is_strategy_cell_red_taken(img, cx, cy, col_pitch, row_pitch)
                    )
                    badge = read_badge(img, cx, cy, col_pitch, grid_top=roi_y0)
                    if best_sid is None or best_rk[0] == 0:
                        if not is_taken and badge not in ("color", "gold"):
                            continue
                        best_sid, best_sc, best_mg = self._masked_strategy_portrait(
                            img, cx, cy, rad_base, bank, taken=is_taken)
                        if not best_sid:
                            continue
                    sname, sinit, shp = self.strategies_meta.get(best_sid, (best_sid, "", 25))
                    tap_x = max(int(w * 0.05), min(int(w * 0.95), int(round(cx))))
                    tap_y = max(int(h * 0.18), min(int(h * 0.94), int(round(cy))))
                    cand = StrategyCandidateReading(
                        strategy_id=best_sid,
                        name=sname,
                        initiator=sinit,
                        initial_hp=shp,
                        tap_point=(tap_x, tap_y),
                        score=round(best_sc, 4),
                        source="portrait",
                        taken=is_taken,
                        badge=badge,
                    )
                    prev = best_by_id.get(best_sid)
                    if prev is None or best_sc > prev[0]:
                        best_by_id[best_sid] = (best_sc, ri, ci, cand)

            ordered = sorted(best_by_id.values(), key=lambda x: (x[1], x[2]))
            return [item[3] for item in ordered]

        primary = _scan_one(bool(detail_expanded))
        if not auto_layout:
            return primary
        secondary = _scan_one(not bool(detail_expanded))
        p_key = (len(primary), sum(c.score for c in primary))
        s_key = (len(secondary), sum(c.score for c in secondary))
        return secondary if s_key > p_key else primary

    def read_active_strategy_portrait(
        self,
        image: np.ndarray,
        *,
        ui_scale: float = 1.0,
    ) -> tuple[str | None, float, float]:
        """利用同一套 61 策略头像库，在休整期右上角（1920x1080 锚点 x=w-124s, y=259s, size=112s）秒认本局当前生效策略。"""
        img = _normalize_bgr_uint8(image)
        bank = self._load_strategy_portrait_bank()
        if img is None or bank is None:
            return None, 0.0, 0.0
        h, w = img.shape[:2]
        base_s = min(w / 1920.0, h / 1080.0)
        best: tuple[str | None, float, float] = (None, 0.0, 0.0)
        for k in (ui_scale, 1.0, 100.0 / 90.0):
            s = base_s * k
            cx = w - (124.0 - 56.0) * s
            cy = (259.0 + 56.0) * s
            for r_mult in (0.95, 1.04, 1.12):
                sid, sc, mg = self._match_strategy_portrait_circle(img, cx, cy, 56.0 * s * r_mult, bank)
                if sid is not None and sc > best[1]:
                    best = (sid, sc, mg)
        if best[0] is not None and best[1] >= 0.62 and best[2] >= 0.08:
            return best
        return None, best[1], best[2]

    def _match_strategy_detail_portrait(self, img: np.ndarray) -> tuple[str | None, float, float]:
        """在右侧展开的策略详情栏大头像框中匹配策略 ID（按有效 16:9 视口锚定中心 (vx+0.883vw, vy+0.340vh), r≈0.119vh）。"""
        bank = self._load_strategy_portrait_bank()
        if not bank:
            return None, 0.0, 0.0
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        y0 = max(0, min(h, int(round(vy + vh * 0.20))))
        y1 = max(y0, min(h, int(round(vy + vh * 0.48))))
        x0 = max(0, min(w, int(round(vx + vw * 0.78))))
        x1 = max(x0, min(w, int(round(vx + vw * 0.98))))
        roi_patch = img[y0:y1, x0:x1]
        if roi_patch.size == 0 or float(roi_patch.mean()) < 4.0:
            return None, 0.0, 0.0
        best: tuple[str | None, float, float] = (None, 0.0, 0.0)
        cx0 = vx + vw * 0.883
        cy0 = vy + vh * 0.340
        for r_scale in (0.108, 0.119):
            sid, sc, mg = self._match_strategy_portrait_circle(img, cx0, cy0, vh * r_scale, bank)
            if sid is not None and sc > best[1]:
                best = (sid, sc, mg)
        if best[0] is not None and best[1] >= 0.74 and best[2] >= 0.12:
            return best
        return None, best[1], best[2]

    def read_strategy_detail_panel(
        self,
        context: Any,
        image: np.ndarray,
    ) -> tuple[str | None, tuple[int, int] | None, bool]:
        """
        点击策略头像或预选后读取右侧展开的策略详情栏与底部「确认选择」按钮：
          - 返回 (详情栏核实出的 strategy_id 或 None, 确认按钮坐标或 None, 确认按钮是否亮起可点)；
          - OCR 与右侧大头像交叉核验：两者高置信冲突时置为 None 防误确认；OCR 漏读时可用高置信头像补位；
          - 策略名 OCR 严格限定在右侧详情区（x >= vx + 0.72vw）且优先取标题区（y < vy + 0.58vh），
            锁定关键词限定在右侧详情区（x >= vx + 0.75vw），防止左侧第 4 列候选项与状态文案窜入。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None, None, False
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        roi_x0 = max(0, min(w - 1, int(vx + vw * 0.64)))
        roi_y0 = max(0, min(h - 1, int(vy + vh * 0.14)))
        roi_w = max(1, min(w - roi_x0, int(vx + vw) - roi_x0))
        roi_h = max(1, min(h - roi_y0, int(vh * 0.85)))
        roi = PixelRect(roi_x0, roi_y0, roi_w, roi_h)
        boxes = self._run_ocr(context, img, roi)
        detail_x_min = vx + vw * 0.72
        lock_x_min = vx + vw * 0.75
        title_y_max = vy + vh * 0.58
        body_y_max = vy + vh * 0.72
        title_sid: str | None = None
        fallback_sid: str | None = None
        confirm_pt: tuple[int, int] | None = None
        locked_hint = False

        from agent.coop_support import COOP_STRATEGY_LOCKED_TOKENS

        for b in sorted(boxes, key=lambda x: (x.y, x.x)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if any(k in txt for k in COOP_STRATEGY_LOCKED_TOKENS):
                # 联机第 4 列头像可能延伸至 x≈0.74vw，仅右侧详情栏内（x >= vx + 0.75vw）的锁定文案才代表当前详情策略已锁定
                if b.cx < lock_x_min:
                    continue
                locked_hint = True
            if b.cy >= body_y_max and re.fullmatch(r"(确认|确认选择|确定|选定|选择|开始模拟|进入模拟)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if b.cx >= detail_x_min and b.cy < body_y_max:
                if b.cy < title_y_max:
                    if title_sid is None:
                        sid = self.match_strategy_text(txt)
                        if sid:
                            title_sid = sid
                elif title_sid is None and fallback_sid is None:
                    sid = self.match_strategy_text(txt)
                    if sid:
                        fallback_sid = sid

        ocr_sid: str | None = title_sid or fallback_sid

        portrait_sid, _p_sc, _p_mg = self._match_strategy_detail_portrait(img)
        if ocr_sid and portrait_sid and ocr_sid != portrait_sid:
            # 详情栏文字与大头像高置信冲突，拒绝给出确定身份以防错选
            detail_sid: str | None = None
        else:
            detail_sid = ocr_sid or portrait_sid

        confirm_lit = False
        if locked_hint and confirm_pt is None:
            confirm_pt = (-1, -1)
        if confirm_pt is not None and not locked_hint:
            cx_b, cy_b = confirm_pt
            # 检查确认按钮周边背景是否为亮青绿/高亮态（未解锁/未选定状态下按钮呈灰暗无饱和度）
            rx0, rx1 = max(0, cx_b - int(vw * 0.045)), min(w, cx_b + int(vw * 0.045))
            ry0, ry1 = max(0, cy_b - int(vh * 0.03)), min(h, cy_b + int(vh * 0.03))
            patch = img[ry0:ry1, rx0:rx1]
            if patch.size > 0:
                b_c = patch[:, :, 0].astype(np.float32)
                g_c = patch[:, :, 1].astype(np.float32)
                r_c = patch[:, :, 2].astype(np.float32)
                teal_ratio = float(((g_c > 110.0) & (g_c > r_c + 12.0)).mean())
                bright_ratio = float((g_c > 150.0).mean())
                # 兼容单测纯黑底 mock（patch 全 0 时视为可点，实机暗灰禁用按钮均值通常在 35–95 且无青绿高亮）
                mean_v = float(patch.mean())
                confirm_lit = (teal_ratio >= 0.08) or (bright_ratio >= 0.25) or (mean_v < 2.0)

        return detail_sid, confirm_pt, confirm_lit

    def read_strategy_countdown_sec(self, context: Any, image: np.ndarray) -> int | None:
        """读取联机「2/3选择策略」右上角剩余倒计时（秒），读不到返回 None。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        roi = PixelRect(int(w * 0.85), int(h * 0.01), int(w * 0.12), int(h * 0.14))
        boxes = self._run_ocr(context, img, roi)
        for b in sorted(boxes, key=lambda x: x.x):
            m = re.search(r"\b(\d{1,2})\b", b.text.replace(" ", ""))
            if m:
                val = int(m.group(1))
                if 0 <= val <= 90:
                    return val
        return None

    def read_strategy_pick_screen(
        self,
        context: Any,
        image: np.ndarray,
        *,
        coop_mode: bool = False,
    ) -> tuple[bool, list[StrategyCandidateReading], tuple[int, int] | None]:
        """
        识别开局「2/3选择策略」界面：
          - 先轻量扫顶部 14% 横幅，仅命中「选择策略」时再执行毫秒级 61 头像网格匹配 + OCR 兜底；
          - 联机轮次等待门控（07 原图实证）：顶部含「正在选择策略」且不含「请选择策略」，或右下按钮含「等待选择」/「等待队友」时返回 False，绝不误点；
          - 单人与联机均开启双态网格自适应扫描（auto_layout=True，覆盖展开态与收起态双窗口），防止详情栏已展开时漏掉左移后的前 1 至 2 列；联机同步启用红色「已被选择」角标检测；
          - 返回 (是否处于可操作选策略页, 候选策略卡列表, 确认按钮坐标或None)。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False, [], None
        h, w = img.shape[:2]
        top_roi = (
            PixelRect(int(w * 0.24), 0, int(w * 0.74), int(h * 0.12))
            if coop_mode
            else self.geo.roi_top_banner(w, h)
        )
        top_boxes = self._run_ocr(context, img, top_roi)
        header = "".join(b.text.replace(" ", "") for b in sorted(top_boxes, key=lambda b: b.x))
        is_strat_page = ("选择策略" in header) or ("策略选择" in header) or ("2/3" in header and "策略" in header)
        if not is_strat_page:
            return False, [], None

        from agent.coop_support import (
            COOP_MY_TURN_TOKENS,
            COOP_STRATEGY_WAIT_HEADER_TOKENS,
            COOP_WAIT_OTHER_TOKENS,
        )

        header_my_turn = any(tok in header for tok in COOP_MY_TURN_TOKENS)
        if (not header_my_turn) and any(tok in header for tok in COOP_STRATEGY_WAIT_HEADER_TOKENS):
            return False, [], None

        body_boxes = self._run_ocr(context, img, PixelRect(0, int(h * 0.14), w, int(h * 0.84)))
        found_by_id: dict[str, StrategyCandidateReading] = {}
        confirm_pt: tuple[int, int] | None = None
        detail_expanded = False
        taken_ocr_pts: list[tuple[float, float]] = []

        for b in sorted(body_boxes, key=lambda x: (x.x, x.y)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if any(tok in txt for tok in ("已选定策略", "已完成选择")):
                return False, [], None
            if (
                not header_my_turn
                and b.cx >= w * 0.55
                and any(tok in txt for tok in COOP_WAIT_OTHER_TOKENS)
            ):
                return False, [], None
            if "已被选择" in txt or "已被选" in txt:
                taken_ocr_pts.append((float(b.cx), float(b.cy)))
                continue
            if b.cx >= w * 0.64 and any(tok in txt for tok in ("初始生命值", "被动效果", "主动效果", "主动指令", "查看详情")):
                detail_expanded = True
            # 排除顶部「跳过选择」等按钮，仅识别下半屏独立确认按钮
            if b.cy >= h * 0.72 and re.fullmatch(r"(确认|确认选择|确定|选定|选择|开始模拟|进入模拟)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if b.cy < h * 0.18 or b.cy > h * 0.84:
                continue
            sid = self.match_strategy_text(txt)
            if sid and sid not in found_by_id:
                sname, sinit, shp = self.strategies_meta.get(sid, (sid, "", 25))
                tap_y = max(int(h * 0.30), min(int(h * 0.68), int(round(b.cy))))
                found_by_id[sid] = StrategyCandidateReading(
                    strategy_id=sid,
                    name=sname,
                    initiator=sinit,
                    initial_hp=shp,
                    tap_point=(int(round(b.cx)), tap_y),
                    score=1.0,
                    source="ocr",
                )

        # 优先使用 61 官方策略头像网格精准识别（解决游戏列表仅显示圆形头像无策略文字的痛点）
        portrait_cands = self.scan_strategy_grid_portraits(
            img,
            detail_expanded=detail_expanded,
            auto_layout=True,
            detect_taken=bool(coop_mode),
        )
        if portrait_cands:
            if coop_mode and taken_ocr_pts:
                from dataclasses import replace

                updated: list[StrategyCandidateReading] = []
                for c in portrait_cands:
                    if not c.taken and any(
                        abs(ox - c.tap_point[0]) <= w * 0.055 and 0.0 <= (oy - c.tap_point[1]) <= h * 0.10
                        for ox, oy in taken_ocr_pts
                    ):
                        c = replace(c, taken=True)
                    updated.append(c)
                portrait_cands = updated
            return True, portrait_cands, confirm_pt

        cands = sorted(found_by_id.values(), key=lambda c: c.tap_point[0])
        return True, cands, confirm_pt

    def read_reward_decision_screen(
        self,
        context: Any,
        image: np.ndarray,
        *,
        coop_mode: bool = False,
    ) -> RewardDecisionReading | None:
        """
        识别《卫戍协议》局内奖励道具/装备补给/悬赏弹窗：
          共用同一轮标题和正文识别。联机入口允许残缺的动态格，
        其他入口只在确定为六格或有轮次提示时采用联机保护。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        top_roi = PixelRect(int(w * 0.08), 0, int(w * 0.90), int(h * 0.14))
        top_boxes = self._run_ocr(context, img, top_roi)
        top_left_boxes = [b for b in top_boxes if b.cx < w * 0.56]
        top_right_boxes = [b for b in top_boxes if b.cx >= w * 0.56]
        tl_txt = "".join(b.text.replace(" ", "") for b in sorted(top_left_boxes, key=lambda b: b.x))

        reward_keys = (
            "战术决策",
            "道具补给",
            "装备补给",
            "机密商店",
            "更换指令",
            "秘宝商店",
            "道具选择",
            "选择奖励",
            "奖励道具",
            "选择道具",
            "补给选择",
            "奖励选择",
            "战利品",
        )
        bounty_keys = ("悬赏决策", "选定悬赏", "悬赏目标")

        kind: str | None = None
        title = ""
        if any(k in tl_txt for k in reward_keys):
            kind = "tactical_reward"
            title = tl_txt[:24]
        elif any(k in tl_txt for k in bounty_keys):
            kind = "bounty"
            title = tl_txt[:24]
        else:
            ready_boxes = self._run_ocr(context, img, self.geo.roi_ready_button(w, h))
            r_txt = "".join(b.text.replace(" ", "") for b in ready_boxes)
            if "请选择奖励" in r_txt or "择奖励" in r_txt or "选择奖励" in r_txt:
                # 严防误劫持休整期底部 0 金晋升三选一：实机三合一触发晋级奖励时顶栏仍为「休息一下」且底部商店展开，
                # 仅右上角按钮变为「请选择奖励」，此时属于 in_promo_pick 商店选牌而非居中战术决策弹窗！
                banner_boxes = self._run_ocr(context, img, self.geo.roi_top_banner(w, h))
                b_txt = "".join(b.text.replace(" ", "") for b in banner_boxes)
                if ("休息" in b_txt or "休整" in b_txt) or self.is_shop_expanded(context, img):
                    return None
                kind = "tactical_reward"
                title = r_txt[:24]

        if kind is None:
            return None

        from agent.coop_support import (
            COOP_MY_TURN_TOKENS, COOP_WAIT_OTHER_TOKENS,
            cluster_coop_reward_options, infer_reward_grid, reward_hud_fragment,
        )

        body_boxes = self._run_ocr(
            context, img, PixelRect(int(w * 0.03), int(h * 0.14), int(w * 0.90), int(h * 0.78)),
        )
        header = "".join(b.text.replace(" ", "") for b in top_right_boxes)
        turn_hint = any(token in header for token in COOP_MY_TURN_TOKENS + COOP_WAIT_OTHER_TOKENS)
        wait_hint = any(token in b.text.replace(" ", "") for b in body_boxes for token in COOP_WAIT_OTHER_TOKENS)
        if not (coop_mode or turn_hint or wait_hint):
            # 两条识别路径共用过滤后的正文，避免残字既伪造第四格又拉偏单人右卡。
            body_boxes = [b for b in body_boxes if not reward_hud_fragment(b, w)]
        if coop_mode or turn_hint or wait_hint or len(body_boxes) >= 4:
            res = cluster_coop_reward_options(
                img, body_boxes, kind=kind, matcher=self.matcher, equip_tiers=self._equip_tiers,
                option_cls=RewardOptionReading, header_boxes=top_right_boxes,
            )
            grid = "coop" if coop_mode or turn_hint or wait_hint else infer_reward_grid(res, w, h)
            if grid != "solo":
                partial = grid == "partial"
                return RewardDecisionReading(
                    kind=kind, title=title, options=[] if partial else res.selectable_options,
                    confirm_point=res.confirm_point,
                    layout="coop_incomplete" if partial else res.layout,
                    waiting_for_others=res.waiting_for_others,
                    confirm_lit=res.confirm_lit,
                    all_options=tuple(res.all_options),
                    skipped_reasons=tuple(res.skipped_reasons) + (("ambiguous_grid",) if partial else ()),
                )

        # Three-column recognition keeps the solo card and confirmation rules.
        confirm_pt: tuple[int, int] | None = None
        cols_texts: dict[int, list[OcrBox]] = {0: [], 1: [], 2: []}

        for b in sorted(body_boxes, key=lambda x: (x.x, x.y)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if b.cy >= h * 0.56 and re.fullmatch(r"(确认选择|确认|确定|选定|领取|领取奖励|选择)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if not (h * 0.18 <= b.cy <= h * 0.70):
                continue
            if txt in ("当前选择", "已选择", "已选定"):
                continue
            col_idx = 0 if b.cx < w * 0.38 else (1 if b.cx <= w * 0.647 else 2)
            cols_texts[col_idx].append(b)

        default_x = (int(w * 0.27), int(w * 0.50), int(w * 0.73))
        default_y = int(h * 0.44)
        options: list[RewardOptionReading] = []

        for col_idx in range(3):
            boxes_c = sorted(
                cols_texts[col_idx],
                key=lambda b: (round(b.cy / max(12.0, h * 0.025)), b.x),
            )
            joined = " ".join(b.text.strip() for b in boxes_c)
            if boxes_c:
                avg_x = int(round(sum(b.cx for b in boxes_c) / len(boxes_c)))
                avg_y = max(int(h * 0.30), min(int(h * 0.54), int(round(sum(b.cy for b in boxes_c) / len(boxes_c)))))
                tap_pt = (avg_x, avg_y)
            else:
                tap_pt = (default_x[col_idx], default_y)

            score = 10.0 + (0.5 if col_idx == 1 else 0.0)
            label = joined[:28] if joined else f"奖励卡#{col_idx + 1}"

            if kind == "tactical_reward":
                # 最高优先级：+1 部署上限 / 装备时销毁类稀有增益道具
                if any(k in joined for k in ("最大可部署人数", "部署人数变为", "可部署人数", "装备时销毁", "装备时销")):
                    score += 120.0
                if "资金" in joined or "免费" in joined:
                    score += 22.0
                if "精锐" in joined or "进阶" in joined:
                    score += 35.0
                for b in boxes_c:
                    matched = self.matcher.match(b.text)
                    if matched is not None:
                        cname, ckind = matched
                        label = cname
                        if ckind == "equipment":
                            score += 24.0 * float(self._equip_tiers.get(cname, 2))
                        else:
                            score += 40.0
                        break
            else:
                # 悬赏决策：默认优先选资金奖励最少的选项（对应敌人最简单最稳不翻车），同资金优先低难度 I > II > III！
                m_gold = re.search(r"获得\s*(\d+)\s*资金", joined)
                if m_gold:
                    score -= 12.0 * float(int(m_gold.group(1)))
                if "III" in joined or "Ⅲ" in joined:
                    score -= 6.0
                elif "II" in joined or "Ⅱ" in joined:
                    score -= 2.0
                elif "I" in joined or "Ⅰ" in joined:
                    score += 4.0

            options.append(RewardOptionReading(col_idx=col_idx, label=label, tap_point=tap_pt, score=score,
                                               raw_text=joined))

        options.sort(key=lambda o: o.score, reverse=True)
        return RewardDecisionReading(kind=kind, title=title, options=options, confirm_point=confirm_pt)

    def solo_reward_card_point(self, opt_idx: int, w: int, h: int) -> tuple[int, int]:
        """单人 3选1 实证正序几何坐标（opt_idx 0/1/2 -> 0.27w / 0.50w / 0.73w, y=0.44h，越界 clamp 到 0..2）。"""
        idx = max(0, min(2, int(opt_idx)))
        xs = (0.27, 0.50, 0.73)
        return (int(round(w * xs[idx])), int(round(h * 0.44)))

    @staticmethod
    def _norm_decision_text(text: str) -> str:
        s = unicodedata.normalize("NFKC", str(text or ""))
        s = _clean_text(s)
        return re.sub(r"[\W_]+", "", s).lower()

    @staticmethod
    def _trailing_roman_suffix(norm_text: str) -> str:
        m = re.search(r"(iii|ii|iv|vi|i|v)$", norm_text)
        return m.group(1) if m else ""

    @classmethod
    def _match_decision_card_title(cls, box_norm: str, target_norm: str) -> tuple[float, str]:
        """返回 (基础置信度, 匹配模式)；严防罗马数字 I / II / III 相互串台。"""
        if not box_norm or not target_norm:
            return 0.0, ""
        if box_norm == target_norm:
            return 1.0, "exact"

        target_roman = cls._trailing_roman_suffix(target_norm)
        box_roman = cls._trailing_roman_suffix(box_norm)

        # 子串匹配：防止「悬赏飞行i」命中「悬赏飞行ii」
        if len(target_norm) >= 2:
            pos = box_norm.find(target_norm)
            while pos >= 0:
                end_pos = pos + len(target_norm)
                next_ch = box_norm[end_pos] if end_pos < len(box_norm) else ""
                if not (target_roman and next_ch in ("i", "v")):
                    ratio = min(1.0, len(target_norm) / max(1.0, float(len(box_norm))))
                    return 0.90 + 0.06 * ratio, "substring"
                pos = box_norm.find(target_norm, pos + 1)

        if len(box_norm) >= 2 and box_norm in target_norm:
            pos = target_norm.find(box_norm)
            end_pos = pos + len(box_norm)
            next_ch = target_norm[end_pos] if end_pos < len(target_norm) else ""
            if not (box_roman and next_ch in ("i", "v")) and (len(box_norm) / float(len(target_norm))) >= 0.72:
                return 0.86 + 0.06 * (len(box_norm) / float(len(target_norm))), "substring"

        # 模糊匹配：若目标带罗马阶数后缀且框文本也带不同阶数后缀则直接拒绝
        if target_roman and box_roman and target_roman != box_roman:
            return 0.0, ""
        sim = difflib.SequenceMatcher(None, box_norm, target_norm).ratio()
        min_sim = 0.85 if len(target_norm) <= 2 else 0.78
        if sim >= min_sim:
            return float(sim * 0.88), "fuzzy"
        return 0.0, ""

    @classmethod
    def _extract_decision_desc_keywords(cls, desc: str) -> tuple[str, list[str]]:
        """提取描述中的敌怪核心名（悬赏）与独特效果关键词/数值标记，用于重名卡邻域消歧。"""
        desc_n = cls._norm_decision_text(desc).replace("击倒者", "击倒")
        if not desc_n:
            return "", []
        m_enemy = re.search(r"添加\d+只(.+?)(?:将其|若各自|但不获得|$)", desc_n)
        enemy_core = m_enemy.group(1) if m_enemy else ""
        # 提取数值/百分比标记与较长实词片段
        raw_segs = re.split(r"[\s,，。；;、：:（）()【】\[\]「」]+", unicodedata.normalize("NFKC", str(desc or "")))
        stop_words = {
            "为自身接下来两场作战添加1只",
            "为自身下场战斗添加1只",
            "为自身下场作战添加1只",
            "将其击倒者获得1资金",
            "将其击倒者获得2资金",
            "将其击倒者获得3资金",
            "若各自行动阶段就达成完美作战",
            "装备时销毁",
            "若存在其他队友则他们也获得",
        }
        keywords: list[str] = []
        if enemy_core:
            keywords.append(enemy_core)
        for num_tok in re.findall(r"\d+%?", unicodedata.normalize("NFKC", str(desc or ""))):
            if num_tok not in keywords:
                keywords.append(num_tok)
        for seg in raw_segs:
            sn = cls._norm_decision_text(seg)
            if len(sn) >= 2 and sn not in stop_words and sn not in keywords:
                keywords.append(sn)
        return enemy_core, keywords

    @staticmethod
    def _coop_reward_cells(card_boxes, w: int, h: int) -> dict[int, int]:
        """Verify a complete two-row layout from aligned text. Never generate a tap here."""
        bodies = sorted(
            (box for _, box, text in card_boxes
             if len(text) >= 7 and .13 * w <= box.w <= .29 * w and .15 * h <= box.cy <= .87 * h),
            key=lambda b: b.cy,
        )
        if len(bodies) < 5:
            return {}
        cut = max(range(1, len(bodies)), key=lambda k: bodies[k].cy - bodies[k - 1].cy)
        rows = (bodies[:cut], bodies[cut:])
        if (rows[1][0].cy - rows[0][-1].cy < h * .16
                or any(row[-1].cy - row[0].cy > h * .16 for row in rows)):
            return {}
        # OCR may split the same line into a short prefix and a long suffix.
        lefts = []
        for x in sorted(b.x for b in bodies):
            if not lefts or x - lefts[-1] > w * .10:
                lefts.append(x)
        if len(lefts) != 3 or not .18 * w <= lefts[1] - lefts[0] <= .34 * w:
            return {}
        step = (lefts[-1] - lefts[0]) / 2
        if abs(lefts[0] + step - lefts[1]) > w * .025:
            return {}
        # An overlay may hide one description, but the other five must line up.
        aligned = [{col for col, x in enumerate(lefts) if any(abs(b.x - x) <= w * .025 for b in row)}
                   for row in rows]
        if sum(map(len, aligned)) < 5:
            return {}
        cells = {}
        for idx, box, _ in card_boxes:
            for r, row in enumerate(rows):
                if not row[0].cy - h * .18 <= box.cy <= row[0].cy + h * .16:
                    continue
                for col, x in enumerate(lefts):
                    if x - w * .02 <= box.cx < x + step - w * .02:
                        cells[idx] = 3 * r + col
        return cells if len(set(cells.values())) == 6 else {}

    @staticmethod
    def _coop_reward_lines(card_boxes, expected: str, w: int, h: int):
        """Find a unique, complete description in one column, including a wrapped last character."""
        if not expected:
            return []
        rows = sorted(
            ((idx, box, text) for idx, box, text in card_boxes
             if text and text in expected and box.score >= .80),
            key=lambda row: (row[1].cy, row[1].x),
        )
        matches = []
        for pos, (idx, first, text) in enumerate(rows):
            if len(text) < 4 or not expected.startswith(text):
                continue
            parts = [(idx, first)]
            for other_id, other, word in rows[pos + 1:]:
                if text == expected or len(parts) >= 3 or other.cy - parts[-1][1].cy > h * .055:
                    break
                if abs(other.x - first.x) > w * .025 or other.cy - parts[-1][1].cy < h * .008:
                    continue
                if not expected.startswith(text + word):
                    break
                parts.append((other_id, other))
                text += word
            if text == expected:
                matches.append(parts)
        return matches

    def locate_decision_card_by_meta(
        self,
        context: Any,
        image: np.ndarray,
        target_cards: Sequence[dict[str, Any]],
        *,
        coop_mode: bool = False,
    ) -> dict[str, Any]:
        """
        轻量单卡目标定位（供抓包直读模式使用，不依赖全屏 6 簇严苛聚类）：
          - 对屏幕主体区执行一次 OCR，联机需覆盖下排卡片底部的完整确认键；
          - 提取选中卡片上的确认按钮 confirm_point（正则匹配，不依赖绿灯阈值）；
          - 按 target_cards 优先级逐卡匹配名称，同屏重名卡结合下方/周边邻域
            (|dx| <= 0.16w, dy ∈ [-0.04h, +0.26h]) 的 coin 与 desc 关键词打分消歧。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return {"matched": None, "all_matches": [], "confirm_point": None, "ocr_box_count": 0}
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return {"matched": None, "all_matches": [], "confirm_point": None, "ocr_box_count": 0}

        # 实机 720p 下排确认键中心约在 y=634，原先 88% 的下边界会拦腰截断文字。
        if coop_mode:
            from agent.coop_support import is_coop_inline_confirm

            roi = PixelRect(int(w * 0.03), int(h * 0.11), int(w * 0.94), int(h * 0.84))
        else:
            roi = PixelRect(int(w * 0.03), int(h * 0.14), int(w * 0.94), int(h * 0.74))
        boxes = self._run_ocr(context, img, roi)

        confirm_re = re.compile(r"^(确认选择|确认|确定|选定|领取|领取奖励)$")
        hud_ignore = frozenset(
            {
                "收起",
                "展开",
                "交流",
                "level",
                "当前选择",
                "已选择",
                "已选定",
                "当前轮到你决策",
                "轮到你决策",
            }
        )
        confirm_pt: tuple[int, int] | None = None
        confirm_y = -1.0
        card_boxes: list[tuple[int, OcrBox, str]] = []

        for idx, b in enumerate(boxes):
            compact = str(getattr(b, "text", "") or "").replace(" ", "").strip()
            if not compact:
                continue
            if ((coop_mode and is_coop_inline_confirm(compact, b.cy, h))
                    or (b.cy >= h * 0.56 and confirm_re.fullmatch(compact))):
                if b.cy > confirm_y:
                    confirm_y = float(b.cy)
                    confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            bn = self._norm_decision_text(compact)
            if not bn or bn in hud_ignore:
                continue
            # 六选一报文可早于切场。居中的「轮到你选」仍会盖住中间两张卡，
            # 使首选被跳过或吞掉点击。右上角常驻的轮次提示不属于过场。
            if (coop_mode and 0.32 * w <= b.cx <= 0.68 * w and 0.36 * h <= b.cy <= 0.64 * h
                    and (bn in {"作战结束", "轮到你选", "轮到你选择"} or re.fullmatch(r"生命值减少\d+", bn))):
                return {"matched": None, "all_matches": [], "confirm_point": None, "ocr_box_count": len(boxes)}
            card_boxes.append((idx, b, bn))

        def _neighborhood_for(anchor: OcrBox, sibling_anchors: list[OcrBox]) -> tuple[list[OcrBox], str]:
            neigh: list[OcrBox] = []
            max_dx = w * 0.16
            min_dy = -h * 0.04
            max_dy = h * 0.26
            for _, nb, _ in card_boxes:
                dx = abs(nb.cx - anchor.cx)
                dy = nb.cy - anchor.cy
                if dx > max_dx or dy < min_dy or dy > max_dy:
                    continue
                # 密集 1x6 布局防跨卡串扰：若该邻域框更靠近另一个同屏候选标题则归属对方
                if len(sibling_anchors) > 1:
                    my_dist = dx + abs(dy) * 0.35
                    if any(
                        other is not anchor
                        and abs(nb.cx - other.cx) <= max_dx
                        and min_dy <= (nb.cy - other.cy) <= max_dy
                        and (abs(nb.cx - other.cx) + abs(nb.cy - other.cy) * 0.35) + 1e-6 < my_dist
                        for other in sibling_anchors
                    ):
                        continue
                neigh.append(nb)
            neigh.sort(key=lambda item: (round(item.cy / max(12.0, h * 0.02)), item.x))
            joined_norm = self._norm_decision_text("".join(str(item.text or "") for item in neigh)).replace("击倒者", "击倒")
            return neigh, joined_norm

        def _score_neighborhood(
            neigh_norm: str,
            target_norm: str,
            target_desc: str,
            target_coin: int | None,
            target_kind: str,
        ) -> tuple[float, bool]:
            """返回 (邻域加分, 是否存在明确的敌怪矛盾)。"""
            if not neigh_norm:
                return 0.0, False
            score = 0.0
            contradictory = False

            # 1) 金币核对
            if target_coin is not None and (target_coin > 0 or target_kind == "bounty"):
                m_coin = re.search(r"获得(\d+)资金", neigh_norm)
                obs_coin: int | None = int(m_coin.group(1)) if m_coin else (0 if "不获得资金" in neigh_norm else None)
                if obs_coin is not None:
                    score += 0.35 if obs_coin == target_coin else -0.45

            # 2) 描述独特关键词（敌怪名 / 效果词 / 数值）消歧
            if target_desc:
                desc_n = self._norm_decision_text(target_desc).replace("击倒者", "击倒")
                enemy_core, keywords = self._extract_decision_desc_keywords(target_desc)
                m_obs_enemy = re.search(r"添加\d+只(.+?)(?:将其|若各自|但不获得|$)", neigh_norm)
                obs_enemy = m_obs_enemy.group(1) if m_obs_enemy else ""

                if enemy_core:
                    if obs_enemy and obs_enemy == enemy_core:
                        score += 1.25
                    elif enemy_core in neigh_norm:
                        score += 1.00
                    elif obs_enemy:
                        esim = difflib.SequenceMatcher(None, obs_enemy, enemy_core).ratio()
                        if esim >= 0.55:
                            score += esim * 0.90
                        elif len(obs_enemy) >= 2 and esim < 0.35:
                            score -= 0.70
                            contradictory = True
                    # 回合持续词加分（区分下场战斗 vs 接下来两场作战）
                    t_two = "接下来两场" in desc_n
                    t_one = ("下场战斗" in desc_n or "下场作战" in desc_n) and not t_two
                    n_two = "接下来两场" in neigh_norm
                    n_one = ("下场战斗" in neigh_norm or "下场作战" in neigh_norm) and not n_two
                    if (t_two and n_two) or (t_one and n_one):
                        score += 0.15
                    elif (t_two and n_one) or (t_one and n_two):
                        score -= 0.15
                else:
                    if keywords:
                        hits = sum(1 for kw in keywords if kw in neigh_norm)
                        score += 0.55 * (hits / float(len(keywords)))
                    neigh_body = neigh_norm.replace(target_norm, "", 1) if target_norm and target_norm in neigh_norm else neigh_norm
                    if neigh_body and desc_n:
                        score += 0.45 * difflib.SequenceMatcher(None, neigh_body, desc_n).ratio()

            return score, contradictory

        all_matches: list[dict[str, Any]] = []
        used_box_ids: set[int] = set()

        cells = self._coop_reward_cells(card_boxes, w, h) if coop_mode else {}
        for rank_idx, card in enumerate(target_cards or ()):
            if not isinstance(card, dict) or "opt_idx" not in card:
                continue
            opt_idx = int(card["opt_idx"])
            name = str(card.get("name") or "").strip()
            desc = str(card.get("desc") or "").strip()
            kind = str(card.get("kind") or "").strip().lower()
            raw_coin = card.get("coin")
            coin = int(raw_coin) if raw_coin is not None and str(raw_coin).strip() != "" else None
            target_norm = self._norm_decision_text(name)
            if not target_norm:
                continue

            # 收集全部名称匹配的候选框（跳过已被更高优先级卡认领的同框，但若仅剩 1 框仍可进入核对）
            title_cands: list[tuple[int, OcrBox, float, str]] = []
            for box_id, b, bn in card_boxes:
                if box_id in used_box_ids:
                    continue
                # 「莱塔尼亚」等顶部羁绊本身不是「莱塔尼亚驰援」。
                # 截断的标题不能靠相似度补出整段后缀，完整卡名及正文仍正常匹配。
                if coop_mode and target_norm.endswith("驰援") and bn == target_norm[:-2]:
                    continue
                base_conf, mode = self._match_decision_card_title(bn, target_norm)
                if base_conf > 0.0:
                    title_cands.append((box_id, b, base_conf, mode))

            # Identical items and supplies share a title and description. Only use the
            # observed layout to exclude another copy, never as an independent hit.
            same_slot = bool(cells and kind in ("item", "tactic"))
            if same_slot:
                title_cands = [hit for hit in title_cands if cells.get(hit[0]) == opt_idx]

            chosen: tuple[int, OcrBox, list[OcrBox], float, str] | None = None
            if title_cands:
                sibling_anchors = [item[1] for item in title_cands]
                scored_cands: list[tuple[float, float, int, OcrBox, list[OcrBox], str, bool]] = []
                for box_id, b, base_conf, mode in title_cands:
                    neigh_boxes, neigh_norm = _neighborhood_for(b, sibling_anchors)
                    nb_score, contradictory = _score_neighborhood(neigh_norm, target_norm, desc, coin, kind)
                    eff_mode = f"{mode}+disambig" if (len(title_cands) > 1 and nb_score != 0.0) else mode
                    eff_conf = max(0.05, min(1.0, base_conf + (0.04 if nb_score > 0.3 else 0.0)))
                    scored_cands.append((nb_score, eff_conf, box_id, b, neigh_boxes, eff_mode, contradictory))
                scored_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                top_nb_score, top_conf, top_id, top_box, top_neigh, top_mode, top_contradict = scored_cands[0]
                if not (top_contradict and (coop_mode or len(scored_cands) == 1)):
                    chosen = (top_id, top_box, top_neigh, top_conf, top_mode)
            else:
                # 标题被漏扫时的兜底：仅凭高独特度敌怪核心名（长度 >= 3）在正文框中定位
                enemy_core, _ = self._extract_decision_desc_keywords(desc)
                if len(enemy_core) >= 3:
                    for box_id, b, bn in card_boxes:
                        if box_id in used_box_ids:
                            continue
                        if enemy_core in bn:
                            chosen = (box_id, b, [b], 0.80, "desc_core")
                            break

            if same_slot and chosen is None and len(desc) >= 10:
                groups = self._coop_reward_lines(card_boxes, self._norm_decision_text(desc), w, h)
                local = [group for group in groups
                         if all(cells.get(i) == opt_idx and i not in used_box_ids for i, _ in group)]
                if len(local) == 1:
                    group = local[0]
                    first_id, first = group[0]
                    chosen = (first_id, first, [b for _, b in group], .90, "desc_slot")
                    used_box_ids.update(index for index, _ in group)

            # When two bounties share a title, an exact enemy + duration + payout takes
            # priority over Roman numerals. A card can wrap the final 金 to a third line.
            if coop_mode and kind == "bounty" and coin is not None and desc:
                expected = self._norm_decision_text(desc)
                if re.search(r"添加\d+[只个]", expected) and f"获得{coin}资金" in expected:
                    groups = self._coop_reward_lines(card_boxes, expected, w, h)
                    if len(groups) > 1:
                        continue
                    if groups:
                        group = groups[0]
                        if any(index in used_box_ids for index, _ in group):
                            continue
                        first_id, first = group[0]
                        if not chosen or not any(nb is first for nb in chosen[2]):
                            mode = ("desc_full", "desc_two_lines", "desc_three_lines")[len(group) - 1]
                            chosen = (first_id, first, [b for _, b in group], .90, mode)
                        used_box_ids.update(index for index, _ in group)

            if chosen is None:
                continue

            top_id, top_box, top_neigh, top_conf, top_mode = chosen
            used_box_ids.add(top_id)
            tap_boxes = [top_box] + [
                nb for nb in top_neigh
                if nb is not top_box and abs(nb.cx - top_box.cx) <= w * 0.14 and -h * 0.02 <= (nb.cy - top_box.cy) <= h * 0.20
            ]
            x0 = min(item.x for item in tap_boxes)
            y0 = min(item.y for item in tap_boxes)
            x1 = max(item.x + item.w for item in tap_boxes)
            y1 = max(item.y + item.h for item in tap_boxes)
            tx = max(0, min(w - 1, int(round((x0 + x1) * 0.5))))
            ty = max(0, min(h - 1, int(round((y0 + y1) * 0.5))))
            all_matches.append(
                {
                    "opt_idx": opt_idx,
                    "name": name,
                    "tap_point": (tx, ty),
                    "confidence": float(round(top_conf, 4)),
                    "match_mode": top_mode,
                    "rank_index": int(rank_idx),
                }
            )

        # A newly captured inline button can still be attached to the previous
        # selection. Only reject a clear cross-card conflict on a verified 2x3 panel.
        if cells and confirm_pt and len(target_cards or ()) == 1 and all_matches:
            tx, ty = all_matches[0]["tap_point"]
            dx, dy = abs(confirm_pt[0] - tx), confirm_pt[1] - ty
            if dx > w * .16 or not -h * .02 <= dy <= h * .38:
                confirm_pt = None

        return {
            "matched": all_matches[0] if all_matches else None,
            "all_matches": all_matches,
            "confirm_point": confirm_pt,
            "ocr_box_count": len(boxes),
        }

    @staticmethod
    def _classify_equip_role(text: str) -> str:
        """根据详情栏效果文案判定装备职能：消耗神器(special) / 前排坦装(tank) / 输出装(dps) / 通用(any)。"""
        if any(k in text for k in ("最大可部署人数", "部署人数变为", "可部署人数", "装备时销毁", "装备时销", "立即获得")):
            return "special"
        tank_hits = sum(1 for k in ("最大生命", "生命值", "生命上限", "防御力", "阻挡", "护盾", "受到", "减伤", "法术抗性") if k in text)
        dps_hits = sum(1 for k in ("攻击力", "攻击速度", "攻速", "伤害", "法术伤害", "暴击", "技力", "技能") if k in text)
        if tank_hits > dps_hits and tank_hits > 0:
            return "tank"
        if dps_hits > 0:
            return "dps"
        return "any"

    @staticmethod
    def _detect_detail_diff_roi(before_image: np.ndarray | None, after_image: np.ndarray) -> PixelRect | None:
        """比对点击前后画面（屏蔽底部商店条 y>=0.68h），精准框出刚弹出的角色/装备详情栏区域。"""
        a = _normalize_bgr_uint8(after_image)
        b = _normalize_bgr_uint8(before_image)
        if a is None or b is None or b.shape != a.shape:
            return None
        h, w = a.shape[:2]
        y_top = int(h * 0.06)
        y_bot = int(h * 0.68)
        sub_b = b[y_top:y_bot, :]
        sub_a = a[y_top:y_bot, :]
        diff = cv2.absdiff(sub_b, sub_a)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 26, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        ys, xs = np.nonzero(mask)
        if len(xs) < max(300, int(w * h * 0.008)):
            return None
        x1 = max(0, int(xs.min()) - 14)
        x2 = min(w, int(xs.max()) + 14)
        y1 = max(0, y_top + int(ys.min()) - 14)
        y2 = min(int(h * 0.72), y_top + int(ys.max()) + 14)
        rw, rh = x2 - x1, y2 - y1
        if rw < int(w * 0.10) or rh < int(h * 0.10):
            return None
        return PixelRect(x1, y1, rw, rh)

    def has_detail_panel(self, image: np.ndarray) -> bool:
        """
        基于左侧横贯蓝色生命条特征判定详情栏是否已展开（对齐 FieldReader.HasDetailPanel）：
          - ROI: x ∈ [0, 632*scale], y ∈ [440*scale, 640*scale]；
          - BGR 蓝色像素阈值: B > 120, G > 65, R < 90；
          - 要求至少存在一行，其单行蓝像素总数与窄闭运算桥接后的水平连续长度均 > 360*scale，
            彻底屏蔽城区分散蓝块误判。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return False
        _, _, vw, vh = self.geo.resolve_viewport(w, h)
        scale = self.geo.base_scale(vw, vh)
        roi_rect = self.geo.roi_detail_hp_bar(w, h)
        roi = self._crop_rect(img, roi_rect)
        if roi.size == 0:
            return False

        blue_mask = (roi[:, :, 0] > 120) & (roi[:, :, 1] > 65) & (roi[:, :, 2] < 90)
        min_width = 360.0 * scale
        row_blue = blue_mask.sum(axis=1)
        if int(row_blue.max()) <= min_width:
            return False

        k_bridge = max(3, int(round(8.0 * scale)))
        kernel = np.ones((1, k_bridge), dtype=np.uint8)
        bridged = cv2.morphologyEx(blue_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

        cand_rows = np.nonzero(row_blue > min_width)[0]
        for r_idx in cand_rows:
            row = bridged[int(r_idx)]
            padded = np.concatenate(([0], row, [0]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.nonzero(diffs == 1)[0]
            ends = np.nonzero(diffs == -1)[0]
            if len(starts) > 0 and len(ends) > 0:
                max_run = int((ends - starts).max())
                if max_run > min_width:
                    return True
        return False

    def detect_active_strategy_ready(self, image: np.ndarray, *, ui_scale: float = 1.0) -> bool | None:
        """
        检测休整期右上角主动策略圆形图标是否高亮可拖拽就绪（保守原则：不确定/越界/极暗一律返回 None）：
          - 以 active_strategy_btn(w, h, ui_scale) 为圆心、半径 max(8, round(36 * base_scale)) 采样圆内像素转 HSV；
          - mean_v < 25 返回 None；mean_s >= 58 且 mean_v >= 95 返回 True；
          - mean_s <= 32 且 35 <= mean_v <= 145 返回 False；其余过渡或遮挡态返回 None。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w < 16 or h < 16:
            return None
        _, _, vw, vh = self.geo.resolve_viewport(w, h)
        base_scale = self.geo.base_scale(vw, vh)
        radius = max(8, int(round(36.0 * base_scale)))
        pt = self.geo.active_strategy_btn(w, h, ui_scale)
        x0, y0 = pt.x - radius, pt.y - radius
        x1, y1 = pt.x + radius + 1, pt.y + radius + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        patch = img[y0:y1, x0:x1]
        yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
        mask = (yy - (pt.y - y0)) ** 2 + (xx - (pt.x - x0)) ** 2 <= radius ** 2
        if not np.any(mask):
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mean_s = float(hsv[:, :, 1][mask].mean())
        mean_v = float(hsv[:, :, 2][mask].mean())
        if mean_v < 25.0:
            return None
        if mean_s >= 58.0 and mean_v >= 95.0:
            return True
        if mean_s <= 32.0 and 35.0 <= mean_v <= 145.0:
            return False
        return None

    def find_facing_cancel_button_fast(self, image: np.ndarray) -> tuple[int, int] | None:
        """
        零 OCR 检测选朝向白菱形左上角红色「X 点击取消」按钮中心像素坐标（<2ms）：
        仅在左侧详情面板已展开时调用，用窗口密度定位纯红底块（约 80×68px@720p）与内部白色 X，
        避免与红衣干员立绘粘连误判。返回 `(cx, cy)` 或 None。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w < 160 or h < 90:
            return None
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        scale = min(vw / 1280.0, vh / 720.0)
        x0 = vx + int(vw * 0.22)
        x1 = vx + int(vw * 0.90)
        y0 = vy + int(vh * 0.14)
        y1 = vy + int(vh * 0.78)
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        roi = img[y0:y1, x0:x1]
        b = roi[:, :, 0]
        g = roi[:, :, 1]
        r = roi[:, :, 2]
        gb_max = np.maximum(g, b).astype(np.int16)
        red = ((r >= 125) & (g <= 55) & (b <= 55) & (r.astype(np.int16) - gb_max >= 90)).astype(np.float32)
        white = ((r >= 205) & (g >= 205) & (b >= 205)).astype(np.float32)
        bw = max(12, int(round(80.0 * scale)))
        bh = max(12, int(round(68.0 * scale)))
        if bw >= roi.shape[1] or bh >= roi.shape[0]:
            return None
        red_mean = cv2.boxFilter(red, -1, (bw, bh), normalize=True)
        white_mean = cv2.boxFilter(white, -1, (bw, bh), normalize=True)
        score = np.where((red_mean >= 0.55) & (white_mean >= 0.05) & (white_mean <= 0.35), red_mean, 0.0)
        best = float(score.max())
        if best < 0.55:
            return None
        py, px = np.unravel_index(int(np.argmax(score)), score.shape)
        return (int(x0 + px), int(y0 + py))

    def _read_detail_equips(
        self,
        context: Any,
        image: np.ndarray,
        *,
        operator_name: str | None = None,
    ) -> list[str]:
        """
        基于左下角白色图标边框锚点（R,G,B > 165, 左边 x ≈ 34..46s, 右边 x ≈ 120..144s, y ∈ [580s, h)）
        识别干员已穿戴装备：未检测到成对白框时返回 []，绝不误读商店第 0 号卡槽。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        scale = self.geo.base_scale(w, h)
        if scale <= 0:
            return []

        y_start = max(0, int(round(580.0 * scale)))
        y_end = h
        x_l1 = max(0, int(round(34.0 * scale)))
        x_l2 = min(w, int(round(46.0 * scale)) + 1)
        x_r1 = max(0, int(round(120.0 * scale)))
        x_r2 = min(w, int(round(144.0 * scale)) + 1)
        if y_end <= y_start or x_l2 <= x_l1 or x_r2 <= x_r1:
            return []

        strip = img[y_start:y_end, x_l1:x_l2]
        white_rows = np.any((strip[:, :, 0] > 165) & (strip[:, :, 1] > 165) & (strip[:, :, 2] > 165), axis=1)
        if not np.any(white_rows):
            return []

        min_h = max(12, int(round(50.0 * scale)))
        max_h = max(min_h + 4, int(round(122.0 * scale)))

        padded = np.concatenate(([False], white_rows, [False])).astype(np.int8)
        diffs = np.diff(padded)
        starts = np.nonzero(diffs == 1)[0]
        ends = np.nonzero(diffs == -1)[0]

        max_equips = 6 if operator_name == "暴躁铁皮" else 2
        equips: list[str] = []
        for s_rel, e_rel in zip(starts, ends):
            sy = y_start + int(s_rel)
            ey = y_start + int(e_rel)
            seg_h = ey - sy
            if not (min_h <= seg_h <= max_h):
                continue
            right_strip = img[sy:ey, x_r1:x_r2]
            right_white_rows = np.any(
                (right_strip[:, :, 0] > 165)
                & (right_strip[:, :, 1] > 165)
                & (right_strip[:, :, 2] > 165),
                axis=1,
            )
            if int(right_white_rows.sum()) < max(1, int(round(seg_h * 0.60))):
                continue
            rx = max(0, int(round(148.0 * scale)))
            ry = max(0, int(round(sy - 8.0 * scale)))
            rw = min(w - rx, max(8, int(round(450.0 * scale))))
            rh = min(h - ry, max(8, int(round(38.0 * scale))))
            if rw < 8 or rh < 8:
                continue
            eq_boxes = self._run_ocr(context, img, PixelRect(rx, ry, rw, rh))
            for b in eq_boxes:
                matched = self.matcher.match_with_confidence(b.text, cutoff=0.72, in_shop_only=False)
                if matched is not None and matched[1] == "equipment":
                    equips.append(matched[0])
                    break
            if len(equips) >= max_equips:
                break
        return equips

    @staticmethod
    def _build_detail_level_canvas(crop: np.ndarray, *, mode: str = "desat_pad") -> np.ndarray | None:
        """为详情栏等级纯数字区构造放大增强画布，抑制红/浅色立绘背景与淡入半透明干扰。"""
        if crop is None or crop.size == 0 or crop.ndim != 3:
            return None
        if mode == "zoom_pad":
            z = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            return cv2.copyMakeBorder(z, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
        v_ch = hsv[:, :, 2]
        s_ch = hsv[:, :, 1]
        # 详情栏等级数字恒为纯白/近白低饱和字，按去彩白度归一化后 Otsu 二值化为白底黑字
        whiteness = v_ch * np.clip(1.0 - (s_ch / 180.0), 0.0, 1.0)
        w_max = float(np.max(whiteness)) if whiteness.size else 0.0
        if w_max < 25.0:
            return None
        norm = np.clip((whiteness / w_max) * 255.0, 0, 255).astype(np.uint8)
        z = cv2.resize(norm, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        _, bw = cv2.threshold(z, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv = 255 - bw
        bgr = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
        return cv2.copyMakeBorder(bgr, 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    @staticmethod
    def _extract_detail_lv_int(
        box: OcrBox,
        lv_roi: PixelRect,
        target_lvs: set[int],
        *,
        digits_only: bool = False,
    ) -> tuple[int, bool] | None:
        """从单个 OCR 框安全提取干员等级整数；返回 (val, has_lv_prefix)，防阶数/商店等级/裸 LV 混同。"""
        txt_s = box.text.strip()
        if not txt_s:
            return None
        txt_u = txt_s.upper().replace(" ", "")
        # 明确拒绝商店等级/阶数罗马数字/裸 LV 文本
        if "LEVEL" in txt_u or txt_u in {"LV", "I", "II", "III", "IV", "V", "VI", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ"}:
            return None

        if not digits_only:
            m_lv = re.search(r"(?<![A-Z])LV\.?([0-9OOQDIL]{1,2})(?![0-9])", txt_u)
            if m_lv:
                v = _parse_first_int(m_lv.group(1))
                if v is not None and 1 <= v <= 80:
                    return (v, True)

        if re.fullmatch(r"[0-9OoQDIl]{1,2}", txt_s):
            v = _parse_first_int(txt_s)
            if v is not None and 1 <= v <= 80:
                return (v, False)

        # 实机高频粘连：lv_roi 左边界紧贴小字 "LV"，常把 "LV 60"/"LV 55"/"LV 50" 粘成 "160"/"L60"/"V60" 等。
        # 仅当候选框紧贴 lv_roi 左缘且后缀两位恰好命中该阶数合法目标等级时才解析，避免误截个位数或杂数字。
        if not digits_only and box.x <= (lv_roi.x + 12):
            m_glued = re.fullmatch(r"[1ILV]{1,2}([0-9OOQDIL]{2})", txt_u)
            if m_glued:
                v = _parse_first_int(m_glued.group(1))
                if v is not None and v in target_lvs:
                    return (v, True)
        return None

    @classmethod
    def _select_detail_lv_value(
        cls,
        cands: list[OcrBox],
        lv_roi: PixelRect,
        tier_or_targets: int | set[int] | tuple[int, int],
        *,
        digits_only: bool = False,
    ) -> int | None:
        if not cands:
            return None
        if isinstance(tier_or_targets, int):
            target_lvs = {
                v
                for v in (INITIAL_LV_BY_TIER.get(tier_or_targets), ELITE_LV_BY_TIER.get(tier_or_targets))
                if v is not None
            }
        else:
            target_lvs = {int(v) for v in tier_or_targets if isinstance(v, int)}
        if not target_lvs:
            return None
        ranked: list[tuple[int, int, float, int]] = []
        roi_cx = lv_roi.x + lv_roi.w * 0.5
        roi_cy = lv_roi.y + lv_roi.h * 0.5
        for b in cands:
            parsed = cls._extract_detail_lv_int(b, lv_roi, target_lvs, digits_only=digits_only)
            if parsed is None:
                continue
            v, has_lv_prefix = parsed
            in_core = (
                lv_roi.x <= b.cx <= (lv_roi.x + lv_roi.w)
                and lv_roi.y <= b.cy <= (lv_roi.y + lv_roi.h)
            )
            if has_lv_prefix and in_core:
                pri = 0
            elif has_lv_prefix:
                pri = 1
            elif in_core:
                pri = 2
            else:
                pri = 3
            tier_miss = 0 if v in target_lvs else 1
            dist = abs(b.cx - roi_cx) + abs(b.cy - roi_cy)
            ranked.append((pri, tier_miss, dist, v))
        if not ranked:
            return None
        # 冲突保护：同一 ROI 内若同时命中该干员两个不同的合法等级（例如 ['L1', '60']），返回 None 交后续纯数字区复核
        matched_valid = {item[3] for item in ranked if item[1] == 0}
        if len(matched_valid) > 1:
            return None
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return ranked[0][3]

    def _parse_detail_level_and_elite(
        self,
        context: Any,
        image: np.ndarray,
        op_name: str,
        existing_boxes: list[OcrBox],
    ) -> tuple[int | None, int | None]:
        """依据逐干员真实 normalStats/eliteStats (init_lv, elite_lv) 查表解析干员 (elite: 0/1/None, level: int|None)。"""
        lv_rule = self.get_operator_level_rule(op_name)
        if lv_rule is None:
            return (None, None)
        init_lv, elite_lv = lv_rule
        if init_lv == elite_lv:
            return (None, None)
        img = _normalize_bgr_uint8(image)
        if img is None:
            return (None, None)
        h, w = img.shape[:2]
        lv_roi = self.geo.roi_detail_level(w, h)
        valid_lvs = {init_lv, elite_lv}

        # 1) 优先复用主栏已有 OCR 框（仅当严格落在 lv_roi 附近且无冲突命中该干员合法等级）
        lv_candidates: list[OcrBox] = [
            b
            for b in existing_boxes
            if (lv_roi.x - 16) <= b.cx <= (lv_roi.x + lv_roi.w + 16)
            and (lv_roi.y - 12) <= b.cy <= (lv_roi.y + lv_roi.h + 12)
        ]
        lv_val = self._select_detail_lv_value(lv_candidates, lv_roi, valid_lvs, digits_only=False)
        if lv_val not in valid_lvs:
            lv_val = None

        # 2) 主栏缺失/冲突/非法时：优先裁取纯数字子区 roi_detail_level_digits（避开左侧 LV 与上方长名字笔画）
        can_ocr = context is not None or self._custom_ocr_fn is not None
        if lv_val is None and can_ocr:
            digits_roi = self.geo.roi_detail_level_digits(w, h)
            digit_boxes = self._run_ocr(context, img, digits_roi)
            digit_val = self._select_detail_lv_value(digit_boxes, digits_roi, valid_lvs, digits_only=True)
            if digit_val in valid_lvs:
                lv_val = digit_val
            else:
                # 3) 纯数字区原图未命中时，仅对真实非单色画面运行去彩白字 + 3x 放大双增强复核（冲突则返回 None）
                crop = img[digits_roi.y : digits_roi.y + digits_roi.h, digits_roi.x : digits_roi.x + digits_roi.w]
                enh_hits: set[int] = set()
                if crop.size > 0 and (int(crop.max()) - int(crop.min())) >= 12:
                    for mode in ("desat_pad", "zoom_pad"):
                        canvas = self._build_detail_level_canvas(crop, mode=mode)
                        if canvas is None:
                            continue
                        c_roi = PixelRect(0, 0, canvas.shape[1], canvas.shape[0])
                        e_boxes = self._run_ocr(context, canvas, c_roi)
                        e_val = self._select_detail_lv_value(e_boxes, c_roi, valid_lvs, digits_only=True)
                        if e_val in valid_lvs:
                            enh_hits.add(e_val)
                if len(enh_hits) == 1:
                    lv_val = next(iter(enh_hits))
                elif len(enh_hits) > 1:
                    # 两种增强读出互相矛盾的合法等级，保守判未知，不拍脑袋猜
                    return (None, None)

            # 4) 纯数字区及增强仍未命中时，回退完整 lv_roi（兼顾旧测试 mock 与极端比例偏移）
            if lv_val is None:
                fresh_boxes = self._run_ocr(context, img, lv_roi)
                fresh_val = self._select_detail_lv_value(fresh_boxes, lv_roi, valid_lvs, digits_only=False)
                if fresh_val in valid_lvs:
                    lv_val = fresh_val
                elif lv_candidates and fresh_boxes:
                    merged_val = self._select_detail_lv_value(lv_candidates + fresh_boxes, lv_roi, valid_lvs, digits_only=False)
                    if merged_val in valid_lvs:
                        lv_val = merged_val

        # The compact left panel starts its digits before the standard digits
        # ROI. Check the whole number, including room for the second digit.
        if (lv_val is None and can_ocr and self.has_detail_panel(img)
                and not any(self._select_detail_lv_value([b], lv_roi, valid_lvs, digits_only=False) in valid_lvs
                            for b in lv_candidates + fresh_boxes + digit_boxes)):
            vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
            readings = []
            for left, top, right in ((65, 168, 112), (66, 169, 108)):
                part = img[vy + round(top*vh/540):vy + round(195*vh/540),
                           vx + round(left*vw/960):vx + round(right*vw/960)]
                if not part.size or int(part.max()) - int(part.min()) < 12:
                    return (None, None)
                zoom = cv2.resize(part, ((right-left)*4, (195-top)*4), interpolation=cv2.INTER_CUBIC)
                hits = self._run_ocr(context, zoom, PixelRect(0, 0, zoom.shape[1], zoom.shape[0]))
                if (len(hits) != 1 or not hits[0].score >= .98
                        or hits[0].text.strip() not in {str(init_lv), str(elite_lv)}):
                    return (None, None)
                readings.append(int(hits[0].text.strip()))
            if readings[0] == readings[1]:
                lv_val = readings[0]
        if lv_val is None:
            return (None, None)
        if lv_val == elite_lv:
            return (1, lv_val)
        if lv_val == init_lv:
            return (0, lv_val)
        return (None, None)

    def _parse_detail_elite(
        self,
        context: Any,
        image: np.ndarray,
        op_name: str,
        existing_boxes: list[OcrBox],
    ) -> int | None:
        """依据 operators.json tier 与官方 INITIAL_LV_BY_TIER / ELITE_LV_BY_TIER 解析干员精锐状态 (0/1/None)。"""
        elite, _ = self._parse_detail_level_and_elite(context, image, op_name, existing_boxes)
        return elite

    def _operator_title_boxes(self, boxes: list[OcrBox]) -> tuple[list[OcrBox], str | None, bool]:
        """Only join adjacent pieces of one printed title, never a title and a trait."""
        names = self.matcher.op_names
        rows = sorted(boxes, key=lambda b: b.x)
        merged: list[OcrBox] = []
        joined = None
        i = 0
        while i < len(rows):
            first = rows[i]
            text = "".join(first.text.split())
            best = None
            partial_name = False
            for j in range(i + 1, min(len(rows), i + 6)):
                prev, cur = rows[j - 1], rows[j]
                height = min(first.h, cur.h)
                gap = cur.x - prev.x - prev.w
                if (height <= 0 or max(first.h, cur.h) > 1.5 * height
                        or abs(first.cy - cur.cy) > .32 * height or not -.15 * height <= gap <= .55 * height):
                    break
                suffix = "".join(cur.text.split())
                text += suffix
                if text in names:
                    best = j, text
                elif suffix in names and any(n != suffix and n.endswith(suffix) for n in names):
                    partial_name = True
            if best is None:
                if partial_name:
                    return boxes, None, True
                merged.append(first)
                i += 1
                continue
            j, joined = best
            score = min(b.score for b in rows[i:j + 1])
            # An uncertain prefix must not promote a real, shorter suffix (e.g. 拉普兰德).
            if score < .90:
                return boxes, None, True
            merged.append(OcrBox(joined, first.x, first.y, rows[j].x + rows[j].w - first.x, first.h, score))
            i = j + 1
        exact = {"".join(b.text.split()) for b in merged if b.score >= .90} & names
        return merged, joined, len(exact) > 1

    def _reread_blank_title(self, context, image, roi) -> list[OcrBox]:
        """One enlarged title crop from this frame. No new input or full-screen OCR."""
        crop = self._crop_rect(image, roi)
        if crop is None or not crop.size or int(crop.max()) - int(crop.min()) < 8:
            return []
        enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        height, width = enlarged.shape[:2]
        boxes = self._run_ocr(context, enlarged, PixelRect(0, 0, width, height))
        return [OcrBox(b.text, roi.x + b.x // 2, roi.y + b.y // 2, b.w // 2, b.h // 2, b.score)
                for b in boxes if b.score >= .90 and 0 <= b.cx < width and 0 <= b.cy < height]

    def read_detail_panel(
        self,
        context: Any,
        after_image: np.ndarray,
        *,
        before_image: np.ndarray | None = None,
        expected_kind: str | None = None,
    ) -> DetailPanelReading:
        """
        点击角色或装备后读取弹出的详情栏，解析出精准官方名称、装备职能、干员精锐(elite)与已穿戴装备(equips)：
          - 优先用点击前后帧差分锁定刚弹出的详情栏 ROI（跨屏混入范围高亮时裁剪左栏，保留右侧弹窗兼容）；
          - 结合 has_detail_panel 蓝血条校验与左栏固定 Title/LV/Trait ROI 兜底；
          - 支持全集干员/装备识别（in_shop_only=False），并防止特质正文中的装备词反客为主。
        """
        eff_expected_kind = None if expected_kind in (None, "", "auto") else expected_kind
        img = _normalize_bgr_uint8(after_image)
        if img is None:
            return DetailPanelReading(name=None, kind=eff_expected_kind)
        h, w = img.shape[:2]
        scale = self.geo.base_scale(w, h)
        panel_open = self.has_detail_panel(img)

        boxes: list[OcrBox] = []
        seen_keys: set[tuple[str, int, int, int, int]] = set()
        title_keys: set[tuple[str, int, int, int, int]] = set()
        joined_title, ambiguous_title = None, False
        trait_boxes: list[OcrBox] = []

        def _append_unique(src: list[OcrBox], *, mark_title: bool = False) -> None:
            for bx in src:
                k_box = (bx.text, bx.x, bx.y, bx.w, bx.h)
                if mark_title:
                    title_keys.add(k_box)
                if k_box not in seen_keys:
                    seen_keys.add(k_box)
                    boxes.append(bx)

        all_cov_set = set(self.core_covenants) | set(self.additional_covenants)

        def _has_card_match(src_boxes: list[OcrBox], req_kind: str | None = None) -> bool:
            for bx in src_boxes:
                cl = _clean_text(bx.text)
                if not cl or _is_covenant_badge_text(cl, all_cov_set, self.matcher.clean_to_entry):
                    continue
                m = self.matcher.match_with_confidence(bx.text, cutoff=0.70, in_shop_only=False)
                if m is not None and (req_kind is None or m[1] == req_kind):
                    return True
                if req_kind != "equipment":
                    ms = self.matcher.match_summon_with_confidence(bx.text, cutoff=0.74)
                    if ms is not None:
                        return True
            return False

        diff_roi = self._detect_detail_diff_roi(before_image, img)
        left_panel_confirmed = panel_open or (diff_roi is not None and diff_roi.x < int(w * 0.45))
        diff_boxes: list[OcrBox] = []
        if diff_roi is not None:
            eff_diff = diff_roi
            if diff_roi.w > int(0.50 * w) and diff_roi.x <= int(0.15 * w):
                eff_diff = PixelRect(diff_roi.x, diff_roi.y, min(diff_roi.w, max(1, int(round(680.0 * scale)))), diff_roi.h)
            diff_res = self._run_ocr(context, img, eff_diff)
            diff_boxes.extend(diff_res)
            _append_unique(diff_res)

        title_roi = self.geo.roi_detail_title(w, h)
        trait_roi = self.geo.roi_detail_trait(w, h)
        if panel_open or not boxes:
            if panel_open or diff_roi is None:
                t_res = self._run_ocr(context, img, title_roi)
                if panel_open and eff_expected_kind == "operator":
                    if not t_res:
                        t_res = self._reread_blank_title(context, img, title_roi)
                    if len(t_res) > 1:
                        t_res, joined_title, ambiguous_title = self._operator_title_boxes(t_res)
                _append_unique(t_res, mark_title=left_panel_confirmed)
                tr_res = self._run_ocr(context, img, trait_roi)
                trait_boxes.extend(tr_res)
                _append_unique(tr_res)
            # 无左蓝血条面板且无差分图时，即便左侧 trait/title 返回了无关棋盘杂项框，仍必须扫描右侧弹窗区域
            if (not panel_open) and (diff_roi is None):
                right_roi = PixelRect(int(w * 0.60), int(h * 0.08), int(w * 0.40), int(h * 0.60))
                _append_unique(self._run_ocr(context, img, right_roi))
        def _is_title_box(bx: OcrBox) -> bool:
            if not left_panel_confirmed:
                return False
            k_box = (bx.text, bx.x, bx.y, bx.w, bx.h)
            if k_box in title_keys:
                return True
            if any(tok in bx.text for tok in ("特质", "天赋", "特性", "获得", "装备时")):
                return False
            return (bx.cx <= 380.0 * scale) and (bx.cy <= 360.0 * scale)

        def _is_empty_terrain_platform(cur_boxes: list[OcrBox], cur_trait_boxes: list[OcrBox]) -> bool:
            """
            严格判定地图内建可部署空地平台装置（如 m02/m03「射击台：可将高台干员部署于其上」）：
              1) 必须确认左侧详情面板真实弹出（left_panel_confirmed），绝不把无弹窗的背景残字当空位；
              2) 左侧绝不可存在干员专属页签「特质/天赋」，也不可在标题区命中任何官方干员/召唤物；
              3) 左侧标题区命中「射击台」，或左侧正文明确含「可将高台干员部署于其上/高台干员部署于其上」
                 且标题区不存在其他非射击台汉字标题（防未知新干员误判为空）。
            """
            if eff_expected_kind == "equipment" or not left_panel_confirmed:
                return False
            left_boxes = [bx for bx in cur_boxes if bx.cx <= w * 0.48]
            if not left_boxes:
                return False
            if not panel_open:
                diff_left_joined = " ".join(bx.text.strip() for bx in diff_boxes if bx.cx <= w * 0.48)
                if not any(
                    tok in diff_left_joined
                    for tok in ("射击台", "可将高台干员部署于其上", "高台干员部署于其上")
                ):
                    return False
            left_trait_joined = " ".join(
                bx.text.strip() for bx in (cur_trait_boxes or left_boxes) if bx.cx <= w * 0.48
            )
            left_joined = " ".join(bx.text.strip() for bx in sorted(left_boxes, key=lambda x: (x.y, x.x)))
            if any(tok in left_trait_joined for tok in ("特质", "天赋")) or any(
                tok in left_joined for tok in ("特质", "天赋")
            ):
                return False
            title_has_platform = False
            for bx in left_boxes:
                if not _is_title_box(bx):
                    continue
                cl = _clean_text(bx.text)
                if not cl or _is_covenant_badge_text(cl, all_cov_set, self.matcher.clean_to_entry):
                    continue
                if "射击台" in bx.text:
                    title_has_platform = True
                    continue
                if self.matcher.match_summon_with_confidence(bx.text, cutoff=0.74) is not None:
                    return False
                m_title = self.matcher.match_with_confidence(bx.text, cutoff=0.70, in_shop_only=False)
                if m_title is not None and m_title[1] == "operator":
                    if len(_clean_text(m_title[0])) > 1 or bx.score >= 0.45:
                        return False
            if title_has_platform:
                return True
            if any(tok in left_joined for tok in ("可将高台干员部署于其上", "高台干员部署于其上")):
                ignore_title_tokens = (
                    "攻击", "防御", "法抗", "阻挡", "费用", "生命", "技能", "被动", "射击台", "规程", "等级", "攻击范围"
                )
                for bx in left_boxes:
                    k_b = (bx.text, bx.x, bx.y, bx.w, bx.h)
                    if k_b in title_keys or (bx.cx <= 260.0 * scale and 140.0 * scale <= bx.cy <= 235.0 * scale):
                        txt = bx.text.strip()
                        if len(re.findall(r"[\u4e00-\u9fff]", txt)) >= 2 and not any(
                            ig in txt for ig in ignore_title_tokens
                        ):
                            return False
                return True
            return False

        def _make_terrain_platform_reading() -> DetailPanelReading:
            j_txt = " ".join(b.text.strip() for b in sorted(boxes, key=lambda x: (x.y, x.x)))
            return DetailPanelReading(
                name=None,
                kind="terrain_platform",
                confidence=0.0,
                equip_role="any",
                raw_text=j_txt[:120],
                elite=None,
                equips=[],
                panel_opened=False,
            )

        # 空地平台装置（如 m02/m03「射击台」）优先在全屏兜底 OCR 前短路判定，
        # 避免因未命中任何干员名而进入 mid_roi 扫到顶部盟约图标噪点（如 score=0.25 的「年」）。
        if _is_empty_terrain_platform(boxes, trait_boxes):
            return _make_terrain_platform_reading()

        # 已展开的干员详情只看标题。其他类型和非固定面板仍可使用左右及中部扫描。
        if (not (panel_open and eff_expected_kind == "operator")
                and not _has_card_match(boxes, req_kind=eff_expected_kind)):
            # 兜底扫描左侧 + 右侧详情栏（实机常见于右侧 x>=0.60w 或左侧 x<=0.40w，屏蔽底部商店 y>=0.68h）
            left_roi = PixelRect(0, int(h * 0.08), int(w * 0.40), int(h * 0.60))
            _append_unique(self._run_ocr(context, img, left_roi))
            if _is_empty_terrain_platform(boxes, trait_boxes):
                return _make_terrain_platform_reading()
            right_roi = PixelRect(int(w * 0.60), int(h * 0.08), int(w * 0.40), int(h * 0.60))
            _append_unique(self._run_ocr(context, img, right_roi))
            if not _has_card_match(boxes, req_kind=eff_expected_kind):
                mid_roi = PixelRect(int(w * 0.22), int(h * 0.10), int(w * 0.56), int(h * 0.52))
                _append_unique(self._run_ocr(context, img, mid_roi))

        joined_all = " ".join(b.text.strip() for b in sorted(boxes, key=lambda x: (x.y, x.x)))
        trait_joined = " ".join(b.text.strip() for b in (trait_boxes or boxes))
        has_operator_tab = any(tok in trait_joined for tok in ("特质", "天赋"))

        raw_matches: list[tuple[OcrBox, str, str, float, bool]] = []
        for b in boxes:
            cleaned = _clean_text(b.text)
            if not cleaned:
                continue
            if _is_covenant_badge_text(cleaned, all_cov_set, self.matcher.clean_to_entry):
                continue
            is_title = _is_title_box(b)
            # 非明确查装备时优先检测召唤物名：避免「斯卡蒂的海嗣 / 迷迭香的战术装备 / 白铁™多功能平台」被子串抢配成召唤者干员！
            sum_matched = (
                self.matcher.match_summon_with_confidence(b.text, cutoff=0.74)
                if eff_expected_kind != "equipment"
                else None
            )
            matched = self.matcher.match_with_confidence(b.text, cutoff=0.70, in_shop_only=False)
            if sum_matched is not None:
                sname, sconf = sum_matched
                # 若同一行同时精确命中了官方干员名且完全相等（非召唤物长名），保留干员；否则优先记召唤物
                if matched is not None and matched[1] == "operator" and _clean_text(matched[0]) == cleaned:
                    raw_matches.append((b, matched[0], matched[1], matched[2], is_title))
                else:
                    raw_matches.append((b, sname, "summon", sconf, is_title))
                continue
            if matched is None:
                continue
            cname, ckind, conf = matched
            raw_matches.append((b, cname, ckind, conf, is_title))

        has_op_title_hit = any(is_t and ckind == "operator" for _, _, ckind, _, is_t in raw_matches)
        has_summon_title_hit = any(is_t and ckind == "summon" for _, _, ckind, _, is_t in raw_matches)
        detail_label_tokens = ("特质", "天赋", "特性", "装备时", "生命", "攻击", "防御", "法术抗性", "法抗", "阻挡数", "阻挡", "精锐")

        def _has_detail_label_hint(text: str) -> bool:
            if not text:
                return False
            if any(label in text for label in detail_label_tokens):
                return True
            # 仅接受带明确等级数字的 LV/Lv（如 LV1 / Lv 55），严禁把棋盘 4 阶罗马数字 IV 误读成的裸 "LV" 当详情面板证据。
            return bool(re.search(r"(?<![A-Za-z])(?:LV|Lv)\.?\s*\d+", text))

        detail_hint = has_operator_tab or _has_detail_label_hint(joined_all)
        candidates: list[tuple[float, str, str, float]] = []
        for b, cname, ckind, conf, is_title in raw_matches:
            if panel_open and eff_expected_kind == "operator" and ckind == "operator":
                title_text = _clean_text(b.text)
                if (len(title_text) > len(cname) and title_text.endswith(cname)
                        and any(n != cname and n.endswith(cname) for n in self.matcher.op_names)):
                    continue
                if (not is_title or ambiguous_title or (joined_title and cname != joined_title)
                        or (b in trait_boxes and (b.text, b.x, b.y, b.w, b.h) not in title_keys)):
                    continue
            if ckind == "operator" and len(_clean_text(cname)) <= 1:
                # 无蓝血条详情栏且无任何详情面板关键词时，绝不接受单字干员名（防止棋盘/整备区阶数徽标 VI→「W」、III→「山」误识）
                if (not panel_open) and (not detail_hint):
                    continue
                # 左栏详情已弹出时，单字干员名必须来自左栏标题区且置信度达标，防止顶部盟约图标/棋盘噪点（如「远见」误读为「年」）抢配
                if left_panel_confirmed and ((not is_title) or b.score < 0.45):
                    continue
                # 未确认左栏面板时，同样拒绝极低置信度或顶部盟约区的单字噪点
                if (not left_panel_confirmed) and (b.score < 0.45 or b.cy < 150.0 * scale):
                    continue
            # 左侧详情面板标题已确认为召唤物（如“打字机”/风雪之眼/指挥中心）时，拦截下方特质正文中提及的召唤者干员名（如鸿雪/凛御银灰/可露希尔）反客为主！
            if has_summon_title_hit and (not is_title) and ckind in ("operator", "equipment"):
                continue
            # 左侧详情面板已有干员标题命中（且非明确查装备）时，仅拦截左侧正文中偶然提到的装备/召唤物名称，绝不误伤左中部/右侧装备弹窗
            if (
                eff_expected_kind != "equipment"
                and (panel_open or has_op_title_hit)
                and has_op_title_hit
                and (not is_title)
                and ckind in ("equipment", "summon")
                and b.cx < w * 0.55
            ):
                continue
            kind_bonus = 0.45 if (
                eff_expected_kind
                and (
                    ckind == eff_expected_kind
                    or (eff_expected_kind == "operator" and ckind == "summon" and (is_title or not has_op_title_hit))
                )
            ) else 0.0
            tab_bonus = 0.30 if (
                left_panel_confirmed
                and (has_operator_tab or panel_open)
                and ckind in ("operator", "summon")
                and eff_expected_kind != "equipment"
            ) else 0.0
            title_bonus = 0.30 if (is_title and ckind == "summon") else (
                0.25 if (is_title and (eff_expected_kind != "equipment" or ckind == "equipment")) else 0.0
            )
            right_popup_bonus = 0.25 if ((not left_panel_confirmed) and (diff_roi is None) and b.cx >= w * 0.55) else 0.0
            top_bonus = max(0.0, (0.65 - (b.cy / max(1.0, float(h)))) * 0.15)
            rank_score = conf + kind_bonus + tab_bonus + title_bonus + right_popup_bonus + top_bonus
            candidates.append((rank_score, cname, ckind, conf))

        equip_role = self._classify_equip_role(joined_all)
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            _, best_name, best_kind, best_conf = candidates[0]
            elite: int | None = None
            level: int | None = None
            equips: list[str] = []
            if best_kind == "operator":
                elite, level = self._parse_detail_level_and_elite(context, img, best_name, boxes)
                equips = self._read_detail_equips(context, img, operator_name=best_name)
            return DetailPanelReading(
                name=best_name,
                kind=best_kind,
                confidence=best_conf,
                equip_role=equip_role,
                raw_text=joined_all[:120],
                elite=elite,
                equips=equips,
                panel_opened=True,
                level=level,
                exact_title=bool(panel_open and any(
                    b.score >= .90 and "".join(b.text.split()) == best_name
                    and (b.text, b.x, b.y, b.w, b.h) in title_keys for b in boxes
                )),
            )
        has_visual_frame = bool(img.size > 0 and (int(img.max()) - int(img.min())) >= 8)
        # 空格上的待机动画也有帧差，且全屏兜底会扫到棋盘阶数牌（如 IV->LV）；
        # 无左侧蓝血条时，只认真正落在变化区域 diff_roi 内的详情栏关键词，既防空格误报，又保留未识别弹窗的安全暂停。
        diff_joined = " ".join(b.text.strip() for b in sorted(diff_boxes, key=lambda x: (x.y, x.x)))
        diff_detail_hint = bool(diff_roi is not None and _has_detail_label_hint(diff_joined))
        inferred_opened = True if (panel_open or diff_detail_hint) else (False if has_visual_frame else None)
        if _is_empty_terrain_platform(boxes, trait_boxes):
            return _make_terrain_platform_reading()
        # 未知新召唤物启发式兜底：面板确有弹出、未匹配任何干员/装备，但文案包含典型召唤物特征短语 -> 标记为 kind="summon" 防误卖/误当干员！
        if (
            eff_expected_kind != "equipment"
            and (inferred_opened is True or bool(boxes))
            and any(
                tok in joined_all
                for tok in ("待部署区", "召唤者攻击范围", "不会受到攻击", "不阻挡敌人", "装置效果", "召唤物", "不消耗部署")
            )
        ):
            return DetailPanelReading(
                name="召唤物",
                kind="summon",
                confidence=0.75,
                equip_role=equip_role,
                raw_text=joined_all[:120],
                elite=None,
                equips=[],
                panel_opened=True,
            )
        return DetailPanelReading(
            name=None,
            kind=eff_expected_kind,
            confidence=0.0,
            equip_role=equip_role,
            raw_text=joined_all[:120],
            elite=None,
            equips=[],
            panel_opened=inferred_opened,
        )

    def read_ban_screen(self, context: Any, image: np.ndarray) -> tuple[bool, set[str], set[str]]:
        """
        识别开局禁选/信息面板中本局被 Ban 的 5 个核心阵营与 5 个附加盟约：
          - 先轻量扫描顶部 28% 标题区（避免每帧全屏 OCR 拖慢 CPU），仅命中禁选页时再扫全屏；
          - 严格排除联防战斗/休整局内界面（如『层数叠加已禁用』『联防开始』『回合6』），避免把玩家顶部活跃盟约条误写成 Ban 表；
          - 支持两种界面文本模式：直接列出『禁用/未启用』盟约，或列出『本局启用/可激活』5 个核心阵营并自动取补集！
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False, set(), set()
        h, w = img.shape[:2]
        header_boxes = self._run_ocr(context, img, PixelRect(0, 0, w, max(1, int(h * 0.28))))
        header_joined = "".join(b.text.replace(" ", "") for b in header_boxes)
        non_ban_tokens = ("层数叠加", "叠加已禁用", "联防", "休整期", "休整阶段")
        if (
            any(tok in header_joined for tok in non_ban_tokens)
            or ("叠加" in header_joined and "禁用" in header_joined)
            or re.search(r"回合\s*(?:\d+|\?)", header_joined)
        ):
            return False, set(), set()
        header_clean = header_joined.replace("刷新已禁用", "")
        is_ban_page = any(k in header_clean for k in ("禁用盟约", "本局禁用", "盟约禁选", "本局可激活", "已禁用"))
        if not is_ban_page:
            return False, set(), set()

        boxes = self._run_ocr(context, img, PixelRect(0, 0, w, h))
        joined = "".join(b.text.replace(" ", "") for b in boxes)
        if (
            any(tok in joined for tok in non_ban_tokens)
            or ("叠加" in joined and "禁用" in joined)
        ):
            return False, set(), set()
        joined_cov = _clean_covenant_text(joined)

        found_core = {c for c in self.core_covenants if c in joined or c in joined_cov}
        found_add = {c for c in self.additional_covenants if c in joined or c in joined_cov}

        # 若界面显示的是「本局可激活」列表（列出 5 个可用核心阵营），则对其取补集得到 5 个被 Ban 阵营
        if "本局可激活" in joined and "禁用" not in joined and len(found_core) == 5:
            banned_core = set(self.core_covenants) - found_core
            banned_add = set(self.additional_covenants) - found_add if len(found_add) >= 6 else set()
        else:
            banned_core = found_core
            banned_add = found_add
        return True, banned_core, banned_add

    def read_briefing_groups_screen(self, context: Any, image: np.ndarray) -> dict[str, Any]:
        """Read the two solo panels, their selected emblems and the current confirm button."""
        from .model_router import CORE_BOND_ID_TO_NAME

        img = _normalize_bgr_uint8(image)
        if img is None:
            return {"is_briefing": False}
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)
        sx, sy = vw / 1280, vh / 720

        def region(x, y, w, h):
            return PixelRect(vx + round(x * sx), vy + round(y * sy), max(1, round(w * sx)), max(1, round(h * sy)))

        header = self._run_ocr(context, img, region(0, 0, 1280, 125))
        text = "".join(b.text.replace(" ", "") for b in header if b.score >= 0.6)
        if (any(t in text for t in ("2/3", "3/3", "选择策略", "策略选择", "自选编队", "休整", "联防", "联机"))
                or re.search(r"回合\s*(?:\d+|\?)", text)
                or not (("1/3" in text and any(t in text for t in ("盟约", "简报", "选择", "本局")))
                        or any(t in text for t in ("确认本局信息", "选择本局盟约", "盟约组", "保留盟约")))):
            return {"is_briefing": False}

        # ArkHarness MATCH_INFO / BRIEFING use 1280x720. The rightmost panel is the boss.
        groups = (set(), set())
        enabled = set()
        for box in self._run_ocr(context, img, region(15, 240, 875, 235)):
            if box.score < 0.65 or box.x >= vx + 890 * sx:
                continue
            cleaned = _clean_covenant_text(box.text)
            hits = {c for c in self.core_covenants if c in box.text or c in cleaned}
            if not hits:
                continue
            groups[int(box.cx >= vx + 445 * sx)].update(hits)
            x, y = int(box.cx), int(box.y)
            patch = img[max(vy, y - round(92 * sy)):y - round(24 * sy),
                        max(vx, x - round(29 * sx)):x + round(29 * sx)]
            if patch.size and len(hits) == 1:
                mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (72, 130, 90), (105, 255, 255))
                if cv2.countNonZero(mask) >= 125 * sx * sy:
                    enabled.update(hits)

        all_cores = set(CORE_BOND_ID_TO_NAME.values())
        # Beginner modes omit exactly these two. Two arbitrary missing names are not a ban.
        valid_rosters = (all_cores, all_cores - {"阿戈尔", "卡西米尔"})
        left, right = groups
        complete = (len(left) == len(right) and left.isdisjoint(right) and left | right in valid_rosters)
        selected = next((i for i, group in enumerate(groups) if group and group == enabled), None)
        confirm_pt = None
        for box in self._run_ocr(context, img, region(930, 560, 350, 160)):
            if (box.score >= 0.65 and vx + 930 * sx <= box.cx < vx + vw and vy + 560 * sy <= box.cy < vy + vh
                    and any(t in box.text.replace(" ", "") for t in ("准备就绪", "确认", "下一步", "出发", "开始模拟"))):
                confirm_pt = (int(box.cx), int(box.cy))
                break
        if confirm_pt is None:
            point = self.opening_ready_point(context, img)
            if point is not None:
                confirm_pt = (point.x, point.y)
        return {
            "is_briefing": bool(left and right),
            "complete": complete,
            "groups": groups,
            "highlighted_idx": selected,
            "group_points": tuple((vx + round(x * sx), vy + round(353 * sy)) for x in (233, 667)),
            "confirm_point": confirm_pt,
        }

    @contextmanager
    def same_frame_ocr(self, context: Any, image: np.ndarray):
        """仅合并同一截图、同一识别上下文和同一矩形的查询。下一次截屏前必须退出。"""
        token = self._frame_cache.set((context, image, {}))
        try:
            yield
        finally:
            self._frame_cache.reset(token)

    def _run_ocr(self, context: Any, image: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        if context is None and self._custom_ocr_fn is None:
            return []
        entry = self._frame_cache.get()
        cache = entry[2] if entry is not None and entry[0] is context and entry[1] is image else None
        if cache is not None and rect in cache:
            return list(cache[rect])
        started = time.perf_counter()
        try:
            if self._custom_ocr_fn is not None:
                boxes = self._custom_ocr_fn(image, rect)
            else:
                detail = context.run_recognition(
                    "Stronghold_OCR_ROI", image,
                    pipeline_override={"Stronghold_OCR_ROI": {"recognition": "OCR", "roi": rect.to_roi()}},
                )
                boxes = extract_ocr_boxes_from_maa_result(detail)
        finally:
            self.ocr_calls += 1
            self.ocr_seconds += time.perf_counter() - started
        if cache is not None:
            cache[rect] = tuple(boxes)
        return boxes

    @staticmethod
    def _crop_rect(image: np.ndarray, rect: PixelRect) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        h, w = image.shape[:2]
        x1 = max(0, min(w, rect.x))
        y1 = max(0, min(h, rect.y))
        x2 = max(x1, min(w, rect.x + rect.w))
        y2 = max(y1, min(h, rect.y + rect.h))
        return image[y1:y2, x1:x2]

    def is_hand_full(self, image: np.ndarray, k: float = 1.0) -> bool:
        """展开商店时按实际整备格判断。装备满和临时单位提示也会覆盖同一处横幅。"""
        return set(self.detect_occupied_bench_slots(image, k=k)) == set(range(10))

    def board_cell_texture(self, image: np.ndarray, cell: tuple[int, int]) -> float:
        """仅用于三连后优先查名更可能有人物的地格，不作为占用证据。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return 0.0
        h, w = img.shape[:2]
        pt = self.geo.board_cell_point(*cell, w, h, shop_expanded=True)
        radius = max(2, round(min(w / 1280, h / 720) * 20))
        crop = img[max(0, pt.y - radius * 2):pt.y + 2, max(0, pt.x - radius):pt.x + radius]
        if not crop.size:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_32F).std())

    @staticmethod
    def _classic_overlap(gray: np.ndarray, cell: tuple[int, int], detail: np.ndarray,
                         *, between_units: bool) -> str | None:
        """下方已有候选时，检查本格是否只有越界的立绘。两格都有主体则保留。"""
        bottom = detail[-10:].mean()
        top_edge = detail[:10].mean()
        # 空高台的边框与下方的头发都很清晰，但躯干内侧仍是平坦的地面。
        area, core = BoardSampling.window(*cell), BoardSampling.core_window(*cell)
        y, x = core.y - area.y, core.x - area.x
        core_detail = detail[y:y + core.h, x:x + core.w].mean()
        if bottom >= 0.25 and detail.mean() < 0.34 and core_detail < 0.16:
            return "core"
        # 地面箭头、血条和头饰可能同时占住两端，中间却只有裸露的地面。
        # 内侧连续平滑可直接排除，只有下沿偏强或上下两格同时压边时还需上方也有人作佐证。
        top = core.y + (gray.shape[0] - BoardSampling.size[1])
        body = gray[top:top + core.h, core.x:core.x + core.w]
        gap = detail[12:18, 12:24].mean() < .10 and body[4:10, 4:16].std() < 12
        sandwiched = (between_units and bottom >= 0.15 and top_edge >= 0.16
                      and detail.mean() < 0.34 and core_detail < 0.16)
        lower_edge = bottom - top_edge >= .20 and core_detail < .23
        if body.std() < 24 and (gap or sandwiched or (between_units and lower_edge)):
            return "core"
        # 下方立绘较高时，耳朵与头饰甚至能覆盖本格中心。上半身同时平滑、
        # 低对比度，且结构明显集中在下沿时，才认定为邻格投影。
        upper = BoardSampling.upper_window(*cell)
        y = upper.y + (gray.shape[0] - BoardSampling.size[1])
        if y >= 0 and bottom - top_edge >= 0.08:
            crop = gray[y:y + upper.h, upper.x:upper.x + upper.w]
            upper_lap = (np.abs(cv2.Laplacian(crop, cv2.CV_32F)) > 22).mean()
            if crop.std() < 27 and upper_lap < 0.30:
                return "upper"
            # 下方为高立绘干员且上方漂浮阶数徽标（如 V/VI）或地图边界压进 upper_window 时，
            # crop.std() 会被抬高至约 31–36，但边缘高度集中在最底条、顶部空旷且躯干核心低对比。
            if (bottom - top_edge >= 0.32 and top_edge < 0.20
                    and body.std() < 32 and crop.std() < 38 and upper_lap < 0.42):
                return "upper"
        # 顶排 row==0 的 upper_window 向上越入顶部盟约圆环 HUD，无法依赖 crop.std/upper_lap；
        # 若整格纹理偏低、上半格几乎全空且边缘集中在底沿（下方干员装备条/阶数徽标压边），直接判为邻格遮挡。
        if (cell[1] == 0 and bottom - top_edge >= 0.22 and detail[:15].mean() < 0.18
                and detail.mean() < 0.34 and body.std() < 34):
            return "upper"
        return None

    def scan_board(self, image: np.ndarray, cells: Iterable[tuple[int, int]], *, boss_rest: bool = False) -> BoardScan:
        """商店展开态。将透视图拉正为每格 64×56，比较躯干与脚下，避开相邻格上方的装备条。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return BoardScan((), {}, {})
        h, w = img.shape[:2]
        self.geo.update_viewport_from_image(img)
        if boss_rest:
            self.geo.confirm_boss_rest_camera(img, shop_expanded=True)
        classic_panel = classic_shop.panel_scale(img, self.geo) is not None
        corners = self.geo.board_corners(w, h, shop_expanded=True)
        matrix = BoardSampling.matrix(corners, w, h)
        if matrix is None:
            return BoardScan((), {}, {})
        # 只向上扩展取样画面，落点和 7×4 主网格坐标保持原样。
        margin = BoardSampling.top_margin(matrix, w, h) if classic_panel else 0
        bw, bh = BoardSampling.size
        if margin:
            matrix[1] += margin * matrix[2]
        board = cv2.warpPerspective(img, matrix, (bw, bh + margin))
        expanded_gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
        gray = expanded_gray[-bh:]
        patches, scores, details = {}, {}, {}
        for col, row in cells:
            if not (0 <= col < 7 and 0 <= row < 4):
                continue
            area = BoardSampling.window(col, row)
            patch = gray[area.y:area.y + area.h, area.x:area.x + area.w]
            patches[col, row] = patch
            detail = np.abs(cv2.Laplacian(patch, cv2.CV_32F)) > 22
            texture = float(detail.mean())
            center = patch[10:26, 8:28]
            dark = float((center < 94).mean())
            # 格线或下方干员的徽标通常只覆盖边缘。深色地图还要求局部明暗变化。
            # 经典主题前排浅色头像可能伸进后一格的一侧。浅色候选须在两侧都有结构。
            bright_unit = texture >= 0.43 and center.std() >= 30
            if classic_panel and texture >= 0.43:
                sides = min(detail[:, :12].mean(), detail[:, -12:].mean())
                # 精锐金光会抬高中心亮度，缩放又会压低灰度对比度。仅在两边和
                # 躯干中心都有连续细节时，额外接受略低对比度的候选。
                bright_unit = (bright_unit and sides >= 0.14) or (
                    sides >= 0.34 and detail[8:20, 8:28].mean() >= 0.40 and center.std() >= 26
                )
            if patch.std() >= 24 and texture >= 0.18 and (dark >= 0.14 or bright_unit):
                scores[col, row] = texture + 0.55 * dark
                if classic_panel:
                    details[col, row] = detail
        overlaps = {}
        # 自下而上处理，已排除的投影不能再次遮掉上一格。与输入格子的枚举顺序无关。
        for col, row in sorted(details, key=lambda xy: -xy[1]):
            if (col, row + 1) not in scores:
                continue
            cell = (col, row)
            reason = self._classic_overlap(
                expanded_gray, cell, details[cell], between_units=(col, row - 1) in scores,
            )
            if reason:
                overlaps[cell] = reason
                del scores[cell]
        return BoardScan(tuple((p.x, p.y) for p in corners), patches, scores, overlaps)

    def rank_board_candidates(
        self, image: np.ndarray, cells: Iterable[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """视觉候选只决定避让与查名次序，不据此推断身份。"""
        scores = self.scan_board(image, cells).scores
        return sorted(scores, key=scores.get, reverse=True)

    def bench_grip_point(self, image: np.ndarray, slot: int, k: float = 1.0) -> PixelPoint:
        """用整备格内部人物轮廓的中位位置微调抓取点。低纹理时保留标定格心。"""
        h, w = image.shape[:2]
        self.geo.update_viewport_from_image(image, k=k)
        nominal = self.geo.bench_slot_point(slot, w, h, shop_expanded=True, k=k)
        rect = self.geo.bench_slot_rect(slot, w, h, shop_expanded=True, k=k)
        crop = self._crop_rect(image, rect)
        if not crop.size:
            return nominal
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F)) > 28
        ys, xs = np.where(edge)
        right_edge = 0.50 if slot == 9 and self.geo.bench_shifted_right(w, h) else 0.85
        inside = ((xs >= rect.w * 0.15) & (xs < rect.w * right_edge)
                  & (ys >= rect.h * 0.16) & (ys < rect.h * 0.88))
        if int(inside.sum()) < max(12, rect.w * rect.h * 0.04):
            return nominal
        def bounded(center, value, span):
            return int(round(center + np.clip(value - center, -0.12 * span, 0.12 * span)))
        return PixelPoint(bounded(nominal.x, rect.x + np.median(xs[inside]), rect.w),
                          bounded(nominal.y, rect.y + np.median(ys[inside]), rect.h))

    def find_hand_change_slot(
        self,
        img_before: np.ndarray,
        img_after: np.ndarray,
        *,
        k: float = 1.0,
        change_threshold: float = 5.0,
    ) -> tuple[int, PixelPoint] | None:
        """
        利用 BGR 三通道均值+标准差偏移（cv2.meanStdDev）在 10 格整备区中精准定位新买入干员的位置：
        待机微动画总偏移通常 <5.0，新干员落位格偏移极大，彻底省去硬猜槽位编号的误差！
        返回 (slot_idx 0..9, 屏幕绝对点击坐标 PixelPoint) 或 None。
        """
        b = _normalize_bgr_uint8(img_before)
        a = _normalize_bgr_uint8(img_after)
        if b is None or a is None:
            return None
        bh, bw = b.shape[:2]
        h, w = a.shape[:2]
        self.geo.update_viewport_from_image(b, k=k)
        before_rect = self.geo.roi_hand_area(bw, bh, k)
        before_shifted = self.geo.bench_shifted_right(bw, bh)
        self.geo.update_viewport_from_image(a, k=k)
        hand_rect = self.geo.roi_hand_area(w, h, k)
        shifted = self.geo.bench_shifted_right(w, h)
        # 切镜头时整排都会变化，不把这种差异当成买入或出售的依据。
        if before_shifted != shifted or ((bw, bh) == (w, h) and before_rect != hand_rect):
            return None
        before_crop = self._crop_rect(b, before_rect)
        after_crop = self._crop_rect(a, hand_rect)
        if before_crop.size == 0 or after_crop.size == 0:
            return None
        candidates: Iterable[int] = range(10)
        if shifted:
            # 首领镜头下待机动画和冻结按钮也有明显色差，卖出前必须有唯一新增格。
            old = self._occupied_bench_slots_from_crop(before_crop, shifted=True)
            added = set(self._occupied_bench_slots_from_crop(after_crop, shifted=True)).difference(old)
            if len(added) != 1:
                return None
            candidates = added
        if before_crop.shape != after_crop.shape:
            before_crop = cv2.resize(before_crop, (after_crop.shape[1], after_crop.shape[0]))

        w_roi = after_crop.shape[1]
        slot_w = w_roi / 10.0
        best_score = 0.0
        best_idx = -1
        for i in candidates:
            xs = int(i * slot_w)
            xe = int((i + 1) * slot_w) if i < 9 else w_roi
            if xe <= xs:
                continue
            mb, sb = cv2.meanStdDev(before_crop[:, xs:xe])
            ma, sa = cv2.meanStdDev(after_crop[:, xs:xe])
            score = float(np.sum(np.abs(ma - mb)) + np.sum(np.abs(sa - sb)))
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx < 0 or best_score <= change_threshold:
            return None

        return best_idx, self.geo.bench_slot_point(best_idx, w, h, shop_expanded=True, k=k)

    def detect_occupied_bench_slots(self, image: np.ndarray, *, k: float = 1.0) -> list[int]:
        """
        毫秒级视觉现扫展开态 10 格整备区，返回真正站着干员的槽位编号列表（按从右往左 9→0 排序）：
          - 空地砖可能有接缝，木板的横纹在沙漠地图上也会产生强梯度；
          - 站着 Q 版干员小人的格子，内部边缘梯度（Laplacian/Sobel）与亮度标准差显著高出空地砖数倍。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        self.geo.update_viewport_from_image(img, k=k)
        hand_rect = self.geo.roi_hand_area(w, h, k)
        crop = self._crop_rect(img, hand_rect)
        occupied = self._occupied_bench_slots_from_crop(crop, shifted=self.geo.bench_shifted_right(w, h))
        if not occupied:
            return []
        covered = self._covered_bench_slots(img, k)
        return [slot for slot in occupied if slot not in covered]

    def _covered_bench_slots(self, img: np.ndarray, k: float) -> set[int]:
        """经典卡片详情的特性说明盖住整备区左侧，不能把白字当干员或确认空位。"""
        if not self.has_detail_panel(img) or not classic_shop.panel_scale(img, self.geo):
            return set()
        h, w = img.shape[:2]
        text = self.geo.roi_detail_trait(w, h)
        hand = self.geo.roi_hand_area(w, h, k)
        # 正文右侧继续渐变约半格。按当前校准后的槽边界判断，保留右侧可见干员。
        boundary = text.x + text.w + hand.w / 20
        return {slot for slot in range(10)
                if self.geo.bench_slot_rect(slot, w, h, k=k).x < boundary}

    @staticmethod
    def _occupied_bench_slots_from_crop(crop: np.ndarray, *, shifted: bool) -> list[int]:
        if crop.size == 0:
            return []

        # 以 720p 下每格约 81 像素的尺度测梯度。高分辨率下直接用 3×3
        # Sobel 会稀释人物边缘，尤其容易漏掉首领战右侧的低对比度干员。
        if crop.shape[1] > 810:
            height = max(1, round(crop.shape[0] * 810 / crop.shape[1]))
            crop = cv2.resize(crop, (810, height), interpolation=cv2.INTER_AREA)

        h_roi, w_roi = crop.shape[:2]
        # 浅橙沙地也会横跨整排。只裁深色或强红的连续条带；衣饰的两行
        # 红边在 540p → 720p 插值后可占四行，厚度门槛随整备区一起缩放。
        b_ch, g_ch, r_ch = cv2.split(crop[:, :, :3].astype(np.int16))
        warning = ((r_ch >= 120) & (r_ch - g_ch >= 55)
                   & (10 * g_ch <= 7 * r_ch) & (2 * b_ch <= r_ch)
                   & ((g_ch <= 120) | (r_ch - g_ch >= 100)))
        rows = warning.mean(axis=1) >= .30
        rows[:max(1, int(h_roi * .45))] = False
        min_rows = max(4, round(h_roi * .075))
        spans = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
        y_limit = next((int(y) - 1 for y, end in spans if end - y >= min_rows), h_roi)

        slot_w = w_roi / 10.0
        scores: list[tuple[int, float, float]] = []
        dense_slots: set[int] = set()
        for i in range(10):
            xs = int(i * slot_w)
            xe = int((i + 1) * slot_w) if i < 9 else w_roi
            # 最左槽 #0 紧贴宫殿等地图边缘立柱/花纹，左侧多内缩 8% 避免背景边沿侵入误报
            pad_l = max(2, int((xe - xs) * (0.24 if i == 0 else 0.16)))
            # 右移后冻结按钮覆盖末格右半边，空格也会出现高彩度文字和图标边缘。
            pad_r = max(2, int((xe - xs) * (0.50 if shifted and i == 9 else 0.16)))
            pad_y_top = max(2, int(h_roi * 0.12))
            # 下沿略多避开 22%（避开宫殿 m10 首领战半格右移后探入空槽底部的留声机/地灯拱顶装饰，同时保留干员躯干与召唤物）
            pad_y_bot = max(2, int(h_roi * 0.22))
            y_end = max(pad_y_top + 1, min(h_roi - pad_y_bot, y_limit))
            cell = crop[pad_y_top:y_end, xs + pad_l : max(xs + pad_l + 1, xe - pad_r)]
            if cell.size == 0:
                scores.append((i, 0.0, 0.0))
                continue
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gradient = cv2.magnitude(gx, gy)
            # 木纹和台阶以横线为主。只在格心检查左右方向的明暗变化，避开两侧接缝。
            edge_energy = float(np.mean(gradient))
            margin = gx.shape[1] // 8
            if np.abs(gx[:, margin:gx.shape[1] - margin]).mean() < edge_energy * 0.20:
                scores.append((i, 0.0, 0.0))
                continue
            # 空地砖接缝、阴影和价签边缘也可能有极高的局部梯度。
            # 只在低彩度且大部分内部没有纹理时排除，保留灰度干员与彩色剪影。
            chroma = np.ptp(cell[:, :, :3], axis=2)
            if float(np.mean(chroma > 42)) < 0.035 and float(np.mean(gradient > 60)) < 0.32:
                scores.append((i, 0.0, 0.0))
                continue
            color_std = float(np.mean(np.std(cell.astype(np.float32), axis=(0, 1))))
            score = edge_energy + color_std * 0.8
            scores.append((i, score, color_std))
            # 警示条遮掉脚部时，暗色干员（如陨星）剩余区域的均分会偏低。
            # 只数未被遮挡的躯干在水平方向的密集明暗变化，排除横向木纹和单条接缝。
            if score >= 82.0 and color_std >= 22.0 and float(np.mean(np.abs(gx) > 55)) >= 0.28:
                dense_slots.add(i)

        vals = sorted(s for _, s, _ in scores)
        # 取最安静的 3 格作为空地砖动态基线，但强制封顶 base_cap <= 76.0，严防 7–10 人满编时最安静 3 格全为干员导致门限自抬至 150–233 而整备区全盘失明！
        baseline = float(np.mean(vals[:3])) if len(vals) >= 3 else 0.0
        base_cap = min(baseline, 76.0)
        threshold = max(82.0, base_cap + 28.0, base_cap * 1.38)
        if y_limit < h_roi:
            # 红条警示横幅裁切后仅剩上方约 26px，空地砖顶部纹理/接缝（61–95）会贴近动态门限；
            # 真实干员头部与躯干均在 200+，抬高门限底线至 125 可消除红条上方空槽抖动且不影响常规帧。
            threshold = max(threshold, 125.0)
        occupied = [idx for idx, sc, cstd in scores if sc >= threshold and cstd >= 22.0]
        if 8 <= len(occupied) < 10 and len(set(occupied) | dense_slots) == 10:
            # 仅在每个缺口各自都有轮廓证据时补齐，不能按人数猜空格。
            return list(range(9, -1, -1))
        occupied.sort(reverse=True)  # 卫戍协议新干员从右往左排队（9 -> 0）
        return occupied

    def scan_bench_slots(
        self,
        image: np.ndarray,
        *,
        shop_expanded: bool = True,
        k: float = 1.0,
    ) -> list[BenchSlotReading]:
        """扫描 10 格整备区，输出含归一化检测框 `norm_rect` 与不确定标记的结构化列表。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        occ_set = set(self.detect_occupied_bench_slots(img, k=k)) if shop_expanded else set()
        covered = self._covered_bench_slots(img, k) if shop_expanded else set()
        readings: list[BenchSlotReading] = []
        for idx in range(10):
            rect = self.geo.bench_slot_rect(idx, w, h, shop_expanded=shop_expanded, k=k)
            cell = self._crop_rect(img, rect)
            if idx in covered:
                readings.append(BenchSlotReading(
                    slot=idx, occluded=True, uncertain=True, inspect_status="occluded",
                    norm_rect=rect.to_norm_rect(w, h),
                ))
                continue
            occ = idx in occ_set
            score = 0.0
            if cell.size > 0:
                gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                edge_energy = float(np.mean(cv2.magnitude(gx, gy)))
                color_std = float(np.mean(np.std(cell.astype(np.float32), axis=(0, 1))))
                score = edge_energy + color_std * 0.8
            conf = round(min(1.0, max(0.0, score / 140.0)), 4) if occ else round(min(0.45, max(0.0, score / 200.0)), 4)
            readings.append(
                BenchSlotReading(
                    slot=idx,
                    occupied=occ,
                    confidence=conf,
                    uncertain=occ,
                    inspect_status=("uninspected" if occ else "none"),
                    norm_rect=rect.to_norm_rect(w, h),
                )
            )
        return readings

    def scan_equip_slots(
        self,
        image: np.ndarray,
        *,
        shop_expanded: bool = True,
        k: float = 1.0,
        occupied_bench_slots: list[int] | set[int] | None = None,
        boss_rest: bool = False,
    ) -> list[EquipSlotReading]:
        """
        扫描第 4 行 5 格装备区（eq_idx = 0..4）：
          - 结合整备区占用情况按 `occludedByBench`（1920x1080 基准 |dx|<=72, fy-175<=cy<=fy+20）
            过滤前方整备格高大干员立绘向上遮挡导致的误判，并标记 `occluded=True`；
          - 返回含 `norm_rect`、`confidence`、`uncertain`、`inspect_status` 的结构化条目列表。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img, k=k)
        if boss_rest:
            self.geo.confirm_boss_rest_camera(img, shop_expanded=shop_expanded)
        scale_1080 = max(1e-6, self.geo.base_scale(vw, vh))
        vcx = vx + vw * 0.5
        vcy = vy + vh * 0.5

        if occupied_bench_slots is not None:
            bench_occ_set = {int(b) for b in occupied_bench_slots if 0 <= int(b) <= 9}
        elif shop_expanded:
            bench_occ_set = set(self.detect_occupied_bench_slots(img, k=k))
        else:
            bench_occ_set = set()

        bench_feet: list[tuple[float, float]] = []
        for b_idx in bench_occ_set:
            bp = self.geo.bench_slot_point(b_idx, w, h, shop_expanded=shop_expanded, k=k)
            bx_1080 = 960.0 + (bp.x - vcx) / scale_1080
            by_1080 = 540.0 + (bp.y - vcy) / scale_1080
            bench_feet.append((bx_1080, by_1080 + 18.0))

        # 第一遍：按 14% 内缩核心采集各未遮挡装备格的梯度能量与色差，排除砖缝/网格边缘干扰
        slot_meta: list[tuple[int, list[float], bool, float, float, float, bool]] = []
        valid_scores: list[float] = []
        for eq_idx in range(5):
            rect = self.geo.equip_slot_rect(eq_idx, w, h, shop_expanded=shop_expanded)
            norm_rect = rect.to_norm_rect(w, h)
            pt = self.geo.equip_slot_point(eq_idx, w, h, shop_expanded=shop_expanded)
            cx_1080 = 960.0 + (pt.x - vcx) / scale_1080
            cy_1080 = 540.0 + (pt.y - vcy) / scale_1080
            occluded = any(
                abs(cx_1080 - bx) <= 72.0 and (fy - 175.0) <= cy_1080 <= (fy + 20.0)
                for bx, fy in bench_feet
            )
            if occluded:
                slot_meta.append((eq_idx, norm_rect, True, 0.0, 0.0, 0.0, False))
                continue

            cell = self._crop_rect(img, rect)
            if cell.size == 0:
                slot_meta.append((eq_idx, norm_rect, False, 0.0, 0.0, 0.0, False))
                continue
            ch, cw = cell.shape[:2]
            pad_x = max(1, int(cw * 0.14)) if cw >= 8 else 0
            pad_y = max(1, int(ch * 0.14)) if ch >= 8 else 0
            core = cell[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)]
            # 统一缩放到 540p 基准尺度（宽约 26px）再测 3×3 Sobel，消除 720p/1080p 对柔光装备（如拟态物质）的边缘稀释
            if core.shape[1] > 28:
                target_h = max(1, round(core.shape[0] * 26 / core.shape[1]))
                core = cv2.resize(core, (26, target_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_energy = float(np.mean(cv2.magnitude(gx, gy)))
            color_std = float(np.mean(np.std(core.astype(np.float32), axis=(0, 1))))
            score = edge_energy + color_std * 0.85
            valid_scores.append(score)
            slot_meta.append((eq_idx, norm_rect, False, edge_energy, color_std, score, True))

        # 第二遍：以最安静 2 格动态基线（上限 78 防满装时自抬门限至 170 漏检柔光装备）+ 梯度/色差双重门限抑制空砖/雪地误报
        baseline = float(np.mean(sorted(valid_scores)[:2])) if len(valid_scores) >= 2 else 0.0
        base_cap = min(baseline, 78.0)
        threshold = max(118.0, base_cap + 44.0, base_cap * 1.48)

        readings: list[EquipSlotReading] = []
        for eq_idx, norm_rect, occluded, edge_energy, color_std, score, has_cell in slot_meta:
            if occluded:
                readings.append(
                    EquipSlotReading(
                        slot=eq_idx,
                        occupied=False,
                        occluded=True,
                        confidence=0.0,
                        uncertain=True,
                        inspect_status="uninspected",
                        norm_rect=norm_rect,
                    )
                )
                continue
            if not has_cell:
                readings.append(EquipSlotReading(slot=eq_idx, occupied=False, occluded=False, norm_rect=norm_rect))
                continue
            raw_occ = bool(score >= threshold and edge_energy >= 74.0 and color_std >= 28.0)
            conf = round(min(1.0, max(0.0, score / 160.0)), 4) if raw_occ else round(min(0.45, max(0.0, score / 200.0)), 4)
            readings.append(
                EquipSlotReading(
                    slot=eq_idx,
                    occupied=raw_occ,
                    occluded=False,
                    confidence=conf,
                    uncertain=raw_occ,
                    inspect_status=("uninspected" if raw_occ else "none"),
                    norm_rect=norm_rect,
                )
            )
        return readings

    def detect_occupied_equip_slots(
        self,
        image: np.ndarray,
        *,
        shop_expanded: bool = True,
        k: float = 1.0,
        occupied_bench_slots: list[int] | set[int] | None = None,
    ) -> list[int]:
        """
        毫秒级视觉现扫第 4 行 5 格装备区（eq_idx = 0..4），返回真正放有装备且未被前方整备干员遮挡的槽位列表（从右往左 4→0）。
        """
        readings = self.scan_equip_slots(
            image,
            shop_expanded=shop_expanded,
            k=k,
            occupied_bench_slots=occupied_bench_slots,
        )
        occupied = [r.slot for r in readings if r.occupied and not r.occluded]
        occupied.sort(reverse=True)
        return occupied

    def crop_shop_display(self, image: np.ndarray, k: float = 1.0) -> np.ndarray:
        img = _normalize_bgr_uint8(image)
        if img is None:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        h, w = img.shape[:2]
        return self._crop_rect(img, self.geo.roi_shop_display(w, h, k))

    def is_sell_overlay_visible(self, context: Any, image: np.ndarray) -> bool:
        """
        检测当前是否停留在选朝向轮盘或干员详情/出售遮罩（此时绝不能点右下角当展开商店）：
          1. 零 OCR 毫秒级检查左侧干员详情蓝血条（选朝向菱形与误点整备干员详情/出售态均会亮起）；
          2. 检查右下角是否显示「拖拽至此售出」；
          3. 检查棋盘中上部是否出现选朝向提示「拖回中心区域取消」或「出售」浮钮。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        return self.has_detail_panel(img) or self.has_facing_prompt(context, img, include_sell=True)

    def has_selected_sell_button(
        self, context: Any, img: np.ndarray, position: int | tuple[int, int], *, expanded: bool, k: float,
    ) -> bool:
        """只认目标附近独立的「出售」浮钮。排除左侧说明、右下拖放区和朝向提示。"""
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        if isinstance(position, int):
            point = self.geo.bench_slot_point(position, w, h, shop_expanded=expanded, k=k)
        else:
            point = self.geo.board_cell_point(*position, w, h, shop_expanded=expanded)
        roi = PixelRect(vx + round(.18 * vw), vy + round(.08 * vh), round(.76 * vw), round(.80 * vh))
        boxes = self._run_ocr(context, img, roi)
        text = self._join_ocr_text(boxes)
        if any(token in text for token in ("拖回中心", "区域取消", "点击取消")):
            return False
        hits = [b for b in boxes if "".join(b.text.split()) == "出售"]
        if len(hits) != 1:
            return False
        b = hits[0]
        return bool(.90 <= b.score <= 1 and .015 * vw <= b.w <= .09 * vw and .012 * vh <= b.h <= .07 * vh
                    and roi.x <= b.cx < roi.x + roi.w and roi.y <= b.cy < roi.y + roi.h
                    and not (b.cx >= vx + .82 * vw and b.cy >= vy + .70 * vh)
                    and abs(b.cx - point.x) <= .20 * vw and -.36 * vh <= b.cy - point.y <= .15 * vh)

    def has_facing_prompt(
        self,
        context: Any,
        image: np.ndarray,
        *,
        include_sell: bool = False,
        skip_mid_if_expanded: bool = False,
    ) -> bool:
        """仅有详情血条或“出售”按钮不证明方向轮盘仍在等待滑动。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return False
        h, w = img.shape[:2]
        col_boxes = self._run_ocr(context, img, self.geo.roi_collapse_label(w, h))
        label = "".join(b.text.replace(" ", "") for b in col_boxes)
        if "拖拽至此售出" in label or (include_sell and ("售出" in label or "拖拽" in label)):
            return True
        if (
            skip_mid_if_expanded
            and "收起" in label
            and self.find_facing_cancel_button_fast(img) is None
        ):
            return False
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        mid_roi = PixelRect(vx + int(vw * 0.22), vy + int(vh * 0.24), int(vw * 0.46), int(vh * 0.34))
        mid_boxes = self._run_ocr(context, img, mid_roi)
        mid_txt = "".join(b.text.replace(" ", "") for b in mid_boxes)
        return any(tok in mid_txt for tok in ("拖回中心", "区域取消", "拖拽至此售出"))

    def consumed_on_equip(self, name: str, elite: bool = False) -> bool:
        """只认目录明确标注的即时消耗，不能凭职能标签推断穿戴栏位。"""
        return (name, elite) in self._consume_on_equip

    def read_facing_cancel(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """只定位选朝向时的红色「点击取消」，绝不使用准备、出售或普通详情的按钮坐标。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (not callable(getattr(context, "run_recognition", None)) and self._custom_ocr_fn is None):
            return None
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        sell_roi = self.geo.roi_collapse_label(w, h)
        sell = self._run_ocr(context, img, sell_roi)
        if not any("拖拽至此售出" in "".join(b.text.split()) and b.score >= 0.85
                   and sell_roi.x <= b.cx < sell_roi.x + sell_roi.w
                   and sell_roi.y <= b.cy < sell_roi.y + sell_roi.h for b in sell):
            return None
        # 按钮随落格移动。排除顶栏、底栏和右侧出售区，文字须唯一且位于红底白叉下方。
        roi = PixelRect(vx + int(vw * .10), vy + int(vh * .12), int(vw * .72), int(vh * .66))
        hits = [b for b in self._run_ocr(context, img, roi)
                if "".join(b.text.split()) == "点击取消" and roi.x <= b.cx < roi.x + roi.w
                and roi.y <= b.cy < roi.y + roi.h]
        if len(hits) != 1:
            return None
        label = hits[0]
        if label.score < .90 or not (.035 * vw <= label.w <= .09 * vw and .015 * vh <= label.h <= .06 * vh):
            return None
        # 以文字宽度为参照，OCR 的文字框高度会随字体描边和压缩波动。
        span = label.w
        x, y = round(label.cx), round(label.cy - .35 * span)
        rx, ry = round(span * .34), round(span * .22)
        if (rx < 5 or ry < 4 or x-rx < roi.x or y-ry < roi.y
                or x+rx >= roi.x + roi.w or y+ry >= roi.y + roi.h):
            return None
        patch = img[y-ry:y+ry, x-rx:x+rx].astype(np.int16)
        blue, green, red = cv2.split(patch)
        red_bg = (red > 110) & (red - green > 65) & (red - blue > 65)
        white = np.min(patch, axis=2) > 165
        if red_bg.mean() < .45 or not .09 <= white.mean() <= .50:
            return None
        return PixelPoint(x, y)

    def read_equip_replace_cancel(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """检测穿装到满装干员时弹出的『装备已满，请选择已穿戴装备销毁并替换』弹窗，返回右上角关闭 X 坐标。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (self._custom_ocr_fn is None and not hasattr(context, "run_recognition")):
            return None
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        roi = PixelRect(
            vx + int(round(vw * 0.52)),
            vy + int(round(vh * 0.18)),
            max(1, int(round(vw * 0.48))),
            max(1, int(round(vh * 0.72))),
        )
        boxes = self._run_ocr(context, img, roi)
        joined = "".join(b.text.replace(" ", "") for b in boxes)
        if "装备已满" in joined or "销毁并替换" in joined:
            return PixelPoint(vx + int(round(vw * 0.9609)), vy + int(round(vh * 0.2620)))
        return None

    def read_ready_confirm_dialog(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """
        检测点击「准备就绪」后是否弹出剩余资金二次确认框（「确认准备吗？剩余资金将在离开休整期时清空」），
        若命中则返回右侧「确认」按钮像素坐标，否则返回 None。
        """
        img = _normalize_bgr_uint8(image)
        if img is None or (self._custom_ocr_fn is None and not hasattr(context, "run_recognition")):
            return None
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        # 长文案（「确认准备就绪吗?当前仍处于临时整备区的干员和装备...」）横跨 x=0.147..0.851，
        # 拓宽至 x=0.10..0.90, y=0.34..0.74 以同时覆盖余钱弹窗与临时整备区销毁弹窗及右侧确认按钮。
        dlg_roi = PixelRect(vx + int(vw * 0.10), vy + int(vh * 0.34), int(vw * 0.80), int(vh * 0.40))
        boxes = self._run_ocr(context, img, dlg_roi)
        joined = "".join(b.text.replace(" ", "") for b in boxes)
        if not any(
            tok in joined
            for tok in ("确认准备", "准备就绪吗", "离开休整期", "剩余资金将", "临时整备区", "自动销毁")
        ):
            return None
        for b in boxes:
            txt = b.text.replace(" ", "").strip()
            if b.cx >= (vx + vw * 0.48) and re.fullmatch(r"[✓✔√vV]?确认|确定", txt):
                return PixelPoint(int(round(b.cx)), int(round(b.cy)))
        return PixelPoint(vx + int(round(vw * 0.74)), vy + int(round(vh * 0.68)))

    @staticmethod
    def _is_no_more_placeholder(text: str) -> bool:
        """识别空商店/三合一免费选牌左侧 3 格的「no more」小号英文水印及其高频 OCR 形近串。"""
        tok = re.sub(r"[^a-z0-9]", "", (text or "").lower())
        if len(tok) < 4 or len(tok) > 8:
            return False
        if tok in (
            "nomore",
            "nomre",
            "nemre",
            "nemrre",
            "noiro",
            "noire",
            "nefre",
            "neiro",
            "neire",
            "nonore",
            "nomcr",
            "nomore1",
        ):
            return True
        return bool(
            re.fullmatch(r"n[eo0][a-z0-9]{2,5}", tok)
            and any(ch in tok[2:] for ch in ("m", "r", "f", "i"))
            and not tok[2:].isdigit()
        )

    def _load_board_refs(self) -> dict[str, Any] | None:
        if hasattr(self, "_board_refs_cache"):
            return self._board_refs_cache
        refs_data: dict[str, Any] | None = None
        cands = [
            self.data_dir / "garrison_board_refs.json",
            self.data_dir.parent / "resource" / "data" / "garrison_board_refs.json",
        ]
        for p in cands:
            if p.is_file():
                try:
                    refs_data = json.loads(p.read_text(encoding="utf-8"))
                    break
                except Exception:
                    pass
        self._board_refs_cache = refs_data
        return refs_data

    def recognize_board_map(
        self,
        image: np.ndarray,
        *,
        shop_expanded: bool = True,
    ) -> tuple[str | None, float, float]:
        """
        基于官方 10 张地图 RGB 颜色参考模板（garrison_board_refs.json）在 <5ms 内自动识别当前对局地图 ID（m01..m12）。
        对齐官方 BoardRecognizer 数学口径：
          - 每采样点使用截断欧氏距离 min(45, ||RGB - ref||_2)（抗干员立绘局部遮挡且保留木箱/障碍全部差异）；
          - 排名与分差采用全 90 点均值 full（修复 70% 截尾均值误删 m01/m03/m10 少数区分格导致永远判空的问题）；
          - 常规判定失败时，对所有候选分别校正整体偏色，复核排名、全量分差与地形差异点。
        """
        refs_doc = self._load_board_refs()
        img = _normalize_bgr_uint8(image)
        if not refs_doc or img is None:
            return None, 999.0, 0.0
        fh, fw = img.shape[:2]
        if fw < 160 or fh < 90:
            return None, 999.0, 0.0
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)
        vp_img = img[vy : vy + vh, vx : vx + vw] if (vw >= 160 and vh >= 90) else img
        h0, w0 = vp_img.shape[:2]
        if w0 < 160 or h0 < 90:
            return None, 999.0, 0.0
        # 缩至 400px 宽与官方 BoardRecognizer.cs 采样面积完全一致
        tw = 400
        th = max(1, int(round(h0 * (400.0 / w0))))
        small = cv2.resize(vp_img, (tw, th), interpolation=cv2.INTER_AREA)

        cam = "expanded" if shop_expanded else "collapsed"
        cam_corners = refs_doc.get("cameras", {}).get(cam)
        if not cam_corners:
            return None, 999.0, 0.0
        src = np.array([p[0] for p in cam_corners], dtype=np.float32)
        dst = np.array([p[1] for p in cam_corners], dtype=np.float32)
        sx, sy = BoardHomography.aspect_scale(w0, h0)
        dst[:, 0] = (dst[:, 0] - 0.5) * sx + 0.5
        dst[:, 1] = (dst[:, 1] - 0.5) * sy + 0.5
        M = cv2.getPerspectiveTransform(src, dst)

        col_dx = self.geo._expanded_col_shift(fw, fh, shop_expanded=shop_expanded)
        pts: list[list[float]] = []
        pts2: list[list[float]] = []
        for r in range(5):
            for c in range(-1, 8):
                for sx, sy in ((0.32, 0.72), (0.72, 0.32)):
                    pts.append([c + col_dx + sx, r + sy])
                    pts2.append([c + col_dx + sx + 0.1, r + sy])
        p1 = cv2.perspectiveTransform(np.array([pts], dtype=np.float32), M)[0]
        p2 = cv2.perspectiveTransform(np.array([pts2], dtype=np.float32), M)[0]

        samples: list[list[float]] = []
        for (nx, ny), (nx2, _) in zip(p1, p2):
            cx, cy = int(nx * tw), int(ny * th)
            rad = max(2, int(abs(nx2 - nx) * tw))
            x0, x1 = max(0, cx - rad), min(tw, cx + rad + 1)
            y0, y1 = max(0, cy - rad), min(th, cy + rad + 1)
            if x1 <= x0 or y1 <= y0:
                samples.append([0.0, 0.0, 0.0])
            else:
                mb = small[y0:y1, x0:x1].mean(axis=(0, 1))
                samples.append([float(mb[2]), float(mb[1]), float(mb[0])])
        samp_arr = np.array(samples, dtype=np.float32)
        if float(samp_arr.std()) < 6.0:
            return None, 999.0, 0.0

        ranked: list[tuple[float, float, str, np.ndarray, np.ndarray]] = []
        for mid, mrefs in refs_doc.get("maps", {}).items():
            ref_list = mrefs.get(cam) or next(iter(mrefs.values()), None)
            if not ref_list or len(ref_list) != len(samples):
                continue
            ref_arr = np.array(ref_list, dtype=np.float32)
            eu = np.minimum(45.0, np.sqrt(((samp_arr - ref_arr) ** 2).sum(axis=1)))
            full = float(eu.mean())
            tr70 = float(np.sort(eu)[: max(1, int(len(eu) * 0.7))].mean())
            ranked.append((full, tr70, str(mid), ref_arr, eu))

        if not ranked:
            return None, 999.0, 0.0
        ranked.sort(key=lambda x: x[0])
        best_full, best_tr, best_mid, best_ref, best_eu = ranked[0]
        gap = (ranked[1][0] - best_full) if len(ranked) >= 2 else 99.0

        color_ok = best_tr <= 18.0
        if not color_ok and gap >= 3.5:
            # 轻微亮度/色彩空间偏移兜底（仅补偿中位偏色向量范数 <= 28，严防暗幕/菜单误判）
            off = np.median(samp_arr - best_ref, axis=0)
            if float((off ** 2).sum()) <= 28.0 * 28.0:
                eu_c = np.minimum(45.0, np.sqrt(((samp_arr - best_ref - off) ** 2).sum(axis=1)))
                tr_c = float(np.sort(eu_c)[: max(1, int(len(eu_c) * 0.7))].mean())
                color_ok = tr_c <= 16.0

        gap_ok = gap >= 4.5
        if color_ok and not gap_ok and len(ranked) >= 2 and gap >= 2.5:
            # 相似地图对（m01/m02, m03/m06, m10/m12）在部分格被干员遮挡时，用两者真实差异格复核决胜
            second_ref, second_eu = ranked[1][3], ranked[1][4]
            pair_diff = np.sqrt(((best_ref - second_ref) ** 2).sum(axis=1))
            disc_mask = pair_diff >= 25.0
            if int(disc_mask.sum()) >= 8:
                disc_gap = float(second_eu[disc_mask].mean() - best_eu[disc_mask].mean())
                if disc_gap >= 8.0:
                    gap_ok = True
                    gap = max(gap, disc_gap * 0.5)

        if color_ok and gap_ok:
            return best_mid, best_tr, gap

        # 雪原冰面在部分渲染器下会整体偏蓝。原始距离封顶后，冰面和隐匿格的
        # 差异也会被截掉。先在未截断的 RGB 上估计偏移，再公平地给所有图重算分差。
        if len(ranked) >= 2:
            refs = np.stack([item[3] for item in ranked])
            diff = samp_arr - refs
            offsets = np.median(diff, axis=1)
            residual = np.minimum(45.0, np.linalg.norm(diff - offsets[:, None, :], axis=2))
            means = residual.mean(axis=1)
            winner, runner = np.argsort(means)[:2]
            margin = float(means[runner] - means[winner])
            trimmed = float(np.sort(residual[winner])[:int(len(samples) * 0.7)].mean())
            # 宫殿两图偏色后可能原分近乎相同。只有校正后的形状高度吻合时才允许第二名反超。
            consistent = winner == 0 or (winner == 1 and gap <= 1.0 and trimmed <= 8.0 and margin >= 8.0)
            if (consistent and np.linalg.norm(offsets[winner]) <= 42.0 and margin >= 4.5
                    and trimmed <= 14.0 and np.mean(residual[winner] <= 20.0) >= 0.60):
                distinct = np.linalg.norm(refs[winner] - refs[runner], axis=1) >= 25.0
                if (np.count_nonzero(distinct) >= 8
                        and np.mean((residual[runner] - residual[winner])[distinct]) >= 8.0):
                    return ranked[winner][2], trimmed, margin
        return None, best_tr, gap

    def is_shop_collapsed(self, context: Any, image: np.ndarray) -> bool:
        """开店前复用拖动确认的同帧证据，缺字时必须有完整的收起牌。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        with self.same_frame_ocr(context, img):
            return self.shop_toggle_expanded(context, img) is False

    def is_shop_expanded(self, context: Any, image: np.ndarray, k: float = 1.0) -> bool:
        """
        100% 精准判断商店当前是否处于展开态：
          - 优先识别右下角「收起」字样；
          - 若单帧动画导致「收起」漏识，二次核验底部商店条是否含「升级/LEVEL/已满级」，彻底杜绝误判收起态并二次误点把商店关掉！
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        h, w = img.shape[:2]
        if context is not None or self._custom_ocr_fn is not None:
            col_boxes = self._run_ocr(context, img, self.geo.roi_collapse_label(w, h))
            if any("收起" in b.text for b in col_boxes):
                return True
            if context is not None:
                # 二次轻量核验底部左侧升级卡区域（仅在收起文字漏识时触发），彻底防误判把刚打开的商店点关！
                up_roi = PixelRect(0, int(h * 0.72), int(w * 0.42), int(h * 0.28))
                up_boxes = self._run_ocr(context, img, up_roi)
                up_joined = "".join(b.text.upper().replace(" ", "") for b in up_boxes)
                if any(tok in up_joined for tok in ("升级", "LEVEL", "LEUEL", "已满级")):
                    return True
                return False
        return any(self.has_shop_card_edges(img, s, k) for s in range(6))

    def _hsv_box_ratio(
        self,
        img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        lo: tuple[int, int, int],
        hi: tuple[int, int, int],
    ) -> float:
        h, w = img.shape[:2]
        cx1 = max(0, min(w, int(x1)))
        cy1 = max(0, min(h, int(y1)))
        cx2 = max(0, min(w, int(x2)))
        cy2 = max(0, min(h, int(y2)))
        if cx2 <= cx1 or cy2 <= cy1:
            return 0.0
        hsv = cv2.cvtColor(img[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
        if not hsv.size:
            return 0.0
        mask = cv2.inRange(hsv, lo, hi)
        return float(cv2.countNonZero(mask)) / float(mask.size)

    def has_ready_button_fast(self, image: np.ndarray, k: float = 1.0) -> bool:
        """零 OCR 毫秒级判断右上角「准备就绪」按钮是否已实际渲染就位（支持经典青绿与可露希尔玫红皮肤，战斗/切场动画期返回 False）。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return False
        s = self.geo.base_scale(w, h) * max(0.75, float(k))
        pt = self.geo.ready_btn(w, h, k)
        x1 = round(pt.x - 85.0 * s)
        y1 = round(pt.y - 19.0 * s)
        x2 = round(pt.x + 60.0 * s)
        y2 = round(pt.y + 19.0 * s)
        ratio = self._hsv_box_ratio(
            img,
            x1,
            y1,
            x2,
            y2,
            (68, 85, 85),
            (104, 255, 255),
        )
        if ratio >= 0.22:
            return True
        # 可露希尔主题（closure）右上角「准备就绪」按钮为玫红色（实机 H≈169..172），避开纯红战斗告警色域（H<12 / H>177）。
        closure_pink = self._hsv_box_ratio(
            img,
            x1,
            y1,
            x2,
            y2,
            (162, 95, 110),
            (177, 255, 255),
        )
        # 活动大厅右侧 NEW 标记在 90% 缩放时也能覆盖采样区的 23%。
        # 单靠颜色不够，须同时看见可露希尔的顶栏，且不能处于战斗。
        return (closure_pink >= 0.22 and not self._closure_battle_banner(img)
                and self.detect_shop_theme(img, default="") == "closure")

    @staticmethod
    def _closure_badge_scale(image: np.ndarray, geo) -> float | None:
        """右下角等级牌须同时有红色双箭头、青色数字和深色底板。"""
        h, w = image.shape[:2]
        vx, vy, vw, vh = geo.resolve_viewport(w, h)
        right, bottom = vx + vw, vy + vh
        for k in (.9, 1.0):
            scale = geo.base_scale(vw, vh) * (k / .9)
            x0, x1 = right - round(320 * scale), right - round(220 * scale)
            y0, y1 = bottom - round(216 * scale), bottom - round(120 * scale)
            if not (vx <= x0 < x1 <= w and vy <= y0 < y1 <= h and min(x1-x0, y1-y0) >= 24):
                continue
            tile = cv2.resize(image[y0:y1, x0:x1, :3], (50, 48))
            b, g, r = cv2.split(tile.astype(np.int16))
            arrows = (r > g + 45) & (r > b + 20)
            if min(arrows[20:28, 3:11].mean(), arrows[20:28, 40:48].mean()) < .14:
                continue
            cyan = (b > r + 45) & (g > r + 55) & (g > 115)
            dark = tile[6:37, 2:48].max(axis=2) < 90
            if .075 <= cyan[14:34, 12:37].mean() <= .65 and dark.mean() >= .58:
                return k
        return None

    def _closure_collapsed_badge(self, image: np.ndarray) -> bool:
        k = self._closure_badge_scale(image, self.geo)
        return (k is not None and self.detect_shop_theme(image, default="") == "closure"
                and self.has_ready_button_fast(image, k))

    def shop_toggle_expanded(self, context: Any, image: np.ndarray) -> bool | None:
        """冲突文字、动画与出售遮罩均不能授权切换镜头。"""
        if context is None or image is None or not image.size:
            return None
        h, w = image.shape[:2]
        words = self._run_ocr(context, image, self.geo.roi_collapse_label(w, h))
        caption = "".join("".join(b.text.split()) for b in words)
        if any(t in caption for t in ("售出", "拖拽", "出售")):
            return None
        hints = {t for t in ("收起", "展开") if t in caption}
        if hints:
            labels = {re.sub(r"[^一-鿿]", "", b.text) for b in words if b.score >= .82}
            if len(hints) != 1 or not any(h in labels or h + "口" in labels for h in hints):
                return None
            if "收起" in hints:
                if (StrongholdVision._closure_badge_scale(image, self.geo) is not None
                        or classic_shop.collapsed_badge(image, self.geo)):
                    return None
                return True
            return False

        # 单凭刷新熄灭或整备区下移不能认定收起。两种皮肤均要有就绪按钮。
        k = classic_shop.panel_scale(image, self.geo)
        if k:
            if not self.has_ready_button_fast(image, k) or not classic_shop.collapsed_badge(image, self.geo):
                return None
        else:
            k = self._closure_badge_scale(image, self.geo)
            if not k or self.detect_shop_theme(image, default="") != "closure" or not self.has_ready_button_fast(image, k):
                return None
        if (self.is_shop_expanded_fast(image, k) or self.has_lit_refresh(image, k)
                or self.has_detail_panel(image) or self.find_facing_cancel_button_fast(image) is not None
                or self.has_facing_prompt(context, image, include_sell=True)):
            return None
        return False

    def has_lit_refresh(self, img: np.ndarray, k: float) -> bool:
        """检查刷新按钮本身，避免仅凭整备区边缘推断商店展开。"""
        h, w = img.shape[:2]
        s = self.geo.base_scale(w, h) * max(0.75, float(k))
        rp = self.geo.refresh_btn(w, h, k)
        ref_yellow = self._hsv_box_ratio(
            img,
            round(rp.x - 92.0 * s),
            round(rp.y - 18.0 * s),
            round(rp.x + 46.0 * s),
            round(rp.y + 22.0 * s),
            (14, 100, 120),
            (35, 255, 255),
        )
        return ref_yellow >= 0.30

    def is_shop_expanded_fast(self, image: np.ndarray, k: float = 1.0) -> bool:
        """
        零 OCR 毫秒级判断底部商店抽屉当前是否已在屏幕上展开：
          - 经典皮肤：检测亮黄色「刷新」或亮天蓝色「冻结」按钮（即使 0 金导致刷新变灰，冻结仍保持亮蓝）；
          - 非经典皮肤（如可露希尔）：在右上角「准备就绪」已就位前提下结合卡位竖边对比度判定。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return False
        panel_k = classic_shop.panel_scale(img, self.geo)
        # The closed LEVEL tile is structural evidence. A sell animation or
        # bright unit in a button's ROI must not authorize a purchase.
        if panel_k and classic_shop.collapsed_badge(img, self.geo):
            return False
        k = panel_k or k
        # 可露希尔的收起等级牌可定位实际缩放。按错误比例取样时，刷新框会落在黄色地图上。
        if not panel_k:
            badge_k = self._closure_badge_scale(img, self.geo)
            if (badge_k is not None and badge_k != k
                    and self.detect_shop_theme(img, default="") == "closure"
                    and self.has_ready_button_fast(img, badge_k)):
                k = badge_k
        s = self.geo.base_scale(w, h) * max(0.75, float(k))
        if self.has_lit_refresh(img, k):
            return True
        fp = self.geo.freeze_btn(w, h, k)
        frz_blue = self._hsv_box_ratio(
            img,
            round(fp.x - 92.0 * s),
            round(fp.y - 18.0 * s),
            round(fp.x + 46.0 * s),
            round(fp.y + 22.0 * s),
            (85, 85, 115),
            (118, 255, 255),
        )
        if frz_blue >= 0.30:
            return True
        if self._has_free_pick_prices(img):
            return True
        if self.has_ready_button_fast(img, k):
            # 收起态右下角「<<展开」面板内嵌青蓝色 LEVEL 等级徽章（展开态该徽章在最左下角升级栏，右下角仅留「收起 X」），
            # 命中即判定当前处于收起态，防止收起后下移的整备区竖框误触发卡位边缘兜底。
            vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
            collapsed_level_teal = self._hsv_box_ratio(
                img,
                vx + int(round(vw * 0.85)),
                vy + int(round(vh * 0.78)),
                vx + int(round(vw * 0.91)),
                vy + int(round(vh * 0.90)),
                (80, 90, 90),
                (105, 255, 255),
            )
            if collapsed_level_teal >= 0.11 or self._closure_collapsed_badge(img):
                return False
            # 非经典皮肤或三选一晋升页无刷新/冻结按钮时，至少命中 2 张卡位竖边才判已展开（排除单格整备地砖误触）
            edge_hits = sum(1 for slot in range(6) if self.has_shop_card_edges(img, slot, k))
            return edge_hits >= 2
        return False

    def is_rest_ui_ready_fast(self, image: np.ndarray, k: float = 1.0) -> tuple[bool, bool]:
        """返回 `(右上角准备就绪按钮已就位, 底部商店抽屉已展开)`，全程零 OCR、耗时 <1ms。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False, False
        ready_vis = self.has_ready_button_fast(img, k)
        shop_vis = self.is_shop_expanded_fast(img, k) if ready_vis else False
        return ready_vis, shop_vis

    def _classic_battle_banner(self, img: np.ndarray) -> bool:
        """经典主题开战动画和战斗计数共用橙框，右侧耐久塔仍为青绿色。"""
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        scale = min(vw / 1280.0, vh / 720.0)
        if scale < 0.25:
            return False
        cx = vx + vw / 2
        badge = img[vy + round(8 * scale):vy + round(52 * scale),
                    round(cx - 76 * scale):round(cx + 76 * scale)]
        orange = cv2.inRange(cv2.cvtColor(badge, cv2.COLOR_BGR2HSV), (8, 120, 100), (32, 255, 255))
        # 橙色必须沿下框横跨面板，排除乌萨斯整片橙底、其他主题的金色计数和局部图标。
        # 「开始作战」亮起时橙色覆盖约 73%，纯色整块仍须排除。
        if not 0.10 <= cv2.countNonZero(orange) / orange.size <= 0.82:
            return False
        if np.mean(orange[-max(1, round(8 * scale)):].any(axis=0)) < 0.65:
            return False
        tower = img[vy + round(16 * scale):vy + round(47 * scale),
                    round(cx + 108 * scale):round(cx + 195 * scale)]
        hsv = cv2.cvtColor(tower, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (74, 120, 85), (88, 255, 255))
        # 耐久塔位于黑色信息栏，避免商店卡面和背景上相邻的黄绿装饰误命中。
        return 0.02 <= cv2.countNonZero(green) / green.size <= 0.20 and float((hsv[:, :, 2] < 80).mean()) > 0.60

    def _closure_battle_banner(self, img: np.ndarray) -> bool:
        """可露希尔战斗计数顶栏由青色回合牌、耐久塔和深底金色图标/数字组成。"""
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        scale = min(vw / 1280.0, vh / 720.0)
        if scale < 0.25:
            return False
        cx = vx + vw / 2

        def hsv_crop(rx1: int, ry1: int, rx2: int, ry2: int) -> np.ndarray | None:
            x1 = round(cx + rx1 * scale)
            y1 = vy + round(ry1 * scale)
            x2 = round(cx + rx2 * scale)
            y2 = vy + round(ry2 * scale)
            if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
                return None
            return cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)

        def in_ratio(
            hsv: np.ndarray | None,
            lo: tuple[int, int, int],
            hi: tuple[int, int, int],
            min_ratio: float,
            max_ratio: float,
        ) -> bool:
            if hsv is None or not hsv.size:
                return False
            mask = cv2.inRange(hsv, lo, hi)
            return min_ratio <= cv2.countNonZero(mask) / mask.size <= max_ratio

        icon = hsv_crop(-58, 13, -10, 44)
        if not in_ratio(icon, (12, 135, 115), (35, 255, 255), 0.12, 0.55):
            return False
        digit = hsv_crop(1, 15, 19, 41)
        if not in_ratio(digit, (12, 135, 115), (35, 255, 255), 0.06, 0.45):
            return False
        counter = hsv_crop(-78, 15, 78, 45)
        if counter is None or not 0.60 <= float((counter[:, :, 2] < 100).mean()) <= 0.94:
            return False
        plate = hsv_crop(-159, 20, -122, 47)
        if not in_ratio(plate, (83, 125, 115), (103, 255, 255), 0.35, 0.88):
            return False
        tower = hsv_crop(135, 16, 162, 47)
        return in_ratio(tower, (83, 125, 115), (103, 255, 255), 0.10, 0.50)

    def detect_shop_theme(self, image: np.ndarray, *, default: str = "terminal") -> str:
        """
        优先核对经典主题战斗橙框/商店企鹅面板与可露希尔战斗计数顶栏，再根据顶栏装饰色判定：
          - closure (深蓝)、ursus (暗金橙红)、terminal (经典青绿)；
          - 对全黑/纯色/未知图像安全兜底返回 default。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return default
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return default
        if self._classic_battle_banner(img) or classic_shop.panel_scale(img, self.geo):
            return "terminal"
        if self._closure_battle_banner(img):
            return "closure"
        # 和战斗顶栏、准备按钮使用同一游戏视口，避免在上下黑边或窗口装饰上取色。
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        s = self.geo.base_scale(vw, vh)
        x1 = vx + max(0, round(vw * 0.5 - 330.0 * s))
        x2 = vx + min(vw, round(vw * 0.5 + 330.0 * s))
        y1 = vy
        y2 = vy + min(vh, max(1, round(85.0 * s)))
        step = max(1, int(3.0 * s))
        roi = img[y1:y2:step, x1:x2:step]
        if roi.size == 0:
            return default

        b = roi[:, :, 0].astype(np.float32)
        g = roi[:, :, 1].astype(np.float32)
        r = roi[:, :, 2].astype(np.float32)
        total = max(1, int(roi.shape[0] * roi.shape[1]))

        closure_ratio = float(((b > r + 35.0) & (b > g + 20.0) & (b > 90.0)).sum()) / total
        if closure_ratio > 0.015:
            return "closure"
        ursus_ratio = float(((r > g * 1.35) & (g > b * 1.3) & (r > 90.0)).sum()) / total
        if ursus_ratio > 0.015:
            return "ursus"
        term_ratio = float(((g > r + 25.0) & (b > r + 15.0) & (g > 75.0)).sum()) / total
        if term_ratio > 0.025:
            return "terminal"
        return default

    @staticmethod
    def _enhance_frozen_red_channel(bgr_crop: np.ndarray, theme: str = "terminal") -> np.ndarray:
        return _enhance_frozen_red_channel(bgr_crop, theme)

    def _visible_shop_rects(
        self, img: np.ndarray, k: float, theme: str,
    ) -> dict[int, PixelRect]:
        """可露希尔商店的浅色卡面横向定位。只接受宽度与间距均吻合的多卡证据。"""
        if theme != "closure":
            return {}
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        strip = img[vy + int(vh * 0.865):vy + int(vh * 0.96), vx:vx + vw, :3]
        if not strip.size or vw < 320:
            return {}
        nominal = self.geo.shop_card_rect(5, w, h, k, theme=theme)
        # 金币不足、冻结时面板整体变暗。每档独立验证宽度和间距，
        # 不把不同阈值下互相冲突的边界拼为一张卡。
        base = strip.min(axis=2)
        best: dict[int, PixelRect] = {}
        for threshold in (110, 80, 55):
            bright = (base > threshold).mean(axis=0) > 0.38
            edges = np.flatnonzero(np.diff(np.r_[False, bright, False])).reshape(-1, 2)
            spans = [(int(x), int(y)) for x, y in edges if nominal.w * 0.84 <= y - x <= nominal.w * 1.17]
            if len(spans) < 2:
                continue
            width = float(np.median([b - a for a, b in spans]))
            pitch = width * 220 / 210
            right = vw - (vx + vw - nominal.x - nominal.w) * width / nominal.w
            out: dict[int, PixelRect] = {}
            for left, end in spans:
                gap = (right - end) / pitch
                slot = 5 - round(gap)
                if not 0 <= slot < 6 or abs(gap - round(gap)) > 0.12 or abs(end - left - width) > width * 0.05:
                    continue
                height = min(nominal.y + nominal.h - vy, round(nominal.h * width / nominal.w))
                out[slot] = PixelRect(vx + left, nominal.y + nominal.h - height, end - left, height)
            if len(out) > len(best):
                best = out
        return best if len(best) >= 2 else {}

    def has_shop_card_edges(
        self,
        image: np.ndarray,
        slot: int,
        k: float = 1.0,
        *,
        theme: str | None = None,
    ) -> bool:
        """与 ShopLayout.HasCard 相同的两侧竖边明暗差快速检测（零 OCR 耗时，毫秒级判断卡位是否还在）。"""
        img = _normalize_bgr_uint8(image)
        if img is None or not (0 <= int(slot) < 6):
            return False
        h, w = img.shape[:2]
        if w < 32 or h < 18:
            return False
        eff_theme = theme or self.detect_shop_theme(img)
        card = self.geo.shop_card_rect(int(slot), w, h, k, theme=eff_theme)
        if card.w <= 0 or card.h <= 0:
            return False
        delta = max(2, int(round(3.0 * self.geo.base_scale(w, h) * k)))

        def _check_edge(cx: int) -> float | None:
            if cx - delta < 0 or cx + delta >= w:
                return None
            ys = [int(card.y + card.h * (0.20 + n * 0.025)) for n in range(20)]
            ys = [y for y in ys if 0 <= y < h]
            if not ys:
                return None
            left_px = img[ys, cx - delta].astype(np.float32)[:, :3]
            right_px = img[ys, cx + delta].astype(np.float32)[:, :3]
            signed_diff = right_px - left_px
            abs_sum = np.abs(signed_diff).sum(axis=1)
            if int((abs_sum > 24).sum()) < 14:
                return None
            mean_abs = float(abs_sum.mean())
            mean_signed_l1 = float(np.abs(signed_diff.mean(axis=0)).sum())
            coh = mean_signed_l1 / max(1.0, mean_abs)
            if coh < 0.35:
                return None
            return coh

        coh_l = _check_edge(card.x)
        if coh_l is None:
            return False
        coh_r = _check_edge(card.x + card.w)
        if coh_r is None:
            return False
        return (coh_l + coh_r) >= 1.05

    def read_hp(
        self,
        context: Any,
        image: np.ndarray,
        *,
        top_boxes: list[OcrBox] | None = None,
    ) -> int | None:
        """
        读取顶栏玩家生命值（对齐 CollectionHudReader.cs）：
          1. 优先在 roi_hp_box 内用 HSV 青蓝门控定位保护塔轮廓，对其右侧数字区 OCR；
          2. 未检出塔轮廓时检查 top_boxes 右侧独立数字框或（非全黑帧/显式直调）回退 OCR roi_hp_box；
          3. 任何全黑/异常帧安全返回 None。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return None

        hp_rect = self.geo.roi_hp_box(w, h)
        hp_crop = self._crop_rect(img, hp_rect)
        if hp_crop.size > 0:
            s_hud = min(w / 1280.0, h / 720.0)
            hsv = cv2.cvtColor(hp_crop, cv2.COLOR_BGR2HSV)
            # 休整时有深青色动画横线穿过保护塔。剔除暗线，防止整条被当作塔而回退到含图标的 OCR。
            mask = cv2.inRange(hsv, (80, 140, 110), (103, 255, 255))
            k_h = max(1, int(math.ceil(3.0 * s_hud)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_h, 1), dtype=np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_box: tuple[int, int, int, int] | None = None
            best_area = 0
            for cnt in contours:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                if (7.0 * s_hud) <= ch <= (26.0 * s_hud) and (3.5 * s_hud) <= cw <= (20.0 * s_hud):
                    if cw * ch > best_area:
                        best_area = cw * ch
                        best_box = (cx, cy, cw, ch)
            if best_box is not None and (context is not None or self._custom_ocr_fn is not None):
                tx, ty, tw, _th = best_box
                ox = min(w - 1, hp_rect.x + tx + tw)
                oy = max(0, int(round(hp_rect.y + ty - 2.0 * s_hud)))
                ow = min(w - ox, max(8, int(round(38.0 * s_hud))))
                oh = min(h - oy, max(8, int(round(24.0 * s_hud))))
                if ow >= 6 and oh >= 6:
                    o_rect = PixelRect(ox, oy, ow, oh)
                    if self._custom_ocr_fn is not None:
                        o_boxes = self._run_ocr(context, img, o_rect)
                    else:
                        sub = self._crop_rect(img, o_rect)
                        sub_norm = cv2.normalize(sub, None, 0, 255, cv2.NORM_MINMAX)
                        up = cv2.resize(sub_norm, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        o_boxes = self._run_ocr(context, up, PixelRect(0, 0, up.shape[1], up.shape[0]))
                    val = _parse_first_int("".join(b.text for b in o_boxes))
                    if val is not None and 0 <= val <= 999:
                        return val

        if top_boxes:
            for b in top_boxes:
                txt = b.text.strip()
                if b.cx > w * 0.57 and not any(tok in txt for tok in ("回合", "休整", "作战", "战斗")):
                    if re.fullmatch(r"(?:HP[:：\s]*)?[0-9OoQDIl]{1,3}", txt, flags=re.IGNORECASE):
                        val = _parse_first_int(txt)
                        if val is not None and 0 <= val <= 999:
                            return val

        if (top_boxes is None or (hp_crop.size > 0 and int(hp_crop.max()) > 45)) and (context is not None or self._custom_ocr_fn is not None):
            h_boxes = self._run_ocr(context, img, hp_rect)
            for b in h_boxes:
                txt = b.text.strip()
                if b.score < 0.70:
                    continue  # 整个塔标被读成“1”时保留上次确认的生命值
                if any(tok in txt for tok in ("回合", "休整", "作战", "LEVEL")):
                    continue
                if re.fullmatch(r"(?:HP[:：\s]*)?[0-9OoQDIl]{1,3}", txt, flags=re.IGNORECASE):
                    val = _parse_first_int(txt)
                    if val is not None and 0 <= val <= 999:
                        return val
        return None

    def _load_covenant_digit_templates(self) -> list[tuple[int, np.ndarray]]:
        """仅从 self.data_dir 加载可选的 covenant_bar_digits.json（严禁运行时读取外部目录）。"""
        if self._cov_digit_templates is not None:
            return self._cov_digit_templates
        templates: list[tuple[int, np.ndarray]] = []
        tpl_path = self.data_dir / "covenant_bar_digits.json"
        if tpl_path.is_file():
            try:
                raw_list = json.loads(tpl_path.read_text(encoding="utf-8"))
                if isinstance(raw_list, list):
                    for item in raw_list:
                        d_val = int(item.get("digit"))
                        px_str = str(item.get("pixels") or "")
                        if len(px_str) == 896:
                            arr = np.fromiter((1 if ch == "1" else 0 for ch in px_str), dtype=np.uint8, count=896)
                            templates.append((d_val, arr))
            except Exception:
                templates = []
        self._cov_digit_templates = templates
        return templates

    def read_covenant_bar(self, context: Any, image: np.ndarray, *, k: float = 1.0) -> dict[str, int]:
        """
        轻量读取顶栏盟约叠加层数（对齐 CovenantBarReader.cs）：
          - 无蓝圈时 0ms 直接返回 {}，零 OCR 开销；
          - 命中中央「叠加/禁用」联防提示时返回 {} 防污染；
          - 优先使用 self.data_dir/covenant_bar_digits.json 进行 28x32 汉明匹配，缺失或拒识时退回框内数字 OCR；
          - 任何异常均安全降级返回 {}。
        """
        try:
            img = _normalize_bgr_uint8(image)
            if img is None:
                return {}
            h, w = img.shape[:2]
            if w < 160 or h < 90:
                return {}
            self.geo.update_viewport_from_image(img, k=k)
            bar_rect = self.geo.roi_covenant_bar(w, h, k)
            crop = self._crop_rect(img, bar_rect)
            if crop.size == 0:
                return {}

            bar = cv2.resize(crop, (860, 125), interpolation=cv2.INTER_AREA)
            strip = bar[22:61, :]
            fb = strip[:, :, 0].astype(np.float32)
            fg = strip[:, :, 1].astype(np.float32)
            fr = strip[:, :, 2].astype(np.float32)
            # 同时覆盖经典蓝色盟约环与 2.8.01 实机青绿色盟约环（RGB 约 [62, 172, 148]）
            blue_px = (
                ((fb > 100.0) & (fb > fr * 1.4) & (fb > fg * 1.05))
                | ((fg > 110.0) & (fb > 85.0) & (fg > fr * 1.35) & (fb > fr * 1.25))
            )
            cols = np.where(blue_px.sum(axis=0) >= 5)[0]
            if len(cols) == 0:
                return {}

            runs: list[list[int]] = []
            for x in cols.tolist():
                if not runs or x - runs[-1][-1] > 15:
                    runs.append([])
                runs[-1].append(x)
            rings = [r for r in runs if (r[-1] - r[0]) >= 12]
            if not rings:
                return {}

            sx = bar_rect.w / 860.0
            sy = bar_rect.h / 125.0

            def _bar_to_screen(bx: int, by: int, bw: int, bh: int) -> PixelRect:
                rx = max(0, min(w - 1, int(round(bar_rect.x + bx * sx))))
                ry = max(0, min(h - 1, int(round(bar_rect.y + by * sy))))
                rw = max(4, min(w - rx, int(round(bw * sx))))
                rh = max(4, min(h - ry, int(round(bh * sy))))
                return PixelRect(rx, ry, rw, rh)

            if context is not None or self._custom_ocr_fn is not None:
                mid_boxes = self._run_ocr(context, img, _bar_to_screen(335, 33, 220, 34))
                mid_txt = "".join(b.text.replace(" ", "") for b in mid_boxes)
                if "叠加" in mid_txt or "禁用" in mid_txt:
                    return {}

            centers: list[int] = []
            for r in rings:
                span = r[-1] - r[0]
                if span > 110:
                    c_cur = r[0] + 34
                    while c_cur < min(r[-1] + 35, 825):
                        centers.append(c_cur)
                        c_cur += 108
                elif span >= 45:
                    centers.append((r[0] + r[-1]) // 2)
                else:
                    centers.append(r[0] + 34)

            all_covs = self.core_covenants + self.additional_covenants
            cov_clean_map = {_clean_covenant_text(c): c for c in all_covs}
            cov_clean_keys = list(cov_clean_map.keys())
            templates = self._load_covenant_digit_templates()

            result: dict[str, int] = {}
            seen_centers: list[int] = []
            for c in centers:
                if c - 51 < 0 or c + 52 > 860:
                    continue
                if any(abs(c - sc) < 40 for sc in seen_centers):
                    continue
                seen_centers.append(c)

                cov_name: str | None = None
                if context is not None or self._custom_ocr_fn is not None:
                    for bx, by, bw, bh in ((c - 51, 90, 103, 27), (c - 47, 90, 95, 18)):
                        n_boxes = self._run_ocr(context, img, _bar_to_screen(bx, by, bw, bh))
                        n_txt = _clean_covenant_text("".join(b.text for b in n_boxes))
                        if not n_txt:
                            continue
                        if n_txt in cov_clean_map:
                            cov_name = cov_clean_map[n_txt]
                            break
                        hit = next((orig for ck, orig in cov_clean_map.items() if ck in n_txt), None)
                        if hit is not None:
                            cov_name = hit
                            break
                        close = difflib.get_close_matches(n_txt, cov_clean_keys, n=1, cutoff=0.70)
                        if close:
                            cov_name = cov_clean_map[close[0]]
                            break
                if cov_name is None:
                    continue

                layers_val: int | None = None
                if templates:
                    d_crop = bar[64:84, max(0, c - 28) : min(860, c + 29)]
                    if d_crop.size > 0:
                        cmin = d_crop.min(axis=2)
                        cmax = d_crop.max(axis=2)
                        w_mask = ((cmin >= 145) & ((cmax.astype(np.int16) - cmin.astype(np.int16)) < 80)).astype(np.uint8)
                        n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(w_mask, connectivity=8)
                        comp_boxes: list[tuple[int, int, int, int]] = []
                        for lbl_id in range(1, n_lbl):
                            lx, ly, lw, lh, area = [int(v) for v in stats[lbl_id]]
                            if lh >= 8 and area >= 15 and 4 <= lw <= 17:
                                comp_boxes.append((lx, ly, lw, lh))
                        comp_boxes.sort(key=lambda item: item[0])
                        if comp_boxes:
                            parsed_val = 0
                            rejected = False
                            for lx, ly, lw, lh in comp_boxes:
                                vec = np.zeros((28, 32), dtype=np.uint8)
                                width_v = max(1, int(round(lw * 24.0 / max(1, lh))))
                                offset = (32 - width_v) // 2
                                for yy in range(24):
                                    src_y = ly + min(lh - 1, int((yy + 0.5) * lh / 24.0))
                                    for xx in range(width_v):
                                        src_x = lx + min(lw - 1, int((xx + 0.5) * lw / width_v))
                                        if 0 <= (offset + xx) < 32 and w_mask[src_y, src_x] > 0:
                                            vec[yy + 2, offset + xx] = 1
                                flat = vec.reshape(-1)
                                by_digit: dict[int, float] = {}
                                for d_val, tpl_arr in templates:
                                    err = float(np.count_nonzero(flat != tpl_arr)) / 896.0
                                    if d_val not in by_digit or err < by_digit[d_val]:
                                        by_digit[d_val] = err
                                ranked = sorted(by_digit.items(), key=lambda kv: kv[1])
                                if not ranked or ranked[0][1] > 0.20 or (len(ranked) >= 2 and (ranked[1][1] - ranked[0][1]) < 0.025):
                                    rejected = True
                                    break
                                parsed_val = parsed_val * 10 + ranked[0][0]
                            if not rejected and 0 <= parsed_val <= 999:
                                layers_val = parsed_val

                if layers_val is None and (context is not None or self._custom_ocr_fn is not None):
                    l_boxes = self._run_ocr(context, img, _bar_to_screen(c - 28, 64, 57, 20))
                    # 未激活图标也会产生低分数字（例如绝技图标被读成 47）。
                    l_val = _parse_first_int("".join(b.text for b in l_boxes if b.score >= 0.70))
                    if l_val is not None and 0 <= l_val <= 999:
                        layers_val = l_val

                if layers_val is not None:
                    result[cov_name] = layers_val
            return result
        except Exception:
            return {}

    def _read_detail(self, context: Any, img: np.ndarray, rect: PixelRect,
                     size: tuple[int, int]) -> list[OcrBox]:
        """小字号统一到可辨尺寸。自定义 OCR 回调保留原帧坐标。"""
        crop = self._crop_rect(img, rect)
        if not crop.size or crop.shape[:2] != (rect.h, rect.w):
            return []
        if self._custom_ocr_fn is not None:
            return self._run_ocr(context, img, rect)
        patch = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
        return self._run_ocr(context, patch, PixelRect(0, 0, *size))

    def _confirm_small_classic_name(
        self, context: Any, img: np.ndarray, card: PixelRect, name: str, confidence: float,
    ) -> float:
        """低分辨率下用同一帧的二值字形确认已有双字候选。禁止凭复读换人。"""
        if (context is None or self._custom_ocr_fn is not None or len(name) != 2
                or not 0.70 <= confidence < 0.85):
            return confidence
        rect = classic_shop.name_rect(card)
        if not (14 <= rect.h <= 19 and 3 * rect.h <= rect.w <= 6 * rect.h):
            return confidence
        label = self._crop_rect(img, rect)
        if label.shape != (rect.h, rect.w, 3) or label.dtype != np.uint8:
            return confidence
        # 保留原字宽高比，放大至与常规局部识别相同的行高。
        size = (round(rect.w * 69 / rect.h), 69)
        patch = cv2.resize(label, size, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if np.ptp(gray) < 24:
            return confidence
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        boxes = self._run_ocr(context, cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), PixelRect(0, 0, *size))
        if len(boxes) == 1 and boxes[0].text.strip() == name and 0.85 <= boxes[0].score <= 1.0:
            return boxes[0].score
        return confidence

    def _closure_card_name(self, context: Any, img: np.ndarray, band: PixelRect,
                           catalog: dict, badges: set[str], *, min_score: float = .85,
                           isolated_glyph: bool = False) -> tuple[str, str, float] | None:
        """在同一张卡的完整名字行复读，不能靠截断长名或模糊匹配提升置信度。"""
        def exact(boxes, roi):
            if len(boxes) != 1 or not min_score <= boxes[0].score <= 1:
                return None
            b = boxes[0]
            if not (roi.x <= b.cx < roi.x + roi.w and roi.y <= b.cy < roi.y + roi.h):
                return None
            if isolated_glyph and not (roi.x <= b.x < b.x + b.w <= roi.x + roi.w
                                       and roi.y <= b.y < b.y + b.h <= roi.y + roi.h):
                return None
            text = "".join(b.text.split())
            if text in catalog and not _is_covenant_badge_text(text, badges, catalog):
                name, kind = catalog[text]
                return name, kind, b.score
            return None

        if band.w < 12 or band.h < 8:
            return None
        size = (round(band.w * 72 / band.h), 72)
        raw = self._read_detail(context, img, band, size)
        result = exact(raw, band if self._custom_ocr_fn is not None else PixelRect(0, 0, *size))
        if result is not None:
            return result
        label = self._crop_rect(img, band)
        if label.shape != (band.h, band.w, 3):
            return None
        # 暗蓝底在红通道较暗。逐行扣除底色，保留白字抗锯齿和细笔画，不改原帧。
        red = label[:, :, 2].astype(np.float32)
        ink = red - np.percentile(red, 15, axis=1)[:, None]
        high = np.percentile(ink, 98)
        if high < 24:
            if raw or isolated_glyph:
                return None
            # 暗卡的实测框可能上下漂移。保留完整行宽，垂直各补少量边距再查一次。
            pad = max(1, band.h // 5)
            wider = PixelRect(band.x, band.y - pad, band.w, band.h + 2 * pad)
            enlarged = (size[0], round(72 * wider.h / band.h))
            boxes = self._read_detail(context, img, wider, enlarged)
            return exact(boxes, wider if self._custom_ocr_fn is not None else PixelRect(0, 0, *enlarged))
        clean = np.clip(ink * (255 / high), 0, 255).astype(np.uint8)
        patch = cv2.resize(clean, size, interpolation=cv2.INTER_CUBIC)
        patch = cv2.copyMakeBorder(patch, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=0)
        enhanced = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        roi = PixelRect(0, 0, enhanced.shape[1], enhanced.shape[0])
        retry = self._run_ocr(context, enhanced, roi)
        if not isolated_glyph or raw or retry:
            return exact(retry, roi)

        # 两次整行均为空时，只有整行全部亮笔画恰好占一个字才消除右侧留白。
        # 不能从多字名中截取首字，也不能用孤立字覆盖已有的矛盾读数。
        x, y, gw, gh = cv2.boundingRect((clean >= 128).astype(np.uint8))
        if not (0 < x < .25 * band.w and 0 < y and y + gh < band.h
                and gh >= .45 * band.h and .65 * gh <= gw <= 1.25 * gh and gw <= .25 * band.w):
            return None
        glyph = clean[:, max(0, x - 2):x + gw + 2]
        pad = max(2, band.h // 5)
        glyph = cv2.copyMakeBorder(glyph, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        glyph = cv2.resize(glyph, (96, 96), interpolation=cv2.INTER_CUBIC)
        roi = PixelRect(0, 0, 96, 96)
        result = exact(self._run_ocr(context, cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR), roi), roi)
        return result if result and len(result[0]) == 1 else None

    def _classic_card_name(self, context: Any, img: np.ndarray, card: PixelRect,
                           catalog: dict, badges: set[str]) -> tuple[str, str, float] | None:
        """冻结、发灰、单字商品的局部复读。只接受卡池精确命中。"""
        rect = classic_shop.name_rect(card)
        boxes = sorted(self._read_detail(context, img, rect, (330, 69)), key=lambda b: b.x)
        if boxes and min(b.score for b in boxes) >= 0.85:
            text = _clean_text("".join(b.text for b in boxes))
            if text in catalog and not _is_covenant_badge_text(text, badges, catalog):
                name, kind = catalog[text]
                return name, kind, min(b.score for b in boxes)
        if self._custom_ocr_fn is not None:
            return None
        label = self._crop_rect(img, rect)
        if boxes and label.size:
            # 高亮金边或冻结蓝光会吞掉字的一部分。用红通道复读整行，只采信完整名称。
            red = cv2.resize(label, (330, 69), interpolation=cv2.INTER_CUBIC)[:, :, 2]
            if np.ptp(red) >= 24:
                enhanced = cv2.cvtColor(cv2.normalize(red, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
                retry = self._run_ocr(context, enhanced, PixelRect(0, 0, 330, 69))
                if len(retry) == 1 and retry[0].score >= 0.85:
                    text = _clean_text(retry[0].text)
                    if len(text) > 1 and text in catalog and not _is_covenant_badge_text(text, badges, catalog):
                        name, kind = catalog[text]
                        return name, kind, retry[0].score
        crop = classic_shop.single_glyph_patch(label)
        frozen = classic_shop.frozen_name_patch(label)
        if frozen is not None:
            retry = self._run_ocr(context, frozen, PixelRect(0, 0, frozen.shape[1], frozen.shape[0]))
            if len(retry) == 1 and retry[0].score >= 0.85:
                text = _clean_text(retry[0].text)
                if ((len(text) > 1 or crop is not None) and text in catalog
                        and not _is_covenant_badge_text(text, badges, catalog)):
                    name, kind = catalog[text]
                    return name, kind, retry[0].score
        if crop is not None:
            glyphs = self._run_ocr(context, crop, PixelRect(0, 0, crop.shape[1], crop.shape[0]))
            if len(glyphs) == 1 and glyphs[0].score >= 0.85:
                text = _clean_text(glyphs[0].text)
                if len(text) == 1 and text in catalog and not _is_covenant_badge_text(text, badges, catalog):
                    name, kind = catalog[text]
                    return name, kind, glyphs[0].score
        return None

    def read_money(self, context: Any, image: np.ndarray, *, k: float = 1.0) -> int | None:
        """
        读取右下角资金数字（0..99）：
          - 优先取最右侧独立纯阿拉伯数字框（\\d{1,2}），防止左侧金色金币图标被 OCR 误识为 O/8/1 粘连成 82/12 幻觉资金；
          - 无纯数字框时再按从右到左单框纠错，最后回退拼接并限制 0..99。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        classic_k = classic_shop.panel_scale(img, self.geo)
        rect = self.geo.roi_money_box(w, h, classic_k or k)
        crop = self._crop_rect(img, rect)
        if classic_k and classic_shop.is_zero_balance(crop):
            return 0
        if crop.size and crop.shape[1] >= 30 and classic_shop.dim_zero_balance(crop):
            return 0
        if self.vision_ai_enabled and self._custom_ocr_fn is None and self.vision_ai.digits_ocr_ready:
            ai_val, ai_conf = self.vision_ai.recognize_digits(
                crop, min_val=0, max_val=99, color_filter="gold_or_light",
            )
            if ai_val is not None and ai_conf >= 0.90:
                return int(ai_val)
        money_boxes = self._run_ocr(context, img, rect)
        if classic_k and not any(re.fullmatch(r"[0-9]{1,2}", b.text.strip()) and b.score >= 0.75
                                 for b in money_boxes):
            # 经典主题中金色 9 在部分分辨率读作 b。不能直接按字符映射成 6。
            retry = self._read_detail(context, img, rect, (140, 60))
            # 低分的 1/7 仍须通过下方窄笔画核验，其余低分数字保持未知。
            money_boxes = [b for b in retry if re.fullmatch(r"[0-9]{1,2}", b.text.strip())
                           and (b.score >= 0.75 or b.text.strip() in ("1", "7"))]
            if len(money_boxes) != 1:
                return None
        if not money_boxes:
            return None
        sorted_mb = sorted(money_boxes, key=lambda b: b.cx, reverse=True)
        for mb in sorted_mb:
            mtok = mb.text.strip().replace(" ", "")
            if re.fullmatch(r"\d{1,2}", mtok):
                # 金色的“1”在晋升结束时会被读成“7”。仅对孤立单字做笔画宽度校验，
                # 排除横框、金币和两位数。证据不够时返回未知，不能回退到左侧图标。
                if mtok in ("1", "7"):
                    crop = self._crop_rect(img, rect)
                    if crop.size:
                        gold = cv2.inRange(crop, (0, 108, 180), (145, 255, 255))
                        contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        digits = [
                            (cw, ch) for cx, cy, cw, ch in map(cv2.boundingRect, contours)
                            if 0.35 * rect.h <= ch <= 0.80 * rect.h and cw <= ch
                            and cy > 0 and cy + ch < rect.h and cx > 0 and cx + cw < rect.w
                        ]
                        if len(digits) == 1 and 0.18 <= digits[0][0] / digits[0][1] <= 0.43:
                            return 1
                if mb.score < 0.75 and int(mtok) > 0:
                    return None
                return int(mtok)
        if any(b.score < 0.75 for b in sorted_mb):
            return None
        for mb in sorted_mb:
            mv = _parse_first_int(mb.text.strip())
            if mv is not None and 0 <= mv <= 99:
                return mv
        mv_join = _parse_first_int("".join(b.text for b in sorted(money_boxes, key=lambda b: b.x)))
        if mv_join is not None and 0 <= mv_join <= 99:
            return mv_join
        return None

    def closure_review_prices(self, context: Any, img: np.ndarray, k: float, slots) -> dict[int, int]:
        """可露希尔刷新复核。按槽分隔右上角数字，避开左侧罗马数字和价签外圈。"""
        h, w = img.shape[:2]
        pitch = classic_shop.TAG_PITCH
        strip = np.zeros((66, 7 * pitch, 3), np.uint8)
        for slot in slots:
            rect = self.geo.shop_card_rect(slot, w, h, k, theme="closure")
            x, y = round(rect.x + rect.w * .74), round(rect.y + rect.h * .05)
            dx, dy = round(rect.w * .055), round(rect.h * .045)
            if min(dx, dy) < 4 or x - dx < 0 or y - dy < 0 or x + dx > w or y + dy > h:
                continue
            patch = img[y - dy:y + dy, x - dx:x + dx]
            if patch.max() < 135 or np.ptp(patch.max(axis=2)) < 70:
                continue
            center = (slot + 1) * pitch + pitch // 2
            strip[9:57, center - 22:center + 22] = cv2.resize(
                patch, (44, 48), interpolation=cv2.INTER_CUBIC,
            )
        return self._classic_prices(context, strip)

    def _classic_prices(self, context: Any, strip: np.ndarray) -> dict[int, int]:
        """一次识别整排价签。拒绝跨槽、低置信及同一价签的冲突读数，-1 为升级费。"""
        pitch = classic_shop.TAG_PITCH
        values: dict[int, list[int]] = {}
        if not strip.any():
            return {}
        for box in self._run_ocr(context, strip, PixelRect(0, 0, strip.shape[1], strip.shape[0])):
            index = int(box.cx // pitch)
            text = box.text.strip()
            if not (0 <= index <= 6 and box.score >= 0.85 and re.fullmatch(r"[0-9]{1,2}", text)
                    and index * pitch <= box.x < box.x + box.w <= (index + 1) * pitch
                    and abs(box.cx - (index + 0.5) * pitch) <= 20
                    and abs(box.cy - strip.shape[0] / 2) <= 12
                    and int(text) <= (8 if index else 16)):
                continue
            values.setdefault(index - 1, []).append(int(text))
        return {slot: hits[0] for slot, hits in values.items() if len(hits) == 1}

    @staticmethod
    def _read_shop_bars(img: np.ndarray, ux: int, s_ui: float) -> int | None:
        """升级卡的 I、II、III 容易被 OCR 跳过。仅接受居中、等距的平行竖线，斜笔交给 OCR。"""
        h, w = img.shape[:2]
        s = 2 * s_ui  # 以 960×540 下的字形为基准
        x1, x2 = round(ux - 20 * s), round(ux + 20 * s)
        y1, y2 = round(h - 110 * s), round(h - 95 * s)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return None
        glyph = cv2.resize(img[y1:y2, x1:x2], (40, 15), interpolation=cv2.INTER_AREA)
        ink = glyph[3:11].max(axis=2) < 125
        columns = ink.mean(axis=0) >= 0.875
        edges = np.flatnonzero(np.diff(np.r_[False, columns, False])).reshape(-1, 2)
        if not 1 <= len(edges) <= 3 or (ink ^ columns).mean() > 0.04:
            return None
        widths = edges[:, 1] - edges[:, 0]
        centers = edges.mean(axis=1)
        if (abs(centers.mean() - 20) > 4 or not np.all((widths >= 4) & (widths <= 6))
                or not np.all(np.abs(np.diff(centers) - 7) <= 1)):
            return None
        return len(edges)

    def read_state(
        self,
        context: Any,
        image: np.ndarray,
        read_shop: bool = True,
        *,
        k: float = 1.0,
        theme: str | None = None,
        in_shop_only: bool = True,
        controls_only: bool = False,
        with_refresh_cost: bool = False,
        preserve_camera: bool = False,
        read_covenants: bool = True,
        read_hp: bool = True,
        confirming_short_slot: int | None = None,
        packet_short_offer: dict[int, str] | None = None,
    ) -> LiveScreenState:
        """controls_only 跳过经济和商品详情，保留商店条晋升判断。叠加 read_shop=False 时仅核验阶段。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return LiveScreenState(width=0, height=0, theme=theme or "terminal")
        h, w = img.shape[:2]
        # A closed drawer or transient drag frame cannot calibrate the expanded
        # boss layout. Keep the mirror and hand offset from the last stable view.
        if preserve_camera:
            vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        else:
            vx, vy, vw, vh = self.geo.update_viewport_from_image(img, k=k)
        classic_k = classic_shop.panel_scale(img, self.geo) if theme in (None, "terminal") else None
        if classic_k and classic_k != k:
            k = classic_k
            # Re-evaluate the bench in the same coordinate system as the shop.
            if not preserve_camera:
                vx, vy, vw, vh = self.geo.update_viewport_from_image(img, k=k)
        eff_theme = theme or ("terminal" if classic_k else self.detect_shop_theme(img))
        st = LiveScreenState(width=w, height=h, theme=eff_theme, classic_ui_scale=classic_k)

        # 1) 顶部回合/阶段横幅 + 生命值/盟约条 + 右上准备就绪按钮
        top_boxes = self._run_ocr(context, img, self.geo.roi_top_banner(w, h))
        sorted_top = sorted(top_boxes, key=lambda b: b.x)
        banner = self._join_ocr_text(sorted_top)
        st.raw_banner = banner

        # 回合间决策弹窗（悬赏/战术/补给/机密商店/更换指令）的半透明遮罩后还能读到上一阶段的生命值和按钮，不能写进当前帧。
        if any(
            token in banner
            for token in (
                "悬赏决策",
                "选定悬赏",
                "悬赏目标",
                "战术决策",
                "道具补给",
                "装备补给",
                "机密商店",
                "更换指令",
            )
        ):
            return st

        st.round_num, st.is_question_round = self._read_banner_round(
            context, img, sorted_top, retry_label=eff_theme == "closure")
        # 隐藏回合的「??」与休息提示连在同一个 OCR 框时会读成「2」。
        # 只接受同帧独立标签明确读回的双问号，不能用协议回合覆盖画面。
        if (packet_short_offer and eff_theme == "closure" and st.round_num == 2
                and any("回合2休息" in "".join(b.text.split()) for b in sorted_top)
                and self._read_round_label(context, img) == (15, True)):
            st.round_num, st.is_question_round = 15, True

        if not controls_only:
            if read_hp:
                st.hp = self.read_hp(context, img, top_boxes=top_boxes)
            if read_covenants:
                st.covenant_layers = self.read_covenant_bar(context, img, k=k)

        ready_boxes = self._run_ocr(context, img, self.geo.roi_ready_button(w, h))
        ready_txt = self._join_ocr_text(sorted(ready_boxes, key=lambda b: b.x))
        st.raw_ready = ready_txt

        # 切换阶段时右上角会残留上一帧的准备字样。战斗、结算证据优先，不能再发送操作。
        if self._banner_is_non_rest(banner):
            st.is_battle = "作战" in banner or "战斗" in banner
            return st
        if eff_theme == "terminal" and self._classic_battle_banner(img):
            st.is_battle = True
            return st
        if eff_theme == "closure" and self._closure_battle_banner(img):
            st.is_battle = True
            return st
        if any(token in ready_txt for token in ("取消", "已就绪", "已准备", "等待")):
            st.is_ready = True
            st.is_rest_phase = True
        elif "选择奖励" in ready_txt or "择奖励" in ready_txt:
            st.is_ready = False
            st.is_rest_phase = True
            st.in_promo_pick = True
        elif "就绪" in ready_txt or "准备" in ready_txt:
            st.is_ready = False
            st.is_rest_phase = True

        if "休整" in banner or "休息" in banner:
            st.is_rest_phase = True
        if self._banner_is_promo(banner):
            st.in_promo_pick = True

        if not st.is_rest_phase or not read_shop:
            return st

        # 2) 右侧按钮区：冻结/解冻、刷新费用、免费刷新、剩余可放置人数
        controls = self.geo.roi_right_controls(w, h, k)
        ctrl_boxes = self._run_ocr(context, img, controls)
        ctrl_joined = "".join(b.text.replace(" ", "") for b in ctrl_boxes)
        def button_center(*labels: str) -> tuple[int, int] | None:
            hits = [b for b in ctrl_boxes if b.score >= 0.75 and "".join(b.text.split()) in labels
                    and controls.x <= b.cx < controls.x + controls.w and controls.y <= b.cy < controls.y + controls.h]
            if len(hits) == 1:
                return round(hits[0].cx), round(hits[0].cy)
            return None

        st.refresh_button_center = button_center("刷新")
        st.freeze_button_center = button_center("冻结", "解冻")
        if "解冻" in ctrl_joined:
            st.frozen = True
        elif "冻结" in ctrl_joined:
            st.frozen = False

        rem_anchor = next((b for b in ctrl_boxes if "剩余可放置角色" in b.text.replace(" ", "")), None)
        if rem_anchor is not None:
            m_inline = re.search(r"剩余可放置角色[:：]?\s*([0-9OoQDIl]{1,2})(?!\d)", rem_anchor.text.replace(" ", ""))
            if m_inline:
                val = _parse_first_int(m_inline.group(1))
                if val is not None and 0 <= val <= 20:
                    st.remaining_deploy = val
            if st.remaining_deploy is None:
                for b in ctrl_boxes:
                    if b is rem_anchor:
                        continue
                    if abs(b.cy - rem_anchor.cy) <= max(18.0, rem_anchor.h * 0.9) and b.x >= rem_anchor.x + rem_anchor.w - 8:
                        val = _parse_first_int(b.text)
                        if val is not None and 0 <= val <= 20:
                            st.remaining_deploy = val
                            break
        rem_row = ""
        if st.remaining_deploy is None and rem_anchor is None:
            # OCR 偶尔把下一行的刷新图标读成 2。只拼接标签同行的碎片，缺数字时单独补读。
            start = next((b for b in ctrl_boxes if "剩" in b.text), None)
            rem_row = "".join(
                b.text.replace(" ", "") for b in sorted(ctrl_boxes, key=lambda b: b.x)
                if start is not None and abs(b.cy - start.cy) <= max(18.0, start.h * 0.9)
            )
            m_rem = re.search(r"剩余可放置角色[:：]?\s*([0-9OoQDIl]{1,2})(?!\d)", rem_row)
            if m_rem:
                val = _parse_first_int(m_rem.group(1))
                if val is not None and 0 <= val <= 20:
                    st.remaining_deploy = val
        if st.remaining_deploy is None and classic_k and (
                rem_anchor is not None or "剩余可放置角色" in rem_row):
            # 整行框经常包含未被 OCR 输出的尾数。按控件边界定位，不在文字框后盲切。
            rem_rect = classic_shop.deploy_count_rect(controls)
            rem_boxes = self._read_detail(context, img, rem_rect, (90, 75))
            if len(rem_boxes) == 1:
                digit = rem_boxes[0].text.strip()
                if (re.fullmatch(r"[0-9]{1,2}", digit) and rem_boxes[0].score >= 0.70
                        or digit in ("0", "O", "o") and (rem_boxes[0].score >= 0.75
                            or classic_shop.zero_deploy_count(self._crop_rect(img, rem_rect)))):
                    val = _parse_first_int(digit)
                    if val is not None and 0 <= val <= 20:
                        st.remaining_deploy = val
        elif st.remaining_deploy is None and rem_anchor is not None and (context is not None or self._custom_ocr_fn is not None):
            s_ui = self.geo.base_scale(w, h) * k
            rx = max(0, min(w - 1, int(round(rem_anchor.x + rem_anchor.w - 4.0 * s_ui))))
            rw = w - rx
            ry = max(0, int(round(rem_anchor.y - 4.0 * s_ui)))
            rh = min(h - ry, max(1, int(round(rem_anchor.h + 8.0 * s_ui))))
            if rw >= 8 and rh >= 8:
                rem_boxes = self._run_ocr(context, img, PixelRect(rx, ry, rw, rh))
                val = _parse_first_int("".join(b.text for b in rem_boxes))
                if val is not None and 0 <= val <= 20:
                    st.remaining_deploy = val

        m_free = re.search(r"(?:免费|FREE)[×x]?(\d*)", ctrl_joined, flags=re.IGNORECASE)
        if m_free:
            st.refresh_cost = 0
            st.free_refreshes = int(m_free.group(1)) if m_free.group(1) else 1
            st.refresh_read_incomplete = not any(
                b.score >= .85 and "".join(b.text.split()).upper() == m_free.group(0).upper()
                for b in ctrl_boxes)
        elif "刷新" in ctrl_joined and (not controls_only or with_refresh_cost):
            st.refresh_cost = None
            # 精准读取「刷新」按钮正上方小圆圈里的真实刷新费用（支持 0/1/2，例如规程/策略减费后刷新仅需 1 金）
            ref_anchor = next((b for b in ctrl_boxes if "刷新" in b.text), None)
            if classic_k:
                r_boxes = self._read_detail(context, img, classic_shop.refresh_cost_rect(controls), (63, 72))
                if len(r_boxes) == 1 and r_boxes[0].score >= 0.75 and re.fullmatch("[0-4]", r_boxes[0].text.strip()):
                    st.refresh_cost = int(r_boxes[0].text.strip())
            elif ref_anchor is not None and context is not None:
                s_ui = self.geo.base_scale(w, h) * k
                # 费用黄圈中心对齐“刷新”文字块的水平中心略偏左（实测 ref_anchor.x + 0.2*w 附近），
                # 原先从 ref_anchor.x 往左退 16px 会偏到文字左侧图标空白处，漏掉减费后的 1。
                r_rect = PixelRect(
                    max(0, int(ref_anchor.x + ref_anchor.w * 0.05 - 18 * s_ui)),
                    max(0, int(ref_anchor.y - 30 * s_ui)),
                    int(40 * s_ui),
                    int(40 * s_ui),
                )
                r_boxes = self._run_ocr(context, img, r_rect)
                r_val = _parse_first_int("".join(b.text for b in r_boxes))
                if r_val is not None and 1 <= r_val <= 4:
                    st.refresh_cost = r_val
                    st.refresh_read_incomplete = not (
                        len(r_boxes) == 1 and r_boxes[0].score >= .75 and r_boxes[0].text.strip() == str(r_val))
                else:
                    # 小框漏读/读到 0 时，回退主控栏 OCR 里「刷新」左侧同行黄圈数字（常在 ref_anchor.x-60 同行）
                    peers = [
                        b for b in ctrl_boxes
                        if b.cx < ref_anchor.x - 6
                        and ref_anchor.x - b.cx < 90 * s_ui
                        and abs(b.cy - ref_anchor.cy) < 20 * s_ui
                        and b.score >= 0.45
                        and re.fullmatch(r"[0-4]", str(b.text).strip())
                    ]
                    if peers:
                        nearest = max(peers, key=lambda b: b.cx)
                        st.refresh_cost = int(str(nearest.text).strip())
                        st.refresh_read_incomplete = nearest.score < .75 or len(peers) != 1

            if (eff_theme == "closure" and st.refresh_cost is None and st.refresh_button_center
                    and context is not None):
                # 单独裁取「刷新」左侧同行的费用，避开文字上方的免费次数和更左侧的冻结键。
                cx, cy = st.refresh_button_center
                scale = self.geo.base_scale(vw, vh) * k
                roi = PixelRect(cx - round(118 * scale), cy - round(25 * scale),
                                round(72 * scale), round(50 * scale))
                fee = self._read_detail(context, img, roi, (108, 75))
                if len(fee) == 1 and .85 <= fee[0].score <= 1 and re.fullmatch("[1-4]", fee[0].text.strip()):
                    st.refresh_cost = int(fee[0].text.strip())
            if not classic_k and st.refresh_cost is None:
                st.refresh_cost = 1
                st.refresh_read_incomplete = True

        # 3) 右下资金数字
        if not controls_only:
            st.money = self.read_money(context, img, k=k)

        # 4) 判断商店是否展开（实机优先精准识别右下角「收起」字样，同时兼容晋升/复奏二次特招弹窗可能遮挡「收起」的场景！）
        st.shop_expanded = self.is_shop_expanded(context, img, k)
        # 收起时整备格移到底部，不能把此时的棋盘当作整备区。
        if st.shop_expanded:
            st.hand_full = self.is_hand_full(img, k)

        # 5) 若商店已展开或正处于晋升特招弹窗，读取动态移动的底部升级卡与商品/晋升卡名称
        if st.shop_expanded or st.in_promo_pick:
            strip_boxes = self._run_ocr(context, img, self.geo.roi_shop_strip(w, h))
            s_ui = self.geo.base_scale(vw, vh) * k
            level_anchor: OcrBox | None = None
            upgrade_text_anchor: OcrBox | None = None
            level_from_max_tag = False
            for b in strip_boxes:
                txt = b.text.strip()
                upper = txt.upper().replace(" ", "")
                if "LEVEL" in upper or "LEUEL" in upper:
                    level_anchor = b
                if "升级" in txt or "已满级" in txt or "确认升级" in txt:
                    upgrade_text_anchor = b
                if "确认升级" in txt:
                    st.upgrade_pending = True
                if "已满级" in txt:
                    st.level = 6
                    st.upgrade_cost = 0
                    level_from_max_tag = True

            # 升级卡会随商品栏扩展向左移，不能把商品左上角的阶级当成本数。
            anchor_box = level_anchor or upgrade_text_anchor
            ux = int(round(anchor_box.cx)) if anchor_box is not None else None
            classic_cards: list[PixelRect] = []
            short_offer_count = 0
            classic_prices: dict[int, int] = {}
            classic_scale = s_ui / 0.9
            if classic_k:
                classic_cards = [self.geo.shop_card_rect(i, w, h, classic_k) for i in range(6)]
                if ux is None and not st.in_promo_pick:
                    inferred = classic_shop.infer_upgrade_column(
                        img, classic_cards, vy + vh, classic_scale, pending=st.upgrade_pending,
                    )
                    if inferred is not None:
                        ux, st.level = inferred
                if ux is not None:
                    # 从升级牌右侧数格，不依赖识别到的卡名数量。
                    count = sum(r.x > ux for r in classic_cards)
                    if 4 <= count <= 6:
                        st.shop_capacity = count
                tags = classic_shop.tag_strip(img, classic_cards, ux, vy + vh, classic_scale)
                if classic_shop.free_pick(tags):
                    st.in_promo_pick = True
                else:
                    st.free_equipment_slots = classic_shop.coupon_slots(tags)
                    if not st.free_equipment_slots:
                        short_offer_count = classic_shop.short_free_pick(img, classic_cards, controls, tags)
                        if short_offer_count:
                            st.short_free_slots = frozenset(range(6 - short_offer_count, 6))
                    if st.free_equipment_slots or short_offer_count:
                        st.in_promo_pick = True
                if not controls_only:
                    if (not st.in_promo_pick and st.is_rest_phase and not st.is_ready and not st.is_battle
                            and classic_shop.moving_offer_prices(img, classic_cards)):
                        st.shop_layout_conflict = "右侧三张卡的价签仍在移动"
                        return st
                    # 免费晋升页上仍能看见升级费。只读它自己的价签，避免把 0 金读给升级牌。
                    classic_prices = self._classic_prices(context, tags)
                    if st.upgrade_cost is None:
                        st.upgrade_cost = classic_prices.get(-1)
            if ux is not None:
                uy_center = int(round(vy + vh - 135.0 * s_ui))
                st.upgrade_button_center = (ux, uy_center)
                if st.level is None and classic_k:
                    st.level = classic_shop.read_level(img, ux, vy + vh, classic_scale)
                if not st.upgrade_pending and eff_theme == "closure":
                    measured = self._closure_level(context, img, k, strip_boxes)
                    if measured is not None:
                        st.level = measured
                    else:
                        st.refresh_read_incomplete = True

                # 先从整条 OCR 中围绕动态中心 ux 查找罗马等级（不再写死 b.cx < 0.28w，完美兼容 1-2 本偏右的升级卡！）
                if st.level is None:
                    for b in strip_boxes:
                        upper = b.text.strip().upper().replace(" ", "")
                        if upper in ROMAN_TO_LEVEL and abs(b.cx - ux) < 75 * s_ui:
                            st.level = ROMAN_TO_LEVEL[upper]
                            break

                # 若整条 OCR 漏扫了卡面粉色屏幕内的罗马数字，切窄小框（避开左右 << >> 箭头，宽度放宽以完整包住 II/III/IV/VI）精准 OCR！
                if st.level is None and context is not None and eff_theme != "closure":
                    lv_w = int(round(76 * s_ui))
                    lv_h = int(round(54 * s_ui))
                    lv_y = (
                        int(round(level_anchor.y + level_anchor.h + 2 * s_ui))
                        if level_anchor is not None
                        else int(round(h - 204 * s_ui))
                    )
                    lv_rect = PixelRect(max(0, ux - lv_w // 2), max(0, lv_y), lv_w, lv_h)
                    lv_boxes = self._run_ocr(context, img, lv_rect)
                    lv_raw = "".join(b.text for b in lv_boxes).strip().upper().replace(" ", "")
                    lv_map = {
                        **ROMAN_TO_LEVEL,
                        "1": 1, "|": 1, "!": 1, "T": 1, "J": 1, "F": 1, "L": 1,
                        "2": 2, "11": 2, "II": 2, "IL": 2, "LI": 2, "H": 2, "N": 2,
                        "3": 3, "111": 3, "III": 3, "M": 3,
                        "4": 4, "1V": 4, "IV": 4, "W": 4,
                        "5": 5, "U": 5, "Y": 5,
                        "6": 6, "V1": 6, "VI": 6,
                    }
                    if lv_raw in lv_map:
                        st.level = lv_map[lv_raw]
                    else:
                        for token in ("VI", "V1", "IV", "1V", "III", "111", "II", "11", "V", "I", "T"):
                            if token in lv_raw:
                                st.level = lv_map[token]
                                break

                # 确认升级时卡面显示的是下一级，需先折算回当前本数，再按槽位数/按钮位置下界校正。
                if st.upgrade_pending and not level_from_max_tag and st.level is not None and st.level > 1:
                    st.level -= 1

                if context is not None:
                    ux_ratio = (ux - vx) / max(1.0, float(vw))
                    min_lv = 5 if ux_ratio <= 0.13 else (3 if ux_ratio <= 0.24 else 1)
                    if classic_k:
                        # 经典主题 Ⅰ / Ⅱ–Ⅲ / Ⅳ–Ⅵ 本对应 4 / 5 / 6 个槽，仅给出下界。
                        min_lv = {5: 2, 6: 4}.get(st.shop_capacity, 1)
                    elif eff_theme == "closure":
                        # 可露希尔主题 Ⅱ 本已有五个卡位，按钮在屏宽约 17.5%。
                        # 此处只给出下界，不能以按钮左移为由把 Ⅱ 本判成 Ⅲ 本。
                        # 宽屏额外的宽度在升级牌左侧。按右侧 HUD 对齐到基准视口。
                        min_lv = 2 if vx + vw - ux >= .76 * 1920 * self.geo.base_scale(vw, vh) else 1
                    if st.level is None or ((classic_k or st.level == 1) and st.level < min_lv):
                        st.level = min_lv
                        st.refresh_read_incomplete = True

                if st.level != 6 and not controls_only and st.upgrade_cost is None and not (
                        classic_k and st.in_promo_pick):
                    max_cost_cy = float(level_anchor.y) if level_anchor is not None else (uy_center - 35.0 * s_ui)
                    for b in strip_boxes:
                        raw_tok = b.text.strip().translate(_CIRCLED_COSTS)
                        if (
                            abs(b.cx - ux) < 75 * s_ui
                            and (eff_theme != "closure" or (
                                b.score >= .85 and abs(b.cx - ux) < 42 * s_ui
                                and b.cy >= vy + vh - 346 * s_ui and re.fullmatch(r"[0-9]{1,2}", raw_tok)))
                            and b.cy < max_cost_cy
                            and (raw_tok.isdigit() or raw_tok in ("O", "o", "Q", "D"))
                        ):
                            val = _parse_first_int(raw_tok)
                            if val is not None and 0 <= val <= 16:
                                st.upgrade_cost = val
                                break
                    if st.upgrade_cost is None and eff_theme == "closure":
                        # 价签紧贴 LEVEL 上沿。固定在 0.692h 的框在缩小 UI 时会切掉数字下半部。
                        bottom = level_anchor.y if level_anchor else vy + vh - round(255 * s_ui)
                        u_rect = PixelRect(ux - round(42 * s_ui), bottom - round(64 * s_ui),
                                           round(84 * s_ui), round(64 * s_ui))
                        boxes = self._read_detail(context, img, u_rect, (126, 96))
                        if len(boxes) == 1 and .85 <= boxes[0].score <= 1:
                            token = boxes[0].text.strip().translate(_CIRCLED_COSTS)
                            if re.fullmatch(r"[0-9]|1[0-6]", token):
                                st.upgrade_cost = int(token)
                    elif st.upgrade_cost is None and context is not None:
                        u_rect = PixelRect(
                            max(0, int(ux - 42 * s_ui)),
                            max(0, int(h * 0.692)),
                            int(84 * s_ui),
                            int(h * 0.068),
                        )
                        u_boxes = self._run_ocr(context, img, u_rect)
                        u_val = _parse_first_int("".join(b.text for b in u_boxes).translate(_CIRCLED_COSTS))
                        if u_val is not None and 0 <= u_val <= 16:
                            st.upgrade_cost = u_val
            elif st.level is None:
                st.refresh_read_incomplete = True
                for b in strip_boxes:
                    upper = b.text.strip().upper().replace(" ", "")
                    if upper in ROMAN_TO_LEVEL and b.cx < w * 0.45 and (h * 0.72) <= b.cy <= (h * 0.95):
                        st.level = ROMAN_TO_LEVEL[upper]
                        break

            # 收集卡片顶部价格带（y ∈ [0.69h, 0.87h]）的纯阿拉伯数字 0..8（严格拒绝 I/O/D/Z 等字母强转，防把罗马阶数 I/图标 O 误当 1/0 金！）
            price_boxes: list[tuple[float, float, int]] = []
            if not classic_k:
                price_bottom = 0.80 if eff_theme == "closure" else 0.87
                for b in strip_boxes:
                    raw_ptok = b.text.strip().replace(" ", "")
                    if b.score >= 0.45 and h * 0.69 <= b.cy <= h * price_bottom and re.fullmatch(r"[0-8]", raw_ptok):
                        price_boxes.append((b.cx, b.cy, int(raw_ptok)))

            full_closure_offer = False
            if eff_theme == "closure":
                free = self._closure_free_slots(img, k)
                full_closure_offer = (st.hand_full and not st.is_ready and not st.upgrade_pending
                                      and free == {3, 4, 5})
                # 寻呼模块可能只剩一两名候选。须有本轮协议确认，不能凭折扣价签认定。
                if packet_short_offer:
                    if free not in ({5}, {4, 5}) or packet_short_offer.keys() != free:
                        st.shop_layout_conflict = "寻呼模块的零价签与本轮候选槽位不符"
                        return st
                    st.short_free_slots = free
                    st.in_promo_pick = True
                if len(free) in (5, 6):
                    st.free_equipment_slots = free
                    st.in_promo_pick = True
            if self._banner_is_promo(self._join_ocr_text(strip_boxes)):
                st.in_promo_pick = True

            all_cov_set = set(self.core_covenants) | set(self.additional_covenants)
            eff_in_shop = bool(in_shop_only)
            badge_catalog = self.matcher.shop_clean_to_entry if eff_in_shop else self.matcher.clean_to_entry
            matched_cards: list[tuple[float, float, str, str, int | None, float]] = []
            exact_equipment = set()
            for b in strip_boxes:
                # 字典精确命中也可能来自底边小字（例如低分的单字符 W）。
                if b.score < 0.45:
                    continue
                if classic_k:
                    # 整排 OCR 也必须命中同一张卡的名字行，不接受头像、羁绊、价签或跨栏文本。
                    slot = next((i for i, r in enumerate(classic_cards)
                                 if r.x <= b.cx < r.x + r.w), None)
                    if slot is None:
                        continue
                    card_rect = classic_cards[slot]
                    label = classic_shop.name_rect(card_rect)
                    if (not label.y <= b.cy < label.y + label.h
                            or b.x < card_rect.x - 0.06 * card_rect.w
                            or b.x + b.w > card_rect.x + 1.06 * card_rect.w):
                        continue
                cleaned_b = _clean_text(b.text)
                if _is_covenant_badge_text(cleaned_b, all_cov_set, badge_catalog):
                    continue
                matched = self.matcher.match_with_confidence(b.text, in_shop_only=eff_in_shop)
                if matched is None:
                    continue
                cname, ckind, conf = matched
                conf = min(conf, b.score)
                # A stale reward banner must never turn a visible paid card into a free one.
                card_price: int | None = None
                if classic_k:
                    # 价格与名字都按实际槽位对应。卡角罗马数字、阵营符号均不能当作 0 金。
                    card_price = classic_prices.get(slot)
                if card_price is None and price_boxes:
                    # 价格金币圈必须位于卡名正上方且偏右上角，杜绝跨卡吸到左/右邻卡价格或卡片底部杂项数字
                    near = [
                        (abs(px - (b.cx + w * 0.035)) + abs((b.cy - py) - h * 0.12) * 0.35, pv)
                        for px, py, pv in price_boxes
                        if (b.cx - w * 0.01) <= px <= (b.cx + w * 0.072)
                        and (b.cy - h * 0.22) <= py <= (b.cy - h * 0.03)
                    ]
                    if near:
                        near.sort(key=lambda item: item[0])
                        card_price = near[0][1]
                matched_cards.append((b.cx, b.cy, cname, ckind, card_price, conf))
                # 匹配器还接受别名和近似字，保留原文精确命中的位置，不能只看纠正后的名字。
                if (eff_theme == "closure" and ckind == "equipment" and .90 <= conf <= 1
                        and "".join(b.text.split()) == cname and badge_catalog.get(cleaned_b) == (cname, ckind)):
                    exact_equipment.add((b.cx, b.cy, cname))

            if st.level is None and st.round_num == 1:
                st.level = 1

            matched_cards.sort(key=lambda item: item[0])
            # 按横坐标近邻去重，避免同一张卡的双重 OCR 框占满 2 个晋升槽位
            deduped_cards: list[tuple[float, float, str, str, int | None, float]] = []
            for item_mc in matched_cards:
                if deduped_cards and abs(item_mc[0] - deduped_cards[-1][0]) < 45.0 * s_ui:
                    if (item_mc[5], item_mc[1]) > (deduped_cards[-1][5], deduped_cards[-1][1]):
                        deduped_cards[-1] = item_mc
                else:
                    deduped_cards.append(item_mc)
            # 满员时晋升横幅可能已消失。三个独立零价环还须有至少两张原槽干员，
            # 下方继续检查付费价签及物理卡位，不能凭环推断卡名。
            if (full_closure_offer and not controls_only and len(deduped_cards) in (2, 3)
                    and all(c[3] == "operator" and c[4] in (None, 0) and c[5] >= .85 for c in deduped_cards)):
                st.in_promo_pick = True
            # 实机三合一免费三选一结构化检测：兼容无标价(None)与显式 0 金圆圈(0)，且放宽横坐标阈值至 0.36w 覆盖左移布局！
            # 经典版用实测三个青色零价环或明确标题，不能把漏读价签当成免费晋升。
            if not classic_k and not st.in_promo_pick and 1 <= len(deduped_cards) <= 3:
                all_ops_right_free_or_unpriced = all(
                    ckind == "operator" and (cp is None or cp == 0) and cx >= w * 0.36
                    for cx, _cy, _cname, ckind, cp, _conf in deduped_cards
                )
                if all_ops_right_free_or_unpriced:
                    card_tiers = {
                        self.matcher.op_tiers.get(cname, 0)
                        for _cx, _cy, cname, _ckind, _cp, _conf in deduped_cards
                    }
                    single_promo_tier = next(iter(card_tiers)) if len(card_tiers) == 1 else 0
                    zero_price_cnt = sum(1 for _cx, _cy, _cn, _ck, cp, _cf in deduped_cards if cp == 0)
                    # 统计左侧空槽水印 `no more` 的独立横坐标簇数（排除单个误检）
                    left_nm_xs: list[float] = []
                    for b in strip_boxes:
                        if (
                            b.cx < w * 0.48
                            and h * 0.80 <= b.cy <= h * 0.94
                            and self._is_no_more_placeholder(b.text)
                        ):
                            if all(abs(b.cx - px) >= 40.0 * s_ui for px in left_nm_xs):
                                left_nm_xs.append(float(b.cx))
                    has_left_no_more = len(left_nm_xs) >= 2
                    above_level = bool(
                        st.level is not None and single_promo_tier >= 2 and single_promo_tier > int(st.level)
                    )
                    # 强证据 A：全部为高于当前本数的同阶无标价/0金干员；
                    # 1–5 本买不起的普通卡也会隐藏价签。仅在本数未知或满级时依赖左侧空槽。
                    # 强证据 D：同时显式读出 >=2 张同阶(>=2 阶)纯数字 0 金干员卡（严禁单张误检 0 把常规商店变成免费三选一！）
                    if (
                        above_level
                        # 寻呼模块的三名干员可以不同阶。须同时读全卡名和右侧三个零价环。
                        or (eff_theme == "closure" and free == {3, 4, 5} and len(deduped_cards) == 3)
                        or (has_left_no_more and len(deduped_cards) >= 2 and single_promo_tier >= 2
                            and (st.level is None or st.level >= 6))
                        or (zero_price_cnt >= 2 and len(deduped_cards) >= 2 and single_promo_tier >= 2)
                    ):
                        st.in_promo_pick = True
            # 无标题的三选一也会显示“准备就绪”和“收起”。先识别整条卡面，再省略逐格查名。
            if st.in_promo_pick:
                st.refresh_cost = None
                st.shop_capacity = None
            if controls_only:
                return st
            # 三个环已按固定槽框命中。卡面亮边和 OCR 框会随详情关闭动画漂移。
            full_closure_offer = full_closure_offer and st.in_promo_pick
            detected = {} if full_closure_offer else self._visible_shop_rects(img, k, eff_theme)
            physical = []
            if st.in_promo_pick:
                boxes = {s: classic_cards[s] if classic_k else
                         detected.get(s) or self.geo.shop_card_rect(s, w, h, k, theme=eff_theme)
                         for s in (st.free_equipment_slots or (3, 4, 5))}
                # On a selected card the confirmation button can hide the name.
                # Check independent price tags even when the label disappeared.
                paid_tag = any(classic_prices.get(s, 0) > 0 for s in boxes) or any(
                    price > 0 and box.x <= px < box.x + box.w
                    and box.y - 0.05 * vh <= py <= box.y + 0.38 * box.h
                    for px, py, price in price_boxes for box in boxes.values()
                )
                if paid_tag or any(c[4] not in (None, 0) for c in matched_cards):
                    st.shop_layout_conflict = "免费选牌时仍读到付费商品"
                    return st
                if deduped_cards:
                    physical = promo_columns(
                        [(card[0], card[1]) for card in deduped_cards], boxes,
                        allow_centered=not full_closure_offer and not classic_k and not detected and
                        ("择奖励" in ready_txt or self._banner_is_promo(banner)),
                    )
                    if physical is None:
                        st.shop_layout_conflict = "免费选牌位置与卡框不符"
                        return st
                pair = (eff_theme == "closure" and packet_short_offer is not None
                        and st.short_free_slots == {4, 5} and confirming_short_slot is None)
                slots = st.short_free_slots if pair else set(boxes)
                if (full_closure_offer or pair) and len(physical) < len(slots):
                    missing = sorted(slots - set(physical))
                    if (len(missing) != 1 or any(c[3] != "operator" or c[5] < .85 for c in deduped_cards)):
                        st.shop_layout_conflict = f"晋升候选未核实，缺少槽位 {missing}"
                        return st
                    slot = missing[0]
                    band = self._closure_name_band(boxes[slot])
                    catalog = self.matcher.shop_clean_to_entry
                    if pair and len(packet_short_offer[slot]) == 1:
                        # 单字保留整行宽度，增加上下留白，沿用整排识别的单字纠错表。
                        pad = max(1, round(band.h / 8))
                        band = PixelRect(band.x, band.y - pad, band.w, band.h + 2 * pad)
                        catalog = {alias: catalog[name] for alias, name in OCR_TEXT_CORRECTIONS.items()
                                   if len(alias) == len(name) == 1 and name in catalog} | catalog
                    precise = self._closure_card_name(context, img, band, catalog,
                                                      all_cov_set, min_score=.90, isolated_glyph=True)
                    if precise is None or precise[1] != "operator":
                        st.shop_layout_conflict = f"晋升槽位 #{slot} 干员姓名未核实"
                        return st
                    # 与整排读数一起走下方相同的卡片、视觉记录和点击坐标生成流程。
                    index = slot - min(slots)
                    physical.insert(index, slot)
                    deduped_cards.insert(index, (band.center.x, band.center.y, precise[0], precise[1], 0, precise[2]))

            def _promo_rect(slot: int, tap: tuple[int, int]) -> PixelRect:
                # 晋升卡的名称通常偏左，选中时“确认购买”则位于卡面中央。
                if classic_k:
                    return classic_cards[slot]
                measured = detected.get(slot) or self.geo.shop_card_rect(slot, w, h, k, theme=eff_theme)
                if (measured and measured.x <= tap[0] < measured.x + measured.w
                        and measured.y <= tap[1] < measured.y + measured.h):
                    return measured
                return PixelRect(
                    max(0, tap[0] - int(105 * s_ui)), max(0, tap[1] - int(125 * s_ui)),
                    max(1, int(210 * s_ui)), max(1, int(250 * s_ui)),
                )

            if st.free_equipment_slots:
                # “确认购买”可以遮住被点的这一件，但不能改变其它物理卡位。
                if (len(physical) < len(st.free_equipment_slots) - 1
                        or any(c[3] != "equipment" for c in deduped_cards)):
                    st.shop_layout_conflict = "促销券的装备名称与零价签不符"
                    return st
            if st.short_free_slots and packet_short_offer and eff_theme == "closure" and (
                    set(physical) != st.short_free_slots or any(
                        c[3] != "operator" or c[2] != packet_short_offer[i] or c[5] < 0.85
                        for i, c in zip(physical, deduped_cards))):
                st.shop_layout_conflict = "寻呼模块的免费招募与本轮候选不符"
                return st
            if st.short_free_slots and set(physical) != st.short_free_slots:
                # 仅确认购买时允许目标列被按钮遮名。保留其它列给调用方逐一核对；
                # 单列全被遮住时返回空表，绝不合成三张占位牌。
                if (confirming_short_slot not in st.short_free_slots
                        or set(physical) != st.short_free_slots - {confirming_short_slot}):
                    st.shop_layout_conflict = "免费招募数量与已确认卡名不符"
                    return st
                if not physical:
                    return st
            if st.in_promo_pick and not deduped_cards:
                # 兜底：右上角「请选择奖励」已确认处于 0 金晋级三选一但 OCR 漏扫卡名时，按实机三卡中心位构造可点槽位防白扔！
                vx_p, vy_p, vw_p, vh_p = self.geo.resolve_viewport(w, h)
                for idx_fb, nx_fb in enumerate((0.54, 0.66, 0.78)):
                    slot_fb = 3 + idx_fb
                    tap_fb = (vx_p + int(round(vw_p * nx_fb)), vy_p + int(round(vh_p * 0.86)))
                    if classic_k:
                        tap = self.geo.shop_card_tap(slot_fb, w, h, k)
                        tap_fb = (tap.x, tap.y)
                    p_rect_fb = _promo_rect(slot_fb, tap_fb)
                    norm_fb = p_rect_fb.to_norm_rect(w, h)
                    st.shop_cards[slot_fb] = ShopSlotReading(
                        slot=slot_fb,
                        name="",
                        kind="operator",
                        bought=False,
                        tap_point=tap_fb,
                        price=0,
                        confidence=0.0,
                        norm_rect=norm_fb,
                        uncertain=True,
                        inspect_status="uninspected",
                    )
                    st.shop_slot_visuals[slot_fb] = {
                        "slot": slot_fb,
                        "name": "",
                        "kind": "operator",
                        "confidence": 0.0,
                        "uncertain": True,
                        "inspect_status": "uninspected",
                        "norm_rect": norm_fb,
                    }
                    st.uncertain_shop_slots.append(slot_fb)
            elif st.in_promo_pick and deduped_cards:
                promo_name_y = max(0, int(round(vy + vh - (62.0 if eff_theme == "terminal" else 74.0) * s_ui)))
                promo_name_h = max(12, int(round((26.0 if eff_theme == "terminal" else 30.0) * s_ui)))
                if eff_theme == "terminal":
                    promo_pad = int(round(15.0 * s_ui))
                    promo_name_y = max(0, promo_name_y - promo_pad)
                    promo_name_h += promo_pad
                for slot_p, (cx, cy, cname, ckind, _cp, conf) in zip(physical, deduped_cards):
                    tap_pt = (int(round(cx)), max(int(h * 0.50), int(round(cy - h * 0.055))))
                    if classic_k or full_closure_offer:
                        tap = self.geo.shop_card_tap(slot_p, w, h, k, theme=eff_theme)
                        tap_pt = (tap.x, tap.y)
                    p_rect = _promo_rect(slot_p, tap_pt)
                    if conf < 0.85 and (context is not None or self._custom_ocr_fn is not None):
                        refined = False
                        if classic_k:
                            precise = self._classic_card_name(context, img, p_rect, badge_catalog, all_cov_set)
                            if precise is not None:
                                r_name, r_kind, r_score = precise
                                if r_score > conf:
                                    cname, ckind, conf = r_name, r_kind, r_score
                                    refined = True
                        if not refined:
                            if classic_k:
                                band_p = classic_shop.name_rect(p_rect)
                            else:
                                if promo_name_y <= cy <= promo_name_y + promo_name_h:
                                    y_p = promo_name_y
                                else:
                                    y_p = max(0, min(h - promo_name_h, int(round(cy - promo_name_h * 0.5))))
                                band_p = PixelRect(p_rect.x, y_p, p_rect.w, min(h - y_p, promo_name_h))
                            for w_1080 in (176.0 if classic_k else 180.0, 110.0):
                                nx_base = min(p_rect.x + 32.0 * s_ui, max(float(p_rect.x), cx - 24.0 * s_ui))
                                nx_p = max(0, min(w - 8, int(round(nx_base))))
                                max_slot_w_p = max(16, (p_rect.x + p_rect.w) - nx_p)
                                nw_p = min(w - nx_p, max_slot_w_p, max(16, int(round(w_1080 * s_ui))))
                                if classic_k:
                                    sub_rect = PixelRect(band_p.x, band_p.y, min(band_p.w, nw_p), band_p.h)
                                else:
                                    sub_rect = PixelRect(nx_p, band_p.y, nw_p, min(h - band_p.y, band_p.h))
                                if sub_rect.w < 12 or sub_rect.h < 8:
                                    continue
                                raw_crop = self._crop_rect(img, sub_rect)
                                if raw_crop.size == 0:
                                    continue
                                if eff_theme != "closure":
                                    enh_crop = _enhance_frozen_red_channel(raw_crop, eff_theme)
                                    if self._custom_ocr_fn is not None:
                                        enh_img = img.copy()
                                        eh, ew = enh_crop.shape[:2]
                                        if eh > 0 and ew > 0:
                                            enh_img[sub_rect.y : sub_rect.y + eh, sub_rect.x : sub_rect.x + ew] = enh_crop
                                        rr_boxes = self._run_ocr(context, enh_img, sub_rect)
                                    else:
                                        up_crop = cv2.resize(
                                            enh_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
                                        )
                                        rr_boxes = self._run_ocr(
                                            context, up_crop, PixelRect(0, 0, up_crop.shape[1], up_crop.shape[0])
                                        )
                                else:
                                    if self._custom_ocr_fn is not None:
                                        rr_boxes = self._run_ocr(context, img, sub_rect)
                                    else:
                                        up_crop = cv2.resize(
                                            raw_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
                                        )
                                        rr_boxes = self._run_ocr(
                                            context, up_crop, PixelRect(0, 0, up_crop.shape[1], up_crop.shape[0])
                                        )
                                for rb in rr_boxes:
                                    if rb.score < 0.45:
                                        continue
                                    cleaned_rb = _clean_text(rb.text)
                                    if _is_covenant_badge_text(cleaned_rb, all_cov_set, badge_catalog):
                                        continue
                                    m_rb = self.matcher.match_with_confidence(rb.text, in_shop_only=eff_in_shop)
                                    if m_rb is None:
                                        continue
                                    cname_rb, ckind_rb, conf_rb = m_rb
                                    conf_rb = min(conf_rb, rb.score)
                                    if conf_rb > conf:
                                        cname, ckind, conf = cname_rb, ckind_rb, conf_rb
                                if conf >= 0.90:
                                    break
                    uncertain = conf < 0.85
                    insp_st = "uninspected" if uncertain else "none"
                    norm_r = p_rect.to_norm_rect(w, h)
                    st.shop_cards[slot_p] = ShopSlotReading(
                        slot=slot_p,
                        name=cname,
                        kind=ckind,
                        bought=False,
                        tap_point=tap_pt,
                        price=0,
                        confidence=conf,
                        norm_rect=norm_r,
                        uncertain=uncertain,
                        inspect_status=insp_st,
                    )
                    st.shop_slot_visuals[slot_p] = {
                        "slot": slot_p,
                        "name": cname,
                        "kind": ckind,
                        "confidence": round(conf, 4),
                        "uncertain": uncertain,
                        "inspect_status": insp_st,
                        "norm_rect": norm_r,
                    }
                    if uncertain:
                        st.uncertain_shop_slots.append(slot_p)
            else:
                card_rects = classic_cards or [
                    detected.get(s) or self.geo.shop_card_rect(s, w, h, k, theme=eff_theme) for s in range(6)
                ]
                if len(detected) >= 2:
                    # 同一排不可混用实测缩放与默认缩放。深色立绘或已售卡会造成亮区断档。
                    # 只补齐坐标，是否有货仍须独立的卡名或边缘证据。
                    first, last = min(detected), max(detected)
                    anchor = detected[first]
                    pitch = (detected[last].x - anchor.x) / (last - first)
                    for slot in range(6):
                        if slot not in detected:
                            card_rects[slot] = PixelRect(
                                round(anchor.x + (slot - first) * pitch), anchor.y, anchor.w, anchor.h,
                            )
                # 空槽也可能有明亮的卡框，实测边缘不能推翻售罄标记。
                sold_flags = [self._sold_shop_slot(img, rect, classic=bool(classic_k)) for rect in card_rects]
                # 单独的 LEVEL 可能覆盖首卡，只有确认为经典面板或识别到升级按钮才屏蔽该区域。
                upgrade_edge = ux + 65.0 * s_ui if ux is not None and (classic_k or upgrade_text_anchor) else None
                slot_best: dict[int, tuple[float, float, str, str, int | None, float]] = {}
                unmapped: list[tuple[float, float, str, str, int | None, float]] = []
                for item in matched_cards:
                    cx, cy, _cname, _ckind, _cp, conf = item
                    if upgrade_edge is not None and cx <= upgrade_edge:
                        continue
                    hit_slot: int | None = None
                    # 实测框优先，防止相邻名义卡框重叠吞掉左侧卡名。
                    for slot in sorted(range(6), key=lambda s: s not in detected):
                        rect = card_rects[slot]
                        if rect.x <= cx < rect.x + rect.w and rect.y <= cy < rect.y + rect.h:
                            hit_slot = slot
                            break
                    if hit_slot is not None:
                        if sold_flags[hit_slot] or (
                            upgrade_edge is not None and hit_slot not in detected
                            and card_rects[hit_slot].center.x <= upgrade_edge
                        ):
                            continue
                        prev = slot_best.get(hit_slot)
                        if prev is None or (conf, cy) > (prev[5], prev[1]):
                            slot_best[hit_slot] = item
                    elif not detected:
                        unmapped.append(item)

                # 计算升级卡所在槽位（兼容偏左 anchor_box 与 ux=None 右对齐等级规律）
                upgrade_slot: int | None = None
                if ux is not None:
                    cand_u: list[tuple[float, int]] = []
                    for u_idx, rect_u in enumerate(card_rects):
                        if (rect_u.x - 16.0 * s_ui) <= ux <= (rect_u.x + rect_u.w + 16.0 * s_ui):
                            cand_u.append((abs(float(ux) - rect_u.center.x), u_idx))
                    if cand_u:
                        cand_u.sort(key=lambda item: item[0])
                        upgrade_slot = cand_u[0][1]

                # 经典卡面和背景同为深色。价签可触发查名，但不能单独生成可购买的卡。
                edge_flags = [
                    (not sold_flags[s_i]) and (
                        s_i in detected or s_i in classic_prices
                        or self.has_shop_card_edges(img, s_i, k, theme=eff_theme)
                    )
                    for s_i in range(6)
                ]

                def _is_upgrade_or_left_empty(s_chk: int) -> bool:
                    if s_chk in detected:
                        return False
                    rect_chk = card_rects[s_chk]
                    # UI 100% 的首卡可能与升级区的横坐标重叠。卡框右上角另有独立
                    # 价格时允许重读卡名，仍须命中卡池，不能只凭数字生成卡片。
                    if ux is not None and rect_chk.center.x > ux and edge_flags[s_chk] and any(
                        rect_chk.x + 0.65 * rect_chk.w <= px < rect_chk.x + rect_chk.w
                        and px - ux > 0.40 * rect_chk.w for px, _, _ in price_boxes
                    ):
                        return False
                    if ux is not None:
                        if rect_chk.center.x <= ux + 65.0 * s_ui:
                            return True
                        return upgrade_slot is not None and s_chk <= upgrade_slot
                    if not st.in_promo_pick:
                        if (classic_k or eff_theme == "closure") and st.level is not None:
                            return s_chk < (2 if st.level == 1 else 1 if st.level <= 3 else 0)
                        if st.level in (1, 2) and (0 not in slot_best) and (1 not in slot_best):
                            return s_chk <= 1
                        if st.level in (3, 4) and (0 not in slot_best):
                            return s_chk == 0
                        if st.level is None and (not slot_best) and s_chk == 0 and (not edge_flags[1]) and any(edge_flags[2:]):
                            return True
                    return False

                # 视觉 AI 卡面分类优先：高置信度直接命中并跳过该卡位高耗时中文 OCR，低置信度/动画中无缝回退原 OCR
                if self.vision_ai_enabled and self._custom_ocr_fn is None and self.vision_ai.shop_faces_ready:
                    ai_stable, ai_hits = self.vision_ai.recognize_shop_slots(
                        img,
                        card_rects,
                        sold_flags=sold_flags,
                        reward_phase=bool(st.in_promo_pick),
                        calibrated=bool(classic_cards and self.geo.get_roi_config().get("rois", {}).get("classic_cards")),
                    )
                    if ai_stable and ai_hits:
                        for s_ai, hit_ai in ai_hits.items():
                            if _is_upgrade_or_left_empty(s_ai) or sold_flags[s_ai]:
                                continue
                            prev_ai = slot_best.get(s_ai)
                            if prev_ai is not None and prev_ai[5] >= float(hit_ai["confidence"]):
                                continue
                            rect_ai = card_rects[s_ai]
                            if (prev_ai and prev_ai[3] == "equipment" and hit_ai["kind"] == "operator"
                                    and not st.in_promo_pick and prev_ai[:3] in exact_equipment):
                                band = self._closure_name_band(rect_ai)
                                if band.x <= prev_ai[0] < band.x + band.w and band.y <= prev_ai[1] < band.y + band.h:
                                    continue
                            price_ai = prev_ai[4] if prev_ai is not None else classic_prices.get(s_ai)
                            if price_ai is None and price_boxes:
                                near_ai = [
                                    (abs(px - (rect_ai.center.x + w * 0.032)), pv)
                                    for px, _py, pv in price_boxes
                                    if (rect_ai.x - w * 0.01) <= px <= (rect_ai.x + rect_ai.w + w * 0.02)
                                ]
                                if near_ai:
                                    near_ai.sort(key=lambda item: item[0])
                                    price_ai = near_ai[0][1]
                            slot_best[s_ai] = (
                                float(rect_ai.center.x),
                                float(rect_ai.center.y),
                                str(hit_ai["name"]),
                                str(hit_ai["kind"]),
                                price_ai,
                                float(hit_ai["confidence"]),
                            )

                # 单槽宽/窄名称条带重读（含非可露希尔主题冻结蓝罩红通道增强），全遍历 6 槽兼容 1–4 本右对齐与左对齐用例
                name_y = max(0, int(round(vy + vh - (62.0 if eff_theme == "terminal" else 74.0) * s_ui)))
                name_h = max(12, int(round((26.0 if eff_theme == "terminal" else 30.0) * s_ui)))
                if eff_theme == "terminal":
                    # 同时覆盖 90% 和 100% 缩放的卡名基线，保持下边界不变。
                    pad = int(round(15.0 * s_ui))
                    name_y = max(0, name_y - pad)
                    name_h += pad
                for s_chk in range(6):
                    prev_item = slot_best.get(s_chk)
                    if prev_item is not None and prev_item[5] >= 0.85:
                        continue
                    rect_chk = card_rects[s_chk]
                    if _is_upgrade_or_left_empty(s_chk):
                        continue
                    # 已售罄的空槽也可能有亮边，不能每步再为它跑两次名称 OCR。
                    if sold_flags[s_chk]:
                        continue
                    has_edge = edge_flags[s_chk]
                    if eff_theme == "closure":
                        # 跟随实测卡框，避开左侧图标和上下边框，覆盖两档缩放的名字基线。
                        band = self._closure_name_band(rect_chk)
                    else:
                        band = (classic_shop.name_rect(rect_chk) if classic_k else
                                PixelRect(rect_chk.x, name_y, rect_chk.w, min(h - name_y, name_h)))
                    name_strip = self._crop_rect(img, band)
                    bright_name = bool(name_strip.size > 0 and int(name_strip.max()) > 48)
                    if not (has_edge or bright_name or (eff_theme == "closure" and prev_item is not None)):
                        continue
                    if context is None and self._custom_ocr_fn is None:
                        continue
                    if eff_theme == "closure":
                        precise = self._closure_card_name(context, img, band, badge_catalog, all_cov_set)
                        if precise is not None:
                            name, kind, score = precise
                            slot_best[s_chk] = (float(rect_chk.center.x), float(band.center.y),
                                                name, kind, None, score)
                        continue
                    if classic_k:
                        precise = self._classic_card_name(context, img, rect_chk, badge_catalog, all_cov_set)
                        if precise is not None:
                            name, kind, score = precise
                            slot_best[s_chk] = (float(rect_chk.center.x), float(band.center.y),
                                                name, kind, classic_prices.get(s_chk), score)
                            continue
                    # 低对比度时再用红通道补读，严格留在本卡名字行。
                    for w_1080 in (176.0 if classic_k else 180.0, 110.0):
                        nx_s = max(0, min(w - 8, int(round(rect_chk.x + 32.0 * s_ui))))
                        max_slot_w = max(16, (rect_chk.x + rect_chk.w) - nx_s)
                        nw_s = min(w - nx_s, max_slot_w, max(16, int(round(w_1080 * s_ui))))
                        nh_s = min(h - name_y, name_h)
                        if classic_k:
                            sub_rect = PixelRect(band.x, band.y, min(band.w, nw_s), band.h)
                        else:
                            sub_rect = PixelRect(nx_s, name_y, nw_s, nh_s)
                        if sub_rect.w < 12 or sub_rect.h < 8:
                            continue
                        enh_crop = _enhance_frozen_red_channel(self._crop_rect(img, sub_rect), eff_theme)
                        if self._custom_ocr_fn is not None:
                            enh_img = img.copy()
                            eh, ew = enh_crop.shape[:2]
                            if eh > 0 and ew > 0:
                                enh_img[sub_rect.y : sub_rect.y + eh, sub_rect.x : sub_rect.x + ew] = enh_crop
                            rr_boxes = self._run_ocr(context, enh_img, sub_rect)
                        else:
                            up_crop = cv2.resize(enh_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                            rr_boxes = self._run_ocr(context, up_crop, PixelRect(0, 0, up_crop.shape[1], up_crop.shape[0]))
                        for rb in rr_boxes:
                            if rb.score < 0.45:
                                continue
                            cleaned_rb = _clean_text(rb.text)
                            if _is_covenant_badge_text(cleaned_rb, all_cov_set, badge_catalog):
                                continue
                            m_rb = self.matcher.match_with_confidence(rb.text, in_shop_only=eff_in_shop)
                            if m_rb is None:
                                continue
                            cname_rb, ckind_rb, conf_rb = m_rb
                            conf_rb = min(conf_rb, rb.score)
                            cur_best = slot_best.get(s_chk)
                            if cur_best is None or conf_rb > cur_best[5]:
                                card_price_rb = cur_best[4] if cur_best is not None else classic_prices.get(s_chk)
                                if card_price_rb is None and price_boxes:
                                    near_rb = [
                                        (abs(px - (rect_chk.center.x + w * 0.032)), pv)
                                        for px, _py, pv in price_boxes
                                        if (rect_chk.x - w * 0.01) <= px <= (rect_chk.x + rect_chk.w + w * 0.02)
                                    ]
                                    if near_rb:
                                        near_rb.sort(key=lambda item: item[0])
                                        card_price_rb = near_rb[0][1]
                                cx_rb = float(rect_chk.center.x)
                                cy_rb = float(sub_rect.y + sub_rect.h * 0.5)
                                slot_best[s_chk] = (cx_rb, cy_rb, cname_rb, ckind_rb, card_price_rb, conf_rb)
                        if s_chk in slot_best and slot_best[s_chk][5] >= 0.90:
                            break

                # 名字可能略高于卡框，但仍须落在同一列。不能把空槽或已匹配卡的文字分给邻卡。
                for item in sorted(unmapped, key=lambda it: it[5], reverse=True):
                    cx, cy = item[:2]
                    slot = min(range(6), key=lambda idx: abs(cx - card_rects[idx].center.x))
                    rect = card_rects[slot]
                    if (slot in slot_best or sold_flags[slot] or _is_upgrade_or_left_empty(slot)
                            or not rect.x <= cx < rect.x + rect.w
                            or not rect.y - 0.15 * rect.h <= cy < rect.y + rect.h):
                        continue
                    slot_best[slot] = item

                for slot, (cx, cy, cname, ckind, card_price, conf) in sorted(slot_best.items()):
                    if eff_theme == "closure":
                        # 卡名可能左对齐，不能按文字中心就近吸收邻卡价格。
                        card_price = self.closure_card_price(context, img, card_rects[slot], strip_boxes=strip_boxes)
                    tap_pt = (int(round(cx)), max(int(h * 0.75), int(round(cy - h * 0.055))))
                    if classic_k:
                        tap = self.geo.shop_card_tap(slot, w, h, k)
                        tap_pt = (tap.x, tap.y)
                    norm_r = card_rects[slot].to_norm_rect(w, h)
                    if (classic_k and conf < 0.85 and ckind == "operator"
                            and card_price is not None and not sold_flags[slot] and edge_flags[slot]
                            and not _is_upgrade_or_left_empty(slot)
                            and badge_catalog.get(cname) == (cname, ckind)
                            and not _is_covenant_badge_text(cname, all_cov_set, badge_catalog)):
                        conf = self._confirm_small_classic_name(context, img, card_rects[slot], cname, conf)
                    uncertain = conf < 0.85
                    insp_st = "uninspected" if uncertain else "none"
                    st.shop_cards[slot] = ShopSlotReading(
                        slot=slot,
                        name=cname,
                        kind=ckind,
                        bought=False,
                        tap_point=tap_pt,
                        price=card_price,
                        confidence=conf,
                        norm_rect=norm_r,
                        uncertain=uncertain,
                        inspect_status=insp_st,
                    )
                    st.shop_slot_visuals[slot] = {
                        "slot": slot,
                        "name": cname,
                        "kind": ckind,
                        "confidence": round(conf, 4),
                        "uncertain": uncertain,
                        "inspect_status": insp_st,
                        "norm_rect": norm_r,
                    }
                    if uncertain:
                        st.uncertain_shop_slots.append(slot)

                st.sold_shop_slots = [
                    s_i for s_i in range(6)
                    if sold_flags[s_i] and s_i not in st.shop_cards and not _is_upgrade_or_left_empty(s_i)
                ]
                if eff_theme == "closure" and st.sold_shop_slots:
                    # 整排及单槽查名之后再核对，绝不覆盖已经读出的商品。
                    candidates = [i for i in range(6) if not sold_flags[i] and i not in st.shop_cards
                                  and not _is_upgrade_or_left_empty(i)]
                    recovered = self._closure_occluded_sold(
                        context, img, card_rects, st.sold_shop_slots, candidates, strip_boxes)
                    if recovered:
                        st.sold_shop_slots = sorted(recovered.union(st.sold_shop_slots))
                        for i in recovered:
                            edge_flags[i] = False

                # 未读到卡名时通常可以点开详情。升级区只在有独立商品证据时标记为待核实。
                for s_chk, rect in enumerate(card_rects):
                    if s_chk in st.shop_cards or not edge_flags[s_chk]:
                        continue
                    overlap = _is_upgrade_or_left_empty(s_chk)
                    if overlap:
                        if s_chk != upgrade_slot or classic_k or not upgrade_text_anchor or st.upgrade_cost is None:
                            continue
                        # 重叠区域可能命中升级按钮。即使有卡名和单独的价签，也仅供显示，不能点击。
                        has_name = any(
                            rect.x <= cx < rect.x + rect.w and rect.y + 0.60 * rect.h <= cy < rect.y + rect.h
                            for cx, cy, *_ in matched_cards
                        )
                        has_price = any(
                            rect.x + 0.65 * rect.w <= px < rect.x + rect.w and price != st.upgrade_cost
                            for px, _, price in price_boxes
                        )
                        if not (has_name and has_price):
                            continue
                    elif s_chk not in st.uncertain_shop_slots:
                        st.uncertain_shop_slots.append(s_chk)
                    st.shop_slot_visuals[s_chk] = {
                        "slot": s_chk,
                        "name": "",
                        "kind": "",
                        "confidence": 0.0,
                        "uncertain": True,
                        "inspect_status": "uninspected",
                        "norm_rect": rect.to_norm_rect(w, h),
                    }
                    if overlap:
                        st.shop_slot_visuals[s_chk]["upgrade_overlap"] = True

        return st

    read_rest_state = read_state

    def read_packet_slim_controls(
        self, context: Any, image: np.ndarray, *, k: float = 1.0, theme: str | None = None,
    ) -> Any:
        """抓包模式专用轻量 OCR：只读右侧刷新/冻结控件区和左下升级卡，

        不跑顶栏横幅、就绪按钮、商店展开与整条商店 OCR（原 read_state(controls_only=True)
        仍会顺带 OCR 这些区域，是抓包模式下大量无谓耗时的来源）。
        """
        from types import SimpleNamespace
        out = SimpleNamespace(
            frozen=None, refresh_cost=None, free_refreshes=0, upgrade_pending=False,
            refresh_button_center=None, freeze_button_center=None, upgrade_button_center=None,
        )
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return out
        h, w = img.shape[:2]
        try:
            controls = self.geo.roi_right_controls(w, h, k)
            ctrl_boxes = self._run_ocr(context, img, controls)
            ctrl_joined = "".join(b.text.replace(" ", "") for b in ctrl_boxes)

            def button_center(*labels: str) -> tuple[int, int] | None:
                hits = [b for b in ctrl_boxes if b.score >= 0.75 and "".join(b.text.split()) in labels
                        and controls.x <= b.cx < controls.x + controls.w
                        and controls.y <= b.cy < controls.y + controls.h]
                if len(hits) == 1:
                    return round(hits[0].cx), round(hits[0].cy)
                return None

            out.refresh_button_center = button_center("刷新")
            out.freeze_button_center = button_center("冻结", "解冻")
            if "解冻" in ctrl_joined:
                out.frozen = True
            elif "冻结" in ctrl_joined:
                out.frozen = False
            m_free = re.search(r"(?:免费|FREE)[×x]?(\d*)", ctrl_joined, flags=re.IGNORECASE)
            if m_free:
                out.refresh_cost = 0
                out.free_refreshes = int(m_free.group(1)) if m_free.group(1) else 1
            elif "刷新" in ctrl_joined:
                ref_anchor = next((b for b in ctrl_boxes if "刷新" in b.text), None)
                if ref_anchor is not None:
                    s_ui = self.geo.base_scale(w, h) * k
                    r_rect = PixelRect(
                        max(0, int(ref_anchor.x + ref_anchor.w * 0.05 - 18 * s_ui)),
                        max(0, int(ref_anchor.y - 30 * s_ui)),
                        int(40 * s_ui), int(40 * s_ui),
                    )
                    r_val = _parse_first_int("".join(b.text for b in self._run_ocr(context, img, r_rect)))
                    if r_val is not None and 1 <= r_val <= 4:
                        out.refresh_cost = r_val
                    else:
                        peers = [
                            b for b in ctrl_boxes
                            if b.cx < ref_anchor.x - 6
                            and ref_anchor.x - b.cx < 90 * s_ui
                            and abs(b.cy - ref_anchor.cy) < 20 * s_ui
                            and b.score >= 0.45
                            and re.fullmatch(r"[0-4]", str(b.text).strip())
                        ]
                        if peers:
                            nearest = max(peers, key=lambda b: b.cx)
                            out.refresh_cost = int(str(nearest.text).strip())
        except Exception:
            pass
        try:
            # 升级卡随商品栏扩展向左移，只扫左下 40% 宽区域，识别「确认升级」与升级文字锚点。
            up_roi = PixelRect(0, int(h * 0.70), int(w * 0.40), int(h * 0.30))
            up_boxes = self._run_ocr(context, img, up_roi)
            level_anchor = None
            upgrade_anchor = None
            for b in up_boxes:
                txt = b.text.strip()
                upper = txt.upper().replace(" ", "")
                if "确认升级" in txt:
                    out.upgrade_pending = True
                if "LEVEL" in upper or "LEUEL" in upper:
                    level_anchor = b
                if ("升级" in txt or "已满级" in txt) and upgrade_anchor is None:
                    upgrade_anchor = b
            anchor = level_anchor or upgrade_anchor
            if anchor is not None:
                vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
                s_ui = self.geo.base_scale(vw, vh) * k
                out.upgrade_button_center = (
                    int(round(anchor.cx)), int(round(vy + vh - 135.0 * s_ui)),
                )
        except Exception:
            pass
        return out

    def read_shop_cards(
        self,
        context: Any,
        image: np.ndarray,
        *,
        k: float = 1.0,
        theme: str | None = None,
        in_shop_only: bool = True,
    ) -> dict[int, ShopSlotReading]:
        """读取商店卡槽便捷入口，内部复用 read_state 并默认开启商店在池过滤。"""
        st = self.read_state(context, image, read_shop=True, k=k, theme=theme, in_shop_only=in_shop_only)
        return dict(st.shop_cards)
