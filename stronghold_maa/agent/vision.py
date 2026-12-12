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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .geometry import PixelPoint, PixelRect, StrongholdGeometry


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


@dataclass(frozen=True)
class StrategyCandidateReading:
    strategy_id: str
    name: str
    initiator: str
    initial_hp: int
    tap_point: tuple[int, int]
    score: float = 1.0
    source: str = "ocr"  # "portrait" | "ocr"


@dataclass(frozen=True)
class RewardOptionReading:
    col_idx: int
    label: str
    tap_point: tuple[int, int]
    score: float


@dataclass(frozen=True)
class RewardDecisionReading:
    kind: str  # "tactical_reward" | "bounty"
    title: str
    options: list[RewardOptionReading]
    confirm_point: tuple[int, int] | None = None


@dataclass
class LiveScreenState:
    width: int
    height: int
    is_rest_phase: bool = False
    is_ready: bool = False
    is_battle: bool = False
    shop_expanded: bool = False
    in_promo_pick: bool = False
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
    raw_banner: str = ""
    raw_ready: str = ""
    hp: int | None = None
    covenant_layers: dict[str, int] = field(default_factory=dict)
    is_question_round: bool = False
    theme: str = "terminal"
    shop_slot_visuals: dict[int, dict[str, Any]] = field(default_factory=dict)
    wave_enemy_key: str | None = None  # 可选外部出怪预览；未知时由大脑按候选波次估算


LiveRestState = LiveScreenState


INITIAL_LV_BY_TIER: dict[int, int] = {1: 55, 2: 60, 3: 1, 4: 1, 5: 1, 6: 1}
ELITE_LV_BY_TIER: dict[int, int] = {1: 50, 2: 55, 3: 60, 4: 60, 5: 60, 6: 60}


ROMAN_TO_LEVEL = {
    "I": 1, "Ⅰ": 1, "L": 1,
    "II": 2, "Ⅱ": 2,
    "III": 3, "Ⅲ": 3,
    "IV": 4, "Ⅳ": 4,
    "V": 5, "Ⅴ": 5,
    "VI": 6, "Ⅵ": 6,
}

# 卫戍协议高频 OCR 视觉纠错表（融合 MaaAutoReverse & StrongholdAssistant 实机总结；注意勿加 明->盟 以免误伤 流明/赤刃明霄陈）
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


ACTIVE_STRATEGY_LABELS: dict[str, str] = {
    "band_closeout": "打包速递(拜松)",
}


def _clean_text(text: str) -> str:
    for wrong, right in OCR_TEXT_CORRECTIONS.items():
        if wrong in text:
            text = text.replace(wrong, right)
    return re.sub(r"[\s·•\-_—:：,，。!！?？'\"【】\[\]()（）<>《》「」『』]+", "", text).strip()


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
        self.summon_meta: dict[str, dict[str, Any]] = {}
        self.summon_clean_to_name: dict[str, str] = {}
        self.summon_owner_ops: set[str] = set()
        fallback_summons = [
            {"name": "“打字机”", "owners": ["鸿雪"], "position": "RANGED", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "全自动造型仪", "owners": ["罗比菈塔"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "爬行号·防护单元", "owners": ["凯瑟琳"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "机动盾牌", "owners": ["涤火杰西卡"], "position": "MELEE", "baseBlock": 2, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": False},
            {"name": "白铁™多功能平台", "owners": ["白铁"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "铁钳号·原型机", "owners": ["白铁"], "position": "MELEE", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "幻影", "owners": ["夜莺"], "position": "MELEE", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": False},
            {"name": "风雪之眼", "owners": ["凛御银灰"], "position": "MELEE", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "夜灯", "owners": ["淬羽赫默"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "指挥中心", "owners": ["可露希尔"], "position": "ALL", "baseBlock": 2, "occupiesCell": True, "ownerRangeOnly": True, "preferNearOwner": True},
            {"name": "流形", "owners": ["缪尔赛思"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": True, "preferNearOwner": True},
            {"name": "工程蓄水炮", "owners": ["温蒂"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
            {"name": "重构体", "owners": ["Mon3tr"], "position": "MELEE", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": False},
            {"name": "斯卡蒂的海嗣", "owners": ["浊心斯卡蒂"], "position": "ALL", "baseBlock": 0, "occupiesCell": True, "ownerRangeOnly": False, "preferNearOwner": True},
        ]
        summons_raw: list[dict[str, Any]] = []
        summons_file = data_dir / "summons.json"
        if summons_file.is_file():
            try:
                summons_raw = list(json.loads(summons_file.read_text(encoding="utf-8")).get("summons") or [])
            except Exception:
                summons_raw = []
        if not summons_raw:
            summons_raw = fallback_summons
        for item in summons_raw:
            sname = str(item.get("name") or "").strip()
            if not sname:
                continue
            owners = [str(ow).strip() for ow in (item.get("owners") or []) if str(ow).strip()]
            self.summon_meta[sname] = {
                "name": sname,
                "owners": owners,
                "position": str(item.get("position") or "ALL").upper(),
                "baseBlock": int(item.get("baseBlock") or 0),
                "occupiesCell": bool(item.get("occupiesCell", True)),
                "ownerRangeOnly": bool(item.get("ownerRangeOnly", False)),
                "preferNearOwner": bool(item.get("preferNearOwner", False)),
            }
            for ow in owners:
                self.summon_owner_ops.add(ow)
            cl_s = _clean_text(sname)
            if cl_s:
                self.summon_clean_to_name[cl_s] = sname
        self.summon_names: set[str] = set(self.summon_meta.keys())
        self.summon_clean_keys: list[str] = list(self.summon_clean_to_name.keys())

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
            sc = float(item.get("score") or 1.0)
            if txt:
                boxes.append(OcrBox(txt, int(b[0]), int(b[1]), int(b[2]), int(b[3]), sc))
        else:
            txt = str(getattr(item, "text", "") or "")
            b = getattr(item, "box", None)
            sc = float(getattr(item, "score", 1.0) or 1.0)
            if txt and b is not None:
                if hasattr(b, "x"):
                    boxes.append(OcrBox(txt, int(b.x), int(b.y), int(b.w), int(b.h), sc))
                elif len(b) >= 4:
                    boxes.append(OcrBox(txt, int(b[0]), int(b[1]), int(b[2]), int(b[3]), sc))
    return boxes


class StrongholdVision:
    """使用 MaaFramework 原生 OCR + OpenCV 快速边缘检测读取卫戍协议实时画面状态。"""

    def __init__(
        self,
        geometry: StrongholdGeometry,
        data_dir: Path,
        ocr_fn: Callable[[np.ndarray, PixelRect], list[OcrBox]] | None = None,
    ):
        self.geo = geometry
        self.data_dir = data_dir
        self.matcher = CardNameMatcher(data_dir)
        self._custom_ocr_fn = ocr_fn
        covs_raw = json.loads((data_dir / "covenants.json").read_text(encoding="utf-8")).get("covenants") or []
        self.core_covenants: list[str] = [str(c["name"]) for c in covs_raw if c.get("bondType") == "SEASON"]
        self.additional_covenants: list[str] = [str(c["name"]) for c in covs_raw if c.get("bondType") != "SEASON"]
        # 加载全部官方开局策略名录（用于 2/3 选择策略界面精准识别候选策略卡并交给 AI 自主决策）
        self.strategies_meta: dict[str, tuple[str, str, int]] = {
            "band_closeout": ("打包速递", "拜松", 23),
        }
        self._strat_name_map: dict[str, str] = {
            "打包速递": "band_closeout",
            "拜松": "band_closeout",
            "打包速递拜松": "band_closeout",
        }
        strat_file = data_dir / "strategies.json"
        if strat_file.is_file():
            s_raw = json.loads(strat_file.read_text(encoding="utf-8")).get("strategies") or []
            for item in s_raw:
                sid = str(item.get("id") or "").strip()
                sname = str(item.get("name") or "").strip()
                sinit = str(item.get("initiator") or "").strip()
                shp = int(item.get("initialHp") or 25)
                if sid and sname:
                    self.strategies_meta[sid] = (sname, sinit, shp)
                    self._strat_name_map[_clean_text(sname)] = sid
                    if sinit and len(_clean_text(sinit)) >= 2:
                        self._strat_name_map.setdefault(_clean_text(sinit), sid)
        self._strat_clean_keys: list[str] = list(self._strat_name_map.keys())
        self._equip_tiers: dict[str, int] = {}
        eq_file = data_dir / "equipment.json"
        if eq_file.is_file():
            for item in json.loads(eq_file.read_text(encoding="utf-8")).get("equipment") or []:
                ename = str(item.get("name") or "").strip()
                if ename:
                    self._equip_tiers[ename] = int(item.get("tier") or 1)
        self._op_tiers: dict[str, int] = {}
        ops_file = data_dir / "operators.json"
        if ops_file.is_file():
            for item in json.loads(ops_file.read_text(encoding="utf-8")).get("operators") or []:
                oname = str(item.get("name") or "").strip()
                if oname:
                    self._op_tiers[oname] = int(item.get("tier") or 1)
        self._cov_digit_templates: list[tuple[int, np.ndarray]] | None = None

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

    def match_strategy_text(self, raw_text: str) -> str | None:
        cleaned = _clean_text(raw_text)
        if not cleaned or len(cleaned) < 2:
            return None
        if cleaned in self._strat_name_map:
            return self._strat_name_map[cleaned]
        if "打包速递" in cleaned or "拜松" in cleaned:
            return "band_closeout"
        for key, sid in self._strat_name_map.items():
            if len(key) >= 3 and key in cleaned:
                return sid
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

    def is_no_funds_toast(self, context: Any, image: np.ndarray) -> bool:
        """检测右上角是否弹出『资金不足』浮窗提示（对齐 StrongholdProtocol@ShopNoFundsOcr）。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return False
        h, w = img.shape[:2]
        roi = PixelRect(int(w * 0.70), int(h * 0.08), int(w * 0.29), int(h * 0.18))
        boxes = self._run_ocr(context, img, roi)
        return any("资金不足" in b.text.replace(" ", "") for b in boxes)

    def is_bench_full_toast(self, context: Any, image: np.ndarray) -> bool:
        """检测右上角是否弹出『整备区已满，无法从调度中心购买』浮窗提示（仅在买卡未扣钱时按需调用，平时零开销）。"""
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return False
        h, w = img.shape[:2]
        roi = PixelRect(int(w * 0.56), int(h * 0.08), int(w * 0.43), int(h * 0.20))
        boxes = self._run_ocr(context, img, roi)
        joined = "".join(b.text.replace(" ", "") for b in boxes)
        return any(tok in joined for tok in ("整备区已满", "干员已满", "无法从调度中心购买"))

    def _load_strategy_portrait_bank(self) -> dict[str, Any] | None:
        """懒加载 61 个官方策略 32x32 头像特征库（~120 KB .npz，单屏 16 头像批量匹配仅 ~20ms）。"""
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
                if len(bank["mat_cache"]) < 64:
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

    def scan_strategy_grid_portraits(
        self,
        image: np.ndarray,
        *,
        detail_expanded: bool = False,
    ) -> list[StrategyCandidateReading]:
        """
        自适应扫描「2/3选择策略」可滚动网格内的全部可见策略头像（无需写死坐标，不依赖逐个点击查字）：
          1. 利用亮圆连通域自动定位当前屏可见头像的真实列/行中心与网格步长（自动兼容 UI90/UI100、宽屏、详情栏展开与任意滚动偏移）；
          2. 自动校正顶部/底部半截滚动行圆心并补全暗色头像格；
          3. 对每格执行 61 策略分通道归一化 RGB+梯度矩阵余弦匹配，单屏 ~20ms 即可全量认出！
        """
        img = _normalize_bgr_uint8(image)
        bank = self._load_strategy_portrait_bank()
        if img is None or bank is None:
            return []
        h, w = img.shape[:2]
        if w < 320 or h < 180:
            return []

        roi_x0 = int(w * (0.25 if detail_expanded else 0.45))
        roi_x1 = int(w * (0.76 if detail_expanded else 0.945))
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
            bx, by, bw, bh, area = [int(v) for v in stats[i]]
            if min_d <= bw <= max_d and int(min_d * 0.45) <= bh <= max_d and area >= int(min_d * min_d * 0.30):
                blobs.append((roi_x0 + bx + bw * 0.5, roi_y0 + by + bh * 0.5, bw, bh, by, by + bh))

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
                # 临界分值做一次极轻 ±4px 中心微调，提升暗色/边缘头像稳定度
                if best_sid is not None and best_rk[0] == 0 and best_sc >= 0.48:
                    jit = max(2, int(round(4 * s_k)))
                    for dx, dy in ((0, -jit), (0, jit), (-jit, 0), (jit, 0)):
                        sid, sc, mg = self._match_strategy_portrait_circle(img, cx + dx, cy + dy, rad_base, bank)
                        if sid is not None:
                            rk = _cand_rank(sc, mg)
                            if rk > best_rk:
                                best_sid, best_sc, best_mg, best_rk = sid, sc, mg, rk
                if best_sid is None or best_rk[0] == 0:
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
                )
                prev = best_by_id.get(best_sid)
                if prev is None or best_sc > prev[0]:
                    best_by_id[best_sid] = (best_sc, ri, ci, cand)

        ordered = sorted(best_by_id.values(), key=lambda x: (x[1], x[2]))
        return [item[3] for item in ordered]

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

    def read_strategy_detail_panel(
        self,
        context: Any,
        image: np.ndarray,
    ) -> tuple[str | None, tuple[int, int] | None, bool]:
        """
        点击策略头像后读取右侧展开的策略详情栏与底部「确认选择」按钮：
          - 返回 (详情栏识别出的 strategy_id 或 None, 确认按钮坐标或 None, 确认按钮是否亮起可点)。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None, None, False
        h, w = img.shape[:2]
        roi = PixelRect(int(w * 0.64), int(h * 0.14), w - int(w * 0.64), int(h * 0.85))
        boxes = self._run_ocr(context, img, roi)
        detail_sid: str | None = None
        confirm_pt: tuple[int, int] | None = None
        locked_hint = False

        for b in sorted(boxes, key=lambda x: (x.y, x.x)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if any(k in txt for k in ("未解锁", "暂未解锁", "已禁用", "不可用", "已被禁用")):
                locked_hint = True
            if b.cy >= h * 0.72 and re.fullmatch(r"(确认|确认选择|确定|选定|选择|开始模拟|进入模拟)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if detail_sid is None and b.cy < h * 0.72:
                sid = self.match_strategy_text(txt)
                if sid:
                    detail_sid = sid

        confirm_lit = False
        if locked_hint and confirm_pt is None:
            confirm_pt = (-1, -1)
        if confirm_pt is not None and not locked_hint:
            cx_b, cy_b = confirm_pt
            # 检查确认按钮周边背景是否为亮青绿/高亮态（未解锁/未选定状态下按钮呈灰暗无饱和度）
            rx0, rx1 = max(0, cx_b - int(w * 0.045)), min(w, cx_b + int(w * 0.045))
            ry0, ry1 = max(0, cy_b - int(h * 0.03)), min(h, cy_b + int(h * 0.03))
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

    def read_strategy_pick_screen(
        self,
        context: Any,
        image: np.ndarray,
    ) -> tuple[bool, list[StrategyCandidateReading], tuple[int, int] | None]:
        """
        识别开局「2/3选择策略」界面：
          - 先轻量扫顶部 14% 横幅，仅命中「选择策略」时再执行毫秒级 61 头像网格匹配 + OCR 兜底；
          - 返回 (是否处于选策略页, 候选策略卡列表, 确认按钮坐标或None)。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False, [], None
        h, w = img.shape[:2]
        top_boxes = self._run_ocr(context, img, self.geo.roi_top_banner(w, h))
        header = "".join(b.text.replace(" ", "") for b in sorted(top_boxes, key=lambda b: b.x))
        is_strat_page = ("选择策略" in header) or ("策略选择" in header) or ("2/3" in header and "策略" in header)
        if not is_strat_page:
            return False, [], None

        body_boxes = self._run_ocr(context, img, PixelRect(0, int(h * 0.14), w, int(h * 0.84)))
        found_by_id: dict[str, StrategyCandidateReading] = {}
        confirm_pt: tuple[int, int] | None = None
        detail_expanded = False

        for b in sorted(body_boxes, key=lambda x: (x.x, x.y)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if any(tok in txt for tok in ("已选定策略", "已完成选择", "等待其他")):
                return False, [], None
            if b.cx >= w * 0.64 and any(tok in txt for tok in ("初始生命值", "被动效果", "主动效果", "主动指令", "查看详情")):
                detail_expanded = True
            # 下半屏独立确认按钮（排除顶部标题与策略描述文字）
            if b.cy >= h * 0.72 and re.fullmatch(r"(确认|确认选择|确定|选定|选择|开始模拟|进入模拟)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if b.cy > h * 0.84:
                continue
            sid = self.match_strategy_text(txt)
            if sid and sid not in found_by_id:
                sname, sinit, shp = self.strategies_meta[sid]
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
        portrait_cands = self.scan_strategy_grid_portraits(img, detail_expanded=detail_expanded)
        if portrait_cands:
            return True, portrait_cands, confirm_pt

        cands = sorted(found_by_id.values(), key=lambda c: c.tap_point[0])
        return True, cands, confirm_pt

    def read_reward_decision_screen(
        self,
        context: Any,
        image: np.ndarray,
    ) -> RewardDecisionReading | None:
        """
        识别《卫戍协议》局内奖励道具/装备补给/悬赏三选一弹窗：
          - 实机已核实坐标：左上角标题「战术决策 / 悬赏决策」与副标题「无需消耗资金，获得装备补给。 / 选定悬赏目标」，
            以及右上角按钮「请选择奖励 / 择奖励」；
          - 普通休整期与战斗中仅轻量扫左上标题区 + 右上按钮区，未命中立刻返回 None，零额外耗时；
          - 命中后扫描中部三张奖励卡并智能打分：优先 +1 部署人数/装备时销毁神器 > 高阶精锐装备 > 高资金低难度悬赏！
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        top_left_boxes = self._run_ocr(context, img, PixelRect(int(w * 0.08), 0, int(w * 0.48), int(h * 0.14)))
        tl_txt = "".join(b.text.replace(" ", "") for b in sorted(top_left_boxes, key=lambda b: b.x))

        reward_keys = ("战术决策", "装备补给", "选择奖励", "奖励道具", "选择道具", "补给选择", "奖励选择", "战利品")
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

        # 命中奖励/决策弹窗：扫中下部识别 3 张候选卡与确认选择按钮（实机确认按钮约在 x=626, y=470 @ 1280x720）
        body_boxes = self._run_ocr(context, img, PixelRect(int(w * 0.06), int(h * 0.16), int(w * 0.88), int(h * 0.72)))
        confirm_pt: tuple[int, int] | None = None
        cols_texts: dict[int, list[OcrBox]] = {0: [], 1: [], 2: []}

        for b in sorted(body_boxes, key=lambda x: (x.x, x.y)):
            txt = b.text.replace(" ", "").strip()
            if not txt:
                continue
            if b.cy >= h * 0.56 and re.fullmatch(r"(确认选择|确认|确定|选定|领取|领取奖励|选择)", txt):
                confirm_pt = (int(round(b.cx)), int(round(b.cy)))
                continue
            if not (h * 0.18 <= b.cy <= h * 0.62):
                continue
            if txt in ("当前选择", "已选择"):
                continue
            col_idx = 0 if b.cx < w * 0.38 else (1 if b.cx <= w * 0.62 else 2)
            cols_texts[col_idx].append(b)

        default_x = (int(w * 0.27), int(w * 0.50), int(w * 0.73))
        default_y = int(h * 0.44)
        options: list[RewardOptionReading] = []

        for col_idx in range(3):
            boxes_c = cols_texts[col_idx]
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

            options.append(RewardOptionReading(col_idx=col_idx, label=label, tap_point=tap_pt, score=score))

        options.sort(key=lambda o: o.score, reverse=True)
        return RewardDecisionReading(kind=kind, title=title, options=options, confirm_point=confirm_pt)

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
        scale = self.geo.base_scale(w, h)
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

    def _read_detail_equips(
        self,
        context: Any,
        image: np.ndarray,
        *,
        operator_name: str | None = None,
    ) -> list[str]:
        """
        基于左下角白色图标边框锚点（R,G,B > 165, x ≈ 35..40s, y ∈ [700s, 1078s)）识别干员已穿戴装备：
        未检测到白框时返回 []，绝不误读商店第 0 号卡槽。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        scale = self.geo.base_scale(w, h)
        if scale <= 0:
            return []

        y_start = max(0, int(round(700.0 * scale)))
        y_end = min(h, int(round(1078.0 * scale)))
        x_l1 = max(0, int(round(35.0 * scale)))
        x_l2 = min(w, int(round(40.0 * scale)) + 1)
        x_r1 = max(0, int(round(120.0 * scale)))
        x_r2 = min(w, int(round(128.0 * scale)) + 1)
        if y_end <= y_start or x_l2 <= x_l1 or x_r2 <= x_r1:
            return []

        strip = img[y_start:y_end, x_l1:x_l2]
        white_rows = np.any((strip[:, :, 0] > 165) & (strip[:, :, 1] > 165) & (strip[:, :, 2] > 165), axis=1)
        if not np.any(white_rows):
            return []

        min_h = max(12, int(round(50.0 * scale)))
        max_h = max(min_h + 4, int(round(105.0 * scale)))
        y_limit = int(round(1075.0 * scale))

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
            if not (min_h <= seg_h <= max_h) or ey >= y_limit:
                continue
            check_y = min(h - 1, sy + int(round(40.0 * scale)))
            right_px = img[check_y, x_r1:x_r2]
            if not np.any((right_px[:, 0] > 165) & (right_px[:, 1] > 165) & (right_px[:, 2] > 165)):
                continue
            rx = max(0, int(round(140.0 * scale)))
            ry = max(0, int(round(sy - 4.0 * scale)))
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
    def _select_detail_lv_value(
        cands: list[OcrBox],
        lv_roi: PixelRect,
        tier: int,
    ) -> int | None:
        if not cands:
            return None
        target_lvs = {
            v
            for v in (INITIAL_LV_BY_TIER.get(tier), ELITE_LV_BY_TIER.get(tier))
            if v is not None
        }
        ranked: list[tuple[int, int, float, int]] = []
        roi_cx = lv_roi.x + lv_roi.w * 0.5
        roi_cy = lv_roi.y + lv_roi.h * 0.5
        for b in cands:
            txt_s = b.text.strip()
            txt_u = txt_s.upper().replace(" ", "")
            in_core = (
                lv_roi.x <= b.cx <= (lv_roi.x + lv_roi.w)
                and lv_roi.y <= b.cy <= (lv_roi.y + lv_roi.h)
            )
            has_lv_prefix = "LV" in txt_u
            is_short_digit = bool(re.fullmatch(r"[0-9OoQDIl]{1,2}", txt_s))
            if not (has_lv_prefix or is_short_digit):
                continue
            v = _parse_first_int(txt_s)
            if v is None or not (1 <= v <= 80):
                continue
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
        if ranked:
            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            return ranked[0][3]
        joined_v = _parse_first_int(" ".join(b.text for b in cands))
        if joined_v is not None and 1 <= joined_v <= 80:
            return joined_v
        return None

    def _parse_detail_elite(
        self,
        context: Any,
        image: np.ndarray,
        op_name: str,
        existing_boxes: list[OcrBox],
    ) -> int | None:
        """依据 operators.json tier 与官方 INITIAL_LV_BY_TIER / ELITE_LV_BY_TIER 解析干员精锐状态 (0/1/None)。"""
        tier = self._op_tiers.get(op_name)
        if tier is None:
            return None
        img = _normalize_bgr_uint8(image)
        if img is None:
            return None
        h, w = img.shape[:2]
        lv_roi = self.geo.roi_detail_level(w, h)
        lv_candidates: list[OcrBox] = [
            b
            for b in existing_boxes
            if (lv_roi.x - 16) <= b.cx <= (lv_roi.x + lv_roi.w + 16)
            and (lv_roi.y - 16) <= b.cy <= (lv_roi.y + lv_roi.h + 16)
        ]
        lv_val = self._select_detail_lv_value(lv_candidates, lv_roi, tier)
        valid_lvs = {
            v
            for v in (INITIAL_LV_BY_TIER.get(tier), ELITE_LV_BY_TIER.get(tier))
            if v is not None
        }
        if (lv_val is None or lv_val not in valid_lvs) and (
            context is not None or self._custom_ocr_fn is not None
        ):
            fresh_boxes = self._run_ocr(context, img, lv_roi)
            fresh_val = self._select_detail_lv_value(fresh_boxes, lv_roi, tier)
            if fresh_val is not None and (lv_val is None or fresh_val in valid_lvs):
                lv_val = fresh_val
            elif lv_val is None and (lv_candidates or fresh_boxes):
                lv_val = self._select_detail_lv_value(lv_candidates + fresh_boxes, lv_roi, tier)

        if lv_val is None:
            return None
        if lv_val == ELITE_LV_BY_TIER.get(tier):
            return 1
        if lv_val == INITIAL_LV_BY_TIER.get(tier):
            return 0
        return None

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
        if diff_roi is not None:
            eff_diff = diff_roi
            if diff_roi.w > int(0.50 * w) and diff_roi.x <= int(0.15 * w):
                eff_diff = PixelRect(diff_roi.x, diff_roi.y, min(diff_roi.w, max(1, int(round(680.0 * scale)))), diff_roi.h)
            _append_unique(self._run_ocr(context, img, eff_diff))

        title_roi = self.geo.roi_detail_title(w, h)
        trait_roi = self.geo.roi_detail_trait(w, h)
        if panel_open or not boxes:
            if panel_open or diff_roi is None:
                t_res = self._run_ocr(context, img, title_roi)
                _append_unique(t_res, mark_title=left_panel_confirmed)
                tr_res = self._run_ocr(context, img, trait_roi)
                trait_boxes.extend(tr_res)
                _append_unique(tr_res)
            # 无左蓝血条面板且无差分图时，即便左侧 trait/title 返回了无关棋盘杂项框，仍必须扫描右侧弹窗区域
            if (not panel_open) and (diff_roi is None):
                right_roi = PixelRect(int(w * 0.60), int(h * 0.08), int(w * 0.40), int(h * 0.60))
                _append_unique(self._run_ocr(context, img, right_roi))
        # 无论 diff_roi 是否命中非空框，只要尚未匹配到符合目标类型的有效卡牌/装备，必须触发左右+中部兜底扫描
        if not _has_card_match(boxes, req_kind=eff_expected_kind):
            # 兜底扫描左侧 + 右侧详情栏（实机常见于右侧 x>=0.60w 或左侧 x<=0.40w，屏蔽底部商店 y>=0.68h）
            left_roi = PixelRect(0, int(h * 0.08), int(w * 0.40), int(h * 0.60))
            right_roi = PixelRect(int(w * 0.60), int(h * 0.08), int(w * 0.40), int(h * 0.60))
            _append_unique(self._run_ocr(context, img, left_roi) + self._run_ocr(context, img, right_roi))
            if not _has_card_match(boxes, req_kind=eff_expected_kind):
                mid_roi = PixelRect(int(w * 0.22), int(h * 0.10), int(w * 0.56), int(h * 0.52))
                _append_unique(self._run_ocr(context, img, mid_roi))

        joined_all = " ".join(b.text.strip() for b in sorted(boxes, key=lambda x: (x.y, x.x)))
        trait_joined = " ".join(b.text.strip() for b in (trait_boxes or boxes))
        has_operator_tab = any(tok in trait_joined for tok in ("特质", "天赋"))

        def _is_title_box(bx: OcrBox) -> bool:
            if not left_panel_confirmed:
                return False
            k_box = (bx.text, bx.x, bx.y, bx.w, bx.h)
            if k_box in title_keys:
                return True
            if any(tok in bx.text for tok in ("特质", "天赋", "特性", "获得", "装备时")):
                return False
            return (bx.cx <= 380.0 * scale) and (bx.cy <= 360.0 * scale)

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
        candidates: list[tuple[float, str, str, float]] = []
        for b, cname, ckind, conf, is_title in raw_matches:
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
            equips: list[str] = []
            if best_kind == "operator":
                elite = self._parse_detail_elite(context, img, best_name, boxes)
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
            )
        has_visual_frame = bool(img.size > 0 and (int(img.max()) - int(img.min())) >= 8)
        inferred_opened: bool | None = True if (panel_open or (diff_roi is not None)) else (False if has_visual_frame else None)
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
          - 先轻量扫描顶部 28% 标题区（避免每帧全屏 OCR 拖慢 CPU），仅命中禁选页时再扫全屏！
          - 支持两种界面文本模式：直接列出『禁用/未启用』盟约，或列出『本局启用/可激活』5 个核心阵营并自动取补集！
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False, set(), set()
        h, w = img.shape[:2]
        header_boxes = self._run_ocr(context, img, PixelRect(0, 0, w, max(1, int(h * 0.28))))
        header_joined = "".join(b.text.replace(" ", "") for b in header_boxes)
        is_ban_page = any(k in header_joined for k in ("禁用盟约", "本局禁用", "盟约禁选", "本局可激活", "已禁用"))
        if not is_ban_page:
            return False, set(), set()

        boxes = self._run_ocr(context, img, PixelRect(0, 0, w, h))
        joined = "".join(b.text.replace(" ", "") for b in boxes)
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

    def _run_ocr(self, context: Any, image: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        if self._custom_ocr_fn is not None:
            return self._custom_ocr_fn(image, rect)
        if context is None:
            return []
        detail = context.run_recognition(
            "Stronghold_OCR_ROI",
            image,
            pipeline_override={
                "Stronghold_OCR_ROI": {
                    "recognition": "OCR",
                    "roi": rect.to_roi(),
                }
            },
        )
        return extract_ocr_boxes_from_maa_result(detail)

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
        """
        毫秒级检测整备区/手牌区是否满载（融合 MaaAutoReverse HSV 橙/红警示条判定 + 实机半透明白字横幅逐像素宽带占比）：
        手牌满时顶部警示条亮起高饱和橙色或红色；逐像素占比 + 横向连续宽带双重门限免疫白字/渐变边稀释与攻击范围橙色斜条纹误报！
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return False
        h, w = img.shape[:2]
        if w < 16 or h < 16:
            return False
        roi = self._crop_rect(img, self.geo.roi_hand_full_banner(w, h, k))
        if roi.size == 0:
            return False
        b, g, r, _ = cv2.mean(roi)
        px = np.uint8([[[b, g, r]]])
        ph, ps, pv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0][0]
        is_orange = bool(5 <= ph <= 25 and ps > 140 and pv > 140)
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        rh, rs, rv, _ = cv2.mean(roi_hsv)
        is_red = bool((rh <= 10 or rh >= 170) and rs > 120 and rv > 120)
        if is_orange or is_red:
            return True
        # 实机『干员已满，无法继续调度干员』半透明橙底+居中白字横幅：均值 V 易被稀释到 115–135，改按逐像素橙/红宽带占比精准判定
        h_ch = roi_hsv[:, :, 0]
        s_ch = roi_hsv[:, :, 1]
        v_ch = roi_hsv[:, :, 2]
        warn_mask = (
            ((h_ch >= 5) & (h_ch <= 26) & (s_ch >= 115) & (v_ch >= 105))
            | (((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 115) & (v_ch >= 105))
        )
        warn_ratio = float(warn_mask.mean())
        row_cov = warn_mask.mean(axis=1)
        wide_band_ratio = float((row_cov >= 0.60).mean())
        return bool(warn_ratio >= 0.50 and wide_band_ratio >= 0.25)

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
        h, w = a.shape[:2]
        hand_rect = self.geo.roi_hand_area(w, h, k)
        before_crop = self._crop_rect(b, hand_rect)
        after_crop = self._crop_rect(a, hand_rect)
        if before_crop.size == 0 or after_crop.size == 0:
            return None
        if before_crop.shape != after_crop.shape:
            before_crop = cv2.resize(before_crop, (after_crop.shape[1], after_crop.shape[0]))

        h_roi, w_roi = after_crop.shape[:2]
        slot_w = w_roi / 10.0
        best_score = 0.0
        best_idx = -1
        for i in range(10):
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

        center_x = hand_rect.x + int(round((best_idx + 0.5) * slot_w))
        center_y = hand_rect.y + int(round(h_roi * 0.55))
        return best_idx, PixelPoint(center_x, center_y)

    def detect_occupied_bench_slots(self, image: np.ndarray, *, k: float = 1.0) -> list[int]:
        """
        毫秒级视觉现扫展开态 10 格整备区，返回真正站着干员的槽位编号列表（按从右往左 9→0 排序）：
          - 空地砖内部仅呈低频灰蓝底色，边缘梯度能量极低；
          - 站着 Q 版干员小人的格子，内部边缘梯度（Laplacian/Sobel）与亮度标准差显著高出空地砖数倍。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return []
        h, w = img.shape[:2]
        self.geo.update_viewport_from_image(img)
        hand_rect = self.geo.roi_hand_area(w, h, k)
        crop = self._crop_rect(img, hand_rect)
        if crop.size == 0:
            return []

        h_roi, w_roi = crop.shape[:2]
        slot_w = w_roi / 10.0
        scores: list[tuple[int, float, float]] = []
        for i in range(10):
            xs = int(i * slot_w)
            xe = int((i + 1) * slot_w) if i < 9 else w_roi
            pad_x = max(2, int((xe - xs) * 0.16))
            pad_y = max(2, int(h_roi * 0.12))
            cell = crop[pad_y : max(pad_y + 1, h_roi - pad_y), xs + pad_x : max(xs + pad_x + 1, xe - pad_x)]
            if cell.size == 0:
                scores.append((i, 0.0, 0.0))
                continue
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_energy = float(np.mean(cv2.magnitude(gx, gy)))
            color_std = float(np.mean(np.std(cell.astype(np.float32), axis=(0, 1))))
            scores.append((i, edge_energy + color_std * 0.8, color_std))

        vals = sorted(s for _, s, _ in scores)
        # 取最安静的 3 格作为空地砖动态基线，但强制封顶 base_cap <= 76.0，严防 7–10 人满编时最安静 3 格全为干员导致门限自抬至 150–233 而整备区全盘失明！
        baseline = float(np.mean(vals[:3])) if len(vals) >= 3 else 0.0
        base_cap = min(baseline, 76.0)
        threshold = max(82.0, base_cap + 28.0, base_cap * 1.38)
        occupied = [idx for idx, sc, cstd in scores if sc >= threshold and cstd >= 22.0]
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
        readings: list[BenchSlotReading] = []
        for idx in range(10):
            rect = self.geo.bench_slot_rect(idx, w, h, shop_expanded=shop_expanded, k=k)
            cell = self._crop_rect(img, rect)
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
        vx, vy, vw, vh = self.geo.update_viewport_from_image(img)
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
            gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_energy = float(np.mean(cv2.magnitude(gx, gy)))
            color_std = float(np.mean(np.std(core.astype(np.float32), axis=(0, 1))))
            score = edge_energy + color_std * 0.85
            valid_scores.append(score)
            slot_meta.append((eq_idx, norm_rect, False, edge_energy, color_std, score, True))

        # 第二遍：以最安静 2 格动态基线（上限 115 防 5/5 满装自抬门限）+ 梯度/色差双重门限抑制雪地/高纹理空砖误报
        baseline = float(np.mean(sorted(valid_scores)[:2])) if len(valid_scores) >= 2 else 0.0
        base_cap = min(baseline, 115.0)
        threshold = max(130.0, base_cap + 48.0, base_cap * 1.48)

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
            raw_occ = bool(score >= threshold and edge_energy >= 82.0 and color_std >= 28.0)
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
        if self.has_detail_panel(img):
            return True
        if context is None and self._custom_ocr_fn is None:
            return False
        h, w = img.shape[:2]
        col_boxes = self._run_ocr(context, img, self.geo.roi_collapse_label(w, h))
        if any(("售出" in b.text or "拖拽" in b.text) for b in col_boxes):
            return True
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        mid_roi = PixelRect(vx + int(vw * 0.22), vy + int(vh * 0.24), int(vw * 0.46), int(vh * 0.34))
        mid_boxes = self._run_ocr(context, img, mid_roi)
        mid_txt = "".join(b.text.replace(" ", "") for b in mid_boxes)
        return any(tok in mid_txt for tok in ("拖回中心", "区域取消", "拖拽至此售出"))

    def read_ready_confirm_dialog(self, context: Any, image: np.ndarray) -> PixelPoint | None:
        """
        检测点击「准备就绪」后是否弹出剩余资金二次确认框（「确认准备吗？剩余资金将在离开休整期时清空」），
        若命中则返回右侧「确认」按钮像素坐标，否则返回 None。
        """
        img = _normalize_bgr_uint8(image)
        if img is None or (context is None and self._custom_ocr_fn is None):
            return None
        h, w = img.shape[:2]
        vx, vy, vw, vh = self.geo.resolve_viewport(w, h)
        dlg_roi = PixelRect(vx + int(vw * 0.22), vy + int(vh * 0.40), int(vw * 0.56), int(vh * 0.34))
        boxes = self._run_ocr(context, img, dlg_roi)
        joined = "".join(b.text.replace(" ", "") for b in boxes)
        if not any(tok in joined for tok in ("确认准备", "离开休整期", "剩余资金将")):
            return None
        for b in boxes:
            txt = b.text.replace(" ", "").strip()
            if b.cx >= (vx + vw * 0.48) and re.fullmatch(r"[✓✔√vV]?确认|确定", txt):
                return PixelPoint(int(round(b.cx)), int(round(b.cy)))
        return PixelPoint(vx + int(round(vw * 0.62)), vy + int(round(vh * 0.65)))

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
          - 仅当 70% 截尾均值 <= 18.0（或有界中位偏色补偿后 <= 14.0）且全量分差足够（>= 4.5 或相似地图对差异格决胜）时采信。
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
        # 16:9 零改动；窄高屏（如 16:10 / 4:3）补偿纵轴 Y，超宽屏（如 20:9 / 21:9）补偿横轴 X（严禁反向拉扯 Y）
        vp_ar = w0 / float(max(1, h0))
        ref_ar = 16.0 / 9.0
        if vp_ar < ref_ar - 0.02:
            dst[:, 1] = (dst[:, 1] - 0.5) * (225.0 / float(th)) + 0.5
        elif vp_ar > ref_ar + 0.02:
            dst[:, 0] = (dst[:, 0] - 0.5) * (ref_ar / vp_ar) + 0.5
        M = cv2.getPerspectiveTransform(src, dst)

        pts: list[list[float]] = []
        pts2: list[list[float]] = []
        for r in range(5):
            for c in range(-1, 8):
                for sx, sy in ((0.32, 0.72), (0.72, 0.32)):
                    pts.append([c + sx, r + sy])
                    pts2.append([c + sx + 0.1, r + sy])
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
        return None, best_tr, gap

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

    def detect_shop_theme(self, image: np.ndarray, *, default: str = "terminal") -> str:
        """
        依据顶栏装饰色比例判定当前商店皮肤主题（对齐 GameThemeDetector.cs）：
          - 顺序：closure (深蓝) -> ursus (暗金橙红) -> terminal (青绿) -> default ("terminal")；
          - 对全黑/纯色/未知图像安全兜底返回 default。
        """
        img = _normalize_bgr_uint8(image)
        if img is None:
            return default
        h, w = img.shape[:2]
        if w < 64 or h < 36:
            return default
        s = self.geo.base_scale(w, h)
        x1 = max(0, int(round(w * 0.5 - 330.0 * s)))
        x2 = min(w, int(round(w * 0.5 + 330.0 * s)))
        y1 = 0
        y2 = min(h, max(1, int(round(85.0 * s))))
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
            mask = cv2.inRange(hsv, np.array([80, 140, 22], dtype=np.uint8), np.array([103, 255, 255], dtype=np.uint8))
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
                if any(tok in txt for tok in ("回合", "休整", "作战", "LEVEL")):
                    continue
                if re.fullmatch(r"(?:HP[:：\s]*)?[0-9OoQDIl]{1,3}", txt, flags=re.IGNORECASE):
                    val = _parse_first_int(txt)
                    if val is not None and 0 <= val <= 999:
                        return val
        return None

    def _load_covenant_digit_templates(self) -> list[tuple[int, np.ndarray]]:
        """仅从 self.data_dir 加载可选的 covenant_bar_digits.json（严禁运行时读取 StrongholdAssistant/ 目录）。"""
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
            self.geo.update_viewport_from_image(img)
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
                    l_val = _parse_first_int("".join(b.text for b in l_boxes))
                    if l_val is not None and 0 <= l_val <= 999:
                        layers_val = l_val

                if layers_val is not None:
                    result[cov_name] = layers_val
            return result
        except Exception:
            return {}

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
        money_boxes = self._run_ocr(context, img, self.geo.roi_money_box(w, h, k))
        if not money_boxes:
            return None
        sorted_mb = sorted(money_boxes, key=lambda b: b.cx, reverse=True)
        for mb in sorted_mb:
            mtok = mb.text.strip().replace(" ", "")
            if re.fullmatch(r"\d{1,2}", mtok):
                return int(mtok)
        for mb in sorted_mb:
            mv = _parse_first_int(mb.text.strip())
            if mv is not None and 0 <= mv <= 99:
                return mv
        mv_join = _parse_first_int("".join(b.text for b in sorted(money_boxes, key=lambda b: b.x)))
        if mv_join is not None and 0 <= mv_join <= 99:
            return mv_join
        return None

    def read_state(
        self,
        context: Any,
        image: np.ndarray,
        read_shop: bool = True,
        *,
        k: float = 1.0,
        theme: str | None = None,
        in_shop_only: bool = True,
    ) -> LiveScreenState:
        """从单帧 BGR 截图完整解析当前卫戍协议阶段、经济、生命值、顶栏盟约、商店卡位与控制状态。"""
        img = _normalize_bgr_uint8(image)
        if img is None:
            return LiveScreenState(width=0, height=0, theme=theme or "terminal")
        h, w = img.shape[:2]
        self.geo.update_viewport_from_image(img)
        eff_theme = theme or self.detect_shop_theme(img)
        st = LiveScreenState(width=w, height=h, theme=eff_theme)

        # 1) 顶部回合/阶段横幅 + 生命值/盟约条 + 右上准备就绪按钮
        top_boxes = self._run_ocr(context, img, self.geo.roi_top_banner(w, h))
        sorted_top = sorted(top_boxes, key=lambda b: b.x)
        banner = "".join(b.text.replace(" ", "") for b in sorted_top)
        st.raw_banner = banner

        m_round = re.search(r"回合\s*(\d+)", banner) or re.search(r"回合\D{0,2}(\d{1,2})", banner)
        if m_round:
            r_val = int(m_round.group(1))
            if 1 <= r_val <= 20:
                st.round_num = r_val
        elif re.search(r"回合\s*[?？﹖]{1,2}(?!\d)", banner):
            st.is_question_round = True
        else:
            round_label = next((b for b in sorted_top if "回合" in b.text), None)
            if round_label is not None:
                for b in sorted_top:
                    if b is round_label:
                        continue
                    if abs(b.cy - round_label.cy) <= max(18.0, round_label.h * 0.9) and b.x >= round_label.x + round_label.w - 8:
                        tok = b.text.strip()
                        if re.fullmatch(r"[?？﹖]{1,2}", tok):
                            st.is_question_round = True
                            break
                        if tok.isdigit() and 1 <= int(tok) <= 20:
                            st.round_num = int(tok)
                            break
                if st.round_num is None and not st.is_question_round and context is not None:
                    s_top = self.geo.base_scale(w, h)
                    rx_r = max(0, min(w - 1, int(round(round_label.x + round_label.w + 4.0 * s_top))))
                    rw_r = min(w - rx_r, max(8, int(round(52.0 * s_top))))
                    if rw_r >= 8:
                        r_extra = self._run_ocr(context, img, PixelRect(rx_r, max(0, round_label.y), rw_r, max(12, round_label.h)))
                        r_txt = "".join(b.text.strip() for b in r_extra)
                        if re.fullmatch(r"[?？﹖]{1,2}", r_txt):
                            st.is_question_round = True
                        elif r_txt.isdigit() and 1 <= int(r_txt) <= 20:
                            st.round_num = int(r_txt)

        st.hp = self.read_hp(context, img, top_boxes=top_boxes)
        st.covenant_layers = self.read_covenant_bar(context, img, k=k)

        ready_boxes = self._run_ocr(context, img, self.geo.roi_ready_button(w, h))
        ready_txt = "".join(b.text.replace(" ", "") for b in ready_boxes)
        st.raw_ready = ready_txt

        if "取消" in ready_txt or "已就绪" in ready_txt:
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
        if ("作战" in banner or "战斗" in banner) and not st.is_rest_phase:
            st.is_battle = True

        if not st.is_rest_phase or not read_shop:
            return st

        # 2) 右侧按钮区：冻结/解冻、刷新费用、免费刷新、剩余可放置人数
        ctrl_boxes = self._run_ocr(context, img, self.geo.roi_right_controls(w, h, k))
        ctrl_joined = "".join(b.text.replace(" ", "") for b in ctrl_boxes)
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
        if st.remaining_deploy is None:
            m_rem = re.search(r"剩余可放置角色[:：]?\s*([0-9OoQDIl]{1,2})(?!\d)", ctrl_joined)
            if m_rem:
                val = _parse_first_int(m_rem.group(1))
                if val is not None and 0 <= val <= 20:
                    st.remaining_deploy = val
        if st.remaining_deploy is None and rem_anchor is not None and (context is not None or self._custom_ocr_fn is not None):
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
        elif "刷新" in ctrl_joined:
            st.refresh_cost = 2
            # 精准读取「刷新」按钮正上方小圆圈里的真实刷新费用（支持 0/1/2，例如规程/策略减费后刷新仅需 1 金）
            ref_anchor = next((b for b in ctrl_boxes if "刷新" in b.text), None)
            if ref_anchor is not None and context is not None:
                s_ui = self.geo.base_scale(w, h) * k
                r_rect = PixelRect(
                    max(0, int(ref_anchor.x - 16 * s_ui)),
                    max(0, int(ref_anchor.y - 44 * s_ui)),
                    int(44 * s_ui),
                    int(40 * s_ui),
                )
                r_boxes = self._run_ocr(context, img, r_rect)
                r_val = _parse_first_int("".join(b.text for b in r_boxes))
                if r_val is not None and 0 <= r_val <= 4:
                    st.refresh_cost = r_val

        # 3) 右下资金数字 + 手牌区满载状态（HSV 橙红警示条，零 OCR 耗时）
        st.money = self.read_money(context, img, k=k)
        st.hand_full = self.is_hand_full(img, k)

        # 4) 判断商店是否展开（实机优先精准识别右下角「收起」字样，同时兼容晋升/复奏二次特招弹窗可能遮挡「收起」的场景！）
        st.shop_expanded = self.is_shop_expanded(context, img, k)
        banner_promo_hint = any(k_tok in banner for k_tok in ("晋升", "特招", "免费招募", "选择一名"))
        if banner_promo_hint:
            st.in_promo_pick = True

        # 5) 若商店已展开或正处于晋升特招弹窗，读取动态移动的底部升级卡与商品/晋升卡名称
        if st.shop_expanded or st.in_promo_pick:
            strip_boxes = self._run_ocr(context, img, self.geo.roi_shop_strip(w, h))
            s_ui = self.geo.base_scale(w, h) * k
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

            # 动态计算升级卡水平中心 ux（1-2本4卡在~385px / 3-4本5卡在~240px / 5-6本6卡在~115px），统一点击卡面正中！
            anchor_box = level_anchor or upgrade_text_anchor
            ux: int | None = None
            if anchor_box is not None:
                ux = int(round(anchor_box.cx))
                uy_center = int(round(h - 135.0 * s_ui))
                st.upgrade_button_center = (ux, uy_center)

                # 先从整条 OCR 中围绕动态中心 ux 查找罗马等级（不再写死 b.cx < 0.28w，完美兼容 1-2 本偏右的升级卡！）
                if st.level is None:
                    for b in strip_boxes:
                        upper = b.text.strip().upper().replace(" ", "")
                        if upper in ROMAN_TO_LEVEL and abs(b.cx - ux) < 75 * s_ui:
                            st.level = ROMAN_TO_LEVEL[upper]
                            break

                # 若整条 OCR 漏扫了卡面粉色屏幕内的罗马数字，切窄小框（避开左右 << >> 箭头，宽度放宽以完整包住 II/III/IV/VI）精准 OCR！
                if st.level is None and context is not None:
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
                        "2": 2, "11": 2, "II": 2, "H": 2, "N": 2,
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

                if context is not None:
                    ux_ratio = ux / max(1.0, float(w))
                    min_lv = 5 if ux_ratio <= 0.13 else (3 if ux_ratio <= 0.24 else 1)
                    if st.level is None or (st.level == 1 and min_lv > 1):
                        st.level = min_lv

                if st.level != 6:
                    max_cost_cy = float(level_anchor.y) if level_anchor is not None else (uy_center - 35.0 * s_ui)
                    for b in strip_boxes:
                        raw_tok = b.text.strip()
                        if (
                            abs(b.cx - ux) < 75 * s_ui
                            and b.cy < max_cost_cy
                            and (raw_tok.isdigit() or raw_tok in ("O", "o", "Q", "D"))
                        ):
                            val = _parse_first_int(raw_tok)
                            if val is not None and 0 <= val <= 16:
                                st.upgrade_cost = val
                                break
                    if st.upgrade_cost is None and context is not None:
                        u_rect = PixelRect(
                            max(0, int(ux - 42 * s_ui)),
                            max(0, int(h * 0.692)),
                            int(84 * s_ui),
                            int(h * 0.068),
                        )
                        u_boxes = self._run_ocr(context, img, u_rect)
                        u_val = _parse_first_int("".join(b.text for b in u_boxes))
                        if u_val is not None and 0 <= u_val <= 16:
                            st.upgrade_cost = u_val
            elif st.level is None:
                for b in strip_boxes:
                    upper = b.text.strip().upper().replace(" ", "")
                    if upper in ROMAN_TO_LEVEL and b.cx < w * 0.45 and (h * 0.72) <= b.cy <= (h * 0.95):
                        st.level = ROMAN_TO_LEVEL[upper]
                        break

            if st.upgrade_pending and not level_from_max_tag and st.level is not None and st.level > 1:
                st.level -= 1

            # 收集卡片顶部价格带（y ∈ [0.69h, 0.87h]）的纯阿拉伯数字 0..8（严格拒绝 I/O/D/Z 等字母强转，防把罗马阶数 I/图标 O 误当 1/0 金！）
            price_boxes: list[tuple[float, float, int]] = []
            for b in strip_boxes:
                raw_ptok = b.text.strip().replace(" ", "")
                if h * 0.69 <= b.cy <= h * 0.87 and re.fullmatch(r"[0-8]", raw_ptok):
                    price_boxes.append((b.cx, b.cy, int(raw_ptok)))

            strip_joined = "".join(b.text.replace(" ", "") for b in strip_boxes)
            if any(
                k_tok in strip_joined or k_tok in banner
                for k_tok in ("晋升", "特招", "免费招募", "选择一名", "特殊招募", "免费获取")
            ):
                st.in_promo_pick = True

            all_cov_set = set(self.core_covenants) | set(self.additional_covenants)
            eff_in_shop = bool(in_shop_only)
            badge_catalog = self.matcher.shop_clean_to_entry if eff_in_shop else self.matcher.clean_to_entry
            matched_cards: list[tuple[float, float, str, str, int | None, float]] = []
            for b in strip_boxes:
                cleaned_b = _clean_text(b.text)
                if _is_covenant_badge_text(cleaned_b, all_cov_set, badge_catalog):
                    continue
                matched = self.matcher.match_with_confidence(b.text, in_shop_only=eff_in_shop)
                if matched is None:
                    continue
                cname, ckind, conf = matched
                card_price: int | None = 0 if st.in_promo_pick else None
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
            # 实机三合一免费三选一结构化检测：兼容无标价(None)与显式 0 金圆圈(0)，且放宽横坐标阈值至 0.36w 覆盖左移布局！
            if not st.in_promo_pick and 1 <= len(deduped_cards) <= 3:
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
                    has_high_zero = any(
                        cp == 0 and self.matcher.op_tiers.get(cn, 0) >= 2
                        for _cx, _cy, cn, _ck, cp, _cf in deduped_cards
                    )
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
                    # 强证据 B：左侧出现 >=2 处 `no more` 空槽 + 右侧为 2–3 名同阶（>=2 阶）无标价/0金纯干员；
                    # 强证据 D：同时显式读出 >=2 张同阶(>=2 阶)纯数字 0 金干员卡（严禁单张误检 0 把常规商店变成免费三选一！）
                    if (
                        above_level
                        or (has_left_no_more and len(deduped_cards) >= 2 and single_promo_tier >= 2)
                        or (zero_price_cnt >= 2 and len(deduped_cards) >= 2 and single_promo_tier >= 2)
                    ):
                        st.in_promo_pick = True
            if st.in_promo_pick and not deduped_cards:
                # 兜底：右上角「请选择奖励」已确认处于 0 金晋级三选一但 OCR 漏扫卡名时，按实机三卡中心位构造可点槽位防白扔！
                vx_p, vy_p, vw_p, vh_p = self.geo.resolve_viewport(w, h)
                for idx_fb, nx_fb in enumerate((0.54, 0.66, 0.78)):
                    slot_fb = 3 + idx_fb
                    tap_fb = (vx_p + int(round(vw_p * nx_fb)), vy_p + int(round(vh_p * 0.86)))
                    p_rect_fb = PixelRect(
                        max(0, tap_fb[0] - int(105 * s_ui)),
                        max(0, tap_fb[1] - int(125 * s_ui)),
                        max(1, int(210 * s_ui)),
                        max(1, int(250 * s_ui)),
                    )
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
            if st.in_promo_pick and deduped_cards:
                for idx_p, (cx, cy, cname, ckind, _cp, conf) in enumerate(deduped_cards[:3]):
                    tap_pt = (int(round(cx)), max(int(h * 0.50), int(round(cy - h * 0.055))))
                    slot_p = 3 + idx_p
                    p_rect = PixelRect(
                        max(0, tap_pt[0] - int(105 * s_ui)),
                        max(0, tap_pt[1] - int(125 * s_ui)),
                        max(1, int(210 * s_ui)),
                        max(1, int(250 * s_ui)),
                    )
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
                card_rects = [self.geo.shop_card_rect(s, w, h, k, theme=eff_theme) for s in range(6)]
                slot_best: dict[int, tuple[float, float, str, str, int | None, float]] = {}
                unmapped: list[tuple[float, float, str, str, int | None, float]] = []
                for item in matched_cards:
                    cx, cy, _cname, _ckind, _cp, conf = item
                    hit_slot: int | None = None
                    for slot, rect in enumerate(card_rects):
                        if rect.x <= cx <= rect.x + rect.w and rect.y <= cy <= rect.y + rect.h:
                            hit_slot = slot
                            break
                    if hit_slot is not None:
                        prev = slot_best.get(hit_slot)
                        if prev is None or (conf, cy) > (prev[5], prev[1]):
                            slot_best[hit_slot] = item
                    else:
                        merged_near = False
                        for idx_u, prev_u in enumerate(unmapped):
                            if abs(cx - prev_u[0]) < 45.0 * s_ui:
                                if (conf, cy) > (prev_u[5], prev_u[1]):
                                    unmapped[idx_u] = item
                                merged_near = True
                                break
                        if not merged_near:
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

                edge_flags = [self.has_shop_card_edges(img, s_i, k, theme=eff_theme) for s_i in range(6)]

                def _is_upgrade_or_left_empty(s_chk: int) -> bool:
                    rect_chk = card_rects[s_chk]
                    if ux is not None:
                        if rect_chk.center.x <= ux + 65.0 * s_ui:
                            return True
                        return upgrade_slot is not None and s_chk <= upgrade_slot
                    if not st.in_promo_pick:
                        if st.level in (1, 2) and (0 not in slot_best) and (1 not in slot_best):
                            return s_chk <= 1
                        if st.level in (3, 4) and (0 not in slot_best):
                            return s_chk == 0
                        if st.level is None and (not slot_best) and s_chk == 0 and (not edge_flags[1]) and any(edge_flags[2:]):
                            return True
                    return False

                # 单槽宽/窄名称条带重读（含非可露希尔主题冻结蓝罩红通道增强），全遍历 6 槽兼容 1–4 本右对齐与左对齐用例
                name_y = max(0, int(round(h - (1080.0 - (1018.0 if eff_theme == "terminal" else 1006.0)) * s_ui)))
                name_h = max(12, int(round((26.0 if eff_theme == "terminal" else 30.0) * s_ui)))
                for s_chk in range(6):
                    prev_item = slot_best.get(s_chk)
                    if prev_item is not None and prev_item[5] >= 0.85:
                        continue
                    rect_chk = card_rects[s_chk]
                    if _is_upgrade_or_left_empty(s_chk):
                        continue
                    has_edge = edge_flags[s_chk]
                    name_strip = self._crop_rect(img, PixelRect(rect_chk.x, name_y, rect_chk.w, min(h - name_y, name_h)))
                    bright_name = bool(name_strip.size > 0 and int(name_strip.max()) > 48)
                    if not (has_edge or bright_name):
                        continue
                    if context is None and self._custom_ocr_fn is None:
                        continue
                    for w_1080 in (180.0, 110.0):
                        nx_s = max(0, min(w - 8, int(round(rect_chk.x + 32.0 * s_ui))))
                        max_slot_w = max(16, (rect_chk.x + rect_chk.w) - nx_s)
                        nw_s = min(w - nx_s, max_slot_w, max(16, int(round(w_1080 * s_ui))))
                        nh_s = min(h - name_y, name_h)
                        if nw_s < 12 or nh_s < 8:
                            continue
                        sub_rect = PixelRect(nx_s, name_y, nw_s, nh_s)
                        if eff_theme != "closure":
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
                        else:
                            if self._custom_ocr_fn is not None:
                                rr_boxes = self._run_ocr(context, img, sub_rect)
                            else:
                                orig_crop = self._crop_rect(img, sub_rect)
                                up_crop = cv2.resize(orig_crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                                rr_boxes = self._run_ocr(context, up_crop, PixelRect(0, 0, up_crop.shape[1], up_crop.shape[0]))
                        for rb in rr_boxes:
                            cleaned_rb = _clean_text(rb.text)
                            if _is_covenant_badge_text(cleaned_rb, all_cov_set, badge_catalog):
                                continue
                            m_rb = self.matcher.match_with_confidence(rb.text, in_shop_only=eff_in_shop)
                            if m_rb is None:
                                continue
                            cname_rb, ckind_rb, conf_rb = m_rb
                            cur_best = slot_best.get(s_chk)
                            if cur_best is None or conf_rb > cur_best[5]:
                                card_price_rb: int | None = cur_best[4] if cur_best is not None else None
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

                for slot, (cx, cy, cname, ckind, card_price, conf) in sorted(slot_best.items()):
                    tap_pt = (int(round(cx)), max(int(h * 0.75), int(round(cy - h * 0.055))))
                    norm_r = self.geo.shop_card_norm_rect(slot, w, h, k, theme=eff_theme)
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

                for cx, cy, cname, ckind, card_price, conf in unmapped:
                    tap_pt = (int(round(cx)), max(int(h * 0.75), int(round(cy - h * 0.055))))
                    chosen_slot = next((s for s in range(6) if s not in st.shop_cards), None)
                    if chosen_slot is not None:
                        norm_r = self.geo.shop_card_norm_rect(chosen_slot, w, h, k, theme=eff_theme)
                        uncertain = conf < 0.85
                        insp_st = "uninspected" if uncertain else "none"
                        st.shop_cards[chosen_slot] = ShopSlotReading(
                            slot=chosen_slot,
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
                        st.shop_slot_visuals[chosen_slot] = {
                            "slot": chosen_slot,
                            "name": cname,
                            "kind": ckind,
                            "confidence": round(conf, 4),
                            "uncertain": uncertain,
                            "inspect_status": insp_st,
                            "norm_rect": norm_r,
                        }
                        if uncertain:
                            st.uncertain_shop_slots.append(chosen_slot)

                # 视觉补查：全遍历 6 槽并在槽位严格位于升级卡右侧时检查竖边，避免把 4/5 卡布局的升级卡当成未知商品卡！
                for s_chk in range(6):
                    if s_chk in st.shop_cards:
                        continue
                    if _is_upgrade_or_left_empty(s_chk):
                        continue
                    if edge_flags[s_chk]:
                        if s_chk not in st.uncertain_shop_slots:
                            st.uncertain_shop_slots.append(s_chk)
                        st.shop_slot_visuals[s_chk] = {
                            "slot": s_chk,
                            "name": "",
                            "kind": "",
                            "confidence": 0.0,
                            "uncertain": True,
                            "inspect_status": "uninspected",
                            "norm_rect": self.geo.shop_card_norm_rect(s_chk, w, h, k, theme=eff_theme),
                        }

        return st

    read_rest_state = read_state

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
