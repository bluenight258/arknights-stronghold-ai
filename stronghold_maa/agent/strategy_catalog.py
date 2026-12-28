"""
===============================================================================
卫戍协议官方策略单一权威目录（strategy_catalog.py）
===============================================================================
职责：
  1. 统一读取官方 strategies.json，并合并 AlphaArk 的 bands.json（若存在）以补充准确的
     skills[].type（30 纯被动 / 30 纯主动 / 1 混合 band_equipment）与 bondIds；
  2. 提供冻结数据类 StrategyEntry 与带路径缓存的 load_strategy_catalog(data_dir=None)，
     严格保持官方 sortId 顺序（当前 V3_1_1 共 61 条）；
  3. 导出全局唯一权威策略集合 ALL_STRATEGY_IDS、显示名映射 STRATEGY_LABELS，以及
     get_strategy_entry / format_strategy_label / normalize_strategy_ocr_text /
     build_strategy_alias_map，供视觉识别、后端选策、ONNX/AlphaArk 大脑与 WebUI 复用；
  4. 数据文件缺失或损坏时优雅回退至内置字典，绝不抛出未捕获异常。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

from .model_catalog import shared_data

_AGENT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _AGENT_DIR.parent
_WORKSPACE = _MAA_ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"

if _RL_DIR.is_dir() and str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

try:
    from env import STRAT_META as _ENV_STRAT_META  # type: ignore[import-not-found]
except Exception:
    _ENV_STRAT_META: dict[str, tuple[int, str, int, str | None, bool, bool]] = {}

BOND_ID_TO_COVENANT: dict[str, str] = {
    "yanShip": "炎",
    "sargonShip": "萨尔贡",
    "victoriaShip": "维多利亚",
    "egirShip": "阿戈尔",
    "kazimierzShip": "卡西米尔",
    "kjeragShip": "谢拉格",
    "siracusaShip": "叙拉古",
    "lethaniaShip": "莱塔尼亚",
    "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚",
}

_CORE_COVENANTS: tuple[str, ...] = tuple(BOND_ID_TO_COVENANT.values())
_SOLO_STANDARD_MODES: frozenset[str] = frozenset(f"mode_single_{n}" for n in range(1, 21))

# 兼容历史硬编码错名别名，便于 OCR 与旧配置平滑向后兼容
_LEGACY_STRATEGY_ALIASES: dict[str, tuple[str, ...]] = {
    "band_bond": ("精诚合作", "精诚合作贾维"),
    "band_pepe": ("流沙掘金", "流沙掘金佩佩"),
}

# 血狼多策略扩展中已有记录的经济/战斗倾向标记
_EXTRA_TRAIT_FLAGS: dict[str, tuple[bool, bool]] = {
    "band_harold": (True, False),
    "band_damaztic": (True, True),
    "band_bond": (True, False),
    "band_pepe": (True, False),
}

# 数据文件完全缺失时的内置兜底策略清单（保持官方名称与血量）
# 字段：(id, name, initiator, hp, strategy_type, linked_cov, is_eco, is_cbt)
_BUILTIN_FALLBACK_SPECS: tuple[tuple[str, str, str, int, str, str | None, bool, bool], ...] = (
    ("band_amiya", "众志合一", "阿米娅", 25, "passive", None, False, True),
    ("band_sarkazb", "坚不可摧", "歌利亚", 40, "passive", None, False, True),
    ("band_ioleta", "统御号令", "伊奥莱塔·罗素", 29, "passive", None, False, True),
    ("band_jesica", "集结指示", "杰西卡", 22, "passive", None, True, False),
    ("band_smith", "全力熔铸", "奥达", 26, "passive", None, True, True),
    ("band_weakness", "以己之长", "陈", 26, "passive", None, False, True),
    ("band_lmlee", "得闲饮茶", "老鲤", 27, "passive", None, True, False),
    ("band_amedic", "外勤医疗", "Touch", 28, "passive", None, False, True),
    ("band_damaztic", "变形同构", "“变形者集群”", 22, "passive", None, True, True),
    ("band_cannot", "利滚利", "坎诺特", 27, "passive", None, True, False),
    ("band_closeout", "打包速递", "拜松", 23, "active", None, True, False),
    ("band_pith", "优等生", "Pith", 24, "passive", None, False, True),
    ("band_bonus", "二重奏", "复奏", 18, "passive", None, True, True),
    ("band_sargon", "沙洲梦魇", "娜仁图亚", 24, "passive", "萨尔贡", True, True),
    ("band_pepe", "博学多通", "佩佩", 23, "passive", "萨尔贡", True, False),
    ("band_victoria", "自发制造", "洛洛", 25, "passive", "维多利亚", True, True),
    ("band_harold", "人才盲盒", "哈洛德", 23, "passive", "维多利亚", True, False),
    ("band_clementia", "崇高牺牲", "克莱门莎", 26, "passive", "阿戈尔", False, True),
    ("band_mlynar", "业务指标", "玛恩纳", 28, "passive", "卡西米尔", True, False),
    ("band_kjerag2", "不融信念", "耶拉", 23, "passive", "谢拉格", True, True),
    ("band_kjerag", "雪域礼赠", "休露丝", 23, "passive", "谢拉格", True, False),
    ("band_siracusa", "量体裁衣", "裁度", 26, "passive", "叙拉古", True, True),
    ("band_bond", "团伙行动", "贾维", 24, "passive", "叙拉古", True, False),
)

_OCR_STRIP_RE = re.compile(
    r"[\s\u00b7\u2022\u30fb\-_\u2014\u2013\u2015\uff0d:：,，、\.。!！\?？;；"
    r"'\"\u201c\u201d\u2018\u2019【】\[\]\(\)（）<>《》「」『』\{\}/\\|]+"
)
_OUTER_QUOTES = "\"'\u201c\u201d\u2018\u2019「」『』"
_MIDDOT_SEPS = ("\u00b7", "\u2022", "\u30fb")


@dataclass(frozen=True)
class StrategyEntry:
    """单条官方开局策略的不可变权威元数据。"""

    id: str
    name: str
    initiator: str
    label: str
    hp: int
    strategy_type: str
    linked_cov: str | None
    inactive_modes: tuple[str, ...]
    coop_only: bool
    modeled_in_onnx: bool
    aliases: tuple[str, ...]
    sort_id: int = 0
    bond_ids: tuple[str, ...] = ()
    is_eco: bool = False
    is_cbt: bool = False
    description: str = ""
    unlock_requirement: str = ""


def normalize_strategy_ocr_text(text: str) -> str:
    """归一化策略 OCR 文本：去除空白与常见标点（含中文弯引号“”），英文字母统一小写，不破坏汉字。"""
    if not text:
        return ""
    return _OCR_STRIP_RE.sub("", str(text)).strip().lower()


def _strip_outer_quotes(text: str) -> str:
    return str(text or "").strip().strip(_OUTER_QUOTES).strip()


def _build_label(name: str, initiator: str) -> str:
    clean_name = _strip_outer_quotes(name) or str(name or "").strip()
    clean_init = _strip_outer_quotes(initiator) or str(initiator or "").strip()
    if clean_name and clean_init:
        return f"{clean_name}({clean_init})"
    return clean_name or clean_init


def _build_aliases(sid: str, name: str, initiator: str) -> tuple[str, ...]:
    candidates: list[str] = []
    norm_name = normalize_strategy_ocr_text(name)
    norm_init = normalize_strategy_ocr_text(initiator)
    if norm_name:
        candidates.append(norm_name)
    if len(norm_init) >= 2:
        candidates.append(norm_init)
    for sep in _MIDDOT_SEPS:
        if sep in initiator:
            short_init = normalize_strategy_ocr_text(initiator.split(sep, 1)[0])
            if len(short_init) >= 2:
                candidates.append(short_init)
                if norm_name:
                    candidates.append(norm_name + short_init)
            break
    if norm_name and norm_init:
        candidates.append(norm_name + norm_init)
    for legacy in _LEGACY_STRATEGY_ALIASES.get(sid, ()):
        norm_legacy = normalize_strategy_ocr_text(legacy)
        if norm_legacy:
            candidates.append(norm_legacy)
    return tuple(dict.fromkeys(candidates))


def _classify_strategy_type(description: str, band_entry: dict[str, Any] | None) -> str:
    desc = str(description or "")
    has_passive_text = "被动效果" in desc
    has_active_text = ("点击使用" in desc) or ("拖拽使用" in desc)
    skill_types: set[str] = set()
    if isinstance(band_entry, dict):
        for sk in band_entry.get("skills") or ():
            if isinstance(sk, dict) and sk.get("type"):
                skill_types.add(str(sk["type"]).strip().upper())
    has_active = ("ACTIVE" in skill_types) or has_active_text
    has_passive = ("PASSIVE" in skill_types) or has_passive_text
    if has_active and has_passive:
        return "hybrid"
    if has_active:
        return "active"
    return "passive"


def _resolve_linked_cov(
    sid: str,
    description: str,
    bond_ids: tuple[str, ...],
) -> str | None:
    for bid in bond_ids:
        cov = BOND_ID_TO_COVENANT.get(bid)
        if cov:
            return cov
    meta = _ENV_STRAT_META.get(sid)
    if meta is not None and meta[3]:
        return str(meta[3])
    desc = str(description or "")
    for cov in _CORE_COVENANTS:
        if f"【{cov}】" in desc:
            return cov
    return None


def _is_coop_only(inactive_modes: tuple[str, ...]) -> bool:
    if not inactive_modes:
        return False
    mode_set = set(inactive_modes)
    return _SOLO_STANDARD_MODES.issubset(mode_set)


def _safe_int(val: Any, default: int = 25) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _file_sig(path: Path | None) -> tuple[str, int, int] | None:
    if path is None:
        return None
    try:
        st = path.stat()
        return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _resolve_sources(data_dir: str | Path | None) -> tuple[Path | None, Path | None]:
    if data_dir is not None:
        base = Path(data_dir)
        strat_path = base / "strategies.json"
        found_strat = strat_path if strat_path.is_file() else None
        bands_candidates = (
            base / "bands.json",
            shared_data(base.parent / "models", "bands.json") / "bands.json",
            shared_data(_MAA_ROOT / "models", "bands.json") / "bands.json",
        )
        # 显式传入不含 strategies.json 的目录时，仅当该目录自带 bands.json 才使用之，
        # 否则返回 (None, None) 以触发可控的内置兜底逻辑
        if found_strat is None:
            local_bands = base / "bands.json"
            return None, (local_bands if local_bands.is_file() else None)
        found_bands = next((p for p in bands_candidates if p.is_file()), None)
        return found_strat, found_bands

    strat_candidates = (
        _MAA_ROOT / "data" / "strategies.json",
        _RL_DIR / "data" / "strategies.json",
        _MAA_ROOT / "resource" / "data" / "strategies.json",
    )
    bands = shared_data(_MAA_ROOT / "models", "bands.json") / "bands.json"
    found_strat = next((p for p in strat_candidates if p.is_file()), None)
    return found_strat, bands if bands.is_file() else None


def _read_json_safe(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_fallback_entries() -> tuple[StrategyEntry, ...]:
    entries: list[StrategyEntry] = []
    seen: set[str] = set()
    for sort_idx, (sid, name, initiator, hp, stype, cov, is_eco, is_cbt) in enumerate(
        _BUILTIN_FALLBACK_SPECS, start=1
    ):
        entries.append(
            StrategyEntry(
                id=sid,
                name=name,
                initiator=initiator,
                label=_build_label(name, initiator),
                hp=hp,
                strategy_type=stype,
                linked_cov=cov,
                inactive_modes=(),
                coop_only=False,
                modeled_in_onnx=sid in _ENV_STRAT_META,
                aliases=_build_aliases(sid, name, initiator),
                sort_id=sort_idx,
                bond_ids=(),
                is_eco=is_eco,
                is_cbt=is_cbt,
            )
        )
        seen.add(sid)

    # 若 env.STRAT_META 中存在任何新增建模策略，也纳入兜底
    next_sort = len(entries) + 1
    for sid, meta in _ENV_STRAT_META.items():
        if sid in seen:
            continue
        raw_label = str(meta[1] or sid).strip()
        name = raw_label
        initiator = ""
        if "(" in raw_label and raw_label.endswith(")"):
            left, right = raw_label.rsplit("(", 1)
            name = left.strip() or raw_label
            initiator = right[:-1].strip()
        entries.append(
            StrategyEntry(
                id=sid,
                name=name,
                initiator=initiator,
                label=_build_label(name, initiator) if initiator else raw_label,
                hp=_safe_int(meta[2], 25),
                strategy_type="active" if sid == "band_closeout" else "passive",
                linked_cov=str(meta[3]) if meta[3] else None,
                inactive_modes=(),
                coop_only=False,
                modeled_in_onnx=True,
                aliases=_build_aliases(sid, name, initiator),
                sort_id=next_sort,
                bond_ids=(),
                is_eco=bool(meta[4]),
                is_cbt=bool(meta[5]),
            )
        )
        seen.add(sid)
        next_sort += 1
    return tuple(entries)


def _build_entries_from_sources(
    strat_path: Path | None,
    bands_path: Path | None,
) -> tuple[StrategyEntry, ...]:
    strat_doc = _read_json_safe(strat_path)
    bands_doc = _read_json_safe(bands_path)

    strat_items: list[dict[str, Any]] = []
    if isinstance(strat_doc, dict) and isinstance(strat_doc.get("strategies"), list):
        strat_items = [x for x in strat_doc["strategies"] if isinstance(x, dict)]
    elif isinstance(strat_doc, list):
        strat_items = [x for x in strat_doc if isinstance(x, dict)]

    bands_map: dict[str, dict[str, Any]] = {}
    if isinstance(bands_doc, dict):
        for k, v in bands_doc.items():
            if isinstance(v, dict):
                bid = str(v.get("bandId") or k or "").strip()
                if bid:
                    bands_map[bid] = v

    if not strat_items and not bands_map:
        return _build_fallback_entries()

    # 以 strategies.json 为主，并合并 bands.json 中可能存在的补充字段或新条目
    ordered_records: list[tuple[int, int, str, dict[str, Any] | None, dict[str, Any] | None]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(strat_items, start=1):
        sid = str(item.get("id") or "").strip()
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)
        band_entry = bands_map.get(sid)
        sort_id = _safe_int(
            band_entry.get("sortId") if isinstance(band_entry, dict) else None,
            default=idx,
        )
        ordered_records.append((sort_id, idx, sid, item, band_entry))

    extra_idx = len(ordered_records) + 1
    for sid, band_entry in bands_map.items():
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        sort_id = _safe_int(band_entry.get("sortId"), default=extra_idx)
        ordered_records.append((sort_id, extra_idx, sid, None, band_entry))
        extra_idx += 1

    ordered_records.sort(key=lambda rec: (rec[0], rec[1]))

    entries: list[StrategyEntry] = []
    for sort_id, _idx, sid, item, band_entry in ordered_records:
        raw_name = ""
        raw_init = ""
        raw_hp: Any = None
        raw_desc = ""
        raw_unlock = ""
        raw_inactive: list[Any] = []

        if item is not None:
            raw_name = str(item.get("name") or "").strip()
            raw_init = str(item.get("initiator") or "").strip()
            raw_hp = item.get("initialHp")
            raw_desc = str(item.get("description") or "").strip()
            raw_unlock = str(item.get("unlockRequirement") or "").strip()
            if isinstance(item.get("inactiveModes"), list):
                raw_inactive = list(item["inactiveModes"])

        if band_entry is not None:
            if not raw_name:
                raw_name = str(band_entry.get("effectName") or "").strip()
            if not raw_init:
                raw_init = str(band_entry.get("name") or "").strip()
            if raw_hp is None:
                raw_hp = band_entry.get("totalHp")
            if not raw_desc:
                raw_desc = str(band_entry.get("desc") or "").strip()
            if not raw_inactive and isinstance(band_entry.get("inactiveModeIds"), list):
                raw_inactive = list(band_entry["inactiveModeIds"])

        if not raw_name:
            raw_name = sid
        hp = _safe_int(raw_hp, default=25)

        bond_ids: tuple[str, ...] = ()
        if band_entry is not None and isinstance(band_entry.get("bondIds"), list):
            bond_ids = tuple(str(b).strip() for b in band_entry["bondIds"] if str(b).strip())

        inactive_modes = tuple(
            dict.fromkeys(str(m).strip() for m in raw_inactive if str(m).strip())
        )
        strategy_type = _classify_strategy_type(raw_desc, band_entry)
        linked_cov = _resolve_linked_cov(sid, raw_desc, bond_ids)
        coop_only = _is_coop_only(inactive_modes)
        modeled_in_onnx = sid in _ENV_STRAT_META

        if sid in _ENV_STRAT_META:
            is_eco = bool(_ENV_STRAT_META[sid][4])
            is_cbt = bool(_ENV_STRAT_META[sid][5])
        elif sid in _EXTRA_TRAIT_FLAGS:
            is_eco, is_cbt = _EXTRA_TRAIT_FLAGS[sid]
        else:
            is_eco, is_cbt = False, False

        entries.append(
            StrategyEntry(
                id=sid,
                name=raw_name,
                initiator=raw_init,
                label=_build_label(raw_name, raw_init),
                hp=hp,
                strategy_type=strategy_type,
                linked_cov=linked_cov,
                inactive_modes=inactive_modes,
                coop_only=coop_only,
                modeled_in_onnx=modeled_in_onnx,
                aliases=_build_aliases(sid, raw_name, raw_init),
                sort_id=sort_id,
                bond_ids=bond_ids,
                is_eco=is_eco,
                is_cbt=is_cbt,
                description=raw_desc,
                unlock_requirement=raw_unlock,
            )
        )

    if not entries:
        return _build_fallback_entries()
    return tuple(entries)


_CacheKey = tuple[str | None, tuple[str, int, int] | None, tuple[str, int, int] | None]
_CATALOG_CACHE: dict[_CacheKey, tuple[tuple[StrategyEntry, ...], dict[str, StrategyEntry]]] = {}


def clear_strategy_catalog_cache() -> None:
    """清空策略目录缓存（主要用于测试切换临时数据目录）。"""
    _CATALOG_CACHE.clear()


def _load_catalog_bundle(
    data_dir: str | Path | None = None,
) -> tuple[tuple[StrategyEntry, ...], dict[str, StrategyEntry]]:
    try:
        dir_key = str(Path(data_dir).resolve()) if data_dir is not None else None
    except OSError:
        dir_key = str(data_dir) if data_dir is not None else None

    strat_path, bands_path = _resolve_sources(data_dir)
    cache_key: _CacheKey = (dir_key, _file_sig(strat_path), _file_sig(bands_path))
    cached = _CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    entries = _build_entries_from_sources(strat_path, bands_path)
    by_id = {entry.id: entry for entry in entries}
    bundle = (entries, by_id)
    _CATALOG_CACHE[cache_key] = bundle
    return bundle


def load_strategy_catalog(data_dir: str | Path | None = None) -> tuple[StrategyEntry, ...]:
    """加载全部官方策略条目（按官方 sortId 排序，带路径与文件签名缓存）。"""
    return _load_catalog_bundle(data_dir)[0]


def get_strategy_entry(sid: str, data_dir: str | Path | None = None) -> StrategyEntry | None:
    """按策略 ID 查询权威 StrategyEntry；未找到返回 None。"""
    key = str(sid or "").strip()
    if not key:
        return None
    return _load_catalog_bundle(data_dir)[1].get(key)


def format_strategy_label(sid: str, data_dir: str | Path | None = None) -> str:
    """按策略 ID 返回标准中文展示名（name(initiator)）；未知 ID 原样回退。"""
    key = str(sid or "").strip()
    if not key:
        return ""
    entry = get_strategy_entry(key, data_dir=data_dir)
    return entry.label if entry is not None else key


def build_strategy_alias_map(data_dir: str | Path | None = None) -> dict[str, str]:
    """构建归一化 OCR 别名到策略 ID 的完整映射表（供视觉匹配复用）。"""
    alias_map: dict[str, str] = {}
    for entry in load_strategy_catalog(data_dir):
        for alias in entry.aliases:
            if alias:
                alias_map.setdefault(alias, entry.id)
    return alias_map


_DEFAULT_CATALOG: tuple[StrategyEntry, ...] = load_strategy_catalog()

ALL_STRATEGY_IDS: frozenset[str] = frozenset(entry.id for entry in _DEFAULT_CATALOG)
STRATEGY_LABELS: dict[str, str] = {entry.id: entry.label for entry in _DEFAULT_CATALOG}

__all__ = [
    "ALL_STRATEGY_IDS",
    "BOND_ID_TO_COVENANT",
    "STRATEGY_LABELS",
    "StrategyEntry",
    "build_strategy_alias_map",
    "clear_strategy_catalog_cache",
    "format_strategy_label",
    "get_strategy_entry",
    "load_strategy_catalog",
    "normalize_strategy_ocr_text",
]
