"""Code-owned runtime profiles. A package can provide multiple selectable brains.

Keep this module independent of the web UI, SQLite, runtime DLLs and game data.
A downloaded manifest can supply weights, but cannot register a new native route.
"""
from __future__ import annotations

from dataclasses import dataclass


ALPHAARK_MODEL_ID = "alphaark"
ALPHAARK_STABLE_ID = "alphaark_stable"
ALPHAARK_BLOODWOLF_ID = "alphaark_bloodwolf"
ALPHAARK_DAMAZTIC_ID = "alphaark_damaztic"
UNIFIED_METAV3_ID = "unified_metav3"
UNIFIED_CARRY_ID = "unified_metav3_carry"
ALPHAARK_CARRY_V2_ID = "alphaark_carry_v2"
ALPHAARK_CARRY_V23_ID = "alphaark_carry_v23"
ALPHAARK_CARRY_V4_AMIYA_ID = "alphaark_carry_v4_amiya"
ALPHAARK_CARRY_V4_BONUS_ID = "alphaark_carry_v4_bonus"
RAIN_ID = "alphaark_rain_hs5"
ALPHAARK_COND_V031_ID = "alphaark_cond_v031"
SIRACUSA_V23_ID = "siracusa_v23"
VICTORIA_V1_ID = "victoria_v1"

UNIFIED_IDS = (UNIFIED_METAV3_ID, UNIFIED_CARRY_ID)
CARRY_V4_PREFERRED = {
    ALPHAARK_CARRY_V4_AMIYA_ID: ("band_amiya", "band_takecare"),
    ALPHAARK_CARRY_V4_BONUS_ID: ("band_bonus", "band_fund"),
}
NATIVE_CARRY_IDS = (ALPHAARK_CARRY_V2_ID, ALPHAARK_CARRY_V23_ID, *CARRY_V4_PREFERRED)
COMMUNITY_NATIVE_IDS = (ALPHAARK_COND_V031_ID, SIRACUSA_V23_ID, VICTORIA_V1_ID)
COMMUNITY_SOLO_NATIVE_IDS = frozenset({SIRACUSA_V23_ID, VICTORIA_V1_ID})
COMMUNITY_NATIVE_PREFERRED = {
    SIRACUSA_V23_ID: ("band_gain",),
    VICTORIA_V1_ID: ("band_damaztic",),
}


@dataclass(frozen=True)
class NativeProfile:
    id: str
    display_name: str
    order: int
    select_label: str = "选用"
    package: str = ""
    # Legacy single-player routes may still be referenced by saved configurations.
    universal: bool = True
    play_mode: str = "both"

    @property
    def package_id(self) -> str:
        return self.package or self.id


_PROFILES = (
    NativeProfile(ALPHAARK_MODEL_ID, "AlphaArk · 原版（单人/联机通用）", 0),
    NativeProfile(ALPHAARK_STABLE_ID, "AlphaArk · 原版低换位（单人/联机通用）", 1),
    NativeProfile(ALPHAARK_BLOODWOLF_ID, "AlphaArk · 血狼电表倒转版（单人/联机通用）", 2),
    NativeProfile(UNIFIED_METAV3_ID, "MetaV3 · 血狼版（上限）", 3, "选上限版"),
    NativeProfile(UNIFIED_CARRY_ID, "MetaV3 · 兜底版（V6.1）", 3, "选兜底版", UNIFIED_METAV3_ID),
    NativeProfile(ALPHAARK_CARRY_V2_ID, "AlphaArk · 原版999层兜底V2（终极模拟3倍波）", 4),
    NativeProfile(ALPHAARK_CARRY_V23_ID, "AlphaArk · 四策略兜底 V2.3 IT64（999 层）", 4),
    NativeProfile(ALPHAARK_CARRY_V4_AMIYA_ID, "AlphaArk V4 · 阿米娅特化 S62 IT64", 4),
    NativeProfile(ALPHAARK_CARRY_V4_BONUS_ID, "AlphaArk V4 · 复奏特化 S54 IT24", 4),
    NativeProfile(RAIN_ID, "AlphaArk · 幻雨之秋 · 高叠层 999（hs-iter5）", 5),
    NativeProfile(ALPHAARK_COND_V031_ID, "AlphaArk · 通用条件模型 v0.3.1-cond（单人/联机通用）", 5, "选用", universal=True, play_mode="both"),
    NativeProfile(SIRACUSA_V23_ID, "Siracusa AI · 叙拉古 V23（铃兰 · 单人 20）", 5, "单人选用", universal=False, play_mode="solo"),
    NativeProfile(VICTORIA_V1_ID, "Siracusa AI · 维多利亚 V1（变形者集群 · 单人 20）", 5, "单人选用", universal=False, play_mode="solo"),
    NativeProfile(ALPHAARK_DAMAZTIC_ID, "AlphaArk · 血狼变形者集群专精版（单人 20）", 6, universal=False, play_mode="solo"),
)
NATIVE_PROFILES = {p.id: p for p in _PROFILES}
NATIVE_IDS = tuple(NATIVE_PROFILES)
UNIVERSAL_ALPHAARK_IDS = tuple(p.id for p in _PROFILES if p.universal)
SELECTABLE_SOLO_NATIVE_IDS = tuple(
    p.id for p in _PROFILES if p.universal or p.id in COMMUNITY_SOLO_NATIVE_IDS
)
# Catalog revision 1 also distributed these policies. Keep their files and
# history on upgrade, but never offer them through cached or saved selections.
RETIRED_PACKAGE_IDS = frozenset({
    "solo20_junge_tiny3", "solo20_tiny3_recruit", "solo20_tiny3_facing",
})


def native_intent(raw: object) -> bool:
    """Recognize malformed native IDs too, so they cannot fall through to ONNX."""
    for part in str(raw or "").strip().lower().replace("\\", "/").split("/"):
        if part.partition(":")[0] in NATIVE_IDS or part.removesuffix(".onnx") in NATIVE_IDS:
            return True
    return False


def reserved_onnx_name(name: str) -> bool:
    low = name.lower()
    return "alphaark" in low or "unified_metav3" in low or native_intent(low)


def package_profiles(key: str, adapter: str) -> list[dict[str, str]]:
    if adapter == "onnx":
        return [{"id": f"models/{key}.onnx", "label": "选用"}]
    if adapter == "alphaark":
        return [{"id": p.id, "label": p.select_label}
                for p in _PROFILES
                if (p.universal or p.id in COMMUNITY_SOLO_NATIVE_IDS) and p.package_id == key]
    return []
