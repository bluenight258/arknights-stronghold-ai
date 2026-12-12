"""开局推荐以策略 ID 为准，前端和实机共用。"""
from pathlib import Path

from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES
from env import V5_PASSIVE_STRATEGIES

LABELS = {sid: label for sid, label, *_ in V5_PASSIVE_STRATEGIES}
LABELS.update({sid: info[0] for sid, info in EXTRA_ACTIVE_STRATEGIES.items()})

# 三种有主动策略优先规则的阵营。在没有该选项时仍按对应模型的推荐排序。
FIRST_CHOICE = {"炎": "band_closeout", "谢拉格": "band_kjerag2", "阿戈尔": "band_clementia"}
RULE_PREFERENCES = {
    "": ("band_amedic", "band_ioleta", "band_sarkazb", "band_amiya", "band_weakness", "band_pith"),
    "炎": ("band_closeout", "band_amedic", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_cannot"),
    "谢拉格": ("band_kjerag2", "band_amiya", "band_weakness", "band_ioleta", "band_bonus", "band_amedic", "band_cannot"),
    "阿戈尔": ("band_clementia", "band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_pith", "band_cannot"),
    "乌萨斯": ("band_amedic", "band_weakness", "band_amiya", "band_ioleta", "band_pith", "band_bonus", "band_cannot"),
    "萨尔贡": ("band_sargon", "band_amiya", "band_weakness", "band_ioleta", "band_siracusa", "band_amedic"),
    "莱塔尼亚": ("band_weakness", "band_bonus", "band_amiya", "band_ioleta", "band_kjerag", "band_amedic"),
    "卡西米尔": ("band_amiya", "band_siracusa", "band_mlynar", "band_sargon", "band_sarkazb", "band_amedic"),
    "伊比利亚": ("band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_bonus", "band_cannot"),
    "维多利亚": ("band_victoria", "band_amiya", "band_weakness", "band_ioleta", "band_amedic", "band_bonus"),
    "叙拉古": ("band_siracusa", "band_amiya", "band_weakness", "band_ioleta", "band_sargon", "band_amedic"),
}

MODEL_PREFERENCES = {
    "generalist_v7_2801.onnx": ("band_bonus", "band_cannot", "band_ioleta", "band_amiya", "band_amedic"),
    "ursus_v7_2801.onnx": ("band_amedic", "band_weakness", "band_amiya", "band_ioleta", "band_pith"),
    "sargon_v7_2801.onnx": ("band_sargon", "band_amiya", "band_weakness", "band_ioleta", "band_siracusa"),
    "kazimierz_v7_2801.onnx": ("band_amiya", "band_siracusa", "band_mlynar", "band_sargon", "band_sarkazb"),
    "kjerag_v7_2801.onnx": ("band_kjerag2", "band_amiya", "band_weakness", "band_ioleta", "band_amedic"),
    "leithanien_v7_2801.onnx": ("band_weakness", "band_bonus", "band_amiya", "band_ioleta", "band_kjerag"),
    "yan_v7_2801.onnx": ("band_closeout", "band_lmlee", "band_amiya", "band_amedic", "band_ioleta"),
    "iberia_v7_2801.onnx": ("band_amiya", "band_amedic", "band_weakness", "band_ioleta", "band_pith"),
    "aegir_v7_2801.onnx": ("band_clementia", "band_amiya", "band_amedic", "band_ioleta", "band_weakness"),
    "victoria_v7_2801.onnx": ("band_victoria", "band_smith", "band_amedic", "band_amiya", "band_pith"),
    "siracusa_v7_2801.onnx": ("band_siracusa", "band_amiya", "band_mlynar", "band_weakness", "band_ioleta"),
    "victoria_v7_grid.onnx": ("band_victoria", "band_smith", "band_amedic", "band_amiya", "band_pith"),
    "siracusa_v7_grid.onnx": ("band_siracusa", "band_amiya", "band_weakness", "band_ioleta", "band_amedic"),
    "yan_v7_grid.onnx": ("band_closeout", "band_weakness", "band_amiya", "band_ioleta", "band_sarkazb"),
    "sargon_v7_grid.onnx": ("band_sargon", "band_amiya", "band_weakness", "band_ioleta", "band_siracusa"),
    "kjerag_v7_grid.onnx": ("band_amiya", "band_weakness", "band_ioleta", "band_bonus", "band_amedic"),
    "ursus_v7_grid.onnx": ("band_amedic", "band_weakness", "band_amiya", "band_ioleta", "band_pith"),
    "iberia_v7_grid.onnx": ("band_amedic", "band_ioleta", "band_weakness", "band_pith", "band_amiya"),
    "leithanien_v7_grid.onnx": ("band_weakness", "band_bonus", "band_amiya", "band_ioleta", "band_kjerag"),
    "aegir_v7_grid.onnx": ("band_amiya", "band_weakness", "band_amedic", "band_clementia", "band_ioleta"),
    "kazimierz_v7_grid.onnx": ("band_mlynar", "band_amiya", "band_amedic", "band_weakness", "band_bonus"),
    "ursus_dream6.onnx": ("band_amiya", "band_amedic", "band_ioleta", "band_weakness", "band_cannot"),
    "best.onnx": ("band_amiya", "band_ioleta", "band_amedic", "band_weakness", "band_bonus"),
    "victoria_v7_sb.onnx": ("band_victoria", "band_smith", "band_amedic", "band_amiya", "band_pith"),
    "kazimierz_v7_sb.onnx": ("band_amiya", "band_siracusa", "band_mlynar", "band_sargon", "band_sarkazb"),
    "siracusa_v7_sb.onnx": ("band_siracusa", "band_amiya", "band_mlynar", "band_weakness", "band_ioleta"),
    "leithanien_v7_sb.onnx": ("band_weakness", "band_bonus", "band_amiya", "band_ioleta", "band_kjerag"),
    "kjerag_v7_sb.onnx": ("band_kjerag2", "band_amiya", "band_weakness", "band_ioleta", "band_amedic"),
    "iberia_v7_sb.onnx": ("band_amiya", "band_amedic", "band_weakness", "band_ioleta", "band_pith"),
    "yan_v7_sb.onnx": ("band_closeout", "band_lmlee", "band_amiya", "band_amedic", "band_ioleta"),
    "ursus_v7_sb.onnx": ("band_amedic", "band_weakness", "band_amiya", "band_ioleta", "band_pith"),
    "sargon_v7_sb.onnx": ("band_sargon", "band_amiya", "band_weakness", "band_ioleta", "band_siracusa"),
    "aegir_v7_sb.onnx": ("band_clementia", "band_amiya", "band_amedic", "band_ioleta", "band_weakness"),
}


def model_labels(filename: str) -> tuple[str, ...]:
    return tuple(LABELS[sid] for sid in MODEL_PREFERENCES[filename])


def opening_preferences(model_path: str, faction: str | None, banned: set[str]) -> tuple[str, ...]:
    if faction and faction in banned:
        return RULE_PREFERENCES[""]
    ids = MODEL_PREFERENCES.get(Path(model_path).name.lower(), RULE_PREFERENCES.get(faction or "", RULE_PREFERENCES[""]))
    first = FIRST_CHOICE.get(faction or "")
    return tuple(dict.fromkeys((first, *ids))) if first else ids
