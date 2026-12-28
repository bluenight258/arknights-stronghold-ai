# SPDX-License-Identifier: GPL-3.0-or-later
"""三套社区原生 AlphaArk / Siracusa / Victoria 运行器校验与进程句柄管理。"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
from functools import partial
from pathlib import Path
import platform
import stat
from typing import Any

from .alphaark_runtime import AlphaArkError, AlphaArkRuntime, _verified, _verify_lock
from .model_catalog import (
    COND_RUNNER_SHA256,
    RUNNERS,
    SIRACUSA_RUNNER_SHA256,
    _safe_path,
)
from .model_registry import (
    ALPHAARK_COND_V031_ID,
    COMMUNITY_NATIVE_IDS,
    SIRACUSA_V23_ID,
    VICTORIA_V1_ID,
)

COMMUNITY_ROOTS: dict[str, Path] = {
    key: Path(__file__).resolve().parents[1] / "models" / key
    for key in COMMUNITY_NATIVE_IDS
}

COMMUNITY_EXPECTED_STATUS: dict[str, dict[str, str]] = {
    ALPHAARK_COND_V031_ID: {
        "econ": "0.3.1-cond",
        "placement": "0.2.0",
        "scorer": "0.1.0",
    },
    SIRACUSA_V23_ID: {
        "econ": "siracusa-v23",
        "placement": "gen3",
        "scorer": "0.1.0",
    },
    VICTORIA_V1_ID: {
        "econ": "victoria-v1",
        "placement": "vic1",
        "scorer": "0.1.0",
    },
}

REQUIRED_DATA_TABLES: tuple[str, ...] = (
    "data/backups.json",
    "data/bands.json",
    "data/bonds.json",
    "data/bosses.json",
    "data/chess.json",
    "data/choices.json",
    "data/config.json",
    "data/effects.json",
    "data/enemies.json",
    "data/factions.json",
    "data/garrisons.json",
    "data/items.json",
    "data/stages.json",
    "data/tokens.json",
    "data/tuning.json",
    "data/waves.json",
)

REQUIRED_SHARED_FILES: frozenset[str] = frozenset({
    *REQUIRED_DATA_TABLES,
    "tables_v3_1_1.json",
    "diy_v3_1_1.json",
    "placement-scorer-v0.1.0.bin",
    "training/econ/versions/v3_1_1/full/vocab.json",
})

COMMUNITY_RUNNER_SPECS: dict[str, dict[str, Any]] = {
    ALPHAARK_COND_V031_ID: {
        "runner_id": "cond",
        "zip_name": "runtime-community-cond.zip",
        "exe_sha256": COND_RUNNER_SHA256,
        "zip_files": ("alphaark_cpu.exe",),
        "required_files": frozenset({
            "alphaark_cpu.exe",
            "runner_profile.json",
            "cur",
            "cur.json",
            "placement-v0.2.0.genrs",
            *REQUIRED_SHARED_FILES,
        }),
        "profile_data": {
            "econ_file": "cur",
            "placement_file": "placement-v0.2.0.genrs",
            "scorer_file": "placement-scorer-v0.1.0.bin",
            "econ_version": "0.3.1-cond",
            "placement_version": "0.2.0",
            "scorer_version": "0.1.0",
        },
        "profile_path_fields": ("econ_file", "placement_file", "scorer_file"),
    },
    SIRACUSA_V23_ID: {
        "runner_id": "siracusa",
        "zip_name": "runtime-community-siracusa.zip",
        "exe_sha256": SIRACUSA_RUNNER_SHA256,
        "zip_files": (
            "alphaark_cpu.exe",
            "data/gain.json",
            "runner_data/tables.json",
            "runner_data/loadout.json",
            "runner_data/diy.json",
            "runner_data/victoria/diy.json",
        ),
        "required_files": frozenset({
            "alphaark_cpu.exe",
            "runner_profile.json",
            "siracusa-v23.bin",
            "siracusa-v23.json",
            "placement/gen3.genrs",
            "data/gain.json",
            "runner_data/tables.json",
            "runner_data/loadout.json",
            "runner_data/diy.json",
            "runner_data/victoria/diy.json",
            *REQUIRED_SHARED_FILES,
        }),
        "profile_data": {
            "profile": SIRACUSA_V23_ID,
            "econ_file": "siracusa-v23.bin",
            "econ_spec": "siracusa-v23.json",
            "econ_version": "siracusa-v23",
            "placement_file": "placement/gen3.genrs",
            "placement_version": "gen3",
            "scorer_file": "placement-scorer-v0.1.0.bin",
            "scorer_version": "0.1.0",
            "main_bond": "siracusaShip",
            "default_band": "band_gain",
            "gain_file": "data/gain.json",
            "tables_file": "runner_data/tables.json",
            "loadout_file": "runner_data/loadout.json",
            "diy_file": "runner_data/diy.json",
        },
        "profile_path_fields": (
            "econ_file",
            "econ_spec",
            "placement_file",
            "scorer_file",
            "gain_file",
            "tables_file",
            "loadout_file",
            "diy_file",
        ),
    },
    VICTORIA_V1_ID: {
        "runner_id": "siracusa",
        "zip_name": "runtime-community-siracusa.zip",
        "exe_sha256": SIRACUSA_RUNNER_SHA256,
        "zip_files": (
            "alphaark_cpu.exe",
            "data/gain.json",
            "runner_data/tables.json",
            "runner_data/loadout.json",
            "runner_data/diy.json",
            "runner_data/victoria/diy.json",
        ),
        "required_files": frozenset({
            "alphaark_cpu.exe",
            "runner_profile.json",
            "victoria-v1.bin",
            "victoria-v1.json",
            "placement/vic1.genrs",
            "data/gain.json",
            "runner_data/tables.json",
            "runner_data/loadout.json",
            "runner_data/diy.json",
            "runner_data/victoria/diy.json",
            *REQUIRED_SHARED_FILES,
        }),
        "profile_data": {
            "profile": VICTORIA_V1_ID,
            "econ_file": "victoria-v1.bin",
            "econ_spec": "victoria-v1.json",
            "econ_version": "victoria-v1",
            "placement_file": "placement/vic1.genrs",
            "placement_version": "vic1",
            "scorer_file": "placement-scorer-v0.1.0.bin",
            "scorer_version": "0.1.0",
            "main_bond": "victoriaShip",
            "default_band": "band_damaztic",
            "gain_file": "data/gain.json",
            "tables_file": "runner_data/tables.json",
            "loadout_file": "runner_data/loadout.json",
            "diy_file": "runner_data/victoria/diy.json",
        },
        "profile_path_fields": (
            "econ_file",
            "econ_spec",
            "placement_file",
            "scorer_file",
            "gain_file",
            "tables_file",
            "loadout_file",
            "diy_file",
        ),
    },
}


def _is_plain_node(path: Path) -> bool:
    """检查路径节点不是符号链接或 Windows 重解析点。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return True
    return not (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _check_chain_plain(root: Path, rel: str) -> Path:
    """逐级校验相对路径无穿越、无链接且位于 root 目录内。"""
    if not _safe_path(rel):
        raise AlphaArkError(f"社区原生模型组件路径无效：{rel}")
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if not _is_plain_node(cur):
            raise AlphaArkError(f"社区原生模型组件包含符号链接：{rel}")
    resolved_root = root.resolve()
    resolved_path = cur.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise AlphaArkError(f"社区原生模型组件越界：{rel}")
    return cur


def check_community_native(
    variant: str,
    *,
    force: bool = False,
    root: Path | None = None,
) -> dict[str, str]:
    """校验社区原生模型目录、runner_profile.json、受信任运行器哈希与全量 SHA-256。"""
    if variant not in COMMUNITY_NATIVE_IDS:
        raise AlphaArkError(f"未知的社区原生模型标识：{variant}")
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("社区原生模型运行器需要 Windows x64")

    spec = COMMUNITY_RUNNER_SPECS[variant]
    expected_status = COMMUNITY_EXPECTED_STATUS[variant]
    target_root = COMMUNITY_ROOTS[variant] if root is None else root
    if not _is_plain_node(target_root) or not target_root.is_dir():
        raise AlphaArkError(f"缺少 models/{variant}，尚未安装该社区原生模型")

    manifest_path = _check_chain_plain(target_root, "manifest.json")
    if not manifest_path.is_file():
        raise AlphaArkError(f"缺少 models/{variant}/manifest.json")
    meta = json.loads(manifest_path.read_bytes())
    if not isinstance(meta, dict):
        raise AlphaArkError(f"{variant} 清单格式不符")
    hashes = meta.get("sha256")
    if (
        meta.get("api") != 1
        or meta.get("variant") != variant
        or not isinstance(hashes, dict)
        or not hashes
    ):
        raise AlphaArkError(f"{variant} 清单格式不符")
    if hashes.get("alphaark_cpu.exe") != RUNNERS[variant]:
        raise AlphaArkError(f"{variant} 运行器未通过 SHA-256 信任校验")
    missing = spec["required_files"] - set(hashes)
    if missing:
        raise AlphaArkError(f"{variant} 清单缺少必需文件：{', '.join(sorted(missing)[:4])}")

    with _verify_lock:
        for rel, expected_sha in hashes.items():
            if not isinstance(rel, str) or not isinstance(expected_sha, str):
                raise AlphaArkError(f"{variant} 清单条目类型无效")
            path = _check_chain_plain(target_root, rel)
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"{variant} 缺少组件 {rel}") from exc
            if not path.is_file():
                raise AlphaArkError(f"{variant} 组件类型无效 {rel}")
            cache_key = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected_sha)
            if not force and _verified.get(path) == cache_key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
                raise AlphaArkError(f"{variant} 组件校验失败 {rel}")
            _verified[path] = cache_key

    profile_path = _check_chain_plain(target_root, "runner_profile.json")
    profile_obj = json.loads(profile_path.read_bytes())
    if not isinstance(profile_obj, dict):
        raise AlphaArkError(f"{variant} 的 runner_profile.json 格式无效")
    if "profile" in profile_obj and profile_obj["profile"] != variant:
        raise AlphaArkError(f"{variant} 的 runner_profile.json 配置标识不匹配")
    for field in spec["profile_path_fields"]:
        rel_val = profile_obj.get(field)
        if not isinstance(rel_val, str) or not _safe_path(rel_val) or rel_val not in hashes:
            raise AlphaArkError(f"{variant} 的 runner_profile.json 路径字段无效：{field}")
    if profile_obj.get("econ_version") != expected_status["econ"]:
        raise AlphaArkError(f"{variant} 的经济权重版本标识不匹配")
    if profile_obj.get("placement_version") != expected_status["placement"]:
        raise AlphaArkError(f"{variant} 的摆位权重版本标识不匹配")
    if profile_obj.get("scorer_version") != expected_status["scorer"]:
        raise AlphaArkError(f"{variant} 的评分器版本标识不匹配")

    return dict(expected_status)


def community_native_status(variant: str, *, root: Path | None = None) -> dict[str, Any]:
    """懒加载查询指定社区原生模型是否完整就绪，不拉起任何子进程。"""
    try:
        version = check_community_native(variant, root=root)
        return {"available": True, "error": "", **version, "variant": variant}
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError) as exc:
        return {"available": False, "error": str(exc)}


community_runtimes: dict[str, AlphaArkRuntime] = {
    key: AlphaArkRuntime(
        root=COMMUNITY_ROOTS[key],
        checker=partial(check_community_native, key),
        expected_version=COMMUNITY_EXPECTED_STATUS[key],
    )
    for key in COMMUNITY_NATIVE_IDS
}
for _community_runner in community_runtimes.values():
    atexit.register(_community_runner.close)
