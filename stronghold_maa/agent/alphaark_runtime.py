"""Local, fixed-path AlphaArk CPU process. No game or workbench imports."""
from __future__ import annotations

import atexit
import hashlib
from functools import partial
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import threading
from typing import Any

from .model_registry import (
    ALPHAARK_CARRY_V4_AMIYA_ID, ALPHAARK_CARRY_V4_BONUS_ID, NATIVE_PROFILES,
)

ROOT = Path(__file__).resolve().parents[1] / "models" / "alphaark"
STABLE_ROOT = Path(__file__).resolve().parents[1] / "models" / "alphaark_stable"
BLOODWOLF_ROOT = Path(__file__).resolve().parents[1] / "models" / "alphaark_bloodwolf"
DAMAZTIC_ROOT = Path(__file__).resolve().parents[1] / "models" / "alphaark_damaztic"
UNIFIED_METAV3_ROOT = Path(__file__).resolve().parents[1] / "models" / "unified_metav3"
CARRY_V2_ROOT = Path(__file__).resolve().parents[1] / "models" / "alphaark_carry_v2"
CARRY_V23_ROOT = CARRY_V2_ROOT.with_name("alphaark_carry_v23")
CARRY_V4_MANIFESTS = {
    ALPHAARK_CARRY_V4_AMIYA_ID: "44d9ba0644c1474382d56406a2cd50a65d803bb9664b6362a340c2cf00d9a0e9",
    ALPHAARK_CARRY_V4_BONUS_ID: "a53ccbb4fcdc764af718948d2699c33b0ad4d4d101f747919fab18f311fa704a",
}
CARRY_V4_ROOTS = {key: CARRY_V2_ROOT.with_name(key) for key in CARRY_V4_MANIFESTS}
CARRY_V23_MANIFEST_SHA256 = "7d31bc211b34e9027451de40b2641aa6f8bbb08ed154b199472d5eda5aad994b"
CARRY_V2_ENGINE_SHA256 = "91c43981889fa063cd17fcd31beeba2c991f7d7b377ce6099d6d1250e35b29fc"
COMMIT = "7fe74d65d6de1d714be5e34b2bdf54d84c04758b"
VERSION = {"econ": "0.3.2", "placement": "0.2.0", "scorer": "0.1.0"}
LEGACY_COMMIT = "393a6cae23bc9e83455260c50568ac8325348459"
LEGACY_VERSION = {"econ": "0.3.0", "placement": "0.1.0", "scorer": "0.1.0"}
WEIGHTS = {
    "econ-v0.3.2": "2e51dfd217980aad5158dc97c5221c68218aa0aa0d561cb1267a8db8915aa41c",
    "econ-v0.3.2.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    "placement-v0.2.0.genrs": "f97cef538b69e0e194a7924ef482cf2c3ec282c14700ec036704024c09bfa82a",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
}
# Pin the previous original release independently of the 0.3.0 variants.
COMMIT_031 = "48cda56acf9d1679130f1b853212dd436e85515c"
VERSION_031 = {"econ": "0.3.1", "placement": "0.2.0", "scorer": "0.1.0"}
WEIGHTS_031 = {
    "econ-v0.3.1": "bb2f8abaf42d01757da0d2415dad76da78fa77188a2cc0dfcc4f9372c853b82d",
    "econ-v0.3.1.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    "placement-v0.2.0.genrs": "f97cef538b69e0e194a7924ef482cf2c3ec282c14700ec036704024c09bfa82a",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
}
# 血狼 / 变形者专精版未随本次升级，仍绑定冻结的原版 0.1.0 摆位器与评分器
BLOODWOLF_FROZEN_WEIGHTS = {
    "placement-v0.1.0.genrs": "5f449997f31c390c1328ca00ab5b4b262f62efa0a02b05f505e9ab26c34a1c7b",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
}
LEGACY_WEIGHTS = {
    "econ-v0.3.0": "ada427681431824c859ba67b968232b29745b1d8f49114aec7ba2be34098b131",
    "econ-v0.3.0.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    **BLOODWOLF_FROZEN_WEIGHTS,
}
_COMMON_REQUIRED = {
    "alphaark_cpu.exe", "tables_v3_1_1.json", "diy_v3_1_1.json", "data/config.json",
    "data/stages.json", "data/chess.json", "data/items.json", "data/choices.json",
    "training/econ/versions/v3_1_1/full/vocab.json",
}
_REQUIRED = _COMMON_REQUIRED | set(WEIGHTS)
_LEGACY_REQUIRED = _COMMON_REQUIRED | set(LEGACY_WEIGHTS)
_verified: dict[Path, tuple[int, int, int, str]] = {}
_verify_lock = threading.Lock()


class AlphaArkError(RuntimeError):
    """A missing observation, incompatible engine or unsupported action. Never fall back."""


def _original_version(meta: dict[str, Any]) -> dict[str, str]:
    # A manifest selects one complete pinned set. Never mix two releases or accept a variant here.
    commit = meta.get("commit")
    if commit == COMMIT:
        required, weights, version = _REQUIRED, WEIGHTS, VERSION
    elif commit == COMMIT_031:
        required, weights, version = _COMMON_REQUIRED | set(WEIGHTS_031), WEIGHTS_031, VERSION_031
    elif commit == LEGACY_COMMIT:
        required, weights, version = _LEGACY_REQUIRED, LEGACY_WEIGHTS, LEGACY_VERSION
    else:
        raise AlphaArkError("未知的 AlphaArk 原版提交")
    hashes = meta["sha256"]
    if (meta.get("api") != 1 or meta.get("variant") or not isinstance(hashes, dict)
            or not required.issubset(hashes)
            or any(hashes.get(k) != v for k, v in weights.items())):
        raise AlphaArkError("版本或权重清单不符，请重新解压")
    return version


def _check_install(*, force: bool = False, root: Path | None = None) -> dict[str, str]:
    root = ROOT if root is None else root
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError("缺少 models/alphaark，需解压完整的 AlphaArk 版本")
    meta = json.loads(manifest.read_bytes())
    hashes = meta["sha256"]
    version = _original_version(meta)
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            path = root / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"组件校验失败 {name}，请重新解压")
            _verified[path] = key
    return version


def alphaark_status() -> dict[str, Any]:
    """Listing engines must not launch a process, download anything or open a device."""
    try:
        version = _check_install()
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "error": "", **version}


def _stable_version(meta: dict[str, Any]) -> dict[str, str]:
    # Stable applies its swap penalties at request time. Each installation must
    # use a complete, pinned set of original weights and a matching runner.
    if meta.get("variant") != "stable" or meta.get("commit") not in (COMMIT, LEGACY_COMMIT):
        raise AlphaArkError("原版低换位 AlphaArk 清单或权重校验不符")
    return _original_version({**meta, "variant": None})


def _check_stable_install(*, force: bool = False, root: Path | None = None) -> dict[str, str]:
    root = STABLE_ROOT if root is None else root
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError("缺少 models/alphaark_stable，未安装原版低换位衍生版")
    meta = json.loads(manifest.read_bytes())
    hashes = meta["sha256"]
    version = _stable_version(meta)
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            path = root / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"原版低换位组件校验失败 {name}")
            _verified[path] = key
    return version


def stable_status() -> dict[str, Any]:
    """查询独立并存的原版低换位 AlphaArk 衍生版是否就绪。"""
    try:
        version = _check_stable_install()
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "error": "", "variant": "stable", **version}


def _check_bloodwolf_install(*, force: bool = False, root: Path | None = None) -> None:
    root = BLOODWOLF_ROOT if root is None else root
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError("缺少 models/alphaark_bloodwolf，未安装血狼破军衍生版")
    meta = json.loads(manifest.read_bytes())
    hashes = meta["sha256"]
    if (
        meta.get("api") != 1
        or meta.get("commit") != LEGACY_COMMIT
        or meta.get("variant") != "bloodwolf"
        or not _LEGACY_REQUIRED.issubset(hashes)
    ):
        raise AlphaArkError("血狼破军版 AlphaArk 清单不符")
    # 冻结原版摆位器与评分器校验，仅允许 econ-v0.3.0 为微调权重
    for fixed_k in ("placement-v0.1.0.genrs", "placement-scorer-v0.1.0.bin"):
        if hashes.get(fixed_k) != BLOODWOLF_FROZEN_WEIGHTS[fixed_k]:
            raise AlphaArkError(f"血狼破军版摆位/评分组件校验不符：{fixed_k}")
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            path = root / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"血狼破军版组件校验失败 {name}")
            _verified[path] = key


def bloodwolf_status() -> dict[str, Any]:
    """查询独立并存的 AlphaArk 血狼破军衍生版是否就绪。"""
    try:
        _check_bloodwolf_install()
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "error": "", "variant": "bloodwolf", **LEGACY_VERSION}


def _check_damaztic_install(*, force: bool = False) -> None:
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = DAMAZTIC_ROOT / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError("缺少 models/alphaark_damaztic，未安装变形者集群专精版")
    meta = json.loads(manifest.read_bytes())
    hashes = meta["sha256"]
    if (
        meta.get("api") != 1
        or meta.get("commit") != LEGACY_COMMIT
        or meta.get("variant") != "damaztic"
        or not _LEGACY_REQUIRED.issubset(hashes)
    ):
        raise AlphaArkError("血狼变形者集群专精版 AlphaArk 清单不符")
    for fixed_k in ("placement-v0.1.0.genrs", "placement-scorer-v0.1.0.bin"):
        if hashes.get(fixed_k) != BLOODWOLF_FROZEN_WEIGHTS[fixed_k]:
            raise AlphaArkError(f"血狼变形者集群专精版摆位/评分组件校验不符：{fixed_k}")
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            path = DAMAZTIC_ROOT / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"血狼变形者集群专精版组件校验失败 {name}")
            _verified[path] = key


def damaztic_status() -> dict[str, Any]:
    """查询独立并存的 AlphaArk 血狼变形者集群专精版是否就绪。"""
    try:
        _check_damaztic_install()
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "error": "", "variant": "damaztic", **LEGACY_VERSION}


_UNIFIED_V3_WEIGHTS = {
    "UnifiedBrain-MetaV3-source.zip": "9b84c257b246454f653961a8488a8bd4a49be87c42011c62ef861b66c813939b",
    "alphaark_cpu.exe": "91c43981889fa063cd17fcd31beeba2c991f7d7b377ce6099d6d1250e35b29fc",
    "econ-v0.3.2": "24145ea5335b9af8123624a96b8f7d39403ff7074cc84268c3a6c1f68e268a8e",
    "econ-v0.3.2.json": "fbe3ef7e480e1427e3e97341bb842e02826a30108a5d7d0333d91f2e967671e5",
    "placement-v0.2.0.genrs": "c81a624cd11ae552b36d4705248adb195584e04d119c41eb0c988708e1ab6ae9",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
    "best_meta_v3.pt": "49e64938f7c7c4203796b67f00cc1cef47cd9fa969088101de674a99f7bbd1f3"
}


CARRY_V61_BANDS = {"band_bonus": "复奏", "band_amiya": "阿米娅"}
_CARRY_V61_WEIGHTS = {
    "econ-v0.3.2": "01d882db728ea8b4ac9e97897270d498ddb3b1d5f8373e76ede0c2cd7a33fa0d",
    "econ-v0.3.2.json": "abdee05f349e1972512ca76d60ce4c0eb9c2ce538453c49c6e84d14b0f16e752",
    "placement-v0.2.0.genrs": "e5cf34e55b12c7a261cfdbb254e103af2dc80ac75c3d80318cd35aea6cb85708",
}


def _check_carry_v61(meta: dict) -> None:
    hashes = meta["sha256"]
    if (meta.get("profiles") != dict.fromkeys(CARRY_V61_BANDS, "carry_v61")
            or not hashes.get("UnifiedBrain-MetaV3-source.zip")):
        raise AlphaArkError("UnifiedBrain 复奏和阿米娅 V6.1 配置缺失")
    # These profiles have independent strategy ids but identical IT24 exports.
    # The engine, scorer, tables and game data must match the generic runtime.
    shared = {name for name in hashes if name.startswith(("data/", "training/"))}
    for name in _REQUIRED | shared:
        expected = _CARRY_V61_WEIGHTS.get(name, hashes.get(name))
        if not expected or hashes.get(f"carry_v61/{name}") != expected:
            raise AlphaArkError(f"UnifiedBrain V6.1 组件清单不符 {name}")


def _check_unified_metav3_install(*, force: bool = False, root: Path | None = None, profile: str = "all") -> None:
    """Full verification by default. A selected runner only reads its own weights."""
    root = UNIFIED_METAV3_ROOT if root is None else root
    if profile not in ("all", "upper", "carry"):
        raise AlphaArkError("未知的 MetaV3 权重版本")
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError("缺少 models/unified_metav3，未安装 UnifiedBrain-MetaV3 全合一版")
    meta = json.loads(manifest.read_bytes())
    hashes = meta["sha256"]
    if (
        meta.get("api") != 1
        or meta.get("commit") != COMMIT
        or meta.get("variant") != "unified_metav3"
        or not _REQUIRED.issubset(hashes)
        or meta.get("arch") != "UnifiedBrain-3.19M-MetaEvolverV3"
        or (profile != "upper" and not meta.get("profiles"))
        or any(hashes.get(k) != v for k, v in _UNIFIED_V3_WEIGHTS.items())
    ):
        raise AlphaArkError("UnifiedBrain-MetaV3 全合一版清单或评分器校验不符")
    if profile == "carry" or (profile == "all" and (
            "profiles" in meta or (root / "carry_v61").is_dir())):
        _check_carry_v61(meta)
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            if profile == "upper" and name.startswith("carry_v61/"):
                continue
            if profile == "carry" and not name.startswith("carry_v61/") and name != "UnifiedBrain-MetaV3-source.zip":
                continue
            path = root / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"UnifiedBrain-MetaV3 组件校验失败 {name}")
            _verified[path] = key


def unified_metav3_status(*, carry: bool = False) -> dict[str, Any]:
    """查询独立并存的 UnifiedBrain-MetaV3 单骨干全合一自进化版是否就绪。"""
    try:
        _check_unified_metav3_install(profile="carry" if carry else "upper")
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    variant = "unified_metav3_carry" if carry else "unified_metav3"
    return {"available": True, "error": "", "variant": variant, **VERSION}


def _check_native_carry_install(root: Path, variant: str, *, force: bool) -> None:
    v23 = variant == "alphaark_carry_v23"
    label = NATIVE_PROFILES[variant].display_name if variant in CARRY_V4_MANIFESTS else ("V2.3 IT64" if v23 else "V2")
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("需要 Windows x64")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise AlphaArkError(f"缺少 models/{variant}，未安装原版 999 层兜底 {label}")
    raw = manifest.read_bytes()
    pinned = CARRY_V23_MANIFEST_SHA256 if v23 else CARRY_V4_MANIFESTS.get(variant)
    if pinned and hashlib.sha256(raw).hexdigest() != pinned:
        raise AlphaArkError(f"{label} 组件清单与发布版本不符")
    meta = json.loads(raw)
    hashes = meta["sha256"]
    if (
        meta.get("api") != 1
        or meta.get("commit") != COMMIT
        or meta.get("variant") != variant
        or not _REQUIRED.issubset(hashes)
        or hashes.get("alphaark_cpu.exe") != CARRY_V2_ENGINE_SHA256
        or hashes.get("econ-v0.3.2.json") != WEIGHTS["econ-v0.3.2.json"]
        or hashes.get("placement-scorer-v0.1.0.bin") != WEIGHTS["placement-scorer-v0.1.0.bin"]
    ):
        raise AlphaArkError(f"原版 999 层兜底 {label} 清单、引擎或原生 GELU 规格校验不符")
    with _verify_lock:
        for name, expected in hashes.items():
            if any(x in name for x in ("..", "\\", ":")) or name.startswith("/"):
                raise AlphaArkError("组件清单路径无效")
            path = root / name
            try:
                st = path.stat()
            except OSError as exc:
                raise AlphaArkError(f"找不到组件 {name}") from exc
            key = st.st_size, st.st_mtime_ns, st.st_ctime_ns, expected
            if not force and _verified.get(path) == key:
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise AlphaArkError(f"原版 999 层兜底 {label} 组件校验失败 {name}")
            _verified[path] = key


def _check_carry_v2_install(*, force: bool = False) -> None:
    _check_native_carry_install(CARRY_V2_ROOT, "alphaark_carry_v2", force=force)


def _check_carry_v23_install(*, force: bool = False) -> None:
    _check_native_carry_install(CARRY_V23_ROOT, "alphaark_carry_v23", force=force)


def _native_carry_status(variant: str, check) -> dict[str, Any]:
    try:
        check()
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"available": False, "error": str(exc)}
    return {"available": True, "error": "", "variant": variant, **VERSION}


def carry_v2_status() -> dict[str, Any]:
    return _native_carry_status("alphaark_carry_v2", _check_carry_v2_install)


def carry_v23_status() -> dict[str, Any]:
    return _native_carry_status("alphaark_carry_v23", _check_carry_v23_install)


def carry_v4_status(variant: str) -> dict[str, Any]:
    return _native_carry_status(
        variant, partial(_check_native_carry_install, CARRY_V4_ROOTS[variant], variant, force=False)
    )


def _read_frames(stream, inbox: queue.Queue) -> None:
    try:
        while line := stream.readline(1_048_577):
            if len(line) > 1_048_576 or not line.endswith(b"\n"):
                break
            inbox.put(line)
    except (OSError, ValueError):
        pass
    finally:
        inbox.put(None)


class AlphaArkRuntime:
    """One serial request at a time. Every frame contains a complete, fresh observation."""

    def __init__(
        self,
        timeout: float = 20.0,
        *,
        root: Path | None = None,
        checker=None,
        extra_env: dict[str, str] | None = None,
        expected_version: dict[str, str] | None = None,
    ):
        self.timeout = timeout
        self._root = ROOT if root is None else root
        self._checker = _check_install if checker is None else checker
        self._extra_env = dict(extra_env or {})
        self._expected_version = VERSION if expected_version is None else expected_version
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._inbox = queue.Queue()
        self._reader: threading.Thread | None = None

    def _start(self):
        installed = self._checker(force=True)
        expected_version = installed if isinstance(installed, dict) else self._expected_version
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}}
        env.update(self._extra_env)
        self._proc = subprocess.Popen(
            [str(self._root / "alphaark_cpu.exe")], cwd=self._root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._inbox = queue.Queue()
        self._reader = threading.Thread(target=_read_frames, args=(self._proc.stdout, self._inbox),
                                        name="AlphaArk-stdout", daemon=True)
        self._reader.start()
        try:
            info = self._exchange({"op": "status"})
            if any(info.get(k) != v for k, v in expected_version.items()):
                raise AlphaArkError("引擎版本不匹配")
        except Exception:
            self.close()
            raise

    def _exchange(self, data: dict) -> dict:
        frame = json.dumps({**data, "api": 1}, ensure_ascii=False, allow_nan=False,
                           separators=(",", ":")).encode() + b"\n"
        if len(frame) > 262144:
            raise AlphaArkError("观测数据过长")
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(frame)
        self._proc.stdin.flush()
        line = self._inbox.get(timeout=self.timeout)
        if line is None:
            raise BrokenPipeError("引擎已退出，请检查解压是否完整和 CPU 兼容性")
        reply = json.loads(line)
        if not isinstance(reply, dict) or reply.get("api") != 1:
            raise ValueError("协议版本不符")
        if reply.get("error"):
            raise AlphaArkError(f"AlphaArk 拒绝当前观测 {reply['error']}")
        if not isinstance(reply.get("result"), dict):
            raise ValueError("推理响应不完整")
        return reply["result"]

    def request(self, op: str, state: dict | None = None) -> dict:
        with self._lock:
            try:
                if self._proc is None:
                    self._start()
                return self._exchange({**(state or {}), "op": op})
            except (OSError, ValueError, queue.Empty, KeyError, TypeError) as exc:
                self.close()
                why = "推理超时" if isinstance(exc, queue.Empty) else str(exc)
                raise AlphaArkError(f"AlphaArk 运行失败，已停止操作。{why}") from exc

    def close(self):
        with self._lock:
            p, self._proc = self._proc, None
            if p is None:
                return
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(timeout=0.7)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)
            if self._reader is not None:
                self._reader.join(timeout=1)
            p.stdout.close()
            self._reader = None


runtime = AlphaArkRuntime()
stable_runtime = AlphaArkRuntime(root=STABLE_ROOT, checker=_check_stable_install)
bloodwolf_runtime = AlphaArkRuntime(
    root=BLOODWOLF_ROOT,
    checker=_check_bloodwolf_install,
    extra_env={"SH_LAYERS_CAP999": "1", "ECON_NO_LINK": "1"},
    expected_version=LEGACY_VERSION,
)
damaztic_runtime = AlphaArkRuntime(root=DAMAZTIC_ROOT, checker=_check_damaztic_install, expected_version=LEGACY_VERSION)


# A model selection is sticky for the life of a runner. The band is part of the
# game state sent to the engine and never changes the executable or the weights.
unified_metav3_runtime = AlphaArkRuntime(
    root=UNIFIED_METAV3_ROOT,
    checker=partial(_check_unified_metav3_install, profile="upper"),
)
unified_carry_runtime = AlphaArkRuntime(
    root=UNIFIED_METAV3_ROOT / "carry_v61",
    checker=partial(_check_unified_metav3_install, profile="carry"),
)
carry_v2_runtime = AlphaArkRuntime(
    root=CARRY_V2_ROOT,
    checker=_check_carry_v2_install,
)
carry_v23_runtime = AlphaArkRuntime(
    root=CARRY_V23_ROOT,
    checker=_check_carry_v23_install,
)
carry_v4_runtimes = {
    key: AlphaArkRuntime(root=root, checker=partial(_check_native_carry_install, root, key))
    for key, root in CARRY_V4_ROOTS.items()
}
for _runner in carry_v4_runtimes.values():
    atexit.register(_runner.close)
atexit.register(runtime.close)
atexit.register(stable_runtime.close)
atexit.register(bloodwolf_runtime.close)
atexit.register(damaztic_runtime.close)
atexit.register(unified_metav3_runtime.close)
atexit.register(unified_carry_runtime.close)
atexit.register(carry_v2_runtime.close)
atexit.register(carry_v23_runtime.close)
