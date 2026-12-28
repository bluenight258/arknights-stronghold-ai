"""AlphaArk Rain hs-iter5. The original runtime and the other model profiles stay isolated."""
from __future__ import annotations

import atexit
import hashlib
import json
import os
from pathlib import Path
import platform

from .model_registry import NATIVE_PROFILES, RAIN_ID
from .alphaark_runtime import (AlphaArkError, AlphaArkRuntime, COMMIT, VERSION, WEIGHTS,
                               _REQUIRED, _verified, _verify_lock)

RAIN_ROOT = Path(__file__).resolve().parents[1] / "models" / RAIN_ID
RAIN_LABEL = NATIVE_PROFILES[RAIN_ID].display_name
MANIFEST_DIGEST = "5dd641cd083a725482cc3aa704f612308ab511a0f9218f446bdf497ddde2e592"
RAIN_WEIGHTS = {**WEIGHTS, "econ-v0.3.2": "06d6e955df3e7c7aaab4d0cd2e5d1b1de67924865d4a78183d6f3d5dfaa77f1e", "alphaark_cpu.exe": "82c20d2e9af4ad5cc337a237b2dbbef917b1adeb79d16d782efa33ebe20b1658"}


def check_rain(*, force: bool = False, root: Path | None = None):
    root = RAIN_ROOT if root is None else root
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise AlphaArkError("幻雨之秋需要 Windows x64")
    body = (root / "manifest.json").read_bytes()
    if hashlib.sha256(body).hexdigest() != MANIFEST_DIGEST:
        raise AlphaArkError("幻雨之秋 hs-iter5 清单校验失败，请重新安装 999 层增量包")
    meta = json.loads(body)
    hashes = meta["sha256"]
    if (meta["variant"] != RAIN_ID or meta["commit"] != COMMIT or meta["api"] != 1
            or meta["layer_cap"] != 999 or not _REQUIRED.issubset(hashes)
            or any(hashes.get(k) != v for k, v in RAIN_WEIGHTS.items())):
        raise AlphaArkError("幻雨之秋 999 层组件版本不一致")
    with _verify_lock:
        for name, digest in hashes.items():
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
                raise AlphaArkError(f"幻雨之秋组件路径无效 {name}")
            try:
                st = path.stat()
                key = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, digest)
                if not force and _verified.get(path) == key:
                    continue
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise AlphaArkError(f"幻雨之秋组件校验失败 {name}")
                _verified[path] = key
            except OSError as exc:
                raise AlphaArkError(f"幻雨之秋组件缺失 {name}") from exc
    return VERSION


def rain_status():
    try:
        return {"available": True, "error": "", **check_rain(), "variant": RAIN_ID}
    except (AlphaArkError, OSError, ValueError, KeyError, TypeError) as exc:
        return {"available": False, "error": str(exc)}


rain_runtime = AlphaArkRuntime(root=RAIN_ROOT, checker=check_rain)
atexit.register(rain_runtime.close)
