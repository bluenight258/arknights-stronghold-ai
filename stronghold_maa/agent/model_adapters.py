"""Validate a complete staged package using the same contracts as the live runners."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

from .model_catalog import ModelError, require
from .model_registry import COMMUNITY_NATIVE_IDS, NATIVE_CARRY_IDS


def _native(root: Path, key: str, files: dict) -> None:
    from . import alphaark_runtime as engine
    from .alphaark_community import check_community_native
    from .alphaark_rain import check_rain

    directory = root / key
    meta = json.loads((directory / "manifest.json").read_bytes())
    # The inner manifest is read by the CPU engine. Check every path before
    # invoking even its file validator. Keep the original bytes unchanged.
    require(all(files.get(key + "/" + name) == sha and isinstance(sha, str)
                for name, sha in meta["sha256"].items()), "原生模型清单与发布内容不一致")
    if key in COMMUNITY_NATIVE_IDS:
        check_community_native(key, root=directory, force=True)
    elif key in NATIVE_CARRY_IDS:
        engine._check_native_carry_install(directory, key, force=True)
    else:
        check = {
            "alphaark": engine._check_install,
            "alphaark_stable": engine._check_stable_install,
            "alphaark_bloodwolf": engine._check_bloodwolf_install,
            "unified_metav3": engine._check_unified_metav3_install,
            "alphaark_rain_hs5": check_rain,
        }[key]
        check(root=directory, force=True)


def _check_sidecar(path: Path):
    # Bound the nested NumPy archive before the existing allow_pickle=False readers.
    with zipfile.ZipFile(path) as zf:
        entries = zf.infolist()
        require(0 < len(entries) <= 128 and len(entries) == len(set(zf.namelist()))
                and all(e.filename.endswith(".npy") and not e.flag_bits & 1 for e in entries)
                and sum(e.file_size for e in entries) <= 32 * 1024 * 1024,
                "附属网络内容或解压大小异常")


def _onnx(root: Path, key: str, files: dict) -> dict:
    import onnxruntime as ort
    from .onnx_adapter import PolicySession

    path = root / (key + ".onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    # Byte loading also excludes graphs relying on unlisted external data.
    session = ort.InferenceSession(path.read_bytes(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    signature = PolicySession(session).check()
    facing = path.with_suffix(".facing.npz")
    if facing.name in files:
        from facing_policy import FacingPolicy
        require(signature["num_actions"] == 56, "自主朝向需要逐格选位模型")
        _check_sidecar(facing)
        FacingPolicy.load(facing, base_path=path)
    item = path.with_suffix(".item.npz")
    if item.name in files:
        from item_head import ItemHead
        require(signature["obs_dim"] == 2119, "检索采购需要 V8 模型")
        _check_sidecar(item)
        ItemHead.load(item, base_path=path, facing_path=facing)
    return signature


ADAPTERS = {"alphaark": _native, "onnx": _onnx}


def validate(root: Path, key: str, item: dict) -> dict | None:
    try:
        return ADAPTERS[item["adapter"]](root, key, item["files"])
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(f"{key} 适配检查失败（{type(exc).__name__}）") from exc
