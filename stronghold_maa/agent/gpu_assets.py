"""Pinned, optional DirectML runtime and weight-free encoder templates."""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path

from . import engine_profiles as profiles

RUNTIME = "1c7fd4ad7c86cbc66403cc9ef702194950743cb6c703ba0dafaccc13d851fc72"
TEMPLATES = {
    "128-4-3-gelu": "dccf59a01e727cf878b48690848b3d8971ada83eed61f5f913cdb0a9ea022e5d",
    "128-4-6-gelu": "790458172037cb5d08c78637053b6ae054d52c6138df53d99f93d02a940d8c7c",
    "192-6-4-relu": "c687f2ca0425a3ad3e7d6c87e87931497da18e153ce2cf8fb0bf0d4b3820d964",
}
UABQ_TEMPLATES = {
    "econ": "16b46a4b652718e5e6aa35431e8ed6ee1d1dd28dfebd49d2c276dc565039ee1c",
    "place": "ddbbd3de84541b2c37fce2323c5ffd90aa08d50e8d2ac3f74b45752523128692",
    "head": "fd030db64f79874885f9a8de0370f87e9d7479de1ce77a668d7c1fc65ddce67e",
}


def _json(path: Path, expected: str) -> dict:
    if not profiles._plain(path.parent) or not profiles._plain(path) or path.stat().st_size > 65536:
        raise ValueError("图形加速文件路径或大小异常")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("图形加速文件校验失败")
    return json.loads(data)


def runtime_files(root: Path) -> dict[str, str]:
    """Accept only the exact, licensed wheel subset prepared at build time."""
    directory = root / "runtime"
    if not profiles._plain(root):
        raise ValueError("图形加速目录异常")
    files = _json(directory / "manifest.json", RUNTIME)["files"]
    expected = {"manifest.json", "onnxruntime", "onnxruntime/capi", *files}
    for path in directory.rglob("*"):
        if not profiles._plain(path) or path.relative_to(directory).as_posix() not in expected:
            raise ValueError("DirectML 运行库含额外文件")
    for name, digest in files.items():
        path = directory / name
        profiles._check_digest.__wrapped__(path, digest, profiles._signature(path))
    return files


def validate(root: Path):
    files = {"runtime/" + name: digest for name, digest in runtime_files(root).items()}
    files["runtime/manifest.json"] = RUNTIME
    for name, digest in TEMPLATES.items():
        path = f"encoders/{name}.json"
        _json(root / path, digest)
        files[path] = digest
    return files


def _architecture(config, activation):
    dims = [config[k] for k in ("d", "heads", "layers")]
    actual = config.get("act", "gelu")
    key = "-".join(map(str, (*dims, actual)))
    if any(type(x) is not int for x in dims) or actual != activation or key not in TEMPLATES:
        raise ValueError("经济权重的层数、维度或激活函数与引擎设置不符")
    return key


def encoder(root: Path, weights: Path, spec: Path, activation: str) -> bytes:
    """Rebuild only the chosen graph in memory. The original file remains the only copy on disk."""
    import numpy as np

    if (not profiles._plain(root) or profiles._signature(spec)[0] > 1 << 20
            or profiles._signature(weights)[0] > 128 << 20):
        raise ValueError("经济权重大小异常")
    metadata = json.loads(spec.read_bytes())
    cfg = metadata.get("spec", metadata)
    key = _architecture(cfg, activation)
    template = _json(root / "encoders" / (key + ".json"), TEMPLATES[key])
    raw = weights.read_bytes()
    offset, tensors = 0, {}
    for name, shape in cfg["tensors"]:
        if (not isinstance(name, str) or name in tensors or not isinstance(shape, list)
                or len(shape) > 8 or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError("经济权重张量目录异常")
        tensors[name] = (offset, shape)
        offset += math.prod(shape) * 4
        if offset > len(raw):
            raise ValueError("经济权重数据不完整")
    if offset != len(raw):
        raise ValueError("经济权重长度与目录不符")

    graph = bytearray()
    for chunk, name, shape, part in template["chunks"]:
        graph.extend(base64.b64decode(chunk))
        start, expected = tensors[name]
        if expected != shape:
            raise ValueError(f"经济权重维度不符 {name}")
        x = np.frombuffer(raw, "<f4", count=math.prod(shape), offset=start).reshape(shape)
        if part is not None:
            x = x.reshape(3, shape[0] // 3, *shape[1:])[part]
        if not np.isfinite(x).all():
            raise ValueError("经济权重含非有限值")
        graph.extend(x.T.tobytes())
    graph.extend(base64.b64decode(template["tail"]))
    return bytes(graph)
