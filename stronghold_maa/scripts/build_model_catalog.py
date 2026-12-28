"""Repack an audited installer inventory as reproducible, shared release assets.

No directory discovery or network access. Only bytes listed in the original
installer's inventory and explicitly selected by release.json can be published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import re
import zipfile


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group(path: str, owners: set[str], size: int) -> str:
    if path.endswith((".zip", ".md", "/LICENSE", "/NOTICE", ".upstream")):
        return "sources-and-notices"
    if "/" in path and (size < 200_000 or len(owners) >= 5):
        return "shared-data"
    if len(owners) == 1:
        return next(iter(owners))
    if path.endswith(".exe"):
        return "runtime-" + min(owners)
    if path.endswith((".onnx", ".npz")):
        return "shared-onnx"
    return "shared-" + Path(path).name.split("-")[0]


def build(source: Path, inventory: Path, release: Path, out: Path) -> dict:
    spec = json.loads(release.read_text("utf-8-sig"))
    index = json.loads(inventory.read_text("utf-8-sig"))
    if out.exists() and any(out.iterdir()):
        raise ValueError("请选择空输出目录")
    out.mkdir(parents=True, exist_ok=True)
    blobs: dict[str, str] = {}
    owners = defaultdict(set)
    models = spec["models"]
    for key, item in models.items():
        if not re.fullmatch("[a-z][a-z0-9_-]{0,63}", key):
            raise ValueError(key)
        item.setdefault("version", spec["version"])
        files = item["files"] = {}
        for entry, expected in sorted(index.items()):
            if not entry.startswith("stronghold_maa/models/"):
                continue
            name = entry.removeprefix("stronghold_maa/models/")
            if item["adapter"] == "onnx":
                if name not in (key + ".onnx", key + ".facing.npz", key + ".item.npz"):
                    continue
            elif item["adapter"] != "alphaark" or not name.startswith(key + "/"):
                continue
            path = source / name
            if (not path.resolve().is_relative_to(source.resolve()) or path.is_symlink()
                    or digest(path) != expected):
                raise ValueError(f"与原安装包清单不符 {name}")
            files[name] = expected
            owners[expected].add(key)
            blobs.setdefault(expected, name)
        if not files:
            raise ValueError(f"安装包中缺少 {key}")

    groups = defaultdict(dict)
    for sha, name in blobs.items():
        size = (source / name).stat().st_size
        groups[group(name, owners[sha], size)][name] = [sha, size]

    parts = {}
    for key, entries in sorted(groups.items()):
        asset = out / (key + ".zip")
        with zipfile.ZipFile(asset, "w") as zf:
            for name in sorted(entries):
                data = (source / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != entries[name][0]:
                    raise ValueError(f"打包期间文件已更改 {name}")
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        parts[asset.name] = dict(tag=spec["tag"], sha256=digest(asset),
                                 size=asset.stat().st_size, entries=entries)
    catalog = dict(schema=1, sequence=spec["sequence"], game=spec["game"],
                   source=spec["source"], models=models, parts=parts)
    (out / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")
    checks = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_text(checks, encoding="utf-8", newline="\n")
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inventory", "release", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = build(**vars(args))
    print(f"{len(result['models'])} models / {len(result['parts'])} parts")
