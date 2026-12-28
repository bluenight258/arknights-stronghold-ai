"""Extend the pinned R2 model catalog with two independently verified V4 exports.

The 8.3.6.0 client keeps its original catalog. Publish the result as
v4/catalog.json in the model repository and catalog.json in the R3 release.
Reused components still point at their immutable R2 assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

R2 = "33ce75b0572bb05f0710bd6a32ba4232a6e56dba975e500ff427ee6cd3e4fb35"
TAG = "models-v0.8.37-2.8.01-r3"
EXPORTS = {
    "amiya": (
        "S62", "IT64", "阿米娅", "推荐阿米娅、重点监护。",
        "a8260aafa2a3bd7c136f6202291e7cd2675bbbb4e1d7842fa18bb9abc4323cbb",
        "e8367e7880b55375438a681cbd0ee84945630561f9a3717ea868c4690025deed",
    ),
    "bonus": (
        "S54", "IT24", "复奏", "推荐复奏、私募基金。",
        "10ef4e675a6eee2fcec6e995961e3860c43cf989bc553e214eca386cf6634589",
        "46ed87bc94a7ceac05c7d4f0a9118c2a9792ffc7d2dc008938ed7fb4600709d0",
    ),
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _checked(path: Path, sha: str) -> bytes:
    data = path.read_bytes()
    if _sha(data) != sha:
        raise ValueError(f"文件与已审核的推理版本不一致 {path.name}")
    return data


def _encode(doc: dict) -> bytes:
    return (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def build(r2: Path, runs: Path, out: Path) -> dict:
    doc = json.loads(_checked(r2 / "catalog.json", R2))
    if out.exists() and any(out.iterdir()):
        raise ValueError("请选择空输出目录")
    out.mkdir(parents=True, exist_ok=True)
    for asset, part in doc["parts"].items():
        _checked(r2 / asset, part["sha256"])
        shutil.copyfile(r2 / asset, out / asset)
    base = "alphaark_carry_v23"
    files = doc["models"][base]["files"]
    with zipfile.ZipFile(out / "shared-data.zip") as zf:
        raw = zf.read(f"{base}/manifest.json")
    if _sha(raw) != files[f"{base}/manifest.json"]:
        raise ValueError("双网基础清单校验失败")
    doc.update(sequence=3, source={"base": doc["source"], "exports": {}})
    for name, (stage, step, title, advice, econ, gen) in EXPORTS.items():
        key = f"alphaark_carry_v4_{name}"
        run = f"ark_carry_v4_{name}_{stage.lower()}_{step.lower()}"
        root = runs / run
        # Never enumerate the training directory. No checkpoints or logs are exported.
        meta = json.loads(raw)
        meta.update(variant=key, arch="AlphaArk-Original-DualNet-999L-CarryV4",
                    source_run=run, checkpoint=step)
        sha = meta["sha256"]
        _checked(root / "best_econ.json", sha["econ-v0.3.2.json"])
        sha["econ-v0.3.2"] = econ
        sha["placement-v0.2.0.genrs"] = gen
        payload = {
            "econ-v0.3.2": _checked(root / "best_econ", econ),
            "placement-v0.2.0.genrs": _checked(root / "best_placement.genrs", gen),
            "manifest.json": _encode(meta),
        }
        entries = {}
        asset = out / (key + ".zip")
        with zipfile.ZipFile(asset, "w") as zf:
            for filename, data in sorted(payload.items()):
                path = f"{key}/{filename}"
                info = zipfile.ZipInfo(path)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                entries[path] = [_sha(data), len(data)]
        doc["source"]["exports"][key] = dict(stage=stage, checkpoint=step)
        doc["parts"][asset.name] = dict(tag=TAG, sha256=_sha(asset.read_bytes()),
                                        size=asset.stat().st_size, entries=entries)
        installed = {f"{key}/{n}": h for n, h in sha.items()}
        installed[f"{key}/manifest.json"] = _sha(payload["manifest.json"])
        doc["models"][key] = dict(
            adapter="alphaark", name=f"AlphaArk V4 · {title}特化 {stage} {step}",
            description=f"{advice} 独立经济与摆位权重，支持单人和联机。切换策略会保留已选模型。",
            version=f"4.0-{stage}-{step}", files=installed,
        )
    (out / "catalog.json").write_bytes(_encode(doc))
    checks = "".join(f"{_sha(p.read_bytes())}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_bytes(checks.encode("utf8"))
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("r2", "runs", "out"):
        cli.add_argument("--" + option, required=True, type=Path)
    result = build(**vars(cli.parse_args()))
    print(f"{len(result['models'])} 个模型包，{len(result['parts'])} 个组件")
