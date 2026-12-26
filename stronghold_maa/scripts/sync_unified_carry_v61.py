"""Install the two identical Carry V6.1 exports into one isolated MetaV3 runtime.

Run after building the 999-layer engine. Only the three native inference
files are taken from the exports. No training checkpoint is loaded or shipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


MAA = Path(__file__).resolve().parents[1]
EXPORTS = {
    "band_bonus": "carry_post_bonus_v61",
    "band_amiya": "carry_post_amiya_v61",
}
WEIGHTS = {
    "econ-v0.3.2": ("best_unified.econrs", "01d882db728ea8b4ac9e97897270d498ddb3b1d5f8373e76ede0c2cd7a33fa0d"),
    "econ-v0.3.2.json": ("best_unified.econrs.json", "abdee05f349e1972512ca76d60ce4c0eb9c2ce538453c49c6e84d14b0f16e752"),
    "placement-v0.2.0.genrs": ("best_unified.genrs", "e5cf34e55b12c7a261cfdbb254e103af2dc80ac75c3d80318cd35aea6cb85708"),
}
PROFILE = "carry_v61"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_exports(runs: Path) -> dict[str, Path]:
    result = {}
    for key, folder in EXPORTS.items():
        for target, (source, expected) in WEIGHTS.items():
            path = runs / folder / source
            if _hash(path) != expected:
                raise ValueError(f"{key} 的 {source} 与 V6.1 IT24 不一致，不能合并为同一组权重")
            result[target] = path
    return result


def install(base: Path, runs: Path) -> None:
    manifest = base / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    if meta.get("variant") != "unified_metav3":
        raise ValueError("请先构建独立的 UnifiedBrain-MetaV3 模型")
    sources = _verified_exports(runs)
    # The native runner resolves all assets relative to its own executable.
    # The two strategies share one native directory, distinct from the generic one.
    hashes = {k: v for k, v in meta["sha256"].items() if not k.startswith(PROFILE + "/")}
    for name, expected in hashes.items():
        path = base / name
        if not path.resolve().is_relative_to(base.resolve()) or _hash(path) != expected:
            raise ValueError(f"MetaV3 基础文件校验失败 {name}")
        if name not in WEIGHTS and (name.startswith(("training/", "data/")) or name in (
                "alphaark_cpu.exe", "tables_v3_1_1.json", "diy_v3_1_1.json", "placement-scorer-v0.1.0.bin")):
            sources[name] = path
    if "alphaark_cpu.exe" not in sources or "UnifiedBrain-MetaV3-source.zip" not in hashes:
        raise ValueError("缺少配套的 999 层推理器或源码")
    with zipfile.ZipFile(base / "UnifiedBrain-MetaV3-source.zip") as archive:
        for unit in ("tokens", "encode", "team"):
            if b"crate::player::BOND_LAYER_CAP / 100.0" not in archive.read(f"engine/src/econ/{unit}.rs"):
                raise ValueError(f"{unit} 未升级到 999 层")
    dest = base / PROFILE
    with tempfile.TemporaryDirectory(prefix="carry-v61-", dir=base.parent) as tmp:
        temp = Path(tmp)
        staged = temp / PROFILE
        for name, src in sources.items():
            out = staged / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
            expected = WEIGHTS[name][1] if name in WEIGHTS else hashes[name]
            if _hash(out) != expected:
                raise ValueError(f"复制校验失败 {name}")
            hashes[f"{PROFILE}/{name}"] = expected
        meta["sha256"] = dict(sorted(hashes.items()))
        meta["profiles"] = dict.fromkeys(EXPORTS, PROFILE)
        new_manifest = temp / "manifest.json"
        new_manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        if dest.exists():
            paths = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
            if dest.is_symlink() or dest.resolve().parent != base.resolve() or paths - sources.keys():
                raise ValueError("目标目录中存在额外内容，已停止更新")
            dest.rename(temp / "previous")
        try:
            staged.rename(dest)
            new_manifest.replace(manifest)
        except BaseException:
            if dest.exists():
                dest.rename(staged)
            if (temp / "previous").exists():
                (temp / "previous").rename(dest)
            raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=MAA.parent / "stronghold_rl_ai" / "runs")
    args = cli.parse_args()
    install(MAA / "models" / "unified_metav3", args.runs)
    print("UnifiedBrain-MetaV3 已安装复奏和阿米娅共用的 V6.1 IT24 推理权重")
