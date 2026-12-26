"""将 5090 训练好的原版 AlphaArk 分离双网 999 层兜底 V2 / V2.3 推理权重打包为独立工作台模型目录。

仅复制推理期所需的原生权重（best_econ / best_econ.json / best_placement.genrs），
并复用已校验通过的 999 层 Windows x64 推理引擎（alphaark_cpu.exe）与官方静态数据，
V2 IT20 和 V2.3 IT64 分目录安装。指定 --checkpoint V23_IT64 可导入四策略版本。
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
DEFAULT_RUN_DIR = MAA.parent / "stronghold_rl_ai" / "runs" / "ark_carry_v2_solo_abyss_amiya"
V23_RUN = "ark_carry_v23_multi_abyss_it64"
V23_WEIGHTS = {
    "econ-v0.3.2": "31104f7e0236184abfd1d678b0db9b6ab633d72058832a91e02f3a68c038abac",
    "placement-v0.2.0.genrs": "6e174a1a0a5750dc0453e988891deff1faf7ac440abf8a13f516d2058a5e3c51",
}
EXPECTED_ENGINE_SHA256 = "91c43981889fa063cd17fcd31beeba2c991f7d7b377ce6099d6d1250e35b29fc"
EXPECTED_ECON_JSON_SHA256 = "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6"
EXPECTED_SCORER_SHA256 = "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4"
COMMIT = "7fe74d65d6de1d714be5e34b2bdf54d84c04758b"

WEIGHT_MAP = {
    "econ-v0.3.2": "best_econ",
    "econ-v0.3.2.json": "best_econ.json",
    "placement-v0.2.0.genrs": "best_placement.genrs",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_native_weights(run_dir: Path) -> dict[str, tuple[Path, str]]:
    out: dict[str, tuple[Path, str]] = {}
    for target, src_name in WEIGHT_MAP.items():
        p = run_dir / src_name
        if not p.is_file():
            raise FileNotFoundError(f"找不到 V2 原生推理权重：{p}")
        digest = _sha256(p)
        if target == "econ-v0.3.2.json":
            if digest != EXPECTED_ECON_JSON_SHA256:
                raise ValueError(
                    f"econ-v0.3.2.json 哈希与原生 GELU 官方规格不符：got={digest}"
                )
            spec = json.loads(p.read_bytes())
            if spec.get("act") == "relu":
                raise ValueError("原版双网 V2 应使用原生 GELU 配置，不能带 act=relu")
        elif target == "placement-v0.2.0.genrs":
            head = p.read_bytes()[:8]
            if head != b"SHGENRS4":
                raise ValueError(f"摆位权重格式不是 SHGENRS4：{head!r}")
        out[target] = (p, digest)
    return out


def install(
    *,
    metav3_base: Path,
    run_dir: Path,
    dest: Path,
    checkpoint_label: str = "IT20",
) -> dict[str, str]:
    v23 = checkpoint_label.upper() in {"V23_IT64", "IT64"}
    variant = "alphaark_carry_v23" if v23 else "alphaark_carry_v2"
    if dest.name in {"alphaark_carry_v2", "alphaark_carry_v23"} and dest.name != variant:
        raise ValueError(f"目标目录与检查点不匹配，请使用 {variant}")
    if dest.exists() and (dest / "manifest.json").is_file():
        if json.loads((dest / "manifest.json").read_bytes()).get("variant") != variant:
            raise ValueError("拒绝覆盖其他模型")
    manifest_src = metav3_base / "manifest.json"
    if not manifest_src.is_file():
        raise FileNotFoundError(f"缺少 999 层引擎来源清单：{manifest_src}")
    meta_src = json.loads(manifest_src.read_bytes())
    src_hashes: dict[str, str] = meta_src["sha256"]

    if src_hashes.get("alphaark_cpu.exe") != EXPECTED_ENGINE_SHA256:
        raise ValueError("unified_metav3 中的 alphaark_cpu.exe 哈希与已验收 999 层引擎不符")
    if src_hashes.get("placement-scorer-v0.1.0.bin") != EXPECTED_SCORER_SHA256:
        raise ValueError("placement-scorer-v0.1.0.bin 哈希与官方评分器不符")
    src_zip = metav3_base / "UnifiedBrain-MetaV3-source.zip"
    if not src_zip.is_file():
        raise FileNotFoundError(f"缺少 999 层源码校验包：{src_zip}")
    with zipfile.ZipFile(src_zip) as archive:
        for unit in ("tokens", "encode", "team"):
            if b"crate::player::BOND_LAYER_CAP / 100.0" not in archive.read(f"engine/src/econ/{unit}.rs"):
                raise ValueError(f"配套引擎源码 {unit}.rs 未升级到 999 层")
        if b'spec["act"].as_str() == Some("relu")' not in archive.read("engine/src/econ/attn.rs"):
            raise ValueError("配套引擎源码 attn.rs 缺少双激活（ReLU / 原生 GELU）支持")

    # 收集并校验所有共享基础组件（引擎、评分器、静态表、data/、training/）
    sources: dict[str, tuple[Path, str]] = {}
    for name, expected in src_hashes.items():
        if name.startswith("carry_v61/") or name in WEIGHT_MAP:
            continue
        if not (
            name.startswith(("data/", "training/"))
            or name in ("alphaark_cpu.exe", "tables_v3_1_1.json", "diy_v3_1_1.json", "placement-scorer-v0.1.0.bin")
        ):
            continue
        src_path = metav3_base / name
        if not src_path.resolve().is_relative_to(metav3_base.resolve()):
            raise ValueError(f"非法源路径：{name}")
        if _sha256(src_path) != expected:
            raise ValueError(f"基础组件校验失败：{name}")
        sources[name] = (src_path, expected)

    # 注入原版双网 V2 推理权重
    weights = _verify_native_weights(run_dir)
    matches_v23 = [weights[name][1] == digest for name, digest in V23_WEIGHTS.items()]
    if v23 and not all(matches_v23):
        raise ValueError("V2.3 IT64 经济或摆位权重与发布记录不一致")
    if not v23 and (any(matches_v23) or run_dir.name == V23_RUN):
        raise ValueError("导入 V2.3 四策略权重请指定 --checkpoint V23_IT64")
    sources.update(weights)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="alphaark-carry-v2-", dir=dest.parent) as tmp:
        temp = Path(tmp)
        staged = temp / dest.name
        staged.mkdir(parents=True, exist_ok=True)
        out_hashes: dict[str, str] = {}
        for rel, (src_path, expected) in sorted(sources.items()):
            out_path = staged / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, out_path)
            actual = _sha256(out_path)
            if actual != expected:
                raise ValueError(f"复制后校验失败：{rel}")
            out_hashes[rel] = actual

        manifest_obj = {
            "commit": COMMIT,
            "api": 1,
            "variant": variant,
            "arch": "AlphaArk-Original-DualNet-999L-CarryV23" if v23 else "AlphaArk-Original-DualNet-999L-CarryV2",
            "source_run": V23_RUN if v23 else run_dir.name,
            "checkpoint": "IT64" if v23 else str(checkpoint_label),
            "sha256": dict(sorted(out_hashes.items())),
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        prev = temp / "previous"
        if dest.exists():
            if dest.is_symlink() or dest.resolve().parent != dest.parent.resolve():
                raise ValueError(f"目标目录路径异常，已拒绝覆盖：{dest}")
            dest.rename(prev)
        try:
            staged.rename(dest)
        except BaseException:
            if dest.exists():
                dest.rename(staged)
            if prev.exists():
                prev.rename(dest)
            raise
    return out_hashes


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", "--src", type=Path)
    cli.add_argument("--metav3-base", type=Path, default=MAA / "models" / "unified_metav3")
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--checkpoint", default="IT20")
    args = cli.parse_args()
    v23 = args.checkpoint.upper() in {"V23_IT64", "IT64"}
    variant = "alphaark_carry_v23" if v23 else "alphaark_carry_v2"
    default_run = DEFAULT_RUN_DIR.parent / V23_RUN if v23 else DEFAULT_RUN_DIR
    dest = args.dest or MAA / "models" / variant
    hashes = install(
        metav3_base=args.metav3_base,
        run_dir=args.run_dir or default_run,
        dest=dest,
        checkpoint_label=args.checkpoint,
    )
    print(
        f"{variant} 已独立安装到 {dest}（共 {len(hashes)} 个校验组件，"
        f"econ={hashes['econ-v0.3.2'][:16]}, gen={hashes['placement-v0.2.0.genrs'][:16]}）"
    )


if __name__ == "__main__":
    main()
