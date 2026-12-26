"""Packaging the two MetaV3 entries must preserve exact, auditable model files."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("metav3_portable", ROOT / "scripts/build_portable_release.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
MODEL = Path("models/unified_metav3")


def test_real_dual_runner_package_is_exact_and_passes_release_audit(tmp_path):
    src = ROOT / MODEL
    if not (src / "carry_v61").is_dir():
        pytest.skip("本机未安装 MetaV3 兜底版")
    dest = tmp_path / "app"
    builder._stage_unified_metav3(ROOT, dest)
    out = dest / MODEL
    assert (out / "manifest.json").read_bytes() == (src / "manifest.json").read_bytes()
    hashes = json.loads((out / "manifest.json").read_bytes())["sha256"]
    files = {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()}
    assert files == set(hashes) | {"manifest.json"}
    assert hashes["econ-v0.3.2"] != hashes["carry_v61/econ-v0.3.2"]
    assert hashes["alphaark_cpu.exe"] == hashes["carry_v61/alphaark_cpu.exe"]
    archive = tmp_path / "component.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in sorted(files):
            data = (out / name).read_bytes()
            if name in hashes:
                assert hashlib.sha256(data).hexdigest() == hashes[name]
            info = zipfile.ZipInfo(f"test/stronghold_maa/{MODEL.as_posix()}/{name}", builder.NEUTRAL_ZIP_TIME)
            z.writestr(info, data)
    builder.audit_release_zip(archive, "test")


@pytest.mark.parametrize("case", ["optional", "no-manifest", "no-source", "incomplete", "modified", "escape",
                                  "absent-profile", "broken-profile", "engine-mismatch", "one", "both"])
def test_builder_rejects_partial_or_changed_model(tmp_path, case):
    stage = builder._stage_unified_metav3
    src, dest = tmp_path / "src", tmp_path / "dst"
    base = src / MODEL
    if case == "optional":
        stage(src, dest)
        assert not (dest / MODEL).exists()
        return
    files = {"alphaark_cpu.exe", "econ-v0.3.2", "econ-v0.3.2.json", "placement-v0.2.0.genrs",
             "placement-scorer-v0.1.0.bin"}
    names = files | {"UnifiedBrain-MetaV3-source.zip", "LICENSE", "NOTICE.md"}
    hashes = {}
    manifest = {"variant": "unified_metav3", "api": 1, "sha256": hashes}
    if case != "one":
        names |= {"carry_v61/" + name for name in files}
        manifest["profiles"] = {"band_bonus": "carry_v61", "band_amiya": "carry_v61"}
    for n in names:
        path = base / n
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
        hashes[n] = hashlib.sha256(path.read_bytes()).hexdigest()
    (base / "local-debug.log").write_bytes(b"unlisted")
    if case == "no-source":
        del hashes["UnifiedBrain-MetaV3-source.zip"]
    if case == "incomplete":
        del hashes["carry_v61/econ-v0.3.2"]
    if case == "modified":
        (base / "carry_v61/econ-v0.3.2").write_bytes(b"changed")
    if case == "escape":
        hashes["../other"] = "0" * 64
    if case == "absent-profile":
        del manifest["profiles"]
    if case == "broken-profile":
        manifest["profiles"]["band_bonus"] = "x"
    if case == "engine-mismatch":
        hashes["carry_v61/alphaark_cpu.exe"] = "0" * 64
    if case != "no-manifest":
        (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if case in ("one", "both"):
        stage(src, dest)
        assert (dest / MODEL / "alphaark_cpu.exe").is_file()
        assert not (dest / MODEL / "local-debug.log").exists()
        assert (dest / MODEL / "carry_v61/alphaark_cpu.exe").is_file() == (case == "both")
    else:
        with pytest.raises(RuntimeError, match="MetaV3"):
            stage(src, dest)
        assert not (dest / MODEL / "manifest.json").exists()


@pytest.mark.parametrize("variant", ["alphaark_carry_v2", "alphaark_carry_v23", "alphaark_rain_hs5"])
def test_999_extra_manifests_and_components_are_checked(tmp_path, variant):
    src, dst = tmp_path / "src", tmp_path / "dst"
    base = src / "models" / variant
    model = ROOT / "models" / variant
    stage = builder._stage_extra_alphaark_models
    stage(src, dst)
    assert not dst.exists()
    base.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="安装不完整"):
        stage(src, dst)
    manifest = base / "manifest.json"
    manifest.write_bytes(b"{}")
    with pytest.raises(RuntimeError, match="组件清单"):
        stage(src, dst)
    if not (model / "manifest.json").is_file():
        return
    manifest.write_bytes((model / "manifest.json").read_bytes())
    hashes = json.loads(manifest.read_bytes())["sha256"]
    first = base / next(iter(hashes))
    first.parent.mkdir(parents=True, exist_ok=True)
    first.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="组件校验失败"):
        stage(src, dst)
    for name in hashes:
        p = base / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((model / name).read_bytes())
    (base / "local.log").write_text("private", encoding="utf-8")
    stage(src, dst)
    final = dst / "models" / variant
    assert {f.relative_to(final).as_posix() for f in final.rglob("*") if f.is_file()} == set(hashes) | {"manifest.json"}
    assert (final / "manifest.json").read_bytes() == manifest.read_bytes()
    assert all(hashlib.sha256((final / k).read_bytes()).hexdigest() == v for k, v in hashes.items())
