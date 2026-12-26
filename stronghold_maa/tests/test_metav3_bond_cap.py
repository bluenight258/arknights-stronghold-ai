"""The installed UnifiedBrain feature encoder must agree with the battle layer cap."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import zipfile

import pytest

from agent import alphaark_runtime as runtime
from scripts import build_unified_metav3 as build


ROOT = runtime.UNIFIED_METAV3_ROOT
SOURCE = "UnifiedBrain-MetaV3-source.zip"


def test_all_three_inputs_use_the_same_exact_patch_and_reject_missing_or_duplicate_sites():
    assert build._BOND_LAYER_INPUTS == {
        "engine/src/econ/tokens.rs": b"z(layers)",
        "engine/src/econ/encode.rs": b"layers",
        "engine/src/econ/team.rs": b"l",
    }
    for path, expr in build._BOND_LAYER_INPUTS.items():
        old = b"crate::jsmath::min(3.0, " + expr + b" / 100.0)"
        expected = b"crate::jsmath::min(crate::player::BOND_LAYER_CAP / 100.0, " + expr + b" / 100.0)"
        assert build._patch_bond_layers(path, b"pre " + old + b" post") == b"pre " + expected + b" post"
        for malformed in (old + old, b"unrelated", expected):
            with pytest.raises(RuntimeError):
                build._patch_bond_layers(path, malformed)


@pytest.mark.skipif(not (ROOT / "manifest.json").is_file(), reason="optional UnifiedBrain-MetaV3 package missing")
def test_unified_source_is_packaged_and_bound_to_the_runtime_manifest():
    hashes = json.loads((ROOT / "manifest.json").read_bytes())["sha256"]
    for name in ("alphaark_cpu.exe", SOURCE):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == hashes[name]
    with zipfile.ZipFile(ROOT / SOURCE) as archive:
        assert archive.testzip() is None
        for path, expr in build._BOND_LAYER_INPUTS.items():
            body = archive.read(path)
            assert body.count(b"crate::jsmath::min(crate::player::BOND_LAYER_CAP / 100.0, "
                              + expr + b" / 100.0)") == 1
            assert b"crate::jsmath::min(3.0, " + expr + b" / 100.0)" not in body
        assert b'spec["act"].as_str() == Some("relu")' in archive.read("engine/src/econ/attn.rs")
        exported = archive.read("build_unified_metav3.py").decode("utf-8-sig").splitlines()
        assert exported == Path(build.__file__).read_text(encoding="utf-8-sig").splitlines()
    assert json.loads((ROOT / "econ-v0.3.2.json").read_bytes())["act"] == "relu"


@pytest.mark.skipif(os.name != "nt" or platform.machine().lower() not in {"x86_64", "amd64"}
                    or not (ROOT / "manifest.json").is_file(), reason="requires packaged Windows x64 engine")
def test_unified_runtime_catalog_and_rank_respond_above_300_and_saturate_at_999():
    runtime._check_unified_metav3_install(force=True)
    engine = runtime.unified_metav3_runtime
    catalog = engine.request("catalog")
    assert catalog["operators"] and catalog["items"]
    tiles = engine.request("tiles", dict(map="m10", round=5, level=3))["tiles"]
    cells = [[x, y] for x, y, high in tiles if not high]
    board = [dict(uid=i + 1, name=name, elite=False, cell=cells[i], dir="right", items=[])
             for i, name in enumerate(("拜松", "拜松", "霜叶"))]
    q = dict(round=6, level=3, money=15, hp=25, band="band_bonus", map="m10", tiles=tiles,
             promo=False, locked=False, width=5, cap=6, bans=[], board=board, seed=1234,
             bench=[dict(uid=4, slot=0, name="慕斯", elite=False, items=[])], bag=[],
             shop=[dict(idx=i, kind="operator", name=n) for i, n in enumerate(("拜松", "角峰"))],
             links=[], unknown_bench=[])

    def evaluate(count):
        layers = dict.fromkeys(("远见", "维多利亚", "炎", "哥伦比亚"), count)
        result = engine.request("rank", dict(q, layers=layers))
        assert result["phase"] == "econ"
        assert result["ranked"] and all(math.isfinite(row["logit"]) for row in result["ranked"])
        assert math.isfinite(result["value"])
        return result["value"], result["ranked"]

    assert evaluate(300) != evaluate(301)
    assert evaluate(998) != evaluate(999) == evaluate(1000) == evaluate(1532)
    plan = engine.request("layout", dict(q, layers={"远见": 999}))
    assert {row["uid"] for row in plan["plan"]} == {1, 2, 3}
