"""V2.3 IT64 must stay independent of IT20 and keep its four recommended bands."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import pytest

from agent import alphaark_runtime as rt
from agent.coop_support import UNIVERSAL_ALPHAARK_IDS, default_coop_fallbacks_for_model
from agent.launch_preferences import launch_choices
from agent.onnx_brain import ASSISTED, route_decision_mode

CID = "alphaark_carry_v23"
PREVIOUS = "alphaark_carry_v2"
BANDS = ("band_bonus", "band_amiya", "band_fund", "band_takecare")
ROOT = rt.CARRY_V23_ROOT
installed = pytest.mark.skipif(
    os.name != "nt" or not (ROOT / "manifest.json").is_file(),
    reason="需要 Windows x64 版 V2.3 IT64 推理目录",
)


def test_two_slots_are_independent_and_have_separate_preferences():
    assert {CID, PREVIOUS}.issubset(UNIVERSAL_ALPHAARK_IDS)
    assert rt.carry_v23_runtime is not rt.carry_v2_runtime
    assert rt.CARRY_V2_ROOT != ROOT
    assert route_decision_mode("onnx", CID, "model") == ASSISTED
    assert default_coop_fallbacks_for_model(CID)[:4] == BANDS
    assert default_coop_fallbacks_for_model(PREVIOUS)[:4] != BANDS
    for solo, coop in [(CID, PREVIOUS), (PREVIOUS, CID)]:
        saved = {"lastSoloModelId": solo, "lastCoopModelId": coop}
        assert launch_choices(saved) == saved


def test_absent_slot_does_not_reuse_other_model(tmp_path, monkeypatch):
    import web_ui

    monkeypatch.setattr(rt, "CARRY_V23_ROOT", tmp_path / CID)
    controller = web_ui.StrongholdWebController(root_dir=tmp_path)
    assert not controller.get_alphaark_carry_v23_status()["available"]
    assert not rt.carry_v23_status()["available"]
    opts = dict(raw_brain="onnx", raw_focus="", play_mode="coop", game_mode="mode_multi_abyss")
    assert controller._validate_alphaark_request(raw_model=CID, **opts)
    assert CID not in [entry["id"] for entry in controller.list_available_models()]


def test_sync_refuses_cross_install_and_mixed_weights(tmp_path):
    from scripts import sync_ark_carry_v2 as sync

    # Slot mismatches must be rejected before reading or writing any model data.
    for slot, checkpoint in ((PREVIOUS, "V23_IT64"), (CID, "IT20")):
        target = tmp_path / slot
        target.mkdir()
        marker = target / "keep"
        marker.write_bytes(b"original")
        with pytest.raises(ValueError, match="检查点不匹配"):
            sync.install(metav3_base=tmp_path, run_dir=tmp_path, dest=target, checkpoint_label=checkpoint)
        assert marker.read_bytes() == b"original"


@installed
def test_sync_reproduces_manifest_and_pins_both_weights(tmp_path):
    from scripts import sync_ark_carry_v2 as sync

    if not (rt.UNIFIED_METAV3_ROOT / "UnifiedBrain-MetaV3-source.zip").is_file():
        pytest.skip("需要 999 层引擎的配套源码校验包")
    src, dest = tmp_path / "renamed", tmp_path / CID
    src.mkdir()
    for name, training_name in sync.WEIGHT_MAP.items():
        shutil.copyfile(ROOT / name, src / training_name)
    kwargs = dict(metav3_base=rt.UNIFIED_METAV3_ROOT, run_dir=src, dest=dest)
    sync.install(**kwargs, checkpoint_label="V23_IT64")
    assert (dest / "manifest.json").read_bytes() == (ROOT / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="V23_IT64"):
        sync.install(metav3_base=rt.UNIFIED_METAV3_ROOT, run_dir=src, dest=tmp_path / PREVIOUS)
    for name in ("best_econ", "best_placement.genrs"):
        path = src / name
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        with pytest.raises(ValueError, match="IT64"):
            sync.install(**kwargs, checkpoint_label="IT64")
        path.write_bytes(original)
    assert (dest / "manifest.json").read_bytes() == (ROOT / "manifest.json").read_bytes()


@installed
def test_wrong_checkpoint_rejected_even_with_consistent_manifest(tmp_path, monkeypatch):
    alt = tmp_path / CID
    shutil.copytree(ROOT, alt)
    monkeypatch.setattr(rt, "CARRY_V23_ROOT", alt)
    assert rt.carry_v23_status()["available"]
    weights = alt / "econ-v0.3.2"
    weights.write_bytes(b"unexpected model")
    with pytest.raises(rt.AlphaArkError, match="econ-v0.3.2"):
        rt._check_carry_v23_install(force=True)
    fp = alt / "manifest.json"
    doc = json.loads(fp.read_bytes())
    doc["sha256"][weights.name] = hashlib.sha256(weights.read_bytes()).hexdigest()
    fp.write_text(json.dumps(doc), encoding="utf-8")
    assert not rt.carry_v23_status()["available"]


@installed
def test_workbench_exposes_four_choices_and_rejects_invalid_names():
    import web_ui

    controller = web_ui.StrongholdWebController(root_dir=ROOT.parents[1])
    meta = controller.get_meta()
    assert meta["alphaark"][CID + "_available"]
    assert not meta["alphaark"][CID + "_error"]
    assert tuple(meta["default_coop_fallbacks"][CID][:4]) == BANDS
    for key, mode, level in (("models", "solo", "mode_single_20"), ("coop_models", "coop", "mode_multi_abyss")):
        entry, = [m for m in meta[key] if m["id"] == CID]
        assert entry["alphaark"]["variant"] == CID
        assert "V2.3 IT64" in entry["display_name"]
        assert entry["preferred_strategies"] == [web_ui.LABELS[b] for b in BANDS]
        assert tuple(entry["coop_fallback_ids"][:4]) == BANDS
        opts = dict(raw_brain="onnx", raw_focus="", play_mode=mode, game_mode=level)
        assert controller._validate_alphaark_request(raw_model=CID, **opts) is None
        for bad in (CID.upper(), CID + ".onnx", "models/coop/" + CID):
            assert controller._validate_alphaark_request(raw_model=bad, **opts)


@installed
@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
def test_catalog_rank_and_layout_for_each_band(tmp_path, mode):
    from agent.main import StrongholdAgentController

    controller = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    brain = controller._get_brain("onnx", CID, difficulty_mode=mode)
    runner = rt.carry_v23_runtime
    try:
        assert brain.variant == CID and brain._asset_root == ROOT
        assert "V2.3 IT64" in brain.active_engine_name
        assert "拜松" in runner.request("catalog")["operators"]
        tiles = runner.request("tiles", dict(map="m10", round=6, level=3))["tiles"]
        cells = [[c, r] for c, r, high in tiles if not high]
        board = [
            dict(uid=i + 1, name=name, elite=False, cell=cells[i], dir="right", items=[])
            for i, name in enumerate(("拜松", "拜松", "霜叶"))
        ]
        for band in BANDS:
            brain.set_strategy(band)
            assert brain.env.strategy_id == band and brain.runner is runner
            state = dict(
                round=6, level=3, money=15, hp=25, band=band, map="m10", tiles=tiles,
                promo=False, locked=False, width=5, cap=6, bans=[], board=board, seed=1234,
                bag=[], links=[], unknown_bench=[], bench=[], layers={"远见": 999, "维多利亚": 999},
                shop=[dict(idx=i + 1, kind="operator", name=n) for i, n in enumerate(("拜松", "角峰"))],
            )
            econ = runner.request("rank", state)
            assert econ["phase"] == "econ" and math.isfinite(econ["value"])
            assert econ["ranked"] and all(math.isfinite(row["logit"]) for row in econ["ranked"])
            plan = runner.request("layout", dict(state, include_current=True, match_identical=True))
            assert {x["uid"] for x in plan["plan"]} == {1, 2, 3}
        if rt.carry_v2_status()["available"]:
            old = controller._get_brain("onnx", PREVIOUS, difficulty_mode=mode)
            assert old.runner is rt.carry_v2_runtime
            assert old.runner.request("rank", state) != econ
            assert controller._get_brain("onnx", CID, difficulty_mode=mode).runner is runner
    finally:
        runner.close()
        rt.carry_v2_runtime.close()
