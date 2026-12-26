"""Manual MetaV3 selection. A band selection must never change the model."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil

import pytest

from agent import alphaark_runtime as runtime
from scripts import sync_unified_carry_v61 as sync


ROOT = runtime.UNIFIED_METAV3_ROOT
PROFILE = "carry_v61"
STRATEGIES = ("band_bonus", "band_amiya")


@pytest.mark.parametrize("op", ["rank", "layout", "card", "catalog", "status"])
def test_band_does_not_change_the_selected_runtime(monkeypatch, op):
    monkeypatch.setattr(runtime.AlphaArkRuntime, "_start", lambda self: None)
    monkeypatch.setattr(runtime.AlphaArkRuntime, "_exchange", lambda self, msg: (self._root, msg))
    for band in ("band_bonus", "band_amiya", "band_smith", "band_other", "", None):
        for runner, folder in ((runtime.unified_metav3_runtime, ROOT),
                               (runtime.unified_carry_runtime, ROOT / PROFILE)):
            state = {"band": band, "round": 6}
            assert runner.request(op, state) == (folder, {**state, "op": op})
            assert "op" not in state


@pytest.mark.parametrize("band", STRATEGIES)
def test_future_different_export_requires_separate_verification(monkeypatch, tmp_path, band):
    data = b"verified-mock"
    monkeypatch.setattr(sync, "WEIGHTS", {"econ-v0.3.2": ("best_unified.econrs", hashlib.sha256(data).hexdigest())})
    for name in sync.EXPORTS.values():
        (tmp_path / name).mkdir()
        (tmp_path / name / "best_unified.econrs").write_bytes(data)
    assert sync._verified_exports(tmp_path)["econ-v0.3.2"].read_bytes() == data
    (tmp_path / sync.EXPORTS[band] / "best_unified.econrs").write_bytes(b"new-specialization")
    with pytest.raises(ValueError, match=band):
        sync._verified_exports(tmp_path)


@pytest.mark.skipif(not (ROOT / PROFILE).is_dir(), reason="optional Carry export is not installed")
def test_two_distinct_bands_require_their_verified_it24_weights_and_matching_engine():
    meta = json.loads((ROOT / "manifest.json").read_bytes())
    assert meta["profiles"] == dict.fromkeys(STRATEGIES, PROFILE)
    runtime._check_carry_v61(meta)
    for filename, (_, expected) in sync.WEIGHTS.items():
        assert runtime._CARRY_V61_WEIGHTS[filename] == expected
        assert hashlib.sha256((ROOT / PROFILE / filename).read_bytes()).hexdigest() == expected
    for key in ["alphaark_cpu.exe", "econ-v0.3.2", "placement-v0.2.0.genrs", "placement-scorer-v0.1.0.bin"]:
        hashes = dict(meta["sha256"], **{PROFILE + "/" + key: "0" * 64})
        with pytest.raises(runtime.AlphaArkError):
            runtime._check_carry_v61(dict(meta, sha256=hashes))
    with pytest.raises(runtime.AlphaArkError):
        runtime._check_carry_v61(dict(meta, profiles={"band_bonus": PROFILE}))


windows = pytest.mark.skipif(
    os.name != "nt" or platform.machine().lower() not in {"x86_64", "amd64"} or not (ROOT / PROFILE).is_dir(),
    reason="requires packaged Windows x64 Carry engine",
)


@windows
def test_corrupted_native_carry_file_is_rejected(tmp_path, monkeypatch):
    isolated = tmp_path / "models" / "unified_metav3"
    shutil.copytree(ROOT, isolated)
    monkeypatch.setattr(runtime, "UNIFIED_METAV3_ROOT", isolated)
    runtime._check_unified_metav3_install(force=True)
    damaged = isolated / PROFILE / "econ-v0.3.2"
    damaged.write_bytes(b"bad data")
    assert runtime.unified_metav3_status()["available"]
    assert not runtime.unified_metav3_status(carry=True)["available"]
    with pytest.raises(runtime.AlphaArkError, match="carry_v61/econ"):
        runtime._check_unified_metav3_install(force=True)


@windows
def test_real_native_runners_keep_their_selected_weights_when_band_changes(tmp_path):
    from agent.main import StrongholdAgentController
    from agent.alphaark_policy import UNIFIED_METAV3_ID, UNIFIED_CARRY_ID
    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    def model(model_id):
        return owner._get_brain("onnx", model_id, difficulty_mode="mode_multi_abyss")

    hi, fallback = model(UNIFIED_METAV3_ID), model(UNIFIED_CARRY_ID)
    engine, generic = fallback.runner, hi.runner
    try:
        assert model(UNIFIED_METAV3_ID) is hi and hi is not fallback
        assert engine is runtime.unified_carry_runtime
        assert generic is runtime.unified_metav3_runtime
        assert "血狼版" in hi.active_engine_name and "兜底版" in fallback.active_engine_name
        assert engine.request("catalog") == generic.request("catalog")
        tiles = engine.request("tiles", dict(map="m10", round=5, level=3))["tiles"]
        cells = [[c, r] for c, r, high in tiles if not high]
        board = [dict(uid=i+1, name=n, elite=False, cell=cells[i], dir="right", items=[])
                 for i, n in enumerate(("拜松", "拜松", "霜叶"))]
        q = dict(round=6, level=3, money=15, hp=25, map="m10", tiles=tiles, promo=False, locked=False,
                 width=5, cap=6, bans=[], board=board, seed=1234, bag=[], links=[], unknown_bench=[],
                 bench=[dict(uid=4, slot=0, name="慕斯", elite=False, items=[])],
                 shop=[dict(idx=i+1, kind="operator", name=n) for i, n in enumerate(("拜松", "角峰"))],
                 layers=dict.fromkeys(("远见", "维多利亚", "炎", "哥伦比亚"), 999))
        for band in ("band_bonus", "band_amiya", "band_smith", "band_bonus"):
            current = dict(q, band=band)
            result = engine.request("rank", current)
            primary = generic.request("rank", current)
            hi.set_strategy(band)
            fallback.set_strategy(band)
            assert engine is fallback.runner and hi.runner is generic
            assert result != primary
            assert result == engine.request("rank", dict(current, layers=dict.fromkeys(q["layers"], 1200)))
            assert {a["uid"] for a in engine.request("layout", current)["plan"]} == {1, 2, 3}
    finally:
        engine.close()
        generic.close()


@windows
def test_model_selection_is_offered_saved_and_validated_for_solo_and_coop(tmp_path):
    import web_ui
    from agent.launch_preferences import launch_choices
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS, default_coop_fallbacks_for_model
    from agent.onnx_brain import route_decision_mode
    from agent.alphaark_policy import UNIFIED_METAV3_ID, UNIFIED_CARRY_ID
    ctrl = web_ui.StrongholdWebController(root_dir=ROOT.parents[1])
    meta = ctrl.get_meta()
    upper, carry = UNIFIED_METAV3_ID, UNIFIED_CARRY_ID
    saved = {"lastSoloModelId": upper, "lastCoopModelId": carry}
    assert launch_choices(saved) == saved
    for key, mode, level in (("models", "solo", "mode_single_20"), ("coop_models", "coop", "mode_multi_abyss")):
        entries = [x for x in meta[key] if x["id"] in {upper, carry}]
        assert [x["id"] for x in entries] == [upper, carry]
        assert "血狼版" in entries[0]["display_name"]
        assert "兜底版" in entries[1]["display_name"]
        for entry in entries:
            identifier = entry["id"]
            assert identifier in UNIVERSAL_ALPHAARK_IDS
            assert entry["alphaark"]["variant"] == identifier
            assert meta["alphaark"][identifier + "_available"]
            assert default_coop_fallbacks_for_model(identifier)[0] == "band_bonus"
            assert route_decision_mode("onnx", identifier, "model") == route_decision_mode("onnx", upper, "model")
            opts = dict(raw_brain="onnx", raw_focus="", play_mode=mode, game_mode=level)
            assert not ctrl._validate_alphaark_request(raw_model=identifier, **opts)
            for bad in (identifier.upper(), identifier + ".onnx", "models/coop/" + identifier):
                assert ctrl._validate_alphaark_request(raw_model=bad, **opts)
