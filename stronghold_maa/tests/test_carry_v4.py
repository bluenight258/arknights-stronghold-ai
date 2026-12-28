"""V4 exports must remain independent across strategies and play modes."""
import math
import os

import pytest

from agent import alphaark_runtime as rt
from agent.coop_support import default_coop_fallbacks_for_model
from agent.launch_preferences import launch_choices
from agent.model_catalog import RUNNERS
from agent.model_registry import CARRY_V4_PREFERRED, package_profiles
from agent.onnx_brain import ASSISTED, route_decision_mode

AMIYA = "alphaark_carry_v4_amiya"
BONUS = "alphaark_carry_v4_bonus"
CASES = [(AMIYA, "band_amiya", "band_takecare"), (BONUS, "band_bonus", "band_fund")]


@pytest.mark.parametrize("key,first,second", CASES)
def test_profile_and_own_preferences(key, first, second):
    assert set(CARRY_V4_PREFERRED) == set(rt.CARRY_V4_MANIFESTS) == {AMIYA, BONUS}
    assert RUNNERS[key] == rt.CARRY_V2_ENGINE_SHA256
    assert rt.carry_v4_runtimes[AMIYA] is not rt.carry_v4_runtimes[BONUS]
    assert package_profiles(key, "alphaark") == [{"id": key, "label": "选用"}]
    assert route_decision_mode("onnx", key, "model") == ASSISTED
    assert default_coop_fallbacks_for_model(key)[:2] == (first, second)
    saved = {"lastSoloModelId": key, "lastCoopModelId": AMIYA if key == BONUS else BONUS}
    assert launch_choices(saved) == saved


@pytest.mark.parametrize("key,first,second", CASES)
def test_missing_or_mixed_model_never_falls_back(key, first, second, tmp_path, monkeypatch):
    import web_ui

    root = tmp_path / "models" / key
    root.mkdir(parents=True)
    monkeypatch.setitem(rt.CARRY_V4_ROOTS, key, root)
    ctrl = web_ui.StrongholdWebController(root_dir=tmp_path)
    assert not ctrl._native_status(key)["available"]
    (root / "manifest.json").write_text('{"variant":"alphaark_carry_v23"}', encoding="utf8")
    assert not ctrl._native_status(key)["available"]
    assert key not in {m["id"] for m in ctrl.list_available_models()}
    assert key not in {m["id"] for m in ctrl.list_coop_models()}
    opts = dict(raw_brain="onnx", raw_focus="", play_mode="coop", game_mode="mode_multi_abyss")
    for bad in (key, key.upper(), key + ".onnx", "models/coop/" + key):
        assert ctrl._validate_alphaark_request(raw_model=bad, **opts)


@pytest.mark.skipif(os.name != "nt" or not all((d / "manifest.json").is_file() for d in rt.CARRY_V4_ROOTS.values()),
                    reason="需要两套 Windows x64 V4 权重")
@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
def test_independent_real_cpu_inference(tmp_path, mode):
    from agent.main import StrongholdAgentController
    import web_ui

    meta = web_ui.StrongholdWebController().get_meta()
    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    results = {}
    try:
        for key, first, second in CASES:
            assert meta["alphaark"][key + "_available"]
            for field in ("models", "coop_models"):
                entry, = [m for m in meta[field] if m["id"] == key]
                assert entry["alphaark"]["preferred_strategy_id"] == first
                assert entry["coop_fallback_ids"][:2] == [first, second]
            brain = ctrl._get_brain("onnx", key, difficulty_mode=mode)
            runner = rt.carry_v4_runtimes[key]
            assert brain._asset_root == rt.CARRY_V4_ROOTS[key]
            assert brain.runner is runner and brain.variant == key
            assert brain.env.strategy_id == first
            assert brain.predict_opening_strategy(["band_bonus", "band_amiya"])[0] == first
            assert brain.predict_opening_strategy(["band_weakness", second])[0] == second
            assert brain.predict_opening_strategy([first, second], preferred_ids=(second,))[0] == second
            brain.set_strategy(second)
            brain.reset_for_new_match()
            assert brain.env.strategy_id == first and brain.runner is runner
            tiles = runner.request("tiles", dict(map="m10", round=6, level=3))["tiles"]
            cells = [[c, r] for c, r, high in tiles if not high]
            board = [dict(uid=i+1, name=n, elite=False, cell=cells[i], dir="right", items=[])
                     for i, n in enumerate(("拜松", "拜松", "霜叶"))]
            for band in ("band_amiya", "band_bonus"):
                brain.set_strategy(band)
                assert brain.env.strategy_id == band and brain.runner is runner
                state = dict(round=6, level=3, money=15, hp=25, band=band, map="m10", tiles=tiles,
                             promo=False, locked=False, width=5, cap=6, bans=[], board=board, seed=1234,
                             bag=[], links=[], unknown_bench=[], bench=[], layers={"远见": 999, "维多利亚": 999},
                             shop=[dict(idx=i+1, kind="operator", name=n) for i, n in enumerate(("拜松", "角峰"))])
                rank = runner.request("rank", state)
                assert math.isfinite(rank["value"]) and rank["ranked"]
                results[key, band] = rank["value"]
                plan = runner.request("layout", dict(state, include_current=True, match_identical=True))
                assert {x["uid"] for x in plan["plan"]} == {1, 2, 3}
        for band in ("band_amiya", "band_bonus"):
            assert results[AMIYA, band] != results[BONUS, band]
    finally:
        for runner in rt.carry_v4_runtimes.values():
            runner.close()
