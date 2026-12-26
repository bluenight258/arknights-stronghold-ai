"""原版 AlphaArk 分离双网 999 层兜底 V2（alphaark_carry_v2）独立安装与真机推理验收测试。"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil

import pytest

from agent import alphaark_runtime as runtime


MAA_ROOT = Path(__file__).resolve().parents[1]
ROOT = runtime.CARRY_V2_ROOT
windows = pytest.mark.skipif(
    os.name != "nt"
    or platform.machine().lower() not in {"x86_64", "amd64"}
    or not (ROOT / "manifest.json").is_file(),
    reason="需要已打包的 Windows x64 alphaark_carry_v2 推理目录",
)


def test_zero_bare_ascii_tilde_in_carry_v2_files() -> None:
    targets = (
        MAA_ROOT / "scripts" / "sync_ark_carry_v2.py",
        MAA_ROOT / "agent" / "alphaark_runtime.py",
        MAA_ROOT / "agent" / "alphaark_policy.py",
        MAA_ROOT / "web_ui.py",
        MAA_ROOT / "ui" / "state.js",
        MAA_ROOT / "ui" / "console.js",
        MAA_ROOT / "ui" / "models.js",
        Path(__file__),
    )
    for fp in targets:
        text = fp.read_text(encoding="utf-8")
        assert "\x7e" not in text, f"{fp.name} 含非法裸半角波浪号"


@windows
def test_manifest_isolation_native_gelu_and_tamper_rejection(tmp_path, monkeypatch) -> None:
    st = runtime.carry_v2_status()
    assert st["available"] is True, f"alphaark_carry_v2 未就绪: {st}"
    assert st["variant"] == "alphaark_carry_v2"

    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    assert manifest["variant"] == "alphaark_carry_v2"
    assert manifest["api"] == 1
    assert manifest["sha256"]["alphaark_cpu.exe"] == runtime.CARRY_V2_ENGINE_SHA256
    assert manifest["sha256"]["econ-v0.3.2.json"] == runtime.WEIGHTS["econ-v0.3.2.json"]
    assert manifest["sha256"]["placement-scorer-v0.1.0.bin"] == runtime.WEIGHTS["placement-scorer-v0.1.0.bin"]
    # 确认是原版双网微调权重，区别于原版 alphaark 与 unified_metav3
    assert manifest["sha256"]["econ-v0.3.2"] != runtime.WEIGHTS["econ-v0.3.2"]
    assert manifest["sha256"]["placement-v0.2.0.genrs"] != runtime.WEIGHTS["placement-v0.2.0.genrs"]
    spec = json.loads((ROOT / "econ-v0.3.2.json").read_bytes())
    assert spec.get("act") is None, "原版双网 V2 应走原生 GELU（无 act=relu 字段）"
    assert (ROOT / "placement-v0.2.0.genrs").read_bytes()[:8] == b"SHGENRS4"

    # 篡改单文件后必须严格拒启，且不影响其他已安装模型
    isolated = tmp_path / "models" / "alphaark_carry_v2"
    shutil.copytree(ROOT, isolated)
    monkeypatch.setattr(runtime, "CARRY_V2_ROOT", isolated)
    runtime._check_carry_v2_install(force=True)
    (isolated / "econ-v0.3.2").write_bytes(b"corrupted")
    bad_st = runtime.carry_v2_status()
    assert bad_st["available"] is False
    assert "econ-v0.3.2" in bad_st["error"]
    if runtime.ROOT.exists():
        assert runtime.alphaark_status()["available"] is True
    if runtime.UNIFIED_METAV3_ROOT.exists():
        assert runtime.unified_metav3_status()["available"] is True


@windows
def test_real_native_gelu_999_layer_rank_layout_and_waiting_offer(tmp_path) -> None:
    from agent.alphaark_policy import CARRY_V2_ID, ID, UNIFIED_CARRY_ID
    from agent.main import StrongholdAgentController

    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    v2_brain = owner._get_brain("onnx", CARRY_V2_ID, difficulty_mode="mode_multi_abyss")
    orig_brain = owner._get_brain("onnx", ID, difficulty_mode="mode_multi_abyss")
    mv3_brain = owner._get_brain("onnx", UNIFIED_CARRY_ID, difficulty_mode="mode_multi_abyss")
    engine = v2_brain.runner
    try:
        assert engine is runtime.carry_v2_runtime
        assert "原版999层兜底V2" in v2_brain.active_engine_name
        tiles = engine.request("tiles", dict(map="m10", round=5, level=3))["tiles"]
        cells = [[c, r] for c, r, high in tiles if not high]
        board = [
            dict(uid=i + 1, name=n, elite=False, cell=cells[i], dir="right", items=[])
            for i, n in enumerate(("拜松", "拜松", "霜叶"))
        ]
        q = dict(
            round=6,
            level=3,
            money=15,
            hp=25,
            band="band_amiya",
            map="m10",
            tiles=tiles,
            promo=False,
            locked=False,
            width=5,
            cap=6,
            bans=[],
            board=board,
            seed=1234,
            bag=[],
            links=[],
            unknown_bench=[],
            bench=[dict(uid=4, slot=0, name="慕斯", elite=False, items=[])],
            shop=[dict(idx=i + 1, kind="operator", name=n) for i, n in enumerate(("拜松", "角峰"))],
        )

        def eval_layers(cnt: int):
            res = engine.request("rank", dict(q, layers=dict.fromkeys(("远见", "维多利亚", "炎", "哥伦比亚"), cnt)))
            assert res["phase"] == "econ"
            assert res["ranked"] and all(math.isfinite(row["logit"]) for row in res["ranked"])
            assert math.isfinite(res["value"])
            return res["value"], res["ranked"]

        # 1) 验证 999 层真实生效：突破 300 截断并在 999 饱和
        r300 = eval_layers(300)
        r301 = eval_layers(301)
        r998 = eval_layers(998)
        r999 = eval_layers(999)
        r1000 = eval_layers(1000)
        assert r300 != r301, "300 与 301 层输出一致，说明 999 层编码器未生效"
        assert r998 != r999, "998 与 999 层输出一致，说明饱和上限不足 999"
        assert r999 == r1000, "999 与 1000 层应严格饱和一致"

        # 2) 验证输出独立于原版 alphaark 与 MetaV3 兜底版
        q999 = dict(q, layers=dict.fromkeys(("远见", "维多利亚", "炎", "哥伦比亚"), 450))
        v2_res = engine.request("rank", q999)
        orig_res = orig_brain.runner.request("rank", q999)
        mv3_res = mv3_brain.runner.request("rank", q999)
        assert v2_res != orig_res
        assert v2_res != mv3_res

        # 3) 验证低换位摆位推理与 waiting_offer=True 兼容
        lay = engine.request(
            "layout",
            dict(
                q999,
                move_penalty=0.05,
                turn_penalty=0.04,
                cycle_penalty=0.03,
                include_current=True,
                match_identical=True,
                incremental_field=True,
            ),
        )
        assert {a["uid"] for a in lay["plan"]} == {1, 2, 3}
        full_bench = [
            dict(uid=10 + slot_i, slot=slot_i, name="慕斯", elite=False, items=[])
            for slot_i in range(10)
        ]
        wait_req = dict(
            q999,
            promo=False,
            waiting_offer=True,
            width=3,
            bench=full_bench,
            shop=[
                dict(idx=0, kind="operator", name="拜松"),
                dict(idx=1, kind="operator", name="角峰"),
                dict(idx=2, kind="operator", name="霜叶"),
            ],
        )
        wait_res = engine.request("rank", wait_req)
        assert wait_res["phase"] == "econ"
        wait_kinds = {row["kind"] for row in wait_res["ranked"]}
        assert "sell" in wait_kinds
        assert not ({"buy", "refresh", "level", "freeze"} & wait_kinds)
    finally:
        engine.close()
        orig_brain.runner.close()
        mv3_brain.runner.close()


@windows
def test_web_ui_exposes_validates_and_routes_alphaark_carry_v2() -> None:
    import web_ui
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS, default_coop_fallbacks_for_model
    from agent.launch_preferences import launch_choices
    from agent.onnx_brain import ASSISTED, route_decision_mode

    ctrl = web_ui.StrongholdWebController(root_dir=MAA_ROOT)
    meta = ctrl.get_meta()
    cid = web_ui.ALPHAARK_CARRY_V2_ID

    assert cid in UNIVERSAL_ALPHAARK_IDS
    assert meta["alphaark"]["alphaark_carry_v2_available"] is True
    assert meta["alphaark"]["alphaark_carry_v2_error"] == ""
    assert default_coop_fallbacks_for_model(cid)[0] == "band_bonus"
    assert meta["default_coop_fallbacks"][cid][0] == "band_bonus"
    assert route_decision_mode("onnx", cid, "model") == ASSISTED
    saved = {"lastSoloModelId": cid, "lastCoopModelId": cid}
    assert launch_choices(saved) == saved

    for key, mode, level in (("models", "solo", "mode_single_20"), ("coop_models", "coop", "mode_multi_abyss")):
        ids = [m["id"] for m in meta[key]]
        assert cid in ids
        entry = next(m for m in meta[key] if m["id"] == cid)
        assert entry["display_name"] == web_ui.ALPHAARK_CARRY_V2_DISPLAY_NAME
        assert entry["alphaark"]["variant"] == cid
        opts = dict(raw_brain="onnx", raw_focus="", play_mode=mode, game_mode=level)
        assert ctrl._validate_alphaark_request(raw_model=cid, **opts) is None
        for bad in (cid.upper(), cid + ".onnx", "models/coop/" + cid):
            err = ctrl._validate_alphaark_request(raw_model=bad, **opts)
            assert err is not None and cid in err
