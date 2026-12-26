from __future__ import annotations

import json
import math
import os
import platform
from pathlib import Path
import sys

import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent.alphaark_policy import (  # noqa: E402
    AlphaArkBrain,
    UNIFIED_METAV3_ID,
    UNIFIED_METAV3_LABEL,
)
from agent.alphaark_runtime import (  # noqa: E402
    ROOT as ORIG_ROOT,
    STABLE_ROOT,
    UNIFIED_METAV3_ROOT,
    unified_metav3_runtime,
    unified_metav3_status,
)
from agent.coop_support import (  # noqa: E402
    UNIVERSAL_ALPHAARK_IDS,
    default_coop_fallbacks_for_model,
)
from agent.onnx_brain import ASSISTED, route_decision_mode  # noqa: E402
import web_ui  # noqa: E402


def test_zero_bare_ascii_tilde_in_unified_metav3_files() -> None:
    targets = [
        MAA_ROOT / "scripts" / "build_unified_metav3.py",
        MAA_ROOT / "agent" / "alphaark_runtime.py",
        MAA_ROOT / "agent" / "alphaark_policy.py",
        MAA_ROOT / "agent" / "coop_support.py",
        MAA_ROOT / "web_ui.py",
        MAA_ROOT / "ui" / "state.js",
        MAA_ROOT / "ui" / "models.js",
    ]
    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        assert "\x7e" not in txt, f"{fp} 含有裸半角波浪号"


windows_model = pytest.mark.skipif(
    os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}
    or not UNIFIED_METAV3_ROOT.exists(),
    reason="需要发行包中的 Windows x64 MetaV3 模型",
)


@pytest.mark.parametrize("carry", [False, True])
def test_missing_metav3_is_unavailable(tmp_path, monkeypatch, carry):
    from agent import alphaark_runtime

    monkeypatch.setattr(alphaark_runtime, "UNIFIED_METAV3_ROOT", tmp_path / "missing-metav3")
    status = unified_metav3_status(carry=carry)
    assert status["available"] is False
    assert status["error"]


@windows_model
def test_unified_metav3_install_and_isolation() -> None:
    st = unified_metav3_status()
    assert st["available"] is True, f"unified_metav3 未就绪: {st}"
    assert st["variant"] == "unified_metav3"

    manifest = json.loads((UNIFIED_METAV3_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["variant"] == "unified_metav3"
    assert manifest["arch"] == "UnifiedBrain-3.19M-MetaEvolverV3"

    spec = json.loads((UNIFIED_METAV3_ROOT / "econ-v0.3.2.json").read_text(encoding="utf-8"))
    assert spec["kind"] == "attn"
    assert spec["d"] == 192
    assert spec["layers"] == 4
    assert spec["heads"] == 6
    assert spec["ffn"] == 768
    assert spec["act"] == "relu"

    # 确认原版与低换位目录未被触碰（经济网络仍为 d=128 原版权重）
    if ORIG_ROOT.exists():
        orig_spec = json.loads((ORIG_ROOT / "econ-v0.3.2.json").read_text(encoding="utf-8"))
        assert orig_spec["d"] == 128
    if (STABLE_ROOT / "econ-v0.3.2.json").is_file():
        st_spec = json.loads((STABLE_ROOT / "econ-v0.3.2.json").read_text(encoding="utf-8"))
        assert st_spec["d"] == 128


@windows_model
def test_unified_metav3_live_engine_rank_layout_and_link_unlocked() -> None:
    assert "unified_metav3" in UNIVERSAL_ALPHAARK_IDS
    assert default_coop_fallbacks_for_model("unified_metav3")[0] == "band_bonus"
    assert route_decision_mode("onnx", "unified_metav3", "model") == ASSISTED

    brain = AlphaArkBrain(
        data_dir=MAA_ROOT / "data",
        variant=UNIFIED_METAV3_ID,
        difficulty_mode="mode_multi_abyss",
    )
    assert brain.variant == UNIFIED_METAV3_ID
    assert brain.active_engine_name == UNIFIED_METAV3_LABEL
    assert len(brain.ops) > 100
    assert len(brain.gear) > 50

    tiles_resp = unified_metav3_runtime.request("tiles", {"map": "m10", "round": 5, "level": 3})
    tiles = tiles_resp["tiles"]
    assert len(tiles) >= 10
    melee_cells = [[c, r] for c, r, is_high in tiles if not is_high]
    assert len(melee_cells) >= 3

    base_state = {
        "round": 6,
        "level": 3,
        "money": 15,
        "hp": 25,
        "band": "band_bonus",
        "map": "m10",
        "tiles": tiles,
        "promo": False,
        "locked": False,
        "width": 5,
        "cap": 6,
        "bans": [],
        "bonds": {},
        "board": [
            {"uid": 1, "name": "拜松", "elite": False, "cell": melee_cells[0], "dir": "right", "items": []},
            {"uid": 2, "name": "拜松", "elite": False, "cell": melee_cells[1], "dir": "right", "items": []},
            {"uid": 3, "name": "霜叶", "elite": False, "cell": melee_cells[2], "dir": "right", "items": []},
        ],
        "bench": [
            {"uid": 4, "slot": 0, "name": "慕斯", "elite": False, "items": []},
        ],
        "bag": [],
        "shop": [
            {"idx": 0, "kind": "operator", "name": "拜松"},
            {"idx": 1, "kind": "operator", "name": "角峰"},
        ],
        "links": [],
        "unknown_bench": [],
    }
    rank_res = unified_metav3_runtime.request("rank", base_state)
    assert rank_res["phase"] == "econ"
    assert math.isfinite(float(rank_res["value"]))
    assert len(rank_res["ranked"]) >= 3
    for row in rank_res["ranked"]:
        assert math.isfinite(float(row["logit"]))

    layout_req = {
        **base_state,
        "move_penalty": 0.05,
        "turn_penalty": 0.04,
        "cycle_penalty": 0.03,
        "include_current": True,
        "match_identical": True,
        "incremental_field": True,
    }
    lay_res = unified_metav3_runtime.request("layout", layout_req)
    assert len(lay_res["plan"]) == 3
    assert "candidates" in lay_res and len(lay_res["candidates"]) >= 1
    assert "moves" in lay_res

    # 验证满整备区 (10/10) + 免费晋升等待腾位 (waiting_offer=True) 时：SH_OFFER_LOCK=1 锁死商店且生成整备卖人候选
    full_bench = [
        {"uid": 10 + slot_i, "slot": slot_i, "name": "慕斯", "elite": False, "items": []}
        for slot_i in range(10)
    ]
    waiting_req = {
        **base_state,
        "promo": False,
        "waiting_offer": True,
        "width": 3,
        "bench": full_bench,
        "shop": [
            {"idx": 0, "kind": "operator", "name": "拜松"},
            {"idx": 1, "kind": "operator", "name": "角峰"},
            {"idx": 2, "kind": "operator", "name": "霜叶"},
        ],
    }
    wait_res = unified_metav3_runtime.request("rank", waiting_req)
    assert wait_res["phase"] == "econ"
    kinds = {row["kind"] for row in wait_res["ranked"]}
    assert "sell" in kinds
    assert not ({"buy", "refresh", "level", "freeze"} & kinds)


@windows_model
def test_web_ui_exposes_and_validates_unified_metav3() -> None:
    wctrl = web_ui.StrongholdWebController(root_dir=MAA_ROOT)
    meta = wctrl.get_meta()
    assert meta["alphaark"]["unified_metav3_available"] is True
    assert meta["alphaark"]["unified_metav3_error"] == ""
    solo_ids = [m["id"] for m in meta["models"]]
    coop_ids = [m["id"] for m in meta["coop_models"]]
    assert "unified_metav3" in solo_ids
    assert "unified_metav3" in coop_ids
    assert meta["default_coop_fallbacks"]["unified_metav3"][0] == "band_bonus"

    assert (
        wctrl._validate_alphaark_request(
            raw_brain="onnx",
            raw_model="unified_metav3",
            raw_focus="",
            play_mode="coop",
            game_mode="mode_multi_abyss",
        )
        is None
    )
    assert (
        wctrl._validate_alphaark_request(
            raw_brain="onnx",
            raw_model="unified_metav3",
            raw_focus="",
            play_mode="solo",
            game_mode="mode_single_20",
        )
        is None
    )
    bad_suffix = wctrl._validate_alphaark_request(
        raw_brain="onnx",
        raw_model="unified_metav3.onnx",
        raw_focus="",
        play_mode="coop",
    )
    assert bad_suffix is not None and "unified_metav3" in bad_suffix
