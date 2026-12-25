"""专项回归测试：覆盖 fix-main-flow 全部 23 项主控/流程/回合 Bug 及 CTRL-2 attach 合并。"""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_controller_sync import _CallbackController
from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint
from agent.main import (
    BOARD_VERIFY_MODE_HIGH_RISK,
    FORBIDDEN_AUTO_EQUIPS,
    StrongholdAgentController,
    _BoardDeployment,
    _ShopPurchase,
    _resolve_action_param,
)
from agent.onnx_brain import (
    ACT_BUY_START,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_REFRESH,
    ACT_SELL_START,
)
from agent.vision import (
    BoardScan,
    DetailPanelReading,
    LiveScreenState,
    RewardDecisionReading,
    RewardOptionReading,
    ShopSlotReading,
    StrategyCandidateReading,
)
from env import EquipInst, UnitInst


CFG = dict(
    brain="rule",
    model_path="rule:auto",
    strategy_id="band_amiya",
    map_id="m04",
    dry_run=False,
    auto_ready=True,
    max_actions_per_round=4,
    prefer_hotkeys=False,
)


def make_screen(**changes):
    fields = dict(
        width=1280,
        height=720,
        is_rest_phase=True,
        is_ready=False,
        is_battle=False,
        shop_expanded=True,
        round_num=5,
        money=7,
        level=3,
        remaining_deploy=5,
        raw_ready="准备就绪",
        shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", bought=False, price=2)},
    )
    return LiveScreenState(**{**fields, **changes})


@pytest.fixture
def env_ctrl(tmp_path, monkeypatch):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "force_continue": False,
        "auto_equip": True,
        "click_inspect_uncertain": True,
    })
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *args: None)
    monkeypatch.setattr(ctrl, "_save_ai_memory_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(ctrl, "_save_live_preview", lambda *a, **kw: None)
    for method, result in {
        "detect_occupied_bench_slots": [],
        "detect_occupied_equip_slots": [],
        "recognize_board_map": ("m04", 0.1, 10.0),
        "is_shop_expanded": True,
        "is_sell_overlay_visible": False,
        "has_detail_panel": False,
        "has_facing_prompt": False,
        "read_ready_confirm_dialog": None,
        "read_equip_replace_cancel": None,
        "read_facing_cancel": None,
        "is_hand_full": False,
        "read_active_strategy_portrait": (None, 0, 0),
    }.items():
        monkeypatch.setattr(ctrl.vision, method, Mock(return_value=result))
    ctrl.vision.read_state = Mock(return_value=make_screen())
    brain = ctrl._get_brain("rule", "rule:auto")
    device = _CallbackController(np.zeros((720, 1280, 3), np.uint8))
    return ctrl, brain, device


# ── 1. FLOW-1 ───────────────────────────────────────────────────────────────

def test_flow1_hard_pause_ignores_force_continue_and_solo_ocr_defers_strategy_commit(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True})

    # 1a) _verify_locked_runtime_cfg conflict triggers hard pause even under force_continue=True
    ctrl.configure_runtime_lock(
        model_path="models/custom_locked.onnx",
        play_mode="coop",
        brain_mode="onnx",
        strategy_id="band_bonus",
        lock_strategy=True,
    )
    res_lock = ctrl.execute_rest_turn(
        None,
        device,
        {"brain": "onnx", "model_path": "models/best.onnx", "play_mode": "solo", "dry_run": False},
    )
    assert ctrl.read_manual_control()["paused"] is True
    assert "参数锁定保护" in str(res_lock.get("reason") or "")

    # 1b) lock_strategy missing in execute_pick_strategy triggers hard pause even under force_continue=True
    ctrl._locked_runtime_cfg = None
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
    other_cand = StrategyCandidateReading(
        strategy_id="band_amiya",
        name="特勤后勤",
        initiator="阿米娅",
        initial_hp=25,
        tap_point=(400, 300),
        score=0.95,
        source="portrait",
    )
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [other_cand], (1080, 620)))
    ctrl.vision.scan_strategy_grid_portraits = Mock(return_value=[other_cand])
    ctrl.vision.read_strategy_detail_panel = Mock(return_value=("band_amiya", (1080, 620), True))
    ctrl.execute_pick_strategy(
        None,
        device,
        {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_bonus", "lock_strategy": True},
    )
    assert ctrl.read_manual_control()["paused"] is True

    # 1c) restrict_coop candidates exhausted triggers hard pause even under force_continue=True
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
    ctrl._unavailable_strategies = {"band_bonus"}
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [other_cand], (1080, 620)))
    ctrl.vision.scan_strategy_grid_portraits = Mock(return_value=[other_cand])
    ctrl.execute_pick_strategy(
        None,
        device,
        {
            "brain": "rule",
            "model_path": "rule:auto",
            "play_mode": "coop",
            "strategy_fallbacks": ["band_bonus"],
        },
    )
    assert ctrl.read_manual_control()["paused"] is True

    # 1d) Solo OCR strategy pick does NOT commit match_strategy_id or brain.set_strategy before detail check passes
    ctrl._unavailable_strategies.clear()
    ctrl.match_strategy_id = None
    ctrl._strategy_attempts = 0
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
    ocr_cand = StrategyCandidateReading(
        strategy_id="band_bonus",
        name="精打细算",
        initiator="可露希尔",
        initial_hp=25,
        tap_point=(400, 300),
        score=0.95,
        source="ocr",
    )
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [ocr_cand], (1080, 620)))
    # Detail check reports mismatch -> must hard pause and NOT mutate match_strategy_id / brain.set_strategy
    ctrl.vision.read_strategy_detail_panel = Mock(return_value=("band_amiya", (1080, 620), True))
    set_strat_spy = Mock(wraps=brain.set_strategy)
    brain.set_strategy = set_strat_spy
    ctrl.execute_pick_strategy(
        None,
        device,
        {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_bonus", "lock_strategy": True},
    )
    assert ctrl.read_manual_control()["paused"] is True
    assert ctrl.match_strategy_id is None
    set_strat_spy.assert_not_called()

    # Now detail check matches -> writes match_strategy_id & calls brain.set_strategy
    ctrl._strategy_attempts = 0
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
    ctrl.vision.read_strategy_detail_panel = Mock(return_value=("band_bonus", (1080, 620), True))
    res_ok = ctrl.execute_pick_strategy(
        None,
        device,
        {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_bonus", "lock_strategy": True},
    )
    assert res_ok["picked"] == "band_bonus"
    assert ctrl.match_strategy_id == "band_bonus"
    set_strat_spy.assert_called_with("band_bonus")

    # 1e) Solo OCR lock_strategy + force_continue=True with target missing from cands -> hard pause, no click
    device.clicks.clear()
    ctrl.match_strategy_id = None
    ctrl._match_strategy_committed = False
    ctrl._strategy_attempts = 0
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
    other_ocr = StrategyCandidateReading(
        strategy_id="band_amiya",
        name="特勤后勤",
        initiator="阿米娅",
        initial_hp=25,
        tap_point=(400, 300),
        score=0.95,
        source="ocr",
    )
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [other_ocr], (1080, 620)))
    ctrl.execute_pick_strategy(
        None,
        device,
        {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_bonus", "lock_strategy": True},
    )
    assert ctrl.read_manual_control()["paused"] is True
    assert device.clicks == []

    # 1f) model_only + lock_strategy + force_continue=True with empty solo OCR cands -> hard pause
    brain.model_only = True
    try:
        ctrl._strategy_attempts = 0
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
        ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [], (1080, 620)))
        ctrl.execute_pick_strategy(
            None,
            device,
            {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_bonus", "lock_strategy": True},
        )
        assert ctrl.read_manual_control()["paused"] is True

        # 1g) model_only + restrict_coop + force_continue=True with empty coop OCR cands -> hard pause
        ctrl._strategy_attempts = 0
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True, "paused": False})
        ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [], (1080, 620)))
        ctrl.execute_pick_strategy(
            None,
            device,
            {
                "brain": "rule",
                "model_path": "rule:auto",
                "play_mode": "coop",
                "strategy_fallbacks": ["band_bonus"],
            },
        )
        assert ctrl.read_manual_control()["paused"] is True
    finally:
        brain.model_only = False


# ── 2. FLOW-2 ───────────────────────────────────────────────────────────────

def test_flow2_stronghold_json_flow_data_sync_precedes_execute_rest_turn():
    pipeline_path = (
        Path(__file__).resolve().parents[1] / "resource" / "base" / "pipeline" / "stronghold.json"
    )
    data = json.loads(pipeline_path.read_text(encoding="utf-8"))
    next_nodes = data["Stronghold_AutoPlay"]["next"]
    assert "Stronghold_FlowDataSync" in next_nodes
    assert "Stronghold_ExecuteRestTurn" in next_nodes
    assert next_nodes.index("Stronghold_FlowDataSync") < next_nodes.index("Stronghold_ExecuteRestTurn")


# ── 3. FLOW-3 + V834-2 ──────────────────────────────────────────────────────

def test_flow3_v834_2_reset_match_state_and_pick_strategy_not_blocked_by_spectator(env_ctrl):
    ctrl, _, device = env_ctrl
    pf_state = SimpleNamespace(is_spectating=True)
    bridge = SimpleNamespace(
        pf=SimpleNamespace(state=pf_state),
        reset_for_new_match=Mock(),
    )
    ctrl._packet_bridge = bridge
    ctrl._node_ui_wait = (5, 123.0)
    ctrl._packet_shop_expand_cache = (object(), 1.0, 1.0, True)
    ctrl._initial_snapshot_map = ("m04", 5)

    ctrl.reset_match_state()
    bridge.reset_for_new_match.assert_called_once()
    assert pf_state.is_spectating is False
    assert ctrl._node_ui_wait is None
    assert ctrl._packet_shop_expand_cache is None
    assert ctrl._initial_snapshot_map is None

    # Even if bridge.is_spectating is still True before strategy pick, pre-match pick uses _check_control_input
    ctrl._packet_bridge = SimpleNamespace(is_spectating=True, pf=SimpleNamespace(state=SimpleNamespace(is_spectating=True)))
    cand = StrategyCandidateReading(
        strategy_id="band_amiya",
        name="特勤后勤",
        initiator="阿米娅",
        initial_hp=25,
        tap_point=(420, 310),
        score=0.95,
        source="portrait",
    )
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [cand], (1080, 620)))
    ctrl.vision.read_strategy_detail_panel = Mock(return_value=("band_amiya", (1080, 620), True))
    res = ctrl.execute_pick_strategy(None, device, {"brain": "rule", "model_path": "rule:auto"})
    assert res["confirmed"] is True
    assert res["picked"] == "band_amiya"
    assert len(device.clicks) >= 2


# ── 4. FLOW-4 ───────────────────────────────────────────────────────────────

def test_flow4_portrait_rollback_miss_never_clicks_stale_tap_or_blacklists_permanently(env_ctrl, monkeypatch):
    ctrl, _, device = env_ctrl
    from agent.vision import ShopChangeDetector

    monkeypatch.setattr(ShopChangeDetector, "wait_for_stability", staticmethod(lambda fn, **kw: fn()))

    page0_cand = StrategyCandidateReading(
        strategy_id="band_amiya",
        name="特勤后勤",
        initiator="阿米娅",
        initial_hp=25,
        tap_point=(111, 222),
        score=0.95,
        source="portrait",
    )
    page1_cand = StrategyCandidateReading(
        strategy_id="band_pith",
        name="突击战术",
        initiator="Pith",
        initial_hp=25,
        tap_point=(888, 333),
        score=0.95,
        source="portrait",
    )

    # 4a) Rule mode: scans page 0 (amiya), scrolls down to page 1 (pith), fails to scroll back to page 0.
    # Must NEVER click stale (111, 222) and must fall back to visible (888, 333).
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, [page0_cand], None))
    ctrl.vision.scan_strategy_grid_portraits = Mock(return_value=[page1_cand])
    ctrl.vision.read_strategy_detail_panel = Mock(return_value=("band_pith", (1080, 620), True))
    res_rule = ctrl.execute_pick_strategy(
        None,
        device,
        {"brain": "rule", "model_path": "rule:auto"},
    )
    assert res_rule["picked"] == "band_pith"
    assert (111, 222) not in device.clicks
    assert (888, 333) in device.clicks

    # 4b) restrict_coop: page 0 has band_amiya (priority #2) & scrolls looking for #1 band_bonus;
    # lands on page 1 (band_pith, priority #3), fails rollback to page 0 for band_amiya ->
    # must NOT permanently pollute _unavailable_strategies with band_amiya, and picks page 1 band_pith!
    device.clicks.clear()
    ctrl._unavailable_strategies.clear()
    ctrl.match_strategy_id = None
    ctrl._match_strategy_committed = False
    ctrl.vision.read_strategy_countdown_sec = Mock(return_value=30)
    ctrl.vision.read_strategy_pick_screen = Mock(side_effect=[
        (True, [page0_cand], None),  # initial read (page 0: band_amiya)
        (True, [page1_cand], None),  # recheck_turn in preselected detail for band_amiya
        (False, [], None),           # verify_img after confirming page1_cand
    ])
    ctrl.vision.scan_strategy_grid_portraits = Mock(return_value=[page1_cand])
    ctrl.vision.read_strategy_detail_panel = Mock(side_effect=[
        (None, None, False),              # preselected detail miss for band_amiya
        ("band_pith", (1080, 620), True), # click page1_cand succeeds
    ])
    res_coop = ctrl.execute_pick_strategy(
        None,
        device,
        {
            "brain": "rule",
            "model_path": "rule:auto",
            "play_mode": "coop",
            "strategy_fallbacks": ["band_bonus", "band_amiya", "band_pith"],
        },
    )
    assert res_coop["picked"] == "band_pith"
    assert "band_amiya" not in ctrl._unavailable_strategies
    assert (111, 222) not in device.clicks
    assert (888, 333) in device.clicks

    # 4c) Tight coop countdown (budget exhausted during rollback): falls back to cur_page_cands immediately
    device.clicks.clear()
    ctrl._unavailable_strategies.clear()
    ctrl.match_strategy_id = None
    ctrl._match_strategy_committed = False
    # First scroll down to page 1 (band_pith) with cd_sec=4; then simulate clock advancing past budget before rollback
    mono_vals = iter([100.0, 100.2, 100.4, 100.6, 102.0, 102.5, 103.0, 103.5])
    monkeypatch.setattr("agent.main.time.monotonic", lambda: next(mono_vals, 103.5))
    ctrl.vision.read_strategy_countdown_sec = Mock(return_value=4)
    ctrl.vision.read_strategy_pick_screen = Mock(side_effect=[
        (True, [page0_cand], None),  # page 0: band_amiya
        (True, [page1_cand], None),  # preselected detail recheck
        (False, [], None),           # verify after confirm
    ])
    ctrl.vision.scan_strategy_grid_portraits = Mock(return_value=[page1_cand])
    ctrl.vision.read_strategy_detail_panel = Mock(side_effect=[
        (None, None, False),
        ("band_pith", (1080, 620), True),
    ])
    res_tight = ctrl.execute_pick_strategy(
        None,
        device,
        {
            "brain": "rule",
            "model_path": "rule:auto",
            "play_mode": "coop",
            "strategy_fallbacks": ["band_bonus", "band_amiya", "band_pith"],
        },
    )
    assert res_tight["picked"] == "band_pith"
    assert (111, 222) not in device.clicks
    assert (888, 333) in device.clicks


# ── 5. FLOW-5 ───────────────────────────────────────────────────────────────

def test_flow5_coop_reward_uses_spatial_and_label_not_volatile_col_idx(env_ctrl):
    ctrl, _, device = env_ctrl
    card_a = RewardOptionReading(
        col_idx=0,
        label="维式重锤",
        tap_point=(300, 360),
        score=90.0,
        available=True,
        bbox=(220, 260, 380, 460),
    )
    card_b_initial = RewardOptionReading(
        col_idx=1,
        label="坚守盾牌",
        tap_point=(640, 360),
        score=70.0,
        available=True,
        bbox=(560, 260, 720, 460),
    )
    # After clicking card_a, teammate grabbed card_a; card_b shifts to col_idx=0!
    card_b_shifted = RewardOptionReading(
        col_idx=0,
        label="坚守盾牌",
        tap_point=(645, 358),
        score=70.0,
        available=True,
        bbox=(565, 258, 725, 458),
    )
    r_initial = RewardDecisionReading(
        kind="equipment",
        title="装备补给",
        options=[card_a, card_b_initial],
        confirm_point=None,
        confirm_lit=False,
        layout="coop_2x3",
    )
    r_after_a = RewardDecisionReading(
        kind="equipment",
        title="装备补给",
        options=[card_b_shifted],
        confirm_point=None,
        confirm_lit=False,
        layout="coop_2x3",
    )
    r_after_b = RewardDecisionReading(
        kind="equipment",
        title="装备补给",
        options=[card_b_shifted],
        confirm_point=None,
        confirm_lit=False,
        layout="coop_2x3",
    )
    ctrl.vision.read_reward_decision_screen = Mock(side_effect=[r_initial, r_after_a, r_after_b, None])

    res = ctrl.execute_pick_reward(None, device, {"play_mode": "coop", "dry_run": False})
    assert res["picked"] == "坚守盾牌"
    # Click 1: card_a (300,360); card_a disappeared -> does NOT double-click card_b thinking col_idx=0 is card_a;
    # Next iteration excludes card_a spatially (NOT col_idx=0!) -> clicks & confirms card_b (645,358) twice!
    assert device.clicks == [(300, 360), (645, 358), (645, 358)]

    # 5b) Cross-frame generic placeholder "奖励卡#1" <-> real label "维式重锤" matches spatially
    device.clicks.clear()
    card_generic = RewardOptionReading(
        col_idx=0,
        label="奖励卡#1",
        tap_point=(300, 360),
        score=90.0,
        available=True,
        bbox=(220, 260, 380, 460),
    )
    card_named_same_slot = RewardOptionReading(
        col_idx=1,
        label="维式重锤",
        tap_point=(304, 362),
        score=90.0,
        available=True,
        bbox=(224, 262, 384, 462),
    )
    r_gen_1 = RewardDecisionReading(
        kind="equipment",
        title="装备补给",
        options=[card_generic],
        confirm_point=None,
        confirm_lit=False,
        layout="coop_2x3",
    )
    r_gen_2 = RewardDecisionReading(
        kind="equipment",
        title="装备补给",
        options=[card_named_same_slot],
        confirm_point=None,
        confirm_lit=False,
        layout="coop_2x3",
    )
    ctrl.vision.read_reward_decision_screen = Mock(side_effect=[r_gen_1, r_gen_2, None])
    res_gen = ctrl.execute_pick_reward(None, device, {"play_mode": "coop", "dry_run": False})
    assert res_gen["picked"] == "奖励卡#1"
    assert device.clicks == [(300, 360), (304, 362)]


# ── 6. FLOW-6 ───────────────────────────────────────────────────────────────

def test_flow6_sync_board_unlocks_overrides_and_clears_summon_equip_occluded(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl._active_brain = brain
    ctrl._override_locked_fields.update({"board", "bench", "equip_bag", "shop", "money"})
    brain._override_locked_fields = {"board", "bench", "equip_bag", "shop", "money"}
    ctrl.unit_equipped_items = {"截云": ["坚守盾牌"]}
    ctrl.summon_board_cells = {(2, 2): "打字机"}
    ctrl.live_bench_summon_slots = {3: {"name": "打字机"}}
    ctrl._confirmed_occluded_equip_slots = {1, 2}
    ctrl._occluded_equip_probe_slots = {0}
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "pending_commands": [{"cmd": "sync_board", "clear_board": True}],
    })

    res = ctrl.execute_manual_control(None, device, CFG)
    assert "sync_board" in res["executed"]
    for fld in ("board", "bench", "equip_bag", "shop"):
        assert fld not in ctrl._override_locked_fields
        assert fld not in brain._override_locked_fields
    assert "money" in ctrl._override_locked_fields
    assert ctrl.unit_equipped_items == {}
    assert ctrl.summon_board_cells == {}
    assert ctrl.live_bench_summon_slots == {}
    assert ctrl._confirmed_occluded_equip_slots == set()
    assert ctrl._occluded_equip_probe_slots == set()


# ── 7. FLOW-7 ───────────────────────────────────────────────────────────────

def test_flow7_pause_before_ready_stopping_multiframe_and_round_hold(env_ctrl, monkeypatch):
    ctrl, brain, device = env_ctrl
    monkeypatch.setattr("agent.main.time.sleep", lambda *_: None)
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    st5 = make_screen(round_num=5)

    # 7a) context.tasker.stopping immediately exits wait loop
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "pause_before_ready": True})
    stopping_ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=True))
    called_ready = Mock()
    ctrl._submit_ready = called_ready
    submitted = ctrl._ready_after_deployment(
        stopping_ctx, device, CFG, actor, st5, True, False, 1.0,
        lambda **kw: True, lambda: device.image,
    )
    assert submitted is False
    called_ready.assert_not_called()
    assert ctrl._pause_before_ready_hold_round == 5

    # 7b) Same-round re-entry is held in check_rest_phase & _run_rest_turn; advancing round clears hold
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=5))
    hit5, _ = ctrl.check_rest_phase(None, device.image)
    assert hit5 is False
    res_held = ctrl._run_rest_turn(None, device, CFG)
    assert res_held.get("held_before_ready") is True
    assert res_held.get("gestures") == 0

    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=6))
    hit6, _ = ctrl.check_rest_phase(None, device.image)
    assert hit6 is True
    assert ctrl._pause_before_ready_hold_round is None

    # 7c) Single transient non-rest frame / detail & facing-wheel overlay frames do NOT exit; 3 clean ready frames DO exit
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "pause_before_ready": True})
    frames_detail = [True, False, False, False, False, False, False, False, False, False]
    frames_facing = [False, True, True, True, False, False, False, False, False, False]
    states_seq = [
        make_screen(round_num=6, is_rest_phase=False),  # single transient drop
        make_screen(round_num=6, is_rest_phase=True),   # back to rest -> resets counter
        make_screen(round_num=6, is_ready=True),        # confirm 1
        make_screen(round_num=6, is_ready=True),        # confirm 2
        make_screen(round_num=6, is_ready=True),        # confirm 3 -> exit!
    ]
    detail_iter = iter(frames_detail)
    facing_iter = iter(frames_facing)
    ctrl.vision.has_detail_panel = Mock(side_effect=lambda *_: next(detail_iter, False))
    ctrl.vision.has_facing_prompt = Mock(side_effect=lambda *a, **kw: next(facing_iter, False))
    ctrl.vision.read_state = Mock(side_effect=states_seq)
    ctx_run = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    submitted_exit = ctrl._ready_after_deployment(
        ctx_run, device, CFG, actor, make_screen(round_num=6), True, False, 1.0,
        lambda **kw: True, lambda: device.image,
    )
    assert submitted_exit is True
    assert ctrl.vision.read_state.call_count == 5
    assert ctrl.vision.has_facing_prompt.call_count >= 4
    assert ctrl.vision.has_facing_prompt.call_args.kwargs.get("include_sell") is True
    assert ctrl._pause_before_ready_hold_round is None


# ── 8. FLOW-8 ───────────────────────────────────────────────────────────────

def test_flow8_force_continue_skip_to_ready_resolves_packet_and_live_round(env_ctrl, monkeypatch):
    ctrl, brain, device = env_ctrl
    monkeypatch.setattr("agent.main.time.sleep", lambda *_: None)
    ctrl._active_brain = brain
    ctrl._submit_ready = Mock()

    # 8a) Hybrid packet_fast: _last_observed_ocr_round is 0, packet bridge has round 8
    ctrl._last_observed_ocr_round = 0
    ctrl._packet_bridge = SimpleNamespace(pf=SimpleNamespace(state=SimpleNamespace(round_num=8)))
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=8, remaining_deploy=0))
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "force_continue": True,
        "pending_commands": [{"cmd": "force_continue_now", "skip_to_ready": True}],
    })
    res_pkt = ctrl._run_manual_control(None, device, CFG)
    assert res_pkt["clicked_ready"] is True
    ctrl._submit_ready.assert_called_once()
    assert ctrl._submit_ready.call_args.args[3] == 8

    # 8b) OCR mode before first scan (with non-None context): resolves round from read_live_state
    ctrl._packet_bridge = None
    ctrl._last_observed_ocr_round = 0
    ctrl._submit_ready.reset_mock()
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=7, remaining_deploy=0))
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "force_continue": True,
        "pending_commands": [{"cmd": "force_continue_now", "skip_to_ready": True}],
    })
    res_ocr = ctrl._run_manual_control(object(), device, CFG)
    assert res_ocr["clicked_ready"] is True
    ctrl._submit_ready.assert_called_once()
    assert ctrl._submit_ready.call_args.args[3] == 7


# ── 9. ROUND-2 ──────────────────────────────────────────────────────────────

def test_round2_shop_purchase_packet_receipt_equip_slots_and_zero_cost_merges(env_ctrl):
    ctrl, brain, device = env_ctrl
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    frame[0, 0] = 0

    # 9a) Paid equipment purchase returns equip geometric slot (4 - proto_slot), NOT bench slot (9 - proto_slot)!
    snap_before = {
        "phase": "prep",
        "gold": 6,
        "bench": [{"slot": 0, "name": "截云", "elite": False}],  # bench geom slot 9
        "beq": [],
        "shop": [{"slot": 5, "name": "简易通讯机", "kind": "equipment", "price": 2}],  # geom slot 0
    }
    snap_after = {
        "phase": "prep",
        "gold": 4,
        "bench": [{"slot": 0, "name": "截云", "elite": False}],
        "beq": [{"slot": 0, "name": "简易通讯机", "elite": False}],  # equip geom slot 4!
        "shop": [],
    }
    cur_snap = [snap_before]
    ctrl._packet_fresh_snapshot = Mock(side_effect=lambda **kw: cur_snap[0])
    st_eq = make_screen(money=6, shop_cards={0: ShopSlotReading(0, "简易通讯机", "equipment", False, price=2)})
    p_eq = _ShopPurchase(ctrl, None, actor, lambda: frame, st_eq, st_eq.shop_cards[0], frame, 2, set(), [])
    cur_snap[0] = snap_after
    rec_eq = p_eq._packet_receipt()
    assert rec_eq is not None and rec_eq.confirmed is True
    assert rec_eq.occupied == frozenset({4})  # NOT {9}!

    # 9b) 0-cost 2-in-1 equipment merge (len(beq) unchanged, debit=False, shop_changed + elite upgrade)
    snap_eq0_before = {
        "phase": "prep",
        "gold": 5,
        "bench": [],
        "beq": [{"slot": 0, "name": "坚守盾牌", "elite": False}],
        "shop": [{"slot": 5, "name": "坚守盾牌", "kind": "equipment", "price": 0}],
    }
    snap_eq0_after = {
        "phase": "prep",
        "gold": 5,
        "bench": [],
        "beq": [{"slot": 0, "name": "坚守盾牌", "elite": True}],
        "shop": [],
    }
    cur_snap[0] = snap_eq0_before
    ctrl._inspected_equip_cache[4] = DetailPanelReading("坚守盾牌", "equipment", 1.0, elite=0)
    st_eq0 = make_screen(money=5, shop_cards={0: ShopSlotReading(0, "坚守盾牌", "equipment", False, price=0)})
    p_eq0 = _ShopPurchase(ctrl, None, actor, lambda: frame, st_eq0, st_eq0.shop_cards[0], frame, 0, set(), [4])
    cur_snap[0] = snap_eq0_after
    rec_eq0 = p_eq0._packet_receipt()
    assert rec_eq0 is not None and rec_eq0.confirmed is True
    assert rec_eq0.occupied == frozenset({4})

    # 9c) 0-cost 3-in-1 operator merge on board (added=[], debit=False, shop_changed + board elite diff)
    snap_op0_before = {
        "phase": "prep",
        "gold": 5,
        "board": [
            {"col": 1, "row": 1, "name": "截云", "elite": False},
            {"col": 2, "row": 1, "name": "截云", "elite": False},
        ],
        "bench": [],
        "beq": [],
        "shop": [{"slot": 5, "name": "截云", "kind": "operator", "price": 0}],
    }
    snap_op0_after = {
        "phase": "prep",
        "gold": 5,
        "board": [
            {"col": 1, "row": 1, "name": "截云", "elite": True},
        ],
        "bench": [],
        "beq": [],
        "shop": [],
    }
    cur_snap[0] = snap_op0_before
    st_op0 = make_screen(money=5, shop_cards={0: ShopSlotReading(0, "截云", "operator", False, price=0)})
    p_op0 = _ShopPurchase(ctrl, None, actor, lambda: frame, st_op0, st_op0.shop_cards[0], frame, 0, set(), None)
    cur_snap[0] = snap_op0_after
    rec_op0 = p_op0._packet_receipt()
    assert rec_op0 is not None and rec_op0.confirmed is True


# ── 10. ROUND-4 ─────────────────────────────────────────────────────────────

def test_round4_blocks_speculative_dice_and_allows_promo_after_consumable_equip(env_ctrl):
    ctrl, brain, device = env_ctrl
    assert "投机骰子" in FORBIDDEN_AUTO_EQUIPS
    ctrl.board_unit_records = {(2, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2)}
    ctrl.board_unit_meta = {(2, 2): {"name": "截云", "elite": False, "equips": [], "equip_items": []}}
    brain.env.board = [UnitInst(spec=brain.env.catalog.operators["截云"], elite=False)]

    # 10a) _model_equipment_slots & _pick_locked_equip_slot filter 投机骰子
    ctrl._inspected_equip_cache[4] = DetailPanelReading("投机骰子", "equipment", 1.0, equip_role="special")
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank")
    assert ctrl._model_equipment_slots([4, 3]) == [3]
    assert ctrl._pick_locked_equip_slot(brain, [4], to_tank=False) is None
    assert ctrl._pick_locked_equip_slot(brain, [4, 3], to_tank=True) == 3

    # 10b) _auto_equip_remaining skips 投机骰子 and equips 一次性促销券 even when in_promo_pick=True after drag
    ctrl._inspected_equip_cache[3] = DetailPanelReading("一次性促销券", "equipment", 1.0, equip_role="special")
    ctrl._last_observed_ocr_round = 5
    ctrl.vision.detect_occupied_equip_slots = Mock(side_effect=lambda *a, **kw: [4] if device.swipes else [4, 3])
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: make_screen(round_num=5, in_promo_pick=bool(device.swipes))
    )
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    cnt = ctrl._auto_equip_remaining(
        object(), device, actor, brain, model_path="rule:auto", shop_expanded=True, max_equips=5
    )
    assert cnt == 1
    assert len(device.swipes) == 1
    assert 4 in ctrl._inspected_equip_cache  # 投机骰子 untouched
    assert 3 not in ctrl._inspected_equip_cache  # 一次性促销券 consumed
    assert ctrl._last_auto_equip_recruitment_item == "一次性促销券"


# ── 11. ROUND-5 ─────────────────────────────────────────────────────────────

def test_round5_controls_only_skips_packet_ledger_sync_and_place_uses_pre_drag_snapshot(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl.info_source = "packet"
    ctrl._active_brain = brain
    snap_pkt = {
        "phase": "prep",
        "round": 5,
        "gold": 8,
        "term": 3,
        "board": [{"col": 4, "row": 2, "name": "截云", "elite": False, "facing": "right", "equips": []}],
        "bench": [],
        "beq": [],
        "shop": [],
    }
    ctrl._packet_fresh_snapshot = Mock(return_value=snap_pkt)
    ctrl.board_unit_records = {(2, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2)}

    # controls_only=True MUST NOT overwrite board_unit_records from packet!
    ctrl.read_live_state(None, device.image, read_shop=False, controls_only=True)
    assert ctrl.board_unit_records == {(2, 2): "截云"}

    # controls_only=False DOES sync from packet
    ctrl.read_live_state(None, device.image, read_shop=False, controls_only=False)
    assert ctrl.board_unit_records == {(4, 2): "截云"}

    # _BoardDeployment.place() caches pre-drag ledger snapshot before scan()
    ctrl.info_source = "vision"
    ctrl.board_unit_records = {(2, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2)}
    ctrl.board_unit_meta = {(2, 2): {"name": "截云", "elite": False, "facing": "right", "equips": []}}
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    st = make_screen(round_num=5, remaining_deploy=7)
    dep = _BoardDeployment(ctrl, object(), device, actor, brain, st, 1.0, set(), lambda s: True)
    dep.frame = Mock(return_value=device.image)

    patch_empty = np.zeros((16, 16, 3), dtype=np.uint8)
    patch_unit = np.full((16, 16, 3), 200, dtype=np.uint8)
    tiles = {
        (2, 2): SimpleNamespace(deployable=True, is_high=False),
        (3, 2): SimpleNamespace(deployable=True, is_high=False),
        (3, 1): SimpleNamespace(deployable=True, is_high=False),
    }
    brain.env.map_data = SimpleNamespace(tiles=tiles)
    before_scan = BoardScan(
        scores={(2, 2): 0.9},
        patches={(2, 2): patch_unit, (3, 2): patch_empty, (3, 1): patch_empty},
        corners=((0, 0), (1, 0), (1, 1), (0, 1)),
    )
    after_scan = BoardScan(
        scores={(3, 2): 0.9, (3, 1): 0.8},
        patches={(2, 2): patch_empty, (3, 2): patch_unit, (3, 1): patch_unit},
        corners=((0, 0), (1, 0), (1, 1), (0, 1)),
    )
    scan_idx = [0]

    def fake_grid_frame(*a, **kw):
        scan_idx[0] += 1
        return before_scan if scan_idx[0] == 1 else after_scan

    dep._grid_frame = Mock(side_effect=fake_grid_frame)

    def mutating_scan(*a, **kw):
        # Simulate external ledger sync clearing source (2,2) mid-scan!
        ctrl.board_unit_records.pop((2, 2), None)
        ctrl.occupied_board_cells.discard((2, 2))
        dep.last_scan_frame = device.image
        return True, []

    dep.scan = Mock(side_effect=mutating_scan)
    ctrl.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("截云", "operator", 0.95, elite=0, panel_opened=True)
    )
    landed, _, _ = dep.place(None, "截云", (3, 2), "right", source=(2, 2))
    assert landed == (3, 2)


# ── 12. ROUND-6 ─────────────────────────────────────────────────────────────

def test_round6_read_live_state_ready_btn_pixelpoint_theme_and_viewport_order(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl.info_source = "packet"
    ctrl._active_brain = brain
    snap_pkt = {
        "phase": "prep",
        "round": 4,
        "gold": 5,
        "term": None,
        "shopSlots": None,
        "prepReady": False,
        "board": [],
        "bench": [],
        "beq": [],
        "shop": [],
    }
    ctrl._packet_fresh_snapshot = Mock(return_value=snap_pkt)
    ctrl._shop_expanded_cached = Mock(return_value=True)
    ctrl._packet_controls_ocr_mono = 0.0

    call_order: list[str] = []
    orig_update = ctrl.vision.geo.update_viewport_from_image

    def track_update(*a, **kw):
        call_order.append("update_viewport")
        return orig_update(*a, **kw)

    ctrl.vision.geo.update_viewport_from_image = Mock(side_effect=track_update)
    ctrl.vision.read_packet_slim_controls = Mock(
        return_value=LiveScreenState(width=1280, height=720, upgrade_button_center=None)
    )
    upg_spy = Mock(return_value=PixelPoint(150, 620))
    ctrl.geo.upgrade_btn_fallback = upg_spy
    ctrl.vision._run_ocr = Mock(return_value=[SimpleNamespace(text="已准备")])
    ctrl.vision._join_ocr_text = Mock(return_value="已准备")

    import agent.packet_adapter as pa
    orig_s2l = pa.snapshot_to_live_screen_state

    def track_s2l(*a, **kw):
        call_order.append("snapshot_to_live")
        return orig_s2l(*a, **kw)

    with patch.object(pa, "snapshot_to_live_screen_state", side_effect=track_s2l):
        st = ctrl.read_live_state(object(), device.image, read_shop=False, theme=None)

    assert call_order[:2] == ["update_viewport", "snapshot_to_live"]
    assert st.is_ready is True
    assert "已准备" in st.raw_ready
    assert upg_spy.call_args.args[-1] == "terminal"


# ── 13. ROUND-7 ─────────────────────────────────────────────────────────────

def test_round7_verify_operated_board_cells_keeps_clean_on_none_rem_and_checks_empty_pending(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "click_inspect_uncertain": True,
        "board_verify_mode": BOARD_VERIFY_MODE_HIGH_RISK,
    })
    brain.env._deploy_cap = 8
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)

    # 13a) eff_rem is None -> MUST NOT discard clean_cells; cross-round stale _last_live_state ignored!
    ctrl.board_unit_records = {(1, 1): "截云"}
    ctrl.occupied_board_cells = {(1, 1)}
    ctrl._mark_board_cell_operated((1, 1), "截云", op_kind="deploy", round_num=6, high_risk=False)
    ctrl._last_live_state = make_screen(round_num=5, remaining_deploy=7)  # stale round 5!
    ctrl.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("截云", "operator", 0.99, panel_opened=True)
    )
    stats_none = ctrl._verify_operated_board_cells(
        object(), device, actor, device.image,
        shop_expanded=True, round_num=6, brain=brain, remaining_deploy=None, allow_fallback_last_rem=True,
    )
    assert stats_none["checked"] == 0
    assert (1, 1) in ctrl._pending_board_verify  # NOT discarded!

    # 13b) Empty _pending_board_verify STILL checks bidirectional mismatch using union(occupied | records)!
    ctrl._pending_board_verify.clear()
    ctrl.board_unit_records = {(1, 1): "截云"}
    ctrl.occupied_board_cells = {(1, 1), (2, 1)}  # union size = 2 != hud_deployed = 1
    ctrl.inspect_point_via_detail = Mock(
        side_effect=lambda _ctx, _ctrl, _act, _pt, **kw: (
            DetailPanelReading("截云", "operator", 0.99, panel_opened=True)
            if "(1,1)" in str(kw.get("label") or "")
            else DetailPanelReading(None, None, 0.0, panel_opened=False)
        )
    )
    stats_union = ctrl._verify_operated_board_cells(
        object(), device, actor, device.image,
        shop_expanded=True, round_num=6, brain=brain, remaining_deploy=7, allow_fallback_last_rem=False,
    )
    assert stats_union["checked"] == 2
    assert ctrl.inspect_point_via_detail.call_count == 2
    assert (2, 1) not in ctrl.occupied_board_cells


# ── 14. ROUND-8 ─────────────────────────────────────────────────────────────

def test_round8_ethan_excluded_from_choose_sale_and_no_hand_full_retry(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl.live_bench_slots = [(0, "伊桑"), (1, "截云")]
    ctrl.live_bench_meta = {
        0: {"name": "伊桑", "elite": False, "uncertain": False},
        1: {"name": "截云", "elite": False, "uncertain": False},
    }
    ctrl._unit_deploy_priority = lambda b, n, f, **kw: -100.0 if n == "伊桑" else 50.0
    chosen = ctrl._choose_bench_sale(brain, [0, 1], "rule:auto")
    assert chosen == (1, "截云")
    assert ctrl._choose_bench_sale(brain, [0], "rule:auto") is None

    # Selling 伊桑 in _run_rest_turn passes check_hand_full_fn=None
    ctrl._last_turn_round = 5
    brain.env.bench = [
        UnitInst(spec=brain.env.catalog.operators["伊桑"], elite=False),
        UnitInst(spec=brain.env.catalog.operators["截云"], elite=False),
    ]
    ctrl.vision.detect_occupied_bench_slots = Mock(return_value=[0, 1])
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=5, hand_full=True))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(side_effect=[(ACT_SELL_START + 0, 1.0), (ACT_END_TURTLE, 1.0)])
    sell_calls = []

    def spy_sell(self_actor, slot, **kw):
        sell_calls.append((slot, kw.get("check_hand_full_fn")))

    with patch.object(NativeMaaActions, "sell_bench_unit", spy_sell):
        ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert sell_calls == [(0, None)]


# ── 15. ROUND-9 ─────────────────────────────────────────────────────────────

def test_round9_act_refresh_invalidates_free_refresh_cache(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl._last_turn_round = 5
    ctrl._last_free_refresh_cnt = 2
    ctrl._last_free_refresh_mono = 999999.0
    ctrl._packet_controls_ocr_mono = 999999.0
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(side_effect=[(ACT_REFRESH, 1.0), (ACT_END_TURTLE, 1.0)])
    ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    assert ctrl._last_free_refresh_cnt == 0
    assert ctrl._last_free_refresh_mono == 0.0
    assert ctrl._packet_controls_ocr_mono == 0.0


# ── 16. ROUND-10 ────────────────────────────────────────────────────────────

def test_round10_finish_unattended_dismissed_extends_to_6_and_checks_ready_submitted(env_ctrl, monkeypatch):
    ctrl, brain, device = env_ctrl
    monkeypatch.setattr("agent.main.time.sleep", lambda *_: None)
    ctrl._active_brain = brain
    ctrl._unattended = True
    ctrl._submit_ready = Mock()

    # 2 frames detail -> dismiss (attempt 1); 1 fade frame (attempt 2); 2 clean ready frames (attempts 3, 4 -> attempt 4 needs limit 6!)
    detail_seq = iter([True, True, True, False, False])
    ctrl.vision.has_detail_panel = Mock(side_effect=lambda *_: next(detail_seq, False))
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=5, remaining_deploy=0))

    res = ctrl._finish_unattended(None, device, CFG, expected_round=5)
    assert res.get("ready_submitted") is True
    ctrl._submit_ready.assert_called_once()

    # Caller checks not rec_res.get("ready_submitted") rather than not rec_res.get("clicked")
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True})
    ctrl._run_rest_turn = Mock(side_effect=RuntimeError("boom"))
    ctrl._finish_unattended = Mock(return_value={"actions": ["关闭详情"], "gestures": 1, "clicked": True})
    ctrl._force_submit_ready_continue = Mock(return_value={"actions": ["强制继续"], "ready_submitted": True, "clicked": True})
    out = ctrl._execute_rest_turn_ocr_body(None, device, {**CFG, "auto_recover": True, "auto_ready": True})
    ctrl._force_submit_ready_continue.assert_called_once()
    assert out["ready_submitted"] is True


# ── 17. ROUND-11 ────────────────────────────────────────────────────────────

def test_round11_r15_question_round_token_equivalence(env_ctrl, monkeypatch):
    ctrl, brain, device = env_ctrl
    monkeypatch.setattr("agent.main.time.sleep", lambda *_: None)
    ctrl._active_brain = brain
    ctrl._unattended = True

    assert ctrl._same_round_token(15, "?") is True
    assert ctrl._same_round_token("?", 15) is True
    assert ctrl._same_round_token(14, "?") is False

    # _finish_unattended with expected_round=15 succeeds when OCR reads single '?'
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": True})
    ctrl._submit_ready = Mock()
    ctrl.vision.read_state = Mock(
        return_value=make_screen(round_num=None, is_question_round=True, remaining_deploy=0)
    )
    res = ctrl._finish_unattended(None, device, CFG, expected_round=15, forced=True)
    assert res.get("ready_submitted") is True
    ctrl._submit_ready.assert_called_once()

    # _submit_ready with round_num=15 retries when recheck frame reads single '?'
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    ctrl.vision.read_state = Mock(side_effect=[
        make_screen(round_num=None, is_question_round=True, is_ready=False, raw_ready="准备就绪"),
        make_screen(round_num=None, is_question_round=True, is_ready=True, raw_ready="已准备"),
    ])
    device.clicks.clear()
    StrongholdAgentController._submit_ready(ctrl, object(), device, actor, 15, verify_exit=True, ui_scale=1.0)
    assert len(device.clicks) == 2


# ── 18. ROUND-13 ────────────────────────────────────────────────────────────

def test_round13_ironhide_6_equip_cap_and_consumable_exempt_from_full_cells(env_ctrl):
    ctrl, brain, device = env_ctrl
    six_eqs = ["坚守盾牌", "维式重锤", "精准狙击镜", "叙拉古正装", "谢拉格不融冰", "萨尔贡浓茶"]
    ctrl.board_unit_records = {(2, 2): "暴躁铁皮", (3, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2), (3, 2)}
    ctrl._set_board_unit_meta((2, 2), "暴躁铁皮", equips=six_eqs)
    ctrl._set_board_unit_meta((3, 2), "截云", equips=six_eqs)
    assert len(ctrl.board_unit_meta[(2, 2)]["equips"]) == 6
    assert len(ctrl.board_unit_meta[(3, 2)]["equips"]) == 2
    ctrl._rebuild_unit_equipped_items()
    assert len(ctrl.unit_equipped_items["暴躁铁皮"]) == 6
    assert len(ctrl.unit_equipped_items["截云"]) == 2

    # When all units are full (2/2), consumable (盟约之币) is NOT blocked by full_cells
    ctrl.board_unit_records = {(3, 2): "截云"}
    ctrl.occupied_board_cells = {(3, 2)}
    ctrl.board_unit_meta = {(3, 2): {"name": "截云", "elite": False, "equips": ["坚守盾牌", "维式重锤"], "equip_items": []}}
    ctrl._confirmed_full_equip_cells = {(3, 2)}
    ctrl._inspected_equip_cache[4] = DetailPanelReading("盟约之币", "equipment", 1.0, equip_role="special")
    ctrl._last_observed_ocr_round = 5
    ctrl.vision.detect_occupied_equip_slots = Mock(side_effect=lambda *a, **kw: [] if device.swipes else [4])
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=5))
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    cnt = ctrl._auto_equip_remaining(
        object(), device, actor, brain, model_path="rule:auto", shop_expanded=True, max_equips=2
    )
    assert cnt == 1
    assert len(device.swipes) == 1


# ── 19. PKT-2 ───────────────────────────────────────────────────────────────

def test_pkt2_run_rest_turn_exposes_ready_submitted_for_recover_packet_turn(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl._last_turn_round = 5
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._auto_equip_remaining = Mock(return_value=0)
    ctrl.board_unit_records = {(2, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2)}
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = Mock(return_value=make_screen(round_num=5, remaining_deploy=7))

    bridge = Mock()
    bridge.recovery_current.return_value = True
    bridge.suspend_projection_for_ocr.side_effect = nullcontext
    turn = (3, 5)
    res_pkt = {
        "recover_turn": turn,
        "actions": [],
        "degraded_reason": "ocr_confirmed_waiting_sync",
        "ocr_turn": True,
    }
    out = ctrl._recover_packet_turn(None, device, CFG, bridge, res_pkt)
    assert out.get("ready_submitted") is True
    assert out.get("ready_clicked") is True
    bridge.recovery_ready.assert_called_once_with(turn)


# ── 20. VIS-2 (main.py portion) ─────────────────────────────────────────────

def test_vis2_single_frame_r1_glitch_protected_second_frame_confirms(env_ctrl):
    ctrl, brain, device = env_ctrl
    ctrl.board_unit_records = {(1, 1): "截云"}
    ctrl.occupied_board_cells = {(1, 1)}
    ctrl.match_map_id = "m04"
    ctrl._last_turn_round = 10
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))

    # 1st frame R1 (e.g. OCR misread "1O" -> 1): must NOT wipe board!
    ctrl.vision.read_state = Mock(side_effect=[make_screen(round_num=1), make_screen(round_num=1)])
    ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl._last_turn_round == 10
    assert ctrl.board_unit_records == {(1, 1): "截云"}

    # 2nd consecutive frame R1: confirms genuine new match and clears board!
    ctrl.vision.read_state = Mock(side_effect=[make_screen(round_num=1), make_screen(round_num=1)])
    ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl._last_turn_round == 1
    assert ctrl.board_unit_records == {}


# ── 21. BRAIN-10 (main.py portion) ──────────────────────────────────────────

def test_brain10_sync_shadow_equip_hr_doc_increments_deploy_cap(env_ctrl):
    ctrl, brain, _ = env_ctrl
    assert brain.env._deploy_cap == 8
    ok = ctrl._sync_shadow_equip_to_board(
        brain,
        equip_name="人事部文档",
        equip_elite=False,
        target_name="截云",
    )
    assert ok is True
    assert brain.env._deploy_cap == 9
    # Capped at 9 on repeat
    ctrl._sync_shadow_equip_to_board(
        brain,
        equip_name="人事部文档",
        equip_elite=False,
        target_name="截云",
    )
    assert brain.env._deploy_cap == 9


# ── 22. CTRL-6 (main.py portion) ────────────────────────────────────────────

def test_ctrl6_build_ai_memory_snapshot_runs_advisor_for_node_packet_mode(env_ctrl):
    ctrl, brain, _ = env_ctrl
    ctrl._active_brain = brain
    ctrl._perception_mode = "packet_fast"
    ctrl._packet_bridge = None  # Node.js packet mode has no native _packet_bridge
    ctrl._last_live_state = make_screen(round_num=5)
    ctrl.board_unit_records = {(2, 2): "截云"}
    ctrl.occupied_board_cells = {(2, 2)}

    fake_advisor = Mock()
    fake_advisor.predict_battle.return_value = SimpleNamespace(to_dict=lambda: {"win_prob": 0.88})
    fake_advisor.advise_hand_play.return_value = SimpleNamespace(to_dict=lambda: {"advices": ["buy"]})
    ctrl._get_battle_advisor = Mock(return_value=fake_advisor)

    snap_node = ctrl.build_ai_memory_snapshot()
    assert snap_node["battle_prediction"] == {"win_prob": 0.88}
    assert snap_node["hand_advice"] == {"advices": ["buy"]}

    # When native _packet_bridge IS active, snapshot skips redundant advisor run
    fake_advisor.reset_mock()
    ctrl._packet_bridge = SimpleNamespace()
    snap_native = ctrl.build_ai_memory_snapshot()
    assert snap_native["battle_prediction"] is None
    assert snap_native["hand_advice"] is None
    fake_advisor.predict_battle.assert_not_called()


# ── 23. V834-3 ──────────────────────────────────────────────────────────────

def test_v834_3_execute_guarded_click_blocks_coop_and_packet_decision(env_ctrl):
    ctrl, _, device = env_ctrl

    # Coop mode blocks bounty blind click
    ctrl.set_play_mode("coop")
    res_coop = ctrl.execute_guarded_click(None, device, {"step": "bounty"}, (0, 0, 100, 100))
    assert res_coop["clicked"] is False
    assert res_coop["reason"] == "coop_bounty_disabled"
    assert device.clicks == []

    # Solo mode with active packet decision blocks bounty blind click
    ctrl.set_play_mode("solo")
    ctrl._packet_bridge = SimpleNamespace(is_decision_active=lambda: True)
    res_pkt = ctrl.execute_guarded_click(None, device, {"step": "bounty"}, (0, 0, 100, 100))
    assert res_pkt["clicked"] is False
    assert res_pkt["reason"] == "packet_decision_active"
    assert device.clicks == []

    # Ready confirm step is NOT blocked
    ctrl.vision.read_ready_confirm_dialog = Mock(return_value=PixelPoint(880, 450))
    res_ready = ctrl.execute_guarded_click(None, device, {"step": "ready"}, (0, 0, 100, 100))
    assert res_ready["clicked"] is True
    assert device.clicks == [(880, 450)]


# ── 24. CTRL-2 (Board #43 / #44 attach merge) ───────────────────────────────

def test_ctrl2_resolve_action_param_merges_attach_over_custom_action_param(env_ctrl):
    ctrl, _, _ = env_ctrl
    argv = SimpleNamespace(
        node_name="Stronghold_ExecuteSingleTurn",
        custom_action_param=json.dumps({
            "brain": "onnx",
            "model_path": "models/best.onnx",
            "dry_run": False,
            "auto_ready": False,
            "auto_recover": True,
        }),
    )
    ctx = SimpleNamespace(
        get_node_data=lambda name: {
            "attach": {"brain": "rule", "model_path": "rule:auto", "info_source": "packet"}
        }
        if name == "Stronghold_ExecuteSingleTurn"
        else None
    )
    merged = _resolve_action_param(ctrl, ctx, argv)
    assert merged["brain"] == "rule"
    assert merged["model_path"] == "rule:auto"
    assert merged["info_source"] == "packet"
    assert merged["auto_ready"] is False
    assert merged["auto_recover"] is True

    # Defensive against None / non-dict attach / missing get_node_data
    assert _resolve_action_param(ctrl, SimpleNamespace(get_node_data=lambda _: None), argv)["brain"] == "onnx"
    assert _resolve_action_param(ctrl, SimpleNamespace(get_node_data=lambda _: {"attach": "bad"}), argv)["brain"] == "onnx"
    assert _resolve_action_param(ctrl, None, argv)["brain"] == "onnx"


# ── 25. Empty-board observe_aborted force-recovery OCR handoff ──────────────

def test_recover_packet_turn_empty_board_observe_aborted_falls_back_to_ocr(env_ctrl):
    from contextlib import nullcontext

    ctrl, _, device = env_ctrl
    ctrl._write_manual_control({**ctrl.read_manual_control(), "force_continue": True, "paused": False})
    ctrl._force_submit_ready_continue = Mock(return_value={
        "actions": ["强制继续·等待画面恢复"],
        "gestures": 0,
        "recovery": True,
        "force_continued": True,
        "clicked": False,
        "ready_submitted": False,
        "empty_board_blocked": True,
    })
    ctrl._execute_rest_turn_ocr_body = Mock(return_value={
        "ok": True,
        "actions": ["买牌", "部署", "准备就绪"],
        "ready_submitted": True,
        "ready_clicked": True,
    })
    turn = (1, 1)
    bridge = Mock()
    bridge.recovery_current.return_value = True
    bridge.suspend_projection_for_ocr.side_effect = nullcontext

    res = {
        "recover_turn": turn,
        "actions": [],
        "degraded_reason": "observe_aborted",
        "ocr_turn": False,
        "blocked_shop": (),
    }
    out = ctrl._recover_packet_turn(None, device, {"mode": "auto", "auto_ready": True}, bridge, res)
    ctrl._force_submit_ready_continue.assert_called_once()
    ctrl._execute_rest_turn_ocr_body.assert_called_once()
    bridge.recovery_ready.assert_called_once_with(turn)
    assert out["ready_submitted"] is True
    assert "买牌" in out["actions"]
