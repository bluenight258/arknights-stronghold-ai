"""A completed OCR reconstruction can save, at most, the next pre-drag lookups."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_runtime import AlphaArkError
from agent.vision import BoardScan
from test_alphaark_live import demo, game
from test_alphaark_receipts import make_turn
from test_local_review import reading, step


OP = reading("卡达", level=55)
GEAR = reading("盟约之币", kind="equipment", elite=None)
BENCH = dict(slot=9, name=OP.name, elite=False, items=[], uid=109)
BAG = dict(slot=4, name=GEAR.name, elite=False, uid=304)


@pytest.fixture
def turn(demo, monkeypatch):
    o, brain, runner, st, device = demo
    brain.ops |= {"卡达"}
    device.image[:] = np.random.default_rng(196).integers(0, 256, device.image.shape, dtype=np.uint8)
    t = make_turn(demo, monkeypatch)
    t._snapshot = Mock()
    o.board_unit_records.clear()
    o.board_unit_meta.clear()
    o.occupied_board_cells.clear()
    o.live_bench_slots.clear()
    st.round_num = 6
    st.remaining_deploy = brain.env.deploy_cap - 1
    o.vision.recognize_board_map = Mock(return_value=("m10", .99, .2))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 3): .98}))
    o._scan_bench_slots_safe = Mock(return_value=[9])
    o._scan_equip_slots_safe = Mock(return_value=[4])
    o.inspect_point_via_detail = Mock(side_effect=lambda *a, label="", **kw:
        reading("拜松") if "场上" in label else (GEAR if "装备" in label else OP))
    o._inspect_equip_slot_via_detail = Mock(return_value=GEAR)
    o._checked_equip_drag = Mock(return_value=(device.image, set()))
    runner.rows = [dict(kind="equip", item=304, target=109)]
    return t


def scan(t, *, heal=False):
    o = t.owner
    args = (t.context, t.controller, t.actor, t.brain)
    staged = t.roster_review()
    if heal:
        assert o._self_heal_alphaark_state(
            *args, 1., set(), 6, reason="test", heal_idx=1, review=staged)
        t.reset_after_reconcile()
    else:
        assert o._recover_missing_roster(*args, t.st, t.current(), 1., set(), review=staged)
    t.accept_roster_review(staged)
    assert o.inspect_point_via_detail.call_count == 3
    o.inspect_point_via_detail.reset_mock()


@pytest.mark.parametrize("heal", [False, True])
def test_first_decision_equips_same_bench_slot_without_opening_twice(turn, heal):
    scan(turn, heal=heal)
    o = turn.owner
    step(turn)
    o._checked_equip_drag.assert_called_once()
    drag = o._checked_equip_drag.call_args
    assert drag.args[3:5] == (4, None) and drag.kwargs["bench_slot"] == 9
    o.inspect_point_via_detail.assert_not_called()
    o._inspect_equip_slot_via_detail.assert_not_called()
    assert not turn._roster_details and not turn._verified_details


@pytest.mark.parametrize("case", [
    "changed", "manual", "sale", "wrong_slot", "other_name", "elite", "summon",
    "locked", "override", "unknown", "equips", "scale", "timeout", "promo", "disabled",
    "packet_conflict", "reconcile_again", "merging", "cross_round", "not_pre_drag",
])
def test_recheck_when_operator_not_proven_or_not_before_first_drag(turn, case, monkeypatch):
    t, o = turn, turn.owner
    scan(t)
    p = dict(BENCH)
    if case == "changed":
        t.current.return_value = t.current() // 2
    elif case == "manual":
        t.clear_review_memory()
    elif case == "wrong_slot":
        p["slot"] = 8
        o.vision.detect_occupied_bench_slots.return_value = [8]
    elif case == "other_name":
        p["name"] = "慕斯"
    elif case == "elite":
        p["elite"] = True
    elif case == "summon":
        o.live_bench_summon_slots[9] = "召唤物"
    elif case == "locked":
        t.locked.add("bench")
    elif case == "override":
        o._override_locked_fields.add("bench")
    elif case == "unknown":
        o.live_bench_meta[9]["uncertain"] = True
    elif case == "equips":
        o.live_bench_meta[9]["equips"] = ["维式重锤"]
    elif case == "scale":
        t.k = .9
    elif case == "timeout":
        import time
        monkeypatch.setattr("agent.alphaark_live.time", SimpleNamespace(monotonic=lambda: time.monotonic() + 15))
    elif case == "promo":
        t.st.in_promo_pick = True
    elif case == "disabled":
        t.local_review = False
    elif case == "packet_conflict":
        o._packet_in_rest_fresh = Mock(return_value=True)
    elif case == "reconcile_again":
        t.reset_after_reconcile()
    elif case == "merging":
        o._pending_board_merges = {1: True}
    elif case == "cross_round":
        t.st.round_num += 1
        t._step = Mock(side_effect=lambda *a, **k: t._confirm(p))
        step(t)
        o.inspect_point_via_detail.assert_called_once()
        return
    o.inspect_point_via_detail.side_effect = None
    o.inspect_point_via_detail.return_value = reading(p["name"], elite=int(p["elite"]))
    if case == "not_pre_drag":
        t._read(p)
    else:
        t._confirm(p, sale=case == "sale")
    o.inspect_point_via_detail.assert_called_once()
    o._checked_equip_drag.assert_not_called()


@pytest.mark.parametrize("case", ["occluded", "covered", "changed", "replaced", "unknown"])
def test_gear_must_still_be_visible_and_identical(turn, case):
    t, o = turn, turn.owner
    scan(t)
    if case == "occluded":
        o._last_equip_readings = [SimpleNamespace(slot=4, occluded=True)]
    elif case == "covered":
        o._confirmed_occluded_equip_slots.add(4)
    elif case == "changed":
        t.current.return_value = t.current() // 2
    elif case == "replaced":
        o._inspected_equip_cache[4] = replace(GEAR, name="维式重锤")
    else:
        o._equip_inspect_status[4] = "uncertain"
    t._confirm(BAG, item=True)
    o._inspect_equip_slot_via_detail.assert_called_once()


@pytest.mark.parametrize("case", ["operator", "empty", "app", "failed", "other", "not_consumed"])
def test_recheck_on_incomplete_or_expired_transaction(turn, case):
    t, o = turn, turn.owner
    scan(t)
    if case == "operator":
        o.vision.detect_occupied_bench_slots.return_value = []
        with pytest.raises(AlphaArkError):
            t._confirm(BENCH)
        o.inspect_point_via_detail.assert_not_called()
        return
    if case == "empty":
        o._scan_equip_slots_safe.return_value = []
        with pytest.raises(AlphaArkError):
            t._confirm(BAG, item=True)
        o._inspect_equip_slot_via_detail.assert_not_called()
        return
    if case == "app":
        o.read_manual_control = Mock(return_value={**o.read_manual_control(), "pending_commands":["stop"]})
        with pytest.raises(AlphaArkError):
            t._confirm(BENCH)
        o._checked_equip_drag.assert_not_called()
        return
    if case == "failed":
        t._step = Mock(side_effect=AlphaArkError("retry"))
        with pytest.raises(AlphaArkError):
            step(t)
    if case == "other":
        t._step = Mock()
        step(t)
    if case == "not_consumed":
        t._confirm(BENCH)
        o.inspect_point_via_detail.assert_not_called()
    t._confirm(BENCH)
    o.inspect_point_via_detail.assert_called_once()


@pytest.mark.parametrize("rd", [
    replace(OP, elite=None), replace(OP, exact_title=False), replace(OP, confidence=.89),
    replace(OP, panel_opened=False), replace(OP, kind="summon"), None,
])
def test_no_guessing_from_fuzzy_or_incomplete_titles(turn, rd):
    staged = turn.roster_review()
    key = ("bench", 9)
    staged.capture(key, staged.snapshot(key, turn.current()), rd)
    assert not staged.slots


@pytest.mark.parametrize("case", ["missing", "uncertain", "manual", "complete"])
def test_scan_must_commit_before_its_results_can_be_considered(turn, case):
    t, o = turn, turn.owner
    stage = t.roster_review()
    if case == "missing":
        o._scan_bench_slots_safe.side_effect = [[9], []]
    if case == "uncertain":
        o.inspect_point_via_detail.side_effect = [reading("拜松"), OP, replace(GEAR, confidence=.22)]
    if case == "manual":
        t.local_review = False
        assert t.roster_review() is None
        return

    def recover():
        return o._recover_missing_roster(t.context, t.controller, t.actor, t.brain, t.st, t.current(),
                                         1., set(), review=stage)
    if case == "complete":
        assert recover()
        assert not t._roster_details
        t.accept_roster_review(stage)
        assert len(t._roster_details) == 2
        assert not stage.slots
    else:
        from agent.main import _AutoInputStopped
        with pytest.raises(_AutoInputStopped):
            recover()
        assert not t._roster_details
        o._checked_equip_drag.assert_not_called()


@pytest.mark.parametrize("case", ["not_rest", "battle", "ready", "collapsed", "offer", "unknown", "empty", "occluded"])
def test_do_not_accept_non_rest_or_hidden_capture(turn, case):
    t, o = turn, turn.owner
    staged = t.roster_review()
    img = t.current()
    o._last_live_state = t.st
    if case == "empty":
        img = np.zeros_like(img)
    if case == "occluded":
        o._confirmed_occluded_equip_slots.add(4)
    key = ("equip_bag", 4)
    staged.capture(key, staged.snapshot(key, img), GEAR)
    change = {
        "not_rest": ("is_rest_phase", False), "battle": ("is_battle", True),
        "ready": ("is_ready", True), "collapsed": ("shop_expanded", False),
        "offer": ("in_promo_pick", True), "unknown": ("round_num", None),
    }.get(case)
    if change:
        setattr(t.st, *change)
    t.accept_roster_review(staged)
    assert not t._roster_details


@pytest.mark.parametrize("mode", ["vision", "packet_start", "packet_receipt", "reconcile"])
def test_actual_ocr_turn_keeps_results_from_the_immediately_preceding_rebuild(turn, demo, monkeypatch, mode):
    from threading import RLock
    from agent.alphaark_live import AlphaArkTurn
    from agent.packet_fast import BackgroundPacketBridge

    o, brain, runner, st, device = demo
    o._verify_turn_money = Mock(return_value=st.money)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())
    o._get_brain = Mock(return_value=brain)
    if mode.startswith("packet"):
        bridge = Mock(is_spectating=False, _lock=RLock(), _projection_suspended=False)
        bridge.pf._verified_move = None
        bridge.suspend_projection_for_ocr = lambda: BackgroundPacketBridge.suspend_projection_for_ocr(bridge)
        bridge.is_rest_turn_ready.return_value = (mode == "packet_receipt", "not yet in sync")
        bridge.recovery_current.return_value = True
        bridge.resume_from_ocr.return_value = False
        bridge.execute_rest_turn.return_value = dict(
            recover_turn=(1, 6), ocr_turn=True, degraded_reason="ocr_confirmed_waiting_sync")
        o._packet_bridge = bridge
        o._watching_teammate = Mock(return_value=False)
        o.vision.read_covenant_bar = Mock(return_value={})
    if mode == "reconcile":
        o._recover_missing_roster = Mock(return_value=False)
        original = AlphaArkTurn.step
        first = [True]

        def fail_once(self, *args, **kwargs):
            if first:
                first.pop()
                raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(AlphaArkTurn, "step", fail_once)
    runner.rows.append(dict(kind="end"))
    runner.plan = [dict(uid=224, cell=[3, 3], dir="right")]

    def equipped(*args, **kwargs):
        if mode.startswith("packet"):
            assert bridge._projection_suspended is True
        o._scan_equip_slots_safe.return_value = []
        o.vision.detect_occupied_equip_slots.return_value = []
        runner.rows = [dict(kind="end")]
        return device.image, set()

    o._checked_equip_drag.side_effect = equipped
    o.vision.detect_occupied_equip_slots.return_value = [4]
    result = o.execute_rest_turn(
        object(), device, dict(brain="onnx", model_path="alphaark", map_id="m10",
                               strategy_id="band_bonus", auto_ready=False, max_actions_per_round=8))
    if mode.startswith("packet"):
        assert bridge._projection_suspended is False
        assert bridge.execute_rest_turn.call_count == int(mode == "packet_receipt")
    assert result['actions'][-1] == '结束采购，规划站位'
    assert o._checked_equip_drag.call_count == 1
    assert o.inspect_point_via_detail.call_count == 3
    assert o._inspect_equip_slot_via_detail.call_count == 0


@pytest.mark.parametrize("heal", [False, True])
def test_capture_buffer_reused_during_detail_inspection_cannot_validate_a_new_slot(turn, heal):
    o = turn.owner
    original = o.inspect_point_via_detail.side_effect

    def change_pixels(*args, **kwargs):
        if "装备" in kwargs["label"]:
            kwargs["before_image"][:] //= 2
        return original(*args, **kwargs)

    o.inspect_point_via_detail.side_effect = change_pixels
    scan(turn, heal=heal)
    step(turn)
    o._inspect_equip_slot_via_detail.assert_called_once()
    o.inspect_point_via_detail.assert_called_once()
    o._checked_equip_drag.assert_called_once()


def test_ocr_only_controller_does_not_require_the_snapshot_adapter(turn, monkeypatch):
    scan(turn)
    for name in ("_packet_bench_slots", "_packet_in_rest_fresh"):
        monkeypatch.delattr(type(turn.owner), name, raising=False)
    assert turn._confirm(BENCH) == OP
    turn.owner.inspect_point_via_detail.assert_not_called()
