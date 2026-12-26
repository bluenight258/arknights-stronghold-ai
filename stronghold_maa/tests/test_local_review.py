"""Only confirmation of the intended physical slot is reusable. All input is mocked."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_live import _IdentityReview
from agent.vision import DetailPanelReading
from test_alphaark_live import demo, game
from test_alphaark_receipts import make_turn


@pytest.mark.parametrize("case", ["ack", "late-round", "different", "panel", "override"])
def test_packet_recovery_only_reads_covenants_for_ocr_decisions(demo, monkeypatch, case):
    o, brain, _, st, _ = demo
    device = Mock()
    context, turn = object(), (1, 2)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    bridge = Mock()
    bridge.resume_from_ocr.side_effect = lambda token, frame: (
        token == turn and frame.round_num == 2 and case != "different")
    o._packet_bridge, o._packet_recovery_guard = bridge, lambda: True
    o._watching_teammate = Mock(return_value=False)
    o._get_brain = Mock(return_value=brain)
    o._resolve_alphaark_runtime_model = Mock(return_value="alphaark")
    o._save_live_preview = Mock()
    o.load_pending_memory_override = Mock(return_value=None)
    o.vision.has_detail_panel.return_value = case == "panel"
    o.vision.read_covenant_bar = Mock(return_value={"远见": 91})
    device.post_screencap.return_value.wait.return_value.get.return_value = image
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, **kw: capture())
    monkeypatch.setattr("agent.main.NativeMaaActions._sleep", lambda *a: None)
    cfg = dict(model_path="alphaark", play_mode="coop", prefer_hotkeys=False,
               _packet_recovery_turn=turn, max_actions_per_round=1)

    class NextStep(Exception):
        pass

    if case == "override":
        o._override_locked_fields = {"board"}
        o.read_live_state = Mock(side_effect=NextStep())
        with pytest.raises(NextStep):
            o._run_rest_turn(context, device, cfg)
        bridge.resume_from_ocr.assert_not_called()
        return
    first = replace(st, round_num=None) if case == "late-round" else st
    o.vision.read_state = Mock(side_effect=[first, st])
    if case in ("different", "panel"):
        def inspect_frame(*a, **kw):
            assert st.covenant_layers == {"远见": 91}
            raise NextStep()
        monkeypatch.setattr("agent.main.OcrDragShop", inspect_frame)
        with pytest.raises(NextStep):
            o._run_rest_turn(context, device, cfg)
        o.vision.read_covenant_bar.assert_called_once_with(context, image, k=1.)
        assert bridge.resume_from_ocr.call_count == int(case == "different")
    else:
        result = o._run_rest_turn(context, device, cfg)
        assert result["resumed_packet"] and not result["ready_clicked"] and not result["gestures"]
        assert o.vision.read_covenant_bar.call_count == int(case == "late-round")
        assert bridge.resume_from_ocr.call_count == 1 + int(case == "late-round")
    assert all(c.kwargs["read_covenants"] is False for c in o.vision.read_state.call_args_list)
    assert o.vision.read_state.call_count == 1 + int(case == "late-round")


def live_turn(demo, monkeypatch):
    t = make_turn(demo, monkeypatch)
    o, _, runner, _, _ = demo
    o._write_manual_control({**o.read_manual_control(), "force_continue": True})
    t._snapshot = Mock()
    t._resolve_unread = Mock(return_value=False)
    runner.rows = [dict(kind="sell", uid=109), dict(kind="freeze")]
    return t


def step(t):
    return t.step(t.actor, t.st, t.current(), t.locked, set(), "m10", t.same_rest)


def reading(name="深靛", **changes):
    return replace(DetailPanelReading(name, "operator", 1., panel_opened=True, elite=0,
                                      exact_title=True), **changes)


@pytest.mark.parametrize("same", [True, False])
def test_single_slot_fix_is_seen_by_next_rank_before_any_sale(demo, monkeypatch, same):
    t = live_turn(demo, monkeypatch)
    o = t.owner
    name = "慕斯" if same else "深靛"
    o.live_bench_meta[9] = dict(name="慕斯", elite=False, equips=["盟约之币"])
    old_board = dict(o.board_unit_records)
    t._read = Mock(return_value=reading(name, elite=1))
    step(t)
    assert t.actions == [] and not t.ended
    assert o.live_bench_slots == [(9, name)] and o.board_unit_records == old_board
    assert o.live_bench_meta[9]["elite"] and o.live_bench_meta[9]["inspect_status"] == "confirmed"
    observed = t.brain.observe(o, t.st, (), map_id="m10").identity(109)
    assert observed["name"] == name and observed["elite"] and bool(observed["items"]) == same
    assert t._read.call_count == 1
    assert not t.actor.method_calls
    o._self_heal_alphaark_state = Mock(side_effect=AssertionError("no whole-board scan"))
    demo[2].rows = [dict(kind="freeze")]
    step(t)
    assert t.actor.toggle_freeze.call_count == 1 and t._read.call_count == 1


@pytest.mark.parametrize("rd", [
    None, reading(name=None), reading("W", exact_title=False), reading(confidence=.83),
    reading(panel_opened=False), reading(elite=None), reading("新干员"),
    reading(kind="equipment"), reading(kind="summon"), reading(equips=["未知装备"]),
])
def test_unreadable_identity_skips_only_affected_actions(demo, monkeypatch, rd):
    t = live_turn(demo, monkeypatch)
    t._read = Mock(return_value=rd)
    step(t)
    assert t.actions == [] and not t.ended and t.owner.live_bench_slots == [(9, "慕斯")]
    assert not t.actor.method_calls
    step(t)
    assert t.brain.last_decision["rank"] == 2 and t._read.call_count == 1
    assert t.actor.toggle_freeze.call_count == 1
    assert not t.ended
    t.clear_review_memory()
    assert not t._unverified


def test_never_sell_a_corrected_replacement_on_a_second_contradiction(demo, monkeypatch):
    t = live_turn(demo, monkeypatch)
    t._read = Mock(side_effect=[reading(), reading("慕斯")])
    step(t)
    step(t)
    step(t)
    assert t.owner.live_bench_slots == [(9, "深靛")]
    assert t._read.call_count == 2 and t.actor.toggle_freeze.call_count == 1
    assert not t.ended


def test_unverified_bench_sale_never_substitutes_a_board_sale(demo, monkeypatch):
    t = live_turn(demo, monkeypatch)
    runner = demo[2]
    field_uid = t.brain.board_uid((3, 3))
    runner.rows = [dict(kind="sell", uid=109), dict(kind="sell", uid=field_uid), dict(kind="freeze")]
    t._read = Mock(return_value=None)
    step(t)
    step(t)
    assert t._read.call_count == 1
    assert t.brain.last_decision["rank"] == 3
    assert t.actor.toggle_freeze.call_count == 1 and not t.ended
    assert t.owner.board_unit_records[(3, 3)] == "拜松"
    # The guard never disables normal sales when the model independently
    # selects a known target on the next observation.
    runner.rows = [dict(kind="sell", uid=field_uid), dict(kind="sell", uid=109)]
    new = t.brain.observe(t.owner, t.st, (), map_id="m10")
    choice = t.brain.decide(new, t.st, blocked={("unverified", 109)})
    assert choice.kind == "sell" and choice.raw["uid"] == field_uid


@pytest.mark.parametrize("area", ["board", "equipment"])
def test_other_slot_repairs_keep_neighbor_records(demo, monkeypatch, area):
    t = live_turn(demo, monkeypatch)
    o = t.owner
    if area == "board":
        uid = t.brain.board_uid((3, 3))
        piece = dict(cell=[3, 3], name="拜松", uid=uid)
        rd = reading("慕斯", elite=1)
    else:
        piece = dict(slot=2, name="人事部记录", uid=302)
        rd = reading("盟约之币", kind="equipment", elite=None)
    assert t._review_identity(_IdentityReview("x", piece, area == "equipment", rd))
    if area == "board":
        assert o.board_unit_records == {(3, 3): "慕斯", (4, 3): "霜叶"}
        assert o.board_unit_meta[3, 3]["elite"]
    else:
        assert o._inspected_equip_cache[2].name == "盟约之币"
        assert o._equip_inspect_status[2] == "confirmed"
    assert not t.actor.method_calls


@pytest.mark.parametrize("case", ["manual", "disabled", "confirmed_summon", "switch", "locked"])
def test_respect_takeover_and_protected_cells(demo, monkeypatch, case):
    t = live_turn(demo, monkeypatch)
    p = dict(name="慕斯", uid=109, slot=9)
    o = t.owner
    if case == "manual":
        o._write_manual_control({**o.read_manual_control(), "paused": True})
    if case == "disabled":
        t.local_review = False
    if case == "locked":
        t.locked.add("bench")
    if case == "confirmed_summon":
        o.live_bench_summon_slots[9] = {"name": "召唤物"}
    if case == "switch":
        o._write_manual_control({**o.read_manual_control(), "force_continue": False})
    err = _IdentityReview("x", p, False, None if case == "switch" else reading())
    if case == "manual":
        from agent.actions import AutoInputStopped
        with pytest.raises(AutoInputStopped):
            t._review_identity(err)
    else:
        assert not t._review_identity(err)
    assert o.live_bench_slots == [(9, "慕斯")] and not t._unverified


@pytest.mark.parametrize("slot", ["unverified-board", "bench", "replaced", "clear"])
def test_time_limit_respects_same_board_quarantine_as_model_end(demo, monkeypatch, slot):
    t = live_turn(demo, monkeypatch)
    seat = t.brain.observe(t.owner, t.st, (), map_id="m10")
    uid = 109 if slot == "bench" else t.brain.board_uid((3, 3))
    p = seat.identity(uid)
    if slot != "clear":
        assert t._review_identity(_IdentityReview("x", p, False, None))
        if slot == "replaced":
            t.owner.board_unit_records[3, 3] = "慕斯"
            t.owner._set_board_unit_meta((3, 3), "慕斯", elite=False)
    t._reposition = Mock()
    assert t.finish_turn_under_budget(t.actor, t.st, t.current(), set(), "m10",
                                      t.same_rest, skip_reposition=False)
    assert t._reposition.call_count == int(slot != "unverified-board")
    if slot == "unverified-board":
        assert "跳过重排" in t.actions[-1]


@pytest.mark.parametrize("area", ["board", "bag", "bench"])
def test_reuse_exact_title_only_after_occupancy_and_patch_check(demo, monkeypatch, area):
    t = live_turn(demo, monkeypatch)
    img = np.random.default_rng(31).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    eq = area == "bag"
    p = dict(cell=[3, 3]) if area == "board" else dict(slot=2 if eq else 9)
    name = "盟约之币" if eq else "慕斯"
    rd = reading(name, kind="equipment" if eq else "operator", elite=None if eq else 0)
    inspect = Mock(return_value=rd)
    assert t._inspect_once(p, eq, img, inspect) == rd
    p["name"] = name
    assert t._inspect_once(p, eq, img.copy(), inspect) == rd
    assert inspect.call_count == 1
    t._inspect_once(p, eq, img // 2, inspect)
    assert inspect.call_count == 2
    t.reset_after_reconcile()
    t._inspect_once(p, eq, img // 2, inspect)
    assert inspect.call_count == 3
    t._inspect_once({**p, "name":"其它"}, eq, img // 2, inspect)
    assert inspect.call_count == 4
