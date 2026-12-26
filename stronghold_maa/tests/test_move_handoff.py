"""Use our actual controller ledger and a simulated successful drag with no receipt."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.main import StrongholdAgentController
from agent.packet_fast import BackgroundPacketBridge
from test_packet_ocr_review import _drag_attempt, _drag_review, game, sync


def prepare(g, kind):
    s = g.pf.state
    s.mode_id, s.my_seat = "mode_multi_abyss", 2
    s.is_rest_phase = s.roster_known = True
    g.control.update(control_unavailable=False, pause_before_ready=False)
    receipt = _drag_review(g, kind, moved=True)
    g.inspect.return_value = replace(g.inspect.return_value, elite=0, exact_title=True)
    owner = StrongholdAgentController()
    owner._play_mode = "coop"
    owner._watching_teammate = Mock(return_value=False)
    owner.vision, owner.geo = g.vis, g.owner.geo
    owner.inspect_point_via_detail = g.inspect
    owner.read_manual_control = lambda: dict(g.control)
    owner._save_live_preview = Mock()
    owner._save_ai_memory_snapshot = Mock()
    g.pf.owner = owner
    del g.pf.project_to_controller
    g.pf.project_to_controller(refresh_advisor=False)
    bridge = BackgroundPacketBridge(g.pf.source, owner=owner)
    owner._packet_bridge = bridge
    bridge.pf = g.pf
    bridge._seen_match_epoch = s.match_epoch
    return owner, bridge, receipt


def recover(g, bridge, owner, receipt):
    turn = (g.pf.state.match_epoch, g.pf.state.round_num)
    res = bridge._recover_turn(turn, g.pf.trace.degraded_reason, dict(failed_kind=receipt.kind, actions=[]))
    reached = []

    def first_step(context, device, cfg):
        reached.append((dict(owner.live_bench_slots), dict(owner.board_unit_records)))
        return {"ready_clicked": False, "actions": []}

    owner._execute_rest_turn_ocr_body = first_step
    owner._recover_packet_turn(None, g.actor.ctrl, {}, bridge, res)
    assert len(reached) == 1
    return reached[0]


@pytest.mark.parametrize("kind", ["deploy", "move", "recall"])
def test_confirmed_name_reaches_first_ocr_decision_before_packet_sync(game, kind):
    g = game
    owner, bridge, r = prepare(g, kind)
    initial = deepcopy((r.bench, r.board))
    assert _drag_attempt(g) == (False, False)
    assert g.pf.trace.ocr_receipts_confirmed == 1
    assert g.pf.trace.degraded_reason == "ocr_confirmed_waiting_sync"
    first = recover(g, bridge, owner, r)
    assert g.pf.state.last_seq == 628 and (g.pf.state.bench_units, g.pf.state.board_units) == initial
    assert g.pf.trace.action_acks_received == 0
    assert g.inspect.call_count == 1 and not g.retry.called
    actual = ({r.slot: r.name}, {}) if kind == "recall" else ({}, {r.target: r.name})
    assert first == actual


@pytest.mark.parametrize("case", [
    "title", "elite", "new-gear", "no-grade", "seat", "no-seat", "spectator", "cash", "stale",
    "manual", "paused", "no-read", "inspect-off", "manual-bench", "manual-board", "untrusted",
    "source", "target", "summon", "uncertain", "new-hand", "old-cell", "rejected", "other",
])
def test_handoff_never_replaces_conflicting_or_newer_evidence(game, case):
    g = game
    owner, b, r = prepare(g, "deploy")
    st = g.pf.state
    details = {
        "title": dict(exact_title=False), "elite": dict(elite=1), "new-gear": dict(equips=["小鼓"]),
        "no-grade": dict(elite=None),
    }
    g.inspect.return_value = replace(g.inspect.return_value, **details.get(case, {}))
    _drag_attempt(g)
    turn = (st.match_epoch, st.round_num)
    b._recover_turn(turn, g.pf.trace.degraded_reason, dict(failed_kind=r.kind, actions=[]))
    if case == "seat":
        st.my_seat = 3
    if case == "no-seat":
        st.my_seat = None
    if case == "spectator":
        st.is_spectating = True
    if case == "cash":
        st.money += 1
    if case == "stale":
        st.last_seq += 1
    if case == "manual":
        g.control["pending_commands"] = ["cancel"]
    if case == "paused":
        g.control["paused"] = True
    if case == "no-read":
        g.control["control_unavailable"] = True
    if case == "inspect-off":
        g.control["click_inspect_uncertain"] = False
    if case.startswith("manual-"):
        owner._override_locked_fields.add(case.split("-")[1])
    if case == "untrusted":
        owner.live_bench_meta[1]["source"] = "manual"
    if case == "source":
        owner.live_bench_slots = [(1, "拜松")]
    if case == "target":
        owner.occupied_board_cells.add(r.target)
    if case == "summon":
        owner.live_bench_summon_slots[1] = dict(name=r.name)
    if case == "uncertain":
        owner.live_bench_meta[1]["uncertain"] = True
    if case == "new-hand":
        st.bench_units[3] = dict(name="拜松", slot=3)
    if case == "old-cell":
        st.board_units[(1, 1)] = dict(name="角峰")
    if case == "rejected":
        r.rejected = True
    if case == "other":
        b._recovery_kind = "buy"
    before = deepcopy((owner.live_bench_slots, owner.board_unit_records, owner.occupied_board_cells))
    with b.suspend_projection_for_ocr():
        assert b._ocr_position is None
        assert (owner.live_bench_slots, owner.board_unit_records, owner.occupied_board_cells) == before
    assert g.pf._verified_move is None


@pytest.mark.parametrize("kind", ["deploy", "move", "recall"])
def test_confirmation_preserves_gear_and_is_not_replayed_on_heartbeat(game, kind):
    g = game
    owner, b, r = prepare(g, kind)
    src = r.bench[r.slot] if kind == "deploy" else r.board[r.origin]
    gear = [dict(name="不退者之盾", elite=True)]
    src.update(elite=True, equips=["不退者之盾"], equip_items=gear)
    g.pf.project_to_controller(refresh_advisor=False)
    g.inspect.return_value = replace(g.inspect.return_value, elite=1, equips=["不退者之盾"])
    _drag_attempt(g)
    first = recover(g, b, owner, r)
    assert b._ocr_position is r
    if kind != "recall":
        info = owner.board_unit_meta[r.target]
        assert not info.get("facing") and r.target in owner.occupied_board_cells
    else:
        info = owner.live_bench_meta[r.slot]
        assert r.slot in owner._last_detected_bench_occ
        assert [v.name for v in owner._last_bench_readings if v.occupied] == [r.name]
    assert info["equip_items"] == gear and info["elite"] and info["source"] == "ocr_move"
    info["local_change"] = True
    assert recover(g, b, owner, r) == first
    assert info["local_change"] and g.pf._verified_move is None
    g.batches.append([sync(629, source_msg=310)])
    b._poll_once_locked()
    assert (dict(owner.live_bench_slots), owner.board_unit_records) == first
    b.pf.state.is_battle = True
    b._handle_round_or_match_transition([])
    assert b._ocr_position is None and not b.recovery_current((r.epoch, r.round))


def test_newer_same_round_snapshot_must_include_verified_destination(game):
    g = game
    owner, b, r = prepare(g, "deploy")
    _drag_attempt(g)
    recover(g, b, owner, r)
    turn = (r.epoch, r.round)
    for seq, arrived in ((629, False), (630, True)):
        ev = sync(seq, mode_id="mode_multi_abyss", my_seat=2, seat=2, round_num=r.round,
                  money=4, level=5, is_ready=False, is_battle=False, is_rest_phase=True,
                  roster_known=True, inventory_observed=True, source_msg=306, equip_bag=[],
                  shop_cards=[dict(slot=3, kind="operator", name="铃兰", price=3)],
                  units=[dict(name=r.name, col=5, row=3, facing="up")] if arrived else [],
                  bench=[] if arrived else list(r.bench.values()))
        g.batches.append([ev])
        b._poll_once_locked()
        assert owner.board_unit_records.get(r.target) == r.name
        sc = g.pf.state.to_live_screen_state()
        sc.shop_expanded = True
        assert b.resume_from_ocr(turn, sc) == arrived
    assert owner.board_unit_meta[r.target]["source"] == "packet_fast"
    assert not b.recovery_current(turn) and b._ocr_position is None


@pytest.mark.parametrize("kind", ["deploy", "recall", "move"])
def test_one_memory_update_and_no_extra_accounting_for_final_layout_moves(game, kind):
    g = game
    owner, bridge, r = prepare(g, kind)
    _drag_attempt(g)
    g.pf.brain = Mock(is_alphaark=True, board_uid=lambda c: 200 + 7 * c[1] + c[0])
    if kind != "move":
        g.pf._verified_move.choice = Mock(raw={"uid": 101 if kind == "deploy" else 217})
    owner._save_ai_memory_snapshot.reset_mock()
    first = recover(g, bridge, owner, r)
    assert first == recover(g, bridge, owner, r)
    owner._save_ai_memory_snapshot.assert_called_once()
    if kind == "deploy":
        g.pf.brain.record.assert_called_once_with("field", uid=101, dest=226)
    elif kind == "recall":
        g.pf.brain.record.assert_called_once_with("bench", uid=217, dest=101)
    else:
        g.pf.brain.record.assert_not_called()
    assert g.pf.trace.action_acks_received == 0 and g.pf.trace.ocr_receipts_confirmed == 1


@pytest.mark.parametrize("fault", ["incomplete", "wrong", "late", "ready", "round"])
def test_no_shadow_on_unfinished_or_superseded_move(game, fault):
    g = game
    owner, bridge, r = prepare(g, "deploy")
    if fault == "wrong":
        g.inspect.return_value = replace(g.inspect.return_value, name="伺夜")
    if fault == "incomplete":
        g.vis.scan_board.return_value.scores = {}
    _drag_attempt(g)
    if fault in ("wrong", "incomplete"):
        assert not g.pf.trace.ocr_receipts_confirmed and g.pf._verified_move is None
        return
    st = g.pf.state
    bridge._recover_turn((r.epoch, r.round), g.pf.trace.degraded_reason, dict(failed_kind=r.kind, actions=[]))
    if fault == "ready":
        st.is_ready = True
    if fault == "round":
        st.round_num += 1
    if fault == "late":
        st.bench_units = {}
        st.board_units[r.target] = dict(name=r.name, facing="left")
        g.pf.project_to_controller(refresh_advisor=False)
    with bridge.suspend_projection_for_ocr():
        assert bridge._ocr_position is None
    if fault == "late":
        assert owner.board_unit_meta[r.target]["source"] == "packet_fast"
        assert owner.board_unit_meta[r.target]["facing"] == "left"
    else:
        assert dict(owner.live_bench_slots).get(1) == r.name
