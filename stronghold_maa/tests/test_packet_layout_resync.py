"""Layout recovery against a simulated packet source and a camera. No real input."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace as Box
from unittest.mock import Mock

import numpy as np
import pytest

from agent import packet_ocr_review
from agent.geometry import StrongholdGeometry
from agent.coop_support import CoopPrepBudget
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import BackgroundPacketBridge
from agent.packet_layout import LayoutProbe, LayoutStep, independent_step
from agent.packet_receipts import PendingReceipt
from test_alphaark_live import demo, game
from test_coop_prep_budget import clock
from test_fast_buy_confirmation import purchase


def piece(uid, cell, facing="right", name="卡达"):
    result = dict(entity_id=uid, name=name, elite=False, equip_items=[], is_summon=False)
    if isinstance(cell, tuple):
        return dict(result, col=cell[0], row=cell[1], facing=facing)
    return dict(result, slot=cell, occupied=True)


def snapshot(seq=404, *, first=True, second=True, **data):
    fields = dict(my_seat=4, seat=4, source_msg=328, action="layout", incremental=False,
                  roster_known=True, is_rest_phase=True, is_battle=False, layout_observed=True,
                  units=[piece(10, (3, 1) if first else (1, 1)),
                         piece(20, (2, 2) if second else (4, 2), "up" if second else "left")],
                  bench=[piece(30, 8)], equip_bag=[])
    fields.update(data)
    return PacketEvent(seq=seq, ts=11., kind="action_ack", payload=fields)


def start(monkeypatch, *, plan=True):
    g = purchase(monkeypatch, promo=False)
    pf = g.pf
    st = pf.state
    st.prep_budget = CoopPrepBudget(14, 10., st.match_epoch, 4)
    st.shop_expanded = False
    st._apply_board_list(snapshot(first=False, second=False).payload["units"])
    st._apply_bench_list([piece(30, 8)])
    g.r = PendingReceipt(st, "layout", origin=(1, 1), target=(3, 1), name="卡达", facing="right")
    if plan:
        g.r.next_layout_step = LayoutStep((4, 2), (2, 2), "up", 0)
    g.actor.ctrl.post_screencap.return_value.wait.return_value = Box(
        succeeded=True, get=lambda: np.ones((720, 1280, 3), dtype=np.uint8))
    g.owner.geo = g.owner.vision.geo = StrongholdGeometry(Path(__file__).resolve().parents[2] / "stronghold_rl_ai/data")
    v = g.owner.vision
    v.same_frame_ocr.side_effect = lambda *_: nullcontext()
    v.has_ready_button_fast.return_value = True
    v.is_rest_ui_ready_fast.return_value = (True, False)
    v.find_facing_cancel_button_fast.return_value = v.read_equip_replace_cancel.return_value = None
    v._has_free_pick_prices.return_value = v.has_detail_panel.return_value = False
    v.is_shop_expanded.return_value = v.is_shop_expanded_fast.return_value = False
    v.has_facing_prompt.return_value = False
    v.read_money.return_value = 8
    v.read_state.return_value = Box(is_rest_phase=True, round_num=14, is_battle=False, is_ready=False,
                                    in_promo_pick=False)
    g.actor.reposition_board_unit.side_effect = lambda *a, **kw: g.batches.append([snapshot()])
    g.v = v
    return g


def wait(g, *, retries=1):
    return g.pf._wait_ack_with_retry(
        401, "换位", g.retry, receipt=g.r, retries=retries, pause_on_timeout=False,
        on_status=g.log.append, stop_event=g.stop, facing_target=(3, 1, "right"),
    )


def preview(seq=402):
    return PacketEvent(seq=seq, ts=10.2, kind="board_sync", payload=dict(
        source_msg=327, units=snapshot(second=False).payload["units"], roster_known=True,
        incremental=False))


@pytest.mark.parametrize("with_preview", [True, False], ids=["preview", "no-preview"])
@pytest.mark.parametrize("coop", [True, False])
def test_independent_planned_move_recovers_both_positions(monkeypatch, with_preview, coop):
    g = start(monkeypatch)
    if with_preview:
        g.batches.append([preview()])
    if not coop:
        g.pf.state.mode_id = "mode_single"
    assert wait(g) == (True, False)
    g.actor.reposition_board_unit.assert_called_once_with(4, 2, 2, 2, "up", shop_expanded=False, unit_name="卡达")
    g.owner.inspect_point_via_detail.assert_not_called()
    g.v.scan_board.assert_not_called()
    assert g.v.read_state.call_args.kwargs["controls_only"]
    assert g.v.read_state.call_args.kwargs["read_shop"] is False
    g.v.read_money.assert_called_once()
    g.retry.assert_not_called()
    trace = g.pf.trace
    assert trace.layout_probes == trace.layout_resyncs == 1
    assert not trace.ack_timeouts and not trace.degraded_reason
    assert g.clock.monotonic() < 11.5
    assert g.pf.state.board_entity_ids == {(3, 1): 10, (2, 2): 20}
    assert g.pf.state.money == 8 and g.pf._last_confirmed_inventory is None
    pos, dirs, pending, buffered = {}, {}, {0, 1}, {0}
    assert g.pf._commit_probe_step(g.r, pos, dirs, pending, buffered, [])
    assert pos == {0: (2, 2)} and dirs == {0: "up"} and pending == {1} and not buffered


def test_second_move_alone_does_not_ack_the_first(monkeypatch):
    g = start(monkeypatch)
    g.actor.reposition_board_unit.side_effect = lambda *a, **kw: g.batches.append([snapshot(first=False)])
    assert wait(g) == (False, False)
    assert not g.r.layout_probe.original_done and g.r.layout_probe.confirmed
    assert not g.pf.trace.degraded_reason
    pending = {0, 1}
    assert g.pf._commit_probe_step(g.r, {}, {}, pending, set(), [])
    assert pending == {1}
    assert g.pf.state.board_entity_ids == {(1, 1): 10, (2, 2): 20}
    g.retry.assert_not_called()


@pytest.mark.parametrize("case", ["late", "immediate", "detail", "late-detail"])
def test_late_receipt_or_detail_during_local_check(monkeypatch, case):
    g = start(monkeypatch)
    original = snapshot(second=False)
    if case == "immediate":
        g.batches.append([original])
    elif case == "late":
        def money(*a, **kw):
            g.batches.append([original])
            return 8
        g.v.read_money.side_effect = money
    else:
        g.v.has_detail_panel.side_effect = [True, True, False, False]
        if case == "late-detail":
            g.actor.dismiss_detail_safe.side_effect = lambda *a, **kw: g.batches.append([original])
    assert wait(g) == (True, False)
    assert g.actor.dismiss_detail_safe.call_count == int("detail" in case)
    if "detail" in case:
        occupied = g.actor.dismiss_detail_safe.call_args.args[0]
        assert {(1, 1), (3, 1), (4, 2)} <= occupied
    assert g.actor.reposition_board_unit.call_count == int(case == "detail")
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()


@pytest.mark.parametrize("case", [
    "no-ack", "preview", "foreign", "seat-lost", "replayed", "incomplete", "no-marker",
    "wrong-uid", "unknown-id", "stale", "only-first", "wrong-facing", "untyped", "partial",
    "wrong-turn", "reject", "missing-member", "blocked", "later-preview", "later-conflict",
    "phase", "wrong-bag", "typed-buy", "no-facing", "bad-cell", "later-unobserved",
])
def test_probe_never_accepts_a_stale_or_ambiguous_result(monkeypatch, case):
    g = start(monkeypatch)
    x = snapshot()
    p = x.payload
    batch = [x]
    if case == "no-ack":
        batch = []
    elif case == "preview":
        batch = [preview(405)]
    elif case == "foreign":
        p["seat"] = 2
    elif case == "seat-lost":
        p.pop("my_seat")
    elif case == "replayed":
        batch = [snapshot(401)]
    elif case == "incomplete":
        p["layout_observed"] = False
    elif case == "no-marker":
        p.pop("layout_observed")
    elif case == "wrong-uid":
        p["units"][0]["entity_id"], p["units"][1]["entity_id"] = 20, 10
    elif case == "unknown-id":
        p["unknown_ids"] = {"chess": [2]}
    elif case == "stale":
        batch = [snapshot(first=False, second=False)]
    elif case == "only-first":
        batch = [snapshot(second=False)]
    elif case == "wrong-facing":
        p["units"][1]["facing"] = "down"
    elif case == "untyped":
        p.pop("source_msg")
    elif case == "partial":
        p["incremental"] = True
    elif case == "wrong-turn":
        p["round_num"] = 13
    elif case == "reject":
        p["ok"] = False
    elif case == "missing-member":
        p["bench"] = []
    elif case == "blocked":
        p["is_ready"] = True
    elif case == "later-preview":
        batch.append(preview(405))
    elif case == "later-conflict":
        batch.append(snapshot(405, first=False, second=False))
    elif case == "phase":
        p["is_battle"] = True
    elif case == "wrong-bag":
        p["equip_bag"] = [dict(name="坚守盾牌", slot=4)]
    elif case == "no-facing":
        p["units"][0].pop("facing")
    elif case == "bad-cell":
        p["units"][0]["col"] = "3"
    elif case == "later-unobserved":
        batch.append(PacketEvent(seq=405, ts=11.1, kind="action_ack",
                                 payload=dict(source_msg=328, action="layout", seat=4,
                                              my_seat=4, layout_observed=False)))
    elif case == "typed-buy":
        p["action"] = "buy"
    g.actor.reposition_board_unit.side_effect = lambda *a, **kw: g.batches.append(batch)
    assert wait(g) == (False, False)
    assert g.pf.trace.layout_probes == 1 and not g.pf.trace.layout_resyncs
    assert not g.r.can_retry(g.pf.state)
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()
    g.actor.reposition_board_unit.assert_called_once()
    assert g.clock.monotonic() < 12.5


@pytest.mark.parametrize("case", [
    "stopped", "manual", "command", "opted-out", "no-control", "no-force", "preview-mode",
    "replay", "spectator", "battle", "ready", "decision", "popup", "unknown-budget",
    "deadline", "source-dead", "duplicate", "wrong-money", "open", "wheel", "sell",
    "free-card", "old-frame", "occluded", "disappeared", "new-control", "after-check",
    "unclear", "same-entity", "summon", "prior-aim", "old-seat", "new-match",
])
def test_no_recovery_gesture_during_unsafe_input(monkeypatch, case):
    g = start(monkeypatch)
    st = g.pf.state
    if case == "manual":
        g.control["paused"] = True
    if case == "command":
        g.control["pending_commands"] = ["stop"]
    if case == "opted-out":
        g.control["click_inspect_uncertain"] = False
    if case == "no-control":
        g.control["control_unavailable"] = True
    if case == "no-force":
        g.control["force_continue"] = False
    if case == "stopped":
        g.stop.set()
    if case == "preview-mode":
        g.actor.dry_run = True
    if case == "replay":
        g.pf.source.status = lambda: PacketIngestStatus(state="active_plaintext", source_kind="replay_file")
    if case == "spectator":
        st.is_spectating = True
    if case == "battle":
        st.is_battle = True
    if case == "ready":
        st.is_ready = True
    if case == "decision":
        st.decision_active = True
    if case == "popup":
        st.in_promo_pick = True
    if case == "unknown-budget":
        st.prep_budget.known_start = False
    if case == "deadline":
        st.prep_budget.started_mono -= 200
    if case == "source-dead":
        g.pf.source.is_eof = lambda: True
    if case == "duplicate":
        g.pf._layout_probe_turn = (st.match_epoch, st.round_num, st.my_seat)
    if case == "wrong-money":
        g.v.read_money.return_value = 7
    if case == "open":
        g.v.is_shop_expanded.return_value = True
    if case == "wheel":
        g.v.find_facing_cancel_button_fast.return_value = (505, 370)
        g.v.has_detail_panel.return_value = True
    if case == "sell":
        g.v.has_facing_prompt.return_value = True
    if case == "free-card":
        g.v._has_free_pick_prices.return_value = True
    if case == "old-frame":
        g.v.read_state.return_value.round_num = 13
    if case == "occluded":
        g.v.read_equip_replace_cancel.return_value = (1, 2)
    if case == "disappeared":
        g.actor.ctrl.post_screencap.return_value.wait.return_value = Box(succeeded=False)
    if case == "new-control":
        g.v.read_money.side_effect = lambda *a, **kw: g.control.update(paused=True) or 8
    if case == "after-check":
        g.v.read_money.side_effect = lambda *a, **kw: g.batches.append([snapshot(is_battle=True)]) or 8
    if case == "unclear":
        g.v.has_detail_panel.side_effect = [True, False]
    if case == "same-entity":
        st.board_entity_ids[4, 2] = 10
    if case == "summon":
        st.summon_board_cells[2, 2] = "卡达·召唤物"
    if case == "prior-aim":
        g.r.aim_sent = True
    if case == "old-seat":
        st.my_seat = 3
    if case == "new-match":
        st.match_epoch += 1
    assert not g.pf._try_layout_probe(401, g.r, stop_event=g.stop, on_status=g.log.append)
    g.actor.reposition_board_unit.assert_not_called()
    g.actor.dismiss_detail_safe.assert_not_called()
    assert not g.pf.trace.layout_probes


@pytest.mark.parametrize("ack", [False, True])
def test_only_once_when_no_remaining_plan_and_client_sent_layout(monkeypatch, ack):
    g = start(monkeypatch, plan=False)
    g.batches.append([preview()])
    g.actor.reposition_board_unit.side_effect = lambda *a, **kw: (
        g.batches.append([snapshot(second=False)]) if ack else None)
    assert wait(g) == (ack, False)
    g.actor.reposition_board_unit.assert_called_once_with(4, 2, 4, 2, "left", shop_expanded=False, unit_name="卡达")
    assert g.pf.trace.layout_resyncs == int(ack)
    g.retry.assert_not_called()


@pytest.mark.parametrize("kind", ["buy", "sell", "sell_equip", "refresh", "upgrade", "equip", "freeze"])
def test_move_never_refreshes_wallet_or_settles_a_trade(monkeypatch, kind):
    g = start(monkeypatch)
    st = g.pf.state
    r = PendingReceipt(st, kind, slot=8)
    before = deepcopy((st.shop_cards, st.money, st.level, st.upgrade_cost))
    assert not LayoutProbe.prepare(r, st, None)
    st.apply_event(snapshot())
    assert not r.matches(snapshot(), st)
    assert (st.shop_cards, st.money, st.level, st.upgrade_cost) == before
    g.actor.reposition_board_unit.assert_not_called()


def test_planner_avoids_uncertain_cells_blockers_pinned_units_and_summons(monkeypatch):
    g = start(monkeypatch)
    r = g.r
    pos = {0: (1, 1), 1: (4, 2)}
    allowed = lambda *_: True
    for blocked in ((1, 1), (3, 1), (6, 1), (4, 2)):
        r.summons = {(6, 1): "卡达·召唤物"}
        assert independent_step(r, pos, {1: (blocked, "left")}, {0, 1}, {blocked}, allowed) is None
    targets = {1: ((2, 2), "up")}
    assert not independent_step(r, pos, targets, {1}, {(5, 1)}, allowed)
    assert not independent_step(r, pos, targets, {1}, set(), lambda *_: False)
    assert not independent_step(r, pos, targets, {1}, set(), allowed, pinned={1})
    assert independent_step(r, pos, targets, {1}, set(), allowed) == LayoutStep((4, 2), (2, 2), "up", 1)
    assert independent_step(r, pos, {1: ((4, 2), "right")}, {1}, set(), allowed) == LayoutStep(
        (4, 2), (4, 2), "right", 1)


def bridge_recovery(g, *, kind="layout"):
    b = BackgroundPacketBridge(g.pf.source, owner=g.owner, on_status=g.log.append)
    b.pf = g.pf
    st = g.pf.state
    b._seen_match_epoch = st.match_epoch
    turn = (st.match_epoch, st.round_num)
    g.pf._pending_move = g.r
    res = b._recover_turn(turn, "ack_timeout", dict(failed_kind=kind, actions=[]))
    assert res["layout_recovery"] == (kind in ("layout", "bench"))
    screen = st.to_live_screen_state()
    screen.shop_expanded = True
    return b, turn, screen


def feed(b, *events):
    b.pf._consume_events(list(events))
    b._handle_round_or_match_transition(list(events))


@pytest.mark.parametrize("case", [
    "matched", "late-after-probe", "preview-only", "other-seat", "old", "missing", "wrong-actor",
    "wrong-balance", "stale", "intervening", "shop-mismatch", "paused", "wrong-kind", "not-suspended",
    "incomplete", "manual-ready", "probe-target-not-met", "mixed", "out-of-turn",
])
def test_late_layout_handoff_requires_both_packet_and_local_hud(monkeypatch, case):
    g = start(monkeypatch)
    if case in ("late-after-probe", "probe-target-not-met"):
        g.r.layout_probe = LayoutProbe.prepare(g.r, g.pf.state, g.r.next_layout_step)
    b, turn, screen = bridge_recovery(g, kind="sell" if case == "wrong-kind" else "layout")
    ack = snapshot(second=case == "late-after-probe")
    if case == "preview-only":
        ack = preview()
    elif case == "other-seat":
        ack.payload["seat"] = 2
    elif case == "old":
        ack = snapshot(401, second=False)
    elif case == "missing":
        ack.payload.pop("units")
    elif case == "wrong-actor":
        ack.payload["units"][0]["entity_id"] = 55
    elif case == "wrong-balance":
        screen.money = 5
    elif case == "shop-mismatch":
        screen.shop_cards.pop(4)
    elif case == "paused":
        g.control["paused"] = True
    elif case == "manual-ready":
        g.control["pause_before_ready"] = True
    elif case == "incomplete":
        ack.payload["layout_observed"] = False
    elif case == "out-of-turn":
        ack.payload["round_num"] = 15
    with b.suspend_projection_for_ocr() if case != "not-suspended" else nullcontext():
        feed(b, ack)
        if case == "stale":
            g.clock.sleep(9.)
        elif case == "intervening":
            feed(b, preview(405))
        elif case == "mixed":
            feed(b, snapshot(seq=405, first=False, second=False))
        expected = case in ("matched", "late-after-probe")
        assert b.resume_from_ocr(turn, screen) is expected
        if expected:
            assert not b.recovery_current(turn) and g.pf._pending_move is None
            assert not b.resume_from_ocr(turn, screen)
        g.owner.inspect_point_via_detail.assert_not_called()
        g.actor.reposition_board_unit.assert_not_called()


def test_unsent_drag_can_close_plain_detail_without_second_move(monkeypatch):
    g = start(monkeypatch, plan=False)
    g.v.has_detail_panel.side_effect = [True, True, True, False]
    assert not g.pf._try_layout_probe(401, g.r, stop_event=g.stop, on_status=g.log.append)
    assert g.r.detail_closed
    g.actor.dismiss_detail_safe.assert_called_once()
    g.actor.reposition_board_unit.assert_not_called()
    g.retry.assert_not_called()
    assert g.pf.trace.layout_probes == 0
    assert g.pf.state.board_entity_ids == {(1, 1): 10, (4, 2): 20}


def test_preview_does_not_change_the_controller_ledger(monkeypatch):
    g = start(monkeypatch, plan=False)
    g.batches.append([preview()])
    g.actor.reposition_board_unit.side_effect = None
    before = deepcopy(g.pf.state.board_units)
    assert wait(g) == (False, False)
    assert g.r.client_layout_seen and not g.r.can_retry(g.pf.state)
    assert g.pf.state.last_seq == 402 and g.pf.state.board_units == before
    assert g.pf.state.board_entity_ids == {(1, 1): 10, (4, 2): 20}
    assert not g.pf.trace.layout_resyncs


def test_preview_that_moves_someone_else_cannot_authorize_a_gesture(monkeypatch):
    g = start(monkeypatch)
    ev = preview()
    ev.payload["units"][0]["entity_id"] = 11
    assert not g.r.matches(ev, g.pf.state)
    assert not LayoutProbe.prepare(g.r, g.pf.state, g.r.next_layout_step)


@pytest.mark.parametrize("kind", ["deploy", "recall", "turn"])
def test_resume_with_real_entity_ids_and_a_same_name_copy(monkeypatch, kind):
    g = start(monkeypatch)
    st = g.pf.state
    step = g.r.next_layout_step
    if kind == "deploy":
        r = PendingReceipt(st, "layout", slot=8, target=(3, 1), facing="down", name="卡达")
        ack = snapshot(first=False, bench=[])
        ack.payload["units"].append(piece(30, (3, 1), "down"))
    elif kind == "recall":
        r = PendingReceipt(st, "bench", origin=(1, 1), slot=2, name="卡达")
        ack = snapshot(units=[piece(20, (2, 2), "up")], bench=[piece(10, 2), piece(30, 8)])
    else:
        r = PendingReceipt(st, "layout", origin=(1, 1), target=(1, 1), facing="down", name="卡达")
        ack = snapshot(units=[piece(10, (1, 1), "down"), piece(20, (2, 2), "up")])
    r.layout_probe = LayoutProbe.prepare(r, st, step)
    assert r.layout_probe
    st.apply_event(ack)
    assert r.matches(ack, st)


@pytest.mark.parametrize("missing", [False, True])
def test_native_layout_completeness_is_computed_before_projection(missing):
    import struct
    from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder, StrongholdChessCatalog
    from test_stronghold_proto import _build_354_payload

    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    rows = [(30, 4, 6, 1, 0), (31, 0, 0, 0, 0)]
    inv = _build_354_payload(ack_seq=7, seat=1, hp=18, round_num=1, level=1, gold=2, price=5,
                             offers=[(1, 2, 0, 0)], chars=[(30, 0, []), (31, 0, [])],
                             items=[], units=rows, bond_ids=cat.bond_identifiers)
    fresh = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=354, data=inv, role="battle"))[0][1]
    assert fresh["inventory_observed"] and fresh["money"] == 2
    rows[0] = (30, 3, 7, 2, 0)
    if missing:
        rows.pop()
    layout = struct.pack("!BH", 1, len(rows)) + b"".join(struct.pack("!IhhBB", *row) for row in rows)
    ack = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=328,
                                    data=layout + b"\0\0", role="battle"))[0][1]
    assert ack["layout_observed"] is not missing
    assert not {"money", "level", "upgrade_cost", "shop_cards", "inventory_observed"}.intersection(ack)


@pytest.mark.parametrize("case", ["late", "ordinary", "trade"])
def test_packet_ocr_settings_do_not_start_a_full_move_scan(monkeypatch, case):
    from agent.main import StrongholdAgentController

    g = start(monkeypatch)
    b, turn, _ = bridge_recovery(g, kind="sell" if case == "trade" else "layout")
    o = StrongholdAgentController()
    o.read_manual_control = lambda: g.control
    o._execute_rest_turn_ocr_body = Mock(return_value={"actions": []})
    cfg = {"alphaark_auto_reconcile": True}
    res = b._recover_turn(turn, "ack_timeout", {"actions": []})
    if case == "late":
        feed(b, snapshot(second=False))
    o._recover_packet_turn(object(), g.actor.ctrl, cfg, b, res)
    used = o._execute_rest_turn_ocr_body.call_args.args[2]
    assert used["alphaark_auto_reconcile"] is (case == "trade")
    assert bool(used.get("_packet_layout_recovery")) is (case != "trade")
    assert cfg == {"alphaark_auto_reconcile": True}


@pytest.mark.parametrize("mode", ["both", "only-second", "normal", "lost", "manual-during-drag"])
def test_full_model_layout_plan_consumes_each_proven_move_once(monkeypatch, mode):
    g = start(monkeypatch)
    pf, st = g.pf, g.pf.state
    st.map_id = "m04"
    st.theme = "terminal"
    tiles = [(1, 1, "ground"), (3, 1, "ground"), (4, 2, "ground"), (2, 2, "ground")]
    seat = Box(
        state={"round": 14, "tiles": tiles},
        pieces={1: dict(name="卡达", cell=(1, 1), dir="right"),
                2: dict(name="卡达", cell=(4, 2), dir="left")},
    )
    pf.brain = Mock(is_alphaark=True)
    pf.brain.observe.return_value = seat
    pf.brain.layout.return_value = dict(plan=[dict(uid=1, cell=(3, 1), dir="right"),
                                              dict(uid=2, cell=(2, 2), dir="up")])
    pf.project_to_controller.side_effect = lambda **kw: st.to_live_screen_state()
    gestures = []

    def drag(x, y, dx, dy, facing, **kw):
        assert not kw["shop_expanded"]
        gestures.append(((x, y), (dx, dy), facing))
        if len(gestures) == 1:
            if mode == "normal":
                g.batches.append([snapshot(402, second=False)])
            elif mode != "only-second":
                g.batches.append([preview()])
        elif len(gestures) == 2:
            if mode == "manual-during-drag":
                g.control["paused"] = True
            if mode != "lost":
                g.batches.append([snapshot(404, first=mode != "only-second")])
        elif len(gestures) == 3 and mode == "only-second":
            g.batches.append([snapshot(405)])
        else:
            pytest.fail(f"unexpected extra move {gestures}")

    g.actor.reposition_board_unit.side_effect = drag
    actions = []
    _, ok, paused = pf._reposition_alphaark_board_packet_fast(
        st.to_live_screen_state(), actions, dry_run=False, ack_retries=1, pause_on_timeout=True,
        stop_event=g.stop, on_status=g.log.append,
    )
    first, second = ((1, 1), (3, 1), "right"), ((4, 2), (2, 2), "up")
    assert gestures == [first, second] + ([first] if mode == "only-second" else [])
    assert not paused
    assert ok is (mode not in ("lost", "manual-during-drag"))
    if ok:
        assert st.board_entity_ids == {(3, 1): 10, (2, 2): 20}
        assert not pf.trace.degraded_reason
    assert pf.trace.layout_probes == int(mode != "normal")
    assert pf.trace.layout_resyncs == int(mode in ("both", "only-second"))
    g.owner.inspect_point_via_detail.assert_not_called()
    g.actor.click_ready.assert_not_called()


def test_reconnect_never_persists_a_preview_or_inferred_empty_slot():
    import struct
    from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder, StrongholdChessCatalog
    from test_stronghold_proto import _build_354_payload

    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)

    def send(msg, data):
        direction = "c2s" if msg == 327 else "s2c"
        return dec.feed_frame(ProtoFrame(ts_ms=1000, dir=direction, msg=msg, data=data, role="battle"))

    def wire(rows):
        return b"".join(struct.pack("!IhhBB", *row) for row in rows)

    before = [(30, 4, 6, 1, 0), (31, 0, 0, 0, 0)]
    send(354, _build_354_payload(ack_seq=7, seat=1, hp=18, round_num=1, level=1, gold=2, price=5,
                                 offers=[(1, 2, 0, 0)], chars=[(30, 0, []), (31, 0, [])],
                                 items=[], units=before, bond_ids=cat.bond_identifiers))
    assert dec._export_flow_context()["layout"] == list(map(list, before))
    after = [(30, 3, 7, 2, 0), before[1]]
    preview_events = send(327, bytes([0, 0, 2]) + wire(after))
    assert preview_events[0][1]["units"][0]["col"] == 4
    assert dec._export_flow_context()["layout"] == list(map(list, before))
    send(328, struct.pack("!BH", 1, 1) + wire(after[:1]) + b"\0\0")
    assert dec._export_flow_context()["layout"] == list(map(list, before))
    send(328, struct.pack("!BH", 1, 2) + wire(after) + b"\0\0")
    assert dec._export_flow_context()["layout"] == list(map(list, after))


def test_probe_timeout_then_late_reply_updates_live_ledger_once(monkeypatch):
    g = start(monkeypatch)
    g.actor.reposition_board_unit.side_effect = None
    g.batches.append([preview()])
    assert wait(g) == (False, False)
    assert g.pf._pending_move is g.r and g.pf._verified_move is None
    b, turn, screen = bridge_recovery(g)
    with b.suspend_projection_for_ocr():
        feed(b, snapshot())
        assert b.resume_from_ocr(turn, screen)
        assert g.pf._pending_move is None and not b.resume_from_ocr(turn, screen)
    assert g.pf.state.board_entity_ids == {(3, 1): 10, (2, 2): 20}
    assert g.actor.reposition_board_unit.call_count == 1
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()


def test_ocr_recovery_skips_roster_entry_and_reconciliation(clock, demo, monkeypatch):
    from agent.alphaark_runtime import AlphaArkError
    from test_coop_prep_budget import setup_live

    o, device, cfg, bridge, _ = setup_live(demo, monkeypatch, 10)
    cfg.update(_packet_layout_recovery=True, alphaark_auto_reconcile=False,
               _packet_recovery_locks=("board",))
    o._recover_missing_roster = Mock(side_effect=AssertionError("unexpected roster scan"))
    o._inspect_uncertain_board_cells = Mock(side_effect=AssertionError("unexpected board scan"))
    step = Mock(side_effect=AlphaArkError("测试"))
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.step", step)
    with pytest.raises(AlphaArkError, match="测试"):
        o._run_rest_turn(object(), device, cfg)
    step.assert_called_once()
    o._recover_missing_roster.assert_not_called()
    o._inspect_uncertain_board_cells.assert_not_called()
    o._verify_operated_board_cells.assert_not_called()
    o._self_heal_alphaark_state.assert_not_called()
    o._submit_ready.assert_not_called()
    assert bridge.coop_prep_budget().heals_used == 0
