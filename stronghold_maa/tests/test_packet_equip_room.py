"""R12 full-recipient popup and the shared personal preparation timer."""
from contextlib import nullcontext
from types import SimpleNamespace as Obj
from unittest.mock import Mock
import threading

import numpy as np
import pytest

from agent.alphaark_policy import AlphaArkBrain, Seat
from agent.alphaark_live import AlphaArkTurn, _EQUIP_REJECTED
from agent.coop_support import CoopPrepBudget, coop_turn_prep_limit_sec
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import PacketFastController
from agent.packet_receipts import PendingReceipt

BANK = "驮兽储蓄罐"
GEAR = ["维式重锤", "可靠怀表"]


@pytest.mark.parametrize("bench", [False, True])
@pytest.mark.parametrize("name,count,blocked", [
    ("卡达", 0, False), ("卡达", 1, False), ("卡达", 2, True), ("卡达", 3, True),
    ("暴躁铁皮", 2, False), ("暴躁铁皮", 5, False), ("暴躁铁皮", 6, True),
])
@pytest.mark.parametrize("elite", [False, True])
def test_full_recipient_skips_only_the_blocked_rank(bench, name, count, blocked, elite):
    brain = object.__new__(AlphaArkBrain)
    brain.variant = "unified_metav3"
    first = dict(name=name, uid=215, items=[{"name": "维式重锤"}] * count)
    first.update({"slot": 7} if bench else {"cell": [1, 2]})
    rows = [dict(kind="equip", item=302, target=i, logit=4.2) for i in (215, 210)]
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", ranked=rows, value=.5, tokens=8)
    seat = Seat(state=dict(round=12, promo=False), pieces={
        302: dict(name=BANK, slot=2, uid=302, elite=elite), 215: first,
        210: dict(name="承曦格雷伊", cell=[3, 1], items=[], uid=210),
    })
    choice = brain.decide(seat, Obj())
    assert choice.raw == rows[int(blocked)]
    assert choice.slot == 2
    assert brain.last_decision["rank"] == 1 + int(blocked)
    brain.runner.request.assert_called_once()


def test_full_board_no_substitute_does_not_issue_a_drag():
    brain = object.__new__(AlphaArkBrain)
    brain.variant = "unified_metav3"
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", value=.5, tokens=8, ranked=[
        dict(kind="equip", item=302, target=215, logit=4.), dict(kind="end", logit=1.),
    ])
    seat = Seat(state=dict(round=12, promo=False), pieces={
        302: dict(name=BANK, slot=2, uid=302),
        215: dict(name="卡达", cell=[1, 2], items=[{}, {}], uid=215),
    })
    assert brain.decide(seat, Obj()).kind == "end"


@pytest.mark.parametrize("bench", [False, True])
def test_ocr_target_fills_after_ranking(bench):
    owner = Mock(board_unit_meta={}, live_bench_meta={}, _confirmed_full_equip_cells=set())
    owner.vision.consumed_on_equip.return_value = True
    turn = AlphaArkTurn(owner, Mock(), None, None, 1., [])
    def confirm(piece, item=False):
        if not item:
            turn._full_equip_targets.add(piece["uid"])
        return Obj(equips=GEAR)
    turn._confirm = confirm
    recipient = dict(name="卡达", uid=215, items=[])
    recipient.update({"slot": 7} if bench else {"cell": [1, 2]})
    assert turn._equip(dict(name=BANK, slot=2, elite=False), recipient) is _EQUIP_REJECTED
    assert turn._rejected_equips == {(2, 215)}
    owner._checked_equip_drag.assert_not_called()


def modal_game():
    source = Obj(poll_events=lambda timeout: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    actor = Mock(w=1280, h=720, k=1., dry_run=False)
    job = actor.ctrl.post_screencap.return_value.wait.return_value
    job.succeeded = True
    job.get.return_value = np.ones((720, 1280, 3), dtype=np.uint8)
    control = dict(force_continue=True, paused=False, pending_commands=[], auto_equip=True,
                   click_inspect_uncertain=True)
    owner = Mock()
    owner.read_manual_control.return_value = control
    vis = owner.vision
    vis.same_frame_ocr.side_effect = lambda *args: nullcontext()
    vis.has_detail_panel.return_value = True
    vis.read_equip_replace_cancel.return_value = PixelPoint(1230, 189)
    vis.read_state.return_value = Obj(round_num=12, is_rest_phase=True, is_battle=False,
                                      is_ready=False, in_promo_pick=False)
    pf = PacketFastController(source, owner=owner, actor=actor)
    pf.ack_timeout_sec = 0.
    pf._receipt_context = object()
    pf.project_to_controller = Mock()
    pf.state.apply_event(PacketEvent(seq=591, kind="round_sync", ts=1., payload=dict(
        source_msg=306, my_seat=3, seat=3, round_num=12, level=5, hp=5, money=8,
        is_rest_phase=True, roster_known=True, units=[
            dict(name="卡达", col=1, row=2, entity_id=254, equips=GEAR, facing="right")],
        equip_bag=[dict(slot=2, name=BANK)], bench=[], shop_cards=[])))
    pf.state.mode_id = 'mode_multi_abyss'
    receipt = PendingReceipt(pf.state, "equip", slot=2, recipient=(1, 2))
    return Obj(pf=pf, receipt=receipt, actor=actor, vis=vis, owner=owner, control=control,
               stop=threading.Event(), log=[], retry=Mock())


def attempt(g, retries=1):
    return g.pf._wait_ack_with_retry(591, BANK, g.retry, retries=retries, receipt=g.receipt,
                                     stop_event=g.stop, on_status=g.log.append, pause_on_timeout=True)


@pytest.mark.parametrize("retries", [0, 1, 3])
def test_cancel_modal_once_preserves_bag_and_skips_no_other_slot(retries, monkeypatch):
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    g = modal_game()
    assert attempt(g, retries) == (False, False)
    g.actor.click.assert_called_once_with(PixelPoint(1230, 189), "取消装备已满替换弹窗")
    g.actor.ctrl.post_screencap.assert_called_once()
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()
    g.owner._pause_control.assert_not_called()
    assert g.pf.trace.ocr_receipts_confirmed == 0
    assert g.pf.trace.degraded_reason == "ack_timeout"
    # The V8.3.4 adapter can quarantine one slot. Earlier adapters stop at review.
    if hasattr(g.pf, "_hold_uncertain_equip"):
        assert g.pf._hold_uncertain_equip(g.receipt, g.stop)
        assert g.pf._held_equip_slots == {2: (g.pf.state.match_epoch, 12)}
    assert g.pf.state.equip_bag[2]["name"] == BANK
    assert g.pf.state.board_units[(1, 2)]["equips"] == GEAR
    assert g.pf.state.money == 8


@pytest.mark.parametrize("case", [
    "paused", "pending_commands", "stop", "auto_equip", "click_inspect_uncertain",
    "force_continue", "control_unavailable", "pause_before_ready", "dry_run", "changed_round",
    "is_spectating", "decision_active", "is_question_round", "unknown_seat", "other_seat",
    "screen_changed", "is_ready", "is_battle", "in_promo_pick", "not_rest", "bag_changed",
    "other_operator", "source_unavailable", "missing_button", "lost_frame", "wrong_size",
])
def test_changed_control_or_context_forbids_close_and_replay(case, monkeypatch):
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    g = modal_game()
    st = g.pf.state
    screen = g.vis.read_state.return_value
    def review(*a, **kw):
        if case in ("paused", "pending_commands", "control_unavailable", "pause_before_ready"):
            g.control[case] = True
        if case in ("auto_equip", "click_inspect_uncertain", "force_continue"):
            g.control[case] = False
        if case == "stop":
            g.stop.set()
        if case == "dry_run":
            g.actor.dry_run = True
        if case == "changed_round":
            st.round_num = 13
        if case in ("is_spectating", "decision_active", "is_question_round"):
            setattr(st, case, True)
        if case in ("unknown_seat", "other_seat"):
            st.my_seat = 1 if case == "other_seat" else None
        if case == "screen_changed":
            screen.round_num = 13
        if case in ("is_ready", "is_battle", "in_promo_pick"):
            setattr(screen, case, True)
        if case == "not_rest":
            screen.is_rest_phase = False
        if case == "bag_changed":
            st.equip_bag = {}
        if case == "other_operator":
            st.board_units = {}
        if case == "source_unavailable":
            g.pf._check_source_unreadable = Mock(return_value=object())
        return screen
    g.vis.read_state.side_effect = review
    if case == "missing_button":
        g.vis.read_equip_replace_cancel.return_value = None
    if case in ("lost_frame", "wrong_size"):
        job = g.actor.ctrl.post_screencap.return_value.wait.return_value
        job.get.return_value = None if case == "lost_frame" else np.zeros((300, 400, 3), np.uint8)
    assert not attempt(g)[0]
    g.actor.click.assert_not_called()
    g.retry.assert_not_called()
    g.owner.inspect_point_via_detail.assert_not_called()


@pytest.mark.parametrize("remaining,stop", [(14.01, False), (14, False), (13.99, True), (0, True)])
def test_original_prep_deadline_applies_between_drags(remaining, stop, monkeypatch):
    turn = AlphaArkTurn(Mock(), Mock(), None, None, 1., [])
    turn.coop_prep = CoopPrepBudget(12, 100., 1, 3)
    now = 100 + coop_turn_prep_limit_sec(12) - remaining
    monkeypatch.setattr("agent.alphaark_live.time.monotonic", lambda: now)
    assert turn._out_of_reposition_time() is stop
    assert turn.reposition_cut_short is stop
    assert turn.coop_prep.heals_used == 0
    assert not turn.ended


@pytest.mark.parametrize("where,drags", [("before", 0), ("scoring", 0), ("after_first", 1), ("none", 2)])
def test_budget_rechecked_after_inference_and_each_verified_landing(where, drags, monkeypatch):
    now = [100.]
    end = 100 + coop_turn_prep_limit_sec(12)
    owner = Obj(occupied_board_cells={(1, 1), (2, 1)}, summon_board_cells=set(),
                board_unit_records={(1, 1): "卡达", (2, 1): "雪猎"}, _confirmed_full_equip_cells=set())
    seat = Seat(state={"tiles": [(x, y, 1) for x in (1, 2) for y in (1, 2)]}, pieces={
        1: dict(uid=1, name="卡达", cell=[1, 1], dir="right"),
        2: dict(uid=2, name="雪猎", cell=[2, 1], dir="right"),
    })
    plan = [dict(uid=i, cell=[i, 2], dir="right") for i in (1, 2)]
    def layout(s):
        if where == "scoring":
            now[0] += 4.2
        return dict(source="test", scored=19, plan=plan)
    def place(_, name, dest, direction, *, source):
        if where == "after_first":
            now[0] += 6.1
        return dest, None, None
    brain = Obj(layout=Mock(side_effect=layout))
    turn = AlphaArkTurn(owner, brain, None, None, 1., [])
    turn.check = Mock()
    turn._snapshot = Mock()
    turn._vacate, turn._land = Mock(), Mock()
    dep = Obj(visual_blocks=lambda: set(), place=Mock(side_effect=place))
    turn._deployment = Mock(return_value=dep)
    turn.coop_prep = CoopPrepBudget(12, 100., 1, 3)
    now[0] = end - (12. if where == "before" else 17.9)
    monkeypatch.setattr("agent.alphaark_live.time.monotonic", lambda: now[0])
    turn._reposition(seat)
    assert brain.layout.call_count == int(where != "before")
    assert dep.place.call_count == turn._land.call_count == turn._vacate.call_count == drags
    assert len(turn.actions) == drags
    assert turn.reposition_cut_short == (drags < 2)
    assert not turn.ended


def test_unknown_start_and_solo_never_invent_a_deadline(monkeypatch):
    turn = AlphaArkTurn(Mock(), Mock(), None, None, 1., [])
    monkeypatch.setattr("agent.alphaark_live.time.monotonic", lambda: 300.)
    assert not turn._out_of_reposition_time()
    turn.coop_prep = CoopPrepBudget(12, 0., known_start=False)
    assert not turn._out_of_reposition_time()


def test_incoming_ack_while_reading_the_dialog_beats_an_extra_click():
    g = modal_game()
    def when_reading(*args, **kw):
        g.pf._wait_for_ack_or_delta = Mock(return_value=True)
        return Obj(round_num=12, is_rest_phase=True, is_battle=False,
                   is_ready=False, in_promo_pick=False)
    g.vis.read_state.side_effect = when_reading
    assert attempt(g) == (True, False)
    g.actor.click.assert_not_called()
    g.retry.assert_not_called()
