"""A closed shop is not another round-entry animation after a verified turn has begun."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent import classic_shop
from agent.packet_fast import BackgroundPacketBridge
from agent.packet_ocr_review import read_shop_observation, read_shop_price
from test_packet_ocr_review import game, missing_shop
from test_packet_shop_scale import offer, shop


@pytest.fixture
def gate_case(monkeypatch):
    bridge = BackgroundPacketBridge(Mock(), owner=Obj())
    st = bridge.pf.state
    st.mode_id, st.my_seat, st.round_num = "mode_multi_abyss", 3, 10
    st.is_rest_phase = st.roster_known = True
    bridge._seen_match_epoch = st.match_epoch
    vis = Obj(geo=Obj(), is_rest_ui_ready_fast=Mock(return_value=(True, True)),
              has_detail_panel=Mock(return_value=False))
    badge = Mock(return_value=True)
    monkeypatch.setattr(classic_shop, "collapsed_badge", badge)
    img = np.ones((90, 160, 3), dtype=np.uint8)

    def gate(t=100.0):
        return bridge.check_client_ui_gate(img, vis, clock_fn=lambda: t)

    def started():
        assert gate(90.) == (True, "ui_and_shop_ready")
        assert st.shop_expanded
        bridge.pf._settled_round = st.round_num
        st.shop_expanded = False
        vis.is_rest_ui_ready_fast.return_value = True, False

    return Obj(bridge=bridge, st=st, vis=vis, started=started, gate=gate, badge=badge)


@pytest.mark.parametrize("r,promo", [(10, True), (14, False), (15, False)])
def test_reentry_uses_observed_closed_shop_but_never_claims_open_or_selects(gate_case, r, promo):
    gate_case.st.round_num = r
    gate_case.started()
    gate_case.st.in_promo_pick = promo
    assert gate_case.gate() == (True, "ready_shop_collapsed")
    assert gate_case.st.shop_expanded is False and gate_case.st.in_promo_pick == promo
    assert gate_case.bridge.pf.trace.actions_executed == gate_case.bridge.pf.trace.ocr_calls == 0
    gate_case.badge.assert_called_once()
    gate_case.vis.has_detail_panel.assert_called_once()
    gate_case.vis.is_rest_ui_ready_fast.return_value = True, True
    assert gate_case.gate(100.3) == (True, "ui_and_shop_ready")
    assert gate_case.st.shop_expanded


@pytest.mark.parametrize("flag,value", [
    ("shop_expanded", True), ("roster_known", False), ("is_battle", True), ("is_ready", True),
    ("is_rest_phase", False), ("is_spectating", True), ("decision_active", True),
    ("is_question_round", True), ("mode_id", "mode_single"), ("my_seat", 4), ("my_seat", None),
    ("round_num", 11), ("match_epoch", 15),
])
def test_other_context_must_not_reuse_the_open_shop(gate_case, flag, value):
    gate_case.started()
    setattr(gate_case.st, flag, value)
    assert gate_case.gate() == (False, "waiting_shop_open")
    gate_case.badge.assert_not_called()


@pytest.mark.parametrize("case", ["detail", "unrecognized", "no_geometry", "no_ready", "no_settle", "new_battle"])
def test_ambiguous_frames_and_phase_changes_keep_the_entry_wait(gate_case, case):
    gate_case.started()
    if case == "detail":
        gate_case.vis.has_detail_panel.return_value = True
    elif case == "unrecognized":
        gate_case.badge.return_value = False
    elif case == "no_geometry":
        gate_case.vis.geo = None
    elif case == "no_ready":
        gate_case.vis.is_rest_ui_ready_fast.return_value = False, False
    elif case == "no_settle":
        gate_case.bridge.pf._settled_round = None
    elif case == "new_battle":
        gate_case.st.is_battle = True
        gate_case.bridge._handle_round_or_match_transition([])
        gate_case.st.is_battle = False
        assert gate_case.bridge._ui_opened_turn is None
    assert gate_case.gate()[0] is False


def test_first_entry_and_timeout_never_supply_a_prior_open_drawer(gate_case):
    gate_case.vis.is_rest_ui_ready_fast.return_value = True, False
    gate_case.st.shop_expanded = False
    assert gate_case.gate() == (False, "waiting_shop_open")
    assert gate_case.gate(103.49) == (False, "waiting_shop_open")
    assert gate_case.gate(103.5) == (True, "ready_shop_collapsed")
    assert gate_case.bridge._ui_opened_turn is None
    gate_case.badge.assert_not_called()


@pytest.mark.parametrize("count", (1, 2))
@pytest.mark.parametrize("fault", [None, "stale", "paid", "uncertain", "name", "transition"])
def test_short_offer_rechecks_the_cards_after_opening_once(offer, count, fault):
    pf, screen, vis = offer
    for slot in range(3, 6 - count):
        del pf.state.shop_cards[slot]
        del screen.shop_cards[slot]
    screen.shop_expanded = pf.state.shop_expanded = False
    vis.shop_toggle_expanded.side_effect = lambda *a: vis.shop_toggle_expanded.call_count > 2
    current = pf.state.to_live_screen_state(pf.owner.geo)
    current.shop_expanded = True
    if fault == "stale":
        current.round_num += 1
    elif fault == "paid":
        current.shop_cards[5].price = 2
    elif fault == "uncertain":
        current.shop_cards[5].uncertain = True
    elif fault == "name":
        current.shop_cards[5].name = "米格鲁"
    elif fault == "transition":
        current.in_promo_pick = False
    vis.read_state.return_value = current
    result = pf._ensure_live_shop_open_if_needed(screen)
    assert result is (True if fault is None else None)
    pf.actor.ensure_shop_open.assert_called_once_with(False)
    pf.actor.buy_shop_card.assert_not_called()
    assert vis.read_state.call_count >= 1
    assert all(c.kwargs["read_shop"] and not c.kwargs["read_covenants"] for c in vis.read_state.call_args_list)
    if not fault:
        assert vis.shop_toggle_expanded.call_count == 3
        vis.read_state.assert_called_once()


def test_price_and_receipt_reads_keep_current_cards_without_rescanning_covenants(game):
    g = game
    frame = missing_shop(g, changed=False)
    kw = dict(owner=g.owner, actor=g.actor, context=g.pf._receipt_context, trace=g.pf.trace)
    card = frame.shop_cards[4]
    price = dict(round_num=frame.round_num, money=frame.money, slot=4, kind=card.kind, name=card.name)
    assert read_shop_price(**kw, **price) == 2
    assert read_shop_observation(g.receipt, **kw).unchanged
    frame.money -= 1
    assert read_shop_price(**kw, **price) is None
    assert read_shop_observation(g.receipt, **kw) is None
    assert len(g.vis.read_state.call_args_list) == 4
    assert all(c.kwargs["read_shop"] and not c.kwargs["read_covenants"] for c in g.vis.read_state.call_args_list)


@pytest.mark.parametrize("scale", [1., .9])
def test_sale_overlay_cannot_reopen_drawer_at_gate(gate_case, monkeypatch, scale):
    c = gate_case
    c.vis.geo.resolve_viewport = Mock()
    panel = Mock(return_value=scale)
    monkeypatch.setattr(classic_shop, "panel_scale", panel)
    c.started()
    c.badge.return_value = False
    # Bright trash can plus reserve cards, but the real panel is missing.
    c.vis.is_rest_ui_ready_fast.return_value = (True, True)
    panel.return_value = None
    assert not c.gate()[0] and not c.st.shop_expanded
    panel.return_value = scale
    assert c.gate()[0] and c.st.shop_expanded


@pytest.mark.parametrize("samples,expected", [
    (["red", "red", False, False], False), (["red", True, False, True, True], True),
    (["red"] * 6, None), (["red", None], None), ([True, False], None),
    ([True, True], True), ([False], False), (["red", False, "manual"], None),
])
def test_sale_animation_only_accepts_same_camera_after_overlay(game, monkeypatch, samples, expected):
    pf = game.pf
    pf.state.shop_expanded = False
    pf._receipt_context = object()
    pf._drawer_covered = False
    frames = iter(samples)
    blocked = False

    def probe():
        nonlocal blocked
        value = next(frames)
        if value == "manual":
            blocked = True
            value = False
        pf._drawer_covered = value == "red"
        return None if pf._drawer_covered else value

    pf._probe_live_shop_expanded = Mock(side_effect=probe)
    pf._retry_interrupted = lambda event: blocked
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    assert pf._drawer_for_input(None) is expected
    assert pf._probe_live_shop_expanded.call_count == len(samples)
    assert not pf.state.shop_expanded
    pf.actor.ensure_shop_closed.assert_not_called()
