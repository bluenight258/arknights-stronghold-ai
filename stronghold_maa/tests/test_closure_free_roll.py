"""A FREE badge never settles a transaction. Only a new personal inventory can do that."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.packet_receipts import PendingReceipt
from agent.packet_wait import complete_shop_inventory
from agent.vision import OcrBox
from test_coop_refresh_resume import inventory
from test_packet_ocr_review import game
from test_refresh_recovery import _attempt, _packet


def _missing_quote(g, monkeypatch, width=960):
    _packet(g, monkeypatch)
    s = g.pf.state
    s.round_num, s.refresh_cost = 11, None

    def ledger(seq, names):
        cards = [dict(slot=i, kind="operator" if i else "equipment", name=name, price=2)
                 for i, name in enumerate(names)]
        return inventory(seq, balance=8, round_num=11, seat=1, my_seat=1, level=5,
                         shop_capacity=6, shop_cards=cards, in_promo_pick=False)

    first = ledger(629, ("多功能补剂", "角峰", "霜叶", "陨星", "卡达", "慕斯"))
    g.event = ledger(632, ("定期存折", "寒檀", "泡泡", "拜松", "伊桑", "真理"))
    g.pf._consume_events([first])
    assert complete_shop_inventory(first, s)
    g.receipt = PendingReceipt(s, "refresh")
    assert g.receipt.refresh_cost is None and g.receipt.free == 0
    h = width * 9 // 16
    g.actor.w, g.actor.h, g.actor.k = width, h, .9
    g.vis.geo = g.actor.geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    g.actor.ctrl.post_screencap.return_value.get.return_value = np.ones((h, width, 3), np.uint8)
    f = s.to_live_screen_state()
    f.theme, f.width, f.height = "closure", width, h
    f.shop_expanded, f.refresh_button_center = True, None
    f.refresh_cost, f.free_refreshes = 0, 1
    g.vis.read_state.side_effect = lambda *a, **kw: deepcopy(f)
    g.boxes = [OcrBox("刷新", 220, 110, 80, 40, .98), OcrBox("FREE×1", 121, 35, 160, 40, .99)]
    g.vis._run_ocr.side_effect = lambda ctx, crop, rect: g.boxes if crop.shape == (192, 408, 3) else []
    g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append([g.event])
    return first, f


@pytest.mark.parametrize("width", [960, 1280])
@pytest.mark.parametrize("case", ["ack", "late", "no_ack", "missing_prices", "ack354"])
def test_free_roll_needs_three_frames_one_click_and_a_real_inventory(game, monkeypatch, width, case):
    g = game
    _, f = _missing_quote(g, monkeypatch, width)
    if case == "late":
        def read(*a, **kw):
            if g.vis.read_state.call_count == 3:
                g.batches.append([g.event])
            return deepcopy(f)
        g.vis.read_state.side_effect = read
    elif case == "no_ack":
        g.actor.refresh_shop.side_effect = None
    elif case == "missing_prices":
        f.shop_cards[4].price = None
        g.vis.closure_review_prices.return_value = {4: 2}
    elif case == "ack354":
        g.event = replace(g.event, kind="action_ack", payload=dict(g.event.payload, action="refresh",
                          ack_seq=7, source_msg=354, replace_shop=True, incremental=False))
    ok, _ = _attempt(g)
    assert ok == (case != "no_ack"), g.log
    assert g.actor.refresh_shop.call_count == int(case != "late")
    assert g.receipt.refresh_retry_sent == (case != "late")
    if case != "late":
        assert g.actor.refresh_shop.call_args.kwargs["force_pointer"] is True
    if case != "no_ack":
        assert g.vis.read_state.call_count == 3
        assert g.pf.state.shop_cards[0]["name"] == "定期存折"
    else:
        assert g.pf.state.shop_cards[0]["name"] == "多功能补剂"
    assert g.pf.state.money == 8 and g.pf.state.free_refreshes == 0
    g.retry.assert_not_called()


@pytest.mark.parametrize("fault", [
    "zero", "cost", "zero_cost", "null", "missing", "partial", "duplicate", "foreign", "cached",
    "negative", "raw_price", "raw_name", "duplicate_ack", "unreadable", "locked", "no_retry",
    "sent", "ack_only", "wrong_count", "bad_label", "weak", "offset", "extra", "other_theme",
    "sold", "uncertain", "price", "cost_conflict", "round", "no_card", "other_name", "button",
    "pause", "manual", "stopped", "new_event", "count_changed", "final_debit", "force_off",
])
def test_omitted_free_quote_never_overrides_conflicting_evidence(game, monkeypatch, fault):
    g = game
    original, f = _missing_quote(g, monkeypatch)
    p = original.payload
    if fault in ("zero", "cost", "zero_cost", "null", "missing", "foreign", "cached", "duplicate_ack"):
        p.update({"zero": dict(free_refreshes=0), "cost": dict(refresh_cost=1), "zero_cost": dict(refresh_cost=0),
                  "null": dict(free_refreshes=None), "missing": dict(inventory_observed=False),
                  "foreign": dict(view_seat=2), "cached": dict(restored_from_cache=True),
                  "duplicate_ack": dict(duplicate_ack=True)}[fault])
    elif fault == "partial":
        p["shop_cards"].pop()
    elif fault in ("duplicate", "negative", "raw_price", "raw_name"):
        p["shop_cards"][1].update({"duplicate": dict(slot=2), "negative": dict(price=-1),
                                   "raw_price": dict(price=1), "raw_name": dict(name="寒檀")}[fault])
    elif fault == "unreadable":
        g.pf._check_source_unreadable = lambda: object()
    elif fault == "locked":
        g.owner._override_locked_fields = {"shop"}
    elif fault == "sent":
        g.receipt.refresh_retry_sent = True
    elif fault == "ack_only":
        g.receipt.refresh_ack_only = True
    elif fault == "wrong_count":
        g.boxes[1] = replace(g.boxes[1], text="FREEx2")
    elif fault == "bad_label":
        g.boxes[0] = replace(g.boxes[0], text="冻结")
    elif fault == "weak":
        g.boxes[0] = replace(g.boxes[0], score=.93)
    elif fault == "offset":
        g.boxes[1] = replace(g.boxes[1], x=10)
    elif fault == "extra":
        g.boxes.append(g.boxes[0])
    elif fault == "other_theme":
        f.theme = "classic"
    elif fault == "sold":
        f.sold_shop_slots = [4]
    elif fault == "uncertain":
        f.shop_cards[4].uncertain = True
    elif fault == "price":
        f.shop_cards[4].price += 1
    elif fault == "cost_conflict":
        f.refresh_cost = 1
    elif fault == "round":
        f.round_num = 10
    elif fault == "no_card":
        f.shop_cards.pop(4)
    elif fault == "other_name":
        f.shop_cards[4].name = "寒檀"
    elif fault == "button":
        f.refresh_button_center = (400, 400)
    else:
        def read(*a, **kw):
            if g.vis.read_state.call_count == 3:
                if fault == "pause":
                    g.control["paused"] = True
                elif fault == "manual":
                    g.control["pending_commands"] = ["manual"]
                elif fault == "stopped":
                    g.stop.set()
                elif fault == "new_event":
                    g.pf._inventory_trail.snapshot = replace(original)
                elif fault == "count_changed":
                    f.free_refreshes = 2
                    g.boxes[1] = replace(g.boxes[1], text="FREEx2")
                elif fault == "final_debit":
                    f.money -= 1
                elif fault == "force_off":
                    g.control["force_continue"] = False
            return deepcopy(f)
        g.vis.read_state.side_effect = read
    ok, _ = _attempt(g, retries=int(fault != "no_retry"))
    assert not ok, g.log
    g.actor.refresh_shop.assert_not_called()
    g.retry.assert_not_called()


@pytest.mark.parametrize("fault", [
    "wrong_action", "stale", "wrong_seat", "duplicate", "short", "no_inventory", "incremental",
    "unknown", "same_shelf", "failed", "bare", "late_354",
])
def test_a_free_badge_is_not_a_substitute_for_the_server_result(game, monkeypatch, fault):
    g = game
    original, f = _missing_quote(g, monkeypatch)
    payload = dict(g.event.payload, action="refresh", ack_seq=7, source_msg=354,
                   replace_shop=True, incremental=False)
    if fault == "short":
        payload["shop_cards"].pop()
    elif fault == "same_shelf":
        payload["shop_cards"] = original.payload["shop_cards"]
    elif fault == "bare":
        payload = dict(seat=1, my_seat=1, action="refresh", ack_seq=7, source_msg=354)
    elif fault != "late_354":
        payload.update({"wrong_action": dict(action="buy"), "stale": dict(restored_from_cache=True),
                        "wrong_seat": dict(seat=2), "duplicate": dict(duplicate_ack=True),
                        "no_inventory": dict(inventory_observed=False), "incremental": dict(incremental=True),
                        "unknown": dict(unknown_ids=[42]), "failed": dict(success=False)}[fault])
    g.event = replace(g.event, kind="action_ack", payload=payload)
    if fault == "late_354":
        def read(*a, **kw):
            if g.vis.read_state.call_count == 3:
                g.batches.append([g.event])
            return deepcopy(f)
        g.vis.read_state.side_effect = read
    ok, _ = _attempt(g)
    assert g.actor.refresh_shop.call_count == int(fault != "late_354")
    assert not ok, g.log
    g.retry.assert_not_called()


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("partial", [True, False])
def test_later_partial_shelf_cannot_leave_a_superseded_match(game, monkeypatch, late, partial):
    g = game
    _missing_quote(g, monkeypatch)
    payload = dict(source_msg=354, action="refresh", ack_seq=8, seat=1, my_seat=1, round_num=11,
                   inventory_observed=False, shop_cards=[dict(slot=2, name="慕斯", kind="operator", price=2)])
    last = replace(g.event, seq=633, kind="action_ack" if partial else "status",
                   payload=payload if partial else {})
    batch = [g.event, last]
    if late:
        g.actor.refresh_shop.side_effect = None
        assert _attempt(g)[0] is False
        g.pf._guard_wait("refresh", None, receipt=g.receipt)
        g.pf._consume_events(batch)
        assert g.pf._still_waiting(None) == partial
    else:
        g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append(batch)
        assert _attempt(g)[0] == (not partial)
    g.actor.refresh_shop.assert_called_once()
    g.retry.assert_not_called()
