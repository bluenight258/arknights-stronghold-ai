"""Early verification of a pending paid or free purchase. No real device."""
from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace as Box
from unittest.mock import Mock

import numpy as np
import pytest

from agent import classic_shop, packet_fast, packet_ocr_review
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import PacketFastController
from agent.packet_receipts import PendingReceipt


def purchase(monkeypatch, *, promo):
    ticks = [10.]
    clock = Box(monotonic=lambda: ticks[0], sleep=lambda d: ticks.__setitem__(0, ticks[0] + max(d, .001)))
    monkeypatch.setattr(packet_fast, "time", clock)
    batches = []
    source = Box(poll_events=lambda timeout: batches.pop(0) if batches else [],
                 is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="passive_sniffer"))
    actor = Mock(dry_run=False, w=1280, h=720, k=1.)
    owner = Mock()
    control = dict(paused=False, force_continue=True, click_inspect_uncertain=True, pending_commands=[])
    owner.read_manual_control.return_value = control
    pf = PacketFastController(source, owner=owner, actor=actor, mapper=object(), ack_timeout_sec=4.5)
    pf._receipt_context = object()
    pf.project_to_controller = Mock()
    common = dict(my_seat=4, seat=4, round_num=14, level=5, is_rest_phase=True, roster_known=True, hp=12,
                  inventory_observed=True, mode_id="mode_multi_abyss")
    cards = [dict(slot=i, name=nm, price=0 if promo else 2, kind="operator")
             for i, nm in enumerate(("妮芙", "夕", "蕾缪安"), 3)]
    before = dict(common, source_msg=306, money=8, in_promo_pick=promo, bench=[], shop_cards=cards)
    pf._consume_events([PacketEvent(seq=401, ts=9., kind="round_sync", payload=before)])
    after = dict(common, source_msg=354, action="buy", slot=5, money=8 if promo else 6, in_promo_pick=False,
                 bench=[dict(slot=1, name="蕾缪安", occupied=True)], shop_cards=cards[:2])
    done = PacketEvent(seq=402, ts=11., kind="action_ack", payload=after)
    receipt = PendingReceipt(pf.state, "buy", slot=5)
    return Box(clock=clock, reads=[], control=control, batches=batches, stop=threading.Event(), pf=pf,
               actor=actor, owner=owner, done=done, r=receipt, retry=Mock(), log=[])


def run(g):
    return g.pf._wait_ack_with_retry(401, "购买", g.retry, retries=1, receipt=g.r,
                                     on_status=g.log.append, pause_on_timeout=False, stop_event=g.stop)


@pytest.mark.parametrize("promo", [True, False])
@pytest.mark.parametrize("mode", ["paid", "normal", "late", "missing", "changed", "seat", "manual", "stopped",
                                 "commands", "replay", "disabled", "wrong-slot", "unreadable", "ready", "phase"])
def test_early_payment_uses_original_wait_and_never_reselects(monkeypatch, promo, mode):
    g = purchase(monkeypatch, promo=promo)
    if mode == "normal":
        g.batches.append([g.done])
    if mode == "replay":
        g.pf.source.status = lambda: PacketIngestStatus(state="active_plaintext", source_kind="replay")
    if mode == "disabled":
        g.control["click_inspect_uncertain"] = False

    def probe(receipt, **kw):
        g.reads.append(g.clock.monotonic())
        if len(g.reads) == 2:
            if mode == "late":
                g.batches.append([g.done])
            if mode == "missing":
                return None
            if mode == "changed":
                g.pf.state.money -= 3
            if mode == "seat":
                g.pf.state.my_seat = 2
            if mode == "manual":
                g.control["paused"] = True
            if mode == "commands":
                g.control["pending_commands"] = ["new"]
            if mode == "stopped":
                g.stop.set()
            if mode == "phase":
                g.pf.state.is_battle = True
            if mode == "ready":
                g.pf.state.is_ready = True
            if mode == "wrong-slot":
                return PixelPoint(850, 684)
            if mode == "unreadable":
                raise RuntimeError("transition")
        return PixelPoint(1013, 684)

    monkeypatch.setattr(packet_ocr_review, "pending_buy_button", probe)
    g.actor.click.side_effect = lambda *_: g.batches.append([g.done])
    g.pf._review_timeout = Mock(return_value=False)
    ok, _ = run(g)
    assert ok == (mode in ("paid", "normal", "late"))
    assert g.actor.click.call_count == int(mode == "paid")
    assert g.pf.trace.ocr_assisted_acks == int(mode == "paid")
    assert not g.retry.called
    if ok:
        assert not g.pf.trace.ack_timeouts
        assert g.clock.monotonic() < 11.1
    if mode in ("normal", "replay", "disabled"):
        assert not g.reads
    else:
        assert len(g.reads) == 2 and 10.74 <= g.reads[0] < 11.0
    if mode in ("missing", "wrong-slot", "unreadable"):
        assert 14.49 <= g.clock.monotonic() <= 14.6


def test_unconfirmed_click_is_never_a_receipt_or_second_payment(monkeypatch):
    g = purchase(monkeypatch, promo=True)
    monkeypatch.setattr(packet_ocr_review, "pending_buy_button", lambda *a, **k: PixelPoint(1013, 684))
    assert not run(g)[0]
    assert g.r.confirm_sent and g.actor.click.call_count == 1 and not g.retry.called
    assert g.pf.trace.ack_timeouts == 1 and g.pf.state.money == 8 and not g.pf.state.bench_units


@pytest.mark.parametrize("case", ["ok", "not-promo", "zero-outside", "wrong-name", "questionable",
                                   "no-title", "no-detail", "no-confirm", "no-tags", "partial-offer",
                                   "paid-offer", "equipment", "wrong-phase", "other-level", "wallet",
                                   "seat-full", "overlap", "blackout", "no-shot"])
def test_free_card_must_still_be_selected_in_a_complete_free_offer(case, monkeypatch):
    g = purchase(monkeypatch, promo=True)
    r, v = g.r, g.owner.vision
    job = Mock(succeeded=case != "no-shot")
    job.wait.return_value = job
    job.get.return_value = None if case == "blackout" else np.ones((720, 1280, 3), dtype=np.uint8)
    g.actor.ctrl.post_screencap.return_value = job
    geo = v.geo
    geo.resolve_viewport.return_value = (0, 0, 1280, 720)
    geo.base_scale.return_value = .90
    v.has_detail_panel.return_value = case != "no-detail"
    v.is_rest_ui_ready_fast.return_value = (True, True)
    v.same_frame_ocr.return_value = nullcontext()
    button = PixelPoint(1013, 684)
    v.purchase_confirm_point.return_value = None if case == "no-confirm" else button
    v._run_ocr.return_value = [] if case == "no-title" else [
        Box(text="夕" if case == "wrong-name" else "蕾缪安", score=.70 if case == "questionable" else .99)]
    monkeypatch.setattr(classic_shop, "panel_scale", lambda *_: 1.)
    monkeypatch.setattr(classic_shop, "infer_upgrade_column", lambda *_: (61, 4 if case == "other-level" else 5))
    v._has_free_pick_prices.return_value = case != "no-tags"
    v.read_money.return_value = 3 if case == "wallet" else 8
    v.purchase_phase_active.return_value = case != "wrong-phase"
    v.has_facing_prompt.return_value = case == "overlap"
    if case == "not-promo":
        r.promo = False
    if case == "zero-outside":
        r.slot = 0
        r.shop[0] = r.shop.pop(5)
    if case == "partial-offer":
        r.shop.pop(4)
    if case == "paid-offer":
        r.shop[3] = dict(r.shop[3], price=1)
    if case == "equipment":
        r.shop[5] = dict(r.shop[5], kind="equipment")
    if case == "seat-full":
        r.bench = dict.fromkeys(range(10), {})
    point = packet_ocr_review.pending_buy_button(
        r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert point == (button if case == "ok" else None)
    if point:
        assert v.purchase_phase_active.call_args.kwargs == {"round_num": 14, "promo": True}
    assert not g.actor.click.called


@pytest.mark.parametrize(("promo", "coop", "ms"), [(True, True, 420), (True, False, 420),
                                                   (False, True, 380), (False, False, 260)])
def test_selected_tile_delay_is_bounded(monkeypatch, promo, coop, ms):
    g = purchase(monkeypatch, promo=promo)
    s = g.pf.state
    s.mode_id = "mode_multi_abyss" if coop else "mode_solo"
    assert bool(s.is_coop_mode) == coop
    st = Box(shop_cards={5: Box(name="蕾缪安", tap_point=(1013, 612))},
             shop_expanded=True, in_promo_pick=promo)
    g.pf._buy_shop_card_safe(5, st, None)
    assert g.actor.buy_shop_card.call_args.kwargs["confirm_wait_ms"] == ms


@pytest.mark.parametrize("case", ["ready_on_second_probe", "still_not_ready", "paused_before_second"])
def test_delayed_pending_buy_gets_one_bounded_second_probe_within_same_timeout(monkeypatch, case):
    g = purchase(monkeypatch, promo=False)
    button = PixelPoint(1013, 684)

    def probe(receipt, *, prior=None, **kw):
        now = g.clock.monotonic()
        g.reads.append((round(now, 2), prior is not None))
        if now < 11.5:
            if case == "paused_before_second":
                g.control["paused"] = True
            return None
        if case == "ready_on_second_probe":
            return button
        return None

    monkeypatch.setattr(packet_ocr_review, "pending_buy_button", probe)
    g.actor.click.side_effect = lambda *_: g.batches.append([g.done])
    g.pf._review_timeout = Mock(return_value=False)
    ok, _ = run(g)
    assert ok is (case == "ready_on_second_probe")
    assert g.actor.click.call_count == int(case == "ready_on_second_probe")
    assert not g.retry.called
    if case == "ready_on_second_probe":
        assert g.pf.trace.ack_timeouts == 0 and g.pf.trace.ocr_assisted_acks == 1
        assert len(g.reads) == 3 and g.reads[0][0] < 11.0 and 11.95 <= g.reads[1][0] <= 12.15
        assert g.reads[1][1] is False and g.reads[2][1] is True
    elif case == "still_not_ready":
        assert len(g.reads) == 2 and g.pf.trace.ack_timeouts == 1
        assert 14.49 <= g.clock.monotonic() <= 14.6
    else:
        assert len(g.reads) == 1 and g.pf.trace.degraded_reason == "manual_paused"


@pytest.mark.parametrize("layout", ["mirrored", "shifted"])
def test_pending_buy_button_preserves_boss_layout_and_skips_second_frame_mid_roi(monkeypatch, layout):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.vision import OcrBox, StrongholdVision

    g = purchase(monkeypatch, promo=False)
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    geo.set_board_layout(1280, 720, mirrored=(layout == "mirrored"), shifted=(layout == "shifted"))
    vis = StrongholdVision(geo, resolve_data_dir())
    before_seg = geo.facing_aim_segment(0, 3, "right", 1280, 720)
    before_bench8 = geo.bench_slot_point(8, 1280, 720, shop_expanded=True)

    frame = np.ones((720, 1280, 3), dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame
    g.actor.ctrl.post_screencap.return_value = job
    g.owner.vision = vis

    button = PixelPoint(1013, 684)
    monkeypatch.setattr(classic_shop, "panel_scale", lambda *a, **k: 1.0)
    monkeypatch.setattr(classic_shop, "infer_upgrade_column", lambda *a, **k: (61, 5))
    monkeypatch.setattr(classic_shop, "tag_strip", lambda *a, **k: frame[:20, :20])
    monkeypatch.setattr(vis, "has_detail_panel", lambda *a, **k: True)
    monkeypatch.setattr(vis, "is_rest_ui_ready_fast", lambda *a, **k: (True, True))
    monkeypatch.setattr(vis, "purchase_confirm_point", lambda *a, **k: button)
    monkeypatch.setattr(vis, "_classic_prices", lambda *a, **k: {5: 2})
    monkeypatch.setattr(vis, "read_money", lambda *a, **k: 8)
    monkeypatch.setattr(vis, "_classic_battle_banner", lambda *a, **k: False)
    monkeypatch.setattr(vis, "_closure_battle_banner", lambda *a, **k: False)
    monkeypatch.setattr(vis, "_has_free_pick_prices", lambda *a, **k: False)
    monkeypatch.setattr(vis, "find_facing_cancel_button_fast", lambda *a, **k: None)

    seen_rois = []
    collapse_roi = geo.roi_collapse_label(1280, 720)
    title_roi = geo.roi_detail_title(1280, 720)
    banner_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)

    def fake_ocr(_ctx, _img, rect):
        seen_rois.append((rect.x, rect.y, rect.w, rect.h))
        if rect == title_roi:
            return [OcrBox("蕾缪安", rect.x + 10, rect.y + 10, 60, 24, 0.99)]
        if rect == banner_roi:
            return [OcrBox("回合 14", rect.x + 10, rect.y + 10, 80, 24, 0.99)]
        if rect == ready_roi:
            return [OcrBox("准备就绪", rect.x + 10, rect.y + 10, 80, 24, 0.99)]
        if rect == collapse_roi:
            return [OcrBox("收起", rect.x + 10, rect.y + 10, 40, 20, 0.99)]
        return []

    monkeypatch.setattr(vis, "_run_ocr", fake_ocr)
    ctx = object()
    p1 = packet_ocr_review.pending_buy_button(g.r, owner=g.owner, actor=g.actor, context=ctx, trace=g.pf.trace)
    first_rois = list(seen_rois)
    seen_rois.clear()
    p2 = packet_ocr_review.pending_buy_button(
        g.r, owner=g.owner, actor=g.actor, context=ctx, trace=g.pf.trace, prior=p1,
    )
    second_rois = list(seen_rois)
    assert p1 == button and p2 == button
    assert geo.board_mirrored(1280, 720) is (layout == "mirrored")
    assert geo.bench_shifted_right(1280, 720) is (layout == "shifted")
    assert geo.facing_aim_segment(0, 3, "right", 1280, 720) == before_seg
    assert geo.bench_slot_point(8, 1280, 720, shop_expanded=True) == before_bench8
    mid_box = (int(1280 * 0.22), int(720 * 0.24), int(1280 * 0.46), int(720 * 0.34))
    assert mid_box in first_rois and mid_box not in second_rois
