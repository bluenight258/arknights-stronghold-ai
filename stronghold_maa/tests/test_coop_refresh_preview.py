"""A slow personal co-op roll may read the shelf while awaiting packets. No early success."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent import packet_fast
from agent.packet_capture import PacketIngestStatus
from agent.packet_receipts import PendingReceipt
from test_packet_ocr_review import game, missing_shop, r15


@pytest.fixture
def roll(game, monkeypatch):
    g = game
    clk = SimpleNamespace(now=0.)
    clk.sleep = lambda s: setattr(clk, "now", clk.now + s)
    clk.monotonic = lambda: clk.now
    monkeypatch.setattr(packet_fast, "time", clk)
    g.clock = clk
    g.pf.ack_timeout_sec = 4.5
    g.pf.poll_interval_sec = .02
    st = g.pf.state
    st.mode_id = "mode_multi_abyss"
    st.my_seat = 3
    g.frame = missing_shop(g, "refresh", changed=False)
    g.reads = []
    g.duration = 1.3
    g.kind = "passive_sniffer"
    g.status = "active_plaintext"
    g.change = None
    g.ack_at = None
    g.acked = False
    g.event = r15(629, 3, "伊桑", seat=3, my_seat=3, inventory_observed=True,
                  shop_cards=[dict(slot=4, name="陨星", price=2), dict(slot=5, name="温蒂", price=2)])

    def pop(timeout):
        if g.ack_at is not None and not g.acked and clk.now >= g.ack_at:
            g.acked = True
            return [g.event]
        return []

    g.pf.source.poll_events = pop
    g.pf.source.status = lambda: PacketIngestStatus(state=g.status, source_kind=g.kind)

    def read(*args, **kwargs):
        g.reads.append(round(clk.now, 3))
        clk.sleep(g.duration)
        if g.change:
            return g.change(len(g.reads))
        return g.frame

    g.vis.read_state.side_effect = read
    yield g
    g.retry.assert_not_called()
    g.actor.click.assert_not_called()
    g.inspect.assert_not_called()


def attempt(g):
    return g.pf._wait_ack_with_retry(
        628, "刷新商店", g.retry, retries=1, receipt=g.receipt, stop_event=g.stop,
        is_shop_action=True, on_status=g.log.append, pause_on_timeout=True,
    )


@pytest.mark.parametrize("fields,source", [({}, "缺失"), ({"free_refreshes": 0}, "0")])
@pytest.mark.parametrize("screen_money", [12, None])
def test_free_label_on_full_shelf_is_diagnostic_only(roll, fields, source, screen_money):
    from agent.packet_ocr_review import read_shop_observation

    g, st = roll, roll.pf.state
    cards = [dict(slot=i, name=name, price=2) for i, name in enumerate(
        ("陨星", "卡达", "温蒂", "伊桑", "空弦", "华法琳"))]
    st.apply_event(r15(629, 12, "伊桑", shop_cards=cards, seat=3, my_seat=3, **fields))
    st.refresh_cost = None
    st.shop_capacity = 6
    g.receipt = PendingReceipt(st, "refresh")
    g.frame = replace(st.to_live_screen_state(), theme="closure", shop_expanded=True,
                      money=screen_money, free_refreshes=1, refresh_cost=0)

    def review():
        return read_shop_observation(g.receipt, owner=g.owner, actor=g.actor,
                                     context=g.pf._receipt_context, trace=g.pf.trace)

    assert review() is None
    detail = g.receipt.describe(st)
    assert f"货架免费字段={source}" in detail and "免费次数=0→0" in detail
    assert "画面免费次数=1" in detail
    if screen_money is None:
        assert "画面余额=未知" in detail and "货架核对=未确认" in detail
    else:
        assert "画面余额=12" in detail and "货架核对=一致 已售=0" in detail
    assert st.money == 12 and st.free_refreshes == 0 and st.refresh_cost is None
    assert not g.receipt.refresh_retry_sent
    g.vis.has_detail_panel.return_value = True
    assert review() is None
    assert "画面免费次数=1" not in g.receipt.describe(st)


@pytest.mark.parametrize("ack_at,reads", [(.07, 0), (.174, 0), (1.2, 0), (1.6, 0), (1.7, 1),
                                           (2.85, 1), (4.4, 1), (5.2, 1), (6., 2), (7.2, 2)])
def test_real_ack_preempts_passive_refresh_reads(roll, ack_at, reads):
    g = roll
    g.ack_at = ack_at
    assert attempt(g) == (True, False)
    assert g.acked and g.pf.state.money == 3 and g.pf.state.shop_cards[5]["name"] == "温蒂"
    assert len(g.reads) == reads
    assert not g.receipt.verified_unchanged
    assert g.pf.trace.ocr_unchanged_skips == g.pf.trace.ocr_receipts_confirmed == 0
    assert g.pf.trace.ack_timeouts == int(ack_at > 4.5)
    assert g.pf.trace.degraded_reason == ""


@pytest.mark.parametrize("kind", ["passive_sniffer", "local_bridge"])
@pytest.mark.parametrize("duration", [.02, .77, 1.35, 2.91])
def test_first_frame_overlaps_wait_only_on_missing_update(roll, kind, duration):
    g = roll
    g.kind, g.duration = kind, duration
    assert attempt(g) == (False, False)
    assert g.reads[0] == pytest.approx(1.6, abs=.021)
    assert g.reads[1] >= 5.5 and len(g.reads) == 2
    assert g.clock.now >= 6.1 and g.clock.now < 6.1 + duration + .09
    assert g.receipt.verified_unchanged and g.receipt.refresh_preview is None
    assert g.pf.state.money == 4 and g.pf.state.shop_cards[5]["name"] == "卡达"
    assert g.pf.trace.ocr_unchanged_skips == g.pf.trace.ack_timeouts == 1
    assert not g.pf.trace.degraded_reason and any("已预读首帧" in t for t in g.log)


def test_two_changed_frames_do_not_fake_a_packet(roll):
    g = roll
    g.frame = missing_shop(g, "refresh", changed=True)
    assert attempt(g) == (False, False)
    assert g.pf.state.money == 4 and g.pf.state.shop_cards[5]["name"] == "卡达"
    assert g.pf.trace.ocr_receipts_confirmed == 1 and not g.receipt.verified_unchanged
    assert g.pf.trace.degraded_reason == "ocr_confirmed_waiting_sync"


@pytest.mark.parametrize("case", ["manual", "stop", "money", "round", "uncertain", "late"])
def test_disagreement_or_takeover_never_auto_confirms_a_preview(roll, case):
    g = roll

    def change(i):
        if i == 2:
            if case == "manual":
                g.control["paused"] = True
            if case == "stop":
                g.stop.set()
            if case == "round":
                return replace(g.frame, round_num=14)
            if case == "uncertain":
                g.frame.uncertain_shop_slots.append(4)
            if case in ("late", "money"):
                return replace(g.frame, money=0)
        return g.frame

    g.change = change
    if case == "late":
        g.ack_at = 6.
    assert attempt(g) == (case == "late", False)
    assert len(g.reads) == 2 and not g.receipt.verified_unchanged
    assert g.pf.trace.ocr_unchanged_skips == g.pf.trace.ocr_receipts_confirmed == 0
    assert g.pf.state.money == (3 if case == "late" else 4)


@pytest.mark.parametrize("case", [
    "solo", "inactive", "replay", "eof", "other_seat", "unknown", "pickup", "ready",
    "sell", "buy", "dry", "no_ocr", "no_force", "no_context", "manual", "spectator",
    "choosing", "rejected", "wrong_round", "wrong_cards", "stopped", "frozen",
])
def test_ineligible_states_never_get_an_extra_early_read(roll, case):
    g = roll
    st = g.pf.state
    if case == "solo":
        st.mode_id = "mode_single"
    elif case == "inactive":
        g.status = "waiting"
    elif case == "replay":
        g.kind = "replay_pcap"
    elif case == "eof":
        g.kind = "replay_jsonl"
    elif case == "other_seat":
        st.my_seat = 2
    elif case == "unknown":
        st.my_seat = g.receipt.seat = None
    elif case == "pickup":
        st.in_promo_pick = True
    elif case == "ready":
        st.is_ready = True
    elif case in ("sell", "buy", "frozen"):
        g.receipt = PendingReceipt(st, "freeze" if case == "frozen" else case)
    elif case == "dry":
        g.actor.dry_run = True
    elif case == "no_ocr":
        g.control["click_inspect_uncertain"] = False
    elif case == "no_force":
        g.control["force_continue"] = False
    elif case == "no_context":
        g.pf._receipt_context = None
    elif case == "manual":
        g.control["pending_commands"] = [{"command": "pause"}]
    elif case == "spectator":
        st.is_spectating = True
    elif case == "choosing":
        st.decision_active = True
    elif case == "rejected":
        g.receipt.rejected = True
    elif case == "wrong_round":
        st.round_num += 1
    elif case == "wrong_cards":
        st.shop_cards = {}
    elif case == "stopped":
        g.stop.set()
    g.pf._preview_refresh(g.receipt, g.stop)
    assert not g.reads and g.receipt.refresh_preview is None


@pytest.mark.parametrize("case", ["error", "missing", "slow", "pause"])
def test_incomplete_or_stale_read_cannot_replace_fresh_evidence(roll, case):
    g = roll

    def change(i):
        if i == 1:
            if case == "error":
                raise RuntimeError("OCR unavailable")
            if case == "missing":
                return replace(g.frame, money=None)
            if case == "slow":
                g.clock.sleep(5.25)
            if case == "pause":
                g.control["paused"] = True
        return g.frame

    g.change = change
    assert attempt(g) == (False, False)
    assert len(g.reads) == (1 if case == "pause" else 3)
    assert g.receipt.verified_unchanged == (case != "pause")
    assert not any("已预读首帧" in t for t in g.log)


def test_zero_timeout_auxiliary_poll_never_attempts_ocr(roll):
    g = roll
    for seconds in (0., .4, 2.2, 5.):
        assert not g.pf._wait_for_ack_or_delta(628, g.receipt, timeout=seconds)
    assert not g.reads and g.pf.trace.ack_timeouts == 0


def test_read_shop_observation_skips_unused_hp_and_mid_roi_on_expanded_shelf(roll, monkeypatch):
    import numpy as np
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.packet_ocr_review import read_shop_observation
    from agent.vision import OcrBox, StrongholdVision

    g = roll
    read_shop_observation(g.receipt, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert g.vis.read_state.call_args.kwargs.get("read_hp") is False
    assert g.vis.has_facing_prompt.call_args.kwargs.get("skip_mid_if_expanded") is True

    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    vis = StrongholdVision(geo, resolve_data_dir())
    frame = np.ones((720, 1280, 3), dtype=np.uint8)
    hp_calls = []
    monkeypatch.setattr(vis, "read_hp", lambda *a, **k: hp_calls.append(1) or 14)
    monkeypatch.setattr(vis, "_classic_battle_banner", lambda *a, **k: False)
    monkeypatch.setattr(vis, "_closure_battle_banner", lambda *a, **k: False)
    monkeypatch.setattr(vis, "find_facing_cancel_button_fast", lambda *a, **k: None)

    rois = []
    collapse_roi = geo.roi_collapse_label(1280, 720)
    banner_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)

    def fake_ocr(_ctx, _img, rect):
        rois.append((rect.x, rect.y, rect.w, rect.h))
        if rect == banner_roi:
            return [OcrBox("回合 14", rect.x + 10, rect.y + 10, 80, 24, 0.99)]
        if rect == ready_roi:
            return [OcrBox("准备就绪", rect.x + 10, rect.y + 10, 80, 24, 0.99)]
        if rect == collapse_roi:
            return [OcrBox("收起", rect.x + 10, rect.y + 10, 40, 20, 0.99)]
        return []

    monkeypatch.setattr(vis, "_run_ocr", fake_ocr)
    st = vis.read_state(object(), frame, read_shop=False, read_covenants=False, read_hp=False)
    assert st.hp is None and not hp_calls
    rois.clear()
    assert vis.has_facing_prompt(object(), frame, include_sell=True, skip_mid_if_expanded=True) is False
    mid_box = (int(1280 * 0.22), int(720 * 0.24), int(1280 * 0.46), int(720 * 0.34))
    assert mid_box not in rois


@pytest.mark.parametrize("mode", [
    "immediate_change", "delayed_change", "bounded_timeout", "stop_event", "manual_pause", "phase_changed",
])
def test_boss_refresh_visual_settle_waits_for_shop_pixels_and_respects_interrupts(roll, mode):
    import numpy as np
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir

    g = roll
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    g.owner.geo = geo
    g.pf.state.round_num = 15
    old_img = np.full((720, 1280, 3), 40, dtype=np.uint8)
    new_img = old_img.copy()
    shop_roi = geo.roi_shop_display(1280, 720, 1.0)
    new_img[shop_roi.y:shop_roi.y + shop_roi.h, shop_roi.x:shop_roi.x + shop_roi.w] = 120

    frames = []
    if mode == "immediate_change":
        frames = [old_img, new_img]
    elif mode == "delayed_change":
        frames = [old_img, old_img, old_img, new_img]
    else:
        frames = [old_img] * 20

    def next_frame():
        return frames.pop(0) if frames else old_img

    g.actor.ctrl.post_screencap.return_value.get.side_effect = next_frame
    before_thumb = g.pf._capture_shop_strip_thumb()
    assert before_thumb is not None
    g.pf._boss_refresh_guard = (g.pf.state.match_epoch, 15, g.pf.state.my_seat, g.clock.now, before_thumb)

    orig_sleep = g.clock.sleep

    def step_sleep(d):
        orig_sleep(d)
        if mode == "manual_pause":
            g.control["paused"] = True
        elif mode == "phase_changed":
            g.pf.state.is_battle = True

    g.clock.sleep = step_sleep
    if mode == "stop_event":
        g.stop.set()

    ok = g.pf._wait_boss_refresh_visual_settle(stop_event=g.stop)
    assert g.pf._boss_refresh_guard is None
    assert g.pf.trace.ocr_calls == 0
    if mode == "immediate_change":
        assert ok is True and g.clock.now == 0.0
    elif mode == "delayed_change":
        assert ok is True and 0.17 <= g.clock.now <= 0.30
    elif mode == "bounded_timeout":
        assert ok is True and 0.94 <= g.clock.now <= 1.05
    else:
        assert ok is False
