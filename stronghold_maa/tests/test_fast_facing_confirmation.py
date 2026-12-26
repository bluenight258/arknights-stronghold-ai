"""Direction-only recovery for delayed cooperative placement receipts."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace as Box
from unittest.mock import Mock

import numpy as np
import pytest

from agent import packet_ocr_review
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent
from agent.packet_receipts import PendingReceipt
from test_fast_buy_confirmation import purchase


def move_case(monkeypatch, *, deploy=False):
    g = purchase(monkeypatch, promo=False)
    st = g.pf.state
    st.mode_id = "mode_multi_abyss"
    unit = dict(name="卡达", facing="right", elite=True)
    if deploy:
        st.bench_units = {6: dict(unit, slot=6)}
    else:
        st.board_units = {(2, 1): dict(unit, col=2, row=1)}
    g.r = PendingReceipt(st, "layout", slot=6 if deploy else None, origin=None if deploy else (2, 1),
                         target=(2, 0), facing="right", name="卡达")
    data = dict(source_msg=328, seat=4, my_seat=4, action="layout", units=[dict(unit, col=2, row=0)],
                bench=[], is_rest_phase=True, roster_known=True)
    g.done = PacketEvent(seq=402, ts=11., kind="action_ack", payload=data)
    g.owner.geo.facing_aim_segment.return_value = PixelPoint(605, 207), PixelPoint(881, 208)
    return g


@pytest.mark.parametrize("deploy", [True, False])
@pytest.mark.parametrize("case", [
    "confirmed", "ordinary", "no-ack", "late", "paused", "off", "blocked", "stop", "pending",
    "occupied", "wallet", "phase", "changed-seat", "other-target", "other-facing", "unknown",
    "disabled", "insufficient", "stale", "screen-error",
])
def test_only_a_verified_wheel_can_use_the_early_swipe(monkeypatch, case, deploy):
    g = move_case(monkeypatch, deploy=deploy)
    st = g.pf.state
    if case == "ordinary":
        g.batches.append([g.done])
    if case == "disabled":
        g.control["force_continue"] = False
    if case == "occupied":
        st.board_units[2, 0] = dict(name="阿米娅")
    if case == "unknown":
        st.roster_known = False

    def probe(r, *, prior=None, **kwargs):
        g.reads.append(g.clock.monotonic())
        if case == "insufficient":
            return None
        if case == "screen-error":
            raise ValueError("bad frame")
        if prior:
            assert prior == (511, 100)
            if case == "late":
                g.batches.append([g.done])
            if case == "blocked":
                g.control["click_inspect_uncertain"] = False
            if case == "off":
                g.control["force_continue"] = False
            if case == "paused":
                g.control["paused"] = True
            if case == "pending":
                g.control["pending_commands"] = [1]
            if case == "stop":
                g.stop.set()
            if case == "wallet":
                st.money -= 1
            if case == "phase":
                st.is_battle = True
            if case == "changed-seat":
                st.my_seat = 2
            if case == "stale":
                return None
        return 511, 100

    monkeypatch.setattr(packet_ocr_review, "pending_facing_marker", probe)
    # Isolate existing post-timeout recovery. Never permit a second swipe or
    # another drag after the quick check has already sent the direction.
    g.pf._review_timeout = Mock(return_value=None if case == "no-ack" else False)
    if case == "confirmed":
        g.actor.aim_on_tile.side_effect = lambda *a, **k: g.batches.append([g.done])
    target = (2, 3 if case == "other-target" else 0, "left" if case == "other-facing" else "right")
    ok, _ = g.pf._wait_ack_with_retry(
        401, "换位", g.retry, retries=1, receipt=g.r, on_status=g.log.append,
        stop_event=g.stop, facing_target=target, pause_on_timeout=False)
    assert ok == (case in ("confirmed", "ordinary", "late"))
    assert not g.actor.click.called and not g.retry.called
    assert g.actor.aim_on_tile.call_count == int(case in ("confirmed", "no-ack"))
    if g.actor.aim_on_tile.called:
        assert g.actor.aim_on_tile.call_args.args == g.owner.geo.facing_aim_segment.return_value
        g.owner.geo.facing_aim_segment.assert_called_once_with(2, 0, "right", 1280, 720)
    if ok:
        assert g.clock.monotonic() < 11.1 and g.pf.trace.ack_timeouts == 0
        assert g.pf.trace.ocr_assisted_acks == int(case == "confirmed")
    if case == "no-ack":
        assert g.pf.trace.ack_timeouts == 1 and g.clock.monotonic() <= 14.6
        assert g.r.aim_sent and (2, 0) not in st.board_units
    if case in ("ordinary", "disabled", "occupied", "unknown", "other-target", "other-facing"):
        assert not g.reads


@pytest.mark.parametrize("case", [
    "ok", "stable", "moved", "failed", "no-detail", "no-marker", "no-ready",
    "cancel-missing", "cancel-off", "name", "score", "phase", "shape", "empty",
])
def test_facing_marker_requires_a_live_tile_and_exact_operator(monkeypatch, case):
    g = move_case(monkeypatch)
    v = g.owner.vision
    job = Mock(succeeded=case != "failed")
    job.wait.return_value = job
    job.get.return_value = None if case == "empty" else np.ones((720, 960 if case == "shape" else 1280, 3), np.uint8)
    g.actor.ctrl.post_screencap.return_value = job
    v.has_detail_panel.return_value = case != "no-detail"
    v.has_ready_button_fast.return_value = case != "no-ready"
    v.find_facing_cancel_button_fast.return_value = None if case == "no-marker" else (511, 100)
    v.same_frame_ocr.return_value = nullcontext()
    v._run_ocr.return_value = [Box(text="镜匠" if case == "name" else "卡达", score=.8 if case == "score" else .999)]
    v.read_facing_cancel.return_value = None if case == "cancel-missing" else PixelPoint(
        374 if case == "cancel-off" else 502, 101)
    v.purchase_phase_active.return_value = case != "phase"
    prior = (516, 100) if case == "stable" else (410, 125) if case == "moved" else None
    marker = packet_ocr_review.pending_facing_marker(
        g.r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace, prior=prior)
    assert marker == ((511, 100) if case in ("ok", "stable") else None)
    assert not g.actor.aim_on_tile.called and not g.actor.click.called


@pytest.mark.parametrize("case", [
    "valid_elite_8", "wrong_elite_1", "wrong_same_elite_uid", "wrong_equip",
    "c2s_327", "foreign_seat", "seat_changed", "bench_ids_swapped",
])
def test_layout_receipt_and_snapshot_guard_same_name_uid_c2s327_and_seat(case):
    from agent.packet_fast import PacketMatchState

    st = PacketMatchState()
    equip = [{"name": "随身身份牌", "elite": False}] if case == "wrong_equip" else []
    st.apply_event(PacketEvent(seq=10, ts=1.0, kind="round_sync", payload={
        "source_msg": 306, "seat": 1, "my_seat": 1, "mode_id": "mode_multi_abyss",
        "round_num": 14, "money": 5, "level": 5, "is_rest_phase": True, "roster_known": True,
        "units": [], "shop_cards": [], "equip_bag": [],
        "bench": [
            {"slot": 1, "name": "承曦格雷伊", "elite": False, "entity_id": 1342, "equip_items": []},
            {"slot": 2, "name": "蕾缪安", "elite": False, "entity_id": 1093, "equip_items": []},
            {"slot": 5, "name": "蕾缪安", "elite": False, "entity_id": 1197, "equip_items": []},
            {"slot": 8, "name": "承曦格雷伊", "elite": True, "entity_id": 1191, "equip_items": equip},
        ],
    }))
    if case == "wrong_same_elite_uid":
        r = PendingReceipt(st, "layout", slot=2, target=(0, 3), facing="right", name="蕾缪安")
    else:
        r = PendingReceipt(st, "layout", slot=8, target=(0, 3), facing="right", name="承曦格雷伊")

    if case == "bench_ids_swapped":
        assert packet_ocr_review.movement_snapshot_current(r, st) is True
        st.bench_entity_ids[2], st.bench_entity_ids[5] = 1197, 1093
        assert packet_ocr_review.movement_snapshot_current(r, st) is False
        return

    if case == "valid_elite_8":
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 1, "my_seat": 1, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": True,
                       "entity_id": 1191, "equip_items": []}],
            "bench": [{"slot": 1, "name": "承曦格雷伊", "elite": False, "entity_id": 1342, "equip_items": []}],
        })
    elif case == "wrong_elite_1":
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 1, "my_seat": 1, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": False,
                       "entity_id": 1342, "equip_items": []}],
            "bench": [{"slot": 8, "name": "承曦格雷伊", "elite": True, "entity_id": 1191, "equip_items": []}],
        })
    elif case == "wrong_same_elite_uid":
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 1, "my_seat": 1, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "蕾缪安", "facing": "right", "elite": False,
                       "entity_id": 1197, "equip_items": []}],
            "bench": [{"slot": 2, "name": "蕾缪安", "elite": False, "entity_id": 1093, "equip_items": []}],
        })
    elif case == "wrong_equip":
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 1, "my_seat": 1, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": True,
                       "entity_id": 1191, "equip_items": []}],
            "bench": [{"slot": 1, "name": "承曦格雷伊", "elite": False, "entity_id": 1342, "equip_items": []}],
        })
    elif case == "c2s_327":
        ev = PacketEvent(seq=11, ts=2.0, kind="board_sync", payload={
            "source_msg": 327, "my_seat": 1, "roster_known": True, "incremental": False,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": True,
                       "entity_id": 1191, "equip_items": []}],
        })
    elif case == "foreign_seat":
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 2, "my_seat": 1, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": True,
                       "entity_id": 1191, "equip_items": []}],
            "bench": [],
        })
    else:
        ev = PacketEvent(seq=11, ts=2.0, kind="action_ack", payload={
            "source_msg": 328, "seat": 2, "my_seat": 2, "action": "layout", "roster_known": True,
            "units": [{"col": 0, "row": 3, "name": "承曦格雷伊", "facing": "right", "elite": True,
                       "entity_id": 1191, "equip_items": []}],
            "bench": [],
        })

    st.apply_event(ev)
    assert r.matches(ev, st) is (case == "valid_elite_8")
    if case == "seat_changed":
        assert r.interrupted(st) is True


@pytest.mark.parametrize("case", ["force_continue_off", "control_unavailable", "wrong_title"])
def test_unverified_bright_wheel_never_falls_back_to_blind_swipe_cancel_or_redrag(monkeypatch, case):
    g = move_case(monkeypatch, deploy=True)
    if case == "force_continue_off":
        g.control["force_continue"] = False
    elif case == "control_unavailable":
        g.control["control_unavailable"] = True
    monkeypatch.setattr(packet_ocr_review, "pending_facing_marker",
                        lambda *a, **k: g.reads.append(1) or None)
    g.pf._probe_live_frame_ui = Mock(return_value=(False, True))
    g.pf._last_probe_cancel_btn = (331, 294)
    live = Box(width=1280, height=720, shop_expanded=False)
    ok, _ = g.pf._wait_ack_with_retry(
        401, "上场", g.retry, retries=1, receipt=g.r, on_status=g.log.append,
        stop_event=g.stop, live_state=live, facing_target=(2, 0, "right"), pause_on_timeout=False,
    )
    assert not ok
    assert not g.actor.aim_on_tile.called
    assert not g.actor.click.called
    assert not g.actor.dismiss_detail_safe.called
    assert not g.retry.called
    if case in ("force_continue_off", "control_unavailable"):
        assert not g.reads and not g.r.aim_sent
