"""Co-op players can take over a submitted turn without another shopping pass."""
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import PixelRect
from agent.packet_capture import PacketIngestStatus
from agent.vision import OcrBox, StrongholdVision
from test_coop_cancel_guard import bridge, signal
from test_coop_prep_budget import clock, event, recovering


@pytest.fixture
def submitted(clock):
    b = bridge()
    b.source.status.return_value = PacketIngestStatus("active_plaintext", "passive_sniffer")
    s = b.pf.state
    s.board_units[(1, 2)] = dict(name="空弦", facing="right")
    s.board_entity_ids[(1, 2)] = 17
    b.pf.project_to_controller = Mock(return_value=s)
    b.pf._wait_for_ack_or_delta = Mock(return_value=False)
    actor = Mock(dry_run=False)
    cfg = dict(auto_ready=True, ready_only=True, round_entry_settle_sec=0)
    assert b.execute_rest_turn(None, cfg, actor=actor)["ready_clicked"]
    actor.click_ready.assert_called_once()
    b.pf.execute_rest_turn_packet_fast = Mock(return_value={"ready_clicked": True})
    return b


def test_cancel_after_submission_stays_manual_until_next_round(submitted, clock):
    b = submitted
    signal(b, 2, True)
    signal(b, 3)
    clock.now += 12
    assert b.waiting_for_manual_ready()
    assert not b.is_rest_turn_ready()[0]
    assert not b.execute_rest_turn(None, {}, actor=Mock())["actions"]
    b.pf.execute_rest_turn_packet_fast.assert_not_called()
    signal(b, 4, True)
    assert not b.waiting_for_manual_ready()
    signal(b, 5)
    clock.now += 12
    assert b.waiting_for_manual_ready()
    b.pf.state.apply_event(event(6, round_num=11))
    assert not b.waiting_for_manual_ready()
    assert b.is_rest_turn_ready()[0]


def test_cancel_consumed_by_action_poll_after_recovery(clock):
    b = bridge()
    b.recovery_ready(recovering(b))
    b.pf._consume_events([event(2, source_msg=307, seat=2)])
    clock.now += 9
    assert not b.is_rest_turn_ready()[0]
    assert b.waiting_for_manual_ready()


@pytest.mark.parametrize("updates", [
    dict(restored_from_cache=True), dict(view_seat=1), dict(seat=1), dict(round_num=9),
])
def test_unrelated_cancel_does_not_take_over(submitted, clock, updates):
    signal(submitted, 2, True)
    signal(submitted, 3, **updates)
    clock.now += 10
    assert submitted.pf.state.is_ready
    assert not submitted.waiting_for_manual_ready()


@pytest.mark.parametrize("change", ["same", "seat", "deadline", "map", "cache", "new"])
def test_manual_hold_survives_only_the_same_prep_reconnect(submitted, clock, change):
    b = submitted
    signal(b, 2)
    s = b.pf.state
    deadline = s.current_prep.deadline_id + int(change == "deadline")
    seat = 1 if change == "seat" else 2
    resume = dict(resume_prep_deadline_s=deadline, resume_prep_round=10) if change != "new" else {}
    s.apply_event(event(3, kind="ban_sync", source_msg=300, my_seat=seat,
                        map_id="other" if change == "map" else s.map_id,
                        restored_from_cache=change == "cache", **resume))
    s.apply_event(event(4, my_seat=seat, prep_deadline_s=deadline))
    clock.now += 10
    assert b.waiting_for_manual_ready() == (change == "same")


@pytest.fixture
def stale(submitted, clock):
    image = np.ones((720, 1280, 3), dtype=np.uint8)
    vision = StrongholdVision.__new__(StrongholdVision)
    vision.geo = Mock()
    vision.geo.resolve_viewport.return_value = (0, 0, 1280, 720)
    vision.geo.roi_collapse_label.return_value = PixelRect(1100, 620, 180, 100)
    vision.is_rest_ui_ready_fast = Mock(return_value=(True, False))
    vision.has_detail_panel = Mock(return_value=False)
    vision._run_ocr = Mock(return_value=[])
    context = object()

    def check():
        return submitted.clear_stale_ready_if_visible(image, vision, context=context, clock_fn=clock.monotonic)

    clock.now += 9
    return vision, check


@pytest.mark.parametrize("overlay", ["拖拽至此售出", "拖回中心区域取消", "detail", "error"])
def test_overlay_delays_recovery_then_only_ready_is_retried(submitted, stale, overlay):
    b = submitted
    vis, check = stale
    if overlay == "detail":
        vis.has_detail_panel.return_value = True
    elif overlay == "error":
        vis._run_ocr.side_effect = ValueError("unreadable")
    else:
        vis._run_ocr.return_value = [OcrBox(overlay, 0, 0, 80, 22)]
    assert not check()
    assert not b.is_rest_turn_ready()[0]
    vis.has_detail_panel.return_value = False
    vis._run_ocr.side_effect = None
    vis._run_ocr.return_value = []
    assert check()
    assert not check()
    b.execute_rest_turn(None, {}, actor=Mock())
    assert b.pf.execute_rest_turn_packet_fast.call_args.args[0]["ready_only"]


@pytest.mark.parametrize("change", ["facing", "identity", "bench"])
def test_changed_layout_without_cancel_preserves_manual_turn(submitted, stale, change):
    b = submitted
    _, check = stale
    s = b.pf.state
    if change == "facing":
        s.board_units[(1, 2)]["facing"] = "left"
    elif change == "identity":
        s.board_entity_ids[(1, 2)] += 1
    else:
        s.bench_units[0] = dict(name="卡达")
    assert not check()
    assert b.waiting_for_manual_ready()
    assert not b.is_rest_turn_ready()[0]


def test_retry_does_not_overwrite_late_manual_change(submitted, stale):
    _, check = stale
    assert check()
    submitted.pf.state.board_units[(1, 2)]["facing"] = "left"
    submitted.execute_rest_turn(None, {}, actor=Mock())
    submitted.pf.execute_rest_turn_packet_fast.assert_not_called()
    assert submitted.waiting_for_manual_ready()


def test_recovery_submission_does_not_reenter_ocr_turn(clock):
    b = bridge()
    b.recovery_ready(recovering(b))
    b.pf.execute_rest_turn_packet_fast = Mock(return_value={"ready_clicked": True})
    vis = Mock()
    vis.is_rest_ui_ready_fast.return_value = (True, False)
    vis.is_sell_overlay_visible.return_value = False
    clock.now += 10
    assert b.clear_stale_ready_if_visible(np.ones((9, 9)), vis, context=object(), clock_fn=clock.monotonic)
    result = b.execute_rest_turn(None, {}, actor=Mock())
    assert "recover_turn" not in result
    assert b.pf.execute_rest_turn_packet_fast.call_args.args[0]["ready_only"]


@pytest.mark.parametrize("field", ["match_epoch", "my_seat", "mode_id", "map_id"])
def test_stale_unlock_requires_the_submitting_player_and_match(submitted, stale, field):
    _, check = stale
    setattr(submitted.pf.state, field, "mode_multi_other" if field.endswith("_id") else 3)
    assert not check()
    assert not submitted.waiting_for_manual_ready()


@pytest.mark.parametrize("field, value", [
    ("my_seat", 1), ("in_promo_pick", True), ("roster_known", False),
])
def test_retry_cannot_start_a_new_plan_after_the_ui_check(submitted, stale, field, value):
    _, check = stale
    assert check()
    setattr(submitted.pf.state, field, value)
    submitted.execute_rest_turn(None, {}, actor=Mock())
    submitted.pf.execute_rest_turn_packet_fast.assert_not_called()
