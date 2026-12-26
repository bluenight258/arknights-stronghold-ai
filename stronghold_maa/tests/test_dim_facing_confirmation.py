"""Boss deployment can dim the operator detail bar beneath the direction wheel."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import PixelPoint
from agent.packet_ocr_review import pending_facing_marker
from test_fast_facing_confirmation import move_case


def place(monkeypatch, *, rnd=14, deploy=True):
    g = move_case(monkeypatch, deploy=deploy)
    g.pf.state.round_num = g.r.round = rnd
    frame = np.zeros((720, 1280, 3), np.uint8)
    # Reproduce the observed bar plus the darkened board. The original frame
    # must be used for the recognizer, marker, cancellation and round checks.
    frame[328:334, :270] = (105, 69, 9)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame
    g.actor.ctrl.post_screencap.return_value = job
    vis = g.owner.vision
    vis.has_ready_button_fast.return_value = True
    vis.find_facing_cancel_button_fast.return_value = (331, 294)
    vis.has_detail_panel.side_effect = lambda img: bool((img[328, :, 0] > 120).sum() > 240)
    vis.same_frame_ocr.return_value = nullcontext()
    vis._run_ocr.return_value = [SimpleNamespace(text="卡达", score=.999)]
    vis.read_facing_cancel.return_value = PixelPoint(316, 287)
    vis.purchase_phase_active.return_value = True
    return g, vis, frame


@pytest.mark.parametrize("rnd", [14, 15])
@pytest.mark.parametrize("case", [
    "valid", "no-panel", "no-red-x", "displaced", "unstable", "no-ready", "wrong-title",
    "low-score", "no-sell-cancel", "wrong-phase", "empty-target", "promo", "move", "wrong-action",
])
def test_dimmed_panel_only_retries_for_a_verified_boss_deployment(monkeypatch, rnd, case):
    g, vis, frame = place(monkeypatch, rnd=rnd, deploy=case != "move")
    if case == "no-panel":
        frame[:] = 0
    elif case == "no-red-x":
        vis.find_facing_cancel_button_fast.return_value = None
    elif case == "displaced":
        vis.read_facing_cancel.return_value = PixelPoint(555, 330)
    elif case == "no-ready":
        vis.has_ready_button_fast.return_value = False
    elif case == "wrong-title":
        vis._run_ocr.return_value[0].text = "卡缇"
    elif case == "low-score":
        vis._run_ocr.return_value[0].score = .89
    elif case == "no-sell-cancel":
        vis.read_facing_cancel.return_value = None
    elif case == "wrong-phase":
        vis.purchase_phase_active.return_value = False
    elif case == "empty-target":
        g.r.target = None
    elif case == "promo":
        g.r.promo = True
    elif case == "wrong-action":
        g.r.kind = "bench"
    raw = frame.copy()
    prior = (244, 324) if case == "unstable" else (331, 294)
    result = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(),
                                   trace=g.pf.trace, prior=prior)
    assert result == ((331, 294) if case == "valid" else None)
    if case == "valid":
        assert vis.has_detail_panel.call_count == 2
        assert vis.find_facing_cancel_button_fast.call_args.args[0] is frame
        for fn in (vis._run_ocr, vis.read_facing_cancel, vis.purchase_phase_active):
            assert fn.call_args.args[1] is frame
    assert np.array_equal(raw, frame)
    assert not g.actor.click.called and not g.actor.aim_on_tile.called


@pytest.mark.parametrize("rnd", [1, 12, 13, 16])
def test_normal_rounds_still_require_original_panel(monkeypatch, rnd):
    g, vis, _ = place(monkeypatch, rnd=rnd)
    assert pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(),
                                 trace=g.pf.trace) is None
    assert vis.has_detail_panel.call_count == 1
    assert not vis._run_ocr.called


@pytest.mark.parametrize("case", ["accepted", "missing-second", "late", "manual", "no-ack"])
def test_dimmed_direction_only_once_with_live_receipt(monkeypatch, case):
    g, vis, _ = place(monkeypatch)
    g.pf._review_timeout = Mock(return_value=False)
    second = [False]

    def confirm(*args, **kwargs):
        if second[0]:
            if case == "missing-second":
                return None
            if case == "late":
                g.batches.append([g.done])
            if case == "manual":
                g.control["paused"] = True
        second[0] = True
        return PixelPoint(316, 287)

    vis.read_facing_cancel.side_effect = confirm
    if case == "accepted":
        g.actor.aim_on_tile.side_effect = lambda *a, **kw: g.batches.append([g.done])
    ok, _ = g.pf._wait_ack_with_retry(
        401, "上场", g.retry, retries=1, receipt=g.r, on_status=g.log.append,
        stop_event=g.stop, facing_target=(2, 0, "right"), pause_on_timeout=False,
    )
    assert ok == (case in ("accepted", "late"))
    assert vis.read_facing_cancel.call_count == 2
    assert g.actor.aim_on_tile.call_count == int(case in ("accepted", "no-ack"))
    assert not g.actor.click.called and not g.retry.called
    if case == "no-ack":
        assert (2, 0) not in g.pf.state.board_units


@pytest.mark.parametrize("layout", ["mirrored", "shifted"])
def test_pending_facing_marker_preserves_boss_mirror_and_shift_layout(monkeypatch, layout):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir

    g, vis, frame = place(monkeypatch, rnd=14, deploy=True)
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    vis.geo = geo
    g.r.target = (0, 3)
    geo.set_board_layout(1280, 720, mirrored=(layout == "mirrored"), shifted=(layout == "shifted"))
    before_seg = geo.facing_aim_segment(0, 3, "right", 1280, 720)
    before_bench8 = geo.bench_slot_point(8, 1280, 720, shop_expanded=True)
    p0 = geo.deploy_drag_target(0, 3, 1280, 720, shop_expanded=False)
    rx = (p0.x - 137, p0.y - 147)
    vis.find_facing_cancel_button_fast.return_value = rx
    vis.read_facing_cancel.return_value = PixelPoint(rx[0] - 10, rx[1] - 7)

    result = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert result == rx
    assert geo.board_mirrored(1280, 720) is (layout == "mirrored")
    assert geo.bench_shifted_right(1280, 720) is (layout == "shifted")
    assert geo.facing_aim_segment(0, 3, "right", 1280, 720) == before_seg
    assert geo.bench_slot_point(8, 1280, 720, shop_expanded=True) == before_bench8


@pytest.mark.parametrize("mirrored,target,rx,expected", [
    (False, (0, 3), (331, 294), True),
    (False, (0, 3), (659, 230), False),
    (False, (4, 2), (659, 230), True),
    (True, (0, 3), (586, 304), True),
    (True, (0, 3), (331, 294), False),
])
def test_pending_facing_marker_anchors_red_x_to_target_cell(monkeypatch, mirrored, target, rx, expected):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir

    g, vis, _ = place(monkeypatch, rnd=14, deploy=True)
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    geo.set_board_layout(1280, 720, mirrored=mirrored)
    vis.geo = geo
    g.r.target = target
    vis.find_facing_cancel_button_fast.return_value = rx
    vis.read_facing_cancel.return_value = PixelPoint(rx[0] - 8, rx[1] - 6)
    result = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert (result == rx) is expected


@pytest.mark.parametrize("observed,expected", [
    ((1, 55), True),
    ((0, 60), False),
    ((None, None), False),
])
def test_pending_facing_marker_verifies_elite_grade_for_same_name_bench_conflict(monkeypatch, observed, expected):
    g, vis, _ = place(monkeypatch, rnd=14, deploy=True)
    g.r.name = "承曦格雷伊"
    g.r.slot = 8
    g.r.bench = {
        1: {"slot": 1, "name": "承曦格雷伊", "elite": False, "equips": [], "equip_items": [], "is_summon": False},
        8: {"slot": 8, "name": "承曦格雷伊", "elite": True, "equips": [], "equip_items": [], "is_summon": False},
    }
    vis._run_ocr.return_value = [SimpleNamespace(text="承曦格雷伊", score=.999)]
    vis._parse_detail_level_and_elite.return_value = observed
    result = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert (result == (331, 294)) is expected
    vis._parse_detail_level_and_elite.assert_called_once()



def _wheel_strip():
    # Right-hand seat, 1280×720. White diamond splits the dim and lit portions.
    strip = np.zeros((134, 421, 3), np.uint8)
    for y in range(35, 42):
        edge = 228 + (y - 35)
        strip[y, :edge] = (81, 57, 17)
        strip[y, edge:edge + 9] = (255, 255, 255)
        strip[y, edge + 9:355] = (143, 108, 45)
    return strip


@pytest.mark.parametrize("factor", [.75, 1., 1.125, 1.5, 2.])
def test_split_facing_stripe_respects_scale_and_is_read_only(factor):
    import cv2
    from agent.packet_ocr_review import _split_wheel_bar

    sample = cv2.resize(_wheel_strip(), None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    before = sample.copy()
    assert _split_wheel_bar(sample)
    assert np.array_equal(sample, before)


@pytest.mark.parametrize("fault", [
    "one-row", "no-edge", "empty-gap", "too-wide", "no-dim", "no-lit", "board-tint", "off-left",
])
def test_split_facing_stripe_needs_both_bar_segments_and_a_narrow_white_edge(fault):
    from agent.packet_ocr_review import _split_wheel_bar

    sample = _wheel_strip()
    if fault == "one-row":
        sample[36:] = 0
    elif fault == "no-edge":
        sample[35:42, 218:250] = (141, 109, 45)
    elif fault == "empty-gap":
        sample[35:42, 225:245] = 0
    elif fault == "too-wide":
        sample[35:42, 215:249] = 255
    elif fault == "no-dim":
        sample[sample[:, :, 0] == 81] = (143, 108, 45)
    elif fault == "no-lit":
        sample[sample[:, :, 0] == 143] = (81, 57, 17)
    elif fault == "board-tint":
        sample[10:100] = sample[35].copy()
    elif fault == "off-left":
        sample[:, :70] = 0
    assert not _split_wheel_bar(sample)


@pytest.mark.parametrize("case", ["valid", "name-changed", "cancel-gone", "round-changed"])
def test_white_edge_still_needs_the_original_boss_and_second_frame(monkeypatch, case):
    g, vis, frame = place(monkeypatch)
    frame[293:427, :421] = _wheel_strip()
    vis.has_detail_panel.return_value = False
    vis.has_detail_panel.side_effect = None
    vis._crop_rect.return_value = frame[293:427, :421]
    mark = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(), trace=g.pf.trace)
    assert mark == (331, 294)
    if case == "name-changed":
        vis._run_ocr.return_value[0].text = "卡缇"
    elif case == "cancel-gone":
        vis.read_facing_cancel.return_value = None
    elif case == "round-changed":
        g.r.round = 13
    again = pending_facing_marker(g.r, owner=g.owner, actor=g.actor, context=object(),
                                  trace=g.pf.trace, prior=mark)
    assert again == (mark if case == "valid" else None)
    assert not g.actor.click.called and not g.actor.aim_on_tile.called
