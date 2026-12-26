"""Closure readiness and first purchase after switching skin. No device or private images."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.geometry import StrongholdGeometry, shop_upgrade_center
from agent.onnx_brain import resolve_data_dir
from agent.packet_fast import BackgroundPacketBridge
from agent.vision import StrongholdVision
from test_classic_battle import _battle, _closure_countdown
from test_packet_shop_scale import shop
from test_live_guards import game, screen


@pytest.fixture
def vision():
    data = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)


def draw_controls(geo, image, k, color=(84, 42, 195), *, opened=True):
    h, w = image.shape[:2]
    pt = geo.ready_btn(w, h, k)
    scale = geo.base_scale(w, h) * k
    cv2.rectangle(image, (pt.x - round(88 * scale), pt.y - round(23 * scale)),
                  (pt.x + round(70 * scale), pt.y + round(23 * scale)), color, -1)
    if opened:
        rp = geo.refresh_btn(w, h, k)
        cv2.rectangle(image, (rp.x - round(84 * scale), rp.y - round(16 * scale)),
                      (rp.x + round(40 * scale), rp.y + round(18 * scale)), (30, 210, 240), -1)


def closure(geo, k=1.0, *, height=720, opened=True, color=(84, 42, 195)):
    width = height * 16 // 9
    im = np.full((height, width, 3), 24, np.uint8)
    im[height // 80:height // 12, width // 3:2 * width // 3] = (200, 120, 60)
    draw_controls(geo, im, k, color, opened=opened)
    return im


@pytest.mark.parametrize("k", [.9, 1.])
@pytest.mark.parametrize("height", [360, 540, 720, 1080])
@pytest.mark.parametrize("opened", [False, True])
def test_closure_readiness(vision, k, height, opened):
    im = closure(vision.geo, k, height=height, opened=opened)
    bridge = BackgroundPacketBridge(Mock(), owner=SimpleNamespace(geo=vision.geo))
    s = bridge.pf.state
    s.round_num = 3
    s.my_seat = 2
    assert vision.is_rest_ui_ready_fast(im, k) == (True, opened)
    res = bridge.check_client_ui_gate(im, vision, k=k, clock_fn=lambda: 123.)
    if not opened:
        assert res == (False, "waiting_shop_open")
        res = bridge.check_client_ui_gate(im, vision, k=k, clock_fn=lambda: 127.)
    assert res == (True, "ui_and_shop_ready" if opened else "ready_shop_collapsed")
    assert s.theme == "closure" and s.shop_expanded is opened


@pytest.mark.parametrize("color,ready", [((20, 20, 220), False), ((16, 16, 16), False),
                                       ((170, 175, 47), True), ((84, 42, 195), True)])
def test_color_gate(vision, color, ready):
    assert vision.has_ready_button_fast(closure(vision.geo, color=color)) is ready


@pytest.mark.parametrize("rd", [14, 15])
@pytest.mark.parametrize("banner", [_battle, _closure_countdown])
def test_boss_transition_is_not_a_ready_shop(vision, rd, banner):
    im = banner()
    draw_controls(vision.geo, im, 1.)
    bridge = BackgroundPacketBridge(Mock(), owner=SimpleNamespace(geo=vision.geo))
    s = bridge.pf.state
    s.mode_id, s.round_num, s.my_seat = "mode_multi_abyss", rd, 2
    assert not vision.has_ready_button_fast(im)
    for t in (100., 117., 134.):
        assert not bridge.check_client_ui_gate(im, vision, clock_fn=lambda: t)[0]
    assert s.theme == "terminal"
    assert bridge.check_client_ui_gate(closure(vision.geo), vision, clock_fn=lambda: 135.)[0]
    assert s.theme == "closure"


@pytest.mark.parametrize("k", [.9, 1.])
@pytest.mark.parametrize("capacity", [4, 5, 6])
def test_late_theme_change_updates_both_clicks(shop, k, capacity):
    pf, image = shop
    geo = pf.owner.geo
    pf.owner.vision = StrongholdVision(geo, resolve_data_dir())
    pf.actor.k = k
    pf.state.width, pf.state.height = 1280, 720
    pf.state.shop_capacity = capacity
    st = pf.state.to_live_screen_state(geo, ui_scale=k)
    assert st.theme == "terminal"
    image[:] = closure(geo, k)
    pf._receipt_context = object()
    assert pf._ensure_live_shop_open_if_needed(st) is False
    assert st.theme == pf.state.theme == "closure"
    assert st.upgrade_button_center == shop_upgrade_center(geo, capacity, 1280, 720, k=k, theme="closure")
    for slot in range(6 - capacity, 6):
        pf._buy_shop_card_safe(slot, st, geo)
        args = pf.actor.buy_shop_card.call_args.kwargs
        rect = geo.shop_card_rect(slot, 1280, 720, k, "closure")
        assert args["tap_point"] == (rect.center.x, round(rect.y + rect.h * .64))
        assert args["confirm_point"] == (rect.center.x, rect.y + round(rect.h * .78))
        assert st.shop_cards[slot].norm_rect == geo.shop_card_norm_rect(slot, 1280, 720, k, "closure")


@pytest.mark.parametrize("block", ["detail", "no-ready", "free"])
def test_obscured_or_unready_probe_cannot_change_theme(shop, block):
    pf, image = shop
    v = pf.owner.vision = StrongholdVision(pf.owner.geo, resolve_data_dir())
    image[:] = closure(v.geo, color=(20, 20, 220) if block == "no-ready" else (84, 42, 195))
    v.has_detail_panel = lambda img: block == "detail"
    v._has_free_pick_prices = lambda img: block == "free"
    pf._receipt_context = object()
    pf._probe_live_frame_ui()
    assert pf._shop_input_blocked
    assert pf.state.theme == "terminal"


def test_activity_badge_is_not_a_pink_ready_button(vision):
    im = np.full((720, 1280, 3), 24, np.uint8)
    im[:58, 450:840] = (35, 80, 210)
    # 90% HUD. The NEW label overlaps more than 22% of the sample.
    im[82:90, 1189:1244] = (70, 45, 195)
    bridge = BackgroundPacketBridge(Mock(), owner=SimpleNamespace(geo=vision.geo))
    bridge.pf.state.ui_scale = .9
    bridge.pf.state.round_num = 1
    assert not vision.has_ready_button_fast(im, .9)
    for t in (1., 5.):
        assert bridge.check_client_ui_gate(im, vision, clock_fn=lambda: t) == (False, "waiting_client_rest_ui")


def test_implicit_scale_matches_manual_check_and_ready_recovery(vision):
    bridge = BackgroundPacketBridge(Mock(), owner=SimpleNamespace(geo=vision.geo))
    bridge.pf.state.round_num = 2
    bridge.pf.state.ui_scale = .9
    bridge._last_ready_round = 2
    bridge._last_ready_ts = 1.
    im = closure(vision.geo, .9)
    vision.is_rest_ui_ready_fast = Mock(wraps=vision.is_rest_ui_ready_fast)
    assert bridge.clear_stale_ready_if_visible(im, vision, clock_fn=lambda: 12.)
    assert bridge.check_client_ui_gate(im, vision, clock_fn=lambda: 13.) == (True, "ui_and_shop_ready")
    assert [call.kwargs["k"] for call in vision.is_rest_ui_ready_fast.call_args_list] == [.9, .9]


@pytest.mark.parametrize("case", ["battle", "menu", "ready", "wrong-round", "same", "late", "broken"])
def test_timeout_in_lobby_does_not_release_new_input(game, case):
    ctrl, _, _ = game
    ctrl._save_live_preview = Mock()
    ctrl.load_pending_memory_override = Mock()
    ctrl._watching_teammate = Mock(return_value=False)
    bridge = ctrl._packet_bridge = Mock()
    bridge.pf.state = SimpleNamespace(round_num=2, ui_scale=.9)
    bridge.is_decision_active.return_value = False
    bridge.waiting_for_manual_ready.return_value = False
    bridge.is_rest_turn_ready.side_effect = [(True, "ok"), (case != "late", "next")]
    bridge.check_client_ui_gate.return_value = True, "ui_wait_timeout_fallback"
    ctrl.vision.read_state = Mock(return_value=screen(
        round_num=3 if case == "wrong-round" else 2, is_rest_phase=case != "menu",
        is_ready=case == "ready", is_battle=case == "battle"))
    if case == "broken":
        ctrl.vision.read_state.side_effect = ValueError("unknown screen")
    ok, info = ctrl.check_rest_phase(object(), np.ones((720, 1280, 3), np.uint8))
    assert ok is (case == "same")
    assert info["source"] == ("packet_fast" if ok else "packet_fast_wait_ui")
    assert ctrl.vision.read_state.call_args.kwargs == {
        "read_shop": False, "k": .9, "controls_only": True, "preserve_camera": True,
    }


def _solo_game(game):
    ctrl, _, device = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "force_continue": True, "paused": False})
    ctrl._watching_teammate = Mock(return_value=False)
    ctrl._clear_screen_overlays_for_force_continue = Mock(return_value=False)
    ctrl.vision.read_state = Mock(return_value=screen(
        round_num=1, remaining_deploy=8, money=4, shop_expanded=False,
        shop_cards={}, raw_ready="准备就绪", is_rest_phase=True))
    ctrl.vision.detect_occupied_bench_slots = Mock(return_value=[8])
    ctrl.vision.read_equip_replace_cancel = Mock(return_value=None)
    ctrl._execute_rest_turn_ocr_body = Mock(return_value={
        "ok": True, "actions": ["部署"], "ready_submitted": False, "gestures": 1,
    })
    bridge = Mock()
    bridge.recovery_current.return_value = True
    bridge.suspend_projection_for_ocr.side_effect = nullcontext
    packet = dict(recover_turn=(5, 1), degraded_reason="observe_aborted", ocr_turn=False,
                  blocked_shop=(19,), recovery_locks=("equip_bag",), actions=["开始"])
    cfg = dict(mode="auto", auto_ready=True, play_mode="solo")
    return ctrl, device, bridge, packet, cfg


def test_empty_board_handoff_preserves_the_recovery_turn_and_locks(game, monkeypatch):
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)
    ctrl, device, bridge, packet, cfg = _solo_game(game)
    out = ctrl._recover_packet_turn(object(), device, cfg, bridge, packet)
    ctrl._execute_rest_turn_ocr_body.assert_called_once()
    sent = ctrl._execute_rest_turn_ocr_body.call_args.args[-1]
    assert sent["_packet_recovery_turn"] == (5, 1)
    assert sent["_packet_recovery_locks"] == ("equip_bag",)
    assert sent["_packet_blocked_shop"] == (19,)
    assert out["actions"][0] == "开始" and out["actions"][-1] == "部署"
    assert not device.clicks and not device.swipes
    assert not ctrl.read_manual_control()["paused"]
    bridge.recovery_ready.assert_not_called()


@pytest.mark.parametrize("case", ["manual", "stop", "next-turn", "ready", "wrong-kind", "unknown"])
def test_empty_board_does_not_override_new_control_or_a_missing_turn(game, case):
    ctrl, device, bridge, packet, cfg = _solo_game(game)
    if case == "wrong-kind":
        packet["degraded_reason"] = "ack_timeout"

    def finish(*args, **kwargs):
        if case == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if case == "stop":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "force_continue": False})
        if case == "next-turn":
            bridge.recovery_current.return_value = False
        return dict(empty_board_blocked=case != "unknown", ready_clicked=case == "ready")

    ctrl._force_submit_ready_continue = Mock(side_effect=finish)
    ctrl._recover_packet_turn(object(), device, cfg, bridge, packet)
    ctrl._execute_rest_turn_ocr_body.assert_not_called()
    assert not device.clicks and not device.swipes
