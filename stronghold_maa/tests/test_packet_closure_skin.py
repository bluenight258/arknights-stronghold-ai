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


def _level_tile(vision, *, width=960, missing=None):
    img = closure(vision.geo, .9, height=540, opened=False)
    tile = img[432:480, 800:850]
    if missing != "left":
        cv2.fillConvexPoly(tile, np.array([[3, 19], [11, 24], [3, 29]]), (32, 36, 205))
    if missing != "right":
        cv2.fillConvexPoly(tile, np.array([[47, 19], [39, 24], [47, 29]]), (32, 36, 205))
    if missing != "level":
        cv2.putText(tile, "6", (17, 31), cv2.FONT_HERSHEY_SIMPLEX, .62, (212, 229, 42), 2)
    if missing == "ready":
        img[:100, 800:] = 24
    if missing == "dark":
        tile[tile[:, :, 0] == 24] = 160
    if missing == "open":
        draw_controls(vision.geo, img, .9)
    return cv2.resize(img, (width, width * 9 // 16))


def _sand_near_drawer(vision, width, missing=None):
    # On a 90% layout the 100% refresh sample can fall on the yellow board.
    img = _level_tile(vision, width=width, missing=missing)
    h, w = img.shape[:2]
    rp = vision.geo.refresh_btn(w, h, 1.)
    scale = vision.geo.base_scale(w, h)
    img[rp.y - round(16 * scale):rp.y + round(18 * scale),
        rp.x - round(84 * scale):rp.x + round(40 * scale)] = (74, 176, 228)
    return img


@pytest.mark.parametrize("width", [960, 1280, 1920])
def test_closure_closed_tile_scales_button_samples(vision, width):
    img = _sand_near_drawer(vision, width)
    assert vision._closure_badge_scale(img, vision.geo) == .9
    assert vision.has_lit_refresh(img, 1.) and not vision.has_lit_refresh(img, .9)
    assert vision.is_rest_ui_ready_fast(img, 1.) == (True, False)
    assert vision.is_rest_ui_ready_fast(img, .9) == (True, False)


@pytest.mark.parametrize("missing", ["left", "right", "level", "dark", "ready", "theme", "open"])
def test_closure_does_not_force_closed_on_incomplete_or_conflicting_badge(vision, missing):
    img = _sand_near_drawer(vision, 1280, missing)
    if missing == "theme":
        img[:70, 350:940] = 24
    if missing == "open":
        assert vision.has_lit_refresh(img, .9)
    else:
        assert not vision._closure_collapsed_badge(img)
    assert vision.is_shop_expanded_fast(img, 1.)


def test_packet_confirms_closed_closure_drawer_over_yellow_board(shop, monkeypatch):
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    pf, image = shop
    v = pf.owner.vision = StrongholdVision(pf.owner.geo, resolve_data_dir())
    pf.state.theme, pf.state.shop_expanded = "closure", True
    pf._receipt_context = object()
    st = pf.state.to_live_screen_state(pf.owner.geo)
    image[:] = closure(v.geo, 1.)
    assert v.is_shop_expanded_fast(image, 1.)
    pf.actor.ensure_shop_closed.side_effect = lambda _: np.copyto(image, _sand_near_drawer(v, 1280))
    assert pf._ensure_live_shop_closed_if_needed(st)
    assert not st.shop_expanded and not pf.state.shop_expanded
    assert pf._ensure_live_shop_closed_if_needed(st)
    pf.actor.ensure_shop_closed.assert_called_once_with(True)
    assert pf.actor.k == 1.


@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("missing", [None, "left", "right", "level", "dark", "ready", "open", "detail"])
def test_closure_faded_toggle_requires_complete_badge(vision, width, missing):
    from agent.vision import OcrBox
    im = _level_tile(vision, width=width, missing=missing)
    vision._custom_ocr_fn = lambda *_: [OcrBox("中", 1, 1, 1, 1, .94)]
    if missing == "detail":
        vision.has_detail_panel = lambda *_: True
    assert vision.shop_toggle_expanded(1, im) is (False if missing is None else None)


@pytest.mark.parametrize("words,expected", [
    ([("收起口", .838)], True), ([("展开口", .94)], False),
    ([("收起口", .79)], None), ([("起口", .96)], None),
    ([("收起口", .89), ("展开", .95)], None),
    ([("展开", .91), ("收起", .70)], None),
    ([("收起商店", .92)], None), ([("收起口口", .99)], None),
])
def test_closure_toggle_only_accepts_exact_text_or_one_arrow(vision, words, expected):
    from agent.vision import OcrBox
    im = closure(vision.geo, .9, height=540)
    vision._custom_ocr_fn = lambda *_: [OcrBox(t, 1, 1, 1, 1, p) for t, p in words]
    assert vision.shop_toggle_expanded(1, im) is expected


@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("missing", [None, 3, 4, 5])
def test_closure_zero_price_rings_follow_ui90_without_mixing_slots(vision, width, missing):
    img = closure(vision.geo, .9, height=540)
    for i in (3, 4, 5):
        rect = vision.geo.shop_card_rect(i, 960, 540, .9, theme="closure")
        center = round(rect.x + rect.w * .72), round(rect.y + rect.h * .05)
        color = (245, 242, 24) if i != missing else (235, 235, 235)
        cv2.ellipse(img, center, (3, 5), 0, 0, 360, color, 1)
    img = cv2.resize(img, (width, width * 9 // 16))
    assert vision._closure_free_slots(img, .9) == {3, 4, 5} - {missing}
    assert vision._has_free_pick_prices(img) is (missing is None)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_closure_pager_matches_right_aligned_zero_tags_and_names(vision, count):
    from agent.vision import OcrBox
    img = closure(vision.geo, .9, height=540)
    boxes = [OcrBox("收起", 874, 500, 31, 13), OcrBox("准备就绪", 880, 68, 53, 15),
             OcrBox("升级", 117, 493, 30, 13), OcrBox("IV", 132, 442, 14, 18)]
    names = {3: "霍尔海雅", 4: "卡达", 5: "伊桑"}
    offer = {i: names[i] for i in range(6 - count, 6)}
    for i, name in offer.items():
        rect = vision.geo.shop_card_rect(i, 960, 540, .9, theme="closure")
        center = round(rect.x + rect.w * .72), round(rect.y + rect.h * .05)
        cv2.ellipse(img, center, (3, 5), 0, 0, 360, (245, 242, 24), 1)
        boxes.append(OcrBox(name, 532 + (i - 3) * 109, 505, len(name) * 12, 13))
    vision._custom_ocr_fn = lambda im, r: [
        b for b in boxes if r.x <= b.cx < r.x + r.w and r.y <= b.cy < r.y + r.h]

    def read(expected):
        return vision.read_state(object(), img, k=.9, theme="closure", read_covenants=False,
                                 packet_short_offer=expected)

    result = read(offer if count < 3 else None)
    assert result.in_promo_pick and not result.shop_layout_conflict
    assert {i: c.name for i, c in result.shop_cards.items()} == offer
    if count < 3:
        assert not read(None).in_promo_pick
        assert read({**offer, 5: "真理"}).shop_layout_conflict
        assert read({3: "伊桑"}).shop_layout_conflict
        boxes.append(OcrBox("3", 800, 405, 10, 12))
        assert read(offer).shop_layout_conflict


def _beacon_screen(vision, *, missing=(), detail=None, score=.99, paid=False,
                   label="回合12", zoom=None, confirm=None):
    from agent.vision import OcrBox

    img = closure(vision.geo, .9, height=540)
    offer = {4: "蓝毒", 5: "锏"}
    boxes = [OcrBox("收起", 874, 500, 31, 13), OcrBox("准备就绪", 880, 68, 53, 15),
             OcrBox("升级", 117, 493, 30, 13), OcrBox("IV", 132, 442, 14, 18),
             OcrBox(label, 340, 12, 166, 19)]
    if paid:
        boxes.append(OcrBox("3", 800, 405, 10, 12))
    for i, name in offer.items():
        rect = vision.geo.shop_card_rect(i, 960, 540, .9, theme="closure")
        center = round(rect.x + rect.w * .72), round(rect.y + rect.h * .05)
        cv2.ellipse(img, center, (3, 5), 0, 0, 360, (245, 242, 24), 1)
        if i not in missing:
            boxes.append(OcrBox(name, rect.x + 21, 505, len(name) * 12, 13))

    def ocr(im, r):
        if zoom and r.y < 10 and 100 < r.w < 130:
            return [OcrBox(zoom, 341, 12, 50, 17, score)]
        if detail and r.y > 480 and r.w < 100 and 620 < r.x < 770:
            return [OcrBox(detail, r.x + 5, 505, len(detail) * 11, 13, score)]
        return [b for b in boxes if r.x <= b.cx < r.x + r.w and r.y <= b.cy < r.y + r.h]

    vision._custom_ocr_fn = ocr
    return vision.read_state(object(), img, k=.9, theme="closure", read_covenants=False,
                             packet_short_offer=offer, confirming_short_slot=confirm)


@pytest.mark.parametrize("slot,text", [(4, "蓝毒"), (5, "锏"), (5, "铜")])
def test_beacon_missing_name_must_be_read_in_its_column(vision, slot, text):
    st = _beacon_screen(vision, missing=[slot], detail=text)
    assert st.in_promo_pick and not st.shop_layout_conflict
    assert [(i, c.name, c.price, c.uncertain) for i, c in st.shop_cards.items()] == [
        (4, "蓝毒", 0, False), (5, "锏", 0, False)]


@pytest.mark.parametrize("kwargs", [
    dict(missing=[4, 5], detail="蓝毒"), dict(missing=[4], detail="真理"),
    dict(missing=[4], detail="蓝毒", score=.89), dict(missing=[5], detail="锏", paid=True),
    dict(missing=[4]), dict(missing=[5], detail="锏", confirm=5),
])
def test_beacon_does_not_fill_cards_from_packet(vision, kwargs):
    st = _beacon_screen(vision, **kwargs)
    assert st.shop_layout_conflict and not st.shop_cards


@pytest.mark.parametrize("label,zoom,score,expected", [
    ("回合2休息一下", "回合??", .99, (15, True)),
    ("回合2休息一下", "回合2", .99, (2, False)),
    ("回合2休息一下", "回合??", .80, (2, False)),
    ("回合2休息一下", "回合?", .99, (2, False)),
    ("回合2", "回合??", .99, (2, False)),
])
def test_beacon_merged_round_label_needs_two_visible_question_marks(vision, label, zoom, score, expected):
    st = _beacon_screen(vision, label=label, zoom=zoom, score=score)
    assert (st.round_num, st.is_question_round) == expected


@pytest.mark.parametrize("labels", [("拖拽至此售出",), ("售", "出"), ("拖拽", "展开"), ("收起", "售出")])
def test_visible_sell_zone_overrides_faded_level_tile(vision, labels):
    from agent.vision import OcrBox
    vision._custom_ocr_fn = lambda *_: [OcrBox(t, 1, 1, 1, 1, .92) for t in labels]
    assert vision.shop_toggle_expanded(1, _level_tile(vision)) is None


@pytest.mark.parametrize("frame_w,frame_h,x,y", [(1600, 1200, 0, 150), (2000, 900, 320, 0)])
@pytest.mark.parametrize("has_banner", [True, False])
def test_theme_and_level_badge_follow_active_viewport(vision, frame_w, frame_h, x, y, has_banner):
    from agent.vision import OcrBox
    area = _level_tile(vision, width=1600)
    img = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    if not has_banner:
        area[:80, 450:1150] = 24
        img[:75, :] = (200, 120, 60)  # 视口外同色装饰不能当成游戏顶栏
    img[y:y + 900, x:x + 1600] = area
    vision.geo.set_active_viewport(frame_w, frame_h, x, y, 1600, 900)
    vision._custom_ocr_fn = lambda *_: [OcrBox("中", 1, 1, 1, 1, .95)]
    assert (vision.detect_shop_theme(img, default="") == "closure") is has_banner
    assert vision.has_ready_button_fast(img, .9) is has_banner
    assert vision.shop_toggle_expanded(1, img) is (False if has_banner else None)


@pytest.mark.parametrize("stale_label", ["收起", "收起口"])
def test_open_caption_and_closed_level_tile_must_not_toggle(vision, stale_label):
    from agent.vision import OcrBox
    image = _level_tile(vision)
    vision._custom_ocr_fn = lambda *_: [OcrBox(stale_label, 1, 1, 1, 1, .96)]
    assert vision._closure_collapsed_badge(image)
    assert vision.shop_toggle_expanded(1, image) is None
