"""Check real action coordinates against a simulated game. No controller or account required."""

from contextlib import nullcontext
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.actions import AutoInputStopped, NativeMaaActions
from agent.drag_shop import OcrDragShop
from agent.geometry import PixelPoint, StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import ACT_SELL_EQUIP, PacketFastController
from agent.packet_receipts import PendingReceipt


class Screen:
    info = {}
    succeeded = True

    def __init__(self):
        self.expanded = True
        self.ignore_toggle = False
        self.clicks = []
        self.swipes = []
        self.frames = []
        self.after_drag = lambda: None
        self.after_toggle = lambda: None
        self.image = np.ones((720, 1280, 3), dtype=np.uint8)
        self.phase = Obj(round_num=12, is_rest_phase=True, is_battle=False, is_ready=False, in_promo_pick=False)

    def wait(self):
        return self

    def get(self):
        return self.image

    def post_screencap(self):
        if self.frames:
            self.expanded = self.frames.pop(0)
        return self

    def post_click(self, x, y):
        self.clicks.append((x, y))
        if not self.ignore_toggle:
            self.expanded = not self.expanded
        self.after_toggle()
        return self

    def post_swipe(self, x, y, u, v, duration):
        self.swipes.append((x, y, u, v, self.expanded))
        self.after_drag()
        return self


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    g = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    c = Screen()
    actor = NativeMaaActions(c, g, 1280, 720, prefer_hotkeys=False)
    v = Mock()
    v.same_frame_ocr.side_effect = lambda *a: nullcontext()
    v.has_detail_panel.return_value = v.has_facing_prompt.return_value = False
    v.has_ready_button_fast.return_value = True
    v.is_rest_ui_ready_fast.side_effect = lambda *a, **kw: (True, c.expanded)
    v._has_free_pick_prices.return_value = False
    v.read_equip_replace_cancel.return_value = None
    v.read_state.side_effect = lambda *a, **kw: c.phase
    v.shop_toggle_expanded.side_effect = v.is_shop_expanded_fast.side_effect = lambda *a, **kw: c.expanded
    control = {"paused": False, "force_continue": True, "pending_commands": []}
    owner = Obj(geo=g, vision=v, read_manual_control=lambda: control, _state_round_token=lambda s: s.round_num)
    packets = []
    source = Obj(poll_events=lambda timeout: [packets.pop(0)] if packets else [],
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"),
                 is_eof=lambda: False)
    pf = PacketFastController(source, owner=owner, actor=actor, mapper=object())
    pf._receipt_context = object()
    pf.state.round_num = 12
    pf.state.is_rest_phase = pf.state.roster_known = True
    pf.state.money, pf.state.level = 4, 5
    pf.state.shop_cards = {4: dict(name="伊桑", kind="operator", price=1)}
    st = pf.state.to_live_screen_state(g, ui_scale=1.0)
    return Obj(c=c, g=g, a=actor, owner=owner, vis=v, pf=pf, st=st, packets=packets, control=control)


def ocr(sim):
    sim.a.drag_view = OcrDragShop(sim.owner, object(), sim.c.phase)
    return sim.a


@pytest.mark.parametrize("kind", ["gear", "bench_gear", "field", "bench", "move", "sell_hand", "sell_board"])
@pytest.mark.parametrize("scale", [0.9, 1.0])
def test_ocr_uses_closed_origin_and_reopens_for_receipt(sim, kind, scale):
    a, g, c = ocr(sim), sim.g, sim.c
    a.k = scale
    src = g.board_cell_point(2, 1, 1280, 720, shop_expanded=False, is_drag_start=True)
    hand = g.bench_slot_point(9, 1280, 720, shop_expanded=False, k=scale)
    item = g.equip_slot_point(0, 1280, 720, shop_expanded=False)
    dest = g.deploy_drag_target(3, 1, 1280, 720, shop_expanded=False)
    stale = PixelPoint(1, 1)
    if kind == "gear":
        a.equip_to_board_cell(0, 3, 1, shop_expanded=True)
        src = item
    elif kind == "bench_gear":
        a.equip_to_pixel(0, hand, shop_expanded=True)
        src, dest = item, hand
    elif kind == "field":
        a.deploy_from_bench(9, 3, 1, "right", shop_expanded=True, grip=stale)
        assert len(c.swipes) == 2 and not c.swipes[1][-1]
        src = hand
    elif kind == "bench":
        a.recall_from_board(2, 1, 9, shop_expanded=True)
        dest = hand
    elif kind == "move":
        a.move_board_unit(2, 1, 3, 1, shop_expanded=True)
    elif kind == "sell_hand":
        a.sell_bench_unit(9, shop_expanded=True, target_point=stale)
        src, dest = hand, g.sell_drop_zone(1280, 720, scale)
    else:
        a.sell_board_unit(2, 1, shop_expanded=True)
        dest = g.sell_drop_zone(1280, 720, scale)
    assert c.swipes[0] == (src.x, src.y, dest.x, dest.y, False)
    toggle = g.open_or_close_shop_btn(1280, 720, scale)
    assert c.clicks == [(toggle.x, toggle.y)] * 2 and c.expanded


@pytest.mark.parametrize("case", ["ignored", "changed", "promo", "blocked", "takeover", "failed_frame"])
def test_ocr_failed_close_cannot_send_a_drag_or_a_second_toggle(sim, case):
    a, c = ocr(sim), sim.c

    def change():
        if case == "changed":
            c.phase.round_num += 1
        elif case == "promo":
            c.phase.in_promo_pick = True
        elif case == "blocked":
            sim.vis.has_detail_panel.return_value = True
        elif case == "takeover":
            sim.control["pending_commands"] = ["stop"]
        elif case == "failed_frame":
            c.succeeded = False

    c.ignore_toggle = case == "ignored"
    c.after_toggle = change
    with pytest.raises(AutoInputStopped):
        a.equip_to_board_cell(1, 3, 1, shop_expanded=True)
    assert not c.swipes and len(c.clicks) == 1


@pytest.mark.parametrize("case", ["battle", "auto_open", "promo_open", "promo_closed", "facing", "modal", "manual"])
def test_ocr_no_blind_restore_after_drag(sim, case):
    a, c = ocr(sim), sim.c

    def change():
        if case == "battle":
            c.phase.is_battle = True
        elif case == "manual":
            sim.control["pending_commands"] = ["stop"]
        elif case in ("promo_open", "promo_closed", "auto_open"):
            c.phase.in_promo_pick = case.startswith("promo")
            c.expanded = case != "promo_closed"
        elif case == "facing":
            sim.vis.has_facing_prompt.return_value = True
        else:
            sim.vis.read_equip_replace_cancel.return_value = PixelPoint(120, 300)

    c.after_drag = change
    with (pytest.raises(AutoInputStopped) if case in ("manual", "battle") else nullcontext()):
        a.equip_to_board_cell(1, 3, 1, shop_expanded=True)
    assert len(c.swipes) == 1
    assert len(c.clicks) == (2 if case == "promo_closed" else 1)


@pytest.mark.parametrize("round_num,mode,kind,shop,delay", [
    (14, "mode_multi_abyss", "refresh", True, .40),
    (15, "mode_multi_abyss", "equip", False, .55),
    (13, "mode_multi_abyss", "equip", False, 0),
    (14, "mode_solo", "refresh", True, 0),
    (14, "mode_multi_abyss", "buy", True, 0),
    (14, "mode_multi_abyss", "refresh", False, 0),
    (15, "mode_multi_abyss", "equip", True, 0),
])
def test_packet_boss_wait_only_for_next_same_view_input(sim, monkeypatch, round_num, mode, kind, shop, delay):
    pf, st = sim.pf, sim.st
    pf.state.round_num = st.round_num = round_num
    pf.state.mode_id, sim.c.expanded = mode, shop
    now = [100.]
    monkeypatch.setattr("agent.packet_fast.time.monotonic", lambda: now[0])
    pf._record_boss_animation(PendingReceipt(pf.state, kind))
    now[0] += .10
    stop = Obj(is_set=lambda: False, wait=Mock(return_value=False))
    assert pf._prepare_live_action_view(st, shop=shop, stop_event=stop)
    if delay:
        stop.wait.assert_called_once_with(pytest.approx(delay-.10))
    else:
        stop.wait.assert_not_called()
    now[0] += 2
    stop.wait.reset_mock()
    assert pf._prepare_live_action_view(st, shop=shop, stop_event=stop)
    stop.wait.assert_not_called()
    assert not sim.c.clicks and not sim.c.swipes


@pytest.mark.parametrize("change", ["stop", "manual", "bench", "bag", "spectate", "round", "new_match"])
def test_boss_settling_debounces_before_any_toggle_and_rechecks_state(sim, change):
    pf, st = sim.pf, sim.st
    pf.state.round_num = st.round_num = 14
    pf.state.mode_id = "mode_multi_abyss"
    pf._record_boss_animation(PendingReceipt(pf.state, "equip"))

    def wait(_seconds):
        if change == "manual":
            sim.control["paused"] = True
        elif change == "bench":
            sim.packets.append(PacketEvent(seq=1, ts=1., kind="bench_sync",
                                           payload={"bench": [dict(slot=2, name="伊桑")]}))
        elif change == "bag":
            pf.state.equip_bag[4] = {"name": "蜂鸣器"}
        elif change == "spectate":
            pf.state.is_spectating = True
        elif change == "round":
            pf.state.round_num += 1
        elif change == "new_match":
            pf.state.match_epoch += 1
        return change == "stop"

    assert not pf._prepare_live_action_view(st, stop_event=Obj(is_set=lambda: False, wait=wait))
    assert not sim.c.clicks and not sim.c.swipes


@pytest.mark.parametrize("color,button", [((28, 179, 245), "refresh_btn"), ((241, 191, 80), "freeze_btn")])
@pytest.mark.parametrize("scale", [1.0, 0.9])
def test_structural_closed_tile_overrides_button_color(sim, monkeypatch, color, button, scale):
    from agent import classic_shop
    from agent.vision import StrongholdVision

    screen = np.full((720, 1280, 3), 22, np.uint8)
    pt = getattr(sim.g, button)(1280, 720, scale)
    screen[pt.y-20:pt.y+22, pt.x-70:pt.x+38] = color
    monkeypatch.setattr(classic_shop, "panel_scale", lambda *a, **kw: scale)
    monkeypatch.setattr(classic_shop, "collapsed_badge", lambda *a: True)
    v = StrongholdVision(sim.g, resolve_data_dir())
    assert not v.is_shop_expanded_fast(screen, k=scale)
    monkeypatch.setattr(classic_shop, "collapsed_badge", lambda *a: False)
    assert v.is_shop_expanded_fast(screen, k=scale)


@pytest.mark.parametrize("second", [True, False, None, "takeover"])
def test_implicit_reopen_after_sell_needs_a_stable_frame(sim, second):
    pf, st = sim.pf, sim.st
    pf.state.shop_expanded = st.shop_expanded = False
    pf._probe_live_shop_expanded = Mock(side_effect=[True, second])
    event = Mock()
    event.is_set.return_value = False
    event.wait.side_effect = lambda _: sim.control.update(paused=True) if second == "takeover" else False
    assert pf._prepare_live_action_view(st, shop=True, stop_event=event) is (second is True)
    assert not sim.c.clicks
    assert pf.state.shop_expanded is (second is True)
    assert pf._probe_live_shop_expanded.call_count == (1 if second == "takeover" else 2)


def test_packet_close_once_until_next_shop_gesture(sim):
    pf, st, c = sim.pf, sim.st, sim.c
    for _ in range(2):
        assert pf._prepare_live_action_view(st)
        assert not st.shop_expanded and not pf.state.shop_expanded
        view = pf._state_for_alphaark_observe(st)
        assert view.shop_expanded and view.shop_cards[4].name == "伊桑" and not st.shop_expanded
    assert len(c.clicks) == 1 and not c.expanded
    assert pf._ensure_live_shop_open_if_needed(st)
    assert len(c.clicks) == 2 and st.shop_expanded and c.expanded
    assert pf._prepare_live_action_view(st)
    assert len(c.clicks) == 3 and not c.expanded


@pytest.mark.parametrize("case", ["late", "ignored", "interrupted", "reward", "detail", "changed_bench", "blank"])
def test_packet_close_waits_for_camera_and_discards_stale_decisions(sim, case):
    pf, st, c = sim.pf, sim.st, sim.c

    def change():
        if case == "late":
            c.frames[:] = [False, True, True, False, False]
        elif case == "reward":
            sim.packets.append(PacketEvent(seq=1, ts=1., kind="round_sync",
                                          payload={"in_promo_pick": True, "round_num": 12}))
        elif case == "changed_bench":
            sim.packets.append(PacketEvent(seq=1, ts=1., kind="bench_sync",
                                          payload={"bench": [dict(slot=2, name="伊桑")]}))
        elif case == "detail":
            sim.vis.has_detail_panel.return_value = True
        elif case == "interrupted":
            sim.control["paused"] = True
        elif case == "blank":
            c.succeeded = False

    c.after_toggle = change
    c.ignore_toggle = case == "ignored"
    assert pf._prepare_live_action_view(st) is (case == "late")
    assert len(c.clicks) == 1 and not c.swipes
    if case == "late":
        assert not c.frames and not st.shop_expanded and not pf.state.shop_expanded
    if case == "ignored":
        assert st.shop_expanded and pf.state.shop_expanded


def test_dry_manual_and_offer_selection_have_no_extra_toggles(sim):
    sim.a.dry_run = True
    ocr(sim).sell_bench_unit(9, shop_expanded=True)
    assert not sim.c.swipes and not sim.c.clicks
    sim.a.dry_run = False
    sim.c.phase.in_promo_pick = True
    ocr(sim).select_shop_card(4, shop_expanded=True)
    assert not sim.c.swipes and len(sim.c.clicks) == 1
    assert sim.c.clicks[0] != (1199, 639)
    sim.a.drag_view = None
    sim.a.equip_to_pixel(1, PixelPoint(55, 66), shop_expanded=True)
    assert len(sim.c.swipes) == 1 and len(sim.c.clicks) == 1


@pytest.mark.parametrize("mode", ["ocr", "packet"])
def test_only_an_already_authorized_sale_can_drag_during_an_offer(sim, mode):
    sim.c.phase.in_promo_pick = sim.st.in_promo_pick = sim.pf.state.in_promo_pick = True
    sim.vis._has_free_pick_prices.side_effect = lambda *_: sim.c.expanded
    if mode == "ocr":
        ocr(sim).sell_bench_unit(9, shop_expanded=True)
    else:
        assert sim.pf._prepare_live_action_view(sim.st)
        sim.a.sell_bench_unit(9, shop_expanded=sim.st.shop_expanded)
    assert len(sim.c.swipes) == 1 and not sim.c.swipes[0][-1]
    assert len(sim.c.clicks) == (2 if mode == "ocr" else 1)


def test_restock_while_closed_only_updates_the_model(sim):
    pf = sim.pf
    assert pf._prepare_live_action_view(sim.st)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="shop_sync", payload={
        "shop_cards": [dict(slot=4, name="霍尔海雅", price=3, kind="operator")],
    }))
    live = pf.state.to_live_screen_state(sim.g, ui_scale=1.0)
    view = pf._state_for_alphaark_observe(live)
    assert view.shop_cards[4].name == "霍尔海雅" and view.shop_expanded
    assert not pf.state.shop_expanded and not live.shop_expanded and len(sim.c.clicks) == 1
    assert pf._prepare_live_action_view(live, shop=True)
    assert live.shop_expanded and sim.c.expanded and len(sim.c.clicks) == 2


@pytest.mark.parametrize("change", [
    "restock", "capacity", "refresh_cost", "freeze", "promo", "money", "battle", "unreadable", "takeover",
])
def test_packet_never_buys_stale_card_while_opening(sim, change):
    sim.c.expanded = sim.st.shop_expanded = sim.pf.state.shop_expanded = False
    sim.pf.state.shop_capacity = sim.st.shop_capacity = 6

    def update():
        if change == "takeover":
            sim.control["pending_commands"] = ["stop"]
        elif change == "unreadable":
            sim.c.succeeded = False
        else:
            delta = {"restock": {"shop_cards": [dict(slot=4, name="卡达", price=2)]},
                     "capacity": {"shop_capacity": 5}, "freeze": {"frozen": True},
                     "refresh_cost": {"refresh_cost": 0},
                     "promo": {"in_promo_pick": True},
                     "money": {"money": 1}, "battle": {"is_battle": True}}[change]
            sim.packets.append(PacketEvent(seq=1, ts=1., kind="round_sync", payload=delta))

    sim.c.after_toggle = update
    assert not sim.pf._prepare_live_action_view(sim.st, shop=True)
    assert len(sim.c.clicks) == 1 and not sim.c.swipes


@pytest.mark.parametrize("mirrored", [False, True])
def test_closed_ocr_control_read_preserves_boss_camera(sim, mirrored):
    from agent.vision import StrongholdVision

    g = sim.g
    vision = StrongholdVision(g, resolve_data_dir(), ocr_fn=lambda *_: [])
    g.set_board_layout(1280, 720, mirrored=mirrored, shifted=not mirrored)
    original = g.board_cell_point(1, 2, 1280, 720, shop_expanded=False, is_drag_start=True)
    vision.read_state(None, sim.c.image, read_shop=False, controls_only=True, preserve_camera=True)
    assert g.board_mirrored(1280, 720) == mirrored
    assert g.bench_shifted_right(1280, 720) != mirrored
    assert original == g.board_cell_point(1, 2, 1280, 720, shop_expanded=False, is_drag_start=True)


def test_packet_already_closed_drag_does_not_toggle_or_use_a_stale_pc_grip(sim):
    sim.c.expanded = False
    sim.pf._win32_bench_frame = (0., sim.c.image)
    assert sim.pf._prepare_live_action_view(sim.st)
    receipt = sim.pf._deploy_packet_bench(9, 2, 1, "left", sim.st, "伊桑")
    assert receipt.shop_expanded is False and receipt.grip is None
    assert not sim.c.clicks
    assert sim.c.swipes[0][:2] == (1034, 604)


@pytest.mark.parametrize("scale", [0.9, 1.0])
def test_packet_sell_item_uses_closed_origin_and_scaled_drop_zone(sim, scale):
    sim.a.k = scale
    sim.pf.state.equip_bag = {2: dict(name="维式重锤")}
    assert sim.pf._prepare_live_action_view(sim.st)
    receipt = sim.pf._execute_onnx_action(ACT_SELL_EQUIP, sim.st, dry_run=False)
    assert receipt.kind == "sell_equip"
    start = sim.g.equip_slot_point(2, 1280, 720, shop_expanded=False)
    end = sim.g.sell_drop_zone(1280, 720, scale)
    assert sim.c.swipes == [(start.x, start.y, end.x, end.y, False)]


@pytest.mark.parametrize("case", ["blank", "battle", "failed_open", "restock"])
def test_native_gestures_still_require_a_current_camera_without_ocr_review(sim, case):
    sim.pf._receipt_context = None
    shop = case in ("failed_open", "restock")
    sim.c.expanded = sim.st.shop_expanded = sim.pf.state.shop_expanded = not shop
    if case == "blank":
        sim.c.succeeded = False
    elif case == "battle":
        sim.vis.has_ready_button_fast.return_value = False
    elif case == "failed_open":
        sim.c.ignore_toggle = True
    else:
        sim.c.after_toggle = lambda: sim.packets.append(PacketEvent(
            seq=1, ts=1., kind="shop_sync", payload={"shop_cards": [dict(slot=4, name="卡达", price=2)]},
        ))
    assert not sim.pf._prepare_live_action_view(sim.st, shop=shop)
    assert not sim.c.swipes and len(sim.c.clicks) == int(shop)


@pytest.mark.parametrize("case", ["delayed", "open", "blocked", "manual", "round_change"])
def test_promotion_sale_returns_to_expanded_camera_without_repeating_gesture(sim, case):
    sim.c.phase.in_promo_pick = True
    sim.vis._has_free_pick_prices.return_value = True
    a = ocr(sim)
    def after_drag():
        if case == "delayed":
            sim.vis.has_detail_panel.side_effect = iter([True, True] + [False] * 10)
        if case == "open":
            sim.c.expanded = True
        if case == "blocked":
            sim.vis.has_detail_panel.return_value = True
        if case == "manual":
            sim.control["pending_commands"].append("pause")
        if case == "round_change":
            sim.c.phase.round_num = 13
    sim.c.after_drag = after_drag
    if case in ("delayed", "open"):
        a.sell_bench_unit(1, shop_expanded=True)
        assert sim.c.expanded and len(sim.c.clicks) == (2 if case == "delayed" else 1)
    else:
        with pytest.raises(AutoInputStopped):
            a.sell_bench_unit(1, shop_expanded=True)
        assert len(sim.c.clicks) == 1
    assert len(sim.c.swipes) == 1 and not sim.c.swipes[0][-1]
