"""联机悬赏右边缘残字、淘汰转观战的离线回归。所有触控只发送给伪设备。"""

from pathlib import Path
import sys
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT.parent / "stronghold_rl_ai"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agent.coop_support import PLAY_MODE_COOP, PLAY_MODE_SOLO, is_coop_spectator_view
from agent.main import StrongholdAgentController, _AutoInputStopped
from agent.packet_fast import BackgroundPacketBridge, PacketEvent, PacketFastController, PacketMatchState
from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder
from agent.vision import OcrBox
from test_coop_overhaul import _draw_card_patch, _FakeController
from test_packet_fast import _ScriptedPacketSource
from test_stronghold_proto import _build_300_payload, _build_302_payload


@pytest.fixture
def ctrl():
    obj = StrongholdAgentController()
    obj._play_mode = PLAY_MODE_COOP
    obj._save_live_preview = Mock()
    obj._save_ai_memory_snapshot = Mock()
    return obj


def _screen(fragment="可放", turn="当前轮到你决策", scale=1.0):
    """据 1280x720 的卡片标题、两行正文和右栏残字位置生成像素与 OCR 框。"""
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)

    def box(text, *coords):
        return OcrBox(text, *(round(n * scale) for n in coords), .99)

    header = [box("悬赏决策", 178, 29, 184, 48)]
    if turn:
        header.append(box(turn, 945, 31, 143, 25))
    body = []
    for i, name in enumerate(("大鲍勃", "自在", "杰斯顿", "陷落雪祀", "碎骨", "弑君者")):
        x, y = 184 + 342 * (i % 3), 137 + 298 * (i // 3)
        _draw_card_patch(img, x - 10, y - 22, x + 270, y + 159)
        body.extend([
            box(name + "·悬赏", x + 100, y, 115, 24),
            box("为自身下场作战添加1个" + name, x, y + 72, 251, 20),
            box("将其击倒者获得1资金", x, y + 97, 154, 16),
        ])
    body.extend([box(fragment, 1144, 452, 45, 26), box("火", 1158, 519, 20, 15)])
    return cv2.resize(img, None, fx=scale, fy=scale), header, body


@pytest.mark.parametrize("fragment,scale", [("可放", 1), ("可放置", 1), ("可放置角", 1.5), ("可 放", .75)])
def test_clipped_hud_keeps_six_real_cards_and_only_clicks_once(ctrl, fragment, scale):
    img, head, body = _screen(fragment, scale=scale)
    _, other, _ = _screen(fragment, "等待其他博士选择", scale)
    dev = _FakeController([img])
    with patch.object(ctrl.vision, "_run_ocr", side_effect=[head, body, head, body, other, body]), patch("time.sleep"):
        ok, info = ctrl.detect_reward_decision(None, img)
        assert ok and info["layout"] == "coop_2x3" and info["option_count"] == 6
        result = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
    assert result["picked"] and len(dev.clicks) == 1
    x, y = dev.clicks[0]
    assert any((174 + 342 * col) * scale < x < (454 + 342 * col) * scale
               and (115 + 298 * row) * scale < y < (296 + 298 * row) * scale
               for col in range(3) for row in range(2))


@pytest.mark.parametrize("turn", ["等待其他博士选择", ""])
def test_no_tap_during_other_turn_or_transition(ctrl, turn):
    img, head, body = _screen(turn=turn)
    dev = _FakeController([img])
    with patch.object(ctrl.vision, "_run_ocr", side_effect=[head, body]):
        result = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
    assert result["picked"] is None and not dev.clicks


def test_edge_filter_does_not_discard_unknown_card_or_normal_text(ctrl):
    img, head, body = _screen("额外奖励")
    for seventh in (body[-2], OcrBox("可放", 480, 337, 45, 26, .99)):
        with patch.object(ctrl.vision, "_run_ocr", side_effect=[head, body[:-2] + [seventh]]):
            result = ctrl.vision.read_reward_decision_screen(None, img, coop_mode=True)
        assert not result.options and "too_many_clusters:7" in result.skipped_reasons


def _feed(dec, msg, data):
    return dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=msg, data=data, role="battle"))


def _turn(dec, view, rd, hp, code=3):
    players = [
        {"seat": seat, "hp": life, "level": 4, "gold": seat + 2, "price": 3,
         "chars": [(100 + seat, 0, [])], "items": [], "units": [(100 + seat, 5, 3, 1, 0)]}
        for seat, life in enumerate([hp, 11, 3, 0], 1)
    ]
    return _build_302_payload(receiver_seat=view, code=code, round_num=rd, team_segs=players,
                              bond_ids=dec.catalog.bond_identifiers)


def _opening(embedded=None):
    return _build_300_payload(
        mode_id="mode_multi_abyss", map_id="act3autochess_m04", boss_id="boss_1", hidden_boss_id="boss_2",
        banned_map={"yanShip": [10]}, diy_entries=[], embedded_302=embedded,
        players=[{"uid": str(10000 + i), "seat": i, "nick": f"P{i}", "band": "band_amiya"} for i in range(1, 5)],
    )


def _watch_event():
    return PacketEvent(seq=2, ts=2., kind="round_sync", payload={
        "source_msg": 302, "round_num": 11, "my_seat": 1, "view_seat": 2,
        "is_spectating": True, "is_rest_phase": False, "hp": 0,
    })


def test_eliminated_player_stays_read_only_through_reconnect_and_cache(tmp_path):
    cache = tmp_path / "flow.json"
    dec = StrongholdBinaryDecoder(context_cache_path=cache)
    _feed(dec, 300, _opening())
    _feed(dec, 302, _turn(dec, 1, 10, 4))
    for code in (2, 3):
        events = _feed(dec, 302, _turn(dec, 2, 11, 0, code))
        assert len(events) == 1 and events[0][0] == "round_sync"
        data = events[0][1]
        assert data["my_seat"] == 1 and data["view_seat"] == 2 and data["hp"] == 0
        assert data["is_spectating"] and not data["is_rest_phase"] and not data["is_decision_phase"]
        assert not any(k in data for k in ("decision_options", "shop_cards", "units", "bench"))
        assert not _feed(dec, 354, bytes(7) + bytes([2, 0, 11, 11]) + bytes(30))
    assert _feed(dec, 300, _opening(_turn(dec, 2, 11, 0)))[-1][1]["is_spectating"]
    dec._save_context_cache("same-flow")
    restarted = StrongholdBinaryDecoder(context_cache_path=cache)
    events = []
    assert restarted._try_hydrate_from_cache("same-flow", 1., events)
    assert events[-1][1]["is_spectating"] and events[-1][1]["view_seat"] == 2
    # 仅有座位号、没有存活证据的迟到帧不能解锁。
    assert _feed(restarted, 302, bytes([1, 3, 11]) + bytes(8))[-1][1]["is_spectating"]
    fresh = _feed(restarted, 300, _opening(_turn(restarted, 3, 1, 18)))[-1][1]
    assert fresh["my_seat"] == 3 and fresh["is_rest_phase"] and not fresh.get("is_spectating")


def test_live_player_can_return_from_teammate_view():
    dec = StrongholdBinaryDecoder()
    _feed(dec, 302, _turn(dec, 1, 3, 18))
    assert not _feed(dec, 354, bytes(7) + bytes([2, 0, 11, 3]) + bytes(30))
    assert dec.last_hp == 18
    watch = _feed(dec, 302, _turn(dec, 2, 3, 18))[-1][1]
    mine = _feed(dec, 302, _turn(dec, 1, 3, 18))[-1][1]
    st = PacketMatchState()
    for seq, payload in enumerate((watch, mine), 1):
        st.apply_event(PacketEvent(seq=seq, ts=float(seq), kind="round_sync", payload=payload))
        assert st.is_spectating == (seq == 1)
    assert st.my_seat == 1 and st.hp == 18 and st.is_rest_phase


def test_spectator_skips_decisions_recovery_ready_and_delayed_packets(ctrl):
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([]), owner=ctrl)
    ctrl._packet_bridge = bridge
    st = bridge.pf.state
    st.is_rest_phase = st.in_promo_pick = st.roster_known = True
    st.apply_event(_watch_event())
    for kind, msg in (("action_ack", 354), ("round_sync", 306), ("round_sync", 302)):
        st.apply_event(PacketEvent(seq=3, ts=3., kind=kind, payload={
            "source_msg": msg, "my_seat": 2, "hp": 11, "is_rest_phase": True, "roster_known": True,
        }))
    assert st.my_seat == 1 and st.hp == 0 and not st.in_promo_pick and not st.roster_known
    assert bridge.is_spectating and not bridge.is_rest_turn_ready()[0]
    img, _, _ = _screen()
    dev = _FakeController([img])
    assert not ctrl.check_rest_phase(None, img)[0]
    assert not ctrl.detect_reward_decision(None, img)[0]
    assert not ctrl._can_force_recover({"auto_ready": True})
    assert ctrl.execute_rest_turn(None, dev, {})["reason"] == "spectator"
    assert ctrl.execute_pick_reward(None, dev, {})["reason"] == "spectator"
    assert not ctrl.execute_guarded_click(None, dev, {"step": "bounty"}, None)["clicked"]
    with pytest.raises(_AutoInputStopped):
        ctrl._check_auto_input()
    ctrl._check_control_input()  # 允许结算与下一局。
    assert not dev.clicks and not dev.swipes
    st.apply_event(PacketEvent(seq=4, ts=4., kind="ban_sync", payload={"source_msg": 300}))
    assert not bridge.is_spectating
    ctrl._check_auto_input()


@pytest.mark.parametrize("delayed", [False, True])
def test_packet_wait_returns_without_ready_when_spectator_arrives(delayed):
    source = _ScriptedPacketSource(([[]] if delayed else []) + [[_watch_event()], []])
    actor = Mock()
    pf = PacketFastController(source, actor=actor)
    result = pf.execute_rest_turn_packet_fast({"wait_for_rest_phase": True, "auto_ready": True})
    assert result["reason"] == "spectator" and not result["ready_clicked"] and not result["actions"]
    assert not actor.method_calls


def _spectator_frame():
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[450:470, 370:590] = (155, 142, 48)
    assert not is_coop_spectator_view(img)
    img[456:466, 380:397] = (245, 230, 5)
    assert not is_coop_spectator_view(img)
    img[456:466, 427:504:2] = 245
    assert is_coop_spectator_view(img)
    return img


def test_spectator_bar_requires_eye_and_name_and_only_blocks_coop(ctrl):
    img = _spectator_frame()
    dev = _FakeController([img])
    assert not ctrl.check_rest_phase(None, img)[0] and not ctrl.detect_reward_decision(None, img)[0]
    assert ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})["reason"] == "spectator"
    assert not ctrl.execute_guarded_click(None, dev, {"step": "bounty"}, None)["clicked"]
    assert not dev.clicks
    ctrl._play_mode = PLAY_MODE_SOLO
    assert not ctrl._watching_teammate(img)


def test_no_second_click_if_the_screen_switches_to_spectator(ctrl):
    img, head, body = _screen()
    dev = _FakeController([img, _spectator_frame()])
    with patch.object(ctrl.vision, "_run_ocr", side_effect=[head, body]), patch("time.sleep"):
        result = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
    assert result["reason"] == "spectator" and result["picked"] is None and len(dev.clicks) == 1


def test_spectator_during_ocr_turn_does_not_pause_or_submit_ready(ctrl):
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([]), owner=ctrl)
    ctrl._packet_bridge = bridge

    def turn(*_):
        bridge.pf.state.apply_event(_watch_event())
        ctrl._check_auto_input()

    with patch.object(ctrl, "_run_rest_turn", side_effect=turn), patch.object(ctrl, "_pause_for_verification") as pause:
        result = ctrl._execute_rest_turn_ocr_body(None, None, {"model_path": "alphaark"})
    assert result["reason"] == "spectator" and not result["ready_clicked"]
    pause.assert_not_called()


@pytest.mark.parametrize("status", ["作战结束", "生命值减少3", "轮到你选", "轮到你选择", ""])
def test_coop_waits_through_end_screen_and_lingering_traits(ctrl, status):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    trait = OcrBox("莱塔尼亚", 413, 109, 78, 24, .99)
    boxes = [trait, OcrBox("奥术", 506, 110, 46, 24, .99)]
    target = {"opt_idx": 1, "name": "莱塔尼亚驰援", "kind": "tactic"}
    if status:
        boxes.extend([OcrBox(status, 566, 325, 148, 30, .98),
                      OcrBox("莱塔尼亚驰援", 550, 140, 140, 22, .98)])
    with patch.object(ctrl.vision, "_run_ocr", return_value=boxes):
        loc = ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=True)
    assert not loc["matched"] and not loc["all_matches"] and not loc["confirm_point"]
    assert loc["ocr_box_count"] == len(boxes)


def test_turn_splash_cannot_authorize_a_lower_rank_or_stale_confirmation(ctrl):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    targets = [{"opt_idx": idx, "name": name, "kind": "bounty"}
               for idx, name in [(1, "悬赏·持续II"), (3, "悬赏·飞行II")]]
    prompt = OcrBox("轮到你选", 541, 368, 198, 40, .99)
    boxes = [OcrBox("当前轮到你决策", 946, 32, 140, 22, .99),
             OcrBox("悬赏·飞行II", 289, 436, 100, 23, .98),
             OcrBox("确认选择", 289, 620, 100, 24, .98)]
    with patch.object(ctrl.vision, "_run_ocr", side_effect=[
        [*boxes, prompt], [*boxes[:2], OcrBox("悬赏·持续II", 629, 140, 105, 23, .98)],
    ]):
        first = ctrl.vision.locate_decision_card_by_meta(None, img, targets, coop_mode=True)
        assert not first["matched"] and not first["all_matches"] and not first["confirm_point"]
        fresh = ctrl.vision.locate_decision_card_by_meta(None, img, targets, coop_mode=True)
        assert fresh["matched"]["opt_idx"] == 1


def test_coop_still_locates_lone_real_support_card(ctrl):
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = [OcrBox("莱塔尼亚", 413, 109, 78, 24, .99),
             OcrBox("莱塔尼亚驰援", 570, 140, 140, 22, .98)]
    target = {"opt_idx": 1, "name": "莱塔尼亚驰援", "kind": "tactic"}
    with patch.object(ctrl.vision, "_run_ocr", return_value=boxes):
        loc = ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=True)
    assert loc["matched"]["tap_point"] == (640, 151)


@pytest.mark.parametrize("x2,reward,expect", [(868, 2, True), (526, 2, False), (868, 1, False)])
def test_native_bounty_uses_only_matching_adjacent_description_lines(ctrl, x2, reward, expect):
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    boxes = [
        OcrBox("悬赏·飞行I", 968, 435, 110, 24, .91),
        OcrBox("为自身接下来两场作战添加1只开天", 869, 509, 250, 16, .99),
        OcrBox(f"汽水瓶，将其击倒者获得{reward}资金", x2, 532, 218, 16, .99),
        OcrBox("可放", 1144, 452, 45, 26, .99),
    ]
    target = {"opt_idx": 5, "kind": "bounty", "name": "悬赏·飞行II", "coin": 2,
              "desc": "为自身接下来两场作战添加1只开天汽水瓶，将其击倒者获得2资金"}
    with patch.object(ctrl.vision, "_run_ocr", return_value=boxes):
        hit = ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=True)["matched"]
        assert ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=False)["matched"] is None
    assert bool(hit) == expect
    if expect:
        assert hit["opt_idx"] == 5 and hit["tap_point"] == (994, 528)


@pytest.mark.parametrize("title,enemy,y", [("频次", "新硎", 211), ("损伤", "灼藤", 508)])
@pytest.mark.parametrize("variant", ["correct", "ambiguous", "adjacent_column", "wrong_coin", "short_only"])
def test_native_short_enemy_needs_unique_full_description(ctrl, title, enemy, y, variant):
    img = np.full((720, 1280, 3), 24, dtype=np.uint8)
    first = f"为自身下场战斗添加1只{enemy}，将其"
    second = "击倒者获得2资金"
    target = {"opt_idx": 1, "kind": "bounty", "name": f"悬赏·{title}II",
              "coin": 2, "desc": first + second}
    boxes = [
        OcrBox(f"悬赏·{title}ⅡI", 626, y-72, 110, 24, .95),
        OcrBox(first if variant != "short_only" else enemy, 526, y, 252, 20, .98),
        OcrBox(second if variant != "wrong_coin" else "击倒者获得3资金",
               184 if variant == "adjacent_column" else 526, y+22, 121, 16, .98),
    ]
    if variant == "ambiguous":
        boxes.extend([OcrBox(first, 184, y, 252, 20, .98), OcrBox(second, 184, y+22, 121, 16, .98)])
    with patch.object(ctrl.vision, "_run_ocr", return_value=boxes):
        hit = ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=True)["matched"]
        assert ctrl.vision.locate_decision_card_by_meta(None, img, [target], coop_mode=False)["matched"] is None
    if variant == "correct":
        assert hit["match_mode"] == "desc_two_lines" and hit["tap_point"] == (652, y+19)
    else:
        assert hit is None


def test_native_decision_checks_spectator_pixels_even_before_packet_arrives(ctrl):
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "source_msg": 302, "round_num": 11, "mode_id": "mode_multi_abyss", "my_seat": 1,
        "is_decision_phase": True, "decision_order": [1, 2], "decision_current_seat": 1,
        "decision_event_id": "enemy_initial_5", "decision_options": ["enemyeffect_10_6"] * 6,
    }))
    dev = _FakeController([_spectator_frame()])
    result = pf.execute_reward_decision_packet_fast(None, dev, {})
    assert result["reason"] == "spectator" and not dev.clicks


@pytest.mark.parametrize("transition", ["receipt", "spectator", "manual", "disabled", "new_pool"])
def test_native_selection_does_not_confirm_on_next_screen(ctrl, tmp_path, transition):
    opening = {
        "source_msg": 302, "round_num": 3, "mode_id": "mode_multi_abyss", "my_seat": 1,
        "is_decision_phase": True, "decision_order": [1, 2], "decision_current_seat": 1,
        "decision_event_id": "enemy_initial_5", "decision_options": ["enemyeffect_10_6"] * 6,
    }
    screen = np.full((720, 1280, 3), 40, dtype=np.uint8)
    dev = _FakeController([screen, _spectator_frame() if transition == "spectator" else screen])
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl, brain=object())
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload=opening))
    ctrl.vision.locate_decision_card_by_meta = lambda _c, _i, cards, **kw: {
        "matched": {"opt_idx": cards[0]["opt_idx"], "tap_point": (340, 420)},
        "confirm_point": (640, 620),
    }
    ctrl.read_manual_control = lambda: {
        "paused": bool(dev.clicks and transition == "manual"),
        "auto_pick_reward": not (dev.clicks and transition == "disabled"),
        "force_continue": True,
    }

    def poll():
        if not dev.clicks:
            return
        if transition == "receipt":
            pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="decision_pick", payload={
                "seat": 1, "opt_idx": 0, "turn_seq": 1, "decision_current_seat": 2, "source_msg": 332,
            }))
        elif transition == "new_pool":
            pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="round_sync", payload={
                **opening, "round_num": 9, "decision_event_id": "next_event",
            }))

    result = pf.execute_reward_decision_packet_fast(None, dev, {
        "coop_sample_dir": tmp_path, "decision_click_wait_sec": 0, "decision_ack_timeout_sec": 0.05,
    }, poll_fn=poll)
    assert dev.clicks == [(340, 420)]
    if transition == "receipt":
        assert result["ack_confirmed"] and result["opt_idx"] == 0
    else:
        assert result["picked"] is None
        assert result["reason"] == {"spectator": "spectator", "new_pool": "decision_changed"}.get(
            transition, "manual_control"
        )


@pytest.mark.parametrize("scale", [.75, 1., 1.5])
@pytest.mark.parametrize("expanded", [True, False])
def test_boss_rest_camera_without_red_bar(ctrl, scale, expanded):
    raw = np.full((720, 1280, 3), 55, np.uint8)
    if expanded:
        raw[290:294, 725:790] = (240, 211, 92)
        raw[352:356, 720:796] = (230, 220, 89)
    else:
        # 联机 R14 实机蓝门上下边界，中间有悬浮标志。整备镜头无首领红条。
        raw[364:367, 779:871] = (190, 185, 90)
        raw[444:450, 784:867] = (188, 175, 103)
        raw[415:417, 818:842] = (251, 229, 135)
    img = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    geo = ctrl.geo
    geo.update_viewport_from_image(img)
    assert not geo.board_mirrored(w, h)
    assert not geo.confirm_boss_rest_camera(img, shop_expanded=not expanded)
    assert geo.confirm_boss_rest_camera(img, shop_expanded=expanded)
    assert geo.board_mirrored(w, h) and not geo.bench_shifted_right(w, h)
    pt = geo.board_cell_point(4, 1, w, h, shop_expanded=expanded)
    assert abs(pt.x/scale - 400) < 5
    assert abs(pt.y/scale - (238 if expanded else 298)) < 5
    eq = [geo.equip_slot_point(i, w, h, shop_expanded=expanded).x for i in range(5)]
    assert eq == sorted(eq) and abs(eq[0]/scale - (292 if expanded else 255)) < 8
    assert abs(eq[4]/scale - (607 if expanded else 642)) < 8
    # 自动对账和查名会重新扫描画面，期间不能丢失首领在左的镜头。
    geo.ocr_boss_rest = True
    geo.update_viewport_from_image(img)
    assert geo.board_mirrored(w, h) and not geo.bench_shifted_right(w, h)
    pt = geo.board_cell_point(3, 3, w, h, shop_expanded=expanded)
    assert abs(pt.x/scale - (461 if expanded else 468)) < 4
    from agent.geometry import BoardSampling
    corners = geo.board_corners(w, h, shop_expanded=expanded)
    matrix = BoardSampling.matrix(corners, w, h)
    assert matrix is not None
    for row in range(4):
        for col in range(7):
            tap = geo.board_cell_point(col, row, w, h, shop_expanded=expanded)
            point = cv2.perspectiveTransform(np.float32([[[tap.x, tap.y]]]), matrix)[0, 0]
            assert int(point[0] // 64) == col and int(point[1] // 56) == row
    geo.update_viewport_from_image(np.full_like(img, 55))
    assert not geo.board_mirrored(w, h)
    geo.ocr_boss_rest = False
    geo.update_viewport_from_image(img)
    assert not geo.board_mirrored(w, h)


def test_battle_camera_must_not_set_touch_geometry(ctrl):
    img = np.full((720, 1280, 3), 55, np.uint8)
    img[384:389, 838:941] = (252, 206, 90)
    img[478:484, 846:954] = (252, 206, 90)
    geo = ctrl.geo
    geo.update_viewport_from_image(img)
    assert geo.overlay_right_goal(1280, 720) == "battle"
    assert not geo.confirm_boss_rest_camera(img, shop_expanded=False)
    assert not geo.confirm_boss_rest_camera(img, shop_expanded=True)
    assert not geo.board_mirrored(1280, 720)
    geo.ocr_boss_rest = True
    geo.update_viewport_from_image(img)
    assert not geo.board_mirrored(1280, 720)


def test_ocr_boss_context_is_cleared_after_aborted_review(ctrl, monkeypatch):
    def abort(*args):
        ctrl.geo.ocr_boss_rest = True
        raise ValueError("test")

    monkeypatch.setattr(ctrl, "_ocr_rest_actions", abort)
    with pytest.raises(ValueError, match="test"):
        ctrl._execute_rest_turn_ocr_body(None, None, {"play_mode": "coop"})
    assert not ctrl.geo.ocr_boss_rest


def test_native_coop_turn_never_assumes_one_remaining_seat_is_mine():
    st = PacketMatchState(mode_id="mode_multi_abyss", my_seat=1, decision_active=True,
                          decision_order=[2], decision_options=["enemyeffect_1"])
    assert not st.is_my_decision_turn
    st.decision_order = [1]
    assert st.is_my_decision_turn
    st.decision_picked[0] = 1
    assert not st.is_my_decision_turn


def test_coop_sample_retention_preserves_unrelated_folders(tmp_path):
    pf = PacketFastController(_ScriptedPacketSource([]), brain=object())
    personal = tmp_path / "other"
    personal.mkdir()
    marker = personal / "notes.txt"
    marker.write_text("keep", encoding="utf-8")
    extra = tmp_path / "1000000000000_e0_r1_custom"
    extra.mkdir()
    (extra / "decision_meta.json").write_text("{}", encoding="utf-8")
    (extra / "notes.txt").write_text("keep", encoding="utf-8")
    for n in range(22):
        saved = pf._save_coop_decision_sample(
            None, {"match_epoch": n, "round_num": 3, "event_id": "test"},
            cfg={"coop_sample_dir": tmp_path},
        )
        assert saved is not None
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (extra / "notes.txt").is_file() and (extra / "decision_meta.json").is_file()
    assert len(list(tmp_path.glob("*_test/decision_meta.json"))) == 20


@pytest.mark.parametrize("scale", [0.75, 1.0, 1.5])
@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_inline_confirm_preserves_both_rows_and_skips_teammate_icons(ctrl, index, scale):
    """上、下排的卡片自带确认键。左边栏 C/V 和右边栏残字都不是卡片。"""
    image, header, boxes = _screen(scale=scale)
    for y, text in ((276, "C"), (362, "V")):
        boxes.append(OcrBox(text, round(107*scale), round(y*scale), round(12*scale), round(13*scale), .98))
    boxes.append(OcrBox("MVC" if index % 2 else "TC", round(458*scale), round(592*scale),
                        round(24*scale), round(19*scale), .94))
    x = round((316 + (index % 3) * 342) * scale)
    y = round((337 if index < 3 else 634) * scale)
    w = round(120 * scale)
    h = round(28 * scale)
    cv2.rectangle(image, (x - w, y - h), (x + w, y + h), (234, 235, 238), -1)
    button = OcrBox("☑确认选择" if index < 3 else "确认选择", x-w//2, y-h//2, w, h, .97)
    boxes.append(button)
    calls = []

    def full_boxes(_context, _img, roi):
        calls.append(roi)
        return [b for b in boxes if b.y >= roi.y and b.y + b.h <= roi.y + roi.h]

    with patch.object(ctrl.vision, "_run_ocr", side_effect=full_boxes):
        hit = ctrl.vision.locate_decision_card_by_meta(
            None, image, [{"name": boxes[3*index].text, "opt_idx": index, "kind": "bounty"}], coop_mode=True
        )
    assert len(calls) == 1
    expected = (round(button.cx), round(button.cy))
    assert hit["confirm_point"] == expected
    assert hit["matched"]["opt_idx"] == index
    with patch.object(ctrl.vision, "_run_ocr", side_effect=[header, boxes]):
        reading = ctrl.vision.read_reward_decision_screen(None, image, coop_mode=True)
    assert reading.layout == "coop_2x3" and len(reading.all_options) == 6
    assert reading.confirm_point == expected and reading.confirm_lit
    assert [o.col_idx for o in reading.all_options] == list(range(6))


def test_coop_does_not_treat_card_body_or_turn_prompt_as_inline_confirm(ctrl):
    image, header, boxes = _screen()
    noise = [OcrBox("确认", 225, 318, 56, 25, .98), OcrBox("跳过选择", 970, 75, 96, 23, .98),
             OcrBox("确认选择", 215, 42, 130, 22, .98)]
    with patch.object(ctrl.vision, "_run_ocr", return_value=boxes+noise):
        loc = ctrl.vision.locate_decision_card_by_meta(
            None, image, [{"name": boxes[0].text, "opt_idx": 0, "kind": "bounty"}], coop_mode=True
        )
    assert loc["confirm_point"] is None


@pytest.mark.parametrize("fresh_confirm", [(652, 634), None])
def test_coop_confirm_only_uses_new_frame_even_with_delayed_ack(ctrl, tmp_path, fresh_confirm):
    """点击前的按钮可能属于旧选择，单点卡片的回执也可能比动画晚到。"""
    screen = np.full((720, 1280, 3), 35, dtype=np.uint8)
    dev = _FakeController([screen, screen.copy()])
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl, brain=object(), poll_interval_sec=0.01)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "source_msg": 302, "round_num": 3, "mode_id": "mode_multi_abyss", "my_seat": 4,
        "is_decision_phase": True, "decision_order": [2, 3, 4, 1], "decision_current_seat": 4,
        "decision_turn_seq": 2, "decision_picked": {1: 2, 3: 3},
        "decision_event_id": "enemy_initial_2", "decision_options": ["enemyeffect_11_4"] * 6,
    }))
    ctrl.vision.locate_decision_card_by_meta = Mock(side_effect=[
        {"matched": {"opt_idx": 4, "tap_point": (654, 490)}, "confirm_point": (310, 337)},
        {"matched": {"opt_idx": 4, "tap_point": (654, 472)}, "confirm_point": fresh_confirm},
    ])

    def on_poll():
        if ctrl.vision.locate_decision_card_by_meta.call_count == 2:
            pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="decision_pick", payload={
                "seat": 4, "opt_idx": 4, "turn_seq": 3, "decision_current_seat": 1, "source_msg": 332,
            }))

    res = pf.execute_reward_decision_packet_fast(None, dev, {
        "coop_sample_dir": tmp_path, "decision_click_wait_sec": 0, "decision_ack_timeout_sec": .1,
    }, poll_fn=on_poll)
    assert res["ack_confirmed"] and res["opt_idx"] == 4
    assert dev.clicks == [(654, 490)] + ([fresh_confirm] if fresh_confirm else [])


def test_boss_initial_upper_card_after_transition(ctrl, tmp_path):
    """群友的上排弑君者：过场有文字但没有卡，选中后卡面抬高 20 像素。"""
    logs = []
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl, brain=object(), on_status=logs.append)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "source_msg": 302, "round_num": 9, "mode_id": "mode_multi_abyss", "my_seat": 1,
        "is_decision_phase": True, "decision_order": [1, 2, 3, 4], "decision_current_seat": 1,
        "decision_event_id": "bossInitial_5",
        "decision_options": ["enemyeffect_b_3", "enemyeffect_5_1", "enemyeffect_b_13",
                             "enemyeffect_b_1", "enemyeffect_b_11", "enemyeffect_b_9"],
    }))
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    dev = _FakeController([img])
    cfg = {"coop_sample_dir": tmp_path, "decision_click_wait_sec": 0, "decision_ack_timeout_sec": .15}
    with patch.object(ctrl.vision, "_run_ocr") as ocr:
        for n, when in ((19, 0), (18, 1), (21, 2), (22, 4), (19, 6), (21, 8), (22, 11)):
            ocr.return_value = [OcrBox("回合", 420, 120, 52, 22, .96)] * n
            with patch("agent.packet_fast.time.monotonic", return_value=when):
                result = pf.execute_reward_decision_packet_fast(None, dev, cfg)
            assert result["reason"] == "coop_locate_zero_hits"
            assert dev.clicks == []
            if when < 8:
                assert not any("联机选卡定位失败" in msg for msg in logs)
                assert not list(tmp_path.glob("*/frame.png"))
        assert sum("联机选奖等待" in msg for msg in logs) == 1
        assert sum("联机选卡定位失败" in msg for msg in logs) == 1
        assert len(list(tmp_path.glob("*/frame.png"))) == 1

    def cards(dy):
        return [
            OcrBox("弑君者·悬赏", 280, 137 + dy, 115, 24, .98),
            OcrBox("为自身下场作战添加1个弑君者", 181, 209 + dy, 254, 20, .98),
            OcrBox("将其击倒者获得1资金", 181, 235 + dy, 154, 16, .98),
        ]

    button = OcrBox("确认选择", 248, 323, 120, 28, .99)
    selected = cards(-20) + [button]
    with patch.object(ctrl.vision, "_run_ocr", return_value=selected):
        location = ctrl.vision.locate_decision_card_by_meta(
            None, img, [{"name": "弑君者·悬赏", "opt_idx": 0, "kind": "bounty"}], coop_mode=True
        )
    assert location["matched"]["tap_point"] == (308, 174)
    assert location["confirm_point"] == (308, 337)

    def ack():
        if dev.clicks == [(308, 194), (308, 337)] and pf.state.is_my_decision_turn:
            pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="decision_pick", payload={
                "seat": 1, "opt_idx": 0, "turn_seq": 1, "decision_current_seat": 2, "source_msg": 332,
            }))

    with patch.object(ctrl.vision, "_run_ocr", side_effect=[cards(0), selected]):
        result = pf.execute_reward_decision_packet_fast(None, dev, cfg, poll_fn=ack)
    assert dev.clicks == [(308, 194), (308, 337)]
    assert result["ack_confirmed"] and result["opt_idx"] == 0
    assert pf._coop_locate_miss is None


@pytest.mark.parametrize("receipt", [
    "different", "same", "teammate", "phase_end", "different_batch", "same_batch",
    "teammate_batch", "stale_batch", "other_event_batch", "other_round_batch",
])
def test_coop_reports_actual_card_instead_of_assuming_target(ctrl, tmp_path, receipt):
    batch = receipt.endswith("_batch")
    receipt = receipt.removesuffix("_batch")
    logs = []
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl, brain=object(), on_status=logs.append)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "source_msg": 302, "round_num": 9, "mode_id": "mode_multi_abyss", "my_seat": 4,
        "is_decision_phase": True, "decision_order": [4, 1, 3, 2], "decision_current_seat": 4,
        "decision_event_id": "bossInitial_1",
        "decision_options": ["enemyeffect_b_11", "enemyeffect_5_1", "enemyeffect_b_13",
                             "enemyeffect_b_1", "enemyeffect_b_9", "enemyeffect_b_3"],
    }))
    dev = _FakeController([np.full((720, 1280, 3), 35, dtype=np.uint8)])
    ctrl.vision.locate_decision_card_by_meta = Mock(return_value={
        "matched": {"opt_idx": 2, "tap_point": (994, 196)}, "confirm_point": None,
    })

    if receipt == "stale":
        pf.state.local_pick_receipt = (
            pf.state.match_epoch, 9, 4, "bossInitial_1", tuple(pf.state.decision_options),
            pf.state.decision_seq, 2,
        )

    def poll():
        if not dev.clicks or not pf.state.is_my_decision_turn:
            return
        if receipt not in ("phase_end", "stale"):
            if receipt == "other_event":
                pf.state.decision_event_id = "bossInitial_2"
            pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="decision_pick", payload={
                "seat": 3 if receipt == "teammate" else 4, "opt_idx": 2 if receipt == "same" else 5,
                "turn_seq": 1, "decision_current_seat": 1, "source_msg": 332,
            }))
        if batch or receipt == "phase_end":
            pf.state.apply_event(PacketEvent(seq=3, ts=2.001, kind="round_sync", payload={
                "source_msg": 302, "round_num": 10 if receipt == "other_round" else 9, "my_seat": 4,
                "is_decision_phase": False, "is_rest_phase": True,
            }))

    result = pf.execute_reward_decision_packet_fast(None, dev, {
        "coop_sample_dir": tmp_path, "decision_click_wait_sec": 0, "decision_ack_timeout_sec": .1,
    }, poll_fn=poll)
    assert dev.clicks == [(994, 196)]
    assert result["attempted_opt_idx"] == 2
    assert not result.get("paused")
    if receipt in ("phase_end", "teammate", "stale", "other_event", "other_round"):
        assert not result["ack_confirmed"] and result["target_matched"] is None
        assert result["picked"] is None and pf.state.last_reward_info is None
        assert any("抓包选奖未核实" in msg for msg in logs)
    else:
        assert result["ack_confirmed"] and result["target_matched"] == (receipt == "same")
        assert result["opt_idx"] == (2 if receipt == "same" else 5)
        assert pf.state.last_reward_info["opt_idx"] == result["opt_idx"]
        assert pf.state.last_reward_info["target_matched"] == result["target_matched"]
        assert result["picked"] == ("大鲍勃·悬赏" if receipt == "same" else "弑君者·悬赏")
        assert any("抓包选奖偏差" in msg for msg in logs) == (receipt == "different")
    assert any("抓包选奖确认" in msg for msg in logs) == (receipt == "same")
