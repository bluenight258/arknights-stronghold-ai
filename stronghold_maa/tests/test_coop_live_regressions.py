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
