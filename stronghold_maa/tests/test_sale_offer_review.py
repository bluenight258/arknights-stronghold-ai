"""An unresolved sale must not be repeated to get past a free offer."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.alphaark_live import _UnconfirmedShopAction
from agent.packet_fast import BackgroundPacketBridge
from test_alphaark_live import demo, game  # noqa: F401
from test_alphaark_receipts import make_turn
from test_ethan_promotion_receipt import _r11
from test_packet_ocr_review import game as packet_game  # noqa: F401


def recover(g, kind="sell", reason="ack_timeout"):
    g.batches.clear()
    g.control.update(force_continue=True, click_inspect_uncertain=True, pause_before_ready=False)
    bridge = BackgroundPacketBridge(g.pf.source, owner=g.owner)
    st = bridge.pf.state
    for event in _r11():
        st.apply_event(event)
    bridge._seen_match_epoch = st.match_epoch
    key = (st.match_epoch, 11)
    bridge._recover_turn(key, reason, {"failed_kind": kind})
    frame = st.to_live_screen_state()
    frame.shop_expanded = True
    return bridge, frame, set(st.bench_units), key


@pytest.mark.parametrize("case", [
    "ok", "other", "not-timeout", "paused", "pending", "control", "force", "inspect", "hold",
    "turn", "seat", "ended", "busy", "spectator", "solo", "ready", "battle", "roster",
    "no-promo", "wrong-level", "money", "hidden", "missing", "title", "full", "paid", "uncertain",
    "lost-price", "low-confidence", "slot", "held", "stopped", "held-shop", "inactive", "missing-source",
])
def test_require_agreement_before_using_free_offer(packet_game, case):
    g = packet_game
    b, frame, occupied, key = recover(g, "equip" if case == "other" else "sell",
                                      "observe_aborted" if case == "not-timeout" else "ack_timeout")
    st = b.pf.state
    g.control.update({"paused": dict(paused=True), "pending": dict(pending_commands=["manual"]),
                      "control": dict(control_unavailable=True), "force": dict(force_continue=False),
                      "inspect": dict(click_inspect_uncertain=False), "hold": dict(pause_before_ready=True)
                      }.get(case, {}))
    if case == "turn":
        st.round_num += 1
    if case == "seat":
        st.my_seat = 3
    if case == "ended":
        st.in_promo_pick = False
    if case == "busy":
        st.decision_active = True
    if case == "spectator":
        st.is_spectating = True
    if case == "solo":
        st.mode_id = "mode_solo"
    if case == "ready":
        st.is_ready = True
    if case == "battle":
        st.is_battle = True
    if case == "roster":
        st.roster_known = False
    if case == "no-promo":
        frame.in_promo_pick = False
    if case == "wrong-level":
        frame.level = 3
    if case == "money":
        frame.money = 2
    if case == "hidden":
        frame.shop_expanded = False
    if case == "missing":
        frame.shop_cards.pop(4)
    if case == "title":
        frame.shop_cards[3].name = "地灵"
    if case == "full":
        frame.hand_full = True
    if case == "paid":
        st.shop_cards[3]["price"] = frame.shop_cards[3].price = 1
    if case == "uncertain":
        frame.shop_cards[3].uncertain = True
    if case == "lost-price":
        frame.shop_cards[3].price = None
    if case == "low-confidence":
        frame.shop_cards[3].confidence = .6
    if case == "slot":
        occupied = occupied - {2} | {5}
    if case == "held":
        b._held_rest_turn = key
    if case == "held-shop":
        b.pf._held_shop_actions[1] = key
    if case == "stopped":
        b._stop_event.set()
    if case == "missing-source":
        b.pf._check_source_unreadable = Mock(return_value=object())
    with b.suspend_projection_for_ocr():
        if case == "inactive":
            b._projection_suspended = False
        assert b.review_sale_offer(frame, occupied) == (case == "ok")
        assert b.review_sale_offer(frame, occupied, claim=True) == (case == "ok")
        assert not b.review_sale_offer(frame, occupied, claim=True)
        if case == "ok":
            again = b._recover_turn(key, "ack_timeout", {})
            assert again["recovery_locks"] == ("bench",)
            assert not b.review_sale_offer(frame, occupied)
    assert not b.review_sale_offer(frame, occupied)
    g.actor.sell_bench_unit.assert_not_called()
    g.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("case", [
    "ok", "wrong-slot", "paid", "withdrawn", "manual", "pending", "wrong-choice", "skip", "override",
])
def test_recheck_after_decision_never_unlocks_another_action(demo, monkeypatch, packet_game, case):
    turn = make_turn(demo, monkeypatch)
    owner, brain, _, _, device = demo
    b, st, occupied, key = recover(packet_game)
    owner._packet_bridge = b
    owner._packet_recovery_guard = lambda: b.recovery_current(key)
    owner.vision.detect_occupied_bench_slots = Mock(return_value=sorted(occupied))
    turn.check = Mock()
    turn._snapshot = Mock()
    turn._purchase = Mock(return_value="free")
    for name in ("_field", "_remove", "_equip", "_try_reposition", "_free_promo_slot"):
        setattr(turn, name, Mock(side_effect=AssertionError(name)))
    seat = Obj(state=dict(round=11, bag=[], board=[]), pieces={})
    brain.observe = Mock(return_value=seat)

    def decide(*args, **kwargs):
        brain.last_decision = {"reason": "unit", "rank": 1, "logit": 1.}
        assert "bench" not in kwargs["locked"]
        assert turn.locked == {"bench"}
        if case == "withdrawn":
            b.pf.state.in_promo_pick = False
        if case == "manual":
            packet_game.control["paused"] = True
        if case == "pending":
            packet_game.control["pending_commands"] = ["manual"]
        if case == "override":
            owner._override_locked_fields = {"bench"}
        kind = {"wrong-choice": "sell", "skip": "end"}.get(case, "offer")
        return Obj(kind=kind, label="免费领取", slot=0 if case == "wrong-slot" else 3,
                   raw=dict(price=int(case == "paid")))

    brain.decide = Mock(side_effect=decide)
    locks = {"bench"}

    def run():
        return turn.step(turn.actor, st, device.image, locks, set(), "m03", turn.same_rest)

    with b.suspend_projection_for_ocr():
        if case == "ok":
            assert run() == "free"
            turn._purchase.assert_called_once()
            with pytest.raises(_UnconfirmedShopAction):
                run()
            assert turn._purchase.call_count == brain.decide.call_count == 1
        else:
            with pytest.raises(_UnconfirmedShopAction):
                run()
            turn._purchase.assert_not_called()
    assert turn.locked == locks == {"bench"}
    assert b._recovery_kind == "sell"


@pytest.mark.parametrize("reason", ["elite", "gear"])
def test_promo_slot_review_updates_memory_on_trusted_contradiction_and_re_ranks(demo, monkeypatch, reason):
    from copy import deepcopy
    import numpy as np
    from agent.vision import DetailPanelReading

    turn = make_turn(demo, monkeypatch)
    owner, brain, runner, st, _ = demo
    owner._write_manual_control({**owner.read_manual_control(), "force_continue": True})
    owner._watching_teammate = Mock(return_value=False)
    owner._save_live_preview = Mock()
    owner._save_ai_memory_snapshot = Mock()
    owner.live_bench_slots = [(i, "慕斯" if i == 8 else "霜叶") for i in range(10)]
    owner.live_bench_meta = {
        i: {"name": "慕斯" if i == 8 else "霜叶", "elite": False, "equips": [], "uncertain": False}
        for i in range(10)
    }
    st.hand_full, st.in_promo_pick = True, True
    st.money = 3
    st.shop_cards = {3: st.shop_cards[3]}
    st.shop_cards[3].price = 0
    vis = owner.vision
    vis.is_sell_overlay_visible = Mock(return_value=False)
    vis.read_state = Mock(return_value=deepcopy(st))
    vis.detect_occupied_bench_slots = Mock(return_value=list(range(10)))
    image = np.random.default_rng(7).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    turn.controller = Mock()
    turn.controller.post_screencap.return_value.wait.return_value.get.return_value = image
    turn.actor.dry_run = False

    def fake_request(kind, payload):
        assert kind == "rank"
        if payload.get("promo"):
            if len(payload["bench"]) == 10:
                return dict(phase="offer", value=0.0, tokens=1, ranked=[dict(kind="skipOffer", logit=0.0)])
            return dict(phase="offer", value=0.0, tokens=1, ranked=[dict(kind="offer", idx=0, logit=2.0)])
        return dict(
            phase="econ",
            value=0.0,
            tokens=1,
            ranked=[dict(kind="sell", uid=108, logit=2.0), dict(kind="sell", uid=107, logit=1.0)],
        )

    brain.runner.request = Mock(side_effect=fake_request)
    contradict = DetailPanelReading(
        "慕斯",
        "operator",
        1.0,
        panel_opened=True,
        exact_title=True,
        elite=1 if reason == "elite" else 0,
        equips=["盟约之币"] if reason == "gear" else [],
    )
    inspected_labels = []

    def fake_inspect(*args, **kwargs):
        inspected_labels.append((kwargs.get("label"), kwargs.get("retry_operator_level")))
        if kwargs.get("label") == "晋升腾位整备#8":
            return contradict
        return DetailPanelReading(None, "operator", 0.0, panel_opened=False)

    owner.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    # 第 1 步：详情实证 #8 为精锐或带装 -> 原子更新记忆，不卖人，不抛死循环异常
    turn.step(turn.actor, st, image, set(), set(), "m10", turn.same_rest)
    assert inspected_labels == [("晋升腾位整备#8", True)]
    if reason == "elite":
        assert owner.live_bench_meta[8]["elite"] is True
    else:
        assert owner.live_bench_meta[8]["equips"] == ["盟约之币"]
    assert turn.actor.sell_bench_unit.call_count == 0
    # 第 2 步：模型基于更新后的记忆自动跳过 #8，转而核查 #7，绝不再重复点 #8
    turn.step(turn.actor, st, image, set(), set(), "m10", turn.same_rest)
    assert [lbl for lbl, _ in inspected_labels] == ["晋升腾位整备#8", "晋升腾位整备#7"]
    assert turn.actor.sell_bench_unit.call_count == 0


def test_promo_slot_unverified_quarantine_stops_repeat_loop_and_rechecks_on_patch_change(demo, monkeypatch):
    from copy import deepcopy
    import numpy as np
    from agent.alphaark_live import AlphaArkTurn
    from agent.vision import DetailPanelReading

    turn = make_turn(demo, monkeypatch)
    owner, brain, _, st, _ = demo
    owner._write_manual_control({**owner.read_manual_control(), "force_continue": True})
    owner._watching_teammate = Mock(return_value=False)
    owner._save_live_preview = Mock()
    owner._save_ai_memory_snapshot = Mock()
    owner.live_bench_slots = [(i, "慕斯" if i == 8 else "霜叶") for i in range(10)]
    owner.live_bench_meta = {
        i: {"name": "慕斯" if i == 8 else "霜叶", "elite": i != 8, "equips": [], "uncertain": False}
        for i in range(10)
    }
    st.hand_full, st.in_promo_pick = True, True
    st.money = 3
    st.shop_cards = {3: st.shop_cards[3]}
    st.shop_cards[3].price = 0
    vis = owner.vision
    vis.is_sell_overlay_visible = Mock(return_value=False)
    vis.read_state = Mock(return_value=deepcopy(st))
    vis.detect_occupied_bench_slots = Mock(return_value=list(range(10)))
    img_a = np.random.default_rng(11).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    img_b = 255 - img_a
    turn.controller = Mock()
    turn.controller.post_screencap.return_value.wait.return_value.get.return_value = img_a
    turn.frame = Mock(return_value=img_a)
    turn.actor.dry_run = False

    def fake_request(kind, payload):
        if payload.get("promo"):
            if len(payload["bench"]) == 10:
                return dict(phase="offer", value=0.0, tokens=1, ranked=[dict(kind="skipOffer", logit=0.0)])
            return dict(phase="offer", value=0.0, tokens=1, ranked=[dict(kind="offer", idx=0, logit=2.0)])
        return dict(phase="econ", value=0.0, tokens=1, ranked=[dict(kind="sell", uid=108, logit=2.0)])

    brain.runner.request = Mock(side_effect=fake_request)
    owner.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, "operator", 0.0, panel_opened=False))

    # 首次未开面板 -> 记入跨 Turn 屏蔽集并返回 Step()
    turn.step(turn.actor, st, img_a, set(), set(), "m10", turn.same_rest)
    assert owner.inspect_point_via_detail.call_count == 1
    assert owner.inspect_point_via_detail.call_args.kwargs.get("retry_operator_level") is True

    # 重建全新 AlphaArkTurn 且画面未变 -> 跳过 #8、不再重复点查（0 新增点击），也不盲卖/盲就绪
    fresh_turn = AlphaArkTurn(owner, brain, turn.context, turn.controller, 1.0, [])
    with pytest.raises(_UnconfirmedShopAction, match="没有可安全出售"):
        fresh_turn.step(turn.actor, st, img_a.copy(), set(), set(), "m10", turn.same_rest)
    assert owner.inspect_point_via_detail.call_count == 1
    assert turn.actor.sell_bench_unit.call_count == 0
    assert turn.actor.click_ready.call_count == 0

    # 新视觉证据（该格补丁变化）-> 自动解除屏蔽并允许再次核查
    turn.controller.post_screencap.return_value.wait.return_value.get.return_value = img_b
    fresh_turn.step(turn.actor, st, img_b, set(), set(), "m10", turn.same_rest)
    assert owner.inspect_point_via_detail.call_count == 2


def test_resolve_unread_skips_unchanged_unsupported_bench_and_guards_operator_quality(demo, monkeypatch):
    import numpy as np
    from agent.vision import DetailPanelReading

    turn = make_turn(demo, monkeypatch)
    owner, brain, _, st, _ = demo
    owner._write_manual_control({**owner.read_manual_control(), "click_inspect_uncertain": True})
    owner.live_bench_slots = [(9, "#98765")]
    owner.live_bench_meta = {9: {"name": "#98765", "elite": False, "equips": [], "uncertain": False}}
    owner._last_detected_bench_occ = [9]
    img_a = np.random.default_rng(19).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    img_b = 255 - img_a
    turn._read = Mock(return_value=DetailPanelReading("#98765", "operator", 1.0, panel_opened=True, elite=0))
    seat = brain.observe(owner, st, (), map_id="m10")
    assert 9 in seat.state["unknown_bench"]

    # 已确认的表外未知干员：即使每次动作后清空 _unreadable，补丁未变时绝不重复点查
    assert turn._resolve_unread(seat, img=img_a) is False
    turn._unreadable.clear()
    assert turn._resolve_unread(seat, img=img_a.copy()) is False
    turn._read.assert_not_called()

    # 该格视觉补丁变化 -> 重新允许核查
    assert turn._resolve_unread(seat, img=img_b) is True
    assert turn._read.call_count == 1

    # 干员分支置信度/面板/等级保护：低置信或未开面板不入账；缺等级时不得标 confirmed
    owner.live_bench_slots = []
    owner.live_bench_meta = {}
    turn._unreadable.clear()
    turn._read = Mock(return_value=DetailPanelReading("慕斯", "operator", 0.55, panel_opened=True, elite=0))
    assert turn._resolve_unread(Obj(state={"unknown_bench": [4], "unknown_bag": []}), img=img_a) is True
    assert 4 not in owner.live_bench_meta

    turn._unreadable.clear()
    turn._read = Mock(return_value=DetailPanelReading("慕斯", "operator", 0.96, panel_opened=True, elite=None))
    assert turn._resolve_unread(Obj(state={"unknown_bench": [4], "unknown_bag": []}), img=img_a) is True
    assert owner.live_bench_meta[4]["name"] == "慕斯"
    assert owner.live_bench_meta[4]["inspect_status"] == "level_unconfirmed"
