"""满整备区的免费晋升只在本人卖牌结果和一条新 306 完全一致时交还抓包。"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_live import _UnconfirmedShopAction
from agent.alphaark_policy import AlphaArkOfferFull
from agent.packet_fast import BackgroundPacketBridge
from agent.vision import DetailPanelReading
from test_alphaark_live import demo, game
from test_alphaark_receipts import make_turn
from test_packet_ocr_review import game as packet_game, sync


def offer(seq, *, sold=None, **updates):
    pieces = [dict(name="赫德雷" if i == 2 else "寒檀", slot=i, entity_id=i + 100,
                   elite=False, equips=[], is_summon=False, occupied=True)
              for i in range(10) if i != sold]
    cards = [dict(name=n, slot=i + 3, kind="operator", price=0, confidence=1.)
             for i, n in enumerate(("霍尔海雅", "卡达", "Miss.Christine"))]
    data = dict(mode_id="mode_multi_abyss", source_msg=306, seat=3, my_seat=3, is_ready=False,
                round_num=10, is_rest_phase=True, in_promo_pick=True, level=4, money=2 + (sold is not None),
                inventory_observed=True, roster_known=True, bench=pieces, units=[], equip_bag=[], shop_cards=cards)
    return sync(seq, **(data | updates))


def setup(g, mode_id="mode_multi_abyss"):
    g.batches.clear()
    g.pf.source.open = Mock()
    g.control.update(force_continue=True, click_inspect_uncertain=True, pause_before_ready=False)
    b = BackgroundPacketBridge(g.pf.source, owner=g.owner)
    b.pf.state.apply_event(offer(1, mode_id=mode_id))
    b._seen_match_epoch = b.pf.state.match_epoch
    b.pf.brain = Mock(is_alphaark=True)
    b.pf.brain.decide.side_effect = AlphaArkOfferFull("only skipOffer")
    b.pf.project_to_controller = Mock(side_effect=lambda **kw: b.pf.state.to_live_screen_state())
    b.pf._execute_alphaark_choice = Mock(side_effect=AssertionError("packet must not sell a substitute"))
    return b


def run(g, b, *, camera=True, **options):
    cfg = dict(mode="auto", round_entry_settle_sec=0, max_actions_per_round=1)
    return b.execute_rest_turn(g.actor.ctrl, cfg | options, actor=g.actor,
                               ocr_context=object() if camera else None)


@pytest.mark.parametrize("mode_id", ["mode_multi_abyss", "mode_single_20"])
def test_known_full_offer_goes_to_inspection_without_three_decisions(packet_game, mode_id):
    g = packet_game
    b = setup(g, mode_id)
    first = run(g, b)
    again = run(g, b)
    assert first["degraded_reason"] == again["degraded_reason"] == "promo_full"
    assert first["recover_turn"] == again["recover_turn"] == (b.pf.state.match_epoch, 10)
    assert first["ocr_turn"] and not first["ready_clicked"] and not first["actions"]
    b.pf.brain.decide.assert_called_once()
    b.pf._execute_alphaark_choice.assert_not_called()
    g.actor.click_ready.assert_not_called()
    g.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("case", ["disabled", "no-inspection", "hold", "dry", "no-camera", "single",
                                  "no-auto", "shop", "not-full", "solo", "other-error"])
def test_immediate_offer_review_is_narrow(packet_game, case):
    g = packet_game
    b = setup(g)
    if case == "disabled":
        g.control["force_continue"] = False
    if case == "no-inspection":
        g.control["click_inspect_uncertain"] = False
    if case == "hold":
        g.control["pause_before_ready"] = True
    if case == "shop":
        b.pf.state.in_promo_pick = False
    if case == "not-full":
        b.pf.state.bench_units.pop(3)
    if case == "solo":
        b.pf.state.mode_id = "mode_solo"  # 不能凭非联机就认定已同步真实单人模式
    if case == "other-error":
        b.pf.brain.decide.side_effect = RuntimeError("other")
    result = run(g, b, camera=case != "no-camera", mode="single" if case == "single" else "auto",
                 auto_ready=case != "no-auto", dry_run=case == "dry")
    assert "recover_turn" not in result and not result["ready_clicked"]
    g.actor.sell_bench_unit.assert_not_called()


@pytest.mark.parametrize("case", [
    "missing-id", "duplicate-id", "unknown", "no-seat", "unobserved", "not-rest", "spectator",
    "not-full", "wrong-slot", "paid", "bought", "uncertain", "equipment", "not-promo",
])
def test_solo_promo_needs_a_complete_bench_and_free_operator_cards(packet_game, case):
    st = setup(packet_game, "mode_single_20").pf.state
    assert st.can_review_full_offer
    if case == "missing-id":
        st.bench_entity_ids.pop(1)
    elif case == "duplicate-id":
        st.bench_entity_ids[1] = st.bench_entity_ids[0]
    elif case == "unknown":
        st.mode_id = None
    elif case == "no-seat":
        st.my_seat = None
    elif case == "unobserved":
        st.roster_known = False
    elif case == "not-rest":
        st.is_rest_phase = False
    elif case == "spectator":
        st.is_spectating = True
    elif case in ("not-full", "wrong-slot"):
        piece, uid = st.bench_units.pop(0), st.bench_entity_ids.pop(0)
        if case == "wrong-slot":
            st.bench_units[10], st.bench_entity_ids[10] = piece, uid
    elif case == "not-promo":
        st.in_promo_pick = False
    else:
        st.shop_cards[3].update({
            "paid": dict(price=1), "bought": dict(bought=True),
            "uncertain": dict(uncertain=True), "equipment": dict(kind="equipment"),
        }[case])
    assert not st.can_review_full_offer


@pytest.mark.parametrize("mode_id", ["mode_multi_abyss", "mode_single_20"])
@pytest.mark.parametrize("case", [
    "ok", "peer-status", "no-proof", "wrong-piece", "different-slot", "not-received",
    "different-id", "missing-id", "duplicate-id", "same-seat-changed", "peer", "slot",
    "missing", "cached", "old", "delayed", "battle", "another-round", "changed-price",
    "unknown", "offer-ended", "new-offer", "source-error", "paid", "promo-picked",
    "wrong-amount", "money", "no-amount", "old-balance", "title", "occupied", "later",
    "commands", "manual", "hold", "force-off", "inspect-off", "shop-closed", "roster",
    "bag", "equipped", "elite", "summon", "unrelated", "changed-mode",
])
def test_handoff_only_when_that_slot_is_verified_empty(packet_game, case, mode_id):
    g = packet_game
    b = setup(g, mode_id)
    st = b.pf.state
    turn = (st.match_epoch, 10)
    if case in ("elite", "summon", "equipped"):
        st.bench_units[2].update({"elite": dict(elite=True), "summon": dict(is_summon=True),
                                  "equipped": dict(equips=["小鼓"])}[case])
    if case == "missing-id":
        st.bench_entity_ids.pop(2)
    if case == "duplicate-id":
        st.bench_entity_ids[2] = st.bench_entity_ids[3]
    b._recover_turn(turn, "observe_aborted" if case == "unrelated" else "promo_full", {})
    ev = offer(1 if case == "old" else 2, sold=4 if case == "slot" else 2, mode_id=mode_id)
    if case == "changed-mode":
        ev.payload["mode_id"] = "mode_single_20" if st.is_coop_mode else "mode_multi_abyss"
    p = ev.payload
    if case == "different-id":
        p["bench"][0]["entity_id"] += 100
    if case == "new-offer":
        p["shop_cards"][1]["name"] = "铃兰"
    if case == "bag":
        p["equip_bag"] = [dict(slot=0, name="寻呼模块")]
    if case == "missing":
        del p["units"]
    p.update({
        "cached": dict(inventory_observed=False), "peer": dict(seat=4),
        "same-seat-changed": dict(seat=1, my_seat=1), "battle": dict(is_battle=True),
        "another-round": dict(round_num=11), "source-error": dict(error=True),
        "offer-ended": dict(in_promo_pick=False), "paid": dict(source_msg=354),
        "unknown": dict(unknown_ids={"chess_ids": [1234567]}), "roster": dict(roster_known=False),
    }.get(case, {}))
    if case != "not-received":
        b.pf._consume_events([ev])
        b._handle_round_or_match_transition([ev])
    if case == "peer-status":
        b._handle_round_or_match_transition([sync(3, source_msg=310, round_num=10)])
    if case == "later":
        b._handle_round_or_match_transition([sync(3, source_msg=306, money=3, round_num=10)])
    if case == "delayed":
        b._recovery_sync_at -= 12
    frame = st.to_live_screen_state()
    frame.shop_expanded = case != "shop-closed"
    if case == "title":
        frame.shop_cards[3].name = "雪猎"
    if case == "changed-price":
        frame.shop_cards[3].price = 2
    if case == "money":
        frame.money = 5
    if case == "occupied":
        frame.hand_full = True
    if case == "promo-picked":
        frame.promo_picked = True
    g.control.update({"commands": dict(pending_commands=["stop"]), "manual": dict(paused=True),
                      "hold": dict(pause_before_ready=True), "force-off": dict(force_continue=False),
                      "inspect-off": dict(click_inspect_uncertain=False)}.get(case, {}))
    proof = {"no-proof": None, "wrong-piece": (2, "云迹", 2, 3), "different-slot": (1, "寒檀", 2, 3),
             "wrong-amount": (2, "赫德雷", 2, 4), "old-balance": (2, "赫德雷", 1, 3),
             "no-amount": (2, "赫德雷", 2, None)}.get(case, (2, "赫德雷", 2, 3))
    # In co-op, the complete personal 306 and the same three free cards can
    # establish a manual vacancy without an assistant-issued sale.
    accepted = case in ("ok", "peer-status") or (case == "no-proof" and mode_id == "mode_multi_abyss")
    assert b.resume_from_ocr(turn, frame, promo_sale=proof) == accepted
    assert b.pf.project_to_controller.call_count == int(accepted)
    assert not b.resume_from_ocr(turn, frame)
    g.actor.sell_bench_unit.assert_not_called()
    g.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("case", [
    "ok", "blank", "closed", "other", "second-other", "low", "elite",
    "gear", "not-exact", "uncertain", "locked", "sold", "slot", "cash",
])
def test_targeted_read_stays_on_one_panel_and_requires_an_actual_sale(demo, monkeypatch, case):
    turn = make_turn(demo, monkeypatch)
    owner, brain, _, st, _ = demo
    owner._write_manual_control({**owner.read_manual_control(), "force_continue": True})
    owner._watching_teammate = Mock(return_value=False)
    owner._save_live_preview = Mock()
    owner._alpha_offer_sale_round = 2 if case == "sold" else None
    owner.live_bench_slots = [(2, "赫德雷")]
    owner.live_bench_meta = {2: {"uncertain": case == "uncertain"}}
    if case == "locked":
        turn.locked.add("bench")
    st.hand_full, st.in_promo_pick = True, True
    st.money = 2
    st.shop_cards = {3: st.shop_cards[3]}
    st.shop_cards[3].price = 0
    vis = owner.vision
    vis.is_sell_overlay_visible = Mock(return_value=False)
    vis.read_state = Mock(return_value=deepcopy(st))
    vis.read_money = Mock(return_value=2 if case == "cash" else 3)
    before = set(range(10))
    after = before - {1 if case == "slot" else 2}
    vis.detect_occupied_bench_slots = Mock(side_effect=[before, before] + [after] * 6)
    candidate = dict(name="赫德雷", uid=102, slot=2)
    seat = Obj(state={"bench": [candidate], "board": [{"name": "寒檀"}]})
    brain.promo_bench_sale = Mock(return_value=(candidate, Obj(label="免费领取")))
    brain.record = Mock()
    owner._consume_bench_slot = Mock()
    owner._rebuild_unit_equipped_items = Mock()
    image = np.full((720, 1280, 3), 120, np.uint8)
    turn.controller = Mock()
    turn.controller.post_screencap.return_value.wait.return_value.get.return_value = image
    turn.actor.dry_run = False
    empty = DetailPanelReading(None, "operator", panel_opened=case != "closed")
    details = DetailPanelReading("赫德雷", "operator", 1., elite=0, panel_opened=True, exact_title=True)
    if case == "other":
        empty = replace(empty, name="角峰")
    if case == "second-other":
        details = replace(details, name="真理")
    if case == "low":
        details = replace(details, confidence=.4)
    if case == "elite":
        details = replace(details, elite=1)
    if case == "gear":
        details = replace(details, equips=["不退者之盾"])
    if case == "not-exact":
        details = replace(details, exact_title=False)
    vis.read_detail_panel = Mock(side_effect=[empty, details if case != "blank" else empty])
    if case == "ok":
        outcome = turn._free_promo_slot(seat, set())
        assert outcome.promo_sale == (2, "赫德雷", 2, 3)
        assert vis.read_money.call_count == 2
        brain.record.assert_called_once_with("sell", uid=102, dest=None)
        owner._consume_bench_slot.assert_called_once_with(2)
        with pytest.raises(_UnconfirmedShopAction):
            turn._free_promo_slot(seat, set())
    else:
        with pytest.raises(_UnconfirmedShopAction):
            turn._free_promo_slot(seat, set())
        brain.record.assert_not_called()
        owner._consume_bench_slot.assert_not_called()
    deliberate = case in ("ok", "cash", "slot")
    touched = case not in ("uncertain", "locked", "sold")
    assert vis.read_detail_panel.call_count == (0 if not touched else 1 if case in ("other", "closed") else 2)
    assert turn.actor.click.call_count == turn.actor.dismiss_detail_safe.call_count == int(touched)
    assert turn.actor.sell_bench_unit.call_count == int(deliberate)
    assert not turn.actor.sell_board_unit.called and not turn.actor.click_ready.called
    calls = [c for c in vis.read_state.call_args_list if c.kwargs.get("read_shop")]
    assert all(c.kwargs.get("read_covenants") is False for c in calls)


@pytest.mark.parametrize("case", ["ok", "blank", "wrong", "uncertain", "stale", "wheel", "wrong-size", "moved"])
def test_missed_drag_gets_one_extra_read_on_the_existing_panel_only(packet_game, case):
    from agent.main import StrongholdAgentController
    from test_packet_ocr_review import _drag_attempt, _drag_review

    g = packet_game
    _drag_review(g, "move", moved=case == "moved")
    image = g.actor.ctrl.post_screencap.return_value.get.return_value
    panel = image.copy()
    later = panel.copy() if case != "wrong-size" else panel[:540, :960]
    active = []
    g.owner._is_force_continue.return_value = True
    g.actor.click.side_effect = lambda *args: active.extend([panel, later])
    g.actor.ctrl.post_screencap.return_value.get.side_effect = lambda: active.pop(0) if active else image
    g.vis.has_detail_panel.side_effect = lambda frame: frame is panel or frame is later
    g.vis.has_facing_prompt.side_effect = lambda _, frame, **kw: frame is later and case == "wheel"
    phase = g.vis.read_state.return_value
    g.vis.read_state.side_effect = lambda ctx, frame, **kw: Obj(
        **(vars(phase) | {"is_battle": frame is later and case == "stale"}))
    first = DetailPanelReading(None, "operator", panel_opened=True)
    verified = replace(g.inspect.return_value, exact_title=case != "uncertain")
    if case == "wrong":
        verified = replace(verified, name="角峰")
    if case == "blank":
        verified = first
    g.vis.read_detail_panel.side_effect = [first, verified]
    g.inspect.side_effect = lambda *a, **kw: StrongholdAgentController.inspect_point_via_detail(g.owner, *a, **kw)
    g.retry.side_effect = lambda: g.batches.append([sync(629, is_battle=True)])
    _drag_attempt(g)
    invalid = case in ("stale", "wheel", "wrong-size")
    assert g.vis.read_detail_panel.call_count == (1 if invalid else 2)
    g.actor.click.assert_called_once()
    assert g.actor.dismiss_detail_safe.call_count == int(not invalid)
    assert g.retry.call_count == int(case == "ok")
    assert g.pf.trace.ocr_receipts_confirmed == int(case == "moved")
    g.actor.click_ready.assert_not_called()


def test_recovery_closes_with_phase_change_instead_of_a_whole_board_scan(demo):
    owner, *_ = demo
    owner._packet_recovery_guard = lambda: False
    assert not owner._can_auto_reconcile_alphaark(RuntimeError("phase"), {}, 0)
    owner._packet_recovery_guard = lambda: True
    assert not owner._can_auto_reconcile_alphaark(_UnconfirmedShopAction("no name"), {}, 0)


def test_only_a_confirmed_sale_travels_to_the_next_clean_step(demo, monkeypatch):
    from agent.alphaark_live import Step
    from agent.vision import ShopSlotReading

    owner, brain, _, st, _ = demo
    device = Mock()
    turn = (1, 2)
    controls = {**owner.read_manual_control(), "force_continue": True, "click_inspect_uncertain": True}
    owner._write_manual_control(controls)
    owner._watching_teammate = Mock(return_value=False)
    owner._get_brain = Mock(return_value=brain)
    owner._resolve_alphaark_runtime_model = Mock(return_value="alphaark")
    owner._save_live_preview = Mock()
    owner.load_pending_memory_override = Mock(return_value=None)
    owner.vision.has_detail_panel.return_value = False
    owner.vision.read_covenant_bar = Mock(return_value={})
    device.post_screencap.return_value.wait.return_value.get.return_value = np.ones((720, 1280, 3), np.uint8)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, **kw: capture())
    monkeypatch.setattr("agent.main.NativeMaaActions._sleep", lambda *a: None)
    st.hand_full = st.in_promo_pick = True
    st.money = 2
    st.shop_cards = {3: ShopSlotReading(3, "霍尔海雅", "operator", price=0)}
    after = replace(st, money=3, hand_full=False)
    sale = (2, "赫德雷", 2, 3)
    owner.vision.read_state = Mock(side_effect=[st, after])
    step = Mock(side_effect=[Step(money=3, promo_sale=sale)])
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.step", step)
    bridge = owner._packet_bridge = Mock()
    owner._packet_recovery_guard = lambda: True
    bridge.resume_from_ocr.side_effect = lambda key, frame, **kw: (
        key == turn and frame.money == 3 and kw.get("promo_sale") == sale)
    result = owner._run_rest_turn(
        object(), device, dict(model_path="alphaark", play_mode="coop", prefer_hotkeys=False,
                               _packet_recovery_turn=turn, max_actions_per_round=2))
    step.assert_called_once()
    assert bridge.resume_from_ocr.call_count == 2 and owner.vision.read_covenant_bar.call_count == 1
    assert result["resumed_packet"] and not result["ready_clicked"]


@pytest.mark.parametrize("case", [
    "ok", "late-receipt", "absent", "blank", "wrong", "weak", "no-title",
    "wrong-round", "battle", "wheel", "ready", "promo", "size", "visible-stale",
    "takeover", "stopped", "none", "disabled", "duplicate",
])
def test_first_screencap_precedes_details_animation(packet_game, case):
    """M14 R1. A delayed panel is read once, and only a verified source permits a retry."""
    from agent.main import StrongholdAgentController
    from test_packet_ocr_review import _drag_attempt, _drag_review

    g = packet_game
    _drag_review(g, "deploy", moved=False)
    image = g.actor.ctrl.post_screencap.return_value.get.return_value
    first = image.copy()
    panel = image.copy() if case != "size" else image[:540, :960]
    active = []
    g.owner._is_force_continue.return_value = case != "disabled"
    g.actor.click.side_effect = lambda *args: active.extend([first, None if case == "none" else panel])
    g.actor.ctrl.post_screencap.return_value.get.side_effect = lambda: active.pop(0) if active else image
    g.vis.has_detail_panel.side_effect = lambda frame: (
        (frame is first and case == "visible-stale") or (frame is panel and case != "absent"))
    g.vis.has_facing_prompt.side_effect = lambda _, frame, **kw: frame is panel and case == "wheel"
    phase = g.vis.read_state.return_value

    def read(ctx, frame, **kw):
        values = vars(phase).copy()
        if frame is first and case == "visible-stale":
            values["is_battle"] = True
        if frame is panel:
            values.update(is_battle=case == "battle", is_ready=case == "ready", in_promo_pick=case == "promo")
            if case == "wrong-round":
                values["round_num"] += 1
        return Obj(**values)

    g.vis.read_state.side_effect = read
    answer = replace(g.inspect.return_value, exact_title=case != "no-title")
    if case in ("wrong", "blank"):
        answer = replace(answer, name=None if case == "blank" else "阿米娅")
    if case == "weak":
        answer = replace(answer, confidence=.32)
    g.vis.read_detail_panel.return_value = answer
    g.inspect.side_effect = lambda *a, **kw: StrongholdAgentController.inspect_point_via_detail(g.owner, *a, **kw)
    if case in ("takeover", "stopped"):
        from agent.main import _AutoInputStopped

        g.owner._check_recovery_input.side_effect = (
            [_AutoInputStopped("paused")] if case == "takeover" else [None, _AutoInputStopped("interrupted")]
        )
        with pytest.raises(_AutoInputStopped):
            _drag_attempt(g)
        assert not g.vis.read_detail_panel.called and not g.actor.dismiss_detail_safe.called
        assert not g.retry.called
    else:
        if case == "late-receipt":
            g.actor.dismiss_detail_safe.side_effect = lambda *a, **kw: g.batches.append([sync(629, is_battle=True)])
        if case == "duplicate":
            g.actor.dismiss_detail_safe.side_effect = lambda *a, **kw: setattr(
                g.vis.scan_board.return_value, "scores", {g.receipt.target: .95})
        g.retry.side_effect = lambda: g.batches.append([sync(629, is_battle=True)])
        _drag_attempt(g)
        valid = case in ("ok", "late-receipt", "wrong", "weak", "blank", "no-title", "duplicate")
        assert g.vis.read_detail_panel.call_count == int(valid)
        assert g.actor.dismiss_detail_safe.call_count == int(valid)
        assert g.retry.call_count == int(case == "ok")
    g.actor.click.assert_called_once()
    g.actor.click_ready.assert_not_called()
