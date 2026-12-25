"""Regression scenarios for delayed receipts and obscured equipment in OCR mode."""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_runtime import AlphaArkError
from agent.vision import DetailPanelReading, EquipSlotReading, ShopSlotReading
from test_alphaark_live import demo, game, screen  # shared offline controller and model fixtures


def make_turn(demo, monkeypatch):
    owner, brain, _, st, device = demo
    monkeypatch.setattr("agent.alphaark_live.time.sleep", lambda _: None)
    owner.info_source = "vision"
    owner._write_manual_control({**owner.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    turn = AlphaArkTurn(owner, brain, object(), device, 1.0, [])
    turn.actor = Mock(w=1280, h=720, history=[])
    turn.frame = Mock(return_value=device.image)
    turn.current = Mock(return_value=device.image)
    turn.st = st
    turn.locked = set()
    turn.same_rest = lambda x: x.is_rest_phase and not x.is_battle and not x.is_ready and not x.in_promo_pick
    return turn


def refreshed(st, **changes):
    updated = deepcopy(st)
    updated.money -= 1
    updated.shop_cards[3] = ShopSlotReading(3, "角峰", "operator")
    for key, value in changes.items():
        setattr(updated, key, value)
    return updated


def test_refresh_rereads_full_shop_and_never_replays_the_click(demo, monkeypatch):
    owner, brain, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="refresh")]
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    fresh = refreshed(st)
    owner.vision.read_state = Mock(side_effect=[screen(money=None), fresh])
    runner.rows = [dict(kind="end")]
    result = turn.step(turn.actor, screen(in_promo_pick=True), None, set(), set(), "m10", turn.same_rest)
    assert turn._pending_refresh is None
    assert result.money == fresh.money
    assert turn.actor.refresh_shop.call_count == 1
    assert owner.vision.read_state.call_count == 2
    assert all(c.kwargs.get("read_shop") and not c.kwargs.get("controls_only")
               for c in owner.vision.read_state.call_args_list)
    assert not turn.ended  # cached image is stale, the next action requires another main-loop pass
    assert brain.counts["refreshes"] == 1


def test_freeze_can_arrive_late_without_a_second_toggle(demo, monkeypatch):
    owner, _, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="freeze")]
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    owner.vision.read_state = Mock(side_effect=[screen(frozen=None), screen(frozen=True)])
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn.actor.toggle_freeze.assert_called_once()
    assert not turn._pending_freeze
    assert owner.vision.read_state.call_count == 2


@pytest.mark.parametrize("kind", ["refresh", "freeze"])
def test_unconfirmed_click_survives_force_continue_and_does_not_trigger_full_scan(demo, monkeypatch, kind):
    owner, brain, runner, st, device = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind=kind)]
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    for _ in range(2):
        retry = AlphaArkTurn(owner, brain, object(), device, 1, [])
        retry.current = turn.current
        retry.frame = turn.frame
        with pytest.raises(AlphaArkError, match="刷新|冻结") as err:
            retry.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
        assert not owner._can_auto_reconcile_alphaark(err.value, {}, 0)
    assert turn.actor.refresh_shop.call_count + turn.actor.toggle_freeze.call_count == 1
    assert 0 < owner.vision.read_state.call_count <= 6
    runner.rows = [dict(kind="refresh")]
    new_round = screen(round_num=st.round_num + 1)
    next_turn = make_turn(demo, monkeypatch)
    next_turn.step(turn.actor, new_round, None, set(), set(), "m10", next_turn.same_rest)
    assert turn.actor.refresh_shop.call_count + turn.actor.toggle_freeze.call_count == 2


@pytest.mark.parametrize("change", [
    {"money": 5}, {"money": None}, {"is_battle": True}, {"is_ready": True},
    {"round_num": 3}, {"in_promo_pick": True}, {"shop_expanded": False}, {"shop_cards": {}},
])
def test_unsafe_or_incomplete_refresh_frame_never_confirms(demo, monkeypatch, change):
    owner, _, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    turn._pending_refresh = (st.money, 0, turn._shop_sig(st))
    owner.vision.read_state = Mock(return_value=refreshed(st, **change))
    with pytest.raises(AlphaArkError):
        turn._verify_previous(st)
    assert turn._pending_refresh
    turn.actor.refresh_shop.assert_not_called()


def test_coin_drag_uncertainty_quarantines_only_its_slot(demo, monkeypatch):
    owner, brain, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    owner._last_detected_equip_occ = [4]
    owner._last_equip_readings = [EquipSlotReading(slot=3, occupied=False, occluded=True)]
    owner._confirmed_occluded_equip_slots.add(3)
    for slot, name in [(3, "盟约之币"), (4, "维式重锤")]:
        owner._inspected_equip_cache[slot] = DetailPanelReading(name, "equipment", 1., panel_opened=True)
        owner._equip_inspect_status[slot] = "confirmed"
    turn._confirm = Mock()
    turn._bag = Mock(return_value={3, 4})
    owner._checked_equip_drag = Mock(return_value=None)
    owner._consume_equipped_slot = Mock()
    with pytest.raises(AlphaArkError, match="是否消耗"):
        turn._equip(dict(name="盟约之币", slot=3, elite=False),
                    dict(name="拜松", cell=[3, 3], uid=224, items=[]))
    owner._checked_equip_drag.assert_called_once()
    owner._consume_equipped_slot.assert_not_called()
    assert 3 not in owner._inspected_equip_cache and 3 not in owner._confirmed_occluded_equip_slots
    assert owner._inspected_equip_cache[4].name == "维式重锤"
    seat = brain.observe(owner, st)
    assert all(x["name"] != "盟约之币" for x in seat.state["bag"])
    assert 3 in seat.state["unknown_bag"]
    # A new detail reading, not the previous name, can restore this slot.
    turn._read = Mock(return_value=DetailPanelReading("简易通讯机", "equipment", 1., panel_opened=True))
    assert turn._resolve_unread(seat)
    assert owner._inspected_equip_cache[3].name == "简易通讯机"


def test_unreadable_item_loses_stale_identity_before_drag(demo, monkeypatch):
    owner, _, _, _, _ = demo
    turn = make_turn(demo, monkeypatch)
    owner._inspected_equip_cache[3] = DetailPanelReading("盟约之币", "equipment", 1.)
    owner._equip_inspect_status[3] = "confirmed"
    turn._read = Mock(return_value=DetailPanelReading(None, None, 0., panel_opened=False))
    with pytest.raises(AlphaArkError, match="未执行"):
        turn._confirm(dict(name="盟约之币", slot=3, elite=False), item=True)
    assert 3 not in owner._inspected_equip_cache
    turn.actor.equip_to_board_cell.assert_not_called()


def test_price_conflict_invalidates_one_card_and_rechecks_before_any_touch(demo, monkeypatch):
    owner, _, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="buy", idx=0, price=2), dict(kind="sell", uid=109)]
    st.shop_cards[3].price = 7
    owner._shop_inspect_cache = {i: (c, "confirmed") for i, c in st.shop_cards.items()}
    owner._shop_inspect_status = {3: "confirmed"}
    turn._purchase = Mock()
    turn._remove = Mock()
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    assert 3 not in owner._shop_inspect_cache and 3 not in owner._shop_inspect_status
    assert 2 in owner._shop_inspect_cache
    with pytest.raises(AlphaArkError, match="画面价格"):
        turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn._purchase.assert_not_called()
    turn._remove.assert_not_called()


def test_action_input_timeout_does_not_permit_a_retry(demo, monkeypatch):
    owner, brain, runner, st, device = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="refresh")]
    turn.actor.refresh_shop.side_effect = TimeoutError("input timeout")
    with pytest.raises(TimeoutError):
        turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn.reset_after_reconcile()
    with pytest.raises(AlphaArkError, match="刷新"):
        turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_called_once()


def test_only_missing_or_uncertain_cards_do_not_prove_a_refresh(demo, monkeypatch):
    owner, _, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    turn._pending_refresh = (st.money, 0, turn._shop_sig(st))
    missed = refreshed(st)
    missed.shop_cards[3].uncertain = True
    del missed.shop_cards[5]
    owner.vision.read_state = Mock(return_value=missed)
    with pytest.raises(AlphaArkError, match="商品未更新"):
        turn._verify_previous(missed)
    assert turn._pending_refresh


def test_inspection_keeps_user_locked_equipment(demo, monkeypatch):
    owner, _, _, _, _ = demo
    turn = make_turn(demo, monkeypatch)
    turn.locked.add("equip_bag")
    owner._inspected_equip_cache[3] = DetailPanelReading("盟约之币", "equipment", 1.)
    turn._read = Mock(return_value=None)
    with pytest.raises(AlphaArkError):
        turn._confirm(dict(name="盟约之币", slot=3, elite=False), item=True)
    assert owner._inspected_equip_cache[3].name == "盟约之币"


@pytest.mark.parametrize("late_credit", [True, False])
def test_sale_waits_for_a_late_second_frame_but_never_sells_again(demo, monkeypatch, late_credit):
    from agent.vision import BoardScan

    owner, brain, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    turn._confirm = Mock()
    turn._hand = Mock(return_value=set())
    turn.deployment = Mock()
    before = BoardScan((), {}, {(3, 3): .9, (4, 3): .9})
    after = BoardScan((), {}, {(4, 3): .9})
    turn.deployment._grid_frame.side_effect = [before] + [after] * 8
    owner.vision.read_money = Mock(side_effect=[5] * 5 + [6] + ([6] if late_credit else [5, 5]))
    piece = brain.observe(owner, st).identity(224)
    if late_credit:
        turn._remove(piece, sale=True)
        assert (3, 3) not in owner.board_unit_records
        assert owner.vision.read_money.call_count == 7
    else:
        with pytest.raises(AlphaArkError, match="离场结果无法确认"):
            turn._remove(piece, sale=True)
        assert owner.board_unit_records[(3, 3)] == "拜松"
    turn.actor.sell_board_unit.assert_called_once()


@pytest.mark.parametrize("fault", ["", "name", "price", "balance", "missing", "selected", "changed"])
def test_animated_card_face_requires_an_exact_fresh_match_before_touch(game, monkeypatch, fault):
    from agent.main import _CardChangedBeforeTouch
    from test_live_guards import _r3_purchase

    owner, _, device = game
    purchase, normal, selected, bought = _r3_purchase(game)
    monkeypatch.setattr(purchase.actor, "_sleep", lambda _: None)
    purchase._changed = Mock(side_effect=[True, fault == "changed"] + [False] * 4)
    owner.vision.same_highlighted_operator = Mock(return_value=False)
    current = deepcopy(purchase.state)
    slot = purchase.card.slot
    if fault == "name":
        current.shop_cards[slot].name = "拜松"
    if fault == "price":
        current.shop_cards[slot].price = 7
    if fault == "balance":
        current.money -= 1
    if fault == "missing":
        current.shop_cards.clear()
    if fault == "selected":
        purchase._frame = Mock(side_effect=[normal, normal, selected])
    owner.vision.read_state = Mock(return_value=current)
    device.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else bought)
    if fault:
        with pytest.raises(_CardChangedBeforeTouch):
            purchase._select_and_confirm()
        assert not device.clicks and not device.swipes
    else:
        purchase._select_and_confirm()
        assert len(device.clicks) == 2


@pytest.mark.parametrize("fault", ["", "source", "target", "remaining", "unrelated", "flicker"])
def test_faint_move_needs_both_details_and_stable_board(demo, monkeypatch, fault):
    import numpy as np
    from agent.main import _AutoInputStopped, _BoardDeployment
    from agent.vision import BoardScan

    owner, brain, _, st, device = demo
    make_turn(demo, monkeypatch)
    src, dst, other = (3, 0), (1, 0), (4, 3)
    owner.board_unit_records = {src: "伊桑", other: "拜松"}
    owner.board_unit_meta = {src: {"name": "伊桑", "elite": False}}
    owner.occupied_board_cells = set(owner.board_unit_records)
    actor = Mock(w=1280, h=720, dry_run=False)
    dep = _BoardDeployment(owner, object(), device, actor, brain, st, 1.0, set(), lambda _: True)
    dep._allowed = Mock(return_value=True)
    dep.frame = Mock(return_value=device.image)
    dep.scan = Mock(return_value=(device.image, []))
    dep.last_scan_frame = device.image
    owner._scan_bench_slots_safe = Mock(return_value=[])
    before = {(c, r): np.zeros((24, 24), np.uint8) for c in range(6) for r in range(4)}
    after = {**before, src: before[src] + 19, dst: before[dst] + 15}
    first = BoardScan((), before, {src: .84, other: .91})
    seen = {src: .65, dst: .85, other: .91}
    if fault == "unrelated":
        seen[(5, 1)] = .8
    last = BoardScan((), after, seen)
    scans = [first] + [last] * 6 + [last]
    if fault == "flicker":
        scans[5] = first
    dep._grid_frame = Mock(side_effect=scans)
    dep._remaining = Mock(side_effect=[6, 6, 5 if fault == "remaining" else 6])
    target_rd = DetailPanelReading("拜松" if fault == "target" else "伊桑", "operator", 1., panel_opened=True)
    source_rd = DetailPanelReading(None, None, 0., panel_opened=False)
    owner.inspect_point_via_detail = Mock(side_effect=[target_rd, target_rd if fault == "source" else source_rd])
    if fault in {"source", "target", "remaining"}:
        with pytest.raises(_AutoInputStopped):
            dep.place(None, "伊桑", dst, "left", source=src)
    else:
        landed, _, _ = dep.place(None, "伊桑", dst, "left", source=src)
        if fault:
            assert landed is None and not owner.inspect_point_via_detail.called
        else:
            assert landed == dst and owner.inspect_point_via_detail.call_count == 2
    actor.move_board_unit.assert_called_once()


@pytest.mark.parametrize("fault", ["missing", "unknown-price", "other-card", "sold", "uncertain", "confirmed"])
def test_price_reread_never_falls_through_to_a_sale(demo, monkeypatch, fault):
    owner, _, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="buy", idx=0, price=2), dict(kind="sell", uid=109)]
    st.shop_cards[3].price = 7
    turn._purchase = Mock()
    turn._remove = Mock()
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    card = st.shop_cards[3]
    card.price = 2
    if fault == "missing":
        del st.shop_cards[3]
    if fault == "other-card":
        card.name = "角峰"
    if fault == "unknown-price":
        card.price = None
    if fault == "sold":
        card.bought = True
    if fault == "uncertain":
        card.uncertain = True
    if fault == "confirmed":
        turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
        turn._purchase.assert_called_once()
    else:
        with pytest.raises(AlphaArkError, match="画面价格"):
            turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
        turn._purchase.assert_not_called()
    turn._remove.assert_not_called()


def test_reentering_after_an_unclear_drag_cannot_retarget_the_same_coin(demo, monkeypatch):
    owner, brain, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    owner._last_detected_equip_occ = [3]
    owner._inspected_equip_cache[3] = DetailPanelReading("盟约之币", "equipment", 1.)
    turn._confirm = Mock()
    turn._bag = Mock(return_value={3})
    owner._checked_equip_drag = Mock(return_value=None)
    with pytest.raises(AlphaArkError, match="是否消耗"):
        turn._equip(dict(name="盟约之币", slot=3, elite=False),
                    dict(name="拜松", cell=[3, 3], uid=224, items=[]))
    # A late or stale reread reports the same name, now aimed at another operator.
    owner._inspected_equip_cache[3] = DetailPanelReading("盟约之币", "equipment", 1.)
    owner._equip_inspect_status[3] = "confirmed"
    retry = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="equip", item=303, target=225), dict(kind="end")]
    retry._equip = Mock()
    retry._reposition = Mock()
    retry.step(retry.actor, st, None, set(), set(), "m10", retry.same_rest)
    assert retry.ended
    retry._equip.assert_not_called()
    owner._checked_equip_drag.assert_called_once()
    retry.ended = False
    retry.step(retry.actor, screen(round_num=st.round_num + 1), None, set(), set(), "m10", retry.same_rest)
    retry._equip.assert_called_once()
    owner.reset_match_state()
    assert not owner._alpha_uncertain_items


def test_main_loop_keeps_state_together_with_the_fresh_frame(demo, monkeypatch):
    owner, _, runner, st, device = demo
    turn = make_turn(demo, monkeypatch)
    turn._pending_refresh = (st.money, 0, turn._shop_sig(st))
    turn._remember_shop_action()
    fresh = refreshed(st)
    observed = []
    runner.rows = [dict(kind="end")]
    runner.plan = [dict(uid=224, cell=[3, 3], dir="right"), dict(uid=225, cell=[4, 3], dir="right")]
    missing = deepcopy(st)
    missing.money = None
    next_image = device.image.copy()
    next_image[0, 0, :] = 123

    def wait_for_shop(*args, **kwargs):
        if not observed:
            observed.append(True)
            device.image = next_image
            return missing
        return deepcopy(fresh)

    owner.vision.read_state = Mock(side_effect=wait_for_shop)
    original_step = AlphaArkTurn.step
    decisions = []

    def check_image(self, actor, state, img, *args, **kwargs):
        decisions.append((state.money, img[0, 0, 0], state.shop_cards[3].name))
        return original_step(self, actor, state, img, *args, **kwargs)

    monkeypatch.setattr(AlphaArkTurn, "step", check_image)
    owner.vision.read_money = Mock(side_effect=AssertionError("pending refresh must be handled first"))
    owner.execute_rest_turn(None, device, dict(brain="onnx", model_path="alphaark", map_id="m10",
                                              strategy_id="band_bonus", auto_ready=False))
    assert decisions == [(4, 123, "角峰")]
    assert owner._alpha_pending_shop is None


def test_manual_pause_stops_refresh_checks_without_new_gestures(demo, monkeypatch):
    from agent.main import _AutoInputStopped

    owner, _, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    turn._pending_refresh = (st.money, 0, turn._shop_sig(st))
    turn.frame.side_effect = _AutoInputStopped("人工接管")
    with pytest.raises(_AutoInputStopped, match="人工接管"):
        turn._verify_previous(st)
    assert turn._pending_refresh and turn.frame.call_count == 1
    turn.actor.refresh_shop.assert_not_called()
    owner.vision.read_state.assert_not_called()


def test_price_conflict_survives_force_continue_and_expires_next_round(demo, monkeypatch):
    owner, _, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="buy", idx=0, price=2)]
    st.shop_cards[3].price = 7
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    retry = make_turn(demo, monkeypatch)
    retry._purchase = Mock()
    st.shop_cards[3].price = None
    with pytest.raises(AlphaArkError, match="画面价格"):
        retry.step(retry.actor, st, None, set(), set(), "m10", retry.same_rest)
    retry._purchase.assert_not_called()
    retry.step(retry.actor, screen(round_num=st.round_num + 1), None, set(), set(), "m10", retry.same_rest)
    retry._purchase.assert_called_once()
    assert owner._alpha_price_recheck is None


def test_packet_fallback_to_vision_never_waives_free_roll_payment_check(demo, monkeypatch):
    owner, _, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    owner.info_source = "packet"
    owner._packet_fresh_snapshot = Mock(return_value=None)
    owner.vision.read_state = Mock(return_value=refreshed(st))
    turn._pending_refresh = (st.money, 1, turn._shop_sig(st))
    with pytest.raises(AlphaArkError, match="免费刷新后检测到扣款"):
        turn._verify_previous(st)
    assert turn._pending_refresh
    turn.actor.refresh_shop.assert_not_called()


@pytest.mark.parametrize("case", [
    "success", "missing_identity", "empty", "locked", "manual", "changed", "round", "elite",
    "item", "no_pick", "cannot_inspect", "pending", "mismatch", "other_slot", "no_money",
    "flicker", "full_mismatch", "stale", "no_model_sale", "disabled", "paid", "repeat",
])
def test_full_offer_sell_once_after_model_ranking_and_fresh_check(demo, monkeypatch, case):
    from agent.main import _AutoInputStopped

    o, brain, runner, _, device = demo
    st = screen(
        round_num=12, level=5, in_promo_pick=True, hand_full=True, money=6, remaining_deploy=0,
        shop_cards={3: ShopSlotReading(3, "深靛", "operator", price=0),
                    4: ShopSlotReading(4, "拜松", "operator", price=0)},
    )
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": case != "cannot_inspect",
                             "force_continue": case != "disabled"})
    # 控制器在每一步调用模型前都会用本帧更新商店。
    brain.sync_live_state(st, map_id="m10")
    o.live_bench_slots = [(0, "伊桑"), (1, "角峰"), (2, "霜叶"), (8, "慕斯")]
    o.live_bench_meta = {i: dict(name=name, elite=i == 1, equips=["维式重锤"] if i == 2 else [])
                         for i, name in o.live_bench_slots}
    o._last_detected_bench_occ = [0, 1, 2, 8]
    if case == "empty":
        o.live_bench_slots.clear()
    if case == "repeat":
        o._alpha_offer_sale_round = 12
    turn = AlphaArkTurn(o, brain, object(), device, 1.0, [])
    actor = Mock(w=1280, h=720, dry_run=False)
    calls = []
    def rank(op, q):
        assert op == "rank"
        calls.append(deepcopy(q))
        if q["promo"]:
            # 有六张卡没有读出名字，不能当空位。腾出一格后才允许选卡。
            size = len(q["bench"]) + len(q["unknown_bench"])
            rows = [{"kind": "skipOffer"}] if size == 10 or case == "no_pick" else [{"kind": "offer", "idx": 0}]
        else:
            assert q["shop"] == []
            ids = [q["board"][0]["uid"], 100, 101, 102, 105]
            if case != "no_model_sale":
                ids.append(108)
            rows = [dict(kind="sell", uid=i) for i in ids]
        return dict(phase="offer" if q["promo"] else "econ", ranked=[dict(logit=1.0, **r) for r in rows],
                    value=0.1, tokens=20)

    monkeypatch.setattr(runner, "request", rank)
    def fresh(*a, **kw):
        now = deepcopy(st)
        if case == "changed":
            now.in_promo_pick = False
        elif case == "round":
            now.round_num += 1
        elif case == "stale" and o.inspect_point_via_detail.called:
            now.shop_cards[3].name = "角峰"
        elif case == "paid":
            now.shop_cards[3].price = 2
        return now
    def inspect(*a, **kw):
        if case == "pending":
            o._write_manual_control({**o.read_manual_control(), "pending_commands": [{"cmd": "click_ready"}]})
        elif case == "manual":
            o._write_manual_control({**o.read_manual_control(), "paused": True})
        return DetailPanelReading(
            name="角峰" if case == "mismatch" else "慕斯", kind="operator", confidence=1.0,
            elite=None if case == "missing_identity" else int(case == "elite"), panel_opened=True,
            equips=["维式重锤"] if case == "item" else [],
        )
    def occupied(*a, **kw):
        if not actor.sell_bench_unit.called:
            return list(range(9 if case == "full_mismatch" else 10))
        if case == "flicker" and o.vision.read_money.called:
            return list(range(10))
        return sorted(set(range(10)) - {9 if case == "other_slot" else 8})
    o.inspect_point_via_detail = Mock(side_effect=inspect)
    o.vision.read_state = Mock(side_effect=fresh)
    o.vision.detect_occupied_bench_slots = Mock(side_effect=occupied)
    o.vision.read_money = Mock(return_value=6 if case == "no_money" else 7)
    args = (actor, st, device.image, {"bench"} if case == "locked" else set(), set(), "m10", lambda _: True)
    if case == "success":
        result = turn.step(*args)
        assert result.money == 7
        assert len(calls) == 3 and o.vision.read_money.call_count == 2
        assert o._last_detected_bench_occ == sorted(set(range(10)) - {8})
        assert (8, "慕斯") not in o.live_bench_slots
        assert o._alpha_offer_sale_round == 12
        actor.sell_bench_unit.assert_called_once_with(8, shop_expanded=True)
    else:
        with pytest.raises((AlphaArkError, _AutoInputStopped)):
            turn.step(*args)
        if case in ("other_slot", "no_money", "flicker"):
            actor.sell_bench_unit.assert_called_once_with(8, shop_expanded=True)
            assert (8, "慕斯") in o.live_bench_slots and o.read_manual_control()["paused"]
        else:
            actor.sell_bench_unit.assert_not_called()
    actor.click.assert_not_called()
    actor.click_ready.assert_not_called()


@pytest.mark.parametrize("case", ["updated", "stale", "different_round", "changed_credit", "intruder", "no_credit", "occupied"])
def test_full_bench_delayed_deploy_count_after_overlap_sale(demo, case):
    from agent.vision import BoardScan

    owner, brain, _, st, device = demo
    owner._write_manual_control({**owner.read_manual_control(), "click_inspect_uncertain": True})
    owner.board_unit_records = {(3, 1): "拜松", (3, 2): "角峰"}
    owner.occupied_board_cells = set(owner.board_unit_records)
    st.money, st.remaining_deploy, st.hand_full = 6, 0, True
    turn = AlphaArkTurn(owner, brain, object(), device, 1.0, [])
    turn.actor = Mock(w=1280, h=720)
    turn.st = st
    turn.current = Mock(return_value=device.image)
    turn._confirm = Mock()
    turn._hand = Mock(return_value=set(range(10)))
    dep = Mock()
    dep._grid_frame.return_value = BoardScan((), {}, {(3, 1): .89, (3, 2): .96})
    turn._deployment = Mock(return_value=dep)
    owner.vision.read_money = Mock(return_value=6 if case == "no_credit" else 7)
    if case == "changed_credit":
        owner.vision.read_money.side_effect = [7, 8] * 4
    def detail(*args, **kwargs):
        if "相邻" in kwargs.get("label", ""):
            name = "霜叶" if case == "intruder" else "角峰"
            return DetailPanelReading(name, "operator", confidence=1.0, elite=0, panel_opened=True)
        return DetailPanelReading(None, None, panel_opened=case == "occupied")
    owner.inspect_point_via_detail = Mock(side_effect=detail)

    def state(*args, **kwargs):
        after = owner.inspect_point_via_detail.called and case != "stale"
        return screen(round_num=st.round_num + int(case == "different_round"), money=7,
                      remaining_deploy=int(after), hand_full=True)

    owner.vision.read_state = Mock(side_effect=state)
    piece = dict(name="拜松", uid=brain.board_uid((3, 1)), cell=[3, 1], elite=False, items=[])
    if case == "updated":
        turn._remove(piece, sale=True)
        assert owner.board_unit_records == {(3, 2): "角峰"}
        assert owner.vision.read_money.call_count == 4
        assert owner.inspect_point_via_detail.call_count == 2
    else:
        with pytest.raises(AlphaArkError):
            turn._remove(piece, sale=True)
        assert owner.board_unit_records[(3, 1)] == "拜松"
        if case in ("different_round", "no_credit", "changed_credit"):
            owner.inspect_point_via_detail.assert_not_called()
        elif case in ("intruder", "stale"):
            owner.inspect_point_via_detail.assert_called_once()
    turn.actor.sell_board_unit.assert_called_once()
    turn.actor.sell_bench_unit.assert_not_called()


def _late_game_full_bench(demo, names, *, round_num=12):
    owner, brain, runner, st, _ = demo
    st.round_num = round_num
    st.money = 10
    st.shop_cards = {5: ShopSlotReading(5, "慕斯", "operator", price=2)}
    brain.sync_live_state(st, map_id="m10")
    owner.live_bench_slots = list(enumerate(names))
    owner.live_bench_meta = {
        i: {"name": name, "elite": i == 1, "equips": [], "equip_items": []}
        for i, name in enumerate(names)
    }
    owner._last_detected_bench_occ = list(range(10))
    seat = brain.observe(owner, st)
    idx = next(idx for idx, pos in seat.slots.items() if pos == 5)
    runner.rows = [dict(kind="buy", idx=idx, price=2)]
    return owner, brain, seat, st


def test_late_game_full_bench_buy_sells_lowest_tier_single(demo):
    _, brain, seat, st = _late_game_full_bench(
        demo, ["伊桑", "角峰", "霜叶", "慕斯", "拜松", "深靛", "霜叶", "角峰", "慕斯", "深靛"]
    )
    assert len(seat.state["bench"]) == 10
    choice = brain.decide(seat, st)
    row = next(r for r in seat.state["bench"] if r["slot"] == 4)
    assert row["name"] == "拜松"
    assert choice.kind == "sell" and choice.slot == 4
    assert choice.raw["uid"] == row["uid"]
    assert "[整备腾位]" in brain.last_decision["reason"]


def test_early_game_full_bench_still_waits_without_auto_selling(demo):
    _, brain, seat, st = _late_game_full_bench(
        demo, ["伊桑", "角峰", "霜叶", "慕斯", "拜松", "深靛", "霜叶", "角峰", "慕斯", "深靛"],
        round_num=9,
    )
    with pytest.raises(AlphaArkError, match="整备区已满"):
        brain.decide(seat, st)


def test_full_bench_never_breaks_duplicate_pairs(demo):
    _, brain, seat, st = _late_game_full_bench(
        demo, ["伊桑", "角峰", "霜叶", "慕斯", "拜松", "深靛", "霜叶", "角峰", "慕斯", "深靛"]
    )
    seat.state["bench"] = [
        r for r in seat.state["bench"] if r["name"] != "拜松"
    ]
    # 补一个凑满 10 的对子占位：只剩伊桑单张和同名成对，不应自动卖人。
    seat.state["bench"].append(dict(seat.state["bench"][0], uid=9999, slot=4))
    with pytest.raises(AlphaArkError, match="未自动卖人"):
        brain.decide(seat, st)


def test_price_conflict_second_stable_frame_buys_at_observed_price(demo, monkeypatch):
    owner, brain, runner, st, _ = demo
    st.money = 10
    st.shop_cards = {3: ShopSlotReading(3, "拜松", "operator", price=7)}
    seat = brain.observe(owner, st)
    idx = next(idx for idx, pos in seat.slots.items() if pos == 3)
    runner.rows = [dict(kind="buy", idx=idx, price=2)]
    turn = make_turn(demo, monkeypatch)
    turn._purchase = Mock()
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    assert owner._alpha_price_recheck is not None
    turn._purchase.assert_not_called()
    retry = make_turn(demo, monkeypatch)
    retry._purchase = Mock()
    retry.step(retry.actor, st, None, set(), set(), "m10", retry.same_rest)
    retry._purchase.assert_called_once()
    choice = retry._purchase.call_args.args[0]
    assert choice.kind == "buy" and choice.raw["price"] == 7
    assert "(7金)" in choice.label
    assert owner._alpha_price_recheck is None


def test_equip_collapses_shop_first_and_reopens_after_drag(demo, monkeypatch):
    import numpy as np

    owner, _, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    turn = make_turn(demo, monkeypatch)
    turn.st.shop_expanded = True
    turn._confirm = Mock(return_value=DetailPanelReading("维式重锤", "equipment", 1.0, panel_opened=True))
    turn._hand = Mock(return_value={9})
    turn._bag = Mock(return_value={3})
    owner._last_detected_equip_occ = [3]
    owner._checked_equip_drag = Mock(return_value=(frame, []))
    tgt = {"slot": 9, "name": "慕斯", "items": [], "uid": 901}
    assert turn._equip({"slot": 3, "name": "维式重锤", "elite": False}, tgt) is None
    turn.actor.ensure_shop_closed.assert_called_once_with(True)
    assert turn._bag.call_args.kwargs["shop_expanded"] is False
    assert owner._checked_equip_drag.call_args.kwargs["expanded"] is False
    turn.actor.ensure_shop_open.assert_called_once_with(False)
    assert turn.st.shop_expanded is True


def test_equip_aborts_without_drag_when_shop_cannot_collapse(demo, monkeypatch):
    import numpy as np

    owner, _, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.image = frame
    turn = make_turn(demo, monkeypatch)
    turn.st.shop_expanded = True
    turn._confirm = Mock(return_value=DetailPanelReading("维式重锤", "equipment", 1.0, panel_opened=True))
    turn._hand = Mock(return_value={9})
    turn._bag = Mock(return_value={3})
    owner.vision.read_state = Mock(return_value=screen(shop_expanded=True))
    owner._checked_equip_drag = Mock()
    with pytest.raises(AlphaArkError, match="收起商店失败"):
        turn._equip({"slot": 3, "name": "维式重锤", "elite": False},
                    {"slot": 9, "name": "慕斯", "items": [], "uid": 901})
    owner._checked_equip_drag.assert_not_called()
    assert turn.st.shop_expanded is True
