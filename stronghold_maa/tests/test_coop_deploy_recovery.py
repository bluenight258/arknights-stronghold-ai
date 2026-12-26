"""A failed co-op bench drag may hand back only on fresh, matching inventory."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn, Step
from agent.packet_capture import PacketEvent
from agent.packet_receipts import PendingReceipt
from test_alphaark_live import demo, game
from test_coop_prep_budget import bridge_for_round, clock, setup_live
from test_coop_refresh_resume import cards, inventory, prime, push, view


def full(seq, mode="before", **overrides):
    goods = cards("霜叶")
    goods[0] = dict(slot=2, name="M3茧甲", kind="equipment", price=2)
    bought = mode in ("item", "both")
    higher = mode in ("upgrade", "both")
    data = dict(
        level=2 if higher else 1, upgrade_cost=3, money=8 - 3 * higher - 2 * bought,
        units=[dict(col=1, row=1, name="卡达", entity_id=24, facing="right")],
        bench=[dict(slot=3, name="遥", entity_id=1273), dict(slot=4, name="遥", entity_id=255)],
        shop_cards=goods[1:] if bought else goods,
        equip_bag=[dict(slot=3, name="M3茧甲", entity_id=1404)] if bought else [],
    )
    if bought:
        data.update(source_msg=354, incremental=False, ack_seq=56, action="buy", replace_shop=True)
    data.update(overrides)
    money = data.pop("money")
    event = inventory(seq, balance=money, **data)
    return replace(event, kind="action_ack") if bought else event


def stalled(b):
    controls = prime(b)
    push(b, full(3))
    pf, st = b.pf, b.pf.state
    pf._receipt_context = None
    pf.trace.degraded_reason = "ack_timeout"
    pf._wait_for_ack_or_delta = Mock(return_value=False)
    pf._check_source_unreadable = Mock(return_value=None)
    pending = PendingReceipt(st, "layout", slot=3, target=(2, 0), facing="right", name="遥")
    turn = st.match_epoch, st.round_num
    retry = Mock()
    assert pf._wait_ack_with_retry(
        st.last_seq, "上场", retry, retries=0, pause_on_timeout=True, on_status=None, receipt=pending
    ) == (False, False)
    retry.assert_not_called()
    assert pf._unconfirmed_deploy is pending
    pf.project_to_controller.reset_mock()
    res = b._recover_turn(turn, "ack_timeout", {"failed_kind": "layout", "actions": []})
    assert res["recovery_locks"] == ("board",)
    return turn, controls


@pytest.mark.parametrize("mode", ["upgrade", "item", "both"])
def test_same_entity_still_on_bench_after_once_only_local_trade(clock, mode):
    b = bridge_for_round()
    turn, _ = stalled(b)
    with b.suspend_projection_for_ocr():
        assert not b.resume_from_ocr(turn, view(b))
        if mode == "both":
            push(b, full(4, "upgrade"))
        status = PacketEvent(seq=6, ts=6, kind="round_sync", payload={"source_msg": 310, "my_seat": 2})
        push(b, full(5, mode), status)
        proof = (1, 8) if mode == "upgrade" else None
        assert b.resume_from_ocr(turn, view(b), deploy_upgrade=proof)
        assert b.pf.state.bench_entity_ids[3] == 1273 and (2, 0) not in b.pf.state.board_units
        assert b.pf._unconfirmed_deploy is None
        assert not b.resume_from_ocr(turn, view(b))
        b.pf.project_to_controller.assert_called_once()
        assert b._recovery_turn is None


@pytest.mark.parametrize("case", [
    "stale", "old_seq", "no_inventory", "seat", "wrong_round", "teammate", "incremental",
    "source", "ready", "boss_done", "promo", "roster", "error", "unknown", "same_level",
    "unexpected_level", "wrong_spent", "wrong_cost", "bonus_change", "freeze", "changed_store",
    "missing_id", "same_name_swap", "duplicate_id", "duplicate_slot", "target_occupied",
    "different_unit", "board_shift", "facing", "same_id_new_elite", "move_out_and_back",
    "money", "screen_round", "shelf", "hidden", "confidence", "uncertain", "upgrade_pending", "budget",
    "reason", "other_kind", "no_channel", "paused", "pending_commands",
    "control_unavailable", "pause_before_ready", "force_continue", "click_inspect_uncertain",
])
def test_unresolved_or_conflicting_drag_cannot_release_board_lock(clock, case):
    b = bridge_for_round()
    turn, mc = stalled(b)
    change = {
        "no_inventory": {"inventory_observed": False}, "seat": {"seat": 1},
        "wrong_round": {"round_num": 12}, "teammate": {"my_seat": 1},
        "incremental": {"incremental": True}, "source": {"source_msg": 302},
        "ready": {"is_ready": True}, "boss_done": {"is_battle": True},
        "promo": {"in_promo_pick": True}, "roster": {"roster_known": False},
        "error": {"error": 1}, "unknown": {"unknown_ids": ["missing"]},
        "same_level": {"level": 1}, "unexpected_level": {"level": 3},
        "wrong_spent": {"money": 4}, "freeze": {"frozen": True},
        "bonus_change": {"equip_bag": [dict(slot=0, name="额外装备")]},
        "changed_store": {"shop_cards": cards("拜松")},
    }.get(case, {})
    with b.suspend_projection_for_ocr():
        event = full(3 if case == "old_seq" else 5, "upgrade", **change)
        bench, board = event.payload["bench"], event.payload["units"]
        if case == "missing_id":
            bench[0].pop("entity_id")
        if case == "same_name_swap":
            bench[0]["entity_id"], bench[1]["entity_id"] = 255, 1273
        if case == "duplicate_id":
            bench[1]["entity_id"] = 1273
        if case == "duplicate_slot":
            bench.append(dict(slot=3, name="遥", entity_id=1273))
        if case == "target_occupied":
            board.append(dict(col=2, row=0, name="遥", entity_id=1273))
        if case == "different_unit":
            bench[0]["name"] = "空弦"
        if case == "board_shift":
            board[0]["row"] = 0
        if case == "facing":
            board[0]["facing"] = "left"
        if case == "same_id_new_elite":
            bench[0]["elite"] = True
        if case == "move_out_and_back":
            push(b, full(4, "upgrade", bench=[]))
        push(b, event)
        frame = view(b)
        if case == "stale":
            clock.now += 8.1
        if case == "money":
            frame.money = 9
        if case == "screen_round":
            frame.round_num = 12
        if case == "shelf":
            frame.shop_cards.pop(2)
        if case == "hidden":
            frame.shop_expanded = False
        if case == "confidence":
            frame.shop_cards[2] = replace(frame.shop_cards[2], confidence=.4)
        if case == "uncertain":
            frame.uncertain_shop_slots = {2}
        if case == "upgrade_pending":
            frame.upgrade_pending = True
        if case == "budget":
            b._resumed_deploy_turn = turn
        if case == "reason":
            b._recovery_reason = "observe_aborted"
        if case == "other_kind":
            b._recovery_kind = "sell"
        if case == "no_channel":
            b.pf._check_source_unreadable.return_value = object()
        if case in ("paused", "pending_commands", "control_unavailable", "pause_before_ready"):
            mc[case] = True
        if case in ("force_continue", "click_inspect_uncertain"):
            mc[case] = False
        proof = (1, 7) if case == "wrong_cost" else (1, 8)
        assert not b.resume_from_ocr(turn, frame, deploy_upgrade=proof)
        b.pf.project_to_controller.assert_not_called()


@pytest.mark.parametrize("case", ["missing_ack", "partial", "wrong_item", "more_items", "wrong_price",
                                  "free", "inventory", "delta", "second_offer", "same_offer", "mixed"])
def test_unrelated_purchase_cannot_reopen_movement(clock, case):
    b = bridge_for_round()
    turn, _ = stalled(b)
    with b.suspend_projection_for_ocr():
        changes = {
            "missing_ack": {"ack_seq": 0}, "partial": {"replace_shop": False},
            "wrong_price": {"money": 5}, "free": {"money": 8},
            "inventory": {"equip_bag": []}, "delta": {"incremental": True},
            "same_offer": {"shop_cards": full(3).payload["shop_cards"]},
        }.get(case, {})
        trade = full(4, "item", **changes)
        if case == "wrong_item":
            trade.payload["equip_bag"][0]["name"] = "别的装备"
        if case == "more_items":
            trade.payload["equip_bag"].append(dict(name="多余装备", slot=4))
        if case == "second_offer":
            trade.payload["shop_cards"].pop()
        push(b, trade)
        assert not b.resume_from_ocr(turn, view(b), deploy_upgrade=(1, 8) if case == "mixed" else None)


def test_confirmed_upgrade_hands_back_before_new_ocr_action(clock, demo, monkeypatch):
    o, device, cfg, b, _ = setup_live(demo, monkeypatch, 10)
    del b.resume_from_ocr
    b._clear_recovery()
    b.owner = b.pf.owner = o
    turn, _ = stalled(b)
    frames = [view(b)]
    calls = []

    def perform(self, actor, st, img, *args, **kwargs):
        assert not calls
        calls.append(st)
        push(b, full(4, "upgrade"))
        frames.append(view(b))
        return Step(money=5, upgrade={"level": 1, "money": 8, "waits": 0, "spent": True, "unchanged": 0})

    o.vision.read_state = Mock(side_effect=lambda *a, **kw: frames.pop(0))
    monkeypatch.setattr(AlphaArkTurn, "step", perform)
    with b.suspend_projection_for_ocr():
        result = o._run_rest_turn(object(), device, {**cfg, "max_actions_per_round": 2,
                                  "_packet_recovery_turn": turn, "_packet_recovery_locks": ("board",)})
    assert result["resumed_packet"] and not result["ready_clicked"] and len(calls) == 1
    assert not frames and b._recovery_turn is None and b.pf._unconfirmed_deploy is None
    o._submit_ready.assert_not_called()
    o._self_heal_alphaark_state.assert_not_called()


@pytest.mark.parametrize("kind", ["withdraw", "turn", "occupied", "moved", "wrong_operator", "lost_id",
                                  "no_name_check", "not_forced", "promo", "target_summon"])
def test_non_deployment_timeouts_never_arm_a_board_release(clock, kind):
    b = bridge_for_round()
    mc = prime(b)
    push(b, full(3))
    st, pf = b.pf.state, b.pf
    pf._receipt_context = None
    pf.trace.degraded_reason = "ack_timeout"
    pf._wait_for_ack_or_delta = Mock(return_value=False)
    if kind == "lost_id":
        st.bench_entity_ids.clear()
    if kind == "no_name_check":
        mc["click_inspect_uncertain"] = False
    if kind == "not_forced":
        mc["force_continue"] = False
    if kind == "promo":
        st.in_promo_pick = True
    if kind == "target_summon":
        st.summon_board_cells[(2, 0)] = "召唤物"
    r = PendingReceipt(st, "bench" if kind == "withdraw" else "layout", slot=3,
                       origin=(1, 1) if kind in ("withdraw", "turn") else None,
                       target=(1, 1) if kind in ("turn", "occupied") else (2, 0),
                       name="卡达" if kind in ("withdraw", "turn", "wrong_operator") else "遥")
    if kind == "moved":
        st.bench_entity_ids[3] = 121
    pf._wait_ack_with_retry(st.last_seq, "操作", None, retries=0,
                            pause_on_timeout=False, on_status=None, receipt=r)
    assert pf._unconfirmed_deploy is None


def test_no_second_return_after_another_deployment_failure_same_round(clock):
    b = bridge_for_round()
    turn, _ = stalled(b)
    with b.suspend_projection_for_ocr():
        push(b, full(4, "upgrade"))
        assert b.resume_from_ocr(turn, view(b))
    st = b.pf.state
    b.pf._unconfirmed_deploy = PendingReceipt(st, "layout", slot=3, target=(2, 0),
                                              facing="right", name="遥")
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "layout", "actions": []})
    with b.suspend_projection_for_ocr():
        push(b, full(5, "both"))
        assert not b.resume_from_ocr(turn, view(b))
    b.pf.project_to_controller.assert_called_once()
