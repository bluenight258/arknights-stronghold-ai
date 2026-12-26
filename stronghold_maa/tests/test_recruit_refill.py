"""Personal 306 consumable receipts, reduced from R5 & R6 in a cooperative match."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.packet_capture import PacketEvent, StrongholdCatalogMapper
from agent.packet_fast import PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt


def catalog():
    return Obj(env=Obj(catalog=Obj(operators={
        "云迹": Obj(tier=2, all_covenants=("灵巧", "奇迹")),
        "奥尔佳": Obj(tier=3, all_covenants=("乌萨斯", "灵巧")),
        "耶拉": Obj(tier=3, all_covenants=("谢拉格", "奇迹")),
        "承曦格雷伊": Obj(tier=2, all_covenants=("精准", "灵巧")),
    })))


def frame(*, after=False, bench=False):
    target = dict(name="云迹", elite=False, equips=[], equip_items=[], is_summon=False, entity_id=47)
    rows = [dict(slot=2, occupied=True, name="烈夏", entity_id=17)]
    if bench:
        rows.append(dict(target, slot=6, occupied=True))
    if after:
        rows.append(dict(slot=9, occupied=True, name="奥尔佳", entity_id=322,
                         elite=False, is_summon=False, equips=[], equip_items=[]))
    return dict(round_num=5, source_msg=306 if after else 354, seat=4, my_seat=4, hp=39, money=0,
                level=3, mode_id="mode_multi_abyss", is_rest_phase=True, in_promo_pick=False,
                is_battle=False, is_ready=False, roster_known=True, inventory_observed=True,
                is_question_round=False, is_decision_phase=False, frozen=False,
                units=[] if bench else [dict(target, col=5, row=3, facing="left")], bench=rows,
                shop_cards=[dict(slot=2, name="哈洛德", kind="operator", price=3, bought=False)],
                equip_bag=[dict(slot=1, occupied=True, name="维式重锤", elite=False),
                           dict(slot=4, name="乌萨斯呼吸器" if after else "简易通讯机",
                                occupied=True, kind="equipment", elite=False, entity_id=323 if after else 320)])


def event(raw, seq=2, kind="round_sync", mapper=None):
    payload = mapper.normalize_payload(kind, raw) if mapper else raw
    return PacketEvent(seq=seq, ts=float(seq), kind=kind, payload=payload)


def verify(before, after, *, recipient=(5, 3), brain=None, rejected=False, kind="round_sync"):
    state = PacketMatchState()
    state.apply_event(event(dict(before, action="buy"), 1, "action_ack"))
    receipt = PendingReceipt.for_equip(state, 4, recipient, brain if brain is not None else catalog())
    receipt.rejected = rejected
    reply = event(after, kind=kind)
    state.apply_event(reply)
    return receipt.matches(reply, state)


@pytest.mark.parametrize("bench", [False, True])
def test_communicator_consumed_and_reward_replaces_it_in_one_poll(bench):
    mapper = StrongholdCatalogMapper()
    source = Mock()
    source.status.return_value = Obj(state="running")
    brain = catalog()
    brain.record = Mock()
    pf = PacketFastController(source, owner=Obj(geo=Mock()), brain=brain, actor=Mock())
    pf.state.apply_event(event(dict(frame(bench=bench), action="buy"), 1, "action_ack", mapper))
    choice = Obj(kind="equip", raw={"item": 320, "target": 47}, slot=4)
    seat = Obj(pieces={320: {"slot": 4}, 47: {"slot": 6} if bench else {"cell": (5, 3)}})
    ok, receipt = pf._execute_alphaark_choice(choice, Obj(width=1280, height=720, shop_expanded=False),
                                             seat, dry_run=False)
    assert ok and receipt
    reply = event(frame(after=True, bench=bench), mapper=mapper)
    source.poll_events.side_effect = [[reply]]
    retry = Mock(side_effect=AssertionError("the next drag would consume the gift"))
    assert pf._wait_ack_with_retry(1, "equip", retry, retries=1, is_equip_action=True,
                                   pause_on_timeout=True, on_status=None, receipt=receipt) == (True, False)
    pf._record_alphaark_receipt(choice, receipt)
    assert pf.state.bench_units[9]["name"] == "奥尔佳" and pf.state.bench_entity_ids[9] == 322
    assert pf.state.equip_bag[4]["name"] == "乌萨斯呼吸器"
    assert len(pf.actor.method_calls) == 1 and not receipt.can_retry(pf.state)
    assert pf.trace.ack_timeouts == 0
    source.poll_events.assert_called_once()
    brain.record.assert_called_once_with("equip")
    retry.assert_not_called()


@pytest.mark.parametrize("change", [
    {"seat": 3}, {"my_seat": 3}, {"my_seat": None}, {"source_msg": 354}, {"round_num": 6},
    {"inventory_observed": False}, {"roster_known": False}, {"incremental": True}, {"money": 1},
    {"level": 4}, {"free_refreshes": 1}, {"frozen": True}, {"in_promo_pick": True}, {"is_ready": True},
    {"is_battle": True}, {"is_rest_phase": False}, {"is_question_round": True}, {"is_decision_phase": True},
    {"units": []}, {"shop_cards": []}, {"ok": False}, {"success": False}, {"error": "failed"},
])
def test_changed_or_incomplete_frame_does_not_authorize_refill(change):
    assert not verify(frame(), dict(frame(after=True), **change))


@pytest.mark.parametrize("key", ["units", "bench", "equip_bag", "shop_cards"])
def test_missing_or_duplicated_row_does_not_authorize_refill(key):
    p = frame(after=True)
    p[key].append(p[key][-1].copy())
    assert not verify(frame(), p)
    del p[key]
    assert not verify(frame(), p)


@pytest.mark.parametrize("change", [
    {"elite": True}, {"is_summon": True}, {"entity_id": 17}, {"entity_id": None}, {"entity_id": 0},
    {"equips": ["维式重锤"]}, {"name": "未知"}, {"slot": 2}, {"occupied": False},
])
def test_need_one_new_ordinary_recruit_with_fresh_identity(change):
    p = frame(after=True)
    p["bench"][-1].update(change)
    assert not verify(frame(), p)


def test_must_match_first_bond_level_and_actual_on_acquire_gift():
    pre, post = frame(), frame(after=True)
    assert verify(pre, post)
    assert not verify(pre, post, recipient=(6, 3))
    assert not verify(pre, post, brain=Obj())
    assert not verify(pre, post, rejected=True)
    assert not verify(pre, post, kind="bench_sync")
    assert not verify(dict(pre, level=2), dict(post, level=2))
    assert not verify(dict(pre, mode_id="mode_single"), post)
    post["bench"][-1]["name"] = "耶拉"
    post["equip_bag"][-1]["name"] = "谢拉格不融冰"
    assert not verify(pre, post)  # target's second bond only
    post["bench"][-1]["name"] = "承曦格雷伊"
    assert not verify(pre, post)
    post["equip_bag"][-1]["name"] = "精准狙击镜"
    assert verify(pre, post)
    post["equip_bag"][-1]["elite"] = True
    assert not verify(pre, post)


def test_no_merge_sale_or_other_inventory_changes_and_normal_removal_still_works():
    pre, post = frame(), frame(after=True)
    pre["equip_bag"][-1]["elite"] = True
    assert not verify(pre, post)
    pre["equip_bag"][-1].update(elite=False, name="寻呼模块")
    assert not verify(pre, post)
    post["bench"][0]["entity_id"] = 33
    assert not verify(frame(), post)
    post = frame(after=True)
    post["equip_bag"][0]["name"] = "盟约之币"
    assert not verify(frame(), post)
    post = frame(after=True)
    post["bench"].append(dict(slot=8, occupied=True, name="烈夏", entity_id=333))
    assert not verify(frame(), post)
    post = frame(after=True)
    post["equip_bag"].pop()
    assert verify(frame(), post)


def test_sell_equip_never_claims_a_recruitment_and_unknown_target_does_not_grant_one():
    state = PacketMatchState()
    state.apply_event(event(dict(frame(), action="buy"), 1, "action_ack"))
    sale = PendingReceipt(state, "sell_equip", slot=4)
    no_target = PendingReceipt(state, "equip", slot=4)
    wrong_target = PendingReceipt.for_equip(state, 4, 2, catalog())
    reply = event(frame(after=True))
    state.apply_event(reply)
    for receipt in (sale, no_target, wrong_target):
        assert not receipt.matches(reply, state)
        assert not receipt.can_retry(state)
