"""Synthetic personal frames for co-op promotion and departure receipts."""
import pytest

from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt


def unit(name, uid, *, elite=False, worn=(), summon=False, **pos):
    return dict(name=name + ("·召唤物" if summon else ""), entity_id=uid, elite=elite,
                is_summon=summon, occupied=True, equips=list(worn),
                equip_items=[dict(name=n, elite=False) for n in worn], **pos)


def gear(name, uid=80, elite=True):
    return dict(name=name, entity_id=uid, slot=1, kind="equipment", elite=elite, occupied=True)


def frames(name, old, new, *, board=(), after=(), bag=(), sell=False):
    base = dict(my_seat=2, seat=2, mode_id="mode_multi_abyss", source_msg=306,
                round_num=7, level=4, is_rest_phase=True, is_decision_phase=False,
                inventory_observed=True, roster_known=True, is_ready=False, is_battle=False,
                frozen=False, incremental=False, in_promo_pick=False, money=3,
                shop_cards=[dict(slot=5, name=name, kind="operator", price=3, bought=False)])
    first = PacketEvent(1, 1., "round_sync", dict(base, units=list(board), bench=old, equip_bag=[]))
    p = dict(base, units=list(after), bench=new, equip_bag=list(bag), money=4)
    if sell:
        return first, PacketEvent(2, 2., "round_sync", p)
    offers = [dict(slot=i, kind="operator", name=n, price=0, bought=False)
              for i, n in enumerate(("真理", "地灵", "铃兰"), 3)]
    p.update(source_msg=354, action="buy", ack_seq=2, replace_shop=True, money=0,
             in_promo_pick=True, shop_cards=offers)
    return first, PacketEvent(2, 2., "action_ack", p)


def check(first, event, expected=True):
    st = PacketMatchState()
    st.apply_event(first)
    if event.kind == "round_sync":
        r = PendingReceipt(st, "sell", origin=(2, 2), name="伊桑")
    else:
        r = PendingReceipt(st, "buy", slot=5, name=first.payload["shop_cards"][0]["name"])
    st.apply_event(event)
    assert r.matches(event, st) is expected


@pytest.mark.parametrize("name,updates,ok", [
    ("星极", {}, True), ("陨星", {}, False), ("星极", {"duplicate_ack": True}, False),
    ("星极", {"ack_seq": 0}, False), ("星极", {"money": 1}, False),
    ("星极", {"incremental": True}, False), ("星极", {"seat": 3}, False),
])
def test_two_copy_merge(name, updates, ok):
    start, end = frames(name, [unit(name, 1, slot=9)], [unit(name, 2, slot=9, elite=True)])
    end.payload.update(updates)
    check(start, end, ok)


@pytest.mark.parametrize("name,gift,ok", [
    ("车尔尼", gear("莱塔尼亚小鼓"), True), ("卡涅利安", gear("迅捷作战粮"), True),
    ("车尔尼", gear("迅捷作战粮"), False), ("车尔尼", gear("莱塔尼亚小鼓", elite=False), False),
    ("车尔尼", gear("莱塔尼亚小鼓", uid=1), False),
])
def test_acquisition_gear(name, gift, ok):
    first, end = frames(name, [unit(name, 1, slot=0), unit(name, 2, slot=5)],
                        [unit(name, 3, slot=5, elite=True)], bag=[gift])
    check(first, end, ok)


@pytest.mark.parametrize("gift,ok", [
    (gear("迅捷作战粮"), True), (gear("迅捷作战粮", elite=False), False),
    (gear("莱塔尼亚小鼓"), False), (gear("迅捷作战粮", uid=1), False),
])
def test_deployed_ethan_recruit_combines_worn_gift(gift, ok):
    board = [unit("伊桑", 1, col=2, row=2), unit("卡达", 2, col=1, row=1, worn=["迅捷作战粮"])]
    first, end = frames("铃兰", [], [unit("卡涅利安", 3, slot=4)], board=board,
                        after=[unit("卡达", 2, col=1, row=1)], bag=[gift], sell=True)
    check(first, end, ok)


@pytest.mark.parametrize("owner,summon,uid,ok", [
    ("鸿雪", True, 4, True), ("渡桥", True, 4, False),
    ("鸿雪", False, 4, False), ("鸿雪", True, 1, False),
])
def test_unchanged_reserve_token(owner, summon, uid, ok):
    board = [unit("鸿雪", 3, col=2, row=2)]
    token = unit(owner, 3, slot=7, summon=summon)
    first, end = frames("陨星", [unit("陨星", 1, slot=0), unit("陨星", 2, slot=5), token],
                        [unit("陨星", uid, slot=6, elite=True), token], board=board, after=board)
    check(first, end, ok)


@pytest.mark.parametrize("token,ok", [
    (unit("渡桥", 12, col=3, row=2, summon=True), True),
    (unit("渡桥", 99, col=3, row=2, summon=True), False),
    (unit("渡桥", 11, col=3, row=2, summon=True), False),
    (unit("鸿雪", 12, col=3, row=2, summon=True), False),
    (unit("渡桥", 12, col=3, row=2, summon=True, owner_entity_id=99), False),
])
def test_both_consumed_owners_retire_their_tokens(token, ok):
    board = [unit("渡桥", 11, col=1, row=1), unit("渡桥", 12, col=2, row=2), token]
    first, end = frames("渡桥", [unit("渡桥", 11, slot=7, summon=True)], [], board=board,
                        after=[unit("渡桥", 15, col=1, row=1, elite=True)])
    check(first, end, ok)
    if ok:
        first.payload["bench"][0]["owner_entity_id"] = 99
        check(first, end, False)
