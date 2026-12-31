"""Synthetic co-op inventories. No replay files, model files or input controller."""
from copy import deepcopy

import pytest

from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt


def _unit(name, uid, *, items=(), elite=False, **position):
    return dict(name=name, entity_id=uid, elite=elite, occupied=True, is_summon=False,
                equips=[n for n, _ in items], equip_items=[dict(name=n, elite=e) for n, e in items],
                **position)


def _equipment(slot, uid, name, elite=False):
    return dict(slot=slot, entity_id=uid, name=name, kind="equipment", elite=elite, occupied=True)


def _case(name):
    sale = name == "霍尔海雅"
    greyy = name == "承曦格雷伊"
    gloves = "灵巧涡轮手套"
    inventory = [_equipment(4, 50, "博士投影")]
    base = dict(seat=2, my_seat=2, level=4, round_num=7, mode_id="mode_multi_abyss",
                is_rest_phase=True, is_ready=False, is_battle=False, roster_known=True,
                inventory_observed=True, frozen=False)
    items = [(gloves, True), ("变形同构体", False)] if sale else []
    wearer = _unit("灰喉", 11, col=0, row=0, items=[(gloves, False)] if greyy else [])
    copies = _unit(name, 12, col=1, row=1, items=items)
    units = [wearer, copies]
    if sale:
        units.append(_unit("伊桑", 14, col=2, row=1))
    shop = [dict(slot=2, name=name, kind="operator", price=2, bought=False)]
    start = dict(base, money=5, units=units, bench=[_unit(name, 13, slot=1)], equip_bag=inventory,
                 in_promo_pick=False, shop_cards=shop, source_msg=306)
    state = PacketMatchState()
    state.apply_event(PacketEvent(1, 1.0, "round_sync", start))
    if sale:
        r = PendingReceipt(state, "sell", origin=(2, 1), name="伊桑")
        gifts = [_equipment(1, 40, gloves, True), _equipment(2, 41, "变形同构体")]
    elif greyy:
        r = PendingReceipt(state, "buy", slot=2, name=name)
        gifts = [_equipment(1, 40, gloves, True), _equipment(2, 41, "随身身份牌")]
    else:
        r = PendingReceipt(state, "buy", slot=2, name=name)
        gifts = [_equipment(1, 40, "加速维式重锤")]
    offers = [dict(name=n, kind="operator", slot=i, bought=False, price=0)
              for i, n in enumerate(("真理", "地灵", "铃兰"), 3)]
    fields = dict(base, units=[_unit("灰喉", 11, col=0, row=0), _unit(name, 15, col=1, row=1, elite=True)],
                  bench=[], equip_bag=deepcopy(inventory) + gifts, shop_cards=offers, in_promo_pick=True,
                  money=6 if sale else 3, source_msg=306 if sale else 354)
    if not sale:
        fields.update(action="buy", incremental=False, replace_shop=True, ack_seq=2)
    return state, r, PacketEvent(2, 2.0, "round_sync" if sale else "action_ack", fields)


@pytest.mark.parametrize("name", ["凯瑟琳", "承曦格雷伊", "霍尔海雅"])
@pytest.mark.parametrize("case", [
    "valid", "amount", "foreign", "round", "unknown", "duplicate", "worn", "extra",
    "missing", "wrong_item", "wrong_grade", "old_id", "colliding_id", "old_bag", "paid_page",
    "other_operator", "changed_facing", "replaced_wearer",
])
def test_equipment_is_fully_accounted_for_during_promotion(name, case):
    s, receipt, event = _case(name)
    p = event.payload
    bag, units = p["equip_bag"], p["units"]
    if case == "amount":
        p["money"] += 1
    elif case == "foreign":
        p["seat"] = 3
    elif case == "round":
        p["round_num"] += 1
    elif case == "unknown":
        p["unknown_ids"] = [100]
    elif case == "duplicate":
        p["duplicate_ack"] = True
    elif case == "worn":
        units[1].update(equips=["变形同构体"], equip_items=[dict(name="变形同构体", elite=False)])
    elif case == "extra":
        bag.append(_equipment(0, 44, "维式重锤"))
    elif case == "missing":
        bag.pop()
    elif case == "wrong_item":
        bag[1]["name"] = "盟约之币"
    elif case == "wrong_grade":
        bag[1]["elite"] = not bag[1]["elite"]
    elif case == "old_id":
        bag[1]["entity_id"] = 13
    elif case == "colliding_id":
        bag[1]["entity_id"] = 15
    elif case == "old_bag":
        bag[0]["entity_id"] += 1
    elif case == "paid_page":
        p["shop_cards"][0]["price"] = 1
    elif case == "other_operator":
        units[0]["name"] = "真理"
    elif case == "changed_facing":
        units[0]["facing"] = "down"
    elif case == "replaced_wearer":
        units[0]["entity_id"] = 77
    s.apply_event(event)
    assert receipt.matches(event, s) is (case == "valid")
