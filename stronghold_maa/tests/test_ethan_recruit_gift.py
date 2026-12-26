"""M25 R12 - the sale returned Kjera and her gift on the same frame."""
from copy import deepcopy

import pytest

from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_ethan_promotion_receipt import _unit
from test_packet_ocr_review import sync


def _r12():
    rows = [_unit(4, "伊桑", 955), _unit(5, "阿米娅", 486)]
    bag = [dict(slot=4, name="盟约之币", elite=False, entity_id=1100)]
    base = dict(my_seat=4, seat=4, mode_id="mode_multi_abyss", source_msg=306,
                round_num=12, level=5, is_rest_phase=True, is_decision_phase=False,
                inventory_observed=True, roster_known=True, is_ready=False, is_battle=False,
                frozen=False, in_promo_pick=False, units=[], shop_cards=[])
    before = sync(824, **base, money=11, bench=rows, equip_bag=bag)
    after = sync(825, **deepcopy(base), money=12, bench=[_unit(4, "耶拉", 1107), deepcopy(rows[1])],
                 equip_bag=[dict(slot=3, name="谢拉格不融冰", elite=False, entity_id=1108), *deepcopy(bag)])
    return before, after


@pytest.mark.parametrize("fault", ["none", "wrong_gift", "extra_gift", "other_slot", "duplicate",
                                   "missing_uid", "wrong_sale", "wrong_recruit", "stale", "wrong_seat",
                                   "not_full", "wrong_money", "changed_shop", "elite", "changed_old_item"])
def test_sell_refill_with_a_single_matching_acquisition_gift(fault):
    before, after = _r12()
    p = after.payload
    gift = p["equip_bag"][0]
    if fault == "wrong_sale":
        before.payload["bench"][0]["name"] = "卡达"
    elif fault == "extra_gift":
        p["equip_bag"].append(dict(gift, slot=1, entity_id=1256))
    elif fault == "wrong_gift":
        gift["name"] = "盾牌"
    elif fault == "other_slot":
        p["bench"][1]["entity_id"] = 778
    elif fault == "duplicate":
        gift["entity_id"] = 1107
    elif fault == "missing_uid":
        del gift["entity_id"]
    elif fault == "wrong_recruit":
        p["bench"][0]["name"] = "卡达"
    elif fault == "stale":
        p["bench"][0]["entity_id"] = 955
    elif fault == "wrong_seat":
        p["seat"] = 3
    elif fault == "not_full":
        p["inventory_observed"] = False
    elif fault == "wrong_money":
        p["money"] = 11
    elif fault == "changed_shop":
        p["shop_cards"] = [dict(slot=3, name="卡达", kind="operator", price=2)]
    elif fault == "elite":
        gift["elite"] = True
    elif fault == "changed_old_item":
        p["equip_bag"][1]["name"] = "盾牌"
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=4)
    state.apply_event(after)
    assert pending.matches(after, state) is (fault == "none")
