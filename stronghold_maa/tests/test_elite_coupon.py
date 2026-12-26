"""Elite coupon six-pick-two. No device or network, no captures required."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent import classic_shop
from agent.alphaark_runtime import AlphaArkError
from agent.main import _AutoInputStopped, _CardChangedBeforeTouch, _ShopPurchase
from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState, PendingReceipt
from agent.stronghold_proto import Offer, StrongholdBinaryDecoder, is_coupon_offer
from agent.vision import ShopSlotReading
from test_alphaark_live import demo, game, screen


NAMES = ("可靠怀表", "谢拉格不融冰", "灵巧涡轮手套", "伪装服", "叙拉古正装", "寻呼模块")


def gear_rows(hole=None):
    return [dict(slot=i, name=n, kind="equipment", price=0, bought=False)
            for i, n in enumerate(NAMES) if i != hole]


def offer_event(seq, cards, bag):
    # Previous releases labelled the shelf as non-promo in saved packet streams.
    return PacketEvent(seq=seq, ts=float(seq), kind="round_sync" if seq == 1 else "action_ack",
                       payload=dict(source_msg=306 if seq == 1 else 354, my_seat=2, seat=2,
                                    round_num=10, is_rest_phase=True, in_promo_pick=False,
                                    shop_capacity=6, money=7, shop_cards=cards, equip_bag=bag,
                                    replace_shop=True, action="buy", roster_known=True))


@pytest.mark.parametrize("hole", [None, *range(6)])
def test_elite_coupon_preserves_real_protocol_positions(hole):
    decoder = StrongholdBinaryDecoder(catalog=SimpleNamespace(
        is_item=lambda _: True, chess_tier=lambda _: 4))
    decoder._resolve_item = lambda key: (NAMES[key], False)
    offers = [Offer(5-i, 0, i, 0) for i in reversed(range(6)) if i != hole]
    cards, promo, frozen = decoder._build_shop_cards(offers)
    assert promo and not frozen and decoder.last_in_promo_pick
    assert [(c["slot"], c["name"]) for c in cards] == [
        (c["slot"], c["name"]) for c in gear_rows(hole)]
    assert not decoder._build_shop_cards(offers[:4])[1]
    assert decoder._build_shop_cards(offers[:3])[1]  # normal coupon


@pytest.mark.parametrize("change", [
    dict(name=""), dict(slot=0), dict(slot=6), dict(slot=True), dict(kind="operator"),
    dict(locked=True), dict(bought=True), dict(uncertain=True), dict(price=1),
    dict(price=None), dict(price=False), dict(price="0"),
])
def test_coupon_never_promotes_paid_mixed_or_damaged_shelves(change):
    cards = gear_rows()
    cards[2].update(change)
    assert not is_coupon_offer(cards)
    s = PacketMatchState()
    s.apply_event(offer_event(1, cards, []))
    assert not s.in_promo_pick


@pytest.mark.parametrize("first", range(6))
def test_pick_twice_only_with_a_new_shelf_and_a_receipt(first):
    s = PacketMatchState()
    start = offer_event(1, gear_rows(), [])
    s.apply_event(start)
    assert s.in_promo_pick and s.to_live_screen_state().in_promo_pick
    # Both live AlphaArk and ONNX dispatch a buy ticket with only the physical slot.
    one = PendingReceipt(s, "buy", slot=first)
    assert not one.matches(start, s)
    bag = [dict(slot=4, name=NAMES[first], entity_id=21, occupied=True)]
    next_offer = offer_event(2, gear_rows(first), bag)
    s.apply_event(next_offer)
    assert one.matches(next_offer, s) and s.in_promo_pick
    assert set(s.shop_cards) == set(range(6)) - {first}
    second = (first + 1) % 6
    two = PendingReceipt(s, "buy", slot=second)
    assert not two.matches(next_offer, s)
    paid = [dict(slot=second, name="拜松", kind="operator", price=2)]
    back = offer_event(3, paid, bag + [dict(slot=3, name=NAMES[second], entity_id=22, occupied=True)])
    s.apply_event(back)
    assert two.matches(back, s) and not s.in_promo_pick and s.money == 7


@pytest.mark.parametrize("hole", [None, *range(6)])
def test_zero_tags_need_five_or_six_physical_equipment_slots(hole):
    pitch = classic_shop.TAG_PITCH
    strip = np.zeros((66, 7 * pitch, 3), np.uint8)
    slots = {i for i in range(6) if i != hole}
    for i in slots:
        cv2.ellipse(strip, ((i+1)*pitch+pitch//2, 33), (14, 16), 0, 0, 360, (245, 245, 0), 4)
    assert classic_shop.coupon_slots(strip) == slots
    assert not classic_shop.free_pick(strip)
    i = min(slots)
    strip[17:50, (i+1)*pitch:(i+2)*pitch] = 245
    assert not classic_shop.coupon_slots(strip)


@pytest.mark.parametrize("hole", [None, *range(6)])
def test_coupon_rank_backmaps_even_with_a_full_bench(demo, hole):
    owner, brain, runner, st, _ = demo
    brain.gear = set(brain.gear) | set(NAMES)
    st.in_promo_pick = st.hand_full = True
    st.level, st.money, st.shop_capacity = 4, 7, 6
    st.shop_cards = {x["slot"]: ShopSlotReading(**x) for x in gear_rows(hole)}
    brain.sync_live_state(st)
    seat = brain.observe(owner, st)
    valid = list(st.shop_cards)
    assert seat.slots == dict(enumerate(valid))
    assert seat.state["width"] == len(valid)
    for idx, slot in seat.slots.items():
        runner.rows = [dict(kind="offer", idx=idx)]
        choice = brain.decide(seat, st)
        assert choice.slot == slot and choice.kind == "offer" and NAMES[slot] in choice.label
    assert brain.promo_bench_sale(seat, st, locked=(), blocked=()) is None
    st.in_promo_pick = False
    brain.sync_live_state(st)
    with pytest.raises(AlphaArkError, match="多个装备列"):
        brain.observe(owner, st)


@pytest.mark.parametrize("slot", range(6))
def test_ocr_coupon_confirmation_can_hide_only_the_chosen_name(slot):
    st = screen(in_promo_pick=True, free_equipment_slots=frozenset(range(6)),
                shop_cards={x["slot"]: ShopSlotReading(**x) for x in gear_rows()})
    fresh = deepcopy(st)
    v = SimpleNamespace(same_frame_ocr=lambda *a: nullcontext(), read_state=lambda *a, **kw: fresh)
    job = SimpleNamespace(vision=v, state=st, price=0, card=st.shop_cards[slot], k=1.0,
                          context=None, _check_shopping=Mock(), label="coupon")
    check = _ShopPurchase._verify_ocr_reward
    check(job, None, confirming=False)
    del fresh.shop_cards[slot]
    check(job, None, confirming=True)
    with pytest.raises(_CardChangedBeforeTouch):
        check(job, None, confirming=False)
    fresh.shop_cards[(slot + 1) % 6].name = "维式重锤"
    with pytest.raises(_AutoInputStopped):
        check(job, None, confirming=True)
    fresh = deepcopy(st)
    fresh.free_equipment_slots -= {slot}
    with pytest.raises(_AutoInputStopped):
        check(job, None, confirming=True)


def test_coupon_update_without_personal_receipt_cannot_confirm_purchase():
    st = PacketMatchState()
    st.apply_event(offer_event(1, gear_rows(), []))
    pending = PendingReceipt(st, "offer", slot=0, name=NAMES[0])
    gone = PacketEvent(seq=2, ts=2., kind="round_sync",
                       payload={**offer_event(2, [], []).payload, "source_msg": 306})
    st.apply_event(gone)
    assert not pending.matches(gone, st)


@pytest.mark.parametrize("missing", [None, 0, 3, 5])
def test_closure_zero_tags_keep_their_positions(game, missing):
    ctrl, _, _ = game
    v = ctrl.vision
    img = np.zeros((720, 1280, 3), np.uint8)
    expected = set(range(6)) - {missing}
    for slot in expected:
        rect = v.geo.shop_card_rect(slot, 1280, 720, 1., theme="closure")
        x, y = round(rect.x + rect.w * .75), round(rect.y + rect.h * .06)
        cv2.ellipse(img, (x, y), (6, 8), 0, 0, 360, (245, 245, 0), 1)
    assert v._closure_free_slots(img, 1.) == expected
