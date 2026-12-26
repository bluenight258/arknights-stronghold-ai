"""R15 overflow coin and R5 communication device, reduced from two co-op matches."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.stronghold_proto import Roster, RosterChar, RosterItem, _single_removed_item
from test_recruit_refill import frame, verify, catalog
from test_ethan_recruit_gift import _r12
from agent.stronghold_proto import StrongholdBinaryDecoder
from test_packet_stand_ins import _frame, _start, POOL
from test_stronghold_proto import _build_306_payload
from agent.packet_capture import PacketEvent, StrongholdCatalogMapper
from agent.packet_receipts import PendingReceipt
from agent.packet_fast import PacketMatchState
from agent.alphaark_runtime import UNIFIED_METAV3_ROOT


def _coin_frames():
    dec = StrongholdBinaryDecoder()
    dec.feed_frame(_start(POOL))
    dec.mode_id = "mode_multi_abyss"
    mapper = StrongholdCatalogMapper(alphaark_data_dir=UNIFIED_METAV3_ROOT / "data")
    for seq in (1, 2):
        present = seq == 1
        items = [(777, 361), (1102, 399), (1344, 361), (1541, 324), (1660, 361)]
        layout = [(101, 2, 5, 1, 0), (1541, -1, -1, 0, 1), (1102, -1, -2, 0, 1),
                  (1660, 0, 0, 0, 1), (777, -1, -4, 0, 1)]
        if present:
            items.append((1661, 331))
            layout.append((1661, -1, -3, 0, 1))
        frame = _frame(306, _build_306_payload(
            seat=1, hp=10, round_num=15, level=6, gold=6 if present else 7, price=0,
            offers=[(0, 2, 220, 0)], chars=[(101, 220, [])], items=items, units=layout,
            bond_ids=dec.catalog.bond_identifiers, bond_overrides={10: (True, 5, 2)}))
        (kind, raw, ts), = dec.feed_frame(frame)
        yield PacketEvent(seq=seq, ts=ts, kind=kind, payload=mapper.normalize_payload(kind, raw))


@pytest.mark.parametrize("fault", [
    "none", "wrong_seat", "wrong_round", "changed_shop", "other_item", "no_cash", "excess_cash",
    "no_evidence", "not_inventory", "not_free", "partial", "unknown", "wrong_target", "missing_id",
    "same_id", "swapped", "duplicate", "another_slot", "rejected", "no_full_bag", "non_coin",
    "duplicate_raw", "battle", "new_bench", "unknown_action", "wrong_id", "invalid_id", "spectating",
])
def test_full_bag_refill_needs_one_consumed_coin_and_only_one_added_gold(fault):
    before, after = _coin_frames()
    assert "removed_unbound_item_id" not in before.payload
    assert after.payload["removed_unbound_item_id"] == 1661
    p = after.payload
    bag = p["equip_bag"]
    changes = {
        "wrong_seat": dict(seat=3), "wrong_round": dict(round_num=16), "changed_shop": dict(shop_cards=[]),
        "no_cash": dict(money=6), "excess_cash": dict(money=8), "no_evidence": dict(removed_unbound_item_id=None),
        "not_inventory": dict(inventory_observed=False), "not_free": dict(is_ready=True),
        "partial": dict(incremental=True), "unknown": dict(unknown_ids=[1]), "battle": dict(is_battle=True),
        "new_bench": dict(bench=[dict(slot=7, name="拜松", entity_id=890)]),
        "unknown_action": dict(source_msg=327), "wrong_id": dict(removed_unbound_item_id=1541),
        "invalid_id": dict(removed_unbound_item_id=True), "spectating": dict(is_spectating=True),
    }
    p.update(changes.get(fault, {}))
    if fault == "other_item":
        bag[0]["name"] = "随身身份牌"
    elif fault == "missing_id":
        del bag[1]["entity_id"]
    elif fault == "same_id":
        bag[1]["entity_id"] = 1661
    elif fault == "swapped":
        bag[0]["entity_id"], bag[4]["entity_id"] = bag[4]["entity_id"], bag[0]["entity_id"]
    elif fault == "duplicate":
        bag[1]["entity_id"] = bag[2]["entity_id"]
    elif fault == "another_slot":
        bag[0]["entity_id"] = 1988
    elif fault == "no_full_bag":
        before.payload["equip_bag"].pop()
        bag.pop()
    elif fault == "non_coin":
        before.payload["equip_bag"][1]["name"] = "瓶装烈性反应"
    elif fault == "duplicate_raw":
        bag.append(dict(bag[0]))
    state = PacketMatchState()
    state.apply_event(before)
    target = (2, 3) if fault != "wrong_target" else (3, 3)
    pending = PendingReceipt.for_equip(state, 1, target, None)
    pending.rejected = fault == "rejected"
    state.apply_event(after)
    assert pending.matches(after, state) is (fault == "none")


def test_item_identity_evidence_is_ephemeral():
    before, _ = _coin_frames()
    state = PacketMatchState()
    state.apply_event(before)
    assert state.equip_entity_ids[1] == 1661
    state._apply_equip_list([dict(slot=1, name="盟约之币")], incremental=True)
    assert 1 not in state.equip_entity_ids and len(state.equip_entity_ids) == 4
    state._apply_equip_list([dict(slot=0, occupied=False)], incremental=True)
    assert 0 not in state.equip_entity_ids
    state.reset_for_new_match()
    assert not state.equip_entity_ids


def test_single_removed_item_requires_same_characters_and_no_other_items_changed():
    a, b = RosterItem(11, 331), RosterItem(12, 361)
    before = Roster((RosterChar(1, 220), RosterChar(2, 162)), (a, b), 0, 30)
    after = replace(before, chars=before.chars[::-1], items=(b,))
    assert _single_removed_item(before, after) == a.entity_id
    for wrong in (before, None, replace(after, unknown_item_ids=(1,)), replace(after, unknown_char_ids=(2,)),
                  replace(after, chars=(RosterChar(3, 220), *after.chars[1:])),
                  replace(after, items=(RosterItem(12, 310),)), replace(after, items=())):
        assert _single_removed_item(before, wrong) is None
    bound = (RosterChar(2, 162, (11,)),)
    assert _single_removed_item(replace(before, chars=bound), replace(after, chars=bound)) is None
    assert _single_removed_item(replace(before, items=(b, b)), after) is None


@pytest.mark.parametrize("gift,ok", [
    ("精准狙击镜", True), ("灵巧涡轮手套", True), ("随身身份牌", True), ("萨尔贡浓茶", False), ("维式重锤", False),
])
def test_greyy_random_gift_is_verified_for_communicator_and_ethan(gift, ok):
    pre, post = frame(), frame(after=True)
    pre["level"] = post["level"] = 2
    post["bench"][-1]["name"] = "承曦格雷伊"
    post["equip_bag"][-1]["name"] = gift
    assert verify(pre, post) is ok
    post["equip_bag"][-1]["elite"] = True
    assert not verify(pre, post)
    before, after = _r12()
    after.payload["bench"][0]["name"] = "承曦格雷伊"
    after.payload["equip_bag"][0]["name"] = gift
    state = PacketMatchState()
    state.apply_event(before)
    receipt = PendingReceipt(state, "sell", slot=4)
    state.apply_event(after)
    assert receipt.matches(after, state) is ok


@pytest.mark.parametrize("gift,ok", [
    ("维式重锤", True), ("灼燃维式重锤", True), ("电流维式重锤", True),
    ("终极维式重锤", False), ("灵巧涡轮手套", False),
])
def test_normal_katharine_recruit_does_not_accept_elite_or_unrelated_rewards(gift, ok):
    brain = catalog()
    brain.env.catalog.operators["维多利亚干员"] = SimpleNamespace(tier=2, all_covenants=("维多利亚",))
    brain.env.catalog.operators["凯瑟琳"] = SimpleNamespace(tier=3, all_covenants=("维多利亚", "远见"))
    pre, post = frame(), frame(after=True)
    pre["units"][0]["name"] = post["units"][0]["name"] = "维多利亚干员"
    post["bench"][-1]["name"] = "凯瑟琳"
    post["equip_bag"][-1]["name"] = gift
    assert verify(pre, post, brain=brain) is ok
