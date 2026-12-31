"""同席两份合成 306，覆盖满袋时消耗身份牌和转移同名装备。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.packet_capture import PacketEvent, StrongholdCatalogMapper
from agent.packet_fast import PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt
from agent.packet_wait import ReceiptWait
from agent.stronghold_proto import ProtoFrame, Roster, RosterChar, RosterItem, StrongholdBinaryDecoder
from agent.vision import StrongholdVision
from test_recruit_refill import catalog
from test_stronghold_proto import _build_306_payload


BADGE, SCOPE = 349, 368  # 普通随身身份牌、精锐精准狙击镜
TARGET = (2, 3)
VISION = StrongholdVision(None, Path(__file__).resolve().parents[2] / "stronghold_rl_ai" / "data")


def _frames(item, *, bench=False, missing_bonds=False):
    decoder = StrongholdBinaryDecoder()
    decoder.mode_id = "mode_multi_abyss"
    mapper = StrongholdCatalogMapper()
    for seq in (1, 2):
        used = seq == 2
        # 第 2 格为 15 号物品，16 号普通精准狙击镜在袋外等候补位。
        layout = [(1, -1, 0, 0, 0) if bench else (1, 2, 5, 1, 0),
                  (11, -1, -4, 0, 1), (12, -1, -3, 0, 1), (13, -1, -1, 0, 1), (14, 0, 0, 0, 1)]
        items = [(11, 361), (12, 312), (13, 324), (14, 387), (16, 329), (17, 361)]
        if not used:
            layout.append((15, -1, -2, 0, 1))
        if not used or item == SCOPE:
            items.append((15, item))
        worn = [17, 15] if used and item == SCOPE else [17]
        layers = 8 if used and item == BADGE else 5
        data = _build_306_payload(
            seat=1, hp=20, round_num=8, level=4, gold=7, price=0, offers=[(0, 2, 154, 0)],
            chars=[(1, 180, worn), (2, 262, [])], items=items, units=layout,
            bond_ids=frozenset() if used and missing_bonds else decoder.catalog.bond_identifiers,
            bond_overrides={11: (True, layers, 2), 13: (True, layers, 2)})
        (kind, raw, ts), = decoder.feed_frame(ProtoFrame(ts_ms=1000 * seq, dir="s2c", msg=306,
                                                        data=data, role="battle"))
        yield PacketEvent(seq, ts, kind, mapper.normalize_payload(kind, raw))


def _check(before, after, *, target=TARGET, ok=False):
    state = PacketMatchState()
    state.apply_event(before)
    receipt = PendingReceipt.for_equip(state, 2, target, catalog())
    wait = ReceiptWait.begin(state, receipt)
    state.apply_event(after)
    wait.observe(after, state, VISION)
    assert receipt.matches(after, state) is ok
    assert wait.confirmed is ok


@pytest.mark.parametrize("item", [BADGE, SCOPE])
@pytest.mark.parametrize("bench", [False, True])
def test_refill_confirms_immediate_and_late_without_a_second_drag(item, bench):
    before, after = _frames(item, bench=bench)
    target = 9 if bench else TARGET
    _check(before, after, target=target, ok=True)
    p = after.payload
    assert p["equip_bag"][2]["entity_id"] == 16
    if item == BADGE:
        assert p["removed_unbound_item_id"] == 15
        assert "equipped_item_id" not in p
    else:
        assert (p["equipped_item_id"], p["equipped_recipient_id"]) == (15, 1)
        assert "removed_unbound_item_id" not in p
    source = Mock()
    source.status.return_value = SimpleNamespace(state="running")
    source.poll_events.side_effect = [[after]]
    controller = PacketFastController(source, owner=SimpleNamespace(vision=VISION), brain=catalog(), actor=Mock())
    controller.state.apply_event(before)
    receipt = PendingReceipt.for_equip(controller.state, 2, target, catalog())
    retry = Mock()
    assert controller._wait_ack_with_retry(1, "equip", retry, retries=1, is_equip_action=True,
                                           pause_on_timeout=True, on_status=None, receipt=receipt) == (True, False)
    retry.assert_not_called()
    assert not receipt.can_retry(controller.state)


@pytest.mark.parametrize("item", [BADGE, SCOPE])
@pytest.mark.parametrize("change", [
    dict(seat=2), dict(view_seat=2), dict(round_num=9), dict(restored_from_cache=True),
    dict(inventory_observed=False), dict(mode_id="mode_single"), dict(incremental=True),
    dict(unknown_ids=[1]), dict(is_ready=True), dict(money=6), dict(shop_cards=[]),
    dict(action="buy"), dict(slot=4), dict(overflow_bench=[dict(entity_id=19)]),
])
def test_refill_requires_full_personal_inventory(item, change):
    before, after = _frames(item)
    after.payload.update(change)
    _check(before, after)


@pytest.mark.parametrize("item", [BADGE, SCOPE])
@pytest.mark.parametrize("group,index,uid", [
    ("equip_bag", 2, 15), ("equip_bag", 2, 14), ("equip_bag", 2, 1), ("equip_bag", 2, None),
    ("equip_bag", 3, 25), ("units", 0, 31), ("bench", 0, 32),
])
def test_changing_other_identities_or_reusing_a_number_is_not_a_refill(item, group, index, uid):
    before, after = _frames(item)
    after.payload[group][index]["entity_id"] = uid
    _check(before, after)


@pytest.mark.parametrize("change", [
    dict(removed_unbound_item_id=16), dict(removed_unbound_item_id=None), dict(covenant_layers=None),
    dict(covenant_layers={"精准": 5, "灵巧": 5}), dict(covenant_layers={"精准": 6, "灵巧": 6}),
    dict(covenant_layers={"精准": 8, "灵巧": 8, "聚合": 3}),
])
def test_badge_refill_needs_one_removal_and_exact_target_effect(change):
    before, after = _frames(BADGE)
    after.payload.update(change)
    _check(before, after)


def test_one_target_covenant_is_enough_but_the_recipient_must_match():
    before, after = _frames(BADGE)
    after.payload["covenant_layers"]["灵巧"] = 5
    _check(before, after, ok=True)
    _check(before, after, target=9)


def test_cached_covenants_cannot_prove_a_badge_effect():
    before, after = _frames(BADGE, missing_bonds=True)
    # 解码器保留上次可显示的层数，可能比出手时的状态新，不能视为本帧观测。
    assert after.payload["covenant_layers"] == {"精准": 5, "灵巧": 5}
    before.payload["covenant_layers"] = {"精准": 2, "灵巧": 2}
    _check(before, after)


def test_badge_slot_disappearing_alongside_other_actions_is_not_a_receipt():
    before, after = _frames(BADGE)
    after.payload["equip_bag"].pop(2)
    _check(before, after, ok=True)
    after.payload.pop("removed_unbound_item_id")
    after.payload["equip_bag"].pop(1)
    after.payload["bench"][0].update(equips=["炎国短刀"], equip_items=[dict(name="炎国短刀", elite=False)])
    _check(before, after)


def test_same_name_refill_cannot_change_the_elite_flag_of_the_transferred_item():
    before, after = _frames(SCOPE)
    after.payload["units"][0]["equip_items"][-1]["elite"] = False
    _check(before, after)


@pytest.mark.parametrize("change", [
    dict(equipped_item_id=None), dict(equipped_item_id=16),
    dict(equipped_recipient_id=2), dict(equipped_recipient_id=True),
])
def test_same_name_refill_must_transfer_the_original_to_the_exact_target(change):
    before, after = _frames(SCOPE)
    after.payload.update(change)
    _check(before, after)


def test_single_transfer_rejects_duplicate_unknown_or_already_worn_items():
    from agent.stronghold_proto import _single_equipped_item

    first, second = RosterChar(1, 180, (11,)), RosterChar(2, 262)
    before = Roster((first, second), (RosterItem(11, 361), RosterItem(12, SCOPE)), 0, 40)
    wearer = replace(first, equips=(11, 12))
    after = replace(before, chars=(second, wearer), items=before.items[::-1])
    assert _single_equipped_item(before, after) == (12, 1)
    for wrong in (None, before, replace(after, items=after.items[:1]), replace(after, unknown_item_ids=(3,)),
                  replace(after, chars=(wearer, replace(second, equips=(12,)))),
                  replace(after, chars=(replace(wearer, equips=(12,)), second)),
                  replace(after, chars=(replace(wearer, equips=(11, 11)), second)),
                  replace(after, chars=(replace(wearer, equips=(11, 99)), second))):
        assert _single_equipped_item(before, wrong) is None
