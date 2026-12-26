"""M24 R11 – a third copy appears and merges in the same frame as the sale."""
from __future__ import annotations

from copy import deepcopy

import pytest

from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_packet_ocr_review import game, sync  # noqa: F401


def _unit(slot, name, uid, elite=False):
    return dict(slot=slot, name=name, entity_id=uid, elite=elite, equips=[],
                equip_items=[], is_summon=False, occupied=True)


def _r11():
    cards = [_unit(2, "阿米娅", 790), _unit(3, "真理", 785), _unit(5, "真理", 886),
             _unit(6, "渡桥", 737), _unit(7, "伊桑", 884), _unit(8, "铃兰", 879),
             _unit(9, "卡达", 887)]
    base = dict(my_seat=4, seat=4, mode_id="mode_multi_abyss", source_msg=306,
                round_num=11, level=4, is_rest_phase=True, is_decision_phase=False,
                inventory_observed=True, roster_known=True, is_ready=False, is_battle=False,
                frozen=False, units=[dict(col=3, row=3, name="卡涅利安", elite=False)],
                equip_bag=[])
    before = sync(629, **base, money=0, bench=cards, shop_cards=[], in_promo_pick=False)
    offers = [dict(slot=i, name=name, kind="operator", price=0, bought=False, uncertain=False)
              for i, name in enumerate(("棘刺", "乌尔比安", "阿米娅"), 3)]
    after = sync(630, **deepcopy(base), money=1, in_promo_pick=True, shop_cards=offers,
                 bench=deepcopy([cards[0], cards[3], _unit(7, "真理", 888, True), *cards[5:]]))
    return before, after


def test_merge_keeps_slot_and_advances_to_free_offer_without_ocr(game):
    before, after = _r11()
    pf = game.pf
    pf._consume_events([before])
    pending = PendingReceipt(pf.state, "sell", slot=7)
    game.batches[:] = [[after]]
    result = pf._wait_ack_with_retry(629, "卖出整备 #7「伊桑」", game.retry, retries=1,
                                     receipt=pending, stop_event=game.stop, on_status=game.log.append,
                                     pause_on_timeout=True)
    assert result == (True, False)
    assert pf.trace.ack_timeouts == 0
    assert pf.state.money == 1 and pf.state.in_promo_pick
    assert pf.state.bench_units[7]["elite"] and pf.state.bench_entity_ids[7] == 888
    assert set(pf.state.bench_units) == {2, 6, 7, 8, 9}
    assert [c["name"] for c in pf.state.shop_cards.values()] == ["棘刺", "乌尔比安", "阿米娅"]
    game.actor.ctrl.post_screencap.assert_not_called()
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("changes", [
    {"my_seat": 1}, {"seat": 3}, {"round_num": 12}, {"source_msg": 310},
    {"money": 0}, {"money": 2}, {"level": 3}, {"frozen": True},
    {"unknown_ids": [999]}, {"inventory_observed": False}, {"roster_known": False},
    {"incremental": True}, {"is_rest_phase": False}, {"is_battle": True}, {"is_ready": True},
    {"in_promo_pick": False}, {"is_decision_phase": True}, {"error": "fail"},
    {"success": False}, {"ok": False}, {"units": []}, {"shop_cards": []},
    {"equip_bag": [dict(slot=3, name="盟约之币", occupied=True)]},
])
def test_incomplete_or_conflicting_sync_cannot_resolve_sale(changes):
    before, after = _r11()
    after.payload.update(changes)
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=7)
    state.apply_event(after)
    assert not pending.matches(after, state)


@pytest.mark.parametrize("index,changes", [
    (4, {"name": "地灵"}), (4, {"equips": ["盟约之币"]}), (4, {"is_summon": True}),
    (4, {"elite": True}), (4, {"entity_id": 0}), (4, {"entity_id": 790}),
    (1, {"elite": True}), (1, {"is_summon": True}), (1, {"name": "渡桥"}),
    (2, {"name": "铃兰"}), (2, {"equips": ["盟约之币"]}),
])
def test_only_two_corresponding_ordinary_copies_can_merge(index, changes):
    before, after = _r11()
    before.payload["bench"][index].update(changes)
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=7)
    state.apply_event(after)
    assert not pending.matches(after, state)


@pytest.mark.parametrize("index,changes", [
    (2, {"name": "伊桑"}), (2, {"name": "地灵"}), (2, {"elite": False}),
    (2, {"equips": ["盟约之币"]}), (2, {"is_summon": True}),
    (2, {"entity_id": 884}), (2, {"entity_id": 785}), (2, {"entity_id": 0}),
    (2, {"entity_id": 790}), (0, {"entity_id": 888}), (0, {"entity_id": 789}),
    (0, {"name": "卡达"}), (0, {"slot": 4}),
])
def test_new_elite_must_be_new_instance_and_every_other_slot_must_match(index, changes):
    before, after = _r11()
    after.payload["bench"][index].update(changes)
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=7)
    state.apply_event(after)
    assert not pending.matches(after, state)


@pytest.mark.parametrize("change", [
    {"name": "棘刺"}, {"price": 1}, {"kind": "equip"}, {"uncertain": True}, {"bought": True},
])
def test_offer_must_have_three_distinct_free_operators(change):
    before, after = _r11()
    after.payload["shop_cards"][1].update(change)
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=7)
    state.apply_event(after)
    assert not pending.matches(after, state)


@pytest.mark.parametrize("case", ["positive", "already_free", "rejected", "spectator", "solo",
                                  "extra", "missing", "duplicate", "stale"])
def test_never_infer_from_an_unrelated_or_ambiguous_bench_change(case):
    before, after = _r11()
    if case == "already_free":
        before.payload["in_promo_pick"] = True
    if case == "solo":
        before.payload["mode_id"] = after.payload["mode_id"] = "mode_single"
    if case == "extra":
        after.payload["bench"].append(before.payload["bench"][1])
    if case == "missing":
        after.payload["bench"].pop()
    if case == "duplicate":
        after.payload["bench"].append(after.payload["bench"][2].copy())
    state = PacketMatchState()
    state.apply_event(before)
    pending = PendingReceipt(state, "sell", slot=7)
    pending.rejected = case == "rejected"
    state.apply_event(after)
    if case == "spectator":
        state.is_spectating = True
    if case == "stale":
        state.match_epoch += 1
    assert pending.matches(after, state) == (case == "positive")
