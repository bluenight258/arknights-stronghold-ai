"""Reduced cooperative R5 protocol. A summon's id is an owner reference."""
import pytest

from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt


def _event(seq, kind, message, **updates):
    return PacketEvent(seq=seq, ts=float(seq), kind=kind, payload={
        "my_seat": 2, "seat": 2, "round_num": 5, "is_rest_phase": True,
        "mode_id": "mode_multi_abyss", "roster_known": True,
        "source_msg": message, **updates,
    })


@pytest.mark.parametrize("case", [
    "deployed", "another_slot", "already_on_board", "two_tokens", "second_person",
    "owner_on_bench", "missing_id", "wrong_id", "wrong_name", "wrong_elite",
    "wrong_owner", "not_summon", "removed", "gear", "equipment_collision",
    "unrelated_summon", "missing_items", "wrong_facing", "wrong_position",
    "duplicate_bench_slot", "other_seat", "rejected", "unknown_bench_id",
])
def test_summoner_receipt_requires_one_real_person_and_explicit_owner(case):
    state = PacketMatchState()
    card = dict(name="伺夜", elite=False, entity_id=306, equip_items=[], is_summon=False)
    reserve = dict(card, slot=9, occupied=True)
    start = _event(196, "round_sync", 306, bench=[reserve], units=[], equip_bag=[])
    state.apply_event(start)
    receipt = PendingReceipt(state, "layout", slot=9, target=(2, 1), name="伺夜", facing="right")
    target = dict(card, col=2, row=1, facing="right")
    token = dict(reserve, name="伺夜·召唤物", is_summon=True)
    units, bench, bag = [target], [token], []
    if case == "another_slot":
        token["slot"] = 7
    if case in ("already_on_board", "two_tokens"):
        units.append(dict(target, col=0, name=token["name"], is_summon=True))
        if case == "already_on_board":
            bench.clear()
    if case == "second_person":
        units.append(dict(target, col=0))
    if case == "owner_on_bench":
        bench.append(dict(reserve, slot=8))
    if case == "duplicate_bench_slot":
        bench.append(dict(token))
    if case == "missing_id":
        target.pop("entity_id")
    if case == "unknown_bench_id":
        token.pop("entity_id")
    if case == "missing_items":
        target.pop("equip_items")
    if case == "equipment_collision":
        bag.append(dict(name="盟约之币", slot=4, entity_id=306))
    target.update({
        "wrong_id": dict(entity_id=307), "wrong_name": dict(name="伊桑"),
        "wrong_elite": dict(elite=True), "wrong_facing": dict(facing="down"),
        "wrong_position": dict(col=3),
    }.get(case, {}))
    token.update({
        "wrong_owner": dict(owner_entity_id=307), "unrelated_summon": dict(name="渡桥·召唤物"),
        "not_summon": dict(is_summon=False), "removed": dict(removed=True),
        "gear": dict(equip_items=[dict(name="盟约之币")]),
    }.get(case, {}))
    for seq, (kind, label, rows) in enumerate((
        ("board_sync", "units", units), ("bench_sync", "bench", bench),
        ("equip_sync", "equip_bag", bag),
    ), start=197):
        ev = _event(seq, kind, 327, **{label: rows})
        state.apply_event(ev)
        assert not receipt.matches(ev, state)
    ack = _event(200, "action_ack", 328, units=units, bench=bench, equip_bag=bag,
                 action="layout", seat=3 if case == "other_seat" else 2, ok=case != "rejected")
    state.apply_event(ack)
    accepted = case in ("deployed", "another_slot", "already_on_board", "two_tokens")
    assert receipt.matches(ack, state) is accepted
    if accepted:
        assert receipt.inventory_id(ack, "units", (2, 1), state.board_units[(2, 1)]) == 306
        if bench:
            assert state.bench_units[token["slot"]]["is_summon"]
            assert receipt.inventory_id(ack, "bench", token["slot"], token) is None
