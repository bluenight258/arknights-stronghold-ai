"""Rest-phase gear. Use only a later, matched personal inventory after closing an explicit replacement."""
from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest.mock import Mock, call

import pytest

from agent.alphaark_policy import Seat
from agent.packet_capture import PacketEvent, StrongholdCatalogMapper
from agent.packet_receipts import PendingReceipt
from test_packet_equip_room import GEAR, modal_game


def raw():
    return dict(
        source_msg=306, my_seat=3, seat=3, round_num=12, level=5, hp=5, money=7, is_rest_phase=True,
        is_battle=False, is_ready=False, roster_known=True, inventory_observed=True,
        units=[dict(name="卡达", col=1, row=2, entity_id=254, equips=GEAR, facing="right"),
               dict(name="遥", col=4, row=1, entity_id=1507, equips=[], facing="down")],
        equip_bag=[dict(slot=2, name="奥术法阵", entity_id=1503)],
        bench=[dict(slot=0, name="陨星", equips=GEAR, entity_id=650),
               dict(slot=1, name="迷迭香", equips=[], entity_id=1134),
               dict(slot=5, name="缪尔赛思", equips=[], entity_id=781)],
        shop_cards=[dict(slot=0, name="空弦", price=4)])


def event(seq=592, data=None):
    payload = StrongholdCatalogMapper().normalize_payload("round_sync", raw() if data is None else data)
    return PacketEvent(seq=seq, kind="round_sync", ts=1., payload=payload)


@pytest.fixture
def game():
    g = modal_game()
    pf = g.pf
    g.events = [event()]
    pf.source.open = Mock()
    pf.source.poll_events = lambda timeout: [g.events.pop(0)] if g.events else []
    assert pf._wait_for_ack_or_delta(591, PendingReceipt(pf.state, "refresh"), timeout=0.)
    g.receipt = PendingReceipt(pf.state, "equip", slot=2, recipient=(1, 2))
    return g


def observe(state):
    seat = Seat(state=dict(board=[], bench=[], equip_bag=[]))
    for (x, y), unit in state.board_units.items():
        seat.add("board", dict(uid=200 + y * 7 + x, cell=[x, y], name=unit["name"],
                               elite=unit["elite"], items=deepcopy(unit["equip_items"])))
    for i, unit in state.bench_units.items():
        seat.add("bench", dict(uid=100 + i, slot=i, name=unit["name"],
                               elite=unit["elite"], items=deepcopy(unit["equip_items"])))
    for i, item in state.equip_bag.items():
        seat.add("equip_bag", dict(uid=300 + i, slot=i, name=item["name"], elite=item["elite"]))
    return seat


@pytest.mark.parametrize("group", ["units", "equip_bag", "bench"])
@pytest.mark.parametrize("bad", [True, False, 0, -1, None, 123., "123"])
def test_id_must_be_a_positive_integer(group, bad):
    data = raw()
    data[group][0]["entity_id"] = bad
    assert "entity_id" not in event(data=data).payload[group][0]


@pytest.mark.parametrize("bench", [False, True])
def test_personal_identity_and_open_slots(game, bench):
    pf = game.pf
    origin = 0 if bench else (1, 2)
    rec = PendingReceipt(pf.state, "equip", slot=2, recipient=origin)
    assert pf._closed_equipment_ids(rec) is None
    rec.replacement_closed = True
    assert pf._closed_equipment_ids(rec) == (1503, 650 if bench else 254)
    assert pf._open_equip_targets(observe(pf.state), rec) == {101, 105, 211}


@pytest.mark.parametrize("key,value", [
    ("source_msg", 302), ("source_msg", 328), ("round_num", 13), ("seat", 4), ("my_seat", 1),
    ("is_ready", True), ("is_battle", True), ("is_rest_phase", False), ("is_question_round", True),
    ("in_promo_pick", True), ("is_decision_phase", True), ("roster_known", False),
    ("inventory_observed", None), ("incremental", True), ("ok", False), ("success", False), ("error", 3),
    ("bench", None), ("shop_cards", None), ("units", []), ("equip_bag", []),
])
def test_incomplete_or_unrelated_data_never_unlocks(game, key, value):
    game.receipt.replacement_closed = True
    game.pf._last_confirmed_inventory.payload[key] = value
    assert game.pf._closed_equipment_ids(game.receipt) is None


@pytest.mark.parametrize("case", [
    "other_match", "next_turn", "outdated", "moved", "rejected", "different_seat", "unknown_seat",
    "spectating", "stale_event", "newer_status", "solo", "partial", "new_gear", "bad_elite", "empty",
    "missing_item_id", "duplicate_item_id", "duplicate_unit_id", "duplicate_position",
])
def test_evidence_requires_current_matching_instances(game, case):
    pf, rec = game.pf, game.receipt
    rec.replacement_closed = True
    st = pf.state
    payload = pf._last_confirmed_inventory.payload
    item = payload["equip_bag"][0]
    person = payload["units"][0]
    if case == "other_match":
        st.match_epoch += 1
    elif case == "next_turn":
        st.round_num += 1
    elif case == "outdated":
        st.last_seq += 1
    elif case == "moved":
        person["col"] += 1
    elif case == "rejected":
        rec.rejected = True
    elif case == "different_seat":
        st.my_seat = 4
    elif case == "unknown_seat":
        st.my_seat = rec.seat = None
    elif case == "spectating":
        st.is_spectating = True
    elif case == "stale_event":
        pf._last_confirmed_inventory = event(591)
    elif case == "newer_status":
        pf._last_confirmed_step = None
    elif case == "solo":
        st.mode_id = "mode_single"
    elif case == "partial":
        person.pop("equip_items")
    elif case == "new_gear":
        person["equip_items"] = []
    elif case == "bad_elite":
        item["elite"] = True
    elif case == "empty":
        item["occupied"] = False
    elif case == "missing_item_id":
        item["entity_id"] = None
    elif case == "duplicate_item_id":
        payload["bench"][0]["entity_id"] = item["entity_id"]
    elif case == "duplicate_unit_id":
        payload["bench"][0]["entity_id"] = person["entity_id"]
    else:
        payload["units"].append(dict(person, entity_id=775))
    assert pf._closed_equipment_ids(rec) is None


@pytest.mark.parametrize("case", ["different_unit", "missing_gear", "stale_seat", "missing_id", "already_full", "summon"])
def test_only_models_matching_real_open_cells_are_eligible(game, case):
    pf = game.pf
    seat = observe(pf.state)
    target = seat.pieces[211]
    if case == "different_unit":
        target["name"] = "卡达"
    elif case == "missing_gear":
        target.pop("items")
        pf.state.board_units[(4, 1)].pop("equip_items")
    elif case == "stale_seat":
        seat.pieces[211] = dict(target, cell=[1, 2])
    elif case == "missing_id":
        pf._last_confirmed_inventory.payload["units"][1].pop("entity_id")
    elif case == "already_full":
        gear = deepcopy(pf.state.board_units[(1, 2)]["equip_items"])
        target["items"] = pf.state.board_units[(4, 1)]["equip_items"] = gear
        pf._last_confirmed_inventory.payload["units"][1]["equip_items"] = gear
    elif case == "summon":
        pf._last_confirmed_inventory.payload["units"][1]["is_summon"] = True
    assert pf._open_equip_targets(seat, game.receipt) == {101, 105}


def run_turn(g, case="normal"):
    pf, st = g.pf, g.pf.state
    pf.project_to_controller.side_effect = lambda **kw: Obj(
        is_rest_phase=True, is_ready=False, in_promo_pick=False, width=1280, height=720,
        round_num=12, money=st.money, level=5, shop_expanded=True)
    pf.brain = Mock(is_alphaark=True)
    pf.brain.observe.side_effect = lambda *args, **kw: observe(st)
    pf._reposition_alphaark_board_packet_fast = Mock(side_effect=lambda live, *a, **kw: (live, True, False))
    g.reject = []
    g.actions = []

    def choose(seat, screen, **kwargs):
        rejected = set(kwargs["rejected_equips"])
        g.reject.append(rejected)
        n = len(g.reject)
        if n == 1:
            return Obj(kind="equip", raw=dict(item=302, target=215), slot=2, label="first")
        if n == 2:
            return Obj(kind="sell", raw=dict(uid=105), slot=5, label="sale")
        if n == 3 and (case == "ignore_hold" or ((2, None) not in rejected and (2, 211) not in rejected)):
            raw_choice = dict(item=302, target=215 if case == "force_full" else 211)
            if case == "wrong_item":
                raw_choice["item"] = 100
            return Obj(kind="equip", raw=raw_choice, slot=2, label="other")
        return Obj(kind="end", raw={}, slot=None, label="done")

    pf.brain.decide.side_effect = choose
    actual = pf._execute_alphaark_choice

    def execute(choice, *args, **kwargs):
        g.actions.append(choice.label)
        ok, rec = actual(choice, *args, **kwargs)
        assert ok and rec
        if choice.label == "first":
            return ok, rec
        next_data = raw()
        next_data["bench"].pop()
        next_data["money"] += 1
        if choice.label == "sale":
            if case in ("other_item", "ignore_hold"):
                next_data["equip_bag"][0]["entity_id"] += 50
            elif case == "other_owner":
                next_data["units"][0]["entity_id"] += 50
            elif case == "no_target_id":
                next_data["units"][1].pop("entity_id")
            elif case == "not_personal":
                next_data["inventory_observed"] = False
            elif case == "full":
                next_data["units"][1]["equips"] = GEAR
            elif case == "different_gear":
                next_data["units"][0]["equips"] = list(reversed(GEAR))
            elif case == "revoke":
                g.control["auto_equip"] = False
            elif case == "354":
                next_data["source_msg"] = 354
            g.events.append(event(593, next_data))
        elif case != "timeout":
            next_data["equip_bag"] = []
            next_data["units"][1]["equips"] = ["奥术法阵"]
            g.events.append(event(594, next_data))
        return ok, rec

    def prepare(*args, **kwargs):
        if len(g.reject) == 3:
            if case == "after_pause":
                g.control["paused"] = True
            elif case == "after_stop":
                g.stop.set()
            elif case == "after_turn":
                st.round_num += 1
            elif case == "after_packet":
                st.last_seq += 1
            elif case == "after_target":
                st.board_units[(4, 1)]["name"] = "陨星"
            elif case == "after_cancel":
                g.control["force_continue"] = False
            elif case == "after_handoff":
                g.control["pending_commands"] = ["stop"]
            elif case == "after_gear":
                g.control["auto_equip"] = False
            elif case == "after_review":
                g.control["click_inspect_uncertain"] = False
        return True

    pf._execute_alphaark_choice = execute
    pf._prepare_live_action_view = prepare
    pf._prepare_live_equip_view = prepare
    pf._dismiss_live_detail_if_open = Mock()
    pf._sync_live_shop_expanded = Mock()
    g.result = pf.execute_rest_turn_packet_fast(
        {"mode": "auto", "auto_ready": False, "max_actions_per_round": 5, "ack_timeout_retries": 2},
        stop_event=g.stop, on_status=g.log.append)
    g.owner._pause_control.assert_not_called()
    g.actor.click_ready.assert_not_called()
    assert g.reject[:2] == [set(), {(2, None)}], (g.log, g.actions, g.result.get("degraded_reason"))
    assert g.actor.sell_bench_unit.call_count == 1
    assert g.actor.equip_to_board_cell.call_args_list[0].args == (2, 1, 2)


@pytest.mark.parametrize("case", ["normal", "354"])
def test_close_and_wait_for_independent_inventory_before_redirecting_once(game, case):
    run_turn(game, case)
    assert game.actions == ["first", "sale", "other"]
    assert game.actor.equip_to_board_cell.call_args.args == (2, 4, 1)
    assert game.actor.equip_to_board_cell.call_count == 2
    game.actor.click.assert_called_once()
    assert {(2, 215), (2, 100)} <= game.reject[2]
    assert not any(tgt in game.reject[2] for tgt in [(2, None), (2, 101), (2, 211)])
    assert not game.reject[3]
    assert game.pf.brain.record.call_args_list == [call("sell", uid=105), call("equip")]
    assert not game.pf._held_equip_slots
    assert game.result["ok"] and not game.result["ready_clicked"]
    assert game.pf.trace.ack_timeouts == 1


@pytest.mark.parametrize("case", [
    "other_item", "other_owner", "no_target_id", "not_personal", "full", "different_gear",
    "force_full", "wrong_item", "ignore_hold", "revoke", "after_pause", "after_stop",
    "after_turn", "after_packet", "after_target", "after_cancel", "after_handoff", "after_gear", "after_review",
])
def test_unsafe_reassignment_is_ignored_even_for_a_forced_choice(game, case):
    run_turn(game, case)
    assert game.actions == ["first", "sale"]
    assert game.actor.equip_to_board_cell.call_count == 1
    assert 2 in game.pf._held_equip_slots
    assert game.pf.brain.record.call_args_list == [call("sell", uid=105)]


def test_failed_redirection_is_never_repeated_or_recorded(game):
    run_turn(game, "timeout")
    assert game.actions == ["first", "sale", "other"]
    assert game.actor.equip_to_board_cell.call_count == 2
    assert 2 in game.pf._held_equip_slots
    assert game.pf.brain.record.call_args_list == [call("sell", uid=105)]
    assert not game.result["ready_clicked"] and game.result["degraded_reason"] == "ack_timeout"
