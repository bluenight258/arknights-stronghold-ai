"""Packet ACK recovery. All gestures here target mocks, including the R15 replay."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import Mock
import threading

import numpy as np
import pytest

from agent.actions import InputChannelError
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import BackgroundPacketBridge, PacketFastController
from agent.packet_ocr_review import review_target
from agent.packet_receipts import PendingReceipt
from agent.vision import DetailPanelReading


def sync(seq, **kwargs):
    return PacketEvent(seq=seq, ts=float(seq), kind="round_sync", payload=kwargs)


def bench(name, slot=1):
    return {"name": name, "slot": slot, "occupied": True}


def r15(seq, money, name, **updates):
    # Reduced from two consecutive 306 updates around the timed-out sale.
    return sync(seq, **dict(dict(round_num=15, source_msg=306, money=money, level=5, hp=11,
                               is_rest_phase=True, roster_known=True, bench=[bench(name)]), **updates))


def after_sale(**updates):
    return r15(629, 5, "溯光星源", **updates)


def test_r15_ethan_same_slot_survives_live_catalog_mapping():
    from agent.packet_capture import StrongholdCatalogMapper
    from agent.packet_fast import PacketMatchState

    mapper = StrongholdCatalogMapper()
    state = PacketMatchState()

    def mapped(seq, kind, msg, money, name, eid):
        raw = dict(round_num=15, source_msg=msg, my_seat=4, seat=4, hp=28, money=money, level=5,
                   is_rest_phase=True, roster_known=True, units=[], shop_cards=[], equip_bag=[],
                   bench=[dict(bench("铃兰", 1), entity_id=1528),
                          dict(bench(name, 9), entity_id=eid)])
        return PacketEvent(seq=seq, ts=float(seq), kind=kind, payload=mapper.normalize_payload(kind, raw))

    state.apply_event(mapped(1, "action_ack", 354, 1, "伊桑", 1534))
    receipt = PendingReceipt(state, "sell", slot=9)
    result = mapped(2, "round_sync", 306, 2, "地灵", 1535)
    state.apply_event(result)
    assert receipt.bench_entity_ids == {1: 1528, 9: 1534}
    assert state.bench_entity_ids == {1: 1528, 9: 1535}
    assert receipt.matches(result, state)


@pytest.mark.parametrize("bad_id", [0, -1, None, True, "1535", 1.5])
def test_catalog_never_infers_instance_id_from_type_or_invalid_value(bad_id):
    from agent.packet_capture import StrongholdCatalogMapper

    slots = [dict(bench("地灵", 9), id=272, chess=272, entity_id=bad_id),
             dict(bench("地灵", 8), entity_id=1535, occupied=False)]
    rows = StrongholdCatalogMapper().normalize_payload("bench_sync", {"slots": slots})["bench"]
    assert len(rows) == 2 and not any("entity_id" in row for row in rows)


@pytest.mark.parametrize("case", [
    "success", "old_name", "same_name", "wrong_amount", "other_slot", "other_seat",
    "turn_change", "partial", "equipped", "summon", "missing_slot", "rejected",
])
def test_full_reserve_ethan_refill_needs_one_exact_local_effect(case):
    from agent.packet_fast import PacketMatchState

    s = PacketMatchState()
    original = [bench("拜松", i) for i in range(10)]
    original[2] = bench("真理" if case == "old_name" else "伊桑", 2)
    if case == "equipped":
        original[2]["equips"] = ["盟约之币"]
    if case == "missing_slot":
        original.pop()
    s.apply_event(r15(1, 2, "", my_seat=3, seat=3, round_num=11, bench=original))
    receipt = PendingReceipt(s, "sell", slot=2)
    receipt.rejected = case == "rejected"
    result = list(original)
    result[2] = dict(bench("伊桑" if case == "same_name" else "溯光星源", 2), is_summon=case == "summon")
    if case == "other_slot":
        result[4] = bench("星源", 4)
    seat = 1 if case == "other_seat" else 3
    update = r15(2, 4 if case == "wrong_amount" else 3, "", my_seat=seat, seat=seat,
                 round_num=12 if case == "turn_change" else 11, bench=result,
                 units=[], equip_bag=[], shop_cards=[])
    if case == "partial":
        update.payload.pop("units")
    s.apply_event(update)
    assert receipt.matches(update, s) == (case == "success")


@pytest.mark.parametrize("case", [
    "success", "missing_old_id", "missing_new_id", "reused_id", "other_changed",
    "cash", "partial", "other_player", "spectator", "wrong_target", "new_equipped",
    "wrong_source", "no_roster", "stale_id", "orphan_id", "duplicate_id", "no_gain",
])
def test_partial_reserve_ethan_reward_keeps_slot_on_r6(case):
    """联机 R6 实测，卖出 #8 伊桑，同步回填折桠，#9 的召唤物不变。"""
    from agent.packet_fast import PacketMatchState

    s = PacketMatchState()
    common = dict(my_seat=2, seat=2, round_num=6, level=2, is_rest_phase=True,
                  roster_known=True, units=[], shop_cards=[], equip_bag=[])
    target = dict(bench("伊桑" if case != "wrong_target" else "拜松", 8), entity_id=316)
    other = dict(bench("渡桥·召唤物", 9), is_summon=True, entity_id=197)
    if case == "missing_old_id":
        target.pop("entity_id")
    s.apply_event(sync(1, source_msg=354, money=6, bench=[target, other], **common))
    if case == "stale_id":
        s.apply_event(sync(2, source_msg=306, money=6, bench=[bench("伊桑", 8), other], **common))
    receipt = PendingReceipt(s, "sell", slot=8)
    reward = dict(bench("折桠", 8), entity_id=318)
    if case == "missing_new_id":
        reward.pop("entity_id")
    if case == "reused_id":
        reward["entity_id"] = 316
    if case == "duplicate_id":
        reward["entity_id"] = 197
    if case == "other_changed":
        other = dict(other, entity_id=201)
    if case == "new_equipped":
        reward["equips"] = ["雪祀之衣"]
    if case == "other_player":
        common["seat"] = 3
    if case == "no_roster":
        common["roster_known"] = False
    if case == "partial":
        common["incremental"] = True
    update = sync(3, source_msg=310 if case == "wrong_source" else 306,
                  money={"cash": 8, "no_gain": 6}.get(case, 7), bench=[reward, other], **common)
    s.apply_event(update)
    if case == "spectator":
        s.is_spectating = True
    if case == "orphan_id":
        s.bench_entity_ids[1] = 385
    assert receipt.matches(update, s) == (case == "success")


@pytest.fixture
def game():
    batches = [[after_sale()]]
    source = Obj(poll_events=lambda timeout: batches.pop(0) if batches else [],
                 is_eof=lambda: False, status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    image = np.ones((720, 1280, 3), dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = image
    device = Mock()
    device.post_screencap.return_value = job
    actor = Mock(ctrl=device, w=1280, h=720, k=1.0, dry_run=False)
    control = {"paused": False, "force_continue": False, "click_inspect_uncertain": True, "pending_commands": []}
    owner = Mock()
    owner.read_manual_control.return_value = control
    owner.geo.bench_slot_point.return_value = PixelPoint(315, 482)
    owner.geo.board_cell_point.return_value = PixelPoint(660, 291)
    vis = owner.vision
    vis.has_detail_panel.return_value = False
    vis.is_rest_ui_ready_fast.return_value = (True, True)
    vis.same_frame_ocr.side_effect = lambda *a: nullcontext()
    vis.read_money.return_value = 5
    vis.has_facing_prompt.return_value = False
    vis.scan_bench_slots.return_value = [Obj(slot=1, occupied=True, occluded=False)]
    vis.read_state.return_value = Obj(round_num=15, is_rest_phase=True, is_ready=False,
                                      is_battle=False, in_promo_pick=False)
    owner.inspect_point_via_detail.return_value = DetailPanelReading(
        name="溯光星源", kind="operator", confidence=1., panel_opened=True)
    ctrl = PacketFastController(source, owner=owner, actor=actor, mapper=object())
    ctrl.ack_timeout_sec = 0.0  # deterministic: one non-blocking poll per wait
    ctrl._receipt_context = object()
    ctrl._consume_events([r15(628, 4, "伊桑")])
    ctrl.project_to_controller = Mock()
    return Obj(pf=ctrl, owner=owner, actor=actor, vis=vis, batches=batches, control=control,
               receipt=PendingReceipt(ctrl.state, "sell", slot=1), log=[], stop=threading.Event(),
               retry=Mock(), inspect=owner.inspect_point_via_detail)


def attempt(g, retries=1):
    return g.pf._wait_ack_with_retry(628, "卖出整备 #1「伊桑」", g.retry, retries=retries,
                                    receipt=g.receipt, stop_event=g.stop, on_status=g.log.append,
                                    pause_on_timeout=True)


@pytest.mark.parametrize("recipient", [4, (4, 1)])
def test_mimic_promotion_refills_original_bag_slot_before_layout_ack(game, recipient):
    """R13 拟态物质三合一时，306 同步免费商店和同槽补回的变形同构体。"""
    name = "纯烬艾雅法拉"
    unit = {"name": name, "col": 4, "row": 1, "elite": False}
    pf = game.pf
    pf._consume_events([r15(629, 0, name, round_num=13, bench=[bench(name, 4)], units=[unit],
                            equip_bag=[bench("拟态物质", 4)], in_promo_pick=False)])
    pending = PendingReceipt(pf.state, "equip", slot=4, recipient=recipient)
    pf.state.shop_expanded = False
    game.batches[:] = [[
        r15(630, 0, name, round_num=13, bench=[], units=[{**unit, "elite": True}],
            equip_bag=[bench("变形同构体", 4)], in_promo_pick=True,
            shop_cards=[{"slot": 3, "name": "耀骑士临光", "price": 0}]),
        PacketEvent(seq=631, ts=631., kind="action_ack", payload={"source_msg": 328, "action": "layout"}),
    ]]
    result = pf._wait_ack_with_retry(629, "使用拟态物质", game.retry, retries=1, receipt=pending,
                                     stop_event=game.stop, on_status=game.log.append, pause_on_timeout=True)
    assert result == (True, False)
    assert pf.trace.ack_timeouts == 0 and not pf.state.shop_expanded
    assert pf.state.in_promo_pick and pf.state.board_units[4, 1]["elite"]
    assert pf.state.equip_bag[4]["name"] == "变形同构体" and 4 not in pf.state.bench_units
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("reason", ["wrong_item", "other_target", "no_upgrade", "no_merge", "reordered",
                                    "same_item", "already_picking", "no_promo", "new_round", "sell_equip"])
def test_replacement_alone_never_confirms_promotion(game, reason):
    name = "纯烬艾雅法拉"
    unit = {"name": name, "col": 4, "row": 1, "elite": False}
    initial = "精准狙击镜" if reason == "wrong_item" else "拟态物质"
    state = game.pf.state
    state.apply_event(r15(629, 0, name, round_num=13, units=[unit], bench=[bench(name, 4), bench("真理", 7)],
                          equip_bag=[bench(initial, 4)], in_promo_pick=reason == "already_picking"))
    receipt = PendingReceipt(state, "sell_equip" if reason == "sell_equip" else "equip",
                             slot=4, recipient=7 if reason == "other_target" else 4)
    bag = [bench(initial if reason == "same_item" else "变形同构体", 4)]
    if reason == "reordered":
        bag.append(bench(initial, 2))
    new_bench = [bench("真理", 7)]
    if reason == "no_merge":
        new_bench.append(bench(name, 4))
    ev = r15(630, 0, name, round_num=14 if reason == "new_round" else 13, bench=new_bench,
             units=[{**unit, "elite": reason != "no_upgrade"}], equip_bag=bag, in_promo_pick=reason != "no_promo")
    state.apply_event(ev)
    assert not receipt.matches(ev, state)


@pytest.mark.parametrize("retries", [0, 1])
def test_same_slot_reward_is_checked_once_and_handed_back_to_packet(game, retries):
    assert attempt(game, retries) == (True, False)
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()
    game.inspect.assert_called_once()
    args, kwargs = game.inspect.call_args
    assert args == (game.pf._receipt_context, game.actor.ctrl, game.actor, PixelPoint(315, 482))
    assert kwargs["expected_kind"] == "operator" and kwargs["shop_expanded"]
    assert game.pf.state.bench_units[1]["name"] == "溯光星源" and game.pf.state.money == 5
    tr = game.pf.trace
    assert (tr.ack_timeouts, tr.ocr_receipts_confirmed, tr.confirm_view_clicks, tr.action_acks_received) == (1, 1, 1, 0)
    assert tr.degraded_reason == "" and any("继续抓包托管" in s for s in game.log)


@pytest.mark.parametrize("fault", [
    "disabled", "no_context", "no_frame", "moved", "covered", "battle", "wrong_round", "promo",
    "wheel", "hidden_shop", "no_money", "different_money", "old_name", "wrong_kind", "wrong_slot",
    "low_score", "closed_panel", "unknown_panel", "stuck_panel", "ocr_error", "changed_post_money",
    "insufficient_credit", "other_slot_changed", "rejected", "summon",
])
def test_uncertain_or_inconsistent_evidence_cannot_release_or_sell_again(game, fault):
    vis = game.vis
    rd = game.inspect.return_value
    if fault == "disabled":
        game.control["click_inspect_uncertain"] = False
    elif fault == "no_context":
        game.pf._receipt_context = None
    elif fault == "no_frame":
        game.actor.ctrl.post_screencap.return_value.succeeded = False
    elif fault == "moved":
        game.actor.w = 1920
    elif fault == "covered":
        vis.scan_bench_slots.return_value[0].occluded = True
    elif fault == "battle":
        vis.read_state.return_value.is_battle = True
    elif fault == "wrong_round":
        vis.read_state.return_value.round_num = 14
    elif fault == "promo":
        vis.read_state.return_value.in_promo_pick = True
    elif fault == "wheel":
        vis.has_facing_prompt.return_value = True
    elif fault == "hidden_shop":
        vis.is_rest_ui_ready_fast.return_value = (True, False)
    elif fault == "no_money":
        vis.read_money.return_value = None
    elif fault == "different_money":
        vis.read_money.return_value = 4
    elif fault == "old_name":
        game.inspect.return_value = replace(rd, name="伊桑")
    elif fault == "wrong_kind":
        game.inspect.return_value = replace(rd, kind="equipment")
    elif fault == "wrong_slot":
        game.inspect.return_value = replace(rd, name="耀骑士临光")
    elif fault == "low_score":
        game.inspect.return_value = replace(rd, confidence=.3)
    elif fault == "closed_panel":
        game.inspect.return_value = replace(rd, panel_opened=False)
    elif fault == "unknown_panel":
        game.inspect.return_value = replace(rd, panel_opened=None)
    elif fault == "stuck_panel":
        vis.has_detail_panel.side_effect = [False, True]
    elif fault == "ocr_error":
        game.inspect.side_effect = RuntimeError("unavailable")
    elif fault == "changed_post_money":
        vis.read_money.side_effect = [5, 4]
    elif fault == "insufficient_credit":
        game.batches[:] = [[r15(629, 4, "溯光星源")]]
    elif fault == "other_slot_changed":
        game.batches[:] = [[after_sale(bench=[bench("溯光星源"), bench("镜匠", 2)])]]
    elif fault == "rejected":
        game.receipt.rejected = True
    elif fault == "summon":
        game.batches[:] = [[after_sale(bench=[dict(bench("溯光星源"), is_summon=True)])]]
    assert attempt(game) == (False, True)
    game.owner._pause_control.assert_called_once()
    assert game.pf.trace.ocr_receipts_confirmed == 0
    game.retry.assert_not_called()
    if fault in {"disabled", "no_context", "other_slot_changed", "insufficient_credit", "covered", "wheel",
                 "battle", "promo", "rejected", "summon", "moved", "wrong_round", "hidden_shop"}:
        game.inspect.assert_not_called()


@pytest.mark.parametrize("when", ["ordinary", "late", "during_ocr"])
def test_late_confirmations_preempt_clicks(game, when):
    ack = sync(630, money=5, bench=[])
    if when == "during_ocr":
        def on_read(*args, **kwargs):
            game.batches.append([ack])
            return 5
        game.vis.read_money.side_effect = on_read
    else:
        game.batches[:] = [[ack]] if when == "ordinary" else [[], [ack]]
    assert attempt(game) == (True, False)
    assert game.pf.trace.ocr_receipts_confirmed == 0
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    if when != "during_ocr":
        game.actor.ctrl.post_screencap.assert_not_called()


@pytest.mark.parametrize("when", ["pause", "stop", "manual", "new_round", "battle", "new_match"])
def test_interruption_during_review_cancels_automatic_input(game, when):
    def intervene(*args, **kwargs):
        if when == "pause":
            game.control["paused"] = True
        elif when == "stop":
            game.stop.set()
        elif when == "manual":
            game.control["pending_commands"] = [{"type": "manual"}]
        elif when == "new_round":
            game.batches.append([sync(631, round_num=1, is_rest_phase=True)])
        elif when == "new_match":
            game.batches.append([sync(631, round_num=15, source_msg=300, is_rest_phase=True)])
        elif when == "battle":
            game.batches.append([sync(631, is_battle=True, is_rest_phase=False)])
        return 5
    game.vis.read_money.side_effect = intervene
    assert attempt(game) == (False, False)
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    assert game.pf.trace.degraded_reason in {"manual_paused", "phase_changed"}


def test_unchanged_original_name_and_balance_permit_one_normal_retry(game, monkeypatch):
    game.batches.clear()
    game.inspect.return_value = replace(game.inspect.return_value, name="伊桑")
    game.vis.read_money.return_value = 4
    game.retry.side_effect = lambda: game.batches.append([sync(629, money=5, bench=[])])
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    assert attempt(game) == (True, False)
    game.inspect.assert_called_once()
    game.retry.assert_called_once()
    assert game.pf.trace.ocr_receipts_confirmed == 0


def test_no_packet_delta_and_another_name_never_repeats_a_sale(game):
    game.batches.clear()
    game.vis.read_money.return_value = 4
    assert attempt(game) == (False, True)
    game.inspect.assert_called_once()
    game.retry.assert_not_called()


def test_input_channel_error_not_swallowed(game):
    game.inspect.side_effect = InputChannelError("disconnected")
    with pytest.raises(InputChannelError):
        attempt(game)
    game.retry.assert_not_called()


@pytest.mark.parametrize("invalid", ["no_name", "no_slot", "no_balance", "missing_roster", "disabled", "summon", "no_retries"])
def test_unsafe_or_exhausted_sale_cannot_retry_blindly(game, invalid):
    game.batches.clear()
    g = game
    st = game.pf.state
    if invalid == "no_name":
        st.bench_units[1]["name"] = ""
    elif invalid == "no_slot":
        st.bench_units.clear()
    elif invalid == "no_balance":
        st.money = None
    elif invalid == "missing_roster":
        st.roster_known = False
    elif invalid == "disabled":
        g.control["click_inspect_uncertain"] = False
    elif invalid == "summon":
        st.bench_units[1]["is_summon"] = True
    g.receipt = PendingReceipt(st, "sell", slot=1)
    assert attempt(g, retries=0 if invalid == "no_retries" else 1) == (False, True)
    g.retry.assert_not_called()
    g.inspect.assert_not_called()


def test_last_timeout_never_reinspects_unchanged_unit_with_no_retry_left(game, monkeypatch):
    game.batches.clear()
    game.inspect.return_value = replace(game.inspect.return_value, name="伊桑")
    game.vis.read_money.return_value = 4
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    assert attempt(game) == (False, True)
    game.inspect.assert_called_once()
    game.retry.assert_called_once()


def field(name, col=3, row=1, equips=()):
    return {"name": name, "col": col, "row": row, "facing": "right", "equips": list(equips)}


def equipment_review(game, *, board, refill=True):
    st = game.pf.state
    pos = (3, 1) if board else 1
    item = "力量战盔"
    prior = {"units": [field("伊桑")]} if board else {"bench": [bench("伊桑")]}
    st.apply_event(sync(628, equip_bag=[{"slot": 0, "name": item}], **prior))
    game.receipt = PendingReceipt(st, "equip", slot=0, recipient=pos)
    if refill:
        # A replacement in the same bag slot defeats the ordinary "slot removed" acknowledgement.
        delta = {"units": [field("伊桑", equips=[item])]} if board else {
            "bench": [{**bench("伊桑"), "equips": [item]}],
        }
        game.batches[:] = [[sync(629, equip_bag=[{"slot": 0, "name": "盾牌"}], **delta)]]
    else:
        game.batches.clear()
    game.inspect.return_value = replace(game.inspect.return_value, name="伊桑", equips=[item] if refill else [])
    game.vis.read_money.return_value = 4
    game.vis.is_rest_ui_ready_fast.return_value = (True, False)
    game.vis.is_shop_expanded.return_value = False
    if not board:
        # Closed-camera OCR deliberately reports no occupied bench slots.
        game.vis.shop_toggle_expanded.return_value = False
        game.vis.read_equip_replace_cancel.return_value = None
        game.vis.is_rest_ui_ready_fast.side_effect = lambda *a, **kw: (True, game.actor.ensure_shop_open.called)
        game.vis.scan_bench_slots.side_effect = lambda *a, **kw: (
            [Obj(slot=1, occupied=True, occluded=False)] if kw["shop_expanded"] else []
        )
    game.vis.scan_equip_slots.return_value = [Obj(slot=0, occupied=True, occluded=False, confidence=.94)]


@pytest.mark.parametrize("board", [True, False])
def test_named_equip_checks_recipient_and_gear_with_collapsed_shop(game, board):
    equipment_review(game, board=board)
    assert attempt(game, retries=0) == (True, False)
    game.retry.assert_not_called()
    assert game.inspect.call_args.args[3] == (PixelPoint(660, 291) if board else PixelPoint(315, 482))
    assert game.inspect.call_args.kwargs["shop_expanded"] is (not board)
    assert game.actor.ensure_shop_open.call_count == int(not board)
    assert game.pf.trace.ocr_receipts_confirmed == 1


@pytest.mark.parametrize("fault", ["missing_item", "different_item", "drawer_motion", "contradictory_drawer", "second_change"])
def test_equip_with_conflicting_evidence_stops(game, fault):
    equipment_review(game, board=True)
    if fault == "missing_item":
        game.inspect.return_value = replace(game.inspect.return_value, equips=[])
    elif fault == "different_item":
        game.inspect.return_value = replace(game.inspect.return_value, equips=["盾牌"])
    elif fault == "drawer_motion":
        game.vis.is_rest_ui_ready_fast.side_effect = [(True, False), (True, True)]
    elif fault == "contradictory_drawer":
        game.vis.is_shop_expanded.return_value = True
    elif fault == "second_change":
        game.batches[0][0].payload["bench"] = [bench("帕拉斯", 2)]
    assert attempt(game) == (False, True)
    game.retry.assert_not_called()


@pytest.mark.parametrize("occluded", [True, False])
def test_equip_unchanged_requires_a_visible_source_before_retry(game, monkeypatch, occluded):
    equipment_review(game, board=False, refill=False)
    game.vis.scan_equip_slots.return_value[0].occluded = occluded
    game.retry.side_effect = lambda: game.batches.append([sync(629, equip_bag=[])])
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    assert attempt(game) == (not occluded, occluded)
    assert game.retry.call_count == game.inspect.call_count == int(not occluded)


@pytest.mark.parametrize("case", ["buy", "bench", "deploy", "move", "swap", "wrong_swap", "same_cell", "wrong_facing"])
def test_review_candidates_require_only_the_expected_slot_changes(game, case):
    st = game.pf.state
    a, b = (3, 1), (4, 1)
    if case == "buy":
        st.apply_event(sync(628, shop_cards=[{"slot": 2, "name": "帕拉斯", "price": 3, "kind": "operator"}]))
        receipt = PendingReceipt(st, "buy", slot=2)
        st.apply_event(sync(629, shop_cards=[], money=1, bench=[bench("伊桑"), bench("帕拉斯", 2)]))
        assert review_target(receipt, st, 628).position == 2
        st.money = 3
        assert review_target(receipt, st, 628) is None
        return
    if case == "deploy":
        receipt = PendingReceipt(st, "layout", name="伊桑", slot=1, target=a, facing="right")
        st.apply_event(sync(629, units=[field("伊桑")], bench=[]))
        assert review_target(receipt, st, 628).position == a
        return
    swap = case in ("swap", "wrong_swap")
    st.apply_event(sync(628, bench=[], units=[field("伊桑")] + ([field("帕拉斯", 4)] if swap else [])))
    if case == "bench":
        receipt = PendingReceipt(st, "bench", name="伊桑", origin=a)
        st.apply_event(sync(629, units=[], bench=[bench("伊桑")]))
        assert review_target(receipt, st, 628).position == 1
        return
    receipt = PendingReceipt(st, "layout", origin=a, target=a if case == "same_cell" else b,
                             name="伊桑", facing="left" if case == "wrong_facing" else "right")
    after = [field("伊桑", 4)]
    if swap:
        after.append(field("帕拉斯" if case == "swap" else "卡达"))
    if case == "same_cell":
        after = [field("伊桑", equips=["盾牌"])]
    st.apply_event(sync(629, units=after))
    target = review_target(receipt, st, 628)
    if case in ("wrong_swap", "same_cell", "wrong_facing"):
        assert target is None
    else:
        assert target.name == "伊桑" and target.position == b


@pytest.mark.parametrize("mode,dry,source_kind,allowed", [
    ("auto", False, "passive_sniffer", True), ("single", False, "passive_sniffer", True),
    ("auto", True, "passive_sniffer", False), ("advisor", False, "passive_sniffer", False),
    ("auto", False, "replay_jsonl", False), ("auto", False, "replay_pcap", False),
])
def test_bridge_scopes_context_to_live_turn_even_on_error(game, mode, dry, source_kind, allowed):
    game.batches.clear()
    src = game.pf.source
    src.source_kind = source_kind
    bridge = BackgroundPacketBridge(src, owner=game.owner)
    ctx = object()
    def observe(*args, **kwargs):
        assert bridge.pf._receipt_context is (ctx if allowed else None)
        raise RuntimeError("turn failed")
    bridge.pf.execute_rest_turn_packet_fast = observe
    with pytest.raises(RuntimeError, match="turn failed"):
        bridge.execute_rest_turn(game.actor.ctrl, {"mode": mode, "dry_run": dry}, actor=game.actor, ocr_context=ctx)
    assert bridge.pf._receipt_context is None


@pytest.mark.parametrize("fault", ["none", "stale_round", "reshaped", "wheel", "battle", "no_panel", "bad_frame"])
def test_actual_detail_reader_rechecks_the_middle_frame_and_avoids_stray_dismissals(game, fault):
    from agent.main import StrongholdAgentController

    g = game
    normal = g.actor.ctrl.post_screencap.return_value.get.return_value
    panel = normal.copy()
    if fault == "reshaped":
        panel = panel[:540, :960]
    elif fault == "bad_frame":
        panel = None
    g.actor.ctrl.post_screencap.return_value.get.side_effect = [normal, panel, normal, normal]
    g.vis.has_detail_panel.side_effect = lambda img: img is panel and fault != "no_panel"
    g.vis.has_facing_prompt.side_effect = lambda ctx, img, **kw: img is panel and fault == "wheel"
    phase = g.vis.read_state.return_value
    def read_phase(ctx, img, **kw):
        fields = vars(phase).copy()
        if img is panel:
            if fault == "stale_round":
                fields["round_num"] = 14
            elif fault == "battle":
                fields["is_battle"] = True
        return Obj(**fields)
    g.vis.read_state.side_effect = read_phase
    g.vis.read_detail_panel.return_value = g.inspect.return_value
    g.inspect.side_effect = lambda *a, **kw: StrongholdAgentController.inspect_point_via_detail(g.owner, *a, **kw)
    ok = fault == "none"
    assert attempt(g) == (ok, not ok)
    g.actor.click.assert_called_once()
    assert g.actor.dismiss_detail_safe.call_count == int(ok)
    assert g.vis.read_detail_panel.call_count == int(ok)
    g.actor.dismiss_detail.assert_not_called()
    g.retry.assert_not_called()


@pytest.mark.parametrize("reason", ["ack_timeout", "unsupported_version_entry", "observe_aborted",
                                    "input_channel_error", "ocr_confirmed_waiting_sync"])
def test_force_recovers_once_per_turn_without_replaying_or_writing_pause(game, reason):
    game.control["force_continue"] = True
    src = game.pf.source
    game.batches.clear()
    b = BackgroundPacketBridge(src, owner=game.owner)
    b.pf.state = game.pf.state
    if reason == "input_channel_error":
        run = Mock(side_effect=InputChannelError("unavailable"))
    elif reason == "observe_aborted":
        run = Mock(return_value={"observe_aborted": True, "actions": []})
    else:
        run = Mock(return_value={"degraded_reason": reason, "degraded": True, "actions": ["sent"]})
    b.pf.execute_rest_turn_packet_fast = run

    def step():
        return b.execute_rest_turn(game.actor.ctrl, {"mode": "auto"}, actor=game.actor, ocr_context=object())

    if reason == "observe_aborted":
        assert "recover_turn" not in step()
        assert "recover_turn" not in step()
    result = step()
    turn = result["recover_turn"]
    assert turn == (b.pf.state.match_epoch, 15)
    assert result["ok"] and not result["paused"]
    assert result["ocr_turn"] is (reason == "ocr_confirmed_waiting_sync")
    assert b.is_rest_turn_ready()[0] and b._paused_timeout_round is None
    assert step()["recover_turn"] == turn
    assert run.call_count == (3 if reason == "observe_aborted" else 1)
    game.owner._pause_control.assert_not_called()
    b.recovery_ready(turn)
    assert not b.recovery_current(turn) and b._last_ready_round == 15
    assert "recover_turn" not in step()
    b.pf.state.is_battle = True
    b._handle_round_or_match_transition([])
    assert b._recovery_turn is None and not b.pf.trace.degraded_reason
    b.pf.state.is_battle = False
    b.pf.state.match_epoch += 1
    b.recovery_ready(turn)
    assert b._last_ready_round is None


def test_force_unknown_entry_keeps_diagnostics_without_claiming_takeover(game):
    game.control["force_continue"] = True
    game.pf.brain = Obj(last_decision={"action": "pause_takeover", "reason_code": "unsupported_version_entry",
                                       "unsupported_entries": ["new"]})
    assert not game.pf._handle_unsupported_version_entry(ValueError("new"), dry_run=False, on_status=game.log.append)
    assert game.pf.brain.last_decision["action"] == "force_continue"
    assert game.pf.brain.last_decision["unsupported_entries"] == ["new"]
    game.owner._pause_control.assert_not_called()
    assert "强制继续" in game.log[-1]


def missing_shop(g, kind="buy", *, changed=True):
    g.control["force_continue"] = True
    g.batches.clear()
    st = g.pf.state
    st._apply_shop_list([dict(slot=4, name="陨星", price=2), dict(slot=5, name="卡达", price=2)])
    if kind == "upgrade":
        st.level = 2
    st.upgrade_cost = 3
    st.refresh_cost = 1
    st.frozen = False
    g.receipt = PendingReceipt(st, kind, slot=4 if kind == "buy" else None)
    frame = st.to_live_screen_state()
    frame.shop_expanded = True
    frame.shop_capacity = 2
    frame.sold_shop_slots = []
    g.vis.read_state.return_value = frame
    if changed:
        if kind == "buy":
            frame.sold_shop_slots = [4]
            frame.shop_cards.pop(4)
            frame.money = 2
            g.vis.scan_bench_slots.return_value.append(Obj(slot=2, occupied=True, occluded=False))
            g.inspect.return_value = replace(g.inspect.return_value, name="陨星")
        elif kind == "refresh":
            frame.money = 3
            frame.shop_cards[5].name = "温蒂"
        elif kind == "freeze":
            frame.frozen = True
        elif kind == "upgrade":
            frame.level += 1
            frame.money = 1
    g.vis.read_money.return_value = frame.money
    return frame


@pytest.mark.parametrize("kind", ["buy", "refresh", "freeze", "upgrade"])
def test_missing_packet_but_successful_shop_action_does_not_forge_a_receipt(game, kind):
    missing_shop(game, kind)
    assert attempt(game) == (False, False)
    tr = game.pf.trace
    assert tr.ocr_receipts_confirmed == 1 and tr.action_acks_received == 0
    assert tr.degraded_reason == "ocr_confirmed_waiting_sync"
    assert game.pf.state.money == 4 and game.pf.state.shop_cards[4]["name"] == "陨星"
    assert game.inspect.call_count == int(kind == "buy")
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("kind", ["buy", "refresh", "freeze", "upgrade"])
def test_unchanged_shop_blocks_only_that_action_after_two_stable_reads(game, kind):
    missing_shop(game, kind, changed=False)
    assert attempt(game) == (False, False)
    assert game.receipt.verified_unchanged
    tr = game.pf.trace
    assert tr.ocr_receipts_confirmed == 0 and tr.ocr_unchanged_skips == 1 and tr.degraded_reason == ""
    assert game.vis.read_state.call_count == 2
    game.retry.assert_not_called()
    game.inspect.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("expected,observed,accept", [(15, 15, True), (15, None, False), (14, 15, False), (14, 14, False)])
@pytest.mark.parametrize("changed", [True, False])
def test_shop_review_requires_complete_matching_double_question_banner(game, expected, observed, accept, changed):
    game.pf.state.round_num = expected
    frame = missing_shop(game, "refresh", changed=changed)
    frame.is_question_round = True
    frame.round_num = observed
    assert attempt(game) == (False, False)
    trace = game.pf.trace
    assert trace.ocr_receipts_confirmed == int(accept and changed)
    assert trace.ocr_unchanged_skips == int(accept and not changed)
    assert game.receipt.verified_unchanged == (accept and not changed)
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("case", ["different_name", "no_slot", "missing_money", "incorrect_debit",
                                   "no_bench", "two_new", "battle", "promo", "old_round", "other_sale",
                                   "rejected", "no_lookup", "overlap", "bad_price", "corrupt", "manual"])
def test_missing_purchase_cannot_use_ambiguous_evidence_or_pause_when_force_enabled(game, case):
    st = missing_shop(game)
    if case == "different_name":
        game.inspect.return_value = replace(game.inspect.return_value, name="伊桑")
    elif case == "no_slot":
        st.sold_shop_slots = []
    elif case == "missing_money":
        st.money = None
    elif case == "incorrect_debit":
        st.money += 1
    elif case == "no_bench":
        game.vis.scan_bench_slots.return_value.pop()
    elif case == "two_new":
        game.vis.scan_bench_slots.return_value.append(Obj(slot=3, occupied=True, occluded=False))
    elif case == "battle":
        st.is_battle = True
    elif case == "promo":
        st.in_promo_pick = True
    elif case == "old_round":
        st.round_num -= 1
    elif case == "other_sale":
        st.shop_cards[5].name = "温蒂"
    elif case == "rejected":
        game.receipt.rejected = True
    elif case == "no_lookup":
        game.control["click_inspect_uncertain"] = False
    elif case == "overlap":
        game.vis.scan_bench_slots.return_value[-1].occluded = True
    elif case == "bad_price":
        game.receipt.shop[4]["price"] = None
    elif case == "corrupt":
        game.vis.read_state.side_effect = ValueError("ocr")
    elif case == "manual":
        def interrupt(*a, **kw):
            game.control["paused"] = True
            return st
        game.vis.read_state.side_effect = interrupt
    assert attempt(game) == (False, False)
    assert game.pf.trace.ocr_receipts_confirmed == 0 and not game.receipt.verified_unchanged
    assert game.pf.trace.degraded_reason == ("manual_paused" if case == "manual" else "ack_timeout")
    assert game.inspect.call_count == int(case == "different_name")
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


def test_missing_purchase_receives_real_confirmation_after_inspection(game):
    missing_shop(game)
    def inspect(*args, **kwargs):
        game.batches.append([sync(629, money=2, bench=[bench("伊桑"), bench("陨星", 2)],
                                  shop_cards=[dict(slot=4, bought=True), dict(slot=5, name="卡达", price=2)])])
        return game.inspect.return_value
    game.inspect.side_effect = inspect
    assert attempt(game) == (True, False)
    assert game.pf.state.money == 2 and game.pf.state.bench_units[2]["name"] == "陨星"
    assert game.pf.trace.degraded_reason == ""
    assert game.pf.trace.ocr_assisted_acks == 1
    game.inspect.assert_called_once()
    game.retry.assert_not_called()


def test_ack_timeout_strict_switch_is_checked_after_inspection(game):
    game.control["force_continue"] = True
    def strict(*args, **kwargs):
        game.control["force_continue"] = False
        return None
    game.inspect.side_effect = strict
    assert attempt(game) == (False, True)
    game.owner._pause_control.assert_called_once()


@pytest.mark.parametrize("board", [True, False])
@pytest.mark.parametrize("fault", ["none", "different", "missing", "unstable", "occluded", "moved"])
def test_equipment_without_new_packet_needs_both_detail_and_empty_source(game, board, fault):
    equipment_review(game, board=board, refill=False)
    game.control["force_continue"] = True
    game.vis.scan_equip_slots.return_value[0].occupied = False
    game.inspect.return_value = replace(game.inspect.return_value, equips=["力量战盔"])
    if fault == "different":
        game.inspect.return_value = replace(game.inspect.return_value, equips=["盾牌"])
    if fault == "missing":
        game.inspect.return_value = replace(game.inspect.return_value, equips=[])
    if fault == "occluded":
        game.vis.scan_equip_slots.return_value[0].occluded = True
    if fault == "moved":
        game.inspect.return_value = replace(game.inspect.return_value, name="陨星")
    if fault == "unstable":
        empty = game.vis.scan_equip_slots.return_value
        game.vis.scan_equip_slots.side_effect = [empty, empty, [Obj(slot=0, occupied=True, occluded=False)]]
    assert attempt(game, retries=0) == (False, False)
    assert game.pf.trace.ocr_receipts_confirmed == int(fault == "none")
    assert game.pf.trace.degraded_reason == ("ocr_confirmed_waiting_sync" if fault == "none" else "ack_timeout")
    assert game.pf.state.equip_bag[0]["name"] == "力量战盔"
    game.owner._pause_control.assert_not_called()
    game.retry.assert_not_called()


def test_no_board_on_ambiguous_first_buy_preserves_block_on_ocr_handoff(game):
    game.batches.clear()
    game.control["force_continue"] = True
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    b.pf.state = game.pf.state
    b.pf._held_shop_actions[4] = (b.pf.state.match_epoch, 15)
    b.pf.execute_rest_turn_packet_fast = Mock(return_value={"degraded_reason": "ack_timeout", "actions": []})
    s = b.execute_rest_turn(game.actor.ctrl, {"mode": "auto"}, actor=game.actor, ocr_context=object())
    assert s["ocr_turn"] and s["blocked_shop"] == (4,)
    assert not s["paused"] and not game.owner._pause_control.called


@pytest.mark.parametrize("case", ["stable", "unreadable", "changed", "cancel", "blocked", "takeover", "not_open",
                                  "late", "became_battle", "no_slot", "lost_connection"])
def test_sale_after_equipment_only_opens_confirmed_closed_drawer(game, case, monkeypatch):
    monkeypatch.setattr("agent.packet_ocr_review.time.sleep", lambda _: None)
    v = game.vis
    v.is_shop_expanded.return_value = False
    v.shop_toggle_expanded.return_value = False
    v.read_equip_replace_cancel.return_value = None
    expanded, closed = (True, True), (True, False)
    v.is_rest_ui_ready_fast.side_effect = [closed, closed, expanded, expanded]
    if case == "unreadable":
        v.shop_toggle_expanded.return_value = None
    if case == "changed":
        v.shop_toggle_expanded.side_effect = [False, True]
    if case == "cancel":
        v.read_equip_replace_cancel.return_value = PixelPoint(0, 0)
    if case == "blocked":
        v.has_facing_prompt.return_value = True
    if case in ("late", "takeover", "became_battle"):
        def on_second(*args):
            if v.shop_toggle_expanded.call_count == 2:
                if case == "takeover":
                    game.control["paused"] = True
                if case == "late":
                    game.batches.append([sync(630, bench=[])])
                if case == "became_battle":
                    game.batches.append([sync(630, is_rest_phase=False, is_battle=True)])
            return False
        v.shop_toggle_expanded.side_effect = on_second
    if case == "not_open":
        v.is_rest_ui_ready_fast.side_effect = [closed, closed, closed]
    if case == "no_slot":
        v.scan_bench_slots.return_value = []
    if case == "lost_connection":
        game.actor.ensure_shop_open.side_effect = InputChannelError("lost")
        with pytest.raises(InputChannelError):
            attempt(game)
    else:
        ok, _ = attempt(game)
        assert ok is (case in {"stable", "late"})
    assert game.actor.ensure_shop_open.call_count == int(case in {"stable", "not_open", "no_slot", "lost_connection"})
    assert game.inspect.call_count == int(case == "stable")
    if case == "stable":
        assert game.inspect.call_args.kwargs["shop_expanded"] is True
        assert game.pf.trace.ocr_receipts_confirmed == 1
    game.retry.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "wrong_item", "extra", "old_slot", "elite", "wrong_name", "other_sale",
                                   "bad_balance", "unrelated_unit"])
def test_r12_replacement_operator_can_bring_its_own_equipment_only(game, fault):
    st = game.pf.state
    if fault == "old_slot":
        st._apply_equip_list([dict(slot=4, name="盾牌")])
    if fault == "other_sale":
        st.bench_units[1]["name"] = "真理"
    game.receipt = PendingReceipt(st, "sell", slot=1)
    gear = [dict(slot=4, name="莱塔尼亚小鼓", elite=fault == "elite")]
    if fault == "wrong_item":
        gear[0]["name"] = "盾牌"
    if fault == "extra":
        gear.append(dict(slot=3, name="盟约之币"))
    name = "艾雅法拉" if fault == "unrelated_unit" else "车尔尼"
    game.batches[:] = [[r15(629, 6 if fault == "bad_balance" else 5, name, equip_bag=gear)]]
    game.inspect.return_value = replace(game.inspect.return_value, name="伊桑" if fault == "wrong_name" else name)
    game.control["force_continue"] = True
    assert attempt(game) == (fault == "none", False)
    assert game.pf.trace.ocr_receipts_confirmed == int(fault == "none")
    assert game.inspect.call_count == int(fault in {"none", "wrong_name"})
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


def _drag_review(game, kind="deploy", *, moved=False):
    game.batches.clear()
    game.control["force_continue"] = True
    game.pf._probe_live_frame_ui = Mock(return_value=(True, False))
    game.vis.read_money.return_value = 4
    game.inspect.return_value = DetailPanelReading(
        name="纯烬艾雅法拉", kind="operator", confidence=1., panel_opened=True)
    st = game.pf.state
    name = game.inspect.return_value.name
    src, dst = (3, 2), (5, 3)
    st.bench_units = {1: bench(name)} if kind == "deploy" else {}
    st.board_units = {} if kind == "deploy" else {src: {"name": name, "facing": "right"}}
    rt = PendingReceipt(st, "bench" if kind == "recall" else "layout",
                        slot=1 if kind != "move" else None, origin=src if kind != "deploy" else None,
                        target=dst if kind != "recall" else None, name=name)
    game.receipt = rt
    full = (kind == "deploy" and not moved) or (kind == "recall" and moved)
    game.vis.scan_bench_slots.return_value = [Obj(slot=1, occupied=full, occluded=False)]
    game.vis.scan_board.return_value = Obj(
        patches={src: None, dst: None}, overlaps={},
        scores={} if full else {dst if moved else src: 0.81},
    )
    return rt


def _drag_attempt(game, retries=1):
    return game.pf._wait_ack_with_retry(
        628, "移动", game.retry, retries=retries, receipt=game.receipt,
        stop_event=game.stop, on_status=game.log.append, pause_on_timeout=True,
        facing_target=None if game.receipt.kind == "bench" else (5, 3, "up"),
    )


@pytest.mark.parametrize("kind", ["deploy", "move", "recall"])
@pytest.mark.parametrize("retries", [0, 1])
def test_missing_movement_update_confirms_destination_without_replaying_or_inventing_ack(game, kind, retries):
    rt = _drag_review(game, kind, moved=True)
    assert _drag_attempt(game, retries) == (False, False)
    game.retry.assert_not_called()
    game.inspect.assert_called_once()
    game.owner._pause_control.assert_not_called()
    assert game.inspect.call_args.args[3] == (PixelPoint(315, 482) if kind == "recall" else PixelPoint(660, 291))
    assert game.pf.state.last_seq == 628 and game.pf.state.bench_units == rt.bench
    assert game.pf.state.board_units == rt.board and game.pf.trace.ocr_receipts_confirmed == 1
    assert not any(m.startswith("[抓包重试]") for m in game.log)
    assert game.pf.trace.degraded_reason == "ocr_confirmed_waiting_sync"


@pytest.mark.parametrize("kind", ["deploy", "move", "recall"])
def test_missing_move_retries_once_only_after_confirming_original_name_and_vacant_destination(game, kind):
    _drag_review(game, kind)
    game.retry.side_effect = lambda: game.batches.append([sync(629, is_battle=True)])
    assert _drag_attempt(game) == (False, False)
    game.inspect.assert_called_once()
    assert game.inspect.call_args.args[3] == (PixelPoint(315, 482) if kind == "deploy" else PixelPoint(660, 291))
    game.retry.assert_called_once()
    assert any("仍在原位" in message for message in game.log)
    retries = [i for i, message in enumerate(game.log) if message.startswith("[抓包重试]")]
    assert len(retries) == 1
    assert retries[0] > next(i for i, message in enumerate(game.log) if "仍在原位" in message)
    assert game.pf.trace.degraded_reason == "phase_changed"


@pytest.mark.parametrize("fault", [
    "no_patch", "overlap", "both", "neither", "occluded", "name", "changed", "money",
    "stale_round", "off", "manual", "wheel", "new_packet", "summon", "no_retries",
])
def test_missing_movement_refuses_uncertain_drag(game, fault):
    rt = _drag_review(game)
    board = game.vis.scan_board.return_value
    slot = game.vis.scan_bench_slots.return_value[0]
    if fault == "no_patch":
        board.patches.clear()
    elif fault == "overlap":
        board.overlaps[rt.target] = "equip"
    elif fault == "both":
        board.scores[rt.target] = .89
    elif fault == "neither":
        slot.occupied = False
    elif fault == "occluded":
        slot.occluded = True
    elif fault == "name":
        game.inspect.return_value = replace(game.inspect.return_value, name="艾雅法拉")
    elif fault == "changed":
        def changed(*a, **kw):
            slot.occupied = False
            board.scores[rt.target] = .88
            return game.inspect.return_value
        game.inspect.side_effect = changed
    elif fault == "money":
        game.vis.read_money.return_value = 3
    elif fault == "stale_round":
        game.vis.read_state.return_value.round_num = 14
    elif fault == "off":
        game.control["click_inspect_uncertain"] = False
    elif fault == "manual":
        game.inspect.side_effect = lambda *a, **kw: game.control.update(paused=True) or game.inspect.return_value
    elif fault == "wheel":
        game.vis.has_facing_prompt.return_value = True
    elif fault == "new_packet":
        game.batches.append([sync(629, money=2)])
    elif fault == "summon":
        game.pf.state.summon_board_cells[rt.target] = {"name": "打字机"}
    assert _drag_attempt(game, 0 if fault == "no_retries" else 1) == (False, False)
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()
    assert game.pf.trace.ocr_receipts_confirmed == 0
    assert game.inspect.call_count == int(fault in {"name", "changed", "manual"})


def _closed_move_review(game, monkeypatch, kind, moved):
    monkeypatch.setattr("agent.packet_ocr_review.time.sleep", lambda *_: None)
    _drag_review(game, kind, moved=moved)
    game.vis.is_shop_expanded.return_value = False
    game.vis.shop_toggle_expanded.return_value = False
    game.vis.read_equip_replace_cancel.return_value = None

    def drawer():
        return game.actor.ensure_shop_open.called and not game.actor.ensure_shop_closed.called

    game.pf._probe_live_frame_ui.side_effect = lambda: (drawer(), False)
    game.vis.is_rest_ui_ready_fast.side_effect = lambda *a, **kw: (True, drawer())
    return Obj(shop_expanded=False, width=1280, height=720)


def test_delayed_deploy_ack_while_closing_after_ocr_suppresses_the_second_drag(game, monkeypatch):
    live = _closed_move_review(game, monkeypatch, "deploy", moved=False)
    rt = game.receipt

    def receive_ack(_expanded):
        game.batches.append([sync(629, bench=[], units=[field(rt.name, col=5, row=3)])])

    game.actor.ensure_shop_closed.side_effect = receive_ack
    result = game.pf._wait_ack_with_retry(
        628, "上场", game.retry, retries=1, receipt=rt, stop_event=game.stop, on_status=game.log.append,
        pause_on_timeout=True, live_state=live, facing_target=(5, 3, "up"),
    )
    assert result == (True, False)
    game.actor.ensure_shop_open.assert_called_once_with(False)
    game.actor.ensure_shop_closed.assert_called_once_with(True)
    game.retry.assert_not_called()
    assert game.pf.state.board_units[rt.target]["name"] == rt.name
    assert not game.pf.trace.degraded_reason


def test_detail_move_late_board_update_prevents_replaying_and_resumes_packet(game):
    rt = _drag_review(game)
    def late(*args, **kwargs):
        game.batches.append([sync(629, bench=[], units=[field(rt.name, col=5, row=3)])])
        return game.inspect.return_value
    game.inspect.side_effect = late
    assert _drag_attempt(game) == (True, False)
    assert game.pf.state.board_units[rt.target]["name"] == rt.name
    assert game.pf.trace.ocr_assisted_acks == 1
    assert any("继续抓包托管" in m for m in game.log)
    assert not any(m.startswith("[抓包重试]") for m in game.log)
    assert game.pf.trace.degraded_reason == ""
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("yield_first", [False, True])
def test_onnx_buffer_and_deploy_get_live_ocr_without_a_second_drag(game, yield_first):
    rt = _drag_review(game, moved=True)
    pf = game.pf
    pf.brain = Mock()
    pf.brain.plan_board_deployment.return_value = [
        Obj(col=5, row=3, facing="right", unit=Obj(name=rt.name, elite=False))]
    pf._build_onnx_roster_and_meta = Mock(return_value=([], {}))
    pf._extract_legal_tiles_from_brain = Mock(return_value=set())
    pf._probe_live_frame_ui.side_effect = lambda: (
        not game.actor.ensure_shop_closed.called or game.actor.ensure_shop_open.called, False
    )
    game.vis.is_rest_ui_ready_fast.side_effect = lambda *a, **kw: (True, pf._probe_live_frame_ui()[0])
    game.vis.is_shop_expanded.return_value = False
    game.vis.shop_toggle_expanded.return_value = False
    game.vis.read_equip_replace_cancel.return_value = None
    pf._execute_packet_board_reposition_gesture = Mock()
    pf._deploy_packet_bench = Mock(return_value=rt)
    if yield_first:
        pf.state.board_units = {(5, 3): {"name": "伊桑", "facing": "right"}}
        pf._pick_vacant_buffer_cell_for_unit = Mock(return_value=(3, 2))
        game.vis.scan_board.return_value.scores = {(3, 2): 0.9}
        game.inspect.return_value = replace(game.inspect.return_value, name="伊桑")
    screen = Obj(is_rest_phase=True, is_ready=False, width=1280, height=720, shop_expanded=True)
    _, ok = pf._deploy_onnx_board_packet_fast(screen, [], dry_run=False, on_status=game.log.append)
    assert not ok and pf.trace.degraded_reason == "ocr_confirmed_waiting_sync"
    assert pf._execute_packet_board_reposition_gesture.call_count == int(yield_first)
    assert pf._deploy_packet_bench.call_count == int(not yield_first)
    game.actor.ensure_shop_closed.assert_called_once_with(True)
    game.actor.ensure_shop_open.assert_called_once_with(False)
    game.inspect.assert_called_once()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("kind", ["deploy", "move", "recall"])
@pytest.mark.parametrize("moved,retries", [(False, 1), (True, 1), (True, 0)])
def test_closed_move_after_equip_checks_drawer_and_uses_fresh_geometry(game, monkeypatch, kind, moved, retries):
    live = _closed_move_review(game, monkeypatch, kind, moved)
    v = game.vis
    retried = []

    def retry():
        retried.append(live.shop_expanded)
        game.batches.append([sync(629, is_battle=True)])

    ok, paused = game.pf._wait_ack_with_retry(
        628, "换位", retry, retries=retries, receipt=game.receipt,
        stop_event=game.stop, on_status=game.log.append, pause_on_timeout=True,
        live_state=live, facing_target=None if kind == "recall" else (5, 3, "up"),
    )
    assert not ok and not paused
    game.actor.ensure_shop_open.assert_called_once_with(False)
    assert v.shop_toggle_expanded.call_count == 2
    game.actor.aim_on_tile.assert_not_called()
    game.actor.dismiss_detail_safe.assert_not_called()
    game.inspect.assert_called_once()
    assert game.inspect.call_args.kwargs["shop_expanded"] is True
    assert retried == ([] if moved else [False])
    assert game.actor.ensure_shop_closed.call_count == int(not moved)
    assert game.pf.trace.ocr_receipts_confirmed == int(moved)
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("condition", [
    "unreadable", "changed", "wheel", "blocked", "money", "round", "late", "manual", "queued",
    "drift", "not_open", "disabled", "new_battle", "disconnect",
])
def test_closed_move_never_opens_over_ambiguous_or_stale_screen(game, monkeypatch, condition):
    monkeypatch.setattr("agent.packet_ocr_review.time.sleep", lambda *_: None)
    _drag_review(game, "move", moved=True)
    game.pf._probe_live_frame_ui.return_value = (False, False)
    v = game.vis
    v.is_rest_ui_ready_fast.return_value = (True, False)
    v.is_shop_expanded.return_value = False
    v.read_equip_replace_cancel.return_value = None
    v.shop_toggle_expanded.return_value = False
    if condition == "unreadable":
        v.shop_toggle_expanded.return_value = None
    elif condition == "changed":
        v.shop_toggle_expanded.side_effect = [False, True]
    elif condition == "wheel":
        v.has_facing_prompt.return_value = True
    elif condition == "blocked":
        v.read_equip_replace_cancel.return_value = PixelPoint(22, 11)
    elif condition == "money":
        v.read_money.return_value = 0
    elif condition == "round":
        v.read_state.return_value.round_num = 14
    elif condition == "disabled":
        game.control["click_inspect_uncertain"] = False
    elif condition in ("late", "manual", "queued", "drift", "new_battle"):
        def second_read(*args):
            if v.shop_toggle_expanded.call_count == 2:
                if condition == "manual":
                    game.control["paused"] = True
                elif condition == "queued":
                    game.control["pending_commands"] = [{"cmd": "click_ready"}]
                elif condition == "new_battle":
                    game.batches.append([sync(629, is_rest_phase=False, is_battle=True)])
                elif condition == "drift":
                    game.batches.append([sync(629, money=3)])
                else:
                    game.batches.append([sync(629, units=[field(game.receipt.name, col=5, row=3)])])
            return False
        v.shop_toggle_expanded.side_effect = second_read
    if condition == "disconnect":
        game.actor.ensure_shop_open.side_effect = InputChannelError("lost")
        with pytest.raises(InputChannelError):
            _drag_attempt(game)
    else:
        ok, paused = _drag_attempt(game)
        assert not paused and ok is (condition == "late")
    assert game.actor.ensure_shop_open.call_count == int(condition in ("not_open", "disconnect"))
    game.actor.aim_on_tile.assert_not_called()
    game.actor.dismiss_detail_safe.assert_not_called()
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("race", ["ack", "manual", "wrong_zoom", "wrong_round"])
def test_recheck_after_opening_before_any_point_or_drag(game, monkeypatch, race):
    monkeypatch.setattr("agent.packet_ocr_review.time.sleep", lambda *_: None)
    _drag_review(game, "move")
    v = game.vis
    v.is_shop_expanded.return_value = False
    v.shop_toggle_expanded.return_value = False
    v.read_equip_replace_cancel.return_value = None
    v.is_rest_ui_ready_fast.return_value = (True, False)
    game.pf._probe_live_frame_ui.return_value = (False, False)

    def opened(_):
        game.pf._probe_live_frame_ui.return_value = (True, False)
        if race != "wrong_zoom":
            v.is_rest_ui_ready_fast.return_value = (True, True)
        if race == "manual":
            game.control["paused"] = True
        elif race == "ack":
            game.batches.append([sync(629, units=[field(game.receipt.name, col=5, row=3)])])
        elif race == "wrong_round":
            v.read_state.return_value.round_num = 14

    game.actor.ensure_shop_open.side_effect = opened
    assert _drag_attempt(game) == (race == "ack", False)
    game.actor.ensure_shop_open.assert_called_once_with(False)
    game.actor.aim_on_tile.assert_not_called()
    game.inspect.assert_not_called()
    game.retry.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("case", [
    "ok", "bench", "wrong_target", "new_name", "previous_slot", "different_item", "same_item",
    "wrong_elite", "missing_detail", "other_slot", "other_seat", "different_round", "incremental",
    "other_money", "rejected", "stale", "battle", "spectating", "promotion", "missing_bench",
])
def test_r14_equip_slot_refilled_requires_item_on_the_same_recipient(game, case):
    # 23:40:35, the backpack never contained an empty slot between two 306 snapshots.
    s = game.pf.state
    on_bench = case == "bench"
    target = {"name": "隐德来希", "elite": True, "equips": [], "equip_items": []}
    if on_bench:
        target.update(slot=1)
    else:
        target.update(col=2, row=2)
    def row(n, unit, item):
        return r15(n, 9, "", round_num=14, my_seat=2, seat=2,
                   units=[] if on_bench else [unit], bench=[unit] if on_bench else [],
                   equip_bag=[{"slot": 0, "name": item, "kind": "equipment", "elite": False}],
                   shop_cards=[], in_promo_pick=False)
    s.apply_event(row(630, target, "奥术法阵"))
    receipt = PendingReceipt(s, "equip", slot=0, recipient=1 if on_bench else (2, 2))
    changed = dict(target, equips=["奥术法阵"], equip_items=[{"name": "奥术法阵", "elite": False}])
    if case == "wrong_target":
        changed["col"] = 3
    if case == "new_name":
        changed["name"] = "佩佩"
    if case == "previous_slot":
        changed = target
    if case == "different_item":
        changed["equips"] = ["萨尔贡浓茶"]
    if case == "wrong_elite":
        changed["equip_items"][0]["elite"] = True
    if case == "missing_detail":
        changed["equip_items"] = []
    ev = row(631, changed, "奥术法阵" if case == "same_item" else "盟约之币")
    if case == "other_slot":
        ev.payload["equip_bag"].append({"slot": 3, "name": "萨尔贡浓茶"})
    if case == "other_seat":
        ev.payload["seat"] = 3
    if case == "different_round":
        ev.payload["round_num"] = 15
    if case == "incremental":
        ev.payload["incremental"] = True
    if case == "other_money":
        ev.payload["money"] = 8
    if case == "battle":
        ev.payload["is_battle"] = True
    if case == "promotion":
        ev.payload["in_promo_pick"] = True
    if case == "missing_bench":
        del ev.payload["bench"]
    s.apply_event(ev)
    if case == "spectating":
        s.is_spectating = True
    if case == "stale":
        s.match_epoch += 1
    if case == "rejected":
        receipt.rejected = True
    assert receipt.matches(ev, s) == (case in ("ok", "bench"))


@pytest.mark.parametrize("fault", [
    "ok", "duplicate", "changed", "manual", "pending", "stop", "disabled", "battle", "stale",
    "ready", "turn", "spectating", "rejected", "no_item", "shop", "decision", "unknown",
])
def test_r14_hold_only_unconfirmed_item_without_replaying(game, fault):
    pf = game.pf
    s = pf.state
    game.control["force_continue"] = fault != "disabled"
    s.equip_bag = {} if fault == "no_item" else {0: {"name": "多功能补剂"}}
    s.round_num, s.money = 14, 6
    pending = PendingReceipt(s, "equip", slot=0, recipient=(3, 1))
    if fault == "manual":
        game.control["paused"] = True
    if fault == "pending":
        game.control["pending_commands"] = ["stop"]
    if fault == "stop":
        game.stop.set()
    if fault == "changed":
        s.money = 1
    if fault == "shop":
        s.shop_cards[2] = {"name": "佩佩"}
    if fault == "stale":
        s.match_epoch += 1
    if fault == "turn":
        s.round_num = 15
    if fault == "unknown":
        s.roster_known = False
    if fault == "battle":
        s.is_battle = True
    if fault == "ready":
        s.is_ready = True
    if fault == "spectating":
        s.is_spectating = True
    if fault == "decision":
        s.decision_active = True
    if fault == "rejected":
        pending.rejected = True
    if fault == "duplicate":
        pf._held_equip_slots[0] = (s.match_epoch, 14)
    pf.trace.degraded_reason = "ack_timeout"
    assert pf._hold_uncertain_equip(pending, game.stop) == (fault == "ok")
    if fault == "ok":
        assert not pf.trace.degraded_reason and pf._held_equip_slots == {0: (s.match_epoch, 14)}
    game.actor.click_ready.assert_not_called()
    game.owner._pause_control.assert_not_called()


def test_r14_confirm_next_economy_action_instead_of_forcing_ready(game):
    pf = game.pf
    pf.source.open = Mock()
    s = pf.state
    game.control["force_continue"] = True
    game.batches.clear()
    s.round_num, s.money, s.level, s.shop_expanded = 14, 6, 6, True
    s.equip_bag = {0: {"name": "多功能补剂"}}
    pf.project_to_controller.side_effect = lambda **kw: Obj(
        is_rest_phase=True, is_ready=False, in_promo_pick=False,
        round_num=14, money=s.money, level=6, shop_expanded=True)
    pf.brain = Mock(is_alphaark=True)
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._reposition_alphaark_board_packet_fast = Mock(side_effect=lambda st, *a, **kw: (st, True, False))
    steps = []
    def choose(seat, st, **kw):
        steps.append((st.money, set(kw["rejected_equips"])))
        kind = ["equip", "buy", "end"][len(steps)-1]
        return Obj(kind=kind, raw={}, slot=0, label=kind)
    pf.brain.decide.side_effect = choose
    pf._execute_alphaark_choice = Mock(side_effect=lambda c, *a, **kw: (
        True, PendingReceipt(s, c.kind, slot=0, recipient=(3, 1))))
    def wait(*args, receipt, **kw):
        if receipt.kind == "equip":
            pf.trace.degraded_reason = "ack_timeout"
            return False, False
        s.money -= 1
        return True, False
    pf._wait_ack_with_retry = Mock(side_effect=wait)
    result = pf.execute_rest_turn_packet_fast({"mode": "auto", "auto_ready": False,
                                               "max_actions_per_round": 4}, stop_event=game.stop)
    assert steps == [(6, set()), (6, {(0, None)}), (5, {(0, None)})]
    assert result["ok"] and not result["ready_clicked"] and result["waiting_for_ready"]
    assert pf._execute_alphaark_choice.call_count == 2
    pf.brain.record.assert_not_called()
    pf.brain.apply_shadow_action.assert_called_once()
    game.actor.click_ready.assert_not_called()
    game.owner._pause_control.assert_not_called()


@pytest.mark.parametrize("case", [
    "cancel", "question", "wrong_seat", "wrong_turn", "teammate", "new_match",
    "ready", "battle", "spectating", "unrelated_lock",
])
def test_r15_only_local_cancel_unlocks_ocr_and_not_sale(game, case):
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    s = b.pf.state
    s.round_num, s.my_seat, s.is_rest_phase = 15, 2, True
    b._seen_match_epoch = s.match_epoch
    b._last_ready_round = 15
    b._last_ready_ts = 88.0
    token = "?" if case == "question" else 14 if case == "unrelated_lock" else 15
    game.owner._finish_only_round = token
    game.owner._alpha_ready_submitted_round = token
    game.owner._alpha_ready_retry_round = token
    game.owner._alpha_offer_sale_round = token
    ev = sync(42, source_msg=310 if case == "teammate" else 307, is_ready=case == "ready",
              my_seat=1 if case == "wrong_seat" else 2,
              round_num=14 if case == "wrong_turn" else 15)
    s.is_ready = case == "ready"
    s.is_battle = case == "battle"
    s.is_spectating = case == "spectating"
    if case == "new_match":
        s.match_epoch += 1
    b._handle_round_or_match_transition([ev])
    expected = None if case in ("cancel", "question") else token
    assert game.owner._finish_only_round == game.owner._alpha_ready_submitted_round == expected
    assert game.owner._alpha_ready_retry_round == expected
    assert game.owner._alpha_offer_sale_round == token
    if case in ("cancel", "question"):
        assert b._last_ready_round is None and b._last_ready_ts == 0
    game.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("r", [14, 15])
def test_coop_boss_waits_for_real_board_instead_of_ending_prep_on_transition(game, r):
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir

    # Run the real panel detector with an actual viewport, including the plain transition frame.
    game.vis.geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    s = b.pf.state
    s.mode_id, s.round_num, s.my_seat = "mode_multi_abyss", r, 2
    s.is_rest_phase = s.roster_known = True
    frame = np.ones((720, 1280, 3), dtype=np.uint8)
    game.vis.is_rest_ui_ready_fast.return_value = (False, False)
    for t in (100., 118., 142.):
        assert b.check_client_ui_gate(frame, game.vis, clock_fn=lambda: t) == (False, "waiting_client_rest_ui")
    assert b._ui_confirmed_round is None and b._observe_abort_count == 0
    game.vis.is_rest_ui_ready_fast.return_value = (True, True)
    assert b.check_client_ui_gate(frame, game.vis, clock_fn=lambda: 144.) == (True, "ui_and_shop_ready")
    assert b._ui_confirmed_round == r
    assert b.pf._classic_drawer_turn is None
    game.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("phase", ["battle_start", "battle_result", "stale_result"])
def test_game_end_does_not_resume_skip_offer_on_the_result_page(game, phase):
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    s = b.pf.state
    s.mode_id, s.round_num, s.my_seat = "mode_multi_abyss", 15, 2
    s.is_rest_phase = s.roster_known = s.in_promo_pick = True
    ev = PacketEvent(seq=44, ts=12., kind="battle_result" if phase == "stale_result" else phase,
                     payload=dict(source_msg=302, round_num=14 if phase == "stale_result" else 15))
    s.apply_event(ev)
    if phase == "stale_result":
        assert s.in_promo_pick and b.is_rest_turn_ready()[0]
    else:
        assert not s.in_promo_pick and not s.is_rest_phase
        if phase == "battle_start":
            s.apply_event(PacketEvent(seq=45, ts=14., kind="battle_result",
                                      payload=dict(phase="result", source_msg=302, round_num=15)))
        s.apply_event(sync(46, source_msg=310, is_rest_phase=False, round_num=15, my_seat=2))
        assert not b.is_rest_turn_ready()[0]


@pytest.mark.parametrize("kind,locks", [
    ("layout", ("board",)), ("bench", ("board",)), ("sell", ("bench",)),
    ("sell_board", ("board",)), ("equip", ("equip_bag",)), ("sell_equip", ("equip_bag",)),
    ("buy", ()), ("refresh", ()), ("observe_aborted", ()), ("input_channel_error", ()),
])
def test_coop_recovery_remembers_which_action_not_to_repeat(game, kind, locks):
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    s = b.pf.state
    s.mode_id, s.my_seat, s.round_num = "mode_multi_abyss", 3, 8
    s.board_units[(1, 1)] = dict(name="佩佩")
    s.is_rest_phase = s.roster_known = True
    game.control["force_continue"] = True
    turn = (s.match_epoch, s.round_num)
    reason = kind if kind in ("input_channel_error", "observe_aborted") else "ack_timeout"
    if kind in ("buy", "refresh"):
        b.pf._held_shop_actions[4] = turn
    for data in ({"failed_kind": kind}, {"actions": []}):
        res = b._recover_turn(turn, reason, data)
        assert res["recovery_locks"] == locks
        assert res["ocr_turn"] == (kind != "input_channel_error")
        assert res["blocked_shop"] == ((4,) if kind in ("buy", "refresh") else ())
        assert not res["ready_clicked"] and not res["paused"]
    s.is_battle = True
    b._handle_round_or_match_transition([])
    assert not b.recovery_current(turn)
    assert not b._recovery_kind


@pytest.mark.parametrize("case", [
    "ok", "different", "cancelled", "late", "blocked", "paused", "manual", "stop",
    "no-retry", "missing", "no-ack", "seat", "wallet", "phase", "already",
])
def test_only_finish_unpaid_selected_tile_once(game, monkeypatch, case):
    g = game
    missing_shop(g, changed=False)
    st = g.pf.state
    st.my_seat = 2
    g.receipt = PendingReceipt(st, "buy", slot=4)
    g.receipt.confirm_sent = case == "already"
    g.vis.has_detail_panel.return_value = True
    done = r15(629, 2, "伊桑", my_seat=2, seat=2,
               shop_cards=[dict(slot=4, name="陨星", bought=True), dict(slot=5, name="卡达")],
               bench=[bench("伊桑"), bench("陨星", 2)])
    button = PixelPoint(850, 680)
    reads = []

    def probe(r, **kwargs):
        reads.append(r.slot)
        if len(reads) == 2:
            if case == "late":
                g.batches.append([done])
            if case == "cancelled":
                return None
            if case == "different":
                return PixelPoint(690, 680)
            if case == "wallet":
                st.money = 2
            if case == "seat":
                st.my_seat = 3
            if case == "phase":
                st.is_battle = True
            if case == "stop":
                g.stop.set()
            if case in ("manual", "paused", "blocked"):
                g.control.update(paused=case == "paused", pending_commands=[1] if case == "manual" else [],
                                 click_inspect_uncertain=case != "blocked")
        return None if case == "missing" else button
    monkeypatch.setattr("agent.packet_ocr_review.pending_buy_button", probe)
    if case == "ok":
        g.pf.actor.click.side_effect = lambda *_: g.batches.append([done])
    ok, _ = attempt(g, retries=0 if case == "no-retry" else 1)
    assert ok == (case in ("ok", "late"))
    assert g.pf.actor.click.call_count == int(case in ("ok", "no-ack"))
    assert g.pf.trace.ocr_assisted_acks == int(case == "ok")
    if case == "no-ack":
        assert g.receipt.confirm_sent and st.money == 4
    g.retry.assert_not_called()


@pytest.mark.parametrize("case", [
    "ok", "after-status", "different-seat", "earlier", "partial", "teammate", "unheld",
    "no-bag", "stale", "promo", "observing", "uncertain", "wallet", "level", "title",
    "sell", "paused", "commands", "error", "no-roster", "no-buttons", "battle",
    "cached-layout", "unknown", "ack-ok", "ack-no-marker", "ack-cached", "ack-no-replace",
    "ack-uncertain-action", "ack-wrong-seat", "ack-promo", "ack-wrong-event",
    "ack-unknown", "ack-followed-by-partial", "ack-bad-seq", "ack-old", "ack-wallet",
])
def test_handoff_requires_complete_local_inventory_and_matching_screen(game, case):
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    st = b.pf.state
    st.mode_id, st.my_seat, st.round_num = "mode_multi_abyss", 2, 15
    st.is_rest_phase = st.roster_known = True
    st.last_seq = 775
    turn = st.match_epoch, 15
    game.control.update(force_continue=True, paused=case == "paused",
                        pending_commands=["stop"] if case == "commands" else [])
    if case != "unheld":
        b.pf._held_shop_actions[4] = turn
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "sell" if case == "sell" else "buy"})
    ev = r15(774 if case == "earlier" else 779, 14, "镜匠", my_seat=2, seat=1 if case == "different-seat" else 2,
             units=[], equip_bag=[], shop_cards=[dict(slot=0, name="人事部记录", kind="equipment", price=3)],
             source_msg=310 if case == "teammate" else 306, incremental=case == "partial",
             error=case == "error", roster_known=case != "no-roster",
             inventory_observed=case not in ("cached-layout", "ack-cached"))
    if case.startswith("ack-"):
        ev = replace(ev, kind="round_sync" if case == "ack-wrong-event" else "action_ack",
                     seq=774 if case == "ack-old" else ev.seq)
        ev.payload.update(source_msg=354, replace_shop=case != "ack-no-replace",
                          ack_seq=None if case == "ack-bad-seq" else 73,
                          action="receipt" if case == "ack-uncertain-action" else "buy",
                          seat=1 if case == "ack-wrong-seat" else 2,
                          in_promo_pick=case == "ack-promo")
        if case == "ack-no-marker":
            del ev.payload["inventory_observed"]
    if case in ("unknown", "ack-unknown"):
        ev.payload["unknown_ids"] = {"chess_ids": [999999]}
    if case == "no-bag":
        del ev.payload["equip_bag"]
    b.pf._consume_events([ev])
    b._handle_round_or_match_transition([ev])
    if case == "after-status":
        b._handle_round_or_match_transition([sync(780, source_msg=310, my_seat=2, round_num=15)])
    if case == "ack-followed-by-partial":
        b._handle_round_or_match_transition([sync(780, source_msg=306, money=14, round_num=15)])
    if case == "stale" and b._recovery_sync_at is not None:
        b._recovery_sync_at -= 12
    frame = st.to_live_screen_state()
    frame.shop_expanded = case != "no-buttons"
    frame.in_promo_pick = case == "promo"
    frame.is_battle = case == "battle"
    if case == "observing":
        st.is_spectating = True
    if case in ("wallet", "ack-wallet"):
        frame.money += 1
    if case == "level":
        frame.level -= 1
    if case == "uncertain":
        frame.uncertain_shop_slots = [0]
    if case == "title":
        frame.shop_cards[0].name = "盟约之币"
    b.pf.project_to_controller = Mock()
    accept = case in ("ok", "after-status", "ack-ok")
    assert b.resume_from_ocr(turn, frame) == accept
    assert b.pf.project_to_controller.call_count == int(accept)
    if accept:
        assert b.pf._held_shop_actions[4] == turn
        assert not b.recovery_current(turn) and not b.resume_from_ocr(turn, frame)


@pytest.mark.parametrize("packet_round,screen_round,is_q,expected", [
    (15, None, True, 14),
    (15, 15, True, 14),
    (14, None, True, None),
    (14, 14, False, 14),
    (13, None, True, None),
])
def test_recovery_seat_hp_handles_r15_single_question_mark(game, packet_round, screen_round, is_q, expected):
    b = BackgroundPacketBridge(game.pf.source, owner=game.owner)
    st = b.pf.state
    ev = sync(
        700, source_msg=306, mode_id="mode_multi_abyss", my_seat=1, seat=1,
        round_num=packet_round, hp=14, level=5, money=8, is_rest_phase=True,
        roster_known=True, inventory_observed=True, units=[], bench=[], equip_bag=[], shop_cards=[],
    )
    b.pf._consume_events([ev])
    turn = (st.match_epoch, packet_round)
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "layout", "actions": []})
    screen = st.to_live_screen_state()
    screen.round_num = screen_round
    screen.is_question_round = is_q
    screen.hp = 50
    with b.suspend_projection_for_ocr():
        assert b.recovery_seat_hp(turn, screen) == expected


def test_backup_operator_level_rules_include_reserve_sniper_medic_and_tulip():
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.vision import StrongholdVision

    data_dir = resolve_data_dir()
    vis = StrongholdVision(StrongholdGeometry(data_dir, roi_config_path=None), data_dir)
    assert vis._op_level_conflicts == set()
    for op_name in ("预备干员-狙击", "预备干员-后勤", "Tulip", "郁金香"):
        assert vis.get_operator_level_rule(op_name) == (1, 60)
    assert vis.get_operator_level_rule("甄选干员") is None
    assert vis.get_operator_level_rule("表外未知新干员XYZ") is None
