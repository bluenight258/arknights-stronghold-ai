"""The packet controller must distinguish a pre-input price conflict from missing ACKs."""
from contextlib import nullcontext
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_policy import AlphaArkPriceMismatch
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import PacketFastController


@pytest.fixture
def game(monkeypatch):
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    packets = []
    status = PacketIngestStatus(state="active_plaintext", source_kind="live")
    source = Obj(open=lambda: None, poll_events=lambda timeout: packets.pop(0) if packets else [],
                 status=lambda: status, source_kind="live")
    ctrl = Mock()
    job = ctrl.post_screencap.return_value.wait.return_value
    job.succeeded = True
    job.get.return_value = np.ones((720, 1280, 3), np.uint8)
    actor = Mock(ctrl=ctrl, k=0.9, w=1280, h=720, dry_run=False)
    vis = Mock()
    vis.has_detail_panel.return_value = vis.has_facing_prompt.return_value = False
    vis.is_rest_ui_ready_fast.return_value = (True, True)
    vis.same_frame_ocr.side_effect = lambda *args: nullcontext()
    control = dict(paused=False, force_continue=True, pending_commands=[])
    owner = Obj(vision=vis, read_manual_control=lambda: dict(control))
    seat = Obj(unknown_board=[], state={"round": 8})
    brain = Obj(is_alphaark=True, observe=Mock(return_value=seat), decide=Mock())
    pf = PacketFastController(source, owner=owner, brain=brain, actor=actor, mapper=Obj())
    pf.state.round_num = 8
    pf.state.is_rest_phase = True
    pf.state.money = 4
    pf.state.board_units[(2, 0)] = {"name": "陨星"}
    pf.state._apply_shop_list([dict(slot=4, name="至简", price=1)])
    pf.project_to_controller = lambda **kw: pf.state.to_live_screen_state()
    pf._receipt_context = Obj()
    pf._wait_for_ack_or_delta = Mock(return_value=True)
    screen = pf.state.to_live_screen_state()
    vis.read_state.return_value = screen
    brain.decide.side_effect = AlphaArkPriceMismatch(4, "至简", 1, 0)
    logs = []

    def run(**kwargs):
        result = pf.execute_rest_turn_packet_fast(kwargs, on_status=logs.append)
        actor.buy_shop_card.assert_not_called()
        actor.click.assert_not_called()
        return result

    return Obj(pf=pf, control=control, actor=actor, screen=screen, vis=vis, seat=seat,
               packets=packets, brain=brain, status=status, logs=logs, run=run)


@pytest.mark.parametrize("name,observed,expected", [("至简", 1, 0), ("寒檀", 3, 2), ("渡桥", 0, 1)])
def test_confirmed_conflict_ends_procurement_only_after_two_reads(game, name, observed, expected):
    g = game
    g.pf.state.shop_cards[4].update(name=name, price=observed)
    g.screen.shop_cards[4].name = name
    g.screen.shop_cards[4].price = observed
    g.brain.decide.side_effect = AlphaArkPriceMismatch(4, name, observed, expected)
    result = g.run()
    assert result["ready_clicked"] and not result["observe_aborted"]
    assert result["actions"] == ["准备就绪"]
    assert g.pf.trace.ocr_calls == 2
    g.actor.click_ready.assert_called_once()
    assert len([s for s in g.logs if "强制继续" in s]) == 1
    assert g.pf.state.shop_cards[4]["price"] == observed and g.pf.state.money == 4
    g.brain.decide.assert_called_once()


@pytest.mark.parametrize("mode", [{"mode": "single"}, {"auto_ready": False}, {"pause_before_ready": True}])
def test_skip_respects_ready_settings(game, mode):
    result = game.run(**mode)
    assert result["waiting_for_ready"] and not result["ready_clicked"]
    game.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("problem", [
    "manual", "pending", "force_off", "empty", "unknown_board", "roster", "battle", "ready", "changed_epoch",
    "promo", "changed_round", "price", "name", "money", "sold", "uncertain", "wrong_kind", "weak", "stale",
    "shop_closed", "facing", "exception", "source_unreadable", "changed_card", "changed_money", "changed_phase",
])
def test_uncertainty_or_takeover_never_forces_ready(game, problem):
    g = game
    screen = g.screen
    card = screen.shop_cards[4]
    state = g.pf.state
    if problem == "force_off":
        g.control["force_continue"] = False
    elif problem == "empty":
        state.board_units.clear()
    elif problem == "unknown_board":
        g.seat.unknown_board = [(4, 2)]
    elif problem == "roster":
        state.roster_known = False
    elif problem == "battle":
        screen.is_battle = True
    elif problem == "ready":
        screen.is_ready = True
    elif problem == "promo":
        screen.in_promo_pick = True
    elif problem == "changed_round":
        screen.round_num += 1
    elif problem == "price":
        card.price = 0
    elif problem == "name":
        card.name = "寒檀"
    elif problem == "money":
        screen.money -= 1
    elif problem == "sold":
        card.bought = True
    elif problem == "uncertain":
        screen.uncertain_shop_slots.append(4)
    elif problem == "wrong_kind":
        card.kind = "equipment"
    elif problem == "weak":
        card.confidence = 0.6
    elif problem == "shop_closed":
        g.vis.is_rest_ui_ready_fast.return_value = (True, False)
    elif problem == "facing":
        g.vis.has_facing_prompt.return_value = True
    elif problem == "exception":
        g.vis.read_state.side_effect = RuntimeError("no frame")
    else:
        def intervene(*args, **kwargs):
            if g.vis.read_state.call_count == 2:
                if problem == "manual":
                    g.control["paused"] = True
                elif problem == "pending":
                    g.control["pending_commands"] = [{"op": "manual"}]
                elif problem == "changed_epoch":
                    state.match_epoch += 1
                elif problem == "stale":
                    state.round_num += 1
                elif problem == "changed_card":
                    state.shop_cards[4]["name"] = "寒檀"
                elif problem == "changed_money":
                    state.money -= 1
                elif problem == "changed_phase":
                    state.is_battle = True
                elif problem == "source_unreadable":
                    g.status.state = "npcap_unavailable"
            return screen
        g.vis.read_state.side_effect = intervene
    result = g.run()
    assert result["observe_aborted"] and not result["ready_clicked"]
    assert g.pf.trace.ocr_calls <= 2
    g.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("mode", ["dry", "replay", "advisor", "no_context", "other_error"])
def test_not_a_live_price_conflict_skips_ocr(game, mode):
    if mode == "replay":
        game.pf.source.source_kind = "replay_file"
    elif mode == "no_context":
        game.pf._receipt_context = None
    elif mode == "other_error":
        game.brain.decide.side_effect = ValueError("not a price failure")
    result = game.run(dry_run=mode == "dry", mode="advisor" if mode == "advisor" else "auto")
    assert result["observe_aborted"]
    game.actor.ctrl.post_screencap.assert_not_called()
    game.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("repeat", [False, True])
def test_late_packet_price_requires_new_decision_without_blind_payment(game, repeat):
    game.packets.extend([[], [PacketEvent(seq=1, ts=1.0, kind="shop_sync", payload={
        "shop_cards": [dict(slot=4, name="至简", kind="operator", price=0)],
    })]])
    game.screen.shop_cards[4].price = 0
    game.brain.decide.side_effect = [
        AlphaArkPriceMismatch(4, "至简", 1, 0),
        AlphaArkPriceMismatch(4, "至简", 0, 1) if repeat else Obj(kind="end", label="结束采购"),
    ]
    result = game.run()
    assert game.brain.decide.call_count == 2 and game.brain.observe.call_count == 2
    assert game.brain.decide.call_args.args[1].shop_cards[4].price == 0
    assert game.pf.trace.ocr_calls == 1
    assert result["ready_clicked"] is not repeat
    assert result["observe_aborted"] is repeat


@pytest.mark.parametrize("action", ["buy", "refresh"])
def test_unchanged_shop_is_blocked_without_consuming_a_shadow_action(game, action):
    from agent.packet_fast import ACT_REFRESH

    pf = game.pf
    pf.source.is_eof = lambda: False
    del pf._wait_for_ack_or_delta
    pf.ack_timeout_sec = 0
    pf.state.level, pf.state.refresh_cost = 5, 1
    pf.state.shop_expanded = True
    pf._ensure_live_shop_open_if_needed = Mock(return_value=False)
    pf._compute_shop_confirm_point = Mock(return_value=(801, 653))
    pf.owner.geo = Mock()
    game.brain.record = Mock()
    game.brain.apply_shadow_action = Mock()
    game.vis.read_state.return_value = pf.state.to_live_screen_state()
    code = ACT_REFRESH if action == "refresh" else 4
    calls = []

    def decide(*a, **kw):
        calls.append(set(kw["blocked"]))
        if len(calls) == 1:
            return Obj(kind=action, slot=4, raw={})
        return Obj(kind="end")
    game.brain.decide.side_effect = decide
    res = pf.execute_rest_turn_packet_fast({"mode": "auto", "auto_ready": False, "pause_on_ack_timeout": True,
                                            "max_actions_per_round": 4}, on_status=game.logs.append)
    assert res.get("ok") and not res.get("paused") and not res["observe_aborted"]
    assert calls == [set(), {code}]
    assert pf.trace.actions_executed == 1 and pf.trace.ocr_unchanged_skips == 1
    assert game.actor.buy_shop_card.call_count == int(action == "buy")
    assert game.actor.refresh_shop.call_count == int(action == "refresh")
    game.brain.record.assert_not_called()
    game.brain.apply_shadow_action.assert_not_called()


def test_coop_price_mismatch_holds_one_slot_and_asks_for_another_action(game):
    from agent.packet_fast import ACT_BUY_START
    game.pf.state.mode_id = "mode_multi_abyss"
    decisions = []
    def choose(*a, **kw):
        decisions.append(set(kw["blocked"]))
        if len(decisions) == 1:
            raise AlphaArkPriceMismatch(4, "至简", 1, 0)
        assert not game.actor.click_ready.called
        return Obj(kind="end", label="done")
    game.brain.decide.side_effect = choose
    result = game.run()
    assert decisions == [set(), {ACT_BUY_START+4}]
    assert result["ready_clicked"]
    game.actor.click_ready.assert_called_once()
    assert not game.actor.buy_shop_card.called and game.pf.state.money == 4


@pytest.mark.parametrize("reason", ["action_limit", "repeated_failure", "brain_unavailable"])
def test_coop_incomplete_economy_is_not_a_ready_decision(game, reason):
    game.pf.state.mode_id = "mode_multi_abyss"
    game.pf._prepare_live_action_view = Mock(return_value=True)
    game.pf._execute_alphaark_choice = Mock(return_value=(False, None))
    game.brain.decide.side_effect = None
    game.brain.decide.return_value = Obj(kind="field", slot=2, label="deploy", raw={"uid": 102})
    if reason == "brain_unavailable":
        game.pf.brain = None
    result = game.run(max_actions_per_round=1 if reason=="action_limit" else 4)
    assert not result["ready_clicked"] and result["observe_aborted"]
    game.actor.click_ready.assert_not_called()
