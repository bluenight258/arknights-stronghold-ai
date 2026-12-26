"""Delayed reward animations must not cause a second OCR pick after local confirmation."""
import time
from unittest.mock import Mock, patch

import numpy as np
import pytest

from agent.coop_support import PLAY_MODE_COOP
from agent.main import StrongholdAgentController
from agent.packet_fast import BackgroundPacketBridge, PacketEvent
from test_coop_live_regressions import _screen
from test_coop_overhaul import _FakeController
from test_packet_fast import _ScriptedPacketSource


def _begin():
    ctrl = StrongholdAgentController()
    ctrl._play_mode = PLAY_MODE_COOP
    ctrl._save_live_preview = Mock()
    ctrl._save_ai_memory_snapshot = Mock()
    bridge = ctrl._packet_bridge = BackgroundPacketBridge(_ScriptedPacketSource([]), owner=ctrl)
    return ctrl, bridge


def _event(bridge, kind, msg, **extra):
    st = bridge.pf.state
    body = {"round_num": 11, "mode_id": "mode_multi_abyss", "my_seat": 2, "source_msg": msg, **extra}
    st.apply_event(PacketEvent(seq=st.last_seq + 1, ts=time.time(), kind=kind, payload=body))


def _open(bridge, event="hardbuff_select_3"):
    _event(bridge, "round_sync", 302, is_decision_phase=True, is_rest_phase=False, decision_event_id=event,
           decision_order=[2, 3], decision_current_seat=2, decision_options=["a", "b", "c", "d", "e", "f"])


def _prep(bridge, **extra):
    cfg = {"phase": "prep", "is_decision_phase": False, "is_rest_phase": True, "roster_known": True, **extra}
    _event(bridge, "round_sync", 302, **cfg)


def _finish(bridge, opt=0):
    _open(bridge)
    _event(bridge, "decision_pick", 332, seat=2, opt_idx=opt, decision_completed=False, decision_turn_seq=1)
    _event(bridge, "decision_pick", 332, seat=3, opt_idx=4, decision_completed=True, decision_turn_seq=2)
    _prep(bridge)


@pytest.mark.parametrize("opt", [0, 5])
def test_own_confirmed_choice_skips_the_old_popup_without_blocking_rest(opt):
    ctrl, bridge = _begin()
    _finish(bridge, opt)
    assert bridge.is_rest_turn_ready()[0]
    assert not bridge.is_decision_active()
    stale = np.full((720, 1280, 3), 75, dtype=np.uint8)
    no_read = Mock(side_effect=AssertionError("read the old reward a second time"))
    ctrl.vision.read_reward_decision_screen = no_read
    dev = _FakeController([])
    for _ in range(2):
        hit, info = ctrl.detect_reward_decision(None, stale)
        assert not hit and info.get("source") == "packet_reward_confirmed"
        assert ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})["reason"] == "packet_reward_confirmed"
    assert not no_read.called and not dev.clicks
    assert bridge.is_rest_turn_ready()[0]


@pytest.mark.parametrize("case", ["submit", "teammate", "no_result", "bad_opt", "other_round", "other_seat",
                                  "delta", "spectator", "ambiguous", "not_prep", "unconfirmed_seat"])
def test_missing_or_unrelated_proof_keeps_ocr_available(case):
    _, bridge = _begin()
    _open(bridge)
    if case == "submit":
        _event(bridge, "decision_submit", 331, seat=2, opt_idx=2)
    elif case != "no_result":
        _event(bridge, "decision_pick", 332, seat=3 if case == "teammate" else 2,
               opt_idx=8 if case == "bad_opt" else 2, decision_completed=True)
    if case == "delta":
        _event(bridge, "round_sync", 310, is_decision_phase=False, is_rest_phase=True)
    else:
        cfg = {"other_round": {"round_num": 12}, "other_seat": {"my_seat": 3}, "spectator": {"is_spectating": True},
               "ambiguous": {"is_decision_phase": None}, "not_prep": {"phase": "battle"},
               "unconfirmed_seat": {"my_seat": None}}
        _prep(bridge, **cfg.get(case, {}))
    assert not bridge.reward_confirmed_in_prep()


@pytest.mark.parametrize("case", ["round", "match", "seat", "battle", "promo", "ready", "entered", "expired", "source"])
def test_reward_proof_cannot_appear_again_after_leaving_the_transition(case):
    _, bridge = _begin()
    _finish(bridge)
    st = bridge.pf.state
    assert bridge.reward_confirmed_in_prep()
    if case == "round":
        _prep(bridge, round_num=12)
    elif case == "match":
        st.reset_for_new_match()
    elif case == "seat":
        st.my_seat = 4
    elif case == "battle":
        st.is_battle = True
    elif case == "promo":
        st.in_promo_pick = True
    elif case == "ready":
        st.is_ready = True
    elif case == "entered":
        bridge._ui_confirmed_round = 11
    elif case == "expired":
        st.reward_prep = (*st.reward_prep[:3], time.monotonic() - 4)
        _prep(bridge)  # duplicate prep frames cannot renew a previous receipt
    elif case == "source":
        bridge.source._status_state = "unsupported_binary_protocol"
    assert not bridge.reward_confirmed_in_prep()
    assert st.reward_prep is None


def test_new_prompt_in_same_round_is_immediately_available():
    ctrl, bridge = _begin()
    _finish(bridge)
    assert bridge.reward_confirmed_in_prep()
    _open(bridge, "new_event")
    hit, info = ctrl.detect_reward_decision(None, np.full((720, 1280, 3), 77, dtype=np.uint8))
    assert hit and info["source"] == "packet_fast" and info["event_id"] == "new_event"
    assert not bridge.reward_confirmed_in_prep()


@pytest.mark.parametrize("next_event", [False, True])
def test_late_confirmation_during_ocr_does_not_allow_a_stale_click(next_event):
    ctrl, bridge = _begin()
    img, head, body = _screen()
    dev = _FakeController([img])
    read = ctrl.vision.read_reward_decision_screen

    def race(*args, **kwargs):
        observed = read(*args, **kwargs)
        assert observed and observed.options
        _finish(bridge)
        if next_event:
            _open(bridge, 'next_event')
        return observed

    with patch.object(ctrl.vision, "_run_ocr", side_effect=[head, body]), patch.object(
        ctrl.vision, "read_reward_decision_screen", side_effect=race
    ), patch("time.sleep"):
        outcome = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
    assert not dev.clicks and outcome.get("picked") is None
    assert not ctrl.read_manual_control()["paused"]
