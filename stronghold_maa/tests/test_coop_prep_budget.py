"""Co-op prep time belongs to the player and phase, never to a call into OCR."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent import main, packet_fast
from agent.alphaark_runtime import AlphaArkError
from agent.coop_support import CoopPrepBudget
from agent.packet_capture import PacketEvent
from agent.packet_fast import BackgroundPacketBridge
from test_alphaark_live import demo, game


def event(seq, kind="round_sync", **updates):
    raw = dict(source_msg=302, round_num=10, my_seat=2, mode_id="mode_multi_abyss",
               code=3, phase="prep", is_decision_phase=False, is_rest_phase=True,
               is_battle=False, is_ready=False, prep_deadline_s=1798224762)
    return PacketEvent(seq=seq, ts=1720000000 + seq, kind=kind, payload={**raw, **updates})


@pytest.fixture
def clock(monkeypatch):
    t = SimpleNamespace(now=1000.)
    t.monotonic = lambda: t.now
    t.time = main.time.time
    t.sleep = main.time.sleep
    t.perf_counter = main.time.perf_counter
    monkeypatch.setattr(packet_fast, "time", t)
    monkeypatch.setattr(main, "time", t)
    return t


def bridge_for_round(rd=10, **updates):
    bridge = BackgroundPacketBridge(Mock())
    s = bridge.pf.state
    s.apply_event(event(1, round_num=rd, **updates))
    bridge._seen_match_epoch = s.match_epoch
    return bridge


def recovering(bridge):
    s = bridge.pf.state
    turn = (s.match_epoch, s.round_num)
    bridge._recover_turn(turn, "observe_aborted", {"actions": []})
    return turn


def test_decision_does_not_start_prep_and_reentry_is_not_a_new_turn(clock):
    b = bridge_for_round(code=2, is_decision_phase=True, is_rest_phase=False,
                         decision_options=["left", "right"])
    st = b.pf.state
    assert b.coop_prep_budget() is None and st.round_started_mono == 1000.
    clock.now += 16
    st.apply_event(event(2))
    start = b.coop_prep_budget()
    assert start.started_mono == 1016.
    clock.now += 100
    turn = recovering(b)
    assert b.coop_prep_budget(turn) is start
    b._clear_recovery()
    st.apply_event(event(3))
    clock.now += 6
    assert b.coop_prep_budget(recovering(b)) is start
    assert start.status(clock.now, is_alphaark=True)["remaining_sec"] == 19
    assert start.status(clock.now, is_alphaark=True)["stop_shop"]
    assert not start.status(clock.now, is_alphaark=False)["stop_shop"]
    assert not b.reserve_prep_heal(start, turn)


@pytest.mark.parametrize("changes", [
    dict(source_msg=310), dict(source_msg=306), dict(source_msg=307),
    dict(phase="wait"), dict(code=2), dict(is_decision_phase=True),
    dict(is_rest_phase=False), dict(is_spectating=True), dict(is_battle=True),
    dict(mode_id="mode_single"), dict(my_seat=None), dict(my_seat=0),
])
def test_not_a_local_prep_signal(clock, changes):
    assert bridge_for_round(**changes).pf.state.prep_budget is None


@pytest.mark.parametrize("elapsed,allowed", [(90., True), (90.001, False)])
def test_claim_rechecks_floor_and_consumes_before_scan(clock, elapsed, allowed):
    b = bridge_for_round()
    turn = recovering(b)
    budget = b.coop_prep_budget(turn)
    clock.now += elapsed
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: b.reserve_prep_heal(budget, turn), range(12)))
    assert sum(results) == budget.heals_used == int(allowed)
    b._clear_recovery()
    assert not b.reserve_prep_heal(budget, recovering(b))


@pytest.mark.parametrize("attr,change", [
    ("my_seat", 4), ("round_num", 11), ("match_epoch", 4), ("is_spectating", True),
    ("decision_active", True), ("is_ready", True), ("is_battle", True), ("is_rest_phase", False),
])
def test_stale_recovery_cannot_charge_a_different_phase(clock, attr, change):
    b = bridge_for_round()
    turn = recovering(b)
    old = b.coop_prep_budget(turn)
    setattr(b.pf.state, attr, change)
    assert not b.recovery_current(turn)
    assert not b.reserve_prep_heal(old, turn)
    assert old.heals_used == 0


def test_manual_cancel_does_not_refund_time_or_quota(clock):
    b = bridge_for_round()
    s = b.pf.state
    turn = recovering(b)
    old = b.coop_prep_budget(turn)
    assert b.reserve_prep_heal(old, turn)
    for i, ready in enumerate((True, False), 2):
        e = event(i, source_msg=307, seat=2, is_ready=ready)
        s.apply_event(e)
        b._handle_round_or_match_transition([e])
        clock.now += 9.
    assert b.coop_prep_budget(recovering(b)) is old
    assert old.status(clock.now, is_alphaark=True)["remaining_sec"] == 107.
    assert not b.reserve_prep_heal(old, turn)
    s.apply_event(event(4, round_num=11, prep_deadline_s=1798224801))
    assert s.current_prep.started_mono == clock.now and s.current_prep.heals_used == 0
    assert not b.reserve_prep_heal(old, turn)


@pytest.mark.parametrize("change", ["none", "id", "round", "seat", "new"])
def test_reset_keeps_only_same_prep_not_inputs(clock, change):
    b = bridge_for_round()
    s = b.pf.state
    old = s.current_prep
    assert b.reserve_prep_heal(old)
    clock.now += 16.402
    seat = 1 if change == "seat" else 2
    rd = 11 if change == "round" else 10
    deadline = old.deadline_id + int(change == "id")
    incoming = dict(source_msg=300, my_seat=seat, mode_id="mode_multi_abyss")
    if change != "new":
        incoming.update(resume_prep_deadline_s=deadline, resume_prep_round=rd)
    s.apply_event(PacketEvent(seq=2, ts=1., kind="ban_sync", payload=incoming))
    assert s.current_prep is None
    s.apply_event(event(3, round_num=rd, my_seat=seat, prep_deadline_s=deadline, prep_from_sync=change != "new"))
    new = s.current_prep
    assert new is not old and new.epoch != old.epoch
    assert not b.reserve_prep_heal(old)
    assert new.started_mono == (1000. if change == "none" else clock.now)
    assert new.heals_used == int(change == "none")
    assert b.reserve_prep_heal(new) == (change == "new")


def test_unknown_start_does_not_grant_a_fresh_scan(clock):
    b = bridge_for_round(prep_from_sync=True)
    x = b.coop_prep_budget()
    assert x is not None and not x.known_start and not b.reserve_prep_heal(x)
    b.pf.state.apply_event(event(2))
    assert b.coop_prep_budget() is x and not b.reserve_prep_heal(x)


def test_pure_ocr_reentry_uses_first_observation_until_reset(clock):
    o = main.StrongholdAgentController()
    a = o._coop_prep_for_ocr({}, 10, 1000.)
    assert o._reserve_coop_reconcile({}, a)
    clock.now += 42.
    assert o._coop_prep_for_ocr({}, 10, clock.now) is a
    assert not o._reserve_coop_reconcile({}, a)
    c = o._coop_prep_for_ocr({}, 11, clock.now)
    assert c is not a and c.started_mono == clock.now and c.heals_used == 0
    assert not o._reserve_coop_reconcile({}, a)
    assert o._reserve_coop_reconcile({}, None)


def setup_live(demo, monkeypatch, rd):
    o, brain, _, st, _ = demo
    o._write_manual_control({**o.read_manual_control(), "force_continue": True, "click_inspect_uncertain": True})
    device = Mock()
    st.round_num = rd
    o._last_turn_round = rd
    o._watching_teammate = Mock(return_value=False)
    o._get_brain = Mock(return_value=brain)
    o._resolve_alphaark_runtime_model = Mock(return_value="alphaark")
    o._save_live_preview = Mock()
    o.load_pending_memory_override = Mock(return_value=None)
    o.vision.has_detail_panel.return_value = False
    o.vision.read_covenant_bar = Mock(return_value={})
    o._submit_ready = Mock()
    o._self_heal_alphaark_state = Mock(return_value=False)
    o._verify_operated_board_cells = Mock()
    device.post_screencap.return_value.wait.return_value.get.return_value = np.ones((720, 1280, 3), np.uint8)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, **kw: capture())
    monkeypatch.setattr("agent.main.NativeMaaActions._sleep", lambda *a: None)
    b = o._packet_bridge = bridge_for_round(rd)
    turn = recovering(b)
    b.resume_from_ocr = Mock(return_value=False)
    o._packet_recovery_guard = lambda: b.recovery_current(turn)
    cfg = dict(model_path="alphaark", play_mode="coop", prefer_hotkeys=False,
               _packet_recovery_turn=turn, max_actions_per_round=1)
    return o, device, cfg, b, st


@pytest.mark.parametrize("changed_error", [False, True])
def test_hoederer_recovery_spends_one_scan_even_when_first_scan_fails(clock, demo, monkeypatch, changed_error):
    o, device, cfg, bridge, _ = setup_live(demo, monkeypatch, 10)
    # R10 first at +62s, second at +82s. Both have at least 35s left.
    reason = "赫德雷身份不一致"
    step = Mock(side_effect=[AlphaArkError(reason), AlphaArkError("另一个位置待核实" if changed_error else reason)])
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.step", step)
    for elapsed in (62., 82.):
        clock.now = 1000. + elapsed
        bridge._clear_recovery()
        recovering(bridge)
        with pytest.raises(AlphaArkError):
            o._run_rest_turn(object(), device, cfg)
        assert bridge.coop_prep_budget().heals_used == 1
    assert step.call_count == 2
    o._self_heal_alphaark_state.assert_called_once()
    o._submit_ready.assert_not_called()
    assert not o.read_manual_control()["paused"]


@pytest.mark.parametrize("elapsed,cells", [(47., 2), (52., 0)])
def test_empty_board_near_timeout_does_not_scan_or_ready(clock, demo, monkeypatch, elapsed, cells):
    o, device, cfg, b, st = setup_live(demo, monkeypatch, 1)
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o.live_bench_slots = [(9, "镜匠")]
    st.remaining_deploy = 8
    clock.now += elapsed
    attempted = []

    def end(turn, actor, state, *args, **kwargs):
        attempted.append((turn.turn_started_mono, kwargs["skip_reposition"]))
        return False  # empty board

    step = Mock(side_effect=AssertionError("no new purchase"))
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.step", step)
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.finish_turn_under_budget", end)
    with pytest.raises(main._AutoInputStopped, match="棋盘为空|待核实"):
        o._run_rest_turn(object(), device, cfg)
    assert attempted == [(1000., not cells)]
    assert b.coop_prep_budget().heals_used == 0
    assert all(call.kwargs["max_cells"] <= cells for call in o._verify_operated_board_cells.call_args_list)
    step.assert_not_called()
    o._self_heal_alphaark_state.assert_not_called()
    o._submit_ready.assert_not_called()
    assert not o.read_manual_control()["paused"]


def test_low_time_does_not_interrupt_free_pick(clock, demo, monkeypatch):
    o, device, cfg, bridge, st = setup_live(demo, monkeypatch, 10)
    st.in_promo_pick = True
    st.hand_full = False
    clock.now += 112.
    step = Mock(side_effect=AlphaArkError("复核晋升卡位"))
    monkeypatch.setattr("agent.alphaark_live.AlphaArkTurn.step", step)
    with pytest.raises(AlphaArkError, match="复核晋升卡位"):
        o._run_rest_turn(object(), device, cfg)
    step.assert_called_once()
    assert bridge.coop_prep_budget().heals_used == 0
    o._self_heal_alphaark_state.assert_not_called()
    o._submit_ready.assert_not_called()


@pytest.mark.parametrize("changes", [dict(round_num=9), dict(my_seat=4)])
def test_late_or_different_seat_cannot_replace_current_prep(clock, changes):
    bridge = bridge_for_round()
    budget = bridge.coop_prep_budget()
    assert isinstance(budget, CoopPrepBudget)
    assert bridge.reserve_prep_heal(budget)
    clock.now += 33
    bridge.pf.state.apply_event(event(2, **changes))
    assert bridge.coop_prep_budget() is None
    bridge.pf.state.apply_event(event(3))
    assert bridge.coop_prep_budget() is budget
    assert budget.heals_used == 1 and budget.started_mono == 1000.
