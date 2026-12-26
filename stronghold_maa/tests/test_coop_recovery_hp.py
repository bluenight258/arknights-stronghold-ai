"""HP remains seat-specific through temporary OCR fallback on co-op boss turns."""
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn
from test_alphaark_live import demo, game
from test_coop_prep_budget import bridge_for_round, clock, event, recovering, setup_live
from test_coop_refresh_resume import inventory, push, view


def start(rd=14, **change):
    args = dict(hp=13, roster_known=True)
    args.update(change)
    b = bridge_for_round(rd, **args)
    return b, recovering(b)


@pytest.mark.parametrize("rd", [14, 15])
@pytest.mark.parametrize("code", [302, 306, 354])
def test_local_boss_hp_requires_active_recovery(clock, rd, code):
    b, turn = start(rd)
    if code != 302:
        push(b, event(2, kind="action_ack" if code == 354 else "round_sync", round_num=rd,
                      seat=2, source_msg=code, hp=11, roster_known=True))
    frame = view(b)
    frame.hp = 54
    assert b.recovery_seat_hp(turn, frame) is None
    with b.suspend_projection_for_ocr():
        assert b.recovery_seat_hp(turn, frame) == (13 if code == 302 else 11)
        assert frame.hp == 54
        b._clear_recovery()
        assert b.recovery_seat_hp(turn, frame) is None


@pytest.mark.parametrize("case", [
    "wrong_seat", "missing_seat", "foreign", "ambiguous", "other_turn", "other_epoch", "other_mode",
    "spectating", "no_hp", "zero", "untrusted", "error", "decision", "battle", "ready",
    "not_rest", "no_roster", "hp_changed", "prior_round", "new_room", "screen_round", "screen_ready",
    "screen_battle", "screen_phase", "no_guard", "foreign_update",
])
def test_mismatched_or_stale_numbers_never_override_ocr(clock, case):
    changes = {
        "wrong_seat": dict(seat=4), "missing_seat": dict(my_seat=None),
        "foreign": dict(source_msg=306), "ambiguous": dict(source_msg=310),
        "other_mode": dict(mode_id="mode_single_20"), "no_hp": dict(hp=None),
        "zero": dict(hp=0), "untrusted": dict(hp="13"), "error": dict(error=1),
    }.get(case, {})
    b, turn = start(**changes)
    st = b.pf.state
    frame = view(b)
    frame.hp = 54
    if case == "other_turn":
        turn = (turn[0], 13)
    if case == "other_epoch":
        turn = (turn[0] + 1, 14)
    if case == "spectating":
        st.is_spectating = True
    if case == "decision":
        st.decision_active = True
    if case == "battle":
        st.is_battle = True
    if case == "ready":
        st.is_ready = True
    if case == "not_rest":
        st.is_rest_phase = False
    if case == "no_roster":
        st.roster_known = False
    if case == "hp_changed":
        st.hp = 10
    if case == "prior_round":
        st.round_num = frame.round_num = 15
        turn = b._recovery_turn = (st.match_epoch, 15)
    if case == "new_room":
        st.reset_for_new_match()
        assert st._seat_hp is None
    if case == "screen_round":
        frame.round_num = 12
    if case == "screen_ready":
        frame.is_ready = True
    if case == "screen_battle":
        frame.is_battle = True
    if case == "screen_phase":
        frame.is_rest_phase = False
    if case == "no_guard":
        b._clear_recovery()
    if case == "foreign_update":
        push(b, event(2, round_num=14, source_msg=306, seat=4, hp=12))
    with b.suspend_projection_for_ocr():
        assert b.recovery_seat_hp(turn, frame) is None
        assert frame.hp == 54


@pytest.mark.parametrize("rd,active,expected", [(14, True, 13), (15, True, 13),
                                                (14, False, 54), (13, True, 54)])
def test_model_and_memory_use_one_hp_without_changing_ocr_only(clock, demo, monkeypatch, rd, active, expected):
    o, device, cfg, b, _ = setup_live(demo, monkeypatch, rd)
    b.owner = b.pf.owner = o
    push(b, inventory(2, round_num=rd, hp=13))
    frame = view(b)
    frame.hp = 54
    if not active:
        cfg.pop("_packet_recovery_turn")
        o._packet_recovery_guard = None
    seen = []

    class StopAfterRead(Exception):
        pass

    def perform(self, actor, st, img, *args, **kwargs):
        self.st, self._preview = st, False
        self._snapshot("测试复核")
        seen.append((st.hp, demo[1].env.hp, o._last_live_state.hp))
        raise StopAfterRead

    o._save_ai_memory_snapshot = Mock()
    o.vision.read_state = Mock(return_value=frame)
    monkeypatch.setattr(AlphaArkTurn, "step", perform)
    with b.suspend_projection_for_ocr(), pytest.raises(StopAfterRead):
        o._run_rest_turn(object(), device, cfg)
    assert seen == [(expected, expected, expected)]
    o._submit_ready.assert_not_called()


@pytest.mark.parametrize("change,expected", [
    ({}, 13), ({"hp": 13}, 13), ({"hp": 20}, None),
    ({"hp": 13, "seat": 4}, None), ({"hp": 13, "error": 1}, None),
])
def test_status_can_corroborate_but_not_replace_seat_value(clock, change, expected):
    b, turn = start()
    with b.suspend_projection_for_ocr():
        push(b, event(2, round_num=14, source_msg=310, **change))
        assert b.recovery_seat_hp(turn, view(b)) == expected


@pytest.mark.parametrize("case", [
    "valid", "no_second", "wrong_size", "not_expanded", "no_retry", "hidden",
    "wrong_kind", "other_title", "still_closed", "no_exact_title", "different_level",
    "unavailable", "not_ready", "first_wore_equipment",
])
def test_promotion_drawer_waits_in_place_only_for_a_stale_shop_frame(case):
    from dataclasses import replace
    import numpy as np
    from agent.geometry import PixelPoint
    from agent.main import StrongholdAgentController
    from agent.vision import DetailPanelReading

    img = np.zeros((72, 128, 3), dtype=np.uint8)
    now = img.copy()
    later = img.copy()
    if case == "wrong_size":
        later = img[:48].copy()
    if case == "unavailable":
        later = None
    first = DetailPanelReading(None, "operator", panel_opened=False)
    second = DetailPanelReading("妮芙", "operator", panel_opened=True, exact_title=True,
                                confidence=1.0, elite=0, level=1)
    if case == "other_title":
        first = replace(first, name="空弦")
    if case == "wrong_kind":
        first = replace(first, kind="equipment")
    if case == "first_wore_equipment":
        first = replace(first, equips=["M3茧甲"])
    if case == "no_second":
        second = first
    if case == "still_closed":
        second = replace(second, panel_opened=False)
    if case == "no_exact_title":
        second = replace(second, exact_title=False)
    if case == "different_level":
        second = replace(second, elite=1, level=2)
    ctrl = StrongholdAgentController()
    ctrl._check_recovery_input = Mock()
    ctrl._check_auto_input = Mock()
    ctrl._save_live_preview = Mock()
    ctrl.vision = Mock()
    ctrl.vision.read_detail_panel.side_effect = [first, second]
    ctrl.vision.has_detail_panel.return_value = False
    ctrl.vision.is_rest_ui_ready_fast.return_value = (case != "not_expanded", case != "not_ready")
    actor, device = Mock(k=1.0), Mock()
    capture = device.post_screencap.return_value.wait.return_value.get
    capture.side_effect = [now, later]
    rd = ctrl.inspect_point_via_detail(
        object(), device, actor, PixelPoint(84, 48), expected_kind="operator", before_image=img,
        shop_expanded=case != "hidden", label="晋升腾位整备#8", retry_blank_operator=case != "no_retry",
    )
    actor.click.assert_called_once()
    actor.click_ready.assert_not_called()
    assert actor.dismiss_detail_safe.call_count <= 1
    assert capture.call_count == (1 if case in ("no_retry", "not_expanded", "hidden", "not_ready",
                                                "wrong_kind", "other_title", "first_wore_equipment") else 2)
    if case == "valid":
        assert rd.name == "妮芙" and rd.elite == 0 and rd.exact_title
    elif case == "different_level":
        assert rd.elite == 1  # The sale check must still reject an elite unit.
    else:
        assert not rd or rd.name != "妮芙"


@pytest.mark.parametrize("active,expected", [(True, 13), (False, 50)])
def test_r15_single_question_round_keeps_seat_hp_in_run_rest_turn(clock, demo, monkeypatch, active, expected):
    o, device, cfg, b, _ = setup_live(demo, monkeypatch, 15)
    b.owner = b.pf.owner = o
    push(b, inventory(2, round_num=15, hp=13))
    frame = view(b)
    frame.round_num = None
    frame.is_question_round = True
    frame.hp = 50
    if not active:
        cfg.pop("_packet_recovery_turn")
        o._packet_recovery_guard = None
    seen = []

    class StopAfterRead(Exception):
        pass

    def perform(self, actor, st, img, *args, **kwargs):
        self.st, self._preview = st, False
        self._snapshot("测试单问号复核")
        seen.append((st.hp, demo[1].env.hp, o._last_live_state.hp))
        raise StopAfterRead

    o._save_ai_memory_snapshot = Mock()
    o.vision.read_state = Mock(return_value=frame)
    monkeypatch.setattr(AlphaArkTurn, "step", perform)
    with b.suspend_projection_for_ocr(), pytest.raises(StopAfterRead):
        o._run_rest_turn(object(), device, cfg)
    assert seen == [(expected, expected, expected)]
    o._submit_ready.assert_not_called()


def test_self_heal_and_check_rest_state_keep_coop_seat_hp(clock, demo, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace
    import numpy as np
    from agent.vision import DetailPanelReading

    o, device, cfg, b, _ = setup_live(demo, monkeypatch, 15)
    del o._self_heal_alphaark_state
    brain = demo[1]
    b.owner = b.pf.owner = o
    push(b, inventory(2, round_num=15, hp=14))
    frame = view(b)
    frame.round_num = None
    frame.is_question_round = True
    frame.shop_expanded = True
    frame.hp = 50
    frame.remaining_deploy = brain.env.deploy_cap - 1
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    controller = Mock()
    controller.post_screencap.return_value.wait.return_value.get.return_value = img
    actor = Mock(w=1280, h=720, k=1.0, dry_run=False)
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 3): "拜松"}
    o.board_unit_meta = {(3, 3): {"name": "拜松", "elite": False, "facing": "right", "equips": []}}
    o.live_bench_slots = []
    o.live_bench_meta = {}
    o.vision.read_equip_replace_cancel = Mock(return_value=None)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.read_state = Mock(side_effect=lambda *a, **kw: deepcopy(frame))
    o.vision.scan_board = Mock(return_value=SimpleNamespace(scores={(3, 3): 1.0}, patches={(3, 3)}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])
    o._save_ai_memory_snapshot = Mock()
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("拜松", "operator", 1.0, panel_opened=True, exact_title=True, elite=0)
    )

    with b.suspend_projection_for_ocr():
        healed = o._self_heal_alphaark_state(
            object(), controller, actor, brain, 1.0, set(), "?",
            reason="test_hp", heal_idx=1, recovery=cfg["_packet_recovery_turn"],
        )
    assert healed is True
    assert o._last_live_state.hp == 14

    # run_screen_self_check 在活跃联机抓包 R15 下自检，也不得用 Boss 共享血量 50 覆写 brain.env.hp
    brain.env.hp = 14
    brain.env.max_hp = 30
    o._active_brain = brain
    o._packet_recovery_guard = None
    o._save_live_preview = Mock()
    o.load_pending_memory_override = Mock(return_value=None)
    o._restore_board_candidate = Mock()
    rep = o.run_screen_self_check(object(), img, play_mode="coop")
    assert brain.env.hp == 14 and brain.env.max_hp == 30 and rep["hp_raw"] == 14

    # 纯 OCR（无抓包桥）保持原有行为
    o._packet_bridge = None
    rep_ocr = o.run_screen_self_check(object(), img, play_mode="coop")
    assert brain.env.hp == 50 and rep_ocr["hp_raw"] == 50
