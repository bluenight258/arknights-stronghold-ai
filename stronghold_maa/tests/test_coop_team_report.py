"""联机直接进入队伍战报时，只用本局状态与同一帧的识别结果。"""
from types import SimpleNamespace

import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.vision import OcrBox
from run_live import _auto_flow_override
from test_packet_match_flow import SETTLEMENT_BOX, _FakeController, _make_controller


WIN = OcrBox("模拟完成", 28, 662, 140, 40)
ROUND = OcrBox("同盟通过回合", 215, 629, 130, 28)
COUNT = OcrBox("15", 259, 664, 36, 46)
HOME = OcrBox("返回主页", 910, 664, 86, 24)
ALLIANCE = OcrBox("回到同盟", 1131, 658, 111, 32)
SUMMARY = (WIN, ROUND, COUNT)
BUTTONS = (HOME, ALLIANCE)


@pytest.fixture
def report(tmp_path, monkeypatch):
    core = _make_controller(tmp_path, [""])
    core.set_play_mode("coop")
    core._reset_match_flow_guards()
    core._last_turn_round = 15
    state = SimpleNamespace(round_num=15, hp=7, is_spectating=False)
    core._packet_bridge = SimpleNamespace(is_spectating=False, pf=SimpleNamespace(state=state))
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *_: None)

    def run(*boxes, repeat=False):
        core.vision._run_ocr = lambda *_: boxes
        nodes = _auto_flow_override(repeat, {}, play_mode="coop")
        cfg = nodes["Stronghold_FlowReturnHomeOcr"]["custom_action_param"]
        return core.execute_match_flow(None, device, cfg, SETTLEMENT_BOX)

    return core, device, run


@pytest.mark.parametrize("repeat", [False, True])
def test_team_page_without_personal_report(report, repeat):
    core, device, run = report
    nodes = _auto_flow_override(repeat, {}, play_mode="coop")
    for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr"):
        assert nodes[name]["roi"] == [735, 576, 545, 144]
        assert nodes[name]["custom_action_param"]["team_report"]
        if not repeat:
            assert nodes[name]["next"] == []
    result = run(*SUMMARY, *BUTTONS, repeat=repeat)
    if not repeat:
        assert result["reason"] == "report_kept"
        assert run(*SUMMARY, *BUTTONS)["reason"] == "report_kept"
    assert device.clicks == ([(953, 676)] if repeat else [])
    assert core._matches_finished == 1 and core._match_results == ["模拟完成"]


def test_team_result_cannot_replace_personal_interruption(report):
    core, device, run = report
    core._match_settled = True
    core._match_results = ["模拟中断"]
    core._matches_finished = 1
    run(*SUMMARY, HOME, OcrBox("回到", 1131, 658, 55, 32), OcrBox("同盟", 1186, 658, 56, 32),
        repeat=True)
    assert device.clicks == [(953, 676)]
    assert core._matches_finished == 1 and core._match_results == ["模拟中断"]


@pytest.mark.parametrize("case", [
    "startup", "round", "state_round", "dead", "missing", "spectator", "bridge_spectator", "paused",
])
def test_team_clear_requires_own_live_final_round(report, case):
    core, device, run = report
    state = core._packet_bridge.pf.state
    if case == "startup":
        core._initial_report_until = 1.  # Startup grace elapsed, but no real turn yet.
    elif case == "round":
        core._last_turn_round = 14
    elif case == "state_round":
        state.round_num = 14
    elif case == "dead":
        state.hp = 0
    elif case == "missing":
        state.hp = None
    elif case == "spectator":
        state.is_spectating = True
    elif case == "bridge_spectator":
        core._packet_bridge.is_spectating = True
    else:
        core.read_manual_control = lambda: {"paused": True}
    run(*SUMMARY, *BUTTONS, repeat=True)
    assert not core._match_results and not device.clicks


@pytest.mark.parametrize("boxes", [
    (*SUMMARY, HOME), (*SUMMARY, ALLIANCE), (*SUMMARY, HOME, *BUTTONS),
    (*SUMMARY, HOME, OcrBox("回到同盟", 1131, 658, 111, 32, .8)),
    (*SUMMARY, HOME, OcrBox("回到同盟", 965, 658, 111, 32)),
    (*SUMMARY, HOME, OcrBox("回到同盟", 1131, 592, 111, 32)),
    (*SUMMARY, OcrBox("模拟中断", 30, 610, 130, 28), *BUTTONS),
    (*SUMMARY, OcrBox("模拟中断", 130, 204, 180, 45, .8), *BUTTONS),
    (*SUMMARY, OcrBox("模拟中断", 130, 204, 180, 45), OcrBox("模拟完成", 130, 260, 180, 45), *BUTTONS),
    (*SUMMARY, COUNT, *BUTTONS),
    (WIN, ROUND, OcrBox("14", 259, 664, 36, 46), *BUTTONS),
    (WIN, ROUND, OcrBox("15", 55, 664, 36, 46), *BUTTONS),
    (WIN, COUNT, *BUTTONS),
    (OcrBox("模拟完成度", 28, 662, 140, 40), ROUND, COUNT, *BUTTONS),
    (OcrBox("模拟完成", 28, 662, 140, 40, .8), ROUND, COUNT, *BUTTONS),
])
def test_incomplete_or_ambiguous_team_report_never_credits_or_clicks(report, boxes):
    core, device, run = report
    for repeat in (False, True):
        run(*boxes, repeat=repeat)
        assert not core._match_results and not device.clicks
