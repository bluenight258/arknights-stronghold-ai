"""实机执行边界。只使用本地假控制器和隔离的状态文件。"""
import subprocess
import threading
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_controller_sync import _CallbackController
import run_live
from agent.actions import NativeMaaActions
from agent.main import StrongholdAgentController
from agent.onnx_brain import (
    ACT_END_TURTLE, ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_REFRESH, ACT_SELL_EQUIP,
    ACT_SELL_START, ACT_UPGRADE,
)
from agent.runtime import debug_dir, file_lock
from agent.strategy_preferences import LABELS, RULE_PREFERENCES, opening_preferences
from agent.vision import LiveScreenState, ShopSlotReading
from web_ui import MODEL_DISPLAY_CATALOG, StrongholdWebController

CFG = dict(brain="rule", model_path="rule:auto", strategy_id="band_amiya", map_id="m04",
           dry_run=False, auto_ready=True, max_actions_per_round=4, prefer_hotkeys=False)


def screen(**changes):
    fields = dict(width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                  round_num=5, money=7, level=3, remaining_deploy=0,
                  shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", bought=False, price=2)})
    return LiveScreenState(**{**fields, **changes})


@pytest.fixture
def game(tmp_path, monkeypatch):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": False, "click_inspect_uncertain": False})
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *args: None)
    monkeypatch.setattr(ctrl, "_save_ai_memory_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(ctrl, "_save_live_preview", lambda *a, **kw: None)
    for method, result in {
        "detect_occupied_bench_slots": [], "detect_occupied_equip_slots": [],
        "recognize_board_map": ("m04", 0.1, 10.0), "is_shop_expanded": True,
        "is_sell_overlay_visible": False, "read_ready_confirm_dialog": None, "is_hand_full": False,
        "read_active_strategy_portrait": (None, 0, 0),
    }.items():
        monkeypatch.setattr(ctrl.vision, method, Mock(return_value=result))
    ctrl.vision.read_state = lambda *a, **kw: screen()
    brain = ctrl._get_brain("rule", "rule:auto")
    fake = _CallbackController(np.zeros((720, 1280, 3), np.uint8))
    return ctrl, brain, fake


@pytest.mark.parametrize("changed", [{"is_rest_phase": False}, {"is_ready": True}])
def test_phase_change_cancels_remaining_gestures(game, changed):
    ctrl, brain, fake = game
    brain.predict_action = lambda: (ACT_REFRESH, 1.0)
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(**changed)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert fake.clicks == [(1200, 485)]
    assert not fake.swipes


def test_final_ready_needs_a_fresh_frame(game):
    ctrl, brain, fake = game
    brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(), screen(is_ready=True)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert not fake.clicks


def test_pause_after_inference_prevents_input(game):
    ctrl, brain, fake = game
    def predict():
        ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        return ACT_REFRESH, 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(None, fake, CFG)
    assert not fake.clicks and not fake.swipes


def test_manual_stop_shopping_survives_pipeline_handoff(game):
    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "pending_commands": [{"cmd": "skip_shop_round"}]})
    ctrl.execute_manual_control(None, fake, CFG)
    brain.predict_action = Mock(return_value=(ACT_REFRESH, 1.0))
    ctrl.execute_rest_turn(None, fake, CFG)
    brain.predict_action.assert_not_called()
    assert not ctrl._skip_shop_requested and fake.clicks == [(1200, 103)]


@pytest.mark.parametrize("act", [ACT_EQUIP_DPS, ACT_SELL_EQUIP, ACT_SELL_START])
def test_no_fictitious_inventory_changes(game, act):
    ctrl, brain, fake = game
    from env import UnitInst
    if act == ACT_SELL_START:
        # 在 R5 已同步后设置待售卡，避免跨回合自动补位把干员移到棋盘。
        brain.begin_rest_turn(5)
        brain.env.bench = [UnitInst(spec=brain.env.catalog.operators["截云"], elite=False)]
        brain.env.board = []
    else:
        ctrl.apply_memory_override(dict(board=[dict(col=2, row=2, name="银灰")],
                                        equip_bag=[dict(slot=0, name="突袭手雷", role="dps")]))
    decisions = iter([act, ACT_END_TURTLE])
    masks = []
    def predict():
        masks.append(brain.env.action_mask())
        return next(decisions), 1.0
    brain.predict_action = predict
    with patch.object(brain, "apply_shadow_action", wraps=brain.apply_shadow_action) as advance:
        ctrl.execute_rest_turn(None, fake, CFG)
    advance.assert_not_called()
    assert not fake.swipes and fake.clicks == [(1200, 103)]
    if act == ACT_SELL_START:
        assert [u.spec.name for u in brain.env.bench] == ["截云"]
    else:
        assert [item.spec.name for item in brain.env.equip_bag] == ["突袭手雷"]
        assert not brain.env.board[0].equips
    assert not masks[1][act] and not masks[0][ACT_EQUIP_TANK]
    assert "action_mask" not in brain.env.__dict__


def test_upgrade_debit_then_delayed_ocr(game):
    ctrl, brain, fake = game
    brain.predict_action = Mock(side_effect=[(ACT_UPGRADE, 1.0), (ACT_END_TURTLE, 1.0)])
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(money=4), screen(money=4, level=4),
                                              screen(level=4), screen(level=4)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert brain.upgrade_blocked_round is None
    assert brain.predict_action.call_count == 2


def test_bounty_hot_setting_before_pick_and_confirmation(game):
    ctrl, _, fake = game
    def enable(on):
        ctrl._write_manual_control({**ctrl.read_manual_control(), "auto_pick_reward": on})
    def trigger(step):
        return ctrl.execute_guarded_click(None, fake, {"step": step}, (210, 480, 60, 40))
    enable(False)
    assert not trigger("bounty")["clicked"]
    enable(True)
    assert trigger("bounty")["clicked"]
    enable(False)
    assert not trigger("bounty_confirm")["clicked"]
    enable(True)
    assert not trigger("bounty_second")["clicked"]
    assert fake.clicks == [(640, 360)]


def test_single_match_settles_once_without_return_or_reconnect_loss(game):
    ctrl, _, fake = game
    overrides = run_live._auto_flow_override(False, {})
    assert "Stronghold_FlowReconnect" not in overrides
    assert overrides["Stronghold_FlowStartSimulation"]["enabled"] is False
    ctrl._read_settlement_result = Mock(return_value="模拟完成")
    for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
        assert overrides[name]["next"] == []
        ctrl.execute_match_flow(None, fake, overrides[name]["custom_action_param"])
    assert ctrl._matches_finished == 1 and ctrl._match_results == ["模拟完成"]
    assert not fake.clicks


def test_command_not_returned_until_queue_write_succeeds(game):
    ctrl, _, _ = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True,
                                "pending_commands": [{"cmd": "click_ready"}]})
    with patch("agent.runtime.os.replace", side_effect=PermissionError("busy")):
        assert ctrl.pop_manual_commands() == []
    assert ctrl.read_manual_control()["paused"]
    assert ctrl.pop_manual_commands() == [{"cmd": "click_ready"}]
    assert ctrl.pop_manual_commands() == []


def test_consumer_serialized_with_new_pause_and_command(game, tmp_path):
    ctrl, _, _ = game
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.enqueue_manual_command({"cmd": "skip_shop_round"})[0]
    submitted = threading.Event()
    def send():
        submitted.set()
        web.update_manual_control({"paused": True})
        web.enqueue_manual_command({"cmd": "inspect_equips"})
    original = ctrl._write_manual_control
    thread = threading.Thread(target=send)
    def interleave(st):
        thread.start()
        assert submitted.wait(2)
        original(st)
    with patch.object(ctrl, "_write_manual_control", side_effect=interleave):
        assert [c["cmd"] for c in ctrl.pop_manual_commands()] == ["skip_shop_round"]
    thread.join(5)
    assert not thread.is_alive()
    assert ctrl.read_manual_control()["paused"]
    assert [c["cmd"] for c in ctrl.pop_manual_commands()] == ["inspect_equips"]


def test_new_pause_overrides_earlier_ready_command(game, tmp_path):
    ctrl, _, fake = game
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.enqueue_manual_command({"cmd": "click_ready"})[0]
    assert web.enqueue_manual_command({"cmd": "skip_shop_round"})[0]
    assert web.update_manual_control({"paused": True})[0]
    result = ctrl.execute_manual_control(None, fake, CFG)
    assert result["paused"] and result["executed"] == ["skip_shop_round"]
    assert not fake.clicks and ctrl.read_manual_control()["paused"]


def test_console_reopen_retains_manual_corrections(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.apply_ai_memory_patch({"round": 8, "money": 10, "strategy_id": "band_kjerag"})[0]
    assert web.apply_ai_memory_patch({"patch": {"ocr": {"money": 19}, "match": {"strategy_id": "band_kjerag2"}}})[0]
    reopened = StrongholdWebController(root_dir=tmp_path)
    mem = reopened.get_ai_memory_state()
    assert mem["ocr"]["round"] == 8 and mem["ocr"]["money"] == 19
    assert mem["match"]["strategy_id"] == "band_kjerag2"
    assert reopened.override_file.is_file()


def test_strict_channel_selection_and_lock():
    assert run_live._select_target("adb", [1], []) == ("", None)
    assert run_live._select_target("win32", [], [2]) == ("", None)
    assert run_live._select_target("auto", [1], [2]) == ("adb", 2)
    start = Mock(return_value=0)
    guarded = run_live._single_instance(start)
    with file_lock(debug_dir() / "run_live.lock"):
        assert guarded() == 5
        start.assert_not_called()
    assert guarded() == 0


def test_stop_failure_can_be_retried(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    proc = web._proc = Mock()
    proc.poll.return_value = None
    proc.terminate.side_effect = PermissionError("blocked")
    web._status = "running"
    assert not web.stop_task()[0]
    assert web._status == "running" and web._proc is proc
    proc.terminate.side_effect = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("fake", 3), 0]
    assert web.stop_task()[0] and web._status == "idle"
    proc.kill.assert_called_once()


def test_stop_drains_last_log_before_restarting(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    for turn in range(2):
        finished = threading.Event()
        def output():
            assert finished.wait(5)
            yield f"final line {turn}"

        proc = Mock()
        proc.stdout = output()
        proc.poll.side_effect = lambda: 0 if finished.is_set() else None
        proc.terminate.side_effect = finished.set
        proc.wait.return_value = 0
        with patch("web_ui.subprocess.Popen", return_value=proc), patch.object(web._job_guard, "bind"):
            assert web.start_task({"mode": "dry", "brain": "rule"})[0]
            reader = web._log_reader
            assert reader is not None
            assert web.stop_task()[0]
        assert not reader.is_alive() and web._log_reader is None
        status = web.get_status()
        assert status["status"] == "idle"
        assert status["logs"][-2]["text"] == f"final line {turn}"
        assert "已退出" in status["logs"][-1]["text"]


def test_logs_and_strategy_preferences(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    assert web._process_log_level("[ERR] child return error") == "error"
    assert web._process_log_level("[Step 01] -> 购买") == "info"
    assert web._process_log_level("启动任务，按 Ctrl+C 可随时安全停止") == "info"
    assert web.get_status(9999)["logs"]
    assert web.get_status()["log_session"]
    meta = web._meta_cache
    for faction, ids in RULE_PREFERENCES.items():
        assert meta["rule_preferences"][faction] == [LABELS[sid] for sid in ids]
        assert opening_preferences("", faction, set()) == ids
    for filename, entry in MODEL_DISPLAY_CATALOG.items():
        assert [LABELS[sid] for sid in opening_preferences(filename, "", set())] == list(entry[3])
    assert opening_preferences("kjerag_v7_grid.onnx", "谢拉格", set())[0] == "band_kjerag2"
