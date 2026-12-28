"""抓包快速休整入口与跨局连续结算状态机回归测试（纯假设备 + 模拟桥接器，全离线零网络）。"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.coop_support import COOP_ALPHAARK_DEFAULT_FALLBACKS
from agent.main import StrongholdAgentController
from agent.vision import OcrBox, StrongholdVision


SETTLEMENT_BOX = (964, 590, 294, 130)


class _FakeJob:
    def __init__(self, result: Any = None) -> None:
        self._result = result

    def wait(self) -> "_FakeJob":
        return self

    def get(self) -> Any:
        return self._result


class _FakeController:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []

    def post_screencap(self) -> _FakeJob:
        return _FakeJob(self.image)

    def post_click(self, x: int, y: int) -> _FakeJob:
        self.clicks.append((x, y))
        return _FakeJob(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int) -> _FakeJob:
        self.swipes.append((x1, y1, x2, y2, dur))
        return _FakeJob(True)


class _FakePacketBridge:
    """模拟抓包桥接器：严格复用 is_rest_turn_ready / execute_rest_turn 契约。"""

    def __init__(self, owner: StrongholdAgentController, *, with_pf_state: bool = False) -> None:
        self.owner = owner
        self.ready = False
        self.reason = "当前协议状态尚未切入休整期"
        self.in_battle = False
        self.ready_checks = 0
        self.rest_calls = 0
        self.ocr_suspends = 0
        self._next_handler: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
        self.pf = (
            SimpleNamespace(
                state=SimpleNamespace(
                    round_num=None,
                    roster_known=True,
                    is_rest_phase=False,
                    in_promo_pick=False,
                )
            )
            if with_pf_state
            else None
        )

    def arm_rest_turn(
        self,
        *,
        round_num: int | None = 14,
        strategy_id: str = "band_bonus",
        custom_result: dict[str, Any] | None = None,
        on_exec: Callable[["_FakePacketBridge"], None] | None = None,
    ) -> None:
        self.ready = True
        self.reason = ""
        self.in_battle = False
        if self.pf is not None:
            self.pf.state.round_num = round_num
            self.pf.state.roster_known = True
            self.pf.state.is_rest_phase = True
            self.pf.state.in_promo_pick = False

        def _run(_ctrl: Any, cfg: dict[str, Any]) -> dict[str, Any]:
            self.ready = False
            if on_exec is not None:
                on_exec(self)
            if custom_result is not None:
                return dict(custom_result)
            eff_strategy = str(self.owner.match_strategy_id or cfg.get("strategy_id") or strategy_id)
            self.owner.match_strategy_id = eff_strategy
            self.owner._last_turn_round = round_num
            self.owner.occupied_board_cells.add((2, 1))
            self.owner.board_unit_records[(2, 1)] = "能天使"
            if self.pf is not None:
                self.pf.state.is_rest_phase = False
            return {
                "ok": True,
                "degraded": False,
                "degraded_reason": "",
                "observe_aborted": False,
                "actions": ["准备就绪"],
                "ready_clicked": True,
                "round": round_num,
            }

        self._next_handler = _run

    def is_rest_turn_ready(self) -> tuple[bool, str]:
        self.ready_checks += 1
        return self.ready, self.reason

    def is_in_battle(self) -> bool:
        return self.in_battle

    @contextmanager
    def suspend_projection_for_ocr(self):
        self.ocr_suspends += 1
        yield

    def execute_rest_turn(self, controller: Any, cfg: dict[str, Any]) -> dict[str, Any]:
        self.rest_calls += 1
        if self._next_handler is not None:
            return self._next_handler(controller, cfg)
        return {"ok": False, "degraded": True, "degraded_reason": "unarmed"}


def _make_controller(tmp_path: Path, ocr_label_ref: list[str]) -> StrongholdAgentController:
    dbg = tmp_path / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    core = StrongholdAgentController(
        preview_path=dbg / "last_self_check.png",
        control_path=dbg / "manual_control.json",
        state_path=dbg / "ai_memory_state.json",
        override_path=dbg / "memory_override.json",
        preset_path=tmp_path / "presets" / "custom_presets.json",
    )
    core.vision = StrongholdVision(
        core.geo,
        core.data_dir,
        ocr_fn=lambda _im, _rect: ([OcrBox(ocr_label_ref[0], 100, 200, 200, 60)] if ocr_label_ref[0] else []),
    )
    return core


@pytest.mark.parametrize("title", ["模拟完成", "模拟中断"])
def test_coop_records_own_result_before_team_page_and_counts_once(tmp_path, title):
    from run_live import _auto_flow_override

    node = "Stronghold_SettlementReport"
    assert not _auto_flow_override(True, {}, play_mode="solo").get(node, {}).get("enabled")
    single = _auto_flow_override(False, {}, play_mode="coop")[node]
    assert single["next"] == [] and single["custom_action_param"]["auto_next"] is False
    report = _auto_flow_override(True, {}, play_mode="coop")[node]
    assert report["enabled"] and report["next"] == ["Stronghold_AutoPlay"]
    core = _make_controller(tmp_path, [""])
    core._play_mode = "coop"
    core._last_turn_round = 7
    core.match_strategy_id = "band_ioleta"
    core._packet_bridge = SimpleNamespace(is_spectating=True)
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    core.vision._run_ocr = lambda *a: (
        [OcrBox(title, 160, 203, 222, 48)] if a[-1].x < 500 else [OcrBox("下一步", 1086, 636, 100, 42)]
    )
    result = core.execute_match_flow(None, device, report["custom_action_param"], box=(160, 203, 222, 48))
    assert result["clicked"] and device.clicks == [(1136, 657)]
    assert core._match_results == [title] and core._matches_finished == 1
    assert core._next_opening_strategy == ("coop", "band_ioleta")
    nodes = _auto_flow_override(True, {}, play_mode="coop")
    home = nodes["Stronghold_FlowReturnHomeOcr"]["custom_action_param"]
    search = nodes["Stronghold_FlowCoopSearch"]["custom_action_param"]
    boxes = [OcrBox("返回主页", 860, 650, 110, 40), OcrBox("继续搜寻", 1115, 650, 110, 40)]
    core.vision._run_ocr = lambda *a: boxes
    result = core.execute_match_flow(None, device, home, box=SETTLEMENT_BOX)
    assert result["clicked"] and device.clicks[-1] == (915, 670)
    assert not core.execute_match_flow(None, device, search)["clicked"]
    device.image[630:695, 1080:1250] = (175, 200, 5)
    boxes[:] = [OcrBox("个人模拟", 950, 548, 89, 30), OcrBox("联合模拟", 1129, 550, 77, 25),
                OcrBox("搜寻队友", 1091, 643, 145, 45)]
    assert core.execute_match_flow(None, device, search)["clicked"]
    boxes[:] = [OcrBox("请选择模拟难度", 1021, 26, 182, 25), OcrBox("开始搜寻", 1080, 636, 146, 45)]
    assert core.execute_match_flow(None, device, search)["clicked"]
    assert device.clicks == [(1136, 657), (915, 670), (1164, 666), (1153, 658)]
    assert core._next_opening_strategy == ("coop", "band_ioleta")
    assert core._match_results == [title] and core._matches_finished == 1


@pytest.mark.parametrize("case", ["solo", "paused", "uncertain", "team", "stale", "duplicate", "commands"])
def test_coop_report_requires_confirmed_next_and_own_title(tmp_path, case):
    core = _make_controller(tmp_path, [""])
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    title = OcrBox("模拟中断" if case != "stale" else "中断连接", 130, 180, 177, 50)
    button = OcrBox("返回主页" if case == "team" else "下一步", 1086, 636, 100, 42,
                    score=0.8 if case == "uncertain" else 1.0)
    core.vision._run_ocr = lambda *a: [title] if a[-1].x < 500 else [button] * (2 if case == "duplicate" else 1)
    core.read_manual_control = lambda: {"paused": case == "paused", "pending_commands": ["click"] if case == "commands" else []}
    cfg = {"step": "settlement", "play_mode": "solo" if case == "solo" else "coop", "personal_report": True}
    result = core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)
    assert not result["clicked"] and not device.clicks
    assert not core._match_settled and core._matches_finished == 0


@pytest.mark.parametrize("home_x", [915, 1170, None])
def test_coop_team_return_uses_fresh_home_label_not_search_or_stale_box(tmp_path, home_x):
    from run_live import _auto_flow_override

    cfg = _auto_flow_override(True, {}, play_mode="coop")
    assert cfg["Stronghold_FlowReturnHomeOcr"]["roi"][0] < 844
    assert "Stronghold_FlowReturnHomeOcr" not in _auto_flow_override(True, {}, play_mode="solo")
    core = _make_controller(tmp_path, [""])
    core._play_mode = "coop"
    core._match_settled = True
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    boxes = [] if home_x == 1170 else [OcrBox("继续搜寻", 1115, 650, 110, 40, .99)]
    if home_x:
        boxes.append(OcrBox("返回主页", home_x-55, 650, 110, 40, .99))
    core.vision._run_ocr = lambda *args: boxes
    for node in ("Stronghold_FlowReturnHomeOcr", "Stronghold_FlowReturnHome"):
        result = core.execute_match_flow(None, device, cfg[node]["custom_action_param"], box=(1115, 650, 110, 40))
        assert result["clicked"] == bool(home_x)
    assert device.clicks == ([(home_x, 670)] * 2 if home_x else [])
    assert core._matches_finished == 0


def test_packet_fast_three_matches_repeated_settlement_and_strategy_inheritance(tmp_path: Path) -> None:
    """连续 3 局快速休整 + 跨局继承策略 + 每局 2 次同一结算动画：每局记 1 次、清旧局、不误报卡住。"""
    ocr_text = [""]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core)
    core._packet_bridge = bridge
    core._get_brain("rule", "")

    rest_cfg = {
        "brain": "rule",
        "model_path": "",
        "strategy_id": "band_bonus",
        "auto_ready": True,
    }
    expected_outcomes = ["模拟完成", "模拟中断", "模拟完成"]

    for match_idx, outcome in enumerate(expected_outcomes, start=1):
        core._strategy_attempts = 2
        bridge.arm_rest_turn(round_num=14, strategy_id="band_bonus")
        prev_ready_checks = bridge.ready_checks

        rest_res = core.execute_rest_turn(None, ctrl, rest_cfg)
        assert rest_res["ok"] is True
        assert bridge.rest_calls == match_idx
        assert bridge.ready_checks == prev_ready_checks + 1
        assert bridge.ocr_suspends == 0
        # 确认进入新回合后：跨局策略与局内状态正常继承/保留，上局结算去重与流程计数全部解除
        assert core.match_strategy_id == "band_bonus"
        assert core._last_turn_round == 14
        assert (2, 1) in core.occupied_board_cells
        assert core._match_settled is False
        assert core._strategy_attempts == 0
        assert core._flow_last_step == ""
        assert core._flow_repeat == 0

        ocr_text[0] = outcome
        settle_param = {"step": "settlement", "label": "返回主页", "auto_next": True}
        s1 = core.execute_match_flow(None, ctrl, settle_param, box=SETTLEMENT_BOX)
        assert s1["clicked"] is True
        assert s1["repeat"] == 1
        assert core._flow_repeat == 1
        assert core._flow_last_step == "settlement"
        assert core._matches_finished == match_idx
        assert core._match_settled is True
        assert core._last_turn_round == 0
        assert core.match_strategy_id is None
        assert core.occupied_board_cells == set()
        assert core.board_unit_records == {}

        # 结算动画未退完期间发生普通轮询（无新的就绪休整）+ 第 2 次命中同一结算动画：只补点不重复计数
        ocr_text[0] = ""
        hit_poll, _ = core.check_rest_phase(None, img)
        assert hit_poll is False
        assert core._match_settled is True

        ocr_text[0] = outcome
        s2 = core.execute_match_flow(None, ctrl, settle_param, box=SETTLEMENT_BOX)
        assert s2["clicked"] is True
        assert s2["repeat"] == 2
        assert core._flow_repeat == 2
        assert core._matches_finished == match_idx
        assert core._match_results == expected_outcomes[:match_idx]

    assert core._matches_finished == 3
    assert core._match_results == ["模拟完成", "模拟中断", "模拟完成"]
    assert len(ctrl.clicks) == 6
    assert list((tmp_path / "debug").glob("flow_stuck_*.png")) == []


@pytest.mark.parametrize(
    "mode,auto_next,extra,available,expected",
    [
        ("solo", True, {}, ("band_bonus", "band_amiya"), "band_amiya"),
        ("solo", True, {"strategy_id": "auto"}, ("band_bonus", "band_amiya"), "band_amiya"),
        ("solo", False, {}, ("band_bonus", "band_amiya"), "band_bonus"),
        ("solo", True, {"strategy_id": "band_bonus"}, ("band_bonus", "band_amiya"), "band_bonus"),
        ("solo", True, {"strategy_id": "band_bonus", "lock_strategy": True}, ("band_bonus", "band_amiya"), "band_bonus"),
        ("solo", True, {}, ("band_bonus",), "band_bonus"),
        ("coop", True, {}, ("band_bonus", "band_amiya"), "band_amiya"),
        ("coop", True, {"strategy_fallbacks": list(COOP_ALPHAARK_DEFAULT_FALLBACKS)}, ("band_bonus", "band_amiya"), "band_amiya"),
        ("coop", True, {"strategy_fallbacks": ["band_bonus", "band_amiya"]}, ("band_bonus", "band_amiya"), "band_bonus"),
        ("coop", True, {}, ("band_bonus", "band_amiya:taken"), "band_bonus"),
        ("coop", True, {"strategy_fallbacks": ["band_bonus"]}, ("band_bonus", "band_amiya"), "band_bonus"),
        ("coop", True, {"play_mode": "solo"}, ("band_bonus", "band_amiya"), "band_bonus"),
    ],
)
def test_next_opening_uses_actual_strategy_only_when_available(
    tmp_path: Path, monkeypatch, mode, auto_next, extra, available, expected,
) -> None:
    """用与默认策略不同的手动改选，验证结算后重新选策及人工优先级。"""
    from agent.actions import NativeMaaActions
    from agent.alphaark_policy import AlphaArkBrain
    from agent.vision import StrategyCandidateReading

    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *args: None)
    core = _make_controller(tmp_path, ["模拟完成"])
    core.set_play_mode(mode)
    device = _FakeController(np.zeros((720, 1280, 3), dtype=np.uint8))
    core._last_turn_round = 15
    core.match_strategy_id = "band_bonus"
    core.apply_memory_override({"match": {"strategy_id": "band_amiya"}})
    assert core.match_strategy_id == "band_amiya"
    core.occupied_board_cells.add((1, 2))
    core.match_banned_core.add("炎")
    for _ in range(2):
        core.execute_match_flow(None, device, {"step": "settlement", "auto_next": auto_next}, box=SETTLEMENT_BOX)
    assert core._matches_finished == 1
    assert not core.occupied_board_cells and not core.match_banned_core and core.match_strategy_id is None
    assert "strategy_id" not in core._override_locked_fields
    assert bool(device.clicks) is auto_next

    # 使用原版的候选排序，只替换引擎进程和图像输入。
    brain = MagicMock(variant="alphaark", active_engine_name="AlphaArk", model_only=False,
                      avoid_covenants=set(), _override_locked_fields=set())
    brain.predict_opening_strategy = AlphaArkBrain.predict_opening_strategy.__get__(brain)
    monkeypatch.setattr(core, "_get_brain", lambda *args, **kwargs: brain)
    cards = []
    for i, label in enumerate(available):
        sid, _, status = label.partition(":")
        cards.append(StrategyCandidateReading(sid, sid, "", 25, (300 + i * 180, 260), 0.99, "portrait", taken=status == "taken"))
    monkeypatch.setattr(core.vision, "read_strategy_pick_screen", lambda *a, **kw: (True, cards, (1080, 620)))
    monkeypatch.setattr(core.vision, "read_strategy_detail_panel", lambda *a: (None, None, False))
    cfg = {"brain": "onnx", "model_path": "alphaark", "play_mode": mode, "dry_run": True, **extra}
    result = core.execute_pick_strategy(None, device, cfg)
    assert result["picked"] == expected
    assert core.match_strategy_id == expected


@pytest.mark.parametrize(
    "selected,engine,round_num,expected,engine_note",
    [
        ("band_amiya", "band_bonus", 15, "band_amiya", False),
        (None, "band_bonus", 15, "band_bonus", True),
        (None, "band_bonus", 0, "未知", False),
        (None, "unknown", 15, "未知", False),
    ],
)
def test_settlement_reports_rejoin_engine_without_committing_unseen_pick(
    tmp_path: Path, capsys, selected, engine, round_num, expected, engine_note,
) -> None:
    core = _make_controller(tmp_path, ["模拟完成"])
    device = _FakeController(np.zeros((720, 1280, 3), dtype=np.uint8))
    core._last_turn_round = round_num
    core.match_strategy_id = selected
    core._active_brain = SimpleNamespace(env=SimpleNamespace(strategy_id=engine))
    core.execute_match_flow(None, device, {"step": "settlement", "auto_next": True}, box=SETTLEMENT_BOX)
    log = capsys.readouterr().out
    assert f"策略={expected} |" in log
    assert ("策略来源=引擎记录" in log) is engine_note
    assert core._next_opening_strategy == (("solo", selected) if selected else None)


def test_auto_next_false_keeps_settlement_without_click_or_recount(tmp_path: Path) -> None:
    """auto_next=False 结算只记 1 次战绩并清空局内状态，不点击返回且重复识别不重复计数。"""
    ocr_text = ["模拟中断"]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core)
    core._packet_bridge = bridge

    bridge.arm_rest_turn(round_num=11, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    assert core._last_turn_round == 11
    assert core._match_settled is False

    res1 = core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": False},
        box=SETTLEMENT_BOX,
    )
    assert res1["clicked"] is False
    assert res1["reason"] == "report_kept"
    assert ctrl.clicks == []
    assert core._matches_finished == 1
    assert core._match_results == ["模拟中断"]
    assert core._last_turn_round == 0
    assert core._match_settled is True

    res2 = core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": False},
        box=SETTLEMENT_BOX,
    )
    assert res2["clicked"] is False
    assert res2["reason"] == "report_kept"
    assert ctrl.clicks == []
    assert core._matches_finished == 1
    assert core._match_results == ["模拟中断"]


def test_empty_poll_failure_or_pause_cannot_forge_new_match(tmp_path: Path) -> None:
    """空轮询、降级失败、观测中止或人工暂停均不得伪造新对局解除 _match_settled。"""
    ocr_text = ["模拟完成"]
    core = _make_controller(tmp_path, ocr_text)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl = _FakeController(img)
    bridge = _FakePacketBridge(core, with_pf_state=True)
    core._packet_bridge = bridge

    # 第 1 局正常快速休整并完成结算
    bridge.arm_rest_turn(round_num=14, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 1
    assert core._match_settled is True
    assert core._last_turn_round == 0

    # 1) 降级/超时失败不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": False, "degraded": True, "degraded_reason": "ack_timeout", "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    # 2) AlphaArk 观测中止不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "observe_aborted": True, "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    # 3) 排空报文后离开休整期/无有效回合的空轮询（含带 pf.state 与纯模拟 bridge 两种形态）不能重置 _match_settled
    bridge.arm_rest_turn(
        round_num=14,
        custom_result={"ok": True, "degraded": False, "degraded_reason": "", "actions": [], "ready_clicked": False},
        on_exec=lambda b: setattr(b.pf.state, "is_rest_phase", False),
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": [], "ready_clicked": False, "round": None},
        on_exec=lambda b: setattr(b.pf.state, "round_num", None),
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True

    plain_bridge = _FakePacketBridge(core, with_pf_state=False)
    core._packet_bridge = plain_bridge
    plain_bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": [], "ready_clicked": False},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True
    core._packet_bridge = bridge

    # 4) 人工暂停期间不能绕过暂停重置 _match_settled
    core._control_path.write_text(json.dumps({"paused": True}), encoding="utf-8")
    bridge.arm_rest_turn(
        round_num=1,
        custom_result={"ok": True, "actions": ["准备就绪"], "ready_clicked": True, "round": 1},
    )
    core.execute_rest_turn(None, ctrl, {"brain": "rule"})
    assert core._match_settled is True
    core._control_path.write_text(json.dumps({"paused": False}), encoding="utf-8")

    # 期间未进入真实新回合：重复命中结算画面仍不重复计数
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 1
    assert core._match_results == ["模拟完成"]

    # 真正进入第 2 局有效休整回合后才解除结算锁并允许第 2 局正常计分
    bridge.arm_rest_turn(round_num=1, strategy_id="band_bonus")
    core.execute_rest_turn(None, ctrl, {"brain": "rule", "strategy_id": "band_bonus"})
    assert core._match_settled is False
    ocr_text[0] = "模拟中断"
    core.execute_match_flow(
        None,
        ctrl,
        {"step": "settlement", "label": "返回主页", "auto_next": True},
        box=SETTLEMENT_BOX,
    )
    assert core._matches_finished == 2
    assert core._match_results == ["模拟完成", "模拟中断"]
    assert core._last_turn_round == 0
