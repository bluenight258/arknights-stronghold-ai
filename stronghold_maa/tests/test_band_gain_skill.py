"""铃兰主动技（band_gain「御守之力」）全链路 TDD 测试套件。"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_policy import AlphaArkBrain
from agent.geometry import StrongholdGeometry
from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState
from agent.onnx_brain import resolve_data_dir
from agent.vision import LiveScreenState, ShopSlotReading, StrongholdVision
from test_alphaark_live import DemoRunner, demo, scene, screen
from test_live_guards import game


def _make_hsv_circle_image(
    geo: StrongholdGeometry,
    w: int,
    h: int,
    ui_scale: float,
    hsv_color: tuple[int, int, int],
    *,
    bg_bgr: tuple[int, int, int] = (40, 40, 40),
) -> np.ndarray:
    img = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    _, _, vw, vh = geo.resolve_viewport(w, h)
    bs = geo.base_scale(vw, vh)
    radius = max(8, int(round(36.0 * bs)))
    pt = geo.active_strategy_btn(w, h, ui_scale)
    bgr = tuple(
        int(x)
        for x in cv2.cvtColor(np.uint8([[list(hsv_color)]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cv2.circle(img, (pt.x, pt.y), radius + 2, bgr, thickness=-1)
    return img


def _make_recording_ctrl() -> tuple[SimpleNamespace, list[tuple]]:
    events: list[tuple] = []

    class _Job:
        succeeded = True

        def wait(self):
            return self

    def _rec(name: str):
        def _fn(*args):
            events.append((name, *args))
            return _Job()
        return _fn

    ctrl = SimpleNamespace(
        info={},
        post_click=_rec("click"),
        post_swipe=_rec("swipe"),
        post_touch_down=_rec("down"),
        post_touch_move=_rec("move"),
        post_touch_up=_rec("up"),
    )
    return ctrl, events


def test_packet_fast_projects_band_gain_command_left_to_strategy_skill_ready() -> None:
    st_pm = PacketMatchState()
    ev_ready = PacketEvent(
        seq=1,
        ts=10.0,
        kind="round_sync",
        payload={
            "round_num": 2,
            "is_rest_phase": True,
            "money": 5,
            "level": 1,
            "strategy_id": "band_gain",
            "command": {
                "id": "aceffect_band_97",
                "name": "御守之力",
                "band": "band_gain",
                "strategy_id": "band_gain",
                "kind": "active",
                "cost": 0,
                "used": 0,
                "limit": 1,
                "left": 1,
            },
        },
    )
    st_pm.apply_event(ev_ready)
    assert st_pm.strategy_command_id == "aceffect_band_97"
    assert st_pm.strategy_command_strategy_id == "band_gain"
    assert st_pm.strategy_command_left == 1
    assert st_pm.strategy_command_used == 0
    assert st_pm.strategy_command_limit == 1
    assert st_pm.strategy_command_cost == 0
    assert st_pm.strategy_command_round == 2
    assert st_pm.strategy_skill_ready is True
    live = st_pm.to_live_screen_state()
    assert live.strategy_skill_ready is True

    # 同回合带消耗费用且余额不足 -> False；恢复余额 -> True
    st_pm.apply_event(
        PacketEvent(
            seq=2,
            ts=11.0,
            kind="round_sync",
            payload={
                "round_num": 2,
                "money": 1,
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 2,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_pm.strategy_skill_ready is False
    st_pm.apply_event(
        PacketEvent(seq=3, ts=11.5, kind="round_sync", payload={"round_num": 2, "money": 3})
    )
    assert st_pm.strategy_skill_ready is True

    # 已使用次数耗尽 -> False
    st_pm.apply_event(
        PacketEvent(
            seq=4,
            ts=12.0,
            kind="round_sync",
            payload={
                "round_num": 2,
                "money": 3,
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 1,
                    "limit": 1,
                    "left": 0,
                },
            },
        )
    )
    assert st_pm.strategy_skill_ready is False
    assert st_pm.to_live_screen_state().strategy_skill_ready is False

    # 切入新回合（无 command 字段）必须清空，严禁跨回合残留
    st_pm.apply_event(
        PacketEvent(seq=5, ts=20.0, kind="round_sync", payload={"round_num": 3, "money": 6})
    )
    assert st_pm.strategy_command_id == ""
    assert st_pm.strategy_command_strategy_id == ""
    assert st_pm.strategy_command_left is None
    assert st_pm.strategy_command_used is None
    assert st_pm.strategy_command_limit is None
    assert st_pm.strategy_command_cost == 0
    assert st_pm.strategy_command_round is None
    assert st_pm.strategy_skill_ready is None
    assert st_pm.to_live_screen_state().strategy_skill_ready is None

    # 同帧切换至 R4 并携带新 command 应直接投影为 R4 就绪
    st_pm.apply_event(
        PacketEvent(
            seq=6,
            ts=30.0,
            kind="round_sync",
            payload={
                "round_num": 4,
                "money": 6,
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_skill_ready is True

    # 重开新局必须完整复位
    st_pm.reset_for_new_match()
    assert st_pm.strategy_command_id == ""
    assert st_pm.strategy_command_limit is None
    assert st_pm.strategy_skill_ready is None


def test_vision_detect_active_strategy_ready_bright_dim_and_ambiguous() -> None:
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    vis = StrongholdVision(geo, data_dir)

    bright_img = _make_hsv_circle_image(geo, 1280, 720, 1.0, (30, 180, 210))
    assert vis.detect_active_strategy_ready(bright_img, ui_scale=1.0) is True

    dim_img = _make_hsv_circle_image(geo, 1280, 720, 1.0, (0, 10, 90))
    assert vis.detect_active_strategy_ready(dim_img, ui_scale=1.0) is False

    dark_img = _make_hsv_circle_image(geo, 1280, 720, 1.0, (30, 180, 12))
    assert vis.detect_active_strategy_ready(dark_img, ui_scale=1.0) is None

    ambig_img = _make_hsv_circle_image(geo, 1280, 720, 1.0, (25, 45, 110))
    assert vis.detect_active_strategy_ready(ambig_img, ui_scale=1.0) is None

    tiny_img = np.full((60, 100, 3), 200, dtype=np.uint8)
    assert vis.detect_active_strategy_ready(tiny_img, ui_scale=1.0) is None

    # 校验 1080p 与 0.9 缩放锚点（k=0.9 与 k=1.0 圆心相距约 22px，分别验证亮态/灰态）
    scaled_bright = _make_hsv_circle_image(geo, 1920, 1080, 0.9, (22, 165, 200))
    scaled_dim = _make_hsv_circle_image(geo, 1920, 1080, 0.9, (0, 10, 90))
    assert vis.detect_active_strategy_ready(scaled_bright, ui_scale=0.9) is True
    assert vis.detect_active_strategy_ready(scaled_dim, ui_scale=0.9) is False


def test_actions_drag_active_strategy_collapses_shop_before_board_and_bench_drag(monkeypatch) -> None:
    data_dir = resolve_data_dir()
    geo = StrongholdGeometry(data_dir, roi_config_path=None)
    ctrl, events = _make_recording_ctrl()
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *a: None)
    actor = NativeMaaActions(ctrl, geo, 1280, 720, dry_run=False, ui_scale=1.0)

    collapse_pt = geo.open_or_close_shop_btn(1280, 720, 1.0)
    origin_pt = geo.active_strategy_btn(1280, 720, 1.0)
    board_dst = geo.board_cell_point(2, 1, 1280, 720, shop_expanded=False)
    bench_dst = geo.bench_slot_point(9, 1280, 720, shop_expanded=False, k=1.0)

    actor.drag_active_strategy_to_board_cell(2, 1, shop_expanded=True)
    assert events[0] == ("click", collapse_pt.x, collapse_pt.y)
    assert events[1] == ("down", origin_pt.x, origin_pt.y)
    last_move = [e for e in events if e[0] == "move"][-1]
    assert (last_move[1], last_move[2]) == (board_dst.x, board_dst.y)
    assert events[-1] == ("up",)

    events.clear()
    actor.drag_active_strategy_to_bench_slot(9, shop_expanded=True)
    assert events[0] == ("click", collapse_pt.x, collapse_pt.y)
    assert events[1] == ("down", origin_pt.x, origin_pt.y)
    last_move = [e for e in events if e[0] == "move"][-1]
    assert (last_move[1], last_move[2]) == (bench_dst.x, bench_dst.y)
    assert events[-1] == ("up",)

    # 若商店已收起则不重复点击收起按钮
    events.clear()
    actor.drag_active_strategy_to_board_cell(2, 1, shop_expanded=False)
    assert events[0] == ("down", origin_pt.x, origin_pt.y)


def test_policy_translates_strategy_skill_for_board_and_bench_and_respects_locks(demo) -> None:
    o, b, _r, st, _device = demo
    b.set_strategy("band_gain")

    # strategy_skill_ready 为 None / False 时一律向引擎传 False
    st.strategy_skill_ready = None
    assert b.observe(o, st, (), map_id="m10").state["strategy_skill_ready"] is False
    st.strategy_skill_ready = False
    assert b.observe(o, st, (), map_id="m10").state["strategy_skill_ready"] is False

    # 仅在 True 且未标记冷却时传 True
    st.strategy_skill_ready = True
    seat = b.observe(o, st, (), map_id="m10")
    assert seat.state["strategy_skill_ready"] is True

    board_uid = seat.state["board"][0]["uid"]
    bench_uid = seat.state["bench"][0]["uid"]
    board_name = seat.identity(board_uid)["name"]
    bench_name = seat.identity(bench_uid)["name"]

    ch_board = b._candidate(
        {"kind": "strategy_skill", "target_uid": board_uid, "logit": 5.0},
        seat, st, set(), set(), True,
    )
    assert ch_board.kind == "strategy_skill"
    assert ch_board.slot is None
    assert f"对「{board_name}」释放御守之力(场上 (3, 3))" == ch_board.label

    ch_bench = b._candidate(
        {"kind": "strategy_skill", "target_uid": bench_uid, "logit": 5.0},
        seat, st, set(), set(), True,
    )
    assert ch_bench.kind == "strategy_skill"
    assert ch_bench.slot == 9
    assert f"对「{bench_name}」释放御守之力(整备 #9)" == ch_bench.label

    # 锁与屏蔽校验
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": board_uid}, seat, st, {"board"}, set(), True),
        str,
    )
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": bench_uid}, seat, st, {"bench"}, set(), True),
        str,
    )
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": board_uid}, seat, st, set(), {"strategy_skill"}, True),
        str,
    )
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": board_uid}, seat, st, set(), {("unverified", board_uid)}, True),
        str,
    )
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": board_uid}, seat, st, set(), {("strategy_skill", board_uid)}, True),
        str,
    )
    assert isinstance(
        b._candidate({"kind": "strategy_skill", "target_uid": True}, seat, st, set(), set(), True),
        str,
    )

    # 本回合已标记冷却 -> observe 强制写 False
    b._strategy_skill_blocked_round = st.round_num
    assert b.observe(o, st, (), map_id="m10").state["strategy_skill_ready"] is False


def test_band_gain_skill_obscured_ocr_and_two_retry_cap_fallback(demo, monkeypatch, capsys) -> None:
    o, b, runner, st, device = demo
    b.set_strategy("band_gain")
    st.strategy_skill_ready = None
    o.vision.detect_active_strategy_ready = Mock(return_value=None)
    board_uid = b.observe(o, st, (), map_id="m10").state["board"][0]["uid"]
    runner.rows = [
        {"kind": "strategy_skill", "target_uid": board_uid, "logit": 9.0},
        {"kind": "end", "logit": 1.0},
    ]

    drag_board = Mock()
    monkeypatch.setattr(NativeMaaActions, "drag_active_strategy_to_board_cell", drag_board)
    monkeypatch.setattr(AlphaArkTurn, "_reposition", lambda self, _seat: None)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False, ui_scale=1.0)
    turn = AlphaArkTurn(o, b, None, device, 1.0, [])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # A. 遮挡导致 OCR 返回 None：必须保守传 False，绝不释放主动技，平滑回退 end
    turn.step(actor, st, frame, set(), set(), "m10", lambda _s: True)
    last_rank = [c for c in runner.calls if c[0] == "rank"][-1][1]
    assert last_rank["strategy_skill_ready"] is False
    drag_board.assert_not_called()
    assert turn.ended is True

    # B. preview=True 绝不拖拽也不变更重试计数
    turn_prev = AlphaArkTurn(o, b, None, device, 1.0, [])
    st_ready = copy.deepcopy(st)
    st_ready.strategy_skill_ready = True
    turn_prev.step(actor, st_ready, frame, set(), set(), "m10", lambda _s: True, preview=True)
    drag_board.assert_not_called()
    assert turn_prev._strategy_skill_attempts == 0
    assert turn_prev._strategy_skill_spent_round is None
    assert "御守之力" in turn_prev._preview["actions"][0]

    # C. OCR 兜底检测到就绪，但连续 2 次回执仍未转灰（始终返回 True）：第 2 次后强制冷却并在第 3 步回退 end
    o.vision.detect_active_strategy_ready = Mock(return_value=True)
    turn_retry = AlphaArkTurn(o, b, None, device, 1.0, [])
    turn_retry.step(actor, st, frame, set(), set(), "m10", lambda _s: True)
    assert drag_board.call_count == 1
    assert turn_retry._strategy_skill_attempts == 1
    assert turn_retry._strategy_skill_spent_round is None
    assert turn_retry.ended is False

    turn_retry.step(actor, st, frame, set(), set(), "m10", lambda _s: True)
    assert drag_board.call_count == 2
    assert turn_retry._strategy_skill_attempts == 2
    assert turn_retry._strategy_skill_spent_round == 2
    assert b._strategy_skill_blocked_round == 2
    out = capsys.readouterr().out
    assert "[御守之力] 连续 2 次未确认生效，本回合转入冷却并回退常规决策" in out
    assert "[御守之力] 御守之力" not in out

    # 第 3 步仍在第 2 回合：强制写 False 并屏蔽 strategy_skill，直接回退常规 end，绝不第 3 次拖拽
    turn_retry.step(actor, st, frame, set(), set(), "m10", lambda _s: True)
    assert drag_board.call_count == 2
    last_rank_after = [c for c in runner.calls if c[0] == "rank"][-1][1]
    assert last_rank_after["strategy_skill_ready"] is False
    assert turn_retry.ended is True

    # 切到第 3 回合：重试计数与冷却自动复位
    st_r3 = copy.deepcopy(st)
    st_r3.round_num = 3
    turn_retry.ended = False
    turn_retry.step(actor, st_r3, frame, set(), set(), "m10", lambda _s: True)
    assert drag_board.call_count == 3
    assert turn_retry._strategy_skill_attempts == 1

    # D. 抓包模式按 command id=aceffect_band_97 识别并确认生效（command 未带 strategy_id，但当前策略为 band_gain）
    o.info_source = "packet"
    b.set_strategy("band_gain")
    o.match_strategy_id = ""
    pk_state = PacketMatchState(
        round_num=4,
        money=5,
        strategy_command_id="aceffect_band_97",
        strategy_command_limit=1,
        strategy_command_used=0,
        strategy_command_left=1,
        strategy_command_round=4,
        strategy_skill_ready=True,
    )
    o._packet_bridge = SimpleNamespace(state=pk_state)

    def _consume_skill(*_a, **_kw):
        pk_state.strategy_command_used = 1
        pk_state.strategy_command_left = 0
        pk_state.strategy_skill_ready = False

    drag_board.reset_mock()
    drag_board.side_effect = _consume_skill
    st_r4 = copy.deepcopy(st)
    st_r4.round_num = 4
    st_r4.strategy_skill_ready = True
    turn_pk = AlphaArkTurn(o, b, None, device, 1.0, [])
    turn_pk._verified_details[("board", (3, 3))] = ("old", None)
    turn_pk._reviewed_slots.add(9)
    turn_pk.step(actor, st_r4, frame, set(), set(), "m10", lambda _s: True)
    assert drag_board.call_count == 1
    assert turn_pk._strategy_skill_spent_round == 4
    assert b._strategy_skill_blocked_round == 4
    assert turn_pk._verified_details == {}
    assert turn_pk._reviewed_slots == set()


def test_non_band_gain_command_never_enables_or_drags_strategy_skill(demo, monkeypatch) -> None:
    # 1) 抓包层：拜松点击型主动策略 command 必须投影为 False
    st_bison = PacketMatchState()
    st_bison.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 2,
                "money": 6,
                "strategy_id": "band_bison",
                "command": {
                    "id": "aceffect_band_bison",
                    "name": "打包速递",
                    "strategy_id": "band_bison",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_bison.strategy_skill_ready is False
    assert st_bison.to_live_screen_state().strategy_skill_ready is False

    # 即便历史 strategy_id 为 band_gain，显式携带非 band_gain command 仍必须置 False
    st_mismatch = PacketMatchState(strategy_id="band_gain")
    st_mismatch.apply_event(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="round_sync",
            payload={
                "round_num": 2,
                "money": 6,
                "command": {
                    "id": "aceffect_band_bison",
                    "strategy_id": "band_bison",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_mismatch.strategy_skill_ready is False

    # 2) 策略层与执行层：即使外部强行传入 strategy_skill_ready=True，非 band_gain 也不下发/不拖拽
    o, b, runner, st, device = demo
    o.info_source = "packet"
    o._packet_bridge = SimpleNamespace(state=st_bison)
    b.set_strategy("band_bison")
    o.match_strategy_id = "band_bison"
    st.strategy_skill_ready = True
    seat = b.observe(o, st, (), map_id="m10")
    assert seat.state["strategy_skill_ready"] is False

    board_uid = seat.state["board"][0]["uid"]
    runner.rows = [
        {"kind": "strategy_skill", "target_uid": board_uid, "logit": 9.0},
        {"kind": "end", "logit": 1.0},
    ]
    drag_board = Mock()
    monkeypatch.setattr(NativeMaaActions, "drag_active_strategy_to_board_cell", drag_board)
    monkeypatch.setattr(AlphaArkTurn, "_reposition", lambda self, _seat: None)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False, ui_scale=1.0)
    turn = AlphaArkTurn(o, b, None, device, 1.0, [])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    turn.step(actor, st, frame, set(), set(), "m10", lambda _s: True)
    last_rank = [c for c in runner.calls if c[0] == "rank"][-1][1]
    assert last_rank["strategy_skill_ready"] is False
    drag_board.assert_not_called()
    assert turn.ended is True


def test_packet_mode_missing_command_ocr_fallback_confirms_dim_icon_on_first_try(demo, monkeypatch) -> None:
    o, b, runner, st, device = demo
    o.info_source = "packet"
    b.set_strategy("band_gain")
    o.match_strategy_id = "band_gain"
    # 抓包状态无本回合 command，且拖拽后抓包字段完全不变
    pk_state = PacketMatchState(round_num=3, money=5, strategy_id="band_gain")
    o._packet_bridge = SimpleNamespace(state=pk_state)

    st_r3 = copy.deepcopy(st)
    st_r3.round_num = 3
    st_r3.money = 5
    st_r3.strategy_skill_ready = None

    board_uid = b.observe(o, st_r3, (), map_id="m10").state["board"][0]["uid"]
    runner.rows = [
        {"kind": "strategy_skill", "target_uid": board_uid, "logit": 9.0},
        {"kind": "end", "logit": 1.0},
    ]

    # 拖拽前亮态 True -> 第 1 次复拍仍亮态 True（触发单次 180ms 等待复拍）-> 第 2 次复拍转灰 False 确认生效
    detect_seq = iter([True, True, False])
    o.vision.detect_active_strategy_ready = Mock(side_effect=lambda *_a, **_kw: next(detect_seq))
    drag_board = Mock()
    monkeypatch.setattr(NativeMaaActions, "drag_active_strategy_to_board_cell", drag_board)
    sleep_calls: list[int] = []
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda _self, ms: sleep_calls.append(ms))

    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False, ui_scale=1.0)
    turn = AlphaArkTurn(o, b, None, device, 1.0, [])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    turn.step(actor, st_r3, frame, set(), set(), "m10", lambda _s: True)

    assert drag_board.call_count == 1
    assert 180 in sleep_calls
    assert turn._strategy_skill_attempts == 0
    assert turn._strategy_skill_spent_round == 3
    assert b._strategy_skill_blocked_round == 3


def test_stale_previous_round_packet_preserves_current_strategy_skill_ready() -> None:
    st_pm = PacketMatchState()
    st_pm.apply_event(
        PacketEvent(
            seq=10,
            ts=40.0,
            kind="round_sync",
            payload={
                "round_num": 4,
                "money": 6,
                "strategy_id": "band_gain",
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_skill_ready is True

    # 迟到的 R3 旧回合包（无 command 且低资金）不得误清 R4 已就绪状态
    st_pm.apply_event(
        PacketEvent(
            seq=11,
            ts=40.5,
            kind="round_sync",
            payload={"round_num": 3, "money": 0},
        )
    )
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_command_left == 1
    assert st_pm.strategy_skill_ready is True

    # 迟到的 R3 旧命令包（used=1, left=0）也不得覆盖 R4 已就绪状态
    st_pm.apply_event(
        PacketEvent(
            seq=12,
            ts=40.8,
            kind="round_sync",
            payload={
                "round_num": 3,
                "money": 0,
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 1,
                    "limit": 1,
                    "left": 0,
                },
            },
        )
    )
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_command_left == 1
    assert st_pm.strategy_skill_ready is True

    # 推进至 R5（无 command）时正常清空
    st_pm.apply_event(
        PacketEvent(
            seq=13,
            ts=50.0,
            kind="round_sync",
            payload={"round_num": 5, "money": 8},
        )
    )
    assert st_pm.strategy_command_id == ""
    assert st_pm.strategy_command_round is None
    assert st_pm.strategy_command_left is None
    assert st_pm.strategy_skill_ready is None


def test_none_round_command_cleared_on_r1_without_command() -> None:
    """round_num=None 收到 command 后进入无 command 的 R1，必须清空残留就绪态。"""
    st_pm = PacketMatchState()
    st_pm.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "money": 5,
                "strategy_id": "band_gain",
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_pm.round_num is None
    assert st_pm.strategy_skill_ready is True
    assert st_pm.to_live_screen_state().strategy_skill_ready is None

    st_pm.apply_event(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 1, "money": 5},
        )
    )
    assert st_pm.round_num == 1
    assert st_pm.strategy_command_id == ""
    assert st_pm.strategy_command_round is None
    assert st_pm.strategy_skill_ready is None
    assert st_pm.to_live_screen_state().strategy_skill_ready is None


def test_out_of_order_r3_then_r4_delta_preserves_r4_until_r5() -> None:
    """R4 有效指令遇迟到 R3 时不暴露给 R3，恢复 R4 增量不误清，进入 R5 才清空。"""
    st_pm = PacketMatchState()
    st_pm.apply_event(
        PacketEvent(
            seq=1,
            ts=10.0,
            kind="round_sync",
            payload={
                "round_num": 4,
                "money": 6,
                "strategy_id": "band_gain",
                "command": {
                    "id": "aceffect_band_97",
                    "strategy_id": "band_gain",
                    "cost": 0,
                    "used": 0,
                    "limit": 1,
                    "left": 1,
                },
            },
        )
    )
    assert st_pm.to_live_screen_state().strategy_skill_ready is True

    # 迟到的 R3 round_sync 回退 round_num，此时画面状态不得错误暴露 R4 的 True
    st_pm.apply_event(
        PacketEvent(
            seq=2,
            ts=10.2,
            kind="round_sync",
            payload={"round_num": 3, "money": 4},
        )
    )
    assert st_pm.round_num == 3
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_skill_ready is True
    assert st_pm.to_live_screen_state().strategy_skill_ready is None

    # 再收到正常的 R4 增量包（不带 command），必须保留 R4 就绪态
    st_pm.apply_event(
        PacketEvent(
            seq=3,
            ts=10.5,
            kind="round_sync",
            payload={"round_num": 4, "money": 6},
        )
    )
    assert st_pm.round_num == 4
    assert st_pm.strategy_command_round == 4
    assert st_pm.strategy_skill_ready is True
    assert st_pm.to_live_screen_state().strategy_skill_ready is True

    # 真正进入 R5（不带 command）才清空
    st_pm.apply_event(
        PacketEvent(
            seq=4,
            ts=20.0,
            kind="round_sync",
            payload={"round_num": 5, "money": 8},
        )
    )
    assert st_pm.round_num == 5
    assert st_pm.strategy_command_id == ""
    assert st_pm.strategy_command_round is None
    assert st_pm.strategy_skill_ready is None
    assert st_pm.to_live_screen_state().strategy_skill_ready is None


def test_preview_does_not_mutate_brain_strategy_skill_blocked_round(demo, monkeypatch) -> None:
    """preview=True 只读预览即使本回合已冷却，也不得修改 brain._strategy_skill_blocked_round。"""
    o, b, runner, st, device = demo
    b.set_strategy("band_gain")
    b._strategy_skill_blocked_round = None
    st_ready = copy.deepcopy(st)
    st_ready.round_num = 2
    st_ready.strategy_skill_ready = True
    board_uid = b.observe(o, st_ready, (), map_id="m10").state["board"][0]["uid"]
    runner.rows = [
        {"kind": "strategy_skill", "target_uid": board_uid, "logit": 9.0},
        {"kind": "end", "logit": 1.0},
    ]
    drag_board = Mock()
    monkeypatch.setattr(NativeMaaActions, "drag_active_strategy_to_board_cell", drag_board)
    monkeypatch.setattr(AlphaArkTurn, "_reposition", lambda self, _seat: None)
    monkeypatch.setattr(b, "layout", lambda _seat: None)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False, ui_scale=1.0)
    turn = AlphaArkTurn(o, b, None, device, 1.0, [])
    turn._strategy_skill_spent_round = o._state_round_token(st_ready)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    turn.step(actor, st_ready, frame, set(), set(), "m10", lambda _s: True, preview=True)
    assert b._strategy_skill_blocked_round is None
    drag_board.assert_not_called()


def test_strategy_skill_bridge_snapshot_uses_lock_and_degrades_on_runtime_error(demo, monkeypatch) -> None:
    """读取抓包桥接状态必须获取锁；无锁桩触发并发 RuntimeError 时重试或保守返回未确认。"""
    import threading

    class _TrackingLock:
        def __init__(self) -> None:
            self._inner = threading.RLock()
            self.entries = 0

        def __enter__(self):
            self.entries += 1
            self._inner.acquire()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._inner.release()
            return False

    class _FlakyMapping:
        """模拟并发修改触发 RuntimeError 的容器（不继承 dict 以免绕过 Python 迭代协议）。"""

        def __init__(self, data: dict, fail_times: int = 0) -> None:
            self._data = dict(data)
            self._fail_left = fail_times

        def __bool__(self) -> bool:
            return bool(self._data)

        def keys(self):
            if self._fail_left > 0:
                self._fail_left -= 1
                raise RuntimeError("dictionary changed size during iteration")
            return self._data.keys()

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            if self._fail_left > 0:
                self._fail_left -= 1
                raise RuntimeError("dictionary changed size during iteration")
            return iter(self._data)

    o, b, runner, st, device = demo
    o.info_source = "packet"
    b.set_strategy("band_gain")
    lock = _TrackingLock()
    pk_state = PacketMatchState(
        round_num=4,
        money=5,
        strategy_id="band_gain",
        strategy_command_id="aceffect_band_97",
        strategy_command_limit=1,
        strategy_command_used=0,
        strategy_command_left=1,
        strategy_command_round=4,
        strategy_skill_ready=True,
    )
    pk_state.bench_units = _FlakyMapping({0: {"name": "锡人"}}, fail_times=1)
    pk_state.equip_bag = {}
    o._packet_bridge = SimpleNamespace(state=pk_state, _lock=lock)

    board_uid = b.observe(o, st, (), map_id="m10").state["board"][0]["uid"]
    runner.rows = [{"kind": "strategy_skill", "target_uid": board_uid, "logit": 9.0}]

    def _consume_skill(*_a, **_kw):
        with lock:
            pk_state.strategy_command_used = 1
            pk_state.strategy_command_left = 0
            pk_state.strategy_skill_ready = False

    drag_board = Mock(side_effect=_consume_skill)
    monkeypatch.setattr(NativeMaaActions, "drag_active_strategy_to_board_cell", drag_board)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False, ui_scale=1.0)
    turn = AlphaArkTurn(o, b, None, device, 1.0, [])
    st_r4 = copy.deepcopy(st)
    st_r4.round_num = 4
    st_r4.strategy_skill_ready = True
    turn.actor = actor
    turn.controller = None
    turn.st = st_r4

    ok = turn._use_strategy_skill({"name": "拉普兰德", "cell": [2, 1]}, st_r4)
    assert ok is True
    assert lock.entries >= 3

    # 无锁测试桩持续触发 RuntimeError 时，必须保守返回 False 而不抛异常中断回合
    broken_state = PacketMatchState(
        round_num=4,
        money=5,
        strategy_id="band_gain",
        strategy_command_id="aceffect_band_97",
        strategy_command_limit=1,
        strategy_command_used=0,
        strategy_command_left=1,
        strategy_command_round=4,
        strategy_skill_ready=True,
    )
    broken_state.bench_units = _FlakyMapping({0: {"name": "锡人"}}, fail_times=99)
    o._packet_bridge = SimpleNamespace(state=broken_state)
    o.vision.detect_active_strategy_ready = Mock(return_value=None)
    turn_broken = AlphaArkTurn(o, b, None, device, 1.0, [])
    turn_broken.controller = None
    assert turn_broken._read_strategy_skill_receipt(st_r4, (5, {}, {}, 1)) is False
