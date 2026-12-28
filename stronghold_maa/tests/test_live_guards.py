"""实机执行边界。只使用本地假控制器和隔离的状态文件。"""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_controller_sync import _CallbackController
import run_live
from agent.actions import NativeMaaActions
from agent.main import StrongholdAgentController
from agent.onnx_brain import (
    ACT_BUY_START, ACT_END_TURTLE, ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_REFRESH, ACT_SELL_EQUIP,
    ACT_SELL_START, ACT_UPGRADE,
)
from agent.runtime import debug_dir, file_lock
from agent.strategy_preferences import LABELS, RULE_PREFERENCES, opening_preferences
from agent.vision import DetailPanelReading, LiveScreenState, OcrBox, ShopSlotReading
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
    # 这些用例验证关闭强制继续后的严格暂停，避免依赖便携版的初始偏好。
    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL, "force_continue": False,
        "auto_equip": False, "click_inspect_uncertain": False,
    })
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


def test_right_boss_goal_snapshot_reaches_overlay_without_changing_input(game):
    ctrl, _, _ = game
    ctrl._play_mode = "coop"
    ctrl.match_map_id = "m05"
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, round_num=14, shop_expanded=False)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[384:389, 838:941] = (252, 206, 90)
    frame[478:484, 846:954] = (252, 206, 90)
    ctrl.geo.update_viewport_from_image(frame)
    assert ctrl.geo.overlay_right_goal(1280, 720) == "battle"
    assert not ctrl.geo.board_mirrored(1280, 720)
    snap = ctrl.build_ai_memory_snapshot()
    web = Mock(_current_cfg={}, _meta_cache={})
    web.get_ai_memory_state.return_value = snap
    state = StrongholdWebController.get_overlay_state(web)
    assert state["round"] == 14 and state["play_mode"] == "coop"
    assert state["board_mirrored"] and state["is_battle"] and not state["bench_shifted_right"]
    ctrl._last_live_state.round_num = 1
    assert not ctrl.build_ai_memory_snapshot()["ocr"]["board_mirrored"]
    frame[478:484] = 0
    ctrl.geo.update_viewport_from_image(frame)
    assert not ctrl.geo.overlay_right_goal(1280, 720)


def _deploy_session(game, monkeypatch, slots, remaining):
    ctrl, brain, fake = game
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = lambda *a, **kw: screen(remaining_deploy=remaining)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    ctrl.live_bench_slots = list(slots.items())
    ctrl.live_bench_meta = {slot: {"name": name, "elite": True} for slot, name in slots.items()}
    ctrl._unit_deploy_priority = lambda *a, **kw: 1
    ctrl._build_unit_candidate_cells = lambda *a, **kw: [(1, 1, "right"), (1, 2, "right"), (2, 1, "right")]
    drag = Mock()
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ready = ctrl.geo.ready_btn(1280, 720, 1.0)
    return drag, (ready.x, ready.y)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_bounces_leave_units_on_bench_without_pausing(game, monkeypatch, count):
    ctrl, brain, fake = game
    slots = dict(list({9: "陨星", 8: "卡涅利安", 7: "耶拉"}.items())[:count])
    drag, ready = _deploy_session(game, monkeypatch, slots, 8)
    brain.apply_memory_override({"board": [
        {"name": name, "col": idx, "row": 0, "elite": True}
        for idx, name in enumerate(slots.values())
    ]})
    brain.clear_memory_override()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert [call.args[0] for call in drag.call_args_list] == [9, 9, 8, 8][:2 * count]
    assert not ctrl.read_manual_control()["paused"] and fake.clicks == [ready]
    assert not ctrl.occupied_board_cells and not ctrl.board_unit_records and not ctrl._pending_board_verify
    assert dict(ctrl.live_bench_slots) == slots and all(m["elite"] for m in ctrl.live_bench_meta.values())
    assert not brain.env.board and {u.spec.name for u in brain.env.bench} == set(slots.values())
    assert ctrl._last_rem_deploy_corrected == 8
    ctrl._repair_after_board_verify.assert_not_called()
    brain.begin_rest_turn(6)
    assert not brain.env.board and {u.spec.name for u in brain.env.bench} == set(slots.values())


def test_bounce_does_not_spend_last_deployment_slot(game, monkeypatch):
    ctrl, brain, fake = game
    slots = {9: "陨星", 8: "角峰"}
    drag, ready = _deploy_session(game, monkeypatch, slots, 1)
    drag.side_effect = lambda slot, *a, **kw: slots.pop(8) if slot == 8 else None
    ctrl.execute_rest_turn(None, fake, CFG)
    assert [call.args[0] for call in drag.call_args_list] == [9, 9, 8]
    assert ctrl.board_unit_records == {(1, 1): "角峰"} and ctrl.live_bench_slots == [(9, "陨星")]
    assert ctrl._last_rem_deploy_corrected == 0 and fake.clicks == [ready]
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("case", ["manual", "battle", "promo", "blocked", "delayed", "ready_off"])
def test_deploy_rescan_never_drags_blindly(game, monkeypatch, case):
    ctrl, brain, fake = game
    drag, ready = _deploy_session(game, monkeypatch, {9: "耶拉"}, 1)

    def after(*a, **kw):
        if case == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if case in ("battle", "promo", "blocked"):
            ctrl.vision.is_shop_expanded.return_value = False
        if case == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(is_rest_phase=False, is_battle=True)
        if case == "promo":
            ctrl.vision.read_state = lambda *a, **kw: screen(in_promo_pick=True)
        if case == "delayed":
            ctrl.vision.is_shop_expanded.side_effect = iter([False, True])

    drag.side_effect = after
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": case != "ready_off"})
    assert drag.call_count == (2 if case in ("delayed", "ready_off") else 1)
    if case == "blocked":
        point = ctrl.geo.open_or_close_shop_btn(1280, 720, 1.0)
        assert fake.clicks == [(point.x, point.y)]
    else:
        assert fake.clicks == ([ready] if case == "delayed" else [])
    assert ctrl.read_manual_control()["paused"] == (case in ("manual", "blocked"))
    assert not ctrl._pending_board_verify and not ctrl.board_unit_records
    assert ctrl.live_bench_slots == [(9, "耶拉")]


def test_empty_scan_does_not_deploy_a_planned_unit(game, monkeypatch):
    ctrl, brain, fake = game
    drag, ready = _deploy_session(game, monkeypatch, {}, 1)
    ctrl.live_bench_slots = [(9, "陨星")]
    ctrl.execute_rest_turn(None, fake, CFG)
    drag.assert_not_called()
    assert not ctrl.board_unit_records and fake.clicks == [ready]


def test_bounced_slot_deferred_on_reentry_but_not_next_round(game, monkeypatch):
    ctrl, brain, fake = game
    drag, _ = _deploy_session(game, monkeypatch, {9: "陨星"}, 1)
    cfg = {**CFG, "auto_ready": False}
    ctrl.execute_rest_turn(None, fake, cfg)
    ctrl.execute_rest_turn(None, fake, cfg)
    assert drag.call_count == 2 and not fake.clicks
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=1)
    ctrl.execute_rest_turn(None, fake, cfg)
    assert drag.call_count == 4 and not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("status", ["ready", "hidden", "battle", "overlay", "pause"])
def test_ready_after_bounce_requires_current_button(game, monkeypatch, status):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 1  # 从已识别整备槽的回合中途开始，不能触发新局清空名单。
    drag, ready = _deploy_session(game, monkeypatch, {9: "陨星"}, 8)
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, remaining_deploy=8, raw_ready="准备就绪")

    def change_before_ready(*args, **kw):
        if kw.get("phase") != "准备就绪前":
            return
        if status == "hidden":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, raw_ready="")
        if status == "pause":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if status == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, is_rest_phase=False, is_battle=True)
        if status == "overlay":
            ctrl.vision.is_sell_overlay_visible.return_value = True

    ctrl._save_ai_memory_snapshot = change_before_ready
    ctrl.execute_rest_turn(object(), fake, CFG)
    assert drag.call_count == 2
    assert fake.clicks == ([ready] if status == "ready" else [])
    assert ctrl.read_manual_control()["paused"] == (status in ("hidden", "overlay", "pause"))


def _resume_session(game):
    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=0, raw_ready="准备就绪")
    ctrl.vision.recognize_board_map.return_value = ("m04", 21.05, 5.7)
    cells = list(brain.env.catalog.maps["m04"].tiles)[:9]
    ctrl.vision.rank_board_candidates = Mock(return_value=cells)
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl._pick_swap_pair = Mock(return_value=None)
    return cells, list(brain.env.catalog.operators)[:9], next(iter(brain.env.catalog.equipments))


def test_rebuild_checks_remembered_units_before_high_texture_empty_tiles(game):
    ctrl, brain, fake = game
    cells, names, _ = _resume_session(game)
    # 纹理最强的是未知空格，最后一个才是已记住的干员。仍需逐格点详情验证。
    ctrl.board_unit_records[cells[-1]] = names[0]
    ctrl.occupied_board_cells.add(cells[-1])
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading(names[0], "operator", 1.0, elite=0, panel_opened=True),
        DetailPanelReading(None, None, panel_opened=False),
        *(DetailPanelReading(n, "operator", 1.0, elite=0, panel_opened=True) for n in names[1:8]),
    ])
    ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "", "auto_ready": False})
    points = [c.args[3] for c in ctrl.inspect_point_via_detail.call_args_list]
    assert points[:2] == [ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
                          for cell in (cells[-1], cells[0])]
    assert ctrl.board_unit_records == dict(zip([cells[-1]] + cells[1:8], names[:8]))
    assert not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_called_once()


def simulate_drag_drawer(ctrl, fake):
    toggle = ctrl.geo.open_or_close_shop_btn(1280, 720)

    def expanded(*_):
        return fake.clicks.count((toggle.x, toggle.y)) % 2 == 0

    ctrl.vision.shop_toggle_expanded = Mock(side_effect=expanded)
    ctrl.vision.is_rest_ui_ready_fast = Mock(side_effect=lambda *a, **kw: (True, expanded()))
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.read_equip_replace_cancel = Mock(return_value=None)


@pytest.mark.parametrize("known", [0, 1])
def test_resume_restores_all_units_before_decision(game, known):
    ctrl, brain, fake = game
    cells, names, eq = _resume_session(game)
    simulate_drag_drawer(ctrl, fake)
    if known:
        # 模拟部署动画使第一张补采帧和最后一张回核帧识图分差不足。
        ok, weak = ("m04", 21.05, 5.7), (None, 21.46, 3.48)
        ctrl.vision.recognize_board_map.side_effect = [ok, weak, ok, weak, ok]
        ctrl.board_unit_records[cells[0]] = names[0]
        ctrl.occupied_board_cells.add(cells[0])
        ctrl._set_board_unit_meta(cells[0], names[0], facing="left")
    ctrl.vision.detect_occupied_bench_slots.return_value = [8, 9]
    ctrl.vision.detect_occupied_equip_slots.return_value = [2]
    details = [
        DetailPanelReading(name, "operator", 1.0, elite=int(i == 0), equips=[eq] if not i else [], panel_opened=True)
        for i, name in enumerate(names)
    ]
    details.extend([DetailPanelReading("召唤物", "summon", 0.9, panel_opened=True),
                    DetailPanelReading(eq, "equipment", 1.0, panel_opened=True)])
    ctrl.inspect_point_via_detail = Mock(side_effect=details)

    def predict():
        assert ctrl.inspect_point_via_detail.call_count == 11
        assert ctrl.board_unit_records == dict(zip(cells, names[:8]))
        assert [u.spec.name for u in brain.env.board] == names[:8]
        assert brain.env.board[0].elite and ctrl.unit_equipped_items == {names[0]: [eq]}
        assert ctrl.board_unit_meta[cells[0]]["facing"] == ("left" if known else "")
        assert ctrl.live_bench_slots == [(8, names[8])] and ctrl._is_summon_bench_slot(9)
        assert [u.spec.name for u in brain.env.bench] == [names[8]]
        assert [item.spec.name for item in brain.env.equip_bag] == [eq]
        assert not brain._override_locked_fields and not ctrl._override_locked_fields
        assert not fake.clicks and not fake.swipes
        return ACT_END_TURTLE, 1.0

    brain.predict_action.side_effect = predict
    result = ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "", "auto_ready": False})
    assert not result.get("reason") and not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_called_once()
    assert ctrl.match_map_id == "m04"
    # The static bench never empties, so the existing summon fallback tries a
    # second tile. Each deployment has one close and one reopen, no other taps.
    toggle = ctrl.geo.open_or_close_shop_btn(1280, 720)
    assert fake.clicks == [(toggle.x, toggle.y)] * 4


@pytest.mark.parametrize("fault", [
    "map", "disabled", "blocked", "short", "unknown", "empty_twice", "count", "battle", "paused", "bag",
])
def test_resume_rejects_partial_roster_without_buying_or_ready(game, fault):
    ctrl, brain, fake = game
    cells, names, eq = _resume_session(game)
    ctrl.board_unit_records[cells[0]] = names[0]
    ctrl.occupied_board_cells.add(cells[0])
    brain.apply_memory_override({"board": [dict(col=cells[0][0], row=cells[0][1], name=names[0])]})
    brain.clear_memory_override()
    if fault == "map":
        ctrl.vision.recognize_board_map.return_value = ("m01", 3.0, 7.0)
    if fault == "disabled":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": False})
    if fault == "blocked":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    if fault == "short":
        ctrl.vision.rank_board_candidates.return_value = cells[:6]
    if fault == "bag":
        ctrl.vision.detect_occupied_equip_slots.return_value = [0]

    def inspect(*args, **kwargs):
        i = ctrl.inspect_point_via_detail.call_count
        if fault == "empty_twice":
            return DetailPanelReading(None, None, 0.0, panel_opened=False)
        if fault == "unknown" and i == 2:
            return DetailPanelReading(names[1], "operator", 0.4, panel_opened=True)
        if fault == "count" and i == 8:
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=1)
        if fault == "paused":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if fault == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, is_rest_phase=False, is_battle=True)
        return DetailPanelReading(names[i - 1], "operator", 1.0, elite=0, panel_opened=True)

    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    result = ctrl.execute_rest_turn(object(), fake, CFG)
    assert result.get("reason") and not fake.clicks and not fake.swipes
    assert ctrl.read_manual_control()["paused"] == (fault != "battle")
    brain.predict_action.assert_not_called()
    assert ctrl.board_unit_records == {cells[0]: names[0]}
    assert [u.spec.name for u in brain.env.board] == [names[0]]
    assert not brain._override_locked_fields and not ctrl.live_bench_slots
    expected = {"unknown": 2, "empty_twice": 2, "battle": 1, "paused": 1, "count": 8, "bag": 9}
    assert ctrl.inspect_point_via_detail.call_count == expected.get(fault, 0)


def test_resume_retries_operator_when_elite_missing(game):
    """确认续局/断线重扫时若首次详情未读到精二/等级（elite=None），必须保留复核保护并采纳复核结果。"""
    ctrl, brain, fake = game
    cells, names, _ = _resume_session(game)
    details = [
        DetailPanelReading(names[0], "operator", 1.0, elite=None, panel_opened=True),
        DetailPanelReading(names[0], "operator", 1.0, elite=1, panel_opened=True),
        *(DetailPanelReading(n, "operator", 1.0, elite=0, panel_opened=True) for n in names[1:8]),
    ]
    ctrl.inspect_point_via_detail = Mock(side_effect=details)
    result = ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "", "auto_ready": False})
    assert not result.get("reason") and not ctrl.read_manual_control()["paused"]
    assert ctrl.inspect_point_via_detail.call_count == 9
    assert brain.env.board[0].elite == 1
    assert ctrl.board_unit_meta[cells[0]]["elite"] is True


def test_rank_board_candidates_ignores_smooth_tiles(game):
    ctrl, brain, fake = game
    cells = [(0, 0), (1, 0), (2, 0), (3, 0)]
    img = np.full_like(fake.image, 200)
    for cell in cells[::2]:
        point = ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
        x, y = point.x, point.y
        img[y - 30:y, x - 12:x + 12:2] = 25
    assert set(ctrl.vision.rank_board_candidates(img, cells)) == set(cells[::2])
    assert not ctrl.vision.rank_board_candidates(fake.image, cells)


def _board_image(ctrl, *cells):
    frame = np.full((720, 1280, 3), 190, dtype=np.uint8)
    for cell in cells:
        pt = ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
        frame[pt.y - 30:pt.y + 3, pt.x - 16:pt.x + 16] = np.random.default_rng(77).integers(
            0, 180, (33, 32, 3), dtype=np.uint8,
        )
    return frame


def test_grid_scan_needs_a_local_change_and_same_camera(game):
    ctrl, brain, fake = game
    brain.set_map("m02")
    tiles = brain.env.map_data.tiles
    scan = ctrl.vision.scan_board
    before = scan(_board_image(ctrl, (1, 1)), tiles)
    after = scan(_board_image(ctrl, (1, 1), (1, 2), (4, 2)), tiles)
    assert set(after.scores) == {(1, 1), (1, 2)}  # (4, 2) 是地图障碍
    assert before.arrivals(after) == {(1, 2)}
    assert after.arrivals(before) == set()
    assert before.arrivals(scan(fake.image, tiles)) is None
    after.corners = tuple((x + 18, y) for x, y in after.corners)
    assert before.arrivals(after) is None


def test_grid_scan_arrivals_ignores_idle_animation_on_stable_occupied_cells():
    from agent.vision import BoardScan

    corners = ((100, 100), (700, 100), (740, 420), (60, 420))
    cells = [
        (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
        (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2),
        (0, 3), (1, 3), (5, 3), (6, 3),
    ]
    stable = {(1, 1), (2, 1), (3, 1), (4, 1), (3, 2), (4, 2), (5, 2)}
    src, dst = (1, 2), (2, 2)
    before_patches = {c: np.full((36, 36), 120, dtype=np.uint8) for c in cells}
    after_patches = {c: p.copy() for c, p in before_patches.items()}
    # 模拟满场 5 个稳定在场干员因待机动画/精锐金光/隐匿产生的像素差分 + 原格/目标格移动变化（共 7 > 5）
    for c in ((1, 1), (2, 1), (3, 1), (3, 2), (5, 2), src, dst):
        after_patches[c] = np.full((36, 36), 200, dtype=np.uint8)
    before = BoardScan(corners, before_patches, {c: 0.9 for c in (stable | {src})})
    after = BoardScan(corners, after_patches, {c: 0.9 for c in (stable | {dst})})
    assert before.arrivals(after, moving_from=src, guard_vacated=True) == {dst}

    # 若空格地面也同时大面积变化（镜头漂移/全屏遮罩），仍必须判定不可比返回 None
    drifted_patches = {c: p.copy() for c, p in after_patches.items()}
    for c in ((0, 1), (5, 1), (0, 2), (0, 3)):
        drifted_patches[c] = np.full((36, 36), 40, dtype=np.uint8)
    drifted = BoardScan(corners, drifted_patches, dict(after.scores))
    assert before.arrivals(drifted, moving_from=src, guard_vacated=True) is None


def test_grid_projection_and_grip_stay_in_viewport(game):
    ctrl, brain, fake = game
    geo = ctrl.geo
    ref = geo.deploy_drag_target(2, 1, 1280, 720, shop_expanded=True)
    frame = np.pad(_board_image(ctrl, (2, 1)), ((90, 90), (160, 160), (0, 0)))
    assert set(ctrl.vision.scan_board(frame, [(2, 1), (2, 0), (3, 1)]).scores) == {(2, 1)}
    assert geo.resolve_viewport(1600, 900) == (160, 90, 1280, 720)
    for col in range(7):
        for row in range(4):
            drop = geo.deploy_drag_target(col, row, 1600, 900, shop_expanded=True)
            assert drop == geo.board_cell_point(col, row, 1600, 900, shop_expanded=False)
            if (col, row) == (2, 1):
                assert (drop.x, drop.y) == (ref.x + 160, ref.y + 90)
            for facing in ("up", "down", "left", "right"):
                start, end = geo.facing_aim_segment(col, row, facing, 1600, 900)
                assert start == drop and 160 <= end.x < 1440 and 90 <= end.y < 810
                shift = {"left": start.x - end.x, "right": end.x - start.x,
                         "up": start.y - end.y, "down": end.y - start.y}
                assert shift[facing] > 0
    frame[:90] = 100
    assert geo.update_viewport_from_image(frame) == (0, 0, 1600, 900)
    geo.clear_active_viewport()
    rect = geo.bench_slot_rect(9, 1280, 720, shop_expanded=True)
    center = geo.bench_slot_point(9, 1280, 720, shop_expanded=True)
    assert ctrl.vision.bench_grip_point(fake.image, 9) == center
    fake.image[rect.y + rect.h // 4:rect.y + rect.h // 2, rect.x + rect.w // 5:rect.x + rect.w // 2:2] = 240
    grip = ctrl.vision.bench_grip_point(fake.image, 9)
    assert 0 < center.x - grip.x <= round(rect.w * .12)
    assert 0 < center.y - grip.y <= round(rect.h * .12)


def test_grid_candidates_respect_map_role_reservations_and_attack_direction(game):
    from types import SimpleNamespace

    ctrl, brain, _ = game
    build = ctrl._build_unit_candidate_cells
    brain.set_map("m02")
    team = (SimpleNamespace(unit=SimpleNamespace(name="耶拉"), col=1, row=1, facing="down"),)
    fallback = [(4, 2, "right"), (1, 1, "down"), (2, 1, "left")]
    used = set(brain.env.map_data.tiles) - {(1, 1)}
    assert build(brain, "陨星", team, used, fallback) == []
    assert build(brain, "耶拉", team, used, fallback) == [(1, 1, "down")]
    assert not build(brain, "未知干员", (), set(), fallback)
    assert not ctrl._build_summon_candidate_cells(brain, {}, set(brain.env.map_data.tiles), fallback)
    brain.set_map("m05")
    only_high = set(brain.env.map_data.tiles) - {(1, 0)}
    brain.get_preset_target_cells = Mock(return_value=[(1, 0, "left")])
    assert build(brain, "角峰", (), only_high, fallback, preferred_cell=(1, 0)) == []
    assert build(brain, "温蒂", (), only_high, fallback) == [(1, 0, "left")]
    brain.get_preset_target_cells.return_value = []
    assert build(brain, "陨星", (), only_high, fallback) == [(1, 0, "down")]


def test_grid_boss_cannot_move_to_obstacle_or_summon(game):
    from types import SimpleNamespace

    ctrl, brain, fake = game
    brain.set_map("m02")
    ctrl.board_unit_records = {(1, 1): "银灰"}
    ctrl.occupied_board_cells = {(1, 1)}
    ctrl.summon_board_cells = {(2, 1): "召唤物"}
    planned = tuple(SimpleNamespace(unit=SimpleNamespace(name="银灰"), col=x, row=y, facing="left")
                    for x, y in [(4, 2), (2, 1)])
    moves, _ = ctrl._boss_reposition(Mock(), brain, planned, shop_expanded=True, dry_run=True)
    assert moves == 0 and ctrl.board_unit_records == {(1, 1): "银灰"}


@pytest.mark.parametrize("change", ["move", "bounce", "lost_other", "duplicate"])
def test_grid_boss_push_requires_new_cell_and_vacated_source(game, change):
    from types import SimpleNamespace
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    src, dst, other = (1, 1), (2, 1), (3, 3)
    ctrl.board_unit_records = {src: "银灰", other: "耶拉"}
    ctrl.occupied_board_cells = {src, other}
    ctrl._set_board_unit_meta(src, "银灰", elite=True, facing="right")
    fake.image = _board_image(ctrl, src, other)
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    planned = (SimpleNamespace(unit=SimpleNamespace(name="银灰"), col=dst[0], row=dst[1], facing="left"),)
    seen = {"move": [dst, other], "bounce": [src, other], "lost_other": [dst], "duplicate": [src, dst, other]}
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", _board_image(ctrl, *seen[change])))
    kwargs = dict(shop_expanded=True, dry_run=False, place_fn=session.place)
    if change in ("lost_other", "duplicate"):
        with pytest.raises(_AutoInputStopped):
            ctrl._boss_reposition(actor, brain, planned, **kwargs)
        assert ctrl.read_manual_control()["paused"]
    else:
        moves, _ = ctrl._boss_reposition(actor, brain, planned, **kwargs)
        assert moves == int(change == "move")
    actor.move_board_unit.assert_called_once()
    expected = dst if change == "move" else src
    assert ctrl.board_unit_records == {expected: "银灰", other: "耶拉"}
    assert ctrl.board_unit_meta[expected]["elite"]


@pytest.mark.parametrize("failure", [None, "count", "wrong_name", "closed", "different_elite", "lost_after", "no_detail"])
def test_tall_reposition_requires_unchanged_count_confirmed_name_and_same_final_board(game, failure):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": failure != "no_detail"})
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    src, dest, above, other = (2, 1), (1, 1), (1, 0), (3, 3)
    ctrl.board_unit_records = {src: "银灰", other: "耶拉"}
    ctrl.occupied_board_cells = {src, other}
    ctrl._set_board_unit_meta(src, "银灰", elite=True, facing="right")
    before = _board_image(ctrl, src, other)
    fake.image = before
    moved = _board_image(ctrl, dest, above, other)
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(
        remaining_deploy=int(failure == "count" and not np.array_equal(frame, before)))
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)

    def details(*a, **kw):
        assert kw["expected_kind"] == "operator"
        fake.image = _board_image(ctrl, dest) if failure == "lost_after" else _board_image(ctrl, dest, other)
        return DetailPanelReading("耶拉" if failure == "wrong_name" else "银灰", "operator", 1.0,
                                  elite=int(failure != "different_elite"), panel_opened=failure != "closed")

    ctrl.inspect_point_via_detail = Mock(side_effect=details)
    if not failure:
        assert session.place(None, "银灰", dest, "left", source=src) == (dest, [], None)
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(None, "银灰", dest, "left", source=src)
        assert ctrl.read_manual_control()["paused"]
    actor.move_board_unit.assert_called_once()
    assert ctrl.inspect_point_via_detail.call_count == (0 if failure in ("count", "no_detail") else 1)
    assert ctrl.board_unit_records == {src: "银灰", other: "耶拉"}


def test_grid_summon_range_follows_actual_owner_facing(game):
    ctrl, brain, _ = game
    brain.set_map("m02")
    meta = ctrl.vision.get_summon_meta("狼群")
    assert meta["ownerRangeOnly"]

    def options():
        return {(x, y) for x, y, _ in ctrl._build_summon_candidate_cells(brain, meta, set(), [])}

    assert not options()
    ctrl.board_unit_records[(2, 1)] = "伺夜"
    assert not options()
    ctrl._set_board_unit_meta((2, 1), "伺夜", elite=False, facing="right")
    right = options()
    assert (3, 1) in right and (1, 1) not in right and (2, 1) not in right
    ctrl._set_board_unit_meta((2, 1), "伺夜", elite=False, facing="left")
    left = options()
    assert (1, 1) in left and (3, 1) not in left


@pytest.mark.parametrize("landed", [True, False])
def test_grid_summon_does_not_trust_disappearing_slot(game, landed):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    ctrl._record_bench_summon(9, "召唤物")
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    first = ctrl._build_summon_candidate_cells(brain, ctrl.live_bench_summon_slots[9], set(), [])[0][:2]
    fake.image = _board_image(ctrl, first)

    def release(slot, x, y, facing, **kw):
        assert slot == 9 and (x, y) != first
        ctrl.vision.detect_occupied_bench_slots.return_value = []
        if landed:
            fake.image = _board_image(ctrl, first, (x, y))

    actor.deploy_from_bench = Mock(side_effect=release)
    kwargs = dict(safe_fallback_cells=[], cur_occ=[9], shop_expanded=True, deployment=session)
    if landed:
        count, _, slots = ctrl._deploy_bench_summons(actor, brain, **kwargs)
        assert count == 1 and not slots and not ctrl.live_bench_summon_slots
        assert ctrl.summon_board_cells == {actor.deploy_from_bench.call_args.args[1:3]: "召唤物"}
    else:
        with pytest.raises(_AutoInputStopped):
            ctrl._deploy_bench_summons(actor, brain, **kwargs)
        assert ctrl.read_manual_control()["paused"] and 9 in ctrl.live_bench_summon_slots
        assert not ctrl.summon_board_cells
    actor.deploy_from_bench.assert_called_once()
    assert not ctrl.board_unit_records and not ctrl.occupied_board_cells


def _landing_scene(game):
    from agent.main import _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    fake.image = _board_image(ctrl)
    return session, actor


@pytest.mark.parametrize("name,origin,target,device_name", [
    ("凯瑟琳", 8, 9, "爬行号·防护单元"), ("伺夜", 9, 9, "狼群"), ("伺夜", 8, 0, "狼群"),
])
def test_deploy_summoner_preserves_operator_and_actual_device_slot(game, name, origin, target, device_name):
    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    before = fake.image
    ctrl.live_bench_slots = [(origin, name)]
    ctrl.live_bench_meta[origin] = {"name": name, "elite": True}
    ctrl.vision.detect_occupied_bench_slots.return_value = [origin]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(remaining_deploy=int(frame is before))
    def release(*args, **kwargs):
        ctrl.vision.detect_occupied_bench_slots.return_value = [target]
        fake.image = _board_image(ctrl, (1, 1))
    actor.deploy_from_bench = Mock(side_effect=release)
    actual, slots, spawn = session.place(origin, name, (1, 1), "right")
    assert (actual, slots, spawn) == ((1, 1), [target], target)
    meta = ctrl._consume_deployed_operator(origin, name, spawn)
    assert meta == {"name": name, "elite": True} and not ctrl.live_bench_slots
    assert list(ctrl.live_bench_summon_slots) == [target]
    assert ctrl.live_bench_meta[target]["name"] == device_name
    assert not ctrl._sellable_bench_slots(slots)
    actor.deploy_from_bench.assert_called_once()


@pytest.mark.parametrize("name,after,remaining", [
    ("陨星", [9], 0), ("凯瑟琳", [9, 7], 0), ("凯瑟琳", [9], 1), ("伺夜", [8], 1),
])
def test_unexpected_bench_or_hud_changes_do_not_create_summons(game, name, after, remaining):
    from agent.main import _AutoInputStopped

    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    ctrl.vision.detect_occupied_bench_slots.return_value = [8]
    ctrl.vision.read_state = Mock(return_value=screen(remaining_deploy=remaining))
    def release(*args, **kwargs):
        ctrl.vision.detect_occupied_bench_slots.return_value = after
        fake.image = _board_image(ctrl, (1, 1))
    actor.deploy_from_bench = Mock(side_effect=release)
    with pytest.raises(_AutoInputStopped):
        session.place(8, name, (1, 1), "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    assert not ctrl.live_bench_summon_slots


def test_multi_charge_summon_keeps_remaining_device_and_records_only_real_cell(game):
    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    name = "爬行号·防护单元"
    ctrl._record_bench_summon(9, name)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    def release(slot, x, y, facing, **kwargs):
        fake.image = _board_image(ctrl, (x, y))
    actor.deploy_from_bench = Mock(side_effect=release)
    count, _, slots = ctrl._deploy_bench_summons(
        actor, brain, safe_fallback_cells=[], cur_occ=[9], shop_expanded=True, deployment=session,
    )
    assert count == 1 and slots == [9]
    assert ctrl._is_summon_bench_slot(9) and ctrl.live_bench_meta[9]["name"] == name
    assert ctrl.summon_board_cells == {actor.deploy_from_bench.call_args.args[1:3]: name}
    assert not ctrl.board_unit_records
    actor.deploy_from_bench.assert_called_once()


@pytest.mark.parametrize("result", ["settles", "verified", "wrong_name", "wrong_hud", "wrong_panel"])
def test_long_flash_requires_hud_and_detail_if_not_stable(game, result):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    session, actor = _landing_scene(game)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = Mock(return_value=screen(remaining_deploy=int(result == "wrong_hud")))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        "卡达" if result == "wrong_name" else "陨星", "operator", 1.0, panel_opened=result != "wrong_panel",
    ))
    def release(*a, **kw):
        ctrl.vision.detect_occupied_bench_slots.return_value = []
        off, on = _board_image(ctrl), _board_image(ctrl, (1, 1))
        sequence = iter([on, off, on, off, on, on if result == "settles" else off])
        fake.on_screencap = lambda sim: setattr(sim, "image", next(sequence, on))
    actor.deploy_from_bench = Mock(side_effect=release)
    if result in ("settles", "verified"):
        assert session.place(9, "陨星", (1, 1), "right", remaining=1) == ((1, 1), [], None)
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(9, "陨星", (1, 1), "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    assert ctrl.inspect_point_via_detail.call_count == int(result not in ("settles", "wrong_hud"))


def test_swap_vacancy_waits_for_hud_without_selling_again(game):
    ctrl, _, fake = game
    session, actor = _landing_scene(game)
    session.last_scan_frame = fake.image
    ctrl.vision.read_state = Mock(side_effect=[screen(remaining_deploy=n) for n in (0, 0, 1)])
    assert session.wait_for_vacancy() == 1
    assert not fake.clicks and not fake.swipes


def test_recall_pair_waits_for_return_animation_without_repeating_drag(game):
    ctrl, brain, _ = game
    ctrl.board_unit_records = {(1, 1): "拉普兰德"}
    ctrl.live_bench_slots = [(9, "拉普兰德")]
    actor = Mock()
    scan = Mock(side_effect=[(True, [9]), (True, [9]), (True, [9, 0])])
    assert ctrl._try_recall_pair(actor, brain, (1, 1), "拉普兰德", [9], shop_expanded=True,
                                 dry_run=False, rescan_fn=scan) == (0, True, [9, 0])
    actor.recall_from_board.assert_called_once()
    actor.sell_board_unit.assert_not_called()
    assert scan.call_count == 3


@pytest.mark.parametrize("before_count", [1, 0, None, 2])
def test_swap_tall_sprite_uses_saved_pre_drag_frame(game, before_count):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    prior = _board_image(ctrl)
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(
        remaining_deploy=before_count if np.array_equal(frame, prior) else 0, raw_ready="准备就绪")
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        "陨星", "operator", 1.0, elite=1, panel_opened=True))

    def release(slot, x, y, facing, **kw):
        fake.image = _board_image(ctrl, (x, y), (x, y - 1))
        ctrl.vision.detect_occupied_bench_slots.return_value = []

    actor.deploy_from_bench = Mock(side_effect=release)
    if before_count == 1:
        assert session.place(9, "陨星", (1, 1), "right") == ((1, 1), [], None)
        ctrl.inspect_point_via_detail.assert_called_once()
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(9, "陨星", (1, 1), "right")
        ctrl.inspect_point_via_detail.assert_not_called()
    actor.deploy_from_bench.assert_called_once()


def test_grid_facing_requires_prompt_even_with_open_detail(game, monkeypatch):
    ctrl, _, fake = game
    monkeypatch.setattr(ctrl.vision, "has_detail_panel", lambda img: True)
    ocr = Mock(return_value=[OcrBox("售出", 0, 0, 40, 20)])
    monkeypatch.setattr(ctrl.vision, "_run_ocr", ocr)
    assert not ctrl.vision.has_facing_prompt(object(), fake.image)
    ocr.return_value = [OcrBox("拖回中心区域取消", 0, 0, 40, 20)]
    assert ctrl.vision.has_facing_prompt(object(), fake.image)


@pytest.mark.parametrize("case", [
    "occupied", "neighbor", "missing", "wrong", "disabled", "multiple", "far", "battle", "unstable",
    "tall", "tall_wrong_name", "tall_wrong_count",
])
def test_grid_live_drop_uses_verified_cell_only(game, monkeypatch, case):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 1
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": case != "disabled"})
    slots = {9: "陨星"}
    ctrl.live_bench_slots = list(slots.items())
    ctrl.live_bench_meta = {9: {"name": "陨星", "elite": True}}
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, remaining_deploy=8 if slots or case == "tall_wrong_count" else 7,
                                                    raw_ready="准备就绪")
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    brain.plan_board_deployment = Mock(return_value=())
    brain.get_preset_target_cells = Mock(return_value=[(1, 1, "right")])
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        None if case == "missing" else "耶拉" if case in ("wrong", "tall_wrong_name") else "陨星",
        "operator", 1.0, elite=1, panel_opened=case != "missing",
    ))
    initial = [(1, 1)] if case == "occupied" else []
    fake.image = _board_image(ctrl, *initial)

    def land(slot, x, y, facing, **kw):
        assert slot == 9 and kw.get("grip") is not None
        assert (x, y) == ((1, 2) if initial else (1, 1))
        slots.clear()
        observed = {"occupied": [(x, y)], "missing": [], "multiple": [(1, 1), (2, 1)],
                    "far": [(3, 1)]}.get(case, [(2, 1)])
        if case.startswith("tall"):
            observed = [(x, y - 1), (x, y)]
        fake.image = _board_image(ctrl, *initial, *observed)
        if case == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(is_rest_phase=False, is_battle=True)
        if case == "unstable":
            samples = iter([fake.image, _board_image(ctrl)] * 3)
            fake.on_screencap = lambda sim: setattr(sim, "image", next(samples, sim.image))

    drag = Mock(side_effect=land)
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "m02"})
    drag.assert_called_once()
    if case in ("neighbor", "occupied", "tall"):
        actual = {"neighbor": (2, 1), "occupied": (1, 2), "tall": (1, 1)}[case]
        assert ctrl.board_unit_records == {actual: "陨星"} and ctrl.occupied_board_cells == {actual}
        assert ctrl.board_unit_meta[actual]["elite"] and not ctrl.live_bench_slots
        assert [u.spec.name for u in brain.env.board] == ["陨星"]
        assert not ctrl.read_manual_control()["paused"]
        ready = ctrl.geo.ready_btn(1280, 720, 1.0)
        assert fake.clicks == [(ready.x, ready.y)]
    else:
        assert not ctrl.board_unit_records and not ctrl.occupied_board_cells
        assert ctrl.live_bench_slots == [(9, "陨星")] and not fake.clicks and not fake.swipes
        assert ctrl.read_manual_control()["paused"] == (case != "battle")
    if case in ("neighbor", "missing", "wrong", "tall", "tall_wrong_name"):
        verify = (1, 1) if case in ("missing", "tall", "tall_wrong_name") else (2, 1)
        assert ctrl.inspect_point_via_detail.call_count == 1
        assert ctrl.inspect_point_via_detail.call_args.args[3] == ctrl.geo.board_cell_point(
            *verify, 1280, 720, shop_expanded=True,
        )
    else:
        ctrl.inspect_point_via_detail.assert_not_called()


@pytest.mark.parametrize("changed", [{"is_rest_phase": False}, {"is_ready": True}])
def test_phase_change_cancels_remaining_gestures(game, changed):
    ctrl, brain, fake = game
    brain.predict_action = lambda: (ACT_REFRESH, 1.0)
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(**changed)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert fake.clicks == [(1216, 458)]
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


def test_single_upgrade_does_not_confirm_two_levels(game, capsys):
    ctrl, brain, fake = game
    brain.predict_action = Mock(side_effect=[(ACT_UPGRADE, 1.0), (ACT_END_TURTLE, 1.0)])
    ctrl.vision.read_state = Mock(side_effect=[screen(level=1), screen(money=4, level=3),
                                              screen(money=4, level=2), screen(level=2), screen(level=2)])
    ctrl.execute_rest_turn(None, fake, CFG)
    log = capsys.readouterr().out
    assert "1 本 → 3 本" not in log and "1 本 → 2 本" in log
    assert brain.predict_action.call_count == 2


def test_money_rejects_low_score_and_separates_one_from_seven(game):
    ctrl, _, fake = game
    v = ctrl.vision
    rect = ctrl.geo.roi_money_box(1280, 720, 1.0)
    v._custom_ocr_fn = lambda *_: [OcrBox("7", 1193, 518, 13, 17, 0.610206)]
    assert v.read_money(None, fake.image) is None
    fake.image[rect.y + 8:rect.y + 23, rect.x + 16:rect.x + 21] = (0, 200, 250)
    assert v.read_money(None, fake.image) == 1
    fake.image[rect.y + 8:rect.y + 11, rect.x + 10:rect.x + 20] = (0, 200, 250)
    v._custom_ocr_fn = lambda *_: [OcrBox("7", 1181, 513, 25, 28, 0.95)]
    assert v.read_money(None, fake.image) == 7
    v._custom_ocr_fn = lambda *_: [OcrBox("17", 1181, 513, 25, 28, 0.95)]
    assert v.read_money(None, fake.image) == 17


@pytest.mark.parametrize("texts,hit", [
    (["资金", "不足"], True), (["不足"], True), (["准备就绪"], False), (["人手不足"], False),
])
def test_no_funds_even_when_ocr_splits_the_message(game, texts, hit):
    ctrl, _, fake = game
    ctrl.vision._custom_ocr_fn = lambda *_: [OcrBox(t, i * 30, 80, 30, 20) for i, t in enumerate(texts)]
    assert ctrl.vision.is_no_funds_toast(None, fake.image) is hit


def test_recheck_wallet_before_inference(game):
    ctrl, brain, fake = game
    st = screen(money=7, shop_cards={5: ShopSlotReading(5, "陨星", "operator", price=0)})
    ctrl.vision.read_money = Mock(return_value=1)
    ctrl.vision.read_state = Mock(side_effect=[screen(money=1), st, screen(is_rest_phase=False)])
    seen = []
    def predict():
        seen.append((brain.env.money, bool(brain.env.action_mask()[ACT_BUY_START + 5])))
        return (ACT_REFRESH if len(seen) == 1 else ACT_END_TURTLE), 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(None, fake, CFG)
    assert seen == [(1, False), (1, False)]
    assert fake.clicks == [(1216, 458)]
    snap = ctrl.build_ai_memory_snapshot()
    assert snap["shop"][5]["cost"] == 2 and snap["shop"][5]["ocr_price"] == 0
    ctrl.vision.read_money.return_value = 7
    assert ctrl._verify_turn_money(None, lambda: fake.image, observed=7, previous=1, k=1.0) == 7


def test_unreadable_wallet_blocks_input(game):
    ctrl, brain, fake = game
    ctrl.vision.read_state = Mock(return_value=screen(money=None))
    ctrl.vision.read_money = Mock(return_value=None)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_not_called()
    assert not fake.clicks and not fake.swipes


@pytest.mark.parametrize("kind,name,after,toast", [
    ("operator", "陨星", 1, False),
    ("operator", "陨星", 5, True),
    ("equipment", "不屈弹射器", 6, True),
    ("equipment", "不屈弹射器", 1, False),
])
def test_rejected_purchase_never_updates_either_ledger(game, kind, name, after, toast):
    ctrl, brain, fake = game
    fake.image[:40] = 200
    st = screen(shop_cards={5: ShopSlotReading(5, name, kind, tap_point=(988, 636))})
    ctrl.vision.read_state = Mock(return_value=st)
    ctrl.vision.is_no_funds_toast = Mock(return_value=toast)
    ctrl.vision.read_money = Mock(return_value=after)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(0, None))
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 5, 1.0))
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"] and "取消记账" in result["reason"]
    assert len(fake.clicks) == 2 and not fake.swipes
    brain.apply_shadow_action.assert_not_called()
    assert not ctrl.live_bench_slots and not brain.env.equip_bag and not ctrl._pending_board_merges


@pytest.mark.parametrize("after,confirmed", [(7, False), (5, True)])
def test_paid_buy_uses_new_occupied_slot_not_largest_brightness_change(game, after, confirmed):
    ctrl, brain, fake = game
    fake.image[:40] = 200
    old = fake.image
    fresh = old.copy()
    fresh[500:600, 930:1050] = 230
    fake.on_click = lambda f, pt: setattr(f, "image", fresh)
    st = screen(shop_cards={5: ShopSlotReading(5, "陨星", "operator", tap_point=(988, 550))})
    ctrl.vision.read_state = Mock(side_effect=[st, screen(is_rest_phase=False)])
    ctrl.vision.read_money = Mock(return_value=after)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(0, None))
    ctrl.vision.detect_occupied_bench_slots = lambda image, **kw: [9] if image is old else [9, 8]
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 5, 1.0))
    brain.apply_shadow_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.live_bench_slots == ([(8, "陨星")] if confirmed else [])
    assert brain.apply_shadow_action.call_count == int(confirmed)


def _pending_pair(ctrl):
    for cell, facing in [((1, 2), "left"), ((2, 0), "right")]:
        ctrl.board_unit_records[cell] = "慕斯"
        ctrl.occupied_board_cells.add(cell)
        ctrl._set_board_unit_meta(cell, "慕斯", elite=False, facing=facing, equips=["不屈弹射器"] if facing == "left" else [])
    assert ctrl._reconcile_operator_merge_on_buy("慕斯", defer_board=True)
    assert all(m["uncertain"] for m in ctrl.board_unit_meta.values())


def test_merge_verifies_actual_survivor_before_next_decision(game):
    ctrl, brain, fake = game
    _pending_pair(ctrl)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.vision.board_cell_texture = Mock(return_value=0)
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading(None, None, panel_opened=False),
        DetailPanelReading("慕斯", "operator", confidence=1.0, elite=1, panel_opened=True),
    ])
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(is_rest_phase=False)])
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    brain.predict_action.assert_not_called()
    assert ctrl.inspect_point_via_detail.call_count == 2
    assert ctrl.board_unit_records == {(2, 0): "慕斯"}
    m = ctrl.board_unit_meta[(2, 0)]
    assert m["elite"] and m["facing"] == "right" and m["equips"] == ["不屈弹射器"]
    assert not ctrl._pending_board_verify and not ctrl._pending_board_merges


@pytest.mark.parametrize("inspect,read", [
    (False, None),
    (True, DetailPanelReading("角峰", "operator", confidence=1.0, elite=1)),
    (True, DetailPanelReading("慕斯", "operator", confidence=1.0, elite=0)),
    (True, DetailPanelReading(None, None, panel_opened=False)),
])
def test_unresolved_merge_preserves_candidates_and_blocks_play(game, inspect, read):
    ctrl, brain, fake = game
    _pending_pair(ctrl)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": inspect})
    ctrl.inspect_point_via_detail = Mock(return_value=read)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"] and not fake.clicks and not fake.swipes
    brain.predict_action.assert_not_called()
    assert len(ctrl.board_unit_records) == 2 and ctrl._pending_board_merges
    if not inspect:
        ctrl.inspect_point_via_detail.assert_not_called()
    ctrl.reset_match_state()
    assert not ctrl._pending_board_merges


def _r3_purchase(game, *, kind="operator", name="折桠", slot=3, money=5, price=2, promo=False):
    """用同一张卡的普通、待确认、已买三种帧模拟 MuMu，实机路径仍经过全部操作保护。"""
    from agent.geometry import PixelPoint
    from agent.main import _ShopPurchase

    ctrl, brain, fake = game
    ctrl.match_map_id = "m10"
    brain.set_map("m10")
    v = ctrl.vision
    normal = np.full_like(fake.image, 75)
    normal[:30] = 180
    selected, bought = normal.copy(), normal.copy()
    selected[540:700, 610:740] = (180, 200, 0)
    bought[540:700, 610:740] = (44, 14, 12)
    fake.image = normal
    pt = PixelPoint(668, 666)
    card = ShopSlotReading(slot, name, kind, tap_point=(666, 636), price=price)
    st = screen(round_num=3, remaining_deploy=8, raw_ready="准备就绪", money=money, level=1,
                shop_cards={slot: card}, in_promo_pick=promo)
    ctrl._last_turn_round = 3
    v.read_state = Mock(return_value=st)
    v.purchase_phase_active = Mock(return_value=True)
    v.purchase_confirm_point = Mock(side_effect=lambda ctx, frame, c, **kw: pt if frame is selected else None)
    v.purchase_card_vacated = Mock(side_effect=lambda before, after, c: after is bought)
    v.has_detail_panel = Mock(side_effect=lambda frame: frame is selected)
    v.is_no_funds_toast = Mock(return_value=False)
    v.is_bench_full_toast = Mock(return_value=False)
    v.read_money = Mock(side_effect=lambda ctx, frame, **kw: money - price if frame is bought else money)
    v.detect_occupied_bench_slots.side_effect = lambda frame, **kw: [9] if frame is bought else []
    ctrl._scan_equip_slots_safe = Mock(side_effect=lambda frame, **kw: [4] if frame is bought else [])
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False, before_input=ctrl._check_auto_input)
    purchase = _ShopPurchase(ctrl, object(), actor, lambda: fake.post_screencap().wait().get(),
                             st, card, normal, price, set(), [])
    return purchase, normal, selected, bought


@pytest.mark.parametrize("next_step", [False, True])
def test_r3_delayed_purchase_credited_once_before_refresh(game, next_step):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    # 02:44:38 买入，先读到 5 金。稍后卡位 #3 消失、整备 #9 新增，实扣 2 金。
    feedback = iter([selected, normal, normal, bought] if next_step else [selected, normal, bought])
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected)
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, bought)
    fake.on_screencap = capture
    after = screen(round_num=3, money=3, level=1, remaining_deploy=7, raw_ready="准备就绪", shop_cards={})
    ctrl.vision.read_state.side_effect = [purchase.state, after, screen(is_battle=True, is_rest_phase=False)]
    applied = []
    real_step = brain.apply_shadow_action
    def step(action):
        applied.append((action, brain.env.money))
        real_step(action)
    brain.apply_shadow_action = step
    def predict():
        if not applied:
            return ACT_BUY_START + 3, 1.0
        assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 3
        assert [u.spec.name for u in brain.env.board + brain.env.bench] == ["折桠"]
        return ACT_REFRESH, 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert applied == [(ACT_BUY_START + 3, 5), (ACT_REFRESH, 3)]
    assert fake.clicks == [(666, 636), (668, 666), (1216, 458)]
    assert ctrl.vision.read_money.call_count == (4 if next_step else 3)
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("outcome", ["late", "no_charge", "stuck"])
def test_r3_confirmation_overlay_is_not_a_second_payment(game, outcome):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, normal, selected, bought = _r3_purchase(game, slot=5, money=2)
    def on_click(sim, xy):
        sim.image = selected if len(sim.clicks) <= 2 else {
            "late": bought, "no_charge": normal, "stuck": selected,
        }[outcome]
    fake.on_click = on_click
    if outcome == "stuck":
        with pytest.raises(_AutoInputStopped):
            purchase.run()
        assert ctrl.read_manual_control()["paused"]
    else:
        result = purchase.run()
        assert result.confirmed == (outcome == "late")
        assert result.unchanged == (outcome == "no_charge")
        assert not ctrl.read_manual_control()["paused"]
    assert len(fake.clicks) == 3
    assert fake.clicks[:2] == [(666, 636), (668, 666)]
    assert fake.clicks[2][1] < 400  # 只点空白关闭面板
    assert not fake.swipes


@pytest.mark.parametrize("reason", ["manual", "skip", "battle", "vanished", "missing", "already_paid"])
def test_r3_confirmation_checks_latest_frame_and_controls(game, reason):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    def select(sim, xy):
        sim.image = {"missing": normal, "already_paid": bought}.get(reason, selected)
    fake.on_click = select
    def phase(*a, **kw):
        if not fake.clicks:
            return True
        mc = ctrl.read_manual_control()
        if reason == "manual":
            ctrl._write_manual_control({**mc, "paused": True})
        if reason == "skip":
            ctrl._write_manual_control({**mc, "pending_commands": [{"cmd": "skip_shop_round"}]})
        if reason == "vanished":
            fake.image = normal
        return reason != "battle"
    ctrl.vision.purchase_phase_active.side_effect = phase
    if reason in ("manual", "battle", "skip"):
        with pytest.raises(_AutoInputStopped):
            purchase.run()
    else:
        result = purchase.run()
        assert result.confirmed == (reason == "already_paid")
    assert fake.clicks == [(666, 636)] and not fake.swipes


@pytest.mark.parametrize("budget", [2, 4])
def test_r3_two_confirmed_no_charges_end_shopping_without_manual_pause(game, budget):
    ctrl, brain, fake = game
    purchase, normal, selected, _ = _r3_purchase(game)
    purchase.state.shop_cards[5] = ShopSlotReading(5, "陨星", "operator", tap_point=(989, 636), price=2)
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if xy[1] == 636 else normal)
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in (3, 5)])
    brain.apply_shadow_action = Mock()
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10", "max_actions_per_round": budget})
    assert fake.clicks == [(666, 636), (668, 666), (989, 636), (668, 666), (1200, 103)]
    brain.apply_shadow_action.assert_not_called()
    assert not ctrl.read_manual_control()["paused"] and not ctrl.live_bench_slots


@pytest.mark.parametrize("first_miss", [False, True])
def test_r3_last_purchase_rechecked_before_deploy_even_when_out_of_steps(game, first_miss):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    purchase.state.shop_cards[5] = ShopSlotReading(5, "陨星", "operator", tap_point=(989, 636), price=2)
    slots = ([5] if first_miss else []) + [3]
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if xy[1] == 636 else normal)
    frames = iter([normal, normal, normal, bought])
    def capture(sim):
        if len(sim.clicks) == 2 * len(slots):
            sim.image = next(frames, bought)
    fake.on_screencap = capture
    after = screen(round_num=3, money=3, remaining_deploy=0, raw_ready="准备就绪", level=1, shop_cards={})
    ctrl.vision.read_state.side_effect = lambda *a, **kw: after if fake.image is bought else purchase.state
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in slots])
    brain.apply_shadow_action = Mock(wraps=brain.apply_shadow_action)
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10", "max_actions_per_round": len(slots)})
    brain.apply_shadow_action.assert_called_once_with(ACT_BUY_START + 3)
    assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 3
    assert not ctrl.read_manual_control()["paused"]
    assert brain.predict_action.call_count == len(slots)


@pytest.mark.parametrize("fault", ["phase_changed", "card_changed", "manual"])
def test_r3_stale_decision_never_selects_a_card(game, fault):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, _, _, bought = _r3_purchase(game)
    def phase(*a, **kw):
        if fault == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        elif fault == "card_changed":
            fake.image = bought
        return fault != "phase_changed"
    ctrl.vision.purchase_phase_active.side_effect = phase
    with pytest.raises(_AutoInputStopped):
        purchase.run()
    assert not fake.clicks and not fake.swipes


@pytest.mark.parametrize("case", [
    "left_consumed", "right_consumed", "reversed_order", "unrelated_change",
    "before_missing", "both_visible", "board_copy", "manual_lock", "unknown_copy",
])
def test_receipt_r14_bench_merge_follows_the_only_surviving_copy(game, case):
    """R14 买入后整备 #4 空了，#8 留下精锐。此前 #4 被误记为精锐，直到下一次查名。"""
    ctrl, brain, fake = game
    name = "艾雅法拉"
    slots = [8, 4] if case == "reversed_order" else [4, 8]
    if case == "board_copy":
        ctrl.board_unit_records[(1, 1)] = name
        ctrl.occupied_board_cells.add((1, 1))
        slots = [4]
    ctrl.live_bench_slots = [(i, name) for i in slots] + [(1, "真理")]
    ctrl.live_bench_meta = {
        i: {"name": name, "elite": False, "equips": ["迅捷作战粮"] if i == 4 else [],
            "uncertain": case == "unknown_copy" and i == 8} for i in slots
    }
    tx, _, _, bought = _r3_purchase(game, name=name, price=3, money=16)
    tx.roster_locked = case == "manual_lock"
    before = {1, *slots}
    after = before - ({8} if case in ("right_consumed", "reversed_order") else {4})
    if case == "unrelated_change":
        after.discard(1)
    if case == "before_missing":
        before.discard(4)
    if case == "both_visible":
        after = before
    tx.before_slots = frozenset(before)
    ctrl._last_detected_bench_occ = sorted(before)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *args, **kwargs: sorted(after)
    brain.sync_live_state(tx.state, map_id="m10")
    brain.apply_shadow_action = Mock()
    receipt = tx._observe(bought, 1)
    assert receipt.confirmed and receipt.debit and receipt.new_slot is None
    tx.commit(receipt, brain)
    brain.apply_shadow_action.assert_called_once_with(ACT_BUY_START + tx.card.slot)
    assert not fake.clicks
    assert (1, "真理") in ctrl.live_bench_slots
    if case == "board_copy":
        assert ctrl.board_unit_meta[(1, 1)]["elite"]
        assert ctrl.live_bench_slots == [(1, "真理")]
        return
    # 整备变化不唯一、只看到一份、人工锁定或身份不明时，不得据此改选别的格子。
    kept = 8 if case == "left_consumed" else 4
    assert [i for i, nm in ctrl.live_bench_slots if nm == name] == [kept]
    assert ctrl.live_bench_meta[kept]["elite"]
    assert ctrl.live_bench_meta[kept]["equips"] == ["迅捷作战粮"]
    tentative = case in ("unrelated_change", "before_missing", "both_visible", "unknown_copy")
    assert ctrl.live_bench_meta[kept]["uncertain"] is tentative
    assert ctrl.live_bench_meta[kept]["inspect_status"] == ("uninspected" if tentative else "confirmed")
    assert set(ctrl._last_detected_bench_occ) == (after if case != "manual_lock" else {1, kept})
    assert (set(slots) - {kept}).isdisjoint(ctrl.live_bench_meta)


def test_r3_free_promo_and_merge_need_independent_evidence(game):
    ctrl, brain, fake = game
    ctrl.board_unit_records = {(1, 1): "折桠", (1, 2): "折桠"}
    purchase, _, selected, bought = _r3_purchase(game, promo=True, price=0)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: []
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else bought)
    brain.sync_live_state(purchase.state, map_id="m10")
    brain.apply_shadow_action = Mock()
    result = purchase.run()
    assert result.confirmed and result.new_slot is None and not ctrl._pending_board_merges
    purchase.commit(result, brain)
    assert not ctrl.live_bench_slots and "折桠" in ctrl._pending_board_merges
    with pytest.raises(RuntimeError):
        purchase.commit(result, brain)
    brain.apply_shadow_action.assert_called_once_with(ACT_BUY_START + 3)
    ctrl.vision.read_money.assert_not_called()


def test_r3_full_banner_alone_never_triggers_sale(game):
    ctrl, _, fake = game
    purchase, normal, selected, _ = _r3_purchase(game)
    ctrl.vision.is_hand_full.return_value = True
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else normal)
    result = purchase.run()
    assert result.unchanged and not result.full and not result.confirmed


@pytest.mark.parametrize("condition", ["confirmed", "pending", "no_debit", "not_sold", "unreadable"])
def test_occluded_equipment_requires_debit_and_sold_card(game, condition):
    ctrl, brain, fake = game
    p, _, _, bought = _r3_purchase(game, kind="equipment", name="坚守盾牌", price=1)
    ctrl._last_detected_bench_occ = [8, 9]
    ctrl._scan_equip_slots_safe = Mock(return_value=[])
    ctrl.vision.has_detail_panel = Mock(return_value=condition == "pending")
    ctrl.vision.purchase_card_vacated = Mock(return_value=condition != "not_sold")
    ctrl.vision.read_money = Mock(return_value={"no_debit": 5, "unreadable": None}.get(condition, 4))
    receipt = p._observe(bought, 1)
    assert receipt.confirmed == (condition == "confirmed")
    assert receipt.new_slot is None
    if receipt.confirmed:
        brain.sync_live_state(p.state, map_id="m10")
        brain.apply_shadow_action = Mock()
        p.commit(receipt, brain)
        assert ctrl._inspected_equip_cache[4].name == "坚守盾牌"
        brain.apply_shadow_action.assert_called_once()
    else:
        assert not ctrl._inspected_equip_cache
    assert not fake.clicks


@pytest.mark.parametrize("outcome", ["paid", "stale", "already_selected", "wrong_text", "cyan_text_changed"])
def test_purchase_rechecks_original_slot_before_one_payment(game, outcome):
    from agent.geometry import PixelRect
    from test_purchase_vision import _selected
    ctrl, _, fake = game
    p, normal, selected, bought = _r3_purchase(game)
    del ctrl.vision.purchase_confirm_point
    rect = PixelRect(610, 540, 116, 144)
    p.card.norm_rect = rect.to_norm_rect(1280, 720)
    tile = _selected()[391:535, 702:818]
    if outcome != "cyan_text_changed":
        tile[(tile == (234, 225, 3)).all(axis=2)] = (145, 198, 238)
    selected[540:684, 610:726] = tile
    changed = selected.copy()
    if outcome == "already_selected":
        fake.image = selected

    def read(frame, roi):
        assert frame is selected or frame is changed
        wrong = frame is changed or outcome == "wrong_text"
        return [OcrBox("无法购买" if wrong else "确认购买", roi.x, roi.y, roi.w, roi.h)]

    ctrl.vision._custom_ocr_fn = read

    def phase(ctx, frame, **kw):
        if frame is selected and outcome == "stale":
            fake.image = normal
        if frame is selected and outcome == "cyan_text_changed":
            fake.image = changed
        return True

    ctrl.vision.purchase_phase_active.side_effect = phase

    def action(sim, xy):
        sim.image = selected if xy == (666, 636) else bought

    fake.on_click = action
    p._select_and_confirm()
    expected = [] if outcome == "already_selected" else [(666, 636)]
    if outcome in ("paid", "already_selected"):
        expected.append((668, 652))
    assert fake.clicks == expected


@pytest.mark.parametrize("reason", ["wrong_price", "toast", "no_card_or_slot", "unpaid_slot", "unreadable", "missing_slot"])
def test_r3_real_conflict_still_pauses_without_recording(game, reason):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    after = normal if reason == "no_card_or_slot" else bought
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else after)
    ctrl.vision.read_money.side_effect = None
    ctrl.vision.read_money.return_value = {"wrong_price": 1, "unpaid_slot": 5, "unreadable": None}.get(reason, 3)
    if reason == "missing_slot":
        ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: []
    ctrl.vision.is_no_funds_toast.return_value = reason == "toast"
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    brain.apply_shadow_action = Mock()
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert ctrl.read_manual_control()["paused"] and not ctrl.live_bench_slots
    assert fake.clicks == [(666, 636), (668, 666)] and not fake.swipes
    brain.apply_shadow_action.assert_not_called()


def test_r3_folding_purchase_after_refresh_does_not_inherit_false_failure(game):
    """同一回合先在 #3 延迟成交，刷新后 #5 确认按钮滞留。只能记一次折桠。"""
    from agent.geometry import PixelPoint

    ctrl, brain, fake = game
    purchase, normal, selecting3, paid3 = _r3_purchase(game)
    refreshed = normal.copy()
    selecting5 = refreshed.copy()
    selecting5[540:700, 940:1080] = (180, 200, 0)
    card5 = ShopSlotReading(5, "折桠", "operator", tap_point=(989, 636), price=2)
    state3 = screen(round_num=3, level=1, money=3, remaining_deploy=0, raw_ready="准备就绪", shop_cards={})
    state5 = screen(round_num=3, level=1, money=2, remaining_deploy=0, raw_ready="准备就绪", shop_cards={5: card5})
    v = ctrl.vision
    v.read_state.side_effect = lambda ctx, f, **kw: purchase.state if f is normal else state3 if f is paid3 else state5
    v.purchase_confirm_point.side_effect = lambda ctx, f, c, **kw: (
        PixelPoint(668, 666) if c.slot == 3 and f is selecting3 else
        PixelPoint(1014, 672) if c.slot == 5 and f is selecting5 else None
    )
    v.has_detail_panel.side_effect = lambda f: f is selecting3 or f is selecting5
    v.read_money.side_effect = lambda ctx, f, **kw: 5 if f is normal else 3 if f is paid3 else 2
    v.detect_occupied_bench_slots.side_effect = lambda f, **kw: [] if f is normal or f is selecting3 else [9]
    feedback = iter([normal, normal, normal, paid3])
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, paid3)
    def click(sim, xy):
        sim.image = {(666, 636): selecting3, (989, 636): selecting5, (1014, 672): selecting5}.get(xy, refreshed)
    fake.on_click, fake.on_screencap = click, capture
    brain.predict_action = Mock(side_effect=[(a, 1.0) for a in
                                             (ACT_BUY_START + 3, ACT_REFRESH, ACT_BUY_START + 5, ACT_END_TURTLE)])
    brain.apply_shadow_action = Mock(wraps=brain.apply_shadow_action)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, [9]))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert [call.args[0] for call in brain.apply_shadow_action.call_args_list] == [ACT_BUY_START + 3, ACT_REFRESH]
    assert fake.clicks[:5] == [(666, 636), (668, 666), (1216, 458), (989, 636), (1014, 672)]
    assert len(fake.clicks) == 7 and fake.clicks[5][1] < 400 and fake.clicks[6] == (1200, 103)
    assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 2
    assert not ctrl.read_manual_control()["paused"] and not fake.swipes


def test_r3_equipment_delayed_debit_records_new_slot_once(game):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game, kind="equipment", name="坚守盾牌", price=1)
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected)
    feedback = iter([normal, bought])
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, bought)
    fake.on_screencap = capture
    ctrl.vision.read_state.side_effect = [purchase.state, screen(is_battle=True, is_rest_phase=False)]
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert len(fake.clicks) == 2 and not ctrl.live_bench_slots
    assert ctrl._inspected_equip_cache[4].name == "坚守盾牌"
    assert brain.env.money == 4 and len(brain.env.equip_bag) == 1


def test_two_unconfirmed_purchases_halt_before_ready(game):
    ctrl, brain, fake = game
    cards = {i: ShopSlotReading(i, "陨星", "operator") for i in (4, 5)}
    ctrl.vision.read_state = Mock(side_effect=[screen(shop_cards=cards), screen(shop_cards=cards)])
    ctrl.vision.read_money = Mock(return_value=7)
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in (4, 5)])
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert "连续两次购买" in result["reason"]
    assert ctrl.read_manual_control()["paused"] and not fake.swipes
    assert len(fake.clicks) == 4 and (1200, 103) not in fake.clicks
    brain.apply_shadow_action.assert_not_called()


def test_post_merge_promo_and_balance_checked_before_next_purchase(game):
    ctrl, brain, fake = game
    from env import UnitInst
    brain.begin_rest_turn(5)
    brain.env.board = [UnitInst(spec=brain.env.catalog.operators["慕斯"], elite=False) for _ in range(2)]
    for cell in ((1, 2), (2, 0)):
        ctrl.board_unit_records[cell] = "慕斯"
        ctrl.occupied_board_cells.add(cell)
        ctrl._set_board_unit_meta(cell, "慕斯", elite=False, source="detail_panel")
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    # 无标题晋升页，必须先完成免费选牌并确认入队，才可以查棋盘。
    pair = screen(money=3, remaining_deploy=6, shop_cards={2: ShopSlotReading(2, "慕斯", "operator")})
    promo = screen(money=1, remaining_deploy=7, shop_cards={
        i: ShopSlotReading(i, n, "operator", tap_point=(670 + i * 160, 630))
        for i, n in enumerate(["耶拉", "青枳", "车尔尼"])
    })
    def regular():
        return screen(money=7, remaining_deploy=7, shop_cards={5: ShopSlotReading(5, "陨星", "operator")})
    ctrl.vision.read_state = Mock(side_effect=[pair, promo, regular(), regular(), screen(is_ready=True)])
    ctrl.vision.read_money = Mock(return_value=1)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(8, None))
    ctrl.vision.board_cell_texture = lambda _, cell: int(cell == (2, 0))
    def inspect(*a, **kw):
        assert len(fake.clicks) == 4 and promo.in_promo_pick
        assert ctrl.live_bench_slots == [(8, "耶拉")]
        return DetailPanelReading("慕斯", "operator", 1.0, elite=1)
    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    decisions = iter([ACT_BUY_START + 2, ACT_BUY_START + 3, ACT_END_TURTLE])
    def predict():
        act = next(decisions)
        if act == ACT_END_TURTLE:
            assert brain.env.money == 1 and not brain.env.action_mask()[ACT_BUY_START + 5]
        return act, 1.0
    brain.predict_action = Mock(side_effect=predict)
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert not result.get("reason") and not ctrl.read_manual_control()["paused"]
    assert brain.predict_action.call_count == 3 and ctrl.inspect_point_via_detail.call_count == 1
    assert len(fake.clicks) == 4 and ctrl.board_unit_records == {(2, 0): "慕斯"}
    assert ctrl.board_unit_meta[(2, 0)]["elite"]
    assert all(u.spec.name != "陨星" for u in brain.env.board + brain.env.bench)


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
    assert overrides["Stronghold_FlowEnterSoloSim"]["enabled"] is False
    assert overrides["Stronghold_FlowStartSimulation"]["enabled"] is False
    ctrl._read_settlement_result = Mock(return_value="模拟完成")
    for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
        assert overrides[name]["next"] == []
        ctrl.execute_match_flow(None, fake, overrides[name]["custom_action_param"])
    assert ctrl._matches_finished == 1 and ctrl._match_results == ["模拟完成"]
    assert not fake.clicks


def test_single_match_starts_only_when_lobby_is_visible():
    tasker = Mock()
    tasker.controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3))
    tasker.resource.get_node_data.return_value = {
        "recognition": {"type": "TemplateMatch", "param": {"template": ["lobby.png"]}}
    }
    detail = tasker.post_recognition.return_value.wait.return_value.get.return_value
    node = Mock()
    detail.nodes = [node]
    for hit in (False, True):
        node.recognition.hit = hit
        opening = run_live._at_opening_screen(tasker)
        assert opening is hit
        nodes = run_live._auto_flow_override(False, {}, at_opening=opening)
        assert nodes.get("Stronghold_FlowStartSimulation", {}).get("enabled", True) is hit
        assert nodes["Stronghold_FlowReturnHome"]["next"] == []
        assert not nodes["Stronghold_SettlementReport"]["custom_action_param"]["auto_next"]


@pytest.mark.parametrize("entry", [
    "Stronghold_FlowArknightsTerminal", "Stronghold_FlowEnterStrongholdEvent",
    "Stronghold_FlowSelectSoloTab", "Stronghold_FlowStartSimulationOcr",
])
def test_one_match_accepts_verified_pre_lobby_entry(entry):
    tasker = Mock()
    tasker.controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3))
    tasker.resource.get_node_data.side_effect = lambda name: {
        "recognition": {"type": "OCR", "param": {"expected": [name]}}
    }

    def recognize(kind, param, image):
        job = Mock()
        hit = Mock()
        hit.recognition.hit = param.expected == [entry]
        job.wait.return_value.get.return_value.nodes = [hit]
        return job

    tasker.post_recognition.side_effect = recognize
    assert run_live._at_opening_screen(tasker)
    for name in ("Stronghold_FlowSelectSoloTab", "Stronghold_FlowStartSimulationOcr"):
        assert run_live._auto_flow_override(False, {})[name]["enabled"] is False
        assert run_live._auto_flow_override(True, {}, play_mode="coop")[name]["enabled"] is False
        assert run_live._auto_flow_override(False, {}, at_opening=True, play_mode="coop")[name]["enabled"] is False


def test_solo_tab_never_uses_the_queue_box(game):
    ctrl, _, fake = game
    solo = OcrBox("个人模拟", 980, 563, 85, 30)
    coop = OcrBox("联合模拟", 1115, 563, 87, 30)
    queue = OcrBox("搜寻队友", 1120, 653, 123, 38)
    labels = []
    ctrl.vision._custom_ocr_fn = lambda *_: labels

    def switch(mode="solo"):
        return ctrl.execute_match_flow(None, fake, {"step": "select_solo_tab", "play_mode": mode},
                                       box=(1120, 653, 123, 38))

    for boxes in ([solo, coop], [solo, queue], [coop, queue], [solo, solo, coop, queue],
                  [OcrBox("个人模拟", 980, 563, 85, 30, 0.8), coop, queue],
                  [OcrBox("个人模拟", 780, 563, 85, 30), coop, queue]):
        labels[:] = boxes
        assert not switch()["clicked"]
    labels[:] = [solo, OcrBox("iii", 1101, 563, 39, 28, 0.77), coop, queue]
    assert not switch("coop")["clicked"]
    assert not fake.clicks
    assert switch()["clicked"]
    assert fake.clicks == [(round(solo.cx), round(solo.cy))]


def test_coop_reconnect_banner_is_status_only_and_clears_on_recovery(game, monkeypatch):
    ctrl, _, fake = game
    monkeypatch.delattr(ctrl, "_save_ai_memory_snapshot")  # 此处要验证真快照的状态切换。
    ctrl.set_play_mode("coop")
    ctrl.vision.read_state = lambda *a, **kw: screen(
        is_rest_phase=False, shop_expanded=False, round_num=None, raw_ready="人", raw_banner="AV",
    )
    ocr = Mock(return_value=[OcrBox("等待重新连接中……", 565, 626, 159, 26)])
    ctrl.vision._custom_ocr_fn = ocr
    assert not ctrl.vision.coop_wait_notice(object(), fake.image)
    ocr.assert_not_called()
    fake.image[634:646, 565:720] = (36, 103, 235)
    hit, detail = ctrl.check_rest_phase(object(), fake.image)
    assert not hit and detail["source"] == "coop_reconnecting"
    assert ctrl._last_phase_tag == "联机重连中"
    for text, score in (("断线重连", 0.99), ("等待重新连接中", 0.62)):
        ocr.return_value = [OcrBox(text, 565, 626, 159, 26, score)]
        assert not ctrl.vision.coop_wait_notice(object(), fake.image)
    ocr.side_effect = RuntimeError("OCR 暂不可用")
    assert not ctrl.vision.coop_wait_notice(object(), fake.image)
    fake.image[:] = 0
    assert not ctrl.check_rest_phase(object(), fake.image)[0]
    assert ctrl._last_phase_tag == "等待休整期"
    assert not fake.clicks and not ctrl._matches_finished


def test_coop_restriction_notice_requires_both_warning_and_red_bar(game, monkeypatch):
    ctrl, _, fake = game
    ctrl.set_play_mode("coop")
    monkeypatch.delattr(ctrl, "_save_ai_memory_snapshot")
    ctrl.vision.read_state = lambda *a, **kw: screen(is_rest_phase=False, shop_expanded=False)
    boxes = [OcrBox("检测到多次违规行为，将限制联合模拟的使用", 380, 309, 520, 26)]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    assert ctrl.vision.coop_wait_notice(object(), fake.image) is None
    fake.image[450:520] = (56, 55, 153)
    hit, detail = ctrl.check_rest_phase(object(), fake.image)
    assert not hit and detail["source"] == "coop_restriction"
    assert json.loads(ctrl._state_path.read_text("utf-8"))["phase"] == "联机限制提示"
    boxes[:] = [OcrBox("是否退出本次模拟", 510, 309, 260, 26)]
    assert ctrl.vision.coop_wait_notice(object(), fake.image) is None
    assert not fake.clicks and not ctrl._matches_finished


def test_coop_search_only_enabled_for_coop_repeat():
    pipeline = json.loads((Path(run_live.__file__).parent / "resource/base/pipeline/stronghold.json").read_text("utf-8"))
    name = "Stronghold_FlowCoopSearch"
    steps = pipeline["Stronghold_AutoPlay"]["next"]
    assert steps.index("Stronghold_FlowReconnect") < steps.index(name) < steps.index("Stronghold_WaitRestPhase")
    assert pipeline[name]["expected"] == "^(搜寻队友|开始搜寻)$" and not pipeline[name]["enabled"]
    for mode in ("coop", "solo"):
        for repeat in (False, True):
            for opening in (False, True):
                nodes = run_live._build_auto_override(repeat, {}, play_mode=mode, at_opening=opening)
                node = {**pipeline[name], **nodes.get(name, {})}
                assert node["enabled"] is (mode == "coop" and repeat)
                if node["enabled"]:
                    assert not nodes["Stronghold_FlowSelectSoloTab"]["enabled"]
                    assert node["custom_action_param"]["auto_next"] is True


def test_coop_search_rechecks_lobby_and_manual_control(game):
    ctrl, _, fake = game
    cfg = run_live._auto_flow_override(True, {}, play_mode="coop")["Stronghold_FlowCoopSearch"]["custom_action_param"]
    solo = OcrBox("个人模拟", 950, 548, 89, 30)
    coop = OcrBox("联合模拟", 1129, 550, 77, 25)
    queue = OcrBox("搜寻队友", 1091, 643, 145, 45)
    labels = [solo, coop, queue]
    ctrl.vision._custom_ocr_fn = lambda *_: labels

    def search(**updates):
        return ctrl.execute_match_flow(None, fake, {**cfg, **updates}, box=(816, 640, 140, 47))

    assert search()["reason"] == "coop_search_disabled"
    ctrl.set_play_mode("coop")
    assert search(auto_next=False)["reason"] == "coop_search_disabled"
    assert search(play_mode="solo")["reason"] == "coop_search_disabled"
    with patch.object(ctrl, "_locked_runtime_cfg", {"play_mode": "solo"}):
        assert search()["reason"] == "coop_search_disabled"
    with patch.object(ctrl.vision, "_opening_labels", side_effect=RuntimeError("本帧 OCR 失败")):
        assert search()["reason"] == "coop_lobby_unconfirmed"
    assert search()["reason"] == "coop_lobby_unconfirmed"  # 遮罩下的文字
    fake.image[640:695, 1080:1250] = (175, 200, 5)
    for boxes in ([solo, queue], [coop, queue], [solo, coop, queue, queue],
                  [solo, coop, OcrBox("搜寻队友", 1091, 643, 145, 45, 0.81)],
                  [solo, coop, OcrBox("取消匹配", 1091, 643, 145, 45)],
                  [solo, coop, OcrBox("继续搜寻", 1091, 643, 145, 45)]):
        labels[:] = boxes
        assert search()["reason"] == "coop_lobby_unconfirmed"
    labels[:] = [solo, coop, queue]
    for change in ({"paused": True}, {"pending_commands": ["click"]}, {"control_unavailable": True}):
        with patch.object(ctrl, "read_manual_control", side_effect=[{"paused": False}, change]):
            assert search()["reason"] == "manual_control"
    assert not fake.clicks
    ctrl._match_settled = True
    ctrl._next_opening_strategy = ("coop", "band_bonus")
    assert search()["clicked"]
    assert fake.clicks == [(1164, 666)]
    assert ctrl._next_opening_strategy == ("coop", "band_bonus")
    assert search()["reason"] == "coop_search_pending"
    assert len(fake.clicks) == 1
    start = OcrBox("开始搜寻", 1080, 636, 146, 45)
    labels[:] = [solo, coop, start]
    assert not search()["clicked"]
    labels[:] = [OcrBox("请选择模拟难度", 1021, 26, 182, 25), start]
    assert ctrl.vision.solo_lobby_tab_point(None, fake.image) is None
    assert search()["clicked"]
    assert fake.clicks == [(1164, 666), (1153, 658)]
    assert search()["reason"] == "coop_search_pending"
    with patch("agent.main.time.monotonic", return_value=ctrl._coop_search_retry_after["开始搜寻"] + 1):
        assert search()["clicked"]
    labels.clear()
    assert not search()["clicked"]
    assert len(fake.clicks) == 3


def test_single_match_recognizes_solo_button_by_ocr():
    from maa.pipeline import JOCR, JRecognitionType

    tasker = Mock()
    tasker.controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3))
    tasker.resource.get_node_data.return_value = {
        "recognition": {"type": "OCR", "param": {"expected": ["^独立模拟$"], "roi": [1080, 631, 186, 75]}}
    }
    tasker.post_recognition.return_value.wait.return_value.get.return_value.nodes = [Mock()]
    assert run_live._at_opening_screen(tasker)
    kind, param, _ = tasker.post_recognition.call_args.args
    assert kind == JRecognitionType.OCR and isinstance(param, JOCR)
    assert param.expected == ["^独立模拟$"]


@pytest.mark.parametrize("step", ["enter_solo", "enter_quick"])
def test_auto_next_ignores_old_quick_box_and_clears_stale_round_once(game, step):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 12
    ctrl.match_map_id = "m03"
    ctrl.match_banned_core = {"大炎"}
    ctrl.live_bench_slots = [(9, "真理")]
    brain._last_synced_round = 12
    boxes = [OcrBox("个人模拟", 952, 540, 100, 45), OcrBox("极速模拟", 819, 650, 136, 36)]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    cfg = {**CFG, "step": step, "auto_next": True}
    old_box = (757, 615, 66, 70)
    assert not ctrl.execute_match_flow(None, fake, cfg, box=old_box)["clicked"]
    assert not fake.clicks and ctrl.match_map_id == "m03"
    boxes.append(OcrBox("独立模拟", 1104, 650, 136, 36))
    assert ctrl.execute_match_flow(None, fake, cfg, box=old_box)["clicked"]
    assert fake.clicks == [(1172, 668)]
    assert ctrl._last_turn_round == 0 and not ctrl.match_map_id and not ctrl.match_banned_core
    assert not ctrl.live_bench_slots and brain._last_synced_round == 1
    assert ctrl._matches_finished == 0


def test_solo_button_ocr_accepts_only_adjacent_exact_fragments(game):
    ctrl, _, fake = game
    boxes = [OcrBox("模拟", 1168, 649, 64, 34), OcrBox("独立", 1100, 650, 62, 34)]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    cfg = {**CFG, "step": "enter_solo", "auto_next": True}
    assert ctrl.execute_match_flow(None, fake, cfg, box=(735, 640, 110, 60))["clicked"]
    assert fake.clicks == [(1166, 666)]


@pytest.mark.parametrize("boxes", [
    [OcrBox("极速", 1100, 650, 62, 34), OcrBox("模拟", 1168, 649, 64, 34)],
    [OcrBox("联合", 1100, 650, 62, 34), OcrBox("模拟", 1168, 649, 64, 34)],
    [OcrBox("独立", 1100, 639, 62, 28), OcrBox("模拟", 1168, 673, 64, 28)],
    [OcrBox("独立", 1100, 650, 36, 34), OcrBox("模拟", 1200, 649, 60, 34)],
    [OcrBox("独立", 1100, 650, 62, 34), OcrBox("模拟", 1168, 649, 64, 34, score=0.5)],
    [OcrBox("独立模拟", 1100, 650, 124, 34), OcrBox("联合模拟", 1100, 650, 124, 34)],
    [OcrBox("独立模拟", 1100, 650, 124, 34), OcrBox("独立模拟", 1100, 650, 124, 34)],
])
def test_solo_button_ocr_rejects_other_modes_or_ambiguous_fragments(game, boxes):
    ctrl, _, fake = game
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    cfg = {**CFG, "step": "enter_solo", "auto_next": True}
    result = ctrl.execute_match_flow(None, fake, cfg, box=(1104, 650, 136, 36))
    assert not result["clicked"] and result["reason"] == "solo_unconfirmed"
    assert not fake.clicks


@pytest.mark.parametrize("level", ["极速模拟", "标准模拟", "规程等级0", "", "规程等级21"])
def test_auto_start_requires_current_solo_level(game, level):
    ctrl, _, fake = game
    ctrl.vision._custom_ocr_fn = lambda *_: [
        OcrBox("开始模拟", 1080, 640, 146, 36),
        OcrBox(level, 20, 674, 100, 30),
        OcrBox("规程等级14", 1000, 315, 200, 48),  # 右侧列表里的未选等级
    ]
    res = ctrl.execute_match_flow(None, fake, {"step": "start_sim"}, box=(1019, 626, 58, 68))
    assert not res["clicked"] and not fake.clicks


@pytest.mark.parametrize("w,h,level", [(960, 540, 1), (1280, 720, 14), (1920, 1080, 20)])
def test_solo_opening_preserves_selected_level_and_scales_with_frame(game, w, h, level):
    ctrl, _, fake = game
    fake.image = np.full((h, w, 3), 100, np.uint8)
    def box(text, x, y):
        return OcrBox(text, round(w*x/1280)-32, round(h*y/720)-10, 64, 20)
    labels = [box("独立模拟", 1172, 668)]
    ctrl.vision._custom_ocr_fn = lambda *_: labels
    enter = {"step": "enter_solo"}
    start = {"step": "start_sim"}
    ctrl.execute_match_flow(None, fake, enter)
    assert not ctrl.execute_match_flow(None, fake, start)["clicked"]
    labels[:] = [box("开始模拟", 1152, 658), box(f"规程等级{level}", 71, 689)]
    assert not ctrl.execute_match_flow(None, fake, enter)["clicked"]
    ctrl.execute_match_flow(None, fake, start)
    assert fake.clicks == [(round(w*1172/1280), round(h*668/720)), (round(w*1152/1280), round(h*658/720))]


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


@pytest.mark.parametrize("stop", [False, True])
def test_inherited_log_writer_does_not_hold_console_open(tmp_path, stop):
    """另一写端仍开着，任务退出时也必须保留未换行的中文尾行并允许再次启动。"""
    web = StrongholdWebController(root_dir=tmp_path)
    for turn in range(2):
        rd, wd = os.pipe()
        with os.fdopen(rd, "rb", buffering=0) as reader, os.fdopen(wd, "wb", buffering=0) as writer:
            proc = Mock(stdout=reader)
            exited = threading.Event()
            proc.poll.side_effect = lambda: 0 if exited.is_set() else None
            proc.wait.return_value = 0
            proc.terminate.side_effect = exited.set
            with patch("web_ui.subprocess.Popen", return_value=proc), patch.object(web._job_guard, "bind"):
                assert web.start_task({"mode": "check", "brain": "rule"})[0]
            thread = web._log_reader
            writer.write(f"第{turn}轮\r\n中文尾行".encode("utf-8"))
            if stop:
                assert web.stop_task()[0]
            else:
                exited.set()
            thread.join(1.5)
            assert not thread.is_alive() and reader.closed
            status = web.get_status()
            assert status["status"] == "idle"
            assert [line["text"] for line in status["logs"][-3:-1]] == [f"第{turn}轮", "中文尾行"]
            assert "退出码=0" in status["logs"][-1]["text"]


def test_binary_log_pipe_preserves_split_utf8_and_final_line(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    src = (
        "import sys,time; w=sys.stdout.buffer; "
        "w.write(b'a'*65535 + '端'.encode()); w.flush(); time.sleep(.1); "
        "w.write('尾\\r\\n下一条'.encode()); w.flush()"
    )
    with subprocess.Popen([sys.executable, "-B", "-c", src], stdout=subprocess.PIPE, bufsize=0) as proc:
        web._pump_process_output(proc)
    logs = web.get_status()["logs"]
    assert logs[-3]["text"].endswith("端尾")
    assert logs[-2]["text"] == "下一条"
    assert "退出码=0" in logs[-1]["text"]


@pytest.mark.parametrize("hp", [None, 1, 18])
def test_self_check_missing_readings_do_not_publish_shadow_defaults(game, tmp_path, hp):
    ctrl, brain, _ = game
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, raw_ready="S.W.E.E.P.报告", hp=hp)
    snap = ctrl.build_ai_memory_snapshot(phase="画面自检")
    assert snap["ocr"]["unrecognized_check"] and not snap["shop"]
    for key in ("money", "round", "level", "hp", "upgrade_cost", "upgrade_cost_synced", "refresh_cost"):
        assert snap["ocr"][key] is None
    assert snap["shadow"]["money"] == brain.env.money
    assert ctrl._last_live_state.hp == hp
    assert ctrl.build_ai_memory_snapshot(phase="运营")["ocr"]["money"] == brain.env.money
    ctrl._last_live_state = screen(money=0, level=2, upgrade_cost=0, hp=13)
    real = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not real["unrecognized_check"]
    assert (real["round"], real["money"], real["level"], real["hp"], real["upgrade_cost"]) == (5, 0, 2, 13, 0)
    web = StrongholdWebController(root_dir=tmp_path)
    web._live_metrics.update(round="5", money="20", level="3")
    web.append_log("ok", '[StrongholdMAA 自检报告] {"money":null,"level":null,"round":null}')
    assert all(web.get_status()["metrics"][k] == "-" for k in ("round", "money", "level"))


def test_self_check_keeps_low_hp_in_combat_and_locked_hp(game):
    ctrl, brain, _ = game
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, round_num=6, hp=1)
    combat = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not combat["unrecognized_check"] and combat["hp"] == 1
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, hp=1)
    ctrl.apply_memory_override({"hp": 9})
    locked = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not locked["unrecognized_check"] and locked["hp"] == brain.env.hp == 9


def test_model_logs_update_workbench_metrics_and_distinguish_ocr_fallback(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    assert web._process_log_level("感知: Node.js 抓包辅助（npcap，数据缺失时使用 OCR）") == "info"
    assert web._process_log_level("[抓包回退] 快照未就绪或已超龄") == "warn"
    assert web._process_log_level("[抓包] sidecar 启动异常") == "error"
    assert web._process_log_level("[自动对账触发] R9 第 1 次尝试") == "warn"
    assert web._process_log_level("[自动对账自愈] R9 对账完成") == "ok"
    web.append_log("info", "  [抓包读取] 生效中：R9 钱=0 本=4 场上=8人")
    web.append_log("info", "  [AlphaArk] R9 刷新商店(0金) | AlphaArk 原版候选排序 | #1 logit=1.2")
    web.append_log("info", "  [AlphaArk] R9 冻结商店 | AlphaArk 原版候选排序")
    values = web.get_status()["metrics"]
    assert [values[k] for k in ("round", "money", "level", "steps", "last_action")] == [
        "9", "0", "4", 2, "拟执行 冻结商店"]
    web.append_log("info", "[抓包读取] 生效中：R10 钱=11 本=4 场上=8人")
    values = web.get_status()["metrics"]
    assert values["last_action"] == "等待决策" and values["steps"] == 0
    web.append_log("info", "[AlphaArk] R1 免费领取干员 | AlphaArk 原版候选排序")
    values = web.get_status()["metrics"]
    assert (values["round"], values["money"], values["level"], values["steps"]) == ("1", "-", "-", 1)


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


def test_shop_card_rect_ui100_aligns_closure_purchase_confirm():
    from test_purchase_vision import _selected
    from agent.geometry import PixelPoint, StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.vision import ShopSlotReading, StrongholdVision

    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    vis = StrongholdVision(geo, data)

    r5_100 = geo.shop_card_rect(5, 960, 540, k=1.0, theme="closure")
    r4_100 = geo.shop_card_rect(4, 960, 540, k=1.0, theme="closure")
    r5_90 = geo.shop_card_rect(5, 960, 540, k=0.9, theme="closure")
    assert 698 <= r5_100.x <= 705 and 115 <= r5_100.w <= 119
    assert 120 <= (r5_100.x - r4_100.x) <= 124
    assert r5_90.w == 105 and r5_90.x == 730

    # 无动态 norm_rect 回退到静态 shop_card_rect 时，仍能准确命中 100% UI 可露希尔皮肤的青色确认购买按钮
    vis.detect_shop_theme = lambda _img: "closure"  # type: ignore[method-assign]
    card_static = ShopSlotReading(slot=5, name="折桠", kind="operator", price=2, norm_rect=None, tap_point=None)
    pt = vis.purchase_confirm_point(None, _selected(), card_static, k=1.0)
    assert isinstance(pt, PixelPoint)
    assert 750 <= pt.x <= 770 and 495 <= pt.y <= 515


def test_round_ocr_glitch_spike_and_non_r1_rollback_do_not_wipe_board(game):
    ctrl, brain, fake = game
    ctrl.board_unit_records = {(1, 1): "耶拉", (1, 2): "陨星"}
    ctrl.occupied_board_cells = {(1, 1), (1, 2)}
    ctrl.match_map_id = "m02"
    ctrl._last_turn_round = 6
    brain.predict_action = Mock(side_effect=[(ACT_REFRESH, 1.0), (ACT_REFRESH, 1.0), (ACT_END_TURTLE, 1.0)])
    # 同休整回合内 R6 -> R15 -> R6 单帧跳变不得触发 boss_push 或清空棋盘与地图
    ctrl.vision.read_state = Mock(side_effect=[
        screen(round_num=6, money=6),
        screen(round_num=15, money=5),
        screen(round_num=6, money=4),
        screen(round_num=6, money=4),
    ])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 4})
    assert ctrl._last_turn_round == 6
    assert ctrl.match_map_id == "m02"
    assert ctrl.board_unit_records == {(1, 1): "耶拉", (1, 2): "陨星"}
    assert ctrl._last_posture != "boss_push"

    # 跨回合单帧非 R1 回退（R6 -> R5）同样不得清盘；真 R1 仍应立即重置新局
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = Mock(side_effect=[screen(round_num=5, money=4), screen(round_num=5, money=4)])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl.match_map_id == "m02"
    assert ctrl.board_unit_records == {(1, 1): "耶拉", (1, 2): "陨星"}

    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = Mock(side_effect=[screen(round_num=1, money=4), screen(round_num=1, money=4)])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl._last_turn_round == 1
    assert ctrl.board_unit_records == {}


def test_bench_ghost_slot_pruned_when_detail_panel_does_not_open(game):
    from agent.vision import DetailPanelReading

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    bench_state = [9, 0]
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(bench_state)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=1, money=0, remaining_deploy=8))

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        if kw.get("label") == "整备格#9":
            return DetailPanelReading(name="霜叶", kind="operator", confidence=1.0, panel_opened=True)
        return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)

    ctrl.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    dragged_slots = []

    def fake_deploy(slot, *a, **kw):
        dragged_slots.append(slot)
        if slot in bench_state:
            bench_state.remove(slot)

    # 拦截真实拖拽以验证不会对已剔除的 #0 空槽执行拖拽
    with patch.object(NativeMaaActions, "deploy_from_bench", side_effect=fake_deploy):
        ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    assert 0 not in ctrl.live_bench_meta
    assert 0 not in ctrl._last_detected_bench_occ
    assert dragged_slots == [9]


def test_data_sync_popup_clicks_checkmark_not_ocr_text_box(game):
    import json
    from pathlib import Path

    ctrl, _, fake = game
    pipe_path = Path(__file__).resolve().parents[1] / "resource" / "base" / "pipeline" / "stronghold.json"
    pipe = json.loads(pipe_path.read_text(encoding="utf-8"))
    next_nodes = pipe["Stronghold_AutoPlay"]["next"]
    assert "Stronghold_FlowDataSync" in next_nodes
    assert next_nodes.index("Stronghold_ExecuteRestTurn") < next_nodes.index("Stronghold_FlowDataSync")
    assert next_nodes.index("Stronghold_FlowDataSync") < next_nodes.index("Stronghold_WaitRestPhase")
    node = pipe["Stronghold_FlowDataSync"]
    assert node["recognition"] == "OCR"
    assert "数据已更新" in node["expected"]
    assert node["custom_action_param"]["step"] == "data_sync"

    # 1280x720：传入 OCR 文本框 (400, 310, 480, 40)，仍应点击下方白底对勾 (640, 491) 而非文字中心 (640, 330)
    fake.image = np.zeros((720, 1280, 3), dtype=np.uint8)
    res_720 = ctrl.execute_match_flow(None, fake, {"step": "data_sync", "label": "数据同步确认"}, box=(400, 310, 480, 40))
    assert res_720["clicked"] is True
    assert fake.clicks == [(640, 491)]

    # 1920x1080：按比例缩放至 (960, 736)（491 * 1.5 = 736.5，Python round 为 736）
    fake.clicks.clear()
    fake.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_1080 = ctrl.execute_match_flow(None, fake, {"step": "data_sync", "label": "数据同步确认"}, box=(600, 465, 720, 60))
    assert res_1080["clicked"] is True
    assert fake.clicks == [(960, 736)]

    # 人工暂停时不触发点击
    fake.clicks.clear()
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
    res_paused = ctrl.execute_match_flow(None, fake, {"step": "data_sync", "label": "数据同步确认"}, box=(600, 465, 720, 60))
    assert res_paused["clicked"] is False and res_paused["reason"] == "paused"
    assert fake.clicks == []

    # 校验 Stronghold_FlowDailySupply（「今日配给」弹窗确认）
    assert "Stronghold_FlowDailySupply" in next_nodes
    assert next_nodes.index("Stronghold_FlowDataSync") < next_nodes.index("Stronghold_FlowDailySupply")
    assert next_nodes.index("Stronghold_FlowDailySupply") < next_nodes.index("Stronghold_WaitRestPhase")
    supply_node = pipe["Stronghold_FlowDailySupply"]
    assert supply_node["recognition"] == "OCR"
    assert supply_node["expected"] == "^今日配给$"
    assert supply_node["custom_action_param"]["step"] == "daily_supply"

    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": False})
    fake.clicks.clear()
    fake.image = np.zeros((720, 1280, 3), dtype=np.uint8)
    res_sup_720 = ctrl.execute_match_flow(None, fake, {"step": "daily_supply", "label": "今日配给确认"}, box=(560, 120, 160, 40))
    assert res_sup_720["clicked"] is True
    assert fake.clicks == [(640, 640)]

    fake.clicks.clear()
    fake.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_sup_1080 = ctrl.execute_match_flow(None, fake, {"step": "daily_supply", "label": "今日配给确认"}, box=(840, 180, 240, 60))
    assert res_sup_1080["clicked"] is True
    assert fake.clicks == [(960, 960)]

    # 校验 Stronghold_FlowDailyCheckIn（每日签到关闭）、Stronghold_FlowArkNotice（活动公告关闭）与 Stronghold_FlowArknightsTerminal（主界面返回终端）
    assert "Stronghold_FlowDailyCheckIn" in next_nodes
    assert "Stronghold_FlowArkNotice" in next_nodes
    assert "Stronghold_FlowArknightsTerminal" in next_nodes
    assert next_nodes.index("Stronghold_FlowDailySupply") < next_nodes.index("Stronghold_FlowDailyCheckIn")
    assert next_nodes.index("Stronghold_FlowDailyCheckIn") < next_nodes.index("Stronghold_FlowArkNotice")
    assert next_nodes.index("Stronghold_FlowArkNotice") < next_nodes.index("Stronghold_FlowArknightsTerminal")
    assert next_nodes.index("Stronghold_FlowArknightsTerminal") < next_nodes.index("Stronghold_WaitRestPhase")
    assert pipe["Stronghold_FlowDailyCheckIn"]["custom_action_param"]["step"] == "daily_checkin"
    assert pipe["Stronghold_FlowArkNotice"]["custom_action_param"]["step"] == "ark_notice"
    assert pipe["Stronghold_FlowArknightsTerminal"]["custom_action_param"]["step"] == "ark_terminal"

    fake.clicks.clear()
    fake.image = np.zeros((720, 1280, 3), dtype=np.uint8)
    res_notice_720 = ctrl.execute_match_flow(None, fake, {"step": "ark_notice", "label": "关闭活动公告"}, box=(360, 95, 180, 45))
    assert res_notice_720["clicked"] is True
    assert fake.clicks == [(1200, 66)]

    fake.clicks.clear()
    fake.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_notice_1080 = ctrl.execute_match_flow(None, fake, {"step": "ark_notice", "label": "关闭活动公告"}, box=(540, 142, 270, 68))
    assert res_notice_1080["clicked"] is True
    assert fake.clicks == [(1800, 99)]

    fake.clicks.clear()
    fake.image = np.zeros((720, 1280, 3), dtype=np.uint8)
    res_chk_720 = ctrl.execute_match_flow(None, fake, {"step": "daily_checkin", "label": "关闭每日签到"}, box=(150, 80, 200, 40))
    assert res_chk_720["clicked"] is True
    assert fake.clicks == [(1215, 68)]

    fake.clicks.clear()
    fake.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_chk_1080 = ctrl.execute_match_flow(None, fake, {"step": "daily_checkin", "label": "关闭每日签到"}, box=(225, 120, 300, 60))
    assert res_chk_1080["clicked"] is True
    assert fake.clicks == [(1822, 102)]

    # ark_terminal 二次防误触护栏：含主界面按钮关键词才点击，不含则拦截
    from agent.vision import OcrBox

    fake.clicks.clear()
    fake.image = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctrl.vision._run_ocr = Mock(return_value=[OcrBox("干员", 900, 400, 80, 40)])
    res_term_ok = ctrl.execute_match_flow(object(), fake, {"step": "ark_terminal", "label": "返回终端"}, box=(910, 175, 100, 50))
    assert res_term_ok["clicked"] is True
    assert fake.clicks == [(960, 200)]

    fake.clicks.clear()
    ctrl.vision._run_ocr = Mock(return_value=[OcrBox("商店", 900, 400, 80, 40)])
    res_term_block = ctrl.execute_match_flow(object(), fake, {"step": "ark_terminal", "label": "返回终端"}, box=(910, 175, 100, 50))
    assert res_term_block["clicked"] is False and res_term_block["reason"] == "home_unconfirmed"
    assert fake.clicks == []

    # 校验 Stronghold_FlowEnterStrongholdEvent（终端页二次护栏点击卫戍协议）
    assert "Stronghold_FlowEnterStrongholdEvent" in next_nodes
    assert next_nodes.index("Stronghold_FlowArknightsTerminal") < next_nodes.index("Stronghold_FlowEnterStrongholdEvent")
    assert next_nodes.index("Stronghold_FlowEnterStrongholdEvent") < next_nodes.index("Stronghold_WaitRestPhase")
    assert pipe["Stronghold_FlowEnterStrongholdEvent"]["custom_action_param"]["step"] == "ark_enter_stronghold"

    fake.clicks.clear()
    ctrl.vision._run_ocr = Mock(return_value=[OcrBox("合成玉0/1800", 1020, 120, 160, 40)])
    res_ent_ok = ctrl.execute_match_flow(object(), fake, {"step": "ark_enter_stronghold", "label": "进入卫戍协议"}, box=(1030, 325, 140, 60))
    assert res_ent_ok["clicked"] is True
    assert fake.clicks == [(1100, 355)]

    fake.clicks.clear()
    ctrl.vision._run_ocr = Mock(return_value=[OcrBox("独立模拟", 1080, 631, 180, 70)])
    res_ent_block = ctrl.execute_match_flow(object(), fake, {"step": "ark_enter_stronghold", "label": "进入卫戍协议"}, box=(1030, 325, 140, 60))
    assert res_ent_block["clicked"] is False and res_ent_block["reason"] == "terminal_unconfirmed"
    assert fake.clicks == []


def test_arrivals_allows_empty_above_source_vacated_only_when_explicitly_permitted():
    from agent.vision import BoardScan

    corners = ((0, 0), (100, 0), (100, 100), (0, 100))
    cells = [(c, r) for c in range(3, 6) for r in range(0, 3)]
    base = {c: np.full((36, 36), 120, dtype=np.uint8) for c in cells}
    before_patches = {c: p.copy() for c, p in base.items()}
    after_patches = {c: p.copy() for c, p in base.items()}
    # (5,2) 高立绘及其上方空位角标 (5,1) 一起移至 (3,1) 及其上方 (3,0)
    for c in ((5, 2), (5, 1), (4, 1)):
        before_patches[c] = np.full((36, 36), 210, dtype=np.uint8)
    for c in ((3, 1), (3, 0), (4, 1)):
        after_patches[c] = np.full((36, 36), 210, dtype=np.uint8)
    before = BoardScan(corners, before_patches, {(5, 2): 0.9, (5, 1): 0.65, (4, 1): 0.9})
    after = BoardScan(corners, after_patches, {(3, 1): 0.9, (3, 0): 0.65, (4, 1): 0.9})

    # 未显式放行时仍拒绝
    assert before.arrivals(after, moving_from=(5, 2), guard_vacated=True) is None
    # 显式放行原格正上方空位 (5,1) 后放行
    assert before.arrivals(after, moving_from=(5, 2), guard_vacated=True, allow_vacated={(5, 1)}) == {(3, 0), (3, 1)}
    # 若另一名真实干员 (4,1) 也消失，即使放行 (5,1) 仍必须拒绝
    missing_patches = {c: p.copy() for c, p in after_patches.items()}
    missing_patches[(4, 1)] = np.full((36, 36), 120, dtype=np.uint8)
    missing = BoardScan(corners, missing_patches, {(3, 1): 0.9, (3, 0): 0.65})
    assert before.arrivals(missing, moving_from=(5, 2), guard_vacated=True, allow_vacated={(5, 1)}) is None


def test_tall_move_tolerates_source_badge_clear_other_tall_overlap_and_bench_summon_flicker(game):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    ctrl.board_unit_records = {(5, 2): "夏栎", (4, 1): "卡达"}
    ctrl.occupied_board_cells = {(5, 2), (4, 1)}
    ctrl.board_unit_meta = {
        (5, 2): {"name": "夏栎", "elite": False},
        (4, 1): {"name": "卡达", "elite": True},
    }
    ctrl.live_bench_summon_slots = {8: {"name": "全自动造型仪", "kind": "summon", "confidence": 1.0}}
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=4, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)

    # 移动前：夏栎(5,2)点亮(5,1)，卡达(4,1)点亮(4,0)
    prior = _board_image(ctrl, (5, 2), (5, 1), (4, 1), (4, 0))
    moved = _board_image(ctrl, (3, 1), (3, 0), (4, 1), (4, 0))
    fake.image = prior
    bench_seq = iter([[8, 9], [9], [8, 9], [9], [8, 9], [9], [9], [8, 9]])
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: next(bench_seq, [9])
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=4, remaining_deploy=0, raw_ready="准备就绪")
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("夏栎", "operator", 1.0, elite=0, panel_opened=True))

    def do_move(sc, sr, dc, dr, **kw):
        assert (sc, sr, dc, dr) == (5, 2, 3, 1)
        fake.image = moved

    actor.move_board_unit = Mock(side_effect=do_move)
    actual, _, _ = session.place(None, "夏栎", (3, 1), "down", source=(5, 2))
    assert actual == (3, 1)
    assert not ctrl.read_manual_control()["paused"]
    ctrl.inspect_point_via_detail.assert_called_once()

    # 若非召唤物整备槽异常新增（如误撤回出现 #7），仍必须暂停拦截
    fake.image = prior
    bad_seq = iter([[8, 9]])
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: next(bad_seq, [7, 8, 9])
    with pytest.raises(_AutoInputStopped):
        session.place(None, "夏栎", (3, 1), "down", source=(5, 2))
    assert ctrl.read_manual_control()["paused"]


def test_move_ignores_reappearing_already_known_occupied_cell(game):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    # 卡达已在 (4, 1) 落格记账，罗比菈塔准备从 (3, 2) 移至 (4, 3)
    ctrl.board_unit_records = {(4, 1): "卡达", (3, 2): "罗比菈塔"}
    ctrl.occupied_board_cells = {(4, 1), (3, 2)}
    ctrl.board_unit_meta = {
        (4, 1): {"name": "卡达", "elite": True},
        (3, 2): {"name": "罗比菈塔", "elite": False},
    }
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=4, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)

    # 拖动前帧因卡达落地动画余波暂漏 (4, 1)；拖动后 (4, 1) 与新落点 (4, 3) 同时可见
    prior = _board_image(ctrl, (3, 2))
    moved = _board_image(ctrl, (4, 1), (4, 3))
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=4, remaining_deploy=0, raw_ready="准备就绪")

    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))
    actual, _, _ = session.place(None, "罗比菈塔", (4, 3), "right", source=(3, 2))
    assert actual == (4, 3)
    assert not ctrl.read_manual_control()["paused"]

    # 若新增了不在账本中的未知空位 (2, 1) 与 (4, 3) 同增，仍必须暂停拦截
    fake.image = prior
    ambiguous = _board_image(ctrl, (2, 1), (4, 3))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", ambiguous))
    with pytest.raises(_AutoInputStopped):
        session.place(None, "罗比菈塔", (4, 3), "right", source=(3, 2))
    assert ctrl.read_manual_control()["paused"]


def test_move_one_row_down_with_tall_badge_residual_on_source_verifies_via_detail(game):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    ctrl.board_unit_records = {(5, 1): "夏栎"}
    ctrl.occupied_board_cells = {(5, 1)}
    ctrl.board_unit_meta = {(5, 1): {"name": "夏栎", "elite": False}}
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=4, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)

    # 下移一格 (5, 1) -> (5, 2)：落地后头顶角标仍点亮 (5, 1)，(5, 0) 消失，(5, 2) 新增
    prior = _board_image(ctrl, (5, 0), (5, 1))
    moved = _board_image(ctrl, (5, 1), (5, 2))
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=4, remaining_deploy=0, raw_ready="准备就绪")
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("夏栎", "operator", 1.0, elite=0, panel_opened=True))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))

    actual, _, _ = session.place(None, "夏栎", (5, 2), "left", source=(5, 1))
    assert actual == (5, 2)
    assert not ctrl.read_manual_control()["paused"]
    ctrl.inspect_point_via_detail.assert_called_once()

    # 若详情查名不符，必须暂停拦截
    fake.image = prior
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("空弦", "operator", 1.0, elite=0, panel_opened=True))
    with pytest.raises(_AutoInputStopped):
        session.place(None, "夏栎", (5, 2), "left", source=(5, 1))
    assert ctrl.read_manual_control()["paused"]


def test_shop_purchase_ignores_flickering_known_bench_summon_in_added_slots(game):
    ctrl, _, fake = game
    p, before, _, _ = _r3_purchase(game, name="拜松", slot=4)
    p.price = 0
    p.paid = False
    p.before_slots = {3, 4, 5, 7, 9}
    ctrl.live_bench_summon_slots = {8: {"name": "全自动造型仪", "kind": "summon", "confidence": 1.0}}
    after = np.full_like(before, 40)
    ctrl.vision.has_detail_panel = Mock(return_value=False)
    ctrl.vision.purchase_confirm_point = Mock(return_value=None)
    ctrl.vision.purchase_card_vacated = Mock(return_value=False)
    ctrl._purchase_debit = Mock(return_value=None)
    p._changed = Mock(return_value=True)

    # 1) 新增槽 {6, 8} 中 #8 为已知整备召唤物 -> 过滤后唯一确认新槽 #6
    p._slots = Mock(return_value={3, 4, 5, 6, 7, 8, 9})
    receipt = p._observe(after, 1)
    assert receipt.confirmed is True
    assert receipt.new_slot == 6

    # 2) 新增槽 {6, 7} 均非已知召唤物 -> 仍拒收未确认
    p.before_slots = {3, 4, 5, 9}
    p._slots = Mock(return_value={3, 4, 5, 6, 7, 9})
    receipt_bad = p._observe(after, 2)
    assert receipt_bad.confirmed is False
    assert receipt_bad.new_slot is None


def test_move_with_below_neighbor_keeping_source_lit_verifies_dest_and_empty_source(game):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    # 模拟卡达从 (2,1) 移至 (3,3)，正下方 (2,2) 站着霍尔海雅持续点亮 (2,1)
    ctrl.board_unit_records = {(2, 1): "卡达", (2, 2): "霍尔海雅"}
    ctrl.occupied_board_cells = {(2, 1), (2, 2)}
    ctrl.board_unit_meta = {
        (2, 1): {"name": "卡达", "elite": True},
        (2, 2): {"name": "霍尔海雅", "elite": False},
    }
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=9, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)

    prior = _board_image(ctrl, (2, 1), (2, 2))
    moved = _board_image(ctrl, (2, 1), (2, 2), (3, 3))
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [3, 5]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=9, remaining_deploy=0, raw_ready="准备就绪")
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))

    # Case A: 目标 (3,3) 查名为卡达且源格 (2,1) 详情为空 -> 放行
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading("卡达", "operator", 1.0, elite=1, panel_opened=True),
        DetailPanelReading(None, None, 0.0, panel_opened=False),
    ])
    actual, _, _ = session.place(None, "卡达", (3, 3), "down", source=(2, 1))
    assert actual == (3, 3)
    assert not ctrl.read_manual_control()["paused"]
    assert ctrl.inspect_point_via_detail.call_count == 2

    # Case B: 若源格 (2,1) 依然打开详情栏 -> 必须暂停拦截
    fake.image = prior
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading("卡达", "operator", 1.0, elite=1, panel_opened=True),
        DetailPanelReading("卡达", "operator", 1.0, elite=1, panel_opened=True),
    ])
    with pytest.raises(_AutoInputStopped):
        session.place(None, "卡达", (3, 3), "down", source=(2, 1))
    assert ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("case", [
    "three_portraits", "two_terrain", "three_terrain", "unseen_neighbours", "wrong_identity", "lost_piece",
])
def test_tall_move_r13_stationary_portraits_require_visible_neighbours_and_verified_target(game, case):
    """雪原冰面 R13，异客横移，华法琳、卡涅利安和佩佩的立绘同时点亮上方格。"""
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m11"
    brain.set_map(ctrl.match_map_id)
    src, dst = (1, 2), (0, 2)
    ctrl.board_unit_records = {
        src: "异客", (1, 1): "华法琳", (2, 0): "纯烬艾雅法拉", (2, 1): "艾雅法拉",
        (2, 3): "隐德来希", (3, 1): "卡涅利安", (3, 2): "塔露拉", (4, 1): "佩佩",
    }
    ctrl.occupied_board_cells = set(ctrl.board_unit_records)
    ctrl.board_unit_meta = {src: {"name": "异客", "elite": True}}
    fixed = ctrl.occupied_board_cells - {src}
    if case == "unseen_neighbours":
        fixed -= {(1, 1), (3, 1), (4, 1)}
    fixed |= {(1, 0), (3, 0), (4, 0)}
    if case in ("two_terrain", "three_terrain"):
        fixed |= {(4, 2), (4, 3)}
    if case == "three_terrain":
        fixed.add((0, 3))
    prior = _board_image(ctrl, src, *fixed)
    moved = _board_image(ctrl, dst, (0, 1), *fixed)
    final = _board_image(ctrl, dst, (0, 1), *(fixed - {(4, 1)})) if case == "lost_piece" else moved
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    state = screen(round_num=13, remaining_deploy=0, raw_ready="准备就绪")
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, state, 1.0, set(), lambda st: st.is_rest_phase)
    fake.image = prior
    frames = iter([prior, moved, final])
    session.frame = Mock(side_effect=lambda: next(frames, final))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))
    session.scan = Mock(side_effect=lambda **kw: (setattr(session, "last_scan_frame", moved) or (True, [1, 6])))
    ctrl.vision.detect_occupied_bench_slots.return_value = [1, 6]
    ctrl.vision.read_state = lambda *a, **kw: state
    read_name = "艾雅法拉" if case == "wrong_identity" else "异客"
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        read_name, "operator", 1.0, elite=1, panel_opened=True,
    ))

    if case in ("three_portraits", "two_terrain"):
        actual, _, _ = session.place(None, "异客", dst, "right", source=src)
        assert actual == dst
        assert not ctrl.read_manual_control()["paused"]
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(None, "异客", dst, "right", source=src)
        assert ctrl.read_manual_control()["paused"]
    actor.move_board_unit.assert_called_once()
    if case in ("unseen_neighbours", "three_terrain"):
        ctrl.inspect_point_via_detail.assert_not_called()
    else:
        ctrl.inspect_point_via_detail.assert_called_once()


def test_tall_move_ignores_transient_attempt0_conflict_and_static_mire_noise(game):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    ctrl.board_unit_records = {(2, 3): "夏栎", (4, 2): "隐德来希", (3, 3): "卡达"}
    ctrl.occupied_board_cells = {(2, 3), (4, 2), (3, 3)}
    ctrl.board_unit_meta = {
        (2, 3): {"name": "夏栎", "elite": True},
        (4, 2): {"name": "隐德来希", "elite": False},
        (3, 3): {"name": "卡达", "elite": True},
    }
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=9, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)

    # 移动前存在静态噪点格 (4,0)（沼泽）
    prior = _board_image(ctrl, (2, 3), (4, 2), (3, 3), (4, 0))
    # attempt==0 时 (4,1) 瞬态闪入；随后两帧稳定为 (3,2)+(3,1) 与静态噪点 (4,0)
    flash = _board_image(ctrl, (3, 2), (3, 1), (4, 2), (3, 3), (4, 0), (4, 1))
    stable = _board_image(ctrl, (3, 2), (3, 1), (4, 2), (3, 3), (4, 0))
    lost = _board_image(ctrl, (3, 2), (3, 1), (3, 3), (4, 0))

    ctrl.vision.detect_occupied_bench_slots.return_value = [3, 5]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=9, remaining_deploy=0, raw_ready="准备就绪")

    # Case A: 首帧瞬态冲突收敛后 + 静态沼泽噪点 -> 经详情确认放行
    frames = iter([prior, stable, stable, stable])
    fake.image = prior
    session.frame = Mock(side_effect=lambda: next(frames, stable))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", flash))
    session.scan = Mock(side_effect=lambda **kw: (setattr(session, "last_scan_frame", flash) or (True, [3, 5])))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("夏栎", "operator", 1.0, elite=1, panel_opened=True))
    actual, _, _ = session.place(None, "夏栎", (3, 2), "down", source=(2, 3))
    assert actual == (3, 2)
    assert not ctrl.read_manual_control()["paused"]

    # Case B: 查名后终帧若丢失其他已知干员 (4,2) -> 依然必须暂停拦截
    frames_bad = iter([prior, stable, lost])
    session.frame = Mock(side_effect=lambda: next(frames_bad, lost))
    session.scan = Mock(side_effect=lambda **kw: (setattr(session, "last_scan_frame", stable) or (True, [3, 5])))
    with pytest.raises(_AutoInputStopped):
        session.place(None, "夏栎", (3, 2), "down", source=(2, 3))
    assert ctrl.read_manual_control()["paused"]


def test_tall_move_allows_hidden_boss_question_round_without_numeric_round(game):
    from agent.main import _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m06"
    brain.set_map(ctrl.match_map_id)
    ctrl.board_unit_records = {(0, 3): "迷迭香", (2, 2): "逻各斯"}
    ctrl.occupied_board_cells = {(0, 3), (2, 2)}
    ctrl.board_unit_meta = {
        (0, 3): {"name": "迷迭香", "elite": False},
        (2, 2): {"name": "逻各斯", "elite": False},
    }
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    boss_st = screen(round_num=None, is_question_round=True, remaining_deploy=0, raw_ready="准备就绪")
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, boss_st, 1.0, set(), lambda st: st.is_rest_phase)

    prior = _board_image(ctrl, (0, 3), (2, 2), (2, 1))
    moved = _board_image(ctrl, (4, 1), (4, 0), (2, 2), (2, 1))
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [6, 8]
    ctrl.vision.read_state = lambda ctx, frame, **kw: boss_st
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("迷迭香", "operator", 1.0, elite=0, panel_opened=True))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved))

    actual, _, _ = session.place(None, "迷迭香", (4, 1), "down", source=(0, 3))
    assert actual == (4, 1)
    assert not ctrl.read_manual_control()["paused"]


def test_alphaark_max_actions_raises_28_to_96_and_preserves_explicit_limit(game, monkeypatch):
    """#7 P0-3：AlphaArk 在 max_actions_per_round 缺失或为 28 时抬升至 96，显式传小值如 5 保持生效。"""
    from agent.alphaark_live import AlphaArkTurn, Step

    ctrl, _, fake = game
    fake_alpha_br = Mock(
        active_engine_name="AlphaArk",
        is_alphaark=True,
        model_only=False,
        avoid_covenants=set(),
        _override_locked_fields=set(),
        _override_round=None,
        _override_ocr_round=None,
    )
    fake_alpha_br.env = Mock(
        round_num=14,
        deploy_cap=6,
        hp=25,
        max_hp=25,
        layers={},
        strategy_id="band_bonus",
        catalog=Mock(maps={"m06": Mock(tiles={})}, cov_index={}),
    )
    ctrl._get_brain = Mock(return_value=fake_alpha_br)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=14, money=10, remaining_deploy=0))
    ctrl._verify_turn_money = Mock(return_value=10)
    ctrl._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    # 1) 传入 legacy 值 28 -> 抬升至 96，跑 32 步正常结束不中断
    calls_28 = {"n": 0}

    def step_32(self, *a, **kw):
        calls_28["n"] += 1
        if calls_28["n"] >= 32:
            self.ended = True
        return Step(money=10)

    monkeypatch.setattr(AlphaArkTurn, "step", step_32)
    ctrl.execute_rest_turn(
        None,
        fake,
        {"brain": "onnx", "model_path": "alphaark", "map_id": "m06", "auto_ready": False, "max_actions_per_round": 28},
    )
    assert calls_28["n"] == 32
    assert not ctrl.read_manual_control()["paused"]

    # 2) 显式传入小值 5 -> 严格在第 5 步停止并触发安全暂停
    calls_5 = {"n": 0}

    def step_never_end(self, *a, **kw):
        calls_5["n"] += 1
        return Step(money=10)

    monkeypatch.setattr(AlphaArkTurn, "step", step_never_end)
    res_5 = ctrl.execute_rest_turn(
        None,
        fake,
        {"brain": "onnx", "model_path": "alphaark", "map_id": "m06", "auto_ready": False, "max_actions_per_round": 5},
    )
    assert calls_5["n"] == 5
    assert ctrl.read_manual_control()["paused"]
    assert "尚未给出结束指令" in res_5.get("reason", "")


def test_model_only_duplicate_normal_bench_sell_and_operator_receipt_full(game, monkeypatch):
    """#7 P1-1：ONNX model_only 同名同阶无差异副本确定性卖最左槽，混入 None/装备不等仍拒卖；干员 receipt.full 同步 st.hand_full。"""
    from agent.decision import MODEL
    from agent.main import _PurchaseReceipt, _ShopPurchase
    from agent.onnx_brain import ACT_END_BALANCED
    from env import UnitInst

    ctrl, _, fake = game
    # 构造带真实 env 的 model_only 伪大脑
    real_brain = ctrl._get_brain("rule", "rule:auto")
    real_brain.brain_mode = "onnx"
    real_brain.model_only = True
    real_brain.session = object()
    real_brain.begin_rest_turn(7)
    real_brain.env.bench = [UnitInst(real_brain.env.catalog.operators["慕斯"], elite=False)]
    ctrl._get_brain = Mock(return_value=real_brain)
    ctrl._verify_turn_money = Mock(return_value=4)
    ctrl._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    # 1) 两张相同普通慕斯（slot 9 与 slot 7，elite=False，装备均为空）-> 确定性售出最左槽 #7
    ctrl.live_bench_slots = [(9, "慕斯"), (7, "慕斯")]
    ctrl.live_bench_meta = {
        9: {"name": "慕斯", "elite": False, "equips": []},
        7: {"name": "慕斯", "elite": False, "equips": []},
    }
    ctrl.vision.detect_occupied_bench_slots.return_value = [7, 9]
    ctrl.vision.read_state = Mock(return_value=screen(round_num=7, money=4, remaining_deploy=0, shop_cards={}))
    actions_seq = iter([(ACT_SELL_START, 0.5), (ACT_END_BALANCED, 0.2)])
    real_brain.predict_live_action = Mock(side_effect=lambda blocked=None: next(actions_seq, (ACT_END_BALANCED, 0.2)))
    real_brain.apply_shadow_action = Mock()
    sold_slots: list[int] = []
    monkeypatch.setattr(NativeMaaActions, "sell_bench_unit", lambda self, s, **kw: sold_slots.append(s))

    ctrl.execute_rest_turn(
        None,
        fake,
        {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL, "auto_ready": False, "max_actions_per_round": 4},
    )
    assert sold_slots == [7]
    assert not ctrl.read_manual_control()["paused"]

    # 2) 两张慕斯装备不等（一个带装备、一个空装备）或均为 elite=None -> 拒绝猜测卖牌
    for bad_meta in (
        {
            9: {"name": "慕斯", "elite": False, "equips": ["不屈弹射器"]},
            7: {"name": "慕斯", "elite": False, "equips": []},
        },
        {
            9: {"name": "慕斯", "elite": None, "equips": []},
            7: {"name": "慕斯", "elite": None, "equips": []},
        },
    ):
        ctrl.live_bench_slots = [(9, "慕斯"), (7, "慕斯")]
        ctrl.live_bench_meta = bad_meta
        sold_slots.clear()
        seen_blocked: list[set[int]] = []

        def _pred_bad(blocked=None):
            seen_blocked.append(set(blocked or ()))
            if ACT_SELL_START in (blocked or ()):
                return ACT_END_BALANCED, 0.1
            return ACT_SELL_START, 0.5

        real_brain.predict_live_action = Mock(side_effect=_pred_bad)
        ctrl.execute_rest_turn(
            None,
            fake,
            {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL, "auto_ready": False, "max_actions_per_round": 4},
        )
        assert sold_slots == []
        assert any(ACT_SELL_START in b for b in seen_blocked)

    # 3) model_only 买干员遇到 receipt.full -> 必须同步置 st.hand_full = True
    st_buy = screen(
        round_num=8,
        money=6,
        hand_full=False,
        shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", price=2)},
    )
    ctrl.vision.read_state = Mock(return_value=st_buy)
    seq_buy = iter([(ACT_BUY_START, 0.9), (ACT_END_BALANCED, 0.1)])
    real_brain.predict_live_action = Mock(side_effect=lambda blocked=None: next(seq_buy, (ACT_END_BALANCED, 0.1)))
    monkeypatch.setattr(_ShopPurchase, "run", lambda self: _PurchaseReceipt(False, False, None, set(), True, full=True))
    ctrl.execute_rest_turn(
        None,
        fake,
        {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL, "auto_ready": False, "max_actions_per_round": 4},
    )
    assert st_buy.hand_full is True


def test_equip_replace_dismissed_none_observed_skips_after_stable_check_and_logs_confirmed_only(game, monkeypatch, capsys):
    """#7 P1-3 & P2-2：满装关窗后 _checked_equip_drag 返回 None 时补验稳定帧未消耗即按满装跳过不硬停；[实机穿装] 仅记确认成功项。"""
    from agent.decision import MODEL
    from agent.onnx_brain import ACT_END_BALANCED
    from env import EquipInst, UnitInst

    ctrl, _, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "auto_equip": True})
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.brain_mode = "onnx"
    brain.model_only = True
    brain.session = object()
    brain.begin_rest_turn(11)
    specs = [s for s in brain.env.catalog.operators.values() if not s.is_healer and s.n_atk > 0]
    specs.sort(key=lambda s: (s.n_atk / s.n_interval, s.n_atk), reverse=True)
    top_dps, second_dps = specs[0], specs[1]

    ctrl.board_unit_records = {(2, 1): top_dps.name, (1, 2): second_dps.name}
    ctrl.occupied_board_cells = {(2, 1), (1, 2)}
    ctrl.board_unit_meta = {
        (2, 1): {"name": top_dps.name, "elite": False, "equips": ["电流维式重锤"]},
        (1, 2): {"name": second_dps.name, "elite": False, "equips": []},
    }
    ctrl._inspected_equip_cache = {0: DetailPanelReading("不屈弹射器", "equipment", 1.0, panel_opened=True)}
    ctrl._equip_inspect_status = {0: "confirmed"}
    brain.env.board = [UnitInst(top_dps, elite=False), UnitInst(second_dps, elite=False)]
    brain.env.equip_bag = [EquipInst(spec=brain.env.catalog.equipments["不屈弹射器"], elite=False)]
    ctrl._get_brain = Mock(return_value=brain)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=11, money=0, remaining_deploy=0, shop_cards={}))
    ctrl.vision.read_equip_replace_cancel = Mock(return_value=None)
    ctrl._verify_turn_money = Mock(return_value=0)
    ctrl._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    seq_act = iter([(ACT_EQUIP_DPS, 0.8), (ACT_EQUIP_DPS, 0.7), (ACT_END_BALANCED, 0.1)])
    brain.predict_live_action = Mock(side_effect=lambda blocked=None: next(seq_act, (ACT_END_BALANCED, 0.1)))
    brain.apply_shadow_action = Mock()

    drag_targets: list[tuple[int, int]] = []

    def fake_drag(context, controller, actor, slot, target, slots, **kw):
        drag_targets.append(target)
        if target == (2, 1):
            ctrl._last_equip_replace_dismissed = True
            return None  # 模拟 R11 关窗后帧抖动返回 None
        ctrl._last_equip_replace_dismissed = False
        return fake.image, []

    monkeypatch.setattr(ctrl, "_checked_equip_drag", fake_drag)
    monkeypatch.setattr(ctrl, "_scan_equip_slots_safe", lambda *a, **kw: [0] if len(drag_targets) < 2 else [])

    ctrl.execute_rest_turn(
        object(),
        fake,
        {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL, "auto_ready": False, "max_actions_per_round": 6},
    )
    out = capsys.readouterr().out
    assert drag_targets == [(2, 1), (1, 2)]
    assert (2, 1) in ctrl._confirmed_full_equip_cells
    assert not ctrl.read_manual_control()["paused"]
    # 尝试穿装共 2 次，但 [实机穿装] 仅记录真正确认消耗的第 2 次 (1, 2)，不虚计满装拒收的 (2, 1)
    assert out.count("[尝试穿装]") == 2
    assert out.count("[实机穿装]") == 1
    assert f"[实机穿装] 不屈弹射器 -> 棋盘(1, 2) ({second_dps.name})" in out


def test_low_contrast_ice_source_reposition_and_bounce_diagnostic_log(game, capsys):
    """#7 P1-4：低对比/冰面源格支持详情复核换位；换位弹回返回 None 前打印分差与 overlay/exp 诊断日志。"""
    from agent.main import _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m11"
    brain.set_map("m11")
    ctrl.board_unit_records = {(3, 3): "摆渡人", (3, 1): "承曦格雷伊"}
    ctrl.occupied_board_cells = {(3, 3), (3, 1)}
    ctrl.board_unit_meta = {
        (3, 3): {"name": "摆渡人", "elite": False},
        (3, 1): {"name": "承曦格雷伊", "elite": False},
    }
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(round_num=8, remaining_deploy=0), 1.0, set(), lambda st: st.is_rest_phase)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(round_num=8, remaining_deploy=0, raw_ready="准备就绪")

    # 1) 冰面源格 (3,3) 不在 before.scores（低对比未检出），但在 patches 且在 board_unit_records -> 详情确认后允许换位至 (2,3)
    prior_ice = _board_image(ctrl, (3, 1))
    moved_ice = _board_image(ctrl, (3, 1), (2, 3))
    fake.image = prior_ice
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("摆渡人", "operator", 1.0, elite=0, panel_opened=True))
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", moved_ice))

    actual, _, _ = session.place(None, "摆渡人", (2, 3), "right", source=(3, 3))
    assert actual == (2, 3)
    assert ctrl.inspect_point_via_detail.call_count == 1
    assert "[低对比源格确认]" in capsys.readouterr().out

    # 2) 换位弹回（源格仍在且 arrivals 为空）-> 返回 None 并打印 [换位未确认诊断]
    prior_bounce = _board_image(ctrl, (3, 1))
    fake.image = prior_bounce
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: None)
    landed_b, _, _ = session.place(None, "承曦格雷伊", (2, 1), "right", source=(3, 1))
    out_b = capsys.readouterr().out
    assert landed_b is None
    assert "[换位未确认诊断]" in out_b
    assert "src_score=" in out_b and "dst_score=" in out_b and "overlay=" in out_b and "exp=" in out_b


@pytest.mark.parametrize("auto_ready", [True, False])
def test_alphaark_same_exc_auto_reconcile_stops_after_two_heals_even_across_force_continue(game, monkeypatch, auto_ready):
    """#7 P1-4：同回合内连续 2 次对账后仍触发完全相同的 str(exc) 立即止损，跨 force_continue 重入也不再空跑 3+3=6 次。"""
    from agent.alphaark_live import AlphaArkTurn
    from agent.alphaark_runtime import AlphaArkError

    ctrl, _, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True, "force_continue": True})
    fake_alpha_br = Mock(
        active_engine_name="AlphaArk",
        is_alphaark=True,
        model_only=False,
        avoid_covenants=set(),
        _override_locked_fields=set(),
        _override_round=None,
        _override_ocr_round=None,
    )
    fake_alpha_br.env = Mock(
        round_num=9,
        deploy_cap=6,
        hp=25,
        max_hp=25,
        layers={},
        strategy_id="band_bonus",
        catalog=Mock(maps={"m11": Mock(tiles={})}, cov_index={}),
    )
    ctrl._get_brain = Mock(return_value=fake_alpha_br)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=9, money=5, remaining_deploy=0))
    ctrl._verify_turn_money = Mock(return_value=5)
    ctrl._recover_missing_roster = Mock(return_value=False)
    ctrl._self_heal_alphaark_state = Mock(return_value=True)
    ctrl._clear_screen_overlays_for_force_continue = Mock(return_value=[])
    ctrl._force_submit_ready_continue = Mock(return_value={"clicked": True, "force_continued": True})
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())
    monkeypatch.setattr(AlphaArkTurn, "step", Mock(side_effect=AlphaArkError("场上 [3, 3] 无法确认占用")))

    # 第 1 次进入 R9：同错最多自动对账 2 次即止损，触发 force_continue 第 1 次清遮罩重试
    res1 = ctrl.execute_rest_turn(
        None,
        fake,
        {"brain": "onnx", "model_path": "alphaark", "map_id": "m11", "auto_ready": auto_ready},
    )
    assert not res1["clicked"]
    assert bool(res1.get("force_continued")) is auto_ready
    assert ctrl._self_heal_alphaark_state.call_count == 2

    # 第 2 次重入同一 R9 仍遇完全相同异常 -> 0 次额外对账（总计仍为 2 次，而非 3+3=6 次），直接进强推就绪
    res2 = ctrl.execute_rest_turn(
        None,
        fake,
        {"brain": "onnx", "model_path": "alphaark", "map_id": "m11", "auto_ready": auto_ready},
    )
    assert res2.get("clicked") is auto_ready
    assert ctrl._self_heal_alphaark_state.call_count == 2
    if auto_ready:
        ctrl._force_submit_ready_continue.assert_called_once()
    else:
        ctrl._force_submit_ready_continue.assert_not_called()
        ctrl._clear_screen_overlays_for_force_continue.assert_not_called()


def test_question_round_log_eliminates_rnone_and_pending_merge_skips_early_merge(game, monkeypatch, capsys):
    """#7 P2-1 & P2-3：单问号 `?` 终局日志不打印 RNone 且推进 _last_turn_round=15；三连待核期抽到同名卡跳过提前合并。"""
    ctrl, brain, fake = game
    ctrl._last_turn_round = 14
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    st_q = screen(round_num=None, is_question_round=True, money=3, remaining_deploy=0, shop_cards={})
    ctrl.vision.read_state = Mock(return_value=st_q)
    ctrl._verify_turn_money = Mock(return_value=3)
    ctrl._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    out_q = capsys.readouterr().out
    assert ctrl._last_turn_round == 15
    assert "RNone" not in out_q
    assert "R?" in out_q

    # P2-3：三连待核期晋升选卡再次抽到同名干员 -> 跳过提前合并（不抛副本数量冲突），仍可正常以 keeper=survivor 回核
    ctrl.board_unit_records = {(1, 1): "折桠", (2, 1): "折桠"}
    ctrl.occupied_board_cells = {(1, 1), (2, 1)}
    ctrl.board_unit_meta = {
        (1, 1): {"name": "折桠", "elite": False, "equips": []},
        (2, 1): {"name": "折桠", "elite": False, "equips": []},
    }
    assert ctrl._reconcile_operator_merge_on_buy("折桠", defer_board=True) is True
    assert "折桠" in ctrl._pending_board_merges
    # 待核期再次买入同名干员：返回 False 且不触发暂停
    assert ctrl._reconcile_operator_merge_on_buy("折桠", defer_board=True) is False
    assert not ctrl.read_manual_control()["paused"]
    # 新副本先登记在整备槽 #9，随后普通商店以 keeper=(1,1) 回核应仅合并场上两格并保留整备 #9
    ctrl.live_bench_slots = [(9, "折桠")]
    ctrl.live_bench_meta = {9: {"name": "折桠", "elite": False, "equips": []}}
    assert ctrl._reconcile_operator_merge_on_buy("折桠", keeper=(1, 1)) is True
    assert ctrl.board_unit_records == {(1, 1): "折桠"}
    assert ctrl.board_unit_meta[(1, 1)]["elite"] is True
    assert ctrl.live_bench_slots == [(9, "折桠")]


@pytest.mark.parametrize("level,allowed", [("规程等级20", True), ("极速模拟", False), ("", False)])
def test_start_split_button_still_requires_selected_solo_level(game, level, allowed):
    ctrl, _, device = game
    ctrl.vision._custom_ocr_fn = lambda *_: [
        OcrBox("模拟", 1170, 652, 60, 30), OcrBox("开始", 1104, 650, 60, 30),
        OcrBox(level, 20, 660, 110, 30),
    ]
    result = ctrl.execute_match_flow(None, device, {"step": "start_sim"})
    assert result["clicked"] is allowed
    assert device.clicks == ([(1167, 666)] if allowed else [])


@pytest.mark.parametrize("retry,problem", [
    (False, "ad"), (True, "ad"), (True, "empty_retry"), (True, "empty_final"),
    (False, "resize"), (False, "outside"), (True, "ambiguous"),
])
def test_confirm_info_does_not_click_stale_box_after_scan(game, retry, problem):
    ctrl, _, device = game
    ctrl.detect_and_store_bans = Mock(return_value=(not retry, set(), set()))
    initial = device.image
    final = np.full_like(initial, 92)
    frames = [initial]
    if retry:
        frames.append(None if problem == "empty_retry" else initial)
    frames.append({"empty_final": None, "resize": final[:540]}.get(problem, final))
    device.on_screencap = lambda dev: setattr(dev, "image", frames.pop(0))
    button = OcrBox("准备就绪", 1010, 642, 145, 30)
    def ocr(img, roi):
        if img is initial:
            return [button]
        if problem == "outside":
            return [OcrBox("准备就绪", 1010, 70, 145, 30)]
        if problem == "ambiguous":
            return [button, button]
        return [OcrBox("立即下载", 1010, 642, 145, 30)]
    ctrl.vision._custom_ocr_fn = ocr
    res = ctrl.execute_match_flow(None, device, {"step": "confirm_info"}, box=(1002, 631, 165, 52))
    assert not res["clicked"] and not device.clicks
    assert all(call.args[1] is not None for call in ctrl.detect_and_store_bans.call_args_list)


@pytest.mark.parametrize("method", ["ocr", "split", "template"])
def test_confirm_info_uses_only_new_button_and_works_without_bans(game, method):
    from types import SimpleNamespace
    ctrl, _, device = game
    ctrl.detect_and_store_bans = Mock(return_value=(False, set(), set()))
    context = None
    if method == "template":
        context = Mock()
        context.run_recognition.side_effect = [
            SimpleNamespace(hit=False, box=None),
            SimpleNamespace(hit=True, box=SimpleNamespace(x=1000, y=640, w=140, h=36)),
        ]
    else:
        ctrl.vision._custom_ocr_fn = lambda *_: (
            [OcrBox("准备", 1000, 640, 65, 36), OcrBox("就绪", 1075, 640, 65, 36)]
            if method == "split" else [OcrBox("准备就绪", 1000, 640, 140, 36)]
        )
    result = ctrl.execute_match_flow(context, device, {"step": "confirm_info"}, box=(1, 2, 3, 4))
    assert result["clicked"] and device.clicks == [(1070, 658)]
    assert ctrl.detect_and_store_bans.call_count == 2


@pytest.fixture
def force_recovery(game, monkeypatch):
    ctrl, brain, device = game
    ctrl._unattended = True
    ctrl._last_observed_ocr_round = 11
    ctrl._active_brain = brain
    ctrl._write_manual_control({**ctrl.read_manual_control(), "force_continue": True})
    ctrl.vision.read_equip_replace_cancel = Mock(return_value=None)
    ctrl.vision.read_facing_cancel = Mock(return_value=None)
    ctrl.vision.has_detail_panel = Mock(return_value=False)
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=11, raw_ready="准备就绪"))
    ctrl.read_live_state = Mock(side_effect=AssertionError("恢复不能依赖抓包投影"))
    ctrl._submit_ready = Mock()
    monkeypatch.setattr("agent.main.time.sleep", lambda *_: None)
    return ctrl, brain, device


@pytest.mark.parametrize("case", [
    "blank", "ad", "detail_ad", "unknown", "round_change", "no_button", "wait", "already_ready",
    "battle", "promo", "sell", "empty_board", "disabled", "before_ready", "manual", "pending", "pause_late",
])
def test_force_recovery_rejects_unsafe_or_stale_ready(force_recovery, case):
    ctrl, brain, device = force_recovery
    values = {
        "ad": dict(is_rest_phase=False), "detail_ad": dict(is_rest_phase=False),
        "unknown": dict(round_num=None), "no_button": dict(raw_ready=""),
        "wait": dict(raw_ready="等待就绪"), "already_ready": dict(is_ready=True),
        "battle": dict(is_battle=True), "promo": dict(in_promo_pick=True),
        "empty_board": dict(remaining_deploy=brain.env.deploy_cap, money=7),
    }
    ctrl.vision.read_state.return_value = screen(**{
        "round_num": 11, "raw_ready": "准备就绪", **values.get(case, {}),
    })
    if case == "detail_ad":
        ctrl.vision.has_detail_panel.return_value = True
    elif case == "blank":
        frames = iter([device.image, None])
        device.on_screencap = lambda d: setattr(d, "image", next(frames))
    elif case == "round_change":
        ctrl.vision.read_state.side_effect = [
            screen(round_num=r, raw_ready="准备就绪") for r in (11, 12)
        ]
    elif case == "sell":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    elif case in ("manual", "before_ready", "pending"):
        flags = {"paused": case == "manual", "pause_before_ready": case == "before_ready",
                 "pending_commands": [{"cmd": "click_ready"}] if case == "pending" else []}
        ctrl._write_manual_control({**ctrl.read_manual_control(), **flags})
    elif case == "pause_late":
        def read_state(*a, **kw):
            if ctrl.vision.read_state.call_count == 2:
                ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
            return screen(round_num=11, raw_ready="准备就绪")
        ctrl.vision.read_state.side_effect = read_state
    result = ctrl._force_submit_ready_continue(None, device, {**CFG, "auto_ready": case != "disabled"})
    assert not result["clicked"] and not device.clicks
    ctrl._submit_ready.assert_not_called()
    assert ctrl._finish_only_round is None
    assert ctrl.read_manual_control()["paused"] is (case in ("manual", "pause_late"))


@pytest.mark.parametrize("question", [True, False])
def test_force_recovery_needs_two_visual_frames_and_resets_after_match(force_recovery, question):
    ctrl, _, device = force_recovery
    if question:
        ctrl._last_observed_question_only = True
        ctrl.vision.read_state.return_value = screen(
            round_num=None, is_question_round=True, raw_ready="准备就绪",
        )
    expected = "?" if question else 11
    ctrl._force_continue_round, ctrl._force_continue_hits = expected, 1
    result = ctrl._handle_force_continue_turn_error(None, device, CFG, engine="AlphaArk", reason="重试")
    assert result["clicked"] and ctrl.vision.read_state.call_count == 2
    ctrl._submit_ready.assert_called_once()
    assert ctrl._submit_ready.call_args.args[-1] == expected
    ctrl.reset_match_state()
    assert ctrl._force_continue_hits == 0 and ctrl._force_continue_round is None


def _live_roster_purchase(game, *, full=False, locked=False):
    from agent.main import _PurchaseReceipt, _ShopPurchase
    from env import UnitInst
    ctrl, brain, device = game
    offer = ShopSlotReading(slot=0, name="银灰", kind="operator", bought=False, price=4)
    st = screen(round_num=11, level=4, money=12, remaining_deploy=0, shop_cards={0: offer})
    brain.begin_rest_turn(11)
    brain.sync_live_state(st)
    env = brain.env
    members = ["伊桑", "慕斯", "截云", "地灵", "角峰", "拜松", "真理", "幽灵鲨"]
    members = members[:env.deploy_cap] if full else members[:1]
    env.board = [UnitInst(env.catalog.operators[name], elite=False) for name in members]
    env.bench = []
    st.remaining_deploy = env.deploy_cap - len(members)
    ctrl.board_unit_records = {(idx % 4 + 1, idx // 4 + 2): name for idx, name in enumerate(members)}
    ctrl.occupied_board_cells = set(ctrl.board_unit_records)
    original = list(env.board)
    if locked:
        brain._override_locked_fields.add("bench")
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    tx = _ShopPurchase(ctrl, object(), actor, device.post_screencap, st, offer, device.image, 4, set(), None)
    receipt = _PurchaseReceipt(confirmed=True, debit=True, new_slot=7, occupied=frozenset({7}))
    tx.commit(receipt, brain)
    assert tx.committed and ctrl.live_bench_slots == [(7, "银灰")]
    with pytest.raises(RuntimeError):
        tx.commit(receipt, brain)
    return original


@pytest.mark.parametrize("full", [True, False])
def test_live_purchase_keeps_confirmed_operators_on_board(game, full):
    ctrl, brain, device = game
    original = _live_roster_purchase(game, full=full)
    assert {id(u) for u in brain.env.board} == {id(u) for u in original}
    assert [u.spec.name for u in brain.env.bench] == ["银灰"]
    assert brain.env.shop[0].bought
    assert not device.swipes and not device.clicks


@pytest.mark.parametrize("block", ["board", "bench", "pending", "incomplete", "uncertain", "overflow"])
def test_realign_live_shop_never_rebuilds_partial_or_locked_rosters(game, block):
    from env import UnitInst, BENCH_CAPACITY
    ctrl, brain, _ = game
    env = brain.env
    env.board = [UnitInst(env.catalog.operators["银灰"], elite=False)]
    env.bench = [UnitInst(env.catalog.operators["伊桑"], elite=False)]
    ctrl.board_unit_records = {(1, 2): "伊桑"}
    if block in ("board", "bench"):
        brain._override_locked_fields.add(block)
    elif block == "pending":
        ctrl._pending_board_merges["伊桑"] = ((1, 2), (2, 2))
    elif block == "incomplete":
        ctrl.occupied_board_cells = {(1, 2), (2, 2)}
    elif block == "uncertain":
        ctrl.board_unit_meta[(1, 2)] = {"name": "伊桑", "uncertain": True}
    elif block == "overflow":
        env.board.append(UnitInst(env.catalog.operators["地灵"], elite=False))
        env.bench.extend(UnitInst(env.catalog.operators["角峰"], elite=False) for _ in range(BENCH_CAPACITY - 1))
    before = (list(env.board), list(env.bench))
    assert not ctrl._realign_live_shop_roster(brain, screen(remaining_deploy=None))
    assert (env.board, env.bench) == before


def test_live_shop_realign_preserves_both_elite_and_ordinary_copy(game):
    from env import UnitInst
    ctrl, brain, _ = game
    op = brain.env.catalog.operators["慕斯"]
    normal, elite = UnitInst(op, elite=False), UnitInst(op, elite=True)
    brain.env.board, brain.env.bench = [normal], [elite]
    ctrl.board_unit_records = {(2, 1): "慕斯"}
    ctrl.board_unit_meta[(2, 1)] = {"name": "慕斯", "elite": True}
    assert ctrl._realign_live_shop_roster(brain, screen(remaining_deploy=None))
    assert brain.env.board[0] is elite and elite.elite
    assert brain.env.bench[0] is normal and not normal.elite


def test_reconcile_does_not_mask_touch_failure(game):
    from agent.actions import InputChannelError
    from agent.geometry import PixelPoint

    ctrl, brain, device = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.vision.read_equip_replace_cancel = Mock(return_value=PixelPoint(1220, 180))
    actor = Mock(w=1280, h=720)
    actor.click.side_effect = InputChannelError("连接中断")
    with pytest.raises(InputChannelError, match="连接中断"):
        ctrl._self_heal_alphaark_state(None, device, actor, brain, 1.0, set(), 11, reason="回核", heal_idx=1)
    actor.click.assert_called_once()


@pytest.mark.parametrize("confirmed_hand", [True, False])
def test_stale_board_seller_never_drags_anonymous_slot_and_replans(game, monkeypatch, confirmed_hand):
    from env import UnitInst
    ctrl, brain, device = game
    brain.begin_rest_turn(11)
    env = brain.env
    env.bench = [UnitInst(env.catalog.operators["慕斯"], elite=False)]
    env.board = [UnitInst(env.catalog.operators["银灰"], elite=False)]
    ctrl.board_unit_records = {(2, 2): "慕斯"}
    ctrl.occupied_board_cells = {(2, 2)}
    if confirmed_hand:
        ctrl.live_bench_slots = [(7, "银灰")]
        ctrl.live_bench_meta = {7: {"name": "银灰", "elite": False, "equips": []}}
    ctrl.vision.detect_occupied_bench_slots.return_value = [7]
    ctrl.vision.read_state = Mock(return_value=screen(
        round_num=11, money=5, remaining_deploy=env.deploy_cap-1, shop_cards={},
    ))
    ctrl._recover_missing_roster = Mock(return_value=False)
    before = []
    def decide():
        before.append(([u.spec.name for u in env.bench], bool(env.action_mask()[ACT_SELL_START])))
        return (ACT_SELL_START if len(before) == 1 else ACT_END_TURTLE, 1.0)
    brain.predict_action = decide
    sold = Mock()
    monkeypatch.setattr(NativeMaaActions, "sell_bench_unit", sold)
    ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    sold.assert_not_called()
    assert before[0][0] == ["慕斯"]
    assert before[1] == (["银灰"], True)


def test_bench_sale_keeps_identical_field_copy_and_other_bench_units(game):
    from env import UnitInst
    ctrl, brain, _ = game
    normal = UnitInst(brain.env.catalog.operators["慕斯"], elite=False)
    elite = UnitInst(normal.spec, elite=True)
    spare = UnitInst(normal.spec, elite=False)
    brain.env.board = [normal]
    brain.env.bench = [spare, elite]
    ctrl.live_bench_slots = [(2, "慕斯"), (8, "慕斯")]
    ctrl.live_bench_meta = {2: {"elite": True}, 8: {"elite": False}}
    ctrl._record_bench_sale(brain, 2, "慕斯")
    assert len(brain.env.board) == 1 and brain.env.board[0] is normal
    assert len(brain.env.bench) == 1 and brain.env.bench[0] is spare
    assert ctrl.live_bench_slots == [(8, "慕斯")]
    ctrl._record_bench_sale(brain, 8, "慕斯")
    assert not brain.env.bench
    assert len(brain.env.board) == 1 and brain.env.board[0] is normal
    assert not brain.remove_shadow_unit("慕斯", from_bench=True)


@pytest.mark.parametrize("meta", [{"uncertain": True}, {"name": "银灰"}])
def test_full_bench_does_not_sell_unnamed_or_uncertain_cards(game, meta):
    ctrl, brain, _ = game
    assert ctrl._choose_bench_sale(brain, [2, 3, 7], "rule:auto") is None
    ctrl.live_bench_slots = [(2, "慕斯")]
    ctrl.live_bench_meta = {2: meta}
    assert ctrl._choose_bench_sale(brain, [2, 3, 7], "rule:auto") is None


@pytest.mark.parametrize("case", ["missing", "ad", "next_round", "found", "unknown", "ethan", "elite_mismatch", "pause", "command"])
def test_full_hand_never_guesses_slot_and_rescans_before_selling(game, monkeypatch, case, capsys):
    from env import UnitInst
    ctrl, brain, device = game
    brain.begin_rest_turn(11)
    env = brain.env
    target = "伊桑" if case == "ethan" else "慕斯"
    env.bench = [UnitInst(env.catalog.operators[target], elite=False)]
    env.board = []
    st = screen(round_num=11, hand_full=True, remaining_deploy=env.deploy_cap, shop_cards={})
    ctrl._recover_missing_roster = Mock(return_value=False)
    if case != "unknown":
        ctrl.live_bench_slots = [(7, "慕斯")]
        ctrl.live_bench_meta = {7: {"name": "慕斯", "elite": case == "elite_mismatch", "equips": []}}
    def read_phase(*a, **kw):
        if kw.get("controls_only"):
            if case == "ad":
                return screen(is_rest_phase=False, round_num=None)
            if case == "next_round":
                return screen(round_num=12)
        return st
    ctrl.vision.read_state = Mock(side_effect=read_phase)
    scans = iter([[], [7]])
    read_control = ctrl.read_manual_control
    def scan(*a, **kw):
        # 初次观测独立于决策后的卖牌复核。
        if not brain.predict_action.called or case == "missing":
            return []
        slots = [7] if case == "pause" else next(scans, [7])
        if slots and case in ("pause", "command"):
            pending = dict(read_control(), paused=case == "pause", pending_commands=int(case == "command"))
            # 手动接管可能在识别整备区时到达，下一次读取就应该阻止卖牌。
            once = [pending]
            ctrl.read_manual_control = lambda: once.pop() if once else read_control()
        return slots

    ctrl._scan_bench_slots_safe = Mock(side_effect=scan)
    decisions = iter([ACT_SELL_START, ACT_END_TURTLE])
    brain.predict_action = Mock(side_effect=lambda: (next(decisions, ACT_END_TURTLE), 1.0))
    sold = Mock()
    monkeypatch.setattr(NativeMaaActions, "sell_bench_unit", sold)
    ctrl.execute_rest_turn(None, device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    if case == "found":
        assert sold.call_count == 1 and sold.call_args.args[0] == 7
    else:
        sold.assert_not_called()
    if case == "ethan":
        assert "[伊桑安全跳过]" in capsys.readouterr().out


@pytest.mark.parametrize("step", ["dialog", "wheel"])
def test_force_recovery_stops_after_frame_resize(game, step):
    from agent.geometry import PixelPoint
    ctrl, _, device = game
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    smaller = np.zeros((540, 960, 3), np.uint8)
    device.on_screencap = lambda d: setattr(d, "image", smaller)
    if step == "dialog":
        ctrl.vision.read_ready_confirm_dialog = Mock(return_value=PixelPoint(720, 345))
        ctrl._submit_ready(object(), device, actor, 11, verify_exit=True)
        ctrl.vision.read_ready_confirm_dialog.assert_not_called()
        assert device.clicks == [(1200, 103)]
    else:
        ctrl.vision.read_equip_replace_cancel = Mock(return_value=PixelPoint(420, 415))
        ctrl.vision.read_facing_cancel = Mock(return_value=PixelPoint(505, 227))
        ctrl._clear_screen_overlays_for_force_continue(None, device, actor, device.image)
        ctrl.vision.read_facing_cancel.assert_not_called()
        assert device.clicks == [(420, 415)]


@pytest.mark.parametrize("case", ["ad", "empty", "changed", "valid", "valid_toggle_off", "unknown"])
def test_force_recovery_manual_skip_uses_fresh_board(force_recovery, case):
    ctrl, brain, device = force_recovery
    ctrl._unattended = False
    ctrl._write_manual_control({
        **ctrl.read_manual_control(), "force_continue": case != "valid_toggle_off",
        "pending_commands": [{"cmd": "force_continue_now", "skip_to_ready": True}],
    })
    if case == "unknown":
        ctrl._last_observed_ocr_round = None
    def verify(*a, **kw):
        return screen(
            round_num=12 if case == "changed" and ctrl.vision.read_state.call_count > 1 else 11,
            is_rest_phase=case != "ad", raw_ready="准备就绪",
            remaining_deploy=brain.env.deploy_cap if case == "empty" else 0,
        )
    ctrl.vision.read_state = Mock(side_effect=verify)
    result = ctrl._run_manual_control(None, device, CFG)
    submitted = case in ("valid", "valid_toggle_off")
    assert result["clicked_ready"] is submitted
    assert ctrl._submit_ready.call_count == int(submitted)
    if submitted:
        assert ctrl.vision.read_state.call_count >= 2
    assert not ctrl._unattended
    assert ctrl.read_manual_control()["force_continue"] is (case != "valid_toggle_off")


@pytest.mark.parametrize("case", ["ack_timeout", "unsupported_version_entry", "observe_aborted", "input_channel_error",
                                   "pause", "pending", "stop", "other_round", "single", "drawer", "no_auto_ready"])
def test_packet_force_recovery_checks_actual_turn_and_never_restarts_procurement(force_recovery, case):
    from contextlib import nullcontext

    ctrl, _, device = force_recovery
    ctrl._unattended = False
    ctrl._last_observed_ocr_round = 2  # The packet round is authoritative for this recovery.
    ctrl._execute_rest_turn_ocr_body = Mock(side_effect=AssertionError("unexpected procurement"))
    turn = (9, 11)
    bridge = Mock()
    bridge.recovery_current.return_value = case != "stop"
    bridge.suspend_projection_for_ocr.side_effect = nullcontext
    res = {"recover_turn": turn, "actions": ["sent"], "degraded_reason": case, "ocr_turn": False}
    cfg = dict(CFG)
    if case == "other_round":
        ctrl.vision.read_state.return_value = screen(round_num=12, raw_ready="准备就绪")
    if case == "drawer":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "pause_before_ready": True})
    if case == "single":
        cfg["mode"] = "single"
    if case == "no_auto_ready":
        cfg["auto_ready"] = False
    if case == "pending":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "pending_commands": [{"cmd": "click_ready"}]})
    if case == "pause":
        ctrl._pause_control(manual=True)
    out = ctrl._recover_packet_turn(None, device, cfg, bridge, res)
    if case in {"ack_timeout", "unsupported_version_entry", "observe_aborted", "input_channel_error"}:
        assert out["ready_submitted"] and out["actions"][0] == "sent"
        assert ctrl.vision.read_state.call_count == 2
        ctrl._submit_ready.assert_called_once()
        assert ctrl._submit_ready.call_args.args[-1] == 11
        bridge.recovery_ready.assert_called_once_with(turn)
    else:
        ctrl._submit_ready.assert_not_called()
        bridge.recovery_ready.assert_not_called()
    assert not ctrl._unattended
    assert ctrl.read_manual_control()["paused"] is (case == "pause")


def test_force_control_outweighs_auto_pause_but_user_can_always_pause(force_recovery):
    from agent.actions import InputChannelError
    ctrl, _, device = force_recovery
    assert not ctrl._pause_control()
    ctrl._run_manual_control = Mock(side_effect=InputChannelError("lost"))
    assert not ctrl.execute_manual_control(None, device, CFG)["paused"]
    ctrl._run_rest_turn = Mock(side_effect=InputChannelError("lost"))
    ctrl.execute_rest_turn(None, device, CFG)
    assert not ctrl.read_manual_control()["paused"]
    assert ctrl._pause_control(manual=True)
    assert ctrl.read_manual_control()["paused"]
    assert ctrl.execute_manual_control(None, device, CFG)["paused"]


def test_verified_receipt_without_packet_hands_only_this_turn_to_ocr(force_recovery):
    from contextlib import nullcontext

    ctrl, _, device = force_recovery
    bridge = Mock()
    bridge.recovery_current.return_value = True
    bridge.suspend_projection_for_ocr.side_effect = nullcontext
    ctrl._execute_rest_turn_ocr_body = Mock(return_value={"actions": ["OCR"]})
    res = {"recover_turn": (2, 11), "degraded_reason": "ocr_confirmed_waiting_sync", "ocr_turn": True}
    assert ctrl._recover_packet_turn(None, device, CFG, bridge, res)["actions"] == ["OCR"]
    ctrl._execute_rest_turn_ocr_body.assert_called_once()
    ctrl._submit_ready.assert_not_called()


@pytest.mark.parametrize("raw", ["{", "null", "123", "[]"])
@pytest.mark.parametrize("paused", [True, False])
def test_unreadable_control_file_never_invents_or_clears_a_takeover(force_recovery, tmp_path, raw, paused):
    from agent.actions import AutoInputStopped
    ctrl, _, _ = force_recovery
    web = StrongholdWebController(root_dir=tmp_path)
    web.control_file = ctrl._control_path
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": paused,
                                "pending_commands": [{"cmd": "click_ready"}]})
    assert web.get_manual_control()["paused"] is paused
    ctrl._control_path.write_text(raw, encoding="utf-8")
    for state in (ctrl.read_manual_control(), web.get_manual_control()):
        assert state["paused"] is paused and state["force_continue"]
        assert state["control_unavailable"] and state["pending_commands"] == []
    with pytest.raises(AutoInputStopped, match="控制设置"):
        ctrl._check_auto_input()
    assert ctrl._pause_control() is paused
    assert ctrl._control_path.read_text("utf-8") == raw
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": False})
    ctrl._check_auto_input()
    assert "control_unavailable" not in web.get_manual_control()
    assert "control_unavailable" not in ctrl._control_path.read_text("utf-8")


@pytest.mark.parametrize("reason", ["ack_timeout", "unsupported_version_entry", "input_channel_error",
                                     "observe_aborted", "layout", "sell", "equip", "price"])
def test_coop_error_cannot_submit_ready_on_visible_button(force_recovery, reason):
    from contextlib import nullcontext
    ctrl, _, device = force_recovery
    cfg = dict(CFG, play_mode="coop", mode="auto", auto_ready=True)
    ctrl.vision.read_state.return_value = screen(round_num=11, money=9, raw_ready="准备就绪")
    ctrl._execute_rest_turn_ocr_body = Mock(side_effect=AssertionError("no unscoped transaction replay"))
    bridge = Mock()
    bridge.suspend_projection_for_ocr.return_value = nullcontext()
    bridge.recovery_current.return_value = True
    res = dict(recover_turn=(3, 11), degraded_reason=reason, ocr_turn=False, actions=["pending"])
    out = ctrl._recover_packet_turn(None, device, cfg, bridge, res)
    assert not out.get("ready_submitted") and not out.get("ready_clicked")
    ctrl._submit_ready.assert_not_called()
    bridge.recovery_ready.assert_not_called()
    assert ctrl._finish_only_round is None and not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("engine", ["AlphaArk", "AI 原始决策"])
def test_coop_repeated_ocr_exception_alone_never_finishes(force_recovery, engine):
    ctrl, _, device = force_recovery
    cfg = dict(CFG, play_mode="coop", mode="auto", auto_ready=True)
    for _ in range(4):
        out = ctrl._handle_force_continue_turn_error(None, device, cfg, engine=engine, reason="出售结果未明")
        assert out["recovery"] and not out.get("ready_submitted")
    ctrl._submit_ready.assert_not_called()
    assert ctrl._finish_only_round is None and not ctrl.read_manual_control()["paused"]


def test_coop_ocr_recovery_carries_suspect_state_without_breaking_manual_stop(force_recovery):
    from contextlib import nullcontext
    ctrl, _, device = force_recovery
    cfg = dict(CFG, play_mode="coop", mode="auto", auto_ready=True)
    bridge = Mock()
    bridge.suspend_projection_for_ocr.return_value = nullcontext()
    bridge.recovery_current.return_value = True
    ctrl._execute_rest_turn_ocr_body = Mock(return_value={"actions": ["buy"], "ready_submitted": False})
    res = dict(recover_turn=(3, 11), degraded_reason="ack_timeout", ocr_turn=True,
               actions=["sent"], blocked_shop=(7,), recovery_locks=("board",))
    out = ctrl._recover_packet_turn(None, device, cfg, bridge, res)
    assert out["actions"] == ["sent", "buy"]
    called_cfg = ctrl._execute_rest_turn_ocr_body.call_args.args[-1]
    assert called_cfg["_packet_blocked_shop"] == (7,) and called_cfg["_packet_recovery_locks"] == ("board",)
    assert "_packet_recovery_locks" not in cfg
    ctrl._pause_control(manual=True)
    ctrl._recover_packet_turn(None, device, cfg, bridge, res)
    assert ctrl._execute_rest_turn_ocr_body.call_count == 1
    ctrl._submit_ready.assert_not_called()
    bridge.recovery_ready.assert_not_called()
