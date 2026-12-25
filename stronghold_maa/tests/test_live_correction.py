"""回放休整期的角峰朝向遮罩、误穿装和落格后原槽滞留。只用合成图与假设备。"""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint
from agent.main import _AutoInputStopped
from agent.onnx_brain import ACT_EQUIP_DPS, ACT_END_TURTLE
from agent.vision import DetailPanelReading, OcrBox
from test_live_guards import CFG, _board_image, _landing_scene, game, screen, simulate_drag_drawer


AUTO = {**CFG, "auto_recover": True}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


def _cancel_frame(ctrl, issue="ok"):
    img = np.zeros((720, 1280, 3), np.uint8)
    if issue != "no_red":
        img[261:332, 274:368] = (10, 15, 180)
    if issue != "no_cross":
        cv2.line(img, (302, 275), (330, 297), (255, 255, 255), 5)
        cv2.line(img, (302, 297), (330, 275), (255, 255, 255), 5)
    cancel = OcrBox("点击取消" if issue != "wrong" else "取消准备", 280, 300, 72, 22,
                    0.6 if issue == "faint" else 0.99)
    sell = OcrBox("拖拽至此售出" if issue != "detail" else "出售", 1124, 643, 123, 23,
                  0.5 if issue == "weak_sell" else 0.99)
    def read(frame, roi):
        if roi == ctrl.geo.roi_collapse_label(1280, 720):
            return [sell]
        return [cancel, cancel] if issue == "duplicate" else [cancel]
    ctrl.vision._custom_ocr_fn = read
    return img


@pytest.mark.parametrize("issue", ["ok", "wrong", "faint", "duplicate", "no_red", "no_cross", "detail", "weak_sell"])
def test_cancel_needs_both_labels_and_the_red_button(game, issue):
    ctrl, _, _ = game
    frame = _cancel_frame(ctrl, issue)
    pt = ctrl.vision.read_facing_cancel(None, frame)
    assert pt == (PixelPoint(316, 286) if issue == "ok" else None)


def _stuck(game):
    ctrl, brain, device = game
    ctrl._last_observed_ocr_round = 4
    ctrl.board_unit_records = {(0, 3): "角峰"}
    device.image = _cancel_frame(ctrl)
    ctrl.vision.is_sell_overlay_visible.side_effect = lambda _, im: bool(im.any())
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, raw_ready="准备就绪", remaining_deploy=2))
    ctrl._run_rest_turn = Mock(side_effect=_AutoInputStopped("准备按钮连续两帧无法确认"))
    brain.predict_action = Mock()
    return ctrl, device


def test_cancel_once_then_verify_ready_on_two_clear_frames(game):
    ctrl, device = _stuck(game)
    counts = []
    def click(sim, xy):
        counts.append(ctrl.vision.read_state.call_count)
        sim.image = np.zeros_like(sim.image)
    device.on_click = click
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert counts == [2, 4]
    assert device.clicks == [(316, 286), (1200, 103)] and not device.swipes
    assert result["actions"] == ["取消残留朝向", "恢复就绪"] and result["clicked"]
    assert ctrl._finish_only_round == 4 and not ctrl.read_manual_control()["paused"]
    assert ctrl.board_unit_records == {(0, 3): "角峰"}


@pytest.mark.parametrize("case", ["moving", "missing", "interrupted", "battle", "ready", "promo", "round",
                                  "unknown", "paused", "pause_before_ready", "pending_commands"])
def test_never_click_through_ambiguous_wheel_or_handoff(game, case):
    ctrl, device = _stuck(game)
    count = 0
    def read(*a, **kw):
        nonlocal count
        count += 1
        if count >= 2 and case in ("paused", "pause_before_ready", "pending_commands"):
            ctrl._write_manual_control({**ctrl.read_manual_control(),
                                        case: [{"cmd": "skip_shop_round"}] if case == "pending_commands" else True})
        return screen(round_num=None if case == "unknown" else (5 if count >= 2 and case == "round" else 4),
                      raw_ready="准备就绪", is_battle=case == "battle", in_promo_pick=case == "promo",
                      is_ready=case == "ready")
    ctrl.vision.read_state.side_effect = read
    if case == "moving":
        ctrl.vision.read_facing_cancel = Mock(side_effect=[PixelPoint(300 + i * 35, 280) for i in range(4)])
    if case == "missing":
        ctrl.vision.read_facing_cancel = Mock(return_value=None)
    if case == "interrupted":
        seq = iter([device.image, None, device.image, None])
        device.on_screencap = lambda sim: setattr(sim, "image", next(seq))
    ctrl.execute_rest_turn(object(), device, AUTO)
    assert not device.clicks and not device.swipes


@pytest.mark.parametrize("identified", [True, False])
def test_persistent_overlay_is_bounded_even_when_reentering_main_loop(game, identified):
    ctrl, device = _stuck(game)
    if not identified:
        ctrl.vision.read_facing_cancel = Mock(return_value=None)
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    if not identified:
        assert not ctrl.read_manual_control()["paused"]
        result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert ctrl.read_manual_control()["paused"] and "手动取消" in result["reason"]
    assert device.clicks == ([(316, 286)] if identified else []) and not device.swipes
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()
    ctrl.reset_match_state()
    assert ctrl._cancelled_facing_round is None and ctrl._blocked_recovery_round is None


def test_cancel_never_readies_on_missing_post_click_proof(game):
    ctrl, device = _stuck(game)
    def handoff(sim, _):
        sim.image[:] = 0
        ctrl.vision.read_state.return_value = screen(round_num=5, raw_ready="准备就绪")
    device.on_click = handoff
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert device.clicks == [(316, 286)] and result["actions"] == ["取消残留朝向"]
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()


@pytest.mark.parametrize("issue", ["clears", "empty", "wrong_name", "other_slot", "unconfirmed", "wrong_count",
                                   "wrong_rank", "no_inspect", "panel", "locked", "invalidated"])
def test_stale_bench_requires_verified_hud_operator_and_empty_origin(game, issue):
    ctrl, _, device = game
    dep, actor = _landing_scene(game)
    dep.bench_locked = issue == "locked"
    if issue == "no_inspect":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": False})
    ctrl.live_bench_slots = [(9, "折桠"), (8, "摆渡人")]
    ctrl.live_bench_meta = {9: {"name": "折桠", "elite": False}}
    before = device.image
    ctrl.vision.detect_occupied_bench_slots.return_value = [9, 8]
    ctrl.vision.read_state = lambda _, im, **kw: screen(
        remaining_deploy=6 if im is before or issue == "wrong_count" else 5, raw_ready="准备就绪")
    def drag(*a, **kw):
        device.image = _board_image(ctrl, (1, 3))
    actor.deploy_from_bench = Mock(side_effect=drag)
    def inspect(*a, **kw):
        if "整备格" in kw["label"]:
            if issue == "invalidated":
                device.image = _board_image(ctrl)
            return DetailPanelReading(None, None, panel_opened=issue == "panel")
        if issue == "other_slot":
            ctrl.vision.detect_occupied_bench_slots.return_value = [9]
        if issue == "clears":
            ctrl.vision.detect_occupied_bench_slots.return_value = [8]
        return DetailPanelReading("摆渡人" if issue == "wrong_name" else "折桠", "operator", 0.99,
                                  elite=int(issue == "wrong_rank"), panel_opened=issue != "unconfirmed")
    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    if issue in ("clears", "empty"):
        assert dep.place(9, "折桠", (1, 3), "right", remaining=6) == ((1, 3), [8], None)
        assert ctrl.inspect_point_via_detail.call_count == (1 if issue == "clears" else 2)
        assert dep.scan() == (True, [8])
    else:
        with pytest.raises(_AutoInputStopped):
            dep.place(9, "折桠", (1, 3), "right", remaining=6)
        assert not dep.confirmed_empty_slots
    actor.deploy_from_bench.assert_called_once()
    assert not ctrl.board_unit_records and dict(ctrl.live_bench_slots) == {9: "折桠", 8: "摆渡人"}


def _equip_case(game):
    ctrl, brain, device = game
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_observed_ocr_round = 4
    ctrl.board_unit_records = {(0, 3): "角峰", (0, 2): "摆渡人"}
    ctrl.occupied_board_cells = set(ctrl.board_unit_records)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=2, raw_ready="准备就绪"))
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0)
    ctrl._select_equip_targets = Mock(return_value=list(ctrl.board_unit_records.items()))
    ctrl._record_cell_equipped = Mock()
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    def run():
        return ctrl._auto_equip_remaining(object(), device, actor, brain, model_path="rule:auto",
                                          shop_expanded=True, max_equips=1)
    return ctrl, device, run


@pytest.mark.parametrize("case", [
    "overlay", "new_slots", "unrelated_disappeared", "changed_view", "invalid_frame",
    "covered_before", "moved_before", "battle", "other_round", "clears", "confirmed", "retry",
])
def test_equip_requires_same_view_and_only_source_removed(game, case):
    ctrl, device, run = _equip_case(game)
    before = [3, 1] if case == "unrelated_disappeared" else [3]
    if case == "unrelated_disappeared":
        ctrl._inspected_equip_cache[1] = DetailPanelReading("雪祀之衣", "equipment", 1.0)
    post_reads = 0
    def occ(*a, **kw):
        if not device.swipes:
            if case == "moved_before" and ctrl.vision.detect_occupied_equip_slots.call_count > 1:
                return [1]
            return before
        if case == "new_slots":
            return [2, 1]
        if case == "unrelated_disappeared" or (case == "retry" and len(device.swipes) == 1):
            return [3]
        return []
    def overlay(*a, **kw):
        nonlocal post_reads
        if device.swipes:
            post_reads += 1
            return case == "overlay" or (case == "clears" and post_reads < 3)
        return case == "covered_before" and ctrl.vision.is_sell_overlay_visible.call_count > 1
    ctrl.vision.detect_occupied_equip_slots.side_effect = occ
    ctrl.vision.is_sell_overlay_visible.side_effect = overlay
    ctrl.vision.read_state.side_effect = lambda *a, **kw: screen(
        round_num=5 if device.swipes and case == "other_round" else 4,
        shop_expanded=not (device.swipes and case == "changed_view"),
        is_battle=bool(device.swipes and case == "battle"))
    if case == "invalid_frame":
        device.on_screencap = lambda sim: setattr(sim, "image", None) if sim.swipes else None
    if case in ("battle", "other_round"):
        with pytest.raises(_AutoInputStopped):
            run()
    else:
        assert run() == int(case in ("confirmed", "clears", "retry"))
    if case in ("confirmed", "clears", "retry"):
        assert post_reads >= 2
        ctrl._record_cell_equipped.assert_called_once()
        assert ctrl._record_cell_equipped.call_args.args[0] == ((0, 2) if case == "retry" else (0, 3))
    else:
        ctrl._record_cell_equipped.assert_not_called()
        assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"
    assert len(device.swipes) == (0 if case in ("covered_before", "moved_before") else 2 if case == "retry" else 1)
    assert not device.clicks


@pytest.mark.parametrize("issue", ["operator", "empty", "faint", "summon", "closed", "disabled", "cached"])
def test_no_blind_drag_from_unidentified_slot(game, issue):
    ctrl, device, run = _equip_case(game)
    ctrl.vision.detect_occupied_equip_slots.return_value = [3, 1]
    ctrl._inspected_equip_cache.clear()
    ctrl._dump_equip_calib = Mock()
    if issue == "disabled":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": False})
    bad = DetailPanelReading(None if issue == "empty" else "阿" if issue == "operator" else "坚守盾牌",
                             issue if issue in ("operator", "summon") else "equipment",
                             0.4 if issue == "faint" else 1.0, panel_opened=issue != "closed")
    if issue == "cached":
        bad = DetailPanelReading(None, "equipment", 0, panel_opened=False)
        ctrl._inspected_equip_cache[3] = bad
    ctrl.inspect_point_via_detail = Mock(return_value=bad)
    assert run() == 0 and not device.clicks and not device.swipes
    ctrl._record_cell_equipped.assert_not_called()
    if issue == "disabled":
        ctrl.inspect_point_via_detail.assert_not_called()


@pytest.mark.parametrize("result", ["kept", "shield", "consumed", "unknown"])
def test_equip_action_does_not_spend_shadow_item_without_receipt(game, result):
    ctrl, device, _ = _equip_case(game)
    simulate_drag_drawer(ctrl, device)
    _, brain, _ = game
    ctrl._last_turn_round = 4
    ctrl._auto_equip_remaining = Mock(return_value=0)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.read_state.return_value = screen(round_num=4, remaining_deploy=6, raw_ready="准备就绪")
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [] if result == "consumed" and device.swipes else [3])
    ctrl.vision.is_sell_overlay_visible.side_effect = lambda *a, **kw: bool(result == "shield" and device.swipes)
    if result == "unknown":
        ctrl._inspected_equip_cache[3] = DetailPanelReading(None, "equipment", 0)
    brain.predict_action = Mock(side_effect=[(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
    brain.apply_shadow_action = Mock()
    ctrl._sync_shadow_equip_to_board = Mock(return_value=True)
    ctrl._consume_equipped_slot = Mock()
    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    assert len(device.swipes) == int(result != "unknown")
    if device.swipes:
        origin = ctrl.geo.equip_slot_point(3, 1280, 720, shop_expanded=False)
        assert device.swipes[0][:2] == (origin.x, origin.y)
        assert len(device.clicks) == 2
    assert ctrl._consume_equipped_slot.call_count == int(result == "consumed")
    assert ctrl._record_cell_equipped.call_count == int(result == "consumed")
    assert ctrl._sync_shadow_equip_to_board.call_count == int(result == "consumed")
    assert all(c.args[0] != ACT_EQUIP_DPS for c in brain.apply_shadow_action.call_args_list)


@pytest.mark.parametrize("engine", ["rule", "astra"])
@pytest.mark.parametrize("ghost_lingers", [True, False])
def test_round_two_continues_with_second_operator_without_redrag(game, monkeypatch, engine, ghost_lingers):
    ctrl, _, device = game
    brain = ctrl._get_brain(engine, engine + ":auto")
    ctrl._last_turn_round = 2
    ctrl.match_map_id = "m02"
    brain.set_map("m02")
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.live_bench_slots = [(9, "折桠"), (8, "摆渡人")]
    ctrl.live_bench_meta = {i: {"name": name, "elite": False} for i, name in ctrl.live_bench_slots}
    ctrl.board_unit_records = {(3, 2): "幽灵鲨", (0, 3): "角峰"}
    ctrl.occupied_board_cells = set(ctrl.board_unit_records)
    cells = list(ctrl.board_unit_records)
    device.image = _board_image(ctrl, *cells)
    slots = [9, 8]
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    ctrl.vision.read_state = lambda _, im, **kw: screen(
        raw_ready="准备就绪", round_num=2, remaining_deploy=8-len(ctrl.vision.scan_board(im, brain.env.map_data.tiles).scores))
    ctrl._unit_deploy_priority = lambda *a, **kw: 1
    ctrl._build_unit_candidate_cells = lambda _, name, *a, **kw: (
        [(1, 3, "right")] if name == "折桠" else [(0, 2, "down")])
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.))
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading("折桠", "operator", .99, elite=0, panel_opened=True),
        DetailPanelReading(None, None, 0, panel_opened=False),
    ])
    def land(slot, col, row, facing, **kw):
        cells.append((col, row))
        if slot == 8:
            slots[:] = [9] if ghost_lingers else []
        device.image = _board_image(ctrl, *cells)
    drag = Mock(side_effect=land)
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    result = ctrl.execute_rest_turn(object(), device, {**AUTO, "brain": engine, "model_path": engine+":auto", "map_id": "m02"})
    assert [c.args[0] for c in drag.call_args_list] == [9, 8]
    assert ctrl.board_unit_records.get((1, 3)) == "折桠" and ctrl.board_unit_records.get((0, 2)) == "摆渡人"
    assert not ctrl.live_bench_slots and not ctrl._last_detected_bench_occ
    assert ctrl._last_rem_deploy_corrected == 4
    assert not result.get("recovery") and not ctrl.read_manual_control()["paused"]
    assert device.clicks == [(1200, 103)]


@pytest.mark.parametrize("name,elite,consumed", [
    ("盟约之币", False, True), ("随身身份牌", True, True), ("人事部文档", False, True),
    ("博士投影", False, False), ("博士投影", True, True), ("雪祀之衣", False, False),
])
def test_consumable_neither_fills_board_slot_nor_spends_another_item(game, name, elite, consumed):
    from env import EquipInst, UnitInst

    ctrl, brain, _ = game
    unit = UnitInst(spec=brain.env.catalog.operators["折桠"], elite=False)
    brain.env.board = [unit]
    bag = brain.env.equip_bag
    other = EquipInst(spec=brain.env.catalog.equipments["坚守盾牌"], elite=False)
    bag[:] = [other, EquipInst(spec=brain.env.catalog.equipments[name], elite=elite)]
    ctrl._record_cell_equipped((1, 3), "折桠", name, elite=elite)
    assert ctrl._sync_shadow_equip_to_board(brain, equip_name=name, equip_elite=elite, target_name="折桠")
    assert bag == [other]
    if consumed:
        assert not ctrl.board_unit_meta.get((1, 3), {}).get("equips")
        assert not ctrl.unit_equipped_items.get("折桠") and not unit.equips
        assert ctrl._sync_shadow_equip_to_board(brain, equip_name=name, equip_elite=elite, target_name="折桠")
        assert bag == [other] and not unit.equips
    else:
        assert ctrl.board_unit_meta[(1, 3)]["equips"] == [name]
        assert ctrl.unit_equipped_items["折桠"] == [name]
        assert [e.spec.name for e in unit.equips] == [name]


def test_identity_card_leaves_room_for_next_item_in_same_pass(game):
    ctrl, brain, device = game
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl.board_unit_records = {(1, 3): "折桠"}
    ctrl._set_board_unit_meta((1, 3), "折桠", equips=["雪祀之衣"])
    ctrl._inspected_equip_cache.update({
        4: DetailPanelReading("随身身份牌", "equipment", 1., equip_role="special"),
        3: DetailPanelReading("坚守盾牌", "equipment", 1.),
    })
    slots = ([4, 3], [3], [])
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: list(slots[len(device.swipes)])
    ctrl.inspect_point_via_detail = Mock(side_effect=AssertionError("未变化的装备无需重新查名"))
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    assert ctrl._auto_equip_remaining(object(), device, actor, brain, model_path="rule:auto", shop_expanded=True) == 2
    assert len(device.swipes) == 2 and not device.clicks
    assert ctrl.board_unit_meta[1, 3]["equips"] == ["雪祀之衣", "坚守盾牌"]
    assert not ctrl._inspected_equip_cache


@pytest.mark.parametrize("collapse", [True, False])
def test_fading_wheel_waits_for_confirmed_shop_or_manual_control(game, collapse):
    ctrl, device = _stuck(game)
    def fade(sim, _):
        sim.image[:] = 0
        ctrl.vision.read_state.return_value = screen(round_num=4, raw_ready="准备就绪", shop_expanded=False)
    device.on_click = fade
    ctrl.vision.is_shop_collapsed = Mock(return_value=collapse)
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert result["clicked"]
    assert device.clicks == ([(316, 286), (1200, 103)] if collapse else [(316, 286)])
    assert ctrl.read_manual_control()["paused"] is not collapse
