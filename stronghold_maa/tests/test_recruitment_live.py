"""实机定向检索消耗品（简易通讯机 / 寻呼模块 / 人事部记录）穿装目标与安全护栏测试。"""
from __future__ import annotations

from unittest.mock import Mock

import pytest

from agent.actions import NativeMaaActions
from agent.main import _AutoInputStopped
from agent.onnx_brain import ACT_BUY_START, ACT_END_TURTLE, ACT_EQUIP_DPS
from agent.vision import DetailPanelReading, ShopSlotReading
from env import EquipInst, UnitInst
from recruitment import TARGET_ITEMS, first_covenant
from test_live_guards import CFG, game, screen, simulate_drag_drawer


@pytest.fixture(autouse=True)
def _offline_drag_view(monkeypatch, game):
    ctrl, _, device = game
    simulate_drag_drawer(ctrl, device)
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


@pytest.mark.parametrize("name", sorted(TARGET_ITEMS))
def test_ledger_only_merges_normal_communicators(game, name):
    ctrl, brain = game[:2]
    ctrl._inspected_equip_cache[4] = DetailPanelReading(
        name=name, kind="equipment", elite=0, confidence=1.0)
    ctrl._equip_inspect_status[4] = "confirmed"
    ctrl._record_bought_equipment(name, [4], [4], brain=brain)
    assert ctrl._inspected_equip_cache[4].elite == int(name == "简易通讯机")


@pytest.mark.parametrize("elite,status,occupied", [(None,"confirmed",[4]), (1,"confirmed",[4]),
                                                 (0,"failed",[4]), (0,"confirmed",[2])])
def test_no_communicator_merge_when_slot_is_not_confirmed_normal(game, elite, status, occupied):
    ctrl, brain, _ = game
    ctrl._inspected_equip_cache[4] = DetailPanelReading(
        name="简易通讯机", kind="equipment", elite=elite, confidence=1.0)
    ctrl._equip_inspect_status[4] = status
    assert ctrl._confirmed_communicator_slot(occupied) is None
    ctrl._record_bought_equipment("简易通讯机", occupied, occupied, brain=brain)
    assert ctrl._inspected_equip_cache[4].elite == elite


def _find_op_by_first_covenant(brain, bond: str, *, tier_max: int | None = None, tier_min: int | None = None,
                               exclude: set[str] | None = None) -> str:
    exclude = exclude or set()
    for name, spec in brain.env.catalog.operators.items():
        if name in exclude or not spec.all_covenants or spec.all_covenants[0] != bond:
            continue
        if tier_max is not None and spec.tier > tier_max:
            continue
        if tier_min is not None and spec.tier < tier_min:
            continue
        return name
    raise AssertionError(f"未在目录中找到满足条件的第一盟约={bond} 干员")


def _find_two_distinct_ops_for_focus(brain) -> tuple[str, str, str]:
    """返回 (focus_bond, low_focus_op, high_other_op)：低阶专注阵营干员 vs 高阶非专注输出干员。"""
    focus_bond = "谢拉格"
    low_focus = _find_op_by_first_covenant(brain, focus_bond, tier_max=2)
    for name, spec in brain.env.catalog.operators.items():
        if (spec.tier >= 5 and not spec.is_healer and spec.profession != "重装"
                and spec.all_covenants and spec.all_covenants[0] != focus_bond
                and spec.all_covenants[0] != "绝技"):
            return focus_bond, low_focus, name
    raise AssertionError("未找到高阶非专注输出干员")


def _setup_board_unit(ctrl, brain, cell: tuple[int, int], name: str, *,
                      elite: bool = False, equips: list[str] | None = None, uncertain: bool = False):
    ctrl.board_unit_records[cell] = name
    ctrl.occupied_board_cells.add(cell)
    ctrl.board_unit_meta[cell] = {
        "name": name,
        "elite": elite,
        "facing": "right",
        "equips": list(equips or []),
        "equip_items": [{"name": e, "elite": False} for e in (equips or [])],
        "source": "test",
        "confidence": 0.0 if uncertain else 1.0,
        "uncertain": uncertain,
        "inspect_status": "failed" if uncertain else "confirmed",
    }
    spec = brain.env.catalog.operators.get(name)
    if spec is not None and not uncertain:
        u = UnitInst(spec=spec, elite=elite)
        for eq_nm in (equips or []):
            eq_sp = brain.env.catalog.equipments.get(eq_nm)
            if eq_sp is not None:
                u.equips.append(EquipInst(spec=eq_sp, elite=False))
        brain.env.board.append(u)


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_recruitment_targets_follow_first_covenant_not_dps(game, item_name):
    ctrl, brain, _ = game
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_two_distinct_ops_for_focus(brain)
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op, elite=False)

    # 常规输出装优先选高阶主力输出
    normal = ctrl._select_equip_targets(brain, focus_bond, equip_name="维式重锤")
    assert normal[0] == ((1, 2), high_other_op)

    # 三件定向检索消耗品均按第一盟约与专精目标排序，不按 DPS 穿给输出
    ranked = ctrl._select_equip_targets(brain, focus_bond, equip_name=item_name)
    assert ranked
    assert ranked[0] == ((2, 2), low_focus_op)
    assert first_covenant(UnitInst(spec=brain.env.catalog.operators[ranked[0][1]])) == focus_bond


def test_recruitment_targets_respect_priority_and_filter_illegal(game):
    ctrl, brain, _ = game
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_two_distinct_ops_for_focus(brain)
    other_bond = brain.env.catalog.operators[high_other_op].all_covenants[0]
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)
    # 加入不确定格、未知干员名与召唤物格，均必须被排除
    _setup_board_unit(ctrl, brain, (3, 2), low_focus_op, uncertain=True)
    ctrl.board_unit_records[(4, 2)] = "未知干员X"
    _setup_board_unit(ctrl, brain, (4, 3), low_focus_op)
    ctrl.summon_board_cells[(4, 3)] = "召唤物"

    # 明确用户优先人选合法时排首位
    ranked_pri = ctrl._select_equip_targets(
        brain, focus_bond, priority_ops=[high_other_op], equip_name="寻呼模块"
    )
    assert [c for c, _ in ranked_pri] == [(1, 2), (2, 2)]

    # 优先人选的第一盟约被禁后，自动滤掉，不强行选它，也不碰未知/不确定/召唤物格
    brain.env.banned_core.add(other_bond)
    brain.env.banned_add.add(other_bond)
    ranked_after_ban = ctrl._select_equip_targets(
        brain, focus_bond, priority_ops=[high_other_op], equip_name="寻呼模块"
    )
    assert ranked_after_ban == [((2, 2), low_focus_op)]


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_recruitment_failed_inspection_excludes_recipient_even_if_uncertain_flag_cleared(game, item_name):
    ctrl, brain, _ = game
    brain.env.level = 6
    name = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (2, 2), name)
    assert ctrl._select_equip_targets(brain, None, equip_name=item_name) == [((2, 2), name)]
    ctrl.board_unit_meta[(2, 2)]["inspect_status"] = "failed"
    assert ctrl._select_equip_targets(brain, None, equip_name=item_name) == []


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_recruitment_targets_empty_when_no_valid_recipient(game, item_name):
    ctrl, brain, _ = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (1, 2), op_a)
    _setup_board_unit(ctrl, brain, (2, 2), op_a, uncertain=True)
    ctrl.board_unit_records[(3, 2)] = "不存在的干员"
    brain.env.banned_core.add("谢拉格")

    # 无合法接收者必须返回空列表，绝不退回 DPS 或任意在场干员
    assert ctrl._select_equip_targets(brain, "谢拉格", equip_name=item_name) == []


def test_recruitment_targets_identity_mapping_duplicate_names_and_exclude(game):
    ctrl, brain, _ = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (1, 2), op_a, elite=False)
    _setup_board_unit(ctrl, brain, (2, 2), op_a, elite=True)

    ranked_all = ctrl._select_equip_targets(brain, "谢拉格", equip_name="简易通讯机")
    assert {c for c, _ in ranked_all} == {(1, 2), (2, 2)}
    assert len(ranked_all) == 2

    ranked_excl = ctrl._select_equip_targets(
        brain, "谢拉格", exclude_cells={(1, 2)}, equip_name="简易通讯机"
    )
    assert ranked_excl == [((2, 2), op_a)]


def test_hr_document_and_normal_gear_not_confused_with_recruitment(game):
    ctrl, brain, _ = game
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_two_distinct_ops_for_focus(brain)
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op, elite=False)

    assert "人事部文档" not in TARGET_ITEMS
    # 人事部文档只扩容，不按定向检索规则过滤或屏蔽
    brain.env.banned_core.update({
        brain.env.catalog.operators[high_other_op].all_covenants[0],
        focus_bond,
    })
    assert ctrl._select_equip_targets(brain, focus_bond, equip_name="人事部记录") == []
    doc_targets = ctrl._select_equip_targets(brain, focus_bond, equip_name="人事部文档")
    assert doc_targets and doc_targets[0] == ((1, 2), high_other_op)
    shield_targets = ctrl._select_equip_targets(brain, focus_bond, prefer_tank=True, equip_name="坚守盾牌")
    assert len(shield_targets) == 2


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_recruitment_items_never_recorded_as_worn(game, item_name):
    ctrl, brain, _ = game
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (1, 2), op_a)
    eq_spec = brain.env.catalog.equipments[item_name]
    brain.env.equip_bag = [EquipInst(spec=eq_spec, elite=False)]

    # 即使 vision.consumed_on_equip 被 mock 为 False，三者也绝不能进入穿戴记录
    ctrl.vision.consumed_on_equip = Mock(return_value=False)
    ctrl._record_unit_equipped(op_a, item_name)
    ctrl._record_cell_equipped((1, 2), op_a, item_name)
    skipped = ctrl._sync_shadow_equip_to_board(
        brain,
        equip_name=item_name,
        equip_elite=False,
        target_name=op_a,
        force_skip_shadow=True,
    )

    assert skipped is True
    assert ctrl.unit_equipped_items.get(op_a, []) == []
    assert ctrl.board_unit_meta[(1, 2)]["equips"] == []
    assert ctrl.board_unit_meta[(1, 2)]["equip_items"] == []
    assert brain.env.equip_bag == []
    assert all(len(u.equips) == 0 for u in brain.env.board)


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_single_equip_recruitment_targets_first_covenant_invalidates_shop_and_skips_shadow(game, item_name):
    ctrl, brain, device = game
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_two_distinct_ops_for_focus(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    # 高阶 DPS 与已穿 2 件普通装备的专注阵营干员同时在场：定向检索应仍选中专注阵营干员且不写穿戴记录
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op, equips=["坚守盾牌", "维式重锤"])
    brain.env.equip_bag = [EquipInst(spec=brain.env.catalog.equipments[item_name], elite=False)]

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[3] = DetailPanelReading(item_name, "equipment", 1.0, equip_role="special")
    ctrl._shop_inspect_cache[0] = (DetailPanelReading("旧卡", "operator", 1.0), "confirmed")
    ctrl._shop_inspect_status[0] = "confirmed"
    ctrl._inspected_shop_sig = (4, "terminal")
    ctrl._auto_equip_remaining = Mock(return_value=0)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})

    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=6, raw_ready="准备就绪"))
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: [] if device.swipes else [3]
    ctrl.vision.is_sell_overlay_visible.return_value = False
    brain.predict_action = Mock(side_effect=[(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
    brain.apply_shadow_action = Mock()

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert len(device.swipes) == 1
    expected_pt = ctrl.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=True)
    assert device.swipes[0][2:4] == (expected_pt.x, expected_pt.y)
    # 槽位已消耗、三者未残留在目标穿戴记录、影子未调 ACT_EQUIP_DPS 也未伪造新干员
    assert 3 not in ctrl._inspected_equip_cache
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == ["坚守盾牌", "维式重锤"]
    assert item_name not in ctrl.unit_equipped_items.get(low_focus_op, [])
    assert brain.env.equip_bag == []
    assert all(c.args[0] != ACT_EQUIP_DPS for c in brain.apply_shadow_action.call_args_list)
    assert ctrl._shop_inspect_cache == {}
    assert ctrl._shop_inspect_status == {}
    assert ctrl._inspected_shop_sig is None


def test_single_equip_recruitment_skips_when_no_valid_recipient(game):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (1, 2), op_a)
    ctrl.match_banned_core.add("谢拉格")
    brain.env.banned_core.add("谢拉格")
    brain.env.equip_bag = [EquipInst(spec=brain.env.catalog.equipments["寻呼模块"], elite=False)]

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[3] = DetailPanelReading("寻呼模块", "equipment", 1.0, equip_role="special")
    ctrl._auto_equip_remaining = Mock(return_value=0)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=7, raw_ready="准备就绪"))
    ctrl.vision.detect_occupied_equip_slots.return_value = [3]
    brain.predict_action = Mock(side_effect=[(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
    brain.apply_shadow_action = Mock()

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert not device.swipes
    assert ctrl.read_manual_control()["paused"] is False
    assert brain.predict_action.call_count == 2
    assert ctrl._inspected_equip_cache[3].name == "寻呼模块"
    assert len(brain.env.equip_bag) == 1
    assert all(c.args[0] != ACT_EQUIP_DPS for c in brain.apply_shadow_action.call_args_list)


@pytest.mark.parametrize("popup_kind", ["promo_popup", "overlay_popup"])
@pytest.mark.parametrize("force_continue", [False, True])
def test_single_equip_recruitment_popup_pauses_and_preserves_cache(game, popup_kind, force_continue):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (2, 2), op_a)
    brain.env.equip_bag = [EquipInst(spec=brain.env.catalog.equipments["寻呼模块"], elite=False)]

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "force_continue": force_continue})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[3] = DetailPanelReading("寻呼模块", "equipment", 1.0, equip_role="special")
    ctrl._auto_equip_remaining = Mock(return_value=0)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})

    def read_st(*a, **kw):
        return screen(
            round_num=4,
            remaining_deploy=7,
            raw_ready="准备就绪",
            in_promo_pick=(popup_kind == "promo_popup" and bool(device.swipes)),
        )

    ctrl.vision.read_state = Mock(side_effect=read_st)
    ctrl.vision.detect_occupied_equip_slots.return_value = [3]
    ctrl.vision.is_sell_overlay_visible.side_effect = lambda *a, **kw: (
        popup_kind == "overlay_popup" and bool(device.swipes)
    )
    brain.predict_action = Mock(side_effect=[(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
    brain.apply_shadow_action = Mock()

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert len(device.swipes) == 1
    assert ctrl.read_manual_control()["paused"] is (not force_continue)
    assert ctrl._inspected_equip_cache[3].name == "寻呼模块"
    assert len(brain.env.equip_bag) == 1
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == []
    assert all(c.args[0] != ACT_EQUIP_DPS for c in brain.apply_shadow_action.call_args_list)


def test_bulk_equip_recruitment_stops_pass_and_invalidates_shop(game):
    ctrl, brain, device = game
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_two_distinct_ops_for_focus(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)
    brain.env.equip_bag = [
        EquipInst(spec=brain.env.catalog.equipments["人事部记录"], elite=False),
        EquipInst(spec=brain.env.catalog.equipments["坚守盾牌"], elite=False),
    ]

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[4] = DetailPanelReading("人事部记录", "equipment", 1.0, equip_role="special")
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank")
    ctrl._shop_inspect_cache[1] = (DetailPanelReading("旧商店卡", "operator", 1.0), "confirmed")
    ctrl._inspected_shop_sig = (4, "terminal")
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=6, raw_ready="准备就绪"))
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: [3] if device.swipes else [4, 3]

    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    cnt = ctrl._auto_equip_remaining(
        object(), device, actor, brain, model_path="rule:auto", shop_expanded=True, max_equips=5
    )

    assert cnt == 1
    assert len(device.swipes) == 1
    expected_pt = ctrl.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=True)
    assert device.swipes[0][2:4] == (expected_pt.x, expected_pt.y)
    assert ctrl._last_auto_equip_recruitment_item == "人事部记录"
    assert 4 not in ctrl._inspected_equip_cache
    assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == []
    assert ctrl._shop_inspect_cache == {}
    assert ctrl._inspected_shop_sig is None


def test_bulk_equip_skips_unusable_recruitment_without_blocking_normal_gear(game):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (1, 2), op_a)
    ctrl.match_banned_core.add("谢拉格")
    brain.env.banned_core.add("谢拉格")

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[4] = DetailPanelReading("简易通讯机", "equipment", 1.0, equip_role="special")
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank")
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=6, raw_ready="准备就绪"))
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: [4] if device.swipes else [4, 3]

    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    cnt = ctrl._auto_equip_remaining(
        object(), device, actor, brain, model_path="rule:auto", shop_expanded=True, max_equips=5
    )

    assert cnt == 1
    assert len(device.swipes) == 1
    assert ctrl._last_auto_equip_recruitment_item is None
    assert ctrl._inspected_equip_cache[4].name == "简易通讯机"
    assert 3 not in ctrl._inspected_equip_cache
    assert ctrl.board_unit_meta[(1, 2)]["equips"] == ["坚守盾牌"]


@pytest.mark.parametrize("popup_kind", ["promo_popup", "overlay_popup"])
@pytest.mark.parametrize("force_continue", [False, True])
def test_bulk_equip_recruitment_popup_pauses_and_preserves_cache(game, popup_kind, force_continue):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (2, 2), op_a)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "force_continue": force_continue})
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[4] = DetailPanelReading("寻呼模块", "equipment", 1.0, equip_role="special")
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.detect_occupied_equip_slots.return_value = [4]
    ctrl.vision.is_sell_overlay_visible.side_effect = lambda *a, **kw: (
        popup_kind == "overlay_popup" and bool(device.swipes)
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4,
            remaining_deploy=6,
            raw_ready="准备就绪",
            in_promo_pick=(popup_kind == "promo_popup" and bool(device.swipes)),
        )
    )

    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    with pytest.raises(_AutoInputStopped):
        ctrl._auto_equip_remaining(
            object(), device, actor, brain, model_path="rule:auto", shop_expanded=True, max_equips=2
        )

    assert len(device.swipes) == 1
    assert ctrl.read_manual_control()["paused"] is (not force_continue)
    assert ctrl._inspected_equip_cache[4].name == "寻呼模块"
    assert ctrl._last_auto_equip_recruitment_item is None
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == []


def test_full_bag_prebuy_using_recruitment_aborts_stale_purchase_and_rescans(game, monkeypatch):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (2, 2), op_a)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    for s in range(5):
        nm = "人事部记录" if s == 4 else "坚守盾牌"
        role = "special" if s == 4 else "tank"
        ctrl._inspected_equip_cache[s] = DetailPanelReading(nm, "equipment", 1.0, equip_role=role)

    shop_card = ShopSlotReading(slot=0, name="坚守盾牌", kind="equipment", bought=False, price=2, confidence=1.0)
    ctrl.vision.read_state = Mock(
        return_value=screen(
            round_num=4,
            money=10,
            remaining_deploy=7,
            raw_ready="准备就绪",
            shop_cards={0: shop_card},
        )
    )
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_equip_slots.side_effect = (
        lambda *a, **kw: [3, 2, 1, 0] if device.swipes else [4, 3, 2, 1, 0]
    )
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])
    brain.apply_shadow_action = Mock()

    # 若满包腾位后继续沿用旧槽位创建 _ShopPurchase，立刻失败
    purchase_cls = Mock(side_effect=AssertionError("使用定向检索腾位后不应沿用旧商店槽位直接购买"))
    monkeypatch.setattr("agent.main._ShopPurchase", purchase_cls)

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    purchase_cls.assert_not_called()
    toggle = ctrl.geo.open_or_close_shop_btn(1280, 720)
    assert len(device.swipes) >= 1
    assert device.clicks == [(toggle.x, toggle.y)] * (2 * len(device.swipes))
    # 第一笔拖动为腾位消耗格#4的「人事部记录」至(2,2)，并且 Step 02 重新读取了屏幕
    expected_origin = ctrl.geo.equip_slot_point(4, 1280, 720, shop_expanded=False)
    expected_target = ctrl.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=False)
    assert device.swipes[0][:4] == (expected_origin.x, expected_origin.y, expected_target.x, expected_target.y)
    assert 4 not in ctrl._inspected_equip_cache
    assert brain.predict_action.call_count == 2


def test_phase_c_using_recruitment_skips_ready_to_rescan(game):
    ctrl, brain, device = game
    brain.env.level = 6
    brain.env.board.clear()
    op_a = _find_op_by_first_covenant(brain, "谢拉格")
    _setup_board_unit(ctrl, brain, (2, 2), op_a)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._inspected_equip_cache[4] = DetailPanelReading("简易通讯机", "equipment", 1.0, equip_role="special")
    ctrl.vision.read_state = Mock(return_value=screen(round_num=4, remaining_deploy=7, raw_ready="准备就绪"))
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: [] if device.swipes else [4]
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._submit_ready = Mock()
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))

    result = ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": True, "max_actions_per_round": 1})

    assert len(device.swipes) == 1
    assert result.get("recruitment_rescan") == "简易通讯机"
    ctrl._submit_ready.assert_not_called()
    assert 4 not in ctrl._inspected_equip_cache
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == []
