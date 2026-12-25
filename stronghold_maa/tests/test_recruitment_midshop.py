"""采购中已确认购入定向检索消耗品（简易通讯机 / 寻呼模块 / 人事部记录）即时使用与安全护栏测试。"""
from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from agent.main import _PurchaseReceipt, _ShopPurchase
from agent.onnx_brain import ACT_BUY_START, ACT_END_TURTLE
from agent.vision import DetailPanelReading, EquipSlotReading, ShopSlotReading
from env import EquipInst, UnitInst
from recruitment import TARGET_ITEMS
from test_live_guards import CFG, game, screen, simulate_drag_drawer


@pytest.fixture(autouse=True)
def _offline_drag_view(monkeypatch, game):
    ctrl, _, device = game
    simulate_drag_drawer(ctrl, device)
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


def _find_focus_and_other_ops(brain) -> tuple[str, str, str]:
    focus_bond = "谢拉格"
    low_focus = None
    high_other = None
    for name, spec in brain.env.catalog.operators.items():
        if not spec.all_covenants:
            continue
        if low_focus is None and spec.all_covenants[0] == focus_bond and spec.tier <= 2:
            low_focus = name
        if (high_other is None and spec.tier >= 5 and not spec.is_healer
                and spec.profession != "重装" and spec.all_covenants[0] not in (focus_bond, "绝技")):
            high_other = name
    assert low_focus and high_other
    return focus_bond, low_focus, high_other


def _setup_board_unit(ctrl, brain, cell: tuple[int, int], name: str, *,
                      elite: bool = False, equips: list[str] | None = None):
    ctrl.board_unit_records[cell] = name
    ctrl.occupied_board_cells.add(cell)
    ctrl.board_unit_meta[cell] = {
        "name": name,
        "elite": elite,
        "facing": "right",
        "equips": list(equips or []),
        "equip_items": [{"name": e, "elite": False} for e in (equips or [])],
        "source": "test",
        "confidence": 1.0,
        "uncertain": False,
        "inspect_status": "confirmed",
    }
    spec = brain.env.catalog.operators.get(name)
    if spec is not None:
        u = UnitInst(spec=spec, elite=elite)
        for eq_nm in (equips or []):
            eq_sp = brain.env.catalog.equipments.get(eq_nm)
            if eq_sp is not None:
                u.equips.append(EquipInst(spec=eq_sp, elite=False))
        brain.env.board.append(u)


def _visible_frame(device) -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[10:30, 10:30] = 200
    device.image = img


def _make_fake_purchase(monkeypatch, *, receipts: list[_PurchaseReceipt],
                        on_run=None, late_receipts: list[_PurchaseReceipt | None] | None = None,
                        commits: list[tuple[str, int | None]] | None = None,
                        money_box: dict[str, int] | None = None):
    """拦截 _ShopPurchase.run / late_receipt / commit，保留真实 commit 记账逻辑与槽位确认逻辑。"""
    run_iter = iter(receipts)
    late_iter = iter(late_receipts or [])
    orig_commit = _ShopPurchase.commit

    def fake_run(self):
        rc = next(run_iter)
        if money_box is not None and rc.confirmed and rc.debit:
            money_box["money"] -= int(self.price or 0)
        if on_run is not None:
            on_run(self, rc)
        return rc

    def fake_late(self, frame, state):
        rc = next(late_iter)
        if money_box is not None and rc is not None and rc.confirmed and rc.debit:
            money_box["money"] -= int(self.price or 0)
        return rc

    def spy_commit(self, receipt, brain):
        orig_commit(self, receipt, brain)
        if commits is not None:
            commits.append((self.card.name, self.recorded_equip_slot))

    monkeypatch.setattr(_ShopPurchase, "run", fake_run)
    monkeypatch.setattr(_ShopPurchase, "late_receipt", fake_late)
    monkeypatch.setattr(_ShopPurchase, "commit", spy_commit)


@pytest.mark.parametrize("item_name", sorted(TARGET_ITEMS))
def test_midshop_bought_recruitment_used_immediately_and_rescans_new_shop(game, monkeypatch, item_name):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    # 背包已有格#3普通装备「坚守盾牌」，采购中买到定向检索落进唯一新格#4，绝不能顺带穿掉格#3
    shield_spec = brain.env.catalog.equipments["坚守盾牌"]
    brain.env.equip_bag = [EquipInst(spec=shield_spec, elite=False)]
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank", elite=0)
    ctrl._equip_inspect_status[3] = "confirmed"

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._shop_inspect_cache[1] = (DetailPanelReading("旧卡", "operator", 1.0), "confirmed")
    ctrl._shop_inspect_status[1] = "confirmed"
    ctrl._inspected_shop_sig = (4, "terminal")
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    item_price = int(brain.env.catalog.equipments[item_name].price)
    card_rec = ShopSlotReading(slot=0, name=item_name, kind="equipment", bought=False, price=item_price, confidence=1.0)
    card_refreshed = ShopSlotReading(slot=0, name=low_focus_op, kind="operator", bought=False, price=2, confidence=1.0)

    money_box = {"money": 10}
    bought_rec = {"done": False}

    def on_buy_run(purchase, rc):
        if purchase.card.name == item_name and rc.confirmed:
            bought_rec["done"] = True

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [3] if (not bought_rec["done"] or device.swipes) else [4, 3]
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4,
            money=money_box["money"],
            remaining_deploy=6,
            raw_ready="准备就绪",
            shop_cards={0: card_refreshed if device.swipes else card_rec},
        )
    )

    commits: list[tuple[str, int | None]] = []
    _make_fake_purchase(
        monkeypatch,
        receipts=[
            _PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4, 3})),
            _PurchaseReceipt(confirmed=True, debit=True, new_slot=9, occupied=frozenset({9})),
        ],
        on_run=on_buy_run,
        commits=commits,
        money_box=money_box,
    )

    # 步1买定向检索并立即触发 -> 步2重扫后立刻能在新商店买卡位#0（旧买卡阻挡已清） -> 步3结束休整
    seen_shop_on_predict: list[str] = []

    def fake_predict(mask=None):
        seen_shop_on_predict.append(brain.env.shop[0].name)
        idx = len(seen_shop_on_predict)
        if idx == 1:
            return ACT_BUY_START, 1.0
        if idx == 2:
            return ACT_BUY_START, 1.0
        return ACT_END_TURTLE, 1.0

    brain.predict_action = Mock(side_effect=fake_predict)
    # 屏蔽阶段 C 干扰，聚焦断言采购中仅用掉了格#4且未碰格#3
    orig_auto_equip = ctrl._auto_equip_remaining
    calls_args: list[tuple[int | None, str | None]] = []

    def wrapped_auto_equip(*args, **kwargs):
        calls_args.append((kwargs.get("only_slot"), kwargs.get("only_item")))
        if kwargs.get("only_slot") is None:
            return 0
        return orig_auto_equip(*args, **kwargs)

    ctrl._auto_equip_remaining = wrapped_auto_equip

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 4})

    # 定向检索在采购中已立即拖给专注阵营干员(2,2)，没有顺带穿格#3的坚守盾牌
    assert calls_args[0] == (4, item_name)
    assert len(device.swipes) == 1
    expected_origin = ctrl.geo.equip_slot_point(4, 1280, 720, shop_expanded=False)
    expected_target = ctrl.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=False)
    assert device.swipes[0][:4] == (expected_origin.x, expected_origin.y, expected_target.x, expected_target.y)
    assert 4 not in ctrl._inspected_equip_cache
    assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"
    assert ctrl.board_unit_meta[(2, 2)]["equips"] == []
    assert item_name not in ctrl.unit_equipped_items.get(low_focus_op, [])
    # 只提交了两次不同购买（一次定向检索 + 一次刷新后的干员），未重复提交也未在定向使用后模拟赠卡
    assert commits == [(item_name, 4), (low_focus_op, None)]
    assert seen_shop_on_predict[:2] == [item_name, low_focus_op]
    assert ctrl._shop_inspect_cache == {}
    assert ctrl._inspected_shop_sig is None


def test_midshop_merged_elite_communicator_used_immediately_on_unique_slot(game, monkeypatch):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, high_other_op = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (1, 2), high_other_op, elite=True)
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    comm_spec = brain.env.catalog.equipments["简易通讯机"]
    brain.env.equip_bag = [EquipInst(spec=comm_spec, elite=False)]
    ctrl._inspected_equip_cache[2] = DetailPanelReading("简易通讯机", "equipment", 1.0, equip_role="special", elite=0)
    ctrl._equip_inspect_status[2] = "confirmed"

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    card_comm = ShopSlotReading(slot=0, name="简易通讯机", kind="equipment", bought=False, price=2, confidence=1.0)
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: [] if device.swipes else [2]
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4, money=money_box["money"], remaining_deploy=6, raw_ready="准备就绪", shop_cards={0: card_comm}
        )
    )

    commits: list[tuple[str, int | None]] = []
    _make_fake_purchase(
        monkeypatch,
        receipts=[_PurchaseReceipt(confirmed=True, debit=True, new_slot=None, occupied=frozenset({2}))],
        commits=commits,
        money_box=money_box,
    )
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert commits == [("简易通讯机", 2)]
    assert len(device.swipes) == 1
    expected_origin = ctrl.geo.equip_slot_point(2, 1280, 720, shop_expanded=False)
    expected_target = ctrl.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=False)
    assert device.swipes[0][:4] == (expected_origin.x, expected_origin.y, expected_target.x, expected_target.y)
    assert 2 not in ctrl._inspected_equip_cache
    assert brain.env.equip_bag == []


def test_midshop_recruitment_on_last_step_blocks_ready_and_returns_rescan(game, monkeypatch):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._submit_ready = Mock()
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    bought_rec = {"done": False}
    card_rec = ShopSlotReading(slot=0, name="人事部记录", kind="equipment", bought=False, price=3, confidence=1.0)

    def on_buy_run(purchase, rc):
        bought_rec["done"] = True

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [] if (not bought_rec["done"] or device.swipes) else [4]
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4, money=money_box["money"], remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_rec}
        )
    )
    _make_fake_purchase(
        monkeypatch,
        receipts=[_PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4}))],
        on_run=on_buy_run,
        money_box=money_box,
    )
    # 仅 1 步预算：最后一步买入并立即使用「人事部记录」，预算用尽时绝不能拿旧状态点就绪
    brain.predict_action = Mock(return_value=(ACT_BUY_START, 1.0))

    result = ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": True, "max_actions_per_round": 1})

    assert len(device.swipes) == 1
    assert result.get("recruitment_rescan") == "人事部记录"
    ctrl._submit_ready.assert_not_called()
    assert 4 not in ctrl._inspected_equip_cache


@pytest.mark.parametrize("late_kind", ["unique_slot", "inferred_hidden"])
def test_late_receipt_recruitment_uses_when_unique_and_defers_when_ambiguous(game, monkeypatch, late_kind):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    card_rec = ShopSlotReading(slot=0, name="人事部记录", kind="equipment", bought=False, price=3, confidence=1.0)
    card_new = ShopSlotReading(slot=0, name=low_focus_op, kind="operator", bought=False, price=2, confidence=1.0)

    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank", elite=0)
    ctrl._equip_inspect_status[3] = "confirmed"

    read_calls = {"n": 0}
    late_arrived = {"done": False}
    money_box = {"money": 10}

    def read_st(*a, **kw):
        read_calls["n"] += 1
        # 第 1 步购买返回 unchanged；第 2 步首帧迟到到账；拖走格#4后下一帧看到刷新后的新商店
        if device.swipes:
            return screen(round_num=4, money=7, remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_new})
        if read_calls["n"] >= 2:
            late_arrived["done"] = True
            return screen(round_num=4, money=7, remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_rec})
        return screen(round_num=4, money=money_box["money"], remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_rec})

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [4, 3] if (late_kind == "unique_slot" and late_arrived["done"] and not device.swipes) else [3]
    )
    ctrl.vision.read_state = Mock(side_effect=read_st)

    late_rc = (
        _PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4, 3}))
        if late_kind == "unique_slot"
        else _PurchaseReceipt(confirmed=True, debit=True, new_slot=None, occupied=frozenset({3}))
    )
    commits: list[tuple[str, int | None]] = []
    _make_fake_purchase(
        monkeypatch,
        receipts=[_PurchaseReceipt(confirmed=False, debit=False, new_slot=None, occupied=frozenset({3}), unchanged=True)],
        late_receipts=[late_rc],
        commits=commits,
        money_box=money_box,
    )

    # 屏蔽阶段 C，只测采购中延迟收据后的即时使用逻辑
    orig_auto_equip = ctrl._auto_equip_remaining
    ctrl._auto_equip_remaining = lambda *a, **kw: orig_auto_equip(*a, **kw) if kw.get("only_slot") is not None else 0

    seen_on_predict: list[str] = []

    def fake_predict(mask=None):
        seen_on_predict.append(brain.env.shop[0].name)
        return (ACT_BUY_START, 1.0) if len(seen_on_predict) == 1 else (ACT_END_TURTLE, 1.0)

    brain.predict_action = Mock(side_effect=fake_predict)

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 3})

    if late_kind == "unique_slot":
        assert commits == [("人事部记录", 4)]
        assert len(device.swipes) == 1
        assert 4 not in ctrl._inspected_equip_cache
        assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"
        # 第 2 步延迟补账并立即使用后直接 continue 重扫，下一步模型看到刷新后的新卡
        assert seen_on_predict == ["人事部记录", low_focus_op]
    else:
        # 遮挡推算格不能确定可见位置，采购中绝不误拖，留给常规阶段 C
        assert commits == [("人事部记录", None)]
        assert not device.swipes
        assert not device.clicks
        assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"


@pytest.mark.parametrize("guard", [
    "auto_equip_off",
    "paused",
    "dry_run",
    "equip_locked",
    "overlay_visible",
    "battle_conflict",
    "promo_conflict",
    "no_legal_target",
    "unconfirmed_buy",
])
def test_midshop_recruitment_guards_block_when_conditions_unmet(game, monkeypatch, guard):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    if guard == "no_legal_target":
        ctrl.match_banned_core.add(focus_bond)
        brain.env.banned_core.add(focus_bond)

    ctrl._write_manual_control({
        **ctrl.DEFAULT_MANUAL_CONTROL,
        "auto_equip": (guard != "auto_equip_off"),
        "paused": False,
    })
    if guard == "equip_locked":
        ctrl._override_locked_fields.add("equip_bag")
        brain._override_locked_fields.add("equip_bag")
        ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank", elite=0)
        ctrl._equip_inspect_status[3] = "confirmed"

    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    card_rec = ShopSlotReading(slot=0, name="寻呼模块", kind="equipment", bought=False, price=4, confidence=1.0)
    bought_flag = {"done": False}
    slots_live = [3] if guard == "equip_locked" else []

    def on_buy_run(purchase, rc):
        bought_flag["done"] = True
        if rc.confirmed:
            slots_live[:] = [4]
        if guard == "paused":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: list(slots_live)
    ctrl.vision.is_sell_overlay_visible.side_effect = lambda *a, **kw: (
        guard == "overlay_visible" and bought_flag["done"]
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4,
            money=money_box["money"],
            remaining_deploy=7,
            raw_ready="准备就绪",
            is_battle=(guard == "battle_conflict" and bought_flag["done"]),
            in_promo_pick=(guard == "promo_conflict" and bought_flag["done"]),
            shop_cards={0: card_rec},
        )
    )

    receipt = (
        _PurchaseReceipt(confirmed=False, debit=False, new_slot=None, occupied=frozenset(), unchanged=True)
        if guard == "unconfirmed_buy"
        else _PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4}))
    )
    _make_fake_purchase(
        monkeypatch,
        receipts=[receipt],
        late_receipts=[None],
        on_run=on_buy_run,
        money_box=money_box,
    )

    # 屏蔽阶段 C 以便专门观察采购中即时使用守卫
    orig_auto_equip = ctrl._auto_equip_remaining
    ctrl._auto_equip_remaining = lambda *a, **kw: orig_auto_equip(*a, **kw) if kw.get("only_slot") is not None else 0
    ctrl.inspect_point_via_detail = Mock(side_effect=AssertionError("采购中定向使用不应额外盲点详情查名"))
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])

    ctrl.execute_rest_turn(
        object(),
        device,
        {**CFG, "dry_run": (guard == "dry_run"), "auto_ready": False,
         "max_actions_per_round": (1 if guard == "promo_conflict" else 2)},
    )

    assert not device.swipes
    assert not device.clicks
    if guard == "equip_locked":
        assert "equip_bag" in ctrl._override_locked_fields
        assert "equip_bag" in brain._override_locked_fields
    if guard in ("auto_equip_off", "paused", "overlay_visible", "battle_conflict", "promo_conflict", "no_legal_target"):
        assert ctrl._inspected_equip_cache[4].name == "寻呼模块"


@pytest.mark.parametrize("case", ["hidden_inferred", "slot_vanished", "slot_occluded", "slot_item_mismatch"])
def test_midshop_skips_inferred_missing_occluded_or_mismatched_slot_without_touching_others(game, monkeypatch, case):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    shield_spec = brain.env.catalog.equipments["坚守盾牌"]
    brain.env.equip_bag = [EquipInst(spec=shield_spec, elite=False)]
    ctrl._inspected_equip_cache[3] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank", elite=0)
    ctrl._equip_inspect_status[3] = "confirmed"

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    card_rec = ShopSlotReading(slot=0, name="简易通讯机", kind="equipment", bought=False, price=2, confidence=1.0)
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4, money=money_box["money"], remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_rec}
        )
    )

    slots_live = [3]

    def on_buy_run(purchase, rc):
        if case == "hidden_inferred":
            # 遮挡推算：视觉只见原来的格#3
            slots_live[:] = [3]
        elif case == "slot_vanished":
            # 购买回执曾看到格#4，但随后现扫时格#4已消失，只剩格#3普通装备
            slots_live[:] = [3]
        elif case == "slot_occluded":
            slots_live[:] = [4, 3]
        elif case == "slot_item_mismatch":
            slots_live[:] = [4, 3]

    if case == "slot_occluded":
        def fake_scan(image, **kw):
            return [
                EquipSlotReading(slot=4, occupied=False, occluded=True),
                EquipSlotReading(slot=3, occupied=True, occluded=False),
            ]
        ctrl.vision.scan_equip_slots = Mock(side_effect=fake_scan)
        # 恢复默认 detect_occupied_equip_slots 以启用 scan_equip_slots 遮挡判定
        ctrl.vision.__dict__.pop("detect_occupied_equip_slots", None)
    else:
        ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: list(slots_live)

    rc = (
        _PurchaseReceipt(confirmed=True, debit=True, new_slot=None, occupied=frozenset({3}))
        if case == "hidden_inferred"
        else _PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4, 3}))
    )
    _make_fake_purchase(monkeypatch, receipts=[rc], on_run=on_buy_run, money_box=money_box)

    orig_try = ctrl._try_use_bought_recruitment

    def wrapped_try(*args, **kwargs):
        if case == "slot_item_mismatch" and 4 in ctrl._inspected_equip_cache:
            ctrl._inspected_equip_cache[4] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank", elite=0)
        return orig_try(*args, **kwargs)

    ctrl._try_use_bought_recruitment = wrapped_try
    orig_auto_equip = ctrl._auto_equip_remaining
    ctrl._auto_equip_remaining = lambda *a, **kw: orig_auto_equip(*a, **kw) if kw.get("only_slot") is not None else 0
    ctrl.inspect_point_via_detail = Mock(side_effect=AssertionError("条件不足时绝不能额外盲点查名"))
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert not device.swipes
    assert not device.clicks
    assert ctrl._inspected_equip_cache[3].name == "坚守盾牌"


@pytest.mark.parametrize("normal_item", ["坚守盾牌", "人事部文档"])
def test_midshop_normal_equipment_and_hr_document_keep_existing_timing(game, monkeypatch, normal_item):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    price = int(brain.env.catalog.equipments[normal_item].price)
    card_eq = ShopSlotReading(slot=0, name=normal_item, kind="equipment", bought=False, price=price, confidence=1.0)
    slots_live: list[int] = []

    def on_buy_run(purchase, rc):
        slots_live[:] = [4]

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: list(slots_live)
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4, money=money_box["money"], remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_eq}
        )
    )
    _make_fake_purchase(
        monkeypatch,
        receipts=[_PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4}))],
        on_run=on_buy_run,
        money_box=money_box,
    )

    auto_equip_spy = Mock(return_value=0)
    ctrl._auto_equip_remaining = auto_equip_spy
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    # 仅在阶段 C 被调用（only_slot=None），采购中绝不提前触发普通装备或人事部文档
    assert all(c.kwargs.get("only_slot") is None for c in auto_equip_spy.call_args_list)
    assert not device.swipes


def test_midshop_recruitment_preserves_manual_shop_lock(game, monkeypatch):
    ctrl, brain, device = game
    _visible_frame(device)
    brain.env.level = 6
    focus_bond, low_focus_op, _ = _find_focus_and_other_ops(brain)
    brain.focus_faction = focus_bond
    brain.env.focus_faction = focus_bond
    brain.env.board.clear()
    _setup_board_unit(ctrl, brain, (2, 2), low_focus_op)

    ctrl._override_locked_fields.add("shop")
    brain._override_locked_fields.add("shop")
    eq_spec = brain.env.catalog.equipments["人事部记录"]
    brain.env.shop[0].kind = "equipment"
    brain.env.shop[0].name = "人事部记录"
    brain.env.shop[0].tier = eq_spec.tier
    brain.env.shop[0].price = eq_spec.price
    brain.env.shop[0].eq_spec = eq_spec
    brain.env.shop[0].bought = False

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    money_box = {"money": 10}
    bought_rec = {"done": False}
    card_rec = ShopSlotReading(slot=0, name="人事部记录", kind="equipment", bought=False, price=3, confidence=1.0)
    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [] if (not bought_rec["done"] or device.swipes) else [4]
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4, money=money_box["money"], remaining_deploy=7, raw_ready="准备就绪", shop_cards={0: card_rec}
        )
    )
    _make_fake_purchase(
        monkeypatch,
        receipts=[_PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4}))],
        on_run=lambda p, rc: bought_rec.__setitem__("done", True),
        money_box=money_box,
    )
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START, 1.0), (ACT_END_TURTLE, 1.0)])

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 2})

    assert len(device.swipes) == 1
    assert "shop" in ctrl._override_locked_fields
    assert "shop" in brain._override_locked_fields
