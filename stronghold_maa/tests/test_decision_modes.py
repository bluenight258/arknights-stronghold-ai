"""Contract for direct ONNX outputs, opt-in rule assistance and live safety."""
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from test_live_guards import CFG, game, screen
from agent.decision import ASSISTED, MODEL, DecisionUnavailable, infer_legal
from agent.onnx_brain import OnnxStrongholdBrain, route_decision_mode
from env import (
    ACT_BUY_START, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE,
    ACT_PICK_STRAT_START, ACT_PLACE_START, ACT_UPGRADE, STRAT_META, UnitInst,
    V8_NUM_ACTIONS, V8_OBS_DIM,
)


class Scores:
    """Return unmasked scores so the adapter must enforce legality itself."""

    def __init__(self, *ranking):
        self.ranking = ranking
        self.calls = []
        self.picks = []

    def run(self, outputs, feed):
        mask = feed["action_mask"].copy()
        self.calls.append((feed["obs"].copy(), mask))
        scores = np.arange(mask.size, dtype=np.float32)[None, :]
        for i, action in enumerate(self.ranking):
            scores[0, action] = 100 - i
        legal = np.flatnonzero(mask[0])
        self.picks.append(int(legal[np.argmax(scores[0, legal])]))
        return scores, np.array([[0.375]], np.float32)


def direct(*ranking, tiles=True):
    brain = OnnxStrongholdBrain(brain_mode="onnx", avoid_covenants=["维多利亚"])
    brain.session = Scores(*ranking)
    if tiles:
        brain.model_obs_dim = V8_OBS_DIM
        brain.model_num_actions = V8_NUM_ACTIONS
    brain._sync_env_v7_mode()
    brain.env.in_strategy_pick = False
    brain.env.money = 30
    brain.env.round_num = 6
    brain._refresh_wave_preview(6)
    return brain


def test_mode_is_explicit_and_hybrid_engines_cannot_masquerade_as_direct():
    assert route_decision_mode("onnx", "models/best.onnx") == MODEL
    assert route_decision_mode("onnx", "models/best.onnx", "assisted") == ASSISTED
    assert route_decision_mode("onnx", "pivot_solo") == ASSISTED
    assert route_decision_mode("onnx", "alphaark") == ASSISTED
    for name in ("rule", "teacher", "nana", "astra"):
        assert route_decision_mode(name, "rule:auto") == ASSISTED
    for invalid in ("", "autorewrite", {}, 42):
        with pytest.raises(ValueError):
            route_decision_mode("onnx", "models/best.onnx", invalid)
    with pytest.raises(ValueError):
        route_decision_mode("onnx", "pivot_coop", MODEL)


def test_direct_bypasses_free_upgrade_preset_and_teacher_without_faking_obs():
    brain = direct(ACT_END_BALANCED, ACT_UPGRADE)
    brain.env.upgrade_cost = 0
    brain.set_custom_preset({"units": [{"name": "伊桑", "col": 1, "row": 1}]})
    brain.set_avoid_covenants(["维多利亚"])
    assert brain.model_only and brain.custom_preset is None and not brain.avoid_covenants
    assert not brain.auto_flip_ethan and not brain.enable_lookahead_placement
    brain.teacher = Mock()
    expected_obs = brain._build_model_obs().copy()
    expected_mask = brain.env.action_mask().copy()
    assert expected_mask[ACT_UPGRADE] and expected_mask[ACT_END_BALANCED]
    assert brain.predict_action() == (ACT_END_BALANCED, 0.375)
    assert brain.last_decision["model_action"] == brain.last_decision["action"] == ACT_END_BALANCED
    assert brain.last_decision["decision_mode"] == MODEL
    assert not brain.teacher.method_calls
    assert brain.predict_live_action({ACT_END_BALANCED})[0] == ACT_UPGRADE
    assert brain.last_decision["blocked"] == [ACT_END_BALANCED]
    assert not brain.session.calls[-1][1][0, ACT_END_BALANCED]
    np.testing.assert_array_equal(brain.session.calls[-1][0][0], expected_obs)
    np.testing.assert_array_equal(brain.env.action_mask(), expected_mask)


@pytest.mark.parametrize("failure", ["missing", "error", "empty", "shape", "scores", "value", "masked"])
def test_invalid_inference_cannot_issue_a_substitute_action(failure):
    session = Mock()
    mask = np.array([True, False, True])
    logits = np.array([[2., 7., 3.]])
    value = np.array([1.])
    if failure == "missing":
        session = None
    elif failure == "error":
        session.run.side_effect = RuntimeError("broken")
    elif failure == "empty":
        mask[:] = False
    elif failure == "shape":
        logits = logits[:, :2]
    elif failure == "scores":
        logits[0, 2] = np.nan
    elif failure == "value":
        value[0] = np.inf
    elif failure == "masked":
        logits[0, mask] = -1e9
    if session is not None:
        session.run.return_value = logits, value
    with pytest.raises(DecisionUnavailable):
        infer_legal(session, np.zeros(3), mask, 3)


def test_direct_opening_obeys_model_and_restores_candidates():
    brain = direct(ACT_PICK_STRAT_START + 1)
    offered = list(STRAT_META)[:3]
    old = brain.env.strategy_candidates
    assert brain.predict_opening_strategy(offered, preferred_ids=(offered[0],)) == (offered[1], 0.375)
    assert brain.env.strategy_candidates is old and not brain.env.in_strategy_pick
    with pytest.raises(DecisionUnavailable):
        brain.predict_opening_strategy(["not_modelled"])


def test_tile_logits_survive_boss_wave_and_unknown_locks(monkeypatch):
    brain = direct()
    env = brain.env
    env.map_data = env.catalog.maps["m05"]
    env.round_num = 15
    brain._refresh_wave_preview(15)
    env.board = [UnitInst(env.catalog.operators[n], elite=False) for n in ("凯瑟琳", "慕斯", "澄闪")]
    env.bench = []
    brain._override_locked_fields.update(("board", "bench"))
    blocked = next(iter(env.map_data.tiles))
    monkeypatch.setattr(brain, "_plan_boss_push_with_locks", Mock(side_effect=AssertionError("boss rule")))
    plan = brain.plan_board_deployment("boss_push", locked_board={blocked: "", (99, 99): ""},
                                      enable_lookahead=True)
    assert len(plan) == len(brain.session.picks) == 3
    assert [(p.col, p.row) for p in plan] == [
        ((a - ACT_PLACE_START) % 7, (a - ACT_PLACE_START) // 7) for a in brain.session.picks
    ]
    assert blocked not in {(p.col, p.row) for p in plan}
    assert all(p.unit.name != "__LOCKED_UNKNOWN__" for p in plan)
    assert not env.in_placement_phase
    brain._facing_policy = Mock()
    brain._facing_policy.orient.side_effect = RuntimeError("invalid heading")
    with pytest.raises(DecisionUnavailable, match="朝向"):
        brain.plan_board_deployment("balanced", locked_board={blocked: ""})
    assert not env.in_placement_phase


@pytest.mark.parametrize("observed", [None, 1, 3])
def test_missing_or_conflicting_classic_price_pauses_without_replacing_action(game, monkeypatch, observed):
    from agent.main import _AutoInputStopped

    ctrl, _, _ = game
    brain = direct(ACT_BUY_START)
    st = screen(classic_ui_scale=0.9)
    st.shop_cards[0].price = observed
    monkeypatch.setattr(ctrl, "_shop_price", lambda *a, promo: 0 if promo else 2)
    with pytest.raises(_AutoInputStopped, match="经典价签"):
        ctrl._payment_price(brain, st, 0)
    assert ctrl.read_manual_control()["paused"] and not brain.session.calls
    st.shop_cards[0].price = 2
    assert ctrl._payment_price(brain, st, 0) == 2
    st.in_promo_pick = True
    st.shop_cards[0].price = None
    assert ctrl._payment_price(brain, st, 0) == 0


@pytest.mark.parametrize("mode", [None, "model", "unknown"])
def test_invalid_selection_does_not_replace_workbench_edits(tmp_path, mode, monkeypatch):
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    config = {"brain": "onnx", "model_path": "models/missing.onnx", "decision_mode": mode}
    monkeypatch.setattr("subprocess.Popen", Mock(side_effect=AssertionError("process launched")))
    ok, reason = web.start_task({**config, "mode": "dry"})
    assert not ok and ("决策模式" if mode == "unknown" else "未找到选定") in reason
    ok, _, _ = web.apply_ai_memory_patch({"patch": {"ocr": {"money": 3}}})
    assert ok
    before = web.override_file.read_bytes()
    ok, status, data = web.apply_ai_memory_patch({
        "patch": {"ocr": {"money": 12}}, "trigger_predict": True, "predict_config": config,
    })
    assert not ok and status == 409 and not data.get("saved")
    assert web.override_file.read_bytes() == before


def test_prediction_failure_reports_already_saved_correction(tmp_path, monkeypatch):
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    ctrl = web._get_or_create_shadow_controller()
    brain = ctrl._get_brain("rule", "rule:auto")
    monkeypatch.setattr(web, "_resolve_predict_brain", lambda *a: brain)
    monkeypatch.setattr(brain, "predict_action", Mock(side_effect=DecisionUnavailable("模型输出异常")))
    ok, status, data = web.apply_ai_memory_patch({
        "patch": {"ocr": {"money": 12}}, "trigger_predict": True,
    })
    assert not ok and status == 409 and data["saved"] and data["ai_memory"]
    assert web.override_file.is_file() and "模型输出异常" in data["error"]


def test_classic_detail_cannot_clear_bench_or_force_a_sale(game, monkeypatch):
    ctrl, _, device = game
    ctrl.live_bench_slots = [(0, "截云")]
    monkeypatch.setattr(ctrl.vision, "read_state", lambda *a, **kw: screen(classic_ui_scale=1.0))
    monkeypatch.setattr(ctrl.vision, "has_detail_panel", lambda *_a: True)
    result = ctrl.execute_rest_turn(object(), device, CFG)
    assert "详情仍遮挡整备区" in result["reason"] and result["gestures"] == 0
    assert ctrl.live_bench_slots == [(0, "截云")]
    assert ctrl.read_manual_control()["paused"]


def test_interrupted_direct_turn_never_clicks_ready_or_fallback(game, monkeypatch):
    ctrl, _, device = game
    def fail(*args):
        raise DecisionUnavailable("missing action")
    monkeypatch.setattr(ctrl, "_run_rest_turn", fail)
    monkeypatch.setattr(ctrl, "_finish_unattended", Mock(side_effect=AssertionError("forced ready")))
    result = ctrl.execute_rest_turn(object(), device, {**CFG, "brain": "onnx", "auto_recover": True,
                                    "model_path": "models/best.onnx", "decision_mode": MODEL})
    assert result["gestures"] == 0 and "missing action" in result["reason"]
    assert ctrl.read_manual_control()["paused"] and not ctrl._unattended


def test_preview_uses_model_posture_and_preserves_current_state(game):
    ctrl, _, _ = game
    brain = direct(ACT_END_FRONTPUSH, tiles=False)
    original = brain.env.money
    result = ctrl._preview_rest_turn(brain, screen(), posture="blue_turtle", ui_scale=1,
                                     max_steps=4, blocked=set())
    assert result["posture"] == "front_push"
    assert result["gestures"] == 0 and brain.env.money == original
    assert ctrl._model_posture(ACT_END_TURTLE) == "blue_turtle"
    assert ctrl._model_posture(ACT_END_BALANCED) == "balanced"


def test_cache_separates_modes_and_real_logits_match_exactly(game, tmp_path):
    pytest.importorskip("onnxruntime")
    from policy_fixture import policy_bytes

    ctrl, _, _ = game
    model = tmp_path / "policy.onnx"
    model.write_bytes(policy_bytes(V8_OBS_DIM, V8_NUM_ACTIONS))
    assisted = ctrl._get_brain("onnx", str(model), decision_mode=ASSISTED)
    brain = ctrl._get_brain("onnx", str(model))
    assert assisted is not brain and not assisted.model_only and brain.model_only
    assert brain.session is not None
    brain.env.in_strategy_pick = False
    brain.env.money = 20
    obs = brain._build_model_obs()
    legal = brain.env.action_mask()[:brain.model_num_actions]
    blocked = {ACT_BUY_START}
    mask = legal.copy()
    mask[ACT_BUY_START] = False
    logits, score = brain.session.run(None, {"obs": obs[None, :], "action_mask": mask[None, :]})
    expected = int(np.argmax(np.where(mask, logits[0], -np.inf)))
    assert brain.predict_live_action(blocked) == (expected, float(score.item()))


def test_equipment_role_mapping_excludes_items_full_and_unknown(game, monkeypatch):
    from agent.vision import DetailPanelReading
    from recruitment import TARGET_ITEMS

    ctrl, _, _ = game
    brain = direct(ACT_END_BALANCED)
    specs = list(brain.env.catalog.operators.values())
    ranged = next(s for s in specs if not s.is_healer and not s.is_melee and s.n_atk > 0)
    tank = next(s for s in specs if s.is_melee and s.n_block >= 2 and not s.is_healer)
    healer = next(s for s in specs if s.is_healer)
    ctrl.board_unit_records = {
        (0, 0): "未知", (1, 1): ranged.name, (2, 2): healer.name, (3, 3): tank.name,
        (4, 3): tank.name, (5, 3): ranged.name,
    }
    ctrl.board_unit_meta = {(4, 3): {"equips": ["甲", "乙"]}, (5, 3): {"is_summon": True}}
    monkeypatch.setattr(ctrl, "_select_equip_targets", Mock(side_effect=AssertionError("装备优先名单")))
    assert ctrl._model_equip_targets(brain, to_tank=True) == [((3, 3), tank.name)]
    ctrl.board_unit_meta[(3, 3)] = {"equips": ["甲", "乙"]}
    assert ctrl._model_equip_targets(brain, to_tank=True) == []
    assert ctrl._model_equip_targets(brain, to_tank=False) == [((1, 1), ranged.name)]
    ctrl._inspected_equip_cache = {
        0: DetailPanelReading(next(iter(TARGET_ITEMS)), "equipment", 1),
        1: DetailPanelReading("坚守盾牌", "equipment", 1),
    }
    assert ctrl._model_equipment_slots([0, 1, 2]) == [1, 2]


def test_interface_mode_visible_to_every_automation_route():
    import json

    root = Path(__file__).resolve().parents[1]
    package = json.loads((root / "interface.json").read_text(encoding="utf-8"))
    mode = package["option"]["ONNX 决策模式"]
    assert mode["default_case"] == mode["cases"][0]["name"] == "AI 原始决策"
    nodes = package["option"]["决策大脑"]["cases"][1]["pipeline_override"].keys()
    for case, key in zip(mode["cases"], (MODEL, ASSISTED), strict=True):
        assert case["pipeline_override"].keys() == nodes
        assert all(node["custom_action_param"] == {"decision_mode": key}
                   for node in case["pipeline_override"].values())
    for task in package["task"]:
        assert ("决策大脑" in task.get("option", [])) == ("ONNX 决策模式" in task.get("option", []))


def test_direct_promo_pick_opens_bench_sell_when_live_hand_full_blocks_all_promo_buys(game):
    from agent.vision import ShopSlotReading
    from env import ACT_SELL_START

    ctrl, _, _ = game
    brain = direct(ACT_SELL_START + 1, ACT_SELL_START)
    env = brain.env
    env.bench = [
        UnitInst(env.catalog.operators["慕斯"], elite=False),
        UnitInst(env.catalog.operators["地灵"], elite=False),
    ]
    st = screen(
        round_num=10,
        money=8,
        in_promo_pick=True,
        hand_full=True,
        shop_cards={
            3: ShopSlotReading(slot=3, name="夜莺", kind="operator", price=0),
            4: ShopSlotReading(slot=4, name="山", kind="operator", price=0),
            5: ShopSlotReading(slot=5, name="森蚺", kind="operator", price=0),
        },
    )
    brain.sync_live_state(st)
    blocked = ctrl._unavailable_buys(brain, st)
    assert blocked == {ACT_BUY_START + 3, ACT_BUY_START + 4, ACT_BUY_START + 5}
    act, val = brain.predict_live_action(blocked)
    assert act == ACT_SELL_START + 1 and val == 0.375
    assert brain.last_decision["model_action"] == ACT_SELL_START + 1
    # 若整备区也无合法卖牌（全部被屏蔽或整备为空），仍必须 fail-closed 抛 DecisionUnavailable
    with pytest.raises(DecisionUnavailable):
        brain.predict_live_action(blocked | {ACT_SELL_START, ACT_SELL_START + 1})


def test_equip_replace_dismissed_marks_cell_full_and_skips_repeat_target(game, monkeypatch):
    from agent.vision import DetailPanelReading
    from env import ACT_EQUIP_DPS, EquipInst

    ctrl, _, device = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "auto_equip": True})
    brain = direct(ACT_EQUIP_DPS, ACT_END_BALANCED)
    brain.begin_rest_turn(13)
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
    assert ctrl._model_equip_targets(brain, to_tank=False)[0][0] == (2, 1)

    drag_targets = []
    def fake_drag(context, controller, actor, slot, target, slots, **kwargs):
        drag_targets.append(target)
        if target == (2, 1):
            ctrl._last_equip_replace_dismissed = True
            return device.image, [0]
        ctrl._last_equip_replace_dismissed = False
        return device.image, []

    monkeypatch.setattr(ctrl, "_checked_equip_drag", fake_drag)
    monkeypatch.setattr(ctrl, "_scan_equip_slots_safe", lambda *a, **kw: [0] if len(drag_targets) < 2 else [])
    monkeypatch.setattr(ctrl, "_get_brain", lambda *a, **kw: brain)
    monkeypatch.setattr(ctrl.vision, "read_state", lambda *a, **kw: screen(round_num=13, money=0))
    monkeypatch.setattr(ctrl, "_verify_turn_money", lambda *a, **kw: 0)
    monkeypatch.setattr(ctrl, "_recover_missing_roster", lambda *a, **kw: False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    res = ctrl.execute_rest_turn(
        object(),
        device,
        {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL, "auto_ready": False},
    )
    assert drag_targets == [(2, 1), (1, 2)]
    assert (2, 1) in ctrl._confirmed_full_equip_cells
    assert ctrl._model_equip_targets(brain, to_tank=False) == [((1, 2), second_dps.name)]
    assert not ctrl.read_manual_control()["paused"] and res["gestures"] >= 0


def test_model_only_receipt_full_does_not_abort_shop_loop_as_unchanged(game, monkeypatch):
    from agent.main import _PurchaseReceipt, _ShopPurchase
    from agent.vision import ShopSlotReading
    from env import ACT_REFRESH

    ctrl, _, device = game
    brain = direct(ACT_BUY_START, ACT_REFRESH, ACT_END_BALANCED)
    st0 = screen(
        round_num=14,
        money=3,
        hand_full=True,
        shop_cards={0: ShopSlotReading(slot=0, name="伪装服", kind="equipment", price=1)},
    )
    st1 = screen(
        round_num=14,
        money=2,
        hand_full=True,
        shop_cards={0: ShopSlotReading(slot=0, name="源石溶剂", kind="equipment", price=1)},
    )
    st2 = screen(round_num=14, money=0, hand_full=True, shop_cards={})
    seq = iter([st0, st0, st1, st1, st2, st2])
    cur_st = {"v": st0}

    def read_st(*a, **kw):
        cur_st["v"] = next(seq, st2)
        return cur_st["v"]

    monkeypatch.setattr(ctrl, "_get_brain", lambda *a, **kw: brain)
    monkeypatch.setattr(ctrl.vision, "read_state", read_st)
    monkeypatch.setattr(ctrl, "_verify_turn_money", lambda *a, **kw: cur_st["v"].money)
    monkeypatch.setattr(ctrl, "_recover_missing_roster", lambda *a, **kw: False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())
    monkeypatch.setattr(
        _ShopPurchase,
        "run",
        lambda self: _PurchaseReceipt(False, False, None, set(), True, full=True),
    )

    res = ctrl.execute_rest_turn(
        object(),
        device,
        {**CFG, "brain": "onnx", "model_path": "models/best.onnx", "decision_mode": MODEL,
         "auto_ready": False, "max_actions_per_round": 10},
    )
    assert not ctrl.read_manual_control()["paused"]
    assert any("结束休整" in act for act in res["actions"])


def test_apply_shadow_action_promo_sell_preserves_promo_shop_and_sells_bench(game):
    from agent.vision import ShopSlotReading
    from env import ACT_SELL_START

    ctrl, _, _ = game
    brain = direct(ACT_SELL_START + 1, ACT_SELL_START)
    env = brain.env
    env.board = []
    env.bench = [
        UnitInst(env.catalog.operators["慕斯"], elite=False),
        UnitInst(env.catalog.operators["地灵"], elite=False),
    ]
    st = screen(
        round_num=10,
        money=8,
        in_promo_pick=True,
        hand_full=True,
        shop_cards={
            3: ShopSlotReading(slot=3, name="夜莺", kind="operator", price=0),
            4: ShopSlotReading(slot=4, name="山", kind="operator", price=0),
            5: ShopSlotReading(slot=5, name="森蚺", kind="operator", price=0),
        },
    )
    brain.sync_live_state(st)
    assert env.in_promo_shop is True
    assert not bool(env.action_mask()[ACT_SELL_START + 1])

    blocked = ctrl._unavailable_buys(brain, st)
    act, _ = brain.predict_live_action(blocked)
    assert act == ACT_SELL_START + 1

    brain.apply_shadow_action(act)
    assert env.in_promo_shop is True
    assert [u.spec.name for u in env.bench] == ["慕斯"]
    assert [u.spec.name for u in env.board] == []
    assert env.shop[3].bought is False
    assert "action_mask" not in env.__dict__


def test_bloodwolf_four_extra_strategies_whitelisted_in_onnx_brain():
    brain = direct(ACT_END_BALANCED)
    for sid in ("band_harold", "band_damaztic", "band_bond", "band_pepe"):
        brain.set_strategy(sid)
        assert brain.env.strategy_id == sid
        assert brain.env.in_strategy_pick is False

        brain.env.strategy_id = ""
        brain._override_locked_fields.clear()
        brain.apply_memory_override({"strategy_id": sid})
        assert brain.env.strategy_id == sid
        assert "strategy_id" in brain._override_locked_fields
        obs = brain.env.get_obs()
        assert obs.ndim == 1 and obs.size > 0


def test_stronghold_json_omits_hardcoded_max_actions_per_round():
    import json

    pipe_path = Path(__file__).resolve().parents[1] / "resource" / "base" / "pipeline" / "stronghold.json"
    pipe = json.loads(pipe_path.read_text(encoding="utf-8"))
    for node_name in ("Stronghold_ExecuteRestTurn", "Stronghold_ExecuteSingleTurn"):
        assert "max_actions_per_round" not in pipe[node_name]["custom_action_param"]

