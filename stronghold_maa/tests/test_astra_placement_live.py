"""Pure-rule placement through the live API, without a device or weights."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from agent.onnx_brain import (
    OnnxStrongholdBrain, TacticalPlacer, UnitInst, compute_attack_cells, plan_astra_placement, plan_nana_wave_full,
)
from test_live_guards import game as live_game  # noqa: F401  # pytest 离线设备夹具
from astra_rules import AstraRulePolicy


@pytest.fixture
def brain(request):
    b = OnnxStrongholdBrain(brain_mode=getattr(request, "param", "astra"))
    env = b.env
    env.map_data = env.catalog.maps["m05"]
    env.round_num = 14
    b._refresh_wave_preview(14)
    env.board = [UnitInst(env.catalog.operators[n], elite=False)
                 for n in ("慕斯", "凯瑟琳", "水灯心", "白铁", "涤火杰西卡")]
    env.bench = [UnitInst(env.catalog.operators["银灰"], elite=False)]
    b._override_locked_fields.update(("board", "bench"))
    b.lookahead_trials = 4
    return b


def test_astra_only_does_not_call_model_or_mutate_board(brain):
    env = brain.env
    old_board, old_bench = env.board, env.bench
    before = (list(old_board), list(old_bench), env.rng.getstate(), env._combat_rng.getstate())
    assert brain.session is None and isinstance(brain.teacher, AstraRulePolicy)
    plan = brain.plan_board_deployment("boss_push")
    assert len(plan) == len(env.board)
    assert plan == brain.plan_board_deployment("boss_push")
    assert env.board is old_board and env.bench is old_bench
    assert before == (env.board, env.bench, env.rng.getstate(), env._combat_rng.getstate())
    assert "gpt6.3Astra规则脚本" in brain.last_lookahead_note


def test_lock_unknown_occupants_and_existing_facing(brain):
    env = brain.env
    current = brain.plan_board_deployment()
    first, other = current[:2]
    first = replace(first, facing="left")
    env.last_placement = TacticalPlacer.summarize_placements(env.map_data, [first])
    lock = {(first.col, first.row): first.unit.name, (other.col, other.row): "未知干员"}
    plan = brain.plan_board_deployment(locked_board=lock)
    assert len(plan) == len(current)
    assert plan[0].unit.name == first.unit.name
    assert plan[0].facing == "left" and (plan[0].col, plan[0].row) == (first.col, first.row)
    assert plan[0].attack_cells == compute_attack_cells(first.col, first.row, first.unit.range_offsets, "left")
    assert len({(p.col, p.row) for p in plan}) == len(plan)
    assert (other.col, other.row) not in {(p.col, p.row) for p in plan}


def test_custom_preset_and_conflicting_locks(brain):
    first = brain.plan_board_deployment()[0]
    cell = (first.col, first.row)
    brain.set_custom_preset({"lock_positions": True, "units": [
        {"name": first.unit.name, "col": first.col, "row": first.row, "facing": "up"},
    ]})
    pinned = brain.plan_board_deployment()
    assert (pinned[0].col, pinned[0].row, pinned[0].facing) == (*cell, "up")
    taken = brain.plan_board_deployment(locked_board={cell: "未识别"})
    assert cell not in {(p.col, p.row) for p in taken}
    moved = next((p.col, p.row) for p in taken if p.unit.name == first.unit.name)
    actual = brain.plan_board_deployment(locked_board={moved: first.unit.name})
    assert [(p.col, p.row) for p in actual if p.unit.name == first.unit.name] == [moved]


def test_no_search_and_full_occupancy(brain):
    with patch("astra_placement.simulate_wave_combat", side_effect=AssertionError("应跳过试摆")):
        assert brain.plan_board_deployment(enable_lookahead=False)
        assert brain.plan_board_deployment(lookahead_trials=0)
        assert not brain.plan_board_deployment(locked_board={c: "未知" for c in brain.env.map_data.tiles})


def test_explicit_focus_and_coop_are_not_overridden(brain):
    brain.set_focus_faction("炎")
    assert brain.teacher._solo_target(brain.env) is None
    other = OnnxStrongholdBrain(brain_mode="astra", difficulty_mode="mode_multi_abyss")
    assert not isinstance(other.teacher, AstraRulePolicy)


def test_cache_tracks_occupancy_hp_and_enemy_intel(brain):
    with patch("agent.onnx_brain.plan_astra_placement", wraps=plan_astra_placement) as plan:
        first = brain.plan_board_deployment()
        assert plan.call_args.kwargs["uncertain"]
        assert first == brain.plan_board_deployment()
        assert plan.call_count == 1
        brain.env.hp -= 1
        brain.plan_board_deployment()
        assert plan.call_count == 2
        brain.env.board[0].elite = True
        brain.plan_board_deployment()
        assert plan.call_count == 3
        cell = (first[0].col, first[0].row)
        brain.plan_board_deployment(locked_board={cell: first[0].unit.name})
        assert plan.call_count == 4
        brain._refresh_wave_preview(14, "enemy_9013_acstmk")
        brain.plan_board_deployment()
        assert not plan.call_args.kwargs["uncertain"]
        assert plan.call_count == 5
        brain._refresh_wave_preview(14, "unknown_id")
        brain.plan_board_deployment()
        assert plan.call_args.kwargs["uncertain"]
        assert plan.call_count == 6


def test_astra_is_independent_from_legacy_and_ignores_model_selection():
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController()
    old = core._get_brain("teacher", "rule:auto")
    assert core._get_brain("rule", "rule:auto") is old
    assert old.brain_mode == "rule" and not isinstance(old.teacher, AstraRulePolicy)
    assert old.lookahead_trials == 16 and old.active_engine_name.startswith("RulePolicy(")
    with patch.object(OnnxStrongholdBrain, "_try_load_onnx", side_effect=AssertionError("Astra 不加载模型")):
        new = core._get_brain("astra", "models/coop/yan_v7_sb.onnx")
        assert new is not old and new.focus_faction is None
        assert new.env.difficulty_mode == "mode_single_20"
        assert new is core._get_brain("astra", "astra:auto")
        assert new.active_engine_name == "gpt6.3Astra规则脚本"
        assert new.session is None and new.pivot_mode is None and new.lookahead_trials == 72
        specialist = core._get_brain("astra", "astra:炎")
        assert specialist is not new and specialist.focus_faction == "炎"
        assert specialist is core._get_brain("astra", "astra:auto", focus_faction="炎")
        assert core._get_brain("rule", "rule:auto") is old
        assert core._normalize_brain_mode("other") == "onnx"


@pytest.mark.parametrize("brain", ["astra", "nana"], indirect=True)
def test_controller_keeps_unnamed_tiles_summons_and_manual_locks(brain):
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController()
    first, second, third = brain.plan_board_deployment()[:3]
    core.occupied_board_cells = {(first.col, first.row), (third.col, third.row)}
    core.summon_board_cells = {(second.col, second.row): "召唤物"}
    core.board_unit_records = {(third.col, third.row): third.unit.name}
    reserved = {(first.col, first.row), (second.col, second.row)}
    for reposition in (False, True):
        plan = core._plan_live_board(brain, "boss_push", reposition=reposition)
        assert not (reserved & {(p.col, p.row) for p in plan})
        assert plan[0].unit.name == third.unit.name
        assert (plan[0].col, plan[0].row) == (third.col, third.row)
    brain._override_locked_fields.discard("board")
    with patch.object(brain, "plan_board_deployment", wraps=brain.plan_board_deployment) as plan:
        core._plan_live_board(brain, "boss_push", reposition=True)
        assert set(plan.call_args.kwargs["locked_board"]) == reserved


@pytest.mark.parametrize("brain", ["astra", "nana"], indirect=True)
def test_actual_duplicate_keeps_its_elite_flag_and_facing(brain):
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController()
    original = brain.plan_board_deployment()[0]
    name = original.unit.name
    cell = (original.col, original.row)
    core.board_unit_records = {cell: name}
    core.board_unit_meta = {cell: {"name": name, "elite": False, "facing": "left"}}
    core.live_bench_slots = [(6, name)]
    core.live_bench_meta = {6: {"name": name, "elite": True}}
    board, bench = brain.env.board, brain.env.bench
    result = core._plan_live_board(brain, "blue_turtle", deploy_slots=[6])
    assert len(result) == 2 and all(p.unit.name == name for p in result)
    current, pending = result
    assert (current.col, current.row, current.facing, current.unit.elite) == (*cell, "left", False)
    assert pending.unit.elite
    assert brain.env.board is board and brain.env.bench is bench
    assert not any(u.elite for u in board + bench)
    brain.set_custom_preset({"lock_positions": True, "units": [
        {"name": name, "col": pending.col, "row": pending.row, "facing": "up"},
    ]})
    again = core._plan_live_board(brain, "blue_turtle", deploy_slots=[6])
    assert {(p.col, p.row, p.facing, p.unit.elite) for p in again} == {
        (*cell, "left", False), (pending.col, pending.row, "up", True),
    }


@pytest.mark.parametrize("brain", ["astra", "nana"], indirect=True)
def test_keeps_legal_planned_cell_and_facing_before_fallback(brain):
    from agent.main import StrongholdAgentController

    # R14 复盘 411078。普通摆渡人阻挡 2，精锐阻挡 3，旧候选器按最大值跳过封锁地面。
    brain.set_map("m11")
    name = "摆渡人"
    unit = UnitInst(brain.env.catalog.operators[name]).to_combat_spec()
    planned = TacticalPlacer.place_unit_at_cell(brain.env.map_data, unit, 5, 1, [], has_flying=False)
    assert planned and planned.is_sealed_ground
    plan = (replace(planned, facing="down"),)
    build = StrongholdAgentController._build_unit_candidate_cells
    assert build(brain, name, plan, set(), [], elite=False)[0] == (5, 1, "down")
    occupied = build(brain, name, plan, {(5, 1)}, [], elite=False)
    assert occupied and all((c, r) != (5, 1) for c, r, _ in occupied)
    high = next(cell for cell, tile in brain.env.map_data.tiles.items() if tile.is_high)
    invalid = (replace(planned, col=high[0], row=high[1]),)
    assert all((c, r) != high for c, r, _ in build(brain, name, invalid, set(), [], elite=False))


@pytest.mark.parametrize("brain", ["astra", "nana"], indirect=True)
def test_deploy_and_boss_push_distinguish_normal_and_elite_copies(brain):
    from unittest.mock import Mock
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController()
    name = "陨星"
    core.live_bench_slots = [(9, name), (6, name)]
    core.live_bench_meta = {9: {"name": name, "elite": False}, 6: {"name": name, "elite": True}}
    plan = core._plan_live_board(brain, "boss_push", deploy_slots=[9, 6])
    assert len(plan) == 2
    targets = {p.unit.elite: (p.col, p.row, p.facing) for p in plan}
    assert set(targets) == {False, True}
    for elite in (True, False):
        candidates = core._build_unit_candidate_cells(brain, name, plan, set(), [], elite=elite)
        assert candidates[0] == targets[elite]
        assert targets[not elite][:2] not in [c[:2] for c in candidates]

    # 场上遍历顺序故意与规划顺序相反，不能让第一张卡拿走另一张的目标。
    cells = [cell for cell in brain.env.map_data.tiles
             if cell not in {t[:2] for t in targets.values()} and core._operator_tile_allowed(brain, name, cell)]
    source = {cell: p.unit.elite for cell, p in zip(cells, reversed(plan))}
    core.board_unit_records = {cell: name for cell in source}
    core.occupied_board_cells = set(source)
    core.board_unit_meta = {cell: {"name": name, "elite": elite} for cell, elite in source.items()}
    actor = Mock()
    moved, _ = core._boss_reposition(actor, brain, plan, shop_expanded=True, dry_run=True)
    assert moved == 2
    for call in actor.move_board_unit.call_args_list:
        old, dest = call.args[:2], call.args[2:]
        assert dest == targets[source[old]][:2]
        assert core.board_unit_meta[dest]["elite"] == source[old]
        assert core.board_unit_meta[dest]["facing"] == targets[source[old]][2]


def test_confirmed_roster_keeps_reserve_synergies_and_excludes_bench_from_deployment(brain):
    # 云迹从整备区与场上的维娜激活奇迹，不能因此把她部署上场。
    env = brain.env
    brain.set_strategy("band_amiya")
    board = env.board = [
        UnitInst(env.catalog.operators[n], elite=True) for n in ("维娜·维多利亚", "涤火杰西卡", "慕斯")
    ]
    bench = env.bench = [UnitInst(env.catalog.operators["云迹"])]
    expected = TacticalPlacer.sort_units_for_placement(env._build_buffed_combat_units())
    assert env._covenant_counts()["奇迹"] == 2
    brain._override_locked_fields.clear()
    confirmed = [(u.spec.name, {"elite": u.elite}) for u in board]
    plan = brain.plan_board_deployment(confirmed_roster=confirmed, lookahead_trials=0)
    assert [p.unit.name for p in plan] == [u.name for u in expected]
    assert [(p.unit.atk, p.unit.hp) for p in plan] == [(u.atk, u.hp) for u in expected]
    assert env.board is board and env.bench is bench


@pytest.mark.parametrize("mode,label,engine", [
    ("astra", "gpt6.3Astra规则脚本", "gpt6.3Astra规则脚本"),
    ("nana", "奈奈纯规则脚本", "奈奈纯规则脚本(通才全阵营)"),
])
def test_preview_runs_with_no_device_and_no_model(tmp_path, mode, label, engine):
    import json
    from unittest.mock import Mock

    import numpy as np
    from agent.main import StrongholdAgentController
    from test_controller_sync import _CallbackController
    from test_preview_isolation import frame

    core = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    core.vision.read_state = Mock(return_value=frame())
    controller = _CallbackController(np.zeros((720, 1280, 3), dtype=np.uint8))
    with patch.object(OnnxStrongholdBrain, "_try_load_onnx", side_effect=AssertionError("意外加载权重")):
        result = core.execute_rest_turn(None, controller, {
            "brain": mode, "model_path": f"{mode}:auto", "strategy_id": "band_amiya",
            "map_id": "m05", "dry_run": True, "auto_ready": False,
        })
    assert result["engine"] == engine
    assert result["preview"]["placement_note"].startswith(f"[{label}]")
    assert not controller.clicks and not controller.swipes
    assert core.vision.read_state.call_count == 1
    assert core._active_brain.env.money == 4 and not core.board_unit_records
    snap = json.loads(core._state_path.read_text(encoding="utf-8"))
    assert snap["preview"] == result["preview"] and snap["preview"]["planned"]


@pytest.mark.parametrize("mode,model_path,engine", [
    ("astra", "astra:auto", "gpt6.3Astra规则脚本"),
    ("nana", "models/yan_v7_grid.onnx", "奈奈纯规则脚本(通才全阵营)"),
])
def test_single_turn_delivers_planned_cell_and_facing_to_the_drag(live_game, monkeypatch, mode, model_path, engine):
    from unittest.mock import Mock
    from agent.actions import NativeMaaActions
    from test_live_guards import screen

    core, _, device = live_game
    brain = core._get_brain(mode, f"{mode}:auto")
    slots = {9: "陨星"}
    core.live_bench_slots = list(slots.items())
    core.live_bench_meta = {9: {"name": "陨星", "elite": True}}
    core.vision.read_state = lambda *a, **kw: screen(money=0, shop_cards={}, remaining_deploy=1)
    core.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    core._repair_after_board_verify = Mock(return_value=({}, True, []))
    releases = []

    def land(self, slot, col, row, facing, **kwargs):
        releases.append((slot, kwargs["unit_name"], col, row, facing))
        slots.pop(slot)

    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", land)
    plan_fn = plan_astra_placement if mode == "astra" else plan_nana_wave_full
    planner_name = "plan_astra_placement" if mode == "astra" else "plan_nana_wave_full"
    with patch("agent.onnx_brain." + planner_name, wraps=plan_fn) as planner:
        result = core.execute_rest_turn(None, device, {
            "mode": "single", "brain": mode, "model_path": model_path,
            "strategy_id": "band_amiya", "map_id": "m04", "dry_run": False,
            "auto_ready": False, "prefer_hotkeys": False, "max_actions_per_round": 4,
        })
        assert result["engine"] == engine and planner.call_count > 0
        if mode == "astra":
            call = next(c for c in planner.call_args_list if c.args[1])
            expected = plan_astra_placement(*call.args, **call.kwargs).placed[0]
        else:
            call = next(c for c in planner.call_args_list if c.kwargs["units"])
            expected = plan_nana_wave_full(**call.kwargs)[0]
        assert expected.unit.name == "陨星" and expected.unit.elite
    assert releases == [(9, "陨星", expected.col, expected.row, expected.facing)]
    assert core.board_unit_records == {(expected.col, expected.row): "陨星"}
    assert not device.clicks and brain.session is None


def test_idle_recalculation_uses_selection_but_running_task_keeps_its_engine(tmp_path):
    import json
    from unittest.mock import Mock

    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    selection = {"brain": "astra", "focus_faction": "炎", "model_path": "astra:炎"}
    web._current_cfg = {"brain": "rule", "focus_faction": "谢拉格"}
    ok, status, response = web.apply_ai_memory_patch({
        "patch": {"ocr": {"round": 5, "money": 12}}, "trigger_predict": True,
        "predict_config": selection,
    })
    assert ok and status == 200 and response["predicted_action"]["engine"] == "gpt6.3Astra规则脚本"
    assert "predict_config" not in json.loads(web.override_file.read_text(encoding="utf-8"))
    ctrl = web._get_or_create_shadow_controller()
    assert ctrl._active_brain.focus_faction == "炎"
    assert web._current_cfg["brain"] == "rule"
    with patch.object(web, "_proc", Mock(poll=lambda: None)):
        running = web._resolve_predict_brain(ctrl, selection)
        assert running.brain_mode == "rule" and running.focus_faction == "谢拉格"


@pytest.mark.parametrize("mode", ["dry", "single", "auto"])
def test_desktop_command_and_live_pipeline_use_astra(tmp_path, monkeypatch, capsys, mode):
    import io
    import json
    from pathlib import Path
    from unittest.mock import Mock
    import run_live
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    meta = web.get_meta()
    assert {"id": "astra", "label": "gpt6.3Astra规则脚本"} in meta["brain_modes"]
    proc = Mock(stdout=io.BytesIO(), _handle=0, poll=lambda: 0, wait=lambda: 0)
    with patch("web_ui.subprocess.Popen", return_value=proc) as spawn:
        ok, message = web.start_task({
            "mode": mode, "brain": "astra", "model_path": "pivot_coop", "focus_faction": "炎",
        })
        assert ok, message
        cmd = spawn.call_args.args[0]
    assert cmd[cmd.index("--brain") + 1] == "astra"
    assert cmd[cmd.index("--model") + 1] == "astra:炎"
    assert cmd[cmd.index("--focus-faction") + 1] == "炎"
    assert web._current_cfg["model_path"] == "astra:炎"
    assert "gpt6.3Astra规则脚本" in str(web.get_status()["logs"])
    tasker = Mock(inited=True)
    tasker.post_task.return_value.succeeded = True
    monkeypatch.setattr("maa.tasker.Tasker", lambda: tasker)
    monkeypatch.setattr(run_live, "_discover_targets", lambda: ([], []))
    monkeypatch.setattr(run_live, "_connect_target", lambda *args: ("win32", object(), 0))
    monkeypatch.setattr(run_live, "_register_local_resource", lambda core: object())
    monkeypatch.setattr("sys.argv", cmd[cmd.index("--mode") - 1:])
    assert run_live.main() == 0
    assert "gpt6.3Astra规则脚本" in capsys.readouterr().out
    entry, override = tasker.post_task.call_args.args
    interface = json.loads((Path(__file__).parents[1] / "interface.json").read_text(encoding="utf-8"))
    case = next(c for c in interface["option"]["决策大脑"]["cases"] if c["name"] == "gpt6.3Astra规则脚本")
    expected = set(case["pipeline_override"])
    assert entry == ("Stronghold_AutoPlay" if mode == "auto" else "Stronghold_SingleRestTurn")
    expected = expected - {"Stronghold_ExecuteSingleTurn"} if mode == "auto" else {"Stronghold_ExecuteSingleTurn"}
    assert expected
    for node in expected:
        param = override[node]["custom_action_param"]
        assert (param["brain"], param["model_path"], param["focus_faction"]) == ("astra", "astra:炎", "炎")
        assert param["dry_run"] == (mode == "dry")
        assert case["pipeline_override"][node]["attach"]["brain"] == "astra"


def test_astra_coop_degradation_disables_astra_engine_and_placement():
    coop = OnnxStrongholdBrain(brain_mode="astra", difficulty_mode="mode_multi_abyss")
    assert not isinstance(coop.teacher, AstraRulePolicy)
    assert not coop.uses_astra_placement()
    assert coop.lookahead_trials == 16
    assert coop.active_engine_name != "gpt6.3Astra规则脚本"
    assert coop.active_engine_name.startswith("RuleTeacher(")
    env = coop.env
    env.board = [UnitInst(env.catalog.operators[n], elite=False) for n in ("慕斯", "凯瑟琳", "水灯心")]
    coop._override_locked_fields.update(("board", "bench"))
    with patch("agent.onnx_brain.plan_astra_placement", side_effect=AssertionError("联机降级不应调用 Astra 试摆")):
        plan = coop.plan_board_deployment("balanced")
    assert len(plan) == len(env.board)


@pytest.mark.parametrize("brain", ["astra", "nana"], indirect=True)
def test_illegal_locked_tile_reserves_cell_without_dropping_unit(brain):
    from combat_sim import can_place_unit_on_tile

    env = brain.env
    high_cell = next(c for c, t in env.map_data.tiles.items() if t.is_high)
    # 近战干员慕斯不能站高台：该格应按未知占位保留，但慕斯不得从布阵结果中静默丢失
    plan = brain.plan_board_deployment(locked_board={high_cell: "慕斯"}, lookahead_trials=0)
    assert len(plan) == len(env.board)
    assert high_cell not in {(p.col, p.row) for p in plan}
    assert any(p.unit.name == "慕斯" for p in plan)
    assert all(can_place_unit_on_tile(p.unit, env.map_data.tiles[(p.col, p.row)]) for p in plan)


def test_astra_banned_focus_is_cleared_only_during_opening_choice():
    br = OnnxStrongholdBrain(brain_mode="astra", focus_faction="炎")
    br.set_banned_covenants({"炎", "萨尔贡", "阿戈尔", "伊比利亚", "卡西米尔"})
    picked_sid, _ = br.predict_opening_strategy(["band_sargon", "band_victoria", "band_sarkazb"])
    assert picked_sid == "band_victoria"
    assert br.env.focus_faction == "炎"


@pytest.mark.parametrize("mode,candidate,expected", [
    ("astra", ("band_amedic", "医疗支援", "Touch", 28), "band_amedic"),
    ("nana", ("band_victoria", "备战维多利亚", "洛洛", 24), "band_victoria"),
])
def test_stale_onnx_path_cannot_override_rule_opening(tmp_path, mode, candidate, expected):
    from unittest.mock import Mock
    import numpy as np
    from agent.main import StrongholdAgentController
    from agent.vision import StrategyCandidateReading
    from test_controller_sync import _CallbackController

    core = StrongholdAgentController(preview_path=tmp_path / "pick.png")
    core._save_live_preview = Mock()
    cands = [
        StrategyCandidateReading("band_closeout", "打包速递", "拜松", 23, (300, 360), source="ocr"),
        StrategyCandidateReading(*candidate, (640, 360), source="ocr"),
        StrategyCandidateReading("band_lmlee", "老鲤", "老鲤", 22, (980, 360), source="ocr"),
    ]
    core.vision.read_strategy_pick_screen = Mock(return_value=(True, cands, (1100, 620)))
    dev = _CallbackController(np.zeros((720, 1280, 3), dtype=np.uint8))
    res = core.execute_pick_strategy(None, dev, {
        "brain": mode, "model_path": "models/yan_v7_grid.onnx", "dry_run": True,
    })
    assert res.get("picked") == expected
