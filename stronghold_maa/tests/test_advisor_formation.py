"""One physical lineup must give the overlay and layout search the same stats."""
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.battle_advisor import BattleAdvisor
from agent.onnx_brain import OnnxStrongholdBrain
from agent.packet_fast import PacketFastController
from env import EquipInst, UnitInst


@pytest.fixture
def scene():
    brain = OnnxStrongholdBrain(brain_mode="rule")
    brain.set_map("m10")
    env = brain.env
    env.strategy_id = "band_ioleta"
    env.round_num = 8
    env.layers = {"精准": 55}
    # Same operator twice, with different gear and promotion. The active brain
    # still mirrors a previous frame and must never be overwritten by prediction.
    op = env.catalog.operators["能天使"]
    other = env.catalog.operators["地灵"]
    eq = env.catalog.equipments["萨尔贡浓茶"]
    env.board, env.bench = [UnitInst(other)], [UnitInst(op)]
    gold = UnitInst(op, elite=True, equips=[EquipInst(eq, elite=True)])
    plain = UnitInst(op)
    wanted = copy(env)
    wanted.board, wanted.bench = [gold, plain], [UnitInst(other)]
    specs = {u.board_index: u for u in wanted._build_buffed_combat_units() if u.board_index >= 0}
    assert specs[0].atk != gold.to_combat_spec().atk
    cells = sorted(env.map_data.tiles)[:2]
    board = {
        cells[1]: {"name": "能天使", "elite": False, "facing": "left"},
        cells[0]: {"name": "能天使", "elite": True, "facing": "up",
                   "equip_items": [{"name": eq.name, "elite": True}]},
    }
    bench = {5: {"name": "地灵", "slot": 5}, 7: {"name": "能天使", "is_summon": True}}
    return brain, board, bench, wanted, specs


def check_formation(placed, expected):
    assert len(placed) == 2
    assert [p.facing for p in placed] == ["up", "left"]
    assert [p.unit for p in placed] == [expected[0], expected[1]]


def test_packet_panel_builds_one_snapshot_for_prediction_and_display(scene, monkeypatch):
    brain, board, bench, wanted, specs = scene
    source = Mock()
    from agent.packet_capture import PacketIngestStatus
    source.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="live")
    advisor = Mock(spec=["predict_battle"])
    advisor.predict_battle.return_value = None
    from agent.main import StrongholdAgentController
    ctrl = StrongholdAgentController()
    fast = PacketFastController(source, owner=ctrl, brain=brain, advisor=advisor)
    fast.state.round_num = 8
    fast.state.is_rest_phase = fast.state.roster_known = True
    fast.state.board_units, fast.state.bench_units = board, bench
    # The test concerns the read-only projection, not a receipt syncing the brain.
    monkeypatch.setattr(fast, "_sync_brain_from_state", lambda *a, **kw: None)
    before = brain.env.board, brain.env.bench
    fast.project_to_controller(save_snapshot=False, refresh_advisor=True)
    advisor.predict_battle.assert_called_once()
    shadow, placed = advisor.predict_battle.call_args.args
    check_formation(placed, specs)
    assert placed is ctrl._last_planned_units
    assert shadow is not brain.env
    assert shadow.board == wanted.board and shadow.bench == wanted.bench
    assert brain.env.board is before[0] and brain.env.bench is before[1]
    assert [x.spec.name for x in before[0]] == ["地灵"]


def test_ocr_panel_and_precooked_formation_do_not_double_team_buffs(scene, monkeypatch):
    brain, board, _, wanted, specs = scene
    advisor = BattleAdvisor()
    # OCR supplies the same item as a name with the promotion suffix.
    row = board[min(board)]
    row["equips"] = [row.pop("equip_items")[0]["name"] + "★"]
    ctrl = SimpleNamespace(live_bench_slots=[(5, "地灵")], live_bench_meta={}, live_bench_summon_slots=set())
    seen = []
    original = advisor._cache_fingerprint

    def observe(env, placed, *args, **kwargs):
        seen.append((env, placed))
        return original(env, placed, *args, **kwargs)

    monkeypatch.setattr(advisor, "_cache_fingerprint", observe)
    pred = advisor.predict_battle(brain.env, board, live_state=ctrl, seed_count=1)
    shadow, placed = seen[0]
    check_formation(placed, specs)
    assert shadow is not brain.env and shadow.board == wanted.board and shadow.bench == wanted.bench
    assert advisor.predict_battle(wanted, placed, live_state=ctrl, seed_count=1) == pred
    assert seen[-1][0] is wanted and seen[-1][1] == placed


@pytest.mark.parametrize("case", ["reverse", "automatic-ally", "duplicate", "missing", "wrong-name"])
def test_assign_team_stats_by_source_index_only(scene, monkeypatch, case):
    from dataclasses import replace
    brain, board, bench, _, specs = scene
    emitted = [specs[1], specs[0]]
    if case == "automatic-ally":
        emitted.insert(0, replace(specs[0], board_index=-1))
    elif case == "duplicate":
        emitted.append(specs[0])
    elif case == "missing":
        emitted.pop()
    elif case == "wrong-name":
        emitted[0] = replace(specs[1], name="地灵")
    monkeypatch.setattr(type(brain.env), "_build_buffed_combat_units", lambda self: emitted)
    if case in ("duplicate", "missing", "wrong-name"):
        with pytest.raises(ValueError):
            BattleAdvisor.live_formation(brain.env, board, list(bench.values()))
    else:
        _, placed = BattleAdvisor.live_formation(brain.env, board, list(bench.values()))
        check_formation(placed, specs)
    assert [u.spec.name for u in brain.env.board] == ["地灵"]
