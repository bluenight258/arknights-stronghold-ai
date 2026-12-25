"""Regression test suite for fix-brain (BRAIN-1/2/3/4/5/7/9/10/11 & PKT-2)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_MAA_DIR = _TESTS_DIR.parent
_REPO_ROOT = _MAA_DIR.parent
_RL_DIR = _REPO_ROOT / "stronghold_rl_ai"
for _p in (_MAA_DIR, _RL_DIR, _REPO_ROOT):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from agent.alphaark_live import AlphaArkTurn  # noqa: E402
from agent.alphaark_policy import (  # noqa: E402
    BLOODWOLF_ID,
    ID as ALPHAARK_ID,
    AlphaArkBrain,
    Seat,
)
from agent.battle_advisor import (  # noqa: E402
    BattleAdvisor,
    build_buffed_combat_specs,
    build_buffed_placed_units,
)
from agent.main import StrongholdAgentController  # noqa: E402
from agent.onnx_brain import (  # noqa: E402
    ACT_BUY_START,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    OnnxStrongholdBrain,
)
from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading  # noqa: E402
from combat_sim import TacticalPlacer  # noqa: E402
from env import (  # noqa: E402
    EquipInst,
    ShopCard,
    UnitInst,
)
from nana_placement.full_rule_agent import NanaFullRulePolicy  # noqa: E402
from nana_placement.placer import plan_wave_full, plan_wave_tiles_for_env  # noqa: E402


DATA_DIR = _RL_DIR / "data"


class _StubRunner:
    def __init__(self, *, ops: list[str], items: list[str], replies: dict[str, dict] | None = None):
        self._ops = list(ops)
        self._items = list(items)
        self.replies = dict(replies or {})
        self.calls: list[tuple[str, dict | None]] = []

    def request(self, op: str, state: dict | None = None) -> dict:
        self.calls.append((op, dict(state) if isinstance(state, dict) else state))
        if op == "status":
            return {
                "econ": "0.3.2",
                "placement": "0.2.0",
                "scorer": "0.1.0",
                "device": "stub",
                "names": len(self._ops),
                "items": len(self._items),
            }
        if op == "catalog":
            return {"operators": self._ops, "items": self._items}
        if op in self.replies:
            rep = self.replies[op]
            return rep(state) if callable(rep) else json.loads(json.dumps(rep))
        raise AssertionError(f"Unexpected op: {op}")


def _make_stub_alphaark(variant: str = ALPHAARK_ID, replies: dict[str, dict] | None = None):
    ref_brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    ops = sorted(ref_brain.env.catalog.operators.keys())
    items = sorted(ref_brain.env.catalog.equipments.keys())
    runner = _StubRunner(ops=ops, items=items, replies=replies)
    brain = AlphaArkBrain(data_dir=DATA_DIR, runner=runner, variant=variant)
    return brain, runner


# =============================================================================
# BRAIN-1: Buffed combat specs parity across BattleAdvisor & AlphaArkBrain
# =============================================================================


def test_brain1_battle_advisor_helpers_match_buffed_combat_units() -> None:
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    brain.set_map("m10")
    brain.set_strategy("band_amiya")
    brain.env.round_num = 12
    brain.env.layers["维多利亚"] = 120
    cat = brain.env.catalog

    vic_ops = [o for o in cat.operators.values() if "维多利亚" in o.core_covenants][:6]
    assert len(vic_ops) == 6
    eq_arm = EquipInst(cat.equipments["双模机械臂"], elite=False)
    eq_glory = EquipInst(cat.equipments["天马之耀"], elite=False)
    units = [
        UnitInst(op, elite=True, equips=[eq_arm, eq_glory] if i == 0 else [])
        for i, op in enumerate(vic_ops)
    ]
    brain.env.board = list(units)
    specs_ref = brain.env._build_buffed_combat_units()
    placed_ref = TacticalPlacer.place(brain.env.map_data, specs_ref, posture="balanced").placed

    by_name = {u.spec.name: u for u in units}
    entry_list = [
        {
            "col": p.col,
            "row": p.row,
            "name": p.unit.name,
            "elite": True,
            "facing": p.facing,
            "equip_items": [{"name": e.spec.name, "elite": e.elite} for e in by_name[p.unit.name].equips],
        }
        for p in placed_ref
    ]
    entry_map = {(e["col"], e["row"]): e for e in entry_list}

    # build_buffed_placed_units & BattleAdvisor._entry_to_placed produce buffed specs
    placed_from_list = build_buffed_placed_units(brain.env, entry_list)
    placed_from_map = BattleAdvisor.build_buffed_placed_units(brain.env, entry_map)
    assert len(placed_from_list) == len(placed_ref) == len(placed_from_map)

    # First unit wears 双模机械臂 + 天马之耀 under 6 维多利亚 + 120 层 + band_amiya
    carrier_ref = next(p for p in placed_ref if p.unit.name == vic_ops[0].name)
    carrier_helper = next(p for p in placed_from_list if p.unit.name == vic_ops[0].name)
    carrier_single = BattleAdvisor._entry_to_placed(
        brain.env, carrier_ref.col, carrier_ref.row, entry_map[(carrier_ref.col, carrier_ref.row)]
    )
    assert carrier_single is not None
    assert carrier_helper.unit.weakness_damage is True
    assert carrier_single.unit.weakness_damage is True
    assert carrier_helper.unit.extra_true_ratio == pytest.approx(0.30)
    assert carrier_helper.unit.dmg_deal_mult == pytest.approx(carrier_ref.unit.dmg_deal_mult)
    assert carrier_helper.unit.atk == pytest.approx(carrier_ref.unit.atk)
    assert carrier_single.unit.atk == pytest.approx(carrier_ref.unit.atk)
    assert carrier_helper.unit.atk > units[0].to_combat_spec().atk

    # Exact prediction parity on same unit order, strictly stronger than bare to_combat_spec
    advisor = BattleAdvisor()
    pred_ref = advisor.predict_battle(brain.env, placed_ref, round_num=12)
    pred_entries = advisor.predict_battle(brain.env, entry_list, round_num=12)
    assert pred_entries.win_prob == pred_ref.win_prob
    assert pred_entries.expected_leaks == pred_ref.expected_leaks
    assert pred_entries.expected_hp_loss == pred_ref.expected_hp_loss

    bare_placed = TacticalPlacer.place(
        brain.env.map_data, [u.to_combat_spec() for u in units], posture="balanced"
    ).placed
    pred_bare = advisor.predict_battle(brain.env, bare_placed, round_num=12)
    assert pred_bare.expected_leaks > pred_ref.expected_leaks


def test_brain1_compute_placement_advice_uses_aligned_buffed_basis() -> None:
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    brain.set_map("m10")
    brain.set_strategy("band_amiya")
    brain.env.round_num = 12
    brain.env.layers["维多利亚"] = 120
    cat = brain.env.catalog
    vic_ops = [o for o in cat.operators.values() if "维多利亚" in o.core_covenants][:6]
    eq_arm = EquipInst(cat.equipments["双模机械臂"], elite=False)
    eq_glory = EquipInst(cat.equipments["天马之耀"], elite=False)
    units = [
        UnitInst(op, elite=True, equips=[eq_arm, eq_glory] if i == 0 else [])
        for i, op in enumerate(vic_ops)
    ]
    brain.env.board = list(units)
    planned = brain.plan_board_deployment(posture="balanced", enable_lookahead=False)
    assert len(planned) == 6
    by_name = {u.spec.name: u for u in units}
    board_records = {(p.col, p.row): p.unit.name for p in planned}
    board_meta = {
        (p.col, p.row): {
            "name": p.unit.name,
            "elite": True,
            "facing": p.facing,
            "equip_items": [{"name": e.spec.name, "elite": e.elite} for e in by_name[p.unit.name].equips],
        }
        for p in planned
    }
    # Slightly alter one facing to force a diff arrow, then verify before_pred uses buffed units
    first_cell = next(iter(board_meta))
    cur_face = board_meta[first_cell]["facing"]
    board_meta[first_cell]["facing"] = "left" if cur_face != "left" else "right"

    advisor = BattleAdvisor()
    captured_placed: list[tuple] = []
    orig_predict = advisor.predict_battle

    def _spy_predict(env, placed_units=None, **kwargs):
        coerced = advisor._coerce_placed_units(env, placed_units)
        captured_placed.append(coerced)
        return orig_predict(env, coerced, **kwargs)

    advisor.predict_battle = _spy_predict  # type: ignore[method-assign]
    st = LiveScreenState(width=1280, height=720, round_num=12)
    view = {
        "board_unit_records": board_records,
        "board_unit_meta": board_meta,
        "live_bench_slots": [],
        "enemy_effects": (),
        "enemy_buff_summary": None,
    }
    advisor._compute_placement_advice(brain, view, st, {}, 12)
    assert len(captured_placed) == 2
    before_units, after_units = captured_placed
    b_carrier = next(p for p in before_units if p.unit.name == vic_ops[0].name)
    a_carrier = next(p for p in after_units if p.unit.name == vic_ops[0].name)
    assert b_carrier.unit.weakness_damage is True and a_carrier.unit.weakness_damage is True
    assert b_carrier.unit.atk == pytest.approx(a_carrier.unit.atk)
    assert b_carrier.unit.dmg_deal_mult == pytest.approx(a_carrier.unit.dmg_deal_mult)


def test_brain1_alphaark_layout_candidate_placed_uses_buffed_specs() -> None:
    brain, _runner = _make_stub_alphaark()
    brain.set_map("m10")
    cat = brain.env.catalog
    mp = cat.maps["m10"]
    vic_ops = [o for o in cat.operators.values() if "维多利亚" in o.core_covenants][:6]
    # Place legally on m10
    specs_tmp = [UnitInst(op, elite=True).to_combat_spec() for op in vic_ops]
    legal_placed = TacticalPlacer.place(mp, specs_tmp, posture="balanced").placed

    q = {
        "round": 12,
        "map": "m10",
        "band": "band_amiya",
        "hp": 25,
        "level": 5,
        "money": 4,
        "upgrade": 12,
        "free": 0,
        "frozen": False,
        "cap": 8,
        "bans": [],
        "layers": {"维多利亚": 120},
        "tiles": [[c, r, t.is_high] for (c, r), t in sorted(mp.tiles.items())],
        "board": [],
        "bench": [],
        "bag": [],
        "shop": [],
        "promo": False,
    }
    seat = Seat(q)
    plan_rows = []
    for p in legal_placed:
        uid = brain.board_uid((p.col, p.row))
        items = (
            [{"name": "双模机械臂", "elite": False}, {"name": "天马之耀", "elite": False}]
            if p.unit.name == vic_ops[0].name
            else []
        )
        seat.add(
            "board",
            {
                "uid": uid,
                "name": p.unit.name,
                "elite": True,
                "items": items,
                "cell": [p.col, p.row],
                "dir": p.facing,
            },
        )
        plan_rows.append({"uid": uid, "cell": [p.col, p.row], "dir": p.facing})

    expected = {row["uid"] for row in plan_rows}
    allowed = set(mp.tiles.keys())
    unit_cache: dict = {}
    placed = brain._layout_candidate_placed(seat, plan_rows, mp, expected, allowed, unit_cache)
    carrier = next(p for p in placed if p.unit.name == vic_ops[0].name)
    bare_carrier = brain._mirror_unit(seat.identity(brain.board_uid((carrier.col, carrier.row)))).to_combat_spec()
    assert carrier.unit.weakness_damage is True
    assert carrier.unit.extra_true_ratio == pytest.approx(0.30)
    assert carrier.unit.dmg_deal_mult > bare_carrier.dmg_deal_mult
    assert carrier.unit.atk > bare_carrier.atk


# =============================================================================
# BRAIN-2: alphaark_cpu.rs flags & bloodwolf Python link filter
# =============================================================================


def test_brain2_alphaark_cpu_rs_preserves_flags_and_equip_ban() -> None:
    rs_src = (_MAA_DIR / "alphaark" / "alphaark_cpu.rs").read_text(encoding="utf-8")
    assert 'preserve_flag("SH_LAYERS_CAP999")' in rs_src
    assert 'preserve_flag("ECON_NO_LINK")' in rs_src
    assert 'std::env::set_var("SH_LAYERS_CAP999", "1")' in rs_src
    assert 'std::env::set_var("ECON_NO_LINK", "1")' in rs_src
    assert 'std::env::var("ECON_NO_LINK").as_deref() == Ok("1")' in rs_src
    assert '("SH_EQUIP_BAN", "chess_item_5_06:chess_")' in rs_src
    assert 'it.name == "投机骰子"' in rs_src


def test_brain2_bloodwolf_filters_link_candidates() -> None:
    ranked_reply = {
        "phase": "econ",
        "value": 1.2,
        "tokens": 12,
        "ranked": [
            {"kind": "link", "source": 200, "target": 201, "logit": 4.5},
            {"kind": "end", "logit": 0.5},
        ],
    }
    bw_brain, _ = _make_stub_alphaark(variant=BLOODWOLF_ID, replies={"rank": ranked_reply})
    std_brain, _ = _make_stub_alphaark(variant=ALPHAARK_ID, replies={"rank": ranked_reply})

    def _make_seat():
        q = {
            "round": 4,
            "map": "m10",
            "band": "band_bonus",
            "hp": 25,
            "level": 2,
            "money": 4,
            "upgrade": 8,
            "free": 0,
            "frozen": False,
            "cap": 8,
            "bans": [],
            "layers": {},
            "promo": False,
            "board": [],
            "bench": [],
            "bag": [],
            "shop": [],
        }
        s = Seat(q)
        s.add("board", {"uid": 200, "name": "拜松", "elite": False, "items": [], "cell": [0, 0], "dir": "right"})
        s.add("board", {"uid": 201, "name": "能天使", "elite": False, "items": [], "cell": [1, 0], "dir": "right"})
        return s

    st = LiveScreenState(width=1280, height=720, round_num=4, money=4, level=2, shop_expanded=True)
    bw_choice = bw_brain.decide(_make_seat(), st)
    std_choice = std_brain.decide(_make_seat(), st)
    assert bw_choice.kind == "end"
    assert std_choice.kind == "link"


# =============================================================================
# BRAIN-3: Layer milestones sync & Kjerag per-round discount reset
# =============================================================================


def test_brain3_sync_layers_updates_milestones_and_kjerag_reset() -> None:
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    cat = brain.env.catalog
    # Put 2 远见 units + 3 维多利亚 + 2 奇迹 on board/bench
    yj_ops = [o for o in cat.operators.values() if "远见" in o.all_covenants][:2]
    vic_ops = [o for o in cat.operators.values() if "维多利亚" in o.core_covenants][:3]
    mir_ops = [o for o in cat.operators.values() if "奇迹" in o.all_covenants][:2]
    brain.env.board = [UnitInst(op, elite=False) for op in vic_ops]
    brain.env.bench = [UnitInst(op, elite=False) for op in (yj_ops + mir_ops)]
    brain.env.equip_bag = []

    st80 = LiveScreenState(
        width=1280,
        height=720,
        round_num=5,
        money=6,
        level=3,
        shop_expanded=True,
        covenant_layers={"远见": 80, "维多利亚": 50, "奇迹": 100},
    )
    brain.sync_live_state(st80, map_id="m10")
    assert brain.env._foresight_discount == 1
    assert brain.env._miracle_100_unlocked is True
    # Live layer sync must NOT fabricate phantom hammers into equip_bag
    assert brain.env.equip_bag == []

    card_yj = ShopCard(
        slot=0,
        kind="operator",
        name=yj_ops[0].name,
        tier=yj_ops[0].tier,
        price=3,
        op_spec=yj_ops[0],
    )
    assert brain.env._effective_card_price(card_yj) == 2

    st150 = LiveScreenState(
        width=1280,
        height=720,
        round_num=5,
        money=6,
        level=3,
        shop_expanded=True,
        covenant_layers={"远见": 150},
    )
    brain.sync_live_state(st150, map_id="m10")
    assert brain.env._foresight_discount == 2
    assert brain.env._effective_card_price(card_yj) == 1

    # _advance_shadow_layers also calls _update_layer_milestones
    brain2 = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    brain2.env.board = [UnitInst(op, elite=False) for op in yj_ops]
    brain2.env.bench = []
    brain2.env.layers["远见"] = 85
    assert brain2.env._foresight_discount == 0
    brain2._advance_shadow_layers(1)
    assert brain2.env._foresight_discount == 1

    # begin_rest_turn resets _kjerag_discounted_this_round = False
    brain.set_strategy("band_kjerag")
    brain.env._kjerag_discounted_this_round = True
    brain.begin_rest_turn(6)
    assert brain.env._kjerag_discounted_this_round is False

    # Also resets when round is locked
    brain.env._kjerag_discounted_this_round = True
    brain._override_locked_fields.add("round")
    brain._override_round = 6
    brain.begin_rest_turn(6)
    assert brain.env._kjerag_discounted_this_round is False


# =============================================================================
# BRAIN-4: R14/R15 giant boss leader_cells across all modes & NanaPlacer
# =============================================================================


def test_brain4_giant_boss_leader_cells_all_modes_and_nana_placer() -> None:
    dps_names = ["烛煌", "酒神", "涤火杰西卡", "号角", "澄闪"]
    for mode in ("rule", "nana"):
        brain = OnnxStrongholdBrain(brain_mode=mode, data_dir=DATA_DIR)
        cat = brain.env.catalog
        spawns, pv = cat.waves.forecast_wave(14, "enemy_9013_acstmk")
        brain.env.round_num = 14
        brain.env.board = [UnitInst(cat.operators[n], elite=True) for n in dps_names]
        brain.env.bench = []
        brain.env.current_spawns = spawns
        brain.env.current_preview = pv
        brain._preview_round = 14
        brain._enemy_preview_known = True

        # Specifically test m03, m04, m12 (previously 0/5 for nana and 1/5 for rule)
        for mid in ("m03", "m04", "m12"):
            brain.env.map_data = cat.maps[mid]
            mp_w = cat.maps[mid].for_wave(spawns)
            assert mp_w.leader_cells
            planned = brain.plan_board_deployment(posture="boss_push", enable_lookahead=False)
            hits = sum(
                1
                for p in planned
                if mp_w.leader_coverage(p.unit, p.attack_cells, p.skill_attack_cells) > 0
            )
            assert hits == 5, f"mode={mode} map={mid} only hit {hits}/5 on R14 假想敌：胄"

    # Also verify non-V7 / astra mode injects for_wave(spawns) leader_cells inside plan_board_deployment
    brain_a = OnnxStrongholdBrain(brain_mode="astra", data_dir=DATA_DIR)
    cat_a = brain_a.env.catalog
    spawns_a, pv_a = cat_a.waves.forecast_wave(14, "enemy_9013_acstmk")
    brain_a.env.round_num = 14
    brain_a.env.map_data = cat_a.maps["m12"]
    assert not brain_a.env.map_data.leader_cells
    brain_a.env.board = [UnitInst(cat_a.operators[n], elite=True) for n in dps_names]
    brain_a.env.current_spawns = spawns_a
    brain_a.env.current_preview = pv_a
    brain_a._preview_round = 14
    brain_a._enemy_preview_known = True
    seen_leader_cells: list[frozenset] = []
    orig_inner = brain_a._plan_board_deployment

    def _spy_inner(*args, **kwargs):
        seen_leader_cells.append(brain_a.env.map_data.leader_cells)
        return orig_inner(*args, **kwargs)

    brain_a._plan_board_deployment = _spy_inner  # type: ignore[method-assign]
    brain_a.plan_board_deployment(posture="boss_push", enable_lookahead=False)
    assert seen_leader_cells and seen_leader_cells[0] == cat_a.maps["m12"].for_wave(spawns_a).leader_cells
    # Restored to original map after plan_board_deployment exits
    assert not brain_a.env.map_data.leader_cells

    # Verify NanaPlacer plan_wave_full & plan_wave_tiles_for_env across all 10 maps
    brain_n = OnnxStrongholdBrain(brain_mode="nana", data_dir=DATA_DIR)
    cat = brain_n.env.catalog
    spawns, pv = cat.waves.forecast_wave(14, "enemy_9013_acstmk")
    brain_n.env.board = [UnitInst(cat.operators[n], elite=True) for n in dps_names]
    specs = brain_n.env._build_buffed_combat_units()
    for mid, base_mp in sorted(cat.maps.items()):
        mp_w = base_mp.for_wave(spawns)
        res_full = plan_wave_full(
            map_data=mp_w,
            units=specs,
            preview=pv,
            public_ctx={"round_num": 14},
        )
        hits_full = sum(
            1
            for p in res_full
            if mp_w.leader_coverage(p.unit, p.attack_cells, p.skill_attack_cells) > 0
        )
        assert hits_full == 5, f"plan_wave_full map={mid} hit {hits_full}/5"

        tile_map = plan_wave_tiles_for_env(
            map_data=mp_w,
            units=specs,
            preview=pv,
            public_ctx={"round_num": 14},
        )
        assert len(tile_map) == 5
        # Every selected tile must admit at least one facing that hits leader_cells
        for idx, cell in tile_map.items():
            best_p = TacticalPlacer.place_unit_at_cell(mp_w, specs[idx], cell[0], cell[1], [], has_flying=pv.has_flying)
            assert best_p is not None
            assert mp_w.leader_coverage(best_p.unit, best_p.attack_cells, best_p.skill_attack_cells) > 0


# =============================================================================
# BRAIN-5: Ban buying & equipping 投机骰子 (and rescue toxic equip filter)
# =============================================================================


def test_brain5_ban_speculative_dice_across_alphaark_advisor_onnx_nana() -> None:
    # 1. AlphaArkBrain._candidate rejects BOTH buy and equip of 投机骰子
    rank_reply = {
        "phase": "econ",
        "value": 0.8,
        "tokens": 10,
        "ranked": [
            {"kind": "buy", "idx": 3, "price": 3, "logit": 5.0},
            {"kind": "equip", "item": 300, "target": 200, "logit": 4.0},
            {"kind": "end", "logit": 0.1},
        ],
    }
    aa_brain, _ = _make_stub_alphaark(replies={"rank": rank_reply})
    q = {
        "round": 6,
        "map": "m10",
        "band": "band_bonus",
        "hp": 25,
        "level": 3,
        "money": 10,
        "upgrade": 11,
        "free": 0,
        "frozen": False,
        "cap": 8,
        "bans": [],
        "layers": {},
        "promo": False,
        "board": [],
        "bench": [],
        "bag": [],
        "shop": [{"idx": 3, "kind": "equipment", "name": "投机骰子"}],
    }
    seat = Seat(q, slots={3: 5})
    seat.add("board", {"uid": 200, "name": "拜松", "elite": False, "items": [], "cell": [0, 0], "dir": "right"})
    seat.add("bag", {"uid": 300, "name": "投机骰子", "slot": 0, "elite": False})
    st = LiveScreenState(
        width=1280,
        height=720,
        round_num=6,
        money=10,
        level=3,
        shop_expanded=True,
        shop_cards={5: ShopSlotReading(5, "投机骰子", "equipment", price=3)},
    )
    choice = aa_brain.decide(seat, st, auto_equip=True)
    assert choice.kind == "end"

    # 2. BattleAdvisor._advise_alphaark & _score_legal_action_heuristic reject 投机骰子
    advisor = BattleAdvisor()
    ctrl_adv = StrongholdAgentController()
    ctrl_adv.match_map_id = "m10"
    ctrl_adv.board_unit_records = {(0, 0): "拜松"}
    ctrl_adv.occupied_board_cells = {(0, 0)}
    ctrl_adv.board_unit_meta = {(0, 0): {"name": "拜松", "elite": False, "facing": "right", "equips": []}}
    ctrl_adv._last_detected_equip_occ = [0]
    ctrl_adv._inspected_equip_cache = {
        0: DetailPanelReading("投机骰子", "equipment", 1.0, elite=0, panel_opened=True)
    }
    ctrl_adv._equip_inspect_status = {0: "confirmed"}
    aa_brain._equipment_slot = 5
    aa_brain.sync_live_state(st, map_id="m10")
    view = advisor._extract_owner_view(ctrl_adv, aa_brain, st)
    advice = advisor._advise_alphaark(aa_brain, view, st, 6, "AlphaArk")
    assert all("投机骰子" not in a.title for a in advice.advices)
    assert advice.advices[0].kind == "end"

    # 3. OnnxStrongholdBrain mask + _rescue_end_of_round_waste filter 投机骰子 & toxic equips
    ob = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    cat = ob.env.catalog
    ob.env.round_num = 14
    ob.env.money = 10
    ob.env.board = [UnitInst(cat.operators["拜松"], elite=True)]
    ob.env.equip_bag = [EquipInst(cat.equipments["投机骰子"], elite=False)]
    dice_eq = cat.equipments["投机骰子"]
    toxic_eq = cat.equipments["虹彩活血饮料"]
    clean_eq = cat.equipments["源石溶剂"]
    ob.env.shop = [
        ShopCard(slot=0, kind="equipment", name=dice_eq.name, tier=dice_eq.tier, price=3, eq_spec=dice_eq),
        ShopCard(slot=1, kind="equipment", name=toxic_eq.name, tier=toxic_eq.tier, price=2, eq_spec=toxic_eq),
        ShopCard(slot=2, kind="equipment", name=clean_eq.name, tier=clean_eq.tier, price=1, eq_spec=clean_eq),
        ShopCard(slot=3, kind="operator", name="", tier=1, price=99, bought=True),
        ShopCard(slot=4, kind="operator", name="", tier=1, price=99, bought=True),
        ShopCard(slot=5, kind="operator", name="", tier=1, price=99, bought=True),
    ]
    raw_mask = ob.env.action_mask()
    filtered_mask = ob._apply_avoid_mask(raw_mask)
    assert not bool(filtered_mask[ACT_BUY_START + 0])
    assert not bool(filtered_mask[ACT_EQUIP_DPS])
    assert not bool(filtered_mask[ACT_EQUIP_TANK])

    # Even if a raw mask still allows toxic/dice slots, _rescue_end_of_round_waste skips both
    rescue_act = ob._rescue_end_of_round_waste(raw_mask)
    assert rescue_act == ACT_BUY_START + 2  # picks clean 源石溶剂, never 投机骰子 or 虹彩活血饮料

    # If only 投机骰子 & toxic equips are in shop and bag, rescue returns None
    ob.env.shop[2].bought = True
    ob.env.equip_bag = [
        EquipInst(cat.equipments["投机骰子"], elite=False),
        EquipInst(cat.equipments["虹彩活血饮料"], elite=False),
    ]
    raw_mask2 = ob.env.action_mask()
    assert ob._rescue_end_of_round_waste(raw_mask2) is None

    # Heuristic score for 投机骰子 in BattleAdvisor is strongly negative
    sc_dice, _ = advisor._score_legal_action_heuristic(ob, ACT_BUY_START + 0)
    assert sc_dice < -500.0

    # 4. NanaFullRulePolicy never buys or equips 投机骰子 (nor NOOP_SHOP_EQUIPS in bag)
    nana = NanaFullRulePolicy()
    ob.env.equip_bag = [EquipInst(cat.equipments["投机骰子"], elite=False)]
    st_nana = nana._roster_stats(ob.env, "维多利亚")
    assert nana._score_equipment_card(ob.env, dice_eq, 3, "维多利亚", st_nana) < -500.0
    assert nana._pick_equip_action(ob.env, raw_mask, "维多利亚", st_nana, force=True) is None


# =============================================================================
# BRAIN-7: reconcile_shadow_board_from_live syncs equips even when u.equips non-empty
# =============================================================================


def test_brain7_reconcile_shadow_board_refreshes_existing_equips() -> None:
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    cat = brain.env.catalog
    u = UnitInst(
        spec=cat.operators["拜松"],
        elite=False,
        equips=[EquipInst(cat.equipments["源石溶剂"], elite=False)],
    )
    brain.env.board = [u]
    brain.env.bench = []

    # existing_only=True must keep u.equips intact
    changed_ro = brain.reconcile_shadow_board_from_live(
        {(3, 1): "拜松"},
        {(3, 1): {"name": "拜松", "elite": False, "equips": ["源石溶剂", "伪装服"]}},
        existing_only=True,
    )
    assert changed_ro is True
    assert [e.spec.name for e in brain.env.board[0].equips] == ["源石溶剂"]

    # existing_only=False refreshes 1 -> 2 equips and elite upgrade
    changed = brain.reconcile_shadow_board_from_live(
        {(3, 1): "拜松"},
        {
            (3, 1): {
                "name": "拜松",
                "elite": True,
                "equip_items": [
                    {"name": "源石溶剂", "elite": True},
                    {"name": "伪装服", "elite": False},
                ],
            }
        },
        existing_only=False,
    )
    assert changed is True
    assert [(e.spec.name, e.elite) for e in brain.env.board[0].equips] == [
        ("源石溶剂", True),
        ("伪装服", False),
    ]

    # Packet source with empty equip_items clears stale equips
    brain.reconcile_shadow_board_from_live(
        {(3, 1): "拜松"},
        {(3, 1): {"name": "拜松", "elite": True, "source": "packet", "equip_items": []}},
        existing_only=False,
    )
    assert brain.env.board[0].equips == []


# =============================================================================
# BRAIN-9: R15 is_question_round=True with round_num=None advances shadow env to R15
# =============================================================================


def test_brain9_sync_live_state_resolves_r15_question_round() -> None:
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=DATA_DIR)
    brain.sync_live_state(
        LiveScreenState(width=1280, height=720, round_num=14, money=8, level=5, shop_expanded=True),
        map_id="m10",
    )
    assert brain.env.round_num == 14
    brain.env.steps_this_round = 12
    brain.env._kjerag_discounted_this_round = True

    st_q = LiveScreenState(
        width=1280,
        height=720,
        round_num=None,
        is_question_round=True,
        money=10,
        level=5,
        shop_expanded=True,
    )
    brain.sync_live_state(st_q, map_id="m10")
    assert brain.env.round_num == 15
    assert brain._last_synced_round == 15
    assert brain._preview_round == 15
    assert brain.env.steps_this_round == 0
    assert brain.env._kjerag_discounted_this_round is False


# =============================================================================
# BRAIN-10: AlphaArkTurn HR Document increments _deploy_cap & board calibration
# =============================================================================


def test_brain10_alphaark_live_hr_document_and_board_calibration() -> None:
    brain, _ = _make_stub_alphaark()
    ctrl = StrongholdAgentController()
    ctrl.match_map_id = "m10"
    ctrl.board_unit_records = {(3, 1): "拜松"}
    ctrl.occupied_board_cells = {(3, 1)}
    ctrl.board_unit_meta = {(3, 1): {"name": "拜松", "elite": False, "facing": "right", "equips": []}}
    ctrl._last_detected_equip_occ = [0]
    ctrl._inspected_equip_cache = {
        0: DetailPanelReading("人事部文档", "equipment", 1.0, elite=0, panel_opened=True)
    }
    ctrl._equip_inspect_status = {0: "confirmed"}

    turn = AlphaArkTurn(ctrl, brain, None, None, 1.0, [])
    turn.st = LiveScreenState(width=1280, height=720, round_num=10, money=4, level=5, remaining_deploy=7)
    turn.locked = set()
    turn.actor = SimpleNamespace(history=[], w=1280, h=720, _sleep=lambda *_: None)
    turn.check = lambda: None  # type: ignore[method-assign]
    turn._confirm = lambda piece, **kw: DetailPanelReading(piece["name"], "equipment" if kw.get("item") else "operator", 1.0, elite=0, panel_opened=True)  # type: ignore[method-assign]
    turn.current = lambda **kw: np.zeros((720, 1280, 3), dtype=np.uint8)  # type: ignore[method-assign]
    turn._bag = lambda img: {0}  # type: ignore[method-assign]
    ctrl._check_auto_input = lambda *a, **kw: None  # type: ignore[method-assign]
    ctrl._checked_equip_drag = lambda *a, **kw: (np.zeros((720, 1280, 3), dtype=np.uint8), [])  # type: ignore[method-assign]
    ctrl._consume_equipped_slot = lambda slot: None  # type: ignore[method-assign]
    ctrl._invalidate_after_recruitment_use = lambda name: None  # type: ignore[method-assign]

    assert brain.env._deploy_cap == 8
    turn._equip(
        {"uid": 300, "slot": 0, "name": "人事部文档", "elite": False},
        {"uid": 200, "cell": [3, 1], "name": "拜松", "elite": False, "items": []},
    )
    assert brain.env._deploy_cap == 9
    # Capped at 9 on repeat
    turn._bump_deploy_cap(11)
    assert brain.env._deploy_cap == 9

    # Board calibration: 5 confirmed units + 4 remaining_deploy -> cap 9
    brain.env._deploy_cap = 8
    cells5 = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    ctrl.board_unit_records = {c: "拜松" for c in cells5}
    ctrl.occupied_board_cells = set(cells5)
    ctrl.board_unit_meta = {c: {"name": "拜松", "uncertain": False} for c in cells5}
    st_cal = LiveScreenState(width=1280, height=720, round_num=11, remaining_deploy=4)
    turn._calibrate_deploy_cap_from_board(st_cal)
    assert brain.env._deploy_cap == 9

    # Respects deploy_cap lock
    brain.env._deploy_cap = 8
    turn._calibrate_deploy_cap_from_board(st_cal, locked={"deploy_cap"})
    assert brain.env._deploy_cap == 8

    # Confirmed 9 units on board raises cap even if remaining_deploy is None
    cells9 = [(c, r) for r in range(2) for c in range(5)][:9]
    ctrl.board_unit_records = {c: "拜松" for c in cells9}
    ctrl.occupied_board_cells = set(cells9)
    ctrl.board_unit_meta = {c: {"name": "拜松", "uncertain": False} for c in cells9}
    turn._calibrate_deploy_cap_from_board(LiveScreenState(width=1280, height=720, round_num=12, remaining_deploy=None))
    assert brain.env._deploy_cap == 9


# =============================================================================
# BRAIN-11: AlphaArkBrain.observe maps all 16 bosses from data/bosses.json
# =============================================================================


def test_brain11_alphaark_observe_maps_all_16_bosses() -> None:
    bosses = json.loads((_MAA_DIR / "models" / "alphaark" / "data" / "bosses.json").read_bytes())
    assert len(bosses) == 16

    brain, _ = _make_stub_alphaark()
    ctrl = StrongholdAgentController()
    ctrl.match_map_id = "m10"
    ctrl.board_unit_records = {(3, 1): "拜松"}
    ctrl.occupied_board_cells = {(3, 1)}
    ctrl.board_unit_meta = {(3, 1): {"name": "拜松", "elite": True, "facing": "right", "equips": []}}

    # R13 must NOT set q["boss"]
    st13 = LiveScreenState(
        width=1280,
        height=720,
        round_num=13,
        money=6,
        level=5,
        shop_expanded=True,
        wave_enemy_key="enemy_9013_acstmk",
        shop_cards={i: ShopSlotReading(i, "拜松", "operator", price=3) for i in range(1, 6)},
    )
    brain.sync_live_state(st13, map_id="m10")
    assert "boss" not in brain.observe(ctrl, st13, map_id="m10").state

    for bid, row in bosses.items():
        rnd = 15 if row["hidden"] else 14
        # 1) Direct wave_enemy_key
        st_key = LiveScreenState(
            width=1280,
            height=720,
            round_num=rnd,
            money=6,
            level=5,
            shop_expanded=True,
            wave_enemy_key=row["enemyKey"],
            shop_cards={i: ShopSlotReading(i, "拜松", "operator", price=3) for i in range(1, 6)},
        )
        brain.sync_live_state(st_key, map_id="m10")
        assert brain.observe(ctrl, st_key, map_id="m10").state.get("boss") == bid

        # 2) wave_enemies list with escorts + boss
        st_list = LiveScreenState(
            width=1280,
            height=720,
            round_num=rnd,
            money=6,
            level=5,
            shop_expanded=True,
            wave_enemy_key=None,
            wave_enemies=[
                {"id": "enemy_1422_lrsldr", "count": 22},
                {"id": row["enemyKey"], "count": 1},
            ],
            shop_cards={i: ShopSlotReading(i, "拜松", "operator", price=3) for i in range(1, 6)},
        )
        assert brain.observe(ctrl, st_list, map_id="m10").state.get("boss") == bid

        # 3) handbookId (including boss_6/boss_7 distinct keys & R15 hidden pairs)
        assert brain._resolve_boss_id(rnd, row["handbookId"], ()) == bid

        # 4) Chinese name with R14/R15 hidden disambiguation
        assert brain._resolve_boss_id(rnd, row["name"], ()) == bid

    # R15 base key without _2 still maps to hidden boss_8
    assert brain._resolve_boss_id(15, "enemy_9013_acstmk", ()) == "boss_8"
    # R15 parts key maps to hidden boss
    assert brain._resolve_boss_id(15, None, [{"id": "enemy_9014_acstma", "count": 1}]) == "boss_8"

    # BattleAdvisor readonly AlphaArk seat also populates q["boss"] on R14/R15
    advisor = BattleAdvisor()
    st_r15 = LiveScreenState(
        width=1280,
        height=720,
        round_num=15,
        money=6,
        level=5,
        shop_expanded=True,
        wave_enemy_key="enemy_9037_aceel_2",
    )
    view_r15 = advisor._extract_owner_view(ctrl, brain, st_r15)
    _seat_ro, q_ro, _locked_ro, _mid_ro = advisor._build_alphaark_readonly_seat(brain, view_r15, st_r15, 15)
    assert q_ro.get("boss") == "boss_16"


# =============================================================================
# PKT-2: AlphaArkTurn.result() exposes ready_submitted and ready_clicked
# =============================================================================


def test_pkt2_alphaark_turn_result_exposes_ready_flags() -> None:
    brain, _ = _make_stub_alphaark()
    ctrl = StrongholdAgentController()

    # 1. Unended turn -> False / False
    turn = AlphaArkTurn(ctrl, brain, None, None, 1.0, ["购买"])
    turn.st = LiveScreenState(width=1280, height=720, round_num=6)
    res_unended = turn.result()
    assert res_unended["ready_submitted"] is False
    assert res_unended["ready_clicked"] is False

    # 2. Preview turn -> always False / False even if ended/submitted
    turn._preview = {"actions": []}
    res_prev = turn.result()
    assert res_prev["ready_submitted"] is False
    assert res_prev["ready_clicked"] is False
    turn._preview = None

    # 3. Ended turn with matching _alpha_ready_submitted_round -> True / True
    turn.ended = True
    ctrl._alpha_ready_submitted_round = 6
    res_ready = turn.result()
    assert res_ready["ready_submitted"] is True
    assert res_ready["ready_clicked"] is True

    # 4. R15 question round token ("?" vs 15) equivalence -> True / True
    turn.st = LiveScreenState(width=1280, height=720, round_num=None, is_question_round=True)
    ctrl._alpha_ready_submitted_round = 15
    res_r15 = turn.result()
    assert res_r15["ready_submitted"] is True
    assert res_r15["ready_clicked"] is True

    # 5. Ended turn without ready submission -> False / False
    ctrl._alpha_ready_submitted_round = 5
    res_not_sub = turn.result()
    assert res_not_sub["ready_submitted"] is False
    assert res_not_sub["ready_clicked"] is False

    # 6. Explicit attribute and keyword overrides
    turn.ready_submitted = True
    turn.ready_clicked = False
    res_attr = turn.result()
    assert res_attr["ready_submitted"] is True
    assert res_attr["ready_clicked"] is False

    res_kw = turn.result(ready_submitted=False, ready_clicked=True)
    assert res_kw["ready_submitted"] is False
    assert res_kw["ready_clicked"] is True
