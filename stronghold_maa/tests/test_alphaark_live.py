"""AlphaArk bridge regression tests. No device, network, local presets or game files."""
import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_policy import AlphaArkBrain, Choice
from agent.alphaark_runtime import ROOT, AlphaArkError, AlphaArkRuntime, alphaark_status
from agent.main import StrongholdAgentController, _AutoInputStopped, _ShopPurchase
from agent.vision import DetailPanelReading, LiveScreenState, RewardOptionReading, ShopSlotReading
from test_live_guards import game


class DemoRunner:
    def __init__(self):
        self.rows = []
        self.calls = []
        self.plan = []
        self.candidates = []
        self.extra_layout_replies = []
        self._layout_requests = 0

    def request(self, op, state=None):
        self.calls.append((op, copy.deepcopy(state)))
        if op == "status":
            return {"econ": "0.3.2", "placement": "0.2.0", "scorer": "0.1.0"}
        if op == "catalog":
            return {"operators": ["拜松", "霜叶", "慕斯", "深靛", "角峰", "伊桑"],
                    "items": ["盟约之币", "简易通讯机", "维式重锤", "人事部记录", "投机骰子"]}
        if op == "layout":
            self._layout_requests += 1
            if self._layout_requests > 1 and self.extra_layout_replies:
                return copy.deepcopy(self.extra_layout_replies.pop(0))
            if not self.candidates:
                return dict(plan=self.plan, source="scorer", scored=2, samples=16)
            return dict(
                plan=self.plan,
                source="scorer",
                scored=len(self.candidates),
                samples=16,
                picked=next(
                    (c.get("index", 0) for c in self.candidates if c.get("picked")), 0
                ),
                candidates=copy.deepcopy(self.candidates),
            )
        if op in ("rank", "card"):
            return dict(phase="offer" if state.get("promo") else "econ",
                        ranked=[{"logit": 1.0, **row} for row in self.rows], value=0.25, tokens=24)
        raise AssertionError(op)


def screen(**changes):
    return LiveScreenState(**(dict(
        width=1280, height=720, is_rest_phase=True, shop_expanded=True, level=1,
        round_num=2, money=5, hp=18, upgrade_cost=4, frozen=False, remaining_deploy=6,
        shop_cards={2: ShopSlotReading(2, "盟约之币", "equipment"),
                    3: ShopSlotReading(3, "拜松", "operator"),
                    5: ShopSlotReading(5, "深靛", "operator")}) | changes))


def scene(o, b):
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 3): "拜松", (4, 3): "霜叶"}
    o.occupied_board_cells = set(o.board_unit_records)
    o.live_bench_slots = [(9, "慕斯")]
    o._last_detected_bench_occ = [9]
    st = screen()
    b.sync_live_state(st, map_id="m10")
    return st


@pytest.fixture
def demo(game, monkeypatch):
    o, _, device = game
    runner = DemoRunner()
    monkeypatch.setattr("agent.alphaark_policy.runtime", runner)
    b = o._get_brain("onnx", "alphaark")
    st = scene(o, b)
    o.vision.read_state = Mock(side_effect=lambda *a, **k: copy.deepcopy(st))
    o.vision.detect_occupied_bench_slots = Mock(return_value=[9])
    o.vision.has_detail_panel = Mock(return_value=False)
    return o, b, runner, st, device


def test_unsupported_or_missing_engine_never_loads_onnx(game, monkeypatch):
    o, _, _ = game
    for mode, path in (("onnx", "models/alphaark.onnx"), ("astra", "alphaark"), ("onnx", "ALPHAARK")):
        with pytest.raises(ValueError):
            o._get_brain(mode, path)
    monkeypatch.setattr("agent.alphaark_policy.runtime.request", Mock(side_effect=AlphaArkError("missing")))
    with pytest.raises(AlphaArkError, match="missing"):
        o._get_brain("onnx", "alphaark")


def test_bare_inference_rejected_and_preset_does_not_take_over(demo):
    _, b, _, st, _ = demo
    assert b.teacher is None and b.session is None
    with pytest.raises(AlphaArkError):
        b.predict_action()
    with pytest.raises(AlphaArkError):
        b.set_custom_preset({"name": "x"})
    assert b.predict_opening_strategy(["band_amiya"])[0] == "band_amiya"
    assert b.predict_opening_strategy(["band_amiya", "band_bonus"])[0] == "band_bonus"
    with pytest.raises(AlphaArkError):
        b.predict_opening_strategy([])
    bw = AlphaArkBrain(runner=b.runner, variant="alphaark_bloodwolf")
    assert bw.predict_opening_strategy(["band_amiya", "band_bonus"])[0] == "band_bonus"
    assert bw.predict_opening_strategy(["band_amiya"])[0] == "band_amiya"
    bw.set_strategy("band_amedic")
    assert bw.env.strategy_id == "band_amedic"


@pytest.mark.parametrize("level,left", [(1, 2), (2, 1), (3, 1), (4, 0), (5, 0), (6, 0)])
def test_slot_translation_with_holes_and_bought_cards(demo, level, left):
    o, b, r, st, _ = demo
    st.level = level
    st.shop_cards = {left: ShopSlotReading(left, "盟约之币", "equipment"),
                     left + 1: ShopSlotReading(left + 1, "拜松", "operator", bought=True),
                     5: ShopSlotReading(5, "角峰", "operator")}
    b.sync_live_state(st)
    seat = b.observe(o, st)
    assert seat.slots == {5-left: left, 4-left: 5}
    r.rows = [dict(kind="buy", idx=4-left, price=2)]
    assert b.decide(seat, st).slot == 5


def test_expanded_shop_keeps_operator_left_of_retained_item(demo):
    o, b, r, st, _ = demo
    st.level, st.shop_capacity = 4, 6
    st.shop_cards = {0: ShopSlotReading(0, "拜松", "operator"),
                     1: ShopSlotReading(1, "盟约之币", "equipment"),
                     2: ShopSlotReading(2, "霜叶", "operator"),
                     5: ShopSlotReading(5, "角峰", "operator")}
    b.sync_live_state(st)
    seat = b.observe(o, st)
    assert seat.slots == {0: 0, 5: 1, 1: 2, 4: 5}
    r.rows = [dict(kind="buy", idx=0, price=3)]
    assert b.decide(seat, st).slot == 0
    del st.shop_cards[1]
    b.sync_live_state(st)
    assert b.observe(o, st).slots == {0: 0, 1: 2, 4: 5}
    b.record("refresh")
    st.shop_cards.pop(0)
    b.sync_live_state(st)
    assert b.observe(o, st).slots == {1: 2, 4: 5}


def test_promo_and_unsupported_slot(demo):
    o, b, r, st, _ = demo
    st.in_promo_pick = True
    st.shop_cards[3].name = "未知自编"
    b.sync_live_state(st)
    seat = b.observe(o, st)
    assert seat.slots == {0: 2, 1: 5}
    r.rows = [dict(kind="offer", idx=1)]
    assert b.decide(seat, st).slot == 5
    r.rows = [dict(kind="skipOffer")]
    with pytest.raises(AlphaArkError):
        b.decide(seat, st)


def test_same_names_and_unknown_occupied_cells(demo):
    o, b, _, st, _ = demo
    o.board_unit_records[(3, 2)] = "拜松"
    o.board_unit_meta[(3, 2)] = {"elite": True, "equips": ["维式重锤"]}
    o.occupied_board_cells.add((5, 2))
    o.summon_board_cells[(4, 2)] = "召唤物"
    o._last_detected_bench_occ = [2, 9]
    o._last_detected_equip_occ = [0, 3]
    o._inspected_equip_cache[0] = DetailPanelReading("人事部记录", "equipment", elite=0)
    q = b.observe(o, st).state
    a, c = sorted((p for p in q["board"] if p["name"] == "拜松"), key=lambda x: x["uid"])
    assert a["uid"] != c["uid"] and a["elite"] and not c["elite"]
    assert a["items"][0]["name"] == "维式重锤"
    assert q["unknown_bench"] == [2] and q["unknown_bag"] == [3]
    assert not {(5, 2), (4, 2)} & {tuple(row[:2]) for row in q["tiles"]}


def test_unknown_money_cannot_end_rest(demo):
    o, b, r, st, _ = demo
    r.rows = [dict(kind="end")]
    st.money = None
    with pytest.raises(AlphaArkError, match="余额"):
        b.observe(o, st)


def test_masks_are_only_applied_after_original_order(demo):
    o, b, r, st, _ = demo
    o._last_detected_equip_occ = [0]
    o._inspected_equip_cache[0] = DetailPanelReading("简易通讯机", "equipment")
    s = b.observe(o, st)
    r.rows = [dict(kind="equip", item=300, target=225), dict(kind="sell", uid=109), dict(kind="end")]
    assert b.decide(s, st).slot == 0
    assert b.decide(s, st, auto_equip=False).kind == "sell"
    assert b.decide(s, st, locked={"bench", "equip_bag"}).kind == "end"
    assert b.last_decision["rank"] == 3


def test_dice_item_is_never_equipped(demo):
    o, b, r, st, _ = demo
    o._last_detected_equip_occ = [0]
    o._inspected_equip_cache[0] = DetailPanelReading("投机骰子", "equipment")
    s = b.observe(o, st)
    r.rows = [dict(kind="equip", item=300, target=225), dict(kind="sell", uid=109), dict(kind="end")]
    choice = b.decide(s, st)
    assert choice.kind == "sell"
    assert b.last_decision["rank"] == 2


def test_layout_exact_uid_cell_and_facing(demo):
    o, b, r, st, _ = demo
    s = b.observe(o, st)
    r.rows = [dict(kind="field", uid=109)]
    r.plan = [dict(uid=109, cell=[2, 3], dir="up")]
    choice = b.decide(s, st)
    assert choice.placement == r.plan[0]
    assert b.plan_board_deployment()[0].facing == "up"
    for change in (dict(uid=100), dict(cell=[3, 3]), dict(cell=[7, 3]), dict(dir="x")):
        r.plan = [dict(uid=109, cell=[2, 3], dir="up") | change]
        with pytest.raises(AlphaArkError):
            b.decide(s, st)


def _layout_candidates(seat):
    base = [
        dict(uid=p["uid"], cell=list(p["cell"]), dir=p["dir"])
        for p in seat.state["board"]
    ]
    directions = {p["dir"] for p in base}
    alt_dir = next(d for d in ("up", "down", "left", "right") if d not in directions)
    flipped = [dict(p, dir=alt_dir) for p in base]
    return base, flipped, alt_dir


def _fake_battle_prediction(*, good: bool, round_num: int = 2):
    from agent.battle_advisor import BattlePrediction, WaveOutcome

    return BattlePrediction(
        round_num=round_num,
        win_prob=1.0 if good else 0.25,
        expected_hp_loss=0.0 if good else 2.0,
        projected_hp_after=18.0,
        projected_clear_prob=1.0 if good else 0.3,
        combat_power_score=80.0,
        key_threats=[],
        wave_outcomes=[WaveOutcome(
            enemy_key="enemy_demo", enemy_name="演示敌人",
            leaks=0 if good else 2, hp_damage=0 if good else 2,
            killed=10 if good else 8, total_enemies=10, flying_leaks=0,
            boss_hp_remaining=0.0 if good else 0.5, duration_sec=30.0,
            operator_deaths=0,
        )],
        sim_basis="round_forecast_ensemble",
        expected_leaks=0.0 if good else 2.0,
        expected_operator_deaths=0.0,
    )


def _fake_battle_prediction_values(*, win=0.0, leaks=2.0, hp_loss=2.0, killed=8, total=10):
    from agent.battle_advisor import BattlePrediction, WaveOutcome

    return BattlePrediction(
        round_num=2,
        win_prob=win,
        expected_hp_loss=hp_loss,
        projected_hp_after=18.0,
        projected_clear_prob=1.0 if win >= 1.0 else 0.3,
        combat_power_score=80.0,
        key_threats=[],
        wave_outcomes=[WaveOutcome(
            enemy_key="enemy_demo", enemy_name="演示敌人",
            leaks=int(leaks), hp_damage=int(hp_loss),
            killed=killed, total_enemies=total, flying_leaks=0,
            boss_hp_remaining=0.0, duration_sec=30.0, operator_deaths=0,
        )],
        sim_basis="round_forecast_ensemble",
        expected_leaks=leaks,
        expected_operator_deaths=0.0,
    )


def _timed_layout(demo, monkeypatch, *, coop=False):
    o, brain, runner, st, _ = demo
    if coop:
        o._play_mode = "coop"
    ctl = {"battle_sim_rerank": True}
    monkeypatch.setattr(o, "read_manual_control", lambda: dict(ctl))
    seat = brain.observe(o, st)
    current, flipped, _ = _layout_candidates(seat)
    runner.plan = flipped
    runner.candidates = [dict(index=0, plan=flipped, picked=True)]
    return brain, runner, seat, current, ctl


def test_layout_team_bonuses_follow_the_unit_even_when_the_plan_is_reordered(demo, monkeypatch):
    brain, runner, seat, current, ctl = _timed_layout(demo, monkeypatch, coop=True)
    # Two identical names, only the second copy is elite and carries gear.
    board = seat.state["board"]
    board[1].update(name=board[0]["name"], elite=True,
                    items=[dict(name="精准狙击镜", elite=False)])
    brain.env.board = [brain._mirror_unit(row) for row in board]
    brain.env.strategy_id = seat.state["band"] = "band_ioleta"
    runner.candidates[0]["plan"] = runner.plan = runner.plan[::-1]
    build = Mock(wraps=brain.env._build_buffed_combat_units)
    monkeypatch.setattr(brain.env, "_build_buffed_combat_units", build)
    predict = Mock(return_value=_fake_battle_prediction(good=True))
    monkeypatch.setattr(brain, "_predict_layout_candidate", predict)
    before = copy.deepcopy(seat.state)
    outcome = brain.layout(seat)
    assert outcome["sim_rerank"]["used"]
    assert seat.state == before
    build.assert_called_once_with()
    assert predict.call_count >= 2
    by_cell = {tuple(row["cell"]): i for i, row in enumerate(board)}
    for call in predict.call_args_list[:2]:
        for p in call.args[0]:
            assert p.unit.board_index == by_cell[(p.col, p.row)]
    first = {p.unit.board_index: p.unit for p in predict.call_args_list[0].args[0]}
    assert first[1].atk > brain.env.board[1].to_combat_spec().atk
    assert first[1].elite and not first[0].elite
    assert {p.unit.board_index for p in brain._placed} == {0, 1}
    assert all(p.unit is first[p.unit.board_index] for p in brain._placed)
    # A second call recomputes stats. Do not retain bonuses from another strategy.
    brain.env.strategy_id = seat.state["band"] = "band_amedic"
    predict.reset_mock()
    assert brain.layout(seat)["sim_rerank"]["used"]
    assert build.call_count == 2
    new = {p.unit.board_index: p.unit for p in predict.call_args_list[0].args[0]}
    assert set(new) == {0, 1}  # free medic isn't a draggable unit
    assert new[1].atk < first[1].atk


def test_layout_buffed_stats_not_built_for_disabled_or_stale_search(demo, monkeypatch):
    brain, runner, seat, current, ctl = _timed_layout(demo, monkeypatch)
    build = Mock(side_effect=AssertionError("must not build combat stats"))
    monkeypatch.setattr(brain.env, "_build_buffed_combat_units", build)
    ctl["battle_sim_rerank"] = False
    assert brain.layout(seat)["plan"] == runner.plan
    ctl["battle_sim_rerank"] = True
    brain.env.board.reverse()
    result = brain.layout(seat)
    assert result["plan"] == runner.plan
    assert not result["sim_rerank"]["used"]
    assert "推演阵容" in result["sim_rerank"]["error"]
    build.assert_not_called()


def test_layout_legacy_engine_skips_simulation(demo, monkeypatch):
    brain, runner, seat, _, _ = _timed_layout(demo, monkeypatch)
    runner.candidates.clear()
    monkeypatch.setattr(brain, "_predict_layout_candidate", lambda *_: pytest.fail("old runner"))
    result = brain.layout(seat)
    assert result["plan"] == runner.plan
    assert result["sim_rerank"] == {"used": False, "reason": "no_candidates"}


def test_layout_toggle_is_read_at_decision_time(demo, monkeypatch):
    brain, runner, seat, current, ctl = _timed_layout(demo, monkeypatch)
    predict = Mock(return_value=_fake_battle_prediction(good=True))
    monkeypatch.setattr(brain, "_predict_layout_candidate", predict)
    ctl["battle_sim_rerank"] = False
    off = brain.layout(seat)
    assert not off["sim_rerank"]["used"] and off["plan"] == runner.plan
    predict.assert_not_called()
    ctl["battle_sim_rerank"] = True
    on = brain.layout(seat)
    assert on["sim_rerank"]["used"] and on["plan"] == current
    assert predict.call_count == 2


@pytest.mark.parametrize("coop,level,eval_limit,seconds", [
    (False, "auto", 400, 10), (True, "auto", 40, 1), (False, "fast", 40, 1),
    (True, "balanced", 160, 4), (False, "balanced", 160, 4), (True, "deep", 400, 10),
    (True, "unknown", 40, 1),
])
def test_layout_levels_bound_initial_and_local_predictions(demo, monkeypatch, coop, level, eval_limit, seconds):
    from agent import alphaark_policy, alphaark_sim_rerank
    brain, runner, seat, _, ctl = _timed_layout(demo, monkeypatch, coop=coop)
    seat.layout_control.turn_started = 100.0
    ctl["battle_sim_level"] = level
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(alphaark_sim_rerank, "time", clock)
    monkeypatch.setattr(alphaark_policy, "time", clock)
    monkeypatch.setattr(brain, "_predict_layout_candidate", lambda *_: _fake_battle_prediction(good=False))
    budgets = []

    def search(seat, evaluated, best, **limits):
        budgets.append(limits)
        return best, [], {"used": True, "evals": 0, "reason": "time_limit"}

    monkeypatch.setattr(brain, "_search_layout_candidates", search)
    result = brain.layout(seat)
    meta = result["sim_rerank"]
    assert meta["eval_limit"] == eval_limit
    assert len(budgets) == 1 and runner._layout_requests == 1
    assert budgets[0]["max_evals"] + meta["candidate_evals"] == eval_limit
    assert seconds - 0.2 < budgets[0]["max_seconds"] <= seconds
    assert f"上限 {eval_limit} 次" in alphaark_sim_rerank.format_layout_rerank_note(result)


def test_layout_deep_coop_without_turn_clock_uses_short_budget(demo, monkeypatch):
    brain, _, seat, _, ctl = _timed_layout(demo, monkeypatch, coop=True)
    ctl["battle_sim_level"] = "deep"
    monkeypatch.setattr(brain, "_predict_layout_candidate", lambda *_: _fake_battle_prediction(good=True))
    assert brain.layout(seat)["sim_rerank"]["eval_limit"] == 40


@pytest.mark.parametrize("level", ["auto", "deep"])
def test_layout_coop_reserves_ready_time(demo, monkeypatch, level):
    import time
    from agent.coop_support import coop_turn_prep_limit_sec
    brain, runner, seat, _, ctl = _timed_layout(demo, monkeypatch, coop=True)
    ctl["battle_sim_level"] = level
    assert seat.layout_control.is_coop
    seat.layout_control.turn_started = time.monotonic() - coop_turn_prep_limit_sec(seat.state["round"]) + 9
    monkeypatch.setattr(brain, "_predict_layout_candidate", lambda *_: pytest.fail("out of prep time"))
    result = brain.layout(seat)
    assert result["sim_rerank"]["reason"] == "coop_reserve"
    assert result["plan"] == runner.plan


@pytest.mark.parametrize("coop,seconds", [(False, 10.0), (True, 1.0)])
def test_layout_clock_includes_initial_scoring(demo, monkeypatch, coop, seconds):
    from agent import alphaark_sim_rerank, alphaark_policy
    brain, runner, seat, current, _ = _timed_layout(demo, monkeypatch, coop=coop)
    calls = []
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(alphaark_sim_rerank, "time", clock)
    monkeypatch.setattr(alphaark_policy, "time", clock)

    def slow_prediction(placed, state):
        calls.append(placed)
        now[0] += seconds + 0.01
        return _fake_battle_prediction(good=False)

    monkeypatch.setattr(brain, "_predict_layout_candidate", slow_prediction)
    result = brain.layout(seat)
    assert len(calls) == 1
    assert result["plan"] == current and result["plan"] != runner.plan
    assert result["sim_rerank"]["reason"] == "current_only"


@pytest.mark.parametrize("coop,step,expected", [(False, 0.025, True), (True, 0.025, True), (True, 0.15, False)])
def test_layout_reserves_wall_time_for_validation(demo, monkeypatch, coop, step, expected):
    """Local search can exhaust its time before hitting the evaluation limit."""
    from dataclasses import replace
    from agent import alphaark_policy, alphaark_sim_rerank

    brain, _, seat, _, controls = _timed_layout(demo, monkeypatch, coop=coop)
    controls["battle_sim_level"] = "auto" if coop else "deep"
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(alphaark_sim_rerank, "time", clock)
    monkeypatch.setattr(alphaark_policy, "time", clock)
    seed_calls = []

    def predict(placed, state, *, seed_count=1):
        seed_calls.append(seed_count)
        now[0] += step * seed_count
        return replace(_fake_battle_prediction(good=False), wave_match="enemy_counts", seed_count=seed_count)

    def search(seat, evaluated, best, *, max_seconds, max_evals):
        now[0] += max_seconds
        return best, [], {"used": True, "evals": 1, "reason": "time_limit"}

    monkeypatch.setattr(brain, "_predict_layout_candidate", predict)
    monkeypatch.setattr(brain, "_search_layout_candidates", search)
    meta = brain.layout(seat)["sim_rerank"]
    assert meta["used"] and meta["search"]["reason"] == "time_limit"
    if expected:
        assert seed_calls == [1, 1, 3, 3]
        assert meta["validation"]["evals"] == 6
    else:
        assert seed_calls == [1, 1] and "validation" not in meta
    assert now[0] - 100.0 <= (1.0 if coop else 10.0)


def test_layout_coop_clock_includes_native_generation(demo, monkeypatch):
    from agent import alphaark_policy, alphaark_sim_rerank
    brain, runner, seat, _, _ = _timed_layout(demo, monkeypatch, coop=True)
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(alphaark_sim_rerank, "time", clock)
    monkeypatch.setattr(alphaark_policy, "time", clock)
    request = runner.request

    def delayed_engine(*args, **kwargs):
        now[0] += 1.02
        return request(*args, **kwargs)

    monkeypatch.setattr(runner, "request", delayed_engine)
    monkeypatch.setattr(brain, "_predict_layout_candidate", lambda *_: pytest.fail("no time left"))
    result = brain.layout(seat)
    assert result["plan"] == runner.plan
    assert result["sim_rerank"]["reason"] == "engine_time"


def test_layout_coop_limits_search_and_does_not_resample(demo, monkeypatch):
    brain, runner, seat, _, _ = _timed_layout(demo, monkeypatch, coop=True)
    predict = Mock(return_value=_fake_battle_prediction(good=False))
    monkeypatch.setattr(brain, "_predict_layout_candidate", predict)
    result = brain.layout(seat)
    assert result["sim_rerank"]["used"]
    assert 2 <= predict.call_count <= 40
    assert runner._layout_requests == 1


def test_layout_responds_to_stop_during_search(demo, monkeypatch):
    brain, runner, seat, _, _ = _timed_layout(demo, monkeypatch)
    predict = Mock(return_value=_fake_battle_prediction(good=False))
    monkeypatch.setattr(brain, "_predict_layout_candidate", predict)
    seat.layout_control.stopped = lambda: predict.call_count >= 3
    result = brain.layout(seat)
    assert result["sim_rerank"]["reason"] == "interrupted"
    assert result["plan"] == runner.plan and predict.call_count == 3


def test_layout_reranks_candidates_with_battle_simulation(demo, monkeypatch):
    from agent.alphaark_sim_rerank import format_layout_rerank_note
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    st.wave_enemy_key = "enemy_demo"
    st.wave_enemies = [{"id": "enemy_demo", "count": 3}]
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    calls = []

    def fake_predict(self, env, placed, **kwargs):
        calls.append(kwargs)
        good = any(p.facing == alt_dir for p in placed)
        return _fake_battle_prediction(good=good, round_num=kwargs.get("round_num", 2))

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"] == r.candidates[1]["plan"]
    assert layout["picked"] == 1
    assert layout["sim_rerank"]["used"] is True
    assert layout["sim_rerank"]["changed"] is True
    assert layout["sim_rerank"]["candidates"] == 2
    assert "推演用时" in format_layout_rerank_note(layout)
    assert layout["sim_rerank"]["original_candidate"] == 1
    assert layout["sim_rerank"]["picked_candidate"] == 2
    assert layout["sim_rerank"]["original"]["expected_leaks"] == 2.0
    assert layout["sim_rerank"]["picked"]["expected_leaks"] == 0.0
    assert b.last_layout_rerank == layout["sim_rerank"]
    assert len(calls) == 2 and all(c["wave_enemy_key"] == "enemy_demo" for c in calls)
    assert all(c.get("wave_enemies") == [{"id": "enemy_demo", "count": 3}] for c in calls)
    assert all(c["round_num"] == 2 for c in calls)
    note = format_layout_rerank_note(layout)
    assert "换用候选 #2" in note and "漏怪" in note


def test_layout_rerank_prefers_current_board_when_no_candidate_better(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    one_flipped = copy.deepcopy(base)
    one_flipped[0]["dir"] = alt_dir
    r.plan = copy.deepcopy(flipped)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(one_flipped), score=1.0, picked=False, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=1.0, picked=True, current=False),
    ]
    calls = []

    def fake_predict(self, env, placed, **kwargs):
        calls.append(placed)
        good = [p.facing for p in placed] == [p["dir"] for p in base]
        return _fake_battle_prediction(good=good, round_num=kwargs.get("round_num", 2))

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"] == base
    assert layout["picked"] is None
    meta = layout["sim_rerank"]
    assert meta["used"] is True
    assert meta["current_included"] is True
    assert meta["baseline_source"] == "current_board"
    assert meta["picked_source"] == "current_board"
    assert meta["changed"] is False
    assert meta["current"] == meta["search_before"] == meta["picked"]
    assert meta["original_candidate"] == 3
    assert meta["picked_candidate"] == 3
    assert meta["original_engine_index"] is None
    assert len(calls) == 3


@pytest.mark.parametrize("tiny_budget", [False, True])
def test_layout_rerank_validates_top_candidates_with_multiple_seeds(demo, monkeypatch, tiny_budget):
    from agent.alphaark_sim_rerank import format_layout_rerank_note
    from agent.battle_advisor import BattleAdvisor, BattlePrediction, WaveOutcome

    o, b, r, st, _ = demo
    st.wave_enemy_key = "enemy_demo"
    st.wave_enemies = [{"id": "enemy_demo", "count": 2}]
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    calls = []

    def fake_predict(self, env, placed, **kwargs):
        seeds = int(kwargs.get("seed_count", 1) or 1)
        calls.append(seeds)
        all_flipped = all(p.facing == alt_dir for p in placed)
        if seeds > 1 and all_flipped:
            win, leaks, hp_loss = 2.0 / 3.0, 0.67, 0.67
        elif seeds > 1:
            win, leaks, hp_loss = 0.0, 2.0, 2.0
        else:
            win = 0.0
            leaks = 2.0 if all_flipped else 1.0
            hp_loss = 2.0 if all_flipped else 1.0
        return BattlePrediction(
            round_num=2,
            win_prob=win,
            expected_hp_loss=hp_loss,
            projected_hp_after=18.0,
            projected_clear_prob=win,
            combat_power_score=80.0,
            key_threats=[],
            wave_outcomes=[WaveOutcome(
                enemy_key="enemy_demo", enemy_name="演示敌人",
                leaks=int(leaks), hp_damage=int(hp_loss), killed=9 if leaks < 1 else 8,
                total_enemies=10, flying_leaks=0, boss_hp_remaining=0.0, duration_sec=30.0,
                operator_deaths=0, samples=seeds, clear_rate=win,
            )],
            sim_basis="exact_wave",
            expected_leaks=leaks,
            expected_operator_deaths=0.0,
            wave_match="enemy_counts",
            seed_count=seeds,
            win_prob_ci_low=0.05 if seeds > 1 else None,
            win_prob_ci_high=0.9 if seeds > 1 else None,
        )

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    if tiny_budget:
        b.battle_sim_search_evals = 3
    layout = b.layout(seat)
    meta = layout["sim_rerank"]
    assert sum(calls) <= meta["eval_limit"]
    if tiny_budget:
        assert meta["eval_limit"] == 3 and "validation" not in meta
        return
    assert layout["plan"] == flipped
    assert meta["changed"] is True
    assert meta["validation"]["seed_count"] == 3
    assert meta["validation"]["selected_changed"] is True
    assert meta["picked"]["seed_count"] == 3
    assert meta["picked"]["win_prob"] == 0.6667
    assert any(seeds == 3 for seeds in calls)
    note = format_layout_rerank_note(layout)
    assert "终选 3 种子复核" in note


def test_layout_rerank_recombines_candidate_placements_with_local_search(demo, monkeypatch):
    from agent.alphaark_sim_rerank import format_layout_rerank_note
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, _flipped, _alt_dir = _layout_candidates(seat)
    dirs = ("up", "down", "left")
    alt1 = next(d for d in dirs if d not in {base[0]["dir"], base[1]["dir"]})
    alt2 = next(d for d in dirs if d not in {base[0]["dir"], base[1]["dir"], alt1})
    cand0 = copy.deepcopy(base)
    cand0[0]["dir"] = alt1
    cand1 = copy.deepcopy(base)
    cand1[1]["dir"] = alt2
    combined = copy.deepcopy(base)
    combined[0]["dir"] = alt1
    combined[1]["dir"] = alt2
    r.plan = copy.deepcopy(cand0)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(cand0), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(cand1), score=0.9, picked=False, current=False),
    ]

    def fake_predict(self, env, placed, **kwargs):
        first_alt = placed[0].facing == alt1
        second_alt = placed[1].facing == alt2
        if first_alt and second_alt:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        if first_alt or second_alt:
            return _fake_battle_prediction_values(win=0.0, leaks=1.0, hp_loss=1.0)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"] == combined
    assert layout["picked"] is None
    meta = layout["sim_rerank"]
    assert meta["used"] is True
    assert meta["current_included"] is True
    assert meta["baseline_source"] == "current_board"
    assert meta["picked_source"] == "local_search"
    assert meta["changed"] is True
    assert meta["candidates"] == 3
    assert meta["original_candidate"] == 3
    assert meta["search_before_candidate"] == 1
    assert meta["picked_candidate"] == 4
    assert meta["search"]["evals"] == 1
    assert meta["search"]["improved"] is True
    assert meta["search"]["reason"] == "perfect"
    assert meta["current"]["expected_leaks"] == 2.0
    assert meta["search_before"]["expected_leaks"] == 1.0
    assert meta["picked"]["expected_leaks"] == 0.0
    note = format_layout_rerank_note(layout)
    assert "局部搜索 1 次" in note and "换用搜索改进" in note
    assert "当前阵" in note and "搜索前最优" in note and "最终" in note


def test_layout_rerank_local_search_relocates_operator_to_any_legal_tile(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _alt_dir = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]

    def fake_predict(self, env, placed, **kwargs):
        if placed[0].col == 1 and placed[0].row == 3 and placed[0].facing == "down":
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        return _fake_battle_prediction_values(win=0.0, leaks=4.0, hp_loss=4.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"][0]["cell"] == [1, 3]
    assert layout["plan"][0]["dir"] == "down"
    assert layout["plan"][1] == base[1]
    meta = layout["sim_rerank"]
    assert meta["picked_source"] == "local_search"
    assert meta["changed"] is True
    assert meta["search"]["improved"] is True
    assert meta["search"]["reason"] == "perfect"
    assert meta["picked"]["expected_leaks"] == 0.0


def test_layout_rerank_local_search_swaps_two_operator_cells(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _alt_dir = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    first_cell = base[0]["cell"]
    second_cell = base[1]["cell"]

    def fake_predict(self, env, placed, **kwargs):
        swapped = (
            [placed[0].col, placed[0].row] == second_cell
            and [placed[1].col, placed[1].row] == first_cell
        )
        if swapped:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        return _fake_battle_prediction_values(win=0.0, leaks=4.0, hp_loss=4.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"][0]["cell"] == second_cell
    assert layout["plan"][1]["cell"] == first_cell
    assert layout["plan"][0]["dir"] == base[0]["dir"]
    assert layout["plan"][1]["dir"] == base[1]["dir"]
    meta = layout["sim_rerank"]
    assert meta["picked_source"] == "local_search"
    assert meta["search"]["improved"] is True
    assert meta["search"]["reason"] == "perfect"


def test_layout_rerank_local_search_reorients_operator_in_place(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    target_dir = next(
        d for d in ("up", "down", "left")
        if d not in {p["dir"] for p in base} and d != alt_dir
    )
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]

    def fake_predict(self, env, placed, **kwargs):
        if placed[0].facing == target_dir:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        return _fake_battle_prediction_values(win=0.0, leaks=4.0, hp_loss=4.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"][0]["cell"] == base[0]["cell"]
    assert layout["plan"][0]["dir"] == target_dir
    assert layout["plan"][1]["cell"] == base[1]["cell"]
    assert layout["plan"][1]["dir"] == base[1]["dir"]
    meta = layout["sim_rerank"]
    assert meta["picked_source"] == "local_search"
    assert meta["search"]["improved"] is True
    assert meta["search"]["reason"] == "perfect"


def test_layout_rerank_local_search_can_be_disabled(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    b.battle_sim_search_evals = 0
    seat = b.observe(o, st)
    base, _flipped, _alt_dir = _layout_candidates(seat)
    dirs = ("up", "down", "left")
    alt1 = next(d for d in dirs if d not in {base[0]["dir"], base[1]["dir"]})
    alt2 = next(d for d in dirs if d not in {base[0]["dir"], base[1]["dir"], alt1})
    cand0 = copy.deepcopy(base)
    cand0[0]["dir"] = alt1
    cand1 = copy.deepcopy(base)
    cand1[1]["dir"] = alt2
    r.plan = copy.deepcopy(cand0)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(cand0), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(cand1), score=0.9, picked=False, current=False),
    ]

    def fake_predict(self, env, placed, **kwargs):
        first_alt = placed[0].facing == alt1
        second_alt = placed[1].facing == alt2
        if first_alt and second_alt:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        if first_alt or second_alt:
            return _fake_battle_prediction_values(win=0.0, leaks=1.0, hp_loss=1.0)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"] == cand0
    meta = layout["sim_rerank"]
    assert meta["picked_source"] == "engine_candidate"
    assert meta["search"]["evals"] == 0
    assert meta["search"]["improved"] is False
    assert meta["search"]["reason"] == "disabled"


def test_layout_rerank_recurses_with_fresh_loop_candidates(demo, monkeypatch):
    from agent.alphaark_sim_rerank import format_layout_rerank_note
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    partial = copy.deepcopy(base)
    partial[0]["dir"] = alt_dir
    occupied = {tuple(p["cell"]) for p in base}
    free_cells = sorted(
        {(int(c), int(y)) for c, y, _ in seat.state["tiles"]} - occupied
    )
    assert len(free_cells) >= 2
    advanced = copy.deepcopy(base)
    advanced[0]["cell"] = list(free_cells[0])
    advanced[1]["cell"] = list(free_cells[1])
    r.extra_layout_replies = [dict(
        plan=copy.deepcopy(advanced),
        source="scorer",
        scored=1,
        samples=16,
        picked=0,
        candidates=[
            dict(index=0, plan=copy.deepcopy(advanced), score=1.0, picked=True, current=False),
        ],
    )]

    partial_sig = {(p["uid"], p["cell"][0], p["cell"][1], p["dir"]) for p in partial}
    advanced_sig = {(p["uid"], p["cell"][0], p["cell"][1], p["dir"]) for p in advanced}

    def fake_predict(self, env, placed, **kwargs):
        current = {(p.col, p.row, p.facing) for p in placed}
        # The predictor receives PlacedUnit objects, so compare using cell/facing twice.
        if len(placed) == 2 and current == {(c, y, d) for _, c, y, d in advanced_sig}:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        if len(placed) == 2 and current == {(c, y, d) for _, c, y, d in partial_sig}:
            return _fake_battle_prediction_values(win=0.0, leaks=1.0, hp_loss=1.0)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    original_search = b._search_layout_candidates
    search_budgets = []

    def spy_search(seat_arg, evaluated, start_entry, **kwargs):
        search_budgets.append(dict(kwargs))
        return original_search(seat_arg, evaluated, start_entry, **kwargs)

    monkeypatch.setattr(b, "_search_layout_candidates", spy_search)
    layout = b.layout(seat)
    assert layout["plan"] == advanced
    meta = layout["sim_rerank"]
    assert meta["changed"] is True
    assert meta["candidates"] == 3
    assert meta["picked_source"] == "engine_candidate"
    assert meta["picked_engine_batch"] == 1
    assert layout["picked"] is None
    assert meta["first_search"]["expected_leaks"] == 1.0
    assert meta["picked"]["expected_leaks"] == 0.0
    assert meta["search"]["rounds"] == 2
    assert meta["search"]["improved"] is True
    assert meta["search"]["recursive_stop"] == "perfect"
    assert len(search_budgets) == 2
    assert meta["initial_evals"] == meta["candidate_evals"] - 1
    assert search_budgets[0]["max_evals"] == 400 - meta["initial_evals"]
    assert 0.0 < search_budgets[0]["max_seconds"] <= 10.0
    assert 0 < search_budgets[1]["max_evals"] < 400
    assert 0.0 < search_budgets[1]["max_seconds"] <= 10.0
    layout_states = [state for op, state in r.calls if op == "layout"]
    assert len(layout_states) == 2
    assert layout_states[1]["seed"] == seat.state["seed"] + 1
    assert {(p["uid"], p["cell"][0], p["cell"][1], p["dir"]) for p in layout_states[1]["board"]} == partial_sig
    note = format_layout_rerank_note(layout)
    assert "2 轮" in note and "首轮最优" in note and "换用候选" in note


@pytest.mark.parametrize("reason", ["eval_limit", "time_limit"])
def test_layout_rerank_does_not_recurse_after_interrupted_search(demo, monkeypatch, reason):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    partial = copy.deepcopy(base)
    partial[0]["dir"] = alt_dir
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]

    def fake_predict(self, env, placed, **kwargs):
        if placed[0].facing == alt_dir and placed[1].facing == base[1]["dir"]:
            return _fake_battle_prediction_values(win=0.0, leaks=1.0, hp_loss=1.0)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    original_search = b._search_layout_candidates

    def interrupted_search(seat_arg, evaluated, start_entry, **kwargs):
        chosen, entries, meta = original_search(seat_arg, evaluated, start_entry, **kwargs)
        meta = dict(meta)
        meta["reason"] = reason
        return chosen, entries, meta

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    monkeypatch.setattr(b, "_search_layout_candidates", interrupted_search)
    layout = b.layout(seat)
    assert layout["plan"] == partial
    meta = layout["sim_rerank"]
    assert meta["search"]["reason"] == reason
    assert "rounds" not in meta["search"]
    assert "first_search" not in meta
    assert len([1 for op, _ in r.calls if op == "layout"]) == 1


def test_layout_rerank_recurses_after_early_local_optimum_without_improvement(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _ = _layout_candidates(seat)
    occupied = {tuple(p["cell"]) for p in base}
    free_cells = sorted(
        {(int(c), int(y)) for c, y, _ in seat.state["tiles"]} - occupied
    )
    assert len(free_cells) >= 2
    advanced = copy.deepcopy(base)
    advanced[0]["cell"] = list(free_cells[0])
    advanced[1]["cell"] = list(free_cells[1])
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    r.extra_layout_replies = [dict(
        plan=copy.deepcopy(advanced),
        source="scorer",
        scored=1,
        samples=16,
        picked=0,
        candidates=[
            dict(index=0, plan=copy.deepcopy(advanced), score=1.0, picked=True, current=False),
        ],
    )]
    advanced_sig = {(p["uid"], p["cell"][0], p["cell"][1], p["dir"]) for p in advanced}

    def fake_predict(self, env, placed, **kwargs):
        current = {(p.col, p.row, p.facing) for p in placed}
        if len(placed) == 2 and current == {(c, y, d) for _, c, y, d in advanced_sig}:
            return _fake_battle_prediction_values(win=1.0, leaks=0.0, hp_loss=0.0, killed=10)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    meta = layout["sim_rerank"]
    assert layout["plan"] == advanced
    assert meta["changed"] is True
    assert meta["search"]["rounds"] == 2
    assert meta["search"]["recursive_stop"] == "perfect"
    assert meta["first_search"]["expected_leaks"] == meta["search_before"]["expected_leaks"]
    assert len([1 for op, _ in r.calls if op == "layout"]) == 2


def test_layout_rerank_recursion_can_be_limited_to_one_round(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    b.battle_sim_search_rounds = 1
    seat = b.observe(o, st)
    base, flipped, alt_dir = _layout_candidates(seat)
    partial = copy.deepcopy(base)
    partial[0]["dir"] = alt_dir
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    r.extra_layout_replies = [dict(
        plan=copy.deepcopy(flipped),
        source="scorer",
        scored=1,
        samples=16,
        picked=0,
        candidates=[
            dict(index=0, plan=copy.deepcopy(flipped), score=1.0, picked=True, current=False),
        ],
    )]

    def fake_predict(self, env, placed, **kwargs):
        if placed[0].facing == alt_dir and placed[1].facing == base[1]["dir"]:
            return _fake_battle_prediction_values(win=0.0, leaks=1.0, hp_loss=1.0)
        return _fake_battle_prediction_values(win=0.0, leaks=2.0, hp_loss=2.0)

    monkeypatch.setattr(BattleAdvisor, "predict_battle", fake_predict)
    layout = b.layout(seat)
    assert layout["plan"] == partial
    meta = layout["sim_rerank"]
    assert meta["search"]["improved"] is True
    assert "rounds" not in meta["search"]
    assert len(r.extra_layout_replies) == 1
    assert len([1 for op, _ in r.calls if op == "layout"]) == 1


def test_layout_rerank_keeps_original_when_simulation_ties(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _ = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=7, plan=copy.deepcopy(flipped), score=1.0, picked=False, current=False),
        dict(index=3, plan=copy.deepcopy(base), score=0.9, picked=True, current=False),
    ]
    monkeypatch.setattr(
        BattleAdvisor, "predict_battle",
        lambda self, env, placed, **kwargs: _fake_battle_prediction(good=False),
    )
    layout = b.layout(seat)
    assert layout["plan"] == base
    assert layout["sim_rerank"]["used"] is True
    assert layout["sim_rerank"]["changed"] is False
    assert layout["sim_rerank"]["original_candidate"] == 2
    assert layout["sim_rerank"]["picked_candidate"] == 2
    assert layout["sim_rerank"]["original_engine_index"] == 3
    assert layout.get("picked") == 3
    # 首轮很快收敛且还有预算时会换种子再问一次引擎；测试运行器返回重复候选，
    # 因此不会产生新的待评估阵型，最终仍然保留原阵。
    assert len([1 for op, _ in r.calls if op == "layout"]) == 2


def test_layout_rerank_falls_back_to_original_on_prediction_error(demo, monkeypatch):
    from agent.battle_advisor import BattleAdvisor

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _ = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]

    def broken(self, env, placed, **kwargs):
        raise RuntimeError("simulator unavailable")

    monkeypatch.setattr(BattleAdvisor, "predict_battle", broken)
    layout = b.layout(seat)
    assert layout["plan"] == base
    assert layout["sim_rerank"]["used"] is False
    assert layout["sim_rerank"]["reason"] == "prediction_failed"
    assert "simulator unavailable" in layout["sim_rerank"]["error"]


def test_layout_rerank_is_skipped_for_stable_variant(demo):
    from agent.alphaark_policy import STABLE_ID

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    base, flipped, _ = _layout_candidates(seat)
    r.plan = copy.deepcopy(base)
    r.candidates = [
        dict(index=0, plan=copy.deepcopy(base), score=1.0, picked=True, current=False),
        dict(index=1, plan=copy.deepcopy(flipped), score=0.9, picked=False, current=False),
    ]
    b.variant = STABLE_ID
    layout = b.layout(seat)
    assert layout["plan"] == base
    assert "sim_rerank" not in layout


def test_purchase_never_simulates_decisions(demo):
    o, b, r, st, _ = demo
    b.env.step = Mock(side_effect=AssertionError)
    from agent.onnx_brain import ACT_BUY_START
    b.observe(o, st)
    b.apply_shadow_action(ACT_BUY_START + 3)
    assert b.env.shop[3].bought and b.counts["buys"] == 1
    b.env.step.assert_not_called()
    assert b.env.money == st.money


def test_blank_shop_needs_receipts_for_all_slots_until_refresh(demo):
    from agent.onnx_brain import ACT_BUY_START
    o, b, r, st, _ = demo
    st.shop_cards[4] = ShopSlotReading(4, "霜叶", "operator")
    b.sync_live_state(st)
    b.observe(o, st)
    st.shop_cards.clear()
    for pos in range(2, 6):
        with pytest.raises(AlphaArkError, match="商店卡牌均未确认"):
            b.observe(o, st)
        b.apply_shadow_action(ACT_BUY_START + pos)
    assert not b.observe(o, st).slots
    b.record("refresh")
    with pytest.raises(AlphaArkError, match="商店卡牌均未确认"):
        b.observe(o, st)


def test_contradictory_shop_price_blocks_purchase_before_input(demo):
    o, b, r, st, _ = demo
    st.shop_cards[3].price = 3
    r.rows = [dict(kind="buy", idx=0, price=2), dict(kind="end")]
    with pytest.raises(AlphaArkError, match="画面价格"):
        b.decide(b.observe(o, st), st)


def test_rest_preview_uses_native_choice_and_no_gestures(demo):
    o, b, r, st, device = demo
    r.rows = [dict(kind="buy", idx=0, price=2)]
    o._preview_rest_turn = Mock(side_effect=AssertionError("legacy preview"))
    result = o.execute_rest_turn(None, device, dict(brain="onnx", model_path="alphaark",
                                                   map_id="m10", dry_run=True, auto_ready=False))
    assert result["gestures"] == 0
    assert "拜松" in result["actions"][0]
    assert result["preview"]["decision"]["engine"] == "alphaark"
    assert not o._preview_rest_turn.called


def test_recovery_never_sends_ready_on_alphaark_errors(demo):
    o, _, _, _, device = demo
    o._finish_unattended = Mock(side_effect=AssertionError)
    o._run_rest_turn = Mock(side_effect=AlphaArkError("未成交"))
    result = o.execute_rest_turn(object(), device, {"model_path": "alphaark", "auto_recover": True})
    assert "未成交" in result["reason"] and not result["clicked"]
    assert o.read_manual_control()["paused"]
    o._finish_unattended.assert_not_called()


def test_sale_cannot_target_stale_occupant(demo):
    o, b, r, st, device = demo
    turn = AlphaArkTurn(o, b, object(), device, 1, [])
    turn.actor = Mock()
    turn._read = Mock(return_value=DetailPanelReading("角峰", "operator", elite=0))
    with pytest.raises(AlphaArkError, match="不一致"):
        turn._remove(b.observe(o, st).identity(109), sale=True)
    turn.actor.sell_bench_unit.assert_not_called()


def test_no_repeated_freeze_or_free_pick(demo):
    o, b, _, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t._pending_freeze = True
    with pytest.raises(AlphaArkError, match="冻结"):
        t._verify_previous(st)
    t._pending_freeze = False
    st.in_promo_pick = True
    t._last_offer = t._shop_sig(st)
    with pytest.raises(AlphaArkError, match="晋升"):
        t._verify_previous(st)

def test_field_recall_sell_and_link_locks(demo):
    o, b, r, st, _ = demo
    b.observe(o, st)
    b.record("field", uid=109, dest=223)
    b.record("bench", uid=225, dest=108)
    b.record("link", uid=223, dest=224)
    q = b.observe(o, st).state
    assert q["fielded"] == [223] and q["benched"] == [108] and q["links"] == [[223, 224]]
    b.record("sell", uid=223)
    assert not b.fielded and not b.links and b.counts["sells"] == 1
    st.round_num += 1
    q = b.observe(o, st).state
    assert not q["benched"] and q["steps"] == 0


def test_placement_swap_and_turn_use_empty_buffer(demo):
    o, b, r, st, device = demo
    r.plan = [dict(uid=224, cell=[4, 3], dir="left"), dict(uid=225, cell=[3, 3], dir="up")]
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.st = st
    t.deployment = Mock()
    t.deployment.visual_blocks.return_value = set()
    def place(slot, name, dest, face, source):
        assert source in o.board_unit_records and dest not in o.occupied_board_cells
        return dest, None, None
    t.deployment.place.side_effect = place
    t._reposition(b.observe(o, st))
    assert t.deployment.place.call_count == 3
    assert o.board_unit_records == {(3, 3): "霜叶", (4, 3): "拜松"}
    assert o.board_unit_meta[(3, 3)]["facing"] == "up"
    assert o.board_unit_meta[(4, 3)]["facing"] == "left"


def test_stopped_layout_persists_completed_moves_and_reports_block_before_drag(demo):
    o, b, r, st, device = demo
    r.plan = [dict(uid=224, cell=[4, 3], dir="left"), dict(uid=225, cell=[3, 3], dir="up")]
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.st = st
    t.deployment = Mock(move_blocked="")
    t.deployment.visual_blocks.return_value = set()
    saved = []
    o._save_ai_memory_snapshot = lambda **kw: saved.append((kw["phase"], dict(o.board_unit_records)))

    def place(slot, name, dest, face, source):
        if len(saved) == 1:
            return dest, [], None
        t.deployment.move_blocked = "画面显示目标格有人"
        return None, None, None

    t.deployment.place.side_effect = place
    with pytest.raises(AlphaArkError, match="换位前检查未通过，未拖动.*目标格有人"):
        t._reposition(b.observe(o, st))
    assert t.deployment.place.call_count == 2
    assert len(saved) == 2 and "换位计划" in saved[0][0] and "换位确认" in saved[1][0]
    assert set(saved[0][1]) == {(3, 3), (4, 3)}
    assert saved[1][1] == o.board_unit_records and saved[0][1] != saved[1][1]
    assert len(t.actions) == 1 and not t.ended


def test_browser_corrected_observation_is_native_not_legacy(demo):
    o, b, r, st, _ = demo
    o._last_live_state = st
    r.rows = [dict(kind="buy", idx=2, price=2)]
    action = b.preview_correction(o)
    assert action["native_action"] == "buy" and "深靛" in action["desc"]
    assert action["logit"] == 1.0 and st.money == 5


def test_end_does_not_use_local_rearrangement_or_auto_equip(demo, monkeypatch):
    o, b, r, st, device = demo
    r.rows = [dict(kind="end")]
    r.plan = [dict(uid=224, cell=[3, 3], dir="right"), dict(uid=225, cell=[4, 3], dir="right")]
    o._auto_equip_remaining = Mock(side_effect=AssertionError)
    o._plan_live_board = Mock(side_effect=AssertionError)
    o._try_trigger_closeout_in_rest = Mock(side_effect=AssertionError)
    o._submit_ready = Mock(side_effect=AssertionError)
    o._verify_turn_money = Mock(return_value=5)
    o._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability",
                        lambda capture, *a, **kw: capture())
    result = o.execute_rest_turn(None, device, dict(brain="onnx", model_path="alphaark", map_id="m10",
                                                   strategy_id="band_bonus", auto_ready=False))
    assert result["actions"] == ["结束采购，规划站位"], result
    assert result["gestures"] == 0
    assert b.teacher is None and b.session is None
    o._auto_equip_remaining.assert_not_called()
    o._plan_live_board.assert_not_called()
    o._try_trigger_closeout_in_rest.assert_not_called()
    o._submit_ready.assert_not_called()


def test_midmatch_round_jump_rechecks_before_alphaark_sees_old_round(demo):
    o, b, r, st, device = demo
    st.round_num = 5
    o._last_turn_round = 1
    b.env.round_num = 1
    r.rows = [dict(kind="end")]
    r.plan = [dict(uid=224, cell=[3, 3], dir="right"), dict(uid=225, cell=[4, 3], dir="right")]
    result = o.execute_rest_turn(None, device, dict(brain="onnx", model_path="alphaark", map_id="m10",
                                                   strategy_id="band_bonus", auto_ready=False))
    assert result["actions"] == ["结束采购，规划站位"]
    assert result["gestures"] == 0 and o._last_turn_round == 5
    assert [state["round"] for op, state in r.calls if op == "rank"] == [5]
    assert o._pending_round_glitch is None


def test_refresh_and_freeze_are_separate_and_acknowledged(demo):
    o, b, r, st, device = demo
    turn = AlphaArkTurn(o, b, object(), device, 1, [])
    turn.current = Mock()
    actor = Mock(history=[])
    r.rows = [dict(kind="refresh")]
    turn.step(actor, st, None, set(), set(), "m10", lambda _: True)
    actor.refresh_shop.assert_called_once()
    assert b.counts["refreshes"] == 1
    with pytest.raises(AlphaArkError, match="刷新"):
        turn.step(actor, st, None, set(), set(), "m10", lambda _: True)
    actor.refresh_shop.assert_called_once()


def test_confirmed_purchase_uses_native_price_and_physical_slot(demo, monkeypatch):
    o, b, r, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor = Mock(dry_run=False, k=1)
    t.st, t.locked = st, set()
    r.rows = [dict(kind="buy", idx=0, price=2)]
    choice = b.decide(b.observe(o, st), st)
    def run(purchase):
        assert purchase.card.slot == 3 and purchase.card.name == "拜松"
        assert purchase.price == 2 and purchase.paid
        from agent.main import _PurchaseReceipt
        return _PurchaseReceipt(True, True, 8, frozenset({8, 9}))
    monkeypatch.setattr(_ShopPurchase, "run", run)
    o.live_bench_summon_slots[8] = dict(name="旧召唤物")
    import numpy as np
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = t._purchase(choice, frame, set())
    assert result.money == 3 and result.bought_operator
    assert b.counts["buys"] == 1 and b.env.shop[3].bought
    assert o.live_bench_meta[8]["name"] == "拜松" and 8 not in o.live_bench_summon_slots


def test_repeated_changed_card_does_not_mask_best_action_or_sell(demo, monkeypatch):
    import numpy as np
    from agent.main import _CardChangedBeforeTouch

    o, b, r, st, device = demo
    r.rows = [dict(kind="buy", idx=0, price=2), dict(kind="sell", uid=224)]
    turn = AlphaArkTurn(o, b, object(), device, 1, [])
    actor = Mock(dry_run=False, k=1.0)
    failed = Mock(side_effect=_CardChangedBeforeTouch("选卡前变化"))
    monkeypatch.setattr(_ShopPurchase, "run", failed)
    turn._remove = Mock(side_effect=AssertionError)
    blocked = set()
    args = (actor, st, np.zeros((720, 1280, 3), dtype=np.uint8), set(), blocked, "m10", lambda _: True)
    turn.step(*args)
    with pytest.raises(AlphaArkError, match="未改选"):
        turn.step(*args)
    assert failed.call_count == 2 and blocked == set()
    assert not turn.actions
    turn._remove.assert_not_called()
    actor.select_shop_card.assert_not_called()


@pytest.mark.parametrize("item", [True, False])
def test_disappearing_unread_candidate_rescans_without_tapping(demo, item):
    o, b, r, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.st, t.locked = st, set()
    t.current = Mock()
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    t._hand = t._bag = Mock(return_value=set())
    o.inspect_point_via_detail = Mock(side_effect=AssertionError)
    seat = SimpleNamespace(state={"unknown_bench": [] if item else [0], "unknown_bag": [0] if item else []})
    assert t._resolve_unread(seat)
    assert not t._resolve_unread(seat)
    with pytest.raises(AlphaArkError, match="已变化"):
        t._read({"slot": 0, "name": "原物品"}, item=item)
    o.inspect_point_via_detail.assert_not_called()
    assert not t.actions


def test_board_sale_must_be_credited_and_vacated(demo):
    o, b, r, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor = Mock()
    t.st, t.locked = st, set()
    t._confirm = Mock()
    t.current = Mock()
    t.deployment = Mock()
    t.deployment._grid_frame.side_effect = [
        SimpleNamespace(scores={(3, 3), (4, 3)}), SimpleNamespace(scores={(4, 3)}), SimpleNamespace(scores={(4, 3)})]
    o.vision.read_money = Mock(return_value=6)
    t._remove(b.observe(o, st).identity(224), sale=True)
    t.actor.sell_board_unit.assert_called_once_with(3, 3, shop_expanded=True, unit_name="拜松")
    assert o.board_unit_records == {(4, 3): "霜叶"} and b.counts["sells"] == 1


@pytest.mark.parametrize("owner,credit,accept", [("拜松", 6, True), ("霜叶", 6, False), ("拜松", 5, False)])
def test_sale_disappearing_reserve_requires_linked_token_and_credit(demo, owner, credit, accept):
    o, b, _, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor, t.st, t.locked = Mock(), st, set()
    t._confirm, t.current, t.deployment = Mock(), Mock(), Mock()
    t.deployment._grid_frame.side_effect = [
        SimpleNamespace(scores={(3, 3), (4, 3)}), *[SimpleNamespace(scores={(4, 3)})] * 6]
    o.live_bench_summon_slots[7] = {"name": "召唤物", "owners": [owner]}
    o.live_bench_meta[7] = {"name": "召唤物", "is_summon": True}
    o.vision.detect_occupied_bench_slots.side_effect = [[7, 9]] + [[9]] * 6
    o.vision.read_money = Mock(return_value=credit)
    p = b.observe(o, st).identity(224)
    if accept:
        t._remove(p, sale=True)
        assert not o.live_bench_summon_slots and 7 not in o.live_bench_meta
        assert o._last_detected_bench_occ == [9] and b.counts["sells"] == 1
    else:
        with pytest.raises(AlphaArkError, match="离场结果无法确认"):
            t._remove(p, sale=True)
        assert 7 in o.live_bench_summon_slots and not b.counts["sells"]
    t.actor.sell_board_unit.assert_called_once()


def test_failed_bench_sale_never_replays(demo):
    o, b, _, st, device = demo
    turn = AlphaArkTurn(o, b, object(), device, 1, [])
    turn.actor = Mock()
    turn.st, turn.locked = st, set()
    turn._confirm, turn.current = Mock(), Mock()
    o.vision.read_money = Mock(return_value=5)
    with pytest.raises(AlphaArkError, match="离场结果"):
        turn._remove(b.observe(o, st).identity(109), sale=True)
    turn.actor.sell_bench_unit.assert_called_once()
    assert o.live_bench_slots == [(9, "慕斯")] and b.counts["sells"] == 0


def test_targeted_consumable_uses_native_recipient(demo):
    o, b, r, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor, t.st, t.locked = Mock(), st, set()
    t._confirm, t.current = Mock(), Mock()
    t._bag = Mock(return_value={3})
    o._check_auto_input = Mock()
    o._checked_equip_drag = Mock(return_value=(None, []))
    o._last_detected_equip_occ = [3]
    o._inspected_equip_cache[3] = DetailPanelReading("人事部记录", "equipment", confidence=1.0)
    s = b.observe(o, st)
    assert t._equip(s.identity(303), s.identity(225)) == "人事部记录"
    assert o._checked_equip_drag.call_args.args[3:5] == (3, (4, 3))
    assert not o._last_detected_equip_occ


def test_pre_move_transient_score_retries_and_persistent_score_blocks(demo):
    import numpy as np
    from agent.main import _BoardDeployment
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    actor = Mock()
    actor.w, actor.h = 1280, 720
    actor.dry_run = False
    dep = _BoardDeployment(o, object(), device, actor, b, st, 1.0, set(), lambda s: True)
    dep.frame = Mock(return_value=np.zeros((720, 1280, 3), np.uint8))
    dep.scan = Mock(return_value=(True, [9]))
    o.vision.detect_occupied_bench_slots = Mock(return_value=[9])
    o._operator_tile_allowed = Mock(return_value=True)

    # 1) 持续 3 帧都报目标格有人：必须保持阻断，绝不拖动。
    p = np.zeros((30, 36), np.uint8)
    busy = BoardScan((), {(4, 3): p, (2, 1): p}, {(4, 3): 0.80, (2, 1): 0.46})
    dep._grid_frame = Mock(return_value=busy)
    landed, _, _ = dep.place(None, "霜叶", (2, 1), "right", source=(4, 3))
    assert landed is None
    assert "画面显示目标格有人" in dep.move_blocked
    actor.move_board_unit.assert_not_called()

    # 2) 仅首帧抖动，随后连续两帧清空目标格：允许拖动并确认落格。
    p_after = np.full((30, 36), 180, np.uint8)
    clear = BoardScan((), {(4, 3): p_after, (2, 1): p}, {(4, 3): 0.80})
    after = BoardScan((), {(4, 3): p, (2, 1): p_after}, {(2, 1): 0.82})
    dep._grid_frame = Mock(side_effect=[busy, clear, clear, after, after])
    dep.last_scan_frame = np.zeros((720, 1280, 3), np.uint8)
    landed, _, _ = dep.place(None, "霜叶", (2, 1), "right", source=(4, 3))
    assert landed == (2, 1)
    assert dep.move_blocked == ""
    actor.move_board_unit.assert_called_once()


def test_bench_slots_snapshot_preserves_duplicate_operator_equips(demo):
    o, b, _, st, _ = demo
    o._last_live_state = st
    o.live_bench_slots = [(5, "空弦"), (8, "空弦")]
    o.live_bench_meta = {
        5: {"name": "空弦", "elite": False, "equips": ["灵巧涡轮手套"], "equip_items": [{"name": "灵巧涡轮手套", "elite": False}]},
        8: {"name": "空弦", "elite": True, "equips": ["奥术法阵"], "equip_items": [{"name": "奥术法阵", "elite": True}]},
    }
    o._last_detected_bench_occ = [5, 8]
    snap = o.build_ai_memory_snapshot(phase="测试整备装备")
    by_slot = {row["slot"]: row for row in snap["bench_slots"]}
    assert by_slot[5]["equips"] == ["灵巧涡轮手套"]
    assert by_slot[5]["equip_items"] == [{"name": "灵巧涡轮手套", "elite": False}]
    assert by_slot[8]["equips"] == ["奥术法阵"]
    assert by_slot[8]["equip_items"] == [{"name": "奥术法阵", "elite": True}]


def test_duplicate_link_candidate_is_skipped(demo):
    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    b.record("link", uid=b.board_uid((3, 3)), dest=b.board_uid((4, 3)))
    r.rows = [
        {"kind": "link", "source": b.board_uid((3, 3)), "target": b.board_uid((4, 3))},
        {"kind": "end"},
    ]
    choice = b.decide(seat, st)
    assert choice.kind == "end"
    assert "该摆位关联已建立" in b.last_decision["reason"]


def test_unbuyable_shop_card_dismisses_and_blocks_slot(demo):
    import numpy as np
    from agent.vision import OcrBox

    o, b, r, st, device = demo
    img = np.full((720, 1280, 3), 80, np.uint8)
    img[0:20, 0:20] = 200
    selected = img.copy()
    selected[500:700, 100:260] = 160
    card = st.shop_cards[2]
    card.norm_rect = [0.0984, 0.7264, 0.1203, 0.2597]
    o.vision.purchase_confirm_point = Mock(return_value=None)
    o.vision.purchase_card_vacated = Mock(return_value=False)
    o.vision.purchase_phase_active = Mock(return_value=True)
    o.vision.has_detail_panel = Mock(side_effect=[False, True, True, True, True, True, False])
    o.vision.read_money = Mock(return_value=5)
    o.vision.detect_occupied_equip_slots = Mock(return_value=[])
    o.vision._custom_ocr_fn = lambda _im, roi: [OcrBox("马无法购买", roi.x + 5, roi.y + 5, 60, 20, 0.99)]
    actor = Mock()
    actor.dry_run = False
    actor.timings.post_buy_wait_ms = 0
    actor.win32_seize = False
    actor.select_shop_card = Mock(return_value=(150, 600))
    frames = Mock(side_effect=[img, img, selected, selected, selected, selected, selected, selected, img])
    purchase = _ShopPurchase(o, object(), actor, frames, st, card, img, 4, set(), [])
    receipt = purchase.run()
    assert not receipt.confirmed and receipt.full is True and receipt.debit is False
    actor.dismiss_detail_safe.assert_called_once()


@pytest.mark.parametrize("generation", ["0.3.0", "0.3.1", "0.3.2"])
def test_pinned_original_weights_cannot_be_mixed_between_versions(generation):
    from agent import alphaark_runtime as aa
    generation_map = {
        "0.3.0": (aa.LEGACY_COMMIT, aa.LEGACY_WEIGHTS),
        "0.3.1": (aa.COMMIT_031, aa.WEIGHTS_031),
        "0.3.2": (aa.COMMIT, aa.WEIGHTS),
    }
    commit, weights = generation_map[generation]
    meta = {"api": 1, "commit": commit, "sha256": {**dict.fromkeys(aa._COMMON_REQUIRED, "test"), **weights}}
    assert aa._original_version(meta)["econ"] == generation
    variant = dict(meta, variant="stable")
    with pytest.raises(AlphaArkError):
        aa._original_version(variant)
    meta["sha256"]["econ-v" + generation] = "wrong"
    with pytest.raises(AlphaArkError):
        aa._original_version(meta)


@pytest.mark.skipif(not (ROOT / "manifest.json").is_file(), reason="Optional AlphaArk CPU release not installed")
class TestInstalled:
    def test_native_inference_t5_and_maps(self, game):
        o, _, _ = game
        b = o._get_brain("onnx", "alphaark")
        assert b.ops <= b.env.catalog.operators.keys()
        assert b.gear <= b.env.catalog.equipments.keys()
        assert "莫菲丝" in o.vision.matcher.shop_op_names
        st = scene(o, b)
        s = b.observe(o, st)
        assert b.runner.request("rank", s.state)["features"] == 92
        assert b.layout(s, 109)["plan"][0]["uid"] == 109
        normal = b.layout(s)
        assert normal["samples"] == 16
        assert len(normal.get("candidates") or ()) >= 2
        rerank = normal["sim_rerank"]
        assert rerank["used"] is True
        assert rerank["candidates"] >= 2
        assert rerank["current_included"] is True
        assert rerank["picked_candidate"] >= 1
        assert {"current", "search_before", "picked"} <= set(rerank)
        assert rerank["search"]["reason"] in {
            "already_perfect", "disabled", "eval_limit", "time_limit", "local_optimum", "perfect",
        }
        assert b.runner.request("layout", {**s.state, "round": 14})["samples"] == 0
        for mid, data in b.env.catalog.maps.items():
            grid = b.runner.request("tiles", dict(map=mid))["tiles"]
            assert {(c, y, t.is_high) for (c, y), t in data.tiles.items()} == {tuple(k) for k in grid}
        o._get_brain("rule", "rule:auto")
        assert not hasattr(o.vision, "_pre_alphaark_names")

    def test_native_sorts_actual_cards_not_frontend_scores(self, game):
        o, _, _ = game
        b = o._get_brain("onnx", "alphaark")
        b.observe(o, scene(o, b))
        opts = [RewardOptionReading(i, name, (i, 66), 1e4 * (2-i))
                for i, name in enumerate(("维式重锤", "盟约之币", "人事部记录"))]
        best = b.pick_reward(SimpleNamespace(kind="tactical_reward", options=opts))
        assert best in opts
        assert best is b.pick_reward(SimpleNamespace(kind="tactical_reward", options=opts[::-1]))
        opts[0] = RewardOptionReading(0, "奖励卡#1", (0, 0), 1e6)
        with pytest.raises(AlphaArkError):
            b.pick_reward(SimpleNamespace(kind="tactical_reward", options=opts))

    def test_engine_equip_ban_skips_dice_but_keeps_other_gear(self, game):
        o, _, _ = game
        b = o._get_brain("onnx", "alphaark")
        seat = {
            "api": 1, "op": "rank", "round": 2, "level": 1, "money": 10, "hp": 30,
            "board": [dict(uid=1, name="拜松", cell=[3, 0], dir="right", items=[], elite=False)],
            "bench": [],
            "bag": [dict(uid=2, name="投机骰子", slot=0, elite=False),
                    dict(uid=3, name="盟约之币", slot=1, elite=False)],
            "shop": [], "tiles": [], "bans": [], "layers": {},
        }
        ranked = b.runner.request("rank", seat)["ranked"]
        equips = [row for row in ranked if row["kind"] == "equip"]
        assert any(row["item"] == 3 for row in equips)
        # Older binaries can propose the dice. The policy-level test covers all versions.
        if b.runner.request("status")["econ"] == "0.3.2":
            assert all(row["item"] == 3 for row in equips)

    def test_serial_concurrent_protocol_and_integrity(self, monkeypatch, tmp_path):
        assert alphaark_status()["available"]
        run = AlphaArkRuntime()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(lambda x: run.request("tiles", {"map": x}), ["m01", "m10"]*4))
            assert all(len(row["tiles"]) == (19 if i % 2 == 0 else 24) for i, row in enumerate(rows))
            with pytest.raises(AlphaArkError, match="duplicate slot"):
                run.request("rank", {"bench": [dict(name="拜松", uid=i, slot=3) for i in (101, 102)]})
            installed = alphaark_status()
            assert installed["available"]
            status = run.request("status")
            assert tuple(status[k] for k in ("econ", "placement", "scorer")) == tuple(
                installed[k] for k in ("econ", "placement", "scorer")
            )
        finally:
            run.close()
        assert run._proc is None
        monkeypatch.setattr("agent.alphaark_runtime.ROOT", tmp_path)
        assert not alphaark_status()["available"]
        (tmp_path / "manifest.json").write_text('{"api":1, "commit":"wrong","sha256":{}}')
        assert not alphaark_status()["available"]


@pytest.mark.skipif(
    not (__import__("pathlib").Path(__file__).resolve().parents[1] / "models" / "alphaark_stable" / "manifest.json").is_file(),
    reason="alphaark_stable 未安装",
)
class TestAlphaArkStableInstalled:
    def test_stable_status_and_tamper_guard(self, monkeypatch, tmp_path):
        from agent.alphaark_runtime import stable_status

        assert stable_status()["available"]
        monkeypatch.setattr("agent.alphaark_runtime.STABLE_ROOT", tmp_path)
        assert not stable_status()["available"]
        (tmp_path / "manifest.json").write_text(
            '{"api":1,"commit":"393a6cae23bc9e83455260c50568ac8325348459","variant":"stable","sha256":{}}',
            encoding="utf-8",
        )
        assert not stable_status()["available"]

    def test_stable_layout_no_swap_keep_current_bad_board_and_no_link(self):
        from agent.alphaark_policy import (
            STABLE_CYCLE_PENALTY,
            STABLE_MOVE_PENALTY,
            STABLE_TURN_PENALTY,
        )
        from agent.alphaark_runtime import stable_runtime

        tiles = stable_runtime.request("tiles", {"map": "m03"})["tiles"]
        base_board = [
            {"uid": 1, "name": "折桠", "elite": False, "cell": [4, 2], "dir": "right", "items": []},
            {"uid": 2, "name": "折桠", "elite": False, "cell": [6, 3], "dir": "right", "items": []},
            {"uid": 3, "name": "镜匠", "elite": False, "cell": [5, 2], "dir": "down", "items": []},
            {"uid": 4, "name": "拉普兰德", "elite": False, "cell": [4, 3], "dir": "right", "items": []},
            {"uid": 5, "name": "乌啾", "elite": False, "cell": [4, 1], "dir": "down", "items": []},
            {"uid": 6, "name": "卡达", "elite": False, "cell": [3, 1], "dir": "right", "items": []},
        ]
        common = dict(
            map="m03",
            band="band_bonus",
            hp=30,
            level=2,
            money=0,
            upgrade=6,
            free=0,
            frozen=False,
            cap=6,
            bans=[],
            layers={},
            promo=False,
            bench=[],
            bag=[],
            shop=[],
            tiles=tiles,
            width=5,
            refreshes=2,
            buys=3,
            sells=0,
            steps=10,
            froze=False,
            fielded=[],
            benched=[],
            linked=[],
            links=[],
        )

        # 1) 连续回合不变阵容：应快速收敛并连续保持当前站位（且诊断字段齐全）
        cur = [dict(x) for x in base_board]
        kept_rounds = 0
        for rnd in range(4, 11):
            resp = stable_runtime.request(
                "layout",
                {
                    **common,
                    "round": rnd,
                    "seed": 1009 * rnd + 10,
                    "board": cur,
                    "include_current": True,
                    "match_identical": True,
                    "move_penalty": STABLE_MOVE_PENALTY,
                    "turn_penalty": STABLE_TURN_PENALTY,
                    "cycle_penalty": STABLE_CYCLE_PENALTY,
                },
            )
            assert "kept_current" in resp and "current_score" in resp and "picked_raw_score" in resp
            assert isinstance(resp["current_score"], (int, float))
            if resp["kept_current"]:
                kept_rounds += 1
            pm = {x["uid"]: (tuple(x["cell"]), x["dir"]) for x in resp["plan"]}
            for u in cur:
                c, d = pm[u["uid"]]
                u["cell"] = list(c)
                u["dir"] = d
        assert kept_rounds >= 4, f"期望至少 4 回合保持当前站位，实际 {kept_rounds}"

        # 2) 全合法格构成的极差站位：current_score 必须为有限数值且果断换位纠偏
        bad_board = [
            {"uid": 1, "name": "折桠", "elite": False, "cell": [0, 3], "dir": "left", "items": []},
            {"uid": 2, "name": "折桠", "elite": False, "cell": [1, 3], "dir": "left", "items": []},
            {"uid": 3, "name": "镜匠", "elite": False, "cell": [2, 3], "dir": "left", "items": []},
            {"uid": 4, "name": "拉普兰德", "elite": False, "cell": [3, 3], "dir": "left", "items": []},
            {"uid": 5, "name": "乌啾", "elite": False, "cell": [0, 2], "dir": "left", "items": []},
            {"uid": 6, "name": "卡达", "elite": False, "cell": [1, 2], "dir": "left", "items": []},
        ]
        bad_resp = stable_runtime.request(
            "layout",
            {
                **common,
                "round": 6,
                "seed": 1009 * 6 + 10,
                "board": bad_board,
                "include_current": True,
                "match_identical": True,
                "move_penalty": STABLE_MOVE_PENALTY,
                "turn_penalty": STABLE_TURN_PENALTY,
                "cycle_penalty": STABLE_CYCLE_PENALTY,
            },
        )
        assert isinstance(bad_resp["current_score"], (int, float))
        assert bad_resp["kept_current"] is False and bad_resp["moves"] > 0

        # 3) incremental_field：仅返回新上场干员的目标落点，不牵动现有队友
        inc_resp = stable_runtime.request(
            "layout",
            {
                **common,
                "round": 5,
                "cap": 7,
                "seed": 1009 * 5 + 10,
                "board": base_board,
                "bench": [{"uid": 107, "name": "伊桑", "elite": False, "slot": 7, "items": []}],
                "field_uid": 107,
                "incremental_field": True,
                "include_current": True,
                "match_identical": True,
            },
        )
        assert inc_resp.get("incremental") is True and inc_resp["source"] == "scorer"
        assert len(inc_resp["plan"]) == 1 and inc_resp["plan"][0]["uid"] == 107

        # 4) 首领波 R14：保留原版贪心，且 match_identical=True 时不会让两名等价干员互换
        boss_resp = stable_runtime.request(
            "layout",
            {**common, "round": 14, "seed": 1009 * 14 + 10, "board": cur, "match_identical": True},
        )
        assert boss_resp["samples"] == 0 and len(boss_resp["plan"]) == len(cur)

        # 5) 向后兼容：默认不传稳定参数时，不返回 kept_current 且行为同原版
        compat_resp = stable_runtime.request(
            "layout",
            {**common, "round": 6, "seed": 1009 * 6 + 10, "board": cur},
        )
        assert "kept_current" not in compat_resp and compat_resp["samples"] == 16

        # 6) no_link=True 时 rank 候选列表不得出现 link 动作
        link_board = [
            {"uid": 1, "name": "华法琳", "elite": False, "cell": [4, 1], "dir": "down", "items": []},
            {"uid": 2, "name": "空弦", "elite": False, "cell": [5, 1], "dir": "down", "items": []},
        ]
        r_with = stable_runtime.request(
            "rank", {**common, "round": 6, "board": link_board, "no_link": False}
        )
        r_without = stable_runtime.request(
            "rank", {**common, "round": 6, "board": link_board, "no_link": True}
        )
        assert all(x.get("kind") != "link" for x in r_without["ranked"])
        assert len(r_without["ranked"]) <= len(r_with["ranked"])

    def test_stable_identical_units_no_uid_swap_and_brain_wiring(self, game):
        from agent.alphaark_policy import STABLE_ID, STABLE_LABEL, STABLE_NO_LINK
        from agent.alphaark_runtime import stable_runtime

        tiles = stable_runtime.request("tiles", {"map": "m03"})["tiles"]
        eq_board = [
            {"uid": 1, "name": "折桠", "elite": False, "cell": [4, 2], "dir": "right", "items": []},
            {"uid": 2, "name": "折桠", "elite": False, "cell": [6, 3], "dir": "right", "items": []},
            {"uid": 3, "name": "镜匠", "elite": False, "cell": [5, 2], "dir": "down", "items": []},
        ]
        # 即使不开启惩罚、不把当前棋盘入池，只要 match_identical=True，
        # 同名同精锐同装备的折桠也不得出现无收益 UID 互换。
        base_req = dict(
            map="m03", band="band_bonus", round=6, seed=1009 * 6 + 10, hp=30, level=2,
            money=0, upgrade=6, free=0, frozen=False, cap=6, bans=[], layers={}, promo=False,
            board=eq_board, bench=[], bag=[], shop=[], tiles=tiles, width=5,
            refreshes=0, buys=0, sells=0, steps=0,
        )
        r_raw = stable_runtime.request("layout", base_req)
        raw_cells = {x["uid"]: tuple(x["cell"]) for x in r_raw["plan"]}
        # 将两张折桠故意按反 UID 放在 r_raw 的目标格，再调 match_identical=True 验证零互换
        swapped = [
            {"uid": 1, "name": "折桠", "elite": False, "cell": list(raw_cells[2]), "dir": "right", "items": []},
            {"uid": 2, "name": "折桠", "elite": False, "cell": list(raw_cells[1]), "dir": "right", "items": []},
            {"uid": 3, "name": "镜匠", "elite": False, "cell": list(raw_cells[3]), "dir": "down", "items": []},
        ]
        r_canon = stable_runtime.request(
            "layout",
            {**base_req, "board": swapped, "match_identical": True, "include_current": False, "move_penalty": 0.0},
        )
        canon_cells = {x["uid"]: tuple(x["cell"]) for x in r_canon["plan"]}
        assert canon_cells[1] == raw_cells[2] and canon_cells[2] == raw_cells[1]

        # 端到端验证 AlphaArkBrain(variant="alphaark_stable") 的参数注入与名称路由
        o, _, _ = game
        b = o._get_brain("onnx", STABLE_ID)
        assert b.variant == STABLE_ID and b.active_engine_name == STABLE_LABEL
        st = scene(o, b)
        seat = b.observe(o, st)
        lay = b.layout(seat)
        assert "kept_current" in lay and "current_score" in lay
        if STABLE_NO_LINK:
            seen_reqs = []
            orig_req = b.runner.request

            def _spy(op, state=None):
                seen_reqs.append((op, dict(state or {})))
                return orig_req(op, state)

            b.runner.request = _spy
            try:
                b.decide(seat, st)
            finally:
                b.runner.request = orig_req
            rank_reqs = [q for op, q in seen_reqs if op == "rank"]
            assert rank_reqs and rank_reqs[0].get("no_link") is True



def test_checked_equip_drag_to_bench_uses_collapsed_bench_point(demo):
    o, _, _, _, device = demo
    actor = Mock(w=1280, h=720)
    o._check_auto_input = Mock()
    o._scan_equip_slots_safe = Mock(return_value=[])
    o._last_equip_readings = []
    res = o._checked_equip_drag(
        None, device, actor, 1, None, [1],
        expanded=True, scale=1.0, locked=False, bench_slot=8,
    )
    assert res is not None and res[1] == []
    actor.equip_to_pixel.assert_called_once()
    eq_idx, pt = actor.equip_to_pixel.call_args.args
    assert eq_idx == 1
    assert pt == o.geo.recall_bench_drop_point(8, 1280, 720)
    assert pt != o.geo.bench_slot_point(8, 1280, 720, shop_expanded=True, k=1.0)



def test_checked_equip_drag_allows_question_round_and_blocks_leave(demo):
    from agent.main import _AutoInputStopped
    from agent.vision import LiveScreenState

    o, _, _, _, device = demo
    actor = Mock(w=1280, h=720)
    o._check_auto_input = Mock()
    o._last_observed_ocr_round = 14
    o._last_observed_question_round = True
    o._last_equip_readings = []
    o.vision.is_sell_overlay_visible = Mock(return_value=False)

    q_state = LiveScreenState(
        width=1280, height=720, is_rest_phase=True, is_ready=False, is_battle=False,
        shop_expanded=True, in_promo_pick=False, round_num=None, is_question_round=True,
    )
    o.vision.read_state = Mock(return_value=q_state)
    o._scan_equip_slots_safe = Mock(side_effect=[[4], [], []])
    res = o._checked_equip_drag(
        object(), device, actor, 4, (2, 1), [4],
        expanded=True, scale=1.0, locked=False,
    )
    assert res is not None and res[1] == []

    # 一旦离开回合 ??（is_question_round=False），仍必须立即中断
    left_state = LiveScreenState(
        width=1280, height=720, is_rest_phase=True, is_ready=False, is_battle=False,
        shop_expanded=True, in_promo_pick=False, round_num=None, is_question_round=False,
    )
    o.vision.read_state = Mock(return_value=left_state)
    with pytest.raises(_AutoInputStopped, match="穿装复核时已离开原休整回合"):
        o._checked_equip_drag(
            object(), device, actor, 4, (2, 1), [4],
            expanded=True, scale=1.0, locked=False,
        )



def test_move_board_unit_inserts_detour_when_cross_camera_endpoints_overlap():
    from agent.actions import NativeMaaActions
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir

    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    geo._shifted_hand_frame = (1280, 720)
    moves: list[tuple[int, int]] = []

    class _FakeCtrl:
        def post_touch_down(self, x, y):
            return SimpleNamespace(wait=lambda: None, succeeded=True)

        def post_touch_move(self, x, y):
            moves.append((x, y))
            return SimpleNamespace(wait=lambda: None, succeeded=True)

        def post_touch_up(self):
            return SimpleNamespace(wait=lambda: None, succeeded=True)

    actor = NativeMaaActions(_FakeCtrl(), geo, 1280, 720, dry_run=False)
    actor._sleep = lambda _ms: None
    origin = geo.board_cell_point(2, 1, 1280, 720, shop_expanded=True, is_drag_start=True)
    target = geo.deploy_drag_target(2, 0, 1280, 720, shop_expanded=True)
    actor.move_board_unit(2, 1, 2, 0, shop_expanded=True, unit_name="逻各斯")
    assert moves and moves[-1] == (target.x, target.y)
    max_disp = max(((x - origin.x) ** 2 + (y - origin.y) ** 2) ** 0.5 for x, y in moves)
    assert max_disp >= 45.0

    # 长距离换位不插多余绕行（首尾单调移动）
    moves.clear()
    actor.move_board_unit(0, 3, 2, 1, shop_expanded=True, unit_name="铃兰")
    assert len(moves) == 8



def test_pick_reward_bounty_disambiguates_same_name_and_solo_wording(demo):
    _, b, runner, _, _ = demo
    runner.request = Mock(return_value={"ranked": [{"kind": "card", "idx": 1, "logit": 2.5}]})
    opts = [
        SimpleNamespace(
            col_idx=2, label="悬赏·损伤II",
            raw_text="悬赏·损伤II 为自身接下来两场作战添加1只控潮术师，将其击倒获得2资金",
        ),
        SimpleNamespace(
            col_idx=0, label="悬赏·持续I",
            raw_text="悬赏·持续I 为自身接下来两场作战添加1只萨卡兹枯朽战士，将其击倒获得1资金",
        ),
        SimpleNamespace(
            col_idx=1, label="悬赏·损伤ⅡI",
            raw_text="悬赏·损伤ⅡI 为自身接下来两场作战添加1只无胃 盟清扫小队，将其击倒者获得2资金",
        ),
    ]
    picked = b.pick_reward(SimpleNamespace(kind="bounty", options=opts))
    assert picked.col_idx == 1
    sent_cards = runner.request.call_args.args[1]["cards"]
    assert [c["id"] for c in sent_cards] == ["enemyeffect_20_1", "enemyeffect_20_5", "enemyeffect_12_5"]

    bad_opts = [
        SimpleNamespace(col_idx=0, label="悬赏·持续I", raw_text="悬赏·持续I 乱码无法识别"),
        SimpleNamespace(
            col_idx=1, label="悬赏·损伤II",
            raw_text="悬赏·损伤II 为自身接下来两场作战添加1只控潮术师，将其击倒获得2资金",
        ),
    ]
    with pytest.raises(AlphaArkError, match="奖励第 1 列无法唯一匹配"):
        b.pick_reward(SimpleNamespace(kind="bounty", options=bad_opts))



def test_reward_decision_reading_sorts_card_lines_and_boundary_for_bounty(demo):
    import numpy as np
    from agent.vision import OcrBox, StrongholdVision
    from agent.onnx_brain import resolve_data_dir

    o, b, runner, _, _ = demo
    runner.request = Mock(return_value={"ranked": [{"kind": "card", "idx": 1, "logit": 1.8}]})

    def fake_ocr(_img, rect):
        if rect.y == 0:
            return [OcrBox("悬赏决策", 180, 30, 140, 30)]
        return [
            # 卡 1
            OcrBox("悬赏·持续I", 290, 295, 130, 26),
            OcrBox("为自身接下来两场作战添加1只萨卡兹", 185, 368, 250, 22),
            OcrBox("枯朽战士，将其击倒获得1资金", 185, 396, 230, 22),
            # 卡 2（右侧标题 + 左侧分段两行描述，含靠右 0.622 的尾部词段）
            OcrBox("悬赏·损伤II", 635, 295, 130, 26),
            OcrBox("为自身接下来两场作战添加1只", 530, 368, 230, 22),
            OcrBox("无胃", 772, 368, 48, 22),
            OcrBox("盟清扫小队，将其击倒获得2资金", 530, 396, 250, 22),
            # 卡 3
            OcrBox("悬赏·损伤II", 975, 295, 130, 26),
            OcrBox("为自身接下来两场作战添加1只控潮", 875, 368, 240, 22),
            OcrBox("术师，将其击倒获得2资金", 875, 396, 210, 22),
        ]

    vis = StrongholdVision(o.geo, resolve_data_dir(), ocr_fn=fake_ocr)
    reading = vis.read_reward_decision_screen(None, np.zeros((720, 1280, 3), dtype=np.uint8))
    assert reading is not None and reading.kind == "bounty"
    picked = b.pick_reward(reading)
    assert picked.col_idx == 1
    sent_cards = runner.request.call_args.args[1]["cards"]
    assert [c["id"] for c in sent_cards] == ["enemyeffect_20_1", "enemyeffect_20_5", "enemyeffect_12_5"]


def test_alphaark_read_board_retries_transient_single_frame_miss(demo):
    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor = Mock(w=1280, h=720)
    t.st, t.locked = st, set()
    t.current = Mock(return_value="frame")
    t.deployment = Mock()
    t.deployment._grid_frame.side_effect = [
        SimpleNamespace(scores={(4, 3): 0.9}),
        SimpleNamespace(scores={(3, 3): 0.85, (4, 3): 0.9}),
    ]
    expected_rd = DetailPanelReading("拜松", "operator", confidence=1.0, elite=0)
    o.inspect_point_via_detail = Mock(return_value=expected_rd)
    rd = t._read({"cell": [3, 3], "name": "拜松"})
    assert rd is expected_rd
    t.actor._sleep.assert_called_once_with(140)
    o.inspect_point_via_detail.assert_called_once()


def test_alphaark_auto_reconcile_recovers_after_merge_and_promo_popup(demo, monkeypatch):
    o, b, r, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    r.rows = [dict(kind="end")]
    r.plan = [dict(uid=224, cell=[3, 3], dir="right"), dict(uid=225, cell=[4, 3], dir="right")]
    o._verify_turn_money = Mock(return_value=5)
    o._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    calls = {"n": 0, "reset": 0}
    orig_step = AlphaArkTurn.step
    orig_reset = AlphaArkTurn.reset_after_reconcile

    def flaky_step(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        return orig_step(self, *args, **kwargs)

    def track_reset(self):
        calls["reset"] += 1
        return orig_reset(self)

    monkeypatch.setattr(AlphaArkTurn, "step", flaky_step)
    monkeypatch.setattr(AlphaArkTurn, "reset_after_reconcile", track_reset)
    o._self_heal_alphaark_state = Mock(return_value=True)

    result = o.execute_rest_turn(
        None,
        device,
        dict(brain="onnx", model_path="alphaark", map_id="m10", strategy_id="band_bonus", auto_ready=False),
    )
    assert calls["n"] == 2
    assert calls["reset"] == 1
    o._self_heal_alphaark_state.assert_called_once()
    assert not o.read_manual_control()["paused"]
    assert result["actions"] == ["结束采购，规划站位"]


def test_alphaark_auto_reconcile_respects_max_heals_and_hard_blocks(demo, monkeypatch):
    o, b, r, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    r.rows = [dict(kind="end")]
    o._verify_turn_money = Mock(return_value=5)
    o._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    # 1) 硬阻断错误绝不触发自动对账
    for msg in ("晋升界面提示满员，未自动卖人", "余额被手动锁定，无法核对连续交易，请先解除", "收到人工指令，暂停当前操作"):
        assert not o._can_auto_reconcile_alphaark(AlphaArkError(msg), {}, 0)

    # 2) 可自愈错误超过单回合上限（默认 3 次）后必须安全暂停，避免死循环
    monkeypatch.setattr(
        AlphaArkTurn,
        "step",
        Mock(
            side_effect=[
                AlphaArkError("场上 [1, 1] 无法确认占用"),
                AlphaArkError("场上 [1, 2] 无法确认占用"),
                AlphaArkError("场上 [1, 3] 无法确认占用"),
                AlphaArkError("场上 [1, 4] 无法确认占用"),
            ]
        ),
    )
    o._self_heal_alphaark_state = Mock(return_value=True)
    result = o.execute_rest_turn(
        None,
        device,
        dict(brain="onnx", model_path="alphaark", map_id="m10", strategy_id="band_bonus", auto_ready=False),
    )
    assert o._self_heal_alphaark_state.call_count == 3
    assert o.read_manual_control()["paused"]
    assert "无法确认占用" in result["reason"]


def test_self_heal_alphaark_state_rebuilds_board_elite_and_equips_from_detail_panel(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    actor = Mock(w=1280, h=720)

    # 模拟 R5 卖出后触发三合一并弹出免费 4 阶晋升：场上只剩 (3,3) 精锐拜松 + (4,3) 霜叶，整备空，装备 #4 有灵巧涡轮手套
    st.in_promo_pick = True
    st.money = 4
    st.remaining_deploy = b.env.deploy_cap - 2
    o.match_map_id = "m10"
    o.board_unit_records = {(2, 3): "拜松", (3, 3): "拜松", (4, 3): "霜叶"}
    o.occupied_board_cells = {(2, 3), (3, 3), (4, 3)}
    o.board_unit_meta = {
        (2, 3): {"name": "拜松", "elite": False, "facing": "right", "equips": []},
        (3, 3): {"name": "拜松", "elite": False, "facing": "down", "equips": []},
        (4, 3): {"name": "霜叶", "elite": False, "facing": "left", "equips": []},
    }
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.read_state = Mock(return_value=st)
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 3): 0.9, (4, 3): 0.88}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3), (4, 3), (2, 3)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[4])

    def fake_inspect(_ctx, _ctrl, _actor, pt, expected_kind="operator", label="", **_kw):
        if expected_kind == "equipment":
            return DetailPanelReading("灵巧涡轮手套", "equipment", confidence=1.0, elite=0, panel_opened=True)
        if "(3, 3)" in label:
            return DetailPanelReading("拜松", "operator", confidence=1.0, elite=1, equips=["精准狙击镜"], panel_opened=True)
        if "(4, 3)" in label:
            return DetailPanelReading("霜叶", "operator", confidence=1.0, elite=0, equips=[], panel_opened=True)
        return DetailPanelReading(None, None, confidence=0.0, panel_opened=False)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    healed = o._self_heal_alphaark_state(
        object(),
        device,
        actor,
        b,
        1.0,
        set(),
        o._state_round_token(st),
        reason="回合、镜头或详情遮挡发生变化，停止触控",
        heal_idx=1,
    )
    assert healed is True
    assert o.board_unit_records == {(3, 3): "拜松", (4, 3): "霜叶"}
    assert o.board_unit_meta[(3, 3)]["elite"] is True
    assert o.board_unit_meta[(3, 3)]["facing"] == "down"
    assert o.board_unit_meta[(3, 3)]["equips"] == ["精准狙击镜"]
    assert o.live_bench_slots == []
    assert 4 in o._inspected_equip_cache and o._inspected_equip_cache[4].name == "灵巧涡轮手套"


def test_pre_move_below_overlap_probe_allows_empty_and_blocks_real_unit(demo):
    import numpy as np
    from agent.main import _BoardDeployment
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    actor = Mock()
    actor.w, actor.h = 1280, 720
    actor.dry_run = False
    dep = _BoardDeployment(o, object(), device, actor, b, st, 1.0, set(), lambda s: True)
    dep.frame = Mock(return_value=np.zeros((720, 1280, 3), np.uint8))
    dep.last_scan_frame = np.zeros((720, 1280, 3), np.uint8)
    dep.scan = Mock(return_value=(True, []))
    o.vision.detect_occupied_bench_slots = Mock(return_value=[])
    o._operator_tile_allowed = Mock(return_value=True)

    p_empty = np.zeros((30, 36), np.uint8)
    p_unit = np.full((30, 36), 180, np.uint8)
    # (0, 2) 下方有真实干员（如异客 IV 徽标遮挡），导致空格 (0, 1) 持续报 0.61
    busy_scores = {(2, 2): 0.90, (0, 2): 0.82, (0, 1): 0.61}
    busy_patches = {(2, 2): p_unit, (0, 2): p_unit, (0, 1): p_empty}
    after_patches = {(2, 2): p_empty, (0, 2): p_unit, (0, 1): p_unit}
    after_scores = {(0, 2): 0.82, (0, 1): 0.91}

    # Case A: 详情复核确认为空格 -> 放行拖动并正常确认落格 (0, 1)
    def make_busy():
        return BoardScan((), dict(busy_patches), dict(busy_scores))

    dep._grid_frame = Mock(side_effect=[
        make_busy(), make_busy(), make_busy(), make_busy(),
        BoardScan((), dict(after_patches), dict(after_scores)),
        BoardScan((), dict(after_patches), dict(after_scores)),
    ])
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, None, 0.0, panel_opened=False))
    landed, _, _ = dep.place(None, "空弦", (0, 1), "right", source=(2, 2))
    assert landed == (0, 1)
    actor.move_board_unit.assert_called_once()
    o.inspect_point_via_detail.assert_called_once()

    # Case B: 详情复核发现目标格确有未记账干员 -> 必须继续阻断，绝不拖动撞人
    actor.move_board_unit.reset_mock()
    dep._grid_frame = Mock(side_effect=[make_busy(), make_busy(), make_busy()])
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading("地灵", "operator", 1.0, panel_opened=True))
    landed2, _, _ = dep.place(None, "空弦", (0, 1), "right", source=(2, 2))
    assert landed2 is None
    assert "画面显示目标格有人" in dep.move_blocked
    actor.move_board_unit.assert_not_called()


def test_rejected_equip_drag_blocks_pair_and_falls_back_to_next_model_candidate(demo):
    from agent.alphaark_live import _EQUIP_REJECTED

    o, b, r, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor, t.st, t.locked = Mock(history=[]), st, set()
    t._confirm, t.current = Mock(), Mock()
    t._bag = Mock(return_value={3})
    o._check_auto_input = Mock()
    o._last_detected_equip_occ = [3]
    o._inspected_equip_cache[3] = DetailPanelReading("维式重锤", "equipment", confidence=1.0)
    seat = b.observe(o, st)
    target_uid = b.board_uid((4, 3))

    # 1) 两帧确认仍在原槽（目标满装拒收）-> 返回 _EQUIP_REJECTED 且记录屏蔽配对，不抛错、不扣槽
    o._checked_equip_drag = Mock(return_value=("frame", [3]))
    assert t._equip(seat.identity(303), seat.identity(target_uid)) is _EQUIP_REJECTED
    assert (3, target_uid) in t._rejected_equips
    assert o._last_detected_equip_occ == [3]

    # 2) 下一步模型候选自动跳过已拒收配对，顺延到模型 #2 候选
    r.rows = [
        {"kind": "equip", "item": 303, "target": target_uid},
        {"kind": "end"},
    ]
    choice = b.decide(seat, st, rejected_equips=t._rejected_equips)
    assert choice.kind == "end"
    assert "已拒收" in b.last_decision["reason"]

    # 3) 若 _checked_equip_drag 返回 None（无法确认是否消耗）-> 仍严格抛 AlphaArkError
    o._checked_equip_drag = Mock(return_value=None)
    with pytest.raises(AlphaArkError, match="未能确认.*是否消耗"):
        t._equip(seat.identity(303), seat.identity(target_uid))


def test_self_heal_preserves_existing_equips_when_detail_panel_returns_empty(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    actor = Mock(w=1280, h=720)

    st.remaining_deploy = b.env.deploy_cap - 1
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 3): "拜松"}
    o.occupied_board_cells = {(3, 3)}
    o.board_unit_meta = {
        (3, 3): {
            "name": "拜松",
            "elite": True,
            "facing": "down",
            "equips": ["灵巧涡轮手套", "精准狙击镜"],
            "equip_items": [
                {"name": "灵巧涡轮手套", "elite": False},
                {"name": "精准狙击镜", "elite": False},
            ],
        }
    }
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.read_state = Mock(return_value=st)
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 3): 0.9}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])
    # 详情栏未读出 equips（返回 []），应保留同格同干员既有装备
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("拜松", "operator", confidence=1.0, elite=1, equips=[], panel_opened=True)
    )
    healed = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), o._state_round_token(st), reason="测试", heal_idx=1
    )
    assert healed is True
    assert o.board_unit_meta[(3, 3)]["equips"] == ["灵巧涡轮手套", "精准狙击镜"]


def test_read_equip_replace_cancel_detects_modal_and_returns_close_point(demo):
    import numpy as np
    from agent.vision import OcrBox, StrongholdVision
    from agent.onnx_brain import resolve_data_dir

    o, _, _, _, _ = demo
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    vis_hit = StrongholdVision(
        o.geo,
        resolve_data_dir(),
        ocr_fn=lambda _im, roi: [OcrBox("装备已满，请选择已穿戴装备销毁并替换", roi.x + 20, roi.y + 30, 300, 28, 0.99)],
    )
    pt = vis_hit.read_equip_replace_cancel(None, img)
    assert pt is not None
    assert abs(pt.x - round(1280 * 0.9609)) <= 1
    assert abs(pt.y - round(720 * 0.2620)) <= 1

    vis_miss = StrongholdVision(
        o.geo,
        resolve_data_dir(),
        ocr_fn=lambda _im, roi: [OcrBox("剩余可放置角色：2", roi.x + 10, roi.y + 10, 120, 24, 0.99)],
    )
    assert vis_miss.read_equip_replace_cancel(None, img) is None


def test_checked_equip_drag_dismisses_equip_full_modal_and_returns_slot_unconsumed(demo):
    import numpy as np
    from agent.geometry import PixelPoint
    from agent.vision import EquipSlotReading

    o, _, _, _, device = demo
    o._last_observed_ocr_round = 11
    o._last_observed_question_round = False
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    frame[0:10, 0:10] = 200
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))

    st_exp = SimpleNamespace(
        is_rest_phase=True, is_battle=False, is_ready=False, shop_expanded=True,
        round_num=11, in_promo_pick=False, is_question_round=False,
    )
    st_modal = SimpleNamespace(
        is_rest_phase=True, is_battle=False, is_ready=False, shop_expanded=False,
        round_num=11, in_promo_pick=False, is_question_round=False,
    )
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_shop_expanded = Mock(return_value=False)
    o.vision.read_state = Mock(side_effect=[st_exp, st_modal, st_exp, st_exp])
    o.vision.read_equip_replace_cancel = Mock(return_value=PixelPoint(1230, 189))
    o._scan_equip_slots_safe = Mock(return_value=[4])
    o._last_equip_readings = [EquipSlotReading(slot=4, occupied=True, occluded=False)]

    actor = Mock(w=1280, h=720)
    res = o._checked_equip_drag(
        object(), device, actor, 4, (4, 1), [4], expanded=True, scale=1.0, locked=False
    )
    assert res is not None and res[1] == [4]
    actor.click.assert_called_once_with(PixelPoint(1230, 189), "取消装备已满替换弹窗")
    actor.ensure_shop_open.assert_called_once_with(False)


def test_hand_shifted_right_detects_smooth_boss_bench_left_edge_with_one_or_zero_units(demo):
    import numpy as np

    o, _, _, _, _ = demo
    geo = o.geo
    h, w = 720, 1280
    hand = geo.roi_hand_area(w, h, 1.0)
    width = hand.w / 10.0

    # 1) 常规平滑木板整备区（从 hand.x 起亮）：应判定为未右移 (False)
    normal = np.full((h, w, 3), 70, dtype=np.uint8)
    normal[hand.y:hand.y + hand.h, hand.x:hand.x + hand.w] = 140
    geo.update_viewport_from_image(normal)
    assert geo.bench_shifted_right(w, h) is False
    assert geo._expanded_col_shift(w, h, shop_expanded=True) == 0.0

    # 2) 首领战平滑木板整备区（右移 +0.5 格，0 个整备干员）：应判定为右移 (True, dx=0.5)
    boss = np.full((h, w, 3), 70, dtype=np.uint8)
    shift_px = int(round(width * 0.50))
    boss[hand.y:hand.y + hand.h, hand.x + shift_px:min(w, hand.x + hand.w + shift_px)] = 140
    geo.update_viewport_from_image(boss)
    assert geo.bench_shifted_right(w, h) is True
    assert geo._expanded_col_shift(w, h, shop_expanded=True) == 0.5

    # 3) 全黑/弹窗平坦图：应判定为未右移 (False)
    blank = np.full((h, w, 3), 40, dtype=np.uint8)
    geo.update_viewport_from_image(blank)
    assert geo.bench_shifted_right(w, h) is False


def test_mid_round_upgrade_empty_shop_accepted_with_explicit_sold_slots(demo):
    from agent.onnx_brain import ACT_BUY_START

    o, b, r, st, _ = demo
    st.level, st.shop_capacity = 1, 4
    st.shop_cards = {pos: ShopSlotReading(pos, "拜松", "operator") for pos in range(2, 6)}
    b.sync_live_state(st)
    b.observe(o, st)
    # 1本先买 #3，再升 2 本解锁空槽 #1（游戏原生显示 [NO INFO]），随后买完 #4/#5/#2
    b.apply_shadow_action(ACT_BUY_START + 3)
    st.level, st.shop_capacity = 2, 5
    for pos in (4, 5, 2):
        b.apply_shadow_action(ACT_BUY_START + pos)
    st.shop_cards.clear()

    # 无显式空槽证据时（疑似 OCR 漏读）必须继续拦截
    st.sold_shop_slots = []
    with pytest.raises(AlphaArkError, match="商店卡牌均未确认"):
        b.observe(o, st)

    # 实测全部 5 槽均为显式空槽 [NO INFO] 且无待核卡位时，应接受合法买空
    st.sold_shop_slots = [1, 2, 3, 4, 5]
    seat = b.observe(o, st)
    assert seat.slots == {}

    # 若仍有待核卡位，仍须拦截
    st.uncertain_shop_slots = [1]
    with pytest.raises(AlphaArkError, match="商店卡牌均未确认"):
        b.observe(o, st)


def test_vision_read_state_reports_classic_sold_shop_slots_on_r4_screenshot():
    from pathlib import Path
    import cv2
    import numpy as np
    from agent.geometry import StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.vision import OcrBox, StrongholdVision

    shot = Path(__file__).resolve().parents[1] / "debug" / "relay1216" / "solo_iter1_r4_shop_empty" / "last_self_check.png"
    if not shot.is_file():
        pytest.skip("缺少 R4 空商店实机截图样本")
    raw = cv2.imdecode(np.fromfile(str(shot), dtype=np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(raw, (1280, 720))
    data_dir = resolve_data_dir()
    vis = StrongholdVision(StrongholdGeometry(data_dir), data_dir)

    # 注入最小 OCR 桩仅返回横幅、就绪与等级，验证 read_state 在无卡名时正确输出 sold_shop_slots
    def stub_ocr(_img, rect):
        if rect.y < 80 and rect.x < 900:
            return [OcrBox("回合4休息一下18", rect.x + 10, rect.y + 10, 120, 24)]
        if rect.x > 1050 and rect.y < 140:
            return [OcrBox("准备就绪", rect.x + 10, rect.y + 10, 80, 24)]
        return []

    vis._custom_ocr_fn = stub_ocr
    st = vis.read_state(None, img, read_shop=True)
    assert st.shop_expanded is True
    assert st.shop_cards == {}
    assert st.uncertain_shop_slots == []
    assert st.sold_shop_slots == [1, 2, 3, 4, 5]


def test_resume_roster_tolerates_confirmed_bench_summon_flicker(demo):
    from agent.actions import NativeMaaActions
    from agent.main import _AutoInputStopped

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m06"
    b.set_map("m06")
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o.board_unit_meta.clear()
    st.round_num = 4
    st.remaining_deploy = 7  # deploy_cap=8 -> expected=1

    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    o.vision.recognize_board_map = Mock(return_value=("m06", 0.99, 0.2))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o.vision.read_state = Mock(return_value=st)
    # 初始扫描整备 [8, 9]，终帧召唤物 #8 闪烁掉出变成 [9]
    bench_scans = iter([[8, 9], [9]])
    o._scan_bench_slots_safe = Mock(side_effect=lambda *a, **kw: next(bench_scans, [9]))
    # 仅当 occupied_bench_slots 不含 #8 时才会露出被遮挡装备 #4；传入 extra_bench={8} 应保持一致 []
    o._scan_equip_slots_safe = Mock(side_effect=lambda *a, **kw: [] if 8 in (kw.get("occupied_bench_slots") or ()) else [4])

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "场上" in lbl:
            return DetailPanelReading("拜松", "operator", 1.0, elite=1, panel_opened=True)
        if "#8" in lbl:
            return DetailPanelReading("全自动造型仪", "summon", 1.0, panel_opened=True)
        return DetailPanelReading("镜匠", "operator", 1.0, elite=0, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    assert o._recover_missing_roster(object(), device, actor, b, st, device.image, 1.0, set()) is True
    assert not o.read_manual_control()["paused"]
    assert 8 in o.live_bench_summon_slots
    assert o.live_bench_slots == [(9, "镜匠")]

    # 若真实非召唤物整备槽 #9 消失或新增 #7，仍必须暂停拦截
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    bad_scans = iter([[8, 9], [7, 8, 9]])
    o._scan_bench_slots_safe = Mock(side_effect=lambda *a, **kw: next(bad_scans, [7, 8, 9]))
    with pytest.raises(_AutoInputStopped):
        o._recover_missing_roster(object(), device, actor, b, st, device.image, 1.0, set())
    assert o.read_manual_control()["paused"]


def test_equip_post_drag_detail_check_distinguishes_shifted_or_badge_ghost_from_rejection(demo):
    import numpy as np
    from agent.alphaark_live import _EQUIP_REJECTED

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor, t.st, t.locked = Mock(w=1280, h=720, history=[]), st, set()
    t._confirm, t.current, t._avoid = Mock(), Mock(), Mock(return_value=set())
    t._bag = Mock(return_value={4})
    o._check_auto_input = Mock()
    target_uid = b.board_uid((4, 3))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    o._checked_equip_drag = Mock(return_value=(frame, [4]))

    # 1) 装备已消耗但原槽被下方角标伪占（无装备详情）-> 确认消耗、清缓存并加入 _unreadable
    o._last_detected_equip_occ = [4]
    o._inspected_equip_cache[4] = DetailPanelReading("维式重锤", "equipment", confidence=1.0)
    seat = b.observe(o, st)
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, "equipment", 0.0, panel_opened=False))
    assert t._equip(seat.identity(304), seat.identity(target_uid)) is None
    assert 4 not in o._inspected_equip_cache
    assert ("unknown_bag", 4) in t._unreadable
    assert (4, target_uid) not in t._rejected_equips

    # 2) 原装备已消耗且相邻装备顺移补位到 #4 -> 确认消耗并用新装备替换缓存
    o._last_detected_equip_occ = [4]
    o._inspected_equip_cache[4] = DetailPanelReading("维式重锤", "equipment", confidence=1.0)
    seat2 = b.observe(o, st)
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading("盟约之币", "equipment", 1.0, panel_opened=True))
    assert t._equip(seat2.identity(304), seat2.identity(target_uid)) is None
    assert o._inspected_equip_cache[4].name == "盟约之币"
    assert (4, target_uid) not in t._rejected_equips

    # 3) 详情仍为同名原装备 -> 确认为真实拒收，加入 _rejected_equips 并返回 _EQUIP_REJECTED
    o._last_detected_equip_occ = [4]
    o._inspected_equip_cache[4] = DetailPanelReading("维式重锤", "equipment", confidence=1.0)
    seat3 = b.observe(o, st)
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading("维式重锤", "equipment", 1.0, panel_opened=True))
    assert t._equip(seat3.identity(304), seat3.identity(target_uid)) is _EQUIP_REJECTED
    assert (4, target_uid) in t._rejected_equips


def test_self_heal_stops_board_scan_once_expected_operators_confirmed(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    actor = Mock(w=1280, h=720)
    st.remaining_deploy = b.env.deploy_cap - 1
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 3): "拜松"}
    o.occupied_board_cells = {(3, 3)}
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.read_state = Mock(return_value=st)
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 3): 0.9, (4, 0): 0.6}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3), (4, 0)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])

    clicked_labels = []

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        clicked_labels.append(kw.get("label", ""))
        return DetailPanelReading("拜松", "operator", confidence=1.0, elite=1, equips=[], panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    healed = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), o._state_round_token(st), reason="测试", heal_idx=1
    )
    assert healed is True
    assert clicked_labels == ["自动对账场上(3, 3)"]


def test_resume_roster_skips_ghost_equip_slot_without_detail_panel(demo):
    from agent.actions import NativeMaaActions
    from agent.main import _AutoInputStopped

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m06"
    b.set_map("m06")
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o.board_unit_meta.clear()
    st.round_num = 8
    st.remaining_deploy = 7

    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    o.vision.recognize_board_map = Mock(return_value=("m06", 0.99, 0.2))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o.vision.read_state = Mock(return_value=st)
    o._scan_bench_slots_safe = Mock(return_value=[])
    # 首帧伪占装备格 #4，终帧恢复 []；点击 #4 无详情栏应安全跳过
    bag_scans = iter([[4], []])
    o._scan_equip_slots_safe = Mock(side_effect=lambda *a, **kw: next(bag_scans, []))

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        if "装备" in kw.get("label", ""):
            return DetailPanelReading(None, "equipment", 0.0, panel_opened=False)
        return DetailPanelReading("拜松", "operator", 1.0, elite=1, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    assert o._recover_missing_roster(object(), device, actor, b, st, device.image, 1.0, set()) is True
    assert not o.read_manual_control()["paused"]
    assert o._inspected_equip_cache == {}
    assert o._last_detected_equip_occ == []

    # 若点击装备格弹出详情栏但读不出有效装备名（panel_opened=True, name=None），仍须严格暂停
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o._scan_equip_slots_safe = Mock(return_value=[4])
    o.inspect_point_via_detail = Mock(
        side_effect=lambda *a, **kw: (
            DetailPanelReading(None, "equipment", 0.0, panel_opened=True)
            if "装备" in kw.get("label", "")
            else DetailPanelReading("拜松", "operator", 1.0, elite=1, panel_opened=True)
        )
    )
    with pytest.raises(_AutoInputStopped):
        o._recover_missing_roster(object(), device, actor, b, st, device.image, 1.0, set())
    assert o.read_manual_control()["paused"]


def test_self_heal_checks_known_board_cells_before_visual_noise_and_breaks_at_expected(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    actor = Mock(w=1280, h=720)
    st.remaining_deploy = b.env.deploy_cap - 1
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 1): "拜松"}
    o.occupied_board_cells = {(3, 1)}
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.read_state = Mock(return_value=st)
    # (3, 0) 排在视觉列表最前且若被点到会返回异常 panel_opened=True, name=None
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 0): 0.65, (3, 1): 0.92}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 0), (3, 1)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])

    clicked = []

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        clicked.append(lbl)
        if "(3, 0)" in lbl:
            return DetailPanelReading(None, "operator", 0.0, panel_opened=True)
        return DetailPanelReading("拜松", "operator", 1.0, elite=1, equips=[], panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    healed = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), o._state_round_token(st), reason="测试", heal_idx=1
    )
    assert healed is True
    assert clicked == ["自动对账场上(3, 1)"]


def test_remove_board_sale_confirms_when_below_unit_keeps_source_visually_lit(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m06"
    b.set_map("m06")
    o.board_unit_records = {(3, 2): "拜松", (3, 3): "角峰"}
    o.occupied_board_cells = {(3, 2), (3, 3)}
    o.board_unit_meta = {
        (3, 2): {"name": "拜松", "elite": False, "facing": "right", "equips": []},
        (3, 3): {"name": "角峰", "elite": False, "facing": "right", "equips": []},
    }
    o.live_bench_summon_slots = {8: {"name": "全自动造型仪", "kind": "summon", "confidence": 1.0}}
    st.money = 1
    st.remaining_deploy = 0

    t = AlphaArkTurn(o, b, object(), device, 1.0, set())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t.actor = Mock(w=1280, h=720, history=[])
    t.st = st
    t.current = Mock(return_value=frame)
    t._confirm = Mock()
    # 整备 #8 已知召唤物在操作前漏检、操作后帧间闪现重现 [8, 9]
    hand_seq = iter([{9}, {8, 9}, {8, 9}, {9}])
    t._hand = Mock(side_effect=lambda _im: next(hand_seq, {9}))
    dep = Mock()
    # 卖出 (3, 2) 后下方 (3, 3) 角标使 (3, 2) 仍保持在 scores 中
    dep._grid_frame = Mock(return_value=BoardScan((), {}, {(3, 2): 0.85, (3, 3): 0.92}))
    t._deployment = Mock(return_value=dep)
    o.vision.read_money = Mock(return_value=2)
    o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=1))
    o._check_auto_input = Mock()
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, "operator", 0.0, panel_opened=False))

    piece = {"name": "拜松", "uid": b.board_uid((3, 2)), "cell": [3, 2], "elite": False, "items": []}
    t._remove(piece, sale=True)
    assert (3, 2) not in o.board_unit_records
    o.inspect_point_via_detail.assert_called_once()

    # 若详情点击 (3, 2) 仍看到原干员（未卖掉），必须严格抛 AlphaArkError
    o.board_unit_records[(3, 2)] = "拜松"
    o.occupied_board_cells.add((3, 2))
    t._hand = Mock(return_value={9})
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading("拜松", "operator", 1.0, panel_opened=True))
    with pytest.raises(AlphaArkError, match="离场结果无法确认"):
        t._remove(piece, sale=True)


def test_self_heal_rereads_remaining_deploy_when_initial_count_lags_board_rows(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    actor = Mock(w=1280, h=720)
    o.match_map_id = "m10"
    o.board_unit_records = {(3, 3): "拜松"}
    o.occupied_board_cells = {(3, 3)}
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    # 初帧 remaining_deploy 滞后少 1（期望 2 人），实查仅 1 人后终帧补读更新为正确剩余人数（期望 1 人）
    st_lag = SimpleNamespace(**{**st.__dict__, "remaining_deploy": b.env.deploy_cap - 2})
    st_ok = SimpleNamespace(**{**st.__dict__, "remaining_deploy": b.env.deploy_cap - 1})
    reads = iter([st_lag, st_lag, st_ok, st_ok])
    o.vision.read_state = Mock(side_effect=lambda *a, **kw: next(reads, st_ok))
    o.vision.scan_board = Mock(return_value=BoardScan((), {}, {(3, 3): 0.92}))
    o.vision.rank_board_candidates = Mock(return_value=[(3, 3)])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("拜松", "operator", 1.0, elite=1, equips=[], panel_opened=True)
    )
    healed = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), o._state_round_token(st_ok), reason="测试", heal_idx=1
    )
    assert healed is True
    assert o.board_unit_records == {(3, 3): "拜松"}


def test_pre_move_side_neighbor_and_mire_probe_allows_empty_and_blocks_real_unit(demo):
    import numpy as np
    from agent.main import _BoardDeployment
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m06"
    b.set_map("m06")
    actor = Mock()
    actor.w, actor.h = 1280, 720
    actor.dry_run = False
    dep = _BoardDeployment(o, object(), device, actor, b, st, 1.0, set(), lambda s: True)
    dep.frame = Mock(return_value=np.zeros((720, 1280, 3), np.uint8))
    dep.last_scan_frame = np.zeros((720, 1280, 3), np.uint8)
    dep.scan = Mock(return_value=(True, []))
    o.vision.detect_occupied_bench_slots = Mock(return_value=[])
    o._operator_tile_allowed = Mock(return_value=True)

    p_empty = np.zeros((30, 36), np.uint8)
    p_unit = np.full((30, 36), 180, np.uint8)
    # 模拟 m06 (4,2) 沼泽格且左侧 (3,2) 站着干员，导致空位 (4,2) 持续报 0.75（正下方 (4,3) 为空）
    busy_scores = {(3, 2): 0.88, (4, 2): 0.75}
    busy_patches = {(3, 2): p_unit, (4, 2): p_empty}
    after_patches = {(3, 2): p_empty, (4, 2): p_unit}
    after_scores = {(4, 2): 0.90}

    def make_busy():
        return BoardScan((), dict(busy_patches), dict(busy_scores))

    # Case A: 详情复核确认为空格 -> 放行拖动并确认落格 (4,2)
    dep._grid_frame = Mock(side_effect=[
        make_busy(), make_busy(), make_busy(), make_busy(),
        BoardScan((), dict(after_patches), dict(after_scores)),
        BoardScan((), dict(after_patches), dict(after_scores)),
    ])
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, None, 0.0, panel_opened=False))
    landed, _, _ = dep.place(None, "隐德来希", (4, 2), "left", source=(3, 2))
    assert landed == (4, 2)
    actor.move_board_unit.assert_called_once()
    o.inspect_point_via_detail.assert_called_once()

    # Case B: 详情复核发现目标格确有未记账干员 -> 依然严格阻断，绝不拖动
    actor.move_board_unit.reset_mock()
    dep._grid_frame = Mock(side_effect=[make_busy(), make_busy(), make_busy()])
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading("地灵", "operator", 1.0, panel_opened=True))
    landed2, _, _ = dep.place(None, "隐德来希", (4, 2), "left", source=(3, 2))
    assert landed2 is None
    assert "画面显示目标格有人" in dep.move_blocked
    actor.move_board_unit.assert_not_called()


def test_equip_consumable_opening_promo_shop_confirms_and_invalidates_shop(demo):
    import numpy as np
    from agent.main import _AutoInputStopped

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    o._last_observed_ocr_round = st.round_num
    o._last_observed_question_round = False
    o._shop_inspect_cache[0] = (DetailPanelReading("旧卡", "operator", 1.0), "confirmed")
    o._inspected_shop_sig = (st.round_num, "terminal")
    o._inspected_equip_cache[0] = DetailPanelReading("一次性促销券", "equipment", 1.0, equip_role="special")
    o.live_bench_slots = [(1, "霜叶")]
    o.live_bench_meta = {1: {"name": "霜叶", "elite": False, "equips": [], "equip_items": []}}

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.st = st
    t.locked = set()
    t.actor = Mock(w=1280, h=720, dry_run=False)
    dragged = {"done": False}
    t.actor.equip_to_pixel = Mock(side_effect=lambda *a, **kw: dragged.update(done=True))
    t.current = Mock(return_value=frame)
    t._confirm = Mock(return_value=DetailPanelReading("一次性促销券", "equipment", 1.0, panel_opened=True))
    t._hand = Mock(return_value={1})
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    st_promo = SimpleNamespace(**{**st.__dict__, "in_promo_pick": True})
    o.vision.read_state = Mock(side_effect=lambda *a, **kw: st_promo if dragged["done"] else st)
    o._scan_equip_slots_safe = Mock(side_effect=lambda *a, **kw: [] if dragged["done"] else [0])
    o._last_equip_readings = []
    b.record = Mock()

    # Case A: 一次性促销券（consumed_on_equip）拖后切入 in_promo_pick 且 #0 清空 -> 正常确认消耗并失效商店缓存
    eq = {"slot": 0, "name": "一次性促销券", "elite": False}
    tgt = {"slot": 1, "name": "霜叶", "items": [], "uid": 101}
    assert t._equip(eq, tgt) is None
    assert 0 not in o._inspected_equip_cache
    assert o._shop_inspect_cache == {}
    assert o._inspected_shop_sig is None
    assert o.live_bench_meta[1]["equips"] == []
    assert not o.read_manual_control()["paused"]

    # Case B: 永久装备（非消耗品）拖后意外切入 in_promo_pick -> 仍必须按离开原休整回合拦截
    dragged["done"] = False
    o._inspected_equip_cache[0] = DetailPanelReading("坚守盾牌", "equipment", 1.0, equip_role="tank")
    with pytest.raises(_AutoInputStopped, match="穿装复核时已离开原休整回合"):
        t._equip({"slot": 0, "name": "坚守盾牌", "elite": False}, tgt)


def test_equip_post_drag_detail_check_with_3d_frame_handles_shift_and_ghost(demo):
    import numpy as np

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.st = st
    t.locked = set()
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.current = Mock(return_value=frame)
    t._confirm = Mock(return_value=DetailPanelReading("源石溶剂", "equipment", 1.0, panel_opened=True))
    t._hand = Mock(return_value={1})
    t._bag = Mock(return_value={3})
    o.board_unit_records = {(2, 2): "霜叶"}
    o.occupied_board_cells = {(2, 2)}
    o._checked_equip_drag = Mock(return_value=(frame, [3]))
    b.record = Mock()

    eq = {"slot": 3, "name": "源石溶剂", "elite": False}
    tgt = {"slot": 1, "name": "霜叶", "items": [], "uid": 101}

    # Case A: 3D 帧触发穿装后详情核对 -> 顺移补位为另一装备「简易通讯机」
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("简易通讯机", "equipment", 1.0, panel_opened=True)
    )
    assert t._equip(eq, tgt) is None
    assert o._inspected_equip_cache[3].name == "简易通讯机"

    # Case B: 3D 帧触发穿装后详情核对 -> 空位伪占（panel_opened=False）
    o._inspected_equip_cache[3] = DetailPanelReading("源石溶剂", "equipment", 1.0, panel_opened=True)
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, None, 0.0, panel_opened=False))
    assert t._equip(eq, tgt) is None
    assert 3 not in o._inspected_equip_cache
    assert ("unknown_bag", 3) in t._unreadable


def test_auto_next_subsequent_match_ignores_stale_cfg_map_id(demo):
    import numpy as np

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "paused": False})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))
    st_r1 = SimpleNamespace(**{**st.__dict__, "round_num": 1, "is_ready": False, "is_battle": False})
    o.vision.read_state = Mock(return_value=st_r1)
    o.vision.recognize_board_map = Mock(return_value=("m02", 22.0, 5.5))
    o.vision.detect_occupied_bench_slots = Mock(return_value=[])
    o._scan_bench_slots_safe = Mock(return_value=[])
    o._scan_equip_slots_safe = Mock(return_value=[])
    o._get_brain = Mock(return_value=b)
    b.begin_rest_turn = Mock()
    b.sync_live_state = Mock()
    b.is_alphaark = False
    o._preview_rest_turn = Mock(return_value={})

    # Case A: 第 2 局（_matches_finished=1）即使启动参数带着旧局 map_id="m06"，也必须自动识别锁定新地图 m02
    o._matches_finished = 1
    o.reset_match_state()
    o._run_rest_turn(
        object(), device,
        {"map_id": "m06", "strategy_id": "band_bonus", "auto_ready": False, "max_actions_per_round": 1, "dry_run": True},
    )
    assert o.match_map_id == "m02"
    assert b.env.map_data.map_id == "m02"

    # Case B: 第 1 局（_matches_finished=0）仍尊重启动参数显式指定的 map_id="m06"
    o._matches_finished = 0
    o.reset_match_state()
    o._run_rest_turn(
        object(), device,
        {"map_id": "m06", "strategy_id": "band_bonus", "auto_ready": False, "max_actions_per_round": 1, "dry_run": True},
    )
    assert o.match_map_id == "m06"
    assert b.env.map_data.map_id == "m06"


def test_checked_equip_drag_retries_dismiss_when_first_click_eaten_by_animation(demo):
    import numpy as np
    from agent.geometry import PixelPoint
    from agent.vision import EquipSlotReading

    o, _, _, _, device = demo
    o._last_observed_ocr_round = 15
    o._last_observed_question_round = True
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    frame[0:10, 0:10] = 200
    device.post_screencap = Mock(return_value=SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: frame)))

    st_exp = SimpleNamespace(
        is_rest_phase=True, is_battle=False, is_ready=False, shop_expanded=True,
        round_num=None, in_promo_pick=False, is_question_round=True,
    )
    st_modal = SimpleNamespace(
        is_rest_phase=True, is_battle=False, is_ready=False, shop_expanded=False,
        round_num=None, in_promo_pick=False, is_question_round=True,
    )
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_shop_expanded = Mock(return_value=False)
    # 首帧展开 -> 拖后弹窗 -> 首次点击被动画吞掉仍弹窗 -> 补点后恢复展开两帧确认
    o.vision.read_state = Mock(side_effect=[st_exp, st_modal, st_modal, st_exp, st_exp])
    o.vision.read_equip_replace_cancel = Mock(side_effect=[PixelPoint(1230, 189), PixelPoint(1230, 189), None])
    o._scan_equip_slots_safe = Mock(return_value=[4])
    o._last_equip_readings = [EquipSlotReading(slot=4, occupied=True, occluded=False)]

    actor = Mock(w=1280, h=720)
    res = o._checked_equip_drag(
        object(), device, actor, 4, (2, 1), [4], expanded=True, scale=1.0, locked=False
    )
    assert res is not None and res[1] == [4]
    assert o._last_equip_replace_dismissed is True
    assert actor.click.call_count == 2


def test_full_equip_target_blocks_subsequent_permanent_items_but_allows_consumables(demo):
    import numpy as np
    from agent.alphaark_live import _EQUIP_REJECTED

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.st = st
    t.locked = set()
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.current = Mock(return_value=frame)
    t._confirm = Mock(return_value=DetailPanelReading("精准狙击镜", "equipment", 1.0, panel_opened=True))
    t._bag = Mock(return_value={4})
    o.board_unit_records = {(2, 1): "异客"}
    o.occupied_board_cells = {(2, 1)}
    o._checked_equip_drag = Mock(return_value=(frame, [4]))
    o._last_equip_replace_dismissed = True
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("精准狙击镜", "equipment", 1.0, panel_opened=True)
    )

    tgt = {"cell": [2, 1], "name": "异客", "items": [], "uid": 201}
    eq = {"slot": 4, "name": "精准狙击镜", "elite": False}
    assert t._equip(eq, tgt) is _EQUIP_REJECTED
    assert 201 in t._full_equip_targets

    # 模拟 #4 已换成新永久装「动能单手弩」与消耗品「盟约之币」：前者应加入 effective_rejected，后者不屏蔽
    seat = SimpleNamespace(
        state={"bag": [{"uid": 301}, {"uid": 302}], "round": 15, "board": [{"uid": 201}], "promo": False},
        identity=lambda uid: (
            {"slot": 4, "name": "动能单手弩", "elite": False}
            if uid == 301
            else {"slot": 3, "name": "盟约之币", "elite": False}
        ),
    )
    captured = {}

    def fake_decide(s, st_, **kw):
        captured["rejected"] = set(kw.get("rejected_equips") or ())
        b.last_decision = {"rank": 1, "logit": 0.0, "reason": "test"}
        return SimpleNamespace(kind="link", label="test", raw={"source": 1, "target": 2})

    t._resolve_unread = Mock(return_value=False)
    t._snapshot = Mock()
    t.check = Mock()
    b.observe = Mock(return_value=seat)
    b.decide = Mock(side_effect=fake_decide)
    b.record = Mock()
    t.step(t.actor, st, frame, set(), set(), "m02", lambda s: True)
    assert (4, 201) in captured["rejected"]
    assert (3, 201) not in captured["rejected"]


def test_submit_ready_verify_exit_retries_button_center_and_delayed_confirm_dialog(demo):
    from agent.actions import NativeMaaActions
    from agent.geometry import PixelPoint
    from test_live_guards import screen

    o, _, _, _, device = demo
    o._unattended = True
    actor = NativeMaaActions(device, o.geo, 1280, 720, prefer_hotkeys=False)

    still_rest = screen(round_num=11, is_rest_phase=True, is_ready=False, is_battle=False, raw_ready="准备就绪")
    battle = screen(round_num=11, is_rest_phase=False, is_ready=True, is_battle=True, raw_ready="")
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    # 1) 首次点击 (1200,103) 被吞，复核仍在 R11 休整期 -> 补点绿按钮垂向中心 (1200,115)
    # 2) 补点后延迟弹出二次确认框 -> 点击确认 (967,484) -> 再次复核确认已离开休整期
    o.vision.read_ready_confirm_dialog = Mock(side_effect=[None, None, PixelPoint(967, 484), None])
    o.vision.read_state = Mock(side_effect=[still_rest, battle])

    o._submit_ready(object(), device, actor, 11, verify_exit=True, ui_scale=1.0)
    assert device.clicks == [(1200, 103), (1200, 115), (967, 484)]

    # 有出售遮罩时绝不盲点补发
    device.clicks.clear()
    o.vision.is_sell_overlay_visible = Mock(return_value=True)
    o.vision.read_ready_confirm_dialog = Mock(return_value=None)
    o.vision.read_state = Mock(return_value=still_rest)
    o._submit_ready(object(), device, actor, 11, verify_exit=True, ui_scale=1.0)
    assert device.clicks == [(1200, 103)]


def test_alphaark_reentry_after_submitted_ready_retries_once_without_replaying_actions_then_pauses(demo):
    from test_live_guards import screen

    o, _, _, _, device = demo
    st11 = screen(round_num=11, is_rest_phase=True, is_ready=False, is_battle=False, raw_ready="准备就绪", money=0)
    o.vision.read_state = Mock(return_value=st11)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.read_ready_confirm_dialog = Mock(return_value=None)
    o._submit_ready = Mock()

    cfg = {"brain": "onnx", "model_path": "alphaark", "map_id": "m02", "strategy_id": "band_bonus", "auto_recover": True}

    # 场景 1：AlphaArk 已正常提交过 R11 就绪，第 1 次重入同回合应不重放交易、仅补发 1 次就绪
    o._finish_only_round = 11
    o._alpha_ready_submitted_round = 11
    o._alpha_ready_retry_round = None
    res1 = o.execute_rest_turn(object(), device, cfg)
    assert res1["actions"] == ["补发就绪"]
    assert res1["clicked"] is True
    assert o._submit_ready.call_count == 1
    assert not o.read_manual_control()["paused"]

    # 场景 2：第 2 次重入仍未离开 R11 -> 必须安全暂停，不再无限重发
    res2 = o.execute_rest_turn(object(), device, cfg)
    assert o._submit_ready.call_count == 1
    assert o.read_manual_control()["paused"]
    assert "已提交过本回合就绪" in res2["reason"]

    # 场景 3：AlphaArk 未正常提交过就绪（例如中途异常）-> 首次重入即安全暂停，绝不替模型点就绪
    o._write_manual_control({**o.read_manual_control(), "paused": False})
    o._finish_only_round = 11
    o._alpha_ready_submitted_round = None
    o._alpha_ready_retry_round = None
    res3 = o.execute_rest_turn(object(), device, cfg)
    assert o._submit_ready.call_count == 1
    assert o.read_manual_control()["paused"]
    assert "已提交过本回合就绪" in res3["reason"]


def test_checked_equip_drag_rescans_bench_after_consumable_spawns_bench_units(demo):
    import numpy as np
    from agent.vision import EquipSlotReading
    from test_live_guards import screen

    o, _, _, _, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})
    # 模拟真实非纯色帧（min != max），触发拖后现扫整备区
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[10, 10] = (40, 80, 120)
    device.image = frame

    o._last_observed_ocr_round = 9
    o._last_detected_bench_occ = [5, 8]
    st9 = screen(round_num=9, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    o.vision.read_state = Mock(return_value=st9)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    # 拖后消耗品（如简易通讯机）在整备 #7/#9 生成新干员
    o.vision.detect_occupied_bench_slots = Mock(return_value=[9, 8, 7, 5])

    scans = {"n": 0}

    def fake_scan(_img, *, shop_expanded=True, k=1.0, occupied_bench_slots=None):
        scans["n"] += 1
        occ_b = set(occupied_bench_slots or ())
        if scans["n"] == 1:
            o._last_equip_readings = [EquipSlotReading(slot=2, occupied=True, occluded=False)]
            return [2]
        # 拖后：若仍用旧 bench [5,8] 则会把 #7 干员头顶误判为 #3 装备；用现扫 [9,8,7,5] 则返回 []
        if 7 not in occ_b:
            o._last_equip_readings = [EquipSlotReading(slot=3, occupied=True, occluded=False)]
            return [3]
        o._last_equip_readings = [
            EquipSlotReading(slot=2, occupied=False, occluded=False),
            EquipSlotReading(slot=3, occupied=False, occluded=True),
        ]
        return []

    o._scan_equip_slots_safe = Mock(side_effect=fake_scan)
    actor = Mock(w=1280, h=720, dry_run=False)
    res = o._checked_equip_drag(
        object(), device, actor, 2, (2, 1), [2],
        expanded=True, scale=1.0, locked=False, allow_promo_after_drag=True, allow_occluded_slot=True,
    )
    assert res is not None and res[1] == []
    assert o._last_detected_bench_occ == [9, 8, 7, 5]


def test_occluded_equip_can_be_inspected_confirmed_observed_and_equipped(demo):
    import numpy as np
    from agent.vision import EquipSlotReading
    from test_live_guards import screen

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    st.round_num = 9
    o._last_observed_ocr_round = 9
    o.board_unit_records = {(2, 1): "卡达"}
    o.occupied_board_cells = {(2, 1)}
    o._last_detected_equip_occ = []
    o._last_equip_readings = [EquipSlotReading(slot=2, occupied=False, occluded=True)]
    o._occluded_equip_probe_slots.add(2)

    # 1) observe 应将待探查的遮挡槽 #2 放入 unknown_bag
    seat = b.observe(o, st)
    assert 2 in seat.state["unknown_bag"]

    # 2) _resolve_unread 点击装备栏确认：首次点中前方干员 operator，上移 12px 避让后点出「简易通讯机」
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.st = st
    t.locked = set()
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.current = Mock(return_value=frame)
    t._hand = Mock(return_value={6})
    o._scan_equip_slots_safe = Mock(return_value=[])
    clicks_y = []

    def fake_detail(_ctx, _ctrl, _act, pt, **_kw):
        clicks_y.append(pt.y)
        if len(clicks_y) == 1:
            return DetailPanelReading("克莱门莎", "operator", 1.0, panel_opened=True)
        return DetailPanelReading("简易通讯机", "equipment", 1.0, elite=0, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=fake_detail)
    assert t._resolve_unread(seat) is True
    assert len(clicks_y) == 2 and clicks_y[1] == clicks_y[0] - 12
    assert 2 in o._confirmed_occluded_equip_slots
    assert 2 not in o._occluded_equip_probe_slots
    assert o._inspected_equip_cache[2].name == "简易通讯机"

    # 3) 确认后再次 observe，遮挡装备 #2 正常进入 bag 供模型使用
    seat2 = b.observe(o, st)
    assert any(x["slot"] == 2 and x["name"] == "简易通讯机" for x in seat2.state["bag"])

    # 4) 拖动该被遮挡装备并在拖后仍被遮挡时通过点击装备栏确认已清空消耗
    st9 = screen(round_num=9, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    o.vision.read_state = Mock(return_value=st9)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.detect_occupied_bench_slots = Mock(return_value=[6])
    o._invalidate_after_recruitment_use = Mock()
    t._confirm = Mock(return_value=DetailPanelReading("简易通讯机", "equipment", 1.0, panel_opened=True))
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, None, 0.0, panel_opened=False))

    t._equip({"slot": 2, "name": "简易通讯机", "elite": False}, {"cell": [2, 1], "name": "卡达", "items": [], "uid": 201})
    assert 2 not in o._confirmed_occluded_equip_slots
    assert 2 not in o._inspected_equip_cache


def test_self_heal_inspects_occluded_equip_slots_and_skips_empty_or_operator(demo):
    import numpy as np
    from agent.actions import NativeMaaActions
    from agent.vision import EquipSlotReading
    from test_live_guards import screen

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[1, 1] = (10, 10, 10)
    device.image = frame
    o.match_map_id = "m10"
    b.set_map("m10")
    st9 = screen(round_num=9, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True, remaining_deploy=8, money=7)
    o.vision.read_state = Mock(return_value=st9)
    o.vision.read_equip_replace_cancel = Mock(return_value=None)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.scan_board = Mock(return_value=SimpleNamespace(scores={}))
    o.vision.rank_board_candidates = Mock(return_value=[])
    o._scan_bench_slots_safe = Mock(return_value=[6, 7])

    def fake_eq_scan(*_a, **_kw):
        o._last_equip_readings = [
            EquipSlotReading(slot=2, occupied=False, occluded=True),
            EquipSlotReading(slot=3, occupied=False, occluded=True),
        ]
        return []

    o._scan_equip_slots_safe = Mock(side_effect=fake_eq_scan)

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "整备#6" in lbl:
            return DetailPanelReading("克莱门莎", "operator", 1.0, panel_opened=True)
        if "整备#7" in lbl:
            return DetailPanelReading("维伊", "operator", 1.0, panel_opened=True)
        if "遮挡装备#2" in lbl:
            return DetailPanelReading("简易通讯机", "equipment", 1.0, elite=0, panel_opened=True)
        if "遮挡装备#3" in lbl:
            return DetailPanelReading("维伊", "operator", 1.0, panel_opened=True)
        return DetailPanelReading(None, None, 0.0, panel_opened=False)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    assert o._self_heal_alphaark_state(object(), device, actor, b, 1.0, set(), 9, reason="test", heal_idx=1) is True
    assert 2 in o._confirmed_occluded_equip_slots
    assert o._inspected_equip_cache[2].name == "简易通讯机"
    assert 3 not in o._inspected_equip_cache
    assert o._last_detected_equip_occ == []


def test_checked_equip_drag_multiple_occluded_slots_and_post_shift_invalidation(demo):
    """复现 R11 实机现场：多格遮挡装备 (#2/#3/#4 全被整备遮挡) 拖 #4 时不得误报来源已变。"""
    import numpy as np
    from agent.vision import EquipSlotReading
    from test_live_guards import screen

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True, "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (20, 40, 60)
    device.image = frame
    st.round_num = 11
    o._last_observed_ocr_round = 11
    o.board_unit_records = {(1, 1): "卡达"}
    o.occupied_board_cells = {(1, 1)}
    o._last_detected_bench_occ = [3, 4, 5, 6, 7, 8, 9]
    o._last_detected_equip_occ = []
    all_occ = [EquipSlotReading(slot=i, occupied=False, occluded=True) for i in range(5)]
    o._last_equip_readings = list(all_occ)
    o._confirmed_occluded_equip_slots = {2, 3, 4}
    o._inspected_equip_cache = {
        2: DetailPanelReading("简易通讯机", "equipment", 1.0, elite=0, panel_opened=True),
        3: DetailPanelReading("盟约之币", "equipment", 1.0, elite=0, panel_opened=True),
        4: DetailPanelReading("维式重锤", "equipment", 1.0, elite=0, panel_opened=True),
    }
    o._equip_inspect_status = {2: "confirmed", 3: "confirmed", 4: "confirmed"}

    st11 = screen(round_num=11, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    o.vision.read_state = Mock(return_value=st11)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.detect_occupied_bench_slots = Mock(return_value=[3, 4, 5, 6, 7, 8, 9])

    def fake_scan(_img, *, shop_expanded=True, k=1.0, occupied_bench_slots=None):
        o._last_equip_readings = [EquipSlotReading(slot=i, occupied=False, occluded=True) for i in range(5)]
        return []

    o._scan_equip_slots_safe = Mock(side_effect=fake_scan)

    # 1) 多格全遮挡下拖 #4：拖前不应误判 {4} != {2,3,4}，拖后返回 [4] 并标记 occluded_after，点查无详情确认消耗并保留 #2/#3
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.st = st
    t.locked = set()
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.current = Mock(return_value=frame)
    t._confirm = Mock(return_value=DetailPanelReading("维式重锤", "equipment", 1.0, panel_opened=True))
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(None, None, 0.0, panel_opened=False))

    t._equip({"slot": 4, "name": "维式重锤", "elite": False}, {"cell": [1, 1], "name": "卡达", "items": [], "uid": 101})
    assert t.actor.equip_to_board_cell.call_count == 1
    assert 4 not in o._confirmed_occluded_equip_slots
    assert 4 not in o._inspected_equip_cache
    assert o._confirmed_occluded_equip_slots == {2, 3}
    assert o._inspected_equip_cache[2].name == "简易通讯机"
    assert o._inspected_equip_cache[3].name == "盟约之币"

    # 2) 若消耗后相邻装备右移补位到 #4（点查 #4 读出「盟约之币」），应更新 #4 并将旧 #2/#3 标为待重新探查防重名残留
    o._confirmed_occluded_equip_slots = {2, 3, 4}
    o._inspected_equip_cache = {
        2: DetailPanelReading("简易通讯机", "equipment", 1.0, elite=0, panel_opened=True),
        3: DetailPanelReading("盟约之币", "equipment", 1.0, elite=0, panel_opened=True),
        4: DetailPanelReading("维式重锤", "equipment", 1.0, elite=0, panel_opened=True),
    }
    o._equip_inspect_status = {2: "confirmed", 3: "confirmed", 4: "confirmed"}
    o._occluded_equip_probe_slots.clear()
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("盟约之币", "equipment", 1.0, elite=0, panel_opened=True)
    )
    t._equip({"slot": 4, "name": "维式重锤", "elite": False}, {"cell": [1, 1], "name": "卡达", "items": [], "uid": 101})
    assert o._inspected_equip_cache[4].name == "盟约之币"
    assert 4 in o._confirmed_occluded_equip_slots
    assert 2 not in o._inspected_equip_cache and 3 not in o._inspected_equip_cache
    assert {2, 3}.issubset(o._occluded_equip_probe_slots)


def test_checked_equip_drag_mixed_visible_and_occluded_and_full_modal_occluded(demo):
    """混合可见槽+遮挡槽拖可见槽、遮挡槽触发满装弹窗关闭复核、以及未遮挡空槽仍严格拦截。"""
    import numpy as np
    from agent.geometry import PixelPoint
    from agent.vision import EquipSlotReading
    from test_live_guards import screen

    o, _, _, _, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (30, 50, 70)
    device.image = frame
    o._last_observed_ocr_round = 11
    o._last_detected_bench_occ = [6, 7]
    st11 = screen(round_num=11, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    o.vision.read_state = Mock(return_value=st11)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.detect_occupied_bench_slots = Mock(return_value=[6, 7])
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_shop_expanded = Mock(return_value=True)

    # A) #0 可见、#2/#3 被遮挡：拖 #0 成功后 visible 变为 []，应通过复核并返回 []
    scans_a = {"n": 0}

    def fake_scan_a(_img, *, shop_expanded=True, k=1.0, occupied_bench_slots=None):
        scans_a["n"] += 1
        o._last_equip_readings = [
            EquipSlotReading(slot=0, occupied=(scans_a["n"] == 1), occluded=False),
            EquipSlotReading(slot=2, occupied=False, occluded=True),
            EquipSlotReading(slot=3, occupied=False, occluded=True),
        ]
        return [0] if scans_a["n"] == 1 else []

    o._scan_equip_slots_safe = Mock(side_effect=fake_scan_a)
    actor_a = Mock(w=1280, h=720, dry_run=False)
    res_a = o._checked_equip_drag(
        object(), device, actor_a, 0, (1, 1), [0, 2, 3],
        expanded=True, scale=1.0, locked=False, allow_occluded_slot=True,
    )
    assert res_a is not None and res_a[1] == []
    assert o._last_equip_drag_occluded_after is False

    # B) #4 未遮挡但已空（仅 #2/#3 遮挡）-> 拖前严格拦截，不发出拖动
    def fake_scan_b(_img, *, shop_expanded=True, k=1.0, occupied_bench_slots=None):
        o._last_equip_readings = [
            EquipSlotReading(slot=2, occupied=False, occluded=True),
            EquipSlotReading(slot=3, occupied=False, occluded=True),
            EquipSlotReading(slot=4, occupied=False, occluded=False),
        ]
        return []

    o._scan_equip_slots_safe = Mock(side_effect=fake_scan_b)
    actor_b = Mock(w=1280, h=720, dry_run=False)
    assert o._checked_equip_drag(
        object(), device, actor_b, 4, (1, 1), [2, 3, 4],
        expanded=True, scale=1.0, locked=False, allow_occluded_slot=True,
    ) is None
    assert actor_b.equip_to_board_cell.call_count == 0

    # C) 全遮挡槽 #4 拖向满装干员触发替换弹窗 -> 关闭弹窗后复核循环应接受遮挡帧并返回 [4]
    st_modal = screen(round_num=11, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=False)
    state_seq = [st11, st_modal, st11, st11, st11]
    idx = {"i": 0}

    def fake_read_state(*_a, **_kw):
        cur = state_seq[min(idx["i"], len(state_seq) - 1)]
        idx["i"] += 1
        return cur

    o.vision.read_state = Mock(side_effect=fake_read_state)
    o.vision.read_equip_replace_cancel = Mock(return_value=PixelPoint(1080, 140))

    def fake_scan_c(_img, *, shop_expanded=True, k=1.0, occupied_bench_slots=None):
        o._last_equip_readings = [EquipSlotReading(slot=s, occupied=False, occluded=True) for s in (2, 3, 4)]
        return []

    o._scan_equip_slots_safe = Mock(side_effect=fake_scan_c)
    actor_c = Mock(w=1280, h=720, dry_run=False)
    res_c = o._checked_equip_drag(
        object(), device, actor_c, 4, (1, 1), [2, 3, 4],
        expanded=True, scale=1.0, locked=False, allow_occluded_slot=True,
    )
    assert res_c is not None and res_c[1] == [4]
    assert o._last_equip_replace_dismissed is True
    assert o._last_equip_drag_occluded_after is True


def test_board_deployment_scan_waits_facing_fadeout_and_dismisses_in_collapsed_camera(demo):
    """复现 R14 换位后部署遮罩脱困现场：
    1) 朝向补滑后首帧淡出期 overlay=True、次帧已淡出 -> 不应误触发脱困点击；
    2) 真正卡在遮罩时，脱困必须用收起态镜头 shop_expanded=False（不能用拖前 self.expanded=True 误点别格干员），
       若一次安全点击后遮罩仍在（镜头缩放偏移），再兜底点击顶部空白 blank_dismiss_point 脱困。
    """
    import numpy as np
    from agent.main import _BoardDeployment
    from test_live_guards import screen

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[2, 2] = (10, 20, 30)
    device.image = frame
    st.round_num = 14
    st14 = screen(round_num=14, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=False)
    o.vision.read_state = Mock(return_value=st14)
    o.vision.read_facing_cancel = Mock(return_value=None)
    o._scan_bench_slots_safe = Mock(return_value=[4])
    o.occupied_board_cells = {(3, 0), (2, 2)}
    o.board_unit_records = {(3, 0): "溯光星源", (2, 2): "逻各斯"}

    # 1) 补滑后首帧淡出期仍为 overlay，再等一拍即恢复展开 -> 零脱困点击
    actor1 = Mock(w=1280, h=720, dry_run=False)
    dep1 = _BoardDeployment(o, object(), device, actor1, b, st, 1.0, set(), lambda _s: True)
    dep1.expanded = True
    seq1 = iter([
        (True, False, False),   # 首次检测 overlay
        (True, True, False),    # 静等 180ms 后识别方向提示 -> 触发补滑
        (True, False, False),   # 补滑后 280ms 首帧仍在淡出
        (False, False, True),   # 再等一拍淡出完成并恢复展开
    ])
    dep1._panel_state = Mock(side_effect=lambda *_a, **_kw: next(seq1))
    ok1, bench1 = dep1.scan(last_deploy=(2, 2, "right"))
    assert ok1 is True and bench1 == [4]
    actor1.aim_on_tile.assert_called_once()
    actor1.dismiss_detail_safe.assert_not_called()
    actor1.dismiss_detail.assert_not_called()

    # 2) 真卡在遮罩时：先以 shop_expanded=False 调 dismiss_detail_safe，若仍未关闭再调 dismiss_detail 兜底脱困
    actor2 = Mock(w=1280, h=720, dry_run=False)
    dep2 = _BoardDeployment(o, object(), device, actor2, b, st, 1.0, set(), lambda _s: True)
    dep2.expanded = True
    seq2 = iter([
        (True, False, False),   # 首次检测 overlay
        (True, True, False),    # 识别方向提示 -> 补滑
        (True, False, False),   # 补滑后首帧仍 overlay
        (True, False, False),   # 补滑后二次静等仍 overlay -> 进入脱困复位
        (True, False, False),   # dismiss_detail_safe 后镜头缩放仍 overlay -> 兜底 dismiss_detail
        (False, False, True),   # dismiss_detail 后恢复展开
    ])
    dep2._panel_state = Mock(side_effect=lambda *_a, **_kw: next(seq2))
    ok2, bench2 = dep2.scan(last_deploy=(2, 2, "right"))
    assert ok2 is True and bench2 == [4]
    actor2.dismiss_detail_safe.assert_called_once()
    assert actor2.dismiss_detail_safe.call_args.kwargs.get("shop_expanded") is False
    actor2.dismiss_detail.assert_called_once()


def test_remove_waits_for_transient_shop_reexpand_after_drag(demo):
    """复现 R13 撤回/卖出拖放后商店回弹首帧 shop_expanded=False 误抛回合镜头变化错误。"""
    import numpy as np
    from test_live_guards import screen

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[3, 3] = (15, 25, 35)
    device.image = frame
    st.round_num = 13
    st.money = 5
    o._last_observed_ocr_round = 13

    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.st, t.locked, t.same_rest = st, set(), lambda s: bool(getattr(s, "is_rest_phase", False))
    t._confirm = Mock()
    o.vision.has_detail_panel = Mock(return_value=False)

    st_exp = screen(round_num=13, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    st_col = screen(round_num=13, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=False)
    # 拖前展开；拖后第 1 帧仍在商店回弹 (collapsed)，第 2/3 帧恢复展开且余额已入账、槽位已清空
    o.vision.read_state = Mock(side_effect=[st_exp, st_col, st_exp, st_exp])
    o.vision.detect_occupied_bench_slots = Mock(side_effect=[[9], [], []])
    o.vision.read_money = Mock(return_value=6)

    t._remove(b.observe(o, st).identity(109), sale=True)
    t.actor.sell_bench_unit.assert_called_once_with(9, shop_expanded=True)
    assert o.live_bench_slots == [] and b.counts["sells"] == 1

    # 若真实切换回合/退出休整期，必须立即中止不等待
    st_battle = screen(round_num=13, is_rest_phase=False, is_ready=False, is_battle=True, shop_expanded=False)
    o.live_bench_slots = [(9, "慕斯")]
    o.live_bench_meta[9] = {"name": "慕斯", "elite": False, "equips": []}
    o._last_detected_bench_occ = [9]
    o.vision.read_state = Mock(side_effect=[st_exp, st_battle])
    o.vision.detect_occupied_bench_slots = Mock(return_value=[9])
    with pytest.raises(AlphaArkError, match="回合、镜头或详情遮挡发生变化"):
        t._remove(b.observe(o, st).identity(109), sale=True)


def test_shop_expand_auto_dismisses_residual_detail_panel_once(demo):
    """商店展开前若仅残留普通干员详情栏（非朝向轮盘/售出拖拽），应先点顶部空白区自动关闭再展开商店。"""
    import numpy as np
    from test_live_guards import screen

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    st_col = screen(round_num=14, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=False, money=0)
    st_exp = screen(round_num=14, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True, money=0)
    st_exp.level = 5
    st_exp.upgrade_cost = 7
    st_battle = screen(round_num=14, is_rest_phase=False, is_ready=False, is_battle=True, shop_expanded=False)

    # 帧 0/1: 收起+残留详情栏 -> 帧 2: 关闭详情后仍收起 -> 帧 3: 点展开后进入展开态 -> 随后跳出测试循环
    read_seq = iter([st_col, st_col, st_col, st_exp, st_battle])
    o.vision.read_state = Mock(side_effect=lambda *_a, **_kw: next(read_seq, st_battle))
    o.vision.is_shop_collapsed = Mock(return_value=True)
    o.vision.read_equip_replace_cancel = Mock(return_value=None)
    overlay_seq = iter([True, False, False])
    o.vision.is_sell_overlay_visible = Mock(side_effect=lambda *_a, **_kw: next(overlay_seq, False))
    o.vision.has_detail_panel = Mock(return_value=True)
    o.vision.has_facing_prompt = Mock(return_value=False)

    # 拦截 _run_rest_turn 中展开成功后的后续续局检查，只验证商店展开前能自动关详情并展开
    o._recover_missing_roster = Mock(side_effect=RuntimeError("expanded_ok"))
    cfg = {
        "mode": "auto", "brain": "onnx", "model_path": "alphaark",
        "strategy_id": "band_bonus", "auto_ready": True, "dry_run": False,
    }
    with pytest.raises(RuntimeError, match="expanded_ok"):
        o._run_rest_turn(object(), device, cfg)
    # 至少有 2 次点击：1 次 blank_dismiss_point 关闭详情 + 1 次展开商店
    assert len(device.clicks) >= 2
    assert device.clicks[0] == (o.geo.blank_dismiss_point(1280, 720).x, o.geo.blank_dismiss_point(1280, 720).y)


def test_recognize_board_map_applies_boss_round_half_col_shift(demo):
    """首领战展开态整备/棋盘右移半格时，recognize_board_map 必须同步应用 _expanded_col_shift(+0.5)。"""
    import cv2
    import numpy as np

    o, _, _, _, _ = demo
    refs_doc = o.vision._load_board_refs()
    assert refs_doc and "m10" in refs_doc.get("maps", {})
    w, h = 1280, 720
    # 按 m10 展开态参考点在右移 +0.5 列位置绘制合成棋盘帧，验证仅当 _expanded_col_shift 生效时精准识出 m10
    cam_corners = refs_doc["cameras"]["expanded"]
    src = np.array([p[0] for p in cam_corners], dtype=np.float32)
    dst = np.array([p[1] for p in cam_corners], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    ref_rgb = np.array(refs_doc["maps"]["m10"]["expanded"], dtype=np.uint8)
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    idx = 0
    for r in range(5):
        for c in range(-1, 8):
            for sx, sy in ((0.32, 0.72), (0.72, 0.32)):
                pt = cv2.perspectiveTransform(np.array([[[c + 0.5 + sx, r + sy]]], dtype=np.float32), M)[0][0]
                cx, cy = int(round(pt[0] * w)), int(round(pt[1] * h))
                rgb = ref_rgb[idx]
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                cv2.rectangle(img, (max(0, cx - 10), max(0, cy - 10)), (min(w - 1, cx + 10), min(h - 1, cy + 10)), bgr, -1)
                idx += 1

    # 模拟 update_viewport_from_image 检测到首领战半格右移，绕开 demo 夹具对 recognize_board_map 的 Mock
    from agent.vision import StrongholdVision
    o.geo.update_viewport_from_image = Mock(
        side_effect=lambda im, **kw: (setattr(o.geo, "_shifted_hand_frame", (im.shape[1], im.shape[0])), (0, 0, w, h))[1]
    )
    mid, err, gap = StrongholdVision.recognize_board_map(o.vision, img, shop_expanded=True)
    assert mid == "m10" and err < 10.0 and gap > 10.0


def test_recover_missing_roster_skips_ghost_empty_bench_slot(demo):
    """续局重建时若某个视觉误报的整备槽点击后无详情栏（空位伪占），应记为 ghost_bench 跳过而非暂停。"""
    import numpy as np
    from agent.vision import BoardScan
    from test_live_guards import screen

    o, b, _, st, device = demo
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    st14 = screen(
        round_num=14, is_rest_phase=True, is_ready=False, is_battle=False,
        shop_expanded=True, remaining_deploy=b.env.deploy_cap - 1, money=0,
    )
    o.vision.read_state = Mock(return_value=st14)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.recognize_board_map = Mock(return_value=("m10", 20.0, 6.0))
    o.vision.rank_board_candidates = Mock(return_value=[(1, 1)])
    o.vision.detect_occupied_bench_slots = Mock(return_value=[7, 4])
    o.vision.detect_occupied_equip_slots = Mock(return_value=[])

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "场上" in lbl:
            return DetailPanelReading("卡达", "operator", 1.0, panel_opened=True)
        if "#4" in lbl:
            return DetailPanelReading("慕斯", "operator", 1.0, panel_opened=True)
        if "#7" in lbl:
            return DetailPanelReading(None, None, 0.0, panel_opened=False)
        return DetailPanelReading(None, None, 0.0, panel_opened=False)

    o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    actor = Mock(w=1280, h=720, dry_run=False)
    assert o._recover_missing_roster(object(), device, actor, b, st14, frame, 1.0, set()) is True
    assert o.live_bench_slots == [(4, "慕斯")]
    assert o._last_detected_bench_occ == [4]


def test_confirm_syncs_operator_equips_and_preserves_elite_status(demo):
    """确认干员名字时顺手把详情栏已穿戴装备同步到 board_unit_meta / live_bench_meta，保留既有精锐装备且不因空列表误清空。"""
    import numpy as np

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[3, 3] = (10, 20, 30)
    device.image = frame

    # 场上 (3, 3) 拜松原本只记了 1 件精锐装备，详情查名时读出 2 件（含新增装备 + 一个不在 gear 表的非法词）
    b.gear = b.gear | frozenset({"变形同构体", "迅捷作战粮"})
    o.board_unit_meta[(3, 3)] = {
        "name": "拜松",
        "elite": False,
        "facing": "right",
        "equips": ["变形同构体"],
        "equip_items": [{"name": "变形同构体", "elite": True}],
    }
    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.st, t.locked, t.same_rest = st, set(), lambda s: True
    t.check = Mock()

    piece_board = {"name": "拜松", "uid": b.board_uid((3, 3)), "cell": [3, 3], "elite": False}
    t._read = Mock(
        return_value=DetailPanelReading(
            "拜松", "operator", 0.96, elite=0, panel_opened=True,
            equips=["变形同构体", "迅捷作战粮", "不存在的伪装备"],
        )
    )
    t._confirm(piece_board)

    meta = o.board_unit_meta[(3, 3)]
    assert meta["equips"] == ["变形同构体", "迅捷作战粮"]
    assert meta["equip_items"] == [
        {"name": "变形同构体", "elite": True},
        {"name": "迅捷作战粮", "elite": False},
    ]
    assert piece_board["uid"] in t._full_equip_targets
    assert o.unit_equipped_items.get("拜松") == ["变形同构体", "迅捷作战粮"]

    # 后续详情若返回空列表（如偶发 OCR 漏读或测试桩省略 equips），绝不抹除既有装备
    t._read = Mock(
        return_value=DetailPanelReading("拜松", "operator", 0.96, elite=0, panel_opened=True, equips=[])
    )
    t._confirm(piece_board)
    assert o.board_unit_meta[(3, 3)]["equips"] == ["变形同构体", "迅捷作战粮"]

    # 整备格 #9 慕斯查名同步装备到 live_bench_meta
    o.live_bench_meta[9] = {"name": "慕斯", "elite": False, "equips": []}
    piece_bench = {"name": "慕斯", "uid": 109, "slot": 9, "elite": False}
    t._read = Mock(
        return_value=DetailPanelReading(
            "慕斯", "operator", 0.95, elite=0, panel_opened=True, equips=["迅捷作战粮"],
        )
    )
    t._confirm(piece_bench)
    assert o.live_bench_meta[9]["equips"] == ["迅捷作战粮"]
    assert 109 not in t._full_equip_targets


def test_equip_pre_blocks_full_operator_confirmed_during_name_check(demo):
    """_equip 拖前查名确认目标已满 2 件装备时，直接同步账本并预拦截返回 _EQUIP_REJECTED（零白拖）；消耗品与暴躁铁皮 6 格例外正常放行。"""
    import numpy as np
    from agent.alphaark_live import _EQUIP_REJECTED

    o, b, _, st, device = demo
    b.gear = b.gear | frozenset({"变形同构体", "迅捷作战粮"})
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[3, 3] = (10, 20, 30)
    device.image = frame
    o._inspected_equip_cache = {
        0: DetailPanelReading("维式重锤", "equipment", 0.95, panel_opened=True),
        1: DetailPanelReading("盟约之币", "equipment", 0.95, panel_opened=True),
    }
    o._last_detected_equip_occ = [0, 1]

    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.st, t.locked, t.same_rest = st, set(), lambda s: True
    t.check = Mock()
    t.current = Mock(return_value=frame)
    t._bag = Mock(return_value={0, 1})
    o._checked_equip_drag = Mock(return_value=(frame, [0]))

    tgt_full = {"name": "拜松", "uid": b.board_uid((3, 3)), "cell": [3, 3], "elite": False}
    eq_perm = {"slot": 0, "name": "维式重锤", "elite": False}
    eq_coin = {"slot": 1, "name": "盟约之币", "elite": False}

    def fake_read(piece, *, item=False, discover=False):
        if item:
            return DetailPanelReading(piece["name"], "equipment", 0.95, panel_opened=True)
        return DetailPanelReading(
            piece["name"], "operator", 0.96, elite=0, panel_opened=True,
            equips=["迅捷作战粮", "变形同构体"],
        )

    t._read = Mock(side_effect=fake_read)

    # 1) 永久装备面对详情确认为 2 件满装的常规干员 -> 预拦截不拖动，直接交由模型选下一候选
    ret = t._equip(eq_perm, tgt_full)
    assert ret == _EQUIP_REJECTED
    o._checked_equip_drag.assert_not_called()
    assert tgt_full["uid"] in t._full_equip_targets
    assert (0, tgt_full["uid"]) in t._rejected_equips
    assert o.board_unit_meta[(3, 3)]["equips"] == ["迅捷作战粮", "变形同构体"]

    # 2) 消耗品（盟约之币）不受满 2 件限制，正常放行拖动
    t._equip(eq_coin, tgt_full)
    o._checked_equip_drag.assert_called_once()

    # 3) 暴躁铁皮可带 6 件装备，读到 2 件时不拦截
    o._checked_equip_drag.reset_mock()
    o._checked_equip_drag.return_value = (frame, [])
    o.board_unit_records[(4, 3)] = "暴躁铁皮"
    o.board_unit_meta[(4, 3)] = {"name": "暴躁铁皮", "elite": False, "facing": "right", "equips": []}
    tgt_tin = {"name": "暴躁铁皮", "uid": b.board_uid((4, 3)), "cell": [4, 3], "elite": False}
    t._bag = Mock(return_value={0})
    t._equip(eq_perm, tgt_tin)
    o._checked_equip_drag.assert_called_once()
    assert tgt_tin["uid"] not in t._full_equip_targets


def test_board_deployment_place_tall_move_upper_cell_flicker_verifies_via_detail(demo):
    """换位后仅目标正上方格帧间闪烁（{(4,1)} 与 {(4,0),(4,1)} 交替），目标格与源格稳定时应放行详情查名确认并同步装备。"""
    import numpy as np
    from agent.main import _BoardDeployment
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    b.gear = b.gear | frozenset({"迅捷作战粮"})
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    o.board_unit_records = {(3, 3): "拜松", (4, 3): "霜叶"}
    o.occupied_board_cells = {(3, 3), (4, 3)}
    o.board_unit_meta = {
        (3, 3): {"name": "拜松", "elite": False, "facing": "right", "equips": []},
        (4, 3): {"name": "霜叶", "elite": False, "facing": "right", "equips": []},
    }
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})

    actor = Mock(w=1280, h=720, dry_run=False)
    dep = _BoardDeployment(o, object(), device, actor, b, st, 1.0, set(), lambda _s: True)
    dep.expanded = True
    dep.tiles = b.env.catalog.maps["m10"].tiles
    dest = next(
        (c, r) for (c, r), tile in sorted(b.env.catalog.maps["m10"].tiles.items())
        if r >= 1 and not tile.is_high and (c, r) not in {(3, 3), (4, 3)}
    )
    above = (dest[0], dest[1] - 1)
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    patches = {c: np.zeros((4, 4, 3), dtype=np.uint8) for c in b.env.catalog.maps["m10"].tiles}
    before_scan = BoardScan(scores={(3, 3): 0.9, (4, 3): 0.9}, corners=corners, patches=patches)
    flicker_a = BoardScan(scores={dest: 0.9, (4, 3): 0.9}, corners=corners, patches=patches)
    flicker_b = BoardScan(scores={dest: 0.9, above: 0.6, (4, 3): 0.9}, corners=corners, patches=patches)
    # 拖前 1 帧 + 拖后 6 帧交替闪烁 + 查名后 1 帧确认
    scan_seq = iter([before_scan, flicker_a, flicker_b, flicker_a, flicker_b, flicker_a, flicker_b, flicker_b])
    dep.scan = Mock(return_value=(True, []))
    dep.frame = Mock(return_value=frame)
    dep._grid_frame = Mock(side_effect=lambda *_a, **_kw: next(scan_seq))
    dep._remaining = Mock(return_value=2)
    o.vision.detect_occupied_bench_slots = Mock(return_value=[])
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading(
            "拜松", "operator", 0.95, elite=0, panel_opened=True, equips=["迅捷作战粮"],
        )
    )

    actual, after_slots, spawn = dep.place(
        None, "拜松", dest, "right", source=(3, 3),
    )
    assert actual == dest and after_slots == [] and spawn is None
    o.inspect_point_via_detail.assert_called_once()
    assert o.board_unit_meta[(3, 3)]["equips"] == ["迅捷作战粮"]


def test_shop_expand_auto_cancels_residual_facing_wheel_once(demo):
    """休整期入口若残留朝向轮盘（红色×点击取消，挡住右下角展开按钮），应自动点击一次取消后再展开商店。"""
    import numpy as np
    from agent.geometry import PixelPoint
    from test_live_guards import screen

    o, _, _, _, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    st_col = screen(round_num=1, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=False, money=0)
    st_exp = screen(round_num=1, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True, money=0)
    st_exp.level = 1
    st_exp.upgrade_cost = 5
    st_battle = screen(round_num=1, is_rest_phase=False, is_ready=False, is_battle=True, shop_expanded=False)

    read_seq = iter([st_col, st_col, st_col, st_exp, st_battle])
    o.vision.read_state = Mock(side_effect=lambda *_a, **_kw: next(read_seq, st_battle))
    collapsed_seq = iter([False, False, True, False])
    o.vision.is_shop_collapsed = Mock(side_effect=lambda *_a, **_kw: next(collapsed_seq, False))
    o.vision.read_equip_replace_cancel = Mock(return_value=None)
    o.vision.read_facing_cancel = Mock(return_value=PixelPoint(575, 290))
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)

    o._recover_missing_roster = Mock(side_effect=RuntimeError("facing_recovered_ok"))
    cfg = {
        "mode": "auto", "brain": "onnx", "model_path": "alphaark",
        "strategy_id": "band_bonus", "auto_ready": True, "dry_run": False,
    }
    with pytest.raises(RuntimeError, match="facing_recovered_ok"):
        o._run_rest_turn(object(), device, cfg)
    assert (575, 290) in device.clicks


def test_remove_sale_triggering_promo_pick_records_sell_cleanly(demo):
    """卖出整备干员（如吉星）后立刻弹出 0 金三选一促销页时，应连续两帧确认促销页并正常完成售出记账。"""
    import numpy as np
    from test_live_guards import screen

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[3, 3] = (15, 25, 35)
    device.image = frame
    st.round_num = 14
    st.money = 12
    o._last_observed_ocr_round = 14

    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.actor = Mock(w=1280, h=720, dry_run=False)
    t.st, t.locked, t.same_rest = st, set(), lambda s: bool(getattr(s, "is_rest_phase", False))
    t._confirm = Mock()
    o.vision.has_detail_panel = Mock(return_value=False)

    st_exp = screen(round_num=14, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True)
    st_promo = screen(
        round_num=14, is_rest_phase=True, is_ready=False, is_battle=False,
        shop_expanded=False, in_promo_pick=True,
    )
    o.vision.read_state = Mock(side_effect=[st_exp, st_promo, st_promo])
    o.vision.detect_occupied_bench_slots = Mock(return_value=[9])

    t._remove(b.observe(o, st).identity(109), sale=True)
    t.actor.sell_bench_unit.assert_called_once_with(9, shop_expanded=True)
    assert o.live_bench_slots == [] and b.counts["sells"] == 1


def test_recover_missing_roster_inherits_locked_map_from_same_round_snapshot(demo):
    """R14 首领战热重载续局时若满场遮挡未自动识图，应从同回合已锁定快照继承 map_id 而非暂停。"""
    import json
    import numpy as np
    from test_live_guards import screen

    o, b, _, st, device = demo
    o.match_map_id = None
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o._state_path.write_text(
        json.dumps({"match": {"map_id": "m02", "map_locked": True}, "ocr": {"round": 14, "is_question_round": False}}),
        encoding="utf-8",
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    st14 = screen(
        round_num=14, is_rest_phase=True, is_ready=False, is_battle=False,
        shop_expanded=True, remaining_deploy=b.env.deploy_cap - 1, money=4,
    )
    o.vision.read_state = Mock(return_value=st14)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.recognize_board_map = Mock(return_value=(None, 29.7, 2.4))
    o.vision.rank_board_candidates = Mock(return_value=[(1, 2)])
    o.vision.detect_occupied_bench_slots = Mock(return_value=[])
    o.vision.detect_occupied_equip_slots = Mock(return_value=[])
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("拜松", "operator", 1.0, panel_opened=True)
    )
    actor = Mock(w=1280, h=720, dry_run=False)
    assert o._recover_missing_roster(object(), device, actor, b, st14, frame, 1.0, set()) is True
    assert o.match_map_id == "m02"
    assert o.board_unit_records == {(1, 2): "拜松"}


def test_force_continue_disables_safety_pause_and_recovers_alphaark_turn(demo):
    """开启 force_continue（关闭安全遮罩）后，AlphaArk 遇障不锁 paused=True：第 1 次清遮罩重试，同回合第 2 次强制发送就绪；手动暂停仍生效。"""
    import numpy as np
    from agent.geometry import PixelPoint
    from test_live_guards import screen

    o, _, _, _, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    o._last_observed_ocr_round = 12
    # 旧配置没有该字段时，也应默认走第一次重试、第二次就绪的分支。
    control = o.read_manual_control()
    control.pop("force_continue")
    o._write_manual_control(control)
    assert o._is_force_continue()

    o.vision.read_equip_replace_cancel = Mock(return_value=PixelPoint(1220, 180))
    o.vision.read_facing_cancel = Mock(return_value=None)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_sell_overlay_visible = Mock(return_value=False)
    o.board_unit_records = {(1, 2): "截云"}
    o.vision.read_state = Mock(
        return_value=screen(round_num=12, is_rest_phase=True, is_ready=False, is_battle=False, shop_expanded=True,
                            raw_ready="准备就绪")
    )
    o._submit_ready = Mock()
    o._run_rest_turn = Mock(side_effect=AlphaArkError("模拟实机异常"))

    cfg = {
        "mode": "auto", "brain": "onnx", "model_path": "alphaark",
        "strategy_id": "band_bonus", "auto_ready": True, "dry_run": False,
    }

    # 第 1 次同回合异常：不触发安全暂停（paused 保持 False），先清理遮罩返回重试
    res1 = o.execute_rest_turn(object(), device, cfg)
    assert res1["force_continued"] is True
    assert res1["actions"] == ["强制继续·清遮罩重试"]
    assert o.read_manual_control()["paused"] is False
    assert (1220, 180) in device.clicks
    o._submit_ready.assert_not_called()

    # 第 2 次同回合异常：跳过争议动作直接强制就绪进入下一回合，仍不锁死 paused
    o.vision.read_equip_replace_cancel.return_value = None
    res2 = o.execute_rest_turn(object(), device, cfg)
    assert res2["force_continued"] is True
    assert res2["actions"] == ["强制继续·直接就绪"]
    assert o.read_manual_control()["paused"] is False
    o._submit_ready.assert_called_once()

    # 用户主动手动暂停（paused=True）时，绝不越权强行继续
    o._write_manual_control({**o.read_manual_control(), "force_continue": True, "paused": True})
    assert o._is_force_continue() is False


def test_force_continue_reward_fallback_and_manual_command_unpauses(demo, tmp_path):
    """开启 force_continue 时选奖匹配失败自动回退第 1 项不暂停；force_continue_now 指令能立刻解除 paused 并清遮罩重置卡点。"""
    import numpy as np
    from agent.geometry import PixelPoint
    from agent.vision import RewardDecisionReading
    from web_ui import StrongholdWebController

    o, b, _, _, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (10, 20, 30)
    device.image = frame
    o._write_manual_control({**o.read_manual_control(), "force_continue": True, "paused": False})

    opt0 = RewardOptionReading(col_idx=0, label="稳健补给", tap_point=(360, 420), score=10.0, raw_text="无法唯一匹配文案A")
    opt1 = RewardOptionReading(col_idx=1, label="激进补给", tap_point=(640, 420), score=8.0, raw_text="无法唯一匹配文案B")
    reading = RewardDecisionReading(kind="bounty", title="悬赏决策", options=[opt0, opt1], confirm_point=(640, 620))
    o.vision.read_reward_decision_screen = Mock(side_effect=[reading, reading])
    b.pick_reward = Mock(side_effect=AlphaArkError("奖励无法唯一匹配"))

    res = o.execute_pick_reward(object(), device, {"brain": "onnx", "model_path": "alphaark", "dry_run": False})
    assert res["picked"] == "稳健补给"
    assert o.read_manual_control()["paused"] is False

    # Web 端下发 force_continue_now：即使处于 paused=True 也会立刻解除暂停，并由控制器清遮罩复位卡点
    root = tmp_path / "web_fc"
    (root / "debug").mkdir(parents=True)
    (root / "models").mkdir(parents=True)
    (root / "presets").mkdir(parents=True)
    wc = StrongholdWebController(root_dir=root)
    wc.update_manual_control({"paused": True, "force_continue": True})
    assert wc.get_manual_control()["paused"] is True
    ok, msg, st_after = wc.enqueue_manual_command({"cmd": "force_continue_now"})
    assert ok is True and "强制" in msg
    assert st_after["paused"] is False

    o._control_path = wc.control_file
    o._finish_only_round = 14
    o._force_continue_hits = 2
    o.vision.read_equip_replace_cancel = Mock(return_value=None)
    o.vision.read_facing_cancel = Mock(return_value=PixelPoint(570, 290))
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.is_shop_collapsed = Mock(return_value=False)
    mc_res = o._run_manual_control(object(), device, {"ui_scale": 1.0})
    assert "force_continue_now" in mc_res["executed"]
    assert mc_res["paused"] is False
    assert o._finish_only_round is None and o._force_continue_hits == 0
    assert (570, 290) in device.clicks


def test_alphaark_read_and_remove_low_contrast_ice_board_unit_uses_detail_and_triple_verify(demo):
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m11"
    b.set_map("m11")
    o.board_unit_records = {(3, 3): "摆渡人", (4, 3): "霜叶"}
    o.occupied_board_cells = {(3, 3), (4, 3)}
    o.board_unit_meta = {
        (3, 3): {"name": "摆渡人", "elite": False, "facing": "right", "equips": ["迅捷作战粮"]},
        (4, 3): {"name": "霜叶", "elite": False, "facing": "right", "equips": []},
    }
    st.money = 11
    st.remaining_deploy = 0

    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t.actor = Mock(w=1280, h=720, history=[])
    t.st, t.locked = st, set()
    t.current = Mock(return_value=frame)
    t._hand = Mock(return_value={4, 6, 7, 9})
    dep = Mock()
    # 模拟 m11 冰面上 (3, 3) 摆渡人在 patches 中存在，但 scores 始终漏检该格
    patch_stub = np.zeros((56, 64), dtype=np.uint8)
    ice_scan = BoardScan((), {(3, 3): patch_stub, (4, 3): patch_stub}, {(4, 3): 0.91})
    dep._grid_frame = Mock(return_value=ice_scan)
    t._deployment = Mock(return_value=dep)
    o.vision.read_money = Mock(return_value=13)
    o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=1))
    o._check_auto_input = Mock()
    inspect_seq = iter([
        DetailPanelReading("摆渡人", "operator", 1.0, elite=0, equips=["迅捷作战粮"], panel_opened=True),
        DetailPanelReading(None, "operator", 0.0, panel_opened=False),
    ])
    o.inspect_point_via_detail = Mock(side_effect=lambda *a, **kw: next(inspect_seq))

    piece = {
        "name": "摆渡人",
        "uid": b.board_uid((3, 3)),
        "cell": [3, 3],
        "elite": False,
        "items": [{"name": "迅捷作战粮", "elite": False}],
    }
    t._remove(piece, sale=True)
    assert (3, 3) not in o.board_unit_records
    t.actor.sell_board_unit.assert_called_once_with(3, 3, shop_expanded=True, unit_name="摆渡人")
    assert o.inspect_point_via_detail.call_count == 2

    # 1) 拖后详情复核仍看到摆渡人（未真正卖掉）时，严格抛错拒绝记账
    o.board_unit_records[(3, 3)] = "摆渡人"
    o.occupied_board_cells.add((3, 3))
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("摆渡人", "operator", 1.0, elite=0, equips=["迅捷作战粮"], panel_opened=True)
    )
    with pytest.raises(AlphaArkError, match="离场结果无法确认"):
        t._remove(piece, sale=True)
    assert (3, 3) in o.board_unit_records

    # 2) 关闭 click_inspect_uncertain 时，绝不绕过视觉占用校验
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": False})
    with pytest.raises(AlphaArkError, match="无法确认占用"):
        t._read(piece)


def test_tall_move_rechecks_source_empty_when_below_unit_lights_source_in_final_scan(demo):
    """tall_move 查落点并关闭详情后，若下方邻格立绘在 final_scan 闪亮原格 source，须实机点查 source 确认为空才放行，否则严格暂停。"""
    import numpy as np
    from agent.main import _AutoInputStopped, _BoardDeployment
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m06"
    b.set_map("m06")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    corners = (0, 0, 1280, 720)
    patch_before = np.zeros((56, 64), dtype=np.uint8)
    patch_after = np.full((56, 64), 120, dtype=np.uint8)
    patches_before = {(c, r): patch_before for c in range(6) for r in range(4)}
    patches_after = {
        (c, r): (patch_after if (c, r) in ((3, 0), (3, 1)) else patch_before)
        for c in range(6) for r in range(4)
    }
    before_scan = BoardScan(corners, patches_before, {(3, 2): 0.92, (3, 3): 0.94})
    after_scan = BoardScan(corners, patches_after, {(3, 0): 0.68, (3, 1): 0.93, (3, 3): 0.94})
    # final_scan 里下方 (3, 3) 干员立绘闪亮原格 (3, 2)
    final_scan_lit_src = BoardScan(corners, patches_after, {(3, 0): 0.68, (3, 1): 0.93, (3, 2): 0.62, (3, 3): 0.94})

    def _run_case(src_rd: DetailPanelReading):
        o.board_unit_records = {(3, 2): "异客", (3, 3): "水灯心"}
        o.occupied_board_cells = {(3, 2), (3, 3)}
        o.board_unit_meta = {
            (3, 2): {"name": "异客", "elite": False, "facing": "down", "equips": []},
            (3, 3): {"name": "水灯心", "elite": False, "facing": "right", "equips": []},
        }
        actor = Mock(w=1280, h=720)
        actor._sleep = Mock()
        o.vision.detect_occupied_bench_slots = Mock(return_value=[])
        o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=6))
        dep = _BoardDeployment(o, object(), device, actor, b, st, 1.0, set(), lambda _s: True)
        dep.shared_only = False
        dep._allowed = Mock(return_value=True)
        dep.frame = Mock(return_value=frame)
        dep.scan = Mock(return_value=(frame, []))
        dep.last_scan_frame = frame
        dep._remaining = Mock(return_value=6)
        scans = iter([before_scan, after_scan, after_scan, final_scan_lit_src, final_scan_lit_src])
        dep._grid_frame = Mock(side_effect=lambda *_a, **_kw: next(scans, final_scan_lit_src))
        # 跳过落格前空位视觉阻塞
        dep._board_before_place = Mock(return_value=(frame, before_scan, []))
        calls = []

        def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
            lbl = kw.get("label", "")
            calls.append((lbl, kw.get("before_image")))
            if "落点核对" in lbl:
                return DetailPanelReading("异客", "operator", 1.0, elite=0, equips=[], panel_opened=True)
            if "源格空位复核" in lbl:
                return src_rd
            raise AssertionError(f"unexpected {lbl}")

        o.inspect_point_via_detail = Mock(side_effect=fake_inspect)
        return dep.place(None, "异客", (3, 1), "down", source=(3, 2)), calls

    # 1) 正例：实机补查源格 (3, 2) 严格返回空（panel_opened=False, name=None），且 before_image=None 使用新鲜帧 -> 放行
    (landed, _, _), calls = _run_case(DetailPanelReading(None, "operator", 0.0, panel_opened=False))
    assert landed == (3, 1)
    assert any("源格空位复核(3, 2)" in lbl and before_img is None for lbl, before_img in calls)

    # 2) 反例：实机补查源格 (3, 2) 仍显示有详情（panel_opened=True）-> 严格安全暂停，绝不放行
    with pytest.raises(_AutoInputStopped, match="仍有角色详情"):
        _run_case(DetailPanelReading(None, "operator", 0.0, panel_opened=True))


def test_confirm_retries_unconfirmed_elite_and_blocks_sale_when_same_name_has_elite(demo):
    o, b, _, st, device = demo
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor = Mock(_sleep=Mock())
    o.board_unit_meta = {}
    o.live_bench_meta = {
        0: {"name": "华法琳", "elite": True, "equips": []},
        1: {"name": "华法琳", "elite": False, "equips": []},
    }
    piece_elite = {"name": "华法琳", "slot": 0, "elite": True, "uid": 11, "items": []}
    piece_normal = {"name": "华法琳", "slot": 1, "elite": False, "uid": 12, "items": []}

    # 1) 首帧等级缺失(elite=None)、重试读出精锐(LV60) -> 正常通过
    reads = iter([
        DetailPanelReading("华法琳", "operator", 1.0, elite=None, level=None, panel_opened=True),
        DetailPanelReading("华法琳", "operator", 1.0, elite=1, level=60, panel_opened=True),
    ])
    t._read = Mock(side_effect=lambda *_a, **_kw: next(reads))
    rd = t._confirm(piece_elite, sale=True)
    assert rd.elite == 1 and rd.level == 60
    assert t._read.call_count == 2

    # 2) 反例：同名存在精锐华法琳，卖出记为普通(elite=False)的 #1 时，重读仍 elite=None -> 严禁盲卖
    t._read = Mock(return_value=DetailPanelReading("华法琳", "operator", 1.0, elite=None, level=None, panel_opened=True))
    with pytest.raises(AlphaArkError, match="期望精锐=False, 实读精锐=None"):
        t._confirm(piece_normal, sale=True)
    assert t._read.call_count == 2

    # 3) 反例：实读等级明确与账本精锐冲突(LV60 vs 期望普通) -> 严格拒绝
    t._read = Mock(return_value=DetailPanelReading("华法琳", "operator", 1.0, elite=1, level=60, panel_opened=True))
    with pytest.raises(AlphaArkError, match="期望精锐=False, 实读精锐=1, 等级=60"):
        t._confirm(piece_normal, sale=True)


def test_self_heal_reconcile_rejects_unconfirmed_elite_for_old_elite_or_duplicate_name(demo):
    from agent.actions import NativeMaaActions

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m02"
    b.set_map("m02")
    st.round_num = 15
    st.remaining_deploy = 7  # cap=8 -> expected=1
    st.money = 2
    o.board_unit_records = {(2, 0): "风絮"}
    o.occupied_board_cells = {(2, 0)}
    o.board_unit_meta = {(2, 0): {"name": "风絮", "elite": False, "facing": "right", "equips": []}}
    o.live_bench_slots = [(0, "华法琳"), (1, "华法琳")]
    o.live_bench_meta = {
        0: {"name": "华法琳", "elite": True, "equips": []},
        1: {"name": "华法琳", "elite": False, "equips": []},
    }
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    actor._sleep = Mock()
    o.vision.recognize_board_map = Mock(return_value=("m02", 0.99, 0.2))
    o.vision.rank_board_candidates = Mock(return_value=[(2, 0)])
    o.vision.read_state = Mock(return_value=st)
    o._scan_bench_slots_safe = Mock(return_value=[0, 1])
    o._scan_equip_slots_safe = Mock(return_value=[])
    o._last_equip_readings = []

    # 1) 反例（复现 R15 华法琳死循环）：整备 #0 华法琳重查仍 elite=None，必须诚实返回 False 退出，不得沿用旧 True 假装自愈成功
    def inspect_unconfirmed(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "场上" in lbl:
            return DetailPanelReading("风絮", "operator", 1.0, elite=0, level=1, panel_opened=True)
        if "#0" in lbl:
            return DetailPanelReading("华法琳", "operator", 1.0, elite=None, level=None, panel_opened=True)
        return DetailPanelReading("华法琳", "operator", 1.0, elite=0, level=1, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=inspect_unconfirmed)
    ok_bad = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), 15, reason="华法琳精英状态不符", heal_idx=1,
    )
    assert ok_bad is False

    # 2) 正例：整备 #0 华法琳重查明确读出 LV60(elite=1)、#1 读出 LV1(elite=0) -> 与 _confirm 同口径成功自愈
    def inspect_confirmed(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "场上" in lbl:
            return DetailPanelReading("风絮", "operator", 1.0, elite=0, level=1, panel_opened=True)
        if "#0" in lbl:
            return DetailPanelReading("华法琳", "operator", 1.0, elite=1, level=60, panel_opened=True)
        return DetailPanelReading("华法琳", "operator", 1.0, elite=0, level=1, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=inspect_confirmed)
    ok_good = o._self_heal_alphaark_state(
        object(), device, actor, b, 1.0, set(), 15, reason="华法琳精英状态不符", heal_idx=1,
    )
    assert ok_good is True
    assert o.live_bench_meta[0]["elite"] is True
    assert o.live_bench_meta[1]["elite"] is False


def test_resume_roster_blocks_unconfirmed_elite_on_duplicate_name_or_old_elite(demo):
    from agent.actions import NativeMaaActions
    from agent.main import _AutoInputStopped

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m02"
    b.set_map("m02")
    o.board_unit_records.clear()
    o.occupied_board_cells.clear()
    o.board_unit_meta.clear()
    st.round_num = 15
    st.remaining_deploy = 7  # expected=1

    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    actor._sleep = Mock()
    o.vision.recognize_board_map = Mock(return_value=("m02", 0.99, 0.2))
    o.vision.rank_board_candidates = Mock(return_value=[(1, 1)])
    o.vision.read_state = Mock(return_value=st)
    o._scan_bench_slots_safe = Mock(return_value=[0])
    o._scan_equip_slots_safe = Mock(return_value=[])

    # 同名两只华法琳（场上 + 整备），其中场上那只重查后仍无法读出等级(elite=None) -> 必须安全暂停，不能静默落成 False
    def inspect_dup(_ctx, _ctrl, _act, _pt, **kw):
        lbl = kw.get("label", "")
        if "场上" in lbl:
            return DetailPanelReading("华法琳", "operator", 1.0, elite=None, level=None, panel_opened=True)
        return DetailPanelReading("华法琳", "operator", 1.0, elite=0, level=1, panel_opened=True)

    o.inspect_point_via_detail = Mock(side_effect=inspect_dup)
    with pytest.raises(_AutoInputStopped, match="无法从详情栏等级确认精锐状态"):
        o._recover_missing_roster(object(), device, actor, b, st, device.image, 1.0, set())
    assert o.read_manual_control()["paused"]


@pytest.mark.parametrize("stop", ["manual", "channel"])
def test_receipt_consumable_sync_propagates_control_stop(demo, stop):
    from agent.actions import AutoInputStopped, InputChannelError

    owner, brain, _, _, device = demo
    turn = AlphaArkTurn(owner, brain, object(), device, 1, [])
    error = (AutoInputStopped if stop == "manual" else InputChannelError)("中止神器复核")
    turn._read = Mock(side_effect=error)
    with pytest.raises(type(error), match="中止神器复核"):
        turn._sync_consumable_elite_upgrade(
            "拟态物质", {"name": "拟态物质", "elite": False, "slot": 4},
            {"name": "卡涅利安", "elite": False, "slot": 1},
            None, pre_normal_board=[(5, 1)], pre_normal_bench=[1],
        )
    turn._read.assert_called_once()


def test_receipt_packet_promo_wait_preserves_manual_takeover(demo, monkeypatch):
    from agent.actions import AutoInputStopped

    owner, brain, _, _, device = demo
    owner.info_source = "packet"
    turn = AlphaArkTurn(owner, brain, object(), device, 1, [])
    st = SimpleNamespace(in_promo_pick=True, promo_picked=True, shop_cards={})
    turn._last_offer = turn._shop_sig(st)
    monkeypatch.setattr("agent.alphaark_live.time.sleep", lambda *_: None)
    turn.frame = Mock(side_effect=AutoInputStopped("人工已接管"))
    with pytest.raises(AutoInputStopped, match="人工已接管"):
        turn._verify_previous(st)
    turn.frame.assert_called_once()


def test_mimic_substance_syncs_live_elite_upgrade_and_consumes_merged_bench_slot(demo):
    import numpy as np

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.board_unit_records = {(3, 2): "迷迭香"}
    o.occupied_board_cells = {(3, 2)}
    o.board_unit_meta = {(3, 2): {"name": "迷迭香", "elite": False, "facing": "left", "equips": []}}
    o.live_bench_slots = [(3, "迷迭香")]
    o.live_bench_meta = {3: {"name": "迷迭香", "elite": False, "equips": []}}

    t = AlphaArkTurn(o, b, object(), device, 1, [])
    after_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 模拟拟态物质触发三合一：整备 #3 迷迭香消失，场上 (3,2) 迷迭香实机详情升级为 LV60 (elite=1)
    t._hand = Mock(return_value=set())
    t._read = Mock(return_value=DetailPanelReading("迷迭香", "operator", 1.0, elite=1, level=60, panel_opened=True))

    t._sync_consumable_elite_upgrade(
        "拟态物质",
        {"name": "拟态物质", "elite": False, "slot": 4},
        {"name": "迷迭香", "elite": False, "slot": 3},
        after_img,
        pre_normal_board=[(3, 2)],
        pre_normal_bench=[3],
    )
    assert o.board_unit_meta[(3, 2)]["elite"] is True
    assert 3 not in o.live_bench_meta
    assert all(s != 3 for s, _ in o.live_bench_slots)


def test_remove_board_recall_and_sale_with_above_empty_vanish_and_special_terrain(demo):
    """复现 M03 R12 撤回(4,1)与 R10 卖出(5,1)：上方空位角标随离场熄灭、原格因下方遮挡或高台/特殊地形仍亮时可靠确认。"""
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m03"
    b.set_map("m03")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1) 正例：M03 R12 撤回 (4,1)「艾雅法拉」——上方空位 (4,0) 被立绘点亮后随离场熄灭，下方 (4,2) 站着卡涅利安使 (4,1) 仍亮
    o.board_unit_records = {(4, 1): "艾雅法拉", (4, 2): "卡涅利安"}
    o.occupied_board_cells = {(4, 1), (4, 2)}
    o.board_unit_meta = {
        (4, 1): {"name": "艾雅法拉", "elite": False, "facing": "down", "equips": []},
        (4, 2): {"name": "卡涅利安", "elite": True, "facing": "right", "equips": []},
    }
    st.money = 14
    st.remaining_deploy = 0

    t = AlphaArkTurn(o, b, object(), device, 1.0, set())
    t.actor = Mock(w=1280, h=720, history=[])
    t.st = st
    t.current = Mock(return_value=frame)
    t._confirm = Mock()
    # 撤回前整备 {2}，撤回后稳定新增 #9
    hand_seq = iter([{2}, {2, 9}, {2, 9}])
    t._hand = Mock(side_effect=lambda _im: next(hand_seq, {2, 9}))
    dep = Mock()
    scan_seq = iter([
        BoardScan((), {}, {(4, 0): 0.77, (4, 1): 0.78, (4, 2): 0.99}),
        BoardScan((), {}, {(4, 1): 0.55, (4, 2): 0.99}),
        BoardScan((), {}, {(4, 1): 0.54, (4, 2): 0.99}),
    ])
    dep._grid_frame = Mock(side_effect=lambda _im: next(scan_seq, BoardScan((), {}, {(4, 1): 0.54, (4, 2): 0.99})))
    t._deployment = Mock(return_value=dep)
    o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=1))
    o._check_auto_input = Mock()
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading(None, "terrain_platform", 0.0, panel_opened=False)
    )

    piece_r12 = {"name": "艾雅法拉", "uid": b.board_uid((4, 1)), "cell": [4, 1], "elite": False, "items": []}
    t._remove(piece_r12, sale=False)
    assert (4, 1) not in o.board_unit_records
    t.actor.recall_from_board.assert_called_once()
    o.inspect_point_via_detail.assert_called_once()

    # 2) 正例：无下方占格的 m03 射击台(5,1) & m06 特殊地形沼泽(4,1) 卖出后原格因地形仍亮，经余额+名额+详情空位确认
    for map_id, cell, rd_empty in (
        ("m03", (5, 1), DetailPanelReading(None, "terrain_platform", 0.0, panel_opened=False)),
        ("m06", (4, 1), DetailPanelReading(None, "operator", 0.0, panel_opened=False)),
    ):
        o.match_map_id = map_id
        b.set_map(map_id)
        o.board_unit_records = {cell: "卡达"}
        o.occupied_board_cells = {cell}
        o.board_unit_meta = {cell: {"name": "卡达", "elite": True, "facing": "down", "equips": []}}
        st.money = 5
        st.remaining_deploy = 0
        t2 = AlphaArkTurn(o, b, object(), device, 1.0, set())
        t2.actor = Mock(w=1280, h=720, history=[])
        t2.st = st
        t2.current = Mock(return_value=frame)
        t2._confirm = Mock()
        t2._hand = Mock(return_value={2})
        dep2 = Mock()
        dep2._grid_frame = Mock(return_value=BoardScan((), {}, {cell: 0.62}))
        t2._deployment = Mock(return_value=dep2)
        o.vision.read_money = Mock(return_value=6)
        o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=1))
        o.inspect_point_via_detail = Mock(return_value=rd_empty)

        piece_sp = {"name": "卡达", "uid": b.board_uid(cell), "cell": list(cell), "elite": True, "items": []}
        t2._remove(piece_sp, sale=True)
        assert cell not in o.board_unit_records
        t2.actor.sell_board_unit.assert_called_once()
        o.inspect_point_via_detail.assert_called_once()


def test_remove_board_rejects_unexplained_lit_real_unit_bad_rem_and_unrelated_changes(demo):
    """严格守住全部反例：真实占格、未知弹窗、无关格增删、上方真干员消失、名额不可靠、普通无遮挡地面格、帧间闪动均必须拒绝且不重放。"""
    import numpy as np
    from agent.vision import BoardScan

    o, b, _, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o.match_map_id = "m03"
    b.set_map("m03")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    o._check_auto_input = Mock()

    def _run_case(
        *,
        src=(4, 1),
        board_records=None,
        before_scores=None,
        after_scans=None,
        sale=True,
        money_after=13,
        rem_before=0,
        rem_after=1,
        detail_rd=None,
    ):
        o.board_unit_records = dict(board_records or {src: "艾雅法拉", (src[0], src[1] + 1): "卡涅利安"})
        o.occupied_board_cells = set(o.board_unit_records)
        o.board_unit_meta = {
            c: {"name": nm, "elite": False, "facing": "right", "equips": []}
            for c, nm in o.board_unit_records.items()
        }
        st.money = 12
        st.remaining_deploy = rem_before
        t = AlphaArkTurn(o, b, object(), device, 1.0, set())
        t.actor = Mock(w=1280, h=720, history=[])
        t.st = st
        t.current = Mock(return_value=frame)
        t._confirm = Mock()
        if sale:
            t._hand = Mock(return_value={2})
        else:
            hs = iter([{2}, {2, 9}, {2, 9}, {2, 9}, {2, 9}, {2, 9}, {2, 9}])
            t._hand = Mock(side_effect=lambda _im: next(hs, {2, 9}))
        dep = Mock()
        scans = [BoardScan((), {}, dict(before_scores))] + [BoardScan((), {}, dict(s)) for s in after_scans]
        scan_it = iter(scans)
        dep._grid_frame = Mock(side_effect=lambda _im: next(scan_it, scans[-1]))
        t._deployment = Mock(return_value=dep)
        o.vision.read_money = Mock(return_value=money_after)
        o.vision.read_state = Mock(return_value=SimpleNamespace(remaining_deploy=rem_after))
        o.inspect_point_via_detail = Mock(
            return_value=detail_rd or DetailPanelReading(None, "terrain_platform", 0.0, panel_opened=False)
        )
        piece = {"name": o.board_unit_records[src], "uid": b.board_uid(src), "cell": list(src), "elite": False, "items": []}
        with pytest.raises(AlphaArkError, match="离场结果无法确认"):
            t._remove(piece, sale=sale)
        # 绝不重放拖动且不删除原格账本
        assert src in o.board_unit_records
        if sale:
            t.actor.sell_board_unit.assert_called_once()
        else:
            t.actor.recall_from_board.assert_called_once()
        return o.inspect_point_via_detail.call_count

    # 反例 1：上方 (4,0) 实际站着真干员却消失 -> 不属于 allow_vanish，绝不放行
    assert _run_case(
        src=(4, 1),
        board_records={(4, 0): "纯烬艾雅法拉", (4, 1): "艾雅法拉", (4, 2): "卡涅利安"},
        before_scores={(4, 0): 0.9, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
    ) == 0

    # 反例 2：无关格 (2,2) 消失 -> 绝不放行
    assert _run_case(
        src=(4, 1),
        board_records={(2, 2): "陨星", (4, 1): "艾雅法拉", (4, 2): "卡涅利安"},
        before_scores={(2, 2): 0.9, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
    ) == 0

    # 反例 3：无关陌生格 (0,2) 新增亮起 -> 绝不放行
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(0, 2): 0.7, (4, 1): 0.6, (4, 2): 0.95}],
    ) == 0

    # 反例 4：剩余部署名额读数不可靠（None 或未 +1）-> 绝不弱化名额约束
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 0): 0.75, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
        rem_after=None,
    ) == 0
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 0): 0.75, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
        rem_after=0,
    ) == 0

    # 反例 5：卖出余额未增长 -> 绝不放行
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 0): 0.75, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
        money_after=12,
    ) == 0

    # 反例 6：普通无遮挡地面格 (4,2)（下方 (4,3) 无人且非特殊/高台地形）仍亮 -> 绝不放宽普通地面格
    assert _run_case(
        src=(4, 2),
        board_records={(4, 2): "玛恩纳"},
        before_scores={(4, 2): 0.95},
        after_scans=[{(4, 2): 0.80}],
    ) == 0

    # 反例 7：帧间 visible 来回闪动从未连续两帧一致 -> 绝不仓促通过
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 0): 0.75, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[
            {(4, 0): 0.75, (4, 1): 0.6, (4, 2): 0.95},
            {(4, 1): 0.6, (4, 2): 0.95},
            {(4, 0): 0.75, (4, 1): 0.6, (4, 2): 0.95},
            {(4, 1): 0.6, (4, 2): 0.95},
            {(4, 0): 0.75, (4, 1): 0.6, (4, 2): 0.95},
            {(4, 1): 0.6, (4, 2): 0.95},
        ],
    ) == 0

    # 反例 8：详情空位核对看到真实占格或未知弹窗(panel_opened=True, name=None) -> 必须拦截
    assert _run_case(
        src=(4, 1),
        before_scores={(4, 0): 0.75, (4, 1): 0.8, (4, 2): 0.95},
        after_scans=[{(4, 1): 0.6, (4, 2): 0.95}],
        detail_rd=DetailPanelReading(None, "operator", 0.0, panel_opened=True),
    ) == 1


def test_current_allow_promo_handles_jixing_sale_promo_and_guards_invalid_states(demo):
    """卖出吉星触发免费三选一时，AlphaArkTurn.current(allow_promo=True) 须先校验同回合晋升态并绕过 same_rest 拒绝，同时拦住错回合/战斗/就绪。"""
    import numpy as np
    from agent.vision import BoardScan
    from test_live_guards import screen

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[4, 4] = (20, 30, 40)
    device.image = frame
    cur_st = screen(round_num=6, is_rest_phase=True, is_ready=False, is_battle=False,
                    in_promo_pick=False, shop_expanded=True, money=10, remaining_deploy=2)

    def strict_same_rest(check):
        return bool(
            check.is_rest_phase
            and not check.is_ready
            and not check.in_promo_pick
            and "不足" not in check.raw_ready
            and not check.is_battle
        )

    t = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t.actor = Mock(w=1280, h=720, dry_run=False, _sleep=Mock())
    t.st, t.locked, t.same_rest = cur_st, set(), strict_same_rest
    t.check = Mock()
    o.vision.has_detail_panel = Mock(return_value=False)

    promo_ok = screen(round_num=6, is_rest_phase=True, is_ready=False, is_battle=False,
                      in_promo_pick=True, shop_expanded=False, raw_ready="准备就绪")
    o.vision.read_state = Mock(return_value=promo_ok)
    got = t.current(wait_expand=True, allow_promo=True)
    assert got is frame
    assert t._last_current_promo is True

    # allow_promo=False 遇到晋升页仍须拒绝
    with pytest.raises(AlphaArkError, match="发生变化"):
        t.current(wait_expand=True, allow_promo=False)

    # 非法晋升态（错回合 / 已就绪 / 战斗中 / 部署不足 / 非休整）全部拒绝
    for bad_st in (
        screen(round_num=7, is_rest_phase=True, in_promo_pick=True),
        screen(round_num=6, is_rest_phase=True, is_ready=True, in_promo_pick=True),
        screen(round_num=6, is_rest_phase=True, is_battle=True, in_promo_pick=True),
        screen(round_num=6, is_rest_phase=True, raw_ready="部署位不足", in_promo_pick=True),
        screen(round_num=6, is_rest_phase=False, in_promo_pick=True),
    ):
        o.vision.read_state = Mock(return_value=bad_st)
        with pytest.raises(AlphaArkError, match="发生变化"):
            t.current(wait_expand=True, allow_promo=True)

    # 端到端 _remove 卖出吉星后连读两帧晋升页：正常记账离场且不抛异常
    src = (2, 1)
    o.match_map_id = "m10"
    o.board_unit_records = {src: "吉星"}
    o.occupied_board_cells = {src}
    o.board_unit_meta = {src: {"name": "吉星", "elite": False, "equips": [], "equip_items": []}}
    b.record = Mock()
    t._confirm = Mock(return_value=DetailPanelReading("吉星", "operator", 0.99, elite=0, panel_opened=True))
    t._hand = Mock(return_value=set())
    dep = Mock(_grid_frame=Mock(return_value=BoardScan((), {}, {src: 0.9})))
    t._deployment = Mock(return_value=dep)
    o.vision.read_state = Mock(side_effect=[cur_st, promo_ok, promo_ok])
    piece = {"name": "吉星", "uid": b.board_uid(src), "cell": list(src), "elite": False, "items": []}
    t._remove(piece, sale=True)
    assert src not in o.board_unit_records
    b.record.assert_called_once_with("sell", uid=piece["uid"], dest=None)


def test_alphaark_full_equip_syncs_to_owner_across_turns_and_migrates_on_reposition(demo):
    """AlphaArk 触发满装替换关窗后须同步 owner._confirmed_full_equip_cells，跨回合生效且换位时随干员迁移。"""
    import numpy as np
    from agent.alphaark_live import _EQUIP_REJECTED
    from agent.alphaark_policy import Choice, Seat

    o, b, _, st, device = demo
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[5, 5] = (15, 25, 35)
    device.image = frame
    b.gear = b.gear | frozenset({"变形同构体", "维式重锤", "盟约之币"})
    o._write_manual_control({**o.read_manual_control(), "auto_equip": True})

    src = (2, 1)
    dest = (5, 1)
    o.board_unit_records = {src: "隐德来希"}
    o.occupied_board_cells = {src}
    o.board_unit_meta = {src: {"name": "隐德来希", "elite": False, "facing": "right", "equips": [], "equip_items": []}}
    o._confirmed_full_equip_cells.clear()
    o._inspected_equip_cache = {
        0: DetailPanelReading("变形同构体", "equipment", 0.95, panel_opened=True),
        1: DetailPanelReading("盟约之币", "equipment", 0.95, panel_opened=True),
    }
    o._last_detected_equip_occ = [0, 1]

    t1 = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t1.actor = Mock(w=1280, h=720, dry_run=False)
    t1.st, t1.locked, t1.same_rest = st, set(), lambda s: True
    t1.check = Mock()
    t1.current = Mock(return_value=frame)
    t1._bag = Mock(return_value={0, 1})
    t1._confirm = Mock(return_value=DetailPanelReading("隐德来希", "operator", 0.96, elite=0, panel_opened=True))

    def fake_drag(*_a, **_kw):
        o._last_equip_replace_dismissed = True
        o._last_equip_drag_occluded_after = False
        return frame, [0, 1]

    o._checked_equip_drag = Mock(side_effect=fake_drag)
    o._inspect_equip_slot_via_detail = Mock(
        return_value=DetailPanelReading("变形同构体", "equipment", 0.95, panel_opened=True)
    )

    uid_src = b.board_uid(src)
    tgt = {"name": "隐德来希", "uid": uid_src, "cell": list(src), "elite": False, "items": []}
    eq_perm = {"slot": 0, "name": "变形同构体", "elite": False}
    assert t1._equip(eq_perm, tgt) is _EQUIP_REJECTED
    assert uid_src in t1._full_equip_targets
    assert src in o._confirmed_full_equip_cells

    # 模拟进入下一回合的新 AlphaArkTurn（_full_equip_targets 为空），step() 仍须从 owner._confirmed_full_equip_cells 合并屏蔽永久装备
    t2 = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t2.check = Mock()
    t2._snapshot = Mock()
    seat = Seat(state={
        "round": 13, "board": [], "bench": [], "bag": [], "tiles": [[2, 1, False], [5, 1, False]],
        "unknown_bench": [], "unknown_bag": [], "promo": False, "free": 0,
    })
    seat.add("board", {"name": "隐德来希", "uid": uid_src, "cell": list(src), "dir": "right", "elite": False, "items": []})
    seat.add("bag", {"name": "变形同构体", "slot": 0, "uid": 300, "elite": False})
    seat.add("bag", {"name": "盟约之币", "slot": 1, "uid": 301, "elite": False})
    b.observe = Mock(return_value=seat)
    captured = {}

    def fake_decide(_seat, _st, **kw):
        captured["rejected"] = set(kw.get("rejected_equips") or ())
        b.last_decision = {"reason": "test", "rank": 1, "logit": 1.0}
        return Choice("end", "结束", {})

    b.decide = Mock(side_effect=fake_decide)
    t2._reposition = Mock()
    t2.step(Mock(w=1280, h=720, dry_run=False, history=[]), st, frame, set(), set(), "m11", lambda s: True)
    assert (0, uid_src) in captured["rejected"]
    assert (1, uid_src) not in captured["rejected"]

    # _reposition 将满装干员从 (2,1) 换位至 (5,1) 后，owner._confirmed_full_equip_cells 与 _full_equip_targets 同步迁移
    t3 = AlphaArkTurn(o, b, object(), device, 1.0, [])
    t3.actor = Mock(w=1280, h=720, dry_run=False)
    t3.st, t3.locked, t3.same_rest = st, set(), lambda s: True
    t3.check = Mock()
    t3._snapshot = Mock()
    t3._full_equip_targets.add(uid_src)
    b.layout = Mock(return_value={
        "source": "model", "scored": 1,
        "plan": [{"uid": uid_src, "cell": list(dest), "dir": "left"}],
    })
    dep = Mock(place=Mock(return_value=(dest, None, None)), move_blocked="", visual_blocks=Mock(return_value=set()))
    t3._deployment = Mock(return_value=dep)
    t3._reposition(seat)

    uid_dest = b.board_uid(dest)
    assert src not in o._confirmed_full_equip_cells
    assert dest in o._confirmed_full_equip_cells
    assert uid_src not in t3._full_equip_targets
    assert uid_dest in t3._full_equip_targets


def test_board_verify_high_risk_skips_clean_and_verifies_risky_cells(demo):
    """high_risk 模式跳过干净确认格，保留 full 全量行为，并对高危/传播格精准回核。"""
    import numpy as np
    from agent.alphaark_policy import Seat

    o, b, _r, _st0, device = demo
    st = screen(round_num=6, money=10, remaining_deploy=2)
    fake_brain = SimpleNamespace(
        env=SimpleNamespace(deploy_cap=4),
        board_uid=b.board_uid,
        record=b.record,
        gear=b.gear,
        layout=None,
    )
    b_orig = b
    b = fake_brain

    def _make_turn():
        t = AlphaArkTurn(o, b, object(), device, 1.0, [])
        t.actor = Mock(w=1280, h=720, dry_run=False)
        t.st, t.locked, t.same_rest = st, set(), lambda s: True
        t.check = Mock()
        t._snapshot = Mock()
        return t

    # 1) 干净的 _field / _reposition / _remove 全部标 high_risk=False
    o._write_manual_control({
        **o.DEFAULT_MANUAL_CONTROL,
        "click_inspect_uncertain": True,
        "board_verify_mode": "high_risk",
    })
    o.board_unit_records = {(1, 1): "卡达", (2, 1): "灰喉"}
    o.occupied_board_cells = {(1, 1), (2, 1)}
    o.board_unit_meta = {
        (1, 1): {"name": "卡达", "elite": False, "facing": "right", "equips": [], "equip_items": []},
        (2, 1): {"name": "灰喉", "elite": False, "facing": "right", "equips": [], "equip_items": []},
    }
    o.live_bench_slots = [(0, "异客")]
    o.live_bench_meta = {0: {"name": "异客", "elite": False, "source": "buy", "inspect_status": "confirmed"}}
    o.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("异客", "operator", 0.99, panel_opened=True, elite=0)
    )
    t = _make_turn()
    clean_dep = SimpleNamespace(
        place=Mock(side_effect=lambda slot, nm, dest, face, **kw: (dest, [], None)),
        last_place_risk_reasons=(),
        last_place_extra_risk_cells=(),
        move_blocked="",
        visual_blocks=Mock(return_value=set()),
    )
    t._deployment = Mock(return_value=clean_dep)
    t._field({"slot": 0, "name": "异客", "uid": 1001, "elite": False, "items": []}, {"cell": [3, 1], "dir": "right"})
    # 模拟干净换位 (1,1) -> (4,1)
    seat = Seat(state={
        "round": 6, "board": [], "bench": [], "bag": [], "tiles": [[1, 1, False], [4, 1, False]],
        "unknown_bench": [], "unknown_bag": [], "promo": False, "free": 0,
    })
    uid_k = b.board_uid((1, 1))
    seat.add("board", {"name": "卡达", "uid": uid_k, "cell": [1, 1], "dir": "right", "elite": False, "items": []})
    b.layout = Mock(return_value={"source": "model", "scored": 1, "plan": [{"uid": uid_k, "cell": [4, 1], "dir": "left"}]})
    t._reposition(seat)
    # 模拟干净离场 (2,1)
    t._vacate((2, 1), high_risk=False, risk_reason="")

    assert len(o._pending_board_verify) == 4
    assert all(not info["high_risk"] for info in o._pending_board_verify.values())
    # 人口一致：deploy_cap=4, remaining=1 -> hud=3, ledger=3 ((3,1),(4,1) + 若再加1)
    o.board_unit_records[(0, 1)] = "夏栎"
    o.occupied_board_cells.add((0, 1))
    res = o._verify_operated_board_cells(
        object(), device, t.actor, np.zeros((720, 1280, 3), dtype=np.uint8),
        shop_expanded=True, round_num=6, brain=b, remaining_deploy=1,
    )
    assert res["checked"] == 0
    assert o.inspect_point_via_detail.call_count == 0
    assert o._pending_board_verify == {}
    assert o._last_board_verify_summary["skipped_clean"] == 4
    assert o._last_board_verify_summary["mode"] == "high_risk"

    # 2) full 模式维持原有全量回核行为
    o._write_manual_control({
        **o.DEFAULT_MANUAL_CONTROL,
        "click_inspect_uncertain": True,
        "board_verify_mode": "full",
    })
    o._mark_board_cell_operated((3, 1), "异客", op_kind="alphaark", round_num=6, high_risk=False)
    o.inspect_point_via_detail.reset_mock()
    res_full = o._verify_operated_board_cells(
        object(), device, t.actor, np.zeros((720, 1280, 3), dtype=np.uint8),
        shop_expanded=True, round_num=6, brain=b, remaining_deploy=1,
    )
    assert res_full["checked"] == 1
    assert o.inspect_point_via_detail.call_count == 1

    # 3) high_risk 模式下：无害消耗品不标高危；简易通讯机单格标记且换位单向迁移（旧格/中转格不留红）；
    #    tall_move 仅波及上方格 (4,0) 在后续无 detail_verified 落子时标红，且不连锁传染。
    o._write_manual_control({
        **o.DEFAULT_MANUAL_CONTROL,
        "click_inspect_uncertain": True,
        "board_verify_mode": "high_risk",
    })
    o._pending_board_verify.clear()
    o._turn_risk_cells.clear()
    o.board_unit_records = {(5, 0): "镜匠", (3, 2): "云迹", (2, 1): "卡达"}
    o.occupied_board_cells = {(5, 0), (3, 2), (2, 1)}
    o.board_unit_meta = {
        (5, 0): {"name": "镜匠", "elite": False, "facing": "right", "equips": [], "equip_items": []},
        (3, 2): {"name": "云迹", "elite": False, "facing": "right", "equips": [], "equip_items": []},
        (2, 1): {"name": "卡达", "elite": False, "facing": "right", "equips": [], "equip_items": []},
    }
    o._inspected_equip_cache[0] = DetailPanelReading("简易通讯机", "equipment", 0.99, panel_opened=True)
    o._equip_inspect_status[0] = "confirmed"
    o._inspected_equip_cache[1] = DetailPanelReading("盟约之币", "equipment", 0.99, panel_opened=True)
    o._equip_inspect_status[1] = "confirmed"
    o._last_detected_equip_occ = [0, 1]
    o._checked_equip_drag = Mock(return_value=(np.zeros((720, 1280, 3), dtype=np.uint8), []))
    t2 = _make_turn()
    t2._confirm = Mock(return_value=DetailPanelReading("镜匠", "operator", 0.99, panel_opened=True, elite=0))
    t2.current = Mock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8))
    t2._bag = Mock(return_value={0, 1})
    uid_m = b.board_uid((5, 0))
    uid_k2 = b.board_uid((2, 1))
    # 3a) 无害消耗品「盟约之币」不应标高危
    t2._equip({"slot": 1, "name": "盟约之币", "elite": False},
              {"name": "卡达", "uid": uid_k2, "cell": [2, 1], "elite": False, "items": []})
    assert (2, 1) not in o._pending_board_verify
    assert (2, 1) not in o._turn_risk_cells
    # 3b) 「简易通讯机」（TARGET_ITEMS）仅标 (5,0) 单格高危，不写入 _turn_risk_cells
    t2._equip({"slot": 0, "name": "简易通讯机", "elite": False},
              {"name": "镜匠", "uid": uid_m, "cell": [5, 0], "elite": False, "items": []})
    assert (5, 0) not in o._turn_risk_cells
    assert o._pending_board_verify[(5, 0)]["high_risk"] is True
    assert o._pending_board_verify[(5, 0)]["risk_reason"] == "consumable:简易通讯机"

    # 3c) 镜匠从 (5,0) 换位至 (4,0)（无 detail_verified）：风险单向迁移至 (4,0)，旧格 (5,0) 清空变干净不留红
    seat2 = Seat(state={
        "round": 6, "board": [], "bench": [], "bag": [],
        "tiles": [[5, 0, False], [4, 0, False], [3, 2, False], [2, 2, False], [4, 1, False], [1, 1, False]],
        "unknown_bench": [], "unknown_bag": [], "promo": False, "free": 0,
    })
    seat2.add("board", {"name": "镜匠", "uid": uid_m, "cell": [5, 0], "dir": "right", "elite": False, "items": []})
    b.layout = Mock(return_value={"source": "model", "scored": 1, "plan": [{"uid": uid_m, "cell": [4, 0], "dir": "left"}]})
    t2._deployment = Mock(return_value=SimpleNamespace(
        place=Mock(return_value=((4, 0), [], None)),
        last_place_risk_reasons=(),
        last_place_extra_risk_cells=(),
        last_place_detail_verified=False,
        move_blocked="",
        visual_blocks=Mock(return_value=set()),
    ))
    t2._reposition(seat2)
    assert o._pending_board_verify[(5, 0)]["high_risk"] is False
    assert o._pending_board_verify[(4, 0)]["high_risk"] is True
    assert "consumable:简易通讯机" in o._pending_board_verify[(4, 0)]["risk_reason"]

    # 3d) 模拟 (4,1) 发生 tall_move（当场 detail_verified=True，无风险原因但记入上方格 (4,0)）；
    #     若 (3,2)->(2,2) 干净换位，不传染；再若 (2,2) 无详情核验落入立绘延伸格 (1,1)，仅标 (1,1)
    o._turn_risk_cells.add((1, 1))
    uid_c = b.board_uid((3, 2))
    seat3 = Seat(state={
        "round": 6, "board": [], "bench": [], "bag": [],
        "tiles": [[3, 2, False], [2, 2, False], [1, 1, False], [1, 2, False]],
        "unknown_bench": [], "unknown_bag": [], "promo": False, "free": 0,
    })
    seat3.add("board", {"name": "云迹", "uid": uid_c, "cell": [3, 2], "dir": "right", "elite": False, "items": []})
    # 先演练 detail_verified=True 的 tall_move 落到 (1,2)（带 extra (1,1)），本身不标红
    o.live_bench_slots = [(1, "夏栎")]
    o.live_bench_meta = {1: {"name": "夏栎", "elite": False, "source": "buy", "inspect_status": "confirmed"}}
    t2._deployment = Mock(return_value=SimpleNamespace(
        place=Mock(return_value=((1, 2), [], None)),
        last_place_risk_reasons=(),
        last_place_extra_risk_cells=((1, 1),),
        last_place_detail_verified=True,
        move_blocked="",
        visual_blocks=Mock(return_value=set()),
    ))
    t2._field({"slot": 1, "name": "夏栎", "uid": 1002, "elite": False, "items": []}, {"cell": [1, 2], "dir": "right"})
    assert o._pending_board_verify[(1, 2)]["high_risk"] is False
    # 云迹干净换位 (3,2)->(2,2)：两格均不标高危
    b.layout = Mock(return_value={"source": "model", "scored": 1, "plan": [{"uid": uid_c, "cell": [2, 2], "dir": "left"}]})
    t2._deployment = Mock(return_value=SimpleNamespace(
        place=Mock(return_value=((2, 2), [], None)),
        last_place_risk_reasons=(),
        last_place_extra_risk_cells=(),
        last_place_detail_verified=False,
        move_blocked="",
        visual_blocks=Mock(return_value=set()),
    ))
    t2._reposition(seat3)
    assert o._pending_board_verify[(3, 2)]["high_risk"] is False
    assert o._pending_board_verify[(2, 2)]["high_risk"] is False
    # 再有一名干员无 detail_verified 落入立绘延伸上方格 (1,1) -> 仅 (1,1) 标 tall_overlap_land
    o.live_bench_slots = [(2, "灰喉")]
    o.live_bench_meta = {2: {"name": "灰喉", "elite": False, "source": "buy", "inspect_status": "confirmed"}}
    t2._deployment = Mock(return_value=SimpleNamespace(
        place=Mock(return_value=((1, 1), [], None)),
        last_place_risk_reasons=(),
        last_place_extra_risk_cells=(),
        last_place_detail_verified=False,
        move_blocked="",
        visual_blocks=Mock(return_value=set()),
    ))
    t2._field({"slot": 2, "name": "灰喉", "uid": 1003, "elite": False, "items": []}, {"cell": [1, 1], "dir": "right"})
    assert o._pending_board_verify[(1, 1)]["high_risk"] is True
    assert "tall_overlap_land" in o._pending_board_verify[(1, 1)]["risk_reason"]
    assert (1, 1) not in o._turn_risk_cells

    # 3e) 已当场核验的 vacate（含 need_below_verify）不留红
    t2._vacate((2, 1), high_risk=False, risk_reason="")

    # 核对：干净的 (5,0),(3,2),(2,2),(1,2),(2,1) 全部跳过，仅核对真正高危的 (4,0),(1,1)
    inspected_pts = []

    def _fake_inspect(_ctx, _ctrl, _actor, pt, **kw):
        inspected_pts.append(kw.get("label", ""))
        return DetailPanelReading(None, None, 0.0, panel_opened=False)

    o.inspect_point_via_detail = Mock(side_effect=_fake_inspect)
    b.env.deploy_cap = 6
    o._verify_operated_board_cells(
        object(), device, t2.actor, np.zeros((720, 1280, 3), dtype=np.uint8),
        shop_expanded=True, round_num=6, brain=b, remaining_deploy=2,
    )
    joined = "|".join(inspected_pts)
    assert "(4,0)" in joined and "(1,1)" in joined
    for clean_lbl in ("(5,0)", "(3,2)", "(2,2)", "(1,2)", "(2,1)"):
        assert clean_lbl not in joined


def test_board_verify_high_risk_escalates_on_population_mismatch(demo):
    """high_risk 模式下若 HUD 在场人数与账本不符，自动升级全盘回核。"""
    import numpy as np

    o, b, _r, _st0, device = demo
    o._write_manual_control({
        **o.DEFAULT_MANUAL_CONTROL,
        "click_inspect_uncertain": True,
        "board_verify_mode": "high_risk",
    })
    b = SimpleNamespace(env=SimpleNamespace(deploy_cap=4))
    o.board_unit_records = {(1, 1): "卡达", (2, 1): "灰喉"}
    o.occupied_board_cells = {(1, 1), (2, 1)}
    o._mark_board_cell_operated((1, 1), "卡达", op_kind="alphaark", round_num=6, high_risk=False)
    labels = []
    o.inspect_point_via_detail = Mock(
        side_effect=lambda _ctx, _ctrl, _actor, _pt, **kw: (
            labels.append(kw.get("label", ""))
            or DetailPanelReading(None, None, 0.0, panel_opened=False)
        )
    )
    # deploy_cap=4, remaining_deploy=1 -> HUD 在场 3 人 != 账本 2 人
    o._verify_operated_board_cells(
        object(), device, Mock(w=1280, h=720, dry_run=False), np.zeros((720, 1280, 3), dtype=np.uint8),
        shop_expanded=True, round_num=6, brain=b, remaining_deploy=1,
    )
    joined = "|".join(labels)
    assert "(1,1)" in joined and "(2,1)" in joined


def test_unsupported_equipped_item_raises_version_error_and_distinguishes_ocr_garble(demo):
    """已穿戴装备为 #数字 占位或新版目录装备时抛 AlphaArkUnsupportedEntryError；普通 OCR 乱码仍抛普通 AlphaArkError。"""
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError, UNSUPPORTED_VERSION_REASON_CODE

    o, b, r, st, _ = demo
    r.calls.clear()

    # 1) 协议表外占位装备 #999
    o.board_unit_meta[(3, 3)] = {"name": "拜松", "elite": False, "equips": ["#999"]}
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_info:
        b.observe(o, st)
    exc = exc_info.value
    assert isinstance(exc, AlphaArkError)
    assert exc.reason_code == UNSUPPORTED_VERSION_REASON_CODE
    assert exc.entry_kind == "equipment"
    assert exc.entries == ("#999",)
    assert "拜松" in str(exc) and "#999" in str(exc) and UNSUPPORTED_VERSION_REASON_CODE in str(exc)
    assert b.last_decision["reason_code"] == UNSUPPORTED_VERSION_REASON_CODE
    assert b.last_decision["entry_kind"] == "equipment"
    assert b.last_decision["unsupported_entries"] == ["#999"]
    assert not any(op == "rank" for op, _ in r.calls)

    # 2) env.catalog.equipments 已收录的新版本装备，但 AlphaArk 词表 self.gear 未收录
    o.board_unit_meta[(3, 3)] = {"name": "拜松", "elite": False, "equips": []}
    cat_copy = copy.copy(b.env.catalog)
    cat_copy.equipments = dict(b.env.catalog.equipments)
    sample_eq = next(iter(cat_copy.equipments.values()))
    cat_copy.equipments["星穹推进器"] = sample_eq
    b.env.catalog = cat_copy
    o.live_bench_meta[9] = {"name": "慕斯", "elite": False, "equip_items": [{"name": "星穹推进器", "elite": True}]}
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_info2:
        b.observe(o, st)
    exc2 = exc_info2.value
    assert isinstance(exc2, AlphaArkError)
    assert exc2.reason_code == UNSUPPORTED_VERSION_REASON_CODE
    assert exc2.entry_kind == "equipment"
    assert exc2.entries == ("星穹推进器",)
    assert "慕斯" in str(exc2) and "星穹推进器" in str(exc2)
    assert b.last_decision["unsupported_entries"] == ["星穹推进器"]

    # 3) 普通 OCR 乱码仍保持普通 AlphaArkError（非版本表外异常，便于走常规复核）
    o.live_bench_meta[9] = {"name": "慕斯", "elite": False, "equips": ["乱码装备XYZ"]}
    with pytest.raises(AlphaArkError, match="无法映射") as exc_info3:
        b.observe(o, st)
    assert not isinstance(exc_info3.value, AlphaArkUnsupportedEntryError)


def test_unsupported_roster_and_shop_entries_annotate_notes_and_block_all_unknown_shop(demo):
    """部分表外新卡在 seat.notes 清晰标注版本差异；全部未售商店/晋升卡均为表外新卡时抛 AlphaArkUnsupportedEntryError。"""
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError, UNSUPPORTED_VERSION_REASON_CODE

    o, b, r, st, _ = demo
    cat_copy = copy.copy(b.env.catalog)
    cat_copy.operators = dict(b.env.catalog.operators)
    cat_copy.equipments = dict(b.env.catalog.equipments)
    cat_copy.operators["新版本干员阿尔法"] = next(iter(cat_copy.operators.values()))
    cat_copy.equipments["新版本装备贝塔"] = next(iter(cat_copy.equipments.values()))
    b.env.catalog = cat_copy

    # 1) 场上/整备/装备袋/商店混合表外条目：保留占位并在 seat.notes 明确区分版本未收录与普通 OCR 待核对
    o.board_unit_records[(5, 2)] = "#512"
    o.occupied_board_cells.add((5, 2))
    o.live_bench_slots = [(8, "新版本干员阿尔法"), (9, "慕斯")]
    o._last_detected_bench_occ = [8, 9]
    o._last_detected_equip_occ = [0]
    o._inspected_equip_cache[0] = DetailPanelReading("#888", "equipment", confidence=1.0)
    o._equip_inspect_status[0] = "confirmed"
    st.shop_cards[4] = ShopSlotReading(4, "#777", "operator")
    b.sync_live_state(st)
    seat = b.observe(o, st)
    joined_notes = " | ".join(seat.notes)
    assert "#512" in joined_notes and "新版本表外占位干员" in joined_notes
    assert "新版本干员阿尔法" in joined_notes and "新版本干员" in joined_notes
    assert "#888" in joined_notes and "新版本表外占位装备" in joined_notes
    assert "#777" in joined_notes and "模型词表未收录" in joined_notes
    assert (5, 2) in seat.unknown_board
    assert 8 in seat.state["unknown_bench"]
    assert 0 in seat.state["unknown_bag"]
    assert 4 not in seat.slots.values()

    # 2) 普通商店所有未售卡均为新版本表外条目 -> 抛出 AlphaArkUnsupportedEntryError 且不伪造决策
    r.calls.clear()
    st.shop_cards = {
        2: ShopSlotReading(2, "新版本装备贝塔", "equipment"),
        3: ShopSlotReading(3, "#701", "operator"),
        5: ShopSlotReading(5, "新版本干员阿尔法", "operator"),
    }
    b.sync_live_state(st)
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_shop:
        b.observe(o, st)
    assert isinstance(exc_shop.value, AlphaArkError)
    assert exc_shop.value.reason_code == UNSUPPORTED_VERSION_REASON_CODE
    assert exc_shop.value.entry_kind == "shop"
    assert set(exc_shop.value.entries) == {"新版本装备贝塔", "#701", "新版本干员阿尔法"}
    assert "新版本装备贝塔" in str(exc_shop.value) and "#701" in str(exc_shop.value)
    assert UNSUPPORTED_VERSION_REASON_CODE in str(exc_shop.value)
    assert not any(op == "rank" for op, _ in r.calls)

    # 3) 晋升三选一全部为新版本表外条目 -> 抛出 AlphaArkUnsupportedEntryError
    st_promo = screen(
        in_promo_pick=True,
        shop_cards={
            2: ShopSlotReading(2, "#702", "operator"),
            3: ShopSlotReading(3, "新版本干员阿尔法", "operator"),
        },
    )
    b.sync_live_state(st_promo)
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_promo:
        b.observe(o, st_promo)
    assert exc_promo.value.entry_kind == "shop"
    assert set(exc_promo.value.entries) == {"#702", "新版本干员阿尔法"}
    assert b.last_decision["unsupported_detail"]["promo"] is True


def test_unsupported_reward_card_raises_version_error_without_heuristic_override(demo):
    """新版本未知悬赏/战术卡未在 choices/items 命中时抛出带列号与原文本的 AlphaArkUnsupportedEntryError，严禁套用启发式覆盖。"""
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError, UNSUPPORTED_VERSION_REASON_CODE

    _, b, runner, _, _ = demo
    runner.request = Mock(side_effect=AssertionError("绝不应在未收录奖励卡上伪造或触发模型推理"))

    bounty_opts = [
        RewardOptionReading(
            col_idx=0,
            label="悬赏·星穹裁决IV",
            tap_point=(320, 400),
            score=9999.0,
            raw_text="悬赏·星穹裁决IV 为自身接下来两场作战添加1只新首领，将其击倒获得6资金",
        ),
        RewardOptionReading(
            col_idx=1,
            label="悬赏·损伤II",
            tap_point=(640, 400),
            score=10.0,
            raw_text="悬赏·损伤II 为自身接下来两场作战添加1只控潮术师，将其击倒获得2资金",
        ),
    ]
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_bounty:
        b.pick_reward(SimpleNamespace(kind="bounty", options=bounty_opts))
    eb = exc_bounty.value
    assert isinstance(eb, AlphaArkError)
    assert eb.reason_code == UNSUPPORTED_VERSION_REASON_CODE
    assert eb.entry_kind == "reward"
    assert eb.entries == ("悬赏·星穹裁决IV",)
    assert "奖励第 1 列" in str(eb) and "悬赏·星穹裁决IV" in str(eb) and UNSUPPORTED_VERSION_REASON_CODE in str(eb)
    assert b.last_decision["reason_code"] == UNSUPPORTED_VERSION_REASON_CODE
    assert b.last_decision["entry_kind"] == "reward"
    runner.request.assert_not_called()

    tactic_opts = [
        RewardOptionReading(col_idx=0, label="盟约之币", tap_point=(320, 400), score=10.0, raw_text="盟约之币"),
        RewardOptionReading(
            col_idx=1,
            label="战术·超频协议",
            tap_point=(640, 400),
            score=1e6,
            raw_text="战术·超频协议 全体干员攻速大幅提升",
        ),
    ]
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_tactic:
        b.pick_reward(SimpleNamespace(kind="tactical_reward", options=tactic_opts))
    et = exc_tactic.value
    assert isinstance(et, AlphaArkError)
    assert et.entry_kind == "reward"
    assert et.entries == ("战术·超频协议",)
    assert "奖励第 2 列" in str(et) and "战术·超频协议" in str(et)
    runner.request.assert_not_called()


def test_unsupported_new_map_and_act_prefix_generalization(demo):
    """新版本地图（m13 / act4autochess_m13 / 目录已收录但模型未支持）抛 AlphaArkUnsupportedEntryError；兼容 act\\d+autochess_ 前缀。"""
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError, Seat, UNSUPPORTED_VERSION_REASON_CODE

    o, b, r, st, _ = demo
    r.calls.clear()

    # 1) 符合 m\d+ 或带未来活动前缀 act4autochess_m13 的未知新地图
    for raw_mid in ("m13", "act4autochess_m13"):
        with pytest.raises(AlphaArkUnsupportedEntryError) as exc_map:
            b.observe(o, st, map_id=raw_mid)
        em = exc_map.value
        assert isinstance(em, AlphaArkError)
        assert em.reason_code == UNSUPPORTED_VERSION_REASON_CODE
        assert em.entry_kind == "map"
        assert em.entries == ("m13",)
        assert "m13" in str(em) and UNSUPPORTED_VERSION_REASON_CODE in str(em)
        assert b.last_decision["entry_kind"] == "map"

    # 2) env.catalog.maps 新增了 m14，但 AlphaArk 支持地图集合仍无 m14 -> observe 与 layout 均拦截
    cat_copy = copy.copy(b.env.catalog)
    cat_copy.maps = dict(b.env.catalog.maps)
    cat_copy.maps["m14"] = cat_copy.maps["m10"]
    b.env.catalog = cat_copy
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_m14:
        b.observe(o, st, map_id="m14")
    assert exc_m14.value.entries == ("m14",)

    bad_seat = Seat(state={"map": "act4autochess_m14", "tiles": [[3, 3, False]], "board": []})
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_lay:
        b.layout(bad_seat)
    assert exc_lay.value.entry_kind == "map" and exc_lay.value.entries == ("m14",)
    assert not any(op == "layout" for op, _ in r.calls)

    # 3) 已有地图带未来活动前缀 act4autochess_m10 可平滑归一通过
    seat_ok = b.observe(o, st, map_id="act4autochess_m10")
    assert seat_ok.state["map"] == "m10"

    # 4) 非法乱码地图名仍保持普通 AlphaArkError
    with pytest.raises(AlphaArkError, match="地图与当前版本不匹配") as exc_bad:
        b.observe(o, st, map_id="invalid_stage_xyz")
    assert not isinstance(exc_bad.value, AlphaArkUnsupportedEntryError)


def test_main_pauses_immediately_on_unsupported_entry_without_auto_reconcile(demo, monkeypatch):
    """main.py 捕获 AlphaArkUnsupportedEntryError 时绝不盲目触发自动对账重试，立即安全暂停并展示清晰中文原因。"""
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError, UNSUPPORTED_VERSION_REASON_CODE

    o, b, r, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "click_inspect_uncertain": True})
    o._verify_turn_money = Mock(return_value=5)
    o._recover_missing_roster = Mock(return_value=False)
    monkeypatch.setattr("agent.main.ShopChangeDetector.wait_for_stability", lambda capture, *a, **kw: capture())

    o.board_unit_meta[(3, 3)] = {"name": "拜松", "elite": False, "equips": ["#999"]}
    o._self_heal_alphaark_state = Mock(side_effect=AssertionError("版本未收录条目绝不应触发自动对账重试"))

    probe_err = AlphaArkUnsupportedEntryError("测试表外条目", entry_kind="equipment", entries=("#999",))
    assert not o._can_auto_reconcile_alphaark(probe_err, {"alphaark_auto_reconcile": True}, 0)

    result = o.execute_rest_turn(
        None,
        device,
        dict(brain="onnx", model_path="alphaark", map_id="m10", strategy_id="band_bonus", auto_ready=False),
    )
    o._self_heal_alphaark_state.assert_not_called()
    assert o.read_manual_control()["paused"] is True
    assert "#999" in result["reason"]
    assert "拜松" in result["reason"]
    assert UNSUPPORTED_VERSION_REASON_CODE in result["reason"]


def test_build_ai_memory_snapshot_passes_live_state_to_predict_battle(demo):
    """混合模式单回合 OCR 兜底快照调用 advisor.predict_battle 时应透传 live_state=self 以吃到实时 enemy_effects。"""
    o, b, _r, st, _device = demo
    o._last_live_state = st
    o._perception_mode = "ocr"
    o._last_battle_prediction = None
    captured_kwargs = {}

    class _StubAdvisor:
        def predict_battle(self, env, board_map, **kwargs):
            captured_kwargs.update(kwargs)
            return SimpleNamespace(to_dict=lambda: {"win_prob": 0.75, "expected_hp_loss": 1.0})

        def advise_hand_play(self, *_a, **_kw):
            return SimpleNamespace(to_dict=lambda: {"summary": "stub"})

    o._get_battle_advisor = Mock(return_value=_StubAdvisor())
    snap = o.build_ai_memory_snapshot(phase="混合模式OCR兜底")
    assert captured_kwargs.get("live_state") is o
    assert snap["battle_prediction"]["win_prob"] == 0.75


def test_get_brain_alphaark_variants_propagate_difficulty_mode_to_real_env(tmp_path, monkeypatch):
    """非 mock 构造层回归：_get_brain 透传 difficulty_mode 至 AlphaArkBrain 父类环境与波次目录，且保持默认单人兼容。"""

    class _MinimalRunner:
        def request(self, op, state=None):
            if op == "status":
                return {}
            if op == "catalog":
                return {"operators": [], "items": []}
            raise AssertionError(f"unexpected runner op: {op!r}")

    fake_runner = _MinimalRunner()
    for attr in ("runtime", "stable_runtime", "bloodwolf_runtime", "damaztic_runtime"):
        monkeypatch.setattr(f"agent.alphaark_policy.{attr}", fake_runner)

    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    variants = ("alphaark", "alphaark_stable", "alphaark_bloodwolf")

    for variant in variants:
        coop_brain = ctrl._get_brain("onnx", variant, difficulty_mode="mode_multi_abyss")
        assert isinstance(coop_brain, AlphaArkBrain)
        assert coop_brain.variant == variant
        assert coop_brain.env.difficulty_mode == "mode_multi_abyss"
        assert coop_brain.env.catalog.waves.difficulty_mode == "mode_multi_abyss"
        assert coop_brain.env.strategy_id == "band_bonus"
        coop_r14_hp = coop_brain.env.catalog.waves.forecast_wave(14)[1].total_hp
        assert 6_500_000.0 <= coop_r14_hp <= 7_500_000.0

        solo_brain = ctrl._get_brain("onnx", variant)
        assert isinstance(solo_brain, AlphaArkBrain)
        assert solo_brain is not coop_brain
        assert solo_brain.env.difficulty_mode == "mode_single_20"
        assert solo_brain.env.catalog.waves.difficulty_mode == "mode_single_20"
        assert solo_brain.env.strategy_id == "band_bonus"
        solo_r14_hp = solo_brain.env.catalog.waves.forecast_wave(14)[1].total_hp
        assert 4_400_000.0 <= solo_r14_hp <= 5_100_000.0
        assert coop_r14_hp > solo_r14_hp * 1.4

        direct_default = AlphaArkBrain(runner=fake_runner, variant=variant)
        assert direct_default.env.difficulty_mode == "mode_single_20"
        assert direct_default.env.catalog.waves.difficulty_mode == "mode_single_20"

        direct_coop = AlphaArkBrain(
            runner=fake_runner,
            variant=variant,
            difficulty_mode="mode_multi_abyss",
        )
        assert direct_coop.env.difficulty_mode == "mode_multi_abyss"
        assert direct_coop.env.catalog.waves.difficulty_mode == "mode_multi_abyss"


def test_official_choice_tables_full_coverage_and_eff_acarm_mapping(demo):
    """验证 135 悬赏 / 31 战术 / 116 装备 / 95 事件全量无损覆盖，且 24 条冗余 eff_acgarm* 全部映射到唯一 chess_item_*。"""
    from agent.alphaark_policy import (
        AlphaArkBrain,
        AlphaArkPolicy,
        describe_proto_decision_card,
    )

    _, b, _, _, _ = demo
    assert AlphaArkPolicy is AlphaArkBrain
    assert len(b.bounty_by_id) == 135
    assert len(b.tactic_by_id) == 31
    assert len(b.item_by_id) == 116
    assert len(b.event_by_id) == 95
    assert len(b.item_by_effect_id) == 140  # 116 实表 effectId + 24 冗余 eff_acgarm* 回退映射

    # 1) 135 条悬赏全覆盖
    for eid, row in b.bounty_by_id.items():
        meta_mod = describe_proto_decision_card(eid, "bounty_hunter_1")
        meta_cls = AlphaArkBrain.describe_proto_decision_card(eid, "bounty_hunter_1")
        meta_inst = b.describe_proto_decision_card(eid, "bounty_hunter_1")
        assert meta_mod == meta_cls == meta_inst
        assert meta_mod["supported"] is True
        assert meta_mod["is_skill_change"] is False
        assert meta_mod["kind"] == "bounty"
        assert meta_mod["card_id"] == eid
        assert meta_mod["name"] == row["name"]
        assert meta_mod["coin"] == int(row["coin"])
        assert meta_mod["enemy_key"] == row["enemyKey"]
        assert meta_mod["payout"] == row["payout"]
        payload, _ = b.resolve_proto_decision_card(eid, "bounty_hunter_1")
        assert payload["kind"] == "bounty" and payload["id"] == eid
        assert payload["enemyKey"] == row["enemyKey"] and payload["coin"] == row["coin"]

    # 2) 31 条战术全覆盖
    for eid, row in b.tactic_by_id.items():
        meta = b.describe_proto_decision_card(eid, "buff_select_1")
        assert meta["supported"] is True and meta["kind"] == "tactic" and meta["card_id"] == eid
        payload, _ = b.resolve_proto_decision_card(eid, "buff_select_1")
        assert payload["kind"] == "tactic" and payload["id"] == eid
        assert payload["tacticKind"] == row.get("kind")

    # 3) 116 条 chess_item_* + 116 条原始 effectId + 24 条冗余 eff_acgarm* 全映射为 chess_item_*
    redundant_acgarm: list[tuple[str, str]] = []
    direct_effs = {row["effectId"] for row in b.item_by_id.values() if row.get("effectId")}
    for cid, row in b.item_by_id.items():
        assert cid.startswith("chess_item_")
        for query_oid in (cid, row["effectId"]):
            meta = describe_proto_decision_card(query_oid, "equip_free_1")
            assert meta["supported"] is True and meta["kind"] == "item"
            assert meta["card_id"] == cid
            assert meta["is_golden"] is bool(row.get("isGolden"))
            payload, _ = b.resolve_proto_decision_card(query_oid, "equip_free_1")
            assert payload["kind"] == "item"
            assert payload["id"] == cid and payload["id"].startswith("chess_item_")
            assert not payload["id"].startswith("eff_ac")
        eff_id = str(row.get("effectId") or "")
        if eff_id.startswith("eff_acarm"):
            g_eff = "eff_acgarm" + eff_id[len("eff_acarm"):]
            if g_eff not in direct_effs:
                redundant_acgarm.append((g_eff, cid))

    assert len(redundant_acgarm) == 24
    for g_eff, expected_cid in redundant_acgarm:
        meta = describe_proto_decision_card(g_eff, "artifact_paid_5")
        assert meta["supported"] is True and meta["kind"] == "item"
        assert meta["card_id"] == expected_cid
        payload, _ = b.resolve_proto_decision_card(g_eff, "artifact_paid_5")
        assert payload["id"] == expected_cid and payload["id"].startswith("chess_item_")


def test_proto_skill_change_and_unknown_oid_interception(demo):
    """SKILL_CHANGE 事件与未知技能/奖励 OID 均被无损拦截并记录对应 entry_kind，绝不透传给 op='card'。"""
    from agent.alphaark_policy import (
        AlphaArkUnsupportedEntryError,
        UNSUPPORTED_VERSION_REASON_CODE,
        describe_proto_decision_card,
    )

    _, b, runner, _, _ = demo
    runner.calls.clear()

    # describe_proto_decision_card 绝不抛异常（含 None / 异常类型 / 未知值）
    for bad_in in ("", None, 12345, "unknown_future_card_999"):
        m = describe_proto_decision_card(bad_in)  # type: ignore[arg-type]
        assert m["supported"] is False and m["is_skill_change"] is False

    # 1) skill_change_1 / skill_change_2 / 自定义 type=="skill_change" / band_skill* / aceffect_band_* / eff_band*
    b.event_by_id["custom_sc_ev"] = {"id": "custom_sc_ev", "type": "skill_change"}
    sc_cases = [
        ("aceffect_band_7", "skill_change_1"),
        ("eff_band12", "skill_change_2"),
        ("any_oid", "custom_sc_ev"),
        ("band_skill_custom_1", None),
        ("aceffect_band_72", None),
        ("eff_band19", None),
    ]
    for oid, ev_id in sc_cases:
        meta = b.describe_proto_decision_card(oid, ev_id)
        assert meta["is_skill_change"] is True and meta["supported"] is False
        with pytest.raises(AlphaArkUnsupportedEntryError) as exc_sc:
            b.resolve_proto_decision_card(oid, ev_id)
        assert exc_sc.value.entry_kind == "skill_change"
        assert exc_sc.value.reason_code == UNSUPPORTED_VERSION_REASON_CODE
        assert b.last_decision["entry_kind"] == "skill_change"

    # rank_reward_cards_from_proto 遇 SKILL_CHANGE 不得调用 runner.request("card", ...)
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_rank_sc:
        b.rank_reward_cards_from_proto(None, [(0, "aceffect_band_7"), (1, "eff_band12")], event_id="skill_change_1")
    assert exc_rank_sc.value.entry_kind == "skill_change"
    assert not any(op == "card" for op, _ in runner.calls)

    # 2) 未收录的未知奖励 OID -> entry_kind="reward"
    with pytest.raises(AlphaArkUnsupportedEntryError) as exc_unk:
        b.rank_reward_cards_from_proto(None, [(0, "enemyeffect_3_2"), (1, "enemyeffect_future_999")], event_id="bounty_hunter_1")
    assert exc_unk.value.entry_kind == "reward"
    assert "enemyeffect_future_999" in exc_unk.value.entries
    assert b.last_decision["entry_kind"] == "reward"
    assert not any(op == "card" for op, _ in runner.calls)


def test_rank_reward_cards_from_proto_seat_modes_and_ocr_pick_reward_disambiguation(demo):
    """测试 rank_reward_cards_from_proto 兼容 Seat/dict/None，以及 OCR pick_reward 重名悬赏消歧与无 last_seat 补全。"""
    from agent.alphaark_policy import ProtoRankedCard
    from agent.onnx_brain import EquipInst, UnitInst

    o, b, r, st, _ = demo
    seat = b.observe(o, st)
    r.calls.clear()
    r.rows = [
        {"kind": "card", "idx": 2, "logit": 3.5},
        {"kind": "card", "idx": 0, "logit": 1.2},
        {"kind": "card", "idx": 1, "logit": -0.4},
    ]
    opts_proto = [
        (1, "enemyeffect_10_5"),  # 悬赏·飞行II (暴鸰)
        (3, "enemyeffect_10_6"),  # 悬赏·飞行II (开天汽水瓶)
        (5, "eff_acarm041"),      # 维式重锤 -> 必须转成 chess_item_1_01_e_a
    ]
    ranked = b.rank_reward_cards_from_proto(seat, opts_proto, event_id="bounty_hunter_1")
    assert len(ranked) == 3
    assert all(isinstance(item, ProtoRankedCard) for item in ranked)
    assert [item.opt_idx for item in ranked] == [5, 1, 3]
    assert [item.rank for item in ranked] == [0, 1, 2]
    assert ranked[0].kind == "item" and ranked[0].name == "维式重锤" and ranked[0].logit == 3.5
    card_call = [payload for op, payload in r.calls if op == "card"][-1]
    assert card_call["promo"] is False and card_call["shop"] == []
    assert card_call["cards"][2]["id"] == "chess_item_1_01_e_a"

    # 兼容 dict seat 与 seat=None 且 last_seat=None（从 env 补全 map/band/board/bench/bag）
    b.last_seat = None
    b._placed = ()
    b.env.round_num = 9
    b.env.level = 4
    b.env.money = 12
    b.env.hp = 22
    b.env.strategy_id = "band_amiya"
    b.env.board = [UnitInst(b.env.catalog.operators["拜松"], elite=True)]
    b.env.bench = [UnitInst(b.env.catalog.operators["慕斯"], elite=False)]
    b.env.equip_bag = [EquipInst(b.env.catalog.equipments["维式重锤"], elite=False)]
    r.calls.clear()
    r.rows = [{"kind": "card", "idx": 0, "logit": 2.0}]
    ranked_env = b.rank_reward_cards_from_proto(None, [(2, "allybuff_select_1")], event_id="buff_select_1")
    assert len(ranked_env) == 1 and ranked_env[0].opt_idx == 2 and ranked_env[0].name == "列装"
    env_q = [payload for op, payload in r.calls if op == "card"][-1]
    assert env_q["round"] == 9 and env_q["level"] == 4 and env_q["money"] == 12 and env_q["hp"] == 22
    assert env_q["band"] == "band_amiya" and env_q["map"] == "m10"
    assert len(env_q["board"]) == 1 and env_q["board"][0]["name"] == "拜松" and env_q["board"][0]["elite"] is True
    assert len(env_q["bench"]) == 1 and env_q["bench"][0]["name"] == "慕斯"
    assert len(env_q["bag"]) == 1 and env_q["bag"][0]["name"] == "维式重锤"

    # OCR pick_reward：15 组重名悬赏卡精准消歧（含前 14 字全同、前缀嵌套「萨卡兹枯朽战士」vs「组长」、单字错认「无畏盟」）
    r.calls.clear()
    r.rows = [
        {"kind": "card", "idx": 1, "logit": 4.2},
        {"kind": "card", "idx": 0, "logit": 1.1},
        {"kind": "card", "idx": 2, "logit": 0.5},
        {"kind": "card", "idx": 3, "logit": -0.2},
    ]
    dup_opts = [
        RewardOptionReading(0, "悬赏·飞行II", (200, 300), 10.0, "悬赏·飞行II 为自身接下来两场作战添加1只暴鸰，将其击倒者获得2资金"),
        RewardOptionReading(1, "悬赏·飞行II", (500, 300), 10.0, "悬赏·飞行II 为自身接下来两场作战添加1只开天汽水瓶，将其击倒者获得2资金"),
        RewardOptionReading(2, "悬赏·持续I", (800, 300), 10.0, "悬赏·持续I 为自身接下来两场作战添加1只萨卡兹枯朽战士，将其击倒者获得1资金"),
        RewardOptionReading(3, "悬赏·损伤II", (1050, 300), 10.0, "悬赏·损伤II 为自身接下来两场作战添加1只无畏盟清扫小队，将其击倒者获得2资金"),
    ]
    picked = b.pick_reward(SimpleNamespace(kind="bounty", options=dup_opts, layout="coop_2x3"))
    assert picked.col_idx == 1
    ocr_q = [payload for op, payload in r.calls if op == "card"][-1]
    assert [c["id"] for c in ocr_q["cards"]] == [
        "enemyeffect_10_5",
        "enemyeffect_10_6",
        "enemyeffect_20_1",
        "enemyeffect_20_5",
    ]
    # 无 last_seat 时 OCR pick_reward 也补全了 env 完整棋盘与策略信息
    assert ocr_q["band"] == "band_amiya" and len(ocr_q["board"]) == 1


@pytest.mark.skipif(not (ROOT / "manifest.json").is_file(), reason="Optional AlphaArk CPU release not installed")
def test_installed_real_cpu_proto_card_3_and_6_and_eff_acarm_anti_zero_vector(game):
    """实机 alphaark_cpu.exe 验证：3选1/6选1 真实推理 + eff_acarm* 倒排映射防零向量（与 chess_item_* 完全等价）。"""
    import math
    from agent.alphaark_policy import ProtoRankedCard

    o, _, _ = game
    b = o._get_brain("onnx", "alphaark")
    st = scene(o, b)
    seat = b.observe(o, st)

    # 1) 真实 3选1 悬赏推理
    bounty_3 = b.rank_reward_cards_from_proto(
        seat,
        [(0, "enemyeffect_10_4"), (1, "enemyeffect_10_5"), (2, "enemyeffect_10_6")],
        event_id="enemy_initial_1_s",
    )
    assert len(bounty_3) == 3
    assert all(isinstance(x, ProtoRankedCard) and math.isfinite(x.logit) for x in bounty_3)
    assert [x.rank for x in bounty_3] == [0, 1, 2]
    assert bounty_3[0].logit >= bounty_3[1].logit >= bounty_3[2].logit
    assert {x.opt_idx for x in bounty_3} == {0, 1, 2}

    # 2) 真实 6选1 联机悬赏推理 + 局部剩余 3 张保持原 opt_idx
    bounty_6 = b.rank_reward_cards_from_proto(
        seat,
        [
            (0, "enemyeffect_10_4"),
            (1, "enemyeffect_10_5"),
            (2, "enemyeffect_10_6"),
            (3, "enemyeffect_11_4"),
            (4, "enemyeffect_12_5"),
            (5, "enemyeffect_13_4"),
        ],
        event_id="enemy_initial_10",
    )
    assert len(bounty_6) == 6
    assert {x.opt_idx for x in bounty_6} == {0, 1, 2, 3, 4, 5}
    assert len({round(x.logit, 5) for x in bounty_6}) >= 4

    partial_coop = b.rank_reward_cards_from_proto(
        seat,
        [(2, "allybuff_select_1"), (4, "allybuff_select_2_1"), (5, "allybuff_select_2_2")],
        event_id="buff_select_1",
    )
    assert {x.opt_idx for x in partial_coop} == {2, 4, 5}
    assert all(x.kind == "tactic" and math.isfinite(x.logit) for x in partial_coop)

    # 3) eff_acarm* / 冗余 eff_acgarm* 倒排映射防零向量实证：
    #    同为 1 阶的 eff_acarm041(维式重锤) 与 eff_acarm066(盟约之币) 必须产生不同 logit，
    #    且与直接传 chess_item_1_01_e_a / chess_item_1_03_e_a / chess_item_5_06_e_a 完全一致！
    by_eff = b.rank_reward_cards_from_proto(
        seat,
        [(0, "eff_acarm041"), (1, "eff_acarm066"), (2, "eff_acgarm139")],
        event_id="equip_free_1",
    )
    by_cid = b.rank_reward_cards_from_proto(
        seat,
        [(0, "chess_item_1_01_e_a"), (1, "chess_item_1_03_e_a"), (2, "chess_item_5_06_e_a")],
        event_id="equip_free_1",
    )
    logits_eff = {x.opt_idx: x.logit for x in by_eff}
    logits_cid = {x.opt_idx: x.logit for x in by_cid}
    assert abs(logits_eff[0] - logits_eff[1]) > 0.1, "eff_acarm* 未映射为 chess_item_* 时会退化为相同零向量 logit"
    for idx in (0, 1, 2):
        assert math.isclose(logits_eff[idx], logits_cid[idx], rel_tol=1e-5, abs_tol=1e-5)
