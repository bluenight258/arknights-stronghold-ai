"""Milestone M2 单元测试：AI 战斗预测与手操辅助引擎（battle_advisor）。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np
import pytest

from agent.alphaark_policy import AlphaArkBrain
from agent.battle_advisor import (
    AdviceAction,
    BattleAdvisor,
    BattlePrediction,
    BoardArrow,
    HandPlayAdvice,
    ThreatItem,
    WaveOutcome,
    compute_exusiai_mood,
)
from agent.main import StrongholdAgentController
from agent.onnx_brain import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_UPGRADE,
    OnnxStrongholdBrain,
    TacticalPlacer,
)
from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading


def _make_screen(**overrides: Any) -> LiveScreenState:
    base = dict(
        width=1280,
        height=720,
        is_rest_phase=True,
        is_ready=False,
        is_battle=False,
        shop_expanded=True,
        in_promo_pick=False,
        round_num=4,
        money=8,
        level=2,
        upgrade_cost=6,
        refresh_cost=1,
        free_refreshes=0,
        frozen=False,
        hp=24,
        remaining_deploy=6,
        shop_cards={
            1: ShopSlotReading(1, "盟约之币", "equipment", price=1),
            2: ShopSlotReading(2, "拜松", "operator", price=3),
            3: ShopSlotReading(3, "霜叶", "operator", price=2),
            4: ShopSlotReading(4, "角峰", "operator", price=3),
            5: ShopSlotReading(5, "能天使", "operator", price=4),
        },
    )
    base.update(overrides)
    return LiveScreenState(**base)


def _find_flying_round_and_enemy(env: Any) -> tuple[int, str]:
    for r in range(1, 14):
        for _w, acts, boss in env.catalog.waves.groups_by_round.get(r, ()):
            spawns, pv = env.catalog.waves._build_wave(r, acts, boss, 1.0)
            if pv.has_flying:
                fly_sp = next((s for s in spawns if s.enemy.flying), spawns[0])
                return r, fly_sp.enemy.key
    raise AssertionError("波次目录中未找到飞行怪波次")


def test_predict_battle_exact_wave_and_ensemble_and_threats(tmp_path: Path) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_map("m10")
    advisor = BattleAdvisor()

    # 1. 空阵预测飞行波次（exact_wave）
    fly_round, fly_key = _find_flying_round_and_enemy(brain.env)
    pred_empty = advisor.predict_battle(
        brain.env,
        (),
        wave_enemy_key=fly_key,
        round_num=fly_round,
        hp=25,
        max_hp=25,
    )
    assert isinstance(pred_empty, BattlePrediction)
    assert pred_empty.sim_basis == "exact_wave"
    assert pred_empty.wave_match == "primary_key"
    assert pred_empty.seed_count == 1
    assert pred_empty.round_num == fly_round
    assert 0.0 <= pred_empty.win_prob <= 1.0
    assert 0.0 <= pred_empty.projected_clear_prob <= 1.0
    assert pred_empty.expected_hp_loss > 0.0
    assert pred_empty.combat_power_score == 0.0
    assert pred_empty.wave_outcomes
    assert all(isinstance(w, WaveOutcome) for w in pred_empty.wave_outcomes)
    assert any(t.code == "flying_uncovered" for t in pred_empty.key_threats)
    assert any(t.lane in ("upper", "lower", "both") for t in pred_empty.key_threats if t.code == "flying_uncovered")

    # 2. 满编强阵预测同波次：胜率、通关率、战力严格高于空阵
    strong_ops = ["能天使", "艾雅法拉", "玛恩纳", "角峰", "灵知", "初雪"]
    specs = []
    for nm in strong_ops:
        op = brain.env.catalog.operators.get(nm)
        if op is not None:
            from env import UnitInst

            u = UnitInst(op, elite=True)
            specs.append(u.to_combat_spec())
    placed_strong = TacticalPlacer.place(
        brain.env.map_data, specs, posture="balanced", has_flying=True
    ).placed
    pred_strong = advisor.predict_battle(
        brain.env,
        placed_strong,
        wave_enemy_key=fly_key,
        round_num=fly_round,
        hp=25,
        max_hp=25,
    )
    assert pred_strong.win_prob > pred_empty.win_prob
    assert pred_strong.projected_clear_prob > pred_empty.projected_clear_prob
    assert pred_strong.combat_power_score > pred_empty.combat_power_score
    assert pred_strong.expected_hp_loss < pred_empty.expected_hp_loss
    assert 0.0 <= pred_strong.expected_leaks <= max(w.leaks for w in pred_strong.wave_outcomes)
    assert 0.0 <= pred_strong.expected_operator_deaths <= max(
        w.operator_deaths for w in pred_strong.wave_outcomes
    )

    # 3. 未知波次集推演（round_forecast_ensemble，上限 4 组）
    pred_ens = advisor.predict_battle(brain.env, placed_strong, wave_enemy_key=None, round_num=6, hp=25, max_hp=25)
    assert pred_ens.sim_basis == "round_forecast_ensemble"
    assert 1 <= len(pred_ens.wave_outcomes) <= 4
    assert pred_ens.assumptions
    d = pred_ens.to_dict()
    assert d["sim_basis"] == "round_forecast_ensemble"
    assert "expected_leaks" in d and "expected_operator_deaths" in d
    assert "assumptions" in d and "top_leaks" in d and "operator_risks" in d
    assert all("operator_deaths" in w.to_dict() for w in pred_ens.wave_outcomes)
    assert asdict(pred_ens)["round_num"] == 6


def test_coop_extra_enemy_keeps_known_base_counts_and_separates_cache(tmp_path: Path) -> None:
    """m10 R4 有两组普通囚犯，实际 4+2+2，追加控潮术师不能让另一组混进推演。"""
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto", difficulty_mode="mode_multi_abyss")
    brain.set_map("m10")
    advisor = BattleAdvisor()
    rows = [
        {"id": "enemy_1116_liprr", "count": 4},
        {"id": "enemy_1116_liprr_2", "count": 2},
        {"id": "enemy_1118_lidbox_2", "count": 2},
        {"id": "enemy_1161_tidmag", "count": 1, "extra": True},
    ]

    def predict(enemies):
        return advisor.predict_battle(
            brain.env, (), round_num=4, hp=29, max_hp=29, seed_count=3,
            wave_enemy_key="enemy_1116_liprr", wave_enemies=enemies,
        )

    est = predict(rows)
    assert len(est.wave_outcomes) == 1
    assert est.wave_match == "base_counts"
    assert est.sim_basis == "round_forecast_ensemble"
    assert est.expected_leaks == 8
    assert est.seed_count == 1 and est.win_prob_ci_low is None
    assert any("追加敌人" in note for note in est.assumptions)
    # 总计数完全相同，但基础波次的构成不同，不能沿用前一次估算。
    changed = [*rows[:2], dict(rows[2], extra=True), dict(rows[3], extra=False)]
    fallback = predict(changed)
    assert fallback.wave_match == "primary_key" and len(fallback.wave_outcomes) == 2
    assert predict(rows) is est
    assert predict(rows[:3]).wave_match == "enemy_counts"
    # 追加与基础波次同名也要分别计算，不能误减去整种敌人。
    same_id = predict([*rows[:3], dict(rows[0], count=1, extra=True)])
    assert same_id.wave_match == "base_counts" and same_id.expected_leaks == 8


def test_predict_battle_matches_real_wave_by_enemy_counts_and_falls_back(tmp_path: Path) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_map("m10")
    advisor = BattleAdvisor()
    round_num = 8
    groups = brain.env.catalog.waves.groups_by_round[round_num]

    def wave_enemies(acts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        totals: dict[str, int] = {}
        for act in acts:
            totals[str(act["enemy"])] = totals.get(str(act["enemy"]), 0) + int(act["count"])
        return [{"id": key, "count": count} for key, count in totals.items()]

    first_weight, first_acts, first_boss = groups[0]
    first_enemies = wave_enemies(first_acts)
    pred_exact = advisor.predict_battle(
        brain.env,
        (),
        wave_enemy_key=first_acts[0]["enemy"],
        wave_enemies=first_enemies,
        round_num=round_num,
        hp=25,
        max_hp=25,
    )
    assert pred_exact.sim_basis == "exact_wave"
    assert pred_exact.wave_match == "enemy_counts"
    # 计数恰好相同但包含追加敌人时，不能复用精确波次缓存或触发多种子复核。
    with_extra = [dict(row) for row in first_enemies]
    with_extra[0]["extra"] = True
    estimated = advisor.predict_battle(
        brain.env, (), wave_enemy_key=first_acts[0]["enemy"], wave_enemies=with_extra,
        round_num=round_num, hp=25, max_hp=25,
    )
    assert estimated.wave_match != "enemy_counts" and estimated.seed_count == 1
    assert estimated.sim_basis != "exact_wave"
    assert any("追加敌人" in msg for msg in estimated.assumptions)
    assert len(pred_exact.wave_outcomes) == 1
    assert pred_exact.seed_count == 3
    assert pred_exact.wave_outcomes[0].samples == 3
    assert pred_exact.win_prob_ci_low is not None and pred_exact.win_prob_ci_high is not None
    assert pred_exact.assumptions == ()
    assert pred_exact.top_leaks
    assert sum(item.expected_leaks for item in pred_exact.top_leaks) <= pred_exact.expected_leaks + 1e-6
    assert pred_exact.operator_risks == ()
    pred_single = advisor.predict_battle(
        brain.env,
        (),
        wave_enemy_key=first_acts[0]["enemy"],
        wave_enemies=first_enemies,
        round_num=round_num,
        hp=25,
        max_hp=25,
        seed_count=1,
    )
    assert pred_single.seed_count == 1 and pred_single.win_prob_ci_low is None

    # 换一组真实波次后不能被同一缓存键命中，并应解析到另一组波次。
    first_total = sum(int(act["count"]) for act in first_acts)
    second_acts = next(
        acts
        for _w, acts, _boss in groups[1:]
        if wave_enemies(acts) != first_enemies
        and sum(int(act["count"]) for act in acts) != first_total
    )
    pred_second = advisor.predict_battle(
        brain.env,
        (),
        wave_enemy_key=first_acts[0]["enemy"],
        wave_enemies=wave_enemies(second_acts),
        round_num=round_num,
        hp=25,
        max_hp=25,
    )
    assert pred_second.wave_match == "enemy_counts"
    assert len(pred_second.wave_outcomes) == 1
    assert pred_second != pred_exact

    # 数量对不上时不能硬套真实波次，回退到旧的“主力敌人键”匹配逻辑。
    pred_fallback = advisor.predict_battle(
        brain.env,
        (),
        wave_enemy_key=first_acts[0]["enemy"],
        wave_enemies=[{"id": "enemy_1007_slime", "count": 999}],
        round_num=round_num,
        hp=25,
        max_hp=25,
    )
    assert pred_fallback.wave_match in ("primary_key", "round_ensemble")
    assert pred_fallback.sim_basis in ("exact_wave", "round_forecast_ensemble")
    assert pred_fallback.assumptions


def test_predict_battle_operator_death_diagnostics_match_expected_deaths(tmp_path: Path) -> None:
    from env import UnitInst

    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_map("m10")
    advisor = BattleAdvisor()
    round_num = 8
    groups = brain.env.catalog.waves.groups_by_round[round_num]
    _weight, acts, _boss = groups[0]
    totals: dict[str, int] = {}
    for act in acts:
        totals[str(act["enemy"])] = totals.get(str(act["enemy"]), 0) + int(act["count"])
    wave_enemies = [{"id": key, "count": count} for key, count in totals.items()]
    specs = []
    for name in ("折光", "霜叶"):
        op = brain.env.catalog.operators.get(name)
        if op is not None:
            specs.append(UnitInst(op, elite=False).to_combat_spec())
    assert specs
    placed = TacticalPlacer.place(
        brain.env.map_data, specs, posture="balanced", has_flying=True
    ).placed
    pred = advisor.predict_battle(
        brain.env,
        placed,
        wave_enemies=wave_enemies,
        round_num=round_num,
        hp=25,
        max_hp=25,
    )
    assert pred.operator_risks
    assert abs(sum(item.expected_deaths for item in pred.operator_risks) - pred.expected_operator_deaths) <= 0.01
    assert all(0.0 <= item.death_rate <= 1.0 for item in pred.operator_risks)


def test_predict_battle_boss_frontline_and_lru_cache_speed(tmp_path: Path) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_map("m10")
    advisor = BattleAdvisor()

    # R14 首领波次：空阵应识别 boss_frontline 与 boss_hp_remaining > 0
    pred_boss = advisor.predict_battle(brain.env, (), round_num=14, hp=20, max_hp=25)
    assert pred_boss.round_num == 14
    assert any(t.code == "boss_frontline" for t in pred_boss.key_threats)
    assert any(w.boss_hp_remaining > 0.0 for w in pred_boss.wave_outcomes)

    # 常规波次冷跑耗时与 LRU 缓存热跑耗时检查
    from env import UnitInst

    specs = [
        UnitInst(brain.env.catalog.operators[nm], elite=False).to_combat_spec()
        for nm in ("拜松", "霜叶", "慕斯", "能天使")
        if nm in brain.env.catalog.operators
    ]
    placed = TacticalPlacer.place(brain.env.map_data, specs, posture="balanced", has_flying=False).placed
    advisor.clear_cache()
    t0 = time.perf_counter()
    p1 = advisor.predict_battle(brain.env, placed, round_num=4, hp=24, max_hp=25)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    p2 = advisor.predict_battle(brain.env, placed, round_num=4, hp=24, max_hp=25)
    warm_ms = (time.perf_counter() - t1) * 1000.0

    assert p1 == p2
    assert cold_ms < 45.0
    assert warm_ms < 5.0

    # 回归断言：同一局面不同 max_waves 不得串用缓存，且截断后的相同上限（如 4 与 99）可正常复用缓存
    advisor.clear_cache()
    p_one = advisor.predict_battle(brain.env, placed, round_num=6, hp=24, max_hp=25, max_waves=1)
    p_four = advisor.predict_battle(brain.env, placed, round_num=6, hp=24, max_hp=25, max_waves=4)
    p_clamped = advisor.predict_battle(brain.env, placed, round_num=6, hp=24, max_hp=25, max_waves=99)
    assert len(p_one.wave_outcomes) == 1
    assert len(p_four.wave_outcomes) > 1
    assert len(p_four.wave_outcomes) <= 4
    assert p_clamped == p_four


def test_advise_hand_play_real_onnx_if_available_and_thread_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = Path(__file__).resolve().parent.parent / "models" / "best.onnx"
    if model_path.is_file():
        ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
        brain = ctrl._get_brain("onnx", str(model_path))
        if getattr(brain, "session", None) is not None:
            brain.set_map("m10")
            ctrl.match_map_id = "m10"
            ctrl.board_unit_records = {(3, 2): "拜松"}
            ctrl.board_unit_meta = {(3, 2): {"elite": False, "facing": "right"}}
            st = _make_screen()
            advisor = BattleAdvisor()
            advice = advisor.advise_hand_play(brain, ctrl, st)
            assert 1 <= len(advice.advices) <= 3
            assert all(0.0 <= a.confidence <= 1.0 for a in advice.advices)

    # 并发调用 AlphaArk 只读建议，确保线程安全且零状态竞争
    from concurrent.futures import ThreadPoolExecutor

    class _SafeRunner:
        def __init__(self) -> None:
            self._lock = threading.RLock()

        def request(self, op: str, state: dict[str, Any] | None = None) -> dict[str, Any]:
            with self._lock:
                if op == "status":
                    return {"econ": "0.3.0", "placement": "0.1.0", "scorer": "0.1.0"}
                if op == "catalog":
                    return {"operators": ["拜松", "霜叶", "角峰"], "items": ["盟约之币"]}
                if op == "layout":
                    board = (state or {}).get("board") or []
                    return {"plan": [{"uid": r["uid"], "cell": [3 + i, 2], "dir": "right"} for i, r in enumerate(board)]}
                if op == "rank":
                    return {
                        "phase": "econ",
                        "value": 0.1,
                        "tokens": 8,
                        "ranked": [{"kind": "end", "logit": 0.5}],
                    }
                raise AssertionError(op)

    ctrl2 = StrongholdAgentController(preview_path=tmp_path / "c2.png")
    monkeypatch.setattr("agent.alphaark_policy.runtime", _SafeRunner())
    ab = ctrl2._get_brain("onnx", "alphaark")
    ctrl2.match_map_id = "m10"
    ctrl2.board_unit_records = {(3, 2): "拜松"}
    st2 = _make_screen()
    advisor2 = BattleAdvisor()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: advisor2.advise_hand_play(ab, ctrl2, st2), range(6)))
    assert len(results) == 6
    assert all(len(r.advices) >= 1 for r in results)


def test_advise_hand_play_onnx_session_preserves_brain_and_returns_top3(tmp_path: Path) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_map("m10")
    st = _make_screen()
    ctrl.match_map_id = "m10"
    ctrl.board_unit_records = {(3, 2): "拜松"}
    ctrl.board_unit_meta = {(3, 2): {"elite": False, "facing": "right"}}
    ctrl.live_bench_slots = [(0, "能天使")]
    ctrl._last_detected_bench_occ = [0]

    class _MockSession:
        def run(self, _outputs: Any, feeds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            mask = feeds["action_mask"][0]
            logits = np.full((1, len(mask)), -10.0, dtype=np.float32)
            if mask[ACT_BUY_START + 5]:
                logits[0, ACT_BUY_START + 5] = 4.2
            if mask[ACT_UPGRADE]:
                logits[0, ACT_UPGRADE] = 2.8
            if mask[ACT_BUY_START + 2]:
                logits[0, ACT_BUY_START + 2] = 1.9
            logits[0, ACT_END_BALANCED] = 0.2
            return logits, np.array([0.75], dtype=np.float32)

    brain.brain_mode = "onnx"
    brain.session = _MockSession()
    brain.model_obs_dim = brain.env.obs_dim
    brain.model_num_actions = brain.env.num_actions

    orig_money = brain.env.money
    orig_board_len = len(brain.env.board)
    orig_shop_names = [c.name for c in brain.env.shop]

    advisor = BattleAdvisor()
    advice = advisor.advise_hand_play(brain, ctrl, st)

    assert isinstance(advice, HandPlayAdvice)
    assert advice.round_num == 4
    assert 1 <= len(advice.advices) <= 3
    assert [a.rank for a in advice.advices] == [1, 2, 3]
    assert advice.advices[0].kind == "buy"
    assert advice.advices[0].board_arrow == BoardArrow(from_kind="shop", from_slot=5)
    assert advice.advices[1].kind == "upgrade"
    assert advice.advices[2].kind == "buy"
    assert advice.advices[0].score_delta > 0.0
    assert 0.0 < advice.advices[2].confidence <= advice.advices[1].confidence <= advice.advices[0].confidence <= 1.0
    assert advice.recommended_placements
    assert all({"name", "col", "row", "facing", "is_move"}.issubset(p.keys()) for p in advice.recommended_placements)

    # 原始 brain 状态零污染
    assert brain.env.money == orig_money
    assert len(brain.env.board) == orig_board_len
    assert [c.name for c in brain.env.shop] == orig_shop_names


def test_advise_hand_play_alphaark_no_deepcopy_no_state_op_no_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")

    class _RLockRunner:
        """模拟真实 AlphaArkRuntime：持有不可 deepcopy 的 RLock/Queue，且拒绝 'state' op。"""

        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._q: queue.Queue[Any] = queue.Queue()
            self.calls: list[tuple[str, Any]] = []

        def request(self, op: str, state: dict[str, Any] | None = None) -> dict[str, Any]:
            with self._lock:
                self.calls.append((op, dict(state) if isinstance(state, dict) else state))
                if op == "status":
                    return {"econ": "0.3.0", "placement": "0.1.0", "scorer": "0.1.0"}
                if op == "catalog":
                    return {
                        "operators": ["拜松", "霜叶", "慕斯", "角峰", "能天使"],
                        "items": ["盟约之币", "维式重锤", "人事部记录"],
                    }
                if op == "layout":
                    board = (state or {}).get("board") or []
                    if (state or {}).get("field_uid") is not None:
                        return {"plan": [{"uid": state["field_uid"], "cell": [2, 2], "dir": "right"}]}
                    plan = []
                    for i, row in enumerate(board):
                        plan.append({"uid": row["uid"], "cell": [3 + i, 2], "dir": "left"})
                    return {"plan": plan, "source": "scorer"}
                if op == "rank":
                    return {
                        "phase": "econ",
                        "value": 0.42,
                        "tokens": 18,
                        "ranked": [
                            {"kind": "buy", "idx": 2, "price": 3, "logit": 3.5},
                            {"kind": "level", "logit": 2.4},
                            {"kind": "field", "uid": 100, "logit": 1.8},
                            {"kind": "end", "logit": 0.1},
                        ],
                    }
                raise AssertionError(f"禁止调用未知 op: {op!r}")

    runner = _RLockRunner()
    monkeypatch.setattr("agent.alphaark_policy.runtime", runner)
    brain = ctrl._get_brain("onnx", "alphaark")
    assert getattr(brain, "is_alphaark", False) is True

    ctrl.match_map_id = "m10"
    ctrl.board_unit_records = {(3, 1): "拜松"}
    ctrl.board_unit_meta = {(3, 1): {"elite": False, "facing": "right"}}
    ctrl.occupied_board_cells = {(3, 1)}
    ctrl.live_bench_slots = [(0, "慕斯")]
    ctrl._last_detected_bench_occ = [0]
    ctrl._last_detected_equip_occ = [0]
    ctrl._inspected_equip_cache[0] = DetailPanelReading("维式重锤", "equipment", elite=0)

    # 显式监听 observe() 绝不被触发
    def _forbid_observe(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("BattleAdvisor 不得调用 AlphaArkBrain.observe()")

    monkeypatch.setattr(brain, "observe", _forbid_observe)

    st = _make_screen(
        round_num=3,
        money=7,
        level=2,
        upgrade_cost=5,
        shop_cards={
            1: ShopSlotReading(1, "盟约之币", "equipment", price=1),
            2: ShopSlotReading(2, "霜叶", "operator", price=2),
            3: ShopSlotReading(3, "拜松", "operator", price=3),
            4: ShopSlotReading(4, "角峰", "operator", price=3),
            5: ShopSlotReading(5, "能天使", "operator", price=4),
        },
    )
    # 故意保留 brain.env 初始空态与 counts=0，断言调用后仍完全未被修改
    orig_counts = dict(brain.counts)
    orig_env_board = list(brain.env.board)
    orig_last_seat = brain.last_seat

    advisor = BattleAdvisor()
    advice = advisor.advise_hand_play(brain, ctrl, st)

    assert len(advice.advices) == 3
    assert [a.kind for a in advice.advices] == ["buy", "upgrade", "deploy"]
    # level=2 时物理槽位 [2,3,4,5,1] 对应引擎 idx 0..4，故 idx=2 映射到物理槽位 #4（角峰）
    assert advice.advices[0].board_arrow == BoardArrow(from_kind="shop", from_slot=4)
    assert "角峰" in advice.advices[0].title
    assert advice.advices[2].board_arrow == BoardArrow(from_kind="bench", from_slot=0, to_cell=(2, 2), facing="right")
    assert advice.recommended_placements == [
        {"name": "拜松", "col": 3, "row": 2, "facing": "left", "is_move": True}
    ]
    assert all(op != "state" for op, _ in runner.calls)
    assert any(op == "rank" for op, _ in runner.calls)
    assert any(op == "layout" for op, _ in runner.calls)
    assert brain.counts == orig_counts
    assert brain.env.board == orig_env_board
    assert brain.last_seat is orig_last_seat


@pytest.mark.parametrize("brain_mode,model_path", [("rule", "rule:auto"), ("astra", None), ("nana", None)])
def test_advise_hand_play_rule_engines_and_snapshot_dict(
    tmp_path: Path, brain_mode: str, model_path: str | None
) -> None:
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = ctrl._get_brain(brain_mode, model_path)
    brain.set_map("m10")
    st = _make_screen(round_num=5, money=9, level=3, upgrade_cost=4)
    snapshot = {
        "match": {"map_id": "m10", "strategy_id": "band_amiya", "banned_core": [], "banned_add": [], "layers": {}},
        "board": {
            "cells": [
                {"col": 3, "row": 2, "name": "拜松", "elite": False, "facing": "right", "occupied": True},
                {"col": 2, "row": 1, "name": "能天使", "elite": False, "facing": "right", "occupied": True},
            ]
        },
        "bench_slots": [{"slot": 0, "name": "角峰", "elite": False, "occupied": True}],
        "equip_slots": [{"slot": 0, "name": "维式重锤", "elite": False, "occupied": True}],
    }

    orig_money = brain.env.money
    orig_round = brain.env.round_num

    advisor = BattleAdvisor()
    advice = advisor.advise_hand_play(brain, snapshot, st)

    assert isinstance(advice, HandPlayAdvice)
    assert advice.round_num == 5
    assert 1 <= len(advice.advices) <= 3
    for i, item in enumerate(advice.advices, start=1):
        assert isinstance(item, AdviceAction)
        assert item.rank == i
        assert 0.0 <= item.confidence <= 1.0
        assert isinstance(item.title, str) and item.title
        assert isinstance(item.reason, str) and item.reason
    assert advice.recommended_placements
    assert brain.env.money == orig_money
    assert brain.env.round_num == orig_round


def test_exusiai_mood_transitions_and_no_ascii_tilde() -> None:
    assert compute_exusiai_mood(None, is_battle=False) == "idle"
    assert compute_exusiai_mood(None, is_battle=True) == "battle"

    alert_pred = BattlePrediction(
        round_num=11,
        win_prob=0.25,
        expected_hp_loss=6.0,
        projected_hp_after=14.0,
        projected_clear_prob=0.3,
        combat_power_score=40.0,
        key_threats=[ThreatItem(code="flying_uncovered", severity="high", message="漏飞", lane="upper")],
        wave_outcomes=[],
        sim_basis="round_forecast_ensemble",
    )
    assert compute_exusiai_mood(alert_pred) == "alert"

    battle_pred = BattlePrediction(
        round_num=12,
        win_prob=0.75,
        expected_hp_loss=1.0,
        projected_hp_after=18.0,
        projected_clear_prob=0.78,
        combat_power_score=75.0,
        key_threats=[ThreatItem(code="lane_leak_pressure", severity="medium", message="略微承压", lane="lower")],
        wave_outcomes=[],
        sim_basis="round_forecast_ensemble",
    )
    assert compute_exusiai_mood(battle_pred, is_battle=False) == "battle"

    victory_pred = BattlePrediction(
        round_num=14,
        win_prob=1.0,
        expected_hp_loss=0.0,
        projected_hp_after=24.0,
        projected_clear_prob=0.95,
        combat_power_score=96.0,
        key_threats=[],
        wave_outcomes=[],
        sim_basis="exact_wave",
    )
    assert compute_exusiai_mood(victory_pred, is_battle=False) == "victory"

    # 红线校验：严禁裸 ASCII 波浪号
    root = Path(__file__).resolve().parent.parent
    for rel in ("agent/battle_advisor.py", "tests/test_battle_advisor.py"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "\x7e" not in text, f"{rel} 发现禁用裸 ASCII 波浪号"


def test_predict_battle_cache_invalidates_on_unit_and_reserve_buffs_while_keeping_warm_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    import agent.battle_advisor as ba_mod
    from env import EquipInst, UnitInst

    brain = OnnxStrongholdBrain(brain_mode="rule")
    brain.set_map("m10")
    exu_spec = UnitInst(brain.env.catalog.operators["能天使"], elite=True).to_combat_spec()
    placed = TacticalPlacer.place(
        brain.env.map_data, [exu_spec], posture="balanced", has_flying=True
    ).placed

    sim_calls = 0
    orig_sim = ba_mod.simulate_wave_combat

    def _counting_sim(*args: Any, **kwargs: Any) -> Any:
        nonlocal sim_calls
        sim_calls += 1
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(ba_mod, "simulate_wave_combat", _counting_sim)

    advisor = BattleAdvisor()
    base_pred = advisor.predict_battle(brain.env, placed, round_num=3, hp=25)
    assert base_pred.combat_power_score == pytest.approx(70.50, abs=1e-2)
    assert base_pred.expected_hp_loss == pytest.approx(0.60, abs=1e-2)
    calls_after_first = sim_calls
    assert calls_after_first > 0

    # 相同作战输入（含非战斗序号 board_index 差异或重新构造等价对象）应命中热缓存，避免不必要重算
    placed_same_rebuilt = (
        replace(
            placed[0],
            unit=replace(placed[0].unit, board_index=5),
        ),
    )
    warm_same_1 = advisor.predict_battle(brain.env, placed, round_num=3, hp=25)
    warm_same_2 = advisor.predict_battle(brain.env, placed_same_rebuilt, round_num=3, hp=25)
    assert warm_same_1 == base_pred
    assert warm_same_2 == base_pred
    assert sim_calls == calls_after_first

    # 单独修改 unit.aspd +40：不得命中旧缓存，且与全新冷算 advisor 完全一致
    placed_aspd = (
        replace(placed[0], unit=replace(placed[0].unit, aspd=placed[0].unit.aspd + 40.0)),
    )
    warm_aspd = advisor.predict_battle(brain.env, placed_aspd, round_num=3, hp=25)
    assert sim_calls > calls_after_first
    cold_aspd = BattleAdvisor().predict_battle(brain.env, placed_aspd, round_num=3, hp=25)
    assert warm_aspd == cold_aspd
    assert warm_aspd.combat_power_score == pytest.approx(85.50, abs=1e-2)
    assert warm_aspd.expected_hp_loss == pytest.approx(0.30, abs=1e-2)

    # 修改防御、技能与装备乘区字段均应触发缓存更新并与冷算一致
    for mutated_unit in (
        replace(placed[0].unit, defense=placed[0].unit.defense + 500.0, res=60.0),
        replace(placed[0].unit, periodic_skill_iv=4.0, periodic_skill_init_cd=1.0, periodic_skill_mult=4.0),
        replace(placed[0].unit, dmg_deal_mult=1.8, extra_true_ratio=0.5, equip_crit_prob=0.3),
    ):
        mutated_placed = (replace(placed[0], unit=mutated_unit),)
        calls_before = sim_calls
        pred_warm = advisor.predict_battle(brain.env, mutated_placed, round_num=3, hp=25)
        assert sim_calls > calls_before
        pred_cold = BattleAdvisor().predict_battle(brain.env, mutated_placed, round_num=3, hp=25)
        assert pred_warm == pred_cold

    # 卡西米尔整备区候补（kazimierz_bench_reserves）同长度替换不同干员/装备时必须失效旧缓存并与冷算一致
    kaz_brain = OnnxStrongholdBrain(brain_mode="rule")
    kaz_brain.set_map("m10")
    kaz_names = [
        nm
        for nm in ("历阵锐枪芬", "野鬃", "瑕光", "焰尾", "薇薇安娜", "玛恩纳")
        if nm in kaz_brain.env.catalog.operators
    ]
    assert len(kaz_names) >= 6
    kaz_brain.env.board = [UnitInst(kaz_brain.env.catalog.operators[nm], elite=False) for nm in kaz_names[:6]]
    gravel_op = kaz_brain.env.catalog.operators["砾"]
    nearl_op = kaz_brain.env.catalog.operators["耀骑士临光"]
    kaz_brain.env.bench = [UnitInst(gravel_op, elite=False)]

    finn_weak = replace(
        UnitInst(kaz_brain.env.catalog.operators["历阵锐枪芬"], elite=False).to_combat_spec(),
        hp=120.0,
        defense=0.0,
        is_kazimierz=True,
        summon_kaz_on_death="kaz",
    )
    placed_kaz = TacticalPlacer.place(
        kaz_brain.env.map_data, [finn_weak], posture="front_push", has_flying=False
    ).placed

    kaz_advisor = BattleAdvisor()
    pred_res_weak = kaz_advisor.predict_battle(kaz_brain.env, placed_kaz, round_num=6, hp=25)
    calls_before_res = sim_calls
    # 整备区候补数量仍为 1，但替换为满配精锐耀骑士临光
    eqs_nearl = (
        [EquipInst(kaz_brain.env.catalog.equipments["天马之耀"], elite=False)]
        if "天马之耀" in kaz_brain.env.catalog.equipments
        else []
    )
    kaz_brain.env.bench = [UnitInst(nearl_op, elite=True, equips=eqs_nearl)]
    pred_res_strong = kaz_advisor.predict_battle(kaz_brain.env, placed_kaz, round_num=6, hp=25)
    assert sim_calls > calls_before_res
    pred_res_cold = BattleAdvisor().predict_battle(kaz_brain.env, placed_kaz, round_num=6, hp=25)
    assert pred_res_strong == pred_res_cold
    assert pred_res_strong != pred_res_weak


def test_predict_battle_zero_hp_default_fallback_and_r15_dead_game_clear_prob() -> None:
    from env import UnitInst

    brain = OnnxStrongholdBrain(brain_mode="rule")
    brain.set_map("m10")
    advisor = BattleAdvisor()

    # 1. env.hp = 0 且未显式传 hp 时，不得因 or 25 当成满血（R1 空阵剩血与通关率必须为 0）
    brain.env.hp = 0
    pred_r1_zero = advisor.predict_battle(brain.env, (), round_num=1)
    assert pred_r1_zero.projected_hp_after == 0.0
    assert pred_r1_zero.projected_clear_prob == 0.0

    # 2. 已经 0 血时，即便阵容本波全清（win_prob == 1），R3 与 R15 的 projected_hp_after 和 projected_clear_prob 也必须为 0
    strong_specs = [
        UnitInst(brain.env.catalog.operators[nm], elite=True).to_combat_spec()
        for nm in ("能天使", "艾雅法拉", "玛恩纳", "角峰", "灵知", "初雪")
        if nm in brain.env.catalog.operators
    ]
    placed_strong = TacticalPlacer.place(
        brain.env.map_data, strong_specs, posture="balanced", has_flying=True
    ).placed
    pred_r3_zero_win = advisor.predict_battle(brain.env, placed_strong, round_num=3)
    assert pred_r3_zero_win.win_prob > 0.0
    assert pred_r3_zero_win.projected_hp_after == 0.0
    assert pred_r3_zero_win.projected_clear_prob == 0.0

    pred_r15_zero = advisor.predict_battle(brain.env, placed_strong, round_num=15)
    assert pred_r15_zero.projected_hp_after == 0.0
    assert pred_r15_zero.projected_clear_prob == 0.0

    # 3. R15 进场仍有残血但本波被首领击穿至 0 血（死局）且场上有干员时，也不能预报能通关
    weak_spec = UnitInst(brain.env.catalog.operators["拜松"], elite=False).to_combat_spec()
    placed_weak = TacticalPlacer.place(
        brain.env.map_data, [weak_spec], posture="balanced", has_flying=False
    ).placed
    pred_r15_dead = advisor.predict_battle(brain.env, placed_weak, round_num=15, hp=5, max_hp=25)
    assert pred_r15_dead.projected_hp_after == 0.0
    assert pred_r15_dead.projected_clear_prob == 0.0

    # 4. 仅在 env.hp 缺失（None 或无该属性）且未显式传 hp 时才回退默认 25 血
    class _EnvMissingHp:
        def __init__(self, inner: Any) -> None:
            self.catalog = inner.catalog
            self.map_data = inner.map_data
            self.round_num = 1
            self.hp = None
            self.max_hp = None

        def build_combat_kwargs(self) -> dict[str, Any]:
            return {}

    pred_default_hp = advisor.predict_battle(_EnvMissingHp(brain.env), (), round_num=1)
    assert pred_default_hp.projected_hp_after == pytest.approx(
        max(0.0, 25.0 - pred_default_hp.expected_hp_loss), abs=1e-2
    )
    assert pred_default_hp.projected_hp_after > 15.0

    # 5. _ensure_live_state 组装兜底画面：env.hp=0 保持 0，缺失/None 回退 25，显式 live_state 原样返回
    from types import SimpleNamespace

    brain.env.hp = 0
    assert BattleAdvisor._ensure_live_state(brain, None).hp == 0
    assert BattleAdvisor._ensure_live_state(SimpleNamespace(env=SimpleNamespace(hp=None)), None).hp == 25
    assert BattleAdvisor._ensure_live_state(SimpleNamespace(env=SimpleNamespace()), None).hp == 25
    explicit_st = _make_screen(hp=13)
    assert BattleAdvisor._ensure_live_state(brain, explicit_st) is explicit_st
