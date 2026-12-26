"""预测-实战校准账本回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agent.battle_calibration import (
    BattleCalibrationLedger,
    format_summary,
    load_records,
    summarize_records,
    wilson_interval,
)


def _pred(leaks: float, hp_loss: float, win_prob: float, seed_count: int, wave_match: str = "enemy_counts"):
    return SimpleNamespace(
        to_dict=lambda: {
            "expected_leaks": leaks,
            "expected_hp_loss": hp_loss,
            "win_prob": win_prob,
            "seed_count": seed_count,
            "wave_match": wave_match,
        }
    )


def test_assist_does_not_finalize_before_personal_hp_update(tmp_path: Path) -> None:
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController

    def event(seq, kind, rnd, **values):
        return PacketEvent(seq=seq, ts=float(seq), kind=kind, payload=dict(
            round_num=rnd, my_seat=4, mode_id="mode_multi_abyss", **values))

    # R12, 11 leaked enemies, team assistance, then the first R13 sync
    # confirms a loss of 10 HP. A later value must not replace that snapshot.
    path = tmp_path / "assist.jsonl"
    fc = PacketFastController(SimpleNamespace())
    fc._consume_events([event(1, "battle_start", 12, phase="battle", hp=20)])
    ledger = fc._calibration_ledger = BattleCalibrationLedger(path, session_id="assist")
    epoch = fc.state.match_epoch
    ledger.observe_prediction(match_epoch=epoch, round_num=12, state_digest="r12",
                              prediction=_pred(0, 0, 1, 3), meta={"hp": 20})
    assert ledger.freeze(match_epoch=epoch, round_num=12, state_digest="r12")
    fc._consume_events([event(2, "battle_result", 12, source_msg=311, leaks=11, hp_loss=0, hp=20),
                        event(3, "battle_start", 12, source_msg=302, phase="assist", hp=20)])
    assert not path.exists()
    fc._consume_events([event(4, "round_sync", 13, phase="prep", hp=10, is_battle=False),
                        event(5, "round_sync", 13, hp=8)])
    [record] = load_records(path)
    assert record["actual"]["leaks"] == 11
    assert record["actual"]["hp_loss"] == 10 and record["actual"]["hp_after"] == 10


def test_calibration_ledger_freezes_one_prediction_and_settles_actual(tmp_path: Path) -> None:
    path = tmp_path / "calibration.jsonl"
    ledger = BattleCalibrationLedger(path, session_id="test-session")
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-a",
        prediction=_pred(2.0, 1.0, 0.5, 3),
        meta={"engine": "rule"},
    )
    # 战斗开始的棋盘指纹不一致：丢弃旧预测，不能把旧阵型的预测记到新阵型上。
    assert ledger.freeze(match_epoch=0, round_num=3, state_digest="digest-b") is False
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-b",
        prediction=_pred(1.0, 0.0, 1.0, 3),
        meta={"engine": "rule"},
    )
    assert ledger.freeze(match_epoch=0, round_num=3, state_digest="digest-b") is True
    # 冻结之后不能让同回合的后续预测覆写它。
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-b",
        prediction=_pred(0.0, 0.0, 1.0, 3),
    ) is False
    record = ledger.settle(
        match_epoch=0,
        result={"round_num": 3, "leaks": 1, "kills": 11, "hp_loss": 1, "hp": 24, "source_msg": 311},
    )
    assert record is not None
    assert record["prediction"]["expected_leaks"] == 1.0
    assert record["actual"]["leaks"] == 1 and record["actual"]["cleared"] is False
    assert ledger.settle(
        match_epoch=0,
        result={"round_num": 3, "leaks": 1, "kills": 11, "hp_loss": 1, "hp": 24},
    ) is None
    rows = load_records(path)
    assert len(rows) == 1
    assert rows[0]["session_id"] == "test-session"
    assert rows[0]["frozen_at"] and rows[0]["settled_at"]


def test_calibration_summary_metrics_bins_and_stage() -> None:
    rows = [
        {
            "prediction": {"expected_leaks": 2.0, "expected_hp_loss": 1.0, "win_prob": 0.5, "seed_count": 3, "wave_match": "enemy_counts"},
            "actual": {"leaks": 1, "hp_loss": 1, "cleared": False},
        },
        {
            "prediction": {"expected_leaks": 0.5, "expected_hp_loss": 0.0, "win_prob": 1.0, "seed_count": 3, "wave_match": "enemy_counts"},
            "actual": {"leaks": 0, "hp_loss": 0, "cleared": True},
        },
        {
            "prediction": {"expected_leaks": 5.0, "expected_hp_loss": 4.0, "win_prob": 0.0, "seed_count": 1, "wave_match": "primary_key"},
            "actual": {"leaks": 4, "hp_loss": 3, "cleared": False},
        },
    ]
    summary = summarize_records(rows)
    assert summary["samples"] == 3
    assert summary["stage"] == "smoke"
    assert summary["leaks"]["mae"] == 0.8333
    assert summary["leaks"]["bias"] == 0.8333
    assert summary["hp_loss"]["mae"] == 0.3333
    assert summary["clear"]["probability_n"] == 2
    assert summary["clear"]["brier"] == 0.125
    assert summary["clear"]["brier_skill"] == 0.5
    assert summary["clear"]["actual_rate"] == 0.3333
    assert summary["clear"]["actual_rate_wilson"] is not None
    assert summary["by_wave_match"]["enemy_counts"]["n"] == 2
    assert summary["by_wave_match"]["primary_key"]["n"] == 1
    text = format_summary(summary)
    assert "已结算 3 条" in text and "Brier skill 0.5" in text and "按波次来源分组" in text


def test_wilson_interval_bounds() -> None:
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(0, 10)
    assert 0.0 <= low < high < 0.4
    low2, high2 = wilson_interval(10, 10)
    assert 0.6 < low2 < high2 <= 1.0


def test_late_hp_sync_deduplicates_battle_report_and_never_uses_leaks_as_loss(tmp_path: Path) -> None:
    ledger = BattleCalibrationLedger(tmp_path / "late.jsonl")
    for rnd, start, after, leaks in ((7, 18, 17, 1), (9, 17, 11, 6), (11, 11, 8, 1), (15, 8, 0, 2)):
        assert ledger.observe_prediction(
            match_epoch=1, round_num=rnd, state_digest="battle",
            prediction=_pred(0.0, 0.0, 1.0, 3), meta={"hp": start},
        )
        assert ledger.freeze(match_epoch=1, round_num=rnd, state_digest="battle")
        report = {"round_num": rnd, "leaks": leaks, "hp": start, "hp_loss": 0, "source_msg": 311}
        assert ledger.settle(match_epoch=1, result=report) is None
        assert ledger.settle(match_epoch=1, result=report, observed_hp=start, observed_round=rnd) is None
        row = ledger.settle(match_epoch=1, result=report, observed_hp=after, observed_round=rnd)
        assert row["actual"]["hp_loss"] == start - after
        assert row["actual"]["hp_after"] == after
        assert ledger.settle(match_epoch=1, result=report) is None
    assert len(load_records(ledger.path)) == 4


def test_missing_sync_keeps_leaks_and_does_not_contaminate_hp_error(tmp_path: Path) -> None:
    ledger = BattleCalibrationLedger(tmp_path / "late.jsonl")
    ledger.observe_prediction(match_epoch=1, round_num=9, state_digest="s", prediction=_pred(2, 2, .4, 3), meta={"hp": 17})
    ledger.freeze(match_epoch=1, round_num=9, state_digest="s")
    report = {"round": 9, "hp": 17, "leaks": 6, "hp_loss": 0}
    assert ledger.settle(match_epoch=2, result=report, observed_round=9, observed_hp=11) is None
    row = ledger.settle(match_epoch=1, result=report, observed_round=11, observed_hp=7)
    assert row["actual"]["hp_loss"] is None and row["actual"]["hp_after"] is None
    assert row["actual"]["leaks"] == 6 and row["actual"]["cleared"] is False
