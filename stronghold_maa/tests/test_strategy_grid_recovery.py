"""Reproduce drift on a four-column picker without storing screenshots."""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from test_packet_match_flow import _make_controller
from agent.alphaark_live import AlphaArkTurn, _EQUIP_REJECTED
from agent.alphaark_policy import AlphaArkBrain, Seat


IDS = (
    "band_amiya", "band_sarkazb", "band_emperor", "band_qalaisa",
    "band_ioleta", "band_survive", "band_price", "band_transfer",
    "band_dance", "band_copy", "band_jenga", "band_evolve",
    "band_jesica", "band_takecare", "band_shield", "band_smith",
)


def _sample(vision, width, *, first_bias=0.09, row_bias=0.03, uneven=False, order=IDS):
    """Render the existing portrait features. Isolate drift of bright blob centres."""
    bank = vision._load_strategy_portrait_bank()
    frame = np.full((width * 9 // 16, width, 3), 15, dtype=np.uint8)
    pitch = round(width * 0.109)
    r = round(pitch * 0.433)
    stats = [[0, 0, 0, 0, 0]]
    points = {}
    yy, xx = np.ogrid[-r:r, -r:r]
    disc = xx * xx + yy * yy < (r * 0.92) ** 2
    for i, sid in enumerate(order):
        col, row = i % 4, i // 4
        x = round(0.356 * width) + col * pitch
        y = round(0.186 * width) + row * pitch
        face = cv2.resize(bank["bgr32"][list(bank["ids"]).index(sid)], (2*r, 2*r))
        frame[y-r:y+r, x-r:x+r][disc] = face[disc]
        px = x + (round(pitch * first_bias) if col == 0 else 0)
        py = y + (round(pitch * row_bias) if row == 0 else 0)
        if uneven and col == 3:
            px += round(pitch * 0.22)
        points[sid] = (px, py)
        # Component positions are relative to the expanded-detail ROI.
        stats.append([px-r-int(width * 0.25), py-r-int(frame.shape[0] * 0.16), 2*r, 2*r, r*r*3])
    return frame, np.asarray(stats, dtype=np.int32), points


@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("first_bias", [0, .03, .06, .09, .11])
@pytest.mark.parametrize("reverse", [False, True])
def test_realign_does_not_move_clicks(tmp_path, monkeypatch, width, first_bias, reverse):
    vision = _make_controller(tmp_path, [""]).vision
    order = IDS[::-1] if reverse else IDS
    frame, stats, points = _sample(vision, width, first_bias=first_bias, order=order)
    monkeypatch.setattr(cv2, "connectedComponentsWithStats", lambda bw: (len(stats), None, stats, None))
    seen = vision.scan_strategy_grid_portraits(frame, detail_expanded=True, detect_taken=True)
    assert [c.strategy_id for c in seen] == list(order)
    assert all(c.tap_point == points[c.strategy_id] for c in seen)


def test_keep_low_evidence_out_of_picker(tmp_path, monkeypatch):
    vision = _make_controller(tmp_path, [""]).vision
    frame, stats, _ = _sample(vision, 1280)
    monkeypatch.setattr(cv2, "connectedComponentsWithStats", lambda bw: (len(stats), None, stats, None))
    frame[:] = 16
    assert vision.scan_strategy_grid_portraits(frame, detail_expanded=True) == []


def test_weak_alternative_cannot_override_accepted_portrait(tmp_path, monkeypatch):
    vision = _make_controller(tmp_path, [""]).vision
    frame, stats, pts = _sample(vision, 1280)
    monkeypatch.setattr(cv2, "connectedComponentsWithStats", lambda bw: (len(stats), None, stats, None))
    ox, oy = pts[IDS[0]]
    # The low-margin match has slightly higher raw similarity.
    def match(img, cx, cy, rad, bank):
        if cx == ox and cy == oy:
            return IDS[0], .68, .11
        return IDS[1], .71, .07
    monkeypatch.setattr(vision, "_match_strategy_portrait_circle", match)
    seen = vision.scan_strategy_grid_portraits(frame, detail_expanded=True)
    assert [(c.strategy_id, c.tap_point) for c in seen] == [(IDS[0], (ox, oy))]


@pytest.mark.parametrize("bench", [False, True])
@pytest.mark.parametrize("recipient,count,skip", [
    ("迷迭香", 0, False), ("迷迭香", 1, False), ("迷迭香", 2, True),
    ("暴躁铁皮", 2, False), ("暴躁铁皮", 5, False), ("暴躁铁皮", 6, True),
])
def test_hr_document_uses_existing_model_order(bench, recipient, count, skip):
    brain = object.__new__(AlphaArkBrain)
    brain.variant = "unified_metav3"
    target = dict(uid=212, name=recipient, items=[dict(name="奥术法阵")] * count)
    target.update({"slot": 5} if bench else {"cell": [5, 1]})
    rows = [dict(kind="equip", item=303, target=i, logit=1.) for i in (212, 211)]
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", ranked=rows, value=1., tokens=4)
    seat = Seat(state=dict(round=15, promo=False), pieces={
        303: dict(name="人事部文档", uid=303, slot=3, elite=False), 212: target,
        211: dict(name="遥", uid=211, cell=[4, 1], items=[]),
    })
    choice = brain.decide(seat, SimpleNamespace())
    assert choice.raw == rows[int(skip)]
    assert choice.slot == 3
    brain.runner.request.assert_called_once()


@pytest.mark.parametrize("bench", [False, True])
def test_hr_document_recheck_full_before_ocr_drag(bench):
    owner = Mock(board_unit_meta={}, live_bench_meta={}, _confirmed_full_equip_cells=set())
    owner.vision.consumed_on_equip.return_value = True
    turn = AlphaArkTurn(owner, Mock(), None, None, 1., [])

    def confirm(piece, item=False):
        if not item:
            turn._full_equip_targets.add(piece["uid"])
        return SimpleNamespace(equips=["瓶装烈性反应", "奥术法阵"])
    turn._confirm = confirm
    recipient = dict(name="迷迭香", uid=212, items=[])
    recipient.update({"slot": 5} if bench else {"cell": [5, 1]})
    assert turn._equip(dict(name="人事部文档", slot=3, elite=False), recipient) is _EQUIP_REJECTED
    assert turn._rejected_equips == {(3, 212)}
    owner._checked_equip_drag.assert_not_called()


def test_coop_locked_strategy_taken_stops_redundant_rescan_and_preserves_candidates(tmp_path, monkeypatch):
    from unittest.mock import patch
    from agent.main import _AutoInputStopped
    from agent.vision import StrategyCandidateReading
    from test_coop_overhaul import _FakeController

    ctrl = _make_controller(tmp_path, [""])
    ctrl.set_play_mode("coop")
    ctrl._write_manual_control({
        **ctrl.read_manual_control(),
        "paused": False,
        "auto_pick_strategy": True,
        "force_continue": True,
    })
    fake_brain = Mock(
        active_engine_name="AlphaArk",
        is_alphaark=True,
        model_only=False,
        avoid_covenants=set(),
        _override_locked_fields=set(),
    )
    ctrl._get_brain = Mock(return_value=fake_brain)

    page1 = [
        StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (400, 240), 0.96, "portrait", taken=False),
        StrategyCandidateReading("band_survive", "意志鼓舞", "嘉维尔", 25, (540, 240), 0.95, "portrait", taken=True),
        StrategyCandidateReading("band_fang", "协力共进", "芬", 25, (680, 240), 0.94, "portrait", taken=False),
    ]
    page2 = [
        StrategyCandidateReading("band_bonus", "二重奏", "发起人", 18, (400, 240), 0.97, "portrait", taken=True),
        StrategyCandidateReading("band_upgrade", "至纯凝结", "缪尔赛思", 25, (540, 240), 0.95, "portrait", taken=False),
    ]
    page3 = [
        StrategyCandidateReading("band_closeout", "打包速递", "拜松", 25, (400, 240), 0.95, "portrait", taken=False),
    ]
    ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, page1, None))
    ctrl.vision.scan_strategy_grid_portraits = Mock(side_effect=[page2, page3])
    ctrl.vision.read_strategy_countdown_sec = Mock(return_value=56)

    cfg = {
        "brain": "onnx",
        "model_path": "alphaark",
        "play_mode": "coop",
        "strategy_id": "band_bonus",
        "lock_strategy": True,
        "dry_run": False,
    }
    dev1 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 10)
    pause_reasons = []

    def capture_pause(reason, **kwargs):
        pause_reasons.append(reason)
        raise _AutoInputStopped(reason)

    with patch("agent.vision.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()), \
         patch("time.sleep", return_value=None), \
         patch.object(ctrl, "_pause_for_verification", side_effect=capture_pause):
        # 第 1 次：下翻第 1 页发现 band_bonus 已被队友占用 -> 立即停翻（绝不继续翻页或回顶），明确报“已被队友占用”
        res1 = ctrl.execute_pick_strategy(None, dev1, cfg)
        assert res1.get("picked") is None and res1.get("clicked") is False
        assert len(dev1.swipes) == 1
        assert dev1.clicks == []
        assert "band_bonus" in ctrl._taken_strategies
        assert pause_reasons and "已被队友占用" in pause_reasons[-1]
        saved_cands = list(ctrl._last_strategy_cands)
        assert len(saved_cands) == 5

        # 第 2 次重入（倒计时短且仅见首屏 1 项）：直接报“已被队友占用”，0 次翻页空转，且不截断覆写 _last_strategy_cands
        ctrl.vision.read_strategy_pick_screen = Mock(return_value=(True, page1[:1], None))
        ctrl.vision.scan_strategy_grid_portraits = Mock(side_effect=AssertionError("不应再翻页空转"))
        dev2 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
        res2 = ctrl.execute_pick_strategy(None, dev2, cfg)
        assert res2.get("picked") is None and res2.get("clicked") is False
        assert dev2.swipes == [] and dev2.clicks == []
        assert "已被队友占用" in pause_reasons[-1]
        assert ctrl._last_strategy_cands == saved_cands

    # 手动暂停必须始终优先尊重，绝不点击或翻页
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
    dev3 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 2)
    res_paused = ctrl.execute_pick_strategy(None, dev3, cfg)
    assert res_paused["reason"] == "paused" and dev3.swipes == [] and dev3.clicks == []

    # 换局重置后清空 _taken_strategies
    ctrl.reset_match_state()
    assert not ctrl._taken_strategies
