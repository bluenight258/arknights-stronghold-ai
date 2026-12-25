"""Local strategy badge samples and full picker actions against a fake display."""

from dataclasses import replace
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from test_packet_match_flow import SETTLEMENT_BOX, _FakeController, _make_controller

from agent.actions import NativeMaaActions
from agent.alphaark_policy import AlphaArkBrain
from agent.coop_support import COOP_ALPHAARK_DEFAULT_FALLBACKS
from agent.strategy_badges import BadgeScan, read_badge
from agent.vision import ShopChangeDetector, StrategyCandidateReading


@pytest.mark.parametrize("pitch", [64, 95, 128, 168, 210])
@pytest.mark.parametrize("gain", [1.0, .8, .52])
def test_badge_relative_grid_positions(pitch, gain):
    x, y = 160, 180
    center = (round(x + .32 * pitch), round(y - .32 * pitch))
    radius = round(.11 * pitch)
    img = np.zeros((360, 360, 3), dtype=np.uint8)
    u, v = center
    area = img[v-radius:v+radius, u-radius:u+radius]

    def read(dx=0, dy=0):
        return read_badge((img * gain).astype(np.uint8), x+dx, y+dy, pitch, grid_top=32)

    assert read() == "none"
    img[v-radius-1:v-radius+1, u-radius:u+radius] = (170, 235, 45)
    img[v-radius:v+radius, u+radius-1:u+radius+1] = (170, 235, 45)
    assert read() == "none"  # selection bracket
    area[:] = (25, 50, 244)
    assert read() == "none"  # red label
    area[:] = (48, 164, 247)
    assert read() == "gold"
    area[:radius] = (193, 225, 92)
    area[radius:, :radius] = (223, 222, 230)
    area[radius:, radius:] = (223, 174, 110)
    for dx, dy in ((0, 0), (.03, -.03), (-.03, .03)):
        assert read(dx * pitch, dy * pitch) == "color"
    assert read_badge(img, x, y, pitch, grid_top=v) == "unknown"
    assert read_badge(img, 355, y, pitch, grid_top=0) == "unknown"


def card(sid, badge, x=340, **kw):
    return StrategyCandidateReading(
        sid, sid, sid, 25, (x, 270), 0.98, source="portrait", badge=badge, **kw,
    )


AMIYA = card("band_amiya", "color")
BONUS = card("band_bonus", "color", 500)
GOLD = card("band_ioleta", "gold", 660)
EMPTY = card("band_sarkazb", "none", 820)
BTN = (1100, 650)


def test_seen_color_beats_animation_in_same_scan_only():
    state = BadgeScan(preferred=(AMIYA.strategy_id,))
    state.observe([AMIYA, GOLD])
    stale = replace(AMIYA, badge="none")
    assert not state.eligible(stale)
    assert state.eligible(GOLD)
    assert state.can_finish_scan([stale, GOLD], set(), urgent=False)
    assert BadgeScan().eligible(stale)
    assert not state.eligible(replace(GOLD, badge="unknown"))
    assert not state.eligible(replace(GOLD, taken=True))
    assert not state.eligible(replace(GOLD, source="ocr"))
    state.restrict([GOLD.strategy_id])
    state.restrict([EMPTY.strategy_id])
    assert not state.eligible(GOLD) and not state.eligible(EMPTY)


def test_badged_grid_matches_both_favourites_and_shifted_edge_column(tmp_path):
    """Real feature bank plus synthetic patches, with no account screenshots."""
    import cv2

    vision = _make_controller(tmp_path, [""]).vision
    bank = vision._load_strategy_portrait_bank()
    ids = [
        "band_amiya", "band_bonus", "band_sarkazb", "band_lmlee", "band_equipment",
        "band_weakness", "band_cannot", "band_smith", "band_mlynar", "band_damaztic",
        "band_closeout", "band_ioleta", "band_price", "band_jenga", "band_transfer",
    ]
    frame = np.full((720, 1280, 3), 16, np.uint8)
    y, x = np.ogrid[-53:53, -53:53]
    circle = x*x + y*y < 49**2
    for i, sid in enumerate(ids):
        cx, cy = 645 + 126 * (i % 5), 222 + 126 * (i // 5)
        face = cv2.resize(bank["bgr32"][list(bank["ids"]).index(sid)], (106, 106))
        frame[cy-53:cy+53, cx-53:cx+53][circle] = face[circle]
        corner = frame[cy-53:cy-27, cx+27:cx+53]
        if i < 2:
            corner[:13] = (197, 220, 110)
            corner[13:, :13] = (215, 207, 217)
            corner[13:, 13:] = (215, 164, 110)
        else:
            corner[:] = (42, 164, 235)
    visible = vision.scan_strategy_grid_portraits(frame, auto_layout=True)
    assert {c.strategy_id: c.badge for c in visible} == {
        sid: ("color" if i < 2 else "gold") for i, sid in enumerate(ids)
    }


class Picker:
    """Input only mutates this fixture. No real controller or model process."""

    def __init__(self, tmp_path, monkeypatch):
        core = self.core = _make_controller(tmp_path, [""])
        self.device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
        self.brain = MagicMock(
            variant="alphaark", active_engine_name="AlphaArk", model_only=False,
            avoid_covenants=set(), _override_locked_fields=set(),
        )
        self.brain.predict_opening_strategy = MagicMock(
            side_effect=AlphaArkBrain.predict_opening_strategy.__get__(self.brain)
        )
        self.pages = [[AMIYA, BONUS, GOLD, EMPTY]]
        self.page = 0
        self.reads = 0
        self.update = lambda: None
        self.our_turn = True
        self.detail = self.read_detail
        monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *args: None)
        monkeypatch.setattr(NativeMaaActions, "drag_with_hold", self.scroll)
        monkeypatch.setattr(ShopChangeDetector, "wait_for_stability", lambda snap, **kw: snap())
        monkeypatch.setattr(core, "_get_brain", lambda *a, **kw: self.brain)
        monkeypatch.setattr(core, "_is_force_continue", lambda: True)
        monkeypatch.setattr(core, "_pause_for_verification", lambda *a, **kw: pytest.fail("unexpected pause"))
        for name in ("_save_live_preview", "_save_ai_memory_snapshot", "_dump_debug_image"):
            monkeypatch.setattr(core, name, lambda *a, **kw: None)
        vision = core.vision
        monkeypatch.setattr(vision, "read_strategy_countdown_sec", lambda *a: 60)
        monkeypatch.setattr(vision, "read_strategy_pick_screen", self.read_page)
        monkeypatch.setattr(vision, "scan_strategy_grid_portraits", lambda *a, **kw: self.pages[self.page])
        monkeypatch.setattr(vision, "read_strategy_detail_panel", lambda *a: self.detail())

    def scroll(self, start, end, **kw):
        self.device.swipes.append((start.x, start.y, end.x, end.y, kw["move_ms"]))
        self.page = min(len(self.pages) - 1, max(0, self.page + (1 if start.y > end.y else -1)))

    def read_page(self, *args, **kw):
        self.reads += 1
        self.update()
        if not self.our_turn or BTN in self.device.clicks:
            return False, [], None
        return True, self.pages[self.page], BTN

    def read_detail(self):
        if self.device.clicks:
            for c in self.pages[self.page]:
                if self.device.clicks[-1] == c.tap_point:
                    return c.strategy_id, BTN, True
        return None, None, False

    def run(self, mode="solo", **extra):
        self.core.set_play_mode(mode)
        cfg = {"brain": "onnx", "model_path": "alphaark", "play_mode": mode, "farm_badges": True, **extra}
        return self.core.execute_pick_strategy(None, self.device, cfg, fallback_box=(900, 600, 220, 80))


@pytest.fixture
def pick(tmp_path, monkeypatch):
    return Picker(tmp_path, monkeypatch)


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("perception", ["ocr", "packet_fast"])
def test_full_badges_beat_repeat_preselection_and_model_priority(pick, mode, perception):
    pick.core._next_opening_strategy = (mode, AMIYA.strategy_id)
    result = pick.run(mode, perception_mode=perception, strategy_id=BONUS.strategy_id)
    assert result["picked"] == GOLD.strategy_id and result["confirmed"]
    assert pick.device.clicks == [GOLD.tap_point, BTN]
    assert not pick.device.swipes
    assert pick.core.match_strategy_id == GOLD.strategy_id
    for call in pick.brain.predict_opening_strategy.call_args_list:
        assert set(call.args[0]) == {GOLD.strategy_id, EMPTY.strategy_id}


def test_recheck_each_match_and_switch_when_gold_becomes_color(pick):
    pick.core._next_opening_strategy = ("solo", EMPTY.strategy_id)
    pick.pages = [[GOLD, replace(EMPTY, badge="gold")]]
    assert pick.run()["picked"] == EMPTY.strategy_id
    pick.core._last_turn_round = 15
    pick.core.execute_match_flow(
        None, pick.device, {"step": "settlement", "auto_next": True}, box=SETTLEMENT_BOX,
    )
    assert pick.core._next_opening_strategy == ("solo", EMPTY.strategy_id)
    pick.device.clicks.clear()
    pick.pages = [[GOLD, replace(EMPTY, badge="color")]]
    assert pick.run()["picked"] == GOLD.strategy_id
    assert pick.device.clicks == [GOLD.tap_point, BTN]


def test_normal_mode_keeps_repeat_even_if_full(pick):
    pick.core._next_opening_strategy = ("solo", AMIYA.strategy_id)
    result = pick.run(farm_badges=False, dry_run=True)
    assert result["picked"] == AMIYA.strategy_id
    assert not pick.device.clicks and not pick.device.swipes


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_full_first_screen_scrolls_to_unfinished(pick, mode):
    pick.pages = [[AMIYA, BONUS, replace(EMPTY, badge="unknown")], [GOLD]]
    result = pick.run(mode)
    assert result["picked"] == GOLD.strategy_id
    assert pick.device.swipes and pick.device.clicks == [GOLD.tap_point, BTN]


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_all_full_or_unverified_does_not_use_stale_confirm_or_force_pause(pick, mode):
    pick.pages = [[AMIYA, BONUS, replace(GOLD, taken=True), replace(EMPTY, badge="unknown")]]
    pick.detail = lambda: (AMIYA.strategy_id, BTN, True)
    first = pick.run(mode)
    assert first["reason"] == "no_unfinished_strategy"
    assert set(first["full_badges"]) == {AMIYA.strategy_id, BONUS.strategy_id}
    n = len(pick.device.swipes)
    assert 0 < n <= 4
    assert pick.run(mode)["reason"] == "badge_wait"
    assert not pick.device.clicks and len(pick.device.swipes) == n
    assert pick.core.match_strategy_id is None


@pytest.mark.parametrize("cards", [[], [replace(GOLD, source="ocr")]])
def test_ocr_or_lone_confirm_button_is_not_badge_evidence(pick, cards):
    pick.pages = [cards]
    assert pick.run()["reason"] == "badge_unverified"
    assert not pick.device.clicks and not pick.device.swipes


def test_recheck_performs_only_fresh_taps_and_rescans_badges(pick):
    # The old target turns out to be full, and the alternate tile moves.
    pick.core._next_opening_strategy = ("solo", GOLD.strategy_id)
    moved = replace(EMPTY, tap_point=(470, 385))

    def scroll_animation():
        if pick.reads == 2:
            pick.pages = [[replace(GOLD, badge="color"), moved]]

    pick.update = scroll_animation
    assert pick.run()["picked"] == moved.strategy_id
    assert pick.device.clicks == [moved.tap_point, BTN]


@pytest.mark.parametrize("problem", ["full", "wrong", "no_button", "disabled", "invalid_point", "unknown"])
def test_after_tap_recheck_rejects_wrong_or_ineligible_card(pick, problem):
    def detail():
        if pick.device.clicks == [GOLD.tap_point]:
            if problem in ("full", "unknown"):
                pick.pages = [[replace(GOLD, badge="color" if problem == "full" else "unknown"), EMPTY]]
            if problem == "wrong":
                return AMIYA.strategy_id, BTN, True
            if problem == "no_button":
                return GOLD.strategy_id, None, False
            if problem == "disabled":
                return GOLD.strategy_id, BTN, False
            if problem == "invalid_point":
                return GOLD.strategy_id, (-1, -1), True
        return pick.read_detail()

    pick.detail = detail
    pick.core._next_opening_strategy = ("solo", GOLD.strategy_id)
    result = pick.run()
    assert result["picked"] == EMPTY.strategy_id
    assert pick.device.clicks == [GOLD.tap_point, EMPTY.tap_point, BTN]
    if problem == "disabled":
        assert GOLD.strategy_id in pick.core._unavailable_strategies


def test_slow_panel_rechecked_without_another_click(pick):
    stages = iter([(None, None, False), (GOLD.strategy_id, BTN, True)])
    pick.detail = lambda: next(stages)
    assert pick.run()["picked"] == GOLD.strategy_id
    assert pick.device.clicks == [GOLD.tap_point, BTN]


def test_coop_turn_changes_between_tap_and_confirmation(pick):
    def teammate_turn():
        if pick.device.clicks:
            pick.our_turn = False

    pick.update = teammate_turn
    assert pick.run("coop")["reason"] == "badge_page_changed"
    assert pick.device.clicks == [GOLD.tap_point]
    assert not pick.core.match_strategy_id


def test_coop_default_list_extends_but_user_disabled_remains_disabled(pick):
    other = card("band_qalaisa", "none", 760)
    assert other.strategy_id not in COOP_ALPHAARK_DEFAULT_FALLBACKS
    pick.pages = [[AMIYA, BONUS, other]]
    pick.core._next_opening_strategy = ("coop", other.strategy_id)
    restricted = pick.run("coop", strategy_fallbacks=[BONUS.strategy_id, AMIYA.strategy_id], dry_run=True)
    assert restricted["reason"] == "no_unfinished_strategy"
    result = pick.run("coop", strategy_fallbacks=list(COOP_ALPHAARK_DEFAULT_FALLBACKS))
    assert result["picked"] == other.strategy_id
    assert pick.device.clicks == [other.tap_point, BTN]


def test_previous_not_on_first_page_is_found_before_choosing_next(pick):
    pick.pages = [[GOLD], [EMPTY]]
    pick.core._next_opening_strategy = ("solo", EMPTY.strategy_id)
    assert pick.run()["picked"] == EMPTY.strategy_id
    assert pick.device.swipes and pick.device.clicks == [EMPTY.tap_point, BTN]


def test_stale_model_prediction_cannot_bypass_badges(pick):
    pick.brain.predict_opening_strategy.side_effect = lambda *a, **kw: (BONUS.strategy_id, 1)
    result = pick.run()
    assert result["picked"] in {GOLD.strategy_id, EMPTY.strategy_id}
    assert pick.device.clicks == [GOLD.tap_point, BTN]


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("auto_next", [True, False])
def test_pipeline_preserves_flag_on_both_picker_entries(mode, auto_next):
    from run_live import _build_auto_override

    nodes = _build_auto_override(auto_next, {"farm_badges": True}, play_mode=mode)
    for name in ("Stronghold_PickStrategy", "Stronghold_AutoStrategyConfirm"):
        assert nodes[name]["custom_action_param"]["farm_badges"] is True


@pytest.mark.parametrize("mode,enabled,expected", [
    ("auto", True, True), ("auto", False, False), ("auto", "false", False), ("dry", True, False),
])
def test_web_start_and_status_forward_mode_only_when_requested(tmp_path, monkeypatch, mode, enabled, expected):
    from test_alphaark_web import _DummyProc, _prepare_temp_root, _stub_runtime_module
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=_prepare_temp_root(str(tmp_path), with_onnx=False))
    monkeypatch.setitem(sys.modules, "agent.alphaark_runtime", _stub_runtime_module(lambda: {"available": True, "error": ""}))
    popen = MagicMock(return_value=_DummyProc())
    monkeypatch.setattr("web_ui.subprocess.Popen", popen)
    payload = {"mode": mode, "device": "win32", "brain": "onnx", "model_path": "alphaark", "farm_badges": enabled}
    if expected:
        ok, msg = web.start_task({**payload, "strategy_id": "band_amiya", "lock_strategy": True})
        assert not ok and "锁定" in msg
        popen.assert_not_called()
    ok, msg = web.start_task(payload)
    assert ok, msg
    assert ("--farm-badges" in popen.call_args.args[0]) is expected
    assert web._current_cfg["farm_badges"] is expected
