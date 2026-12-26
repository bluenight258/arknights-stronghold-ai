"""Local failures must never authorize a sale or freeze unrelated confirmed placements."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_live import _IdentityReview
from agent.vision import DetailPanelReading
from test_alphaark_live import demo, game
from test_local_review import live_turn, reading, step


def partial(demo, monkeypatch):
    t = live_turn(demo, monkeypatch)
    o, b, runner = demo[:3]
    runner.rows = [dict(kind="end")]
    for cell, name in o.board_unit_records.items():
        o._set_board_unit_meta(cell, name, elite=False, facing="down", source="packet_fast",
                               inspect_status="confirmed", uncertain=False, confidence=1.)
    seat = b.observe(o, t.st, (), map_id="m10")
    fixed, free = b.board_uid((3, 3)), b.board_uid((4, 3))
    t._review_round = (t.st.round_num, t.st.is_question_round)
    assert t._review_identity(_IdentityReview("missing", seat.identity(fixed), False, None))
    assert not seat.unknown_board and t._unverified == {fixed: ("拜松", False)}
    dep = Mock(last_place_detail_verified=True, last_place_risk_reasons=(), last_place_extra_risk_cells=())
    dep.visual_blocks.return_value = {(3, 3), (4, 3)}
    dep.place.side_effect = lambda slot, name, dest, direction, source: (dest, None, None)
    t._deployment = Mock(return_value=dep)
    t.owner._operator_tile_allowed = Mock(return_value=True)
    b.layout = Mock(return_value=dict(source="model", scored=1, plan=[
        dict(uid=fixed, cell=[2, 2], dir="left"), dict(uid=free, cell=[4, 2], dir="right")]))
    assert (4, 2) in {(c, r) for c, r, _ in seat.state["tiles"]}
    return t, seat, dep


@pytest.mark.parametrize("ending", ["economy", "budget"])
def test_one_held_cell_does_not_discard_unrelated_model_move(demo, monkeypatch, ending):
    t, seat, dep = partial(demo, monkeypatch)
    if ending == "budget":
        assert t.finish_turn_under_budget(t.actor, t.st, t.current(), set(), "m10", t.same_rest)
    else:
        step(t)
    t.brain.layout.assert_called_once()
    dep.visual_blocks.assert_called_once()
    dep.place.assert_called_once_with(None, "霜叶", (4, 2), "right", source=(4, 3))
    assert t.owner.board_unit_records == {(3, 3): "拜松", (4, 2): "霜叶"}
    assert t.ended and "换位" in t.actions[0]
    assert t._unverified == {t.brain.board_uid((3, 3)): ("拜松", False)}


@pytest.mark.parametrize("case", ["board-lock", "unknown", "no-meta", "summon", "stale", "uncertain",
                                  "uninspected", "wrong-elite", "high-risk", "turn-risk", "held-target",
                                  "visual-block", "in-place", "swap", "summon-target", "unknown-target"])
def test_partial_plan_never_moves_blocked_units_or_via_a_buffer(demo, monkeypatch, case):
    t, seat, dep = partial(demo, monkeypatch)
    o = t.owner
    plan = t.brain.layout.return_value["plan"]
    if case == "board-lock":
        t.locked = {"board"}
    elif case == "unknown":
        seat.unknown_board.add((0, 0))
    elif case == "no-meta":
        o.board_unit_meta.clear()
    elif case == "summon":
        o.summon_board_cells[4, 3] = "未知"
    elif case == "stale":
        o.board_unit_records[4, 3] = "拜松"
    elif case == "uncertain":
        o.board_unit_meta[4, 3]["uncertain"] = True
    elif case == "uninspected":
        o.board_unit_meta[4, 3]["inspect_status"] = "uninspected"
    elif case == "wrong-elite":
        o.board_unit_meta[4, 3]["elite"] = True
    elif case == "high-risk":
        o._pending_board_verify[4, 3] = {"high_risk": True}
    elif case == "turn-risk":
        o._turn_risk_cells.add((4, 3))
    elif case == "held-target":
        plan[1]["cell"] = [3, 3]
    elif case == "visual-block":
        dep.visual_blocks.return_value.add((4, 2))
    elif case == "in-place":
        plan[1]["cell"] = [4, 3]
    elif case == "swap":
        plan[0]["cell"], plan[1]["cell"] = [4, 3], [3, 3]
    elif case == "summon-target":
        o.summon_board_cells[4, 2] = "未知"
    elif case == "unknown-target":
        o.occupied_board_cells.add((4, 2))
    prior = o.board_unit_records.copy()
    t._try_reposition(seat)
    dep.place.assert_not_called()
    assert o.board_unit_records == prior


def test_budget_never_starts_layout_too_late(demo, monkeypatch):
    t, seat, dep = partial(demo, monkeypatch)
    assert t.finish_turn_under_budget(t.actor, t.st, t.current(), set(), "m10", t.same_rest,
                                      skip_reposition=True)
    t.brain.layout.assert_not_called()
    dep.place.assert_not_called()


def test_mislanding_does_not_overwrite_held_identity(demo, monkeypatch):
    from agent.alphaark_runtime import AlphaArkError
    t, seat, dep = partial(demo, monkeypatch)
    dep.place.side_effect = lambda *args, **kwargs: ((3, 3), None, None)
    with pytest.raises(AlphaArkError, match="实落格"):
        t._try_reposition(seat)
    assert t.owner.board_unit_records == {(3, 3): "拜松", (4, 3): "霜叶"}


def setup_drawer(demo, monkeypatch, results):
    t = live_turn(demo, monkeypatch)
    o = t.owner
    img = np.random.default_rng(9).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    t.current = Mock(return_value=img)
    t.controller = Mock()
    t.controller.post_screencap.return_value.wait.return_value.get.return_value = img
    t.actor.dry_run = False
    o._save_live_preview = Mock()
    o.vision.read_detail_panel = Mock(side_effect=results)
    t._hand = Mock(return_value={9})
    return t


@pytest.mark.parametrize("first", ["title", "level", "ok"])
def test_read_title_and_level_once_then_reuse_the_same_unchanged_slot(demo, monkeypatch, first):
    rd = reading("慕斯", elite=1, level=70)
    rd1 = {"title": DetailPanelReading(None, None, panel_opened=True),
           "level": replace(rd, elite=None, level=None), "ok": rd}[first]
    t = setup_drawer(demo, monkeypatch, [rd1, rd])
    p = dict(uid=109, slot=9, name="慕斯", elite=True)
    assert t._confirm(p, sale=True).elite == 1
    assert t._confirm(p, sale=True).elite == 1
    assert t.owner.vision.read_detail_panel.call_count == (1 if first == "ok" else 2)
    t.actor.click.assert_called_once()
    t.actor.dismiss_detail_safe.assert_called_once()


@pytest.mark.parametrize("second", ["still-unknown", "changed", "absent", "description", "gear", "weak"])
def test_ambiguous_level_never_authorizes_sale_or_reopens_the_panel(demo, monkeypatch, second):
    rd = reading("慕斯", elite=None, equips=["盟约之币"])
    rd2 = replace(rd, elite=1, level=70)
    rd2 = {"still-unknown": rd, "changed": replace(rd2, name="深靛"),
           "absent": replace(rd2, panel_opened=False), "description": replace(rd2, exact_title=False),
           "gear": replace(rd2, equips=[]), "weak": replace(rd2, confidence=.78)}[second]
    t = setup_drawer(demo, monkeypatch, [rd, rd2])
    p = dict(uid=109, slot=9, name="慕斯", elite=True)
    with pytest.raises(_IdentityReview):
        t._confirm(p, sale=True)
    assert t.owner.vision.read_detail_panel.call_count == 2
    t.actor.click.assert_called_once()
    t.actor.dismiss_detail_safe.assert_called_once()
    assert not t.actions


@pytest.mark.parametrize("setting", ["assist", "paused", "pending_commands", "round", "stop-checks"])
def test_no_extra_touch_if_control_changes_during_drawer_read(demo, monkeypatch, setting):
    from agent.main import _AutoInputStopped
    rd = reading("慕斯", elite=1, level=70)
    t = setup_drawer(demo, monkeypatch, [])
    o = t.owner
    current = dict(o.read_manual_control())
    if setting == "assist":
        current.update(force_continue=False, pause_before_ready=True)
    if setting == "round":
        o._packet_recovery_guard = lambda: current.get("round_ok", True)
    o.read_manual_control = Mock(side_effect=lambda: current.copy())
    def read(*args, **kw):
        if o.vision.read_detail_panel.call_count == 1:
            if setting == "paused":
                current["paused"] = True
            elif setting == "pending_commands":
                current["pending_commands"] = ["skip"]
            elif setting == "round":
                current["round_ok"] = False
            elif setting == "stop-checks":
                current["click_inspect_uncertain"] = False
            return replace(rd, elite=None, level=None)
        return rd
    o.vision.read_detail_panel.side_effect = read
    p = dict(uid=109, slot=9, name="慕斯", elite=True)
    if setting == "assist":
        assert t._confirm(p, sale=True).elite == 1
        t.actor.dismiss_detail_safe.assert_called_once()
    else:
        with pytest.raises(_AutoInputStopped):
            t._confirm(p, sale=True)
        assert o.vision.read_detail_panel.call_count == 1
        t.actor.dismiss_detail_safe.assert_not_called()
    t.actor.click.assert_called_once()
