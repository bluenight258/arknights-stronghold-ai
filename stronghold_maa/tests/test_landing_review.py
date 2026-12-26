"""A landing drawer can lag by one frame. Never click or drag again to read it."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.actions import NativeMaaActions
from agent.main import _AutoInputStopped, _BoardDeployment
from agent.vision import DetailPanelReading
from test_live_guards import game, _board_image, screen
from test_local_review import reading
from test_roster_review_transfer import demo, turn, OP, GEAR


OPEN = DetailPanelReading(None, "operator", panel_opened=True)
CLEAR = reading("银灰", level=80, elite=1)
SRC, DST, ABOVE, OTHER = (2, 1), (1, 1), (1, 0), (3, 3)


def make_move(game, answers, *, force=True):
    o, brain, device = game
    o._write_manual_control({**o.read_manual_control(), "force_continue": force, "click_inspect_uncertain": True})
    o.match_map_id = "m02"
    brain.set_map(o.match_map_id)
    o.board_unit_records = {SRC: "银灰", OTHER: "耶拉"}
    o.occupied_board_cells = {SRC, OTHER}
    o._set_board_unit_meta(SRC, "银灰", elite=True, facing="right")
    device.image = _board_image(o, SRC, OTHER)
    moved = _board_image(o, DST, ABOVE, OTHER)
    actor = NativeMaaActions(device, o.geo, 1280, 720, dry_run=False)
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(device, "image", moved))
    actor.click = Mock()
    actor.dismiss_detail_safe = Mock(side_effect=lambda *a, **kw: setattr(device, "image", _board_image(o, DST, OTHER)))
    o.vision.read_detail_panel = Mock(side_effect=answers)
    o.vision.has_detail_panel = Mock(return_value=False)
    o.vision.read_state = Mock(side_effect=lambda *a, **kw: screen(round_num=6, remaining_deploy=0))
    session = _BoardDeployment(o, object(), device, actor, brain, screen(round_num=6), 1., set(),
                               lambda st: st.is_rest_phase and not st.is_battle)
    return session


def land(dep):
    return dep.place(None, "银灰", DST, "left", source=SRC)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("first", ["normal", "opening", "empty", "no_panel_yet"])
def test_only_the_existing_drawer_is_read_before_committing_the_landing(game, force, first):
    observed = dict(normal=CLEAR, opening=replace(OPEN, panel_opened=None),
                    empty=OPEN, no_panel_yet=replace(OPEN, panel_opened=False))
    dep = make_move(game, [observed[first], CLEAR], force=force)
    assert land(dep) == (DST, [], None)
    assert dep.last_place_detail_verified
    assert dep.vision.read_detail_panel.call_count == (1 if first == "normal" else 2)
    dep.actor.move_board_unit.assert_called_once()
    dep.actor.click.assert_called_once()
    dep.actor.dismiss_detail_safe.assert_called_once()
    assert not dep.owner.read_manual_control()["paused"]


@pytest.mark.parametrize("second", [
    OPEN, replace(CLEAR, panel_opened=False), replace(CLEAR, name="耶拉"),
    replace(CLEAR, elite=0), replace(CLEAR, kind="summon"), replace(CLEAR, exact_title=False),
    replace(CLEAR, confidence=.88),
])
def test_no_authorization_from_a_conflicting_late_title(game, second):
    dep = make_move(game, [OPEN, second])
    with pytest.raises(_AutoInputStopped):
        land(dep)
    assert dep.vision.read_detail_panel.call_count == 2
    dep.actor.move_board_unit.assert_called_once()
    dep.actor.click.assert_called_once()
    assert not dep.last_place_detail_verified and not dep.owner.read_manual_control()["paused"]
    assert dep.owner.board_unit_records == {SRC: "银灰", OTHER: "耶拉"}


@pytest.mark.parametrize("first", [
    replace(OPEN, kind="summon"), replace(OPEN, kind="equipment"),
    replace(OPEN, kind="terrain_platform"), replace(OPEN, equips=["维式重锤"]),
    replace(CLEAR, name="耶拉"), replace(CLEAR, confidence=.72),
])
def test_known_conflict_is_not_replaced_by_a_second_read(game, first):
    dep = make_move(game, [first, CLEAR])
    with pytest.raises(_AutoInputStopped):
        land(dep)
    dep.vision.read_detail_panel.assert_called_once()
    dep.actor.move_board_unit.assert_called_once()
    dep.actor.click.assert_called_once()


@pytest.mark.parametrize("when", [1, 2])
@pytest.mark.parametrize("stop", ["manual", "command", "guard", "off", "watch"])
def test_no_follow_up_gesture_when_control_changes_during_a_landing_read(game, when, stop):
    dep = make_move(game, [])
    o = dep.owner
    cfg = o.read_manual_control()
    o.read_manual_control = Mock(side_effect=lambda: dict(cfg))
    if stop == "guard":
        o._unattended = True
        o._packet_recovery_guard = lambda: not cfg.get("new_round")
    if stop == "watch":
        o._watching_teammate = Mock(side_effect=lambda *a, **k: cfg.get("spectator", False))

    def probe(*a, **kw):
        n = o.vision.read_detail_panel.call_count
        if n == when:
            cfg.update(dict(manual={"paused": True}, command={"pending_commands": ["stop"]},
                            guard={"new_round": True}, off={"click_inspect_uncertain": False},
                            watch={"spectator": True})[stop])
        return OPEN if n == 1 else CLEAR

    o.vision.read_detail_panel.side_effect = probe
    with pytest.raises(_AutoInputStopped):
        land(dep)
    assert o.vision.read_detail_panel.call_count == when
    dep.actor.move_board_unit.assert_called_once()
    dep.actor.click.assert_called_once()
    dep.actor.dismiss_detail_safe.assert_not_called()
    assert not dep.last_place_detail_verified


def test_second_read_cannot_commit_in_the_following_round(game):
    dep = make_move(game, [OPEN, CLEAR])
    dep.vision.read_state.side_effect = lambda *a, **kw: screen(
        round_num=7 if dep.actor.dismiss_detail_safe.called else 6)
    with pytest.raises(_AutoInputStopped):
        land(dep)
    assert not dep.last_place_detail_verified
    dep.actor.move_board_unit.assert_called_once()
    dep.actor.click.assert_called_once()
    assert not dep.owner.read_manual_control()["paused"]


@pytest.mark.parametrize("target", ["board", "bench", "both", "none"])
@pytest.mark.parametrize("heal", [False, True])
def test_resume_and_reconciliation_reuse_the_drawer_without_reopening_it(turn, target, heal):
    t, o = turn, turn.owner
    t.actor.dry_run = False
    del o.inspect_point_via_detail
    replies = []
    if target in ("board", "both"):
        replies.append(OPEN)
    replies.append(reading("拜松"))
    if target in ("bench", "both"):
        replies.append(OPEN)
    replies += [OP, GEAR]
    o.vision.read_detail_panel = Mock(side_effect=replies)
    args = t.context, t.controller, t.actor, t.brain
    staged = t.roster_review()
    if heal:
        assert o._self_heal_alphaark_state(*args, 1., set(), 6, reason="test", heal_idx=1, review=staged)
    else:
        assert o._recover_missing_roster(*args, t.st, t.current(), 1., set(), review=staged)
    assert o.vision.read_detail_panel.call_count == len(replies)
    assert t.actor.click.call_count == t.actor.dismiss_detail_safe.call_count == 3
    assert o.board_unit_records == {(3, 3): "拜松"} and o.live_bench_slots == [(9, "卡达")]
    assert set(staged.slots) == {("bench", 9), ("equip_bag", 4)}
