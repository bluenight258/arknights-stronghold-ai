"""A consumable ID badge can still trigger an equipment replacement prompt."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn, _EQUIP_REJECTED
from agent.alphaark_policy import AlphaArkBrain, Seat


TAG = "随身身份牌"
GREY = "承曦格雷伊"


@pytest.mark.parametrize("elite", [False, True])
@pytest.mark.parametrize("bench", [False, True])
@pytest.mark.parametrize("name,used,blocked", [
    (GREY, 0, False), (GREY, 1, False), (GREY, 2, True),
    ("暴躁铁皮", 2, False), ("暴躁铁皮", 5, False), ("暴躁铁皮", 6, True),
])
def test_first_legal_tag_recipient_is_selected_in_model_order(bench, name, used, blocked, elite):
    brain = object.__new__(AlphaArkBrain)
    brain.variant = "unified_metav3"
    board = dict(name=name, uid=210, cell=[3, 1], items=[])
    reserve = dict(name=name, uid=109, slot=9, items=[])
    first, second = (reserve, board) if bench else (board, reserve)
    first["items"] = [dict(name="谢拉格不融冰")] * used
    ranked = [dict(kind="equip", item=300, target=p["uid"], logit=2.-i)
              for i, p in enumerate((first, second))]
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", ranked=ranked, value=.5, tokens=8)
    seat = Seat(state=dict(round=12, promo=False), pieces={
        300: dict(name=TAG, slot=0, uid=300, elite=elite), 210: board, 109: reserve,
    })
    choice = brain.decide(seat, SimpleNamespace())
    assert choice.raw == ranked[int(blocked)]
    assert choice.slot == 0 and brain.last_decision["rank"] == 1 + int(blocked)
    brain.runner.request.assert_called_once()


@pytest.mark.parametrize("next_action", ["end", "refresh"])
def test_no_free_tag_candidate_keeps_next_distinct_action(next_action):
    brain = object.__new__(AlphaArkBrain)
    brain.variant = "unified_metav3"
    full = dict(name=GREY, uid=210, cell=[3, 1], items=[{}, {}])
    ranked = [dict(kind="equip", item=300, target=210, logit=2.),
              dict(kind=next_action, logit=1.)]
    brain.runner = Mock()
    brain.runner.request.return_value = dict(phase="econ", ranked=ranked, value=.5, tokens=8)
    seat = Seat(state=dict(round=12, promo=False, free=0, money=3), pieces={
        300: dict(name=TAG, slot=0, uid=300, elite=False), 210: full,
    })
    choice = brain.decide(seat, SimpleNamespace(money=3, refresh_cost=1))
    assert choice.kind == next_action
    assert full["items"] == [{}, {}]


@pytest.mark.parametrize("bench", [False, True])
@pytest.mark.parametrize("elite", [False, True])
def test_ocr_does_not_drag_tag_if_detail_check_discovers_full_gear(bench, elite):
    o = Mock(board_unit_meta={}, live_bench_meta={}, _confirmed_full_equip_cells=set())
    o.vision.consumed_on_equip.return_value = True
    turn = AlphaArkTurn(o, Mock(), None, None, 1., [])

    def confirm(piece, item=False):
        if not item:
            turn._full_equip_targets.add(piece["uid"])
        return SimpleNamespace(equips=["虹彩活血饮料", "谢拉格不融冰"])

    turn._confirm = confirm
    p = dict(name=GREY, uid=109 if bench else 210, items=[])
    p.update({"slot": 9} if bench else {"cell": [3, 1]})
    assert turn._equip(dict(name=TAG, slot=0, elite=elite), p) is _EQUIP_REJECTED
    assert turn._rejected_equips == {(0, p["uid"])}
    o._checked_equip_drag.assert_not_called()



@pytest.mark.parametrize("cache", ["missing", "empty", "unset"])
def test_packet_only_equipment_check_does_not_need_ocr_history(cache):
    """Packet-only readers can check an item before a roster has been reconstructed."""
    turn = object.__new__(AlphaArkTurn)
    if cache != "missing":
        turn._roster_details = {} if cache == "empty" else None
    item = dict(name=TAG, slot=4)
    evidence = SimpleNamespace(kind="equipment", name=TAG, confidence=1., panel_opened=True, elite=None)
    turn.check = Mock()
    turn._read = Mock(return_value=evidence)
    assert turn._confirm(item, item=True) is evidence
    turn._read.assert_called_once_with(item, item=True)
    turn.check.assert_called_once_with()
