"""The automatic packet path must not wait for or apply a stale suggestion."""
import threading
import time
from types import SimpleNamespace as Obj

import pytest

from agent.battle_advisor import BattleAdvisor
from agent.packet_fast import PacketFastController
from agent.parallel_advice import ParallelAdvice


def test_only_latest_job_can_publish_even_when_key_repeats():
    started, release, finished = (threading.Event() for _ in range(3))
    worker = ParallelAdvice()
    seen = []

    def slow():
        seen.append("first")
        started.set()
        release.wait(5)
        return "obsolete"

    def latest():
        seen.append("latest")
        finished.set()
        return "current"

    try:
        worker.submit(1, slow)
        assert started.wait(3)
        worker.submit(2, lambda: seen.append("superseded"))
        worker.submit(1, latest)
        assert worker.take(1) is None
        release.set()
        assert finished.wait(3)
        deadline = time.monotonic() + 3
        result = None
        while result is None and time.monotonic() < deadline:
            result = worker.take(1)
            time.sleep(0.005)
        assert result == "current"
        worker.close()
        assert not worker._thread.is_alive()
        assert seen == ["first", "latest"]
        assert worker.take(1) is None
    finally:
        release.set()
        worker.close()


def test_reference_job_captures_data_without_holding_the_execution_policy(monkeypatch):
    advisor = BattleAdvisor(use_reference=True)
    active = Obj(variant="other", counts={"steps": 3}, env=Obj(
        map_data=Obj(map_id="m02"), layers={"bond": 5}, deploy_cap=8))
    view = {"board_unit_records": {(2, 1): "A"}, "board_unit_meta": {(2, 1): {"equips": ["B"]}}}
    screen = Obj(round_num=7, money=9)
    held = {2}
    jobs = []
    monkeypatch.setattr(advisor, "_extract_owner_view", lambda *args: dict(view))
    monkeypatch.setattr(advisor, "_advise_reference", lambda *args: args)
    assert advisor.advise_hand_play(active, object(), screen, blocked=held, submit=jobs.append) is None
    active.counts.clear()
    active.env.layers.clear()
    view["board_unit_meta"][2, 1]["equips"].clear()
    screen.money = 0
    held.clear()
    shadow, frozen, frame, rnd, blocked, _ = jobs[0]()
    assert not hasattr(shadow, "env") and shadow.counts == {"steps": 3}
    assert frozen["match_env"].layers == {"bond": 5}
    assert frozen["board_unit_meta"][2, 1]["equips"] == ["B"]
    assert frame.money == 9 and rnd == 7 and blocked == {2}


@pytest.mark.parametrize("field,value", [
    ("last_seq", 2), ("my_seat", 2), ("round_num", 6), ("match_epoch", 2),
    ("is_battle", True), ("is_ready", True), ("is_spectating", True), ("decision_active", True),
    ("is_rest_phase", False), (None, None),
])
def test_only_the_current_rest_frame_can_receive_a_result(field, value):
    owner = Obj(_last_hand_advice=None, _perception_mode="packet_fast")
    pf = PacketFastController(Obj(), owner=owner, brain=Obj())
    assert pf._advice_worker is None
    pf._advice_worker = w = ParallelAdvice()
    s = pf.state
    s.match_epoch, s.round_num, s.my_seat, s.last_seq, s.is_rest_phase = 1, 5, 1, 1, True
    key = pf._advice_key()
    assert key is not None
    try:
        with w._cv:
            w._done = key, {"round_num": 5}
        if field:
            setattr(s, field, value)
        pf._publish_hand_advice()
        assert owner._last_hand_advice == (None if field else {"round_num": 5})
        pf._invalidate_hand_advice()
        assert pf.last_advice is None and owner._last_hand_advice is None
    finally:
        w.close()
