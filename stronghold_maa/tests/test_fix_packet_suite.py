"""专项回归测试套件：覆盖 fix-packet 全部 26 项抓包/协议/回执/OCR 复核/采集器修复。"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import re
import struct
import sys
import threading
import time
from types import SimpleNamespace as Obj
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "stronghold_maa", _ROOT / "stronghold_rl_ai", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agent.alphaark_policy import AlphaArkOfferFull, AlphaArkPriceMismatch
from agent.geometry import PixelPoint
from agent.onnx_brain import OnnxStrongholdBrain
from agent.packet_capture import PacketEvent, PacketIngestStatus, PacketSource
from agent.packet_fast import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    BackgroundPacketBridge,
    PacketFastController,
    PacketMatchState,
)
from agent.packet_ocr_review import ReviewTarget, inspect_target, is_in_place_turn, read_shop_observation
from agent.packet_receipts import PendingReceipt
from agent.stronghold_proto import (
    LocalProxyFlowRouter,
    ProtoFrame,
    StrongholdBinaryDecoder,
    StrongholdChessCatalog,
    StrongholdFlowTracker,
    TcpSegment,
    is_plausible_arknights_header,
)
from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading
from tests.test_stronghold_proto import (
    _build_300_payload,
    _build_302_decision_payload,
    _build_302_payload,
    _build_306_payload,
    _build_332_payload,
    _build_354_payload,
    _build_802_payload,
    _wrap_frame,
)


class _ScriptedSource(PacketSource):
    source_kind = "live_test"

    def __init__(self, batches: list[list[PacketEvent]] | None = None, *, eof_when_empty: bool = False) -> None:
        self._batches = [list(b) for b in (batches or [])]
        self._eof_when_empty = eof_when_empty
        self._state = "active_plaintext"
        self._decoder: Any = None

    def push(self, *evs: PacketEvent) -> None:
        self._batches.append(list(evs))

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        del timeout
        if self._batches:
            return self._batches.pop(0)
        return []

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(state=self._state, source_kind=self.source_kind)

    def is_eof(self) -> bool:
        return self._eof_when_empty and not self._batches


def _make_dummy_actor() -> Any:
    actor = Mock()
    actor.w = 1280
    actor.h = 720
    actor.k = 1.0
    actor.dry_run = False
    actor.ctrl = None
    actor.geo = None
    return actor


def _make_dummy_owner(control: dict[str, Any] | None = None) -> Any:
    ctrl_dict = dict(
        paused=False,
        pause_before_ready=False,
        pending_commands=[],
        auto_equip=True,
        auto_pick_reward=True,
        force_continue=False,
        click_inspect_uncertain=True,
    )
    if control:
        ctrl_dict.update(control)
    owner = Obj(
        read_manual_control=lambda: dict(ctrl_dict),
        _pause_control=Mock(return_value=True),
        _check_auto_input=Mock(),
        _control=ctrl_dict,
        match_map_id=None,
        match_strategy_id=None,
        match_banned_core=set(),
        match_banned_add=set(),
        match_layers={},
        board_unit_records={},
        board_unit_meta={},
        occupied_board_cells=set(),
        summon_board_cells={},
        live_bench_slots=[],
        live_bench_meta={},
        live_bench_summon_slots={},
        _inspected_equip_cache={},
        _equip_inspect_status={},
        _override_locked_fields=set(),
    )
    return owner


# ── 1. PKT-1: observe_aborted_paused 清理白名单与重置 ────────────────────────────

def test_pkt1_observe_aborted_paused_cleared_on_resume_clear_recovery_and_match_reset() -> None:
    ev_r5 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round_num": 5, "money": 6, "level": 2, "hp": 20, "map_id": "m01", "is_rest_phase": True, "roster_known": True},
    )
    src = _ScriptedSource([[ev_r5]])
    owner = _make_dummy_owner()
    should_fail = [True]

    class _ToggleObserveBrain:
        is_alphaark = True

        def observe(self, _owner, _st):
            if should_fail[0]:
                raise RuntimeError("transient observe failure")
            return Obj(state={"round": 5, "board": [], "tiles": []})

        def decide(self, _seat, _st, **_kw):
            return Obj(kind="end", label="结束采购")

    bridge = BackgroundPacketBridge(
        src,
        owner=owner,
        brain=_ToggleObserveBrain(),
        ack_timeout_sec=0.05,
        poll_interval_sec=0.005,
        round_entry_settle_sec=0.0,
        pause_on_ack_timeout=True,
    )
    bridge._poll_once_locked()

    # 连续 3 次 observe_aborted 进入 observe_aborted_paused
    for _ in range(3):
        bridge.execute_rest_turn(None, {"mode": "auto", "auto_ready": True}, actor=_make_dummy_actor())
    assert bridge.pf.trace.degraded_reason == "observe_aborted_paused"
    assert bridge._paused_timeout_round == 5

    # (a) 同回合恢复：必须清空 observe_aborted_paused 并正常完成就绪
    should_fail[0] = False
    actor = _make_dummy_actor()
    res = bridge.execute_rest_turn(None, {"mode": "auto", "auto_ready": True}, actor=actor)
    assert res["ok"] is True
    assert res["ready_clicked"] is True
    assert bridge.pf.trace.degraded_reason == ""
    actor.click_ready.assert_called_once()

    # (b) match_reset（s2c:300 把 round_num 清为 None）也必须清空 observe_aborted_paused
    bridge.pf.trace.degraded_reason = "observe_aborted_paused"
    bridge._paused_timeout_round = 5
    ev_300 = PacketEvent(seq=2, ts=2.0, kind="ban_sync", payload={"source_msg": 300, "map_id": "m02"})
    bridge.pf._consume_events([ev_300])
    bridge._handle_round_or_match_transition([ev_300])
    assert bridge.pf.trace.degraded_reason == ""
    assert bridge._paused_timeout_round is None

    # (c) _clear_recovery 无条件清空 observe_aborted_paused
    bridge.pf.trace.degraded_reason = "observe_aborted_paused"
    bridge._clear_recovery()
    assert bridge.pf.trace.degraded_reason == ""


# ── 2. PKT-3: _deploy_onnx_board_packet_fast 透传 pause_on_timeout 与 paused ─────

def test_pkt3_deploy_onnx_board_propagates_pause_on_timeout_and_paused_flag() -> None:
    ev_r2 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 2,
            "money": 3,
            "level": 1,
            "hp": 20,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "bench": [{"slot": 9, "name": "慕斯", "occupied": True}],
        },
    )
    src = _ScriptedSource([[ev_r2]])
    owner = _make_dummy_owner({"force_continue": False})

    class _OnnxDeployBrain:
        is_alphaark = False

        def predict_live_action(self, _blocked):
            return ACT_END_BALANCED, 0.5

        def plan_board_deployment(self, **_kw):
            return [Obj(col=2, row=1, facing="right", unit=Obj(name="慕斯", elite=False))]

    bridge = BackgroundPacketBridge(
        src,
        owner=owner,
        brain=_OnnxDeployBrain(),
        ack_timeout_sec=0.05,
        poll_interval_sec=0.01,
        round_entry_settle_sec=0.0,
        pause_on_ack_timeout=True,
    )
    bridge._poll_once_locked()

    actor = _make_dummy_actor()
    res = bridge.execute_rest_turn(None, {"mode": "auto", "auto_ready": True, "pause_on_ack_timeout": True}, actor=actor)
    assert res["paused"] is True
    assert res["degraded_reason"] == "ack_timeout_paused"
    assert res["ready_clicked"] is False
    assert bridge._paused_timeout_round == 2
    owner._pause_control.assert_called_once()


# ── 3. PKT-4: _on_354 my_seat 过滤队友 & 移除硬编码 shop_expanded ────────────────

def test_pkt4_on_354_filters_teammate_before_302_and_omits_shop_expanded() -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)

    # 局中挂接：先通过 306 学到 my_seat=1（此时 _seat_confirmed 仍为 False）
    p306 = _build_306_payload(
        seat=1,
        hp=20,
        round_num=3,
        level=2,
        gold=9,
        price=5,
        offers=[(0, 2, 0, 0)],
        chars=[(10, 0, [])],
        items=[],
        units=[(10, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=306, data=p306, role="battle"))
    assert dec.my_seat == 1 and dec._seat_confirmed is False

    # 队友 seat=2 的 s2c:354 必须被拦截，不得污染本机金币/状态
    p354_mate = _build_354_payload(
        ack_seq=5,
        seat=2,
        hp=12,
        round_num=3,
        level=4,
        gold=99,
        price=8,
        offers=[(0, 5, 0, 0)],
        chars=[(99, 0, [])],
        items=[],
        units=[(99, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    assert dec.feed_frame(ProtoFrame(ts_ms=1100, dir="s2c", msg=354, data=p354_mate, role="battle")) == []
    assert dec.last_gold == 9 and dec.last_level == 2

    # 本机 seat=1 的 s2c:354 正常解码且不再硬编码 shop_expanded=True
    p354_mine = _build_354_payload(
        ack_seq=6,
        seat=1,
        hp=20,
        round_num=3,
        level=2,
        gold=7,
        price=5,
        offers=[(0, 2, 0, 0)],
        chars=[(10, 0, [])],
        items=[],
        units=[(10, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    evs = dec.feed_frame(ProtoFrame(ts_ms=1200, dir="s2c", msg=354, data=p354_mine, role="battle"))
    assert len(evs) == 1 and evs[0][0] == "action_ack"
    assert "shop_expanded" not in evs[0][1]
    assert evs[0][1]["money"] == 7


# ── 4. PKT-5: _on_302 空商店 count==0 清空 shop_cards ───────────────────────────

def test_pkt5_on_302_empty_shop_clears_shop_cards_and_flags() -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    state = PacketMatchState()

    # 先通过 306 建立有卡且冻结的商店
    p306 = _build_306_payload(
        seat=1,
        hp=20,
        round_num=4,
        level=2,
        gold=8,
        price=5,
        offers=[(0, 2, 0, 1)],  # flag=1 -> frozen
        chars=[(10, 0, [])],
        items=[],
        units=[(10, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    for k, p, ts in dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=306, data=p306, role="battle")):
        state.apply_event(PacketEvent(seq=1, ts=ts, kind=k, payload=p))
    assert state.shop_cards and dec.last_frozen is True

    # s2c:302 含空商店 (offers=[])：必须清空 shop_cards 并复位 last_* 标志
    p302_empty = _build_302_payload(
        receiver_seat=1,
        code=3,
        round_num=4,
        team_segs=[
            {
                "seat": 1,
                "hp": 20,
                "level": 2,
                "gold": 6,
                "price": 5,
                "offers": [],
                "chars": [(10, 0, [])],
                "items": [],
                "units": [(10, 0, 0, 0, 0)],
            }
        ],
        bond_ids=cat.bond_identifiers,
    )
    evs = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=302, data=p302_empty, role="battle"))
    assert len(evs) == 1 and evs[0][0] == "round_sync"
    assert evs[0][1]["shop_cards"] == []
    assert dec.last_shop_cards == []
    assert dec.last_in_promo_pick is False
    assert dec.last_frozen is False
    state.apply_event(PacketEvent(seq=2, ts=2.0, kind=evs[0][0], payload=evs[0][1]))
    assert state.shop_cards == {}


# ── 5. PKT-6: 丢 302 时 _on_306/_on_354 回合递增切回 prep 并清 is_ready ─────────

@pytest.mark.parametrize("msg_kind", [306, 354])
def test_pkt6_round_increment_on_306_or_354_resets_waiting_and_is_ready(msg_kind: int) -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    dec.my_seat = 1
    dec.round_num = 3
    dec.phase = "waiting"
    dec.is_ready = True

    if msg_kind == 306:
        data = _build_306_payload(
            seat=1,
            hp=19,
            round_num=4,
            level=2,
            gold=7,
            price=4,
            offers=[(0, 2, 0, 0)],
            chars=[(10, 0, [])],
            items=[],
            units=[(10, 0, 0, 0, 0)],
            bond_ids=cat.bond_identifiers,
        )
    else:
        data = _build_354_payload(
            ack_seq=9,
            seat=1,
            hp=19,
            round_num=4,
            level=2,
            gold=7,
            price=4,
            offers=[(0, 2, 0, 0)],
            chars=[(10, 0, [])],
            items=[],
            units=[(10, 0, 0, 0, 0)],
            bond_ids=cat.bond_identifiers,
        )

    evs = dec.feed_frame(ProtoFrame(ts_ms=3000, dir="s2c", msg=msg_kind, data=data, role="battle"))
    assert len(evs) == 1
    assert dec.phase == "prep"
    assert dec.is_ready is False
    assert evs[0][1]["is_rest_phase"] is True
    assert evs[0][1]["is_ready"] is False


# ── 6. PKT-8: in_promo_pick 期间隔离普通商店 _held_shop_actions ──────────────────

def test_pkt8_promo_pick_isolates_held_normal_shop_actions() -> None:
    ev_promo = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 6,
            "money": 4,
            "level": 3,
            "hp": 20,
            "map_id": "m01",
            "is_rest_phase": True,
            "in_promo_pick": True,
            "roster_known": True,
            "shop_cards": [
                {"slot": 3, "name": "慕斯", "kind": "operator", "price": 0},
                {"slot": 4, "name": "折光", "kind": "operator", "price": 0},
                {"slot": 5, "name": "伊桑", "kind": "operator", "price": 0},
            ],
        },
    )
    src = _ScriptedSource([[ev_promo]])
    owner = _make_dummy_owner()
    seen_blocked: list[set[int]] = []

    class _PromoBrain:
        is_alphaark = True

        def observe(self, _owner, _st):
            return Obj(state={"round": 6, "board": [], "tiles": []})

        def decide(self, _seat, st, **kw):
            seen_blocked.append(set(kw.get("blocked") or ()))
            if st.in_promo_pick:
                return Obj(kind="offer", slot=3, label="免费领取 #3「慕斯」", raw={"slot": 3})
            return Obj(kind="end", label="结束采购")

    actor = _make_dummy_actor()
    pf = PacketFastController(src, owner=owner, brain=_PromoBrain(), actor=actor, ack_timeout_sec=0.1, poll_interval_sec=0.01)
    pf._consume_events(src.poll_events())
    # 预先把普通商店 3 号槽记入 _held_shop_actions
    pf._held_shop_actions[ACT_BUY_START + 3] = (pf.state.match_epoch, 6)

    def _buy_ok(*_a, **_kw):
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="action_ack",
                payload={"action": "buy", "in_promo_pick": False, "shop_cards": [], "bench": [{"slot": 9, "name": "慕斯"}]},
            )
        )

    actor.buy_shop_card.side_effect = _buy_ok
    res = pf.execute_rest_turn_packet_fast({"mode": "auto", "auto_ready": False})
    assert res["ok"] is True
    assert res["observe_aborted"] is False
    assert seen_blocked and ACT_BUY_START + 3 not in seen_blocked[0]
    actor.buy_shop_card.assert_called_once()


# ── 7. PKT-9: PendingReceipt buy 判据与 can_retry 检查 board_units ───────────────

def test_pkt9_buy_receipt_checks_board_units_for_free_triple_merge() -> None:
    st = PacketMatchState()
    st.round_num = 6
    st.is_rest_phase = True
    st.in_promo_pick = True
    st.money = 5
    st._apply_shop_list([{"slot": 3, "name": "慕斯", "kind": "operator", "price": 0}])
    st._apply_board_list([{"col": 2, "row": 1, "name": "慕斯", "elite": False, "facing": "right"}])

    receipt = PendingReceipt(st, "buy", slot=3)
    assert receipt.can_retry(st) is True

    # 连续免费三选一直合场上精锐，同槽仍出现同一干员，bench/bag/money/promo 均未变，仅 board_units 变精锐
    ev = PacketEvent(
        seq=10,
        ts=10.0,
        kind="action_ack",
        payload={
            "action": "buy",
            "in_promo_pick": True,
            "shop_cards": [{"slot": 3, "name": "慕斯", "kind": "operator", "price": 0}],
            "units": [{"col": 2, "row": 1, "name": "慕斯", "elite": True, "facing": "right"}],
        },
    )
    st.apply_event(ev)
    assert receipt.matches(ev, st) is True
    assert receipt.can_retry(st) is False


# ── 8. PKT-10: read_shop_observation refresh_cost is None 兜底 ──────────────────

@pytest.mark.parametrize("ocr_cost,spent", [(None, 1), (2, 2)])
def test_pkt10_read_shop_observation_refresh_cost_none_fallback(ocr_cost: int | None, spent: int) -> None:
    st = PacketMatchState()
    st.round_num = 5
    st.is_rest_phase = True
    st.roster_known = True
    st.level = 3
    st.money = 6
    st.refresh_cost = None
    st.free_refreshes = 0
    st.frozen = False
    st._apply_shop_list([{"slot": 4, "name": "慕斯", "kind": "operator", "price": 2}])
    receipt = PendingReceipt(st, "refresh")

    img = np.ones((720, 1280, 3), dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = img
    ctrl = Mock()
    ctrl.post_screencap.return_value = job
    actor = Obj(ctrl=ctrl, w=1280, h=720, k=1.0)

    vis = Mock()
    vis.has_detail_panel.return_value = False
    vis.is_rest_ui_ready_fast.return_value = (True, True)
    vis.has_facing_prompt.return_value = False
    vis.same_frame_ocr.side_effect = lambda *_a: nullcontext()
    vis.read_state.return_value = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=5,
        money=6 - spent,
        level=3,
        refresh_cost=ocr_cost,
        free_refreshes=0,
        frozen=False,
        shop_cards={4: ShopSlotReading(slot=4, name="折光", kind="operator", price=2, confidence=0.98)},
        sold_shop_slots=[],
    )
    owner = Obj(vision=vis)
    trace = Obj(ocr_calls=0)

    obs = read_shop_observation(receipt, owner=owner, actor=actor, context=object(), trace=trace)
    assert obs is not None
    assert obs.unchanged is False
    assert obs.money == 6 - spent


# ── 9. PKT-12: c2s:327 打标且不提前放行回执、不污染权威状态 ─────────────────────

def test_pkt12_c2s_327_tagged_and_does_not_confirm_receipt_or_pollute_state() -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    p306 = _build_306_payload(
        seat=1,
        hp=20,
        round_num=2,
        level=1,
        gold=5,
        price=5,
        offers=[(0, 2, 0, 0)],
        chars=[(101, 0, [])],
        items=[],
        units=[(101, 4, 5, 1, 0)],  # col=2, row=1, right
        bond_ids=cat.bond_identifiers,
    )
    ev306 = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=306, data=p306, role="battle"))
    orig_layout = dec.layout

    src = _ScriptedSource()
    pf = PacketFastController(src)
    pf._consume_events([PacketEvent(seq=1, ts=1.0, kind=ev306[0][0], payload=ev306[0][1])])
    assert (2, 1) in pf.state.board_units
    receipt = PendingReceipt(pf.state, "layout", origin=(2, 1), target=(3, 1), facing="left", name=pf.state.board_units[(2, 1)]["name"])

    # 客户端发出上行 c2s:327（移动 101 到 col=3, row=1, left）
    p327 = bytes([0, 0, 1]) + struct.pack("!IhhBB", 101, 4, 6, 3, 0)
    ev327 = dec.feed_frame(ProtoFrame(ts_ms=1500, dir="c2s", msg=327, data=p327, role="battle"))
    assert dec.layout == orig_layout, "c2s:327 不得覆写 decoder.layout"
    assert all(p.get("source_dir") == "c2s" for _, p, _ in ev327)

    # 通过 PacketFastController 消费 c2s:327：不得提前匹配回执，也不得覆写权威棋盘
    for idx, (k, p, ts) in enumerate(ev327, start=2):
        pe = PacketEvent(seq=idx, ts=ts, kind=k, payload=p)
        pf._consume_events([pe])
        assert receipt.matches(pe, pf.state) is False
    assert (2, 1) in pf.state.board_units and (3, 1) not in pf.state.board_units

    # 直到服务端下行 s2c:328 到达才确认并更新权威棋盘
    p328 = struct.pack("!BH", 1, 1) + struct.pack("!IhhBB", 101, 4, 6, 3, 0) + struct.pack("!H", 0)
    ev328 = dec.feed_frame(ProtoFrame(ts_ms=1600, dir="s2c", msg=328, data=p328, role="battle"))
    pe328 = PacketEvent(seq=10, ts=1.6, kind=ev328[0][0], payload=ev328[0][1])
    pf._consume_events([pe328])
    assert receipt.matches(pe328, pf.state) is True
    assert (3, 1) in pf.state.board_units


# ── 10. PKT-13: _slice 与建立后 _slice_frames 校验帧头并立刻重同步 ───────────────

def test_pkt13_flow_tracker_and_proxy_router_resync_on_implausible_msg() -> None:
    good_302 = _wrap_frame(302, _build_302_payload(receiver_seat=1, code=3, round_num=2))
    # 合法长度 <=65536 但非法消息号 999999 的脏数据 + 紧随其后的合法 s2c:302
    bogus_hdr = struct.pack("!II", 28000, 999999) + b"\xab\xcd"

    # (a) StrongholdFlowTracker._slice
    tracker = StrongholdFlowTracker()
    frames = tracker.push(
        TcpSegment(ts=1.0, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=100, flags=0x18, payload=bogus_hdr + good_302)
    )
    assert tracker.resets >= 1
    assert [f.msg for f in frames] == [302]

    # (b) LocalProxyFlowRouter 建立后 (_slice_frames)
    router = LocalProxyFlowRouter()
    router.push(TcpSegment(ts=1.0, src="127.0.0.1", dst="127.0.0.1", sport=41000, dport=7897, seq=10, flags=0x02, payload=b""))
    router.push(TcpSegment(ts=1.0, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=41000, seq=20, flags=0x12, payload=b""))
    init_frames = router.push(
        TcpSegment(ts=1.1, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=41000, seq=21, flags=0x18, payload=good_302)
    )
    assert [f.msg for f in init_frames] == [302]
    seq_next = 21 + len(good_302)
    recovered = router.push(
        TcpSegment(ts=1.2, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=41000, seq=seq_next, flags=0x18, payload=bogus_hdr + good_302)
    )
    assert router.resets >= 1
    assert [f.msg for f in recovered] == [302]
    assert is_plausible_arknights_header(999999, 28000, "s2c") is False


# ── 11. PKT-14: _sync_brain_from_state 新局投影先调 brain.reset_for_new_match ────

def test_pkt14_new_match_projected_calls_brain_reset_for_new_match_on_r1_restart() -> None:
    calls: list[str] = []

    class _TrackResetBrain:
        is_alphaark = True
        _override_locked_fields: set[str] = set()
        _match_banned_core: set[str] = set()
        _match_banned_add: set[str] = set()

        def __init__(self) -> None:
            self.env = Obj(strategy_id="band_bonus", map_data=Obj(map_id="m01"), catalog=Obj(maps={"m01": object(), "m02": object()}), layers={})
            self.r1_dirty = True

        def reset_for_new_match(self) -> None:
            calls.append("reset")
            self.r1_dirty = False

        def sync_live_state(self, _st, **_kw) -> None:
            calls.append("sync")

    brain = _TrackResetBrain()
    pf = PacketFastController(_ScriptedSource(), owner=_make_dummy_owner(), brain=brain)
    # 第 1 局 R1
    pf.state.apply_event(PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round_num": 1, "money": 4, "level": 1, "map_id": "m01"}))
    pf.project_to_controller(save_snapshot=False, refresh_advisor=False)
    calls.clear()
    brain.r1_dirty = True

    # R1 重开进入第 2 局 R1（s2c:300 -> match_epoch 递增）
    pf.state.apply_event(PacketEvent(seq=2, ts=2.0, kind="ban_sync", payload={"source_msg": 300, "map_id": "m02"}))
    pf.state.apply_event(PacketEvent(seq=3, ts=2.1, kind="round_sync", payload={"round_num": 1, "money": 3, "level": 1}))
    pf.project_to_controller(save_snapshot=False, refresh_advisor=False)

    assert brain.r1_dirty is False
    assert calls[:2] == ["reset", "sync"]


# ── 12. PKT-15: _review_price_conflict 展开抽屉 & _ensure_live_shop_open 清详情 ──

def test_pkt15_price_conflict_opens_collapsed_shop_and_promo_dismisses_detail_first(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    monkeypatch.setattr("agent.drag_shop.time.sleep", lambda *_: None) if hasattr(__import__("agent.drag_shop"), "time") else None

    img = np.ones((720, 1280, 3), dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = img
    ctrl = Mock()
    ctrl.post_screencap.return_value = job

    opened = [False]
    detail_open = [True]
    order: list[str] = []

    vis = Mock()
    vis.has_detail_panel.side_effect = lambda _im: detail_open[0]
    vis.is_shop_expanded_fast.side_effect = lambda _im, **_kw: opened[0]
    vis.has_ready_button_fast.return_value = True
    vis._has_free_pick_prices.return_value = False
    vis.is_rest_ui_ready_fast.side_effect = lambda _im, **_kw: (True, opened[0])
    vis.has_facing_prompt.return_value = False
    vis.find_facing_cancel_button_fast.return_value = None
    vis.same_frame_ocr.side_effect = lambda *_a: nullcontext()

    actor = Mock(ctrl=ctrl, w=1280, h=720, k=1.0, dry_run=False)

    def _do_open(_was_open):
        order.append("open_shop")
        opened[0] = True

    def _do_dismiss(*_a, **_kw):
        order.append("dismiss_detail")
        detail_open[0] = False

    actor.ensure_shop_open.side_effect = _do_open
    actor.dismiss_detail_safe.side_effect = _do_dismiss

    owner = _make_dummy_owner({"force_continue": True})
    owner.vision = vis
    owner.geo = None

    pf = PacketFastController(_ScriptedSource(), owner=owner, actor=actor)
    pf._receipt_context = Obj()
    pf.state.round_num = 8
    pf.state.is_rest_phase = True
    pf.state.money = 4
    pf.state.shop_expanded = False
    pf.state.board_units[(2, 0)] = {"name": "陨星"}
    pf.state._apply_shop_list([{"slot": 4, "name": "至简", "kind": "operator", "price": 1}])

    # (a) 折叠抽屉时 _review_price_conflict 必须先展开再读价
    detail_open[0] = False
    st = pf.state.to_live_screen_state()
    st.shop_expanded = False
    screen_open = replace(st, shop_expanded=True)
    vis.read_state.return_value = screen_open
    verdict = pf._review_price_conflict(AlphaArkPriceMismatch(4, "至简", 1, 0), st, stop_event=None, on_status=None)
    assert "open_shop" in order
    assert verdict == "finish"

    # (b) in_promo_pick 时 _ensure_live_shop_open_if_needed 必须先 _dismiss_live_detail_if_open 再 _prepare_live_offer
    order.clear()
    detail_open[0] = True
    st_promo = replace(st, in_promo_pick=True)
    pf.state.in_promo_pick = True
    pf._prepare_live_offer = lambda *_a, **_kw: (order.append("prepare_offer"), True)[1]
    res = pf._ensure_live_shop_open_if_needed(st_promo)
    assert res is True
    assert order == ["dismiss_detail", "prepare_offer"]


# ── 13. PKT-18: ak-cap.c 句柄锁保护源码核查 ──────────────────────────────────────

def test_pkt18_ak_cap_c_protects_npcap_and_active_handle_with_critical_section() -> None:
    src_path = _ROOT / "stronghold_maa" / "native" / "stronghold_cap" / "ak-cap.c"
    text = src_path.read_text(encoding="utf-8")
    assert "CRITICAL_SECTION g_active_handle_lock;" in text
    assert "CRITICAL_SECTION handle_lock;" in text
    assert "EnterCriticalSection(&g_active_handle_lock);" in text
    assert "EnterCriticalSection(&sc->handle_lock);" in text
    # 确保不再有无锁 InterlockedCompareExchangePointer 读句柄后直接 breakloop 的竞态写法
    assert "InterlockedCompareExchangePointer(&g_active_handle" not in text
    assert "InterlockedCompareExchangePointer(&sc->npcap_handle" not in text
    # 确认在 pcap_close 前先在锁内将句柄置 NULL
    assert re.search(
        r"EnterCriticalSection\(&sc->handle_lock\);\s*sc->npcap_handle\s*=\s*NULL;\s*LeaveCriticalSection\(&sc->handle_lock\);\s*sc->pcap_api->close\(h\);",
        text,
    )


# ── 14. PKT-19: 原地转向跳过 _review_missing_move 允许 retry_fn 重试 ────────────

def test_pkt19_in_place_turn_skips_missing_move_and_allows_retry(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    ev1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 5,
            "money": 6,
            "level": 2,
            "hp": 20,
            "is_rest_phase": True,
            "roster_known": True,
            "units": [{"col": 2, "row": 1, "name": "慕斯", "facing": "right"}],
        },
    )
    src = _ScriptedSource([[ev1]])
    owner = _make_dummy_owner()
    actor = _make_dummy_actor()
    pf = PacketFastController(src, owner=owner, actor=actor, ack_timeout_sec=0.02, poll_interval_sec=0.005)
    pf._consume_events(src.poll_events())
    pf._receipt_context = Obj()
    pf._probe_live_frame_ui = Mock(return_value=(False, False))
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._review_missing_move = Mock(side_effect=AssertionError("原地转向不得进入双端点 _review_missing_move"))

    receipt = PendingReceipt(pf.state, "layout", origin=(2, 1), target=(2, 1), facing="left", name="慕斯")
    assert is_in_place_turn(receipt) is True

    retried = []

    def _retry():
        retried.append(1)
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="action_ack",
                payload={"action": "layout", "units": [{"col": 2, "row": 1, "name": "慕斯", "facing": "left"}]},
            )
        )

    ok, paused = pf._wait_ack_with_retry(
        1,
        "原地转向 慕斯 (2,1) left",
        _retry,
        retries=1,
        pause_on_timeout=True,
        on_status=None,
        live_state=pf.state.to_live_screen_state(),
        facing_target=(2, 1, "left"),
        receipt=receipt,
    )
    assert ok is True and paused is False
    assert retried == [1]
    pf._review_missing_move.assert_not_called()


# ── 15. BRAIN-1: _build_placed_units 使用 env._build_buffed_combat_units ─────────

def test_brain1_build_placed_units_uses_buffed_combat_units() -> None:
    data_dir = _ROOT / "stronghold_maa" / "data"
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=data_dir)
    brain.set_map("m01")
    brain.set_strategy("band_amiya")

    pf = PacketFastController(_ScriptedSource(), brain=brain)
    pf.state.round_num = 12
    pf.state.strategy_id = "band_amiya"
    pf.state.covenant_layers = {"维多利亚": 120}
    pf.state.covenant_layers_known = True
    # 6 名维多利亚干员激活 6 维，同时给首位配双模机械臂 + 天马之耀
    vic_ops = [nm for nm, sp in brain.env.catalog.operators.items() if "维多利亚" in sp.core_covenants][:6]
    assert len(vic_ops) >= 6
    tiles = sorted(brain.env.map_data.tiles.keys())[:6]
    board_payload = []
    for idx, (nm, (col, row)) in enumerate(zip(vic_ops, tiles)):
        eqs = [{"name": "双模机械臂", "elite": False}, {"name": "天马之耀", "elite": False}] if idx == 0 else []
        board_payload.append({"col": col, "row": row, "name": nm, "elite": True, "facing": "right", "equip_items": eqs})
    pf.state._apply_board_list(board_payload)
    orig_env_board = list(brain.env.board)

    placed = pf._build_placed_units(brain)
    assert len(placed) == 6
    # 不污染原 env.board
    assert brain.env.board == orig_env_board
    # 验证首位干员吃到了特殊装备（双模机械臂->weakness, 天马之耀->extra_true）与维多利亚盟约增伤
    first_spec = next(pu.unit for pu in placed if pu.unit.name == vic_ops[0])
    from env import EquipInst, UnitInst

    bare_u = UnitInst(spec=brain.env.catalog.operators[vic_ops[0]], elite=True)
    bare_u.equips = [
        EquipInst(spec=brain.env.catalog.equipments["双模机械臂"], elite=False),
        EquipInst(spec=brain.env.catalog.equipments["天马之耀"], elite=False),
    ]
    bare_cs = bare_u.to_combat_spec()
    assert first_spec.weakness_damage is True and bare_cs.weakness_damage is False
    assert first_spec.extra_true_ratio >= 0.30 and bare_cs.extra_true_ratio == 0.0
    assert first_spec.atk > bare_cs.atk


# ── 16. BRAIN-5: 买装/穿戴兜底拦截「投机骰子」 ───────────────────────────────────

def test_brain5_blocks_buying_and_equipping_speculative_dice() -> None:
    actor = _make_dummy_actor()
    pf = PacketFastController(_ScriptedSource(), owner=_make_dummy_owner(), actor=actor)
    pf.state.round_num = 4
    pf.state.is_rest_phase = True
    pf.state._apply_shop_list([{"slot": 2, "name": "投机骰子", "kind": "equipment", "price": 3}])
    pf.state._apply_equip_list([{"slot": 4, "name": "投机骰子", "occupied": True}])
    pf.state._apply_board_list([{"col": 2, "row": 1, "name": "慕斯", "facing": "right"}])
    st = pf.state.to_live_screen_state()

    # ONNX 路径禁买、禁穿，但仍允许卖掉
    assert pf._can_execute_onnx_action(ACT_BUY_START + 2) is False
    assert pf._can_execute_onnx_action(ACT_EQUIP_DPS) is False
    assert pf._can_execute_onnx_action(ACT_EQUIP_TANK) is False
    assert pf._execute_onnx_action(ACT_BUY_START + 2, st, dry_run=False) is None
    assert pf._execute_onnx_action(ACT_EQUIP_DPS, st, dry_run=False) is None
    actor.buy_shop_card.assert_not_called()
    actor.equip_to_board_cell.assert_not_called()

    # AlphaArk 路径禁买、禁穿
    buy_choice = Obj(kind="buy", slot=2, raw={"slot": 2})
    assert pf._execute_alphaark_choice(buy_choice, st, seat=None, dry_run=False) == (False, None)
    eq_seat = Obj(identity=lambda uid: {"slot": 4, "name": "投机骰子"} if uid == 304 else {"cell": (2, 1), "name": "慕斯"})
    eq_choice = Obj(kind="equip", slot=4, raw={"item": 304, "target": 209})
    assert pf._execute_alphaark_choice(eq_choice, st, seat=eq_seat, dry_run=False) == (False, None)
    actor.buy_shop_card.assert_not_called()
    actor.equip_to_board_cell.assert_not_called()


# ── 17. BRAIN-6 / PKT-17: 捕获 AlphaArkOfferFull 调 promo_bench_sale 并重试 ─────

def test_brain6_pkt17_catches_offer_full_sells_bench_and_retries_promo_pick() -> None:
    bench_10 = [{"slot": s, "name": f"干员{s}", "occupied": True} for s in range(10)]
    ev_full = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 7,
            "money": 5,
            "level": 3,
            "hp": 18,
            "map_id": "m01",
            "is_rest_phase": True,
            "in_promo_pick": True,
            "hand_full": True,
            "roster_known": True,
            "bench": bench_10,
            "shop_cards": [
                {"slot": 3, "name": "维什戴尔", "kind": "operator", "price": 0},
                {"slot": 4, "name": "折光", "kind": "operator", "price": 0},
                {"slot": 5, "name": "慕斯", "kind": "operator", "price": 0},
            ],
        },
    )
    src = _ScriptedSource([[ev_full]])
    owner = _make_dummy_owner()
    actor = _make_dummy_actor()
    recorded: list[tuple] = []

    class _OfferFullBrain:
        is_alphaark = True
        _override_locked_fields: set[str] = set()

        def observe(self, _owner, _st):
            return Obj(state={"round": 7, "board": [], "tiles": []})

        def decide(self, _seat, st, **_kw):
            if st.in_promo_pick and st.hand_full:
                raise AlphaArkOfferFull("满员无法直接领取")
            if st.in_promo_pick:
                return Obj(kind="offer", slot=3, label="免费领取 #3「维什戴尔」", raw={"slot": 3})
            return Obj(kind="end", label="结束采购")

        def promo_bench_sale(self, _seat, _st, **_kw):
            return ({"uid": 100, "slot": 0, "name": "干员0"}, Obj(kind="offer", slot=3, label="免费领取 #3「维什戴尔」"))

        def record(self, kind, **kw):
            recorded.append((kind, kw))

    def _sell_ok(slot, **_kw):
        assert slot == 0
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="action_ack",
                payload={
                    "action": "sell",
                    "money": 6,
                    "hand_full": False,
                    "in_promo_pick": True,
                    "bench": bench_10[1:],
                },
            )
        )

    def _buy_ok(slot, **_kw):
        assert slot == 3
        src.push(
            PacketEvent(
                seq=3,
                ts=3.0,
                kind="action_ack",
                payload={
                    "action": "buy",
                    "in_promo_pick": False,
                    "shop_cards": [],
                    "bench": bench_10[1:] + [{"slot": 0, "name": "维什戴尔", "occupied": True}],
                },
            )
        )

    actor.sell_bench_unit.side_effect = _sell_ok
    actor.buy_shop_card.side_effect = _buy_ok

    pf = PacketFastController(src, owner=owner, brain=_OfferFullBrain(), actor=actor, ack_timeout_sec=0.1, poll_interval_sec=0.005)
    res = pf.execute_rest_turn_packet_fast({"mode": "auto", "auto_ready": False})
    assert res["ok"] is True
    assert res["observe_aborted"] is False
    actor.sell_bench_unit.assert_called_once()
    actor.buy_shop_card.assert_called_once()
    assert any(k == "sell" for k, _ in recorded)


# ── 18. BRAIN-7: _pick_equip_target_cell 全满装返回 None ────────────────────────

def test_brain7_pick_equip_target_cell_returns_none_when_all_units_full() -> None:
    pf = PacketFastController(_ScriptedSource())
    pf.state._apply_board_list(
        [
            {"col": 1, "row": 0, "name": "慕斯", "equips": ["盾牌", "长剑"]},
            {"col": 2, "row": 0, "name": "暴躁铁皮", "equips": ["a", "b", "c", "d", "e", "f"]},
        ]
    )
    assert pf._pick_equip_target_cell(ACT_EQUIP_DPS) is None
    assert pf._pick_equip_target_cell(ACT_EQUIP_TANK) is None

    # 暴躁铁皮仅 5 件时仍可继续穿戴第 6 件
    pf.state.board_units[(2, 0)]["equips"] = ["a", "b", "c", "d", "e"]
    assert pf._pick_equip_target_cell(ACT_EQUIP_DPS) == (2, 0)


# ── 19. BRAIN-8 / PKT-7: 卖人过滤召唤物、auto_equip=False、卖最弱装备 ────────────

def test_brain8_pkt7_sell_filters_summons_respects_auto_equip_and_sells_weakest_equip() -> None:
    data_dir = _ROOT / "stronghold_maa" / "data"
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=data_dir)
    actor = _make_dummy_actor()
    geo = Mock()
    geo.equip_slot_point.side_effect = lambda slot, *_a, **_kw: PixelPoint(100 + slot * 10, 600)
    geo.sell_drop_zone.return_value = PixelPoint(900, 650)
    owner = _make_dummy_owner({"auto_equip": False})
    owner.geo = geo
    actor.geo = geo

    pf = PacketFastController(_ScriptedSource(), owner=owner, brain=brain, actor=actor)
    pf.state.round_num = 5
    pf.state.is_rest_phase = True
    pf.state.roster_known = True
    # 0 号位为召唤物，1 号位为未知单位，2 号位为真实已知干员「慕斯」
    op_name = next(iter(brain.env.catalog.operators))
    pf.state._apply_bench_list(
        [
            {"slot": 0, "name": "召唤物#1", "is_summon": True, "occupied": True},
            {"slot": 1, "name": "#9999", "is_summon": False, "occupied": True},
            {"slot": 2, "name": op_name, "is_summon": False, "occupied": True},
        ]
    )
    st = pf.state.to_live_screen_state()

    # ACT_SELL_START + 0 必须卖 2 号槽（与 env.bench[0] 对齐），且 idx=1 不可执行
    assert pf._can_execute_onnx_action(ACT_SELL_START + 0) is True
    assert pf._can_execute_onnx_action(ACT_SELL_START + 1) is False
    rec_sell = pf._execute_onnx_action(ACT_SELL_START + 0, st, dry_run=False)
    assert rec_sell is not None and rec_sell.slot == 2
    actor.sell_bench_unit.assert_called_once_with(2, shop_expanded=True)

    # ACT_SELL_EQUIP 必须按 (elite, tier) 最小选择（槽 0 为 6 阶精锐，槽 3 为低阶普通 -> 卖槽 3）
    equips_sorted = sorted(brain.env.catalog.equipments.values(), key=lambda e: e.tier)
    low_eq, high_eq = equips_sorted[0].name, equips_sorted[-1].name
    assert brain.env.catalog.equipments[low_eq].tier < brain.env.catalog.equipments[high_eq].tier
    pf.state._apply_equip_list(
        [
            {"slot": 0, "name": high_eq, "elite": True, "occupied": True},
            {"slot": 3, "name": low_eq, "elite": False, "occupied": True},
        ]
    )
    rec_eq_sell = pf._execute_onnx_action(ACT_SELL_EQUIP, st, dry_run=False)
    assert rec_eq_sell is not None and rec_eq_sell.slot == 3

    # auto_equip=False 时 ONNX 决策必须屏蔽穿装/卖装动作
    seen_blocked: list[set[int]] = []

    class _EquipWantBrain:
        is_alphaark = False

        def predict_live_action(self, blocked):
            seen_blocked.append(set(blocked))
            return ACT_END_BALANCED, 0.0

    pf.brain = _EquipWantBrain()
    pf.execute_rest_turn_packet_fast({"mode": "auto", "auto_ready": False})
    assert seen_blocked and {ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP}.issubset(seen_blocked[0])


# ── 20. FLOW-3 + V834-2: reset_for_new_match、ui_wait_timeout 校验、观战清理 ────

def test_flow3_v834_2_bridge_reset_ui_gate_validation_and_spectator_cleanup() -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    dec.phase = "spectator"
    dec.decision_active = True
    dec.round_num = 11

    src = _ScriptedSource()
    src._decoder = dec
    owner = _make_dummy_owner()
    bridge = BackgroundPacketBridge(src, owner=owner)
    bridge.pf.state.is_spectating = True
    bridge.pf.state.round_num = 11
    bridge.pf.state.is_battle = True
    bridge.pf.trace.degraded_reason = "observe_aborted_paused"
    bridge._paused_timeout_round = 11
    bridge._observe_abort_count = 3

    # (a) 线程安全 reset_for_new_match 彻底清空状态机与解码器
    bridge.reset_for_new_match()
    assert bridge.pf.state.is_spectating is False
    assert bridge.pf.state.round_num is None
    assert bridge.pf.state.is_battle is False
    assert bridge.pf.trace.degraded_reason == ""
    assert bridge._paused_timeout_round is None
    assert bridge._observe_abort_count == 0
    assert dec.phase == "idle"
    assert dec.decision_active is False

    # (b) check_client_ui_gate 超时兜底绝不盲放行大厅/战斗非休整画面
    bridge.pf.state.round_num = 4
    lobby_img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    vis = Mock()
    vis._custom_ocr_fn = None
    vis.is_rest_ui_ready_fast.return_value = (False, False)
    vis.is_shop_expanded_fast.return_value = False
    vis._has_free_pick_prices.return_value = False
    vis._classic_battle_banner.return_value = False

    now = [100.0]
    assert bridge.check_client_ui_gate(lobby_img, vis, clock_fn=lambda: now[0]) == (False, "waiting_client_rest_ui")
    now[0] = 120.0  # 超过 16s
    assert bridge.check_client_ui_gate(lobby_img, vis, clock_fn=lambda: now[0]) == (False, "ui_wait_timeout_not_rest")

    # 若传 OCR context 且读到确为本回合休整态，则允许兜底放行
    vis.read_state.return_value = LiveScreenState(width=1280, height=720, is_rest_phase=True, is_battle=False, is_ready=False, round_num=4)
    assert bridge.check_client_ui_gate(lobby_img, vis, clock_fn=lambda: now[0], context=object()) == (True, "ui_wait_timeout_fallback")

    # (c) stronghold_proto._on_802 即使 sets 为空也重置 spectator，且 apply_event 在 prev_round=None 时也清 is_spectating
    dec2 = StrongholdBinaryDecoder(catalog=cat)
    dec2.phase = "spectator"
    p802_empty = _build_802_payload(state=1, mode_id="mode_single_20", sets=[])
    evs_802 = dec2.feed_frame(ProtoFrame(ts_ms=5000, dir="s2c", msg=802, data=p802_empty, role="room"))
    assert dec2.phase == "prematch"
    assert len(evs_802) == 1 and evs_802[0][0] == "ban_sync"

    st = PacketMatchState()
    st.is_spectating = True
    st.round_num = None
    st.apply_event(PacketEvent(seq=1, ts=5.0, kind=evs_802[0][0], payload=evs_802[0][1]))
    assert st.is_spectating is False

    # 漏抓 802/300 时，下局 R1 非观战 round_sync 也清 is_spectating
    st.is_spectating = True
    st.round_num = 1
    st.apply_event(PacketEvent(seq=2, ts=6.0, kind="round_sync", payload={"round_num": 1, "is_rest_phase": True, "source_msg": 302}))
    assert st.is_spectating is False


# ── 21. CTRL-7: seed_initial_map/strategy 与安全轮询 load_pending_memory_override ─

def test_ctrl7_seed_initial_map_strategy_and_safe_override_poll() -> None:
    data_dir = _ROOT / "stronghold_maa" / "data"
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=data_dir)
    dec = Obj(map_id="", strategy_id="")
    src = _ScriptedSource()
    src._decoder = dec
    override_calls: list[int] = []

    owner = _make_dummy_owner()
    owner.load_pending_memory_override = lambda: (override_calls.append(1), None)[1]

    bridge = BackgroundPacketBridge(src, owner=owner, brain=brain)
    bridge.seed_initial_map("m01", force=False)
    assert bridge.pf.state.map_id == "m01"
    assert owner.match_map_id == "m01"
    assert dec.map_id == "m01"

    # force=False 不覆盖已有地图，force=True 覆盖启发式旧值
    bridge.seed_initial_map("m03", force=False)
    assert bridge.pf.state.map_id == "m01"
    bridge.seed_initial_map("m03", force=True)
    assert bridge.pf.state.map_id == "m03"
    assert owner.match_map_id == "m03"
    assert brain.env.map_data.map_id == "m03"
    assert dec.map_id == "m03"

    bridge.seed_initial_strategy("band_amiya")
    assert bridge.pf.state.strategy_id == "band_amiya"
    assert owner.match_strategy_id == "band_amiya"
    assert brain.env.strategy_id == "band_amiya"
    assert dec.strategy_id == "band_amiya"

    # 回合入口安全轮询 load_pending_memory_override（且 owner=None 不崩溃）
    bridge.pf.execute_rest_turn_packet_fast({"dry_run": True})
    assert len(override_calls) >= 1

    pf_no_owner = PacketFastController(_ScriptedSource(), owner=None, brain=None)
    assert pf_no_owner._poll_pending_memory_override() is False


# ── 22. V834-1: inspect_target 收店态允许重开商店核验棋盘卖人/位移目标 ───────────

def test_v834_1_inspect_target_opens_closed_shop_for_board_sale_and_move(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_ocr_review.time.sleep", lambda *_: None)
    img = np.ones((720, 1280, 3), dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = img
    ctrl = Mock()
    ctrl.post_screencap.return_value = job

    expanded = [False]
    actor = Mock(ctrl=ctrl, w=1280, h=720, k=1.0, dry_run=False)
    actor.ensure_shop_open.side_effect = lambda _was: expanded.__setitem__(0, True)

    vis = Mock()
    vis.has_detail_panel.return_value = False
    vis.is_rest_ui_ready_fast.side_effect = lambda _im, **_kw: (True, expanded[0])
    vis.is_shop_expanded.side_effect = lambda *_a, **_kw: expanded[0]
    vis.shop_toggle_expanded.side_effect = lambda *_a, **_kw: expanded[0]
    vis.read_equip_replace_cancel.return_value = None
    vis.has_facing_prompt.return_value = False
    vis.read_money.return_value = 5
    vis.same_frame_ocr.side_effect = lambda *_a: nullcontext()
    vis.read_state.return_value = LiveScreenState(width=1280, height=720, round_num=10, is_rest_phase=True)

    owner = _make_dummy_owner()
    owner.vision = vis
    owner.geo = Obj(board_cell_point=lambda *_a, **_kw: PixelPoint(640, 320))
    owner.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading(name="慕斯", kind="operator", confidence=0.98, panel_opened=True)
    )
    trace = Obj(ocr_calls=0, post_action_verify_calls=0, confirm_view_clicks=0)

    target = ReviewTarget(position=(2, 1), name="慕斯", money=5, completed=False, equips=None)
    ok = inspect_target(
        target,
        owner=owner,
        actor=actor,
        context=object(),
        round_num=10,
        trace=trace,
        before_click=lambda: True,
    )
    assert ok is True
    actor.ensure_shop_open.assert_called_once_with(False)
    owner.inspect_point_via_detail.assert_called_once()
    assert owner.inspect_point_via_detail.call_args.kwargs["shop_expanded"] is True


# ── 23. V834-5: execute_reward_decision_packet_fast 重试确认前重选卡片 ───────────

def test_v834_5_reward_decision_retry_repicks_card_before_confirm(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    clicks: list[tuple[int, int]] = []
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame

    src = _ScriptedSource()
    owner = _make_dummy_owner()
    owner.vision = Mock()
    owner.vision.locate_decision_card_by_meta.return_value = {
        "matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"},
        "all_matches": [{"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}],
        "confirm_point": (640, 620),
        "ocr_box_count": 6,
    }

    def _post_click(px: int, py: int):
        clicks.append((px, py))
        # 第 2 次点确认（第 4 次点击）才发回执，模拟首轮选卡被入场动画吞掉
        if len(clicks) == 4:
            src.push(
                PacketEvent(
                    seq=2,
                    ts=2.0,
                    kind="decision_pick",
                    payload={"seat": 1, "opt_idx": 0, "turn_seq": 1, "decision_completed": True},
                )
            )
        w = Mock()
        w.wait.return_value = w
        return w

    controller = Mock()
    controller.post_screencap.return_value = job
    controller.post_click.side_effect = _post_click

    pf = PacketFastController(src, owner=owner, actor=None, poll_interval_sec=0.005)
    pf.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "source_msg": 302,
                "round_num": 5,
                "mode_id": "mode_multi_abyss",
                "my_seat": 1,
                "is_decision_phase": True,
                "decision_event_id": "bounty_test",
                "decision_options": ["opt_0", "opt_1", "opt_2", "opt_3", "opt_4", "opt_5"],
                "decision_order": [1, 2],
                "decision_current_seat": 1,
            },
        )
    )
    res = pf.execute_reward_decision_packet_fast(
        context=object(),
        controller=controller,
        cfg={"decision_click_wait_sec": 0.0, "decision_ack_timeout_sec": 0.02},
    )
    assert res["ok"] is True
    assert clicks == [(300, 300), (640, 620), (300, 300), (640, 620)]


# ── 24. V834-6: run_auto_loop auto_pick_reward 拦截、节流休眠与离线退出 ──────────

def test_v834_6_run_auto_loop_blocks_disabled_reward_sleeps_and_exits_offline() -> None:
    dec_ev = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "source_msg": 302,
            "round_num": 5,
            "mode_id": "mode_multi_abyss",
            "my_seat": 1,
            "is_decision_phase": True,
            "decision_event_id": "ev_1",
            "decision_options": ["opt_0", "opt_1"],
            "decision_order": [1, 2],
            "decision_current_seat": 1,
        },
    )

    # (a) auto_pick_reward=False 时不调用选奖且按 poll_interval_sec 休眠（非 0-sleep 死循环）
    src = _ScriptedSource([[dec_ev]], eof_when_empty=False)
    owner = _make_dummy_owner({"auto_pick_reward": False})
    pf = PacketFastController(src, owner=owner, actor=_make_dummy_actor(), poll_interval_sec=0.02)
    pf.execute_reward_decision_packet_fast = Mock(side_effect=AssertionError("auto_pick_reward=False 不得触发选奖"))
    stop_ev = threading.Event()
    waits: list[float] = []

    class _CountingStop:
        def is_set(self) -> bool:
            return len(waits) >= 3

        def wait(self, sec: float) -> bool:
            waits.append(sec)
            return len(waits) >= 3

    pf.run_auto_loop({"live_wait": True}, stop_event=_CountingStop())  # type: ignore[arg-type]
    assert len(waits) == 3 and all(w == pytest.approx(0.02) for w in waits)
    pf.execute_reward_decision_packet_fast.assert_not_called()

    # (b) 离线回放 context=None 定位 0 命中时不卡死、立即退出
    src_eof = _ScriptedSource([[dec_ev]], eof_when_empty=True)
    owner_ok = _make_dummy_owner({"auto_pick_reward": True})
    owner_ok.vision = Mock()
    owner_ok.vision.locate_decision_card_by_meta.return_value = {"matched": None, "ocr_box_count": 0}
    actor_eof = _make_dummy_actor()
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame
    actor_eof.ctrl = Mock()
    actor_eof.ctrl.post_screencap.return_value = job
    pf_eof = PacketFastController(src_eof, owner=owner_ok, actor=actor_eof, poll_interval_sec=0.01)
    t0 = time.monotonic()
    res = pf_eof.run_auto_loop({"live_wait": True, "context": None}, stop_event=stop_ev)
    assert (time.monotonic() - t0) < 1.0
    assert res["mode"] == "auto"


# ── 25. V834-7: 单回合收店拖动干净帧 (False, False) 跳过盲取消手势 ───────────────

def test_v834_7_wait_ack_skips_overlay_gestures_on_clean_closed_drag_without_context(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    ev1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 5,
            "money": 6,
            "level": 2,
            "hp": 20,
            "is_rest_phase": True,
            "roster_known": True,
            "shop_expanded": False,
            "bench": [{"slot": 9, "name": "慕斯", "occupied": True}],
        },
    )
    src = _ScriptedSource([[ev1]])
    owner = _make_dummy_owner()
    geo = Mock()
    geo.facing_aim_segment.return_value = (PixelPoint(500, 300), PixelPoint(720, 300))
    owner.geo = geo
    actor = _make_dummy_actor()
    actor.geo = geo

    pf = PacketFastController(src, owner=owner, actor=actor, ack_timeout_sec=0.02, poll_interval_sec=0.005)
    pf._consume_events(src.poll_events())
    pf._receipt_context = None  # 原生 mode="single"
    pf._probe_live_frame_ui = Mock(return_value=(False, False))
    pf._prepare_live_action_view = Mock(return_value=True)

    st = pf.state.to_live_screen_state()
    st.shop_expanded = False
    receipt = PendingReceipt(pf.state, "layout", slot=9, target=(2, 1), facing="right", name="慕斯")
    receipt.shop_expanded = False

    retried = []

    def _retry():
        retried.append(1)
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="action_ack",
                payload={"action": "layout", "units": [{"col": 2, "row": 1, "name": "慕斯", "facing": "right"}], "bench": []},
            )
        )

    ok, paused = pf._wait_ack_with_retry(
        1,
        "部署 慕斯->(2,1) right",
        _retry,
        retries=1,
        pause_on_timeout=True,
        on_status=None,
        live_state=st,
        facing_target=(2, 1, "right"),
        receipt=receipt,
    )
    assert ok is True and paused is False
    assert retried == [1]
    actor.aim_on_tile.assert_not_called()
    actor.dismiss_detail_safe.assert_not_called()


# ── 26. V834-9: _on_332 发出 decision_completed=True 同步清 decision_active ─────

def test_v834_9_on_332_clears_decoder_decision_active_when_completed() -> None:
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    p300 = _build_300_payload(
        mode_id="mode_single_20",
        map_id="act3autochess_m01",
        boss_id="boss_1",
        hidden_boss_id="boss_2",
        banned_map={},
        diy_entries=[],
        players=[{"uid": "10001", "seat": 1, "band": "band_bonus", "nick": "P1", "nick_num": "0001"}],
    )
    dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=300, data=p300, role="battle"))
    dec_302 = _build_302_decision_payload(
        receiver_seat=1,
        round_num=3,
        options=[("opt_0", 0), ("opt_1", 0), ("opt_2", 0)],
        order=[(1, 0xFF)],
        event_id="ev_solo",
        phase_deadline_epoch_s=1798006972,
        turn_deadline_epoch_s=1798006950,
        player_count=1,
    )
    dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=302, data=dec_302, role="battle"))
    assert dec.decision_active is True

    # 最终 s2c:332 完成选奖 -> decoder.decision_active 必须立刻清 False
    evs_332 = dec.feed_frame(
        ProtoFrame(
            ts_ms=2500,
            dir="s2c",
            msg=332,
            data=_build_332_payload(seat=1, opt_idx=1, next_deadline_epoch_s=1798006972, turn_seq=1),
            role="battle",
        )
    )
    assert evs_332[0][1]["decision_completed"] is True
    assert dec.decision_active is False

    # 下一帧 302 code=3 到达前的 306 绝不能再把 is_rest_phase 覆写回 False
    p306 = _build_306_payload(
        seat=1,
        hp=20,
        round_num=3,
        level=2,
        gold=8,
        price=5,
        offers=[(0, 2, 0, 0)],
        chars=[(10, 0, [])],
        items=[],
        units=[(10, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    evs_306 = dec.feed_frame(ProtoFrame(ts_ms=2600, dir="s2c", msg=306, data=p306, role="battle"))
    assert evs_306[0][1]["is_decision_phase"] is False
    assert evs_306[0][1]["is_rest_phase"] is True


# ── 27. Coop-Hotfix01: packet_receipts 拟态物质三合一原槽补回确认 ────────────────

def test_hotfix01_mimic_promotion_confirmed_when_slot_refilled_in_same_306() -> None:
    st = PacketMatchState(
        match_epoch=1,
        round_num=12,
        is_rest_phase=True,
        in_promo_pick=False,
        roster_known=True,
        equip_bag={0: {"name": "拟态物质", "tier": 4, "elite": False}},
        board_units={(2, 1): {"name": "慕斯", "elite": False, "is_summon": False, "facing": "right", "equips": []}},
        bench_units={0: {"name": "慕斯", "elite": False, "is_summon": False, "equips": []}},
    )
    receipt = PendingReceipt(st, "equip", slot=0, recipient=(2, 1))
    ev = PacketEvent(seq=10, ts=2.0, kind="equip_sync", payload={"equip_bag": [{"slot": 0, "name": "维式重锤"}]})

    # 同份 306 中：拟态物质消耗并立即在原槽 #0 补回新装备「维式重锤」，且进入晋升选卡 + 2 普通合为 1 精锐
    st_ok = replace(
        st,
        in_promo_pick=True,
        equip_bag={0: {"name": "维式重锤", "tier": 3, "elite": False}},
        board_units={(2, 1): {"name": "慕斯", "elite": True, "is_summon": False, "facing": "right", "equips": []}},
        bench_units={},
    )
    assert receipt.matches(ev, st_ok) is True

    # 负例 1：未进入晋升态 -> False
    assert receipt.matches(ev, replace(st_ok, in_promo_pick=False)) is False
    # 负例 2：拟态物质总数未减少 -> False
    assert receipt.matches(
        ev,
        replace(
            st_ok,
            equip_bag={
                0: {"name": "维式重锤", "tier": 3, "elite": False},
                1: {"name": "拟态物质", "tier": 4, "elite": False},
            },
        ),
    ) is False
    # 负例 3：同名普通/精锐数量变化不是 (-2, +1) -> False
    assert receipt.matches(
        ev,
        replace(
            st_ok,
            bench_units={0: {"name": "慕斯", "elite": False, "is_summon": False, "equips": []}},
        ),
    ) is False
    # 负例 4：非拟态物质在原槽未移除 -> False
    st_other = replace(st, equip_bag={0: {"name": "维式重锤", "tier": 3, "elite": False}})
    r_other = PendingReceipt(st_other, "equip", slot=0, recipient=(2, 1))
    assert r_other.matches(ev, st_ok) is False


# ── 28. Coop-Hotfix01: R14/15 联机首领视角 confirm_boss_rest_camera 调用 ────────

def test_hotfix01_confirm_boss_rest_camera_called_in_probe_and_ui_gate() -> None:
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame

    ctrl = Mock()
    ctrl.post_screencap.return_value = job

    owner = _make_dummy_owner()
    owner.geo = Mock()
    owner.geo.confirm_boss_rest_camera = Mock(return_value=True)
    owner.geo.update_viewport_from_image = Mock()
    owner.geo.bench_shifted_right = Mock(return_value=False)
    owner.geo.board_mirrored = Mock(side_effect=[False, True])
    owner.vision = Mock()
    owner.vision.is_shop_expanded_fast = Mock(return_value=False)
    owner.vision.has_detail_panel = Mock(return_value=False)
    owner.vision.has_ready_button_fast = Mock(return_value=True)
    owner.vision._has_free_pick_prices = Mock(return_value=False)
    owner.vision.find_facing_cancel_button_fast = Mock(return_value=None)

    actor = _make_dummy_actor()
    actor.ctrl = ctrl
    actor.geo = owner.geo

    pf = PacketFastController(_ScriptedSource(), owner=owner, actor=actor)
    pf.state.mode_id = "mode_multi_abyss"
    pf.state.round_num = 14
    pf.state.is_rest_phase = True
    pf.state.is_ready = False
    pf.state.is_battle = False

    # (a) _probe_live_frame_ui 在 R14 联机休整期（即使商店收起）应调 confirm_boss_rest_camera
    shop_exp, detail_open = pf._probe_live_frame_ui()
    assert shop_exp is False and detail_open is False
    owner.geo.confirm_boss_rest_camera.assert_called_once_with(frame, shop_expanded=False)

    # 非 R14/15 不触发
    owner.geo.confirm_boss_rest_camera.reset_mock()
    pf.state.round_num = 13
    pf._probe_live_frame_ui()
    owner.geo.confirm_boss_rest_camera.assert_not_called()

    # (b) BackgroundPacketBridge.check_client_ui_gate 在 R15 联机商店展开态应调 confirm_boss_rest_camera 并输出新文案
    logs: list[str] = []
    bridge = BackgroundPacketBridge(_ScriptedSource(), owner=owner, on_status=logs.append)
    bridge.pf.state.mode_id = "mode_multi_abyss"
    bridge.pf.state.round_num = 15
    bridge.pf.state.is_rest_phase = True
    vis = Mock()
    vis.is_rest_ui_ready_fast = Mock(return_value=(True, True))

    ok, reason = bridge.check_client_ui_gate(frame, vis, k=1.0)
    assert ok is True and reason == "ui_and_shop_ready"
    owner.geo.confirm_boss_rest_camera.assert_called_once_with(frame, shop_expanded=True)
    assert any("装备栏按从左到右定位" in m for m in logs)


# ── 29. Coop-Hotfix01: 联机选奖过场等待宽限、日志去重与延后留样 ─────────────────

def test_hotfix01_coop_decision_wait_grace_dedup_and_deferred_sample(monkeypatch, tmp_path: Path) -> None:
    fake_now = [100.0]
    monkeypatch.setattr("agent.packet_fast.time.monotonic", lambda: fake_now[0])
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)

    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame
    controller = Mock()
    controller.post_screencap.return_value = job

    owner = _make_dummy_owner()
    owner.vision = Mock()
    owner.vision.locate_decision_card_by_meta.return_value = {
        "matched": None,
        "all_matches": [],
        "confirm_point": None,
        "ocr_box_count": 0,
    }
    logs: list[str] = []
    pf = PacketFastController(_ScriptedSource(), owner=owner, actor=None, on_status=logs.append)
    pf.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "source_msg": 302,
                "round_num": 5,
                "mode_id": "mode_multi_abyss",
                "my_seat": 1,
                "is_decision_phase": True,
                "decision_event_id": "bounty_grace",
                "decision_options": ["enemyeffect_1", "enemyeffect_2"],
                "decision_order": [1, 2],
                "decision_turn_seq": 0,
                "decision_current_seat": 1,
            },
        )
    )
    cfg = {"coop_sample_dir": tmp_path, "decision_click_wait_sec": 0.0, "decision_ack_timeout_sec": 0.02}

    # 第 1 次 0 命中（turn_seq=0，处于 8s 过场宽限内）：仅发一次「联机选奖等待」，暂不落盘空帧样本
    r1 = pf.execute_reward_decision_packet_fast(None, controller, cfg)
    assert r1["reason"] == "coop_locate_zero_hits" and r1["sample_dir"] is None
    assert len(logs) == 1 and "[联机选奖等待]" in logs[0]
    assert list(tmp_path.iterdir()) == []

    # 3 秒后仍在 8s 宽限内：静默重读，不刷屏，不落盘
    fake_now[0] = 103.0
    r2 = pf.execute_reward_decision_packet_fast(None, controller, cfg)
    assert r2["reason"] == "coop_locate_zero_hits" and r2["sample_dir"] is None
    assert len(logs) == 1

    # 8.5 秒后超过宽限：升级为一次「联机选卡定位失败」并留存 1 份现场样本
    fake_now[0] = 108.5
    r3 = pf.execute_reward_decision_packet_fast(None, controller, cfg)
    assert r3["reason"] == "coop_locate_zero_hits" and r3["sample_dir"] is not None
    assert len(logs) == 2 and "[联机选卡定位失败]" in logs[1]
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1

    # 10 秒后继续失败：不再重复刷屏
    fake_now[0] = 110.0
    pf.execute_reward_decision_packet_fast(None, controller, cfg)
    assert len(logs) == 2


# ── 30. Coop-Hotfix01: 联机选卡后清旧 confirm_pt、无确认键不误点旧卡面 ──────────

def test_hotfix01_coop_confirm_relocated_and_never_clicks_card_as_confirm(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame

    def _run_case(locate_responses: list[dict[str, Any]], ack_on_click_num: int | None):
        clicks: list[tuple[int, int]] = []
        src = _ScriptedSource()
        owner = _make_dummy_owner()
        idx = [0]

        def _locate(_ctx, _img, tcards, *, coop_mode=False):
            i = min(idx[0], len(locate_responses) - 1)
            idx[0] += 1
            return locate_responses[i]

        owner.vision = Mock()
        owner.vision.locate_decision_card_by_meta.side_effect = _locate

        def _post_click(px: int, py: int):
            clicks.append((px, py))
            if ack_on_click_num is not None and len(clicks) == ack_on_click_num:
                src.push(
                    PacketEvent(
                        seq=2,
                        ts=2.0,
                        kind="decision_pick",
                        payload={"seat": 1, "opt_idx": 0, "turn_seq": 1, "decision_completed": True},
                    )
                )
            w = Mock()
            w.wait.return_value = w
            return w

        ctrl = Mock()
        ctrl.post_screencap.return_value = job
        ctrl.post_click.side_effect = _post_click

        logs: list[str] = []
        pf = PacketFastController(src, owner=owner, actor=None, poll_interval_sec=0.005, on_status=logs.append)
        pf.state.apply_event(
            PacketEvent(
                seq=1,
                ts=1.0,
                kind="round_sync",
                payload={
                    "source_msg": 302,
                    "round_num": 5,
                    "mode_id": "mode_multi_abyss",
                    "my_seat": 1,
                    "is_decision_phase": True,
                    "decision_event_id": "bounty_confirm",
                    "decision_options": ["opt_0", "opt_1"],
                    "decision_order": [1, 2],
                    "decision_current_seat": 1,
                },
            )
        )
        res = pf.execute_reward_decision_packet_fast(
            None,
            ctrl,
            {"decision_click_wait_sec": 0.0, "decision_ack_timeout_sec": 0.02},
        )
        return res, clicks, logs

    # (a) 点击前旧画面有上一张卡的 confirm_point=(100, 620)，点击目标卡后重读到新位置 (820, 410) -> 绝不点旧 (100, 620)
    res_a, clicks_a, logs_a = _run_case(
        [
            {"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": (100, 620), "ocr_box_count": 6},
            {"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": (820, 410), "ocr_box_count": 6},
        ],
        ack_on_click_num=2,
    )
    assert res_a["ok"] is True and res_a["target_matched"] is True
    assert clicks_a == [(300, 300), (820, 410)]
    assert any("已点击确认键 @(820, 410)" in m for m in logs_a)

    # (b) 第 0 轮点卡后未出现确认键（confirm_point=None），不把卡面当确认键误点；第 1 轮重读出现确认键后直接点击确认
    res_b, clicks_b, _ = _run_case(
        [
            {"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": None, "ocr_box_count": 6},
            {"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": None, "ocr_box_count": 6},
            {"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": (820, 410), "ocr_box_count": 6},
        ],
        ack_on_click_num=2,
    )
    assert res_b["ok"] is True
    assert clicks_b == [(300, 300), (820, 410)]

    # (c) 两轮均未出现确认键：全程只点 1 次卡面，绝不拿旧卡面坐标当确认键二次点击
    res_c, clicks_c, _ = _run_case(
        [{"matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"}, "confirm_point": None, "ocr_box_count": 6}],
        ack_on_click_num=None,
    )
    assert res_c["ok"] is False and res_c["reason"] == "decision_ack_timeout"
    assert clicks_c == [(300, 300)]


# ── 31. Coop-Hotfix01: 联机实选核实（区分未核实、偏差与命中） ───────────────────

def test_hotfix01_coop_decision_result_unknown_and_mismatch(monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda *_: None)
    frame = np.full((720, 1280, 3), 50, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = frame

    def _run_with_ack(ack_event: PacketEvent):
        src = _ScriptedSource()
        owner = _make_dummy_owner()
        owner.vision = Mock()
        owner.vision.locate_decision_card_by_meta.return_value = {
            "matched": {"opt_idx": 0, "tap_point": (300, 300), "match_mode": "exact"},
            "confirm_point": (640, 620),
            "ocr_box_count": 6,
        }
        clicks: list[tuple[int, int]] = []

        def _post_click(px: int, py: int):
            clicks.append((px, py))
            if len(clicks) == 2:
                src.push(ack_event)
            w = Mock()
            w.wait.return_value = w
            return w

        ctrl = Mock()
        ctrl.post_screencap.return_value = job
        ctrl.post_click.side_effect = _post_click
        logs: list[str] = []
        pf = PacketFastController(src, owner=owner, actor=None, poll_interval_sec=0.005, on_status=logs.append)
        pf.state.apply_event(
            PacketEvent(
                seq=1,
                ts=1.0,
                kind="round_sync",
                payload={
                    "source_msg": 302,
                    "round_num": 5,
                    "mode_id": "mode_multi_abyss",
                    "my_seat": 1,
                    "is_decision_phase": True,
                    "decision_event_id": "bounty_verify",
                    "decision_options": ["opt_0", "opt_1", "opt_2"],
                    "decision_order": [1, 2],
                    "decision_current_seat": 1,
                },
            )
        )
        res = pf.execute_reward_decision_packet_fast(
            None,
            ctrl,
            {"decision_click_wait_sec": 0.0, "decision_ack_timeout_sec": 0.05},
        )
        return res, logs

    # (a) 轮选推进到队友或结束，但未看到本机选卡记录 -> decision_result_unknown（不臆断命中目标卡）
    res_unk, logs_unk = _run_with_ack(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="decision_pick",
            payload={"seat": 2, "opt_idx": 1, "turn_seq": 1, "decision_current_seat": 2, "decision_completed": False},
        )
    )
    assert res_unk["ok"] is False
    assert res_unk["reason"] == "decision_result_unknown"
    assert res_unk["ack_confirmed"] is False
    assert res_unk["target_matched"] is None
    assert res_unk["attempted_opt_idx"] == 0
    assert any("[抓包选奖未核实]" in m for m in logs_unk)

    # (b) 本机实选与目标不一致（目标 #0，实选 #2）-> ok=True, opt_idx=2, target_matched=False 并记录偏差日志
    res_mis, logs_mis = _run_with_ack(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="decision_pick",
            payload={"seat": 1, "opt_idx": 2, "turn_seq": 1, "decision_completed": True},
        )
    )
    assert res_mis["ok"] is True
    assert res_mis["opt_idx"] == 2
    assert res_mis["attempted_opt_idx"] == 0
    assert res_mis["target_matched"] is False
    assert any("[抓包选奖偏差]" in m for m in logs_mis)
