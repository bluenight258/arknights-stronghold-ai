"""纯被动抓包层（packet_capture.py）与抓包快速状态机（packet_fast.py）回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Any

import pytest

from agent.onnx_brain import ACT_END_BALANCED, OnnxStrongholdBrain
from agent.packet_capture import (
    DEFAULT_CAPTURE_PORTS_SPEC,
    LINKTYPE_ETHERNET,
    LINKTYPE_LINUX_SLL,
    LINKTYPE_NULL,
    LINKTYPE_RAW,
    JsonlReplaySource,
    LocalPlaintextBridgeSource,
    PacketEvent,
    PacketIngestStatus,
    PacketSource,
    PassiveSocketSnifferSource,
    PcapReplaySource,
    StrongholdCatalogMapper,
    audit_passive_capture_safety,
    classify_wire_payload,
    create_packet_source,
    find_native_capturer,
    ports_to_bpf_filter,
    probe_live_capture_environment,
    signal_active_live_capture_stop,
)
from agent.packet_fast import ACT_REFRESH, PacketFastController, PacketMatchState


# ── PCAP / PCAPNG 二进制构造辅助（纯标准库，用于离线环回与分段测试） ───────────────────

def _ip_checksum(hdr: bytes) -> int:
    if len(hdr) % 2 == 1:
        hdr += b"\x00"
    total = sum(struct.unpack("!%dH" % (len(hdr) // 2), hdr))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return total ^ 0xFFFF


def _build_ipv4_tcp(src_ip: str, dst_ip: str, sport: int, dport: int, seq: int, payload: bytes) -> bytes:
    tcp_hdr = struct.pack("!HHIIHHHH", sport, dport, seq, 1, 0x5018, 65535, 0, 0)
    total_len = 20 + len(tcp_hdr) + len(payload)
    pseudo_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        1,
        0,
        64,
        6,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    csum = _ip_checksum(pseudo_hdr)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        1,
        0,
        64,
        6,
        csum,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return ip_hdr + tcp_hdr + payload


def _build_ipv4_udp(src_ip: str, dst_ip: str, sport: int, dport: int, payload: bytes) -> bytes:
    ulen = 8 + len(payload)
    udp_hdr = struct.pack("!HHHH", sport, dport, ulen, 0)
    total_len = 20 + ulen
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        2,
        0,
        64,
        17,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return ip_hdr + udp_hdr + payload


def _wrap_link_frame(ip_pkt: bytes, linktype: int, *, vlan_tag: bool = False) -> bytes:
    if linktype == LINKTYPE_NULL:
        return struct.pack("<I", 2) + ip_pkt  # AF_INET = 2
    if linktype == LINKTYPE_ETHERNET:
        dst = b"\x00\x11\x22\x33\x44\x55"
        src = b"\x66\x77\x88\x99\xaa\xbb"
        if vlan_tag:
            return dst + src + struct.pack("!HH", 0x8100, 100) + struct.pack("!H", 0x0800) + ip_pkt
        return dst + src + struct.pack("!H", 0x0800) + ip_pkt
    if linktype == LINKTYPE_RAW:
        return ip_pkt
    if linktype == LINKTYPE_LINUX_SLL:
        return struct.pack("!HHH8sH", 0, 1, 6, b"\x00" * 8, 0x0800) + ip_pkt
    raise ValueError(f"unsupported linktype {linktype}")


def _build_pcap_bytes(linktype: int, frames: list[tuple[float, bytes]]) -> bytes:
    ghdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, linktype)
    chunks = [ghdr]
    for ts, frame in frames:
        sec = int(ts)
        usec = int((ts - sec) * 1_000_000)
        chunks.append(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
        chunks.append(frame)
    return b"".join(chunks)


def _build_pcapng_bytes(linktype: int, frames: list[tuple[float, bytes]]) -> bytes:
    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    # SHB
    shb_body = struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1)
    shb_len = 12 + len(shb_body)
    shb = struct.pack("<II", 0x0A0D0D0A, shb_len) + shb_body + struct.pack("<I", shb_len)

    # IDB
    idb_body = struct.pack("<HHI", linktype, 0, 65535)
    idb_len = 12 + len(idb_body)
    idb = struct.pack("<II", 0x00000001, idb_len) + idb_body + struct.pack("<I", idb_len)

    out = [shb, idb]
    for ts, frame in frames:
        ts_us = int(ts * 1_000_000)
        ts_hi = (ts_us >> 32) & 0xFFFFFFFF
        ts_lo = ts_us & 0xFFFFFFFF
        padded = _pad4(frame)
        epb_body = struct.pack("<IIIII", 0, ts_hi, ts_lo, len(frame), len(frame)) + padded
        epb_len = 12 + len(epb_body)
        out.append(struct.pack("<II", 0x00000006, epb_len) + epb_body + struct.pack("<I", epb_len))
    return b"".join(out)


def _build_ws_masked_frame(payload: bytes) -> bytes:
    mask = b"\x12\x34\x56\x78"
    n = len(payload)
    if n < 126:
        hdr = bytes([0x81, 0x80 | n])
    elif n < 65536:
        hdr = bytes([0x81, 0x80 | 126]) + struct.pack("!H", n)
    else:
        hdr = bytes([0x81, 0x80 | 127]) + struct.pack("!Q", n)
    masked = bytes(payload[i] ^ mask[i % 4] for i in range(n))
    return hdr + mask + masked


class _DummyActor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.history: list[Any] = []
        self.dry_run = False

    def buy_shop_card(self, slot: int, **kwargs: Any) -> None:
        self.calls.append(("buy_shop_card", slot, kwargs))

    def sell_bench_unit(self, bench_idx: int, **kwargs: Any) -> None:
        self.calls.append(("sell_bench_unit", bench_idx, kwargs))

    def sell_board_unit(self, col: int, row: int, **kwargs: Any) -> None:
        self.calls.append(("sell_board_unit", (col, row), kwargs))

    def upgrade_shop(self, **kwargs: Any) -> None:
        self.calls.append(("upgrade_shop", kwargs))

    def refresh_shop(self, **kwargs: Any) -> None:
        self.calls.append(("refresh_shop", kwargs))

    def toggle_freeze(self, **kwargs: Any) -> None:
        self.calls.append(("toggle_freeze", kwargs))

    def equip_to_board_cell(self, eq_idx: int, col: int, row: int, **kwargs: Any) -> None:
        self.calls.append(("equip_to_board_cell", eq_idx, col, row))

    def equip_to_pixel(self, eq_idx: int, target_pt: Any, **kwargs: Any) -> None:
        self.calls.append(("equip_to_pixel", eq_idx))

    def deploy_from_bench(self, bench_idx: int, col: int, row: int, facing: str, **kwargs: Any) -> None:
        self.calls.append(("deploy_from_bench", bench_idx, col, row, facing))

    def recall_from_board(self, col: int, row: int, to_bench: int, **kwargs: Any) -> None:
        self.calls.append(("recall_from_board", col, row, to_bench))

    def click_ready(self) -> None:
        self.calls.append(("click_ready",))


class _ScriptedPacketSource(PacketSource):
    source_kind = "replay_jsonl"

    def __init__(self, batches: list[list[PacketEvent]], *, status_state: str = "active_plaintext"):
        self._batches = list(batches)
        self._idx = 0
        self._status_state = status_state
        self._events_seen = 0

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        del timeout
        if self._idx >= len(self._batches):
            return []
        batch = self._batches[self._idx]
        self._idx += 1
        self._events_seen += len(batch)
        return list(batch)

    def is_eof(self) -> bool:
        return self._idx >= len(self._batches)

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._status_state,
            source_kind=self.source_kind,
            packets_seen=self._events_seen,
            plaintext_events=self._events_seen,
            encrypted_packets=1 if self._status_state == "encrypted_tls_unreadable" else 0,
            fallback_recommended=self._status_state in ("encrypted_tls_unreadable", "unsupported_binary_protocol"),
        )


def _sample_events_jsonl(tmp_path: Path) -> Path:
    fp = tmp_path / "match_sample.jsonl"
    rows = [
        {
            "kind": "ban_sync",
            "ts": 100.1,
            "payload": {
                "stageId": "act3autochess_m01",
                "banned_core": ["egirShip", "乌萨斯"],
                "banned_add": ["精准"],
            },
        },
        {
            "kind": "strategy_pick",
            "ts": 100.2,
            "payload": {"strategy_id": "二重奏", "hp": 18},
        },
        {
            "kind": "round_sync",
            "ts": 100.5,
            "payload": {
                "round": 6,
                "money": 12,
                "level": 4,
                "hp": 16,
                "upgrade_cost": 4,
                "refresh_cost": 2,
                "free_refreshes": 1,
                "frozen": False,
                "deploy_cap": 6,
                "covenant_layers": {"维多利亚": 9, "yanShip": 4},
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": [
                    {"slot": 0, "charId": "char_103_angel", "price": 3},
                    {"slot": 1, "name": "慕斯", "kind": "operator", "price": 2},
                    {"slot": 2, "itemId": "chess_item_1_01_e_a", "kind": "equipment", "price": 1},
                ],
                "units": [
                    {
                        "col": 2,
                        "row": 0,
                        "name": "慕斯",
                        "elite": True,
                        "facing": "right",
                        "equips": ["维式重锤"],
                    },
                    {
                        "col": 1,
                        "row": 0,
                        "charId": "char_103_angel",
                        "elite": False,
                        "facing": "down",
                    },
                ],
                "bench": [
                    {"slot": 0, "name": "折桠", "elite": False},
                ],
                "equip_bag": [
                    {"slot": 0, "name": "坚守盾牌", "elite": False},
                ],
            },
        },
    ]
    fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return fp


def _make_controller(tmp_path: Path):
    from agent.main import StrongholdAgentController

    dbg = tmp_path / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    return StrongholdAgentController(
        preview_path=dbg / "last_self_check.png",
        control_path=dbg / "manual_control.json",
        state_path=dbg / "ai_memory_state.json",
        override_path=dbg / "memory_override.json",
        preset_path=tmp_path / "presets" / "custom_presets.json",
    )


# ── 测试用例 ─────────────────────────────────────────────────────────────────

def test_catalog_mapper_bidirectional_ids() -> None:
    mapper = StrongholdCatalogMapper()
    assert mapper.normalize_operator("char_103_angel")[0] == "能天使"
    assert mapper.normalize_operator("慕斯")[0] == "慕斯"
    assert mapper.normalize_map("act3autochess_m01") == "m01"
    assert mapper.normalize_map("act4autochess_m15") == "m15"
    assert mapper.normalize_strategy("二重奏") == "band_bonus"
    assert mapper.normalize_covenant("egirShip") == "阿戈尔"


def test_jsonl_replay_and_controller_projection(tmp_path: Path) -> None:
    fp = _sample_events_jsonl(tmp_path)
    src = create_packet_source(f"replay://{fp}")
    assert isinstance(src, JsonlReplaySource)

    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)

    # 间谍拦截：抓包模式下绝不可调用详情点击与 OCR
    spy_calls: list[str] = []
    owner.inspect_point_via_detail = lambda *a, **kw: spy_calls.append("inspect_point")  # type: ignore[method-assign]
    owner._inspect_equip_slot_via_detail = lambda *a, **kw: spy_calls.append("inspect_equip")  # type: ignore[method-assign]
    owner.vision.read_state = lambda *a, **kw: spy_calls.append("read_state")  # type: ignore[method-assign]

    pfc = PacketFastController(src, owner=owner, brain=brain)
    res = pfc.run_check_or_dry(dry_run=True)

    assert res["ok"] is True
    assert res["round"] == 6
    assert res["money"] == 12
    assert res["level"] == 4
    assert res["hp"] == 16
    assert res["board_count"] == 2
    assert res["bench_count"] == 1
    assert res["shop_count"] == 3
    assert spy_calls == []
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0
    assert pfc.trace.ocr_calls == 0

    # 校验 StrongholdAgentController 权威账本完整投影
    assert owner.match_map_id == "m01"
    assert owner.match_strategy_id == "band_bonus"
    assert "阿戈尔" in owner.match_banned_core
    assert "乌萨斯" in owner.match_banned_core
    assert owner.board_unit_records[(2, 0)] == "慕斯"
    assert owner.board_unit_records[(1, 0)] == "能天使"
    assert owner.board_unit_meta[(2, 0)]["confidence"] == 1.0
    assert owner.board_unit_meta[(2, 0)]["uncertain"] is False
    assert owner.board_unit_meta[(2, 0)]["inspect_status"] == "confirmed"
    assert owner.board_unit_meta[(2, 0)]["elite"] is True
    assert owner.board_unit_meta[(2, 0)]["equips"] == ["维式重锤"]
    assert owner.live_bench_slots == [(0, "折桠")]
    assert owner._inspected_equip_cache[0].name == "坚守盾牌"
    assert owner._equip_inspect_status[0] == "confirmed"
    assert owner._last_live_state is not None
    assert owner._last_live_state.shop_cards[0].name == "能天使"
    assert owner._last_live_state.shop_cards[0].confidence == 1.0
    assert owner._last_live_state.shop_cards[0].uncertain is False
    assert owner._last_live_state.shop_cards[0].inspect_status == "confirmed"

    # 校验原子落盘快照
    snap = json.loads(owner._state_path.read_text(encoding="utf-8"))
    assert snap["match"]["map_id"] == "m01"
    assert snap["ocr"]["round"] == 6
    assert snap["ocr"]["money"] == 12
    assert snap["board"]["named_count"] == 2
    assert len(brain.env.board) == 2
    assert len(brain.env.bench) == 1
    assert len(brain.env.equip_bag) == 1


def test_alphaark_brain_compatibility_with_projected_ledgers(tmp_path: Path) -> None:
    from agent.alphaark_policy import AlphaArkBrain

    class _StubRunner:
        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯", "折桠", "能天使"], "items": ["维式重锤", "坚守盾牌"]}
            if op == "rank":
                return {"ranked": [{"kind": "end", "logit": 1.0}]}
            if op == "layout":
                board = payload.get("board", [])
                return {
                    "plan": [
                        {"uid": u["uid"], "cell": u["cell"], "dir": u["dir"]}
                        for u in board
                    ]
                }
            raise AssertionError(f"unexpected op {op}")

    fp = _sample_events_jsonl(tmp_path)
    src = create_packet_source(f"replay://{fp}")
    owner = _make_controller(tmp_path)
    aa_brain = AlphaArkBrain(data_dir=owner.data_dir, runner=_StubRunner())

    pfc = PacketFastController(src, owner=owner, brain=aa_brain)
    pfc.source.open()
    events = pfc.source.poll_events()
    pfc._consume_events(events)
    st = pfc.project_to_controller(phase="AlphaArk抓包对齐", save_snapshot=True, refresh_advisor=False)

    # 模拟未入 Chess 表的能天使改成官方收录干员以验证 AlphaArkBrain.observe 零阻塞通过
    owner.board_unit_records.pop((1, 0), None)
    owner.board_unit_meta.pop((1, 0), None)
    owner.occupied_board_cells.discard((1, 0))
    st.shop_cards[0].name = "慕斯"
    aa_brain.sync_live_state(st, map_id="m01")
    seat = aa_brain.observe(owner, st)
    assert seat.state["round"] == 6
    assert seat.state["money"] == 12
    assert len(seat.state["board"]) == 1
    assert seat.state["board"][0]["name"] == "慕斯"
    assert len(seat.state["bench"]) == 1
    assert len(seat.state["bag"]) == 1


def test_local_http_tap_and_run_auto_loop_battle_wait(tmp_path: Path) -> None:
    src = LocalPlaintextBridgeSource("http_tap://127.0.0.1:0")
    src.open()
    try:
        assert src.bound_port > 0
        body = json.dumps(
            {
                "kind": "round_sync",
                "payload": {"round": 2, "money": 6, "level": 2, "hp": 25, "map_id": "m01"},
            }
        ).encode("utf-8")
        req = (
            f"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii")
            + body
        )
        cli = socket.create_connection(("127.0.0.1", src.bound_port), timeout=1.0)
        try:
            cli.sendall(req)
        finally:
            cli.close()
        events = []
        for _ in range(5):
            events.extend(src.poll_events(timeout=0.05))
            if events:
                break
        assert len(events) == 1
        assert events[0].payload["round"] == 2
        assert src.status().state == "active_plaintext"
    finally:
        src.close()

    # 测试 single 模式不在就绪前点击 ready
    ev_r1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 1, "money": 4, "level": 1, "hp": 25, "map_id": "m01", "is_rest_phase": True},
    )
    src_single = _ScriptedPacketSource([[ev_r1]])
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src_single, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.1, poll_interval_sec=0.01)
    res_single = pfc.execute_rest_turn_packet_fast({"mode": "single", "dry_run": False, "auto_ready": True})
    assert res_single["ready_clicked"] is False
    assert ("click_ready",) not in actor.calls
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0
    assert pfc.trace.ocr_calls == 0


def test_ws_bridge_handshake_and_run_auto_loop(tmp_path: Path) -> None:
    ws_src = LocalPlaintextBridgeSource("ws://127.0.0.1:0/live")
    ws_src.open()
    try:
        cli = socket.create_connection(("127.0.0.1", ws_src.bound_port), timeout=1.0)
        cli.settimeout(1.0)
        try:
            handshake = (
                "GET /live HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            cli.sendall(handshake)
            # 服务端轮询受理连接并完成 101 握手
            for _ in range(5):
                ws_src.poll_events(timeout=0.02)
            resp = cli.recv(1024)
            assert b"101 Switching Protocols" in resp
            frame = _build_ws_masked_frame(
                json.dumps({"kind": "round_sync", "payload": {"round": 7, "money": 10, "level": 4, "hp": 19}}).encode("utf-8")
            )
            cli.sendall(frame)
        finally:
            cli.close()
        evs = []
        for _ in range(5):
            evs.extend(ws_src.poll_events(timeout=0.02))
            if evs:
                break
        assert len(evs) == 1
        assert evs[0].payload["round"] == 7
    finally:
        ws_src.close()

    # run_auto_loop 跨回合 battle_wait 推进验证
    ev_r1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 1, "money": 4, "level": 1, "hp": 25, "map_id": "m01", "is_rest_phase": True},
    )
    ev_battle = PacketEvent(seq=2, ts=1.1, kind="battle_start", payload={"round": 1})
    ev_r2 = PacketEvent(
        seq=3,
        ts=2.0,
        kind="round_sync",
        payload={"round": 2, "money": 6, "level": 2, "hp": 25, "map_id": "m01", "is_rest_phase": True},
    )
    src_auto = _ScriptedPacketSource([[ev_r1], [ev_battle], [ev_r2]])
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src_auto, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.2, poll_interval_sec=0.01)
    auto_res = pfc.run_auto_loop({"dry_run": True, "max_actions_per_round": 1, "battle_wait_timeout_sec": 0.5}, max_rounds=2)
    assert auto_res["ok"] is True
    assert len(auto_res["turns"]) == 2
    assert pfc.state.round_num == 2
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0
    assert pfc.trace.ocr_calls == 0


@pytest.mark.parametrize("linktype", [LINKTYPE_NULL, LINKTYPE_RAW, LINKTYPE_LINUX_SLL])
def test_pcap_replay_linktypes_and_tcp_out_of_order_reassembly(tmp_path: Path, linktype: int) -> None:
    ev1 = json.dumps(
        {
            "kind": "round_sync",
            "payload": {
                "round": 4,
                "money": 9,
                "level": 3,
                "hp": 20,
                "map_id": "m03",
                "shop_cards": [{"slot": 0, "name": "慕斯", "price": 2}],
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")
    ev2 = json.dumps(
        {
            "kind": "board_sync",
            "payload": {
                "units": [{"col": 3, "row": 2, "name": "慕斯", "elite": False, "facing": "left"}]
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")

    # 构造 HTTP Chunked + 乱序 TCP 分段
    http_body = ev1 + b"\n"
    http_pkt = (
        f"POST /stronghold HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(http_body)}\r\n\r\n".encode("ascii")
        + http_body
        + f"POST /stronghold HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(ev2)}\r\n\r\n".encode("ascii")
        + ev2
    )
    split_at = len(http_pkt) // 2
    seg1 = _build_ipv4_tcp("127.0.0.1", "127.0.0.1", 50001, 19850, 1000, http_pkt[:split_at])
    seg2 = _build_ipv4_tcp("127.0.0.1", "127.0.0.1", 50001, 19850, 1000 + split_at, http_pkt[split_at:])

    # 故意倒序写入 seg2 再写入 seg1，检验 TCP 序列号重组
    pcap_bytes = _build_pcap_bytes(
        linktype,
        [
            (1000.1, _wrap_link_frame(seg2, linktype)),
            (1000.2, _wrap_link_frame(seg1, linktype)),
        ],
    )
    pcap_path = tmp_path / f"loopback_{linktype}.pcap"
    pcap_path.write_bytes(pcap_bytes)

    src = create_packet_source(f"pcap://{pcap_path}")
    assert isinstance(src, PcapReplaySource)
    events = src.poll_events()
    assert len(events) == 2
    assert events[0].kind == "round_sync"
    assert events[0].payload["round"] == 4
    assert events[0].payload["map_id"] == "m03"
    assert events[1].kind == "board_sync"
    assert events[1].payload["units"][0]["name"] == "慕斯"
    assert src.status().state == "active_plaintext"


def test_pcapng_ethernet_vlan_and_websocket_frames(tmp_path: Path) -> None:
    msg = json.dumps(
        {
            "kind": "round_sync",
            "payload": {"round": 8, "money": 15, "level": 5, "hp": 14, "map_id": "m05"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    ws_wire = _build_ws_masked_frame(msg)
    tcp_pkt = _build_ipv4_tcp("10.0.0.2", "10.0.0.1", 44123, 19850, 500, ws_wire)
    eth_frame = _wrap_link_frame(tcp_pkt, LINKTYPE_ETHERNET, vlan_tag=True)
    ng_bytes = _build_pcapng_bytes(LINKTYPE_ETHERNET, [(2000.5, eth_frame)])

    ng_path = tmp_path / "capture_vlan_ws.pcapng"
    ng_path.write_bytes(ng_bytes)

    src = create_packet_source(f"pcap://{ng_path}")
    events = src.poll_events()
    assert len(events) == 1
    assert events[0].payload["round"] == 8
    assert events[0].payload["money"] == 15
    assert events[0].payload["map_id"] == "m05"


def test_local_plaintext_udp_bridge_live_capture(tmp_path: Path) -> None:
    src = LocalPlaintextBridgeSource("udp://127.0.0.1:0")
    src.open()
    try:
        assert src.bound_port > 0
        assert src.status().state == "listening"
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            pkt = json.dumps(
                {
                    "kind": "round_sync",
                    "payload": {"round": 3, "money": 7, "level": 2, "hp": 25},
                }
            ).encode("utf-8")
            sender.sendto(pkt, ("127.0.0.1", src.bound_port))
        finally:
            sender.close()

        events = src.poll_events(timeout=0.5)
        assert len(events) == 1
        assert events[0].payload["round"] == 3
        assert src.status().state == "active_plaintext"
        assert src.status().plaintext_events == 1
    finally:
        src.close()


def test_tls_encrypted_and_binary_streams_trigger_honest_fallback(tmp_path: Path) -> None:
    tls_client_hello = b"\x16\x03\x01\x00\x2a" + b"\x01\x00\x00\x26\x03\x03" + b"\xaa" * 36
    assert classify_wire_payload(tls_client_hello) == "tls_encrypted"
    assert classify_wire_payload(b"\x89PNG\r\n\x1a\n\xff\x00\xfe\x11") == "unsupported_binary"
    assert classify_wire_payload(b'{"round": 1}') == "plaintext_json"

    tcp_tls = _build_ipv4_tcp("127.0.0.1", "127.0.0.1", 55000, 443, 1, tls_client_hello)
    pcap_tls = _build_pcap_bytes(LINKTYPE_NULL, [(10.0, _wrap_link_frame(tcp_tls, LINKTYPE_NULL))])
    tls_path = tmp_path / "tls_traffic.pcap"
    tls_path.write_bytes(pcap_tls)

    src = create_packet_source(f"pcap://{tls_path}")
    owner = _make_controller(tmp_path)
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, actor=actor)
    res = pfc.execute_rest_turn_packet_fast({"dry_run": False})

    assert res["ok"] is False
    assert res["degraded"] is True
    assert res["degraded_reason"] == "encrypted_tls_unreadable"
    assert res["packet_status"]["state"] == "encrypted_tls_unreadable"
    assert res["packet_status"]["fallback_recommended"] is True
    assert res["packet_status"]["encrypted_packets"] >= 1
    assert actor.calls == []


def test_passive_sniffer_honest_privilege_and_driver_states() -> None:
    src_no_admin = create_packet_source(
        "passive://loopback:19850",
        is_admin_fn=lambda: False,
        has_npcap_fn=lambda: True,
    )
    assert isinstance(src_no_admin, PassiveSocketSnifferSource)
    src_no_admin.open()
    st1 = src_no_admin.status()
    assert st1.state == "permission_denied_admin_required"
    assert st1.fallback_recommended is True

    src_no_npcap = create_packet_source(
        "passive://loopback:19850",
        is_admin_fn=lambda: True,
        has_npcap_fn=lambda: False,
    )
    src_no_npcap.open()
    st2 = src_no_npcap.status()
    assert st2.state == "npcap_unavailable"
    assert st2.fallback_recommended is True


def test_advisor_loop_zero_touches_and_realtime_updates(tmp_path: Path) -> None:
    ev1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 5, "money": 8, "level": 3, "hp": 22, "map_id": "m01", "is_rest_phase": True},
    )
    ev2 = PacketEvent(
        seq=2,
        ts=1.5,
        kind="board_sync",
        payload={"units": [{"col": 2, "row": 1, "name": "慕斯", "elite": False, "facing": "right"}]},
    )
    src = _ScriptedPacketSource([[ev1], [ev2]])
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, poll_interval_sec=0.01)

    updates: list[dict[str, Any]] = []
    res = pfc.run_advisor_loop(max_ticks=4, exit_on_eof=True, on_update=updates.append)

    assert res["ok"] is True
    assert len(updates) == 2
    assert actor.calls == []
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0
    assert pfc.trace.ocr_calls == 0
    assert pfc.trace.packet_events_processed == 2


def test_execute_rest_turn_packet_fast_ack_gate_and_timeout(tmp_path: Path) -> None:
    # 1. 有正常 action_ack 推进并最终在 auto 下就绪
    ev_init = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 1,
            "money": 4,
            "level": 1,
            "hp": 25,
            "map_id": "m01",
            "is_rest_phase": True,
            "shop_expanded": True,
            "shop_cards": [{"slot": 2, "name": "慕斯", "kind": "operator", "price": 2}],
        },
    )
    ev_ack_1 = PacketEvent(
        seq=2,
        ts=1.1,
        kind="action_ack",
        payload={
            "action": "buy",
            "money": 2,
            "shop_cards": [{"slot": 2, "name": "", "bought": True}],
            "bench": [{"slot": 0, "name": "慕斯", "elite": False}],
        },
    )
    ev_ack_ready = PacketEvent(
        seq=3,
        ts=1.2,
        kind="action_ack",
        payload={"action": "ready", "is_ready": True, "is_rest_phase": False},
    )

    src_ok = _ScriptedPacketSource([[ev_init], [ev_ack_1], [ev_ack_ready]])
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc_ok = PacketFastController(src_ok, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.2, poll_interval_sec=0.01)

    res_ok = pfc_ok.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": True, "max_actions_per_round": 2})
    assert res_ok["trace"]["confirm_view_clicks"] == 0
    assert res_ok["trace"]["post_action_verify_calls"] == 0
    assert res_ok["trace"]["ocr_calls"] == 0
    assert res_ok["trace"]["actions_executed"] >= 1

    # 2. 缺失 action_ack 时超时立即停手保护（绝不点击 ready）
    src_timeout = _ScriptedPacketSource([[ev_init]])
    actor_to = _DummyActor()
    pfc_to = PacketFastController(
        src_timeout,
        owner=owner,
        brain=brain,
        actor=actor_to,
        ack_timeout_sec=0.05,
        poll_interval_sec=0.01,
    )
    # 覆写 is_eof 使之模拟实时流阻塞等待 ACK 超时
    src_timeout.is_eof = lambda: False  # type: ignore[method-assign]
    res_to = pfc_to.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": True, "max_actions_per_round": 3})
    assert res_to["trace"]["actions_executed"] > 0
    assert res_to["ok"] is False
    assert res_to["degraded_reason"] == "ack_timeout"
    assert res_to["trace"]["ack_timeouts"] == 1
    assert res_to["ready_clicked"] is False


def test_alphaark_packet_fast_executes_field_equip_bench_sell_link_and_blocks_spin(tmp_path: Path) -> None:
    from agent.alphaark_policy import AlphaArkBrain

    class _SeqAlphaRunner:
        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯", "折桠"], "items": ["维式重锤", "坚守盾牌"]}
            if op == "layout":
                board = payload.get("board", [])
                if payload.get("field_uid") is not None:
                    return {"plan": [{"uid": payload["field_uid"], "cell": [3, 0], "dir": "right"}]}
                return {"plan": [{"uid": u["uid"], "cell": u["cell"], "dir": u["dir"]} for u in board]}
            if op == "rank":
                bench_uids = [b["uid"] for b in payload.get("bench", [])]
                board_uids = [b["uid"] for b in payload.get("board", [])]
                bag_uids = [g["uid"] for g in payload.get("bag", [])]
                steps = int(payload.get("steps", 0))
                links = payload.get("links") or []
                if steps == 0 and bench_uids:
                    return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "field", "uid": bench_uids[0], "logit": 2.0}]}
                if bag_uids and board_uids:
                    return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "equip", "item": bag_uids[0], "target": board_uids[0], "logit": 1.8}]}
                if len(board_uids) >= 2 and not links:
                    return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "link", "source": board_uids[0], "target": board_uids[1], "logit": 1.5}]}
                if len(board_uids) >= 2 and links:
                    return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "bench", "uid": board_uids[1], "logit": 1.4}]}
                if steps > 0 and bench_uids:
                    return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "sell", "uid": bench_uids[0], "logit": 1.2}]}
                return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "end", "logit": 1.0}]}
            raise AssertionError(f"unexpected op {op}")

    ev0 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 4,
            "money": 10,
            "level": 3,
            "hp": 22,
            "upgrade_cost": 4,
            "refresh_cost": 2,
            "frozen": False,
            "deploy_cap": 6,
            "map_id": "m01",
            "is_rest_phase": True,
            "shop_expanded": True,
            "shop_cards": [{"slot": 2, "name": "慕斯", "kind": "operator", "price": 2}],
            "units": [{"col": 2, "row": 0, "name": "慕斯", "elite": False, "facing": "right"}],
            "bench": [{"slot": 0, "name": "折桠", "elite": False}],
            "equip_bag": [{"slot": 0, "name": "维式重锤", "elite": False}],
        },
    )
    ev1 = PacketEvent(
        seq=2,
        ts=1.1,
        kind="action_ack",
        payload={
            "action": "field",
            "units": [
                {"col": 2, "row": 0, "name": "慕斯", "elite": False, "facing": "right"},
                {"col": 3, "row": 0, "name": "折桠", "elite": False, "facing": "right"},
            ],
            "bench": [],
        },
    )
    ev2 = PacketEvent(
        seq=3,
        ts=1.2,
        kind="action_ack",
        payload={"action": "equip", "equip_bag": []},
    )
    ev3 = PacketEvent(
        seq=4,
        ts=1.3,
        kind="action_ack",
        payload={
            "action": "bench",
            "units": [{"col": 2, "row": 0, "name": "慕斯", "elite": False, "facing": "right"}],
            "bench": [{"slot": 0, "name": "折桠", "elite": False}],
        },
    )
    ev4 = PacketEvent(
        seq=5,
        ts=1.4,
        kind="action_ack",
        payload={"action": "sell", "money": 11, "bench": []},
    )
    ev5 = PacketEvent(seq=6, ts=1.5, kind="action_ack", payload={"action": "ready", "is_ready": True, "is_rest_phase": False})

    src = _ScriptedPacketSource([[ev0], [ev1], [ev2], [ev3], [ev4], [ev5]])
    owner = _make_controller(tmp_path)
    aa_brain = AlphaArkBrain(data_dir=owner.data_dir, runner=_SeqAlphaRunner())
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, brain=aa_brain, actor=actor, ack_timeout_sec=0.3, poll_interval_sec=0.01)

    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": True})
    assert res["ok"] is True
    assert res["ready_clicked"] is True
    assert res["trace"]["confirm_view_clicks"] == 0
    assert res["trace"]["post_action_verify_calls"] == 0
    assert res["trace"]["ocr_calls"] == 0
    call_kinds = [c[0] for c in actor.calls]
    assert "deploy_from_bench" in call_kinds
    assert "equip_to_board_cell" in call_kinds
    assert "recall_from_board" in call_kinds
    assert "sell_bench_unit" in call_kinds
    assert "click_ready" in call_kinds

    # 校验未知/失败 Choice 绝不空转 28 次
    class _StallRunner:
        def __init__(self) -> None:
            self.calls = 0

        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯"], "items": ["维式重锤"]}
            if op == "rank":
                self.calls += 1
                return {"phase": "econ", "value": 1.0, "tokens": 1, "ranked": [{"kind": "unknown_op", "logit": 9.0}]}
            return {"plan": []}

    stall_runner = _StallRunner()
    aa_stall = AlphaArkBrain(data_dir=owner.data_dir, runner=stall_runner)
    pfc_stall = PacketFastController(_ScriptedPacketSource([[ev0]]), owner=owner, brain=aa_stall, actor=_DummyActor())
    res_stall = pfc_stall.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False, "max_actions_per_round": 28})
    assert stall_runner.calls <= 2
    assert res_stall["trace"]["actions_executed"] == 0


@pytest.mark.parametrize("wrong_cell", [False, True])
def test_onnx_rule_packet_fast_runs_deployment_stage_before_ready(tmp_path: Path, wrong_cell: bool) -> None:
    ev_init = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 2,
            "money": 0,
            "level": 2,
            "hp": 25,
            "deploy_cap": 4,
            "map_id": "m01",
            "is_rest_phase": True,
            "shop_expanded": True,
            "shop_cards": [{"slot": 2, "name": "慕斯", "kind": "operator", "price": 2}],
            "bench": [{"slot": 1, "name": "慕斯", "elite": False}],
        },
    )
    # Echo the actual planner target. A fixed (2, 0) in the former fixture
    # acknowledged a different cell even when the planner selected (0, 3).
    deployment: list[PacketEvent] = []

    class DeployActor(_DummyActor):
        def deploy_from_bench(self, bench_idx, col, row, facing, **kwargs):
            super().deploy_from_bench(bench_idx, col, row, facing, **kwargs)
            actual_col = (col + 1) % 7 if wrong_cell else col
            deployment.append(PacketEvent(
                seq=2, ts=1.1, kind="action_ack",
                payload={"action": "deploy", "bench": [], "units": [
                    {"col": actual_col, "row": row, "name": "慕斯", "elite": False, "facing": facing},
                ]},
            ))

    ev_ready_ack = PacketEvent(
        seq=3,
        ts=1.2,
        kind="action_ack",
        payload={"action": "ready", "is_ready": True, "is_rest_phase": False},
    )

    src = _ScriptedPacketSource([[ev_init], deployment, [ev_ready_ack]])
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = DeployActor()
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.3, poll_interval_sec=0.01)

    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": True})
    if wrong_cell:
        assert res["degraded"] and not res["ready_clicked"]
        assert [call[0] for call in actor.calls] == ["deploy_from_bench"]
        return
    assert res["ok"] is True
    assert res["ready_clicked"] is True
    call_kinds = [c[0] for c in actor.calls]
    assert "deploy_from_bench" in call_kinds
    assert call_kinds.index("deploy_from_bench") < call_kinds.index("click_ready")
    assert res["trace"]["confirm_view_clicks"] == 0
    assert res["trace"]["post_action_verify_calls"] == 0
    assert res["trace"]["ocr_calls"] == 0


def test_ws_split_frame_across_chunks_and_http_upgrade_plus_ws_in_same_buffer() -> None:
    from agent.packet_capture import extract_plaintext_messages

    # 1. 单个 WS 帧跨两个 TCP 分片到达时，首片保留缓冲而非误判 unsupported_binary
    payload = b'{"kind":"round_sync","payload":{"round":9,"money":14}}'
    ws_frame = _build_ws_masked_frame(payload)
    half = len(ws_frame) // 2
    buf = bytearray(ws_frame[:half])
    ws_st: dict[str, Any] = {"frag_buf": bytearray(), "frag_active": False}
    msgs1, err1 = extract_plaintext_messages(buf, ws_state=ws_st)
    assert err1 is None
    assert msgs1 == []
    assert len(buf) == half
    buf.extend(ws_frame[half:])
    msgs2, err2 = extract_plaintext_messages(buf, ws_state=ws_st)
    assert err2 is None
    assert len(msgs2) == 1
    assert msgs2[0]["payload"]["round"] == 9

    # 2. 同一缓冲区内 HTTP 101 Upgrade 响应后紧跟 WS 帧
    upgrade_plus_ws = bytearray(
        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
        + ws_frame
    )
    msgs_u, err_u = extract_plaintext_messages(upgrade_plus_ws)
    assert err_u is None
    assert len(msgs_u) == 1
    assert msgs_u[0]["payload"]["round"] == 9


def test_probe_live_capture_environment_tun_emulator_and_physical_selection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("agent.packet_capture.npcap_allows_standard_access", lambda: True)
    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")

    # 1. MuMu12 + Clash Meta TUN (198.18.0.1) + WLAN -> 自动推荐免驱动 ETW 全网卡 (etw:all)
    tun_net_info = json.dumps(
        {
            "egress": "198.18.0.1",
            "admin": False,
            "rows": [
                {"ifIndex": 82, "name": "Meta", "desc": "Meta Tunnel", "type": "Other", "ip": "198.18.0.1", "up": True},
                {"ifIndex": 12, "name": "WLAN", "desc": "Intel Wi-Fi 6E AX210", "type": "Wireless80211", "ip": "172.19.122.207", "up": True},
                {"ifIndex": 1, "name": "Loopback", "desc": "Software Loopback", "type": "Loopback", "ip": "127.0.0.1", "up": True},
            ],
        },
        ensure_ascii=False,
    )

    def _run_tun(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        if "--version" in cmd:
            return 0, "ak-cap 0.4.1 (npcap=ready, etw=ready)\n", ""
        if "--net-info" in cmd:
            return 0, tun_net_info, ""
        if "-D" in cmd:
            return 0, "1. \\Device\\NPF_Loopback (Adapter for loopback traffic capture)\n", ""
        return 1, "", "unexpected"

    probe_tun = probe_live_capture_environment(
        force=True,
        capturer_path=fake_cap,
        run_cmd_fn=_run_tun,
        detect_emulator_fn=lambda: (True, "MuMu12", "MuMuVMMHeadless.exe"),
    )
    assert probe_tun["ok"] is True
    assert probe_tun["capturer_ready"] is True
    assert probe_tun["npcap_ready"] is True
    assert probe_tun["npcap_standard_access"] is False  # Only loopback was enumerated.
    assert probe_tun["etw_ready"] is True
    assert probe_tun["is_admin"] is False
    assert probe_tun["tun_detected"] is True
    assert probe_tun["tun_name"] == "Meta Tunnel"
    assert probe_tun["emulator_detected"] is True
    assert probe_tun["emulator_name"] == "MuMu12"
    assert probe_tun["proxy_proc"] == "MuMuVMMHeadless.exe"
    assert probe_tun["recommended_backend"] == "etw"
    assert probe_tun["recommended_source"] == "live://etw"
    assert probe_tun["recommended_if"] == "etw:all"
    assert "ETW" in probe_tun["recommended_label"]
    assert probe_tun["adapters"][0]["name"] == "etw:all"
    assert probe_tun["adapters"][0]["recommended"] is True

    # 2. PC 官服物理直连 WLAN (无 TUN / 无模拟器) + Npcap 就绪 -> 优先推荐真实物理网卡
    phys_net_info = json.dumps(
        {
            "egress": "172.19.122.207",
            "admin": True,
            "rows": [
                {"ifIndex": 12, "name": "WLAN", "desc": "Intel Wi-Fi 6E AX210", "type": "Wireless80211", "ip": "172.19.122.207", "up": True},
                {"ifIndex": 5, "name": "VMware VMnet1", "desc": "VMware Virtual Ethernet", "type": "Ethernet", "ip": "192.168.47.1", "up": True},
            ],
        },
        ensure_ascii=False,
    )

    def _run_phys(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        if "--version" in cmd:
            return 0, "ak-cap 0.4.1 (npcap=ready, etw=ready)\n", ""
        if "--net-info" in cmd:
            return 0, phys_net_info, ""
        if "-D" in cmd:
            return (
                0,
                "1. \\Device\\NPF_{VM-GUID} (VMware VMnet1)\n"
                "2. \\Device\\NPF_{WLAN-GUID} (WLAN)\n",
                "",
            )
        return 1, "", "unexpected"

    probe_phys = probe_live_capture_environment(
        force=True,
        capturer_path=fake_cap,
        run_cmd_fn=_run_phys,
        detect_emulator_fn=lambda: (False, "", "Arknights.exe"),
    )
    assert probe_phys["ok"] is True
    assert probe_phys["tun_detected"] is False
    assert probe_phys["emulator_detected"] is False
    assert probe_phys["npcap_standard_access"] is True
    assert probe_phys["recommended_backend"] == "npcap"
    assert probe_phys["recommended_source"] == "live://npcap"
    assert probe_phys["recommended_if"] == "\\Device\\NPF_{WLAN-GUID}"
    assert probe_phys["adapters"][0]["name"] == "\\Device\\NPF_{WLAN-GUID}"
    assert probe_phys["adapters"][0]["recommended"] is True

    # 3. 校验端口 BPF 构造与本机内置 stronghold_cap.exe 实测探针
    assert ports_to_bpf_filter(DEFAULT_CAPTURE_PORTS_SPEC) == "tcp portrange 6000-6009 or tcp portrange 6100-6109"
    native_bin = find_native_capturer()
    if native_bin is not None:
        real_probe = probe_live_capture_environment(force=True)
        assert real_probe["ok"] is True
        assert real_probe["capturer_ready"] is True
        assert real_probe["ports_spec"] == DEFAULT_CAPTURE_PORTS_SPEC
        assert real_probe["recommended_backend"] in ("etw", "npcap", "auto")
        assert isinstance(real_probe["adapters"], list)


def test_passive_sniffer_live_uri_uac_cancel_status_error_and_streaming(tmp_path: Path) -> None:
    import io

    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")

    assert isinstance(create_packet_source("live://auto"), PassiveSocketSnifferSource)
    assert isinstance(create_packet_source("live://etw"), PassiveSocketSnifferSource)
    assert isinstance(create_packet_source("live://npcap"), PassiveSocketSnifferSource)
    assert isinstance(create_packet_source("live://if:WLAN"), PassiveSocketSnifferSource)

    base_probe = {
        "ok": True,
        "capturer_ready": True,
        "capturer_path": str(fake_cap),
        "npcap_ready": True,
        "etw_ready": True,
        "is_admin": False,
        "recommended_backend": "etw",
        "recommended_source": "live://etw",
        "recommended_if": "etw:all",
        "proxy_proc": "MuMuVMMHeadless.exe",
        "adapters": [
            {"index": 0, "name": "etw:all", "desc": "all", "ip": "198.18.0.1", "up": True, "virtual": False, "recommended": True, "backend": "etw"},
            {"index": 2, "name": "\\Device\\NPF_{WLAN}", "desc": "WLAN", "ip": "172.19.122.207", "up": True, "virtual": False, "recommended": False, "backend": "npcap"},
        ],
    }

    class _FakeSeg:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

    class _FakeTailReader:
        def __init__(self, path: Path) -> None:
            self.path = path
            self._batches = [[_FakeSeg(b"\x00\x01\x02")], []]

        def poll_tcp_segments(self) -> list[Any]:
            return self._batches.pop(0) if self._batches else []

    class _FakeDecoder:
        def __init__(self, mapper: Any = None) -> None:
            self.mapper = mapper

        def feed_tcp_segment(self, _seg: Any) -> list[tuple[str, dict[str, Any], float]]:
            return [
                (
                    "round_sync",
                    {
                        "round": 5,
                        "money": 14,
                        "level": 3,
                        "hp": 21,
                        "stageId": "act3autochess_m01",
                        "units": [{"col": 2, "row": 1, "charId": "char_103_angel", "facing": "right"}],
                    },
                    1234.5,
                )
            ]

    class _FakeProc:
        def __init__(self, rc: int | None = None, stderr_bytes: bytes = b"") -> None:
            self._rc = rc
            self.stderr = io.BytesIO(stderr_bytes)
            self.terminated = False

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self.terminated = True
            self._rc = 0

        def kill(self) -> None:
            self.terminated = True
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0 if self._rc is None else self._rc

    # 1. 非提权 live://auto 自动走 --elevate + ETW etw:all + MuMuVMMHeadless.exe，流式产出标准事件并写 stop-file
    launched_cmds: list[list[str]] = []
    sess_dir = tmp_path / "sess_ok"
    src = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sess_dir,
        probe_fn=lambda: dict(base_probe),
        popen_fn=lambda cmd, **_kw: (launched_cmds.append(list(cmd)), _FakeProc(rc=0))[1],
        tail_reader_cls=_FakeTailReader,
        decoder_cls=_FakeDecoder,
    )
    src.open()
    assert len(launched_cmds) == 1
    cmd = launched_cmds[0]
    assert "--elevate" in cmd
    assert cmd[cmd.index("--backend") + 1] == "etw"
    assert cmd[cmd.index("-i") + 1] == "etw:all"
    assert cmd[cmd.index("--ports") + 1] == DEFAULT_CAPTURE_PORTS_SPEC
    assert cmd[cmd.index("--loopback") + 1] == "auto"
    assert cmd[cmd.index("--proxy-proc") + 1] == "MuMuVMMHeadless.exe"
    assert src.status().state == "listening"

    events = src.poll_events(timeout=0.05)
    assert len(events) == 1
    assert events[0].kind == "round_sync"
    assert events[0].payload["map_id"] == "m01"
    assert events[0].payload["units"][0]["name"] == "能天使"
    assert src.status().state == "active_plaintext"
    assert src.status().plaintext_events == 1

    src.close()
    assert (sess_dir / "live.stop").is_file()

    # 2. UAC 取消 (exit=1223 / UAC_CANCELLED) 立即诚实进入 permission_denied_admin_required
    src_uac = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=tmp_path / "sess_uac",
        probe_fn=lambda: dict(base_probe),
        popen_fn=lambda cmd, **_kw: _FakeProc(rc=1223, stderr_bytes=b"UAC_CANCELLED\n"),
        tail_reader_cls=_FakeTailReader,
        decoder_cls=_FakeDecoder,
    )
    src_uac.open()
    st_uac = src_uac.status()
    assert st_uac.state == "permission_denied_admin_required"
    assert st_uac.fallback_recommended is True
    assert src_uac.poll_events() == []
    src_uac.close()

    # 3. 抓包器状态文件报错 -> 诚实进入 error 并建议回退 OCR
    err_dir = tmp_path / "sess_err"
    src_err = PassiveSocketSnifferSource(
        "live://if:WLAN",
        session_dir=err_dir,
        probe_fn=lambda: {**base_probe, "is_admin": True},
        popen_fn=lambda cmd, **_kw: _FakeProc(rc=None),
        tail_reader_cls=_FakeTailReader,
        decoder_cls=_FakeDecoder,
    )
    src_err.open()
    assert src_err._resolved_backend == "npcap"
    assert src_err._resolved_if == "\\Device\\NPF_{WLAN}"
    (err_dir / "live-status.json").write_text(
        json.dumps({"status": "error", "detail": "打开网卡失败"}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert src_err.poll_events() == []
    assert src_err.status().state == "error"
    assert src_err.status().fallback_recommended is True
    assert "打开网卡失败" in src_err.status().last_error
    src_err.close()


def test_web_ui_packet_probe_endpoint_and_default_live_source(tmp_path: Path) -> None:
    import urllib.request
    from unittest import mock
    import web_ui

    (tmp_path / "debug").mkdir(parents=True, exist_ok=True)
    (tmp_path / "presets").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    ctrl = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)
    srv = web_ui.create_server("127.0.0.1", 0, controller=ctrl)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    class _DummySubProc:
        def __init__(self) -> None:
            self.pid = 54321
            self.stdout = None
            self._done = False

        def poll(self):
            return 0 if self._done else None

        def terminate(self) -> None:
            self._done = True

        def kill(self) -> None:
            self._done = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self._done = True
            return 0

    try:
        with opener.open(f"{base}/api/packet/probe", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        for key in (
            "ok",
            "capturer_ready",
            "npcap_ready",
            "etw_ready",
            "is_admin",
            "recommended_backend",
            "recommended_source",
            "recommended_label",
            "egress_ip",
            "tun_detected",
            "emulator_detected",
            "adapters",
        ):
            assert key in data, f"/api/packet/probe 缺少字段 {key}"
        assert isinstance(data["tun_detected"], bool)
        assert isinstance(data["emulator_detected"], bool)
        assert isinstance(data["adapters"], list)

        captured_cmds: list[list[str]] = []
        with mock.patch(
            "web_ui.subprocess.Popen",
            side_effect=lambda cmd, **_kw: (captured_cmds.append(list(cmd)), _DummySubProc())[1],
        ):
            # packet_fast 且未填 packet_source -> 自动默认 live://auto
            ok1, msg1 = ctrl.start_task({"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast"})
            assert ok1, msg1
            assert captured_cmds[-1][captured_cmds[-1].index("--packet-source") + 1] == "live://auto"
            ctrl.stop_task()

            # 显式指定 live://etw 原样透传
            ok2, msg2 = ctrl.start_task(
                {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": "live://etw"}
            )
            assert ok2, msg2
            assert captured_cmds[-1][captured_cmds[-1].index("--packet-source") + 1] == "live://etw"
            ctrl.stop_task()

            assert "--packet-engine" not in captured_cmds[-1]
            node_cfg = {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast",
                        "packet_source": "live://npcap", "packet_engine": "node"}
            with mock.patch("agent.packet_bridge.probe_node_sidecar", return_value={"available": True}):
                ok3, msg3 = ctrl.start_task(node_cfg)
                assert ok3, msg3
                cmd = captured_cmds[-1]
                assert cmd[cmd.index("--packet-engine") + 1] == "node"
                assert cmd[cmd.index("--packet-source") + 1] == "live://npcap"
                ctrl.stop_task()
            before = len(captured_cmds)
            with mock.patch("agent.packet_bridge.probe_node_sidecar",
                            return_value={"available": False, "message": "缺少组件"}):
                for bad in [node_cfg, {**node_cfg, "packet_engine": "external"},
                            {**node_cfg, "packet_source": "replay://data.jsonl"}]:
                    ok, _ = ctrl.start_task(bad)
                    assert not ok
                assert len(captured_cmds) == before
                ok, msg = ctrl.start_task({**node_cfg, "perception_mode": "ocr"})
                assert ok, msg
                assert "--packet-engine" not in captured_cmds[-1]
                ctrl.stop_task()

            # 非法 live:// 空体与注入字符均被拦截
            for bad_src in ("live://", "live://auto;whoami"):
                ok_bad, _ = ctrl.start_task(
                    {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": bad_src}
                )
                assert ok_bad is False
    finally:
        ctrl.stop_task()
        srv.shutdown()
        srv.server_close()


def test_real_stronghold_binary_pcapng_replay_and_live_tail_e2e(tmp_path: Path) -> None:
    """端到端真实卫戍协议二进制帧 -> PcapReplaySource & PassiveSocketSnifferSource(真实 PcapngTailReader+StrongholdBinaryDecoder) -> PacketFastController 闭环。"""
    import io
    from agent.stronghold_proto import StrongholdChessCatalog

    cat = StrongholdChessCatalog()
    # 选取目录内存在的标准 1 干员 + 1 精锐干员 + 1 装备
    op_a_id = next(
        cid for cid in sorted(cat.char_ids)
        if not cat.is_elite(cid) and not cat.chess_name(cid).startswith("#")
    )
    op_a_name = cat.chess_name(op_a_id)
    op_b_id = next(
        cid for cid in sorted(cat.char_ids)
        if cat.is_elite(cid) and cid != op_a_id and not cat.chess_name(cid).startswith("#")
    )
    op_b_name = cat.chess_name(op_b_id)
    eq_id = next(
        cid for cid in sorted(cat.item_ids)
        if not cat.is_elite(cid) and not cat.chess_name(cid).startswith("#")
    )
    eq_name = cat.chess_name(eq_id)

    def _u16s(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("!H", len(b)) + b

    def _frame(msg: int, payload: bytes) -> bytes:
        return struct.pack("!II", len(payload), msg) + payload

    # 1. s2c:300 开局头 (m01 + ban 阿戈尔)
    bmap = struct.pack("!H", 1) + _u16s("egirShip") + struct.pack("!HH", 1, op_a_id)
    p300 = (
        _u16s("mode_single_20")
        + _u16s("act3autochess_m01")
        + _u16s("boss_1")
        + _u16s("boss_2")
        + struct.pack("!IBH", 0x11223344, 1, 1)
        + _u16s("egirShip")
        + bmap
    )

    # 2. s2c:306 本机全量快照: seat=1, hp=23, round=4, level=3, gold=11, price=6
    # 场上干员 op_a 在 proto (x=4, y=5) -> col=5-3=2, row=5-4=1, d=0 -> up，穿戴装备 eid=201
    # 整备干员 op_b 在 proto (x=0, y=-1) -> bench slot=1
    # 装备袋 eq_id (eid=202) 在 proto (x=0, y=0, f=1) -> equip_bag slot=0
    shop_blob = bytes([1]) + struct.pack("!BBHB", 0, 3, op_a_id, 0)
    roster_blob = (
        struct.pack("!H", 2)
        + struct.pack("!IHIHHB", 101, 1, 201, op_a_id, 0, 1)
        + struct.pack("!IHHHB", 102, 0, op_b_id, 0, 1)
        + struct.pack("!H", 2)
        + struct.pack("!IH", 201, eq_id)
        + struct.pack("!IH", 202, eq_id)
    )
    units_blob = (
        struct.pack("!HH", 0, 3)
        + struct.pack("!IhhBB", 101, 4, 5, 0, 0)    # col=2, row=1, up
        + struct.pack("!IhhBB", 102, 0, -1, 1, 0)   # bench slot=1
        + struct.pack("!IhhBB", 202, 0, 0, 0, 1)    # equip_bag slot=0
    )
    bond_ids = sorted(cat.bond_identifiers)
    bond_blob = struct.pack("!H", len(bond_ids)) + b"".join(
        struct.pack("!BHBBBB", 0, 0, 0, 0, ident, 0) for ident in bond_ids
    )
    p306 = (
        bytes([1, 0, 23, 4, 3, 11, 6, 1, 0, 0, 0, 0])
        + shop_blob
        + b"\x00"
        + roster_blob
        + units_blob
        + bond_blob
        + b"\x00\x00\x08\x00\x00"
    )

    # 3. s2c:354 操作回执 (money 11->8, ack_seq=9)
    p354 = (
        struct.pack("!I", 9)
        + bytes([0, 0, 0, 1, 0, 23, 4, 3, 8, 6, 1, 0, 0, 0, 0])
        + bytes([0])  # 空商店
        + b"\x00"
        + roster_blob
        + units_blob
        + bond_blob
        + b"\x00\x00\x08\x00\x00"
    )

    wire1 = _frame(300, p300) + _frame(306, p306)
    wire2 = _frame(354, p354)
    tcp1 = _build_ipv4_tcp("47.100.1.1", "172.19.122.207", 6101, 54321, 1000, wire1)
    tcp2 = _build_ipv4_tcp("47.100.1.1", "172.19.122.207", 6101, 54321, 1000 + len(wire1), wire2)

    # (A) 离线 PcapReplaySource 解码真实二进制 .pcapng 并投影至 StrongholdAgentController
    full_pcapng = _build_pcapng_bytes(LINKTYPE_RAW, [(1700000100.1, tcp1), (1700000101.2, tcp2)])
    ng_path = tmp_path / "real_stronghold_battle.pcapng"
    ng_path.write_bytes(full_pcapng)

    src_replay = create_packet_source(f"pcap://{ng_path}")
    assert isinstance(src_replay, PcapReplaySource)
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    pfc = PacketFastController(src_replay, owner=owner, brain=brain)
    res = pfc.run_check_or_dry(dry_run=True)

    assert res["ok"] is True
    assert res["round"] == 4
    assert res["money"] == 8
    assert res["level"] == 3
    assert res["hp"] == 23
    assert owner.match_map_id == "m01"
    assert "阿戈尔" in owner.match_banned_core
    assert owner.board_unit_records[(2, 1)] == op_a_name
    assert owner.board_unit_meta[(2, 1)]["facing"] == "up"
    assert owner.board_unit_meta[(2, 1)]["equips"] == [eq_name]
    assert (8, op_b_name) in owner.live_bench_slots
    assert owner._inspected_equip_cache[4].name == eq_name
    assert pfc.trace.action_acks_received == 1
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0
    assert pfc.trace.ocr_calls == 0

    # (B) 实机 PassiveSocketSnifferSource 使用真实 PcapngTailReader + StrongholdBinaryDecoder 增量尾随解码
    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    sess_dir = tmp_path / "live_tail_sess"
    sess_dir.mkdir(parents=True, exist_ok=True)

    class _AliveProc:
        def __init__(self) -> None:
            self.stderr = io.BytesIO(b"")
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def kill(self) -> None:
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self._rc = 0
            return 0

    live_probe = {
        "ok": True,
        "capturer_ready": True,
        "capturer_path": str(fake_cap),
        "npcap_ready": True,
        "etw_ready": True,
        "is_admin": True,
        "recommended_backend": "etw",
        "recommended_source": "live://etw",
        "recommended_if": "etw:all",
        "proxy_proc": "MuMuVMMHeadless.exe",
        "adapters": [],
    }
    src_live = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sess_dir,
        probe_fn=lambda: dict(live_probe),
        popen_fn=lambda cmd, **_kw: _AliveProc(),
    )
    src_live.open()
    try:
        # 尚未落盘任何包时，保持 listening 态
        assert src_live.status().state == "listening"
        assert src_live.poll_events() == []

        # 增量写入第 1 段（SHB + IDB + EPB(300+306)）
        pcap_file = sess_dir / "battle.pcapng"
        part1 = _build_pcapng_bytes(LINKTYPE_RAW, [(1700000200.1, tcp1)])
        pcap_file.write_bytes(part1)
        evs1 = src_live.poll_events(timeout=0.05)
        assert len(evs1) >= 2
        assert any(e.kind == "ban_sync" and e.payload.get("map_id") == "m01" for e in evs1)
        assert any(e.kind == "round_sync" and e.payload.get("money") == 11 for e in evs1)
        assert src_live.status().state == "active_plaintext"

        # 增量追加第 2 段 EPB(354)
        def _pad4(b: bytes) -> bytes:
            rem = len(b) % 4
            return b if rem == 0 else b + b"\x00" * (4 - rem)

        ts_us2 = int(1700000201.5 * 1_000_000)
        epb2_body = struct.pack("<IIIII", 0, (ts_us2 >> 32) & 0xFFFFFFFF, ts_us2 & 0xFFFFFFFF, len(tcp2), len(tcp2)) + _pad4(tcp2)
        epb2_len = 12 + len(epb2_body)
        epb2 = struct.pack("<II", 0x00000006, epb2_len) + epb2_body + struct.pack("<I", epb2_len)
        with pcap_file.open("ab") as fp:
            fp.write(epb2)

        evs2 = src_live.poll_events(timeout=0.05)
        assert len(evs2) == 1
        assert evs2[0].kind == "action_ack"
        assert evs2[0].payload["money"] == 8
    finally:
        src_live.close()
        assert (sess_dir / "live.stop").is_file()


def test_active_live_capture_registry_and_web_stop_task_signals_live_stop(tmp_path: Path) -> None:
    """回归测试：Windows 下 stop_task 强杀 run_live.py 前必须通过登记表写入 live.stop，防止提权抓包器孤儿残留。"""
    import io
    import os
    from unittest import mock
    import web_ui

    rt_root = tmp_path / "rt"
    dbg_dir = rt_root / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)
    (rt_root / "presets").mkdir(parents=True, exist_ok=True)
    (rt_root / "models").mkdir(parents=True, exist_ok=True)
    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    sess_dir = tmp_path / "elev_sess"
    sess_dir.mkdir(parents=True, exist_ok=True)

    class _ElevatedLauncher:
        def __init__(self) -> None:
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return 0

    probe_ok = {
        "ok": True,
        "capturer_ready": True,
        "capturer_path": str(fake_cap),
        "npcap_ready": True,
        "etw_ready": True,
        "is_admin": False,
        "recommended_backend": "etw",
        "recommended_source": "live://etw",
        "recommended_if": "etw:all",
        "proxy_proc": "MuMuVMMHeadless.exe",
        "adapters": [],
    }

    with mock.patch.dict(os.environ, {"STRONGHOLD_TEST_RUNTIME": str(rt_root)}):
        src = PassiveSocketSnifferSource(
            "live://auto",
            session_dir=sess_dir,
            probe_fn=lambda: dict(probe_ok),
            popen_fn=lambda cmd, **_kw: _ElevatedLauncher(),
        )
        src.open()
        reg_file = dbg_dir / "live_capture_active.json"
        assert reg_file.is_file(), "open() 后必须在 runtime debug_dir 下登记活跃抓包 stop-file"
        (sess_dir / "live-status.json").write_text(
            json.dumps({"status": "running", "detail": "etw running"}), encoding="utf-8"
        )

        # 模拟 web_ui.stop_task() 强杀 run_live.py（不调用 src.close()），验证 stop-file 在 terminate 前已落盘
        order: list[str] = []

        class _LiveChildProc:
            def __init__(self) -> None:
                self.pid = 77777
                self.stdout = None
                self._stopped = threading.Event()

            def poll(self):
                return 0 if self._stopped.is_set() else None

            def terminate(self) -> None:
                order.append("stop_file_present" if (sess_dir / "live.stop").is_file() else "stop_file_missing")
                self._stopped.set()

            def kill(self) -> None:
                self._stopped.set()

            def wait(self, timeout: float | None = None) -> int:
                self._stopped.wait(timeout=timeout)
                return 0

        ctrl = web_ui.StrongholdWebController(root_dir=rt_root, reset_memory_on_init=False)
        with mock.patch("web_ui.subprocess.Popen", return_value=_LiveChildProc()):
            ok_s, msg_s = ctrl.start_task({"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast"})
            assert ok_s, msg_s
            # 模拟强杀前写 live.stop 后状态变为 stopped，验证不空等超时
            (sess_dir / "live-status.json").write_text(
                json.dumps({"status": "stopped", "detail": "done"}), encoding="utf-8"
            )
            ok_stop, _ = ctrl.stop_task()
            assert ok_stop is True

        assert (sess_dir / "live.stop").is_file()
        assert order == ["stop_file_present"]
        assert not reg_file.is_file()
        assert signal_active_live_capture_stop(debug_dir=dbg_dir, wait_timeout=0.05) is False

        # 正常 close() 也必须清理登记表
        sess_dir2 = tmp_path / "elev_sess_2"
        src2 = PassiveSocketSnifferSource(
            "live://auto",
            session_dir=sess_dir2,
            probe_fn=lambda: dict(probe_ok),
            popen_fn=lambda cmd, **_kw: _ElevatedLauncher(),
        )
        src2.open()
        assert reg_file.is_file()
        src2.close()
        assert not reg_file.is_file()


def test_uac_slow_approval_over_15s_does_not_false_error_and_post_uac_timeout_triggers(tmp_path: Path) -> None:
    """回归测试：用户超过 15 秒才点击 UAC「是」不得误判安全软件拦截，超时应从 --elevate exit=0 起算。"""
    import io

    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    probe_ok = {
        "ok": True,
        "capturer_ready": True,
        "capturer_path": str(fake_cap),
        "npcap_ready": True,
        "etw_ready": True,
        "is_admin": False,
        "recommended_backend": "etw",
        "recommended_source": "live://etw",
        "recommended_if": "etw:all",
        "proxy_proc": "Arknights.exe",
        "adapters": [],
    }

    class _ControllableLauncher:
        def __init__(self) -> None:
            self.rc: int | None = None
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.rc = 0

        def kill(self) -> None:
            self.rc = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    now = [100.0]
    launcher1 = _ControllableLauncher()
    sess1 = tmp_path / "uac_slow_ok"
    src1 = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sess1,
        registry_debug_dir=tmp_path / "dbg_uac",
        clock_fn=lambda: now[0],
        probe_fn=lambda: dict(probe_ok),
        popen_fn=lambda cmd, **_kw: launcher1,
    )
    src1.open()
    try:
        assert src1.status().state == "listening"
        # 用户等待 25 秒才注意到并点击 UAC「是」
        now[0] = 125.0
        assert src1.poll_events() == []
        assert src1.status().state == "listening"

        # 25s 时 UAC 通过，--elevate 退出 0；此时立即 poll 及 5 秒后 poll 均必须保持 listening
        launcher1.rc = 0
        assert src1.poll_events() == []
        assert src1.status().state == "listening"
        now[0] = 130.0
        assert src1.poll_events() == []
        assert src1.status().state == "listening"

        # 子进程落盘 running 后，长时运行稳定保持 listening
        (sess1 / "live-status.json").write_text(json.dumps({"status": "running", "detail": "ok"}), encoding="utf-8")
        now[0] = 200.0
        assert src1.poll_events() == []
        assert src1.status().state == "listening"
    finally:
        src1.close()

    # 若 UAC 通过后超过 15 秒仍无状态文件，则诚实报错并建议回退 OCR
    now2 = [500.0]
    launcher2 = _ControllableLauncher()
    sess2 = tmp_path / "uac_post_blocked"
    src2 = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sess2,
        registry_debug_dir=tmp_path / "dbg_uac",
        clock_fn=lambda: now2[0],
        probe_fn=lambda: dict(probe_ok),
        popen_fn=lambda cmd, **_kw: launcher2,
    )
    src2.open()
    try:
        now2[0] = 520.0
        launcher2.rc = 0
        assert src2.poll_events() == []
        assert src2.status().state == "listening"

        now2[0] = 536.0  # 距 UAC 通过（520.0）已超 15 秒仍无状态文件
        assert src2.poll_events() == []
        assert src2.status().state == "error"
        assert src2.status().fallback_recommended is True
    finally:
        src2.close()


def test_live_npcap_without_physical_adapter_never_blindly_uses_iface_1(tmp_path: Path) -> None:
    """回归测试：live://npcap 未检测到物理 Npcap 网卡时绝不盲传 -i 1，非管理员返回提权提示，管理员返回驱动不可用。"""
    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    spawned: list[list[str]] = []

    no_phys_adapters = [
        {"index": 0, "name": "etw:all", "desc": "all", "ip": "198.18.0.1", "up": True, "virtual": False, "recommended": True, "backend": "etw"},
        {"index": 1, "name": "\\Device\\NPF_Loopback", "desc": "Loopback", "ip": "127.0.0.1", "up": True, "virtual": True, "recommended": False, "backend": "npcap"},
    ]

    # 1. 非管理员仅见 Loopback -> permission_denied_admin_required，绝不拉起 -i 1
    src_non_admin = PassiveSocketSnifferSource(
        "live://npcap",
        session_dir=tmp_path / "npcap_non_admin",
        registry_debug_dir=tmp_path / "dbg_np",
        probe_fn=lambda: {
            "ok": True,
            "capturer_ready": True,
            "capturer_path": str(fake_cap),
            "npcap_ready": True,
            "etw_ready": True,
            "is_admin": False,
            "recommended_backend": "etw",
            "recommended_source": "live://etw",
            "recommended_if": "etw:all",
            "adapters": list(no_phys_adapters),
        },
        popen_fn=lambda cmd, **_kw: spawned.append(list(cmd)),
    )
    src_non_admin.open()
    st_na = src_non_admin.status()
    assert st_na.state == "permission_denied_admin_required"
    assert st_na.fallback_recommended is True
    assert "ETW" in st_na.last_error
    assert spawned == []

    # 2. 管理员态仍无物理 Npcap 网卡 -> npcap_unavailable，同样绝不拉起 -i 1
    src_admin = PassiveSocketSnifferSource(
        "live://npcap",
        session_dir=tmp_path / "npcap_admin",
        registry_debug_dir=tmp_path / "dbg_np",
        probe_fn=lambda: {
            "ok": True,
            "capturer_ready": True,
            "capturer_path": str(fake_cap),
            "npcap_ready": True,
            "etw_ready": True,
            "is_admin": True,
            "recommended_backend": "etw",
            "recommended_source": "live://etw",
            "recommended_if": "etw:all",
            "adapters": list(no_phys_adapters),
        },
        popen_fn=lambda cmd, **_kw: spawned.append(list(cmd)),
    )
    src_admin.open()
    st_adm = src_admin.status()
    assert st_adm.state == "npcap_unavailable"
    assert st_adm.fallback_recommended is True
    assert spawned == []


def test_live_capture_default_session_dir_avoids_mkdtemp_owner_only_acl(tmp_path: Path) -> None:
    """回归测试：默认抓包会话目录必须建在 debug_dir/live_capture 下并继承父目录 ACL，禁止 0o700 OWNER RIGHTS 锁死。"""
    import io
    import os
    import subprocess
    from unittest import mock

    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    dbg_dir = tmp_path / "dbg_acl"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    class _DummyLauncher:
        def __init__(self) -> None:
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return 0

    src = PassiveSocketSnifferSource(
        "live://auto",
        registry_debug_dir=dbg_dir,
        probe_fn=lambda: {
            "ok": True,
            "capturer_ready": True,
            "capturer_path": str(fake_cap),
            "npcap_ready": True,
            "etw_ready": True,
            "is_admin": False,
            "recommended_backend": "etw",
            "recommended_source": "live://etw",
            "recommended_if": "etw:all",
            "proxy_proc": "MuMuVMMHeadless.exe",
            "adapters": [],
        },
        popen_fn=lambda cmd, **_kw: _DummyLauncher(),
    )
    with mock.patch("agent.packet_capture.tempfile.mkdtemp", side_effect=AssertionError("禁止使用 tempfile.mkdtemp")):
        src.open()
    try:
        sdir = src._session_dir
        assert sdir is not None and sdir.is_dir()
        assert sdir.parent == (dbg_dir / "live_capture"), f"会话目录应位于 debug_dir/live_capture，实际为 {sdir}"
        if os.name == "nt":
            # pytest 的 tmp_path 本身以 0o700 创建；另在常规继承目录（如系统 Temp 根下普通 mkdir 目录）
            # 实测验证 _create_live_capture_session_dir 创建的会话目录不带 0o700 OWNER RIGHTS 锁死权限
            import shutil
            import tempfile
            from agent.packet_capture import _create_live_capture_session_dir

            normal_dbg = Path(tempfile.gettempdir()) / f"stronghold_acl_probe_{os.getpid()}"
            normal_dbg.mkdir(parents=True, exist_ok=True)
            try:
                real_sdir = _create_live_capture_session_dir(normal_dbg)
                proc = subprocess.run(
                    ["icacls", str(real_sdir)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                out = (proc.stdout or b"").decode("gb18030", errors="replace")
                assert "OWNER RIGHTS" not in out.upper(), f"会话目录存在禁止的 0o700 OWNER RIGHTS 权限: {out}"
                assert "(I)(OI)(CI)" in out.upper(), f"会话目录未正确继承父目录 ACL: {out}"
            finally:
                shutil.rmtree(normal_dbg, ignore_errors=True)
    finally:
        src.close()
    assert not sdir.exists()


def test_live_capture_status_file_permission_error_reports_acl_diagnosis(tmp_path: Path) -> None:
    """回归测试：若读取 live-status.json 持续遭遇 PermissionError，必须诚实报告权限诊断而非误报未写出状态文件。"""
    import io
    from unittest import mock

    fake_cap = tmp_path / "stronghold_cap.exe"
    fake_cap.write_bytes(b"MZ")
    sess_dir = tmp_path / "perm_sess"
    sess_dir.mkdir(parents=True, exist_ok=True)
    status_file = sess_dir / "live-status.json"
    status_file.write_text('{"status":"running"}', encoding="utf-8")

    class _DummyLauncher:
        def __init__(self) -> None:
            self.stderr = io.BytesIO(b"")

        def poll(self) -> int:
            return 0

    now = [100.0]
    src = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sess_dir,
        registry_debug_dir=tmp_path / "dbg_perm",
        clock_fn=lambda: now[0],
        probe_fn=lambda: {
            "ok": True,
            "capturer_ready": True,
            "capturer_path": str(fake_cap),
            "npcap_ready": True,
            "etw_ready": True,
            "is_admin": False,
            "recommended_backend": "etw",
            "recommended_source": "live://etw",
            "recommended_if": "etw:all",
            "adapters": [],
        },
        popen_fn=lambda cmd, **_kw: _DummyLauncher(),
    )
    orig_read_text = Path.read_text

    def _deny_status(self_path: Path, *args: Any, **kwargs: Any) -> str:
        if self_path == status_file:
            raise PermissionError(13, "Access is denied", str(self_path))
        return orig_read_text(self_path, *args, **kwargs)

    try:
        with mock.patch.object(Path, "read_text", _deny_status):
            src.open()
            assert src.status().state == "listening"
            now[0] = 101.0
            assert src.poll_events() == []
            assert src.status().state == "listening"
            now[0] = 104.5
            assert src.poll_events() == []
            st = src.status()
            assert st.state == "error"
            assert st.fallback_recommended is True
            assert "无权读取" in st.last_error
            assert "未写出状态文件" not in st.last_error
    finally:
        src.close()


def test_run_auto_loop_live_wait_does_not_exhaust_max_rounds_during_idle_and_battle(tmp_path: Path) -> None:
    """回归测试：实机 live_wait=True 模式下，大厅/战斗等待轮询不得消耗 max_rounds，且仅对有效休整回合计数。"""

    class _LiveStreamingScriptedSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, batches: list[list[PacketEvent]]) -> None:
            self._batches = list(batches)
            self._idx = 0
            self._state = "idle"
            self._packets_seen = 0
            self._plaintext_events = 0

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if self._idx < len(self._batches):
                batch = self._batches[self._idx]
                self._idx += 1
                if batch:
                    self._state = "active_plaintext"
                    self._packets_seen += len(batch)
                    self._plaintext_events += len(batch)
                return batch
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(
                state=self._state,
                source_kind=self.source_kind,
                packets_seen=self._packets_seen,
                plaintext_events=self._plaintext_events,
            )

        def is_eof(self) -> bool:
            return False

    ev_r1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 1, "money": 6, "level": 1, "hp": 30, "map_id": "m01", "is_rest_phase": True},
    )
    ev_ready = PacketEvent(seq=2, ts=1.2, kind="action_ack", payload={"is_ready": True})
    ev_battle = PacketEvent(seq=3, ts=1.5, kind="battle_start", payload={"round": 1})
    ev_r2 = PacketEvent(
        seq=4,
        ts=2.5,
        kind="round_sync",
        payload={"round": 2, "money": 8, "level": 2, "hp": 28, "map_id": "m01", "is_rest_phase": True},
    )
    # 故意在 R1 前插入 6 次空轮询、战斗中插入 6 次空轮询，远超 max_rounds=2
    batches = [[], [], [], [], [], [], [ev_r1], [ev_ready], [], [], [ev_battle], [], [], [], [], [], [ev_r2]]
    src = _LiveStreamingScriptedSource(batches)
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.2, poll_interval_sec=0.005)
    stop_ev = threading.Event()
    res = pfc.run_auto_loop(
        {"dry_run": True, "max_actions_per_round": 1, "live_wait": True},
        max_rounds=2,
        stop_event=stop_ev,
    )
    assert res["ok"] is True
    assert len(res["turns"]) == 2
    assert pfc.state.round_num == 2
    assert pfc.trace.snapshots_saved >= 3


def test_single_mode_wait_for_rest_phase_waits_for_first_live_round(tmp_path: Path) -> None:
    """回归测试：实机 single 模式启用 wait_for_rest_phase=True 后，会等待首个休整报文到达再执行单回合。"""

    class _DelayedRoundSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self) -> None:
            self._polls = 0
            self._state = "idle"

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            self._polls += 1
            if self._polls == 4:
                self._state = "active_plaintext"
                return [
                    PacketEvent(
                        seq=1,
                        ts=1.0,
                        kind="round_sync",
                        payload={"round": 3, "money": 10, "level": 2, "hp": 25, "map_id": "m01", "is_rest_phase": True},
                    )
                ]
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    src = _DelayedRoundSource()
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.2, poll_interval_sec=0.005)
    status_msgs: list[str] = []
    res = pfc.execute_rest_turn_packet_fast(
        {"mode": "single", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1, "wait_for_rest_phase": True},
        on_status=status_msgs.append,
    )
    assert res["ok"] is True
    assert pfc.state.round_num == 3
    assert any("已捕获卫戍协议实时报文" in m for m in status_msgs)


def test_mid_round_unresolved_roster_blocks_blind_auto_actions_and_emits_init_hint(tmp_path: Path) -> None:
    """回归测试：中途接入仅收到 roster_known=False 摆位编号时，先提示初始化且不盲目出手，收到完整名册后立刻接管。"""

    class _MidRoundSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self) -> None:
            self._polls = 0
            self._state = "idle"

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            self._polls += 1
            if self._polls == 1:
                self._state = "active_plaintext"
                return [
                    PacketEvent(
                        seq=1,
                        ts=1.0,
                        kind="action_ack",
                        payload={
                            "action": "layout",
                            "is_rest_phase": True,
                            "is_battle": False,
                            "roster_known": False,
                            "units": [{"col": 0, "row": 2, "name": "#30"}],
                        },
                    )
                ]
            if self._polls == 4:
                return [
                    PacketEvent(
                        seq=2,
                        ts=2.0,
                        kind="action_ack",
                        payload={
                            "action": "buy",
                            "round_num": 1,
                            "money": 2,
                            "level": 1,
                            "hp": 18,
                            "is_rest_phase": True,
                            "is_battle": False,
                            "roster_known": True,
                            "units": [{"col": 0, "row": 2, "name": "褐果"}],
                            "shop_cards": [{"slot": 1, "name": "杰克", "price": 2}],
                        },
                    )
                ]
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    src = _MidRoundSource()
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    actor = _DummyActor()
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, ack_timeout_sec=0.2, poll_interval_sec=0.005)
    msgs: list[str] = []
    res = pfc.run_auto_loop(
        {"dry_run": True, "max_actions_per_round": 1, "live_wait": True},
        max_rounds=1,
        on_status=msgs.append,
    )
    assert res["ok"] is True
    assert len(res["turns"]) == 1
    assert pfc.state.roster_known is True
    assert pfc.state.board_units[(0, 2)]["name"] == "褐果"
    assert any("尚未同步干员名册" in m or "暂未收到干员名册" in m for m in msgs)
    assert any("错过了开局地图帧" in m for m in msgs)


def test_sold_out_shop_marks_active_columns_buy_confirm_point_and_alphaark_observe_guard(tmp_path: Path) -> None:
    """回归测试：买空商店自动补齐 sold_shop_slots、1 本升级按钮按 slot 2 左移、买卡二次点击落底部确认栏且 observe 异常不崩进程。"""
    owner = _make_controller(tmp_path)
    geo = owner.geo
    # 1) 买空商店时，level=1 活跃列 [2, 3, 4, 5] 全部进入 sold_shop_slots，避免 AlphaArkError 误判未确认
    ms = PacketMatchState(width=1280, height=720, round_num=1, level=1, money=0, shop_capacity=4, is_rest_phase=True)
    st = ms.to_live_screen_state(geo=geo)
    assert set([2, 3, 4, 5]).issubset(set(st.sold_shop_slots))
    # 1 本升级按钮必须位于最左激活卡（slot 2）左侧，而非 6 本时的 slot 0 左侧
    rect2 = geo.shop_card_rect(2, 1280, 720, theme="terminal")
    rect0 = geo.shop_card_rect(0, 1280, 720, theme="terminal")
    assert st.upgrade_button_center is not None
    assert abs(st.upgrade_button_center[0] - round(rect2.center.x - rect2.w * 192.0 / 208.0)) <= 2
    assert st.upgrade_button_center[0] > rect0.x + 120

    # 2) buy_shop_card 传入底部「确认购买」按钮坐标（720p classic 约 y=684，明显低于卡中 tap_point）
    captured_buy: list[dict[str, Any]] = []

    class _ConfirmCaptureActor(_DummyActor):
        def buy_shop_card(self, slot: int, *, shop_expanded: bool, card_name: str = "", tap_point=None, confirm_point=None) -> None:
            captured_buy.append({"slot": slot, "tap_point": tap_point, "confirm_point": confirm_point, "card_name": card_name})

    src_empty = _ScriptedPacketSource([[]])
    pfc = PacketFastController(src_empty, owner=owner, brain=None, actor=_ConfirmCaptureActor())
    ms2 = PacketMatchState(
        width=1280,
        height=720,
        round_num=1,
        level=1,
        money=4,
        shop_capacity=4,
        is_rest_phase=True,
        shop_cards={5: {"slot": 5, "name": "烈夏", "kind": "operator", "bought": False, "price": 2}},
    )
    st2 = ms2.to_live_screen_state(geo=owner.geo)
    pfc._buy_shop_card_safe(5, st2, owner.geo)
    assert len(captured_buy) == 1
    assert captured_buy[0]["confirm_point"] is not None
    assert captured_buy[0]["confirm_point"][1] > captured_buy[0]["tap_point"][1] + 25
    assert 670 <= captured_buy[0]["confirm_point"][1] <= 700

    # 3) AlphaArk observe 抛异常时不崩溃，优雅降级并输出可读日志
    class _BrokenAlphaArkBrain:
        is_alphaark = True

        def observe(self, _owner: Any, _st: Any) -> Any:
            raise RuntimeError("模拟商店未确认异常")

    ev_r1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 1, "money": 2, "level": 1, "hp": 18, "is_rest_phase": True},
    )
    pfc_err = PacketFastController(_ScriptedPacketSource([[ev_r1]]), owner=owner, brain=_BrokenAlphaArkBrain(), actor=_DummyActor())
    status_logs: list[str] = []
    res = pfc_err.execute_rest_turn_packet_fast({"dry_run": True}, on_status=status_logs.append)
    assert res["ok"] is True
    assert any("AlphaArk 观测未通过" in m for m in status_logs)


def test_mumu_prefers_enhanced_input_without_touch_helpers() -> None:
    """能同时提供增强截图与输入时选用增强触控。其他 ADB 设备保留原配置。"""
    import types
    import run_live

    mumu_by_name = types.SimpleNamespace(
        name="MuMu安卓设备-MuMuPlayer v5+",
        adb_path="D:/MuMu/adb.exe",
        address="127.0.0.1:16384",
        screencap_methods=64,
        input_methods=-1,
        config={"extras": {"mumu": {"enable": True, "index": 0}}},
    )
    mumu_by_cfg = types.SimpleNamespace(
        name="AndroidDevice",
        adb_path="adb.exe",
        address="127.0.0.1:16384",
        screencap_methods=64,
        input_methods=-1,
        config={"extras": {"mumu": {"enable": True}}},
    )
    other_adb = types.SimpleNamespace(
        name="BlueStacks",
        adb_path="C:/BlueStacks/adb.exe",
        address="127.0.0.1:5555",
        screencap_methods=1,
        input_methods=-1,
        config={},
    )

    assert run_live._is_mumu_adb_target(mumu_by_name) is True
    assert run_live._is_mumu_adb_target(mumu_by_cfg) is True
    assert run_live._is_mumu_adb_target(other_adb) is False

    from maa.controller import MaaAdbInputMethodEnum as Input
    for target in (mumu_by_name, mumu_by_cfg):
        assert run_live._resolve_adb_input_methods(target) == Input.EmulatorExtras
        target.input_methods = Input.Default
        assert run_live._resolve_adb_input_methods(target) == Input.AdbShell
    assert run_live._resolve_adb_input_methods(other_adb) == -1


def test_round_entry_settle_ack_timeout_retry_and_pause_not_exit(tmp_path: Path) -> None:
    """回归测试：入场稳态等待、首超时点空白+迟到包防重击、重试失败自动切人工暂停（不退进程）。"""

    class _DynamicActionSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._queue: list[PacketEvent] = list(initial)
            self._state = "idle"
            self._seen = 0

        def push(self, ev: PacketEvent) -> None:
            self._queue.append(ev)

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._queue:
                return []
            out = list(self._queue)
            self._queue.clear()
            self._state = "active_plaintext"
            self._seen += len(out)
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(
                state=self._state,
                source_kind=self.source_kind,
                packets_seen=self._seen,
                plaintext_events=self._seen,
            )

        def is_eof(self) -> bool:
            return False

    class _BuyOnceBrain:
        def __init__(self) -> None:
            self.calls = 0

        def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
            del blocked
            self.calls += 1
            if self.calls == 1:
                return 5, 0.9  # ACT_BUY_START + 5
            return 100, 0.5  # ACT_END_BALANCED

    # (A) 首次超时后 dismiss_detail 期间迟到回执到达 -> 绝不二次补点买卡，直接继续
    ev_r1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 1,
            "money": 6,
            "level": 1,
            "hp": 30,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "shop_cards": [{"slot": 5, "name": "镜匠", "price": 2}],
        },
    )
    src_late = _DynamicActionSource([ev_r1])
    owner_a = _make_controller(tmp_path / "case_a")
    buy_hits: list[int] = []
    dismiss_hits: list[int] = []

    class _LateAckActor(_DummyActor):
        def buy_shop_card(self, slot: int, *, shop_expanded: bool, card_name: str = "", tap_point=None, confirm_point=None) -> None:
            del shop_expanded, card_name, tap_point, confirm_point
            buy_hits.append(int(slot))

        def dismiss_detail(self) -> None:
            dismiss_hits.append(1)
            # 模拟回执只是晚到了 0.2s，在 dismiss_detail 期间刚好进队列
            src_late.push(PacketEvent(seq=2, ts=1.5, kind="action_ack", payload={"action": "buy", "money": 4}))

    pfc_a = PacketFastController(
        src_late,
        owner=owner_a,
        brain=_BuyOnceBrain(),
        actor=_LateAckActor(),
        ack_timeout_sec=0.05,
        poll_interval_sec=0.01,
    )
    t0 = time.monotonic()
    res_a = pfc_a.execute_rest_turn_packet_fast(
        {
            "dry_run": False,
            "auto_ready": False,
            "round_entry_settle_sec": 0.08,
            "ack_timeout_retries": 1,
            "pause_on_ack_timeout": True,
        }
    )
    elapsed_a = time.monotonic() - t0
    assert elapsed_a >= 0.06, "新回合应执行入场稳态等待"
    assert res_a["ok"] is True
    assert dismiss_hits == [1]
    assert buy_hits == [5], f"迟到回执到达后禁止重复点击购买，实际={buy_hits}"
    assert pfc_a._settled_round == 1

    # (B) 重试后仍无回执 + pause_on_ack_timeout=True -> 切入人工接管暂停而不以异常退出
    src_hang = _DynamicActionSource([ev_r1])
    owner_b = _make_controller(tmp_path / "case_b")
    owner_b._write_manual_control({**owner_b.read_manual_control(), "force_continue": False})
    retry_buy_hits: list[int] = []
    retry_dismiss_hits: list[int] = []

    class _NoAckActor(_DummyActor):
        def buy_shop_card(self, slot: int, *, shop_expanded: bool, card_name: str = "", tap_point=None, confirm_point=None) -> None:
            del shop_expanded, card_name, tap_point, confirm_point
            retry_buy_hits.append(int(slot))

        def dismiss_detail(self) -> None:
            retry_dismiss_hits.append(1)

    pfc_b = PacketFastController(
        src_hang,
        owner=owner_b,
        brain=_BuyOnceBrain(),
        actor=_NoAckActor(),
        ack_timeout_sec=0.04,
        poll_interval_sec=0.01,
    )
    logs_b: list[str] = []
    res_b = pfc_b.execute_rest_turn_packet_fast(
        {
            "dry_run": False,
            "auto_ready": False,
            "round_entry_settle_sec": 0.0,
            "ack_timeout_retries": 1,
            "pause_on_ack_timeout": True,
        },
        on_status=logs_b.append,
    )
    assert res_b["ok"] is True
    assert res_b["paused"] is True
    assert res_b["degraded_reason"] == "ack_timeout_paused"
    assert retry_dismiss_hits == [1]
    assert retry_buy_hits == [5, 5]
    assert owner_b.read_manual_control()["paused"] is True
    assert any("人工接管暂停" in m for m in logs_b)


def test_alphaark_final_reposition_board_packet_fast_swaps_and_reaims(tmp_path: Path) -> None:
    """回归测试：AlphaArk 采购结束后通过纯抓包 s2c:328 回执完成互换破环与原地转向，且零 OCR/零点查/零复核。"""
    from types import SimpleNamespace
    from agent.actions import NativeMaaActions

    class _SwapSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._queue: list[PacketEvent] = list(initial)
            self._seq = max((e.seq for e in initial), default=0)
            self._state = "idle"

        def push_layout_ack(self) -> None:
            self._seq += 1
            self._queue.append(
                PacketEvent(
                    seq=self._seq,
                    ts=float(self._seq),
                    kind="action_ack",
                    payload={"action": "layout", "is_rest_phase": True},
                )
            )

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._queue:
                return []
            out = list(self._queue)
            self._queue.clear()
            self._state = "active_plaintext"
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind, packets_seen=self._seq, plaintext_events=self._seq)

        def is_eof(self) -> bool:
            return False

    ev_r2 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 2,
            "money": 0,
            "level": 1,
            "hp": 25,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "units": [
                {"col": 1, "row": 1, "name": "折桠", "facing": "right"},
                {"col": 2, "row": 1, "name": "褐果", "facing": "right"},
                {"col": 3, "row": 1, "name": "杰克", "facing": "right"},
            ],
        },
    )
    src = _SwapSource([ev_r2])
    owner = _make_controller(tmp_path)

    class _FakeSeat:
        def __init__(self) -> None:
            self.pieces = {
                1: {"cell": (1, 1), "dir": "right", "name": "折桠"},
                2: {"cell": (2, 1), "dir": "right", "name": "褐果"},
                3: {"cell": (3, 1), "dir": "right", "name": "杰克"},
            }
            self.state = {
                "tiles": [(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1)],
            }

        def identity(self, uid: int) -> dict[str, Any]:
            return dict(self.pieces[int(uid)])

    class _FakeAlphaArkBrain:
        is_alphaark = True

        def observe(self, _owner: Any, _st: Any) -> _FakeSeat:
            return _FakeSeat()

        def decide(self, _seat: Any, _st: Any, **_kw: Any) -> Any:
            return SimpleNamespace(kind="end", label="结束休整", raw={})

        def layout(self, _seat: Any) -> dict[str, Any]:
            return {
                "scored": 12,
                "plan": [
                    {"uid": 1, "cell": (2, 1), "dir": "left"},   # 与 uid 2 互换
                    {"uid": 2, "cell": (1, 1), "dir": "down"},   # 与 uid 1 互换
                    {"uid": 3, "cell": (3, 1), "dir": "up"},     # 原地改朝向
                ],
            }

    recorded_moves: list[tuple[int, int, int, int, str, str]] = []

    class _RepositionActor(_DummyActor):
        def reposition_board_unit(
            self,
            from_col: int,
            from_row: int,
            to_col: int,
            to_row: int,
            facing: str,
            *,
            shop_expanded: bool,
            unit_name: str = "",
        ) -> None:
            del shop_expanded
            recorded_moves.append((from_col, from_row, to_col, to_row, facing, unit_name))
            src.push_layout_ack()

    pfc = PacketFastController(
        src,
        owner=owner,
        brain=_FakeAlphaArkBrain(),
        actor=_RepositionActor(),
        ack_timeout_sec=0.3,
        poll_interval_sec=0.005,
    )
    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert res["ok"] is True
    # 互换 2 名干员需借助中转空格 (4,1) 共 3 步 + 原地转向 1 步 = 4 步
    assert len(recorded_moves) == 4, f"期望 4 次终局换位/转向，实际={recorded_moves}"
    assert (3, 1, 3, 1, "up", "杰克") in recorded_moves
    assert any(m[2] == 4 and m[3] == 1 for m in recorded_moves), "互换应自动经由中转空格 (4,1) 破环"
    assert pfc.trace.ocr_calls == 0
    assert pfc.trace.confirm_view_clicks == 0
    assert pfc.trace.post_action_verify_calls == 0

    # 同时验证 NativeMaaActions.reposition_board_unit 在商店收起态原地改朝向时仍触发绕行拖拽（避免 0px 误点击）
    drag_calls: list[dict[str, Any]] = []
    aim_calls: list[str] = []

    class _FakeMaaAct(NativeMaaActions):
        def drag_with_hold(self, start, end, **kwargs) -> None:
            drag_calls.append({"start": start, "end": end, "via": kwargs.get("via")})

        def aim_on_tile(self, target, aim_end, **kwargs) -> None:
            del target, aim_end
            aim_calls.append(str(kwargs.get("label") or ""))

        def _sleep(self, ms: int) -> None:
            del ms

    act = _FakeMaaAct(None, owner.geo, 1280, 720, dry_run=False)
    act.reposition_board_unit(3, 1, 3, 1, "up", shop_expanded=False, unit_name="杰克")
    assert len(drag_calls) == 1 and drag_calls[0]["via"] is not None, "收起态原地改朝向必须带 via 绕行点触发拖拽"
    assert len(aim_calls) == 1

@pytest.mark.parametrize("change", [
    {"round": 3}, {"is_battle": True, "is_rest_phase": False}, {"is_ready": True},
    {"units": [{"col": 2, "row": 1, "name": "折桠", "facing": "right"}]},
    {"map_id": "m03"}, {},
])
def test_alphaark_packet_rechecks_board_after_simulation(tmp_path, change):
    from types import SimpleNamespace
    from unittest.mock import Mock

    payload = {"round": 2, "money": 0, "level": 1, "hp": 25, "map_id": "m01",
               "is_rest_phase": True, "roster_known": True,
               "units": [{"col": 1, "row": 1, "name": "折桠", "facing": "right"}]}
    events = [
        PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round": 1}),
        PacketEvent(seq=3, ts=3.0, kind="round_sync", payload={**payload, **change}),
    ]
    source = SimpleNamespace(
        poll_events=lambda timeout: events,
        status=lambda: PacketIngestStatus(state="listening", source_kind="passive_sniffer"),
    )
    seat = SimpleNamespace(state={"round": 2, "board": [{"uid": 1, "cell": [1, 1], "dir": "right"}]})
    brain = SimpleNamespace(
        is_alphaark=True, observe=lambda owner, st: seat,
        layout=lambda seat: {"plan": [], "sim_rerank": {"used": True}},
    )
    actor = Mock()
    pf = PacketFastController(source, owner=_make_controller(tmp_path), brain=brain, actor=actor)
    pf._consume_events([PacketEvent(seq=2, ts=2.0, kind="round_sync", payload=payload)])
    first_start = pf.state.round_started_mono
    _, ok, paused = pf._reposition_alphaark_board_packet_fast(
        pf.state.to_live_screen_state(), [], dry_run=False, ack_retries=0, pause_on_timeout=False,
        stop_event=None, on_status=None,
    )
    assert ok is (not change)
    assert not paused
    assert pf.trace.degraded_reason == ("phase_changed" if change else "")
    assert not actor.method_calls
    assert pf.state.last_seq == 3
    if not change:
        assert pf.state.round_started_mono == first_start
    else:
        assert not pf._alphaark_layout_seen


def test_alphaark_final_reposition_is_idempotent_for_same_board(tmp_path: Path) -> None:
    """回归测试：外层等待/暂停循环重复进入休整回合时，同一棋盘的终局站位只能规划并执行一次。"""
    from types import SimpleNamespace

    class _LayoutSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._queue: list[PacketEvent] = list(initial)
            self._seq = max((e.seq for e in initial), default=0)
            self._state = "idle"

        def push_layout_ack(self) -> None:
            self._seq += 1
            self._queue.append(
                PacketEvent(
                    seq=self._seq,
                    ts=float(self._seq),
                    kind="action_ack",
                    payload={"action": "layout", "is_rest_phase": True},
                )
            )

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._queue:
                return []
            out = list(self._queue)
            self._queue.clear()
            self._state = "active_plaintext"
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind, packets_seen=self._seq, plaintext_events=self._seq)

        def is_eof(self) -> bool:
            return False

    names = ("折桠", "褐果", "杰克")
    positions = {name: (idx + 1, 1) for idx, name in enumerate(names)}
    dirs = {name: "right" for name in names}
    ev = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 2,
            "money": 0,
            "level": 1,
            "hp": 25,
            "map_id": "m01",
            "is_rest_phase": True,
            "roster_known": True,
            "units": [{"col": positions[name][0], "row": 1, "name": name, "facing": "right"} for name in names],
        },
    )
    src = _LayoutSource([ev])
    owner = _make_controller(tmp_path)

    class _FakeSeat:
        def __init__(self) -> None:
            self.pieces = {
                uid: {"cell": positions[name], "dir": dirs[name], "name": name}
                for uid, name in enumerate(names, 1)
            }
            self.state = {
                "round": 2,
                "map": "m01",
                "tiles": [(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1)],
                "board": [
                    {
                        "uid": uid,
                        "name": name,
                        "elite": False,
                        "items": [],
                        "cell": list(positions[name]),
                        "dir": dirs[name],
                    }
                    for uid, name in enumerate(names, 1)
                ],
            }

        def identity(self, uid: int) -> dict[str, Any]:
            return dict(self.pieces[int(uid)])

    recorded_moves: list[tuple[int, int, int, int, str, str]] = []
    layout_calls: list[int] = []

    class _RepositionActor(_DummyActor):
        def reposition_board_unit(
            self,
            from_col: int,
            from_row: int,
            to_col: int,
            to_row: int,
            facing: str,
            *,
            shop_expanded: bool,
            unit_name: str = "",
        ) -> None:
            del shop_expanded
            recorded_moves.append((from_col, from_row, to_col, to_row, facing, unit_name))
            positions[unit_name] = (to_col, to_row)
            dirs[unit_name] = facing
            src.push_layout_ack()

    class _AlternatingBrain:
        is_alphaark = True

        def observe(self, _owner: Any, _st: Any) -> _FakeSeat:
            return _FakeSeat()

        def decide(self, _seat: Any, _st: Any, **_kw: Any) -> Any:
            return SimpleNamespace(kind="end", label="结束休整", raw={})

        def layout(self, _seat: Any) -> dict[str, Any]:
            layout_calls.append(1)
            if len(layout_calls) == 1:
                return {
                    "scored": 12,
                    "plan": [
                        {"uid": 1, "cell": (2, 1), "dir": "left"},
                        {"uid": 2, "cell": (1, 1), "dir": "down"},
                        {"uid": 3, "cell": (3, 1), "dir": "up"},
                    ],
                }
            # 若外层循环继续重规划，下一次会给出另一套方案；正确实现不应再调用到这里。
            return {
                "scored": 12,
                "plan": [
                    {"uid": 1, "cell": (1, 1), "dir": "right"},
                    {"uid": 2, "cell": (2, 1), "dir": "right"},
                    {"uid": 3, "cell": (3, 1), "dir": "right"},
                ],
            }

    pfc = PacketFastController(
        src,
        owner=owner,
        brain=_AlternatingBrain(),
        actor=_RepositionActor(),
        ack_timeout_sec=0.3,
        poll_interval_sec=0.005,
    )
    res1 = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert res1["ok"] is True
    first_moves = list(recorded_moves)
    assert first_moves, "首次终局规划应执行换位/转向"
    assert layout_calls == [1]

    # 同一回合、同一棋盘再次进入休整回合：不得重跑模型、不得继续来回换位。
    res2 = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert res2["ok"] is True
    assert layout_calls == [1], "相同棋盘不应再次规划站位"
    assert recorded_moves == first_moves, "相同棋盘不应再次执行换位动作"

    # 棋盘真的发生变化（例如玩家手动调整/新上场）后应允许重新规划一次。
    positions["杰克"] = (4, 1)
    dirs["杰克"] = "right"
    pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert len(layout_calls) == 2, "棋盘变化后应允许重新评估站位"

    pfc.state.match_epoch += 1
    pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert len(layout_calls) == 3, "连打新局遇到同回合相同棋盘不能沿用上局的去重记录"


def test_run_auto_loop_waits_when_pause_before_ready(tmp_path: Path) -> None:
    """回归测试：开启「每回合摆完暂停等我纠正」时，抓包自动循环每回合只执行一次完整休整，随后静默等待人工操作。"""
    class _IdleRestSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self) -> None:
            self._state = "idle"

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    pfc = PacketFastController(_IdleRestSource(), poll_interval_sec=0.01)
    pfc._consume_events([
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round": 6,
                "money": 5,
                "level": 3,
                "hp": 20,
                "map_id": "m11",
                "is_rest_phase": True,
                "roster_known": True,
            },
        )
    ])
    assert pfc.state.is_rest_phase and pfc.state.roster_known
    mc = {
        "paused": False,
        "pause_before_ready": True,
        "pending_commands": [],
        "auto_equip": True,
    }
    pfc._read_manual_control_safe = lambda: dict(mc)
    calls: list[dict[str, Any]] = []
    logs: list[str] = []

    def _fake_rest_turn(cfg: dict[str, Any], *, stop_event: Any = None, on_status: Any = None) -> dict[str, Any]:
        del stop_event, on_status
        calls.append(dict(cfg))
        return {
            "ok": True,
            "degraded": False,
            "degraded_reason": "",
            "actions": ["结束休整"],
            "ready_clicked": bool(cfg.get("ready_only")) and not mc["pause_before_ready"],
            "observe_aborted": False,
            "paused": False,
        }

    pfc.execute_rest_turn_packet_fast = _fake_rest_turn
    stop_ev = threading.Event()
    thread = threading.Thread(
        target=lambda: pfc.run_auto_loop(
            {"mode": "auto", "dry_run": False, "auto_ready": True, "live_wait": True},
            max_rounds=2,
            stop_event=stop_ev,
            on_status=logs.append,
        ),
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 2.0
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    assert len(calls) == 1, "暂停纠正期间不应反复重新进入休整回合"
    assert any("等待主人纠正" in line for line in logs)

    # 主人关闭“摆完暂停”后，只需补点就绪，不能重新跑站位规划覆盖手动调整。
    mc["pause_before_ready"] = False
    deadline = time.monotonic() + 2.0
    while len(calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop_ev.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert len(calls) == 2, f"关闭暂停后应执行一次就绪收尾，实际调用={len(calls)}"
    assert calls[1].get("ready_only") is True, "关闭暂停后应只点就绪并保留主人手动调整的站位"

@pytest.mark.parametrize("alphaark", [True, False])
def test_hybrid_hold_then_ready_keeps_manual_changes(tmp_path: Path, monkeypatch, alphaark: bool) -> None:
    """桌面自动托管经过后台桥接，等待纠正时不能再跑一次采购、部署或首领摆位。"""
    from types import SimpleNamespace
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    manual = dict(owner.read_manual_control(), pause_before_ready=True)
    monkeypatch.setattr(owner, "read_manual_control", lambda: dict(manual))
    decisions, layouts, messages = [], [], []

    def end_turn(*_args, **_kwargs):
        decisions.append(1)
        return SimpleNamespace(kind="end") if alphaark else (ACT_END_BALANCED, 0.5)

    brain = SimpleNamespace(is_alphaark=alphaark, observe=lambda *_: object(),
                            decide=end_turn, predict_live_action=end_turn)
    event = PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "round": 14, "money": 5, "level": 3, "hp": 16, "map_id": "m11",
        "is_rest_phase": True, "roster_known": True,
    })
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([[event]]), owner=owner, brain=brain,
                                    round_entry_settle_sec=0, ack_timeout_sec=0.05,
                                    on_status=messages.append)
    owner._packet_bridge = bridge
    bridge._poll_once_locked()

    def layout(st, *_args, **_kwargs):
        layouts.append("layout")
        return st, True, False

    def deploy(st, *_args, **_kwargs):
        layouts.append("deploy")
        return st, True

    monkeypatch.setattr(bridge.pf, "_reposition_alphaark_board_packet_fast", layout)
    monkeypatch.setattr(bridge.pf, "_reposition_onnx_board_packet_fast", layout)
    monkeypatch.setattr(bridge.pf, "_deploy_onnx_board_packet_fast", deploy)
    actor = _DummyActor()
    config = {"mode": "auto", "auto_ready": True}
    first = bridge.execute_rest_turn(None, config, actor=actor)
    assert first["ok"] and not first["ready_clicked"] and not actor.calls
    expected = ["layout"] if alphaark else ["deploy", "layout"]
    assert decisions == [1] and layouts == expected
    # If the task was already scheduled when the player requested a pause, it must also be harmless.
    again = bridge.execute_rest_turn(None, config, actor=actor)
    assert not again["ready_clicked"] and decisions == [1] and layouts == expected
    assert len([msg for msg in messages if "等待主人纠正" in msg]) == 1
    for _ in range(2):
        ok, info = owner.check_rest_phase(None, None)
        assert not ok and not info["is_ready"] and info["source"] == "packet_fast_wait_manual"
    manual.update(pause_before_ready=False, paused=True)
    assert not owner.check_rest_phase(None, None)[0]
    manual.update(paused=False)
    assert owner.check_rest_phase(None, None)[0]
    resumed = bridge.execute_rest_turn(None, config, actor=actor)
    assert resumed["ready_clicked"] and actor.calls == [("click_ready",)]
    assert decisions == [1] and layouts == expected
    assert "ready_only" not in config


def test_hybrid_hold_is_scoped_to_match_and_round(tmp_path: Path, monkeypatch) -> None:
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    state = dict(owner.read_manual_control(), pause_before_ready=True)
    monkeypatch.setattr(owner, "read_manual_control", lambda: dict(state))
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([]), owner=owner, brain=None, round_entry_settle_sec=0)
    st = bridge.pf.state
    st.round_num, st.roster_known, st.is_rest_phase = 1, True, True
    calls = []

    def finish(cfg, **kwargs):
        calls.append(cfg.get("ready_only", False))
        return {"ok": True, "ready_clicked": False, "waiting_for_ready": True}

    monkeypatch.setattr(bridge.pf, "execute_rest_turn_packet_fast", finish)
    bridge.execute_rest_turn(None)
    bridge.execute_rest_turn(None)
    assert calls == [False]
    st.match_epoch += 1
    bridge.execute_rest_turn(None)
    st.round_num = 2
    bridge.execute_rest_turn(None)
    assert calls == [False, False, False]


def test_hybrid_ready_arrives_after_scheduling(tmp_path: Path, monkeypatch) -> None:
    """A player may click ready while the pipeline is scheduling a rest action."""
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    ready = PacketEvent(seq=2, ts=2., kind="action_ack", payload={"round": 14, "action": "ready", "is_ready": True})
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([[ready]]), owner=owner, brain=None)
    st = bridge.pf.state
    st.round_num, st.roster_known, st.is_rest_phase = 14, True, True
    assert bridge.is_rest_turn_ready()[0]
    monkeypatch.setattr(bridge.pf, "execute_rest_turn_packet_fast", lambda *a, **kw: pytest.fail("already ready"))
    assert not bridge.execute_rest_turn(None)["ready_clicked"]
    assert st.is_ready


def test_teammate_progress_does_not_reopen_our_confirmed_rest_turn(tmp_path, monkeypatch):
    from agent.packet_fast import BackgroundPacketBridge

    bridge = BackgroundPacketBridge(_ScriptedPacketSource([]), owner=_make_controller(tmp_path), brain=None)
    st = bridge.pf.state
    st.round_num, st.my_seat, st.roster_known, st.is_rest_phase = 14, 3, True, True
    bridge._recover_turn((st.match_epoch, 14), "ack_timeout", {})
    # The local ready reply can arrive before OCR's submit routine returns.
    for seq, fields in enumerate((
        {"source_msg": 307, "is_ready": True},
        {"source_msg": 310, "is_ready": True, "player_state": 3},
        {"source_msg": 310, "team_states": [{"seat": 2, "state": 3}]},
    ), 1):
        ev = PacketEvent(seq=seq, ts=float(seq), kind="round_sync", payload={
            "round_num": 14, "my_seat": 3, "is_rest_phase": True, "is_battle": False, **fields,
        })
        st.apply_event(ev)
        bridge._handle_round_or_match_transition([ev])
    assert st.is_ready and not bridge.is_rest_turn_ready()[0]
    monkeypatch.setattr(bridge.pf, "execute_rest_turn_packet_fast", lambda *a, **kw: pytest.fail("already ready"))
    assert not bridge.execute_rest_turn(None)["ready_clicked"]
    st.apply_event(PacketEvent(seq=4, ts=4., kind="round_sync", payload={
        "source_msg": 310, "round_num": 14, "my_seat": 3, "player_state": 2, "is_ready": False,
    }))
    assert not st.is_ready and bridge.is_rest_turn_ready()[0]


@pytest.mark.parametrize("change", [
    {"round_num": 15}, {"round_num": 1}, {"my_seat": 1}, {"source_msg": 302},
    {"is_decision_phase": True}, {"is_battle": True, "is_rest_phase": False},
    {"is_rest_phase": False}, {"is_spectating": True}, {"player_state": 1},
])
def test_team_update_never_carries_ready_to_other_phase_or_player(change):
    st = PacketMatchState(round_num=14, my_seat=3, is_rest_phase=True, is_ready=True)
    st.apply_event(PacketEvent(seq=2, ts=2., kind="round_sync", payload={
        "source_msg": 310, "round_num": 14, "my_seat": 3, "is_rest_phase": True,
        "team_states": [{"seat": 2, "state": 3}], **change,
    }))
    assert not st.is_ready


def test_ready_only_does_not_confirm_next_turn() -> None:
    actor = _DummyActor()
    following = PacketEvent(seq=2, ts=2., kind="round_sync", payload={
        "round": 15, "is_rest_phase": True, "roster_known": True,
    })
    pf = PacketFastController(_ScriptedPacketSource([[following]]), actor=actor, ack_timeout_sec=0.05)
    pf.state.round_num, pf.state.roster_known, pf.state.is_rest_phase = 14, True, True
    paused = pf.execute_rest_turn_packet_fast({"auto_ready": True, "ready_only": True})
    assert pf.state.round_num == 15 and not paused["ready_clicked"] and not actor.calls


def test_background_packet_bridge_hybrid_check_execute_and_graded_ocr_fallback(tmp_path: Path) -> None:
    """回归测试：混合全托管 BackgroundPacketBridge 实现零 OCR 休整/战斗门控、分级 OCR 兜底隔离与确认准备弹窗兼容。"""
    import numpy as np
    from unittest import mock
    from agent.packet_fast import BackgroundPacketBridge

    class _BridgeSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self) -> None:
            self._queue: list[PacketEvent] = []
            self._state = "listening"
            self._seen = 0

        def push(self, *evs: PacketEvent) -> None:
            self._queue.extend(evs)

        def open(self) -> None:
            self._state = "listening"

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._queue:
                return []
            out = list(self._queue)
            self._queue.clear()
            self._state = "active_plaintext"
            self._seen += len(out)
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(
                state=self._state,
                source_kind=self.source_kind,
                packets_seen=self._seen,
                plaintext_events=self._seen,
            )

        def is_eof(self) -> bool:
            return False

    class _EndOnlyBrain:
        def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
            del blocked
            return 100, 0.5  # ACT_END_BALANCED

    owner = _make_controller(tmp_path)
    src = _BridgeSource()
    bridge = BackgroundPacketBridge(
        src,
        owner=owner,
        brain=_EndOnlyBrain(),
        ack_timeout_sec=0.1,
        poll_interval_sec=0.01,
        round_entry_settle_sec=0.0,
    )
    owner._packet_bridge = bridge
    fake_img = np.zeros((900, 1600, 3), dtype=np.uint8)

    # 1) 中途接入暂缺名册（roster_known=False）-> is_rest_turn_ready=False -> execute_rest_turn 分级回退 OCR 且挂起后台投影
    src.push(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="action_ack",
            payload={"action": "layout", "round": 1, "is_rest_phase": True, "roster_known": False},
        )
    )
    bridge._poll_once_locked()
    ready_1, reason_1 = bridge.is_rest_turn_ready()
    assert ready_1 is False
    assert "暂缺干员名册" in reason_1

    ocr_fallback_ran: list[bool] = []

    def _fake_ocr_body(_ctx: Any, _ctrl: Any, _cfg: dict[str, Any]) -> dict[str, Any]:
        # 验证 OCR 兜底执行期间后台投影已被挂起，但收到完整名册包仍会被 pf.state 吸收供下回合切回抓包
        assert bridge._projection_suspended is True
        sentinel_state = object()
        owner._last_live_state = sentinel_state
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="round_sync",
                payload={"round": 2, "money": 6, "level": 1, "hp": 30, "map_id": "m01", "is_rest_phase": True, "roster_known": True},
            )
        )
        bridge._poll_once_locked()
        assert owner._last_live_state is sentinel_state, "OCR 兜底期间后台不得并发覆盖 owner._last_live_state"
        ocr_fallback_ran.append(True)
        return {"fallback_ocr": True}

    with mock.patch.object(owner, "_execute_rest_turn_ocr_body", side_effect=_fake_ocr_body):
        fb_res = owner.execute_rest_turn(None, None, "{}")
    assert fb_res == {"fallback_ocr": True}
    assert ocr_fallback_ran == [True]
    assert bridge._projection_suspended is False

    # 2) 下回合 R2 名册已就绪 -> check_rest_phase 零 OCR 直接命中并同步实际分辨率 1600x900
    with mock.patch.object(owner.vision, "read_state", side_effect=AssertionError("抓包就绪时不得调用 OCR read_state")):
        hit2, det2 = owner.check_rest_phase(None, fake_img)
    assert hit2 is True
    assert det2["source"] == "packet_fast"
    assert det2["round"] == 2
    assert (bridge.pf.state.width, bridge.pf.state.height) == (1600, 900)

    # 3) 执行 R2 抓包回合：点击准备就绪后故意不发服务端回执（模拟弹出「确认准备」本地二次弹窗），
    #    不得将 trace.degraded_reason 污染为 ack_timeout，且立刻进入 is_in_battle() 零 OCR 门控
    ready_clicks: list[int] = []

    class _ReadyOnlyActor(_DummyActor):
        def click_ready(self) -> None:
            ready_clicks.append(1)

    res_r2 = bridge.execute_rest_turn(None, {"mode": "auto", "auto_ready": True}, actor=_ReadyOnlyActor())
    assert res_r2["ok"] is True
    assert res_r2["ready_clicked"] is True
    assert ready_clicks == [1]
    assert bridge.pf.trace.degraded_reason == ""
    assert bridge.is_in_battle() is True

    with mock.patch.object(owner.vision, "read_state", side_effect=AssertionError("战斗期不得调用 OCR read_state")):
        hit_battle, det_battle = owner.check_rest_phase(None, fake_img)
    assert hit_battle is False
    assert det_battle["source"] == "packet_fast"

    # 4) 收到 R3 休整报文后，自动解除 _last_ready_round 并无缝恢复纯抓包休整回合
    src.push(
        PacketEvent(
            seq=3,
            ts=3.0,
            kind="round_sync",
            payload={"round": 3, "money": 8, "level": 2, "hp": 28, "map_id": "m01", "is_rest_phase": True, "roster_known": True},
        )
    )
    bridge._poll_once_locked()
    assert bridge.is_in_battle() is False
    assert bridge.is_rest_turn_ready() == (True, "")


def test_zero_ocr_client_ui_gate_waits_for_shop_and_auto_expands_collapsed_shop(tmp_path: Path) -> None:
    """回归测试：服务端早于客户端发包时，零 OCR 客户端画面门控拦截过早点击，商店收起态自动先展开再刷新。"""
    import numpy as np
    from types import SimpleNamespace
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    vis = owner.vision

    # 1) 构造 1280x720 模拟帧：非全黑背景（避免触发全黑测试跳过）
    battle_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    assert vis.is_rest_ui_ready_fast(battle_frame) == (False, False)

    # 2) 仅绘制右上角青绿色「准备就绪」按钮（商店尚未滑出 / 收起态）
    ready_only = battle_frame.copy()
    rp = owner.geo.ready_btn(1280, 720, 1.0)
    # BGR=(140, 190, 40) -> HSV 约 H=83, S=201, V=190（青绿）
    ready_only[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)
    assert vis.is_rest_ui_ready_fast(ready_only) == (True, False)

    # 3) 再绘制天蓝色「冻结」按钮（即使 0 金导致刷新变灰也能毫秒级判定商店已展开）
    expanded_0gold = ready_only.copy()
    fp = owner.geo.freeze_btn(1280, 720, 1.0)
    # BGR=(235, 190, 95) -> HSV 约 H=100, S=152, V=235（天蓝）
    expanded_0gold[fp.y - 16 : fp.y + 18, fp.x - 85 : fp.x + 40] = (235, 190, 95)
    assert vis.is_rest_ui_ready_fast(expanded_0gold) == (True, True)

    # 4) 验证 BackgroundPacketBridge.check_client_ui_gate 状态机
    ev_r2 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 2, "money": 5, "level": 1, "hp": 18, "map_id": "m03", "is_rest_phase": True, "roster_known": True},
    )
    src = _ScriptedPacketSource([[ev_r2]])
    now = [100.0]
    bridge = BackgroundPacketBridge(src, owner=owner, brain=None)
    bridge._poll_once_locked()

    ok_b, rsn_b = bridge.check_client_ui_gate(battle_frame, vis, clock_fn=lambda: now[0])
    assert ok_b is False and rsn_b == "waiting_client_rest_ui"

    now[0] = 104.0
    ok_r1, rsn_r1 = bridge.check_client_ui_gate(ready_only, vis, clock_fn=lambda: now[0])
    assert ok_r1 is False and rsn_r1 == "waiting_shop_open"

    now[0] = 108.0  # 准备就绪已出现 4.0s 但商店仍收起 -> 放行并标记 shop_expanded=False 触发主动展开
    ok_r2, rsn_r2 = bridge.check_client_ui_gate(ready_only, vis, clock_fn=lambda: now[0])
    assert ok_r2 is True and rsn_r2 == "ready_shop_collapsed"
    assert bridge.pf.state.shop_expanded is False

    ok_exp, rsn_exp = bridge.check_client_ui_gate(expanded_0gold, vis, clock_fn=lambda: now[0])
    assert ok_exp is True and rsn_exp == "ui_and_shop_ready"
    assert bridge.pf.state.shop_expanded is True

    # 5) 验证实机刷新动作前，若零 OCR 截屏显示商店收起，必须先点展开商店再点刷新（且 ocr_calls==0）
    class _FakeJob:
        def __init__(self, img) -> None:
            self.succeeded = True
            self._img = img

        def wait(self):
            return self

        def get(self):
            return self._img

    class _FakeCtrl:
        def __init__(self, frame) -> None:
            self.frame = frame

        def post_screencap(self):
            return _FakeJob(self.frame)

    call_seq: list[str] = []

    class _LiveShopActor(_DummyActor):
        def __init__(self, ctrl) -> None:
            super().__init__()
            self.ctrl = ctrl
            self.k = 1.0

        def ensure_shop_open(self, shop_expanded: bool) -> None:
            if not shop_expanded:
                call_seq.append("open_shop")
                self.ctrl.frame = expanded_0gold

        def refresh_shop(self, *, shop_expanded: bool, button_center=None) -> None:
            del shop_expanded, button_center
            call_seq.append("refresh")

    from agent.packet_fast import ACT_END_BALANCED as _PF_ACT_END, ACT_REFRESH as _PF_ACT_REFRESH

    class _RefreshOnceBrain:
        def __init__(self) -> None:
            self.n = 0

        def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
            del blocked
            self.n += 1
            return (_PF_ACT_REFRESH, 1.0) if self.n == 1 else (_PF_ACT_END, 0.5)

    ev_ack = PacketEvent(seq=2, ts=2.0, kind="action_ack", payload={"action": "refresh", "money": 4})
    pfc = PacketFastController(
        _ScriptedPacketSource([[ev_r2], [ev_ack]]),
        owner=owner,
        brain=_RefreshOnceBrain(),
        actor=_LiveShopActor(_FakeCtrl(ready_only)),
        ack_timeout_sec=0.3,
        poll_interval_sec=0.005,
    )
    res = pfc.execute_rest_turn_packet_fast({"dry_run": False, "auto_ready": False})
    assert res["ok"] is True
    assert call_seq == ["open_shop", "refresh"], f"商店收起时必须先展开再刷新，实际={call_seq}"
    assert pfc.trace.ocr_calls == 0

    # 6) 回归测试：抓包通道受限（如 UAC 取消）或待命时，绝不得清空 owner 已有的 OCR 场上记忆
    owner.board_unit_records = {(2, 3): "镜匠", (1, 3): "艾丝黛尔"}
    owner.occupied_board_cells = {(2, 3), (1, 3)}

    class _DeniedSource(PacketSource):
        source_kind = "passive_sniffer"

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(
                state="permission_denied_admin_required",
                source_kind=self.source_kind,
                last_error="UAC cancelled",
                fallback_recommended=True,
            )

        def is_eof(self) -> bool:
            return False

    bridge_denied = BackgroundPacketBridge(_DeniedSource(), owner=owner, brain=None)
    bridge_denied._poll_once_locked()
    assert owner.board_unit_records == {(2, 3): "镜匠", (1, 3): "艾丝黛尔"}, "抓包受限时不得清空 OCR 场上记忆"
    assert owner._packet_status["state"] == "permission_denied_admin_required"


def test_facing_aim_clears_diamond_radius_and_deploy_retry_recovers_in_place_facing(tmp_path: Path) -> None:
    """回归测试：720p 下定朝向滑动必须越过白菱形边界（纵>=190px/横>=210px），部署卡在选朝向态时原地补滑直接自愈不重拖。"""
    owner = _make_controller(tmp_path)
    geo = owner.geo
    p0_d, p1_d = geo.facing_aim_segment(3, 1, "down", 1280, 720)
    assert p1_d.y - p0_d.y >= 190, f"down 滑距应越过 174px 白菱形下顶点，实际={p1_d.y - p0_d.y}"
    p0_u, p1_u = geo.facing_aim_segment(3, 1, "up", 1280, 720)
    assert p0_u.y - p1_u.y >= 190
    p0_r, p1_r = geo.facing_aim_segment(3, 1, "right", 1280, 720)
    assert p1_r.x - p0_r.x >= 210
    p0_l, p1_l = geo.facing_aim_segment(3, 1, "left", 1280, 720)
    assert p0_l.x - p1_l.x >= 210

    class _AimRecoverSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._q = list(initial)
            self._state = "listening"

        def push(self, ev: PacketEvent) -> None:
            self._q.append(ev)

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._q:
                return []
            out = list(self._q)
            self._q.clear()
            self._state = "active_plaintext"
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state=self._state, source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    ev_r5 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 5, "money": 6, "level": 2, "hp": 16, "map_id": "m03", "is_rest_phase": True, "roster_known": True},
    )
    src = _AimRecoverSource([ev_r5])
    deploy_calls: list[int] = []
    aim_calls: list[tuple[int, int]] = []

    class _StuckFacingActor(_DummyActor):
        def aim_on_tile(self, target, aim_end, **_kw) -> None:
            aim_calls.append((target.x, aim_end.y))
            src.push(PacketEvent(seq=2, ts=2.0, kind="action_ack", payload={"action": "layout"}))

    pfc = PacketFastController(src, owner=owner, brain=None, actor=_StuckFacingActor(), ack_timeout_sec=0.05, poll_interval_sec=0.01)
    pfc._consume_events(src.poll_events())
    st = pfc.state.to_live_screen_state(geo=geo)
    ack_ok, paused = pfc._wait_ack_with_retry(
        1,
        "上场整备 #7「云迹」-> [3, 1] down",
        lambda: deploy_calls.append(1),
        retries=1,
        pause_on_timeout=True,
        on_status=None,
        live_state=st,
        facing_target=(3, 1, "down"),
    )
    assert ack_ok is True and paused is False
    assert len(aim_calls) == 1, "应先原地补滑锁朝向"
    assert deploy_calls == [], "原地补滑已收到 s2c:328 回执时禁止再从空整备格重复拖拽"

    # 回归测试：迟到的 battle_result(msg=311, round_num=5) 晚于 R6 round_sync 到达时绝不倒退 round_num，
    # 且升级 1->2->4 本时 shop_capacity 同步更新以保证升级按钮坐标左移不偏移
    ms_r = PacketMatchState()
    ms_r.apply_event(PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round_num": 5, "level": 1, "money": 4, "is_rest_phase": True}))
    assert ms_r.shop_capacity == 4
    ms_r.apply_event(PacketEvent(seq=2, ts=2.0, kind="action_ack", payload={"level": 2, "money": 2}))
    assert ms_r.shop_capacity == 5
    ms_r.apply_event(PacketEvent(seq=3, ts=3.0, kind="battle_start", payload={"round_num": 5}))
    ms_r.apply_event(PacketEvent(seq=4, ts=4.0, kind="round_sync", payload={"round_num": 6, "level": 4, "money": 12, "is_rest_phase": True}))
    assert ms_r.round_num == 6
    assert ms_r.shop_capacity == 6
    # 89ms 后迟到的 R5 战报到达 -> round_num 必须保持 6 不倒退
    ms_r.apply_event(PacketEvent(seq=5, ts=4.1, kind="battle_result", payload={"round_num": 5, "source_msg": 311}))
    assert ms_r.round_num == 6, "迟到 311 战报不得将回合号从 6 倒退回 5"


def test_unlimited_default_actions_and_occluded_equip_collapses_shop(tmp_path: Path) -> None:
    """回归测试：默认不设单回合步数上限（支持 >85 步高经济倒转），且装备格被下方整备席遮挡时自动收起商店无遮挡穿装。"""
    import types

    owner = _make_controller(tmp_path)

    class _PushSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._q = list(initial)
            self._seq = max((e.seq for e in initial), default=0)

        def push_ack(self, payload: dict[str, Any] | None = None) -> None:
            self._seq += 1
            self._q.append(PacketEvent(seq=self._seq, ts=float(self._seq), kind="action_ack", payload=dict(payload or {})))

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._q:
                return []
            out = list(self._q)
            self._q.clear()
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="active_plaintext", source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    # (1) 默认无步数上限：连续执行 90 次刷新不应被旧上限 28/80 截断
    ev0 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 10, "money": 95, "level": 5, "hp": 10, "map_id": "m03", "is_rest_phase": True, "roster_known": True},
    )
    src_unlim = _PushSource([ev0])

    from agent.packet_fast import ACT_END_BALANCED as PF_ACT_END, ACT_REFRESH as PF_ACT_REFRESH

    class _Refresh90Brain:
        def __init__(self) -> None:
            self.n = 0

        def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
            del blocked
            if self.n < 90:
                self.n += 1
                return PF_ACT_REFRESH, 1.0
            return PF_ACT_END, 1.0

    class _AckActor(_DummyActor):
        def refresh_shop(self, *, shop_expanded: bool, button_center=None) -> None:
            super().refresh_shop(shop_expanded=shop_expanded, button_center=button_center)
            src_unlim.push_ack({"action": "refresh"})

    pfc_u = PacketFastController(src_unlim, owner=owner, brain=_Refresh90Brain(), actor=_AckActor(), ack_timeout_sec=0.2, poll_interval_sec=0.005)
    res_u = pfc_u.execute_rest_turn_packet_fast({"auto_ready": False})
    assert res_u["ok"] is True
    assert pfc_u.trace.actions_executed == 90, f"默认应无步数上限，实际={pfc_u.trace.actions_executed}"

    # 显式传入 max_actions_per_round 仍按配置截断
    src_cap = _PushSource([ev0])
    class _AckActorCap(_DummyActor):
        def refresh_shop(self, *, shop_expanded: bool, button_center=None) -> None:
            src_cap.push_ack({"action": "refresh"})

    pfc_c = PacketFastController(src_cap, owner=owner, brain=_Refresh90Brain(), actor=_AckActorCap(), ack_timeout_sec=0.2, poll_interval_sec=0.005)
    res_c = pfc_c.execute_rest_turn_packet_fast({"auto_ready": False, "max_actions_per_round": 3})
    assert res_c["ok"] is True
    assert pfc_c.trace.actions_executed == 3

    # (2) 装备格 #4 下方整备 #8 存在干员时，穿装前自动收起商店并在无遮挡收起态拖向目标；穿整备单位用 recall_bench_drop_point
    ev_eq = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 10,
            "money": 7,
            "level": 5,
            "hp": 3,
            "map_id": "m03",
            "is_rest_phase": True,
            "roster_known": True,
            "board": [{"col": 3, "row": 2, "name": "空弦", "elite": True, "facing": "left", "equips": []}],
            "bench": [{"slot": 8, "name": "至简", "elite": False}],
            "equip_bag": [{"slot": 4, "name": "伊比利亚骨刺刀"}],
        },
    )
    src_eq = _PushSource([ev_eq])
    closed_calls: list[bool] = []
    equip_calls: list[tuple[int, int, int, bool]] = []
    equip_px_calls: list[tuple[int, int, int, bool]] = []

    class _EquipActor(_DummyActor):
        def ensure_shop_closed(self, shop_expanded: bool) -> None:
            closed_calls.append(bool(shop_expanded))

        def equip_to_board_cell(self, eq_idx: int, to_col: int, to_row: int, *, shop_expanded: bool) -> None:
            equip_calls.append((eq_idx, to_col, to_row, bool(shop_expanded)))
            src_eq.push_ack({"action": "equip", "equip_bag": []})

        def equip_to_pixel(self, eq_idx: int, target_pt, *, shop_expanded: bool) -> None:
            equip_px_calls.append((eq_idx, int(target_pt.x), int(target_pt.y), bool(shop_expanded)))
            src_eq.push_ack({"action": "equip", "equip_bag": []})

    class _FakeAlphaBrain:
        is_alphaark = True

        def __init__(self) -> None:
            self.step = 0

        def observe(self, _owner, _st):
            return types.SimpleNamespace(
                pieces={
                    10: {"slot": 4, "name": "伊比利亚骨刺刀"},
                    20: {"cell": (3, 2), "name": "空弦"},
                    30: {"slot": 8, "name": "至简"},
                },
                identity=lambda uid: {
                    10: {"slot": 4, "name": "伊比利亚骨刺刀"},
                    20: {"cell": (3, 2), "name": "空弦"},
                    30: {"slot": 8, "name": "至简"},
                }[uid],
                state={"tiles": []},
            )

        def decide(self, _seat, _st, **_kw):
            self.step += 1
            if self.step == 1:
                return types.SimpleNamespace(kind="equip", slot=4, label="使用装备 #4", raw={"item": 10, "target": 20})
            if self.step == 2:
                return types.SimpleNamespace(kind="equip", slot=4, label="给整备穿装", raw={"item": 10, "target": 30})
            return types.SimpleNamespace(kind="end", slot=None, label="结束", raw={})

        def record(self, *_a, **_kw) -> None:
            pass

    actor_eq = _EquipActor()
    pfc_eq = PacketFastController(src_eq, owner=owner, brain=_FakeAlphaBrain(), actor=actor_eq, ack_timeout_sec=0.2, poll_interval_sec=0.005)
    shop_state = {"expanded": True}
    pfc_eq._probe_live_frame_ui = lambda: (shop_state["expanded"], False)

    orig_close = actor_eq.ensure_shop_closed
    def _track_close(exp: bool) -> None:
        orig_close(exp)
        shop_state["expanded"] = False
    actor_eq.ensure_shop_closed = _track_close

    res_eq = pfc_eq.execute_rest_turn_packet_fast({"auto_ready": False})
    assert res_eq["ok"] is True
    assert closed_calls == [True], "eq#4 下方存在 bench#8 时必须先收起商店避让遮挡"
    assert equip_calls == [(4, 3, 2, False)], "收起商店后应使用 shop_expanded=False 无遮挡装备坐标"
    exp_bench_pt = owner.geo.recall_bench_drop_point(8, 1280, 720)
    assert equip_px_calls == [(4, exp_bench_pt.x, exp_bench_pt.y, False)], "给整备区穿装必须使用收起态撤回落点"


def test_onnx_action_id_alignment_blocked_reset_and_stale_ready_recovery(tmp_path: Path) -> None:
    """回归测试：packet_fast 动作 ID 与 env.py/onnx_brain 100% 对齐、ONNX 空操作不误打日志且 ACK 后清 blocked、假就绪超时自愈。"""
    import numpy as np
    from agent import onnx_brain, packet_fast
    from agent.packet_fast import BackgroundPacketBridge

    # 1) 验证所有动作 ID 常量与 onnx_brain (env.py) 完全一致
    for const_name in (
        "ACT_BUY_START",
        "ACT_UPGRADE",
        "ACT_REFRESH",
        "ACT_FREEZE",
        "ACT_SELL_START",
        "ACT_EQUIP_DPS",
        "ACT_EQUIP_TANK",
        "ACT_SELL_EQUIP",
        "ACT_END_BALANCED",
        "ACT_END_FRONTPUSH",
        "ACT_END_TURTLE",
        "ACT_PICK_STRAT_START",
        "ACT_PLACE_START",
    ):
        assert getattr(packet_fast, const_name) == getattr(onnx_brain, const_name), (
            f"{const_name} 不一致: packet_fast={getattr(packet_fast, const_name)} vs onnx_brain={getattr(onnx_brain, const_name)}"
        )

    # 2) 验证 ONNX 动作：空整备卖卡跳过且不刷假日志；升级/刷新/买卡按正确 ID 分派；买卡 ACK 后清空 blocked 允许立即卖卡
    owner = _make_controller(tmp_path)

    class _PushSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._q = list(initial)
            self._seq = max((e.seq for e in initial), default=0)

        def push_ack(self, payload: dict[str, Any] | None = None) -> None:
            self._seq += 1
            self._q.append(PacketEvent(seq=self._seq, ts=float(self._seq), kind="action_ack", payload=dict(payload or {})))

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._q:
                return []
            out = list(self._q)
            self._q.clear()
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="active_plaintext", source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    ev0 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 6,
            "money": 9,
            "level": 1,
            "hp": 12,
            "map_id": "m05",
            "is_rest_phase": True,
            "roster_known": True,
            "shop": [{"slot": 0, "name": "云迹", "cost": 2}],
            "bench": [],
        },
    )
    src = _PushSource([ev0])
    ops: list[str] = []
    status_logs: list[str] = []

    class _RecordingActor(_DummyActor):
        def upgrade_shop(self, *, shop_expanded: bool, upgrade_center=None) -> None:
            del shop_expanded, upgrade_center
            ops.append("upgrade")
            src.push_ack({"action": "upgrade", "level": 2, "money": 7})

        def refresh_shop(self, *, shop_expanded: bool, button_center=None) -> None:
            del shop_expanded, button_center
            ops.append("refresh")
            src.push_ack({"action": "refresh", "money": 6})

        def buy_shop_card(self, slot: int, **_kw) -> None:
            ops.append(f"buy:{slot}")
            src.push_ack({"action": "buy", "money": 4, "bench": [{"slot": 0, "name": "云迹", "elite": False}]})

        def sell_bench_unit(self, slot: int, *, shop_expanded: bool) -> None:
            del shop_expanded
            ops.append(f"sell:{slot}")
            src.push_ack({"action": "sell", "money": 5, "bench": []})

    class _SeqOnnxBrain:
        def __init__(self) -> None:
            self.stage = 0

        def predict_live_action(self, blocked: set[int]) -> tuple[int, float]:
            # 先尝试在空整备区卖 #0（应被前置校验拦截且加入 blocked），再升级(6)->刷新(7)->买#0(0)；
            # 买#0 收到 ACK 后 blocked 被清空，此时再次输出卖 #0(9) 应顺利执行！
            if self.stage == 0 and packet_fast.ACT_SELL_START not in blocked:
                return packet_fast.ACT_SELL_START, 1.0
            self.stage += 1
            seq_map = {
                1: packet_fast.ACT_UPGRADE,
                2: packet_fast.ACT_REFRESH,
                3: packet_fast.ACT_BUY_START,
                4: packet_fast.ACT_SELL_START,
            }
            return seq_map.get(self.stage, packet_fast.ACT_END_BALANCED), 1.0

    pfc = PacketFastController(src, owner=owner, brain=_SeqOnnxBrain(), actor=_RecordingActor(), ack_timeout_sec=0.2, poll_interval_sec=0.005)
    res = pfc.execute_rest_turn_packet_fast({"auto_ready": False}, on_status=status_logs.append)
    assert res["ok"] is True
    assert ops == ["upgrade", "refresh", "buy:0", "sell:0"], f"实际执行序列={ops}"
    sell_logs = [m for m in status_logs if "卖出#0" in m]
    assert len(sell_logs) == 1, f"空整备区跳过卖卡时不应误刷动作日志，实际={status_logs}"

    # 3) 验证假就绪死锁超时自愈（点击准备就绪 >8s 后仍未开战且右上角准备就绪仍在画面 -> 解除 _last_ready_round）
    ev_r6 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 6, "money": 9, "level": 1, "hp": 5, "map_id": "m05", "is_rest_phase": True, "roster_known": True},
    )
    src_r6 = _PushSource([ev_r6])
    heal_logs: list[str] = []
    bridge = BackgroundPacketBridge(src_r6, owner=owner, brain=None, on_status=heal_logs.append)
    bridge._poll_once_locked()
    bridge._last_ready_round = 6
    bridge._last_ready_ts = 100.0
    assert bridge.is_in_battle() is True
    assert bridge.is_rest_turn_ready()[0] is False

    battle_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    ready_frame = battle_frame.copy()
    rp = owner.geo.ready_btn(1280, 720, 1.0)
    ready_frame[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)

    # 未超 8s 不解除
    assert bridge.clear_stale_ready_if_visible(ready_frame, owner.vision, stale_sec=8.0, clock_fn=lambda: 105.0) is False
    assert bridge.is_in_battle() is True
    # 超 8s 但画面已无准备就绪按钮（已开战）不解除
    assert bridge.clear_stale_ready_if_visible(battle_frame, owner.vision, stale_sec=8.0, clock_fn=lambda: 112.0) is False
    assert bridge.is_in_battle() is True
    # 超 8s 且准备就绪仍在画面 -> 立即自愈解除锁定
    assert bridge.clear_stale_ready_if_visible(ready_frame, owner.vision, stale_sec=8.0, clock_fn=lambda: 112.0) is True
    assert bridge.is_in_battle() is False
    assert bridge.is_rest_turn_ready() == (True, "")
    assert any("解除假就绪锁定" in m for m in heal_logs)


def test_alphaark_observe_succeeds_after_equip_collapses_shop_and_aborted_observe_skips_ready(tmp_path: Path) -> None:
    """回归测试：R9/R10 收起商店穿装后再触发撤回/部署（s2c:328 保持 shop_expanded=False）时，
    AlphaArk.observe/layout 仍可正常观测并继续买卡（自动重展商店）与终局换位；且真正观测异常时禁止盲点准备就绪。"""
    import types

    owner = _make_controller(tmp_path)

    class _PushSource(PacketSource):
        source_kind = "passive_sniffer"

        def __init__(self, initial: list[PacketEvent]) -> None:
            self._q = list(initial)
            self._seq = max((e.seq for e in initial), default=0)

        def push_delta(self, kind: str, payload: dict[str, Any]) -> None:
            self._seq += 1
            self._q.append(PacketEvent(seq=self._seq, ts=float(self._seq), kind=kind, payload=dict(payload)))

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._q:
                return []
            out = list(self._q)
            self._q.clear()
            return out

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="active_plaintext", source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    ev_r9 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round": 9,
            "money": 6,
            "level": 4,
            "hp": 18,
            "map_id": "m10",
            "is_rest_phase": True,
            "roster_known": True,
            "units": [
                {"col": 3, "row": 1, "name": "卡达", "elite": True, "facing": "right", "equips": []},
                {"col": 5, "row": 2, "name": "镜匠", "elite": False, "facing": "right", "equips": []},
            ],
            "bench": [{"slot": 8, "name": "佩佩", "elite": False}],
            "equip_bag": [{"slot": 4, "name": "简易通讯机"}],
            "shop_cards": [{"slot": 5, "name": "霍尔海雅", "kind": "operator", "price": 3}],
        },
    )
    src = _PushSource([ev_r9])
    ops: list[str] = []
    shop_vis = {"expanded": True}

    class _CollapsedFlowActor(_DummyActor):
        def ensure_shop_closed(self, shop_expanded: bool) -> None:
            if shop_expanded:
                ops.append("close_shop")
                shop_vis["expanded"] = False

        def ensure_shop_open(self, shop_expanded: bool) -> None:
            if not shop_expanded:
                ops.append("open_shop")
                shop_vis["expanded"] = True

        def equip_to_board_cell(self, eq_idx: int, to_col: int, to_row: int, *, shop_expanded: bool) -> None:
            ops.append(f"equip:{eq_idx}:exp={shop_expanded}")
            src.push_delta("action_ack", {"action": "equip", "equip_bag": []})

        def recall_from_board(self, col: int, row: int, free_slot: int, *, shop_expanded: bool, unit_name: str = "") -> None:
            del unit_name
            ops.append(f"recall:{col},{row}->b{free_slot}:exp={shop_expanded}")
            # 模拟 s2c:328 仅回传棋盘/整备增量（不重置 shop_expanded）
            src.push_delta(
                "board_sync",
                {
                    "units": [{"col": 3, "row": 1, "name": "卡达", "elite": True, "facing": "right", "equips": ["简易通讯机"]}],
                    "bench": [
                        {"slot": 8, "name": "佩佩", "elite": False},
                        {"slot": 9, "name": "镜匠", "elite": False},
                    ],
                },
            )

        def buy_shop_card(self, slot: int, *, shop_expanded: bool, **_kw) -> None:
            ops.append(f"buy:{slot}:exp={shop_expanded}")
            src.push_delta("action_ack", {"action": "buy", "money": 3})

        def reposition_board_unit(self, sc: int, sr: int, dc: int, dr: int, facing: str, *, shop_expanded: bool, **_kw) -> None:
            ops.append(f"repo:{sc},{sr}->{dc},{dr}:{facing}:exp={shop_expanded}")
            src.push_delta(
                "board_sync",
                {"units": [{"col": dc, "row": dr, "name": "卡达", "elite": True, "facing": facing, "equips": ["简易通讯机"]}]},
            )

        def click_ready(self) -> None:
            ops.append("ready")
            src.push_delta("battle_start", {"round": 9})

    class _StrictShopExpandedAlphaBrain:
        is_alphaark = True

        def __init__(self) -> None:
            self.step = 0

        def observe(self, _owner, st):
            # 严格复刻 AlphaArkBrain.observe L597 校验
            if not st.in_promo_pick and (st.money is None or st.level is None or not st.shop_expanded):
                raise RuntimeError("未确认余额、等级或商店展开状态，未执行交易或就绪")
            pieces = {
                304: {"slot": 4, "name": "简易通讯机"},
                210: {"cell": (3, 1), "name": "卡达", "dir": "right"},
                219: {"cell": (5, 2), "name": "镜匠", "dir": "right"},
            }
            return types.SimpleNamespace(
                pieces=pieces,
                identity=lambda uid: pieces[uid],
                state={"tiles": [(3, 1, False), (2, 1, False)]},
            )

        def decide(self, _seat, st, **_kw):
            assert st.shop_expanded is True
            self.step += 1
            if self.step == 1:
                return types.SimpleNamespace(kind="equip", slot=4, label="使用装备 #4", raw={"item": 304, "target": 210})
            if self.step == 2:
                return types.SimpleNamespace(kind="bench", slot=None, label="撤回镜匠", raw={"uid": 219})
            if self.step == 3:
                return types.SimpleNamespace(kind="buy", slot=5, label="买霍尔海雅", raw={"slot": 5})
            return types.SimpleNamespace(kind="end", slot=None, label="结束", raw={})

        def layout(self, _seat):
            return {"scored": 12, "plan": [{"uid": 210, "cell": [2, 1], "dir": "down"}]}

        def record(self, *_a, **_kw) -> None:
            pass

        def apply_shadow_action(self, *_a, **_kw) -> None:
            pass

    pfc = PacketFastController(src, owner=owner, brain=_StrictShopExpandedAlphaBrain(), actor=_CollapsedFlowActor(), ack_timeout_sec=0.2, poll_interval_sec=0.005)
    pfc._probe_live_frame_ui = lambda: (shop_vis["expanded"], False)
    res = pfc.execute_rest_turn_packet_fast({"auto_ready": True})
    assert res["ok"] is True
    assert res["ready_clicked"] is True
    assert ops == [
        "close_shop",
        "equip:4:exp=False",
        "recall:5,2->b9:exp=False",
        "open_shop",
        "buy:5:exp=True",
        "close_shop",
        "repo:3,1->2,1:down:exp=False",
        "ready",
    ], f"收起穿装->撤回->自动展开买卡->终局换位->就绪链路应全程畅通，实际={ops}"

    # 2) 若 observe 仍抛出真正异常，禁止在半截跳过决策后盲目点击「准备就绪」
    src_err = _PushSource([ev_r9])
    err_ready_clicks: list[int] = []

    class _ReadyTrapActor(_DummyActor):
        def click_ready(self) -> None:
            err_ready_clicks.append(1)

    class _BrokenObserveBrain:
        is_alphaark = True

        def observe(self, _owner, _st):
            raise RuntimeError("模拟未知观测异常")

    pfc_err = PacketFastController(src_err, owner=owner, brain=_BrokenObserveBrain(), actor=_ReadyTrapActor(), ack_timeout_sec=0.1, poll_interval_sec=0.005)
    res_err = pfc_err.execute_rest_turn_packet_fast({"auto_ready": True})
    assert res_err["observe_aborted"] is True
    assert res_err["ready_clicked"] is False
    assert err_ready_clicks == [], "观测异常中止本回合时严禁盲点准备就绪"


def test_boss_round_shifted_camera_synced_without_ocr_and_preserved_on_collapse(tmp_path: Path) -> None:
    """回归测试：R14–R15 首领战抓包零 OCR 路径必须在展开态自动同步右移半格镜头，且收起商店时绝不误清偏移。"""
    import numpy as np
    from unittest import mock
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    geo = owner.geo
    vis = owner.vision

    # 构造 1280x720 模拟 R14 展开帧（带准备就绪/冻结像素，并用 _hand_shifted_right 模拟首领战右移检测）
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    rp = geo.ready_btn(1280, 720, 1.0)
    frame[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)
    fp = geo.freeze_btn(1280, 720, 1.0)
    frame[fp.y - 16 : fp.y + 18, fp.x - 85 : fp.x + 40] = (235, 190, 95)

    collapsed_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    collapsed_frame[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)

    ev_r14 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={"round": 14, "money": 10, "level": 5, "hp": 13, "map_id": "m10", "is_rest_phase": True, "roster_known": True},
    )
    src = _ScriptedPacketSource([[ev_r14]])
    logs: list[str] = []
    bridge = BackgroundPacketBridge(src, owner=owner, brain=None, on_status=logs.append)
    bridge._poll_once_locked()

    base_slot5_x = geo.bench_slot_point(5, 1280, 720, shop_expanded=True).x
    assert geo.bench_shifted_right(1280, 720) is False

    # 1) check_client_ui_gate 在展开帧通过时同步右移半格镜头，且零 OCR
    with mock.patch.object(geo, "_hand_shifted_right", return_value=True):
        ok, reason = bridge.check_client_ui_gate(frame, vis)
    assert ok is True and reason == "ui_and_shop_ready"
    assert geo.bench_shifted_right(1280, 720) is True
    shifted_slot5_x = geo.bench_slot_point(5, 1280, 720, shop_expanded=True).x
    assert shifted_slot5_x - base_slot5_x >= 35, f"首领战右移半格后整备 #5 x 应显著右移: {base_slot5_x} -> {shifted_slot5_x}"
    assert any("右移半格" in m for m in logs)

    # 2) 收起商店采样帧绝不得调用 update_viewport_from_image 误清 _shifted_hand_frame
    class _FakeJob:
        def __init__(self, img) -> None:
            self.succeeded = True
            self._img = img

        def wait(self):
            return self

        def get(self):
            return self._img

    class _FakeCtrl:
        def __init__(self, img) -> None:
            self.img = img

        def post_screencap(self):
            return _FakeJob(self.img)

    class _ProbeActor(_DummyActor):
        def __init__(self, img) -> None:
            super().__init__()
            self.ctrl = _FakeCtrl(img)
            self.k = 1.0

    bridge.pf.actor = _ProbeActor(collapsed_frame)
    with mock.patch.object(geo, "_hand_shifted_right", return_value=False):
        shop_exp_c, _det_c = bridge.pf._probe_live_frame_ui()
    assert shop_exp_c is False
    assert geo.bench_shifted_right(1280, 720) is True, "收起商店帧不得清空首领战右移镜头标记"

    # 3) 独立 PacketFastController 路径在展开无遮罩帧也自动每回合校准一次
    geo.clear_active_viewport()
    assert geo.bench_shifted_right(1280, 720) is False
    bridge.pf._viewport_synced_round = None
    bridge.pf.actor = _ProbeActor(frame)
    with mock.patch.object(geo, "_hand_shifted_right", return_value=True):
        shop_exp_e, _det_e = bridge.pf._probe_live_frame_ui()
    assert shop_exp_e is True
    assert geo.bench_shifted_right(1280, 720) is True


def test_collapsed_shop_with_level_badge_rejects_edge_false_positive_and_expands_before_promo_offer(tmp_path: Path) -> None:
    """回归测试：R15 收起商店穿「拟态物质」触发三选一时，同回合 s2c:306 不得覆写收起态，
    且 is_shop_expanded_fast 通过右下角收起态 LEVEL 青蓝徽章与 >=2 卡边门槛准确识别收起态并在免费领取前先点展开。"""
    import numpy as np
    from unittest import mock

    owner = _make_controller(tmp_path)
    geo = owner.geo
    vis = owner.vision

    # 1) 构造 1280x720 收起态帧：带右上角青绿「准备就绪」与右下角「<<展开」面板内嵌 LEVEL 青蓝徽章
    collapsed_with_badge = np.full((720, 1280, 3), 24, dtype=np.uint8)
    rp = geo.ready_btn(1280, 720, 1.0)
    collapsed_with_badge[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)
    # BGR=(180, 175, 45) -> HSV 约 H=89, S=191, V=180（位于 (80,90,90)-(105,255,255) 青蓝区间）
    collapsed_with_badge[int(720 * 0.80) : int(720 * 0.88), int(1280 * 0.86) : int(1280 * 0.90)] = (180, 175, 45)

    # 即使整备区某 1 格或全部竖边被 mock 误报，有收起态 LEVEL 徽章时也必须返回 False
    with mock.patch.object(vis, "has_shop_card_edges", return_value=True):
        assert vis.is_shop_expanded_fast(collapsed_with_badge, k=1.0) is False

    # 无 LEVEL 徽章但仅 1 格竖边命中（单格整备地砖误触）同样返回 False；命中 >=2 格才判已展开
    no_badge = np.full((720, 1280, 3), 24, dtype=np.uint8)
    no_badge[rp.y - 18 : rp.y + 18, rp.x - 80 : rp.x + 55] = (140, 190, 40)
    with mock.patch.object(vis, "has_shop_card_edges", side_effect=lambda _img, slot, _k=1.0: slot == 0):
        assert vis.is_shop_expanded_fast(no_badge, k=1.0) is False
    with mock.patch.object(vis, "has_shop_card_edges", side_effect=lambda _img, slot, _k=1.0: slot in (3, 4)):
        assert vis.is_shop_expanded_fast(no_badge, k=1.0) is True

    # 2) 同回合 s2c:306（round_sync, round=15, in_promo_pick=True）不得把已收起的 shop_expanded=False 覆写回 True
    ms = PacketMatchState()
    ms.apply_event(PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round": 15, "money": 5, "level": 5}))
    assert ms.shop_expanded is True
    ms.shop_expanded = False
    ms.apply_event(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="round_sync",
            payload={"round": 15, "money": 1, "level": 5, "in_promo_pick": True, "source_msg": 306},
        )
    )
    assert ms.shop_expanded is False, "同回合 s2c:306 触发三选一时不得误覆写当前已收起的商店态"
    # 切入新回合（如 R1）才会自动重置为展开态
    ms.apply_event(PacketEvent(seq=3, ts=3.0, kind="round_sync", payload={"round": 1, "money": 4, "level": 1}))
    assert ms.shop_expanded is True


    # 3) flow_context_cache 恢复三选一（含旧缓存未显式写 last_in_promo_pick 时按 3 张 0 金卡自动推断）
    import json
    import time as _time
    from agent.stronghold_proto import StrongholdBinaryDecoder

    cache_file = tmp_path / "flow_context_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "flows": {
                    "10.0.0.1:56103->106.14.85.89:6100": {
                        "ts": _time.time(),
                        "map_id": "m10",
                        "strategy_id": "band_bonus",
                        "round_num": 15,
                        "phase": "prep",
                        "last_hp": 13,
                        "last_level": 5,
                        "last_gold": 1,
                        "last_price": 10,
                        "is_ready": False,
                        "roster": {"chars": [{"entity_id": 1, "chess": 280, "equips": []}], "items": []},
                        "layout_known": True,
                        "layout": [[1, 4, 8, 1, 0]],
                        "last_shop_cards": [
                            {"slot": 3, "proto_slot": 2, "name": "机械师", "kind": "operator", "bought": False, "price": 0},
                            {"slot": 4, "proto_slot": 1, "name": "蕾缪安", "kind": "operator", "bought": False, "price": 0},
                            {"slot": 5, "proto_slot": 0, "name": "帕拉斯", "kind": "operator", "bought": False, "price": 0},
                        ],
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dec = StrongholdBinaryDecoder(context_cache_path=cache_file)
    restored_evs: list[tuple[str, dict[str, Any], float]] = []
    assert dec._try_hydrate_from_cache("10.0.0.1:56103->106.14.85.89:6100", _time.time(), restored_evs) is True
    rs_ev = next(p for k, p, _t in restored_evs if k == "round_sync")
    assert rs_ev["in_promo_pick"] is True
    assert rs_ev["frozen"] is False


def test_new_match_clears_previous_match_covenant_layers_and_roster(tmp_path: Path) -> None:
    """回归测试：连开新一局（msg=300 或回合从 R15 回落到 R1）时，上一局的盟约层数与场上账本必须彻底清零（含影子大脑 env.layers）。"""
    import types

    ms = PacketMatchState()
    ms.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 15,
                "money": 0,
                "level": 5,
                "hp": 13,
                "map_id": "m10",
                "covenant_layers": {"灵巧": 407, "莱塔尼亚": 233, "奇迹": 163},
                "units": [{"col": 4, "row": 1, "name": "帕拉斯", "elite": True, "facing": "right"}],
            },
        )
    )
    assert ms.covenant_layers == {"灵巧": 407, "莱塔尼亚": 233, "奇迹": 163}
    assert len(ms.board_units) == 1

    # 新一局 R1（不含非零层数，且由 R15 回落至 R1）-> 必须清零上局 407 层与残余单位
    ms.apply_event(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 1, "money": 4, "level": 1, "hp": 18, "map_id": "m09", "is_rest_phase": True},
        )
    )
    assert ms.round_num == 1
    assert ms.covenant_layers == {}, f"新一局 R1 不得残留上一局层数，实际={ms.covenant_layers}"
    assert ms.board_units == {}

    # 同步到控制器与大脑时 owner.match_layers 与 env.layers 都必须从上局层数清零为 {}
    owner = _make_controller(tmp_path)
    owner.match_layers = {"精准": 381, "助力": 242}
    fake_env = types.SimpleNamespace(hp=13, layers={"灵巧": 407}, catalog=types.SimpleNamespace(maps={}))
    fake_brain = types.SimpleNamespace(env=fake_env, is_alphaark=True, _override_locked_fields=set())
    pfc = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=fake_brain)
    pfc.state = ms
    pfc.project_to_controller(phase="新局清零检验", save_snapshot=False, refresh_advisor=False)
    assert owner.match_layers == {}, f"控制器 match_layers 必须随新局清零，实际={owner.match_layers}"
    assert fake_env.layers == {}, f"大脑 env.layers 必须随新局清零，实际={fake_env.layers}"


def test_collapsed_shop_refresh_syncs_shadow_env_shop_and_observe_abort_circuit_breaker(tmp_path: Path) -> None:
    """回归测试：R11 收起商店穿「人事部记录」触发商店刷新（shop_expanded=False）时，
    sync_live_state 仍必须将协议新商店同步到 brain.env.shop 避免 AlphaArk._read_shop 失步死循环；
    且若发生未知观测异常连续 3 次中止，BackgroundPacketBridge 自动切入人工接管暂停防空转。"""
    import types
    from agent.packet_fast import BackgroundPacketBridge

    owner = _make_controller(tmp_path)
    owner._write_manual_control({**owner.read_manual_control(), "force_continue": False})
    synced_states: list[bool] = []

    class _SyncCheckBrain:
        is_alphaark = True
        _override_locked_fields: set[str] = set()

        def __init__(self) -> None:
            self.env = types.SimpleNamespace(hp=6, layers={}, catalog=types.SimpleNamespace(maps={}), shop=[])

        def sync_live_state(self, st, **_kw) -> None:
            synced_states.append(bool(st.shop_expanded))
            # 模拟 OnnxStrongholdBrain.sync_live_state L84 门控
            if st.shop_expanded or st.in_promo_pick:
                self.env.shop = [st.shop_cards[s].name for s in sorted(st.shop_cards)]

    ev_r11_old = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 11,
            "money": 9,
            "level": 5,
            "hp": 6,
            "map_id": "m09",
            "is_rest_phase": True,
            "roster_known": True,
            "shop_cards": [
                {"slot": 0, "name": "乌萨斯呼吸器", "kind": "equipment", "price": 2},
                {"slot": 1, "name": "星源", "kind": "operator", "price": 3},
                {"slot": 2, "name": "淬羽赫默", "kind": "operator", "price": 3},
                {"slot": 3, "name": "夏栎", "kind": "operator", "price": 2},
                {"slot": 4, "name": "星源", "kind": "operator", "price": 3},
                {"slot": 5, "name": "迷迭香", "kind": "operator", "price": 4},
            ],
        },
    )
    brain = _SyncCheckBrain()
    pfc = PacketFastController(_ScriptedPacketSource([[ev_r11_old]]), owner=owner, brain=brain)
    pfc._consume_events(pfc.source.poll_events())
    # 模拟穿「人事部记录」前已收起商店（shop_expanded=False）
    pfc.state.shop_expanded = False
    st = pfc.project_to_controller(phase="抓包增量同步", save_snapshot=False, refresh_advisor=False)
    assert st.shop_expanded is False, "真实手势状态仍保持收起态"
    assert synced_states and synced_states[-1] is True, "传给 sync_live_state 的抓包视图必须置 shop_expanded=True"
    assert brain.env.shop == ["乌萨斯呼吸器", "星源", "淬羽赫默", "夏栎", "星源", "迷迭香"]

    # 2) 连续 3 次 observe_aborted 触发自动暂停熔断，防止死循环刷屏
    paused_calls: list[int] = []
    owner._pause_control = lambda: paused_calls.append(1)

    class _AlwaysFailObserveBrain:
        is_alphaark = True

        def observe(self, _owner, _st):
            raise RuntimeError("模拟未知持续观测异常")

    src_ab = _ScriptedPacketSource([[ev_r11_old]])
    logs_ab: list[str] = []
    bridge = BackgroundPacketBridge(
        src_ab,
        owner=owner,
        brain=_AlwaysFailObserveBrain(),
        ack_timeout_sec=0.1,
        poll_interval_sec=0.005,
        round_entry_settle_sec=0.0,
        pause_on_ack_timeout=True,
        on_status=logs_ab.append,
    )
    bridge._poll_once_locked()
    for i in range(3):
        r = bridge.execute_rest_turn(None, {"mode": "auto", "auto_ready": True}, actor=_DummyActor())
        assert r["observe_aborted"] is True
        assert r["ready_clicked"] is False
        if i < 2:
            assert paused_calls == []
    assert len(paused_calls) == 1, "连续 3 次观测中止必须触发自动暂停熔断"
    assert bridge.pf.trace.degraded_reason == "observe_aborted_paused"
    assert any("防空转刷屏" in m for m in logs_ab)


def test_collapsed_bench_slot_points_match_widened_collapsed_camera(tmp_path: Path) -> None:
    """回归测试：商店收起态下 bench_slot_point(0..9, shop_expanded=False) 必须与收起态加宽整备区（recall_bench_drop_point）完全对齐，
    避免边缘槽位（如 #0 镜匠 / #9）横向偏移 57px 导致点偏空位。"""
    owner = _make_controller(tmp_path)
    geo = owner.geo
    for slot in range(10):
        pt = geo.bench_slot_point(slot, 1280, 720, shop_expanded=False)
        exp = geo.recall_bench_drop_point(slot, 1280, 720)
        assert (pt.x, pt.y) == (exp.x, exp.y), f"收起态整备 #{slot} 坐标失配: {pt} != {exp}"
    # 展开态 #0 仍保持收窄横条位置（明显靠右于收起态 #0）
    pt0_exp = geo.bench_slot_point(0, 1280, 720, shop_expanded=True)
    pt0_col = geo.bench_slot_point(0, 1280, 720, shop_expanded=False)
    assert pt0_exp.x - pt0_col.x >= 50


def test_alphaark_blocks_operator_buy_when_10_bench_slots_full_with_summon(tmp_path: Path) -> None:
    """回归测试：R13 整备区 9 名干员 + 1 名召唤物占满全部 10 格（hand_full=True）时，
    官方客户端会灰显所有干员「无法购买」；AlphaArk._candidate 必须拦截买干员并顺延执行下一候选（如卖整备腾位），同时仍允许买装备与三选一免费领取。"""
    from agent.alphaark_policy import AlphaArkBrain, Seat
    from agent.vision import LiveScreenState, ShopSlotReading

    class _StubRunner:
        def request(self, op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
            del payload
            if op == "status":
                return {"device": "cpu"}
            if op == "catalog":
                return {"operators": ["空弦", "真理", "遥"], "items": ["坚守盾牌"]}
            raise AssertionError(f"unexpected op {op}")

    brain = AlphaArkBrain(data_dir=Path(__file__).resolve().parent.parent.parent / "stronghold_rl_ai" / "data", runner=_StubRunner())
    st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=13,
        money=5,
        level=5,
        hand_full=True,
        shop_cards={
            0: ShopSlotReading(slot=0, name="坚守盾牌", kind="equipment", price=1, bought=False),
            1: ShopSlotReading(slot=1, name="空弦", kind="operator", price=3, bought=False),
        },
    )
    q = {
        "round": 13,
        "money": 5,
        "level": 5,
        "promo": False,
        "bench": [{"uid": 100 + s, "slot": s, "name": "真理", "elite": False, "items": []} for s in range(9)],
        "unknown_bench": [6],  # 第 10 格为召唤物占位
        "bag": [],
        "unknown_bag": [],
        "board": [],
        "cap": 8,
    }
    seat = Seat(state=q, slots={0: 1, 1: 0}, pieces={101: {"uid": 101, "slot": 1, "name": "真理"}})

    # 1) 满 10 格（9 干员 + 1 召唤物）禁止普通购买干员（即使存在同名副本也不可购）
    res_op = brain._candidate({"kind": "buy", "idx": 0, "price": 3}, seat, st, set(), set(), True)
    assert isinstance(res_op, str) and "整备区已满" in res_op

    # 2) 装备栏未满仍可正常购买装备
    res_eq = brain._candidate({"kind": "buy", "idx": 1, "price": 1}, seat, st, set(), set(), True)
    assert not isinstance(res_eq, str) and res_eq.kind == "buy" and res_eq.slot == 0

    # 3) 装备栏 5/5 满载时拦截购买装备
    q["bag"] = [{"uid": 300 + i, "slot": i, "name": "坚守盾牌"} for i in range(5)]
    res_eq_full = brain._candidate({"kind": "buy", "idx": 1, "price": 1}, seat, st, set(), set(), True)
    assert isinstance(res_eq_full, str) and "装备栏已满" in res_eq_full

    # 4) 卖出 1 名整备干员后（8 干员 + 1 召唤物 = 9 < 10 且 hand_full=False），立即恢复允许购买干员
    q["bench"].pop()
    st.hand_full = False
    res_op_ok = brain._candidate({"kind": "buy", "idx": 0, "price": 3}, seat, st, set(), set(), True)
    assert not isinstance(res_op_ok, str) and res_op_ok.kind == "buy" and res_op_ok.slot == 1


def test_r14_facing_aim_clears_wide_diamond_and_cancels_stuck_red_x(tmp_path: Path) -> None:
    """回归测试：720p 实测白菱形半宽 218px/半高 189px，定朝向滑动须明显越界（横>=275px/纵>=235px）；
    滞留选朝向态时零 OCR 定位红色「X 点击取消」按钮并直接退出，且重试清遮罩避开白菱形邻域。"""
    import numpy as np
    from agent.vision import LiveScreenState

    owner = _make_controller(tmp_path)
    geo = owner.geo
    vis = owner.vision

    # 1) (3, 2) 实测 R14 卡死点：水平滑距须稳稳越过 218px 半宽（>=275px），垂直须稳稳越过 189px 半高（>=235px）
    p0_r, p1_r = geo.facing_aim_segment(3, 2, "right", 1280, 720)
    p0_l, p1_l = geo.facing_aim_segment(3, 2, "left", 1280, 720)
    p0_d, p1_d = geo.facing_aim_segment(3, 2, "down", 1280, 720)
    p0_u, p1_u = geo.facing_aim_segment(3, 2, "up", 1280, 720)
    assert p1_r.x - p0_r.x >= 275, f"right 滑距应明显越过 218px 白菱形右顶点，实际={p1_r.x - p0_r.x}"
    assert p0_l.x - p1_l.x >= 275
    assert p1_d.y - p0_d.y >= 235, f"down 滑距应明显越过 189px 白菱形下顶点，实际={p1_d.y - p0_d.y}"
    assert p0_u.y - p1_u.y >= 235
    for col in range(7):
        for row in range(4):
            for facing in ("left", "right", "up", "down"):
                s0, s1 = geo.facing_aim_segment(col, row, facing, 1280, 720)
                assert 10 <= s1.x <= 1270 and 10 <= s1.y <= 710

    # 2) 零 OCR 检测红色「X 点击取消」按钮：正常空图不误报，合成红底白 X 按钮精准命中中心
    clean = np.full((720, 1280, 3), 40, dtype=np.uint8)
    assert vis.find_facing_cancel_button_fast(clean) is None
    stuck = clean.copy()
    # 红色方块 [540..625, 195..265] (BGR=(20, 25, 165)) + 内部白 X
    stuck[195:265, 540:625] = (20, 25, 165)
    for d in range(-18, 19):
        stuck[225 + d - 2:225 + d + 3, 582 + d - 2:582 + d + 3] = (240, 240, 240)
        stuck[225 + d - 2:225 + d + 3, 582 - d - 2:582 - d + 3] = (240, 240, 240)
    hit = vis.find_facing_cancel_button_fast(stuck)
    assert hit is not None
    assert abs(hit[0] - 582) <= 12 and abs(hit[1] - 230) <= 12

    # 3) _dismiss_live_detail_if_open 检测到红色取消键时直接点击取消；无取消键且首次关闭失败时兜底 dismiss_detail
    clicks: list[tuple[int, int, str]] = []
    dismiss_safe_occ: list[set[tuple[int, int]]] = []
    dismiss_fb: list[bool] = []

    class _CancelActor:
        w = 1280
        h = 720
        k = 1.0
        ctrl = None

        def click(self, pt, label="") -> None:
            clicks.append((pt.x, pt.y, label))

        def dismiss_detail_safe(self, occ, _geo=None, *, shop_expanded=False) -> None:
            del _geo, shop_expanded
            dismiss_safe_occ.append(set(occ))

        def dismiss_detail(self) -> None:
            dismiss_fb.append(True)

    class _EmptySrc(PacketSource):
        source_kind = "passive_sniffer"

        def open(self) -> None:
            pass

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            return []

        def close(self) -> None:
            pass

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="active_plaintext", source_kind=self.source_kind)

        def is_eof(self) -> bool:
            return False

    pfc = PacketFastController(source=_EmptySrc(), owner=owner, actor=_CancelActor())
    st = LiveScreenState(width=1280, height=720, is_rest_phase=True, shop_expanded=False, round_num=14)

    # 3a) 有红 X 取消键 -> 直接点取消，不调用 dismiss_detail_safe
    def _probe_with_cancel():
        pfc._last_probe_cancel_btn = (581, 229)
        return False, True

    pfc._probe_live_frame_ui = _probe_with_cancel
    assert pfc._dismiss_live_detail_if_open(st) is True
    assert clicks == [(581, 229, "点击取消选朝向")]
    assert not dismiss_safe_occ

    # 3b) 普通详情面板首次 dismiss_detail_safe 未关掉 -> 自动降级调用 dismiss_detail 兜底
    probe_seq = iter([(False, True), (False, True)])

    def _probe_sticky():
        pfc._last_probe_cancel_btn = None
        return next(probe_seq, (False, False))

    pfc._probe_live_frame_ui = _probe_sticky
    assert pfc._dismiss_live_detail_if_open(st) is True
    assert len(dismiss_safe_occ) == 1
    assert dismiss_fb == [True]

    # 4) _wait_ack_with_retry 在 facing_target=(3, 2, "right") 重试清遮罩时，必须排除白菱形邻域格 (4, 1)/(5, 1)
    dismiss_safe_occ.clear()
    pfc.state.round_num, pfc.state.is_rest_phase = st.round_num, st.is_rest_phase
    pfc.ack_timeout_sec = 0.05
    pfc.poll_interval_sec = 0.01
    pfc._probe_live_frame_ui = lambda: (False, False)
    pfc._wait_ack_with_retry(
        prev_seq=0,
        action_label="终局换位 空弦 (3, 1)->(3, 2) right",
        retry_fn=None,
        retries=1,
        pause_on_timeout=False,
        on_status=None,
        live_state=st,
        facing_target=(3, 2, "right"),
    )
    assert len(dismiss_safe_occ) == 1
    assert (4, 1) in dismiss_safe_occ[0] and (5, 1) in dismiss_safe_occ[0] and (3, 2) in dismiss_safe_occ[0]


def test_coop_right_side_boss_mirrored_board_equip_and_facing(tmp_path: Path) -> None:
    """回归测试：联机首领战玩家被分配至 Boss 右侧时（Boss 红色血条在画面左侧），
    零 OCR 自动识别镜像棋盘：棋盘格水平镜像，装备格整体左移且槽位编号不翻转，
    整备区 #0..#9 保持原位不镜像，且定朝向滑动自动翻转 left/right（协议仍用规范化坐标）。"""
    import numpy as np

    owner = _make_controller(tmp_path)
    geo = owner.geo
    w, h = 1280, 720

    # 1) 构造左侧有 Boss 红色血条的 720p 帧（x ∈ [8%, 23%], y ∈ [48%, 49.5%]）
    frame_mirror = np.full((h, w, 3), 50, dtype=np.uint8)
    frame_mirror[int(h * 0.482):int(h * 0.494), int(w * 0.082):int(w * 0.225)] = (35, 42, 195)
    geo.update_viewport_from_image(frame_mirror, k=1.0)
    assert geo.board_mirrored(w, h) is True
    assert geo.bench_shifted_right(w, h) is False

    # 2) 棋盘格水平镜像：col=4 应落在 col=3 左侧，col=5 在最左靠近 Boss，col=0 在最右靠近蓝门
    p5_exp = geo.board_cell_point(5, 1, w, h, shop_expanded=True)
    p4_exp = geo.board_cell_point(4, 1, w, h, shop_expanded=True)
    p3_exp = geo.board_cell_point(3, 1, w, h, shop_expanded=True)
    p0_exp = geo.board_cell_point(0, 1, w, h, shop_expanded=True)
    assert p5_exp.x < p4_exp.x < p3_exp.x < p0_exp.x
    # 实测 (4,3) 隐德来希在右侧镜像时对应世界 x=-0.5（原 normal col=0 左侧约半格），绝不再误点右侧蓝门
    p43_exp = geo.board_cell_point(4, 3, w, h, shop_expanded=True)
    assert p43_exp.x < int(w * 0.35), f"镜像后 (4,3) 应位于左半棋盘，实际 x={p43_exp.x}"

    # 3) 整备和装备编号都从左到右。R15 实测拖 x=641 穿上的是 #4，并非 #0。
    b1 = geo.bench_slot_point(1, w, h, shop_expanded=True)
    b5 = geo.bench_slot_point(5, w, h, shop_expanded=True)
    b9 = geo.bench_slot_point(9, w, h, shop_expanded=True)
    assert b1.x < b5.x < b9.x
    e4 = geo.equip_slot_point(4, w, h, shop_expanded=True)
    e0 = geo.equip_slot_point(0, w, h, shop_expanded=True)
    assert e0.x < e4.x and abs(e0.x - b1.x) < 35 and abs(e4.x - b5.x) < 35
    assert abs(e0.x - 292) < 8 and abs(e4.x - 607) < 8
    for i, expected in enumerate((255, 353, 450, 547, 642)):
        assert abs(geo.equip_slot_point(i, w, h, shop_expanded=False).x - expected) < 8

    # 4) 定朝向滑动自动翻转左右：规范化 facing="right"（朝向 Boss）在镜像棋盘上必须向左滑（p1.x < p0.x）
    r0, r1 = geo.facing_aim_segment(3, 2, "right", w, h)
    l0, l1 = geo.facing_aim_segment(3, 2, "left", w, h)
    u0, u1 = geo.facing_aim_segment(3, 2, "up", w, h)
    d0, d1 = geo.facing_aim_segment(3, 2, "down", w, h)
    assert r0.x - r1.x >= 275, f"镜像棋盘 facing=right 应向左滑出白菱形，实际 dx={r1.x - r0.x}"
    assert l1.x - l0.x >= 275, f"镜像棋盘 facing=left 应向右滑出白菱形，实际 dx={l1.x - l0.x}"
    assert u0.y - u1.y >= 235 and d1.y - d0.y >= 235

    # 5) 切回普通无左侧红血条画面 -> 自动退出镜像态，恢复默认左到右坐标
    frame_normal = np.full((h, w, 3), 50, dtype=np.uint8)
    geo.update_viewport_from_image(frame_normal, k=1.0)
    assert geo.board_mirrored(w, h) is False
    n0 = geo.board_cell_point(0, 1, w, h, shop_expanded=True)
    n5 = geo.board_cell_point(5, 1, w, h, shop_expanded=True)
    assert n0.x < n5.x


def test_packet_capture_exposes_unknown_ids_in_status_and_runtime_info(tmp_path: Path) -> None:
    """校验 PcapReplaySource.status().unknown_ids 与 PassiveSocketSnifferSource 诊断汇总透出表外未知 ID。"""
    from agent.stronghold_proto import load_catalog

    cat = load_catalog()
    expanded_bonds = sorted(cat.bond_identifiers | frozenset({27}))
    bond_blob = struct.pack("!H", len(expanded_bonds)) + b"".join(
        struct.pack("!BHBBBB", 1 if ident == 27 else 0, 5 if ident == 27 else 0, 0, 0, ident, 1 if ident == 27 else 0)
        for ident in expanded_bonds
    )
    # 构造带新盟约 27 + 新干员 999 + 新装备 888 的 s2c:306
    chars_blob = struct.pack("!H", 1) + struct.pack("!IH", 101, 1) + struct.pack("!I", 201) + struct.pack("!HHB", 999, 0, 1)
    items_blob = struct.pack("!H", 1) + struct.pack("!IH", 201, 888)
    units_blob = struct.pack("!HH", 0, 1) + struct.pack("!IhhBB", 101, 5, 3, 1, 0)
    shop_blob = bytes([1]) + struct.pack("!BBHB", 0, 2, 999, 0)
    p306 = bytes([1, 0, 60, 2, 2, 10, 7, 1, 0, 0, 0, 0]) + shop_blob + b"\x00" + chars_blob + items_blob + units_blob + bond_blob + b"\x00\x00\x08\x00\x00"
    wire = struct.pack("!II", len(p306), 306) + p306
    ip_pkt = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6100, 52000, 100, wire)
    frame = _wrap_link_frame(ip_pkt, LINKTYPE_ETHERNET)

    # 写成标准离线 .pcap
    pcap_path = tmp_path / "unknown_ids.pcap"
    pcap_hdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, LINKTYPE_ETHERNET)
    rec_hdr = struct.pack("<IIII", 1700000000, 0, len(frame), len(frame))
    pcap_path.write_bytes(pcap_hdr + rec_hdr + frame)

    src = PcapReplaySource(f"pcap://{pcap_path}")
    evs = src.poll_events()
    assert len(evs) == 1
    assert evs[0].payload["hp"] == 60
    assert evs[0].payload["unknown_ids"]["unknown_bond_ids"] == [27]
    assert evs[0].payload["unknown_ids"]["unknown_chess_ids"] == [999]
    assert evs[0].payload["unknown_ids"]["unknown_item_ids"] == [888]
    st = src.status()
    assert st.unknown_ids["unknown_bond_ids"] == [27]
    assert st.unknown_ids["unknown_chess_ids"] == [999]
    assert st.unknown_ids["unknown_item_ids"] == [888]

    # PassiveSocketSnifferSource.capturer_runtime_info() 与 status() 透出 decoder 的 unknown_ids 与 enemy_buff_summary
    sniffer = PassiveSocketSnifferSource("live://auto")

    class _StubDec:
        active_enemy_effects = ["aceffect_enemy_47", "aceffect_enemy_48"]
        enemy_buff_summary = {
            "atk_mult": 1.1,
            "hp_mult": 1.26,
            "aspd_add": 10.0,
            "mspd_mult": 1.15,
            "buff": [1.1, 1.26, 10.0, 1.15],
        }

        def get_unknown_ids_summary(self) -> dict[str, list[Any]]:
            return {"unknown_bond_ids": [27]}

    sniffer._proto_decoder = _StubDec()
    rt_info = sniffer.capturer_runtime_info()
    assert rt_info["unknown_ids"] == {"unknown_bond_ids": [27]}
    assert rt_info["enemy_effects"] == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert rt_info["enemy_buff_summary"]["buff"] == [1.1, 1.26, 10.0, 1.15]
    assert sniffer.enemy_buff_summary()["buff"] == [1.1, 1.26, 10.0, 1.15]
    assert sniffer.status().unknown_ids == {"unknown_bond_ids": [27]}

    # 校验 PcapReplaySource 透传 s2c:302 的 enemy_effects / enemy_buff_summary 并暴露 enemy_buff_summary()
    tail_47_48 = (
        struct.pack("!H", 2)
        + struct.pack("!H", len("aceffect_enemy_47")) + b"aceffect_enemy_47" + struct.pack("!I", 0x11)
        + struct.pack("!H", len("aceffect_enemy_48")) + b"aceffect_enemy_48" + struct.pack("!I", 0x22)
    )
    p302_eff = bytes([1, 3, 4]) + b"\x00" * 10 + tail_47_48
    wire302 = struct.pack("!II", len(p302_eff), 302) + p302_eff
    ip_302 = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6100, 52010, 100, wire302)
    frame302 = _wrap_link_frame(ip_302, LINKTYPE_ETHERNET)
    pcap302 = tmp_path / "enemy_effects_302.pcap"
    pcap302.write_bytes(pcap_hdr + struct.pack("<IIII", 1700000001, 0, len(frame302), len(frame302)) + frame302)

    src302 = PcapReplaySource(f"pcap://{pcap302}")
    evs302 = src302.poll_events()
    assert len(evs302) == 1 and evs302[0].kind == "round_sync"
    assert evs302[0].payload["enemy_effects"] == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert evs302[0].payload["enemy_buff_summary"]["buff"] == [1.1, 1.26, 10.0, 1.15]
    assert src302.enemy_buff_summary()["buff"] == [1.1, 1.26, 10.0, 1.15]


def test_e2e_s2c_302_enemy_effects_to_packet_match_state_and_battle_advisor(tmp_path: Path) -> None:
    """端到端回归：s2c:302 携 aceffect_enemy_47+48 -> StrongholdBinaryDecoder -> PacketMatchState -> _refresh_advisor/predict_battle。"""
    from agent.battle_advisor import BattleAdvisor
    from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder, load_catalog

    cat = load_catalog()
    mapper = StrongholdCatalogMapper()
    dec = StrongholdBinaryDecoder(catalog=cat, mapper=mapper)

    # 1) 构造 s2c:302（R1 休整态）携 aceffect_enemy_47 + aceffect_enemy_48（[1.1, 1.26, 10.0, 1.15]）
    tail_47_48 = (
        struct.pack("!H", 2)
        + struct.pack("!H", len("aceffect_enemy_47")) + b"aceffect_enemy_47" + struct.pack("!I", 0x101)
        + struct.pack("!H", len("aceffect_enemy_48")) + b"aceffect_enemy_48" + struct.pack("!I", 0x102)
    )
    p302 = bytes([1, 3, 1]) + b"\x00" * 10 + tail_47_48
    decoded = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=302, data=p302, role="battle"))
    assert len(decoded) == 1 and decoded[0][0] == "round_sync"

    kind, raw_payload, ev_ts = decoded[0]
    norm_payload = mapper.normalize_payload(kind, raw_payload)
    assert norm_payload["enemy_effects"] == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert norm_payload["enemy_buff_summary"]["buff"] == [1.1, 1.26, 10.0, 1.15]

    # 2) 喂入 PacketMatchState，同回合无词条帧（s2c:306 / action_ack）绝不误清空；新对局 s2c:300 自动重置
    pstate = PacketMatchState()
    pstate.apply_event(PacketEvent(seq=1, ts=ev_ts, kind=kind, payload=norm_payload))
    assert pstate.enemy_effects == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert pstate.enemy_buff_summary["buff"] == [1.1, 1.26, 10.0, 1.15]

    # 同回合无词条帧保留词条
    pstate.apply_event(
        PacketEvent(
            seq=2,
            ts=ev_ts + 0.2,
            kind="round_sync",
            payload={"round_num": 1, "money": 4, "level": 1, "hp": 30, "is_rest_phase": True, "source_msg": 306},
        )
    )
    assert pstate.enemy_effects == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert pstate.enemy_buff_summary["buff"] == [1.1, 1.26, 10.0, 1.15]

    # 3) 通过 PacketFastController.project_to_controller + _refresh_advisor 端到端校验胜率/漏怪差异
    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    advisor = BattleAdvisor()

    base_units = [{"col": 3, "row": 1, "name": "折光", "elite": False, "facing": "right"}]
    ev_plain = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 1,
            "money": 4,
            "level": 1,
            "hp": 30,
            "map_id": "m01",
            "is_rest_phase": True,
            "units": base_units,
        },
    )
    pfc_plain = PacketFastController(_ScriptedPacketSource([[ev_plain]]), owner=owner, brain=brain, actor=_DummyActor(), advisor=advisor)
    pfc_plain._consume_events([ev_plain])
    pfc_plain.project_to_controller(phase="无实时词条基线", save_snapshot=False, refresh_advisor=True)
    pred_plain = pfc_plain.last_prediction
    assert pred_plain is not None
    assert owner.enemy_effects == []

    # 携带 47+48（含攻速 +10、移速 x1.15 与血攻倍率），叠加 4 层确保显著拉高漏怪/预期掉血
    heavy_effs = ["aceffect_enemy_47", "aceffect_enemy_48", "aceffect_enemy_47", "aceffect_enemy_48"]
    heavy_sum = cat.summarize_enemy_effects(heavy_effs)
    ev_buffed = PacketEvent(
        seq=2,
        ts=2.0,
        kind="round_sync",
        payload={
            "round_num": 1,
            "money": 4,
            "level": 1,
            "hp": 30,
            "map_id": "m01",
            "is_rest_phase": True,
            "units": base_units,
            "enemy_effects": heavy_effs,
            "enemy_buff_summary": heavy_sum,
        },
    )
    pfc_buffed = PacketFastController(_ScriptedPacketSource([[ev_buffed]]), owner=owner, brain=brain, actor=_DummyActor(), advisor=advisor)
    pfc_buffed._consume_events([ev_buffed])
    pfc_buffed.project_to_controller(phase="携47+48实时词条", save_snapshot=False, refresh_advisor=True)
    pred_buffed = pfc_buffed.last_prediction
    assert pred_buffed is not None
    assert owner.enemy_effects == heavy_effs
    assert owner.enemy_buff_summary["buff"] == heavy_sum["buff"]
    # 强敌词条真实穿透 BattleAdvisor -> combat_sim.WaveCatalog，导致预期掉血升高或胜率降低
    assert (
        pred_buffed.expected_hp_loss > pred_plain.expected_hp_loss
        or pred_buffed.win_prob < pred_plain.win_prob
        or [w.duration_sec for w in pred_buffed.wave_outcomes] != [w.duration_sec for w in pred_plain.wave_outcomes]
    ), f"实时词条未穿透战力预测: plain={pred_plain}, buffed={pred_buffed}"

    # 4) 新对局 s2c:300 触发 reset_for_new_match 自动清空 enemy_effects / enemy_buff_summary
    pfc_buffed.state.apply_event(
        PacketEvent(seq=3, ts=3.0, kind="ban_sync", payload={"map_id": "m02", "source_msg": 300})
    )
    assert pfc_buffed.state.enemy_effects == []
    assert pfc_buffed.state.enemy_buff_summary == {}


def test_e2e_alphaark_unsupported_entry_pauses_immediately_without_retry_or_click_ready(tmp_path: Path) -> None:
    """端到端回归：AlphaArkUnsupportedEntryError 在 observe/decide/layout 均 0 重试、0 click_ready、立即暂停且不空转。"""
    from types import SimpleNamespace
    from unittest import mock
    from agent.alphaark_policy import AlphaArkUnsupportedEntryError
    from agent.packet_fast import BackgroundPacketBridge

    class _TrackingActor(_DummyActor):
        def __init__(self) -> None:
            super().__init__()
            self.ready_clicks = 0

        def click_ready(self) -> None:
            self.ready_clicks += 1

    ev_r3 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 3,
            "money": 10,
            "level": 2,
            "hp": 26,
            "map_id": "m15",
            "is_rest_phase": True,
            "units": [{"col": 2, "row": 1, "name": "能天使", "elite": False, "facing": "right"}],
        },
    )

    # 场景 A：observe() 抛出 AlphaArkUnsupportedEntryError -> 0 次重试、不 sleep(0.2)、0 click_ready、立即暂停
    owner_a = _make_controller(tmp_path / "case_a")
    owner_a._write_manual_control({**owner_a.read_manual_control(), "force_continue": False})
    pause_calls_a = [0]
    owner_a._pause_control = lambda: pause_calls_a.__setitem__(0, pause_calls_a[0] + 1)
    actor_a = _TrackingActor()

    class _UnsupportedObserveBrain:
        is_alphaark = True

        def __init__(self) -> None:
            self.observe_calls = 0
            self.last_decision: dict[str, Any] = {}

        def observe(self, _owner: Any, _st: Any) -> Any:
            self.observe_calls += 1
            self.last_decision = {
                "action": "pause_takeover",
                "reason_code": "unsupported_version_entry",
                "entry_kind": "equipment",
                "unsupported_entries": ["#999"],
            }
            raise AlphaArkUnsupportedEntryError(
                "干员「能天使」穿戴新版本未知装备 #999（模型词表未收录）",
                entry_kind="equipment",
                entries=("#999",),
            )

    brain_a = _UnsupportedObserveBrain()
    pfc_a = PacketFastController(_ScriptedPacketSource([[ev_r3]]), owner=owner_a, brain=brain_a, actor=actor_a)
    logs_a: list[str] = []
    with mock.patch("agent.packet_fast.time.sleep") as mock_sleep:
        res_a = pfc_a.execute_rest_turn_packet_fast(
            {"dry_run": False, "auto_ready": True, "round_entry_settle_sec": 0.0},
            on_status=logs_a.append,
        )
    assert res_a["ok"] is False
    assert res_a["paused"] is True
    assert res_a["degraded"] is True
    assert res_a["degraded_reason"] == "unsupported_version_entry"
    assert res_a["ready_clicked"] is False
    assert brain_a.observe_calls == 1, "不得对 AlphaArkUnsupportedEntryError 做 200ms 重试"
    assert all(call.args != (0.2,) for call in mock_sleep.call_args_list)
    assert actor_a.ready_clicks == 0
    assert pause_calls_a[0] == 1
    assert pfc_a.trace.snapshots_saved >= 1
    assert any("unsupported_version_entry" in m for m in logs_a)

    # 场景 A2：run_auto_loop(live_wait=True) 收到 unsupported_version_entry 立即退出，绝不连续空转 15 轮
    brain_loop = _UnsupportedObserveBrain()
    owner_loop = _make_controller(tmp_path / "case_loop")
    owner_loop._write_manual_control({**owner_loop.read_manual_control(), "force_continue": False})
    owner_loop._pause_control = lambda: None
    pfc_loop = PacketFastController(
        _ScriptedPacketSource([[ev_r3], [], [], []]),
        owner=owner_loop,
        brain=brain_loop,
        actor=_TrackingActor(),
        poll_interval_sec=0.005,
    )
    res_loop = pfc_loop.run_auto_loop(
        {"dry_run": False, "auto_ready": True, "live_wait": True, "round_entry_settle_sec": 0.0},
        max_rounds=15,
    )
    assert res_loop["ok"] is False
    assert len(res_loop["turns"]) == 1, f"不应空转多轮，实际 turns={len(res_loop['turns'])}"
    assert brain_loop.observe_calls == 1

    # 场景 B：采购阶段 decide() 返回 end，随后 _reposition_alphaark_board_packet_fast 的 layout() 抛 AlphaArkUnsupportedEntryError
    # 必须绝不吞异常、绝不落入 click_ready()，立即暂停并返回 ok=False, paused=True
    owner_b = _make_controller(tmp_path / "case_b")
    owner_b._write_manual_control({**owner_b.read_manual_control(), "force_continue": False})
    pause_calls_b = [0]
    owner_b._pause_control = lambda: pause_calls_b.__setitem__(0, pause_calls_b[0] + 1)
    actor_b = _TrackingActor()

    class _UnsupportedLayoutBrain:
        is_alphaark = True

        def __init__(self) -> None:
            self.last_decision: dict[str, Any] = {}
            self.layout_calls = 0

        def observe(self, _owner: Any, _st: Any) -> Any:
            return SimpleNamespace(state={"tiles": []})

        def decide(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(kind="end", label="结束采购")

        def layout(self, _seat: Any) -> Any:
            self.layout_calls += 1
            raise AlphaArkUnsupportedEntryError(
                "未知新地图 m15（模型词表未收录）",
                entry_kind="map",
                entries=("m15",),
            )

    brain_b = _UnsupportedLayoutBrain()
    pfc_b = PacketFastController(_ScriptedPacketSource([[ev_r3]]), owner=owner_b, brain=brain_b, actor=actor_b)
    res_b = pfc_b.execute_rest_turn_packet_fast(
        {"dry_run": False, "auto_ready": True, "round_entry_settle_sec": 0.0},
    )
    assert brain_b.layout_calls == 1
    assert res_b["ok"] is False
    assert res_b["paused"] is True
    assert res_b["degraded"] is True
    assert res_b["degraded_reason"] == "unsupported_version_entry"
    assert res_b["ready_clicked"] is False
    assert actor_b.ready_clicks == 0, "layout 抛表外版本异常绝不能落入 click_ready 盲点准备"
    assert pause_calls_b[0] == 1

    # 场景 C：BackgroundPacketBridge 单次命中即暂停（不等待 3 次撞墙），且 is_rest_turn_ready 返回 False
    owner_c = _make_controller(tmp_path / "case_c")
    owner_c._write_manual_control({**owner_c.read_manual_control(), "force_continue": False})
    pause_calls_c = [0]
    owner_c._pause_control = lambda: pause_calls_c.__setitem__(0, pause_calls_c[0] + 1)
    brain_c = _UnsupportedObserveBrain()
    src_c = _ScriptedPacketSource([[ev_r3]])
    bridge = BackgroundPacketBridge(src_c, owner=owner_c, brain=brain_c, round_entry_settle_sec=0.0)
    res_c = bridge.execute_rest_turn(None, {"dry_run": False, "auto_ready": True}, actor=_TrackingActor())
    assert res_c["ok"] is False
    assert res_c["paused"] is True
    assert res_c["degraded_reason"] == "unsupported_version_entry"
    assert pause_calls_c[0] == 1
    assert bridge._paused_timeout_round == 3
    ready_ok, ready_msg = bridge.is_rest_turn_ready()
    assert ready_ok is False and "表外" in ready_msg


def test_cross_match_reset_clears_stale_context_ack_bans_and_respects_locks_and_roster(tmp_path: Path) -> None:
    """回归测试：跨局重置（source_msg=300、prematch 与 R>=2 回落 R1 路径）沿用上局策略以支持自动连打，
    同时单次清空旧地图/旧禁用/过期 ack/旧预测，支持 owner.reset_match_state 后从 state 恢复策略，
    显式新策略（含同名）随时覆盖，并尊重手动锁定、本局新收到的开局信息、普通缺字段增量与名册缺失保护。"""
    from agent.packet_fast import BackgroundPacketBridge

    # 路径 A：source_msg=300 连打开新局（无新策略、无 roster_known、显式空禁用 + 新地图 m01）
    owner_a = _make_controller(tmp_path / "case_300")
    brain_a = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner_a.data_dir)
    pfc_a = PacketFastController(_ScriptedPacketSource([]), owner=owner_a, brain=brain_a)
    pfc_a.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 8,
                "money": 10,
                "level": 4,
                "hp": 14,
                "map_id": "m12",
                "strategy_id": "band_bonus",
                "banned_core": ["阿戈尔"],
                "banned_add": ["精准"],
                "roster_known": False,
                "covenant_layers": {"维多利亚": 5},
                "units": [{"col": 2, "row": 1, "name": "慕斯", "elite": False, "facing": "right"}],
            },
        )
    )
    pfc_a.state.apply_event(PacketEvent(seq=2, ts=1.5, kind="action_ack", payload={"action": "buy"}))
    assert pfc_a.state.last_ack_seq == 2
    assert pfc_a.state.last_ack_action == "buy"
    pfc_a.project_to_controller(phase="上局R8", save_snapshot=False, refresh_advisor=True)
    assert owner_a.match_map_id == "m12"
    assert owner_a.match_strategy_id == "band_bonus"
    assert owner_a.match_banned_core == {"阿戈尔"}
    assert owner_a.match_banned_add == {"精准"}
    assert brain_a.env.map_data.map_id == "m12"
    assert brain_a.env.strategy_id == "band_bonus"
    assert brain_a._match_banned_core == {"阿戈尔"}
    assert brain_a._match_banned_add == {"精准"}
    assert pfc_a.last_prediction is not None
    assert owner_a._last_planned_units

    pfc_a.state.apply_event(
        PacketEvent(
            seq=3,
            ts=2.0,
            kind="ban_sync",
            payload={
                "source_msg": 300,
                "map_id": "m01",
                "banned_core": [],
                "banned_add": [],
            },
        )
    )
    assert pfc_a.state.round_num is None
    assert pfc_a.state.map_id == "m01"
    assert pfc_a.state.strategy_id == "band_bonus"
    assert pfc_a.state.strategy_explicit_in_match is False
    assert pfc_a.state.banned_core == set()
    assert pfc_a.state.banned_add == set()
    assert pfc_a.state.last_ack_seq == 0
    assert pfc_a.state.last_ack_action == ""
    assert pfc_a.state.roster_known is False, "名册缺失时不得擅自将 roster_known 改回 True"
    assert pfc_a.state.board_units == {}

    pfc_a.project_to_controller(phase="新局300同步", save_snapshot=False, refresh_advisor=False)
    assert owner_a.match_map_id == "m01"
    assert owner_a.match_strategy_id == "band_bonus"
    assert owner_a.match_banned_core == set()
    assert owner_a.match_banned_add == set()
    assert brain_a.env.map_data.map_id == "m01"
    assert brain_a.env.strategy_id == "band_bonus"
    assert brain_a._match_banned_core == set()
    assert brain_a._match_banned_add == set()
    assert pfc_a.last_prediction is None
    assert pfc_a.last_advice is None
    assert owner_a._last_battle_prediction is None
    assert owner_a._last_hand_advice is None
    assert owner_a._last_planned_units == ()
    assert owner_a._last_turn_round == 0
    owner_a.detect_and_store_bans(None, None)

    # 控制器执行 reset_match_state 清空本地字段后，再次投影可从 state 恢复继承的策略
    owner_a.reset_match_state()
    brain_a.env.strategy_id = ""
    assert owner_a.match_strategy_id is None
    pfc_a.project_to_controller(phase="reset_match_state后恢复继承策略", save_snapshot=False, refresh_advisor=False)
    assert owner_a.match_strategy_id == "band_bonus"
    assert brain_a.env.strategy_id == "band_bonus"

    # 新局收到本局显式选策后替换为新策略，后续 R1 round_sync 缺字段增量保留本局开局信息
    pfc_a.state.apply_event(
        PacketEvent(seq=4, ts=2.2, kind="strategy_pick", payload={"strategy_id": "band_amiya"})
    )
    pfc_a.state.apply_event(
        PacketEvent(
            seq=5,
            ts=2.5,
            kind="round_sync",
            payload={"round_num": 1, "money": 4, "level": 1, "hp": 25, "is_rest_phase": True, "roster_known": True},
        )
    )
    pfc_a.project_to_controller(phase="新局R1保留开局信息", save_snapshot=False, refresh_advisor=False)
    assert pfc_a.state.map_id == "m01"
    assert pfc_a.state.strategy_id == "band_amiya"
    assert pfc_a.state.roster_known is True
    assert owner_a.match_map_id == "m01"
    assert owner_a.match_strategy_id == "band_amiya"
    assert brain_a.env.strategy_id == "band_amiya"
    assert owner_a._last_turn_round == 1

    # 新局 msg=300 若自身显式携带 strategy_id（含后续同名新局）与禁用，均正常接受传入值
    pfc_a.state.apply_event(
        PacketEvent(
            seq=6,
            ts=3.0,
            kind="ban_sync",
            payload={
                "source_msg": 300,
                "map_id": "m02",
                "strategy_id": "band_harold",
                "banned_core": ["乌萨斯"],
                "banned_add": [],
            },
        )
    )
    pfc_a.project_to_controller(phase="新局300携带新策略", save_snapshot=False, refresh_advisor=False)
    assert pfc_a.state.map_id == "m02"
    assert pfc_a.state.strategy_id == "band_harold"
    assert pfc_a.state.strategy_explicit_in_match is True
    assert pfc_a.state.banned_core == {"乌萨斯"}
    assert owner_a.match_map_id == "m02"
    assert owner_a.match_strategy_id == "band_harold"
    assert owner_a.match_banned_core == {"乌萨斯"}
    assert brain_a.env.strategy_id == "band_harold"
    assert brain_a._match_banned_core == {"乌萨斯"}
    assert owner_a._last_turn_round == 0

    pfc_a.state.apply_event(
        PacketEvent(
            seq=7,
            ts=3.5,
            kind="ban_sync",
            payload={"source_msg": 300, "map_id": "m03", "strategy_id": "band_harold"},
        )
    )
    pfc_a.project_to_controller(phase="新局300携带与上局同名策略", save_snapshot=False, refresh_advisor=False)
    assert pfc_a.state.map_id == "m03"
    assert pfc_a.state.strategy_id == "band_harold"
    assert pfc_a.state.strategy_explicit_in_match is True
    assert owner_a.match_strategy_id == "band_harold"
    assert brain_a.env.strategy_id == "band_harold"

    # 路径 B：无开局 300 帧，由 R>=2 回落至 R1 或 prematch 开新局（缺 map_id / banned / strategy_id）均继承上局策略
    owner_b = _make_controller(tmp_path / "case_rollback")
    brain_b = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner_b.data_dir)
    pfc_b = PacketFastController(_ScriptedPacketSource([]), owner=owner_b, brain=brain_b)
    pfc_b.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 8,
                "money": 12,
                "level": 4,
                "hp": 16,
                "map_id": "m12",
                "strategy_id": "band_bonus",
                "banned_core": ["阿戈尔"],
                "banned_add": ["精准"],
                "roster_known": False,
                "units": [{"col": 2, "row": 1, "name": "慕斯", "elite": False, "facing": "right"}],
            },
        )
    )
    pfc_b.state.apply_event(PacketEvent(seq=2, ts=1.2, kind="action_ack", payload={"action": "deploy"}))
    pfc_b.project_to_controller(phase="R8投影", save_snapshot=False, refresh_advisor=True)

    pfc_b.state.apply_event(
        PacketEvent(
            seq=3,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 1, "money": 4, "level": 1, "hp": 25, "is_rest_phase": True},
        )
    )
    assert pfc_b.state.round_num == 1
    assert pfc_b.state.map_id == ""
    assert pfc_b.state.strategy_id == "band_bonus"
    assert pfc_b.state.strategy_explicit_in_match is False
    assert pfc_b.state.banned_core == set()
    assert pfc_b.state.banned_add == set()
    assert pfc_b.state.last_ack_seq == 0
    assert pfc_b.state.last_ack_action == ""
    assert pfc_b.state.roster_known is False

    pfc_b.project_to_controller(phase="R1回落投影", save_snapshot=False, refresh_advisor=False)
    assert owner_b.match_map_id is None
    assert owner_b.match_strategy_id == "band_bonus"
    assert owner_b.match_banned_core == set()
    assert owner_b.match_banned_add == set()
    assert brain_b.env.strategy_id == "band_bonus"
    assert brain_b._match_banned_core == set()
    assert brain_b._match_banned_add == set()
    assert owner_b._last_turn_round == 1

    # 新局随后从外部渠道（owner 侧）单独更新本局信息后，普通缺字段增量绝不误清或被上局继承策略覆盖；明确空禁用列表则应清除
    owner_b.match_map_id = "m03"
    owner_b.match_strategy_id = "band_harold"
    owner_b.match_banned_core = {"乌萨斯"}
    owner_b.match_banned_add = {"助力"}
    brain_b.set_map("m03")
    brain_b.set_strategy("band_harold")
    brain_b.set_banned_covenants({"乌萨斯"}, {"助力"})
    pfc_b.state.apply_event(
        PacketEvent(seq=4, ts=2.5, kind="round_sync", payload={"round_num": 2, "money": 6, "level": 1, "hp": 25, "roster_known": True})
    )
    pfc_b.project_to_controller(phase="新局普通缺字段增量", save_snapshot=False, refresh_advisor=False)
    assert owner_b.match_map_id == "m03"
    assert owner_b.match_strategy_id == "band_harold"
    assert pfc_b.state.strategy_id == "band_harold"
    assert owner_b.match_banned_core == {"乌萨斯"}
    assert owner_b.match_banned_add == {"助力"}
    assert brain_b.env.map_data.map_id == "m03"
    assert brain_b.env.strategy_id == "band_harold"
    assert brain_b._match_banned_core == {"乌萨斯"}
    assert brain_b._match_banned_add == {"助力"}

    pfc_b.state.apply_event(PacketEvent(seq=5, ts=2.8, kind="ban_sync", payload={"banned_core": [], "banned_add": []}))
    pfc_b.project_to_controller(phase="同局明确空禁用", save_snapshot=False, refresh_advisor=False)
    assert owner_b.match_banned_core == set()
    assert owner_b.match_banned_add == set()
    assert brain_b._match_banned_core == set()
    assert brain_b._match_banned_add == set()

    # prematch 入口（R>=2 收到 source=prematch 的 ban_sync）同样保留策略并清理旧地图与禁用
    pfc_b.state.apply_event(
        PacketEvent(seq=6, ts=3.2, kind="ban_sync", payload={"source": "prematch", "map_id": "m06"})
    )
    pfc_b.project_to_controller(phase="prematch开新局", save_snapshot=False, refresh_advisor=False)
    assert pfc_b.state.round_num is None
    assert owner_b._last_turn_round == 0
    assert owner_b.match_map_id == "m06"
    assert owner_b.match_strategy_id == "band_harold"
    assert brain_b.env.strategy_id == "band_harold"

    # 路径 C：普通增量缺字段不得误清 owner/brain 已有地图与禁用；手动锁定字段不得被覆盖或清空
    owner_c = _make_controller(tmp_path / "case_incremental_and_lock")
    brain_c = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner_c.data_dir)
    owner_c.match_map_id = "m05"
    owner_c.match_strategy_id = "band_harold"
    owner_c.match_banned_core = {"乌萨斯"}
    owner_c.match_banned_add = {"精准"}
    brain_c.set_map("m05")
    brain_c.set_strategy("band_harold")
    brain_c.set_banned_covenants({"乌萨斯"}, {"精准"})

    pfc_c = PacketFastController(_ScriptedPacketSource([]), owner=owner_c, brain=brain_c)
    pfc_c.state.apply_event(
        PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round_num": 5, "money": 8, "level": 3, "hp": 20})
    )
    pfc_c.project_to_controller(phase="普通增量缺字段", save_snapshot=False, refresh_advisor=False)
    assert owner_c.match_map_id == "m05"
    assert owner_c.match_strategy_id == "band_harold"
    assert owner_c.match_banned_core == {"乌萨斯"}
    assert owner_c.match_banned_add == {"精准"}
    assert brain_c._match_banned_core == {"乌萨斯"}
    assert brain_c._match_banned_add == {"精准"}

    # 手动锁定 map_id / strategy_id / banned_core，仅放开 banned_add
    brain_c._override_locked_fields.update({"map_id", "strategy_id", "banned_core"})
    pfc_c.state.apply_event(
        PacketEvent(
            seq=2,
            ts=2.0,
            kind="ban_sync",
            payload={
                "source_msg": 300,
                "map_id": "m01",
                "strategy_id": "band_amiya",
                "banned_core": [],
                "banned_add": [],
            },
        )
    )
    pfc_c.project_to_controller(phase="尊重手动锁定", save_snapshot=False, refresh_advisor=False)
    assert owner_c.match_map_id == "m05"
    assert brain_c.env.map_data.map_id == "m05"
    assert owner_c.match_strategy_id == "band_harold"
    assert brain_c.env.strategy_id == "band_harold"
    assert owner_c.match_banned_core == {"乌萨斯"}
    assert brain_c._match_banned_core == {"乌萨斯"}
    assert owner_c.match_banned_add == set()
    assert brain_c._match_banned_add == set()

    # 路径 D：BackgroundPacketBridge 跨局 msg=300 继承上局策略供连打、清理上局旧棋盘禁用，保持名册缺失保护且不误清本局 OCR 兜底棋盘
    owner_d = _make_controller(tmp_path / "case_bridge")
    brain_d = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner_d.data_dir)
    ev_d1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 8,
            "map_id": "m12",
            "strategy_id": "band_bonus",
            "banned_core": ["阿戈尔"],
            "roster_known": True,
            "is_rest_phase": True,
            "units": [{"col": 2, "row": 1, "name": "慕斯", "elite": False, "facing": "right"}],
        },
    )
    ev_d2 = PacketEvent(
        seq=2,
        ts=2.0,
        kind="ban_sync",
        payload={"source_msg": 300, "map_id": "m01", "banned_core": [], "banned_add": []},
    )
    ev_d3 = PacketEvent(
        seq=3,
        ts=3.0,
        kind="round_sync",
        payload={"round_num": 1, "money": 4, "level": 1, "hp": 18, "is_rest_phase": True},
    )
    bridge = BackgroundPacketBridge(_ScriptedPacketSource([[ev_d1], [ev_d2], [ev_d3]]), owner=owner_d, brain=brain_d)
    bridge._poll_once_locked()
    assert owner_d.match_map_id == "m12" and owner_d.match_strategy_id == "band_bonus"
    bridge._poll_once_locked()
    assert owner_d.match_map_id == "m01"
    assert owner_d.match_strategy_id == "band_bonus"
    assert brain_d.env.strategy_id == "band_bonus"
    assert owner_d._last_turn_round == 0
    assert owner_d.match_banned_core == set()
    assert owner_d.board_unit_records == {}
    assert bridge.pf.state.roster_known is False
    # 模拟新局名册尚未补齐时由 OCR 兜底建立的棋盘，随后同局缺名册包不得覆写
    owner_d.board_unit_records = {(1, 1): "初雪"}
    bridge._poll_once_locked()
    assert owner_d.board_unit_records == {(1, 1): "初雪"}
    assert owner_d.match_strategy_id == "band_bonus"
    ready_ok, ready_reason = bridge.is_rest_turn_ready()
    assert ready_ok is False and "名册" in ready_reason


def test_remaining_deploy_updates_on_board_and_cap_changes() -> None:
    """回归测试：场上非召唤数量或部署上限变化时按最新状态重算 remaining_deploy，显式值优先，无关事件保留原值。"""
    ms = PacketMatchState()
    ms.apply_event(
        PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={"round_num": 1, "deploy_cap": 8, "units": []})
    )
    assert ms.remaining_deploy == 8

    # 部署 1 名非召唤干员 -> remaining_deploy 由 8 降为 7
    ms.apply_event(
        PacketEvent(seq=2, ts=1.1, kind="board_sync", payload={"units": [{"col": 1, "row": 1, "name": "初雪"}]})
    )
    assert ms.remaining_deploy == 7

    # 增量添加召唤物不占用部署位 -> 仍为 7
    ms.apply_event(
        PacketEvent(
            seq=3,
            ts=1.2,
            kind="board_sync",
            payload={"incremental": True, "units": [{"col": 2, "row": 1, "name": "机械水獭", "is_summon": True}]},
        )
    )
    assert ms.remaining_deploy == 7

    # 撤下非召唤干员 -> 恢复为 8
    ms.apply_event(
        PacketEvent(
            seq=4,
            ts=1.3,
            kind="board_sync",
            payload={"incremental": True, "units": [{"col": 1, "row": 1, "removed": True}]},
        )
    )
    assert ms.remaining_deploy == 8

    # 全量同步 2 名干员 + 1 名召唤物 -> 以非召唤为准（8 - 2 = 6）
    ms.apply_event(
        PacketEvent(
            seq=5,
            ts=1.4,
            kind="board_sync",
            payload={
                "units": [
                    {"col": 1, "row": 1, "name": "初雪"},
                    {"col": 2, "row": 1, "name": "慕斯"},
                    {"col": 3, "row": 1, "name": "机械水獭", "is_summon": True},
                ]
            },
        )
    )
    assert ms.remaining_deploy == 6

    # 部署上限升至 9（未传 units 与 remaining_deploy）-> 自动更新为 7
    ms.apply_event(PacketEvent(seq=6, ts=1.5, kind="round_sync", payload={"round_num": 2, "deploy_cap": 9}))
    assert ms.remaining_deploy == 7

    # 当前事件显式传 remaining_deploy 优先于推导值
    ms.apply_event(
        PacketEvent(
            seq=7,
            ts=1.6,
            kind="board_sync",
            payload={"units": [{"col": 1, "row": 1, "name": "初雪"}], "remaining_deploy": 5},
        )
    )
    assert ms.remaining_deploy == 5

    # 无关事件（商店/整备/资金 ack）保留当前 remaining_deploy
    ms.apply_event(
        PacketEvent(seq=8, ts=1.7, kind="shop_sync", payload={"shop_cards": [{"slot": 0, "name": "能天使", "price": 3}]})
    )
    ms.apply_event(PacketEvent(seq=9, ts=1.8, kind="action_ack", payload={"action": "refresh", "money": 3}))
    assert ms.remaining_deploy == 5

    # 后续场上数量再次变化且无显式值 -> 按最新上限与非召唤数量更新（9 - 2 = 7）
    ms.apply_event(
        PacketEvent(
            seq=10,
            ts=1.9,
            kind="board_sync",
            payload={
                "units": [
                    {"col": 1, "row": 1, "name": "初雪"},
                    {"col": 2, "row": 2, "name": "慕斯"},
                ]
            },
        )
    )
    assert ms.remaining_deploy == 7


def test_enemy_effects_and_summary_invalidate_across_rounds_and_preserve_in_round() -> None:
    """回归测试：换回合先使旧 enemy_effects 与 enemy_buff_summary 同时失效，避免跨回合半残覆盖；同回合缺字段增量保持兼容。"""
    ms = PacketMatchState()
    ms.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 1,
                "enemy_effects": ["aceffect_enemy_47"],
                "enemy_buff_summary": {"atk_mult": 1.1, "hp_mult": 1.2, "buff": [1.1, 1.2, 5.0, 1.0]},
            },
        )
    )
    assert ms.enemy_effects == ["aceffect_enemy_47"]
    assert ms.enemy_buff_summary["hp_mult"] == 1.2

    # 同回合缺字段增量保留两者
    ms.apply_event(PacketEvent(seq=2, ts=1.2, kind="round_sync", payload={"round_num": 1, "money": 6}))
    ms.apply_event(PacketEvent(seq=3, ts=1.3, kind="board_sync", payload={"units": [{"col": 1, "row": 1, "name": "初雪"}]}))
    assert ms.enemy_effects == ["aceffect_enemy_47"]
    assert ms.enemy_buff_summary["hp_mult"] == 1.2

    # 切入 R2 仅有 enemy_buff_summary -> 旧 ID 必须清空，避免覆盖新汇总
    ms.apply_event(
        PacketEvent(
            seq=4,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 2, "enemy_buff_summary": {"hp_mult": 2.2}},
        )
    )
    assert ms.enemy_effects == []
    assert ms.enemy_buff_summary == {"hp_mult": 2.2}

    # 反向：切入 R3 仅有新 ID -> 旧 summary 必须清空
    ms.apply_event(
        PacketEvent(
            seq=5,
            ts=3.0,
            kind="round_sync",
            payload={"round_num": 3, "enemy_effects": ["aceffect_enemy_48"]},
        )
    )
    assert ms.enemy_effects == ["aceffect_enemy_48"]
    assert ms.enemy_buff_summary == {}

    # 同回合 R3 增量补齐 summary -> 保留 R3 已有 ID
    ms.apply_event(
        PacketEvent(
            seq=6,
            ts=3.2,
            kind="round_sync",
            payload={"round_num": 3, "enemy_buff_summary": {"hp_mult": 1.05}},
        )
    )
    assert ms.enemy_effects == ["aceffect_enemy_48"]
    assert ms.enemy_buff_summary == {"hp_mult": 1.05}

    # 切入 R4 无词条与汇总 -> 两者同时清空
    ms.apply_event(PacketEvent(seq=7, ts=4.0, kind="battle_start", payload={"round_num": 4}))
    assert ms.enemy_effects == []
    assert ms.enemy_buff_summary == {}


def test_late_battle_result_does_not_corrupt_current_phase_or_scalars() -> None:
    """回归测试：R2 battle_start 后迟到的 R1 battle_result(source_msg=311) 绝不污染当前阶段与标量，同时保留上轮战报记录。"""
    ms = PacketMatchState()
    ms.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={"round_num": 1, "hp": 30, "money": 4, "level": 1, "is_rest_phase": True},
        )
    )
    ms.apply_event(PacketEvent(seq=2, ts=1.5, kind="battle_start", payload={"round_num": 1}))
    ms.apply_event(
        PacketEvent(
            seq=3,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 2, "hp": 26, "money": 6, "level": 2, "is_rest_phase": True},
        )
    )
    ms.apply_event(PacketEvent(seq=4, ts=2.5, kind="battle_start", payload={"round_num": 2, "hp": 26, "money": 6}))
    assert ms.round_num == 2
    assert ms.is_battle is True
    assert ms.is_ready is True
    assert ms.is_rest_phase is False

    # 迟到的 R1 战报到达（携带旧血量/旧资金/旧等级/旧阶段/旧词条）
    ms.apply_event(
        PacketEvent(
            seq=5,
            ts=2.6,
            kind="battle_result",
            payload={
                "source_msg": 311,
                "round_num": 1,
                "hp": 30,
                "money": 4,
                "level": 1,
                "leaks": 2,
                "kills": 5,
                "hp_loss": 4,
                "is_battle": False,
                "is_ready": False,
                "is_rest_phase": True,
                "covenant_layers": {"维多利亚": 1},
                "enemy_effects": ["aceffect_enemy_47"],
            },
        )
    )
    assert ms.round_num == 2
    assert ms.is_battle is True, "迟到旧战报不得将当前战斗态 is_battle 错置为 False"
    assert ms.is_ready is True, "迟到旧战报不得将当前就绪态 is_ready 错置为 False"
    assert ms.is_rest_phase is False
    assert ms.hp == 26
    assert ms.money == 6
    assert ms.level == 2
    assert ms.covenant_layers == {}
    assert ms.enemy_effects == []
    assert ms.last_battle_result is not None
    assert ms.last_battle_result["round_num"] == 1
    assert ms.last_battle_result["leaks"] == 2
    assert ms.last_battle_result["hp_loss"] == 4

    # 当前 R2 正常战报到达 -> 正常退出战斗态并更新战报记录
    ms.apply_event(
        PacketEvent(
            seq=6,
            ts=3.0,
            kind="battle_result",
            payload={"source_msg": 311, "round_num": 2, "hp": 22, "leaks": 1, "hp_loss": 4},
        )
    )
    assert ms.round_num == 2
    assert ms.is_battle is False
    assert ms.is_ready is False
    assert ms.hp == 22
    assert ms.last_battle_result["round_num"] == 2
    assert ms.last_battle_result["leaks"] == 1

    # 已有 R2 战报后再收到更旧的 R1 战报 -> 既不污染状态也不回退 last_battle_result
    ms.apply_event(
        PacketEvent(
            seq=7,
            ts=3.1,
            kind="battle_result",
            payload={"source_msg": 311, "round_num": 1, "hp": 30, "leaks": 9},
        )
    )
    assert ms.hp == 22
    assert ms.last_battle_result["round_num"] == 2
    assert ms.last_battle_result["leaks"] == 1


def test_inherited_strategy_adopts_controller_commit_and_accepts_explicit_override(tmp_path: Path) -> None:
    """回归测试：区分仅继承自上局的策略与本局控制器确认/抓包明确新下发的策略（含与上局同名及手动锁优先）。"""
    owner = _make_controller(tmp_path / "strat_commit")
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    # 模拟上一局控制器曾选过其他策略并置过 _match_strategy_committed=True，确保跨局时不误判为本局已选策
    owner.match_strategy_id = "band_harold"
    owner._match_strategy_committed = True
    brain.set_strategy("band_harold")

    pfc = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=brain)
    pfc.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={"round_num": 8, "money": 10, "level": 4, "hp": 15, "map_id": "m12", "strategy_id": "band_bonus"},
        )
    )
    pfc.project_to_controller(phase="上局R8确认band_bonus", save_snapshot=False, refresh_advisor=False)
    assert owner.match_strategy_id == "band_bonus"
    assert brain.env.strategy_id == "band_bonus"

    # 新局 msg=300（无 strategy_id）：继承 band_bonus，复位上局 _match_strategy_committed，且 _last_turn_round 为 0
    pfc.state.apply_event(
        PacketEvent(seq=2, ts=2.0, kind="ban_sync", payload={"source_msg": 300, "map_id": "m01"})
    )
    pfc.project_to_controller(phase="新局msg300继承", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.round_num is None
    assert owner._last_turn_round == 0
    assert owner._match_strategy_committed is False
    assert pfc.state.strategy_id == "band_bonus"
    assert owner.match_strategy_id == "band_bonus"
    assert brain.env.strategy_id == "band_bonus"

    # 本局控制器在选策页确认选了 band_amiya（复刻 main.py:8540-45 写入三件套）
    owner.match_strategy_id = "band_amiya"
    owner._match_strategy_committed = True
    brain.set_strategy("band_amiya")

    # 随后收到 R1 round_sync 与 shop_sync 无关增量：绝不被上局 band_bonus 覆盖，应接纳并继承 band_amiya
    pfc.state.apply_event(
        PacketEvent(seq=3, ts=2.5, kind="round_sync", payload={"round_num": 1, "money": 4, "level": 1, "hp": 25})
    )
    pfc.project_to_controller(phase="新局R1接纳控制器策略", save_snapshot=False, refresh_advisor=False)
    pfc.state.apply_event(
        PacketEvent(seq=4, ts=2.7, kind="shop_sync", payload={"shop_cards": [{"slot": 0, "name": "慕斯", "price": 2}]})
    )
    pfc.project_to_controller(phase="同局shop_sync无关增量", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.strategy_id == "band_amiya"
    assert owner.match_strategy_id == "band_amiya"
    assert owner._match_strategy_committed is True
    assert brain.env.strategy_id == "band_amiya"

    # 后续若有明确 strategy_pick（如 band_harold，或与上局同名的 band_bonus）仍须覆盖
    pfc.state.apply_event(
        PacketEvent(seq=5, ts=3.0, kind="strategy_pick", payload={"strategy_id": "band_harold"})
    )
    pfc.project_to_controller(phase="明确strategy_pick覆盖", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.strategy_id == "band_harold"
    assert owner.match_strategy_id == "band_harold"
    assert brain.env.strategy_id == "band_harold"

    pfc.state.apply_event(
        PacketEvent(seq=6, ts=3.2, kind="strategy_pick", payload={"strategy_id": "band_bonus"})
    )
    pfc.project_to_controller(phase="明确同名strategy_pick覆盖", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.strategy_id == "band_bonus"
    assert owner.match_strategy_id == "band_bonus"
    assert brain.env.strategy_id == "band_bonus"

    # 手动覆盖锁优先于控制器变动与抓包显式下发
    owner.match_strategy_id = "band_amiya"
    brain.set_strategy("band_amiya")
    brain._override_locked_fields.add("strategy_id")
    pfc.state.apply_event(
        PacketEvent(seq=7, ts=3.5, kind="strategy_pick", payload={"strategy_id": "band_harold"})
    )
    pfc.project_to_controller(phase="手动锁优先", save_snapshot=False, refresh_advisor=False)
    assert owner.match_strategy_id == "band_amiya"
    assert brain.env.strategy_id == "band_amiya"


def test_new_match_empty_bans_clear_once_and_preserve_later_ocr_bans(tmp_path: Path) -> None:
    """回归测试：开局空或缺失禁用仅清除上局禁用一次，不反复抹掉后续同局 OCR 禁用更新；再次显式下发 [] 仍清空，每字段独立且锁优先。"""
    owner = _make_controller(tmp_path / "ban_once")
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    pfc = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=brain)

    # 上一局有禁用项
    pfc.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={"round_num": 6, "banned_core": ["阿戈尔"], "banned_add": ["精准"]},
        )
    )
    pfc.project_to_controller(phase="上局禁用投影", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_core == {"阿戈尔"}
    assert owner.match_banned_add == {"精准"}
    assert brain._match_banned_core == {"阿戈尔"}
    assert brain._match_banned_add == {"精准"}

    # 新局 msg=300：banned_core 显式为空 []，banned_add 缺失 -> 清除上一局两个字段的禁用一次
    pfc.state.apply_event(
        PacketEvent(seq=2, ts=2.0, kind="ban_sync", payload={"source_msg": 300, "map_id": "m01", "banned_core": []})
    )
    pfc.project_to_controller(phase="新局清除上局禁用一次", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_core == set()
    assert owner.match_banned_add == set()
    assert brain._match_banned_core == set()
    assert brain._match_banned_add == set()

    # 同局随后 OCR 识别出乌萨斯与助力（owner 与 brain 同时更新）
    owner.match_banned_core = {"乌萨斯"}
    owner.match_banned_add = {"助力"}
    brain.set_banned_covenants({"乌萨斯"}, {"助力"})

    # 来 R1 round_sync、shop_sync、action_ack 等缺字段增量 -> 必须完整保留 OCR 识别的禁用项
    pfc.state.apply_event(
        PacketEvent(seq=3, ts=2.5, kind="round_sync", payload={"round_num": 1, "money": 4, "level": 1, "hp": 25})
    )
    pfc.project_to_controller(phase="R1缺字段增量", save_snapshot=False, refresh_advisor=False)
    pfc.state.apply_event(
        PacketEvent(seq=4, ts=2.7, kind="shop_sync", payload={"shop_cards": [{"slot": 0, "name": "慕斯", "price": 2}]})
    )
    pfc.project_to_controller(phase="shop_sync缺字段增量", save_snapshot=False, refresh_advisor=False)
    pfc.state.apply_event(PacketEvent(seq=5, ts=2.9, kind="action_ack", payload={"action": "refresh", "money": 2}))
    pfc.project_to_controller(phase="ack缺字段增量", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_core == {"乌萨斯"}
    assert owner.match_banned_add == {"助力"}
    assert brain._match_banned_core == {"乌萨斯"}
    assert brain._match_banned_add == {"助力"}

    # 每字段独立：单独显式下发 banned_core=[] -> 仅清空 banned_core，保留 banned_add
    pfc.state.apply_event(PacketEvent(seq=6, ts=3.2, kind="ban_sync", payload={"banned_core": []}))
    pfc.project_to_controller(phase="单独清空banned_core", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_core == set()
    assert brain._match_banned_core == set()
    assert owner.match_banned_add == {"助力"}
    assert brain._match_banned_add == {"助力"}

    # 锁定 banned_add 时显式下发 banned_add=[] 受锁保护；解锁后再次下发显式 [] 清空
    brain._override_locked_fields.add("banned_add")
    pfc.state.apply_event(PacketEvent(seq=7, ts=3.5, kind="ban_sync", payload={"banned_add": []}))
    pfc.project_to_controller(phase="锁定保护banned_add", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_add == {"助力"}
    assert brain._match_banned_add == {"助力"}

    brain._override_locked_fields.discard("banned_add")
    pfc.state.apply_event(PacketEvent(seq=8, ts=3.8, kind="ban_sync", payload={"banned_add": []}))
    pfc.project_to_controller(phase="解锁后显式清空banned_add", save_snapshot=False, refresh_advisor=False)
    assert owner.match_banned_add == set()
    assert brain._match_banned_add == set()

    # 补充场景：R8 后收到开局 ban_sync（300 或 802）本身已携带非空本局禁用，随后进入 R1（未带 ban 字段，触发影子环境回合回退）时，brain 不得丢失本局有效禁用
    pfc.state.apply_event(
        PacketEvent(
            seq=9,
            ts=4.0,
            kind="round_sync",
            payload={"round_num": 8, "banned_core": ["阿戈尔"], "banned_add": ["精准"]},
        )
    )
    pfc.project_to_controller(phase="R8旧局禁用", save_snapshot=False, refresh_advisor=False)
    assert brain._match_banned_core == {"阿戈尔"} and brain._match_banned_add == {"精准"}

    for idx_case, ban_payload in enumerate(
        (
            {"source_msg": 300, "map_id": "m10", "banned_core": ["乌萨斯"], "banned_add": ["助力"]},
            {"source_msg": 802, "map_id": "m10", "banned_core": ["维多利亚"], "banned_add": ["灵巧"]},
        ),
        start=1,
    ):
        exp_bc = set(ban_payload["banned_core"])
        exp_ba = set(ban_payload["banned_add"])
        base_seq = 10 + idx_case * 10
        if idx_case == 2:
            pfc.state.apply_event(
                PacketEvent(seq=base_seq, ts=5.0, kind="round_sync", payload={"round_num": 8, "money": 10, "level": 4, "hp": 18})
            )
            pfc.project_to_controller(phase="推进至R8触发802跨局", save_snapshot=False, refresh_advisor=False)
        pfc.state.apply_event(PacketEvent(seq=base_seq + 1, ts=5.2, kind="ban_sync", payload=ban_payload))
        pfc.project_to_controller(phase="开局ban_sync自带非空禁用", save_snapshot=False, refresh_advisor=False)
        assert pfc.state.banned_core == exp_bc and pfc.state.banned_add == exp_ba
        assert owner.match_banned_core == exp_bc and owner.match_banned_add == exp_ba
        assert brain._match_banned_core == exp_bc and brain._match_banned_add == exp_ba

        pfc.state.apply_event(
            PacketEvent(
                seq=base_seq + 2,
                ts=5.5,
                kind="round_sync",
                payload={"round_num": 1, "money": 4, "level": 1, "hp": 25, "is_rest_phase": True},
            )
        )
        pfc.project_to_controller(phase="R1未带ban字段回退同步", save_snapshot=False, refresh_advisor=False)
        assert pfc.state.banned_core == exp_bc and pfc.state.banned_add == exp_ba
        assert owner.match_banned_core == exp_bc and owner.match_banned_add == exp_ba
        assert brain._match_banned_core == exp_bc
        assert brain._match_banned_add == exp_ba


def test_advisor_invalidates_on_board_clear_cross_round_and_exception(tmp_path: Path) -> None:
    """回归测试：棋盘清空、跨轮（含 refresh_advisor=False）或顾问异常均使过期预测/建议失效，同时保持同回合无关事件与 status_only 行为。"""
    from agent.battle_advisor import BattleAdvisor

    owner = _make_controller(tmp_path / "advisor_inv")
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    advisor = BattleAdvisor()
    pfc = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=brain, advisor=advisor)

    valid_units = [{"name": "初雪", "col": 1, "row": 1, "elite": False, "facing": "right"}]
    valid_shop = [{"slot": 0, "name": "初雪", "kind": "operator", "price": 2}]

    # 1) R1 场上有干员 -> 生成 R1 战斗预测与手操建议
    pfc.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 1,
                "money": 4,
                "level": 1,
                "hp": 30,
                "deploy_cap": 6,
                "map_id": "m10",
                "roster_known": True,
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": valid_shop,
                "units": valid_units,
            },
        )
    )
    pfc.project_to_controller(phase="R1有干员", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is not None
    assert pfc.last_advice is not None
    assert owner._last_battle_prediction is not None
    assert owner._last_hand_advice is not None
    assert owner._last_planned_units

    # 同回合无关事件（refresh_advisor=False）与 status_only=True 均保留当前 R1 预测与建议
    pfc.state.apply_event(PacketEvent(seq=2, ts=1.2, kind="action_ack", payload={"action": "freeze", "frozen": True}))
    pfc.project_to_controller(phase="R1同回合无关事件", save_snapshot=False, refresh_advisor=False)
    assert pfc.last_prediction is not None and owner._last_battle_prediction is not None
    assert pfc.last_advice is not None and owner._last_hand_advice is not None
    pfc.project_to_controller(phase="R1仅状态同步", save_snapshot=False, refresh_advisor=False, status_only=True)
    assert pfc.last_prediction is not None and owner._last_battle_prediction is not None
    assert pfc.last_advice is not None and owner._last_hand_advice is not None

    # 2) R1 board_sync 清空棋盘，再到 R2 空棋盘 -> 旧 R1 战斗预测必须立即失效且在 R2 绝不残留
    pfc.state.apply_event(PacketEvent(seq=3, ts=1.5, kind="board_sync", payload={"units": []}))
    pfc.project_to_controller(phase="R1棋盘清空", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is None
    assert owner._last_battle_prediction is None
    assert owner._last_planned_units == ()

    pfc.state.apply_event(
        PacketEvent(
            seq=4,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 2, "money": 6, "level": 1, "hp": 30, "map_id": "m10", "roster_known": True, "is_rest_phase": True},
        )
    )
    pfc.project_to_controller(phase="R2空棋盘", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is None
    assert owner._last_battle_prediction is None

    # 3) R3 有干员刷新预测与建议后，切到 R4 且 refresh_advisor=False -> 跨轮投影必须使上一轮预测与建议同时失效
    pfc.state.apply_event(
        PacketEvent(
            seq=5,
            ts=3.0,
            kind="round_sync",
            payload={
                "round_num": 3,
                "money": 8,
                "level": 2,
                "hp": 28,
                "deploy_cap": 6,
                "map_id": "m10",
                "roster_known": True,
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": valid_shop,
                "units": valid_units,
            },
        )
    )
    pfc.project_to_controller(phase="R3有干员", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is not None and pfc.last_advice is not None
    assert owner._last_battle_prediction is not None and owner._last_hand_advice is not None

    pfc.state.apply_event(
        PacketEvent(
            seq=6,
            ts=4.0,
            kind="round_sync",
            payload={
                "round_num": 4,
                "money": 9,
                "level": 2,
                "hp": 28,
                "deploy_cap": 6,
                "map_id": "m10",
                "roster_known": True,
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": valid_shop,
                "units": valid_units,
            },
        )
    )
    pfc.project_to_controller(phase="R4跨轮未刷新顾问", save_snapshot=False, refresh_advisor=False)
    assert pfc.last_prediction is None
    assert pfc.last_advice is None
    assert owner._last_battle_prediction is None
    assert owner._last_hand_advice is None

    # 4) R4 刷新出结果后切 R5，若顾问抛异常，不阻断投影且绝不返回旧 R4 结果
    pfc.project_to_controller(phase="R4补刷顾问", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is not None and pfc.last_advice is not None

    class _BoomAdvisor:
        def predict_battle(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom predict")

        def advise_hand_play(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom advice")

    pfc.advisor = _BoomAdvisor()
    pfc.state.apply_event(
        PacketEvent(
            seq=7,
            ts=5.0,
            kind="round_sync",
            payload={
                "round_num": 5,
                "money": 10,
                "level": 3,
                "hp": 28,
                "deploy_cap": 6,
                "map_id": "m10",
                "roster_known": True,
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": valid_shop,
                "units": valid_units,
            },
        )
    )
    pfc.project_to_controller(phase="R5顾问异常", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is None
    assert pfc.last_advice is None
    assert owner._last_battle_prediction is None
    assert owner._last_hand_advice is None


def test_mid_match_strategy_pick_with_or_without_round_preserves_match_state(tmp_path: Path) -> None:
    """回归测试：当局中途（如 R6）收到带或不带 round_num 的 strategy_pick 仅替换策略，绝不误判为跨局而清空血、钱、地图、单位或禁用；真正跨局仍继承策略供连打。"""
    owner = _make_controller(tmp_path / "mid_strat_pick")
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    pfc = PacketFastController(_ScriptedPacketSource([]), owner=owner, brain=brain)

    pfc.state.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 6,
                "money": 14,
                "level": 4,
                "hp": 19,
                "deploy_cap": 6,
                "map_id": "m10",
                "strategy_id": "band_amiya",
                "banned_core": ["乌萨斯"],
                "banned_add": ["助力"],
                "covenant_layers": {"谢拉格": 3},
                "roster_known": True,
                "is_rest_phase": True,
                "units": [{"name": "初雪", "col": 1, "row": 1, "elite": False, "facing": "right"}],
                "bench": [{"slot": 0, "name": "慕斯", "elite": False}],
            },
        )
    )
    pfc.project_to_controller(phase="R6基线", save_snapshot=False, refresh_advisor=False)
    epoch_r6 = pfc.state.match_epoch

    # 1) 同局 R6 收到携带 round_num=6 的 strategy_pick -> 策略更新，全部局内状态保留
    pfc.state.apply_event(
        PacketEvent(seq=2, ts=1.2, kind="strategy_pick", payload={"strategy_id": "band_bonus", "round_num": 6})
    )
    pfc.project_to_controller(phase="R6带轮次切换策略", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.match_epoch == epoch_r6
    assert pfc.state.strategy_id == "band_bonus"
    assert owner.match_strategy_id == "band_bonus"
    assert brain.env.strategy_id == "band_bonus"
    assert pfc.state.round_num == 6 and owner._last_turn_round == 6
    assert pfc.state.money == 14 and pfc.state.hp == 19 and pfc.state.level == 4
    assert pfc.state.map_id == "m10" and owner.match_map_id == "m10" and brain.env.map_data.map_id == "m10"
    assert (1, 1) in pfc.state.board_units and owner.board_unit_records == {(1, 1): "初雪"}
    assert 0 in pfc.state.bench_units and owner.live_bench_slots == [(0, "慕斯")]
    assert pfc.state.banned_core == {"乌萨斯"} and owner.match_banned_core == {"乌萨斯"} and brain._match_banned_core == {"乌萨斯"}
    assert pfc.state.banned_add == {"助力"} and owner.match_banned_add == {"助力"} and brain._match_banned_add == {"助力"}
    assert pfc.state.covenant_layers == {"谢拉格": 3} and owner.match_layers == {"谢拉格": 3}

    # 2) 同局 R6 收到不带 round_num 的 strategy_pick -> 同样仅替换策略，不清空任何局内状态
    pfc.state.apply_event(
        PacketEvent(seq=3, ts=1.4, kind="strategy_pick", payload={"strategy_id": "band_harold"})
    )
    pfc.project_to_controller(phase="R6无轮次切换策略", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.match_epoch == epoch_r6
    assert pfc.state.strategy_id == "band_harold"
    assert owner.match_strategy_id == "band_harold"
    assert brain.env.strategy_id == "band_harold"
    assert pfc.state.round_num == 6 and pfc.state.money == 14 and pfc.state.hp == 19
    assert pfc.state.map_id == "m10" and owner.match_map_id == "m10"
    assert owner.board_unit_records == {(1, 1): "初雪"}
    assert owner.match_banned_core == {"乌萨斯"} and brain._match_banned_core == {"乌萨斯"}
    assert owner.match_banned_add == {"助力"} and brain._match_banned_add == {"助力"}

    # 3) 随后真正跨局（R>=2 -> R1 round_sync）仍清理旧地图/棋盘/禁用，同时保留上局最新策略 band_harold 用于连打，显式新选择可覆盖
    pfc.state.apply_event(
        PacketEvent(seq=4, ts=2.0, kind="round_sync", payload={"round_num": 1, "money": 4, "level": 1, "hp": 25})
    )
    pfc.project_to_controller(phase="新局R1沿用策略", save_snapshot=False, refresh_advisor=False)
    assert pfc.state.match_epoch == epoch_r6 + 1
    assert owner.match_map_id is None and owner.board_unit_records == {} and owner.match_banned_core == set()
    assert pfc.state.strategy_id == "band_harold"
    assert owner.match_strategy_id == "band_harold"
    assert brain.env.strategy_id == "band_harold"


def _make_offline_sniffer(
    tmp_path: Path,
    name: str,
    *,
    is_admin: bool = False,
    rc: int | None = None,
    stderr_bytes: bytes = b"",
    dbg_dir: Path | None = None,
    sess_dir: Path | None = None,
):
    """构造离线模拟 PassiveSocketSnifferSource（无真实子进程、无流量、无设备依赖）。"""
    import io

    cap = tmp_path / "stronghold_cap.exe"
    if not cap.exists():
        cap.write_bytes(b"MZ")
    probe = {
        "ok": True,
        "capturer_ready": True,
        "capturer_path": str(cap),
        "npcap_ready": True,
        "etw_ready": True,
        "is_admin": is_admin,
        "recommended_backend": "etw",
        "recommended_source": "live://etw",
        "recommended_if": "etw:all",
        "proxy_proc": "Arknights.exe",
        "adapters": [],
    }

    class _Tail:
        def __init__(self, _p: Path) -> None:
            self.batches: list[list[Any]] = [[type("_Seg", (), {"payload": b"x"})()]]

        def poll_tcp_segments(self) -> list[Any]:
            return self.batches.pop(0) if self.batches else []

    class _Dec:
        def __init__(self, mapper: Any = None) -> None:
            self.mapper = mapper

        def feed_tcp_segment(self, _seg: Any) -> list[tuple[str, dict[str, Any], float]]:
            return [("round_sync", {"round": 3, "money": 9, "level": 2, "hp": 24, "map_id": "m01"}, 100.0)]

    class _Proc:
        def __init__(self, init_rc: int | None, err: bytes) -> None:
            self.rc = init_rc
            self.stderr = io.BytesIO(err)

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.rc = 0

        def kill(self) -> None:
            self.rc = -9

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0 if self.rc is None else self.rc

    proc = _Proc(0 if (not is_admin and rc is None) else rc, stderr_bytes)
    spawns = [0]
    sdir = sess_dir or (tmp_path / f"sess_{name}")
    ddir = dbg_dir or (tmp_path / f"dbg_{name}")

    def _spawn(_cmd: list[str], **_kw: Any) -> _Proc:
        spawns[0] += 1
        return proc

    src = PassiveSocketSnifferSource(
        "live://auto",
        session_dir=sdir,
        registry_debug_dir=ddir,
        probe_fn=lambda: dict(probe),
        popen_fn=_spawn,
        tail_reader_cls=_Tail,
        decoder_cls=_Dec,
    )
    return src, sdir, ddir, proc, spawns


def test_parent_signal_stop_normal_kept_and_deleted_stop_file(tmp_path: Path) -> None:
    """父进程停止后（无论原生是否删除 live.stop），仅在 status=stopped 时转入 stopped/EOF 且不误报、不重启。"""
    for delete_stop_file in (False, True):
        tag = "del" if delete_stop_file else "keep"
        src, sdir, ddir, _proc, spawns = _make_offline_sniffer(tmp_path, tag)
        src.open()
        (sdir / "live-status.json").write_text('{"status":"running","detail":"ok"}', encoding="utf-8")
        assert len(src.poll_events()) == 1
        assert src.status().state == "active_plaintext"
        assert src._closing is False

        assert signal_active_live_capture_stop(debug_dir=ddir, wait_timeout=0.0) is True
        assert signal_active_live_capture_stop(debug_dir=ddir, wait_timeout=0.0) is False
        assert (sdir / "live.stop.requested").is_file()
        # 原生仍处于 running 未完成停止时，不得提前标为 stopped
        assert src.poll_events() == []
        assert src.status().state == "active_plaintext"
        assert src.is_eof() is False

        if delete_stop_file:
            (sdir / "live.stop").unlink()
        (sdir / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
        assert src.poll_events() == []
        st = src.status()
        assert st.state == "stopped" and not st.fallback_recommended and st.last_error == ""
        assert src.is_eof() is True

        # 停止后再调用 open / poll_events 绝不自动重启
        src.open()
        assert src.poll_events() == []
        assert spawns[0] == 1
        src.close()


def test_unexpected_stop_without_valid_session_stop_request_still_errors(tmp_path: Path) -> None:
    """无有效本会话停止请求（缺失、旧/无令牌凭证、直接模式提前 exit=0）仍按异常诊断。"""
    # 1) 缺失任何停止标记
    src1, sdir1, ddir1, _p1, _s1 = _make_offline_sniffer(tmp_path, "no_req")
    src1.open()
    (sdir1 / "live-status.json").write_text('{"status":"stopped","detail":"driver_reset"}', encoding="utf-8")
    assert src1.poll_events() == []
    assert src1.status().state == "error" and src1.status().fallback_recommended is True
    assert "driver_reset" in src1.status().last_error
    assert not (ddir1 / "live_capture_active.json").exists()
    src1.close()
    assert src1.status().state == "error"

    # 2) 无效旧凭证（错令牌或无令牌）不得放行
    for tag, tok in (("wrong_tok", "stale_token"), ("empty_tok", "")):
        src2, sdir2, _d2, _p2, _s2 = _make_offline_sniffer(tmp_path, tag)
        src2.open()
        (sdir2 / "live.stop.requested").write_text(
            json.dumps({"stop_file": str(sdir2 / "live.stop"), "session_token": tok}), encoding="utf-8"
        )
        (sdir2 / "live-status.json").write_text('{"status":"stopped","detail":"unexpected"}', encoding="utf-8")
        assert src2.poll_events() == []
        assert src2.status().state == "error" and src2.status().fallback_recommended is True
        src2.close()

    # 3) 直接模式未下发停止请求却 exit=0 退出 -> 按异常诊断，不留假 active
    src3, _sdir3, _d3, proc3, _s3 = _make_offline_sniffer(tmp_path, "direct_exit0", is_admin=True, rc=None)
    src3.open()
    assert len(src3.poll_events()) == 1
    assert src3.status().state == "active_plaintext"
    proc3.rc = 0
    assert src3.poll_events() == []
    assert src3.status().state == "error" and src3.status().fallback_recommended is True
    src3.close()


def test_stop_request_never_swallows_real_error_nonzero_or_write_failure(tmp_path: Path) -> None:
    """真实 status=error、非零退出绝不吞掉；live.stop 写失败时撤回标记、保留登记并支持重试。"""
    from unittest import mock

    # 1) 真实 status=error
    src_e, sdir_e, ddir_e, _pe, _se = _make_offline_sniffer(tmp_path, "real_err")
    src_e.open()
    assert signal_active_live_capture_stop(debug_dir=ddir_e, wait_timeout=0.0) is True
    (sdir_e / "live-status.json").write_text('{"status":"error","detail":"etw flush failed"}', encoding="utf-8")
    assert src_e.poll_events() == []
    assert src_e.status().state == "error" and "etw flush failed" in src_e.status().last_error
    src_e.close()
    assert src_e.status().state == "error"

    # 2) 直接模式有停止请求但进程非零退出
    src_rc, sdir_rc, ddir_rc, proc_rc, _src = _make_offline_sniffer(
        tmp_path, "nonzero", is_admin=True, rc=None, stderr_bytes=b"shutdown crash\n"
    )
    src_rc.open()
    assert signal_active_live_capture_stop(debug_dir=ddir_rc, wait_timeout=0.0) is True
    (sdir_rc / "live.stop").unlink()
    (sdir_rc / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
    proc_rc.rc = 2
    assert src_rc.poll_events() == []
    assert src_rc.status().state == "error" and "shutdown crash" in src_rc.status().last_error
    src_rc.close()

    # 3) live.stop 写失败：撤回 requested 标记且保留登记，不误判停止，随后重试可成功停止
    src_f, sdir_f, ddir_f, _pf, _sf = _make_offline_sniffer(tmp_path, "write_fail")
    src_f.open()
    (sdir_f / "live-status.json").write_text('{"status":"running","detail":"ok"}', encoding="utf-8")
    orig_write_text = Path.write_text

    def _fail_live_stop(self_p: Path, *args: Any, **kwargs: Any) -> int:
        if self_p == sdir_f / "live.stop":
            raise OSError("disk busy")
        return orig_write_text(self_p, *args, **kwargs)

    with mock.patch.object(Path, "write_text", _fail_live_stop):
        assert signal_active_live_capture_stop(debug_dir=ddir_f, wait_timeout=0.0) is False
    assert not (sdir_f / "live.stop").exists()
    assert not (sdir_f / "live.stop.requested").exists()
    assert (ddir_f / "live_capture_active.json").is_file()

    # 重试成功，原生删 live.stop 后写 stopped -> 正常进入 stopped
    assert signal_active_live_capture_stop(debug_dir=ddir_f, wait_timeout=0.0) is True
    (sdir_f / "live.stop").unlink()
    (sdir_f / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
    assert src_f.poll_events() == []
    assert src_f.status().state == "stopped" and not src_f.status().fallback_recommended
    src_f.close()


def test_concurrent_signal_stop_and_session_isolation(tmp_path: Path) -> None:
    """并发轮询停止无误报，连续新会话清理旧停止标记，且旧会话注销不得影响新会话登记。"""
    ddir = tmp_path / "dbg_iso"
    src1, sdir1, _, _p1, spawns1 = _make_offline_sniffer(tmp_path, "c1", dbg_dir=ddir)
    src1.open()
    (sdir1 / "live-status.json").write_text('{"status":"running","detail":"ok"}', encoding="utf-8")
    assert len(src1.poll_events()) == 1

    seen: list[tuple[str, bool]] = []
    done = threading.Event()

    def _poller() -> None:
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            src1.poll_events()
            st = src1.status()
            seen.append((st.state, st.fallback_recommended))
            if st.state == "stopped":
                break
            time.sleep(0.003)
        done.set()

    th = threading.Thread(target=_poller, daemon=True)
    th.start()
    time.sleep(0.015)
    assert signal_active_live_capture_stop(debug_dir=ddir, wait_timeout=0.0) is True
    (sdir1 / "live.stop").unlink(missing_ok=True)
    (sdir1 / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
    th.join(timeout=2.0)
    assert done.is_set() and seen
    assert all(state != "error" and not fb for state, fb in seen)
    assert src1.status().state == "stopped" and spawns1[0] == 1

    # 连续新会话（即使复用同一目录残留旧停止标记）会清理旧标记并登记新 token，旧会话 close 不得误删新登记
    sdir2 = tmp_path / "sess_c2"
    sdir2.mkdir(parents=True, exist_ok=True)
    (sdir2 / "live.stop").write_text("old\n", encoding="utf-8")
    (sdir2 / "live.stop.requested").write_text('{"stop_file":"old","session_token":"old"}', encoding="utf-8")
    src2, _, _, _p2, _s2 = _make_offline_sniffer(tmp_path, "c2", dbg_dir=ddir, sess_dir=sdir2)
    src2.open()
    assert not (sdir2 / "live.stop").exists() and not (sdir2 / "live.stop.requested").exists()
    assert src2.status().state == "listening" and not src2.is_eof()

    src1.close()
    reg_file = ddir / "live_capture_active.json"
    assert reg_file.is_file()
    assert json.loads(reg_file.read_text(encoding="utf-8")).get("session_token") == src2._session_token
    src2.close()
    assert not reg_file.exists()


def test_stop_request_edge_unopened_close_direct_close_rc_and_elevate_cancel(tmp_path: Path) -> None:
    """边界回归：未 open 实例 close 不误删登记且二次 close 不重发；直接/提权非零退出与活进程 stderr 保护。"""
    ddir = tmp_path / "dbg_edges"
    # 1) 活跃实例 A 已登记，共享 dbg_dir 但从未 open 的 B.close() 不得误删 A 登记；A 二次 close 不重发 live.stop
    src_a, sdir_a, _, _pa, _sa = _make_offline_sniffer(tmp_path, "edge_a", dbg_dir=ddir)
    src_b, _sdir_b, _, _pb, _sb = _make_offline_sniffer(tmp_path, "edge_b", dbg_dir=ddir)
    src_a.open()
    reg_file = ddir / "live_capture_active.json"
    assert reg_file.is_file()
    src_b.close()
    assert reg_file.is_file()
    assert json.loads(reg_file.read_text(encoding="utf-8")).get("session_token") == src_a._session_token

    src_a.close()
    assert (sdir_a / "live.stop").is_file()
    (sdir_a / "live.stop").unlink()
    (sdir_a / "live.stop.requested").unlink(missing_ok=True)
    src_a.close()
    assert not (sdir_a / "live.stop").exists()
    assert not (sdir_a / "live.stop.requested").exists()

    # 2) 直接模式收到父进程停止且 live.stop 被删 + status=stopped，但 proc 已自然退出 rc=3，直接 close 不吞错
    src_d, sdir_d, ddir_d, proc_d, _sd = _make_offline_sniffer(
        tmp_path, "edge_direct_rc3", is_admin=True, rc=None, stderr_bytes=b"direct exit 3\n"
    )
    src_d.open()
    assert signal_active_live_capture_stop(debug_dir=ddir_d, wait_timeout=0.0) is True
    (sdir_d / "live.stop").unlink()
    (sdir_d / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
    proc_d.rc = 3
    src_d.close()
    assert src_d.status().state == "error" and src_d.status().fallback_recommended is True
    assert "direct exit 3" in src_d.status().last_error

    # 2b) 已有原生 status=error 时，直接 close 优先保留原生错误，不被 proc.rc 覆盖
    src_e, sdir_e, ddir_e, proc_e, _se = _make_offline_sniffer(
        tmp_path, "edge_err_first", is_admin=True, rc=None, stderr_bytes=b"secondary exit 3\n"
    )
    src_e.open()
    (sdir_e / "live-status.json").write_text('{"status":"error","detail":"native_err_first"}', encoding="utf-8")
    proc_e.rc = 3
    src_e.close()
    assert src_e.status().state == "error" and "native_err_first" in src_e.status().last_error

    # 2c) 自己 terminate() 导致的非零退出不得误报错误，且活进程绝不读取 stderr
    src_t, sdir_t, _ddir_t, proc_t, _st = _make_offline_sniffer(tmp_path, "edge_self_term", is_admin=True, rc=None)

    class _NoReadAliveStderr:
        def read(self) -> bytes:
            raise AssertionError("禁止读取仍在运行的活进程 stderr")

        def close(self) -> None:
            pass

    proc_t.stderr = _NoReadAliveStderr()
    proc_t.terminate = lambda: setattr(proc_t, "rc", -15)  # type: ignore[method-assign]
    src_t.open()
    assert src_t.poll_events() != []
    src_t.close()
    assert src_t.status().state == "stopped" and src_t.status().fallback_recommended is False

    # 3) --elevate 启动器尚未结束时有主动停止标记且 status=stopped，随后启动器返回 1223 -> 保留 UAC 取消诊断
    src_u, sdir_u, ddir_u, proc_u, _su = _make_offline_sniffer(
        tmp_path, "edge_uac_1223", is_admin=False, rc=None, stderr_bytes=b"UAC_CANCELLED\n"
    )
    proc_u.rc = None  # 启动器尚未结束
    src_u.open()
    assert src_u.status().state == "listening"
    assert signal_active_live_capture_stop(debug_dir=ddir_u, wait_timeout=0.0) is True
    (sdir_u / "live.stop").unlink()
    (sdir_u / "live-status.json").write_text('{"status":"stopped","detail":"stop-file"}', encoding="utf-8")
    proc_u.rc = 1223
    assert src_u.poll_events() == []
    st_u = src_u.status()
    assert st_u.state == "permission_denied_admin_required" and st_u.fallback_recommended is True
    assert "UAC" in st_u.last_error
    src_u.close()


def test_decision_state_machine_and_mode_auto_sync(tmp_path: Path) -> None:
    """校验 PacketMatchState 决策池状态机（激活/中途306保活/332更新/331静默/code=3清空/300跨局保mode_id与my_seat）及 mode_id 自动同步。"""
    owner = _make_controller(tmp_path)
    logs: list[str] = []
    src = _ScriptedPacketSource([])
    pfc = PacketFastController(src, owner=owner, on_status=logs.append)

    # 1) s2c:300 联机开局：reset_for_new_match 后同帧 mode_id / my_seat 不得被清空，并自动切换 owner.set_play_mode("coop")
    ev_300_coop = PacketEvent(
        seq=1,
        ts=10.0,
        kind="ban_sync",
        payload={
            "source_msg": 300,
            "mode_id": "mode_multi_abyss",
            "my_seat": 3,
            "map_id": "m01",
            "banned_core": ["乌萨斯"],
        },
    )
    pfc._consume_events([ev_300_coop])
    assert pfc.state.mode_id == "mode_multi_abyss"
    assert pfc.state.my_seat == 3
    assert pfc.state.is_coop_mode is True
    assert owner._play_mode == "coop"
    assert sum("抓包模式同步" in m and "联机模式" in m for m in logs) == 1

    # 同局同 mode_id 重复到达与投影时去重不刷屏
    pfc._consume_events(
        [
            PacketEvent(
                seq=2,
                ts=10.2,
                kind="round_sync",
                payload={"round_num": 2, "mode_id": "mode_multi_abyss", "my_seat": 3, "is_rest_phase": True},
            )
        ]
    )
    pfc.project_to_controller(phase="联机同步", save_snapshot=False, refresh_advisor=False)
    assert sum("抓包模式同步" in m for m in logs) == 1

    # 2) s2c:302 code=2 激活联机 6选1，初始轮到 Seat 2（非本机）
    opts_6 = [
        "enemyeffect_1",
        "enemyeffect_2",
        "enemyeffect_3_2",
        "enemyeffect_3_2_e",
        "enemyeffect_3_3",
        "enemyeffect_3_3_e",
    ]
    pfc._consume_events(
        [
            PacketEvent(
                seq=3,
                ts=11.0,
                kind="round_sync",
                payload={
                    "round_num": 3,
                    "source_msg": 302,
                    "code": 2,
                    "is_decision_phase": True,
                    "is_rest_phase": False,
                    "decision_event_id": "bounty_r3",
                    "decision_options": opts_6,
                    "decision_picked": {},
                    "decision_order": [2, 4, 3, 1],
                    "decision_turn_seq": 0,
                    "decision_current_seat": 2,
                    "decision_turn_deadline_s": 1700000016,
                    "decision_phase_deadline_s": 1700000064,
                },
            )
        ]
    )
    assert pfc.state.decision_active is True
    assert pfc.state.is_my_decision_turn is False
    assert len(pfc.state.decision_available_options) == 6
    seq_after_open = pfc.state.decision_seq

    # 中途到达 s2c:306（携带 is_decision_phase=True 但无 decision_options）不得清空已激活决策池
    pfc._consume_events(
        [
            PacketEvent(
                seq=4,
                ts=11.2,
                kind="round_sync",
                payload={"round_num": 3, "source_msg": 306, "is_decision_phase": True, "is_rest_phase": False, "money": 8},
            )
        ]
    )
    assert pfc.state.decision_active is True
    assert len(pfc.state.decision_options) == 6
    assert pfc.state.decision_seq == seq_after_open

    # c2s:331 静默记录不破坏状态机；s2c:332 推进轮次并记录已选
    pfc._consume_events([PacketEvent(seq=5, ts=11.4, kind="decision_submit", payload={"opt_idx": 1, "source_msg": 331})])
    assert pfc.state.decision_active is True
    pfc._consume_events(
        [
            PacketEvent(
                seq=6,
                ts=11.5,
                kind="decision_pick",
                payload={
                    "seat": 2,
                    "opt_idx": 0,
                    "turn_seq": 1,
                    "decision_current_seat": 4,
                    "decision_completed": False,
                    "source_msg": 332,
                },
            ),
            PacketEvent(
                seq=7,
                ts=11.6,
                kind="decision_pick",
                payload={
                    "seat": 4,
                    "opt_idx": 4,
                    "turn_seq": 2,
                    "decision_current_seat": 3,
                    "decision_completed": False,
                    "source_msg": 332,
                },
            ),
        ]
    )
    assert pfc.state.is_my_decision_turn is True
    assert [idx for idx, _ in pfc.state.decision_available_options] == [1, 2, 3, 5]

    # s2c:302 code=3 清空决策池
    pfc._consume_events(
        [
            PacketEvent(
                seq=8,
                ts=12.0,
                kind="round_sync",
                payload={"round_num": 3, "source_msg": 302, "code": 3, "is_decision_phase": False, "is_rest_phase": True},
            )
        ]
    )
    assert pfc.state.decision_active is False
    assert pfc.state.decision_options == []

    # 新局 s2c:300 切为单人模式，自动同步为 solo 且同帧保留 mode_id / my_seat
    pfc._consume_events(
        [
            PacketEvent(
                seq=9,
                ts=20.0,
                kind="ban_sync",
                payload={"source_msg": 300, "mode_id": "mode_single_normal", "my_seat": 1, "map_id": "m02"},
            )
        ]
    )
    assert pfc.state.mode_id == "mode_single_normal"
    assert pfc.state.my_seat == 1
    assert pfc.state.is_coop_mode is False
    assert owner._play_mode == "solo"
    assert sum("抓包模式同步" in m and "单人模式" in m for m in logs) == 1


def test_solo_3choice_packet_fast_geometry_fallback_and_s2c_332_ack(tmp_path: Path) -> None:
    """单人 3选1 抓包直读：AlphaArk 官方 ID 排序 + OCR 未命中目标时回退正序坐标 + s2c:332 回执验真 + dry_run 零点击。"""
    import numpy as np
    from agent.alphaark_policy import AlphaArkBrain

    class _CardStubRunner:
        def __init__(self, ranked_idx: int) -> None:
            self.ranked_idx = ranked_idx
            self.card_queries: list[dict[str, Any]] = []

        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯", "折桠"], "items": ["维式重锤", "坚守盾牌"]}
            if op == "card":
                self.card_queries.append(dict(payload or {}))
                n = len((payload or {}).get("cards") or ())
                order = [self.ranked_idx] + [i for i in range(n) if i != self.ranked_idx]
                return {"ranked": [{"kind": "card", "idx": i, "logit": float(10 - r)} for r, i in enumerate(order)]}
            raise AssertionError(f"unexpected op {op}")

    class _ClickActor(_DummyActor):
        def __init__(self) -> None:
            super().__init__()
            self.clicks: list[tuple[int, int, str]] = []

        def click(self, pt: Any, label: str = "") -> None:
            self.clicks.append((int(pt.x), int(pt.y), label))

    class _FakeJob:
        succeeded = True

        def __init__(self, frame: Any) -> None:
            self._frame = frame

        def wait(self) -> "_FakeJob":
            return self

        def get(self) -> Any:
            return self._frame

    class _FakeCtrl:
        def __init__(self, frame: Any) -> None:
            self._frame = frame

        def post_screencap(self) -> _FakeJob:
            return _FakeJob(self._frame)

    frame = np.full((720, 1280, 3), 64, dtype=np.uint8)
    owner = _make_controller(tmp_path)
    runner = _CardStubRunner(ranked_idx=2)
    brain = AlphaArkBrain(data_dir=owner.data_dir, runner=runner)
    actor = _ClickActor()

    ev_open = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 4,
            "money": 9,
            "level": 3,
            "hp": 22,
            "map_id": "m01",
            "mode_id": "mode_single_normal",
            "my_seat": 1,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "bounty_solo_r4",
            "decision_options": ["enemyeffect_1", "enemyeffect_2", "enemyeffect_3_2"],
            "decision_picked": {},
            "decision_order": [1],
            "decision_turn_seq": 0,
            "decision_current_seat": 1,
            "units": [{"col": 2, "row": 1, "name": "慕斯", "elite": True, "facing": "right"}],
        },
    )
    ev_ack = PacketEvent(
        seq=2,
        ts=1.2,
        kind="decision_pick",
        payload={
            "seat": 1,
            "opt_idx": 2,
            "turn_seq": 1,
            "decision_current_seat": None,
            "decision_completed": True,
            "source_msg": 332,
        },
    )
    # dry_run 读入选项，实操开头和首次点击后均未收到回执，确认点击后才收到。
    src = _ScriptedPacketSource([[ev_open], [], [], [ev_ack]])
    pfc = PacketFastController(src, owner=owner, brain=brain, actor=actor, poll_interval_sec=0.01)

    # 模拟 OCR 未命中目标卡但扫出了确认按钮，验证单人正序几何回退 solo_reward_card_point(2, 1280, 720)
    owner.vision.locate_decision_card_by_meta = lambda *a, **kw: {  # type: ignore[method-assign]
        "matched": None,
        "all_matches": [],
        "confirm_point": (640, 620),
        "ocr_box_count": 3,
    }

    # 先验证 dry_run=True 零点击返回正确排序
    dry_res = pfc.execute_reward_decision_packet_fast(None, _FakeCtrl(frame), {"dry_run": True})
    assert dry_res["ok"] is True
    assert dry_res["dry_run"] is True
    assert dry_res["opt_idx"] == 2
    assert actor.clicks == []
    # 确认发给 AlphaArk 的状态携带真实棋盘（非空棋盘退化）
    assert len(runner.card_queries[-1]["board"]) == 1
    assert runner.card_queries[-1]["board"][0]["name"] == "慕斯"

    # 实机执行：点击 solo_reward_card_point(2, 1280, 720) -> 点击确认 -> 等待 s2c:332 回执验真
    res = pfc.execute_reward_decision_packet_fast(
        None,
        _FakeCtrl(frame),
        {"dry_run": False, "decision_click_wait_sec": 0.01, "decision_ack_timeout_sec": 0.5},
    )
    assert res["ok"] is True
    assert res["ack_confirmed"] is True
    assert res["opt_idx"] == 2
    assert res["layout"] == "solo_3"
    expected_pt = owner.vision.solo_reward_card_point(2, 1280, 720)
    assert actor.clicks[0][:2] == expected_pt
    assert actor.clicks[1][:2] == (640, 620)
    assert pfc.state.decision_active is False
    assert owner._last_reward_info is not None
    assert owner._last_reward_info["opt_idx"] == 2


def test_coop_6choice_full_flow_bridge_nonblocking_ack_and_sample_dump(tmp_path: Path) -> None:
    """联机 6选1 完整流：非本机等待 -> 队友抢 2 张 -> 轮到本机 -> AlphaArk 剩余 4 张排序 -> 首选未定位顺延次优 -> 后台并发消费 s2c:332 + 样本落盘。"""
    import numpy as np
    from agent.alphaark_policy import AlphaArkBrain
    from agent.packet_fast import BackgroundPacketBridge

    class _CoopCardRunner:
        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯"], "items": ["维式重锤"]}
            if op == "card":
                cards = list((payload or {}).get("cards") or ())
                assert len(cards) == 4  # 6 张去掉队友已抢 2 张，仅剩 4 张送入模型
                # 排序：位置 1（对应原 opt_idx=2）排第一，位置 3（对应原 opt_idx=5）排第二
                order = [1, 3, 0, 2]
                return {"ranked": [{"kind": "card", "idx": i, "logit": float(5 - r)} for r, i in enumerate(order)]}
            raise AssertionError(f"unexpected op {op}")

    class _DynamicSource(PacketSource):
        source_kind = "replay_jsonl"

        def __init__(self) -> None:
            self._q: list[PacketEvent] = []
            self._qlock = threading.Lock()
            self._seen = 0

        def push(self, *evs: PacketEvent) -> None:
            with self._qlock:
                self._q.extend(evs)

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            with self._qlock:
                if not self._q:
                    return []
                out = list(self._q)
                self._q.clear()
                self._seen += len(out)
                return out

        def is_eof(self) -> bool:
            return False

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(
                state="active_plaintext",
                source_kind=self.source_kind,
                packets_seen=self._seen,
                plaintext_events=self._seen,
            )

    class _FakeJob:
        succeeded = True

        def __init__(self, val: Any = None) -> None:
            self._val = val

        def wait(self) -> "_FakeJob":
            return self

        def get(self) -> Any:
            return self._val

    src = _DynamicSource()
    owner = _make_controller(tmp_path)
    brain = AlphaArkBrain(data_dir=owner.data_dir, runner=_CoopCardRunner())
    status_logs: list[str] = []
    bridge = BackgroundPacketBridge(
        src,
        owner=owner,
        brain=brain,
        poll_interval_sec=0.015,
        on_status=status_logs.append,
    )
    owner._packet_bridge = bridge

    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    clicks: list[tuple[int, int]] = []

    class _CoopCtrl:
        def post_screencap(self) -> _FakeJob:
            return _FakeJob(frame)

        def post_click(self, x: int, y: int) -> _FakeJob:
            clicks.append((int(x), int(y)))
            # 第二次点击（确认键）后由后台线程异步注入 s2c:332 回执，验证不锁死后台 _poll_loop
            if len(clicks) == 2:
                def _emit_ack() -> None:
                    time.sleep(0.05)
                    src.push(
                        PacketEvent(
                            seq=10,
                            ts=20.0,
                            kind="decision_pick",
                            payload={
                                "seat": 3,
                                "opt_idx": 5,
                                "turn_seq": 3,
                                "decision_current_seat": 1,
                                "decision_completed": False,
                                "source_msg": 332,
                            },
                        )
                    )

                threading.Thread(target=_emit_ack, daemon=True).start()
            return _FakeJob(True)

    # 阻断 OCR 穿透断言
    ocr_spies: list[str] = []
    owner.vision.read_state = lambda *a, **kw: ocr_spies.append("read_state")  # type: ignore[method-assign]
    owner.vision.read_reward_decision_screen = lambda *a, **kw: ocr_spies.append("read_reward")  # type: ignore[method-assign]

    # 首选 opt_idx=2 极端未定位，仅次优 opt_idx=5 在画面命中 -> 自动顺延次优可定位卡
    def _fake_locate(_ctx: Any, _img: Any, target_cards: list[dict[str, Any]], *, coop_mode: bool = False) -> dict[str, Any]:
        assert coop_mode is True
        if clicks:
            # 选中后只复查这一张卡，确认键的位置以新帧为准。
            assert [c["opt_idx"] for c in target_cards] == [5]
            return {"confirm_point": (640, 640), "ocr_box_count": 9}
        assert [c["opt_idx"] for c in target_cards] == [2, 5, 1, 3]
        hit5 = {
            "opt_idx": 5,
            "name": target_cards[1]["name"],
            "tap_point": (820, 410),
            "confidence": 0.96,
            "match_mode": "exact",
            "rank_index": 1,
        }
        return {"matched": hit5, "all_matches": [hit5], "confirm_point": (310, 338), "ocr_box_count": 8}

    owner.vision.locate_decision_card_by_meta = _fake_locate  # type: ignore[method-assign]

    bridge.start()
    try:
        opts_6 = [
            "enemyeffect_1",
            "enemyeffect_2",
            "enemyeffect_3_2",
            "enemyeffect_3_2_e",
            "enemyeffect_3_3",
            "enemyeffect_3_3_e",
        ]
        src.push(
            PacketEvent(
                seq=1,
                ts=1.0,
                kind="round_sync",
                payload={
                    "round_num": 5,
                    "money": 10,
                    "level": 3,
                    "hp": 25,
                    "map_id": "m01",
                    "mode_id": "mode_multi_abyss",
                    "my_seat": 3,
                    "is_decision_phase": True,
                    "is_rest_phase": False,
                    "decision_event_id": "bounty_coop_r5",
                    "decision_options": opts_6,
                    "decision_picked": {},
                    "decision_order": [2, 4, 3, 1],
                    "decision_turn_seq": 0,
                    "decision_current_seat": 2,
                },
            )
        )
        time.sleep(0.08)

        # 非本机轮次：check_rest_phase 阻断 OCR 穿透，is_rest_turn_ready 返回 False，detect_reward_decision 返回 False
        rest_hit, rest_detail = owner.check_rest_phase(None, frame)
        assert rest_hit is False
        assert rest_detail["source"] == "packet_fast_decision_active"
        assert bridge.is_rest_turn_ready()[0] is False
        det_wait, _ = owner.detect_reward_decision(None, frame)
        assert det_wait is False
        assert ocr_spies == []

        # 队友 Seat 2 抢 opt 0，Seat 4 抢 opt 4 -> 轮到本机 Seat 3
        src.push(
            PacketEvent(
                seq=2,
                ts=2.0,
                kind="decision_pick",
                payload={"seat": 2, "opt_idx": 0, "turn_seq": 1, "decision_current_seat": 4, "source_msg": 332},
            ),
            PacketEvent(
                seq=3,
                ts=2.5,
                kind="decision_pick",
                payload={"seat": 4, "opt_idx": 4, "turn_seq": 2, "decision_current_seat": 3, "source_msg": 332},
            ),
        )
        time.sleep(0.08)

        det_ok, det_info = owner.detect_reward_decision(None, frame)
        assert det_ok is True
        assert det_info["source"] == "packet_fast"
        assert det_info["option_count"] == 4
        assert ocr_spies == []

        res = owner.execute_pick_reward(
            None,
            _CoopCtrl(),
            {"dry_run": False, "decision_click_wait_sec": 0.01, "decision_ack_timeout_sec": 1.2},
        )
        assert res["ok"] is True
        assert res["ack_confirmed"] is True
        assert res["opt_idx"] == 5
        assert res["layout"] == "coop_6"
        assert clicks == [(820, 410), (640, 640)]
        assert any("联机选卡顺延" in m for m in status_logs)
        assert owner._last_reward_info is not None and owner._last_reward_info["opt_idx"] == 5

        # 核验联机 6选1 调试样本落盘（含 frame.png + decision_meta.json），且不重复保存
        sample_root = tmp_path / "debug" / "coop_decision_samples"
        sample_dirs = [p for p in sample_root.iterdir() if p.is_dir()]
        assert len(sample_dirs) == 1
        assert (sample_dirs[0] / "frame.png").is_file()
        meta_json = json.loads((sample_dirs[0] / "decision_meta.json").read_text(encoding="utf-8"))
        assert meta_json["decision_event_id"] == "bounty_coop_r5"
        assert len(meta_json["decision_options"]) == 6
    finally:
        bridge.close()


def test_solo_reward_uses_force_switch_at_inference_failure(tmp_path: Path) -> None:
    from agent.alphaark_runtime import AlphaArkError

    owner = _make_controller(tmp_path / "solo_force")
    owner._write_manual_control({**owner.read_manual_control(), "force_continue": False})

    class SlowBrain:
        is_alphaark = True

        def rank_reward_cards_from_proto(self, *args, **kwargs):
            # The operator enabled forced continuation while waiting for the model.
            owner._write_manual_control({**owner.read_manual_control(), "force_continue": True})
            raise AlphaArkError("unsupported decision")

    ev = PacketEvent(seq=1, ts=1.0, kind="round_sync", payload={
        "round_num": 6, "map_id": "m01", "mode_id": "mode_single_normal", "my_seat": 1,
        "is_decision_phase": True, "is_rest_phase": False, "decision_event_id": "skill_change_1",
        "decision_options": ["aceffect_band_7", "band_bonus", "aceffect_band_13"],
        "decision_picked": {}, "decision_order": [1], "decision_current_seat": 1,
    })
    pf = PacketFastController(_ScriptedPacketSource([[ev]]), owner=owner, brain=SlowBrain())
    res = pf.execute_reward_decision_packet_fast(None, None, {"dry_run": True})
    assert owner.read_manual_control()["force_continue"] is True
    assert res["ok"] and res["fallback_used"] and not res.get("paused")
    assert pf.trace.actions_executed == 0 and not owner.read_manual_control()["paused"]


def test_skill_change_solo_pause_vs_coop_antitimeout_fallback(tmp_path: Path) -> None:
    """单人 SKILL_CHANGE 严守安全暂停 vs 联机 SKILL_CHANGE 16 秒防超时自动走策略偏好兜底；并验证纯 OCR 路径一致策略。"""
    import numpy as np
    from agent.alphaark_policy import AlphaArkBrain
    from agent.vision import RewardDecisionReading, RewardOptionReading

    class _MinRunner:
        def request(self, op: str, payload: Any = None) -> dict[str, Any]:
            if op == "status":
                return {"ok": True, "engine": "stub"}
            if op == "catalog":
                return {"operators": ["慕斯"], "items": ["维式重锤"]}
            raise AssertionError(f"SKILL_CHANGE 不应透传 op={op}")

    class _ClickActor(_DummyActor):
        def __init__(self) -> None:
            super().__init__()
            self.clicks: list[tuple[int, int, str]] = []

        def click(self, pt: Any, label: str = "") -> None:
            self.clicks.append((int(pt.x), int(pt.y), label))

    class _FakeJob:
        succeeded = True

        def __init__(self, val: Any) -> None:
            self._val = val

        def wait(self) -> "_FakeJob":
            return self

        def get(self) -> Any:
            return self._val

    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)

    class _FrameCtrl:
        def post_screencap(self) -> _FakeJob:
            return _FakeJob(frame)

        def post_click(self, x: int, y: int) -> _FakeJob:
            return _FakeJob(True)

    # 1) 单人 SKILL_CHANGE + force_continue=False -> 严守安全暂停，零点击
    owner_solo = _make_controller(tmp_path / "solo")
    owner_solo._write_manual_control({**owner_solo.read_manual_control(), "force_continue": False})
    brain_solo = AlphaArkBrain(data_dir=owner_solo.data_dir, runner=_MinRunner())
    actor_solo = _ClickActor()
    ev_skill_solo = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 6,
            "map_id": "m01",
            "mode_id": "mode_single_normal",
            "my_seat": 1,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "skill_change_1",
            "decision_options": ["aceffect_band_7", "band_bonus", "aceffect_band_13"],
            "decision_picked": {},
            "decision_order": [1],
            "decision_turn_seq": 0,
            "decision_current_seat": 1,
        },
    )
    pfc_solo = PacketFastController(_ScriptedPacketSource([[ev_skill_solo]]), owner=owner_solo, brain=brain_solo, actor=actor_solo)
    res_solo = pfc_solo.execute_reward_decision_packet_fast(None, _FrameCtrl(), {"dry_run": False})
    assert res_solo["picked"] is None
    assert res_solo["paused"] is True
    assert res_solo["reason"] == "unsupported_decision_paused"
    assert actor_solo.clicks == []
    assert owner_solo.read_manual_control()["paused"] is True

    # 2) 联机 SKILL_CHANGE + force_continue=False -> 16 秒防超时豁免兜底（命中 ALPHAARK_DEFAULT_BANDS 优先 band_bonus）
    owner_coop = _make_controller(tmp_path / "coop")
    owner_coop._write_manual_control({**owner_coop.read_manual_control(), "force_continue": False})
    brain_coop = AlphaArkBrain(data_dir=owner_coop.data_dir, runner=_MinRunner())
    actor_coop = _ClickActor()
    coop_logs: list[str] = []
    ev_skill_coop = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 6,
            "map_id": "m01",
            "mode_id": "mode_multi_abyss",
            "my_seat": 2,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "skill_change_1",
            "decision_options": ["aceffect_band_7", "band_bonus", "aceffect_band_13"],
            "decision_picked": {},
            "decision_order": [2, 1, 3, 4],
            "decision_turn_seq": 0,
            "decision_current_seat": 2,
        },
    )
    ev_skill_ack = PacketEvent(
        seq=2,
        ts=1.3,
        kind="decision_pick",
        payload={"seat": 2, "opt_idx": 1, "turn_seq": 1, "decision_current_seat": 1, "source_msg": 332},
    )
    owner_coop.vision.locate_decision_card_by_meta = lambda _c, _i, tcards, coop_mode=False: {  # type: ignore[method-assign]
        "matched": {
            "opt_idx": tcards[0]["opt_idx"],
            "name": tcards[0]["name"],
            "tap_point": (640, 360),
            "confidence": 0.95,
            "match_mode": "exact",
            "rank_index": 0,
        },
        "all_matches": [],
        "confirm_point": (640, 620),
        "ocr_box_count": 4,
    }
    pfc_coop = PacketFastController(
        _ScriptedPacketSource([[ev_skill_coop], [ev_skill_ack]]),
        owner=owner_coop,
        brain=brain_coop,
        actor=actor_coop,
        poll_interval_sec=0.01,
        on_status=coop_logs.append,
    )
    res_coop = pfc_coop.execute_reward_decision_packet_fast(
        None,
        _FrameCtrl(),
        {"dry_run": False, "decision_click_wait_sec": 0.01, "decision_ack_timeout_sec": 0.5},
    )
    assert res_coop["ok"] is True
    assert res_coop["fallback_used"] is True
    assert res_coop["opt_idx"] == 1  # band_bonus 排在 ALPHAARK_DEFAULT_BANDS 首位
    assert any("联机防超时兜底" in m for m in coop_logs)
    assert owner_coop.read_manual_control()["paused"] is False
    assert actor_coop.clicks[0][:2] == (640, 360)

    # 3) 纯 OCR 联机路径（无 bridge）：遇到 AlphaArkUnsupportedEntryError 时联机自动兜底而非暂停
    owner_ocr = _make_controller(tmp_path / "ocr_coop")
    owner_ocr._write_manual_control({**owner_ocr.read_manual_control(), "force_continue": False})
    owner_ocr.set_play_mode("coop")
    owner_ocr._get_brain = lambda *a, **kw: brain_coop  # type: ignore[method-assign]
    first_read = RewardDecisionReading(
        kind="tactic",
        title="更换指令",
        layout="coop_2x3",
        options=[
            RewardOptionReading(col_idx=0, label="未知新指令卡", raw_text="未知新指令卡", tap_point=(400, 350), score=1.0),
        ],
        confirm_point=(640, 620),
        confirm_lit=True,
    )
    reads = [first_read, first_read, None]
    owner_ocr.vision.read_reward_decision_screen = lambda *a, **kw: reads.pop(0) if reads else None  # type: ignore[method-assign]
    ocr_res = owner_ocr.execute_pick_reward(None, _FrameCtrl(), {"model_path": "alphaark_stable", "play_mode": "coop"})
    assert ocr_res.get("picked") == "未知新指令卡"
    assert owner_ocr.read_manual_control()["paused"] is False


def test_coop_zero_hit_snatch_retry_non_alphaark_and_auto_loop_decision(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """校验联机全屏 0 命中告警、超时队友抢卡补选、非 AlphaArk 启发式选奖、纯 OCR 联机节流日志以及 run_auto_loop 决策触发。"""
    import numpy as np
    from agent.vision import RewardDecisionReading

    class _ClickActor(_DummyActor):
        def __init__(self) -> None:
            super().__init__()
            self.clicks: list[tuple[int, int, str]] = []

        def click(self, pt: Any, label: str = "") -> None:
            self.clicks.append((int(pt.x), int(pt.y), label))

    class _FakeJob:
        succeeded = True

        def __init__(self, val: Any) -> None:
            self._val = val

        def wait(self) -> "_FakeJob":
            return self

        def get(self) -> Any:
            return self._val

    frame = np.full((720, 1280, 3), 70, dtype=np.uint8)

    class _FrameCtrl:
        def post_screencap(self) -> _FakeJob:
            return _FakeJob(frame)

    # 1) 联机全屏 0 命中：清晰告警且不盲点
    owner = _make_controller(tmp_path)
    zero_logs: list[str] = []
    actor_z = _ClickActor()
    ev_z = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 5,
            "mode_id": "mode_multi_abyss",
            "my_seat": 1,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "bounty_zero",
            "decision_options": ["enemyeffect_1", "enemyeffect_2", "enemyeffect_3_2"],
            "decision_picked": {},
            "decision_order": [1, 2, 3, 4],
            "decision_turn_seq": 0,
            "decision_current_seat": 1,
        },
    )
    owner.vision.locate_decision_card_by_meta = lambda *a, **kw: {  # type: ignore[method-assign]
        "matched": None,
        "all_matches": [],
        "confirm_point": None,
        "ocr_box_count": 0,
    }
    pfc_z = PacketFastController(_ScriptedPacketSource([[ev_z]]), owner=owner, actor=actor_z, on_status=zero_logs.append)
    res_z = pfc_z.execute_reward_decision_packet_fast(None, _FrameCtrl(), {"dry_run": False})
    assert res_z["ok"] is False and res_z["reason"] == "coop_locate_zero_hits"
    assert actor_z.clicks == []
    assert any("全屏 0 命中" in m for m in zero_logs)

    # 2) 非 AlphaArk 大脑（规则/ONNX）启发式选奖 + 首次未回执且目标被抢后补选下一顺位 + s2c:332 验真
    owner2 = _make_controller(tmp_path / "snatch")
    rule_brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner2.data_dir)
    actor_s = _ClickActor()
    ev_s1 = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 6,
            "mode_id": "mode_multi_abyss",
            "my_seat": 2,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "item_coop_r6",
            "decision_options": ["chess_item_1_01_e_a", "chess_item_1_02_e_a"],
            "decision_picked": {},
            "decision_order": [2, 3],
            "decision_turn_seq": 0,
            "decision_current_seat": 2,
        },
    )
    # 模拟首轮点击后超时前收到队友抢走 opt 0（仍保留轮到 Seat 2），补选 opt 1 后收到本机回执
    ev_snatch = PacketEvent(
        seq=2,
        ts=1.2,
        kind="decision_pick",
        payload={"seat": 3, "opt_idx": 0, "turn_seq": 0, "decision_current_seat": 2, "decision_completed": False, "source_msg": 332},
    )
    ev_my_ack = PacketEvent(
        seq=3,
        ts=1.5,
        kind="decision_pick",
        payload={"seat": 2, "opt_idx": 1, "turn_seq": 2, "decision_current_seat": None, "decision_completed": True, "source_msg": 332},
    )
    owner2.vision.locate_decision_card_by_meta = lambda _c, _i, tcards, coop_mode=False: {  # type: ignore[method-assign]
        "matched": {
            "opt_idx": tcards[0]["opt_idx"],
            "name": tcards[0]["name"],
            "tap_point": (300 + tcards[0]["opt_idx"] * 300, 380),
            "confidence": 0.95,
            "match_mode": "exact",
            "rank_index": 0,
        },
        "all_matches": [],
        "confirm_point": (640, 620),
        "ocr_box_count": 4,
    }

    class _ClickTriggeredSource(PacketSource):
        source_kind = "replay_jsonl"

        def __init__(self) -> None:
            self._queue: list[PacketEvent] = [ev_s1]
            self._seen = 0

        def push(self, ev: PacketEvent) -> None:
            self._queue.append(ev)

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._queue:
                return []
            out = list(self._queue)
            self._queue.clear()
            self._seen += len(out)
            return out

        def is_eof(self) -> bool:
            return False

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="active_plaintext", source_kind=self.source_kind, packets_seen=self._seen, plaintext_events=self._seen)

    snatch_src = _ClickTriggeredSource()

    class _SnatchClickActor(_ClickActor):
        def click(self, pt: Any, label: str = "") -> None:
            super().click(pt, label)
            # 第 2 次点击（首次确认）后队友抢走 opt 0；第 4 次点击（补选 opt 1 后确认）收到本机回执
            if len(self.clicks) == 2:
                snatch_src.push(ev_snatch)
            elif len(self.clicks) == 4:
                snatch_src.push(ev_my_ack)

    actor_s = _SnatchClickActor()
    pfc_s = PacketFastController(snatch_src, owner=owner2, brain=rule_brain, actor=actor_s, poll_interval_sec=0.01)
    res_s = pfc_s.execute_reward_decision_packet_fast(
        None,
        _FrameCtrl(),
        {"dry_run": False, "decision_click_wait_sec": 0.01, "decision_ack_timeout_sec": 0.05},
    )
    assert res_s["ok"] is True
    assert res_s["opt_idx"] == 1
    assert any(c[:2] == (600, 380) for c in actor_s.clicks)

    # 3) 纯 OCR 联机 detect_reward_decision 不再静默吞日志（输出 layout 与 skipped_reasons）
    owner_ocr = _make_controller(tmp_path / "ocr_log")
    owner_ocr.set_play_mode("coop")
    owner_ocr._last_reward_wait_log_ts = 0.0
    owner_ocr.vision.read_reward_decision_screen = lambda *a, **kw: RewardDecisionReading(  # type: ignore[method-assign]
        kind="bounty",
        title="悬赏决策",
        layout="coop_misaligned",
        options=[],
        skipped_reasons=["cluster_gt_6"],
    )
    hit_ocr, _ = owner_ocr.detect_reward_decision(None, frame)
    assert hit_ocr is False
    out_txt = capsys.readouterr().out
    assert "coop_misaligned" in out_txt and "cluster_gt_6" in out_txt

    # 4) run_auto_loop 在 decision_active 期间排除休整执行并直接触发抓包选奖
    ev_loop_dec = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 3,
            "mode_id": "mode_single_normal",
            "my_seat": 1,
            "is_decision_phase": True,
            "is_rest_phase": False,
            "decision_event_id": "bounty_loop",
            "decision_options": ["enemyeffect_1", "enemyeffect_2", "enemyeffect_3_2"],
            "decision_picked": {},
            "decision_order": [1],
            "decision_turn_seq": 0,
            "decision_current_seat": 1,
        },
    )
    ev_loop_ack = PacketEvent(
        seq=2,
        ts=1.1,
        kind="decision_pick",
        payload={"seat": 1, "opt_idx": 0, "turn_seq": 1, "decision_completed": True, "source_msg": 332},
    )
    actor_loop = _ClickActor()
    pfc_loop = PacketFastController(
        _ScriptedPacketSource([[ev_loop_dec], [], [], [ev_loop_ack]]),
        owner=owner2,
        brain=rule_brain,
        actor=actor_loop,
        poll_interval_sec=0.01,
    )
    loop_res = pfc_loop.run_auto_loop(
        {"dry_run": False, "decision_click_wait_sec": 0.01, "decision_ack_timeout_sec": 0.3, "battle_wait_timeout_sec": 0.05},
        max_rounds=1,
    )
    assert loop_res["ok"] is True
    assert loop_res["turns"] == []  # 决策态未误入休整回合执行
    assert len(actor_loop.clicks) >= 2  # 已直接完成选奖点击


def test_passive_safety_audit_and_no_ascii_tilde_redline() -> None:
    audit = audit_passive_capture_safety()
    assert audit["safe"] is True, f"安全审计失败: {audit['violations']}"
    assert audit["violations"] == []

    maa_root = Path(__file__).resolve().parent.parent
    bad_byte = chr(126)
    for rel in ("agent/packet_capture.py", "agent/packet_fast.py", "tests/test_packet_fast.py"):
        text = (maa_root / rel).read_text(encoding="utf-8")
        assert bad_byte not in text, f"{rel} 存在禁止的裸 ASCII 波浪号"


@pytest.mark.parametrize("stage", ["click", "dismiss_detail_safe", "ensure_shop_closed"])
@pytest.mark.parametrize("manual", [True, False])
def test_packet_overlay_recovery_propagates_interrupted_touch(stage, manual):
    from unittest.mock import Mock
    from agent.actions import AutoInputStopped, InputChannelError
    from agent.vision import LiveScreenState

    actor = Mock()
    exc = AutoInputStopped if manual else InputChannelError
    getattr(actor, stage).side_effect = exc("中止触控")
    pf = PacketFastController(source=Mock(), owner=None, actor=actor)
    pf._last_probe_cancel_btn = (581, 229) if stage == "click" else None
    pf._probe_live_frame_ui = Mock(return_value=(True, True))
    pf._probe_live_shop_expanded = Mock(return_value=True)
    st = LiveScreenState(width=1280, height=720, shop_expanded=True)
    with pytest.raises(exc, match="中止触控"):
        if stage == "ensure_shop_closed":
            pf._ensure_live_shop_closed_if_needed(st)
        else:
            pf._dismiss_live_detail_if_open(st)
    assert st.shop_expanded and len(actor.method_calls) == 1


def test_packet_match_state_carries_wave_enemies_and_clears_on_round_change() -> None:
    ms = PacketMatchState()
    ms.apply_event(
        PacketEvent(
            seq=1,
            ts=1.0,
            kind="round_sync",
            payload={
                "round_num": 3,
                "is_rest_phase": True,
                "wave_enemy_key": "enemy_1005_yokai",
                "wave_enemies": [
                    {"id": "enemy_1007_slime", "count": 2, "name": "源石虫"},
                    {"id": "enemy_1005_yokai", "count": 3, "name": "妖怪"},
                ],
            },
        )
    )
    assert ms.wave_enemy_key == "enemy_1005_yokai"
    assert ms.wave_enemies == [
        {"id": "enemy_1007_slime", "count": 2, "name": "源石虫"},
        {"id": "enemy_1005_yokai", "count": 3, "name": "妖怪"},
    ]
    st = ms.to_live_screen_state()
    assert st.wave_enemy_key == "enemy_1005_yokai"
    assert st.wave_enemies == ms.wave_enemies

    # 同回合缺失字段不清空，避免增量帧把真实波次误删。
    ms.apply_event(
        PacketEvent(
            seq=2,
            ts=1.5,
            kind="round_sync",
            payload={"round_num": 3, "is_rest_phase": True, "hp": 24},
        )
    )
    assert ms.wave_enemies == ms.to_live_screen_state().wave_enemies
    assert len(ms.wave_enemies) == 2

    # 进入下一回合时必须清掉上一回合的波次，防止拿旧敌人配置预测新回合。
    ms.apply_event(
        PacketEvent(
            seq=3,
            ts=2.0,
            kind="round_sync",
            payload={"round_num": 4, "is_rest_phase": True, "hp": 24},
        )
    )
    assert ms.wave_enemy_key is None
    assert ms.wave_enemies == []


def test_packet_fast_projection_freezes_prediction_and_records_calibration(tmp_path: Path) -> None:
    from agent.battle_advisor import BattleAdvisor
    from agent.battle_calibration import BattleCalibrationLedger, load_records

    owner = _make_controller(tmp_path)
    brain = OnnxStrongholdBrain(brain_mode="rule", model_path=None, data_dir=owner.data_dir)
    advisor = BattleAdvisor()
    pfc = PacketFastController(
        _ScriptedPacketSource([]), owner=owner, brain=brain, actor=_DummyActor(), advisor=advisor
    )
    ledger_path = tmp_path / "calibration.jsonl"
    pfc._calibration_ledger = BattleCalibrationLedger(ledger_path, session_id="packet-test")

    ev_rest = PacketEvent(
        seq=1,
        ts=1.0,
        kind="round_sync",
        payload={
            "round_num": 1,
            "money": 4,
            "level": 1,
            "hp": 30,
            "map_id": "m01",
            "is_rest_phase": True,
            "units": [{"col": 3, "row": 1, "name": "折光", "elite": False, "facing": "right"}],
        },
    )
    pfc._consume_events([ev_rest])
    pfc.project_to_controller(phase="准备", save_snapshot=False, refresh_advisor=True)
    assert pfc.last_prediction is not None

    pfc._consume_events([PacketEvent(seq=2, ts=2.0, kind="battle_start", payload={"round_num": 1})])
    pfc.project_to_controller(phase="开战", save_snapshot=False, refresh_advisor=False)

    pfc._consume_events(
        [
            PacketEvent(
                seq=3,
                ts=3.0,
                kind="battle_result",
                payload={"round_num": 1, "leaks": 1, "kills": 9, "hp_loss": 1, "hp": 29, "source_msg": 311},
            )
        ]
    )
    pfc.project_to_controller(phase="结算", save_snapshot=False, refresh_advisor=False)

    rows = load_records(ledger_path)
    assert len(rows) == 1
    assert rows[0]["session_id"] == "packet-test"
    assert rows[0]["prediction_context"]["perception_mode"] == "packet_fast"
    assert rows[0]["prediction"]["expected_leaks"] is not None
    assert rows[0]["actual"]["leaks"] == 1 and rows[0]["actual"]["cleared"] is False


def test_packet_fast_calibrates_delayed_hp_inside_a_single_event_batch(tmp_path: Path) -> None:
    from agent.battle_calibration import BattleCalibrationLedger, calibration_state_digest, load_records

    pfc = PacketFastController(_ScriptedPacketSource([]), owner=_make_controller(tmp_path), actor=_DummyActor())
    path = tmp_path / "out.jsonl"
    ledger = pfc._calibration_ledger = BattleCalibrationLedger(path)
    def ev(n, kind, **fields):
        return PacketEvent(seq=n, ts=float(n), kind=kind, payload={"round_num": 9, **fields})
    pfc._consume_events([ev(398, "round_sync", hp=17, map_id="m04", level=5, is_rest_phase=True)])
    assert ledger.observe_prediction(
        match_epoch=pfc.state.match_epoch, round_num=9, state_digest=calibration_state_digest(pfc.state),
        prediction={"expected_hp_loss": 0.0}, meta={"hp": 17},
    )
    pfc._consume_events([
        ev(399, "battle_start"),
        ev(400, "battle_result", hp=17, leaks=6, kills=19, hp_loss=0, source_msg=311),
        ev(401, "round_sync", hp=17, source_msg=310, is_rest_phase=False),
        ev(402, "round_sync", hp=11, source_msg=310, is_rest_phase=False),
        ev(403, "round_sync", round_num=10, hp=11, source_msg=302),
    ])
    rows = load_records(path)
    assert len(rows) == 1 and rows[0]["actual"]["hp_loss"] == 6
    assert rows[0]["actual"]["hp_after"] == 11 and pfc.state.round_num == 10
