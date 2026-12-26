"""卫戍协议真实二进制协议解码器（stronghold_proto.py）全链路回归测试。"""

from __future__ import annotations

from pathlib import Path
import socket
import struct
from typing import Any

import pytest

from agent.packet_capture import (
    PacketEvent,
    StrongholdCatalogMapper,
    audit_passive_capture_safety,
)
from agent.packet_fast import PacketMatchState
from agent.stronghold_proto import (
    DEFAULT_BATTLE_PORTS,
    DEFAULT_CAPTURE_PORTS_SPEC,
    DEFAULT_ROOM_PORTS,
    LINKTYPE_ETHERNET,
    LINKTYPE_IPV4,
    LINKTYPE_LINUX_SLL,
    LINKTYPE_LINUX_SLL2,
    LINKTYPE_NULL,
    LINKTYPE_PPP,
    LINKTYPE_RAW,
    LINKTYPE_RAW_ALT,
    PROTO_FACING_MAP,
    LocalProxyFlowRouter,
    PcapngTailReader,
    ProtoFrame,
    StrongholdBinaryDecoder,
    StrongholdChessCatalog,
    StrongholdFlowTracker,
    TcpSegment,
    extract_tcp_segment,
    format_ports_spec,
    is_loopback_ip,
    parse_ports_spec,
    proto_dir_to_facing,
    proto_xy_to_col_row,
)


# ── 二进制帧与 pcap / pcapng 构造辅助 ─────────────────────────────────────────

def _pack_u16_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("!H", len(raw)) + raw


def _wrap_frame(msg: int, payload: bytes) -> bytes:
    return struct.pack("!II", len(payload), msg) + payload


def _build_shop(offers: list[tuple[int, int, int, int]]) -> bytes:
    out = bytearray([len(offers)])
    for idx, price, chess, flag in offers:
        out.extend(struct.pack("!BBHB", idx, price, chess, flag))
    return bytes(out)


def _build_counted_roster(
    chars: list[tuple[int, int, list[int]]],
    items: list[tuple[int, int]],
) -> bytes:
    out = bytearray(struct.pack("!H", len(chars)))
    for eid, chess, equips in chars:
        out.extend(struct.pack("!IH", eid, len(equips)))
        for eq_eid in equips:
            out.extend(struct.pack("!I", eq_eid))
        out.extend(struct.pack("!HHB", chess, 0, 1))
    out.extend(struct.pack("!H", len(items)))
    for eid, chess in items:
        out.extend(struct.pack("!IH", eid, chess))
    return bytes(out)


def _build_units_block(units: list[tuple[int, int, int, int, int]]) -> bytes:
    out = bytearray(struct.pack("!HH", 0, len(units)))
    for e, x, y, d, f in units:
        out.extend(struct.pack("!IhhBB", e, x, y, d, f))
    return bytes(out)


def _build_bond_table(
    identifiers: frozenset[int],
    overrides: dict[int, tuple[bool, int, int]] | None = None,
) -> bytes:
    ov = overrides or {}
    ordered = sorted(identifiers)
    out = bytearray(struct.pack("!H", len(ordered)))
    for ident in ordered:
        active, stack, char_cnt = ov.get(ident, (False, 0, 0))
        out.extend(struct.pack("!BHBBBBB", 1 if active else 0, stack, 0, 0, ident, char_cnt, 0)[:7])
    return bytes(out)


def _build_bond_row(active: bool, stack: int, ident: int, char_cnt: int) -> bytes:
    return struct.pack("!BHBBBB", 1 if active else 0, stack, 0, 0, ident, char_cnt)


def _build_full_bond_table(
    identifiers: frozenset[int],
    overrides: dict[int, tuple[bool, int, int]] | None = None,
) -> bytes:
    ov = overrides or {}
    ordered = sorted(identifiers)
    parts = [struct.pack("!H", len(ordered))]
    for ident in ordered:
        active, stack, char_cnt = ov.get(ident, (False, 0, 0))
        parts.append(_build_bond_row(active, stack, ident, char_cnt))
    return b"".join(parts)


def _build_command_blob(cmd_id: str, cost: int = 2, used: int = 1, limit: int = 2) -> bytes:
    return _pack_u16_str(cmd_id) + bytes([1, cost, used, limit, 0, 0, 0, 0, 1, 0, 0, 0, 1])


def _build_306_payload(
    *,
    seat: int,
    hp: int,
    round_num: int,
    level: int,
    gold: int,
    price: int,
    offers: list[tuple[int, int, int, int]],
    chars: list[tuple[int, int, list[int]]],
    items: list[tuple[int, int]],
    units: list[tuple[int, int, int, int, int]],
    bond_ids: frozenset[int],
    bond_overrides: dict[int, tuple[bool, int, int]] | None = None,
    cmd_id: str | None = None,
) -> bytes:
    hdr = bytes([seat, 0, hp, round_num, level, gold, price, 1, 0, 0, 0, 0])
    body = (
        hdr
        + _build_shop(offers)
        + b"\x00"
        + _build_counted_roster(chars, items)
        + _build_units_block(units)
        + _build_full_bond_table(bond_ids, bond_overrides)
        + b"\x00\x00\x08\x00\x00"
    )
    if cmd_id:
        body += _build_command_blob(cmd_id)
    return body


def _build_354_payload(
    *,
    ack_seq: int,
    seat: int,
    hp: int,
    round_num: int,
    level: int,
    gold: int,
    price: int,
    offers: list[tuple[int, int, int, int]],
    chars: list[tuple[int, int, list[int]]],
    items: list[tuple[int, int]],
    units: list[tuple[int, int, int, int, int]],
    bond_ids: frozenset[int],
    bond_overrides: dict[int, tuple[bool, int, int]] | None = None,
    cmd_id: str | None = None,
) -> bytes:
    hdr = struct.pack("!I", ack_seq) + bytes([0, 0, 0, seat, 0, hp, round_num, level, gold, price, 1, 0, 0, 0, 0])
    body = (
        hdr
        + _build_shop(offers)
        + b"\x00"
        + _build_counted_roster(chars, items)
        + _build_units_block(units)
        + _build_full_bond_table(bond_ids, bond_overrides)
        + b"\x00\x00\x08\x00\x00"
    )
    if cmd_id:
        body += _build_command_blob(cmd_id)
    return body


def _build_302_payload(
    *,
    receiver_seat: int,
    code: int,
    round_num: int,
    wave: list[tuple[str, int, int]] | None = None,
    team_segs: list[dict[str, Any]] | None = None,
    bond_ids: frozenset[int] = frozenset(),
) -> bytes:
    parts = [bytes([receiver_seat, code, round_num]) + b"\x00" * 8]
    if wave:
        for eid, idx, cnt in wave:
            parts.append(_pack_u16_str(eid) + bytes([idx, cnt, round_num, 0]))
    for seg in team_segs or []:
        seg_head = bytes(
            [
                0, 0, 0, 0,
                seg["seat"], 0,
                seg["hp"], round_num, seg["level"], seg["gold"], seg["price"],
                1, 0, 0, 0, 0,
            ]
        )
        parts.append(seg_head)
        parts.append(_build_shop(seg.get("offers", [])))
        parts.append(b"\x00")
        parts.append(_build_counted_roster(seg.get("chars", []), seg.get("items", [])))
        parts.append(_build_units_block(seg.get("units", [])))
        if bond_ids:
            parts.append(_build_full_bond_table(bond_ids, seg.get("bond_overrides")))
            parts.append(b"\x00\x00\x08\x00\x00")
        if seg.get("cmd_id"):
            parts.append(_build_command_blob(seg["cmd_id"]))
    return b"".join(parts)


def _build_bond_ban_map(mapping: dict[str, list[int]]) -> bytes:
    parts = [struct.pack("!H", len(mapping))]
    for bond_id, ids in mapping.items():
        parts.append(_pack_u16_str(bond_id))
        parts.append(struct.pack("!H", len(ids)))
        for ident in ids:
            parts.append(struct.pack("!H", ident))
    return b"".join(parts)


def _build_802_payload(
    *,
    state: int,
    mode_id: str,
    sets: list[dict[str, list[int]]],
    battle_addr: str | None = None,
) -> bytes:
    prefix = bytearray(11)
    prefix[8] = state
    parts = [bytes(prefix), _pack_u16_str(mode_id)]
    if battle_addr:
        parts.append(_pack_u16_str(battle_addr))
    if sets:
        parts.append(struct.pack("!H", len(sets)))
        for idx, bmap in enumerate(sets):
            parts.append(bytes([idx]))
            parts.append(_build_bond_ban_map(bmap))
    return b"".join(parts)


def _build_300_payload(
    *,
    mode_id: str,
    map_id: str,
    boss_id: str,
    hidden_boss_id: str,
    banned_map: dict[str, list[int]],
    diy_entries: list[tuple[int, int, str]],
    players: list[dict[str, Any]],
    embedded_302: bytes | None = None,
) -> bytes:
    parts = [
        _pack_u16_str(mode_id),
        _pack_u16_str(map_id),
        _pack_u16_str(boss_id),
        _pack_u16_str(hidden_boss_id),
        struct.pack("!IB", 0x12345678, 1),
        struct.pack("!H", len(banned_map)),
    ]
    for bid in banned_map:
        parts.append(_pack_u16_str(bid))

    for pl in players:
        uid = pl["uid"]
        seat = pl["seat"]
        band = pl["band"]
        nick = pl["nick"]
        nick_num = pl.get("nick_num", "1234")
        pool_entries: list[tuple[str, str, int]] = list(pl.get("pool", []))
        while len(pool_entries) < 10:
            i = len(pool_entries) + 1
            pool_entries.append((f"chess_char_2_{i:02d}_a", "char_499_kaitou", 0))
        parts.append(_pack_u16_str(uid))
        parts.append(struct.pack("!BH", seat, len(pool_entries)))
        for chess_key, char_id, char_type in pool_entries:
            parts.append(_pack_u16_str(chess_key))
            parts.append(_pack_u16_str(char_id))
            parts.append(_pack_u16_str(""))  # tmplId
            parts.append(_pack_u16_str(""))  # cultivateEffectId
            parts.append(_pack_u16_str(""))  # currentEquip
            parts.append(_pack_u16_str(""))  # skinId
            parts.append(struct.pack("!BBBH", char_type, 0, 0, 0))
            parts.append(b"\x00")
        parts.append(_pack_u16_str(band))
        parts.append(_pack_u16_str(nick))
        parts.append(_pack_u16_str(nick_num))
        parts.append(_pack_u16_str("ICON"))
        parts.append(_pack_u16_str("avatar_def_01"))
        parts.append(_pack_u16_str("char_103_angel"))
        parts.append(_pack_u16_str("char_103_angel#1"))
        parts.append(b"\x00" * 5)
        parts.append(_pack_u16_str("nc_default_1"))

    for tier, slot, char_id in diy_entries:
        parts.append(f"chess_char_{tier}_diy{slot}_a".encode("ascii"))
        parts.append(_pack_u16_str(char_id))

    parts.append(_build_bond_ban_map(banned_map))
    if embedded_302:
        parts.append(embedded_302)
    return b"".join(parts)


def _build_ipv4_tcp(
    src_ip: str,
    dst_ip: str,
    sport: int,
    dport: int,
    seq: int,
    payload: bytes,
    *,
    flags: int = 0x18,
) -> bytes:
    tcp_hdr = struct.pack("!HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, 1, 0x50, flags, 65535, 0, 0)
    total_len = 20 + len(tcp_hdr) + len(payload)
    ip_hdr = struct.pack(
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
    return ip_hdr + tcp_hdr + payload


def _wrap_link(ip_pkt: bytes, linktype: int, *, vlan: bool = False, pppoe: bool = False) -> bytes:
    if linktype == LINKTYPE_NULL:
        return struct.pack("<I", 2) + ip_pkt
    if linktype == LINKTYPE_ETHERNET:
        macs = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb"
        if pppoe:
            pppoe_hdr = struct.pack("!BBHHH", 0x11, 0x00, 1, len(ip_pkt) + 2, 0x0021)
            return macs + struct.pack("!H", 0x8864) + pppoe_hdr + ip_pkt
        if vlan:
            return macs + struct.pack("!HHH", 0x8100, 42, 0x0800) + ip_pkt
        return macs + struct.pack("!H", 0x0800) + ip_pkt
    if linktype == LINKTYPE_PPP:
        return b"\xff\x03\x00\x21" + ip_pkt
    if linktype in (LINKTYPE_RAW, LINKTYPE_RAW_ALT, LINKTYPE_IPV4):
        return ip_pkt
    if linktype == LINKTYPE_LINUX_SLL:
        return struct.pack("!HHH8sH", 0, 1, 6, b"\x00" * 8, 0x0800) + ip_pkt
    if linktype == LINKTYPE_LINUX_SLL2:
        return struct.pack("!HHIBBH8s", 0x0800, 0, 1, 1, 0, 6, b"\x00" * 8) + ip_pkt
    raise ValueError(f"unsupported linktype {linktype}")


def _pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b if rem == 0 else b + b"\x00" * (4 - rem)


def _pcapng_shb(endian: str = "<") -> bytes:
    body = struct.pack(f"{endian}IHHq", 0x1A2B3C4D, 1, 0, -1)
    blen = 12 + len(body)
    return struct.pack(f"{endian}II", 0x0A0D0D0A, blen) + body + struct.pack(f"{endian}I", blen)


def _pcapng_idb(linktype: int, *, tsresol: int | None = None, endian: str = "<") -> bytes:
    body = bytearray(struct.pack(f"{endian}HHI", linktype, 0, 65535))
    if tsresol is not None:
        body.extend(struct.pack(f"{endian}HH", 9, 1))
        body.extend(bytes([tsresol, 0, 0, 0]))
        body.extend(struct.pack(f"{endian}HH", 0, 0))
    blen = 12 + len(body)
    return struct.pack(f"{endian}II", 1, blen) + bytes(body) + struct.pack(f"{endian}I", blen)


def _pcapng_epb(iface: int, ts_ticks: int, frame: bytes, *, endian: str = "<") -> bytes:
    ts_hi = (ts_ticks >> 32) & 0xFFFFFFFF
    ts_lo = ts_ticks & 0xFFFFFFFF
    body = struct.pack(f"{endian}IIIII", iface, ts_hi, ts_lo, len(frame), len(frame)) + _pad4(frame)
    blen = 12 + len(body)
    return struct.pack(f"{endian}II", 6, blen) + body + struct.pack(f"{endian}I", blen)


def _pcapng_spb(frame: bytes, *, endian: str = "<") -> bytes:
    body = struct.pack(f"{endian}I", len(frame)) + _pad4(frame)
    blen = 12 + len(body)
    return struct.pack(f"{endian}II", 3, blen) + body + struct.pack(f"{endian}I", blen)


def _build_pcap_file(linktype: int, records: list[tuple[float, bytes]], *, nano: bool = False, endian: str = "<") -> bytes:
    magic = 0xA1B23C4D if nano else 0xA1B2C3D4
    out = [struct.pack(f"{endian}IHHiIII", magic, 2, 4, 0, 0, 65535, linktype)]
    scale = 1_000_000_000 if nano else 1_000_000
    for ts, frame in records:
        sec = int(ts)
        sub = int(round((ts - sec) * scale))
        out.append(struct.pack(f"{endian}IIII", sec, sub, len(frame), len(frame)))
        out.append(frame)
    return b"".join(out)


# ── 测试用例 ──────────────────────────────────────────────────────────────────

def test_constants_ports_coords_and_facing() -> None:
    assert DEFAULT_ROOM_PORTS == frozenset(range(6000, 6010))
    assert DEFAULT_BATTLE_PORTS == frozenset(range(6100, 6110))
    assert DEFAULT_CAPTURE_PORTS_SPEC == "6000-6009,6100-6109"
    assert parse_ports_spec(DEFAULT_CAPTURE_PORTS_SPEC) == (DEFAULT_ROOM_PORTS | DEFAULT_BATTLE_PORTS)
    assert format_ports_spec(DEFAULT_ROOM_PORTS | DEFAULT_BATTLE_PORTS) == DEFAULT_CAPTURE_PORTS_SPEC
    assert is_loopback_ip("127.0.0.1") and is_loopback_ip("127.0.1.2") and not is_loopback_ip("198.18.0.1")

    # 坐标系四顶角核验（与 garrison_maps.json 红门 [7,0]/[7,3] 蓝门 [-1,3] 对齐）
    assert proto_xy_to_col_row(5, 3) == (0, 0)
    assert proto_xy_to_col_row(5, 9) == (6, 0)
    assert proto_xy_to_col_row(2, 3) == (0, 3)
    assert proto_xy_to_col_row(2, 9) == (6, 3)
    assert proto_xy_to_col_row(4, 5) == (2, 1)
    assert proto_xy_to_col_row(0, -1) is None
    assert proto_xy_to_col_row(1, 3) is None

    # 朝向枚举核验
    assert PROTO_FACING_MAP == {0: "up", 1: "right", 2: "down", 3: "left"}
    assert proto_dir_to_facing(0) == "up"
    assert proto_dir_to_facing(1) == "right"
    assert proto_dir_to_facing(2) == "down"
    assert proto_dir_to_facing(3) == "left"


def test_catalog_loading_elite_bonds_and_diy_runtime() -> None:
    cat = StrongholdChessCatalog()
    assert len(cat.char_ids) >= 250
    assert len(cat.item_ids) >= 70
    assert len(cat.bond_identifiers) == 26
    assert cat.chess_name(0) == "折光"
    assert cat.is_elite(0) is False
    assert cat.chess_name(1) == "折光"
    assert cat.is_elite(1) is True
    assert cat.chess_tier(0) == 2
    assert cat.chess_tier(1) == 2
    assert cat.chess_bonds_for(1) == ["lethaniaShip", "preciShip"]
    assert cat.chess_name(312) == "炎国短刀"
    assert cat.is_item(312) is True
    assert cat.is_core_bond("yanShip") is True
    assert cat.is_core_bond("preciShip") is False
    assert cat.bond_name("yanShip") == "炎"
    assert cat.strategy_id_from_command("aceffect_band_7") == "band_sarkazb"
    assert cat.enemy_name("enemy_1007_slime") == "源石虫"

    diy_id = cat.key_to_identifier["chess_char_5_diy1_a"]
    assert cat.chess_name(diy_id) == "自选1"
    cat.set_diy_map({"5:1": "char_1050_chen3"})
    assert cat.chess_name(diy_id) == "赤刃明霄陈"


@pytest.mark.parametrize(
    "linktype,kwargs",
    [
        (LINKTYPE_NULL, {}),
        (LINKTYPE_ETHERNET, {}),
        (LINKTYPE_ETHERNET, {"vlan": True}),
        (LINKTYPE_ETHERNET, {"pppoe": True}),
        (LINKTYPE_PPP, {}),
        (LINKTYPE_RAW, {}),
        (LINKTYPE_RAW_ALT, {}),
        (LINKTYPE_IPV4, {}),
        (LINKTYPE_LINUX_SLL, {}),
        (LINKTYPE_LINUX_SLL2, {}),
    ],
)
def test_extract_tcp_segment_all_linktypes(linktype: int, kwargs: dict[str, Any]) -> None:
    ip_pkt = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6101, 52000, 1000, b"hello")
    raw = _wrap_link(ip_pkt, linktype, **kwargs)
    seg = extract_tcp_segment(raw, linktype, ts=1234.5)
    assert seg is not None
    assert seg.src == "203.0.113.10"
    assert seg.dst == "10.0.2.15"
    assert seg.sport == 6101
    assert seg.dport == 52000
    assert seg.seq == 1000
    assert seg.payload == b"hello"


def test_pcapng_incremental_tail_half_block_multi_iface_and_pcap(tmp_path: Path) -> None:
    ng_path = tmp_path / "live.pcapng"
    reader = PcapngTailReader(ng_path)
    assert reader.poll_tcp_segments() == []

    pkt1 = _wrap_link(_build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6101, 51000, 10, b"seg1"), LINKTYPE_ETHERNET)
    pkt2 = _wrap_link(_build_ipv4_tcp("127.0.0.1", "127.0.0.1", 7897, 51001, 20, b"seg2"), LINKTYPE_NULL)
    pkt3 = _wrap_link(_build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6001, 51002, 30, b"seg3"), LINKTYPE_ETHERNET)

    epb1 = _pcapng_epb(0, 1_700_000_000_500_000, pkt1)  # iface 0: default 1e6
    epb2 = _pcapng_epb(1, 1_700_000_001_250_000_000, pkt2)  # iface 1: 1e9 (tsresol=9)
    spb3 = _pcapng_spb(pkt3)

    # 第一次只写 SHB + 2 IDB + EPB1 + 半个 EPB2
    half_split = len(epb2) // 2
    ng_path.write_bytes(
        _pcapng_shb("<")
        + _pcapng_idb(LINKTYPE_ETHERNET)
        + _pcapng_idb(LINKTYPE_NULL, tsresol=9)
        + epb1
        + epb2[:half_split]
    )
    segs1 = reader.poll_tcp_segments()
    assert len(segs1) == 1
    assert segs1[0].payload == b"seg1"
    assert abs(segs1[0].ts - 1700000000.5) < 1e-4

    # 重复轮询无新完整块不重复输出
    assert reader.poll_tcp_segments() == []

    # 补齐 EPB2 后半段并追加 SPB3
    with ng_path.open("ab") as fp:
        fp.write(epb2[half_split:] + spb3)
    segs2 = reader.poll_tcp_segments()
    assert len(segs2) == 2
    assert segs2[0].payload == b"seg2"
    assert abs(segs2[0].ts - 1700000001.25) < 1e-4
    assert segs2[1].payload == b"seg3"

    # 离线标准 .pcap（大端 + 纳秒）
    pcap_path = tmp_path / "offline.pcap"
    pcap_path.write_bytes(_build_pcap_file(LINKTYPE_ETHERNET, [(1700000002.125, pkt1)], nano=True, endian=">"))
    p_segs = PcapngTailReader(pcap_path).poll_tcp_segments()
    assert len(p_segs) == 1
    assert p_segs[0].payload == b"seg1"
    assert abs(p_segs[0].ts - 1700000002.125) < 1e-4


def test_flow_tracker_ooo_reassembly_wraparound_and_bad_length_recovery() -> None:
    tracker = StrongholdFlowTracker()
    f1 = _wrap_frame(310, struct.pack("!H", 1) + bytes([1, 0, 0, 2, 0, 25, 2, 1, 1, 0, 0, 0, 0, 0]))
    f2 = _wrap_frame(311, bytes([3, 0, 0, 0, 0, 0, 0, 2]))
    stream = f1 + f2

    # 使用接近 2^32 回绕的起始序号，并将流拆成 3 段乱序到达 + 重复段
    base_seq = 0xFFFFFFFA
    syn = TcpSegment(ts=1.0, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=base_seq, flags=0x12, payload=b"")
    assert tracker.push(syn) == []

    isn1 = (base_seq + 1) & 0xFFFFFFFF
    p1 = stream[:10]
    p2 = stream[10:22]
    p3 = stream[22:]

    # 先发 p3，再发 p2，再发 p1，最后重传 p2
    assert tracker.push(TcpSegment(ts=1.1, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=(isn1 + 22) & 0xFFFFFFFF, flags=0x18, payload=p3)) == []
    assert tracker.push(TcpSegment(ts=1.2, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=(isn1 + 10) & 0xFFFFFFFF, flags=0x18, payload=p2)) == []
    frames = tracker.push(TcpSegment(ts=1.3, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=isn1, flags=0x18, payload=p1))
    assert [f.msg for f in frames] == [310, 311]
    assert all(f.role == "battle" and f.dir == "s2c" for f in frames)
    # 重复包不重复输出
    assert tracker.push(TcpSegment(ts=1.4, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=(isn1 + 10) & 0xFFFFFFFF, flags=0x18, payload=p2)) == []

    # 非法长度（len > 65536）自愈：清空坏缓存后，下一段合法帧立即恢复解析
    next_seq = (isn1 + len(stream)) & 0xFFFFFFFF
    bad_chunk = struct.pack("!II", 999999, 302) + b"\xde\xad\xbe\xef"
    assert tracker.push(TcpSegment(ts=2.0, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=next_seq, flags=0x18, payload=bad_chunk)) == []
    assert tracker.resets == 1

    good_after = _wrap_frame(311, bytes([4, 0, 0, 0, 0, 0, 0, 0]))
    recovered = tracker.push(TcpSegment(ts=2.1, src="203.0.113.10", dst="10.0.2.15", sport=6101, dport=54321, seq=(next_seq + len(bad_chunk)) & 0xFFFFFFFF, flags=0x18, payload=good_after))
    assert len(recovered) == 1
    assert recovered[0].msg == 311


def test_local_proxy_router_socks5_http_connect_custom_prefix_and_tls_reject() -> None:
    router = LocalProxyFlowRouter()

    # 1) SOCKS5 (含账号密码认证) -> 房间服 6001 s2c:802
    c_syn = TcpSegment(ts=10.0, src="127.0.0.1", dst="127.0.0.1", sport=40001, dport=7897, seq=100, flags=0x02, payload=b"")
    s_syn = TcpSegment(ts=10.0, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40001, seq=200, flags=0x12, payload=b"")
    router.push(c_syn)
    router.push(s_syn)

    c_socks = (
        b"\x05\x01\x02"
        + b"\x01\x04user\x04pass"
        + b"\x05\x01\x00\x01" + socket.inet_aton("203.0.113.10") + struct.pack("!H", 6001)
    )
    s_802 = _wrap_frame(802, _build_802_payload(state=5, mode_id="mode_multi", sets=[{"yanShip": [10, 11]}], battle_addr="203.0.113.10:6101"))
    s_socks = (
        b"\x05\x02"
        + b"\x01\x00"
        + b"\x05\x00\x00\x01" + socket.inet_aton("203.0.113.10") + struct.pack("!H", 6001)
        + s_802
    )
    assert router.push(TcpSegment(ts=10.1, src="127.0.0.1", dst="127.0.0.1", sport=40001, dport=7897, seq=101, flags=0x18, payload=c_socks)) == []
    room_frames = router.push(TcpSegment(ts=10.2, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40001, seq=201, flags=0x18, payload=s_socks))
    assert len(room_frames) == 1
    assert room_frames[0].role == "room"
    assert room_frames[0].dir == "s2c"
    assert room_frames[0].msg == 802
    assert router.last_classified is not None and router.last_classified["wrap_kind"] == "socks5"

    # 2) HTTP CONNECT -> 战斗服 6101 s2c:302
    router.push(TcpSegment(ts=20.0, src="127.0.0.1", dst="127.0.0.1", sport=40002, dport=7897, seq=300, flags=0x02, payload=b""))
    router.push(TcpSegment(ts=20.0, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40002, seq=400, flags=0x12, payload=b""))
    c_http = b"CONNECT 203.0.113.10:6101 HTTP/1.1\r\nHost: 203.0.113.10:6101\r\n\r\n"
    s_302 = _wrap_frame(302, _build_302_payload(receiver_seat=2, code=3, round_num=2))
    s_http = b"HTTP/1.1 200 Connection Established\r\n\r\n" + s_302
    assert router.push(TcpSegment(ts=20.1, src="127.0.0.1", dst="127.0.0.1", sport=40002, dport=7897, seq=301, flags=0x18, payload=c_http)) == []
    battle_frames = router.push(TcpSegment(ts=20.2, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40002, seq=401, flags=0x18, payload=s_http))
    assert len(battle_frames) == 1
    assert battle_frames[0].role == "battle"
    assert battle_frames[0].msg == 302
    assert router.last_classified is not None and router.last_classified["wrap_kind"] == "http-connect"

    # 3) 短私有前缀剥壳（如加速器 12 字节自定义元数据头 + 完整 s2c:302）
    router.push(TcpSegment(ts=30.0, src="127.0.0.1", dst="127.0.0.1", sport=40003, dport=1111, seq=500, flags=0x02, payload=b""))
    router.push(TcpSegment(ts=30.0, src="127.0.0.1", dst="127.0.0.1", sport=1111, dport=40003, seq=600, flags=0x12, payload=b""))
    priv_prefix = b"\xaa\xbb\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a"
    pref_frames = router.push(TcpSegment(ts=30.1, src="127.0.0.1", dst="127.0.0.1", sport=1111, dport=40003, seq=601, flags=0x18, payload=priv_prefix + s_302))
    assert len(pref_frames) == 1
    assert pref_frames[0].role == "battle"
    assert router.last_classified is not None and router.last_classified["wrap_kind"] == "custom-prefix"

    # 4) TLS ClientHello 直接静默丢弃
    tls_hello = b"\x16\x03\x01\x00\x20" + b"\x00" * 32
    assert router.push(TcpSegment(ts=40.0, src="127.0.0.1", dst="127.0.0.1", sport=40004, dport=7897, seq=700, flags=0x18, payload=tls_hello)) == []


def test_local_proxy_router_ooo_partial_overlap_and_stale_pending_cleanup() -> None:
    router = LocalProxyFlowRouter()
    # 建立回环 HTTP CONNECT -> 战斗服 6101 连接
    router.push(TcpSegment(ts=50.0, src="127.0.0.1", dst="127.0.0.1", sport=40010, dport=7897, seq=100, flags=0x02, payload=b""))
    router.push(TcpSegment(ts=50.0, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40010, seq=99, flags=0x12, payload=b""))
    router.push(
        TcpSegment(
            ts=50.1, src="127.0.0.1", dst="127.0.0.1", sport=40010, dport=7897, seq=101, flags=0x18,
            payload=b"CONNECT 203.0.113.10:6101 HTTP/1.1\r\nHost: 203.0.113.10:6101\r\n\r\n",
        )
    )
    # 服务端响应头 + s2c:302 完整流（从 seq=100 起）
    s_stream = b"HTTP/1.1 200 Connection Established\r\n\r\n" + _wrap_frame(
        302, _build_302_payload(receiver_seat=1, code=3, round_num=3)
    )
    assert len(s_stream) > 45

    # 先乱序到达：被完全覆盖的短段 [102..105] 与部分重叠的后半段 [105..end]
    assert router.push(
        TcpSegment(ts=50.2, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40010, seq=102, flags=0x18, payload=s_stream[2:5])
    ) == []
    assert router.push(
        TcpSegment(ts=50.3, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40010, seq=105, flags=0x18, payload=s_stream[5:])
    ) == []

    # 随后到达跨越重叠边界的前段 [100..110]（完全覆盖 102..105，并与 105..end 重叠 5 字节）
    frames = router.push(
        TcpSegment(ts=50.4, src="127.0.0.1", dst="127.0.0.1", sport=7897, dport=40010, seq=100, flags=0x18, payload=s_stream[:10])
    )
    assert len(frames) == 1
    assert frames[0].role == "battle" and frames[0].dir == "s2c" and frames[0].msg == 302
    # 确认 pending 队列与 pending_bytes 均被完全排空无残留
    conn = next(iter(router._conns.values()))
    assert conn.half_a.pending == {} and conn.half_a.pending_bytes == 0
    assert conn.half_b.pending == {} and conn.half_b.pending_bytes == 0


def test_full_binary_protocol_decode_coords_facing_and_packet_match_state() -> None:
    cat = StrongholdChessCatalog()
    mapper = StrongholdCatalogMapper()
    dec = StrongholdBinaryDecoder(catalog=cat, mapper=mapper)
    state = PacketMatchState()
    seq_no = 0

    def _apply_all(events: list[tuple[str, dict[str, Any], float]]) -> None:
        nonlocal seq_no
        for kind, payload, ts in events:
            seq_no += 1
            state.apply_event(PacketEvent(seq=seq_no, ts=ts, kind=kind, payload=payload))

    # 1) 赛前房间服 s2c:802（单人双候选组）
    p802 = _build_802_payload(
        state=5,
        mode_id="mode_single",
        sets=[{"yanShip": [10], "preciShip": [0]}, {"egirShip": [20]}],
        battle_addr="203.0.113.10:6101",
    )
    ev802 = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=802, data=p802, role="room"))
    assert len(ev802) == 1
    assert ev802[0][0] == "ban_sync"
    assert ev802[0][1]["banned_core"] == ["炎"]
    assert ev802[0][1]["banned_add"] == ["精准"]
    assert len(ev802[0][1]["ban_sets"]) == 2
    assert dec.battle_addr == "203.0.113.10:6101"
    _apply_all(ev802)
    assert "炎" in state.banned_core and "精准" in state.banned_add

    # 2) 开局 s2c:300（含地图/Boss/Ban池/DIY映射/玩家档案 + 重连尾部内嵌 s2c:302）
    diy_chess_id = cat.key_to_identifier["chess_char_5_diy1_a"]
    embedded_302 = _build_302_payload(
        receiver_seat=1,
        code=3,
        round_num=1,
        wave=[("enemy_1007_slime", 0, 2), ("enemy_1005_yokai", 1, 2)],
        team_segs=[
            {
                "seat": 1,
                "hp": 40,
                "level": 1,
                "gold": 6,
                "price": 5,
                "offers": [(0, 2, 0, 0), (1, 2, 312, 0), (2, 3, 2, 0)],
                "chars": [(101, 0, [])],
                "items": [],
                "units": [(101, 5, 3, 0, 0)],
                "bond_overrides": {10: (True, 12, 3)},  # 莱塔尼亚 12 层
                "cmd_id": "aceffect_band_7",
            }
        ],
        bond_ids=cat.bond_identifiers,
    )
    p300 = _build_300_payload(
        mode_id="mode_multi",
        map_id="act3autochess_m01",
        boss_id="boss_1",
        hidden_boss_id="boss_2",
        banned_map={"sargonShip": [30], "swiftShip": [31]},
        diy_entries=[(5, 1, "char_1050_chen3")],
        players=[{"uid": "12345678", "seat": 1, "band": "band_sarkazb", "nick": "Doctor", "nick_num": "0001"}],
        embedded_302=embedded_302,
    )
    ev300 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=300, data=p300, role="battle"))
    assert [k for k, _, _ in ev300] == ["ban_sync", "round_sync"]
    ban_p = ev300[0][1]
    assert ban_p["map_id"] == "m01"
    assert ban_p["banned_core"] == ["萨尔贡"]
    assert ban_p["banned_add"] == ["迅捷"]
    assert ban_p["diy_map"] == {"5:1": "char_1050_chen3"}
    assert ban_p["boss_id"] == "boss_1" and ban_p["hidden_boss_id"] == "boss_2"
    r1_p = ev300[1][1]
    assert r1_p["round_num"] == 1
    assert r1_p["wave_enemy_key"] == "enemy_1005_yokai"  # 跳过 R1 源石虫取特征怪
    assert r1_p["strategy_id"] == "band_sarkazb"
    assert r1_p["covenant_layers"] == {"莱塔尼亚": 12}
    _apply_all(ev300)
    assert state.map_id == "m01"
    assert state.strategy_id == "band_sarkazb"
    assert state.board_units[(0, 0)]["name"] == "折光"
    assert state.board_units[(0, 0)]["facing"] == "up"
    assert state.covenant_layers == {"莱塔尼亚": 12}

    # 3) c2s:303 全 15 回合出怪计划
    p303 = (
        struct.pack("!H", 3)
        + bytes([1]) + _pack_u16_str("enemy_1007_slime") + struct.pack("!bBB", 0, 2, 1)
        + bytes([1]) + _pack_u16_str("enemy_10083_hlbird") + struct.pack("!bBB", 1, 2, 1)
        + bytes([2]) + _pack_u16_str("enemy_1011_wizard") + struct.pack("!bBB", 0, 4, 2)
    )
    ev303 = dec.feed_frame(ProtoFrame(ts_ms=2500, dir="c2s", msg=303, data=p303, role="battle"))
    assert len(ev303) == 1 and ev303[0][0] == "round_sync"
    assert 1 in dec.spawn_plan and 2 in dec.spawn_plan
    assert ev303[0][1]["wave_enemy_key"] == "enemy_10083_hlbird"

    # 4) s2c:306 本机全量快照（验证四角坐标、4 种朝向、精锐、穿戴装备、召唤物、整备席、装备袋与 DIY）
    p306 = _build_306_payload(
        seat=1,
        hp=38,
        round_num=2,
        level=3,
        gold=14,
        price=11,
        offers=[(0, 2, 0, 0), (1, 1, 313, 1)],
        chars=[
            (101, 1, [201]),         # 精锐折光，穿戴 炎国短刀(201)
            (102, 2, []),            # 车尔尼
            (103, 4, []),            # 黑键
            (104, diy_chess_id, []), # DIY 赤刃明霄陈
            (105, 0, []),            # 场下整备席
        ],
        items=[
            (201, 312),  # 炎国短刀（绑定在 101 身上，不应进松散装备袋）
            (202, 313),  # 维式重锤（在装备袋 slot 1）
        ],
        units=[
            (101, 5, 3, 0, 0),   # (col=0, row=0) facing=up
            (102, 5, 9, 1, 0),   # (col=6, row=0) facing=right
            (103, 2, 3, 2, 0),   # (col=0, row=3) facing=down
            (104, 2, 9, 3, 0),   # (col=6, row=3) facing=left
            (101, 4, 5, 1, 3),   # 场上召唤物 (col=2, row=1)
            (101, 0, -2, 0, 3),  # 场下召唤物占位：协议 y=-2 -> 屏幕左起 bench slot 7 (9-2)
            (105, 0, -3, 0, 0),  # 整备席：协议 y=-3 -> 屏幕左起 bench slot 6 (9-3)
            (202, 0, -1, 0, 1),  # 装备袋：协议 y=-1 -> 屏幕左起 equip slot 3 (4-1)
        ],
        bond_ids=cat.bond_identifiers,
        bond_overrides={10: (True, 25, 4), 11: (True, 9, 2)},
        cmd_id="aceffect_band_7",
    )
    ev306 = dec.feed_frame(ProtoFrame(ts_ms=3000, dir="s2c", msg=306, data=p306, role="battle"))
    assert len(ev306) == 1 and ev306[0][0] == "round_sync"
    p_data = ev306[0][1]
    assert p_data["hp"] == 38 and p_data["money"] == 14 and p_data["level"] == 3 and p_data["upgrade_cost"] == 11
    assert p_data["frozen"] is True
    assert p_data["wave_enemy_key"] == "enemy_1011_wizard"  # 自动继承 c2s:303 R2 出怪计划
    assert len(p_data["summons"]) == 1
    assert p_data["summons"][0]["col"] == 2 and p_data["summons"][0]["row"] == 1
    _apply_all(ev306)

    assert state.board_units[(0, 0)]["name"] == "折光"
    assert state.board_units[(0, 0)]["elite"] is True
    assert state.board_units[(0, 0)]["facing"] == "up"
    assert state.board_units[(0, 0)]["equips"] == ["炎国短刀"]
    assert state.board_units[(6, 0)]["name"] == "车尔尼" and state.board_units[(6, 0)]["facing"] == "right"
    assert state.board_units[(0, 3)]["name"] == "黑键" and state.board_units[(0, 3)]["facing"] == "down"
    assert state.board_units[(6, 3)]["name"] == "赤刃明霄陈" and state.board_units[(6, 3)]["facing"] == "left"
    assert (2, 1) in state.summon_board_cells
    assert state.bench_units[7]["is_summon"] is True
    assert state.bench_units[6]["name"] == "折光" and state.bench_units[6]["is_summon"] is False
    assert list(state.equip_bag.keys()) == [3]
    assert state.equip_bag[3]["name"] == "维式重锤"
    assert state.covenant_layers == {"莱塔尼亚": 25, "精准": 9}

    # 观战队友的 s2c:306（seat=2）不得污染本机状态
    p306_mate = _build_306_payload(
        seat=2, hp=10, round_num=2, level=1, gold=1, price=5,
        offers=[(0, 2, 0, 0)], chars=[], items=[], units=[], bond_ids=cat.bond_identifiers,
    )
    assert dec.feed_frame(ProtoFrame(ts_ms=3100, dir="s2c", msg=306, data=p306_mate, role="battle")) == []
    assert state.money == 14 and state.hp == 38

    # 5) c2s:317 购买 + s2c:354 操作回执（触发 action_ack，且空商店 count=0 清空商店）
    dec.feed_frame(ProtoFrame(ts_ms=3500, dir="c2s", msg=317, data=struct.pack("!IBB", 77, 0, 0), role="battle"))
    p354 = _build_354_payload(
        ack_seq=77,
        seat=1,
        hp=38,
        round_num=2,
        level=3,
        gold=12,
        price=11,
        offers=[],  # 买空商店
        chars=[(101, 1, [201]), (105, 0, [])],
        items=[(201, 312)],
        units=[(101, 5, 3, 0, 0), (105, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
        bond_overrides={10: (True, 28, 4)},
    )
    ev354 = dec.feed_frame(ProtoFrame(ts_ms=3600, dir="s2c", msg=354, data=p354, role="battle"))
    assert len(ev354) == 1 and ev354[0][0] == "action_ack"
    assert ev354[0][1]["ack_seq"] == 77 and ev354[0][1]["action"] == "buy"
    assert ev354[0][1]["shop_cards"] == []
    _apply_all(ev354)
    assert state.money == 12
    assert state.shop_cards == {}
    assert state.covenant_layers == {"莱塔尼亚": 28}

    # 6) c2s:327 布局提交 -> board_sync + bench_sync + equip_sync
    p327 = bytes([0, 0, 2]) + struct.pack("!IhhBB", 101, 4, 6, 3, 0) + struct.pack("!IhhBB", 105, 0, -4, 0, 0)
    ev327 = dec.feed_frame(ProtoFrame(ts_ms=4000, dir="c2s", msg=327, data=p327, role="battle"))
    assert [k for k, _, _ in ev327] == ["board_sync", "bench_sync", "equip_sync"]
    _apply_all(ev327)
    assert (3, 1) in state.board_units and state.board_units[(3, 1)]["facing"] == "left"
    assert 5 in state.bench_units and state.bench_units[5]["name"] == "折光"

    # 7) s2c:328 布局回执与盟约增量 -> action_ack
    p328 = (
        struct.pack("!BH", 1, 1)
        + struct.pack("!IhhBB", 101, 3, 7, 2, 0)  # col=4, row=2, down
        + struct.pack("!H", 1)
        + _build_bond_row(True, 33, 10, 4)
    )
    ev328 = dec.feed_frame(ProtoFrame(ts_ms=4100, dir="s2c", msg=328, data=p328, role="battle"))
    assert len(ev328) == 1 and ev328[0][0] == "action_ack"
    assert ev328[0][1]["action"] == "layout"
    _apply_all(ev328)
    assert (4, 2) in state.board_units and state.board_units[(4, 2)]["facing"] == "down"
    assert state.covenant_layers["莱塔尼亚"] == 33

    # 8) s2c:310 全队状态（本机就绪 state=3, hp=38, level=3）
    p310 = (
        struct.pack("!H", 2)
        + struct.pack("!BBBBHBBBB4s", 1, 0, 0, 3, 38, 3, 2, 2, 0, b"\x00" * 4)
        + struct.pack("!BBBBHBBBB4s", 2, 0, 0, 2, 25, 2, 0, 1, 1, b"\x00" * 4)
    )
    ev310 = dec.feed_frame(ProtoFrame(ts_ms=4200, dir="s2c", msg=310, data=p310, role="battle"))
    assert len(ev310) == 1 and ev310[0][0] == "round_sync"
    _apply_all(ev310)
    assert state.is_ready is True and state.hp == 38 and state.level == 3

    # 9) s2c:302 开战（code=4）与 311 结算（支持 s2c:311 与 c2s:311）
    p302_battle = _build_302_payload(receiver_seat=1, code=4, round_num=2)
    ev_battle = dec.feed_frame(ProtoFrame(ts_ms=5000, dir="s2c", msg=302, data=p302_battle, role="battle"))
    assert any(k == "battle_start" for k, _, _ in ev_battle)
    _apply_all(ev_battle)
    assert state.is_battle is True and state.is_rest_phase is False

    # 模拟战斗扣血与 311 结算
    p310_after = struct.pack("!H", 1) + struct.pack("!BBBBHBBBB4s", 1, 0, 0, 3, 35, 4, 0, 0, 1, b"\x00" * 4)
    _apply_all(dec.feed_frame(ProtoFrame(ts_ms=5500, dir="s2c", msg=310, data=p310_after, role="battle")))
    p311 = bytes([2, 0, 0, 0, 0, 0]) + struct.pack("!H", 1)
    ev311 = dec.feed_frame(ProtoFrame(ts_ms=6000, dir="s2c", msg=311, data=p311, role="battle"))
    assert len(ev311) == 1 and ev311[0][0] == "battle_result"
    assert ev311[0][1]["survivors"] == 1 and ev311[0][1]["hp_loss"] == 3
    _apply_all(ev311)
    assert state.is_battle is False and state.last_battle_result is not None


def test_end_to_end_pcapng_to_decoder_and_zero_injection_redlines(tmp_path: Path) -> None:
    cat = StrongholdChessCatalog()
    p306 = _build_306_payload(
        seat=1, hp=30, round_num=3, level=4, gold=18, price=12,
        offers=[(0, 2, 0, 0)],
        chars=[(501, 4, [])],
        items=[],
        units=[(501, 4, 7, 1, 0)],  # col=4, row=1, facing=right
        bond_ids=cat.bond_identifiers,
        bond_overrides={10: (True, 15, 3)},
    )
    wire = _wrap_frame(306, p306)
    ip1 = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6101, 55000, 100, wire[:40])
    ip2 = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6101, 55000, 140, wire[40:])
    ng_path = tmp_path / "e2e.pcapng"
    ng_path.write_bytes(
        _pcapng_shb("<")
        + _pcapng_idb(LINKTYPE_ETHERNET)
        + _pcapng_epb(0, 1_700_000_010_000_000, _wrap_link(ip1, LINKTYPE_ETHERNET))
        + _pcapng_epb(0, 1_700_000_010_050_000, _wrap_link(ip2, LINKTYPE_ETHERNET))
    )

    reader = PcapngTailReader(ng_path)
    dec = StrongholdBinaryDecoder(catalog=cat)
    emitted: list[tuple[str, dict[str, Any], float]] = []
    for seg in reader.poll_tcp_segments():
        emitted.extend(dec.feed_tcp_segment(seg))

    assert len(emitted) == 1
    assert emitted[0][0] == "round_sync"
    assert emitted[0][1]["units"][0]["name"] == "黑键"
    assert emitted[0][1]["units"][0]["col"] == 4
    assert emitted[0][1]["units"][0]["row"] == 1
    assert emitted[0][1]["units"][0]["facing"] == "right"

    # 零注入安全红线与零裸 ASCII 0x7e 检查
    proto_path = Path(__file__).resolve().parent.parent / "agent" / "stronghold_proto.py"
    test_path = Path(__file__).resolve()
    audit = audit_passive_capture_safety(extra_paths=(proto_path,))
    assert audit["safe"] is True, audit["violations"]
    assert "\x7e" not in proto_path.read_text(encoding="utf-8")
    assert "\x7e" not in test_path.read_text(encoding="utf-8")


def test_additional_edge_cases_big_endian_pcapng_transparent_proxy_and_302_decision(tmp_path: Path) -> None:
    cat = StrongholdChessCatalog()
    mapper = StrongholdCatalogMapper()

    # 1) 大端 pcapng + 二进制时间精度 (0x80 | 10 => 2^10 = 1024 ticks/sec) + 文件截断重读
    pkt = _wrap_link(_build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6101, 55100, 500, b"be_ok"), LINKTYPE_ETHERNET)
    be_path = tmp_path / "be.pcapng"
    be_path.write_bytes(
        _pcapng_shb(">")
        + _pcapng_idb(LINKTYPE_ETHERNET, tsresol=(0x80 | 10), endian=">")
        + _pcapng_epb(0, 2048, pkt, endian=">")
    )
    reader = PcapngTailReader(be_path)
    segs = reader.poll_tcp_segments()
    assert len(segs) == 1
    assert segs[0].payload == b"be_ok"
    assert abs(segs[0].ts - 2.0) < 1e-6

    # 文件截断后自动复位重新读取
    be_path.write_bytes(
        _pcapng_shb("<")
        + _pcapng_idb(LINKTYPE_ETHERNET, endian="<")
        + _pcapng_epb(0, 5_000_000, pkt, endian="<")
    )
    segs_rot = reader.poll_tcp_segments()
    assert len(segs_rot) == 1 and abs(segs_rot[0].ts - 5.0) < 1e-6

    # 2) 回环透明代理直通 + SOCKS5 无认证端到端喂入 StrongholdBinaryDecoder + Mapper 归一化往返无损
    dec = StrongholdBinaryDecoder(catalog=cat, mapper=mapper)
    p306 = _build_306_payload(
        seat=1, hp=28, round_num=4, level=4, gold=9, price=12,
        offers=[(0, 0, 0, 0), (1, 0, 2, 0), (2, 0, 4, 0)],  # 三选一全免费 -> in_promo_pick=True
        chars=[(801, 0, [])],
        items=[],
        units=[(801, 5, 3, 0, 0)],  # col=0, row=0, up
        bond_ids=cat.bond_identifiers,
        bond_overrides={10: (True, 18, 3)},
    )
    # 透明直通：c2s:5 握手 + s2c:306
    dec.feed_tcp_segment(TcpSegment(ts=1.0, src="127.0.0.1", dst="127.0.0.1", sport=41000, dport=1111, seq=10, flags=0x02, payload=b""))
    dec.feed_tcp_segment(TcpSegment(ts=1.0, src="127.0.0.1", dst="127.0.0.1", sport=1111, dport=41000, seq=20, flags=0x12, payload=b""))
    dec.feed_tcp_segment(TcpSegment(ts=1.1, src="127.0.0.1", dst="127.0.0.1", sport=41000, dport=1111, seq=11, flags=0x18, payload=_wrap_frame(5, b"\x00" * 32)))
    ev_t = dec.feed_tcp_segment(TcpSegment(ts=1.2, src="127.0.0.1", dst="127.0.0.1", sport=1111, dport=41000, seq=21, flags=0x18, payload=_wrap_frame(306, p306)))
    assert len(ev_t) == 1 and ev_t[0][0] == "round_sync"
    assert ev_t[0][1]["in_promo_pick"] is True
    # 验证经 mapper.normalize_payload 后 facing 仍保持 "up" 不被误改
    normed = mapper.normalize_payload(ev_t[0][0], ev_t[0][1])
    assert normed["units"][0]["facing"] == "up"
    assert normed["units"][0]["col"] == 0 and normed["units"][0]["row"] == 0

    # 3) c2s:319 冻结商店 -> shop_sync，c2s:311 结算 -> battle_result，s2c:302 code=2 决策阶段 + code=7 终局结算
    ev319 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="c2s", msg=319, data=bytes([1]), role="battle"))
    assert len(ev319) == 1 and ev319[0][0] == "shop_sync" and ev319[0][1]["frozen"] is True

    # s2c:302 code=2 决策池
    dec_hdr = (
        bytes([1, 2, 5])
        + b"\x00" * 8
        + struct.pack("!H", 1)
        + b"\x00" * 14
        + struct.pack("!IH", 1, 3)
        + _pack_u16_str("enemyeffect_1_1") + bytes([0, 0xFF])
        + _pack_u16_str("enemyeffect_1_2") + bytes([1, 0xFF])
        + _pack_u16_str("enemyeffect_1_3") + bytes([2, 0xFF])
        + struct.pack("!H", 1) + b"\x00\x00"
        + _pack_u16_str("enemy_initial_5")
    )
    ev_dec = dec.feed_frame(ProtoFrame(ts_ms=2500, dir="s2c", msg=302, data=dec_hdr, role="battle"))
    assert len(ev_dec) == 1 and ev_dec[0][0] == "round_sync"
    # s2c:302 code=2 为战术/悬赏决策阶段（is_decision_phase=True, is_rest_phase=False），
    # 不再复用表示 R15 隐藏问号回合的 is_question_round 标志
    assert ev_dec[0][1]["is_decision_phase"] is True
    assert ev_dec[0][1]["is_rest_phase"] is False
    assert ev_dec[0][1]["is_question_round"] is False
    assert ev_dec[0][1]["my_seat"] == 1
    assert ev_dec[0][1]["decision_options"] == ["enemyeffect_1_1", "enemyeffect_1_2", "enemyeffect_1_3"]
    assert ev_dec[0][1]["decision_event_id"] == "enemy_initial_5"
    assert ev_dec[0][1]["decision_picked"] == {}
    assert ev_dec[0][1]["decision_turn_seq"] == 0

    # c2s:311 与 s2c:302 code=7 终局结算
    ev_c311 = dec.feed_frame(ProtoFrame(ts_ms=3000, dir="c2s", msg=311, data=bytes([5, 0, 0, 0, 0, 0, 0, 0]), role="battle"))
    assert len(ev_c311) == 1 and ev_c311[0][0] == "battle_result" and ev_c311[0][1]["round_num"] == 5

    ev_res = dec.feed_frame(ProtoFrame(ts_ms=3500, dir="s2c", msg=302, data=_build_302_payload(receiver_seat=0, code=7, round_num=5), role="battle"))
    assert len(ev_res) == 1 and ev_res[0][0] == "battle_result" and ev_res[0][1]["phase"] == "result"


@pytest.mark.parametrize("msg", [306, 354])
def test_local_inventory_observation_excludes_cached_projection(msg: int) -> None:
    """A partial shop update still exposes cached lists but cannot end OCR recovery."""
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    build = _build_354_payload if msg == 354 else _build_306_payload
    data = build(seat=1, hp=18, round_num=4, level=2, gold=2, price=5, offers=[(1, 2, 0, 0)],
                 chars=[(30, 0, [])], items=[], units=[(30, 0, 0, 0, 0)],
                 bond_ids=cat.bond_identifiers, **({"ack_seq": 3} if msg == 354 else {}))
    offset = 19 if msg == 354 else 12

    def emit(t, buf):
        [(kind, raw, _)] = dec.feed_frame(ProtoFrame(ts_ms=t, dir="s2c", msg=msg, data=buf, role="battle"))
        return StrongholdCatalogMapper().normalize_payload(kind, raw)

    complete = emit(1000, data)
    assert complete["inventory_observed"] is True
    if msg == 354:
        assert emit(1500, data)["inventory_observed"] is False
        data = struct.pack("!I", 4) + data[4:]
    truncated = emit(2000, data[:offset + 7])
    assert truncated["roster_known"] and truncated["units"] == complete["units"]
    assert truncated["inventory_observed"] is False
    invalid = bytearray(data)
    if msg == 354:
        invalid[:4] = struct.pack("!I", 5)
    invalid[offset - 8] = 0  # level falls back to previously seen value
    cached = emit(3000, bytes(invalid))
    assert cached["level"] == 2 and cached["inventory_observed"] is False
    dec.reset()
    assert emit(4000, data)["inventory_observed"] is True


def test_mid_round_attach_354_and_328_set_is_rest_phase_true() -> None:
    """回归测试：回合中途接入抓包（错过开局 s2c:300/302）时，收到首个 s2c:354 或 s2c:328 必须正确置位 is_rest_phase=True。"""
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    state = PacketMatchState()

    p354 = _build_354_payload(
        ack_seq=1,
        seat=1,
        hp=18,
        round_num=1,
        level=1,
        gold=2,
        price=5,
        offers=[(1, 2, 0, 0)],
        chars=[(30, 0, [])],
        items=[],
        units=[(30, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    ev354 = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=354, data=p354, role="battle"))
    assert len(ev354) == 1 and ev354[0][0] == "action_ack"
    assert ev354[0][1]["is_rest_phase"] is True
    assert ev354[0][1]["is_battle"] is False
    assert ev354[0][1]["shop_expanded"] is True
    state.apply_event(PacketEvent(seq=1, ts=1.0, kind=ev354[0][0], payload=ev354[0][1]))
    assert state.is_rest_phase is True
    assert state.round_num == 1
    assert state.money == 2

    dec2 = StrongholdBinaryDecoder(catalog=cat)
    p328 = (
        struct.pack("!BH", 1, 1)
        + struct.pack("!IhhBB", 30, 4, 6, 1, 0)
        + struct.pack("!H", 0)
    )
    ev328 = dec2.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=328, data=p328, role="battle"))
    assert len(ev328) == 1 and ev328[0][0] == "action_ack"
    assert ev328[0][1]["is_rest_phase"] is True
    assert ev328[0][1]["is_battle"] is False
    assert ev328[0][1]["roster_known"] is False


def test_flow_context_cache_restores_map_and_roster_on_same_tcp_flow_restart(tmp_path: Path) -> None:
    """回归测试：同一局战斗 TCP 连接中途重启监听后，从 flow_context_cache 自动恢复地图与干员名册，不同端口新局绝不串局。"""
    cat = StrongholdChessCatalog()
    cache_path = tmp_path / "flow_context_cache.json"

    # 会话 1：收到开局 s2c:300（地图 m03）与 s2c:354（#30=折光）
    dec1 = StrongholdBinaryDecoder(catalog=cat, context_cache_path=cache_path)
    p300 = (
        _pack_u16_str("mode_solo")
        + _pack_u16_str("act3autochess_m03")
        + _pack_u16_str("boss_1")
        + _pack_u16_str("boss_2")
        + b"\x00" * 5
        + struct.pack("!H", 1)
        + _pack_u16_str("leithanienShip")
    )
    p354 = _build_354_payload(
        ack_seq=1,
        seat=1,
        hp=22,
        round_num=1,
        level=1,
        gold=2,
        price=5,
        offers=[(1, 2, 0, 0)],
        chars=[(30, 0, [])],  # chess=0 -> 折光
        items=[],
        units=[(30, 0, 0, 0, 0)],
        bond_ids=cat.bond_identifiers,
    )
    wire_s2c = _wrap_frame(300, p300) + _wrap_frame(354, p354)
    dec1.feed_tcp_segment(
        TcpSegment(ts=10.0, src="139.224.113.72", dst="172.19.122.207", sport=6100, dport=64902, seq=100, flags=0x18, payload=wire_s2c)
    )
    assert cache_path.is_file()
    assert dec1.map_id == "m03"
    assert dec1.roster is not None

    # 会话 2：同局重启监听，只收到一条 c2s:327 拖动摆位包（原本只含 #30 无干员名）
    dec2 = StrongholdBinaryDecoder(catalog=cat, context_cache_path=cache_path)
    p327 = bytes([0, 0, 1]) + struct.pack("!IhhBB", 30, 4, 6, 1, 0)  # col=3, row=1, right
    evs2 = dec2.feed_tcp_segment(
        TcpSegment(ts=20.0, src="172.19.122.207", dst="139.224.113.72", sport=64902, dport=6100, seq=500, flags=0x18, payload=_wrap_frame(327, p327))
    )
    assert dec2.map_id == "m03"
    assert dec2.round_num == 1
    assert any(k == "ban_sync" and p.get("map_id") == "m03" and p.get("restored_from_cache") for k, p, _ in evs2)
    board_evs = [p for k, p, _ in evs2 if k == "board_sync"]
    assert board_evs and board_evs[-1]["roster_known"] is True
    assert board_evs[-1]["units"][0]["name"] == "折光"
    assert board_evs[-1]["units"][0]["col"] == 3 and board_evs[-1]["units"][0]["row"] == 1

    # 会话 3：新开一局（不同客户端临时端口 64999）绝不串用旧局缓存
    dec3 = StrongholdBinaryDecoder(catalog=cat, context_cache_path=cache_path)
    evs3 = dec3.feed_tcp_segment(
        TcpSegment(ts=30.0, src="172.19.122.207", dst="139.224.113.72", sport=64999, dport=6100, seq=1, flags=0x18, payload=_wrap_frame(327, p327))
    )
    assert dec3.map_id == ""
    assert dec3.roster is None
    board_evs3 = [p for k, p, _ in evs3 if k == "board_sync"]
    assert board_evs3 and board_evs3[-1]["roster_known"] is False
    assert board_evs3[-1]["units"][0]["name"] == "#30"


def test_shop_bench_equip_right_to_left_physical_slot_mapping() -> None:
    """回归测试：协议右起索引必须精确映射为屏幕左起物理槽位（1 本商店 2–5 且装备在 2、三选一 3–5、整备 9→0、装备袋 4→0）。"""
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)

    # 1 本商店：协议 index 0..2 为干员、index 3 为装备 -> 物理列 5,4,3 为干员，最左列 2 为装备
    p354 = _build_354_payload(
        ack_seq=1,
        seat=1,
        hp=18,
        round_num=1,
        level=1,
        gold=3,
        price=5,
        offers=[(0, 2, 0, 0), (1, 2, 2, 0), (2, 2, 4, 0), (3, 1, 313, 0)],
        chars=[(10, 0, []), (11, 2, [])],
        items=[(20, 312), (21, 313)],
        units=[
            (10, 0, 0, 0, 0),   # 首发整备 -> 物理 9
            (11, 0, -1, 0, 0),  # 次发整备 -> 物理 8
            (20, 0, 0, 0, 1),   # 首发装备 -> 物理 4
            (21, 0, -1, 0, 1),  # 次发装备 -> 物理 3
        ],
        bond_ids=cat.bond_identifiers,
    )
    ev = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=354, data=p354, role="battle"))
    assert len(ev) == 1
    p = ev[0][1]
    shop_by_slot = {c["slot"]: c for c in p["shop_cards"]}
    assert sorted(shop_by_slot.keys()) == [2, 3, 4, 5]
    assert shop_by_slot[2]["kind"] == "equipment"
    assert all(shop_by_slot[s]["kind"] == "operator" for s in (3, 4, 5))
    assert [b["slot"] for b in p["bench"]] == [8, 9]
    assert [e["slot"] for e in p["equip_bag"]] == [3, 4]

    # 三选一晋升：协议 index 0,1,2 -> 物理列 3,4,5
    p306_promo = _build_306_payload(
        seat=1, hp=18, round_num=2, level=2, gold=4, price=7,
        offers=[(0, 0, 0, 0), (1, 0, 2, 0), (2, 0, 4, 0)],
        chars=[], items=[], units=[], bond_ids=cat.bond_identifiers,
    )
    ev_p = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=306, data=p306_promo, role="battle"))
    assert ev_p[0][1]["in_promo_pick"] is True
    assert [c["slot"] for c in ev_p[0][1]["shop_cards"]] == [3, 4, 5]


def test_defensive_27th_unknown_bond_in_302_306_354_328_and_noise_rejection() -> None:
    """防御式升级：新增第 27 个表外盟约时 302/306/354/328 均完整解析并上报 unknown_bond_ids，且噪声仍被严格拒收。"""
    from agent.stronghold_proto import (
        load_catalog,
        parse_bond_table,
        parse_layout_receipt,
    )

    cat = load_catalog()
    assert len(cat.bond_identifiers) == 26
    expanded_bonds = cat.bond_identifiers | frozenset({27})
    dec = StrongholdBinaryDecoder(catalog=cat)

    # 1) s2c:302 含 27 个盟约
    p302 = _build_302_payload(
        receiver_seat=1,
        code=3,
        round_num=2,
        team_segs=[
            {
                "seat": 1,
                "hp": 36,
                "level": 2,
                "gold": 8,
                "price": 7,
                "offers": [(0, 2, 0, 0)],
                "chars": [(101, 0, [])],
                "items": [],
                "units": [(101, 5, 3, 1, 0)],
                "bond_overrides": {10: (True, 14, 3), 27: (True, 9, 2)},
            }
        ],
        bond_ids=expanded_bonds,
    )
    ev302 = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=302, data=p302, role="battle"))
    assert len(ev302) == 1 and ev302[0][0] == "round_sync"
    assert ev302[0][1]["covenant_layers"] == {"莱塔尼亚": 14}
    assert ev302[0][1]["unknown_ids"]["unknown_bond_ids"] == [27]
    assert 27 in dec.bond_rows and dec.bond_rows[27].stack_count == 9

    # 2) s2c:306 含 27 个盟约
    p306 = _build_306_payload(
        seat=1,
        hp=36,
        round_num=2,
        level=2,
        gold=8,
        price=7,
        offers=[(0, 2, 0, 0)],
        chars=[(101, 0, [])],
        items=[],
        units=[(101, 5, 3, 1, 0)],
        bond_ids=expanded_bonds,
        bond_overrides={10: (True, 16, 3), 27: (True, 12, 2)},
    )
    ev306 = dec.feed_frame(ProtoFrame(ts_ms=1100, dir="s2c", msg=306, data=p306, role="battle"))
    assert len(ev306) == 1 and ev306[0][0] == "round_sync"
    assert ev306[0][1]["covenant_layers"] == {"莱塔尼亚": 16}
    assert ev306[0][1]["unknown_ids"]["unknown_bond_ids"] == [27]

    # 3) s2c:354 含 27 个盟约
    p354 = _build_354_payload(
        ack_seq=5,
        seat=1,
        hp=36,
        round_num=2,
        level=2,
        gold=6,
        price=7,
        offers=[(0, 2, 0, 0)],
        chars=[(101, 0, [])],
        items=[],
        units=[(101, 5, 3, 1, 0)],
        bond_ids=expanded_bonds,
        bond_overrides={10: (True, 18, 3), 27: (True, 15, 2)},
    )
    ev354 = dec.feed_frame(ProtoFrame(ts_ms=1200, dir="s2c", msg=354, data=p354, role="battle"))
    assert len(ev354) == 1 and ev354[0][0] == "action_ack"
    assert ev354[0][1]["covenant_layers"] == {"莱塔尼亚": 18}
    assert ev354[0][1]["unknown_ids"]["unknown_bond_ids"] == [27]

    # 4) s2c:328 仅含表外第 27 个盟约增量
    p328 = (
        struct.pack("!BH", 1, 1)
        + struct.pack("!IhhBB", 101, 4, 6, 1, 0)
        + struct.pack("!H", 1)
        + _build_bond_row(True, 21, 27, 3)
    )
    receipt = parse_layout_receipt(p328, cat.bond_identifiers)
    assert receipt is not None
    assert receipt.unknown_identifiers == (27,)
    ev328 = dec.feed_frame(ProtoFrame(ts_ms=1300, dir="s2c", msg=328, data=p328, role="battle"))
    assert len(ev328) == 1 and ev328[0][0] == "action_ack"
    assert ev328[0][1]["unknown_ids"]["unknown_bond_ids"] == [27]
    assert ev328[0][1]["bond_deltas"][0]["name"] == "bond_27"

    # 5) 噪声拒收：低交集 1 行假盟约表、ident=0、非零保留字节、s2c:328 错帧长均必须返回 None
    fake_single = struct.pack("!H", 1) + _build_bond_row(False, 0, 5, 0)
    assert parse_bond_table(fake_single, 0, cat.bond_identifiers) is None
    bad_ident0 = _build_full_bond_table(cat.bond_identifiers | frozenset({0}))
    assert parse_bond_table(bad_ident0, 0, cat.bond_identifiers) is None
    assert parse_layout_receipt(p328 + b"\x00", cat.bond_identifiers) is None
    assert parse_layout_receipt(p328[:-1], cat.bond_identifiers) is None


def test_defensive_unknown_char_and_item_fallback_and_strict_noise_rejection() -> None:
    """防御式升级：表外新干员/新装备在结构自洽时保留占位并上报 unknown_ids，随机噪声与坏尾标仍严格拒收。"""
    import random
    from agent.stronghold_proto import (
        load_catalog,
        parse_at,
        parse_player_contents,
        parse_roster,
        parse_team_sync,
    )

    cat = load_catalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    new_char_id = 999
    new_item_id = 888
    assert not cat.is_char(new_char_id) and not cat.is_item(new_item_id)

    # 1) parse_player_contents + s2c:306 / s2c:354 / s2c:302 混合持有已知与表外新干员/新装备
    p306 = _build_306_payload(
        seat=1,
        hp=32,
        round_num=3,
        level=3,
        gold=10,
        price=9,
        offers=[(0, 2, new_char_id, 0)],
        chars=[(101, 0, [201]), (102, new_char_id, [])],
        items=[(201, new_item_id), (202, new_item_id)],
        units=[
            (101, 5, 3, 1, 0),
            (102, 4, 5, 2, 0),
            (202, 0, 0, 0, 1),
        ],
        bond_ids=cat.bond_identifiers,
    )
    contents = parse_player_contents(p306, 12, cat.char_ids, cat.item_ids)
    assert contents is not None
    roster, units, _end = contents
    assert roster.unknown_char_ids == (new_char_id,)
    assert roster.unknown_item_ids == (new_item_id,)
    assert len(units) == 3

    ev306 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=306, data=p306, role="battle"))
    assert len(ev306) == 1 and ev306[0][0] == "round_sync"
    payload = ev306[0][1]
    unit_by_cell = {(u["col"], u["row"]): u for u in payload["units"]}
    assert unit_by_cell[(0, 0)]["name"] == "折光"
    assert unit_by_cell[(0, 0)]["equips"] == [f"#{new_item_id}"]
    assert unit_by_cell[(2, 1)]["name"] == f"#{new_char_id}"
    assert payload["equip_bag"][0]["name"] == f"#{new_item_id}"
    assert payload["shop_cards"][0]["name"] == f"#{new_char_id}"
    assert payload["unknown_ids"]["unknown_chess_ids"] == [new_char_id]
    assert payload["unknown_ids"]["unknown_item_ids"] == [new_item_id]

    # 2) parse_at 在计数前缀 (start=2) 与无计数前缀 (start=0) 两种场景下均能完整解析表外新干员/装备
    raw_counted = _build_counted_roster(
        [(101, 0, [201]), (102, new_char_id, [])],
        [(201, new_item_id), (202, new_item_id)],
    )
    raw_units = _build_units_block([(101, 5, 3, 1, 0), (102, 4, 5, 2, 0), (202, 0, 0, 0, 1)])
    buf_with_count = raw_counted + raw_units
    parsed_cnt = parse_at(buf_with_count, 2, cat.char_ids, cat.item_ids)
    assert parsed_cnt is not None
    assert [c.chess for c in parsed_cnt[0]] == [0, new_char_id]
    assert [it.chess for it in parsed_cnt[1]] == [new_item_id, new_item_id]

    buf_no_count = raw_counted[2:] + raw_units
    parsed_bare = parse_at(buf_no_count, 0, cat.char_ids, cat.item_ids)
    assert parsed_bare is not None
    assert [c.chess for c in parsed_bare[0]] == [0, new_char_id]
    assert [it.chess for it in parsed_bare[1]] == [new_item_id, new_item_id]

    # 3) 破坏结构不变量（坏尾标 / 悬空布局实体 ID / 无布局纯噪声）必须严格拒收
    bad_tail = bytearray(p306)
    # 定位 new_char_id (0x03e7) 并篡改其尾标 00 00 01 -> 00 00 00
    needle = struct.pack("!HHB", new_char_id, 0, 1)
    idx_tail = bad_tail.find(needle)
    assert idx_tail > 0
    bad_tail[idx_tail + 4] = 0
    assert parse_player_contents(bytes(bad_tail), 12, cat.char_ids, cat.item_ids) is None

    # 布局中出现不属于拥有表的实体 ID -> 回落路径严格拒收表外 ID（parse_player_contents 返回 None，parse_at 不得纳入表外 ID，parse_team_sync 返回空）
    bad_layout_buf = raw_counted + _build_units_block([(9999, 5, 3, 1, 0)])
    assert parse_player_contents(b"\x00\x00" + bad_layout_buf, 0, cat.char_ids, cat.item_ids) is None
    bad_at = parse_at(bad_layout_buf, 2, cat.char_ids, cat.item_ids)
    assert bad_at is None or (
        all(c.chess in cat.char_ids for c in bad_at[0])
        and all(it.chess in cat.item_ids for it in bad_at[1])
    )
    assert parse_team_sync(bad_layout_buf, cat.char_ids, cat.item_ids) == []

    # 200 组确定性随机字节噪声：parse_player_contents / parse_team_sync 零误匹配，parse_roster 不得误出表外 ID
    rng = random.Random(20261223)
    for _ in range(200):
        noise = rng.randbytes(160)
        assert parse_player_contents(noise, 12, cat.char_ids, cat.item_ids) is None
        assert parse_team_sync(noise, cat.char_ids, cat.item_ids) == []
        r_noise = parse_roster(noise, cat.char_ids, cat.item_ids)
        if r_noise is not None:
            assert r_noise.unknown_char_ids == () and r_noise.unknown_item_ids == ()


def test_forward_compat_act4_map_hp60_new_band_cmd_and_s2c_362() -> None:
    """兼容升级：act4autochess_m15、hp=60、aceffect_band_new_1 与 s2c:362 全部无损解析。"""
    from agent.stronghold_proto import (
        KNOWN_S2C_MSGS,
        StrongholdProtoCatalog,
        infer_arknights_msg_dir,
        load_catalog,
        parse_chess_header,
        parse_command_tokens,
    )

    assert 362 in KNOWN_S2C_MSGS
    assert infer_arknights_msg_dir(362) == "s2c"
    assert StrongholdProtoCatalog is StrongholdChessCatalog

    cat = load_catalog()
    mapper = StrongholdCatalogMapper()
    dec = StrongholdBinaryDecoder(catalog=cat, mapper=mapper)

    # act4autochess_m15 + hp=60 + aceffect_band_new_1
    embedded_302 = _build_302_payload(
        receiver_seat=1,
        code=3,
        round_num=1,
        team_segs=[
            {
                "seat": 1,
                "hp": 60,
                "level": 1,
                "gold": 6,
                "price": 5,
                "offers": [(0, 2, 0, 0)],
                "chars": [(101, 0, [])],
                "items": [],
                "units": [(101, 5, 3, 1, 0)],
                "cmd_id": "aceffect_band_new_1",
            }
        ],
        bond_ids=cat.bond_identifiers,
    )
    p300 = _build_300_payload(
        mode_id="mode_single_20",
        map_id="act4autochess_m15",
        boss_id="boss_20",
        hidden_boss_id="boss_21",
        banned_map={"yanShip": [10]},
        diy_entries=[],
        players=[{"uid": "87654321", "seat": 1, "band": "band_future_01", "nick": "Doc", "nick_num": "0002"}],
        embedded_302=embedded_302,
    )
    hdr = parse_chess_header(p300)
    assert hdr is not None and hdr.map_id == "act4autochess_m15"

    cmds = parse_command_tokens(embedded_302)
    assert [c.id for c in cmds] == ["aceffect_band_new_1"]

    evs = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=300, data=p300, role="battle"))
    assert [k for k, _, _ in evs] == ["ban_sync", "round_sync"]
    assert evs[0][1]["map_id"] == "m15"
    assert evs[0][1]["unknown_ids"]["unknown_band_ids"] == ["band_future_01"]
    assert evs[1][1]["hp"] == 60
    assert evs[1][1]["command"]["id"] == "aceffect_band_new_1"
    assert evs[1][1]["unknown_ids"]["unknown_band_ids"] == ["aceffect_band_new_1"]

    # s2c:306 / s2c:354 同样支持 hp=60（最高 120）
    p306_hp60 = _build_306_payload(
        seat=1, hp=60, round_num=2, level=2, gold=9, price=7,
        offers=[(0, 2, 0, 0)], chars=[(101, 0, [])], items=[],
        units=[(101, 5, 3, 1, 0)], bond_ids=cat.bond_identifiers,
        cmd_id="aceffect_band_new_1",
    )
    ev306 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=306, data=p306_hp60, role="battle"))
    assert ev306[0][1]["hp"] == 60
    assert ev306[0][1]["command"]["id"] == "aceffect_band_new_1"


def test_sync_stronghold_proto_and_probe_stronghold_pcap_cli(tmp_path: Path) -> None:
    """端到端校验 sync_stronghold_proto.py 构表/自然版本排序/Diff/落盘与 probe_stronghold_pcap.py CLI 探针。"""
    import json
    from scripts import probe_stronghold_pcap, sync_stronghold_proto
    from agent.stronghold_proto import load_catalog

    # 1) 构造多活动、多版本合成官方表，验证 V3_1 < V3_1_1 < V3_1_2 < V3_2 < V3_10 自动探测
    synth_season_latest = {
        "charChessDataDict": {
            "chess_char_2_01_a": {
                "identifier": 0,
                "upgradeChessId": "chess_char_2_01_b",
                "upgradeNum": 3,
                "equipSlotNum": 2,
                "bondIds": ["yanShip", "preciShip"],
                "desc": "<休整期结束时>测试描述",
            },
            "chess_char_2_01_b": {
                "identifier": 1,
                "upgradeChessId": None,
                "upgradeNum": 0,
                "equipSlotNum": 2,
                "bondIds": ["yanShip", "preciShip"],
                "desc": "<休整期结束时>精锐描述",
            },
            "chess_char_5_diy1_a": {
                "identifier": 288,
                "upgradeChessId": "chess_char_5_diy1_b",
                "upgradeNum": 3,
                "equipSlotNum": 2,
                "bondIds": [],
                "desc": "error",
            },
            "chess_char_5_diy1_b": {
                "identifier": 300,
                "upgradeChessId": None,
                "upgradeNum": 0,
                "equipSlotNum": 2,
                "bondIds": [],
                "desc": None,
            },
        },
        "charShopChessDatas": {
            "chess_char_2_01_a": {
                "chessId": "chess_char_2_01_a",
                "goldenChessId": "chess_char_2_01_b",
                "charId": "char_499_kaitou",
                "backupCharId": "char_612_accast",
                "shopLevelSortId": 1,
                "chessLevel": 2,
            },
            "chess_char_5_diy1_a": {
                "chessId": "chess_char_5_diy1_a",
                "goldenChessId": "chess_char_5_diy1_b",
                "charId": None,
                "shopLevelSortId": 20,
                "chessLevel": 5,
            },
        },
        "trapChessDataDict": {
            "chess_item_1_01_e_a": {
                "identifier": 313,
                "charId": "trap_1041_acarm041",
                "upgradeChessId": "chess_item_1_01_e_b",
                "itemType": "EQUIP",
                "purchasePrice": 1,
                "giveBondId": "yanShip",
                "effectId": "eff_acarm041",
                "duration": -1,
                "desc": None,
            },
            "chess_item_1_01_e_b": {
                "identifier": 352,
                "charId": "trap_1041_acarm041",
                "upgradeChessId": None,
                "itemType": "EQUIP",
                "purchasePrice": 5,
                "giveBondId": "yanShip",
                "effectId": "eff_acgarm041",
                "duration": 0,
                "desc": None,
            },
        },
        "trapShopChessDatas": {
            "chess_item_1_01_e_a": {
                "itemId": "chess_item_1_01_e_a",
                "goldenItemId": "chess_item_1_01_e_b",
                "trapId": "trap_1041_acarm041",
            }
        },
        "bondInfoDict": {
            "yanShip": {
                "identifier": 1,
                "name": "炎",
                "activeCount": 3,
                "phaseType": "PEOPLE_COUNT",
                "phaseCounts": [3, 6],
                "noStack": False,
                "isActiveInDeck": False,
                "desc": "【炎】<@ba.vup>攻击力</>提升\n<在场<@autochess.dgreen>6</>名不同【炎】干员>强化",
            },
            "preciShip": {
                "identifier": 11,
                "name": "精准",
                "activeCount": 2,
                "phaseType": "PEOPLE_COUNT",
                "phaseCounts": [2, 3],
                "noStack": False,
                "isActiveInDeck": False,
                "desc": "【精准】攻击力提升",
            },
            "visiShip": {
                "identifier": 16,
                "name": "远见",
                "activeCount": 2,
                "phaseType": "STACK_COUNT",
                "phaseCounts": [80, 150],
                "noStack": False,
                "isActiveInDeck": True,
                "desc": "（整备区的【远见】干员也可用于激活盟约）",
            },
            "soloShip": {
                "identifier": 23,
                "name": "独行",
                "activeCount": 1,
                "maxCount": 1,
                "noStack": True,
                "thresholdTemplate": "count_threshold_downward",
                "desc": "在场1名生效（在场2名及以上失效）",
            },
            "suntShip": {
                "identifier": 24,
                "name": "绝技",
                "activeCount": 2,
                "phaseType": "PEOPLE_COUNT",
                "phaseCounts": [2, 5],
                "noStack": True,
                "thresholdTemplate": "count_threshold_upward_golden",
                "desc": "在场2名精锐状态的干员生效",
            },
        },
        "bandDataListDict": {
            "band_dance": {
                "bandId": "band_dance",
                "bandName": "妮芙",
                "totalHp": 28,
                "effectId": "aceffect_band_107",
            }
        },
        "bandSkillDataDict": {
            "aceffect_band_107": {
                "bandId": "band_dance",
                "type": "ACTIVE",
                "cost": 0,
                "availCount": 1,
                "next": "aceffect_band_108",
            },
            "aceffect_band_108": {
                "bandId": "band_dance",
                "type": "ACTIVE",
                "cost": 0,
                "availCount": 2,
                "next": None,
            },
        },
        "effectInfoDataDict": {
            "eff_acarm041": {"effectName": "维式重锤", "effectDesc": "攻击力<@ba.vup>+15%</>"},
            "eff_acgarm041": {"effectName": "维式重锤", "effectDesc": "<@ba.vdown>装备时销毁</>并强化"},
            "aceffect_band_107": {"effectName": "溃心领域", "effectDesc": "【溃心领域】\n拖拽使用：1级恐惧"},
            "aceffect_band_108": {"effectName": "溃心领域", "effectDesc": "【溃心领域】\n拖拽使用：2级恐惧"},
        },
    }
    # ── 4) sync_stronghold_proto.py 生成 7 张表（含 enemy-effects.json）并验证 100% 兼容 ──
    synth_season_latest["effectInfoDataDict"]["aceffect_enemy_47"] = {
        "effectName": "攻坚装备LXVIII",
        "effectDesc": "所有敌人攻击力<@ba.vup>+10%</>，最大生命值<@ba.vup>+20%</>，攻击速度<@ba.vup>+5</>",
        "effectType": "ENEMY",
    }
    synth_season_latest.setdefault("effectBuffInfoDataDict", {})["aceffect_enemy_47"] = [
        {
            "key": "enemy_attribute_mul",
            "blackboard": [
                {"key": "atk", "value": 1.1},
                {"key": "enemy_exclude", "value": 0.0, "valueStr": "enemy_9012_acloon|enemy_9038_achest"},
            ],
        },
        {
            "key": "enemy_attribute_mul",
            "blackboard": [
                {"key": "max_hp", "value": 1.2},
                {"key": "enemy_exclude", "value": 0.0, "valueStr": "enemy_9012_acloon"},
            ],
        },
        {
            "key": "enemy_attribute_add",
            "blackboard": [
                {"key": "attack_speed", "value": 5.0},
            ],
        },
    ]
    synth_season_latest["effectInfoDataDict"]["aceffect_enemy_48"] = {
        "effectName": "攻坚装备LXIX",
        "effectDesc": "所有敌人最大生命值<@ba.vup>+5%</>，攻击速度<@ba.vup>+5</>，移动速度<@ba.vup>+15%</>",
        "effectType": "ENEMY",
    }
    synth_season_latest["effectBuffInfoDataDict"]["aceffect_enemy_48"] = [
        {"key": "enemy_attribute_mul", "blackboard": [{"key": "max_hp", "value": 1.05}]},
        {"key": "enemy_attribute_add", "blackboard": [{"key": "attack_speed", "value": 5.0}]},
        {
            "key": "env_gbuff_new",
            "blackboard": [
                {"key": "key", "value": 0.0, "valueStr": "enemy_move_speed_mul"},
                {"key": "move_speed", "value": 0.15},
            ],
        },
    ]

    activity_table = {
        "activity": {
            "AUTOCHESS": {
                "act3autochess": {
                    "V3_1": {"charChessDataDict": {}},
                    "V3_1_1": {"charChessDataDict": {}},
                    "V3_2": {"charChessDataDict": {}},
                },
                "act4autochess": {
                    "V3_1_2": {"charChessDataDict": {}},
                    "V3_2": {"charChessDataDict": {}},
                    "V3_10": synth_season_latest,
                },
            }
        }
    }
    character_table = {
        "char_499_kaitou": {"name": "折光"},
        "char_1050_chen3": {"name": "赤刃明霄陈"},
        "trap_1041_acarm041": {"name": "维式重锤"},
    }
    enemy_handbook = {
        "enemyData": {
            "enemy_1007_slime": {"name": "源石虫"},
            "enemy_9999_new": {"name": "新版本测试敌"},
        }
    }

    cache_dir = tmp_path / "cache" / "excel"
    cache_dir.mkdir(parents=True)
    (cache_dir / "activity_table.json").write_text(json.dumps(activity_table, ensure_ascii=False), encoding="utf-8")
    (cache_dir / "character_table.json").write_text(json.dumps(character_table, ensure_ascii=False), encoding="utf-8")
    (cache_dir / "enemy_handbook_table.json").write_text(json.dumps(enemy_handbook, ensure_ascii=False), encoding="utf-8")

    out_proto_dir = tmp_path / "proto_out"
    diff_json_path = tmp_path / "sync_diff.json"

    # --check 对空目录返回非 0
    rc_missing = sync_stronghold_proto.main(
        ["--cache", str(tmp_path / "cache"), "--proto-dir", str(out_proto_dir), "--check", "--json-out", str(diff_json_path)]
    )
    assert rc_missing == 1
    assert json.loads(diff_json_path.read_text(encoding="utf-8"))["version_key"] == "V3_10"

    # --write 原子落盘 6 张表，随后 --check 返回 0
    rc_write = sync_stronghold_proto.main(
        ["--cache", str(tmp_path / "cache"), "--proto-dir", str(out_proto_dir), "--write"]
    )
    assert rc_write == 0
    rc_clean = sync_stronghold_proto.main(
        ["--cache", str(tmp_path / "cache"), "--proto-dir", str(out_proto_dir), "--check"]
    )
    assert rc_clean == 0

    # 用 StrongholdProtoCatalog 直接加载生成的 6 张表，验证 100% schema 兼容
    loaded_cat = load_catalog(out_proto_dir)
    assert loaded_cat.version == "V3_10"
    assert loaded_cat.chess_name(0) == "折光" and loaded_cat.is_elite(0) is False
    assert loaded_cat.chess_name(1) == "折光" and loaded_cat.is_elite(1) is True
    assert loaded_cat.chess_tier(0) == 2 and loaded_cat.chess_tier(1) == 2
    assert loaded_cat.chess_bonds_for(1) == ["yanShip", "preciShip"]
    assert loaded_cat.is_item(313) is True and loaded_cat.chess_name(313) == "维式重锤"
    assert loaded_cat.item_effects[352]["consume"] is True
    assert loaded_cat.bonds["yanShip"]["tiers"] == [3, 6]
    assert loaded_cat.bonds["visiShip"]["bench"] is True
    assert loaded_cat.bonds["soloShip"]["mode"] == "below" and loaded_cat.bonds["soloShip"]["stack"] is False
    assert loaded_cat.bonds["suntShip"]["mode"] == "golden"
    assert loaded_cat.strategy_id_from_command("aceffect_band_108") == "band_dance"
    assert loaded_cat.skills["aceffect_band_108"]["k"] == 2
    assert loaded_cat.enemy_name("enemy_9999_new") == "新版本测试敌"
    assert loaded_cat.char_names == {"char_499_kaitou": "折光", "char_1050_chen3": "赤刃明霄陈"}
    assert set(loaded_cat.enemy_effects.keys()) == {"aceffect_enemy_47", "aceffect_enemy_48"}
    assert loaded_cat.enemy_effects["aceffect_enemy_47"]["atk_mult"] == 1.1
    assert loaded_cat.enemy_effects["aceffect_enemy_47"]["hp_mult"] == 1.2
    assert loaded_cat.enemy_effects["aceffect_enemy_47"]["aspd_add"] == 5.0
    assert loaded_cat.enemy_effects["aceffect_enemy_48"]["mspd_mult"] == 1.15

    # 2) 构造含新版本未知 ID 与越界端口 6201 的合成 pcapng，烟测 probe_stronghold_pcap.py CLI
    real_cat = load_catalog()
    expanded_bonds = real_cat.bond_identifiers | frozenset({27})
    p300_new = _build_300_payload(
        mode_id="mode_single_20",
        map_id="act4autochess_m15",
        boss_id="boss_20",
        hidden_boss_id="boss_21",
        banned_map={"yanShip": [10]},
        diy_entries=[],
        players=[{"uid": "12345678", "seat": 1, "band": "band_future_01", "nick": "Doc", "nick_num": "0001"}],
    )
    p306_new = _build_306_payload(
        seat=1, hp=60, round_num=1, level=1, gold=6, price=5,
        offers=[(0, 2, 999, 0)],
        chars=[(101, 999, [201])],
        items=[(201, 888)],
        units=[(101, 5, 3, 1, 0)],
        bond_ids=expanded_bonds,
        bond_overrides={27: (True, 5, 1)},
        cmd_id="aceffect_band_new_1",
    )
    p303_new = struct.pack("!H", 1) + bytes([1]) + _pack_u16_str("enemy_9999_new") + struct.pack("!bBB", 0, 2, 1)
    p328_new = (
        struct.pack("!BH", 1, 1)
        + struct.pack("!IhhBB", 101, 5, 3, 1, 0)
        + struct.pack("!H", 1)
        + _build_bond_row(True, 6, 27, 1)
    )
    wire_s2c = _wrap_frame(300, p300_new) + _wrap_frame(306, p306_new) + _wrap_frame(328, p328_new)
    wire_c2s = _wrap_frame(303, p303_new)
    ip_s2c = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6100, 52000, 100, wire_s2c)
    ip_c2s = _build_ipv4_tcp("10.0.2.15", "203.0.113.10", 52000, 6100, 200, wire_c2s)
    # 额外构造一条走非默认端口 6201 的合法心跳帧，验证越界端口标记
    ip_extra_port = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6201, 52001, 300, _wrap_frame(2, b"\x00" * 12))

    pcap_path = tmp_path / "probe_new.pcapng"
    pcap_path.write_bytes(
        _pcapng_shb("<")
        + _pcapng_idb(LINKTYPE_ETHERNET)
        + _pcapng_epb(0, 1_700_000_001_000_000, _wrap_link(ip_s2c, LINKTYPE_ETHERNET))
        + _pcapng_epb(0, 1_700_000_002_000_000, _wrap_link(ip_c2s, LINKTYPE_ETHERNET))
        + _pcapng_epb(0, 1_700_000_003_000_000, _wrap_link(ip_extra_port, LINKTYPE_ETHERNET))
    )
    probe_out = tmp_path / "probe_report.json"
    rc_probe = probe_stronghold_pcap.main(["--pcap", str(pcap_path), "--json-out", str(probe_out)])
    assert rc_probe == 0
    rep = json.loads(probe_out.read_text(encoding="utf-8"))
    s = rep["summary"]
    assert s["activity_ids"] == ["act4autochess"]
    assert s["map_ids"] == ["m15"]
    assert s["boss_ids"] == ["boss_20", "boss_21"]
    assert 6201 in s["ports_outside_default"]
    assert s["has_ports_outside_default"] is True
    assert s["unknown_ids"]["unknown_chess_ids"] == [999]
    assert s["unknown_ids"]["unknown_item_ids"] == [888]
    assert s["unknown_ids"]["unknown_bond_ids"] == [27]
    assert set(s["unknown_ids"]["unknown_band_ids"]) == {"band_future_01", "aceffect_band_new_1"}
    assert s["unknown_ids"]["unknown_enemy_ids"] == ["enemy_9999_new"]
    assert s["key_frames"]["300"]["decoded_ok"] == 1 and s["key_frames"]["300"]["decode_failed"] == 0
    assert s["key_frames"]["306"]["decoded_ok"] == 1 and s["key_frames"]["306"]["decode_failed"] == 0
    assert s["key_frames"]["328"]["decoded_ok"] == 1 and s["key_frames"]["328"]["decode_failed"] == 0
    assert s["key_frames"]["303"]["decoded_ok"] == 1 and s["key_frames"]["303"]["decode_failed"] == 0

    # --baseline-report 自身对拍零回归
    probe_diff_out = tmp_path / "probe_report_diff.json"
    rc_probe2 = probe_stronghold_pcap.main(
        ["--pcap", str(pcap_path), "--baseline-report", str(probe_out), "--json-out", str(probe_diff_out)]
    )
    assert rc_probe2 == 0
    rep2 = json.loads(probe_diff_out.read_text(encoding="utf-8"))
    assert rep2["baseline_diff"]["has_regression"] is False
    assert rep2["baseline_diff"]["events_delta"] == 0

    # 新脚本零注入安全自检与零裸 ASCII 0x7e 红线
    maa_root = Path(__file__).resolve().parent.parent
    sync_path = maa_root / "scripts" / "sync_stronghold_proto.py"
    probe_path = maa_root / "scripts" / "probe_stronghold_pcap.py"
    audit = audit_passive_capture_safety(extra_paths=(sync_path, probe_path))
    assert audit["safe"] is True, audit["violations"]
    for fp in (sync_path, probe_path, Path(__file__).resolve()):
        assert chr(126) not in fp.read_text(encoding="utf-8"), f"{fp.name} 存在禁止的裸 ASCII 波浪号"


def _build_enemy_effects_tail(entries: list[tuple[str, int]]) -> bytes:
    """按真实服务端 s2c:302 尾部线格式构造敌人强化词条实例列表。"""
    parts = [struct.pack("!H", len(entries))]
    for eid, inst_id in entries:
        raw = eid.encode("ascii")
        parts.append(struct.pack("!H", len(raw)) + raw + struct.pack("!I", inst_id))
    return b"".join(parts)


def test_enemy_effects_catalog_s2c_302_extraction_and_export_round_buffs(tmp_path: Path) -> None:
    """覆盖 enemy-effects.json（55 条）、47/48 合成计算、s2c:302 尾部提取与 --export-round-buffs 实机验证。"""
    import json
    from agent.stronghold_proto import (
        load_catalog,
        parse_enemy_effect_instances,
        parse_enemy_effect_tokens,
    )
    from scripts import probe_stronghold_pcap

    # 1) 真实仓库 enemy-effects.json 含 55 条，含 2026-12-23 新增 40–51
    cat = load_catalog()
    assert len(cat.enemy_effects) == 55
    for idx in range(40, 52):
        assert f"aceffect_enemy_{idx}" in cat.enemy_effects

    e47 = cat.enemy_effect_info("aceffect_enemy_47")
    e48 = cat.enemy_effect_info("aceffect_enemy_48")
    assert e47 is not None and e48 is not None
    assert e47["atk_mult"] == 1.1 and e47["hp_mult"] == 1.2 and e47["aspd_add"] == 5.0 and e47["mspd_mult"] == 1.0
    assert len(e47["enemy_exclude"]["atk"]) == 5
    assert len(e47["enemy_exclude"]["max_hp"]) == 21
    assert len(e47["enemy_exclude"]["attack_speed"]) == 5
    assert e48["atk_mult"] == 1.0 and e48["hp_mult"] == 1.05 and e48["aspd_add"] == 5.0 and e48["mspd_mult"] == 1.15
    assert len(e48["enemy_exclude"]["max_hp"]) == 21
    assert len(e48["enemy_exclude"]["move_speed"]) == 5

    # 叠层合成：47 x2 + 48 x1 -> atk=1.21, hp=1.512, aspd=15.0, mspd=1.15
    combo = cat.summarize_enemy_effects(["aceffect_enemy_47", "aceffect_enemy_48", "aceffect_enemy_47", "aceffect_enemy_999"])
    assert combo["buff"] == [1.21, 1.512, 15.0, 1.15]
    assert combo["effect_counts"] == {"aceffect_enemy_47": 2, "aceffect_enemy_48": 1, "aceffect_enemy_999": 1}
    assert combo["unique_effect_ids"] == ["aceffect_enemy_47", "aceffect_enemy_48", "aceffect_enemy_999"]
    assert combo["unknown_effect_ids"] == ["aceffect_enemy_999"]
    assert len(combo["enemy_exclude"]["max_hp"]) == 21

    # 目录缺失 enemy-effects.json 时安全降级为空字典
    empty_cat = load_catalog(tmp_path / "empty_proto_dir")
    assert empty_cat.enemy_effects == {}

    # 2) s2c:302 尾部提取按 inst_id 稳定排序并透出至 round_sync / battle_start
    base_302_prep = _build_302_payload(
        receiver_seat=1,
        code=3,
        round_num=5,
        team_segs=[
            {
                "seat": 1,
                "hp": 30,
                "level": 3,
                "gold": 10,
                "price": 7,
                "offers": [(0, 2, 0, 0)],
                "chars": [(101, 0, [])],
                "items": [],
                "units": [(101, 5, 3, 1, 0)],
            }
        ],
        bond_ids=cat.bond_identifiers,
    )
    # 故意打乱 inst_id 顺序，验证严格尾部解析自动按 inst_id 升序还原先后顺序
    tail_r5 = _build_enemy_effects_tail(
        [
            ("aceffect_enemy_48", 0x200),
            ("aceffect_enemy_47", 0x100),
            ("aceffect_enemy_47", 0x300),
            ("aceffect_enemy_999", 0x400),
        ]
    )
    p302_r5 = base_302_prep + tail_r5
    insts = parse_enemy_effect_instances(p302_r5)
    assert [(x.id, x.inst_id) for x in insts] == [
        ("aceffect_enemy_47", 0x100),
        ("aceffect_enemy_48", 0x200),
        ("aceffect_enemy_47", 0x300),
        ("aceffect_enemy_999", 0x400),
    ]
    assert parse_enemy_effect_tokens(p302_r5) == [
        "aceffect_enemy_47",
        "aceffect_enemy_48",
        "aceffect_enemy_47",
        "aceffect_enemy_999",
    ]

    dec = StrongholdBinaryDecoder(catalog=cat)
    # 无敌人词条的旧帧不附加 enemy_effects / enemy_buff_summary，保持事件契约向后兼容
    ev_plain = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=302, data=base_302_prep, role="battle"))
    assert len(ev_plain) == 1 and ev_plain[0][0] == "round_sync"
    assert "enemy_effects" not in ev_plain[0][1]
    assert "enemy_buff_summary" not in ev_plain[0][1]

    ev_r5 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=302, data=p302_r5, role="battle"))
    assert len(ev_r5) == 1 and ev_r5[0][0] == "round_sync"
    p5 = ev_r5[0][1]
    assert p5["enemy_effects"] == ["aceffect_enemy_47", "aceffect_enemy_48", "aceffect_enemy_47", "aceffect_enemy_999"]
    assert p5["enemy_buff_summary"]["buff"] == [1.21, 1.512, 15.0, 1.15]
    assert p5["unknown_ids"]["unknown_enemy_effect_ids"] == ["aceffect_enemy_999"]
    assert dec.get_unknown_ids_summary()["unknown_enemy_effect_ids"] == ["aceffect_enemy_999"]

    # 战斗帧 code=4 同样透出 enemy_effects 与 enemy_buff_summary
    p302_battle = _build_302_payload(receiver_seat=1, code=4, round_num=5) + _build_enemy_effects_tail(
        [("aceffect_enemy_47", 0x100), ("aceffect_enemy_48", 0x200)]
    )
    ev_b = dec.feed_frame(ProtoFrame(ts_ms=3000, dir="s2c", msg=302, data=p302_battle, role="battle"))
    b_events = [p for k, p, _ in ev_b if k == "battle_start"]
    assert len(b_events) == 1
    assert b_events[0]["enemy_effects"] == ["aceffect_enemy_47", "aceffect_enemy_48"]
    assert b_events[0]["enemy_buff_summary"]["buff"] == [1.1, 1.26, 10.0, 1.15]

    # 3) 合成多回合 .pcapng 验证 probe_stronghold_pcap.py --export-round-buffs
    p300_coop = _build_300_payload(
        mode_id="mode_multi_abyss",
        map_id="act3autochess_m03",
        boss_id="boss_10",
        hidden_boss_id="boss_12",
        banned_map={"yanShip": [10]},
        diy_entries=[],
        players=[{"uid": "10001", "seat": 1, "band": "band_amiya", "nick": "Doc", "nick_num": "0001"}],
    )
    p302_r1 = _build_302_payload(receiver_seat=1, code=3, round_num=1) + _build_enemy_effects_tail(
        [("aceffect_enemy_47", 0x10)]
    )
    p302_r2 = _build_302_payload(receiver_seat=1, code=3, round_num=2) + _build_enemy_effects_tail(
        [("aceffect_enemy_47", 0x10), ("aceffect_enemy_48", 0x20)]
    )
    wire = _wrap_frame(300, p300_coop) + _wrap_frame(302, p302_r1) + _wrap_frame(302, p302_r2)
    ip_pkt = _build_ipv4_tcp("203.0.113.10", "10.0.2.15", 6100, 52100, 100, wire)
    synth_pcap = tmp_path / "coop_47_48.pcapng"
    synth_pcap.write_bytes(
        _pcapng_shb("<")
        + _pcapng_idb(LINKTYPE_ETHERNET)
        + _pcapng_epb(0, 1_700_000_001_000_000, _wrap_link(ip_pkt, LINKTYPE_ETHERNET))
    )
    export_path = tmp_path / "round_buffs.json"
    rc = probe_stronghold_pcap.main(["--pcap", str(synth_pcap), "--export-round-buffs", str(export_path)])
    assert rc == 0
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["buffs_list"]["mode_multi_abyss"] == [
        [1.1, 1.2, 5.0, 1.0],
        [1.1, 1.26, 10.0, 1.15],
    ]
    assert exported["round_enemy_effects"]["mode_multi_abyss"]["2"] == ["aceffect_enemy_47", "aceffect_enemy_48"]

    # 4) 若本机仓库存在联机深渊实机包，端到端校验 15 回合与 7 条历史词条精确还原
    real_coop = (
        Path(__file__).resolve().parent.parent
        / "debug"
        / "live_capture"
        / "session_1798018342_37792_e522aa23"
        / "battle.pcapng"
    )
    if real_coop.is_file():
        real_export = tmp_path / "real_coop_buffs.json"
        rc_real = probe_stronghold_pcap.main(["--pcap", str(real_coop), "--export-round-buffs", str(real_export)])
        assert rc_real == 0
        doc = json.loads(real_export.read_text(encoding="utf-8"))
        abyss = doc["modes"]["mode_multi_abyss"]
        assert abyss["round_count"] == 15
        assert abyss["is_contiguous_from_1"] is True
        assert set(abyss["unique_effect_ids"]) == {
            "aceffect_enemy_2",
            "aceffect_enemy_2_3",
            "aceffect_enemy_7",
            "aceffect_enemy_11",
            "aceffect_enemy_16",
            "aceffect_enemy_27",
            "aceffect_enemy_38",
        }
        assert abyss["buffs_by_round"][0] == [1.1, 1.2, 0.0, 1.0]
        assert abyss["buffs_by_round"][14] == [2.143589, 11.192754, 0.0, 1.0]


def test_own_extra_enemies_are_round_scoped_and_do_not_stack_on_duplicate_sync() -> None:
    from agent.stronghold_proto import load_catalog

    cat = load_catalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    dec.my_seat = 1
    def segment(seat):
        return {
            "seat": seat, "hp": 17, "level": 5, "gold": 9, "price": 7,
            "offers": [(0, 2, 0, 0)], "chars": [(101, 0, [])], "units": [(101, 5, 3, 1, 0)],
        }
    def packet(rnd, wave, seats):
        return _build_302_payload(receiver_seat=1, code=3, round_num=rnd, wave=wave,
                                  team_segs=[segment(i) for i in seats], bond_ids=cat.bond_identifiers)
    def feed(data):
        rows = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=302, data=data, role="battle"))
        return rows[0][1]
    def extra(eid):
        return b"\x00\x00\x08\x00\x01" + struct.pack("!I", 1) + _pack_u16_str(eid) + bytes([1, 0]) + struct.pack("!I", 1)
    tail = b"\x00\x00\x08\x00\x00"
    wave = [("enemy_1158_divman", 1, 20), ("enemy_1160_hvyslr_2", 2, 2), ("enemy_1161_tidmag_2", 3, 2)]
    data = packet(9, wave, [1, 2])
    first = packet(9, wave, [1])
    assert first.endswith(tail) and data.startswith(first) and data.endswith(tail)
    data = (first[:-len(tail)] + extra("enemy_1512_mcmstr") +
            data[len(first):-len(tail)] + extra("enemy_1195_sfyin"))
    for _ in range(2):
        rows = feed(data)["wave_enemies"]
        assert sum(row["count"] for row in rows) == 25
        assert [row["id"] for row in rows if row.get("extra")] == ["enemy_1512_mcmstr"]
    assert sum(row["count"] for row in dec._wave_enemies) == 24
    assert "wave_enemies" not in feed(packet(10, [], [1]))


def _build_302_decision_payload(
    *,
    receiver_seat: int,
    round_num: int,
    options: list[tuple[str, int]],
    order: list[tuple[int, int]],
    event_id: str | None = None,
    phase_deadline_epoch_s: int = 0,
    turn_deadline_epoch_s: int | None = 0xFFFFFFFFFFFFFFFF,
    player_count: int = 1,
) -> bytes:
    """构造标准 s2c:302 code=2 决策阶段二进制帧（支持单人 3 卡与联机 6 卡）。"""
    parts = [
        bytes([receiver_seat, 2, round_num]),
        struct.pack("!Q", phase_deadline_epoch_s),
        struct.pack("!H", player_count),
        b"\x00" * (player_count * 14),
        struct.pack("!IH", 1, len(options)),
    ]
    for idx, (oid, picked_byte) in enumerate(options):
        parts.append(_pack_u16_str(oid) + bytes([idx, picked_byte]))
    parts.append(struct.pack("!H", len(order)))
    for seat_b, state_b in order:
        parts.append(bytes([seat_b, state_b]))
    if event_id is not None:
        parts.append(_pack_u16_str(event_id))
        if turn_deadline_epoch_s is not None:
            parts.append(struct.pack("!Q", turn_deadline_epoch_s))
    return b"".join(parts)


def _build_332_payload(
    *,
    seat: int,
    opt_idx: int,
    next_deadline_epoch_s: int,
    turn_seq: int,
) -> bytes:
    """构造标准 s2c:332 决策选卡回执帧（11 字节）。"""
    return struct.pack("!BBQB", seat, opt_idx, next_deadline_epoch_s, turn_seq)


def test_decision_pool_solo_3card_and_coop_6card_and_331_332_lifecycle() -> None:
    """单人 3 卡 + 联机 6 卡决策池解析、s2c:332 逐字节顺位推进、c2s:331 提交与多路径清空回归。"""
    from agent.stronghold_proto import (
        DecisionHeader,
        DecisionPickReceipt,
        DecisionPickSubmit,
        parse_decision_pick_c2s_331,
        parse_decision_pick_s2c_332,
        parse_decision_pool,
    )

    # 1) DecisionHeader 向后兼容构造与默认值
    legacy_hdr = DecisionHeader(options=("a", "b"), event_id="ev_legacy")
    assert legacy_hdr.options == ("a", "b")
    assert legacy_hdr.event_id == "ev_legacy"
    assert legacy_hdr.picked_states == ()
    assert legacy_hdr.order == ()
    assert legacy_hdr.turn_deadline_epoch_s is None
    assert legacy_hdr.phase_deadline_epoch_s is None

    # 2) 单人 3 卡解析（phase_dl 有效，turn_dl=全FF -> None，实机未选 picked=0）
    solo_302 = _build_302_decision_payload(
        receiver_seat=1,
        round_num=3,
        options=[
            ("enemyeffect_13_5", 0),
            ("enemyeffect_20_6", 0),
            ("enemyeffect_11_4", 0),
        ],
        order=[(1, 0xFF)],
        event_id="enemy_initial_5_s",
        phase_deadline_epoch_s=1798006972,
        turn_deadline_epoch_s=0xFFFFFFFFFFFFFFFF,
        player_count=1,
    )
    parsed_solo = parse_decision_pool(solo_302)
    assert parsed_solo is not None
    assert parsed_solo.options == ("enemyeffect_13_5", "enemyeffect_20_6", "enemyeffect_11_4")
    assert parsed_solo.event_id == "enemy_initial_5_s"
    assert parsed_solo.picked_states == (0, 0, 0)
    assert parsed_solo.order == ((1, 0xFF),)
    assert parsed_solo.turn_deadline_epoch_s is None
    assert parsed_solo.phase_deadline_epoch_s == 1798006972

    # 3) 联机 6 卡解析（phase_dl 与 turn_dl 均有效）
    coop_302 = _build_302_decision_payload(
        receiver_seat=1,
        round_num=3,
        options=[
            ("enemyeffect_19_1", 0),
            ("enemyeffect_19_2", 0),
            ("enemyeffect_19_5", 0),
            ("enemyeffect_19_6", 0),
            ("enemyeffect_19_4", 0),
            ("enemyeffect_19_3", 0),
        ],
        order=[(3, 0xFF), (2, 0xFF), (1, 0xFF), (4, 0xFF)],
        event_id="enemy_initial_10",
        phase_deadline_epoch_s=1798018624,
        turn_deadline_epoch_s=1798018576,
        player_count=4,
    )
    parsed_coop = parse_decision_pool(coop_302)
    assert parsed_coop is not None
    assert len(parsed_coop.options) == 6
    assert parsed_coop.picked_states == (0, 0, 0, 0, 0, 0)
    assert parsed_coop.order == ((3, 0xFF), (2, 0xFF), (1, 0xFF), (4, 0xFF))
    assert parsed_coop.event_id == "enemy_initial_10"
    assert parsed_coop.turn_deadline_epoch_s == 1798018576
    assert parsed_coop.phase_deadline_epoch_s == 1798018624

    # 4) s2c:332 与 c2s:331 逐字节解码与非法包拒收
    raw_332 = bytes.fromhex("0304000000006b2b961101")
    rec_332 = parse_decision_pick_s2c_332(raw_332)
    assert rec_332 == DecisionPickReceipt(seat=3, opt_idx=4, next_deadline_epoch_s=1798018577, turn_seq=1)
    rec_332_ff = parse_decision_pick_s2c_332(
        _build_332_payload(seat=1, opt_idx=2, next_deadline_epoch_s=0xFFFFFFFFFFFFFFFF, turn_seq=1)
    )
    assert rec_332_ff == DecisionPickReceipt(seat=1, opt_idx=2, next_deadline_epoch_s=None, turn_seq=1)
    assert parse_decision_pick_s2c_332(raw_332[:-1]) is None
    assert parse_decision_pick_s2c_332(bytes([0, 0]) + b"\x00" * 9) is None
    assert parse_decision_pick_s2c_332(bytes([5, 0]) + b"\x00" * 9) is None
    assert parse_decision_pick_s2c_332(bytes([1, 20]) + b"\x00" * 9) is None

    assert parse_decision_pick_c2s_331(b"\x02") == DecisionPickSubmit(opt_idx=2)
    assert parse_decision_pick_c2s_331(b"") is None
    assert parse_decision_pick_c2s_331(b"\x20") is None

    # 5) 单人端到端流程：300 -> 302:2 -> c2s:331 -> s2c:332 -> 302:3 清空
    cat = StrongholdChessCatalog()
    dec = StrongholdBinaryDecoder(catalog=cat)
    p300_solo = _build_300_payload(
        mode_id="mode_single_20",
        map_id="act3autochess_m01",
        boss_id="boss_1",
        hidden_boss_id="boss_2",
        banned_map={"yanShip": [10]},
        diy_entries=[],
        players=[{"uid": "10001", "seat": 1, "band": "band_amiya", "nick": "Doc", "nick_num": "0001"}],
    )
    ev_s300 = dec.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=300, data=p300_solo, role="battle"))
    assert ev_s300[0][1]["mode_id"] == "mode_single_20"
    assert ev_s300[0][1]["my_seat"] == 1

    ev_s302 = dec.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=302, data=solo_302, role="battle"))
    assert len(ev_s302) == 1 and ev_s302[0][0] == "round_sync"
    sp = ev_s302[0][1]
    assert sp["is_decision_phase"] is True
    assert sp["is_rest_phase"] is False
    assert sp["is_question_round"] is False
    assert sp["my_seat"] == 1
    assert sp["mode_id"] == "mode_single_20"
    assert sp["decision_event_id"] == "enemy_initial_5_s"
    assert sp["decision_options"] == ["enemyeffect_13_5", "enemyeffect_20_6", "enemyeffect_11_4"]
    assert sp["decision_picked"] == {}
    assert sp["decision_order"] == [1]
    assert sp["decision_turn_seq"] == 0
    assert sp["decision_current_seat"] == 1
    assert ev_s302[0][1]["decision_turn_deadline_s"] is None
    assert ev_s302[0][1]["decision_phase_deadline_s"] == 1798006972

    # 决策阶段期间若收到迟到 s2c:354，绝不能误将 is_rest_phase 翻为 True
    late_354 = _build_354_payload(
        ack_seq=99,
        seat=1,
        hp=18,
        round_num=3,
        level=2,
        gold=6,
        price=7,
        offers=[(0, 2, 0, 0)],
        chars=[(101, 0, [])],
        items=[],
        units=[(101, 5, 3, 1, 0)],
        bond_ids=cat.bond_identifiers,
    )
    ev_late_354 = dec.feed_frame(ProtoFrame(ts_ms=2200, dir="s2c", msg=354, data=late_354, role="battle"))
    assert len(ev_late_354) == 1 and ev_late_354[0][0] == "action_ack"
    assert ev_late_354[0][1]["is_rest_phase"] is False
    assert dec.decision_active is True
    probe_state = PacketMatchState()
    probe_state.apply_event(PacketEvent(seq=1, ts=2.0, kind=ev_s302[0][0], payload=ev_s302[0][1]))
    probe_state.apply_event(PacketEvent(seq=2, ts=2.2, kind=ev_late_354[0][0], payload=ev_late_354[0][1]))
    assert probe_state.decision_active is True
    assert probe_state.is_rest_phase is False

    ev_c331 = dec.feed_frame(ProtoFrame(ts_ms=2500, dir="c2s", msg=331, data=b"\x02", role="battle"))
    assert len(ev_c331) == 1 and ev_c331[0][0] == "decision_submit"
    assert ev_c331[0][1]["opt_idx"] == 2
    assert ev_c331[0][1]["oid"] == "enemyeffect_11_4"
    assert ev_c331[0][1]["source_msg"] == 331
    assert ev_c331[0][1]["my_seat"] == 1
    assert ev_c331[0][1]["mode_id"] == "mode_single_20"

    ev_s332 = dec.feed_frame(
        ProtoFrame(
            ts_ms=2600,
            dir="s2c",
            msg=332,
            data=_build_332_payload(seat=1, opt_idx=2, next_deadline_epoch_s=1798006972, turn_seq=1),
            role="battle",
        )
    )
    assert len(ev_s332) == 1 and ev_s332[0][0] == "decision_pick"
    dp = ev_s332[0][1]
    assert dp["seat"] == 1 and dp["opt_idx"] == 2 and dp["turn_seq"] == 1 and dp["source_msg"] == 332
    assert dp["decision_picked"] == {2: 1}
    assert dp["decision_turn_seq"] == 1
    assert dp["decision_current_seat"] is None
    assert dp["decision_completed"] is True
    assert dp["decision_turn_deadline_s"] == 1798006972
    assert dp["decision_phase_deadline_s"] == 1798006972
    assert dp["my_seat"] == 1 and dp["mode_id"] == "mode_single_20"

    # 转 code=3 休整期 -> 活跃决策池清空
    ev_s302_rest = dec.feed_frame(
        ProtoFrame(ts_ms=3000, dir="s2c", msg=302, data=_build_302_payload(receiver_seat=1, code=3, round_num=3), role="battle")
    )
    assert len(ev_s302_rest) == 1 and ev_s302_rest[0][0] == "round_sync"
    assert ev_s302_rest[0][1]["is_decision_phase"] is False
    assert ev_s302_rest[0][1]["is_rest_phase"] is True
    assert ev_s302_rest[0][1]["is_question_round"] is False
    assert ev_s302_rest[0][1]["my_seat"] == 1
    assert ev_s302_rest[0][1]["mode_id"] == "mode_single_20"
    assert dec.decision_active is False
    assert dec.decision_picked == {}
    assert dec.decision_order == []

    # 6) 联机 6 卡轮选推进（order=[3,2,1,4]）+ 全FF deadline 保留原值 + 完成后转 code=3 清空
    dec_coop = StrongholdBinaryDecoder(catalog=cat)
    p300_coop = _build_300_payload(
        mode_id="mode_multi_abyss",
        map_id="act3autochess_m03",
        boss_id="boss_10",
        hidden_boss_id="boss_12",
        banned_map={"yanShip": [10]},
        diy_entries=[],
        players=[
            {"uid": "10001", "seat": 1, "band": "band_amiya", "nick": "P1", "nick_num": "0001"},
            {"uid": "10002", "seat": 2, "band": "band_amiya", "nick": "P2", "nick_num": "0002"},
            {"uid": "10003", "seat": 3, "band": "band_amiya", "nick": "P3", "nick_num": "0003"},
            {"uid": "10004", "seat": 4, "band": "band_amiya", "nick": "P4", "nick_num": "0004"},
        ],
    )
    dec_coop.feed_frame(ProtoFrame(ts_ms=1000, dir="s2c", msg=300, data=p300_coop, role="battle"))
    ev_c302 = dec_coop.feed_frame(ProtoFrame(ts_ms=2000, dir="s2c", msg=302, data=coop_302, role="battle"))
    cp = ev_c302[0][1]
    assert cp["my_seat"] == 1 and cp["mode_id"] == "mode_multi_abyss"
    assert cp["decision_order"] == [3, 2, 1, 4]
    assert cp["decision_current_seat"] == 3
    assert cp["decision_turn_seq"] == 0
    assert cp["decision_picked"] == {}

    steps = [
        (3, 4, 1798018577, 1, 2, False, 1798018577),
        (2, 0, 0xFFFFFFFFFFFFFFFF, 2, 1, False, 1798018577),  # 全FF保留原 turn_deadline
        (1, 2, 1798018595, 3, 4, False, 1798018595),
        (4, 3, 1798018595, 4, None, True, 1798018595),
    ]
    expected_picked: dict[int, int] = {}
    for idx_step, (seat_i, opt_i, dl_i, tseq_i, exp_next, exp_done, exp_dl) in enumerate(steps, start=1):
        evs = dec_coop.feed_frame(
            ProtoFrame(
                ts_ms=2000 + idx_step * 500,
                dir="s2c",
                msg=332,
                data=_build_332_payload(seat=seat_i, opt_idx=opt_i, next_deadline_epoch_s=dl_i, turn_seq=tseq_i),
                role="battle",
            )
        )
        assert len(evs) == 1 and evs[0][0] == "decision_pick"
        expected_picked[opt_i] = seat_i
        p_i = evs[0][1]
        assert p_i["decision_picked"] == expected_picked
        assert p_i["decision_turn_seq"] == tseq_i
        assert p_i["decision_current_seat"] == exp_next
        assert p_i["decision_completed"] is exp_done
        assert p_i["decision_turn_deadline_s"] == exp_dl
        assert p_i["my_seat"] == 1 and p_i["mode_id"] == "mode_multi_abyss"

    # 7) 半途断线重连初始化（picked_states 含 0xFF/席位号 与 order 含已选槽位两种格式）
    mid_302_a = _build_302_decision_payload(
        receiver_seat=1,
        round_num=9,
        options=[("opt_a", 0xFF), ("opt_b", 3), ("opt_c", 0xFF)],
        order=[(3, 0xFF), (1, 0xFF)],
        event_id="bossInitial_6",
        phase_deadline_epoch_s=1798019553,
        turn_deadline_epoch_s=1798019505,
        player_count=2,
    )
    ev_mid_a = dec_coop.feed_frame(ProtoFrame(ts_ms=5000, dir="s2c", msg=302, data=mid_302_a, role="battle"))
    assert ev_mid_a[0][1]["decision_picked"] == {1: 3}
    assert ev_mid_a[0][1]["decision_turn_seq"] == 1
    assert ev_mid_a[0][1]["decision_current_seat"] == 1

    mid_302_b = _build_302_decision_payload(
        receiver_seat=1,
        round_num=11,
        options=[("opt_0", 0), ("opt_1", 0), ("opt_2", 0), ("opt_3", 0), ("opt_4", 0), ("opt_5", 0)],
        order=[(3, 4), (2, 0), (1, 0xFF), (4, 0xFF)],
        event_id="bounty_hunter_14",
        phase_deadline_epoch_s=1798020104,
        turn_deadline_epoch_s=1798020056,
        player_count=4,
    )
    ev_mid_b = dec_coop.feed_frame(ProtoFrame(ts_ms=6000, dir="s2c", msg=302, data=mid_302_b, role="battle"))
    assert ev_mid_b[0][1]["decision_picked"] == {4: 3, 0: 2}
    assert ev_mid_b[0][1]["decision_turn_seq"] == 2
    assert ev_mid_b[0][1]["decision_current_seat"] == 1

    # 8) s2c:310 切入战斗(state=4)、新对局 s2c:300 与 reset 均清空活跃决策池
    p310_battle = struct.pack("!H", 1) + struct.pack("!BBBBHBBBB4s", 1, 0, 0, 3, 20, 4, 0, 0, 0, b"\x00" * 4)
    ev_b310 = dec_coop.feed_frame(ProtoFrame(ts_ms=7000, dir="s2c", msg=310, data=p310_battle, role="battle"))
    assert ev_b310[0][1]["is_decision_phase"] is False
    assert ev_b310[0][1]["is_battle"] is True
    assert ev_b310[0][1]["my_seat"] == 1 and ev_b310[0][1]["mode_id"] == "mode_multi_abyss"
    assert dec_coop.decision_active is False

    dec_coop.feed_frame(ProtoFrame(ts_ms=8000, dir="s2c", msg=302, data=coop_302, role="battle"))
    assert dec_coop.decision_active is True
    dec_coop.feed_frame(ProtoFrame(ts_ms=8100, dir="s2c", msg=300, data=p300_coop, role="battle"))
    assert dec_coop.decision_active is False

    dec_coop.feed_frame(ProtoFrame(ts_ms=8200, dir="s2c", msg=302, data=coop_302, role="battle"))
    assert dec_coop.decision_active is True
    dec_coop.reset()
    assert dec_coop.decision_active is False and dec_coop.decision_options == []
