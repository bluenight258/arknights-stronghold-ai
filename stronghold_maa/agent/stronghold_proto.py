"""
===============================================================================
《明日方舟》卫戍协议真实二进制协议解码器与流式 pcapng 尾随读取器（stronghold_proto.py）
===============================================================================
版权与上游致谢（GPL-3.0-or-later）：
  本模块的链路层拆包、pcapng 增量尾随、TCP 乱序重组、本地回环代理剥壳与卫戍协议
  （act3autochess）二进制帧解析逻辑，基于并致谢上游开源项目
  `c-x-b/arknights-live`（GPL-3.0-or-later，参考 `src/engine/*` 与 `src/live/*`）。

安全与设计边界：
  1. 严格纯被动只读解码，仅处理抓包文件与被动旁路 TCP 分段，绝不接触游戏进程内存或执行任何注入操作。
  2. 坐标系与朝向经实机与 `garrison_maps.json` 核验对齐：
     - 场上干员（`u.x >= 2 and u.y >= 3`）：`col = u.y - 3`（0–6），`row = 5 - u.x`（0–3）；
     - 朝向枚举：`{0: "up", 1: "right", 2: "down", 3: "left"}`；
     - 商店卡位（`o.index` 右起 0..5，装备在最左最大索引）：屏幕左起 `slot = 5 - o.index`（1 本占 2–5、2–3 本占 1–5、4–6 本占 0–5、三选一占 3–5）；
     - `u.f == 3` 为召唤物/装置（场上进入 `summons`，场下占整备席位 `slot = 9 + u.y`）；
     - `u.f == 1` 为装备袋（右起 0..-4 -> 屏幕左起 `slot = 4 + u.y`，4 为最右首发槽）；
     - 其余场下（`u.x < 1 or u.y < 1`）为整备席干员（右起 0..-9 -> 屏幕左起 `slot = 9 + u.y`，9 为最右首发槽）。
  3. 输出标准 `(kind, payload, ts)` 严格对齐 `PacketMatchState` 事件契约：
     `round_sync` / `shop_sync` / `bench_sync` / `board_sync` / `equip_sync` /
     `ban_sync` / `battle_start` / `battle_result` / `action_ack` /
     `decision_pick` / `decision_submit`。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
import time
from typing import Any

# ── 端口、链路层与协议常量 ────────────────────────────────────────────────────

DEFAULT_ROOM_PORTS: frozenset[int] = frozenset(range(6000, 6010))
DEFAULT_BATTLE_PORTS: frozenset[int] = frozenset(range(6100, 6110))
DEFAULT_ROOM_PORTS_SPEC: str = "6000-6009"
DEFAULT_BATTLE_PORTS_SPEC: str = "6100-6109"
DEFAULT_CAPTURE_PORTS_SPEC: str = "6000-6009,6100-6109"

MAX_FRAME_LEN: int = 65536
MAX_PENDING_SEGMENTS: int = 96
MAX_PENDING_BYTES: int = 512 * 1024
MAX_PENDING_FRAMES: int = 128
MAX_HTTP_HEADER_BYTES: int = 4096
MAX_UNKNOWN_PREFIX_SCAN: int = 256
MAX_UNKNOWN_DETECT_BYTES: int = 2048
MAX_TRACKED_PROXY_CONNS: int = 256

LINKTYPE_NULL: int = 0
LINKTYPE_ETHERNET: int = 1
LINKTYPE_PPP: int = 9
LINKTYPE_RAW_ALT: int = 12
LINKTYPE_RAW: int = 101
LINKTYPE_LOOP: int = 108
LINKTYPE_LINUX_SLL: int = 113
LINKTYPE_IPV4: int = 228
LINKTYPE_LINUX_SLL2: int = 276

_PCAPNG_SHB: int = 0x0A0D0D0A
_PCAPNG_IDB: int = 0x00000001
_PCAPNG_SPB: int = 0x00000003
_PCAPNG_EPB: int = 0x00000006
_PCAPNG_BYTE_ORDER_MAGIC: int = 0x1A2B3C4D

PROTO_FACING_MAP: dict[int, str] = {
    0: "up",
    1: "right",
    2: "down",
    3: "left",
}
FACING_MAP: dict[int, str] = PROTO_FACING_MAP

_GAME_PHASE_BY_CODE: dict[int, str] = {
    2: "prep",
    3: "prep",
    4: "battle",
    5: "assist",
    6: "battle",
    7: "result",
    8: "result",
    100: "waiting",
    101: "prep",
    102: "prep",
    103: "prep",
    104: "battle",
}

KNOWN_C2S_MSGS: frozenset[int] = frozenset(
    {
        1, 5,
        303, 307, 311, 313, 315, 317, 319, 321, 323, 325, 327,
        331, 333, 335, 337, 339, 341, 355, 357, 367, 369, 371, 372, 376, 378,
        603, 807, 809, 829, 831,
    }
)

KNOWN_S2C_MSGS: frozenset[int] = frozenset(
    {
        2, 6, 110,
        300, 302, 306, 310, 320, 328, 332, 344, 348, 354, 362, 364, 366, 379,
        604, 618, 802, 804, 810, 830, 832,
    }
)

_C2S_ACTION_LABELS: dict[int, str] = {
    315: "refresh",
    317: "buy",
    319: "freeze",
    321: "upgrade",
    323: "equip",
    325: "sell",
    327: "layout",
    376: "command",
}

_DEFAULT_PROTO_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "stronghold_proto"

# 预编译正则
_RE_MODE_ID = re.compile(r"^mode_[a-z0-9_]+$")
_RE_MAP_ID = re.compile(r"^act\d+autochess_m\d{2,}$")
_RE_ACT_AUTOCHESS_PREFIX = re.compile(r"^act\d+autochess_", re.IGNORECASE)
_RE_BOSS_ID = re.compile(r"^boss_\d+$")
_RE_BOND_SHIP = re.compile(r"^[a-zA-Z]+Ship$")
_RE_BAND_ID = re.compile(r"^band_[a-z0-9_]+$")
_RE_BAND_SEARCH = re.compile(r"band_[a-z0-9_]+")
_RE_CHAR_ID = re.compile(r"^char_\d+_[0-9a-z_]+$")
_RE_DIY_KEY = re.compile(r"chess_char_(\d+)_diy(\d+)_a")
_RE_DIY_ANY = re.compile(r"chess_char_(\d+)_diy(\d+)")
_RE_CHESS_TIER = re.compile(r"^chess_(?:char|item)_(\d+)_")
_RE_BATTLE_ADDR = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}:61\d\d\b")
_RE_UID_DIGITS = re.compile(r"\d{4,16}")
_RE_NICK_NUM = re.compile(r"^\d{1,6}$")
_RE_NAMECARD = re.compile(r"^nc_[a-zA-Z0-9_]+$")
_RE_ASCII_IDENT = re.compile(r"^[a-zA-Z0-9_]+$")
_RE_WAVE_ENEMY = re.compile(r"enemy_[0-9][0-9a-z_]*")
_RE_ENEMY_ID = re.compile(r"^enemy_[0-9a-z_]+$")
_RE_CMD_TOKEN = re.compile(r"aceffect_band_[0-9a-z_]+")
_RE_ENEMY_EFFECT_TOKEN = re.compile(r"aceffect_enemy_[0-9a-z_]+")
_RE_ENEMY_EFFECT_TOKEN_BYTES = re.compile(rb"aceffect_enemy_[0-9a-z_]+")
_RE_HTTP_PLAIN = re.compile(r"^(?:GET |POST |PUT |HEAD |DELETE |OPTIONS |PATCH |PRI \*)")
_RE_HTTP_CONNECT = re.compile(r"^CONNECT\s+\S+:(\d+)\s+HTTP/1\.[01]$", re.IGNORECASE)
_RE_HTTP_2XX = re.compile(r"^HTTP/1\.[01]\s+2\d\d\b")
_RE_300_HINT = re.compile(r"(?:chess_|char_|act\d|band_|m0\d|m1\d)")


# ── 工具与端口规格函数 ────────────────────────────────────────────────────────

def parse_ports_spec(
    spec: int | str | Iterable[int] | None,
    *,
    default: frozenset[int] = DEFAULT_BATTLE_PORTS,
) -> frozenset[int]:
    """将端口规格（单端口、区间字符串或可迭代集合）解析为去重端口集合。"""
    if spec is None:
        return frozenset(default)
    if isinstance(spec, int) and not isinstance(spec, bool):
        if not (1 <= spec <= 65535):
            raise ValueError(f"非法端口: {spec}")
        return frozenset((spec,))
    out: set[int] = set()
    if isinstance(spec, str):
        for raw in spec.split(","):
            part = raw.strip()
            if not part:
                continue
            m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a < 1 or b > 65535 or a > b:
                    raise ValueError(f"非法端口区间: {part}")
                out.update(range(a, b + 1))
            elif part.isdigit():
                p = int(part)
                if not (1 <= p <= 65535):
                    raise ValueError(f"非法端口: {part}")
                out.add(p)
            else:
                raise ValueError(f"无法解析端口规格: {part}")
    else:
        for p in spec:
            if isinstance(p, bool) or not isinstance(p, int) or not (1 <= p <= 65535):
                raise ValueError(f"非法端口: {p}")
            out.add(p)
    if not out:
        raise ValueError("端口集合不能为空")
    return frozenset(out)


def format_ports_spec(spec: int | str | Iterable[int] | None) -> str:
    """将端口集合压缩为紧凑区间字符串（例如 6000-6009,6100-6109）。"""
    ports = sorted(parse_ports_spec(spec))
    parts: list[str] = []
    start = prev = ports[0]
    for p in ports[1:]:
        if p == prev + 1:
            prev = p
        else:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = p
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def is_loopback_ip(ip: str) -> bool:
    return ip == "127.0.0.1" or ip.startswith("127.")


def proto_xy_to_col_row(x: int, y: int) -> tuple[int, int] | None:
    """将卫戍协议场上坐标 (x, y) 转换为 7x4 棋盘 (col, row)。"""
    if x < 2 or y < 3:
        return None
    col = y - 3
    row = 5 - x
    if 0 <= col <= 6 and 0 <= row <= 3:
        return col, row
    return None


def proto_dir_to_facing(direction: int) -> str:
    """将协议朝向枚举 {0:up, 1:right, 2:down, 3:left} 转为标准字符串。"""
    return PROTO_FACING_MAP.get(int(direction), "right")


def is_coupon_offer(cards: list[dict[str, Any]]) -> bool:
    """精锐一次性促销券先给六件，首次领取后可剩五件，保留真实空格。"""
    return (len(cards) in (5, 6)
            and all(isinstance(c, dict) and c.get("kind") == "equipment"
                    and type(c.get("slot")) is int and 0 <= c["slot"] < 6
                    and isinstance(c.get("name"), str) and c["name"].strip()
                    and type(c.get("price")) is int and c["price"] == 0
                    and not any(c.get(k) for k in ("locked", "bought", "uncertain"))
                    for c in cards)
            and len({c["slot"] for c in cards}) == len(cards))


def proto_shop_slot_to_screen(proto_index: int) -> int | None:
    """将协议商店卡位（右起 0..5，装备在最大索引）转为屏幕左起物理槽位 0..5（右对齐，装备在 6-width）。"""
    idx = int(proto_index)
    if 0 <= idx <= 5:
        return 5 - idx
    return None


def proto_bench_y_to_screen(proto_y: int) -> int | None:
    """将协议整备区 y（右起 0, -1, -2..）转为屏幕左起物理槽位 0..9（9=最右首发槽）。"""
    raw = -int(proto_y)
    if 0 <= raw < 10:
        return 9 - raw
    return None


def proto_equip_y_to_screen(proto_y: int) -> int | None:
    """将协议装备袋 y（右起 0, -1..）转为屏幕左起物理槽位 0..4（4=最右首发槽）。"""
    raw = -int(proto_y)
    if 0 <= raw < 5:
        return 4 - raw
    return None


def _u16(buf: bytes | memoryview, off: int) -> int:
    return struct.unpack_from("!H", buf, off)[0]


def _i16(buf: bytes | memoryview, off: int) -> int:
    return struct.unpack_from("!h", buf, off)[0]


def _u32(buf: bytes | memoryview, off: int) -> int:
    return struct.unpack_from("!I", buf, off)[0]


def _u64(buf: bytes | memoryview, off: int) -> int:
    return struct.unpack_from("!Q", buf, off)[0]


def _read_utf8_str(buf: bytes, off: int, max_len: int = 256) -> tuple[str, int] | None:
    if off < 0 or off + 2 > len(buf):
        return None
    length = _u16(buf, off)
    if length > max_len or off + 2 + length > len(buf):
        return None
    try:
        text = buf[off + 2 : off + 2 + length].decode("utf-8", errors="replace")
    except Exception:
        return None
    return text, off + 2 + length


def _slots_for_level(level: int | None) -> int:
    lv = int(level) if level is not None else 1
    if lv >= 4:
        return 6
    if lv >= 2:
        return 5
    return 4


# ── 核心数据结构 ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RawPcapPacket:
    ts: float
    linktype: int
    data: bytes


@dataclass(frozen=True)
class TcpSegment:
    ts: float
    src: str
    dst: str
    sport: int
    dport: int
    seq: int
    flags: int
    payload: bytes
    linktype: int = LINKTYPE_ETHERNET


@dataclass(frozen=True)
class ProtoFrame:
    ts_ms: int
    dir: str
    msg: int
    data: bytes
    role: str = "battle"
    flow: str = ""


@dataclass(frozen=True)
class FlowEvent:
    ts_ms: int
    flow: str
    dir: str
    kind: str
    role: str = "battle"


@dataclass(frozen=True)
class RosterChar:
    entity_id: int
    chess: int
    equips: tuple[int, ...] = ()


@dataclass(frozen=True)
class RosterItem:
    entity_id: int
    chess: int


@dataclass(frozen=True)
class Roster:
    chars: tuple[RosterChar, ...]
    items: tuple[RosterItem, ...]
    start: int
    end: int
    unknown_char_ids: tuple[int, ...] = ()
    unknown_item_ids: tuple[int, ...] = ()


def _single_equipped_item(before: Roster | None, after: Roster | None) -> tuple[int, int] | None:
    """Return the loose item and wearer IDs only for a single unambiguous transfer."""
    if (not before or not after or before.unknown_char_ids or after.unknown_char_ids
            or before.unknown_item_ids or after.unknown_item_ids
            or len(before.chars) != len(after.chars) or len(before.items) != len(after.items)
            or set(before.items) != set(after.items)):
        return None
    prior = {u.entity_id: u for u in before.chars}
    items = {item.entity_id for item in before.items}
    ids = items | prior.keys()
    if (len(ids) != len(before.chars) + len(before.items) or any(uid <= 0 for uid in ids)
            or prior.keys() != {u.entity_id for u in after.chars}):
        return None
    changed = [u for u in after.chars if prior[u.entity_id] != u]
    if len(changed) != 1:
        return None
    new = changed[0]
    old = prior[new.entity_id]
    if new.chess != old.chess or not new.equips or new.equips[:-1] != old.equips:
        return None
    bound = [uid for u in after.chars for uid in u.equips]
    if len(set(bound)) != len(bound) or not items.issuperset(bound):
        return None
    return new.equips[-1], new.entity_id


def _single_removed_item(before: Roster | None, after: Roster | None) -> int | None:
    """Identify a single removed loose item, even if a hidden item fills its slot."""
    if (not before or not after or len(before.items) != len(after.items) + 1
            or before.unknown_item_ids or after.unknown_item_ids
            or before.unknown_char_ids or after.unknown_char_ids
            or len(before.chars) != len(after.chars) or set(before.chars) != set(after.chars)):
        return None
    ids = {x.entity_id for x in before.chars + before.items}
    if len(ids) != len(before.chars) + len(before.items) or any(i <= 0 for i in ids):
        return None
    removed = set(before.items) - set(after.items)
    if len(removed) != 1:
        return None
    uid = removed.pop().entity_id
    return None if any(uid in ch.equips for ch in before.chars) else uid


@dataclass(frozen=True)
class Offer:
    index: int
    price: int
    chess: int
    flag: int


@dataclass(frozen=True)
class UnitPos:
    e: int
    x: int
    y: int
    d: int
    f: int


@dataclass(frozen=True)
class SegHead:
    shelf: int
    seat: int
    hp: int
    round: int
    level: int
    gold: int
    price: int


@dataclass(frozen=True)
class TeamSeg:
    offset: int
    chars: tuple[RosterChar, ...]
    items: tuple[RosterItem, ...]
    units: tuple[UnitPos, ...]
    end: int
    head: SegHead | None = None
    unknown_char_ids: tuple[int, ...] = ()
    unknown_item_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class BondState:
    identifier: int
    stack_count: int
    char_count: int
    active: bool


@dataclass(frozen=True)
class BondTable:
    start: int
    end: int
    rows: tuple[BondState, ...]
    unknown_identifiers: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlayerBondTable:
    seat: int
    table: BondTable
    shelf: int | None = None


@dataclass(frozen=True)
class LayoutReceipt:
    seat: int
    units: tuple[UnitPos, ...]
    rows: tuple[BondState, ...]
    unknown_identifiers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExtraEnemyEntry:
    effect_inst_id: int
    id: str
    count: int
    reward: int


@dataclass(frozen=True)
class BanPoolSetData:
    index: int
    banned_bonds: tuple[str, ...]
    banned_map: dict[str, list[int]]


@dataclass(frozen=True)
class RoomBanPoolData:
    state: int
    mode_id: str
    battle_addr: str | None
    sets: tuple[BanPoolSetData, ...]


@dataclass(frozen=True)
class ChessHeader:
    mode_id: str
    map_id: str
    boss_id: str | None = None
    hidden_boss_id: str | None = None


@dataclass(frozen=True)
class ChessBanPoolData:
    banned_bonds: tuple[str, ...]
    banned_map: dict[str, list[int]]


@dataclass(frozen=True)
class ChessPlayerProfile:
    seat: int
    uid: str
    nick: str
    nick_num: str
    avatar_type: str
    avatar_id: str
    assistant_char_id: str
    namecard_id: str
    initial_band_id: str


@dataclass(frozen=True)
class ChessOperatorLoadout:
    chess_id: str
    char_id: str
    tmpl_id: str
    cultivate_effect_id: str
    current_equip: str
    skin_id: str
    char_type: int
    potential_rank: int
    skill_index: int
    bond_list: tuple[str, ...]


@dataclass(frozen=True)
class ChessPlayerLoadouts:
    seat: int
    uid: str
    entries: tuple[ChessOperatorLoadout, ...]


@dataclass(frozen=True)
class GamePhaseInfo:
    round: int
    code: int
    phase: str


@dataclass(frozen=True)
class DecisionHeader:
    options: tuple[str, ...]
    event_id: str | None = None
    picked_states: tuple[int, ...] = ()
    order: tuple[tuple[int, int], ...] = ()
    turn_deadline_epoch_s: int | None = None
    phase_deadline_epoch_s: int | None = None


@dataclass(frozen=True)
class DecisionPickReceipt:
    seat: int
    opt_idx: int
    next_deadline_epoch_s: int | None
    turn_seq: int


@dataclass(frozen=True)
class DecisionPickSubmit:
    opt_idx: int


@dataclass(frozen=True)
class WaveEntry:
    id: str
    count: int
    index: int
    round: int


@dataclass(frozen=True)
class SpawnPlanEntry:
    id: str
    count: int
    index: int
    round: int
    enemy_type: int


@dataclass(frozen=True)
class CommandToken:
    id: str
    at: int
    cost: int
    used: int
    limit: int
    complete: bool = True


@dataclass(frozen=True)
class PlayerStateRecord:
    seat: int
    level: int
    hp: int
    state: int
    perfect_win_streak: int
    win_streak: int
    lose_streak: int


@dataclass(frozen=True)
class RoundResultInfo:
    round: int
    kills: int
    survivors: int


# ── 链路层与 IPv4/TCP 解析 ────────────────────────────────────────────────────

def extract_l3(linktype: int, pkt: bytes) -> bytes | None:
    """剥离链路层头部（NULL/ETHERNET+VLAN+PPPoE/PPP/RAW/SLL/SLL2），返回 IPv4 载荷。"""
    if not pkt:
        return None
    if linktype == LINKTYPE_ETHERNET:
        if len(pkt) < 14:
            return None
        etype = struct.unpack_from("!H", pkt, 12)[0]
        off = 14
        while etype in (0x8100, 0x88A8) and len(pkt) >= off + 4:
            etype = struct.unpack_from("!H", pkt, off + 2)[0]
            off += 4
        if etype == 0x8864:
            # PPPoE Session (RFC 2516): 6B head [0x11, 0x00, sid:u16, len:u16] + 2B PPP proto
            if len(pkt) < off + 8 or pkt[off] != 0x11 or pkt[off + 1] != 0x00:
                return None
            ppp_proto = struct.unpack_from("!H", pkt, off + 6)[0]
            if ppp_proto == 0x0021:
                return pkt[off + 8 :]
            if pkt[off + 6] == 0x21:
                return pkt[off + 7 :]
            return None
        if etype == 0x0800:
            return pkt[off:]
        return None
    if linktype in (LINKTYPE_NULL, LINKTYPE_LOOP):
        if len(pkt) < 4:
            return None
        af_le = struct.unpack_from("<I", pkt, 0)[0]
        af_be = struct.unpack_from(">I", pkt, 0)[0]
        return pkt[4:] if (af_le == 2 or af_be == 2) else None
    if linktype == LINKTYPE_PPP:
        if len(pkt) >= 4 and pkt[0] == 0xFF and pkt[1] == 0x03 and struct.unpack_from("!H", pkt, 2)[0] == 0x0021:
            return pkt[4:]
        if len(pkt) >= 2 and struct.unpack_from("!H", pkt, 0)[0] == 0x0021:
            return pkt[2:]
        if len(pkt) >= 1 and pkt[0] == 0x21:
            return pkt[1:]
        return None
    if linktype in (LINKTYPE_RAW, LINKTYPE_RAW_ALT, LINKTYPE_IPV4):
        return pkt
    if linktype == LINKTYPE_LINUX_SLL:
        if len(pkt) < 16:
            return None
        proto = struct.unpack_from("!H", pkt, 14)[0]
        return pkt[16:] if proto == 0x0800 else None
    if linktype == LINKTYPE_LINUX_SLL2:
        if len(pkt) < 20:
            return None
        proto = struct.unpack_from("!H", pkt, 0)[0]
        return pkt[20:] if proto == 0x0800 else None
    return None


def extract_tcp_segment(pkt: bytes, linktype: int, ts: float = 0.0) -> TcpSegment | None:
    """从原始链路帧提取 IPv4 TCP 分段。"""
    ip = extract_l3(linktype, pkt)
    if not ip or len(ip) < 20:
        return None
    if (ip[0] >> 4) != 4:
        return None
    ihl = (ip[0] & 0x0F) * 4
    if ihl < 20 or ihl > len(ip):
        return None
    if ip[9] != 6:
        return None
    total = struct.unpack_from("!H", ip, 2)[0]
    ip_end = min(len(ip), total) if total >= ihl else len(ip)
    tcp = ip[ihl:ip_end]
    if len(tcp) < 20:
        return None
    sport, dport, seq = struct.unpack_from("!HHI", tcp, 0)
    doff = ((tcp[12] >> 4) & 0x0F) * 4
    if doff < 20 or doff > len(tcp):
        return None
    flags = tcp[13]
    src = f"{ip[12]}.{ip[13]}.{ip[14]}.{ip[15]}"
    dst = f"{ip[16]}.{ip[17]}.{ip[18]}.{ip[19]}"
    return TcpSegment(
        ts=float(ts),
        src=src,
        dst=dst,
        sport=sport,
        dport=dport,
        seq=seq,
        flags=flags,
        payload=bytes(tcp[doff:]),
        linktype=linktype,
    )


# ── 增量 pcapng / 离线 pcap 尾随读取器 ────────────────────────────────────────

class PcapngTailReader:
    """
    流式增量尾随读取 `.pcapng`（IDB/EPB/SPB，逐接口维护 linktype 与时间精度，容忍正在写入的半块）
    及标准离线 `.pcap`（微秒/纳秒、小端/大端）。
    """

    def __init__(self, path: Path | str, *, max_chunk_bytes: int = 64 * 1024 * 1024) -> None:
        self.path = Path(path)
        self._max_chunk_bytes = max(65536, int(max_chunk_bytes))
        self._offset: int = 0
        self._format: str | None = None
        self._endian: str = "<"
        self._pcap_nano: bool = False
        self._pcap_linktype: int = LINKTYPE_ETHERNET
        self._interfaces: list[tuple[int, float, int]] = []  # (linktype, ts_res, snap_len)
        self.last_permission_error: str = ""

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def format_kind(self) -> str | None:
        return self._format

    def reset(self) -> None:
        self._offset = 0
        self._format = None
        self._endian = "<"
        self._pcap_nano = False
        self._pcap_linktype = LINKTYPE_ETHERNET
        self._interfaces.clear()

    def poll_packets(self) -> list[RawPcapPacket]:
        """读取自上次调用以来新增的完整原始包；半块保留待下次续读。"""
        try:
            st = self.path.stat()
        except OSError:
            return []
        size = st.st_size
        if size < self._offset:
            # 文件被截断或轮转，重新从头读取
            self.reset()
        if size <= self._offset:
            return []

        packets: list[RawPcapPacket] = []
        try:
            with self.path.open("rb") as fp:
                self.last_permission_error = ""
                while self._offset < size:
                    want = min(size - self._offset, self._max_chunk_bytes)
                    fp.seek(self._offset)
                    chunk = fp.read(want)
                    if not chunk:
                        break
                    consumed, batch = self._consume(chunk)
                    packets.extend(batch)
                    if consumed <= 0:
                        break
                    self._offset += consumed
        except PermissionError as exc:
            self.last_permission_error = f"无权读取实时抓包流（{self.path}）: {exc}"
            return packets
        except OSError:
            return packets
        return packets

    def poll_tcp_segments(self) -> list[TcpSegment]:
        """读取新增完整包并解析为 IPv4 TCP 分段列表。"""
        out: list[TcpSegment] = []
        for pkt in self.poll_packets():
            seg = extract_tcp_segment(pkt.data, pkt.linktype, pkt.ts)
            if seg is not None:
                out.append(seg)
        return out

    def _detect_format(self, buf: bytes) -> tuple[int, bool]:
        """返回 (已消费头部字节数, 是否已识别)。"""
        if len(buf) < 4:
            return 0, False
        magic_le = struct.unpack_from("<I", buf, 0)[0]
        magic_be = struct.unpack_from(">I", buf, 0)[0]
        if magic_le == _PCAPNG_SHB:
            self._format = "pcapng"
            return 0, True
        if magic_le in (0xA1B2C3D4, 0xA1B23C4D) or magic_be in (0xA1B2C3D4, 0xA1B23C4D):
            if len(buf) < 24:
                return 0, False
            is_le = magic_le in (0xA1B2C3D4, 0xA1B23C4D)
            self._endian = "<" if is_le else ">"
            self._pcap_nano = (magic_le == 0xA1B23C4D) or (magic_be == 0xA1B23C4D)
            _m, _maj, _min, _tz, _sig, _snap, lt = struct.unpack_from(f"{self._endian}IHHiIII", buf, 0)
            self._pcap_linktype = int(lt)
            self._format = "pcap"
            return 24, True
        return 0, False

    def _consume(self, buf: bytes) -> tuple[int, list[RawPcapPacket]]:
        off = 0
        if self._format is None:
            hdr_used, detected = self._detect_format(buf)
            if not detected:
                return 0, []
            off += hdr_used

        if self._format == "pcap":
            pkts: list[RawPcapPacket] = []
            denom = 1_000_000_000.0 if self._pcap_nano else 1_000_000.0
            while off + 16 <= len(buf):
                ts_sec, ts_sub, incl_len, _orig_len = struct.unpack_from(f"{self._endian}IIII", buf, off)
                if off + 16 + incl_len > len(buf):
                    break
                ts = float(ts_sec) + float(ts_sub) / denom
                data = bytes(buf[off + 16 : off + 16 + incl_len])
                pkts.append(RawPcapPacket(ts=ts, linktype=self._pcap_linktype, data=data))
                off += 16 + incl_len
            return off, pkts

        # pcapng 块流解析
        pkts = []
        while off + 12 <= len(buf):
            btype_le = struct.unpack_from("<I", buf, off)[0]
            if btype_le == _PCAPNG_SHB:
                bo_le = struct.unpack_from("<I", buf, off + 8)[0]
                bo_be = struct.unpack_from(">I", buf, off + 8)[0]
                if bo_le == _PCAPNG_BYTE_ORDER_MAGIC:
                    self._endian = "<"
                elif bo_be == _PCAPNG_BYTE_ORDER_MAGIC:
                    self._endian = ">"
                else:
                    break
                btype = _PCAPNG_SHB
                min_len = 28
            else:
                btype = struct.unpack_from(f"{self._endian}I", buf, off)[0]
                min_len = 12

            blen = struct.unpack_from(f"{self._endian}I", buf, off + 4)[0]
            if blen < min_len or (blen % 4) != 0 or off + blen > len(buf):
                break
            tail_len = struct.unpack_from(f"{self._endian}I", buf, off + blen - 4)[0]
            if tail_len != blen:
                break

            body = buf[off + 8 : off + blen - 4]
            if btype == _PCAPNG_SHB:
                self._interfaces.clear()
            elif btype == _PCAPNG_IDB and len(body) >= 8:
                lt, _resv, snap_len = struct.unpack_from(f"{self._endian}HHI", body, 0)
                ts_res = 1_000_000.0
                opt_pos = 8
                while opt_pos + 4 <= len(body):
                    ocode, olen = struct.unpack_from(f"{self._endian}HH", body, opt_pos)
                    opt_pos += 4
                    if ocode == 0:
                        break
                    if opt_pos + olen > len(body):
                        break
                    if ocode == 9 and olen >= 1:
                        v = body[opt_pos]
                        ts_res = float(2 ** (v & 0x7F)) if (v & 0x80) else float(10 ** v)
                        break
                    opt_pos += ((olen + 3) // 4) * 4
                self._interfaces.append((int(lt), ts_res, int(snap_len)))
            elif btype == _PCAPNG_EPB and len(body) >= 20:
                iface, ts_h, ts_l, cap_len, _orig_len = struct.unpack_from(f"{self._endian}IIIII", body, 0)
                if iface < len(self._interfaces):
                    lt, ts_res, _snap = self._interfaces[iface]
                else:
                    lt, ts_res = LINKTYPE_ETHERNET, 1_000_000.0
                if 20 + cap_len <= len(body):
                    ts = float((ts_h << 32) | ts_l) / ts_res
                    pkts.append(RawPcapPacket(ts=ts, linktype=lt, data=bytes(body[20 : 20 + cap_len])))
            elif btype == _PCAPNG_SPB and len(body) >= 4:
                orig_len = struct.unpack_from(f"{self._endian}I", body, 0)[0]
                if self._interfaces:
                    lt, _ts_res, snap_len = self._interfaces[0]
                else:
                    lt, snap_len = LINKTYPE_ETHERNET, 0
                avail = len(body) - 4
                cap_len = min(orig_len, avail)
                if snap_len > 0:
                    cap_len = min(cap_len, snap_len)
                pkts.append(RawPcapPacket(ts=time.time(), linktype=lt, data=bytes(body[4 : 4 + cap_len])))

            off += blen
        return off, pkts


def read_pcap_tcp_segments(path: Path | str) -> list[TcpSegment]:
    """一次性读取 `.pcap` / `.pcapng` 文件中的全部 IPv4 TCP 分段。"""
    return PcapngTailReader(path).poll_tcp_segments()


# ── 协议方向、角色分类与代理剥壳辅助 ─────────────────────────────────────────

def infer_arknights_msg_dir(msg: int) -> str | None:
    if msg in KNOWN_C2S_MSGS:
        return "c2s"
    if msg in KNOWN_S2C_MSGS:
        return "s2c"
    if 300 <= msg <= 399:
        return "c2s" if (msg & 1) == 1 else "s2c"
    if (600 <= msg <= 699) or (800 <= msg <= 899):
        return "c2s" if (msg & 1) == 1 else "s2c"
    return None


def classify_arknights_msg_role(msg: int) -> str | None:
    if msg in (1, 2, 5, 6):
        return "shared"
    if msg == 110 or (300 <= msg <= 399):
        return "battle"
    if (600 <= msg <= 699) or (800 <= msg <= 899):
        return "room"
    return None


def is_plausible_arknights_header(msg: int, length: int, expected_dir: str | None = None) -> bool:
    if length < 0 or length > MAX_FRAME_LEN:
        return False
    role = classify_arknights_msg_role(msg)
    if role is None:
        return False
    if expected_dir is not None:
        inferred = infer_arknights_msg_dir(msg)
        if inferred is not None and inferred != expected_dir:
            return False
    if msg in (1, 2):
        return 4 <= length <= 64
    if msg in (5, 6):
        return 4 <= length <= 1024
    if msg == 300:
        return 8 <= length <= MAX_FRAME_LEN
    if msg in (302, 306, 310):
        return 4 <= length <= MAX_FRAME_LEN
    return True


def _is_obvious_tls_start(buf: bytes | bytearray) -> bool:
    return len(buf) >= 3 and buf[0] in (0x14, 0x15, 0x16, 0x17) and buf[1] == 0x03 and buf[2] <= 0x04


def _is_obvious_plain_http_start(buf: bytes | bytearray) -> bool:
    if len(buf) < 4:
        return False
    head = bytes(buf[: min(len(buf), 8)]).decode("latin-1")
    return bool(_RE_HTTP_PLAIN.match(head))


def _is_http_connect_request_start(buf: bytes | bytearray) -> bool:
    if len(buf) < 4:
        return False
    head = bytes(buf[: min(len(buf), 8)]).decode("latin-1")
    return "CONNECT ".startswith(head) or head.startswith("CONNECT ")


def _is_http_response_start(buf: bytes | bytearray) -> bool:
    if len(buf) < 4:
        return False
    head = bytes(buf[: min(len(buf), 7)]).decode("latin-1")
    return "HTTP/1.".startswith(head) or head.startswith("HTTP/1.")


def _parse_socks5_address_len(buf: bytes | bytearray, atyp_off: int) -> tuple[str, int, int]:
    """返回 (status, total_len, port)，status 为 'ok' | 'incomplete' | 'invalid'。"""
    if len(buf) <= atyp_off:
        return "incomplete", 0, 0
    atyp = buf[atyp_off]
    if atyp == 1:  # IPv4
        end = atyp_off + 1 + 4 + 2
        if len(buf) < end:
            return "incomplete", 0, 0
        return "ok", end, struct.unpack_from("!H", buf, atyp_off + 5)[0]
    if atyp == 3:  # Domain
        if len(buf) < atyp_off + 2:
            return "incomplete", 0, 0
        dlen = buf[atyp_off + 1]
        end = atyp_off + 2 + dlen + 2
        if len(buf) < end:
            return "incomplete", 0, 0
        return "ok", end, struct.unpack_from("!H", buf, end - 2)[0]
    if atyp == 4:  # IPv6
        end = atyp_off + 1 + 16 + 2
        if len(buf) < end:
            return "incomplete", 0, 0
        return "ok", end, struct.unpack_from("!H", buf, atyp_off + 17)[0]
    return "invalid", 0, 0


def _parse_http_connect_target_port(header_text: str) -> int | None:
    first_line = header_text.split("\r\n", 1)[0]
    m = _RE_HTTP_CONNECT.match(first_line)
    if not m:
        return None
    p = int(m.group(1))
    return p if 1 <= p <= 65535 else None


def _find_custom_prefix_sync_offset(buf: bytes | bytearray, expected_dir: str | None) -> int:
    """在未知短二进制前缀中寻找高置信度卫戍帧起点（返回偏移量，0 表示未命中）。"""
    max_off = min(MAX_UNKNOWN_PREFIX_SCAN, len(buf) - 8)
    for off in range(1, max_off + 1):
        flen, msg = struct.unpack_from("!II", buf, off)
        if not is_plausible_arknights_header(msg, flen, expected_dir):
            continue
        frame_end = off + 8 + flen
        has_second = frame_end + 8 <= len(buf)
        second_ok = False
        if has_second:
            slen, smsg = struct.unpack_from("!II", buf, frame_end)
            second_ok = is_plausible_arknights_header(smsg, slen, expected_dir)
        if has_second and not second_ok:
            continue

        if msg in (1, 2) and flen == 12 and (frame_end == len(buf) or second_ok):
            return off
        if msg == 5 and 24 <= flen <= 512 and (frame_end == len(buf) or second_ok):
            return off
        if msg == 6 and 8 <= flen <= 64 and (frame_end == len(buf) or second_ok):
            return off
        if msg == 302 and frame_end <= len(buf) and parse_game_phase(bytes(buf[off + 8 : frame_end])) is not None:
            return off
        if msg == 802 and frame_end <= len(buf) and parse_room_ban_pool(bytes(buf[off + 8 : frame_end])) is not None:
            return off
        if msg == 300 and 256 <= flen <= MAX_FRAME_LEN and len(buf) >= off + 48:
            sample = bytes(buf[off + 8 : min(len(buf), off + 512)]).decode("latin-1")
            if _RE_300_HINT.search(sample):
                return off
        if has_second and second_ok and frame_end <= len(buf):
            return off
    return 0


def _pop_next_contiguous_pending(pending: dict[int, bytes], expect: int) -> tuple[bytes | None, int]:
    """
    清理已被 `expect` 完全覆盖的旧乱序缓存段，并弹出下一段精确对齐或部分重叠的有效字节切片。
    返回 `(next_chunk_or_None, total_removed_bytes)`，供调用方准确扣减 `pending_bytes`。
    """
    removed_bytes = 0
    stale_keys: list[int] = []
    for seq_k, seg_bytes in pending.items():
        past = (expect - seq_k) & 0xFFFFFFFF
        if past < 0x80000000 and past >= len(seg_bytes):
            stale_keys.append(seq_k)
    for k in stale_keys:
        removed_bytes += len(pending.pop(k))

    nxt = pending.pop(expect, None)
    if nxt is not None:
        return nxt, removed_bytes + len(nxt)

    best_key: int | None = None
    best_tail_len = 0
    for seq_k, seg_bytes in pending.items():
        past = (expect - seq_k) & 0xFFFFFFFF
        if 0 < past < 0x80000000 and past < len(seg_bytes):
            tail_len = len(seg_bytes) - past
            if tail_len > best_tail_len:
                best_tail_len = tail_len
                best_key = seq_k
    if best_key is None:
        return None, removed_bytes

    seg_bytes = pending.pop(best_key)
    removed_bytes += len(seg_bytes)
    past = (expect - best_key) & 0xFFFFFFFF
    return seg_bytes[past:], removed_bytes


# ── 直连端口 TCP 流重组与切帧器 ──────────────────────────────────────────────

@dataclass
class _DirectFlowState:
    dir: str
    role: str
    canonical_flow: str
    expect: int | None = None
    buf: bytearray = field(default_factory=bytearray)
    pending: dict[int, bytes] = field(default_factory=dict)
    pending_bytes: int = 0
    last_ts_ms: int = 0
    gap_started_ms: int | None = None


class StrongholdFlowTracker:
    """
    直连卫戍端口（默认 room 6000-6009 / battle 6100-6109）的流式 TCP 乱序重组与大端切帧器。
    """

    def __init__(
        self,
        battle_ports: int | str | Iterable[int] | None = DEFAULT_BATTLE_PORTS,
        room_ports: int | str | Iterable[int] | None = DEFAULT_ROOM_PORTS,
    ) -> None:
        self.battle_ports: frozenset[int] = parse_ports_spec(battle_ports, default=DEFAULT_BATTLE_PORTS)
        self.room_ports: frozenset[int] = parse_ports_spec(room_ports, default=DEFAULT_ROOM_PORTS)
        self._flows: dict[str, _DirectFlowState] = {}
        self._active_battle: set[str] = set()
        self._active_room: set[str] = set()
        self.roster_resyncs = 0
        self.gaps: int = 0
        self.resets: int = 0

    @property
    def active_battle_flows(self) -> set[str]:
        return set(self._active_battle)

    @property
    def active_room_flows(self) -> set[str]:
        return set(self._active_room)

    def reset(self) -> None:
        self._flows.clear()
        self._active_battle.clear()
        self._active_room.clear()
        self.roster_resyncs = 0
        self.gaps = 0
        self.resets = 0

    def classify_segment(self, seg: TcpSegment) -> tuple[str, str] | None:
        """若命中直连卫戍端口，返回 (role, dir)；否则返回 None。"""
        to_battle = seg.dport in self.battle_ports
        from_battle = seg.sport in self.battle_ports
        if to_battle or from_battle:
            c2s = to_battle and not from_battle
            return "battle", ("c2s" if c2s else "s2c")
        to_room = seg.dport in self.room_ports
        from_room = seg.sport in self.room_ports
        if to_room or from_room:
            c2s = to_room and not from_room
            return "room", ("c2s" if c2s else "s2c")
        return None

    def matches(self, seg: TcpSegment) -> bool:
        return self.classify_segment(seg) is not None

    def push(
        self, seg: TcpSegment, events: list[FlowEvent] | None = None, *,
        roster_boundary: Callable[[bytes, str, int], bool] | None = None,
    ) -> list[ProtoFrame]:
        classified = self.classify_segment(seg)
        if classified is None:
            return []
        role, direction = classified
        ts_ms = int(round(seg.ts * 1000.0))
        if direction == "c2s":
            canonical = f"{seg.src}:{seg.sport}->{seg.dst}:{seg.dport}"
        else:
            canonical = f"{seg.dst}:{seg.dport}->{seg.src}:{seg.sport}"
        key = f"{seg.src}:{seg.sport}>{seg.dst}:{seg.dport}"

        flow = self._flows.get(key)
        if flow is None:
            flow = _DirectFlowState(dir=direction, role=role, canonical_flow=canonical, last_ts_ms=ts_ms)
            self._flows[key] = flow
        flow.last_ts_ms = ts_ms

        active_set = self._active_battle if role == "battle" else self._active_room
        out: list[ProtoFrame] = []

        is_syn = bool(seg.flags & 0x02)
        is_fin = bool(seg.flags & 0x01)
        is_rst = bool(seg.flags & 0x04)

        if is_syn:
            flow.expect = (seg.seq + 1) & 0xFFFFFFFF
            flow.buf.clear()
            flow.pending.clear()
            flow.pending_bytes = 0
            flow.gap_started_ms = None
            active_set.add(canonical)
            if events is not None:
                events.append(FlowEvent(ts_ms=ts_ms, flow=canonical, dir=direction, kind="syn", role=role))

        if seg.payload:
            active_set.add(canonical)
            if flow.expect is None:
                flow.expect = seg.seq & 0xFFFFFFFF
            seq32 = seg.seq & 0xFFFFFFFF
            rel = (seq32 - flow.expect) & 0xFFFFFFFF
            if rel == 0:
                self._append(flow, seg.payload, out)
                self._drain(flow, out)
            elif rel < 0x80000000:
                prev = flow.pending.get(seq32)
                if prev is None or len(seg.payload) > len(prev):
                    if prev is not None:
                        flow.pending_bytes -= len(prev)
                    flow.pending[seq32] = bytes(seg.payload)
                    flow.pending_bytes += len(seg.payload)
                # A missing chunk of a large opening snapshot previously held every
                # later roster until the 96-segment limit. Keep ordinary reordering,
                # then only resume at a validated server snapshot on this flow.
                if flow.gap_started_ms is None:
                    flow.gap_started_ms = ts_ms
                checkpoint = None
                if (roster_boundary is not None and role == "battle" and direction == "s2c"
                        and ts_ms - flow.gap_started_ms >= 1500 and prev is None):
                    checkpoint = self._roster_checkpoint(flow, seq32, roster_boundary)
                if checkpoint is not None:
                    self.gaps += 1
                    self.roster_resyncs += 1
                    flow.buf.clear()
                    flow.expect = checkpoint
                    self._drain(flow, out)
                elif len(flow.pending) > MAX_PENDING_SEGMENTS or flow.pending_bytes > MAX_PENDING_BYTES:
                    self.gaps += 1
                    first = min(flow.pending.keys(), key=lambda s: (s - flow.expect) & 0xFFFFFFFF)
                    flow.buf.clear()
                    flow.expect = first
                    self._drain(flow, out)
                    if len(flow.pending) > MAX_PENDING_SEGMENTS or flow.pending_bytes > MAX_PENDING_BYTES:
                        flow.pending.clear()
                        flow.pending_bytes = 0
            else:
                past = (flow.expect - seq32) & 0xFFFFFFFF
                if past < len(seg.payload):
                    self._append(flow, seg.payload[past:], out)
                    self._drain(flow, out)

        if is_rst:
            active_set.discard(canonical)
            if events is not None:
                events.append(FlowEvent(ts_ms=ts_ms, flow=canonical, dir=direction, kind="rst", role=role))
        elif is_fin:
            active_set.discard(canonical)
            if events is not None:
                events.append(FlowEvent(ts_ms=ts_ms, flow=canonical, dir=direction, kind="fin", role=role))
        return out

    @staticmethod
    def _roster_checkpoint(
        flow: _DirectFlowState, seq: int, validate: Callable[[bytes, str, int], bool],
    ) -> int | None:
        """Check only TCP boundaries, never scan arbitrary offsets in a damaged payload."""
        if validate(flow.pending[seq], flow.canonical_flow, flow.last_ts_ms):
            return seq

        # A co-op 302 often spans two TCP segments. Validate the same contiguous
        # bytes that _drain will deliver, including out-of-order continuations.
        for start, first in flow.pending.items():
            if len(first) < 8:
                continue
            size, msg = struct.unpack_from("!II", first)
            total = 8 + size
            if msg != 302 or not 12 <= size <= MAX_FRAME_LEN or total <= len(first):
                continue
            if ((seq - start) & 0xFFFFFFFF) >= total:
                continue
            parts = [first]
            used = len(first)
            while used < total:
                part = flow.pending.get((start + used) & 0xFFFFFFFF)
                if not part:
                    break
                parts.append(part[:total - used])
                used += len(part)
            if used >= total and validate(b"".join(parts), flow.canonical_flow, flow.last_ts_ms):
                return start
        return None

    def _append(self, flow: _DirectFlowState, data: bytes, out: list[ProtoFrame]) -> None:
        flow.buf.extend(data)
        flow.expect = ((flow.expect or 0) + len(data)) & 0xFFFFFFFF
        self._slice(flow, out)

    def _drain(self, flow: _DirectFlowState, out: list[ProtoFrame]) -> None:
        while flow.pending and flow.expect is not None:
            nxt, removed = _pop_next_contiguous_pending(flow.pending, flow.expect)
            flow.pending_bytes = max(0, flow.pending_bytes - removed)
            if nxt is None:
                break
            self._append(flow, nxt, out)
        flow.gap_started_ms = flow.last_ts_ms if flow.pending else None

    def _slice(self, flow: _DirectFlowState, out: list[ProtoFrame]) -> None:
        while len(flow.buf) >= 8:
            flen, msg = struct.unpack_from("!II", flow.buf, 0)
            if flen > MAX_FRAME_LEN:
                self.resets += 1
                sync_off = _find_custom_prefix_sync_offset(flow.buf, flow.dir)
                if sync_off > 0:
                    del flow.buf[:sync_off]
                    continue
                flow.buf.clear()
                break
            if len(flow.buf) < 8 + flen:
                break
            payload = bytes(flow.buf[8 : 8 + flen])
            del flow.buf[: 8 + flen]
            out.append(
                ProtoFrame(
                    ts_ms=flow.last_ts_ms,
                    dir=flow.dir,
                    msg=msg,
                    data=payload,
                    role=flow.role,
                    flow=flow.canonical_flow,
                )
            )


# ── 回环代理流剥壳与自动分轨路由器 ────────────────────────────────────────────

@dataclass
class _ProxyHalfStream:
    side: str
    isn: int | None = None
    expect: int | None = None
    buf: bytearray = field(default_factory=bytearray)
    pending: dict[int, bytes] = field(default_factory=dict)
    pending_bytes: int = 0
    last_ts_ms: int = 0
    prefix_phase: str = "detecting"
    stripped_prefix_bytes: int = 0
    custom_prefix_hex: str | None = None


@dataclass
class _ProxyConn:
    pair_key: str
    ep_a: str
    ep_b: str
    half_a: _ProxyHalfStream
    half_b: _ProxyHalfStream
    client_side: str | None = None
    role: str = "pending"
    wrap_kind: str = "unknown"
    socks5_method: int | None = None
    target_port_hint: int | None = None
    saw_http_connect: bool = False
    seen_game_handshake: bool = False
    battle_hits: int = 0
    room_hits: int = 0
    closed: bool = False
    last_activity_ms: int = 0
    pending_frames: list[tuple[str, ProtoFrame]] = field(default_factory=list)
    pending_events: list[tuple[str, int, str]] = field(default_factory=list)


class LocalProxyFlowRouter:
    """
    本地代理 / 回环（127.0.0.1）TCP 流内容识别、剥壳与 room/battle 自动分轨路由器。
    支持：SOCKS5（含无认证与账号密码认证）、HTTP CONNECT、透明直通、短私有前缀剥壳。
    """

    def __init__(
        self,
        battle_ports: int | str | Iterable[int] | None = DEFAULT_BATTLE_PORTS,
        room_ports: int | str | Iterable[int] | None = DEFAULT_ROOM_PORTS,
    ) -> None:
        self.battle_ports_hint: frozenset[int] = parse_ports_spec(battle_ports, default=DEFAULT_BATTLE_PORTS)
        self.room_ports_hint: frozenset[int] = parse_ports_spec(room_ports, default=DEFAULT_ROOM_PORTS)
        self._conns: dict[str, _ProxyConn] = {}
        self._active_battle: set[str] = set()
        self.gaps: int = 0
        self.resets: int = 0
        self.last_classified: dict[str, Any] | None = None

    @property
    def active_battle_flows(self) -> set[str]:
        return set(self._active_battle)

    def reset(self) -> None:
        self._conns.clear()
        self._active_battle.clear()
        self.gaps = 0
        self.resets = 0
        self.last_classified = None

    def get_wrap_kind(self, pair_key_or_flow: str) -> str | None:
        conn = self._conns.get(pair_key_or_flow)
        if conn is not None:
            return conn.wrap_kind
        for c in self._conns.values():
            if self._canonical_flow(c) == pair_key_or_flow:
                return c.wrap_kind
        return None

    def _canonical_flow(self, conn: _ProxyConn) -> str:
        if conn.client_side == "A":
            return f"{conn.ep_a}->{conn.ep_b}"
        if conn.client_side == "B":
            return f"{conn.ep_b}->{conn.ep_a}"
        return conn.pair_key

    @staticmethod
    def _dir_of(conn: _ProxyConn, side: str) -> str | None:
        if conn.client_side is None:
            return None
        return "c2s" if conn.client_side == side else "s2c"

    def _reset_conn(self, conn: _ProxyConn, ts_ms: int) -> None:
        if conn.role == "battle":
            self._active_battle.discard(self._canonical_flow(conn))
        conn.client_side = None
        conn.role = "pending"
        conn.wrap_kind = "unknown"
        conn.socks5_method = None
        conn.target_port_hint = None
        conn.saw_http_connect = False
        conn.seen_game_handshake = False
        conn.battle_hits = 0
        conn.room_hits = 0
        conn.closed = False
        conn.last_activity_ms = ts_ms
        conn.half_a = _ProxyHalfStream(side="A", last_ts_ms=ts_ms)
        conn.half_b = _ProxyHalfStream(side="B", last_ts_ms=ts_ms)
        conn.pending_frames.clear()
        conn.pending_events.clear()

    def _prune_if_needed(self) -> None:
        if len(self._conns) <= MAX_TRACKED_PROXY_CONNS:
            return
        victims = [
            (k, c)
            for k, c in self._conns.items()
            if c.role == "ignored" or c.closed
        ]
        victims.sort(key=lambda item: item[1].last_activity_ms)
        remove_count = max(32, len(self._conns) - MAX_TRACKED_PROXY_CONNS + 16)
        for k, c in victims[:remove_count]:
            self._active_battle.discard(self._canonical_flow(c))
            self._conns.pop(k, None)

    def push(self, seg: TcpSegment, events: list[FlowEvent] | None = None) -> list[ProtoFrame]:
        out: list[ProtoFrame] = []
        ep_src = f"{seg.src}:{seg.sport}"
        ep_dst = f"{seg.dst}:{seg.dport}"
        is_a = ep_src <= ep_dst
        ep_a = ep_src if is_a else ep_dst
        ep_b = ep_dst if is_a else ep_src
        pair_key = f"{ep_a}<->{ep_b}"
        side = "A" if is_a else "B"
        ts_ms = int(round(seg.ts * 1000.0))

        conn = self._conns.get(pair_key)
        if conn is None:
            self._prune_if_needed()
            conn = _ProxyConn(
                pair_key=pair_key,
                ep_a=ep_a,
                ep_b=ep_b,
                half_a=_ProxyHalfStream(side="A", last_ts_ms=ts_ms),
                half_b=_ProxyHalfStream(side="B", last_ts_ms=ts_ms),
                last_activity_ms=ts_ms,
            )
            self._conns[pair_key] = conn

        is_syn = bool(seg.flags & 0x02)
        is_ack = bool(seg.flags & 0x10)
        is_fin = bool(seg.flags & 0x01)
        is_rst = bool(seg.flags & 0x04)

        half = conn.half_a if side == "A" else conn.half_b
        seq32 = seg.seq & 0xFFFFFFFF

        if is_syn and not is_ack:
            if half.isn is not None and half.isn != seq32:
                self._reset_conn(conn, ts_ms)
                half = conn.half_a if side == "A" else conn.half_b
            conn.client_side = side
        elif is_syn and is_ack:
            if conn.client_side is None:
                conn.client_side = "B" if side == "A" else "A"

        conn.last_activity_ms = ts_ms
        half.last_ts_ms = ts_ms

        if conn.role == "ignored":
            if is_fin or is_rst:
                conn.closed = True
            return out

        if is_syn:
            half.isn = seq32
            half.expect = (seq32 + 1) & 0xFFFFFFFF
            half.buf.clear()
            half.pending.clear()
            half.pending_bytes = 0
            half.prefix_phase = "detecting"
            half.stripped_prefix_bytes = 0
            half.custom_prefix_hex = None
            self._emit_or_buffer_event(conn, side, ts_ms, "syn", events)

        if seg.payload:
            if conn.role == "battle":
                self._active_battle.add(self._canonical_flow(conn))
            if half.expect is None:
                half.expect = seq32
            rel = (seq32 - half.expect) & 0xFFFFFFFF
            if rel == 0:
                self._append_bytes(conn, half, seg.payload, out, events)
                self._drain_pending(conn, half, out, events)
            elif rel < 0x80000000:
                prev = half.pending.get(seq32)
                if prev is None or len(seg.payload) > len(prev):
                    if prev is not None:
                        half.pending_bytes -= len(prev)
                    half.pending[seq32] = bytes(seg.payload)
                    half.pending_bytes += len(seg.payload)
                if len(half.pending) > MAX_PENDING_SEGMENTS or half.pending_bytes > MAX_PENDING_BYTES:
                    self.gaps += 1
                    first = min(half.pending.keys(), key=lambda s: (s - half.expect) & 0xFFFFFFFF)
                    half.buf.clear()
                    half.expect = first
                    self._drain_pending(conn, half, out, events)
                    if len(half.pending) > MAX_PENDING_SEGMENTS or half.pending_bytes > MAX_PENDING_BYTES:
                        half.pending.clear()
                        half.pending_bytes = 0
            else:
                past = (half.expect - seq32) & 0xFFFFFFFF
                if past < len(seg.payload):
                    self._append_bytes(conn, half, seg.payload[past:], out, events)
                    self._drain_pending(conn, half, out, events)

        if is_rst:
            conn.closed = True
            self._emit_or_buffer_event(conn, side, ts_ms, "rst", events)
        elif is_fin:
            conn.closed = True
            self._emit_or_buffer_event(conn, side, ts_ms, "fin", events)
        return out

    def _emit_or_buffer_event(
        self,
        conn: _ProxyConn,
        side: str,
        ts_ms: int,
        kind: str,
        events: list[FlowEvent] | None,
    ) -> None:
        if conn.role == "ignored":
            return
        if conn.role == "pending":
            if len(conn.pending_events) < 32:
                conn.pending_events.append((side, ts_ms, kind))
            return
        flow = self._canonical_flow(conn)
        direction = self._dir_of(conn, side) or "c2s"
        if conn.role == "battle":
            if kind == "syn":
                self._active_battle.add(flow)
            else:
                self._active_battle.discard(flow)
        if events is not None:
            events.append(FlowEvent(ts_ms=ts_ms, flow=flow, dir=direction, kind=kind, role=conn.role))

    def _append_bytes(
        self,
        conn: _ProxyConn,
        half: _ProxyHalfStream,
        data: bytes,
        out: list[ProtoFrame],
        events: list[FlowEvent] | None,
    ) -> None:
        half.buf.extend(data)
        half.expect = ((half.expect or 0) + len(data)) & 0xFFFFFFFF
        if conn.role == "ignored":
            half.buf.clear()
            return
        self._advance_prefix(conn, half)
        if half.prefix_phase == "ready" and conn.role != "ignored":
            self._slice_frames(conn, half, out, events)

    def _drain_pending(
        self,
        conn: _ProxyConn,
        half: _ProxyHalfStream,
        out: list[ProtoFrame],
        events: list[FlowEvent] | None,
    ) -> None:
        while half.pending and half.expect is not None and conn.role != "ignored":
            nxt, removed = _pop_next_contiguous_pending(half.pending, half.expect)
            half.pending_bytes = max(0, half.pending_bytes - removed)
            if nxt is None:
                break
            self._append_bytes(conn, half, nxt, out, events)
        if conn.role == "ignored" and half.pending:
            half.pending.clear()
            half.pending_bytes = 0

    def _reject_conn(self, conn: _ProxyConn) -> None:
        conn.role = "ignored"
        conn.half_a.prefix_phase = "rejected"
        conn.half_b.prefix_phase = "rejected"
        conn.half_a.buf.clear()
        conn.half_b.buf.clear()
        conn.pending_frames.clear()
        conn.pending_events.clear()

    def _advance_prefix(self, conn: _ProxyConn, half: _ProxyHalfStream) -> None:
        while True:
            if half.prefix_phase in ("ready", "rejected") or conn.role == "ignored":
                return
            buf = half.buf
            if not buf:
                return
            expected_dir = self._dir_of(conn, half.side)

            if half.prefix_phase == "detecting":
                if _is_obvious_tls_start(buf) or _is_obvious_plain_http_start(buf):
                    self._reject_conn(conn)
                    return

                # SOCKS5（首字节 0x05 与合法卫戍大端帧长度 <= 65536 零冲突）
                if buf[0] == 0x05:
                    if expected_dir == "c2s":
                        conn.wrap_kind = "socks5"
                        half.prefix_phase = "socks5_c2s_greeting"
                        continue
                    if expected_dir == "s2c":
                        conn.wrap_kind = "socks5"
                        half.prefix_phase = "socks5_s2c_method"
                        continue
                    if len(buf) < 3:
                        return
                    if buf[1] == 0x00 or (buf[1] == 0x02 and buf[2] == 0x01):
                        conn.client_side = "B" if half.side == "A" else "A"
                        conn.wrap_kind = "socks5"
                        half.prefix_phase = "socks5_s2c_method"
                        continue
                    conn.client_side = half.side
                    conn.wrap_kind = "socks5"
                    half.prefix_phase = "socks5_c2s_greeting"
                    continue

                # HTTP CONNECT
                if _is_http_connect_request_start(buf) and expected_dir != "s2c":
                    if len(buf) < 8:
                        return
                    if bytes(buf[:8]) == b"CONNECT ":
                        if conn.client_side is None:
                            conn.client_side = half.side
                        conn.wrap_kind = "http-connect"
                        conn.saw_http_connect = True
                        half.prefix_phase = "http_connect_c2s"
                        continue
                if _is_http_response_start(buf) and expected_dir != "c2s":
                    if len(buf) < 7:
                        return
                    if bytes(buf[:7]) == b"HTTP/1.":
                        if conn.client_side is None:
                            conn.client_side = "B" if half.side == "A" else "A"
                        conn.wrap_kind = "http-connect"
                        half.prefix_phase = "http_connect_s2c"
                        continue

                # 透明直通：字节 0 直接是合法卫戍帧头
                if len(buf) < 8:
                    return
                flen0, msg0 = struct.unpack_from("!II", buf, 0)
                if is_plausible_arknights_header(msg0, flen0, expected_dir):
                    if conn.wrap_kind == "unknown":
                        conn.wrap_kind = "transparent"
                    half.prefix_phase = "ready"
                    return

                # 未知短私有二进制前缀扫描兜底
                sync_off = _find_custom_prefix_sync_offset(buf, expected_dir)
                if sync_off > 0:
                    half.custom_prefix_hex = bytes(buf[: min(sync_off, 24)]).hex()
                    half.stripped_prefix_bytes += sync_off
                    del buf[:sync_off]
                    if conn.wrap_kind in ("unknown", "transparent"):
                        conn.wrap_kind = "custom-prefix"
                    half.prefix_phase = "ready"
                    return

                if len(buf) >= MAX_UNKNOWN_DETECT_BYTES:
                    self._reject_conn(conn)
                    return
                return

            if half.prefix_phase == "socks5_c2s_greeting":
                if len(buf) < 2:
                    return
                nmethods = buf[1]
                if buf[0] != 0x05 or nmethods < 1 or nmethods > 16:
                    self._reject_conn(conn)
                    return
                if len(buf) < 2 + nmethods:
                    return
                methods = bytes(buf[2 : 2 + nmethods])
                offers_userpass = 0x02 in methods
                half.stripped_prefix_bytes += 2 + nmethods
                del buf[: 2 + nmethods]
                half.prefix_phase = "socks5_c2s_auth" if offers_userpass else "socks5_c2s_connect"
                continue

            if half.prefix_phase == "socks5_c2s_auth":
                if not buf:
                    return
                if buf[0] == 0x05:
                    half.prefix_phase = "socks5_c2s_connect"
                    continue
                if buf[0] != 0x01:
                    self._reject_conn(conn)
                    return
                if len(buf) < 2:
                    return
                ulen = buf[1]
                if len(buf) < 3 + ulen:
                    return
                plen = buf[2 + ulen]
                total = 3 + ulen + plen
                if len(buf) < total:
                    return
                half.stripped_prefix_bytes += total
                del buf[:total]
                half.prefix_phase = "socks5_c2s_connect"
                continue

            if half.prefix_phase == "socks5_c2s_connect":
                if len(buf) < 4:
                    return
                if buf[0] != 0x05 or buf[1] != 0x01 or buf[2] != 0x00:
                    self._reject_conn(conn)
                    return
                status, total, port = _parse_socks5_address_len(buf, 3)
                if status == "incomplete":
                    return
                if status == "invalid":
                    self._reject_conn(conn)
                    return
                conn.target_port_hint = port
                half.stripped_prefix_bytes += total
                del buf[:total]
                half.prefix_phase = "ready"
                if _is_obvious_tls_start(buf) or _is_obvious_plain_http_start(buf):
                    self._reject_conn(conn)
                return

            if half.prefix_phase == "socks5_s2c_method":
                if len(buf) < 2:
                    return
                if buf[0] != 0x05 or buf[1] == 0xFF:
                    self._reject_conn(conn)
                    return
                conn.socks5_method = buf[1]
                half.stripped_prefix_bytes += 2
                del buf[:2]
                half.prefix_phase = "socks5_s2c_auth" if conn.socks5_method == 0x02 else "socks5_s2c_reply"
                continue

            if half.prefix_phase == "socks5_s2c_auth":
                if len(buf) < 2:
                    return
                if buf[0] != 0x01 or buf[1] != 0x00:
                    self._reject_conn(conn)
                    return
                half.stripped_prefix_bytes += 2
                del buf[:2]
                half.prefix_phase = "socks5_s2c_reply"
                continue

            if half.prefix_phase == "socks5_s2c_reply":
                if len(buf) < 4:
                    return
                if buf[0] != 0x05 or buf[1] != 0x00 or buf[2] != 0x00:
                    self._reject_conn(conn)
                    return
                status, total, _port = _parse_socks5_address_len(buf, 3)
                if status == "incomplete":
                    return
                if status == "invalid":
                    self._reject_conn(conn)
                    return
                half.stripped_prefix_bytes += total
                del buf[:total]
                half.prefix_phase = "ready"
                return

            if half.prefix_phase in ("http_connect_c2s", "http_connect_s2c"):
                end_idx = buf.find(b"\r\n\r\n")
                if end_idx < 0:
                    if len(buf) > MAX_HTTP_HEADER_BYTES:
                        self._reject_conn(conn)
                    return
                hdr = bytes(buf[:end_idx]).decode("latin-1")
                if half.prefix_phase == "http_connect_c2s":
                    port = _parse_http_connect_target_port(hdr)
                    if port is not None:
                        conn.target_port_hint = port
                else:
                    if not _RE_HTTP_2XX.match(hdr):
                        self._reject_conn(conn)
                        return
                consume = end_idx + 4
                half.stripped_prefix_bytes += consume
                del buf[:consume]
                half.prefix_phase = "ready"
                if _is_obvious_tls_start(buf) or _is_obvious_plain_http_start(buf):
                    self._reject_conn(conn)
                return

    def _slice_frames(
        self,
        conn: _ProxyConn,
        half: _ProxyHalfStream,
        out: list[ProtoFrame],
        events: list[FlowEvent] | None,
    ) -> None:
        while len(half.buf) >= 8:
            flen, msg = struct.unpack_from("!II", half.buf, 0)
            if flen > MAX_FRAME_LEN:
                if conn.role == "pending":
                    self._reject_conn(conn)
                    break
                self.resets += 1
                sync_off = _find_custom_prefix_sync_offset(half.buf, self._dir_of(conn, half.side))
                if sync_off > 0:
                    del half.buf[:sync_off]
                    continue
                half.buf.clear()
                break
            if conn.role == "pending" and not is_plausible_arknights_header(msg, flen, self._dir_of(conn, half.side)):
                self._reject_conn(conn)
                break
            if len(half.buf) < 8 + flen:
                break

            payload = bytes(half.buf[8 : 8 + flen])
            del half.buf[: 8 + flen]

            if conn.client_side is None:
                inferred = infer_arknights_msg_dir(msg)
                if inferred is not None:
                    conn.client_side = half.side if inferred == "c2s" else ("B" if half.side == "A" else "A")
                    updated_pending: list[tuple[str, ProtoFrame]] = []
                    for pside, pf in conn.pending_frames:
                        ndir = self._dir_of(conn, pside) or pf.dir
                        updated_pending.append(
                            (pside, ProtoFrame(ts_ms=pf.ts_ms, dir=ndir, msg=pf.msg, data=pf.data, role=pf.role, flow=pf.flow))
                        )
                    conn.pending_frames = updated_pending

            direction = self._dir_of(conn, half.side) or infer_arknights_msg_dir(msg) or "s2c"
            frame = ProtoFrame(
                ts_ms=half.last_ts_ms,
                dir=direction,
                msg=msg,
                data=payload,
                role=conn.role if conn.role in ("battle", "room") else "battle",
                flow=self._canonical_flow(conn),
            )
            self._handle_decoded_frame(conn, half.side, frame, out, events)

    def _handle_decoded_frame(
        self,
        conn: _ProxyConn,
        side: str,
        frame: ProtoFrame,
        out: list[ProtoFrame],
        events: list[FlowEvent] | None,
    ) -> None:
        if conn.role in ("battle", "room"):
            out.append(
                ProtoFrame(
                    ts_ms=frame.ts_ms,
                    dir=frame.dir,
                    msg=frame.msg,
                    data=frame.data,
                    role=conn.role,
                    flow=self._canonical_flow(conn),
                )
            )
            return
        if conn.role != "pending":
            return

        if len(conn.pending_frames) < MAX_PENDING_FRAMES:
            conn.pending_frames.append((side, frame))

        msg_role = classify_arknights_msg_role(frame.msg)
        if msg_role == "shared":
            conn.seen_game_handshake = True
            if conn.target_port_hint is not None:
                if conn.target_port_hint in self.battle_ports_hint and (frame.msg in (5, 6) or len(conn.pending_frames) >= 2):
                    self._promote_conn(conn, "battle", out, events)
                    return
                if conn.target_port_hint in self.room_ports_hint and (frame.msg in (5, 6) or len(conn.pending_frames) >= 2):
                    self._promote_conn(conn, "room", out, events)
                    return
            return

        if msg_role == "battle":
            conn.battle_hits += 1
            strong_battle = (
                conn.seen_game_handshake
                or (conn.target_port_hint is not None and conn.target_port_hint in self.battle_ports_hint)
                or (frame.dir == "s2c" and frame.msg == 300 and len(frame.data) >= 8)
                or (frame.dir == "s2c" and frame.msg == 302 and parse_game_phase(frame.data) is not None)
                or (frame.dir == "s2c" and frame.msg == 306 and len(frame.data) >= 4 and 1 <= frame.data[3] <= 30)
                or conn.battle_hits >= 2
            )
            if strong_battle:
                self._promote_conn(conn, "battle", out, events)
            return

        if msg_role == "room":
            conn.room_hits += 1
            strong_room = (
                conn.seen_game_handshake
                or (conn.target_port_hint is not None and conn.target_port_hint in self.room_ports_hint)
                or (frame.dir == "s2c" and frame.msg == 802 and parse_room_ban_pool(frame.data) is not None)
                or conn.room_hits >= 2
            )
            if strong_room:
                self._promote_conn(conn, "room", out, events)

    def _promote_conn(
        self,
        conn: _ProxyConn,
        role: str,
        out: list[ProtoFrame],
        events: list[FlowEvent] | None,
    ) -> None:
        conn.role = role
        flow = self._canonical_flow(conn)
        self.last_classified = {
            "flow": flow,
            "role": role,
            "wrap_kind": conn.wrap_kind,
            "target_port_hint": conn.target_port_hint,
            "custom_prefix_hex": conn.half_a.custom_prefix_hex or conn.half_b.custom_prefix_hex,
        }
        if role == "battle" and not conn.closed:
            self._active_battle.add(flow)

        for ev_side, ev_ts, ev_kind in conn.pending_events:
            direction = self._dir_of(conn, ev_side) or "c2s"
            if role == "battle":
                if ev_kind == "syn":
                    self._active_battle.add(flow)
                else:
                    self._active_battle.discard(flow)
            if events is not None:
                events.append(FlowEvent(ts_ms=ev_ts, flow=flow, dir=direction, kind=ev_kind, role=role))

        for pside, pf in conn.pending_frames:
            ndir = self._dir_of(conn, pside) or pf.dir
            out.append(ProtoFrame(ts_ms=pf.ts_ms, dir=ndir, msg=pf.msg, data=pf.data, role=role, flow=flow))

        conn.pending_events.clear()
        conn.pending_frames.clear()


# ── 静态协议字典：StrongholdChessCatalog ──────────────────────────────────────

class StrongholdChessCatalog:
    """
    加载 `stronghold_maa/data/stronghold_proto/*.json`，提供棋子 identifier -> 中文名、
    精锐标志（`_b` / `upgradeOf`）、阶数、盟约列表、敌人中文名、策略指令及运行时 DIY 槽位映射。
    """

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _DEFAULT_PROTO_DATA_DIR
        self.version: str = "V3_1_1"
        self.char_ids: dict[int, str] = {}
        self.item_ids: dict[int, str] = {}
        self.key_to_identifier: dict[str, int] = {}
        self.names: dict[str, str] = {}
        self.upgraded: set[str] = set()
        self.upgrade_of: dict[str, str] = {}
        self.levels: dict[str, int] = {}
        self.char_id_of: dict[int, str] = {}
        self.chess_bonds: dict[int, list[str]] = {}
        self.bonds: dict[str, dict[str, Any]] = {}
        self.bond_id_by_num: dict[int, str] = {}
        self.bond_identifiers: frozenset[int] = frozenset()
        self.item_effects: dict[int, dict[str, Any]] = {}
        self.char_names: dict[str, str] = {}
        self.skills: dict[str, dict[str, Any]] = {}
        self.bands: dict[str, dict[str, Any]] = {}
        self.enemy_names: dict[str, str] = {}
        self.enemy_effects: dict[str, dict[str, Any]] = {}
        self.diy_slot_char: dict[str, str] = {}
        self._load_all()

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _load_all(self) -> None:
        raw_chess = self._read_json(self.data_dir / "chess-id-map.zh_CN.json")
        if isinstance(raw_chess, dict):
            if raw_chess.get("version"):
                self.version = str(raw_chess["version"])
            chess_tbl = raw_chess.get("chess")
            if isinstance(chess_tbl, dict):
                for key, entry in chess_tbl.items():
                    if not isinstance(entry, dict):
                        continue
                    ident = entry.get("identifier")
                    if not isinstance(ident, int):
                        continue
                    kind = str(entry.get("kind") or "")
                    self.key_to_identifier[key] = ident
                    if entry.get("name"):
                        self.names[key] = str(entry["name"])
                    if kind == "char":
                        self.char_ids[ident] = key
                        if entry.get("charId"):
                            self.char_id_of[ident] = str(entry["charId"])
                    else:
                        self.item_ids[ident] = key
                    b_ids = entry.get("bondIds")
                    if isinstance(b_ids, list) and b_ids:
                        self.chess_bonds[ident] = [str(b) for b in b_ids if b]
                    up_key = entry.get("upgradeChessId")
                    if up_key:
                        up_s = str(up_key)
                        self.upgraded.add(up_s)
                        self.upgrade_of[up_s] = key
                    lv = entry.get("chessLevel")
                    if isinstance(lv, int):
                        self.levels[key] = lv

        raw_covs = self._read_json(self.data_dir / "covenants.zh_CN.json")
        if isinstance(raw_covs, dict):
            nums: set[int] = set()
            for bid, bdef in raw_covs.items():
                if not isinstance(bdef, dict):
                    continue
                self.bonds[str(bid)] = dict(bdef)
                num = bdef.get("identifier")
                if isinstance(num, int):
                    self.bond_id_by_num[num] = str(bid)
                    nums.add(num)
            self.bond_identifiers = frozenset(nums)

        raw_eff = self._read_json(self.data_dir / "item-effects.json")
        if isinstance(raw_eff, dict):
            for k, v in raw_eff.items():
                if isinstance(v, dict) and str(k).isdigit():
                    self.item_effects[int(k)] = dict(v)

        raw_chars = self._read_json(self.data_dir / "char-names.zh_CN.json")
        if isinstance(raw_chars, dict):
            for cid, cname in raw_chars.items():
                if cid and cname:
                    self.char_names[str(cid)] = str(cname)

        raw_skills = self._read_json(self.data_dir / "skill-info.zh_CN.json")
        if isinstance(raw_skills, dict):
            for sid, sinfo in raw_skills.items():
                if not isinstance(sinfo, dict):
                    continue
                self.skills[str(sid)] = dict(sinfo)
                bid = sinfo.get("bid")
                if bid:
                    bid_s = str(bid)
                    prev = self.bands.get(bid_s)
                    hp_val = sinfo.get("hp")
                    total_hp = int(hp_val) if isinstance(hp_val, int) and hp_val > 0 else (prev["total_hp"] if prev else None)
                    bname = str(sinfo.get("b") or (prev["name"] if prev else "") or sinfo.get("n") or bid_s)
                    self.bands[bid_s] = {"id": bid_s, "name": bname, "total_hp": total_hp}

        raw_enemies = self._read_json(self.data_dir / "enemy-names.zh_CN.json")
        if isinstance(raw_enemies, dict):
            for eid, ename in raw_enemies.items():
                if eid and ename:
                    self.enemy_names[str(eid)] = str(ename)

        raw_enemy_effs = self._read_json(self.data_dir / "enemy-effects.json")
        if isinstance(raw_enemy_effs, dict):
            eff_map = (
                raw_enemy_effs.get("effects")
                if isinstance(raw_enemy_effs.get("effects"), dict)
                else raw_enemy_effs
            )
            if isinstance(eff_map, dict):
                for eid, edef in eff_map.items():
                    if isinstance(edef, dict) and str(eid).startswith("aceffect_enemy_"):
                        self.enemy_effects[str(eid)] = dict(edef)

    def set_diy_map(self, diy_map: dict[str, str]) -> None:
        self.diy_slot_char.clear()
        self.diy_slot_char.update(diy_map)

    def update_diy_slot(self, tier: int | str, slot: int | str, char_id: str) -> None:
        if char_id:
            self.diy_slot_char[f"{tier}:{slot}"] = str(char_id)

    def is_char(self, chess: int) -> bool:
        return chess in self.char_ids

    def is_item(self, chess: int) -> bool:
        return chess in self.item_ids

    def chess_key(self, chess: int) -> str:
        return self.char_ids.get(chess) or self.item_ids.get(chess) or ""

    def base_chess_key(self, chess: int) -> str:
        key = self.chess_key(chess)
        return self.upgrade_of.get(key, key) if key else ""

    def is_elite(self, chess: int) -> bool:
        key = self.chess_key(chess)
        return bool(key) and (key in self.upgraded or key in self.upgrade_of or key.endswith("_b"))

    def is_golden(self, chess: int) -> bool:
        return self.is_elite(chess)

    def chess_tier(self, chess: int) -> int:
        key = self.chess_key(chess)
        if not key:
            return 0
        own = self.levels.get(key)
        if own is not None:
            return own
        base = self.upgrade_of.get(key)
        if base and base in self.levels:
            return self.levels[base]
        m = _RE_CHESS_TIER.match(key)
        return int(m.group(1)) if m else 0

    def chess_bonds_for(self, chess: int) -> list[str]:
        direct = self.chess_bonds.get(chess)
        if direct:
            return list(direct)
        base_key = self.base_chess_key(chess)
        if base_key:
            base_id = self.key_to_identifier.get(base_key)
            if base_id is not None and base_id in self.chess_bonds:
                return list(self.chess_bonds[base_id])
        return []

    def chess_bond_names(self, chess: int) -> list[str]:
        return [self.bond_name(bid) for bid in self.chess_bonds_for(chess)]

    def chess_name(
        self,
        chess: int,
        *,
        loadout_char_id: str | None = None,
        loadout_char_type: int | None = None,
    ) -> str:
        key = self.chess_key(chess)
        if loadout_char_id and (loadout_char_type in (1, 3) or "_diy" in key):
            resolved = self.char_names.get(loadout_char_id)
            if resolved:
                return resolved
        if key and key in self.names and self.names[key]:
            return self.names[key]
        if key:
            m = _RE_DIY_ANY.search(key)
            if m:
                cid = self.diy_slot_char.get(f"{m.group(1)}:{m.group(2)}")
                if cid and cid in self.char_names:
                    return self.char_names[cid]
                return f"自选{m.group(2)}"
        eff = self.item_effects.get(chess)
        if eff and eff.get("name"):
            return str(eff["name"])
        return f"#{chess}"

    def bond_name(self, bond_id_or_num: str | int) -> str:
        if isinstance(bond_id_or_num, int):
            bid = self.bond_id_by_num.get(bond_id_or_num, "")
            if not bid:
                return f"bond_{bond_id_or_num}"
        else:
            bid = str(bond_id_or_num)
        bdef = self.bonds.get(bid)
        if bdef and bdef.get("name"):
            return str(bdef["name"])
        return bid

    def is_core_bond(self, bond_id: str) -> bool:
        bdef = self.bonds.get(bond_id)
        if not bdef:
            return False
        tiers = bdef.get("tiers")
        if isinstance(tiers, list) and len(tiers) >= 2 and tiers[0] == 3 and tiers[1] == 6:
            return True
        ident = bdef.get("identifier")
        return isinstance(ident, int) and 1 <= ident <= 10

    def enemy_name(self, enemy_id: str) -> str:
        if enemy_id in self.enemy_names:
            return self.enemy_names[enemy_id]
        return re.sub(r"^enemy_\d+_", "", enemy_id)

    def skill_info(self, effect_id: str) -> dict[str, Any] | None:
        info = self.skills.get(effect_id)
        return dict(info) if info is not None else None

    def strategy_id_from_command(self, effect_id: str) -> str:
        info = self.skills.get(effect_id)
        if info and info.get("bid"):
            return str(info["bid"])
        return ""

    def enemy_effect_info(self, effect_id: str) -> dict[str, Any] | None:
        info = self.enemy_effects.get(str(effect_id))
        return dict(info) if info is not None else None

    def summarize_enemy_effects(self, effect_ids: Iterable[str]) -> dict[str, Any]:
        """
        聚合全局生效的敌人强化词条实例列表（保留同词条叠加层数），计算合成四元组
        `[atk_mult, hp_mult, aspd_add, mspd_mult]` 与各维度 `enemy_exclude`。
        """
        ids = [str(eid) for eid in effect_ids if str(eid)]
        atk_mult = 1.0
        hp_mult = 1.0
        aspd_add = 0.0
        mspd_mult = 1.0
        unique_ids: list[str] = []
        counts: dict[str, int] = {}
        unknown_ids: list[str] = []
        exclude_by_stat: dict[str, set[str]] = {}
        exclude_all: set[str] = set()
        has_catalog = bool(self.enemy_effects)

        for eid in ids:
            if eid not in counts:
                unique_ids.append(eid)
                counts[eid] = 0
            counts[eid] += 1
            edef = self.enemy_effects.get(eid)
            if edef is None:
                if has_catalog and eid not in unknown_ids:
                    unknown_ids.append(eid)
                continue
            atk_mult *= float(edef.get("atk_mult", 1.0) or 1.0)
            hp_mult *= float(edef.get("hp_mult", 1.0) or 1.0)
            aspd_add += float(edef.get("aspd_add", 0.0) or 0.0)
            mspd_mult *= float(edef.get("mspd_mult", 1.0) or 1.0)
            raw_ex = edef.get("enemy_exclude")
            if isinstance(raw_ex, dict):
                for stat, elist in raw_ex.items():
                    if isinstance(elist, (list, tuple, set)):
                        cleaned = [str(x) for x in elist if str(x)]
                        if cleaned:
                            exclude_by_stat.setdefault(str(stat), set()).update(cleaned)
                            exclude_all.update(cleaned)
            elif isinstance(raw_ex, (list, tuple, set)):
                cleaned = [str(x) for x in raw_ex if str(x)]
                if cleaned:
                    exclude_by_stat.setdefault("all", set()).update(cleaned)
                    exclude_all.update(cleaned)

        atk_r = round(atk_mult, 6)
        hp_r = round(hp_mult, 6)
        aspd_r = round(aspd_add, 6)
        mspd_r = round(mspd_mult, 6)
        return {
            "atk_mult": atk_r,
            "hp_mult": hp_r,
            "aspd_add": aspd_r,
            "mspd_mult": mspd_r,
            "buff": [atk_r, hp_r, aspd_r, mspd_r],
            "effect_ids": ids,
            "unique_effect_ids": unique_ids,
            "effect_counts": counts,
            "total_instances": len(ids),
            "enemy_exclude": {stat: sorted(s) for stat, s in sorted(exclude_by_stat.items())},
            "enemy_exclude_all": sorted(exclude_all),
            "unknown_effect_ids": unknown_ids,
        }


StrongholdProtoCatalog = StrongholdChessCatalog


def load_catalog(data_dir: Path | str | None = None) -> StrongholdChessCatalog:
    """加载卫戍协议静态字典目录（默认 `stronghold_maa/data/stronghold_proto`）。"""
    return StrongholdChessCatalog(data_dir=data_dir)


# ── 低层二进制帧解析器（逐条对齐 upstream parsers.ts / bonds.ts） ───────────────

def _has_plausible_bond_table_at(payload: bytes, start: int) -> bool:
    """判断给定偏移处是否存在结构自洽的盟约表头与各行字段（用于无布局单元时的边界辅助确认）。"""
    if start < 0 or start + 2 > len(payload):
        return False
    count = _u16(payload, start)
    if count < 1 or count > 64 or start + 2 + 7 * count > len(payload):
        return False
    seen: set[int] = set()
    for i in range(count):
        at = start + 2 + 7 * i
        ident = payload[at + 5]
        if payload[at] > 1 or payload[at + 3] != 0 or payload[at + 4] != 0 or ident == 0 or ident in seen:
            return False
        seen.add(ident)
    return True


def parse_bond_table(payload: bytes, start: int, identifiers: frozenset[int] | set[int]) -> BondTable | None:
    """
    解析完整盟约表：`[u16 count] + count x [active, stackBE(2), 00 00, identifier, charCount]`。
    不再强锁 `count == len(identifiers)`：保持严格行结构不变量并与已知 `identifiers` 做高比例交集校验，
    允许跨版本增删盟约，表外新 `identifier` 保留并记录至 `unknown_identifiers`。
    """
    cat_count = len(identifiers)
    if not cat_count or start < 0 or start + 2 > len(payload):
        return None
    count = _u16(payload, start)
    if count < 1 or count > 64:
        return None
    end = start + 2 + 7 * count
    if end > len(payload):
        return None
    seen: set[int] = set()
    rows: list[BondState] = []
    unknown_ids: list[int] = []
    known_hits = 0
    for i in range(count):
        at = start + 2 + 7 * i
        ident = payload[at + 5]
        if (
            payload[at] > 1
            or payload[at + 3] != 0
            or payload[at + 4] != 0
            or ident == 0
            or ident in seen
        ):
            return None
        seen.add(ident)
        if ident in identifiers:
            known_hits += 1
        else:
            unknown_ids.append(ident)
        rows.append(
            BondState(
                identifier=ident,
                stack_count=_u16(payload, at + 1),
                char_count=payload[at + 6],
                active=(payload[at] == 1),
            )
        )
    # 抗噪声交集守卫：全量盟约表必须命中已知词表主体（>=50% 已知表项且 >=60% 自身行已登记）
    if known_hits < 1 or known_hits * 2 < cat_count or known_hits * 5 < count * 3:
        return None
    return BondTable(start=start, end=end, rows=tuple(rows), unknown_identifiers=tuple(unknown_ids))


def parse_counted_roster(payload: bytes, start: int) -> tuple[list[RosterChar], list[RosterItem], int] | None:
    """按自带计数解析拥有表（干员与装备），返回 (chars, items, end_offset)。"""
    if start < 0 or start + 2 > len(payload):
        return None
    count = _u16(payload, start)
    if count > 40:
        return None
    off = start + 2
    chars: list[RosterChar] = []
    for _ in range(count):
        if off + 11 > len(payload):
            return None
        entity_id = _u32(payload, off)
        if entity_id == 0:
            return None
        equip_count = _u16(payload, off + 4)
        if equip_count > 64:
            return None
        end = off + 11 + 4 * equip_count
        if end > len(payload):
            return None
        equips = tuple(_u32(payload, off + 6 + 4 * k) for k in range(equip_count))
        chess = _u16(payload, off + 6 + 4 * equip_count)
        chars.append(RosterChar(entity_id=entity_id, chess=chess, equips=equips))
        off = end
    if off + 2 > len(payload):
        return None
    item_count = _u16(payload, off)
    if item_count > 64 or off + 2 + 6 * item_count > len(payload):
        return None
    off += 2
    items: list[RosterItem] = []
    for _ in range(item_count):
        entity_id = _u32(payload, off)
        chess = _u16(payload, off + 4)
        items.append(RosterItem(entity_id=entity_id, chess=chess))
        off += 6
    return chars, items, off


def counted_roster_end(payload: bytes, start: int) -> int | None:
    parsed = parse_counted_roster(payload, start)
    return parsed[2] if parsed is not None else None


def parse_player_bond_table(
    payload: bytes,
    shelf: int,
    identifiers: frozenset[int] | set[int],
) -> BondTable | None:
    """302/306/354：货架 -> 1B -> 拥有表 -> 00 00 -> 布局 -> 盟约表。"""
    if shelf < 0 or shelf >= len(payload) or payload[shelf] > 6:
        return None
    roster_off = shelf + 2 + 5 * payload[shelf]
    end = counted_roster_end(payload, roster_off)
    if end is None or end + 4 > len(payload) or _u16(payload, end) != 0:
        return None
    units = _u16(payload, end + 2)
    if units > 40:
        return None
    return parse_bond_table(payload, end + 4 + 10 * units, identifiers)


def parse_team_bond_tables(payload: bytes, identifiers: frozenset[int] | set[int]) -> list[PlayerBondTable]:
    """302：扫描全部经段头与盟约表交叉确认的玩家段。"""
    if len(payload) < 3 or not identifiers:
        return []
    found: dict[int, PlayerBondTable] = {}
    ambiguous: set[int] = set()
    for shelf in range(16, len(payload)):
        at = shelf - 16
        if payload[at] != 0 or payload[at + 1] != 0 or payload[at + 2] != 0 or payload[at + 5] != 0:
            continue
        seat = payload[at + 4]
        if (
            seat < 1
            or seat > 4
            or payload[at + 6] > 120
            or payload[at + 7] != payload[2]
            or payload[at + 8] < 1
            or payload[at + 8] > 6
        ):
            continue
        table = parse_player_bond_table(payload, shelf, identifiers)
        if table is None:
            continue
        if seat in found:
            ambiguous.add(seat)
        found[seat] = PlayerBondTable(seat=seat, table=table, shelf=shelf)
    return [p for s, p in found.items() if s not in ambiguous]


def parse_player_extra_enemies(payload: bytes, bond_end: int) -> list[ExtraEnemyEntry] | None:
    """解析盟约表末尾追加敌人表（鸭爵替换怪/悬赏怪）。"""
    if bond_end < 0 or bond_end + 5 > len(payload):
        return None
    if payload[bond_end] != 0 or payload[bond_end + 1] != 0 or payload[bond_end + 2] > 20:
        return None
    count = _u16(payload, bond_end + 3)
    if count > 20:
        return None
    off = bond_end + 5
    out: list[ExtraEnemyEntry] = []
    for _ in range(count):
        if off + 6 > len(payload):
            return None
        eff_inst = _u32(payload, off)
        slen = _u16(payload, off + 4)
        off += 6
        if slen < 4 or slen > 96 or off + slen + 6 > len(payload):
            return None
        try:
            eid = payload[off : off + slen].decode("ascii")
        except UnicodeDecodeError:
            return None
        off += slen
        if not _RE_ENEMY_ID.match(eid):
            return None
        cnt = payload[off]
        off += 2
        reward = _u32(payload, off)
        off += 4
        if not cnt or cnt > 30:
            return None
        out.append(ExtraEnemyEntry(effect_inst_id=eff_inst, id=eid, count=cnt, reward=reward))
    return out


def parse_layout_receipt(payload: bytes, identifiers: frozenset[int] | set[int]) -> LayoutReceipt | None:
    """
    s2c:328 布局回执与盟约增量：`[seat:u8][unitCount:u16][10B*u][bondCount:u16][7B*b]`。
    保留精确总帧长锚点与严格行不变量，不再因新增未知盟约 ID 丢弃整帧，
    表外 `identifier` 保留并上报至 `unknown_identifiers`。
    """
    if len(payload) < 5:
        return None
    seat = payload[0]
    if seat < 1 or seat > 4:
        return None
    unit_count = _u16(payload, 1)
    if unit_count > 40:
        return None
    bond_off = 3 + 10 * unit_count
    if bond_off + 2 > len(payload):
        return None
    bond_count = _u16(payload, bond_off)
    if bond_count > 64:
        return None
    end = bond_off + 2 + 7 * bond_count
    if end != len(payload):
        return None

    seen: set[int] = set()
    rows: list[BondState] = []
    unknown_ids: list[int] = []
    for i in range(bond_count):
        at = bond_off + 2 + 7 * i
        ident = payload[at + 5]
        if (
            payload[at] > 1
            or payload[at + 3] != 0
            or payload[at + 4] != 0
            or ident == 0
            or ident in seen
        ):
            return None
        seen.add(ident)
        if identifiers and ident not in identifiers:
            unknown_ids.append(ident)
        rows.append(
            BondState(
                identifier=ident,
                stack_count=_u16(payload, at + 1),
                char_count=payload[at + 6],
                active=(payload[at] == 1),
            )
        )

    units: list[UnitPos] = []
    for k in range(unit_count):
        base = 3 + 10 * k
        units.append(
            UnitPos(
                e=_u32(payload, base),
                x=_i16(payload, base + 4),
                y=_i16(payload, base + 6),
                d=payload[base + 8],
                f=payload[base + 9],
            )
        )
    return LayoutReceipt(seat=seat, units=tuple(units), rows=tuple(rows), unknown_identifiers=tuple(unknown_ids))


def _layout_matches_roster(
    payload: bytes,
    roster_end: int,
    chars: list[RosterChar],
    items: list[RosterItem],
) -> bool:
    """校验拥有表紧随其后的布局段是否与实体集合精确自洽，用于表外 ID 容错抗噪声。"""
    owned = {c.entity_id for c in chars} | {it.entity_id for it in items}
    if not owned:
        return False
    for pad in (2, 0):
        if pad == 2:
            if roster_end + 4 > len(payload) or _u16(payload, roster_end) != 0:
                continue
            base = roster_end + 2
        else:
            if roster_end + 2 > len(payload):
                continue
            base = roster_end
        count = _u16(payload, base)
        if count < 1 or count > 40 or base + 2 + 10 * count > len(payload):
            continue
        seen_units: set[int] = set()
        ok = True
        for k in range(count):
            pos = base + 2 + 10 * k
            eid = _u32(payload, pos)
            x = _i16(payload, pos + 4)
            y = _i16(payload, pos + 6)
            d = payload[pos + 8]
            f = payload[pos + 9]
            if (
                eid == 0
                or eid >= 100000
                or eid not in owned
                or d > 3
                or f > 3
                or not (-2 <= x <= 8)
                or not (-16 <= y <= 16)
            ):
                ok = False
                break
            if f != 3:
                if eid in seen_units:
                    ok = False
                    break
                seen_units.add(eid)
        if ok:
            return True
    return False


def _validate_fallback_roster_bytes(
    payload: bytes,
    char_start: int,
    chars: list[RosterChar],
    items: list[RosterItem],
    char_ids: dict[int, str],
    *,
    max_eid: int = 100000,
    max_equip: int = 8,
) -> bool:
    """校验回落路径拥有表全部字节级不变量（实体 ID 非零唯一、装备归属自洽、尾标 00 00 01）。"""
    seen: set[int] = set()
    item_eids: set[int] = set()
    for it in items:
        if it.entity_id == 0 or it.entity_id >= max_eid or it.entity_id in seen or it.chess >= 10000:
            return False
        seen.add(it.entity_id)
        item_eids.add(it.entity_id)
    off = char_start
    for ch in chars:
        if ch.entity_id == 0 or ch.entity_id >= max_eid or ch.entity_id in seen or ch.chess >= 10000:
            return False
        seen.add(ch.entity_id)
        if off + 11 > len(payload):
            return False
        equip_count = _u16(payload, off + 4)
        if equip_count > max_equip or equip_count != len(ch.equips):
            return False
        need = 11 + 4 * equip_count
        if off + need > len(payload):
            return False
        if _u16(payload, off + 8 + 4 * equip_count) != 0:
            return False
        tail_b = payload[off + 10 + 4 * equip_count]
        if ch.chess not in char_ids:
            if tail_b != 1:
                return False
        else:
            if not (1 <= tail_b <= 32):
                return False
        for eq_eid in ch.equips:
            if eq_eid == 0 or eq_eid not in item_eids:
                return False
        off += need
    return True


def _parse_at_strict(
    payload: bytes,
    start: int,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
) -> tuple[list[RosterChar], list[RosterItem], int, int] | None:
    off = start
    chars: list[RosterChar] = []
    while off + 11 <= len(payload):
        entity_id = _u32(payload, off)
        equip_count = _u16(payload, off + 4)
        if entity_id == 0 or equip_count > 6:
            break
        need = 6 + 4 * equip_count + 5
        if off + need > len(payload):
            break
        equips = tuple(_u32(payload, off + 6 + 4 * k) for k in range(equip_count))
        chess = _u16(payload, off + 6 + 4 * equip_count)
        if chess not in char_ids:
            break
        if _u16(payload, off + 8 + 4 * equip_count) != 0 or payload[off + 10 + 4 * equip_count] != 1:
            break
        chars.append(RosterChar(entity_id=entity_id, chess=chess, equips=equips))
        off += need
        if len(chars) > 40:
            break
    char_end = off
    if char_end + 2 > len(payload):
        return None
    count = _u16(payload, char_end)
    if count > 64:
        return None
    off = char_end + 2
    items: list[RosterItem] = []
    for _ in range(count):
        if off + 6 > len(payload):
            return None
        entity_id = _u32(payload, off)
        chess = _u16(payload, off + 4)
        if chess not in item_ids:
            return None
        items.append(RosterItem(entity_id=entity_id, chess=chess))
        off += 6
    return chars, items, char_end, off


def _parse_at_structural_fallback(
    payload: bytes,
    start: int,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
) -> tuple[list[RosterChar], list[RosterItem], int, int] | None:
    """
    当白名单路径因表外新干员/新装备失败时，基于严格结构不变量与紧随其后的布局段精确交叉校验回落解析。
    """
    # 1) 若 start-2 恰好为计数拥有表头，优先用 parse_counted_roster 精确锚定边界
    if start >= 2:
        counted = parse_counted_roster(payload, start - 2)
        if counted is not None:
            c_chars, c_items, c_end = counted
            if (c_chars or c_items) and (
                any(c.chess not in char_ids for c in c_chars)
                or any(it.chess not in item_ids for it in c_items)
            ):
                if _validate_fallback_roster_bytes(
                    payload, start, c_chars, c_items, char_ids, max_eid=100000, max_equip=8
                ) and _layout_matches_roster(payload, c_end, c_chars, c_items):
                    c_char_end = c_end - 2 - 6 * len(c_items)
                    return c_chars, c_items, c_char_end, c_end

    # 2) 无计数前缀时按严格尾标 00 00 01 顺序步进，再强制校验紧随布局段精确匹配
    off = start
    chars: list[RosterChar] = []
    seen_chars: set[int] = set()
    while off + 11 <= len(payload) and len(chars) < 40:
        entity_id = _u32(payload, off)
        equip_count = _u16(payload, off + 4)
        if entity_id == 0 or entity_id >= 100000 or entity_id in seen_chars or equip_count > 8:
            break
        need = 11 + 4 * equip_count
        if off + need > len(payload):
            break
        chess = _u16(payload, off + 6 + 4 * equip_count)
        if chess >= 10000:
            break
        if _u16(payload, off + 8 + 4 * equip_count) != 0 or payload[off + 10 + 4 * equip_count] != 1:
            break
        equips = tuple(_u32(payload, off + 6 + 4 * k) for k in range(equip_count))
        chars.append(RosterChar(entity_id=entity_id, chess=chess, equips=equips))
        seen_chars.add(entity_id)
        off += need
    char_end = off
    if char_end + 2 > len(payload):
        return None
    count = _u16(payload, char_end)
    if count > 64 or char_end + 2 + 6 * count > len(payload):
        return None
    off = char_end + 2
    items: list[RosterItem] = []
    for _ in range(count):
        entity_id = _u32(payload, off)
        chess = _u16(payload, off + 4)
        if entity_id == 0 or entity_id >= 100000 or chess >= 10000:
            return None
        items.append(RosterItem(entity_id=entity_id, chess=chess))
        off += 6
    if not chars and not items:
        return None
    if not (
        any(c.chess not in char_ids for c in chars)
        or any(it.chess not in item_ids for it in items)
    ):
        return None
    if not _validate_fallback_roster_bytes(
        payload, start, chars, items, char_ids, max_eid=100000, max_equip=8
    ):
        return None
    if not _layout_matches_roster(payload, off, chars, items):
        return None
    return chars, items, char_end, off


def parse_at(
    payload: bytes,
    start: int,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
) -> tuple[list[RosterChar], list[RosterItem], int, int] | None:
    """在指定偏移尝试解析一段拥有表（优先严格白名单，表外新 ID 时经布局交叉验证安全回落）。"""
    strict = _parse_at_strict(payload, start, char_ids, item_ids)
    if strict is not None:
        s_chars, s_items, _s_cend, s_end = strict
        if (s_chars or s_items) and _layout_matches_roster(payload, s_end, s_chars, s_items):
            return strict
        fb = _parse_at_structural_fallback(payload, start, char_ids, item_ids)
        if fb is not None and (len(fb[0]) + len(fb[1])) > (len(s_chars) + len(s_items)):
            return fb
        return strict
    return _parse_at_structural_fallback(payload, start, char_ids, item_ids)


def parse_roster(
    payload: bytes,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
    start_hint: int = 0,
) -> Roster | None:
    """在负载前部扫描条数最多的拥有表。"""
    best: tuple[int, list[RosterChar], list[RosterItem], int, int] | None = None
    limit = min(len(payload) - 12, max(160, start_hint))
    for start in range(start_hint, max(start_hint, limit)):
        parsed = parse_at(payload, start, char_ids, item_ids)
        if parsed is None:
            continue
        chars, items, _char_end, roster_end = parsed
        if any(c.entity_id >= 100000 for c in chars):
            continue
        score = len(chars) + len(items)
        if best is None or score > best[0]:
            best = (score, chars, items, start, roster_end)
    if best is None:
        return None
    b_chars, b_items = best[1], best[2]
    unk_chars = tuple(dict.fromkeys(c.chess for c in b_chars if c.chess not in char_ids))
    unk_items = tuple(dict.fromkeys(it.chess for it in b_items if it.chess not in item_ids))
    return Roster(
        chars=tuple(b_chars),
        items=tuple(b_items),
        start=best[3],
        end=best[4],
        unknown_char_ids=unk_chars,
        unknown_item_ids=unk_items,
    )


def parse_player_contents(
    payload: bytes,
    shelf: int,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
) -> tuple[Roster, tuple[UnitPos, ...], int] | None:
    """
    从已知货架偏移按计数精确读取完整拥有表与布局。
    优先严格白名单路径；遇到表外新干员/新装备时，仅在计数结构、实体唯一、尾标与布局段完全自洽时回落保留，
    并将未知棋子/装备 ID 记入 `Roster.unknown_char_ids` / `Roster.unknown_item_ids`。
    """
    if shelf < 0 or shelf >= len(payload) or payload[shelf] > 6:
        return None
    start = shelf + 2 + 5 * payload[shelf]
    parsed = parse_counted_roster(payload, start)
    if parsed is None:
        return None
    raw_chars, raw_items, roster_end = parsed
    if roster_end + 4 > len(payload) or _u16(payload, roster_end) != 0:
        return None

    seen: set[int] = set()
    unk_chars_list: list[int] = []
    unk_items_list: list[int] = []
    for ch in raw_chars:
        if ch.entity_id == 0 or ch.entity_id in seen:
            return None
        seen.add(ch.entity_id)
        if ch.chess not in char_ids and ch.chess not in unk_chars_list:
            unk_chars_list.append(ch.chess)
    for it in raw_items:
        if it.entity_id == 0 or it.entity_id in seen:
            return None
        seen.add(it.entity_id)
        if it.chess not in item_ids and it.chess not in unk_items_list:
            unk_items_list.append(it.chess)

    count = _u16(payload, roster_end + 2)
    end = roster_end + 4 + 10 * count
    if count > 40 or end > len(payload):
        return None
    units: list[UnitPos] = []
    seen_units: set[int] = set()
    for i in range(count):
        at = roster_end + 4 + 10 * i
        eid = _u32(payload, at)
        flag = payload[at + 9]
        if eid == 0:
            return None
        if flag != 3:
            if eid in seen_units:
                return None
            seen_units.add(eid)
        units.append(
            UnitPos(
                e=eid,
                x=_i16(payload, at + 4),
                y=_i16(payload, at + 6),
                d=payload[at + 8],
                f=flag,
            )
        )

    # 严格白名单快速路径（100% 保持原行为）
    if not unk_chars_list and not unk_items_list:
        roster = Roster(chars=tuple(raw_chars), items=tuple(raw_items), start=start, end=roster_end)
        return roster, tuple(units), end

    # 表外 ID 结构不变量回落验证（严防随机噪声/错位偏移）
    if not _validate_fallback_roster_bytes(
        payload, start + 2, raw_chars, raw_items, char_ids, max_eid=1_000_000, max_equip=8
    ):
        return None
    for u in units:
        if (
            u.e not in seen
            or u.d > 3
            or u.f > 3
            or not (-2 <= u.x <= 8)
            or not (-16 <= u.y <= 16)
        ):
            return None
    if not units and end != len(payload) and not _has_plausible_bond_table_at(payload, end):
        return None

    roster = Roster(
        chars=tuple(raw_chars),
        items=tuple(raw_items),
        start=start,
        end=roster_end,
        unknown_char_ids=tuple(unk_chars_list),
        unknown_item_ids=tuple(unk_items_list),
    )
    return roster, tuple(units), end


def parse_layout(payload: bytes) -> tuple[UnitPos, ...] | None:
    """c2s:327：3 字节头 + 每条 10 字节布局。"""
    if len(payload) < 3:
        return None
    count = payload[2]
    if len(payload) != 3 + 10 * count:
        return None
    units: list[UnitPos] = []
    for k in range(count):
        base = 3 + 10 * k
        units.append(
            UnitPos(
                e=_u32(payload, base),
                x=_i16(payload, base + 4),
                y=_i16(payload, base + 6),
                d=payload[base + 8],
                f=payload[base + 9],
            )
        )
    return tuple(units)


def parse_shop(payload: bytes, offset: int = 19) -> list[Offer] | None:
    """货架：354 偏移 19，306 偏移 12，302 由段头定位 shelf。"""
    if len(payload) < offset + 7:
        return None
    count = payload[offset]
    if count < 1 or count > 6:
        return None
    offers: list[Offer] = []
    for i in range(count):
        base = offset + 1 + 5 * i
        if base + 5 > len(payload):
            return None
        offers.append(
            Offer(
                index=payload[base],
                price=payload[base + 1],
                chess=_u16(payload, base + 2),
                flag=payload[base + 4],
            )
        )
    return offers


def parse_diy_map(payload: bytes) -> dict[str, str]:
    """从 s2c:300 提取自选编队槽位 `tier:slot -> charId` 映射。"""
    out: dict[str, str] = {}
    conflicts: set[str] = set()
    text = payload.decode("latin-1")
    for m in _RE_DIY_KEY.finditer(text):
        after = m.end()
        if after + 2 > len(text):
            continue
        slen = ord(text[after]) * 256 + ord(text[after + 1])
        if slen < 6 or slen > 64 or after + 2 + slen > len(text):
            continue
        char_id = text[after + 2 : after + 2 + slen]
        if not _RE_CHAR_ID.match(char_id):
            continue
        key = f"{m.group(1)}:{m.group(2)}"
        if key in conflicts:
            continue
        prev = out.get(key)
        if prev is not None and prev != char_id:
            out.pop(key, None)
            conflicts.add(key)
        else:
            out[key] = char_id
    return out


def _loadout_diy_slots(group: ChessPlayerLoadouts) -> dict[str, str] | None:
    """None means no DIY rows. Conflicting or invalid rows prohibit a loose-map fallback."""
    slots: dict[str, str] = {}
    for entry in group.entries:
        if "_diy" not in entry.chess_id:
            continue
        m = re.fullmatch(r"chess_char_([56])_diy([1-9]\d*)_[ab]", entry.chess_id)
        if not m or entry.char_type != 3 or not _RE_CHAR_ID.fullmatch(entry.char_id):
            return {}
        key = f"{m[1]}:{m[2]}"
        if slots.setdefault(key, entry.char_id) != entry.char_id:
            return {}
    return slots or None


def _read_bond_ban_map_at(buf: bytes, off: int) -> tuple[list[str], dict[str, list[int]], int] | None:
    if off < 0 or off + 2 > len(buf):
        return None
    bond_count = _u16(buf, off)
    if bond_count < 1 or bond_count > 24:
        return None
    p = off + 2
    bonds: list[str] = []
    bmap: dict[str, list[int]] = {}
    for _ in range(bond_count):
        b_tok = _read_utf8_str(buf, p, 32)
        if b_tok is None:
            return None
        b_str, p = b_tok
        if not _RE_BOND_SHIP.match(b_str) or b_str in bmap:
            return None
        if p + 2 > len(buf):
            return None
        n = _u16(buf, p)
        p += 2
        if n > 40 or p + 2 * n > len(buf):
            return None
        ids = [_u16(buf, p + 2 * k) for k in range(n)]
        p += 2 * n
        bonds.append(b_str)
        bmap[b_str] = ids
    return bonds, bmap, p


def resolve_room_bans(
    payload: dict[str, Any], *, briefing_core: set[str] | None = None,
) -> dict[str, Any]:
    """802 lists candidates, including after confirmation. Their order does not identify the pick.

    A verified briefing can identify a group by its exact core bans. Without one,
    publish a field only if every possible group agrees on the entire set.
    Omitted fields mean unknown, while an empty list explicitly clears a ban.
    """
    keys = ("banned_core", "banned_add", "banned_bond_ids")
    # Older replay records also copied the first candidate into the top level.
    result = {k: v for k, v in payload.items() if k not in keys}
    groups = payload.get("ban_sets")
    if not isinstance(groups, (list, tuple)) or not groups or not all(isinstance(g, dict) for g in groups):
        return result

    def members(group: dict[str, Any], key: str) -> frozenset[str] | None:
        values = group.get(key)
        if isinstance(values, (list, tuple)) and all(isinstance(v, str) and v for v in values):
            return frozenset(values)
        return None

    if briefing_core and len(groups) > 1:
        matches = [g for g in groups if members(g, "banned_core") == briefing_core]
        if matches:
            groups = matches
    for key in keys:
        agreed = members(groups[0], key)
        if agreed is not None and all(members(g, key) == agreed for g in groups[1:]):
            result[key] = list(groups[0][key])
    return result


def parse_room_ban_pool(payload: bytes) -> RoomBanPoolData | None:
    """解析房间服 s2c:802（端口 6000-6009）赛前 Ban 池与房间态。"""
    if len(payload) < 18:
        return None
    state = payload[8]
    mode_tok = _read_utf8_str(payload, 11, 64)
    if mode_tok is None or not _RE_MODE_ID.match(mode_tok[0]):
        return None
    mode_id, next_off = mode_tok
    latin = payload.decode("latin-1")
    addr_m = _RE_BATTLE_ADDR.search(latin)
    battle_addr = addr_m.group(0) if addr_m else None
    if state < 5:
        return RoomBanPoolData(state=state, mode_id=mode_id, battle_addr=battle_addr, sets=())

    for off in range(next_off, max(next_off, len(payload) - 8)):
        set_count = _u16(payload, off)
        if set_count < 1 or set_count > 4:
            continue
        p = off + 2
        sets: list[BanPoolSetData] = []
        ok = True
        for s in range(set_count):
            if p + 3 > len(payload) or payload[p] != s:
                ok = False
                break
            p += 1
            parsed = _read_bond_ban_map_at(payload, p)
            if parsed is None:
                ok = False
                break
            bonds, bmap, p = parsed
            sets.append(BanPoolSetData(index=s, banned_bonds=tuple(bonds), banned_map=bmap))
        if ok and len(sets) == set_count:
            return RoomBanPoolData(state=state, mode_id=mode_id, battle_addr=battle_addr, sets=tuple(sets))
    return RoomBanPoolData(state=state, mode_id=mode_id, battle_addr=battle_addr, sets=())


def parse_chess_header(payload: bytes) -> ChessHeader | None:
    """解析 s2c:300 头部：modeId / mapId / bossId / hiddenBossId。"""
    off = 0
    tokens: list[str] = []
    for _ in range(2):
        if off + 2 > len(payload):
            return None
        slen = _u16(payload, off)
        off += 2
        if slen < 1 or slen > 64 or off + slen > len(payload):
            return None
        try:
            tokens.append(payload[off : off + slen].decode("ascii"))
        except UnicodeDecodeError:
            return None
        off += slen
    if not _RE_MODE_ID.match(tokens[0]) or not _RE_MAP_ID.match(tokens[1]):
        return None
    bosses: list[str] = []
    for _ in range(2):
        if off + 2 > len(payload):
            break
        slen = _u16(payload, off)
        off += 2
        if slen > 64 or off + slen > len(payload):
            break
        try:
            bosses.append(payload[off : off + slen].decode("ascii"))
        except UnicodeDecodeError:
            break
        off += slen
    boss_id = bosses[0] if len(bosses) >= 1 and _RE_BOSS_ID.match(bosses[0]) else None
    hidden_boss_id = bosses[1] if len(bosses) >= 2 and _RE_BOSS_ID.match(bosses[1]) else None
    return ChessHeader(mode_id=tokens[0], map_id=tokens[1], boss_id=boss_id, hidden_boss_id=hidden_boss_id)


def parse_chess_ban_pool(payload: bytes) -> ChessBanPoolData | None:
    """解析 s2c:300 头部及玩家段中的本局权威 Ban 位。"""
    off = 0
    for i in range(4):
        tok = _read_utf8_str(payload, off, 64)
        if tok is None:
            return None
        sval, off = tok
        if i == 0 and not _RE_MODE_ID.match(sval):
            return None
        if i == 1 and not _RE_MAP_ID.match(sval):
            return None
    if off + 7 > len(payload):
        return None
    off += 5  # seed(u32) + flag(u8)
    count = _u16(payload, off)
    off += 2
    if count < 1 or count > 24:
        return None
    banned_bonds: list[str] = []
    for _ in range(count):
        b_tok = _read_utf8_str(payload, off, 32)
        if b_tok is None or not _RE_BOND_SHIP.match(b_tok[0]):
            return None
        banned_bonds.append(b_tok[0])
        off = b_tok[1]
    expected = set(banned_bonds)
    banned_map: dict[str, list[int]] = {}
    for p in range(off, max(off, len(payload) - 8)):
        if _u16(payload, p) != len(banned_bonds):
            continue
        parsed = _read_bond_ban_map_at(payload, p)
        if parsed is None:
            continue
        pbonds, pmap, _nxt = parsed
        if all(b in expected for b in pbonds):
            banned_map = pmap
            break
    return ChessBanPoolData(banned_bonds=tuple(banned_bonds), banned_map=banned_map)


def parse_chess_players(payload: bytes) -> list[ChessPlayerProfile]:
    """解析 s2c:300 内的全队玩家档案（uid / seat / nick / 初始策略 band_*）。"""
    if len(payload) < 32:
        return []
    latin = payload.decode("latin-1")
    anchors: list[tuple[str, int, int]] = []
    for m in _RE_UID_DIGITS.finditer(latin):
        pos = m.start()
        uid = m.group(0)
        if pos < 2 or _u16(payload, pos - 2) != len(uid):
            continue
        after_uid = pos + len(uid)
        if after_uid + 18 > len(payload):
            continue
        seat = payload[after_uid]
        pool_count = _u16(payload, after_uid + 1)
        if seat < 1 or seat > 4 or pool_count < 10 or pool_count > 250:
            continue
        first_key = _read_utf8_str(payload, after_uid + 3, 64)
        if first_key is None or not first_key[0].startswith("chess_char_"):
            continue
        anchors.append((uid, seat, after_uid + 3))

    out: list[ChessPlayerProfile] = []
    seen_seat: set[int] = set()
    for i, (uid, seat, start) in enumerate(anchors):
        if seat in seen_seat:
            continue
        limit = anchors[i + 1][2] if i + 1 < len(anchors) else len(payload)
        seg_latin = payload[start:limit].decode("latin-1")
        bm = _RE_BAND_SEARCH.search(seg_latin)
        if bm is None:
            continue
        bpos = start + bm.start()
        if bpos < 2 or _u16(payload, bpos - 2) != len(bm.group(0)):
            continue
        nick = _read_utf8_str(payload, bpos + len(bm.group(0)), 96)
        nick_num = _read_utf8_str(payload, nick[1], 16) if nick else None
        if not nick or not nick_num or not _RE_NICK_NUM.match(nick_num[0]):
            continue
        av_type = _read_utf8_str(payload, nick_num[1], 32)
        av_id = _read_utf8_str(payload, av_type[1], 128) if av_type else None
        assist_char = _read_utf8_str(payload, av_id[1], 128) if av_id else None
        assist_skin = _read_utf8_str(payload, assist_char[1], 128) if assist_char else None
        namecard_id = ""
        if assist_skin:
            nc = _read_utf8_str(payload, assist_skin[1] + 5, 128)
            if nc and _RE_NAMECARD.match(nc[0]):
                namecard_id = nc[0]
        seen_seat.add(seat)
        out.append(
            ChessPlayerProfile(
                seat=seat,
                uid=uid,
                nick=nick[0],
                nick_num=nick_num[0],
                avatar_type=av_type[0] if av_type else "",
                avatar_id=av_id[0] if av_id else "",
                assistant_char_id=assist_char[0] if assist_char else "",
                namecard_id=namecard_id,
                initial_band_id=bm.group(0),
            )
        )
    out.sort(key=lambda x: x.seat)
    return out


def parse_chess_loadouts(payload: bytes) -> list[ChessPlayerLoadouts]:
    """解析 s2c:300 内全队干员配置池。"""
    if len(payload) < 32:
        return []
    latin = payload.decode("latin-1")
    out: list[ChessPlayerLoadouts] = []
    seen_seat: set[int] = set()
    for m in _RE_UID_DIGITS.finditer(latin):
        pos = m.start()
        uid = m.group(0)
        if pos < 2 or _u16(payload, pos - 2) != len(uid):
            continue
        after_uid = pos + len(uid)
        if after_uid + 18 > len(payload):
            continue
        seat = payload[after_uid]
        pool_count = _u16(payload, after_uid + 1)
        if seat < 1 or seat > 4 or seat in seen_seat or pool_count < 10 or pool_count > 250:
            continue
        first_key = _read_utf8_str(payload, after_uid + 3, 64)
        if first_key is None or not first_key[0].startswith("chess_char_"):
            continue
        off = after_uid + 3
        entries: list[ChessOperatorLoadout] = []
        valid = True
        for _ in range(pool_count):
            t1 = _read_utf8_str(payload, off, 64)
            t2 = _read_utf8_str(payload, t1[1], 64) if t1 else None
            t3 = _read_utf8_str(payload, t2[1], 64) if t2 else None
            t4 = _read_utf8_str(payload, t3[1], 64) if t3 else None
            t5 = _read_utf8_str(payload, t4[1], 64) if t4 else None
            t6 = _read_utf8_str(payload, t5[1], 128) if t5 else None
            if not (t1 and t2 and t3 and t4 and t5 and t6):
                valid = False
                break
            if not t1[0].startswith("chess_char_") or not t2[0].startswith("char_"):
                valid = False
                break
            off = t6[1]
            if off + 5 > len(payload):
                valid = False
                break
            char_type = payload[off]
            potential_rank = payload[off + 1]
            skill_index = payload[off + 2]
            bond_count = _u16(payload, off + 3)
            off += 5
            if potential_rank > 5 or (skill_index > 2 and skill_index != 255) or bond_count > 16:
                valid = False
                break
            bond_list: list[str] = []
            for _ in range(bond_count):
                bt = _read_utf8_str(payload, off, 64)
                if not bt or not bt[0]:
                    valid = False
                    break
                bond_list.append(bt[0])
                off = bt[1]
            if not valid or off + 1 > len(payload):
                valid = False
                break
            off += 1
            entries.append(
                ChessOperatorLoadout(
                    chess_id=t1[0],
                    char_id=t2[0],
                    tmpl_id=t3[0],
                    cultivate_effect_id=t4[0],
                    current_equip=t5[0],
                    skin_id=t6[0],
                    char_type=char_type,
                    potential_rank=potential_rank,
                    skill_index=skill_index,
                    bond_list=tuple(bond_list),
                )
            )
        if not valid:
            continue
        band_tok = _read_utf8_str(payload, off, 64)
        if band_tok is None or not _RE_BAND_ID.match(band_tok[0]):
            continue
        seen_seat.add(seat)
        out.append(ChessPlayerLoadouts(seat=seat, uid=uid, entries=tuple(entries)))
    out.sort(key=lambda x: x.seat)
    return out


def _find_chess_enemy_types(payload: bytes, valid_types: frozenset[str] | set[str]) -> tuple[int, list[str]] | None:
    if not valid_types or len(payload) < 6:
        return None
    start = max(0, len(payload) - 96)
    for off in range(start, len(payload) - 3):
        count = _u16(payload, off)
        if count < 1 or count > 6:
            continue
        p = off + 2
        found: list[str] = []
        ok = True
        for _ in range(count):
            if p + 2 > len(payload):
                ok = False
                break
            slen = _u16(payload, p)
            p += 2
            if slen < 2 or slen > 24 or p + slen > len(payload):
                ok = False
                break
            try:
                tok = payload[p : p + slen].decode("ascii")
            except UnicodeDecodeError:
                ok = False
                break
            p += slen
            if tok not in valid_types or tok in found:
                ok = False
                break
            found.append(tok)
        if ok and p == len(payload):
            return off, found
    return None


def parse_chess_sync_tail(payload: bytes, valid_types: frozenset[str] | set[str] | None = None) -> bytes | None:
    """提取 s2c:300 最后一个玩家 bannedMap 之后重连内嵌的 s2c:302 字节切片。"""
    off = 0
    for i in range(4):
        tok = _read_utf8_str(payload, off, 64)
        if tok is None:
            return None
        sval, off = tok
        if i == 0 and not _RE_MODE_ID.match(sval):
            return None
        if i == 1 and not _RE_MAP_ID.match(sval):
            return None
    if off + 7 > len(payload):
        return None
    off += 5  # seed(u32) + flag(u8)
    count = _u16(payload, off)
    off += 2
    if count < 1 or count > 24:
        return None
    expected: set[str] = set()
    for _ in range(count):
        b_tok = _read_utf8_str(payload, off, 32)
        if b_tok is None or not _RE_BOND_SHIP.match(b_tok[0]):
            return None
        expected.add(b_tok[0])
        off = b_tok[1]
    last_end = -1
    p = off
    while p + 8 < len(payload):
        if _u16(payload, p) == count:
            parsed = _read_bond_ban_map_at(payload, p)
            if parsed is not None and all(b in expected for b in parsed[0]):
                last_end = parsed[2]
                p = parsed[2]
                continue
        p += 1
    if last_end < 0 or last_end + 11 > len(payload):
        return None
    tail_end = len(payload)
    if valid_types:
        footer = _find_chess_enemy_types(payload, valid_types)
        if footer is not None and footer[0] > last_end:
            tail_end = footer[0]
    if tail_end - last_end < 11:
        return None
    return payload[last_end:tail_end]


def parse_game_phase(payload: bytes) -> GamePhaseInfo | None:
    """s2c:302 头部：`[seat(0..4), code, round(1..30), deadline(8B)]`。"""
    if len(payload) < 11 or payload[0] > 4 or payload[2] < 1 or payload[2] > 30:
        return None
    code = payload[1]
    phase = _GAME_PHASE_BY_CODE.get(code)
    if phase is None:
        return None
    return GamePhaseInfo(round=payload[2], code=code, phase=phase)


def parse_decision_pool(payload: bytes) -> DecisionHeader | None:
    """解析 s2c:302 code=2 决策阶段候选池（含 picked_states / order / turn & phase deadline）。"""
    if len(payload) < 19 or payload[1] != 2:
        return None
    raw_phase_dl = _u64(payload, 3)
    phase_deadline_epoch_s = None if raw_phase_dl in (0, 0xFFFFFFFFFFFFFFFF) else int(raw_phase_dl)
    player_count = _u16(payload, 11)
    if player_count < 1 or player_count > 8:
        return None
    off = 13 + player_count * 14
    if off + 6 > len(payload):
        return None
    flag = _u32(payload, off)
    if flag == 0 or flag > 16:
        return None
    off += 4
    opt_count = _u16(payload, off)
    off += 2
    if opt_count < 1 or opt_count > 12:
        return None
    options: list[str] = []
    picked_states: list[int] = []
    for i in range(opt_count):
        if off + 2 > len(payload):
            return None
        slen = _u16(payload, off)
        off += 2
        if slen < 3 or slen > 64 or off + slen + 2 > len(payload):
            return None
        try:
            oid = payload[off : off + slen].decode("ascii")
        except UnicodeDecodeError:
            return None
        if not _RE_ASCII_IDENT.match(oid):
            return None
        off += slen
        idx = payload[off]
        picked = payload[off + 1]
        off += 2
        if idx != i or (picked > 4 and picked != 0xFF):
            return None
        options.append(oid)
        picked_states.append(int(picked))

    order_pairs: list[tuple[int, int]] = []
    event_id: str | None = None
    turn_deadline_epoch_s: int | None = None
    if off + 2 <= len(payload):
        order_count = _u16(payload, off)
        after_order = off + 2 + order_count * 2
        if 1 <= order_count <= 8 and after_order <= len(payload):
            for k in range(order_count):
                seat_b = payload[off + 2 + k * 2]
                state_b = payload[off + 2 + k * 2 + 1]
                order_pairs.append((int(seat_b), int(state_b)))
            if after_order + 2 <= len(payload):
                ev_len = _u16(payload, after_order)
                ev_end = after_order + 2 + ev_len
                if 3 <= ev_len <= 64 and ev_end <= len(payload):
                    try:
                        ev = payload[after_order + 2 : ev_end].decode("ascii")
                        if _RE_ASCII_IDENT.match(ev):
                            event_id = ev
                            if ev_end + 8 <= len(payload):
                                raw_turn_dl = _u64(payload, ev_end)
                                if raw_turn_dl not in (0, 0xFFFFFFFFFFFFFFFF):
                                    turn_deadline_epoch_s = int(raw_turn_dl)
                    except UnicodeDecodeError:
                        pass
    return DecisionHeader(
        options=tuple(options),
        event_id=event_id,
        picked_states=tuple(picked_states),
        order=tuple(order_pairs),
        turn_deadline_epoch_s=turn_deadline_epoch_s,
        phase_deadline_epoch_s=phase_deadline_epoch_s,
    )


def parse_decision_pick_s2c_332(payload: bytes) -> DecisionPickReceipt | None:
    """解析 s2c:332 决策阶段单步选卡回执：`[seat:u8, opt_idx:u8, next_deadline_epoch_s:u64(!Q), turn_seq:u8]`。"""
    if len(payload) < 11:
        return None
    seat = payload[0]
    if seat < 1 or seat > 4:
        return None
    opt_idx = payload[1]
    if opt_idx > 15:
        return None
    raw_dl = _u64(payload, 2)
    next_deadline_epoch_s = None if raw_dl in (0, 0xFFFFFFFFFFFFFFFF) else int(raw_dl)
    turn_seq = payload[10]
    if turn_seq > 16:
        return None
    return DecisionPickReceipt(
        seat=int(seat),
        opt_idx=int(opt_idx),
        next_deadline_epoch_s=next_deadline_epoch_s,
        turn_seq=int(turn_seq),
    )


def parse_decision_pick_c2s_331(payload: bytes) -> DecisionPickSubmit | None:
    """解析 c2s:331 决策阶段客户端选卡请求：`[opt_idx:u8]`。"""
    if len(payload) < 1:
        return None
    opt_idx = payload[0]
    if opt_idx > 15:
        return None
    return DecisionPickSubmit(opt_idx=int(opt_idx))


def parse_wave(payload: bytes, limit_offset: int, round_num: int) -> list[WaveEntry]:
    """解析 s2c:302 头部中的本回合出怪预览。"""
    end = max(0, min(limit_offset, len(payload)))
    text = payload[:end].decode("latin-1")
    out: list[WaveEntry] = []
    for m in _RE_WAVE_ENEMY.finditer(text):
        at = m.end()
        if at + 3 > end:
            continue
        count = payload[at + 1]
        if not count or count > 60:
            continue
        if payload[at + 2] != round_num:
            continue
        out.append(WaveEntry(id=m.group(0), index=payload[at], count=count, round=round_num))
    return out


def parse_spawn_plan(payload: bytes) -> list[SpawnPlanEntry] | None:
    """解析 c2s:303 全 15 回合出怪计划。"""
    if len(payload) < 2:
        return None
    total = _u16(payload, 0)
    if not total or total > 2000:
        return None
    off = 2
    out: list[SpawnPlanEntry] = []
    for _ in range(total):
        if off + 3 > len(payload):
            return None
        enemy_type = payload[off]
        slen = _u16(payload, off + 1)
        off += 3
        if slen < 1 or slen > 128 or off + slen + 3 > len(payload):
            return None
        try:
            eid = payload[off : off + slen].decode("ascii")
        except UnicodeDecodeError:
            return None
        off += slen
        if not _RE_ENEMY_ID.match(eid):
            return None
        action_index = struct.unpack_from("!b", payload, off)[0]
        count = payload[off + 1]
        rnd = payload[off + 2]
        off += 3
        if not count or count > 250 or rnd < 1 or rnd > 30:
            return None
        out.append(SpawnPlanEntry(id=eid, index=action_index, count=count, round=rnd, enemy_type=enemy_type))
    return out if off == len(payload) else None


def parse_command_tokens(payload: bytes) -> list[CommandToken]:
    """提取包中的策略指令记录（`aceffect_band_*`）。"""
    text = payload.decode("latin-1")
    out: list[CommandToken] = []
    for m in _RE_CMD_TOKEN.finditer(text):
        end = m.end()
        out.append(
            CommandToken(
                id=m.group(0),
                at=m.start(),
                cost=payload[end + 1] if end + 1 < len(payload) else 0,
                used=payload[end + 2] if end + 2 < len(payload) else 0,
                limit=payload[end + 3] if end + 3 < len(payload) else 0,
                complete=end + 3 < len(payload),
            )
        )
    return out


@dataclass(frozen=True)
class EnemyEffectInstance:
    """s2c:302 尾部全局敌人强化词条实例（保留同词条多次叠加与服务器实例序号）。"""

    id: str
    inst_id: int = 0


def parse_enemy_effect_instances(payload: bytes) -> list[EnemyEffectInstance]:
    """
    提取 `s2c:302` 尾部全局生效的 `aceffect_enemy_*` 敌人强化词条实例列表。
    优先匹配严格线格式 `[u16 count] + count * ([u16 strlen][ascii][u32 inst_id]) == len(payload)`
    并按 `inst_id` 升序稳定排序（还原逐回合生效顺序并保留多层叠加）；
    若帧格式变更或为合成片段则安全回落到明文正则提取。
    """
    hits = list(_RE_ENEMY_EFFECT_TOKEN_BYTES.finditer(payload))
    if not hits:
        return []
    first_pos = hits[0].start()
    if first_pos >= 4:
        cnt = _u16(payload, first_pos - 4)
        if 1 <= cnt <= 128:
            off = first_pos - 2
            parsed: list[tuple[int, EnemyEffectInstance]] = []
            ok = True
            for idx in range(cnt):
                if off + 2 > len(payload):
                    ok = False
                    break
                slen = _u16(payload, off)
                off += 2
                if slen < 15 or slen > 80 or off + slen + 4 > len(payload):
                    ok = False
                    break
                try:
                    eid = payload[off : off + slen].decode("ascii")
                except UnicodeDecodeError:
                    ok = False
                    break
                if not _RE_ENEMY_EFFECT_TOKEN.fullmatch(eid):
                    ok = False
                    break
                off += slen
                inst_id = _u32(payload, off)
                off += 4
                parsed.append((idx, EnemyEffectInstance(id=eid, inst_id=inst_id)))
            if ok and off == len(payload) and parsed:
                if all(item.inst_id > 0 for _, item in parsed):
                    parsed.sort(key=lambda pair: (pair[1].inst_id, pair[0]))
                return [item for _, item in parsed]

    return [EnemyEffectInstance(id=m.group(0).decode("ascii"), inst_id=0) for m in hits]


def parse_enemy_effect_tokens(payload: bytes) -> list[str]:
    """提取 `s2c:302` 中当前生效的 `aceffect_enemy_*` 词条 ID 列表（保留叠加层数与稳定顺序）。"""
    return [item.id for item in parse_enemy_effect_instances(payload)]


def read_seg_head(payload: bytes, shelf: int, *, verified: bool = False) -> SegHead | None:
    """读取 302 货架前 16 字节段头。"""
    if shelf < 16 or shelf > len(payload):
        return None
    head = payload[shelf - 16 : shelf]
    if head[0] != 0 or head[1] != 0 or head[2] != 0:
        return None
    if head[4] < 1 or head[4] > 4 or head[5] != 0:
        return None
    if not verified:
        if head[11] != 1 or any(head[i] != 0 for i in range(12, 16)):
            return None
    hp = head[6]
    rnd = head[7]
    level = head[8]
    gold = head[9]
    price = head[10]
    if not (
        hp <= 120
        and (verified or hp > 0)
        and 1 <= rnd <= 30
        and 1 <= level <= 6
        and (verified or (gold <= 99 and 1 <= price <= 30))
    ):
        return None
    return SegHead(shelf=shelf, seat=head[4], hp=hp, round=rnd, level=level, gold=gold, price=price)


def parse_seg_head(payload: bytes, roster_off: int) -> SegHead | None:
    if len(payload) < 3:
        return None
    for gap in range(5):
        for k in range(3, 7):
            shelf = roster_off - gap - 5 * k - 1
            if shelf < 16:
                continue
            offers = parse_shop(payload, shelf)
            if not offers or len(offers) != k:
                continue
            idxs = sorted(o.index for o in offers)
            if idxs != list(range(k)):
                continue
            head = read_seg_head(payload, shelf)
            if head is not None and head.round == payload[2]:
                return head
    return None


def find_local_head(payload: bytes, seat: int, round_num: int) -> SegHead | None:
    for shelf in range(16, len(payload)):
        head = read_seg_head(payload, shelf)
        if head is not None and head.seat == seat and head.round == round_num:
            return head
    return None


def parse_team_sync(
    payload: bytes,
    char_ids: dict[int, str],
    item_ids: dict[int, str],
) -> list[TeamSeg]:
    """302 兜底全队段解析器。"""
    found: dict[int, TeamSeg] = {}
    for off in range(max(0, len(payload) - 16)):
        parsed = parse_at(payload, off, char_ids, item_ids)
        if parsed is None:
            continue
        chars, items, _char_end, roster_end = parsed
        if not chars:
            continue
        if any(c.entity_id >= 100000 for c in chars) or any(it.entity_id >= 100000 for it in items):
            continue
        owned = {c.entity_id for c in chars} | {it.entity_id for it in items}
        for pad in (0, 1, 2, 3):
            base = roster_end + pad
            if base + 2 > len(payload):
                break
            count = _u16(payload, base)
            if count < 1 or count > 40 or base + 2 + 10 * count > len(payload):
                continue
            units: list[UnitPos] = []
            bad = False
            for k in range(count):
                pos = base + 2 + 10 * k
                eid = _u32(payload, pos)
                if eid == 0 or eid >= 100000:
                    bad = True
                    break
                units.append(
                    UnitPos(
                        e=eid,
                        x=_i16(payload, pos + 4),
                        y=_i16(payload, pos + 6),
                        d=payload[pos + 8],
                        f=payload[pos + 9],
                    )
                )
            if bad or len(units) != count:
                continue
            if sum(1 for u in units if u.e in owned) < 0.7 * count:
                continue
            seg_end = base + 2 + 10 * count
            keep = found.get(seg_end)
            if keep is None or len(chars) + len(items) > len(keep.chars) + len(keep.items):
                unk_c = tuple(dict.fromkeys(c.chess for c in chars if c.chess not in char_ids))
                unk_i = tuple(dict.fromkeys(it.chess for it in items if it.chess not in item_ids))
                found[seg_end] = TeamSeg(
                    offset=off,
                    chars=tuple(chars),
                    items=tuple(items),
                    units=tuple(units),
                    end=seg_end,
                    unknown_char_ids=unk_c,
                    unknown_item_ids=unk_i,
                )
            break

    by_offset = sorted(found.values(), key=lambda s: s.offset)
    segs: list[TeamSeg] = []
    for seg in by_offset:
        if not any(seg.offset >= k.offset and seg.end <= k.end for k in segs):
            segs.append(seg)
    if len(segs) > 4:
        segs.sort(key=lambda s: len(s.chars) + len(s.items), reverse=True)
        segs = sorted(segs[:4], key=lambda s: s.offset)
    result: list[TeamSeg] = []
    for seg in segs:
        head = parse_seg_head(payload, seg.offset)
        result.append(
            TeamSeg(
                offset=seg.offset,
                chars=seg.chars,
                items=seg.items,
                units=seg.units,
                end=seg.end,
                head=head,
                unknown_char_ids=seg.unknown_char_ids,
                unknown_item_ids=seg.unknown_item_ids,
            )
        )
    return result


def parse_player_state(payload: bytes) -> list[PlayerStateRecord]:
    """s2c:310 全队血量 / 本数 / 状态 / 连胜连败。"""
    if len(payload) < 2:
        return []
    count = _u16(payload, 0)
    if count < 1 or count > 4 or len(payload) != 2 + 14 * count:
        return []
    out: list[PlayerStateRecord] = []
    seen: set[int] = set()
    for k in range(count):
        at = 2 + 14 * k
        seat = payload[at]
        level = payload[at + 3]
        hp = _u16(payload, at + 4)
        state = payload[at + 6]
        p_win = payload[at + 7]
        win = payload[at + 8]
        lose = payload[at + 9]
        if seat < 1 or seat > 4 or level > 6 or state > 5 or seat in seen:
            return []
        seen.add(seat)
        out.append(
            PlayerStateRecord(
                seat=seat,
                level=level,
                hp=hp,
                state=state,
                perfect_win_streak=p_win,
                win_streak=win,
                lose_streak=lose,
            )
        )
    return out


def parse_round_result(payload: bytes) -> RoundResultInfo | None:
    """311 回合战斗结算（回合号与末尾存活敌人数）。"""
    if len(payload) < 8:
        return None
    rnd = payload[0]
    survivors = _u16(payload, len(payload) - 2)
    return RoundResultInfo(round=rnd, kills=0, survivors=survivors)


# ── 主协议状态解码器：StrongholdBinaryDecoder ─────────────────────────────────

class StrongholdBinaryDecoder:
    """
    卫戍协议二进制全链路解码器：
      - `feed_tcp_segment(seg)`：直连 `6000-6009`/`6100-6109` 走 `StrongholdFlowTracker`，
        回环 `127.0.0.1` 代理流走 `LocalProxyFlowRouter`，自动切帧并输出标准事件；
      - `feed_frame(frame)`：直接消费已切分 `ProtoFrame`，精准解码 802/300/302/303/306/354/310/311/328/327/331/332；
      - 输出标准 `(kind, payload, ts)` 元组，严格对齐 `PacketMatchState`。
    """

    def __init__(
        self,
        catalog: StrongholdChessCatalog | None = None,
        mapper: Any = None,
        *,
        battle_ports: int | str | Iterable[int] | None = DEFAULT_BATTLE_PORTS,
        room_ports: int | str | Iterable[int] | None = DEFAULT_ROOM_PORTS,
        route_non_loopback_proxy: bool = False,
        context_cache_path: Path | str | None = None,
    ) -> None:
        self.catalog = catalog or StrongholdChessCatalog()
        self.mapper = mapper
        self.flow_tracker = StrongholdFlowTracker(battle_ports=battle_ports, room_ports=room_ports)
        self.proxy_router = LocalProxyFlowRouter(battle_ports=battle_ports, room_ports=room_ports)
        self._route_non_loopback_proxy = bool(route_non_loopback_proxy)
        self._context_cache_path: Path | None = Path(context_cache_path) if context_cache_path is not None else None
        self._active_battle_flow_key: str = ""
        self._roster_buy: tuple[str, int, int] | None = None
        self._hydrated_flow_key: str = ""
        self._diy_map_cache: dict[str, str] = {}
        self._diy_by_seat: dict[int, dict[str, str]] = {}
        # Only the local seat may change the model vocabulary. Keep the chess key
        # even if more than one slot shares a backup operator's display name.
        self._stand_in_ids: dict[str, str] = {}
        self.stand_in_map: dict[str, str] = {}
        self.stand_in_variants: dict[str, tuple[str, ...]] = {}
        self._banned_core_cache: list[str] = []
        self._banned_add_cache: list[str] = []

        self.frames_decoded: int = 0
        self.events_emitted: int = 0
        self.my_seat: int | None = None
        self._seat_confirmed = False
        self.view_seat: int | None = None
        self._spectator_prep_round: int | None = None
        self.room_state: int | None = None
        self.battle_addr: str | None = None
        self.mode_id: str = ""
        self.map_id: str = ""
        self.boss_id: str | None = None
        self.hidden_boss_id: str | None = None
        self.strategy_id: str = ""
        self.round_num: int | None = None
        self.phase: str = "idle"
        self.last_hp: int | None = None
        self.hp_at_battle_start: int | None = None
        self.last_level: int | None = None
        self.last_gold: int | None = None
        self.last_price: int | None = None
        self.is_ready: bool = False
        self.round_kills: int = 0
        self.round_leaks: int = 0

        self.roster: Roster | None = None
        self.layout: tuple[UnitPos, ...] = ()
        self._boss_anchor: tuple[tuple[str, str, int], dict[int, tuple[int, int]]] | None = None
        self._boss_shifted = False
        self.layout_known: bool = False
        self.bond_rows: dict[int, BondState] = {}
        self.player_profiles: dict[int, ChessPlayerProfile] = {}
        self.player_loadouts: dict[int, tuple[ChessOperatorLoadout, ...]] = {}
        self.player_loadout_by_key: dict[int, dict[str, ChessOperatorLoadout]] = {}
        self.spawn_plan: dict[int, list[SpawnPlanEntry]] = {}
        self.team_states: dict[int, PlayerStateRecord] = {}
        self.teammate_snapshots: dict[int, dict[str, Any]] = {}
        self.last_command: dict[str, Any] | None = None
        self.last_shop_cards: list[dict[str, Any]] = []
        self.last_in_promo_pick: bool = False
        self.last_frozen: bool = False
        self._entity_names: dict[int, str] = {}
        self._last_c2s_action: str = ""
        self._last_local_shop_ack = 0
        self._wave_enemy_key: str | None = None
        self._wave_enemies: list[dict[str, Any]] = []
        self._wave_extra_enemies: list[dict[str, Any]] = []
        self.active_enemy_effects: list[str] = []
        self.enemy_buff_summary: dict[str, Any] = {}
        self.decision_active: bool = False
        self.decision_event_id: str | None = None
        self.decision_options: list[str] = []
        self.decision_picked: dict[int, int] = {}
        self.decision_order: list[int] = []
        self.decision_turn_seq: int = 0
        self.decision_current_seat: int | None = None
        self.decision_turn_deadline_s: int | None = None
        self.decision_phase_deadline_s: int | None = None
        self.last_decision_submit_opt: int | None = None
        self.unknown_chess_ids: set[int] = set()
        self.unknown_item_ids: set[int] = set()
        self.unknown_bond_ids: set[int | str] = set()
        self.unknown_band_ids: set[str] = set()
        self.unknown_enemy_ids: set[str] = set()
        self.unknown_enemy_effect_ids: set[str] = set()

    def reset(self) -> None:
        self.flow_tracker.reset()
        self.proxy_router.reset()
        self._reset_match_state()
        self.frames_decoded = 0
        self.events_emitted = 0
        self.room_state = None
        self.battle_addr = None

    def _reset_match_state(self) -> None:
        self.my_seat = None
        self._seat_confirmed = False
        self.view_seat = None
        self._spectator_prep_round = None
        self.mode_id = ""
        self.map_id = ""
        self.boss_id = None
        self.hidden_boss_id = None
        self.strategy_id = ""
        self.round_num = None
        self.phase = "idle"
        self.last_hp = None
        self.hp_at_battle_start = None
        self.last_level = None
        self.last_gold = None
        self.last_price = None
        self.is_ready = False
        self.round_kills = 0
        self.round_leaks = 0
        self.roster = None
        self.layout = ()
        self._boss_anchor = None
        self._boss_shifted = False
        self.layout_known = False
        self.bond_rows.clear()
        self.player_profiles.clear()
        self.player_loadouts.clear()
        self.player_loadout_by_key.clear()
        self.spawn_plan.clear()
        self.team_states.clear()
        self.teammate_snapshots.clear()
        self.last_command = None
        self.last_shop_cards = []
        self.last_in_promo_pick = False
        self.last_frozen = False
        self._entity_names.clear()
        self._last_c2s_action = ""
        self._last_local_shop_ack = 0
        self._roster_buy = None
        self._wave_enemy_key = None
        self._wave_enemies = []
        self._wave_extra_enemies = []
        self.active_enemy_effects = []
        self.enemy_buff_summary = {}
        self._clear_decision_state()
        self._diy_map_cache.clear()
        self._diy_by_seat.clear()
        self.catalog.set_diy_map({})
        self._stand_in_ids.clear()
        self.stand_in_map.clear()
        self.stand_in_variants.clear()
        self._banned_core_cache.clear()
        self._banned_add_cache.clear()
        self.unknown_chess_ids.clear()
        self.unknown_item_ids.clear()
        self.unknown_bond_ids.clear()
        self.unknown_band_ids.clear()
        self.unknown_enemy_ids.clear()
        self.unknown_enemy_effect_ids.clear()

    def _clear_decision_state(self) -> None:
        self.decision_active = False
        self.decision_event_id = None
        self.decision_options = []
        self.decision_picked = {}
        self.decision_order = []
        self.decision_turn_seq = 0
        self.decision_current_seat = None
        self.decision_turn_deadline_s = None
        self.decision_phase_deadline_s = None
        self.last_decision_submit_opt = None

    def _activate_decision_state(self, decision: DecisionHeader) -> None:
        self.decision_active = True
        self.decision_event_id = decision.event_id
        self.decision_options = list(decision.options)
        picked: dict[int, int] = {}
        order_seats: list[int] = []
        for seat_val, state_val in decision.order:
            if 1 <= seat_val <= 4:
                order_seats.append(int(seat_val))
                if state_val != 0xFF and 0 <= state_val < len(decision.options):
                    picked[int(state_val)] = int(seat_val)
        # 兼容实机未选态 0 与旧/测试未选态 0xFF；1..4 表示已被对应席位选定
        for opt_idx, pval in enumerate(decision.picked_states):
            if opt_idx not in picked and pval not in (0, 0xFF) and 1 <= pval <= 4:
                picked[int(opt_idx)] = int(pval)
        self.decision_picked = picked
        self.decision_order = order_seats
        self.decision_turn_seq = len(picked)
        self.decision_current_seat = (
            order_seats[self.decision_turn_seq]
            if self.decision_turn_seq < len(order_seats)
            else None
        )
        self.decision_turn_deadline_s = decision.turn_deadline_epoch_s
        self.decision_phase_deadline_s = decision.phase_deadline_epoch_s
        self.last_decision_submit_opt = None

    @staticmethod
    def _format_unknown_ids_dict(
        *,
        chess_ids: Iterable[int] = (),
        item_ids: Iterable[int] = (),
        bond_ids: Iterable[int | str] = (),
        band_ids: Iterable[str] = (),
        enemy_ids: Iterable[str] = (),
        enemy_effect_ids: Iterable[str] = (),
        include_empty: bool = False,
    ) -> dict[str, list[Any]]:
        sorted_chess = sorted({int(x) for x in chess_ids})
        sorted_items = sorted({int(x) for x in item_ids})
        sorted_bonds = sorted(
            set(bond_ids),
            key=lambda x: (0, int(x), "") if isinstance(x, int) and not isinstance(x, bool) else (1, 0, str(x)),
        )
        sorted_bands = sorted({str(x) for x in band_ids if str(x)})
        sorted_enemies = sorted({str(x) for x in enemy_ids if str(x)})
        sorted_enemy_effects = sorted({str(x) for x in enemy_effect_ids if str(x)})
        raw: dict[str, list[Any]] = {
            "unknown_chess_ids": sorted_chess,
            "unknown_item_ids": sorted_items,
            "unknown_bond_ids": sorted_bonds,
            "unknown_band_ids": sorted_bands,
            "unknown_enemy_ids": sorted_enemies,
        }
        if sorted_enemy_effects:
            raw["unknown_enemy_effect_ids"] = sorted_enemy_effects
        if include_empty:
            return raw
        return {k: v for k, v in raw.items() if v}

    def _record_unknown_ids(
        self,
        *,
        chess_ids: Iterable[int] = (),
        item_ids: Iterable[int] = (),
        bond_ids: Iterable[int | str] = (),
        band_ids: Iterable[str] = (),
        enemy_ids: Iterable[str] = (),
        enemy_effect_ids: Iterable[str] = (),
    ) -> dict[str, list[Any]]:
        c_list = [int(x) for x in chess_ids]
        i_list = [int(x) for x in item_ids]
        b_list = list(bond_ids)
        bd_list = [str(x) for x in band_ids if str(x)]
        e_list = [str(x) for x in enemy_ids if str(x)]
        ee_list = [str(x) for x in enemy_effect_ids if str(x)]
        self.unknown_chess_ids.update(c_list)
        self.unknown_item_ids.update(i_list)
        self.unknown_bond_ids.update(b_list)
        self.unknown_band_ids.update(bd_list)
        self.unknown_enemy_ids.update(e_list)
        self.unknown_enemy_effect_ids.update(ee_list)
        return self._format_unknown_ids_dict(
            chess_ids=c_list,
            item_ids=i_list,
            bond_ids=b_list,
            band_ids=bd_list,
            enemy_ids=e_list,
            enemy_effect_ids=ee_list,
            include_empty=False,
        )

    def get_unknown_ids_summary(self, *, include_empty: bool = False) -> dict[str, list[Any]]:
        """返回本局累计检出的表外未知 ID 字典（无未知 ID 且 include_empty=False 时返回空字典）。"""
        return self._format_unknown_ids_dict(
            chess_ids=self.unknown_chess_ids,
            item_ids=self.unknown_item_ids,
            bond_ids=self.unknown_bond_ids,
            band_ids=self.unknown_band_ids,
            enemy_ids=self.unknown_enemy_ids,
            enemy_effect_ids=self.unknown_enemy_effect_ids,
            include_empty=include_empty,
        )

    def _battle_flow_key_for_segment(self, seg: TcpSegment) -> str:
        bports = self.flow_tracker.battle_ports
        if seg.dport in bports:
            return f"{seg.src}:{seg.sport}->{seg.dst}:{seg.dport}"
        if seg.sport in bports:
            return f"{seg.dst}:{seg.dport}->{seg.src}:{seg.sport}"
        return ""

    def _export_flow_context(self) -> dict[str, Any]:
        roster_doc: dict[str, Any] | None = None
        if self.roster is not None:
            roster_doc = {
                "chars": [
                    {"entity_id": c.entity_id, "chess": c.chess, "equips": list(c.equips)}
                    for c in self.roster.chars
                ],
                "items": [{"entity_id": it.entity_id, "chess": it.chess} for it in self.roster.items],
            }
        layout_doc = [[u.e, u.x, u.y, u.d, u.f] for u in self.layout] if self.layout_known else []
        bond_doc = [
            {
                "identifier": r.identifier,
                "stack_count": r.stack_count,
                "char_count": r.char_count,
                "active": bool(r.active),
            }
            for r in self.bond_rows.values()
        ]
        spawn_doc = {
            str(rnd): [
                {"id": e.id, "count": e.count, "index": e.index, "round": e.round, "enemy_type": e.enemy_type}
                for e in lst
            ]
            for rnd, lst in self.spawn_plan.items()
        }
        return {
            "ts": time.time(),
            "my_seat": self.my_seat,
            "seat_confirmed": self._seat_confirmed,
            "view_seat": self.view_seat,
            "mode_id": self.mode_id,
            "map_id": self.map_id,
            "boss_id": self.boss_id,
            "hidden_boss_id": self.hidden_boss_id,
            "strategy_id": self.strategy_id,
            "round_num": self.round_num,
            "phase": self.phase,
            "last_hp": self.last_hp,
            "last_level": self.last_level,
            "last_gold": self.last_gold,
            "last_price": self.last_price,
            "is_ready": self.is_ready,
            "banned_core": list(self._banned_core_cache),
            "banned_add": list(self._banned_add_cache),
            "diy_map": dict(self._diy_map_cache),
            "diy_seat": self.my_seat if self._diy_by_seat.get(self.my_seat) else None,
            "stand_in_map": dict(self.stand_in_map),
            "stand_in_ids": dict(self._stand_in_ids),
            "entity_names": {str(k): v for k, v in self._entity_names.items()},
            "roster": roster_doc,
            "layout_known": self.layout_known,
            "layout": layout_doc,
            "bond_rows": bond_doc,
            "last_shop_cards": list(self.last_shop_cards),
            "last_in_promo_pick": bool(self.last_in_promo_pick),
            "last_frozen": bool(self.last_frozen),
            "spawn_plan": spawn_doc,
            "wave_enemy_key": self._wave_enemy_key,
            "wave_enemies": list(self._wave_enemies),
            "wave_extra_enemies": list(self._wave_extra_enemies),
            "active_enemy_effects": list(self.active_enemy_effects),
            "enemy_buff_summary": dict(self.enemy_buff_summary),
        }

    def _save_context_cache(self, flow_key: str) -> None:
        if self._context_cache_path is None or not flow_key:
            return
        if not (self.map_id or self.roster is not None or self.round_num is not None or self.strategy_id):
            return
        now = time.time()
        doc: dict[str, Any] = {"schemaVersion": 2, "flows": {}}
        if self._context_cache_path.is_file():
            try:
                raw = json.loads(self._context_cache_path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(raw, dict) and raw.get("schemaVersion") == 2 and isinstance(raw.get("flows"), dict):
                    for k, v in raw["flows"].items():
                        if isinstance(v, dict) and (now - float(v.get("ts", 0.0))) <= 7200.0:
                            doc["flows"][str(k)] = v
            except Exception:
                pass
        exported = self._export_flow_context()
        prev_entry = doc["flows"].get(flow_key)
        if isinstance(prev_entry, dict):
            # 保留地图/策略/禁池。自选配置绑定本局本人，不能沿用相同连接的旧值。
            for keep_k in ("map_id", "strategy_id", "mode_id", "boss_id", "hidden_boss_id"):
                if not exported.get(keep_k) and prev_entry.get(keep_k):
                    exported[keep_k] = prev_entry[keep_k]
            for keep_col in ("banned_core", "banned_add"):
                if not exported.get(keep_col) and prev_entry.get(keep_col):
                    exported[keep_col] = prev_entry[keep_col]
        doc["flows"][flow_key] = exported
        if len(doc["flows"]) > 8:
            sorted_items = sorted(
                doc["flows"].items(),
                key=lambda kv: float((kv[1] or {}).get("ts", 0.0)),
                reverse=True,
            )[:8]
            doc["flows"] = dict(sorted_items)
        try:
            self._context_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._context_cache_path.with_name(
                f"{self._context_cache_path.stem}.tmp.{os.getpid()}.json"
            )
            tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(self._context_cache_path))
        except OSError:
            pass

    def _try_hydrate_from_cache(
        self,
        flow_key: str,
        ts_sec: float,
        out: list[tuple[str, dict[str, Any], float]],
    ) -> bool:
        if self._context_cache_path is None or not self._context_cache_path.is_file():
            return False
        try:
            raw = json.loads(self._context_cache_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return False
        if not isinstance(raw, dict) or raw.get("schemaVersion") != 2 or not isinstance(raw.get("flows"), dict):
            return False
        entry = raw["flows"].get(flow_key)
        if not isinstance(entry, dict):
            return False
        if (time.time() - float(entry.get("ts", 0.0))) > 7200.0:
            return False

        self.my_seat = entry.get("my_seat") if isinstance(entry.get("my_seat"), int) else None
        self._seat_confirmed = bool(entry.get("seat_confirmed") and self.my_seat)
        self.view_seat = entry.get("view_seat") if isinstance(entry.get("view_seat"), int) else None
        self.mode_id = str(entry.get("mode_id") or "")
        self.map_id = str(entry.get("map_id") or "")
        self.boss_id = entry.get("boss_id") if isinstance(entry.get("boss_id"), str) else None
        self.hidden_boss_id = entry.get("hidden_boss_id") if isinstance(entry.get("hidden_boss_id"), str) else None
        self.strategy_id = str(entry.get("strategy_id") or "")
        self.round_num = entry.get("round_num") if isinstance(entry.get("round_num"), int) else None
        self.phase = str(entry.get("phase") or "prep")
        self.last_hp = entry.get("last_hp") if isinstance(entry.get("last_hp"), int) else None
        self.last_level = entry.get("last_level") if isinstance(entry.get("last_level"), int) else None
        self.last_gold = entry.get("last_gold") if isinstance(entry.get("last_gold"), int) else None
        self.last_price = entry.get("last_price") if isinstance(entry.get("last_price"), int) else None
        self.is_ready = bool(entry.get("is_ready", False))
        self._banned_core_cache = [str(x) for x in (entry.get("banned_core") or ()) if str(x)]
        self._banned_add_cache = [str(x) for x in (entry.get("banned_add") or ()) if str(x)]
        diy_raw = entry.get("diy_map")
        # Recovered labels help the UI but are never promoted to fresh 300 evidence.
        if (isinstance(diy_raw, dict) and diy_raw and self.my_seat is not None
                and entry.get("diy_seat") == self.my_seat):
            self._diy_map_cache = {str(k): str(v) for k, v in diy_raw.items()}
            self.catalog.set_diy_map(self._diy_map_cache)
        # These slots were collected only from type-1 rows on our own seat.
        # Old cache entries have neither field. Do not guess from a roster name.
        saved_slots = entry.get("stand_in_ids")
        if self.my_seat is not None and isinstance(saved_slots, dict):
            self._set_stand_ins({k: v for k, v in saved_slots.items()
                                 if isinstance(k, str) and isinstance(v, str)})
        ent_raw = entry.get("entity_names")
        if isinstance(ent_raw, dict):
            for k, v in ent_raw.items():
                try:
                    self._entity_names[int(k)] = str(v)
                except ValueError:
                    pass
        roster_doc = entry.get("roster")
        if isinstance(roster_doc, dict):
            chars = tuple(
                RosterChar(
                    entity_id=int(c["entity_id"]),
                    chess=int(c["chess"]),
                    equips=tuple(int(eq) for eq in (c.get("equips") or ())),
                )
                for c in (roster_doc.get("chars") or ())
                if isinstance(c, dict)
            )
            items = tuple(
                RosterItem(entity_id=int(it["entity_id"]), chess=int(it["chess"]))
                for it in (roster_doc.get("items") or ())
                if isinstance(it, dict)
            )
            self.roster = Roster(chars=chars, items=items, start=0, end=0)
            self._update_roster_names(self.roster)
        if bool(entry.get("layout_known", False)) and isinstance(entry.get("layout"), list):
            self.layout = tuple(
                UnitPos(int(u[0]), int(u[1]), int(u[2]), int(u[3]), int(u[4]))
                for u in entry["layout"]
                if isinstance(u, list) and len(u) == 5
            )
            self.layout_known = True
        if isinstance(entry.get("bond_rows"), list):
            self.bond_rows = {
                int(r["identifier"]): BondState(
                    identifier=int(r["identifier"]),
                    stack_count=int(r["stack_count"]),
                    char_count=int(r["char_count"]),
                    active=bool(r["active"]),
                )
                for r in entry["bond_rows"]
                if isinstance(r, dict) and "identifier" in r
            }
        if isinstance(entry.get("last_shop_cards"), list):
            self.last_shop_cards = [dict(c) for c in entry["last_shop_cards"] if isinstance(c, dict)]
        if is_coupon_offer(self.last_shop_cards):
            # 旧版缓存把无标题的六选二误记成普通商店。
            self.last_in_promo_pick = True
        elif isinstance(entry.get("last_in_promo_pick"), bool):
            self.last_in_promo_pick = bool(entry["last_in_promo_pick"])
        else:
            self.last_in_promo_pick = (
                len(self.last_shop_cards) == 3
                and all(int(c.get("price", 1) or 0) == 0 for c in self.last_shop_cards)
            )
        if isinstance(entry.get("last_frozen"), bool):
            self.last_frozen = bool(entry["last_frozen"])
        else:
            self.last_frozen = (not self.last_in_promo_pick) and any(
                bool(c.get("locked")) for c in self.last_shop_cards
            )
        if isinstance(entry.get("spawn_plan"), dict):
            for rnd_s, lst in entry["spawn_plan"].items():
                try:
                    rnd_i = int(rnd_s)
                except ValueError:
                    continue
                if isinstance(lst, list):
                    self.spawn_plan[rnd_i] = [
                        SpawnPlanEntry(
                            id=str(e["id"]),
                            count=int(e["count"]),
                            index=int(e["index"]),
                            round=int(e["round"]),
                            enemy_type=int(e["enemy_type"]),
                        )
                        for e in lst
                        if isinstance(e, dict)
                    ]
        self._wave_enemy_key = entry.get("wave_enemy_key") if isinstance(entry.get("wave_enemy_key"), str) else None
        if isinstance(entry.get("wave_enemies"), list):
            self._wave_enemies = [dict(x) for x in entry["wave_enemies"] if isinstance(x, dict)]
        self._wave_extra_enemies = [
            dict(x) for x in (entry.get("wave_extra_enemies") or []) if isinstance(x, dict)
        ]
        if isinstance(entry.get("active_enemy_effects"), list):
            self.active_enemy_effects = [str(x) for x in entry["active_enemy_effects"] if str(x)]
        if isinstance(entry.get("enemy_buff_summary"), dict) and entry["enemy_buff_summary"]:
            self.enemy_buff_summary = dict(entry["enemy_buff_summary"])
        elif self.active_enemy_effects:
            self.enemy_buff_summary = self.catalog.summarize_enemy_effects(self.active_enemy_effects)

        if self.map_id or self._banned_core_cache or self._banned_add_cache or self._stand_in_ids:
            ban_payload: dict[str, Any] = {
                "source": "battle_cache",
                **self._stand_in_payload(),
                "map_id": self.map_id,
                "boss_id": self.boss_id,
                "hidden_boss_id": self.hidden_boss_id,
                "banned_core": list(self._banned_core_cache),
                "banned_add": list(self._banned_add_cache),
                "restored_from_cache": True,
                "source_msg": 0,
            }
            if self.strategy_id:
                ban_payload["strategy_id"] = self.strategy_id
            if self.my_seat is not None:
                ban_payload["my_seat"] = self.my_seat
            if self.mode_id:
                ban_payload["mode_id"] = self.mode_id
            out.append(("ban_sync", ban_payload, ts_sec))

        if self.phase == "spectator":
            out.append(("round_sync", self._spectator_snapshot(0), ts_sec))
            return True

        if self.round_num is not None or self.roster is not None:
            sync_payload: dict[str, Any] = {
                "is_decision_phase": False,
                "is_rest_phase": self.phase in ("idle", "prep"),
                "is_battle": self.phase in ("battle", "assist"),
                "is_ready": self.is_ready,
                "is_question_round": False,
                "roster_known": bool(self.roster is not None),
                "restored_from_cache": True,
                "source_msg": 0,
            }
            sync_payload.update(self._stand_in_payload())
            if self.my_seat is not None:
                sync_payload["my_seat"] = self.my_seat
            if self.mode_id:
                sync_payload["mode_id"] = self.mode_id
            if self.round_num is not None:
                sync_payload["round_num"] = self.round_num
            if self.last_hp is not None:
                sync_payload["hp"] = self.last_hp
            if self.last_level is not None:
                sync_payload["level"] = self.last_level
                sync_payload["shop_capacity"] = _slots_for_level(self.last_level)
            if self.last_gold is not None:
                sync_payload["money"] = self.last_gold
            if self.last_price is not None:
                sync_payload["upgrade_cost"] = self.last_price
            if self.map_id:
                sync_payload["map_id"] = self.map_id
            if self.strategy_id:
                sync_payload["strategy_id"] = self.strategy_id
            covenant_layers = self._covenant_layers_dict()
            if self.bond_rows:
                sync_payload["covenant_layers"] = covenant_layers
            if self._wave_enemy_key or self._wave_extra_enemies:
                sync_payload["wave_enemy_key"] = self._wave_enemy_key
                sync_payload["wave_enemies"] = [*self._wave_enemies, *self._wave_extra_enemies]
            if self.active_enemy_effects:
                sync_payload["enemy_effects"] = list(self.active_enemy_effects)
                sync_payload["enemy_buff_summary"] = dict(self.enemy_buff_summary)
            if self.last_shop_cards:
                sync_payload["shop_cards"] = [dict(c) for c in self.last_shop_cards]
            sync_payload["in_promo_pick"] = bool(self.last_in_promo_pick)
            sync_payload["frozen"] = bool(self.last_frozen)
            if self.roster is not None and self.layout_known:
                units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, self.layout)
                sync_payload["units"] = units_proj
                sync_payload["summons"] = summons_proj
                sync_payload["bench"] = bench_proj
                sync_payload["equip_bag"] = equip_proj
                sync_payload["overflow_bench"] = self._project_overflow_bench(self.roster, self.layout)
            out.append(("round_sync", sync_payload, ts_sec))
        return True

    def _is_local_roster_boundary(self, chunk: bytes, flow: str, ts_ms: int) -> bool:
        """Only a complete, current local snapshot can end a gap before initial sync."""
        if self.roster is not None or self.phase == "spectator" or len(chunk) < 8:
            return False
        size, msg = struct.unpack_from("!II", chunk)
        if msg not in (302, 306, 354) or not 12 <= size <= min(MAX_FRAME_LEN, len(chunk) - 8):
            return False
        data = chunk[8:8 + size]
        if msg == 302:
            phase = parse_game_phase(data)
            if phase is None or phase.code != 3 or phase.round < (self.round_num or 1):
                return False
            if not 1 <= data[0] <= 4 or (self._seat_confirmed and data[0] != self.my_seat):
                return False
            tables = parse_team_bond_tables(data, self.catalog.bond_identifiers)
            shelves = [t.shelf for t in tables if t.seat == data[0] and t.shelf is not None]
            if len(shelves) != 1:
                return False
            shelf = shelves[0]
            head = read_seg_head(data, shelf, verified=True)
            if head is None or head.seat != data[0] or head.round != phase.round or not head.hp:
                return False
        else:
            start = 7 if msg == 354 else 0
            shelf = start + 12
            if (len(data) <= shelf or not 1 <= data[start] <= 4 or data[start + 1] != 0
                    or not 1 <= data[start + 2] <= 120 or not (self.round_num or 1) <= data[start + 3] <= 30
                    or not 1 <= data[start + 4] <= 6
                    or (msg == 354 and _u32(data, 0) <= self._last_local_shop_ack)):
                return False
            if self._seat_confirmed:
                if data[start] != self.my_seat or self.view_seat not in (None, self.my_seat):
                    return False
            else:
                # 306 may be a teammate's state. Only a matching successful local
                # purchase on this connection can recover an unconfirmed seat.
                buy = self._roster_buy
                if (msg != 354 or buy is None or self.view_seat is not None
                        or self.my_seat not in (None, data[start]) or flow != buy[0]
                        or not 0 <= ts_ms - buy[1] <= 2000 or _u32(data, 0) != buy[2]
                        or data[4:7] != b"\x00\x00\x01"):
                    return False
        return (parse_shop(data, shelf) is not None
                and parse_player_contents(data, shelf, self.catalog.char_ids, self.catalog.item_ids) is not None)

    def feed_tcp_segment(self, seg: TcpSegment) -> list[tuple[str, dict[str, Any], float]]:
        """喂入单条 TCP 分段，经重组/剥壳与帧解码后返回标准 `(kind, payload, ts)` 事件列表。"""
        frames: list[ProtoFrame]
        if self.flow_tracker.matches(seg):
            if seg.flags & 0x07:  # SYN / FIN / RST
                self._roster_buy = None
            frames = self.flow_tracker.push(
                seg, roster_boundary=self._is_local_roster_boundary if self.roster is None else None,
            )
        elif (is_loopback_ip(seg.src) and is_loopback_ip(seg.dst)) or self._route_non_loopback_proxy:
            frames = self.proxy_router.push(seg)
        else:
            return []
        events: list[tuple[str, dict[str, Any], float]] = []
        flow_key = self._battle_flow_key_for_segment(seg)
        if flow_key:
            self._active_battle_flow_key = flow_key
            if (
                flow_key != self._hydrated_flow_key
                and self._context_cache_path is not None
                and self.roster is None
                and not self.map_id
                and self.round_num is None
            ):
                self._hydrated_flow_key = flow_key
                self._try_hydrate_from_cache(flow_key, float(seg.ts), events)

        persist_needed = False
        for frame in frames:
            if frame.msg in (300, 302, 303, 306, 310, 328, 354):
                persist_needed = True
            events.extend(self.feed_frame(frame))
        if persist_needed and flow_key and self._context_cache_path is not None:
            self._save_context_cache(flow_key)
        return events

    def feed_frame(self, frame: ProtoFrame) -> list[tuple[str, dict[str, Any], float]]:
        """解码单条卫戍协议帧，返回标准 `(kind, payload, ts)` 事件列表。"""
        self.frames_decoded += 1
        ts_sec = float(frame.ts_ms) / 1000.0
        out: list[tuple[str, dict[str, Any], float]] = []
        msg = frame.msg
        direction = frame.dir

        if frame.role == "battle" and self.roster is None:
            # Ephemeral correlation only. Never persist a pending request across
            # games or use a client action itself as evidence of ownership.
            if direction == "c2s" and (msg in _C2S_ACTION_LABELS or msg in (303, 307, 311, 331, 355)):
                self._roster_buy = None
                if (msg == 317 and frame.flow and self.phase != "spectator" and self.view_seat is None
                        and len(frame.data) == 6 and frame.data[4] < 6 and frame.data[5] < 2):
                    seq = _u32(frame.data, 0)
                    if seq:
                        self._roster_buy = (frame.flow, frame.ts_ms, seq)
            elif direction == "s2c" and msg in (300, 302, 306, 310, 311, 354):
                self._roster_buy = None

        # 355 只能改变视角线索，不能单独恢复控制权。淘汰后连本席旧库存也不接收。
        if self.phase == "spectator":
            if direction == "c2s" and msg == 355 and frame.data and self.last_hp:
                self.view_seat = frame.data[0]
            if direction != "s2c" or msg not in (802, 300, 302, 306):
                return out

        if direction == "s2c":
            if msg == 802:
                self._on_802(frame.data, ts_sec, out)
            elif msg == 300:
                self._on_300(frame, ts_sec, out)
            elif msg == 302:
                self._on_302(frame.data, ts_sec, out)
            elif msg == 306:
                self._on_306(frame.data, ts_sec, out)
            elif msg == 354:
                self._on_354(frame.data, ts_sec, out)
            elif msg == 310:
                self._on_310(frame.data, ts_sec, out)
            elif msg == 311:
                self._on_311(frame.data, ts_sec, out)
            elif msg == 328:
                self._on_328(frame.data, ts_sec, out)
            elif msg == 332:
                self._on_332(frame.data, ts_sec, out)
        else:
            if msg in _C2S_ACTION_LABELS:
                self._last_c2s_action = _C2S_ACTION_LABELS[msg]
            if msg == 303:
                self._on_303(frame.data, ts_sec, out)
            elif msg == 327:
                self._on_327(frame.data, ts_sec, out)
            elif msg == 331:
                self._on_331(frame.data, ts_sec, out)
            elif msg == 311:
                self._on_311(frame.data, ts_sec, out)
            elif msg == 307:
                self._on_307(frame.data, ts_sec, out)
            elif msg == 319:
                self._on_319(frame.data, ts_sec, out)
            elif msg == 355:
                self.view_seat = frame.data[0] if frame.data else None
            elif msg == 335 and self.phase == "battle":
                self.round_kills += 1
            elif msg == 337 and self.phase == "battle":
                self.round_leaks += 1

        # In co-op the local seat is often identified by 302/306 after 300,
        # sometimes by a 302 embedded in the same 300. Never borrow seat 1.
        for kind, payload, _ in out:
            # Client commands, result summaries and team status never establish
            # ownership. Do not let the replay defaults imply a usable roster.
            if self.roster is None and frame.role == "battle":
                payload.setdefault("roster_known", False)
            if (payload.get("source_msg") == 300
                    or (self.my_seat is not None and not payload.get("is_spectating")
                        and payload.get("seat", self.my_seat) == self.my_seat
                        and any(k in payload for k in ("shop_cards", "units", "bench")))):
                payload.update(self._stand_in_payload())
                if self.my_seat is not None:
                    payload.setdefault("my_seat", self.my_seat)
            if (payload.get("source_msg") in (300, 302) and self.my_seat is not None
                    and (self._seat_confirmed or self.mode_id.startswith("mode_single"))
                    and self.phase != "spectator" and not payload.get("is_spectating")
                    and self.view_seat in (None, self.my_seat)
                    and payload.get("seat", self.my_seat) == self.my_seat
                    and payload.get("my_seat", self.my_seat) == self.my_seat):
                slots = self._diy_by_seat.get(self.my_seat)
                if slots:
                    payload["my_seat"] = self.my_seat
                    payload["local_diy_slots"] = dict(slots)
        self.events_emitted += len(out)
        return out

    # ── 内部归一化与投影辅助 ──────────────────────────────────────────────────

    def _norm_map(self, raw_map: str) -> str:
        if not raw_map:
            return ""
        if self.mapper is not None and hasattr(self.mapper, "normalize_map"):
            return str(self.mapper.normalize_map(raw_map))
        low = raw_map.strip()
        return _RE_ACT_AUTOCHESS_PREFIX.sub("", low)

    def _norm_strategy(self, raw_strat: str) -> str:
        if not raw_strat:
            return ""
        if self.mapper is not None and hasattr(self.mapper, "normalize_strategy"):
            return str(self.mapper.normalize_strategy(raw_strat))
        return raw_strat.strip()

    def _norm_covenant(self, bond_id_or_name: str) -> str:
        cn = self.catalog.bond_name(bond_id_or_name)
        if self.mapper is not None and hasattr(self.mapper, "normalize_covenant"):
            return str(self.mapper.normalize_covenant(cn))
        return cn

    def _set_stand_ins(self, slots: dict[str, str]) -> None:
        self._stand_in_ids = slots
        names: dict[str, set[str]] = {}
        for key, char_id in slots.items():
            display = self.catalog.char_names.get(char_id)
            standard = self.catalog.names.get(key)
            if display:
                names.setdefault(display, set()).add(standard or "")
        # One seat can have four different Sharps. All are valid OCR tokens, but
        # an ambiguous name must never pick a canonical unit without its chess id.
        self.stand_in_map = {nm: next(iter(v)) for nm, v in names.items() if len(v) == 1 and "" not in v}
        self.stand_in_variants = {nm: tuple(sorted(v)) for nm, v in names.items() if len(v) > 1}

    def _stand_in_payload(self) -> dict[str, Any]:
        data = {"stand_in_map": dict(self.stand_in_map)}
        if self.stand_in_variants:
            data["stand_in_variants"] = dict(self.stand_in_variants)
        return data

    def _operator_fields(self, chess: int, display: str) -> dict[str, Any]:
        key = self.catalog.base_chess_key(chess)
        if key in self._stand_in_ids:
            return {"canonical_name": self.catalog.names.get(key, ""), "is_stand_in": True}
        if chess == 0 and display in self.stand_in_map:
            return {"canonical_name": self.stand_in_map[display], "is_stand_in": True}
        return {"canonical_name": display, "is_stand_in": False}

    def _resolve_char(self, chess: int, seat: int | None = None) -> tuple[str, bool]:
        eff_seat = seat if seat is not None else self.my_seat
        base_key = self.catalog.base_chess_key(chess)
        loadout = (
            self.player_loadout_by_key.get(eff_seat, {}).get(base_key)
            if (eff_seat is not None and base_key)
            else None
        )
        # A direct per-key lookup would otherwise bypass the validated DIY map
        # (e.g. the last of several contradictory rows would win).
        if "_diy" in base_key and not self._diy_by_seat.get(eff_seat):
            loadout = None
        diy = _RE_DIY_ANY.search(base_key)
        if diy and eff_seat is not None and eff_seat != self.my_seat:
            # The catalog's mutable DIY table belongs to our seat. A missing or
            # conflicting foreign mapping must remain unknown to the simulator.
            slots = self._diy_by_seat.get(eff_seat, {})
            char_id = slots.get(f"{diy[1]}:{diy[2]}")
            name = self.catalog.char_names.get(char_id) or f"自选{diy[2]}"
        else:
            name = self.catalog.chess_name(
                chess,
                loadout_char_id=loadout.char_id if loadout else None,
                loadout_char_type=loadout.char_type if loadout else None,
            )
        if eff_seat == self.my_seat and base_key in self._stand_in_ids:
            # On reconnect we have the saved type-1 slots but no complete player loadout.
            name = self.catalog.char_names.get(self._stand_in_ids[base_key]) or f"#{chess}"
        elite = self.catalog.is_elite(chess)
        if self.mapper is not None and hasattr(self.mapper, "normalize_operator") and not name.startswith("#"):
            m_name, _m_el = self.mapper.normalize_operator(name)
            if m_name:
                name = str(m_name)
        return name, elite

    def _resolve_item(self, chess: int) -> tuple[str, bool]:
        name = self.catalog.chess_name(chess)
        elite = self.catalog.is_elite(chess)
        if self.mapper is not None and hasattr(self.mapper, "normalize_equipment") and not name.startswith("#"):
            m_name, _m_el = self.mapper.normalize_equipment(name)
            if m_name:
                name = str(m_name)
        return name, elite

    def _sync_my_diy_fallback(self) -> None:
        if self.my_seat is None:
            return
        entries = self.player_loadouts.get(self.my_seat)
        if entries:
            self._set_stand_ins({self.catalog.upgrade_of.get(e.chess_id, e.chess_id): e.char_id
                                 for e in entries if e.char_type == 1 and "_diy" not in e.chess_id})
        if self._diy_by_seat and (self._seat_confirmed or self.mode_id.startswith("mode_single")):
            self._diy_map_cache = dict(self._diy_by_seat.get(self.my_seat, {}))
            self.catalog.set_diy_map(self._diy_map_cache)
        elif self.player_profiles and self.my_seat not in self.player_profiles:
            # The sole roster used to label a legacy packet belonged to a teammate.
            self.catalog.set_diy_map({})
        prof = self.player_profiles.get(self.my_seat)
        if prof and prof.initial_band_id and not self.strategy_id:
            self.strategy_id = self._norm_strategy(prof.initial_band_id)

    def _covenant_layers_dict(self) -> dict[str, int]:
        layers: dict[str, int] = {}
        for row in self.bond_rows.values():
            if row.stack_count <= 0:
                continue
            bid = self.catalog.bond_id_by_num.get(row.identifier)
            if not bid:
                continue
            bdef = self.catalog.bonds.get(bid)
            if bdef and bdef.get("stack") is False:
                continue
            cname = self._norm_covenant(bid)
            if cname:
                layers[cname] = int(row.stack_count)
        return layers

    def _split_banned_bonds(self, bond_ids: Iterable[str]) -> tuple[list[str], list[str]]:
        core: list[str] = []
        add: list[str] = []
        for bid in bond_ids:
            cname = self._norm_covenant(bid)
            if not cname:
                continue
            if self.catalog.is_core_bond(bid):
                if cname not in core:
                    core.append(cname)
            else:
                if cname not in add:
                    add.append(cname)
        return core, add

    def _build_shop_cards(self, offers: list[Offer]) -> tuple[list[dict[str, Any]], bool, bool]:
        """将 Offer 列表转换为 PacketMatchState 兼容的屏幕左起物理槽位 shop_cards，同时返回 (cards, in_promo_pick, frozen)。"""
        all_free = len(offers) == 3 and all(o.price == 0 for o in offers)
        frozen = (not all_free) and any(o.flag != 0 for o in offers)
        cards: list[dict[str, Any]] = []
        for o in offers:
            screen_slot = proto_shop_slot_to_screen(o.index)
            if screen_slot is None:
                continue
            if self.catalog.is_item(o.chess):
                kind = "equipment"
                name, elite = self._resolve_item(o.chess)
            else:
                kind = "operator"
                name, elite = self._resolve_char(o.chess)
            cards.append(
                {
                    "slot": int(screen_slot),
                    "proto_slot": int(o.index),
                    **(self._operator_fields(o.chess, name) if kind == "operator" else {}),
                    "name": name,
                    "kind": kind,
                    "bought": False,
                    "price": int(o.price),
                    "elite": elite,
                    "chess": int(o.chess),
                    "tier": self.catalog.chess_tier(o.chess),
                    "locked": bool(o.flag != 0),
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                }
            )
        cards.sort(key=lambda item: item["slot"])
        if len(cards) == len(offers) and is_coupon_offer(cards):
            all_free, frozen = True, False
        self.last_shop_cards = cards
        self.last_in_promo_pick = bool(all_free)
        self.last_frozen = bool(frozen)
        return cards, all_free, frozen

    def _build_command_info(self, tokens: list[CommandToken]) -> dict[str, Any] | None:
        if not tokens:
            return None
        cur = tokens[-1]
        sinfo = self.catalog.skill_info(cur.id) or {}
        limit = cur.limit if cur.limit else int(sinfo.get("k") or 0)
        used = cur.used
        bid = str(sinfo.get("bid") or "")
        # 递减价格能降到零。截断指令只用于辨认归属，不得把缺字段补成满次数或免费。
        discount = bid in ("band_closeout", "band_kazimier", "band_ursus")
        cost = cur.cost if cur.cost or discount else int(sinfo.get("c") or 0)
        if not cur.complete:
            cost, limit = None, 0
        if bid and not self.strategy_id:
            self.strategy_id = self._norm_strategy(bid)
        cmd = {
            "id": cur.id,
            "name": str(sinfo.get("n") or cur.id),
            "band": str(sinfo.get("b") or ""),
            "strategy_id": self._norm_strategy(bid) if bid else "",
            "kind": str(sinfo.get("t") or ""),
            "cost": cost,
            "used": used,
            "limit": limit,
            "left": max(0, limit - used) if limit > 0 else 0,
            "choices": [t.id for t in tokens[:-1]] if len(tokens) >= 3 else [],
        }
        self.last_command = cmd
        return cmd

    def _select_primary_wave_enemy(self, entries: list[WaveEntry] | list[SpawnPlanEntry]) -> str | None:
        if not entries:
            return None
        for e in entries:
            if e.id != "enemy_1007_slime":
                return e.id
        return entries[0].id

    def _format_wave_enemies(self, entries: list[WaveEntry] | list[SpawnPlanEntry]) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for e in entries:
            if e.id not in merged:
                order.append(e.id)
                merged[e.id] = {
                    "id": e.id,
                    "name": self.catalog.enemy_name(e.id),
                    "count": int(e.count),
                    "index": int(e.index),
                }
            else:
                merged[e.id]["count"] += int(e.count)
        return [merged[k] for k in order]

    def _begin_wave(self, round_num: int) -> None:
        """基础波次与本人本轮追加敌人分开保存，防止旧轮残留或重复帧叠加。"""
        self._wave_extra_enemies = []
        entries = self.spawn_plan.get(round_num)
        self._wave_enemy_key = self._select_primary_wave_enemy(entries) if entries else None
        self._wave_enemies = self._format_wave_enemies(entries) if entries else []

    def _update_roster_names(self, roster: Roster) -> None:
        for ch in roster.chars:
            nm, _el = self._resolve_char(ch.chess)
            self._entity_names[ch.entity_id] = nm
        for it in roster.items:
            nm, _el = self._resolve_item(it.chess)
            self._entity_names[it.entity_id] = nm

    def _align_boss_board(
        self,
        rows: tuple[UnitPos, ...] | list[UnitPos],
        board: list[dict[str, Any]],
        summons: list[dict[str, Any]],
    ) -> None:
        """用上一回合的实体号确认联机 R15 的整列偏移。保留原始协议坐标供回放。"""
        if (self.round_num not in (14, 15) or not self.mode_id.startswith("mode_multi_")
                or not self._seat_confirmed or self.my_seat is None or self.phase == "spectator"
                or self.view_seat not in (None, self.my_seat)):
            return
        tiles = getattr(self.mapper, "map_tiles", {}).get(self.map_id)
        if not tiles:
            return
        key = (self.mode_id, self.map_id, self.my_seat)
        # 327 是客户端意图。只有已接收且完整的本机布局能建立或改变参照系。
        confirmed = rows is self.layout and self.layout_known and self._layout_observed(rows)
        cells = {u["entity_id"]: (u["col"], u["row"]) for u in board if not u.get("is_summon")}
        if self.round_num == 14:
            if confirmed:
                self._boss_shifted = False
                self._boss_anchor = None
                if (len(cells) >= 3 and all(eid > 0 for eid in cells) and tiles.issuperset(cells.values())
                        and len({c for c, _ in cells.values()}) >= 2 and len({r for _, r in cells.values()}) >= 2):
                    self._boss_anchor = (key, cells)
            return
        if not self._boss_anchor or self._boss_anchor[0] != key:
            return
        before = self._boss_anchor[1]
        left = {eid: (col - 1, row) for eid, (col, row) in cells.items()}
        raw_valid = tiles.issuperset(cells.values())
        if not self._boss_shifted and (not confirmed or raw_valid or left != before):
            return
        # 后续交易和换位可能改变阵容。两种解释都合法时，优先采用与上一帧
        # 已确认实体位置吻合更多的坐标。没有足够依据时保留原始记录。
        if raw_valid:
            raw_hits = sum(before.get(eid) == pos for eid, pos in cells.items())
            left_hits = sum(before.get(eid) == pos for eid, pos in left.items())
            if raw_hits >= left_hits or not tiles.issuperset(left.values()):
                if confirmed:
                    self._boss_anchor = None
                    self._boss_shifted = False
                return
        if not tiles.issuperset(left.values()) or any(u["col"] < 1 for u in summons):
            return
        if confirmed:
            self._boss_anchor = (key, left)
            self._boss_shifted = True
        for unit in board:
            unit["col"] -= 1
        for summon in summons:
            summon["col"] -= 1

    def _project_layout(
        self,
        roster: Roster | None,
        units_raw: tuple[UnitPos, ...] | list[UnitPos],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """
        将 `(roster, units_raw)` 投影为 `(board_units, summons, bench_units, equip_bag)`。
        严格遵守已核验坐标系与朝向映射。
        """
        char_map: dict[int, RosterChar] = {c.entity_id: c for c in roster.chars} if roster else {}
        item_map: dict[int, RosterItem] = {it.entity_id: it for it in roster.items} if roster else {}
        owned: set[int] = set(char_map) | set(item_map)
        bound_items: set[int] = {eid for c in char_map.values() for eid in c.equips}

        placed: dict[int, UnitPos] = {}
        summons: list[dict[str, Any]] = []
        board_summon_units: list[dict[str, Any]] = []
        bench_summon_entries: list[dict[str, Any]] = []
        used_bench_slots: set[int] = set()
        used_equip_slots: set[int] = set()

        for u in units_raw:
            if u.f == 3:
                owner_char = char_map.get(u.e)
                if owner_char is not None:
                    owner_name, _ = self._resolve_char(owner_char.chess)
                else:
                    owner_name = self._entity_names.get(u.e, "")
                summon_name = f"{owner_name}·召唤物" if owner_name else f"召唤物#{u.e}"
                if u.x >= 2 and u.y >= 3:
                    pos = proto_xy_to_col_row(u.x, u.y)
                    if pos is not None:
                        col, row = pos
                        facing = proto_dir_to_facing(u.d)
                        summons.append(
                            {
                                "col": col,
                                "row": row,
                                "owner_entity_id": u.e,
                                "name": summon_name,
                                "facing": facing,
                                "x": u.x,
                                "y": u.y,
                            }
                        )
                        board_summon_units.append(
                            {
                                "col": col,
                                "row": row,
                                "name": summon_name,
                                "elite": False,
                                "facing": facing,
                                "equips": [],
                                "equip_items": [],
                                "is_summon": True,
                                "entity_id": u.e,
                            }
                        )
                elif u.x < 1 or u.y < 1:
                    slot = proto_bench_y_to_screen(u.y)
                    if slot is not None:
                        used_bench_slots.add(slot)
                        bench_summon_entries.append(
                            {
                                "slot": slot,
                                "occupied": True,
                                "name": summon_name,
                                "elite": False,
                                "equips": [],
                                "equip_items": [],
                                "is_summon": True,
                                "entity_id": u.e,
                            }
                        )
                continue
            if roster is not None and u.e not in owned:
                continue
            placed[u.e] = u

        board_units: list[dict[str, Any]] = []
        board_cells: set[tuple[int, int]] = set()
        bench_units: list[dict[str, Any]] = []
        equip_bag: list[dict[str, Any]] = []

        def _char_equips(ch: RosterChar | None) -> tuple[list[str], list[dict[str, Any]]]:
            if ch is None:
                return [], []
            names_out: list[str] = []
            items_out: list[dict[str, Any]] = []
            for item_eid in ch.equips:
                it = item_map.get(item_eid)
                if it is not None:
                    en, eel = self._resolve_item(it.chess)
                else:
                    en = self._entity_names.get(item_eid, f"#{item_eid}")
                    eel = False
                names_out.append(en)
                items_out.append({"name": en, "elite": eel})
            return names_out, items_out

        for eid, u in placed.items():
            if u.f == 1:
                if eid in bound_items:
                    continue
                slot = proto_equip_y_to_screen(u.y)
                if slot is None:
                    continue
                used_equip_slots.add(slot)
                it = item_map.get(eid)
                if it is not None:
                    eq_name, eq_elite = self._resolve_item(it.chess)
                    eq_chess = it.chess
                else:
                    eq_name = self._entity_names.get(eid, f"#{eid}")
                    eq_elite = False
                    eq_chess = 0
                equip_bag.append(
                    {
                        "slot": slot,
                        "occupied": True,
                        "name": eq_name,
                        "kind": "equipment",
                        "elite": eq_elite,
                        "entity_id": eid,
                        "chess": eq_chess,
                    }
                )
                continue

            ch = char_map.get(eid)
            if roster is not None and ch is None:
                continue
            if ch is not None:
                op_name, op_elite = self._resolve_char(ch.chess)
                op_chess = ch.chess
            else:
                op_name = self._entity_names.get(eid, f"#{eid}")
                op_elite = False
                op_chess = 0
            eq_names, eq_items = _char_equips(ch)
            facing = proto_dir_to_facing(u.d)

            if u.x >= 2 and u.y >= 3:
                pos = proto_xy_to_col_row(u.x, u.y)
                if pos is not None:
                    col, row = pos
                    board_cells.add((col, row))
                    board_units.append(
                        {
                            "col": col,
                            "row": row,
                            "name": op_name,
                            "elite": op_elite,
                            "facing": facing,
                            "equips": eq_names,
                            "equip_items": eq_items,
                            "is_summon": False,
                            "entity_id": eid,
                            "chess": op_chess,
                            **self._operator_fields(op_chess, op_name),
                        }
                    )
            elif u.x < 1 or u.y < 1:
                slot = proto_bench_y_to_screen(u.y)
                if slot is not None:
                    used_bench_slots.add(slot)
                    bench_units.append(
                        {
                            "slot": slot,
                            "occupied": True,
                            "name": op_name,
                            "elite": op_elite,
                            "equips": eq_names,
                            "equip_items": eq_items,
                            "is_summon": False,
                            "entity_id": eid,
                            "chess": op_chess,
                            **self._operator_fields(op_chess, op_name),
                        }
                    )

        # 未出现在 layout 中的已拥有干员按游戏实机顺序从最右 9 号位向左补入空闲整备席
        if roster is not None:
            for ch in sorted(roster.chars, key=lambda c: c.entity_id):
                if ch.entity_id in placed:
                    continue
                free_slot = next((s for s in range(9, -1, -1) if s not in used_bench_slots), None)
                if free_slot is None:
                    break
                used_bench_slots.add(free_slot)
                op_name, op_elite = self._resolve_char(ch.chess)
                eq_names, eq_items = _char_equips(ch)
                bench_units.append(
                    {
                        "slot": free_slot,
                        "occupied": True,
                        "name": op_name,
                        "elite": op_elite,
                        "equips": eq_names,
                        "equip_items": eq_items,
                        "is_summon": False,
                        "entity_id": ch.entity_id,
                        "chess": ch.chess,
                        **self._operator_fields(ch.chess, op_name),
                    }
                )

            # 未绑定且未出现在 layout 中的装备按实机顺序从最右 4 号位向左补入空闲装备袋
            for it in sorted(roster.items, key=lambda x: x.entity_id):
                if it.entity_id in placed or it.entity_id in bound_items:
                    continue
                free_eq = next((s for s in range(4, -1, -1) if s not in used_equip_slots), None)
                if free_eq is None:
                    break
                used_equip_slots.add(free_eq)
                eq_name, eq_elite = self._resolve_item(it.chess)
                equip_bag.append(
                    {
                        "slot": free_eq,
                        "occupied": True,
                        "name": eq_name,
                        "kind": "equipment",
                        "elite": eq_elite,
                        "entity_id": it.entity_id,
                        "chess": it.chess,
                    }
                )

        # 场上召唤物合并入 units（若无实体干员同格），保证 PacketMatchState.summon_board_cells 同步
        for su in board_summon_units:
            if (su["col"], su["row"]) not in board_cells:
                board_units.append(su)
        bench_units.extend(bench_summon_entries)

        self._align_boss_board(units_raw, board_units, summons)
        board_units.sort(key=lambda u: (u["row"], u["col"]))
        summons.sort(key=lambda s: (s["row"], s["col"]))
        bench_units.sort(key=lambda b: b["slot"])
        equip_bag.sort(key=lambda e: e["slot"])
        return board_units, summons, bench_units, equip_bag

    def _project_overflow_bench(
        self,
        roster: Roster | None,
        units_raw: tuple[UnitPos, ...],
    ) -> list[dict[str, Any]]:
        """投影临时整备区（溢出区：`f == 0, x < 1, y <= -10`）中的己方干员，按 y 降序（-10, -11, ...）排列。"""
        char_map: dict[int, RosterChar] = {c.entity_id: c for c in roster.chars} if roster else {}
        overflow: list[dict[str, Any]] = []
        for u in units_raw:
            if u.f != 0 or u.x >= 1 or not -16 <= u.y <= -10:
                continue
            ch = char_map.get(u.e)
            if roster is not None and ch is None:
                continue
            if ch is not None:
                op_name, op_elite = self._resolve_char(ch.chess)
                op_chess = ch.chess
            else:
                op_name = self._entity_names.get(u.e, f"#{u.e}")
                op_elite = False
                op_chess = 0
            overflow.append(
                {
                    "y": int(u.y),
                    "entity_id": u.e,
                    "name": op_name,
                    "elite": op_elite,
                    "chess": op_chess,
                }
            )
        overflow.sort(key=lambda x: x["y"], reverse=True)
        return overflow

    def _match_own_segment(self, segs: list[TeamSeg]) -> TeamSeg | None:
        if self.roster is None:
            return None
        known = {c.entity_id for c in self.roster.chars} | {it.entity_id for it in self.roster.items}
        if not known:
            return None
        best: TeamSeg | None = None
        best_hit = 0
        for seg in segs:
            ids = [c.entity_id for c in seg.chars] + [it.entity_id for it in seg.items]
            hit = sum(1 for eid in ids if eid in known)
            if hit > best_hit:
                best_hit = hit
                best = seg
        return best if best_hit >= 2 else None

    def _match_seat_by_layout(self, segs: list[TeamSeg]) -> int | None:
        if not self.layout:
            return None
        mine = {u.e for u in self.layout if u.f not in (1, 3)}
        if len(mine) < 2:
            return None
        best_seat: int | None = None
        best_hit = 0
        tie = False
        for seg in segs:
            if seg.head is None:
                continue
            hit = sum(1 for c in seg.chars if c.entity_id in mine)
            if hit > best_hit:
                best_hit = hit
                best_seat = seg.head.seat
                tie = False
            elif hit == best_hit and hit > 0:
                tie = True
        return best_seat if (best_seat is not None and best_hit >= 2 and not tie) else None

    # ── 逐消息号处理器 ────────────────────────────────────────────────────────

    def _on_802(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        parsed = parse_room_ban_pool(data)
        if parsed is None:
            return
        # Mirror PacketMatchState's prematch boundary. Missing the next 300 and R1
        # must not cause a later 302 to publish the previous match's roster again.
        if parsed.sets and (self.phase == "spectator" or (self.round_num or 0) >= 2):
            self._reset_match_state()
        self.room_state = parsed.state
        self.mode_id = parsed.mode_id
        if parsed.battle_addr:
            self.battle_addr = parsed.battle_addr
        if self.round_num is None:
            self.phase = "prematch"
        if not parsed.sets:
            return
        unk_bonds: list[int | str] = []
        ban_sets_payload = []
        for s in parsed.sets:
            sc, sa = self._split_banned_bonds(s.banned_bonds)
            for bid in s.banned_bonds:
                if self.catalog.bonds and bid not in self.catalog.bonds:
                    unk_bonds.append(bid)
            ban_sets_payload.append(
                {
                    "index": s.index,
                    "banned_bond_ids": list(s.banned_bonds),
                    "banned_core": sc,
                    "banned_add": sa,
                }
            )
        payload: dict[str, Any] = {
            "source": "prematch",
            "room_state": parsed.state,
            "mode_id": parsed.mode_id,
            "battle_addr": parsed.battle_addr,
            "ban_sets": ban_sets_payload,
            "source_msg": 802,
        }
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        frame_unk = self._record_unknown_ids(bond_ids=unk_bonds)
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("ban_sync", resolve_room_bans(payload), ts_sec))

    def _on_300(self, frame: ProtoFrame, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        data = frame.data
        header = parse_chess_header(data)
        ban_pool = parse_chess_ban_pool(data)
        diy_map = parse_diy_map(data)
        players = parse_chess_players(data)
        loadouts = parse_chess_loadouts(data)
        if header is None and ban_pool is None and not diy_map and not players:
            return

        embedded = parse_chess_sync_tail(data)
        embedded_phase = parse_game_phase(embedded) if embedded is not None else None
        # 重连包的内嵌 302 也可能已经切到了队友。仅同局保留已确认的本机座位。
        same_match = (
            self._seat_confirmed and self.my_seat is not None
            and embedded_phase is not None and embedded_phase.round > 1
            and embedded_phase.round >= (self.round_num or 0)
            and (not header or (header.mode_id == self.mode_id and self._norm_map(header.map_id) == self.map_id))
            and all(p.seat in self.player_profiles and self.player_profiles[p.seat].uid == p.uid
                    for p in players if self.player_profiles)
        )
        seat, phase, hp = self.my_seat, self.phase, self.last_hp
        prior_stand_ins = dict(self._stand_in_ids) if same_match else {}
        self._reset_match_state()
        if same_match:
            self.my_seat, self._seat_confirmed = seat, True
            self._set_stand_ins(prior_stand_ins)
            if phase == "spectator":
                self.phase, self.last_hp = phase, hp
        if header is not None:
            self.mode_id = header.mode_id
            self.map_id = self._norm_map(header.map_id)
            self.boss_id = header.boss_id
            self.hidden_boss_id = header.hidden_boss_id
        unk_bands: list[str] = []
        for p in players:
            self.player_profiles[p.seat] = p
            if p.initial_band_id and self.catalog.bands and p.initial_band_id not in self.catalog.bands:
                unk_bands.append(p.initial_band_id)
        for group in loadouts:
            self.player_loadouts[group.seat] = group.entries
            self.player_loadout_by_key[group.seat] = {e.chess_id: e for e in group.entries}
            profile = self.player_profiles.get(group.seat)
            if not profile or profile.uid != group.uid:
                continue
            slots = _loadout_diy_slots(group)
            if slots is None and len(players) == len(loadouts) == 1:
                # Legacy single-roster packets can have a detached DIY table. In
                # co-op it can label the roster, but has no verifiable owner.
                self.catalog.set_diy_map(diy_map)
                if self.mode_id.startswith("mode_single"):
                    slots = diy_map
            if slots:
                self._diy_by_seat[group.seat] = slots
        if (len(players) == 1 and not same_match and len(loadouts) <= 1
                and (not loadouts or loadouts[0].seat == players[0].seat)):
            self.my_seat = players[0].seat
        if self.my_seat is not None:
            self._sync_my_diy_fallback()

        banned_core: list[str] = []
        banned_add: list[str] = []
        banned_bond_ids: list[str] = []
        unk_bonds: list[int | str] = []
        if ban_pool is not None:
            banned_bond_ids = list(ban_pool.banned_bonds)
            banned_core, banned_add = self._split_banned_bonds(ban_pool.banned_bonds)
            if self.catalog.bonds:
                unk_bonds.extend(b for b in ban_pool.banned_bonds if b not in self.catalog.bonds)
        self._banned_core_cache = list(banned_core)
        self._banned_add_cache = list(banned_add)

        payload: dict[str, Any] = {
            "source": "battle",
            "mode_id": self.mode_id,
            "map_id": self.map_id,
            "boss_id": self.boss_id,
            "hidden_boss_id": self.hidden_boss_id,
            "banned_core": banned_core,
            "banned_add": banned_add,
            "banned_bond_ids": banned_bond_ids,
            "diy_map": dict(diy_map),
            "players": [
                {
                    "seat": p.seat,
                    "uid": p.uid,
                    "nick": p.nick,
                    "nick_num": p.nick_num,
                    "initial_band_id": p.initial_band_id,
                }
                for p in players
            ],
            "source_msg": 300,
        }
        if self.strategy_id:
            payload["strategy_id"] = self.strategy_id
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        frame_unk = self._record_unknown_ids(bond_ids=unk_bonds, band_ids=unk_bands)
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("ban_sync", payload, ts_sec))

        # 断线重连时 s2c:300 尾部内嵌完整 s2c:302 当前回合状态
        if embedded is not None and embedded_phase is not None:
            before = len(out)
            self._on_302(embedded, ts_sec, out)
            for kind, sync, _ in out[before:]:
                if kind == "round_sync" and sync.get("is_rest_phase") and sync.get("code") == 3:
                    sync["prep_from_sync"] = True
                    if same_match and sync.get("my_seat") == seat and sync.get("prep_deadline_s"):
                        # 仅标记同局同席，消费端还需核对回合及截止标识。
                        payload["resume_prep_deadline_s"] = sync["prep_deadline_s"]
                        payload["resume_prep_round"] = sync["round_num"]

    def _on_303(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        entries = parse_spawn_plan(data)
        if not entries:
            return
        by_round: dict[int, list[SpawnPlanEntry]] = {}
        unk_enemies: list[str] = []
        for e in entries:
            by_round.setdefault(e.round, []).append(e)
            if self.catalog.enemy_names and e.id not in self.catalog.enemy_names:
                unk_enemies.append(e.id)
        self.spawn_plan = by_round

        target_round = self.round_num if (self.round_num is not None and self.round_num in by_round) else min(by_round)
        cur_entries = by_round[target_round]
        wave_key = self._select_primary_wave_enemy(cur_entries)
        wave_enemies = self._format_wave_enemies(cur_entries)
        if self.round_num is None or target_round == self.round_num:
            self._wave_enemy_key = wave_key
            self._wave_enemies = wave_enemies

        plan_view = {
            rnd: [
                {
                    "id": e.id,
                    "name": self.catalog.enemy_name(e.id),
                    "count": e.count,
                    "index": e.index,
                    "enemy_type": e.enemy_type,
                }
                for e in lst
            ]
            for rnd, lst in sorted(by_round.items())
        }
        payload: dict[str, Any] = {
            "is_decision_phase": self.decision_active,
            "is_rest_phase": (self.phase == "prep" and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "is_ready": self.is_ready,
            "is_question_round": False,
            "wave_enemy_key": wave_key,
            "wave_enemies": [*wave_enemies, *self._wave_extra_enemies] if target_round == self.round_num else wave_enemies,
            "spawn_plan": plan_view,
            "source_msg": 303,
        }
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        frame_unk = self._record_unknown_ids(enemy_ids=unk_enemies)
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("round_sync", payload, ts_sec))

    def _spectator_snapshot(self, source_msg: int) -> dict[str, Any]:
        # 不投影队友名册、商店、手牌或抉择，保留本机终局信息供结算。
        return {
            "phase": "spectator", "is_spectating": True, "source_msg": source_msg,
            "round_num": self.round_num, "my_seat": self.my_seat, "view_seat": self.view_seat,
            "hp": self.last_hp, "is_rest_phase": False, "is_battle": False, "is_ready": False,
            "is_decision_phase": False, "in_promo_pick": False, "roster_known": False,
        }

    def _simulation_team(self, segs, bonds, rnd):
        """Only exact, seated 302 segments. Never project foreign entities into the local roster."""
        rows = {seg.head.seat: seg for seg in segs if seg.head and seg.head.round == rnd}
        if not self.my_seat or self.my_seat not in rows or len(rows) < 2:
            return {}
        mates = []
        teammates_info = []
        profiles = getattr(self, "player_profiles", None) or {}
        for seat, seg in sorted(rows.items()):
            if seat == self.my_seat:
                continue
            h = seg.head
            prof = profiles.get(seat)
            nick = str(getattr(prof, "nick", "") or "")
            init_band = str(getattr(prof, "initial_band_id", "") or "")
            bond_rows_for_seat = [
                row
                for tb in bonds
                if tb.seat == seat
                for row in tb.table.rows
                if row.identifier in self.catalog.bond_id_by_num
            ]
            layers = {
                self.catalog.bond_id_by_num[row.identifier]: row.stack_count
                for row in bond_rows_for_seat
                if row.stack_count > 0
            }
            bond_counts = {
                self.catalog.bond_id_by_num[row.identifier]: row.char_count
                for row in bond_rows_for_seat
                if row.char_count > 0
            }
            active_bonds = [
                self.catalog.bond_id_by_num[row.identifier]
                for row in bond_rows_for_seat
                if row.active
            ]
            if not h.hp:
                mates.append(None)
                teammates_info.append(dict(
                    seat=seat, nick=nick, initial_band_id=init_band, round=rnd,
                    hp=0, level=h.level, board=[], layers=layers,
                    bond_counts=bond_counts, active_bonds=active_bonds,
                ))
                continue
            chars = {ch.entity_id: ch for ch in seg.chars}
            items = {it.entity_id: it for it in seg.items}
            board = []
            sim_board = []
            loadout = self.player_loadout_by_key.get(seat, {})
            for unit in seg.units:
                if unit.f != 0 or unit.e not in chars:
                    continue
                cell = proto_xy_to_col_row(unit.x, unit.y)
                if cell is None:
                    continue
                char = chars[unit.e]
                name, elite = self._resolve_char(char.chess, seat)
                gear = []
                for uid in char.equips:
                    if uid in items:
                        item, golden = self._resolve_item(items[uid].chess)
                        gear.append(dict(name=item, elite=golden))
                board.append(dict(uid=101+len(board), cell=list(cell), dir=proto_dir_to_facing(unit.d),
                                  name=name, elite=elite, items=gear))
                # Stand-ins can share a display name across slots. As for the local
                # seat, model the exact base piece while keeping its display name.
                key = self.catalog.base_chess_key(char.chess)
                entry = loadout.get(key)
                piece = board[-1]
                if entry and entry.char_type == 1 and "_diy" not in key and self.catalog.names.get(key):
                    piece = dict(piece, name=self.catalog.names[key])
                sim_board.append(piece)
            teammates_info.append(dict(
                seat=seat, nick=nick, initial_band_id=init_band, round=rnd,
                hp=h.hp, level=h.level, board=board, layers=layers,
                bond_counts=bond_counts, active_bonds=active_bonds,
            ))
            if seg.unknown_char_ids or seg.unknown_item_ids:
                continue
            mates.append(dict(round=rnd, hp=h.hp, level=h.level, cap=min(12, max(8, len(board))), board=sim_board, layers=layers))
        result = {"mates": mates, "teammates_info": teammates_info}
        if len(rows) == 4:
            result["team_lp"] = sum(x.head.hp for x in rows.values())
        return result

    def _on_302(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        signal = parse_game_phase(data)
        team_bonds = sorted(
            parse_team_bond_tables(data, self.catalog.bond_identifiers),
            key=lambda p: p.shelf if p.shelf is not None else 0,
        )
        all_cmds = parse_command_tokens(data)

        segs: list[TeamSeg] = []
        for tb in team_bonds:
            if tb.shelf is None:
                continue
            contents = parse_player_contents(data, tb.shelf, self.catalog.char_ids, self.catalog.item_ids)
            head = read_seg_head(data, tb.shelf, verified=True)
            if contents is not None and head is not None:
                roster, units, end_off = contents
                segs.append(
                    TeamSeg(
                        offset=roster.start,
                        chars=roster.chars,
                        items=roster.items,
                        units=units,
                        end=end_off,
                        head=head,
                        unknown_char_ids=roster.unknown_char_ids,
                        unknown_item_ids=roster.unknown_item_ids,
                    )
                )
        segs.sort(key=lambda s: s.offset)
        if not segs:
            segs = parse_team_sync(data, self.catalog.char_ids, self.catalog.item_ids)

        if signal is not None and 1 <= data[0] <= 4:
            # 302 首字节是当前视角。首个完整回合帧可校正 306 等临时推断；
            # 同局后续视角变更不能把队友变成本机，尤其是本人 0 血后的选奖阶段。
            viewing = data[0]
            if signal.round == 1 and (self.round_num or 0) > 1:
                self._reset_match_state()
            elif self.phase == "spectator" and signal.round < (self.round_num or 0):
                return
            if not self._seat_confirmed or self.mode_id.startswith("mode_single"):
                if viewing != self.my_seat:
                    self._set_stand_ins({})
                self.my_seat = viewing
                self._seat_confirmed = True
            own = next((s.head for s in segs if s.head and s.head.seat == self.my_seat
                        and s.head.round == signal.round), None)
            out_of_play = own is not None and own.hp == 0 and (len(segs) > 1 or self.phase == "spectator")
            eliminated = self.phase == "spectator" and self.last_hp == 0
            if eliminated:
                out_of_play = True
            if viewing != self.my_seat or out_of_play:
                self.view_seat = viewing
                self.phase = "spectator"
                self._spectator_prep_round = signal.round if signal.phase == "prep" and data[1] == 3 else None
                self.round_num = signal.round
                if own is not None and not eliminated:
                    self.last_hp = own.hp
                self.is_ready = False
                self.last_in_promo_pick = False
                self.last_shop_cards = []
                self._clear_decision_state()
                out.append(("round_sync", self._spectator_snapshot(302), ts_sec))
                return
            self.view_seat = None
            self._sync_my_diy_fallback()
        elif self.phase == "spectator":
            return
        if self.my_seat is None:
            inferred_seat = self._match_seat_by_layout(segs)
            if inferred_seat is not None:
                self.my_seat = inferred_seat
                self._sync_my_diy_fallback()

        seat_known = self.my_seat is not None
        own_bond = next((tb.table for tb in team_bonds if seat_known and tb.seat == self.my_seat), None)
        mine = next((s for s in segs if seat_known and s.head is not None and s.head.seat == self.my_seat), None)
        mine_exact = mine is not None
        if mine is None and seat_known:
            mine = self._match_own_segment(segs)
        raw_round = signal.round if signal is not None else (data[2] if len(data) >= 3 else 0)
        head = mine.head if (mine is not None and mine.head is not None) else (
            find_local_head(data, self.my_seat, raw_round) if (seat_known and self.my_seat is not None) else None
        )

        if signal is None and mine is None and head is None and own_bond is None:
            return
        round_num = signal.round if signal is not None else (head.round if head is not None else raw_round)
        if not (1 <= round_num <= 30):
            return

        prev_phase = self.phase
        is_new_round = self.round_num != round_num
        if is_new_round:
            self.round_num = round_num
            self.round_kills = 0
            self.round_leaks = 0
            self.is_ready = False
            self.view_seat = None
            self._begin_wave(round_num)

        unk_chess: list[int] = []
        unk_items: list[int] = []
        unk_bonds: list[int | str] = []
        unk_bands: list[str] = []
        unk_enemies: list[str] = []
        unk_enemy_effects: list[str] = []

        for tb in team_bonds:
            unk_bonds.extend(tb.table.unknown_identifiers)
        if own_bond is not None:
            self.bond_rows = {row.identifier: row for row in own_bond.rows}
            extras = parse_player_extra_enemies(data, own_bond.end)
            if extras is not None:
                self._wave_extra_enemies = [
                    {"id": e.id, "name": self.catalog.enemy_name(e.id), "count": e.count, "extra": True}
                    for e in extras
                ]

        if mine is not None:
            self.roster = Roster(
                chars=mine.chars,
                items=mine.items,
                start=mine.offset,
                end=mine.end,
                unknown_char_ids=mine.unknown_char_ids,
                unknown_item_ids=mine.unknown_item_ids,
            )
            self._update_roster_names(self.roster)
            unk_chess.extend(mine.unknown_char_ids)
            unk_items.extend(mine.unknown_item_ids)
            if mine_exact or mine.units:
                self.layout = mine.units
                self.layout_known = True

        cmd_info: dict[str, Any] | None = None
        if mine is not None and mine_exact:
            after_cmds = [tk for tk in all_cmds if mine.end <= tk.at <= mine.end + 1200]
            if after_cmds:
                cmd_info = self._build_command_info([after_cmds[0]])
        elif own_bond is not None:
            after_cmds = [tk for tk in all_cmds if own_bond.end <= tk.at <= own_bond.end + 1200]
            if after_cmds:
                cmd_info = self._build_command_info([after_cmds[0]])
        if cmd_info is not None and self.catalog.skills and cmd_info["id"] not in self.catalog.skills:
            unk_bands.append(str(cmd_info["id"]))

        shop_cards: list[dict[str, Any]] | None = None
        in_promo_pick = False
        frozen: bool | None = None
        if head is not None:
            self.last_hp = head.hp
            self.last_gold = head.gold
            self.last_level = head.level
            self.last_price = head.price
            offers = parse_shop(data, head.shelf)
            if offers is not None:
                shop_cards, in_promo_pick, frozen = self._build_shop_cards(offers)
                for o in offers:
                    if not self.catalog.is_char(o.chess) and not self.catalog.is_item(o.chess):
                        unk_chess.append(o.chess)

        wave_limit = segs[0].offset if segs else len(data)
        wave_entries = parse_wave(data, wave_limit, round_num)
        if wave_entries:
            self._wave_enemy_key = self._select_primary_wave_enemy(wave_entries)
            self._wave_enemies = self._format_wave_enemies(wave_entries)
            if self.catalog.enemy_names:
                unk_enemies.extend(e.id for e in wave_entries if e.id not in self.catalog.enemy_names)

        enemy_eff_ids = parse_enemy_effect_tokens(data)
        enemy_buff_summary: dict[str, Any] | None = None
        if enemy_eff_ids:
            enemy_buff_summary = self.catalog.summarize_enemy_effects(enemy_eff_ids)
            self.active_enemy_effects = list(enemy_eff_ids)
            self.enemy_buff_summary = dict(enemy_buff_summary)
            if enemy_buff_summary.get("unknown_effect_ids"):
                unk_enemy_effects.extend(enemy_buff_summary["unknown_effect_ids"])

        frame_unk = self._record_unknown_ids(
            chess_ids=unk_chess,
            item_ids=unk_items,
            bond_ids=unk_bonds,
            band_ids=unk_bands,
            enemy_ids=unk_enemies,
            enemy_effect_ids=unk_enemy_effects,
        )

        frame_code = data[1] if len(data) >= 2 else 0
        decision = parse_decision_pool(data) if frame_code == 2 else None
        if frame_code == 2 and decision is not None:
            self._activate_decision_state(decision)
        else:
            self._clear_decision_state()
        next_phase = signal.phase if signal is not None else (self.phase if self.phase != "idle" else "prep")
        if next_phase == "battle" and prev_phase not in ("battle", "waiting", "assist"):
            self.hp_at_battle_start = self.last_hp
        if frame_code in (2, 3) or next_phase != "prep":
            self.is_ready = False
        self.phase = next_phase

        covenant_layers = self._covenant_layers_dict()
        units_proj: list[dict[str, Any]] | None = None
        summons_proj: list[dict[str, Any]] | None = None
        bench_proj: list[dict[str, Any]] | None = None
        equip_proj: list[dict[str, Any]] | None = None
        overflow_proj: list[dict[str, Any]] | None = None
        if self.roster is not None and self.layout_known:
            units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, self.layout)
            overflow_proj = self._project_overflow_bench(self.roster, self.layout)

        if next_phase in ("battle", "assist"):
            if units_proj is not None:
                out.append(
                    (
                        "board_sync",
                        {
                            "units": units_proj,
                            "summons": summons_proj or [],
                            "incremental": False,
                            "source_msg": 302,
                        },
                        ts_sec,
                    )
                )
            battle_payload: dict[str, Any] = {
                "round_num": round_num,
                "phase": next_phase,
                "code": frame_code,
                "is_decision_phase": False,
                "is_battle": True,
                "is_rest_phase": False,
                "is_ready": True,
                "source_msg": 302,
            }
            if self.my_seat is not None:
                battle_payload["my_seat"] = self.my_seat
            if self.mode_id:
                battle_payload["mode_id"] = self.mode_id
            if self.last_hp is not None:
                battle_payload["hp"] = self.last_hp
            if self.last_gold is not None:
                battle_payload["money"] = self.last_gold
            if self.last_level is not None:
                battle_payload["level"] = self.last_level
            if self.map_id:
                battle_payload["map_id"] = self.map_id
            if self.strategy_id:
                battle_payload["strategy_id"] = self.strategy_id
            if self.bond_rows:
                battle_payload["covenant_layers"] = covenant_layers
            if self._wave_enemy_key or self._wave_extra_enemies:
                battle_payload["wave_enemy_key"] = self._wave_enemy_key
                battle_payload["wave_enemies"] = [*self._wave_enemies, *self._wave_extra_enemies]
            if enemy_eff_ids and enemy_buff_summary is not None:
                battle_payload["enemy_effects"] = list(enemy_eff_ids)
                battle_payload["enemy_buff_summary"] = dict(enemy_buff_summary)
            if frame_unk:
                battle_payload["unknown_ids"] = frame_unk
            out.append(("battle_start", battle_payload, ts_sec))
            return

        if next_phase == "result":
            hp_loss = (
                max(0, self.hp_at_battle_start - self.last_hp)
                if (self.hp_at_battle_start is not None and self.last_hp is not None)
                else 0
            )
            res_payload: dict[str, Any] = {
                "round_num": round_num,
                "phase": "result",
                "code": frame_code,
                "kills": self.round_kills,
                "leaks": self.round_leaks,
                "hp_loss": hp_loss,
                "source_msg": 302,
            }
            if self.my_seat is not None:
                res_payload["my_seat"] = self.my_seat
            if self.mode_id:
                res_payload["mode_id"] = self.mode_id
            if self.last_hp is not None:
                res_payload["hp"] = self.last_hp
            if self.bond_rows:
                res_payload["covenant_layers"] = covenant_layers
            if frame_unk:
                res_payload["unknown_ids"] = frame_unk
            out.append(("battle_result", res_payload, ts_sec))
            return

        # 休整 / 决策 / 等待态 -> round_sync
        payload: dict[str, Any] = {
            "round_num": round_num,
            "phase": next_phase,
            "code": frame_code,
            "is_decision_phase": frame_code == 2,
            "is_rest_phase": (next_phase == "prep" and frame_code != 2),
            "is_battle": False,
            "is_ready": self.is_ready,
            "is_question_round": False,
            "in_promo_pick": in_promo_pick,
            "roster_known": bool(self.roster is not None),
            "source_msg": 302,
        }
        if mine_exact and payload["is_rest_phase"] and (self.mode_id or "").startswith("mode_multi_"):
            payload.update(self._simulation_team(segs, team_bonds, round_num))
        if signal is not None and signal.code == 3 and payload["is_rest_phase"]:
            # 只作重连去重标识，绝不用服务器时间减去本机系统时间。
            deadline = _u64(data, 3)
            if deadline not in (0, 0xFFFFFFFFFFFFFFFF):
                payload["prep_deadline_s"] = deadline
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if self.last_hp is not None:
            payload["hp"] = self.last_hp
        if self.last_gold is not None:
            payload["money"] = self.last_gold
        if self.last_level is not None:
            payload["level"] = self.last_level
            payload["shop_capacity"] = _slots_for_level(self.last_level)
        if self.last_price is not None:
            payload["upgrade_cost"] = self.last_price
        if frozen is not None:
            payload["frozen"] = frozen
        if self.map_id:
            payload["map_id"] = self.map_id
        if self.strategy_id:
            payload["strategy_id"] = self.strategy_id
        if self.bond_rows:
            payload["covenant_layers"] = covenant_layers
        if self._wave_enemy_key or self._wave_extra_enemies:
            payload["wave_enemy_key"] = self._wave_enemy_key
            payload["wave_enemies"] = [*self._wave_enemies, *self._wave_extra_enemies]
        if shop_cards is not None:
            payload["shop_cards"] = shop_cards
        if units_proj is not None:
            payload["units"] = units_proj
            payload["summons"] = summons_proj or []
            payload["bench"] = bench_proj or []
            payload["equip_bag"] = equip_proj or []
            payload["overflow_bench"] = overflow_proj or []
        if cmd_info is not None:
            payload["command"] = cmd_info
        if frame_code == 2 and decision is not None:
            payload["decision_event_id"] = self.decision_event_id
            payload["decision_options"] = list(self.decision_options)
            payload["decision_picked"] = dict(self.decision_picked)
            payload["decision_order"] = list(self.decision_order)
            payload["decision_turn_seq"] = self.decision_turn_seq
            payload["decision_current_seat"] = self.decision_current_seat
            payload["decision_turn_deadline_s"] = self.decision_turn_deadline_s
            payload["decision_phase_deadline_s"] = self.decision_phase_deadline_s
        if enemy_eff_ids and enemy_buff_summary is not None:
            payload["enemy_effects"] = list(enemy_eff_ids)
            payload["enemy_buff_summary"] = dict(enemy_buff_summary)
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("round_sync", payload, ts_sec))

    def _on_306(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        if len(data) < 14:
            return
        seat = data[0]
        if seat < 1 or seat > 4:
            return
        returning = self.phase == "spectator"
        if returning:
            # 306 自身没有独立阶段字段。同轮须已有休整证据，新轮须有完整商店和布局。
            if (not self._seat_confirmed or seat != self.my_seat or not self.last_hp or data[1] != 0
                    or data[2] > 120 or not 1 <= data[4] <= 6
                    or not self.round_num or not self.round_num <= data[3] <= 15):
                return
            if data[2] == 0:
                self.last_hp = 0
                self.round_num = data[3]
                out.append(("round_sync", self._spectator_snapshot(306), ts_sec))
                return
            if (self.view_seat not in (None, seat) or self.is_ready or self.decision_active
                    or (data[3] == self.round_num and self._spectator_prep_round != self.round_num)):
                return
        if self.my_seat is None and (self.view_seat is None or self.view_seat == seat):
            self.my_seat = seat
            self._sync_my_diy_fallback()
        if self.my_seat is not None and seat != self.my_seat:
            # 观战队友快照，仅缓存，绝不污染本机棋盘/商店
            self.teammate_snapshots[seat] = {
                "seat": seat,
                "hp": data[2] if data[2] <= 120 else None,
                "round": data[3],
                "level": data[4],
                "gold": data[5],
                "ts": ts_sec,
            }
            return

        round_num = data[3]
        if not (1 <= round_num <= 30):
            return
        contents = parse_player_contents(data, 12, self.catalog.char_ids, self.catalog.item_ids)
        offers = parse_shop(data, 12)
        if returning:
            if (contents is None or not offers or contents[0].unknown_char_ids or contents[0].unknown_item_ids
                    or len({o.index for o in offers}) != len(offers)
                    or not any(o.price > 0 for o in offers)
                    or any(proto_shop_slot_to_screen(o.index) is None
                           or not (self.catalog.is_char(o.chess) or self.catalog.is_item(o.chess))
                           for o in offers)):
                return
        if self.round_num != round_num:
            self.round_num = round_num
            self.round_kills = 0
            self.round_leaks = 0
            if self.phase == "idle":
                self.phase = "prep"
            self._begin_wave(round_num)

        if data[2] <= 120:
            self.last_hp = data[2]
        if 1 <= data[4] <= 6:
            self.last_level = data[4]
        self.last_gold = data[5]
        self.last_price = data[6]

        unk_chess: list[int] = []
        unk_items: list[int] = []
        unk_bonds: list[int | str] = []
        unk_bands: list[str] = []

        bond_table = parse_player_bond_table(data, 12, self.catalog.bond_identifiers)
        if bond_table is not None:
            self.bond_rows = {row.identifier: row for row in bond_table.rows}
            unk_bonds.extend(bond_table.unknown_identifiers)
        cmd_info = self._build_command_info(parse_command_tokens(data))
        if cmd_info is not None and self.catalog.skills and cmd_info["id"] not in self.catalog.skills:
            unk_bands.append(str(cmd_info["id"]))

        previous_roster = self.roster
        roster = contents[0] if contents is not None else parse_roster(data, self.catalog.char_ids, self.catalog.item_ids)
        if roster is not None:
            self.roster = roster
            self._update_roster_names(roster)
            unk_chess.extend(roster.unknown_char_ids)
            unk_items.extend(roster.unknown_item_ids)
        if contents is not None:
            self.layout = contents[1]
            self.layout_known = True

        shop_cards: list[dict[str, Any]] | None = None
        in_promo_pick = False
        frozen: bool | None = None
        if offers is not None:
            shop_cards, in_promo_pick, frozen = self._build_shop_cards(offers)
            for o in offers:
                if not self.catalog.is_char(o.chess) and not self.catalog.is_item(o.chess):
                    unk_chess.append(o.chess)
        elif contents is not None and data[12] == 0:
            shop_cards = []
            self.last_shop_cards = []
            self.last_in_promo_pick = False
            self.last_frozen = False

        payload: dict[str, Any] = {
            "seat": seat,
            "round_num": round_num,
            "hp": self.last_hp,
            "level": self.last_level,
            "money": self.last_gold,
            "upgrade_cost": self.last_price,
            "shop_capacity": _slots_for_level(self.last_level),
            "is_decision_phase": self.decision_active,
            "is_rest_phase": (self.phase in ("idle", "prep") and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "is_ready": self.is_ready,
            "is_question_round": False,
            "in_promo_pick": in_promo_pick,
            "roster_known": bool(self.roster is not None),
            # Projection can fall back to a previous roster or level. That is useful
            # for display, but is not independent evidence after an OCR action.
            "inventory_observed": (contents is not None and offers is not None
                                   and data[2] <= 120 and 1 <= data[4] <= 6),
            "source_msg": 306,
        }
        if self.view_seat is not None:
            payload["view_seat"] = self.view_seat
        if payload["inventory_observed"]:
            removed_id = _single_removed_item(previous_roster, roster)
            if removed_id is not None:
                payload["removed_unbound_item_id"] = removed_id
            else:
                worn = _single_equipped_item(previous_roster, roster)
                if worn is not None:
                    payload["equipped_item_id"], payload["equipped_recipient_id"] = worn
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if frozen is not None:
            payload["frozen"] = frozen
        if self.map_id:
            payload["map_id"] = self.map_id
        if self.strategy_id:
            payload["strategy_id"] = self.strategy_id
        covenant_layers = self._covenant_layers_dict()
        if self.bond_rows:
            payload["covenant_layers"] = covenant_layers
            if bond_table is None:
                # Cached stacks can still be displayed, but cannot prove an item effect.
                payload["covenant_layers_observed"] = False
        if self._wave_enemy_key or self._wave_extra_enemies:
            payload["wave_enemy_key"] = self._wave_enemy_key
            payload["wave_enemies"] = [*self._wave_enemies, *self._wave_extra_enemies]
        if shop_cards is not None:
            payload["shop_cards"] = shop_cards
        if self.roster is not None and self.layout_known:
            units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, self.layout)
            payload["units"] = units_proj
            payload["summons"] = summons_proj
            payload["bench"] = bench_proj
            payload["equip_bag"] = equip_proj
            payload["overflow_bench"] = self._project_overflow_bench(self.roster, self.layout)
        if cmd_info is not None:
            payload["command"] = cmd_info
        frame_unk = self._record_unknown_ids(
            chess_ids=unk_chess,
            item_ids=unk_items,
            bond_ids=unk_bonds,
            band_ids=unk_bands,
        )
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        if returning:
            if frame_unk or in_promo_pick:
                return
            self.phase = "prep"
            self.view_seat = self._spectator_prep_round = None
            payload.update(is_spectating=False, view_seat=seat, is_rest_phase=True)
        out.append(("round_sync", payload, ts_sec))

    def _on_354(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        if len(data) < 20:
            return
        ack_seq = _u32(data, 0)
        seat = data[7]
        # Replayed 354s must not consume the next command label or rewind the
        # roster, even when two purchases have the same slot, name and cost.
        if seat == self.my_seat and 0 < ack_seq <= self._last_local_shop_ack:
            out.append(("action_ack", dict(source_msg=354, ack_seq=ack_seq, seat=seat,
                                           my_seat=seat, duplicate_ack=True,
                                           inventory_observed=False), ts_sec))
            return
        if self._seat_confirmed and 1 <= seat <= 4 and seat != self.my_seat:
            return
        if self.my_seat is None and 1 <= seat <= 4 and data[8] == 0 and data[9] <= 120:
            self.my_seat = seat
            self._sync_my_diy_fallback()
        if data[9] <= 120:
            self.last_hp = data[9]
        if 1 <= data[10] <= 30:
            if self.round_num != data[10]:
                self._begin_wave(data[10])
            self.round_num = data[10]
            if self.phase == "idle":
                self.phase = "prep"
        if 1 <= data[11] <= 6:
            self.last_level = data[11]
        self.last_gold = data[12]
        self.last_price = data[13]

        unk_chess: list[int] = []
        unk_items: list[int] = []
        unk_bonds: list[int | str] = []
        unk_bands: list[str] = []

        if self.my_seat is None or seat == self.my_seat:
            bond_table = parse_player_bond_table(data, 19, self.catalog.bond_identifiers)
            if bond_table is not None:
                self.bond_rows = {row.identifier: row for row in bond_table.rows}
                unk_bonds.extend(bond_table.unknown_identifiers)
        cmd_info = self._build_command_info(parse_command_tokens(data))
        if cmd_info is not None and self.catalog.skills and cmd_info["id"] not in self.catalog.skills:
            unk_bands.append(str(cmd_info["id"]))

        contents = parse_player_contents(data, 19, self.catalog.char_ids, self.catalog.item_ids)
        roster = contents[0] if contents is not None else parse_roster(data, self.catalog.char_ids, self.catalog.item_ids)
        if roster is not None:
            self.roster = roster
            self._update_roster_names(roster)
            unk_chess.extend(roster.unknown_char_ids)
            unk_items.extend(roster.unknown_item_ids)
        if contents is not None:
            self.layout = contents[1]
            self.layout_known = True

        offers = parse_shop(data, 19)
        shop_cards: list[dict[str, Any]] | None = None
        in_promo_pick = False
        frozen: bool | None = None
        if offers is not None:
            shop_cards, in_promo_pick, frozen = self._build_shop_cards(offers)
            for o in offers:
                if not self.catalog.is_char(o.chess) and not self.catalog.is_item(o.chess):
                    unk_chess.append(o.chess)
        elif contents is not None and data[19] == 0:
            shop_cards = []
            self.last_shop_cards = []
            self.last_in_promo_pick = False
            self.last_frozen = False

        action_name = self._last_c2s_action or "receipt"
        self._last_c2s_action = ""
        fresh_ack = seat == self.my_seat and ack_seq > self._last_local_shop_ack
        if fresh_ack:
            self._last_local_shop_ack = ack_seq
        payload: dict[str, Any] = {
            "ack_seq": ack_seq,
            "action": action_name,
            "seat": seat,
            "money": self.last_gold,
            "level": self.last_level,
            "hp": self.last_hp,
            "upgrade_cost": self.last_price,
            "shop_capacity": _slots_for_level(self.last_level),
            "in_promo_pick": in_promo_pick,
            "is_rest_phase": (self.phase in ("idle", "prep") and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "shop_expanded": True,
            "roster_known": bool(self.roster is not None),
            "inventory_observed": (fresh_ack and contents is not None and offers is not None
                                   and data[9] <= 120 and 1 <= data[10] <= 30 and 1 <= data[11] <= 6),
            "replace_shop": True,
            "incremental": False,
            "source_msg": 354,
        }
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if frozen is not None:
            payload["frozen"] = frozen
        if self.strategy_id:
            payload["strategy_id"] = self.strategy_id
        covenant_layers = self._covenant_layers_dict()
        if self.bond_rows:
            payload["covenant_layers"] = covenant_layers
        if shop_cards is not None:
            payload["shop_cards"] = shop_cards
        if self.roster is not None and self.layout_known:
            units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, self.layout)
            payload["units"] = units_proj
            payload["summons"] = summons_proj
            payload["bench"] = bench_proj
            payload["equip_bag"] = equip_proj
            payload["overflow_bench"] = self._project_overflow_bench(self.roster, self.layout)
        if cmd_info is not None:
            payload["command"] = cmd_info
        frame_unk = self._record_unknown_ids(
            chess_ids=unk_chess,
            item_ids=unk_items,
            bond_ids=unk_bonds,
            band_ids=unk_bands,
        )
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("action_ack", payload, ts_sec))

    def _on_310(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        records = parse_player_state(data)
        if not records:
            return
        team_list: list[dict[str, Any]] = []
        own_rec: PlayerStateRecord | None = None
        for rec in records:
            if rec.hp == 0 and rec.state <= 1 and (self.round_num or 0) <= 1:
                continue
            self.team_states[rec.seat] = rec
            team_list.append(
                {
                    "seat": rec.seat,
                    "hp": rec.hp,
                    "level": rec.level,
                    "state": rec.state,
                    "perfect_win_streak": rec.perfect_win_streak,
                    "win_streak": rec.win_streak,
                    "lose_streak": rec.lose_streak,
                }
            )
            if self.my_seat is not None and rec.seat == self.my_seat:
                own_rec = rec
        if own_rec is None and self.my_seat is None and len(records) == 1:
            rec0 = records[0]
            if not (rec0.hp == 0 and rec0.state <= 1 and (self.round_num or 0) <= 1):
                own_rec = rec0

        if not team_list:
            return
        if (own_rec is not None and own_rec.state == 4) or (
            own_rec is None and all(r.state == 4 for r in records)
        ):
            self._clear_decision_state()
        payload: dict[str, Any] = {
            "team_states": team_list,
            "is_decision_phase": self.decision_active,
            "is_rest_phase": (self.phase == "prep" and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "is_question_round": False,
            "source_msg": 310,
        }
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if own_rec is not None:
            self.last_hp = own_rec.hp
            payload["hp"] = own_rec.hp
            if 1 <= own_rec.level <= 6:
                self.last_level = own_rec.level
                payload["level"] = own_rec.level
                payload["shop_capacity"] = _slots_for_level(own_rec.level)
            payload["player_state"] = own_rec.state
            payload["perfect_win_streak"] = own_rec.perfect_win_streak
            payload["win_streak"] = own_rec.win_streak
            payload["lose_streak"] = own_rec.lose_streak
            if own_rec.state == 3:
                self.is_ready = True
                payload["is_ready"] = True
            elif own_rec.state == 2:
                self.is_ready = False
                payload["is_ready"] = False
            elif own_rec.state == 4:
                self.phase = "battle"
                payload["is_battle"] = True
                payload["is_rest_phase"] = False
                payload["is_decision_phase"] = False
            elif own_rec.state == 5 and self.phase == "battle":
                self.phase = "waiting"
                payload["is_battle"] = False
        out.append(("round_sync", payload, ts_sec))

    def _on_311(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        res = parse_round_result(data)
        if res is None:
            return
        if self.phase == "battle":
            self.phase = "waiting"
        hp_loss = (
            max(0, self.hp_at_battle_start - self.last_hp)
            if (self.hp_at_battle_start is not None and self.last_hp is not None)
            else 0
        )
        payload: dict[str, Any] = {
            "round_num": res.round if res.round >= 1 else (self.round_num or 1),
            "survivors": res.survivors,
            "kills": self.round_kills,
            "leaks": self.round_leaks,
            "hp_loss": hp_loss,
            "source_msg": 311,
        }
        if self.last_hp is not None:
            payload["hp"] = self.last_hp
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        out.append(("battle_result", payload, ts_sec))

    def _layout_observed(self, rows: tuple[UnitPos, ...]) -> bool:
        """328 只报位置。投影会给漏掉的干员补空槽，不能拿补出来的整备格当作实测。"""
        if self.roster is None:
            return False
        expected = {c.entity_id for c in self.roster.chars}
        seen: set[int] = set()
        occupied: set[object] = set()
        for u in rows:
            if u.f == 1:  # 背包坐标不说明已穿戴装备，也不证明发生了交易。
                continue
            if u.f != 3:
                if u.e not in expected or u.e in seen:
                    return False
                seen.add(u.e)
            if u.x >= 2 and u.y >= 3:
                pos = proto_xy_to_col_row(u.x, u.y)
            elif u.x < 1 or u.y < 1:
                if u.f == 0 and u.x < 1 and -16 <= u.y <= -10:
                    pos = ("overflow", int(u.y))
                else:
                    pos = proto_bench_y_to_screen(u.y)
            else:
                return False
            if pos is None or pos in occupied:
                return False
            occupied.add(pos)
        if seen == expected:
            return True
        missing = expected - seen
        if not self.layout_known or not all(slot in occupied for slot in range(10)):
            return False
        known_overflow = {
            u.e for u in self.layout
            if u.f == 0 and u.x < 1 and -16 <= u.y <= -10
        }
        # Omitted entries may be carried across a full bench only. A
        # duplicate temporary index cannot prove where either unit is.
        preserved = [u for u in self.layout if u.e in missing and u.e in known_overflow]
        return (len(preserved) == len(missing) == len({u.y for u in preserved})
                and missing.issubset(known_overflow)
                and all(("overflow", u.y) not in occupied for u in preserved))

    def _on_328(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        receipt = parse_layout_receipt(data, self.catalog.bond_identifiers)
        if receipt is None:
            return
        if self.my_seat is None:
            self.my_seat = receipt.seat
            self._sync_my_diy_fallback()
        if receipt.seat != self.my_seat:
            return

        observed = self._layout_observed(receipt.units)
        if observed:
            seen_in_receipt = {u.e for u in receipt.units if u.f == 0}
            expected_chars = {c.entity_id for c in self.roster.chars} if self.roster is not None else set()
            preserved_overflow = tuple(
                u for u in self.layout
                if u.f == 0 and u.x < 1 and -16 <= u.y <= -10
                and u.e in expected_chars and u.e not in seen_in_receipt
            )
            self.layout = receipt.units + preserved_overflow
            self.layout_known = True
        for row in receipt.rows:
            self.bond_rows[row.identifier] = row

        covenant_layers = self._covenant_layers_dict()
        bond_deltas = [
            {
                "identifier": row.identifier,
                "bond_id": self.catalog.bond_id_by_num.get(row.identifier, ""),
                "name": (
                    self._norm_covenant(self.catalog.bond_id_by_num[row.identifier])
                    if row.identifier in self.catalog.bond_id_by_num
                    else self.catalog.bond_name(row.identifier)
                ),
                "active": row.active,
                "stack_count": row.stack_count,
                "char_count": row.char_count,
            }
            for row in receipt.rows
        ]
        if self.phase == "idle":
            self.phase = "prep"
        payload: dict[str, Any] = {
            "action": "layout",
            "seat": receipt.seat,
            "is_rest_phase": (self.phase in ("idle", "prep") and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "roster_known": bool(self.roster is not None),
            "incremental": False,
            "covenant_layers": covenant_layers,
            "bond_deltas": bond_deltas,
            "source_msg": 328,
            "layout_observed": observed,
        }
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if self.roster is not None or receipt.units:
            layout_for_proj = self.layout if observed else receipt.units
            units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, layout_for_proj)
            payload["units"] = units_proj
            payload["summons"] = summons_proj
            payload["bench"] = bench_proj
            payload["equip_bag"] = equip_proj
            payload["overflow_bench"] = self._project_overflow_bench(self.roster, layout_for_proj)
        frame_unk = self._record_unknown_ids(bond_ids=receipt.unknown_identifiers)
        if frame_unk:
            payload["unknown_ids"] = frame_unk
        out.append(("action_ack", payload, ts_sec))

    def _on_327(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        units_raw = parse_layout(data)
        if units_raw is None:
            return
        # A request is useful as a seat hint when attaching mid-match, never as
        # the board to persist or use when an unrelated sync lacks a layout.
        if self.my_seat is None and not self.layout_known:
            self.layout = units_raw
        units_proj, summons_proj, bench_proj, equip_proj = self._project_layout(self.roster, units_raw)
        rk = bool(self.roster is not None)
        out.append(
            (
                "board_sync",
                {"units": units_proj, "summons": summons_proj, "incremental": False, "roster_known": rk, "source_msg": 327},
                ts_sec,
            )
        )
        out.append(
            (
                "bench_sync",
                {
                    "bench": bench_proj,
                    "overflow_bench": self._project_overflow_bench(self.roster, units_raw),
                    "incremental": False,
                    "roster_known": rk,
                    "source_msg": 327,
                },
                ts_sec,
            )
        )
        out.append(
            (
                "equip_sync",
                {"equip_bag": equip_proj, "incremental": False, "roster_known": rk, "source_msg": 327},
                ts_sec,
            )
        )

    def _on_332(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        parsed = parse_decision_pick_s2c_332(data)
        if parsed is None:
            return
        self.decision_picked[parsed.opt_idx] = parsed.seat
        self.decision_turn_seq = max(self.decision_turn_seq, parsed.turn_seq)
        if parsed.next_deadline_epoch_s is not None:
            self.decision_turn_deadline_s = parsed.next_deadline_epoch_s
        if self.decision_order:
            if self.decision_turn_seq < len(self.decision_order):
                self.decision_current_seat = self.decision_order[self.decision_turn_seq]
                completed = False
            else:
                self.decision_current_seat = None
                completed = True
        else:
            self.decision_current_seat = None
            completed = False

        payload: dict[str, Any] = {
            "seat": parsed.seat,
            "opt_idx": parsed.opt_idx,
            "next_deadline_epoch_s": parsed.next_deadline_epoch_s,
            "turn_seq": parsed.turn_seq,
            "source_msg": 332,
            "decision_event_id": self.decision_event_id,
            "decision_options": list(self.decision_options),
            "decision_picked": dict(self.decision_picked),
            "decision_order": list(self.decision_order),
            "decision_turn_seq": self.decision_turn_seq,
            "decision_current_seat": self.decision_current_seat,
            "decision_completed": completed,
            "decision_turn_deadline_s": self.decision_turn_deadline_s,
            "decision_phase_deadline_s": self.decision_phase_deadline_s,
        }
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        out.append(("decision_pick", payload, ts_sec))

    def _on_331(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        parsed = parse_decision_pick_c2s_331(data)
        if parsed is None:
            return
        self.last_decision_submit_opt = parsed.opt_idx
        payload: dict[str, Any] = {
            "opt_idx": parsed.opt_idx,
            "source_msg": 331,
        }
        if self.decision_event_id is not None:
            payload["decision_event_id"] = self.decision_event_id
        if self.decision_options:
            payload["decision_options"] = list(self.decision_options)
            if 0 <= parsed.opt_idx < len(self.decision_options):
                payload["oid"] = self.decision_options[parsed.opt_idx]
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        out.append(("decision_submit", payload, ts_sec))

    def _on_307(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        if len(data) != 1 or data[0] not in (0, 1):
            return
        self.is_ready = data[0] == 1
        payload: dict[str, Any] = {
            "is_decision_phase": self.decision_active,
            "is_ready": self.is_ready,
            "is_rest_phase": (self.phase in ("idle", "prep") and not self.decision_active),
            "is_battle": self.phase in ("battle", "assist"),
            "is_question_round": False,
            "source_msg": 307,
        }
        if self.round_num is not None:
            payload["round_num"] = self.round_num
        if self.my_seat is not None:
            payload["my_seat"] = self.my_seat
        if self.mode_id:
            payload["mode_id"] = self.mode_id
        out.append(("round_sync", payload, ts_sec))

    def _on_319(self, data: bytes, ts_sec: float, out: list[tuple[str, dict[str, Any], float]]) -> None:
        if not data:
            return
        frozen = data[0] == 1
        updated_cards = [dict(c, locked=frozen) for c in self.last_shop_cards]
        self.last_shop_cards = updated_cards
        self.last_frozen = bool(frozen)
        out.append(
            (
                "shop_sync",
                {
                    "frozen": frozen,
                    "shop_cards": updated_cards,
                    "replace": True,
                    "source_msg": 319,
                },
                ts_sec,
            )
        )


__all__ = [
    "DEFAULT_ROOM_PORTS",
    "DEFAULT_BATTLE_PORTS",
    "DEFAULT_ROOM_PORTS_SPEC",
    "DEFAULT_BATTLE_PORTS_SPEC",
    "DEFAULT_CAPTURE_PORTS_SPEC",
    "MAX_FRAME_LEN",
    "LINKTYPE_NULL",
    "LINKTYPE_ETHERNET",
    "LINKTYPE_PPP",
    "LINKTYPE_RAW_ALT",
    "LINKTYPE_RAW",
    "LINKTYPE_LOOP",
    "LINKTYPE_LINUX_SLL",
    "LINKTYPE_IPV4",
    "LINKTYPE_LINUX_SLL2",
    "PROTO_FACING_MAP",
    "FACING_MAP",
    "KNOWN_C2S_MSGS",
    "KNOWN_S2C_MSGS",
    "parse_ports_spec",
    "format_ports_spec",
    "is_loopback_ip",
    "proto_xy_to_col_row",
    "proto_dir_to_facing",
    "proto_shop_slot_to_screen",
    "proto_bench_y_to_screen",
    "proto_equip_y_to_screen",
    "extract_l3",
    "extract_tcp_segment",
    "read_pcap_tcp_segments",
    "infer_arknights_msg_dir",
    "classify_arknights_msg_role",
    "is_plausible_arknights_header",
    "RawPcapPacket",
    "TcpSegment",
    "ProtoFrame",
    "FlowEvent",
    "RosterChar",
    "RosterItem",
    "Roster",
    "Offer",
    "UnitPos",
    "SegHead",
    "TeamSeg",
    "BondState",
    "BondTable",
    "PlayerBondTable",
    "LayoutReceipt",
    "ExtraEnemyEntry",
    "BanPoolSetData",
    "RoomBanPoolData",
    "ChessHeader",
    "ChessBanPoolData",
    "ChessPlayerProfile",
    "ChessOperatorLoadout",
    "ChessPlayerLoadouts",
    "GamePhaseInfo",
    "DecisionHeader",
    "DecisionPickReceipt",
    "DecisionPickSubmit",
    "WaveEntry",
    "SpawnPlanEntry",
    "CommandToken",
    "EnemyEffectInstance",
    "PlayerStateRecord",
    "RoundResultInfo",
    "PcapngTailReader",
    "StrongholdFlowTracker",
    "LocalProxyFlowRouter",
    "StrongholdChessCatalog",
    "StrongholdProtoCatalog",
    "load_catalog",
    "StrongholdBinaryDecoder",
    "parse_bond_table",
    "parse_counted_roster",
    "counted_roster_end",
    "parse_player_bond_table",
    "parse_team_bond_tables",
    "parse_player_extra_enemies",
    "parse_layout_receipt",
    "parse_at",
    "parse_roster",
    "parse_player_contents",
    "parse_layout",
    "parse_shop",
    "parse_diy_map",
    "parse_room_ban_pool",
    "resolve_room_bans",
    "parse_chess_header",
    "parse_chess_ban_pool",
    "parse_chess_players",
    "parse_chess_loadouts",
    "parse_chess_sync_tail",
    "parse_game_phase",
    "parse_decision_pool",
    "parse_decision_pick_s2c_332",
    "parse_decision_pick_c2s_331",
    "parse_wave",
    "parse_spawn_plan",
    "parse_command_tokens",
    "parse_enemy_effect_instances",
    "parse_enemy_effect_tokens",
    "read_seg_head",
    "parse_seg_head",
    "find_local_head",
    "parse_team_sync",
    "parse_player_state",
    "parse_round_result",
]
