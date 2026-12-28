"""
===============================================================================
纯被动本地旁路抓包与离线报文回放层（packet_capture.py）
===============================================================================
设计红线与架构分层：
  1. 严格纯被动只读旁路：绝不向游戏进程注入 DLL/Frida/Hook、绝不读取或修改游戏进程内存、
     绝不篡改游戏客户端或强制欺骗证书信任链。提供 audit_passive_capture_safety() 静态与运行期自检。
  2. 分层数据源（PacketSource）：
     - JsonlReplaySource (`replay://...`)：无特权离线 JSONL 报文逐行回放；
     - PcapReplaySource (`pcap://...`)：纯 Python `.pcap` / `.pcapng` 只读解析，支持
       `LINKTYPE_NULL=0`（4B 协议族头）、`LINKTYPE_ETHERNET=1`（含 802.1Q）、
       `LINKTYPE_RAW=101`、`LINKTYPE_LINUX_SLL=113`，支持 TCP 序列号分段流重组与 HTTP/WS 拆包粘包；
     - LocalPlaintextBridgeSource (`udp://` / `ws://` / `http_tap://` / `""` / `"auto"`)：
       无特权本地明文旁路监听通道；
     - PassiveSocketSnifferSource (`passive://...`)：纯被动网卡/环回旁路适配层，先探测权限与
       Npcap/WinDivert 可用性，无权限或缺失驱动时诚实返回 `permission_denied_admin_required` /
       `npcap_unavailable` 并建议回退。
  3. 诚实可解边界（classify_wire_payload）：
     - 精确识别 TLS Record Header（0x14..0x17 + 0x03 0x00..0x04）-> `"tls_encrypted"`；
     - 识别不可解析高熵二进制流 -> `"unsupported_binary"`；
     - 明文 JSON / HTTP / WebSocket 经 `StrongholdCatalogMapper` 归一化为标准化 `PacketEvent`（置信度 1.0）。
"""

from __future__ import annotations

import ast
from collections import deque
import base64
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

# ── 链路层常量 ──────────────────────────────────────────────────────────────
LINKTYPE_NULL = 0
LINKTYPE_ETHERNET = 1
LINKTYPE_PPP = 9
LINKTYPE_RAW_12 = 12
LINKTYPE_RAW = 101
LINKTYPE_LOOP = 108
LINKTYPE_LINUX_SLL = 113
LINKTYPE_IPV4 = 228
LINKTYPE_LINUX_SLL2 = 276

# 默认卫戍协议房间/战斗服抓包端口规格（与 stronghold_proto / stronghold_cap.exe 保持一致）
DEFAULT_CAPTURE_PORTS_SPEC = "6000-6009,6100-6109"
DEFAULT_CAPTURER_NAMES: tuple[str, ...] = ("stronghold_cap.exe", "ak-cap.exe")

# 标准事件类型
VALID_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "round_sync",
        "shop_sync",
        "bench_sync",
        "board_sync",
        "equip_sync",
        "ban_sync",
        "strategy_pick",
        "reward_pick",
        "battle_start",
        "battle_result",
        "action_ack",
        "protocol_notice",
    }
)

# 严禁出现的进程注入 / Hook / 内存读取符号（静态与运行期共用）
FORBIDDEN_INJECTION_SYMBOLS: tuple[str, ...] = (
    "CreateRemoteThread",
    "CreateRemoteThreadEx",
    "WriteProcessMemory",
    "VirtualAllocEx",
    "VirtualProtectEx",
    "ReadProcessMemory",
    "OpenProcess",
    "SetWindowsHookEx",
    "SetWindowsHookExA",
    "SetWindowsHookExW",
    "QueueUserAPC",
    "NtWriteVirtualMemory",
    "NtReadVirtualMemory",
    "frida",
    "pymem",
    "process_vm_readv",
    "process_vm_writev",
    "ptrace",
)

_ROOT_MAA = Path(__file__).resolve().parent.parent
_WORKSPACE = _ROOT_MAA.parent
_DEFAULT_RL_DATA = _WORKSPACE / "stronghold_rl_ai" / "data"

_BUILTIN_OPERATOR_ALIASES: dict[str, str] = {
    "char_103_angel": "能天使",
    "char_1037_apple": "新约能天使",
    "char_002_amiya": "阿米娅",
    "char_1001_amiya2": "阿米娅",
    "char_1037_amiya3": "阿米娅",
}

_BUILTIN_BOND_ALIASES: dict[str, str] = {
    "yanShip": "炎",
    "sargonShip": "萨尔贡",
    "victoriaShip": "维多利亚",
    "egirShip": "阿戈尔",
    "kazimierzShip": "卡西米尔",
    "kjeragShip": "谢拉格",
    "siracusaShip": "叙拉古",
    "lethaniaShip": "莱塔尼亚",
    "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚",
}

_FACING_MAP: dict[str, str] = {
    "left": "left",
    "l": "left",
    "0": "left",
    "right": "right",
    "r": "right",
    "1": "right",
    "up": "up",
    "u": "up",
    "2": "up",
    "down": "down",
    "d": "down",
    "3": "down",
}

_RE_ACT_AUTOCHESS_PREFIX = re.compile(r"^act\d+autochess_", re.IGNORECASE)


@dataclass(frozen=True)
class PacketEvent:
    seq: int
    ts: float
    kind: str
    payload: dict[str, Any]
    raw_bytes_len: int = 0
    confidence: float = 1.0


@dataclass(frozen=True)
class PacketIngestStatus:
    state: str
    source_kind: str
    packets_seen: int = 0
    plaintext_events: int = 0
    encrypted_packets: int = 0
    last_error: str = ""
    fallback_recommended: bool = False
    unknown_ids: dict[str, list[Any]] = field(default_factory=dict)


def _resolve_rl_data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None and Path(data_dir).is_dir():
        return Path(data_dir)
    if _DEFAULT_RL_DATA.is_dir():
        return _DEFAULT_RL_DATA
    cand = _ROOT_MAA / "data"
    if cand.is_dir():
        return cand
    return _DEFAULT_RL_DATA


def operator_identity(row: dict[str, Any]) -> dict[str, Any]:
    """Keep protocol identity separate from the name used for OCR and touch verification."""
    if row.get("is_summon") or not ("is_stand_in" in row or "char_type" in row):
        return {}
    marked = row.get("is_stand_in") is True
    if "char_type" in row:
        marked = type(row["char_type"]) is int and row["char_type"] == 1
    canonical = row.get("canonical_name") if marked else row.get("name")
    return {"is_stand_in": marked, "canonical_name": canonical.strip() if isinstance(canonical, str) else ""}


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


class StrongholdCatalogMapper:
    """加载卫戍协议官方目录，提供干员/装备/策略/地图/盟约的 ID 与中文名双向归一化映射。"""

    def __init__(self, data_dir: Path | None = None, alphaark_data_dir: Path | None = None):
        self.data_dir = _resolve_rl_data_dir(data_dir)
        from .model_catalog import shared_data
        self.aa_data_dir = (Path(alphaark_data_dir) if alphaark_data_dir is not None
                            else shared_data(_ROOT_MAA / "models", "chess.json", "items.json"))
        self.operator_names: set[str] = set()
        self.equipment_names: set[str] = set()
        self.strategy_ids: set[str] = set()
        self.map_ids: set[str] = set()
        self.covenant_names: set[str] = set()

        self.op_id_to_info: dict[str, tuple[str, bool | None]] = {}
        self.op_name_to_ids: dict[str, list[str]] = {}
        self.eq_id_to_info: dict[str, tuple[str, bool | None]] = {}
        self.eq_name_to_ids: dict[str, list[str]] = {}
        self.strategy_alias_to_id: dict[str, str] = {}
        self.strategy_id_to_name: dict[str, str] = {}
        self.map_alias_to_id: dict[str, str] = {}
        self.covenant_alias_to_name: dict[str, str] = dict(_BUILTIN_BOND_ALIASES)

        self._load_all()

    def _load_json(self, path: Path) -> Any:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _register_op(self, raw_id: str, name: str, elite: bool | None = None) -> None:
        rid = str(raw_id or "").strip()
        nm = str(name or "").strip()
        if not rid or not nm:
            return
        self.op_id_to_info[rid] = (nm, elite)
        self.op_id_to_info[rid.lower()] = (nm, elite)
        self.op_name_to_ids.setdefault(nm, [])
        if rid not in self.op_name_to_ids[nm]:
            self.op_name_to_ids[nm].append(rid)

    def _register_eq(self, raw_id: str, name: str, elite: bool | None = None) -> None:
        rid = str(raw_id or "").strip()
        nm = str(name or "").strip()
        if not rid or not nm:
            return
        self.eq_id_to_info[rid] = (nm, elite)
        self.eq_id_to_info[rid.lower()] = (nm, elite)
        self.eq_name_to_ids.setdefault(nm, [])
        if rid not in self.eq_name_to_ids[nm]:
            self.eq_name_to_ids[nm].append(rid)

    def _load_all(self) -> None:
        # 1. 基础权威目录（stronghold_rl_ai/data）
        ops_data = self._load_json(self.data_dir / "operators.json")
        if isinstance(ops_data, dict):
            for entry in ops_data.get("operators") or ():
                if not isinstance(entry, dict):
                    continue
                nm = str(entry.get("name") or "").strip()
                if nm:
                    self.operator_names.add(nm)
                    self._register_op(nm, nm, None)
                    for key_field in ("id", "charId", "chessId"):
                        if entry.get(key_field):
                            self._register_op(str(entry[key_field]), nm, None)

        eq_data = self._load_json(self.data_dir / "equipment.json")
        if isinstance(eq_data, dict):
            for entry in eq_data.get("equipment") or ():
                if not isinstance(entry, dict):
                    continue
                nm = str(entry.get("name") or "").strip()
                if nm:
                    self.equipment_names.add(nm)
                    self._register_eq(nm, nm, None)
                    for key_field in ("id", "itemId", "trapId"):
                        if entry.get(key_field):
                            self._register_eq(str(entry[key_field]), nm, None)

        strat_data = self._load_json(self.data_dir / "strategies.json")
        if isinstance(strat_data, dict):
            for entry in strat_data.get("strategies") or ():
                if not isinstance(entry, dict):
                    continue
                sid = str(entry.get("id") or "").strip()
                nm = str(entry.get("name") or "").strip()
                init = str(entry.get("initiator") or "").strip()
                if sid:
                    self.strategy_ids.add(sid)
                    self.strategy_alias_to_id[sid] = sid
                    self.strategy_alias_to_id[sid.lower()] = sid
                    if nm:
                        self.strategy_id_to_name[sid] = nm
                        self.strategy_alias_to_id[nm] = sid
                        self.strategy_alias_to_id[nm.lower()] = sid
                    if init:
                        self.strategy_alias_to_id[init] = sid
                        self.strategy_alias_to_id[init.lower()] = sid

        maps_data = self._load_json(self.data_dir / "garrison_maps.json")
        if isinstance(maps_data, dict):
            for m in maps_data.get("maps") or ():
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "").strip()
                nm = str(m.get("name") or "").strip()
                if mid:
                    self.map_ids.add(mid)
                    self.map_alias_to_id[mid] = mid
                    self.map_alias_to_id[mid.lower()] = mid
                    self.map_alias_to_id[f"act3autochess_{mid}"] = mid
                    self.map_alias_to_id[f"act3autochess_{mid}".lower()] = mid
                    if nm:
                        self.map_alias_to_id[nm] = mid
                        self.map_alias_to_id[nm.lower()] = mid

        cov_data = self._load_json(self.data_dir / "covenants.json")
        if isinstance(cov_data, dict):
            raw_covs = cov_data.get("covenants")
            if isinstance(raw_covs, dict):
                for cname in raw_covs.keys():
                    cn = str(cname).strip()
                    if cn:
                        self.covenant_names.add(cn)
                        self.covenant_alias_to_name[cn] = cn
            elif isinstance(raw_covs, list):
                for item in raw_covs:
                    if isinstance(item, dict) and item.get("name"):
                        cn = str(item["name"]).strip()
                        self.covenant_names.add(cn)
                        self.covenant_alias_to_name[cn] = cn
                        if item.get("id"):
                            self.covenant_alias_to_name[str(item["id"]).strip()] = cn

        # 2. 内置官方 charId 补充（含跨赛季干员）
        for cid, cname in _BUILTIN_OPERATOR_ALIASES.items():
            self.operator_names.add(cname)
            self._register_op(cid, cname, None)
        for bid, bname in _BUILTIN_BOND_ALIASES.items():
            self.covenant_names.add(bname)
            self.covenant_alias_to_name[bid] = bname
            self.covenant_alias_to_name[bid.lower()] = bname

        # 3. 可选 AlphaArk 官方解包映射表（存在时自动补全 312 棋子 / 116 装备 / 盟约 / 关卡）
        chess_data = self._load_json(self.aa_data_dir / "chess.json")
        if isinstance(chess_data, dict):
            for cid, row in chess_data.items():
                if not isinstance(row, dict):
                    continue
                nm = str(row.get("name") or "").strip()
                if not nm:
                    continue
                is_golden = bool(row.get("isGolden")) if "isGolden" in row else None
                self.operator_names.add(nm)
                self._register_op(str(cid), nm, is_golden)
                if row.get("chessId"):
                    self._register_op(str(row["chessId"]), nm, is_golden)
                if row.get("charId"):
                    self._register_op(str(row["charId"]), nm, None)
                for gid in row.get("garrisonIds") or ():
                    self._register_op(str(gid), nm, is_golden)

        items_data = self._load_json(self.aa_data_dir / "items.json")
        if isinstance(items_data, dict):
            for iid, row in items_data.items():
                if not isinstance(row, dict):
                    continue
                nm = str(row.get("name") or "").strip()
                if not nm:
                    continue
                is_golden = bool(row.get("isGolden")) if "isGolden" in row else None
                self.equipment_names.add(nm)
                self._register_eq(str(iid), nm, is_golden)
                for kfield in ("id", "trapId", "effectId", "iconId"):
                    if row.get(kfield):
                        self._register_eq(str(row[kfield]), nm, is_golden)

        bands_data = self._load_json(self.aa_data_dir / "bands.json")
        if isinstance(bands_data, dict):
            for bid, row in bands_data.items():
                sid = str(bid or "").strip()
                if not sid:
                    continue
                self.strategy_ids.add(sid)
                self.strategy_alias_to_id[sid] = sid
                self.strategy_alias_to_id[sid.lower()] = sid
                if isinstance(row, dict) and row.get("name"):
                    nm = str(row["name"]).strip()
                    self.strategy_id_to_name.setdefault(sid, nm)
                    self.strategy_alias_to_id[nm] = sid
                    self.strategy_alias_to_id[nm.lower()] = sid

        bonds_data = self._load_json(self.aa_data_dir / "bonds.json")
        if isinstance(bonds_data, dict):
            for bid, row in bonds_data.items():
                if isinstance(row, dict) and row.get("name"):
                    bn = str(row["name"]).strip()
                    self.covenant_names.add(bn)
                    self.covenant_alias_to_name[str(bid)] = bn
                    self.covenant_alias_to_name[str(bid).lower()] = bn

        stages_data = self._load_json(self.aa_data_dir / "stages.json")
        if isinstance(stages_data, dict):
            for st_id, row in stages_data.items():
                raw_st = str(st_id or "").strip()
                short_mid = _RE_ACT_AUTOCHESS_PREFIX.sub("", raw_st)
                if short_mid in self.map_ids or short_mid.startswith("m"):
                    self.map_ids.add(short_mid)
                    self.map_alias_to_id[raw_st] = short_mid
                    self.map_alias_to_id[raw_st.lower()] = short_mid
                    self.map_alias_to_id[short_mid] = short_mid
                    if isinstance(row, dict) and row.get("name"):
                        self.map_alias_to_id[str(row["name"]).strip()] = short_mid

    def normalize_operator(self, raw: Any) -> tuple[str, bool | None]:
        txt = str(raw or "").strip()
        if not txt:
            return "", None
        if txt in self.op_id_to_info:
            return self.op_id_to_info[txt]
        low = txt.lower()
        if low in self.op_id_to_info:
            return self.op_id_to_info[low]
        if txt in self.operator_names:
            return txt, None
        return txt, None

    def normalize_equipment(self, raw: Any) -> tuple[str, bool | None]:
        txt = str(raw or "").strip()
        if not txt:
            return "", None
        if txt in self.eq_id_to_info:
            return self.eq_id_to_info[txt]
        low = txt.lower()
        if low in self.eq_id_to_info:
            return self.eq_id_to_info[low]
        if txt in self.equipment_names:
            return txt, None
        return txt, None

    def normalize_strategy(self, raw: Any) -> str:
        txt = str(raw or "").strip()
        if not txt:
            return ""
        return self.strategy_alias_to_id.get(txt) or self.strategy_alias_to_id.get(txt.lower()) or txt

    def normalize_map(self, raw: Any) -> str:
        txt = str(raw or "").strip()
        if not txt:
            return ""
        if txt in self.map_alias_to_id:
            return self.map_alias_to_id[txt]
        low = txt.lower()
        if low in self.map_alias_to_id:
            return self.map_alias_to_id[low]
        stripped = _RE_ACT_AUTOCHESS_PREFIX.sub("", txt)
        if stripped != txt:
            cand = stripped.lower()
            return self.map_alias_to_id.get(stripped) or self.map_alias_to_id.get(cand, stripped)
        return txt

    def normalize_covenant(self, raw: Any) -> str:
        txt = str(raw or "").strip()
        if not txt:
            return ""
        return self.covenant_alias_to_name.get(txt) or self.covenant_alias_to_name.get(txt.lower()) or txt

    @staticmethod
    def normalize_facing(raw: Any) -> str:
        txt = str(raw or "").strip().lower()
        return _FACING_MAP.get(txt, "right")

    def _norm_equip_entry(self, item: Any) -> dict[str, Any] | None:
        if isinstance(item, dict):
            raw_id = item.get("itemId") or item.get("chessId") or item.get("id") or item.get("name") or ""
            nm, elite_hint = self.normalize_equipment(raw_id)
            if not nm and item.get("name"):
                nm, elite_hint = self.normalize_equipment(item.get("name"))
            if not nm:
                return None
            elite = bool(item["elite"]) if "elite" in item and item["elite"] is not None else (
                bool(item["isGolden"]) if "isGolden" in item and item["isGolden"] is not None else bool(elite_hint)
            )
            return {"name": nm, "elite": elite}
        nm, elite_hint = self.normalize_equipment(item)
        if not nm:
            return None
        return {"name": nm, "elite": bool(elite_hint)}

    def _norm_shop_card(self, card: dict[str, Any], default_slot: int) -> dict[str, Any] | None:
        slot = _safe_int(card.get("slot", card.get("pos", default_slot)))
        if slot is None:
            return None
        bought = bool(card.get("bought", card.get("sold", False)))
        raw_kind = str(card.get("kind", card.get("type", "")) or "").strip().lower()
        raw_id = (
            card.get("name")
            or card.get("charId")
            or card.get("chessId")
            or card.get("itemId")
            or card.get("cardId")
            or card.get("id")
            or ""
        )
        raw_str = str(raw_id or "").strip()
        if raw_kind in ("equipment", "equip", "item"):
            kind = "equipment"
            nm, elite_hint = self.normalize_equipment(raw_str)
        elif raw_kind in ("operator", "op", "char", "chess"):
            kind = "operator"
            nm, elite_hint = self.normalize_operator(raw_str)
        else:
            op_nm, op_el = self.normalize_operator(raw_str)
            eq_nm, eq_el = self.normalize_equipment(raw_str)
            if raw_str in self.eq_id_to_info or raw_str.lower() in self.eq_id_to_info or eq_nm in self.equipment_names:
                kind, nm, elite_hint = "equipment", eq_nm, eq_el
            else:
                kind, nm, elite_hint = "operator", op_nm, op_el
        if not nm:
            bought = True
        price = _safe_int(card.get("price", card.get("cost")))
        out = {
            "slot": slot,
            "name": nm,
            "kind": kind,
            "bought": bought,
            "price": price,
            "confidence": 1.0,
            "uncertain": False,
            "inspect_status": "confirmed" if not bought else "none",
        }
        if kind == "operator" and not bought:
            out.update(operator_identity(card))
        if "elite" in card and card["elite"] is not None:
            out["elite"] = bool(card["elite"])
        elif elite_hint is not None:
            out["elite"] = bool(elite_hint)
        return out

    def normalize_payload(self, kind: str, raw_payload: dict[str, Any]) -> dict[str, Any]:
        p = dict(raw_payload or {})
        out: dict[str, Any] = dict(p)

        if "map_id" in p or "map" in p or "stageId" in p:
            raw_m = p.get("map_id") or p.get("map") or p.get("stageId")
            out["map_id"] = self.normalize_map(raw_m)
        if "strategy_id" in p or "band" in p or "strategy" in p or "bandId" in p:
            raw_s = p.get("strategy_id") or p.get("band") or p.get("strategy") or p.get("bandId")
            out["strategy_id"] = self.normalize_strategy(raw_s)
        if isinstance(p.get("banned_core"), (list, tuple, set)):
            out["banned_core"] = [self.normalize_covenant(x) for x in p["banned_core"] if str(x).strip()]
        if isinstance(p.get("banned_add"), (list, tuple, set)):
            out["banned_add"] = [self.normalize_covenant(x) for x in p["banned_add"] if str(x).strip()]
        if isinstance(p.get("covenant_layers"), dict) or isinstance(p.get("layers"), dict):
            raw_layers = p.get("covenant_layers") if isinstance(p.get("covenant_layers"), dict) else p.get("layers")
            norm_layers: dict[str, int] = {}
            for k, v in raw_layers.items():
                if not str(k).strip():
                    continue
                iv = _safe_int(v)
                if iv is not None:
                    norm_layers[self.normalize_covenant(k)] = iv
            out["covenant_layers"] = norm_layers

        # 商店卡归一化
        raw_shop = p.get("shop_cards") if p.get("shop_cards") is not None else p.get("shop")
        if isinstance(raw_shop, list):
            norm_shop: list[dict[str, Any]] = []
            for idx, c in enumerate(raw_shop):
                if isinstance(c, dict):
                    nc = self._norm_shop_card(c, idx)
                    if nc is not None:
                        norm_shop.append(nc)
            out["shop_cards"] = norm_shop
        elif isinstance(raw_shop, dict):
            cards_list: list[dict[str, Any]] = []
            for sk, cv in raw_shop.items():
                if isinstance(cv, dict):
                    sk_int = _safe_int(sk)
                    if sk_int is None:
                        continue
                    cc = dict(cv)
                    cc.setdefault("slot", sk_int)
                    nc = self._norm_shop_card(cc, sk_int)
                    if nc is not None:
                        cards_list.append(nc)
            out["shop_cards"] = cards_list

        # 棋盘单位归一化
        raw_board = p.get("units") if "units" in p else p.get("board")
        if isinstance(raw_board, list):
            norm_board: list[dict[str, Any]] = []
            for u in raw_board:
                if not isinstance(u, dict):
                    continue
                raw_id = u.get("name") or u.get("charId") or u.get("chessId") or u.get("id") or ""
                nm, elite_hint = self.normalize_operator(raw_id)
                if "col" in u and "row" in u:
                    col = _safe_int(u.get("col"))
                    row = _safe_int(u.get("row"))
                elif isinstance(u.get("cell"), (list, tuple)) and len(u["cell"]) >= 2:
                    col = _safe_int(u["cell"][0])
                    row = _safe_int(u["cell"][1])
                else:
                    continue
                if col is None or row is None:
                    continue
                elite = bool(u["elite"]) if "elite" in u and u["elite"] is not None else (
                    bool(u["isGolden"]) if "isGolden" in u and u["isGolden"] is not None else bool(elite_hint)
                )
                facing = self.normalize_facing(u.get("facing", u.get("dir", "right")))
                eq_items = []
                for eq in (u.get("equip_items") or u.get("equips") or u.get("items") or ()):
                    ne = self._norm_equip_entry(eq)
                    if ne is not None:
                        eq_items.append(ne)
                norm_board.append(
                    {
                        "col": col,
                        "row": row,
                        "name": nm,
                        "elite": elite,
                        "facing": facing,
                        "equips": [x["name"] for x in eq_items],
                        "equip_items": eq_items,
                        "is_summon": bool(u.get("is_summon", False)),
                    }
                )
                norm_board[-1].update(operator_identity(u))
                entity_id = u.get("entity_id")
                if nm and not norm_board[-1]["is_summon"] and type(entity_id) is int and entity_id > 0:
                    norm_board[-1]["entity_id"] = entity_id
            out["units"] = norm_board

        # 召唤物兼容字段：若解码器单独输出 summons 列表，同步合并为 is_summon=True 的 board 单元
        raw_summons = p.get("summons")
        if isinstance(raw_summons, list):
            merged_units = list(out.get("units") or ())
            existing_cells = {
                (int(u["col"]), int(u["row"]))
                for u in merged_units
                if isinstance(u, dict) and u.get("col") is not None and u.get("row") is not None
            }
            norm_summons: list[dict[str, Any]] = []
            for su in raw_summons:
                if not isinstance(su, dict):
                    continue
                col = _safe_int(su.get("col"))
                row = _safe_int(su.get("row"))
                if (col is None or row is None) and isinstance(su.get("cell"), (list, tuple)) and len(su["cell"]) >= 2:
                    col = _safe_int(su["cell"][0])
                    row = _safe_int(su["cell"][1])
                if col is None or row is None:
                    continue
                raw_id = su.get("name") or su.get("charId") or su.get("chessId") or su.get("id") or "召唤物"
                nm, _ = self.normalize_operator(raw_id)
                entry = {
                    "col": col,
                    "row": row,
                    "name": nm or "召唤物",
                    "elite": False,
                    "facing": self.normalize_facing(su.get("facing", su.get("dir", "right"))),
                    "equips": [],
                    "equip_items": [],
                    "is_summon": True,
                }
                norm_summons.append(entry)
                if (col, row) not in existing_cells:
                    merged_units.append(entry)
                    existing_cells.add((col, row))
            out["summons"] = norm_summons
            if merged_units or "units" in out:
                out["units"] = merged_units

        # 整备区单位归一化
        raw_bench = p.get("slots") if kind == "bench_sync" and "slots" in p else p.get("bench")
        if isinstance(raw_bench, list):
            norm_bench: list[dict[str, Any]] = []
            for idx, b in enumerate(raw_bench):
                if not isinstance(b, dict):
                    continue
                slot = _safe_int(b.get("slot", idx))
                if slot is None:
                    continue
                raw_id = b.get("name") or b.get("charId") or b.get("chessId") or b.get("id") or ""
                nm, elite_hint = self.normalize_operator(raw_id)
                occupied = bool(b.get("occupied", bool(nm)))
                elite = bool(b["elite"]) if "elite" in b and b["elite"] is not None else (
                    bool(b["isGolden"]) if "isGolden" in b and b["isGolden"] is not None else bool(elite_hint)
                )
                eq_items = []
                for eq in (b.get("equip_items") or b.get("equips") or b.get("items") or ()):
                    ne = self._norm_equip_entry(eq)
                    if ne is not None:
                        eq_items.append(ne)
                norm_bench.append(
                    {
                        "slot": slot,
                        "occupied": occupied and bool(nm),
                        "name": nm if occupied else "",
                        "elite": elite if occupied else False,
                        "equips": [x["name"] for x in eq_items],
                        "equip_items": eq_items,
                        "is_summon": bool(b.get("is_summon", False)),
                    }
                )
                if occupied and nm:
                    norm_bench[-1].update(operator_identity(b))
                # An on-sell reward can immediately fill the vacated slot. Only
                # the protocol instance ID distinguishes it from the old unit.
                entity_id = b.get("entity_id")
                if occupied and nm and type(entity_id) is int and entity_id > 0:
                    norm_bench[-1]["entity_id"] = entity_id
            out["bench"] = norm_bench

        # 装备区归一化
        raw_equips = p.get("slots") if kind == "equip_sync" and "slots" in p else (p.get("equip_bag") or p.get("bag") or p.get("equip_slots"))
        if isinstance(raw_equips, list):
            norm_eq: list[dict[str, Any]] = []
            for idx, e in enumerate(raw_equips):
                if not isinstance(e, dict):
                    continue
                slot = _safe_int(e.get("slot", idx))
                if slot is None:
                    continue
                raw_id = e.get("name") or e.get("itemId") or e.get("chessId") or e.get("id") or ""
                nm, elite_hint = self.normalize_equipment(raw_id)
                occupied = bool(e.get("occupied", bool(nm)))
                elite = bool(e["elite"]) if "elite" in e and e["elite"] is not None else (
                    bool(e["isGolden"]) if "isGolden" in e and e["isGolden"] is not None else bool(elite_hint)
                )
                norm_eq.append(
                    {
                        "slot": slot,
                        "occupied": occupied and bool(nm),
                        "name": nm if occupied else "",
                        "kind": "equipment",
                        "elite": elite if occupied else False,
                        "equip_role": str(e.get("equip_role", e.get("role", "any")) or "any"),
                    }
                )
                entity_id = e.get("entity_id")
                if occupied and nm and type(entity_id) is int and entity_id > 0:
                    norm_eq[-1]["entity_id"] = entity_id
            out["equip_bag"] = norm_eq

        return out


# ── 线缆载荷分类器（纯被动边界核查） ──────────────────────────────────────────

def _looks_like_http_plaintext(data: bytes) -> bool:
    head = data.lstrip()[:24]
    for prefix in (
        b"GET ",
        b"POST ",
        b"PUT ",
        b"DELETE ",
        b"HEAD ",
        b"OPTIONS ",
        b"HTTP/1.",
        b"HTTP/2.",
    ):
        if head.startswith(prefix):
            return True
    return False


def _looks_like_ws_plaintext(data: bytes, *, frag_active: bool = False) -> bool:
    if len(data) < 2:
        return False
    b0, b1 = data[0], data[1]
    rsv = b0 & 0x70
    if rsv != 0:
        return False
    opcode = b0 & 0x0F
    if opcode == 0x00:
        if not frag_active:
            return False
    elif opcode not in (0x01, 0x02, 0x08, 0x09, 0x0A):
        return False
    masked = bool(b1 & 0x80)
    plen = b1 & 0x7F
    idx = 2
    if plen == 126:
        if len(data) < idx + 2:
            return opcode in (0x01, 0x02) or frag_active
        plen = struct.unpack("!H", data[idx : idx + 2])[0]
        idx += 2
    elif plen == 127:
        if len(data) < idx + 8:
            return opcode in (0x01, 0x02) or frag_active
        plen = struct.unpack("!Q", data[idx : idx + 8])[0]
        idx += 8
    mask_key = b""
    if masked:
        if len(data) < idx + 4:
            return opcode in (0x01, 0x02) or frag_active
        mask_key = data[idx : idx + 4]
        idx += 4
    if plen <= 0:
        return opcode in (0x08, 0x09, 0x0A) or frag_active
    if len(data) < idx + plen:
        # 跨 TCP 分片的半包 WebSocket 帧：等待后续分片而非误判为未知二进制
        return opcode in (0x01, 0x02) or frag_active
    body = data[idx : idx + plen]
    if masked:
        body = bytes(body[i] ^ mask_key[i % 4] for i in range(len(body)))
    if frag_active and opcode == 0x00:
        return True
    try:
        txt = body.decode("utf-8").strip()
    except UnicodeDecodeError:
        return not bool(b0 & 0x80) and opcode in (0x01, 0x02)
    return txt.startswith("{") or txt.startswith("[")


def classify_wire_payload(data: bytes) -> str:
    """
    识别线缆字节流分类：
      - TLS Record Header (0x14..0x17 + 0x03 0x00..0x04) -> "tls_encrypted"
      - JSON / HTTP / WebSocket 明文帧 -> "plaintext_json" / "plaintext_http" / "plaintext_ws"
      - 不可解析高熵二进制 -> "unsupported_binary"
    """
    if not data:
        return "unsupported_binary"
    if len(data) >= 5 and data[0] in (0x14, 0x15, 0x16, 0x17) and data[1] == 0x03 and 0x00 <= data[2] <= 0x04:
        return "tls_encrypted"
    if _looks_like_http_plaintext(data):
        return "plaintext_http"
    if _looks_like_ws_plaintext(data):
        return "plaintext_ws"
    stripped = data.lstrip()
    if stripped.startswith(b"{") or stripped.startswith(b"["):
        try:
            text = stripped.decode("utf-8")
            # 校验首条 JSON 片段可解析或合法前缀
            first_line = text.splitlines()[0].strip()
            json.loads(first_line if first_line.endswith(("}", "]")) else text)
            return "plaintext_json"
        except Exception:
            pass
    # 尝试 UTF-8 多行 JSON
    try:
        text = data.decode("utf-8")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines and all(ln.startswith(("{", "[")) for ln in lines[:2]):
            json.loads(lines[0])
            return "plaintext_json"
    except Exception:
        pass
    return "unsupported_binary"


def _parse_raw_message_to_dicts(raw_obj: Any) -> list[dict[str, Any]]:
    if isinstance(raw_obj, dict):
        if isinstance(raw_obj.get("events"), list):
            return [e for e in raw_obj["events"] if isinstance(e, dict)]
        return [raw_obj]
    if isinstance(raw_obj, list):
        return [e for e in raw_obj if isinstance(e, dict)]
    return []


def _coerce_event_envelope(item: dict[str, Any]) -> tuple[str, dict[str, Any], float | None]:
    ts = float(item["ts"]) if item.get("ts") is not None else None
    if isinstance(item.get("kind"), str) and isinstance(item.get("payload"), dict):
        return str(item["kind"]).strip(), dict(item["payload"]), ts
    if isinstance(item.get("type"), str) and isinstance(item.get("data"), dict):
        return str(item["type"]).strip(), dict(item["data"]), ts
    if isinstance(item.get("event"), str) and isinstance(item.get("payload"), dict):
        return str(item["event"]).strip(), dict(item["payload"]), ts
    kind = str(item.get("kind") or item.get("type") or "").strip()
    if not kind:
        if "ack_seq" in item or "action_ack" in item or "acked_action" in item:
            kind = "action_ack"
        elif "shop_cards" in item or "shop" in item:
            kind = "shop_sync"
        elif "units" in item or "board" in item:
            kind = "board_sync"
        elif "bench" in item:
            kind = "bench_sync"
        elif "equip_bag" in item or "bag" in item:
            kind = "equip_sync"
        elif "banned_core" in item or "banned_add" in item:
            kind = "ban_sync"
        elif "strategy_id" in item and len(item) <= 4:
            kind = "strategy_pick"
        else:
            kind = "round_sync"
    payload = {k: v for k, v in item.items() if k not in ("kind", "type", "seq", "ts")}
    return kind, payload, ts


# ── 应用层 HTTP / WebSocket / JSON 拆包器 ─────────────────────────────────────

def _extract_ws_frames(
    buf: bytearray,
    *,
    ws_state: dict[str, Any] | None = None,
) -> tuple[list[bytes], bool, bool]:
    """
    尝试从缓冲区提取完整 WebSocket 帧（支持 RFC 6455 FIN=0 / opcode=0x00 分片重组与半包等待）。
    返回 (complete_payloads, saw_non_ws, need_more_bytes)。
    """
    frames: list[bytes] = []
    if ws_state is None:
        ws_state = {"frag_buf": bytearray(), "frag_active": False}
    frag_buf: bytearray = ws_state.setdefault("frag_buf", bytearray())
    need_more = False

    while len(buf) >= 2:
        b0, b1 = buf[0], buf[1]
        if (b0 & 0x70) != 0:
            return frames, True, False
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        if opcode not in (0x00, 0x01, 0x02, 0x08, 0x09, 0x0A):
            return frames, True, False
        masked = bool(b1 & 0x80)
        plen = b1 & 0x7F
        idx = 2
        if plen == 126:
            if len(buf) < idx + 2:
                need_more = True
                break
            plen = struct.unpack("!H", buf[idx : idx + 2])[0]
            idx += 2
        elif plen == 127:
            if len(buf) < idx + 8:
                need_more = True
                break
            plen = struct.unpack("!Q", buf[idx : idx + 8])[0]
            idx += 8
        mask_key = b""
        if masked:
            if len(buf) < idx + 4:
                need_more = True
                break
            mask_key = bytes(buf[idx : idx + 4])
            idx += 4
        if len(buf) < idx + plen:
            need_more = True
            break
        raw_body = bytes(buf[idx : idx + plen])
        del buf[: idx + plen]
        if masked:
            raw_body = bytes(raw_body[i] ^ mask_key[i % 4] for i in range(len(raw_body)))

        if opcode in (0x08, 0x09, 0x0A):
            continue
        if opcode in (0x01, 0x02):
            if fin:
                frag_buf.clear()
                ws_state["frag_active"] = False
                if raw_body:
                    frames.append(raw_body)
            else:
                frag_buf.clear()
                frag_buf.extend(raw_body)
                ws_state["frag_active"] = True
        elif opcode == 0x00:
            frag_buf.extend(raw_body)
            if fin:
                full = bytes(frag_buf)
                frag_buf.clear()
                ws_state["frag_active"] = False
                if full:
                    frames.append(full)
    if 0 < len(buf) < 2:
        need_more = True
    return frames, False, need_more


def _extract_http_messages(buf: bytearray) -> tuple[list[bytes], bool]:
    """从流缓冲提取完整 HTTP/1.x 请求/响应体（支持 Content-Length 与 chunked，拦截负块长度）。返回 (bodies, malformed)。"""
    bodies: list[bytes] = []
    while True:
        sep = buf.find(b"\r\n\r\n")
        sep_len = 4
        if sep < 0:
            sep = buf.find(b"\n\n")
            sep_len = 2
        if sep < 0:
            break
        header_bytes = bytes(buf[:sep])
        try:
            header_text = header_bytes.decode("latin-1")
        except Exception:
            break
        lines = header_text.splitlines()
        if not lines or not _looks_like_http_plaintext(header_bytes):
            break
        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        body_start = sep + sep_len
        if "transfer-encoding" in headers and "chunked" in headers["transfer-encoding"].lower():
            pos = body_start
            chunks: list[bytes] = []
            complete = False
            malformed = False
            while pos < len(buf):
                nl = buf.find(b"\r\n", pos)
                if nl < 0:
                    break
                size_hex = bytes(buf[pos:nl]).split(b";", 1)[0].strip()
                try:
                    csize = int(size_hex, 16)
                except ValueError:
                    malformed = True
                    break
                if csize < 0:
                    malformed = True
                    break
                pos = nl + 2
                if csize == 0:
                    if len(buf) >= pos + 2:
                        pos += 2
                    complete = True
                    break
                if len(buf) < pos + csize + 2:
                    break
                chunks.append(bytes(buf[pos : pos + csize]))
                pos += csize + 2
            if malformed:
                return bodies, True
            if not complete:
                break
            del buf[:pos]
            bodies.append(b"".join(chunks))
            continue

        clen = 0
        if "content-length" in headers:
            try:
                clen = int(headers["content-length"])
            except ValueError:
                return bodies, True
            if clen < 0:
                return bodies, True
        if len(buf) < body_start + clen:
            break
        body = bytes(buf[body_start : body_start + clen])
        del buf[: body_start + clen]
        if body:
            bodies.append(body)
    return bodies, False


def extract_plaintext_messages(
    buf: bytearray,
    *,
    ws_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """
    从字节流缓冲中增量解析 JSON / HTTP / WebSocket 明文事件字典列表。
    返回 (dicts, error_classification)；若遇到 TLS 或不可解析二进制，返回 ([], "tls_encrypted"|"unsupported_binary")。
    """
    if not buf:
        return [], None
    if ws_state is None:
        ws_state = {"frag_buf": bytearray(), "frag_active": False}
    out: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()

    while buf:
        probe = bytes(buf[: min(len(buf), 2048)])
        if len(probe) >= 5 and probe[0] in (0x14, 0x15, 0x16, 0x17) and probe[1] == 0x03 and 0x00 <= probe[2] <= 0x04:
            return out, "tls_encrypted"

        # 1. HTTP 报文拆包（若剥离完 HTTP 头/Upgrade 后仍有剩余 WS/JSON 字节，继续循环解析）
        if _looks_like_http_plaintext(probe):
            before_len = len(buf)
            bodies, malformed = _extract_http_messages(buf)
            if malformed:
                return out, "unsupported_binary"
            for body in bodies:
                if classify_wire_payload(body) == "tls_encrypted":
                    return out, "tls_encrypted"
                try:
                    parsed = json.loads(body.decode("utf-8"))
                    out.extend(_parse_raw_message_to_dicts(parsed))
                except Exception:
                    return out, "unsupported_binary"
            if len(buf) == before_len:
                # HTTP 头或正文尚未接收完整，等待后续字节
                break
            continue

        # 2. WebSocket 帧拆包（支持分片与跨 TCP 半包等待）
        frag_active = bool(ws_state.get("frag_active", False))
        if _looks_like_ws_plaintext(probe, frag_active=frag_active):
            ws_frames, saw_non_ws, need_more = _extract_ws_frames(buf, ws_state=ws_state)
            for body in ws_frames:
                try:
                    parsed = json.loads(body.decode("utf-8"))
                    out.extend(_parse_raw_message_to_dicts(parsed))
                except Exception:
                    return out, "unsupported_binary"
            if saw_non_ws:
                return out, "unsupported_binary"
            if need_more or not buf:
                break
            continue

        # 3. 裸 JSON / NDJSON 增量解析（支持粘包与半包保留）
        idx = 0
        while idx < len(buf) and buf[idx] in (0x20, 0x09, 0x0A, 0x0D):
            idx += 1
        if idx > 0:
            del buf[:idx]
        if not buf:
            break
        first_byte = buf[0]
        if first_byte not in (ord("{"), ord("[")):
            if len(buf) >= 5 and buf[0] in (0x14, 0x15, 0x16, 0x17) and buf[1] == 0x03 and 0x00 <= buf[2] <= 0x04:
                return out, "tls_encrypted"
            return out, "unsupported_binary"
        try:
            text = bytes(buf).decode("utf-8")
        except UnicodeDecodeError as ude:
            if ude.end >= len(buf) and (len(buf) - ude.start) < 4:
                break
            return out, "unsupported_binary"
        try:
            obj, end_char_idx = decoder.raw_decode(text)
        except json.JSONDecodeError:
            break
        consumed_bytes = len(text[:end_char_idx].encode("utf-8"))
        del buf[:consumed_bytes]
        out.extend(_parse_raw_message_to_dicts(obj))
    return out, None


# ── 纯 Python PCAP / PCAPNG 解析与 TCP 流重组 ─────────────────────────────────

class TcpStreamReassembler:
    """按 4 元组流方向进行 TCP 序列号排序与分段重组，同时支持直传 UDP 报文。"""

    def __init__(self) -> None:
        self._streams: dict[tuple[Any, ...], dict[str, Any]] = {}

    def seed_flow(self, flow_key: tuple[Any, ...], initial_seq: int) -> None:
        if flow_key not in self._streams:
            self._streams[flow_key] = {"next_seq": int(initial_seq), "pending": {}, "isn_confirmed": True}

    def feed_tcp(self, flow_key: tuple[Any, ...], seq: int, payload: bytes, *, flags: int = 0) -> bytes:
        syn = bool(flags & 0x02)
        if syn:
            next_s = (int(seq) + 1 + len(payload)) & 0xFFFFFFFF
            st = self._streams.get(flow_key)
            if st is None:
                self._streams[flow_key] = {"next_seq": next_s, "pending": {}, "isn_confirmed": True}
            else:
                st["next_seq"] = next_s
                st["isn_confirmed"] = True
            return payload

        if not payload:
            return b""
        st = self._streams.get(flow_key)
        if st is None:
            st = {"next_seq": seq, "pending": {}, "isn_confirmed": False}
            self._streams[flow_key] = st
        next_seq = st["next_seq"]
        pending: dict[int, bytes] = st["pending"]

        # 处理重传或重叠分段
        if seq < next_seq:
            overlap = next_seq - seq
            if overlap >= len(payload):
                return b""
            payload = payload[overlap:]
            seq = next_seq

        if seq in pending:
            if len(payload) > len(pending[seq]):
                pending[seq] = payload
        else:
            pending[seq] = payload

        chunks: list[bytes] = []
        while True:
            ready_seqs = [s for s in pending if s <= next_seq]
            if not ready_seqs:
                break
            s_cur = min(ready_seqs)
            seg = pending.pop(s_cur)
            if s_cur < next_seq:
                cut = next_seq - s_cur
                if cut >= len(seg):
                    continue
                seg = seg[cut:]
            chunks.append(seg)
            next_seq += len(seg)
        st["next_seq"] = next_seq
        return b"".join(chunks)

    def flush_all(self) -> list[tuple[tuple[Any, ...], bytes]]:
        """若流尾部仍有乱序缓存段（无缺失包测试或末尾截断），按 seq 顺序去重裁剪后拼接输出。"""
        out: list[tuple[tuple[Any, ...], bytes]] = []
        for fk, st in self._streams.items():
            pending: dict[int, bytes] = st["pending"]
            if not pending:
                continue
            parts: list[bytes] = []
            cur_end: int | None = None
            for s in sorted(pending):
                seg = pending[s]
                if cur_end is None:
                    parts.append(seg)
                    cur_end = s + len(seg)
                else:
                    if s < cur_end:
                        cut = cur_end - s
                        if cut >= len(seg):
                            continue
                        seg = seg[cut:]
                    parts.append(seg)
                    cur_end += len(seg)
            pending.clear()
            if parts:
                out.append((fk, b"".join(parts)))
        return out


def _extract_ip_and_transport(
    frame: bytes, linktype: int
) -> tuple[str, tuple[Any, ...], int, int, bytes] | None:
    """
    剥离链路层与网络/传输层头部，返回 (proto_str, flow_key, tcp_seq, tcp_flags, app_payload)。
    支持 LINKTYPE_NULL(0), LINKTYPE_ETHERNET(1), LINKTYPE_RAW(101), LINKTYPE_LOOP(108),
    LINKTYPE_LINUX_SLL(113), LINKTYPE_LINUX_SLL2(276)。
    """
    if not frame:
        return None
    offset = 0
    ip_ver_hint: int | None = None

    if linktype in (LINKTYPE_NULL, LINKTYPE_LOOP):
        if len(frame) < 4:
            return None
        af_le = struct.unpack("<I", frame[:4])[0]
        af_be = struct.unpack(">I", frame[:4])[0]
        if af_le in (2, 24, 28, 30) or af_be in (2, 24, 28, 30):
            ip_ver_hint = 4 if (af_le == 2 or af_be == 2) else 6
        offset = 4
    elif linktype == LINKTYPE_ETHERNET:
        if len(frame) < 14:
            return None
        ethertype = struct.unpack("!H", frame[12:14])[0]
        offset = 14
        while ethertype in (0x8100, 0x88A8) and len(frame) >= offset + 4:
            ethertype = struct.unpack("!H", frame[offset + 2 : offset + 4])[0]
            offset += 4
        if ethertype == 0x0800:
            ip_ver_hint = 4
        elif ethertype == 0x86DD:
            ip_ver_hint = 6
        elif ethertype == 0x8864 and len(frame) >= offset + 8:
            # PPPoE Session (0x8864): 6B PPPoE header + 1B/2B PPP protocol
            if frame[offset] == 0x11 and frame[offset + 1] == 0x00:
                ppp_proto = struct.unpack("!H", frame[offset + 6 : offset + 8])[0]
                if ppp_proto == 0x0021:
                    offset += 8
                    ip_ver_hint = 4
                elif ppp_proto == 0x0057:
                    offset += 8
                    ip_ver_hint = 6
                elif frame[offset + 6] == 0x21:
                    offset += 7
                    ip_ver_hint = 4
                else:
                    return None
            else:
                return None
        else:
            return None
    elif linktype == LINKTYPE_PPP:
        if len(frame) < 2:
            return None
        if len(frame) >= 4 and frame[0] == 0xFF and frame[1] == 0x03:
            offset = 2
        if len(frame) < offset + 2:
            return None
        ppp_p = struct.unpack("!H", frame[offset : offset + 2])[0]
        if ppp_p == 0x0021:
            offset += 2
            ip_ver_hint = 4
        elif ppp_p == 0x0057:
            offset += 2
            ip_ver_hint = 6
        elif frame[offset] == 0x21:
            offset += 1
            ip_ver_hint = 4
        else:
            return None
    elif linktype in (LINKTYPE_RAW, LINKTYPE_RAW_12, LINKTYPE_IPV4):
        offset = 0
    elif linktype == LINKTYPE_LINUX_SLL:
        if len(frame) < 16:
            return None
        proto_be = struct.unpack("!H", frame[14:16])[0]
        offset = 16
        if proto_be == 0x0800:
            ip_ver_hint = 4
        elif proto_be == 0x86DD:
            ip_ver_hint = 6
    elif linktype == LINKTYPE_LINUX_SLL2:
        if len(frame) < 20:
            return None
        proto_be = struct.unpack("!H", frame[0:2])[0]
        offset = 20
        if proto_be == 0x0800:
            ip_ver_hint = 4
        elif proto_be == 0x86DD:
            ip_ver_hint = 6
    else:
        return None

    if offset >= len(frame):
        return None
    ver = frame[offset] >> 4
    if ip_ver_hint is not None and ver != ip_ver_hint:
        # 部分工具会在 LINKTYPE_NULL 中写 AF_INET 但主机字节序混用，只要内层合法 IPv4/IPv6 仍放行
        if ver not in (4, 6):
            return None

    if ver == 4:
        if len(frame) < offset + 20:
            return None
        ihl = (frame[offset] & 0x0F) * 4
        total_len = struct.unpack("!H", frame[offset + 2 : offset + 4])[0]
        proto_num = frame[offset + 9]
        src_ip = socket.inet_ntoa(frame[offset + 12 : offset + 16])
        dst_ip = socket.inet_ntoa(frame[offset + 16 : offset + 20])
        ip_end = min(len(frame), offset + max(ihl, total_len)) if total_len >= ihl else len(frame)
        t_off = offset + ihl
    elif ver == 6:
        if len(frame) < offset + 40:
            return None
        plen = struct.unpack("!H", frame[offset + 4 : offset + 6])[0]
        proto_num = frame[offset + 6]
        src_ip = socket.inet_ntop(socket.AF_INET6, frame[offset + 8 : offset + 24])
        dst_ip = socket.inet_ntop(socket.AF_INET6, frame[offset + 24 : offset + 40])
        t_off = offset + 40
        ip_end = min(len(frame), t_off + plen) if plen > 0 else len(frame)
    else:
        return None

    if t_off >= ip_end:
        return None

    if proto_num == 6:  # TCP
        if ip_end - t_off < 20:
            return None
        sport, dport, seq_num = struct.unpack("!HHI", frame[t_off : t_off + 8])
        data_off = ((frame[t_off + 12] >> 4) & 0x0F) * 4
        tcp_flags = frame[t_off + 13]
        if data_off < 20 or t_off + data_off > ip_end:
            return None
        payload = frame[t_off + data_off : ip_end]
        return "tcp", ("tcp", src_ip, sport, dst_ip, dport), seq_num, tcp_flags, payload

    if proto_num == 17:  # UDP
        if ip_end - t_off < 8:
            return None
        sport, dport, ulen = struct.unpack("!HHH", frame[t_off : t_off + 6])
        uend = min(ip_end, t_off + ulen) if ulen >= 8 else ip_end
        payload = frame[t_off + 8 : uend]
        return "udp", ("udp", src_ip, sport, dst_ip, dport), 0, 0, payload

    return None


def iter_pcap_records(raw: bytes) -> list[tuple[float, int, bytes]]:
    """纯 Python 解析 `.pcap` 与 `.pcapng` 文件，返回 [(ts, linktype, frame_bytes), ...]。"""
    if len(raw) < 24:
        raise ValueError("PCAP 文件过短，无法读取文件头")

    magic_le = struct.unpack("<I", raw[:4])[0]
    magic_be = struct.unpack(">I", raw[:4])[0]

    # 1. 标准 libpcap (.pcap)
    if magic_le in (0xA1B2C3D4, 0xA1B23C4D) or magic_be in (0xA1B2C3D4, 0xA1B23C4D):
        endian = "<" if magic_le in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        is_nano = (magic_le == 0xA1B23C4D) or (magic_be == 0xA1B23C4D)
        _magic, _maj, _min, _tz, _sig, _snap, linktype = struct.unpack(f"{endian}IHHiIII", raw[:24])
        records: list[tuple[float, int, bytes]] = []
        pos = 24
        while pos + 16 <= len(raw):
            ts_sec, ts_sub, incl_len, _orig_len = struct.unpack(f"{endian}IIII", raw[pos : pos + 16])
            pos += 16
            if incl_len == 0 or pos + incl_len > len(raw):
                break
            ts = float(ts_sec) + float(ts_sub) / (1e9 if is_nano else 1e6)
            records.append((ts, int(linktype), raw[pos : pos + incl_len]))
            pos += incl_len
        return records

    # 2. PCAP Next Generation (.pcapng)
    if magic_le == 0x0A0D0D0A or magic_be == 0x0A0D0D0A:
        records = []
        pos = 0
        endian = "<"
        interfaces: list[tuple[int, float]] = []
        while pos + 12 <= len(raw):
            btype = struct.unpack(f"{endian}I", raw[pos : pos + 4])[0]
            if btype == 0x0A0D0D0A:
                # Section Header Block：探测字节序魔数
                if pos + 12 > len(raw):
                    break
                bo_le = struct.unpack("<I", raw[pos + 8 : pos + 12])[0]
                bo_be = struct.unpack(">I", raw[pos + 8 : pos + 12])[0]
                if bo_le == 0x1A2B3C4D:
                    endian = "<"
                elif bo_be == 0x1A2B3C4D:
                    endian = ">"
                blen = struct.unpack(f"{endian}I", raw[pos + 4 : pos + 8])[0]
                if blen < 28 or pos + blen > len(raw):
                    break
                interfaces = []
                pos += blen
                continue

            blen = struct.unpack(f"{endian}I", raw[pos + 4 : pos + 8])[0]
            if blen < 12 or pos + blen > len(raw):
                break
            body = raw[pos + 8 : pos + blen - 4]
            if btype == 0x00000001 and len(body) >= 8:  # IDB
                linktype = struct.unpack(f"{endian}H", body[:2])[0]
                ts_unit = 1e-6
                # 解析 IDB 选项 if_tsresol (code=9)
                opt_pos = 8
                while opt_pos + 4 <= len(body):
                    ocode, olen = struct.unpack(f"{endian}HH", body[opt_pos : opt_pos + 4])
                    opt_pos += 4
                    if ocode == 0:
                        break
                    val = body[opt_pos : opt_pos + olen]
                    if ocode == 9 and len(val) >= 1:
                        resol = val[0]
                        if resol & 0x80:
                            ts_unit = 2.0 ** (-(resol & 0x7F))
                        else:
                            ts_unit = 10.0 ** (-resol)
                    opt_pos += ((olen + 3) // 4) * 4
                interfaces.append((int(linktype), ts_unit))
            elif btype == 0x00000006 and len(body) >= 20:  # EPB
                iface_id, ts_hi, ts_lo, cap_len, _orig_len = struct.unpack(f"{endian}IIIII", body[:20])
                lt, ts_unit = interfaces[iface_id] if iface_id < len(interfaces) else (LINKTYPE_ETHERNET, 1e-6)
                ts_val = ((ts_hi << 32) | ts_lo) * ts_unit
                if 20 + cap_len <= len(body):
                    records.append((float(ts_val), lt, body[20 : 20 + cap_len]))
            elif btype == 0x00000003 and len(body) >= 4:  # SPB
                lt, _ts_unit = interfaces[0] if interfaces else (LINKTYPE_ETHERNET, 1e-6)
                records.append((time.time(), lt, body[4:]))
            pos += blen
        return records

    raise ValueError("不支持的抓包文件格式（仅支持 .pcap 与 .pcapng）")


# ── PacketSource 抽象与四类数据源实现 ─────────────────────────────────────────

class PacketSource:
    """纯被动抓包 / 回放数据源抽象基类。"""

    source_kind: str = "replay_jsonl"

    def open(self) -> None:
        return

    def close(self) -> None:
        return

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        raise NotImplementedError

    def status(self) -> PacketIngestStatus:
        raise NotImplementedError

    def is_eof(self) -> bool:
        return False

    def __enter__(self) -> PacketSource:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _strip_uri_path(uri: str, prefix: str) -> Path:
    raw = uri[len(prefix) :] if uri.startswith(prefix) else uri
    raw = unquote(raw)
    if os.name == "nt" and len(raw) >= 3 and raw[0] == "/" and raw[2] == ":":
        raw = raw[1:]
    return Path(raw)


class JsonlReplaySource(PacketSource):
    """离线 JSONL 报文回放源（`replay://...`）。"""

    source_kind = "replay_jsonl"

    def __init__(self, uri_or_path: str | Path, *, mapper: StrongholdCatalogMapper | None = None):
        raw = str(uri_or_path or "").strip()
        self.path = _strip_uri_path(raw, "replay://")
        self.mapper = mapper or StrongholdCatalogMapper()
        self._seq = 0
        self._packets_seen = 0
        self._plaintext_events = 0
        self._encrypted_packets = 0
        self._last_error = ""
        self._fallback_recommended = False
        self._state = "idle"
        self._lines: deque[str] = deque()
        self._opened = False
        self._eof = False

    def open(self) -> None:
        if self._opened:
            return
        self._opened = True
        if not self.path.is_file():
            self._state = "error"
            self._last_error = f"回放文件不存在: {self.path}"
            self._eof = True
            return
        try:
            text = self.path.read_text(encoding="utf-8")
            self._lines = deque(ln.strip() for ln in text.splitlines() if ln.strip())
            self._state = "listening" if self._lines else "active_plaintext"
            self._eof = len(self._lines) == 0
        except Exception as exc:
            self._state = "error"
            self._last_error = f"读取回放文件失败: {exc}"
            self._eof = True

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        del timeout
        if not self._opened:
            self.open()
        if not self._lines:
            self._eof = True
            return []
        events: list[PacketEvent] = []
        while self._lines:
            line = self._lines.popleft()
            raw_bytes = line.encode("utf-8")
            self._packets_seen += 1
            cls = classify_wire_payload(raw_bytes)
            if cls == "tls_encrypted":
                self._encrypted_packets += 1
                self._state = "encrypted_tls_unreadable"
                self._last_error = "检测到 TLS 加密流量，纯被动旁路无法解密官方密文"
                self._fallback_recommended = True
                break
            try:
                obj = json.loads(line)
            except Exception as exc:
                self._state = "unsupported_binary_protocol"
                self._last_error = f"JSONL 报文解析失败: {exc}"
                self._fallback_recommended = True
                break
            for raw_item in _parse_raw_message_to_dicts(obj):
                kind, payload, ts = _coerce_event_envelope(raw_item)
                norm_payload = self.mapper.normalize_payload(kind, payload)
                self._seq += 1
                self._plaintext_events += 1
                self._state = "active_plaintext"
                events.append(
                    PacketEvent(
                        seq=self._seq,
                        ts=ts if ts is not None else time.time(),
                        kind=kind,
                        payload=norm_payload,
                        raw_bytes_len=len(raw_bytes),
                        confidence=1.0,
                    )
                )
        if not self._lines:
            self._eof = True
        return events

    def is_eof(self) -> bool:
        return self._eof

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._state,
            source_kind=self.source_kind,
            packets_seen=self._packets_seen,
            plaintext_events=self._plaintext_events,
            encrypted_packets=self._encrypted_packets,
            last_error=self._last_error,
            fallback_recommended=self._fallback_recommended,
        )


class PcapReplaySource(PacketSource):
    """纯 Python `.pcap` / `.pcapng` 只读抓包回放源（`pcap://...`）。"""

    source_kind = "replay_pcap"

    def __init__(self, uri_or_path: str | Path, *, mapper: StrongholdCatalogMapper | None = None):
        raw = str(uri_or_path or "").strip()
        self.path = _strip_uri_path(raw, "pcap://")
        self.mapper = mapper or StrongholdCatalogMapper()
        self._seq = 0
        self._packets_seen = 0
        self._plaintext_events = 0
        self._encrypted_packets = 0
        self._last_error = ""
        self._fallback_recommended = False
        self._state = "idle"
        self._events: deque[PacketEvent] = deque()
        self._unknown_ids: dict[str, list[Any]] = {}
        self._enemy_effects: list[str] = []
        self._enemy_buff_summary: dict[str, Any] = {}
        self._opened = False
        self._eof = False

    def open(self) -> None:
        if self._opened:
            return
        self._opened = True
        if not self.path.is_file():
            self._state = "error"
            self._last_error = f"PCAP 文件不存在: {self.path}"
            self._eof = True
            return
        try:
            raw_bytes = self.path.read_bytes()
            records = iter_pcap_records(raw_bytes)
        except Exception as exc:
            self._state = "error"
            self._last_error = f"解析 PCAP 文件失败: {exc}"
            self._eof = True
            return

        # 优先尝试《明日方舟》卫戍协议真实二进制解码器（支持 6000-6009/6100-6109 与本地代理剥壳）
        if self._try_decode_stronghold_binary():
            self._eof = len(self._events) == 0
            return

        reassembler = TcpStreamReassembler()
        stream_bufs: dict[tuple[Any, ...], bytearray] = {}
        stream_ws: dict[tuple[Any, ...], dict[str, Any]] = {}
        stream_ts: dict[tuple[Any, ...], float] = {}

        def _consume_app_bytes(flow_key: tuple[Any, ...], chunk: bytes, pkt_ts: float) -> bool:
            if not chunk:
                return True
            buf = stream_bufs.setdefault(flow_key, bytearray())
            ws_st = stream_ws.setdefault(flow_key, {"frag_buf": bytearray(), "frag_active": False})
            buf.extend(chunk)
            stream_ts[flow_key] = pkt_ts
            dicts, err_cls = extract_plaintext_messages(buf, ws_state=ws_st)
            for raw_item in dicts:
                kind, payload, item_ts = _coerce_event_envelope(raw_item)
                norm_payload = self.mapper.normalize_payload(kind, payload)
                self._seq += 1
                self._plaintext_events += 1
                self._state = "active_plaintext"
                self._events.append(
                    PacketEvent(
                        seq=self._seq,
                        ts=item_ts if item_ts is not None else pkt_ts,
                        kind=kind,
                        payload=norm_payload,
                        raw_bytes_len=len(chunk),
                        confidence=1.0,
                    )
                )
            if err_cls == "tls_encrypted":
                self._encrypted_packets += 1
                self._state = "encrypted_tls_unreadable"
                self._last_error = "抓包流中检测到 TLS 加密握手/记录头（0x14–0x17 0x03），纯被动模式无法解密"
                self._fallback_recommended = True
                return False
            if err_cls == "unsupported_binary":
                self._state = "unsupported_binary_protocol"
                self._last_error = "检测到未知高熵二进制协议，纯被动模式无法解析"
                self._fallback_recommended = True
                return False
            return True

        parsed_items: list[tuple[float, str, tuple[Any, ...], int, int, bytes]] = []
        min_tcp_seq: dict[tuple[Any, ...], int] = {}
        syn_flows: set[tuple[Any, ...]] = set()
        for pkt_ts, linktype, frame in records:
            self._packets_seen += 1
            extracted = _extract_ip_and_transport(frame, linktype)
            if extracted is None:
                continue
            proto, flow_key, seq_num, tcp_flags, app_payload = extracted
            if proto == "tcp":
                if tcp_flags & 0x02:
                    syn_flows.add(flow_key)
                elif app_payload:
                    prev_min = min_tcp_seq.get(flow_key)
                    if prev_min is None or seq_num < prev_min:
                        min_tcp_seq[flow_key] = seq_num
            if not app_payload and not (proto == "tcp" and (tcp_flags & 0x02)):
                continue
            parsed_items.append((pkt_ts, proto, flow_key, seq_num, tcp_flags, app_payload))

        for fk, mseq in min_tcp_seq.items():
            if fk not in syn_flows:
                reassembler.seed_flow(fk, mseq)

        halted = False
        for pkt_ts, proto, flow_key, seq_num, tcp_flags, app_payload in parsed_items:
            if proto == "tcp":
                ordered = reassembler.feed_tcp(flow_key, seq_num, app_payload, flags=tcp_flags)
                if ordered and not _consume_app_bytes(flow_key, ordered, pkt_ts):
                    halted = True
                    break
            else:
                if not _consume_app_bytes(flow_key, app_payload, pkt_ts):
                    halted = True
                    break

        if not halted:
            for fk, rem_bytes in reassembler.flush_all():
                if not _consume_app_bytes(fk, rem_bytes, stream_ts.get(fk, time.time())):
                    break

        if self._state == "idle":
            self._state = "active_plaintext" if self._events else "listening"
        self._eof = len(self._events) == 0

    def _try_decode_stronghold_binary(self) -> bool:
        """
        尝试通过 stronghold_proto.py 解码真实卫戍协议二进制抓包文件。
        若成功解出真实对局事件（或确认识别到合法卫戍协议帧）返回 True；
        否则返回 False 交由明文 JSON/HTTP/WS/TLS 回放路径无损处理。
        """
        try:
            from .stronghold_proto import PcapngTailReader, StrongholdBinaryDecoder
        except Exception:
            return False

        try:
            reader = PcapngTailReader(self.path)
            decoder = StrongholdBinaryDecoder(mapper=self.mapper)
            segments = reader.poll_tcp_segments()
        except Exception:
            return False

        if not segments:
            return False

        decoded_events: list[PacketEvent] = []
        seg_count = 0
        for seg in segments:
            seg_count += 1
            raw_len = len(getattr(seg, "payload", b"") or b"")
            try:
                emitted = decoder.feed_tcp_segment(seg)
            except Exception:
                continue
            for kind, payload, ev_ts in emitted or ():
                norm_payload = self.mapper.normalize_payload(kind, payload)
                self._seq += 1
                self._plaintext_events += 1
                decoded_events.append(
                    PacketEvent(
                        seq=self._seq,
                        ts=float(ev_ts) if ev_ts is not None else time.time(),
                        kind=str(kind),
                        payload=norm_payload,
                        raw_bytes_len=raw_len,
                        confidence=1.0,
                    )
                )

        if decoded_events:
            self._packets_seen = max(self._packets_seen, seg_count)
            self._events.extend(decoded_events)
            self._state = "active_plaintext"
            self._fallback_recommended = False
            self._last_error = ""
            if hasattr(decoder, "get_unknown_ids_summary"):
                self._unknown_ids = dict(decoder.get_unknown_ids_summary())
            if getattr(decoder, "active_enemy_effects", None):
                self._enemy_effects = list(decoder.active_enemy_effects)
            if getattr(decoder, "enemy_buff_summary", None):
                self._enemy_buff_summary = dict(decoder.enemy_buff_summary)
            return True

        # 若文件中仅含心跳/握手等合法卫戍二进制帧但尚未到回合快照，避免被明文路径误判为未知二进制
        frames_seen = int(
            getattr(decoder, "frames_decoded", 0)
            or getattr(decoder, "frames_seen", 0)
            or getattr(decoder, "frame_count", 0)
            or 0
        )
        if frames_seen > 0:
            self._packets_seen = max(self._packets_seen, seg_count)
            self._state = "listening"
            self._fallback_recommended = False
            if hasattr(decoder, "get_unknown_ids_summary"):
                self._unknown_ids = dict(decoder.get_unknown_ids_summary())
            if getattr(decoder, "active_enemy_effects", None):
                self._enemy_effects = list(decoder.active_enemy_effects)
            if getattr(decoder, "enemy_buff_summary", None):
                self._enemy_buff_summary = dict(decoder.enemy_buff_summary)
            return True
        return False

    def enemy_buff_summary(self) -> dict[str, Any]:
        """返回回放流末帧检出的全局敌人强化词条汇总（无词条时为空字典）。"""
        return dict(self._enemy_buff_summary)

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        del timeout
        if not self._opened:
            self.open()
        out = list(self._events)
        self._events.clear()
        self._eof = True
        return out

    def is_eof(self) -> bool:
        return self._eof

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._state,
            source_kind=self.source_kind,
            packets_seen=self._packets_seen,
            plaintext_events=self._plaintext_events,
            encrypted_packets=self._encrypted_packets,
            last_error=self._last_error,
            fallback_recommended=self._fallback_recommended,
            unknown_ids={k: list(v) for k, v in self._unknown_ids.items()},
        )


class LocalPlaintextBridgeSource(PacketSource):
    """
    无特权本地明文旁路监听通道：
      - `udp://host:port`（含 `""` / `"auto"` 默认 `udp://127.0.0.1:19850`）
      - `http_tap://host:port`
      - `ws://host:port/path`
    """

    source_kind = "local_bridge"

    def __init__(self, uri: str = "", *, mapper: StrongholdCatalogMapper | None = None):
        raw = str(uri or "").strip()
        if raw in ("", "auto"):
            raw = "udp://127.0.0.1:19850"
        self.uri = raw
        self._init_error = ""
        try:
            if "://" in raw:
                scheme_part, rest_part = raw.split("://", 1)
                self.scheme = scheme_part.lower()
                parsed = urlparse(f"http://{rest_part}")
            else:
                self.scheme = "udp"
                parsed = urlparse(f"http://{raw}")
            self.host = parsed.hostname or "127.0.0.1"
            raw_port = parsed.port
            self.port = int(raw_port) if raw_port is not None else 19850
            if not (0 <= self.port <= 65535):
                raise ValueError(f"端口越界: {self.port}")
            self.path = parsed.path or "/"
        except ValueError as exc:
            self.scheme = "udp"
            self.host = "127.0.0.1"
            self.port = 0
            self.path = "/"
            self._init_error = f"无效本地旁路地址 ({self.uri}): {exc}"

        self.mapper = mapper or StrongholdCatalogMapper()
        self.bound_port: int = self.port

        self._sock: socket.socket | None = None
        self._clients: dict[socket.socket, bytearray] = {}
        self._client_ws: dict[socket.socket, dict[str, Any]] = {}
        self._selector: selectors.BaseSelector | None = None
        self._seq = 0
        self._packets_seen = 0
        self._plaintext_events = 0
        self._encrypted_packets = 0
        self._last_error = self._init_error
        self._fallback_recommended = bool(self._init_error)
        self._state = "error" if self._init_error else "idle"
        self._opened = False

    def open(self) -> None:
        if self._opened:
            return
        self._opened = True
        if self._init_error:
            self._state = "error"
            self._last_error = self._init_error
            return
        try:
            self._selector = selectors.DefaultSelector()
            if self.scheme == "udp":
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self.port))
                sock.setblocking(False)
                self.bound_port = int(sock.getsockname()[1])
                self._sock = sock
                self._selector.register(sock, selectors.EVENT_READ, data="udp")
                self._state = "listening"
            elif self.scheme in ("http_tap", "ws"):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self.port))
                sock.listen(8)
                sock.setblocking(False)
                self.bound_port = int(sock.getsockname()[1])
                self._sock = sock
                self._selector.register(sock, selectors.EVENT_READ, data="accept")
                self._state = "listening"
            else:
                self._state = "error"
                self._last_error = f"不支持的本地明文桥接协议: {self.scheme}"
        except OSError as exc:
            self._state = "error"
            self._last_error = f"本地旁路端口绑定失败 ({self.uri}): {exc}"
            self.close_sockets_only()

    def close_sockets_only(self) -> None:
        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None
        for cs in list(self._clients):
            try:
                cs.close()
            except Exception:
                pass
        self._clients.clear()
        self._client_ws.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def close(self) -> None:
        self.close_sockets_only()
        self._opened = False

    def _consume_payload_bytes(
        self,
        buf: bytearray,
        raw_len: int,
        *,
        ws_state: dict[str, Any] | None = None,
    ) -> list[PacketEvent]:
        events: list[PacketEvent] = []
        dicts, err_cls = extract_plaintext_messages(buf, ws_state=ws_state)
        for item in dicts:
            kind, payload, ts = _coerce_event_envelope(item)
            norm = self.mapper.normalize_payload(kind, payload)
            self._seq += 1
            self._plaintext_events += 1
            self._state = "active_plaintext"
            events.append(
                PacketEvent(
                    seq=self._seq,
                    ts=ts if ts is not None else time.time(),
                    kind=kind,
                    payload=norm,
                    raw_bytes_len=raw_len,
                    confidence=1.0,
                )
            )
        if err_cls == "tls_encrypted":
            self._encrypted_packets += 1
            self._state = "encrypted_tls_unreadable"
            self._last_error = "本地旁路收到 TLS 加密流量，纯被动模式无法解密，建议切换 OCR 模式"
            self._fallback_recommended = True
            buf.clear()
        elif err_cls == "unsupported_binary":
            self._state = "unsupported_binary_protocol"
            self._last_error = "本地旁路收到未知高熵二进制协议，建议切换 OCR 模式"
            self._fallback_recommended = True
            buf.clear()
        return events

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        if not self._opened:
            self.open()
        if self._selector is None or self._sock is None:
            return []
        events: list[PacketEvent] = []
        ready = self._selector.select(timeout=max(0.0, float(timeout)))
        for key, _mask in ready:
            role = key.data
            if role == "udp":
                while True:
                    try:
                        data, _addr = self._sock.recvfrom(65535)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if not data:
                        break
                    self._packets_seen += 1
                    buf = bytearray(data)
                    events.extend(self._consume_payload_bytes(buf, len(data)))
            elif role == "accept":
                while True:
                    try:
                        conn, _addr = self._sock.accept()
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    conn.setblocking(False)
                    self._clients[conn] = bytearray()
                    self._client_ws[conn] = {"frag_buf": bytearray(), "frag_active": False}
                    self._selector.register(conn, selectors.EVENT_READ, data="client")
            elif role == "client":
                cs: socket.socket = key.fileobj  # type: ignore[assignment]
                try:
                    chunk = cs.recv(65535)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    try:
                        self._selector.unregister(cs)
                    except Exception:
                        pass
                    self._clients.pop(cs, None)
                    self._client_ws.pop(cs, None)
                    try:
                        cs.close()
                    except Exception:
                        pass
                    continue
                self._packets_seen += 1
                buf = self._clients[cs]
                ws_st = self._client_ws.setdefault(cs, {"frag_buf": bytearray(), "frag_active": False})
                buf.extend(chunk)
                if self.scheme == "ws" and b"Upgrade: websocket" in bytes(buf) and b"\r\n\r\n" in bytes(buf):
                    hdr_end = bytes(buf).find(b"\r\n\r\n") + 4
                    hdr_raw = bytes(buf[:hdr_end]).decode("latin-1", errors="ignore")
                    del buf[:hdr_end]
                    ws_key = ""
                    for ln in hdr_raw.splitlines():
                        if ln.lower().startswith("sec-websocket-key:"):
                            ws_key = ln.split(":", 1)[1].strip()
                            break
                    if ws_key:
                        accept_val = base64.b64encode(
                            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                        ).decode("ascii")
                        resp = (
                            "HTTP/1.1 101 Switching Protocols\r\n"
                            "Upgrade: websocket\r\n"
                            "Connection: Upgrade\r\n"
                            f"Sec-WebSocket-Accept: {accept_val}\r\n\r\n"
                        ).encode("ascii")
                        try:
                            cs.sendall(resp)
                        except OSError:
                            pass
                    if not buf:
                        continue
                events.extend(self._consume_payload_bytes(buf, len(chunk), ws_state=ws_st))
        return events

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._state,
            source_kind=self.source_kind,
            packets_seen=self._packets_seen,
            plaintext_events=self._plaintext_events,
            encrypted_packets=self._encrypted_packets,
            last_error=self._last_error,
            fallback_recommended=self._fallback_recommended,
        )


def _default_is_admin() -> bool:
    if os.name == "nt":
        try:
            import ctypes

            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False
    if hasattr(os, "geteuid"):
        return os.geteuid() == 0
    return False


def npcap_allows_standard_access() -> bool:
    """Read the existing Windows driver policy. Never modify ACLs or driver settings."""
    if os.name != "nt":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Services\npcap\Parameters") as key:
            value, kind = winreg.QueryValueEx(key, "AdminOnly")
        return kind == winreg.REG_DWORD and value == 0
    except (ImportError, OSError):
        # Unknown configuration must retain the original elevation flow.
        return False


def _default_has_npcap() -> bool:
    if os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        npcap_dll = sys_root / "System32" / "Npcap" / "wpcap.dll"
        wpcap_dll = sys_root / "System32" / "wpcap.dll"
        windivert_dll = sys_root / "System32" / "WinDivert.dll"
        return npcap_dll.is_file() or wpcap_dll.is_file() or windivert_dll.is_file()
    return False


def _default_has_etw() -> bool:
    if os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        return (sys_root / "System32" / "drivers" / "ndiscap.sys").is_file()
    return False


def find_native_capturer(capturer_path: str | Path | None = None) -> Path | None:
    """定位内置原生纯被动抓包器 stronghold_cap.exe（优先显式路径，其次 stronghold_maa/bin/）。"""
    cands: list[Path] = []
    if capturer_path is not None and str(capturer_path).strip():
        cands.append(Path(capturer_path))
    for fname in DEFAULT_CAPTURER_NAMES:
        cands.append(_ROOT_MAA / "bin" / fname)
    for cand in cands:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def ports_to_bpf_filter(ports_spec: str = DEFAULT_CAPTURE_PORTS_SPEC) -> str:
    """将端口规格（如 '6000-6009,6100-6109'）转换为 Npcap BPF 过滤表达式。"""
    parts: list[str] = []
    for raw in str(ports_spec or "").split(","):
        tok = raw.strip()
        if not tok:
            continue
        m_range = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m_range:
            p1, p2 = int(m_range.group(1)), int(m_range.group(2))
            if not (1 <= p1 <= 65535 and 1 <= p2 <= 65535 and p1 <= p2):
                raise ValueError(f"非法端口区间: {tok}")
            parts.append(f"tcp portrange {p1}-{p2}")
        elif tok.isdigit():
            p = int(tok)
            if not (1 <= p <= 65535):
                raise ValueError(f"非法端口: {tok}")
            parts.append(f"tcp port {p}")
        else:
            raise ValueError(f"无法解析端口规格: {tok}")
    if not parts:
        raise ValueError("抓包端口规格不能为空")
    return " or ".join(parts)


_VIRTUAL_ADAPTER_RE = re.compile(
    r"radmin|vpn|\btap\b|tap-?windows|qmtap|\btun\b|tunnel|meta|clash|mihomo|sing-?box|"
    r"wireguard|openvpn|zerotier|vmware|virtualbox|hyper-?v|loopback|bluetooth|"
    r"npcap|wsl|docker|vethernet|网易|加速器|虚拟|回环",
    re.I,
)
_TUN_NAME_RE = re.compile(
    r"\btun\b|tunnel|meta|clash|mihomo|sing-?box|wireguard|openvpn|vpn|zerotier|radmin|加速器",
    re.I,
)

# 模拟器与官服进程识别表（只读名称匹配；优先级靠前的网络进程作为本地代理追踪目标）
_EMULATOR_PROCESS_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "MuMu12",
        (
            "MuMuVMMHeadless.exe",
            "MuMuNxDevice.exe",
            "NemuHeadless.exe",
            "MuMuVMMSVC.exe",
            "MuMuPlayer.exe",
            "MuMuNxMain.exe",
            "NemuPlayer.exe",
        ),
    ),
    (
        "雷电模拟器",
        (
            "Ld9BoxHeadless.exe",
            "LdVBoxHeadless.exe",
            "dnplayer.exe",
        ),
    ),
    (
        "BlueStacks",
        (
            "HD-Player.exe",
            "BstkSVC.exe",
        ),
    ),
    (
        "夜神模拟器",
        (
            "NoxVMHandle.exe",
            "Nox.exe",
        ),
    ),
)


def _is_fake_or_vpn_ipv4(ip: str) -> tuple[bool, bool]:
    """返回 (is_virtual_ip, is_tun_or_cgnat_ip)。识别 198.18.0.0/15 TUN 伪 IP、100.64.0.0/10 隧道网段、127/8、169.254/16。"""
    txt = str(ip or "").strip()
    if not txt:
        return False, False
    parts = txt.split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        return False, False
    a, b = int(parts[0]), int(parts[1])
    if a == 198 and b in (18, 19):
        return True, True
    if a == 100 and 64 <= b <= 127:
        return True, True
    if a == 127 or (a == 169 and b == 254):
        return True, False
    return False, False


def _is_virtual_or_tun_adapter(
    name: str,
    desc: str,
    ip: str,
    if_type: str = "",
    *,
    is_ppp_egress: bool = False,
    up: bool = False,
) -> tuple[bool, bool]:
    """判断网卡是否为虚拟网卡及 TUN/VPN 隧道网卡，返回 (is_virtual, is_tun)。"""
    text = f"{name} {desc}".strip()
    t_low = str(if_type or "").strip().lower()
    ip_virt, ip_tun = _is_fake_or_vpn_ipv4(ip)
    apipa_ok = (
        str(ip or "").startswith("169.254.")
        and is_ppp_egress
        and up
        and ("ethernet" in t_low)
    )
    if apipa_ok:
        ip_virt = False
    is_tun = bool(
        ip_tun
        or t_low == "tunnel"
        or (_TUN_NAME_RE.search(text) is not None and t_low != "loopback")
    )
    is_virtual = bool(
        is_tun
        or ip_virt
        or t_low in ("loopback", "tunnel")
        or (_VIRTUAL_ADAPTER_RE.search(text) is not None)
    )
    return is_virtual, is_tun


def _list_running_process_names() -> list[str]:
    """纯只读枚举当前运行进程的可执行文件名（绝不调用 OpenProcess 或读取进程内存）。"""
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        # TH32CS_SNAPPROCESS = 0x00000002
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        invalid = wintypes.HANDLE(-1).value
        if not snap or snap == invalid:
            return []
        names: list[str] = []
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(entry)
            if k32.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    nm = str(entry.szExeFile or "").strip()
                    if nm:
                        names.append(nm)
                    if not k32.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            k32.CloseHandle(snap)
        return names
    except Exception:
        return []


def _detect_running_emulator(
    proc_names: list[str] | None = None,
) -> tuple[bool, str, str]:
    """
    只读识别当前运行的模拟器与推荐 `--proxy-proc` 目标进程名。
    返回 (emulator_detected, emulator_name, proxy_proc)。
    """
    names = proc_names if proc_names is not None else _list_running_process_names()
    lower_map = {n.lower(): n for n in names if n}
    has_pc_client = "arknights.exe" in lower_map
    for emu_label, candidates in _EMULATOR_PROCESS_SPECS:
        for exe_name in candidates:
            hit = lower_map.get(exe_name.lower())
            if hit:
                proxy_target = "Arknights.exe" if has_pc_client else hit
                return True, emu_label, proxy_target
    return False, "", "Arknights.exe"


def _run_capturer_cmd(cmd: list[str], timeout: float = 3.0) -> tuple[int, str, str]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(0.5, float(timeout)),
            creationflags=creationflags,
        )
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        return int(proc.returncode), stdout, stderr
    except Exception as exc:
        return -1, "", str(exc)


_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE_TTL_SEC = 5.0
_PROBE_CACHE_ENTRY: tuple[float, dict[str, Any]] | None = None

_ACTIVE_CAPTURE_REGISTRY_NAME = "live_capture_active.json"


def _resolve_capture_registry_path(debug_dir: str | Path | None = None) -> Path:
    """定位活跃实机抓包 stop-file 登记文件路径（自动遵循 STRONGHOLD_TEST_RUNTIME 隔离）。"""
    if debug_dir is not None and str(debug_dir).strip():
        return Path(debug_dir) / _ACTIVE_CAPTURE_REGISTRY_NAME
    try:
        from .runtime import debug_dir as runtime_debug_dir

        return runtime_debug_dir(_ROOT_MAA) / _ACTIVE_CAPTURE_REGISTRY_NAME
    except Exception:
        return _ROOT_MAA / "debug" / _ACTIVE_CAPTURE_REGISTRY_NAME


def _create_live_capture_session_dir(debug_dir: str | Path | None = None) -> Path:
    """
    创建实机抓包会话目录（禁止使用 tempfile.mkdtemp 的 0o700 模式）。
    Windows 上 Python 3.13+ 对 0o700 会写入仅含 SYSTEM / Administrators / OWNER RIGHTS 的显式 DACL，
    导致 UAC 提权后的 stronghold_cap.exe（文件属主为 Administrators）写出的 live-status.json 与
    battle.pcapng 无法被普通权限的 run_live.py 读取（Errno 13 Access denied）。
    使用常规 mkdir(parents=True, exist_ok=True) 继承父目录 ACL，确保提权写端与普通读端共享读写权限。
    """
    reg_path = _resolve_capture_registry_path(debug_dir)
    base = reg_path.parent / "live_capture"
    session_name = f"session_{int(time.time())}_{os.getpid()}_{secrets.token_hex(4)}"

    # 顺带清理超过 24 小时的历史残留会话目录（跳过当前登记活跃目录）
    active_sess = ""
    if reg_path.is_file():
        try:
            rec = json.loads(reg_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(rec, dict):
                active_sess = str(rec.get("session_dir") or "").strip()
        except Exception:
            active_sess = ""
    if base.is_dir():
        now_ts = time.time()
        try:
            for child in base.iterdir():
                if not child.is_dir() or not child.name.startswith("session_"):
                    continue
                if active_sess and str(child) == active_sess:
                    continue
                try:
                    if (now_ts - child.stat().st_mtime) > 86400.0:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass
        except OSError:
            pass

    try:
        sdir = base / session_name
        sdir.mkdir(parents=True, exist_ok=True)
        return sdir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "stronghold_maa_live_capture" / session_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _stop_request_marker_path(stop_file: Path) -> Path:
    return stop_file.with_name(f"{stop_file.name}.requested")


def _norm_fs_path(path_like: str | Path) -> str:
    txt = str(path_like or "").strip()
    return os.path.normcase(os.path.normpath(txt)) if txt else ""


def _signal_stop_file(stop_file: Path, *, session_token: str = "") -> bool:
    """先原子写入同会话停止凭证，再写 `live.stop`；写失败时立即撤回凭证并返回 False。"""
    if not stop_file.parent.is_dir():
        return False
    token = str(session_token or "").strip()
    marker_path = _stop_request_marker_path(stop_file) if token else None
    if marker_path is not None:
        raw = json.dumps({"stop_file": str(stop_file), "session_token": token}, ensure_ascii=False)
        tmp = marker_path.with_name(f"{marker_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(raw, encoding="utf-8")
            os.replace(str(tmp), str(marker_path))
        except OSError:
            try:
                marker_path.write_text(raw, encoding="utf-8")
            except OSError:
                marker_path = None
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    try:
        stop_file.write_text(f"{time.time():.3f}\n", encoding="utf-8")
        return True
    except OSError:
        if marker_path is not None:
            try:
                marker_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _register_active_live_capture(
    stop_file: Path,
    status_file: Path,
    *,
    session_dir: Path | None = None,
    debug_dir: str | Path | None = None,
    session_token: str = "",
) -> Path:
    """原子登记当前活跃的原生抓包会话 stop-file，供控制台 stop_task 在强杀子进程前优雅停稳提权抓包器。"""
    reg_path = _resolve_capture_registry_path(debug_dir)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "stop_file": str(stop_file),
        "status_file": str(status_file),
        "session_dir": str(session_dir or stop_file.parent),
        "session_token": str(session_token or "").strip(),
        "pid": os.getpid(),
        "ts": time.time(),
    }
    tmp = reg_path.with_name(f"{reg_path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.json")
    try:
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(reg_path))
    except OSError:
        try:
            reg_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    finally:
        if tmp.is_file():
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return reg_path


def _unregister_active_live_capture(
    stop_file: Path | None = None,
    *,
    debug_dir: str | Path | None = None,
    session_token: str = "",
) -> None:
    """注销当前会话登记（仅当登记条目指向同一 stop_file 且会话令牌匹配时移除，避免误删新会话）。"""
    reg_path = _resolve_capture_registry_path(debug_dir)
    if not reg_path.is_file():
        return
    try:
        if stop_file is not None or session_token:
            raw = json.loads(reg_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, dict):
                if stop_file is not None and _norm_fs_path(raw.get("stop_file") or "") != _norm_fs_path(stop_file):
                    return
                reg_token = str(raw.get("session_token") or "").strip()
                want_token = str(session_token or "").strip()
                if want_token and reg_token != want_token:
                    return
        reg_path.unlink(missing_ok=True)
    except Exception:
        pass


def signal_active_live_capture_stop(
    debug_dir: str | Path | None = None,
    *,
    wait_timeout: float = 1.2,
) -> bool:
    """
    向已登记的活跃原生抓包器写入 `live.stop` 并短暂等待其落盘停稳，防止 Windows 下强杀
    `run_live.py` 导致提权态 `stronghold_cap.exe` 与 ETW 会话残留后台。
    """
    reg_path = _resolve_capture_registry_path(debug_dir)
    if not reg_path.is_file():
        return False
    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        try:
            reg_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    if not isinstance(raw, dict):
        return False

    stop_str = str(raw.get("stop_file") or "").strip()
    status_str = str(raw.get("status_file") or "").strip()
    session_token = str(raw.get("session_token") or "").strip()
    if not stop_str:
        return False
    stop_path = Path(stop_str)
    if stop_path.name.lower() != "live.stop":
        return False

    dir_exists = stop_path.parent.is_dir()
    signaled = _signal_stop_file(stop_path, session_token=session_token) if dir_exists else False

    if signaled and status_str and wait_timeout > 0.0:
        status_path = Path(status_str)
        if status_path.is_file():
            deadline = time.monotonic() + float(wait_timeout)
            while time.monotonic() < deadline:
                try:
                    st_raw = status_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").strip()
                    st_doc = json.loads(st_raw) if st_raw else {}
                    if isinstance(st_doc, dict) and str(st_doc.get("status") or "").lower() in ("stopped", "error"):
                        break
                except Exception:
                    pass
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                time.sleep(min(0.05, rem))

    # 仅在成功发信或会话目录已消失时注销；live.stop 写失败时保留登记以便重试
    if signaled or not dir_exists:
        _unregister_active_live_capture(stop_path, debug_dir=debug_dir, session_token=session_token)
    return signaled


def clear_probe_cache() -> None:
    """清空 probe_live_capture_environment 缓存（供单元测试或刷新使用）。"""
    global _PROBE_CACHE_ENTRY
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE_ENTRY = None


def _parse_capturer_version(text: str) -> tuple[str, bool | None, bool | None]:
    line = next((ln.strip() for ln in str(text or "").splitlines() if ln.strip()), "")
    npcap_v: bool | None = None
    etw_v: bool | None = None
    m_np = re.search(r"npcap\s*=\s*(ready|missing)", line, re.I)
    if m_np:
        npcap_v = m_np.group(1).lower() == "ready"
    m_etw = re.search(r"etw\s*=\s*(ready|missing)", line, re.I)
    if m_etw:
        etw_v = m_etw.group(1).lower() == "ready"
    return line, npcap_v, etw_v


def _parse_npcap_dev_list(text: str) -> list[dict[str, Any]]:
    devs: list[dict[str, Any]] = []
    for line in str(text or "").splitlines():
        m = re.match(r"^\s*(\d+)\.\s+(\S+)\s*(?:\((.*)\))?\s*$", line)
        if not m:
            continue
        devs.append(
            {
                "index": int(m.group(1)),
                "name": m.group(2).strip(),
                "desc": (m.group(3) or "").strip(),
            }
        )
    return devs


def probe_live_capture_environment(
    *,
    force: bool = False,
    capturer_path: str | Path | None = None,
    timeout: float = 3.0,
    is_admin_fn: Callable[[], bool] | None = None,
    has_npcap_fn: Callable[[], bool] | None = None,
    has_etw_fn: Callable[[], bool] | None = None,
    run_cmd_fn: Callable[[list[str], float], tuple[int, str, str]] | None = None,
    detect_emulator_fn: Callable[[], tuple[bool, str, str]] | None = None,
) -> dict[str, Any]:
    """
    探测本机实机抓包环境（调用 stronghold_cap.exe --version / --net-info / -D，带短超时与 5s 缓存）。
    对 MuMu12 等安卓模拟器与 Clash Meta TUN 等虚拟隧道友好选卡：
      - 若默认出网口为虚拟/TUN 网卡（如 198.18.* / Meta Tunnel / VPN）或检测到模拟器且 ETW 就绪，
        推荐 `etw:all`（simultaneously captures TUN + physical WLAN + emulator NAT + loopback）；
      - 否则优先推荐持有真实默认出网 IP 的物理网卡（Npcap + `--loopback auto`）。
    """
    global _PROBE_CACHE_ENTRY
    use_cache = (
        not force
        and capturer_path is None
        and is_admin_fn is None
        and has_npcap_fn is None
        and has_etw_fn is None
        and run_cmd_fn is None
        and detect_emulator_fn is None
    )
    now = time.monotonic()
    if use_cache:
        with _PROBE_CACHE_LOCK:
            if _PROBE_CACHE_ENTRY is not None and (now - _PROBE_CACHE_ENTRY[0]) < _PROBE_CACHE_TTL_SEC:
                return json.loads(json.dumps(_PROBE_CACHE_ENTRY[1], ensure_ascii=False))

    runner = run_cmd_fn or _run_capturer_cmd
    cap_exe = find_native_capturer(capturer_path)
    capturer_ready = cap_exe is not None
    version_line = ""
    ver_npcap: bool | None = None
    ver_etw: bool | None = None
    net_info: dict[str, Any] = {"egress": "", "admin": None, "rows": []}
    npcap_devs_raw: list[dict[str, Any]] = []
    err_msg = ""

    if cap_exe is not None:
        rc_v, out_v, err_v = runner([str(cap_exe), "--version"], timeout)
        if rc_v == 0 and out_v.strip():
            version_line, ver_npcap, ver_etw = _parse_capturer_version(out_v)
        elif rc_v != 0 and err_v:
            err_msg = err_v.strip()[:160]

        rc_n, out_n, _err_n = runner([str(cap_exe), "--net-info"], timeout)
        if rc_n == 0 and out_n.strip().startswith("{"):
            try:
                parsed_net = json.loads(out_n.strip())
                if isinstance(parsed_net, dict):
                    net_info["egress"] = str(parsed_net.get("egress") or "").strip()
                    if isinstance(parsed_net.get("admin"), bool):
                        net_info["admin"] = bool(parsed_net["admin"])
                    rows = parsed_net.get("rows")
                    if isinstance(rows, list):
                        net_info["rows"] = [r for r in rows if isinstance(r, dict)]
            except Exception:
                pass

    npcap_ready = (
        bool(has_npcap_fn())
        if has_npcap_fn is not None
        else (ver_npcap if ver_npcap is not None else _default_has_npcap())
    )
    etw_ready = (
        bool(has_etw_fn())
        if has_etw_fn is not None
        else (ver_etw if ver_etw is not None else _default_has_etw())
    )
    if is_admin_fn is not None:
        is_admin = bool(is_admin_fn())
    elif isinstance(net_info.get("admin"), bool):
        is_admin = bool(net_info["admin"])
    else:
        is_admin = _default_is_admin()

    if cap_exe is not None and npcap_ready:
        rc_d, out_d, _err_d = runner([str(cap_exe), "-D"], timeout)
        if rc_d == 0 and out_d.strip():
            npcap_devs_raw = _parse_npcap_dev_list(out_d)

    if detect_emulator_fn is not None:
        emu_detected, emu_name, proxy_proc = detect_emulator_fn()
    else:
        emu_detected, emu_name, proxy_proc = _detect_running_emulator()

    egress_ip = str(net_info.get("egress") or "").strip()
    rows_list: list[dict[str, Any]] = list(net_info.get("rows") or ())
    by_name: dict[str, dict[str, Any]] = {}
    for r in rows_list:
        rn = str(r.get("name") or "").strip()
        if rn:
            by_name[rn] = r

    egress_row = next((r for r in rows_list if str(r.get("ip") or "").strip() == egress_ip and egress_ip), None)
    is_ppp_egress = bool(egress_row and str(egress_row.get("type") or "").strip().lower() == "ppp")

    tun_detected = False
    tun_name = ""
    if egress_ip:
        _, ip_tun = _is_fake_or_vpn_ipv4(egress_ip)
        if egress_row is not None:
            e_virt, e_tun = _is_virtual_or_tun_adapter(
                str(egress_row.get("name") or ""),
                str(egress_row.get("desc") or ""),
                egress_ip,
                str(egress_row.get("type") or ""),
                is_ppp_egress=is_ppp_egress,
                up=bool(egress_row.get("up", False)),
            )
            if e_tun or e_virt:
                tun_detected = True
                tun_name = str(egress_row.get("desc") or egress_row.get("name") or "TUN").strip()
        elif ip_tun:
            tun_detected = True
            tun_name = "TUN 虚拟隧道"

    # 若默认出网未命中或无 egress_ip，但系统存在活跃 198.18.* Meta/Clash TUN，同样标记 tun_detected
    if not tun_detected:
        for r in rows_list:
            if not bool(r.get("up", False)):
                continue
            rip = str(r.get("ip") or "").strip()
            rname = str(r.get("name") or "")
            rdesc = str(r.get("desc") or "")
            if rip.startswith(("198.18.", "198.19.")):
                tun_detected = True
                tun_name = (rdesc or rname or "Meta TUN").strip()
                break

    # 1. 构建 Npcap 网卡候选列表
    npcap_adapters: list[dict[str, Any]] = []
    for d in npcap_devs_raw:
        desc = str(d.get("desc") or "")
        dev_name = str(d.get("name") or "")
        row = by_name.get(desc)
        ip = str((row or {}).get("ip") or "").strip()
        up = bool((row or {}).get("up", False))
        if_type = str((row or {}).get("type") or "")
        row_desc = str((row or {}).get("desc") or "")
        is_virt, _is_tun = _is_virtual_or_tun_adapter(
            desc,
            f"{dev_name} {row_desc}",
            ip,
            if_type,
            is_ppp_egress=is_ppp_egress,
            up=up,
        )
        npcap_adapters.append(
            {
                "index": int(d["index"]),
                "name": dev_name,
                "desc": desc or row_desc or dev_name,
                "ip": ip,
                "up": up,
                "virtual": is_virt,
                "recommended": False,
                "backend": "npcap",
            }
        )

    def _npcap_score(item: dict[str, Any]) -> int:
        s = 0
        if item["virtual"]:
            s += 1000
        if re.match(r"^wan miniport", str(item.get("desc") or ""), re.I):
            s += 200
        if not item["ip"]:
            s += 300
        if not item["up"]:
            s += 100
        if egress_ip and item["ip"] == egress_ip and not item["virtual"]:
            s -= 500
        return s

    npcap_adapters.sort(key=_npcap_score)
    best_npcap_physical = next((a for a in npcap_adapters if not a["virtual"] and a["up"]), None)
    if best_npcap_physical is None:
        best_npcap_physical = next((a for a in npcap_adapters if not a["virtual"]), None)

    # 2. 构建 ETW 网卡候选列表（首项恒为 etw:all 全网卡覆盖）
    etw_adapters: list[dict[str, Any]] = []
    if etw_ready:
        etw_adapters.append(
            {
                "index": 0,
                "name": "etw:all",
                "desc": "全部网卡（Windows 原生免驱动 · 覆盖模拟器与代理）",
                "ip": egress_ip,
                "up": True,
                "virtual": False,
                "recommended": False,
                "backend": "etw",
            }
        )
        etw_extras: list[dict[str, Any]] = []
        for r in rows_list:
            idx = _safe_int(r.get("ifIndex"))
            if idx is None or idx <= 0:
                continue
            if str(r.get("type") or "").strip().lower() == "loopback":
                continue
            rname = str(r.get("name") or "").strip()
            rdesc = str(r.get("desc") or "").strip()
            rip = str(r.get("ip") or "").strip()
            rup = bool(r.get("up", False))
            is_virt, _ = _is_virtual_or_tun_adapter(
                rname,
                rdesc,
                rip,
                str(r.get("type") or ""),
                is_ppp_egress=is_ppp_egress,
                up=rup,
            )
            etw_extras.append(
                {
                    "index": idx,
                    "name": f"etw:{idx}",
                    "desc": f"{rname} ({rdesc})" if (rname and rdesc and rname != rdesc) else (rname or rdesc or f"网卡 #{idx}"),
                    "ip": rip,
                    "up": rup,
                    "virtual": is_virt,
                    "recommended": False,
                    "backend": "etw",
                }
            )
        etw_extras.sort(
            key=lambda a: (
                1 if a["virtual"] else 0,
                0 if a["up"] else 1,
                0 if a["ip"] else 1,
                -1 if (egress_ip and a["ip"] == egress_ip) else 0,
            )
        )
        etw_adapters.extend(etw_extras)

    # 3. 综合推荐策略（TUN/模拟器场景优先 ETW 全网卡）
    recommended_backend = "auto"
    recommended_source = "live://auto"
    recommended_if = ""
    recommended_label = ""

    if not capturer_ready:
        recommended_backend = "auto"
        recommended_source = "live://auto"
        recommended_label = "未检测到内置抓包器 stronghold_cap.exe，建议切换 OCR 模式"
    elif etw_ready and (tun_detected or emu_detected or not npcap_ready or best_npcap_physical is None):
        recommended_backend = "etw"
        recommended_source = "live://etw"
        recommended_if = "etw:all"
        if etw_adapters:
            etw_adapters[0]["recommended"] = True
        if emu_detected and tun_detected:
            recommended_label = f"已识别 {emu_name} / {tun_name or 'Meta TUN'} -> 推荐免驱动 ETW 全网卡"
        elif tun_detected:
            recommended_label = f"已识别 {tun_name or 'TUN 虚拟网卡'} ({egress_ip or 'TUN'}) -> 推荐免驱动 ETW 全网卡"
        elif emu_detected:
            recommended_label = f"已识别 {emu_name} -> 推荐免驱动 ETW 全网卡（兼容模拟器 NAT/代理）"
        else:
            recommended_label = "Windows 原生 ETW 全网卡就绪 · 免填端口进局自动识别"
    elif npcap_ready and best_npcap_physical is not None:
        recommended_backend = "npcap"
        recommended_source = "live://npcap"
        recommended_if = str(best_npcap_physical["name"])
        best_npcap_physical["recommended"] = True
        ip_tag = f" ({best_npcap_physical['ip']})" if best_npcap_physical.get("ip") else ""
        recommended_label = f"Npcap 就绪 · {best_npcap_physical['desc']}{ip_tag} · 进局自动识别"
    elif etw_ready:
        recommended_backend = "etw"
        recommended_source = "live://etw"
        recommended_if = "etw:all"
        if etw_adapters:
            etw_adapters[0]["recommended"] = True
        recommended_label = "Windows 原生 ETW 全网卡就绪 · 进局自动识别"
    else:
        recommended_backend = "auto"
        recommended_source = "live://auto"
        recommended_label = "未检测到 Npcap 或 Windows ETW 组件，建议切换 OCR 模式"

    if recommended_backend == "etw":
        adapters = etw_adapters + [a for a in npcap_adapters if not a["virtual"]]
    else:
        adapters = npcap_adapters + etw_adapters

    result = {
        "ok": True,
        "capturer_ready": bool(capturer_ready),
        "capturer_path": str(cap_exe) if cap_exe is not None else "",
        "capturer_version": version_line,
        "npcap_ready": bool(npcap_ready),
        # The policy alone does not mean that a physical adapter is available.
        "npcap_standard_access": bool(
            npcap_ready and best_npcap_physical and best_npcap_physical["up"] and npcap_allows_standard_access()
        ),
        "etw_ready": bool(etw_ready),
        "is_admin": bool(is_admin),
        "recommended_backend": recommended_backend,
        "recommended_source": recommended_source,
        "recommended_if": recommended_if,
        "recommended_label": recommended_label,
        "ports_spec": DEFAULT_CAPTURE_PORTS_SPEC,
        "egress_ip": egress_ip,
        "tun_detected": bool(tun_detected),
        "tun_name": tun_name,
        "emulator_detected": bool(emu_detected),
        "emulator_name": emu_name,
        "proxy_proc": proxy_proc,
        "adapters": adapters,
        "error": err_msg,
    }
    if use_cache:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE_ENTRY = (now, json.loads(json.dumps(result, ensure_ascii=False)))
    return result


class PassiveSocketSnifferSource(PacketSource):
    """
    真·纯被动底层实机抓包监听源（支持 `live://auto`、`live://etw`、`live://npcap`、`live://if:<name>` 与 `passive://...`）。
    通过内置只读抓包器 `stronghold_cap.exe`（Npcap / Windows 原生 ETW + 本地代理回环旁路）写入会话临时
    `.pcapng`，再由 `PcapngTailReader` + `StrongholdBinaryDecoder` 实时增量解码为标准 `PacketEvent`。
    严格零注入、零内存读取；无权限/取消 UAC/缺失驱动时诚实返回对应受限状态并建议回退 OCR。
    """

    source_kind = "passive_sniffer"

    def __init__(
        self,
        uri: str = "live://auto",
        *,
        mapper: StrongholdCatalogMapper | None = None,
        is_admin_fn: Callable[[], bool] | None = None,
        has_npcap_fn: Callable[[], bool] | None = None,
        has_etw_fn: Callable[[], bool] | None = None,
        capturer_path: str | Path | None = None,
        allow_elevate: bool | None = None,
        ports_spec: str = DEFAULT_CAPTURE_PORTS_SPEC,
        session_dir: str | Path | None = None,
        keep_session_files: bool = False,
        registry_debug_dir: str | Path | None = None,
        clock_fn: Callable[[], float] | None = None,
        probe_fn: Callable[..., dict[str, Any]] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        tail_reader_cls: Any = None,
        decoder_cls: Any = None,
    ):
        raw_uri = str(uri or "live://auto").strip()
        self.uri = raw_uri
        self.mapper = mapper or StrongholdCatalogMapper()
        self._explicit_is_admin_fn = is_admin_fn
        self._explicit_has_npcap_fn = has_npcap_fn
        self._explicit_has_etw_fn = has_etw_fn
        self._is_admin_fn = is_admin_fn or _default_is_admin
        self._has_npcap_fn = has_npcap_fn or _default_has_npcap
        self._has_etw_fn = has_etw_fn or _default_has_etw
        self._capturer_path = capturer_path
        self._ports_spec = str(ports_spec or DEFAULT_CAPTURE_PORTS_SPEC).strip()
        self._registry_debug_dir = Path(registry_debug_dir) if registry_debug_dir is not None else None
        self._clock_fn = clock_fn or time.monotonic
        self._probe_fn = probe_fn
        self._popen_fn = popen_fn or subprocess.Popen
        self._tail_reader_cls = tail_reader_cls
        self._decoder_cls = decoder_cls

        self._scheme, self._mode, self._explicit_if, self._query = self._parse_live_uri(raw_uri)
        if allow_elevate is None:
            q_elev = (self._query.get("elevate") or [""])[0].strip().lower()
            if q_elev in ("1", "true", "yes"):
                self._allow_elevate = True
            elif q_elev in ("0", "false", "no"):
                self._allow_elevate = False
            else:
                self._allow_elevate = self._scheme == "live"
        else:
            self._allow_elevate = bool(allow_elevate)
        if self._query.get("ports"):
            self._ports_spec = str(self._query["ports"][0]).strip() or self._ports_spec

        self._custom_session_dir = Path(session_dir) if session_dir is not None else None
        self._keep_session_files = bool(keep_session_files or session_dir is not None)
        self._session_dir: Path | None = None
        self._pcap_path: Path | None = None
        self._status_path: Path | None = None
        self._stop_path: Path | None = None
        self._stop_request_path: Path | None = None
        self._log_path: Path | None = None
        self._session_token = ""
        self._proc: Any = None
        self._direct_mode = False
        self._closing = False
        self._started_mono = 0.0
        self._elevated_ready_mono = 0.0
        self._tail_reader: Any = None
        self._proto_decoder: Any = None
        self._roster_flow: tuple[Any, ...] | None = None
        self._roster_tx = self._roster_rx = self._decode_errors = 0
        self._resolved_backend = ""
        self._resolved_if = ""
        self._proxy_proc = "Arknights.exe"
        self._last_cap_status: dict[str, Any] = {}
        self._last_permission_error = ""
        self._perm_error_first_mono = 0.0

        self._seq = 0
        self._state = "idle"
        self._last_error = ""
        self._fallback_recommended = False
        self._packets_seen = 0
        self._plaintext_events = 0
        self._encrypted_packets = 0
        self._opened = False

    @staticmethod
    def _parse_live_uri(raw_uri: str) -> tuple[str, str, str, dict[str, list[str]]]:
        """
        解析 `live://...` 与 `passive://...` URI：
          - `live://auto` -> ("live", "auto", "", {})
          - `live://etw` -> ("live", "etw", "etw:all", {})
          - `live://etw:12` -> ("live", "etw", "etw:12", {})
          - `live://npcap` -> ("live", "npcap", "", {})
          - `live://if:WLAN` / `live://if:\\Device\\NPF_{...}` -> ("live", "if", "<name>", {})
          - `passive://loopback:19850` -> ("passive", "auto", "", {})
        """
        txt = str(raw_uri or "").strip()
        scheme = "live"
        rest = txt
        if "://" in txt:
            scheme, rest = txt.split("://", 1)
            scheme = scheme.strip().lower()
        qdict: dict[str, list[str]] = {}
        if "?" in rest:
            rest, qstr = rest.split("?", 1)
            qdict = parse_qs(qstr)
        body = unquote(rest.strip())
        low = body.lower()
        if low in ("", "auto"):
            return scheme, "auto", "", qdict
        if low == "etw" or low == "etw:all":
            return scheme, "etw", "etw:all", qdict
        if low.startswith("etw:"):
            return scheme, "etw", body, qdict
        if low == "npcap":
            return scheme, "npcap", "", qdict
        if low.startswith("if:"):
            iface = body[3:].strip()
            return scheme, "if", iface, qdict
        if scheme == "passive":
            if low.startswith("loopback"):
                return scheme, "passive_legacy", "loopback", qdict
            return scheme, "passive_legacy", body, qdict
        return scheme, "if", body, qdict

    def _run_probe(self) -> dict[str, Any]:
        if self._probe_fn is not None:
            return dict(self._probe_fn())
        return probe_live_capture_environment(
            capturer_path=self._capturer_path,
            is_admin_fn=self._explicit_is_admin_fn,
            has_npcap_fn=self._explicit_has_npcap_fn,
            has_etw_fn=self._explicit_has_etw_fn,
        )

    def _resolve_backend_and_iface(
        self,
        probe: dict[str, Any],
        *,
        is_admin: bool,
    ) -> tuple[str, str, str, str]:
        """根据 URI 模式与环境探针确定 (backend, iface_arg, error_state_or_empty, error_detail_or_empty)。"""
        npcap_ready = bool(probe.get("npcap_ready"))
        etw_ready = bool(probe.get("etw_ready"))
        adapters = list(probe.get("adapters") or ())
        rec_backend = str(probe.get("recommended_backend") or "auto").lower()
        rec_if = str(probe.get("recommended_if") or "").strip()

        def _pick_physical_npcap_iface() -> str:
            for a in adapters:
                if (
                    isinstance(a, dict)
                    and a.get("backend") == "npcap"
                    and not a.get("virtual")
                    and a.get("recommended")
                    and a.get("name")
                ):
                    return str(a["name"])
            for a in adapters:
                if (
                    isinstance(a, dict)
                    and a.get("backend") == "npcap"
                    and not a.get("virtual")
                    and a.get("name")
                ):
                    return str(a["name"])
            return ""

        def _missing_physical_npcap_err() -> tuple[str, str, str, str]:
            if not is_admin:
                return (
                    "",
                    "",
                    "permission_denied_admin_required",
                    "当前非管理员权限下 Npcap 无法枚举物理网卡（仅可见回环适配器）；"
                    "请切换为「自动 / ETW 全网卡」或以管理员身份运行本程序后再使用 Npcap",
                )
            return (
                "",
                "",
                "npcap_unavailable",
                "Npcap 未检测到可用的非虚拟物理网卡，建议切换为「自动 / ETW 全网卡」或检查 Npcap 驱动",
            )

        if self._mode == "etw":
            if not etw_ready:
                return "", "", "npcap_unavailable", "系统缺少 Windows 原生 ETW 组件（ndiscap.sys），建议切换 Npcap 或 OCR 模式"
            return "etw", self._explicit_if or "etw:all", "", ""

        if self._mode == "npcap":
            if not npcap_ready:
                return "", "", "npcap_unavailable", "未检测到 Npcap 驱动，请安装 Npcap 或切换为「自动 / ETW 全网卡」"
            phys_if = _pick_physical_npcap_iface()
            if not phys_if:
                return _missing_physical_npcap_err()
            return "npcap", phys_if, "", ""

        if self._mode == "if":
            iface = self._explicit_if
            if not iface:
                return "", "", "error", f"无效的抓包接口配置: {self.uri}"
            if iface.lower().startswith("etw:"):
                if not etw_ready:
                    return "", "", "npcap_unavailable", "系统缺少 Windows 原生 ETW 组件（ndiscap.sys），无法使用 etw 接口"
                return "etw", iface, "", ""
            if not npcap_ready:
                return "", "", "npcap_unavailable", "未检测到 Npcap 驱动，无法打开指定 Npcap 网卡接口"
            # 允许传入网卡友好名（如 WLAN）映射到对应 \Device\NPF_...
            for a in adapters:
                if isinstance(a, dict) and a.get("backend") == "npcap":
                    if str(a.get("desc") or "").strip().lower() == iface.lower() and a.get("name"):
                        iface = str(a["name"])
                        break
            return "npcap", iface, "", ""

        # auto 或 passive_legacy
        if self._mode == "passive_legacy" and self._explicit_if == "loopback":
            if npcap_ready:
                for a in adapters:
                    if isinstance(a, dict) and "loopback" in str(a.get("name") or "").lower():
                        return "npcap", str(a["name"]), "", ""
                phys_if = _pick_physical_npcap_iface()
                if phys_if:
                    return "npcap", phys_if, "", ""
                return _missing_physical_npcap_err()
            if etw_ready:
                return "etw", "etw:all", "", ""
            return "", "", "npcap_unavailable", "未检测到可用的 Npcap 或 Windows 原生 ETW（ndiscap.sys）抓包后端，建议切换 OCR 模式"

        if rec_backend == "etw" and etw_ready:
            return "etw", rec_if or "etw:all", "", ""
        if rec_backend == "npcap" and npcap_ready:
            phys_if = rec_if if (rec_if and not rec_if.lower().startswith("etw:")) else _pick_physical_npcap_iface()
            if phys_if:
                return "npcap", phys_if, "", ""
        if etw_ready:
            return "etw", "etw:all", "", ""
        if npcap_ready:
            phys_if = _pick_physical_npcap_iface()
            if phys_if:
                return "npcap", phys_if, "", ""
            return _missing_physical_npcap_err()
        return "", "", "npcap_unavailable", "未检测到可用的 Npcap 或 Windows 原生 ETW（ndiscap.sys）抓包后端，建议切换 OCR 模式"

    def _build_capture_command(self, cap_exe: Path, backend: str, iface_arg: str, direct_mode: bool) -> list[str]:
        bpf = ports_to_bpf_filter(self._ports_spec)
        cap_args = [
            "-q",
            "--backend",
            backend,
            "--ports",
            self._ports_spec,
            "-i",
            iface_arg,
            "-f",
            bpf,
            "-w",
            str(self._pcap_path),
            "--stop-file",
            str(self._stop_path),
            "--status-file",
            str(self._status_path),
            "--log-file",
            str(self._log_path),
            "--tag",
            "stronghold-live",
            "--loopback",
            "auto",
            "--proxy-proc",
            self._proxy_proc or "Arknights.exe",
        ]
        if direct_mode:
            return [str(cap_exe), *cap_args]
        return [str(cap_exe), "--elevate", *cap_args]

    def _init_stream_decoders(self) -> bool:
        if self._pcap_path is None:
            return False
        if self._tail_reader is not None and self._proto_decoder is not None:
            return True
        try:
            if self._tail_reader_cls is not None and self._decoder_cls is not None:
                reader_cls = self._tail_reader_cls
                dec_cls = self._decoder_cls
            else:
                from .stronghold_proto import PcapngTailReader, StrongholdBinaryDecoder

                reader_cls = self._tail_reader_cls or PcapngTailReader
                dec_cls = self._decoder_cls or StrongholdBinaryDecoder
            self._tail_reader = reader_cls(self._pcap_path)
            if self._decoder_cls is None and self._session_dir is not None:
                cache_path = self._session_dir.parent / "flow_context_cache.json"
                self._proto_decoder = dec_cls(mapper=self.mapper, context_cache_path=cache_path)
            else:
                self._proto_decoder = dec_cls(mapper=self.mapper)
            return True
        except Exception as exc:
            self._state = "error"
            self._last_error = f"加载卫戍协议解码模块 stronghold_proto 失败: {exc}"
            self._fallback_recommended = True
            return False

    def unknown_ids_summary(self) -> dict[str, list[Any]]:
        """返回底层卫戍协议解码器当前累计检出的表外未知 ID 汇总（无未知 ID 时为空字典）。"""
        dec = self._proto_decoder
        if dec is not None and hasattr(dec, "get_unknown_ids_summary"):
            try:
                return dict(dec.get_unknown_ids_summary())
            except Exception:
                return {}
        return {}

    def enemy_buff_summary(self) -> dict[str, Any]:
        """返回底层卫戍协议解码器当前回合检出的全局敌人强化词条汇总（无词条时为空字典）。"""
        dec = self._proto_decoder
        if dec is not None and getattr(dec, "enemy_buff_summary", None):
            try:
                return dict(dec.enemy_buff_summary)
            except Exception:
                return {}
        return {}

    def capturer_runtime_info(self) -> dict[str, Any]:
        """返回当前原生抓包器的后端、网卡、运行状态、会话目录、未知 ID 与敌人强化词条诊断摘要。"""
        dec = self._proto_decoder
        eff_ids = list(getattr(dec, "active_enemy_effects", ()) or ()) if dec is not None else []
        return {
            "backend": self._resolved_backend,
            "iface": self._resolved_if,
            "status": str(self._last_cap_status.get("status") or "").strip().lower(),
            "detail": str(self._last_cap_status.get("detail") or "").strip(),
            "session_dir": str(self._session_dir or ""),
            "direct_mode": bool(self._direct_mode),
            "unknown_ids": self.unknown_ids_summary(),
            "enemy_effects": eff_ids,
            "enemy_buff_summary": self.enemy_buff_summary(),
        }

    def _record_permission_error(self, message: str) -> None:
        self._last_permission_error = message
        if self._perm_error_first_mono <= 0.0:
            self._perm_error_first_mono = self._clock_fn()

    def _clear_permission_error(self) -> None:
        self._last_permission_error = ""
        self._perm_error_first_mono = 0.0

    def _read_status_file(self) -> dict[str, Any]:
        if self._status_path is None or not self._status_path.is_file():
            return {}
        try:
            raw = self._status_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").strip()
            self._clear_permission_error()
            if not raw:
                return {}
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except PermissionError as exc:
            self._record_permission_error(f"无权读取原生抓包器状态文件（{self._status_path}）: {exc}")
            return {}
        except Exception:
            return {}

    def _read_proc_stderr(self, proc: Any) -> str:
        stream = getattr(proc, "stderr", None)
        if stream is None:
            return ""
        try:
            raw = stream.read()
            if isinstance(raw, bytes):
                try:
                    return raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    return raw.decode("gb18030", errors="replace").strip()
            return str(raw or "").strip()
        except Exception:
            return ""

    def _has_session_stop_request(self) -> bool:
        """仅在检测到停止或正常退出时鉴别是否确有本会话主动停止请求。"""
        if self._closing:
            return True
        if self._stop_path is not None and self._stop_path.is_file():
            return True
        marker_path = self._stop_request_path
        if marker_path is None or self._stop_path is None or not self._session_token or not marker_path.is_file():
            return False
        try:
            doc = json.loads(marker_path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").strip() or "{}")
        except Exception:
            return False
        return (
            isinstance(doc, dict)
            and _norm_fs_path(doc.get("stop_file") or "") == _norm_fs_path(self._stop_path)
            and str(doc.get("session_token") or "").strip() == self._session_token
        )

    def _unregister(self) -> None:
        if self._stop_path is None or not self._session_token:
            return
        _unregister_active_live_capture(
            self._stop_path, debug_dir=self._registry_debug_dir, session_token=self._session_token
        )

    def _apply_proc_nonzero_exit(self, proc: Any, rc: int, stderr_txt: str | None = None) -> None:
        """统一处理已确认非零退出的本地进程（仅在 poll() 返回非零后调用，不读取活进程 stderr）。"""
        err_txt = self._read_proc_stderr(proc) if stderr_txt is None else stderr_txt
        if not self._direct_mode:
            if rc == 1223 or "uac_cancelled" in err_txt.lower() or "cancel" in err_txt.lower():
                self._state = "permission_denied_admin_required"
                self._last_error = "管理员授权（UAC）已取消，无法启动底层纯被动抓包；可重试或切换 OCR 模式"
            else:
                self._state = "permission_denied_admin_required"
                self._last_error = f"管理员提权拉起抓包器失败（exit={rc}）：{err_txt or '请右键以管理员身份运行'}"
        else:
            self._state = "error"
            self._last_error = err_txt or f"抓包进程异常退出（exit={rc}）"
        self._fallback_recommended = True
        self._unregister()

    def _mark_stopped(self) -> None:
        self._closing = True
        if self._state not in ("permission_denied_admin_required", "npcap_unavailable", "error"):
            self._state = "stopped"
            self._last_error = ""
            self._fallback_recommended = False
        self._unregister()

    def _refresh_capturer_health(self) -> None:
        st_doc = self._read_status_file()
        if st_doc:
            self._last_cap_status = st_doc
            cap_state = str(st_doc.get("status") or "").strip().lower()
            cap_detail = str(st_doc.get("detail") or "").strip()
            if cap_state == "error":
                self._state = "error"
                self._last_error = cap_detail or "原生抓包器返回运行错误"
                self._fallback_recommended = True
                self._unregister()
                return
            if cap_state == "stopped":
                if self._state in ("permission_denied_admin_required", "npcap_unavailable", "error"):
                    return
                if self._has_session_stop_request():
                    if self._proc is not None:
                        rc_now = self._proc.poll()
                        if rc_now is not None:
                            proc_now = self._proc
                            self._proc = None
                            if rc_now != 0:
                                self._apply_proc_nonzero_exit(proc_now, rc_now)
                                return
                    self._mark_stopped()
                    return
                self._state = "error"
                self._last_error = f"原生抓包进程提前退出: {cap_detail or '未知原因'}"
                self._fallback_recommended = True
                self._unregister()
                return
            if cap_state == "running" and self._state == "idle":
                self._state = "listening"
                self._fallback_recommended = False

        if (
            self._last_permission_error
            and not self._closing
            and self._state == "listening"
            and self._perm_error_first_mono > 0.0
            and (self._clock_fn() - self._perm_error_first_mono) > 3.0
        ):
            self._state = "error"
            self._last_error = f"{self._last_permission_error}（请检查目录 ACL 权限或以管理员身份运行，亦可切换 OCR 模式）"
            self._fallback_recommended = True
            self._unregister()
            return

        proc = self._proc
        if proc is None:
            if (
                not self._direct_mode
                and not self._closing
                and not self._last_cap_status
                and self._elevated_ready_mono > 0.0
                and (self._clock_fn() - self._elevated_ready_mono) > 15.0
                and self._state == "listening"
                and self._packets_seen == 0
            ):
                self._state = "error"
                if self._last_permission_error:
                    self._last_error = f"{self._last_permission_error}（请检查目录 ACL 权限或以管理员身份运行，亦可切换 OCR 模式）"
                else:
                    self._last_error = "提权抓包进程未写出状态文件（可能被安全软件拦截），建议切换 OCR 模式"
                self._fallback_recommended = True
                self._unregister()
            return
        rc = proc.poll()
        if rc is None:
            return
        stderr_txt = self._read_proc_stderr(proc)
        self._proc = None

        if not self._direct_mode:
            # --elevate 启动器：exit 0 表示 UAC 已通过并已拉起提权抓包进程，从此时刻起算 15 秒状态文件宽限期；
            # 1223/非 0 表示取消或提权失败
            if rc == 0:
                self._elevated_ready_mono = self._clock_fn()
                return
            self._apply_proc_nonzero_exit(proc, rc, stderr_txt=stderr_txt)
            return
        else:
            # 直接运行模式：子进程退出
            final_doc = self._read_status_file()
            final_detail = ""
            if final_doc:
                self._last_cap_status = final_doc
                final_detail = str(final_doc.get("detail") or "").strip()
                if str(final_doc.get("status") or "").lower() == "error":
                    self._state = "error"
                    self._last_error = str(final_detail or stderr_txt or f"抓包进程退出（exit={rc}）")
                    self._fallback_recommended = True
                    self._unregister()
                    return
            if rc != 0:
                self._apply_proc_nonzero_exit(proc, rc, stderr_txt=stderr_txt)
            elif self._has_session_stop_request():
                self._mark_stopped()
            else:
                self._state = "error"
                self._last_error = f"原生抓包进程提前退出: {final_detail or stderr_txt or '未知原因'}"
                self._fallback_recommended = True
                self._unregister()

    def open(self) -> None:
        if self._opened or self._closing:
            return
        self._opened = True

        # 兼容既有 passive:// 契约：非提权模式先严格检查显式权限/驱动探针
        if self._scheme == "passive" and not self._allow_elevate:
            if not self._is_admin_fn():
                self._state = "permission_denied_admin_required"
                self._last_error = (
                    "纯被动网卡旁路抓包（passive://）需要管理员权限；"
                    "建议使用免填端口 live://auto（支持 UAC 提权）或回退 OCR 模式"
                )
                self._fallback_recommended = True
                return
            if self._mode != "etw" and not self._has_npcap_fn():
                self._state = "npcap_unavailable"
                self._last_error = (
                    "未检测到 Npcap 或 WinDivert 只读旁路驱动，无法开启网卡级旁路抓包；"
                    "建议改用 live://etw（Windows 原生免驱动）或切换回放/OCR 模式"
                )
                self._fallback_recommended = True
                return

        probe = self._run_probe()
        cap_exe_str = str(probe.get("capturer_path") or "").strip()
        cap_exe = Path(cap_exe_str) if cap_exe_str else find_native_capturer(self._capturer_path)
        if not bool(probe.get("capturer_ready", cap_exe is not None)) or cap_exe is None:
            self._state = "npcap_unavailable"
            self._last_error = "未检测到内置原生抓包组件 stronghold_cap.exe，建议检查安装目录或切换 OCR 模式"
            self._fallback_recommended = True
            return

        is_admin = bool(probe.get("is_admin")) if self._explicit_is_admin_fn is None else bool(self._is_admin_fn())
        # Only the explicitly selected Npcap backend may use the installed driver's
        # non-admin access policy. Automatic detection and ETW retain the UAC flow.
        standard_npcap = (
            not is_admin and self._scheme == "live" and self._mode == "npcap"
            and npcap_allows_standard_access()
        )
        if not is_admin and not standard_npcap and not self._allow_elevate:
            self._state = "permission_denied_admin_required"
            self._last_error = "当前进程非管理员权限且未允许 UAC 提权，无法启动底层纯被动抓包"
            self._fallback_recommended = True
            return

        backend, iface_arg, resolve_err, resolve_detail = self._resolve_backend_and_iface(probe, is_admin=is_admin)
        if resolve_err:
            self._state = resolve_err
            self._last_error = resolve_detail or (
                "未检测到可用的 Npcap 或 Windows 原生 ETW（ndiscap.sys）抓包后端，建议切换 OCR 模式"
                if resolve_err == "npcap_unavailable"
                else f"无效的抓包接口配置: {self.uri}"
            )
            self._fallback_recommended = True
            return

        self._resolved_backend = backend
        self._resolved_if = iface_arg
        self._proxy_proc = str(probe.get("proxy_proc") or "Arknights.exe").strip() or "Arknights.exe"

        if self._custom_session_dir is not None:
            sdir = self._custom_session_dir
            sdir.mkdir(parents=True, exist_ok=True)
        else:
            sdir = _create_live_capture_session_dir(self._registry_debug_dir)
        self._clear_permission_error()
        self._session_dir = sdir
        self._session_token = secrets.token_hex(8)
        self._pcap_path = sdir / "battle.pcapng"
        self._status_path = sdir / "live-status.json"
        self._stop_path = sdir / "live.stop"
        self._stop_request_path = _stop_request_marker_path(self._stop_path)
        self._log_path = sdir / "live-capture.log"
        for stale in (self._stop_path, self._stop_request_path):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

        if not self._init_stream_decoders():
            return

        try:
            direct_mode = is_admin or (standard_npcap and backend == "npcap")
            cmd = self._build_capture_command(cap_exe, backend, iface_arg, direct_mode)
        except ValueError as exc:
            self._state = "error"
            self._last_error = f"抓包参数校验失败: {exc}"
            self._fallback_recommended = True
            return

        self._direct_mode = direct_mode
        self._closing = False
        self._started_mono = self._clock_fn()
        self._elevated_ready_mono = 0.0
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = self._popen_fn(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._state = "error"
            self._last_error = f"拉起原生抓包器失败: {exc}"
            self._fallback_recommended = True
            return

        _register_active_live_capture(
            self._stop_path,
            self._status_path,
            session_dir=self._session_dir,
            debug_dir=self._registry_debug_dir,
            session_token=self._session_token,
        )
        self._state = "listening"
        self._fallback_recommended = False
        self._last_error = ""
        # 快速检查是否立即 UAC 取消或报错退出
        self._refresh_capturer_health()

    def roster_diagnostics(self) -> dict[str, int]:
        """Payload segments on the active direct battle connection. Never expose addresses or data."""
        tracker = getattr(self._proto_decoder, "flow_tracker", None)
        return {
            "tx": self._roster_tx, "rx": self._roster_rx, "decode_errors": self._decode_errors,
            "resyncs": getattr(tracker, "roster_resyncs", 0),
        }

    def _count_battle_segment(self, seg: Any) -> None:
        tracker = getattr(self._proto_decoder, "flow_tracker", None)
        if tracker is None or not hasattr(tracker, "classify_segment"):
            return
        role = tracker.classify_segment(seg)
        if not role or role[0] != "battle":
            return
        tx = role[1] == "c2s"
        key = ((seg.src, seg.sport, seg.dst, seg.dport) if tx
               else (seg.dst, seg.dport, seg.src, seg.sport))
        if key != self._roster_flow or seg.flags & 2:
            self._roster_flow = key
            self._roster_tx = self._roster_rx = self._decode_errors = 0
        if seg.payload:
            if tx:
                self._roster_tx += 1
            else:
                self._roster_rx += 1

    def _drain_pcap_once(self) -> list[PacketEvent]:
        if self._tail_reader is None or self._proto_decoder is None:
            return []
        try:
            segments = self._tail_reader.poll_tcp_segments()
        except PermissionError as exc:
            self._record_permission_error(f"无权读取实时抓包流（{self._pcap_path}）: {exc}")
            return []
        except Exception:
            return []
        reader_perm_err = str(getattr(self._tail_reader, "last_permission_error", "") or "").strip()
        if reader_perm_err:
            self._record_permission_error(reader_perm_err)
        elif segments:
            self._clear_permission_error()
        if not segments:
            return []
        events: list[PacketEvent] = []
        for seg in segments:
            self._packets_seen += 1
            raw_len = len(getattr(seg, "payload", b"") or b"")
            self._count_battle_segment(seg)
            try:
                decoded = self._proto_decoder.feed_tcp_segment(seg)
            except Exception:
                self._decode_errors += 1
                continue
            for kind, payload, ev_ts in decoded or ():
                norm_payload = self.mapper.normalize_payload(kind, payload)
                self._seq += 1
                self._plaintext_events += 1
                self._state = "active_plaintext"
                self._fallback_recommended = False
                events.append(
                    PacketEvent(
                        seq=self._seq,
                        ts=float(ev_ts) if ev_ts is not None else time.time(),
                        kind=str(kind),
                        payload=norm_payload,
                        raw_bytes_len=raw_len,
                        confidence=1.0,
                    )
                )
        return events

    def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
        if not self._opened and not self._closing:
            self.open()
        self._refresh_capturer_health()
        if self._closing or self._state in ("permission_denied_admin_required", "npcap_unavailable", "error", "stopped"):
            return []

        events = self._drain_pcap_once()
        if events or timeout <= 0.0:
            return events

        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            self._refresh_capturer_health()
            if self._closing or self._state in ("permission_denied_admin_required", "npcap_unavailable", "error", "stopped"):
                return []
            events = self._drain_pcap_once()
            if events:
                return events
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            time.sleep(min(0.04, rem))
        return []

    def is_eof(self) -> bool:
        return self._closing or self._state == "stopped"

    def close(self) -> None:
        was_opened = self._opened
        already_closing = self._closing
        self._closing = True
        if was_opened and not already_closing and self._stop_path is not None and self._session_dir is not None and self._session_dir.is_dir():
            _signal_stop_file(self._stop_path, session_token=self._session_token)

        # 等待原生抓包器收到 stop-file 并落盘停稳
        if self._status_path is not None and was_opened:
            deadline = time.monotonic() + 1.2
            while time.monotonic() < deadline:
                st = self._read_status_file()
                st_name = str(st.get("status") or "").lower()
                if st_name == "error":
                    self._last_cap_status = st
                    self._state = "error"
                    self._last_error = str(st.get("detail") or "原生抓包器返回运行错误")
                    self._fallback_recommended = True
                if st_name in ("stopped", "error"):
                    break
                if self._direct_mode and self._proc is not None and self._proc.poll() is not None:
                    break
                if not st and (self._proc is None or self._proc.poll() is not None):
                    break
                time.sleep(0.05)

        proc = self._proc
        self._proc = None
        if proc is not None:
            rc_before = proc.poll()
            if rc_before is None:
                try:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                        try:
                            proc.wait(timeout=0.5)
                        except Exception:
                            pass
                except Exception:
                    pass
            elif rc_before != 0 and self._state not in ("permission_denied_admin_required", "npcap_unavailable", "error"):
                self._apply_proc_nonzero_exit(proc, rc_before)
            stderr_s = getattr(proc, "stderr", None)
            if stderr_s is not None and hasattr(stderr_s, "close"):
                try:
                    stderr_s.close()
                except Exception:
                    pass

        if self._session_dir is not None and not self._keep_session_files:
            try:
                shutil.rmtree(self._session_dir, ignore_errors=True)
            except Exception:
                pass
        self._tail_reader = None
        self._proto_decoder = None
        self._roster_flow = None
        self._roster_tx = self._roster_rx = self._decode_errors = 0
        self._opened = False
        self._mark_stopped()

    def status(self) -> PacketIngestStatus:
        return PacketIngestStatus(
            state=self._state,
            source_kind=self.source_kind,
            packets_seen=self._packets_seen,
            plaintext_events=self._plaintext_events,
            encrypted_packets=self._encrypted_packets,
            last_error=self._last_error,
            fallback_recommended=self._fallback_recommended,
            unknown_ids=self.unknown_ids_summary(),
        )


def create_packet_source(
    uri: str = "",
    *,
    mapper: StrongholdCatalogMapper | None = None,
    is_admin_fn: Callable[[], bool] | None = None,
    has_npcap_fn: Callable[[], bool] | None = None,
    has_etw_fn: Callable[[], bool] | None = None,
    capturer_path: str | Path | None = None,
    allow_elevate: bool | None = None,
) -> PacketSource:
    """根据 URI 协议前缀构造对应的纯被动抓包/回放数据源。"""
    raw = str(uri or "").strip()
    low = raw.lower()
    if low.startswith("replay://") or (raw and low.endswith(".jsonl") and "://" not in low):
        return JsonlReplaySource(raw, mapper=mapper)
    if low.startswith("pcap://") or (raw and (low.endswith(".pcap") or low.endswith(".pcapng")) and "://" not in low):
        return PcapReplaySource(raw, mapper=mapper)
    if low.startswith("live://") or low.startswith("passive://"):
        return PassiveSocketSnifferSource(
            raw,
            mapper=mapper,
            is_admin_fn=is_admin_fn,
            has_npcap_fn=has_npcap_fn,
            has_etw_fn=has_etw_fn,
            capturer_path=capturer_path,
            allow_elevate=allow_elevate,
        )
    return LocalPlaintextBridgeSource(raw, mapper=mapper)


# ── 零注入静态 + 运行期自检 ──────────────────────────────────────────────────

def audit_passive_capture_safety(extra_paths: tuple[Path, ...] = ()) -> dict[str, Any]:
    """
    静态 AST + 文本扫描 + 已加载模块自检，确保抓包层、协议解码层与快速状态机绝对不含任何
    进程注入、远程线程、API Hook 或进程内存读写调用。
    """
    agent_dir = Path(__file__).resolve().parent
    targets: list[Path] = [agent_dir / "packet_capture.py"]
    for extra_name in ("packet_fast.py", "stronghold_proto.py"):
        ep_std = agent_dir / extra_name
        if ep_std.is_file():
            targets.append(ep_std)
    for ep in extra_paths:
        p = Path(ep)
        if p.is_file() and p not in targets:
            targets.append(p)

    violations: list[str] = []
    checked_files: list[str] = []
    forbidden_set = set(FORBIDDEN_INJECTION_SYMBOLS)

    for fp in targets:
        checked_files.append(str(fp))
        src = fp.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(fp))
        except SyntaxError as exc:
            violations.append(f"{fp.name}: 语法错误 {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden_set or alias.name in forbidden_set:
                        violations.append(f"{fp.name}: 禁止导入 {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in forbidden_set:
                    violations.append(f"{fp.name}: 禁止从 {node.module} 导入")
                for alias in node.names:
                    if alias.name in forbidden_set:
                        violations.append(f"{fp.name}: 禁止导入符号 {alias.name}")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden_set:
                    violations.append(f"{fp.name}: 禁止属性访问 {node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in forbidden_set:
                    violations.append(f"{fp.name}: 禁止引用符号 {node.id}")

    # 运行期已加载模块符号检查
    for mod_name in ("frida", "pymem"):
        if mod_name in sys.modules:
            violations.append(f"sys.modules 包含禁止模块: {mod_name}")

    # 校验本模块当前命名空间不存在禁止符号
    mod_self = sys.modules.get(__name__)
    if mod_self is not None:
        for attr_name, attr_val in inspect.getmembers(mod_self):
            if attr_name in forbidden_set:
                violations.append(f"{__name__} 暴露禁止符号: {attr_name}")
            if inspect.ismodule(attr_val) and getattr(attr_val, "__name__", "") in forbidden_set:
                violations.append(f"{__name__} 绑定禁止模块: {attr_val.__name__}")

    return {
        "safe": len(violations) == 0,
        "checked_files": checked_files,
        "violations": violations,
    }
