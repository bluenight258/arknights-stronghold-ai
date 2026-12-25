"""
===============================================================================
抓包快速模式专用状态机与操作流水线（packet_fast.py）
===============================================================================
架构定位：
  1. 用抓包驱动决策。实机遇到卡价冲突或未稳定的晋升牌面时，先用画面复核。
  2. 仅实机托管在回执超时且有明确查证目标时使用详情 OCR。通过后继续以抓包为准，
     不覆盖名册或合成回执。只读、回放和演练不触发点查。
  3. 完整投影至 `StrongholdAgentController` 权威账本（`board_unit_records`、`board_unit_meta`、
     `occupied_board_cells`、`summon_board_cells`、`live_bench_slots`、`live_bench_meta`、
     `_inspected_equip_cache`、`match_*` 等）与 `OnnxStrongholdBrain` / `AlphaArkBrain`，
     并原子落盘 `ai_memory_state.json`，确保战前预测、手操建议、前端沙盘与悬浮窗完全对齐；
  4. 提供三大运行生命周期：
       - `run_check_or_dry`：单次报文回放校验 / 只读单步推演（零触控）；
       - `run_advisor_loop`：玩家全程手操持续旁路监听（零触控实时刷新预测与建议）；
       - `execute_rest_turn_packet_fast` / `run_auto_loop`：专用抓包快速托管（发手势后等待
         `action_ack` 或下一状态增量，超时复核仍不确定或遇不可读数据时停手）。
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

from .actions import AutoInputStopped, InputChannelError, NativeMaaActions
from .drag_shop import wait_for_drawer
from . import classic_shop
from .board_swap import select_next_board_reposition_move
from .alphaark_policy import AlphaArkOfferFull, AlphaArkPriceMismatch
from .alphaark_sim_rerank import format_layout_rerank_note
from .battle_calibration import BattleCalibrationLedger, calibration_state_digest
from .geometry import PixelPoint, shop_upgrade_center
from .packet_receipts import PendingReceipt
from .packet_capture import (
    PacketEvent,
    PacketIngestStatus,
    PacketSource,
    StrongholdCatalogMapper,
)
from .vision import (
    BenchSlotReading,
    DetailPanelReading,
    EquipSlotReading,
    LiveScreenState,
    ShopSlotReading,
)

# 与 stronghold_rl_ai/env.py 保持严格一致的动作常量
ACT_BUY_START = 0
ACT_UPGRADE = 6
ACT_REFRESH = 7
ACT_FREEZE = 8
ACT_SELL_START = 9
ACT_EQUIP_DPS = 19
ACT_EQUIP_TANK = 20
ACT_SELL_EQUIP = 21
ACT_END_BALANCED = 22
ACT_END_FRONTPUSH = 23
ACT_END_TURTLE = 24
ACT_PICK_STRAT_START = 25
ACT_PLACE_START = 28
BOARD_COLS = 7
BOARD_TILE_COUNT = 28
SHOP_SLOTS = 6


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return None

_UNREADABLE_STATES: frozenset[str] = frozenset(
    {
        "encrypted_tls_unreadable",
        "unsupported_binary_protocol",
        "permission_denied_admin_required",
        "npcap_unavailable",
        "error",
    }
)

_UNSUPPORTED_VERSION_REASON_CODE = "unsupported_version_entry"
_FORBIDDEN_EQUIPS: frozenset[str] = frozenset({"投机骰子"})


def _is_unsupported_version_error(exc: BaseException) -> bool:
    """识别新版本表外条目异常（AlphaArkUnsupportedEntryError 或携带 unsupported_version_entry 原因码）。"""
    if str(getattr(exc, "reason_code", "") or "").strip() == _UNSUPPORTED_VERSION_REASON_CODE:
        return True
    return type(exc).__name__ == "AlphaArkUnsupportedEntryError"


def _to_plain_dict(obj: Any) -> Any:
    if obj is None:
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, dict):
        return dict(obj)
    return obj


@dataclass
class PacketFastTrace:
    """抓包快速模式运行期不变量追踪计数（供自动化测试严格断言）。"""

    confirm_view_clicks: int = 0        # 超时复核时的详情查询次数
    post_action_verify_calls: int = 0   # 超时复核次数
    ocr_calls: int = 0                  # 复核过程中交给识图的帧数
    ocr_receipts_confirmed: int = 0     # 经画面核实完成的操作，不计为网络回执
    ocr_assisted_acks: int = 0          # 查名完成后才收到真实回执，单独统计
    ocr_unchanged_skips: int = 0         # 两帧确认商店未变，本回合屏蔽该操作
    packet_events_processed: int = 0
    actions_executed: int = 0
    action_acks_received: int = 0
    ack_timeouts: int = 0
    snapshots_saved: int = 0
    advisor_updates: int = 0
    degraded_reason: str = ""


@dataclass
class PacketMatchState:
    """由纯被动抓包事件增量维护的权威对局状态。"""

    width: int = 1280
    height: int = 720
    theme: str = "terminal"
    ui_scale: float = 1.0
    mode_id: str | None = None
    my_seat: int | None = None
    round_num: int | None = None
    is_rest_phase: bool = False
    is_ready: bool = False
    is_battle: bool = False
    is_question_round: bool = False
    in_promo_pick: bool = False
    shop_expanded: bool = True
    roster_known: bool = True

    decision_active: bool = False
    decision_event_id: str | None = None
    decision_options: list[str] = field(default_factory=list)
    decision_picked: dict[int, int] = field(default_factory=dict)
    decision_order: list[int] = field(default_factory=list)
    decision_turn_seq: int = 0
    decision_current_seat: int | None = None
    decision_turn_deadline_s: int | None = None
    decision_phase_deadline_s: int | None = None
    decision_seq: int = 0
    last_decision_my_pick_opt: int | None = None

    money: int | None = None
    level: int | None = None
    hp: int | None = None
    upgrade_cost: int | None = None
    refresh_cost: int | None = None
    free_refreshes: int = 0
    frozen: bool | None = None
    remaining_deploy: int | None = None
    deploy_cap: int | None = None
    hand_full: bool = False
    shop_capacity: int | None = None

    map_id: str = ""
    strategy_id: str = ""
    banned_core: set[str] = field(default_factory=set)
    banned_add: set[str] = field(default_factory=set)
    banned_core_known: bool = False
    banned_add_known: bool = False
    covenant_layers: dict[str, int] = field(default_factory=dict)
    covenant_layers_known: bool = False
    wave_enemy_key: str | None = None
    wave_enemies: list[dict[str, Any]] = field(default_factory=list)
    enemy_effects: list[str] = field(default_factory=list)
    enemy_buff_summary: dict[str, Any] = field(default_factory=dict)

    shop_cards: dict[int, dict[str, Any]] = field(default_factory=dict)
    board_units: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    summon_board_cells: dict[tuple[int, int], str] = field(default_factory=dict)
    bench_units: dict[int, dict[str, Any]] = field(default_factory=dict)
    equip_bag: dict[int, dict[str, Any]] = field(default_factory=dict)

    last_seq: int = 0
    last_ts: float = 0.0
    last_ack_seq: int = 0
    last_ack_action: str = ""
    last_battle_result: dict[str, Any] | None = None
    last_reward_info: dict[str, Any] | None = None
    match_epoch: int = 0
    strategy_explicit_in_match: bool = False
    strategy_update_seq: int = 0
    banned_core_seq: int = 0
    banned_add_seq: int = 0
    round_started_mono: float | None = field(default=None, repr=False, compare=False)
    is_spectating: bool = False

    @property
    def is_coop_mode(self) -> bool:
        return bool(self.mode_id and str(self.mode_id).startswith("mode_multi_"))

    @property
    def decision_available_options(self) -> list[tuple[int, str]]:
        return [
            (idx, str(oid))
            for idx, oid in enumerate(self.decision_options)
            if idx not in self.decision_picked and str(oid or "").strip()
        ]

    @property
    def is_my_decision_turn(self) -> bool:
        if not self.decision_active or self.is_spectating or self.last_decision_my_pick_opt is not None:
            return False
        if not self.is_coop_mode and (self.mode_id or len(self.decision_order) <= 1):
            return True
        seat = self.decision_current_seat
        if seat is None and self.decision_turn_seq < len(self.decision_order):
            seat = self.decision_order[self.decision_turn_seq]
        return self.my_seat is not None and seat == self.my_seat and self.my_seat not in self.decision_picked.values()

    def clear_decision_state(self) -> None:
        self.decision_active = False
        self.decision_event_id = None
        self.decision_options.clear()
        self.decision_picked.clear()
        self.decision_order.clear()
        self.decision_turn_seq = 0
        self.decision_current_seat = None
        self.decision_turn_deadline_s = None
        self.decision_phase_deadline_s = None
        self.last_decision_my_pick_opt = None

    def reset_for_new_match(self) -> None:
        """新一局开始（msg=300、开局前禁池 802/prematch 或回合由 >=2 回落至 R1）时清空上一局局内与跨局状态，
        保留 strategy_id 供自动连打沿用（仅复位本局显式下发标记），防止地图/禁用/层数/棋盘/过期回执串局污染，
        并将 roster_known 复位为 False 以保持名册缺失保护。"""
        self.match_epoch += 1
        self.is_spectating = False
        self.mode_id = None
        self.my_seat = None
        self.round_num = None
        self.round_started_mono = None
        self.is_rest_phase = False
        self.is_ready = False
        self.is_battle = False
        self.is_question_round = False
        self.in_promo_pick = False
        self.shop_expanded = True
        self.roster_known = False
        self.clear_decision_state()
        self.decision_seq = 0
        self.money = None
        self.level = None
        self.hp = None
        self.upgrade_cost = None
        self.refresh_cost = None
        self.free_refreshes = 0
        self.frozen = None
        self.remaining_deploy = None
        self.deploy_cap = None
        self.hand_full = False
        self.shop_capacity = None
        self.map_id = ""
        self.strategy_explicit_in_match = False
        self.banned_core.clear()
        self.banned_add.clear()
        self.banned_core_known = False
        self.banned_add_known = False
        self.banned_core_seq += 1
        self.banned_add_seq += 1
        self.covenant_layers.clear()
        self.covenant_layers_known = True
        self.wave_enemy_key = None
        self.wave_enemies.clear()
        self.enemy_effects.clear()
        self.enemy_buff_summary.clear()
        self.shop_cards.clear()
        self.board_units.clear()
        self.summon_board_cells.clear()
        self.bench_units.clear()
        self.equip_bag.clear()
        self.last_ack_seq = 0
        self.last_ack_action = ""
        self.last_battle_result = None
        self.last_reward_info = None

    def _apply_shop_list(self, cards: list[dict[str, Any]], *, replace: bool = True) -> None:
        if replace:
            self.shop_cards.clear()
        for idx, raw in enumerate(cards):
            if not isinstance(raw, dict):
                continue
            slot = _safe_int(raw.get("slot", idx))
            if slot is None or not 0 <= slot < SHOP_SLOTS:
                continue
            nm = str(raw.get("name") or "").strip()
            bought = bool(raw.get("bought", False)) or not nm
            kind = str(raw.get("kind") or "operator").strip().lower()
            if kind not in ("operator", "equipment"):
                kind = "operator"
            price_val = _safe_int(raw.get("price", raw.get("cost")))
            self.shop_cards[slot] = {
                "slot": slot,
                "name": "" if bought else nm,
                "kind": kind,
                "bought": bought,
                "price": price_val,
            }

    def _apply_board_list(self, units: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.board_units.clear()
            self.summon_board_cells.clear()
        for u in units:
            if not isinstance(u, dict):
                continue
            col = _safe_int(u.get("col"))
            row = _safe_int(u.get("row"))
            if (col is None or row is None) and isinstance(u.get("cell"), (list, tuple)) and len(u["cell"]) >= 2:
                col = _safe_int(u["cell"][0])
                row = _safe_int(u["cell"][1])
            if col is None or row is None or not (0 <= col <= 6 and 0 <= row <= 3):
                continue
            cell = (col, row)
            if u.get("removed"):
                self.board_units.pop(cell, None)
                self.summon_board_cells.pop(cell, None)
                continue
            nm = str(u.get("name") or "").strip()
            if not nm:
                self.board_units.pop(cell, None)
                self.summon_board_cells.pop(cell, None)
                continue
            if bool(u.get("is_summon", False)):
                self.board_units.pop(cell, None)
                self.summon_board_cells[cell] = nm
                continue
            self.summon_board_cells.pop(cell, None)
            eq_items: list[dict[str, Any]] = []
            for it in (u.get("equip_items") or u.get("equips") or ()):
                if isinstance(it, dict):
                    en = str(it.get("name") or "").strip()
                    if en:
                        eq_items.append({"name": en, "elite": bool(it.get("elite", False))})
                else:
                    en = str(it or "").strip()
                    if en:
                        eq_items.append({"name": en, "elite": False})
            max_eq = 6 if nm == "暴躁铁皮" else 2
            self.board_units[cell] = {
                "name": nm,
                "elite": bool(u.get("elite", False)),
                "facing": str(u.get("facing") or "right").lower(),
                "equips": [x["name"] for x in eq_items[:max_eq]],
                "equip_items": eq_items[:max_eq],
            }

    def _apply_bench_list(self, slots: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.bench_units.clear()
        for idx, b in enumerate(slots):
            if not isinstance(b, dict):
                continue
            slot = _safe_int(b.get("slot", idx))
            if slot is None or not 0 <= slot < 10:
                continue
            nm = str(b.get("name") or "").strip()
            occ = bool(b.get("occupied", bool(nm))) and bool(nm)
            if not occ:
                self.bench_units.pop(slot, None)
                continue
            eq_items: list[dict[str, Any]] = []
            for it in (b.get("equip_items") or b.get("equips") or ()):
                if isinstance(it, dict):
                    en = str(it.get("name") or "").strip()
                    if en:
                        eq_items.append({"name": en, "elite": bool(it.get("elite", False))})
                else:
                    en = str(it or "").strip()
                    if en:
                        eq_items.append({"name": en, "elite": False})
            max_eq = 6 if nm == "暴躁铁皮" else 2
            self.bench_units[slot] = {
                "slot": slot,
                "name": nm,
                "elite": bool(b.get("elite", False)),
                "equips": [x["name"] for x in eq_items[:max_eq]],
                "equip_items": eq_items[:max_eq],
                "is_summon": bool(b.get("is_summon", False)),
            }

    def _apply_equip_list(self, slots: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.equip_bag.clear()
        for idx, e in enumerate(slots):
            if not isinstance(e, dict):
                continue
            slot = _safe_int(e.get("slot", idx))
            if slot is None or not 0 <= slot < 5:
                continue
            nm = str(e.get("name") or "").strip()
            occ = bool(e.get("occupied", bool(nm))) and bool(nm)
            if not occ:
                self.equip_bag.pop(slot, None)
                continue
            self.equip_bag[slot] = {
                "slot": slot,
                "name": nm,
                "kind": "equipment",
                "elite": bool(e.get("elite", False)),
                "equip_role": str(e.get("equip_role") or "any"),
            }

    def _apply_scalars(self, p: dict[str, Any], *, allow_round_regress: bool = True) -> None:
        w_val = _safe_int(p.get("width"))
        if w_val is not None:
            self.width = max(320, w_val)
        h_val = _safe_int(p.get("height"))
        if h_val is not None:
            self.height = max(180, h_val)
        if "theme" in p and p["theme"]:
            self.theme = str(p["theme"])
        if "ui_scale" in p and p["ui_scale"] is not None:
            try:
                us = float(p["ui_scale"])
                if 0.5 <= us <= 2.0:
                    self.ui_scale = us
            except (TypeError, ValueError):
                pass
        raw_mode = p.get("mode_id")
        if raw_mode is not None:
            mode_str = str(raw_mode).strip()
            if mode_str:
                self.mode_id = mode_str
        seat_v = _safe_int(p.get("my_seat"))
        if seat_v is not None and 1 <= seat_v <= 4:
            self.my_seat = seat_v
        for field_name in ("round_num", "round"):
            if field_name in p and p[field_name] is not None:
                rv = _safe_int(p[field_name])
                if rv is not None:
                    clamped_r = max(1, min(15, rv))
                    if allow_round_regress or self.round_num is None or clamped_r >= self.round_num:
                        if clamped_r != self.round_num:
                            self.round_started_mono = time.monotonic()
                        self.round_num = clamped_r
                    break
        for bname, attr in (
            ("is_rest_phase", "is_rest_phase"),
            ("is_ready", "is_ready"),
            ("is_battle", "is_battle"),
            ("is_question_round", "is_question_round"),
            ("in_promo_pick", "in_promo_pick"),
            ("shop_expanded", "shop_expanded"),
            ("hand_full", "hand_full"),
            ("roster_known", "roster_known"),
        ):
            bv = _safe_bool(p.get(bname))
            if bv is not None:
                setattr(self, attr, bv)
        frozen_v = _safe_bool(p.get("frozen"))
        if frozen_v is not None:
            self.frozen = frozen_v
        mv = _safe_int(p.get("money"))
        if mv is not None:
            self.money = max(0, mv)
        lv = _safe_int(p.get("level"))
        if lv is not None:
            new_lv = max(1, min(6, lv))
            if self.level != new_lv and "shop_capacity" not in p:
                self.shop_capacity = 4 if new_lv == 1 else (5 if new_lv < 4 else 6)
            self.level = new_lv
        hv = _safe_int(p.get("hp"))
        if hv is not None:
            self.hp = max(0, hv)
        uv = _safe_int(p.get("upgrade_cost"))
        if uv is not None:
            self.upgrade_cost = max(0, uv)
        rfv = _safe_int(p.get("refresh_cost"))
        if rfv is not None:
            self.refresh_cost = max(0, rfv)
        frv = _safe_int(p.get("free_refreshes"))
        if frv is not None:
            self.free_refreshes = max(0, frv)
        dcv = _safe_int(p.get("deploy_cap"))
        if dcv is not None:
            self.deploy_cap = max(1, dcv)
        rdv = _safe_int(p.get("remaining_deploy"))
        if rdv is not None:
            self.remaining_deploy = max(0, rdv)
        scv = _safe_int(p.get("shop_capacity"))
        if scv is not None:
            self.shop_capacity = scv
        if "map_id" in p and p["map_id"]:
            self.map_id = str(p["map_id"]).strip()
        if "strategy_id" in p and p["strategy_id"]:
            sid = str(p["strategy_id"]).strip()
            if sid:
                self.strategy_id = sid
                self.strategy_explicit_in_match = True
                self.strategy_update_seq += 1
        if "wave_enemy_key" in p and p["wave_enemy_key"] is not None:
            self.wave_enemy_key = str(p["wave_enemy_key"]).strip() or None
        if "wave_enemies" in p:
            raw_wave = p.get("wave_enemies")
            if isinstance(raw_wave, (list, tuple)):
                parsed_wave: list[dict[str, Any]] = []
                for item in raw_wave:
                    if not isinstance(item, dict):
                        continue
                    eid = str(item.get("id") or item.get("enemy") or "").strip()
                    try:
                        cnt = int(item.get("count") or 0)
                    except (TypeError, ValueError):
                        continue
                    if not eid or cnt <= 0:
                        continue
                    row = dict(item)
                    row["id"] = eid
                    row["count"] = cnt
                    parsed_wave.append(row)
                self.wave_enemies = parsed_wave
            elif raw_wave is None:
                self.wave_enemies = []
        if isinstance(p.get("banned_core"), (list, tuple, set)):
            self.banned_core = {str(x).strip() for x in p["banned_core"] if str(x).strip()}
            self.banned_core_known = True
            self.banned_core_seq += 1
        if isinstance(p.get("banned_add"), (list, tuple, set)):
            self.banned_add = {str(x).strip() for x in p["banned_add"] if str(x).strip()}
            self.banned_add_known = True
            self.banned_add_seq += 1
        if isinstance(p.get("covenant_layers"), dict):
            parsed_layers: dict[str, int] = {}
            for k, v in p["covenant_layers"].items():
                sk = str(k).strip()
                iv = _safe_int(v)
                if sk and iv is not None and iv > 0:
                    parsed_layers[sk] = iv
            self.covenant_layers = parsed_layers
            self.covenant_layers_known = True
        raw_enemy_effs = p.get("enemy_effects")
        if isinstance(raw_enemy_effs, (list, tuple)):
            parsed_effs = [str(x).strip() for x in raw_enemy_effs if str(x).strip()]
            if parsed_effs:
                self.enemy_effects = parsed_effs
        raw_enemy_sum = p.get("enemy_buff_summary")
        if isinstance(raw_enemy_sum, dict) and raw_enemy_sum:
            self.enemy_buff_summary = dict(raw_enemy_sum)
            if not raw_enemy_effs and isinstance(raw_enemy_sum.get("effect_ids"), (list, tuple)):
                sum_effs = [str(x).strip() for x in raw_enemy_sum["effect_ids"] if str(x).strip()]
                if sum_effs:
                    self.enemy_effects = sum_effs

    def apply_event(self, ev: PacketEvent) -> None:
        self.last_seq = max(self.last_seq, int(ev.seq))
        self.last_ts = float(ev.ts)
        p = ev.payload or {}
        kind = str(ev.kind or "").strip()
        prev_round = self.round_num

        incoming_round = _safe_int(p.get("round_num", p.get("round")))
        clamped_incoming = max(1, min(15, incoming_round)) if incoming_round is not None else None
        is_new_match = (
            (p.get("source_msg") == 300)
            or (
                kind == "ban_sync"
                and (p.get("source_msg") == 802 or p.get("source") == "prematch")
                and (self.is_spectating or (prev_round is not None and prev_round >= 2))
            )
            or (
                kind == "round_sync"
                and incoming_round == 1
                and (
                    (prev_round is not None and prev_round >= 2)
                    or (self.is_spectating and p.get("is_spectating") is not True)
                )
            )
            or (
                self.is_spectating
                and p.get("is_spectating") is not True
                and str(p.get("mode_id") or "").startswith("mode_single_")
            )
        )
        if is_new_match:
            self.reset_for_new_match()
            prev_round = None

        if kind == "round_sync" and p.get("is_spectating") is True:
            self.is_spectating = True
            self._apply_scalars(p)
            self.is_rest_phase = self.is_ready = self.is_battle = False
            self.in_promo_pick = self.is_question_round = self.roster_known = False
            self.clear_decision_state()
            return
        if self.is_spectating:
            # 迟到的交易回执或队友的局部同步不能恢复控制权。
            if (kind not in ("round_sync", "battle_start", "battle_result")
                    or p.get("source_msg") != 302 or p.get("my_seat") != self.my_seat
                    or (prev_round and incoming_round and incoming_round < prev_round)
                    or (self.hp == 0 and (_safe_int(p.get("hp")) or 0) <= 0)):
                return
            self.is_spectating = False

        # 迟到的旧轮战报（如 R2 battle_start 后才到达的 R1 msg=311）：绝不污染当前回合号、阶段与任何标量，仅保留上轮战报记录
        if (
            kind == "battle_result"
            and prev_round is not None
            and clamped_incoming is not None
            and clamped_incoming < prev_round
        ):
            prev_res_round = (
                _safe_int(self.last_battle_result.get("round_num", self.last_battle_result.get("round")))
                if isinstance(self.last_battle_result, dict)
                else None
            )
            if prev_res_round is None or clamped_incoming >= prev_res_round:
                self.last_battle_result = dict(p)
            return

        prev_board_count = len(self.board_units)
        prev_deploy_cap = self.deploy_cap
        explicit_remaining_deploy = _safe_int(p.get("remaining_deploy")) is not None

        # 切入新回合时先使上一回合敌人强化词条与汇总同时失效，再应用本帧新字段；同回合内缺字段增量绝不误清空
        if (
            not is_new_match
            and kind != "battle_result"
            and prev_round is not None
            and clamped_incoming is not None
            and clamped_incoming != prev_round
        ):
            self.wave_enemy_key = None
            self.wave_enemies.clear()
            self.enemy_effects.clear()
            self.enemy_buff_summary.clear()

        self._apply_scalars(p, allow_round_regress=(kind != "battle_result"))

        if kind == "round_sync":
            dec_phase = _safe_bool(p.get("is_decision_phase"))
            if "is_rest_phase" not in p:
                self.is_rest_phase = False if dec_phase is True else True
            if "is_battle" not in p:
                self.is_battle = False
            if "is_ready" not in p:
                self.is_ready = False
            if dec_phase is True:
                raw_opts = p.get("decision_options")
                if isinstance(raw_opts, (list, tuple)) and raw_opts:
                    clean_opts = [str(x).strip() for x in raw_opts if str(x).strip()]
                    if clean_opts:
                        self.decision_active = True
                        self.decision_event_id = str(p.get("decision_event_id") or "").strip() or None
                        self.decision_options = clean_opts
                        raw_picked = p.get("decision_picked")
                        if isinstance(raw_picked, dict):
                            self.decision_picked = {
                                int(k): int(v)
                                for k, v in raw_picked.items()
                                if _safe_int(k) is not None and _safe_int(v) is not None
                            }
                        else:
                            self.decision_picked = {}
                        raw_order = p.get("decision_order")
                        if isinstance(raw_order, (list, tuple)):
                            self.decision_order = [int(x) for x in raw_order if _safe_int(x) is not None]
                        else:
                            self.decision_order = []
                        t_seq = _safe_int(p.get("decision_turn_seq"))
                        self.decision_turn_seq = max(0, t_seq) if t_seq is not None else 0
                        self.decision_current_seat = _safe_int(p.get("decision_current_seat"))
                        self.decision_turn_deadline_s = _safe_int(p.get("decision_turn_deadline_s"))
                        self.decision_phase_deadline_s = _safe_int(p.get("decision_phase_deadline_s"))
                        self.last_decision_my_pick_opt = None
                        if self.my_seat is not None:
                            for oi, st_seat in self.decision_picked.items():
                                if st_seat == self.my_seat:
                                    self.last_decision_my_pick_opt = oi
                                    break
                        self.decision_seq += 1
            elif dec_phase is False:
                if self.decision_active or self.decision_options:
                    self.clear_decision_state()
                    self.decision_seq += 1
            # 仅切入新回合时默认商店自动展开；同回合内 s2c:306（如收起商店穿拟态物质触发三选一）不得覆写当前收起态
            if "shop_expanded" not in p and prev_round != self.round_num:
                self.shop_expanded = True
            if isinstance(p.get("shop_cards"), list):
                self._apply_shop_list(p["shop_cards"], replace=True)
            if isinstance(p.get("units"), list):
                self._apply_board_list(p["units"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("bench"), list):
                self._apply_bench_list(p["bench"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("equip_bag"), list):
                self._apply_equip_list(p["equip_bag"], incremental=bool(p.get("incremental", False)))

        elif kind == "decision_pick":
            if "decision_event_id" in p and p.get("decision_event_id") is not None:
                ev_str = str(p.get("decision_event_id") or "").strip()
                if ev_str:
                    self.decision_event_id = ev_str
            if isinstance(p.get("decision_options"), (list, tuple)) and p.get("decision_options"):
                clean_opts = [str(x).strip() for x in p["decision_options"] if str(x).strip()]
                if clean_opts:
                    self.decision_options = clean_opts
            if isinstance(p.get("decision_order"), (list, tuple)) and p.get("decision_order"):
                self.decision_order = [int(x) for x in p["decision_order"] if _safe_int(x) is not None]
            if isinstance(p.get("decision_picked"), dict):
                self.decision_picked = {
                    int(k): int(v)
                    for k, v in p["decision_picked"].items()
                    if _safe_int(k) is not None and _safe_int(v) is not None
                }
            seat_v = _safe_int(p.get("seat"))
            opt_v = _safe_int(p.get("opt_idx"))
            if seat_v is not None and opt_v is not None:
                self.decision_picked[opt_v] = seat_v
            t_seq = _safe_int(p.get("decision_turn_seq", p.get("turn_seq")))
            if t_seq is not None:
                self.decision_turn_seq = max(self.decision_turn_seq, t_seq)
            if "decision_current_seat" in p:
                self.decision_current_seat = _safe_int(p.get("decision_current_seat"))
            elif self.decision_order:
                if self.decision_turn_seq < len(self.decision_order):
                    self.decision_current_seat = self.decision_order[self.decision_turn_seq]
                else:
                    self.decision_current_seat = None
            t_dl = _safe_int(p.get("decision_turn_deadline_s", p.get("next_deadline_epoch_s")))
            if t_dl is not None:
                self.decision_turn_deadline_s = t_dl
            p_dl = _safe_int(p.get("decision_phase_deadline_s"))
            if p_dl is not None:
                self.decision_phase_deadline_s = p_dl
            if seat_v is not None and opt_v is not None:
                if (self.my_seat is not None and seat_v == self.my_seat) or (
                    not self.is_coop_mode and len(self.decision_order) <= 1
                ):
                    self.last_decision_my_pick_opt = opt_v
            completed = _safe_bool(p.get("decision_completed"))
            if completed is None and self.decision_order and self.decision_turn_seq >= len(self.decision_order):
                completed = True
            if completed:
                self.decision_active = False
            self.decision_seq += 1

        elif kind == "decision_submit":
            pass  # 静默记录 c2s:331，不破坏既有状态机与回执逻辑

        elif kind == "shop_sync":
            # Restocking (including 人事部记录) changes slots, not the local
            # drawer. An explicit shop_expanded flag was already applied above.
            if isinstance(p.get("shop_cards"), list):
                self._apply_shop_list(p["shop_cards"], replace=bool(p.get("replace", True)))

        elif kind == "board_sync":
            if isinstance(p.get("units"), list):
                self._apply_board_list(p["units"], incremental=bool(p.get("incremental", False)))

        elif kind == "bench_sync":
            if isinstance(p.get("bench"), list):
                self._apply_bench_list(p["bench"], incremental=bool(p.get("incremental", False)))

        elif kind == "equip_sync":
            if isinstance(p.get("equip_bag"), list):
                self._apply_equip_list(p["equip_bag"], incremental=bool(p.get("incremental", False)))

        elif kind == "ban_sync":
            pass  # 已由 _apply_scalars 处理 banned_core / banned_add / map_id

        elif kind == "strategy_pick":
            pass  # 已由 _apply_scalars 处理 strategy_id / hp

        elif kind == "reward_pick":
            self.last_reward_info = dict(p)

        elif kind == "battle_start":
            self.is_battle = True
            self.is_rest_phase = False
            self.is_ready = True
            if self.decision_active or self.decision_options:
                self.clear_decision_state()
                self.decision_seq += 1

        elif kind == "battle_result":
            self.is_battle = False
            self.is_ready = False
            self.last_battle_result = dict(p)

        elif kind == "action_ack":
            self.last_ack_seq = int(ev.seq)
            self.last_ack_action = str(p.get("action") or p.get("acked_action") or p.get("kind") or "")
            if isinstance(p.get("shop_cards"), list):
                self._apply_shop_list(p["shop_cards"], replace=bool(p.get("replace_shop", False)))
            if isinstance(p.get("units"), list):
                self._apply_board_list(p["units"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("bench"), list):
                self._apply_bench_list(p["bench"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("equip_bag"), list):
                self._apply_equip_list(p["equip_bag"], incremental=bool(p.get("incremental", False)))

        # 未显式传入 remaining_deploy 且已知 deploy_cap 时，首次推导或场上非召唤数量/部署上限变化均按最新状态重算；无关事件保留原值
        if self.deploy_cap is not None and not explicit_remaining_deploy:
            if (
                self.remaining_deploy is None
                or len(self.board_units) != prev_board_count
                or self.deploy_cap != prev_deploy_cap
            ):
                self.remaining_deploy = max(0, int(self.deploy_cap) - len(self.board_units))
        if self.shop_capacity is None and self.level is not None:
            self.shop_capacity = 4 if self.level == 1 else (5 if self.level < 4 else 6)

    def to_live_screen_state(self, geo: Any = None, *, ui_scale: float | None = None) -> LiveScreenState:
        if ui_scale is None:
            ui_scale = self.ui_scale
        w, h = self.width, self.height
        shop_cards: dict[int, ShopSlotReading] = {}
        shop_visuals: dict[int, dict[str, Any]] = {}
        sold_slots: list[int] = []
        for s in range(SHOP_SLOTS):
            rec = self.shop_cards.get(s)
            if rec is None:
                continue
            bought = bool(rec.get("bought", False)) or not str(rec.get("name") or "")
            if bought:
                sold_slots.append(s)
            tap_pt: tuple[int, int] | None = None
            norm_r: list[float] | None = None
            if geo is not None:
                try:
                    tp = geo.shop_card_tap(s, w, h, k=ui_scale, theme=self.theme)
                    tap_pt = (tp.x, tp.y)
                    norm_r = geo.shop_card_norm_rect(s, w, h, k=ui_scale, theme=self.theme)
                except Exception:
                    pass
            card = ShopSlotReading(
                slot=s,
                name="" if bought else str(rec["name"]),
                kind=str(rec.get("kind") or "operator"),
                bought=bought,
                tap_point=tap_pt,
                price=rec.get("price"),
                confidence=1.0,
                norm_rect=norm_r,
                uncertain=False,
                inspect_status="confirmed" if not bought else "none",
            )
            shop_cards[s] = card
            shop_visuals[s] = {
                "slot": s,
                "name": card.name,
                "kind": card.kind,
                "confidence": 1.0,
                "uncertain": False,
                "inspect_status": card.inspect_status,
                "norm_rect": norm_r,
            }

        eff_lv = int(self.level or 1)
        eff_width = int(self.shop_capacity or (4 if eff_lv == 1 else (5 if eff_lv < 4 else 6)))
        eff_width = max(4, min(6, eff_width))
        if not self.in_promo_pick and self.round_num is not None:
            for col_s in range(6 - eff_width, 6):
                if col_s not in shop_cards and col_s not in sold_slots:
                    sold_slots.append(col_s)

        upg_center = refresh_center = freeze_center = None
        if geo is not None:
            try:
                upg_center = shop_upgrade_center(geo, eff_width, w, h, k=ui_scale, theme=self.theme)
                rp = geo.refresh_btn(w, h, k=ui_scale)
                fp = geo.freeze_btn(w, h, k=ui_scale)
                refresh_center = (rp.x, rp.y)
                freeze_center = (fp.x, fp.y)
            except Exception:
                try:
                    up = geo.upgrade_btn_fallback(w, h, k=ui_scale)
                    rp = geo.refresh_btn(w, h, k=ui_scale)
                    fp = geo.freeze_btn(w, h, k=ui_scale)
                    upg_center = (up.x, up.y)
                    refresh_center = (rp.x, rp.y)
                    freeze_center = (fp.x, fp.y)
                except Exception:
                    pass

        return LiveScreenState(
            width=w,
            height=h,
            is_rest_phase=bool(self.is_rest_phase),
            is_ready=bool(self.is_ready),
            is_battle=bool(self.is_battle),
            shop_expanded=bool(self.shop_expanded),
            in_promo_pick=bool(self.in_promo_pick),
            round_num=self.round_num,
            money=self.money,
            level=self.level,
            upgrade_cost=self.upgrade_cost,
            refresh_cost=self.refresh_cost,
            free_refreshes=int(self.free_refreshes),
            frozen=self.frozen,
            remaining_deploy=self.remaining_deploy,
            hand_full=bool(self.hand_full or len(self.bench_units) >= 10),
            upgrade_pending=False,
            upgrade_button_center=upg_center,
            shop_cards=shop_cards,
            uncertain_shop_slots=[],
            sold_shop_slots=sold_slots,
            raw_banner=f"回合 {self.round_num}/15" if self.round_num else "",
            raw_ready="已就绪" if self.is_ready else "准备就绪",
            hp=self.hp,
            covenant_layers=dict(self.covenant_layers),
            is_question_round=bool(self.is_question_round),
            theme=self.theme,
            shop_slot_visuals=shop_visuals,
            wave_enemy_key=self.wave_enemy_key,
            wave_enemies=list(self.wave_enemies),
            refresh_button_center=refresh_center,
            freeze_button_center=freeze_center,
            shop_capacity=self.shop_capacity,
        )


def _action_label_from_id(action: int, brain: Any = None) -> str:
    if brain is not None and hasattr(brain, "action_name"):
        try:
            return str(brain.action_name(action))
        except Exception:
            pass
    if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
        return f"买入#{action - ACT_BUY_START}"
    if ACT_SELL_START <= action < ACT_SELL_START + 10:
        return f"卖出#{action - ACT_SELL_START}"
    if ACT_PICK_STRAT_START <= action < ACT_PICK_STRAT_START + 3:
        return f"选策#{action - ACT_PICK_STRAT_START}"
    if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
        r_p, c_p = divmod(action - ACT_PLACE_START, BOARD_COLS)
        return f"部署->({c_p},{r_p})"
    return {
        ACT_UPGRADE: "升级商店",
        ACT_REFRESH: "刷新商店",
        ACT_FREEZE: "冻结商店",
        ACT_EQUIP_DPS: "穿装(输出)",
        ACT_EQUIP_TANK: "穿装(承伤)",
        ACT_SELL_EQUIP: "售出装备",
        ACT_END_BALANCED: "结束回合(均衡)",
        ACT_END_FRONTPUSH: "结束回合(前压)",
        ACT_END_TURTLE: "结束回合(铁桶)",
    }.get(action, f"动作#{action}")


class PacketFastController:
    """
    抓包快速模式专用主控状态机：
      - 正常抓包回执不点查。仅实机托管超时后允许任务线程用详情 OCR 核验指定干员。
      - 实时合成 `LiveScreenState` 并投影至 `StrongholdAgentController` 账本与影子大脑；
      - 支持 `check` / `dry` / `advisor`（持续零触控监听）与 `single` / `auto`（ACK 门控操作执行）。
    """

    def __init__(
        self,
        source: PacketSource,
        owner: Any = None,
        brain: Any = None,
        *,
        actor: Any = None,
        advisor: Any = None,
        ack_timeout_sec: float = 2.5,
        poll_interval_sec: float = 0.1,
        mapper: StrongholdCatalogMapper | None = None,
        on_status: Callable[[str], None] | None = None,
    ):
        self.source = source
        self.owner = owner
        self.brain = brain
        self.actor = actor
        self.advisor = advisor
        self.ack_timeout_sec = max(0.05, float(ack_timeout_sec))
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.mapper = mapper or getattr(source, "mapper", None) or StrongholdCatalogMapper()
        self.on_status = on_status

        self.state = PacketMatchState()
        self.trace = PacketFastTrace()
        self.last_prediction: Any = None
        self.last_advice: Any = None
        self.last_live_state: LiveScreenState | None = None
        self._calibration_ledger = BattleCalibrationLedger.from_env()
        self._announced_status: set[str] = set()
        self._synced_mode_key: tuple[int, int, str] | None = None
        self._saved_coop_sample_keys: set[tuple[int, int | None, str]] = set()
        self._coop_locate_miss: tuple[tuple[int, int | None, str, int], float, bool] | None = None
        self._settled_round: int | None = None
        self._held_shop_actions: dict[int, tuple[int, int | None]] = {}
        self._viewport_synced_round: int | None = None
        self._receipt_context: Any = None
        self._shop_input_blocked = False
        self._last_probe_cancel_btn: tuple[int, int] | None = None
        self._win32_bench_frame: tuple[float, Any] | None = None
        # AlphaArk 终局站位每回合对每个已尝试过的棋盘只规划一次，防止外层暂停/等待循环
        # 在几套近优站位之间无限换位。
        self._alphaark_layout_seen: set[tuple[Any, ...]] = set()
        self._alphaark_layout_turn: tuple[int, int] | None = None
        self._last_deploy_paused: bool = False
        self._promo_sale_done_key: tuple[Any, ...] | None = None
        self._projected_state_id: int = id(self.state)
        self._projected_match_epoch: int = 0
        self._projected_round: int | None = None
        self._projected_had_board: bool = False
        self._projected_strategy_seq: int = 0
        self._projected_banned_core_seq: int = 0
        self._projected_banned_add_seq: int = 0
        init_owner_sid = (
            str(getattr(owner, "match_strategy_id", "") or "").strip() or None
            if owner is not None
            else None
        )
        self._owner_strategy_baseline: tuple[int, str | None] | None = (
            (id(owner), init_owner_sid) if owner is not None else None
        )

    def _emit_status(self, msg: str, on_status: Callable[[str], None] | None = None) -> None:
        cb = on_status if on_status is not None else self.on_status
        if cb is not None:
            try:
                cb(msg)
                return
            except Exception:
                pass
        try:
            print(msg, flush=True)
        except Exception:
            pass

    def _sync_play_mode_from_packet(
        self,
        owner: Any = None,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> str | None:
        """按协议 mode_id 自动同步单人/联机模式，按 (owner, match_epoch, mode_id) 去重防刷屏。"""
        eff_owner = owner if owner is not None else self.owner
        mode_id = str(self.state.mode_id or "").strip()
        if not mode_id or eff_owner is None or not hasattr(eff_owner, "set_play_mode"):
            return None
        if mode_id.startswith("mode_multi_"):
            target_mode = "coop"
        elif mode_id.startswith("mode_single_"):
            target_mode = "solo"
        else:
            return None
        dedup_key = (id(eff_owner), int(self.state.match_epoch), mode_id)
        if self._synced_mode_key == dedup_key:
            return target_mode
        try:
            eff_owner.set_play_mode(target_mode)
        except Exception:
            return None
        self._synced_mode_key = dedup_key
        if target_mode == "coop":
            msg = f"[抓包模式同步] 检测到联机模式 {mode_id}，自动切换为联机安全态（6选1 + 禁进单人盲点）"
        else:
            msg = f"[抓包模式同步] 检测到单人模式 {mode_id}，同步为单人模式"
        self._emit_status(msg, on_status=on_status)
        return target_mode

    def _sync_ui_scale(self, *, cfg: dict[str, Any] | None = None, owner: Any = None) -> float:
        raw_val: Any = None
        if isinstance(cfg, dict) and cfg.get("ui_scale") is not None:
            raw_val = cfg.get("ui_scale")
        elif owner is not None:
            raw_val = getattr(owner, "ui_scale", None)
            if raw_val is None:
                raw_val = getattr(owner, "_ui_scale", None)
        if raw_val is not None:
            try:
                us = float(raw_val)
                if 0.5 <= us <= 2.0:
                    self.state.ui_scale = us
            except (TypeError, ValueError):
                pass
        return float(self.state.ui_scale or 1.0)

    def seed_initial_map(self, map_id: str, force: bool = False) -> None:
        mid = str(map_id or "").strip()
        if not mid:
            return
        applied = False
        if force or not self.state.map_id:
            self.state.map_id = mid
            applied = True
        if self.owner is not None and (force or not getattr(self.owner, "match_map_id", None)):
            self.owner.match_map_id = mid
            applied = True
        if applied and self.brain is not None and hasattr(self.brain, "set_map"):
            env = getattr(self.brain, "env", None)
            maps = getattr(getattr(env, "catalog", None), "maps", None)
            if maps is None or mid in maps:
                try:
                    self.brain.set_map(mid)
                except Exception:
                    pass
        dec = getattr(self.source, "_decoder", None) or getattr(self.source, "decoder", None)
        if dec is not None and (force or not getattr(dec, "map_id", "")):
            try:
                dec.map_id = mid
            except Exception:
                pass

    def seed_initial_strategy(self, strategy_id: str, force: bool = False) -> None:
        sid = str(strategy_id or "").strip()
        if not sid:
            return
        applied = False
        if force or not self.state.strategy_id:
            self.state.strategy_id = sid
            self.state.strategy_update_seq += 1
            applied = True
        if self.owner is not None and (force or not getattr(self.owner, "match_strategy_id", None)):
            self.owner.match_strategy_id = sid
            applied = True
        if applied and self.brain is not None and hasattr(self.brain, "set_strategy"):
            try:
                self.brain.set_strategy(sid)
            except Exception:
                pass
        dec = getattr(self.source, "_decoder", None) or getattr(self.source, "decoder", None)
        if dec is not None and (force or not getattr(dec, "strategy_id", "")):
            try:
                dec.strategy_id = sid
            except Exception:
                pass

    def _poll_pending_memory_override(self) -> bool:
        owner = self.owner
        if owner is None or not callable(getattr(owner, "load_pending_memory_override", None)):
            return False
        try:
            res = owner.load_pending_memory_override()
        except Exception:
            return False
        if not isinstance(res, dict):
            return False
        raw_locked = getattr(owner, "_override_locked_fields", None)
        locked = set(raw_locked) if isinstance(raw_locked, (set, frozenset, list, tuple)) else set()
        if "map_id" in locked:
            mid = getattr(owner, "match_map_id", None)
            if isinstance(mid, str) and mid.strip():
                self.state.map_id = mid.strip()
        if "strategy_id" in locked:
            sid = getattr(owner, "match_strategy_id", None)
            if isinstance(sid, str) and sid.strip():
                self.state.strategy_id = sid.strip()
                self.state.strategy_update_seq += 1
        return True

    def _consume_events(self, events: list[PacketEvent]) -> int:
        for ev in events:
            p = ev.payload or {}
            # 上行 c2s:327 仅是客户端待确认请求，不得抢在服务端 s2c:328 之前污染权威棋盘/整备/装备状态。
            if (
                ev.kind in ("board_sync", "bench_sync", "equip_sync")
                and (p.get("source_dir") == "c2s" or p.get("source_msg") == 327)
            ):
                self.state.last_seq = max(self.state.last_seq, int(ev.seq))
                self.state.last_ts = float(ev.ts)
                self.trace.packet_events_processed += 1
                continue
            prev_epoch = self.state.match_epoch
            prev_battle = self.state.is_battle
            self.state.apply_event(ev)
            # 同一批可能包含开战、战报和多份血量同步。逐条处理才能保留中间状态。
            ledger = getattr(self, "_calibration_ledger", None)
            if ledger is not None:
                try:
                    if self.state.match_epoch != prev_epoch:
                        ledger.discard()
                    if self.state.is_battle and (not prev_battle or ev.kind == "battle_start"):
                        self._settle_battle_calibration(final=True)
                        if self.state.round_num is not None:
                            ledger.freeze(
                                match_epoch=self.state.match_epoch, round_num=self.state.round_num,
                                state_digest=calibration_state_digest(self.state),
                            )
                    elif ev.kind in ("battle_result", "round_sync"):
                        hp = (ev.payload or {}).get("hp") if ev.kind == "round_sync" else None
                        self._settle_battle_calibration(hp=hp)
                except Exception:
                    pass
            self.trace.packet_events_processed += 1
            if ev.kind == "action_ack":
                self.trace.action_acks_received += 1
            if self.state.mode_id:
                self._sync_play_mode_from_packet()
        return len(events)

    def _check_source_unreadable(self) -> PacketIngestStatus | None:
        st_pkt = self.source.status()
        if st_pkt.state in _UNREADABLE_STATES:
            self.trace.degraded_reason = st_pkt.state
            if self.owner is not None:
                self.owner._perception_mode = "packet_fast"
                self.owner._packet_status = asdict(st_pkt)
                self.owner._packet_trace = asdict(self.trace)
            return st_pkt
        return None

    def _get_advisor(self) -> Any:
        if self.advisor is not None:
            return self.advisor
        try:
            from .battle_advisor import BattleAdvisor

            self.advisor = BattleAdvisor()
            return self.advisor
        except Exception:
            return None

    def _build_placed_units(self, brain: Any) -> tuple[Any, ...]:
        if brain is None or not hasattr(brain, "env"):
            return ()
        env = brain.env
        catalog = getattr(env, "catalog", None)
        map_data = getattr(env, "map_data", None)
        if catalog is None or map_data is None:
            return ()
        try:
            from copy import copy as shallow_copy
            from combat_sim import PlacedUnit, compute_attack_cells
            from env import EquipInst, UnitInst
        except Exception:
            return ()

        entries: list[tuple[int, int, str, Any, Any]] = []
        built_units: list[Any] = []
        for (col, row), meta in sorted(self.state.board_units.items()):
            nm = str(meta.get("name") or "").strip()
            spec = catalog.operators.get(nm)
            tile = map_data.tiles.get((col, row))
            if spec is None or tile is None:
                continue
            unit = UnitInst(spec=spec, elite=bool(meta.get("elite", False)))
            max_eq = 6 if nm == "暴躁铁皮" else 2
            raw_equips = meta.get("equip_items") or meta.get("equips") or ()
            for eq_it in raw_equips:
                eq_nm = str(eq_it.get("name") or "").strip() if isinstance(eq_it, dict) else str(eq_it or "").strip()
                eq_sp = catalog.equipments.get(eq_nm)
                if eq_sp is not None and len(unit.equips) < max_eq:
                    eq_el = bool(eq_it.get("elite", False)) if isinstance(eq_it, dict) else False
                    unit.equips.append(EquipInst(spec=eq_sp, elite=eq_el))
            facing = str(meta.get("facing") or "right").lower()
            if facing not in ("left", "right", "up", "down"):
                facing = "right"
            built_units.append(unit)
            entries.append((col, row, facing, tile, unit))

        if not entries:
            return ()

        combat_specs: list[Any] | None = None
        if hasattr(env, "_build_buffed_combat_units"):
            try:
                view = shallow_copy(env)
                view.board = list(built_units)
                if self.state.covenant_layers or self.state.covenant_layers_known:
                    view.layers = {
                        str(k): int(v)
                        for k, v in self.state.covenant_layers.items()
                        if int(v or 0) > 0
                    }
                elif getattr(env, "layers", None) is not None:
                    view.layers = dict(env.layers)
                if self.state.strategy_id:
                    view.strategy_id = self.state.strategy_id
                if self.state.round_num is not None:
                    view.round_num = int(self.state.round_num)
                specs = view._build_buffed_combat_units()
                if isinstance(specs, list) and len(specs) == len(entries):
                    combat_specs = specs
            except Exception:
                combat_specs = None

        if combat_specs is None:
            combat_specs = [u.to_combat_spec() for u in built_units]

        placed: list[Any] = []
        for (col, row, facing, tile, _unit), cs in zip(entries, combat_specs):
            atk_cells = compute_attack_cells(col, row, cs.range_offsets, facing)
            sk_cells = (
                compute_attack_cells(col, row, cs.skill_range_offsets, facing)
                if cs.skill_range_offsets
                else frozenset()
            )
            placed.append(
                PlacedUnit(
                    unit=cs,
                    col=col,
                    row=row,
                    facing=facing,
                    is_high=tile.is_high,
                    attack_cells=atk_cells,
                    is_sealed_ground=tile.is_sealed_ground,
                    special_terrain=tile.special_terrain,
                    skill_attack_cells=sk_cells,
                )
            )
        return tuple(placed)

    def _sync_brain_from_state(
        self,
        st: LiveScreenState,
        owner: Any,
        brain: Any,
        *,
        new_match_projected: bool = False,
        apply_banned_core: bool | None = None,
        apply_banned_add: bool | None = None,
    ) -> None:
        if brain is None:
            return
        locked = set(getattr(brain, "_override_locked_fields", ()) or ())
        env = getattr(brain, "env", None)
        if apply_banned_core is None:
            apply_bc = (
                (self.state.banned_core_seq != self._projected_banned_core_seq) or new_match_projected
            ) and "banned_core" not in locked
        else:
            apply_bc = bool(apply_banned_core) and "banned_core" not in locked
        if apply_banned_add is None:
            apply_ba = (
                (self.state.banned_add_seq != self._projected_banned_add_seq) or new_match_projected
            ) and "banned_add" not in locked
        else:
            apply_ba = bool(apply_banned_add) and "banned_add" not in locked

        # 在 sync_live_state 触发跨局回合回退（begin_rest_turn）重置两类禁用前，预先保留当前两类禁用的实际有效值
        pre_brain_bc = set(getattr(brain, "_match_banned_core", set()) or set())
        pre_brain_ba = set(getattr(brain, "_match_banned_add", set()) or set())
        owner_bc = set(getattr(owner, "match_banned_core", set()) or set()) if owner is not None else set()
        owner_ba = set(getattr(owner, "match_banned_add", set()) or set()) if owner is not None else set()
        if "banned_core" in locked:
            eff_bc = pre_brain_bc or owner_bc
        elif apply_bc:
            eff_bc = set(self.state.banned_core)
        else:
            eff_bc = owner_bc if owner_bc else pre_brain_bc
        if "banned_add" in locked:
            eff_ba = pre_brain_ba or owner_ba
        elif apply_ba:
            eff_ba = set(self.state.banned_add)
        else:
            eff_ba = owner_ba if owner_ba else pre_brain_ba
        pre_brain_sid = str(getattr(env, "strategy_id", "") or "").strip() if env is not None else ""
        pre_brain_mid = str(getattr(getattr(env, "map_data", None), "map_id", "") or "").strip() if env is not None else ""
        eff_map_id = self.state.map_id or (
            str(getattr(owner, "match_map_id", "") or "").strip()
            if (owner is not None and not new_match_projected)
            else ""
        )

        if new_match_projected and hasattr(brain, "reset_for_new_match"):
            try:
                brain.reset_for_new_match()
            except Exception:
                pass
            env = getattr(brain, "env", None)
            if locked and hasattr(brain, "_override_locked_fields"):
                try:
                    brain._override_locked_fields.update(locked)
                except Exception:
                    pass
            if "map_id" in locked and pre_brain_mid and hasattr(brain, "set_map"):
                try:
                    brain.set_map(pre_brain_mid)
                except Exception:
                    pass
            if "strategy_id" in locked and pre_brain_sid and hasattr(brain, "set_strategy"):
                try:
                    brain.set_strategy(pre_brain_sid)
                except Exception:
                    pass

        if hasattr(brain, "sync_live_state"):
            # 抓包模式下商店卡面恒由协议确认（如收起商店穿「人事部记录」触发免刷时 st.shop_expanded=False），
            # 须以 shop_expanded=True 逻辑视图同步至影子商店 env.shop，避免与 AlphaArk._read_shop 失步死循环。
            st_sync = self._state_for_alphaark_observe(st)
            brain.sync_live_state(
                st_sync,
                map_id=(eff_map_id or None) if "map_id" not in locked else None,
                banned_core=set(self.state.banned_core) if apply_bc else None,
                banned_add=set(self.state.banned_add) if apply_ba else None,
            )
        if "strategy_id" not in locked:
            eff_sid = self.state.strategy_id or pre_brain_sid
            if eff_sid and hasattr(brain, "set_strategy"):
                try:
                    brain.set_strategy(eff_sid)
                except Exception:
                    pass
        if (
            eff_map_id
            and "map_id" not in locked
            and hasattr(brain, "set_map")
            and hasattr(brain, "env")
            and eff_map_id in brain.env.catalog.maps
        ):
            brain.set_map(eff_map_id)
        if hasattr(brain, "set_banned_covenants"):
            post_brain_bc = set(getattr(brain, "_match_banned_core", set()) or set())
            post_brain_ba = set(getattr(brain, "_match_banned_add", set()) or set())
            need_restore_bc = ("banned_core" not in locked) and (apply_bc or post_brain_bc != eff_bc)
            need_restore_ba = ("banned_add" not in locked) and (apply_ba or post_brain_ba != eff_ba)
            need_lock_guard_bc = ("banned_core" in locked) and (post_brain_bc != eff_bc)
            need_lock_guard_ba = ("banned_add" in locked) and (post_brain_ba != eff_ba)
            if need_restore_bc or need_restore_ba or need_lock_guard_bc or need_lock_guard_ba:
                use_bc = eff_bc if (need_restore_bc or need_lock_guard_bc) else post_brain_bc
                use_ba = eff_ba if (need_restore_ba or need_lock_guard_ba) else post_brain_ba
                brain.set_banned_covenants(use_bc, use_ba)
            if need_lock_guard_bc and hasattr(brain, "_match_banned_core"):
                if set(getattr(brain, "_match_banned_core", set()) or set()) != eff_bc:
                    brain._match_banned_core = set(eff_bc)
            if need_lock_guard_ba and hasattr(brain, "_match_banned_add"):
                if set(getattr(brain, "_match_banned_add", set()) or set()) != eff_ba:
                    brain._match_banned_add = set(eff_ba)
        if env is not None:
            if self.state.hp is not None and "hp" not in locked:
                env.hp = max(0, int(self.state.hp))
            if self.state.deploy_cap is not None and "deploy_cap" not in locked:
                cap_val = max(1, min(12, int(self.state.deploy_cap)))
                if hasattr(env, "_deploy_cap"):
                    env._deploy_cap = cap_val
                else:
                    try:
                        env.deploy_cap = cap_val
                    except AttributeError:
                        pass
            if (self.state.covenant_layers or self.state.covenant_layers_known) and "layers" not in locked:
                env.layers = {k: int(v) for k, v in self.state.covenant_layers.items() if int(v) > 0}

        # 非 AlphaArk 影子环境：对齐 board / bench / equip_bag
        if not getattr(brain, "is_alphaark", False) and env is not None:
            if hasattr(brain, "reconcile_shadow_board_from_live") and owner is not None:
                brain.reconcile_shadow_board_from_live(
                    owner.board_unit_records,
                    owner.board_unit_meta,
                    verified_empty=not bool(owner.board_unit_records),
                )
            if "bench" not in locked:
                try:
                    from env import EquipInst, UnitInst

                    new_bench = []
                    for _slot, bmeta in sorted(self.state.bench_units.items()):
                        if bmeta.get("is_summon"):
                            continue
                        sp = env.catalog.operators.get(str(bmeta.get("name") or ""))
                        if sp is None:
                            continue
                        bu = UnitInst(spec=sp, elite=bool(bmeta.get("elite", False)))
                        for eq_it in bmeta.get("equip_items") or ():
                            eq_nm = eq_it.get("name") if isinstance(eq_it, dict) else str(eq_it)
                            eq_sp = env.catalog.equipments.get(str(eq_nm or ""))
                            if eq_sp is not None and len(bu.equips) < 2:
                                bu.equips.append(
                                    EquipInst(
                                        spec=eq_sp,
                                        elite=bool(eq_it.get("elite", False)) if isinstance(eq_it, dict) else False,
                                    )
                                )
                        new_bench.append(bu)
                    env.bench = new_bench
                except Exception:
                    pass
            if "equip_bag" not in locked:
                try:
                    from env import EquipInst

                    new_bag = []
                    for _slot, emeta in sorted(self.state.equip_bag.items()):
                        eq_sp = env.catalog.equipments.get(str(emeta.get("name") or ""))
                        if eq_sp is not None:
                            new_bag.append(EquipInst(spec=eq_sp, elite=bool(emeta.get("elite", False))))
                    env.equip_bag = new_bag
                except Exception:
                    pass

    def _state_for_alphaark_observe(self, st: LiveScreenState) -> LiveScreenState:
        """
        抓包模式下商店卡面、余额与等级均来自置信度 1.0 的协议报文，不受客户端商店抽屉是否收起影响；
        当穿装避遮挡或棋盘拖拽导致视觉商店收起（st.shop_expanded=False）时，仅为 AlphaArk.observe
        视图构造 shop_expanded=True 副本，避免误触发 OCR 时代的「未确认商店展开状态」保护；
        实机手势仍严格读取原始 st.shop_expanded（商店操作前自动展开、棋盘/穿装使用真实收起态坐标）。
        """
        if (
            not st.shop_expanded
            and not st.in_promo_pick
            and self.state.roster_known
            and st.money is not None
            and st.level is not None
        ):
            return replace(st, shop_expanded=True)
        return st

    def _refresh_advisor(self, owner: Any, brain: Any, st: LiveScreenState) -> None:
        if not self.state.board_units:
            self.last_prediction = None
        advisor = self._get_advisor()
        if advisor is None or brain is None:
            return
        updated = False
        if self.state.board_units and hasattr(advisor, "predict_battle") and hasattr(brain, "env"):
            try:
                placed = self._build_placed_units(brain)
                if placed:
                    self.last_prediction = advisor.predict_battle(
                        brain.env,
                        placed,
                        wave_enemy_key=st.wave_enemy_key,
                        wave_enemies=st.wave_enemies,
                        enemy_effects=list(self.state.enemy_effects) if self.state.enemy_effects else None,
                        enemy_buff_summary=dict(self.state.enemy_buff_summary) if self.state.enemy_buff_summary else None,
                        live_state=self.state,
                    )
                    updated = updated or (self.last_prediction is not None)
                else:
                    self.last_prediction = None
            except Exception:
                # 顾问推理只读增强，绝不阻断抓包状态投影，也不因异常保留过期预测
                self.last_prediction = None
        if hasattr(advisor, "advise_hand_play") and st.round_num is not None:
            try:
                st_adv = self._state_for_alphaark_observe(st) if getattr(brain, "is_alphaark", False) else st
                self.last_advice = advisor.advise_hand_play(brain, owner, st_adv)
                updated = updated or (self.last_advice is not None)
            except Exception:
                self.last_advice = None
        if updated or self.last_prediction is not None or self.last_advice is not None:
            self.trace.advisor_updates += 1

    def _settle_battle_calibration(self, *, hp: Any = None, final: bool = False) -> None:
        ledger = getattr(self, "_calibration_ledger", None)
        result = self.state.last_battle_result
        if ledger is None or not isinstance(result, dict):
            return
        try:
            ledger.settle(
                match_epoch=self.state.match_epoch, result=result,
                observed_round=self.state.round_num, observed_hp=hp, final=final,
            )
        except Exception:
            # 统计失败不应中断实机输入。
            pass

    def _update_battle_calibration(self, st: LiveScreenState, *, refresh_advisor: bool) -> None:
        """战斗开始前冻结最终预测，战报到达后写回真实结果；失败时静默，不影响主流程。"""
        ledger = getattr(self, "_calibration_ledger", None)
        if ledger is None:
            return
        try:
            epoch = int(getattr(self.state, "match_epoch", 0) or 0)
            digest = calibration_state_digest(self.state)
            round_num = getattr(st, "round_num", None)
            if bool(getattr(st, "is_battle", False)):
                if round_num is not None:
                    ledger.freeze(match_epoch=epoch, round_num=int(round_num), state_digest=digest)
                return
            if (
                refresh_advisor
                and self.last_prediction is not None
                and round_num is not None
                and bool(getattr(st, "is_rest_phase", False) or getattr(st, "in_promo_pick", False))
            ):
                meta = {
                    "perception_mode": "packet_fast",
                    "engine": str(getattr(self.brain, "active_engine_name", type(self.brain).__name__) if self.brain is not None else ""),
                    "is_alphaark": bool(getattr(self.brain, "is_alphaark", False)),
                    "map_id": str(getattr(self.state, "map_id", "") or ""),
                    "hp": getattr(self.state, "hp", None),
                    "wave_enemy_key": getattr(self.state, "wave_enemy_key", None),
                }
                ledger.observe_prediction(
                    match_epoch=epoch,
                    round_num=int(round_num),
                    state_digest=digest,
                    prediction=self.last_prediction,
                    meta=meta,
                )
        except Exception:
            pass

    def _compute_mood(self, st: LiveScreenState) -> str:
        try:
            from .battle_advisor import compute_exusiai_mood

            return str(
                compute_exusiai_mood(
                    self.last_prediction,
                    round_num=int(st.round_num or 1),
                    is_battle=bool(st.is_battle),
                    has_units=bool(self.state.board_units),
                )
            )
        except Exception:
            if st.is_battle:
                return "battle"
            if self.last_prediction is not None:
                wp = float(getattr(self.last_prediction, "win_prob", 0.5))
                if wp >= 0.8:
                    return "victory"
                if wp < 0.45:
                    return "alert"
            return "idle"

    def project_to_controller(
        self,
        owner: Any = None,
        brain: Any = None,
        *,
        phase: str | None = None,
        save_snapshot: bool = True,
        refresh_advisor: bool = True,
        status_only: bool = False,
    ) -> LiveScreenState:
        """
        将 PacketMatchState 完整投影至 StrongholdAgentController（owner）权威账本与大脑，
        保障 AlphaArkBrain.observe、build_ai_memory_snapshot 与悬浮窗获得置信度 1.0 的全量实况。
        当 `status_only=True` 时仅同步抓包通道状态与快照，绝不覆写 owner 已有棋盘/整备/装备账本
        （防止抓包待命或 UAC 受限时清空 OCR 兜底已建立的场上记忆）。
        """
        eff_owner = owner if owner is not None else self.owner
        eff_brain = brain if brain is not None else self.brain
        self._sync_play_mode_from_packet(eff_owner)
        self._sync_ui_scale(owner=eff_owner)
        geo = getattr(eff_owner, "geo", None) if eff_owner is not None else None
        st = self.state.to_live_screen_state(geo=geo, ui_scale=self._actor_scale())
        if status_only:
            if eff_owner is not None:
                eff_owner._perception_mode = "packet_fast"
                eff_owner._packet_status = asdict(self.source.status())
                eff_owner._packet_trace = asdict(self.trace)
                if save_snapshot and hasattr(eff_owner, "_save_ai_memory_snapshot"):
                    eff_owner._save_ai_memory_snapshot(phase=phase or "抓包状态同步", min_interval=0.0)
                    self.trace.snapshots_saved += 1
            return st
        self.last_live_state = st
        if id(self.state) != self._projected_state_id:
            self._projected_state_id = id(self.state)
            self._projected_match_epoch = 0
            self._projected_round = None
            self._projected_had_board = False
            self._projected_strategy_seq = 0
            self._projected_banned_core_seq = 0
            self._projected_banned_add_seq = 0

        new_match_projected = self._projected_match_epoch != self.state.match_epoch
        has_board = bool(self.state.board_units)
        round_changed = st.round_num != self._projected_round
        board_cleared = self._projected_had_board and not has_board
        if new_match_projected:
            self._projected_match_epoch = self.state.match_epoch
            self._settled_round = None
            self._viewport_synced_round = None
            self._last_probe_cancel_btn = None
        if new_match_projected or round_changed:
            self._win32_bench_frame = None
            self.last_prediction = None
            self.last_advice = None
        elif not has_board:
            self.last_prediction = None
            if board_cleared:
                self.last_advice = None
        self._projected_round = st.round_num
        self._projected_had_board = has_board

        lock_src = eff_brain if eff_brain is not None else getattr(eff_owner, "_active_brain", None)
        locked = set(getattr(lock_src, "_override_locked_fields", ()) or ())
        has_new_bc = (self.state.banned_core_seq != self._projected_banned_core_seq) or new_match_projected
        has_new_ba = (self.state.banned_add_seq != self._projected_banned_add_seq) or new_match_projected
        apply_bc = has_new_bc and ("banned_core" not in locked)
        apply_ba = has_new_ba and ("banned_add" not in locked)

        if eff_owner is not None:
            # 1. 棋盘账本（真干员 + 召唤物）
            board_recs: dict[tuple[int, int], str] = {}
            board_meta: dict[tuple[int, int], dict[str, Any]] = {}
            for cell, meta in self.state.board_units.items():
                nm = str(meta["name"])
                board_recs[cell] = nm
                board_meta[cell] = {
                    "name": nm,
                    "elite": bool(meta.get("elite", False)),
                    "facing": str(meta.get("facing") or "right"),
                    "equips": list(meta.get("equips") or ()),
                    "equip_items": [dict(x) for x in (meta.get("equip_items") or ())],
                    "source": "packet_fast",
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                }
            eff_owner.board_unit_records = board_recs
            eff_owner.board_unit_meta = board_meta
            eff_owner.summon_board_cells = dict(self.state.summon_board_cells)
            eff_owner.occupied_board_cells = set(board_recs.keys()) | set(self.state.summon_board_cells.keys())

            # 2. 整备区账本
            bench_slots: list[tuple[int, str]] = []
            bench_meta: dict[int, dict[str, Any]] = {}
            bench_summons: dict[int, dict[str, Any]] = {}
            bench_occ: list[int] = []
            bench_readings: list[BenchSlotReading] = []
            for slot, bmeta in sorted(self.state.bench_units.items()):
                nm = str(bmeta["name"])
                bench_occ.append(slot)
                if bmeta.get("is_summon"):
                    bench_summons[slot] = {"name": nm, "owners": [], "position": "ALL"}
                    bench_meta[slot] = {
                        "name": nm,
                        "kind": "summon",
                        "is_summon": True,
                        "elite": None,
                        "equips": [],
                        "equip_items": [],
                        "source": "packet_fast",
                        "confidence": 1.0,
                        "uncertain": False,
                        "inspect_status": "confirmed",
                    }
                    continue
                bench_slots.append((slot, nm))
                bench_meta[slot] = {
                    "name": nm,
                    "elite": bool(bmeta.get("elite", False)),
                    "equips": list(bmeta.get("equips") or ()),
                    "equip_items": [dict(x) for x in (bmeta.get("equip_items") or ())],
                    "source": "packet_fast",
                    "confidence": 1.0,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                }
                bench_readings.append(
                    BenchSlotReading(
                        slot=slot,
                        occupied=True,
                        name=nm,
                        elite=1 if bmeta.get("elite") else 0,
                        confidence=1.0,
                        uncertain=False,
                        inspect_status="confirmed",
                    )
                )
            eff_owner.live_bench_slots = bench_slots
            eff_owner.live_bench_meta = bench_meta
            eff_owner.live_bench_summon_slots = bench_summons
            eff_owner._last_detected_bench_occ = bench_occ
            eff_owner._last_bench_readings = bench_readings

            # 3. 装备区账本
            eq_cache: dict[int, DetailPanelReading] = {}
            eq_status: dict[int, str] = {}
            eq_occ: list[int] = []
            eq_readings: list[EquipSlotReading] = []
            for slot, emeta in sorted(self.state.equip_bag.items()):
                nm = str(emeta["name"])
                role = str(emeta.get("equip_role") or "any")
                eq_occ.append(slot)
                eq_status[slot] = "confirmed"
                eq_cache[slot] = DetailPanelReading(
                    name=nm,
                    kind="equipment",
                    confidence=1.0,
                    equip_role=role,
                    raw_text=nm,
                    elite=1 if emeta.get("elite") else 0,
                    panel_opened=True,
                )
                eq_readings.append(
                    EquipSlotReading(
                        slot=slot,
                        occupied=True,
                        occluded=False,
                        name=nm,
                        kind="equipment",
                        equip_role=role,
                        confidence=1.0,
                        uncertain=False,
                        inspect_status="confirmed",
                    )
                )
            eff_owner._inspected_equip_cache = eq_cache
            eff_owner._equip_inspect_status = eq_status
            eff_owner._last_detected_equip_occ = eq_occ
            eff_owner._last_equip_readings = eq_readings

            # 4. 对局全局上下文（尊重手动覆盖锁；跨局保留策略供连打、单次清理上局地图/禁用及过期预测，普通缺字段增量不误清）
            if "map_id" not in locked:
                if self.state.map_id:
                    eff_owner.match_map_id = self.state.map_id
                elif new_match_projected:
                    eff_owner.match_map_id = None
            if "strategy_id" not in locked:
                cur_owner_sid = str(getattr(eff_owner, "match_strategy_id", "") or "").strip()
                has_unprojected_pkt_strategy = (
                    self.state.strategy_update_seq != self._projected_strategy_seq
                    and bool(self.state.strategy_id)
                )
                same_owner_baseline = (
                    self._owner_strategy_baseline is not None
                    and self._owner_strategy_baseline[0] == id(eff_owner)
                )
                prev_baseline_sid = (self._owner_strategy_baseline[1] or "") if same_owner_baseline else ""
                owner_changed_since_last = (
                    same_owner_baseline
                    and bool(cur_owner_sid)
                    and cur_owner_sid != prev_baseline_sid
                )
                if has_unprojected_pkt_strategy:
                    eff_owner.match_strategy_id = self.state.strategy_id
                    if new_match_projected and not self.state.strategy_explicit_in_match:
                        if hasattr(eff_owner, "_match_strategy_committed"):
                            eff_owner._match_strategy_committed = False
                elif owner_changed_since_last:
                    self.state.strategy_id = cur_owner_sid
                elif new_match_projected:
                    if hasattr(eff_owner, "_match_strategy_committed"):
                        eff_owner._match_strategy_committed = False
                    if self.state.strategy_id:
                        eff_owner.match_strategy_id = self.state.strategy_id
                    elif cur_owner_sid:
                        self.state.strategy_id = cur_owner_sid
                else:
                    if not cur_owner_sid and self.state.strategy_id:
                        eff_owner.match_strategy_id = self.state.strategy_id
                    elif cur_owner_sid and not self.state.strategy_id:
                        self.state.strategy_id = cur_owner_sid
                final_owner_sid = str(getattr(eff_owner, "match_strategy_id", "") or "").strip() or None
                self._owner_strategy_baseline = (id(eff_owner), final_owner_sid)
            if apply_bc:
                eff_owner.match_banned_core = set(self.state.banned_core)
            if apply_ba:
                eff_owner.match_banned_add = set(self.state.banned_add)
            if (self.state.covenant_layers or self.state.covenant_layers_known) and "layers" not in locked:
                eff_owner.match_layers = dict(self.state.covenant_layers)
            eff_owner.enemy_effects = list(self.state.enemy_effects)
            eff_owner.enemy_buff_summary = dict(self.state.enemy_buff_summary)
            eff_owner._last_live_state = st
            if st.round_num is not None:
                eff_owner._last_turn_round = int(st.round_num)
            elif new_match_projected:
                eff_owner._last_turn_round = 0
            if eff_brain is not None and hasattr(eff_owner, "_active_brain"):
                eff_owner._active_brain = eff_brain

        self._sync_brain_from_state(
            st,
            eff_owner,
            eff_brain,
            new_match_projected=new_match_projected,
            apply_banned_core=apply_bc,
            apply_banned_add=apply_ba,
        )
        if eff_owner is not None or eff_brain is not None:
            if "strategy_id" not in locked:
                self._projected_strategy_seq = self.state.strategy_update_seq
            if "banned_core" not in locked:
                self._projected_banned_core_seq = self.state.banned_core_seq
            if "banned_add" not in locked:
                self._projected_banned_add_seq = self.state.banned_add_seq

        if eff_owner is not None:
            if eff_brain is not None and hasattr(eff_brain, "env") and self.state.board_units:
                try:
                    eff_owner._last_planned_units = self._build_placed_units(eff_brain)
                except Exception:
                    pass
            elif not self.state.board_units:
                eff_owner._last_planned_units = ()
            if refresh_advisor:
                self._refresh_advisor(eff_owner, eff_brain, st)
            eff_owner._perception_mode = "packet_fast"
            eff_owner._packet_status = asdict(self.source.status())
            eff_owner._packet_trace = asdict(self.trace)
            eff_owner._last_battle_prediction = _to_plain_dict(self.last_prediction)
            eff_owner._last_hand_advice = _to_plain_dict(self.last_advice)
            eff_owner._exusiai_mood = self._compute_mood(st)
            if save_snapshot and hasattr(eff_owner, "_save_ai_memory_snapshot"):
                eff_owner._save_ai_memory_snapshot(phase=phase or "抓包同步", min_interval=0.0)
                self.trace.snapshots_saved += 1

        self._update_battle_calibration(st, refresh_advisor=refresh_advisor)
        return st

    def _emit_capturer_ready_if_needed(
        self,
        on_status: Callable[[str], None] | None,
        announced: set[str],
    ) -> bool:
        """探测原生抓包器是否已进入 running 并按需触发一次就绪播报；返回当前是否处于 running。"""
        info_fn = getattr(self.source, "capturer_runtime_info", None)
        if not callable(info_fn):
            return False
        try:
            info = info_fn() or {}
        except Exception:
            return False
        st = str(info.get("status") or "").strip().lower()
        if st == "running":
            if "capturer_running" not in announced:
                announced.add("capturer_running")
                if on_status is not None:
                    backend = str(info.get("backend") or "auto")
                    iface = str(info.get("iface") or "")
                    detail = str(info.get("detail") or "").strip()
                    suffix = f"（{detail}）" if detail else ""
                    on_status(f"[抓包就绪] 后端={backend} 接口={iface or 'auto'}{suffix} · 等待卫戍对局实时报文...")
            return True
        return False

    def _emit_first_packet_if_needed(
        self,
        on_status: Callable[[str], None] | None,
        announced: set[str],
        events: list[PacketEvent],
    ) -> None:
        if not events:
            return
        if on_status is not None and "cache_restored" not in announced:
            if any(bool((ev.payload or {}).get("restored_from_cache")) for ev in events):
                announced.add("cache_restored")
                mp = self.state.map_id or "待识别"
                rd = f"R{self.state.round_num}" if self.state.round_num is not None else "待同步"
                on_status(f"[抓包恢复] 已从同局连接缓存恢复开局上下文（地图={mp} | 回合={rd} | 干员名册={'已就绪' if self.state.roster_known else '待同步'}）")
        if "first_packet" not in announced:
            announced.add("first_packet")
            if on_status is not None:
                kinds = ",".join(dict.fromkeys(str(ev.kind) for ev in events[:4]))
                rd = self.state.round_num
                rd_txt = f"R{rd}" if rd is not None else "待同步"
                on_status(f"[抓包同步] 已捕获卫戍协议实时报文（{kinds} | 回合={rd_txt}）")
        if on_status is not None:
            if not self.state.roster_known and "missing_roster_hint" not in announced:
                announced.add("missing_roster_hint")
                on_status(
                    "[初始化提示] 暂未收到干员名册，正在等待同步。买卖、刷新或切换回合时会自动更新。"
                )
            elif (
                self.state.roster_known
                and self.state.round_num is not None
                and not self.state.map_id
                and "missing_map_hint" not in announced
            ):
                announced.add("missing_map_hint")
                on_status(
                    "[初始化提示] 干员与商店已同步，地图仍待同步，可能错过了开局地图帧（s2c:300）。"
                )

    # ── 生命周期 ①：check / dry（单次校验或离线回放演练 · 零触控） ──────────────────

    def run_check_or_dry(
        self,
        *,
        dry_run: bool = True,
        max_batches: int = 32,
        phase: str | None = None,
        wait_ready_sec: float = 0.0,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        self.source.open()
        self._poll_pending_memory_override()
        announced = self._announced_status
        if wait_ready_sec > 0.0 and not self.source.is_eof():
            deadline = time.monotonic() + float(wait_ready_sec)
            running_settle_deadline: float | None = None
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    break
                events = self.source.poll_events(timeout=0.0)
                if events:
                    self._consume_events(events)
                    self._emit_first_packet_if_needed(on_status, announced, events)
                    break
                if self._check_source_unreadable() is not None:
                    break
                if self._emit_capturer_ready_if_needed(on_status, announced):
                    if running_settle_deadline is None:
                        running_settle_deadline = time.monotonic() + 1.0
                    elif time.monotonic() >= running_settle_deadline:
                        break
                if self.source.is_eof():
                    break
                if stop_event is not None:
                    if stop_event.wait(self.poll_interval_sec):
                        break
                else:
                    time.sleep(self.poll_interval_sec)

        for _ in range(max(1, int(max_batches))):
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
                self._emit_first_packet_if_needed(on_status, announced, events)
            if self.source.is_eof() or not events:
                break

        unreadable = self._check_source_unreadable()
        st = self.project_to_controller(
            phase=phase or ("抓包演练" if dry_run else "抓包自检"),
            save_snapshot=True,
            refresh_advisor=True,
        )

        preview_decision: dict[str, Any] | None = None
        if dry_run and unreadable is None and self.brain is not None and st.round_num is not None:
            try:
                if getattr(self.brain, "is_alphaark", False) and self.owner is not None:
                    seat = self.brain.observe(self.owner, st)
                    choice = self.brain.decide(seat, st, auto_equip=True)
                    preview_decision = {
                        "kind": choice.kind,
                        "label": choice.label,
                        "slot": choice.slot,
                    }
                elif hasattr(self.brain, "predict_live_action"):
                    act, val = self.brain.predict_live_action(set())
                    preview_decision = {
                        "action": int(act),
                        "label": _action_label_from_id(int(act), self.brain),
                        "value": float(val),
                    }
            except Exception as exc:
                preview_decision = {"error": str(exc)}

        return {
            "ok": unreadable is None,
            "mode": "dry" if dry_run else "check",
            "perception_mode": "packet_fast",
            "packet_status": asdict(self.source.status()),
            "trace": asdict(self.trace),
            "round": st.round_num,
            "money": st.money,
            "level": st.level,
            "hp": st.hp,
            "board_count": len(self.state.board_units),
            "bench_count": len(self.state.bench_units),
            "shop_count": sum(1 for c in st.shop_cards.values() if not c.bought and c.name),
            "preview_decision": preview_decision,
            "battle_prediction": _to_plain_dict(self.last_prediction),
            "hand_advice": _to_plain_dict(self.last_advice),
        }

    # ── 生命周期 ②：advisor（玩家全程手操持续旁路监听 · 零触控） ────────────────────

    def run_advisor_loop(
        self,
        *,
        max_ticks: int | None = None,
        stop_event: threading.Event | None = None,
        exit_on_eof: bool = False,
        exit_on_unreadable: bool = True,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        self.source.open()
        ticks = 0
        last_published_state = ""
        announced = self._announced_status
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_ticks is not None and ticks >= max_ticks:
                break
            ticks += 1
            self._poll_pending_memory_override()

            events = self.source.poll_events(timeout=0.0)
            unreadable = self._check_source_unreadable()
            cur_st = self.source.status()
            self._emit_capturer_ready_if_needed(on_status, announced)
            if events:
                last_published_state = cur_st.state
                self._consume_events(events)
                self._emit_first_packet_if_needed(on_status, announced, events)
                st = self.project_to_controller(
                    phase="抓包手操建议",
                    save_snapshot=True,
                    refresh_advisor=True,
                )
                if on_update is not None:
                    on_update(
                        {
                            "state": st,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                            "battle_prediction": _to_plain_dict(self.last_prediction),
                            "hand_advice": _to_plain_dict(self.last_advice),
                        }
                    )
            elif unreadable is not None:
                last_published_state = unreadable.state
                self.project_to_controller(
                    phase="抓包受限降级",
                    save_snapshot=True,
                    refresh_advisor=False,
                )
            elif cur_st.state == "listening" and cur_st.state != last_published_state and not self.source.is_eof():
                last_published_state = cur_st.state
                self.project_to_controller(
                    phase="抓包监听待命",
                    save_snapshot=True,
                    refresh_advisor=False,
                )

            if unreadable is not None and exit_on_unreadable:
                break
            if exit_on_eof and self.source.is_eof() and not events:
                break

            if max_ticks is not None and ticks >= max_ticks:
                break
            if stop_event is not None:
                if stop_event.wait(self.poll_interval_sec):
                    break
            else:
                time.sleep(self.poll_interval_sec)

        return {
            "ok": not bool(self.trace.degraded_reason),
            "mode": "advisor",
            "perception_mode": "packet_fast",
            "ticks": ticks,
            "packet_status": asdict(self.source.status()),
            "trace": asdict(self.trace),
            "battle_prediction": _to_plain_dict(self.last_prediction),
            "hand_advice": _to_plain_dict(self.last_advice),
        }

    # ── 生命周期 ③：single / auto（专用无冗余触控状态机 + ACK 门控） ─────────────────

    @staticmethod
    def _shop_action_code(kind: str, slot: int | None) -> int | None:
        if kind == "buy" and slot is not None:
            return ACT_BUY_START + int(slot)
        return {"refresh": ACT_REFRESH, "freeze": ACT_FREEZE,
                "upgrade": ACT_UPGRADE, "level": ACT_UPGRADE}.get(kind)

    def _read_manual_control_safe(self) -> dict[str, Any]:
        if self.owner is not None and hasattr(self.owner, "read_manual_control"):
            try:
                return dict(self.owner.read_manual_control())
            except Exception:
                pass
        return {"paused": False, "pause_before_ready": False, "pending_commands": [], "auto_equip": True}

    def _force_continue_enabled(self) -> bool:
        return self._read_manual_control_safe().get("force_continue") is True

    def _pause_after_error(self) -> bool:
        """The controller rechecks the switch under the control-file lock before writing."""
        if self._force_continue_enabled():
            return False
        if self.owner is not None and hasattr(self.owner, "_pause_control"):
            try:
                # Older embedders return None on a successful pause.
                return self.owner._pause_control() is not False
            except Exception:
                pass
        return True

    def _wait_for_ack_or_delta(
        self, prev_seq: int, receipt: PendingReceipt | None = None, *,
        stop_event: threading.Event | None = None, timeout: float | None = None,
    ) -> bool:
        """Use the same correlation rules during the initial wait, aiming and retries.

        A bounded auxiliary poll (including timeout=0) never increments the
        timeout counter. In particular, a deferred ready dialog is not a failure.
        """
        receipt = receipt or PendingReceipt(self.state, "")
        deadline = time.monotonic() + (self.ack_timeout_sec if timeout is None else timeout)
        while True:
            if stop_event is not None and stop_event.is_set():
                self.trace.degraded_reason = "manual_paused"
                return False
            events = self.source.poll_events(timeout=0.0)
            if self._check_source_unreadable() is not None:
                return False
            matched = False
            for ev in events:
                # A replayed packet must not rewrite the current board either.
                if ev.seq <= max(prev_seq, self.state.last_seq):
                    continue
                self._consume_events([ev])
                if receipt.matches(ev, self.state):
                    matched = True
            if events and receipt.interrupted(self.state):
                self.trace.degraded_reason = "phase_changed"
                return False
            if matched and not receipt.rejected:
                if self.trace.degraded_reason == "ack_timeout":
                    self.trace.degraded_reason = ""
                return True
            if self.source.is_eof():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if timeout is None:
                    self.trace.ack_timeouts += 1
                    self.trace.degraded_reason = "ack_timeout"
                return False
            time.sleep(min(self.poll_interval_sec, remaining))

    def _retry_interrupted(self, stop_event: threading.Event | None) -> bool:
        control = self._read_manual_control_safe()
        if (stop_event is not None and stop_event.is_set()) or control.get("paused") or control.get("pending_commands"):
            self.trace.degraded_reason = "manual_paused"
            return True
        return self.trace.degraded_reason not in ("", "ack_timeout")

    def _pick_equip_target_cell(self, action: int) -> tuple[int, int] | None:
        if not self.state.board_units:
            return None
        catalog = getattr(getattr(self.brain, "env", None), "catalog", None)
        candidates: list[tuple[tuple[int, int, int, int], tuple[int, int]]] = []
        for (col, row), meta in sorted(self.state.board_units.items()):
            eq_cnt = len(meta.get("equips") or ())
            max_eq = 6 if meta.get("name") == "暴躁铁皮" else 2
            if eq_cnt >= max_eq:
                continue
            spec = catalog.operators.get(str(meta.get("name") or "")) if catalog is not None else None
            tier = int(getattr(spec, "tier", 1) or 1)
            is_melee = bool(getattr(spec, "is_melee", False))
            role_match = 1 if ((action == ACT_EQUIP_TANK and is_melee) or (action == ACT_EQUIP_DPS and not is_melee)) else 0
            elite_score = 1 if meta.get("elite") else 0
            candidates.append(((role_match, elite_score, tier, -eq_cnt), (col, row)))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def _syncable_bench_slots(self) -> list[int]:
        """与 _sync_brain_from_state 填充 env.bench 保持严格一致的非召唤物/已知干员整备席槽位顺序。"""
        env = getattr(self.brain, "env", None) if self.brain is not None else None
        operators = getattr(getattr(env, "catalog", None), "operators", None)
        slots: list[int] = []
        for slot, bmeta in sorted(self.state.bench_units.items()):
            if bmeta.get("is_summon"):
                continue
            nm = str(bmeta.get("name") or "")
            if operators is not None and nm not in operators:
                continue
            slots.append(slot)
        return slots

    def _pick_sell_equip_slot(self) -> int | None:
        """对齐 env.py ACT_SELL_EQUIP：按 (elite, tier) 最小选择卖出槽位，绝不固定卖 0 号槽。"""
        if not self.state.equip_bag:
            return None
        catalog = getattr(getattr(self.brain, "env", None), "catalog", None)
        equips_map = getattr(catalog, "equipments", None) if catalog is not None else None

        def _sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int]:
            slot, emeta = item
            elite_v = 1 if emeta.get("elite") else 0
            sp = equips_map.get(str(emeta.get("name") or "")) if equips_map is not None else None
            tier_v = int(getattr(sp, "tier", 99) or 99) if sp is not None else 99
            return (elite_v, tier_v, slot)

        best_slot, _ = min(self.state.equip_bag.items(), key=_sort_key)
        return best_slot

    def _usable_equip_slots(self) -> list[int]:
        return [
            slot
            for slot, emeta in sorted(self.state.equip_bag.items())
            if str(emeta.get("name") or "").strip() not in _FORBIDDEN_EQUIPS
        ]

    def _actor_scale(self) -> float:
        k = getattr(self.actor, "k", None)
        return float(k) if isinstance(k, (int, float)) and 0.75 <= k <= 1.25 else float(self.state.ui_scale or 1.0)

    def _refresh_shop_targets(self, st: LiveScreenState) -> None:
        """The pre-input probe can change both scale and viewport after projection."""
        geo = getattr(self.owner, "geo", None) or getattr(self.actor, "geo", None)
        if geo is None:
            return
        fresh = self.state.to_live_screen_state(geo=geo, ui_scale=self._actor_scale())
        for slot, card in st.shop_cards.items():
            target = fresh.shop_cards.get(slot)
            if target is not None:
                card.tap_point, card.norm_rect = target.tap_point, target.norm_rect
        st.upgrade_button_center = fresh.upgrade_button_center
        st.refresh_button_center = fresh.refresh_button_center
        st.freeze_button_center = fresh.freeze_button_center

    def _compute_shop_confirm_point(self, geo: Any, slot: int, st: LiveScreenState) -> tuple[int, int] | None:
        if geo is None or not hasattr(geo, "shop_card_rect"):
            return None
        try:
            rect = geo.shop_card_rect(int(slot), st.width, st.height, k=self._actor_scale(), theme=st.theme)
            ratio = 0.86 if str(st.theme or "terminal") == "terminal" else 0.78
            return (int(rect.center.x), int(rect.y + round(rect.h * ratio)))
        except Exception:
            return None

    def _buy_shop_card_safe(
        self,
        slot: int,
        st: LiveScreenState,
        geo: Any,
    ) -> None:
        card = st.shop_cards.get(int(slot))
        tap_pt = card.tap_point if card is not None else None
        confirm_pt = self._compute_shop_confirm_point(geo, int(slot), st)
        try:
            self.actor.buy_shop_card(
                int(slot),
                shop_expanded=bool(st.shop_expanded),
                card_name=card.name if card else "",
                tap_point=tap_pt,
                confirm_point=confirm_pt,
                confirm_wait_ms=260,
            )
        except TypeError:
            try:
                self.actor.buy_shop_card(
                    int(slot),
                    shop_expanded=bool(st.shop_expanded),
                    card_name=card.name if card else "",
                    tap_point=tap_pt,
                    confirm_point=confirm_pt,
                )
            except TypeError:
                self.actor.buy_shop_card(
                    int(slot),
                    shop_expanded=bool(st.shop_expanded),
                    card_name=card.name if card else "",
                    tap_point=tap_pt,
                )

    def _can_execute_onnx_action(self, action: int) -> bool:
        """前置校验 ONNX 动作在当前抓包权威账本下是否可执行，避免空操作误打动作日志或触发多余截屏。"""
        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            card = self.state.shop_cards.get(action - ACT_BUY_START)
            if (
                card is not None
                and card.get("kind") == "equipment"
                and str(card.get("name") or "").strip() in _FORBIDDEN_EQUIPS
            ):
                return False
            return True
        if ACT_SELL_START <= action < ACT_SELL_START + 10:
            idx = action - ACT_SELL_START
            return idx < len(self._syncable_bench_slots())
        if action in (ACT_UPGRADE, ACT_REFRESH, ACT_FREEZE):
            return True
        if action in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            return bool(self._usable_equip_slots()) and self._pick_equip_target_cell(action) is not None
        if action == ACT_SELL_EQUIP:
            return bool(self.state.equip_bag) and geo is not None
        if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
            row, col = divmod(action - ACT_PLACE_START, BOARD_COLS)
            has_bench = any(not m.get("is_summon") for m in self.state.bench_units.values())
            return has_bench and (col, row) not in self.state.board_units and (col, row) not in self.state.summon_board_cells
        return False

    def _execute_onnx_action(self, action: int, st: LiveScreenState, *, dry_run: bool) -> PendingReceipt | None:
        if dry_run or self.actor is None:
            return None
        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
        w, h = st.width, st.height
        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            slot = action - ACT_BUY_START
            card_rec = self.state.shop_cards.get(slot)
            st_card = st.shop_cards.get(slot)
            if (
                (card_rec and card_rec.get("kind") == "equipment" and str(card_rec.get("name") or "").strip() in _FORBIDDEN_EQUIPS)
                or (st_card and st_card.kind == "equipment" and str(st_card.name or "").strip() in _FORBIDDEN_EQUIPS)
            ):
                return None
            self._buy_shop_card_safe(slot, st, geo)
            return PendingReceipt(self.state, "buy", slot=slot)
        if ACT_SELL_START <= action < ACT_SELL_START + 10:
            idx = action - ACT_SELL_START
            bench_slots = self._syncable_bench_slots()
            if idx < len(bench_slots):
                self.actor.sell_bench_unit(bench_slots[idx], shop_expanded=bool(st.shop_expanded))
                return PendingReceipt(self.state, "sell", slot=bench_slots[idx])
            return None
        if action == ACT_UPGRADE:
            self.actor.upgrade_shop(shop_expanded=bool(st.shop_expanded), upgrade_center=st.upgrade_button_center)
            return PendingReceipt(self.state, "upgrade")
        if action == ACT_REFRESH:
            self.actor.refresh_shop(shop_expanded=bool(st.shop_expanded), button_center=st.refresh_button_center)
            return PendingReceipt(self.state, "refresh")
        if action == ACT_FREEZE:
            self.actor.toggle_freeze(shop_expanded=bool(st.shop_expanded), button_center=st.freeze_button_center)
            return PendingReceipt(self.state, "freeze")
        if action in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            eq_slots = self._usable_equip_slots()
            cell = self._pick_equip_target_cell(action)
            if eq_slots and cell is not None:
                self.actor.equip_to_board_cell(eq_slots[0], cell[0], cell[1], shop_expanded=bool(st.shop_expanded))
                return PendingReceipt(self.state, "equip", slot=eq_slots[0], recipient=cell)
            return None
        if action == ACT_SELL_EQUIP:
            sell_slot = self._pick_sell_equip_slot()
            if sell_slot is not None and geo is not None:
                pt = geo.equip_slot_point(sell_slot, w, h, shop_expanded=bool(st.shop_expanded))
                drop = geo.sell_drop_zone(w, h, self._actor_scale())
                self.actor.drag_with_hold(pt, drop, label=f"售出装备#{sell_slot}")
                return PendingReceipt(self.state, "sell_equip", slot=sell_slot)
            return None
        if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
            row, col = divmod(action - ACT_PLACE_START, BOARD_COLS)
            bench_slots = [s for s, m in sorted(self.state.bench_units.items()) if not m.get("is_summon")]
            if bench_slots and (col, row) not in self.state.board_units and (col, row) not in self.state.summon_board_cells:
                bs = bench_slots[0]
                bmeta = self.state.bench_units[bs]
                return self._deploy_packet_bench(bs, col, row, "right", st, str(bmeta.get("name") or ""))
            return None
        return None

    def _resolve_alphaark_seat_identity(self, seat: Any, uid: Any) -> dict[str, Any] | None:
        if seat is None or uid is None:
            return None
        try:
            return dict(seat.identity(uid))
        except Exception:
            pieces = getattr(seat, "pieces", None)
            if isinstance(pieces, dict) and uid in pieces:
                return dict(pieces[uid])
        return None

    def _execute_alphaark_choice(
        self,
        choice: Any,
        st: LiveScreenState,
        seat: Any = None,
        *,
        dry_run: bool,
    ) -> tuple[bool, PendingReceipt | None]:
        """
        执行单个 AlphaArk Choice。
        返回执行标志和待核对的动作。仅逻辑动作和演练无需等待。
        """
        kind = str(getattr(choice, "kind", "") or "")
        raw = getattr(choice, "raw", {}) or {}
        if kind == "link":
            if self.brain is not None and hasattr(self.brain, "record"):
                self.brain.record("link", uid=raw.get("source"), dest=raw.get("target"))
            return True, None

        if dry_run or self.actor is None:
            return True, None

        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)

        if kind in ("buy", "offer"):
            slot = getattr(choice, "slot", None)
            if slot is None:
                slot = raw.get("slot")
            if slot is None:
                return False, None
            card_rec = self.state.shop_cards.get(int(slot))
            st_card = st.shop_cards.get(int(slot))
            if (
                (card_rec and card_rec.get("kind") == "equipment" and str(card_rec.get("name") or "").strip() in _FORBIDDEN_EQUIPS)
                or (st_card and st_card.kind == "equipment" and str(st_card.name or "").strip() in _FORBIDDEN_EQUIPS)
            ):
                return False, None
            self._buy_shop_card_safe(int(slot), st, geo)
            return True, PendingReceipt(self.state, "buy", slot=int(slot))

        if kind in ("level", "upgrade"):
            self.actor.upgrade_shop(shop_expanded=bool(st.shop_expanded), upgrade_center=st.upgrade_button_center)
            return True, PendingReceipt(self.state, "upgrade")

        if kind == "refresh":
            self.actor.refresh_shop(shop_expanded=bool(st.shop_expanded), button_center=st.refresh_button_center)
            return True, PendingReceipt(self.state, "refresh")

        if kind == "freeze":
            self.actor.toggle_freeze(shop_expanded=bool(st.shop_expanded), button_center=st.freeze_button_center)
            return True, PendingReceipt(self.state, "freeze")

        if kind == "sell":
            ident = self._resolve_alphaark_seat_identity(seat, raw.get("uid")) or raw
            if "slot" in ident and ident["slot"] is not None:
                self.actor.sell_bench_unit(int(ident["slot"]), shop_expanded=bool(st.shop_expanded))
                return True, PendingReceipt(self.state, "sell", slot=int(ident["slot"]))
            if "cell" in ident and ident["cell"] is not None:
                col, row = int(ident["cell"][0]), int(ident["cell"][1])
                self.actor.sell_board_unit(col, row, shop_expanded=bool(st.shop_expanded))
                return True, PendingReceipt(self.state, "sell", origin=(col, row))
            return False, None

        if kind == "bench":
            ident = self._resolve_alphaark_seat_identity(seat, raw.get("uid")) or raw
            cell = ident.get("cell")
            if cell is None:
                return False, None
            used_slots = set(self.state.bench_units.keys())
            free_slot = next((s for s in range(9, -1, -1) if s not in used_slots), None)
            if free_slot is None:
                return False, None
            if hasattr(self.actor, "recall_from_board"):
                self.actor.recall_from_board(
                    int(cell[0]), int(cell[1]), free_slot, shop_expanded=bool(st.shop_expanded), unit_name=str(ident.get("name") or "")
                )
            elif geo is not None and hasattr(self.actor, "drag_with_hold"):
                p0 = geo.board_cell_point(int(cell[0]), int(cell[1]), st.width, st.height, shop_expanded=bool(st.shop_expanded))
                p1 = geo.recall_bench_drop_point(free_slot, st.width, st.height)
                self.actor.drag_with_hold(p0, p1, label=f"撤回整备#{free_slot}")
            else:
                return False, None
            return True, PendingReceipt(self.state, "bench", slot=free_slot, origin=tuple(cell),
                                        name=str(ident.get("name") or ""))

        if kind in ("field", "deploy"):
            ident = self._resolve_alphaark_seat_identity(seat, raw.get("uid")) or raw
            slot = getattr(choice, "slot", None)
            if slot is None:
                slot = ident.get("slot") if ident.get("slot") is not None else raw.get("slot")
            pl = getattr(choice, "placement", None) or {}
            cell = pl.get("cell") or raw.get("cell")
            if cell is None and self.brain is not None and hasattr(self.brain, "layout") and seat is not None and raw.get("uid") is not None:
                try:
                    plan = self.brain.layout(seat, raw["uid"])["plan"][0]
                    cell = plan["cell"]
                    pl = plan
                except Exception:
                    cell = None
            if slot is None or cell is None:
                return False, None
            facing = str(pl.get("dir") or pl.get("facing") or "right")
            return True, self._deploy_packet_bench(int(slot), int(cell[0]), int(cell[1]), facing,
                                                   st, str(ident.get("name") or ""))

        if kind == "equip":
            eq_ident = self._resolve_alphaark_seat_identity(seat, raw.get("item")) or {}
            tgt_ident = self._resolve_alphaark_seat_identity(seat, raw.get("target")) or {}
            eq_slot = getattr(choice, "slot", None)
            if eq_slot is None:
                eq_slot = eq_ident.get("slot") if eq_ident.get("slot") is not None else raw.get("slot")
            if eq_slot is None:
                return False, None
            eq_name = str(
                eq_ident.get("name")
                or (self.state.equip_bag.get(int(eq_slot)) or {}).get("name")
                or ""
            ).strip()
            if eq_name in _FORBIDDEN_EQUIPS:
                return False, None
            if "cell" in tgt_ident and tgt_ident["cell"] is not None:
                col, row = int(tgt_ident["cell"][0]), int(tgt_ident["cell"][1])
                self.actor.equip_to_board_cell(int(eq_slot), col, row, shop_expanded=bool(st.shop_expanded))
            elif "slot" in tgt_ident and tgt_ident["slot"] is not None and geo is not None and hasattr(self.actor, "equip_to_pixel"):
                # 按住装备拖动时游戏会自动收起商店并切为 collapsed 镜头，整备区目标须与撤回落点一致（1080p y=906）
                if hasattr(geo, "recall_bench_drop_point"):
                    tgt_pt = geo.recall_bench_drop_point(int(tgt_ident["slot"]), st.width, st.height)
                else:
                    tgt_pt = geo.bench_slot_point(int(tgt_ident["slot"]), st.width, st.height, shop_expanded=False)
                self.actor.equip_to_pixel(int(eq_slot), tgt_pt, shop_expanded=bool(st.shop_expanded))
            else:
                return False, None
            recipient = tuple(tgt_ident["cell"]) if tgt_ident.get("cell") is not None else int(tgt_ident["slot"])
            return True, PendingReceipt(self.state, "equip", slot=int(eq_slot), recipient=recipient)

        return False, None


    def _record_alphaark_receipt(self, choice: Any, receipt: PendingReceipt) -> None:
        """Commit one logical action, even if a second gesture was necessary."""
        raw = getattr(choice, "raw", {}) or {}
        if receipt.kind == "buy":
            if hasattr(self.brain, "apply_shadow_action"):
                self.brain.apply_shadow_action(ACT_BUY_START + receipt.slot)
            return
        if not hasattr(self.brain, "record"):
            return
        if receipt.kind == "layout":
            cell = receipt.target
            board_uid = self.brain.board_uid(cell) if hasattr(self.brain, "board_uid") else 200 + cell[1] * 7 + cell[0]
            self.brain.record("field", uid=raw.get("uid"), dest=board_uid)
        elif receipt.kind == "bench":
            self.brain.record("bench", uid=raw.get("uid"), dest=100 + receipt.slot)
        elif receipt.kind == "sell":
            self.brain.record("sell", uid=raw.get("uid"))
        else:
            self.brain.record("level" if receipt.kind == "upgrade" else receipt.kind)

    def _block_alphaark_failed_choice(
        self,
        choice: Any,
        aa_blocked: set[int],
        aa_rejected_equips: set[tuple[int, int]],
    ) -> None:
        kind = str(getattr(choice, "kind", "") or "")
        raw = getattr(choice, "raw", {}) or {}
        if kind in ("buy", "offer"):
            slot = getattr(choice, "slot", None)
            if slot is None:
                slot = raw.get("slot")
            if slot is not None:
                aa_blocked.add(ACT_BUY_START + int(slot))
        elif kind == "refresh":
            aa_blocked.add(ACT_REFRESH)
        elif kind in ("level", "upgrade"):
            aa_blocked.add(ACT_UPGRADE)
        elif kind == "freeze":
            aa_blocked.add(ACT_FREEZE)
        elif kind == "equip":
            slot = getattr(choice, "slot", None)
            if slot is not None:
                if raw.get("target") is not None:
                    aa_rejected_equips.add((int(slot), int(raw["target"])))
                eq_nm = str((self.state.equip_bag.get(int(slot)) or {}).get("name") or "").strip()
                if eq_nm in _FORBIDDEN_EQUIPS:
                    aa_rejected_equips.add((int(slot), None))

    def _extract_legal_tiles_from_brain(self) -> set[tuple[int, int]]:
        """从 brain.env.map_data.tiles 提取可部署棋盘格集合。"""
        legal_tiles: set[tuple[int, int]] = set()
        env_obj = getattr(self.brain, "env", None) if self.brain is not None else None
        map_data = getattr(env_obj, "map_data", None)
        raw_tiles = getattr(map_data, "tiles", None)
        if isinstance(raw_tiles, dict):
            for cell_key, tile_obj in raw_tiles.items():
                if (
                    isinstance(cell_key, tuple)
                    and len(cell_key) == 2
                    and 0 <= cell_key[0] < 7
                    and 0 <= cell_key[1] < 4
                    and getattr(tile_obj, "deployable", True)
                ):
                    legal_tiles.add((int(cell_key[0]), int(cell_key[1])))
        return legal_tiles

    def _operator_tile_allowed_safe(self, op_name: str, cell: tuple[int, int]) -> bool:
        """调用 owner._operator_tile_allowed 检查地形与职业合法性（不可用时保守放行）。"""
        if self.owner is not None and hasattr(self.owner, "_operator_tile_allowed"):
            try:
                return bool(self.owner._operator_tile_allowed(self.brain, op_name, cell))
            except Exception:
                return True
        return True

    def _build_onnx_roster_and_meta(self) -> tuple[list[tuple[str, dict[str, Any]]], dict[tuple[int, int], dict[str, Any]]]:
        """整理当前抓包权威账本中的在场+整备阵容及格级元数据。"""
        confirmed_roster: list[tuple[str, dict[str, Any]]] = []
        live_meta: dict[tuple[int, int], dict[str, Any]] = {}
        for cell, bm in sorted(self.state.board_units.items()):
            confirmed_roster.append((str(bm["name"]), {"elite": bool(bm.get("elite")), "equips": list(bm.get("equips") or ())}))
            live_meta[cell] = dict(bm)
        for _bs, bm in sorted(self.state.bench_units.items()):
            if not bm.get("is_summon"):
                confirmed_roster.append((str(bm["name"]), {"elite": bool(bm.get("elite")), "equips": list(bm.get("equips") or ())}))
        return confirmed_roster, live_meta

    def _pick_vacant_buffer_cell_for_unit(
        self,
        op_name: str,
        src_cell: tuple[int, int],
        *,
        legal_tiles: set[tuple[int, int]],
        occupied: set[tuple[int, int]],
        reserved_targets: set[tuple[int, int]],
        preferred_cells: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        """为挡住部署/换位的干员挑选合法空位（优先自身空目标格，其次避开待用目标格，最后兜底任意合法空位）。"""
        for pref in preferred_cells or ():
            if (
                pref != src_cell
                and pref not in occupied
                and (not legal_tiles or pref in legal_tiles)
                and self._operator_tile_allowed_safe(op_name, pref)
            ):
                return pref
        sc, sr = src_cell
        primary_pool = legal_tiles - occupied - reserved_targets
        fallback_pool = legal_tiles - occupied
        for pool in (primary_pool, fallback_pool):
            candidates = sorted(
                pool,
                key=lambda c: (abs(c[0] - sc) + abs(c[1] - sr), c[0], c[1]),
            )
            for cand in candidates:
                if self._operator_tile_allowed_safe(op_name, cand):
                    return cand
        return None

    def _execute_packet_board_reposition_gesture(
        self,
        src_cell: tuple[int, int],
        dest_cell: tuple[int, int],
        dest_dir: str,
        *,
        shop_expanded: bool,
        unit_name: str,
        label: str,
        width: int,
        height: int,
    ) -> None:
        """统一执行单步抓包棋盘换位/转向手势（优先使用绕行定朝向 reposition_board_unit）。"""
        geo = getattr(self.owner, "geo", None) or getattr(self.actor, "geo", None)
        if hasattr(self.actor, "reposition_board_unit"):
            self.actor.reposition_board_unit(
                src_cell[0],
                src_cell[1],
                dest_cell[0],
                dest_cell[1],
                dest_dir,
                shop_expanded=bool(shop_expanded),
                unit_name=unit_name,
            )
        elif hasattr(self.actor, "move_board_unit"):
            self.actor.move_board_unit(
                src_cell[0],
                src_cell[1],
                dest_cell[0],
                dest_cell[1],
                shop_expanded=bool(shop_expanded),
                unit_name=unit_name,
            )
            if geo is not None and hasattr(self.actor, "aim_on_tile"):
                tgt_pt, aim_end = geo.facing_aim_segment(dest_cell[0], dest_cell[1], dest_dir, width, height)
                self.actor.aim_on_tile(tgt_pt, aim_end, label=label)

    def _deploy_onnx_board_packet_fast(
        self,
        st: LiveScreenState,
        actions_log: list[str],
        *,
        dry_run: bool,
        max_deploys: int = 8,
        pause_on_timeout: bool = False,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[LiveScreenState, bool | None]:
        """ONNX / 规则引擎采购结束后，基于 plan_board_deployment 执行整备区干员部署；若目标格被可挪动干员占据则先让格到空位。"""
        self._last_deploy_paused = False
        if dry_run or self.actor is None or self.brain is None or not hasattr(self.brain, "plan_board_deployment"):
            return st, True
        if not st.is_rest_phase or st.is_ready or self.trace.degraded_reason:
            return st, True
        if not self.state.bench_units:
            return st, True

        try:
            confirmed_roster, live_meta = self._build_onnx_roster_and_meta()
            plan = self.brain.plan_board_deployment(confirmed_roster=confirmed_roster, live_meta=live_meta)
        except Exception:
            return st, True

        if not plan:
            return st, True

        legal_tiles = self._extract_legal_tiles_from_brain()
        planned_targets: set[tuple[int, int]] = {(int(pu.col), int(pu.row)) for pu in plan}
        planned_by_name: dict[str, list[tuple[tuple[int, int], str]]] = {}
        plan_matched_cells: set[tuple[int, int]] = set()
        for pu in plan:
            pc, pr = int(pu.col), int(pu.row)
            pname = str(pu.unit.name)
            pfacing = str(getattr(pu, "facing", "right") or "right")
            pelite = getattr(pu.unit, "elite", None)
            planned_by_name.setdefault(pname, []).append(((pc, pr), pfacing))
            bm = self.state.board_units.get((pc, pr))
            if bm is not None and str(bm.get("name") or "") == pname:
                bm_elite = bm.get("elite")
                if not isinstance(pelite, bool) or not isinstance(bm_elite, bool) or bm_elite == pelite:
                    plan_matched_cells.add((pc, pr))

        def confirmed(seq: int, receipt: PendingReceipt) -> bool:
            # ONNX placements and buffer moves do not replay. They still need
            # the same live visual review and timeout-pause handling as AlphaArk.
            if self._receipt_context is None and not pause_on_timeout:
                return self._wait_for_ack_or_delta(seq, receipt, stop_event=stop_event)
            ok, paused = self._wait_ack_with_retry(
                seq, actions_log[-1], None, retries=0, pause_on_timeout=pause_on_timeout,
                on_status=on_status, stop_event=stop_event, receipt=receipt,
            )
            if paused:
                self._last_deploy_paused = True
            return ok

        deploys = 0
        yield_moves = 0
        max_yield_moves = max(8, max_deploys * 2)
        for pu in plan:
            if deploys >= max_deploys:
                break
            rem = self.state.remaining_deploy
            if rem is not None and rem <= 0:
                break
            col, row = int(pu.col), int(pu.row)
            cell = (col, row)
            if cell in self.state.summon_board_cells:
                continue
            pu_name = str(pu.unit.name)
            pu_elite = bool(getattr(pu.unit, "elite", False))
            cand_slot = None
            for bs, bm in sorted(self.state.bench_units.items()):
                if bm.get("is_summon"):
                    continue
                if str(bm.get("name") or "") == pu_name and bool(bm.get("elite", False)) == pu_elite:
                    cand_slot = bs
                    break
            if cand_slot is None:
                for bs, bm in sorted(self.state.bench_units.items()):
                    if not bm.get("is_summon") and str(bm.get("name") or "") == pu_name:
                        cand_slot = bs
                        break
            if cand_slot is None:
                continue

            if cell in self.state.board_units:
                if cell in plan_matched_cells or yield_moves >= max_yield_moves:
                    continue
                blk = self.state.board_units.get(cell) or {}
                blk_name = str(blk.get("name") or "")
                blk_facing = str(blk.get("facing") or "right")
                if not blk_name:
                    continue
                occupied_now = set(self.state.board_units.keys()) | set(self.state.summon_board_cells.keys())
                pref_cells = [t_cell for t_cell, _ in planned_by_name.get(blk_name, ()) if t_cell != cell]
                buf_cell = self._pick_vacant_buffer_cell_for_unit(
                    blk_name,
                    cell,
                    legal_tiles=legal_tiles,
                    occupied=occupied_now,
                    reserved_targets=planned_targets,
                    preferred_cells=pref_cells,
                )
                if buf_cell is None:
                    continue
                buf_dir = next(
                    (t_dir for t_cell, t_dir in planned_by_name.get(blk_name, ()) if t_cell == buf_cell),
                    blk_facing,
                )
                yield_label = f"让格挪位 {blk_name} {cell}->{buf_cell} {buf_dir}（为 {pu_name} 部署腾位）"
                prev_seq_y = self.state.last_seq
                if not self._prepare_live_action_view(st, on_status=on_status, stop_event=stop_event):
                    return st, None
                self._execute_packet_board_reposition_gesture(
                    cell,
                    buf_cell,
                    buf_dir,
                    shop_expanded=bool(st.shop_expanded),
                    unit_name=blk_name,
                    label=yield_label,
                    width=st.width,
                    height=st.height,
                )
                self.trace.actions_executed += 1
                actions_log.append(yield_label)
                yield_moves += 1
                receipt = PendingReceipt(self.state, "layout", origin=cell, target=buf_cell,
                                         facing=buf_dir, name=blk_name)
                if not confirmed(prev_seq_y, receipt):
                    self.project_to_controller(phase="抓包让格回执复核", save_snapshot=True, refresh_advisor=True)
                    return st, False
                st = self.project_to_controller(phase="抓包让格同步", save_snapshot=True, refresh_advisor=True)
                if cell in self.state.board_units or cell in self.state.summon_board_cells:
                    continue

            prev_seq = self.state.last_seq
            facing = str(getattr(pu, "facing", "right") or "right")
            if not self._prepare_live_action_view(st, on_status=on_status, stop_event=stop_event):
                return st, None
            receipt = self._deploy_packet_bench(cand_slot, col, row, facing, st, pu_name)
            self.trace.actions_executed += 1
            actions_log.append(f"部署 {pu_name}->({col},{row}) {facing}")
            deploys += 1
            if not confirmed(prev_seq, receipt):
                self.project_to_controller(phase="抓包部署回执复核", save_snapshot=True, refresh_advisor=True)
                return st, False
            st = self.project_to_controller(phase="抓包部署同步", save_snapshot=True, refresh_advisor=True)
        return st, True

    def _deploy_packet_bench(self, slot: int, col: int, row: int, facing: str,
                             st: LiveScreenState, name: str) -> PendingReceipt:
        """Reuse the current unobstructed Win32 probe for the same grip as OCR mode."""
        grip = None
        sample, self._win32_bench_frame = self._win32_bench_frame, None
        if sample is not None and st.shop_expanded:
            timestamp, image = sample
            if (time.monotonic() - timestamp <= 0.5 and image.ndim == 3 and image.shape[2] in (3, 4)
                    and image.shape[:2] == (self.actor.h, self.actor.w)):
                grip = self.owner.vision.bench_grip_point(image, slot, self.actor.k)
        self.actor.deploy_from_bench(slot, col, row, facing, shop_expanded=bool(st.shop_expanded),
                                     unit_name=name, **({"grip": grip} if grip is not None else {}))
        receipt = PendingReceipt(self.state, "layout", slot=slot, target=(col, row), facing=facing, name=name)
        receipt.shop_expanded = bool(st.shop_expanded)
        if grip is not None:
            receipt.grip = (grip.x, grip.y)
        return receipt

    def _requires_live_camera(self) -> bool:
        # OCR inspection is optional. A real touch still needs a readable HUD.
        return self._receipt_context is not None or (
            isinstance(self.actor, NativeMaaActions) and not self.actor.dry_run
        )

    def _probe_live_frame_ui(self) -> tuple[bool | None, bool | None]:
        """单次零 OCR 毫秒级截屏采样，同时返回 `(商店抽屉是否展开, 左侧详情面板是否打开)`。"""
        self._last_probe_cancel_btn = None
        self._shop_input_blocked = False
        self._win32_bench_frame = None
        actor = self.actor
        owner = self.owner
        if actor is None or owner is None:
            return None, None
        ctrl = getattr(actor, "ctrl", None)
        vis = getattr(owner, "vision", None)
        if ctrl is None or vis is None:
            return None, None
        try:
            job = ctrl.post_screencap().wait()
            img = job.get() if getattr(job, "succeeded", False) else None
            if img is None or getattr(img, "size", 0) == 0:
                return None, None
            if float(img.max()) <= 0.0:
                return None, None
            k_val = float(getattr(actor, "k", 1.0) or 1.0)
            shop_exp: bool | None = None
            if hasattr(vis, "is_shop_expanded_fast"):
                shop_exp = bool(vis.is_shop_expanded_fast(img, k=k_val))
            detail_open: bool | None = None
            if hasattr(vis, "has_detail_panel"):
                detail_open = bool(vis.has_detail_panel(img))
            if self._requires_live_camera():
                self._shop_input_blocked = bool(
                    detail_open or img.shape[:2] != (actor.h, actor.w)
                    or not vis.has_ready_button_fast(img, k_val)
                    or (not self.state.in_promo_pick and vis._has_free_pick_prices(img))
                )
            if detail_open and hasattr(vis, "find_facing_cancel_button_fast"):
                c_pt = vis.find_facing_cancel_button_fast(img)
                if c_pt is not None:
                    ih, iw = img.shape[:2]
                    aw = int(getattr(actor, "w", iw) or iw)
                    ah = int(getattr(actor, "h", ih) or ih)
                    cx = int(round(c_pt[0] * (aw / max(1, iw))))
                    cy = int(round(c_pt[1] * (ah / max(1, ih))))
                    self._last_probe_cancel_btn = (cx, cy)
            # 零 OCR 视口与首领战（R14–R15）展开镜头右移半格同步：仅在展开且无详情遮罩的稳态帧每回合刷新一次，
            # 绝不在收起态误清 _shifted_hand_frame
            if (
                shop_exp is True
                and not detail_open
                and self.state.round_num is not None
            ):
                self._sync_live_theme_from_image(img, vis)
                geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
                if geo is not None and hasattr(geo, "update_viewport_from_image"):
                    try:
                        if self.state.theme == "terminal" and not self.state.in_promo_pick:
                            detected = classic_shop.panel_scale(img, geo)
                            if detected is not None and k_val != detected:
                                actor.k = k_val = detected
                                self._viewport_synced_round = None
                        if self._viewport_synced_round != self.state.round_num:
                            geo.update_viewport_from_image(img, k=k_val)
                            self._viewport_synced_round = self.state.round_num
                    except Exception:
                        pass
            if (self.state.is_coop_mode and self.state.round_num in (14, 15)
                    and self.state.is_rest_phase and not self.state.is_ready and not self.state.is_battle
                    and shop_exp is not None and detail_open is False and not self._shop_input_blocked):
                geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
                if geo is not None and hasattr(geo, "confirm_boss_rest_camera"):
                    geo.confirm_boss_rest_camera(img, shop_expanded=shop_exp)
            if (shop_exp is True and detail_open is False and getattr(actor, "win32_seize", False) is True
                    and hasattr(vis, "bench_grip_point")):
                self._win32_bench_frame = (time.monotonic(), img)
            return shop_exp, detail_open
        except Exception:
            return None, None

    def _sync_live_theme_from_image(self, img: Any, vis: Any) -> None:
        """零 OCR 同步界面主题皮肤（terminal/closure/ursus），确保非经典皮肤下商店卡槽与复核坐标一致。"""
        if img is None or vis is None or not hasattr(vis, "detect_shop_theme"):
            return
        try:
            det = vis.detect_shop_theme(img, default=self.state.theme or "terminal")
            if isinstance(det, str) and det in ("terminal", "closure", "ursus") and det != self.state.theme:
                self.state.theme = det
        except Exception:
            pass

    def _probe_live_shop_expanded(self) -> bool | None:
        """通过实机控制器做一次零 OCR 毫秒级像素采样，判断商店抽屉当前是否真的展开。"""
        shop_exp, _detail_open = self._probe_live_frame_ui()
        return None if self._shop_input_blocked else shop_exp

    def _wait_for_live_drawer(self, expanded: bool, stop_event: threading.Event | None) -> bool:
        def sample():
            if self._retry_interrupted(stop_event):
                return None
            return self._probe_live_shop_expanded()

        def wait():
            if stop_event is not None:
                stop_event.wait(.09)
            else:
                time.sleep(.09)

        return wait_for_drawer(sample, wait, expanded=expanded)

    def _dismiss_live_detail_if_open(
        self,
        st: LiveScreenState,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> bool:
        """
        零 OCR 检测左侧详情面板或滞留的选朝向白菱形：
          1. 若检测到选朝向红色「X 点击取消」按钮，直接点击取消退出选朝向态；
          2. 否则安全点空白棋盘格关闭详情并等待镜头归位；若复检仍未关闭则降级点击 blank_dismiss_point 脱困。
        """
        _shop_exp, detail_open = self._probe_live_frame_ui()
        if not detail_open or self.actor is None:
            return False
        cancel_pt = self._last_probe_cancel_btn
        if cancel_pt is not None and hasattr(self.actor, "click"):
            if on_status is not None:
                on_status("[抓包清遮罩] 检测到选朝向红色「点击取消」按钮，直接点击退出选朝向态...")
            try:
                self.actor.click(PixelPoint(cancel_pt[0], cancel_pt[1]), "点击取消选朝向")
                self._last_probe_cancel_btn = None
                time.sleep(0.34)
            except (AutoInputStopped, InputChannelError):
                raise
            except Exception:
                pass
            return True
        if on_status is not None:
            on_status("[抓包清遮罩] 检测到左侧详情面板打开（会触发镜头拉近偏移），先关闭详情等待镜头归位...")
        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
        try:
            if hasattr(self.actor, "dismiss_detail_safe"):
                occ = set(self.state.board_units.keys()) | set(self.state.summon_board_cells.keys())
                self.actor.dismiss_detail_safe(occ, geo, shop_expanded=bool(st.shop_expanded))
            elif hasattr(self.actor, "dismiss_detail"):
                self.actor.dismiss_detail()
            time.sleep(0.30)
            _s2, still_open = self._probe_live_frame_ui()
            if still_open:
                cancel_pt2 = self._last_probe_cancel_btn
                if cancel_pt2 is not None and hasattr(self.actor, "click"):
                    self.actor.click(PixelPoint(cancel_pt2[0], cancel_pt2[1]), "点击取消选朝向")
                    self._last_probe_cancel_btn = None
                    time.sleep(0.34)
                elif hasattr(self.actor, "dismiss_detail"):
                    self.actor.dismiss_detail()
                    time.sleep(0.28)
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception:
            pass
        return True

    def _ensure_live_shop_closed_if_needed(
        self,
        st: LiveScreenState,
        *,
        on_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Close once per open drawer. Never choose a drag origin from the requested state."""
        if self._retry_interrupted(stop_event):
            return False
        expanded = self._probe_live_shop_expanded()
        if expanded is None:
            # An offline actor without a frame provider has no drawer to operate.
            return not self._requires_live_camera()
        st.shop_expanded = self.state.shop_expanded = expanded
        if not expanded:
            return True
        if self._retry_interrupted(stop_event):
            return False
        if on_status:
            on_status("[抓包收起商店] 拖动前收起商店，确认镜头稳定后再操作")
        if hasattr(self.actor, "ensure_shop_closed"):
            self.actor.ensure_shop_closed(True)
        else:
            geo = getattr(self.owner, "geo", None) or getattr(self.actor, "geo", None)
            if not hasattr(self.actor, "click") or not hasattr(geo, "open_or_close_shop_btn"):
                return not self._requires_live_camera()
            self.actor.click(geo.open_or_close_shop_btn(st.width, st.height, self._actor_scale()), "收起商店")
            time.sleep(.42)

        if not self._wait_for_live_drawer(False, stop_event):
            if on_status:
                on_status("[抓包商店] 未确认收起，先重新识别，本次未拖动")
            return False
        st.shop_expanded = self.state.shop_expanded = False
        self._win32_bench_frame = None
        return True

    def _prepare_live_action_view(
        self, st: LiveScreenState, *,
        on_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        retry: bool = False,
        shop: bool = False,
    ) -> bool:
        """Choose the actual camera before acting. Discard plans invalidated during a toggle."""
        if self._retry_interrupted(stop_event):
            return False
        if self.state.in_promo_pick != bool(getattr(st, "in_promo_pick", False)):
            return False
        if shop and self.state.in_promo_pick:
            # Only card selection needs the open drawer. A model-authorized
            # sale to free a bench slot still uses the normal drag camera.
            return self._ensure_live_shop_open_if_needed(
                st, on_status=on_status, stop_event=stop_event,
            ) is not None

        def snapshot():
            s = self.state
            # The slot count changes card coordinates even if every name is
            # unchanged. Keep the local drawer state out of this comparison.
            return (
                s.match_epoch, s.round_num, s.is_rest_phase, s.is_battle, s.is_ready,
                s.in_promo_pick, s.money, s.level, s.shop_capacity, s.shop_cards,
                s.refresh_cost, s.free_refreshes, s.upgrade_cost, s.frozen,
                s.roster_known, s.hand_full, s.deploy_cap, s.remaining_deploy,
                s.bench_units, s.board_units, s.equip_bag, s.summon_board_cells,
            )

        # A retry already has an outstanding receipt. Its caller polls for late
        # acknowledgements immediately after the drawer settles and before re-sending.
        poll = self._requires_live_camera() and not retry
        before = deepcopy(snapshot()) if poll else None

        def current():
            if self._retry_interrupted(stop_event):
                return False
            if not poll:
                return True
            for event in self.source.poll_events(timeout=0.0):
                if event.seq > self.state.last_seq:
                    self._consume_events([event])
            if self._check_source_unreadable() is not None:
                return False
            if (snapshot() != before or self.state.round_num != getattr(st, "round_num", self.state.round_num)
                    or not (self.state.is_rest_phase or self.state.in_promo_pick)
                    or self.state.is_battle or self.state.is_ready):
                if on_status:
                    on_status("[抓包商店] 回合、候选或阵容已变，放弃原操作并重新决策")
                return False
            return True

        if not current():
            return False
        if shop:
            if self._ensure_live_shop_open_if_needed(st, on_status=on_status, stop_event=stop_event) is None:
                return False
        else:
            self._dismiss_live_detail_if_open(st, on_status=on_status)
            if not self._ensure_live_shop_closed_if_needed(st, on_status=on_status, stop_event=stop_event):
                return False
        return current()

    def _prepare_live_offer(
        self, st: LiveScreenState, *, stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
    ) -> bool | None:
        """A second band_bonus offer animates with both shop controls greyed out.

        Wait for the free tags. Only a positive closed label may toggle the drawer.
        Return None if the offer changes or the UI is still ambiguous.
        """
        vis, actor = self.owner.vision, self.actor
        turn = (self.state.match_epoch, st.round_num)
        expected = {i: c.name for i, c in st.shop_cards.items() if c.name and not c.bought}

        def still_current() -> bool:
            if self._retry_interrupted(stop_event):
                return False
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            state = self.state
            return (
                (state.match_epoch, state.round_num) == turn and state.in_promo_pick
                and not state.is_ready and not state.is_battle and self._check_source_unreadable() is None
                and expected == {i: c["name"] for i, c in state.shop_cards.items()
                                 if c.get("name") and not c.get("bought")}
            )

        reopened = False
        closed = 0
        visible = 0
        for n in range(10):
            if n:
                if stop_event is None:
                    time.sleep(0.14)
                elif stop_event.wait(0.14):
                    return None
            if not still_current():
                return None
            job = actor.ctrl.post_screencap().wait()
            img = job.get() if job.succeeded else None
            if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
                    or vis.has_detail_panel(img)):
                closed = visible = 0
                continue
            if st.theme == "terminal":
                measured = classic_shop.panel_scale(img, self.owner.geo)
                if measured is not None:
                    actor.k = measured
            if vis._has_free_pick_prices(img):
                visible += 1
                closed = 0
                if visible < 2:
                    continue
            else:
                visible = 0
                if n < 2:
                    continue
                self.trace.ocr_calls += 1
                with vis.same_frame_ocr(self._receipt_context, img):
                    label = vis.shop_toggle_expanded(self._receipt_context, img)
                    if label is False and not reopened and vis.has_ready_button_fast(img, actor.k):
                        closed += 1
                        if closed >= 2 and still_current() and not vis.has_facing_prompt(
                            self._receipt_context, img, include_sell=True,
                        ):
                            if on_status:
                                on_status("[抓包晋升] 两帧读到「展开」，打开商店后重新核对免费卡")
                            actor.ensure_shop_open(False)
                            reopened = True
                        continue
                    closed = 0
                    if n < 6 or label is False:
                        continue
                    screen = vis.read_state(self._receipt_context, img, k=actor.k, read_shop=True)
                    if (not screen.in_promo_pick or screen.is_ready or screen.is_battle
                            or screen.round_num != st.round_num or not expected
                            or any(i not in screen.shop_cards or screen.shop_cards[i].uncertain
                                   or screen.shop_cards[i].name != name or screen.shop_cards[i].price != 0
                                   for i, name in expected.items())):
                        continue
            if not still_current():
                return None
            st.shop_expanded = self.state.shop_expanded = True
            self._refresh_shop_targets(st)
            return reopened
        if on_status:
            on_status("[抓包晋升] 免费卡尚未确认，保留当前选择，等待重新识别")
        return None

    def _ensure_live_shop_open_if_needed(
        self,
        st: LiveScreenState,
        *,
        on_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool | None:
        """
        在执行购买/刷新/升级/冻结等商店动作前，零 OCR 核验客户端商店抽屉是否已展开：
          - 若已展开则零点击直接放行；
          - 若处于收起态（如切回合或拖拽干员后收起），自动点击右下角展开按钮并静等滑出完成。
        返回 True 表示已点展开，False 表示无需切换，None 表示暂不能确认晋升卡。
        """
        self._dismiss_live_detail_if_open(st, on_status=on_status)
        if st.in_promo_pick and self._receipt_context is not None:
            return self._prepare_live_offer(st, stop_event=stop_event, on_status=on_status)
        previous_scale = self._actor_scale()
        expanded = self._probe_live_shop_expanded()
        if expanded is None:
            return None if self._requires_live_camera() else False
        if not expanded:
            if self._retry_interrupted(stop_event):
                return None
            self._open_live_shop(on_status=on_status)
            if self._requires_live_camera():
                if not self._wait_for_live_drawer(True, stop_event):
                    if on_status:
                        on_status("[抓包商店] 展开动画尚未稳定，重新识别后再操作")
                    return None
            else:
                self._probe_live_shop_expanded()
        st.shop_expanded = self.state.shop_expanded = True
        self._refresh_shop_targets(st)
        if on_status is not None and previous_scale != self._actor_scale():
            on_status(f"[抓包商店校准] 实测缩放 {self._actor_scale():.0%}，已同步选卡、确认及整备区坐标")
        return not expanded

    def _open_live_shop(self, *, on_status: Callable[[str], None] | None) -> None:
        if on_status is not None:
            on_status("[抓包展开商店] 检测到客户端商店处于收起态，先点击展开商店再执行操作...")
        if self.actor is not None and hasattr(self.actor, "ensure_shop_open"):
            try:
                self.actor.ensure_shop_open(False)
                time.sleep(0.15)
            except (AutoInputStopped, InputChannelError):
                raise
            except Exception:
                pass

    def _sync_live_shop_expanded(self, st: LiveScreenState) -> None:
        """零 OCR 同步实际商店展开态，防止卖出/穿装/换位拖拽后仍沿用过期的 shop_expanded 坐标。"""
        expanded = self._probe_live_shop_expanded()
        if expanded is not None:
            st.shop_expanded = bool(expanded)
            self.state.shop_expanded = bool(expanded)

    def _review_price_conflict(
        self, exc: AlphaArkPriceMismatch, st: LiveScreenState, *,
        stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> str | None:
        """A decision conflict precedes all input. Never acknowledge, pay or edit prices here."""
        from .packet_ocr_review import read_shop_price

        card = st.shop_cards.get(exc.slot)
        turn = (self.state.match_epoch, st.round_num)
        if (self._receipt_context is None or self.actor is None or getattr(self.actor, "dry_run", False)
                or str(getattr(self.source, "source_kind", "")).startswith("replay")
                or st.round_num is None or st.money is None or st.in_promo_pick or not st.is_rest_phase
                or st.is_ready or st.is_battle or card is None or card.bought or card.uncertain
                or not card.name or card.name != exc.name or card.price != exc.observed
                or type(exc.observed) is not int or type(exc.expected) is not int
                or min(exc.observed, exc.expected) < 0 or exc.expected == exc.observed):
            return None

        def current_price() -> int | None:
            if self._retry_interrupted(stop_event):
                return None
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            state = self.state
            rec = state.shop_cards.get(exc.slot)
            if (self._check_source_unreadable() is not None or (state.match_epoch, state.round_num) != turn
                    or not state.is_rest_phase or state.is_ready or state.is_battle or state.in_promo_pick
                    or not state.roster_known or state.money != st.money or not rec or rec.get("bought")
                    or rec.get("name") != card.name or rec.get("kind") != card.kind):
                return None
            return rec.get("price")

        # 折叠抽屉穿装/拖拽后紧跟卡价冲突时，先确保展开商店抽屉，避免 read_shop_price 因收店态直接失败。
        need_open = not st.shop_expanded or not self.state.shop_expanded
        if not need_open:
            vis_cur = getattr(self.owner, "vision", None)
            ctrl_cur = getattr(self.actor, "ctrl", None)
            if vis_cur is not None and ctrl_cur is not None and hasattr(vis_cur, "is_rest_ui_ready_fast"):
                try:
                    j_chk = ctrl_cur.post_screencap().wait()
                    img_chk = j_chk.get() if getattr(j_chk, "succeeded", False) else None
                    if (
                        img_chk is not None
                        and getattr(img_chk, "size", 0) > 0
                        and img_chk.shape[:2] == (self.actor.h, self.actor.w)
                        and not vis_cur.has_detail_panel(img_chk)
                        and vis_cur.is_rest_ui_ready_fast(img_chk, k=self.actor.k) == (True, False)
                    ):
                        need_open = True
                except Exception:
                    pass
        if need_open:
            if self._ensure_live_shop_open_if_needed(st, on_status=on_status, stop_event=stop_event) is None:
                return None

        conflicts = 0
        for attempt in (1, 2):
            if on_status:
                on_status(f"[抓包卡价复核] R{st.round_num} #{exc.slot}「{card.name}」"
                          f"抓包 {exc.observed} 金，模型 {exc.expected} 金，重读 {attempt}/2")
            if stop_event is None:
                time.sleep(0.15)
            elif stop_event.wait(0.15):
                return None
            if current_price() not in (exc.observed, exc.expected):
                return None
            price = read_shop_price(
                owner=self.owner, actor=self.actor, context=self._receipt_context, trace=self.trace,
                round_num=st.round_num, money=st.money, slot=exc.slot, kind=card.kind, name=card.name,
            )
            latest = current_price()
            if latest is None:
                return None
            if price == latest == exc.expected:
                return "retry"
            if price == latest == exc.observed:
                conflicts += 1
        # A persistent discount conflict is safe to skip only on a populated, known board.
        if (conflicts == 2 and self._read_manual_control_safe().get("force_continue")
                and self.state.board_units and all(unit.get("name") for unit in self.state.board_units.values())):
            return "finish"
        return None

    def _review_missing_shop_update(
        self, prev_seq: int, receipt: PendingReceipt, *, stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
    ) -> bool:
        """A screen can confirm success, but only real packets can advance the live inventory."""
        from .packet_ocr_review import inspect_target, read_shop_observation, shop_snapshot_current

        args = dict(owner=self.owner, actor=self.actor, context=self._receipt_context, trace=self.trace)
        late_ack = False

        def current() -> bool:
            nonlocal late_ack
            if self._retry_interrupted(stop_event):
                return False
            late_ack = self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0)
            return (not late_ack and not self._retry_interrupted(stop_event)
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and shop_snapshot_current(receipt, self.state))

        action = {"buy": "购买", "refresh": "刷新", "freeze": "冻结", "upgrade": "升本"}[receipt.kind]
        if on_status:
            on_status(f"[抓包复核] {action}后未收到商店更新，OCR 核对卡位和余额")
        try:
            seen = read_shop_observation(receipt, **args)
            if not current():
                return late_ack
            if seen is None:
                if on_status:
                    on_status("[抓包复核] 卡位或资金证据不足，不重复操作")
                return False
            if seen.target is not None:
                if on_status:
                    on_status(f"[抓包复核] 发现新增{seen.target.label}，点开详情查名")
                if not inspect_target(seen.target, **args, round_num=receipt.round, before_click=current):
                    return late_ack
            else:
                # A shop refresh, freeze or upgrade has no operator to inspect.
                # Require two independent frames, including every visible offer.
                time.sleep(0.12)
                if not current():
                    return late_ack
                if seen != read_shop_observation(receipt, **args):
                    return False
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception as exc:
            if on_status:
                on_status(f"[抓包复核] 商店读屏失败，不重复操作：{type(exc).__name__}")
            return False

        matched = self._wait_for_ack_or_delta(
            prev_seq, receipt, stop_event=stop_event, timeout=min(self.ack_timeout_sec, .6))
        if self._retry_interrupted(stop_event) or receipt.rejected or receipt.interrupted(self.state):
            return False
        if matched and not shop_snapshot_current(receipt, self.state):
            if seen.target is not None:
                self.trace.ocr_assisted_acks += 1
            if on_status:
                on_status("[抓包复核] 复核期间收到对应回执与状态更新，继续抓包托管")
            return True
        if not shop_snapshot_current(receipt, self.state):
            return False
        if seen.unchanged:
            if self._force_continue_enabled() and not matched:
                receipt.verified_unchanged = True
                self.trace.degraded_reason = ""
                self.trace.ocr_unchanged_skips += 1
                if on_status:
                    on_status(f"[抓包复核] 两帧商店与余额 {seen.money} 金均未变，跳过此次操作，继续抓包托管")
            return False

        self.trace.ocr_receipts_confirmed += 1
        self.trace.degraded_reason = "ocr_confirmed_waiting_sync"
        if on_status:
            label = f"{seen.target.label}「{seen.target.name}」" if seen.target else action
            on_status(f"[抓包复核] 已核实{label}和余额 {seen.money} 金，等待抓包同步，本回合由 OCR 继续")
        return False

    def _review_missing_move(
        self, prev_seq: int, receipt: PendingReceipt, *, can_repeat: bool,
        stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool | None:
        """Check both endpoints after any pending facing gesture and before replaying a drag."""
        from .packet_ocr_review import (
            inspect_target,
            is_in_place_turn,
            movement_snapshot_current,
            movement_target,
            open_move_drawer,
        )

        if is_in_place_turn(receipt):
            return None if can_repeat else False

        late_ack = False

        def current() -> bool:
            nonlocal late_ack
            if self._retry_interrupted(stop_event):
                return False
            late_ack = self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0)
            return (not late_ack and not self._retry_interrupted(stop_event)
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and movement_snapshot_current(receipt, self.state))

        if self.actor is None or getattr(self.actor, "dry_run", False) or not current():
            return late_ack
        try:
            if self._probe_live_frame_ui() == (False, False):
                opened = open_move_drawer(
                    receipt, owner=self.owner, actor=self.actor, context=self._receipt_context,
                    trace=self.trace, before_click=current,
                )
                # Confirm the zoom and refresh the viewport before looking up either endpoint.
                if not opened or self._probe_live_frame_ui() != (True, False):
                    if late_ack or not current():
                        return late_ack
                    if on_status:
                        on_status("[抓包复核] 未确认商店展开或画面已变化，不重复拖动")
                    return False
                if not current():
                    return late_ack
                if on_status:
                    on_status("[抓包复核] 两帧读到「展开」，已打开商店，重新定位移动起点和落点")
            target = movement_target(receipt, owner=self.owner, actor=self.actor)
            if target is None or (not target.completed and not can_repeat):
                if not current():
                    return late_ack
                if on_status:
                    on_status("[抓包复核] 无法核实移动结果或已达重试上限，不重复拖动")
                return False
            if on_status:
                on_status(f"[抓包复核] 未收到移动更新，核对起点、落点和{target.label}的干员名称")
            checked = inspect_target(
                target, owner=self.owner, actor=self.actor, context=self._receipt_context,
                round_num=receipt.round, trace=self.trace, before_click=current,
            )
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception as exc:
            if on_status:
                on_status(f"[抓包复核] 移动读屏失败，不重复拖动：{type(exc).__name__}")
            return False
        if late_ack or not current():
            if late_ack and checked:
                self.trace.ocr_assisted_acks += 1
                if on_status:
                    on_status(f"[抓包复核] 「{target.name}」移动复核期间收到对应回执与状态更新，继续抓包托管")
            return late_ack
        if not checked:
            if on_status:
                on_status("[抓包复核] 移动查名或前后画面不一致，不重复拖动")
            return False
        if not target.completed:
            if on_status:
                on_status(f"[抓包复核] 「{target.name}」仍在原位且落点为空，允许限次重试")
            return None
        # A name confirms position, not facing. The packet inventory is still stale.
        self.trace.ocr_receipts_confirmed += 1
        self.trace.degraded_reason = "ocr_confirmed_waiting_sync"
        if on_status:
            on_status(f"[抓包复核] 已核实「{target.name}」移至{target.label}，等待抓包同步，本回合由 OCR 继续")
        return False

    def _review_timeout(
        self, prev_seq: int, receipt: PendingReceipt, *,
        can_repeat: bool, stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool | None:
        """True confirms the action, False forbids replay, None keeps the bounded retry policy."""
        from .packet_ocr_review import (
            check_equip_source,
            inspect_target,
            is_in_place_turn,
            review_target,
            shop_snapshot_current,
        )

        target = review_target(receipt, self.state, prev_seq)
        if target is None:
            if (shop_snapshot_current(receipt, self.state)
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and self.actor is not None and not getattr(self.actor, "dry_run", False)):
                return self._review_missing_shop_update(prev_seq, receipt, stop_event=stop_event, on_status=on_status)
            if receipt.kind in ("layout", "bench") and not can_repeat and not is_in_place_turn(receipt):
                return self._review_missing_move(
                    prev_seq, receipt, can_repeat=False, stop_event=stop_event, on_status=on_status,
                )
            if receipt.kind in {"sell", "sell_equip", "buy", "upgrade", "equip"}:
                if on_status:
                    on_status("[抓包复核] 缺少可查证的干员或交易变化，停止重复操作")
                return False
            return None
        if (not self._read_manual_control_safe().get("click_inspect_uncertain", True)
                or self.actor is None or getattr(self.actor, "dry_run", False)):
            return False

        packet_target = target
        late_ack = False

        def still_current() -> bool:
            # OCR may take long enough for an acknowledgement, manual takeover
            # or the next round to arrive. Drain again before touching the game.
            nonlocal late_ack
            if self._retry_interrupted(stop_event):
                return False
            late_ack = self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0)
            if self._retry_interrupted(stop_event):
                late_ack = False
                return False
            return (not late_ack and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and review_target(receipt, self.state, prev_seq) == packet_target)

        try:
            if target.retry_equip_slot is not None:
                item = (receipt.bag.get(target.retry_equip_slot) or {}).get("name")
                target = check_equip_source(target, item, owner=self.owner, actor=self.actor)
            if not target.completed and not can_repeat:
                return False
            if on_status:
                on_status(f"[抓包复核] 回执超时，准备核对{target.label}的干员名称和资金")
            clicks_before = self.trace.confirm_view_clicks
            verified = inspect_target(
                target, owner=self.owner, actor=self.actor, context=self._receipt_context,
                round_num=receipt.round, trace=self.trace, before_click=still_current,
            )
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception as exc:
            if on_status:
                on_status(f"[抓包复核] 详情查名失败，停止重复操作：{type(exc).__name__}")
            return False
        if late_ack:
            return True
        if not verified:
            if on_status:
                reason = ("详情或复核后的画面不一致" if self.trace.confirm_view_clicks > clicks_before
                          else "查名前未确认卡位、回合或余额，未点击干员")
                on_status(f"[抓包复核] {target.label} {reason}，不重复操作")
            return False
        if not still_current():
            return late_ack
        if not target.completed:
            if on_status:
                on_status(f"[抓包复核] 「{target.name}」与操作前状态一致，按原次数限制重试")
            return None
        self.trace.ocr_receipts_confirmed += 1
        if target.empty_equip_slot is not None:
            self.trace.degraded_reason = "ocr_confirmed_waiting_sync"
            if on_status:
                on_status(f"[抓包复核] 已核实「{target.name}」新增装备，等待抓包同步，本回合由 OCR 继续")
            return False
        self.trace.degraded_reason = ""
        if on_status:
            on_status(f"[抓包复核] {target.label}「{target.name}」、{target.money} 金与抓包一致，"
                      "确认动作已完成，继续抓包托管")
        return True

    def _wait_ack_with_retry(
        self,
        prev_seq: int,
        action_label: str,
        retry_fn: Callable[[], None] | None,
        *,
        retries: int,
        pause_on_timeout: bool,
        on_status: Callable[[str], None] | None,
        stop_event: threading.Event | None = None,
        is_shop_action: bool = False,
        is_equip_action: bool = False,
        live_state: LiveScreenState | None = None,
        facing_target: tuple[int, int, str] | None = None,
        receipt: PendingReceipt | None = None,
    ) -> tuple[bool, bool]:
        """
        等待动作回执（支持选朝向轮盘原地补滑脱困、收起商店自动展开、点空白清选中 + 重试 + 超时按热开关恢复）。
        返回 `(ack_ok, paused_for_manual)`。
        """
        if receipt is None:
            receipt = (PendingReceipt(self.state, "layout", target=facing_target[:2], facing=facing_target[2])
                       if facing_target else PendingReceipt(self.state, ""))
        if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event):
            return True, False
        if self.trace.degraded_reason != "ack_timeout":
            return False, False

        attempts = max(0, int(retries))
        # The last pass is review-only, including when automatic retries are disabled.
        review_enabled = self._receipt_context is not None
        for attempt_idx in range(1, attempts + 1 + int(review_enabled)):
            if self._retry_interrupted(stop_event):
                return False, False
            # Check for late data before *any* recovery gesture. A partial
            # update (e.g. the original slot has emptied) rules out replay.
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0):
                return True, False
            if self._retry_interrupted(stop_event):
                return False, False
            if not receipt.can_retry(self.state):
                if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event,
                                               timeout=min(self.ack_timeout_sec, 1.0)):
                    return True, False
                if self._retry_interrupted(stop_event):
                    return False, False
            if review_enabled:
                outcome = self._review_timeout(
                    receipt=receipt, prev_seq=prev_seq, stop_event=stop_event, on_status=on_status,
                    can_repeat=attempt_idx <= attempts and retry_fn is not None,
                )
                if self._retry_interrupted(stop_event):
                    return False, False
                if receipt.verified_unchanged:
                    return False, False
                if outcome is True:
                    return True, False
                if outcome is False:
                    break
            if attempt_idx > attempts or not receipt.can_retry(self.state):
                break
            self.trace.degraded_reason = ""
            # 若部署/换位卡在白色四方向选朝向轮盘，先原地补滑锁朝向（免从已空整备格重复拖拽）
            geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
            # Equipping hides the shop too. A hidden drawer alone is not a facing wheel.
            is_in_place_turn = (
                receipt.kind == "layout"
                and receipt.origin is not None
                and receipt.origin == receipt.target
            )
            drag_receipt = receipt.kind in ("layout", "bench", "sell", "equip", "sell_equip")
            move_review = review_enabled and receipt.kind in ("layout", "bench") and not is_in_place_turn
            probe_for_closed_drag = (
                not is_shop_action
                and (is_equip_action or drag_receipt)
                and (receipt.shop_expanded is False or not self.state.shop_expanded)
            )
            ui = (
                self._probe_live_frame_ui()
                if (facing_target is not None or move_review or probe_for_closed_drag)
                else (None, None)
            )
            skip_overlay_gestures = (
                ui == (True, False)
                or (move_review and ui[1] is not True)
                or (probe_for_closed_drag and ui == (False, False) and not self._shop_input_blocked)
            )
            if (
                facing_target is not None and not skip_overlay_gestures
                and self.actor is not None
                and geo is not None
                and hasattr(self.actor, "aim_on_tile")
                and hasattr(geo, "facing_aim_segment")
            ):
                fc, fr, fdir = int(facing_target[0]), int(facing_target[1]), str(facing_target[2] or "right")
                w_cur = int(getattr(live_state, "width", self.state.width) or self.state.width)
                h_cur = int(getattr(live_state, "height", self.state.height) or self.state.height)
                if on_status is not None:
                    on_status(f"[抓包补滑朝向] {action_label} 未收包，先原地沿 {fdir} 补滑越过选朝向菱形边界...")
                try:
                    p0, aim_end = geo.facing_aim_segment(fc, fr, fdir, w_cur, h_cur)
                    self.actor.aim_on_tile(p0, aim_end, label=f"补滑朝向:{action_label}")
                    self.trace.actions_executed += 1
                except (AutoInputStopped, InputChannelError):
                    raise
                except Exception:
                    pass
                if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event,
                                               timeout=min(self.ack_timeout_sec, 1.4)):
                    return True, False
                if self._retry_interrupted(stop_event):
                    return False, False
                if not receipt.can_retry(self.state):
                    break

            reopened = False
            if is_shop_action and live_state is not None:
                reopened = self._ensure_live_shop_open_if_needed(
                    live_state, on_status=on_status, stop_event=stop_event,
                )
                if reopened is None:
                    break
            if skip_overlay_gestures:
                if on_status is not None:
                    on_status(f"[抓包复核] {action_label} 先检查画面和移动位置")
            elif not reopened:
                if on_status is not None:
                    on_status(
                        f"[抓包复核] {action_label} 等待回执超时，先检查残余选中状态"
                    )
                if self.actor is not None:
                    try:
                        cancelled_via_red_x = False
                        if facing_target is not None and live_state is not None:
                            _sp_r, det_r = self._probe_live_frame_ui()
                            if det_r and self._last_probe_cancel_btn is not None and hasattr(self.actor, "click"):
                                c_pt = self._last_probe_cancel_btn
                                self.actor.click(PixelPoint(c_pt[0], c_pt[1]), "点击取消选朝向")
                                self._last_probe_cancel_btn = None
                                time.sleep(0.34)
                                cancelled_via_red_x = True
                        if not cancelled_via_red_x:
                            if hasattr(self.actor, "dismiss_detail_safe"):
                                occ_r = set(self.state.board_units.keys()) | set(self.state.summon_board_cells.keys())
                                if facing_target is not None:
                                    # 排除选朝向白菱形覆盖的周围格（曼哈顿距离<=3），防止点在白菱形内部无法取消
                                    fc_ex, fr_ex = int(facing_target[0]), int(facing_target[1])
                                    occ_r |= {
                                        (cc, rr)
                                        for cc in range(BOARD_COLS)
                                        for rr in range(4)
                                        if abs(cc - fc_ex) + abs(rr - fr_ex) <= 3
                                    }
                                self.actor.dismiss_detail_safe(
                                    occ_r,
                                    geo,
                                    shop_expanded=bool(getattr(live_state, "shop_expanded", self.state.shop_expanded)),
                                )
                                time.sleep(0.24)
                            elif hasattr(self.actor, "dismiss_detail"):
                                self.actor.dismiss_detail()
                                time.sleep(0.20)
                            else:
                                time.sleep(0.22)
                    except (AutoInputStopped, InputChannelError):
                        raise
                    except Exception:
                        pass
            elif on_status is not None:
                on_status(f"[抓包复核] {action_label} 商店已重新展开，检查迟到的回执")
            # 先再刷一次抓包流，避免回执只是晚到 0.2s 导致误重复点击
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0):
                return True, False
            if self._retry_interrupted(stop_event):
                return False, False
            if not receipt.can_retry(self.state):
                break
            if (review_enabled and receipt.kind in ("sell", "equip")
                    and (not self._read_manual_control_safe().get("click_inspect_uncertain", True)
                         or self._retry_interrupted(stop_event))):
                break
            if review_enabled and receipt.kind in ("layout", "bench") and retry_fn is not None and not is_in_place_turn:
                # A pending facing wheel must be resolved before a detail panel can be opened.
                reviewed = self._review_missing_move(
                    prev_seq, receipt, can_repeat=True, stop_event=stop_event, on_status=on_status,
                )
                if self._retry_interrupted(stop_event):
                    return False, False
                if reviewed is True:
                    return True, False
                if reviewed is False:
                    break
            if retry_fn is not None:
                # OCR verifies positions with the drawer open. Re-establish the drag
                # camera and check late receipts again before repeating a gesture.
                if (live_state is not None and not is_shop_action and not receipt.promo and
                        (is_equip_action or receipt.kind in ("layout", "bench", "sell", "equip", "sell_equip"))):
                    prepared = self._prepare_live_action_view(
                        live_state, on_status=on_status, stop_event=stop_event, retry=True,
                    )
                    if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0):
                        return True, False
                    if self._retry_interrupted(stop_event):
                        return False, False
                    if not prepared or not receipt.can_retry(self.state):
                        break
                retry_fn()
                self.trace.actions_executed += 1
                if on_status is not None:
                    on_status(f"[抓包重试] {action_label} 已再次执行（{attempt_idx}/{attempts}）")
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event):
                return True, False
            if self.trace.degraded_reason != "ack_timeout":
                return False, False

        if self._retry_interrupted(stop_event):
            return False, False
        self.trace.degraded_reason = "ack_timeout"
        if on_status is not None:
            on_status(f"[抓包复核] {receipt.describe(self.state)} 可重试={receipt.can_retry(self.state)}")
        if self._force_continue_enabled() or (pause_on_timeout and not self._pause_after_error()):
            if on_status is not None:
                on_status(f"[强制继续] 「{action_label}」结果不明，不重复操作，交给回合恢复")
            self.project_to_controller(phase="抓包超时 · 强制继续", save_snapshot=True, refresh_advisor=False)
            return False, False
        if pause_on_timeout:
            self.trace.degraded_reason = "ack_timeout_paused"
            if on_status is not None:
                on_status(
                    f"[抓包暂停] 动作「{action_label}」未确认对应回执或状态变化，已自动切入「人工接管暂停」待命"
                    "（不会退出抓包；手动处理后在控制台点击「交还 AI」即可恢复自动操作）"
                )
            self.project_to_controller(phase="抓包超时暂停待命", save_snapshot=True, refresh_advisor=True)
            return False, True

        if on_status is not None:
            on_status(
                f"[抓包停手] 等待服务端协议回执超时（动作={action_label}，超时={self.ack_timeout_sec:.1f}s），为防误触已停手"
            )
        self.project_to_controller(phase="抓包回执超时停手", save_snapshot=True, refresh_advisor=True)
        return False, False

    def _handle_unsupported_version_entry(
        self,
        exc: BaseException,
        *,
        dry_run: bool,
        on_status: Callable[[str], None] | None,
        phase_label: str = "抓包版本未收录条目暂停",
    ) -> bool:
        """保留未知条目诊断。强制继续时跳过不兼容的决策，不能在旧名册上重试。"""
        paused = dry_run or self._pause_after_error()
        self.trace.degraded_reason = _UNSUPPORTED_VERSION_REASON_CODE
        if self.brain is not None:
            try:
                last_dec = getattr(self.brain, "last_decision", None)
                if not isinstance(last_dec, dict) or last_dec.get("reason_code") != _UNSUPPORTED_VERSION_REASON_CODE:
                    self.brain.last_decision = {
                        **(dict(last_dec) if isinstance(last_dec, dict) else {}),
                        "action": "pause_takeover",
                        "reason_code": _UNSUPPORTED_VERSION_REASON_CODE,
                        "entry_kind": str(getattr(exc, "entry_kind", "") or ""),
                        "unsupported_entries": list(getattr(exc, "entries", ()) or ()),
                        "unsupported_detail": str(exc),
                    }
                if not paused:
                    self.brain.last_decision["action"] = "force_continue"
            except Exception:
                pass
        if not paused:
            phase_label = "抓包版本未收录 · 强制继续"
        if on_status is not None:
            message = "已暂停，等待人工接管" if paused else "强制继续，跳过本回合剩余决策"
            on_status(f"[抓包版本] 未收录条目（reason_code={_UNSUPPORTED_VERSION_REASON_CODE}），{message}：{exc}")
        self.project_to_controller(phase=phase_label, save_snapshot=True, refresh_advisor=False)
        return paused

    @staticmethod
    def _alphaark_board_signature(
        seat: Any,
        pos: dict[int, tuple[int, int]] | None = None,
        dirs: dict[int, str] | None = None,
    ) -> tuple[Any, ...]:
        """Compose a stable identity/position/orientation/equipment signature of the AlphaArk board."""
        state = getattr(seat, "state", {}) or {}
        entries = state.get("board")
        if not entries:
            pieces = getattr(seat, "pieces", None)
            if isinstance(pieces, dict):
                entries = [dict(v, uid=k) for k, v in pieces.items()]
        rows: list[tuple[Any, ...]] = []
        for entry in entries or ():
            if not isinstance(entry, dict):
                continue
            try:
                uid = int(entry.get("uid") or 0)
            except (TypeError, ValueError):
                uid = 0
            cell = entry.get("cell")
            if pos is not None and uid in pos:
                cell = pos[uid]
            try:
                cell_t = (int(cell[0]), int(cell[1])) if cell is not None else None
            except (TypeError, ValueError, IndexError):
                cell_t = None
            face = entry.get("dir")
            if dirs is not None and uid in dirs:
                face = dirs[uid]
            items = tuple(sorted(
                str((item.get("name") if isinstance(item, dict) else item) or "")
                for item in (entry.get("items") or ())
            ))
            rows.append((
                str(entry.get("name") or ""),
                bool(entry.get("elite")),
                items,
                cell_t,
                str(face or ""),
            ))
        rows.sort(key=repr)
        return (str(state.get("map") or ""), tuple(rows))

    def _reposition_alphaark_board_packet_fast(
        self,
        st: LiveScreenState,
        actions_log: list[str],
        *,
        dry_run: bool,
        ack_retries: int,
        pause_on_timeout: bool,
        stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
    ) -> tuple[LiveScreenState, bool | None, bool]:
        """
        AlphaArk 采购结束后的纯抓包终局摆位调优：
        调用 `brain.layout(seat)` 计算最优站位与朝向，使用棋盘拖拽+定朝向执行换位/转向，
        优先使用棋盘协议回执确认。
        返回 `(latest_state, ok_without_degrade, paused_for_manual)`。
        """
        if (
            dry_run
            or self.actor is None
            or self.brain is None
            or self.owner is None
            or not getattr(self.brain, "is_alphaark", False)
            or not hasattr(self.brain, "layout")
            or not self.state.board_units
            or not (self.state.map_id or getattr(self.owner, "match_map_id", None))
            or not st.is_rest_phase
            or st.is_ready
            or self.trace.degraded_reason
        ):
            return st, True, False

        try:
            seat = self.brain.observe(self.owner, self._state_for_alphaark_observe(st))
            board_sig = self._alphaark_board_signature(seat)
            turn = (self.state.match_epoch, int(seat.state.get("round") or st.round_num or 0))
            seen = self._alphaark_layout_seen
            if self._alphaark_layout_turn != turn:
                seen.clear()
                self._alphaark_layout_turn = turn
            if board_sig in seen:
                # 本回合这个棋盘（含位置/朝向/装备）已经规划过；等待人工就绪等外层循环
                # 再次进入时直接跳过，避免模型在几套近优站位间反复换位。
                return st, True, False
            control = getattr(seat, "layout_control", None)
            if control is not None:
                control.turn_started = self.state.round_started_mono
                control.stopped = stop_event.is_set if stop_event is not None else None
            before = deepcopy((self.state.board_units, self.state.summon_board_cells, self.state.map_id))
            layout = self.brain.layout(seat)
            rerank_note = format_layout_rerank_note(layout)
            if rerank_note and on_status is not None:
                on_status(rerank_note)
        except Exception as exc:
            if _is_unsupported_version_error(exc):
                paused = self._handle_unsupported_version_entry(
                    exc,
                    dry_run=dry_run,
                    on_status=on_status,
                    phase_label="抓包摆位版本停手",
                )
                return st, False, paused
            if on_status is not None:
                on_status(f"[抓包摆位跳过] AlphaArk 终局站位规划未触发: {exc}")
            return st, True, False

        # The packet reader can queue a phase transition or manual board edit
        # while the simulator is busy. Never drag or ready using the old board.
        rerank = layout.get("sim_rerank") or {}
        if rerank and rerank.get("reason") != "no_candidates":
            if stop_event is not None and stop_event.is_set():
                return st, True, False
            try:
                for ev in self.source.poll_events(timeout=0.0):
                    if ev.seq > self.state.last_seq:
                        self._consume_events([ev])
                if self._check_source_unreadable() is not None:
                    return st, False, False
            except Exception as exc:
                self.trace.degraded_reason = "phase_changed"
                if on_status is not None:
                    on_status(f"[抓包摆位] 推演后无法核对局面，未执行换位或就绪（{exc}）")
                return st, False, False
            state = self.state
            if ((state.match_epoch, state.round_num) != turn or not state.is_rest_phase
                    or state.is_ready or state.is_battle or state.in_promo_pick
                    or before != (state.board_units, state.summon_board_cells, state.map_id)):
                self.trace.degraded_reason = "phase_changed"
                if on_status is not None:
                    on_status("[抓包摆位] 推演期间局面已变化，取消当前计划并重新读盘")
                return st, False, False
        seen.add(board_sig)
        plan = list(layout.get("plan") or ())
        if not plan:
            return st, True, False

        targets: dict[int, tuple[tuple[int, int], str]] = {
            int(x["uid"]): ((int(x["cell"][0]), int(x["cell"][1])), str(x["dir"]))
            for x in plan
            if "uid" in x and "cell" in x and "dir" in x
        }
        pos: dict[int, tuple[int, int]] = {}
        cur_dir: dict[int, str] = {}
        for uid in targets:
            ident = self._resolve_alphaark_seat_identity(seat, uid)
            if not ident or ident.get("cell") is None:
                continue
            pos[uid] = (int(ident["cell"][0]), int(ident["cell"][1]))
            cur_dir[uid] = str(ident.get("dir") or "right")

        pending = {
            uid
            for uid, (t_cell, t_dir) in targets.items()
            if uid in pos and (pos[uid] != t_cell or cur_dir.get(uid) != t_dir)
        }
        if not pending:
            if on_status is not None:
                on_status(f"[抓包摆位] AlphaArk 站位评分 {layout.get('scored', 0)} 组 | 当前站位已最优")
            return st, True, False

        if on_status is not None:
            on_status(
                f"[抓包摆位] AlphaArk 终局站位优化（评分 {layout.get('scored', 0)} 组，需调整 {len(pending)} 名干员）"
            )

        legal = {(int(c), int(r)) for c, r, _ in (seat.state.get("tiles") or ())}
        buffered: set[int] = set()
        max_moves = max(8, len(pending) * 3)

        for step_idx in range(max_moves):
            if not pending:
                break
            if stop_event is not None and stop_event.is_set():
                return st, True, False
            mc = self._read_manual_control_safe()
            if mc.get("paused") or mc.get("pending_commands"):
                self.trace.degraded_reason = "manual_paused"
                return st, False, True
            if self._check_source_unreadable() is not None:
                return st, False, False

            occupied_extra = set(self.state.summon_board_cells.keys())
            step = select_next_board_reposition_move(
                pos,
                targets,
                pending,
                buffered,
                occupied_extra,
                legal,
                lambda u, cand_cell: self._operator_tile_allowed_safe(
                    str((self._resolve_alphaark_seat_identity(seat, u) or {}).get("name") or ""),
                    cand_cell,
                ),
                cur_dirs=cur_dir,
                allow_in_place_turn=True,
                remaining_budget=max_moves - step_idx,
            )
            if step is None:
                if on_status is not None:
                    on_status("[抓包摆位] 缺少换位中转空格，保留剩余干员原位")
                break

            uid, dest_cell, dest_dir, is_final = step.unit_key, step.dest_cell, step.dest_dir, step.is_final
            ident = self._resolve_alphaark_seat_identity(seat, uid) or {}
            op_name = str(ident.get("name") or f"uid#{uid}")
            src_cell = pos[uid]
            if step.is_buffer:
                if step.unblocked_for is not None:
                    blk_ident = self._resolve_alphaark_seat_identity(seat, step.unblocked_for) or {}
                    blocked_nm = str(blk_ident.get("name") or f"uid#{step.unblocked_for}")
                    move_label = f"换位让格 {op_name} {src_cell}->{dest_cell}（为 {blocked_nm} 腾位）"
                else:
                    move_label = f"换位让格 {op_name} {src_cell}->{dest_cell}"
            else:
                move_label = f"终局换位 {op_name} {src_cell}->{dest_cell} {dest_dir}"

            def _do_reposition() -> None:
                self._execute_packet_board_reposition_gesture(
                    src_cell,
                    dest_cell,
                    dest_dir,
                    shop_expanded=bool(st.shop_expanded),
                    unit_name=op_name,
                    label=move_label,
                    width=st.width,
                    height=st.height,
                )

            prev_seq = self.state.last_seq
            if not self._prepare_live_action_view(st, on_status=on_status, stop_event=stop_event):
                return st, None, False
            if on_status is not None:
                on_status(f"[抓包动作] R{st.round_num} {move_label}")
            _do_reposition()
            self.trace.actions_executed += 1
            actions_log.append(move_label)
            ack_ok, paused = self._wait_ack_with_retry(
                prev_seq,
                move_label,
                _do_reposition,
                retries=ack_retries,
                pause_on_timeout=pause_on_timeout,
                on_status=on_status,
                stop_event=stop_event,
                live_state=st,
                facing_target=(dest_cell[0], dest_cell[1], dest_dir),
                receipt=PendingReceipt(self.state, "layout", origin=src_cell, target=dest_cell,
                                       facing=dest_dir, name=op_name),
            )
            if not ack_ok:
                return st, False, paused

            pos[uid] = dest_cell
            cur_dir[uid] = dest_dir
            if is_final:
                pending.discard(uid)
                buffered.discard(uid)
            elif step.is_buffer:
                buffered.add(uid)
            st = self.project_to_controller(phase="抓包终局换位同步", save_snapshot=True, refresh_advisor=True)

        # 记录本次换位/转向完成后的棋盘（含未能完成的部分），同一回合相同棋盘不要重规划。
        self._alphaark_layout_seen.add(self._alphaark_board_signature(seat, pos, cur_dir))
        return st, True, False

    def _reposition_onnx_board_packet_fast(
        self,
        st: LiveScreenState,
        actions_log: list[str],
        *,
        dry_run: bool,
        ack_retries: int = 1,
        pause_on_timeout: bool = True,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[LiveScreenState, bool | None, bool]:
        """
        ONNX / 规则引擎首领回合（R14–R15）纯抓包全员前压换位：
        复用 `select_next_board_reposition_move` 中转空位破环，优先使用协议回执确认。
        """
        if (
            dry_run
            or self.actor is None
            or self.brain is None
            or getattr(self.brain, "is_alphaark", False)
            or not hasattr(self.brain, "plan_board_deployment")
            or not self.state.board_units
            or int(st.round_num or 0) not in (14, 15)
            or not st.is_rest_phase
            or st.is_ready
            or self.trace.degraded_reason
        ):
            return st, True, False

        try:
            confirmed_roster, live_meta = self._build_onnx_roster_and_meta()
            plan = self.brain.plan_board_deployment("boss_push", confirmed_roster=confirmed_roster, live_meta=live_meta)
        except Exception as exc:
            if on_status is not None:
                on_status(f"[抓包摆位跳过] 首领前压规划未触发: {exc}")
            return st, True, False

        if not plan:
            return st, True, False

        legal_tiles = self._extract_legal_tiles_from_brain()
        if not legal_tiles:
            return st, True, False

        targets_by_name: dict[str, list[tuple[int, int, str, bool | None]]] = {}
        for pu in plan:
            pu_name = str(pu.unit.name)
            pu_elite = getattr(pu.unit, "elite", None)
            if not isinstance(pu_elite, bool):
                pu_elite = None
            targets_by_name.setdefault(pu_name, []).append(
                (int(pu.col), int(pu.row), str(getattr(pu, "facing", "right") or "right"), pu_elite)
            )

        unit_names: dict[int, str] = {}
        pos: dict[int, tuple[int, int]] = {}
        cur_dirs: dict[int, str] = {}
        pinned_units: set[int] = set()
        unmatched: list[tuple[int, tuple[int, int], str, bool | None]] = []

        idx = 0
        for cell, bm in sorted(self.state.board_units.items()):
            if cell in self.state.summon_board_cells:
                continue
            nm = str(bm.get("name") or "")
            if not nm:
                continue
            elite = bm.get("elite") if isinstance(bm.get("elite"), bool) else None
            facing = str(bm.get("facing") or "right")
            pos[idx] = cell
            unit_names[idx] = nm
            cur_dirs[idx] = facing
            cands = targets_by_name.get(nm) or []
            exact_idx = next(
                (
                    i for i, (tc, tr, tf, te) in enumerate(cands)
                    if (tc, tr) == cell and tf == facing and (elite is None or te is None or te == elite)
                ),
                None,
            )
            if exact_idx is not None:
                cands.pop(exact_idx)
                pinned_units.add(idx)
            else:
                unmatched.append((idx, cell, nm, elite))
            idx += 1

        unmatched.sort(key=lambda item: item[3] is None)
        summon_cells = set(self.state.summon_board_cells.keys())
        occupied_all = set(pos.values()) | summon_cells
        targets: dict[int, tuple[tuple[int, int], str]] = {}
        pending: set[int] = set()

        for uid, cell, nm, elite in unmatched:
            cands = targets_by_name.get(nm) or []
            # 先找原地改朝向或空目标格，再找仅被可移动干员占据的目标格
            chosen = next(
                (
                    t for t in cands
                    if (elite is None or t[3] is None or t[3] == elite)
                    and ((t[0], t[1]) == cell or (t[0], t[1]) not in occupied_all)
                    and (t[0], t[1]) not in summon_cells
                    and self._operator_tile_allowed_safe(nm, (t[0], t[1]))
                ),
                None,
            )
            if chosen is None:
                chosen = next(
                    (
                        t for t in cands
                        if (elite is None or t[3] is None or t[3] == elite)
                        and (t[0], t[1]) not in summon_cells
                        and self._operator_tile_allowed_safe(nm, (t[0], t[1]))
                    ),
                    None,
                )
            if chosen is None:
                continue
            cands.remove(chosen)
            targets[uid] = ((chosen[0], chosen[1]), chosen[2])
            pending.add(uid)

        if not pending:
            return st, True, False

        buffered: set[int] = set()
        max_moves = max(8, len(pending) * 3)
        for step_idx in range(max_moves):
            if not pending:
                break
            if stop_event is not None and stop_event.is_set():
                return st, True, False
            mc = self._read_manual_control_safe()
            if mc.get("paused") or mc.get("pending_commands"):
                self.trace.degraded_reason = "manual_paused"
                return st, False, True
            if self._check_source_unreadable() is not None:
                return st, False, False

            occupied_extra = set(self.state.summon_board_cells.keys())
            step = select_next_board_reposition_move(
                pos,
                targets,
                pending,
                buffered,
                occupied_extra,
                legal_tiles,
                lambda u, cand_cell: self._operator_tile_allowed_safe(unit_names[u], cand_cell),
                cur_dirs=cur_dirs,
                pinned_units=pinned_units,
                allow_in_place_turn=True,
                remaining_budget=max_moves - step_idx,
            )
            if step is None:
                if on_status is not None:
                    on_status("[抓包摆位] 首领前压缺少换位中转空格，保留剩余干员原位")
                break

            uid, dest_cell, dest_dir, is_final = step.unit_key, step.dest_cell, step.dest_dir, step.is_final
            op_name = unit_names[uid]
            src_cell = pos[uid]
            if step.is_buffer:
                if step.unblocked_for is not None:
                    blocked_nm = unit_names.get(step.unblocked_for, "")
                    move_label = f"首领换位让格 {op_name} {src_cell}->{dest_cell}（为 {blocked_nm} 腾位）"
                else:
                    move_label = f"首领换位让格 {op_name} {src_cell}->{dest_cell}"
            else:
                move_label = f"首领换位 {op_name} {src_cell}->{dest_cell} {dest_dir}"

            def _do_boss_reposition() -> None:
                self._execute_packet_board_reposition_gesture(
                    src_cell,
                    dest_cell,
                    dest_dir,
                    shop_expanded=bool(st.shop_expanded),
                    unit_name=op_name,
                    label=move_label,
                    width=st.width,
                    height=st.height,
                )

            prev_seq = self.state.last_seq
            if not self._prepare_live_action_view(st, on_status=on_status, stop_event=stop_event):
                return st, None, False
            if on_status is not None:
                on_status(f"[抓包动作] R{st.round_num} {move_label}")
            _do_boss_reposition()
            self.trace.actions_executed += 1
            actions_log.append(move_label)
            ack_ok, paused = self._wait_ack_with_retry(
                prev_seq,
                move_label,
                _do_boss_reposition,
                retries=ack_retries,
                pause_on_timeout=pause_on_timeout,
                on_status=on_status,
                stop_event=stop_event,
                live_state=st,
                facing_target=(dest_cell[0], dest_cell[1], dest_dir),
                receipt=PendingReceipt(self.state, "layout", origin=src_cell, target=dest_cell,
                                       facing=dest_dir, name=op_name),
            )
            if not ack_ok:
                return st, False, paused

            pos[uid] = dest_cell
            cur_dirs[uid] = dest_dir
            if is_final:
                pending.discard(uid)
                buffered.discard(uid)
            elif step.is_buffer:
                buffered.add(uid)
            st = self.project_to_controller(phase="抓包首领换位同步", save_snapshot=True, refresh_advisor=True)

        return st, True, False

    def _build_alphaark_card_state_from_packet(self, brain: Any = None) -> dict[str, Any]:
        """从 PacketMatchState 直接构造完整 AlphaArk `op="card"` 状态字典（含棋盘/整备/装备/层数/禁用，避免空棋盘退化）。"""
        st = self.state
        env = getattr(brain, "env", None) if brain is not None else None
        owner = self.owner
        ops_vocab = getattr(brain, "ops", None) if brain is not None else None
        gear_vocab = getattr(brain, "gear", None) if brain is not None else None

        rnd = max(1, min(15, int(st.round_num or getattr(env, "round_num", 1) or 1)))
        lvl = max(1, min(6, int(st.level or getattr(env, "level", 1) or 1)))
        money = max(0, int(st.money if st.money is not None else (getattr(env, "money", 0) or 0)))
        hp = max(0, int(st.hp if st.hp is not None else (getattr(env, "hp", 30) or 30)))

        raw_mid = str(
            st.map_id
            or (getattr(owner, "match_map_id", "") if owner is not None else "")
            or getattr(getattr(env, "map_data", None), "map_id", "")
            or ""
        ).strip()
        if brain is not None and hasattr(brain, "_normalize_map_id"):
            try:
                mid = str(brain._normalize_map_id(raw_mid) or "")
            except Exception:
                mid = raw_mid
        else:
            mid = raw_mid

        band = str(
            st.strategy_id
            or (getattr(owner, "match_strategy_id", "") if owner is not None else "")
            or getattr(env, "strategy_id", "")
            or "band_bonus"
        ).strip()
        if not band.startswith("band_"):
            band = "band_bonus"

        def _pack_items(raw_items: Any) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for it in raw_items or ():
                if isinstance(it, dict):
                    en = str(it.get("name") or "").strip()
                    el = bool(it.get("elite", False))
                else:
                    en = str(it or "").strip()
                    el = False
                if not en:
                    continue
                if gear_vocab is not None and en not in gear_vocab:
                    continue
                out.append({"name": en, "elite": el})
            return out

        board_rows: list[dict[str, Any]] = []
        for (col, row), meta in sorted(st.board_units.items()):
            nm = str(meta.get("name") or "").strip()
            if not nm or (ops_vocab is not None and nm not in ops_vocab):
                continue
            face = str(meta.get("facing") or "right").lower()
            if face not in ("left", "right", "up", "down"):
                face = "right"
            board_rows.append(
                {
                    "uid": 200 + int(row) * 7 + int(col),
                    "name": nm,
                    "elite": bool(meta.get("elite", False)),
                    "items": _pack_items(meta.get("equip_items") or meta.get("equips")),
                    "cell": [int(col), int(row)],
                    "dir": face,
                }
            )

        bench_rows: list[dict[str, Any]] = []
        for slot, bmeta in sorted(st.bench_units.items()):
            if bmeta.get("is_summon"):
                continue
            nm = str(bmeta.get("name") or "").strip()
            if not nm or (ops_vocab is not None and nm not in ops_vocab):
                continue
            bench_rows.append(
                {
                    "uid": 100 + int(slot),
                    "slot": int(slot),
                    "name": nm,
                    "elite": bool(bmeta.get("elite", False)),
                    "items": _pack_items(bmeta.get("equip_items") or bmeta.get("equips")),
                }
            )

        bag_rows: list[dict[str, Any]] = []
        for slot, emeta in sorted(st.equip_bag.items()):
            nm = str(emeta.get("name") or "").strip()
            if not nm or (gear_vocab is not None and nm not in gear_vocab):
                continue
            bag_rows.append(
                {
                    "uid": 300 + int(slot),
                    "slot": int(slot),
                    "name": nm,
                    "elite": bool(emeta.get("elite", False)),
                }
            )

        bans_set = set(st.banned_core) | set(st.banned_add)
        if not bans_set and owner is not None:
            bans_set = set(getattr(owner, "match_banned_core", set()) or set()) | set(
                getattr(owner, "match_banned_add", set()) or set()
            )
        if not bans_set and brain is not None:
            bans_set = set(getattr(brain, "_match_banned_core", set()) or set()) | set(
                getattr(brain, "_match_banned_add", set()) or set()
            )

        raw_layers = st.covenant_layers or (getattr(env, "layers", None) if env is not None else None) or {}
        layers = {str(k): int(v) for k, v in raw_layers.items() if int(v or 0) > 0}
        raw_cap = int(st.deploy_cap or getattr(env, "deploy_cap", 8) or 8)
        cap = max(len(board_rows), max(1, min(12, raw_cap)))
        boss_key = str(st.wave_enemy_key or "").strip()

        return {
            "round": rnd,
            "level": lvl,
            "money": money,
            "hp": hp,
            "cap": cap,
            "map": mid,
            "boss": boss_key,
            "band": band,
            "bans": sorted(bans_set),
            "layers": layers,
            "board": board_rows,
            "bench": bench_rows,
            "bag": bag_rows,
        }

    @staticmethod
    def _describe_decision_card_safe(oid: str, event_id: str | None, brain: Any = None) -> dict[str, Any]:
        if brain is not None and hasattr(brain, "describe_proto_decision_card"):
            try:
                res = brain.describe_proto_decision_card(oid, event_id)
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        try:
            from .alphaark_policy import describe_proto_decision_card

            return describe_proto_decision_card(oid, event_id)
        except Exception:
            clean_oid = str(oid or "").strip()
            return {
                "oid": clean_oid,
                "kind": "unknown",
                "card_id": clean_oid,
                "name": clean_oid,
                "desc": "",
                "coin": 0,
                "tier": 0,
                "is_golden": False,
                "enemy_key": "",
                "payout": "",
                "supported": False,
                "is_skill_change": False,
            }

    @classmethod
    def _rank_decision_cards_heuristic(
        cls,
        avail: list[tuple[int, str]],
        event_id: str | None,
        *,
        brain: Any = None,
    ) -> list[dict[str, Any]]:
        """官方元信息 / 策略偏好启发式排序（用于非 AlphaArk 大脑及联机 16 秒防超时兜底）。"""
        band_pref_scores: dict[str, float] = {}
        try:
            from .alphaark_policy import ALPHAARK_DEFAULT_BANDS
            from .strategy_catalog import get_strategy_entry

            for idx, bid in enumerate(ALPHAARK_DEFAULT_BANDS):
                sc = 120.0 - idx * 4.0
                band_pref_scores[str(bid).strip().lower()] = sc
                entry = get_strategy_entry(bid)
                if entry is not None:
                    for alias in (entry.name, entry.initiator, *entry.aliases):
                        clean_a = str(alias or "").strip().lower()
                        if clean_a and clean_a not in band_pref_scores:
                            band_pref_scores[clean_a] = sc
        except Exception:
            pass

        positive_terms = ("资金", "精锐", "免费", "额外", "晋升", "部署", "刷新", "商店", "叠层", "生命", "装备")
        scored_rows: list[tuple[float, int, dict[str, Any]]] = []
        for opt_idx, oid in avail:
            meta = cls._describe_decision_card_safe(oid, event_id, brain=brain)
            name = str(meta.get("name") or oid or f"选项#{opt_idx}").strip()
            desc = str(meta.get("desc") or "").strip()
            kind = str(meta.get("kind") or "unknown").strip()
            coin = int(meta.get("coin") or 0)
            tier = int(meta.get("tier") or 0)
            is_golden = bool(meta.get("is_golden", False))
            is_skill_change = bool(meta.get("is_skill_change", False))

            score = 0.0
            if is_skill_change:
                oid_low = str(oid or "").strip().lower()
                name_low = name.lower()
                pref = band_pref_scores.get(oid_low, 0.0)
                if pref <= 0.0:
                    pref = band_pref_scores.get(name_low, 0.0)
                if pref <= 0.0:
                    for key_alias, key_sc in band_pref_scores.items():
                        if len(key_alias) >= 2 and (key_alias in name_low or key_alias in desc.lower()):
                            pref = max(pref, key_sc)
                score += pref
                if desc:
                    score += min(12.0, sum(2.0 for tok in positive_terms if tok in desc))
            else:
                if is_golden:
                    score += 20.0
                score += tier * 6.0
                score += coin * 8.0
                if "不获得资金" in desc:
                    score -= 5.0
                if desc:
                    score += min(10.0, sum(1.5 for tok in positive_terms if tok in desc))
                if meta.get("supported"):
                    score += 1.0

            row = {
                "opt_idx": int(opt_idx),
                "oid": str(oid),
                "kind": kind,
                "name": name,
                "desc": desc,
                "coin": coin,
                "tier": tier,
                "is_golden": is_golden,
                "logit": float(score),
                "rank": 0,
                "enemy_key": str(meta.get("enemy_key") or ""),
                "payout": str(meta.get("payout") or ""),
                "is_skill_change": is_skill_change,
                "fallback": True,
            }
            scored_rows.append((score, -int(opt_idx), row))

        scored_rows.sort(key=lambda item: (item[0], item[1]), reverse=True)
        out: list[dict[str, Any]] = []
        for rank_i, (_, _, row) in enumerate(scored_rows):
            row["rank"] = rank_i
            out.append(row)
        return out

    def _save_coop_decision_sample(
        self,
        img: Any,
        snap: dict[str, Any],
        *,
        cfg: dict[str, Any] | None = None,
        brain: Any = None,
        on_status: Callable[[str], None] | None = None,
    ) -> Path | None:
        """联机 6选1 自动留存原始帧 PNG + decision_meta.json（同局同回合同事件仅存 1 份，滚动保留最近 20 份，异常仅告警不阻塞）。"""
        dedup_key = (
            int(snap.get("match_epoch") or 0),
            snap.get("round_num"),
            str(snap.get("event_id") or ""),
        )
        if dedup_key in self._saved_coop_sample_keys:
            return None
        try:
            custom_dir = cfg.get("coop_sample_dir") if isinstance(cfg, dict) else None
            if custom_dir:
                root_dir = Path(str(custom_dir))
            elif self.owner is not None and getattr(self.owner, "_preview_path", None) is not None:
                root_dir = Path(self.owner._preview_path).parent / "coop_decision_samples"
            else:
                root_dir = Path(__file__).resolve().parent.parent / "debug" / "coop_decision_samples"
            root_dir.mkdir(parents=True, exist_ok=True)

            ev_slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(snap.get("event_id") or "event"))[:36]
            rd_tag = f"r{snap.get('round_num') or 0}"
            ts_ms = int(time.time() * 1000)
            sample_dir = root_dir / f"{ts_ms}_e{dedup_key[0]}_{rd_tag}_{ev_slug}"
            sample_dir.mkdir(exist_ok=False)

            png_saved = False
            if img is not None and getattr(img, "size", 0) > 0:
                try:
                    import cv2

                    ok_enc, buf = cv2.imencode(".png", img)
                    if ok_enc:
                        (sample_dir / "frame.png").write_bytes(buf.tobytes())
                        png_saved = True
                except Exception as enc_exc:
                    self._emit_status(f"[联机样本留存告警] 编码原始帧失败（不影响选卡）: {enc_exc}", on_status=on_status)

            ev_id = snap.get("event_id")
            cards_meta = [
                {
                    "opt_idx": int(i),
                    **self._describe_decision_card_safe(str(oid), ev_id, brain=brain),
                }
                for i, oid in enumerate(snap.get("options") or ())
            ]
            meta_payload = {
                "ts": time.time(),
                "match_epoch": dedup_key[0],
                "round_num": snap.get("round_num"),
                "mode_id": snap.get("mode_id"),
                "my_seat": snap.get("my_seat"),
                "decision_event_id": ev_id,
                "decision_options": list(snap.get("options") or ()),
                "decision_available_options": [list(x) for x in (snap.get("available_options") or ())],
                "decision_picked": {str(k): int(v) for k, v in (snap.get("picked") or {}).items()},
                "decision_order": list(snap.get("order") or ()),
                "decision_turn_seq": int(snap.get("turn_seq") or 0),
                "decision_current_seat": snap.get("current_seat"),
                "decision_turn_deadline_s": snap.get("turn_deadline_s"),
                "decision_phase_deadline_s": snap.get("phase_deadline_s"),
                "frame_saved": png_saved,
                "cards_meta": cards_meta,
            }
            (sample_dir / "decision_meta.json").write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._saved_coop_sample_keys.add(dedup_key)

            # 自定义目录也可能存有用户文件。只清理本程序生成的样本，绝不递归删除。
            owned = []
            for folder in root_dir.iterdir():
                if not re.fullmatch(r"\d{13}_e\d+_r\d+_[\w-]{1,36}", folder.name):
                    continue
                if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent != root_dir.resolve():
                    continue
                if getattr(folder, "is_junction", lambda: False)():
                    continue
                files = {p.name for p in folder.iterdir()}
                if files in ({"decision_meta.json"}, {"decision_meta.json", "frame.png"}):
                    owned.append(folder)
            for stale in sorted(owned)[:-20]:
                (stale / "frame.png").unlink(missing_ok=True)
                (stale / "decision_meta.json").unlink(missing_ok=True)
                stale.rmdir()
            return sample_dir
        except Exception as exc:
            self._emit_status(f"[联机样本留存告警] 保存联机抉择调试样本失败（不阻塞选卡）: {exc}", on_status=on_status)
            return None

    def execute_reward_decision_packet_fast(
        self,
        context: Any,
        controller: Any,
        cfg: dict[str, Any] | None = None,
        *,
        on_status: Callable[[str], None] | None = None,
        state_lock: threading.RLock | None = None,
        poll_fn: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """
        抓包直读 3选1 / 6选1 抉择执行器：
          - 协议直读 `s2c:302 code=2` 候选池 + `order` 轮次 + `s2c:332` 已选与回执；
          - AlphaArk 直接按官方 ID 调用 `rank_reward_cards_from_proto`（零 OCR 匹配误差）；
          - 单人严守安全暂停（除非 `force_continue=True`），联机 6选1 遵循 16 秒防超时豁免兜底；
          - 单人 3选1 首选轻量目标定位并支持实证正序坐标回退，联机 6选1 按顺位自动顺延可定位卡；
          - 等待 `s2c:332` / `s2c:302 code=3` 期间绝不持有 `state_lock`，确保后台轮询线程持续消费回执。
        """
        cfg = dict(cfg or {})
        dry_run = bool(cfg.get("dry_run", False))
        eff_on_status = on_status if on_status is not None else self.on_status

        def _drive_poll() -> None:
            if poll_fn is not None:
                try:
                    poll_fn()
                except Exception:
                    pass
                return
            try:
                evs = self.source.poll_events(timeout=0.0)
                if evs:
                    self._consume_events(evs)
            except Exception:
                pass

        def _snapshot_decision() -> dict[str, Any]:
            if state_lock is not None:
                state_lock.acquire()
            try:
                st_m = self.state
                avail_opts = list(st_m.decision_available_options)
                is_coop_m = bool(st_m.is_coop_mode)
                if not st_m.mode_id:
                    if len(st_m.decision_order) > 1:
                        is_coop_m = True
                    elif self.owner is not None and hasattr(self.owner, "_resolve_play_mode"):
                        try:
                            is_coop_m = self.owner._resolve_play_mode(cfg) == "coop"
                        except Exception:
                            pass
                return {
                    "active": bool(st_m.decision_active),
                    "is_my_turn": bool(st_m.is_my_decision_turn),
                    "is_coop": is_coop_m,
                    "mode_id": st_m.mode_id,
                    "my_seat": st_m.my_seat,
                    "round_num": st_m.round_num,
                    "match_epoch": int(st_m.match_epoch),
                    "event_id": st_m.decision_event_id,
                    "options": list(st_m.decision_options),
                    "available_options": avail_opts,
                    "picked": dict(st_m.decision_picked),
                    "order": list(st_m.decision_order),
                    "turn_seq": int(st_m.decision_turn_seq),
                    "current_seat": st_m.decision_current_seat,
                    "turn_deadline_s": st_m.decision_turn_deadline_s,
                    "phase_deadline_s": st_m.decision_phase_deadline_s,
                    "decision_seq": int(st_m.decision_seq),
                    "last_my_pick_opt": st_m.last_decision_my_pick_opt,
                    "is_battle": bool(st_m.is_battle),
                    "width": int(st_m.width),
                    "height": int(st_m.height),
                }
            finally:
                if state_lock is not None:
                    state_lock.release()

        def _manual_blocked() -> bool:
            mc = self._read_manual_control_safe()
            return bool(mc.get("paused") or mc.get("pending_commands") or mc.get("control_unavailable")
                        or not mc.get("auto_pick_reward", True) or not cfg.get("auto_pick_reward", True))

        def _stop(reason: str) -> dict[str, Any]:
            return {"picked": None, "ok": False, "source": "packet_fast", "reason": reason}

        _drive_poll()
        if not dry_run and _manual_blocked():
            return _stop("manual_control")
        if self.state.is_spectating:
            return _stop("spectator")
        snap0 = _snapshot_decision()
        if not snap0["active"]:
            return {"picked": None, "ok": False, "source": "packet_fast", "reason": "decision_not_active"}
        if not snap0["is_my_turn"]:
            return {
                "picked": None,
                "ok": False,
                "source": "packet_fast",
                "reason": "waiting_for_others",
                "current_seat": snap0["current_seat"],
                "my_seat": snap0["my_seat"],
                "turn_seq": snap0["turn_seq"],
                "order_len": len(snap0["order"]),
                "event_id": snap0["event_id"],
            }
        avail = list(snap0["available_options"])
        if not avail:
            return {"picked": None, "ok": False, "source": "packet_fast", "reason": "no_available_options"}

        is_coop = bool(snap0["is_coop"])
        event_id = snap0["event_id"]
        layout_tag = "coop_6" if is_coop else "solo_3"

        def _capture_frame() -> Any:
            if controller is None or not hasattr(controller, "post_screencap"):
                return None
            try:
                job = controller.post_screencap().wait()
                frame = job.get() if job is not None else None
                if frame is not None and getattr(frame, "size", 0) > 0:
                    return frame
            except Exception:
                return None
            return None

        from .coop_support import is_coop_spectator_view

        def watching(frame: Any) -> bool:
            return self.state.is_spectating or (is_coop and is_coop_spectator_view(frame))

        spectator = {"picked": None, "ok": False, "source": "packet_fast", "reason": "spectator"}
        img = _capture_frame()
        if watching(img):
            return spectator
        w, h = snap0["width"], snap0["height"]
        if img is not None and getattr(img, "shape", None) is not None and len(img.shape) >= 2:
            h, w = int(img.shape[0]), int(img.shape[1])
            if w >= 320 and h >= 180:
                if state_lock is not None:
                    with state_lock:
                        self.state.width = w
                        self.state.height = h
                else:
                    self.state.width = w
                    self.state.height = h
            if self.owner is not None and hasattr(self.owner, "_save_live_preview"):
                try:
                    self.owner._save_live_preview(img, min_interval=0.0)
                except Exception:
                    pass

        # 解析生效大脑
        eff_brain = self.brain
        if eff_brain is None and self.owner is not None:
            eff_brain = getattr(self.owner, "_active_brain", None)
        if eff_brain is None and self.owner is not None and hasattr(self.owner, "_get_brain"):
            raw_mp = str(cfg.get("model_path") or "").strip()
            raw_bm = str(cfg.get("brain") or "onnx").strip()
            if raw_mp or raw_bm:
                try:
                    eff_mp = raw_mp
                    if raw_mp == "alphaark" and hasattr(self.owner, "_resolve_alphaark_runtime_model"):
                        eff_mp = self.owner._resolve_alphaark_runtime_model(
                            raw_mp,
                            play_mode="coop" if is_coop else "solo",
                            strategy_id=getattr(self.owner, "match_strategy_id", None) or cfg.get("strategy_id"),
                            allow_model_handoff=bool(cfg.get("allow_model_handoff", True)),
                        )
                    eff_brain = self.owner._get_brain(
                        raw_bm,
                        eff_mp,
                        difficulty_mode=(snap0["mode_id"] or ("mode_multi_abyss" if is_coop else None)),
                    )
                except Exception:
                    eff_brain = None

        # 第一位选手收到选项时往往还在看上一回合结算。实机优先留存有卡面的帧，
        # 持续无法定位也留一份现场，仍沿用每个事件一份的去重规则。
        sample_path: Path | None = None
        if is_coop and dry_run:
            sample_path = self._save_coop_decision_sample(img, snap0, cfg=cfg, brain=eff_brain, on_status=eff_on_status)

        # 推理排序与风控：单人严守暂停；联机 16 秒防超时豁免自动降级备选排序
        def _rank_available(cur_avail: list[tuple[int, str]]) -> tuple[list[dict[str, Any]], bool, dict[str, Any] | None]:
            if eff_brain is not None and getattr(eff_brain, "is_alphaark", False) and hasattr(eff_brain, "rank_reward_cards_from_proto"):
                seat_arg: Any = None
                if state_lock is not None:
                    with state_lock:
                        if self.owner is not None and self.state.roster_known:
                            try:
                                self.project_to_controller(
                                    owner=self.owner,
                                    brain=eff_brain,
                                    phase="抓包选奖状态同步",
                                    save_snapshot=False,
                                    refresh_advisor=False,
                                )
                            except Exception:
                                pass
                        geo_cur = getattr(self.owner, "geo", None) if self.owner is not None else None
                        live_st = self.state.to_live_screen_state(geo=geo_cur)
                        pkt_card_state = self._build_alphaark_card_state_from_packet(eff_brain)
                else:
                    if self.owner is not None and self.state.roster_known:
                        try:
                            self.project_to_controller(
                                owner=self.owner,
                                brain=eff_brain,
                                phase="抓包选奖状态同步",
                                save_snapshot=False,
                                refresh_advisor=False,
                            )
                        except Exception:
                            pass
                    geo_cur = getattr(self.owner, "geo", None) if self.owner is not None else None
                    live_st = self.state.to_live_screen_state(geo=geo_cur)
                    pkt_card_state = self._build_alphaark_card_state_from_packet(eff_brain)
                if self.owner is not None and hasattr(eff_brain, "observe"):
                    try:
                        seat_arg = eff_brain.observe(self.owner, self._state_for_alphaark_observe(live_st))
                        if (
                            pkt_card_state.get("board")
                            and hasattr(seat_arg, "state")
                            and not seat_arg.state.get("board")
                        ):
                            seat_arg = pkt_card_state
                    except Exception:
                        seat_arg = pkt_card_state
                else:
                    seat_arg = pkt_card_state
                try:
                    ranked_objs = eff_brain.rank_reward_cards_from_proto(seat_arg, cur_avail, event_id=event_id)
                    rows = [
                        {
                            "opt_idx": int(item.opt_idx),
                            "oid": str(item.oid),
                            "kind": str(item.kind),
                            "name": str(item.name),
                            "desc": str(item.desc),
                            "coin": int(item.coin),
                            "tier": int(item.tier),
                            "is_golden": bool(item.is_golden),
                            "logit": float(item.logit),
                            "rank": int(item.rank),
                            "enemy_key": str(item.enemy_key or ""),
                            "payout": str(item.payout or ""),
                            "fallback": False,
                        }
                        for item in ranked_objs
                    ]
                    return rows, False, None
                except Exception as exc:
                    is_aa_err = _is_unsupported_version_error(exc) or type(exc).__name__ == "AlphaArkError"
                    try:
                        from .alphaark_runtime import AlphaArkError as _AAErr

                        is_aa_err = is_aa_err or isinstance(exc, _AAErr)
                    except Exception:
                        pass
                    if not is_aa_err:
                        raise
                    # The user can change this switch while a model request is in flight.
                    mc = self._read_manual_control_safe()
                    force_continue = bool(cfg.get("force_continue", False)) or bool(mc.get("force_continue", False))
                    if not force_continue and self.owner is not None and hasattr(self.owner, "_is_force_continue"):
                        try:
                            force_continue = bool(self.owner._is_force_continue())
                        except Exception:
                            pass
                    if (not is_coop) and (not force_continue):
                        self._emit_status(
                            f"[抓包选奖安全暂停] 单人抉择推理受阻（event={event_id or '-'}）：{exc}；"
                            "单人模式严守安全暂停，请人工接管手动选择",
                            on_status=eff_on_status,
                        )
                        if _is_unsupported_version_error(exc):
                            self.trace.degraded_reason = _UNSUPPORTED_VERSION_REASON_CODE
                        if not dry_run and self.owner is not None:
                            if hasattr(self.owner, "_pause_for_verification"):
                                try:
                                    self.owner._pause_for_verification(str(exc), require_takeover=True)
                                except Exception:
                                    pass
                            elif hasattr(self.owner, "_pause_control"):
                                try:
                                    self.owner._pause_control()
                                except Exception:
                                    pass
                        return (
                            [],
                            False,
                            {
                                "picked": None,
                                "ok": False,
                                "paused": True,
                                "source": "packet_fast",
                                "reason": "unsupported_decision_paused",
                                "detail": str(exc),
                                "event_id": event_id,
                                "layout": layout_tag,
                                "dry_run": dry_run,
                            },
                        )
                    if is_coop:
                        self._emit_status(
                            f"[联机防超时兜底] AlphaArk 抉择推理受阻（event={event_id or '-'}，原因={exc}），"
                            "联机 16 秒硬倒计时下自动启用策略偏好/官方元信息备选排序，绝不白等随机分配",
                            on_status=eff_on_status,
                        )
                    else:
                        self._emit_status(
                            f"[强制继续 · 抓包选奖兜底] AlphaArk 抉择推理受阻（event={event_id or '-'}，原因={exc}），"
                            "自动启用策略偏好/官方元信息备选排序继续",
                            on_status=eff_on_status,
                        )
                    return self._rank_decision_cards_heuristic(cur_avail, event_id, brain=eff_brain), True, None

            return self._rank_decision_cards_heuristic(cur_avail, event_id, brain=eff_brain), False, None

        ranked_cards, used_fallback, early_pause = _rank_available(avail)
        if early_pause is not None:
            return early_pause
        if not ranked_cards:
            return {"picked": None, "ok": False, "source": "packet_fast", "reason": "no_ranked_options"}

        if dry_run:
            top0 = ranked_cards[0]
            return {
                "ok": True,
                "dry_run": True,
                "source": "packet_fast",
                "picked": top0["name"],
                "opt_idx": int(top0["opt_idx"]),
                "oid": top0["oid"],
                "kind": top0["kind"],
                "event_id": event_id,
                "layout": layout_tag,
                "ranked": [
                    {
                        "opt_idx": int(c["opt_idx"]),
                        "oid": c["oid"],
                        "name": c["name"],
                        "logit": float(c["logit"]),
                        "rank": int(c["rank"]),
                    }
                    for c in ranked_cards
                ],
                "fallback_used": used_fallback,
                "sample_dir": str(sample_path) if sample_path is not None else None,
            }

        # 准备点击执行器（复用现有 self.actor 或基于 controller 构造局部 NativeMaaActions）
        eff_actor = self.actor
        if eff_actor is None and controller is not None and self.owner is not None:
            try:
                from .actions import ActionTimings, COOP_ACTION_TIMINGS, NativeMaaActions

                eff_actor = NativeMaaActions(
                    controller,
                    self.owner.geo,
                    w,
                    h,
                    dry_run=False,
                    ui_scale=float(cfg.get("ui_scale", self.state.ui_scale) or 1.0),
                    timings=COOP_ACTION_TIMINGS if is_coop else ActionTimings(),
                    before_input=(
                        (lambda: self.owner._check_auto_input("auto_pick_reward"))
                        if hasattr(self.owner, "_check_auto_input")
                        else None
                    ),
                )
            except Exception:
                eff_actor = None

        def _decision_changed(snapshot: dict[str, Any]) -> bool:
            return snapshot["match_epoch"] != snap0["match_epoch"] or (
                snapshot["active"] and any(snapshot[key] != snap0[key] for key in ("round_num", "event_id", "options"))
            )

        def _click_point(pt: tuple[int, int], label: str, opt_idx: int) -> str | None:
            # OCR、推理及两次点击之间，后台线程可能已更新选奖顺位或进入下一屏。
            if _manual_blocked():
                return "manual_control"
            latest = _snapshot_decision()
            if self.state.is_spectating:
                return "spectator"
            if (_decision_changed(latest) or not latest["is_my_turn"] or latest["is_battle"]
                    or opt_idx not in dict(latest["available_options"])):
                return "decision_changed"
            px, py = int(pt[0]), int(pt[1])
            if eff_actor is not None and hasattr(eff_actor, "click"):
                eff_actor.click(PixelPoint(px, py), label)
            elif controller is not None and hasattr(controller, "post_click"):
                if hasattr(self.owner, "_check_auto_input"):
                    self.owner._check_auto_input("auto_pick_reward")
                controller.post_click(px, py).wait()
            else:
                return "no_input_channel"
            self.trace.actions_executed += 1
            return None

        vis = getattr(self.owner, "vision", None) if self.owner is not None else None

        def _solo_fallback_point(opt_idx: int) -> tuple[int, int]:
            if vis is not None and hasattr(vis, "solo_reward_card_point"):
                try:
                    pt = vis.solo_reward_card_point(int(opt_idx), w, h)
                    return (int(pt[0]), int(pt[1]))
                except Exception:
                    pass
            idx_c = max(0, min(2, int(opt_idx)))
            xs = (0.27, 0.50, 0.73)
            return (int(round(w * xs[idx_c])), int(round(h * 0.44)))

        def _locate_for_ranked(
            cur_ranked: list[dict[str, Any]],
            cur_img: Any,
        ) -> tuple[dict[str, Any] | None, tuple[int, int] | None, tuple[int, int] | None, str]:
            loc: dict[str, Any] | None = None
            if cur_img is not None and vis is not None and hasattr(vis, "locate_decision_card_by_meta"):
                target_cards = [
                    {
                        "opt_idx": int(c["opt_idx"]),
                        "name": c["name"],
                        "desc": c["desc"],
                        "coin": c["coin"],
                        "kind": c["kind"],
                    }
                    for c in cur_ranked
                ]
                try:
                    loc = vis.locate_decision_card_by_meta(context, cur_img, target_cards, coop_mode=is_coop)
                except Exception:
                    loc = None
            confirm_pt = tuple(loc["confirm_point"]) if (loc and loc.get("confirm_point")) else None
            if not is_coop:
                best_c = cur_ranked[0]
                if loc:
                    hits = list(loc.get("all_matches") or ())
                    exact_hit = next((m for m in hits if int(m.get("opt_idx", -1)) == int(best_c["opt_idx"])), None)
                    if exact_hit is not None and exact_hit.get("tap_point"):
                        return (
                            best_c,
                            (int(exact_hit["tap_point"][0]), int(exact_hit["tap_point"][1])),
                            confirm_pt,
                            f"meta:{exact_hit.get('match_mode', 'hit')}",
                        )
                return best_c, _solo_fallback_point(int(best_c["opt_idx"])), confirm_pt, "solo_geometry_fallback"

            # 联机 6选1：使用最高顺位可定位卡（首选未定位时自动顺延次优可定位卡）
            if loc and loc.get("matched") and loc["matched"].get("tap_point"):
                self._coop_locate_miss = None
                hit = loc["matched"]
                hit_idx = int(hit["opt_idx"])
                chosen_c = next((c for c in cur_ranked if int(c["opt_idx"]) == hit_idx), cur_ranked[0])
                if hit_idx != int(cur_ranked[0]["opt_idx"]):
                    self._emit_status(
                        f"[联机选卡顺延] 首选 #{cur_ranked[0]['opt_idx']}「{cur_ranked[0]['name']}」未在画面定位，"
                        f"自动顺延次优可定位卡 #{chosen_c['opt_idx']}「{chosen_c['name']}」@{tuple(hit['tap_point'])}",
                        on_status=eff_on_status,
                    )
                return (
                    chosen_c,
                    (int(hit["tap_point"][0]), int(hit["tap_point"][1])),
                    confirm_pt,
                    f"meta:{hit.get('match_mode', 'hit')}",
                )

            ocr_cnt = int(loc.get("ocr_box_count", 0)) if isinstance(loc, dict) else 0
            # 协议选项可能早于过场结束。同一轮选卡只提示一次等待和一次持续异常，
            # 不延迟重读、不改变选项匹配规则，也不在零命中时猜坐标。
            key = (snap0["match_epoch"], snap0["round_num"], str(event_id or ""), snap0["turn_seq"])
            now = time.monotonic()
            prev = self._coop_locate_miss
            if prev is None or prev[0] != key:
                since, warned = now, False
            else:
                _, since, warned = prev
            # 第一位选手会经历约 8 秒战斗结算动画，其他位置通常已在卡面。
            grace = 8.0 if key[-1] == 0 else 3.0
            failed = loc is None or now - since >= grace
            if prev is None or prev[0] != key or (failed and not warned):
                self._coop_locate_miss = (key, since, failed)
                if failed:
                    msg = (f"[联机选卡定位失败] 全屏 0 命中（ocr_boxes={ocr_cnt}，可用候选="
                           f"{[c['name'] for c in cur_ranked]}，event={event_id or '-'}），继续重读，不盲点")
                else:
                    msg = (f"[联机选奖等待] 已收到选项，当前画面全屏 0 命中"
                           f"（ocr_boxes={ocr_cnt}，event={event_id or '-'}），等待卡面并重读")
                self._emit_status(msg, on_status=eff_on_status)
            return None, None, confirm_pt, "coop_zero_hits"

        click_wait_sec = float(
            cfg.get("decision_click_wait_sec", 0.22 if is_coop else 0.28)
        )
        ack_timeout_sec = max(0.05, float(cfg.get("decision_ack_timeout_sec", 2.2)))

        def _is_ack_confirmed(s: dict[str, Any], seq_before: int) -> bool:
            if not s["active"] or s["is_battle"]:
                return True
            if s["last_my_pick_opt"] is not None:
                return True
            if s["my_seat"] is not None and s["my_seat"] in (s["picked"] or {}).values():
                return True
            if s["decision_seq"] > seq_before and not s["is_my_turn"]:
                return True
            return False

        def _wait_decision_ack(seq_before: int) -> tuple[bool, dict[str, Any]]:
            deadline = time.monotonic() + ack_timeout_sec
            while True:
                _drive_poll()
                cur_s = _snapshot_decision()
                if _decision_changed(cur_s) or self.state.is_spectating or _manual_blocked():
                    return False, cur_s
                if _is_ack_confirmed(cur_s, seq_before):
                    return True, cur_s
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False, cur_s
                time.sleep(min(self.poll_interval_sec, max(0.01, rem)))

        cur_ranked = list(ranked_cards)
        cur_img = img
        chosen_card: dict[str, Any] | None = None
        tap_pt: tuple[int, int] | None = None
        ack_ok = False
        prev_confirm_clicked = False
        final_snap = snap0

        for attempt in range(2):
            seq_before = final_snap["decision_seq"]
            available = dict(final_snap["available_options"])
            if not available:
                break
            need_pick = chosen_card is None or int(chosen_card["opt_idx"]) not in available
            if attempt:
                cur_img = _capture_frame()
                if watching(cur_img):
                    return spectator
                if is_coop and cur_img is None:
                    return _stop("empty_frame")
            confirm_pt = None
            if need_pick:
                prev_confirm_clicked = False
                # 已被队友选走时，在原排序中顺延到剩余可定位项。
                cur_ranked = [c for c in cur_ranked if int(c["opt_idx"]) in available]
                if not cur_ranked:
                    break
                chosen_card, tap_pt, confirm_pt, loc_mode = _locate_for_ranked(cur_ranked, cur_img)
                if is_coop and sample_path is None and (
                    chosen_card is not None or (self._coop_locate_miss and self._coop_locate_miss[2])
                ):
                    sample_path = self._save_coop_decision_sample(
                        cur_img, final_snap, cfg=cfg, brain=eff_brain, on_status=eff_on_status,
                    )
                if chosen_card is None or tap_pt is None:
                    return {**_stop("coop_locate_zero_hits"), "event_id": event_id, "layout": layout_tag,
                            "sample_dir": str(sample_path) if sample_path is not None else None}
                label = "补选" if attempt else "选中"
                self._emit_status(
                    f"[抓包选奖{'补选' if attempt else ''}] {'联机6选1' if is_coop else '单人3选1'} event={event_id or '-'} | "
                    f"{label} #{chosen_card['opt_idx']}「{chosen_card['name']}」@{tap_pt} "
                    f"(loc={loc_mode}, rank={chosen_card['rank'] + 1}/{len(ranked_cards)}, logit={chosen_card['logit']:.3f})",
                    on_status=eff_on_status,
                )
                blocked = _click_point(tap_pt, f"{label}奖励:{chosen_card['name']}", int(chosen_card["opt_idx"]))
                if blocked:
                    return _stop(blocked)
                if click_wait_sec > 0.0:
                    time.sleep(click_wait_sec)
                # 部分选奖只需点击一次，收到回执后禁止再点确认或穿透到下一屏。
                _drive_poll()
                final_snap = _snapshot_decision()
                if self.state.is_spectating:
                    return spectator
                if _decision_changed(final_snap):
                    return _stop("decision_changed")
                if _is_ack_confirmed(final_snap, seq_before):
                    ack_ok = True
                    break
                if int(chosen_card["opt_idx"]) not in dict(final_snap["available_options"]):
                    continue
                if controller is not None and (is_coop or confirm_pt is None):
                    # 联机确认键跟着所选卡片移动。点击前读到的位置可能属于上一张卡。
                    confirm_pt = None
                    cur_img = _capture_frame()
                    if watching(cur_img):
                        return spectator
                    if is_coop and cur_img is None:
                        return _stop("empty_frame")

            if chosen_card is None or tap_pt is None:
                break
            if confirm_pt is None and cur_img is not None and hasattr(vis, "locate_decision_card_by_meta"):
                target = {key: chosen_card[key] for key in ("opt_idx", "name", "desc", "coin", "kind")}
                try:
                    fresh = vis.locate_decision_card_by_meta(context, cur_img, [target], coop_mode=is_coop)
                    if fresh and fresh.get("confirm_point"):
                        confirm_pt = tuple(fresh["confirm_point"])
                    if (
                        fresh
                        and fresh.get("matched")
                        and int(fresh["matched"].get("opt_idx", -1)) == int(chosen_card["opt_idx"])
                        and fresh["matched"].get("tap_point")
                    ):
                        tap_pt = (
                            int(fresh["matched"]["tap_point"][0]),
                            int(fresh["matched"]["tap_point"][1]),
                        )
                except Exception:
                    pass
            if attempt > 0 and not need_pick and confirm_pt is not None and (not is_coop or prev_confirm_clicked):
                # 首次选卡可能被入场动画吞掉导致确认按钮未亮起，重试确认前先补点目标卡确保选中高亮。
                blocked_repick = _click_point(
                    tap_pt,
                    f"重试选中奖励:{chosen_card['name']}",
                    int(chosen_card["opt_idx"]),
                )
                if blocked_repick:
                    if blocked_repick == "decision_changed":
                        final_snap = _snapshot_decision()
                        if not _decision_changed(final_snap) and _is_ack_confirmed(final_snap, seq_before):
                            ack_ok = True
                            break
                    return _stop(blocked_repick)
                if click_wait_sec > 0.0:
                    time.sleep(click_wait_sec)
                _drive_poll()
                final_snap = _snapshot_decision()
                if self.state.is_spectating:
                    return spectator
                if _decision_changed(final_snap):
                    return _stop("decision_changed")
                if _is_ack_confirmed(final_snap, seq_before):
                    ack_ok = True
                    break
                if int(chosen_card["opt_idx"]) not in dict(final_snap["available_options"]):
                    continue
                if is_coop and controller is not None:
                    # 联机确认键跟着所选卡片移动。补点目标卡后重新采帧读取确认键位置。
                    confirm_pt = None
                    cur_img = _capture_frame()
                    if watching(cur_img):
                        return spectator
                    if cur_img is None:
                        return _stop("empty_frame")
                    if hasattr(vis, "locate_decision_card_by_meta"):
                        target = {key: chosen_card[key] for key in ("opt_idx", "name", "desc", "coin", "kind")}
                        try:
                            fresh = vis.locate_decision_card_by_meta(context, cur_img, [target], coop_mode=True)
                            if fresh and fresh.get("confirm_point"):
                                confirm_pt = tuple(fresh["confirm_point"])
                        except Exception:
                            pass
            # 联机卡面点击只负责选中；部分奖励单点即生效。确认键未出现时，
            # 等回执并在下一次复核中重读画面，不能把旧卡面坐标当成确认键。
            if confirm_pt is not None or not is_coop:
                label = "确认选择奖励" if confirm_pt else f"二次点击确认:{chosen_card['name']}"
                blocked = _click_point(confirm_pt or tap_pt, label, int(chosen_card["opt_idx"]))
                if blocked:
                    if blocked == "decision_changed":
                        final_snap = _snapshot_decision()
                        if not _decision_changed(final_snap) and _is_ack_confirmed(final_snap, seq_before):
                            ack_ok = True
                            break
                    return _stop(blocked)
                prev_confirm_clicked = True
                if is_coop:
                    self._emit_status(
                        f"[联机选奖] 已点击确认键 @{confirm_pt}，等待本机选奖结果（event={event_id or '-'}）",
                        on_status=eff_on_status,
                    )
            ack_ok, final_snap = _wait_decision_ack(seq_before)
            if self.state.is_spectating:
                return spectator
            if _decision_changed(final_snap):
                return _stop("decision_changed")
            if _manual_blocked():
                return _stop("manual_control")
            if ack_ok:
                break

        if not ack_ok or chosen_card is None:
            self._emit_status(
                f"[抓包选奖未确认] 等待 s2c:332 协议回执超时（event={event_id or '-'}，"
                f"目标={chosen_card['name'] if chosen_card else '-'}）",
                on_status=eff_on_status,
            )
            return {
                "picked": None,
                "ok": False,
                "source": "packet_fast",
                "reason": "decision_ack_timeout",
                "event_id": event_id,
                "layout": layout_tag,
                "attempted_opt_idx": int(chosen_card["opt_idx"]) if chosen_card else None,
                "attempted_name": chosen_card["name"] if chosen_card else None,
                "sample_dir": str(sample_path) if sample_path is not None else None,
            }

        # 换人或切场足以停止点击，但不能据此推断本机选中了哪张卡。
        target_opt = int(chosen_card["opt_idx"])
        observed_opt = final_snap.get("last_my_pick_opt")
        if is_coop and observed_opt is None and final_snap["my_seat"] is not None:
            observed_opt = next((i for i, seat in final_snap["picked"].items()
                                 if seat == final_snap["my_seat"]), None)
        actual_opt = int(observed_opt) if observed_opt is not None else target_opt
        actual_card = next((c for c in ranked_cards if int(c["opt_idx"]) == actual_opt), None)
        if is_coop and (observed_opt is None or actual_card is None):
            self._emit_status(
                f"[抓包选奖未核实] 轮选已推进，未核实本机实选（event={event_id or '-'}，"
                f"目标 #{target_opt}「{chosen_card['name']}」），不再点击",
                on_status=eff_on_status,
            )
            return {**_stop("decision_result_unknown"), "ack_confirmed": False, "target_matched": None,
                    "event_id": event_id, "layout": layout_tag, "attempted_opt_idx": target_opt,
                    "attempted_name": chosen_card["name"]}
        actual_card = actual_card or chosen_card
        outcome = {"attempted_opt_idx": target_opt, "attempted_name": chosen_card["name"],
                   "target_matched": actual_opt == target_opt} if is_coop else {}
        reward_info = {
            **outcome,
            "source": "packet_fast",
            "kind": actual_card["kind"],
            "event_id": event_id,
            "layout": layout_tag,
            "picked": actual_card["name"],
            "opt_idx": actual_opt,
            "oid": actual_card["oid"],
            "options": [c["name"] for c in ranked_cards],
            "fallback_used": used_fallback,
        }
        if state_lock is not None:
            with state_lock:
                self.state.last_reward_info = dict(reward_info)
                if self.owner is not None:
                    self.owner._last_reward_info = dict(reward_info)
                    if hasattr(self.owner, "_save_ai_memory_snapshot"):
                        try:
                            self.owner._save_ai_memory_snapshot(phase="抓包自动选奖", min_interval=0.0)
                            self.trace.snapshots_saved += 1
                        except Exception:
                            pass
        else:
            self.state.last_reward_info = dict(reward_info)
            if self.owner is not None:
                self.owner._last_reward_info = dict(reward_info)
                if hasattr(self.owner, "_save_ai_memory_snapshot"):
                    try:
                        self.owner._save_ai_memory_snapshot(phase="抓包自动选奖", min_interval=0.0)
                        self.trace.snapshots_saved += 1
                    except Exception:
                        pass

        if is_coop and actual_opt != target_opt:
            self._emit_status(
                f"[抓包选奖偏差] 目标 #{target_opt}「{chosen_card['name']}」，"
                f"实选 #{actual_opt}「{actual_card['name']}」（event={event_id or '-'}），按实选继续",
                on_status=eff_on_status,
            )
        else:
            self._emit_status(
                f"[抓包选奖确认] 已收到协议回执（event={event_id or '-'}，实选 #{actual_opt}「{actual_card['name']}」）",
                on_status=eff_on_status,
            )
        return {
            **outcome,
            "ok": True,
            "source": "packet_fast",
            "picked": actual_card["name"],
            "opt_idx": actual_opt,
            "oid": actual_card["oid"],
            "kind": actual_card["kind"],
            "event_id": event_id,
            "layout": layout_tag,
            "tap_point": tap_pt,
            "ack_confirmed": True,
            "fallback_used": used_fallback,
            "sample_dir": str(sample_path) if sample_path is not None else None,
        }

    def execute_rest_turn_packet_fast(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """
        抓包快速模式休整回合专用执行器：
          - 交易前核对未稳定的晋升牌和卡价冲突。正常动作等待协议回执，超时按需点查。
          - 演练、只读和离线回放不启动 OCR 复核。
        """
        cfg = dict(cfg or {})
        self._sync_ui_scale(cfg=cfg, owner=self.owner)
        self._poll_pending_memory_override()
        if self.state.match_epoch == 0:
            if cfg.get("map_id"):
                self.seed_initial_map(str(cfg["map_id"]), force=False)
            if cfg.get("strategy_id"):
                self.seed_initial_strategy(str(cfg["strategy_id"]), force=False)
        dry_run = bool(cfg.get("dry_run", False))
        auto_ready = bool(cfg.get("auto_ready", True))
        wait_for_rest_phase = bool(cfg.get("wait_for_rest_phase", False))
        round_entry_settle_sec = max(0.0, float(cfg.get("round_entry_settle_sec", 0.0)))
        ack_retries = max(0, int(cfg.get("ack_timeout_retries", 0)))
        pause_on_timeout = bool(cfg.get("pause_on_ack_timeout", False))
        # 实机模式（dry_run=False）默认不设单回合步数上限（支持高经济无限倒转/刷店），
        # 仅在调用方显式传入正整数或 dry_run 演练防死循环时生效
        raw_max_steps = cfg.get("max_actions_per_round")
        if raw_max_steps is not None and int(raw_max_steps) > 0:
            max_steps: int | None = max(1, int(raw_max_steps))
        else:
            max_steps = 28 if dry_run else None
        actions_log: list[str] = []
        blocked: set[int] = set()
        aa_blocked: set[int] = set()
        aa_rejected_equips: set[tuple[int, int]] = set()
        last_failed_sig: tuple[Any, ...] | None = None
        ready_clicked = False
        observe_aborted = False
        price_retried = False
        price_finish: tuple[int, int] | None = None
        announced = self._announced_status

        entry_turn = (self.state.match_epoch, self.state.round_num)
        self.source.open()
        init_events = self.source.poll_events(timeout=0.0)
        if init_events:
            self._consume_events(init_events)
            self._emit_first_packet_if_needed(on_status, announced, init_events)
        self._emit_capturer_ready_if_needed(on_status, announced)

        if wait_for_rest_phase and not self.state.is_spectating and not self.source.is_eof():
            standby_published = False
            while not (
                (self.state.is_rest_phase or self.state.in_promo_pick)
                and self.state.round_num is not None
                and self.state.roster_known
            ):
                if stop_event is not None and stop_event.is_set():
                    return {
                        "ok": True,
                        "degraded": False,
                        "degraded_reason": "",
                        "actions": actions_log,
                        "ready_clicked": False,
                        "packet_status": asdict(self.source.status()),
                        "trace": asdict(self.trace),
                    }
                unreadable = self._check_source_unreadable()
                if unreadable is not None:
                    break
                cur_st = self.source.status()
                if cur_st.state == "listening" and not standby_published:
                    standby_published = True
                    self.project_to_controller(phase="抓包单回合待命", save_snapshot=True, refresh_advisor=False)
                ev_w = self.source.poll_events(timeout=0.0)
                self._emit_capturer_ready_if_needed(on_status, announced)
                if ev_w:
                    self._consume_events(ev_w)
                    self._emit_first_packet_if_needed(on_status, announced, ev_w)
                    self.project_to_controller(phase="抓包单回合同步", save_snapshot=True, refresh_advisor=True)
                if self.state.is_spectating or self.source.is_eof():
                    break
                if (
                    (self.state.is_rest_phase or self.state.in_promo_pick)
                    and self.state.round_num is not None
                    and self.state.roster_known
                ):
                    break
                if stop_event is not None:
                    if stop_event.wait(self.poll_interval_sec):
                        break
                else:
                    time.sleep(self.poll_interval_sec)

        if self.state.is_spectating:
            return {"ok": True, "actions": [], "ready_clicked": False,
                    "round": self.state.round_num, "reason": "spectator"}
        if self.state.decision_active:
            return {"ok": True, "actions": [], "ready_clicked": False,
                    "round": self.state.round_num, "reason": "decision_active"}

        unreadable = self._check_source_unreadable()
        st = self.project_to_controller(phase="抓包休整回合", save_snapshot=True, refresh_advisor=True)
        if unreadable is not None:
            return {
                "ok": False,
                "degraded": True,
                "degraded_reason": unreadable.state,
                "actions": actions_log,
                "ready_clicked": False,
                "packet_status": asdict(unreadable),
                "trace": asdict(self.trace),
            }

        # 新回合刚切入休整期时，等待客户端播完横幅与商店滑出动画（同时持续吸收晚到增量报文）
        if (
            not dry_run
            and round_entry_settle_sec > 0.0
            and st.round_num is not None
            and (st.is_rest_phase or st.in_promo_pick)
            and self._settled_round != st.round_num
        ):
            if on_status is not None:
                on_status(f"[抓包稳态] R{st.round_num} 等待 {round_entry_settle_sec:.1f}s 让商店与入场动画滑稳...")
            settle_end = time.monotonic() + round_entry_settle_sec
            while time.monotonic() < settle_end:
                if stop_event is not None and stop_event.is_set():
                    break
                ev_s = self.source.poll_events(timeout=0.0)
                if ev_s:
                    self._consume_events(ev_s)
                if self._check_source_unreadable() is not None:
                    break
                rem = settle_end - time.monotonic()
                if rem <= 0.0:
                    break
                step_w = min(self.poll_interval_sec, rem)
                if stop_event is not None:
                    if stop_event.wait(step_w):
                        break
                else:
                    time.sleep(step_w)
            self._settled_round = st.round_num
            st = self.project_to_controller(phase="抓包休整回合", save_snapshot=True, refresh_advisor=True)

        step_idx = 0
        consecutive_logical_no_ack = 0
        # The first poll or shop animation may have advanced to a new round.
        # Never send an old ready-only request to that new board.
        ready_only = bool(cfg.get("ready_only", False))
        if ready_only and entry_turn != (self.state.match_epoch, self.state.round_num):
            return {
                "ok": True, "degraded": False, "degraded_reason": "", "actions": [],
                "ready_clicked": False, "waiting_for_ready": False,
                "packet_status": asdict(self.source.status()), "trace": asdict(self.trace),
            }
        prev_loop_in_promo: bool | None = None
        while (max_steps is None or step_idx < max_steps) and not ready_only:
            step_idx += 1
            if self._poll_pending_memory_override():
                st = self.project_to_controller(phase="抓包覆盖同步", save_snapshot=False, refresh_advisor=False)
            mc = self._read_manual_control_safe()
            if mc.get("paused") or mc.get("pending_commands"):
                self.trace.degraded_reason = "manual_paused"
                break

            unreadable = self._check_source_unreadable()
            if unreadable is not None:
                break

            if self.brain is None or st.round_num is None:
                break
            if self.state.decision_active or (not st.is_rest_phase and not st.in_promo_pick):
                break

            cur_in_promo = bool(st.in_promo_pick)
            if prev_loop_in_promo is not None and prev_loop_in_promo != cur_in_promo:
                blocked.clear()
                aa_blocked.clear()
            prev_loop_in_promo = cur_in_promo

            # A handoff rebuilds the local decision loop. Do not allow an
            # unconfirmed roll/toggle to be replayed on that same round.
            # 免费三选一（in_promo_pick）的 3–5 槽与普通商店槽位完全独立，绝不能被普通商店的 _held_shop_actions 污染。
            held = (
                set()
                if cur_in_promo
                else {
                    a for a, key in self._held_shop_actions.items()
                    if key == (self.state.match_epoch, self.state.round_num)
                }
            )
            blocked.update(held)
            aa_blocked.update(held)
            prev_seq = self.state.last_seq
            executed = False
            needs_ack = True
            action_label = ""
            should_end = False
            is_shop_action = False
            is_equip_action = False
            facing_target: tuple[int, int, str] | None = None
            was_in_promo = bool(st.in_promo_pick)
            receipt: PendingReceipt | None = None
            retry_action_fn: Callable[[], None] | None = None

            if getattr(self.brain, "is_alphaark", False) and self.owner is not None:
                try:
                    seat = self.brain.observe(self.owner, self._state_for_alphaark_observe(st))
                except Exception as exc:
                    if _is_unsupported_version_error(exc):
                        paused = self._handle_unsupported_version_entry(
                            exc,
                            dry_run=dry_run,
                            on_status=on_status,
                        )
                        return {
                            "ok": False,
                            "paused": paused,
                            "degraded": True,
                            "degraded_reason": _UNSUPPORTED_VERSION_REASON_CODE,
                            "observe_aborted": True,
                            "actions": actions_log,
                            "ready_clicked": False,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                        }
                    # 偶发报文乱序/半包态先吸收 200ms 晚到包复试一次，仍失败再安全中止本步且不盲目点就绪
                    try:
                        time.sleep(0.2)
                        late_obs = self.source.poll_events(timeout=0.0)
                        if late_obs:
                            self._consume_events(late_obs)
                            st = self.project_to_controller(phase="抓包观测重试同步", save_snapshot=True, refresh_advisor=False)
                        seat = self.brain.observe(self.owner, self._state_for_alphaark_observe(st))
                    except Exception as exc2:
                        if _is_unsupported_version_error(exc2):
                            paused = self._handle_unsupported_version_entry(
                                exc2,
                                dry_run=dry_run,
                                on_status=on_status,
                            )
                            return {
                                "ok": False,
                                "paused": paused,
                                "degraded": True,
                                "degraded_reason": _UNSUPPORTED_VERSION_REASON_CODE,
                                "observe_aborted": True,
                                "actions": actions_log,
                                "ready_clicked": False,
                                "packet_status": asdict(self.source.status()),
                                "trace": asdict(self.trace),
                            }
                        observe_aborted = True
                        if on_status is not None:
                            on_status(f"[抓包决策暂缓] AlphaArk 观测未通过（已跳过本步防崩溃，不盲点就绪）: {exc2 or exc}")
                        break
                try:
                    choice = self.brain.decide(
                        seat,
                        self._state_for_alphaark_observe(st),
                        blocked=aa_blocked,
                        auto_equip=bool(mc.get("auto_equip", True)),
                        rejected_equips=aa_rejected_equips,
                    )
                except AlphaArkOfferFull:
                    promo_offer_key = (
                        self.state.match_epoch,
                        st.round_num,
                        tuple(
                            (k, str(v.get("name") or ""))
                            for k, v in sorted(self.state.shop_cards.items())
                            if not v.get("bought")
                        ),
                    )
                    if (
                        dry_run
                        or self.actor is None
                        or not hasattr(self.brain, "promo_bench_sale")
                        or self._promo_sale_done_key == promo_offer_key
                    ):
                        observe_aborted = True
                        if on_status is not None:
                            on_status("[抓包晋升腾位] 免费三选一满备战席无法自动腾位，暂缓操作")
                        break
                    st_obs = self._state_for_alphaark_observe(st)
                    locked_fields = set(getattr(self.brain, "_override_locked_fields", ()) or ())
                    try:
                        try:
                            sale_plan = self.brain.promo_bench_sale(
                                seat, st_obs, locked=locked_fields, blocked=aa_blocked
                            )
                        except TypeError:
                            sale_plan = self.brain.promo_bench_sale(seat, st_obs)
                    except Exception as sale_exc:
                        observe_aborted = True
                        if on_status is not None:
                            on_status(f"[抓包晋升腾位] 计算腾位卖人方案异常：{sale_exc}")
                        break
                    if not sale_plan:
                        observe_aborted = True
                        if on_status is not None:
                            on_status("[抓包晋升腾位] 无可安全出售并换取免费卡的整备干员，暂缓选牌")
                        break
                    sale_piece, sale_pick = sale_plan
                    sale_slot = sale_piece.get("slot") if isinstance(sale_piece, dict) else getattr(sale_piece, "slot", None)
                    sale_uid = sale_piece.get("uid") if isinstance(sale_piece, dict) else getattr(sale_piece, "uid", None)
                    sale_name = str(
                        (sale_piece.get("name") if isinstance(sale_piece, dict) else getattr(sale_piece, "name", ""))
                        or ""
                    )
                    sale_meta = self.state.bench_units.get(int(sale_slot)) if sale_slot is not None else None
                    if (
                        sale_slot is None
                        or sale_meta is None
                        or sale_meta.get("is_summon")
                        or sale_name == "伊桑"
                    ):
                        observe_aborted = True
                        if on_status is not None:
                            on_status(f"[抓包晋升腾位] 腾位目标整备 #{sale_slot}「{sale_name}」不可安全出售，暂缓选牌")
                        break
                    self._dismiss_live_detail_if_open(st, on_status=on_status)
                    sale_slot_i = int(sale_slot)
                    sale_label = f"晋升腾位 · 卖出整备 #{sale_slot_i}「{sale_name}」"
                    self._promo_sale_done_key = promo_offer_key
                    if on_status is not None:
                        pick_lbl = getattr(sale_pick, "label", "") or "免费晋升卡"
                        on_status(f"[抓包晋升腾位] R{st.round_num} 满席遇 {pick_lbl}，先卖出整备 #{sale_slot_i}「{sale_name}」")
                    prev_seq_sale = self.state.last_seq
                    self.actor.sell_bench_unit(sale_slot_i, shop_expanded=bool(st.shop_expanded))
                    sale_receipt = PendingReceipt(self.state, "sell", slot=sale_slot_i, name=sale_name)
                    self.trace.actions_executed += 1
                    actions_log.append(sale_label)
                    ack_ok, paused_manual = self._wait_ack_with_retry(
                        prev_seq_sale,
                        sale_label,
                        lambda _s=sale_slot_i, _st=st: self.actor.sell_bench_unit(
                            _s, shop_expanded=bool(_st.shop_expanded)
                        ),
                        retries=ack_retries,
                        pause_on_timeout=pause_on_timeout,
                        on_status=on_status,
                        stop_event=stop_event,
                        is_shop_action=False,
                        live_state=st,
                        receipt=sale_receipt,
                    )
                    if not ack_ok:
                        return {
                            "ok": bool(paused_manual),
                            "paused": bool(paused_manual),
                            "degraded": True,
                            "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                            "actions": actions_log,
                            "ready_clicked": False,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                        }
                    if hasattr(self.brain, "record"):
                        try:
                            self.brain.record("sell", uid=sale_uid)
                        except Exception:
                            pass
                    st = self.project_to_controller(phase="抓包晋升腾位同步", save_snapshot=True, refresh_advisor=True)
                    aa_blocked.clear()
                    price_retried = False
                    continue
                except AlphaArkPriceMismatch as exc:
                    verdict = None
                    if not dry_run and not price_retried and cfg.get("mode", "auto") in ("auto", "single"):
                        try:
                            verdict = self._review_price_conflict(
                                exc, st, stop_event=stop_event, on_status=on_status,
                            )
                        except (AutoInputStopped, InputChannelError):
                            raise
                        except Exception as error:
                            if on_status:
                                on_status(f"[抓包卡价复核] 无法核对画面或报文：{error}")
                    if verdict == "retry" and (max_steps is None or step_idx < max_steps):
                        price_retried = True
                        st = self.project_to_controller(phase="抓包卡价已同步", save_snapshot=True,
                                                        refresh_advisor=False)
                        if on_status:
                            on_status("[抓包卡价复核] 新报文和画面已与模型一致，重新决策")
                        continue
                    if verdict == "finish" and not getattr(seat, "unknown_board", None):
                        price_finish = (self.state.match_epoch, st.round_num)
                        st = self.project_to_controller(phase="抓包卡价止损", save_snapshot=True,
                                                        refresh_advisor=False)
                        if on_status:
                            on_status(f"[强制继续] R{st.round_num} 两次确认「{exc.name}」价格与模型不符，"
                                      "未购买，结束本轮采购，按原设置摆位和就绪")
                        break
                    observe_aborted = True
                    if on_status:
                        on_status(f"[抓包卡价复核] 「{exc.name}」未通过复核或未满足强制继续条件，未购买或就绪")
                    break
                except Exception as exc:
                    if _is_unsupported_version_error(exc):
                        paused = self._handle_unsupported_version_entry(
                            exc,
                            dry_run=dry_run,
                            on_status=on_status,
                        )
                        return {
                            "ok": False,
                            "paused": paused,
                            "degraded": True,
                            "degraded_reason": _UNSUPPORTED_VERSION_REASON_CODE,
                            "observe_aborted": True,
                            "actions": actions_log,
                            "ready_clicked": False,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                        }
                    observe_aborted = True
                    if on_status is not None:
                        on_status(f"[抓包决策暂缓] AlphaArk 决策异常（不盲点就绪）: {exc}")
                    break
                action_label = str(getattr(choice, "label", "") or getattr(choice, "kind", ""))
                c_kind = str(getattr(choice, "kind", "") or "")
                choice_slot = getattr(choice, "slot", None)
                if choice_slot is None and c_kind == "buy":
                    choice_slot = (getattr(choice, "raw", None) or {}).get("slot")
                if self._shop_action_code(c_kind, choice_slot) in held:
                    observe_aborted = True
                    break
                if c_kind == "end":
                    should_end = True
                else:
                    is_shop_action = c_kind in ("buy", "offer", "refresh", "level", "upgrade", "freeze")
                    is_equip_action = c_kind == "equip"
                    if not dry_run and (is_shop_action or c_kind in ("equip", "field", "deploy", "sell", "bench")):
                        if not self._prepare_live_action_view(
                            st, on_status=on_status, stop_event=stop_event, shop=is_shop_action,
                        ):
                            observe_aborted = True
                            break
                    if on_status is not None and not dry_run:
                        on_status(f"[抓包动作] R{st.round_num} {action_label}")
                    executed, receipt = self._execute_alphaark_choice(choice, st, seat, dry_run=dry_run)
                    needs_ack = receipt is not None
                    retry_action_fn = lambda _c=choice, _st=st, _seat=seat: self._execute_alphaark_choice(
                        _c, _st, _seat, dry_run=False
                    )
                    if not executed:
                        self._block_alphaark_failed_choice(choice, aa_blocked, aa_rejected_equips)
                        sig = (c_kind, getattr(choice, "slot", None), str(getattr(choice, "raw", "")))
                        if sig == last_failed_sig:
                            break
                        last_failed_sig = sig
                        continue
            elif hasattr(self.brain, "predict_live_action"):
                eff_blocked = set(blocked)
                auto_equip_off = mc.get("auto_equip") is False
                if auto_equip_off:
                    eff_blocked.update((ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP))
                act, _val = self.brain.predict_live_action(eff_blocked)
                if auto_equip_off and int(act) in (ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP):
                    if int(act) in blocked:
                        break
                    blocked.add(int(act))
                    continue
                if int(act) in held:
                    observe_aborted = True
                    break
                action_label = _action_label_from_id(int(act), self.brain)
                if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                    should_end = True
                else:
                    if not dry_run and self.actor is not None and not self._can_execute_onnx_action(int(act)):
                        if int(act) in blocked:
                            break
                        blocked.add(int(act))
                        continue
                    is_shop_action = (
                        (ACT_BUY_START <= int(act) < ACT_BUY_START + SHOP_SLOTS)
                        or int(act) in (ACT_UPGRADE, ACT_REFRESH, ACT_FREEZE)
                    )
                    is_equip_action = int(act) in (ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP)
                    if not dry_run and not self._prepare_live_action_view(
                        st, on_status=on_status, stop_event=stop_event, shop=is_shop_action,
                    ):
                        observe_aborted = True
                        break
                    if on_status is not None and not dry_run:
                        on_status(f"[抓包动作] R{st.round_num} {action_label}")
                    receipt = self._execute_onnx_action(int(act), st, dry_run=dry_run)
                    executed = dry_run or receipt is not None
                    retry_action_fn = lambda _a=int(act), _st=st: self._execute_onnx_action(_a, _st, dry_run=False)
                    if not executed:
                        if int(act) in blocked:
                            break
                        blocked.add(int(act))
                        continue
            else:
                should_end = True

            if should_end:
                break

            if executed:
                last_failed_sig = None
                if needs_ack:
                    consecutive_logical_no_ack = 0
                    self.trace.actions_executed += 1
                else:
                    consecutive_logical_no_ack += 1
                    if consecutive_logical_no_ack >= 24:
                        # 仅防纯本地无触控逻辑动作（如 link）异常死循环，绝不限制真实经济/摆位步数
                        break
                actions_log.append(action_label)
                if not dry_run and receipt is not None:
                    if receipt.target is not None:
                        facing_target = (*receipt.target, receipt.facing)
                    ack_ok, paused_manual = self._wait_ack_with_retry(
                        prev_seq,
                        action_label,
                        retry_action_fn,
                        retries=ack_retries,
                        pause_on_timeout=pause_on_timeout,
                        on_status=on_status,
                        stop_event=stop_event,
                        is_shop_action=is_shop_action,
                        is_equip_action=is_equip_action,
                        live_state=st,
                        facing_target=facing_target,
                        receipt=receipt,
                    )
                    if not ack_ok:
                        code = self._shop_action_code(receipt.kind, receipt.slot)
                        if code is not None and not receipt.promo and (
                            receipt.kind in ("refresh", "freeze") or receipt.verified_unchanged
                            or (self.trace.degraded_reason == "ack_timeout" and self._force_continue_enabled())
                        ):
                            self._held_shop_actions[code] = (receipt.epoch, receipt.round)
                            if receipt.verified_unchanged:
                                # Do not commit a shadow action or fake a receipt.
                                st = self.project_to_controller(phase="抓包复核 · 跳过未生效操作", save_snapshot=True,
                                                                refresh_advisor=True)
                                continue
                            if on_status is not None:
                                on_status(f"[抓包复核] 本回合将跳过未确认的「{action_label}」，避免重复操作")
                        return {
                            "ok": bool(paused_manual),
                            "paused": bool(paused_manual),
                            "degraded": True,
                            "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                            "actions": actions_log,
                            "ready_clicked": False,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                        }
                    if receipt.kind == "refresh":
                        # A confirmed roll replaces the shelf. A new card in a
                        # previously blocked position is a different purchase.
                        for slot in range(SHOP_SLOTS):
                            self._held_shop_actions.pop(ACT_BUY_START + slot, None)
                    if getattr(self.brain, "is_alphaark", False):
                        self._record_alphaark_receipt(choice, receipt)
                        price_retried = False
                    st = self.project_to_controller(phase="抓包增量同步", save_snapshot=True, refresh_advisor=True)
                    if st.in_promo_pick and round_entry_settle_sec > 0.0:
                        # 三连刚触发免费三选一弹窗（1.3s）或二重奏连续第二轮免费三选一刷新（0.85s），留足卡面淡入缓冲
                        promo_wait = 1.3 if not was_in_promo else 0.85
                        promo_end = time.monotonic() + promo_wait
                        while time.monotonic() < promo_end:
                            if stop_event is not None and stop_event.is_set():
                                break
                            ev_p = self.source.poll_events(timeout=0.0)
                            if ev_p:
                                self._consume_events(ev_p)
                            time.sleep(min(self.poll_interval_sec, max(0.01, promo_end - time.monotonic())))
                        st = self.project_to_controller(phase="抓包三连入场同步", save_snapshot=True, refresh_advisor=True)
                    if getattr(self.brain, "is_alphaark", False):
                        aa_blocked.clear()
                    else:
                        blocked.clear()
                elif dry_run:
                    # dry_run 演练仅推进影子动作避免死循环
                    if hasattr(self.brain, "apply_shadow_action") and not getattr(self.brain, "is_alphaark", False):
                        try:
                            act_last = self.brain.last_decision.get("action")
                            if isinstance(act_last, int):
                                self.brain.apply_shadow_action(act_last)
                        except Exception:
                            break
                    else:
                        break

        # AlphaArk：采购结束后执行终局站位重排与朝向调优（纯抓包 s2c:328 回执确认）
        if (
            not ready_only
            and not self.trace.degraded_reason
            and not observe_aborted
            and not dry_run
            and self.brain is not None
            and getattr(self.brain, "is_alphaark", False)
        ):
            st, repo_ok, repo_paused = self._reposition_alphaark_board_packet_fast(
                st,
                actions_log,
                dry_run=dry_run,
                ack_retries=ack_retries,
                pause_on_timeout=pause_on_timeout,
                stop_event=stop_event,
                on_status=on_status,
            )
            if repo_ok is None:
                observe_aborted = True
            elif not repo_ok:
                is_unsupported = self.trace.degraded_reason == _UNSUPPORTED_VERSION_REASON_CODE
                return {
                    "ok": False if is_unsupported else bool(repo_paused),
                    "paused": bool(repo_paused),
                    "degraded": True,
                    "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                    "actions": actions_log,
                    "ready_clicked": False,
                    "packet_status": asdict(self.source.status()),
                    "trace": asdict(self.trace),
                }

        # ONNX / 规则引擎：采购结束后执行整备区干员部署阶段
        if (
            not ready_only
            and not self.trace.degraded_reason
            and not observe_aborted
            and not dry_run
            and self.brain is not None
            and not getattr(self.brain, "is_alphaark", False)
        ):
            self._last_deploy_paused = False
            deploy_res = self._deploy_onnx_board_packet_fast(
                st,
                actions_log,
                dry_run=dry_run,
                pause_on_timeout=pause_on_timeout,
                stop_event=stop_event,
                on_status=on_status,
            )
            if len(deploy_res) == 3:
                st, deploy_ok, deploy_paused = deploy_res
            else:
                st, deploy_ok = deploy_res
                deploy_paused = bool(self._last_deploy_paused) or (
                    self.trace.degraded_reason == "ack_timeout_paused"
                )
            if deploy_ok is None:
                observe_aborted = True
            elif not deploy_ok:
                return {
                    "ok": bool(deploy_paused),
                    "paused": bool(deploy_paused),
                    "degraded": True,
                    "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                    "actions": actions_log,
                    "ready_clicked": False,
                    "packet_status": asdict(self.source.status()),
                    "trace": asdict(self.trace),
                }
            if not observe_aborted and int(st.round_num or 0) in (14, 15):
                st, boss_ok, boss_paused = self._reposition_onnx_board_packet_fast(
                    st,
                    actions_log,
                    dry_run=dry_run,
                    ack_retries=ack_retries,
                    pause_on_timeout=pause_on_timeout,
                    stop_event=stop_event,
                    on_status=on_status,
                )
                if boss_ok is None:
                    observe_aborted = True
                elif not boss_ok:
                    return {
                        "ok": bool(boss_paused),
                        "paused": bool(boss_paused),
                        "degraded": True,
                        "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                        "actions": actions_log,
                        "ready_clicked": False,
                        "packet_status": asdict(self.source.status()),
                        "trace": asdict(self.trace),
                    }

        # 就绪门控：仅在无降级、未人工暂停、auto_ready=True 且非 single 就绪前暂停模式时执行就绪
        mc_end = self._read_manual_control_safe()
        if price_finish is not None and (
            not mc_end.get("force_continue") or not self.state.roster_known or not self.state.board_units
            or price_finish != (self.state.match_epoch, self.state.round_num)
        ):
            observe_aborted = True
        is_single_mode = str(cfg.get("mode") or "").strip().lower() == "single"
        pause_before_ready = bool(cfg.get("pause_before_ready", False)) or bool(mc_end.get("pause_before_ready", False)) or is_single_mode
        can_finish = (
            not self.state.is_spectating
            and not self.state.decision_active
            and not self.trace.degraded_reason
            and not observe_aborted
            and not dry_run
            and not mc_end.get("paused")
            and not mc_end.get("pending_commands")
            and not (stop_event is not None and stop_event.is_set())
            and st.is_rest_phase
            and not st.in_promo_pick
            and not st.is_ready
        )
        waiting_for_ready = can_finish and (pause_before_ready or not auto_ready)
        if can_finish and not waiting_for_ready and self.actor is not None:
            prev_seq = self.state.last_seq
            if on_status is not None:
                on_status(f"[抓包动作] R{st.round_num} 准备就绪")
            ready_receipt = PendingReceipt(self.state, "ready")
            self.actor.click_ready()
            self.trace.actions_executed += 1
            actions_log.append("准备就绪")
            ready_clicked = True
            if bool(cfg.get("defer_ready_popup", False)):
                # 混合全托管模式下点击「准备就绪」可能弹出本地「确认准备」二次弹窗（此时服务端尚未收包），
                # 最多轻等 1.5s 捕获直通回执，若无回执不标 ack_timeout，交由 Stronghold_ConfirmReadyPopup 立刻补点确认。
                self._wait_for_ack_or_delta(
                    prev_seq, ready_receipt, stop_event=stop_event, timeout=min(self.ack_timeout_sec, 1.5),
                )
            else:
                self._wait_for_ack_or_delta(prev_seq, ready_receipt, stop_event=stop_event)
            st = self.project_to_controller(phase="抓包已就绪", save_snapshot=True, refresh_advisor=True)

        return {
            "ok": not bool(self.trace.degraded_reason),
            "degraded": bool(self.trace.degraded_reason),
            "degraded_reason": self.trace.degraded_reason,
            "observe_aborted": observe_aborted,
            "waiting_for_ready": waiting_for_ready,
            "actions": actions_log,
            "ready_clicked": ready_clicked,
            "packet_status": asdict(self.source.status()),
            "trace": asdict(self.trace),
        }

    def run_auto_loop(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        max_rounds: int = 15,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """抓包快速全自动循环：休整期执行 `execute_rest_turn_packet_fast`，就绪后进入 `battle_wait` 消费战斗报文直至下回合休整。"""
        cfg = dict(cfg or {})
        live_wait = bool(cfg.get("live_wait", False))
        turns: list[dict[str, Any]] = []
        max_turns = max(1, int(max_rounds))
        announced = self._announced_status
        self.source.open()

        if live_wait:
            last_published_state = ""
            last_ready_round: int | None = None
            # 抓包自动模式每个回合只执行一次完整休整流程。开启「每回合摆完暂停等我纠正」
            # 或 auto_ready=False 时，执行完就安静等待人工点就绪/关闭暂停，绝不能把“还没就绪”
            # 当成“重新进休整回合”，否则会无限重复采购结算与终局站位优化。
            held_rest_turn: tuple[int, int | None] | None = None
            hold_announced_turn: tuple[int, int | None] | None = None
            last_epoch = self.state.match_epoch
            auto_ready_cfg = bool(cfg.get("auto_ready", True))
            while len(turns) < max_turns:
                if stop_event is not None and stop_event.is_set():
                    break
                events = self.source.poll_events(timeout=0.0)
                unreadable = self._check_source_unreadable()
                cur_st = self.source.status()
                self._emit_capturer_ready_if_needed(on_status, announced)
                if events:
                    last_published_state = cur_st.state
                    self._consume_events(events)
                    self._emit_first_packet_if_needed(on_status, announced, events)
                    phase_lbl = "抓包自动同步" if (self.state.is_rest_phase or self.state.in_promo_pick) else "抓包战斗态同步"
                    self.project_to_controller(
                        phase=phase_lbl,
                        save_snapshot=True,
                        refresh_advisor=bool(self.state.is_rest_phase or self.state.in_promo_pick),
                    )
                elif unreadable is not None:
                    self.project_to_controller(phase="抓包受限降级", save_snapshot=True, refresh_advisor=False)
                    break
                elif cur_st.state == "listening" and cur_st.state != last_published_state and not self.source.is_eof():
                    last_published_state = cur_st.state
                    self.project_to_controller(phase="抓包自动待命", save_snapshot=True, refresh_advisor=False)

                turn = (self.state.match_epoch, self.state.round_num)
                if (self.state.is_battle or self.state.match_epoch != last_epoch
                        or self.state.round_num != last_ready_round):
                    last_ready_round = None
                if self.state.is_battle or held_rest_turn != turn:
                    held_rest_turn = hold_announced_turn = None
                last_epoch = self.state.match_epoch

                self._poll_pending_memory_override()
                mc = self._read_manual_control_safe()
                manual_block = bool(mc.get("paused") or mc.get("pending_commands"))
                auto_pick_reward = bool(mc.get("auto_pick_reward", True)) and bool(cfg.get("auto_pick_reward", True))
                decision_blocked = manual_block or not auto_pick_reward
                pause_before_ready = bool(cfg.get("pause_before_ready") or mc.get("pause_before_ready"))
                hold_after_turn = pause_before_ready or not auto_ready_cfg
                held_this_round = held_rest_turn == turn and hold_after_turn
                resume_ready_only = held_rest_turn == turn and not hold_after_turn and not self.state.in_promo_pick
                if (
                    not decision_blocked
                    and self.state.decision_active
                    and self.state.is_my_decision_turn
                    and self.state.decision_available_options
                    and (self.actor is not None or bool(cfg.get("dry_run", False)))
                ):
                    dres = self.execute_reward_decision_packet_fast(
                        cfg.get("context"),
                        getattr(self.actor, "ctrl", None) if self.actor is not None else cfg.get("controller"),
                        cfg,
                        on_status=on_status,
                    )
                    if dres.get("paused"):
                        break
                    if (
                        self.source.is_eof()
                        and not dres.get("ok")
                        and dres.get("reason")
                        in ("coop_locate_zero_hits", "empty_frame", "no_input_channel", "decision_ack_timeout", "manual_control")
                    ):
                        break
                    if stop_event is not None:
                        if stop_event.wait(self.poll_interval_sec):
                            break
                    else:
                        time.sleep(self.poll_interval_sec)
                    continue

                can_run_turn = (
                    (self.state.is_rest_phase or self.state.in_promo_pick)
                    and not self.state.decision_active
                    and not self.state.is_question_round
                    and self.state.round_num is not None
                    and self.state.roster_known
                    and not self.state.is_ready
                    and (last_ready_round != self.state.round_num or self.state.in_promo_pick)
                    and not manual_block
                    and not held_this_round
                )
                if can_run_turn:
                    turn_cfg = dict(cfg)
                    turn_cfg["wait_for_rest_phase"] = False
                    if resume_ready_only:
                        # 暂停纠正期间主人可能已手动调整站位；恢复后只补点就绪，绝不重新规划覆盖。
                        turn_cfg["ready_only"] = True
                    res = self.execute_rest_turn_packet_fast(turn_cfg, stop_event=stop_event, on_status=on_status)
                    turns.append(res)
                    if not res.get("ok") or res.get("degraded_reason") == _UNSUPPORTED_VERSION_REASON_CODE:
                        break
                    if res.get("ready_clicked") or self.state.is_ready or bool(cfg.get("dry_run", False)):
                        last_ready_round = turn[1]
                    elif res.get("waiting_for_ready", hold_after_turn) and not res.get("observe_aborted"):
                        held_rest_turn = turn
                    continue

                if (
                    on_status is not None
                    and pause_before_ready
                    and not manual_block
                    and held_rest_turn == turn
                    and self.state.is_rest_phase
                    and not self.state.is_ready
                    and hold_announced_turn != turn
                ):
                    hold_announced_turn = turn
                    on_status(
                        f"[等待主人纠正] R{self.state.round_num} 本回合摆阵与穿装已完成！"
                        "请在模拟器手动调整装备/站位，调完在游戏内点准备就绪，"
                        "或在控制台关闭「每回合摆完暂停等我纠正」后由 AI 继续。"
                    )

                if self.source.is_eof() and not self.state.is_rest_phase:
                    break
                if stop_event is not None:
                    if stop_event.wait(self.poll_interval_sec):
                        break
                else:
                    time.sleep(self.poll_interval_sec)

            return {
                "ok": not bool(self.trace.degraded_reason),
                "mode": "auto",
                "turns": turns,
                "packet_status": asdict(self.source.status()),
                "trace": asdict(self.trace),
            }

        for _ in range(max_turns):
            if stop_event is not None and stop_event.is_set():
                break
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
                self.project_to_controller(phase="抓包自动轮询", save_snapshot=True, refresh_advisor=True)
            unreadable = self._check_source_unreadable()
            if unreadable is not None:
                break
            self._poll_pending_memory_override()
            mc_loop = self._read_manual_control_safe()
            auto_pick_loop = bool(mc_loop.get("auto_pick_reward", True)) and bool(cfg.get("auto_pick_reward", True))
            if (
                auto_pick_loop
                and not mc_loop.get("paused")
                and not mc_loop.get("pending_commands")
                and self.state.decision_active
                and self.state.is_my_decision_turn
                and self.state.decision_available_options
                and (self.actor is not None or bool(cfg.get("dry_run", False)))
            ):
                dres = self.execute_reward_decision_packet_fast(
                    cfg.get("context"),
                    getattr(self.actor, "ctrl", None) if self.actor is not None else cfg.get("controller"),
                    cfg,
                    on_status=on_status,
                )
                if dres.get("paused"):
                    break
            if (
                (self.state.is_rest_phase or self.state.in_promo_pick)
                and not self.state.decision_active
                and not self.state.is_question_round
            ):
                res = self.execute_rest_turn_packet_fast(cfg, stop_event=stop_event, on_status=on_status)
                turns.append(res)
                if not res.get("ok"):
                    break
            # battle_wait 态：等待下一回合 round_sync
            wait_deadline = time.monotonic() + max(0.5, float(cfg.get("battle_wait_timeout_sec", 5.0)))
            while time.monotonic() < wait_deadline:
                if stop_event is not None and stop_event.is_set():
                    break
                ev_b = self.source.poll_events(timeout=0.0)
                if ev_b:
                    self._consume_events(ev_b)
                    self.project_to_controller(phase="抓包战斗态同步", save_snapshot=True, refresh_advisor=False)
                    if self.state.is_rest_phase:
                        break
                if self._check_source_unreadable() is not None:
                    break
                if self.source.is_eof():
                    break
                time.sleep(self.poll_interval_sec)
            if self._check_source_unreadable() is not None:
                break
            if self.source.is_eof() and not self.state.is_rest_phase:
                break
        return {
            "ok": not bool(self.trace.degraded_reason),
            "mode": "auto",
            "turns": turns,
            "packet_status": asdict(self.source.status()),
            "trace": asdict(self.trace),
        }


class BackgroundPacketBridge:
    """
    混合全托管后台抓包桥接器（供 `Stronghold_AutoPlay` 与 `PacketFastController` 协同运行）：
      - 后台线程持续消费 `stronghold_cap.exe` 实时协议流，战斗期与休整期均实时刷新 `ai_memory_state.json`
        （战斗预测 / 手操建议 / 悬浮窗 / 棋盘商店账本）；
      - 进入休整期且名册就绪时，由 `execute_rest_turn` 按抓包执行回合，只有回执超时才按需点查；
      - 若中途刚接入暂缺名册或抓包器受限，明确返回未就绪原因供主控分级回退单回合 OCR 兜底，下回合自动切回纯抓包。
    """

    def __init__(
        self,
        source: PacketSource,
        *,
        owner: Any = None,
        brain: Any = None,
        ack_timeout_sec: float = 4.5,
        poll_interval_sec: float = 0.06,
        round_entry_settle_sec: float = 1.5,
        ack_timeout_retries: int = 1,
        pause_on_ack_timeout: bool = True,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.source = source
        self.owner = owner
        self.brain = brain
        self.round_entry_settle_sec = max(0.0, float(round_entry_settle_sec))
        self.ack_timeout_retries = max(0, int(ack_timeout_retries))
        self.pause_on_ack_timeout = bool(pause_on_ack_timeout)
        self.on_status = on_status

        self.pf = PacketFastController(
            source,
            owner=owner,
            brain=brain,
            actor=None,
            ack_timeout_sec=ack_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            on_status=on_status,
        )
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._last_ready_round: int | None = None
        self._held_rest_turn: tuple[int, int | None] | None = None
        # Pin an interrupted turn to recovery. Never send its economic action again
        # just because the pipeline re-entered before the client changed phases.
        self._recovery_turn: tuple[int, int | None] | None = None
        self._recovery_reason = ""
        self._last_ready_ts: float = 0.0
        self._paused_timeout_round: int | None = None
        self._observe_abort_round: int | None = None
        self._observe_abort_count: int = 0
        self._last_published_state = ""
        self._projection_suspended = False
        self._ui_wait_round: int | None = None
        self._ui_wait_since: float = 0.0
        self._ui_ready_btn_since: float = 0.0
        self._ui_wait_last_log_ts: float = 0.0
        self._ui_confirmed_round: int | None = None
        self._seen_match_epoch: int = 0

    def set_screen_size(self, width: int, height: int) -> None:
        w, h = int(width or 0), int(height or 0)
        if w < 320 or h < 180:
            return
        with self._lock:
            self.pf.state.width = w
            self.pf.state.height = h

    @contextmanager
    def suspend_projection_for_ocr(self):
        """OCR 兜底回合期间暂停后台投影写回 owner，避免与 OCR 账本并发冲突；但继续吸收协议包供下回合自动切回抓包。"""
        with self._lock:
            prev = self._projection_suspended
            self._projection_suspended = True
        try:
            yield
        finally:
            with self._lock:
                self._projection_suspended = prev

    def seed_initial_map(self, map_id: str, force: bool = False) -> None:
        with self._lock:
            self.pf.seed_initial_map(map_id, force=force)

    def seed_initial_strategy(self, strategy_id: str, force: bool = False) -> None:
        with self._lock:
            self.pf.seed_initial_strategy(strategy_id, force=force)

    def reset_for_new_match(self) -> None:
        """新开对局时线程安全清空抓包桥接器、状态机、解码器与回退缓存，阻断跨局观战/残留休整/超时态泄漏。"""
        with self._lock:
            self.pf.state.reset_for_new_match()
            dec = getattr(self.source, "_decoder", None) or getattr(self.source, "decoder", None)
            if dec is not None:
                if hasattr(dec, "_reset_match_state"):
                    try:
                        dec._reset_match_state()
                    except Exception:
                        pass
                else:
                    for attr, val in (
                        ("phase", "idle"),
                        ("view_seat", None),
                        ("my_seat", None),
                        ("_seat_confirmed", False),
                        ("round_num", None),
                        ("is_ready", False),
                        ("decision_active", False),
                    ):
                        if hasattr(dec, attr):
                            try:
                                setattr(dec, attr, val)
                            except Exception:
                                pass
            self.pf.trace.degraded_reason = ""
            self.pf._held_shop_actions.clear()
            self.pf._settled_round = None
            self.pf._viewport_synced_round = None
            self.pf._last_probe_cancel_btn = None
            self.pf._win32_bench_frame = None
            self.pf._alphaark_layout_seen.clear()
            self.pf._alphaark_layout_turn = None
            self.pf._last_deploy_paused = False
            self.pf._promo_sale_done_key = None
            self.pf.last_prediction = None
            self.pf.last_advice = None
            self.pf.last_live_state = None
            self.pf._synced_mode_key = None
            self.pf._saved_coop_sample_keys.clear()
            self.pf._coop_locate_miss = None
            if getattr(self.pf, "_calibration_ledger", None) is not None:
                try:
                    self.pf._calibration_ledger.discard()
                except Exception:
                    pass
            self._clear_recovery()
            self._held_rest_turn = None
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            self._paused_timeout_round = None
            self._observe_abort_round = None
            self._observe_abort_count = 0
            self._ui_wait_round = None
            self._ui_wait_since = 0.0
            self._ui_ready_btn_since = 0.0
            self._ui_wait_last_log_ts = 0.0
            self._ui_confirmed_round = None
            self._seen_match_epoch = self.pf.state.match_epoch

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self.source.open()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="stronghold-packet-bridge",
                daemon=True,
            )
            self._thread.start()

    def close(self) -> None:
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._started = False
            self.pf._settle_battle_calibration(final=True)
            try:
                self.source.close()
            except Exception:
                pass

    def _clear_recovery(self) -> None:
        if self.pf.trace.degraded_reason == "observe_aborted_paused":
            self.pf.trace.degraded_reason = ""
        elif self._recovery_turn is not None and self.pf.trace.degraded_reason == self._recovery_reason:
            self.pf.trace.degraded_reason = ""
        self._recovery_turn = None
        self._recovery_reason = ""

    def _recover_turn(self, turn, reason: str, result: dict[str, Any]) -> dict[str, Any]:
        st = self.pf.state
        if (turn != (st.match_epoch, st.round_num) or not st.round_num or st.is_ready
                or st.is_battle or not (st.is_rest_phase or st.in_promo_pick)):
            return {**result, "paused": False, "degraded_reason": "phase_changed"}
        if self._recovery_turn != turn and self.on_status is not None:
            self.on_status(f"[抓包恢复] R{st.round_num} {reason}，本回合不重放操作，转入画面复核")
        self._recovery_turn, self._recovery_reason = turn, reason
        self._paused_timeout_round = None
        self._observe_abort_round = None
        self._observe_abort_count = 0
        self.pf.trace.degraded_reason = reason
        held = tuple(code for code, key in self.pf._held_shop_actions.items() if key == turn)
        # With an empty board we cannot just submit Ready. Let OCR scan the
        # actual bench and deploy, keeping any suspect shop action blocked.
        empty_shop_recovery = reason == "ack_timeout" and not st.board_units and bool(held)
        return {**result, "ok": True, "paused": False, "degraded": True, "degraded_reason": reason,
                "recover_turn": turn, "round": turn[1], "ready_clicked": False,
                "blocked_shop": held,
                "ocr_turn": reason == "ocr_confirmed_waiting_sync" or st.in_promo_pick or empty_shop_recovery}

    def recovery_current(self, turn) -> bool:
        with self._lock:
            st = self.pf.state
            return (not self._stop_event.is_set() and self._recovery_turn == turn
                    and turn == (st.match_epoch, st.round_num) and not st.is_battle
                    and not st.is_ready and (st.is_rest_phase or st.in_promo_pick)
                    and self._last_ready_round != st.round_num)

    def recovery_ready(self, turn) -> None:
        with self._lock:
            if self.recovery_current(turn):
                self._last_ready_round = turn[1]
                self._last_ready_ts = time.monotonic()

    def _handle_round_or_match_transition(self, events: list[PacketEvent]) -> None:
        st = self.pf.state
        if st.is_spectating or st.is_battle or st.is_ready or self._recovery_turn != (st.match_epoch, st.round_num):
            self._clear_recovery()
        if st.is_spectating or st.is_battle or st.is_ready or self._held_rest_turn != (st.match_epoch, st.round_num):
            self._held_rest_turn = None
        if st.is_battle:
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            self._observe_abort_round = None
            self._observe_abort_count = 0
            self._ui_wait_round = None
            self._ui_confirmed_round = None
            self._ui_wait_since = 0.0
            self._ui_ready_btn_since = 0.0
            self.pf._settled_round = None
            self.pf._viewport_synced_round = None
        elif self._last_ready_round is not None and st.round_num != self._last_ready_round:
            self._last_ready_round = None
            self._last_ready_ts = 0.0
        if self._paused_timeout_round is not None and st.round_num is not None and st.round_num != self._paused_timeout_round:
            self._paused_timeout_round = None
            self.pf.trace.degraded_reason = ""
        match_reset = self._seen_match_epoch != st.match_epoch
        if match_reset:
            self._seen_match_epoch = st.match_epoch
        for ev in events:
            p = ev.payload or {}
            src_msg = p.get("source_msg")
            ev_round = _safe_int(p.get("round_num", p.get("round")))
            is_stale_res = (
                ev.kind == "battle_result"
                and st.round_num is not None
                and ev_round is not None
                and max(1, min(15, ev_round)) < st.round_num
            )
            if src_msg == 300 or (ev.kind == "battle_result" and str(p.get("phase") or "") == "result" and not is_stale_res):
                match_reset = True
        if match_reset:
            self._clear_recovery()
            self._held_rest_turn = None
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            self._paused_timeout_round = None
            self._observe_abort_round = None
            self._observe_abort_count = 0
            self._ui_wait_round = None
            self._ui_confirmed_round = None
            self.pf._settled_round = None
            self.pf._viewport_synced_round = None
            if self.pf.trace.degraded_reason in (
                "ack_timeout_paused",
                "observe_aborted_paused",
                _UNSUPPORTED_VERSION_REASON_CODE,
            ):
                self.pf.trace.degraded_reason = ""

    def _poll_once_locked(self) -> None:
        events = self.source.poll_events(timeout=0.0)
        unreadable = self.pf._check_source_unreadable()
        cur_st = self.source.status()
        self.pf._emit_capturer_ready_if_needed(self.on_status, self.pf._announced_status)
        if events:
            self._last_published_state = cur_st.state
            was_spectating = self.pf.state.is_spectating
            self.pf._consume_events(events)
            self._handle_round_or_match_transition(events)
            if self.pf.state.is_spectating and not was_spectating and self.on_status is not None:
                self.on_status("[联机观战] 已切到队友视角，停止局内操作，等待结算或本人视角恢复")
            self.pf._emit_first_packet_if_needed(self.on_status, self.pf._announced_status, events)
            if not self._projection_suspended:
                in_rest = bool(self.pf.state.is_rest_phase or self.pf.state.in_promo_pick)
                has_ocr_board = bool(getattr(self.owner, "board_unit_records", None))
                new_match_pending = self.pf.state.match_epoch != self.pf._projected_match_epoch
                only_status = (not self.pf.state.roster_known) and has_ocr_board and (not new_match_pending)
                self.pf.project_to_controller(
                    phase="联机观战" if self.pf.state.is_spectating else ("抓包实时同步" if in_rest else "抓包战斗态同步"),
                    save_snapshot=True,
                    refresh_advisor=(in_rest and not only_status),
                    status_only=only_status,
                )
        elif unreadable is not None and unreadable.state != self._last_published_state:
            self._last_published_state = unreadable.state
            if self.on_status is not None:
                self.on_status(f"⚠️ [抓包通道受限] {unreadable.state}: {unreadable.last_error}（休整期将按分级兜底回退 OCR）")
            if not self._projection_suspended:
                self.pf.project_to_controller(
                    phase="抓包受限兜底",
                    save_snapshot=True,
                    refresh_advisor=False,
                    status_only=True,
                )
        elif cur_st.state == "listening" and cur_st.state != self._last_published_state and not self.source.is_eof():
            self._last_published_state = cur_st.state
            if not self._projection_suspended:
                self.pf.project_to_controller(
                    phase="抓包监听待命",
                    save_snapshot=True,
                    refresh_advisor=False,
                    status_only=True,
                )

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    self._poll_once_locked()
            except Exception:
                pass
            self._stop_event.wait(self.pf.poll_interval_sec)

    def _poll_once_brief(self) -> None:
        with self._lock:
            self._poll_once_locked()

    def is_decision_active(self) -> bool:
        with self._lock:
            if self.pf._check_source_unreadable() is not None:
                return False
            return bool(self.pf.state.decision_active and self.pf.state.decision_options)

    def get_decision_status(self) -> dict[str, Any]:
        with self._lock:
            st = self.pf.state
            avail = list(st.decision_available_options)
            is_coop = bool(st.is_coop_mode)
            if not st.mode_id and len(st.decision_order) > 1:
                is_coop = True
            return {
                "active": bool(st.decision_active),
                "is_coop": is_coop,
                "mode_id": st.mode_id,
                "my_seat": st.my_seat,
                "event_id": st.decision_event_id,
                "options": list(st.decision_options),
                "available_options": avail,
                "option_count": len(avail),
                "total_option_count": len(st.decision_options),
                "picked": dict(st.decision_picked),
                "order": list(st.decision_order),
                "order_len": len(st.decision_order),
                "turn_seq": int(st.decision_turn_seq),
                "current_seat": st.decision_current_seat,
                "is_my_turn": bool(st.is_my_decision_turn),
                "turn_deadline_s": st.decision_turn_deadline_s,
                "phase_deadline_s": st.decision_phase_deadline_s,
                "decision_seq": int(st.decision_seq),
                "last_my_pick_opt": st.last_decision_my_pick_opt,
                "round_num": st.round_num,
            }

    def execute_reward_decision(
        self,
        context: Any,
        controller: Any,
        cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """并发安全执行抓包直读抉择（点击与等待 s2c:332/302 回执期间绝不长持 self._lock，确保后台轮询不阻塞）。"""
        run_cfg = dict(cfg or {})
        if run_cfg.get("ui_scale") is not None:
            with self._lock:
                self.pf._sync_ui_scale(cfg=run_cfg, owner=self.owner)
        return self.pf.execute_reward_decision_packet_fast(
            context,
            controller,
            run_cfg,
            on_status=self.on_status,
            state_lock=self._lock,
            poll_fn=self._poll_once_brief,
        )

    def is_in_battle(self) -> bool:
        with self._lock:
            if self.pf._check_source_unreadable() is not None:
                return False
            st = self.pf.state
            if st.round_num is None or st.decision_active:
                return False
            if st.is_battle:
                return True
            if st.is_rest_phase and (st.is_ready or self._last_ready_round == st.round_num):
                return True
            return False

    def waiting_for_manual_ready(self) -> bool:
        """Keep the desktop rest detector out of the OCR fallback during manual corrections."""
        with self._lock:
            st = self.pf.state
            if (self._held_rest_turn != (st.match_epoch, st.round_num)
                    or not st.is_rest_phase or st.is_ready or st.in_promo_pick):
                return False
            mc = self.pf._read_manual_control_safe()
            return bool(mc.get("pause_before_ready") or mc.get("paused") or mc.get("pending_commands"))

    @property
    def is_spectating(self) -> bool:
        return self.pf.state.is_spectating

    def is_rest_turn_ready(self) -> tuple[bool, str]:
        with self._lock:
            if self.is_spectating:
                return False, "联机观战中，不操作队友棋盘"
            unreadable = self.pf._check_source_unreadable()
            if unreadable is not None:
                return False, f"抓包通道受限({unreadable.state}: {unreadable.last_error})"
            st = self.pf.state
            if st.round_num is None:
                return False, "尚未收到本局回合报文，正在等待同步"
            if not st.roster_known:
                return False, "暂缺干员名册，正在等待同步"
            if st.decision_active or st.is_question_round:
                return False, "当前处于战术/悬赏决策弹窗，交由弹窗节点处理"
            if not (st.is_rest_phase or st.in_promo_pick):
                return False, "当前协议状态尚未切入休整期"
            if st.is_ready or self._last_ready_round == st.round_num:
                return False, "本回合抓包已点击就绪，等待战斗开始"
            if (self.pf.trace.degraded_reason == _UNSUPPORTED_VERSION_REASON_CODE
                    and self._recovery_turn != (st.match_epoch, st.round_num)):
                return False, "检测到新版本表外未收录条目，已安全暂停待人工接管"
            return True, ""

    def clear_stale_ready_if_visible(
        self,
        image: Any,
        vision: Any,
        *,
        k: float = 1.0,
        stale_sec: float = 8.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> bool:
        """
        假就绪死锁自愈（零 OCR）：
        若点击「准备就绪」后因吞触控或确认弹窗被取消导致服务端始终未收到就绪/开战报文，
        超过 `stale_sec` 秒且右上角青绿「准备就绪」按钮仍在画面中，则解除 `_last_ready_round` 锁定重新接管。
        """
        with self._lock:
            st = self.pf.state
            rd = st.round_num
            if rd is None or self._last_ready_round != rd or st.is_battle or st.is_ready:
                return False
            if self._last_ready_ts <= 0.0:
                return False
            now = float(clock_fn())
            if (now - self._last_ready_ts) < max(0.0, float(stale_sec)):
                return False
            if image is None or vision is None or not hasattr(vision, "is_rest_ui_ready_fast"):
                return False
            try:
                if getattr(image, "size", 0) == 0 or float(image.max()) <= 0.0:
                    return False
                ready_vis, _shop_vis = vision.is_rest_ui_ready_fast(image, k=k)
            except Exception:
                return False
            if not ready_vis:
                return False
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            if self.on_status is not None:
                self.on_status(
                    f"[抓包自愈] R{rd} 点击准备就绪已超过 {stale_sec:.0f}s 仍未开战且「准备就绪」仍在画面，解除假就绪锁定并重新接管！"
                )
            return True

    def check_client_ui_gate(
        self,
        image: Any,
        vision: Any,
        *,
        k: float = 1.0,
        clock_fn: Callable[[], float] = time.monotonic,
        context: Any = None,
    ) -> tuple[bool, str]:
        """
        零 OCR 客户端画面就绪门控：
        服务端通常比客户端动画早 5–12 秒发出下回合 `s2c:302` 休整报文。本方法在 `<1ms` 内检测
        右上角青绿「准备就绪」与底部「刷新/冻结」展开像素，确保客户端真正播完战后结算、角色复活与商店滑出后再出手，
        同时不阻塞 `Stronghold_PickReward / Stronghold_PickBounty` 截获回合间三选一弹窗。
        """
        with self._lock:
            rd = self.pf.state.round_num
            if rd is None or image is None or vision is None or not hasattr(vision, "is_rest_ui_ready_fast"):
                return True, "skip_no_vision"
            try:
                if getattr(image, "size", 0) == 0 or float(image.max()) <= 0.0:
                    return True, "skip_blank_frame"
            except Exception:
                return True, "skip_invalid_frame"

            now = float(clock_fn())
            if self._ui_wait_round != rd:
                self._ui_wait_round = rd
                self._ui_wait_since = now
                self._ui_ready_btn_since = 0.0
                self._ui_wait_last_log_ts = 0.0

            ready_vis, shop_vis = vision.is_rest_ui_ready_fast(image, k=k)
            if ready_vis and shop_vis:
                self.pf.state.shop_expanded = True
                self._ui_confirmed_round = rd
                self.pf._sync_live_theme_from_image(image, vision)
                geo = getattr(self.owner, "geo", None)
                if geo is not None and hasattr(geo, "update_viewport_from_image"):
                    try:
                        img_w, img_h = int(image.shape[1]), int(image.shape[0])
                        prev_shift = geo.bench_shifted_right(img_w, img_h)
                        prev_mirror = geo.board_mirrored(img_w, img_h) if hasattr(geo, "board_mirrored") else False
                        geo.update_viewport_from_image(image, k=k)
                        if (rd in (14, 15) and self.pf.state.is_coop_mode
                                and hasattr(geo, "confirm_boss_rest_camera")):
                            geo.confirm_boss_rest_camera(image, shop_expanded=True)
                        cur_shift = geo.bench_shifted_right(img_w, img_h)
                        cur_mirror = geo.board_mirrored(img_w, img_h) if hasattr(geo, "board_mirrored") else False
                        if cur_mirror and not prev_mirror and self.on_status is not None:
                            self.on_status(
                                f"[抓包镜头校准] R{rd} 联机首领在左侧，棋盘和朝向已镜像，装备栏按从左到右定位"
                            )
                        elif cur_shift and not prev_shift and self.on_status is not None:
                            self.on_status(f"[抓包镜头校准] R{rd} 检测到首领战展开镜头右移半格，已自动对齐整备/棋盘/装备坐标")
                    except Exception:
                        pass
                return True, "ui_and_shop_ready"

            if ready_vis:
                if self._ui_ready_btn_since <= 0.0:
                    self._ui_ready_btn_since = now
                if (now - self._ui_ready_btn_since) >= 3.5:
                    self.pf.state.shop_expanded = False
                    self._ui_confirmed_round = rd
                    return True, "ready_shop_collapsed"
                if self.on_status is not None and (now - self._ui_wait_last_log_ts) >= 3.0:
                    self._ui_wait_last_log_ts = now
                    self.on_status(f"[抓包等待商店] R{rd} 客户端已切入休整期，等待商店滑出动画就位...")
                return False, "waiting_shop_open"

            if (now - self._ui_wait_since) >= 16.0:
                # 超时兜底绝不盲放行（防异常退局滞留旧休整态后在大厅/选策页盲点），必须先做画面休整态校验。
                verified_rest = False
                if (context is not None or getattr(vision, "_custom_ocr_fn", None) is not None) and hasattr(vision, "read_state"):
                    try:
                        st_chk = vision.read_state(
                            context,
                            image,
                            read_shop=False,
                            controls_only=True,
                            k=k,
                            preserve_camera=True,
                        )
                        if (
                            bool(getattr(st_chk, "is_rest_phase", False))
                            and not bool(getattr(st_chk, "is_battle", False))
                            and not bool(getattr(st_chk, "is_ready", False))
                            and getattr(st_chk, "round_num", None) in (None, rd)
                        ):
                            verified_rest = True
                    except Exception:
                        verified_rest = False
                else:
                    try:
                        shop_only = (
                            bool(vision.is_shop_expanded_fast(image, k=k))
                            if hasattr(vision, "is_shop_expanded_fast")
                            else False
                        )
                        promo_vis = (
                            bool(vision._has_free_pick_prices(image))
                            if (self.pf.state.in_promo_pick and hasattr(vision, "_has_free_pick_prices"))
                            else False
                        )
                        battle_banner = (
                            bool(vision._classic_battle_banner(image))
                            if hasattr(vision, "_classic_battle_banner")
                            else False
                        )
                        verified_rest = bool((shop_only or promo_vis) and not battle_banner)
                    except Exception:
                        verified_rest = False
                if verified_rest:
                    self._ui_confirmed_round = rd
                    self.pf._sync_live_theme_from_image(image, vision)
                    return True, "ui_wait_timeout_fallback"
                if self.on_status is not None and (now - self._ui_wait_last_log_ts) >= 5.0:
                    self._ui_wait_last_log_ts = now
                    self.on_status(
                        f"[抓包等待画面] R{rd} 超时复核当前画面非休整态，拒绝盲目放行（防跨局误点大厅/选策页）"
                    )
                return False, "ui_wait_timeout_not_rest"
            if self.on_status is not None and (now - self._ui_wait_last_log_ts) >= 3.0:
                self._ui_wait_last_log_ts = now
                self.on_status(f"[抓包等待画面] R{rd} 已收到休整报文，等待客户端播完战斗结算与切场动画...")
            return False, "waiting_client_rest_ui"

    def execute_rest_turn(
        self,
        controller: Any,
        cfg: dict[str, Any] | None = None,
        *,
        actor: Any = None,
        ocr_context: Any = None,
    ) -> dict[str, Any]:
        """持锁暂停后台消费，任务线程可在回执超时后用本回合的 OCR 上下文查名。"""
        cfg = dict(cfg or {})
        with self._lock:
            self.pf._sync_ui_scale(cfg=cfg, owner=self.owner)
            # 执行前先排空积压报文确保状态为毫秒级最新
            try:
                evs = self.source.poll_events(timeout=0.0)
                if evs:
                    self.pf._consume_events(evs)
                    self._handle_round_or_match_transition(evs)
            except Exception:
                pass

            st = self.pf.state
            turn = (st.match_epoch, st.round_num)
            # A manual ready or a battle transition can arrive after the UI scheduled this action.
            if st.is_spectating or st.decision_active or st.is_ready or st.is_battle or (
                st.round_num is not None and self._last_ready_round == st.round_num
            ):
                return {"ok": True, "actions": [], "ready_clicked": False, "round": st.round_num}
            if self._recovery_turn is not None:
                if self._recovery_turn == turn:
                    return self._recover_turn(turn, self._recovery_reason, {"actions": []})
                self._clear_recovery()
            if self._held_rest_turn == turn and not st.in_promo_pick:
                if (self.waiting_for_manual_ready() or cfg.get("pause_before_ready")
                        or not cfg.get("auto_ready", True) or not st.is_rest_phase):
                    return {"ok": True, "actions": [], "ready_clicked": False,
                            "waiting_for_ready": True, "round": st.round_num}
                # The player may have changed the board or equipped items during the hold.
                cfg["ready_only"] = True

            eff_actor = actor
            if eff_actor is None and controller is not None and self.owner is not None:
                from .actions import ActionTimings, COOP_ACTION_TIMINGS
                from .coop_support import PLAY_MODE_COOP, normalize_play_mode

                w, h = self.pf.state.width, self.pf.state.height
                try:
                    info = getattr(controller, "info", None)
                    if isinstance(info, dict):
                        pass
                except Exception:
                    pass
                play_mode = normalize_play_mode(cfg.get("play_mode"))
                timings = COOP_ACTION_TIMINGS if play_mode == PLAY_MODE_COOP else ActionTimings()
                eff_actor = NativeMaaActions(
                    controller,
                    self.owner.geo,
                    w,
                    h,
                    dry_run=bool(cfg.get("dry_run", False)),
                    ui_scale=float(cfg.get("ui_scale", 1.0) or 1.0),
                    prefer_hotkeys=bool(cfg.get("prefer_hotkeys", False)),
                    timings=timings,
                    before_input=getattr(self.owner, "_check_auto_input", None),
                )

            self.pf.actor = eff_actor
            if self.pf.trace.degraded_reason in (
                "ack_timeout",
                "ack_timeout_paused",
                "observe_aborted_paused",
                "manual_paused",
                "phase_changed",
            ):
                if self.pf.trace.degraded_reason == "observe_aborted_paused":
                    self._observe_abort_round = None
                    self._observe_abort_count = 0
                self.pf.trace.degraded_reason = ""

            eff_settle = float(cfg.get("round_entry_settle_sec", self.round_entry_settle_sec))
            if self._ui_confirmed_round == self.pf.state.round_num and self.pf.state.shop_expanded:
                eff_settle = min(eff_settle, 0.35)
            run_cfg = {
                **cfg,
                "mode": str(cfg.get("mode") or "auto"),
                "wait_for_rest_phase": False,
                "defer_ready_popup": True,
                "round_entry_settle_sec": eff_settle,
                "ack_timeout_retries": int(cfg.get("ack_timeout_retries", self.ack_timeout_retries)),
                "pause_on_ack_timeout": bool(cfg.get("pause_on_ack_timeout", self.pause_on_ack_timeout)),
            }
            live_input = (
                not run_cfg.get("dry_run") and run_cfg["mode"] in ("auto", "single")
                and not str(getattr(self.source, "source_kind", "")).startswith("replay")
                and eff_actor is not None and not getattr(eff_actor, "dry_run", False)
            )
            self.pf._receipt_context = ocr_context if live_input else None
            try:
                res = self.pf.execute_rest_turn_packet_fast(
                    run_cfg,
                    stop_event=self._stop_event,
                    on_status=self.on_status,
                )
            except InputChannelError as exc:
                if not live_input or not self.pf._force_continue_enabled():
                    raise
                return self._recover_turn(turn, "input_channel_error", {"actions": [], "error": str(exc)})
            finally:
                self.pf._receipt_context = None
            reason = res.get("degraded_reason")
            if not run_cfg.get("dry_run") and not res.get("paused") and (
                reason == "ocr_confirmed_waiting_sync"
                or (reason in ("ack_timeout", _UNSUPPORTED_VERSION_REASON_CODE) and self.pf._force_continue_enabled())
            ):
                return self._recover_turn(turn, reason, res)
            if res.get("ready_clicked") or self.pf.state.is_ready:
                self._held_rest_turn = None
                self._last_ready_round = turn[1]
                self._last_ready_ts = time.monotonic()
            elif (res.get("waiting_for_ready") and st.round_num is not None
                  and turn == (st.match_epoch, st.round_num) and self._held_rest_turn != turn):
                self._held_rest_turn = turn
                if self.on_status is not None:
                    self.on_status(
                        f"[等待主人纠正] R{st.round_num} 已完成本回合操作。请手动就绪，"
                        "或关闭「每回合摆完暂停等我纠正」后继续。"
                    )
            if res.get("degraded_reason") == _UNSUPPORTED_VERSION_REASON_CODE:
                self._paused_timeout_round = self.pf.state.round_num
                self._observe_abort_round = None
                self._observe_abort_count = 0
                return res
            if res.get("observe_aborted"):
                rd_cur = self.pf.state.round_num
                if self._observe_abort_round == rd_cur:
                    self._observe_abort_count += 1
                else:
                    self._observe_abort_round = rd_cur
                    self._observe_abort_count = 1
                if self._observe_abort_count >= 3 and not run_cfg.get("dry_run"):
                    if self.pf._force_continue_enabled():
                        return self._recover_turn(turn, "observe_aborted", res)
                    if not run_cfg.get("pause_on_ack_timeout", True):
                        return res
                    if not self.pf._pause_after_error():
                        return self._recover_turn(turn, "observe_aborted", res)
                    self._paused_timeout_round = rd_cur
                    self.pf.trace.degraded_reason = "observe_aborted_paused"
                    if self.on_status is not None:
                        self.on_status(
                            f"[抓包暂停] R{rd_cur} 连续 {self._observe_abort_count} 次观测未通过，已自动切入「人工接管暂停」待命（防空转刷屏）"
                        )
            else:
                self._observe_abort_round = None
                self._observe_abort_count = 0
            if res.get("paused"):
                self._paused_timeout_round = self.pf.state.round_num
            return res


# 向后/规划文档兼容别名
PacketFastRunner = PacketFastController
