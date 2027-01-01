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
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

from .actions import AutoInputStopped, InputChannelError, NativeMaaActions
from .drag_shop import closure_drawer_observation, pc_closure_camera, wait_for_drawer
from . import classic_shop
from .board_swap import select_next_board_reposition_move
from .diy_slots import LocalDiySlots
from .parallel_advice import ParallelAdvice
from .coop_support import CoopPrepBudget
from .alphaark_policy import AlphaArkOfferFull, AlphaArkPriceMismatch, equip_capacity
from .alphaark_ready import live_ready_threshold
from .alphaark_sim_rerank import format_layout_rerank_note, format_layout_source, normalize_battle_sim_preference
from .battle_calibration import BattleCalibrationLedger, calibration_state_digest
from .geometry import PixelPoint, shop_upgrade_center
from .packet_receipts import PendingReceipt, sale_entity
from .packet_wait import (InventoryTrail, ReceiptWait, complete_shelf, complete_shop_inventory,
                          full_snapshot, original_effect)
from . import muelsyse, packet_shadow
from .packet_wait import shadow_sync
from .packet_layout import LayoutProbe, independent_step, late_layout_matches
from .stronghold_proto import is_coupon_offer, resolve_room_bans
from .packet_capture import (
    operator_identity,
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


def _ready_label(text: str) -> bool:
    """PC 标题与快捷键可混入英文。中文必须完整且唯一，拒绝取消、否定及其他提示。"""
    return bool(re.fullmatch(r"[A-Za-z]*准备就绪[A-Za-z]*", "".join((text or "").split())))


@dataclass
class _ReceiptFinish:
    """本轮已放弃核销。禁止重新进模型或整轮 OCR，只可复核就绪。"""
    turn: tuple[int, int | None, int | None]
    mode: str | None
    next_check: float = 0.
    submitted: bool = False


@dataclass
class _VerifiedMove:
    seq: int
    receipt: PendingReceipt
    reading: Any
    choice: Any = None


@dataclass
class PacketFastTrace:
    """抓包快速模式运行期不变量追踪计数（供自动化测试严格断言）。"""

    confirm_view_clicks: int = 0        # 超时复核时的详情查询次数
    post_action_verify_calls: int = 0   # 超时复核次数
    ocr_calls: int = 0                  # 复核过程中交给识图的帧数
    ocr_receipts_confirmed: int = 0     # 经画面核实完成的操作，不计为网络回执
    ocr_assisted_acks: int = 0          # 查名完成后才收到真实回执，单独统计
    ocr_unchanged_skips: int = 0         # 多帧确认商店未变，本回合屏蔽该操作
    solo_source_resumes: int = 0         # 完整休整或库存已解除旧通道错误
    solo_shop_waits: int = 0             # 单人展开或刷新后复核按钮所在界面
    solo_sale_waits: int = 0             # 单人整备区穿装后，下次出售前等待镜头归位
    solo_merge_unlocks: int = 0          # 合成后腾出的整备格不继承原干员的撤回限制
    solo_shop_cancels: int = 0           # 画面变化或决策过期，未发出点击
    boss_refresh_waits: int = 0          # 首领战刷新后等货架切换
    boss_equip_waits: int = 0            # 首领战穿装后等镜头归位
    coop_equip_waits: int = 0            # 联机普通回合穿装后等镜头归位
    packet_events_processed: int = 0
    actions_executed: int = 0
    action_acks_received: int = 0
    shadow_steps: int = 0
    shadow_resumes: int = 0
    ack_timeouts: int = 0
    retired_drags: int = 0              # 经本人完整库存核实后作废，不计模型成功
    layout_probes: int = 0              # 为恢复站位发起的独立移动
    layout_resyncs: int = 0             # 收到同一席位完整站位并逐一对上实体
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
    # The last picker can receive 332 and the next 302 in the same poll.
    # Keep the receipt separate from live card state, which 302 must clear.
    local_pick_receipt: tuple[int, int, int, str, tuple[str, ...], int, int] | None = None

    money: int | None = None
    level: int | None = None
    hp: int | None = None
    _seat_hp: tuple[int, int, int, int] | None = field(default=None, init=False, repr=False, compare=False)
    upgrade_cost: int | None = None
    refresh_cost: int | None = None
    free_refreshes: int = 0
    # 诊断用。账本默认值 0 无法区分最近一帧货架未报价和明确为零。
    shop_free_field: str = field(default="未知", compare=False, repr=False)
    frozen: bool | None = None
    remaining_deploy: int | None = None
    deploy_cap: int | None = None
    hand_full: bool = False
    shop_capacity: int | None = None

    map_id: str = ""
    boss_id: str | None = None
    hidden_boss_id: str | None = None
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
    live_effects: list = field(default_factory=list)
    live_bounties: list = field(default_factory=list)
    live_mates: list = field(default_factory=list)
    team_lp: int | None = None
    team_profiles: dict[int, dict[str, Any]] = field(default_factory=dict)
    teammates_info_raw: list[dict[str, Any]] = field(default_factory=list)
    teammates_summary: dict[str, Any] = field(default_factory=dict)
    latest_team_hp: dict[int, int] = field(default_factory=dict)
    battle_start_team_hp: dict[int, int] = field(default_factory=dict)
    battle_start_round: int | None = None
    coop_assist_active: bool = False
    round_survivors: dict[int, int] = field(default_factory=dict)
    round_leaks: dict[int, int] = field(default_factory=dict)

    enemy_buff_summary: dict[str, Any] = field(default_factory=dict)

    shop_cards: dict[int, dict[str, Any]] = field(default_factory=dict)
    board_units: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    summon_board_cells: dict[tuple[int, int], str] = field(default_factory=dict)
    summon_owner_ids: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    bench_units: dict[int, dict[str, Any]] = field(default_factory=dict)
    stand_in_map: dict[str, str] = field(default_factory=dict)
    stand_in_variants: dict[str, tuple[str, ...]] = field(default_factory=dict)
    local_diy_slots: LocalDiySlots | None = field(default=None, init=False)
    # 实体编号用于移动和库存回执，单独保存以免干扰模型和 OCR 的内容比较。
    board_entity_ids: dict[tuple[int, int], int] = field(default_factory=dict, init=False, repr=False, compare=False)
    bench_entity_ids: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    overflow_bench: list[dict[str, Any]] = field(default_factory=list)
    overflow_entity_ids: set[int] = field(default_factory=set, init=False, repr=False, compare=False)
    equip_bag: dict[int, dict[str, Any]] = field(default_factory=dict)
    equip_entity_ids: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    last_seq: int = 0
    last_ts: float = 0.0
    last_ack_seq: int = 0
    shop_ack_seq: int = 0  # Server's 354 sequence. last_ack_seq is a local event cursor.
    last_ack_action: str = ""
    last_battle_result: dict[str, Any] | None = None
    last_reward_info: dict[str, Any] | None = None
    # A confirmed local pick may still be visible while the client animates into prep.
    reward_prep: tuple[int, int, int, float] | None = None
    match_epoch: int = 0
    ready_cancel: tuple[int, int, int, int] | None = None  # epoch, round, seat, first cancel seq
    ready_cancel_until: float = 0.0
    manual_ready_turn: tuple[int, int, int] | None = None
    submitted_ready_layout: tuple | None = field(default=None, repr=False, compare=False)
    strategy_explicit_in_match: bool = False
    strategy_update_seq: int = 0
    banned_core_seq: int = 0
    banned_add_seq: int = 0
    round_started_mono: float | None = field(default=None, repr=False, compare=False)
    prep_budget: CoopPrepBudget | None = field(default=None, repr=False, compare=False)
    is_spectating: bool = False
    strategy_command_id: str = ""
    strategy_command_choices: tuple[str, ...] = ()
    strategy_command_strategy_id: str = ""
    strategy_command_left: int | None = None
    strategy_command_used: int | None = None
    strategy_command_limit: int | None = None
    strategy_command_cost: int = 0
    strategy_command_cost_known: bool = False
    strategy_command_round: int | None = None
    strategy_command_seat: int | None = None
    strategy_command_seq: int = 0
    strategy_skill_ready: bool | None = None

    def _clear_strategy_command(self) -> None:
        self.strategy_command_id = ""
        self.strategy_command_choices = ()
        self.strategy_command_strategy_id = ""
        self.strategy_command_left = None
        self.strategy_command_used = None
        self.strategy_command_limit = None
        self.strategy_command_cost = 0
        self.strategy_command_cost_known = False
        self.strategy_command_round = None
        self.strategy_command_seat = None
        self.strategy_command_seq = 0
        self.strategy_skill_ready = None

    def _is_draggable_band_gain_command(self) -> bool:
        """模型的 target_uid 动作只表示铃兰。其他手势统一交给实机指令分发。"""
        from .strategy_skills import GAIN, registered_command
        return registered_command(self) == GAIN

    def own_command(self) -> bool:
        return not self.is_coop_mode or (
            type(self.my_seat) is int and 1 <= self.my_seat <= 4
            and self.strategy_command_seat == self.my_seat
        )

    @property
    def is_coop_mode(self) -> bool:
        return bool(self.mode_id and str(self.mode_id).startswith("mode_multi_"))

    @property
    def can_review_full_offer(self) -> bool:
        """只允许确认的满整备区转交现有画面复核，不在抓包侧发出售指令。"""
        if not self.in_promo_pick or set(self.bench_units) != set(range(10)):
            return False
        if self.is_coop_mode:
            return True
        # 单人没有联机倒计时。只在能用本人下一条 306 逐格核对的场景提前复核。
        ids = self.bench_entity_ids
        return bool(
            str(self.mode_id or "").startswith("mode_single_") and self.my_seat is not None
            and self.roster_known and self.is_rest_phase and not self.is_ready
            and not self.is_battle and not self.is_spectating and not self.decision_active
            and self.money is not None and self.level is not None
            and ids.keys() == self.bench_units.keys() and all(ids.values()) and len(set(ids.values())) == 10
            and 1 <= len(self.shop_cards) <= 3
            and all(c.get("kind") == "operator" and c.get("name") and c.get("price") == 0
                    and not c.get("bought") and not c.get("uncertain") for c in self.shop_cards.values())
        )

    @property
    def current_prep(self) -> CoopPrepBudget | None:
        b = self.prep_budget
        if (b is not None and self.is_coop_mode and not self.is_spectating and not self.is_battle
                and not self.decision_active and not self.is_ready and (self.is_rest_phase or self.in_promo_pick)
                and (b.epoch, b.round_num, b.seat) == (self.match_epoch, self.round_num, self.my_seat)):
            return b
        return None

    def _clear_search_inputs(self):
        self.live_effects.clear()
        self.live_bounties.clear()
        self.live_mates.clear()
        self.team_lp = None

    def rest_progress(self):
        """只比较本人可用资源和布局。重连、实体编号变化和 328/354 流水号不算推进。"""
        if (not self.round_num or not self.is_rest_phase or self.is_ready or self.is_battle
                or self.is_spectating or self.decision_active or self.is_question_round
                or self.yielding_after_cancel):
            return None

        def slots(items):
            return tuple((pos, card.get("name"), card.get("kind"), card.get("elite"), card.get("facing"),
                          card.get("price"), card.get("equip_items") or card.get("equips"))
                         for pos, card in sorted(items.items()))

        turn = self.match_epoch, self.round_num, self.my_seat
        state = (turn, self.money, self.level, self.deploy_cap, self.free_refreshes, self.remaining_deploy,
                 self.upgrade_cost, self.frozen, slots(self.board_units), slots(self.bench_units),
                 slots(self.equip_bag), slots(self.shop_cards))
        return turn, hashlib.blake2s(repr(state).encode(), digest_size=10).hexdigest()

    def layout_snapshot(self) -> tuple:
        """Capture positions, directions and actual identities before draining the next batch."""
        return (self.match_epoch, self.round_num, self.my_seat, self.mode_id, self.map_id,
                self.roster_known, self.board_entity_ids.copy(), self.bench_entity_ids.copy(),
                self.summon_board_cells.copy(), deepcopy(self.board_units), deepcopy(self.bench_units))

    def record_ready_submission(self) -> None:
        # Record the click before the ACK poll can consume a cancellation or a new layout.
        self.submitted_ready_layout = self.layout_snapshot() if self.is_coop_mode else None

    @property
    def current_ready_submission(self) -> tuple | None:
        key = self.match_epoch, self.round_num, self.my_seat, self.mode_id, self.map_id
        previous = self.submitted_ready_layout
        return previous if previous and previous[:5] == key else None

    @property
    def can_retry_submitted_ready(self) -> bool:
        return bool(self.current_ready_submission and self.is_rest_phase and self.roster_known
                    and not (self.is_ready or self.is_battle or self.is_spectating or self.decision_active
                             or self.is_question_round or self.in_promo_pick or self.yielding_after_cancel))

    def yield_changed_ready_layout(self) -> bool:
        previous = self.current_ready_submission
        if previous and previous[5] and self.roster_known and previous != self.layout_snapshot():
            self.manual_ready_turn = previous[:3]
            return True
        return False

    def _observe_ready(self, ev: PacketEvent) -> None:
        """Only a new Ready arms another cancel. Repeated 307s do not extend the hold."""
        p = ev.payload or {}
        if (ev.kind != "round_sync" or p.get("source_msg") != 307
                or not self.round_num or not self.my_seat or not self.is_rest_phase
                or self.is_battle or self.is_spectating or self.decision_active
                or p.get("restored_from_cache") or p.get("view_seat") not in (None, self.my_seat)
                or p.get("round_num") != self.round_num or p.get("my_seat") != self.my_seat
                or p.get("seat", self.my_seat) != self.my_seat):
            return
        key = (self.match_epoch, self.round_num, self.my_seat)
        if p.get("is_ready") is True:
            self.ready_cancel = None
        elif p.get("is_ready") is False and (not self.ready_cancel or self.ready_cancel[:3] != key):
            self.ready_cancel = (*key, ev.seq)
            self.ready_cancel_until = time.monotonic() + 3.0
            if self.current_ready_submission:
                self.manual_ready_turn = key

    @property
    def yielding_after_cancel(self) -> bool:
        if not self.is_coop_mode or not self.is_rest_phase or self.is_ready or self.is_battle or self.is_spectating:
            return False
        key = self.match_epoch, self.round_num, self.my_seat
        return self.manual_ready_turn == key or bool(
            self.ready_cancel and self.ready_cancel[:3] == key and time.monotonic() < self.ready_cancel_until)

    def _observe_prep(self, p: dict[str, Any]) -> None:
        # R3/9/11 的六选一同样叫 prep，必须等本人的 code=3 休整帧。
        if (not self.is_coop_mode or self.is_spectating or self.is_battle
                or p.get("source_msg") != 302 or p.get("phase") != "prep" or p.get("code") != 3
                or p.get("is_rest_phase") is not True or p.get("is_decision_phase") is not False
                or not self.round_num or p.get("round_num") != self.round_num
                or not self.my_seat or p.get("my_seat") != self.my_seat):
            return
        b = self.prep_budget
        if b is not None and b.epoch == self.match_epoch and self.round_num <= b.round_num:
            # 同一局中迟到的旧 302、重复帧或改报席位均不能刷新当前额度。
            return
        self.prep_budget = CoopPrepBudget(
            self.round_num, time.monotonic(), self.match_epoch, self.my_seat,
            deadline_id=_safe_int(p.get("prep_deadline_s")), known_start=not p.get("prep_from_sync"),
        )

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
        self.stand_in_map.clear()
        self.stand_in_variants.clear()
        self.local_diy_slots = None
        self.round_num = None
        self.round_started_mono = None
        self.prep_budget = None
        self.ready_cancel = self.manual_ready_turn = self.submitted_ready_layout = None
        self.ready_cancel_until = 0.0
        self.is_rest_phase = False
        self.is_ready = False
        self.is_battle = False
        self.is_question_round = False
        self.in_promo_pick = False
        self.shop_expanded = True
        self.roster_known = False
        self.clear_decision_state()
        self.decision_seq = 0
        self.local_pick_receipt = None
        self.money = None
        self.level = None
        self.hp = None
        self._seat_hp = None
        self.upgrade_cost = None
        self.refresh_cost = None
        self.free_refreshes = 0
        self.shop_free_field = "未知"
        self.frozen = None
        self.remaining_deploy = None
        self.deploy_cap = None
        self.hand_full = False
        self.shop_capacity = None
        self.map_id = ""
        self.boss_id = None
        self.hidden_boss_id = None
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
        self._clear_search_inputs()
        self.enemy_buff_summary.clear()
        self.shop_cards.clear()
        self.board_units.clear()
        self.board_entity_ids.clear()
        self.summon_board_cells.clear()
        self.summon_owner_ids.clear()
        self.bench_units.clear()
        self.bench_entity_ids.clear()
        self.overflow_bench.clear()
        self.overflow_entity_ids.clear()
        self.equip_bag.clear()
        self.equip_entity_ids.clear()
        self.last_ack_seq = 0
        self.shop_ack_seq = 0
        self.last_ack_action = ""
        self.last_battle_result = None
        self.last_reward_info = None
        self.reward_prep = None
        self.team_profiles.clear()
        self.teammates_info_raw.clear()
        self.teammates_summary.clear()
        self.latest_team_hp.clear()
        self.battle_start_team_hp.clear()
        self.battle_start_round = None
        self.coop_assist_active = False
        self.round_survivors.clear()
        self.round_leaks.clear()
        self._clear_strategy_command()

    def _apply_shop_list(self, cards: list[dict[str, Any]], *, replace: bool = True) -> None:
        if replace:
            self.shop_cards.clear()
            # 兼容旧抓包回放。只认完整且全为零价装备的快照，不能拼接增量包。
            if self.is_rest_phase and not self.is_battle and not self.is_ready and is_coupon_offer(cards):
                self.in_promo_pick = True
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
                **(operator_identity(raw) if kind == "operator" and not bought else {}),
                **{key: raw[key] for key in ("chess", "elite") if raw.get(key)},
                **({"uncertain": True} if raw.get("uncertain") else {}),
                "slot": slot,
                "name": "" if bought else nm,
                "kind": kind,
                "bought": bought,
                "price": price_val,
            }

    def _apply_board_list(self, units: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.board_units.clear()
            self.board_entity_ids.clear()
            self.summon_board_cells.clear()
            self.summon_owner_ids.clear()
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
            self.board_entity_ids.pop(cell, None)
            self.summon_owner_ids.pop(cell, None)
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
                uid = u.get("entity_id")
                if type(uid) is int and uid > 0 and u.get("owner_entity_id", uid) == uid:
                    self.summon_owner_ids[cell] = uid
                continue
            self.summon_board_cells.pop(cell, None)
            entity_id = u.get("entity_id")
            if type(entity_id) is int and entity_id > 0:
                self.board_entity_ids[cell] = entity_id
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
            self.board_units[cell] = {
                **operator_identity(u),
                **({"uncertain": True} if u.get("uncertain") else {}),
                "name": nm,
                "elite": bool(u.get("elite", False)),
                "facing": str(u.get("facing") or "right").lower(),
                "equips": [x["name"] for x in eq_items[:2]],
                "equip_items": eq_items[:2],
            }

    def _apply_bench_list(self, slots: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.bench_units.clear()
            self.bench_entity_ids.clear()
            self.overflow_bench.clear()
            self.overflow_entity_ids.clear()
        for idx, b in enumerate(slots):
            if not isinstance(b, dict):
                continue
            slot = _safe_int(b.get("slot", idx))
            if slot is None or not 0 <= slot < 10:
                continue
            nm = str(b.get("name") or "").strip()
            occ = bool(b.get("occupied", bool(nm))) and bool(nm)
            self.bench_entity_ids.pop(slot, None)
            if not occ:
                self.bench_units.pop(slot, None)
                continue
            entity_id = b.get("entity_id")
            if type(entity_id) is int and entity_id > 0:
                self.bench_entity_ids[slot] = entity_id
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
            self.bench_units[slot] = {
                **operator_identity(b),
                **({"owner_entity_id": b["owner_entity_id"]}
                   if b.get("is_summon") and "owner_entity_id" in b else {}),
                **({"uncertain": True} if b.get("uncertain") else {}),
                "slot": slot,
                "name": nm,
                "elite": bool(b.get("elite", False)),
                "equips": [x["name"] for x in eq_items[:2]],
                "equip_items": eq_items[:2],
                "is_summon": bool(b.get("is_summon", False)),
            }

    def _apply_overflow_bench_list(self, rows: list[dict[str, Any]]) -> None:
        self.overflow_bench.clear()
        self.overflow_entity_ids.clear()
        for row in rows:
            if not isinstance(row, dict):
                continue
            entity_id, y = row.get("entity_id"), row.get("y")
            if (type(entity_id) is int and entity_id > 0 and type(y) is int and -16 <= y <= -10
                    and entity_id not in self.overflow_entity_ids
                    and entity_id not in self.bench_entity_ids.values()
                    and entity_id not in self.board_entity_ids.values()):
                self.overflow_bench.append(dict(row))
                self.overflow_entity_ids.add(entity_id)

    def _apply_equip_list(self, slots: list[dict[str, Any]], *, incremental: bool = False) -> None:
        if not incremental:
            self.equip_bag.clear()
            self.equip_entity_ids.clear()
        for idx, e in enumerate(slots):
            if not isinstance(e, dict):
                continue
            slot = _safe_int(e.get("slot", idx))
            if slot is None or not 0 <= slot < 5:
                continue
            nm = str(e.get("name") or "").strip()
            occ = bool(e.get("occupied", bool(nm))) and bool(nm)
            self.equip_entity_ids.pop(slot, None)
            if not occ:
                self.equip_bag.pop(slot, None)
                continue
            entity_id = e.get("entity_id")
            if type(entity_id) is int and entity_id > 0:
                self.equip_entity_ids[slot] = entity_id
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
            if self.my_seat != seat_v and self.my_seat is not None:
                self._clear_strategy_command()
                self.stand_in_map.clear()
                self.stand_in_variants.clear()
                self.local_diy_slots = None
                self._seat_hp = None
                self._clear_search_inputs()
            self.my_seat = seat_v
        if "local_diy_slots" in p and not self.is_spectating:
            local = LocalDiySlots.from_packet(p, self.match_epoch, self.my_seat)
            # A partial update cannot erase or contradict confirmed slots in this match.
            if local and (self.local_diy_slots is None
                          or set(self.local_diy_slots.entries) <= set(local.entries)):
                self.local_diy_slots = local
        aliases = p.get("stand_in_map")
        if (isinstance(aliases, dict) and not p.get("is_spectating")
                and p.get("seat", self.my_seat) == self.my_seat):
            self.stand_in_map = {k: v for k, v in aliases.items()
                                 if isinstance(k, str) and k and isinstance(v, str) and v}
            variants = p.get("stand_in_variants")
            self.stand_in_variants = {}
            if isinstance(variants, dict):
                for display, names in variants.items():
                    if (isinstance(display, str) and display and isinstance(names, (tuple, list))
                            and len(names) > 1 and all(isinstance(n, str) for n in names)):
                        self.stand_in_variants[display] = tuple(names)
                        self.stand_in_map.pop(display, None)
        for field_name in ("round_num", "round"):
            if field_name in p and p[field_name] is not None:
                rv = _safe_int(p[field_name])
                if rv is not None:
                    clamped_r = max(1, min(15, rv))
                    if allow_round_regress or self.round_num is None or clamped_r >= self.round_num:
                        if clamped_r != self.round_num:
                            self.round_started_mono = time.monotonic()
                            if self.round_num is not None and clamped_r > self.round_num:
                                self._clear_strategy_command()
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
        # A 310 status often follows a complete 306 in the same poll. It may
        # corroborate that observation but cannot establish HP by itself.
        same_status = (p.get("source_msg") == 310 and not p.get("error")
                       and p.get("my_seat") == self.my_seat == p.get("seat", self.my_seat)
                       and self._seat_hp == (self.match_epoch, p.get("round_num"), self.my_seat, p.get("hp")))
        if ("hp" in p and not same_status) or p.get("is_spectating"):
            self._seat_hp = None
        if hv is not None:
            self.hp = max(0, hv)
            # Only a local, explicitly dated rest frame can disambiguate the boss HUD.
            if (self.round_num in (14, 15) and self.is_coop_mode and p.get("round_num") == self.round_num
                    and p.get("source_msg") in (302, 306, 354) and p.get("is_rest_phase") is True
                    and not (p.get("error") or p.get("is_battle") or p.get("is_spectating") or p.get("is_ready"))
                    and type(p.get("my_seat")) is int and 1 <= p["my_seat"] <= 4
                    and p.get("seat", self.my_seat if p["source_msg"] == 302 else None) == self.my_seat
                    and type(p["hp"]) is int and hv > 0):
                self._seat_hp = (self.match_epoch, self.round_num, self.my_seat, hv)
        uv = _safe_int(p.get("upgrade_cost"))
        if uv is not None:
            self.upgrade_cost = max(0, uv)
        rfv = _safe_int(p.get("refresh_cost"))
        if rfv is not None:
            self.refresh_cost = max(0, rfv)
        frv = _safe_int(p.get("free_refreshes"))
        if isinstance(p.get("shop_cards"), list):
            value = p.get("free_refreshes")
            self.shop_free_field = ("缓存" if p.get("restored_from_cache") else
                                    "缺失" if "free_refreshes" not in p else
                                    str(value) if type(value) is int and value >= 0 else "无效")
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
        if "boss_id" in p and p["boss_id"]:
            self.boss_id = str(p["boss_id"]).strip() or None
        if "hidden_boss_id" in p and p["hidden_boss_id"]:
            self.hidden_boss_id = str(p["hidden_boss_id"]).strip() or None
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
        if isinstance(p.get("players"), list):
            for row in p["players"]:
                if not isinstance(row, dict):
                    continue
                s_id = _safe_int(row.get("seat"))
                if s_id is None or not 1 <= s_id <= 4:
                    continue
                prof = self.team_profiles.setdefault(s_id, {})
                prof["seat"] = s_id
                if row.get("nick"):
                    prof["nick"] = str(row["nick"]).strip()
                if row.get("initial_band_id"):
                    prof["initial_band_id"] = str(row["initial_band_id"]).strip()
                if row.get("uid"):
                    prof["uid"] = str(row["uid"]).strip()
        if isinstance(p.get("team_states"), list):
            for row in p["team_states"]:
                if not isinstance(row, dict):
                    continue
                s_id = _safe_int(row.get("seat"))
                s_hp = _safe_int(row.get("hp"))
                s_lv = _safe_int(row.get("level"))
                if s_id is not None and 1 <= s_id <= 4:
                    if s_hp is not None and s_hp >= 0:
                        self.latest_team_hp[s_id] = s_hp
                        self.team_profiles.setdefault(s_id, {"seat": s_id})["hp"] = s_hp
                    if s_lv is not None and 1 <= s_lv <= 6:
                        self.team_profiles.setdefault(s_id, {"seat": s_id})["level"] = s_lv
        if p.get("round_num", p.get("round", self.round_num)) == self.round_num:
            if isinstance(p.get("mates"), list):
                self.team_lp = None
            for key, attr in (("effects", "live_effects"), ("bounties", "live_bounties"), ("mates", "live_mates")):
                if isinstance(p.get(key), list):
                    setattr(self, attr, deepcopy(p[key]))
            if isinstance(p.get("teammates_info"), list):
                self.teammates_info_raw = deepcopy(p["teammates_info"])
                for row in self.teammates_info_raw:
                    if not isinstance(row, dict):
                        continue
                    s_id = _safe_int(row.get("seat"))
                    s_hp = _safe_int(row.get("hp"))
                    if s_id is not None and s_hp is not None and s_hp >= 0:
                        self.latest_team_hp[s_id] = s_hp
                from .coop_teammates import analyze_teammates

                self.teammates_summary = analyze_teammates(
                    self.teammates_info_raw,
                    self.team_profiles,
                    my_seat=self.my_seat,
                    banned_core=self.banned_core,
                )
            elif isinstance(p.get("mates"), list) and any(isinstance(m, dict) for m in p["mates"]):
                from .coop_teammates import analyze_teammates

                self.teammates_summary = analyze_teammates(
                    p["mates"],
                    self.team_profiles,
                    my_seat=self.my_seat,
                    banned_core=self.banned_core,
                )
            if type(p.get("team_lp")) is int and p["team_lp"] >= 0:
                self.team_lp = p["team_lp"]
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
        raw_cmd = p.get("command")
        own = (not self.is_coop_mode or (
            self.my_seat is not None and seat_v == self.my_seat
            and p.get("seat", seat_v) == self.my_seat and not p.get("is_spectating")
        ))
        if isinstance(raw_cmd, dict) and own:
            is_stale_cmd_round = (
                self.strategy_command_round is not None
                and self.round_num is not None
                and self.round_num < self.strategy_command_round
            )
            cmd_limit = _safe_int(raw_cmd.get("limit"))
            # DEFAULT 和 COOLDOWN 的表值不代表充能，保留指令身份并交给画面查就绪。
            from .strategy_skills import BY_COMMAND
            cmd_id = str(raw_cmd.get("id") or "").strip()
            spec = BY_COMMAND.get(cmd_id)
            hud_only = bool(spec and spec.availability in ("DEFAULT", "COOLDOWN")
                            and (not cmd_limit or (spec.availability == "COOLDOWN" and cmd_limit == spec.count)))
            if not is_stale_cmd_round and (hud_only or (cmd_limit is not None and cmd_limit > 0)
                                            or cmd_id or raw_cmd.get("choices")):
                cmd_used = _safe_int(raw_cmd.get("used"))
                cmd_left = _safe_int(raw_cmd.get("left"))
                if cmd_limit is None or cmd_limit <= 0 or hud_only:
                    cmd_limit = cmd_left = cmd_used = None
                elif cmd_left is None and cmd_used is not None:
                    cmd_left = max(0, cmd_limit - cmd_used)
                cmd_cost = _safe_int(raw_cmd.get("cost"))
                cost_val = max(0, cmd_cost) if cmd_cost is not None else 0
                self.strategy_command_id = cmd_id
                self.strategy_command_choices = tuple(raw_cmd.get("choices") or ())
                self.strategy_command_strategy_id = str(raw_cmd.get("strategy_id") or "").strip()
                self.strategy_command_limit = cmd_limit
                self.strategy_command_used = max(0, cmd_used) if cmd_used is not None else None
                self.strategy_command_left = (cmd_left if cmd_limit and cmd_left is not None
                                              and 0 <= cmd_left <= cmd_limit else None)
                self.strategy_command_cost = cost_val
                self.strategy_command_cost_known = cmd_cost is not None and cmd_cost >= 0
                self.strategy_command_round = self.round_num
                self.strategy_command_seat = self.my_seat
                self.strategy_command_seq = self.last_seq
                self.strategy_skill_ready = bool(
                    self._is_draggable_band_gain_command()
                    and self.strategy_command_left is not None and self.strategy_command_left > 0
                    and (self.money is None or self.money >= cost_val)
                )
        elif (
            "money" in p
            and self.strategy_command_limit
            and self.strategy_command_left is not None
            and self.strategy_command_round == self.round_num
        ):
            self.strategy_skill_ready = bool(
                self._is_draggable_band_gain_command()
                and self.strategy_command_left > 0
                and (self.money is None or self.money >= self.strategy_command_cost)
            )

    def _own_rest_after_spectating(self, p: dict) -> bool:
        seat = self.my_seat
        return (
            p.get("source_msg") == 306 and type(seat) is int and 1 <= seat <= 4
            and all(type(p.get(k)) is int and p[k] == seat for k in ("seat", "my_seat"))
            and p.get("view_seat") in (None, seat) and p.get("mode_id", self.mode_id) == self.mode_id
            and type(self.hp) is int and self.hp > 0 and type(p.get("hp")) is int and 0 < p["hp"] <= 120
            and type(p.get("round_num")) is int and (self.round_num or 1) <= p["round_num"] <= 15
            and all(p.get(k) is True for k in ("inventory_observed", "roster_known", "is_rest_phase"))
            and all(isinstance(p.get(k), list) for k in ("units", "bench", "equip_bag", "shop_cards"))
            and type(p.get("money")) is int and p["money"] >= 0
            and type(p.get("level")) is int and 1 <= p["level"] <= 6
            and p.get("ok") is not False and p.get("success") is not False
            and not any(p.get(k) for k in ("incremental", "restored_from_cache", "unknown_ids", "error",
                                           "is_spectating", "is_ready", "is_battle", "is_decision_phase",
                                           "is_question_round", "in_promo_pick"))
        )

    def apply_event(self, ev: PacketEvent, *, briefing_core: set[str] | None = None) -> None:
        p = ev.payload or {}
        if self.is_spectating and p.get("source_msg") in (302, 306) and ev.seq <= self.last_seq:
            return
        if ev.kind == "round_sync" and p.get("source_msg") == 307 and (
                ev.seq <= self.last_seq
                or p.get("restored_from_cache") or p.get("view_seat") not in (None, self.my_seat)
                or (self.round_num and p.get("round_num", self.round_num) != self.round_num)
                or (self.my_seat and any(p.get(k, self.my_seat) != self.my_seat for k in ("my_seat", "seat")))):
            self.last_seq = max(self.last_seq, int(ev.seq))
            return
        self.last_seq = max(self.last_seq, int(ev.seq))
        self.last_ts = float(ev.ts)
        kind = str(ev.kind or "").strip()
        if (kind == "ban_sync" and "ban_sets" in p
                and (p.get("source_msg") == 802 or p.get("source") == "prematch")):
            p = resolve_room_bans(p, briefing_core=briefing_core)
        prev_round = self.round_num
        prev_seat = self.my_seat

        incoming_round = _safe_int(p.get("round_num", p.get("round")))
        clamped_incoming = max(1, min(15, incoming_round)) if incoming_round is not None else None
        is_new_match = (
            (p.get("source_msg") == 300)
            or (
                kind == "ban_sync"
                and (p.get("source_msg") == 802 or p.get("source") == "prematch")
                and prev_round is not None
                and prev_round >= 2
            )
            or (
                kind == "round_sync"
                and not (self.is_spectating and p.get("source_msg") == 306)
                and prev_round is not None
                and prev_round >= 2
                and incoming_round == 1
            )
        )
        if is_new_match:
            prior = self.prep_budget
            resume_manual = (
                self.is_coop_mode and not self.is_spectating and not p.get("restored_from_cache")
                and self.manual_ready_turn == (self.match_epoch, prev_round, prev_seat)
                and prior is not None and prior.epoch == self.match_epoch and prior.round_num == prev_round
                and p.get("mode_id") == self.mode_id and p.get("map_id") == self.map_id)
            self.reset_for_new_match()
            prev_round = None
            # 重连 300 仍重置动作与回执。只为原席原轮同一截止标记继承计时、次数与手动保护。
            if (prior is not None and p.get("source_msg") == 300 and prior.deadline_id
                    and p.get("resume_prep_deadline_s") == prior.deadline_id
                    and p.get("resume_prep_round") == prior.round_num
                    and p.get("my_seat") == prior.seat == prev_seat):
                self.prep_budget = replace(prior, epoch=self.match_epoch)
                if resume_manual:
                    self.manual_ready_turn = self.match_epoch, prior.round_num, prior.seat

        if kind == "round_sync" and p.get("is_spectating") is True:
            if self.is_spectating and (self.hp == 0 or (prev_round and incoming_round and incoming_round < prev_round)):
                return
            self.is_spectating = True
            self._apply_scalars(p)
            self.is_rest_phase = self.is_ready = self.is_battle = False
            self.in_promo_pick = self.is_question_round = self.roster_known = False
            self.clear_decision_state()
            return
        if self.is_spectating:
            # 迟到的交易回执或队友的局部同步不能恢复控制权。
            own_phase = (kind in ("round_sync", "battle_start", "battle_result")
                         and p.get("source_msg") == 302 and self.my_seat and p.get("my_seat") == self.my_seat
                         and p.get("view_seat") in (None, self.my_seat) and p.get("seat", self.my_seat) == self.my_seat
                         and not (prev_round and incoming_round and incoming_round < prev_round)
                         and self.hp != 0 and _safe_int(p.get("hp")) != 0 and not p.get("restored_from_cache"))
            if not own_phase and not (kind == "round_sync" and self._own_rest_after_spectating(p)):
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
            self._clear_search_inputs()
            self.enemy_buff_summary.clear()
            if clamped_incoming > prev_round:
                self._clear_strategy_command()

        # 310 is often only a teammate's change. Absence of our state in
        # that delta cannot cancel a confirmed 307 for the same seat and turn.
        keep_local_ready = (
            self.is_ready and kind == "round_sync" and p.get("source_msg") == 310
            and self.is_rest_phase and not self.is_battle and prev_round is not None
            and incoming_round == prev_round and self.my_seat is not None
            and _safe_int(p.get("my_seat")) == self.my_seat
            and "player_state" not in p and bool(p.get("team_states"))
        )
        # 寻呼模块只给同盟约的可用干员，可能凑不齐三张。单看 0 金并不能
        # 区分免费招募和普通商店的折扣，需要在覆盖背包前核对道具消耗。
        short_offer = False
        cards, bag = p.get("shop_cards"), p.get("equip_bag")
        if (kind == "round_sync" and p.get("source_msg") == 306 and prev_round is not None
                and incoming_round == prev_round and not p.get("incremental")
                and isinstance(cards, list) and 1 <= len(cards) <= 2
                and isinstance(bag, list) and all(isinstance(e, dict) for e in bag)
                and all(isinstance(c, dict) and c.get("kind") == "operator"
                        and c.get("price") == 0 and c.get("name") and not c.get("bought")
                        and not c.get("uncertain") and not c.get("locked")
                        for c in cards)):
            names = {_safe_int(c.get("slot")): c["name"] for c in cards}
            if set(names) == set(range(SHOP_SLOTS - len(cards), SHOP_SLOTS)):
                before = sum(e.get("name") == "寻呼模块" for e in self.equip_bag.values())
                after = sum(e.get("name") == "寻呼模块" and e.get("occupied", True) is not False
                            for e in bag)
                short_offer = before > after or (
                    self.in_promo_pick and names == {i: c["name"] for i, c in self.shop_cards.items()}
                )
        self._apply_scalars(p, allow_round_regress=(kind != "battle_result"))

        if kind == "round_sync":
            self._observe_prep(p)
            self._observe_ready(ev)
            dec_phase = _safe_bool(p.get("is_decision_phase"))
            if "is_rest_phase" not in p:
                self.is_rest_phase = False if dec_phase is True else True
            if "is_battle" not in p:
                self.is_battle = False
            if "is_ready" not in p:
                self.is_ready = bool(
                    keep_local_ready and self.is_rest_phase and not self.is_battle
                    and dec_phase is not True and not self.is_question_round
                )
            if dec_phase is True:
                self.reward_prep = None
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
                    # Take the server's local choice before clearing the option list. A
                    # teammate's pick, a submit request or a 310 delta alone is not proof.
                    opt = self.last_decision_my_pick_opt
                    if (p.get("source_msg") == 302 and p.get("phase") == "prep"
                            and p.get("is_rest_phase") is True and self.is_coop_mode
                            and prev_round is not None and prev_round == self.round_num == incoming_round
                            and prev_seat is not None and prev_seat == self.my_seat == p.get("my_seat")
                            and self.decision_event_id and opt is not None and 0 <= opt < len(self.decision_options)
                            and self.decision_picked.get(opt) == self.my_seat):
                        self.reward_prep = (self.match_epoch, prev_round, prev_seat, time.monotonic())
                    self.clear_decision_state()
                    self.decision_seq += 1
            # 仅切入新回合时默认商店自动展开；同回合内 s2c:306（如收起商店穿拟态物质触发三选一）不得覆写当前收起态
            if "shop_expanded" not in p and prev_round != self.round_num:
                self.shop_expanded = True
            if isinstance(p.get("shop_cards"), list):
                self._apply_shop_list(p["shop_cards"], replace=True)
                if short_offer and self.is_rest_phase and not self.is_battle and not self.is_ready:
                    self.in_promo_pick = True
            if isinstance(p.get("units"), list):
                self._apply_board_list(p["units"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("bench"), list):
                self._apply_bench_list(p["bench"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("overflow_bench"), list) and not bool(p.get("incremental", False)):
                self._apply_overflow_bench_list(p["overflow_bench"])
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
                    if (p.get("source_msg") == 332 and self.my_seat == seat_v and self.round_num
                            and self.decision_event_id and 0 <= opt_v < len(self.decision_options)):
                        self.local_pick_receipt = (
                            self.match_epoch, self.round_num, seat_v, self.decision_event_id,
                            tuple(self.decision_options), self.decision_seq + 1, opt_v,
                        )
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
            if isinstance(p.get("overflow_bench"), list) and not bool(p.get("incremental", False)):
                self._apply_overflow_bench_list(p["overflow_bench"])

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
            # A skipped promotion is no longer selectable after the timer expires.
            self.in_promo_pick = False
            self.is_ready = True
            self.coop_assist_active = str(p.get("phase") or "").strip().lower() == "assist"
            b_rd = _safe_int(p.get("round_num", p.get("round"))) or self.round_num
            if b_rd is not None and self.battle_start_round != b_rd:
                self.battle_start_round = b_rd
                snap_hp = dict(self.latest_team_hp)
                if self.my_seat is not None and self.hp is not None:
                    snap_hp[self.my_seat] = int(self.hp)
                self.battle_start_team_hp = snap_hp
            if self.decision_active or self.decision_options:
                self.clear_decision_state()
                self.decision_seq += 1

        elif kind == "battle_result":
            self.is_battle = False
            self.is_ready = False
            self.in_promo_pick = False
            self.is_rest_phase = False
            self.coop_assist_active = False
            self.last_battle_result = dict(p)
            res_rd = _safe_int(p.get("round_num", p.get("round"))) or self.round_num
            if res_rd is not None:
                surv = _safe_int(p.get("survivors"))
                lks = _safe_int(p.get("leaks"))
                if surv is not None:
                    self.round_survivors[res_rd] = max(0, surv)
                if lks is not None:
                    self.round_leaks[res_rd] = max(0, lks)

        elif kind == "action_ack":
            self.last_ack_seq = int(ev.seq)
            if (p.get("source_msg") == 354 and type(p.get("ack_seq")) is int
                    and p.get("seat") == p.get("my_seat") == self.my_seat and self.my_seat is not None):
                self.shop_ack_seq = max(self.shop_ack_seq, p["ack_seq"])
            self.last_ack_action = str(p.get("action") or p.get("acked_action") or p.get("kind") or "")
            if isinstance(p.get("shop_cards"), list):
                self._apply_shop_list(p["shop_cards"], replace=bool(p.get("replace_shop", False)))
            if isinstance(p.get("units"), list):
                self._apply_board_list(p["units"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("bench"), list):
                self._apply_bench_list(p["bench"], incremental=bool(p.get("incremental", False)))
            if isinstance(p.get("overflow_bench"), list) and not bool(p.get("incremental", False)):
                self._apply_overflow_bench_list(p["overflow_bench"])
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

    def coop_round_outcome(self, round_num: int | None = None) -> dict[str, Any]:
        """汇总联机当波队友血量变化与本机漏怪兜底状态，供自动表情精准触发。"""
        rd = round_num if round_num is not None else self.round_num
        if not self.is_coop_mode or rd is None or self.my_seat is None:
            return {
                "has_teammates": False,
                "mate_dropped": False,
                "mate_held": False,
                "self_leaked": False,
                "self_hp_dropped": False,
                "self_leak_saved": False,
                "battle_settled": False,
                "assist_active": False,
            }
        start_map = self.battle_start_team_hp if self.battle_start_round == rd else {}
        mate_seats = [
            s for s, hp0 in start_map.items()
            if s != self.my_seat and hp0 > 0 and s in self.latest_team_hp
        ]
        has_mates = bool(mate_seats)
        mate_dropped = any(self.latest_team_hp[s] < start_map[s] for s in mate_seats)
        assist_active = bool(self.coop_assist_active and self.is_battle and self.battle_start_round == rd)
        battle_settled = bool(
            not assist_active
            and (
                (rd in self.round_survivors)
                or (
                    isinstance(self.last_battle_result, dict)
                    and _safe_int(self.last_battle_result.get("round_num", self.last_battle_result.get("round"))) == rd
                )
            )
        )
        mate_held = bool(has_mates and not mate_dropped and battle_settled)
        self_start = start_map.get(self.my_seat)
        self_cur = self.latest_team_hp.get(self.my_seat, self.hp)
        self_hp_dropped = bool(
            self_start is not None and self_cur is not None and int(self_cur) < int(self_start)
        )
        self_leaked = bool(
            int(self.round_survivors.get(rd, 0) or 0) > 0
            or int(self.round_leaks.get(rd, 0) or 0) > 0
        )
        self_leak_saved = bool(
            self_leaked and not self_hp_dropped and has_mates and not mate_dropped and not assist_active
        )
        return {
            "has_teammates": has_mates,
            "mate_dropped": mate_dropped,
            "mate_held": mate_held,
            "self_leaked": self_leaked,
            "self_hp_dropped": self_hp_dropped,
            "self_leak_saved": self_leak_saved,
            "battle_settled": battle_settled,
            "assist_active": assist_active,
        }

    def to_live_screen_state(self, geo: Any = None, *, ui_scale: float | None = None) -> LiveScreenState:
        from .strategy_skills import describe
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
            uncertain = bool(rec.get("uncertain"))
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
                confidence=0.0 if uncertain else 1.0,
                norm_rect=norm_r,
                uncertain=uncertain,
                inspect_status="none" if bought or uncertain else "confirmed",
                **operator_identity(rec),
            )
            shop_cards[s] = card
            shop_visuals[s] = {
                **operator_identity(rec),
                "slot": s,
                "name": card.name,
                "kind": card.kind,
                "confidence": card.confidence,
                "uncertain": card.uncertain,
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
            hand_full=bool(self.hand_full or len(self.bench_units) >= 10 or bool(self.overflow_entity_ids)),
            upgrade_pending=False,
            upgrade_button_center=upg_center,
            shop_cards=shop_cards,
            uncertain_shop_slots=[slot for slot, card in shop_cards.items() if card.uncertain],
            sold_shop_slots=sold_slots,
            raw_banner=f"回合 {self.round_num}/15" if self.round_num else "",
            raw_ready="已就绪" if self.is_ready else "准备就绪",
            hp=self.hp,
            covenant_layers=dict(self.covenant_layers),
            stand_in_map=dict(self.stand_in_map),
            stand_in_variants=dict(self.stand_in_variants),
            local_diy_slots=(self.local_diy_slots if self.local_diy_slots and not self.is_spectating
                             and self.local_diy_slots.epoch == self.match_epoch
                             and self.local_diy_slots.seat == self.my_seat else None),
            is_question_round=bool(self.is_question_round),
            theme=self.theme,
            shop_slot_visuals=shop_visuals,
            wave_enemy_key=self.wave_enemy_key,
            wave_enemies=list(self.wave_enemies),
            refresh_button_center=refresh_center,
            freeze_button_center=freeze_center,
            shop_capacity=self.shop_capacity,
            strategy_skill_ready=self.strategy_skill_ready,
            strategy_skill_state=describe(self, self.round_num) if self.own_command() else None,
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


@dataclass(frozen=True)
class _ProjectedBench:
    """ONNX 和 MCP 共用压缩后的下标。仅在这次投影仍有效时还原物理槽位。"""
    screen: LiveScreenState
    turn: tuple[int, int | None, int | None]
    rows: tuple[tuple[int, int | None, dict], ...]
    model_units: tuple[Any, ...]

    @staticmethod
    def visible(state: PacketMatchState, env):
        return tuple((slot, state.bench_entity_ids.get(slot), unit)
                     for slot, unit in sorted(state.bench_units.items())
                     if not unit.get("is_summon") and env.catalog.operators.get(unit.get("name")) is not None)

    def sale_slot(self, index: int, state: PacketMatchState, brain, screen=None) -> int | None:
        env = getattr(brain, "env", None)
        if (env is None or (screen is not None and screen is not self.screen)
                or self.turn != (state.match_epoch, state.round_num, state.my_seat)
                or state.is_battle or state.is_ready or state.is_spectating or state.decision_active
                or not (state.is_rest_phase or state.in_promo_pick)
                or state.money is None or (state.is_coop_mode and state.my_seat is None)
                or "bench" in (getattr(brain, "_override_locked_fields", ()) or ())
                or not 0 <= index < len(self.rows)
                or len(env.bench) != len(self.model_units)
                or any(now is not old for now, old in zip(env.bench, self.model_units))
                or self.visible(state, env) != self.rows):
            return None
        slot, uid, unit = self.rows[index]
        if uid is None or sale_entity(state, slot=slot, name=unit["name"]) != uid:
            return None
        return slot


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
        self._source_gap: tuple[int, int | None, int | None, str | None] | None = None
        self.last_prediction: Any = None
        self.last_advice: Any = None
        self._advice_worker: ParallelAdvice | None = None
        self.last_live_state: LiveScreenState | None = None
        self._calibration_ledger = BattleCalibrationLedger.from_env()
        self._announced_status: set[str] = set()
        self._roster_epoch = self.state.match_epoch
        self._last_roster_resyncs = 0
        self._synced_mode_key: tuple[int, int, str] | None = None
        self._saved_coop_sample_keys: set[tuple[int, int | None, str]] = set()
        self._coop_reward_submitted: tuple[Any, ...] | None = None
        self._coop_locate_miss: tuple[tuple[int, int | None, str, int], float, bool] | None = None
        self._settled_round: int | None = None
        self._projected_bench: _ProjectedBench | None = None
        self._held_shop_actions: dict[int, tuple[int, int | None]] = {}
        self._sale_hold: tuple[int, int | None] | None = None
        self._missed_roll: tuple | None = None
        self._ready_recheck_turn: tuple | None = None
        self._boss_animation: tuple[int, int, str, float] | None = None
        self._coop_shop_at: tuple[int, int, int, str, float] | None = None
        self._solo_roll: tuple[int, int | None, int | None, float] | None = None
        self._solo_worn_at: tuple[int, int | None, int, float] | None = None
        self._held_equip_slots: dict[int, tuple[int, int | None]] = {}
        self._closed_equip_slots: dict[int, tuple[int, int | None]] = {}
        self._receipt_finish: _ReceiptFinish | None = None
        self._viewport_synced_round: int | None = None
        self._shadow = None
        self._shadow_context_factory = None
        self._shadow_sync_seq = 0
        self._shadow_transition = False
        self._shadow_status = None
        self._receipt_context: Any = None
        self._verified_move: _VerifiedMove | None = None
        self._unconfirmed_deploy: PendingReceipt | None = None
        self._unconfirmed_equip: PendingReceipt | None = None
        self._receipt_wait: ReceiptWait | None = None
        self._offer_sale_turn = None
        self._manual_offer: muelsyse.ManualOffer | None = None
        self._queued_reward: muelsyse.ManualOffer | None = None
        self._offer_vacancy: tuple[PendingReceipt, int, int] | None = None
        self._sale_for_offer: PendingReceipt | None = None
        self._pending_move: PendingReceipt | None = None
        self._pending_move_choice = None
        self._layout_probe_turn: tuple[int, int, int] | None = None
        self._shop_input_blocked = False
        self._last_confirmed_step: tuple[int, int, int, int] | None = None
        self._last_confirmed_inventory: PacketEvent | None = None
        self._disputed_shop_inventory: PacketEvent | None = None
        self._inventory_trail = InventoryTrail()
        self._classic_drawer_turn: tuple[int, int, int | None] | None = None
        self._drawer_covered = False
        self._last_probe_cancel_btn: tuple[int, int] | None = None
        self._win32_bench_frame: tuple[float, Any] | None = None
        self._detected_ui_scale: tuple[int, float] | None = None
        self._shop_probe_frame = None
        self._shop_calibration_turn = None
        self._boss_refresh_guard: tuple[int, int | None, int | None, float, Any] | None = None
        # AlphaArk 终局站位每回合对每个已尝试过的棋盘只规划一次，防止外层暂停/等待循环
        # 在几套近优站位之间无限换位。
        self._alphaark_layout_seen: set[tuple[Any, ...]] = set()
        self._alphaark_layout_turn: tuple[int, int] | None = None
        self._summon_deploy_turn: tuple[int, int | None, int | None] | None = None
        self._summon_deployed_count: int = 0
        self._summon_failed_slots: set[int] = set()
        self._pre_ready_shop_turn: tuple[int, int | None, int | None] | None = None
        self._pre_ready_shop_checks: int = 0
        self._pre_ready_shop_sig: tuple[Any, ...] | None = None
        self._coop_beacon_turn: tuple[int, int | None, int | None] | None = None
        self._coop_beacon_gifts_sent: int = 0
        self._last_coop_beacon_note: str = ""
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

    def _confirmed_briefing_core(self) -> set[str] | None:
        """Use the current confirmed 1/3 selection, never a model preference or last round."""
        owner = self.owner
        router = getattr(owner, "_model_router", None)
        if (getattr(owner, "_last_turn_round", 0) or not getattr(owner, "_ban_hit_once", False)
                or not getattr(router, "briefing_resolved", False)):
            return None
        return set(getattr(owner, "match_banned_core", ()) or ())

    def _consume_events(self, events: list[PacketEvent]) -> int:
        previous_seq = self.state.last_seq
        for ev in events:
            prior_seq = self.state.last_seq
            prev_epoch = self.state.match_epoch
            prev_battle = self.state.is_battle
            data = ev.payload or {}
            if self._shadow is not None:
                s = self.state
                sync = shadow_sync(ev, s)
                transition = (data.get("source_msg") == 300 or ev.kind in ("battle_start", "battle_result", "match_start")
                              or data.get("round_num", s.round_num) != s.round_num
                              or data.get("my_seat", s.my_seat) != s.my_seat or data.get("is_ready")
                              or data.get("is_battle") or data.get("is_spectating") or data.get("is_decision_phase"))
                if ev.seq <= prior_seq or data.get("restored_from_cache"):
                    continue
                if (data.get("seat") not in (None, s.my_seat) and data.get("my_seat", s.my_seat) == s.my_seat
                        and ev.kind not in ("battle_start", "battle_result", "match_start")):
                    s.last_seq = ev.seq
                    continue
                if sync or transition:
                    self._end_shadow()
                    self._shadow_sync_seq = ev.seq
                    self._shadow_transition = bool(transition)
                    if sync and not transition:
                        self.trace.shadow_resumes += 1
                        self._emit_status("[影子连打] 已收到本人新回执，恢复抓包权威同步", self._shadow_status)
                elif (data.get("source_msg") in (306, 327, 328, 354) or ev.kind == "action_ack"
                      or any(k in data for k in ("bench", "units", "shop_cards", "money", "equip_bag"))):
                    s.last_seq = ev.seq
                    continue
            # Keep previews available to passive listeners. A live action or a pending
            # handoff must never publish the client request as an authoritative board.
            waiting = self._receipt_wait
            live_wait = (self._receipt_context is not None or self._pending_move is not None
                         or waiting is not None or self._finishing_receipt())
            if (waiting is not None and not waiting.expired(self.state)
                    and (ev.seq <= self.state.last_seq or waiting.ignores(ev))):
                self.state.last_seq = max(self.state.last_seq, ev.seq)
                continue
            preview = data.get("source_msg") == 327
            invalid_layout = (data.get("source_msg") == 328 and (
                data.get("layout_observed") is False or data.get("error")
                or data.get("ok") is False or data.get("success") is False
                or (self.state.my_seat is not None and any(
                    data.get(k, self.state.my_seat) != self.state.my_seat for k in ("seat", "my_seat")))
            ))
            if live_wait and (preview or invalid_layout):
                self.state.last_seq = max(self.state.last_seq, ev.seq)
            elif ev.kind == "ban_sync" and "ban_sets" in data:
                self.state.apply_event(ev, briefing_core=self._confirmed_briefing_core())
            else:
                self.state.apply_event(ev)
            offer = self._manual_offer or self._queued_reward
            if offer is not None and (ev.seq <= prior_seq or not offer.allowed(self._read_manual_control_safe())
                                      or not offer.observe(ev, self.state)):
                self._manual_offer = self._queued_reward = None
            trail = self._inventory_trail
            repeats_inventory = trail.observe(ev, self.state, prior_seq, skipped_preview=live_wait and preview)
            if full_snapshot(ev):
                cards = self.state.shop_cards.values()
                disputed = not self.state.in_promo_pick and sum(c.get("kind") == "equipment" for c in cards) > 1
                self._disputed_shop_inventory = ev if disputed else None
            if waiting is not None:
                was_confirmed = waiting.confirmed
                waiting.observe(ev, self.state, getattr(self.owner, "vision", None),
                                repeats_inventory=repeats_inventory)
                if not was_confirmed and waiting.confirmed and waiting.receipt is not None:
                    self._record_coop_shop(waiting.receipt)
                if repeats_inventory and data.get("source_msg") in (319, 328) and not waiting.resynced:
                    waiting.accept_superseded_drag(trail.snapshot, self.state, trail=trail)
            # 同一批可能包含开战、战报和多份血量同步。逐条处理才能保留中间状态。
            ledger = getattr(self, "_calibration_ledger", None)
            if ledger is not None:
                try:
                    if self.state.match_epoch != prev_epoch:
                        ledger.discard()
                    if self.state.is_battle and (not prev_battle or ev.kind == "battle_start"):
                        # The co-op assist phase follows our own result in the same
                        # round. Our HP may only arrive in the next prep snapshot.
                        assist = ev.kind == "battle_start" and (ev.payload or {}).get("phase") == "assist"
                        self._settle_battle_calibration(final=not assist)
                        if not assist and self.state.round_num is not None:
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
        if self._source_gap is not None:
            self._resume_solo_source(events, previous_seq)
        return len(events)

    def _waiting_solo_source(self) -> bool:
        if self._source_gap is None:
            return False
        epoch, _, _, mode = self._source_gap
        return (str(self.state.mode_id or "").startswith("mode_single_")
                or (epoch == self.state.match_epoch and str(mode or "").startswith("mode_single_")))

    def _resume_solo_source(self, events, previous_seq: int) -> None:
        """Clear only a transport fault, never an action lock or a manual pause.

        A live decoder may become readable after a partial status. Require a
        newer, complete local prep or inventory before trusting the roster.
        """
        if not self._waiting_solo_source() or not events:
            return
        st, source = self.state, self.source.status()
        epoch, rd, seat, mode = self._source_gap
        if (source.state != "active_plaintext" or source.fallback_recommended
                or not str(st.mode_id or "").startswith("mode_single_")
                or source.source_kind not in ("passive_sniffer", "local_bridge")
                or not st.my_seat or not st.round_num or not st.roster_known or not st.is_rest_phase
                or st.is_ready or st.is_battle or st.is_spectating or st.is_question_round
                or st.in_promo_pick or st.decision_active or st.is_coop_mode):
            return
        if (epoch == st.match_epoch and ((seat is not None and seat != st.my_seat)
                or (mode and mode != st.mode_id) or (rd and st.round_num < rd))):
            return
        # A trailing 310 may only corroborate the full inventory. Never use
        # it, a preview or an earlier sequence as the source of that inventory.
        head = st.last_seq
        for ev in reversed(events):
            p = ev.payload or {}
            if (not previous_seq < ev.seq <= head or p.get("error") or p.get("unknown_ids")
                    or p.get("success") is False or p.get("ok") is False
                    or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                    or p.get("in_promo_pick") or p.get("is_question_round") or p.get("is_spectating")
                    or p.get("view_seat") not in (None, st.my_seat)
                    or type(p.get("seat", st.my_seat)) is not int or p.get("seat", st.my_seat) != st.my_seat
                    or type(p.get("my_seat")) is not int or p["my_seat"] != st.my_seat or p.get("mode_id") != st.mode_id
                    or p.get("round_num", st.round_num) != st.round_num):
                return
            msg = p.get("source_msg")
            if ev.kind == "round_sync" and msg == 310:
                if (any(k in p for k in ("units", "bench", "equip_bag", "shop_cards", "money",
                                         "free_refreshes", "frozen"))
                        or p.get("level", st.level) != st.level or p.get("shop_capacity", st.shop_capacity) != st.shop_capacity):
                    return
                head = ev.seq - 1
                continue
            prep = ev.kind == "round_sync" and msg == 302 and p.get("phase") == "prep" and p.get("code") == 3
            inventory = (p.get("inventory_observed") is True and p.get("seat") == st.my_seat and (
                (ev.kind == "round_sync" and msg == 306) or
                (ev.kind == "action_ack" and msg == 354 and p.get("action") == "buy"
                 and type(p.get("ack_seq")) is int and p["ack_seq"] > 0
                 and p.get("replace_shop") is True and p.get("incremental") is False)))
            if (not (prep or inventory) or (epoch != st.match_epoch and not prep)
                    or p.get("incremental") or p.get("is_rest_phase") is not True
                    or p.get("roster_known") is not True or p.get("shop_expanded") is False
                    or ("free_refreshes" in p and p["free_refreshes"] != st.free_refreshes)
                    or type(p.get("frozen")) is not bool or p["frozen"] != st.frozen
                    or any(type(p.get(k)) is not int or p[k] != getattr(st, k)
                           for k in ("round_num", "money", "level", "shop_capacity"))
                    or not 1 <= st.shop_capacity <= SHOP_SLOTS):
                return
            for key in ("units", "bench", "equip_bag", "shop_cards"):
                if not isinstance(p.get(key), list):
                    return
                for row in p[key]:
                    if not isinstance(row, dict) or not row.get("name") or row.get("uncertain"):
                        return
                    if key != "shop_cards" and (type(row.get("entity_id")) is not int or row["entity_id"] <= 0):
                        return
            for key, ids in (("units", st.board_entity_ids), ("bench", st.bench_entity_ids),
                             ("equip_bag", st.equip_entity_ids)):
                seen = set()
                for row in p[key]:
                    if row.get("is_summon"):
                        continue
                    pos = (row.get("col"), row.get("row")) if key == "units" else row.get("slot")
                    coords = pos if key == "units" else (pos,)
                    if (any(type(c) is not int for c in coords) or pos in seen
                            or ids.get(pos) != row["entity_id"]):
                        return
                    seen.add(pos)
            valid = set(range(SHOP_SLOTS - st.shop_capacity, SHOP_SLOTS))
            for card in p["shop_cards"]:
                slot = card.get("slot")
                if (type(slot) is not int or slot not in valid or type(card.get("price")) is not int
                        or card["price"] < 0 or st.shop_cards.get(slot, {}).get("name") != card["name"]):
                    return
                valid.remove(slot)
            if (prep and valid) or len(p["shop_cards"]) != len(st.shop_cards):
                return
            self._source_gap = None
            if self.trace.degraded_reason in _UNREADABLE_STATES:
                self.trace.degraded_reason = ""
            self.trace.solo_source_resumes += 1
            return

    def _check_source_unreadable(self) -> PacketIngestStatus | None:
        st_pkt = self.source.status()
        if st_pkt.state in _UNREADABLE_STATES:
            st = self.state
            if (self._source_gap is None and st_pkt.source_kind in ("passive_sniffer", "local_bridge")
                    and (not st.mode_id or str(st.mode_id).startswith("mode_single_"))):
                self._source_gap = (st.match_epoch, st.round_num, st.my_seat, st.mode_id)
            if self._source_gap is None or not self.trace.degraded_reason or self.trace.degraded_reason in _UNREADABLE_STATES:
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

            self.advisor = BattleAdvisor(use_reference=True)
            return self.advisor
        except Exception:
            return None

    def _advisor_formation(self, brain: Any) -> tuple[Any, tuple[Any, ...]]:
        env = getattr(brain, "env", None)
        if getattr(env, "catalog", None) is None or getattr(env, "map_data", None) is None:
            return env, ()
        from .battle_advisor import BattleAdvisor
        bench = [row for _, row in sorted(self.state.bench_units.items())]
        if getattr(brain, "is_alphaark", False) is True and callable(getattr(brain, "operator_name", None)):
            def model_piece(row):
                return dict(row, name=brain.operator_name(row["name"], row))
            board = {cell: model_piece(row) for cell, row in self.state.board_units.items()}
            return BattleAdvisor.live_formation(env, board, [model_piece(row) for row in bench])
        return BattleAdvisor.live_formation(env, self.state.board_units, bench)

    def _build_placed_units(self, brain: Any) -> tuple[Any, ...]:
        return self._advisor_formation(brain)[1]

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
        # A lock, a failed rebuild, or a different brain invalidates any previous sale.
        self._projected_bench = None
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
        eff_map_id = self.state.map_id or (
            str(getattr(owner, "match_map_id", "") or "").strip()
            if (owner is not None and not new_match_projected)
            else ""
        )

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
        if (getattr(brain, "is_alphaark", False) is True and getattr(owner, "vision", None) is not None
                and callable(getattr(brain, "activate_vision", None))):
            brain.activate_vision(owner.vision)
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

                    rows = _ProjectedBench.visible(self.state, env)
                    new_bench = []
                    for _slot, _uid, bmeta in rows:
                        sp = env.catalog.operators[bmeta["name"]]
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
                    self._projected_bench = _ProjectedBench(
                        st, (self.state.match_epoch, self.state.round_num, self.state.my_seat),
                        deepcopy(rows), tuple(new_bench),
                    )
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

    def _maybe_coop_beacon_choice(
        self,
        seat: Any,
        st: LiveScreenState,
        base_choice: Any,
        *,
        blocked: set[Any],
        on_status: Callable[[str], None] | None,
        auto_equip: bool,
        rejected_equips: set[tuple[int, int | None]] | frozenset[tuple[int, int | None]] | None = None,
    ) -> Any | None:
        """联机模式：根据队友实时主盟约，主动买信标并送出队友主盟约的非自编高本卡。"""
        p = self.state
        dispute = getattr(seat, "ambiguous_equipment", ())
        if (
            self._shadow is not None
            or not p.is_coop_mode
            or not p.is_rest_phase
            or p.is_ready
            or p.is_battle
            or p.in_promo_pick
            or p.is_spectating
            or p.decision_active
            or not p.roster_known
            or self._finishing_receipt()
            or not p.teammates_summary
            or (isinstance(dispute, tuple) and bool(dispute))
        ):
            return None
        # 绝不抢占免费选牌、上阵部署或腾位出售等高优先动作
        base_kind = str(getattr(base_choice, "kind", "") or "")
        if base_kind in ("offer", "field", "deploy", "sell", "bench", "strategy_skill"):
            return None
        mc = self._read_manual_control_safe()
        if not mc.get("auto_coop_beacon_gift", True):
            return None

        turn = (p.match_epoch, p.round_num, p.my_seat)
        if self._coop_beacon_turn != turn:
            self._coop_beacon_turn = turn
            self._coop_beacon_gifts_sent = 0
        prep = p.current_prep
        rem_sec = None
        if prep is not None and prep.known_start:
            rem_sec = float(
                prep.status(time.monotonic(), is_alphaark=getattr(self.brain, "is_alphaark", False)).get(
                    "remaining_sec", 999.0
                )
            )
        held_shop, held_eq = self._held_for_turn()
        blocked_shop_slots = {
            int(code) - ACT_BUY_START
            for code in (set(blocked or ()) | set(held_shop))
            if isinstance(code, int) and ACT_BUY_START <= code < ACT_BUY_START + SHOP_SLOTS
        }
        rejected_eq_set = set(rejected_equips or ())
        blocked_eq_slots = set(int(s) for s in held_eq if isinstance(s, int))
        for eq_s, eq_t in rejected_eq_set:
            if eq_t is None and isinstance(eq_s, int):
                blocked_eq_slots.add(eq_s)

        from .alphaark_policy import Choice
        from .coop_teammates import plan_coop_beacon_action

        plan = plan_coop_beacon_action(
            is_coop_mode=True,
            enabled=True,
            min_tier=int(mc.get("coop_beacon_min_tier", 5) or 5),
            hp=p.hp,
            money=p.money,
            level=p.level,
            round_num=p.round_num,
            coop_remaining_sec=rem_sec,
            shop_cards=p.shop_cards,
            bench_units=p.bench_units,
            board_units=p.board_units,
            equip_bag=p.equip_bag,
            teammates_analysis=p.teammates_summary,
            local_diy_slots=p.local_diy_slots,
            blocked_shop_slots=blocked_shop_slots,
            blocked_equip_slots=blocked_eq_slots,
            gifts_sent_this_turn=self._coop_beacon_gifts_sent,
            data_dir=getattr(self.owner, "data_dir", None),
        )
        if plan is None:
            return None

        if plan.kind == "equip_beacon":
            if not auto_equip or plan.target_bench_slot is None:
                return None
            bag_rows = list((getattr(seat, "state", None) or {}).get("bag") or ())
            bench_rows = list((getattr(seat, "state", None) or {}).get("bench") or ())
            eq_uid = next((r.get("uid") for r in bag_rows if r.get("slot") == plan.slot), None)
            tgt_uid = next((r.get("uid") for r in bench_rows if r.get("slot") == plan.target_bench_slot), None)
            if eq_uid is None or tgt_uid is None:
                return None
            if (plan.slot, tgt_uid) in rejected_eq_set or (plan.slot, None) in rejected_eq_set:
                return None
            self._last_coop_beacon_note = plan.reason
            if on_status:
                on_status(f"[联机信标送卡] R{p.round_num} {plan.reason}")
            return Choice(
                "equip",
                plan.label,
                {"kind": "equip", "item": eq_uid, "target": tgt_uid, "slot": plan.slot},
                slot=plan.slot,
            )

        if plan.kind in ("buy_target_op", "buy_beacon"):
            card = p.shop_cards.get(plan.slot) or {}
            price = card.get("price")
            if type(price) is not int:
                return None
            raw_buy: dict[str, Any] = {"kind": "buy", "slot": plan.slot, "price": price}
            seat_slots = getattr(seat, "slots", None)
            if isinstance(seat_slots, dict):
                slot_idx = next((idx for idx, s_val in seat_slots.items() if s_val == plan.slot), None)
                if slot_idx is not None:
                    raw_buy["idx"] = slot_idx
            self._last_coop_beacon_note = plan.reason
            if on_status:
                on_status(f"[联机信标送卡] R{p.round_num} {plan.reason}")
            return Choice(
                "buy",
                plan.label,
                raw_buy,
                slot=plan.slot,
            )
        return None

    def _decide_packet_choice(self, seat, st, *, blocked, on_status, **options):
        history = getattr(self.brain, "_decision_history", None)
        choice = self.brain.decide(seat, st, blocked=blocked, **options)
        p = self.state
        if not options.get("preview") and p.is_coop_mode:
            beacon_choice = self._maybe_coop_beacon_choice(
                seat,
                st,
                choice,
                blocked=blocked,
                on_status=on_status,
                auto_equip=bool(options.get("auto_equip", True)),
                rejected_equips=options.get("rejected_equips"),
            )
            if beacon_choice is not None:
                return beacon_choice
        if (options.get("preview") or choice.kind not in ("buy", "equip") or (blocked and blocked != {ACT_REFRESH})
                or getattr(self.brain, "variant", None) not in ("uabq_gf_split", "uabq_gf_v07_exp")
                or not str(p.mode_id or "").startswith("mode_single_") or p.my_seat is None
                or not p.is_rest_phase or p.is_ready or p.is_battle or p.in_promo_pick
                or p.is_spectating or p.decision_active or not p.roster_known
                or p.round_num != st.round_num or self._held_for_turn() != (blocked, set())):
            return choice
        if choice.kind == "equip":
            if blocked:
                return choice
            from .solo_trade_guard import without_returned_gear
            sale = without_returned_gear(self.brain, seat, st, p, choice, history, options)
            if sale is None:
                return choice
            if on_status:
                on_status(f"[抓包穿装复核] R{p.round_num} {sale.label}，省去立即退回的穿装，装备保留在背包")
            return sale
        from .solo_trade_guard import terminal_round, would_resell
        held_refresh = ACT_REFRESH in blocked
        if not blocked and type(choice.slot) is int and 0 <= choice.slot < SHOP_SLOTS:
            from .solo_trade_guard import refresh_before_loss
            refresh = refresh_before_loss(self.brain, seat, st, p, choice, history, options,
                                          ACT_BUY_START + choice.slot)
            if refresh is not None:
                if on_status:
                    on_status(f"[抓包买卖复核] R{p.round_num} 跳过{choice.label}，"
                              "买入会占满整备，两种刷新推演均预测亏损卖回，先刷新")
                return refresh
        last_round = terminal_round(self.brain, p.mode_id, p.round_num)
        if held_refresh:
            if self._missed_roll != (p.match_epoch, p.round_num, p.my_seat):
                return choice
        # With an available roll, keep it in the hypothetical ranking. Even a
        # normal shop can produce a loss when the model values a delayed trait.
        # Local exclusions only. A real transaction can change the next ranking.
        for _ in range(SHOP_SLOTS):
            if (choice.kind != "buy" or type(choice.slot) is not int or not 0 <= choice.slot < SHOP_SLOTS
                    or ACT_BUY_START + choice.slot in blocked
                    or not would_resell(self.brain, seat, st, choice,
                                        held_refresh=held_refresh, last_round=last_round)):
                break
            blocked = blocked | {ACT_BUY_START + choice.slot}
            if on_status:
                reason = "最后一回合" if last_round else ("刷新受限" if held_refresh else "无即时收益")
                on_status(f"[抓包买卖复核] R{p.round_num} {reason}，跳过{choice.label}，"
                          "所有空闲整备格均预测下一步亏损卖出该干员")
            if history is not None:
                self.brain._decision_history = history
            choice = self.brain.decide(seat, st, blocked=blocked, **options)
        return choice

    def _held_for_turn(self):
        turn = (self.state.match_epoch, self.state.round_num)
        return ({code for code, key in self._held_shop_actions.items() if key == turn},
                {slot for slot, key in self._held_equip_slots.items() if key == turn})

    @staticmethod
    def _hand_advice_enabled(owner: Any) -> bool:
        try:
            from .battle_advisor import is_hand_advice_enabled_for_owner

            return bool(is_hand_advice_enabled_for_owner(owner))
        except Exception:
            return True

    def _advice_key(self):
        s = self.state
        if (self._shadow is not None or s.is_spectating or s.is_battle or s.is_ready
                or s.decision_active or s.yielding_after_cancel or not (s.is_rest_phase or s.in_promo_pick)):
            return None
        return id(self.brain), id(s), s.match_epoch, s.round_num, s.my_seat, s.last_seq

    def _invalidate_hand_advice(self):
        if self._advice_worker is not None:
            self._advice_worker.invalidate()
            self.last_advice = None
            if self.owner is not None:
                self.owner._last_hand_advice = None

    def _publish_hand_advice(self):
        # Called under the bridge lock. No waits on inference, including on the input path.
        if self._advice_worker is None or self.owner is None:
            return
        if not self._hand_advice_enabled(self.owner):
            self._invalidate_hand_advice()
            return
        result = self._advice_worker.take(self._advice_key())
        if result is None or getattr(self.owner, "_perception_mode", None) != "packet_fast":
            return
        self.last_advice = result
        self.owner._last_hand_advice = _to_plain_dict(result)
        if hasattr(self.owner, "_save_ai_memory_snapshot"):
            self.owner._save_ai_memory_snapshot(min_interval=0.0, ui_scale=self._actor_scale())
            self.trace.snapshots_saved += 1

    def _refresh_advisor(
        self, owner: Any, brain: Any, st: LiveScreenState, *,
        formation: tuple[Any, tuple[Any, ...]] | None = None,
    ) -> None:
        if not self.state.board_units:
            self.last_prediction = None
        advisor = self._get_advisor()
        if advisor is None or brain is None:
            return
        updated = False
        if self.state.board_units and hasattr(advisor, "predict_battle") and hasattr(brain, "env"):
            try:
                env, placed = formation if formation is not None else self._advisor_formation(brain)
                if placed:
                    eff_boss_id = (
                        self.state.hidden_boss_id
                        if (st.round_num or 0) >= 15
                        else self.state.boss_id
                    )
                    self.last_prediction = advisor.predict_battle(
                        env,
                        placed,
                        wave_enemy_key=st.wave_enemy_key,
                        wave_enemies=st.wave_enemies,
                        enemy_effects=list(self.state.enemy_effects) if self.state.enemy_effects else None,
                        enemy_buff_summary=dict(self.state.enemy_buff_summary) if self.state.enemy_buff_summary else None,
                        live_state=self.state,
                        boss_id=eff_boss_id,
                    )
                    updated = updated or (self.last_prediction is not None)
                else:
                    self.last_prediction = None
            except Exception:
                # 顾问推理只读增强，绝不阻断抓包状态投影，也不因异常保留过期预测
                self.last_prediction = None
        if hasattr(advisor, "advise_hand_play") and st.round_num is not None:
            if not self._hand_advice_enabled(owner):
                self._invalidate_hand_advice()
                self.last_advice = None
                if owner is not None:
                    owner._last_hand_advice = None
            else:
                try:
                    st_adv = self._state_for_alphaark_observe(st) if getattr(brain, "is_alphaark", False) else st
                    limits: dict[str, Any] = {}
                    held, held_equips = self._held_for_turn()
                    if self._sale_hold == (self.state.match_epoch, self.state.round_num):
                        held.add("sell")
                    if held or held_equips:
                        limits = dict(blocked=held, rejected_equips={(i, None) for i in held_equips})
                    can_advise = True
                    if self._advice_worker is not None:
                        key = self._advice_key()
                        if key is None:
                            can_advise = False
                        else:
                            limits["submit"] = lambda work, _k=key: self._advice_worker.submit(_k, work)
                    if can_advise:
                        self.last_advice = advisor.advise_hand_play(brain, owner, st_adv, **limits)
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
        if self._shadow is not None:
            save_snapshot = refresh_advisor = False
        eff_owner = owner if owner is not None else self.owner
        eff_brain = brain if brain is not None else self.brain
        self._invalidate_hand_advice()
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
            skill_tracker = getattr(eff_owner, "_no_target_skill_tracker", None) if eff_owner is not None else None
            if skill_tracker is not None and hasattr(skill_tracker, "reset"):
                skill_tracker.reset()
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
                    **operator_identity(meta),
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
                    from .summon_deploy import resolve_packet_summon_meta

                    owner_hint = ""
                    b_uid = self.state.bench_entity_ids.get(slot)
                    if b_uid is not None:
                        for b_cell, e_uid in self.state.board_entity_ids.items():
                            if e_uid == b_uid and b_cell in self.state.board_units:
                                owner_hint = str(self.state.board_units[b_cell].get("name") or "")
                                break
                    s_meta = resolve_packet_summon_meta(
                        nm,
                        data_dir=getattr(eff_owner, "data_dir", None),
                        summon_meta_map=getattr(getattr(getattr(eff_owner, "vision", None), "matcher", None), "summon_meta", None),
                        owner_hint=owner_hint,
                    )
                    bench_summons[slot] = s_meta
                    bench_meta[slot] = {
                        "name": nm,
                        "kind": "summon",
                        "is_summon": True,
                        "owners": list(s_meta.get("owners") or ()),
                        "position": str(s_meta.get("position") or "ALL"),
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
                uncertain = bool(bmeta.get("uncertain"))
                bench_meta[slot] = {
                    **operator_identity(bmeta),
                    "name": nm,
                    "elite": bool(bmeta.get("elite", False)),
                    "equips": list(bmeta.get("equips") or ()),
                    "equip_items": [dict(x) for x in (bmeta.get("equip_items") or ())],
                    "source": "packet_fast",
                    "confidence": 0.0 if uncertain else 1.0,
                    "uncertain": uncertain,
                    "inspect_status": "none" if uncertain else "confirmed",
                }
                bench_readings.append(
                    BenchSlotReading(
                        slot=slot,
                        occupied=True,
                        name=nm,
                        **operator_identity(bmeta),
                        elite=1 if bmeta.get("elite") else 0,
                        confidence=bench_meta[slot]["confidence"],
                        uncertain=uncertain,
                        inspect_status=bench_meta[slot]["inspect_status"],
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
            eff_owner.match_boss_id = self.state.boss_id
            eff_owner.match_hidden_boss_id = self.state.hidden_boss_id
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
            formation = (None, ())
            if eff_brain is not None and hasattr(eff_brain, "env") and self.state.board_units:
                try:
                    formation = self._advisor_formation(eff_brain)
                except Exception:
                    formation = (None, ())
            eff_owner._last_planned_units = formation[1]
            if not formation[1]:
                self.last_prediction = None
            if refresh_advisor:
                self._refresh_advisor(eff_owner, eff_brain, st, formation=formation)
            eff_owner._perception_mode = "packet_fast"
            eff_owner._packet_status = asdict(self.source.status())
            eff_owner._packet_trace = asdict(self.trace)
            eff_owner._last_battle_prediction = _to_plain_dict(self.last_prediction)
            eff_owner._last_hand_advice = _to_plain_dict(self.last_advice)
            eff_owner._last_coop_teammates = (
                {
                    **self.state.teammates_summary,
                    "last_beacon_note": self._last_coop_beacon_note,
                    "gifts_sent_this_turn": self._coop_beacon_gifts_sent,
                }
                if self.state.is_coop_mode and self.state.teammates_summary
                else None
            )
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
        if on_status is None or self.state.is_spectating:
            return
        if self._roster_epoch != self.state.match_epoch:
            self._roster_epoch = self.state.match_epoch
            announced.difference_update({"missing_roster_hint", "missing_map_hint", "one_way", "missing_snapshot"})
        if not self.state.roster_known:
            if "missing_roster_hint" not in announced:
                announced.add("missing_roster_hint")
                if all(ev.kind == "ban_sync" for ev in events):
                    on_status("[初始化提示] 已收到选禁信息，正在等待开局干员名册。")
                else:
                    on_status("[初始化提示] 暂未收到干员名册，等待本机完整的回合、商店或操作回执。")
            counts = self._roster_diagnostics()
            tx, rx = counts.get("tx", 0), counts.get("rx", 0)
            if (tx >= 3 and rx == 0 and "one_way" not in announced
                    and any((ev.payload or {}).get("source_msg") in (307, 311, 327) for ev in events)):
                announced.add("one_way")
                on_status(
                    f"[抓包单向] 对局数据发出 {tx} 段、收到 0 段。只有本机请求，无法确认干员名册。"
                    "等待服务器回包；持续单向可换有线网络或改用 Npcap。"
                )
            elif rx and "missing_snapshot" not in announced and any(
                (ev.payload or {}).get("source_msg") in (306, 311, 327, 328, 354) for ev in events
            ):
                announced.add("missing_snapshot")
                on_status(
                    f"[名册待同步] 对局数据发出 {tx} 段、收到 {rx} 段，解码异常 {counts.get('decode_errors', 0)} 次，"
                    "尚未取得本机名册。"
                )
            return
        complete = any(
            p.get("roster_known") is True and p.get("source_msg") in (None, 302, 306, 354)
            and isinstance(p.get("units"), list) and isinstance(p.get("shop_cards"), list)
            and (p.get("source_msg") is None or isinstance(p.get("bench"), list))
            for p in (ev.payload or {} for ev in events)
        )
        if complete:
            resyncs = self._roster_diagnostics().get("resyncs", 0)
            if "missing_roster_hint" in announced or resyncs > self._last_roster_resyncs:
                via = "跳过缺失报文，" if resyncs > self._last_roster_resyncs else ""
                on_status(f"[名册同步] {via}已从本机完整回执同步干员和商店。")
                announced.difference_update({"missing_roster_hint", "one_way", "missing_snapshot"})
            self._last_roster_resyncs = resyncs
        if complete and not self.state.map_id and "missing_map_hint" not in announced:
            announced.add("missing_map_hint")
            on_status("[初始化提示] 干员与商店已同步，地图仍待同步，可能错过了开局地图帧（s2c:300）。")

    def _roster_diagnostics(self) -> dict[str, int]:
        info = getattr(self.source, "roster_diagnostics", None)
        if not callable(info):
            return {}
        try:
            counts = info()
            return counts if isinstance(counts, dict) else {}
        except Exception:
            return {}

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
                    choice = self.brain.decide(seat, st, auto_equip=True, preview=True)
                    preview_decision = {
                        "kind": choice.kind,
                        "label": choice.label,
                        "slot": choice.slot,
                    }
                elif getattr(self.brain, "brain_mode", "") == "mcp":
                    blocked = self.owner._unavailable_buys(self.brain, st)
                    if not self._read_manual_control_safe().get("auto_equip", True):
                        blocked.update((ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP))
                    self._mcp_packet_action(st, blocked, stop_event)
                    preview_decision = dict(self.brain.last_decision)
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
        return {"paused": False, "pause_before_ready": False, "pending_commands": [], "auto_equip": True,
                "auto_sell_muelsyse": False}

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

    def _preview_refresh(self, receipt: PendingReceipt, stop_event: threading.Event | None) -> None:
        """Spend part of a slow co-op roll's wait reading the shelf. No clicks or state writes."""
        from .packet_ocr_review import read_shop_observation, shop_snapshot_current

        st = self.state
        if (receipt.kind != "refresh" or not st.is_coop_mode or receipt.seat is None
                or receipt.seat != st.my_seat or st.is_spectating or st.decision_active
                or self._receipt_context is None or self.actor is None or getattr(self.actor, "dry_run", False)
                or self._retry_interrupted(stop_event) or not self._force_continue_enabled()
                or not self._read_manual_control_safe().get("click_inspect_uncertain", True)
                or not shop_snapshot_current(receipt, st)):
            return
        try:
            status = self.source.status()
            if status.source_kind not in ("passive_sniffer", "local_bridge") or status.state != "active_plaintext":
                return
            started = time.monotonic()
            seen = read_shop_observation(receipt, owner=self.owner, actor=self.actor,
                                         context=self._receipt_context, trace=self.trace)
            if (seen is not None and seen.target is None and not self._retry_interrupted(stop_event)
                    and self._force_continue_enabled()):
                receipt.refresh_preview = (started, seen)
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception:
            # An optional read must never block the normal late-ack or review path.
            return

    def _finish_selected_purchase(
        self, prev_seq: int, receipt: PendingReceipt, *, stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
    ) -> bool:
        """Finish a visible pending payment once. Only a real late receipt returns True."""
        from .packet_ocr_review import pending_buy_button, shop_snapshot_current

        receipt._buy_first_probe_pending = False

        def current() -> bool:
            st = self.state
            control = self._read_manual_control_safe()
            return (not self._retry_interrupted(stop_event) and not receipt.confirm_sent
                    and control.get("force_continue") is True
                    and not control.get("control_unavailable")
                    and control.get("click_inspect_uncertain", True)
                    and self.actor is not None and not getattr(self.actor, "dry_run", False)
                    and receipt.seat is not None and receipt.seat == st.my_seat
                    and not (st.is_spectating or st.decision_active or st.is_ready or st.is_battle)
                    and receipt.can_retry(st) and shop_snapshot_current(receipt, st, allow_offer=True))

        if not current():
            return False
        args = dict(owner=self.owner, actor=self.actor, context=self._receipt_context, trace=self.trace)
        first = None
        for step in range(2):
            point = pending_buy_button(receipt, **args, prior=first, require_offer_names=True)
            # A full inventory may have arrived during OCR. A second offer can
            # show the same operator in the same slot, so drain receipts first.
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0):
                return True
            if point is None or not current() or (first is not None and first != point):
                if step == 0 and point is None and current():
                    receipt._buy_first_probe_pending = True
                return False
            first = point
        label = f"#{receipt.slot}「{receipt.shop[receipt.slot]['name']}」"
        receipt.confirm_sent = True
        self.actor.click(first, f"补确认购买 {label}")
        if on_status:
            detail = "免费三选一" if receipt.promo else "原价及余额一致"
            on_status(f"[抓包复核] {label} 仍在等待付款，{detail}，仅补点一次确认购买")
        return False

    def _try_layout_probe(
        self, prev_seq: int, receipt: PendingReceipt, *,
        stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool:
        """Use the existing ACK wait. A real, separate UI move may elicit one full local 328."""
        from .packet_ocr_review import layout_input_status, movement_snapshot_current

        def allowed() -> bool:
            st = self.state
            if (self._retry_interrupted(stop_event) or receipt.aim_sent or receipt.layout_probe
                    or self.actor is None or getattr(self.actor, "dry_run", False)
                    or not hasattr(self.actor, "reposition_board_unit")
                    or not (receipt.board_entity_ids or receipt.bench_entity_ids) or self._receipt_context is None
                    or not st.is_rest_phase or st.is_spectating or st.decision_active or st.is_question_round
                    or st.in_promo_pick or receipt.seat is None or receipt.interrupted(st) or receipt.rejected
                    or self._layout_probe_turn == (receipt.epoch, receipt.round, receipt.seat)):
                return False
            mc = self._read_manual_control_safe()
            if (mc.get("force_continue") is not True or not mc.get("click_inspect_uncertain", True)
                    or mc.get("control_unavailable") or mc.get("paused") or mc.get("pending_commands")):
                return False
            prep = st.current_prep
            if st.is_coop_mode and (not prep or not prep.known_start
                                    or prep.status(time.monotonic(), is_alphaark=True)["skip_reposition"]):
                return False
            status = self.source.status()
            return (status.source_kind in ("passive_sniffer", "local_bridge")
                    and status.state == "active_plaintext" and not self.source.is_eof())

        def check_screen():
            return layout_input_status(receipt, owner=self.owner, actor=self.actor,
                                       context=self._receipt_context, trace=self.trace)

        def arrived() -> bool:
            return self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.)

        if not allowed():
            return False
        def prepare_probe():
            # With protection on, never borrow an actual move from the next model step.
            guarded = self._read_manual_control_safe().get("block_risky_fallbacks", True)
            return LayoutProbe.prepare(receipt, self.state, None if guarded else receipt.next_layout_step)

        probe = prepare_probe()
        seq = self.state.last_seq
        if probe is None:
            # A short drag can open the source's detail panel without sending any 327.
            # Clear only a stable, plain panel. The original input still needs verification.
            if (not movement_snapshot_current(receipt, self.state)
                    or self._probe_live_frame_ui()[1] is not True):
                return False
        screen = check_screen()
        if arrived():
            return True
        if screen == "detail":
            # A pending direction wheel must go through the original two-frame aim check.
            if (not allowed() or not hasattr(self.actor, "dismiss_detail_safe")
                    or check_screen() != "detail"):
                return False
            if arrived():
                return True
            if not allowed() or self.state.last_seq != seq:
                return False
            occupied = set(receipt.board) | set(receipt.summons) | set(self.state.board_units)
            if receipt.target is not None:
                occupied.add(receipt.target)
            self.actor.dismiss_detail_safe(occupied, shop_expanded=False)
            receipt.detail_closed = True
            if on_status:
                on_status("[抓包自检] 确认停在详情页，已点空白关闭，重新核对休整界面")
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=.3):
                return True
            if not allowed():
                return False
            screen = check_screen()
            if arrived():
                return True
        if screen != "clear":
            if on_status:
                reason = "金币未对上" if screen == "balance" else "休整界面或遮罩未确认"
                on_status(f"[抓包自检] {reason}，不补移动")
            return False
        if probe is None:
            return False
        # Synchronize the actual camera (including the mirrored boss board), then drain late ACKs.
        if self._probe_live_frame_ui() != (False, False) or self._shop_input_blocked:
            return False
        if arrived():
            return True
        if not allowed() or probe != prepare_probe():
            return False
        step = probe.step
        name = receipt.board[step.origin]["name"]
        self._layout_probe_turn = (receipt.epoch, receipt.round, receipt.seat)
        receipt.layout_probe = probe
        self.trace.layout_probes += 1
        label = "下一步计划" if step.plan_key is not None else "原格原朝向"
        if on_status:
            on_status(f"[抓包自检] 借{label}「{name}」{step.origin}→{step.target} {step.facing} 核对全盘")
        self.actor.reposition_board_unit(*step.origin, *step.target, step.facing,
                                         shop_expanded=False, unit_name=name)
        self.trace.actions_executed += 1
        return False

    def _finish_pending_facing(
        self, prev_seq: int, receipt: PendingReceipt, facing_target: tuple[int, int, str], *,
        stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool:
        """Check the pending operator in-place before a single direction-only recovery."""
        from .packet_ocr_review import movement_snapshot_current, pending_facing_marker

        col, row, facing = facing_target

        def current() -> bool:
            st = self.state
            control = self._read_manual_control_safe()
            return (not self._retry_interrupted(stop_event) and not receipt.aim_sent
                    and receipt.target == (col, row) and facing == receipt.facing
                    and facing in ("left", "right", "up", "down")
                    and control.get("force_continue") is True
                    and not control.get("control_unavailable")
                    and control.get("click_inspect_uncertain", True)
                    and self.actor is not None and not getattr(self.actor, "dry_run", False)
                    and receipt.seat is not None and receipt.seat == st.my_seat
                    and not (st.is_spectating or st.decision_active or st.is_question_round)
                    and movement_snapshot_current(receipt, st))

        if not current():
            return False
        mark = None
        for _ in range(2):
            mark = pending_facing_marker(
                receipt, owner=self.owner, actor=self.actor, context=self._receipt_context,
                trace=self.trace, prior=mark)
            if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0):
                return True
            if mark is None or not current():
                return False
        # Use the same board perspective and mirror rules as the original move.
        p0, end = self.owner.geo.facing_aim_segment(col, row, facing, self.actor.w, self.actor.h)
        if not current():
            return False
        receipt.aim_sent = True
        self.actor.aim_on_tile(p0, end, label=f"补滑朝向:{receipt.name}")
        self.trace.actions_executed += 1
        if on_status:
            on_status(f"[抓包补滑朝向] 已核对「{receipt.name}」的朝向轮盘，仅在原目标格补滑 {facing}")
        return False

    def _should_sample_refresh(self) -> bool:
        return (self.state.is_coop_mode and self.state.round_num in (14, 15)
                and not self.state.in_promo_pick and self._receipt_context is not None)

    def _capture_shop_strip_thumb(self) -> Any:
        """零 OCR 采集商店条缩略图，供首领回合刷新后等待画面就位。"""
        actor = self.actor
        owner = self.owner
        if actor is None or owner is None or getattr(actor, "dry_run", False):
            return None
        ctrl = getattr(actor, "ctrl", None)
        vis = getattr(owner, "vision", None)
        geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
        if ctrl is None or geo is None or not hasattr(geo, "roi_shop_display"):
            return None
        try:
            import cv2
            import numpy as np

            job = ctrl.post_screencap().wait()
            img = job.get() if getattr(job, "succeeded", False) else None
            if (not isinstance(img, np.ndarray) or img.ndim < 3 or img.size == 0
                    or img.shape[:2] != (actor.h, actor.w) or float(img.max()) <= 0.0):
                return None
            if vis is not None and hasattr(vis, "has_detail_panel") and vis.has_detail_panel(img):
                return None
            rect = geo.roi_shop_display(actor.w, actor.h, self._actor_scale())
            patch = img[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w, :3]
            if patch.size == 0:
                return None
            return cv2.resize(patch, (120, 36), interpolation=cv2.INTER_AREA)
        except Exception:
            return None

    def _wait_boss_refresh_visual_settle(self, *, stop_event: threading.Event | None = None) -> bool:
        """联机首领回合刷新收到回执后，零 OCR 等待商店像素变化就位（上限 0.95s，绝不盲重刷）。"""
        guard, self._boss_refresh_guard = self._boss_refresh_guard, None
        if guard is None:
            return True
        epoch, rnd, seat, ack_mono, before_thumb = guard
        if (before_thumb is None or not self.state.is_coop_mode or rnd not in (14, 15)
                or (self.state.match_epoch, self.state.round_num, self.state.my_seat) != (epoch, rnd, seat)
                or self.state.in_promo_pick):
            return True
        import numpy as np

        deadline = ack_mono + 0.95
        while True:
            if self._retry_interrupted(stop_event):
                return False
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            if self._check_source_unreadable() is not None:
                return False
            st = self.state
            if ((st.match_epoch, st.round_num, st.my_seat) != (epoch, rnd, seat)
                    or not st.is_rest_phase or st.is_battle or st.is_ready
                    or st.is_spectating or st.decision_active or st.in_promo_pick):
                return False
            cur = self._capture_shop_strip_thumb()
            if cur is None or cur.shape != before_thumb.shape:
                return True
            diff = float(np.abs(cur.astype(np.float32) - before_thumb.astype(np.float32)).mean())
            if diff >= 5.0:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return True
            time.sleep(min(0.09, remaining))

    def _wait_for_ack_or_delta(
        self, prev_seq: int, receipt: PendingReceipt | None = None, *,
        stop_event: threading.Event | None = None, timeout: float | None = None,
        early_review: Callable[[], bool] | None = None,
    ) -> bool:
        """Use the same correlation rules during the initial wait, aiming and retries.

        A bounded auxiliary poll (including timeout=0) never increments the
        timeout counter. In particular, a deferred ready dialog is not a failure.
        """
        receipt = receipt or PendingReceipt(self.state, "")
        started = time.monotonic()
        deadline = started + (self.ack_timeout_sec if timeout is None else timeout)
        review_at = started + 0.75 if early_review is not None and timeout is None else None
        second_buy_review_used = False
        preview_at = (deadline - min(self.ack_timeout_sec - 1.6, 2.9)
                      if timeout is None and receipt.kind == "refresh" and self.ack_timeout_sec >= 3.0
                      and self.state.is_coop_mode and self._receipt_context is not None else None)
        while True:
            if stop_event is not None and stop_event.is_set():
                self.trace.degraded_reason = "manual_paused"
                return False
            events = self.source.poll_events(timeout=0.0)
            if self._check_source_unreadable() is not None:
                return False
            matched = False
            matched_event = None
            confirmed_layout = None
            progress = None
            inventory = None
            for ev in events:
                # A replayed packet must not rewrite the current board either.
                if ev.seq <= max(prev_seq, self.state.last_seq):
                    continue
                if receipt.stale_shop_ack(ev) or (ev.payload or {}).get("restored_from_cache"):
                    self.state.last_seq = ev.seq
                    continue
                self._consume_events([ev])
                probe = receipt.layout_probe
                data = ev.payload or {}
                if (matched and receipt.kind == "sell" and data.get("source_msg") == 328
                        and matched_event is self._inventory_trail.snapshot
                        and self._inventory_trail.validated_through == ev.seq):
                    # This layout preserves every operator and item in the proven sale.
                    continue
                if confirmed_layout is not None and confirmed_layout != self.state.layout_snapshot():
                    # The first matching move in a batch is not final if the next
                    # personal report contradicts it, including another unit's turn.
                    matched = False
                    confirmed_layout = progress = inventory = None
                    self._alphaark_layout_seen.clear()
                    continue
                reviewed_retry = (receipt.kind == "refresh" and receipt.reviewed_free_roll
                                  and receipt.refresh_retry_sent)
                if matched and (
                    # A typed ACK can precede the board update in this very poll.
                    # Only freeze a position once we actually observe the board.
                    (receipt.kind in ("layout", "bench") and confirmed_layout is None
                     and ("units" in data or "bench" in data))
                    or (receipt.kind == "sell" and any(key in data for key in ("units", "bench", "overflow_bench", "money")))
                    or (receipt.kind in ("equip", "buy", "refresh") and full_snapshot(ev))
                    or (reviewed_retry and any(k in data for k in (
                        "money", "free_refreshes", "refresh_cost", "frozen", "shop_cards", "units", "bench", "equip_bag")))
                ):
                    # Re-evaluate against a newer inventory, never against a heartbeat alone.
                    matched = False
                    progress = inventory = None
                if probe and (data.get("source_msg") == 328
                              or any(k in data for k in ("units", "bench", "shop_cards", "equip_bag"))):
                    # A later inventory in the same batch supersedes the earlier position.
                    probe.confirmed = probe.original_done = matched = False
                    progress = inventory = None
                if receipt.kind == "refresh" and not receipt.refresh_progress:
                    # Even if a later frame reverts, an intervening debit or changed shelf
                    # makes a second physical click unsafe. Still accept a matching late reply.
                    receipt.refresh_progress = (
                        receipt.money != self.state.money or receipt.free != self.state.free_refreshes
                        or receipt.shop != self.state.shop_cards or receipt.frozen != self.state.frozen
                        or not receipt.refresh_origin_matches(self.state))
                if receipt.matches(ev, self.state):
                    if reviewed_retry and not full_snapshot(ev):
                        continue
                    if receipt.kind in ("layout", "bench") and probe is None and "units" in data:
                        confirmed_layout = self.state.layout_snapshot()
                    # A partial 306 with only a different card cannot settle a zero-debit roll.
                    check_effect = full_snapshot(ev) or (
                        receipt.kind == "refresh" and data.get("source_msg") == 306)
                    if (check_effect and not original_effect(
                            receipt, ev, self.state, getattr(self.owner, "vision", None))):
                        continue
                    if (receipt.kind == "refresh" and self._receipt_context is not None
                            and receipt.shop and ev.kind == "action_ack" and "shop_cards" not in data
                            and receipt.money == self.state.money and receipt.free == self.state.free_refreshes
                            and receipt.shop == self.state.shop_cards):
                        # A command ACK without the shop or a debit establishes
                        # neither a miss nor permission for another roll.
                        receipt.refresh_ack_only = True
                        continue
                    matched = True
                    matched_event = ev
                    # Track the actual matching local event, not a click or the
                    # last status in this poll. A 328 layout has no round field.
                    msg = data.get("source_msg")
                    if (self.state.is_coop_mode and receipt.seat is not None
                            and receipt.kind not in ("", "ready") and self.state.my_seat == receipt.seat
                            and data.get("seat") == data.get("my_seat") == receipt.seat
                            and not data.get("error") and not data.get("incremental")
                            and (msg in (306, 354) and data.get("round_num") == receipt.round
                                 and data.get("inventory_observed") is True
                                 or msg == 328 and data.get("action") == "layout"
                                 and data.get("round_num") in (None, receipt.round))):
                        progress = (receipt.epoch, receipt.round, receipt.seat, ev.seq)
                        inventory = ev if msg in (306, 354) else None
            if events and receipt.interrupted(self.state):
                self.trace.degraded_reason = "phase_changed"
                return False
            probe = receipt.layout_probe
            if probe and probe.confirmed and not receipt.rejected:
                if self._retry_interrupted(stop_event):
                    return False
                self.trace.layout_resyncs += 1
                if not probe.original_done:
                    self.trace.degraded_reason = ""
                    return False
            if matched and not receipt.rejected:
                self._record_coop_shop(receipt)
                if progress is not None and self.state.my_seat == progress[2]:
                    self._last_confirmed_step = progress
                    self._last_confirmed_inventory = inventory
                if self._offer_vacancy is not None and receipt.kind == "buy":
                    from .packet_receipts import offer_refilled
                    vacancy, self._offer_vacancy = self._offer_vacancy, None
                    if (matched_event is not None and getattr(self.owner, "_alpha_offer_sale_round", None) == receipt.round
                            and offer_refilled(receipt, matched_event, self.state, vacancy)):
                        self.owner._alpha_offer_sale_round = None
                        if self._offer_sale_turn == (receipt.epoch, receipt.round, receipt.seat, receipt.mode_id):
                            self._offer_sale_turn = None
                if (receipt.kind in ("buy", "sell", "equip") and not self.state.is_coop_mode
                        and getattr(self.brain, "variant", None) in ("uabq_gf_split", "uabq_gf_v07_exp")):
                    from .solo_trade_guard import release_merged_recalls
                    released = release_merged_recalls(self.brain, receipt, matched_event, self.state)
                    if released:
                        self.trace.solo_merge_unlocks += released
                        if self.on_status:
                            self.on_status(f"[抓包合成复核] R{receipt.round} 原干员已合成精锐，"
                                           f"清除 {released} 个空整备格的旧撤回标记")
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
            if review_at is not None and time.monotonic() >= review_at:
                review_at = None
                # Spend the existing wait on a local check. Never start another
                # full wait or treat a successful click as a server receipt.
                if early_review():
                    return True
                if self._retry_interrupted(stop_event):
                    return False
                if receipt.layout_probe:
                    # A normal layout receipt takes one round trip. Never start another full wait.
                    deadline = time.monotonic() + 1.0
                elif receipt.detail_closed and not receipt.client_layout_seen:
                    # Closing a detail page cannot generate a layout. Allow a brief late
                    # arrival, then inspect the endpoints rather than wait for a full timeout.
                    deadline = min(deadline, time.monotonic() + .35)
                elif receipt.confirm_sent or receipt.aim_sent:
                    deadline = max(deadline, time.monotonic() + 0.9)
                elif (receipt.kind == "buy" and not second_buy_review_used
                      and getattr(receipt, "_buy_first_probe_pending", False)
                      and deadline - time.monotonic() >= 1.0):
                    # 首探首帧未就位（如首领回合 UI 淡入滞后）且未发任何点击时，
                    # 在既有超时窗内安排至多 1 次受限二次被动复探，不延长总超时。
                    second_buy_review_used = True
                    receipt._buy_first_probe_pending = False
                    next_probe = max(started + 2.0, time.monotonic() + 0.25)
                    if deadline - next_probe >= 0.75:
                        review_at = next_probe
                continue
            if preview_at is not None and time.monotonic() >= preview_at:
                preview_at = None
                self._preview_refresh(receipt, stop_event)
                # Poll again even when the read has used the rest of this deadline.
                continue
            time.sleep(min(self.poll_interval_sec, remaining))

    def _retry_interrupted(self, stop_event: threading.Event | None) -> bool:
        control = self._read_manual_control_safe()
        if self.state.yielding_after_cancel:
            return True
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
            return sorted(self.state.board_units.keys())[0]
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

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
        # The drawer can be the first frame where we recognize a different skin.
        # Update the confirmation button and the selected card together.
        st.theme = fresh.theme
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
                # Free picks and co-op late rounds may still be animating at
                # 260 ms. Give the selected tile time to become a real button.
                confirm_wait_ms=420 if st.in_promo_pick else (380 if self.state.is_coop_mode else 260),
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

    def _model_sale_slot(self, action: int, st: LiveScreenState | None = None) -> int | None:
        if self._projected_bench is None:
            return None
        return self._projected_bench.sale_slot(action - ACT_SELL_START, self.state, self.brain, st)

    def _can_execute_onnx_action(self, action: int) -> bool:
        """前置校验 ONNX 动作在当前抓包权威账本下是否可执行，避免空操作误打动作日志或触发多余截屏。"""
        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            return True
        if ACT_SELL_START <= action < ACT_SELL_START + 10:
            return self._model_sale_slot(action) is not None
        if action in (ACT_UPGRADE, ACT_REFRESH, ACT_FREEZE):
            return True
        if action in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            return bool(self.state.equip_bag) and self._pick_equip_target_cell(action) is not None
        if action == ACT_SELL_EQUIP:
            return bool(self.state.equip_bag) and geo is not None
        if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
            row, col = divmod(action - ACT_PLACE_START, BOARD_COLS)
            has_bench = any(not m.get("is_summon") for m in self.state.bench_units.values())
            return has_bench and (col, row) not in self.state.board_units and (col, row) not in self.state.summon_board_cells
        return False

    def _paid_coop_refresh(self) -> bool:
        s = self.state
        cost = s.refresh_cost if s.refresh_cost is not None else 1
        return (s.is_coop_mode and s.my_seat is not None and not s.in_promo_pick
                and s.free_refreshes == 0 and type(s.money) is int and s.money >= cost > 0)

    def _refresh_shop(self, st: LiveScreenState) -> None:
        from .refresh_recovery import button

        center = st.refresh_button_center
        if (self._paid_coop_refresh() and self.state.shop_expanded and st.shop_expanded
                and st.money == self.state.money and not st.in_promo_pick
                and not st.free_refreshes and st.refresh_cost != 0):
            # 不把过期坐标交给快捷键失败后的点击回退。
            center = button(st, self.actor)
            if center is not None:
                self.actor.refresh_shop(shop_expanded=True, button_center=center, force_pointer=True)
                return
        self.actor.refresh_shop(shop_expanded=bool(st.shop_expanded), button_center=center)

    def _execute_onnx_action(self, action: int, st: LiveScreenState, *, dry_run: bool) -> PendingReceipt | None:
        if dry_run or self.actor is None:
            return None
        geo = getattr(self.owner, "geo", None) if self.owner is not None else getattr(self.actor, "geo", None)
        w, h = st.width, st.height
        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            slot = action - ACT_BUY_START
            self._buy_shop_card_safe(slot, st, geo)
            return PendingReceipt(self.state, "buy", slot=slot)
        if ACT_SELL_START <= action < ACT_SELL_START + 10:
            slot = self._model_sale_slot(action, st)
            if slot is None:
                return None
            receipt = PendingReceipt(self.state, "sell", slot=slot, name=self.state.bench_units[slot]["name"])
            self.actor.sell_bench_unit(slot, shop_expanded=bool(st.shop_expanded))
            return receipt
        if action == ACT_UPGRADE:
            self.actor.upgrade_shop(shop_expanded=bool(st.shop_expanded), upgrade_center=st.upgrade_button_center,
                                    **({"already_pending": True} if st.upgrade_pending else {}))
            return PendingReceipt(self.state, "upgrade")
        if action == ACT_REFRESH:
            self._refresh_shop(st)
            return PendingReceipt(self.state, "refresh")
        if action == ACT_FREEZE:
            self.actor.toggle_freeze(shop_expanded=bool(st.shop_expanded), button_center=st.freeze_button_center)
            return PendingReceipt(self.state, "freeze")
        if action in (ACT_EQUIP_DPS, ACT_EQUIP_TANK):
            eq_slots = sorted(self.state.equip_bag.keys())
            cell = self._pick_equip_target_cell(action)
            if eq_slots and cell is not None:
                if self._shadow and self.state.equip_bag[eq_slots[0]].get("name") == "信标":
                    raise packet_shadow.ShadowStop("信标必须核对真实库存")
                self.actor.equip_to_board_cell(eq_slots[0], cell[0], cell[1], shop_expanded=bool(st.shop_expanded))
                return PendingReceipt.for_equip(self.state, eq_slots[0], cell, self.brain)
            return None
        if action == ACT_SELL_EQUIP:
            eq_slots = sorted(self.state.equip_bag.keys())
            if eq_slots and geo is not None:
                pt = geo.equip_slot_point(eq_slots[0], w, h, shop_expanded=bool(st.shop_expanded))
                drop = geo.sell_drop_zone(w, h, self._actor_scale())
                self.actor.drag_with_hold(pt, drop, label=f"售出装备#{eq_slots[0]}")
                return PendingReceipt(self.state, "sell_equip", slot=eq_slots[0])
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

    def _can_execute_packet_command(self, st, cfg, control) -> bool:
        """抓包快速通道原生执行主动指令的准入条件（支持纯抓包模式与单回合模式，无需 OCR 上下文）。"""
        from .strategy_skills import SKILLS, CommandToken, selected_strategy, usable

        p = self.state
        if (self._shadow is not None or self.actor is None or self.owner is None
                or cfg.get("mode", "auto") not in ("auto", "single") or cfg.get("dry_run")
                or not p.own_command() or not p.roster_known or not p.is_rest_phase or p.is_spectating
                or p.is_ready or p.is_battle or p.decision_active or p.is_question_round or p.in_promo_pick
                or not p.round_num or p.round_num != st.round_num or p.strategy_command_round not in (None, p.round_num)
                or control.get("paused") or control.get("pending_commands")
                or control.get("control_unavailable") or any(self._held_for_turn())
                or getattr(self.owner, "_override_locked_fields", None)
                or getattr(self.brain, "_override_locked_fields", None)):
            return False
        match = getattr(self.owner, "match_strategy_id", "")
        sid = selected_strategy(match, p)
        spec = SKILLS.get(sid)
        if not spec or sid == "band_protect" or p.round_num < spec.first_round:
            return False
        rule_fallback = bool(control.get("auto_commander_skill", False))
        if not rule_fallback and sid != "band_gain":
            return False
        before = CommandToken.read(p, st.round_num)
        if not before or before.strategy != sid or before.left is None or before.left <= 0 or not usable(p):
            return False
        if sid == "band_gain":
            return p.strategy_skill_ready is True
        return True

    def _can_review_command(self, st, cfg, control) -> bool:
        """仅本人的自动休整期允许交给识图通道复核。此处从不发触控。"""
        from .strategy_skills import SKILLS, selected_strategy, usable

        p = self.state
        if (self._receipt_context is None or cfg.get("mode", "auto") != "auto" or cfg.get("dry_run")
                or not p.own_command() or not p.roster_known or not p.is_rest_phase or p.is_spectating
                or p.is_ready or p.is_battle or p.decision_active or p.is_question_round or p.in_promo_pick
                or not p.round_num or p.round_num != st.round_num or p.strategy_command_round not in (None, p.round_num)
                or control.get("paused") or control.get("pending_commands")
                or control.get("control_unavailable") or any(self._held_for_turn())
                or getattr(self.owner, "_override_locked_fields", None)
                or getattr(self.brain, "_override_locked_fields", None)):
            return False
        match = getattr(self.owner, "match_strategy_id", "")
        sid = selected_strategy(match, p)
        spec = SKILLS.get(sid)
        if not spec or sid == "band_protect" or p.round_num < spec.first_round:
            return False
        rule_fallback = bool(control.get("auto_commander_skill", False))
        # 纯规则兜底默认关闭：非模型原生策略技能（目前仅 band_gain 铃兰原生支持）不再退回 OCR 复核。
        if not rule_fallback and sid != "band_gain":
            return False
        if p.strategy_command_round is None:
            # 单人仅收到策略编号时，必须再由 OCR 确认图标；不能继承旧指令。
            return bool(not p.is_coop_mode and match == p.strategy_id == sid and not p.strategy_command_id)
        if p.strategy_command_left is None:
            return not p.strategy_command_limit and spec.availability in ("COOLDOWN", "DEFAULT")
        if p.strategy_command_left <= 0:
            return False
        if sid == "band_gain":
            return p.strategy_skill_ready is True and usable(p)
        return True

    def _needs_command_review(self, st, kind: str, seat=None, choice=None, blocked=(), *, control=None) -> bool:
        from .commander_skills import NoTargetSkillTracker, evaluate_no_target_command, paid_refresh_requested
        from .skill_targets import choose_drag_target, drag_window, replaced_by_bond
        from .strategy_skills import SKILLS, selected_strategy

        p = self.state
        sid = selected_strategy(getattr(self.owner, "match_strategy_id", ""), p)
        spec = SKILLS.get(sid)
        if not spec:
            return False
        if sid == "band_gain" and kind == "strategy_skill":
            return True
        mc = control if isinstance(control, dict) else (
            self.owner.read_manual_control() if self.owner is not None and hasattr(self.owner, "read_manual_control") else {}
        )
        if not mc.get("auto_commander_skill", False):
            return False
        q = getattr(seat, "state", {}) or {}
        catalog = getattr(getattr(self.brain, "env", None), "catalog", None)
        if replaced_by_bond(sid, q, catalog):
            return False
        # 只预判是否需要切换通道，不能消耗次数，也不向识图传递旧目标。
        tracker = copy(getattr(self.owner, "_no_target_skill_tracker", None)) or NoTargetSkillTracker()
        token = self.owner._state_round_token(st)
        tracker.bind(sid)
        tracker.sync_round(token)
        free = 0 if st.hand_full else max(0, 10 - len(p.bench_units))
        cost = p.strategy_command_cost if p.strategy_command_cost_known else None
        if spec.interaction == "drag_target":
            if (not drag_window(sid, kind) or st.money is None or st.money < (spec.cost if cost is None else cost)
                    or not tracker.drag_available(spec, st.round_num, p.strategy_command_id, p.strategy_command_left)):
                return False
            st_target = (
                self._state_for_alphaark_observe(st)
                if spec.target_scope in ("shop_char", "shop_equip") and p.roster_known
                else st
            )
            return choose_drag_target(
                spec, seat=seat, st=st_target, catalog=catalog, tracker=tracker, kind=kind,
                hand_free=free, sale_uid=(getattr(choice, "raw", None) or {}).get("uid"), blocked=blocked, packet=p,
            ) is not None
        return evaluate_no_target_command(
            sid, round_num=st.round_num, round_token=token, tracker=tracker,
            funds=st.money, shop_level=st.level, shop_cards=st.shop_cards,
            hand_free=free, board_count=len(p.board_units), command_id=p.strategy_command_id,
            packet_left=p.strategy_command_left, packet_cost=cost, hud_ready=True,
            want_refresh=kind in ("end", "refresh"), paid_refresh=paid_refresh_requested(st, kind, q, p),
        ).should_use

    def _try_packet_commander_skill(
        self,
        st: LiveScreenState,
        kind: str,
        seat: Any,
        choice: Any,
        blocked: set[Any],
        *,
        control: dict[str, Any] | None = None,
        dry_run: bool,
        on_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, str]:
        """在抓包权威同步状态下直接执行点击型与滑动目标型主动策略技能，避免整回合退回 OCR。

        返回 `(status, label)`：
          - `("ok", label)`: 手势已发送并收到服务端 `CommandToken` 消耗回执，留在抓包快速通道继续决策；
          - `("retry", "")`: 准备镜头期间报文已变化，未发送手势，按最新状态重新决策；
          - `("phase_changed", "")`: 等待回执期间回合/阶段变化；
          - `("paused", "")`: 人工接管或停止信号中断；
          - `("degrade", "")`: 不满足抓包直发前提或回执超时，无损交由原有 `commander_review` OCR 兜底。
        """
        from .commander_skills import (
            CLICK_NO_TARGET_BANDS,
            NoTargetSkillTracker,
            evaluate_no_target_command,
            paid_refresh_requested,
        )
        from .skill_targets import REPLACES_SALE, SHOP_CHANGES, choose_drag_target, drag_window, replaced_by_bond
        from .strategy_skills import CommandToken, SKILLS, perform, selected_strategy, usable

        if dry_run or self.actor is None or self.owner is None or self._shadow is not None:
            return "degrade", ""
        p = self.state
        if (not p.roster_known or not p.is_rest_phase or p.is_spectating or p.is_battle
                or p.is_ready or p.in_promo_pick or p.decision_active or p.is_question_round
                or p.round_num != st.round_num):
            return "degrade", ""
        sid = selected_strategy(getattr(self.owner, "match_strategy_id", ""), p)
        spec = SKILLS.get(sid)
        if not spec or sid == "band_protect":
            return "degrade", ""
        model_native = sid == "band_gain" and kind == "strategy_skill"
        mc = control if isinstance(control, dict) else (
            self.owner.read_manual_control()
            if hasattr(self.owner, "read_manual_control") else {}
        )
        if not model_native and not mc.get("auto_commander_skill", False):
            return "degrade", ""

        before = CommandToken.read(p, st.round_num)
        if not before or before.strategy != sid or before.left is None or before.left <= 0 or not usable(p):
            return "degrade", ""
        token = self.owner._state_round_token(st)
        if not token:
            return "degrade", ""
        q = getattr(seat, "state", {}) or {}
        catalog = getattr(getattr(self.brain, "env", None), "catalog", None)
        if not model_native and replaced_by_bond(sid, q, catalog):
            return "degrade", ""

        tracker = getattr(self.owner, "_no_target_skill_tracker", None)
        if not isinstance(tracker, NoTargetSkillTracker):
            tracker = NoTargetSkillTracker()
            self.owner._no_target_skill_tracker = tracker
        tracker.bind(sid)
        tracker.sync_round(token)
        free = 0 if st.hand_full else max(0, 10 - len(p.bench_units))
        cost_pkt = p.strategy_command_cost if p.strategy_command_cost_known else None
        cost = spec.cost if cost_pkt is None else cost_pkt
        if st.money is None or st.money < cost or cost < 0:
            return "degrade", ""

        target: dict[str, Any] | None = None
        need_shop_view: bool | None = None
        shop_kind = "buy"
        click_dec = None

        if spec.interaction == "click":
            if sid not in CLICK_NO_TARGET_BANDS:
                return "degrade", ""
            if ACT_REFRESH in blocked and sid in ("band_yan", "band_support", "band_high", "band_price", "band_equipment"):
                return "degrade", ""
            shop_cards = getattr(st, "shop_cards", None)
            uncertain = getattr(st, "uncertain_shop_slots", None)
            if uncertain and shop_cards:
                shop_cards = {slot: card for slot, card in shop_cards.items() if slot not in uncertain}
            click_dec = evaluate_no_target_command(
                sid, round_num=st.round_num, round_token=token, tracker=tracker,
                funds=st.money, shop_level=st.level, shop_cards=shop_cards,
                hand_free=free, board_count=len(p.board_units), command_id=before.cmd_id,
                packet_left=before.left, packet_cost=cost_pkt, hud_ready=True,
                want_refresh=kind in ("end", "refresh"),
                paid_refresh=paid_refresh_requested(st, kind, q, p),
            )
            if not click_dec.should_use:
                return "degrade", ""
        elif spec.interaction == "drag_target":
            if model_native:
                target_uid = (getattr(choice, "raw", None) or {}).get("target_uid")
                if type(target_uid) is not int or seat is None:
                    return "degrade", ""
                if hasattr(seat, "identity"):
                    try:
                        target = seat.identity(target_uid)
                    except (KeyError, ValueError, TypeError):
                        return "degrade", ""
                else:
                    target = (getattr(seat, "pieces", None) or {}).get(target_uid)
                if not isinstance(target, dict):
                    return "degrade", ""
            else:
                if sid in REPLACES_SALE and ("sell" in blocked or ACT_REFRESH in blocked):
                    return "degrade", ""
                if (not drag_window(sid, kind)
                        or not tracker.drag_available(spec, st.round_num, before.cmd_id, before.left)):
                    return "degrade", ""
                sale_uid = (getattr(choice, "raw", None) or {}).get("uid")
                st_target = (
                    self._state_for_alphaark_observe(st)
                    if spec.target_scope in ("shop_char", "shop_equip") and p.roster_known
                    else st
                )
                target = choose_drag_target(
                    spec, seat=seat, st=st_target, catalog=catalog, tracker=tracker, kind=kind,
                    hand_free=free, sale_uid=sale_uid, blocked=blocked, packet=p,
                )
                if not isinstance(target, dict):
                    return "degrade", ""

            # 在抓包权威名册/商店/棋盘上二次核验落点，防精锐/持装/召唤物/存疑格/已购槽误操作。
            destructive = sid in REPLACES_SALE
            if "cell" in target:
                cell = tuple(target["cell"])
                unit = p.board_units.get(cell)
                has_equip = bool(
                    isinstance(unit, dict)
                    and (unit.get("equips") or unit.get("equip_items") or unit.get("items"))
                )
                if (cell in p.summon_board_cells or not isinstance(unit, dict)
                        or unit.get("uncertain")
                        or (destructive and (unit.get("elite") or has_equip))):
                    return "degrade", ""
            elif "slot" in target:
                slot = int(target["slot"])
                unit = p.bench_units.get(slot)
                bench_summons = getattr(p, "bench_summon_slots", ()) or ()
                has_equip = bool(
                    isinstance(unit, dict)
                    and (unit.get("equips") or unit.get("equip_items") or unit.get("items"))
                )
                if (slot in bench_summons or not isinstance(unit, dict)
                        or unit.get("is_summon") or unit.get("uncertain")
                        or (destructive and (unit.get("elite") or has_equip))):
                    return "degrade", ""
            elif "shop_slot" in target:
                shop_slot = int(target["shop_slot"])
                card = p.shop_cards.get(shop_slot)
                expected_kind = "operator" if spec.target_scope == "shop_char" else "equipment"
                if (not isinstance(card, dict) or card.get("bought") or card.get("uncertain")
                        or card.get("kind") != expected_kind):
                    return "degrade", ""
            elif "tile" in target:
                tile = tuple(target["tile"])
                if tile in p.board_units or tile in p.summon_board_cells or tile in tracker.acted_tiles:
                    return "degrade", ""
            else:
                return "degrade", ""

            if spec.collapse_shop_before_act:
                need_shop_view = False
                shop_kind = "sell" if destructive else "board"
            elif spec.target_scope in ("shop_char", "shop_equip"):
                need_shop_view = True
                shop_kind = "buy"
        else:
            return "degrade", ""

        if need_shop_view is not None:
            if not self._prepare_live_action_view(
                st, on_status=on_status, stop_event=stop_event, shop=need_shop_view, shop_kind=shop_kind,
            ):
                if self._retry_interrupted(stop_event):
                    return "paused", ""
                return "retry", ""
            if CommandToken.read(p, st.round_num) != before:
                return "retry", ""
            if isinstance(target, dict) and "shop_slot" in target:
                shop_slot = int(target["shop_slot"])
                card = p.shop_cards.get(shop_slot)
                expected_kind = "operator" if spec.target_scope == "shop_char" else "equipment"
                if (not isinstance(card, dict) or card.get("bought") or card.get("uncertain")
                        or card.get("kind") != expected_kind):
                    return "retry", ""
                live_theme = str(p.theme or target.get("theme") or "terminal")
                if live_theme in ("terminal", "closure", "ursus") and live_theme != target.get("theme"):
                    target = {**target, "theme": live_theme}
        elif self._requires_live_camera():
            animation = self._boss_animation
            if (animation and (animation[2] == "equip" or p.is_coop_mode)
                    and animation[:2] == (p.match_epoch, p.round_num)):
                remaining = animation[3] - time.monotonic()
                if remaining > 0:
                    if stop_event is not None:
                        if stop_event.wait(remaining):
                            return "paused", ""
                    else:
                        time.sleep(remaining)
            self._dismiss_live_detail_if_open(st, on_status=on_status)
            for ev in self.source.poll_events(timeout=0.0):
                if ev.seq > p.last_seq:
                    self._consume_events([ev])
            if self._retry_interrupted(stop_event):
                return "paused", ""
            if (p.match_epoch != before.epoch or p.my_seat != before.seat
                    or p.round_num != before.round_num or p.is_battle or p.is_ready or p.is_spectating):
                return "phase_changed", ""
            if CommandToken.read(p, st.round_num) != before or not usable(p):
                return "retry", ""

        if self._retry_interrupted(stop_event):
            return "paused", ""
        if self._check_source_unreadable() is not None:
            return "degrade", ""
        check_auto = getattr(self.owner, "_check_auto_input", None)
        if callable(check_auto):
            check_auto(None if model_native else "auto_commander_skill")

        before_board = deepcopy(p.board_units)
        before_bench = deepcopy(p.bench_units)
        before_equip_bag = deepcopy(p.equip_bag)
        before_shop_cards = deepcopy(p.shop_cards)
        before_board_eids = dict(p.board_entity_ids)
        before_bench_eids = dict(p.bench_entity_ids)
        before_promo = bool(p.in_promo_pick)
        prev_seq = p.last_seq
        expects_shop_change = (
            sid in SHOP_CHANGES
            or bool(click_dec and click_dec.refreshes_shop)
            or (spec.interaction == "click" and sid in ("band_yan", "band_support", "band_high", "band_price"))
        )
        expects_shop_and_bench = spec.interaction == "click" and sid in ("band_rich", "band_closeout")
        target_name = str((target or {}).get("name") or "")
        if target_name:
            target_desc = target_name
        elif isinstance(target, dict) and "tile" in target:
            tx, ty = target["tile"]
            target_desc = f"格子({tx}, {ty})"
        elif isinstance(target, dict) and "shop_slot" in target:
            target_desc = f"商店#{target['shop_slot']}"
        else:
            target_desc = ""

        # 先用演练校验目标合法性，确认真正会发送手势后再扣本地预算，避免未发触控却污染 tracker。
        if not perform(self.actor, spec, target, expanded=bool(p.shop_expanded), preview=True):
            return "degrade", ""
        # 按已发送手势先扣减本地预算，即使回执迟到也绝不重复施放单局限次或移除类指令。
        tracker.record_attempt(token, packet_left=before.left)
        if not perform(self.actor, spec, target, expanded=bool(p.shop_expanded)):
            return "degrade", ""
        if need_shop_view is not None:
            p.shop_expanded = bool(need_shop_view)

        # 等待服务端回执确认指令消耗，并留 0.35s 吸收同批次下发的商店/名册/三连尾包（不因仅扣费而提前退出）。
        timeout_sec = max(float(self.ack_timeout_sec), 2.5)
        deadline = time.monotonic() + timeout_sec
        cmd_confirmed_at: float | None = None
        cmd_confirmed = before.confirmed(p)
        state_changed = False

        def _check_state_changed() -> bool:
            if bool(p.in_promo_pick) != before_promo:
                return True
            if expects_shop_and_bench:
                return p.shop_cards != before_shop_cards and (
                    p.bench_units != before_bench or p.bench_entity_ids != before_bench_eids
                )
            if expects_shop_change:
                return p.shop_cards != before_shop_cards
            return (
                p.board_units != before_board
                or p.bench_units != before_bench
                or p.equip_bag != before_equip_bag
                or p.board_entity_ids != before_board_eids
                or p.bench_entity_ids != before_bench_eids
            )

        if cmd_confirmed:
            cmd_confirmed_at = time.monotonic()
            state_changed = _check_state_changed()

        while True:
            if cmd_confirmed and (state_changed or time.monotonic() - (cmd_confirmed_at or 0.0) >= 0.35):
                break
            if stop_event is not None and stop_event.is_set():
                self.trace.degraded_reason = "manual_paused"
                return "paused", ""
            if self._check_source_unreadable() is not None:
                return "degrade", ""
            events = self.source.poll_events(timeout=0.0)
            for ev in events:
                if ev.seq <= max(prev_seq, p.last_seq):
                    continue
                if (ev.payload or {}).get("restored_from_cache"):
                    p.last_seq = ev.seq
                    continue
                self._consume_events([ev])
            if (p.match_epoch != before.epoch or p.my_seat != before.seat
                    or p.round_num != before.round_num or p.is_battle or p.is_ready or p.is_spectating):
                return "phase_changed", ""
            if not cmd_confirmed and before.confirmed(p):
                cmd_confirmed = True
                cmd_confirmed_at = time.monotonic()
            if cmd_confirmed:
                state_changed = _check_state_changed()
                if state_changed:
                    break
            now = time.monotonic()
            if now >= deadline:
                break
            wait_end = min(deadline, (cmd_confirmed_at + 0.35) if cmd_confirmed_at is not None else deadline)
            step_sleep = min(float(self.poll_interval_sec), max(0.01, wait_end - now))
            if stop_event is not None:
                if stop_event.wait(step_sleep):
                    self.trace.degraded_reason = "manual_paused"
                    return "paused", ""
            else:
                time.sleep(step_sleep)

        if not cmd_confirmed:
            if on_status:
                action_desc = f"滑动至「{target_desc}」" if target is not None else "点击施放"
                on_status(
                    f"[抓包主动指令] R{before.round_num} {spec.commander}「{spec.display_name}」"
                    f"{action_desc}未收到消耗回执，转入画面复核"
                )
            return "degrade", ""

        tracker.record_success(token, st.round_num)
        if target is not None and "tile" in target:
            tile_xy = tuple(target["tile"])
            tracker.acted_tiles += (tile_xy,)
            if sid == "band_treasure":
                tracker.treasures += (tile_xy,)
        if self.brain is not None:
            if spec.interaction == "click" and sid in ("band_yan", "band_support", "band_high"):
                if hasattr(self.brain, "record"):
                    self.brain.record("refresh")
            elif target is not None and sid in REPLACES_SALE and "uid" in target:
                if hasattr(self.brain, "record"):
                    self.brain.record("sell" if sid == "band_sell" else "strategy_skill", uid=target["uid"])
            elif model_native and (p.strategy_command_left is None or p.strategy_command_left <= 0):
                self.brain._strategy_skill_blocked_round = st.round_num
        self.trace.actions_executed += 1

        if spec.interaction == "click":
            label = f"主动指令·{spec.commander}「{spec.display_name}」"
            reason = f" · {click_dec.reason}" if click_dec and click_dec.reason else ""
            if on_status:
                on_status(
                    f"[抓包主动指令] R{before.round_num} {spec.commander}「{spec.display_name}」"
                    f"点击已确认消耗{reason}（保持抓包快速通道）"
                )
            return "ok", label

        new_name = ""
        if target is not None and sid in REPLACES_SALE:
            if "slot" in target:
                slot = int(target["slot"])
                cur = p.bench_units.get(slot)
                if isinstance(cur, dict) and (
                    cur.get("name") != target_name or p.bench_entity_ids.get(slot) != before_bench_eids.get(slot)
                ):
                    new_name = str(cur.get("name") or "")
            elif "cell" in target:
                for s_idx, cur in p.bench_units.items():
                    if not isinstance(cur, dict):
                        continue
                    if s_idx not in before_bench or p.bench_entity_ids.get(s_idx) != before_bench_eids.get(s_idx):
                        new_name = str(cur.get("name") or "")
                        break
        arrow = f"→「{new_name}」" if new_name else ""
        label = f"主动指令·{spec.commander}「{spec.display_name}」→「{target_desc}」{arrow}"
        if on_status:
            on_status(
                f"[抓包主动指令] R{before.round_num} {spec.commander}「{spec.display_name}」"
                f"滑动至「{target_desc}」{arrow}，已确认消耗（保持抓包快速通道）"
            )
        return "ok", label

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
            self._buy_shop_card_safe(int(slot), st, geo)
            return True, PendingReceipt(self.state, "buy", slot=int(slot))

        if kind in ("level", "upgrade"):
            self.actor.upgrade_shop(shop_expanded=bool(st.shop_expanded), upgrade_center=st.upgrade_button_center,
                                    **({"already_pending": True} if st.upgrade_pending else {}))
            return True, PendingReceipt(self.state, "upgrade")

        if kind == "refresh":
            self._refresh_shop(st)
            return True, PendingReceipt(self.state, "refresh")

        if kind == "freeze":
            self.actor.toggle_freeze(shop_expanded=bool(st.shop_expanded), button_center=st.freeze_button_center)
            return True, PendingReceipt(self.state, "freeze")

        if kind == "sell":
            ident = self._resolve_alphaark_seat_identity(seat, raw.get("uid")) or raw
            if "slot" in ident and ident["slot"] is not None:
                slot = int(ident["slot"])
                if sale_entity(self.state, slot=slot, name=ident.get("name")) is None:
                    return False, None
                receipt = PendingReceipt(self.state, "sell", slot=slot)
                self.actor.sell_bench_unit(slot, shop_expanded=bool(st.shop_expanded))
                return True, receipt
            if "cell" in ident and ident["cell"] is not None:
                col, row = int(ident["cell"][0]), int(ident["cell"][1])
                if sale_entity(self.state, origin=(col, row), name=ident.get("name")) is None:
                    return False, None
                receipt = PendingReceipt(self.state, "sell", origin=(col, row))
                self.actor.sell_board_unit(col, row, shop_expanded=bool(st.shop_expanded))
                return True, receipt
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
            if cell is None and self.brain is not None and seat is not None and raw.get("uid") is not None:
                try:
                    ctl = getattr(seat, "layout_control", None)
                    if (
                        ctl is not None
                        and hasattr(ctl, "defer_placement_enabled")
                        and ctl.defer_placement_enabled()
                        and hasattr(self.brain, "_quick_field_placement")
                    ):
                        plan = self.brain._quick_field_placement(seat, raw["uid"])
                    elif hasattr(self.brain, "layout"):
                        plan = self.brain.layout(seat, raw["uid"])["plan"][0]
                    else:
                        plan = None
                    if isinstance(plan, dict):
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
            if self._shadow and self.state.equip_bag.get(int(eq_slot), {}).get("name") == "信标":
                raise packet_shadow.ShadowStop("信标必须核对真实库存")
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
            return True, PendingReceipt.for_equip(self.state, int(eq_slot), recipient, self.brain)

        return False, None


    def _sell_new_muelsyse(self, purchase, st, actions, *, stop_event, on_status, pause_on_timeout,
                           manual_offer=None):
        """一次已确认的购买只跟随一次出售，不经过下一次模型排序。"""
        if (purchase.kind != "buy" or purchase.rejected or purchase.auto_sale_attempted
                or self.actor is None or self.actor.dry_run):
            return None
        card = purchase.shop.get(purchase.slot) or {}
        name = card.get("name")
        if card.get("kind") != "operator" or not muelsyse.matches(name, card, self.state.stand_in_map):
            return None

        def allowed():
            if self._retry_interrupted(stop_event):
                return False
            control = self._read_manual_control_safe()
            if manual_offer is not None and (self._queued_reward is not manual_offer
                                              or not manual_offer.allowed(control)
                                              or not manual_offer.current(self.state)):
                return False
            return muelsyse.enabled(control) and not (
                {"bench", "money"} & set(getattr(self.brain, "_override_locked_fields", ()) or ())
            )

        if not allowed():
            return None
        if self.state.bench_units == purchase.bench and not purchase.interrupted(self.state):
            # 部分来源先发成交 ACK，随后才发整备区增量。仅等待这张牌的库存，绝不重买。
            self._wait_for_ack_or_delta(self.state.last_seq, purchase, stop_event=stop_event, timeout=.45)
            if not allowed() or purchase.interrupted(self.state):
                return None
            st = self.project_to_controller(phase="买后即卖核对新增格", save_snapshot=True, refresh_advisor=True)
        target = muelsyse.packet_target(purchase, self.state)
        if target is None:
            if on_status:
                on_status(f"[买后即卖] 「{name}」未确认唯一新增的普通整备干员，保留原阵容")
            return None
        slot, name, _ = target
        # 收起商店可能同时收到合成或换回合消息，切镜后再次核对原位和实体编号。
        if (not self._prepare_live_action_view(st, on_status=on_status, stop_event=stop_event)
                or not allowed() or muelsyse.packet_target(purchase, self.state) != target):
            if on_status:
                on_status("[买后即卖] 画面、整备格或托管设置已变化，未卖出")
            return None
        label = muelsyse.label(slot, name)
        receipt = PendingReceipt(self.state, "sell", slot=slot, name=name)
        prev_seq = self.state.last_seq
        # 买后即卖必须另有真实离场和回款，不能用推演确认。
        receipt.require_personal_sale = True
        purchase.auto_sale_attempted = True
        if manual_offer is not None:
            self._queued_reward = None
        self.actor.sell_bench_unit(slot, shop_expanded=bool(st.shop_expanded))
        if on_status:
            on_status(f"[抓包动作] R{st.round_num} {label}")
        actions.append(label)
        self.trace.actions_executed += 1
        ok, paused = self._settle_action(
            prev_seq, label, None, retries=0, pause_on_timeout=pause_on_timeout,
            on_status=on_status, stop_event=stop_event, live_state=st, receipt=receipt,
        )
        if ok and (slot in self.state.bench_units or not receipt.sale_departed(self.state)
                   or self.state.money != receipt.money + 1
                   or (manual_offer is not None and not manual_offer.sale_confirmed(
                       self._last_confirmed_inventory, self.state, prev_seq))):
            # 同批次后续同步可能推翻早到的回执，记账前再核对离场和缪尔赛思的 1 金回款。
            self.trace.degraded_reason = self.trace.degraded_reason or "ack_timeout"
            ok = False
        if ok:
            self._record_boss_animation(receipt)
            if getattr(self.brain, "is_alphaark", False):
                self.brain.record("sell", uid=100 + slot)
            if on_status:
                on_status(f"[买后即卖确认] 整备 #{slot}「{name}」已离场")
        return ok, paused

    def _sell_reviewed_muelsyse(self, purchase, actions, *, stop_event, on_status):
        """回执缺失但同一笔购物已查名。沿用该详情，真实账本仍由后续抓包或识图刷新。"""
        from .packet_ocr_review import shop_snapshot_current

        target, detail = purchase.ocr_arrival
        purchase.ocr_arrival = None
        card = purchase.shop.get(purchase.slot) or {}
        if (purchase.kind != "buy" or purchase.auto_sale_attempted or card.get("kind") != "operator"
                or not isinstance(target.position, int) or target.name != card.get("name")
                or not muelsyse.matches(target.name, card, self.state.stand_in_map)
                or any(unit.get("name") == target.name
                       for unit in (*purchase.bench.values(), *purchase.board.values()))
                or {"bench", "money"} & set(getattr(self.brain, "_override_locked_fields", ()) or ())):
            return

        def current():
            return (not (stop_event and stop_event.is_set()) and not self.state.is_spectating
                    and not self.state.decision_active and self.state.my_seat == purchase.seat
                    and shop_snapshot_current(purchase, self.state))

        def capture():
            job = self.actor.ctrl.post_screencap().wait()
            self.trace.ocr_calls += 1
            return job.get() if job.succeeded else None

        purchase.auto_sale_attempted = True
        count = len(actions)
        muelsyse.sell_from_screen(
            self.owner, self._receipt_context, self.actor, capture, name=target.name,
            slot=target.position, before=purchase.bench, money=target.money, turn=purchase.round,
            actions=actions, log=on_status or (lambda _: None), can_touch=current, verified_detail=detail,
        )
        self.trace.actions_executed += len(actions) - count

    def _record_alphaark_receipt(self, choice: Any, receipt: PendingReceipt) -> None:
        """Commit one logical action, even if a second gesture was necessary."""
        raw = getattr(choice, "raw", {}) or {}
        if receipt.kind == "buy":
            if hasattr(self.brain, "apply_shadow_action"):
                self.brain.apply_shadow_action(ACT_BUY_START + receipt.slot)
            if getattr(self.owner, "match_strategy_id", None) == "band_ursus" and not receipt.promo:
                from .commander_skills import record_ursus_purchase
                card = receipt.shop.get(receipt.slot) or {}
                if (card.get("kind") == "operator" and not card.get("uncertain") and not card.get("bought")
                        and card.get("price") != 0):
                    record_ursus_purchase(self.owner, self.brain, card.get("canonical_name") or card.get("name"))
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
        aa_rejected_equips: set[tuple[int, int | None]],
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
            if slot is not None and raw.get("target") is not None:
                aa_rejected_equips.add((int(slot), int(raw["target"])))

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
        self._publish_hand_advice()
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
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[LiveScreenState, bool | None]:
        """ONNX / 规则引擎采购结束后，基于 plan_board_deployment 执行整备区干员部署；若目标格被可挪动干员占据则先让格到空位。"""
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
            # the same live visual review as the AlphaArk deployment path.
            if self._receipt_context is None and not self._shadow_enabled():
                return self._wait_for_ack_or_delta(seq, receipt, stop_event=stop_event)
            ok, _ = self._settle_action(
                seq, actions_log[-1], None, retries=0, pause_on_timeout=False,
                on_status=on_status, stop_event=stop_event, receipt=receipt,
            )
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

    def _probe_live_frame_ui(self, *, verify_drawer: bool = False) -> tuple[bool | None, bool | None]:
        """单帧采样，必要时核对右下角开合文字，返回 `(商店抽屉是否展开, 左侧详情面板是否打开)`。"""
        self._drawer_covered = False
        self._last_probe_cancel_btn = None
        self._shop_input_blocked = False
        self._win32_bench_frame = None
        self._shop_probe_frame = None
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
            # 先测边框，再用对应缩放判断就绪和抽屉。避免错误的初值让校准帧自身被淘汰。
            detected = None
            geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
            if (self.state.theme == "terminal" and not self.state.in_promo_pick
                    and hasattr(geo, "resolve_viewport") and self._requires_live_camera()):
                detected = classic_shop.panel_scale(img, geo)
                if detected is not None:
                    k_val = detected
            shop_exp: bool | None = None
            if hasattr(vis, "is_shop_expanded_fast"):
                sample = vis.is_shop_expanded_fast(img, k=k_val)
                shop_exp = None if sample is None else bool(sample)
            detail_open: bool | None = None
            if hasattr(vis, "has_detail_panel"):
                detail_open = bool(vis.has_detail_panel(img))
            if self._requires_live_camera():
                self._shop_input_blocked = bool(
                    detail_open or img.shape[:2] != (actor.h, actor.w)
                    or not vis.has_ready_button_fast(img, k_val)
                    or (not self.state.in_promo_pick and vis._has_free_pick_prices(img))
                )
            if (verify_drawer and self._receipt_context is not None
                    and not self._shop_input_blocked and not self.state.in_promo_pick
                    and self.state.theme == "closure"):
                shop_exp = closure_drawer_observation(vis, self._receipt_context, img, shop_exp, self.trace)
                if shop_exp is None:
                    return None, detail_open
            # 售出时回收区会替代右下角商店。已见过经典面板才要求同轮再现边框，
            # 避免把整备区卡框误判为商店展开。其他主题和免费选卡不依赖此标记。
            if (self.state.theme == "terminal" and not self.state.in_promo_pick and not detail_open
                    and self.state.round_num and self._requires_live_camera() and not self._shop_input_blocked):
                key = (self.state.match_epoch, self.state.round_num, self.state.my_seat)
                geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
                if geo is not None and hasattr(geo, "resolve_viewport"):
                    if detected is not None:
                        self._classic_drawer_turn = key
                    elif not self.state.shop_expanded and self._classic_drawer_turn == key:
                        self._drawer_covered = True
                        return None, None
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
                if not self._shop_input_blocked:
                    self._sync_live_theme_from_image(img, vis)
                geo = getattr(owner, "geo", None) or getattr(actor, "geo", None)
                if geo is not None and hasattr(geo, "update_viewport_from_image"):
                    try:
                        if self.state.theme == "terminal" and not self.state.in_promo_pick:
                            detected = detected or classic_shop.panel_scale(img, geo)
                            if detected is not None and not self._shop_input_blocked:
                                if self._actor_scale() != detected:
                                    self._viewport_synced_round = None
                                actor.k = k_val = detected
                                self._detected_ui_scale = (int(self.state.match_epoch), float(detected))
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
            if (shop_exp is True and detail_open is False and not self._shop_input_blocked
                    and self.state.theme == "terminal" and not self.state.in_promo_pick):
                self._shop_probe_frame = img
            if (shop_exp is True and detail_open is False
                    and (getattr(actor, "win32_seize", False) is True or getattr(actor, "is_win32_background", False) is True)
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
        """用于切换商店或拖动的镜头采样，详情检查无需重复查字。"""
        if pc_closure_camera(self.actor):
            shop_exp, _detail_open = self._probe_live_frame_ui(verify_drawer=True)
        else:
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

    def _drawer_for_input(self, stop_event, *, still_current=None) -> bool | None:
        """双向变化要复核，PC 可露希尔 90% 还须排除连续拖动前的假收起。"""
        previous = self._probe_live_shop_expanded()
        covered = self._drawer_covered
        verify_closed = (previous is False and pc_closure_camera(getattr(self, "actor", None))
                         and self.state.theme == "closure" and not self.state.in_promo_pick)
        if not covered and (previous is None or not self._requires_live_camera()
                            or (previous == self.state.shop_expanded and not verify_closed)):
            return previous
        # 遮挡消退后要求两帧一致。无明确遮挡却两帧冲突时，丢弃旧决策。
        for _ in range(5 if covered else 1):
            if self._retry_interrupted(stop_event):
                return None
            if stop_event is not None:
                if stop_event.wait(.08):
                    return None
            else:
                time.sleep(.08)
            if self._retry_interrupted(stop_event):
                return None
            result = self._probe_live_shop_expanded()
            if result is not None and previous is result:
                if self._retry_interrupted(stop_event) or (still_current is not None and not still_current()):
                    return None
                return result
            if result is None and not self._drawer_covered:
                return None
            previous = result
        return None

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
        still_current: Callable[[], bool] | None = None,
    ) -> bool:
        """Close once per open drawer. Never choose a drag origin from the requested state."""
        if self._retry_interrupted(stop_event):
            return False
        expanded = self._drawer_for_input(stop_event, still_current=still_current)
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

    def _record_coop_shop(self, receipt: PendingReceipt) -> None:
        p = self.state
        if (receipt.kind in ("buy", "refresh") and p.is_coop_mode and receipt.seat is not None
                and receipt.round and receipt.mode_id == p.mode_id and not receipt.interrupted(p)
                and not receipt.promo and not p.in_promo_pick and not receipt.rejected
                and not receipt.reviewed_free_roll
                and (receipt.kind == "buy" or (not receipt.free and receipt.refresh_cost != 0))):
            self._coop_shop_at = (receipt.epoch, receipt.round, receipt.seat, receipt.mode_id, time.monotonic())

    def _record_boss_animation(self, receipt: PendingReceipt) -> None:
        """Account for a drawer or equipment animation only until its deadline."""
        self._boss_animation = None
        self._solo_roll = None
        self._solo_worn_at = None
        # An actual bench attachment can leave the detail camera moving after
        # the server has acknowledged it. Exclude consumed and returned items.
        p = self.state
        pos = getattr(receipt, "recipient", None)
        if (receipt.kind == "equip" and type(pos) is int and not p.is_coop_mode
                and str(p.mode_id or "").startswith("mode_single_") and p.my_seat is not None
                and getattr(self.brain, "variant", None) in ("uabq_gf_split", "uabq_gf_v07_exp")
                and not receipt.interrupted(p) and not p.in_promo_pick and not receipt.promo
                and p.bench_entity_ids.get(pos) and p.bench_entity_ids[pos] == receipt.bench_entity_ids.get(pos)):
            name = receipt.bag.get(receipt.slot, {}).get("name")
            before = receipt.bench.get(pos, {}).get("equips") or []
            after = p.bench_units.get(pos, {}).get("equips") or []
            if name and after.count(name) > before.count(name):
                self._solo_worn_at = (p.match_epoch, p.round_num, p.my_seat, time.monotonic())
        if (receipt.kind == "refresh" and not self.state.is_coop_mode
                and str(self.state.mode_id or "").startswith("mode_single_")
                and not receipt.interrupted(self.state)):
            self._solo_roll = (receipt.epoch, receipt.round, receipt.seat, time.monotonic())
        if receipt.kind not in ("equip", "refresh") or receipt.interrupted(self.state):
            return
        if receipt.kind == "refresh":
            if not receipt.boss_rest:
                return
        elif not (self.state.is_coop_mode or (receipt.round or 0) >= 14):
            return
        # The co-op client can confirm gear while its detail panel still covers
        # the next drag, including R1–13. Keep boss-specific geometry separate.
        seconds = .40 if receipt.kind == "refresh" else .55
        self._boss_animation = (receipt.epoch, receipt.round, receipt.kind, time.monotonic() + seconds)

    def _wait_shop_control(self, kind, opened, *, stop_event, current) -> bool:
        """A visible drawer can precede active controls. Never resend a roll or toggle."""
        p = self.state
        if kind not in ("freeze", "refresh") or p.in_promo_pick:
            return True
        coop = p.is_coop_mode
        if coop:
            if kind != "refresh":
                return True
            remaining = .18 if opened else 0.
            prior = self._coop_shop_at
            if (self._paid_coop_refresh() and prior
                    and prior[:4] == (p.match_epoch, p.round_num, p.my_seat, p.mode_id)):
                now = time.monotonic()
                deadline = max(now + remaining, prior[4] + .50)
                remaining = deadline - now
                if remaining <= 0:
                    return True
                # 只补足剩余间隔。等待中及时排空报文，不让过时的决策继续点。
                while remaining > .05:
                    if stop_event is None:
                        time.sleep(.05)
                    elif stop_event.wait(.05):
                        return False
                    if not current():
                        return False
                    remaining = min(remaining - .05, max(0., deadline - time.monotonic()))
            elif not opened:
                return True
        else:
            if (not str(p.mode_id or "").startswith("mode_single_") or p.my_seat is None
                    or getattr(self.brain, "variant", None) not in ("uabq_gf_split", "uabq_gf_v07_exp")):
                return True
            remaining = .18 if opened else 0.
            prior = self._solo_roll
            if prior and prior[:3] == (p.match_epoch, p.round_num, p.my_seat):
                remaining = max(remaining, .50 - (time.monotonic() - prior[3]))
            if remaining <= 0:
                return True
            self.trace.solo_shop_waits += 1
        if stop_event is None:
            time.sleep(remaining)
        elif stop_event.wait(remaining):
            return False
        # The caller polls again after this frame and before the only click.
        if not current() or self._probe_live_shop_expanded() is not True:
            if not coop:
                self.trace.solo_shop_cancels += 1
            return False
        return True

    def _calibrate_shop_input(self, st, kind, current, stop_event, on_status):
        if self.state.theme != "terminal" or st.in_promo_pick or not isinstance(self.actor, NativeMaaActions):
            return True
        upgrade = kind in ("level", "upgrade")
        # 普通操作复用抽屉采样。后台只给每轮首步和未校准的升本补采。
        turn = self.state.match_epoch, self.state.round_num
        if not self.actor.is_win32_background and not self.actor.win32_seize:
            return True
        if not upgrade and (not self.actor.is_win32_background or self._shop_calibration_turn == turn):
            return True
        self._shop_calibration_turn = turn
        for _ in range(2):
            if self._detected_ui_scale and self._detected_ui_scale[0] == self.state.match_epoch:
                break
            if stop_event is not None:
                if stop_event.wait(.08):
                    return False
            else:
                time.sleep(.08)
            if not current() or self._probe_live_shop_expanded() is not True:
                return False
            self._refresh_shop_targets(st)
        if not upgrade:
            return True
        img = self._shop_probe_frame
        if img is not None and self._receipt_context is not None:
            # 复用最后一次通过 HUD 门控的画面，不允许旧等级或已切场的锚点覆盖新决策。
            self.trace.ocr_calls += 1
            screen = self.owner.vision.read_state(
                self._receipt_context, img, k=self._actor_scale(), read_shop=True, controls_only=True,
                preserve_camera=True, read_covenants=False, read_hp=False)
            if (not current() or screen.is_ready or screen.is_battle or screen.in_promo_pick
                    or not screen.is_rest_phase or not screen.shop_expanded
                    or screen.round_num not in (None, st.round_num)
                    or (not screen.upgrade_pending and screen.level not in (None, st.level))):
                return False
            point = screen.upgrade_button_center
            if point:
                x, y = point
                level = st.level or 1
                width = self.state.shop_capacity or (4 if level == 1 else 5 if level < 4 else 6)
                if width not in (4, 5, 6):
                    return False
                first = self.owner.geo.shop_card_rect(6 - width, self.actor.w, self.actor.h, self._actor_scale())
                if (not 0 < x < first.x or abs(x - first.center.x + first.w * 192 / 208) > first.w * .45
                        or not first.y <= y < first.y + first.h):
                    return False
                st.upgrade_button_center = point
                st.upgrade_pending = screen.upgrade_pending
                return True
            if screen.upgrade_pending:
                return False
        if (not self._detected_ui_scale or self._detected_ui_scale[0] != self.state.match_epoch
                or not st.upgrade_button_center):
            if on_status:
                on_status("[抓包商店校准] 未确认升级牌中心或本局缩放，放弃本次点击")
            return False
        return True

    def _prepare_live_action_view(
        self, st: LiveScreenState, *,
        on_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        retry: bool = False,
        shop: bool = False,
        shop_kind: str | None = None,
    ) -> bool:
        """Choose the actual camera before acting. Discard plans invalidated during a toggle."""
        if self._retry_interrupted(stop_event):
            return False
        self._publish_hand_advice()
        if self.state.in_promo_pick != bool(getattr(st, "in_promo_pick", False)):
            return False
        if shop and self.state.in_promo_pick:
            if shop_kind == "refresh":
                return False
            # Only card selection needs the open drawer. A model-authorized
            # sale to free a bench slot still uses the normal drag camera.
            return self._ensure_live_shop_open_if_needed(
                st, on_status=on_status, stop_event=stop_event,
            ) is not None

        coop_refresh = shop and shop_kind == "refresh" and self.state.is_coop_mode
        recheck_open = False

        def snapshot():
            s = self.state
            # The slot count changes card coordinates even if every name is
            # unchanged. Keep the local drawer state out of this comparison.
            return (
                self._shadow_sync_seq, s.match_epoch, s.round_num, s.is_rest_phase, s.is_battle, s.is_ready, s.my_seat, s.is_spectating,
                (s.decision_seq, s.is_question_round) if coop_refresh else None,
                s.in_promo_pick, s.money, s.level, s.shop_capacity, s.shop_cards,
                s.refresh_cost, s.free_refreshes, s.upgrade_cost, s.frozen,
                s.roster_known, s.hand_full, s.deploy_cap, s.remaining_deploy,
                s.bench_units, s.bench_entity_ids, s.overflow_entity_ids, s.board_units, s.board_entity_ids,
                s.equip_bag, s.equip_entity_ids, s.summon_board_cells, s.mode_id, s.decision_active,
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
            changed = False
            for event in self.source.poll_events(timeout=0.0):
                if event.seq > self.state.last_seq:
                    self._consume_events([event])
                    if coop_refresh and (snapshot() != before or (recheck_open and not self.state.shop_expanded)):
                        changed = True
            if self._shadow_sync_seq != before[0]:
                raise packet_shadow.ShadowSync()
            if self._shadow is not None and not self._shadow_enabled():
                raise packet_shadow.ShadowStop("人工接管或影子已关闭")
            if self._check_source_unreadable() is not None or changed:
                return False
            if (snapshot() != before or self.state.round_num != getattr(st, "round_num", self.state.round_num)
                    or (coop_refresh and self.state.decision_active)
                    or (recheck_open and (not self.state.shop_expanded
                                          or self._read_manual_control_safe().get("control_unavailable")))
                    or (shop_kind in ("refresh", "freeze", "sell") and self.state.decision_active
                        and str(self.state.mode_id or "").startswith("mode_single_"))
                    or not (self.state.is_rest_phase or self.state.in_promo_pick)
                    or self.state.is_battle or self.state.is_ready or self.state.is_spectating):
                if on_status:
                    on_status("[抓包商店] 回合、候选或阵容已变，放弃原操作并重新决策")
                return False
            return True

        if not current():
            return False
        # Reuse the existing equip-camera delay, counting inference time.
        # Check for late packets and manual takeover before touching the UI.
        animation = self._boss_animation if poll else None
        worn = self._solo_worn_at if poll and not shop and shop_kind == "sell" else None
        if (worn and worn[:3] == (self.state.match_epoch, self.state.round_num, self.state.my_seat)
                and not self.state.is_coop_mode and not self.state.in_promo_pick
                and str(self.state.mode_id or "").startswith("mode_single_")
                and getattr(self.brain, "variant", None) in ("uabq_gf_split", "uabq_gf_v07_exp")):
            deadline = worn[3] + .55
            if animation and animation[:3] == (*worn[:2], "equip"):
                deadline = max(deadline, animation[3])
                animation = None
            remaining = deadline - time.monotonic()
            if remaining > 0:
                self.trace.solo_sale_waits += 1
                if stop_event is None:
                    time.sleep(remaining)
                elif stop_event.wait(remaining):
                    return False
                if not current():
                    return False
        if (animation and (animation[2] == "equip" or self.state.is_coop_mode)
                and animation[:2] == (self.state.match_epoch, self.state.round_num)
                and (animation[2] == "refresh") == shop):
            # Check again *before* touching the drawer. A delayed roster update
            # or manual takeover invalidates the decision made before the wait.
            remaining = animation[3] - time.monotonic()
            if remaining > 0:
                if shop:
                    self.trace.boss_refresh_waits += 1
                elif self.state.is_coop_mode and (self.state.round_num or 0) < 14:
                    self.trace.coop_equip_waits += 1
                else:
                    self.trace.boss_equip_waits += 1
                if stop_event is not None:
                    if stop_event.wait(remaining):
                        return False
                else:
                    time.sleep(remaining)
                if not current():
                    return False
        if shop:
            opened = self._ensure_live_shop_open_if_needed(
                st, on_status=on_status, stop_event=stop_event, still_current=current)
            if opened is None:
                return False
            recheck_open = coop_refresh
            if poll and not self._calibrate_shop_input(st, shop_kind, current, stop_event, on_status):
                return False
            if poll and not self._wait_shop_control(
                    shop_kind, opened, stop_event=stop_event, current=current):
                if on_status and recheck_open:
                    on_status("[抓包商店] 展开后状态或画面未通过复查，放弃本次刷新")
                return False
            # Share the receipt time with the animation wait. A delayed offer
            # invalidates the plan at current() before the next shop input.
            if poll and not self._wait_boss_refresh_visual_settle(stop_event=stop_event):
                return False
        else:
            self._dismiss_live_detail_if_open(st, on_status=on_status)
            if not self._ensure_live_shop_closed_if_needed(
                    st, on_status=on_status, stop_event=stop_event, still_current=current):
                return False
        return current()

    def _review_preferred_refresh(self, st, *, context_factory, stop_event):
        """Re-evaluate the original roll before taking a lower ranked action."""
        from .packet_ocr_review import read_free_refresh, shop_snapshot_current

        state = self.state
        proof = PendingReceipt(state, "refresh")

        def current():
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            if (self._retry_interrupted(stop_event) or self._check_source_unreadable() is not None
                    or state.is_spectating or state.decision_active or state.mode_id != proof.mode_id
                    or proof.interrupted(state)):
                return "stop"
            if state.refresh_cost != proof.refresh_cost or not shop_snapshot_current(proof, state):
                return "retry"
            return None

        changed = current()
        if changed:
            return changed
        # A positive packet quote always wins. Some native snapshots omit both
        # quote and credit count even while a free roll is visible at zero gold.
        mc = self._read_manual_control_safe()
        if (proof.refresh_cost is not None or proof.money != 0 or proof.free or proof.frozen is True
                or not proof.shop or proof.seat is None or self.actor is None or self.actor.dry_run
                or not mc.get("force_continue") or not mc.get("click_inspect_uncertain")
                or any(c.get("uncertain") for c in proof.shop.values())):
            return None
        if self._receipt_context is None:
            if not callable(context_factory):
                return None
            self._receipt_context = context_factory()
        if not self._prepare_live_action_view(st, shop=True, on_status=None, stop_event=stop_event):
            return "stop"
        args = dict(owner=self.owner, actor=self.actor, context=self._receipt_context, trace=self.trace)
        first = read_free_refresh(proof, **args)
        changed = current()
        if changed or first is None:
            return changed
        self.actor._sleep(110)
        second = read_free_refresh(proof, **args)
        changed = current()
        if changed or first != second:
            return changed
        return first[1]

    def _review_full_offer_sale(self, seat, st, blocked, *, context_factory, stop_event, on_status):
        """Make skip-only free picks legal without handing a whole turn to OCR."""
        from .alphaark_policy import Choice
        from .packet_ocr_review import shop_snapshot_current

        state, actor = self.state, self.actor
        turn = state.match_epoch, state.round_num, state.my_seat, state.mode_id
        if (self._offer_sale_turn == turn or not state.can_review_full_offer
                or not state.roster_known or not st.hand_full or not st.in_promo_pick
                or state.overflow_entity_ids or actor is None or actor.dry_run
                or state.bench_entity_ids.keys() != state.bench_units.keys()
                or len(set(state.bench_entity_ids.values())) != 10
                or not all(state.bench_entity_ids.values())
                or getattr(self.owner, "_override_locked_fields", None)
                or self._receipt_wait is not None or self._pending_move is not None
                or ACT_REFRESH in blocked or "sell" in blocked or self._retry_interrupted(stop_event)):
            return None
        plan = self.brain.promo_bench_sale(seat, st, locked=set(), blocked=blocked)
        if not plan:
            return None
        piece, pick = plan
        slot, name = piece["slot"], piece["name"]
        unit = state.bench_units.get(slot, {})
        card = state.shop_cards.get(pick.slot, {})
        if (not name or unit.get("name") != name or unit.get("elite") or unit.get("equips")
                or unit.get("equip_items") or sale_entity(state, slot=slot, name=name) is None
                or card.get("price") != 0 or card.get("kind") != "operator"
                or card.get("bought") or card.get("uncertain") or not card.get("name")):
            return None
        if on_status:
            on_status(f"[抓包晋升] R{st.round_num} 满员，预演可选「{card['name']}」，核对整备#{slot}「{name}」")
        proof = PendingReceipt(state, "buy", slot=pick.slot)
        if self._receipt_context is None:
            self._receipt_context = context_factory()
        ctx, vis = self._receipt_context, self.owner.vision

        def current():
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            mc = self._read_manual_control_safe()
            return (turn == (state.match_epoch, state.round_num, state.my_seat, state.mode_id)
                    and state.can_review_full_offer and not self._retry_interrupted(stop_event)
                    and not mc.get("control_unavailable") and mc.get("force_continue")
                    and mc.get("click_inspect_uncertain") and not state.decision_active
                    and self._check_source_unreadable() is None
                    and shop_snapshot_current(proof, state, allow_offer=True))

        def frame():
            job = actor.ctrl.post_screencap().wait()
            img = job.get() if job.succeeded else None
            if (img is None or img.shape[:2] != (actor.h, actor.w) or vis.has_detail_panel(img)
                    or vis.is_sell_overlay_visible(ctx, img)):
                return None
            self.trace.ocr_calls += 1
            with vis.same_frame_ocr(ctx, img):
                screen = vis.read_state(ctx, img, k=actor.k, read_shop=True, read_covenants=False,
                                        packet_short_offer={i: c["name"] for i, c in proof.shop.items()}
                                        if len(proof.shop) < 3 else None)
            if (not screen.is_rest_phase or screen.is_ready or screen.is_battle
                    or not screen.in_promo_pick or not screen.hand_full or screen.shop_layout_conflict
                    or screen.round_num != proof.round or screen.money != proof.money
                    or screen.shop_cards.keys() != proof.shop.keys()
                    or any(c.name != proof.shop[i]["name"] or c.price != 0 or c.kind != "operator"
                           or c.bought or c.uncertain for i, c in screen.shop_cards.items())
                    or set(vis.detect_occupied_bench_slots(img, k=actor.k)) != set(range(10))):
                if on_status:
                    on_status(f"[抓包晋升] 画面待核对 R{screen.round_num} 金币={screen.money} "
                              f"满员={screen.hand_full} 免费={screen.in_promo_pick} "
                              f"货架={[(i, c.name, c.price) for i, c in screen.shop_cards.items()]}")
                return None
            return img

        if not current() or self._prepare_live_offer(st, stop_event=stop_event, on_status=on_status) is None:
            return None
        img = frame()
        if img is None or not current():
            return None
        pt = self.owner.geo.bench_slot_point(slot, actor.w, actor.h, shop_expanded=True, k=actor.k)
        rd = self.owner.inspect_point_via_detail(
            ctx, actor.ctrl, actor, pt, expected_kind="operator", before_image=img, shop_expanded=True,
            label=f"晋升腾位整备#{slot}", retry_blank_operator=True, retry_operator_level=True,
        )
        if (rd is None or rd.kind != "operator" or rd.name != name or rd.panel_opened is not True
                or rd.confidence < .80 or rd.elite is None or rd.elite or rd.equips):
            if on_status:
                on_status(f"[抓包晋升] 整备#{slot} 详情未确认初始无装备的「{name}」，未出售")
            return None
        actor._sleep(240)
        if not current() or frame() is None or not current():
            return None
        self._offer_sale_turn = turn
        self.owner._alpha_offer_sale_round = st.round_num
        return Choice("sell", f"晋升腾位，卖整备#{slot}「{name}」", {"uid": piece["uid"]}, slot=slot)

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
        short = st.in_promo_pick and expected.keys() in ({5}, {4, 5})
        sync_seq = self._shadow_sync_seq
        owner = (self.state.my_seat, self.state.mode_id)
        if short and any(st.shop_cards[i].kind != "operator" or st.shop_cards[i].price != 0
                         or st.shop_cards[i].uncertain for i in expected):
            return None

        def still_current() -> bool:
            if self._retry_interrupted(stop_event):
                return False
            events = self.source.poll_events(timeout=0.0)
            if events:
                self._consume_events(events)
            if self._shadow_sync_seq != sync_seq:
                raise packet_shadow.ShadowSync()
            state = self.state
            # A later packet may keep the same names while changing the seat, price or type.
            if (owner != (state.my_seat, state.mode_id) or state.is_spectating
                    or not state.is_rest_phase or state.decision_active):
                return False
            if (short or len(expected) == 3) and any(
                    c.get("kind") != st.shop_cards[i].kind or c.get("price") != 0 or c.get("uncertain")
                    for i, c in state.shop_cards.items() if i in expected):
                return False
            return (
                (state.match_epoch, state.round_num) == turn and state.in_promo_pick
                and not state.is_ready and not state.is_battle and self._check_source_unreadable() is None
                and expected == {i: c["name"] for i, c in state.shop_cards.items()
                                 if c.get("name") and not c.get("bought")}
            )

        # 后台连续免费领取时，两帧价签可能仍是上页残影。首帧前给消息队列一个短窗口。
        if len(expected) == 3 and getattr(actor, "is_win32_background", False) is True:
            if stop_event is not None:
                if stop_event.wait(.12):
                    return None
            else:
                time.sleep(.12)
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
            if len(expected) == 3 and vis._has_free_pick_prices(img):
                visible += 1
                closed = 0
                if visible < 2:
                    continue
            else:
                visible = 0
                # Once we sent the single open gesture, a toggle label alone
                # cannot affect the result until the full card check at n=6.
                if n < 2 or (reopened and n < 6):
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
                    screen = vis.read_state(self._receipt_context, img, k=actor.k, read_shop=True,
                                            read_covenants=False, packet_short_offer=expected if short else None)
                    if (not screen.in_promo_pick or screen.is_ready or screen.is_battle
                            or screen.round_num != st.round_num or not expected
                            or (short and (screen.shop_layout_conflict or screen.shop_cards.keys() != expected.keys()
                                       or any(c.kind != "operator" or c.bought for c in screen.shop_cards.values())))
                            or (len(expected) > 3 and (
                                screen.shop_layout_conflict or set(screen.shop_cards) != set(expected)
                                or any(c.kind != "equipment" or c.bought for c in screen.shop_cards.values())))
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
        still_current: Callable[[], bool] | None = None,
    ) -> bool | None:
        """
        在执行购买/刷新/升级/冻结等商店动作前，零 OCR 核验客户端商店抽屉是否已展开：
          - 若已展开则零点击直接放行；
          - 若处于收起态（如切回合或拖拽干员后收起），自动点击右下角展开按钮并静等滑出完成。
        返回 True 表示已点展开，False 表示无需切换，None 表示暂不能确认晋升卡。
        """
        if st.in_promo_pick and self._receipt_context is not None:
            return self._prepare_live_offer(st, stop_event=stop_event, on_status=on_status)
        previous_scale = self._actor_scale()
        self._dismiss_live_detail_if_open(st, on_status=on_status)
        expanded = self._drawer_for_input(stop_event, still_current=still_current)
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
        expanded = self._drawer_for_input(None)
        if expanded is not None:
            st.shop_expanded = bool(expanded)
            self.state.shop_expanded = bool(expanded)

    def _check_disputed_shop(self, choice, seat, st, stop_event, on_status=None) -> bool:
        """The top operator must match its physical card in two fresh, unselected frames."""
        from .packet_ocr_review import read_shop_observation, shop_snapshot_current

        slot = getattr(choice, "slot", None)
        card = st.shop_cards.get(slot)
        raw = getattr(choice, "raw", {}) or {}
        state = self.state
        inventory = self._disputed_shop_inventory
        if (choice.kind != "buy" or card is None or card.kind != "operator" or not card.name
                or card.uncertain or card.bought or type(card.price) is not int or card.price <= 0
                or raw.get("price") != card.price or seat.slots.get(raw.get("idx")) != slot
                or (getattr(self.brain, "last_decision", None) or {}).get("rank") != 1
                or st.hand_full or len(state.bench_units) >= 10 or seat.unknown_board
                or self._receipt_context is None or self.actor is None or self.actor.dry_run
                or str(getattr(self.source, "source_kind", "")).startswith("replay")
                or not complete_shop_inventory(inventory, state) or card.price > state.money):
            return False
        pending = PendingReceipt(state, "buy", slot=slot, name=card.name)
        if any(pending.shop.get(slot, {}).get(k) != getattr(card, k) for k in ("name", "kind", "price")):
            return False

        def current():
            self._consume_events(self.source.poll_events(timeout=0.0) or [])
            mc = self._read_manual_control_safe()
            return (not self._retry_interrupted(stop_event) and not mc.get("control_unavailable")
                    and mc.get("click_inspect_uncertain", True) and not state.is_spectating
                    and not state.decision_active and self._check_source_unreadable() is None
                    and self._disputed_shop_inventory is inventory and state.last_seq == inventory.seq
                    and shop_snapshot_current(pending, state))

        if not current() or not self._prepare_live_action_view(
                st, on_status=on_status, stop_event=stop_event, shop=True):
            return False
        for index in range(2):
            if index:
                if stop_event is None:
                    time.sleep(0.12)
                elif stop_event.wait(0.12):
                    return False
                if not current():
                    return False
            view = read_shop_observation(pending, owner=self.owner, actor=self.actor,
                                         context=self._receipt_context, trace=self.trace)
            if view is None or not view.unchanged or not current():
                return False
        return True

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

        # No input was issued. A current personal shelf can exclude one slot
        # even when the drawer hides its price. It never authorizes payment.
        inventory = self._inventory_trail.snapshot

        def unchanged_quote():
            state = self.state
            if (not state.is_coop_mode or not inventory or inventory is not self._inventory_trail.snapshot
                    or self._receipt_wait is not None or self._pending_move is not None
                    or state.is_spectating or state.decision_active or not state.roster_known
                    or not self._force_continue_enabled() or not complete_shop_inventory(inventory, state)
                    or inventory.payload.get("duplicate_ack") or card.kind not in ("operator", "equipment")):
                return False
            return any((c["slot"], c.get("kind"), c["name"], c["price"])
                       == (exc.slot, card.kind, card.name, exc.observed)
                       for c in inventory.payload["shop_cards"])

        conflicts = 0
        missing_tags = 0
        for attempt in (1, 2):
            if on_status:
                on_status(f"[抓包卡价复核] R{st.round_num} #{exc.slot}「{card.name}」"
                          f"抓包 {exc.observed} 金，模型 {exc.expected} 金，重读 {attempt}/2")
            if stop_event is None:
                time.sleep(0.15)
            elif stop_event.wait(0.15):
                return None
            first = current_price()
            if first not in (exc.observed, exc.expected):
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
            elif price == "unpriced" and first == latest == exc.observed and unchanged_quote():
                missing_tags += 1
        # A persistent discount conflict is safe to skip only on a populated, known board.
        if (conflicts + missing_tags == 2 and (not missing_tags or unchanged_quote())
                and self._read_manual_control_safe().get("force_continue")
                and self.state.board_units and all(unit.get("name") for unit in self.state.board_units.values())):
            if missing_tags and on_status:
                on_status(f"[抓包卡价复核] 本人完整货架报价未变，排除冲突格 #{exc.slot}，未发起购买")
            return "finish"
        return None

    def _review_missing_shop_update(
        self, prev_seq: int, receipt: PendingReceipt, *, stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None, can_repeat: bool = False,
    ) -> bool:
        """A screen can confirm success, but only real packets can advance the live inventory."""
        from .packet_ocr_review import (
            inspect_target, read_shop_observation, shop_snapshot_current,
        )

        args = dict(owner=self.owner, actor=self.actor, context=self._receipt_context, trace=self.trace)
        late_ack = False

        inventory = self._inventory_trail.snapshot

        def quote_omitted():
            state = self.state
            return (receipt.kind == "refresh" and can_repeat and state.is_coop_mode
                    and not receipt.refresh_retry_sent and not receipt.refresh_ack_only
                    and inventory is not None and inventory is self._inventory_trail.snapshot
                    and inventory.seq == receipt.before_seq and inventory.payload.get("source_msg") == 306
                    and "free_refreshes" not in inventory.payload and "refresh_cost" not in inventory.payload
                    and receipt.refresh_cost is None and state.refresh_cost is None and receipt.free == 0
                    and not state.decision_active and not state.is_spectating and self._force_continue_enabled()
                    and inventory.payload.get("in_promo_pick") is False and not inventory.payload.get("is_question_round")
                    and not inventory.payload.get("duplicate_ack") and not inventory.payload.get("overflow_bench")
                    and complete_shop_inventory(inventory, state)
                    and len(receipt.shop) == len(state.shop_cards) == state.shop_capacity
                    and all(card.get("kind") in ("operator", "equipment")
                            and not state.shop_cards.get(card["slot"], {}).get("uncertain")
                            and all(card.get(k) == state.shop_cards.get(card["slot"], {}).get(k)
                                    for k in ("kind", "name", "price"))
                            for card in inventory.payload["shop_cards"]))

        if quote_omitted():
            args["missing_quote"] = True

        def current() -> bool:
            nonlocal late_ack
            if self._retry_interrupted(stop_event):
                return False
            late_ack = self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.0)
            return (not late_ack and not self._retry_interrupted(stop_event)
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and shop_snapshot_current(receipt, self.state))

        action = {"buy": "购买", "refresh": "刷新", "freeze": "冻结", "upgrade": "升本"}[receipt.kind]

        preview = receipt.refresh_preview
        receipt.refresh_preview = None
        if preview is not None and (receipt.kind != "refresh" or receipt.seat != self.state.my_seat
                or not self.state.is_coop_mode or self.state.is_spectating or self.state.decision_active
                or not self._force_continue_enabled()
                or not 0.12 <= time.monotonic() - preview[0] <= 5.0
                or (preview[1].refresh is not None and preview[1].refresh.free != receipt.free)):
            preview = None
        if on_status:
            message = "已预读首帧，复核最新卡位和余额" if preview else "OCR 核对卡位和余额"
            on_status(f"[抓包复核] {action}后未收到商店更新，{message}")
        try:
            seen = preview[1] if preview else read_shop_observation(receipt, **args)
            if not current():
                return late_ack
            if seen is None:
                if can_repeat and receipt.kind == "buy" and not receipt.confirm_sent:
                    if self._finish_selected_purchase(
                            prev_seq, receipt, stop_event=stop_event, on_status=on_status):
                        return True
                    if receipt.confirm_sent:
                        matched = self._wait_for_ack_or_delta(
                            prev_seq, receipt, stop_event=stop_event, timeout=min(1.5, self.ack_timeout_sec))
                        if (matched and not self._retry_interrupted(stop_event) and not receipt.rejected
                                and not receipt.interrupted(self.state)
                                and not shop_snapshot_current(receipt, self.state)):
                            self.trace.ocr_assisted_acks += 1
                            if on_status:
                                on_status(f"[抓包复核] #{receipt.slot} 已收到购买回执，继续抓包托管")
                            return True
                        return False
                if on_status:
                    on_status("[抓包复核] 卡位或资金证据不足，不重复操作")
                return False
            if seen.target is not None:
                if on_status:
                    on_status(f"[抓包复核] 发现新增{seen.target.label}，点开详情查名")
                verified = []
                if not inspect_target(seen.target, **args, round_num=receipt.round, before_click=current,
                                      on_verified=verified.append):
                    return late_ack
            else:
                # 可露希尔含已售格的原货架要求三帧一致。有效预读只抵第一帧。
                frames = 3 if seen.closure_sold else 2
                retry_consistent = seen.refresh is not None
                from .refresh_recovery import same_button
                for step in range(1, frames):
                    if not preview or step > 1:
                        time.sleep(0.12)
                    if not current():
                        return late_ack
                    second = read_shop_observation(receipt, **args)
                    if not current():
                        return late_ack
                    if second != seen:
                        return False
                    # ShopObservation 的货架和按钮是补点专用证据，不参与普通相等比较。
                    # 即使第三帧恢复清晰，也不能抹掉中间帧的缺失或按钮漂移。
                    retry_consistent = (retry_consistent and seen.refresh == second.refresh
                                        and same_button(seen.center, second.center))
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
            # Refresh is normally non-repeatable. Two identical, complete shelf
            # reads followed by an immediate third check are the only exception.
            if (receipt.kind == "refresh" and can_repeat and not matched
                    and not receipt.refresh_retry_sent and not receipt.refresh_ack_only and seen.target is None
                    and retry_consistent):
                if not current():
                    return late_ack
                try:
                    final = read_shop_observation(receipt, **args)
                except (AutoInputStopped, InputChannelError):
                    raise
                except Exception as exc:
                    if on_status:
                        on_status(f"[刷新恢复] 最终核对失败，取消补点（{type(exc).__name__}）")
                    return False
                if not current():
                    return late_ack
                if (not final or not final.unchanged or final.refresh != seen.refresh
                        or not same_button(second.center, final.center)):
                    # A late debit or changed shelf is not a failed refresh.
                    return self._review_missing_shop_update(
                        prev_seq, receipt, stop_event=stop_event, on_status=on_status, can_repeat=False)
                if (self.state.decision_active or self.state.is_spectating
                        or self.state.refresh_cost != receipt.refresh_cost
                        or self.state.my_seat != receipt.seat
                        or {"money", "shop", "free_refreshes", "refresh_cost"} & set(
                            getattr(self.owner, "_override_locked_fields", ()) or ())):
                    return False
                supplemental = final.refresh.free != receipt.free
                if on_status:
                    evidence = ("报文未给刷新报价，三帧确认免费次数、完整货架和余额一致" if supplemental
                                else "已核对操作前影子记忆，卡位、余额和免费次数均未变")
                    on_status(f"[刷新恢复] R{receipt.round} {evidence}，按当前刷新按钮补点一次")
                if not current():
                    return late_ack
                if supplemental and (not quote_omitted() or self._check_source_unreadable() is not None):
                    return False
                if receipt.refresh_ack_only:
                    return False
                receipt.refresh_retry_sent = True
                if supplemental:
                    receipt.reviewed_free_roll = True
                seq = self.state.last_seq
                self.actor.refresh_shop(shop_expanded=True, button_center=final.center, force_pointer=True)
                self.trace.actions_executed += 1
                if self._wait_for_ack_or_delta(seq, receipt, stop_event=stop_event):
                    return True
                if (self._retry_interrupted(stop_event) or receipt.rejected
                        or not shop_snapshot_current(receipt, self.state)):
                    return False
                # Reconcile the retry, never send a third click.
                return self._review_missing_shop_update(
                    seq, receipt, stop_event=stop_event, on_status=on_status, can_repeat=False)
            control = self._read_manual_control_safe()
            if (not matched and not receipt.refresh_ack_only and control.get("force_continue") is True
                    and control.get("click_inspect_uncertain", True) and not control.get("control_unavailable")
                    and (seen.refresh is None or seen.refresh.free == receipt.free)):
                receipt.verified_unchanged = True
                self.trace.degraded_reason = ""
                self.trace.ocr_unchanged_skips += 1
                if on_status:
                    count = "三帧" if seen.closure_sold else "两帧"
                    on_status(f"[抓包复核] {count}商店与余额 {seen.money} 金均未变，未将本步记为成功")
            return False

        if seen.target is not None and verified and seen.target.name in (muelsyse.MUELSYSE, muelsyse.STAND_IN):
            receipt.ocr_arrival = (seen.target, verified[0])
        self.trace.ocr_receipts_confirmed += 1
        self.trace.degraded_reason = "ocr_confirmed_waiting_sync"
        if on_status:
            label = f"{seen.target.label}「{seen.target.name}」" if seen.target else action
            on_status(f"[抓包复核] 已核实{label}和余额 {seen.money} 金，本步等待本人抓包回执")
        return False

    def _review_missing_move(
        self, prev_seq: int, receipt: PendingReceipt, *, can_repeat: bool,
        stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool | None:
        """Check both endpoints after any pending facing gesture and before replaying a drag."""
        from .packet_ocr_review import inspect_target, movement_snapshot_current, movement_target, open_move_drawer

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
            drawer = self._probe_live_shop_expanded()
            if drawer is None:
                current()  # 核对取帧期间迟到的回执
                return late_ack
            if not drawer:
                opened = open_move_drawer(
                    receipt, owner=self.owner, actor=self.actor, context=self._receipt_context,
                    trace=self.trace, before_click=current,
                )
                # Confirm the zoom and refresh the viewport before looking up either endpoint.
                if not opened or self._probe_live_shop_expanded() is not True:
                    if late_ack or not current():
                        return late_ack
                    if on_status:
                        on_status("[抓包复核] 未确认商店展开或画面已变化，不重复拖动")
                    return False
                if not current():
                    return late_ack
                if on_status:
                    on_status("[抓包复核] 两帧确认商店收起，已展开商店，重新定位移动起点和落点")
            target = movement_target(receipt, owner=self.owner, actor=self.actor)
            if target is None or (not target.completed and not can_repeat):
                if not current():
                    return late_ack
                if on_status:
                    on_status("[抓包复核] 无法核实移动结果或已达重试上限，不重复拖动")
                return False
            if on_status:
                on_status(f"[抓包复核] 未收到移动更新，核对起点、落点和{target.label}的干员名称")
            readings = []
            checked = inspect_target(
                target, owner=self.owner, actor=self.actor, context=self._receipt_context,
                round_num=receipt.round, trace=self.trace, before_click=current, boss_rest=receipt.boss_rest,
                on_verified=readings.append,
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
        if readings:
            self._verified_move = _VerifiedMove(self.state.last_seq, receipt, readings[0])
        self._pending_move = receipt
        self.trace.ocr_receipts_confirmed += 1
        self.trace.degraded_reason = "ocr_confirmed_waiting_sync"
        if on_status:
            on_status(f"[抓包复核] 已核实「{target.name}」移至{target.label}，本步等待本人抓包回执")
        return False

    def _cancel_equip_replacement(
        self, img, receipt: PendingReceipt, *, still_current: Callable[[], bool],
        on_status: Callable[[str], None] | None,
    ) -> bool:
        """A recognized prompt blocks replay even if control changed before closing it."""
        vis, ctx = self.owner.vision, self._receipt_context
        if receipt.kind != "equip" or ctx is None or not self._force_continue_enabled():
            return False
        self.trace.ocr_calls += 1
        with vis.same_frame_ocr(ctx, img):
            cancel = vis.read_equip_replace_cancel(ctx, img)
            if not isinstance(cancel, PixelPoint):
                return False
            screen = vis.read_state(ctx, img, read_shop=False, controls_only=True,
                                    k=self.actor.k, preserve_camera=True)
        if (not screen.is_rest_phase or screen.is_battle or screen.is_ready
                or screen.in_promo_pick or screen.round_num != receipt.round
                or not still_current()):
            return True
        st = self.state
        control = self._read_manual_control_safe()
        if (not control.get("force_continue") or control.get("control_unavailable")
                or control.get("paused") or control.get("pending_commands") or control.get("pause_before_ready")
                or not control.get("auto_equip", True) or not control.get("click_inspect_uncertain", True)
                or getattr(self.actor, "dry_run", False) or self._check_source_unreadable() is not None
                or st.is_spectating or st.decision_active or st.is_question_round
                or (st.is_coop_mode and st.my_seat is None) or receipt.seat != st.my_seat
                or not receipt.can_retry(st)):
            return True
        self.owner._check_auto_input("auto_equip")
        self.actor.click(cancel, "取消装备已满替换弹窗")
        receipt.replacement_closed = True
        self.trace.confirm_view_clicks += 1
        if on_status:
            on_status(f"[抓包复核] 装备 #{receipt.slot} 触发满装替换，已点关闭，保留原装备，不重复拖动")
        time.sleep(.25)
        return True

    def _dismiss_non_modal_equip_detail(
        self, img, receipt: PendingReceipt, *, still_current: Callable[[], bool],
        on_status: Callable[[str], None] | None,
    ) -> bool:
        """Dismiss a normal left detail panel left by a missed equip drag so OCR can re-check."""
        vis, ctx = self.owner.vision, self._receipt_context
        if receipt.kind != "equip" or ctx is None or not self._force_continue_enabled():
            return False
        self.trace.ocr_calls += 1
        with vis.same_frame_ocr(ctx, img):
            if isinstance(vis.read_equip_replace_cancel(ctx, img), PixelPoint):
                return False
            screen = vis.read_state(ctx, img, read_shop=False, controls_only=True,
                                    k=self.actor.k, preserve_camera=True)
            facing_open = bool(vis.has_facing_prompt(ctx, img, include_sell=True))
        if (not screen.is_rest_phase or screen.is_battle or screen.is_ready
                or screen.in_promo_pick or screen.round_num != receipt.round
                or facing_open or not still_current()):
            return False
        st = self.state
        control = self._read_manual_control_safe()
        if (not control.get("force_continue") or control.get("control_unavailable")
                or control.get("paused") or control.get("pending_commands") or control.get("pause_before_ready")
                or not control.get("auto_equip", True) or not control.get("click_inspect_uncertain", True)
                or getattr(self.actor, "dry_run", False) or self._check_source_unreadable() is not None
                or st.is_spectating or st.decision_active or st.is_question_round
                or (st.is_coop_mode and st.my_seat is None) or receipt.seat != st.my_seat
                or not receipt.can_retry(st)):
            return False
        self.owner._check_auto_input("click_inspect_uncertain")
        geo = getattr(self.owner, "geo", None) or getattr(self.actor, "geo", None)
        if hasattr(self.actor, "dismiss_detail_safe"):
            occ = set(st.board_units.keys()) | set(st.summon_board_cells.keys())
            self.actor.dismiss_detail_safe(occ, geo, shop_expanded=bool(st.shop_expanded))
        else:
            self.actor.dismiss_detail()
        self.trace.confirm_view_clicks += 1
        if on_status:
            on_status(f"[抓包复核] 装备 #{receipt.slot} 超时后检测到普通左侧详情面板（非满装替换弹窗），先关闭详情再复核")
        time.sleep(0.30)
        return True

    def _review_timeout(
        self, prev_seq: int, receipt: PendingReceipt, *,
        can_repeat: bool, stop_event: threading.Event | None, on_status: Callable[[str], None] | None,
    ) -> bool | None:
        """True confirms the action, False forbids replay, None keeps the bounded retry policy."""
        from .packet_ocr_review import (check_equip_source, dismiss_pending_sale, inspect_target,
                                        review_target, shop_snapshot_current)

        if (receipt.refresh_declined and can_repeat and not receipt.refresh_retry_sent
                and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                and self.actor is not None and not getattr(self.actor, "dry_run", False)):
            # A typed refusal ends the first command. Verify its unmodified
            # snapshot, then track the new command independently of the refusal.
            from copy import copy
            attempt = copy(receipt)
            attempt.rejected = attempt.refresh_declined = False
            attempt.refresh_preview = None
            if not shop_snapshot_current(attempt, self.state):
                return False
            success = self._review_missing_shop_update(
                self.state.last_seq, attempt, stop_event=stop_event, on_status=on_status, can_repeat=True)
            receipt.refresh_retry_sent = attempt.refresh_retry_sent
            receipt.reviewed_free_roll = receipt.reviewed_free_roll or attempt.reviewed_free_roll
            receipt.verified_unchanged = attempt.verified_unchanged
            if success:
                receipt.rejected = False
            return success
        target = review_target(receipt, self.state, prev_seq)
        if target is None:
            if (shop_snapshot_current(receipt, self.state)
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)
                    and self.actor is not None and not getattr(self.actor, "dry_run", False)):
                return self._review_missing_shop_update(
                    prev_seq, receipt, stop_event=stop_event, on_status=on_status, can_repeat=can_repeat)
            if receipt.kind in ("layout", "bench") and not can_repeat:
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
        sale_reasons: list[str] = []
        sale_blocked = sale_reasons.append if receipt.kind == "sell" and not target.completed else None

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
                detail_dismissed = False

                def _on_equip_detail(img) -> bool:
                    nonlocal detail_dismissed
                    if self._cancel_equip_replacement(
                        img, receipt, still_current=still_current, on_status=on_status
                    ):
                        return True
                    if self._dismiss_non_modal_equip_detail(
                        img, receipt, still_current=still_current, on_status=on_status
                    ):
                        detail_dismissed = True
                        return True
                    return False

                orig_target = target
                target = check_equip_source(
                    target, item, owner=self.owner, actor=self.actor, boss_rest=receipt.boss_rest,
                    on_detail=_on_equip_detail,
                )
                if target is None and detail_dismissed:
                    if not still_current():
                        return late_ack
                    target = check_equip_source(
                        orig_target, item, owner=self.owner, actor=self.actor, boss_rest=receipt.boss_rest,
                        on_detail=lambda img: self._cancel_equip_replacement(
                            img, receipt, still_current=still_current, on_status=on_status),
                    )
                if target is None:
                    return late_ack
            if not target.completed and not can_repeat:
                if sale_blocked and on_status:
                    on_status(f"[抓包复核] {target.label}「{target.name}」卖出已无重试次数，不再操作")
                return False
            close_sale = None
            if sale_blocked:
                def close_sale(img):
                    return dismiss_pending_sale(
                        img, receipt, target, state=self.state, owner=self.owner, actor=self.actor,
                        context=self._receipt_context, trace=self.trace, before_click=still_current,
                        on_blocked=sale_blocked,
                    )
            if on_status:
                on_status(f"[抓包复核] 回执超时，准备核对{target.label}的干员名称和资金")
            clicks_before = self.trace.confirm_view_clicks
            verified = inspect_target(
                target, owner=self.owner, actor=self.actor, context=self._receipt_context,
                round_num=receipt.round, trace=self.trace, before_click=still_current, boss_rest=receipt.boss_rest,
                on_initial_detail=close_sale, on_blocked=sale_blocked,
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
                if sale_reasons:
                    reason = f"「{target.name}」卖出复核停止，{sale_reasons[-1]}"
                else:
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
                on_status(f"[抓包复核] 已核实「{target.name}」新增装备，本步等待本人抓包回执")
            return False
        self.trace.degraded_reason = ""
        if on_status:
            on_status(f"[抓包复核] {target.label}「{target.name}」、{target.money} 金与抓包一致，"
                      "确认动作已完成，继续抓包托管")
        return True

    def _guard_wait(self, reason, on_status, *, receipt=None, choice=None):
        """Hold the same step across pipeline re-entry. Never synthesize an ACK from a screenshot."""
        if self._shadow is not None:
            raise packet_shadow.ShadowStop(reason)
        if self._receipt_wait is None:
            self._receipt_wait = ReceiptWait.begin(self.state, receipt, choice)
            if (receipt and receipt.is_beacon and self._inventory_trail.snapshot is not None
                    and receipt.matches(self._inventory_trail.snapshot, self.state)):
                self._receipt_wait.confirmed = True
            elif self._receipt_wait.accept_exhausted_wallet(
                    self._inventory_trail.snapshot, self.state, trail=self._inventory_trail):
                if on_status:
                    on_status(f"[回执保护] R{self.state.round_num} 本人库存已确认 0 金，原购买失效，不重复购买")
            elif self._receipt_wait.accept_superseded_drag(
                    self._inventory_trail.snapshot, self.state, trail=self._inventory_trail):
                if on_status:
                    on_status(f"[回执保护] R{self.state.round_num} 本人新库存已取代原拖动，下一步重新决策")
            elif receipt and receipt.verified_unchanged:
                if on_status:
                    on_status(f"[回执保护] R{receipt.round} 商店复核未变，下次决策前检查迟到回执并屏蔽原操作")
            elif on_status:
                detail = self._receipt_wait.sale_wait_detail(self._inventory_trail, self.state)
                hint = f"。{detail}。手动调过阵容可点「强制继续」复核，不会重卖原槽位" if detail else ""
                on_status(f"[回执保护] R{self.state.round_num} {reason}，先等待本人回执，不重放操作。"
                          f"3 秒未同步将尝试重连直连抓包通道{hint}")
        if self.trace.degraded_reason not in ("ack_timeout", "ocr_confirmed_waiting_sync"):
            self.trace.degraded_reason = "waiting_for_packet"

    def _waiting_result(self, actions):
        pending = self._receipt_wait
        reason = self.trace.degraded_reason or "waiting_for_packet"
        return {"ok": reason != "ack_timeout", "paused": False, "degraded": True, "degraded_reason": reason,
                "observe_aborted": bool(pending and pending.receipt is None), "waiting_for_ready": False,
                "packet_wait": True, "round": self.state.round_num, "ready_clicked": False,
                "failed_kind": pending.receipt.kind if pending and pending.receipt else "",
                "actions": actions, "packet_status": asdict(self.source.status()), "trace": asdict(self.trace)}

    def _recover_silent_reader(self, on_status):
        """Called under the reader lock. Never commit a model step on the polling thread."""
        pending = self._receipt_wait
        if pending is None or pending.expired(self.state) or not pending.reconnect_due(time.monotonic()):
            return
        if pending.finish_due(self.state, time.monotonic()) and self._force_continue_enabled():
            return
        state = self.state
        control = self._read_manual_control_safe()
        if (pending.receipt and not pending.receipt.is_beacon and pending.receipt.kind in packet_shadow.KINDS
                and not getattr(pending.receipt, "require_personal_sale", False)
                and not pending.require_next_turn and packet_shadow.enabled(control)
                and getattr(self.brain, "brain_mode", "") != "mcp"):
            return
        if (state.my_seat is None or state.my_seat != pending.turn[2] or state.mode_id != pending.mode
                or state.is_spectating or state.is_ready or state.is_battle or state.decision_active
                or not state.roster_known or not (state.is_rest_phase or state.in_promo_pick)
                or state.yielding_after_cancel or control.get("paused") or control.get("pending_commands")
                or control.get("control_unavailable")):
            return
        fn = getattr(self.source, "restart_stream", None)
        if not callable(fn):
            pending.reconnect_disabled = True
            return
        try:
            ok, reason = fn()
        except Exception as exc:
            ok, reason = False, type(exc).__name__
        if ok:
            pending.reconnect_count += 1
            pending.last_reconnect_mono = time.monotonic()
            pending.resync_after = state.last_seq
            pending.ack_floor = state.shop_ack_seq
            message = f"抓包已重连（第 {pending.reconnect_count} 次），等待本轮本人新库存"
        else:
            pending.reconnect_disabled = True
            pending.resync_after = None
            message = f"未重连（{reason}），继续等待本人回执"
        if on_status:
            detail = pending.sale_wait_detail(self._inventory_trail, state)
            if detail:
                message += f"。{detail}"
            on_status(f"[回执保护] R{state.round_num} {message}")

    def _finishing_receipt(self) -> bool:
        gate = self._receipt_finish
        return gate is not None and gate.turn[:2] == (self.state.match_epoch, self.state.round_num)

    def _clear_receipt_wait(self):
        self._receipt_wait = None
        self._pending_move = self._pending_move_choice = self._verified_move = self._unconfirmed_deploy = None
        if self.trace.degraded_reason in ("waiting_for_packet", "ack_timeout", "ocr_confirmed_waiting_sync"):
            self.trace.degraded_reason = ""

    def _retire_disputed(self, pending: ReceiptWait, *, unchanged=False):
        """No ACK or model commit. Only a verified no-op can re-enter the economy."""
        r, turn = pending.receipt, pending.turn[:2]
        if r:
            code = self._shop_action_code(r.kind, r.slot)
            if code is not None:
                self._held_shop_actions[code] = turn
                if r.kind == "refresh":
                    self._missed_roll = pending.turn if unchanged else None
            if r.kind == "sell":
                self._sale_hold = turn
            if r.kind == "equip" and r.slot is not None:
                self._held_equip_slots[r.slot] = turn
            if self._unconfirmed_equip is r:
                self._unconfirmed_equip = None
        if not unchanged:
            self._receipt_finish = _ReceiptFinish(pending.turn, pending.mode)
        self._clear_receipt_wait()

    def _retire_if_due(self, pending, mc, on_status):
        from .packet_ocr_review import shop_snapshot_current

        st, r = self.state, pending.receipt
        if (mc.get("force_continue") is not True or mc.get("paused") or mc.get("pending_commands")
                or mc.get("control_unavailable") or st.yielding_after_cancel
                or st.my_seat != pending.turn[2] or st.mode_id != pending.mode
                or st.is_ready or st.is_battle or st.is_spectating or st.decision_active
                or not st.is_rest_phase or not st.roster_known):
            return False
        unchanged = bool(r and r.verified_unchanged and not r.refresh_ack_only
                         and self._shop_action_code(r.kind, r.slot) is not None
                         and shop_snapshot_current(r, st))
        if not unchanged and not pending.finish_due(st, time.monotonic()):
            return False
        self._retire_disputed(pending, unchanged=unchanged)
        if on_status:
            policy = ("复核未变，本轮屏蔽原操作，重新决策" if unchanged else
                      "超时未确认，本轮停止交易与拖动，仅复核已有阵容和就绪按钮")
            on_status(f"[回执保护] R{st.round_num} {policy}，不记为成功")
        return True

    def _check_rest_progress(self, control, on_status):
        """长决策循环可能一直不返回 Maa。仅决策线程在操作边界采样，不采影子推演。"""
        if getattr(self.owner, "_live_restart_enabled", False) is not True:
            return False
        monitor = self.owner._turn_monitor
        authority = self._shadow.authority if self._shadow is not None else self.state
        sample = authority.rest_progress()
        if sample is None:
            if monitor.turn is not None:
                monitor.observe(None, "", control, 0.)
                if on_status:
                    on_status("[托管阶段] 等待阶段切换")
            return False
        monitor.sample(*sample, control, time.monotonic(), on_status)
        return bool(monitor.reason)

    def _still_waiting(self, on_status):
        """Commit the original action on the decision thread, never on the capture thread."""
        pending = self._receipt_wait
        if pending is None:
            return False
        if not pending.expired(self.state):
            mc = self._read_manual_control_safe()
            if not pending.confirmed and not pending.resynced:
                if (pending.receipt is not None and not pending.require_next_turn
                        and not pending.receipt.is_beacon and pending.receipt.kind in packet_shadow.KINDS
                        and not getattr(pending.receipt, "require_personal_sale", False)
                        and self._shadow_enabled()):
                    self._clear_receipt_wait()
                    return not self._shadow_step(pending.receipt, on_status, None, None)[0]
                if self._retire_if_due(pending, mc, on_status):
                    return False
                self._recover_silent_reader(on_status)
                return True
            if (pending.require_next_turn or self.state.my_seat != pending.turn[2] or self.state.is_spectating
                    or pending.mode != self.state.mode_id or self.state.is_ready or self.state.is_battle
                    or self.state.decision_active or not self.state.roster_known
                    or mc.get("paused") or mc.get("pending_commands") or mc.get("control_unavailable")
                    or self._check_source_unreadable() is not None):
                return True
            receipt = pending.receipt
            if receipt and pending.confirmed:
                if pending.choice is not None:
                    self._record_alphaark_receipt(pending.choice, receipt)
                if receipt.kind == "refresh":
                    for slot in range(SHOP_SLOTS):
                        self._held_shop_actions.pop(ACT_BUY_START + slot, None)
                self._record_boss_animation(receipt)
            if receipt is not None and receipt is self._unconfirmed_equip:
                self._unconfirmed_equip = None
            if pending.resynced and not pending.confirmed and receipt and receipt.kind in ("sell", "equip"):
                self.trace.retired_drags += 1
                if receipt.kind == "sell":
                    self._sale_hold = (receipt.epoch, receipt.round)
            if on_status:
                reason = ("已收到本人完整回执" if pending.confirmed else
                          "新库存已使旧操作失效，未记为成功、不重放")
                if self._sale_hold == (self.state.match_epoch, self.state.round_num):
                    reason += "，本回合不再自动卖人"
                on_status(f"[回执保护] R{self.state.round_num} {reason}，按抓包状态重新决策")
        self._clear_receipt_wait()
        return False

    def _end_shadow(self):
        if self._shadow is not None:
            last_seq = self.state.last_seq
            self.state = self._shadow.authority
            self.state.last_seq = max(last_seq, self.state.last_seq)
            self._projected_state_id = id(self.state)
            self._shadow = None
            self._alphaark_layout_seen.clear()
            self._win32_bench_frame = None
            self._sale_for_offer = self._offer_vacancy = None
            if self.trace.degraded_reason in ("shadow_blocked", "shadow_stalled", "ack_timeout"):
                self.trace.degraded_reason = ""

    def _shadow_enabled(self):
        return (self.actor is not None and getattr(self.actor, "dry_run", True) is False and self.owner is not None
                and (self._receipt_context is not None or callable(self._shadow_context_factory))
                and getattr(self.brain, "brain_mode", "") != "mcp"
                and not str(getattr(self.source, "source_kind", "")).startswith("replay")
                and packet_shadow.enabled(self._read_manual_control_safe()))

    def _shadow_step(self, receipt, on_status, stop_event, live_state):
        s = self.state
        if self._shadow is None:
            self._shadow = packet_shadow.Shadow(s)
            self._shadow_status = on_status
        shadow = self._shadow

        def current():
            events = self.source.poll_events(timeout=0.)
            if events:
                self._consume_events(events)
            return (self._shadow is shadow and self._shadow_enabled()
                    and not self._retry_interrupted(stop_event) and not receipt.interrupted(s)
                    and shadow.turn == (s.match_epoch, s.round_num, s.my_seat, s.mode_id)
                    and not s.is_spectating and not s.decision_active and s.roster_known)

        def stop(reason):
            if self._shadow is not shadow:
                raise packet_shadow.ShadowSync()
            self._emit_status(f"[影子连打] {reason}，本轮停止输入", on_status)
            self._end_shadow()
            self.project_to_controller(phase="影子结束 · 停止输入", save_snapshot=False, refresh_advisor=False)
            raise packet_shadow.ShadowStop(reason)

        if not current():
            return stop("阶段或控制权变化")
        try:
            context = self._receipt_context
            if context is None:
                context = self._receipt_context = self._shadow_context_factory()
            screen, fix = packet_shadow.inspect_once(self, receipt, context, live_state, current)
            if not current():
                return stop("阶段或控制权变化")
            if screen is None:
                if fix not in ("装备替换已取消", "残留轮盘"):
                    return stop(fix)
                shadow.finish_shop = True
                shadow.receipt = receipt
                shadow.steps += 1
                self.state = deepcopy(s)
            else:
                self.state = shadow.advance(s, receipt, screen)
                self.state.shop_expanded = bool(screen.shop_expanded or fix == "打开商店")
            self._projected_state_id = id(self.state)
        except (AutoInputStopped, InputChannelError, packet_shadow.ShadowStop, packet_shadow.ShadowSync):
            raise
        except Exception as exc:
            return stop(f"单帧核查或推演未通过（{type(exc).__name__}）")
        self.trace.shadow_steps += 1
        self.trace.degraded_reason = ""
        suffix = "结束交易并继续摆位" if shadow.finish_shop else "按预计结果继续"
        self._emit_status(f"[影子连打] R{receipt.round} {receipt.kind} · {fix}，{suffix}", on_status)
        return True, False

    def _settle_action(self, prev_seq, label, retry, *, receipt, on_status, choice=None, **kwargs):
        """First finish/repair the original gesture. A timeout never hands an entire turn to OCR."""
        ok, paused = self._wait_ack_with_retry(
            prev_seq, label, retry, receipt=receipt, on_status=on_status, **kwargs)
        if self._shadow is not None:
            return ok, paused
        if (ok and receipt.kind == "refresh" and receipt.money == self.state.money
                and not receipt.free and receipt.shop != self.state.shop_cards and on_status):
            on_status(f"[抓包刷新] R{receipt.round} 本人完整货架已更换，余额仍为 {receipt.money} 金，已确认刷新")
        if not ok and not paused and not receipt.interrupted(self.state):
            if receipt.replacement_closed and self._hold_uncertain_equip(receipt, kwargs.get("stop_event")):
                self._closed_equip_slots[receipt.slot] = (receipt.epoch, receipt.round)
                return False, False
            control = self._read_manual_control_safe()
            guarded = control.get("block_risky_fallbacks", True)
            # The optional legacy equip path can wait for an independent inventory in packet mode.
            can_skip_equip = not receipt.is_beacon and not guarded and receipt.kind == "equip" and choice is not None
            if (getattr(self.brain, "brain_mode", "") != "mcp"
                    and (self.trace.degraded_reason == "ocr_confirmed_waiting_sync"
                         or self.trace.degraded_reason == "ack_timeout" and not can_skip_equip
                         or self.trace.degraded_reason == "manual_paused" and control.get("pending_commands")
                         or guarded and receipt.verified_unchanged)):
                self._guard_wait(f"「{label}」未同步", on_status, receipt=receipt, choice=choice)
        return ok, paused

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
        self._verified_move = None
        self._unconfirmed_deploy = None
        self._pending_move = self._pending_move_choice = None
        if receipt is None:
            receipt = (PendingReceipt(self.state, "layout", target=facing_target[:2], facing=facing_target[2])
                       if facing_target else PendingReceipt(self.state, ""))

        if receipt.is_beacon:
            # 消耗型装备无安全的重放或影子穿戴。失败仅挂起原回执，不重拖。
            if self._shadow is not None:
                raise packet_shadow.ShadowStop("信标必须核对真实库存")
            return self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event), False
        if (receipt.kind in packet_shadow.KINDS and self._shadow_enabled()
                and not getattr(receipt, "require_personal_sale", False)):
            stop = stop_event
            if self._shadow is None:
                # 首次只等原动作回执，跳过抢先 OCR、补点和通道重连。
                if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop, timeout=self.ack_timeout_sec):
                    return True, False
                if (receipt.rejected or receipt.interrupted(self.state) or self._retry_interrupted(stop)
                        or self._check_source_unreadable() is not None):
                    return False, False
                self.trace.ack_timeouts += 1
            return self._shadow_step(receipt, on_status, stop, live_state)

        def early_review() -> bool:
            try:
                status = self.source.status()
                if status.source_kind not in ("passive_sniffer", "local_bridge") or status.state != "active_plaintext":
                    return False
                if quick_aim and self._finish_pending_facing(
                        prev_seq, receipt, facing_target, stop_event=stop_event, on_status=on_status):
                    return True
                if quick_layout:
                    return self._try_layout_probe(
                        prev_seq, receipt, stop_event=stop_event, on_status=on_status)
                return self._finish_selected_purchase(
                    prev_seq, receipt, stop_event=stop_event, on_status=on_status)
            except (AutoInputStopped, InputChannelError):
                raise
            except Exception:
                if receipt.confirm_sent or receipt.aim_sent or receipt.layout_probe:
                    raise
                # Optional visual evidence can be unavailable during a transition.
                return False

        can_review = (retry_fn is not None and retries > 0 and self.ack_timeout_sec >= 2.0
                      and self._receipt_context is not None)
        quick_buy = can_review and receipt.kind == "buy" and not receipt.confirm_sent
        quick_aim = (can_review and receipt.kind == "layout" and facing_target is not None
                     and self.state.is_coop_mode and not receipt.aim_sent)
        quick_layout = can_review and receipt.kind in ("layout", "bench") and not receipt.aim_sent
        options = {"early_review": early_review} if quick_buy or quick_layout else {}
        if self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, **options):
            if receipt.layout_probe and on_status:
                on_status(f"[抓包自检] R{receipt.round} 本人完整 328 已确认原操作和自检移动，按新站位继续")
            if (quick_buy and receipt.confirm_sent) or (quick_aim and receipt.aim_sent):
                self.trace.ocr_assisted_acks += 1
                if on_status:
                    kind = "朝向" if quick_aim else "购买"
                    on_status(f"[抓包复核] {action_label} 已收到{kind}回执，继续抓包托管")
            return True, False
        if self.trace.degraded_reason != "ack_timeout":
            return False, False

        # Never run the legacy swipe or issue a fresh drag after the wheel was
        # positively identified and given a second direction gesture.
        attempts = 0 if receipt.aim_sent or receipt.layout_probe else max(0, int(retries))
        # The last pass is review-only, including when automatic retries are disabled.
        review_enabled = self._receipt_context is not None and receipt.layout_probe is None
        if (receipt.kind in ("sell", "sell_equip", "bench", "equip")
                and self._read_manual_control_safe().get("block_risky_fallbacks", True)):
            # A second drag needs a fresh check of the same source and recipient.
            attempts = min(1, attempts) if review_enabled else 0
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
                if not receipt.client_layout_seen and self._wait_for_ack_or_delta(
                        prev_seq, receipt, stop_event=stop_event, timeout=min(self.ack_timeout_sec, 1.0)):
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
                if receipt.verified_unchanged or receipt.replacement_closed:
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
            move_review = review_enabled and receipt.kind in ("layout", "bench")
            ui = self._probe_live_frame_ui() if facing_target is not None or move_review else (None, None)
            if move_review and ui[1] is True:
                # 实机复核模式下若仍有未经两帧 OCR 核验的详情栏/朝向轮盘滞留，禁止旧版盲滑、点红叉或重拖。
                break
            # 卖出复核已经在查名后确认详情关闭，不能再走通用的点空白逻辑。
            skip_overlay_gestures = move_review or (review_enabled and receipt.kind == "sell") or ui == (True, False)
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
            if review_enabled and receipt.kind in ("layout", "bench") and retry_fn is not None:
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
                if (live_state is not None and not is_shop_action and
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
                if review_enabled and receipt.kind == "sell":
                    from .packet_ocr_review import review_target
                    original = review_target(receipt, self.state, prev_seq)
                    if original is None or original.completed:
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
            action = receipt.describe(self.state)
            if receipt.kind == "refresh":
                on_status(f"[抓包复核] {action}，未取得完整刷新证据，停止补点")
            else:
                on_status(f"[抓包复核] {action} 可重试={receipt.can_retry(self.state)}")
        if self._force_continue_enabled() or (pause_on_timeout and not self._pause_after_error()):
            if self._receipt_context is not None and receipt.kind in ("layout", "bench"):
                self._pending_move = receipt
            if on_status is not None:
                on_status(f"[抓包等待] 「{action_label}」结果不明，不重复操作，等待对应回执")
            if (receipt.kind == "layout" and receipt.origin is None and receipt.target is not None
                    and receipt.slot is not None and self.state.is_coop_mode and self._force_continue_enabled()
                    and self._read_manual_control_safe().get("click_inspect_uncertain", True)):
                from .packet_ocr_review import movement_snapshot_current

                if (receipt.bench_entity_ids and receipt.bench_entity_ids == self.state.bench_entity_ids
                        and movement_snapshot_current(receipt, self.state)):
                    self._unconfirmed_deploy = receipt
            self.project_to_controller(phase="抓包等待 · 核对原动作", save_snapshot=True, refresh_advisor=False)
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

    def _commit_probe_step(self, receipt, pos, directions, pending, buffered, actions_log) -> bool:
        """Keep the plan in sync if the self-check already performed one of its intended moves."""
        probe = receipt.layout_probe
        if (not probe or not probe.confirmed or probe.step.plan_key is None
                or self.trace.degraded_reason or receipt.rejected or receipt.interrupted(self.state)):
            return False
        step = probe.step
        key = step.plan_key
        pos[key], directions[key] = step.target, step.facing
        pending.discard(key)
        buffered.discard(key)
        actions_log.append(f"自检换位 {receipt.board[step.origin]['name']} {step.origin}->{step.target} {step.facing}")
        return True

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
        rejected_equips: set[tuple[int, int | None]] | None = None,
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
            mc_now = self._read_manual_control_safe()
            preferences = (
                bool(mc_now.get("battle_sim_rerank", True)),
                normalize_battle_sim_preference(mc_now.get("battle_sim_preference")),
            )
            board_sig = (self._alphaark_board_signature(seat), *preferences)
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
                prep = self.state.current_prep
                from .rust_sim_search import observation
                observation(seat.state, self.state)
                if self.state.is_coop_mode:
                    control.is_coop = True
                    control.turn_started = prep.started_mono if prep and prep.known_start else None
                else:
                    control.turn_started = prep.started_mono if prep is not None else self.state.round_started_mono
                def search_stopped():
                    if stop_event is not None and stop_event.is_set():
                        return True
                    events = self.source.poll_events(timeout=0.)
                    if events:
                        self._consume_events(events)
                    state = self.state
                    return (turn != (state.match_epoch, state.round_num) or not state.is_rest_phase
                            or state.is_battle or state.is_ready or state.is_spectating or state.decision_active
                            or state.in_promo_pick or state.yielding_after_cancel or before != state.layout_snapshot())
                control.stopped = search_stopped
            before = self.state.layout_snapshot()
            layout = self.brain.layout(seat)
            rerank_note = layout.get("prep_note") or format_layout_rerank_note(layout)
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
        if layout.get("prep_simulated") or (rerank and rerank.get("reason") != "no_candidates"):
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
            if rerank.get("reason") == "interrupted_or_reserve":
                return st, False, False
            state = self.state
            if ((state.match_epoch, state.round_num) != turn or not state.is_rest_phase
                    or state.is_ready or state.is_battle or state.in_promo_pick
                    or state.is_spectating or state.decision_active or state.yielding_after_cancel
                    or before != state.layout_snapshot()):
                self.trace.degraded_reason = "phase_changed"
                if on_status is not None:
                    on_status("[抓包摆位] 推演期间局面已变化，取消当前计划并重新读盘")
                return st, False, False
        plan = list(layout.get("plan") or ())
        if not plan:
            seen.add(board_sig)
            return st, True, False

        targets: dict[int, tuple[tuple[int, int], str]] = {
            int(x["uid"]): ((int(x["cell"][0]), int(x["cell"][1])), str(x["dir"]))
            for x in plan
            if "uid" in x and "cell" in x and "dir" in x
        }
        pos: dict[int, tuple[int, int]] = {}
        cur_dir: dict[int, str] = {}
        model_names = {}
        for uid in targets:
            ident = self._resolve_alphaark_seat_identity(seat, uid)
            if not ident or ident.get("cell") is None:
                continue
            pos[uid] = (int(ident["cell"][0]), int(ident["cell"][1]))
            model_names[uid] = str(ident.get("canonical_name") or ident.get("name") or "")
            cur_dir[uid] = str(ident.get("dir") or "right")

        pending = {
            uid
            for uid, (t_cell, t_dir) in targets.items()
            if uid in pos and (pos[uid] != t_cell or cur_dir.get(uid) != t_dir)
        }
        if not pending:
            seen.add(board_sig)
            if on_status is not None:
                on_status(f"[抓包摆位] {format_layout_source(layout)}，沿用当前站位")
            return st, True, False

        if on_status is not None:
            on_status(
                f"[抓包摆位] {format_layout_source(layout)}，需调整 {len(pending)} 名干员"
            )

        legal = {(int(c), int(r)) for c, r, _ in (seat.state.get("tiles") or ())}
        buffered: set[int] = set()
        max_moves = max(8, len(pending) * 3)
        record_move = getattr(self.brain, "record_reposition", None)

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
                lambda u, cand_cell: self._operator_tile_allowed_safe(model_names.get(u, ""), cand_cell),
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
            receipt = PendingReceipt(self.state, "layout", origin=src_cell, target=dest_cell,
                                     facing=dest_dir, name=op_name)
            if ack_retries > 0 and self._receipt_context is not None and receipt.board_entity_ids:
                receipt.next_layout_step = independent_step(
                    receipt, pos, targets, pending, legal,
                    lambda u, cell: self._operator_tile_allowed_safe(model_names.get(u, ""), cell), pinned=(),
                )
            ack_ok, paused = self._settle_action(
                prev_seq,
                move_label,
                _do_reposition,
                retries=ack_retries,
                pause_on_timeout=pause_on_timeout,
                on_status=on_status,
                stop_event=stop_event,
                live_state=st,
                facing_target=(dest_cell[0], dest_cell[1], dest_dir),
                receipt=receipt,
            )
            if self._commit_probe_step(receipt, pos, cur_dir, pending, buffered, actions_log):
                if callable(record_move):
                    probe = receipt.layout_probe.step
                    record_move(probe.origin, probe.target, rejected_equips=rejected_equips)
                if not ack_ok:
                    st = self.project_to_controller(phase="抓包自检 · 更新站位", save_snapshot=True,
                                                    refresh_advisor=True)
                    continue
            if not ack_ok:
                return st, False, paused

            if callable(record_move):
                record_move(src_cell, dest_cell, rejected_equips=rejected_equips)
            pos[uid] = dest_cell
            cur_dir[uid] = dest_dir
            if is_final:
                pending.discard(uid)
                buffered.discard(uid)
            elif step.is_buffer:
                buffered.add(uid)
            st = self.project_to_controller(phase="抓包终局换位同步", save_snapshot=True, refresh_advisor=True)

        # 记录本次换位/转向完成后的棋盘（含未能完成的部分），同一回合相同棋盘不要重规划。
        seen.add(board_sig)
        seen.add((self._alphaark_board_signature(seat, pos, cur_dir), *preferences))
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
            receipt = PendingReceipt(self.state, "layout", origin=src_cell, target=dest_cell,
                                     facing=dest_dir, name=op_name)
            if ack_retries > 0 and self._receipt_context is not None and receipt.board_entity_ids:
                receipt.next_layout_step = independent_step(
                    receipt, pos, targets, pending, legal_tiles,
                    lambda u, cell: self._operator_tile_allowed_safe(unit_names[u], cell), pinned=pinned_units,
                )
            ack_ok, paused = self._settle_action(
                prev_seq,
                move_label,
                _do_boss_reposition,
                retries=ack_retries,
                pause_on_timeout=pause_on_timeout,
                on_status=on_status,
                stop_event=stop_event,
                live_state=st,
                facing_target=(dest_cell[0], dest_cell[1], dest_dir),
                receipt=receipt,
            )
            if self._commit_probe_step(receipt, pos, cur_dirs, pending, buffered, actions_log):
                if not ack_ok:
                    st = self.project_to_controller(phase="抓包自检 · 更新站位", save_snapshot=True)
                    continue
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

    def _deploy_bench_summons_packet_fast(
        self,
        st: LiveScreenState,
        actions_log: list[str],
        *,
        dry_run: bool,
        stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
        max_summons: int = 3,
    ) -> tuple[LiveScreenState, int]:
        """在干员最终摆位与换位彻底完成后、点击就绪前最后一步免费部署待部署区召唤物。

        严格遵循盲审 13 号护栏：
        - 仅在无未确认回执、联机剩余时间 >= 8s、整备区存在 `is_summon` 时执行；
        - 从 `tokens.json` / `stages.json` 还原完整物理元数据与激活射击台 `noSummon` 掩码；
        - 使用专用回执 `deploy_summon`（校验 `summon_board_cells` 且兼容多副本堆叠保留原槽）；
        - 单回合最多部署 `max_summons`（默认 3）只，单只弹回换格最多试 2 次，失败绝不污染真干员黑名单或中断回合。
        """
        if (
            dry_run
            or self.actor is None
            or getattr(self.actor, "dry_run", False)
            or self.brain is None
            or self.owner is None
            or self.trace.degraded_reason
            or not self.state.roster_known
            or not self.state.is_rest_phase
            or self.state.is_ready
            or self.state.is_battle
            or self.state.in_promo_pick
            or self.state.is_spectating
            or self.state.decision_active
            or self._finishing_receipt()
        ):
            return st, 0

        turn = (self.state.match_epoch, self.state.round_num, self.state.my_seat)
        if self._summon_deploy_turn != turn:
            self._summon_deploy_turn = turn
            self._summon_deployed_count = 0
            self._summon_failed_slots.clear()
        if self._summon_deployed_count >= max_summons:
            return st, 0

        prep = self.state.current_prep
        if self.state.is_coop_mode and prep is not None and prep.known_start:
            rem = float(
                prep.status(time.monotonic(), is_alphaark=getattr(self.brain, "is_alphaark", False)).get(
                    "remaining_sec", 999.0
                )
            )
            if rem < 8.0:
                return st, 0

        from .summon_deploy import resolve_packet_summon_meta, select_summon_candidates

        deployed_now = 0
        vision_meta = getattr(getattr(getattr(self.owner, "vision", None), "matcher", None), "summon_meta", None)
        data_dir = getattr(self.owner, "data_dir", None)
        map_id = str(self.state.map_id or getattr(self.owner, "match_map_id", "") or "")

        while self._summon_deployed_count < max_summons:
            if stop_event is not None and stop_event.is_set():
                break
            mc = self._read_manual_control_safe()
            if mc.get("paused") or mc.get("pending_commands"):
                break
            if self.state.is_coop_mode and prep is not None and prep.known_start:
                rem = float(
                    prep.status(time.monotonic(), is_alphaark=getattr(self.brain, "is_alphaark", False)).get(
                        "remaining_sec", 999.0
                    )
                )
                if rem < 8.0:
                    break
            summon_slots = [
                slot
                for slot, bmeta in sorted(self.state.bench_units.items(), reverse=True)
                if bmeta.get("is_summon") and slot not in self._summon_failed_slots
            ]
            if not summon_slots:
                break

            progressed = False
            for slot in summon_slots:
                if self._summon_deployed_count >= max_summons:
                    break
                bmeta = self.state.bench_units.get(slot) or {}
                raw_name = str(bmeta.get("name") or "召唤物")
                owner_hint = ""
                b_uid = self.state.bench_entity_ids.get(slot)
                if b_uid is not None:
                    for b_cell, e_uid in self.state.board_entity_ids.items():
                        if e_uid == b_uid and b_cell in self.state.board_units:
                            owner_hint = str(self.state.board_units[b_cell].get("name") or "")
                            break
                smeta = resolve_packet_summon_meta(
                    raw_name,
                    data_dir=data_dir,
                    summon_meta_map=vision_meta,
                    owner_hint=owner_hint,
                )
                deploy_limit = max(1, int(smeta.get("deployLimit") or 1))
                already_on_board = sum(
                    1 for s_nm in self.state.summon_board_cells.values()
                    if s_nm == raw_name or s_nm == smeta.get("resolvedName")
                )
                if already_on_board >= deploy_limit:
                    self._summon_failed_slots.add(slot)
                    continue

                board_recs = {c: str(u.get("name") or "") for c, u in self.state.board_units.items()}
                cands = select_summon_candidates(
                    brain=self.brain,
                    summon_meta=smeta,
                    board_unit_records=board_recs,
                    board_unit_meta=self.state.board_units,
                    summon_board_cells=self.state.summon_board_cells,
                    used_cells=set(),
                    map_id=map_id,
                    data_dir=data_dir,
                )
                if not cands:
                    self._summon_failed_slots.add(slot)
                    continue

                disp_name = str(smeta.get("resolvedName") or raw_name)
                placed_ok = False
                for try_i, (tc, tr, tf) in enumerate(cands[:2]):
                    if stop_event is not None and stop_event.is_set():
                        break
                    if not self._prepare_live_action_view(
                        st, on_status=on_status, stop_event=stop_event, shop=False,
                    ):
                        break
                    if (tc, tr) in self.state.board_units or (tc, tr) in self.state.summon_board_cells:
                        continue
                    prev_seq = self.state.last_seq
                    receipt = PendingReceipt(
                        self.state, "deploy_summon", slot=slot, target=(tc, tr), facing=tf, name=raw_name,
                    )
                    label = (
                        f"免费部署召唤物 {disp_name} 整备#{slot}->({tc},{tr}) {tf}"
                        + (f" [换格#{try_i}]" if try_i > 0 else "")
                    )
                    if on_status is not None:
                        on_status(f"[抓包召唤物] R{st.round_num} {label}")
                    self.actor.deploy_from_bench(
                        slot, tc, tr, tf, shop_expanded=bool(st.shop_expanded), unit_name=disp_name,
                    )
                    self.trace.actions_executed += 1
                    if self._shadow is not None:
                        self._consume_events(self.source.poll_events(timeout=0.0) or [])
                        self.state.summon_board_cells[(tc, tr)] = raw_name
                        confirmed = True
                    else:
                        confirmed = self._wait_for_ack_or_delta(
                            prev_seq,
                            receipt,
                            stop_event=stop_event,
                            timeout=min(self.ack_timeout_sec, 2.0),
                        )
                    if confirmed or (tc, tr) in self.state.summon_board_cells:
                        actions_log.append(label)
                        self._summon_deployed_count += 1
                        deployed_now += 1
                        placed_ok = True
                        progressed = True
                        st = self.project_to_controller(
                            phase="抓包召唤物部署同步", save_snapshot=True, refresh_advisor=True,
                        )
                        break
                if not placed_ok:
                    self._summon_failed_slots.add(slot)
                else:
                    # 成功后回到外层 while 重扫（支持夜莺/罗比菈塔/凯瑟琳/白铁等多副本堆叠继续部署下一份）
                    break
            if not progressed:
                break

        return st, deployed_now

    def _pre_ready_expanded_shop_check(
        self,
        st: LiveScreenState,
        cfg: dict[str, Any],
        actions_log: list[str],
        *,
        board_changed_after_end: bool,
        stop_event: threading.Event | None,
        on_status: Callable[[str], None] | None,
        blocked: set[Any] | None = None,
        rejected_equips: set[tuple[int, int | None]] | None = None,
        price_finish: Any = None,
        review_command: bool | None = None,
    ) -> tuple[LiveScreenState, str]:
        """确认准备前强制保障商店处于展开状态并做一次识别，确认是否还需继续操作。

        返回 `(latest_state, verdict)`：
        - `"ready"`：已确认商店展开且无需继续操作，准许点击准备就绪；
        - `"recheck"`：发现需要继续操作或状态已变更，取消本次就绪并回流主循环；
        - `"stop"`：已离开休整期/已就绪/被中断，终止就绪点击。
        """
        turn = (self.state.match_epoch, self.state.round_num, self.state.my_seat)
        if self._pre_ready_shop_turn != turn:
            self._pre_ready_shop_turn = turn
            self._pre_ready_shop_checks = 0
            self._pre_ready_shop_sig = None

        prep = self.state.current_prep
        if self.state.is_coop_mode and prep is not None and prep.known_start:
            rem = float(
                prep.status(time.monotonic(), is_alphaark=getattr(self.brain, "is_alphaark", False)).get(
                    "remaining_sec", 999.0
                )
            )
            if rem < 3.5:
                return st, "ready"

        if self._pre_ready_shop_checks >= 2:
            return st, "ready"

        def _state_sig() -> tuple[Any, ...]:
            s = self.state
            return (
                s.match_epoch,
                s.round_num,
                s.my_seat,
                s.last_seq,
                s.money,
                s.free_refreshes,
                s.in_promo_pick,
                tuple(sorted((k, v.get("name"), bool(v.get("bought"))) for k, v in s.shop_cards.items())),
                tuple(sorted(s.board_units.keys())),
                tuple(sorted(s.summon_board_cells.keys())),
            )

        sig_before = _state_sig()
        was_collapsed = not bool(st.shop_expanded and self.state.shop_expanded)
        live_cam = self._requires_live_camera()
        if (
            self._pre_ready_shop_sig == sig_before
            and not was_collapsed
            and not board_changed_after_end
            and (not live_cam or self._probe_live_shop_expanded() is True)
        ):
            return st, "ready"

        # 1. 强制确保商店已展开
        if live_cam:
            opened = self._ensure_live_shop_open_if_needed(
                st, on_status=on_status, stop_event=stop_event,
            )
            if opened is None:
                return st, "recheck"
            if opened is True:
                was_collapsed = True
        elif was_collapsed and self.actor is not None and hasattr(self.actor, "ensure_shop_open"):
            self.actor.ensure_shop_open(False)
            st.shop_expanded = self.state.shop_expanded = True

        # 2. 实机在线抓包通道下，展开后消费最新到达的抓包事件，若状态变动立即取消就绪回流
        # （离线脚本测试源无真实摄像头，避免提前消费预留给 click_ready() 的下一帧脚本 ACK）
        if live_cam:
            for ev in self.source.poll_events(timeout=0.0):
                if ev.seq > self.state.last_seq:
                    self._consume_events([ev])
            if (
                not self.state.is_rest_phase
                or self.state.is_ready
                or self.state.is_battle
                or self.state.is_spectating
                or self.state.decision_active
            ):
                return st, "stop"
            if self.state.in_promo_pick or _state_sig() != sig_before:
                self._pre_ready_shop_checks += 1
                if on_status:
                    on_status(f"[准备前展开复核] R{st.round_num} 展开商店期间收到最新状态变更，取消就绪继续决策")
                st = self.project_to_controller(phase="准备前展开复核同步", save_snapshot=True, refresh_advisor=True)
                return st, "recheck"

        # 3. 存在实机画面与识别上下文时，在商店展开态执行一次实机画面识别（只读校验，绝不拿单帧 OCR 覆写权威抓包状态）
        ocr_found_change = False
        if (
            self._receipt_context is not None
            and self.owner is not None
            and getattr(self.owner, "vision", None) is not None
            and self.actor is not None
            and getattr(self.actor, "ctrl", None) is not None
        ):
            try:
                job = self.actor.ctrl.post_screencap().wait()
                img = job.get() if job.succeeded else None
            except Exception:
                img = None
            watching_mate = False
            if img is not None and getattr(img, "size", 0) > 0:
                watch_fn = getattr(self.owner, "_watching_teammate", None)
                if callable(watch_fn):
                    try:
                        watching_mate = bool(watch_fn(img))
                    except Exception:
                        watching_mate = False
            if img is not None and getattr(img, "size", 0) > 0 and not watching_mate:
                self.trace.ocr_calls += 1
                screen = self.owner.vision.read_state(
                    self._receipt_context, img, k=self._actor_scale(), read_shop=True,
                )
                ocr_invalid = (
                    bool(getattr(screen, "is_spectating", False))
                    or bool(getattr(screen, "shop_layout_conflict", ""))
                    or (
                        screen.round_num is not None
                        and st.round_num is not None
                        and screen.round_num != st.round_num
                    )
                )
                if not ocr_invalid:
                    if not screen.is_rest_phase or screen.is_ready or screen.is_battle:
                        return st, "stop"
                    if screen.in_promo_pick:
                        if live_cam:
                            for ev in self.source.poll_events(timeout=0.0):
                                if ev.seq > self.state.last_seq:
                                    self._consume_events([ev])
                        self._pre_ready_shop_checks += 1
                        if on_status:
                            on_status(f"[准备前展开复核] R{st.round_num} 展开商店识别到三选一弹窗，取消就绪继续操作")
                        st = self.project_to_controller(phase="准备前展开识别到三选一", save_snapshot=True, refresh_advisor=True)
                        return st, "recheck"
                    if not screen.shop_expanded:
                        if on_status:
                            on_status(f"[准备前展开复核] R{st.round_num} 识别确认商店尚未展开，取消就绪重试展开")
                        self._pre_ready_shop_checks += 1
                        return st, "recheck"
                    refresh_incomplete = bool(getattr(screen, "refresh_read_incomplete", False))
                    if (
                        (
                            not refresh_incomplete
                            and type(screen.free_refreshes) is int
                            and screen.free_refreshes > int(self.state.free_refreshes or 0)
                        )
                        or (
                            not refresh_incomplete
                            and type(screen.money) is int
                            and type(self.state.money) is int
                            and screen.money > self.state.money
                        )
                        or any(
                            not c.bought
                            and c.name
                            and not getattr(c, "uncertain", False)
                            and (slot not in self.state.shop_cards or bool(self.state.shop_cards[slot].get("bought")))
                            for slot, c in (screen.shop_cards or {}).items()
                        )
                    ):
                        ocr_found_change = True
                        if live_cam:
                            for ev in self.source.poll_events(timeout=0.0):
                                if ev.seq > self.state.last_seq:
                                    self._consume_events([ev])
                        if on_status:
                            on_status(
                                f"[准备前展开复核] R{st.round_num} 展开商店识别到可继续状态"
                                f"（余额={screen.money}, 免费刷新={screen.free_refreshes}），取消就绪重新决策"
                            )

        # 4. 仅在商店刚由收起展开、摆位/召唤物刚改动、或展开识别出新变化时，请模型再核验一次是否需要继续操作
        st = self.project_to_controller(phase="准备前展开商店复核", save_snapshot=False, refresh_advisor=False)
        if ocr_found_change:
            self._pre_ready_shop_checks += 1
            return st, "recheck"

        is_aa = bool(getattr(self.brain, "is_alphaark", False))
        should_redrive_brain = (
            price_finish is None
            and (
                (live_cam and (was_collapsed or board_changed_after_end))
                or ((not is_aa) and was_collapsed)
            )
        )
        if should_redrive_brain and self.brain is not None and self.owner is not None:
            mc_now = self._read_manual_control_safe()
            try:
                if getattr(self.brain, "is_alphaark", False):
                    held_shop, held_eq = self._held_for_turn()
                    eff_blocked = set(blocked) if blocked is not None else set(held_shop)
                    if review_command is False and getattr(st, "strategy_skill_ready", None):
                        eff_blocked.add("strategy_skill")
                    eff_rejected = (
                        set(rejected_equips)
                        if rejected_equips is not None
                        else {(i, None) for i in held_eq}
                    )
                    seat = self.brain.observe(self.owner, self._state_for_alphaark_observe(st))
                    choice = self.brain.decide(
                        seat,
                        st,
                        locked=set(),
                        blocked=eff_blocked,
                        auto_equip=bool(mc_now.get("auto_equip", True)),
                        rejected_equips=eff_rejected,
                        preview=True,
                    )
                    if getattr(choice, "kind", "end") != "end":
                        self._pre_ready_shop_checks += 1
                        if on_status:
                            on_status(
                                f"[准备前展开复核] R{st.round_num} 展开商店识别后模型建议继续「{getattr(choice, 'label', choice.kind)}」，"
                                "取消就绪继续执行"
                            )
                        return st, "recheck"
                elif hasattr(self.brain, "decide"):
                    act_chk, _ = self.brain.decide(st)
                    if isinstance(act_chk, int) and act_chk not in (ACT_END_TURTLE, ACT_END_BALANCED, ACT_END_FRONTPUSH):
                        self._pre_ready_shop_checks += 1
                        if on_status:
                            on_status(f"[准备前展开复核] R{st.round_num} 展开商店识别后模型建议继续操作，取消就绪继续执行")
                        return st, "recheck"
            except (StopIteration, Exception):
                pass

        self._pre_ready_shop_sig = _state_sig()
        if on_status:
            on_status(f"[准备前展开复核] R{st.round_num} 已在商店展开状态下完成识别，确认无需继续操作")
        return st, "ready"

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

        def _model_name(piece):
            display = str(piece.get("name") or "").strip()
            if getattr(brain, "is_alphaark", False) is True and hasattr(brain, "operator_name"):
                return brain.operator_name(display, piece)
            return display

        board_rows: list[dict[str, Any]] = []
        for (col, row), meta in sorted(st.board_units.items()):
            nm = _model_name(meta)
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
            nm = _model_name(bmeta)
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
                    "local_pick_receipt": st_m.local_pick_receipt,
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
        reward_key = (snap0["match_epoch"], snap0["round_num"], snap0["my_seat"],
                      event_id, tuple(snap0["options"]), snap0["turn_seq"])
        if (is_coop and not dry_run and self._coop_reward_submitted is not None
                and self._coop_reward_submitted[:-1] == reward_key
                and self._coop_reward_submitted[-1] in dict(avail)):
            return _stop("decision_confirmation_pending")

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
                snapshot["active"] and any(snapshot[key] != snap0[key]
                                           for key in ("round_num", "event_id", "options", "my_seat"))
            )

        def _click_point(pt: tuple[int, int], label: str, opt_idx: int) -> str | None:
            # OCR、推理及两次点击之间，后台线程可能已更新选奖顺位或进入下一屏。
            if is_coop:
                # Reading the button can take longer than receiving the local result.
                _drive_poll()
            if _manual_blocked():
                return "manual_control"
            latest = _snapshot_decision()
            if self.state.is_spectating:
                return "spectator"
            if (_decision_changed(latest) or not latest["active"] or not latest["is_my_turn"] or latest["is_battle"]
                    or (is_coop and latest["turn_seq"] != snap0["turn_seq"])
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
                # The next decision packet may precede the end of the fight animation.
                # Only use geometry when there is evidence that a card row is visible.
                if (getattr(self.source, "source_kind", "") in ("passive_sniffer", "local_bridge")
                        and controller is not None and confirm_pt is None and not (loc and loc.get("all_matches"))):
                    return None, None, None, "solo_waiting_cards"
                return best_c, _solo_fallback_point(int(best_c["opt_idx"])), confirm_pt, "solo_geometry_fallback"

            # 联机 6选1：使用最高顺位可定位卡（首选未定位时自动顺延次优可定位卡）
            if loc and loc.get("matched") and loc["matched"].get("tap_point"):
                self._coop_locate_miss = None
                hit = loc["matched"]
                hit_idx = int(hit["opt_idx"])
                chosen_c = next((c for c in cur_ranked if int(c["opt_idx"]) == hit_idx), None)
                if chosen_c is None:
                    return None, None, None, "coop_unavailable"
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

        def _wait_decision_ack(seq_before: int, timeout: float) -> tuple[bool, dict[str, Any]]:
            deadline = time.monotonic() + timeout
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
                # 已被队友选走时，在原排序中顺延到剩余可定位项。
                cur_ranked = [c for c in cur_ranked if int(c["opt_idx"]) in available]
                if not cur_ranked:
                    break
                chosen_card, tap_pt, confirm_pt, loc_mode = _locate_for_ranked(cur_ranked, cur_img)
                if loc_mode == "solo_waiting_cards":
                    self._emit_status(f"[单人选奖等待] {event_id} 已收到选项，等待画面显示卡片", on_status=eff_on_status)
                    until = time.monotonic() + 5.0
                    for _ in range(12):
                        if time.monotonic() >= until:
                            break
                        time.sleep(.28)
                        _drive_poll()
                        now = _snapshot_decision()
                        if _manual_blocked():
                            return _stop("manual_control")
                        if (_decision_changed(now) or not now["active"] or not now["is_my_turn"]
                                or now["is_battle"] or now["my_seat"] != snap0["my_seat"]
                                or now["available_options"] != final_snap["available_options"]):
                            return _stop("decision_changed")
                        cur_img = _capture_frame()
                        if watching(cur_img):
                            return spectator
                        chosen_card, tap_pt, confirm_pt, loc_mode = _locate_for_ranked(cur_ranked, cur_img)
                        if loc_mode != "solo_waiting_cards":
                            break
                    if loc_mode == "solo_waiting_cards":
                        # Titles can be outside the vocabulary. Use the existing OCR layout
                        # reader only when it confirms all three slots, never on a blank frame.
                        try:
                            row = vis.read_reward_decision_screen(context, cur_img) if cur_img is not None else None
                        except Exception:
                            row = None
                        options = list(getattr(row, "options", ()) or ())
                        if (len(options) != 3 or str(getattr(row, "layout", "")).startswith("coop_")
                                or {getattr(o, "col_idx", None) for o in options} != {0, 1, 2}):
                            return _stop("solo_waiting_cards")
                        chosen_card = cur_ranked[0]
                        hit = next(o for o in options if o.col_idx == int(chosen_card["opt_idx"]))
                        if not getattr(hit, "available", True) or not getattr(hit, "tap_point", None):
                            return _stop("solo_waiting_cards")
                        tap_pt = tuple(hit.tap_point)
                        loc_mode = "solo_visible_row"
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
                    if blocked == "decision_changed":
                        final_snap = _snapshot_decision()
                        if not _decision_changed(final_snap) and _is_ack_confirmed(final_snap, seq_before):
                            ack_ok = True
                            break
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
                        hit = fresh.get("matched") or {}
                        btn = tuple(fresh["confirm_point"])
                        # The selected card rises. OCR can still read its inline button
                        # when the title is covered. Use the same local bounds as vision.
                        ih, iw = cur_img.shape[:2]
                        local_button = (not hit and not fresh.get("all_matches")
                                        and abs(btn[0] - tap_pt[0]) <= iw * .16
                                        and 0 < btn[1] - tap_pt[1] <= ih * .38
                                        and ih * .36 <= btn[1] <= ih * .95)
                        if not is_coop or hit.get("opt_idx") == chosen_card["opt_idx"] or local_button:
                            confirm_pt = btn
                    elif not is_coop and fresh:
                        exact = next(
                            (m for m in (fresh.get("all_matches") or ())
                             if int(m.get("opt_idx", -1)) == int(chosen_card["opt_idx"])),
                            None,
                        )
                        if exact and exact.get("tap_point"):
                            tap_pt = (int(exact["tap_point"][0]), int(exact["tap_point"][1]))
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
                if is_coop:
                    self._coop_reward_submitted = (*reward_key, int(chosen_card["opt_idx"]))
                    self._emit_status(
                        f"[联机选奖] 已点击确认键 @{confirm_pt}，等待本机选奖结果（event={event_id or '-'}）",
                        on_status=eff_on_status,
                    )
            # One early re-read for the button animation. Once submitted, spend
            # the remaining budget on receipts only, never on a second confirm.
            timeout = ack_timeout_sec
            if is_coop and not attempt:
                timeout = min(0.4, timeout) if confirm_pt is None else 2 * timeout
            ack_ok, final_snap = _wait_decision_ack(seq_before, timeout)
            if self.state.is_spectating:
                return spectator
            if _decision_changed(final_snap):
                return _stop("decision_changed")
            if _manual_blocked():
                return _stop("manual_control")
            if ack_ok or (is_coop and confirm_pt is not None
                          and int(chosen_card["opt_idx"]) in dict(final_snap["available_options"])):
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
        if is_coop and observed_opt is None and not final_snap["active"]:
            receipt = final_snap.get("local_pick_receipt")
            expected = (snap0["match_epoch"], snap0["round_num"], snap0["my_seat"],
                        snap0["event_id"], tuple(snap0["options"]))
            if (receipt and receipt[:5] == expected and receipt[5] > snap0["decision_seq"]
                    and final_snap["round_num"] == snap0["round_num"]
                    and final_snap["my_seat"] == snap0["my_seat"]):
                observed_opt = receipt[6]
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

    def _closed_equipment_ids(self, pending: PendingReceipt) -> tuple[int, int] | None:
        # A click, a teammate's packet or an old inventory never unlocks a slot.
        st = self.state
        if self._last_confirmed_step != (st.match_epoch, st.round_num, st.my_seat, st.last_seq):
            return None
        return pending.closed_equipment_ids(self._last_confirmed_inventory, st)

    @staticmethod
    def _allow_new_equip_target(control: dict) -> bool:
        return (control.get("force_continue") is True and control.get("auto_equip", True)
                and control.get("click_inspect_uncertain", True) and not control.get("control_unavailable")
                and not control.get("pause_before_ready") and not control.get("paused")
                and not control.get("pending_commands"))

    def _open_equip_targets(self, seat, pending: PendingReceipt) -> set[int]:
        """Allow only other recipients that agree with the live inventory and have room."""
        result = set()
        for kind in ("board", "bench"):
            board = kind == "board"
            records = self.state.board_units if board else self.state.bench_units
            for piece in seat.state.get(kind, ()):
                pos = tuple(piece.get("cell") or ()) if board else piece.get("slot")
                current = records.get(pos)
                identity = self._resolve_alphaark_seat_identity(seat, piece.get("uid"))
                if identity and identity.get("is_stand_in") is True:
                    if not current or current.get("is_stand_in") is not True:
                        continue
                    if current.get("canonical_name") != piece.get("name"):
                        continue
                    expected = dict(piece, name=current.get("name"), is_stand_in=True,
                                    canonical_name=piece.get("name"))
                else:
                    expected = piece
                if (pos != pending.recipient and current and not current.get("is_summon")
                        and current.get("name") == expected.get("name") and current.get("name")
                        and current.get("elite") == piece.get("elite")
                        and current.get("equip_items") == piece.get("items")
                        and isinstance(current.get("equip_items"), list)
                        and len(current["equip_items"]) < equip_capacity(piece["name"])
                        and identity == expected
                        and pending.inventory_id(self._last_confirmed_inventory,
                                                 "units" if board else "bench", pos, current)):
                    result.add(piece["uid"])
        return result

    def _hold_uncertain_equip(self, receipt: PendingReceipt, stop_event) -> bool:
        """Skip one unresolved item, without recording success or ending the economy phase."""
        st = self.state
        if (receipt.kind != "equip" or receipt.slot is None or receipt.slot not in receipt.bag
                or receipt.promo or not st.is_rest_phase or st.is_spectating or st.decision_active
                or st.is_question_round or not st.roster_known or not st.round_num
                or receipt.seat != st.my_seat or st.money is None or st.shop_cards != receipt.shop
                or not receipt.can_retry(st) or self._retry_interrupted(stop_event)
                or not self._force_continue_enabled()):
            return False
        turn = (st.match_epoch, st.round_num)
        if self._held_equip_slots.get(receipt.slot) == turn:
            return False
        self._held_equip_slots[receipt.slot] = turn
        self.trace.degraded_reason = ""
        return True

    def _finish_disputed_turn(self, cfg, stop_event, on_status):
        """Never move a piece using a disputed ledger. Check the live HUD before one Ready."""
        from .coop_support import is_coop_spectator_view

        gate, st, actor = self._receipt_finish, self.state, self.actor
        result = dict(ok=True, degraded=True, degraded_reason="receipt_finish", round=st.round_num,
                      ready_clicked=False, actions=[])
        if cfg.get("dry_run") or gate.submitted or time.monotonic() < gate.next_check:
            return result
        gate.next_check = time.monotonic() + 2.
        if actor is None or getattr(actor, "dry_run", False):
            return result
        if (cfg.get("mode", "auto") != "auto" or not cfg.get("auto_ready", True)
                or cfg.get("pause_before_ready") or self._read_manual_control_safe().get("pause_before_ready")):
            return dict(result, waiting_for_ready=True)

        seq = st.last_seq

        def current():
            for ev in self.source.poll_events(timeout=0.):
                if ev.seq > st.last_seq:
                    self._consume_events([ev])
            mc = self._read_manual_control_safe()
            status = self.source.status()
            return (gate.turn == (st.match_epoch, st.round_num, st.my_seat) and gate.mode == st.mode_id
                    and type(st.my_seat) is int and 1 <= st.my_seat <= 4
                    and st.round_num and st.last_seq == seq and st.is_rest_phase
                    and st.roster_known and st.hp != 0 and (not st.is_coop_mode or (st.hp or 0) > 0)
                    and any(u.get("name") and not u.get("uncertain") and not u.get("is_summon")
                            for u in st.board_units.values())
                    and not (st.is_battle or st.is_spectating or st.decision_active or st.is_question_round
                             or st.in_promo_pick or st.is_ready or st.yielding_after_cancel)
                    and not (stop_event and stop_event.is_set())
                    and mc.get("force_continue") is True and mc.get("click_inspect_uncertain", True)
                    and not any(mc.get(k) for k in ("paused", "pending_commands", "control_unavailable", "pause_before_ready"))
                    and status.source_kind in ("passive_sniffer", "local_bridge")
                    and status.state in ("active_plaintext", "listening")
                    and not (status.fallback_recommended or status.unknown_ids or status.last_error or self.source.is_eof()))

        try:
            if not current():
                return result
            vis, ctx = self.owner.vision, self._receipt_context
            factory = cfg.get("packet_review_context")
            if ctx is None and callable(factory):
                ctx = factory()
            if ctx is None:
                return result
            remaining = None
            for i in range(2):
                if i:
                    time.sleep(.2)
                    if not current():
                        return result
                job = actor.ctrl.post_screencap().wait()
                img = job.get() if job.succeeded else None
                if (img is None or img.shape[:2] != (actor.h, actor.w)
                        or (st.is_coop_mode and is_coop_spectator_view(img))
                        or not vis.has_ready_button_fast(img, actor.k) or vis.has_detail_panel(img)):
                    return result
                self.trace.ocr_calls += 1
                with vis.same_frame_ocr(ctx, img):
                    if (vis.is_sell_overlay_visible(ctx, img) or vis.has_facing_prompt(ctx, img, include_sell=True)
                            or vis.read_equip_replace_cancel(ctx, img) is not None):
                        return result
                    screen = vis.read_state(ctx, img, k=actor.k, controls_only=True, preserve_camera=True)
                # A sale might have removed the last unit. Require independent
                # positive deployment evidence even if the packet board is full.
                cap = st.deploy_cap or getattr(getattr(self.brain, "env", None), "deploy_cap", None)
                left = screen.remaining_deploy
                if (not screen.is_rest_phase or screen.round_num != st.round_num
                        or screen.is_battle or screen.is_ready or screen.is_question_round
                        or screen.in_promo_pick or screen.promo_picked or screen.upgrade_pending
                        or not _ready_label(screen.raw_ready)
                        or type(left) is not int or left < 0 or (i and remaining != left)
                        or (left and (type(cap) is not int or left >= cap))):
                    return result
                remaining = left
            if not current():
                return result
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception as exc:
            if on_status:
                on_status(f"[回执保护] 阵容与就绪复核失败，未点击（{type(exc).__name__}）")
            return result
        # Reserve before dispatch. Even an input channel exception cannot authorize a replay.
        gate.submitted = True
        actor.click_ready()
        st.record_ready_submission()
        self.trace.actions_executed += 1
        if on_status:
            on_status(f"[回执保护] R{st.round_num} 两帧确认已有部署及准备按钮，保留阵容，仅点击一次就绪")
        return dict(result, actions=["复核后就绪"], ready_clicked=True)

    def _same_solo_ready_button(self, prev_seq, receipt, stop_event) -> bool:
        """A missing ACK alone cannot authorize another Ready tap."""
        turn = (receipt.epoch, receipt.round, receipt.seat)
        if (self._receipt_context is None or receipt.kind != "ready" or not receipt.seat
                or type(receipt.money) is not int or receipt.money != 0 or self.ack_timeout_sec < 1.5
                or self._ready_recheck_turn == turn or getattr(self.actor, "dry_run", True)):
            return False
        original_mode = self.state.mode_id
        if not str(original_mode or "").startswith("mode_single_"):
            return False

        def current():
            p = self.state
            if (self.trace.degraded_reason or (stop_event is not None and stop_event.is_set())
                    or p.last_seq != prev_seq or p.mode_id != original_mode or p.is_ready or p.is_battle
                    or not p.is_rest_phase or p.decision_active or p.is_spectating or p.is_question_round
                    or p.in_promo_pick or not p.roster_known or not p.board_units
                    or not receipt.can_retry(p)):
                return False
            mc = self._read_manual_control_safe()
            status = self.source.status()
            return (status.source_kind in ("passive_sniffer", "local_bridge")
                    and status.state == "active_plaintext" and not self.source.is_eof()
                    and not status.fallback_recommended and not status.unknown_ids and not status.last_error
                    and not mc.get("control_unavailable") and not mc.get("pause_before_ready")
                    and not mc.get("pending_commands") and not mc.get("paused")
                    and mc.get("force_continue") is True and mc.get("click_inspect_uncertain", True))

        try:
            vis, actor = self.owner.vision, self.actor
            for i in range(2):
                # Drain late 307/302s between two independent client captures.
                if (not current() or self._wait_for_ack_or_delta(
                        prev_seq, receipt, stop_event=stop_event, timeout=.2 if i else 0.) or not current()):
                    return False
                job = actor.ctrl.post_screencap().wait()
                img = job.get() if job.succeeded else None
                if (img is None or img.shape[:2] != (actor.h, actor.w)
                        or not vis.has_ready_button_fast(img, actor.k) or vis.has_detail_panel(img)):
                    return False
                self.trace.ocr_calls += 1
                screen = vis.read_state(self._receipt_context, img, k=actor.k, read_shop=True,
                                        controls_only=True, preserve_camera=True)
                if (not screen.is_rest_phase or screen.is_battle or screen.is_ready or screen.is_question_round
                        or screen.round_num != receipt.round or screen.in_promo_pick or screen.promo_picked
                        or screen.upgrade_pending or not _ready_label(screen.raw_ready)):
                    return False
                # controls_only 不包含余额。补点要求同帧再次证实零金，读不清也不重放。
                money = screen.money
                if money is None:
                    money = vis.read_money(self._receipt_context, img, k=actor.k)
                if type(money) is not int or money != 0:
                    return False
            return (not self._wait_for_ack_or_delta(prev_seq, receipt, stop_event=stop_event, timeout=0.)
                    and current())
        except Exception:
            return False

    def _ready_input_still_current(self, st: LiveScreenState, stop_event: threading.Event | None) -> bool:
        """The game can auto-start between our last decision and the Ready tap."""
        state = self.state
        if not self._requires_live_camera():
            return not state.yielding_after_cancel
        before = state.layout_snapshot()
        sync_seq = self._shadow_sync_seq
        turn = (state.match_epoch, st.round_num, state.my_seat)
        # Non-blocking: use events already queued, never reserve seconds for Ready.
        for ev in self.source.poll_events(timeout=0.0):
            if ev.seq > state.last_seq:
                self._consume_events([ev])
        if self._check_source_unreadable() is not None or self._retry_interrupted(stop_event):
            return False
        if self._shadow_sync_seq != sync_seq:
            raise packet_shadow.ShadowSync()
        if self._shadow is not None and not self._shadow_enabled():
            raise packet_shadow.ShadowStop("人工接管或影子已关闭")
        if state.yield_changed_ready_layout():
            return False
        if state.layout_snapshot() != before:
            self._alphaark_layout_seen.clear()
            self._emit_status("[抓包摆位] 准备前收到新的站位或朝向，取消旧操作并重新读盘")
            return False
        return bool(
            turn == (state.match_epoch, state.round_num, state.my_seat)
            and state.is_rest_phase and not state.is_ready and not state.is_battle
            and not state.is_spectating and not state.decision_active and not state.in_promo_pick
        )

    def _mcp_packet_action(self, st, blocked, stop_event):
        # A human/agent response can arrive many seconds after the snapshot.
        state = self.state
        original = (state.match_epoch, state.round_num, state.my_seat, state.last_seq)

        def check_current() -> None:
            for event in self.source.poll_events(timeout=0.0):
                if event.seq > state.last_seq:
                    self._consume_events([event])
            if (self._retry_interrupted(stop_event) or self._check_source_unreadable() is not None
                    or original != (state.match_epoch, state.round_num, state.my_seat, state.last_seq)
                    or state.is_spectating or state.is_ready or state.is_battle or state.decision_active
                    or not (state.is_rest_phase or state.in_promo_pick)):
                raise RuntimeError("抓包局面已变化，取消旧 MCP 决策")

        return self.owner._choose_action_via_mcp(self.brain, st, blocked, check_current=check_current)

    def _try_recover_missing_map(self, *, on_status: Callable[[str], None] | None = None) -> str | None:
        """抓包缺失开局 s2c:300（如局中重连换端口）时，优先采用工作台已锁地图，否则尝试实机画面自动识图。"""
        st = self.state
        anchor = (st.match_epoch, st.round_num, st.my_seat)
        if st.map_id or st.is_spectating:
            return None
        mid = str(getattr(self.owner, "match_map_id", "") or "").strip()
        if not mid and callable(getattr(self.owner, "_observe_board_map", None)):
            ctrl = getattr(self.actor, "ctrl", None) if self.actor is not None else None
            if ctrl is not None and hasattr(ctrl, "post_screencap"):
                vis = getattr(self.owner, "vision", None)
                ctx = self._receipt_context
                for attempt in range(2):
                    if attempt:
                        time.sleep(0.16)
                    try:
                        frame = ctrl.post_screencap().wait().get()
                    except Exception:
                        break
                    if frame is None or not getattr(frame, "size", 0):
                        break
                    shop_exp = True
                    if ctx is not None and vis is not None and callable(getattr(vis, "is_shop_expanded", None)):
                        try:
                            shop_exp = bool(vis.is_shop_expanded(ctx, frame, getattr(self.actor, "k", 1.0)))
                        except Exception:
                            shop_exp = True
                    try:
                        if self.owner._observe_board_map(frame, shop_exp, self.brain):
                            break
                    except Exception:
                        break
                mid = str(getattr(self.owner, "match_map_id", "") or "").strip()
        dec = getattr(self.source, "_decoder", None)
        if (not mid or st is not self.state or st.map_id or st.is_spectating
                or anchor != (st.match_epoch, st.round_num, st.my_seat)
                or getattr(dec, "map_id", "") not in ("", None, mid)):
            return None
        st.map_id = mid
        if dec is not None and not getattr(dec, "map_id", ""):
            try:
                dec.map_id = mid
            except Exception:
                pass
        if on_status is not None:
            on_status(f"[抓包地图恢复] 已自动锁定本局地图 {mid}，继续本回合决策")
        return mid

    def run_single_turn(self, cfg, *, stop_event, on_status=None):
        """Keep a live one-turn listener alive while its own receipt is missing."""
        cfg = dict(cfg, mode="single", auto_ready=False, pause_before_ready=True)
        actions = []
        while True:
            result = self.execute_rest_turn_packet_fast(cfg, stop_event=stop_event, on_status=on_status)
            actions.extend(result.get("actions", ()))
            result["actions"] = list(actions)
            if not (cfg.get("wait_for_rest_phase") and result.get("packet_wait") and self._receipt_wait):
                return result
            pending = self._receipt_wait
            while not stop_event.is_set():
                if self.source.is_eof() or self._check_source_unreadable() is not None:
                    return result
                events = self.source.poll_events(timeout=0.0)
                if events:
                    self._consume_events(events)
                if (pending.expired(self.state) or self.state.is_battle or self.state.is_ready
                        or self.state.is_spectating or self.state.decision_active):
                    return {**result, "ok": True, "packet_wait": False, "reason": "phase_changed"}
                if (not cfg.get("dry_run") and not cfg.get("pause_before_ready")
                        and self._check_rest_progress(self._read_manual_control_safe(), on_status)):
                    return result
                if not self._still_waiting(on_status):
                    self.project_to_controller(phase="抓包恢复", save_snapshot=True, refresh_advisor=True)
                    if (not self._finishing_receipt() and pending.receipt
                            and pending.receipt.promo and pending.receipt.kind == "buy"):
                        return {**result, "ok": True, "packet_wait": False, "degraded": False,
                                "degraded_reason": "", "reason": "offer_resolved", "trace": asdict(self.trace)}
                    break
                stop_event.wait(self.poll_interval_sec)
            if stop_event.is_set():
                return result

    def execute_rest_turn_packet_fast(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        stop_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """影子只在决策线程持锁期间存在；迟到库存打断旧计划并从真实盘面重新排序。"""
        self._shadow_status = on_status
        self._shadow_transition = False
        try:
            for _ in range(4):
                try:
                    return self._run_packet_turn(cfg, stop_event=stop_event, on_status=on_status)
                except packet_shadow.ShadowSync:
                    if self._shadow_transition:
                        return {"ok": True, "actions": [], "ready_clicked": False, "reason": "shadow_stop"}
                    if not self.state.is_rest_phase or self.state.is_ready or self.state.is_battle:
                        break
                except packet_shadow.ShadowStop as exc:
                    reason = "phase_changed" if str(exc) == "阶段已变化" else "shadow_blocked"
                    return {"ok": True, "degraded": True, "degraded_reason": reason,
                            "round": self.state.round_num, "actions": [], "ready_clicked": False}
            return {"ok": True, "actions": [], "ready_clicked": False, "reason": "phase_changed"}
        finally:
            if self._shadow is not None:
                self._end_shadow()
                self.project_to_controller(phase="影子结束 · 等待本人同步", save_snapshot=False, refresh_advisor=False)
            self._shadow_status = None
            self._shadow_context_factory = None

    def _run_packet_turn(self, cfg, *, stop_event, on_status):
        """
        抓包快速模式休整回合专用执行器：
          - 交易前核对未稳定的晋升牌和卡价冲突。正常动作等待协议回执，超时按需点查。
          - 演练、只读和离线回放不启动 OCR 复核。
        """
        cfg = dict(cfg or {})
        self._sync_ui_scale(cfg=cfg, owner=self.owner)
        dry_run = bool(cfg.get("dry_run", False))
        self._shadow_context_factory = cfg.get("packet_review_context") if not dry_run else None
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
        aa_blocked: set[Any] = set()
        aa_rejected_equips: set[tuple[int, int | None]] = set()
        closed_pair: tuple[PendingReceipt, int, tuple[int, int]] | None = None
        last_failed_sig: tuple[Any, ...] | None = None
        ready_clicked = False
        observe_aborted = False
        price_retried = False
        price_finish: tuple[int, int] | None = None
        map_recovered = False
        announced = self._announced_status

        entry_turn = (self.state.match_epoch, self.state.round_num)
        self._boss_refresh_guard = None
        self.source.open()
        init_events = self.source.poll_events(timeout=0.0)
        if init_events:
            self._consume_events(init_events)
            self._emit_first_packet_if_needed(on_status, announced, init_events)
        self._emit_capturer_ready_if_needed(on_status, announced)

        if self._shadow is not None:
            if not self._shadow_enabled():
                original = self._shadow.receipt
                self._end_shadow()
                self._guard_wait("影子继续已关闭或人工接管", on_status, receipt=original)
        if not dry_run and self._still_waiting(on_status):
            return self._waiting_result(actions_log)
        if self._finishing_receipt():
            return self._finish_disputed_turn(cfg, stop_event, on_status)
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

        if self.state.is_spectating or self.state.yielding_after_cancel:
            return {"ok": True, "actions": [], "ready_clicked": False,
                    "round": self.state.round_num,
                    "reason": "spectator" if self.state.is_spectating else "ready_cancelled"}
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
        model_finished = False
        if ready_only and entry_turn != (self.state.match_epoch, self.state.round_num):
            return {
                "ok": True, "degraded": False, "degraded_reason": "", "actions": [],
                "ready_clicked": False, "waiting_for_ready": False,
                "packet_status": asdict(self.source.status()), "trace": asdict(self.trace),
            }

        def sale_failure(paused):
            return {
                "ok": bool(paused), "paused": bool(paused), "failed_kind": "sell",
                "degraded": True, "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                "actions": actions_log, "ready_clicked": False,
                "packet_status": asdict(self.source.status()), "trace": asdict(self.trace),
            }

        def run_alphaark_layout(live):
            return self._reposition_alphaark_board_packet_fast(
                live, actions_log, dry_run=dry_run, ack_retries=ack_retries,
                pause_on_timeout=pause_on_timeout, stop_event=stop_event,
                on_status=on_status, rejected_equips=aa_rejected_equips,
            )

        layout_result = None
        refresh_rechecked = False
        last_decision_blocks: set[Any] | None = None
        last_rejected_equips: set[tuple[int, int | None]] | None = None
        last_command_enabled: bool | None = None
        while (max_steps is None or step_idx < max_steps) and not ready_only:
            step_idx += 1
            mc = self._read_manual_control_safe()
            if (not dry_run and not cfg.get("pause_before_ready")
                    and self._check_rest_progress(mc, on_status)):
                return dict(ok=False, actions=actions_log, ready_clicked=False, degraded_reason="rest_stalled")
            if mc.get("paused") or mc.get("pending_commands"):
                self._manual_offer = self._queued_reward = None
                self.trace.degraded_reason = "manual_paused"
                break

            if self._shadow is not None:
                events = self.source.poll_events(timeout=0.)
                if events:
                    self._consume_events(events)
                if self._shadow is None:
                    if self._shadow_transition:
                        raise packet_shadow.ShadowSync()
                    if entry_turn != (self.state.match_epoch, self.state.round_num) or self.state.is_battle or self.state.is_ready:
                        return {"ok": True, "actions": actions_log, "ready_clicked": False, "reason": "phase_changed"}
                    st = self.project_to_controller(phase="恢复抓包权威同步", save_snapshot=True, refresh_advisor=True)
                    aa_blocked.clear()
                    blocked.clear()
                elif not self._shadow_enabled():
                    self.trace.degraded_reason = "manual_paused"
                    break
                elif self._shadow.finish_shop:
                    model_finished = True
                    break

            unreadable = self._check_source_unreadable()
            if unreadable is not None:
                break

            if self.brain is None or st.round_num is None:
                break
            if self.state.yielding_after_cancel:
                return {"ok": True, "actions": actions_log, "ready_clicked": False,
                        "round": self.state.round_num, "reason": "ready_cancelled"}
            if self.state.decision_active or (not st.is_rest_phase and not st.in_promo_pick):
                break

            # A handoff rebuilds the local decision loop. Do not allow an
            # unconfirmed roll/toggle to be replayed on that same round.
            held, held_equips = self._held_for_turn()
            guard_fallback = not dry_run and mc.get("block_risky_fallbacks", True)
            current_turn = (self.state.match_epoch, self.state.round_num, self.state.my_seat)
            unverified_roll = ACT_REFRESH in held and self._missed_roll != current_turn
            unverified_gear = any(self._closed_equip_slots.get(i) != self._held_equip_slots[i] for i in held_equips)
            if guard_fallback and (unverified_roll or unverified_gear):
                self._guard_wait("上一动作仍未核实", on_status)
                self._receipt_wait.require_next_turn = True
                return self._waiting_result(actions_log)
            blocked.update(held)
            if held_equips:
                blocked.update((ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP))
            aa_blocked.update(held)
            sale_held = self._sale_hold == (self.state.match_epoch, self.state.round_num)
            # 后台只收集证据。交回决策线程后，在模型重新排序前最多处理一次。
            offer = self._queued_reward
            if offer is not None:
                try:
                    followup = None
                    if (not dry_run and not sale_held and not held and not held_equips and not cfg.get("pause_before_ready")
                            and cfg.get("mode", "auto") in ("auto", "single")
                            and not str(getattr(self.source, "source_kind", "")).startswith("replay")):
                        followup = self._sell_new_muelsyse(
                            offer.purchase, st, actions_log, stop_event=stop_event, on_status=on_status,
                            pause_on_timeout=pause_on_timeout, manual_offer=offer,
                        )
                finally:
                    self._queued_reward = None
                if followup is not None:
                    sold, paused = followup
                    if not sold:
                        return sale_failure(paused)
                st = self.project_to_controller(phase="满员领取后复核", save_snapshot=True, refresh_advisor=True)
                continue
            if sale_held:
                aa_blocked.add("sell")
                blocked.update(range(ACT_SELL_START, ACT_SELL_START + 10))
            redirected = False
            prev_seq = self.state.last_seq
            executed = False
            needs_ack = True
            action_label = ""
            should_end = False
            is_shop_action = False
            is_equip_action = False
            facing_target: tuple[int, int, str] | None = None
            promo_sale = False
            free_roll = False
            was_in_promo = bool(st.in_promo_pick)
            if self._sale_for_offer is not None:
                sale = self._sale_for_offer
                if not was_in_promo or sale.interrupted(self.state):
                    self._sale_for_offer = None
                elif (not sale.sale_departed(self.state) or sale.shop != self.state.shop_cards
                      or self.state.hand_full or self.state.level != sale.level
                      or self.state.equip_bag != sale.bag or self.state.mode_id != sale.mode_id
                      or set(self.state.bench_units) != set(sale.bench) - {sale.slot}):
                    self._guard_wait("腾位后的免费选项或整备名单有变化，等待本人库存", on_status)
                    return self._waiting_result(actions_log)
                elif self._offer_vacancy is None and sale.slot in sale.bench_entity_ids:
                    # 0.8.41 也可在抓包回合内直接腾位，同样只解锁原空位的一次领取。
                    self._offer_vacancy = (PendingReceipt(self.state, "buy"), sale.slot, sale.bench_entity_ids[sale.slot])
            receipt: PendingReceipt | None = None
            retry_action_fn: Callable[[], None] | None = None
            refresh_before_thumb: Any = None

            if getattr(self.brain, "is_alphaark", False) and self.owner is not None:
                try:
                    seat = self.brain.observe(self.owner, self._state_for_alphaark_observe(st))
                except Exception as exc:
                    if not map_recovered and "地图尚未确认" in str(exc):
                        map_recovered = True
                        if self._try_recover_missing_map(on_status=on_status):
                            st = self.project_to_controller(
                                phase="抓包地图已同步", save_snapshot=True, refresh_advisor=False
                            )
                            continue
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
                dispute = getattr(seat, "ambiguous_equipment", ())
                disputed = isinstance(dispute, tuple) and bool(dispute)
                if disputed and dry_run:
                    return {"ok": True, "degraded": True, "degraded_reason": "ambiguous_shop",
                            "ready_clicked": False, "actions": actions_log, "round": st.round_num}
                if disputed and not seat.slots:
                    self._guard_wait("多个装备列，未找到可核实的干员", on_status)
                    return self._waiting_result(actions_log)
                try:
                    rejected_now = aa_rejected_equips | {(i, None) for i in held_equips}
                    # Only a new, correlated personal inventory may narrow a hold.
                    # The global hold survives re-entry, an unrelated packet or a failed drag.
                    allowed_targets = set()
                    if closed_pair is not None:
                        prior, seq, ids = closed_pair
                        if prior.slot not in held_equips or self.state.last_seq != prev_seq:
                            closed_pair = None
                        elif prev_seq > seq:
                            if not self._allow_new_equip_target(mc) or self._closed_equipment_ids(prior) != ids:
                                closed_pair = None
                            else:
                                allowed_targets = self._open_equip_targets(seat, prior)
                                if allowed_targets:
                                    rejected_now.discard((prior.slot, None))
                                    rejected_now.update((prior.slot, uid) for uid in seat.pieces
                                                        if uid not in allowed_targets)
                    can_ocr_command = self._can_review_command(st, cfg, mc)
                    can_packet_command = self._can_execute_packet_command(st, cfg, mc)
                    command_enabled = can_packet_command or can_ocr_command
                    decision_blocks = aa_blocked
                    if not dry_run and not command_enabled and getattr(st, "strategy_skill_ready", None):
                        decision_blocks = aa_blocked | {"strategy_skill"}
                    last_decision_blocks = set(decision_blocks)
                    last_rejected_equips = set(rejected_now)
                    last_command_enabled = command_enabled
                    choice = self._decide_packet_choice(
                        seat,
                        self._state_for_alphaark_observe(st),
                        blocked=decision_blocks,
                        on_status=on_status,
                        auto_equip=bool(mc.get("auto_equip", True)),
                        rejected_equips=rejected_now,
                        ready_review_pct=0 if dry_run else live_ready_threshold(mc),
                        ready_review_actions=mc.get("ready_review_actions"),
                        preview=dry_run,
                    )
                except AlphaArkOfferFull as exc:
                    # Pausing before ready does not prohibit resolving a full free offer.
                    review = (self.state.can_review_full_offer and not dry_run and st.in_promo_pick
                              and st.hand_full and not held and not held_equips and not disputed
                              and mc.get("force_continue") and mc.get("click_inspect_uncertain"))
                    factory = cfg.get("packet_review_context")
                    direct = ((cfg.get("mode") == "single" and callable(factory))
                              or (cfg.get("mode", "auto") == "auto" and auto_ready
                                  and (mc.get("pause_before_ready") or cfg.get("pause_before_ready"))
                                  and self._receipt_context is not None))
                    choice = None
                    if review and direct:
                        try:
                            choice = self._review_full_offer_sale(
                                seat, st, decision_blocks, context_factory=factory,
                                stop_event=stop_event, on_status=on_status,
                            )
                        except (AutoInputStopped, InputChannelError):
                            raise
                        except Exception as error:
                            if on_status:
                                on_status(f"[抓包晋升] 无法核对腾位条件：{error}")
                    elif (review and self._receipt_context is not None
                          and cfg.get("mode", "auto") == "auto" and auto_ready):
                        self.trace.degraded_reason = "promo_full"
                        if on_status:
                            on_status(f"[抓包晋升] R{st.round_num} 整备已满，直接复核模型的腾位方案")
                    if choice is None:
                        observe_aborted = True
                        if on_status and self.trace.degraded_reason != "promo_full":
                            on_status(f"[抓包决策暂缓] {exc}")
                        break
                    promo_sale = True
                    prev_seq = self.state.last_seq
                except AlphaArkPriceMismatch as exc:
                    if disputed:
                        self._guard_wait("多个装备列且价格不符", on_status)
                        return self._waiting_result(actions_log)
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
                        if self.state.is_coop_mode:
                            code = ACT_BUY_START + exc.slot
                            if code in held or not self._force_continue_enabled():
                                observe_aborted = True
                                break
                            self._held_shop_actions[code] = (self.state.match_epoch, st.round_num)
                            st = self.project_to_controller(phase="抓包卡价复核 · 跳过冲突卡位",
                                                            save_snapshot=True, refresh_advisor=False)
                            if on_status:
                                on_status(f"[强制继续] R{st.round_num} 跳过价格冲突的「{exc.name}」，重新决策")
                            continue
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
                    if not map_recovered and "地图尚未确认" in str(exc):
                        map_recovered = True
                        if self._try_recover_missing_map(on_status=on_status):
                            st = self.project_to_controller(
                                phase="抓包地图已同步", save_snapshot=True, refresh_advisor=False
                            )
                            continue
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
                    if disputed:
                        self._guard_wait(f"多个装备列，未取得可核实的首选干员：{exc}", on_status)
                        return self._waiting_result(actions_log)
                    observe_aborted = True
                    if on_status is not None:
                        on_status(f"[抓包决策暂缓] AlphaArk 决策异常（不盲点就绪）: {exc}")
                    break
                decision = getattr(self.brain, "last_decision", None)
                if (not dry_run and not was_in_promo and not disputed and not refresh_rechecked
                        and not held and not held_equips and ACT_REFRESH not in decision_blocks
                        and isinstance(decision, dict) and decision.get("refresh_recheck") is True
                        and decision.get("round") == st.round_num and decision.get("action") == choice.kind):
                    refresh_rechecked = True
                    try:
                        quote = self._review_preferred_refresh(
                            st, context_factory=cfg.get("packet_review_context"), stop_event=stop_event,
                        )
                    except (AutoInputStopped, InputChannelError):
                        raise
                    except Exception as error:
                        if on_status:
                            on_status(f"[刷新复核] 费用未核实：{error}")
                        quote = "stop"
                    if quote == "retry":
                        st = self.project_to_controller(phase="刷新费用已同步", save_snapshot=True,
                                                        refresh_advisor=False)
                        if on_status:
                            on_status("[刷新恢复] 本人库存或免费次数已更新，按新报文重新决策")
                        continue
                    if quote == "stop":
                        observe_aborted = True
                        break
                    if isinstance(quote, tuple):
                        from .alphaark_policy import Choice
                        choice = Choice("refresh", "刷新商店（两帧确认免费）", {"kind": "refresh"})
                        st.refresh_button_center = quote
                        free_roll = True
                        prev_seq = self.state.last_seq
                    elif guard_fallback and choice.kind in ("sell", "bench", "equip", "field", "deploy"):
                        self._guard_wait("余额无法执行原刷新，未改动阵容", on_status)
                        return self._waiting_result(actions_log)
                action_label = str(getattr(choice, "label", "") or getattr(choice, "kind", ""))
                c_kind = str(getattr(choice, "kind", "") or "")
                if self._sale_for_offer is not None and c_kind != "offer":
                    self._guard_wait("腾位后未获得合法免费选项", on_status)
                    return self._waiting_result(actions_log)
                if disputed and c_kind != "buy":
                    self._guard_wait("多个装备列，首选不是可核实的干员购买", on_status)
                    return self._waiting_result(actions_log)
                if command_enabled and self._needs_command_review(st, c_kind, seat, choice, decision_blocks, control=mc):
                    if can_packet_command:
                        skill_status, skill_label = self._try_packet_commander_skill(
                            st, c_kind, seat, choice, decision_blocks,
                            control=mc, dry_run=dry_run, on_status=on_status, stop_event=stop_event,
                        )
                    else:
                        skill_status, skill_label = "degrade", ""
                    if skill_status == "ok":
                        layout_result = None
                        last_failed_sig = None
                        consecutive_logical_no_ack = 0
                        refresh_rechecked = price_retried = False
                        actions_log.append(skill_label)
                        st = self.project_to_controller(
                            phase="抓包主动指令同步", save_snapshot=True, refresh_advisor=True,
                        )
                        if st.in_promo_pick and round_entry_settle_sec > 0.0:
                            promo_end = time.monotonic() + (1.3 if not was_in_promo else 0.85)
                            while time.monotonic() < promo_end:
                                if stop_event is not None and stop_event.is_set():
                                    break
                                ev_p = self.source.poll_events(timeout=0.0)
                                if ev_p:
                                    self._consume_events(ev_p)
                                time.sleep(min(self.poll_interval_sec, max(0.01, promo_end - time.monotonic())))
                            st = self.project_to_controller(
                                phase="抓包主动指令三连同步", save_snapshot=True, refresh_advisor=True,
                            )
                        aa_blocked.clear()
                        continue
                    if skill_status == "retry":
                        st = self.project_to_controller(
                            phase="抓包主动指令重同步", save_snapshot=True, refresh_advisor=False,
                        )
                        continue
                    if skill_status == "phase_changed":
                        return {"ok": True, "actions": actions_log, "ready_clicked": False,
                                "degraded_reason": "phase_changed"}
                    if skill_status == "paused":
                        observe_aborted = True
                        break
                    if can_ocr_command:
                        # The OCR turn re-reads the shop, target and controls before
                        # any input. Never replay a packet choice across this handoff.
                        return {"ok": True, "degraded": True, "degraded_reason": "commander_review",
                                "ready_clicked": False, "actions": actions_log, "round": st.round_num}
                    if c_kind == "strategy_skill":
                        aa_blocked.add("strategy_skill")
                        continue
                choice_slot = getattr(choice, "slot", None)
                if choice_slot is None and c_kind == "buy":
                    choice_slot = (getattr(choice, "raw", None) or {}).get("slot")
                if c_kind == "sell" and ("sell" in decision_blocks or ACT_REFRESH in decision_blocks):
                    if on_status:
                        on_status("[回执保护] 前一笔交易待核实，已拦截自动卖牌，重新核对商店")
                    observe_aborted = True
                    break
                if self._shop_action_code(c_kind, choice_slot) in held:
                    observe_aborted = True
                    break
                if c_kind == "equip" and held_equips and (choice_slot is None or choice_slot in held_equips):
                    raw = getattr(choice, "raw", None) or {}
                    item = self._resolve_alphaark_seat_identity(seat, raw.get("item")) or {}
                    if (not closed_pair or choice_slot != closed_pair[0].slot
                            or raw.get("target") not in allowed_targets or item.get("slot") != choice_slot
                            or item.get("name") != closed_pair[0].bag[choice_slot]["name"]
                            or item.get("elite") is not closed_pair[0].bag[choice_slot].get("elite", False)):
                        observe_aborted = True
                        break
                    redirected = True
                # Publish the executor's actual choice before layout, gestures or
                # receipt waits. The next packet snapshot may already be a new round.
                decision = getattr(self.brain, "last_decision", None)
                publish = getattr(self.owner, "_save_ai_memory_snapshot", None)
                if isinstance(decision, dict) and decision.get("order") and callable(publish):
                    publish(phase="抓包决策预览" if dry_run else "抓包决策", min_interval=0.0)
                review = getattr(choice, "ready_review", "")
                if review and on_status and not dry_run:
                    on_status(f"[准备复核] R{st.round_num} {review}")
                if c_kind == "end":
                    if (
                        not dry_run
                        and live_ready_threshold(mc)
                        and layout_result is None
                    ):
                        # An end decision covers the board the model saw. Once
                        # pieces have moved, rank the confirmed board before Ready.
                        turn = (self.state.match_epoch, st.round_num, self.state.my_seat)
                        previous_len = len(actions_log)
                        st, ok, paused = run_alphaark_layout(st)
                        layout_result = (ok, paused)
                        if ok and len(actions_log) > previous_len:
                            if (turn != (self.state.match_epoch, self.state.round_num, self.state.my_seat)
                                    or not st.is_rest_phase or st.is_ready or st.in_promo_pick
                                    or self.state.is_battle or self.state.is_spectating
                                    or self._retry_interrupted(stop_event)
                                    or (max_steps is not None and step_idx >= max_steps)):
                                observe_aborted = True
                                break
                            if on_status:
                                on_status(f"[摆位复核] R{st.round_num} 换位已确认，按最终棋盘重新决策")
                            continue
                    should_end = True
                else:
                    is_shop_action = c_kind in ("buy", "offer", "refresh", "level", "upgrade", "freeze")
                    is_equip_action = c_kind == "equip"
                    if not dry_run and not disputed and not promo_sale and not free_roll and (
                            is_shop_action or c_kind in ("equip", "field", "deploy", "sell", "bench")):
                        if not self._prepare_live_action_view(
                            st, on_status=on_status, stop_event=stop_event, shop=is_shop_action,
                            shop_kind=c_kind,
                        ):
                            observe_aborted = True
                            break
                    if disputed:
                        origin = (self.state.match_epoch, st.round_num, self.state.my_seat)
                        try:
                            allowed = self._check_disputed_shop(choice, seat, st, stop_event, on_status)
                        except (AutoInputStopped, InputChannelError):
                            raise
                        except Exception as exc:
                            allowed = False
                            if on_status:
                                on_status(f"[商店复核] 检查中断，未购买：{exc}")
                        if not allowed:
                            if (origin != (self.state.match_epoch, self.state.round_num, self.state.my_seat)
                                    or self.state.is_battle or self.state.is_ready or self.state.is_spectating):
                                return {"ok": True, "actions": actions_log, "ready_clicked": False,
                                        "degraded_reason": "phase_changed"}
                            self._guard_wait("多个装备列，首选干员未通过本人库存与两帧核对", on_status)
                            return self._waiting_result(actions_log)
                        if on_status:
                            on_status(f"[商店复核] 多个装备列，库存及两帧均确认首选干员 #{choice_slot}")
                    if not dry_run and c_kind == "refresh" and self._should_sample_refresh():
                        refresh_before_thumb = self._capture_shop_strip_thumb()
                    if redirected:
                        # Recheck control after the drawer animation. Never replay a
                        # failed redirection or claim the original equip succeeded.
                        prior, _, ids = closed_pair
                        if (not self._allow_new_equip_target(self._read_manual_control_safe())
                                or self._retry_interrupted(stop_event) or self._check_source_unreadable() is not None
                                or self.state.last_seq != prev_seq or self._closed_equipment_ids(prior) != ids
                                or raw["target"] not in self._open_equip_targets(seat, prior)):
                            observe_aborted = True
                            break
                        closed_pair = None
                        if on_status:
                            on_status(f"[抓包复核] 本人库存确认装备 #{choice_slot} 仍在，原目标满装，按模型选择空位")
                    if on_status is not None and not dry_run:
                        on_status(f"[抓包动作] R{st.round_num} {action_label}")
                    executed, receipt = self._execute_alphaark_choice(choice, st, seat, dry_run=dry_run)
                    if free_roll and receipt is not None:
                        receipt.reviewed_free_roll = True
                    if promo_sale and executed:
                        self._sale_for_offer = receipt
                    needs_ack = receipt is not None
                    retry_action_fn = lambda _c=choice, _st=st, _seat=seat: self._execute_alphaark_choice(
                        _c, _st, _seat, dry_run=False
                    )
                    if not executed:
                        if guard_fallback:
                            self._guard_wait(f"「{action_label}」的执行条件未通过复核", on_status)
                            return self._waiting_result(actions_log)
                        self._block_alphaark_failed_choice(choice, aa_blocked, aa_rejected_equips)
                        sig = (c_kind, getattr(choice, "slot", None), str(getattr(choice, "raw", "")))
                        if sig == last_failed_sig:
                            break
                        last_failed_sig = sig
                        continue
            elif hasattr(self.brain, "predict_live_action"):
                if ACT_REFRESH in blocked:
                    blocked.update(range(ACT_SELL_START, ACT_SELL_START + 10))
                    blocked.add(ACT_SELL_EQUIP)
                if getattr(self.brain, "brain_mode", "") == "mcp":
                    if not self._read_manual_control_safe().get("auto_equip", True):
                        blocked.update((ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP))
                    try:
                        act, _val = self._mcp_packet_action(st, blocked, stop_event)
                    except Exception as exc:
                        if on_status:
                            on_status(f"[MCP] {exc}")
                        if isinstance(exc, TimeoutError) and not dry_run:
                            self.owner._pause_control(manual=True)
                        observe_aborted = True
                        break
                else:
                    act, _val = self.brain.predict_live_action(blocked)
                if (int(act) in held or (held_equips and int(act) in (ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP))
                        or (sale_held and ACT_SELL_START <= int(act) < ACT_SELL_START + 10)
                        or (ACT_REFRESH in blocked and (
                        ACT_SELL_START <= int(act) < ACT_SELL_START + 10 or int(act) == ACT_SELL_EQUIP))):
                    observe_aborted = True
                    break
                action_label = _action_label_from_id(int(act), self.brain)
                if act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                    should_end = True
                else:
                    allowed = dry_run or self.actor is None or self._can_execute_onnx_action(int(act))
                    sale = ACT_SELL_START <= int(act) < ACT_SELL_START + 10
                    is_shop_action = (
                        (ACT_BUY_START <= int(act) < ACT_BUY_START + SHOP_SLOTS)
                        or int(act) in (ACT_UPGRADE, ACT_REFRESH, ACT_FREEZE)
                    )
                    is_equip_action = int(act) in (ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_SELL_EQUIP)
                    if allowed and not dry_run and not self._prepare_live_action_view(
                        st, on_status=on_status, stop_event=stop_event, shop=is_shop_action,
                        shop_kind="refresh" if int(act) == ACT_REFRESH else "upgrade" if int(act) == ACT_UPGRADE else None,
                    ):
                        observe_aborted = True
                        break
                    if not dry_run and int(act) == ACT_REFRESH and self._should_sample_refresh():
                        refresh_before_thumb = self._capture_shop_strip_thumb()
                    if allowed and not sale and on_status is not None and not dry_run:
                        on_status(f"[抓包动作] R{st.round_num} {action_label}")
                    receipt = self._execute_onnx_action(int(act), st, dry_run=dry_run) if allowed else None
                    if sale and receipt is None and self._shadow is not None:
                        # 0.8.41 仍要求整备格投影及实体身份一致。无法定位时不发送出售。
                        self._shadow_step(PendingReceipt(self.state, "review"), on_status, stop_event, st)
                        st = self.project_to_controller(phase="影子连打 · 出售对象不明，只摆位",
                                                        save_snapshot=False, refresh_advisor=False)
                        model_finished = True
                        break
                    if receipt is not None and sale:
                        # Record the physical slot used for the gesture, not the compressed model index.
                        action_label = f"卖出#{receipt.slot}「{receipt.name}」"
                        if on_status:
                            on_status(f"[抓包动作] R{st.round_num} {action_label}")
                    executed = dry_run or receipt is not None
                    retry_action_fn = lambda _a=int(act), _st=st: self._execute_onnx_action(_a, _st, dry_run=False)
                    if not executed:
                        if guard_fallback and (allowed or int(act) == ACT_REFRESH):
                            self._guard_wait(f"「{action_label}」的执行条件未通过复核", on_status)
                            return self._waiting_result(actions_log)
                        if int(act) in blocked:
                            break
                        blocked.add(int(act))
                        if sale:
                            st = self.project_to_controller(phase="抓包卖出目标复核", refresh_advisor=False)
                        continue
            else:
                should_end = True

            if should_end:
                model_finished = True
                break

            if executed:
                layout_result = None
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
                    ack_ok, paused_manual = self._settle_action(
                        prev_seq,
                        action_label,
                        retry_action_fn,
                        retries=0 if redirected or promo_sale or free_roll else ack_retries,
                        pause_on_timeout=pause_on_timeout,
                        on_status=on_status,
                        stop_event=stop_event,
                        is_shop_action=is_shop_action,
                        is_equip_action=is_equip_action,
                        live_state=st,
                        facing_target=facing_target,
                        receipt=receipt,
                        choice=choice if getattr(self.brain, "is_alphaark", False) else None,
                    )
                    if self._shadow is not None:
                        if not ack_ok:
                            return self._waiting_result(actions_log)
                        # 只重投影视图，不能把预计的买入当成缪尔赛思成交或记录真实回执。
                        st = self.project_to_controller(phase="影子连打 · 临时推演", save_snapshot=False, refresh_advisor=False)
                        blocked.clear()
                        aa_blocked.clear()
                        continue
                    if not ack_ok:
                        if self._receipt_wait is not None:
                            return self._waiting_result(actions_log)
                        if (not paused_manual and receipt.ocr_arrival is not None
                                and self.trace.degraded_reason == "ocr_confirmed_waiting_sync"):
                            self._sell_reviewed_muelsyse(
                                receipt, actions_log, stop_event=stop_event, on_status=on_status,
                            )
                        if self._pending_move is receipt and getattr(self.brain, "is_alphaark", False):
                            self._pending_move_choice = choice
                        if (self._verified_move is not None and self._verified_move.receipt is receipt
                                and getattr(self.brain, "is_alphaark", False)):
                            self._verified_move.choice = choice
                        closed = (receipt.replacement_closed and not self.trace.degraded_reason
                                  and self._closed_equip_slots.get(receipt.slot) == (receipt.epoch, receipt.round))
                        if closed or (not paused_manual and self.trace.degraded_reason == "ack_timeout"
                                and getattr(self.brain, "is_alphaark", False)
                                and (max_steps is None or step_idx < max_steps)
                                and self._hold_uncertain_equip(receipt, stop_event)):
                            ids = self._closed_equipment_ids(receipt)
                            if ids:
                                closed_pair = (receipt, self.state.last_seq, ids)
                            if on_status:
                                policy = "暂时跳过" if ids else "本回合跳过"
                                reason = "已取消替换的装备" if closed else "未确认的装备"
                                on_status(f"[抓包恢复] R{receipt.round} {policy}{reason} "
                                          f"#{receipt.slot}，保留 {self.state.money} 金继续决策")
                            st = self.project_to_controller(phase="抓包复核 · 继续整备", save_snapshot=True,
                                                            refresh_advisor=True)
                            continue
                        if (receipt.kind == "equip" and not paused_manual
                                and self.trace.degraded_reason == "ack_timeout"):
                            self._unconfirmed_equip = receipt
                        if (not paused_manual and self.trace.degraded_reason == "ack_timeout"
                                and getattr(self.brain, "brain_mode", "") != "mcp"
                                and not receipt.interrupted(self.state)):
                            self._guard_wait(f"「{action_label}」未同步", on_status, receipt=receipt,
                                             choice=choice if getattr(self.brain, "is_alphaark", False) else None)
                            return self._waiting_result(actions_log)
                        code = self._shop_action_code(receipt.kind, receipt.slot)
                        if code is not None and not receipt.promo and (
                            receipt.kind in ("refresh", "freeze") or receipt.verified_unchanged
                            or (self.trace.degraded_reason == "ack_timeout" and self._force_continue_enabled())
                        ):
                            self._held_shop_actions[code] = (receipt.epoch, receipt.round)
                            if receipt.kind == "refresh":
                                self._missed_roll = ((receipt.epoch, receipt.round, receipt.seat)
                                                     if receipt.verified_unchanged else None)
                            if receipt.verified_unchanged:
                                # Do not commit a shadow action or fake a receipt.
                                st = self.project_to_controller(phase="抓包复核 · 跳过未生效操作", save_snapshot=True,
                                                                refresh_advisor=True)
                                continue
                            if on_status is not None:
                                scope = "同步前暂时跳过" if receipt.kind == "refresh" and self.state.is_coop_mode else "本回合将跳过"
                                safety = "，同时暂停自动卖牌" if receipt.kind == "refresh" else ""
                                on_status(f"[抓包复核] {scope}未确认的「{action_label}」，避免重复操作{safety}")
                        return {
                            "ok": bool(paused_manual),
                            "paused": bool(paused_manual),
                            "failed_kind": ("sell_board" if receipt.kind == "sell" and receipt.origin is not None
                                            else receipt.kind),
                            "degraded": True,
                            "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                            "actions": actions_log,
                            "ready_clicked": False,
                            "packet_status": asdict(self.source.status()),
                            "trace": asdict(self.trace),
                        }
                    self._record_boss_animation(receipt)
                    if receipt.is_beacon:
                        b_turn = (self.state.match_epoch, self.state.round_num, self.state.my_seat)
                        if self._coop_beacon_turn != b_turn:
                            self._coop_beacon_turn = b_turn
                            self._coop_beacon_gifts_sent = 0
                        self._coop_beacon_gifts_sent += 1
                    if receipt.kind == "refresh":
                        # A confirmed roll replaces the shelf. A new card in a
                        # previously blocked position is a different purchase.
                        for slot in range(SHOP_SLOTS):
                            self._held_shop_actions.pop(ACT_BUY_START + slot, None)
                        if (refresh_before_thumb is not None and self.state.is_coop_mode
                                and self.state.round_num in (14, 15) and not self.state.in_promo_pick):
                            self._boss_refresh_guard = (
                                self.state.match_epoch,
                                self.state.round_num,
                                self.state.my_seat,
                                time.monotonic(),
                                refresh_before_thumb,
                            )
                    if getattr(self.brain, "is_alphaark", False):
                        if (redirected and receipt.kind == "equip"
                                and receipt.bag.get(receipt.slot) != self.state.equip_bag.get(receipt.slot)):
                            self._held_equip_slots.pop(receipt.slot, None)
                            self._closed_equip_slots.pop(receipt.slot, None)
                        self._record_alphaark_receipt(choice, receipt)
                        refresh_rechecked = price_retried = False
                    st = self.project_to_controller(phase="抓包增量同步", save_snapshot=True, refresh_advisor=True)
                    if self._sale_for_offer is not None and receipt.kind == "buy" and receipt.promo:
                        self._sale_for_offer = None
                        if cfg.get("mode") == "single":
                            return {"ok": True, "actions": actions_log, "ready_clicked": False,
                                    "round": st.round_num, "reason": "offer_resolved",
                                    "packet_status": asdict(self.source.status()), "trace": asdict(self.trace)}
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
                    followup = self._sell_new_muelsyse(
                        receipt, st, actions_log, stop_event=stop_event, on_status=on_status,
                        pause_on_timeout=pause_on_timeout,
                    )
                    if followup is not None:
                        sold, paused = followup
                        if not sold:
                            return sale_failure(paused)
                        st = self.project_to_controller(phase="买后即卖确认", save_snapshot=True, refresh_advisor=True)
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

        if getattr(self.brain, "brain_mode", "") == "mcp" and not ready_only and not model_finished:
            observe_aborted = True
        # Rejected actions and the step budget cannot end a cooperative turn.
        if (self.state.is_coop_mode and not ready_only and not model_finished and not dry_run
                and not self.trace.degraded_reason and self._force_continue_enabled()):
            observe_aborted = True

        actions_before_post_shop = len(actions_log)
        # Reuse the reviewed layout, including a rejected move or interrupted turn.
        if layout_result is not None or (
            not ready_only and not self.trace.degraded_reason and not observe_aborted
            and not dry_run and getattr(self.brain, "is_alphaark", False)
        ):
            if layout_result is None:
                st, repo_ok, repo_paused = run_alphaark_layout(st)
            else:
                repo_ok, repo_paused = layout_result
            if repo_ok is None:
                observe_aborted = True
            elif not repo_ok:
                is_unsupported = self.trace.degraded_reason == _UNSUPPORTED_VERSION_REASON_CODE
                return {
                    "ok": False if is_unsupported else bool(repo_paused),
                    "failed_kind": "layout",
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
            st, deploy_ok = self._deploy_onnx_board_packet_fast(
                st, actions_log, dry_run=dry_run, stop_event=stop_event, on_status=on_status,
            )
            if deploy_ok is None:
                observe_aborted = True
            elif not deploy_ok:
                return {
                    "ok": False,
                    "failed_kind": "layout",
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
                        "failed_kind": "layout",
                        "paused": bool(boss_paused),
                        "degraded": True,
                        "degraded_reason": self.trace.degraded_reason or "ack_timeout",
                        "actions": actions_log,
                        "ready_clicked": False,
                        "packet_status": asdict(self.source.status()),
                        "trace": asdict(self.trace),
                    }

        # 干员最终摆位与换位彻底完成后、就绪前最后一步：免费部署待部署区召唤物
        summons_deployed = 0
        if (
            not ready_only
            and not self.trace.degraded_reason
            and not observe_aborted
            and not dry_run
            and self.brain is not None
        ):
            st, summons_deployed = self._deploy_bench_summons_packet_fast(
                st, actions_log, dry_run=dry_run, stop_event=stop_event, on_status=on_status,
            )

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
            not self.state.is_spectating and not self.state.yielding_after_cancel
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
        if can_finish and not waiting_for_ready and any(self._held_for_turn()) and not self.state.board_units:
            observe_aborted = True
        elif (can_finish and not waiting_for_ready and not ready_only and self.actor is not None):
            st, pre_verdict = self._pre_ready_expanded_shop_check(
                st,
                cfg,
                actions_log,
                board_changed_after_end=bool(len(actions_log) > actions_before_post_shop or summons_deployed > 0),
                stop_event=stop_event,
                on_status=on_status,
                blocked=last_decision_blocks,
                rejected_equips=last_rejected_equips,
                price_finish=price_finish,
                review_command=last_command_enabled,
            )
            if pre_verdict == "recheck":
                observe_aborted = True
            elif pre_verdict == "stop":
                can_finish = False
        if (can_finish and not observe_aborted and not waiting_for_ready and self.actor is not None
                and self._ready_input_still_current(st, stop_event)):
            prev_seq = self.state.last_seq
            if on_status is not None:
                on_status(f"[抓包动作] R{st.round_num} 准备就绪")
            ready_receipt = PendingReceipt(self.state, "ready")
            self.actor.click_ready()
            self.state.record_ready_submission()
            self.trace.actions_executed += 1
            actions_log.append("准备就绪")
            ready_clicked = True
            if self._shadow is not None:
                self._consume_events(self.source.poll_events(timeout=0.) or [])
            elif bool(cfg.get("defer_ready_popup", False)):
                # 混合全托管模式下点击「准备就绪」可能弹出本地「确认准备」二次弹窗（此时服务端尚未收包），
                # 有余额时仍由原弹窗节点处理。只有零余额且本人同回合两帧均未就绪才允许一次补点。
                confirmed = self._wait_for_ack_or_delta(
                    prev_seq, ready_receipt, stop_event=stop_event, timeout=min(self.ack_timeout_sec, 1.5),
                )
                if (not confirmed and ack_retries and cfg.get("mode") == "auto"
                        and self._same_solo_ready_button(prev_seq, ready_receipt, stop_event)):
                    self._ready_recheck_turn = (ready_receipt.epoch, ready_receipt.round, ready_receipt.seat)
                    self.actor.click_ready()
                    self.trace.actions_executed += 1
                    actions_log.append("复核后补点准备就绪")
                    if on_status:
                        on_status(f"[抓包就绪复核] R{st.round_num} 零余额且两帧仍显示准备就绪，已补点一次")
                    self._wait_for_ack_or_delta(prev_seq, ready_receipt, stop_event=stop_event, timeout=1.5)
            else:
                self._wait_for_ack_or_delta(prev_seq, ready_receipt, stop_event=stop_event)
            phase = "抓包已就绪" if self.state.is_ready or self.state.is_battle else "抓包等待就绪确认"
            st = self.project_to_controller(phase=phase, save_snapshot=True, refresh_advisor=True)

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
            handled_cancel = None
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
                if self.state.ready_cancel and self.state.ready_cancel != handled_cancel:
                    handled_cancel = self.state.ready_cancel
                    last_ready_round = None
                if self.state.is_battle or held_rest_turn != turn:
                    held_rest_turn = hold_announced_turn = None
                last_epoch = self.state.match_epoch

                mc = self._read_manual_control_safe()
                manual_block = bool(mc.get("paused") or mc.get("pending_commands"))
                pause_before_ready = bool(cfg.get("pause_before_ready") or mc.get("pause_before_ready"))
                hold_after_turn = pause_before_ready or not auto_ready_cfg
                held_this_round = held_rest_turn == turn and hold_after_turn
                resume_ready_only = held_rest_turn == turn and not hold_after_turn and not self.state.in_promo_pick
                if (
                    not manual_block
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
                    continue

                if (not cfg.get("dry_run") and not pause_before_ready and not held_this_round
                        and last_ready_round != self.state.round_num
                        and self._check_rest_progress(mc, on_status)):
                    break
                waiting = self._still_waiting(on_status)
                if self._finishing_receipt():
                    # A missing HUD is not a completed turn. Poll at normal speed
                    # between checks instead of exhausting max_rounds in a tight loop.
                    gate = self._receipt_finish
                    waiting = gate.submitted or time.monotonic() < gate.next_check
                can_run_turn = (
                    not waiting and not self.state.yielding_after_cancel
                    and (self.state.is_rest_phase or self.state.in_promo_pick)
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
                    if (res.get("packet_wait") or (res.get("degraded_reason") == "receipt_finish"
                            and not res.get("ready_clicked") and not res.get("waiting_for_ready")
                            and not cfg.get("dry_run"))):
                        # One interrupted step is still part of the current turn. Even
                        # max_rounds=1 must be able to consume the delayed receipt.
                        continue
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

                if self.source.is_eof() and (waiting or not self.state.is_rest_phase):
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
            if (
                self.state.decision_active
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


@dataclass
class _OcrRefresh:
    pending: tuple
    before: PendingReceipt
    seq: int
    expected_money: int
    confirmed: bool = False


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
        self._opening_capture_deadline: float | None = None
        self._opening_wait_logged = False
        self._last_ready_round: int | None = None
        self._handled_cancel: tuple[int, int, int, int] | None = None
        self._held_rest_turn: tuple[int, int | None] | None = None
        self._stream_loss = None
        # Pin an interrupted turn to recovery. Never send its economic action again
        # just because the pipeline re-entered before the client changed phases.
        self._recovery_turn: tuple[int, int | None] | None = None
        self._recovery_seat: int | None = None
        self._recovery_seq = 0
        self._recovery_sync_at: float | None = None
        self._gear_synced = False
        self._recovery_mode = None
        self._recovery_shop_shape: tuple[int | None, int | None] = (None, None)
        self._refresh_resynced = False
        self._ocr_refresh: _OcrRefresh | None = None
        self._full_offer: PendingReceipt | None = None
        self._full_offer_mode: str | None = None
        self._claimed_sale_offer = False
        self._promo_sale_reported = False
        self._ocr_position: PendingReceipt | None = None
        self._layout_synced = False
        self._deploy_sync: int | None = None
        self._resumed_deploy_turn: tuple[int, int] | None = None
        self._recovery_reason = ""
        self._recovery_kind = ""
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
        self._ui_opened_turn: tuple[int, int, int] | None = None
        self._seen_match_epoch: int = 0

    def set_screen_size(self, width: int, height: int) -> None:
        w, h = int(width or 0), int(height or 0)
        if w < 320 or h < 180:
            return
        with self._lock:
            self.pf.state.width = w
            self.pf.state.height = h

    def _handoff_verified_move(self) -> None:
        """Consume one visual result under the projection lock, before the first OCR decision."""
        proof, self.pf._verified_move = self.pf._verified_move, None
        if proof is None or self._recovery_reason != "ocr_confirmed_waiting_sync":
            return
        from .packet_ocr_review import movement_snapshot_current

        receipt = proof.receipt
        st = self.pf.state
        if (self._recovery_kind != receipt.kind or self._recovery_turn != (receipt.epoch, receipt.round)
                or not self.recovery_current(self._recovery_turn) or st.last_seq != proof.seq
                or not st.is_coop_mode or st.is_spectating or st.decision_active
                or st.my_seat is None or st.my_seat != receipt.seat or self._recovery_seat != st.my_seat
                or not movement_snapshot_current(receipt, st)):
            return
        control = self.pf._read_manual_control_safe()
        if (control.get("paused") or control.get("pending_commands") or control.get("control_unavailable")
                or not control.get("click_inspect_uncertain", True)):
            return
        if self.owner._adopt_verified_move_for_ocr(receipt, proof.reading):
            self._ocr_position = receipt
            if proof.choice is not None:
                self.pf._record_alphaark_receipt(proof.choice, receipt)
            self.owner._save_ai_memory_snapshot(phase="抓包复核 · 已更新干员位置", min_interval=0.0)
            if self.on_status:
                self.on_status(f"[抓包复核] 已更新「{receipt.name}」的位置记忆，继续本回合 OCR 操作")

    @contextmanager
    def suspend_projection_for_ocr(self):
        """OCR 兜底回合期间暂停后台投影写回 owner，避免与 OCR 账本并发冲突；但继续吸收协议包供下回合自动切回抓包。"""
        with self._lock:
            prev = self._projection_suspended
            self._projection_suspended = True
            self.pf._invalidate_hand_advice()
        try:
            if not prev and self.pf._verified_move is not None:
                with self._lock:
                    self._handoff_verified_move()
            yield
        finally:
            with self._lock:
                self._projection_suspended = prev
                if not prev:
                    self._ocr_refresh = None

    def seed_initial_map(self, map_id: str) -> None:
        mid = str(map_id or "").strip()
        if not mid:
            return
        with self._lock:
            if not self.pf.state.map_id:
                self.pf.state.map_id = mid
            if self.owner is not None and not getattr(self.owner, "match_map_id", None):
                self.owner.match_map_id = mid
            dec = getattr(self.source, "_decoder", None)
            if dec is not None and not getattr(dec, "map_id", ""):
                try:
                    dec.map_id = mid
                except Exception:
                    pass

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self.source.open()
            self.pf._advice_worker = ParallelAdvice()
            self._stop_event.clear()
            # 原生启动器此时就可能显示 listening，管理员确认和实际监听还没完成。
            self._opening_capture_deadline = (time.monotonic() + 20.0
                                              if callable(getattr(self.source, "capturer_runtime_info", None))
                                              else None)
            self._opening_wait_logged = False
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="stronghold-packet-bridge",
                daemon=True,
            )
            self._thread.start()

    def defer_opening(self) -> bool:
        """只推迟自动开局本次点击，下一次调度重新读连打设置和画面。"""
        if self._stop_event.is_set():
            return True
        deadline = self._opening_capture_deadline
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            self._opening_capture_deadline = None
            if self.on_status is not None:
                self.on_status("[开局等待超时] 抓包尚未就绪，继续开局，缺少协议时由 OCR 兜底")
            return False
        if not self._opening_wait_logged:
            self._opening_wait_logged = True
            if self.on_status is not None:
                self.on_status("[开局等待] 正在启动抓包，如有管理员确认请允许，最多等待 20 秒")
        return True

    def close(self) -> None:
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._started = False
            worker = self.pf._advice_worker
            self.pf._invalidate_hand_advice()
            self.pf._advice_worker = None
            self.pf._settle_battle_calibration(final=True)
            try:
                self.source.close()
            except Exception:
                pass
        if worker is not None:
            worker.close()

    def _manual_inventory_valid(self, p: dict[str, Any]) -> bool:
        """库存归一化会覆盖重复格。原始行也必须与本人的每个格位一一对应。"""
        s = self.pf.state
        if (p.get("seat") != s.my_seat or p.get("my_seat") != s.my_seat
                or p.get("view_seat") not in (None, s.my_seat) or p.get("mode_id") != s.mode_id
                or p.get("overflow_bench") or p.get("is_question_round")):
            return False
        for key, slots in (("bench", s.bench_entity_ids), ("shop_cards", s.shop_cards),
                           ("equip_bag", s.equip_entity_ids)):
            rows = p.get(key)
            if (not isinstance(rows, list) or len(rows) != len(slots)
                    or any(not isinstance(r, dict) or type(r.get("slot")) is not int
                           or r["slot"] not in slots or not r.get("name") or r.get("uncertain")
                           for r in rows)
                    or len({r["slot"] for r in rows}) != len(rows)):
                return False
            if key != "shop_cards" and any(type(r.get("entity_id")) is not int or r["entity_id"] <= 0
                                           or r["entity_id"] != slots[r["slot"]]
                                           for r in rows):
                return False
        units = p.get("units")
        return isinstance(units, list) and len(units) == len(s.board_units) + len(s.summon_board_cells)

    def _manual_offer_vacancy(self, event: PacketEvent) -> int | None:
        """满员复核中，核实本人只腾出一格、同一批免费选项仍在。"""
        before, s = self._full_offer, self.pf.state
        if (before is None or self._recovery_reason != "promo_full" or not s.is_coop_mode or not s.in_promo_pick
                or s.mode_id != self._full_offer_mode or not self.recovery_current(self._recovery_turn)
                or event.seq != s.last_seq or event.payload.get("restored_from_cache")
                or event.payload.get("incremental") or event.payload.get("unknown_ids")
                or event.payload.get("error") or event.payload.get("ok") is False or event.payload.get("success") is False
                or not self._manual_inventory_valid(event.payload) or s.equip_entity_ids != before.equip_entity_ids
                or s.level != before.level or type(before.money) is not int or s.money != before.money + 1
                or s.shop_cards != before.shop or s.board_units != before.board
                or s.board_entity_ids != before.board_entity_ids or s.equip_bag != before.bag
                or s.overflow_entity_ids or before.overflow_before
                or set(before.bench) != set(range(10)) or len(s.bench_units) != 9
                or not s.bench_units.keys() < before.bench.keys() or not 1 <= len(before.shop) <= 3
                or any(c.get("kind") != "operator" or not c.get("name") or c.get("price") != 0
                       or c.get("uncertain") or c.get("bought") for c in before.shop.values())):
            return None
        gone, = before.bench.keys() - s.bench_units.keys()
        if (before.bench[gone].get("is_summon") or not before.bench_entity_ids.get(gone)
                or any(before.bench[i] != u or not s.bench_entity_ids.get(i)
                       or before.bench_entity_ids.get(i) != s.bench_entity_ids[i] for i, u in s.bench_units.items())):
            return None
        return gone

    def _clear_recovery(self) -> None:
        self._promo_sale_reported = False
        if self._recovery_turn is not None:
            self.pf._manual_offer = None
        if self._recovery_turn is not None and self.pf.trace.degraded_reason == self._recovery_reason:
            self.pf.trace.degraded_reason = ""
        self._recovery_turn = None
        self._recovery_seat = None
        self._ocr_refresh = None
        self._recovery_seq = 0
        self._recovery_sync_at = None
        self._gear_synced = False
        self.pf._unconfirmed_equip = None
        self._recovery_mode = None
        self._recovery_shop_shape = (None, None)
        self._refresh_resynced = False
        self._full_offer = None
        self._full_offer_mode = None
        self._claimed_sale_offer = False
        self._ocr_position = None
        self._layout_synced = False
        self.pf._pending_move = self.pf._pending_move_choice = None
        self.pf._verified_move = None
        self.pf._unconfirmed_deploy = None
        self._deploy_sync = None
        self._recovery_reason = ""
        self._recovery_kind = ""

    def _recover_turn(self, turn, reason: str, result: dict[str, Any]) -> dict[str, Any]:
        st = self.pf.state
        if (turn != (st.match_epoch, st.round_num) or not st.round_num or st.is_ready
                or st.is_battle or not (st.is_rest_phase or st.in_promo_pick)):
            return {**result, "paused": False, "degraded_reason": "phase_changed"}
        if getattr(self.pf.brain, "brain_mode", "") == "mcp":
            # A missed response is not an instruction to end the turn.
            # Never fall through to the automatic ready/replay recovery path.
            paused = self.owner is not None and self.owner._pause_control(manual=True)
            if self.on_status is not None:
                self.on_status(f"[MCP] R{st.round_num} {reason}，停止输入并等待人工确认")
            return {**result, "ok": False, "paused": bool(paused), "degraded": True,
                    "degraded_reason": reason, "round": turn[1], "ready_clicked": False}
        if self._recovery_turn != turn:
            self._recovery_kind = str(result.get("failed_kind") or "")
            self._promo_sale_reported = False
            self._claimed_sale_offer = False
            self._recovery_seat = st.my_seat
            self._recovery_seq = st.last_seq
            self._recovery_mode = st.mode_id
            self._recovery_shop_shape = (st.level, st.shop_capacity)
            self._refresh_resynced = False
            self._recovery_sync_at = None
            self._gear_synced = False
            self._full_offer = (PendingReceipt(st, "sell") if reason == "promo_full"
                                and st.can_review_full_offer and st.roster_known and st.is_rest_phase else None)
            self._full_offer_mode = st.mode_id if self._full_offer is not None else None
            self.pf._queued_reward = None
            self.pf._manual_offer = (muelsyse.ManualOffer.start(self._full_offer, self.pf._read_manual_control_safe())
                                     if self._full_offer is not None else None)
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
        locks = ()
        coop_review = False
        if st.is_coop_mode and self.pf._force_continue_enabled():
            # Do not repeat the suspect transaction when resuming from a fresh image.
            if reason == "ack_timeout":
                locks = {"layout": ("board",), "bench": ("board",),
                         "sell": ("bench",), "sell_board": ("board",),
                         "equip": ("equip_bag",), "sell_equip": ("equip_bag",)}.get(self._recovery_kind, ())
                coop_review = bool(locks or held)
            elif reason == "observe_aborted":
                coop_review = True
            if turn in self.pf._held_equip_slots.values() and "equip_bag" not in locks:
                locks += ("equip_bag",)
        return {**result, "ok": True, "paused": False, "degraded": True, "degraded_reason": reason,
                "recover_turn": turn, "round": turn[1], "ready_clicked": False,
                "blocked_shop": held, "recovery_locks": locks,
                "layout_recovery": self._recovery_kind in ("layout", "bench"),
                "ocr_turn": (reason in ("ocr_confirmed_waiting_sync", "commander_review") or st.in_promo_pick
                             or empty_shop_recovery or coop_review
                             or (self.pf._manual_offer is not None and self.pf._manual_offer.after is not None))}

    def coop_prep_budget(self, turn=None) -> CoopPrepBudget | None:
        """取当前本人休整的同一份预算。结束恢复、取消准备不刷新预算。"""
        with self._lock:
            if self._stop_event.is_set() or (turn is not None and not self.recovery_current(turn)):
                return None
            return self.pf.state.current_prep

    def reserve_prep_heal(self, budget: CoopPrepBudget, turn=None) -> bool:
        # 与后台的换局 / 观战 / 就绪同步互斥。过期的任务不能扣到新回合。
        with self._lock:
            return (budget is not None and self.coop_prep_budget(turn) is budget
                    and budget.reserve_heal(time.monotonic()))

    def command_snapshot(self, round_num: int | None) -> PacketMatchState | None:
        """Keep command observations bound to this seat and OCR recovery turn."""
        with self._lock:
            st = self.pf.state
            if (not self._projection_suspended or not round_num or st.round_num != round_num
                    or not self.recovery_current((st.match_epoch, round_num))
                    or st.strategy_command_round != round_num or not st.roster_known or not st.own_command()):
                return None
            snapshot = copy(st)
            snapshot.bench_units = deepcopy(st.bench_units)
            snapshot.equip_bag = deepcopy(st.equip_bag)
            return snapshot

    def recovery_current(self, turn) -> bool:
        with self._lock:
            st = self.pf.state
            return (not self._stop_event.is_set() and self._recovery_turn == turn
                    and turn == (st.match_epoch, st.round_num) and not st.is_battle
                    and not st.is_spectating and not st.decision_active and self._recovery_seat == st.my_seat
                    and not st.is_ready and (st.is_rest_phase or st.in_promo_pick)
                    and not st.yielding_after_cancel and self._last_ready_round != st.round_num)

    def recovery_seat_hp(self, turn, screen: LiveScreenState) -> int | None:
        """Prefer this seat's confirmed HP to the co-op boss HUD during OCR recovery."""
        with self._lock:
            st = self.pf.state
            screen_r = 15 if (screen.round_num is None and screen.is_question_round) else screen.round_num
            if (not self._projection_suspended or not self.recovery_current(turn)
                    or not st.is_coop_mode or not st.is_rest_phase or not st.roster_known
                    or not screen.is_rest_phase or screen.is_ready or screen.is_battle
                    or screen_r not in (14, 15) or screen_r != st.round_num
                    or st._seat_hp != (st.match_epoch, st.round_num, st.my_seat, st.hp)):
                return None
            return st.hp

    def _unchanged_recovery_status(self, p: dict) -> bool:
        # A native 310 repeats the local level and capacity. Compare against the
        # last accepted inventory, since pf.state already contains the whole poll.
        seat = self._recovery_seat
        if (p.get("seat", seat) != seat or p.get("my_seat", seat) != seat
                or p.get("view_seat") not in (None, seat) or p.get("is_spectating")
                or p.get("mode_id", self._recovery_mode) != self._recovery_mode
                or p.get("round_num", self._recovery_turn[1]) != self._recovery_turn[1]
                or p.get("error") or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                or any(k in p for k in ("units", "bench", "equip_bag", "shop_cards", "money",
                                         "free_refreshes", "frozen"))):
            return False
        return all(k not in p or (type(p[k]) is int and p[k] == value)
                   for k, value in zip(("level", "shop_capacity"), self._recovery_shop_shape))

    def _track_recovery_sync(self, events: list[PacketEvent]) -> None:
        """Only a new, complete local response may end OCR recovery within the same turn."""
        if self._recovery_turn is None or self._recovery_seat is None:
            return
        for event in events:
            if event.seq <= self._recovery_seq:
                continue
            self._recovery_seq = event.seq
            p = event.payload or {}
            if (event.kind == "round_sync" and p.get("source_msg") == 310
                    and self._unchanged_recovery_status(p)):
                continue
            self._recovery_sync_at = None
            self._gear_synced = False
            self._refresh_resynced = False
            self._layout_synced = False
            self._deploy_sync = None
            # A refresh can be proved by the first inventory transition only. A
            # conflicting or second response retires it, even inside one poll.
            proof, self._ocr_refresh = self._ocr_refresh, None
            # A delayed layout can finish the original move while OCR is still
            # checking the drawer. It never settles an outstanding transaction.
            move = self.pf._pending_move
            if (move is not None and p.get("source_msg") == 328
                    and self._recovery_kind == move.kind and self._recovery_turn == (move.epoch, move.round)
                    and self._recovery_reason in ("ack_timeout", "ocr_confirmed_waiting_sync")
                    and move.seat == self._recovery_seat and proof is None
                    and late_layout_matches(move, event, self.pf.state)):
                self._recovery_sync_at = time.monotonic()
                self._layout_synced = True
                continue
            # The shop may send the full post-purchase inventory (354) long before
            # the next round sync (306). A generic ACK or cached roster is not enough.
            sync = event.kind == "round_sync" and p.get("source_msg") == 306
            paid = (event.kind == "action_ack" and p.get("source_msg") == 354
                    and p.get("action") == "buy" and p.get("replace_shop") is True
                    and p.get("incremental") is False
                    and type(p.get("ack_seq")) is int and p["ack_seq"] > 0)
            offer = self.pf._manual_offer
            if offer is not None and offer.after is not None and offer.after.before_seq == event.seq:
                # 没有展开标志或上行标签时，留给 OCR 线程在原有窗口内核对整页。
                self._recovery_sync_at = offer.confirmed_at
            if ((sync or paid) and p.get("inventory_observed") is True and not p.get("unknown_ids")
                    and p.get("seat") == p.get("my_seat") == self._recovery_seat
                    and p.get("round_num") == self._recovery_turn[1]
                    and not p.get("incremental") and p.get("roster_known") is True
                    and p.get("is_rest_phase") is True and not p.get("is_ready")
                    and not p.get("is_battle") and not p.get("is_decision_phase") and not p.get("error")
                    and not p.get("is_spectating") and p.get("success") is not False and p.get("ok") is not False
                    and p.get("money") is not None and p.get("level") is not None
                    and all(isinstance(p.get(k), list) for k in ("units", "bench", "equip_bag", "shop_cards"))):
                st = self.pf.state
                normal_shop = (
                    st.is_coop_mode and st.mode_id == self._recovery_mode == p.get("mode_id")
                    and self.recovery_current(self._recovery_turn) and st.is_rest_phase and st.roster_known
                    and p.get("in_promo_pick") is False and not st.in_promo_pick
                    and p["money"] == st.money and p["level"] == st.level
                )
                if self._full_offer is not None:
                    # A teammate status or a partial ACK cannot confirm a manual pick.
                    # Invalidate the old OCR guard before it can sell or tap again.
                    if (normal_shop and self._recovery_reason == "promo_full"
                            and p.get("shop_expanded") is True and self._full_offer_mode == st.mode_id
                            and any(isinstance(c, dict) and c.get("name") and not c.get("bought")
                                    and not c.get("uncertain") and type(c.get("price")) is int and c["price"] > 0
                                    and st.shop_cards.get(c.get("slot"), {}).get("name") == c["name"]
                                    for c in p["shop_cards"])):
                        self._clear_recovery()
                        if offer is not None and offer.after is not None and offer.after.before_seq == event.seq:
                            self.pf._queued_reward = offer
                        if self.on_status:
                            self.on_status(f"[抓包恢复] R{st.round_num} 本人付费货架已恢复，结束旧晋升复核")
                        return
                    if not sync or p.get("in_promo_pick") is not True:
                        continue
                elif p.get("in_promo_pick"):
                    continue
                self._refresh_resynced = bool(normal_shop and self._recovery_kind == "refresh"
                                               and self._complete_refresh_inventory(p))
                if (self._recovery_kind == "equip" and self._recovery_reason == "ack_timeout"
                        and not st.is_coop_mode and self._recovery_mode == st.mode_id):
                    from .packet_gear import consumed_in_paid_shop
                    self._gear_synced = consumed_in_paid_shop(self.pf._unconfirmed_equip, event, st)
                self._recovery_shop_shape = (p["level"], p.get("shop_capacity"))
                self._recovery_sync_at = time.monotonic()
                if self._deploy_roster_unchanged(p):
                    self._deploy_sync = p["source_msg"]
                else:
                    self.pf._unconfirmed_deploy = None
                if (proof is not None and not proof.confirmed and sync and event.seq > proof.seq
                        and p.get("money") == proof.expected_money and p.get("level") == proof.before.level
                        and not p.get("in_promo_pick") and self._complete_refresh_inventory(p)
                        and proof.before.matches(event, self.pf.state)):
                    proof.confirmed = True
                    self._ocr_refresh = proof
            else:
                # A conflicting update retires the snapshot even if a later packet
                # happens to put an operator with the same name back in that slot.
                self.pf._unconfirmed_deploy = None

    def _same_free_offer_after_sale(self, sale, screen: LiveScreenState) -> bool:
        """Only release a verified, single bench sale, never an outstanding sale attempt."""
        before, st = self._full_offer, self.pf.state
        if (before is None or self._recovery_reason != "promo_full"
                or st.mode_id != self._full_offer_mode or not st.in_promo_pick or not screen.in_promo_pick
                or st.hand_full or screen.hand_full or screen.promo_picked
                or st.level != before.level or st.shop_cards != before.shop
                or st.board_units != before.board or st.equip_bag != before.bag
                or set(before.bench) != set(range(10)) or not 1 <= len(before.shop) <= 3):
            return False
        manual = sale is None
        if manual:
            # Only a fresh personal sale can release the original full offer.
            # Never claim or repeat a sale already attempted by the assistant.
            event = self.pf._inventory_trail.snapshot
            offer_turn = (st.match_epoch, st.round_num, st.my_seat, st.mode_id)
            if (not event or event.kind != "round_sync" or event.payload.get("source_msg") != 306
                    or event.seq != self._recovery_seq or event.seq <= before.before_seq
                    or event.payload.get("duplicate_ack") or event.payload.get("in_promo_pick") is not True
                    or event.payload.get("money") != st.money or event.payload.get("level") != st.level
                    or self._promo_sale_reported or getattr(self.pf.owner, "_alpha_offer_sale_round", None) == st.round_num
                    or self.pf._offer_sale_turn in (self._recovery_turn, offer_turn)
                    or self.pf._sale_for_offer is not None
                    or self.pf._receipt_wait is not None or self.pf._pending_move is not None
                    or self._recovery_turn in self.pf._held_shop_actions.values()
                    or self._recovery_turn in self.pf._held_equip_slots.values()
                    or (self.pf._manual_offer is not None
                        and self.pf._manual_offer.allowed(self.pf._read_manual_control_safe()))
                    or self._ocr_position is not None
                    or st.is_ready or st.is_battle or screen.is_question_round or screen.sold_shop_slots
                    or set(before.shop) != {3, 4, 5} or len({c["name"] for c in before.shop.values()}) != 3):
                return False
            slot = self._manual_offer_vacancy(event)
            if (slot is None or any(type(c.get("price")) is not int or c["price"] != 0
                                    or c.get("kind") != "operator" or c.get("bought")
                                    or c["name"] != before.shop[c["slot"]]["name"]
                                    for c in event.payload["shop_cards"])
                    or any(type(c.price) is not int for c in screen.shop_cards.values())):
                return False
            name, old, new = before.bench[slot].get("name"), before.money, st.money
        else:
            slot, name, old, new = sale
        piece = before.bench.get(slot) or {}
        if (not name or name != piece.get("name") or piece.get("is_summon")
                or (not manual and piece.get("elite")) or piece.get("equips") or piece.get("equip_items")
                or old is None or old != before.money or new is None or new <= old or new != st.money
                or any(card.get("kind") != "operator" or card.get("bought") or card.get("price") != 0
                       or card.get("uncertain") for card in before.shop.values())
                or any(card.price != 0 for card in screen.shop_cards.values())):
            return False
        ids = before.bench_entity_ids
        return (ids.keys() == before.bench.keys() and all(ids.values()) and len(set(ids.values())) == 10
                and st.bench_entity_ids == {i: u for i, u in ids.items() if i != slot}
                and st.bench_units == {i: p for i, p in before.bench.items() if i != slot})

    def _complete_refresh_inventory(self, payload: dict) -> bool:
        return complete_shelf(payload, self.pf.state)

    def _refresh_matches_ocr(self, screen: LiveScreenState) -> bool:
        """恢复刷新资格还须确认消费条件。普通商店同步允许的信息缺口在这里不能放行。"""
        st = self.pf.state
        return bool(type(screen.free_refreshes) is int and screen.free_refreshes == st.free_refreshes
                    and type(screen.frozen) is bool and screen.frozen == st.frozen
                    and type(screen.shop_capacity) is int and screen.shop_capacity == st.shop_capacity
                    and st.shop_capacity in (4, 5, 6)
                    and not screen.sold_shop_slots and len(screen.shop_cards) == st.shop_capacity
                    and all(type(c.price) is int for c in screen.shop_cards.values()))

    def _shop_matches_ocr(self, screen: LiveScreenState) -> bool:
        st = self.pf.state
        if (not screen.is_rest_phase or screen.is_battle or screen.is_ready
                or not screen.shop_expanded or screen.upgrade_pending
                or screen.round_num != st.round_num or (screen.is_question_round and st.round_num != 15)
                or screen.money is None or screen.money != st.money
                or screen.level is None or screen.level != st.level
                or screen.uncertain_shop_slots or screen.shop_layout_conflict):
            return False
        offers = {i: c for i, c in st.shop_cards.items() if not c.get("bought")}
        if (not offers or offers.keys() != screen.shop_cards.keys()
                or any(c.uncertain or c.bought or c.confidence < .85 or c.slot != i
                       or c.name != offers[i].get("name") or c.kind != offers[i].get("kind")
                       or (c.price is not None and c.price != offers[i].get("price"))
                       for i, c in screen.shop_cards.items())):
            return False
        return True

    def review_sale_offer(self, screen: LiveScreenState, occupied: set[int], *, claim=False) -> bool:
        """卖牌结果存疑时，只允许当前免费晋升选一次，保留所有卖牌与摆位限制。"""
        with self._lock:
            st, turn = self.pf.state, self._recovery_turn
            if (not self._projection_suspended or self._claimed_sale_offer
                    or not turn or self._recovery_reason != "ack_timeout" or self._recovery_kind != "sell"
                    or not st.is_coop_mode or st.my_seat is None or not self.recovery_current(turn)
                    or not st.roster_known or not st.is_rest_phase or self._held_rest_turn == turn
                    or turn in self.pf._held_shop_actions.values() or not st.in_promo_pick
                    or not screen.in_promo_pick or screen.hand_full or not self._shop_matches_ocr(screen)
                    or not 0 < len(occupied) < 10 or occupied != st.bench_units.keys()
                    or not occupied <= set(range(10)) or len(st.shop_cards) != 3
                    or len({c.get("name") for c in st.shop_cards.values()}) != 3
                    or any(not card.name or card.kind != "operator" or card.price != 0
                           or st.shop_cards[i].get("price") != 0 for i, card in screen.shop_cards.items())):
                return False
            control = self.pf._read_manual_control_safe()
            if (not control.get("force_continue") or not control.get("click_inspect_uncertain", True)
                    or control.get("paused") or control.get("pending_commands")
                    or control.get("control_unavailable") or control.get("pause_before_ready")
                    or self.pf._check_source_unreadable() is not None):
                return False
            if claim:
                # Persist across OCR retries, including an exception after the touch.
                self._claimed_sale_offer = True
            return True

    def _can_handoff_refresh(self) -> bool:
        turn, st = self._recovery_turn, self.pf.state
        return bool(self._projection_suspended and self._recovery_reason == "observe_aborted"
                    and st.is_coop_mode and st.my_seat is not None and self.recovery_current(turn)
                    and getattr(self.owner, "info_source", "vision") == "vision"
                    and st.roster_known and not st.in_promo_pick and self._held_rest_turn != turn
                    and self._full_offer is None and self._ocr_position is None
                    and turn not in self.pf._held_shop_actions.values()
                    and turn not in self.pf._held_equip_slots.values())

    def begin_ocr_refresh(self, screen: LiveScreenState, pending: tuple) -> None:
        """仅在刷新前画面与本人的货架相符时，记录该次操作。不能由缓存回执解锁。"""
        with self._lock:
            self._ocr_refresh = None
            st = self.pf.state
            if (not self._can_handoff_refresh() or not self._shop_matches_ocr(screen)
                    or screen.in_promo_pick or pending[0] != st.round_num or pending[1] is None
                    or pending[2] or self.pf._check_source_unreadable() is not None):
                return
            balance, free, original = pending[1]
            if (balance is None or balance != st.money or (not free and balance < 1)
                    or original != tuple((i, c.kind, c.name, c.bought) for i, c in sorted(screen.shop_cards.items()))
                    or any(c.price is None for c in screen.shop_cards.values())):
                return
            self._ocr_refresh = _OcrRefresh(pending, PendingReceipt(st, "refresh"), st.last_seq,
                                            balance if free else balance - 1)

    def _same_refresh_after_ocr(self, pending, screen: LiveScreenState) -> bool:
        proof, st = self._ocr_refresh, self.pf.state
        if (proof is None or proof.pending is not pending or not proof.confirmed
                or not self._can_handoff_refresh() or screen.in_promo_pick
                or not self._refresh_matches_ocr(screen)):
            return False
        prior = proof.before
        return (st.money == proof.expected_money and st.level == prior.level
                and st.board_units == prior.board and st.bench_units == prior.bench and st.equip_bag == prior.bag
                and st.frozen == prior.frozen
                and all(not c.get("bought") and c.get("name") for c in st.shop_cards.values())
                and any(c.get("name") != prior.shop.get(i, {}).get("name") for i, c in st.shop_cards.items()))

    def _deploy_roster_unchanged(self, payload: dict) -> bool:
        """A complete, local inventory must still contain the original bench entity."""
        r, st = self.pf._unconfirmed_deploy, self.pf.state
        if (r is None or self._recovery_reason != "ack_timeout" or self._recovery_kind != "layout"
                or self._recovery_turn == self._resumed_deploy_turn
                or self._recovery_turn != (r.epoch, r.round) or r.seat != st.my_seat
                or not self._projection_suspended or not st.is_coop_mode or st.is_question_round
                or r.board != st.board_units or r.bench != st.bench_units
                or r.target in st.summon_board_cells or r.target in st.board_units
                or r.bench_entity_ids != st.bench_entity_ids
                or r.bench_entity_ids.keys() != r.bench.keys() or not r.bench_entity_ids.get(r.slot)):
            return False
        bench, board = payload["bench"], payload["units"]
        units = bench + board
        # Reject a sparse delta, duplicate IDs, or records dropped by normalization.
        if (len(bench) != len(r.bench) or len(board) != len(r.board)
                or any(not isinstance(u, dict) or not u.get("name") or u.get("is_summon")
                       or u.get("uncertain") or u.get("occupied") is False
                       or type(u.get("entity_id")) is not int or u["entity_id"] <= 0 for u in units)
                or len({u["entity_id"] for u in units}) != len(units)):
            return False
        return (all(type(u.get("slot")) is int and r.bench_entity_ids.get(u["slot"]) == u["entity_id"]
                    and r.bench[u["slot"]]["name"] == u["name"] for u in bench)
                and all(type(u.get("col")) is int and type(u.get("row")) is int for u in board)
                and {(u["col"], u["row"]): u["name"] for u in board}
                    == {cell: u["name"] for cell, u in r.board.items()})

    def _unchanged_deploy_after_trade(self, turn, upgrade) -> bool:
        """End the board lock only after a reconciled upgrade or one equipment purchase."""
        r, st = self.pf._unconfirmed_deploy, self.pf.state
        if (r is None or not self._deploy_sync or self._resumed_deploy_turn == turn
                or not self._projection_suspended or self._recovery_reason != "ack_timeout"
                or self._recovery_kind != "layout" or turn != (r.epoch, r.round) or r.seat != st.my_seat
                or not st.is_coop_mode or st.is_question_round or self._ocr_position is not None
                or st.board_units != r.board or st.bench_units != r.bench or r.target in st.summon_board_cells
                or st.bench_entity_ids != r.bench_entity_ids or st.frozen != r.frozen
                or type(r.level) is not int or type(r.money) is not int or type(st.money) is not int):
            return False
        balance = r.money
        if st.level == r.level + 1:
            if type(r.upgrade_cost) is not int or r.upgrade_cost <= 0:
                return False
            balance -= r.upgrade_cost
        elif st.level != r.level:
            return False
        if self._deploy_sync == 306:
            return (st.level == r.level + 1 and st.money == balance and st.equip_bag == r.bag
                    and st.shop_cards == r.shop and (upgrade is None or upgrade == (r.level, r.money)))
        if self._deploy_sync != 354 or upgrade is not None:
            return False
        removed = r.shop.keys() - st.shop_cards.keys()
        added = st.equip_bag.keys() - r.bag.keys()
        if len(removed) != 1 or len(added) != 1:
            return False
        card = r.shop[next(iter(removed))]
        return (not card.get("bought") and not card.get("uncertain") and card.get("kind") == "equipment"
                and type(card.get("price")) is int and card["price"] > 0
                and st.money == balance - card["price"]
                and card.get("name") == st.equip_bag[next(iter(added))].get("name")
                and st.shop_cards == {i: c for i, c in r.shop.items() if i not in removed}
                and r.bag == {i: c for i, c in st.equip_bag.items() if i not in added})

    def resume_from_ocr(self, turn, screen: LiveScreenState, *, promo_sale=None, refresh=None,
                        deploy_upgrade=None) -> bool:
        """Called between actions, on the OCR thread. Never release an unresolved move/sale lock."""
        with self._lock:
            st = self.pf.state
            # An unresolved OCR sale must not look manual on a subsequent call without its proof.
            if (promo_sale is not None and turn is not None and self._recovery_turn == turn
                    and self._recovery_reason == "promo_full"):
                self._promo_sale_reported = True
            if (self._recovery_sync_at is None or time.monotonic() - self._recovery_sync_at > 8.
                    or not self.recovery_current(turn) or self._recovery_seat != st.my_seat
                    or st.is_spectating or st.decision_active or not st.roster_known
                    or not st.is_rest_phase or self._held_rest_turn == turn):
                return False
            move = self._ocr_position
            if move is not None and not self._layout_synced:
                dst = st.bench_units.get(move.slot) if move.kind == "bench" else st.board_units.get(move.target)
                src = st.board_units.get(move.origin) if move.origin is not None else st.bench_units.get(move.slot)
                old = move.board[move.origin] if move.origin is not None else move.bench[move.slot]
                if (not dst or dst.get("name") != move.name or dst.get("is_summon")
                        or (src and src.get("name") == move.name)
                        or bool(dst.get("elite")) != bool(old.get("elite"))):
                    return False
            offer = self.pf._manual_offer
            manual_pick = (offer is not None and self._recovery_reason == "promo_full"
                           and promo_sale is None and refresh is None and deploy_upgrade is None
                           and offer.allowed(self.pf._read_manual_control_safe()) and offer.current(st))
            promo = self._same_free_offer_after_sale(promo_sale, screen)
            if (st.in_promo_pick or screen.in_promo_pick) and not promo:
                return False
            held_shop = (self._recovery_reason == "ack_timeout"
                         and self._recovery_kind in ("buy", "refresh", "freeze", "upgrade", "level")
                         and turn in self.pf._held_shop_actions.values())
            refreshed = self._same_refresh_after_ocr(refresh, screen)
            if refresh is not None and not refreshed:
                return False
            unchanged = (promo_sale is None and refresh is None
                         and self._unchanged_deploy_after_trade(turn, deploy_upgrade))
            if deploy_upgrade is not None and not unchanged:
                return False
            gear = (self._gear_synced and self._projection_suspended and self._recovery_kind == "equip"
                    and self._recovery_reason == "ack_timeout" and self._recovery_mode == st.mode_id
                    and self.pf._unconfirmed_equip is not None and not self.pf._unconfirmed_equip.interrupted(st)
                    and not self._layout_synced and self.pf._pending_move is None and move is None
                    and promo_sale is None and refresh is None and deploy_upgrade is None
                    and turn not in self.pf._held_shop_actions.values()
                    and turn not in self.pf._held_equip_slots.values())
            if not (gear or unchanged or promo or manual_pick or held_shop or refreshed or self._layout_synced
                    or self._recovery_reason == "ocr_confirmed_waiting_sync"):
                return False
            control = self.pf._read_manual_control_safe()
            if (control.get("paused") or control.get("pending_commands") or control.get("control_unavailable")
                    or ((gear or held_shop or promo or manual_pick or refreshed or unchanged) and not control.get("force_continue"))
                    or ((gear or promo or refreshed or unchanged) and control.get("pause_before_ready"))
                    or not control.get("click_inspect_uncertain", True)
                    or self.pf._check_source_unreadable() is not None):
                return False
            if not self._shop_matches_ocr(screen):
                return False
            if gear and (not screen.shop_cards or any(type(c.price) is not int for c in screen.shop_cards.values())):
                return False
            release_refresh = (held_shop and self._recovery_kind == "refresh" and st.is_coop_mode
                               and self.pf._held_shop_actions.get(ACT_REFRESH) == turn)
            if release_refresh and (not self._refresh_resynced or self._recovery_mode != st.mode_id
                                    or st.in_promo_pick or screen.in_promo_pick
                                    or not self._refresh_matches_ocr(screen)):
                return False
            if self._layout_synced:
                if (not self._projection_suspended or self.pf._pending_move is None
                        or not control.get("force_continue") or control.get("control_unavailable")
                        or control.get("pause_before_ready") or promo_sale is not None):
                    return False
                if move is None and self.pf._pending_move_choice is not None:
                    self.pf._record_alphaark_receipt(self.pf._pending_move_choice, self.pf._pending_move)
                if self.on_status:
                    self.on_status(f"[抓包自检] R{st.round_num} 迟到的本人 328 已核实站位，画面余额和商店一致")
            if unchanged:
                self._resumed_deploy_turn = turn
                if self.on_status:
                    self.on_status(f"[抓包复核] R{st.round_num} 本人完整回执确认「{self.pf._unconfirmed_deploy.name}」"
                                   "仍在原整备格、目标格仍空，解除本次摆位限制并重新决策")
            st.shop_expanded = True
            self.pf.project_to_controller(phase="抓包复核 · 本回合已同步", save_snapshot=True)
            if release_refresh:
                # Only restore the choice. Never send the interrupted key again.
                del self.pf._held_shop_actions[ACT_REFRESH]
                if self.on_status:
                    self.on_status(f"[抓包恢复] R{st.round_num} 货架和 {st.money} 金已核实，允许模型重新判断是否刷新")
            if manual_pick:
                self.pf._queued_reward = offer
            if promo and promo_sale is not None and st.is_coop_mode:
                slot = promo_sale[0]
                self.pf._offer_vacancy = (PendingReceipt(st, "buy"), slot, self._full_offer.bench_entity_ids[slot])
            if gear and self.on_status:
                self.on_status(f"[抓包恢复] R{st.round_num} 本人新库存确认原装备已离开背包，不重放使用动作")
            self._clear_recovery()
            if self.on_status:
                self.on_status(f"[抓包恢复] R{st.round_num} 本人完整回执与画面一致，已更新记忆，本回合继续抓包")
            return True

    def recovery_ready(self, turn) -> None:
        with self._lock:
            if self.recovery_current(turn):
                self._last_ready_round = turn[1]
                self._last_ready_ts = time.monotonic()
                self.pf.state.record_ready_submission()

    def _honor_ready_cancel(self) -> None:
        """The action poll can consume a cancellation with no later event to wake the bridge."""
        st = self.pf.state
        if (st.ready_cancel and st.ready_cancel != self._handled_cancel
                and st.ready_cancel[:3] == (st.match_epoch, st.round_num, st.my_seat)
                and st.is_rest_phase and not (st.is_ready or st.is_battle or st.is_spectating or st.decision_active)
                and self._seen_match_epoch == st.match_epoch):
            self._handled_cancel = st.ready_cancel
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            self._observe_abort_round = None
            self._observe_abort_count = 0
            # A cancellation doesn't confirm an in-flight move, purchase or sale.
            for name in ("_finish_only_round", "_alpha_ready_submitted_round", "_alpha_ready_retry_round"):
                token = getattr(self.owner, name, None)
                if token == st.round_num or (token == "?" and st.round_num == 15):
                    setattr(self.owner, name, None)
            if self.on_status is not None:
                suffix = "，留出 3 秒手动调整" if st.yielding_after_cancel else ""
                if st.manual_ready_turn == st.ready_cancel[:3]:
                    suffix = "，本轮请手动就绪，下回合恢复托管"
                self.on_status(f"[抓包恢复] R{st.round_num} 本机取消准备已确认{suffix}")

    def _handle_round_or_match_transition(self, events: list[PacketEvent]) -> None:
        st = self.pf.state
        if self.pf._offer_vacancy is not None and self.pf._offer_vacancy[0].interrupted(st):
            self.pf._offer_vacancy = None
        # A 307 can also arrive inside the action controller's final poll.
        if self._seen_match_epoch == st.match_epoch:
            for ev in events:
                if ev.seq > st.last_seq:
                    st._observe_ready(ev)
        self._honor_ready_cancel()
        if st.is_spectating or st.is_battle or st.is_ready or self._recovery_turn != (st.match_epoch, st.round_num):
            self._clear_recovery()
        elif self._recovery_turn is not None:
            self._track_recovery_sync(events)
        if st.is_spectating or st.is_battle or st.is_ready or self._held_rest_turn != (st.match_epoch, st.round_num):
            self._held_rest_turn = None
        if st.is_battle:
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            self._observe_abort_round = None
            self._observe_abort_count = 0
            self._ui_wait_round = None
            self._ui_confirmed_round = None
            self._ui_opened_turn = None
            self._ui_wait_since = 0.0
            self._ui_ready_btn_since = 0.0
            self.pf._settled_round = None
            self.pf._viewport_synced_round = None
            self.pf._boss_refresh_guard = None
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
            self._ui_opened_turn = None
            self.pf._settled_round = None
            self.pf._viewport_synced_round = None
            self.pf._boss_refresh_guard = None
            self.pf._inventory_trail = InventoryTrail()
            if self.pf.trace.degraded_reason in ("ack_timeout_paused", _UNSUPPORTED_VERSION_REASON_CODE):
                self.pf.trace.degraded_reason = ""

    def set_match_brain(self, brain: Any) -> None:
        """Switch both packet paths together while projection is idle."""
        with self._lock:
            self.pf._invalidate_hand_advice()
            self.brain = brain
            self.pf.brain = brain

    def _check_stream_loss(self, status):
        # 仅跟踪实机已确认的本人休整。无人操作的等待阶段、权限问题、短暂断流都不累计。
        from .live_restart import enabled, startup_error
        s = self.pf.state
        turn = (s.match_epoch, s.round_num)
        if (status.state not in ("error", "stopped") or status.source_kind not in ("passive_sniffer", "local_bridge")
                or not s.round_num or not s.is_rest_phase or s.is_ready or s.is_battle or s.is_spectating
                or s.is_question_round or s.decision_active or s.yielding_after_cancel
                or self._held_rest_turn == turn or self._last_ready_round == s.round_num
                or self._stop_event.is_set() or self._projection_suspended
                or isinstance(getattr(self.owner, "_live_wait_phase", None), str)
                or startup_error(str(status.last_error)) or not enabled(self.pf._read_manual_control_safe())):
            self._stream_loss = None
            return
        now = time.monotonic()
        if not self._stream_loss or self._stream_loss[0] != turn:
            self._stream_loss = turn, now
        elif now - self._stream_loss[1] >= 90:
            self._stream_loss = turn, now
            self.owner.request_stall_restart("本人休整抓包通道持续断流 90 秒")

    def _poll_once_locked(self) -> None:
        events = self.source.poll_events(timeout=0.0)
        unreadable = self.pf._check_source_unreadable()
        offer = self.pf._manual_offer or self.pf._queued_reward
        if offer is not None and (unreadable is not None or not offer.allowed(self.pf._read_manual_control_safe())):
            self.pf._manual_offer = self.pf._queued_reward = None
        cur_st = self.source.status()
        running = self.pf._emit_capturer_ready_if_needed(self.on_status, self.pf._announced_status)
        if running or unreadable is not None or cur_st.state in ("active_plaintext", "stopped"):
            self._opening_capture_deadline = None
        if events:
            self._last_published_state = cur_st.state
            was_spectating = self.pf.state.is_spectating
            restored = self.pf.trace.solo_source_resumes
            self.pf._consume_events(events)
            self._handle_round_or_match_transition(events)
            if self.on_status and self.pf.trace.solo_source_resumes != restored:
                self.on_status(f"[抓包恢复] R{self.pf.state.round_num} 本人完整库存已同步，解除旧通道错误，保留操作限制")
            if self.pf.state.is_spectating and not was_spectating and self.on_status is not None:
                st = self.pf.state
                reason = "本席已出局，等待结算" if st.hp == 0 else "等待确认本人视角或结算"
                self.on_status(f"[联机观战] R{st.round_num} 本席={st.my_seat} HP={st.hp}，停止局内操作，{reason}")
            elif was_spectating and not self.pf.state.is_spectating and self.on_status is not None:
                st = self.pf.state
                self.on_status(f"[联机观战] R{st.round_num} 本席={st.my_seat} HP={st.hp}，已退出观战")
            self.pf._emit_first_packet_if_needed(self.on_status, self.pf._announced_status, events)
            if not self._projection_suspended:
                in_rest = bool(self.pf.state.is_rest_phase or self.pf.state.in_promo_pick)
                # A completely empty board is normal before the first deployment
                # or just after a recall. Client-only packets must not erase OCR's hand.
                has_ocr_ledger = any(getattr(self.owner, field, None) for field in (
                    "board_unit_records", "occupied_board_cells", "live_bench_slots", "live_bench_meta",
                    "live_bench_summon_slots", "_last_detected_bench_occ", "_inspected_equip_cache",
                    "_last_detected_equip_occ",
                ))
                new_match_pending = self.pf.state.match_epoch != self.pf._projected_match_epoch
                only_status = (self.pf._waiting_solo_source() or self._ocr_position is not None or
                               (not self.pf.state.roster_known and has_ocr_ledger and not new_match_pending))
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

        self._check_stream_loss(cur_st)
        if not events and not self._stop_event.is_set():
            if not self._projection_suspended and unreadable is None:
                self.pf._publish_hand_advice()
            self.pf._recover_silent_reader(self.on_status)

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

    def reward_confirmed_in_prep(self) -> bool:
        """Only skip stale reward OCR. Rest detection and new packet choices run immediately."""
        with self._lock:
            st = self.pf.state
            proof = st.reward_prep
            if proof is None:
                return False
            if (proof[:3] != (st.match_epoch, st.round_num, st.my_seat)
                    or not st.is_coop_mode or not st.is_rest_phase or st.decision_active
                    or st.is_ready or st.is_battle or st.is_spectating or st.in_promo_pick
                    or self._ui_confirmed_round == st.round_num
                    or not 0 <= time.monotonic() - proof[3] < 3.5
                    or self.pf._check_source_unreadable() is not None):
                st.reward_prep = None
                return False
            return True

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
            self._honor_ready_cancel()
            if self.pf._check_source_unreadable() is not None or self.pf._waiting_solo_source():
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
            if st.yielding_after_cancel:
                return True
            if (self._held_rest_turn != (st.match_epoch, st.round_num)
                    or not st.is_rest_phase or st.is_ready or st.in_promo_pick):
                return False
            mc = self.pf._read_manual_control_safe()
            return bool(mc.get("pause_before_ready") or mc.get("paused") or mc.get("pending_commands"))

    @property
    def is_spectating(self) -> bool:
        return self.pf.state.is_spectating

    def waiting_for_packet(self) -> bool:
        with self._lock:
            pending = self.pf._receipt_wait
            return pending is not None and not pending.expired(self.pf.state)

    def finishing_receipt(self) -> bool:
        with self._lock:
            return self.pf._finishing_receipt()

    def force_clear_receipt(self) -> str:
        """Explicit console command only. Preserve any real late ACK already consumed."""
        with self._lock:
            pf = self.pf
            w = pf._receipt_wait
            if w is None:
                return "本轮仅复核阵容和就绪，不重放操作" if pf._finishing_receipt() else ""
            if w.expired(pf.state):
                pf._clear_receipt_wait()
                return "已清除过期回执等待"
            self.review_manual_sale()
            if w.confirmed or w.resynced:
                if not pf._still_waiting(self.on_status):
                    return "已解除回执等待，按本人库存重新决策"
            elif w.receipt and w.receipt.verified_unchanged and pf._retire_if_due(
                    w, pf._read_manual_control_safe(), self.on_status):
                return ("已解除回执等待，本轮仅复核阵容和就绪" if pf._finishing_receipt()
                        else "已解除回执等待，已屏蔽未生效操作，重新决策")
            pf._retire_disputed(w)
            self._observe_abort_count = 0
            kind = w.receipt.kind if w.receipt else "未关联操作"
            return f"已解除回执等待（{kind}），本轮停止交易与拖动，仅复核阵容和就绪，未记为成功"

    def review_manual_sale(self) -> str:
        """Reconcile only a pending sale. No click, invented ACK, or implicit Ready."""
        with self._lock:
            pf = self.pf
            w = pf._receipt_wait
            if (w is None or w.expired(pf.state) or w.receipt is None or w.receipt.kind != "sell"
                    or w.require_next_turn or w.confirmed):
                return ""
            w.manual_sale_review = True
            if w.resynced or w.accept_superseded_drag(
                    pf._inventory_trail.snapshot, pf.state, trail=pf._inventory_trail):
                return "已核对本人新库存，放弃原卖出请求，本回合不再自动卖人"
            detail = w.sale_wait_detail(pf._inventory_trail, pf.state)
            return f"{detail}。尚未收到足以作废旧请求的本人完整库存，核实后重新决策，不重复卖人"

    def is_rest_turn_ready(self) -> tuple[bool, str]:
        with self._lock:
            self._honor_ready_cancel()
            if self.is_spectating:
                return False, "联机观战中，不操作队友棋盘"
            unreadable = self.pf._check_source_unreadable()
            if unreadable is not None:
                return False, f"抓包通道受限({unreadable.state}: {unreadable.last_error})"
            if self.pf._waiting_solo_source():
                return False, "抓包暂缺本人恢复后的完整库存，等待同步"
            st = self.pf.state
            if st.round_num is None:
                return False, "尚未收到本局回合报文，正在等待同步"
            if not st.roster_known:
                return False, "暂缺干员名册，正在等待同步"
            if st.decision_active or st.is_question_round:
                return False, "当前处于战术/悬赏决策弹窗，交由弹窗节点处理"
            if not (st.is_rest_phase or st.in_promo_pick):
                return False, "当前协议状态尚未切入休整期"
            if st.yielding_after_cancel:
                return False, "本机刚取消准备，等待手动调整"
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
        context: Any = None,
        k: float | None = None,
        stale_sec: float = 8.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> bool:
        """就绪超时后检查按钮。联机时额外核对阵容与拖动遮罩，只允许补点就绪。"""
        with self._lock:
            if k is None:
                k = self.pf.state.ui_scale or 1.0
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
            if st.is_coop_mode:
                if (not st.can_retry_submitted_ready or self.pf._receipt_wait is not None
                        or self.pf._finishing_receipt()):
                    return False
                if st.yield_changed_ready_layout():
                    if self.on_status:
                        self.on_status(f"[抓包保护] R{rd} 提交就绪后阵容已变，本轮请手动就绪，下回合恢复托管")
                    return False
                try:
                    if context is None or vision.is_sell_overlay_visible(context, image):
                        return False
                except Exception:
                    return False
                self._held_rest_turn = (st.match_epoch, rd)
                if self._recovery_turn == self._held_rest_turn:
                    # An already submitted OCR turn must not restart its recovery plan.
                    self._clear_recovery()
            self._last_ready_round = None
            self._last_ready_ts = 0.0
            if self.on_status is not None:
                action = "仅复核就绪，不重新摆位" if st.is_coop_mode else "解除假就绪锁定并重新接管"
                self.on_status(f"[抓包自愈] R{rd} 提交就绪 {stale_sec:.0f}s 后按钮仍可见，{action}")
            return True

    def check_client_ui_gate(
        self,
        image: Any,
        vision: Any,
        *,
        k: float | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> tuple[bool, str]:
        """
        零 OCR 客户端画面就绪门控：
        服务端通常比客户端动画早 5–12 秒发出下回合 `s2c:302` 休整报文。本方法在 `<1ms` 内检测
        右上角青绿或玫红「准备就绪」与底部「刷新/冻结」展开像素，确保客户端真正播完战后结算、角色复活与商店滑出后再出手，
        同时不阻塞 `Stronghold_PickReward / Stronghold_PickBounty` 截获回合间三选一弹窗。
        """
        with self._lock:
            if k is None:
                k = self.pf.state.ui_scale or 1.0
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
                self._ui_opened_turn = None
                self._ui_wait_since = now
                self._ui_ready_btn_since = 0.0
                self._ui_wait_last_log_ts = 0.0

            ready_vis, shop_vis = vision.is_rest_ui_ready_fast(image, k=k)
            st = self.pf.state
            if ready_vis and shop_vis:
                self.pf._sync_live_theme_from_image(image, vision)
            turn = (st.match_epoch, rd, st.my_seat) if st.my_seat is not None else None
            if (ready_vis and shop_vis and turn is not None and st.theme == "terminal"
                    and not st.in_promo_pick and hasattr(getattr(vision, "geo", None), "resolve_viewport")):
                if classic_shop.panel_scale(image, vision.geo) is not None:
                    self.pf._classic_drawer_turn = turn
                elif self.pf._classic_drawer_turn == turn and not st.shop_expanded:
                    # 回收区覆盖了原来的商店，卡槽边缘不代表商店自动展开。
                    shop_vis = False
            if ready_vis and shop_vis:
                self._ui_opened_turn = turn
                st.shop_expanded = True
                self._ui_confirmed_round = rd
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
                # A verified drag may have closed the shop. On re-entry in this
                # same rest phase the opening animation has already played.
                # Only skip that wait. Every buy/offer still verifies its UI.
                if (turn is not None and self._ui_opened_turn == turn
                        and self._ui_confirmed_round == self.pf._settled_round == rd
                        and st.is_coop_mode and st.is_rest_phase and st.roster_known
                        and not (st.shop_expanded or st.is_ready or st.is_battle or st.is_spectating
                                 or st.is_question_round or st.decision_active)
                        and getattr(vision, "geo", None) is not None and hasattr(vision, "has_detail_panel")
                        and classic_shop.collapsed_badge(image, vision.geo) and not vision.has_detail_panel(image)):
                    return True, "ready_shop_collapsed"
                if self._ui_ready_btn_since <= 0.0:
                    self._ui_ready_btn_since = now
                if (now - self._ui_ready_btn_since) >= 3.5:
                    self.pf._sync_live_theme_from_image(image, vision)
                    self.pf.state.shop_expanded = False
                    self._ui_confirmed_round = rd
                    return True, "ready_shop_collapsed"
                if self.on_status is not None and (now - self._ui_wait_last_log_ts) >= 3.0:
                    self._ui_wait_last_log_ts = now
                    self.on_status(f"[抓包等待商店] R{rd} 客户端已切入休整期，等待商店滑出动画就位...")
                return False, "waiting_shop_open"

            # 联机首领战先到 302，客户端可能仍在全景回放，甚至尚未显示我方
            # 棋盘。不能把切场等待累计为三次决策失败并提前提交就绪。
            self._ui_ready_btn_since = 0.0
            boss_transition = (self.pf.state.is_coop_mode and rd in (14, 15)
                               and self._ui_confirmed_round != rd)
            if (now - self._ui_wait_since) >= 16.0 and not boss_transition:
                # The caller checks only the current HUD outside the packet lock.
                return True, "ui_wait_timeout_fallback"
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
            offer = self.pf._manual_offer or self.pf._queued_reward
            if offer is not None and not offer.allowed(self.pf._read_manual_control_safe()):
                self.pf._manual_offer = self.pf._queued_reward = None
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
            self._honor_ready_cancel()
            if self._held_rest_turn == turn and st.submitted_ready_layout and st.submitted_ready_layout[:2] == turn:
                # A delayed move or promotion can land between the UI check and this final drain.
                if not st.can_retry_submitted_ready or st.yield_changed_ready_layout():
                    return {"ok": True, "actions": [], "ready_clicked": False, "round": st.round_num}
            if st.is_spectating or st.decision_active or st.is_ready or st.is_battle or st.yielding_after_cancel or (
                st.round_num is not None and self._last_ready_round == st.round_num
            ):
                return {"ok": True, "actions": [], "ready_clicked": False, "round": st.round_num}
            # 从严格模式热切入时，由下方已绑定执行器和 OCR 上下文的决策线程处理旧回执。
            defer = ocr_context is not None and self.pf._receipt_wait and packet_shadow.enabled(
                self.pf._read_manual_control_safe())
            if not cfg.get("dry_run") and not defer and self.pf._still_waiting(self.on_status):
                return self.pf._waiting_result([])
            if self._recovery_turn is not None and not self.pf._finishing_receipt():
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
                cfg_scale = float(cfg.get("ui_scale", 1.0) or 1.0)
                det_scale = getattr(self.pf, "_detected_ui_scale", None)
                if det_scale is not None and det_scale[0] == int(self.pf.state.match_epoch):
                    eff_scale = float(det_scale[1])
                else:
                    eff_scale = cfg_scale
                eff_actor = NativeMaaActions(
                    controller,
                    self.owner.geo,
                    w,
                    h,
                    dry_run=bool(cfg.get("dry_run", False)),
                    ui_scale=eff_scale,
                    prefer_hotkeys=bool(cfg.get("prefer_hotkeys", False)),
                    timings=timings,
                    before_input=getattr(self.owner, "_check_auto_input", None),
                )

            self.pf.actor = eff_actor
            if self.pf.trace.degraded_reason in ("ack_timeout", "ack_timeout_paused", "manual_paused", "phase_changed"):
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
            if not live_input or run_cfg.get("ready_only"):
                self.pf._manual_offer = self.pf._queued_reward = None
            self.pf._receipt_context = ocr_context if live_input else None
            last_step = self.pf._last_confirmed_step
            try:
                res = self.pf.execute_rest_turn_packet_fast(
                    run_cfg,
                    stop_event=self._stop_event,
                    on_status=self.on_status,
                )
            except InputChannelError as exc:
                if self.pf._finishing_receipt():
                    raise
                if not live_input or not self.pf._force_continue_enabled():
                    raise
                if (getattr(self.pf.brain, "brain_mode", "") != "mcp"
                        and self.pf._read_manual_control_safe().get("block_risky_fallbacks", True)):
                    self.pf._guard_wait("输入通道异常", self.on_status)
                    return self.pf._waiting_result([])
                return self._recover_turn(turn, "input_channel_error", {"actions": [], "error": str(exc)})
            finally:
                self.pf._receipt_context = None
            reason = res.get("degraded_reason")
            if not run_cfg.get("dry_run") and not res.get("paused"):
                if self.pf._receipt_wait is not None:
                    return self.pf._waiting_result(res.get("actions", []))
                if reason in ("ack_timeout", "ocr_confirmed_waiting_sync"):
                    if getattr(self.pf.brain, "brain_mode", "") == "mcp":
                        return self._recover_turn(turn, reason, res)
                    if not res.get("ready_clicked") and not st.is_ready:
                        # An interrupted backend without a correlatable receipt must not
                        # escalate into full-turn OCR or a forced Ready on pipeline re-entry.
                        self.pf._guard_wait("缺少可关联的回执", self.on_status)
                        self.pf._receipt_wait.require_next_turn = True
                        return self.pf._waiting_result(res.get("actions", []))
                elif (reason == "commander_review" or (reason in ("promo_full", _UNSUPPORTED_VERSION_REASON_CODE)
                                                       and self.pf._force_continue_enabled())):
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
                step = self.pf._last_confirmed_step
                progressed = (step is not None and step != last_step and step[:3] == (*turn, st.my_seat)
                              and turn == (st.match_epoch, rd_cur))
                if self._observe_abort_round == rd_cur and not progressed:
                    self._observe_abort_count += 1
                else:
                    self._observe_abort_round = rd_cur
                    self._observe_abort_count = 1
                if self._observe_abort_count >= 3 and not run_cfg.get("dry_run"):
                    if (self.pf._force_continue_enabled() and getattr(self.pf.brain, "brain_mode", "") != "mcp"
                            and self.pf._read_manual_control_safe().get("block_risky_fallbacks", True)):
                        self.pf._guard_wait("连续三次无法核实当前状态", self.on_status)
                        return self.pf._waiting_result(res.get("actions", []))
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
