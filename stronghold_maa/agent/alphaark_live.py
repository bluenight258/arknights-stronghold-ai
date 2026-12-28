"""Execute one confirmed AlphaArk decision at a time through the existing input backend."""
from __future__ import annotations

import time
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from typing import Any

from .actions import AutoInputStopped, InputChannelError
from .alphaark_policy import (
    NEEDS_FREE_SLOT_ON_USE, AlphaArkBrain, AlphaArkOfferFull, AlphaArkPriceMismatch, Choice, Seat, equip_capacity,
)
from .alphaark_ready import live_ready_threshold
from .drag_shop import OcrDragShop
from .alphaark_runtime import AlphaArkError
from .board_swap import select_next_board_reposition_move
from .main import (
    TARGET_ITEMS, _BoardDeployment, _CardChangedBeforeTouch, _ShopPurchase, _safe_print,
)
from .alphaark_sim_rerank import format_layout_rerank_note
from .onnx_brain import ACT_BUY_START, ACT_REFRESH
from .vision import DetailPanelReading

_NO_REFRESH_DEBIT = "刷新后未确认扣款，已阻止重复刷新"
_EQUIP_REJECTED = object()
_BOARD_IDENTITY_CONSUMABLES: frozenset[str] = frozenset({"拟态物质", "博士投影"})


def _read_packet_state_snapshot(
    bridge: Any,
    *,
    include_containers: bool = True,
) -> dict[str, Any] | None:
    """线程安全地读取抓包桥接状态快照；无锁或遇并发修改时短暂重试并保守降级。"""
    if bridge is None:
        return None
    lock = getattr(bridge, "_lock", None)
    if lock is None:
        lock = getattr(bridge, "lock", None)
    has_ctx = lock is not None and hasattr(lock, "__enter__") and hasattr(lock, "__exit__")
    for _ in range(3):
        try:
            with lock if has_ctx else nullcontext():
                bstate = getattr(bridge, "state", None)
                if bstate is None:
                    return None
                snap: dict[str, Any] = {
                    "strategy_id": str(getattr(bstate, "strategy_id", "") or ""),
                    "strategy_command_strategy_id": str(
                        getattr(bstate, "strategy_command_strategy_id", "") or ""
                    ),
                    "strategy_command_id": str(getattr(bstate, "strategy_command_id", "") or ""),
                    "strategy_command_limit": getattr(bstate, "strategy_command_limit", None),
                    "strategy_command_round": getattr(bstate, "strategy_command_round", None),
                    "strategy_command_used": getattr(bstate, "strategy_command_used", None),
                    "strategy_command_left": getattr(bstate, "strategy_command_left", None),
                    "strategy_skill_ready": getattr(bstate, "strategy_skill_ready", None),
                    "money": getattr(bstate, "money", None),
                }
                if include_containers:
                    bench_raw = getattr(bstate, "bench_units", None)
                    bag_raw = getattr(bstate, "equip_bag", None)
                    snap["bench_units"] = dict(bench_raw) if bench_raw else {}
                    snap["equip_bag"] = dict(bag_raw) if bag_raw else {}
                return snap
        except RuntimeError:
            # 无锁测试桩或并发写入触发字典迭代异常时，重试后保守降级为未确认。
            continue
    return None


class _UnconfirmedShopAction(AlphaArkError):
    reason_code = "unconfirmed_shop_action"


class _PromoSlotReview(_UnconfirmedShopAction):
    """A promo-slot detail check either updated bench memory or quarantined one unverified slot."""

    def __init__(self, message: str, *, updated: bool = False):
        super().__init__(message)
        self.updated = updated


class _IdentityReview(AlphaArkError):
    """A single pre-drag check failed. Nothing has been moved or sold yet."""

    def __init__(self, message, piece, item, reading):
        super().__init__(message)
        self.piece, self.item, self.reading = piece, item, reading


@dataclass
class Step:
    bought_operator: bool = False
    pending: Any = None
    upgrade: dict | None = None
    recruited: str | None = None
    money: int | None = None
    promo_sale: tuple[int, str, int, int] | None = None


class _RosterReview:
    """Only the caller that committed the complete scan may pass these readings on."""

    def __init__(self, turn):
        self.turn = turn
        self.slots = {}

    def snapshot(self, key, img):
        # The capture backend may reuse its frame buffer while a drawer opens.
        area, slot = key
        self.slots.pop(key, None)
        item = area == "equip_bag"
        if area not in ("bench", "equip_bag") or (item and self.turn._bag_hidden(slot)):
            return None
        patch = self.turn._detail_patch({"slot": slot}, item, img)
        if patch is not None:
            return time.monotonic(), img.shape, self.turn.k, patch
        return None

    def capture(self, key, sample, rd):
        if sample is not None and self.turn._trusted_title(rd, key[0] == "equip_bag"):
            self.slots[key] = (*sample, rd)


class AlphaArkTurn:
    def __init__(self, owner, brain: AlphaArkBrain, context, controller, scale, actions):
        self.owner, self.brain = owner, brain
        self.turn_started_mono = time.monotonic()
        self.coop_prep = None
        self.reposition_cut_short = False
        self.context, self.controller = context, controller
        self.k, self.actions = scale, actions
        self.actor = None
        self.ended = False
        self._layout_review_pending = False
        self._layout_moved = False
        self._pending_refresh = None
        self._pending_freeze = False
        self._last_offer = None
        self._preview = None
        self._resolved = set()
        self._unreadable = set()
        self._rejected_equips: set[tuple[int, int]] = set()
        self._full_equip_targets: set[int] = set()
        self._last_current_promo = False
        self._placement_notes = []
        # Only for this OCR turn. A UID identifies a position, not an instance.
        self._verified_details = {}
        self._roster_details = {}
        self._reviewed_slots = set()
        self._unverified = {}
        self._unsupported_bench_patches = {}
        self._review_round = None
        self._strategy_skill_round: Any = None
        self._strategy_skill_attempts: int = 0
        self._strategy_skill_spent_round: Any = None
        self.local_review = True

    def result(self):
        out = dict(engine=self.brain.active_engine_name, posture="alphaark",
                   actions=self.actions, gestures=len(self.actor.history) if self.actor else 0)
        if self._preview is not None:
            out.update(gestures=0, preview=self._preview)
        if self._placement_notes:
            out["placement_notes"] = self._placement_notes
        return out

    def check(self):
        self.owner._check_auto_input()
        if self.owner.read_manual_control()["pending_commands"]:
            raise AlphaArkError("收到人工指令，暂停当前操作")

    def frame(self):
        self.check()
        img = self.controller.post_screencap().wait().get()
        if img is None or not getattr(img, "size", 0) or img.shape[:2] != (self.actor.h, self.actor.w):
            raise AlphaArkError("截图不可用或尺寸改变")
        return img

    def current(self, *, wait_expand: bool = False, allow_promo: bool = False):
        img = self.frame()
        v = self.owner.vision
        # On a missing packet the same call falls back to vision. A phase-only
        # read omits shop_expanded, so it cannot authorize a shop gesture.
        if getattr(self.owner, "info_source", "vision") != "vision":
            now = self.owner.read_live_state(self.context, img, read_shop=True, controls_only=True, k=self.k)
        else:
            now = v.read_state(self.context, img, read_shop=True, controls_only=True, k=self.k)
        same_round = self.owner._state_round_token(now) == self.owner._state_round_token(self.st)
        if allow_promo and getattr(now, "in_promo_pick", False):
            raw_ready = str(getattr(now, "raw_ready", "") or "")
            if (
                getattr(now, "is_rest_phase", False)
                and not getattr(now, "is_ready", False)
                and not getattr(now, "is_battle", False)
                and "不足" not in raw_ready
                and same_round
            ):
                self._last_current_promo = True
                return img
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        if not self.same_rest(now) or not same_round:
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        self._last_current_promo = False
        if not now.shop_expanded or v.has_detail_panel(img):
            if wait_expand:
                self._wait_blocker = self._removal_obstruction(img, now)
                return None
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        return img

    def _point(self, piece, *, item=False):
        geo, a = self.owner.geo, self.actor
        if "cell" in piece:
            return geo.board_cell_point(*piece["cell"], a.w, a.h, shop_expanded=True)
        if item:
            return geo.equip_slot_point(piece["slot"], a.w, a.h, shop_expanded=True)
        return geo.bench_slot_point(piece["slot"], a.w, a.h, shop_expanded=True, k=self.k)

    @staticmethod
    def _trusted_title(rd, item):
        return (rd is not None and getattr(rd, "exact_title", False) is True
                and rd.panel_opened is True and rd.confidence >= .9 and bool(rd.name)
                and rd.kind == ("equipment" if item else "operator")
                and (item or rd.elite in (0, 1)))

    def _detail_patch(self, piece, item, img):
        """A tiny copy of the occupied cell, never the entire frame or the drawer."""
        from .geometry import PixelRect, StrongholdGeometry
        import cv2
        import numpy as np

        geo = getattr(self.owner, "geo", None)
        if not isinstance(img, np.ndarray) or not isinstance(geo, StrongholdGeometry):
            return None
        h, w = img.shape[:2]
        if "cell" in piece:
            rect = geo.board_cell_rect(*piece["cell"], w, h, shop_expanded=True)
        elif item:
            rect = geo.equip_slot_rect(piece["slot"], w, h, shop_expanded=True)
        else:
            rect = geo.bench_slot_rect(piece["slot"], w, h, shop_expanded=True, k=self.k)
        if not isinstance(rect, PixelRect):
            return None
        crop = img[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
        if not crop.size or np.ptp(crop) < 32:
            return None
        return cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)

    def roster_review(self):
        return _RosterReview(self) if self.local_review else None

    def accept_roster_review(self, review):
        """Use only the next decision, never a previous round or the result of a failed scan."""
        self._roster_details.clear()
        if review is None or not review.slots or review.turn is not self:
            return
        st = self.owner._last_live_state
        if (self.owner._state_round_token(st) is None or not st.is_rest_phase or not st.shop_expanded
                or st.is_battle or st.is_ready or st.in_promo_pick):
            return
        token = (st.round_num, st.is_question_round)
        if self._review_round != token:
            self.clear_review_memory()
            self._review_round = token
        self._verified_details.clear()
        self._roster_details.update(review.slots)
        review.slots.clear()

    def _bag_hidden(self, slot):
        o = self.owner
        return slot in o._confirmed_occluded_equip_slots or any(
            r.slot == slot and r.occluded for r in (o._last_equip_readings or ())
        )

    def _take_roster_detail(self, key, piece, img):
        sample = self._roster_details.pop(key, None)
        if sample is None or not self.local_review or key[0] in self.locked:
            return None
        t, shape, k, patch, rd = sample
        o, slot = self.owner, key[1]
        fresh = getattr(o, "_packet_in_rest_fresh", None)
        if (not 0 <= time.monotonic() - t <= 12 or img.shape != shape or k != self.k
                or self.st.in_promo_pick or key[0] in o._override_locked_fields
                or o._pending_board_merges or (callable(fresh) and fresh())):
            return None
        if rd.elite is not None and piece.get("elite") != bool(rd.elite):
            return None
        if key[0] == "equip_bag":
            if (self._bag_hidden(slot) or o._inspected_equip_cache.get(slot) is not rd
                    or o._equip_inspect_status.get(slot) != "confirmed"):
                return None
        else:
            meta = o.live_bench_meta.get(slot) or {}
            if (slot in o.live_bench_summon_slots or meta.get("uncertain", True)
                    or meta.get("name") != rd.name or meta.get("elite") != bool(rd.elite)
                    or list(meta.get("equips") or ()) != list(rd.equips or ())):
                return None
        return patch, rd

    def _inspect_once(self, piece, item, img, inspect, *, allow_roster=False):
        """The current frame and occupancy were checked by _read. Reuse only unchanged evidence."""
        import cv2

        key = ("board", tuple(piece["cell"])) if "cell" in piece else (
            "equip_bag" if item else "bench", piece["slot"])
        cached = self._verified_details.pop(key, None)
        from_roster = allow_roster and cached is None
        if from_roster:
            cached = self._take_roster_detail(key, piece, img)
        if cached is not None:
            old, rd = cached
            if rd.name == piece.get("name") and (item or bool(rd.elite) == bool(piece.get("elite"))):
                patch = self._detail_patch(piece, item, img)
                if patch is not None and patch.shape == old.shape:
                    diff = cv2.absdiff(old, patch)
                    if diff.mean() <= 3 and (diff > 24).mean() < .03:
                        self.check()
                        if from_roster:
                            _safe_print(f"  [局部复核] 刚核对过的原格未变，沿用「{rd.name}」")
                            return rd
                        self._verified_details[key] = cached
                        _safe_print(f"  [局部复核] 原格未变，沿用已确认的「{rd.name}」")
                        return rd
        rd = inspect()
        if self.local_review and self._trusted_title(rd, item):
            patch = self._detail_patch(piece, item, img)
            if patch is not None:
                self._verified_details[key] = (patch, rd)
        return rd

    def _read(self, piece, *, item=False, discover=False, allow_roster=False):
        self.owner._check_auto_input("click_inspect_uncertain")
        img = self.current()
        if "cell" in piece:
            cell = tuple(piece["cell"])
            scan = self._deployment()._grid_frame(img)
            if cell not in scan.scores:
                if self.actor is not None and hasattr(self.actor, "_sleep"):
                    self.actor._sleep(140)
                    img = self.current()
                    scan = self._deployment()._grid_frame(img)
                if cell not in scan.scores:
                    known_cell = cell in self.owner.board_unit_records or cell in self.owner.occupied_board_cells
                    in_patches = cell in getattr(scan, "patches", ())
                    allow_detail_fallback = (
                        known_cell
                        and in_patches
                        and self.owner.read_manual_control().get("click_inspect_uncertain", True)
                    )
                    if not allow_detail_fallback:
                        raise AlphaArkError(f"场上 {piece['cell']} 无法确认占用")
                    _safe_print(f"  [低对比棋盘复核] 场上 {piece['cell']} 视觉未检出占用，改用详情查名核验")
        elif piece["slot"] not in (self._bag(img) if item else self._hand(img)):
            area = "装备" if item else "整备"
            if discover:
                # 晋升特效或新入手的干员会暂时遮挡装备行。未命名候选消失时
                # 不点原坐标，返回上层重新观察。执行已选动作时仍须严格核对。
                _safe_print(f"  [详情跳过] {area} #{piece['slot']} 候选已消失或被遮挡，重新读屏")
                return None
            if item:
                self._forget_item_identity(piece["slot"])
            raise AlphaArkError(f"{area} #{piece['slot']} 已变化")
        if item:
            rd_eq = self._packet_equip_at(piece)
            if rd_eq is not None:
                return rd_eq
            occluded_slot = any(
                int(getattr(r, "slot", -1)) == piece["slot"] and getattr(r, "occluded", False)
                for r in getattr(self.owner, "_last_equip_readings", ())
            )
            return self._inspect_once(piece, True, img, lambda: self.owner._inspect_equip_slot_via_detail(
                self.context, self.controller, self.actor, piece["slot"],
                before_image=img, shop_expanded=True,
                label=f"AlphaArk 复核 {piece.get('name', '')}",
                occluded=occluded_slot,
            ), allow_roster=allow_roster)
        pk_row = self._packet_operator_at(piece)
        if pk_row is not None:
            eq_names = list(pk_row.get("equips") or [])
            rd_pk = DetailPanelReading(
                str(pk_row.get("name")), "operator", 1.0,
                elite=1 if pk_row.get("elite") else 0,
                equips=eq_names, panel_opened=True,
            )
            if hasattr(self.owner, "_sync_detail_reading_equips"):
                self.owner._sync_detail_reading_equips(
                    rd_pk,
                    cell=tuple(piece["cell"]) if "cell" in piece else None,
                    bench_slot=piece.get("slot") if "cell" not in piece else None,
                    brain=self.brain,
                )
            self.check()
            return rd_pk
        return self._inspect_once(piece, False, img, lambda: self.owner.inspect_point_via_detail(
            self.context, self.controller, self.actor, self._point(piece, item=False),
            expected_kind="operator", before_image=img,
            shop_expanded=True, label=f"AlphaArk 复核 {piece.get('name', '')}",
            retry_blank_operator=True, retry_operator_level=True,
        ), allow_roster=allow_roster)

    def _same_name_elite_context(self, op_name: str) -> tuple[int, bool]:
        """统计当前账本中同名干员的副本总数及是否存在精锐副本（供同名防误卖与等级复核使用）。"""
        o = self.owner
        copies = 0
        has_elite = False
        for meta in (getattr(o, "board_unit_meta", None) or {}).values():
            if isinstance(meta, dict) and meta.get("name") == op_name:
                copies += 1
                if meta.get("elite"):
                    has_elite = True
        for meta in (getattr(o, "live_bench_meta", None) or {}).values():
            if isinstance(meta, dict) and meta.get("name") == op_name:
                copies += 1
                if meta.get("elite"):
                    has_elite = True
        return copies, has_elite

    def _forget_item_identity(self, slot):
        """An unreadable bag slot must be inspected again before reuse."""
        o = self.owner
        if "equip_bag" in getattr(self, "locked", ()) or "equip_bag" in o._override_locked_fields:
            return
        o._inspected_equip_cache.pop(slot, None)
        o._equip_inspect_status[slot] = "uncertain"
        self._unreadable.discard(("unknown_bag", slot))
        occluded = slot in o._confirmed_occluded_equip_slots or any(
            r.slot == slot and r.occluded for r in o._last_equip_readings
        )
        o._confirmed_occluded_equip_slots.discard(slot)
        if occluded:
            o._occluded_equip_probe_slots.add(slot)

    def _confirm(self, piece, *, item=False, sale=False):
        if not sale and getattr(self, "_roster_details", None):
            rd = self._read(piece, item=item, allow_roster=True)
        else:
            rd = self._read(piece, item=item)
        same_copies, same_has_elite = (0, False) if item else self._same_name_elite_context(piece["name"])
        if (not item and rd is not None and rd.kind == "operator" and rd.name == piece["name"]
                and rd.panel_opened is not False and rd.confidence >= 0.80 and rd.elite is None
                and not getattr(rd, "panel_rechecked", False)
                and (sale or piece.get("elite") or same_copies >= 2)):
            if hasattr(self.actor, "_sleep"):
                self.actor._sleep(120)
            rd_retry = self._read(piece, item=False)
            if (rd_retry is not None and rd_retry.kind == "operator" and rd_retry.name == piece["name"]
                    and rd_retry.panel_opened is not False and rd_retry.confidence >= 0.80
                    and rd_retry.elite is not None):
                rd = rd_retry
        elite_mismatch = (
            rd is not None
            and rd.elite is not None
            and bool(rd.elite) != bool(piece.get("elite", False))
        )
        # 卖出高危防误卖：目标记为精锐、或同名存在精锐副本时，若详情栏仍无法读出等级确认精锐态，严禁盲卖
        sale_elite_unconfirmed = (
            sale
            and not item
            and rd is not None
            and rd.elite is None
            and (bool(piece.get("elite")) or same_has_elite)
        )
        if (rd is None or rd.kind != ("equipment" if item else "operator") or rd.name != piece["name"]
                or rd.panel_opened is False or rd.confidence < 0.80
                or elite_mismatch or sale_elite_unconfirmed):
            if item:
                self._forget_item_identity(piece["slot"])
            if rd is not None and (elite_mismatch or sale_elite_unconfirmed):
                lv_obs = getattr(rd, "level", None)
                raise _IdentityReview(
                    f"「{piece['name']}」的身份、精英状态与原格不一致，未执行"
                    f"（期望精锐={bool(piece.get('elite', False))}, 实读精锐={rd.elite}, 等级={lv_obs}）",
                    piece, item, rd,
                )
            raise _IdentityReview(f"「{piece['name']}」的身份、精英状态与原格不一致，未执行", piece, item, rd)
        if not item:
            cell = tuple(piece["cell"]) if "cell" in piece else None
            bench_slot = piece.get("slot") if cell is None else None
            synced: list[str] = []
            if hasattr(self.owner, "_sync_detail_reading_equips"):
                synced = self.owner._sync_detail_reading_equips(
                    rd, cell=cell, bench_slot=bench_slot, brain=self.brain,
                )
            max_eq = equip_capacity(piece.get("canonical_name", piece["name"]))
            obs_count = max(len(synced), len(getattr(rd, "equips", None) or ()))
            if obs_count >= max_eq and piece.get("uid") is not None:
                self._full_equip_targets.add(piece["uid"])
                if cell is not None:
                    confirmed_full = getattr(self.owner, "_confirmed_full_equip_cells", None)
                    if confirmed_full is not None and hasattr(confirmed_full, "add"):
                        confirmed_full.add(cell)
        self.check()
        return rd

    def _hand(self, img):
        pk = self.owner._packet_bench_slots() if hasattr(self.owner, "_packet_bench_slots") else None
        if isinstance(pk, set):
            return set(pk)
        return set(self.owner.vision.detect_occupied_bench_slots(img, k=self.k))

    def _packet_operator_at(self, piece) -> dict | None:
        """抓包新鲜时核对指定手牌槽/棋盘格的干员名字是否与目标一致；一致返回 meta，不一致返回 None。"""
        o = self.owner
        if getattr(o, "info_source", "vision") == "vision":
            return None
        if o._packet_in_rest_fresh() is not True:
            return None
        snap = o._packet_fresh_snapshot(st_need_prep=True)
        if not isinstance(snap, dict):
            return None
        name = piece.get("name")
        if "cell" in piece:
            c0, r0 = int(piece["cell"][0]), int(piece["cell"][1])
            for u in snap.get("board") or []:
                if isinstance(u, dict) and int(u.get("col", -1)) == c0 and int(u.get("row", -1)) == r0:
                    if str(u.get("name") or "") == name:
                        return u
                    return None
            return None
        from agent.packet_adapter import packet_bench_entries
        bench = packet_bench_entries(snap)
        row = bench.get(int(piece["slot"]))
        if row is not None and row.get("name") == name:
            return row
        return None

    def _packet_equip_at(self, piece) -> DetailPanelReading | None:
        """抓包新鲜时直接按协议 beq 核对装备槽名字（几何槽 = 4 - beq.slot），避免立绘遮挡详情栏导致误暂停。"""
        o = self.owner
        if getattr(o, "info_source", "vision") == "vision":
            return None
        if o._packet_in_rest_fresh() is not True:
            return None
        snap = o._packet_fresh_snapshot(st_need_prep=True)
        if not isinstance(snap, dict):
            return None
        slot = int(piece["slot"])
        for e in snap.get("beq") or []:
            if not isinstance(e, dict):
                continue
            geom_slot = 4 - int(e.get("slot", -1))
            if geom_slot != slot:
                continue
            full = str(e.get("name") or "").strip()
            short = str(e.get("shortName") or "").strip()
            want = str(piece.get("name") or "").strip()
            if want and (want == full or want == short):
                # beq 未直接给精锐标记，elite 置 None 交由消费后核验，避免普通/精锐误比对
                return DetailPanelReading(want, "equipment", 1.0, elite=None, panel_opened=True, raw_text="packet")
            return None
        return None

    def _bag(self, img):
        o = self.owner
        if getattr(o, "info_source", "vision") != "vision" and o._packet_in_rest_fresh() is True:
            snap = o._packet_fresh_snapshot(st_need_prep=True)
            if isinstance(snap, dict):
                return {
                    4 - int(e.get("slot", -1))
                    for e in (snap.get("beq") or [])
                    if isinstance(e, dict) and 0 <= 4 - int(e.get("slot", -1)) <= 4
                }
        vis = set(o._scan_equip_slots_safe(
            img, shop_expanded=True, k=self.k, occupied_bench_slots=list(self._hand(img))))
        occluded_now = {
            int(r.slot)
            for r in getattr(o, "_last_equip_readings", ())
            if getattr(r, "occluded", False)
        }
        if occluded_now:
            known = (
                set(getattr(o, "_confirmed_occluded_equip_slots", ()))
                | set(getattr(o, "_occluded_equip_probe_slots", ()))
                | {
                    s
                    for s, rd in o._inspected_equip_cache.items()
                    if rd is not None
                    and rd.kind == "equipment"
                    and rd.name in self.brain.gear
                    and o._equip_inspect_status.get(s) not in {"failed", "uncertain"}
                }
            )
            vis |= (occluded_now & known)
        return vis

    def _deployment(self):
        if self.deployment is None:
            self.deployment = _BoardDeployment(self.owner, self.context, self.controller, self.actor,
                                               self.brain, self.st, self.k, self.locked, self.same_rest)
        return self.deployment

    def _patch_unchanged(self, old, current) -> bool:
        if old is None and current is None:
            return True
        if old is None or current is None or old.shape != current.shape:
            return False
        import cv2
        diff = cv2.absdiff(old, current)
        return bool(diff.mean() <= 3 and (diff > 24).mean() < .03)

    def _resolve_unread(self, seat, img=None):
        """Read an unknown card once. A summon or unreadable card still blocks its slot."""
        if self.st.in_promo_pick or not self.owner.read_manual_control().get("click_inspect_uncertain", True):
            return False
        o = self.owner
        bench_names = dict(o.live_bench_slots)
        for item, area, lock in ((False, "unknown_bench", "bench"), (True, "unknown_bag", "equip_bag")):
            if lock in self.locked:
                continue
            for slot in seat.state[area]:
                key = (area, slot)
                if key in self._unreadable or (not item and slot in o.live_bench_summon_slots):
                    continue
                if not item:
                    bname = bench_names.get(slot)
                    bmeta = o.live_bench_meta.get(slot) or {}
                    is_known_unsupported = bool(
                        bname
                        and bmeta.get("uncertain") is False
                        and bmeta.get("name") == bname
                        and self.brain.operator_name(bname, bmeta) not in self.brain.ops
                        and getattr(self.brain, "_is_unsupported_operator", lambda _n: False)(bname)
                    )
                    if is_known_unsupported:
                        cur_patch = self._detail_patch({"slot": slot}, False, img) if img is not None else None
                        cached_unsup = self._unsupported_bench_patches.get(slot)
                        if cached_unsup is None:
                            self._unsupported_bench_patches[slot] = (bname, cur_patch)
                            continue
                        old_name, old_patch = cached_unsup
                        if old_name == bname and self._patch_unchanged(old_patch, cur_patch):
                            continue
                        self._unsupported_bench_patches.pop(slot, None)
                    else:
                        self._unsupported_bench_patches.pop(slot, None)
                slot_occluded = bool(
                    item
                    and any(
                        int(getattr(r, "slot", -1)) == slot and getattr(r, "occluded", False)
                        for r in getattr(o, "_last_equip_readings", ())
                    )
                )
                if slot_occluded:
                    has_evidence = (
                        slot in getattr(o, "_occluded_equip_probe_slots", ())
                        or slot in getattr(o, "_confirmed_occluded_equip_slots", ())
                        or slot in o._inspected_equip_cache
                    )
                    if not has_evidence:
                        continue
                rd = self._read({"slot": slot}, item=item, discover=True)
                self._unreadable.add(key)
                if item and rd and rd.kind == "equipment" and rd.name in self.brain.gear and rd.confidence >= 0.80 and rd.panel_opened is not False:
                    o._inspected_equip_cache[slot] = rd
                    o._equip_inspect_status[slot] = "confirmed"
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                    if slot_occluded and hasattr(o, "_confirmed_occluded_equip_slots"):
                        o._confirmed_occluded_equip_slots.add(slot)
                        _safe_print(f"  [遮挡装备查名确认] 装备#{slot} -> 「{rd.name}」(置信度={rd.confidence:.2f})")
                elif item and slot_occluded and rd is not None and rd.panel_opened is False and not rd.name:
                    o._inspected_equip_cache.pop(slot, None)
                    o._equip_inspect_status.pop(slot, None)
                    if hasattr(o, "_confirmed_occluded_equip_slots"):
                        o._confirmed_occluded_equip_slots.discard(slot)
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                elif item and slot_occluded and rd is not None and rd.kind == "operator":
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                elif (not item and rd and rd.kind == "operator" and rd.name
                      and rd.confidence >= 0.80 and rd.panel_opened is not False):
                    canonical = self.brain.operator_name(rd.name)
                    if canonical in self.brain.ops:
                        o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != slot] + [(slot, rd.name)]
                        elite_known = rd.elite in (0, 1)
                        meta = dict(
                            name=rd.name,
                            elite=bool(rd.elite == 1) if elite_known else False,
                            equips=list(rd.equips or ()),
                            source="detail_panel",
                            inspect_status="confirmed" if elite_known else "level_unconfirmed",
                            confidence=rd.confidence,
                            uncertain=False,
                        )
                        if canonical != rd.name:
                            meta.update(is_stand_in=True, canonical_name=canonical)
                        o.live_bench_meta[slot] = meta
                        self._unsupported_bench_patches.pop(slot, None)
                    elif getattr(self.brain, "_is_unsupported_operator", lambda _n: False)(rd.name):
                        o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != slot] + [(slot, rd.name)]
                        o.live_bench_meta[slot] = dict(
                            name=rd.name,
                            elite=bool(rd.elite == 1) if rd.elite in (0, 1) else False,
                            equips=list(rd.equips or ()),
                            source="detail_panel",
                            inspect_status="confirmed",
                            confidence=rd.confidence,
                            uncertain=False,
                        )
                        cur_patch = self._detail_patch({"slot": slot}, False, img) if img is not None else None
                        self._unsupported_bench_patches[slot] = (rd.name, cur_patch)
                elif not item and rd and rd.name and o.vision.get_summon_meta(rd.name):
                    o._record_bench_summon(slot, rd.name)
                # Closing details may move the camera. Never act on the old frame.
                return True
        return False

    def _snapshot(self, phase):
        o = self.owner
        o._last_live_state = self.st
        o._last_planned_units = self.brain.plan_board_deployment()
        o._save_ai_memory_snapshot(phase=phase, ui_scale=self.k, min_interval=0.0, preview=self._preview)

    @staticmethod
    def _shop_sig(st):
        return tuple((i, c.kind, c.name, c.bought) for i, c in sorted(st.shop_cards.items()))

    def _remember_shop_action(self):
        # A forced retry or a full reconciliation can reconstruct AlphaArkTurn.
        # Record *before* dispatch, since the input call itself may time out.
        self.owner._alpha_pending_shop = (
            self.owner._state_round_token(self.st), self._pending_refresh, self._pending_freeze,
        )
        if self._pending_refresh is not None and getattr(self.owner, "_packet_recovery_guard", None) is not None:
            bridge = getattr(self.owner, "_packet_bridge", None)
            if bridge is not None and hasattr(bridge, "begin_ocr_refresh"):
                bridge.begin_ocr_refresh(self.st, self.owner._alpha_pending_shop)

    def _shop_receipt_error(self, st, *, packet_mode):
        if self._pending_freeze:
            if not st.is_rest_phase or st.in_promo_pick or not st.shop_expanded or st.frozen is not True:
                return "未确认冻结成功，不重复切换"
            return None
        balance, free, old = self._pending_refresh
        if not st.is_rest_phase or st.in_promo_pick or not st.shop_expanded or st.money is None or balance is None:
            return "刷新后无法确认余额"
        # Disappearing cards or a blank shelf during animation are not a receipt.
        visible = {
            (i, card.kind, card.name, False) for i, card in st.shop_cards.items()
            if card.name and not card.bought and not card.uncertain and i not in st.uncertain_shop_slots
        }
        moved = bool(visible.difference(old))
        # A packet snapshot can reflect the temporary cost of a free roll
        # before the server corrects it. A vision fallback must verify payment.
        if packet_mode and moved and not getattr(st, "vision_fallback", False):
            return None
        if free and st.money < balance:
            return "免费刷新后检测到扣款，请核对"
        if not free and st.money >= balance:
            return _NO_REFRESH_DEBIT
        if not moved and not (visible and free and st.free_refreshes < free and not packet_mode):
            return "刷新后商品未更新，已阻止重复操作"
        return None

    def _stable_refresh_candidate(self, st, *, handed_back):
        """Only a complete, readable shop can retire an ambiguous paid roll.
        Never book a debit. All subsequent rolls in this round will be blocked.
        """
        balance, free, old = self._pending_refresh
        if (free or not balance or st.money != balance or st.free_refreshes or st.refresh_cost == 0
                or st.upgrade_pending or st.uncertain_shop_slots or not st.level):
            return None
        capacity = st.shop_capacity or (4 if st.level == 1 else 5 if st.level < 4 else 6)
        if capacity not in (4, 5, 6):
            return None
        slots = set(range(6 - capacity, 6))
        sold = set(st.sold_shop_slots) | {i for i, c in st.shop_cards.items() if c.bought}
        visible = {i: (c.kind, c.name) for i, c in st.shop_cards.items()
                   if c.name and not c.uncertain and not c.bought}
        if len(visible) < 2 or sold & visible.keys() or sold | visible.keys() != slots:
            return None
        known = {i: (kind, name) for i, kind, name, bought in old if name and not bought}
        changed = sum(known[i] != visible[i] for i in known.keys() & visible.keys())
        if not handed_back and changed < 2:
            return None
        return (st.money, st.level, st.refresh_cost, self._shop_sig(st), tuple(sorted(sold)))

    def _clear_shop_action(self):
        self._pending_refresh, self._pending_freeze = None, False
        self.owner._alpha_pending_shop = None
        self.owner._alpha_refresh_handoff = None

    def verify_shop_action(self, actor, st, img):
        """Settle a pending click before OCR recovery, preserving the matching screenshot."""
        self.actor = actor
        o = self.owner
        packet_mode = getattr(o, "info_source", "vision") != "vision"
        token = getattr(o, "_state_round_token", lambda s: s.round_num)
        pending = getattr(o, "_alpha_pending_shop", None)
        expected = token(st)
        if isinstance(pending, tuple):
            recorded, self._pending_refresh, self._pending_freeze = pending
            # Only a known, different rest round can retire the old guard.
            if (recorded is not None and expected is not None and recorded != expected
                    and st.is_rest_phase and not st.is_ready and not st.is_battle):
                self._clear_shop_action()
            else:
                expected = recorded
        if self._pending_refresh or self._pending_freeze:
            action = "刷新" if self._pending_refresh else "冻结"
            retries = 8 if packet_mode else (3 if self.actor is not None else 0)
            handed_back = pending is not None and getattr(o, "_alpha_refresh_handoff", None) is pending
            stable, consecutive = None, 0
            balances = []
            for attempt in range(retries + 1):
                if st is not None and (st.is_battle or st.is_ready or token(st) not in (None, expected)):
                    raise _UnconfirmedShopAction(f"{action}复核时回合或阶段已变化，停止操作")
                if st is None or expected is None or token(st) is None or "不足" in (st.raw_ready or ""):
                    err = f"{action}后无法确认当前回合"
                elif (img is not None and (not packet_mode or getattr(st, "vision_fallback", False))
                      and o.vision.has_detail_panel(img)):
                    err = f"{action}后画面仍被遮挡，未重复操作"
                else:
                    err = self._shop_receipt_error(st, packet_mode=packet_mode)
                if not err:
                    self._clear_shop_action()
                    break
                if self._pending_refresh:
                    balances.append(getattr(st, "money", None))
                # A missing/obscured frame always breaks the streak. Count only
                # newly captured frames, never the initial cached observation.
                if attempt and img is not None and err == _NO_REFRESH_DEBIT and not packet_mode:
                    view = self._stable_refresh_candidate(st, handed_back=handed_back)
                    consecutive = (consecutive + 1 if view == stable else 1) if view else 0
                    stable = view
                else:
                    stable, consecutive = None, 0
                if attempt == retries:
                    if self._pending_refresh:
                        balance, free, _ = self._pending_refresh
                        _safe_print(f"  [刷新复核] R{expected} 原余额={balance} 免费次数={free} "
                                    f"复读余额={balances} 连续稳定帧={consecutive} 交还={handed_back}")
                    if consecutive >= 3 and pending is not None:
                        o._check_auto_input()
                        o._alpha_skip_refresh_round = expected
                        self._clear_shop_action()
                        _safe_print(f"  [刷新保护] R{expected} 未确认扣款，按稳定画面继续，本回合不再刷新")
                        break
                    raise _UnconfirmedShopAction(err)
                time.sleep(0.20 if packet_mode else 0.14)
                try:
                    img = self.frame()
                except AlphaArkError as exc:
                    raise _UnconfirmedShopAction(f"{action}复核终止：{exc}") from exc
                # Recheck the full shelf, never replay the gesture. A controls-only
                # OCR read would turn all old cards into missing cards.
                st = o.read_live_state(self.context, img, read_shop=True, k=self.k)
        return st, img

    def _verify_previous(self, st):
        o = self.owner
        packet_mode = getattr(o, "info_source", "vision") != "vision"
        if self._pending_refresh or self._pending_freeze or getattr(o, "_alpha_pending_shop", None):
            st, _ = self.verify_shop_action(self.actor, st, None)
        if st.in_promo_pick and self._last_offer == self._shop_sig(st):
            # 已确认领取的三选一，服务器还没把普通商店推回来时抓包快照会短暂保留候选卡；
            # 引擎标记 picked 非空时先等一小会儿让商店恢复，避免误报“晋升页面未变化”触发全盘对账。
            if getattr(st, "promo_picked", False) and packet_mode:
                for _ in range(8):
                    time.sleep(0.20)
                    try:
                        img_now = self.frame()
                        fresh = o.read_live_state(
                            self.context, img_now, read_shop=False, controls_only=True, k=self.k,
                        )
                    except (AutoInputStopped, InputChannelError):
                        raise
                    except Exception:
                        break
                    if fresh is None:
                        continue
                    st = fresh
                    if not st.in_promo_pick or self._shop_sig(st) != self._last_offer:
                        break
            if st.in_promo_pick and self._last_offer == self._shop_sig(st):
                raise AlphaArkError("晋升页面未变化，已阻止重复领牌")
        self._last_offer = None
        return st

    def reset_after_reconcile(self):
        """全盘对账自愈后清理本步暂态标记，避免旧状态误拦截下一轮模型决策。"""
        self._pending_freeze = False
        self._pending_refresh = None
        self._last_offer = None
        self._unreadable.clear()
        self._resolved.clear()
        self.deployment = None
        self.clear_review_memory()

    def clear_review_memory(self):
        self._roster_details.clear()
        self._verified_details.clear()
        self._reviewed_slots.clear()
        self._unverified.clear()
        self._unsupported_bench_patches.clear()

    def _sync_strategy_skill_round(self, round_token: Any) -> None:
        if self._strategy_skill_round != round_token:
            self._strategy_skill_round = round_token
            self._strategy_skill_attempts = 0
            if self._strategy_skill_spent_round != round_token:
                self._strategy_skill_spent_round = None

    def _is_band_gain_active(self) -> bool:
        o, brain = self.owner, self.brain
        if str(getattr(getattr(brain, "env", None), "strategy_id", "") or "") == "band_gain":
            return True
        if str(getattr(o, "match_strategy_id", "") or "") == "band_gain":
            return True
        bridge = getattr(o, "_packet_bridge", None)
        snap = _read_packet_state_snapshot(bridge, include_containers=False)
        if snap is not None:
            if snap["strategy_id"] == "band_gain":
                return True
            if snap["strategy_command_strategy_id"] == "band_gain":
                return True
            if snap["strategy_command_id"] == "aceffect_band_97":
                return True
        return False

    def _packet_has_command_for_round(self, st) -> bool:
        o = self.owner
        bridge = getattr(o, "_packet_bridge", None)
        if bridge is None or getattr(o, "info_source", "vision") == "vision":
            return False
        snap = _read_packet_state_snapshot(bridge, include_containers=False)
        if snap is None:
            return False
        limit = snap["strategy_command_limit"]
        cmd_round = snap["strategy_command_round"]
        return bool(limit is not None and limit > 0 and cmd_round == getattr(st, "round_num", None))

    @staticmethod
    def _identity_signature(piece):
        return piece.get("name"), bool(piece.get("elite"))

    def _try_reposition(self, seat):
        """A failed identity check holds its cell, not unrelated confirmed operators."""
        if "board" in self.locked or seat.unknown_board:
            return False
        held = {uid for uid, signature in self._unverified.items()
                if uid in seat.pieces and "cell" in seat.pieces[uid]
                and self._identity_signature(seat.pieces[uid]) == signature}
        if not held:
            self._reposition(seat)
            return True
        o = self.owner
        movable = set()
        for row in seat.state["board"]:
            cell = tuple(row["cell"])
            meta = o.board_unit_meta.get(cell) or {}
            if (row["uid"] not in held and cell in o.occupied_board_cells
                    and cell not in o.summon_board_cells and cell not in o._turn_risk_cells
                    and not (o._pending_board_verify.get(cell) or {}).get("high_risk")
                    and o.board_unit_records.get(cell) == meta.get("name") == seat.identity(row["uid"])["name"]
                    and meta.get("elite") is bool(row["elite"]) and meta.get("uncertain") is False
                    and meta.get("inspect_status") == "confirmed"):
                movable.add(row["uid"])
        held_cells = sorted(tuple(seat.identity(uid)["cell"]) for uid in held)
        _safe_print(f"  [局部摆位] 保留未核实格 {held_cells}，{len(movable)} 名已确认干员可直达空位")
        if not movable:
            return False
        self._reposition(seat, direct_only=movable)
        return True

    def _review_identity(self, exc):
        """Patch only a proven slot, then rank again. No pre-check failure authorizes the old drag."""
        o, brain, rd, p, item = self.owner, self.brain, exc.reading, exc.piece, exc.item
        cell = tuple(p["cell"]) if "cell" in p else None
        slot = p.get("slot")
        area = "equip_bag" if item else "board" if cell is not None else "bench"
        uid = p.get("uid")
        if (not self.local_review or uid is None or self.st.in_promo_pick
                or not self.st.is_rest_phase or self.st.is_battle or self.st.is_ready
                or area in self.locked or area in o._override_locked_fields
                or not o.read_manual_control().get("click_inspect_uncertain", True)):
            return False
        self.check()
        if cell is not None:
            if cell in o.summon_board_cells or o.board_unit_records.get(cell) != p["name"]:
                return False
        elif not item and (slot in o.live_bench_summon_slots or dict(o.live_bench_slots).get(slot) != p["name"]):
            return False
        label = f"装备 #{slot}" if item else f"场上 {cell}" if cell is not None else f"整备 #{slot}"
        display = getattr(rd, "name", None)
        model_name = display if item else brain.operator_name(display, p if p["name"] == display else None)
        trusted = (uid not in self._reviewed_slots and self._trusted_title(rd, item)
                   and model_name in (brain.gear if item else brain.ops)
                   and (item or (model_name in brain.env.catalog.operators
                                 and all(eq in brain.gear for eq in rd.equips or ()))))
        if not trusted:
            if not o._is_force_continue():
                return False
            # A title in the skill description, a missing LV, or a second
            # contradiction is not evidence that the unit has been replaced.
            self._unverified[uid] = self._identity_signature(p)
            if item:
                self._unreadable.add(("unknown_bag", slot))
            _safe_print(f"  [局部复核] {label}「{p['name']}」身份未核实，跳过涉及此格的操作，改选下一候选")
            return True
        self._reviewed_slots.add(uid)
        if item:
            o._inspected_equip_cache[slot] = rd
            o._equip_inspect_status[slot] = "confirmed"
            o._occluded_equip_probe_slots.discard(slot)
            if any(x.slot == slot and x.occluded for x in o._last_equip_readings):
                o._confirmed_occluded_equip_slots.add(slot)
        else:
            # An actual replacement must not inherit the previous unit's items.
            same = p["name"] == rd.name
            if cell is not None:
                o.board_unit_records[cell] = rd.name
                o._set_board_unit_meta(cell, rd.name, elite=bool(rd.elite),
                                       equips=None if same else [], equip_items=None if same else [],
                                       source="detail_panel", inspect_status="confirmed",
                                       confidence=rd.confidence, uncertain=False)
            else:
                o.live_bench_slots = [(i, rd.name if i == slot else n) for i, n in o.live_bench_slots]
                meta = dict(o.live_bench_meta.get(slot, {})) if same else {}
                meta.update(name=rd.name, elite=bool(rd.elite), source="detail_panel",
                            inspect_status="confirmed", confidence=rd.confidence, uncertain=False)
                o.live_bench_meta[slot] = meta
            o._sync_detail_reading_equips(rd, cell=cell, bench_slot=slot, brain=brain)
            self._full_equip_targets.discard(uid)
            self._rejected_equips = {pair for pair in self._rejected_equips if pair[1] != uid}
        level = "" if item else (" · 精锐" if rd.elite else " · 初始")
        _safe_print(f"  [局部复核] {label}「{p['name']}」→「{rd.name}」{level}，已更新记忆，重新决策")
        self._snapshot("AlphaArk · 局部复核完成")
        return True

    def _promo_frame(self):
        """晋升腾位只认同一回合、同一批免费牌和实际满员的整备区。"""
        o, st = self.owner, self.st
        self.check()
        o._check_recovery_input()
        o._check_auto_input("click_inspect_uncertain")
        img = self.frame()
        fresh = o.vision.read_state(self.context, img, read_shop=True, k=self.k, read_covenants=False)
        if (not fresh.is_rest_phase or fresh.is_ready or fresh.is_battle or not fresh.in_promo_pick
                or not fresh.hand_full or fresh.money is None or fresh.money != st.money
                or o._state_round_token(fresh) != o._state_round_token(st)
                or fresh.shop_layout_conflict or fresh.uncertain_shop_slots
                or self._shop_sig(fresh) != self._shop_sig(st)
                or not 1 <= len(fresh.shop_cards) <= 3
                or any(c.kind != "operator" or c.bought or c.uncertain or c.price != 0
                       or c.tap_point != st.shop_cards[i].tap_point for i, c in fresh.shop_cards.items())
                or o.vision.has_detail_panel(img) or o.vision.is_sell_overlay_visible(self.context, img)
                or set(o.vision.detect_occupied_bench_slots(img, k=self.k)) != set(range(10))):
            raise _UnconfirmedShopAction("晋升牌面、回合或整备区已变化，未卖牌")
        return img

    def _promo_store(self, attr: str):
        o = self.owner
        want_dict = attr.endswith("unverified")
        store = getattr(o, attr, None)
        if not isinstance(store, dict if want_dict else set):
            store = {} if want_dict else set()
            setattr(o, attr, store)
        return store

    def _promo_unverified_blocked(self, rnd, sig, img):
        """只屏蔽同一批晋升牌中视觉补丁未变的未核实槽位；牌面或槽位图像变化时自动解除重核。"""
        unverified = self._promo_store("_alpha_promo_unverified")
        reviewed = self._promo_store("_alpha_promo_reviewed")
        for key in list(reviewed):
            if key[:2] != (rnd, sig):
                reviewed.discard(key)
        blocked_uids = set()
        for key, old_patch in list(unverified.items()):
            k_rnd, k_sig, k_slot = key
            if (k_rnd, k_sig) != (rnd, sig):
                unverified.pop(key, None)
                continue
            if img is not None:
                cur_patch = self._detail_patch({"slot": k_slot}, False, img)
                if not self._patch_unchanged(old_patch, cur_patch):
                    unverified.pop(key, None)
                    continue
            blocked_uids.add(("unverified", 100 + k_slot))
        return blocked_uids

    def _free_promo_slot(self, seat, blocked, img=None):
        o, st = self.owner, self.st
        rnd = o._state_round_token(st)
        if (rnd is None or o._alpha_offer_sale_round == rnd or not o._is_force_continue()
                or {"money", "shop", "bench"} & self.locked):
            raise _UnconfirmedShopAction("晋升未确认可腾位，请手动处理，未重复出售")
        if not seat.state["bench"] or (not seat.state["board"] and st.remaining_deploy == 0):
            raise AlphaArkError("晋升满员，先核对当前场上和整备区名单")
        sig = self._shop_sig(st)
        promo_blocked = set(blocked) | self._promo_unverified_blocked(rnd, sig, img)
        plan = self.brain.promo_bench_sale(seat, st, locked=self.locked, blocked=promo_blocked)
        if plan is None:
            raise _UnconfirmedShopAction("晋升满员，没有可安全出售并换取免费卡的整备干员")
        piece, pick = plan
        slot, name = piece["slot"], piece["name"]
        if (slot in o.live_bench_summon_slots or (slot, name) not in o.live_bench_slots
                or o.live_bench_meta.get(slot, {}).get("uncertain")):
            raise _UnconfirmedShopAction("晋升腾位目标身份不可靠，未出售")
        before_img = self._promo_frame()
        rd = o.inspect_point_via_detail(
            self.context, self.controller, self.actor, self._point(piece),
            expected_kind="operator", before_image=before_img, shop_expanded=True,
            label=f"晋升腾位整备#{slot}", retry_blank_operator=True, retry_operator_level=True,
        )
        if (rd is None or rd.kind != "operator" or rd.name != name or rd.panel_opened is False
                or rd.confidence < 0.80 or rd.elite is None or rd.elite or rd.equips):
            reviewed = self._promo_store("_alpha_promo_reviewed")
            unverified = self._promo_store("_alpha_promo_unverified")
            key = (rnd, sig, slot)
            display = getattr(rd, "name", None)
            same = display == name
            model_name = self.brain.operator_name(display, piece if same else None) if display else ""
            trusted_update = (
                key not in reviewed
                and self._trusted_title(rd, False)
                and model_name in getattr(self.brain, "ops", ())
                and model_name in getattr(getattr(getattr(self.brain, "env", None), "catalog", None), "operators", ())
                and all(eq in getattr(self.brain, "gear", ()) for eq in (rd.equips or ()))
            )
            if trusted_update:
                reviewed.add(key)
                unverified.pop(key, None)
                o.live_bench_slots = [(i, rd.name if i == slot else n) for i, n in o.live_bench_slots]
                meta = dict(o.live_bench_meta.get(slot, {})) if same else {}
                meta.update(
                    name=rd.name,
                    elite=bool(rd.elite),
                    source="detail_panel",
                    inspect_status="confirmed",
                    confidence=rd.confidence,
                    uncertain=False,
                )
                if not same:
                    meta["equips"] = []
                    meta["equip_items"] = []
                    if model_name and model_name != rd.name:
                        meta.update(is_stand_in=True, canonical_name=model_name)
                o.live_bench_meta[slot] = meta
                if hasattr(o, "_sync_detail_reading_equips"):
                    o._sync_detail_reading_equips(rd, cell=None, bench_slot=slot, brain=self.brain)
                level_txt = " · 精锐" if rd.elite else " · 初始"
                eq_txt = f" · 装备={list(rd.equips)}" if rd.equips else ""
                _safe_print(
                    f"  [晋升局部复核] 整备 #{slot}「{name}」→「{rd.name}」{level_txt}{eq_txt}，已更新记忆，重新决策"
                )
                raise _PromoSlotReview(
                    f"晋升腾位整备#{slot}「{name}」已按详情更新为「{rd.name}」，未出售，重新决策",
                    updated=True,
                )
            unverified[key] = self._detail_patch(piece, False, before_img)
            self._unverified[piece["uid"]] = self._identity_signature(piece)
            _safe_print(
                f"  [晋升局部复核] 整备 #{slot}「{name}」身份、精锐或装备未核实，本批晋升跳过该槽，未出售"
            )
            # A visible but contradictory panel cannot authorize editing the
            # ledger, or a sale. Keep the slot blocked across recovery turns.
            if rd is not None and rd.panel_opened is True and rd.name:
                raise _UnconfirmedShopAction(
                    f"晋升腾位整备#{slot}「{name}」详情矛盾，已跳过本槽，未出售"
                )
            raise _PromoSlotReview(
                f"晋升腾位整备#{slot}「{name}」身份、精锐或装备未确认，未出售",
                updated=False,
            )
        # Closing details animates the free price tags back into their slots.
        # Take a fresh frame after the animation, keeping all pre-sale checks.
        self.actor._sleep(240)
        self._promo_frame()
        self.check()
        o._check_recovery_input()
        # 在触控前记下本次尝试。即使响应超时或控制器重建 AlphaArkTurn，也不能再卖一名。
        o._alpha_offer_sale_round = rnd
        _safe_print(f"  [晋升腾位] R{rnd} 原版模型预演可{pick.label}，先卖整备#{slot}「{name}」")
        self.actor.sell_bench_unit(slot, shop_expanded=True)
        expected = set(range(10)) - {slot}
        last_balance = None
        for _ in range(6):
            self.actor._sleep(180)
            frame = self.frame()
            now = o.vision.read_state(self.context, frame, read_shop=False, controls_only=True, k=self.k)
            if (now.is_battle or now.is_ready or o._state_round_token(now) not in (rnd, None)):
                break
            if (not now.is_rest_phase or o._state_round_token(now) != rnd
                    or set(o.vision.detect_occupied_bench_slots(frame, k=self.k)) != expected):
                last_balance = None
                continue
            balance = o.vision.read_money(self.context, frame, k=self.k)
            if balance is not None and balance > st.money and balance == last_balance:
                self.check()
                o._consume_bench_slot(slot)
                o._last_detected_bench_occ = sorted(expected)
                o._rebuild_unit_equipped_items(name)
                self.brain.record("sell", uid=piece["uid"], dest=None)
                self._unreadable.clear()
                self._promo_store("_alpha_promo_unverified").clear()
                self._promo_store("_alpha_promo_reviewed").clear()
                self.actions.append(f"晋升腾位 · 卖出整备 #{slot}「{name}」")
                _safe_print(f"  [晋升腾位确认] 整备#{slot} 已空，余额 {st.money} → {balance}，重新读取晋升牌")
                return Step(money=balance, promo_sale=(slot, name, st.money, balance))
            last_balance = balance
        # _alpha_offer_sale_round 已锁住这次腾位。交给回合恢复流程，禁止重卖。
        raise _UnconfirmedShopAction(f"晋升腾位整备#{slot} 出售结果不明，未重试")

    def step(self, actor, st, img, locked, blocked, map_id, same_rest, *, preview=False):
        token = (st.round_num, st.is_question_round)
        if self._review_round != token:
            self.clear_review_memory()
            self._review_round = token
        try:
            return self._step(actor, st, img, locked, blocked, map_id, same_rest, preview=preview)
        except _PromoSlotReview as exc:
            if preview:
                raise
            if exc.updated:
                self._snapshot("AlphaArk · 晋升局部复核完成")
            return Step()
        except _IdentityReview as exc:
            if preview or not self._review_identity(exc):
                raise
            return Step()
        finally:
            self._roster_details.clear()

    def _step(self, actor, st, img, locked, blocked, map_id, same_rest, *, preview=False):
        self.actor, self.st, self.locked = actor, st, set(locked)
        self.deployment, self.same_rest = None, same_rest
        self.st = self._verify_previous(st)
        if self.st is not st:
            # The caller's image and cached observations predate this receipt.
            return Step(money=self.st.money)
        brain, o = self.brain, self.owner
        if o._alpha_price_recheck is not None and not preview:
            recorded, slot, kind, name, expected = o._alpha_price_recheck
            card = st.shop_cards.get(slot)
            same_round = o._state_round_token(st) in (recorded, None)
            if same_round and (
                card is None or card.bought or card.uncertain or slot in st.uncertain_shop_slots
                or (card.kind, card.name, card.price) != (kind, name, expected)
            ):
                o._shop_inspect_cache.pop(slot, None)
                o._shop_inspect_status.pop(slot, None)
                raise _UnconfirmedShopAction(
                    f"卡位 #{slot}「{name}」画面价格仍无法核实为 {expected} 金，未购买或改选其他动作"
                )
            o._alpha_price_recheck = None
        try:
            brain.sync_live_state(st, map_id=None if "map_id" in locked else map_id)
        except Exception:
            pass
        # 满员时查不出名字的槽也不能当作空位。以真实画面核对，不能靠满员横幅猜十个槽。
        # 促销券领取的是装备，与整备区是否满员无关。
        gear_offer = bool(st.in_promo_pick and st.shop_cards
                          and all(c.kind == "equipment" for c in st.shop_cards.values()))
        full_offer = bool(not preview and st.in_promo_pick and not gear_offer
                          and st.hand_full and "bench" not in locked)
        if full_offer:
            visible = set(o.vision.detect_occupied_bench_slots(img, k=self.k))
            if visible != set(range(10)):
                raise AlphaArkError("免费晋升满员与整备区识别不一致，重新核对")
            o._last_detected_bench_occ = sorted(visible)
        round_token = o._state_round_token(st)
        self._sync_strategy_skill_round(round_token)
        seat_round = 15 if st.is_question_round else st.round_num
        skill_blocked = (
            self._strategy_skill_spent_round == round_token
            or self._strategy_skill_attempts >= 2
        )
        band_gain_active = self._is_band_gain_active()
        st_for_observe = st
        if (
            not preview
            and not skill_blocked
            and getattr(st, "strategy_skill_ready", None) is None
            and band_gain_active
            and img is not None
            and not self._packet_has_command_for_round(st)
            and hasattr(o.vision, "detect_active_strategy_ready")
        ):
            detected = o.vision.detect_active_strategy_ready(img, ui_scale=self.k)
            if detected is True:
                st_for_observe = copy(st)
                st_for_observe.strategy_skill_ready = True
        if not preview and skill_blocked and seat_round is not None:
            brain._strategy_skill_blocked_round = seat_round
        seat = brain.observe(o, st_for_observe, locked, map_id=map_id)
        if not preview and self._resolve_unread(seat, img=img):
            return Step()
        if not preview and not st.in_promo_pick and "money" in locked:
            raise AlphaArkError("余额被手动锁定，无法核对连续交易，请先解除")
        effective_rejected = set(self._rejected_equips)
        full_uids = set(self._full_equip_targets)
        confirmed_full_cells = getattr(o, "_confirmed_full_equip_cells", None) or ()
        if confirmed_full_cells:
            board_uid_fn = getattr(brain, "board_uid", AlphaArkBrain.board_uid)
            board_rows = seat.state.get("board") or ()
            board_uids = {row["uid"] for row in board_rows if "uid" in row}
            cell_to_uid = {
                (int(row["cell"][0]), int(row["cell"][1])): row["uid"]
                for row in board_rows
                if "uid" in row and "cell" in row and len(row["cell"]) >= 2
            }
            for full_cell in confirmed_full_cells:
                try:
                    c_key = (int(full_cell[0]), int(full_cell[1]))
                except (TypeError, ValueError, IndexError):
                    continue
                if c_key in cell_to_uid:
                    full_uids.add(cell_to_uid[c_key])
                else:
                    b_uid = board_uid_fn(c_key)
                    if b_uid in board_uids:
                        full_uids.add(b_uid)
        if full_uids:
            for bag_eq in seat.state["bag"]:
                eq_info = seat.identity(bag_eq["uid"])
                name = eq_info["name"]
                if name in NEEDS_FREE_SLOT_ON_USE or (
                    name not in TARGET_ITEMS and not o.vision.consumed_on_equip(name, eq_info.get("elite", False))
                ):
                    for full_uid in full_uids:
                        effective_rejected.add((eq_info["slot"], full_uid))
        # An occluded slot can briefly acquire the very same stale name after
        # a forced restart. Do not redirect that item to another operator.
        if o._alpha_uncertain_items:
            round_id = o._state_round_token(st)
            for row in seat.state["bag"]:
                item = seat.identity(row["uid"])
                if (round_id, item["slot"], item["name"]) in o._alpha_uncertain_items:
                    effective_rejected.add((item["slot"], None))
        held_round = getattr(o, "_alpha_skip_refresh_round", None)
        skip_refresh = held_round is not None and o._state_round_token(st) in (None, held_round)
        decision_blocked = set(blocked) | {ACT_REFRESH} if skip_refresh else blocked
        if skill_blocked or not band_gain_active or getattr(st_for_observe, "strategy_skill_ready", None) is not True:
            decision_blocked = set(decision_blocked) | {"strategy_skill"}
        if self._unverified:
            for uid, sig in list(self._unverified.items()):
                if uid not in seat.pieces or self._identity_signature(seat.pieces[uid]) != sig:
                    self._unverified.pop(uid)
            decision_blocked = set(decision_blocked) | {("unverified", uid) for uid in self._unverified}
        # A locked bench forbids a second sale, but does not make a confirmed free pick unsafe.
        offer_bridge = None
        decision_locks = locked
        guard = getattr(o, "_packet_recovery_guard", None)
        if (not preview and st.in_promo_pick and not gear_offer and self.locked == {"bench"} and callable(guard)
                and not o._override_locked_fields and not getattr(brain, "_override_locked_fields", None)
                and getattr(o, "_packet_bridge", None) is not None):
            offer_bridge = o._packet_bridge
            occupied = set(o.vision.detect_occupied_bench_slots(img, k=self.k))
            if not guard() or offer_bridge.review_sale_offer(st, occupied) is not True:
                raise _UnconfirmedShopAction("卖牌后免费晋升未通过核对或已处理，不重复点击")
            # Keep the original locks for observation, purchase, verification and later steps.
            decision_locks = self.locked - {"bench"}
        try:
            control = o.read_manual_control()
            threshold = 0 if preview else live_ready_threshold(control)
            choice = brain.decide(seat, st, locked=decision_locks, blocked=decision_blocked,
                                  auto_equip=control["auto_equip"], rejected_equips=effective_rejected,
                                  ready_review_pct=threshold)
        except AlphaArkOfferFull:
            if not full_offer or not o._is_force_continue():
                raise
            return self._free_promo_slot(seat, decision_blocked, img=img)
        except AlphaArkPriceMismatch as exc:
            if preview:
                raise
            card = st.shop_cards[exc.slot]
            o._alpha_price_recheck = (o._state_round_token(st), exc.slot, card.kind, card.name, exc.expected)
            o._shop_inspect_cache.pop(exc.slot, None)
            o._shop_inspect_status.pop(exc.slot, None)
            _safe_print(f"  [卡价复核] {exc}，重新读取卡位 #{exc.slot}")
            return Step()
        decision = brain.last_decision
        _safe_print(f"  [AlphaArk] R{seat.state['round']} {choice.label} | {decision['reason']} "
                    f"| #{decision['rank']} logit={decision['logit']:.3f}")
        if preview:
            if choice.kind == "end" and seat.state.get("tiles") and seat.state["board"]:
                brain.layout(seat)
            self.actions.append(choice.label)
            self._preview = dict(
                actions=self.actions, money=st.money, purchased_slots=[], input_count=0,
                planned=[dict(name=x.unit.name, col=x.col, row=x.row, facing=x.facing)
                         for x in brain.plan_board_deployment()],
                reason="只读预览。后续动作需重新读屏确认", decision=decision, placement=choice.placement,
            )
            self._snapshot("AlphaArk 只读预览")
            return Step()

        self._snapshot("AlphaArk · " + choice.label)
        self.check()
        if offer_bridge is not None:
            if (choice.kind != "offer" or choice.slot not in st.shop_cards or choice.raw.get("price", 0) != 0
                    or o._override_locked_fields or getattr(brain, "_override_locked_fields", None)
                    or not guard() or offer_bridge.review_sale_offer(st, occupied, claim=True) is not True):
                raise _UnconfirmedShopAction("卖牌复核期间仅允许已核实的免费晋升，不执行其他操作")
            _safe_print("  [抓包复核] 免费三选一、余额和整备空位一致，仅领取一次，保留卖牌保护")
        if choice.kind == "end":
            self._finish_purchase(seat, choice.label, review=bool(threshold))
            return Step()
        self._layout_review_pending = False
        if choice.kind in ("buy", "offer"):
            # A purchase can fuse three units, release gear, or refill the bag.
            self._verified_details.clear()
            self._reviewed_slots.clear()
            return self._purchase(choice, img, blocked)
        step = Step()
        if choice.kind == "refresh":
            if skip_refresh:
                raise _UnconfirmedShopAction("本回合有未确认的刷新，已阻止重复扣款")
            self.current()
            self._pending_refresh = (st.money, seat.state["free"], self._shop_sig(st))
            self._remember_shop_action()
            actor.refresh_shop(shop_expanded=True, button_center=st.refresh_button_center)
            o._invalidate_after_recruitment_use("refresh")
            clear_free_cache = getattr(o, "_invalidate_free_refresh_cache", None)
            if callable(clear_free_cache):
                # 刷新会消耗免费次数（也可能因奇迹盟约重新获得），必须强制下一帧重新 OCR，
                # 不能沿用刷新前的免费券记忆继续按 0 金决策。
                clear_free_cache()
            blocked.difference_update(range(ACT_BUY_START, ACT_BUY_START + 6))
            brain.record("refresh")
        elif choice.kind == "freeze":
            self.current()
            self._pending_freeze = True
            self._remember_shop_action()
            actor.toggle_freeze(shop_expanded=True, button_center=st.freeze_button_center)
            brain.record("freeze")
        elif choice.kind == "level":
            self.current()
            actor.upgrade_shop(shop_expanded=True, upgrade_center=st.upgrade_button_center,
                               already_pending=st.upgrade_pending)
            step.upgrade = dict(level=st.level, money=st.money, waits=0, spent=False, unchanged=0)
            brain.record("level")
        elif choice.kind == "field":
            self._field(seat.identity(choice.raw["uid"]), choice.placement)
        elif choice.kind in ("sell", "bench"):
            self._remove(seat.identity(choice.raw["uid"]), sale=choice.kind == "sell")
        elif choice.kind == "equip":
            eq_res = self._equip(seat.identity(choice.raw["item"]), seat.identity(choice.raw["target"]))
            if eq_res is _EQUIP_REJECTED:
                return Step()
            step.recruited = eq_res
        elif choice.kind == "link":
            brain.record("link", uid=choice.raw["source"], dest=choice.raw["target"])
        elif choice.kind == "strategy_skill":
            ok = self._use_strategy_skill(seat.identity(choice.raw["target_uid"]), st)
            self._verified_details.clear()
            self._reviewed_slots.clear()
            if not ok:
                return Step()
        else:
            raise AlphaArkError(f"未识别的操作 {choice.kind}")
        if choice.kind in ("equip", "field", "sell", "bench"):
            # A drag may replace another unit even when the source refills immediately.
            self._verified_details.clear()
            self._reviewed_slots.clear()
        self.actions.append(choice.label)
        self._snapshot("AlphaArk 已执行 · " + choice.label)
        return step

    def _finish_purchase(self, seat, label: str, *, review: bool = False) -> None:
        """Only a model end decision can initiate the normal ready sequence."""
        if seat.unknown_board:
            raise AlphaArkError("有身份未确认的棋盘格，请核对后就绪")
        if not seat.state["board"]:
            raise AlphaArkError("没有确认已上场的干员，已阻止空场就绪")
        if not self._layout_review_pending:
            self._layout_moved = False
            self._try_reposition(seat)
            if review and self._layout_moved:
                # The next normal OCR step observes the new squares and asks
                # the economy model again. A second end needs no new layout.
                self._layout_review_pending = True
                _safe_print(f"  [摆位复核] R{seat.state['round']} 已换位，按实落棋盘重新决策")
                self._snapshot("AlphaArk · 换位后重新决策")
                return
        self.actions.append(label)
        self.ended = True
        self._snapshot("AlphaArk · 等待就绪")

    def _purchase(self, choice, img, blocked):
        o, st, slot = self.owner, self.st, choice.slot
        card = st.shop_cards[slot]
        price = int(choice.raw.get("price", 0))
        purchase = _ShopPurchase(o, self.context, self.actor, self.frame, st, card, img, price, self.locked,
                                 None if card.kind == "operator" else list(o._last_detected_equip_occ))
        try:
            receipt = purchase.run()
        except _CardChangedBeforeTouch as exc:
            # 选卡前画面不一致不代表买不了。重读后仍无法核实同一张卡时暂停，
            # 禁止屏蔽模型首选后转而卖人。不同卡或已成功交易的卡独立计数。
            identity = (slot, card.kind, card.name, price)
            if identity in self._resolved:
                raise _UnconfirmedShopAction(f"{exc}，复核仍不一致，未改选其他动作") from exc
            self._resolved.add(identity)
            _safe_print(f"  [选卡复核] {exc}，重新读取商店")
            return Step()
        finally:
            o._shop_inspect_cache.pop(slot, None)
            o._shop_inspect_status.pop(slot, None)
        self._resolved.clear()
        if not receipt.confirmed:
            blocked.add(ACT_BUY_START + slot)
            if receipt.full:
                if st.in_promo_pick:
                    raise AlphaArkError("晋升界面提示满员，未自动卖人")
                return Step()
            if st.in_promo_pick or not price:
                raise AlphaArkError("免费领取后卡面和库存无法确认，不重复点击")
            return Step(pending=purchase)
        purchase.commit(receipt, self.brain)
        self._unreadable.clear()
        self.actions.append(choice.label)
        if st.in_promo_pick:
            o._alpha_offer_sale_round = None
            self._promo_store("_alpha_promo_unverified").clear()
            self._promo_store("_alpha_promo_reviewed").clear()
            self._last_offer = self._shop_sig(st)
        self._snapshot("AlphaArk 成交 · " + choice.label)
        return Step(bought_operator=purchase.operator, money=st.money-price if receipt.debit else None)

    def _vacate(self, cell, *, high_risk: bool = True, risk_reason: str = ""):
        o = self.owner
        o.occupied_board_cells.discard(cell)
        o.board_unit_records.pop(cell, None)
        meta = o.board_unit_meta.pop(cell, {})
        if hasattr(o, "_confirmed_full_equip_cells"):
            o._confirmed_full_equip_cells.discard(cell)
        board_uid_fn = getattr(self.brain, "board_uid", AlphaArkBrain.board_uid)
        self._full_equip_targets.discard(board_uid_fn(cell))
        o._mark_board_cell_operated(
            cell, "", op_kind="vacate", round_num=self.st.round_num,
            high_risk=high_risk, risk_reason=risk_reason,
        )
        return meta

    def _land(self, cell, p, face, *, high_risk: bool = True, risk_reason: str = ""):
        o = self.owner
        o.occupied_board_cells.add(cell)
        o.board_unit_records[cell] = p["name"]
        o._set_board_unit_meta(cell, p["name"], elite=p["elite"], facing=face,
                               equips=[x["name"] for x in p["items"]], equip_items=p["items"],
                               source="alphaark", uncertain=False, confidence=1.0)
        if p.get("is_stand_in"):
            o.board_unit_meta[cell].update(is_stand_in=True, canonical_name=p["canonical_name"])
        o._mark_board_cell_operated(
            cell, p["name"], op_kind="alphaark", round_num=self.st.round_num,
            high_risk=high_risk, risk_reason=risk_reason,
        )

    def _field(self, p, plan):
        slot, name = p["slot"], p["name"]
        o = self.owner
        if slot in o.live_bench_summon_slots:
            raise AlphaArkError("整备格已被召唤物占用")
        meta = o.live_bench_meta.get(slot, {})
        if meta.get("source") != "buy" and meta.get("inspect_status") != "confirmed":
            self._confirm(p)
        cell = tuple(plan["cell"])
        dep = self._deployment()
        placed, occ, spawn = dep.place(slot, name, cell, plan["dir"],
                                       remaining=self.st.remaining_deploy)
        if placed is None:
            raise AlphaArkError(f"「{name}」的落点未确认，不重复拖动")
        o._consume_deployed_operator(slot, name, spawn)
        if occ is not None:
            o._last_detected_bench_occ = list(occ)
        detail_verified = bool(getattr(dep, "last_place_detail_verified", False)) is True
        raw_reasons = getattr(dep, "last_place_risk_reasons", ())
        reasons = list(raw_reasons) if isinstance(raw_reasons, (list, tuple, set, frozenset)) else []
        raw_extras = getattr(dep, "last_place_extra_risk_cells", ())
        extras = raw_extras if isinstance(raw_extras, (list, tuple, set, frozenset)) else ()
        turn_risk_cells = getattr(o, "_turn_risk_cells", None)
        for extra_cell in extras:
            if isinstance(turn_risk_cells, set):
                turn_risk_cells.add(tuple(extra_cell))
        if isinstance(turn_risk_cells, set) and placed in turn_risk_cells:
            turn_risk_cells.discard(placed)
            if not detail_verified:
                reasons.append("tall_overlap_land")
        if placed != cell:
            reasons.append("actual_mismatch")
        reason_str = ",".join(dict.fromkeys(reasons))
        self._land(placed, p, plan["dir"], high_risk=bool(reasons), risk_reason=reason_str)
        self.brain.record("field", uid=p["uid"], dest=self.brain.board_uid(placed))
        self._unreadable.clear()
        if placed != cell:
            raise AlphaArkError(f"「{name}」实际落点 {placed} 与计划 {cell} 不同，已记录实落位置")

    def _removal_obstruction(self, img, now) -> str:
        """A missing receipt may just be a closed drawer after the sell overlay."""
        o, v = self.owner, self.owner.vision
        if (not isinstance(getattr(self.actor, "drag_view", None), OcrDragShop)
                or o._state_round_token(now) is None or not now.is_rest_phase
                or now.is_battle or now.is_ready or now.in_promo_pick):
            return "frame_none"
        with v.same_frame_ocr(self.context, img):
            if (v._has_free_pick_prices(img)
                    or v.has_facing_prompt(self.context, img, include_sell=True)
                    or v.read_equip_replace_cancel(self.context, img) is not None):
                return "frame_none"
            if v.has_detail_panel(img):
                return "detail_panel"
            if not now.shop_expanded and v.shop_toggle_expanded(self.context, img) is False:
                return "shop_closed"
        return "frame_none"

    def _review_recall_delta(self, piece, dest, diff, expected_board, expected_hand, img):
        """One flickering cell after a recall. Check it, the source and the actual new slot."""
        o, a = self.owner, self.actor
        src = tuple(piece["cell"])
        token = o._state_round_token(self.st)
        rem = self.st.remaining_deploy
        if (not self.local_review or token is None or rem is None
                or {"board", "bench"} & (set(self.locked) | o._override_locked_fields)
                or o._pending_board_merges or o.live_bench_summon_slots or o.summon_board_cells
                or not o.read_manual_control().get("click_inspect_uncertain", True)
                or o.board_unit_records.get(src) != piece["name"]
                or set(o.board_unit_records) != o.occupied_board_cells
                or self.brain.env.deploy_cap - rem != len(o.board_unit_records)
                or expected_board - {diff} != o.occupied_board_cells - {src, diff}
                or dest in dict(o.live_bench_slots)):
            return False
        old = o.board_unit_meta.get(diff, {})
        name = o.board_unit_records.get(diff)
        if name and (old.get("uncertain", True) or old.get("elite") is None):
            return False

        def same_count(frame):
            now = o.vision.read_state(self.context, frame, read_shop=True, controls_only=True, k=self.k)
            return (self.same_rest(now) and not now.in_promo_pick and now.shop_expanded
                    and o._state_round_token(now) == token and now.remaining_deploy == rem + 1
                    and not o.vision.has_detail_panel(frame))

        def inspect(frame, pos, label):
            self.check()
            o._check_auto_input("click_inspect_uncertain")
            return o.inspect_point_via_detail(
                self.context, self.controller, a, self._point(pos), expected_kind="operator",
                before_image=frame, shop_expanded=True, label=f"撤回局部复核{label}",
                avoid_cells=o.occupied_board_cells | expected_board,
            )

        def matches(rd, expected, elite, equips):
            return (self._trusted_title(rd, False) and rd.name == expected
                    and bool(rd.elite) == bool(elite) and sorted(rd.equips) == sorted(equips))

        if not same_count(img):
            return False
        rd = inspect(img, {"slot": dest}, f"整备#{dest}")
        if not matches(rd, piece["name"], piece["elite"], [e["name"] for e in piece["items"]]):
            return False
        for cell in (src, diff):
            rd = inspect(self.current(), {"cell": cell}, str(cell))
            if cell == diff and name:
                if not matches(rd, name, old["elite"], old.get("equips") or []):
                    return False
            elif rd is None or rd.panel_opened is not False or rd.name:
                return False
        final = self.current()
        if (not same_count(final) or self._hand(final) != expected_hand
                or set(self._deployment()._grid_frame(final).scores) - {diff} != expected_board - {diff}):
            return False
        self.check()
        _safe_print(f"  [撤回局部复核] 已核实「{piece['name']}」从{src}回到整备#{dest}，"
                    f"部署名额增加 1，另核实差异格{diff}，无需全盘查名")
        return True

    def _remove(self, p, *, sale):
        """Verify the exact source, send one drag, require two consistent postconditions."""
        o, a = self.owner, self.actor
        src = tuple(p["cell"]) if "cell" in p else None
        if src is not None and (src in o.summon_board_cells or not o.match_map_id and "map_id" not in self.locked):
            raise AlphaArkError("棋盘来源或地图未确认")
        if src is None and (not sale or p["slot"] in o.live_bench_summon_slots):
            raise AlphaArkError("不能从该整备格撤回或出售")
        self._confirm(p, sale=sale)
        before = self.current()
        # Removing a summoner can also remove its own reserve tokens.
        # Only directly identified tokens may disappear with their owner.
        linked = {slot for slot, meta in o.live_bench_summon_slots.items()
                  if p["name"] in (meta.get("owners") or ())}
        hand = self._hand(before)
        src_visually_untracked = False
        if src is not None:
            dep = self._deployment()
            before_scan = dep._grid_frame(before)
            occupied = set(before_scan.scores)
            if src not in occupied:
                in_patches = src in getattr(before_scan, "patches", ())
                if in_patches and o.read_manual_control().get("click_inspect_uncertain", True):
                    # 浅色干员在冰面等高亮地块上可能低于 scan_board 对比度阈值；
                    # _confirm 刚通过详情栏确认其身份，改为拖后余额/整备 + 可部署人数 + 详情空位三重核验。
                    src_visually_untracked = True
                    _safe_print(
                        f"  [低对比棋盘离场] 「{p['name']}」@{src} 详情已确认在场但视觉未检出，"
                        "启用余额/人口与离场空位详情核验"
                    )
                else:
                    raise AlphaArkError("棋盘原位在操作前发生变化")
            if sale:
                a.sell_board_unit(*src, shop_expanded=True, unit_name=p["name"])
            else:
                empty = sorted(set(range(10)) - hand - {s for s, _ in o.live_bench_slots})
                if not empty:
                    raise AlphaArkError("撤回前未确认有空余整备格")
                a.recall_from_board(*src, empty[-1], shop_expanded=True, unit_name=p["name"])
        else:
            if p["slot"] not in hand:
                raise AlphaArkError("出售前整备格已发生变化")
            a.sell_bench_unit(p["slot"], shop_expanded=True)
        ignore_bench = set(o.live_bench_summon_slots) - (set() if src is not None else {p["slot"]})
        allow_vanish: set[tuple[int, int]] = set()
        src_special_or_high = False
        if src is not None:
            allow_vanish.add(src)
            if src[1] > 0:
                src_above = (src[0], src[1] - 1)
                if (src_above not in o.board_unit_records
                        and src_above not in o.occupied_board_cells
                        and src_above not in o.summon_board_cells):
                    allow_vanish.add(src_above)
            map_tiles = getattr(getattr(getattr(self.brain, "env", None), "map_data", None), "tiles", None)
            src_tile = map_tiles.get(src) if isinstance(map_tiles, dict) else None
            src_special_or_high = bool(
                getattr(src_tile, "special_terrain", "")
                or getattr(src_tile, "special", "")
                or getattr(src_tile, "is_high", False)
            )
        previous = None
        dest = None
        last_img = None
        last_visible: set[tuple[int, int]] = set()
        need_below_verify = False
        below_verify_reason = "below_overlap"
        sale_triggered_promo = False
        last_fail_reason = "no_valid_frame"
        repaired_views: set[str] = set()
        recall_pair = None
        reviewed_recall = False
        self._last_current_promo = False
        # If only the second stable frame or a delayed deployment counter
        # is missing at the normal limit, allow at most two more read-only frames.
        checks = valid_frames = 0
        stale_count = None
        checked_neighbour = False
        while checks < 6 or (
            checks < 8 and valid_frames <= 1
            and (previous is not None or last_fail_reason.startswith("rem_deploy_mismatch"))
        ):
            checks += 1
            a._sleep(180)
            self._wait_blocker = "frame_none"
            img = (
                self.current(wait_expand=True, allow_promo=sale)
                if "current" not in self.__dict__
                else self.current()
            )
            if img is None:
                previous = None
                # Two identical, unblocked readings in the same turn. Repair
                # the view once, never repeat the transaction or accept it yet.
                blocker = self._wait_blocker
                if (checks <= 4 and blocker == last_fail_reason and blocker not in repaired_views
                        and blocker in ("shop_closed", "detail_panel")):
                    self.check()
                    repaired_views.add(blocker)
                    if blocker == "detail_panel":
                        a.dismiss_detail()
                        _safe_print("  [离场局部复核] 已关闭残留详情，重读离场结果")
                    else:
                        a.ensure_shop_open(False)
                        _safe_print("  [离场局部复核] 已重新展开商店，重读离场结果")
                last_fail_reason = blocker
                continue
            last_img = img
            if sale and getattr(self, "_last_current_promo", False):
                if previous == ("promo",):
                    sale_triggered_promo = True
                    break
                previous = ("promo",)
                last_fail_reason = "promo_wait_confirm"
                continue
            after = self._hand(img)
            pk_snap = None
            if o.info_source != "vision" and o._packet_in_rest_fresh() is True:
                _s = o._packet_fresh_snapshot(st_need_prep=True)
                if isinstance(_s, dict):
                    pk_snap = _s
            # 仅忽略已知召唤物的帧间闪现重现（after - hand），不放过非关联召唤物的异常消失（hand - after）
            after_eff = after - ((after - hand) & ignore_bench)
            below_overlap = False
            visible: set[tuple[int, int]] = set()
            if src is not None and pk_snap is not None:
                visible = {
                    (int(u["col"]), int(u["row"])) for u in (pk_snap.get("board") or [])
                    if isinstance(u, dict) and u.get("col") is not None and u.get("row") is not None
                }
                gone_cleanly = src not in visible
                if gone_cleanly:
                    pass
                else:
                    last_fail_reason = f"packet_src_still_present={src}"
                    previous = None
                    continue
            elif src is not None:
                visible = set(dep._grid_frame(img).scores)
                last_visible = visible
                if src_visually_untracked:
                    gone_cleanly = False
                    below_overlap = (
                        occupied - allow_vanish <= visible <= occupied
                        and o.read_manual_control().get("click_inspect_uncertain", True)
                    )
                    if below_overlap:
                        below_verify_reason = "low_contrast"
                else:
                    gone_cleanly = (occupied - allow_vanish <= visible <= occupied - {src})
                    below_occupied = (src[0], src[1] + 1) in occupied
                    # 当原格因下方邻格遮挡或特殊/高台地形（如射击台、沼泽等）仍留在 visible 时，
                    # 允许原格正上方已确认的空位(allow_vanish)随之熄灭，同时严禁任何无关格新增或消失，
                    # 后续仍须通过交易后置校验 + 剩余部署数+1 + 连续两帧稳定 + 详情空位复核。
                    below_overlap = (
                        not gone_cleanly
                        and src in visible
                        and occupied - allow_vanish <= visible <= occupied
                        and (below_occupied or src_special_or_high)
                        and o.read_manual_control().get("click_inspect_uncertain", True)
                    )
                    if below_overlap:
                        below_verify_reason = "below_overlap" if below_occupied else "special_terrain"
                if not (gone_cleanly or below_overlap):
                    extra_cells = sorted(visible - occupied)
                    missing_cells = sorted((occupied - allow_vanish) - visible)
                    if (not sale and not reviewed_recall and src not in visible and not src_visually_untracked
                            and len(extra_cells) + len(missing_cells) == 1
                            and hand < after and len(after - hand) == 1):
                        delta = (extra_cells or missing_cells)[0]
                        target = next(iter(after - hand))
                        key = (delta, frozenset(visible), frozenset(after))
                        if recall_pair == (checks - 1, key):
                            reviewed_recall = True
                            if self._review_recall_delta(p, target, delta, visible, after, img):
                                dest = target
                                break
                        recall_pair = (checks, key)
                    if extra_cells:
                        last_fail_reason = f"visible_extra={extra_cells}"
                    elif missing_cells:
                        last_fail_reason = f"visible_missing={missing_cells}"
                    elif src in visible:
                        last_fail_reason = "src_still_lit_unexplained"
                    else:
                        last_fail_reason = "board_scan_mismatch"
                    previous = None
                    continue
            added = after_eff - hand
            if not sale:
                ok = len(added) == 1 and hand - after_eff <= linked
                if ok:
                    dest = next(iter(added))
                else:
                    last_fail_reason = f"recall_bench_mismatch(added={sorted(added)},vanished={sorted(hand - after_eff)})"
            else:
                expected = hand if src is not None else hand - {p["slot"]}
                balance = int(pk_snap["gold"]) if (pk_snap is not None and isinstance(pk_snap.get("gold"), (int, float))) else o.vision.read_money(self.context, img, k=self.k)
                ok = (after_eff <= expected and expected - after_eff <= linked
                      and balance is not None and balance > self.st.money)
                # Ethan can immediately replace himself. Verify the credit and the
                # replacement separately. Never sell twice just because the slot is full.
                if p.get("canonical_name", p["name"]) == "伊桑" and balance is not None and balance > self.st.money:
                    ok |= expected <= after_eff and len(after_eff - expected) == 1
                if not ok:
                    last_fail_reason = f"sale_post_mismatch(money={self.st.money}->{balance},hand={sorted(hand)}->{sorted(after_eff)})"
            if ok and below_overlap and pk_snap is None:
                rem_st = o.read_live_state(self.context, img, read_shop=True, controls_only=True, k=self.k)
                rem_now = getattr(rem_st, "remaining_deploy", None)
                if rem_now is None or self.st.remaining_deploy is None or rem_now != self.st.remaining_deploy + 1:
                    ok = False
                    last_fail_reason = f"rem_deploy_mismatch({self.st.remaining_deploy}->{rem_now})"
                    # 满手牌时 HUD 偶尔保留旧人口直到详情页开合。仅当卖款与棋盘连续两帧一致，
                    # 核对一次挡住原格的相邻干员。仍须等人口 +1、两帧稳定，再核对原格为空。
                    neighbour = (src[0], src[1] + 1)
                    if (sale and not checked_neighbour and checks <= 5 and hand == after == set(range(10))
                            and self.st.hand_full and rem_now == self.st.remaining_deploy == 0
                            and neighbour in visible and neighbour in o.board_unit_records
                            and neighbour not in o.summon_board_cells
                            and not o.board_unit_meta.get(neighbour, {}).get("uncertain")
                            and rem_st.is_rest_phase and not rem_st.is_ready and not rem_st.is_battle
                            and not rem_st.in_promo_pick and rem_st.shop_expanded
                            and o._state_round_token(self.st) is not None
                            and o._state_round_token(rem_st) == o._state_round_token(self.st)):
                        key = (balance, frozenset(visible))
                        if stale_count == (checks - 1, key):
                            self.check()
                            o._check_auto_input("click_inspect_uncertain")
                            checked_neighbour = True
                            target = o.geo.board_cell_point(*neighbour, a.w, a.h, shop_expanded=True)
                            detail = o.inspect_point_via_detail(
                                self.context, self.controller, a, target, expected_kind="operator",
                                before_image=img, shop_expanded=True, label=f"离场相邻格核对{neighbour}",
                                avoid_cells=last_visible | o.occupied_board_cells,
                            )
                            if (detail is None or detail.kind != "operator" or detail.panel_opened is False
                                    or detail.name != o.board_unit_records[neighbour] or detail.confidence < 0.80):
                                raise AlphaArkError("离场相邻格身份不符，已停止核验，未重复出售")
                            self.check()
                            _safe_print(f"  [离场复核] 已确认相邻格{neighbour}「{detail.name}」，重读部署名额")
                        stale_count = (checks, key)
            obs_key = (after_eff, frozenset(visible) if src is not None else None, below_overlap, balance if sale else None)
            if ok and previous == obs_key:
                need_below_verify = below_overlap
                break
            if ok:
                valid_frames += 1
                last_fail_reason = "awaiting_second_stable_frame"
            previous = obs_key if ok else None
        else:
            _safe_print(f"  [离场核验未通过] 「{p['name']}」src={src} sale={sale} reason={last_fail_reason}")
            raise AlphaArkError(f"「{p['name']}」离场结果无法确认，请手动核对，未重放操作")
        if need_below_verify and src is not None:
            pt_src = o.geo.board_cell_point(*src, a.w, a.h, shop_expanded=True)
            rd_src = o.inspect_point_via_detail(
                self.context, self.controller, a, pt_src,
                expected_kind="operator", before_image=last_img,
                shop_expanded=True, label=f"离场空位核对{src}",
                avoid_cells=last_visible | o.occupied_board_cells,
            )
            if not (rd_src.panel_opened is False and not rd_src.name):
                raise AlphaArkError(f"「{p['name']}」离场结果无法确认，请手动核对，未重放操作")
            if src_visually_untracked:
                _safe_print(f"  [离场复核] 「{p['name']}」已离开 {src}（低对比棋盘格，已通过余额/人口与详情空位核验）")
            elif rd_src.kind == "terrain_platform" or below_verify_reason == "special_terrain":
                _safe_print(f"  [离场复核] 「{p['name']}」已离开 {src}（特殊地形/空地平台格仍亮，详情核对为空）")
            else:
                _safe_print(f"  [离场复核] 「{p['name']}」已离开 {src}（下方邻格角标延伸导致原格仍亮，详情核对为空）")
        rem_reasons: list[str] = []
        if src is not None and sale_triggered_promo:
            rem_reasons.append("sale_promo")
        rem_reason_str = ",".join(rem_reasons)
        if sale_triggered_promo:
            if src is not None:
                self._vacate(src, high_risk=bool(rem_reasons), risk_reason=rem_reason_str)
            else:
                o._consume_bench_slot(p["slot"])
            _safe_print(f"  [离场触发选卡] 卖出「{p['name']}」后弹出免费选卡页，已记账并交由模型选卡")
            o._rebuild_unit_equipped_items(p["name"])
            self.brain.record("sell", uid=p["uid"], dest=None)
            return
        if src is not None:
            self._vacate(src, high_risk=bool(rem_reasons), risk_reason=rem_reason_str)
        else:
            o._consume_bench_slot(p["slot"])
        for slot in (hand - after) & linked:
            o.live_bench_summon_slots.pop(slot, None)
            o._consume_bench_slot(slot)
        o._last_detected_bench_occ = sorted(after)
        if dest is not None:
            o.live_bench_summon_slots.pop(dest, None)
            o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != dest] + [(dest, p["name"])]
            o.live_bench_meta[dest] = dict(name=p["name"], elite=p["elite"], equips=[i["name"] for i in p["items"]],
                                           equip_items=p["items"], source="alphaark", uncertain=False, confidence=1.0)
            if p.get("is_stand_in"):
                o.live_bench_meta[dest].update(is_stand_in=True, canonical_name=p["canonical_name"])
        o._rebuild_unit_equipped_items(p["name"])
        self.brain.record("sell" if sale else "bench", uid=p["uid"], dest=100 + dest if dest is not None else None)
        self._unreadable.clear()

    def _unconfirmed_item(self, slot, name):
        self._forget_item_identity(slot)
        o = self.owner
        o._alpha_uncertain_items.add((o._state_round_token(self.st), slot, name))
        raise AlphaArkError(f"未能确认「{name}」是否消耗，不转移目标或重复使用")

    def _read_strategy_skill_receipt(self, before_st, before_bstate_snap) -> bool:
        """核验御守之力是否已确认生效；仅确信生效时返回 True，不确定一律返回 False。"""
        o = self.owner
        packet_mode = getattr(o, "info_source", "vision") != "vision"
        bridge = getattr(o, "_packet_bridge", None)
        has_round_cmd = self._packet_has_command_for_round(before_st)
        if packet_mode and bridge is not None:
            snap = _read_packet_state_snapshot(bridge)
            if snap is not None:
                if snap["strategy_skill_ready"] is False:
                    return True
                used = snap["strategy_command_used"]
                left = snap["strategy_command_left"]
                if used is not None and left is not None and used > 0 and left == 0:
                    return True
                if before_bstate_snap is not None:
                    b_money, b_bench, b_bag, b_left = before_bstate_snap
                    if b_money is not None and snap["money"] is not None and snap["money"] != b_money:
                        return True
                    if snap["bench_units"] != b_bench:
                        return True
                    if snap["equip_bag"] != b_bag:
                        return True
                    if b_left is not None and left is not None and left < b_left:
                        return True
            img_after = None
            if not has_round_cmd and callable(getattr(o, "capture", None)):
                self.check()
                try:
                    img_after = o.capture()
                except Exception:
                    img_after = None
            if img_after is None and self.controller is not None:
                try:
                    img_after = self.controller.post_screencap().wait().get()
                except Exception:
                    img_after = None
            if img_after is not None and getattr(img_after, "size", 0):
                # 抓包本回合未下发 command（走 OCR 兜底触发拖拽）时，复拍确认右上角图标转灰即可判为生效
                if (
                    not has_round_cmd
                    and hasattr(o.vision, "detect_active_strategy_ready")
                    and o.vision.detect_active_strategy_ready(img_after, ui_scale=self.k) is False
                ):
                    return True
                if hasattr(o, "read_live_state"):
                    try:
                        after_st = o.read_live_state(
                            self.context, img_after, read_shop=True, controls_only=True, k=self.k
                        )
                    except Exception:
                        after_st = None
                    if after_st is not None:
                        if getattr(after_st, "strategy_skill_ready", None) is False:
                            return True
                        if (
                            before_st.money is not None
                            and after_st.money is not None
                            and after_st.money != before_st.money
                        ):
                            return True
            return False
        img2 = None
        if callable(getattr(o, "capture", None)):
            self.check()
            try:
                img2 = o.capture()
            except Exception:
                img2 = None
        if img2 is None:
            try:
                img2 = self.frame()
            except Exception:
                img2 = None
        if img2 is None or not getattr(img2, "size", 0):
            return False
        if hasattr(o.vision, "detect_active_strategy_ready"):
            return o.vision.detect_active_strategy_ready(img2, ui_scale=self.k) is False
        return False

    def _use_strategy_skill(self, tgt: dict, st) -> bool:
        """执行御守之力定向拖拽，带回执校验及单回合最多 2 次重试冷却降级。"""
        o = self.owner
        round_token = o._state_round_token(st)
        seat_round = 15 if st.is_question_round else st.round_num
        self._sync_strategy_skill_round(round_token)
        self.check()
        packet_mode = getattr(o, "info_source", "vision") != "vision"
        bridge = getattr(o, "_packet_bridge", None)
        snap = _read_packet_state_snapshot(bridge) if (packet_mode and bridge is not None) else None
        before_bstate_snap = (
            (
                snap["money"],
                snap["bench_units"],
                snap["equip_bag"],
                snap["strategy_command_left"],
            )
            if snap is not None
            else None
        )
        if "cell" in tgt:
            col, row = int(tgt["cell"][0]), int(tgt["cell"][1])
            self.actor.drag_active_strategy_to_board_cell(
                col, row, shop_expanded=bool(st.shop_expanded), label="御守之力"
            )
        elif "slot" in tgt:
            self.actor.drag_active_strategy_to_bench_slot(
                int(tgt["slot"]), shop_expanded=bool(st.shop_expanded), label="御守之力"
            )
        else:
            raise AlphaArkError("主动技目标位置无效")
        confirmed = self._read_strategy_skill_receipt(st, before_bstate_snap)
        if not confirmed and hasattr(self.actor, "_sleep"):
            self.actor._sleep(180)
            confirmed = self._read_strategy_skill_receipt(st, before_bstate_snap)
        if confirmed:
            self._strategy_skill_spent_round = round_token
            if seat_round is not None:
                self.brain._strategy_skill_blocked_round = seat_round
            _safe_print(f"  [御守之力] 已确认对「{tgt['name']}」生效，本回合转入冷却")
            return True
        self._strategy_skill_attempts += 1
        if self._strategy_skill_attempts >= 2:
            self._strategy_skill_spent_round = round_token
            if seat_round is not None:
                self.brain._strategy_skill_blocked_round = seat_round
            _safe_print("  [御守之力] 连续 2 次未确认生效，本回合转入冷却并回退常规决策")
        else:
            _safe_print(f"  [御守之力] 第 {self._strategy_skill_attempts}/2 次未确认生效，待下次决策复核")
        return False

    def _equip(self, eq, tgt):
        o, slot, name = self.owner, eq["slot"], eq["name"]
        recruit = name in TARGET_ITEMS
        consumable = recruit or o.vision.consumed_on_equip(name, eq["elite"])
        pre_normal_board = [
            c for c, m in (getattr(o, "board_unit_meta", None) or {}).items()
            if isinstance(m, dict) and m.get("name") == tgt["name"] and not m.get("elite")
        ]
        pre_normal_bench = [
            s for s, m in (getattr(o, "live_bench_meta", None) or {}).items()
            if isinstance(m, dict) and m.get("name") == tgt["name"] and not m.get("elite")
        ]
        o._check_auto_input("auto_equip")
        self._confirm(eq, item=True)
        rd_tgt = self._confirm(tgt)
        tgt_cell = tuple(tgt["cell"]) if "cell" in tgt else None
        confirmed_full_cells = getattr(o, "_confirmed_full_equip_cells", None) or ()
        needs_space = not consumable or name in NEEDS_FREE_SLOT_ON_USE
        if needs_space and (
            tgt["uid"] in self._full_equip_targets
            or (tgt_cell is not None and tgt_cell in confirmed_full_cells)
        ):
            self._full_equip_targets.add(tgt["uid"])
            self._rejected_equips.add((slot, tgt["uid"]))
            max_eq = equip_capacity(tgt.get("canonical_name", tgt["name"]))
            eqs_now = list(getattr(rd_tgt, "equips", None) or ())
            _safe_print(
                f"  [穿装预拦] 查名确认「{tgt['name']}」已穿戴 {eqs_now or f'满{max_eq}件'}，"
                f"跳过拖动装备 #{slot}「{name}」并交由模型选下一候选"
            )
            return _EQUIP_REJECTED
        img = self.current()
        bag = self._bag(img)
        if slot not in bag:
            self._forget_item_identity(slot)
            raise AlphaArkError("穿装前装备槽已变动")
        cell = tuple(tgt["cell"]) if "cell" in tgt else None
        if cell is None and tgt["slot"] not in self._hand(img):
            raise AlphaArkError("穿装目标的整备格已改变")
        result = o._checked_equip_drag(
            self.context, self.controller, self.actor, slot, cell, sorted(bag),
            expanded=True, scale=self.k, locked=False, recruitment=recruit,
            bench_slot=tgt.get("slot"), allow_promo_after_drag=consumable,
            allow_occluded_slot=True,
        )
        if result is None:
            self._unconfirmed_item(slot, name)
        shifted_rd = None
        ghost_slot = False
        occluded_after = bool(getattr(o, "_last_equip_drag_occluded_after", False))
        if slot in result[1]:
            # 装备格仍在视觉占用列表中存在三种真实情况（或拖后被前方整备干员遮挡需点查核验）：
            # 1) 目标已满 2 件/不可装备被真正拒收（该格仍是原装备）；
            # 2) 原装备已成功消耗，相邻装备顺移补位到本槽（该格已是另一件装备）；
            # 3) 原装备已成功消耗，但下方整备干员/召唤物角标造成伪占用或遮挡（该格已无装备详情）。
            rd_after = None
            if (o.read_manual_control().get("click_inspect_uncertain", True)
                    and getattr(result[0], "ndim", 0) == 3):
                rd_after = o._inspect_equip_slot_via_detail(
                    self.context, self.controller, self.actor, slot,
                    before_image=result[0], shop_expanded=True,
                    label=f"穿装后核对装备#{slot}",
                    avoid_cells=set(o.occupied_board_cells) | set(o.board_unit_records),
                    occluded=occluded_after,
                )
            if ((occluded_after and rd_after is not None and rd_after.kind == "operator")
                    or (consumable and rd_after is None)):
                self._unconfirmed_item(slot, name)
            still_same = (
                rd_after is None
                or (rd_after.kind == "equipment" and rd_after.name == name and rd_after.confidence >= 0.80)
            )
            if still_same:
                self._rejected_equips.add((slot, tgt["uid"]))
                if getattr(o, "_last_equip_replace_dismissed", False):
                    self._full_equip_targets.add(tgt["uid"])
                    if cell is not None and hasattr(o, "_confirmed_full_equip_cells"):
                        confirmed_full = getattr(o, "_confirmed_full_equip_cells", None)
                        if confirmed_full is not None and hasattr(confirmed_full, "add"):
                            confirmed_full.add(cell)
                    _safe_print(
                        f"  [穿装拒收] 装备 #{slot}「{name}」拖向满装干员「{tgt['name']}」弹出替换确认，"
                        f"本回合跳过该目标需要空位的装备，交由模型选下一候选"
                    )
                else:
                    _safe_print(
                        f"  [穿装拒收] 装备 #{slot}「{name}」拖向「{tgt['name']}」后两帧仍在原槽"
                        f"（目标可能已满 2 件或不可装备），本回合屏蔽该配对并交由模型选下一候选"
                    )
                return _EQUIP_REJECTED
            if (rd_after.kind == "equipment" and rd_after.name
                    and rd_after.name in self.brain.gear
                    and rd_after.confidence >= 0.80 and rd_after.panel_opened is not False):
                shifted_rd = rd_after
                _safe_print(
                    f"  [穿装补位] 装备 #{slot} 原「{name}」已消耗，顺移新装备为「{rd_after.name}」"
                )
            elif rd_after.panel_opened is False or not rd_after.name:
                ghost_slot = True
                _safe_print(
                    f"  [穿装伪占确认] 装备 #{slot} 原「{name}」已消耗（格位无装备详情，疑似下方角标伪占或遮挡清空）"
                )
            else:
                self._unconfirmed_item(slot, name)
        self._rejected_equips = {pair for pair in self._rejected_equips if pair[0] != slot}
        if shifted_rd is not None:
            occluded_now = {
                int(r.slot)
                for r in getattr(o, "_last_equip_readings", ())
                if getattr(r, "occluded", False)
            }
            other_slots = (
                set(o._inspected_equip_cache)
                | set(getattr(o, "_confirmed_occluded_equip_slots", ()))
            ) - {slot}
            for os_i in other_slots:
                o._inspected_equip_cache.pop(os_i, None)
                o._equip_inspect_status.pop(os_i, None)
                if hasattr(o, "_confirmed_occluded_equip_slots"):
                    o._confirmed_occluded_equip_slots.discard(os_i)
                if os_i in occluded_now and hasattr(o, "_occluded_equip_probe_slots"):
                    o._occluded_equip_probe_slots.add(os_i)
            o._inspected_equip_cache[slot] = shifted_rd
            o._equip_inspect_status[slot] = "confirmed"
            if hasattr(o, "_occluded_equip_probe_slots"):
                o._occluded_equip_probe_slots.discard(slot)
            if occluded_after and hasattr(o, "_confirmed_occluded_equip_slots"):
                o._confirmed_occluded_equip_slots.add(slot)
                o._last_detected_equip_occ = [s for s in result[1] if s != slot]
            else:
                o._last_detected_equip_occ = list(result[1])
        else:
            o._consume_equipped_slot(slot)
            o._last_detected_equip_occ = [s for s in result[1] if s != slot] if (ghost_slot or occluded_after) else list(result[1])
        if consumable:
            if cell is not None and (recruit or name in _BOARD_IDENTITY_CONSUMABLES):
                o._mark_board_cell_operated(
                    cell, tgt["name"], op_kind="consumable_target",
                    round_num=self.st.round_num, high_risk=True,
                    risk_reason=f"consumable:{name}",
                )
            o._invalidate_after_recruitment_use(name)
            verified_board_cells = self._sync_consumable_elite_upgrade(
                name, eq, tgt, result[0], pre_normal_board, pre_normal_bench,
            )
            if verified_board_cells:
                pending_v = getattr(o, "_pending_board_verify", None)
                if isinstance(pending_v, dict):
                    for vc in verified_board_cells:
                        vinfo = pending_v.get(vc)
                        if isinstance(vinfo, dict) and str(vinfo.get("risk_reason") or "").startswith("consumable:"):
                            pending_v.pop(vc, None)
        else:
            if cell is not None:
                o._record_cell_equipped(cell, tgt["name"], name, elite=eq["elite"])
            else:
                meta = o.live_bench_meta.setdefault(tgt["slot"], {"name": tgt["name"]})
                items = [*tgt["items"], dict(name=name, elite=eq["elite"])]
                meta.update(equips=[x["name"] for x in items], equip_items=items)
        self.brain.record("equip")
        self._unreadable.clear()
        if ghost_slot:
            self._unreadable.add(("unknown_bag", slot))
        return name if recruit else None

    def _sync_consumable_elite_upgrade(
        self,
        item_name: str,
        eq: dict,
        tgt: dict,
        after_img,
        pre_normal_board: list[tuple[int, int]],
        pre_normal_bench: list[int],
    ) -> set[tuple[int, int]]:
        """精锐博士投影或拟态物质(持有>=2名初始副本触发三合一)消耗后，按实机详情等级同步精锐状态与消失整备槽。"""
        o = self.owner
        op_name = tgt.get("name")
        if not op_name:
            return set()
        is_instant_promo = (item_name == "博士投影" and bool(eq.get("elite")))
        is_mimic_merge = (
            item_name == "拟态物质"
            and not bool(tgt.get("elite"))
            and (len(pre_normal_board) + len(pre_normal_bench)) >= 2
        )
        verified_board_cells: set[tuple[int, int]] = set()
        if not (is_instant_promo or is_mimic_merge):
            return verified_board_cells
        try:
            if is_mimic_merge and getattr(after_img, "ndim", 0) == 3:
                after_hand = self._hand(after_img)
                for bslot in pre_normal_bench:
                    if bslot not in after_hand:
                        if hasattr(o, "_consume_bench_slot"):
                            o._consume_bench_slot(bslot)
                        else:
                            o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != bslot]
                            o.live_bench_meta.pop(bslot, None)
            probe_pieces: list[tuple[str, object, dict]] = []
            if is_instant_promo:
                if "cell" in tgt:
                    probe_pieces.append(("board", tuple(tgt["cell"]), tgt))
                elif "slot" in tgt:
                    probe_pieces.append(("bench", int(tgt["slot"]), tgt))
            else:
                for c in pre_normal_board:
                    probe_pieces.append(("board", c, {"name": op_name, "cell": c}))
                cur_bench = set(o.live_bench_meta)
                for s in pre_normal_bench:
                    if s in cur_bench:
                        probe_pieces.append(("bench", s, {"name": op_name, "slot": s}))
            for loc_kind, loc_key, p_ref in probe_pieces:
                rd_now = self._read(p_ref, item=False)
                if (rd_now is not None and rd_now.kind == "operator" and rd_now.name == op_name
                        and rd_now.confidence >= 0.80 and rd_now.panel_opened is not False
                        and rd_now.elite is not None):
                    if loc_kind == "board":
                        verified_board_cells.add(tuple(loc_key))
                        meta = o.board_unit_meta.get(loc_key)
                        if isinstance(meta, dict):
                            meta["elite"] = bool(rd_now.elite == 1)
                    else:
                        meta = o.live_bench_meta.get(loc_key)
                        if isinstance(meta, dict):
                            meta["elite"] = bool(rd_now.elite == 1)
                    if rd_now.elite == 1:
                        lv_s = f"LV{rd_now.level}" if getattr(rd_now, "level", None) is not None else "精锐"
                        _safe_print(
                            f"  [神器合精锐同步] {item_name} 后实机确认 {loc_kind}={loc_key}「{op_name}」已晋升精锐({lv_s})"
                        )
        except (AutoInputStopped, InputChannelError):
            raise
        except Exception:
            pass
        return verified_board_cells

    def _out_of_reposition_time(self) -> bool:
        # Reuse the original personal rest deadline. Layout scoring and the
        # previous verified drag may themselves have used up the spare time.
        prep = self.coop_prep
        if prep is None or not prep.known_start:
            return False
        budget = prep.status(time.monotonic(), is_alphaark=True)
        if not budget["skip_reposition"]:
            return False
        self.reposition_cut_short = True
        _safe_print(
            f"  [联机整备结束] R{prep.round_num} 倒计时已到，"
            "保留已确认的站位，不再开始下一次换位"
        )
        return True

    def _reposition(self, seat, *, direct_only=None):
        """Follow the original layout. A vacant legal buffer can break a cycle or turn a unit."""
        if self._out_of_reposition_time():
            return
        if isinstance(seat, Seat):
            seat.layout_control.turn_started = self.turn_started_mono
        layout = self.brain.layout(seat)
        rerank_note = format_layout_rerank_note(layout)
        if rerank_note:
            _safe_print(f"  {rerank_note}")
        if "kept_current" in layout or "current_score" in layout:
            cur_s = layout.get("current_score")
            pick_s = layout.get("picked_raw_score")
            cur_txt = f"{float(cur_s):.3f}" if isinstance(cur_s, (int, float)) else "-"
            pick_txt = f"{float(pick_s):.3f}" if isinstance(pick_s, (int, float)) else "-"
            if layout.get("kept_current"):
                _safe_print(
                    f"  [AlphaArk 摆位] {layout['source']} 候选评分 {layout['scored']} 组"
                    f" | 保持当前站位 (current={cur_txt}, picked={pick_txt})"
                )
            else:
                _safe_print(
                    f"  [AlphaArk 摆位] {layout['source']} 候选评分 {layout['scored']} 组"
                    f" | 净提升换位 mv={layout.get('moves', 0)} tn={layout.get('turns', 0)} cy={layout.get('cycles', 0)}"
                    f" (current={cur_txt}, picked={pick_txt})"
                )
        else:
            _safe_print(f"  [AlphaArk 摆位] {layout['source']} 候选评分 {layout['scored']} 组")
        targets = {x["uid"]: (tuple(x["cell"]), x["dir"]) for x in layout["plan"]}
        pos = {uid: tuple(seat.identity(uid)["cell"]) for uid in targets}
        pending = {uid for uid, (cell, face) in targets.items()
                   if pos[uid] != cell or seat.identity(uid)["dir"] != face}
        if direct_only is not None:
            # Use only model destinations that were already vacant. Never use a
            # swap, a buffer, an in-place turn or an unverified cell as a shortcut.
            occupied = (set(pos.values()) | self.owner.occupied_board_cells
                        | set(self.owner.board_unit_records) | set(self.owner.summon_board_cells))
            pending = {uid for uid in pending & direct_only if targets[uid][0] not in occupied}
            _safe_print(f"  [局部摆位] 模型方案中有 {len(pending)} 个可独立执行的空位目标")
        if not pending:
            return
        # 第一手也可能因遮挡被拦截，在触控前就保存本次模型计划。
        self._snapshot("AlphaArk · 换位计划")
        dep, o = self._deployment(), self.owner
        legal = {(c, r) for c, r, _ in seat.state["tiles"]}
        cur_dirs = {uid: str(seat.identity(uid)["dir"]) for uid in targets}
        brain_env = getattr(self.brain, "env", None)
        has_map = getattr(brain_env, "map_data", None) is not None and getattr(brain_env, "catalog", None) is not None

        def _can_stand(u, cell):
            if not has_map:
                return cell == targets[u][0]
            unit = seat.identity(u)
            return bool(o._operator_tile_allowed(self.brain, unit.get("canonical_name", unit["name"]), cell))

        buffered = set()
        while pending:
            self.check()
            if self._out_of_reposition_time():
                break
            occupied_extra = set(o.occupied_board_cells) | set(o.summon_board_cells)
            visual_blocks = dep.visual_blocks()
            if direct_only is not None:
                occupied_extra.update(o.board_unit_records)
                occupied_extra.update(visual_blocks)
                pending = {uid for uid in pending if targets[uid][0] not in occupied_extra}
                if not pending:
                    _safe_print("  [局部摆位] 模型剩余落点仍有遮挡，保留原位")
                    break
            step = select_next_board_reposition_move(
                pos,
                targets,
                pending,
                buffered,
                occupied_extra,
                legal,
                _can_stand,
                cur_dirs=cur_dirs,
                visual_blocks=visual_blocks,
                allow_in_place_turn=False,
            )
            if step is None:
                missing = "、".join(seat.identity(u)["name"] for u in sorted(pending))
                note = f"「{missing}」缺少换位空格，保留原位和朝向"
                self._placement_notes.append(note)
                _safe_print(f"  [AlphaArk] {note}")
                break
            uid, dest, direction = step.unit_key, step.dest_cell, step.dest_dir
            if direct_only is not None and (
                    uid not in pending or uid not in direct_only or not step.is_final or step.is_buffer
                    or dest != targets[uid][0] or dest in occupied_extra or dest in pos.values()):
                break
            if step.is_final:
                pending.discard(uid)
                buffered.discard(uid)
            elif step.is_buffer:
                buffered.add(uid)
            p, source = seat.identity(uid), pos[uid]
            if o.board_unit_records.get(source) != p["name"]:
                raise AlphaArkError("换位前原格与计划不一致")
            landed, _, _ = dep.place(None, p["name"], dest, direction, source=source)
            if landed is None:
                if dep.move_blocked:
                    raise AlphaArkError(f"「{p['name']}」{source} → {dest} 换位前检查未通过，未拖动。{dep.move_blocked}")
                raise AlphaArkError(f"换位后未确认「{p['name']}」{source} → {dest} 落点，未重试")
            if direct_only is not None and landed != dest:
                raise AlphaArkError("局部摆位实落格与目标不同，保留原记忆等待核对")
            confirmed_full = getattr(o, "_confirmed_full_equip_cells", None)
            board_uid_fn = getattr(self.brain, "board_uid", AlphaArkBrain.board_uid)
            src_uid = board_uid_fn(source)
            was_full = (
                (confirmed_full is not None and source in confirmed_full)
                or (src_uid in self._full_equip_targets)
            )
            detail_verified = bool(getattr(dep, "last_place_detail_verified", False)) is True
            raw_reasons = getattr(dep, "last_place_risk_reasons", ())
            reasons = list(raw_reasons) if isinstance(raw_reasons, (list, tuple, set, frozenset)) else []
            raw_extras = getattr(dep, "last_place_extra_risk_cells", ())
            extras = raw_extras if isinstance(raw_extras, (list, tuple, set, frozenset)) else ()
            turn_risk_cells = getattr(o, "_turn_risk_cells", None)
            pending_verify = getattr(o, "_pending_board_verify", None) or {}
            src_info = pending_verify.get(source)
            if isinstance(src_info, dict) and bool(src_info.get("high_risk")) and not detail_verified:
                src_rs = str(src_info.get("risk_reason") or "").strip()
                reasons.extend(x.strip() for x in src_rs.split(",") if x.strip())
                if not src_rs:
                    reasons.append("migrated_risk")
            if isinstance(turn_risk_cells, set) and landed in turn_risk_cells:
                turn_risk_cells.discard(landed)
                if not detail_verified:
                    reasons.append("tall_overlap_land")
            for extra_cell in extras:
                if isinstance(turn_risk_cells, set):
                    turn_risk_cells.add(tuple(extra_cell))
            if landed != dest:
                reasons.append("actual_mismatch")
            land_reason_str = ",".join(dict.fromkeys(reasons))
            # 源格已通过 place() 清空/详情确认空位，且未核风险已单向迁移至新格 landed，旧格/中转格绝不留红
            self._vacate(source, high_risk=False, risk_reason="")
            self._land(landed, p, direction, high_risk=bool(reasons), risk_reason=land_reason_str)
            self._layout_moved = True
            record_move = getattr(self.brain, "record_reposition", None)
            if callable(record_move):
                record_move(source, landed, rejected_equips=self._rejected_equips)
            if was_full:
                if confirmed_full is not None and hasattr(confirmed_full, "add"):
                    confirmed_full.add(landed)
                self._full_equip_targets.discard(src_uid)
                self._full_equip_targets.add(board_uid_fn(landed))
            pos[uid] = landed
            cur_dirs[uid] = direction
            # 一次规划可能需要多次换位，包括中转格。每次实落后立刻保存，
            # 后续某一步停止时，工作台仍能呈现已核实的站位。
            self._snapshot(f"AlphaArk · 换位确认「{p['name']}」{source} → {landed} {direction}")
            if landed != dest:
                raise AlphaArkError("换位实落格与目标不同，请核对")
            self.actions.append(f"换位「{p['name']}」{source} → {dest} {direction}")
