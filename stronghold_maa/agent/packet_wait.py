"""抓包动作的迟到回执。这里只消费本人服务器事件，不触控、不按 OCR 改写账本。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .packet_layout import late_layout_matches

if TYPE_CHECKING:
    from .packet_capture import PacketEvent
    from .packet_fast import PacketMatchState
    from .packet_receipts import PendingReceipt


def _inventory(event, state) -> bool:
    p = event.payload
    sync = event.kind == "round_sync" and p.get("source_msg") == 306
    action = (event.kind == "action_ack" and p.get("source_msg") == 354
              and p.get("replace_shop") is True and p.get("incremental") is False
              and type(p.get("ack_seq")) is int and p["ack_seq"] > 0)
    return ((sync or action) and p.get("inventory_observed") is True and p.get("roster_known") is True
            and p.get("is_rest_phase") is True and p.get("round_num") == state.round_num
            and type(p.get("money")) is int and p["money"] == state.money
            and type(p.get("level")) is int and p["level"] == state.level
            and all(isinstance(p.get(k), list) for k in ("bench", "units", "equip_bag", "shop_cards")))


def complete_shelf(payload: dict, state) -> bool:
    """核对原始卡位，避免字典归一化把重复、缺失和未识别的槽位掩盖掉。"""
    capacity = payload.get("shop_capacity")
    cards = payload["shop_cards"]
    free = payload.get("free_refreshes", 0)
    if (type(capacity) is not int or capacity not in (4, 5, 6) or capacity != state.shop_capacity
            or len(cards) != capacity or payload.get("shop_expanded") is False
            or type(free) is not int or free < 0 or free != state.free_refreshes
            or type(payload.get("frozen")) is not bool or payload["frozen"] != state.frozen):
        return False
    slots = set(range(6 - capacity, 6))
    for card in cards:
        if (not isinstance(card, dict) or type(card.get("slot")) is not int
                or card["slot"] not in slots or card.get("uncertain") or card.get("bought")
                or not card.get("name") or type(card.get("price")) is not int or card["price"] < 0):
            return False
        slots.remove(card["slot"])
    return True


def complete_shop_inventory(event: PacketEvent | None, state: PacketMatchState) -> bool:
    """Require a current, unambiguous personal inventory before a disputed shop input."""
    if event is None or event.seq != state.last_seq or not full_snapshot(event) or not _inventory(event, state):
        return False
    p = event.payload
    if (not state.my_seat or not (p.get("seat") == p.get("my_seat") == state.my_seat)
            or p.get("view_seat") not in (None, state.my_seat) or p.get("mode_id") != state.mode_id
            or p.get("ok") is False or p.get("success") is False or not complete_shelf(p, state)
            or any(p.get(k) for k in ("is_battle", "is_ready", "is_decision_phase", "is_spectating",
                                      "in_promo_pick", "unknown_ids", "error", "restored_from_cache"))
            or state.overflow_bench or state.summon_board_cells):
        return False
    return _identified_inventory(event, state)


def _identified_inventory(event, state, *, allow_summons=False) -> bool:
    from .packet_receipts import PendingReceipt, _owner_summon

    p = event.payload
    for group, rows, ids in (("units", state.board_units, state.board_entity_ids),
                             ("bench", state.bench_units, state.bench_entity_ids),
                             ("equip_bag", state.equip_bag, state.equip_entity_ids)):
        summons = state.summon_board_cells if group == "units" and allow_summons else {}
        if (len(p[group]) != len(rows) + len(summons) or ids.keys() != rows.keys()
                or any(not isinstance(raw, dict) or raw.get("uncertain") for raw in p[group])):
            return False
        for k, row in rows.items():
            if row.get("uncertain"):
                return False
            if allow_summons and group == "bench" and row.get("is_summon"):
                continue
            if PendingReceipt.inventory_id(event, group, k, row) != ids[k]:
                return False
        if allow_summons and group != "equip_bag":
            # A reserve wolf can reference the same UID as its deployed operator.
            # It must occupy its own reported position, never mask a duplicate.
            tokens = dict(summons) if group == "units" else {
                k: row["name"] for k, row in rows.items() if row.get("is_summon")}
            for raw in p[group]:
                if not raw.get("is_summon"):
                    continue
                pos = (raw.get("col"), raw.get("row")) if group == "units" else raw.get("slot")
                uid = raw.get("entity_id")
                owner = next((state.board_units[c]["name"] for c, i in state.board_entity_ids.items()
                              if i == uid), "")
                if (not all(type(v) is int for v in (pos if group == "units" else (pos,)))
                        or type(uid) is not int or uid <= 0 or not _owner_summon(raw, uid, owner)
                        or tokens.pop(pos, None) != raw.get("name")):
                    return False
            if tokens:
                return False
    return True


def full_snapshot(event: PacketEvent) -> bool:
    """Only a replacement inventory can supersede an earlier inventory in the same poll."""
    p = event.payload or {}
    return (p.get("source_msg") in (306, 354) and p.get("inventory_observed") is True
            and not p.get("incremental"))


def original_effect(r: PendingReceipt, event: PacketEvent, state: PacketMatchState, vision=None) -> bool:
    """Use the same evidence for both a prompt reply and a late one."""
    if r.kind == "refresh":
        return _refresh_settled(r, event, state)
    if r.kind == "equip":
        return equip_arrived(r, state, vision)
    return True


def equip_arrived(r: PendingReceipt, state: PacketMatchState, vision=None) -> bool:
    """An empty bag slot alone cannot distinguish who received a wearable."""
    if r.kind != "equip":
        return True
    item = r.bag.get(r.slot) or {}
    name = item.get("name")
    if not name:
        return False
    # Instant-use items are validated by their own inventory and promotion rules.
    from recruitment import TARGET_ITEMS

    consume = getattr(vision, "consumed_on_equip", None)
    elite = bool(item.get("elite"))
    if name in TARGET_ITEMS or (callable(consume) and consume(name, elite) is True):
        return True
    pos = r.recipient
    if isinstance(pos, tuple):
        units, current = r.board, state.board_units
        ids, now_ids = r.board_entity_ids, state.board_entity_ids
    elif type(pos) is int:
        units, current = r.bench, state.bench_units
        ids, now_ids = r.bench_entity_ids, state.bench_entity_ids
    else:
        return False
    before, after = units.get(pos) or {}, current.get(pos) or {}
    if (not before.get("name") or before["name"] != after.get("name")
            or before.get("elite") != after.get("elite") or before.get("is_summon") or after.get("is_summon")
            or (pos in ids and ids[pos] != now_ids.get(pos))):
        return False

    def count(row):
        return sum(entry.get("name") == name and bool(entry.get("elite")) == elite
                   for entry in row.get("equip_items") or ())

    return count(after) == count(before) + 1


def _uncharged_roll(r, event, state) -> bool:
    """Native 306 may omit the free counter and quote even when a whole roll costs no gold."""
    p = event.payload
    reviewed_ack = r.reviewed_free_roll and event.kind == "action_ack" and p.get("action") == "refresh"
    if ((event.kind != "round_sync" and not reviewed_ack) or not _inventory(event, state) or not full_snapshot(event)
            or not state.is_rest_phase or state.in_promo_pick or p.get("action") not in (None, "", "refresh")
            or event.seq <= r.refresh_seq or event.seq != state.last_seq or r.seat is None
            or p.get("seat") != r.seat or p.get("my_seat") != r.seat
            or p.get("view_seat") not in (None, r.seat) or not r.mode_id or p.get("mode_id") != r.mode_id
            or not state.roster_known or not r.refresh_origin_matches(state)
            or p.get("is_rest_phase") is not True or p.get("frozen") is not False or r.frozen is True
            or any(p.get(key) for key in ("restored_from_cache", "is_spectating", "is_decision_phase",
                                          "is_battle", "is_ready", "in_promo_pick", "incremental"))
            or r.refresh_cost not in (None, 0) or "free_refreshes" in p or "refresh_cost" in p
            or state.free_refreshes != 0 or not r.shop or r.rejected):
        return False
    # A corrected label, the return of a sold slot or a mere permutation is not a reroll.
    before = {i: c.get("name") for i, c in r.shop.items() if not c.get("bought")}
    names = set(before.values())
    return (bool(before) and all(names)
            and any(i in before and before[i] != c["name"] for i, c in state.shop_cards.items())
            and sum(c["name"] not in names for c in state.shop_cards.values()) >= 2)


def _refresh_settled(r, event, state) -> bool:
    """消费和货架同时核对。净扣款为零且协议省略次数时，只认本人的完整换店快照。"""
    p = event.payload
    # Some in-flight 306 messages carry the changed shelf and balance only.
    # After a timeout observe() always requires a complete personal inventory.
    if (not isinstance(p.get("shop_cards"), list) or not p["shop_cards"] or type(p.get("money")) is not int
            or (_inventory(event, state) and not complete_shelf(p, state))
            or p.get("unknown_ids") or p.get("error") or p.get("success") is False or p.get("ok") is False
            or len(state.shop_cards) < len(r.shop) or state.in_promo_pick or r.promo or state.level != r.level
            or not any(r.shop.get(i, {}).get("name") != c.get("name") for i, c in state.shop_cards.items())
            or r.board != state.board_units or r.bench != state.bench_units or r.bag != state.equip_bag
            or type(r.money) is not int or type(r.free) is not int or r.free < 0):
        return False
    if r.free:
        return state.money == r.money and state.free_refreshes == r.free - 1
    if state.money == r.money:
        return _uncharged_roll(r, event, state)
    # Native inventory events can omit the standard one-gold refresh quote.
    cost = 1 if r.refresh_cost is None else r.refresh_cost
    return (type(cost) is int and 0 < cost <= r.money and state.money == r.money - cost
            and state.free_refreshes == 0)


def _known_cards(p, state) -> bool:
    """Purchased slots may be absent. Check every reported slot before re-planning."""
    cards = p["shop_cards"]
    if not cards or len(cards) != len(state.shop_cards):
        return False
    available = set(range(6 - state.shop_capacity, 6))
    for c in cards:
        if (not isinstance(c, dict) or type(c.get("slot")) is not int or c["slot"] not in available
                or not c.get("name") or c.get("uncertain") or c.get("bought")
                or type(c.get("price")) is not int or c["price"] < 0
                or state.shop_cards.get(c["slot"], {}).get("name") != c["name"]):
            return False
        available.remove(c["slot"])
    return True


def _superseded_shop_request(r, event, state) -> bool:
    """A new personal ledger can invalidate an old request without proving its success."""
    p = event.payload
    if (r is None or r.kind not in ("buy", "refresh", "upgrade", "freeze") or r.promo
            or not r.mode_id or p.get("mode_id") != r.mode_id or state.in_promo_pick
            or p.get("in_promo_pick") is not False or state.is_question_round
            # 306 carries the inventory but omits the client drawer position.
            or p.get("shop_expanded") is False or p.get("frozen") is not state.frozen
            or type(state.frozen) is not bool or not (0 <= state.money and 1 <= state.level <= 6)
            or event.seq != state.last_seq or p.get("shop_capacity") != state.shop_capacity
            or state.shop_capacity not in (4, 5, 6) or state.overflow_bench or state.summon_board_cells):
        return False
    # Purchased cards may be absent. Validate every remaining slot and every entity,
    # including the raw list lengths so normalization cannot hide duplicates.
    if not _identified_inventory(event, state) or not _known_cards(p, state):
        return False
    if r.kind == "buy":
        old = r.shop.get(r.slot, {})
        price = old.get("price")
        return (type(price) is int and price > 0 and bool(old.get("name"))
                and (state.money < price or state.shop_cards.get(r.slot, {}).get("name") != old["name"]))
    if r.kind == "refresh":
        # An unchanged or partial shelf cannot authorize a second debit.
        old = {c.get("name") for c in r.shop.values() if not c.get("bought")}
        return (complete_shelf(p, state) and bool(old) and r.refresh_origin_matches(state)
                and sum(c["name"] not in old for c in state.shop_cards.values()) >= 2)
    if r.kind == "upgrade":
        return type(r.level) is int and state.level > r.level
    return state.frozen is True and r.frozen is False


def _same_operators(old, current) -> bool:
    """Allow only a move, a turn or a bench swap of already identified operators."""
    def identities(source):
        rows = {}
        for group in ("units", "bench"):
            for row in source[group]:
                key = row["entity_id"], bool(row.get("is_summon"))
                if key in rows:
                    return None
                rows[key] = {k: v for k, v in row.items()
                             if k not in ("slot", "col", "row", "facing", "occupied")}
        return rows

    before = identities(old)
    return before is not None and before == identities(current)


def preserves_inventory(inventory, event, state, *, identified=False) -> bool:
    """A matching status or layout can preserve prior evidence, never establish a transaction."""
    p = event.payload or {}
    if (inventory is None or event.seq <= inventory.seq or event.seq != state.last_seq
            or p.get("incremental") or p.get("is_rest_phase") is False
            or p.get("ok") is False or p.get("success") is False or not state.is_rest_phase
            or any(p.get(k) for k in ("error", "unknown_ids", "restored_from_cache", "duplicate_ack",
                                      "is_spectating", "is_battle", "is_ready", "is_decision_phase", "is_question_round"))
            or any(k in p for k in ("money", "shop_cards", "free_refreshes", "frozen"))
            or not state.my_seat or p.get("view_seat") not in (None, state.my_seat)
            or p.get("round_num", state.round_num) != state.round_num
            or p.get("mode_id", state.mode_id) != state.mode_id or not _inventory(inventory, state)):
        return False
    old = inventory.payload
    if (p.get("my_seat") != state.my_seat or p.get("seat", state.my_seat) != state.my_seat
            or old.get("my_seat") != state.my_seat or old.get("seat") != state.my_seat
            or any(k in p and p[k] != old.get(k) for k in ("level", "shop_capacity"))):
        return False
    if p.get("source_msg") == 310:
        return not any(k in p for k in ("units", "bench", "equip_bag", "overflow_bench", "summons"))
    return (event.kind == "action_ack" and p.get("source_msg") == 328 and p.get("action") == "layout"
            and p.get("seat") == state.my_seat and p.get("is_rest_phase") is True
            and p.get("layout_observed") is True and p.get("roster_known") is True
            and p.get("incremental") is False
            and all(p.get(k, []) == old.get(k, []) for k in ("summons", "overflow_bench"))
            and p.get("equip_bag") == old["equip_bag"]
            and all(isinstance(p.get(k), list) for k in ("units", "bench"))
            and (all(p[k] == old[k] for k in ("units", "bench"))
                 or identified and _identified_inventory(event, state, allow_summons=True)
                 and _same_operators(old, p)))


@dataclass
class InventoryTrail:
    """Preserve a real 306/354 across verified moves. Never treat 327 as evidence."""
    snapshot: PacketEvent | None = None
    positions: PacketEvent | None = None
    freeze: PacketEvent | None = None
    through: int = 0
    preview: bool = False

    @property
    def validated_through(self) -> int:
        return 0 if self.preview else self.through

    def observe(self, event, state, prior_seq, *, skipped_preview=False) -> bool:
        p = event.payload or {}
        if full_snapshot(event):
            self.snapshot = event
            self.freeze = None
            self.positions = (event if _inventory(event, state)
                              and _identified_inventory(event, state, allow_summons=True) else None)
            self.through, self.preview = event.seq, False
            return False
        if self.snapshot is None or self.through != prior_seq or event.seq <= prior_seq:
            return False
        if skipped_preview and event.kind in ("board_sync", "bench_sync", "equip_sync"):
            # One move emits three local projections. Do not release the pending
            # receipt until a subsequent personal server layout covers all three.
            self.through, self.preview = event.seq, True
            return False
        if p.get("source_msg") == 319:
            # A lock toggle republishes exactly the same shelf. A different
            # shelf, an unowned report or a transaction breaks continuity.
            old = self.snapshot.payload
            if (event.kind != "shop_sync" or event.seq != state.last_seq
                    or set(p) - {"source_msg", "my_seat", "replace", "stand_in_map", "shop_cards", "frozen"}
                    or not state.my_seat or p.get("my_seat") != state.my_seat
                    or p.get("replace") is not True or type(p.get("frozen")) is not bool
                    or p["frozen"] != state.frozen or type(old.get("frozen")) is not bool
                    or p.get("stand_in_map", {}) != old.get("stand_in_map", {})
                    or p.get("shop_cards") != old.get("shop_cards") or not _inventory(self.snapshot, state)
                    or not _known_cards(p, state)):
                return False
            self.freeze = event
            self.through = event.seq
            return not self.preview
        if (p.get("source_msg") not in (310, 328)
                or not preserves_inventory(self.snapshot, event, state, identified=self.positions is not None)):
            return False
        if p["source_msg"] == 328:
            self.preview = False
            if self.positions is not None:
                self.positions = event
        self.through = event.seq
        return not self.preview


def _superseded_drag(r, event, state, *, trail=None, manual_sale=False) -> bool:
    """Retire an impossible gesture without attributing subsequent player actions to the bot."""
    validated_through = trail.validated_through if trail and event is trail.snapshot else 0
    positions = trail.positions if validated_through and trail.positions else event
    if (r is None or r.kind not in ("sell", "equip") or not event or r.rejected or r.promo
            or r.interrupted(state) or event.seq <= r.before_seq or max(event.seq, validated_through) != state.last_seq
            or not full_snapshot(event) or not _inventory(event, state) or r.stale_shop_ack(event)):
        return False
    p = event.payload
    frozen = trail.freeze.payload["frozen"] if validated_through and trail.freeze else p.get("frozen")
    # Native 306 often omits mode_id. Both the current ledger and the original
    # request must already identify this match. Reject any explicit conflict.
    if (not r.mode_id or state.mode_id != r.mode_id or p.get("mode_id", r.mode_id) != r.mode_id
            or r.seat is None or not (p.get("seat") == p.get("my_seat") == r.seat)
            or p.get("view_seat") not in (None, r.seat) or p.get("in_promo_pick") is not False
            or not state.is_rest_phase or not state.roster_known or state.in_promo_pick
            or state.is_spectating or state.decision_active or state.is_question_round
            or state.overflow_bench or state.overflow_entity_ids or p.get("overflow_bench")
            or p.get("ok") is False or p.get("success") is False
            or any(p.get(k) for k in ("error", "unknown_ids", "restored_from_cache", "duplicate_ack",
                                      "is_spectating", "is_battle", "is_ready", "is_decision_phase", "is_question_round"))
            or not (0 <= state.money and 1 <= state.level <= 6)
            or p.get("shop_capacity") != state.shop_capacity or state.shop_capacity not in (4, 5, 6)
            or type(frozen) is not bool or frozen != state.frozen
            or not _known_cards(p, state) or not _identified_inventory(positions, state, allow_summons=True)):
        return False
    present = {*state.board_entity_ids.values(), *state.bench_entity_ids.values(), *state.equip_entity_ids.values()}
    if r.kind == "sell":
        if (r.origin is None) == (r.slot is None) or type(r.money) is not int:
            return False
        if r.origin is None:
            old, uid = r.bench.get(r.slot), r.bench_entity_ids.get(r.slot)
        else:
            old, uid = r.board.get(r.origin), r.board_entity_ids.get(r.origin)
        if (not old or not old.get("name") or old.get("is_summon") or old.get("uncertain")
                or (r.name and r.name != old["name"]) or type(uid) is not int or uid <= 0):
            return False
        if manual_sale:
            # A user can explicitly abandon this sale even if the piece is still
            # on the board. The executor must hold all sales for this turn.
            return (r.money != state.money or r.shop != state.shop_cards
                    or r.board_entity_ids != state.board_entity_ids or r.bench_entity_ids != state.bench_entity_ids
                    or r.bag != state.equip_bag)
        if uid in present:
            return False
        # A bare disappearance could be a truncated projection. Require a second
        # effect such as a credit, a replacement recruit or a new shop roll.
        previous = {*r.board_entity_ids.values(), *r.bench_entity_ids.values(), *r.overflow_before}
        before = {c.get("name") for c in r.shop.values() if not c.get("bought")}
        return (state.money > r.money or any(i not in previous for i in state.bench_entity_ids.values())
                or bool(before and sum(c["name"] not in before for c in state.shop_cards.values()) >= 2))

    source = r.equip_entity_ids.get(r.slot)
    item = r.bag.get(r.slot) or {}
    dst = (r.board_entity_ids if isinstance(r.recipient, tuple) else r.bench_entity_ids).get(r.recipient)
    if (type(source) is not int or source <= 0 or source in present or not item.get("name")
            or type(dst) is not int or dst <= 0 or dst not in present or item.get("uncertain")):
        return False

    def wearers(board, board_ids, bench, bench_ids):
        return {ids[pos]: (row["name"], sum(eq.get("name") == item["name"]
                                          and bool(eq.get("elite")) == bool(item.get("elite"))
                                          for eq in row.get("equip_items") or ()))
                for units, ids in ((board, board_ids), (bench, bench_ids))
                for pos, row in units.items() if not row.get("is_summon") and pos in ids}

    before = wearers(r.board, r.board_entity_ids, r.bench, r.bench_entity_ids)
    after = wearers(state.board_units, state.board_entity_ids, state.bench_units, state.bench_entity_ids)
    return (dst in before and dst in after and before.keys() == after.keys()
            and all(name == after[i][0] and after[i][1] - n in (0, 1) for i, (name, n) in before.items())
            and sum(after[i][1] - n for i, (_, n) in before.items()) == 1)


@dataclass
class ReceiptWait:
    """Only the interrupted step may settle. Never advance the model from a preview or a bare ACK."""

    turn: tuple[int, int | None, int | None]
    mode: str | None
    after_seq: int
    receipt: PendingReceipt | None = None
    choice: Any = None
    confirmed: bool = False
    require_next_turn: bool = False
    confirmed_layout: tuple | None = None
    started_mono: float = field(default_factory=lambda: time.monotonic())
    reconnect_count: int = 0
    last_reconnect_mono: float = 0.0
    reconnect_disabled: bool = False
    resync_after: int | None = None
    resynced: bool = False
    manual_sale_review: bool = False
    ack_floor: int = 0

    def reconnect_due(self, now: float) -> bool:
        # A silent connection may simply be waiting for the player. After two
        # attempts leave the listener running instead of creating recurring gaps.
        if (self.require_next_turn or self.confirmed or self.resynced or self.reconnect_disabled
                or self.reconnect_count >= 2 or now < self.started_mono + 3.0):
            return False
        return not self.reconnect_count or now >= self.last_reconnect_mono + 2.0

    @classmethod
    def begin(cls, state, receipt=None, choice=None):
        return cls((state.match_epoch, state.round_num, state.my_seat), state.mode_id,
                   state.last_seq, receipt, choice, ack_floor=getattr(state, "shop_ack_seq", 0))

    def accept_exhausted_wallet(self, event, state) -> bool:
        """A complete post-input inventory may have arrived before the timeout.

        Do not wait for a second packet from an idle game if the previous paid
        purchase is now impossible. This never counts a successful purchase.
        """
        r = self.receipt
        if (not r or r.kind != "buy" or r.promo or r.rejected or r.interrupted(state)
                or state.money != 0 or type(r.money) is not int or r.money <= 0
                or not event or event.seq <= r.before_seq or event.seq != self.after_seq
                or r.stale_shop_ack(event) or not _inventory(event, state)):
            return False
        p = event.payload
        if (r.seat is None or p.get("seat") != r.seat or p.get("my_seat") != r.seat
                or p.get("view_seat") not in (None, r.seat) or p.get("ok") is False
                or p.get("success") is False or not full_snapshot(event)
                or any(p.get(k) for k in ("restored_from_cache", "unknown_ids", "error", "is_spectating",
                                          "is_ready", "is_battle", "is_decision_phase"))):
            return False
        self.resynced = _superseded_shop_request(r, event, state)
        return self.resynced

    def accept_superseded_drag(self, event, state, *, trail=None) -> bool:
        """The replacement inventory may precede the timeout, or follow it without a reconnect."""
        if self.confirmed or self.require_next_turn or not _superseded_drag(
                self.receipt, event, state, trail=trail,
                manual_sale=self.manual_sale_review):
            return False
        self.resynced = True
        return True

    def sale_wait_detail(self, trail: InventoryTrail, state: PacketMatchState) -> str:
        """Explain what is still missing without claiming a sale succeeded or failed."""
        r = self.receipt
        if not r or r.kind != "sell" or self.confirmed or self.resynced:
            return ""
        if trail.snapshot is None or trail.snapshot.seq <= r.before_seq:
            return "还没收到这次卖出后的完整库存"
        if trail.preview:
            return "只看到拖动预览，等待服务器确认站位"
        if trail.validated_through != state.last_seq:
            return "后续状态与最近一次完整库存无法核对"
        if not _inventory(trail.snapshot, state) or r.interrupted(state):
            return "当前报文无法确认本回合的本人库存"
        uid = r.board_entity_ids.get(r.origin) if r.origin is not None else r.bench_entity_ids.get(r.slot)
        if uid and uid in (*state.board_entity_ids.values(), *state.bench_entity_ids.values(),
                           *state.overflow_entity_ids):
            return "最近的本人库存里仍有原干员编号"
        return "尚不能同时核实原干员去向、余额和名册变化"

    def expired(self, state: PacketMatchState) -> bool:
        # A transient ready flag may be withdrawn in the same round.
        return self.turn[:2] != (state.match_epoch, state.round_num)

    def ignores(self, event: PacketEvent) -> bool:
        """Do not apply a stale or foreign inventory to the ledger while waiting."""
        if event.seq <= self.after_seq:
            return True
        p = event.payload or {}
        if p.get("restored_from_cache") or p.get("duplicate_ack"):
            return True
        if p.get("source_msg") == 310:
            return (p.get("round_num", self.turn[1]) != self.turn[1]
                    or p.get("my_seat", self.turn[2]) != self.turn[2]
                    or p.get("mode_id", self.mode) != self.mode)
        if (p.get("source_msg") == 354 and self.ack_floor and type(p.get("ack_seq")) is int
                and p["ack_seq"] <= self.ack_floor):
            return True
        if p.get("source_msg") not in (306, 328, 354) or p.get("is_spectating"):
            return False
        _, rd, seat = self.turn
        if seat is not None and (p.get("view_seat") not in (None, seat)
                                 or any(p.get(k, seat) != seat for k in ("seat", "my_seat"))):
            return True
        incoming = p.get("round_num")
        if self.mode and p.get("mode_id") not in (None, self.mode) and incoming == rd:
            return True
        return (type(rd) is int and type(incoming) is int and incoming != rd
                and (incoming < rd or p.get("source_msg") != 306))

    def observe(self, event: PacketEvent, state: PacketMatchState, vision=None, *, repeats_inventory=False) -> None:
        p = event.payload or {}
        if self.require_next_turn or self.ignores(event):
            return
        self.after_seq = event.seq
        seat = self.turn[2]
        if (self.expired(state) or seat is None or state.my_seat != seat or state.mode_id != self.mode
                or state.is_spectating or state.decision_active or state.is_ready or state.is_battle
                or not state.roster_known
                or not (state.is_rest_phase or state.in_promo_pick)):
            self.resynced = self.confirmed = False
            return
        if self.receipt is not None and self.receipt.kind in ("sell", "equip") and p.get("source_msg") in (327, 328):
            if not repeats_inventory:
                self.resynced = self.confirmed = False
            return
        if (full_snapshot(event) or p.get("source_msg") in (306, 328, 354)
                or any(k in p for k in ("money", "units", "bench", "shop_cards", "equip_bag"))):
            self.resynced = False
        # The scheduler can receive status events in the same poll as the receipt.
        # Never erase an already matched step just because a heartbeat followed it.
        if self.confirmed:
            moving = self.receipt is not None and self.receipt.kind in ("layout", "bench")
            if moving:
                if p.get("source_msg") != 328 or not p.get("layout_observed"):
                    if self.confirmed_layout != state.layout_snapshot():
                        self.confirmed = False
                    return
            elif not full_snapshot(event):
                r = self.receipt
                if (r is not None and r.kind == "refresh" and r.reviewed_free_roll and r.refresh_retry_sent
                        and any(k in p for k in ("money", "free_refreshes", "refresh_cost", "frozen",
                                                 "shop_cards", "units", "bench", "equip_bag"))):
                    self.confirmed = False
                return
            self.confirmed = False
        if (p.get("seat") != seat or p.get("my_seat") != seat or p.get("view_seat") not in (None, seat)
                or p.get("mode_id", self.mode) != self.mode or p.get("incremental")
                or p.get("success") is False or p.get("ok") is False
                or any(p.get(k) for k in ("error", "unknown_ids", "restored_from_cache", "is_spectating",
                                          "is_decision_phase", "is_battle", "is_ready"))):
            return
        r = self.receipt
        if r is not None and r.kind in ("layout", "bench"):
            self.confirmed = late_layout_matches(r, event, state)
            self.confirmed_layout = state.layout_snapshot() if self.confirmed else None
            return
        if not _inventory(event, state):
            return
        if r is None:
            # No input was sent. A new complete snapshot is sufficient for a fresh decision.
            self.confirmed = event.kind == "round_sync"
            return
        if r.interrupted(state) or (r.rejected and not (r.kind == "refresh" and r.refresh_retry_sent)):
            return
        self.confirmed = r.matches(event, state) and original_effect(r, event, state, vision)
        if self.accept_superseded_drag(event, state):
            return
        if (not self.confirmed and self.resync_after is not None and event.seq > self.resync_after
                and not r.rejected and _superseded_shop_request(r, event, state)):
            self.resynced = True
