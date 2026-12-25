"""Read-only checks for ambiguous live packet receipts and shop prices.

The packet state remains authoritative. Never copy an OCR snapshot into it or
generate a synthetic action_ack. A missing or contradictory result is not proof.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .packet_fast import PacketFastTrace, PacketMatchState
    from .packet_receipts import PendingReceipt


@dataclass(frozen=True)
class ReviewTarget:
    # A bench slot or a board cell. Never click a shop card, a sale or a ready button.
    position: int | tuple[int, int]
    name: str
    money: int
    completed: bool = True
    equips: tuple[str, ...] | None = None
    retry_equip_slot: int | None = None
    empty_equip_slot: int | None = None
    vacant: int | tuple[int, int] | None = None

    @property
    def label(self) -> str:
        return f"整备 #{self.position}" if isinstance(self.position, int) else f"场上 {self.position}"


def _changed(before: dict, after: dict) -> set:
    return {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}


def _expected_equipment_gain(r: PendingReceipt, s: PacketMatchState, changed: set, name: str) -> bool:
    if not changed:
        return True
    if len(changed) != 1:
        return False
    # The on-acquire effect arrives in the same event as the new unit.
    # Use the economy rules; never excuse the loss or replacement of an item.
    from env import ACQUIRE_EQUIP_BY_OP

    slot = next(iter(changed))
    item = s.equip_bag.get(slot)
    expected = ACQUIRE_EQUIP_BY_OP.get(name)
    return bool(expected and slot not in r.bag and item and item.get("name") == expected
                and not item.get("elite"))


def is_in_place_turn(r: PendingReceipt) -> bool:
    """In-place facing change on the same board cell cannot use two-endpoint occupancy checks."""
    return r.kind == "layout" and r.origin is not None and r.origin == r.target


def movement_snapshot_current(r: PendingReceipt, s: PacketMatchState) -> bool:
    """A drag with two distinct endpoints and no change to the packet inventory."""
    if (r.kind not in ("layout", "bench") or not r.name or not r.round or r.money is None
            or not s.roster_known or not s.is_rest_phase or r.promo or not r.can_retry(s)
            or r.shop != s.shop_cards or r.bag != s.equip_bag or r.level != s.level
            or r.money != s.money or r.frozen != s.frozen or r.free != s.free_refreshes):
        return False
    src = r.origin if r.origin is not None else r.slot
    dst = r.slot if r.kind == "bench" else r.target
    if src is None or dst is None or src == dst or (r.kind == "bench" and r.origin is None):
        return False
    old = (r.bench if isinstance(src, int) else r.board).get(src) or {}
    return (old.get("name") == r.name and not old.get("is_summon")
            and dst not in (r.bench if isinstance(dst, int) else r.board)
            and dst not in s.summon_board_cells)


def _occupied_endpoint(vis, img, k, src, dst):
    """Require one occupied endpoint and one visible, empty endpoint in the same frame."""
    cells = {p for p in (src, dst) if isinstance(p, tuple)}
    scan = vis.scan_board(img, cells)
    if not cells or not cells.issubset(scan.patches) or cells.intersection(scan.overlaps):
        return None
    occupied = cells.intersection(scan.scores)
    if len(cells) == 1:
        slot = src if isinstance(src, int) else dst
        slots = vis.scan_bench_slots(img, shop_expanded=True, k=k)
        bench = next((b for b in slots if b.slot == slot), None)
        if bench is None or bench.occluded:
            return None
        if bench.occupied:
            occupied.add(slot)
    return next(iter(occupied)) if len(occupied) == 1 else None


def movement_target(r: PendingReceipt, *, owner: Any, actor: Any) -> ReviewTarget | None:
    """Pick a name-check point only. inspect_target revalidates it before and after clicking."""
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img) or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    src = r.origin if r.origin is not None else r.slot
    dst = r.slot if r.kind == "bench" else r.target
    pos = _occupied_endpoint(vis, img, actor.k, src, dst)
    if pos is None:
        return None
    return ReviewTarget(pos, r.name, r.money, completed=pos == dst, vacant=src if pos == dst else dst)


def review_target(r: PendingReceipt, s: PacketMatchState, prev_seq: int) -> ReviewTarget | None:
    """Only select a target whose identity the next packet decision can safely use."""
    if (r.rejected or r.interrupted(s) or r.promo or s.in_promo_pick or not s.roster_known
            or not s.is_rest_phase or not s.round_num or r.money is None or s.money is None
            or s.level != r.level or s.frozen != r.frozen or s.free_refreshes != r.free):
        return None
    bench = _changed(r.bench, s.bench_units)
    board = _changed(r.board, s.board_units)
    bag = _changed(r.bag, s.equip_bag)
    shop = _changed(r.shop, s.shop_cards)
    cash = s.money

    if r.kind == "sell" and not shop:
        pos = r.origin if r.origin is not None else r.slot
        if pos is None:
            return None
        old = (r.board if r.origin is not None else r.bench).get(pos)
        if not old or not old.get("name") or old.get("is_summon"):
            return None
        # Before repeating a sale, verify that the original unit is still there.
        if not bag and r.can_retry(s):
            return ReviewTarget(pos, old["name"], cash, completed=False)
        # On-leave rewards can fill the sold slot in the same inventory update.
        new = s.bench_units.get(r.slot)
        if (s.last_seq > prev_seq and r.origin is None and not board and bench == {r.slot}
                and cash == r.money + 1 and new and new.get("name") and not new.get("is_summon")
                and new["name"] != old["name"]
                and (not bag or (old["name"] == "伊桑" and not old.get("equips")
                                 and _expected_equipment_gain(r, s, bag, new["name"])))):
            return ReviewTarget(pos, new["name"], cash)
        return None

    if r.kind == "equip" and r.recipient is not None and not shop and r.can_retry(s):
        # 穿装拖动可能未生效。重试前核对接收者及其原有装备，不能只看背包。
        pos = r.recipient
        old = (r.board if isinstance(pos, tuple) else r.bench).get(pos) or {}
        item = (r.bag.get(r.slot) or {}).get("name")
        if (old.get("name") and not old.get("is_summon") and item
                and item not in (old.get("equips") or ())):
            return ReviewTarget(pos, old["name"], cash, completed=False,
                                equips=tuple(sorted(old.get("equips") or ())), retry_equip_slot=r.slot)
        return None
    if s.last_seq <= prev_seq:
        return None
    if r.kind == "buy" and not board and shop == {r.slot} and len(bench) == 1:
        card = r.shop.get(r.slot) or {}
        price = card.get("price")
        slot = next(iter(bench))
        unit = s.bench_units.get(slot) or {}
        if (card.get("kind") == "operator" and not card.get("bought") and card.get("name")
                and (r.slot not in s.shop_cards or s.shop_cards[r.slot].get("bought"))
                and slot not in r.bench and unit.get("name") == card["name"] and not unit.get("is_summon")
                and isinstance(price, int) and price >= 0 and cash == r.money - price
                and _expected_equipment_gain(r, s, bag, card["name"])):
            return ReviewTarget(slot, card["name"], cash)
        return None

    if shop or cash != r.money:
        return None
    if r.kind == "equip" and r.recipient is not None and bag == {r.slot}:
        pos = r.recipient
        field = isinstance(pos, tuple)
        if (board if field else bench) != {pos} or (bench if field else board):
            return None
        old = (r.board if field else r.bench).get(pos) or {}
        unit = (s.board_units if field else s.bench_units).get(pos) or {}
        item = (r.bag.get(r.slot) or {}).get("name")
        gear = tuple(sorted(unit.get("equips") or ()))
        if (item and old.get("name") and unit.get("name") == old["name"] and not unit.get("is_summon")
                and gear == tuple(sorted([*(old.get("equips") or ()), item]))):
            return ReviewTarget(pos, unit["name"], cash, equips=gear)
        return None

    if bag or not r.name:
        return None
    if r.kind == "bench" and board == {r.origin} and r.origin not in s.board_units and len(bench) == 1:
        slot = next(iter(bench))
        unit = s.bench_units.get(slot) or {}
        if (slot not in r.bench and (r.board.get(r.origin) or {}).get("name") == r.name
                and unit.get("name") == r.name and not unit.get("is_summon")):
            return ReviewTarget(slot, r.name, cash)
    if r.kind == "layout" and r.target is not None:
        unit = s.board_units.get(r.target) or {}
        if unit.get("name") != r.name or unit.get("is_summon") or (r.facing and unit.get("facing") != r.facing):
            return None
        if r.slot is not None:
            if (bench == {r.slot} and r.slot not in s.bench_units and board == {r.target}
                    and r.target not in r.board and (r.bench.get(r.slot) or {}).get("name") == r.name):
                return ReviewTarget(r.target, r.name, cash)
        elif not bench and r.origin is not None and r.origin != r.target and board == {r.origin, r.target}:
            # A swap can leave both cells occupied. Require the reverse move as well.
            other = r.board.get(r.target)
            back = s.board_units.get(r.origin)
            if ((r.board.get(r.origin) or {}).get("name") == r.name
                    and ((not other and not back) or (other and back and other.get("name")
                         and other["name"] != r.name and other["name"] == back.get("name")))):
                return ReviewTarget(r.target, r.name, cash)
    return None


@dataclass(frozen=True)
class ShopObservation:
    """Evidence from one image only. Never a replacement for the packet inventory."""
    money: int
    cards: tuple[tuple[int, str, str, int | None], ...]
    unchanged: bool = False
    target: ReviewTarget | None = None


def shop_snapshot_current(r: PendingReceipt, s: PacketMatchState) -> bool:
    """Only a still-identical packet snapshot can use the missing-update fallback."""
    return bool(
        r.kind in {"buy", "refresh", "upgrade", "freeze"} and not r.rejected
        and not r.interrupted(s) and r.round and not r.promo and not s.in_promo_pick
        and s.is_rest_phase and s.roster_known and r.money is not None and r.level is not None
        and s.level == r.level and s.money == r.money and s.frozen == r.frozen and s.free_refreshes == r.free
        and s.shop_cards == r.shop and s.bench_units == r.bench and s.board_units == r.board
        and s.equip_bag == r.bag
    )


def read_shop_observation(r: PendingReceipt, *, owner: Any, actor: Any, context: Any,
                          trace: PacketFastTrace) -> ShopObservation | None:
    """Reconcile a missing shop update using the unselected shelf, wallet and new bench slot."""
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img) or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        st = vis.read_state(context, img, read_shop=True, k=actor.k)
        if (not st.is_rest_phase or not st.shop_expanded or st.is_battle or st.is_ready
                or st.in_promo_pick or st.is_question_round or st.round_num != r.round or st.money is None
                or st.shop_layout_conflict or st.uncertain_shop_slots or st.level is None
                or vis.has_facing_prompt(context, img, include_sell=True)):
            return None
    cards = st.shop_cards
    if any(c.uncertain or c.bought or c.confidence < .85 or not c.name or c.slot != i
           for i, c in cards.items()):
        return None
    offers = {i: c for i, c in r.shop.items() if c.get("name") and not c.get("bought")}
    evidence = tuple(sorted((i, c.kind, c.name, c.price) for i, c in cards.items()))
    sold = set(st.sold_shop_slots)
    if (not offers or sold.intersection(cards)
            or (st.shop_capacity is not None and len(sold) + len(cards) != st.shop_capacity)):
        return None

    def same_shelf(except_slot=None):
        visible = set(offers) - {except_slot}
        return (visible == set(cards) and all(
            (cards[i].name, cards[i].kind) == (offers[i]["name"], offers[i].get("kind"))
            and (offers[i].get("price") is None or cards[i].price == offers[i]["price"])
            for i in visible))

    same_credits = st.free_refreshes == r.free
    same_freeze = r.frozen is None or st.frozen == r.frozen
    if (st.level == r.level and st.money == r.money and same_credits and same_freeze and same_shelf()
            and (r.kind != "freeze" or r.frozen is not None)
            and (r.kind != "buy" or r.slot in offers)):
        return ShopObservation(st.money, evidence, unchanged=True)

    if r.kind == "upgrade":
        if (st.level == r.level + 1 and type(r.upgrade_cost) is int and r.upgrade_cost >= 0
                and st.money == r.money - r.upgrade_cost):
            return ShopObservation(st.money, evidence)
        return None
    if st.level != r.level:
        return None
    if r.kind == "refresh":
        if r.refresh_cost is None:
            ocr_cost = getattr(st, "refresh_cost", None)
            eff_cost = ocr_cost if (type(ocr_cost) is int and ocr_cost > 0) else 1
        else:
            eff_cost = r.refresh_cost
        paid = (not r.free and same_credits and type(eff_cost) is int and eff_cost > 0
                and st.money == r.money - eff_cost)
        free = r.free > 0 and st.free_refreshes == r.free - 1 and st.money == r.money
        if (paid or free) and not sold and len(cards) >= len(offers) and any(
                (offers.get(i) or {}).get("name") != c.name for i, c in cards.items()):
            return ShopObservation(st.money, evidence)
        return None
    if r.kind == "freeze":
        if (r.frozen is not None and st.frozen is not None and r.frozen != st.frozen
                and st.money == r.money and same_credits and same_shelf()):
            return ShopObservation(st.money, evidence)
        return None

    card = offers.get(r.slot) or {}
    price = card.get("price")
    if (card.get("kind") != "operator" or type(price) is not int or price < 0
            or st.money != r.money - price or r.slot not in sold or not same_shelf(r.slot)):
        return None
    slots = vis.scan_bench_slots(img, shop_expanded=True, k=actor.k)
    occupied = {b.slot for b in slots if b.occupied and not b.occluded}
    new = occupied - r.bench.keys()
    if len(new) != 1 or not r.bench.keys() <= occupied or any(b.occluded for b in slots):
        return None
    target = ReviewTarget(next(iter(new)), card["name"], st.money)
    return ShopObservation(st.money, evidence, target=target)


def read_shop_price(*, owner: Any, actor: Any, context: Any, trace: PacketFastTrace,
                    round_num: int, money: int, slot: int, kind: str, name: str) -> int | None:
    """Read an unselected slot from a fresh shop frame. No taps and no writes to the ledger."""
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img) or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        screen = vis.read_state(context, img, read_shop=True, k=actor.k)
        if (not screen.is_rest_phase or not screen.shop_expanded or screen.is_battle or screen.is_ready
                or screen.in_promo_pick or screen.round_num != round_num or screen.money != money
                or slot in screen.uncertain_shop_slots or slot in screen.sold_shop_slots
                or vis.has_facing_prompt(context, img, include_sell=True)):
            return None
        card = screen.shop_cards.get(slot)
        if (card is None or card.bought or card.uncertain or card.confidence < 0.85
                or (card.slot, card.kind, card.name) != (slot, kind, name)):
            return None
        return card.price if type(card.price) is int and card.price >= 0 else None


def check_equip_source(
    target: ReviewTarget, item: str, *, owner: Any, actor: Any,
) -> ReviewTarget:
    """A newly empty source requires verifying the added gear instead of repeating the drag."""
    if target.retry_equip_slot is None or not item:
        return target
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img)):
        return target
    ready, expanded = vis.is_rest_ui_ready_fast(img, k=actor.k)
    if not ready:
        return target
    bench = vis.scan_bench_slots(img, shop_expanded=expanded, k=actor.k)
    gear = vis.scan_equip_slots(img, shop_expanded=expanded, k=actor.k,
                                occupied_bench_slots={b.slot for b in bench if b.occupied})
    if not any(e.slot == target.retry_equip_slot and not e.occupied and not e.occluded for e in gear):
        return target
    return replace(target, completed=True, equips=tuple(sorted([*(target.equips or ()), item])),
                   empty_equip_slot=target.retry_equip_slot, retry_equip_slot=None)


def _checked_review_frame(
    *, owner: Any, actor: Any, context: Any, round_num: int, money: int, trace: PacketFastTrace,
    expected_expanded: bool | None, require_expanded: bool, allow_open: bool,
):
    """Only a positive drawer label on a matching, unobstructed rest frame permits opening it."""
    vis, ctrl, k = owner.vision, actor.ctrl, actor.k
    job = ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img)):
        return None
    ready, expanded = vis.is_rest_ui_ready_fast(img, k=k)
    if not ready or (expected_expanded is not None and expanded != expected_expanded):
        return None
    need_open = not expanded and require_expanded
    if need_open and not allow_open:
        return None
    # Full controls-only mode reads the phase and round without a shop scan.
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        phase = vis.read_state(context, img, read_shop=False, controls_only=True, k=k,
                               preserve_camera=not expanded)
        if (not phase.is_rest_phase or phase.is_battle or phase.is_ready or phase.in_promo_pick
                or (not expanded and vis.is_shop_expanded(context, img, k=k))
                or phase.round_num != round_num or vis.read_money(context, img, k=k) != money
                or vis.has_facing_prompt(context, img, include_sell=True)):
            return None
        if need_open:
            if (vis.shop_toggle_expanded(context, img) is not False
                    or vis.read_equip_replace_cancel(context, img) is not None):
                return None
    return img, expanded


def open_move_drawer(
    r: PendingReceipt, *, owner: Any, actor: Any, context: Any,
    trace: PacketFastTrace, before_click: Callable[[], bool],
) -> bool:
    """An equip may have left the drawer closed. Never scan board cells in that zoom."""
    for i in range(2):
        if i:
            time.sleep(.12)
        if _checked_review_frame(
            owner=owner, actor=actor, context=context, round_num=r.round, money=r.money, trace=trace,
            expected_expanded=False, require_expanded=True, allow_open=True,
        ) is None:
            return False
    if not before_click():
        return False
    owner._check_auto_input("click_inspect_uncertain")
    actor.ensure_shop_open(False)
    time.sleep(.2)
    return True


def inspect_target(
    target: ReviewTarget, *, owner: Any, actor: Any, context: Any, round_num: int,
    trace: PacketFastTrace, before_click: Callable[[], bool],
) -> bool:
    """Inspect one operator with the normal OCR detail reader. Do not run an OCR turn."""
    vis = owner.vision
    ctrl = actor.ctrl
    k = actor.k
    # The bench detector needs the open-camera portrait row even when the
    # receipt being verified is equipment, not a purchase or sale.
    bench_target = isinstance(target.position, int)
    needs_open = bench_target or target.equips is None

    def checked_frame(expected_expanded: bool | None = None, *, allow_open: bool = False):
        result = _checked_review_frame(
            owner=owner, actor=actor, context=context, round_num=round_num, money=target.money, trace=trace,
            expected_expanded=expected_expanded, require_expanded=needs_open,
            allow_open=allow_open and needs_open,
        )
        if result is None:
            return None
        img, expanded = result
        if not expanded and needs_open:
            return result
        if target.vacant is not None:
            if not expanded or _occupied_endpoint(vis, img, k, target.position, target.vacant) != target.position:
                return None
            return img, expanded
        check_source = target.retry_equip_slot is not None or target.empty_equip_slot is not None
        if isinstance(target.position, int) or check_source:
            slots = vis.scan_bench_slots(img, shop_expanded=expanded, k=k)
            if isinstance(target.position, int) and not any(
                b.slot == target.position and b.occupied and not b.occluded for b in slots
            ):
                return None
            if check_source:
                gear = vis.scan_equip_slots(
                    img, shop_expanded=expanded, k=k,
                    occupied_bench_slots={b.slot for b in slots if b.occupied},
                )
                if target.empty_equip_slot is not None:
                    if not any(e.slot == target.empty_equip_slot and not e.occupied and not e.occluded for e in gear):
                        return None
                elif not any(e.slot == target.retry_equip_slot and e.occupied and not e.occluded
                             and e.confidence >= 0.85 for e in gear):
                    return None
        return img, expanded

    trace.post_action_verify_calls += 1
    frame = checked_frame(allow_open=True)
    if frame is None:
        return False
    if not frame[1] and needs_open:
        time.sleep(.12)
        if checked_frame(False, allow_open=True) is None or not before_click():
            return False
        owner._check_auto_input("click_inspect_uncertain")
        actor.ensure_shop_open(False)
        # The zoom changes every bench and board coordinate. Always recapture instead
        # of mapping the old frame to an expanded shelf.
        time.sleep(.2)
        frame = checked_frame(True)
        if frame is None:
            return False
    image, expanded = frame
    pos = target.position
    if isinstance(pos, int):
        point = owner.geo.bench_slot_point(pos, actor.w, actor.h, shop_expanded=expanded, k=k)
    else:
        point = owner.geo.board_cell_point(*pos, actor.w, actor.h, shop_expanded=expanded)
    if not (0 <= point.x < actor.w and 0 <= point.y < actor.h) or not before_click():
        return False
    def current_panel(panel):
        if (panel is None or not panel.size or panel.shape[:2] != (actor.h, actor.w)
                or not vis.has_detail_panel(panel)):
            return False
        with vis.same_frame_ocr(context, panel):
            state = vis.read_state(context, panel, read_shop=False, controls_only=True, k=k)
            return (state.round_num == round_num and state.is_rest_phase and not state.is_ready
                    and not state.is_battle and not state.in_promo_pick
                    and not vis.has_facing_prompt(context, panel, include_sell=True))

    owner._check_auto_input("click_inspect_uncertain")
    trace.confirm_view_clicks += 1
    trace.ocr_calls += 1
    result = owner.inspect_point_via_detail(
        context, ctrl, actor, point, expected_kind="operator", before_image=image,
        shop_expanded=expanded, label=f"抓包超时复核 {target.label}",
        validate_detail_frame=current_panel,
    )
    if not (result and result.panel_opened is True and result.kind == "operator"
            and result.name == target.name and result.confidence >= 0.85):
        return False
    if target.equips is not None and tuple(sorted(result.equips or ())) != target.equips:
        return False
    # The detail reader dismisses the panel. Never resume while it is still visible.
    return checked_frame(expanded) is not None
