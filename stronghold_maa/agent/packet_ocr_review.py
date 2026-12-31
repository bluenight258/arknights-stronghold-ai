"""Read-only checks for ambiguous live packet receipts and shop prices.

The packet state remains authoritative. Never copy an OCR snapshot into it or
generate a synthetic action_ack. A missing or contradictory result is not proof.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .refresh_recovery import Shelf, button, shelf
import time
from typing import TYPE_CHECKING, Any, Callable

from .drag_shop import closure_drawer_observation, pc_closure_camera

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


def _update_viewport_preserving_layout(geo: Any, image: Any) -> None:
    """在详情栏或朝向遮罩帧刷新视口时保护已校准的首领战镜像/右移状态。"""
    prev_mirrored = getattr(geo, "_mirrored_board_frame", None)
    prev_shifted = getattr(geo, "_shifted_hand_frame", None)
    prev_goal = getattr(geo, "_right_goal_frame", None)
    has_real_layout = (
        isinstance(prev_mirrored, (tuple, type(None)))
        and isinstance(prev_shifted, (tuple, type(None)))
        and hasattr(geo, "set_board_layout")
    )
    geo.update_viewport_from_image(image)
    if has_real_layout:
        geo._mirrored_board_frame = prev_mirrored
        geo._shifted_hand_frame = prev_shifted
        geo._right_goal_frame = prev_goal if isinstance(prev_goal, (tuple, type(None))) else None


def movement_snapshot_current(r: PendingReceipt, s: PacketMatchState) -> bool:
    """A drag with two distinct endpoints and no change to the packet inventory."""
    if (r.kind not in ("layout", "bench") or not r.name or not r.round or r.money is None
            or not s.roster_known or not s.is_rest_phase or r.promo or not r.can_retry(s)
            or (r.bench_entity_ids and r.bench_entity_ids != s.bench_entity_ids)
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


def _occupied_endpoint(vis, img, k, src, dst, *, boss_rest=False):
    """Require one occupied endpoint and one visible, empty endpoint in the same frame."""
    cells = {p for p in (src, dst) if isinstance(p, tuple)}
    scan = vis.scan_board(img, cells, boss_rest=True) if boss_rest else vis.scan_board(img, cells)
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
    pos = _occupied_endpoint(vis, img, actor.k, src, dst, boss_rest=r.boss_rest)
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
        if r.slot in r.bench_entity_ids and not r.sale_departed(s):
            return None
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
        if old.get("name") and not old.get("is_summon") and item:
            worn = old.get("equips") or ()
            if item in worn:
                # Two copies can be intentional. Verify both original IDs, the
                # free socket and the exact pre-drag item count in the detail UI.
                from .alphaark_policy import equip_capacity
                dst = (r.board_entity_ids if isinstance(pos, tuple) else r.bench_entity_ids).get(pos)
                src = r.equip_entity_ids.get(r.slot)
                if (not src or not dst or src == dst or old.get("uncertain") or r.bag[r.slot].get("uncertain")
                        or worn.count(item) != 1 or len(worn) >= equip_capacity(old["name"])
                        or [e.get("name") for e in old.get("equip_items") or ()] != list(worn)):
                    return None
            return ReviewTarget(pos, old["name"], cash, completed=False,
                                equips=tuple(sorted(worn)), retry_equip_slot=r.slot)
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
    refresh: Shelf | None = field(default=None, compare=False)
    center: tuple[int, int] | None = field(default=None, compare=False)


def shop_snapshot_current(r: PendingReceipt, s: PacketMatchState, *, allow_offer: bool = False) -> bool:
    """Only a still-identical packet snapshot can use the missing-update fallback."""
    return bool(
        r.kind in {"buy", "refresh", "upgrade", "freeze"} and not r.rejected
        and not r.interrupted(s) and r.round and r.promo == s.in_promo_pick
        and (not r.promo or (allow_offer and r.kind == "buy"))
        and s.is_rest_phase and s.roster_known and r.money is not None and r.level is not None
        and s.level == r.level and s.money == r.money and s.frozen == r.frozen and s.free_refreshes == r.free
        and s.shop_cards == r.shop and s.bench_units == r.bench and s.board_units == r.board
        and (r.kind != "buy" or (s.bench_entity_ids == r.bench_entity_ids
                                 and s.board_entity_ids == r.board_entity_ids
                                 and s.overflow_entity_ids == r.overflow_before.keys()))
        and s.equip_bag == r.bag
        and (r.kind != "refresh" or (not r.refresh_progress and r.refresh_origin_matches(s)))
    )


def _split_wheel_bar(roi: Any) -> bool:
    """首领朝向菱形的白边斜穿生命条时，核对同一行的暗、亮两段。"""
    import numpy as np

    if not isinstance(roi, np.ndarray) or roi.ndim != 3 or roi.shape[2] != 3:
        return False
    h, w = roi.shape[:2]
    if h < 32 or w < 100:
        return False
    # 详情栏生命条从左边缘开始。检查原图的前 70%，避开最右侧的数值。
    strip = roi[:, :round(.70 * w)].astype(np.int16)
    b, g, r = (strip[:, :, i] for i in range(3))
    blue = (b > 65) & (g > 40) & (b - g > 12) & (g - r > 16) & (b - r > 40)
    white = (strip.min(axis=2) >= 190) & (strip.max(axis=2) - strip.min(axis=2) < 42)
    # 白线不计入有效蓝色长度。只允许窄亮边和少量抗锯齿像素。
    rows = ((blue.sum(axis=1) > .57 * w)
            & ((blue & (b < 110)).sum(axis=1) > .06 * w)
            & ((blue & (b > 120)).sum(axis=1) > .06 * w)
            & (white.sum(axis=1) >= max(1, round(.004 * w))) & (white.sum(axis=1) < .04 * w)
            & ((blue | white).mean(axis=1) >= .97))
    hits = np.flatnonzero(rows)
    return bool(2 <= len(hits) <= .12 * h and np.any(np.diff(hits) == 1))


def layout_input_status(
    r: PendingReceipt, *, owner: Any, actor: Any, context: Any, trace: PacketFastTrace,
) -> str:
    """移动自检只读休整控件、回合、余额和遮罩，不打开任何干员详情。"""
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if img is None or not img.size or img.shape[:2] != (actor.h, actor.w):
        return "blocked"
    if (vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, False)
            or vis.find_facing_cancel_button_fast(img) is not None or vis._has_free_pick_prices(img)):
        return "blocked"
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        phase = vis.read_state(context, img, read_shop=False, controls_only=True, k=actor.k,
                               preserve_camera=True)
        if (not phase.is_rest_phase or phase.is_battle or phase.is_ready or phase.in_promo_pick
                or phase.round_num != r.round or vis.is_shop_expanded(context, img, k=actor.k)
                or vis.has_facing_prompt(context, img, include_sell=True)
                or vis.read_equip_replace_cancel(context, img) is not None):
            return "blocked"
        if vis.read_money(context, img, k=actor.k) != r.money:
            return "balance"
        return "detail" if vis.has_detail_panel(img) else "clear"


def pending_facing_marker(
    r: PendingReceipt, *, owner: Any, actor: Any, context: Any, trace: PacketFastTrace,
    prior: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Identify a pending direction wheel. Its red X is evidence, never the swipe target."""
    if context is None or r.kind != "layout" or not r.name or r.promo or not r.round:
        return None
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    image = job.get() if job.succeeded else None
    if image is None or not image.size or image.shape[:2] != (actor.h, actor.w):
        return None
    h, w = image.shape[:2]
    _update_viewport_preserving_layout(vis.geo, image)
    if not vis.has_ready_button_fast(image, actor.k):
        return None
    mark = vis.find_facing_cancel_button_fast(image)
    if mark is None:
        return None
    if r.target is not None and hasattr(vis.geo, "deploy_drag_target"):
        p0 = vis.geo.deploy_drag_target(r.target[0], r.target[1], w, h, shop_expanded=False)
        if isinstance(getattr(p0, "x", None), int) and isinstance(getattr(p0, "y", None), int):
            vp = vis.geo.resolve_viewport(w, h) if hasattr(vis.geo, "resolve_viewport") else (0, 0, w, h)
            if isinstance(vp, tuple) and len(vp) == 4 and isinstance(vp[2], int) and isinstance(vp[3], int):
                scale = min(vp[2] / 1280.0, vp[3] / 720.0)
            else:
                scale = h / 720.0
            exp_x = p0.x - 140.0 * scale
            exp_y = p0.y - 137.0 * scale
            if abs(mark[0] - exp_x) > 56.0 * scale or abs(mark[1] - exp_y) > 52.0 * scale:
                return None
    dimmed = not vis.has_detail_panel(image)
    if dimmed:
        # Boss deployment darkens the detail HP strip under the direction wheel.
        # Recheck only that strip on a brighter copy. Keep all OCR on raw pixels.
        if (r.round not in (14, 15) or r.slot is None or r.origin is not None
                or r.target is None):
            return None
        import cv2
        if not vis.has_detail_panel(cv2.convertScaleAbs(image, alpha=1.35)):
            # 右侧出生时白色菱形可穿过蓝条，抬亮整帧也无法接回两段。
            roi = vis.geo.roi_detail_hp_bar(w, h)
            if not _split_wheel_bar(vis._crop_rect(image, roi)):
                return None

    def near(other: tuple[int, int], radius: int) -> bool:
        return max(abs(mark[0] - other[0]), abs(mark[1] - other[1])) <= max(3, round(radius * h / 720))

    if prior is not None and not near(prior, 8):
        return None
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, image):
        title = vis._run_ocr(context, image, vis.geo.roi_detail_title(w, h))
        if not any(box.score >= .90 and "".join(box.text.split()) == r.name for box in title):
            return None
        if r.slot is not None and r.origin is None:
            same_name_elites = {
                bool(u.get("elite", False))
                for u in r.bench.values()
                if isinstance(u, dict) and not u.get("is_summon") and u.get("name") == r.name
            }
            if len(same_name_elites) > 1:
                expected_elite = 1 if (r.bench.get(r.slot) or {}).get("elite") else 0
                observed_elite, _ = vis._parse_detail_level_and_elite(context, image, r.name, title)
                if observed_elite != expected_elite:
                    return None
        # Require both the correct operator and the explicit cancel + sell UI.
        # On the second frame re-check the stable X, phase and name immediately
        # before aiming. Never infer the wheel from a hidden drawer or portrait.
        # A dimmed panel also needs the cancel text and sell area in frame two.
        if prior is None or dimmed:
            cancel = vis.read_facing_cancel(context, image)
            if cancel is None or not near((cancel.x, cancel.y), 24):
                return None
        if not vis.purchase_phase_active(context, image, round_num=r.round):
            return None
    return mark


def pending_buy_button(r: PendingReceipt, *, owner: Any, actor: Any, context: Any,
                       trace: PacketFastTrace, prior: Any = None):
    """Find an already selected, unpaid card. Never infer a selection from its colour alone."""
    from . import classic_shop
    from .vision import ShopSlotReading

    card = r.shop.get(r.slot) or {}
    price, name, kind = card.get("price"), card.get("name"), card.get("kind")
    if (r.kind != "buy" or context is None or not name or card.get("bought")
            or kind not in ("equipment", "operator") or r.slot not in range(6)
            or type(price) is not int or type(r.money) is not int or r.money < 0
            or (kind == "operator" and len(r.bench) >= 10)):
        return None
    if r.promo:
        # Only the three original free operator slots. A new offer can occupy
        # exactly the same positions immediately after a successful pick.
        live = {i: c for i, c in r.shop.items() if c.get("name") and not c.get("bought")}
        if (r.slot not in (3, 4, 5) or set(live) != {3, 4, 5}
                or any(c.get("kind") != "operator" or type(c.get("price")) is not int
                       or c["price"] != 0 for c in live.values())):
            return None
    elif not 0 < price <= r.money:
        return None
    vis, geo = owner.vision, owner.vision.geo
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if img is None or not img.size or img.shape[:2] != (actor.h, actor.w):
        return None
    h, w = img.shape[:2]
    _update_viewport_preserving_layout(geo, img)
    k = classic_shop.panel_scale(img, geo)
    if (not k or not vis.has_detail_panel(img)
            or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    # The selected tile hides the offer name. Check the header, not the skill
    # text (which can mention another character), and the original slot only.
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        point = vis.purchase_confirm_point(context, img, ShopSlotReading(r.slot, name, kind), k=k)
        if point is None:
            return None
        title = vis._run_ocr(context, img, geo.roi_detail_title(w, h))
        if not any(b.score >= .90 and "".join(b.text.split()) == name for b in title):
            return None
        _, vy, vw, vh = geo.resolve_viewport(w, h)
        scale = geo.base_scale(vw, vh) * k / .9
        cards = [geo.shop_card_rect(i, w, h, k) for i in range(6)]
        column = classic_shop.infer_upgrade_column(img, cards, vy + vh, scale)
        if not column or column[1] != r.level:
            return None
        if r.promo:
            if not vis._has_free_pick_prices(img):
                return None
        else:
            tags = classic_shop.tag_strip(img, cards, column[0], vy + vh, scale)
            if vis._classic_prices(context, tags).get(r.slot) != price:
                return None
        if (vis.read_money(context, img, k=k) != r.money
                or not vis.purchase_phase_active(context, img, round_num=r.round, promo=r.promo)
                or vis.has_facing_prompt(context, img, include_sell=True, skip_mid_if_expanded=(prior is not None))):
            return None
        return point


def read_free_refresh(r: PendingReceipt, *, owner, actor, context, trace) -> tuple[Shelf, tuple[int, int]] | None:
    """Only fill a missing roll quote. The packet wallet and shelf must already match."""
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    vis = owner.vision
    if (img is None or img.shape[:2] != (actor.h, actor.w) or vis.has_detail_panel(img)
            or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        st = vis.read_state(context, img, read_shop=True, k=actor.k, read_covenants=False, read_hp=False)
        if vis.has_facing_prompt(context, img, include_sell=True, skip_mid_if_expanded=True):
            return None
    seen, center = shelf(st), button(st, actor)
    expected = tuple(sorted((i, (c.get("kind"), c.get("name"), c.get("price"))) for i, c in r.shop.items()
                            if not c.get("bought")))
    if (seen and center and seen.free > 0 and seen.cost == 0 and seen.round == r.round
            and seen.money == r.money and seen.level == r.level and seen.capacity == r.refresh_capacity
            and seen.offers == expected):
        return seen, center
    return None


def _closure_refresh_round(vis, context, img):
    """只读回合文字和紧邻的数字牌，裁掉右侧耐久与中间倒计时。"""
    import cv2
    from .geometry import PixelRect

    vx, vy, vw, vh = vis.geo.resolve_viewport(img.shape[1], img.shape[0])
    patch = img[vy + round(9*vh/540):vy + round(34*vh/540),
                vx + round(344*vw/960):vx + round(405*vw/960)]
    if not patch.size:
        return None
    zoom = cv2.resize(patch, (244, 100), interpolation=cv2.INTER_CUBIC)
    boxes = sorted(vis._run_ocr(context, zoom, PixelRect(0, 0, 244, 100)), key=lambda b: b.x)
    if len(boxes) != 2:
        return None
    label, digit = boxes
    value = digit.text.strip()
    if (label.text.strip() == "回合" and value in {str(i) for i in range(1, 15)}
            and min(label.score, digit.score) >= .95 and 20 <= label.cx <= 95
            and 130 <= digit.cx <= 190 and abs(label.cy - digit.cy) <= 12
            and -5 <= digit.x - label.x - label.w <= 42):
        return int(value)
    return None


def _closure_refresh_sold(vis, img, k, st, r):
    """指针可能停在刚买过的格底。只接受与另一已售格同图案的空位。"""
    import cv2

    if st.level not in (4, 5, 6) or not st.sold_shop_slots or st.shop_layout_conflict:
        return
    offers = {i for i, card in r.shop.items() if not card.get("bought") and card.get("name")}
    sold = set(st.sold_shop_slots)
    missing = set(range(6)) - sold - offers
    if len(missing) != 1 or offers != set(st.shop_cards) or offers & sold:
        return
    slot = missing.pop()
    if set(st.uncertain_shop_slots) - {slot}:
        return

    def tile(index):
        h, w = img.shape[:2]
        rect = vis.geo.shop_card_rect(index, w, h, k, theme="closure")
        crop = vis._crop_rect(img, rect)
        if crop.size and crop.shape[:2] == (rect.h, rect.w):
            return cv2.resize(crop, (116, 144), interpolation=cv2.INTER_AREA)
        return None

    candidate = tile(slot)
    if candidate is None:
        return
    head = cv2.inRange(candidate[16:39, 10:106], (36, 10, 6), (81, 53, 49))
    badge = cv2.inRange(candidate[42:66, 33:83], (82, 20, 8), (200, 105, 85))
    if ((head > 0).mean() < .95 or (badge > 0).mean() < .25
            or (candidate[93:115, 10:106].max(axis=2) <= 36).mean() < .97):
        return
    for i in sold:
        other = tile(i)
        if other is not None and cv2.absdiff(candidate[16:114, 10:106], other[16:114, 10:106]).mean() <= 5:
            st.sold_shop_slots.append(slot)
            st.uncertain_shop_slots = [i for i in st.uncertain_shop_slots if i != slot]
            return


def _closure_free_button(vis, context, img, count):
    """Verify both the free count and the actual refresh label in the control strip."""
    import cv2
    from .geometry import PixelRect

    vx, vy, vw, vh = vis.geo.resolve_viewport(img.shape[1], img.shape[0])
    x, y = vx + round(851*vw/960), vy + round(331*vh/540)
    roi = img[y:vy + round(379*vh/540), x:vx + round(953*vw/960)]
    if not roi.size or type(count) is not int or count <= 0:
        return None
    zoom = cv2.resize(roi, (408, 192), interpolation=cv2.INTER_CUBIC)
    boxes = sorted(vis._run_ocr(context, zoom, PixelRect(0, 0, 408, 192)), key=lambda b: b.cy)
    if len(boxes) != 2:
        return None
    free, label = boxes
    if (free.text.strip().upper().replace("×", "X") != f"FREEX{count}" or label.text.strip() != "刷新"
            or not (free.score >= .95 and label.score >= .95)
            or not (150 <= free.cx <= 255 and 30 <= free.cy <= 85
                    and 218 <= label.cx <= 300 and 100 <= label.cy <= 165)):
        return None
    return round(x + label.cx * roi.shape[1] / 408), round(y + label.cy * roi.shape[0] / 192)


def read_shop_observation(r: PendingReceipt, *, owner: Any, actor: Any, context: Any,
                          trace: PacketFastTrace, missing_quote=False) -> ShopObservation | None:
    """Reconcile a missing shop update using the unselected shelf, wallet and new bench slot."""
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img) or vis.is_rest_ui_ready_fast(img, k=actor.k) != (True, True)):
        return None
    trace.ocr_calls += 1
    with vis.same_frame_ocr(context, img):
        st = vis.read_state(context, img, read_shop=True, k=actor.k, read_covenants=False, read_hp=False)
        free_quote = (missing_quote and r.kind == "refresh" and st.theme == "closure"
                      and r.refresh_cost is None and r.free == 0 and r.frozen is False
                      and st.refresh_cost == 0 and st.free_refreshes > 0 and st.money == r.money
                      and st.level == r.level and not st.sold_shop_slots)
        if free_quote:
            from .refresh_recovery import same_button
            point = _closure_free_button(vis, context, img, st.free_refreshes)
            if not point or (st.refresh_button_center and not same_button(st.refresh_button_center, point)):
                return None
            st.refresh_button_center = point
        if (r.kind == "refresh" and st.theme == "closure" and st.money == r.money
                and (st.free_refreshes == r.free or free_quote) and st.level == r.level and st.is_rest_phase
                and st.shop_expanded and not st.is_battle and not st.is_ready
                and not st.is_question_round and not st.in_promo_pick and not st.shop_layout_conflict):
            if st.round_num is None:
                st.round_num = _closure_refresh_round(vis, context, img)
            if st.round_num == r.round:
                _closure_refresh_sold(vis, img, actor.k, st, r)
        if (not st.is_rest_phase or not st.shop_expanded or st.is_battle or st.is_ready
                # A complete "回合 ??" is parsed as (15, True). A lone "?" is
                # (None, True) and must not identify a round on its own.
                or st.in_promo_pick or st.round_num != r.round or (st.is_question_round and r.round != 15)
                or st.money is None
                or st.shop_layout_conflict or st.uncertain_shop_slots or st.level is None
                or vis.has_facing_prompt(context, img, include_sell=True, skip_mid_if_expanded=True)):
            return None
        if (r.kind == "refresh" and st.theme == "closure" and st.money == r.money
                and (st.free_refreshes == r.free or free_quote) and any(c.price is None for c in st.shop_cards.values())):
            prices = vis.closure_review_prices(context, img, actor.k, st.shop_cards)
            for slot, card in st.shop_cards.items():
                price = prices.get(slot)
                if price is None:
                    continue
                if card.price is not None and card.price != price:
                    return None
                card.price = price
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

    if free_quote:
        before = shelf(st)
        center = button(st, actor)
        if (not before or not center or before.sold or before.capacity != r.refresh_capacity
                or len(cards) != before.capacity or not same_shelf()):
            return None
        return ShopObservation(st.money, evidence, unchanged=True, refresh=before, center=center)
    same_credits = st.free_refreshes == r.free
    same_freeze = r.frozen is None or st.frozen == r.frozen
    if (st.level == r.level and st.money == r.money and same_credits and same_freeze and same_shelf()
            and (r.kind != "freeze" or r.frozen is not None)
            and (r.kind != "buy" or r.slot in offers)):
        if r.kind == "refresh":
            before = shelf(st)
            # Some packet versions omit the refresh quote and freeze state.
            # Only accept the ordinary one-gold quote if OCR also sees an
            # unfrozen shelf. The caller requires three identical full reads.
            quote = 0 if r.free else 1 if r.refresh_cost is None else r.refresh_cost
            if before and before.cost == quote and r.frozen is not True:
                return ShopObservation(st.money, evidence, unchanged=True, refresh=before, center=button(st, actor))
        return ShopObservation(st.money, evidence, unchanged=True)

    if r.kind == "upgrade":
        if (st.level == r.level + 1 and type(r.upgrade_cost) is int and r.upgrade_cost >= 0
                and st.money == r.money - r.upgrade_cost):
            return ShopObservation(st.money, evidence)
        return None
    if st.level != r.level:
        return None
    if r.kind == "refresh":
        paid = (not r.free and same_credits and type(r.refresh_cost) is int and r.refresh_cost > 0
                and st.money == r.money - r.refresh_cost)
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
        screen = vis.read_state(context, img, read_shop=True, k=actor.k, read_covenants=False)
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
    boss_rest: bool = False,
    on_detail: Callable[[Any], bool] | None = None,
) -> ReviewTarget | None:
    """A newly empty source requires verifying the added gear instead of repeating the drag."""
    if target.retry_equip_slot is None or not item:
        return target
    vis = owner.vision
    job = actor.ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if img is None or not img.size or img.shape[:2] != (actor.h, actor.w):
        return target
    if vis.has_detail_panel(img):
        # A full-target dialog also shows item details on the left. Reuse
        # this exact frame. Once a modal is seen, never re-drag the item.
        return None if on_detail is not None and on_detail(img) else target
    ready, expanded = vis.is_rest_ui_ready_fast(img, k=actor.k)
    if not ready:
        return target
    bench = vis.scan_bench_slots(img, shop_expanded=expanded, k=actor.k)
    gear = vis.scan_equip_slots(img, shop_expanded=expanded, k=actor.k,
                                boss_rest=boss_rest,
                                occupied_bench_slots={b.slot for b in bench if b.occupied})
    if not any(e.slot == target.retry_equip_slot and not e.occupied and not e.occluded for e in gear):
        return target
    return replace(target, completed=True, equips=tuple(sorted([*(target.equips or ()), item])),
                   empty_equip_slot=target.retry_equip_slot, retry_equip_slot=None)


def _checked_review_frame(
    *, owner: Any, actor: Any, context: Any, round_num: int, money: int, trace: PacketFastTrace,
    expected_expanded: bool | None, require_expanded: bool, allow_open: bool,
):
    """Only a confirmed closed drawer on a matching, unobstructed rest frame permits opening it."""
    vis, ctrl, k = owner.vision, actor.ctrl, actor.k
    job = ctrl.post_screencap().wait()
    img = job.get() if job.succeeded else None
    if (img is None or not img.size or img.shape[:2] != (actor.h, actor.w)
            or vis.has_detail_panel(img)):
        return None
    ready, expanded = vis.is_rest_ui_ready_fast(img, k=k)
    if not ready:
        return None
    with vis.same_frame_ocr(context, img):
        checked_toggle = (context is not None and pc_closure_camera(actor)
                          and vis.detect_shop_theme(img) == "closure")
        if checked_toggle:
            expanded = closure_drawer_observation(vis, context, img, expanded, trace)
        if expanded is None or (expected_expanded is not None and expanded != expected_expanded):
            return None
        need_open = not expanded and require_expanded
        if need_open and not allow_open:
            return None
        # Full controls-only mode reads the phase and round without a shop scan.
        trace.ocr_calls += 1
        phase = vis.read_state(context, img, read_shop=False, controls_only=True, k=k,
                               preserve_camera=not expanded)
        if (not phase.is_rest_phase or phase.is_battle or phase.is_ready or phase.in_promo_pick
                or (not expanded and vis.is_shop_expanded(context, img, k=k))
                or phase.round_num != round_num or vis.read_money(context, img, k=k) != money
                or vis.has_facing_prompt(context, img, include_sell=True)):
            return None
        if need_open:
            if ((not checked_toggle and vis.shop_toggle_expanded(context, img) is not False)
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
    boss_rest: bool = False, on_verified: Callable[[Any], None] | None = None,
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
            if not expanded or _occupied_endpoint(vis, img, k, target.position, target.vacant,
                                                   boss_rest=boss_rest) != target.position:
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
                    boss_rest=boss_rest,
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
        # The zoom changes every bench coordinate. Always recapture instead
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
        # Scanning the shelf or the source slot recalculates the viewport.
        # R14/R15 can lack a red boss bar, so recheck the gate on this frame.
        if boss_rest:
            owner.geo.confirm_boss_rest_camera(image, shop_expanded=expanded)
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
        retry_blank_operator=target.vacant is not None and owner._is_force_continue(),
    )
    if not (result and result.panel_opened is True and result.kind == "operator"
            and result.name == target.name and result.confidence >= 0.85):
        return False
    if target.equips is not None and tuple(sorted(result.equips or ())) != target.equips:
        return False
    # The detail reader dismisses the panel. Never resume while it is still visible.
    if checked_frame(expanded) is None:
        return False
    if on_verified is not None:
        on_verified(result)
    return True
