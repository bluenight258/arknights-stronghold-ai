"""Correlate an input with a fresh acknowledgement or its observable effect.

Packet seq numbers order local ingestion, not game commands. The packet bridge
holds its lock from dispatch through verification. Keep only the small set of
pre-input values needed to validate this action and decide whether retry is safe.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .packet_capture import PacketEvent
    from .packet_fast import PacketMatchState
    from .packet_layout import LayoutProbe, LayoutStep
    from .packet_ocr_review import ShopObservation

Cell = tuple[int, int]
_ALIASES = {"offer": "buy", "level": "upgrade", "field": "layout", "deploy": "layout",
            "move": "layout", "reposition": "layout", "recall": "bench"}
_SYNC = {"action_ack", "board_sync", "shop_sync", "bench_sync", "equip_sync", "round_sync"}


def _rule_name(unit: dict) -> str | None:
    # Mechanics such as Ethan's leave reward use the original slot. The
    # receipt still checks the display name independently.
    if unit.get("is_stand_in") is True:
        return unit.get("canonical_name")
    return unit.get("name")


def _matches_acquisition_gift(operator: str | None, expected: str | None, observed: str | None) -> bool:
    """普通招募赠品。同盟约不代表能赠送同一种道具。"""
    if not expected or not observed:
        return False
    if observed == expected:
        return True
    # env.ACQUIRE_EQUIP_BY_OP records the default, not every random outcome.
    if operator == "承曦格雷伊":
        return observed in ("灵巧涡轮手套", "随身身份牌")
    if operator == "凯瑟琳":
        from env import SPECIAL_VICTORIA_HAMMERS
        return observed in SPECIAL_VICTORIA_HAMMERS
    return False


def _same_slot_identity(before: dict, after: dict) -> bool:
    if before.get("is_stand_in") is True and "is_stand_in" in after:
        return bool(after["is_stand_in"] is True and _rule_name(before)
                    and _rule_name(before) == _rule_name(after))
    return True


def _owner_summon(row: dict, uid: int, owner: str) -> bool:
    """A protocol f=3 token references its operator's id, never another operator."""
    return bool(owner and row.get("is_summon") is True
                and row.get("name") == f"{owner}·召唤物"
                and row.get("owner_entity_id", uid) == uid
                and not row.get("removed") and row.get("occupied") is not False
                and not row.get("elite") and not row.get("equips") and not row.get("equip_items"))


def _inventory_count(payload: dict, uid: int, deployed_owner: str = "") -> int:
    # Only an identified operator on the board can own summon aliases. Never
    # excuse a second operator, an item id collision or an anonymous token.
    return sum(1 for key in ("units", "bench", "equip_bag")
               for row in payload.get(key) or ()
               if isinstance(row, dict) and row.get("entity_id") == uid
               and (key == "equip_bag" or not _owner_summon(row, uid, deployed_owner)))


class PendingReceipt:
    def __init__(self, state: PacketMatchState, kind: str, *, slot: int | None = None,
                 origin: Cell | None = None, target: Cell | None = None,
                 facing: str = "", name: str = "", recipient: int | Cell | None = None):
        self.kind = _ALIASES.get(kind, kind)
        self.slot = slot
        self.origin, self.target = origin, target
        self.name, self.facing = name, facing.lower()
        self.recipient = recipient  # Equip destination; distinct from a layout's facing target.
        self.epoch, self.round = state.match_epoch, state.round_num
        self.boss_rest = bool(getattr(state, "is_coop_mode", False) and self.round in (14, 15))
        self.seat = getattr(state, "my_seat", None)
        self.promo, self.money = state.in_promo_pick, state.money
        self.free, self.frozen, self.level = state.free_refreshes, state.frozen, state.level
        # PacketMatchState replaces records instead of mutating them in place.
        self.shop = state.shop_cards.copy()
        self.board = state.board_units.copy()
        self.bench = state.bench_units.copy()
        moving = self.kind in ("layout", "bench")
        self.bench_entity_ids = (getattr(state, "bench_entity_ids", {}).copy()
                                 if moving or self.kind in ("sell", "equip") else {})
        self.board_entity_ids = getattr(state, "board_entity_ids", {}).copy() if moving else {}
        self.summons = getattr(state, "summon_board_cells", {}).copy() if moving else {}
        self.client_layout_seen = False
        self.client_positions: dict[str, list] = {}
        self.detail_closed = False
        self.next_layout_step: LayoutStep | None = None
        self.layout_probe: LayoutProbe | None = None
        self.recruit_gifts: dict[str, str] = {}
        self.bag = state.equip_bag.copy()
        self.equip_entity_ids = (getattr(state, "equip_entity_ids", {}).copy()
                                 if self.kind == "equip" else {})
        self.last_event = "无"
        self.grip: tuple[int, int] | None = None
        self.shop_expanded: bool | None = None
        self.rejected = False
        self.refresh_cost = state.refresh_cost
        self.upgrade_cost = state.upgrade_cost
        self.verified_unchanged = False
        # A passive early read belongs only to this roll, never to the next action.
        self.refresh_preview: tuple[float, ShopObservation] | None = None
        self.confirm_sent = False
        self.aim_sent = False
        self.replacement_closed = False

    def interrupted(self, state: PacketMatchState) -> bool:
        if (state.match_epoch, state.round_num) != (self.epoch, self.round):
            return True
        if self.seat is not None and state.my_seat != self.seat:
            return True
        return self.kind != "ready" and (state.is_battle or state.is_ready or
                                         not (state.is_rest_phase or state.in_promo_pick))

    def matches(self, event: PacketEvent, state: PacketMatchState) -> bool:
        p = event.payload or {}
        ack = event.kind == "action_ack"
        action = str(p.get("action") or p.get("acked_action") or p.get("kind") or "").strip().lower()
        action = _ALIASES.get(action, action)
        self.last_event = event.kind + ("/" + action if ack and action else "")
        if p.get("source_msg") == 327:
            if self.kind in ("layout", "bench"):
                self.client_layout_seen = True
                for key in ("units", "bench"):
                    if isinstance(p.get(key), list):
                        self.client_positions[key] = p[key]
            return False
        if p.get("source_msg") == 328 and (
            self.kind not in ("", "layout", "bench") or p.get("layout_observed") is False
        ):
            return False
        if self.seat is not None and (
            state.my_seat != self.seat
            or p.get("seat", self.seat) != self.seat
            or p.get("my_seat", self.seat) != self.seat
        ):
            return False
        if self.kind == "ready" and event.kind == "battle_start":
            return True
        if event.kind not in _SYNC:
            return False
        typed = ack and action not in ("", "receipt", "command")
        if typed and self.kind and action != self.kind:
            if (self.kind, action) not in {("bench", "layout"), ("sell_equip", "sell")}:
                return False
        if ack and self.slot is not None and p.get("slot") is not None and str(p["slot"]) != str(self.slot):
            return False
        if ack and (p.get("ok") is False or p.get("success") is False or p.get("error")):
            self.rejected = True
            return False
        if self.layout_probe is not None:
            return self.layout_probe.matches(self, event, state)
        if self.kind == "ready":
            return state.is_ready or state.is_battle or (typed and "is_ready" not in p)
        if self.kind == "layout":
            if not state.roster_known:
                return False
            if "units" not in p:
                # Some adapters only supply a typed acknowledgement. If a
                # position is supplied, it must agree even on this short form.
                return typed and self._target_matches(p)
            unit = state.board_units.get(self.target)
            if not unit or (self.name and unit["name"] != self.name):
                return False
            source = self.board.get(self.origin) if self.origin is not None else self.bench.get(self.slot)
            if source:
                if not _same_slot_identity(source, unit):
                    return False
                if bool(unit.get("elite", False)) != bool(source.get("elite", False)):
                    return False
                if (unit.get("equip_items") or []) != (source.get("equip_items") or []):
                    return False
            if self.origin is not None and self.origin in self.board_entity_ids:
                uid = self.board_entity_ids[self.origin]
                if state.board_entity_ids.get(self.target) != uid:
                    return False
            if self.facing and unit["facing"] != self.facing:
                return False
            if self.origin is not None and self.origin != self.target and self.origin in state.board_units:
                return False
            if self.slot is not None and self.origin is None:
                expected_uid = self.bench_entity_ids.get(self.slot)
                if "bench" in p:
                    if expected_uid is not None and state.bench_entity_ids:
                        # Deploying a summoner can immediately fill the vacated
                        # bench slot with a device bearing the same owner id.
                        # Require a complete, unique board identity in this event.
                        for slot, uid in state.bench_entity_ids.items():
                            if uid != expected_uid:
                                continue
                            token = state.bench_units.get(slot) or {}
                            raw = [row for row in p.get("bench") or ()
                                   if isinstance(row, dict) and row.get("slot") == slot]
                            if (not _owner_summon(token, uid, unit["name"])
                                    or len(raw) != 1 or raw[0].get("entity_id") != uid
                                    or not _owner_summon(raw[0], uid, unit["name"])
                                    or self.inventory_id(event, "units", self.target, unit) != uid):
                                return False
                    elif self.slot in state.bench_units:
                        return False
                if expected_uid is not None:
                    raw_units = p.get("units") or ()
                    tgt_rows = [
                        v for v in raw_units
                        if isinstance(v, dict)
                        and ((v.get("col"), v.get("row")) == self.target
                             or (isinstance(v.get("cell"), (tuple, list)) and tuple(v["cell"]) == self.target))
                        and not v.get("removed") and not v.get("is_summon")
                    ]
                    if any("entity_id" in v for v in tgt_rows):
                        if len(tgt_rows) != 1:
                            return False
                        obj = tgt_rows[0]
                        if obj.get("entity_id") != expected_uid:
                            return False
                        if _inventory_count(p, expected_uid, unit["name"]) != 1:
                            return False
                        if isinstance(obj.get("equip_items"), list) and isinstance(obj.get("elite"), bool):
                            if self.inventory_id(event, "units", self.target, unit) != expected_uid:
                                return False
            return self.board.get(self.target) != unit
        if self.kind == "bench":
            if self.origin in self.board_entity_ids and "bench" in p:
                uid = self.board_entity_ids[self.origin]
                return (self.origin not in state.board_units and uid not in state.board_entity_ids.values()
                        and any(eid == uid and not state.bench_units[slot].get("is_summon")
                                for slot, eid in state.bench_entity_ids.items()))
            if "units" in p:
                return self.origin in self.board and self.origin not in state.board_units
            return typed or ("bench" in p and any(
                u.get("name") == self.name and self.bench.get(i) != u
                and _same_slot_identity(self.board.get(self.origin, {}), u)
                for i, u in state.bench_units.items()))
        if self.kind == "buy":
            before = self.shop.get(self.slot)
            after = state.shop_cards.get(self.slot)
            received = self.bench != state.bench_units or self.bag != state.equip_bag
            paid = self.money is not None and state.money is not None and state.money < self.money
            if (self.promo and len(self.shop) in (5, 6) and before
                    and before.get("kind") == "equipment" and before.get("price") == 0):
                # 领取精锐券第一件后仍有五件。只认有对应交易证据的新货架，
                # 不能因动画清空、原包重发、切到下一页就再点旧卡位。
                if ("shop_cards" not in p or self.shop == state.shop_cards or before.get("bought")
                        or not before.get("name") or (self.name and self.name != before["name"])
                        or self.money != state.money or self.interrupted(state)):
                    return False
                if not (typed or received) or (not state.shop_cards and not (typed and received)):
                    return False
                if state.in_promo_pick:
                    return (len(self.shop) == 6 and len(state.shop_cards) == 5
                            and (after != before or (typed and received)))
                return True
            if "shop_cards" in p:
                # A disappearing shelf alone can be an animation or a partial
                # snapshot. Require a sale in this slot or a separate effect.
                if not before or before.get("bought"):
                    return False
                if after and after.get("bought"):
                    return True
                if self.promo != state.in_promo_pick:
                    return True
                if after != before:
                    return paid or received or (self.promo and bool(after))
                # Two successive free picks may contain the same card.
                return typed and received and (self.promo or paid)
            return typed or (self.promo and not state.in_promo_pick)
        if self.kind == "refresh":
            if "shop_cards" in p:
                changed = any(c.get("name") and not c.get("bought") and self.shop.get(i) != c
                              for i, c in state.shop_cards.items())
                return changed or (typed and (self.money != state.money or self.free != state.free_refreshes))
            return typed
        if self.kind == "freeze":
            return state.frozen != self.frozen if "frozen" in p else typed
        if self.kind == "upgrade":
            if "level" in p:
                return self.level is not None and state.level is not None and state.level > self.level
            return typed
        if self.kind == "sell" and self.origin is not None:
            return (self.origin in self.board and self.origin not in state.board_units) if "units" in p else typed
        if self.kind == "sell":
            if "bench" not in p:
                return typed
            if self.slot in self.bench and self.slot not in state.bench_units:
                return True
            # 伊桑的离场奖励可以在同一帧填回原位。只接受完整的本席快照、
            # 金币恰好 +1，且所有库存变动都能由原位回填或这次回填引发的合成解释。
            if (event.kind != "round_sync" or p.get("source_msg") != 306
                    or self.seat is None or self.seat != state.my_seat or p.get("seat") != self.seat
                    or self.round is None or p.get("round_num") != self.round
                    or p.get("my_seat", self.seat) != self.seat or p.get("incremental")
                    or state.is_spectating or state.decision_active
                    or not all(isinstance(p.get(key), list) for key in ("units", "shop_cards", "equip_bag", "bench"))
                    or self.rejected or self.interrupted(state) or self.promo
                    or not state.roster_known or self.money is None or state.money is None
                    or state.money != self.money + 1 or p.get("money") != state.money
                    or self.level != state.level or self.frozen != state.frozen
                    or self.board != state.board_units):
                return False
            if state.in_promo_pick:
                return self.bag == state.equip_bag and self._ethan_promotion_confirmed(event, state)
            if self.shop != state.shop_cards or self.bench.keys() != state.bench_units.keys():
                return False
            old = self.bench.get(self.slot) or {}
            new = state.bench_units.get(self.slot) or {}
            has_gift = self.bag != state.equip_bag
            if has_gift and not self._ethan_gift_confirmed(event, state, old, new):
                return False
            if has_gift or set(self.bench) != set(range(10)):
                # 整备区未满时，额外要求实机实体编号逐槽佐证，仅原位换成新实体。
                # 缺失编号或存在其他变动，仍交给点击查名复核。
                before = self.bench_entity_ids
                after = getattr(state, "bench_entity_ids", {})
                if (self.slot not in before or before.keys() != self.bench.keys()
                        or after.keys() != before.keys() or len(set(before.values())) != len(before)
                        or after[self.slot] in before.values() or new.get("equips")
                        or any(before[i] != after[i] for i in before if i != self.slot)):
                    return False
            return bool(
                _rule_name(old) == "伊桑" and not old.get("is_summon") and not old.get("equips")
                and new.get("name") and not new.get("is_summon") and new["name"] != old["name"]
                and all(self.bench[i] == state.bench_units[i] for i in self.bench if i != self.slot)
            )
        if self.kind in ("equip", "sell_equip"):
            # A typed equip may refer to an item discovered by the seat before
            # the first received inventory snapshot. A delta alone needs a removal.
            if "equip_bag" in p:
                if self.kind == "equip" and self.slot in state.equip_bag:
                    if self.bag.get(self.slot, {}).get("name") == "盟约之币":
                        return self._coin_refill(event, state)
                    if self.bag.get(self.slot, {}).get("name") == "简易通讯机":
                        return self._communicator_refill(event, state)
                    return (self._mimic_promotion_confirmed(state)
                            or self._equipped_with_refill(event, state))
                return self.slot not in state.equip_bag and (typed or self.slot in self.bag)
            return typed
        return typed

    def _ethan_gift_confirmed(self, event, state, old, new) -> bool:
        """伊桑离场补回的干员可以同时送装备。只认本席同帧新增的一件对应赠品。"""
        from env import ACQUIRE_EQUIP_BY_OP

        p = event.payload
        item = ACQUIRE_EQUIP_BY_OP.get(_rule_name(new))
        added = state.equip_bag.keys() - self.bag.keys()
        if (not item or not state.is_coop_mode or p.get("my_seat") != self.seat
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.is_rest_phase or state.is_question_round
                or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                or p.get("unknown_ids") or p.get("error") or p.get("ok") is False or p.get("success") is False
                or self.free != state.free_refreshes or p.get("level") != self.level
                or old.get("elite") or old.get("equip_items") or new.get("elite") or new.get("equip_items")
                or len(added) != 1 or any(state.equip_bag.get(i) != v for i, v in self.bag.items())
                or any(len(p[key]) != len(rows) for key, rows in (
                    ("units", state.board_units), ("bench", state.bench_units),
                    ("shop_cards", state.shop_cards), ("equip_bag", state.equip_bag)))):
            return False
        slot = added.pop()
        gift = state.equip_bag[slot]
        uid = self.inventory_id(event, "equip_bag", slot, gift)
        recruit = self.inventory_id(event, "bench", self.slot, new)
        return bool(_matches_acquisition_gift(_rule_name(new), item, gift["name"])
                    and gift["elite"] is False and uid and recruit
                    and uid not in self.bench_entity_ids.values()
                    and recruit == state.bench_entity_ids.get(self.slot))

    def _ethan_promotion_confirmed(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """伊桑离场送出的第三张牌可直接合成，精英占回原槽并弹出免费三选一。"""
        p = event.payload
        if (not state.is_coop_mode or not state.is_rest_phase or p.get("my_seat") != self.seat
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or p.get("in_promo_pick") is not True
                or p.get("unknown_ids") or p.get("error") or p.get("ok") is False
                or p.get("success") is False or p.get("level") != self.level
                or self.free != state.free_refreshes or p.get("is_decision_phase")
                or p.get("is_ready") or p.get("is_battle")):
            return False
        old = self.bench.get(self.slot, {})
        elite = state.bench_units.get(self.slot, {})
        consumed = self.bench.keys() - state.bench_units.keys()
        name = elite.get("name")
        copies = [self.bench[i] for i in consumed]
        if (_rule_name(old) != "伊桑" or not name or _rule_name(elite) == "伊桑" or not elite.get("elite")
                or len(copies) != 2 or any(u.get("name") != name or _rule_name(u) != _rule_name(elite)
                                            for u in copies)
                or any(u.get("elite") for u in (old, *copies))
                or any(u.get("is_summon") or u.get("equips") or u.get("equip_items")
                       for u in (old, elite, *copies))):
            return False
        before, after = self.bench_entity_ids, state.bench_entity_ids
        if (before.keys() != self.bench.keys() or after.keys() != state.bench_units.keys()
                or after.keys() - before.keys() or len(set(before.values())) != len(before)
                or any(type(uid) is not int or uid <= 0 for uid in before.values())
                or self.slot not in after or after[self.slot] in before.values()
                or len(p["bench"]) != len(after)
                or self.inventory_id(event, "bench", self.slot, elite) != after[self.slot]
                or any(before[i] != after[i] or self.bench[i] != state.bench_units[i]
                       for i in after if i != self.slot)):
            return False
        offers = p["shop_cards"]
        return (len(offers) == len(state.shop_cards) == 3
                and all(isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"]
                        and c.get("kind") == "operator" and not c.get("bought") and not c.get("uncertain")
                        and type(c.get("price")) is int and c["price"] == 0
                        and type(c.get("slot")) is int for c in offers)
                and {c["slot"] for c in offers} == state.shop_cards.keys()
                and len({c["name"] for c in offers}) == 3
                and all(state.shop_cards[c["slot"]].get("name") == c["name"] for c in offers))

    def _equipped_with_refill(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """穿戴触发的奖励可能立即补回原槽。必须核对本席完整快照中接收者的新增装备。"""
        p = event.payload
        if (event.kind != "round_sync" or p.get("source_msg") != 306
                or not self.round or p.get("round_num") != self.round or self.interrupted(state)
                or self.seat is None or self.seat != state.my_seat or p.get("seat") != self.seat
                or p.get("my_seat", self.seat) != self.seat or p.get("incremental")
                or not all(isinstance(p.get(k), list) for k in ("units", "bench", "equip_bag"))
                or self.rejected or self.promo or state.in_promo_pick or not state.roster_known
                or state.is_spectating or state.decision_active or self.money != state.money
                or self.level != state.level or self.shop != state.shop_cards
                or self.bag.keys() != state.equip_bag.keys()
                or any(it != state.equip_bag[i] for i, it in self.bag.items() if i != self.slot)):
            return False
        item = self.bag.get(self.slot) or {}
        replacement = state.equip_bag.get(self.slot) or {}
        name = item.get("name")
        if not name or not replacement.get("name") or replacement["name"] == name:
            return False
        if isinstance(self.recipient, tuple):
            before, after = self.board, state.board_units
            recipients = [u for u in p["units"] if isinstance(u, dict)
                          and (u.get("col"), u.get("row")) == self.recipient]
            if self.bench != state.bench_units:
                return False
        else:
            before, after = self.bench, state.bench_units
            recipients = [u for u in p["bench"] if isinstance(u, dict) and u.get("slot") == self.recipient]
            if self.board != state.board_units:
                return False
        old = before.get(self.recipient) or {}
        new = after.get(self.recipient) or {}
        if (not old.get("name") or old.get("is_summon") or not new
                or before.keys() != after.keys()
                or any(u != after[i] for i, u in before.items() if i != self.recipient)):
            return False
        # Do not accept another target, a merge, or an equipment swap.
        expected = {**old, "equips": [*(old.get("equips") or []), name],
                    "equip_items": [*(old.get("equip_items") or []),
                                    {"name": name, "elite": bool(item.get("elite"))}]}
        # The state adapter normalizes either list into both fields. Require
        # independent agreement in the original frame before skipping OCR.
        return (new == expected and len(recipients) == 1
                and recipients[0].get("equips") == expected["equips"]
                and recipients[0].get("equip_items") == expected["equip_items"])

    def _mimic_promotion_confirmed(self, state: PacketMatchState) -> bool:
        """拟态物质触发三合一时，新装备可在同一份 306 里补回原槽。"""
        item = self.bag.get(self.slot, {}).get("name")
        if (item != "拟态物质" or self.promo or not state.in_promo_pick
                or self.interrupted(state) or self.rejected):
            return False
        replacement = state.equip_bag.get(self.slot, {}).get("name")
        if not replacement or replacement == item:
            return False
        if sum(b.get("name") == item for b in state.equip_bag.values()) >= sum(
            b.get("name") == item for b in self.bag.values()
        ):
            return False
        source = self.board if isinstance(self.recipient, tuple) else self.bench
        target = source.get(self.recipient) or {}
        name = target.get("name")
        if not name or target.get("elite") or target.get("is_summon"):
            return False

        # 场上或整备区的任一同名副本都可能成为合并后的精锐。
        def counts(board, bench):
            units = [u for u in (*board.values(), *bench.values())
                     if u.get("name") == name and not u.get("is_summon")]
            elite = sum(bool(u.get("elite")) for u in units)
            return len(units) - elite, elite

        normal, elite = counts(self.board, self.bench)
        new_normal, new_elite = counts(state.board_units, state.bench_units)
        return normal - new_normal == 2 and new_elite - elite == 1

    @classmethod
    def for_equip(cls, state: PacketMatchState, slot: int, recipient: int | Cell, brain) -> PendingReceipt:
        """只为普通通讯机保存本次目标第一盟约内、当前等级可招募的赠装干员。"""
        receipt = cls(state, "equip", slot=slot, recipient=recipient)
        item = receipt.bag.get(slot) or {}
        if (item.get("name") != "简易通讯机" or item.get("elite") is not False
                or not state.is_coop_mode or not state.roster_known or not state.is_rest_phase
                or state.is_spectating or state.decision_active or state.is_ready or state.is_battle
                or not receipt.level or receipt.promo or state.is_question_round):
            return receipt
        board = isinstance(recipient, tuple)
        target = (receipt.board if board else receipt.bench).get(recipient) or {}
        if not target.get("name") or target.get("is_summon") or (board and recipient in state.summon_board_cells):
            return receipt
        catalog = getattr(getattr(brain, "env", None), "catalog", None)
        operators = getattr(catalog, "operators", None) or {}
        bonds = getattr(operators.get(_rule_name(target)), "all_covenants", ())
        if not bonds:
            return receipt
        from env import ACQUIRE_EQUIP_BY_OP

        for name, gift in ACQUIRE_EQUIP_BY_OP.items():
            spec = operators.get(name)
            if spec is not None and spec.tier <= receipt.level and bonds[0] in spec.all_covenants:
                receipt.recruit_gifts[name] = gift
        return receipt

    def _refill_snapshot(self, event: PacketEvent, state: PacketMatchState, *, gold_delta: int) -> bool:
        """Require an unambiguous full personal 306. Only the consumed bag slot may change."""
        p = event.payload
        if (event.kind != "round_sync" or p.get("source_msg") != 306
                or self.rejected or self.interrupted(state) or p.get("incremental") or p.get("error")
                or p.get("unknown_ids") or p.get("ok") is False or p.get("success") is False
                or not self.seat or not (self.seat == state.my_seat == p.get("seat") == p.get("my_seat"))
                or not self.round or p.get("round_num") != self.round or not state.is_coop_mode
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.roster_known or self.promo or state.in_promo_pick
                or p.get("is_ready") or p.get("is_battle") or p.get("in_promo_pick") or p.get("is_question_round")
                or state.is_spectating or state.decision_active or p.get("is_decision_phase") or state.is_question_round
                or type(self.money) is not int or not (self.money + gold_delta == state.money == p.get("money"))
                or not (self.level == state.level == p.get("level"))
                or self.free != state.free_refreshes or self.frozen != state.frozen
                or self.shop != state.shop_cards or self.board != state.board_units
                or self.bag.keys() != state.equip_bag.keys()
                or any(it != state.equip_bag[i] for i, it in self.bag.items() if i != self.slot)):
            return False
        # Normalization can otherwise collapse duplicate slots.
        for key, slots in (("bench", state.bench_units), ("equip_bag", state.equip_bag),
                           ("units", state.board_units), ("shop_cards", state.shop_cards)):
            rows = p.get(key)
            if not isinstance(rows, list) or len(rows) != len(slots):
                return False
        return True

    def _coin_refill(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """满包使用盟约之币时，未显示的道具会被补入原格。余额变化不足以单独确认。"""
        item = self.bag.get(self.slot) or {}
        before, after = self.equip_entity_ids, state.equip_entity_ids
        removed = event.payload.get("removed_unbound_item_id")
        if (item.get("name") != "盟约之币" or item.get("elite") is not False
                or type(removed) is not int or removed != before.get(self.slot)
                or not self._refill_snapshot(event, state, gold_delta=1)
                or self.bench != state.bench_units or self.bench_entity_ids != state.bench_entity_ids
                or len(self.bag) != 5 or before.keys() != self.bag.keys() or after.keys() != before.keys()
                or len(set(before.values())) != 5 or after[self.slot] in before.values()
                or any(before[i] != after[i] for i in before if i != self.slot)):
            return False
        board = isinstance(self.recipient, tuple)
        target = (self.board if board else self.bench).get(self.recipient) or {}
        if not target.get("name") or target.get("is_summon") or (board and self.recipient in state.summon_board_cells):
            return False
        return all(self.inventory_id(event, "equip_bag", i, row) == after[i]
                   for i, row in state.equip_bag.items())

    def _communicator_refill(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """通讯机招募后，干员赠送的装备可立即占回原格。只认本席同一份完整 306。"""
        if not self.recruit_gifts or not self._refill_snapshot(event, state, gold_delta=0):
            return False
        added = state.bench_units.keys() - self.bench.keys()
        before, after = self.bench_entity_ids, state.bench_entity_ids
        if (len(added) != 1 or before.keys() != self.bench.keys() or after.keys() != state.bench_units.keys()
                or len(set(after.values())) != len(after)
                or any(state.bench_units.get(i) != u or after.get(i) != before[i] for i, u in self.bench.items())):
            return False
        recruit = state.bench_units[added.pop()]
        gift = self.recruit_gifts.get(_rule_name(recruit))
        replacement = state.equip_bag[self.slot]
        return bool(gift and not recruit.get("elite") and not recruit.get("is_summon")
                    and not recruit.get("equip_items") and not recruit.get("equips")
                    and _matches_acquisition_gift(_rule_name(recruit), gift, replacement.get("name"))
                    and replacement.get("elite") is False)

    def _target_matches(self, p: dict) -> bool:
        cell = p.get("cell")
        if cell is None and ("col" in p or "row" in p):
            cell = (p.get("col"), p.get("row"))
        if cell is not None and (not isinstance(cell, (tuple, list)) or tuple(cell) != self.target):
            return False
        return ((not self.name or not p.get("name") or p["name"] == self.name)
                and (not self.facing or not p.get("facing") or p["facing"] == self.facing))

    @staticmethod
    def inventory_id(event: PacketEvent | None, group: str, position, expected: dict) -> int | None:
        """Unique personal instance at this exact position. Names alone are not sufficient."""
        if event is None:
            return None
        p = event.payload or {}
        rows = p.get(group) or ()
        matches = [v for v in rows if isinstance(v, dict)
                   and ((v.get("col"), v.get("row")) if group == "units" else v.get("slot")) == position]
        if len(matches) != 1:
            return None
        obj = matches[0]
        uid = obj.get("entity_id")
        if (type(uid) is not int or uid <= 0 or obj.get("removed") or obj.get("is_summon")
                or obj.get("occupied") is False or not expected.get("name")
                or not _same_slot_identity(expected, obj)
                or obj.get("name") != expected["name"] or obj.get("elite") is not expected.get("elite", False)
                or (group != "equip_bag" and (not isinstance(obj.get("equip_items"), list)
                                              or obj["equip_items"] != expected.get("equip_items")))):
            return None
        owner = obj["name"] if group == "units" else ""
        return uid if _inventory_count(p, uid, owner) == 1 else None

    def closed_equipment_ids(
        self, event: PacketEvent | None, state: PacketMatchState,
    ) -> tuple[int, int] | None:
        """Identify an unchanged item and its full recipient in a personal inventory."""
        if (not self.replacement_closed or self.kind != "equip" or self.slot is None
                or self.recipient is None or event is None or event.seq != state.last_seq
                or event.kind not in ("round_sync", "action_ack") or self.interrupted(state)
                or self.rejected or self.promo or not state.is_coop_mode or self.seat is None
                or state.my_seat != self.seat or state.is_spectating or not state.roster_known
                or state.in_promo_pick or state.decision_active or state.is_question_round):
            return None
        p = event.payload or {}
        if (p.get("source_msg") not in (306, 354) or p.get("round_num") != self.round
                or p.get("seat") != self.seat or p.get("my_seat") != self.seat
                or p.get("incremental") or p.get("error") or p.get("success") is False or p.get("ok") is False
                or p.get("roster_known") is not True or p.get("inventory_observed") is not True
                or p.get("in_promo_pick") or p.get("is_question_round") or p.get("is_decision_phase")
                or p.get("is_rest_phase") is not True or p.get("is_battle") or p.get("is_ready")
                or not all(isinstance(p.get(k), list) for k in ("units", "bench", "equip_bag", "shop_cards"))):
            return None

        from .alphaark_policy import equip_capacity
        board = isinstance(self.recipient, tuple)
        unit = (self.board if board else self.bench).get(self.recipient)
        item = self.bag.get(self.slot)
        if (not item or not unit or not unit.get("name") or not item.get("name")
                or unit.get("is_summon") or item != state.equip_bag.get(self.slot)
                or unit != (state.board_units if board else state.bench_units).get(self.recipient)
                or len(unit.get("equip_items") or ()) != equip_capacity(unit["name"])):
            return None

        src = self.inventory_id(event, "equip_bag", self.slot, item)
        dst = self.inventory_id(event, "units" if board else "bench", self.recipient, unit)
        return (src, dst) if src and dst else None

    def can_retry(self, state: PacketMatchState) -> bool:
        if self.rejected or self.interrupted(state) or self.promo != state.in_promo_pick:
            return False
        if self.layout_probe is not None or self.client_layout_seen:
            return False  # 已有移动提交或第二步结果未明，禁止重复拖原来的格子。
        if self.kind in ("freeze", "refresh"):
            # Replaying a toggle can undo it. A second roll can spend gold twice.
            return False
        if self.kind == "layout":
            if self.origin is not None or self.slot is not None:
                source = self.board.get(self.origin) if self.origin is not None else self.bench.get(self.slot)
                if not source or (self.name and source.get("name") != self.name):
                    return False
            if self.target != self.origin and self.target in state.board_units:
                return False
            return (state.roster_known and self.board == state.board_units
                    and self.bench == state.bench_units and self.target not in state.summon_board_cells)
        if self.kind == "buy":
            card = state.shop_cards.get(self.slot)
            return (bool(card) and not card.get("bought") and self.money == state.money
                    and self.shop == state.shop_cards and self.bench == state.bench_units and self.bag == state.equip_bag)
        return (self.money == state.money and self.level == state.level and self.bag == state.equip_bag
                and self.bench == state.bench_units and self.board == state.board_units)

    def describe(self, state: PacketMatchState) -> str:
        info = f"动作={self.kind or '未指定'} 最近事件={self.last_event}"
        if self.slot is not None:
            info += f" 槽位=#{self.slot}"
        if self.kind == "layout" and self.slot is not None:
            before = self.bench.get(self.slot) or {}
            after = state.bench_units.get(self.slot) or {}
            info += f" 整备={before.get('name', '空')}→{after.get('name', '空')}"
            if self.shop_expanded is not None:
                info += f" 首次商店={'展开' if self.shop_expanded else '收起'} 首次抓取点={self.grip or '默认'}"
        if self.target is not None:
            unit = state.board_units.get(self.target) or {}
            info += f" 目标={self.target} 预期={self.name or '-'}/{self.facing or '-'}"
            info += f" 实际={unit.get('name', '空')}/{unit.get('facing', '-')}"
        return info
