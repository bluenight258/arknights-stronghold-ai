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

Cell = tuple[int, int]
_ALIASES = {"offer": "buy", "level": "upgrade", "field": "layout", "deploy": "layout",
            "move": "layout", "reposition": "layout", "recall": "bench"}
_SYNC = {"action_ack", "board_sync", "shop_sync", "bench_sync", "equip_sync", "round_sync"}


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
        self.promo, self.money = state.in_promo_pick, state.money
        self.free, self.frozen, self.level = state.free_refreshes, state.frozen, state.level
        # PacketMatchState replaces records instead of mutating them in place.
        self.shop = state.shop_cards.copy()
        self.board = state.board_units.copy()
        self.bench = state.bench_units.copy()
        self.bag = state.equip_bag.copy()
        self.last_event = "无"
        self.grip: tuple[int, int] | None = None
        self.shop_expanded: bool | None = None
        self.rejected = False
        self.refresh_cost = state.refresh_cost
        self.upgrade_cost = state.upgrade_cost
        self.verified_unchanged = False

    def interrupted(self, state: PacketMatchState) -> bool:
        if (state.match_epoch, state.round_num) != (self.epoch, self.round):
            return True
        return self.kind != "ready" and (state.is_battle or state.is_ready or
                                         not (state.is_rest_phase or state.in_promo_pick))

    def matches(self, event: PacketEvent, state: PacketMatchState) -> bool:
        p = event.payload or {}
        if p.get("source_dir") == "c2s" or p.get("source_msg") == 327:
            return False
        ack = event.kind == "action_ack"
        action = str(p.get("action") or p.get("acked_action") or p.get("kind") or "").strip().lower()
        action = _ALIASES.get(action, action)
        self.last_event = event.kind + ("/" + action if ack and action else "")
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
            if self.facing and unit["facing"] != self.facing:
                return False
            if self.origin and self.origin != self.target and self.origin in state.board_units:
                return False
            return self.board.get(self.target) != unit
        if self.kind == "bench":
            if "units" in p:
                return self.origin in self.board and self.origin not in state.board_units
            return typed or ("bench" in p and any(
                u.get("name") == self.name and self.bench.get(i) != u for i, u in state.bench_units.items()))
        if self.kind == "buy":
            before = self.shop.get(self.slot)
            after = state.shop_cards.get(self.slot)
            received = (
                self.bench != state.bench_units
                or self.bag != state.equip_bag
                or self.board != state.board_units
            )
            paid = self.money is not None and state.money is not None and state.money < self.money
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
            return (self.slot in self.bench and self.slot not in state.bench_units) if "bench" in p else typed
        if self.kind in ("equip", "sell_equip"):
            # A typed equip may refer to an item discovered by the seat before
            # the first received inventory snapshot. A delta alone needs a removal.
            if "equip_bag" in p:
                if self.kind == "equip" and self.slot in state.equip_bag:
                    return self._mimic_promotion_confirmed(state)
                return self.slot not in state.equip_bag and (typed or self.slot in self.bag)
            return typed
        return typed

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

    def _target_matches(self, p: dict) -> bool:
        cell = p.get("cell")
        if cell is None and ("col" in p or "row" in p):
            cell = (p.get("col"), p.get("row"))
        if cell is not None and (not isinstance(cell, (tuple, list)) or tuple(cell) != self.target):
            return False
        return ((not self.name or not p.get("name") or p["name"] == self.name)
                and (not self.facing or not p.get("facing") or p["facing"] == self.facing))

    def can_retry(self, state: PacketMatchState) -> bool:
        if self.rejected or self.interrupted(state) or self.promo != state.in_promo_pick:
            return False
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
                    and self.shop == state.shop_cards and self.bench == state.bench_units
                    and self.bag == state.equip_bag and self.board == state.board_units)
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
