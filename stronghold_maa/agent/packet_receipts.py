"""Correlate an input with a fresh acknowledgement or its observable effect.

Packet seq numbers order local ingestion, not game commands. The packet bridge
holds its lock from dispatch through verification. Keep only the small set of
pre-input values needed to validate this action and decide whether retry is safe.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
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


def _unit_lost_one_normal_equip(before_u: dict, after_u: dict, eq_name: str) -> bool:
    """检查单个干员是否仅失去一件指定名称的非精锐装备（如赠品触发装备自动合成）。"""
    if before_u.keys() != after_u.keys():
        return False
    if any(before_u[k] != after_u[k] for k in before_u if k not in ("equips", "equip_items")):
        return False
    bi = list(before_u.get("equip_items") or [])
    ai = list(after_u.get("equip_items") or [])
    be = list(before_u.get("equips") or [])
    ae = list(after_u.get("equips") or [])
    if len(bi) != len(ai) + 1 or len(be) != len(ae) + 1:
        return False
    item_ok = any(
        bi[idx] == {"name": eq_name, "elite": False} and bi[:idx] + bi[idx + 1:] == ai
        for idx in range(len(bi))
    )
    name_ok = any(
        be[j] == eq_name and be[:j] + be[j + 1:] == ae
        for j in range(len(be))
    )
    return bool(item_ok and name_ok)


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


def operator_ids(bench, bench_ids, board, board_ids) -> set[int] | None:
    """只统计干员。整备区的召唤物可以引用棋盘上本体的编号。"""
    ids = [bench_ids.get(slot) for slot, unit in bench.items() if not unit.get("is_summon")]
    ids.extend(board_ids.get(cell) for cell in board)
    if any(type(uid) is not int or uid <= 0 for uid in ids):
        return None
    unique = set(ids)
    return unique if len(unique) == len(ids) else None


def sale_entity(state: PacketMatchState, *, slot: int | None = None, origin: Cell | None = None,
                name: str | None = None) -> int | None:
    """物理位置必须有唯一可识别的本体。召唤物自身不可卖，但允许它引用场上本体编号。"""
    if (slot is None) == (origin is None) or type(state.money) is not int:
        return None
    if origin is not None:
        unit, uid = state.board_units.get(origin), state.board_entity_ids.get(origin)
    else:
        unit, uid = state.bench_units.get(slot), state.bench_entity_ids.get(slot)
    if (not unit or not unit.get("name") or unit.get("uncertain") or unit.get("is_summon")
            or (name and unit["name"] != name) or type(uid) is not int or uid <= 0
            or uid in state.overflow_entity_ids or uid in state.equip_entity_ids.values()):
        return None
    if any(pos != origin and other == uid for pos, other in state.board_entity_ids.items()):
        return None
    for pos, other in state.bench_entity_ids.items():
        if pos != slot and other == uid and not (origin is not None and _owner_summon(
                state.bench_units.get(pos, {}), uid, unit["name"])):
            return None
    return uid


def _identity(unit):
    name = unit.get("name")
    stand_in = bool(unit.get("is_stand_in"))
    return name, stand_in, unit.get("canonical_name") if stand_in else name


def _ordinary(unit, *, returned_gear=False):
    return bool(unit.get("name") and _identity(unit)[2] and not unit.get("elite")
                and not unit.get("is_summon") and not unit.get("uncertain")
                and (returned_gear or not unit.get("equips") and not unit.get("equip_items")))


def _free_page(shop):
    return (len(shop) == 3 and len({c.get("name") for c in shop.values()}) == 3
            and all(c.get("kind") == "operator" and c.get("name") and not c.get("bought")
                    and not c.get("uncertain") and type(c.get("price")) is int and c["price"] == 0
                    for c in shop.values()))


def _full_frame(r, event, st, *, allow_bag_change: bool = False):
    """Check frame completeness. When allow_bag_change=True, callers must account for every bag change."""
    p = event.payload
    if (r.rejected or p.get("restored_from_cache") or r.interrupted(st) or not r.trade_mode or st.mode_id != r.trade_mode
            or p.get("mode_id", st.mode_id) != st.mode_id or event.seq <= r.before_seq or event.seq != st.last_seq
            or not r.seat or p.get("my_seat") != r.seat or p.get("seat") != r.seat
            or p.get("view_seat") not in (None, r.seat) or not r.round or p.get("round_num") != r.round
            or not st.is_rest_phase or not st.roster_known or st.is_spectating or st.decision_active
            or p.get("inventory_observed") is not True or p.get("roster_known") is not True
            or p.get("is_rest_phase") is not True or p.get("in_promo_pick") is not st.in_promo_pick
            or p.get("ok") is False or p.get("success") is False
            or any(p.get(key) for key in ("incremental", "unknown_ids", "error", "is_battle", "is_ready",
                                          "is_decision_phase", "is_spectating", "overflow_bench"))
            or type(r.money) is not int or type(p.get("money")) is not int or p["money"] != st.money
            or type(p.get("level")) is not int or r.level != st.level or r.level != p["level"]
            or r.free != st.free_refreshes or st.overflow_entity_ids
            or (not allow_bag_change and (r.bag != st.equip_bag or r.equip_entity_ids != st.equip_entity_ids))
            or r.summons != st.summon_board_cells):
        return False
    if r.kind == "buy":
        # 354 在没有对应上行标签时会写 receipt。inventory_observed 已验证本席新序号。
        if (event.kind != "action_ack" or p.get("source_msg") != 354 or p.get("replace_shop") is not True
                or ("ack_seq" in p and (type(p["ack_seq"]) is not int or p["ack_seq"] <= 0))
                or (p.get("slot") is not None and p["slot"] != r.slot)):
            return False
    elif event.kind != "round_sync" or p.get("source_msg") != 306 or r.frozen != st.frozen:
        return False

    # 归一化按位置覆盖。重复位置、无效记录或残缺列表不能借缓存补齐。
    ids = {"units": st.board_entity_ids, "bench": st.bench_entity_ids, "equip_bag": st.equip_entity_ids}
    for key, records in (("units", st.board_units | st.summon_board_cells), ("bench", st.bench_units),
                         ("equip_bag", st.equip_bag), ("shop_cards", st.shop_cards)):
        rows = p.get(key)
        if not isinstance(rows, list) or len(rows) != len(records):
            return False
        remaining = set(records)
        for row in rows:
            if (not isinstance(row, dict) or not row.get("name") or row.get("uncertain")
                    or row.get("removed") or row.get("occupied") is False):
                return False
            coords = (row.get("col"), row.get("row")) if key == "units" else (row.get("slot"),)
            if any(type(i) is not int for i in coords):
                return False
            pos = coords if key == "units" else coords[0]
            if pos not in remaining:
                return False
            remaining.remove(pos)
            if key == "shop_cards":
                card = records[pos]
                if (row.get("bought") or type(row.get("price")) is not int
                        or any(row.get(k) != card.get(k) for k in ("name", "price", "kind"))):
                    return False
                continue
            unit = records[pos]
            if key == "units" and pos in st.summon_board_cells:
                if not row.get("is_summon") or row["name"] != unit:
                    return False
                continue
            if (row["name"] != unit["name"] or row.get("elite", False) is not unit["elite"]
                    or row.get("entity_id") != ids[key].get(pos)
                    or bool(row.get("is_summon")) != bool(unit.get("is_summon"))):
                return False
            if key != "equip_bag" and (row.get("equips", unit["equips"]) != unit["equips"]
                                       or row.get("equip_items", unit["equip_items"]) != unit["equip_items"]):
                return False
    return True


def _fresh_unit(r, event, st, pos, unit):
    old = {**r.board_entity_ids, **r.bench_entity_ids}
    new = {**st.board_entity_ids, **st.bench_entity_ids}
    # 旧版 306 的未变棋盘格可能没有编号。参与交易的每一格必须有编号。
    prior = [*r.board_entity_ids.values(), *r.equip_entity_ids.values()]
    owners = {uid: cell for cell, uid in r.board_entity_ids.items()}
    for slot, token in r.bench_entity_ids.items():
        row = r.bench.get(slot, {})
        cell = owners.pop(token, None)
        if cell is not None and _owner_summon(row, token, r.board.get(cell, {}).get("name")):
            # 只有未移动、未改变的本体和整备区召唤物能共用编号。
            if (st.board_entity_ids.get(cell) != token or st.board_units.get(cell) != r.board[cell]
                    or st.bench_entity_ids.get(slot) != token or st.bench_units.get(slot) != row
                    or _inventory_count(event.payload, token, r.board[cell]["name"]) != 1):
                return False
            continue
        prior.append(token)
    uid = new.get(pos)
    group = "bench" if isinstance(pos, int) else "units"
    return bool(uid and uid not in prior and len(prior) == len(set(prior))
                and all(type(i) is int and i > 0 for i in prior)
                and r.bench_entity_ids.keys() == r.bench.keys()
                and all(old.get(i) == new.get(i) for i in (*st.board_units, *st.bench_units) if i != pos)
                and r.inventory_id(event, group, pos, unit) == uid)


def _promotion_gear(r, event, st, old, new, copies, worn, name):
    """Account for returned items and acquisition rewards in the same personal frame."""
    from .packet_gear import _ids
    from env import ACQUIRE_EQUIP_BY_OP, NON_ELITE_EQUIPS, SPECIAL_VICTORIA_HAMMERS

    p = event.payload
    ack = p.get("ack_seq")
    if (st.overflow_bench or st.is_question_round or p.get("duplicate_ack")
            or (r.kind == "buy" and (type(ack) is not int or ack <= r.shop_ack_floor
                                     or ack != st.shop_ack_seq or p.get("incremental") is not False))):
        return False
    prior = _ids(r.board, r.bench, r.bag, r.board_entity_ids, r.bench_entity_ids, r.equip_entity_ids)
    current = _ids(st.board_units, st.bench_units, st.equip_bag,
                   st.board_entity_ids, st.bench_entity_ids, st.equip_entity_ids)
    if (not prior or not current or any(st.equip_bag.get(i) != item
            or st.equip_entity_ids.get(i) != r.equip_entity_ids[i] for i, item in r.bag.items())):
        return False
    extra = Counter()
    for slot in st.equip_bag.keys() - r.bag.keys():
        item = st.equip_bag[slot]
        uid = st.equip_entity_ids[slot]
        if (uid in prior or r.inventory_id(event, "equip_bag", slot, item) != uid
                or item.get("kind") != "equipment" or type(item.get("elite")) is not bool):
            return False
        extra[item["name"], item["elite"]] += 1
    for pos in copies:
        unit = old[pos]
        items = unit.get("equip_items") or []
        if (len(items) > 2 or any(not isinstance(i, dict) or not i.get("name")
                                  or type(i.get("elite")) is not bool for i in items)
                or (unit.get("equips") or []) != [i["name"] for i in items]):
            return False
        for item in items:
            key = item["name"], item["elite"]
            if extra[key] <= 0:
                return False
            extra[key] -= 1
    # 普通赠装干员三连时，两件同名普通赠品直接合成一件精锐装。
    gift = ACQUIRE_EQUIP_BY_OP.get(name)
    if (extra.total() and gift and gift != "盟约之币" and gift not in NON_ELITE_EQUIPS
            and name not in ("凯瑟琳", "承曦格雷伊")):
        return not worn and extra == Counter({(gift, True): 1})
    if name == "凯瑟琳":
        return (not worn and extra.total() == 1
                and any(extra[item, False] == 1 for item in (*SPECIAL_VICTORIA_HAMMERS, "终极维式重锤")))
    if name != "承曦格雷伊":
        return not worn and extra.total() == 0
    for pos in worn:
        group = "bench" if isinstance(pos, int) else "units"
        if not r.inventory_id(event, group, pos, new[pos]):
            return False
        matches = [item for (item, elite), count in extra.items()
                   if elite and count and _unit_lost_one_normal_equip(old[pos], new[pos], item)]
        if len(matches) != 1:
            return False
        item = matches[0]
        extra[item, True] -= 1
        extra[item, False] += 1
    return (sum(count * (2 if elite else 1) for (_, elite), count in extra.items()) == 2
            and all(_matches_acquisition_gift(name, "精准狙击镜", item)
                    for (item, _), count in extra.items() if count))


def _board_ethan_worn_gift(r, event, st):
    """场上伊桑离场补人，赠品与另一名干员身上的普通装备合成后入包。"""
    from .packet_gear import _ids
    from env import ACQUIRE_EQUIP_BY_OP, NON_ELITE_EQUIPS

    sold = r.board.get(r.origin, {})
    if (_rule_name(sold) != "伊桑" or not _ordinary(sold) or (r.name and r.name != sold["name"])
            or r.promo or st.in_promo_pick or st.is_question_round or st.overflow_bench
            or event.payload.get("duplicate_ack")
            or not _full_frame(r, event, st, allow_bag_change=True)
            or st.money != r.money + 1 or r.shop != st.shop_cards
            or st.board_units.keys() != r.board.keys() - {r.origin}
            or not r.bench.keys() < st.bench_units.keys() or len(st.bench_units) != len(r.bench) + 1
            or len(st.equip_bag) != len(r.bag) + 1
            or any(st.equip_bag.get(i) != v or st.equip_entity_ids.get(i) != r.equip_entity_ids.get(i)
                   for i, v in r.bag.items())):
        return False
    before = _ids(r.board, r.bench, r.bag, r.board_entity_ids, r.bench_entity_ids, r.equip_entity_ids)
    after = _ids(st.board_units, st.bench_units, st.equip_bag,
                 st.board_entity_ids, st.bench_entity_ids, st.equip_entity_ids)
    if not before or not after or before - after != {r.board_entity_ids[r.origin]}:
        return False
    pos, = st.bench_units.keys() - r.bench.keys()
    slot, = st.equip_bag.keys() - r.bag.keys()
    recruit, gear = st.bench_units[pos], st.equip_bag[slot]
    name = _rule_name(recruit)
    gift = gear.get("name")
    if (not _ordinary(recruit) or not _fresh_unit(r, event, st, pos, recruit)
            or gear.get("kind") != "equipment" or gear.get("elite") is not True
            or gift in NON_ELITE_EQUIPS or st.equip_entity_ids[slot] in before
            or not _matches_acquisition_gift(name, ACQUIRE_EQUIP_BY_OP.get(name), gift)):
        return False
    prior = r.board | r.bench
    changed = [(prior[i], u) for i, u in (st.board_units | st.bench_units).items()
               if i != pos and prior[i] != u]
    return (len(changed) == 1 and not changed[0][0].get("is_summon")
            and _unit_lost_one_normal_equip(*changed[0], gift))


def _promotion_inventory(r, event, st):
    """A consumed field operator retires its own tokens in the same purchase."""
    cells = r.summons.keys() - st.summon_board_cells.keys()
    slots = {i for i in r.bench.keys() - st.bench_units.keys() if r.bench[i].get("is_summon")}
    if not cells and not slots:
        return r
    p = event.payload
    ack = p.get("ack_seq")
    if (r.kind != "buy" or type(ack) is not int or ack <= r.shop_ack_floor or ack != st.shop_ack_seq
            or p.get("incremental") is not False or p.get("duplicate_ack")
            or any(not isinstance(p.get(k), list) for k in ("units", "bench", "equip_bag"))):
        return None
    owners = {r.board_entity_ids.get(cell): row.get("name") for cell, row in r.board.items()
              if row != st.board_units.get(cell) and _ordinary(row, returned_gear=True)}
    retired = [r.summon_owner_ids.get(cell) for cell in cells] + [r.bench_entity_ids.get(i) for i in slots]
    if (any(type(uid) is not int or uid <= 0 or not owners.get(uid)
            or _inventory_count(p, uid) for uid in retired)
            or len(set(retired)) != len(retired)
            or any(r.summons[c] != f"{owners[r.summon_owner_ids[c]]}·召唤物" for c in cells)
            or any(not _owner_summon(r.bench[i], r.bench_entity_ids[i], owners[r.bench_entity_ids[i]])
                   for i in slots)):
        return None
    # Keep the receipt intact for late frames. Every owner must still pass
    # the normal merge, identity, price, equipment and full-frame checks.
    inv = copy(r)
    inv.summons = {c: v for c, v in r.summons.items() if c not in cells}
    inv.bench = {i: v for i, v in r.bench.items() if i not in slots}
    inv.bench_entity_ids = {i: v for i, v in r.bench_entity_ids.items() if i not in slots}
    return inv


def promotion_confirmed(r, event, st):
    """按干员合成规则核对晋升实体、原库存和同帧返还或赠送的装备。"""
    from env import TWO_MERGE_ELITE_OPS
    if r.promo or not st.in_promo_pick:
        return False
    r = _promotion_inventory(r, event, st)
    if (r is None or not _full_frame(r, event, st, allow_bag_change=True)
            or not _free_page(st.shop_cards)):
        return False
    old = {**r.board, **r.bench}
    new = {**st.board_units, **st.bench_units}
    changed = {i for i in old if old[i] != new.get(i)}
    bag_changed = r.bag != st.equip_bag or r.equip_entity_ids != st.equip_entity_ids
    worn = set()
    if bag_changed:
        before_ids = {**r.board_entity_ids, **r.bench_entity_ids}
        after_ids = {**st.board_entity_ids, **st.bench_entity_ids}
        worn = {i for i in changed & new.keys() if before_ids.get(i) == after_ids.get(i)}
        changed -= worn
    kept = changed.intersection(new)
    added = new.keys() - old.keys()
    if added:
        # 只有购买导致两个整备副本消失时，新实体才允许进入原先的空整备格。
        ack = event.payload.get("ack_seq")
        if (r.kind != "buy" or kept or len(added) != 1 or len(changed) != 2
                or type(ack) is not int or ack <= r.shop_ack_floor or ack != st.shop_ack_seq
                or event.payload.get("incremental") is not False or event.payload.get("duplicate_ack")
                or len(new) != len(old) - 1 or not changed <= r.bench.keys()
                or not added <= st.bench_units.keys() or st.overflow_bench
                or any(type(i) is not int or not 0 <= i < 10 for i in changed | added)):
            return False
        pos = added.pop()
    elif len(kept) == 1:
        pos = kept.pop()
    else:
        return False
    elite = new[pos]
    identity = _identity(elite)
    if (not elite.get("elite") or elite.get("is_summon") or elite.get("equips") or elite.get("equip_items")
            or not _fresh_unit(r, event, st, pos, elite)
            or not changed.issubset(r.board_entity_ids.keys() | r.bench_entity_ids.keys())):
        return False
    if r.kind == "sell":
        sold = r.origin if r.origin is not None else r.slot
        if (sold not in changed or not _ordinary(old[sold]) or _identity(old[sold])[2] != "伊桑"
                or identity[2] == "伊桑" or st.money != r.money + 1):
            return False
        changed.remove(sold)
    else:
        card = r.shop.get(r.slot) or {}
        price = card.get("price")
        if (card.get("kind") != "operator" or card.get("bought") or type(price) is not int or not 0 < price <= r.money
                or st.money != r.money - price or _identity(card) != identity
                or (r.name and r.name != card["name"])):
            return False
        # 换页无法反推出被点的物理槽，只允许身份、阶级和报价完全相同的副本。
        for other in r.shop.values():
            if other.get("bought") or other.get("name") != card["name"]:
                continue
            if (other.get("kind") != "operator" or not _ordinary(other) or _identity(other) != identity
                    or other.get("chess") != card.get("chess") or type(other.get("price")) is not int
                    or other["price"] != price):
                return False
    needed = 1 if identity[2] in TWO_MERGE_ELITE_OPS else 2
    if needed == 1 and r.kind == "buy":
        ack = event.payload.get("ack_seq")
        if (type(ack) is not int or ack <= r.shop_ack_floor or ack != st.shop_ack_seq
                or event.payload.get("incremental") is not False or event.payload.get("duplicate_ack")):
            return False
    if len(changed) != needed or not all(_ordinary(old[i], returned_gear=bag_changed)
                                        and _identity(old[i]) == identity for i in changed):
        return False
    if bag_changed or identity[2] in ("凯瑟琳", "承曦格雷伊"):
        return _promotion_gear(r, event, st, old, new, changed, worn, identity[2])
    return True


def free_pick_confirmed(r, event, st):
    """核对满员前最后一个空位和领到的干员。同页重排仍然算同一页。"""
    if (not r.promo or r.kind != "buy" or not _free_page(r.shop) or r.money != st.money
            or r.bag != st.equip_bag or r.equip_entity_ids != st.equip_entity_ids
            or len(r.bench) != 9 or set(st.bench_units) != set(range(10)) or r.board != st.board_units
            or not _full_frame(r, event, st)):
        return False
    if not r.bench.keys() < st.bench_units.keys():
        return False
    slot, = st.bench_units.keys() - r.bench.keys()
    arrival = st.bench_units[slot]
    card = r.shop.get(r.slot) or {}
    if (not _ordinary(arrival) or not _ordinary(card) or _identity(arrival) != _identity(card)
            or any(st.bench_units[i] != u for i, u in r.bench.items())
            or not _fresh_unit(r, event, st, slot, arrival)):
        return False
    if st.in_promo_pick:
        return (_free_page(st.shop_cards)
                and {_identity(c) for c in st.shop_cards.values()} != {_identity(c) for c in r.shop.values()})
    return bool(st.shop_cards and all(c["price"] > 0 for c in st.shop_cards.values()))


def offer_refilled(r, event, st, vacancy):
    """新页只解锁交还抓包时记录的那次腾位。"""
    before, slot, sold_id = vacancy
    return ((r.epoch, r.round, r.seat, r.trade_mode) == (before.epoch, before.round, before.seat, before.trade_mode)
            and r.shop == before.shop and r.money == before.money and r.level == before.level
            and r.bench == before.bench and r.bench_entity_ids == before.bench_entity_ids
            and r.board == before.board and r.board_entity_ids == before.board_entity_ids
            and r.bag == before.bag and r.equip_entity_ids == before.equip_entity_ids
            and slot not in r.bench and st.bench_entity_ids.get(slot) != sold_id
            and free_pick_confirmed(r, event, st))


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
        self.mode_id = getattr(state, "mode_id", None)
        self.boss_rest = bool(getattr(state, "is_coop_mode", False) and self.round in (14, 15))
        self.seat = getattr(state, "my_seat", None)
        self.promo, self.money = state.in_promo_pick, state.money
        self.before_seq = state.last_seq
        self.shop_ack_floor = getattr(state, "shop_ack_seq", 0)
        self.free, self.frozen, self.level = state.free_refreshes, state.frozen, state.level
        # PacketMatchState replaces records instead of mutating them in place.
        self.shop = state.shop_cards.copy()
        self.board = state.board_units.copy()
        self.bench = state.bench_units.copy()
        moving = self.kind in ("layout", "bench", "deploy_summon")
        self.bench_entity_ids = (getattr(state, "bench_entity_ids", {}).copy()
                                 if moving or self.kind in ("buy", "sell", "equip") else {})
        # 伊桑离场可能补回一名干员并立即合成赠品。保留出手前的编号，防止误认同名替换。
        self.overflow_before = {
            row["entity_id"]: dict(row) for row in getattr(state, "overflow_bench", ())
            if isinstance(row, dict) and type(row.get("entity_id")) is int
        } if self.kind in ("buy", "sell") else {}
        ethan = (self.kind == "sell" and slot is not None and origin is None
                 and _rule_name(self.bench.get(slot) or {}) == "伊桑")
        self._communicator_promotions: tuple[str, ...] = ()
        self._ethan_mode = (state.mode_id if ethan and state.roster_known and state.is_rest_phase
                            and not (state.is_spectating or state.decision_active or state.is_battle
                                     or state.is_ready or state.is_question_round) else None)
        self.board_entity_ids = (getattr(state, "board_entity_ids", {}).copy()
                                 if moving or self.kind in ("buy", "sell", "equip") else {})
        self.summons = (getattr(state, "summon_board_cells", {}).copy()
                        if moving or self.kind in ("buy", "sell", "equip") else {})
        self.summon_owner_ids = (getattr(state, "summon_owner_ids", {}).copy()
                                 if self.kind == "buy" and self.summons else {})
        self.trade_mode = (self.mode_id if self.kind in ("buy", "sell") and state.is_coop_mode
                           and state.roster_known and state.is_rest_phase and not self.overflow_before
                           and not (state.is_ready or state.is_battle or state.is_spectating or state.decision_active)
                           else None)
        self.client_layout_seen = False
        self.client_positions: dict[str, list] = {}
        self.detail_closed = False
        self.next_layout_step: LayoutStep | None = None
        self.layout_probe: LayoutProbe | None = None
        self.recruit_gifts: dict[str, str] = {}
        self.recruit_merges: set[str] = set()
        self.gear_mode = str(getattr(state, "mode_id", "") or "") if self.kind == "equip" else ""
        self.gear_seq = getattr(state, "last_seq", 0)
        self.gear_overflow = bool(getattr(state, "overflow_bench", ()))
        self.communicator_pool: frozenset[str] | None = None
        self.badge_layers: dict[str, int] | None = None
        self.badge_bonds: frozenset[str] = frozenset()
        self.bag = state.equip_bag.copy()
        self.equip_entity_ids = (getattr(state, "equip_entity_ids", {}).copy()
                                 if self.kind in ("equip", "buy", "sell") else {})
        self.is_beacon = (self.kind == "equip" and state.is_coop_mode
                          and (self.bag.get(slot) or {}).get("name") == "信标")
        self.beacon_pool = frozenset()
        self.beacon_offer = {}
        self.last_event = "无"
        self.grip: tuple[int, int] | None = None
        self.shop_expanded: bool | None = None
        self.rejected = False
        self.refresh_declined = False
        self.refresh_ack_only = False
        self.refresh_funds_changed = False
        self.refresh_progress = False
        if self.kind == "refresh":
            # The shadow is the pre-click packet ledger. Never replace it with an OCR read.
            self.shop_free_field = getattr(state, "shop_free_field", "未知")
            self.refresh_review_detail = ""
            self.refresh_seq = state.last_seq
            self.refresh_capacity = state.shop_capacity
            self.refresh_entities = self._refresh_entities(state)
        self.refresh_retry_sent = False
        self.reviewed_free_roll = False
        self.refresh_cost = state.refresh_cost
        self.upgrade_cost = state.upgrade_cost
        self.verified_unchanged = False
        # A passive early read belongs only to this roll, never to the next action.
        self.refresh_preview: tuple[float, ShopObservation] | None = None
        self.confirm_sent = False
        self.ocr_arrival = None  # 本次买入超时复核通过后的新增格与详情，不能跨交易使用
        self.auto_sale_attempted = False
        self.aim_sent = False
        self.replacement_closed = False

    @staticmethod
    def _refresh_entities(state: PacketMatchState) -> tuple:
        return (dict(state.board_entity_ids), dict(state.bench_entity_ids),
                dict(state.equip_entity_ids), frozenset(state.overflow_entity_ids))

    def refresh_origin_matches(self, state: PacketMatchState) -> bool:
        """A refresh must not double as a purchase, equipment change or seat switch."""
        return (self.kind == "refresh" and self.mode_id == state.mode_id and self.seat == state.my_seat
                and not self.interrupted(state) and not state.decision_active and not state.is_spectating
                and self.refresh_capacity == state.shop_capacity and self.level == state.level
                and self.board == state.board_units and self.bench == state.bench_units
                and self.bag == state.equip_bag and self.refresh_entities == self._refresh_entities(state))

    def interrupted(self, state: PacketMatchState) -> bool:
        if (state.match_epoch, state.round_num) != (self.epoch, self.round):
            return True
        if self.seat is not None and state.my_seat != self.seat:
            return True
        return self.kind != "ready" and (state.is_battle or state.is_ready or
                                         not (state.is_rest_phase or state.in_promo_pick))

    def sale_departed(self, state: PacketMatchState) -> bool:
        """原实体已从本席全部库存离场且确实回款。空槽、换位和裸 ACK 都不算成交。"""
        if (self.kind != "sell" or self.rejected or self.interrupted(state)
                or state.is_spectating or state.decision_active
                or type(self.money) is not int or type(state.money) is not int or state.money <= self.money):
            return False
        if self.origin is not None:
            old, uid = self.board.get(self.origin), self.board_entity_ids.get(self.origin)
        else:
            old, uid = self.bench.get(self.slot), self.bench_entity_ids.get(self.slot)
        if (not old or old.get("is_summon") or (self.name and old.get("name") != self.name)
                or type(uid) is not int or uid <= 0 or uid in state.overflow_entity_ids
                or uid in state.bench_entity_ids.values()):
            return False
        board_ids = state.board_entity_ids
        # Some full snapshots omit IDs of unchanged, unrelated board occupants.
        # This only rules out a bench-to-board move. Never repair the live ledger
        # or use this evidence to authorize an equip, a retry, or a purchase.
        missing = state.board_units.keys() - board_ids.keys()
        if (missing and self.origin is None and self.board == state.board_units
                and all(self.board[cell]["name"] != old.get("name") and not self.board[cell].get("uncertain")
                        for cell in missing)):
            board_ids = {**self.board_entity_ids, **board_ids}
        # A truncated board can also omit the sold UID. Every other operator
        # must still have its original identity and slot in the same report.
        for rows, ids, current, current_ids in (
            (self.board, self.board_entity_ids, state.board_units, board_ids),
            (self.bench, self.bench_entity_ids, state.bench_units, state.bench_entity_ids),
        ):
            for pos, unit in rows.items():
                if unit.get("is_summon") or ids.get(pos) == uid:
                    continue
                if (unit.get("uncertain") or unit != current.get(pos)
                        or ids.get(pos) != current_ids.get(pos)):
                    return False
        remaining = operator_ids(state.bench_units, state.bench_entity_ids, state.board_units, board_ids)
        return remaining is not None and uid not in remaining

    def _purchased_card_changed(self, state: PacketMatchState) -> bool:
        """A full personal inventory must identify this purchase, not any other card of the same cost."""
        card = self.shop.get(self.slot)
        if not card or card.get("bought") or not card.get("name") or card.get("uncertain"):
            return False
        if not self.promo and not state.in_promo_pick:
            # During ordinary shopping exactly one slot is consumed. An increased bench
            # count and a lower balance alone do not tell us which slot it was.
            remaining = {slot for slot, entry in state.shop_cards.items() if not entry.get("bought")}
            prior = {slot for slot, entry in self.shop.items() if not entry.get("bought")}
            if prior - remaining != {self.slot} or not remaining <= prior:
                return False
            return all(self.shop[i].get("name") == state.shop_cards[i].get("name") for i in remaining)

        # A promotion replaces the whole shelf, possibly with a second free offer.
        # Check a gain of the actual operator/item, including merges into an elite.
        if sum(c.get("name") == card["name"] and not c.get("bought") for c in self.shop.values()) != 1:
            return False

        def copies(rows):
            return sum(3 if row.get("elite") else 1 for row in rows
                       if not row.get("is_summon") and row.get("name") == card["name"]
                       and _same_slot_identity(card, row))

        if card.get("kind") == "equipment":
            return copies(state.equip_bag.values()) > copies(self.bag.values())
        before = [*self.bench.values(), *self.board.values(), *self.overflow_before.values()]
        after = [*state.bench_units.values(), *state.board_units.values(), *state.overflow_bench]
        return copies(after) > copies(before)

    def stale_shop_ack(self, event: PacketEvent) -> bool:
        p = event.payload or {}
        return (p.get("source_msg") == 354 and (p.get("duplicate_ack") is True or (
                type(p.get("ack_seq")) is int and self.shop_ack_floor > 0 and p["ack_seq"] <= self.shop_ack_floor)))

    def matches(self, event: PacketEvent, state: PacketMatchState) -> bool:
        p = event.payload or {}
        if self.stale_shop_ack(event) or p.get("restored_from_cache"):
            return False
        ack = event.kind == "action_ack"
        action = str(p.get("action") or p.get("acked_action") or p.get("kind") or "").strip().lower()
        action = _ALIASES.get(action, action)
        self.last_event = event.kind + ("/" + action if ack and action else "")
        if p.get("source_msg") == 327:
            if self.kind in ("layout", "bench", "deploy_summon"):
                self.client_layout_seen = True
                for key in ("units", "bench"):
                    if isinstance(p.get(key), list):
                        self.client_positions[key] = p[key]
            return False
        if p.get("source_msg") == 328 and (
            self.kind not in ("", "layout", "bench", "deploy_summon") or p.get("layout_observed") is False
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
        if self.is_beacon:
            from .packet_wait import beacon_arrived
            return beacon_arrived(self, event, state)
        if self.kind == "refresh" and (self.money != state.money or self.free != state.free_refreshes):
            self.refresh_funds_changed = True
        typed = ack and action not in ("", "receipt", "command")
        if typed and self.kind and action != self.kind:
            if (self.kind, action) not in {("bench", "layout"), ("deploy_summon", "layout"), ("sell_equip", "sell")}:
                return False
        if ack and self.slot is not None and p.get("slot") is not None and str(p["slot"]) != str(self.slot):
            return False
        if ack and (p.get("ok") is False or p.get("success") is False or p.get("error")):
            self.rejected = True
            self.refresh_declined = self.kind == "refresh" and typed and action == "refresh"
            return False
        if self.layout_probe is not None:
            return self.layout_probe.matches(self, event, state)
        if self.kind == "ready":
            return state.is_ready or state.is_battle or (typed and "is_ready" not in p)
        if self.kind == "deploy_summon":
            if not state.roster_known:
                return False
            return self._matches_summon(event, state)
        if self.kind == "layout":
            if not state.roster_known:
                return False
            if self.slot is not None and (self.bench.get(self.slot) or {}).get("is_summon"):
                return self._matches_summon(event, state)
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
            if not self.promo and (self.trade_mode or state.is_coop_mode):
                free_page = len(state.shop_cards) == 3 and all(c.get("price") == 0 for c in state.shop_cards.values())
                if free_page or ((state.in_promo_pick or p.get("in_promo_pick"))
                                 and before and before.get("kind") == "operator"):
                    return promotion_confirmed(self, event, state)
            if self.promo and state.in_promo_pick and p.get("source_msg") == 354 and len(self.bench) == 9:
                if free_pick_confirmed(self, event, state):
                    return True
            if ((p.get("source_msg") == 306 or p.get("source_msg") == 354 and p.get("replace_shop") is True)
                    and p.get("inventory_observed") is True
                    and not p.get("incremental") and "shop_cards" in p
                    and not self._purchased_card_changed(state)):
                return False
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
                if (self.promo and state.in_promo_pick and len(self.shop) == 3 and after
                        and after.get("name") == before.get("name") and not typed):
                    # Two pages can share a card in the same slot. Require both
                    # a different page and an actual gain of this operator.
                    return (self.shop.keys() == state.shop_cards.keys()
                            and all(c.get("kind") == "operator" and c.get("price") == 0
                                    and c.get("name") and not c.get("uncertain") and not c.get("bought")
                                    for c in self.shop.values())
                            and any(c["name"] != state.shop_cards[i].get("name") for i, c in self.shop.items())
                            and self._promotion_snapshot(event, state, from_offer=True)
                            and self._purchased_card_changed(state))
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
        if self.kind == "sell":
            if (event.seq <= self.before_seq or event.seq != state.last_seq
                    or p.get("view_seat") not in (None, self.seat)
                    or p.get("restored_from_cache") or p.get("is_spectating") or p.get("is_ready")
                    or p.get("is_battle") or p.get("is_decision_phase") or p.get("roster_known") is False
                    or p.get("incremental") or p.get("unknown_ids") or p.get("error")
                    or p.get("ok") is False or p.get("success") is False
                    or p.get("round_num", self.round) != self.round
                    or not isinstance(p.get("bench"), list) or not isinstance(p.get("units"), list)
                    or type(p.get("money")) is not int or p["money"] != state.money):
                return False
            for group, keys in (("units", ("col", "row")), ("bench", ("slot",))):
                positions = set()
                for row in p[group]:
                    if not isinstance(row, dict) or row.get("uncertain"):
                        return False
                    if row.get("removed") or row.get("occupied") is False:
                        continue
                    pos = tuple(row.get(k) for k in keys)
                    if not row.get("name") or not all(type(x) is int for x in pos) or pos in positions:
                        return False
                    positions.add(pos)
            if not self.promo and (state.in_promo_pick or p.get("in_promo_pick")):
                return promotion_confirmed(self, event, state)
            if self.origin is not None:
                return self.origin not in state.board_units and (
                    self.sale_departed(state) or _board_ethan_worn_gift(self, event, state))
            if self.slot not in state.bench_units:
                return self.sale_departed(state)
            # 伊桑的离场奖励可以在同一帧填回原位。只接受完整的本席快照、
            # 金币恰好 +1，且所有库存变动都能由原位回填或这次回填引发的合成解释。
            # 旧回放可能没有无关棋盘干员的编号，已知编号必须稳定且原实体不可换位。
            sold_id = self.bench_entity_ids.get(self.slot)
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
                    or self.board_entity_ids != state.board_entity_ids
                    or sold_id in state.board_entity_ids.values() or sold_id in state.bench_entity_ids.values()
                    or sold_id in state.overflow_entity_ids):
                return False
            board_same = self.board == state.board_units
            if self.shop != state.shop_cards or self.bench.keys() != state.bench_units.keys():
                return False
            old = self.bench.get(self.slot) or {}
            new = state.bench_units.get(self.slot) or {}
            has_gift = self.bag != state.equip_bag
            if self.overflow_before:
                return (board_same and not has_gift and not old.get("is_summon") and not old.get("equips")
                        and self._overflow_refill(event, state, new))
            if not has_gift:
                if not board_same:
                    return False
            else:
                other_bench_same = all(self.bench[i] == state.bench_units[i] for i in self.bench if i != self.slot)
                if board_same and other_bench_same:
                    if not self._ethan_gift_confirmed(event, state, old, new):
                        return False
                else:
                    return self._ethan_gift_combined_with_unit_equip(event, state, old, new)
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
                if (self.kind == "equip" and self.bag.get(self.slot, {}).get("name") == "简易通讯机"
                        and (state.mode_id != self.mode_id or p.get("mode_id", self.mode_id) != self.mode_id)):
                    return False
                if (self.kind == "equip" and self.recruit_gifts and not state.in_promo_pick
                        and (self.board != state.board_units or any(
                            u != state.bench_units.get(i) for i, u in self.bench.items()))):
                    # A consumed communicator may leave the new elite on the wearer
                    # or refill a bag slot. In either case prove the same transaction.
                    return self._communicator_worn_gift(event, state)
                if (self.kind == "equip" and self.bag.get(self.slot, {}).get("name") == "拟态物质"
                        and state.in_promo_pick):
                    target = self.board if isinstance(self.recipient, tuple) else self.bench
                    if (target.get(self.recipient) or {}).get("elite"):
                        return self._mimic_elite_gifts(event, state)
                if (self.kind == "equip" and self.bag.get(self.slot, {}).get("name") == "随身身份牌"
                        and state.is_coop_mode):
                    return self._badge_consumed(event, state)
                if self.kind == "equip" and self.slot in state.equip_bag:
                    if self.bag.get(self.slot, {}).get("name") == "盟约之币":
                        return self._coin_refill(event, state)
                    if self.bag.get(self.slot, {}).get("name") == "简易通讯机":
                        if self.recruit_merges and state.in_promo_pick:
                            from .packet_gear import communicator_promotion
                            return communicator_promotion(self, event, state)
                        return (self._communicator_refill(event, state)
                                or self._communicator_promotion_confirmed(event, state))
                    return (self._mimic_promotion_confirmed(state)
                            or self._equipped_with_refill(event, state))
                return self.slot not in state.equip_bag and (typed or self.slot in self.bag)
            return typed
        return typed

    def _overflow_refill(self, event, state, replacement: dict) -> bool:
        """A sale can move a previously observed temporary unit into the vacated slot."""
        before, after = self.bench_entity_ids, state.bench_entity_ids
        reported = event.payload.get("overflow_bench")
        if (not isinstance(reported, list) or len(reported) != len(state.overflow_entity_ids)
                or before.keys() != self.bench.keys() or before.keys() != after.keys()
                or len(before) != 10 or len(set(before.values())) != 10 or self.slot not in before
                or set(before.values()) & self.overflow_before.keys()):
            return False
        old_id, next_id = before[self.slot], after[self.slot]
        waiting = self.overflow_before.get(next_id)
        if (not waiting or not replacement.get("name") or replacement.get("is_summon")
                or waiting.get("name") != replacement["name"]
                or bool(waiting.get("elite")) != bool(replacement.get("elite"))
                or old_id in after.values() or old_id in state.board_entity_ids.values()
                or set(state.overflow_entity_ids) != self.overflow_before.keys() - {next_id}
                or self.inventory_id(event, "bench", self.slot, replacement) != next_id):
            return False
        return all(before[i] == after[i] and self.bench[i] == state.bench_units[i]
                   for i in before if i != self.slot)

    def _ethan_gift_confirmed(self, event, state, old, new) -> bool:
        """同一帧只接受一件已知赠品，或该赠品与原有的一件普通装备合成。"""
        from env import ACQUIRE_EQUIP_BY_OP

        p = event.payload
        item = ACQUIRE_EQUIP_BY_OP.get(_rule_name(new))
        if (not item or p.get("my_seat") != self.seat
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.is_rest_phase or state.is_question_round
                or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                or p.get("unknown_ids") or p.get("error") or p.get("ok") is False or p.get("success") is False
                or self.free != state.free_refreshes or p.get("level") != self.level
                or old.get("elite") or old.get("equip_items") or new.get("elite") or new.get("equip_items")
                or any(len(p[key]) != len(rows) for key, rows in (
                    ("units", state.board_units), ("bench", state.bench_units),
                    ("shop_cards", state.shop_cards), ("equip_bag", state.equip_bag)))):
            return False
        if len(self.bag) == len(state.equip_bag):
            return self._ethan_gift_promoted(event, state, new, item)
        # 普通新增沿用已有联机检查，单人只扩展已证实的同槽补人和合成。
        added = state.equip_bag.keys() - self.bag.keys()
        if (not state.is_coop_mode or len(added) != 1
                or any(state.equip_bag.get(i) != v for i, v in self.bag.items())):
            return False
        slot = added.pop()
        gift = state.equip_bag[slot]
        uid = self.inventory_id(event, "equip_bag", slot, gift)
        recruit = self.inventory_id(event, "bench", self.slot, new)
        return bool(_matches_acquisition_gift(_rule_name(new), item, gift["name"])
                    and gift["elite"] is False and uid and recruit
                    and uid not in self.bench_entity_ids.values()
                    and recruit == state.bench_entity_ids.get(self.slot))

    def _ethan_gift_promoted(self, event, state, recruit, expected) -> bool:
        """R11：同槽补人，普通赠品自动合成精锐，装备总数不变、落格可能改变。"""
        from env import NON_ELITE_EQUIPS

        p = event.payload
        mode = self._ethan_mode
        if (not isinstance(mode, str) or not mode.startswith(("mode_single_", "mode_multi_"))
                or state.mode_id != mode or p.get("mode_id", mode) != mode
                or not self.round or type(self.money) is not int or type(p.get("money")) is not int
                or self.board_entity_ids.keys() != self.board.keys()
                or state.board_entity_ids != self.board_entity_ids
                or len(set(self.board_entity_ids.values())) != len(self.board)):
            return False
        # 召唤物可以引用场上本体编号，普通整备干员不能与场上干员共用编号。
        if any(uid in self.board_entity_ids.values() and not self.bench.get(i, {}).get("is_summon")
               for i, uid in self.bench_entity_ids.items()):
            return False

        bag = state.equip_bag
        lost = [i for i, old in self.bag.items() if bag.get(i) != old]
        gained = [i for i, new in bag.items() if self.bag.get(i) != new]
        if len(lost) != 1 or len(gained) != 1:
            return False
        source, dest = lost[0], gained[0]
        original, elite = self.bag[source], bag[dest]
        name = original["name"]
        if (original["elite"] is not False or elite["elite"] is not True or elite["name"] != name
                or name in NON_ELITE_EQUIPS or not _matches_acquisition_gift(_rule_name(recruit), expected, name)
                or sum(x["name"] == name and not x["elite"] for x in self.bag.values()) != 1):
            return False

        before, after = self.equip_entity_ids, state.equip_entity_ids
        prior_units = set(self.bench_entity_ids.values()) | set(self.board_entity_ids.values())
        if (before.keys() != self.bag.keys() or after.keys() != bag.keys()
                or len(set(before.values())) != len(before) or prior_units.intersection(before.values())
                or any(after.get(i) != uid for i, uid in before.items() if i != source)):
            return False
        # 两个新编号必须对应本次补人和合成，不能来自此前的任一库存。
        previous = prior_units | set(before.values())
        unit_id = self.inventory_id(event, "bench", self.slot, recruit)
        gift_id = self.inventory_id(event, "equip_bag", dest, elite)
        return bool(unit_id and gift_id and unit_id not in previous and gift_id not in previous
                    and unit_id == state.bench_entity_ids.get(self.slot) and gift_id == after[dest])

    def _ethan_gift_combined_with_unit_equip(self, event, state, old, new) -> bool:
        """伊桑同槽补人赠品与一名在场/整备干员身上的普通装备自动合成为精锐并进入背包。"""
        from env import ACQUIRE_EQUIP_BY_OP

        p = event.payload
        item = ACQUIRE_EQUIP_BY_OP.get(_rule_name(new))
        mode = self._ethan_mode
        if (p.get("in_promo_pick") or not item or not isinstance(mode, str)
                or not mode.startswith(("mode_single_", "mode_multi_"))
                or state.mode_id != mode or p.get("mode_id", mode) != mode
                or p.get("my_seat") != self.seat
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.is_rest_phase or state.is_question_round
                or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                or p.get("unknown_ids") or p.get("error") or p.get("ok") is False or p.get("success") is False
                or not self.round or type(self.money) is not int or type(p.get("money")) is not int
                or self.money + 1 != state.money or p.get("money") != state.money
                or self.free != state.free_refreshes or p.get("level") != self.level
                or _rule_name(old) != "伊桑" or old.get("is_summon") or old.get("elite")
                or old.get("equips") or old.get("equip_items")
                or not new.get("name") or new.get("is_summon") or new["name"] == old["name"]
                or new.get("elite") or new.get("equips") or new.get("equip_items")
                or self.board.keys() != state.board_units.keys()
                or self.bench.keys() != state.bench_units.keys()
                or any(len(p[key]) != len(rows) for key, rows in (
                    ("units", state.board_units), ("bench", state.bench_units),
                    ("shop_cards", state.shop_cards), ("equip_bag", state.equip_bag)))):
            return False

        added = state.equip_bag.keys() - self.bag.keys()
        if (len(added) != 1
                or any(state.equip_bag.get(i) != v for i, v in self.bag.items())):
            return False
        return self._worn_gift_matches(event, state, self.slot, next(iter(added)), item)

    def _communicator_worn_gift(self, event, state) -> bool:
        """A recruit can immediately combine its gift with one normal item already worn."""
        source = self.bag.get(self.slot) or {}
        if (not self.recruit_gifts or not self.communicator_pool or state.overflow_bench
                or source.get("name") != "简易通讯机" or source.get("elite") is not False
                or not self._refill_snapshot(event, state, gold_delta=0, worn_gift=True)
                or self.board.keys() != state.board_units.keys()
                or not self.bench.keys() < state.bench_units.keys()):
            return False
        added = state.bench_units.keys() - self.bench.keys()
        if len(added) != 1:
            return False
        slot = next(iter(added))
        new = state.bench_units[slot]
        item = self.recruit_gifts.get(_rule_name(new))
        if (not item or _rule_name(new) in self._communicator_promotions or new.get("is_summon")
                or new.get("is_stand_in")
                or new.get("elite") or new.get("equips") or new.get("equip_items")):
            return False
        gifts = state.equip_bag.keys() - (self.bag.keys() - {self.slot})
        if len(gifts) > 1:
            return False
        return self._worn_gift_matches(event, state, slot, next(iter(gifts), None), item)

    def _worn_gift_matches(self, event, state, recruit_slot, slot, item) -> bool:
        """One eligible recruit, one lost normal item and one new elite item with fresh IDs."""
        from env import NON_ELITE_EQUIPS, SPECIAL_VICTORIA_HAMMERS

        new = state.bench_units[recruit_slot]
        changed_units = []
        for group, old, current, ids in (
            ("units", self.board, state.board_units, self.board_entity_ids),
            ("bench", self.bench, state.bench_units, self.bench_entity_ids),
        ):
            for pos, prior in old.items():
                if group == "bench" and pos == recruit_slot:
                    continue
                unit = current[pos]
                if prior == unit:
                    continue
                if self.kind == "equip" and self.inventory_id(event, group, pos, unit) != ids.get(pos):
                    return False
                changed_units.append((prior, unit))
        if len(changed_units) != 1:
            return False
        before_u, after_u = changed_units[0]
        previous_name = None
        if slot is None:
            # An in-place promotion changes only the grade of one worn item.
            old_items = before_u.get("equip_items") or []
            new_items = after_u.get("equip_items") or []
            equipped = after_u.get("equips") or []
            if len(old_items) != len(new_items) or len(equipped) != len(new_items):
                return False
            changed = [i for i, v in enumerate(new_items) if v != old_items[i]]
            if len(changed) != 1:
                return False
            ix = changed[0]
            gift = new_items[ix]
            previous_name = old_items[ix].get("name")
            if not previous_name or equipped[ix] != gift.get("name"):
                return False
            after_u = {**after_u, "equip_items": new_items[:ix] + new_items[ix + 1:],
                       "equips": equipped[:ix] + equipped[ix + 1:]}
        else:
            gift = state.equip_bag[slot]
        gift_name = gift.get("name")
        if not gift_name or gift.get("elite") is not True:
            return False
        if _rule_name(new) == "凯瑟琳" and gift_name == "终极维式重锤":
            candidate_names = {"维式重锤", *SPECIAL_VICTORIA_HAMMERS}
        elif gift_name in NON_ELITE_EQUIPS:
            return False
        elif _rule_name(new) == "凯瑟琳" and gift_name in SPECIAL_VICTORIA_HAMMERS:
            candidate_names = {gift_name}
        else:
            if not _matches_acquisition_gift(_rule_name(new), item, gift_name):
                return False
            candidate_names = {gift_name}

        if (before_u.get("is_summon") or (previous_name and previous_name not in candidate_names)
                or not any(_unit_lost_one_normal_equip(before_u, after_u, cn) for cn in candidate_names)):
            return False

        return self._recruit_ids_match(event, state, recruit_slot, slot)

    def _recruit_ids_match(self, event, state, recruit_slot, slot, *, plain_gift=False) -> bool:
        """Both new IDs must be fresh and all surviving IDs must stay in place."""
        before_ops = operator_ids(self.bench, self.bench_entity_ids, self.board, self.board_entity_ids)
        after_ops = operator_ids(state.bench_units, state.bench_entity_ids, state.board_units, state.board_entity_ids)
        before_eq, after_eq = self.equip_entity_ids, state.equip_entity_ids
        if before_eq.keys() != self.bag.keys() or after_eq.keys() != state.equip_bag.keys():
            # Older cooperative snapshots omit IDs of untouched bag slots. This
            # exception only applies to a direct, ordinary same-slot replacement.
            if not (plain_gift and state.is_coop_mode and self.slot in before_eq
                    and before_eq.keys() == after_eq.keys()):
                return False
        if (before_ops is None or after_ops is None
                or self.board_entity_ids != state.board_entity_ids
                or any(self.bench_entity_ids.get(i) != state.bench_entity_ids.get(i)
                       for i in self.bench if i != recruit_slot)
                or len(set(before_eq.values())) != len(before_eq)
                or any(after_eq.get(i) != uid for i, uid in before_eq.items()
                       if self.kind != "equip" or i != self.slot)):
            return False
        prior_units = set(self.bench_entity_ids.values()) | set(self.board_entity_ids.values())
        if prior_units.intersection(before_eq.values()):
            return False
        previous = prior_units | set(before_eq.values())
        unit_id = self.inventory_id(event, "bench", recruit_slot, state.bench_units[recruit_slot])
        if not unit_id or unit_id in previous or unit_id != state.bench_entity_ids.get(recruit_slot):
            return False
        if slot is None:
            return True
        gift_id = self.inventory_id(event, "equip_bag", slot, state.equip_bag[slot])
        return bool(gift_id and gift_id != unit_id and gift_id not in previous and gift_id == after_eq.get(slot))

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
        if not name or not replacement.get("name"):
            return False
        if replacement["name"] == name:
            # 同名补位时，目标新增同名装备仍不足以区分两件物品。
            ids = self.board_entity_ids if isinstance(self.recipient, tuple) else self.bench_entity_ids
            if (type(p.get("equipped_item_id")) is not int
                    or p["equipped_item_id"] != self.equip_entity_ids.get(self.slot)
                    or type(p.get("equipped_recipient_id")) is not int
                    or p["equipped_recipient_id"] != ids.get(self.recipient)
                    or not self._identified_refill(event, state)):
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
        """记录身份牌目标的盟约，或通讯机、信标可招募的干员及赠品。"""
        receipt = cls(state, "equip", slot=slot, recipient=recipient)
        item = receipt.bag.get(slot) or {}
        if (item.get("name") not in ("简易通讯机", "信标", "随身身份牌") or item.get("elite") is not False
                or not state.roster_known or not state.is_rest_phase
                or state.is_spectating or state.decision_active or state.is_ready or state.is_battle
                or not receipt.level or receipt.promo or state.is_question_round or state.overflow_bench):
            return receipt
        board = isinstance(recipient, tuple)
        target = (receipt.board if board else receipt.bench).get(recipient) or {}
        if not target.get("name") or target.get("is_summon") or (board and recipient in state.summon_board_cells):
            return receipt
        catalog = getattr(getattr(brain, "env", None), "catalog", None)
        operators = getattr(catalog, "operators", None) or {}
        if item["name"] == "信标":
            tier = getattr(operators.get(_rule_name(target)), "tier", None)
            if receipt.is_beacon and type(tier) is int and tier > 0:
                receipt.beacon_pool = frozenset(n for n, op in operators.items() if getattr(op, "tier", None) == tier)
            return receipt
        bonds = getattr(operators.get(_rule_name(target)), "all_covenants", ())
        if not bonds:
            return receipt
        if item["name"] == "随身身份牌":
            if state.is_coop_mode and state.covenant_layers_known:
                receipt.badge_bonds = frozenset(bonds)
                receipt.badge_layers = state.covenant_layers.copy()
            return receipt
        if not state.is_coop_mode:
            if receipt.gear_mode.startswith("mode_single"):
                from collections import Counter
                copies = Counter(v.get("name") for v in (*receipt.board.values(), *receipt.bench.values())
                                 if not (v.get("is_summon") or v.get("elite") or v.get("is_stand_in")))
                for name, count in copies.items():
                    spec = operators.get(name)
                    if count == 2 and spec and spec.tier <= receipt.level and bonds[0] in spec.all_covenants:
                        receipt.recruit_merges.add(name)
            # A different eligible recruit can grant a new item in the same
            # slot even if this roll also has promotion candidates.
            if not receipt.gear_mode.startswith("mode_single_"):
                return receipt
        from env import ACQUIRE_EQUIP_BY_OP

        receipt.communicator_pool = frozenset(
            name for name, spec in operators.items()
            if spec.tier <= receipt.level and bonds[0] in spec.all_covenants
        )
        receipt.recruit_gifts = {name: gift for name, gift in ACQUIRE_EQUIP_BY_OP.items()
                                 if name in receipt.communicator_pool}
        receipt._communicator_promotions = receipt._promotion_candidates()
        return receipt

    def _promotion_candidates(self) -> tuple[str, ...]:
        """A third copy cannot also appear as a new normal reserve in this receipt."""
        from env import TWO_MERGE_ELITE_OPS

        copies = Counter(_rule_name(u) for group in (self.board, self.bench) for u in group.values()
                         if not u.get("is_summon") and not u.get("elite"))
        return tuple(name for name, n in copies.items()
                     if n >= (1 if name in TWO_MERGE_ELITE_OPS else 2)
                     and name in self.communicator_pool)

    def _refill_mode_matches(self, p: dict, state: PacketMatchState) -> bool:
        mode = self.mode_id
        if p.get("view_seat") not in (None, self.seat) or p.get("is_spectating"):
            return False
        if self.communicator_pool is None:
            # Coin and older receipts without a catalog have only the cooperative proof.
            return state.is_coop_mode
        return (isinstance(mode, str) and mode.startswith(("mode_single_", "mode_multi_"))
                and state.mode_id == mode == p.get("mode_id", mode)
                and not state.is_spectating and state.is_rest_phase)

    def _refill_snapshot(self, event: PacketEvent, state: PacketMatchState, *, gold_delta: int,
                         worn_gift: bool = False) -> bool:
        """Require a complete personal 306. A worn gift must also pass _worn_gift_matches."""
        p = event.payload
        if (event.kind != "round_sync" or p.get("source_msg") != 306
                or self.rejected or self.interrupted(state) or p.get("incremental") or p.get("error")
                or p.get("unknown_ids") or p.get("ok") is False or p.get("success") is False
                or not self.seat or not (self.seat == state.my_seat == p.get("seat") == p.get("my_seat"))
                or not self.round or p.get("round_num") != self.round
                or not self._refill_mode_matches(p, state)
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.roster_known or self.promo or state.in_promo_pick
                or p.get("is_ready") or p.get("is_battle") or p.get("in_promo_pick") or p.get("is_question_round")
                or state.is_spectating or state.decision_active or p.get("is_decision_phase") or state.is_question_round
                or type(self.money) is not int or not (self.money + gold_delta == state.money == p.get("money"))
                or not (self.level == state.level == p.get("level"))
                or self.free != state.free_refreshes or self.frozen != state.frozen
                or self.shop != state.shop_cards or (not worn_gift and self.board != state.board_units)
                or (not worn_gift and self.bag.keys() != state.equip_bag.keys())
                or any(it != state.equip_bag.get(i) for i, it in self.bag.items() if i != self.slot)):
            return False
        # Normalization can otherwise collapse duplicate slots.
        for key, slots in (("bench", state.bench_units), ("equip_bag", state.equip_bag),
                           ("units", state.board_units), ("shop_cards", state.shop_cards)):
            rows = p.get(key)
            if not isinstance(rows, list) or len(rows) != len(slots):
                return False
        return True

    def _identified_refill(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """满袋原格补入新编号，其他格与干员编号均不变。调用方另验穿戴或消耗效果。"""
        from .packet_wait import _identified_inventory

        p = event.payload
        before, after = self.equip_entity_ids, state.equip_entity_ids
        return (self.before_seq < event.seq == state.last_seq
                and self.mode_id == state.mode_id == p.get("mode_id")
                and p.get("action") in (None, "", "receipt", "equip") and p.get("slot", self.slot) == self.slot
                and not self.gear_overflow and p.get("overflow_bench") == []
                and not state.overflow_bench and not state.overflow_entity_ids
                and self._refill_snapshot(event, state, gold_delta=0, worn_gift=True)
                and self.board_entity_ids == state.board_entity_ids and self.bench_entity_ids == state.bench_entity_ids
                and self.summons == state.summon_board_cells
                and before.keys() == self.bag.keys() == after.keys() == set(range(5))
                and len(set(before.values())) == 5 and after[self.slot] not in before.values()
                and before[self.slot] not in self.board_entity_ids.values()
                and before[self.slot] not in self.bench_entity_ids.values()
                and all(before[i] == after[i] for i in before if i != self.slot)
                and _identified_inventory(event, state, allow_summons=True))

    def _badge_consumed(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """身份牌使用即销毁。原槽仍有物品时，须证明原编号消失且目标盟约增加三层。"""
        p = event.payload
        removed = p.get("removed_unbound_item_id")
        if (self.board != state.board_units or self.bench != state.bench_units
                or self.board_entity_ids != state.board_entity_ids or self.bench_entity_ids != state.bench_entity_ids
                or self.summons != state.summon_board_cells):
            return False
        if self.slot not in state.equip_bag:
            # 等待期间可能已手动清包或换装，不能只凭原格空了确认。
            return (state.equip_bag == {i: v for i, v in self.bag.items() if i != self.slot}
                    and state.equip_entity_ids == {i: v for i, v in self.equip_entity_ids.items() if i != self.slot}
                    and ("removed_unbound_item_id" not in p or removed == self.equip_entity_ids.get(self.slot)))
        layers, old = p.get("covenant_layers"), self.badge_layers
        if (old is None or p.get("covenant_layers_observed") is False
                or not isinstance(layers, dict) or layers != state.covenant_layers
                or any(type(n) is not int or n < 0 for n in layers.values())
                or type(removed) is not int or removed != self.equip_entity_ids.get(self.slot)
                or not self._identified_refill(event, state)):
            return False
        changed = {k for k in old.keys() | layers.keys() if layers.get(k, 0) != old.get(k, 0)}
        return bool(changed and changed <= self.badge_bonds
                    and all(layers.get(k, 0) == old.get(k, 0) + 3 for k in changed))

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
        if not self.recruit_gifts:
            return False
        if self.gear_mode.startswith("mode_single_"):
            from .packet_gear import communicator_gift_frame
            if not communicator_gift_frame(self, event, state):
                return False
        elif not self._refill_snapshot(event, state, gold_delta=0):
            return False
        added = state.bench_units.keys() - self.bench.keys()
        before, after = self.bench_entity_ids, state.bench_entity_ids
        if (len(added) != 1 or before.keys() != self.bench.keys() or after.keys() != state.bench_units.keys()
                or len(set(after.values())) != len(after)
                or any(state.bench_units.get(i) != u or after.get(i) != before[i] for i, u in self.bench.items())):
            return False
        slot = added.pop()
        recruit = state.bench_units[slot]
        if (_rule_name(recruit) in self._communicator_promotions
                or not self._recruit_ids_match(event, state, slot, self.slot, plain_gift=True)):
            return False
        gift = self.recruit_gifts.get(_rule_name(recruit))
        replacement = state.equip_bag[self.slot]
        return bool(gift and not recruit.get("elite") and not recruit.get("is_summon")
                    and not recruit.get("equip_items") and not recruit.get("equips")
                    and _matches_acquisition_gift(_rule_name(recruit), gift, replacement.get("name"))
                    and replacement.get("elite") is False)

    def _promotion_snapshot(self, event: PacketEvent, state: PacketMatchState, *, from_offer=False) -> bool:
        """A complete personal 306 opens or replaces a free offer without spending."""
        p = event.payload
        if (event.kind != "round_sync" or p.get("source_msg") != 306
                or self.rejected or self.interrupted(state) or p.get("incremental") or p.get("error")
                or p.get("unknown_ids") or p.get("ok") is False or p.get("success") is False
                or self.seat is None or not (self.seat == state.my_seat == p.get("seat") == p.get("my_seat"))
                or not self.round or p.get("round_num") != self.round
                or p.get("inventory_observed") is not True or p.get("roster_known") is not True
                or p.get("is_rest_phase") is not True or not state.roster_known or not state.is_rest_phase
                or self.promo != from_offer or not state.in_promo_pick or p.get("in_promo_pick") is not True
                or event.seq != state.last_seq or self.mode_id != state.mode_id
                or p.get("mode_id", self.mode_id) != self.mode_id
                or p.get("view_seat") not in (None, self.seat) or p.get("is_spectating")
                or p.get("is_ready") or p.get("is_battle") or p.get("is_decision_phase")
                or p.get("is_question_round") or state.is_spectating or state.decision_active
                or state.is_question_round
                or type(self.money) is not int or not (self.money == state.money == p.get("money"))
                or not (self.level == state.level == p.get("level"))
                or self.free != state.free_refreshes or self.frozen != state.frozen):
            return False
        for key, slots in (("units", state.board_units), ("bench", state.bench_units),
                           ("equip_bag", state.equip_bag), ("shop_cards", state.shop_cards)):
            rows = p.get(key)
            if not isinstance(rows, list) or len(rows) != len(slots):
                return False
        offers = p["shop_cards"]
        if not (1 <= len(offers) <= 3 and len(offers) == len(state.shop_cards)):
            return False
        if not (all(isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"]
                    and c.get("kind") == "operator" and not c.get("bought") and not c.get("uncertain")
                    and type(c.get("price")) is int and c["price"] == 0
                    and type(c.get("slot")) is int for c in offers)
                and {c["slot"] for c in offers} == state.shop_cards.keys()
                and len({c["name"] for c in offers}) == len(offers)
                and all(state.shop_cards[c["slot"]].get("name") == c["name"] for c in offers)):
            return False
        return True

    def _mimic_elite_gifts(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """拟态目标仍在原位，整备区两张普通承曦格雷伊合成另一名精锐并赠装。"""
        p = event.payload
        target = (self.board if isinstance(self.recipient, tuple) else self.bench).get(self.recipient) or {}
        name = "承曦格雷伊"
        if (_rule_name(target) != name or target.get("is_summon") or not target.get("elite")
                or not self._promotion_snapshot(event, state)
                or not self.mode_id or not self.mode_id.startswith(("mode_single_", "mode_multi_"))
                or self.board != state.board_units or self.board_entity_ids != state.board_entity_ids
                or state.overflow_bench or self.bag[self.slot].get("elite")):
            return False

        old, new = self.bench, state.bench_units
        removed = {i for i, u in old.items() if _rule_name(u) == name and not u.get("elite")
                   and not u.get("is_summon") and not u.get("equips") and not u.get("uncertain")}
        kept = old.keys() - removed
        added = new.keys() - kept
        if (len(removed) != 2 or len(added) != 1
                or any(old[i] != new.get(i) or self.bench_entity_ids.get(i) != state.bench_entity_ids.get(i)
                       for i in kept)):
            return False
        elite = new[next(iter(added))]
        if (_rule_name(elite) != name or not elite.get("elite") or elite.get("is_summon")
                or elite.get("equips") or elite.get("uncertain")):
            return False

        prior = operator_ids(old, self.bench_entity_ids, self.board, self.board_entity_ids)
        current = operator_ids(new, state.bench_entity_ids, state.board_units, state.board_entity_ids)
        before, after = self.equip_entity_ids, state.equip_entity_ids
        if (prior is None or current is None or before.keys() != self.bag.keys()
                or after.keys() != state.equip_bag.keys() or len(set(before.values())) != len(before)
                or any(type(v) is not int or v <= 0 or v in prior for v in before.values())):
            return False
        for group, rows, ids in (("units", state.board_units, state.board_entity_ids),
                                 ("bench", new, state.bench_entity_ids),
                                 ("equip_bag", state.equip_bag, after)):
            if any(self.inventory_id(event, group, i, row) != ids.get(i) for i, row in rows.items()):
                return False
        unchanged = before.keys() - {self.slot}
        gifts = after.keys() - unchanged
        return (len(gifts) == 2 and not current.intersection(before.values())
                and all(after.get(i) == before[i] and state.equip_bag.get(i) == self.bag[i] for i in unchanged)
                and all(after[i] not in prior and after[i] not in before.values()
                        and state.equip_bag[i].get("elite") is False
                        and _matches_acquisition_gift(name, "精准狙击镜", state.equip_bag[i].get("name"))
                        for i in gifts))

    def _communicator_promotion_confirmed(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """简易通讯机招募触发三连升精锐并弹出免费选卡时，允许原槽被新装备补回。"""
        p = event.payload
        if not self._refill_mode_matches(p, state) or not self._promotion_snapshot(event, state):
            return False
        item = self.bag.get(self.slot) or {}
        replacement = state.equip_bag.get(self.slot) or {}
        target = (self.board if isinstance(self.recipient, tuple) else self.bench).get(self.recipient)
        if (not target or not target.get("name") or target.get("is_summon")
                or item.get("name") != "简易通讯机" or item.get("elite") is not False
                or not replacement.get("name") or replacement["name"] == item["name"]
                or self.bag.keys() != state.equip_bag.keys() or event.seq != state.last_seq
                or not state.is_rest_phase):
            return False

        prior = operator_ids(self.bench, self.bench_entity_ids, self.board, self.board_entity_ids)
        current = operator_ids(state.bench_units, state.bench_entity_ids, state.board_units, state.board_entity_ids)
        before, after = self.equip_entity_ids, state.equip_entity_ids
        if (prior is None or current is None or before.keys() != self.bag.keys() or after.keys() != before.keys()
                or any(type(uid) is not int or uid <= 0 for uid in before.values())
                or len(set(before.values())) != len(before) or prior.intersection(before.values())
                or current.intersection(before.values()) or after[self.slot] in prior
                or after[self.slot] in before.values()):
            return False
        for i, row in state.equip_bag.items():
            if (self.inventory_id(event, "equip_bag", i, row) != after[i]
                    or (i != self.slot and (row != self.bag[i] or after[i] != before[i]))):
                return False

        # Account for each changed slot. A name-only count would also accept
        # simultaneous replacements of unrelated units with the same names.
        removed, added = [], []
        for group, old, new, old_ids, new_ids in (
            ("units", self.board, state.board_units, self.board_entity_ids, state.board_entity_ids),
            ("bench", self.bench, state.bench_units, self.bench_entity_ids, state.bench_entity_ids),
        ):
            for pos in old.keys() | new.keys():
                if old.get(pos) == new.get(pos) and old_ids.get(pos) == new_ids.get(pos):
                    continue
                if pos in old:
                    removed.append(old[pos])
                if pos in new:
                    if self.inventory_id(event, group, pos, new[pos]) != new_ids.get(pos):
                        return False
                    added.append(new[pos])
        if len(removed) != 2 or len(added) != 1:
            return False
        elite = added[0]
        name = _rule_name(elite)
        # 没有盟约资料时只能证明目标自身的三连，不能把任意另一对同名牌算作此次招募。
        if name != _rule_name(target) and name not in (self.communicator_pool or ()):
            return False
        if (not name or not elite.get("elite") or elite.get("is_summon")
                or (not state.is_coop_mode and name not in self._communicator_promotions)
                or any(u.get("elite") or u.get("is_summon") or _rule_name(u) != name for u in removed)):
            return False

        # The replacement must be an item returned by the two consumed copies
        # or a verified acquisition gift. Never count an item still worn twice.
        def key(it):
            return it.get("name"), bool(it.get("elite"))

        lost = Counter(key(it) for u in removed for it in u.get("equip_items", ()))
        kept = Counter(key(it) for it in elite.get("equip_items", ()))
        if lost == kept + Counter([key(replacement)]):
            return True
        gift = self.recruit_gifts.get(name)
        return bool(gift and lost == kept and replacement.get("elite") is False
                    and _matches_acquisition_gift(name, gift, replacement["name"]))

    def _matches_summon(self, event: PacketEvent, state: PacketMatchState) -> bool:
        """核对本人的落点与本体。多次可用的召唤物落地后可以留在原槽。"""
        from .packet_layout import DIRECTIONS, complete_layout

        if self.slot is None or self.slot not in self.bench:
            return False
        uid = self.bench_entity_ids.get(self.slot)
        owners = [cell for cell, entity in self.board_entity_ids.items() if entity == uid]
        # 首次同步可能尚无金币。仅确认已落地的物件，不据此继续盲拖或重试。
        if (type(uid) is not int or uid <= 0 or len(owners) != 1 or self.origin is not None
                or self.facing not in DIRECTIONS or self.target is None
                or self.target in self.board or self.target in self.summons
                or not complete_layout(self, event, state, require_money=False)
                or state.board_units != self.board or state.board_entity_ids != self.board_entity_ids
                or state.summon_board_cells != {**self.summons, self.target: self.name}):
            return False
        owner = self.board.get(owners[0], {}).get("name")
        p = event.payload
        if (not _owner_summon(self.bench[self.slot], uid, owner)
                or _inventory_count(p, uid, owner) != 1):
            return False
        for group in ("units", "summons"):
            rows = [u for u in p.get(group) or () if isinstance(u, dict)
                    and (u.get("col"), u.get("row")) == self.target]
            if group == "summons" and not rows:
                continue
            if len(rows) != 1:
                return False
            row = rows[0]
            # 独立 summons 表由协议类型标记，原始数据里没有 is_summon 字段。
            if group == "summons":
                row = {"is_summon": True, **row}
            ref = row.get("owner_entity_id", row.get("entity_id"))
            if (type(ref) is not int or ref != uid or row.get("entity_id", uid) != uid
                    or row.get("name") != self.name or row.get("facing") != self.facing
                    or not _owner_summon(row, uid, owner)):
                return False
        remaining = self.slot in state.bench_units
        tokens = [b for b in p["bench"] if b.get("slot") == self.slot and b.get("occupied") is not False]
        if (len(tokens) != int(remaining)
                or remaining and (tokens[0].get("entity_id") != uid or not _owner_summon(tokens[0], uid, owner))):
            return False
        bench, ids = self.bench.copy(), self.bench_entity_ids.copy()
        if not remaining:
            bench.pop(self.slot)
            ids.pop(self.slot)
        return state.bench_units == bench and state.bench_entity_ids == ids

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
        if self.kind == "sell" and (self.bench_entity_ids != state.bench_entity_ids
                                   or self.board_entity_ids != state.board_entity_ids
                                   or self.overflow_before.keys() != state.overflow_entity_ids):
            return False
        if self.kind == "equip" and (self.equip_entity_ids != state.equip_entity_ids
                                    or self.bench_entity_ids != state.bench_entity_ids
                                    or self.board_entity_ids != state.board_entity_ids):
            return False
        if self.kind == "deploy_summon":
            if not state.roster_known or self.slot is None or self.target is None:
                return False
            source = state.bench_units.get(self.slot)
            if not isinstance(source, dict) or (self.name and source.get("name") != self.name):
                return False
            if self.target in state.board_units or self.target in state.summon_board_cells:
                return False
            return (
                self.board == state.board_units
                and self.bench == state.bench_units
                and self.summons == state.summon_board_cells
                and self.board_entity_ids == state.board_entity_ids
                and self.bench_entity_ids == state.bench_entity_ids
            )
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
        if self.kind == "refresh":
            info += (f" 余额={self.money}→{state.money} 免费次数={self.free}→{state.free_refreshes}"
                     f" 货架={'有变化' if self.shop != state.shop_cards else '未变'}"
                     f" 已补点={self.refresh_retry_sent} 货架免费字段={self.shop_free_field}"
                     f"{self.refresh_review_detail}")
        if self.slot is not None:
            info += f" 槽位=#{self.slot}"
        if self.kind == "sell":
            if self.origin is not None:
                uid, now = self.board_entity_ids.get(self.origin), state.board_entity_ids.get(self.origin)
            else:
                uid, now = self.bench_entity_ids.get(self.slot), state.bench_entity_ids.get(self.slot)
            present = uid is not None and uid in (
                *state.board_entity_ids.values(), *state.bench_entity_ids.values(), *state.overflow_entity_ids)
            info += (f" 余额={self.money}→{state.money} 原位编号={uid}→{now} 原干员仍在={present}"
                     f" 库存序号={self.before_seq}→{state.last_seq}")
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
