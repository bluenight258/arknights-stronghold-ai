"""单次站位自检。只用本席的完整 328 确认移动，不给买卖、余额或装备背书。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .packet_capture import PacketEvent
    from .packet_fast import PacketMatchState
    from .packet_receipts import PendingReceipt

Cell = tuple[int, int]
DIRECTIONS = {"left", "right", "up", "down"}


@dataclass(frozen=True)
class LayoutStep:
    origin: Cell
    target: Cell
    facing: str
    # 模型的 uid 只在本次规划内有意义，不能与服务器的 entity_id 混用。
    plan_key: Any = None


def independent_step(
    r: PendingReceipt, pos, targets, pending, legal, allowed: Callable, *, pinned=(),
) -> LayoutStep | None:
    """只提前走一个不依赖未确认格的最终步。不挪挡位、不占中转格。"""
    blocked = {r.origin, r.target} | set(r.summons)
    occupied = set(r.board) | set(pos.values())
    for key in sorted(pending, key=str):
        if key in pinned or key not in pos or key not in targets:
            continue
        src = pos[key]
        dst, facing = targets[key]
        if (src in blocked or dst in blocked or src not in r.board
                or facing not in DIRECTIONS or (legal and dst not in legal)
                or (dst != src and dst in occupied)
                or (dst == src and r.board[src].get("facing") == facing)
                or not allowed(key, dst)):
            continue
        return LayoutStep(src, dst, facing, key)
    return None


def _pieces(board, bench, board_ids, bench_ids):
    """同名、同星级也必须区分。召唤物可以共用本体编号，不能算第二个本体。"""
    pieces = {}
    for area, ids in ((board, board_ids), (bench, bench_ids)):
        for key, unit in area.items():
            if unit.get("is_summon"):
                continue
            eid = ids.get(key)
            if type(eid) is not int or eid <= 0 or eid in pieces or not unit.get("name"):
                return None
            pieces[eid] = (key, unit.get("facing") if area is board else None, unit["name"],
                           bool(unit.get("elite")), unit.get("equip_items") or [])
    return pieces


def _positions(s: PacketMatchState):
    return _pieces(s.board_units, s.bench_units, s.board_entity_ids, s.bench_entity_ids)


def _stable(r: PendingReceipt, s: PacketMatchState) -> bool:
    return (not r.rejected and not r.interrupted(s) and s.roster_known and s.is_rest_phase
            and r.round and r.seat is not None and not r.promo and not s.in_promo_pick
            and not (s.decision_active or s.is_spectating or s.is_question_round)
            and type(r.money) is int and r.money == s.money and r.level == s.level
            and r.shop == s.shop_cards and r.bag == s.equip_bag and r.frozen == s.frozen
            and r.free == s.free_refreshes and r.upgrade_cost == s.upgrade_cost)


def _outcomes(r: PendingReceipt):
    """The only two legal outcomes of the original input before another action."""
    src = r.origin if r.origin is not None else r.slot
    dst = r.slot if r.kind == "bench" else r.target
    before = _pieces(r.board, r.bench, r.board_entity_ids, r.bench_entity_ids)
    uid = r.board_entity_ids.get(src) if r.origin is not None else r.bench_entity_ids.get(src)
    if (not before or uid not in before or before[uid][0] != src or before[uid][2] != r.name
            or dst is None or dst in r.summons or (src != dst and dst in (r.bench if r.kind == "bench" else r.board))
            or (r.kind == "layout" and r.facing not in DIRECTIONS)):
        return None
    moved = before.copy()
    moved[uid] = (dst, None if r.kind == "bench" else r.facing, *before[uid][2:])
    return before, moved


def _preview_matches(r: PendingReceipt, moved: dict) -> bool:
    """A 327 may justify avoiding the original gesture, never confirming it."""
    if not r.client_layout_seen:
        return True
    if "units" not in r.client_positions:
        return False
    for key, rows in r.client_positions.items():
        board = key == "units"
        expected = {uid: (pos, facing, name) for uid, (pos, facing, name, *_) in moved.items()
                    if isinstance(pos, tuple) == board}
        actual = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("removed"):
                return False
            if row.get("is_summon") or (not board and row.get("occupied") is False):
                continue
            uid = row.get("entity_id")
            if type(uid) is not int or uid in actual:
                return False
            cell = (row.get("col"), row.get("row")) if board else row.get("slot")
            actual[uid] = (cell, row.get("facing") if board else None, row.get("name"))
        if actual != expected:
            return False
    return True


def _complete_layout(r: PendingReceipt, event: PacketEvent, s: PacketMatchState) -> bool:
    """Only a complete, local server event can replace a board inspection."""
    p = event.payload or {}
    if (event.kind != "action_ack" or p.get("source_msg") != 328 or p.get("action") != "layout"
            or p.get("seat") != r.seat or p.get("my_seat") != r.seat
            or p.get("layout_observed") is not True or p.get("roster_known") is not True
            or p.get("is_rest_phase") is not True or p.get("unknown_ids") or p.get("restored_from_cache")
            or any(p.get(k) for k in ("error", "is_battle", "is_ready", "is_spectating",
                                      "is_decision_phase", "in_promo_pick"))
            or p.get("success") is False or p.get("ok") is False
            or p.get("round_num") not in (None, r.round) or p.get("incremental") is not False
            or not isinstance(p.get("units"), list) or not isinstance(p.get("bench"), list)
            or not _stable(r, s)):
        return False
    # A projection can collapse duplicate cells or skip an invalid slot. Check
    # the actual rows as well as the normalized state, including same-name copies.
    for rows, ids, records in ((p["units"], s.board_entity_ids, s.board_units),
                               (p["bench"], s.bench_entity_ids, s.bench_units)):
        cells = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("removed"):
                return False
            if row.get("is_summon") or (rows is p["bench"] and row.get("occupied") is False):
                continue
            if rows is p["units"]:
                cell = row.get("col"), row.get("row")
                if (any(type(x) is not int for x in cell)
                        or not isinstance(row.get("facing"), str) or row["facing"] not in DIRECTIONS):
                    return False
            else:
                cell = row.get("slot")
                if type(cell) is not int:
                    return False
            eid = row.get("entity_id")
            if (type(eid) is not int or cell in cells or ids.get(cell) != eid
                    or records.get(cell, {}).get("name") != row.get("name")):
                return False
            cells.add(cell)
        if cells != {cell for cell, v in records.items() if not v.get("is_summon")}:
            return False
    return True


def late_layout_matches(r: PendingReceipt, event: PacketEvent, s: PacketMatchState) -> bool:
    """During visual recovery, only the exact requested positions can release the lock."""
    if (r.kind not in ("layout", "bench") or not _complete_layout(r, event, s)):
        return False
    if r.layout_probe is not None:
        return event.seq > r.layout_probe.after_seq and _positions(s) == r.layout_probe.expected
    outcome = _outcomes(r)
    return outcome is not None and _positions(s) == outcome[1]


@dataclass
class LayoutProbe:
    step: LayoutStep
    after_seq: int
    expected: dict
    # 只证实第二步时，第一步仍然待做，交回原计划重新挑下一步。
    only_step: dict
    original_done: bool = False
    confirmed: bool = False

    @classmethod
    def prepare(cls, r: PendingReceipt, s: PacketMatchState, step: LayoutStep | None):
        if (r.kind not in ("layout", "bench") or r.aim_sent or not _stable(r, s)
                or r.summons != s.summon_board_cells):
            return None
        outcomes = _outcomes(r)
        if outcomes is None:
            return None
        before, moved = outcomes
        src = r.origin if r.origin is not None else r.slot
        dst = r.slot if r.kind == "bench" else r.target
        now = _positions(s)
        if before == moved or now not in (before, moved) or not _preview_matches(r, moved):
            return None
        if step is None:
            # 已见本次移动的客户端预览，但没有后续计划可借用。仅在另一名
            # 未受影响的干员原格重定原朝向一次。游戏可能不发包，绝不循环尝试。
            if not r.client_layout_seen:
                return None
            for cell, unit in sorted(r.board.items()):
                if cell not in (src, dst) and unit.get("facing") in DIRECTIONS:
                    step = LayoutStep(cell, cell, unit["facing"])
                    break
        if step is None:
            return None
        other = r.board_entity_ids.get(step.origin)
        if (other not in before or step.facing not in DIRECTIONS
                or step.origin in (src, dst) or step.target in (src, dst)
                or step.target in r.summons or (step.origin != step.target and step.target in r.board)):
            return None
        next_pos = (step.target, step.facing, *before[other][2:])
        only = {**before, other: next_pos}
        return cls(step, s.last_seq, {**moved, other: next_pos}, only)

    def matches(self, r: PendingReceipt, event: PacketEvent, s: PacketMatchState) -> bool:
        if event.seq <= self.after_seq or not _complete_layout(r, event, s):
            return False
        observed = _positions(s)
        self.original_done = observed == self.expected
        self.confirmed = self.original_done or (self.step.plan_key is not None and observed == self.only_step)
        return self.original_done
