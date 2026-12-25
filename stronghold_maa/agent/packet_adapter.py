"""抓包快照 → LiveScreenState / 控制器账本 适配器（不直接点击画面，只提供读取结果）。

坐标与口径约定（已与参考仓 BoardView.tsx 和本仓 geometry/combat_sim 双重核对）：
  - 协议 u.x 为垂直行（2..5），u.y 为水平列（3..9）；
  - 目标 LiveScreenState / board_unit_records 使用 (col, row)，col 0..6、row 0..3；
  - sidecar 已按 col = u.y - colOffset(默认3)、row = rowOffset(默认5) - u.x 换算输出 board[].col / row。
"""
from __future__ import annotations

from typing import Any

from .geometry import shop_upgrade_center
from .vision import BenchSlotReading, DetailPanelReading, EquipSlotReading, LiveScreenState, ShopSlotReading

DEFAULT_DEPLOY_CAP = 8


def _is_summon_entry(entry: dict[str, Any]) -> bool:
    if entry.get("is_summon") or entry.get("isSummon"):
        return True
    if str(entry.get("kind") or "").strip().lower() == "summon":
        return True
    if entry.get("f") == 3:
        return True
    char_id = str(entry.get("charId") or entry.get("char_id") or "").strip()
    if char_id.startswith(("token_", "trap_")):
        return True
    return False


def _parse_beq_elite(entry: dict[str, Any]) -> int:
    raw = entry.get("elite")
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, (int, float)):
        return 1 if int(raw) else 0
    star = str(entry.get("star") or "").strip().lower()
    if star == "b":
        return 1
    if star == "a":
        return 0
    if entry.get("golden") or entry.get("isGolden"):
        return 1
    return 0


def _extract_col_row(entry: dict[str, Any]) -> tuple[int, int] | None:
    raw_col = entry.get("col")
    raw_row = entry.get("row")
    if raw_col is None or raw_row is None:
        cell = entry.get("cell")
        if isinstance(cell, (list, tuple)) and len(cell) >= 2:
            raw_col, raw_row = cell[0], cell[1]
    if raw_col is None or raw_row is None:
        raw_x = entry.get("x")
        raw_y = entry.get("y")
        if (
            isinstance(raw_x, (int, float))
            and not isinstance(raw_x, bool)
            and isinstance(raw_y, (int, float))
            and not isinstance(raw_y, bool)
        ):
            raw_col = int(raw_y) - 3
            raw_row = 5 - int(raw_x)
    if raw_col is None or raw_row is None:
        return None
    if isinstance(raw_col, bool) or isinstance(raw_row, bool):
        return None
    try:
        col, row = int(raw_col), int(raw_row)
    except (TypeError, ValueError):
        return None
    if 0 <= col < 7 and 0 <= row < 4:
        return col, row
    return None


def map_proto_map_id(map_id: str | None, catalog_maps: dict[str, Any] | None = None) -> str | None:
    """act3autochess_m05 -> m05（与 stronghold_rl_ai catalog.maps 的键对齐）。"""
    if not map_id:
        return None
    s = str(map_id)
    short = s.split("_")[-1] if "_" in s else s
    if catalog_maps is not None:
        if short in catalog_maps:
            return short
        if s in catalog_maps:
            return s
    if short.startswith("m") and short[1:].isdigit():
        return short
    return None


def compute_remaining_deploy(snapshot: dict[str, Any], deploy_cap: int | None = None) -> int | None:
    """剩余可放置 = 部署上限 - 场上非召唤干员数（默认上限 8，或使用快照 deployCap / 调用方传入 deploy_cap；绝不误用商店等级 term）。"""
    board = snapshot.get("board") or []
    cap = deploy_cap
    if cap is None:
        for key in ("deployCap", "deploy_cap"):
            raw_cap = snapshot.get(key)
            if isinstance(raw_cap, (int, float)) and not isinstance(raw_cap, bool) and int(raw_cap) > 0:
                cap = int(raw_cap)
                break
    if cap is None:
        cap = DEFAULT_DEPLOY_CAP
    deployed = sum(1 for u in board if not (isinstance(u, dict) and _is_summon_entry(u)))
    return max(0, int(cap) - deployed)


def _safe_center(fn: Any, w: int, h: int, k: float, theme: str) -> tuple[int, int] | None:
    if not callable(fn):
        return None
    for args in ((w, h, k, theme), (w, h, k), (w, h)):
        try:
            pt = fn(*args)
            return int(pt.x), int(pt.y)
        except TypeError:
            continue
        except Exception:
            return None
    return None


def snapshot_to_live_screen_state(
    snapshot: dict[str, Any],
    geo: Any,
    *,
    w: int,
    h: int,
    k: float = 1.0,
    shop_expanded: bool | None = None,
    theme: str = "terminal",
    deploy_cap: int | None = None,
) -> LiveScreenState:
    """把 sidecar 快照转成与视觉 read_state 兼容的 LiveScreenState。

    保留视觉/外部参数：shop_expanded（抓包不感知商店抽屉开合，由调用方轻量视觉传入）、
    w/h/k（用于填充商店卡 tap_point / norm_rect）。
    """
    phase = str(snapshot.get("phase") or "")
    is_prep = phase == "prep"
    raw_hp = snapshot.get("hp")
    raw_round = snapshot.get("round")
    term = snapshot.get("term")
    price = snapshot.get("price")
    shop_expanded_eff = True if shop_expanded is None else bool(shop_expanded)
    # 引擎在「商店 3 张 0 金卡」三选一时会给出 options（候选名单）与 note（三选一说明）；
    # 选中后 picked 非空、候选项保留到服务器恢复普通商店。
    promo_options = snapshot.get("options")
    in_promo_pick = isinstance(promo_options, list) and len(promo_options) >= 2

    st = LiveScreenState(
        width=int(w),
        height=int(h),
        is_rest_phase=is_prep,
        is_ready=bool(snapshot.get("prepReady")) if is_prep else False,
        is_battle=phase == "battle",
        shop_expanded=shop_expanded_eff,
        in_promo_pick=in_promo_pick,
        promo_picked=snapshot.get("picked") is not None,
        round_num=int(raw_round) if isinstance(raw_round, (int, float)) and int(raw_round) > 0 else None,
        money=int(snapshot["gold"]) if isinstance(snapshot.get("gold"), (int, float)) else None,
        level=int(term) if isinstance(term, (int, float)) and term else None,
        upgrade_cost=int(price) if isinstance(price, (int, float)) else None,
        refresh_cost=None,  # 协议未给出含减免/免费券后的刷新价格，由调用方视觉轻量读取或默认 1
        hp=int(raw_hp) if isinstance(raw_hp, (int, float)) else None,
        covenant_layers={
            str(k0): int(v0) for k0, v0 in (snapshot.get("covenants") or {}).items() if isinstance(v0, (int, float))
        },
        is_question_round=(int(raw_round) == 15 if isinstance(raw_round, (int, float)) else False),
        theme=theme,
        shop_capacity=int(snapshot["shopSlots"]) if isinstance(snapshot.get("shopSlots"), (int, float)) else None,
        raw_banner=f"packet:{phase}",
        raw_ready="已准备" if (is_prep and snapshot.get("prepReady")) else ("准备" if is_prep else phase),
    )

    # Slim OCR is throttled between actions. Compute the button on every
    # fresh prep snapshot, including a shelf with sold or locked cards.
    if is_prep and shop_expanded_eff and not st.is_ready and not in_promo_pick:
        capacity = st.shop_capacity
        if not capacity and st.level:
            capacity = 4 if st.level == 1 else (5 if st.level < 4 else 6)
        if capacity in (4, 5, 6):
            try:
                st.upgrade_button_center = shop_upgrade_center(geo, capacity, w, h, k=k, theme=theme)
            except (TypeError, AttributeError, ValueError):
                pass  # Allow explicit visual localization on custom layouts.

    shop_list = snapshot.get("shop") or []
    locked_any = False
    # 关键映射（实测画面+回放买卡包核对）：协议 offer.index（这里输出为 shop[].slot）
    # 是【从屏幕右往左】编号的：index=0 对应屏幕最右的商品格（几何 slot 5），index=3 对应几何 slot 2。
    # 屏幕从左往右的几何槽位是 0..5，视觉 read_state 填 st.shop_cards 用的就是屏幕几何槽位号。
    # 之前直接用 i 当屏幕几何槽位号，会导致抓包模式买卡点错格子（把 i=0 灰喉点到最左空位/升本按钮上）。
    for cell in shop_list:
        if not isinstance(cell, dict):
            continue
        proto_slot = int(cell.get("slot", 0) or 0)
        slot = 5 - proto_slot
        if not (0 <= slot < 6):
            continue
        if cell.get("lock"):
            locked_any = True
        name = str(cell.get("name") or "").strip()
        kind = "equipment" if cell.get("kind") == "equipment" else "operator"
        tap_pt = None
        norm_rect = None
        try:
            pt = geo.shop_card_tap(slot, w, h, k, theme)
            tap_pt = (int(pt.x), int(pt.y))
            norm_rect = list(geo.shop_card_norm_rect(slot, w, h, k, theme))
        except Exception:
            pass
        st.shop_cards[slot] = ShopSlotReading(
            slot=slot,
            name=name,
            kind=kind,
            bought=False,
            tap_point=tap_pt,
            price=int(cell["price"]) if isinstance(cell.get("price"), (int, float)) else None,
            confidence=1.0 if name else 0.5,
            norm_rect=norm_rect,
            uncertain=False,
            inspect_status="confirmed" if name else "none",
        )
    # 协议里没出现的货架槽位即已买走的空位（bought=True），避免上层把它当未识卡去点详情
    # 只遍历屏幕右起真实的货架区域（例如 4 格货架对应几何槽位 2..5，几何 0..1 常是升本/道具/收起区，不强行标 bought）
    slot_cap = st.shop_capacity if st.shop_capacity else (max((int(c.get("slot", -1)) for c in shop_list if isinstance(c, dict)), default=-1) + 1)
    shop_geom_slots = sorted(5 - ps for ps in range(min(6, max(0, int(slot_cap)))))
    for s in shop_geom_slots:
        if s not in st.shop_cards:
            tap_pt = None
            norm_rect = None
            try:
                pt = geo.shop_card_tap(s, w, h, k, theme)
                tap_pt = (int(pt.x), int(pt.y))
                norm_rect = list(geo.shop_card_norm_rect(s, w, h, k, theme))
            except Exception:
                pass
            st.shop_cards[s] = ShopSlotReading(
                slot=s, name="", kind="operator", bought=True, tap_point=tap_pt,
                norm_rect=norm_rect, confidence=1.0, inspect_status="confirmed",
            )
    # 注意：协议 ShopCell.lock 是单卡锁定，不是商店冻结按钮状态；freeze 状态交由视觉轻量读取
    st.frozen = None
    st.remaining_deploy = compute_remaining_deploy(snapshot, deploy_cap=deploy_cap)
    st.hand_full = len(snapshot.get("bench") or []) >= 10
    if not st.refresh_button_center:
        st.refresh_button_center = _safe_center(getattr(geo, "refresh_btn", None), w, h, k, theme)
    if not st.freeze_button_center:
        st.freeze_button_center = _safe_center(getattr(geo, "freeze_btn", None), w, h, k, theme)
    return st


def packet_bench_entries(
    snapshot: dict[str, Any],
    catalog_operators: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """把协议手牌 bench 转成主程序使用的屏幕几何槽位字典（键为 0..9，从左到右）。"""
    bench: dict[int, dict[str, Any]] = {}
    for b in snapshot.get("bench") or []:
        if not isinstance(b, dict):
            continue
        if _is_summon_entry(b):
            continue
        # 协议 bench.slot 是服务端手牌槽号（0 为画面最右槽，往左依次 1,2...）；
        # 主程序整备几何槽位 0..9 是从屏幕左到右（最右为 9），因此必须镜像为 9 - slot。
        raw_slot = int(b.get("slot", -1))
        slot = 9 - raw_slot
        name = str(b.get("name") or "").strip()
        if not (0 <= slot < 10) or not name or slot in bench:
            continue
        if catalog_operators is not None and name not in catalog_operators:
            continue
        eqs = [str(e) for e in (b.get("equips") or []) if isinstance(e, str) and e][:2]
        bench[slot] = {
            "name": name, "elite": bool(b.get("elite")), "equips": eqs,
            "equip_items": [{"name": e, "elite": False} for e in eqs],
            "confidence": 1.0, "uncertain": False, "inspect_status": "confirmed", "source": "packet",
        }
    return bench


def build_ledger_entries(
    snapshot: dict[str, Any],
    *,
    catalog_operators: dict[str, Any] | None = None,
    catalog_equipments: dict[str, Any] | None = None,
    known_summons: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """生成用于同步 main.py / brain 账本的非锁定数据（不触碰 *_locked_fields）。"""
    board: list[dict[str, Any]] = []
    board_cells: set[tuple[int, int]] = set()
    summons: dict[tuple[int, int], str] = {}

    for s in snapshot.get("summons") or []:
        if not isinstance(s, dict):
            continue
        pos = _extract_col_row(s)
        sname = str(s.get("name") or s.get("shortName") or "").strip()
        if pos is None or not sname:
            continue
        summons[pos] = sname

    for u in snapshot.get("board") or []:
        if not isinstance(u, dict):
            continue
        pos = _extract_col_row(u)
        name = str(u.get("name") or "").strip()
        if pos is None or not name:
            continue
        col, row = pos
        is_summon = _is_summon_entry(u) or (
            (catalog_operators is None or name not in catalog_operators)
            and (
                (known_summons is not None and name in known_summons)
                or name.endswith("·召唤物")
                or name.startswith("召唤物#")
            )
        )
        if is_summon:
            if pos not in board_cells:
                summons[pos] = name
            continue
        if catalog_operators is not None and name not in catalog_operators:
            continue
        eqs = [str(e) for e in (u.get("equips") or []) if isinstance(e, str) and e][:2]
        board.append({
            "col": col, "row": row, "name": name,
            "elite": bool(u.get("elite")), "facing": str(u.get("facing") or "right"), "equips": eqs,
        })
        board_cells.add(pos)
        summons.pop(pos, None)

    bench = packet_bench_entries(snapshot, catalog_operators)

    equip_bag: dict[int, DetailPanelReading] = {}
    for e in snapshot.get("beq") or []:
        if not isinstance(e, dict):
            continue
        # 协议 beq.slot 与手牌 bench.slot 同向：0 在画面最右，4 在最左（参考仓 beqGrid 右 5 列为 [4,3,2,1,0]）。
        # 主程序装备栏几何槽位 eq_idx=0 在最左、4 在最右，因此几何槽 = 4 - beq.slot。
        slot = 4 - int(e.get("slot", -1))
        name = str(e.get("name") or e.get("shortName") or "").strip()
        if not (0 <= slot < 5) or not name:
            continue
        if catalog_equipments is not None and name not in catalog_equipments:
            continue
        equip_bag[slot] = DetailPanelReading(
            name=name,
            kind="equipment",
            confidence=1.0,
            raw_text="packet",
            elite=_parse_beq_elite(e),
            panel_opened=True,
        )
    return {
        "board": board,
        "summons": summons,
        "bench": bench,
        "equip_bag": equip_bag,
        "bench_slots": sorted(bench.keys()),
    }


def sync_controller_ledger_from_packet(
    owner: Any,
    snapshot: dict[str, Any],
    st: LiveScreenState,
    *,
    brain: Any = None,
    map_id: str | None = None,
) -> None:
    """把抓包真值非锁定地同步进 main.py 控制器的盘面账本。

    不写 brain._override_locked_fields，不覆盖人工锁；只更新本地记录，让决策看到的是抓包真值。
    """
    catalog = getattr(getattr(brain, "env", None), "catalog", None)
    cat_ops = getattr(catalog, "operators", None) if catalog is not None else None
    cat_eqs = getattr(catalog, "equipments", None) if catalog is not None else None
    cat_maps = getattr(catalog, "maps", None) if catalog is not None else None
    if map_id is None and cat_maps is not None:
        map_id = map_proto_map_id(snapshot.get("mapId"), cat_maps)

    known_summons = getattr(getattr(getattr(owner, "vision", None), "matcher", None), "summon_names", None)
    entries = build_ledger_entries(
        snapshot,
        catalog_operators=cat_ops,
        catalog_equipments=cat_eqs,
        known_summons=known_summons,
    )
    board_rows = entries["board"]
    summon_cells: dict[tuple[int, int], str] = dict(entries["summons"])
    locked_fields = set(getattr(owner, "_override_locked_fields", ()) or ())

    # 1) 控制器棋盘记录（含召唤物占位全量同步，避免旧回合/旧局召唤物残留）
    if "board" not in locked_fields and not getattr(owner, "_pending_board_merges", None):
        owner.board_unit_records = {(r["col"], r["row"]): r["name"] for r in board_rows}
        owner.summon_board_cells = summon_cells
        owner.occupied_board_cells = {(r["col"], r["row"]) for r in board_rows} | set(summon_cells.keys())
        owner.board_unit_meta.clear()
        setter = getattr(owner, "_set_board_unit_meta", None)
        for r in board_rows:
            cell = (r["col"], r["row"])
            if callable(setter):
                setter(
                    cell, r["name"], elite=r["elite"], facing=r["facing"], equips=r["equips"],
                    source="packet", confidence=1.0, uncertain=False, inspect_status="confirmed",
                )
        # 场上干员装备归属映射（同名多实例时按各自身份累加，上限 2）
        eq_by_unit: dict[str, list[str]] = {}
        for r in board_rows:
            lst = eq_by_unit.setdefault(r["name"], [])
            for e0 in r["equips"]:
                if e0 not in lst and len(lst) < 2:
                    lst.append(e0)
        for _bs, _bm in entries["bench"].items():
            lst = eq_by_unit.setdefault(_bm["name"], [])
            for e0 in _bm["equips"]:
                if e0 not in lst and len(lst) < 2:
                    lst.append(e0)
        owner.unit_equipped_items = eq_by_unit

    # 2) 整备区记录
    if "bench" not in locked_fields:
        owner.live_bench_slots = [(s, row["name"]) for s, row in sorted(entries["bench"].items())]
        owner.live_bench_meta = dict(entries["bench"])
        owner._last_detected_bench_occ = sorted(entries["bench"].keys())
        owner._last_bench_readings = [
            BenchSlotReading(
                slot=s, occupied=True, name=row["name"], elite=1 if row["elite"] else 0,
                confidence=1.0, uncertain=False, inspect_status="confirmed",
            )
            for s, row in sorted(entries["bench"].items())
        ]

    # 3) 地面装备背包记录
    if "equip_bag" not in locked_fields:
        owner._inspected_equip_cache = dict(entries["equip_bag"])
        owner._equip_inspect_status = {s: "confirmed" for s in entries["equip_bag"]}
        owner._last_detected_equip_occ = sorted(entries["equip_bag"].keys())
        owner._last_equip_readings = [
            EquipSlotReading(
                slot=s,
                occupied=True,
                occluded=False,
                name=str(rd.name or ""),
                kind="equipment",
                equip_role=str(getattr(rd, "equip_role", "any") or "any"),
                confidence=1.0,
                uncertain=False,
                inspect_status="confirmed",
            )
            for s, rd in sorted(entries["equip_bag"].items())
        ]

    # 3.5) 盟约层数全量口径提取（未出现的旧局盟约清零）
    raw_covs = snapshot.get("covenants")
    st_covs = getattr(st, "covenant_layers", None)
    has_layers_snapshot = False
    incoming_layers: dict[str, int] = {}
    if isinstance(st_covs, dict) and (st_covs or not isinstance(raw_covs, dict)):
        has_layers_snapshot = True
        incoming_layers = {
            str(k0): max(0, int(v0))
            for k0, v0 in st_covs.items()
            if isinstance(v0, (int, float)) and not isinstance(v0, bool)
        }
    elif isinstance(raw_covs, dict):
        has_layers_snapshot = True
        incoming_layers = {
            str(k0): max(0, int(v0))
            for k0, v0 in raw_covs.items()
            if isinstance(v0, (int, float)) and not isinstance(v0, bool)
        }

    cat_cov = getattr(catalog, "cov_index", None) if catalog is not None else None
    if cat_cov:
        filtered_layers = {k0: v0 for k0, v0 in incoming_layers.items() if k0 in cat_cov}
    else:
        filtered_layers = dict(incoming_layers)

    if "layers" not in locked_fields and has_layers_snapshot and hasattr(owner, "match_layers"):
        try:
            new_owner_layers = {k0: v0 for k0, v0 in filtered_layers.items() if v0 > 0}
            if isinstance(owner.match_layers, dict):
                owner.match_layers.clear()
                owner.match_layers.update(new_owner_layers)
            else:
                owner.match_layers = new_owner_layers
        except Exception:
            pass

    # 4) 大脑影子环境同步（尊重 override 锁）
    if brain is not None:
        eff_map = map_id or getattr(owner, "match_map_id", None)
        try:
            if eff_map and cat_maps is not None and eff_map in cat_maps and getattr(owner, "match_map_id", None) != eff_map:
                owner.match_map_id = eff_map
        except Exception:
            pass
        if hasattr(brain, "sync_live_state"):
            try:
                brain.sync_live_state(
                    st,
                    map_id=None if ("map_id" in locked_fields or not eff_map) else eff_map,
                    banned_core=getattr(owner, "match_banned_core", None) or None,
                    banned_add=getattr(owner, "match_banned_add", None) or None,
                )
            except Exception:
                pass
        brain_locked = set(getattr(brain, "_override_locked_fields", ()) or ())
        if "board" not in locked_fields and "board" not in brain_locked and hasattr(brain, "apply_memory_override"):
            try:
                brain.apply_memory_override({"board": [dict(r) for r in board_rows]})
                if hasattr(brain, "clear_memory_override"):
                    brain.clear_memory_override(["board"])
            except Exception:
                pass
        if "bench" not in locked_fields and "bench" not in brain_locked and hasattr(brain, "apply_memory_override"):
            bench_payload = [
                {"slot": s, "name": r["name"], "elite": r["elite"], "equips": r["equips"]}
                for s, r in sorted(entries["bench"].items())
            ]
            try:
                brain.apply_memory_override({"bench": bench_payload})
                if hasattr(brain, "clear_memory_override"):
                    brain.clear_memory_override(["bench"])
            except Exception:
                pass
        if "equip_bag" not in locked_fields and "equip_bag" not in brain_locked:
            equip_payload = [
                {"slot": s, "name": rd.name, "elite": bool(rd.elite)}
                for s, rd in sorted(entries["equip_bag"].items())
                if rd is not None and rd.name
            ]
            env_obj = getattr(brain, "env", None)
            bag_before = getattr(env_obj, "equip_bag", None) if env_obj is not None else None
            synced_bag = False
            if hasattr(brain, "apply_memory_override"):
                try:
                    brain.apply_memory_override({"equip_bag": equip_payload})
                    if hasattr(brain, "clear_memory_override"):
                        brain.clear_memory_override(["equip_bag"])
                    synced_bag = True
                except Exception:
                    pass
            if env_obj is not None and hasattr(env_obj, "equip_bag") and (
                not synced_bag or getattr(env_obj, "equip_bag", None) is bag_before
            ):
                if cat_eqs is not None:
                    try:
                        try:
                            from env import EquipInst
                        except ImportError:
                            from stronghold_rl_ai.env import EquipInst

                        new_bag = []
                        for item in equip_payload:
                            eq_sp = cat_eqs.get(item["name"])
                            if eq_sp is not None:
                                new_bag.append(EquipInst(spec=eq_sp, elite=bool(item["elite"])))
                        env_obj.equip_bag = new_bag[:5]
                    except Exception:
                        pass
        if "layers" not in locked_fields and "layers" not in brain_locked and has_layers_snapshot:
            env_obj = getattr(brain, "env", None)
            env_layers = getattr(env_obj, "layers", None) if env_obj is not None else None
            if isinstance(env_layers, dict):
                try:
                    for cov_k in list(env_layers.keys()):
                        env_layers[cov_k] = 0
                    for k0, v0 in filtered_layers.items():
                        env_layers[k0] = max(0, int(v0))
                except Exception:
                    pass
        if getattr(st, "hp", None) is not None and "hp" not in brain_locked:
            try:
                brain.env.hp = max(0, int(st.hp))
                if brain.env.hp > brain.env.max_hp:
                    brain.env.max_hp = brain.env.hp
            except Exception:
                pass
