"""
===============================================================================
自定义预设阵容持久化、校验与地图适配模块（preset_store.py）
===============================================================================
职责：
  - 将主人手摆的多套预设阵容独立保存在 `stronghold_maa/presets/custom_presets.json`
    （与 `debug/` 彻底隔离，点击「清理缓存」绝不会误删预设）；
  - 严格校验干员名、坐标 (0..6, 0..3)、朝向、优先级、模式与坐标冲突；
  - 提供按 `mtime_ns` 缓存的零开销热读取（实机托管无需重启即可在下一回合生效）；
  - 提供针对当前官方地图的地形合法性检查（近战禁上高台 H / 禁障碍格 X）与自动提醒。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

VALID_FACINGS: tuple[str, ...] = ("right", "left", "up", "down")
VALID_PRIORITIES: tuple[str, ...] = ("must", "high", "flex")
VALID_MODES: tuple[str, ...] = ("assist", "strict")
PRIORITY_WEIGHT: dict[str, int] = {"must": 3, "high": 2, "flex": 1}
PRIORITY_DEPLOY_BONUS: dict[str, float] = {"must": 140.0, "high": 110.0, "flex": 80.0}
RESERVE_DEPLOY_BONUS: float = 32.0

MAX_PRESETS = 40
MAX_BOARD_UNITS = 12
MAX_RESERVE_OPS = 16
MAX_NAME_LEN = 40
MAX_NOTES_LEN = 200

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,48}$")


def default_presets_state() -> dict[str, Any]:
    return {
        "version": 1,
        "active_id": "",
        "enabled": False,
        "presets": [],
    }


def _now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _strict_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val != val or not val.is_integer():
            return None
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"-?\d+", s):
            try:
                return int(s)
            except ValueError:
                return None
    return None


def normalize_and_validate_preset(
    raw: Any,
    valid_operators: set[str] | dict[str, Any],
    valid_map_ids: set[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """校验并规范化单条预设阵容对象；成功返回 (preset, None)，失败返回 (None, 中文错误说明)。"""
    if not isinstance(raw, dict):
        return None, "预设数据必须为 JSON 对象"

    raw_id = str(raw.get("id") or "").strip()
    if raw_id:
        if not _ID_RE.match(raw_id):
            return None, "预设 ID 仅允许字母、数字、下划线或短横线（2 到 48 位）"
        preset_id = raw_id
    else:
        preset_id = f"preset_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    name = str(raw.get("name") or "").strip()
    if not name:
        return None, "请先填写预设阵容名称"
    if len(name) > MAX_NAME_LEN:
        return None, f"预设名称不能超过 {MAX_NAME_LEN} 个字符"

    map_id = str(raw.get("map_id") or "").strip()
    if map_id and valid_map_ids is not None and map_id not in valid_map_ids:
        return None, f"未知的地图 ID：{map_id}"

    mode = str(raw.get("mode") or "assist").strip().lower()
    if mode not in VALID_MODES:
        return None, f"非法执行模式：{mode}（仅支持 assist / strict）"

    lock_positions = bool(raw.get("lock_positions", True))
    auto_sell_non_preset = bool(raw.get("auto_sell_non_preset", False))
    buy_extra_copies = bool(raw.get("buy_extra_copies", True))
    notes = str(raw.get("notes") or "").strip()[:MAX_NOTES_LEN]

    raw_units = raw.get("units")
    if raw_units is None:
        raw_units = []
    if not isinstance(raw_units, list):
        return None, "units 字段必须为数组"
    if len(raw_units) > MAX_BOARD_UNITS:
        return None, f"棋盘预设干员最多 {MAX_BOARD_UNITS} 名"

    units: list[dict[str, Any]] = []
    used_cells: set[tuple[int, int]] = set()
    for idx, item in enumerate(raw_units):
        if not isinstance(item, dict):
            return None, f"第 {idx + 1} 个预设干员条目格式错误"
        op_name = str(item.get("name") or "").strip()
        if not op_name:
            return None, f"第 {idx + 1} 个预设干员缺少名称"
        if op_name not in valid_operators:
            return None, f"未知干员名：{op_name}"
        col = _strict_int(item.get("col"))
        row = _strict_int(item.get("row"))
        if col is None or row is None or not (0 <= col <= 6) or not (0 <= row <= 3):
            return None, f"干员「{op_name}」坐标越界（允许 col 0–6, row 0–3）"
        if (col, row) in used_cells:
            return None, f"坐标 ({col},{row}) 存在重复摆位冲突"
        used_cells.add((col, row))
        facing = str(item.get("facing") or "right").strip().lower()
        if facing not in VALID_FACINGS:
            facing = "right"
        priority = str(item.get("priority") or "must").strip().lower()
        if priority not in VALID_PRIORITIES:
            priority = "must"
        elite_goal = bool(item.get("elite_goal", False))
        units.append(
            {
                "name": op_name,
                "col": int(col),
                "row": int(row),
                "facing": facing,
                "priority": priority,
                "elite_goal": elite_goal,
            }
        )

    raw_reserve = raw.get("reserve_ops")
    if raw_reserve is None:
        raw_reserve = []
    if not isinstance(raw_reserve, list):
        return None, "reserve_ops 字段必须为数组"
    reserve_ops: list[str] = []
    seen_res: set[str] = set()
    for rv in raw_reserve:
        rn = str(rv or "").strip()
        if not rn or rn in seen_res:
            continue
        if rn not in valid_operators:
            return None, f"候补买牌池包含未知干员：{rn}"
        seen_res.add(rn)
        reserve_ops.append(rn)
        if len(reserve_ops) > MAX_RESERVE_OPS:
            return None, f"候补买牌干员最多 {MAX_RESERVE_OPS} 名"

    if not units and not reserve_ops:
        return None, "请至少在虚拟网格上摆入 1 名干员，或添加 1 名候补买牌干员"

    units.sort(key=lambda u: (-PRIORITY_WEIGHT.get(u["priority"], 1), u["row"], u["col"], u["name"]))

    return (
        {
            "id": preset_id,
            "name": name,
            "map_id": map_id,
            "mode": mode,
            "lock_positions": lock_positions,
            "auto_sell_non_preset": auto_sell_non_preset,
            "buy_extra_copies": buy_extra_copies,
            "units": units,
            "reserve_ops": reserve_ops,
            "notes": notes,
            "updated_at": _now_str(),
        },
        None,
    )


def check_preset_map_warnings(
    preset: dict[str, Any] | None,
    map_data: Any,
    operators: dict[str, Any],
) -> list[str]:
    """检测预设在指定地图上的潜在不可部署格（非阻断，实机遇到时会自动回退到邻近合法格）。"""
    if not preset or map_data is None:
        return []
    tiles = getattr(map_data, "tiles", None)
    if not isinstance(tiles, dict) or not tiles:
        return []
    warns: list[str] = []
    for u in preset.get("units") or ():
        nm = str(u.get("name") or "")
        col = int(u.get("col", 0))
        row = int(u.get("row", 0))
        tile = tiles.get((col, row))
        spec = operators.get(nm)
        if tile is None:
            warns.append(f"「{nm}」所在 ({col},{row}) 在当前地图为不可部署障碍格，实机将自动改放邻近合法格")
        elif spec is not None and bool(getattr(spec, "is_melee", False)) and bool(getattr(tile, "is_high", False)):
            warns.append(f"近战干员「{nm}」位于高台格 ({col},{row})，实机将自动改放地面格")
    return warns


def build_preset_summary(state: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(state, dict):
        return {
            "enabled": False,
            "active_id": "",
            "name": "",
            "mode": "assist",
            "map_id": "",
            "unit_count": 0,
            "reserve_count": 0,
            "total_presets": 0,
        }
    presets = state.get("presets") if isinstance(state.get("presets"), list) else []
    active_id = str(state.get("active_id") or "")
    enabled = bool(state.get("enabled", False))
    active = next((p for p in presets if isinstance(p, dict) and str(p.get("id") or "") == active_id), None)
    if active is None:
        return {
            "enabled": False,
            "active_id": "",
            "name": "",
            "mode": "assist",
            "map_id": "",
            "unit_count": 0,
            "reserve_count": 0,
            "total_presets": len(presets),
        }
    return {
        "enabled": enabled,
        "active_id": active_id,
        "name": str(active.get("name") or ""),
        "mode": str(active.get("mode") or "assist"),
        "map_id": str(active.get("map_id") or ""),
        "unit_count": len(active.get("units") or ()),
        "reserve_count": len(active.get("reserve_ops") or ()),
        "total_presets": len(presets),
    }


def extract_active_preset(state: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(state, dict) or not bool(state.get("enabled", False)):
        return None
    active_id = str(state.get("active_id") or "").strip()
    if not active_id:
        return None
    for p in state.get("presets") or ():
        if isinstance(p, dict) and str(p.get("id") or "") == active_id:
            if (p.get("units") or ()) or (p.get("reserve_ops") or ()):
                return p
    return None


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.json")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(3):
            try:
                os.replace(str(tmp), str(path))
                break
            except PermissionError:
                if attempt < 2:
                    time.sleep(0.02)
                else:
                    raise
    finally:
        if tmp.is_file():
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


class PresetStoreReader:
    """带 mtime_ns 缓存的轻量预设读取器（供实机控制器与 Web 端共享，零多余磁盘 I/O）。"""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._mtime_ns: int = -1
        self._size: int = -1
        self._cache: dict[str, Any] = default_presets_state()

    def load_state(self) -> dict[str, Any]:
        try:
            if not self.path.is_file():
                with self._lock:
                    self._mtime_ns = -1
                    self._size = -1
                    self._cache = default_presets_state()
                    return json.loads(json.dumps(self._cache))
            st = self.path.stat()
            m_ns = int(st.st_mtime_ns)
            sz = int(st.st_size)
            with self._lock:
                if m_ns == self._mtime_ns and sz == self._size:
                    return json.loads(json.dumps(self._cache))
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return default_presets_state()
            presets = [p for p in (raw.get("presets") or []) if isinstance(p, dict) and p.get("id")]
            active_id = str(raw.get("active_id") or "").strip()
            if active_id and not any(str(p.get("id")) == active_id for p in presets):
                active_id = str(presets[0]["id"]) if presets else ""
            enabled = bool(raw.get("enabled", False)) and bool(active_id)
            clean = {
                "version": 1,
                "active_id": active_id,
                "enabled": enabled,
                "presets": presets[:MAX_PRESETS],
            }
            with self._lock:
                self._mtime_ns = m_ns
                self._size = sz
                self._cache = clean
                return json.loads(json.dumps(clean))
        except Exception:
            with self._lock:
                return json.loads(json.dumps(self._cache))

    def save_state(self, state: dict[str, Any]) -> dict[str, Any]:
        presets = [p for p in (state.get("presets") or []) if isinstance(p, dict) and p.get("id")][:MAX_PRESETS]
        active_id = str(state.get("active_id") or "").strip()
        if active_id and not any(str(p.get("id")) == active_id for p in presets):
            active_id = str(presets[0]["id"]) if presets else ""
        enabled = bool(state.get("enabled", False)) and bool(active_id)
        clean = {
            "version": 1,
            "active_id": active_id,
            "enabled": enabled,
            "presets": presets,
        }
        with self._lock:
            atomic_write_json(self.path, clean)
            try:
                st = self.path.stat()
                self._mtime_ns = int(st.st_mtime_ns)
                self._size = int(st.st_size)
            except OSError:
                self._mtime_ns = -1
                self._size = -1
            self._cache = clean
            return json.loads(json.dumps(clean))

    def get_active_preset(self) -> dict[str, Any] | None:
        return extract_active_preset(self.load_state())
