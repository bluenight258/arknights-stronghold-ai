"""
===============================================================================
实机识别区域（ROI）与窗口长宽比预设持久化模块（roi_store.py）
===============================================================================
职责：
  - 将用户的长宽比预设（auto / 16:9 / 16:10 / 20:9 / 21:9 / 4:3 / custom）、
    可选自定义有效画面视口 `viewport` 与 10 个核心识别框 `rois` 独立保存在
    `stronghold_maa/presets/roi_overrides.json`（与 `debug/` 隔离，清缓存不丢失）；
  - 提供零开销 `mtime_ns` 热读取，实机托管无需重启即可实时生效；
  - 提供自动黑边/宽屏暗边检测 `detect_active_viewport(image)`，在不改变任何
    标准 16:9 画面坐标的前提下，自动把带左右黑边（20:9 / 21:9）或上下黑边
    （16:10 / 4:3）的截图精确映射回内层 16:9 有效游戏区域。
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ASPECT_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "auto", "label": "自动适配（推荐 · 自动裁黑边）", "ratio": None, "desc": "标准 16:9 零改动；宽屏/平板自动检测黑边并居中适配 16:9 有效视口"},
    {"id": "16:9", "label": "16:9 标准（1280×720 / 1920×1080）", "ratio": 16.0 / 9.0, "desc": "铺满整帧 16:9，无视口裁切"},
    {"id": "16:10", "label": "16:10 宽屏/平板（1920×1200 等）", "ratio": 16.0 / 10.0, "desc": "按宽度贴合、上下居中留边映射 16:9 核心区"},
    {"id": "20:9", "label": "20:9 手机/模拟器（2400×1080 等）", "ratio": 20.0 / 9.0, "desc": "按高度贴合、左右居中裁去暗边映射 16:9 核心区"},
    {"id": "21:9", "label": "21:9 带鱼屏（2560×1080 等）", "ratio": 21.0 / 9.0, "desc": "按高度贴合、左右居中裁去宽屏留边映射 16:9 核心区"},
    {"id": "4:3", "label": "4:3 平板（iPad 等）", "ratio": 4.0 / 3.0, "desc": "按宽度贴合、上下居中映射 16:9 核心区"},
    {"id": "custom", "label": "自定义有效视口 / 手动框选", "ratio": None, "desc": "完全按用户拖拽的有效视口与各识别区相对坐标生效"},
)
VALID_ASPECT_MODES: frozenset[str] = frozenset(p["id"] for p in ASPECT_PRESETS)

ROI_NODE_DEFS: tuple[dict[str, str], ...] = (
    {"key": "viewport", "label": "有效游戏画面（去黑边主框）", "group": "viewport", "hint": "包住实际 16:9 游戏画面（不含左右/上下黑边）"},
    {"key": "top_banner", "label": "顶部回合与阶段栏", "group": "ocr", "hint": "包含「回合 X」与「休息一下 / 作战中」"},
    {"key": "hp_box", "label": "顶部生命值数字", "group": "ocr", "hint": "保护塔图标与当前血量数字"},
    {"key": "covenant_bar", "label": "顶部盟约图标与层数条", "group": "ocr", "hint": "所有激活盟约圆环、层数数字与盟约名"},
    {"key": "ready_button", "label": "右上准备就绪按钮", "group": "ocr", "hint": "「准备就绪」绿色按钮区域"},
    {"key": "money_box", "label": "右下资金数字", "group": "ocr", "hint": "仅框住纯数字（避开左侧菱形金币图标）"},
    {"key": "right_controls", "label": "右侧控制与可放人数区", "group": "ocr", "hint": "「剩余可放置角色」、冻结、刷新按钮"},
    {"key": "board_area", "label": "战斗棋盘 7×4 外框", "group": "board", "hint": "覆盖 7 列 4 行可部署棋盘外接区域（商店展开态）"},
    {"key": "equip_row", "label": "第 4 行 5 格装备区", "group": "board", "hint": "覆盖底部 5 个装备格横条（商店展开态）"},
    {"key": "hand_area", "label": "整备区 10 格横条", "group": "board", "hint": "覆盖 10 个待部署干员槽位"},
    {"key": "classic_cards", "label": "经典商店六格", "group": "ocr", "hint": "框住最左至最右的六个商品位（含空位）。用Ⅳ本以上展开的商店校准，不含升级牌和企鹅。价签、卡名和确认区会随框同步移动。"},
    {"key": "shop_strip", "label": "底部商店与升级条", "group": "ocr", "hint": "包含升级卡价格与 6 张商店卡完整区域"},
)
VALID_ROI_KEYS: frozenset[str] = frozenset(d["key"] for d in ROI_NODE_DEFS if d["key"] != "viewport")


def _now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def default_roi_config() -> dict[str, Any]:
    return {
        "version": 1,
        "aspect_mode": "auto",
        "viewport": None,
        "rois": {},
        "updated_at": "",
    }


def _clean_norm_rect(raw: Any, *, min_span: float = 0.015) -> list[float] | None:
    """校验归一化矩形 [nx, ny, nw, nh] ∈ [0, 1]^4，非法返回 None。"""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    vals: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            try:
                fv = float(item)
            except Exception:
                return None
        else:
            fv = float(item)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    nx, ny, nw, nh = vals
    nx = max(0.0, min(1.0 - min_span, nx))
    ny = max(0.0, min(1.0 - min_span, ny))
    nw = max(min_span, min(1.0 - nx, nw))
    nh = max(min_span, min(1.0 - ny, nh))
    return [round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)]


def normalize_and_validate_roi_config(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """校验并规范化 ROI 配置；成功返回 (config, None)，失败返回 (None, 中文错误原因)。"""
    if not isinstance(raw, dict):
        return None, "ROI 配置必须为 JSON 对象"
    mode = str(raw.get("aspect_mode") or "auto").strip().lower()
    if mode not in VALID_ASPECT_MODES:
        return None, f"不支持的长宽比模式：{mode}"

    raw_vp = raw.get("viewport")
    vp_clean: list[float] | None = None
    if raw_vp is not None:
        vp_clean = _clean_norm_rect(raw_vp, min_span=0.35)
        if vp_clean is None:
            return None, "viewport 必须为合法的 4 元归一化数组 [x, y, w, h]（宽高 >= 0.35）"
        # 仅在 auto / 16:9 模式下将完整画面折为 None；custom 模式必须完整保留 [0.0, 0.0, 1.0, 1.0] 以支持非 16:9 全屏校准。
        if mode in ("auto", "16:9") and vp_clean == [0.0, 0.0, 1.0, 1.0]:
            vp_clean = None

    raw_rois = raw.get("rois")
    if raw_rois is None:
        raw_rois = {}
    if not isinstance(raw_rois, dict):
        return None, "rois 字段必须为对象字典"
    rois_clean: dict[str, list[float]] = {}
    for k, v in raw_rois.items():
        ks = str(k or "").strip()
        if ks not in VALID_ROI_KEYS:
            continue
        if v is None:
            continue
        rc = _clean_norm_rect(v, min_span=0.015)
        if rc is None:
            return None, f"识别区「{ks}」坐标格式非法，需为 [x, y, w, h] 归一化数组"
        if ks == "classic_cards" and (rc[2] < 0.30 or rc[3] < 0.10):
            return None, "经典商店请框住全部六个商品位，不要只框一张卡"
        rois_clean[ks] = rc

    return (
        {
            "version": 1,
            "aspect_mode": mode,
            "viewport": vp_clean,
            "rois": rois_clean,
            "updated_at": _now_str(),
        },
        None,
    )


def compute_preset_viewport(width: int, height: int, aspect_mode: str = "auto") -> tuple[int, int, int, int]:
    """
    根据分辨率与长宽比预设推算内层 16:9 有效游戏视口 (vx, vy, vw, vh)。
      - 标准 16:9（误差 <= 2.5%）始终原样返回 (0, 0, width, height)，保证 0 像素漂移；
      - 宽于 16:9（如 20:9 / 21:9）：按高度贴合、左右居中裁出 16:9；
      - 高于 16:9（如 16:10 / 4:3）：按宽度贴合、上下居中裁出 16:9。
    """
    w = max(1, int(width))
    h = max(1, int(height))
    mode = str(aspect_mode or "auto").strip().lower()
    if mode == "16:9":
        return (0, 0, w, h)
    ar = w / float(h)
    target = 16.0 / 9.0
    if abs(ar - target) <= 0.045:
        return (0, 0, w, h)
    if ar > target:
        vw = max(1, min(w, int(round(h * target))))
        vx = max(0, (w - vw) // 2)
        return (vx, 0, vw, h)
    vh = max(1, min(h, int(round(w / target))))
    vy = max(0, (h - vh) // 2)
    return (0, vy, w, vh)


def detect_active_viewport(image: Any, *, dark_thresh: float = 28.0) -> tuple[int, int, int, int] | None:
    """
    自动检测截图四周的黑边 / 明日方舟宽屏暗边（如 19.5:9 / 20:9 / 21:9 左右带 `-` 刻度的暗条），
    返回有效游戏画面像素矩形 (vx, vy, vw, vh)；无黑边的标准帧保持原尺寸，全黑帧返回 None。
    """
    if not isinstance(image, np.ndarray) or image.ndim < 2:
        return None
    h, w = image.shape[:2]
    if w < 160 or h < 90:
        return None
    ar = w / float(h)
    target = 16.0 / 9.0

    # 全黑/纯暗测试帧直接跳过，避免把空白合成图裁坏
    mid = image[h // 4 : max(h // 4 + 1, (3 * h) // 4), w // 4 : max(w // 4 + 1, (3 * w) // 4)]
    if float(mid.mean()) < 18.0:
        return None

    # 有些采集源将 16:9 内容等比缩小后四周补黑，外框比例不能证明画面铺满。
    # 仅接受四边均接近纯黑、对称且内部仍为 16:9 的边框，避免把暗色地图当成黑边。
    if abs(ar - target) <= 0.045:
        outer = (image[:5], image[-5:], image[:, :5], image[:, -5:])
        if any(float(edge.mean()) > 8 for edge in outer):
            return (0, 0, w, h)
        lum = image.max(axis=2) if image.ndim == 3 else image
        rows = np.flatnonzero(lum.mean(axis=1) > 12)
        cols = np.flatnonzero(lum.mean(axis=0) > 12)
        if rows.size and cols.size:
            left, top = int(cols[0]), int(rows[0])
            right, bottom = w - int(cols[-1]) - 1, h - int(rows[-1]) - 1
            cw, ch = w - left - right, h - top - bottom
            if (min(left, right, top, bottom) >= 6 and cw >= 0.60 * w and ch >= 0.60 * h
                    and abs(left - right) <= 3 and abs(top - bottom) <= 3
                    and abs(cw / ch - target) < 0.02):
                return (left, top, cw, ch)
        return (0, 0, w, h)

    if image.ndim == 3:
        lum = image.max(axis=2)
    else:
        lum = image

    # Genuine black letterboxing takes precedence over a dark game HUD.
    # In particular, the classic top bar and the left detail panel can be
    # darker than dark_thresh for another 10–20 pixels inside the viewport.
    axis = 0 if ar > target else 1
    means = lum.mean(axis=axis)
    visible = np.flatnonzero(means > 8.0)
    if visible.size:
        start, end = int(visible[0]), int(visible[-1]) + 1
        trailing = len(means) - end
        inner = end - start
        ratio = inner / h if axis == 0 else w / inner
        if min(start, trailing) >= 6 and abs(start - trailing) <= 3 and abs(ratio - target) < 0.012:
            return (start, 0, inner, h) if axis == 0 else (0, start, w, inner)

    # 仅在确实存在对称暗边或非 16:9 时裁切
    if ar > target + 0.045:
        band = lum[int(h * 0.14) : max(int(h * 0.14) + 1, int(h * 0.86)), :]
        col_mean = band.mean(axis=0)
        max_trim = int(w * 0.22)
        left = 0
        while left < max_trim and col_mean[left] <= dark_thresh:
            left += 1
        right = w - 1
        while (w - 1 - right) < max_trim and col_mean[right] <= dark_thresh:
            right -= 1
        cw = right - left + 1
        # 若检测到真实左右黑边且裁后接近 16:9，则采用精确黑边；否则居中按高度贴合 16:9
        if (left >= 6 or (w - 1 - right) >= 6) and cw >= int(h * 1.55):
            if abs(cw / float(h) - target) <= 0.08:
                return (left, 0, cw, h)
        return compute_preset_viewport(w, h, "auto")

    if ar < target - 0.045:
        band = lum[:, int(w * 0.14) : max(int(w * 0.14) + 1, int(w * 0.86))]
        row_mean = band.mean(axis=1)
        max_trim = int(h * 0.22)
        top = 0
        while top < max_trim and row_mean[top] <= dark_thresh:
            top += 1
        bot = h - 1
        while (h - 1 - bot) < max_trim and row_mean[bot] <= dark_thresh:
            bot -= 1
        ch = bot - top + 1
        if (top >= 6 or (h - 1 - bot) >= 6) and ch >= int(w * 0.45):
            if abs(w / float(ch) - target) <= 0.08:
                return (0, top, w, ch)
        return compute_preset_viewport(w, h, "auto")

    return (0, 0, w, h)


def atomic_write_roi_json(path: Path, data: dict[str, Any]) -> None:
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


class RoiConfigReader:
    """带 mtime_ns 缓存的轻量 ROI 配置热读取器（供 StrongholdGeometry 与 Web 端共享）。"""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._mtime_ns: int = -1
        self._size: int = -1
        self._cache: dict[str, Any] = default_roi_config()

    def load(self) -> dict[str, Any]:
        try:
            if not self.path.is_file():
                with self._lock:
                    self._mtime_ns = -1
                    self._size = -1
                    self._cache = default_roi_config()
                    return json.loads(json.dumps(self._cache))
            st = self.path.stat()
            m_ns = int(st.st_mtime_ns)
            sz = int(st.st_size)
            with self._lock:
                if m_ns == self._mtime_ns and sz == self._size:
                    return json.loads(json.dumps(self._cache))
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            norm, err = normalize_and_validate_roi_config(raw)
            cfg = norm if (err is None and norm is not None) else default_roi_config()
            with self._lock:
                self._mtime_ns = m_ns
                self._size = sz
                self._cache = cfg
                return json.loads(json.dumps(self._cache))
        except Exception:
            with self._lock:
                return json.loads(json.dumps(self._cache))

    def save(self, raw: Any) -> tuple[dict[str, Any] | None, str | None]:
        norm, err = normalize_and_validate_roi_config(raw)
        if err is not None or norm is None:
            return None, err
        with self._lock:
            atomic_write_roi_json(self.path, norm)
            try:
                st = self.path.stat()
                self._mtime_ns = int(st.st_mtime_ns)
                self._size = int(st.st_size)
            except Exception:
                self._mtime_ns = -1
                self._size = -1
            self._cache = norm
            return json.loads(json.dumps(norm)), None

    def reset(self, *, aspect_mode: str = "auto") -> dict[str, Any]:
        mode = str(aspect_mode or "auto").strip().lower()
        if mode not in VALID_ASPECT_MODES:
            mode = "auto"
        cfg = default_roi_config()
        cfg["aspect_mode"] = mode
        cfg["updated_at"] = _now_str()
        saved, _ = self.save(cfg)
        return saved or cfg
