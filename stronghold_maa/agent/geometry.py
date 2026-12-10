"""
===============================================================================
卫戍协议多比例自适应坐标与透视单应投影引擎（geometry.py）
===============================================================================
完全对齐官方实机布局（garrison_maps.json cameras + ShopLayout + ActionCompiler）：
  - 标准 16:9（1280×720 / 1920×1080 / 2560×1440）零像素偏移；
  - 支持自动检测宽屏/平板黑边（20:9 / 21:9 左右暗边、16:10 / 4:3 上下留边）并映射到
    内层 16:9 有效游戏视口，同时支持长宽比预设与用户自定义 ROI 覆盖（presets/roi_overrides.json）；
  - 使用 OpenCV 单应矩阵（Homography）精确映射 7×4 战斗棋盘格、第 4 行 5 格装备区、
    10 格整备区、商店 6 张卡位、刷新/冻结/升本/准备/出售区以及干员落格定朝向向量；
  - 完整处理「商店展开态拖干员自动切换放大镜头（expanded -> collapsed）」的落点补偿。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agent.roi_store import (
    RoiConfigReader,
    compute_preset_viewport,
    default_roi_config,
    detect_active_viewport,
    normalize_and_validate_roi_config,
)

_DEFAULT_ROI_PATH = Path(__file__).resolve().parent.parent / "presets" / "roi_overrides.json"
_UNSET = object()


@dataclass(frozen=True)
class PixelPoint:
    x: int
    y: int


@dataclass(frozen=True)
class PixelRect:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> PixelPoint:
        return PixelPoint(self.x + self.w // 2, self.y + self.h // 2)

    def to_roi(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]

    def to_norm_rect(self, width: int, height: int) -> list[float]:
        """将像素矩形钳制并归一化到 [0.0, 1.0]^4，返回 [nx, ny, nw, nh]。"""
        w_safe = max(1, int(width))
        h_safe = max(1, int(height))
        x1 = max(0.0, min(float(w_safe), float(self.x)))
        y1 = max(0.0, min(float(h_safe), float(self.y)))
        x2 = max(x1, min(float(w_safe), float(self.x + self.w)))
        y2 = max(y1, min(float(h_safe), float(self.y + self.h)))
        nx = round(max(0.0, min(1.0, x1 / w_safe)), 4)
        ny = round(max(0.0, min(1.0, y1 / h_safe)), 4)
        nw = round(max(0.0, min(1.0 - nx, (x2 - x1) / w_safe)), 4)
        nh = round(max(0.0, min(1.0 - ny, (y2 - y1) / h_safe)), 4)
        if nx + nw > 1.0:
            nw = max(0.0, round(1.0 - nx, 4))
        if ny + nh > 1.0:
            nh = max(0.0, round(1.0 - ny, 4))
        return [nx, ny, nw, nh]


class BoardHomography:
    """将网格坐标 (col, row) 精确透视投影到归一化屏幕坐标 (nx, ny) ∈ [0, 1]^2。"""

    def __init__(self, corner_pairs: list[tuple[tuple[float, float], tuple[float, float]]]):
        src = np.array([p[0] for p in corner_pairs], dtype=np.float32)
        dst = np.array([p[1] for p in corner_pairs], dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(src, dst)

    def project_norm(self, col: float, row: float) -> tuple[float, float]:
        pt = np.array([[[col, row]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.matrix)
        return float(out[0, 0, 0]), float(out[0, 0, 1])

    def project_px(
        self,
        col: float,
        row: float,
        width: int,
        height: int,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> PixelPoint:
        nx, ny = self.project_norm(col, row)
        return PixelPoint(offset_x + int(round(nx * width)), offset_y + int(round(ny * height)))


class StrongholdGeometry:
    """卫戍协议全界面坐标与手势投影计算器（支持多长宽比视口与热重载自定义 ROI）。"""

    def __init__(self, data_dir: Path, *, roi_config_path: Any = _UNSET):
        maps_raw = json.loads((data_dir / "garrison_maps.json").read_text(encoding="utf-8"))
        cams = maps_raw["cameras"]
        self.collapsed = BoardHomography([((p[0][0], p[0][1]), (p[1][0], p[1][1])) for p in cams["collapsed"]])
        self.expanded = BoardHomography([((p[0][0], p[0][1]), (p[1][0], p[1][1])) for p in cams["expanded"]])
        if roi_config_path is _UNSET:
            self._roi_reader: RoiConfigReader | None = RoiConfigReader(_DEFAULT_ROI_PATH)
        elif roi_config_path is None:
            self._roi_reader = None
        else:
            self._roi_reader = RoiConfigReader(Path(roi_config_path))
        self._manual_roi_cfg: dict[str, Any] | None = None
        # 自动黑边检测缓存：(frame_w, frame_h, vx, vy, vw, vh)
        self._auto_vp_cache: tuple[int, int, int, int, int, int] | None = None

    def get_roi_config(self) -> dict[str, Any]:
        if self._manual_roi_cfg is not None:
            return self._manual_roi_cfg
        if self._roi_reader is not None:
            return self._roi_reader.load()
        return default_roi_config()

    def set_roi_config(self, raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
        """在内存中覆盖 ROI 配置（传入 None 则恢复跟随磁盘 presets/roi_overrides.json）。"""
        if raw_cfg is None:
            self._manual_roi_cfg = None
            return self.get_roi_config()
        norm, err = normalize_and_validate_roi_config(raw_cfg)
        if err is not None or norm is None:
            raise ValueError(err or "非法 ROI 配置")
        self._manual_roi_cfg = norm
        return norm

    def set_active_viewport(self, frame_w: int, frame_h: int, vx: int, vy: int, vw: int, vh: int) -> None:
        fw, fh = max(1, int(frame_w)), max(1, int(frame_h))
        x = max(0, min(fw - 1, int(vx)))
        y = max(0, min(fh - 1, int(vy)))
        w = max(1, min(fw - x, int(vw)))
        h = max(1, min(fh - y, int(vh)))
        self._auto_vp_cache = (fw, fh, x, y, w, h)

    def clear_active_viewport(self) -> None:
        self._auto_vp_cache = None

    def update_viewport_from_image(self, image: Any) -> tuple[int, int, int, int]:
        """从实机截图刷新自动黑边视口缓存，并返回最终生效的 (vx, vy, vw, vh)。"""
        if not isinstance(image, np.ndarray) or image.ndim < 2:
            return (0, 0, 1280, 720)
        h, w = image.shape[:2]
        cfg = self.get_roi_config()
        if cfg.get("aspect_mode", "auto") == "auto" and not cfg.get("viewport"):
            det = detect_active_viewport(image)
            if det is not None:
                self.set_active_viewport(w, h, *det)
        return self.resolve_viewport(w, h)

    def resolve_viewport(self, width: int, height: int, *, ignore_overrides: bool = False) -> tuple[int, int, int, int]:
        """解析当前帧的有效 16:9 游戏视口 (vx, vy, vw, vh)。标准 16:9 无覆盖时恒返回 (0, 0, width, height)。"""
        w = max(1, int(width))
        h = max(1, int(height))
        cfg = self.get_roi_config()
        mode = str(cfg.get("aspect_mode") or "auto").strip().lower()
        if not ignore_overrides and mode != "16:9":
            vp_norm = cfg.get("viewport")
            if isinstance(vp_norm, (list, tuple)) and len(vp_norm) == 4:
                vx = max(0, min(w - 1, int(round(float(vp_norm[0]) * w))))
                vy = max(0, min(h - 1, int(round(float(vp_norm[1]) * h))))
                vw = max(1, min(w - vx, int(round(float(vp_norm[2]) * w))))
                vh = max(1, min(h - vy, int(round(float(vp_norm[3]) * h))))
                return (vx, vy, vw, vh)
        if mode == "auto" and self._auto_vp_cache is not None:
            cw, ch, vx, vy, vw, vh = self._auto_vp_cache
            if cw == w and ch == h:
                return (vx, vy, vw, vh)
        return compute_preset_viewport(w, h, mode)

    def _override_rect(self, key: str, w: int, h: int, *, ignore_overrides: bool = False) -> PixelRect | None:
        if ignore_overrides:
            return None
        rois = self.get_roi_config().get("rois")
        if not isinstance(rois, dict):
            return None
        rc = rois.get(key)
        if not isinstance(rc, (list, tuple)) or len(rc) != 4:
            return None
        nx, ny, nw, nh = float(rc[0]), float(rc[1]), float(rc[2]), float(rc[3])
        x1 = int(round(nx * w))
        y1 = int(round(ny * h))
        x2 = int(round((nx + nw) * w))
        y2 = int(round((ny + nh) * h))
        return self._clamp_rect(x1, y1, x2, y2, w, h)

    def _raw_board_bbox(self, w: int, h: int, *, shop_expanded: bool) -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        pts = (
            cam.project_px(0, 0, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(7, 0, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(7, 4, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(0, 4, vw, vh, offset_x=vx, offset_y=vy),
        )
        return self._clamp_rect(
            min(p.x for p in pts),
            min(p.y for p in pts),
            max(p.x for p in pts),
            max(p.y for p in pts),
            w,
            h,
        )

    def _remap_board_pt(self, pt: PixelPoint, w: int, h: int, *, shop_expanded: bool) -> PixelPoint:
        ovr = self._override_rect("board_area", w, h) if shop_expanded else None
        if ovr is None:
            return pt
        base = self._raw_board_bbox(w, h, shop_expanded=True)
        rx = (pt.x - base.x) / max(1.0, float(base.w))
        ry = (pt.y - base.y) / max(1.0, float(base.h))
        nx = ovr.x + int(round(rx * ovr.w))
        ny = ovr.y + int(round(ry * ovr.h))
        return PixelPoint(max(0, min(w - 1, nx)), max(0, min(h - 1, ny)))

    @staticmethod
    def base_scale(width: int, height: int) -> float:
        return min(width / 1920.0, height / 1080.0)

    def hud_point(
        self,
        width: int,
        height: int,
        right_px: float,
        y_px: float,
        *,
        from_bottom: bool = True,
        ui_scale: float = 1.0,
    ) -> PixelPoint:
        vx, vy, vw, vh = self.resolve_viewport(width, height)
        s = self.base_scale(vw, vh) * ui_scale
        x = vx + vw - right_px * s
        y = (vy + vh - y_px * s) if from_bottom else (vy + y_px * s)
        return PixelPoint(int(round(x)), int(round(y)))

    def center_point(self, width: int, height: int, x_1080: float, y_1080: float) -> PixelPoint:
        vx, vy, vw, vh = self.resolve_viewport(width, height)
        s = self.base_scale(vw, vh)
        x = vx + vw * 0.5 + (x_1080 - 960.0) * s
        y = vy + vh * 0.5 + (y_1080 - 540.0) * s
        return PixelPoint(int(round(x)), int(round(y)))

    # ── 常用 HUD 按钮精确坐标 ──────────────────────────────────────────────────
    def open_or_close_shop_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 121.0, 121.0, from_bottom=True, ui_scale=k)

    def refresh_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 120.0, 352.0, from_bottom=True, ui_scale=k)

    def freeze_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 320.0, 352.0, from_bottom=True, ui_scale=k)

    def ready_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        ovr = self._override_rect("ready_button", w, h)
        if ovr is not None:
            return ovr.center
        return self.hud_point(w, h, 120.0, 155.0, from_bottom=False, ui_scale=k)

    def active_strategy_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        """
        休整期右上角主动策略圆形图标中心（「准备就绪」正下方、「查看」按钮右侧，对齐 MatchStrategyReader.cs）：
          - 1920x1080 (k=1.0) 基准框 [w - 124*s, 259*s, 112*s, 112*s]，圆心 (1852, 315)，归一化 (0.9646, 0.2917)；
          - 1280x720  (k=1.0) 圆心 (1235, 210)；k=0.9 时按官方缩放锚点自适应为 (w - 72*s, 337*s)。
        """
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        bs = self.base_scale(vw, vh)
        if k <= 0.95:
            return PixelPoint(int(round(vx + vw - 72.0 * bs)), int(round(vy + 337.0 * bs)))
        return PixelPoint(int(round(vx + vw - 68.0 * bs)), int(round(vy + 315.0 * bs)))

    def sell_drop_zone(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 120.0, 105.0, from_bottom=True, ui_scale=k)

    def blank_dismiss_point(self, w: int, h: int) -> PixelPoint:
        return self.center_point(w, h, 1240.0, 240.0)

    # ── 商店 6 卡位与升级按钮矩形（对齐 ShopLayout.cs）────────────────────────────
    def shop_card_rect(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        top, bottom = (815.0, 1065.0) if theme == "terminal" else ((815.0, 1068.0) if theme == "ursus" else (808.0, 1070.0))
        bs = self.base_scale(vw, vh)
        s = bs * k
        anchor = (k - 1.0) * bs
        left = vx + vw - 960.0 * s + (-599.0 + slot * 220.0) * s - 72.0 * anchor
        y_top = vy + vh - (1080.0 - top) * s - 36.0 * anchor
        rw = 210.0 * s
        rh = (bottom - top) * s + 36.0 * anchor
        return PixelRect(int(round(left)), int(round(y_top)), int(round(rw)), int(round(rh)))

    def shop_card_tap(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        r = self.shop_card_rect(slot, w, h, k, theme)
        return PixelPoint(r.x + r.w // 2, int(round(r.y + r.h * 0.64)))

    def upgrade_btn_fallback(self, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        first = self.shop_card_rect(0, w, h, k, theme)
        s = self.base_scale(vw, vh) * k
        return PixelPoint(int(round(first.x - 85.0 * s)), int(round(vy + vh - 140.0 * s)))

    # ── 棋盘格 / 整备区 / 第 4 行装备区坐标 ──────────────────────────────────────
    def board_cell_point(
        self,
        col: int,
        row: int,
        w: int,
        h: int,
        *,
        shop_expanded: bool,
        is_drag_start: bool = False,
    ) -> PixelPoint:
        """
        棋盘格 (col 0..6, row 0..3) 像素点：
          - 拖拽起点取 row + 0.38（落于干员立绘身体中央，避免点到脚底弹出详情面板）；
          - 拖拽终点取 row + 0.50（格心）。
        """
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        pt = cam.project_px(col + 0.5, row + (0.38 if is_drag_start else 0.50), vw, vh, offset_x=vx, offset_y=vy)
        return self._remap_board_pt(pt, w, h, shop_expanded=shop_expanded)

    def bench_slot_point(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool, k: float = 1.0) -> PixelPoint:
        """整备区 0..9 号位（从左到右，游戏新买干员默认从最右 9 号位向左排队）身体正中坐标。"""
        idx = max(0, min(9, int(bench_idx)))
        hand = self.roi_hand_area(w, h, k)
        slot_w = hand.w / 10.0
        cx = hand.x + int(round((idx + 0.5) * slot_w))
        if shop_expanded:
            cy = hand.y + int(round(hand.h * 0.55))
            return PixelPoint(cx, cy)
        _vx, vy, _vw, vh = self.resolve_viewport(w, h)
        cy = vy + int(round(vh * 0.84))
        return PixelPoint(cx, cy)

    def recall_bench_drop_point(self, bench_idx: int, w: int, h: int) -> PixelPoint:
        """
        将棋盘干员撤回整备区时的最终松手坐标（1:1 对齐 ActionCompiler.cs 第 461 行）：
        按住棋盘干员拖动时游戏会自动收起商店并切换为 collapsed 镜头，因此落点必须落在底部收起态整备区（1080p y=906）。
        """
        idx = max(0, min(9, int(bench_idx)))
        return self.center_point(w, h, 170.0 + idx * 149.5 + 35.0, 798.0 + 108.0)

    def equip_slot_point(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool) -> PixelPoint:
        """第 4 行 5 格装备区（eq_idx 0..4 对应棋盘 col 1..5, row 4.22）。"""
        idx = max(0, min(4, int(eq_idx)))
        if shop_expanded:
            ovr = self._override_rect("equip_row", w, h)
            if ovr is not None:
                sw = ovr.w / 5.0
                return PixelPoint(ovr.x + int(round((idx + 0.5) * sw)), ovr.y + ovr.h // 2)
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        return cam.project_px((idx + 1) + 0.5, 4.22, vw, vh, offset_x=vx, offset_y=vy)

    def deploy_drag_target(
        self,
        to_col: int,
        to_row: int,
        w: int,
        h: int,
        *,
        shop_expanded: bool,
    ) -> PixelPoint:
        """
        计算拖向棋盘目标格时的最终松手坐标：
        商店展开态按住干员拖动时游戏会自动收起商店并切换为 collapsed 镜头，因此落点直接对准 collapsed 格心。
        """
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        return self.collapsed.project_px(to_col + 0.5, to_row + 0.5, vw, vh, offset_x=vx, offset_y=vy)

    def facing_aim_segment(
        self,
        col: int,
        row: int,
        facing: str,
        w: int,
        h: int,
    ) -> tuple[PixelPoint, PixelPoint]:
        """计算干员落格后沿 2.5D 透视网格方向原地滑出的定朝向起终点（1080p 下拉出 210–225px / 720p 约 140–150px）。"""
        f_norm = (facing or "right").strip().lower()
        if f_norm not in ("left", "right", "up", "down"):
            f_norm = "right"
        dc = -1 if f_norm == "left" else (1 if f_norm == "right" else 0)
        dr = -1 if f_norm == "up" else (1 if f_norm == "down" else 0)
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        sx, sy = self.collapsed.project_norm(col + 0.5, row + 0.5)
        ex, ey = self.collapsed.project_norm(col + 0.5 + dc, row + 0.5 + dr)
        dx = (ex - sx) * vw
        dy = (ey - sy) * vh
        norm = max(1e-6, math.hypot(dx, dy))
        dist_px = (210.0 if dc == 0 else 225.0) * self.base_scale(vw, vh)
        p0 = PixelPoint(vx + int(round(sx * vw)), vy + int(round(sy * vh)))
        tx = max(24, min(w - 24, int(round(vx + sx * vw + dx / norm * dist_px))))
        ty = max(24, min(h - 24, int(round(vy + sy * vh + dy / norm * dist_px))))
        p1 = PixelPoint(tx, ty)
        return p0, p1

    # ── OCR 核心识别区域（对齐 EconomyReader.cs & ActionCompiler.cs）────────────
    def roi_top_banner(self, w: int, h: int, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("top_banner", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        return PixelRect(vx + int(vw * 0.30), vy, int(vw * 0.36), int(vh * 0.11))

    def roi_ready_button(self, w: int, h: int, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("ready_button", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        return PixelRect(vx + int(vw * 0.84), vy + int(vh * 0.06), int(vw * 0.16), int(vh * 0.16))

    def roi_money_box(self, w: int, h: int, k: float = 1.0, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("money_box", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        s = self.base_scale(vw, vh) * k
        return PixelRect(vx + int(vw - 148 * s), vy + int(vh - 310 * s), int(105 * s), int(46 * s))

    def roi_right_controls(self, w: int, h: int, k: float = 1.0, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("right_controls", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        s = self.base_scale(vw, vh) * k
        return PixelRect(vx + int(vw - 475 * s), vy + int(vh - 525 * s), int(475 * s), int(235 * s))

    def roi_shop_strip(self, w: int, h: int, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("shop_strip", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        return PixelRect(vx, vy + int(vh * 0.69), int(vw * 0.90), int(vh * 0.31))

    def roi_collapse_label(self, w: int, h: int) -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        return PixelRect(vx + int(vw * 0.84), vy + int(vh * 0.88), int(vw * 0.16), int(vh * 0.12))

    # ── 融合 MaaAutoReverse 实证 ROI（支持 90% / 100% UI 缩放自适应）──────────
    def _norm_rect(
        self,
        w: int,
        h: int,
        norm_xywh: tuple[float, float, float, float],
        *,
        ignore_overrides: bool = False,
    ) -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=ignore_overrides)
        nx, ny, nw, nh = norm_xywh
        return PixelRect(
            vx + int(round(nx * vw)),
            vy + int(round(ny * vh)),
            max(1, int(round(nw * vw))),
            max(1, int(round(nh * vh))),
        )

    def roi_hand_full_banner(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        """手牌/整备区满载橙红警示条 ROI（对齐 MaaAutoReverse MAX_CARD_ROI）。"""
        norm = (0.3625, 0.7037, 0.2740, 0.0435) if k <= 0.95 else (0.3460, 0.6687, 0.3073, 0.0514)
        return self._norm_rect(w, h, norm)

    def roi_hand_area(self, w: int, h: int, k: float = 1.0, *, _ignore_override: bool = False) -> PixelRect:
        """展开态整备区 10 格横条 ROI（实测 1280x720: x=154..963, y=446..512，避开上方第 4 行装备区与右侧冻结按钮）。"""
        ovr = self._override_rect("hand_area", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        norm = (0.1234, 0.6250, 0.6280, 0.0950) if k <= 0.95 else (0.1200, 0.6200, 0.6320, 0.0920)
        return self._norm_rect(w, h, norm, ignore_overrides=_ignore_override)

    def roi_shop_display(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        """商店 6 卡显示条 ROI（对齐 MaaAutoReverse SHOP_DISPLAY_ROI，用于 6 分区刷新检测）。"""
        norm = (0.1901, 0.7685, 0.6844, 0.2204) if k <= 0.95 else (0.0995, 0.7435, 0.7599, 0.2444)
        return self._norm_rect(w, h, norm)

    # ── 统一归一化检测框（用于前端叠加层与状态快照）────────────────────────────
    def _clamp_rect(self, x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> PixelRect:
        cx1 = max(0, min(max(0, w - 1), int(x1)))
        cy1 = max(0, min(max(0, h - 1), int(y1)))
        cx2 = max(cx1 + 1, min(w, int(x2)))
        cy2 = max(cy1 + 1, min(h, int(y2)))
        return PixelRect(cx1, cy1, max(1, cx2 - cx1), max(1, cy2 - cy1))

    def shop_card_norm_rect(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> list[float]:
        return self.shop_card_rect(slot, w, h, k, theme=theme).to_norm_rect(w, h)

    def board_cell_rect(self, col: int, row: int, w: int, h: int, *, shop_expanded: bool = True) -> PixelRect:
        """单应投影棋盘格 (col 0..6, row 0..3) 四角外接矩形。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        corners = tuple(
            self._remap_board_pt(
                cam.project_px(cc, rr, vw, vh, offset_x=vx, offset_y=vy),
                w,
                h,
                shop_expanded=shop_expanded,
            )
            for cc, rr in ((col, row), (col + 1, row), (col + 1, row + 1), (col, row + 1))
        )
        xs = [p.x for p in corners]
        ys = [p.y for p in corners]
        return self._clamp_rect(min(xs), min(ys), max(xs), max(ys), w, h)

    def board_cell_norm_rect(self, col: int, row: int, w: int, h: int, *, shop_expanded: bool = True) -> list[float]:
        return self.board_cell_rect(col, row, w, h, shop_expanded=shop_expanded).to_norm_rect(w, h)

    def bench_slot_rect(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool = True, k: float = 1.0) -> PixelRect:
        """整备区 0..9 号位边界矩形。"""
        idx = max(0, min(9, int(bench_idx)))
        hand = self.roi_hand_area(w, h, k)
        slot_w = hand.w / 10.0
        x1 = hand.x + int(round(idx * slot_w))
        x2 = hand.x + int(round((idx + 1) * slot_w))
        if shop_expanded:
            return self._clamp_rect(x1, hand.y, x2, hand.y + hand.h, w, h)
        _vx, _vy, vw, vh = self.resolve_viewport(w, h)
        pt = self.bench_slot_point(idx, w, h, shop_expanded=False, k=k)
        half_h = max(16, int(round(70.0 * self.base_scale(vw, vh) * k)))
        return self._clamp_rect(x1, pt.y - half_h, x2, pt.y + half_h, w, h)

    def bench_slot_norm_rect(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool = True, k: float = 1.0) -> list[float]:
        return self.bench_slot_rect(bench_idx, w, h, shop_expanded=shop_expanded, k=k).to_norm_rect(w, h)

    def equip_slot_rect(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool = True) -> PixelRect:
        """第 4 行装备区 0..4 号位视觉裁剪矩形。"""
        idx = max(0, min(4, int(eq_idx)))
        if shop_expanded:
            ovr = self._override_rect("equip_row", w, h)
            if ovr is not None:
                sw = ovr.w / 5.0
                pad_x = max(2, int(round(sw * 0.14)))
                x1 = ovr.x + int(round(idx * sw)) + pad_x
                x2 = ovr.x + int(round((idx + 1) * sw)) - pad_x
                return self._clamp_rect(x1, ovr.y, max(x1 + 8, x2), ovr.y + ovr.h, w, h)
        _vx, _vy, vw, vh = self.resolve_viewport(w, h)
        pt = self.equip_slot_point(idx, w, h, shop_expanded=shop_expanded)
        s = self.base_scale(vw, vh)
        half_w = max(14, int(round(36.0 * s)))
        half_h = max(14, int(round(34.0 * s)))
        return self._clamp_rect(pt.x - half_w, pt.y - half_h, pt.x + half_w, pt.y + half_h, w, h)

    def equip_slot_norm_rect(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool = True) -> list[float]:
        return self.equip_slot_rect(eq_idx, w, h, shop_expanded=shop_expanded).to_norm_rect(w, h)

    def roi_equip_row(self, w: int, h: int, *, shop_expanded: bool = True, _ignore_override: bool = False) -> PixelRect:
        if shop_expanded:
            ovr = self._override_rect("equip_row", w, h, ignore_overrides=_ignore_override)
            if ovr is not None:
                return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        cam = self.expanded if shop_expanded else self.collapsed
        s = self.base_scale(vw, vh)
        half_w = max(14, int(round(44.0 * s)))
        half_h = max(14, int(round(34.0 * s)))
        p_left = cam.project_px(1.5, 4.22, vw, vh, offset_x=vx, offset_y=vy)
        p_right = cam.project_px(5.5, 4.22, vw, vh, offset_x=vx, offset_y=vy)
        return self._clamp_rect(p_left.x - half_w, min(p_left.y, p_right.y) - half_h, p_right.x + half_w, max(p_left.y, p_right.y) + half_h, w, h)

    # ── 局内顶栏状态与详情栏固定左栏 ROI ─────────────────────────────────────
    def roi_hp_box(self, w: int, h: int, *, _ignore_override: bool = False) -> PixelRect:
        """顶栏玩家生命值图标与数字区（1280x720 居中缩放，对齐 CollectionHudReader.cs）。"""
        ovr = self._override_rect("hp_box", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        s = min(vw / 1280.0, vh / 720.0)
        x = vx + int(round((vw - 1280.0 * s) * 0.5 + 748.0 * s))
        y = vy + int(round(16.0 * s))
        rw = max(1, int(round(58.0 * s)))
        rh = max(1, int(round(28.0 * s)))
        return self._clamp_rect(x, y, x + rw, y + rh, w, h)

    def roi_covenant_bar(self, w: int, h: int, k: float = 1.0, *, _ignore_override: bool = False) -> PixelRect:
        """顶栏盟约图标与层数条带 ROI（对齐 CovenantBarReader.cs）。"""
        ovr = self._override_rect("covenant_bar", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        s = (vh / 1080.0) * k
        x1 = vx + int(round(vw * 0.5 - 420.0 * s))
        y1 = vy + int(round(70.0 * s))
        x2 = int(round(x1 + 860.0 * s))
        y2 = int(round(y1 + 125.0 * s))
        return self._clamp_rect(x1, y1, x2, y2, w, h)

    def roi_detail_hp_bar(self, w: int, h: int) -> PixelRect:
        """详情栏左侧横贯蓝血条判定 ROI（对齐 FieldReader.HasDetailPanel）。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        s = self.base_scale(vw, vh)
        return self._clamp_rect(vx, vy + int(round(440.0 * s)), vx + int(round(632.0 * s)), vy + int(round(640.0 * s)), w, h)

    def roi_detail_title(self, w: int, h: int) -> PixelRect:
        """详情栏左栏干员/装备标题固定 ROI（避开下方特质正文干扰）。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        s = self.base_scale(vw, vh)
        return self._clamp_rect(vx, vy + int(round(260.0 * s)), vx + int(round(360.0 * s)), vy + int(round(355.0 * s)), w, h)

    def roi_detail_level(self, w: int, h: int) -> PixelRect:
        """详情栏左栏干员等级 LV 数字固定 ROI（对齐 StrongholdProtocol@DragLevelOcr）。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        s = self.base_scale(vw, vh)
        return self._clamp_rect(vx + int(round(145.0 * s)), vy + int(round(305.0 * s)), vx + int(round(260.0 * s)), vy + int(round(380.0 * s)), w, h)

    def roi_detail_trait(self, w: int, h: int) -> PixelRect:
        """详情栏左栏特质/天赋/特性标签固定 ROI（对齐 StrongholdProtocol@ShopTraitOcr/DragTraitOcr）。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        s = self.base_scale(vw, vh)
        return self._clamp_rect(vx, vy + int(round(250.0 * s)), vx + int(round(700.0 * s)), vy + int(round(620.0 * s)), w, h)

    def compute_roi_nodes_norm(
        self,
        w: int,
        h: int,
        *,
        k: float = 1.0,
        shop_expanded: bool = True,
        ignore_overrides: bool = False,
    ) -> dict[str, list[float]]:
        """导出全部可编辑识别区的全帧归一化矩形 [nx, ny, nw, nh]，供前端静帧 ROI 编辑器预览与拖拽。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=ignore_overrides)
        vp_rect = PixelRect(vx, vy, vw, vh)
        board_ovr = self._override_rect("board_area", w, h, ignore_overrides=ignore_overrides)
        board_rect = board_ovr if (board_ovr is not None and shop_expanded) else self._raw_board_bbox(w, h, shop_expanded=shop_expanded)
        return {
            "viewport": vp_rect.to_norm_rect(w, h),
            "top_banner": self.roi_top_banner(w, h, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "hp_box": self.roi_hp_box(w, h, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "covenant_bar": self.roi_covenant_bar(w, h, k, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "ready_button": self.roi_ready_button(w, h, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "money_box": self.roi_money_box(w, h, k, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "right_controls": self.roi_right_controls(w, h, k, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "board_area": board_rect.to_norm_rect(w, h),
            "equip_row": self.roi_equip_row(w, h, shop_expanded=shop_expanded, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "hand_area": self.roi_hand_area(w, h, k, _ignore_override=ignore_overrides).to_norm_rect(w, h),
            "shop_strip": self.roi_shop_strip(w, h, _ignore_override=ignore_overrides).to_norm_rect(w, h),
        }
