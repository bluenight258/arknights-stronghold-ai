"""
===============================================================================
卫戍协议 16:9 精确坐标与透视单应投影引擎（geometry.py）
===============================================================================
完全对齐官方实机布局（garrison_maps.json cameras + ShopLayout + ActionCompiler）：
  - 支持任意 16:9 分辨率（1280x720 / 1920x1080 / 2560x1440 等）与 UI 缩放比例 k；
  - 使用 OpenCV 单应矩阵（Homography）精确映射 7x4 战斗棋盘格、第 4 行 5 格装备区、
    10 格整备区、商店 6 张卡位、刷新/冻结/升本/准备/出售区以及干员落格定朝向向量；
  - 完整处理「商店展开态拖干员自动切换放大镜头（expanded -> collapsed）」的落点补偿！
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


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

    def project_px(self, col: float, row: float, width: int, height: int) -> PixelPoint:
        nx, ny = self.project_norm(col, row)
        return PixelPoint(int(round(nx * width)), int(round(ny * height)))


class StrongholdGeometry:
    """卫戍协议全界面坐标与手势投影计算器。"""

    def __init__(self, data_dir: Path):
        maps_raw = json.loads((data_dir / "garrison_maps.json").read_text(encoding="utf-8"))
        cams = maps_raw["cameras"]
        self.collapsed = BoardHomography([((p[0][0], p[0][1]), (p[1][0], p[1][1])) for p in cams["collapsed"]])
        self.expanded = BoardHomography([((p[0][0], p[0][1]), (p[1][0], p[1][1])) for p in cams["expanded"]])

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
        s = self.base_scale(width, height) * ui_scale
        x = width - right_px * s
        y = (height - y_px * s) if from_bottom else (y_px * s)
        return PixelPoint(int(round(x)), int(round(y)))

    def center_point(self, width: int, height: int, x_1080: float, y_1080: float) -> PixelPoint:
        s = self.base_scale(width, height)
        x = width * 0.5 + (x_1080 - 960.0) * s
        y = height * 0.5 + (y_1080 - 540.0) * s
        return PixelPoint(int(round(x)), int(round(y)))

    # ── 常用 HUD 按钮精确坐标 ──────────────────────────────────────────────────
    def open_or_close_shop_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 121.0, 121.0, from_bottom=True, ui_scale=k)

    def refresh_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 120.0, 352.0, from_bottom=True, ui_scale=k)

    def freeze_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 320.0, 352.0, from_bottom=True, ui_scale=k)

    def ready_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 120.0, 155.0, from_bottom=False, ui_scale=k)

    def active_strategy_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        """
        休整期右上角主动策略圆形图标中心（「准备就绪」正下方、「查看」按钮右侧，对齐 MatchStrategyReader.cs）：
          - 1920x1080 (k=1.0) 基准框 [w - 124*s, 259*s, 112*s, 112*s]，圆心 (1852, 315)，归一化 (0.9646, 0.2917)；
          - 1280x720  (k=1.0) 圆心 (1235, 210)；k=0.9 时按官方缩放锚点自适应为 (w - 72*s, 337*s)。
        """
        bs = self.base_scale(w, h)
        if k <= 0.95:
            return PixelPoint(int(round(w - 72.0 * bs)), int(round(337.0 * bs)))
        return PixelPoint(int(round(w - 68.0 * bs)), int(round(315.0 * bs)))

    def sell_drop_zone(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 120.0, 105.0, from_bottom=True, ui_scale=k)

    def blank_dismiss_point(self, w: int, h: int) -> PixelPoint:
        return self.center_point(w, h, 1240.0, 240.0)

    # ── 商店 6 卡位与升级按钮矩形（对齐 ShopLayout.cs）────────────────────────────
    def shop_card_rect(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelRect:
        top, bottom = (815.0, 1065.0) if theme == "terminal" else ((815.0, 1068.0) if theme == "ursus" else (808.0, 1070.0))
        bs = self.base_scale(w, h)
        s = bs * k
        anchor = (k - 1.0) * bs
        left = w - 960.0 * s + (-599.0 + slot * 220.0) * s - 72.0 * anchor
        y_top = h - (1080.0 - top) * s - 36.0 * anchor
        rw = 210.0 * s
        rh = (bottom - top) * s + 36.0 * anchor
        return PixelRect(int(round(left)), int(round(y_top)), int(round(rw)), int(round(rh)))

    def shop_card_tap(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        r = self.shop_card_rect(slot, w, h, k, theme)
        return PixelPoint(r.x + r.w // 2, int(round(r.y + r.h * 0.64)))

    def upgrade_btn_fallback(self, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        first = self.shop_card_rect(0, w, h, k, theme)
        s = self.base_scale(w, h) * k
        return PixelPoint(int(round(first.x - 85.0 * s)), int(round(h - 140.0 * s)))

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
        cam = self.expanded if shop_expanded else self.collapsed
        return cam.project_px(col + 0.5, row + (0.38 if is_drag_start else 0.50), w, h)

    def bench_slot_point(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool, k: float = 1.0) -> PixelPoint:
        """整备区 0..9 号位（从左到右，游戏新买干员默认从最右 9 号位向左排队）身体正中坐标。"""
        idx = max(0, min(9, int(bench_idx)))
        if shop_expanded:
            hand = self.roi_hand_area(w, h, k)
            slot_w = hand.w / 10.0
            cx = hand.x + int(round((idx + 0.5) * slot_w))
            cy = hand.y + int(round(hand.h * 0.55))
            return PixelPoint(cx, cy)
        # 收起态整备区位于底部横排（1080p 下 y ≈ 906）
        hand = self.roi_hand_area(w, h, k)
        slot_w = hand.w / 10.0
        cx = hand.x + int(round((idx + 0.5) * slot_w))
        cy = int(round(h * 0.84))
        return PixelPoint(cx, cy)

    def recall_bench_drop_point(self, bench_idx: int, w: int, h: int) -> PixelPoint:
        """
        将棋盘干员撤回整备区时的最终松手坐标（1:1 对齐 ActionCompiler.cs 第 461 行）：
        按住棋盘干员拖动时游戏会自动收起商店并切换为 collapsed 镜头，因此落点必须落在底部收起态整备区（1080p y=906），
        避免松手落在上方石块边缘导致弹回棋盘！
        """
        idx = max(0, min(9, int(bench_idx)))
        return self.center_point(w, h, 170.0 + idx * 149.5 + 35.0, 798.0 + 108.0)

    def equip_slot_point(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool) -> PixelPoint:
        """第 4 行 5 格装备区（eq_idx 0..4 对应棋盘 col 1..5, row 4.22）。"""
        cam = self.expanded if shop_expanded else self.collapsed
        return cam.project_px((eq_idx + 1) + 0.5, 4.22, w, h)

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
        商店展开态按住干员拖动时游戏会自动收起商店并切换为 collapsed 镜头，因此落点直接对准 collapsed 格心！
        """
        return self.collapsed.project_px(to_col + 0.5, to_row + 0.5, w, h)

    def facing_aim_segment(
        self,
        col: int,
        row: int,
        facing: str,
        w: int,
        h: int,
    ) -> tuple[PixelPoint, PixelPoint]:
        """计算干员落格后沿 2.5D 透视网格方向原地滑出的定朝向起终点（1080p 下拉出 210–225px / 720p 约 140–150px，稳稳越过四方向箭头锁定区并防越界）。"""
        f_norm = (facing or "right").strip().lower()
        if f_norm not in ("left", "right", "up", "down"):
            f_norm = "right"
        dc = -1 if f_norm == "left" else (1 if f_norm == "right" else 0)
        dr = -1 if f_norm == "up" else (1 if f_norm == "down" else 0)
        sx, sy = self.collapsed.project_norm(col + 0.5, row + 0.5)
        ex, ey = self.collapsed.project_norm(col + 0.5 + dc, row + 0.5 + dr)
        dx = (ex - sx) * w
        dy = (ey - sy) * h
        norm = max(1e-6, math.hypot(dx, dy))
        dist_px = (210.0 if dc == 0 else 225.0) * self.base_scale(w, h)
        p0 = PixelPoint(int(round(sx * w)), int(round(sy * h)))
        tx = max(24, min(w - 24, int(round(sx * w + dx / norm * dist_px))))
        ty = max(24, min(h - 24, int(round(sy * h + dy / norm * dist_px))))
        p1 = PixelPoint(tx, ty)
        return p0, p1

    # ── OCR 核心识别区域（对齐 EconomyReader.cs & ActionCompiler.cs）────────────
    def roi_top_banner(self, w: int, h: int) -> PixelRect:
        return PixelRect(int(w * 0.30), 0, int(w * 0.36), int(h * 0.11))

    def roi_ready_button(self, w: int, h: int) -> PixelRect:
        return PixelRect(int(w * 0.84), int(h * 0.06), int(w * 0.16), int(h * 0.16))

    def roi_money_box(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        s = self.base_scale(w, h) * k
        # 精准框住右下资金栏纯数字区（1280x720 下 x=1181..1251, y=513..544，严格避开左侧菱形金币图标 x<=1174，又完整包住 1-3 位数字！）
        return PixelRect(int(w - 148 * s), int(h - 310 * s), int(105 * s), int(46 * s))

    def roi_right_controls(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        s = self.base_scale(w, h) * k
        return PixelRect(int(w - 475 * s), int(h - 525 * s), int(475 * s), int(235 * s))

    def roi_shop_strip(self, w: int, h: int) -> PixelRect:
        # 顶边提至 0.69h，完整包住升级按钮顶部圆圈价格与 6 张卡右上角黄标价格
        return PixelRect(0, int(h * 0.69), int(w * 0.90), int(h * 0.31))

    def roi_collapse_label(self, w: int, h: int) -> PixelRect:
        return PixelRect(int(w * 0.84), int(h * 0.88), int(w * 0.16), int(h * 0.12))

    # ── 融合 MaaAutoReverse 实证 ROI（支持 90% / 100% UI 缩放自适应）──────────
    def _norm_rect(self, w: int, h: int, norm_xywh: tuple[float, float, float, float]) -> PixelRect:
        nx, ny, nw, nh = norm_xywh
        return PixelRect(
            int(round(nx * w)),
            int(round(ny * h)),
            max(1, int(round(nw * w))),
            max(1, int(round(nh * h))),
        )

    def roi_hand_full_banner(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        """手牌/整备区满载橙红警示条 ROI（对齐 MaaAutoReverse MAX_CARD_ROI）。"""
        norm = (0.3625, 0.7037, 0.2740, 0.0435) if k <= 0.95 else (0.3460, 0.6687, 0.3073, 0.0514)
        return self._norm_rect(w, h, norm)

    def roi_hand_area(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        """展开态整备区 10 格横条 ROI（实测 1280x720: x=154..963, y=446..512，避开上方第 4 行装备区与右侧冻结按钮）。"""
        norm = (0.1234, 0.6250, 0.6280, 0.0950) if k <= 0.95 else (0.1200, 0.6200, 0.6320, 0.0920)
        return self._norm_rect(w, h, norm)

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
        cam = self.expanded if shop_expanded else self.collapsed
        corners = (
            cam.project_px(col, row, w, h),
            cam.project_px(col + 1, row, w, h),
            cam.project_px(col + 1, row + 1, w, h),
            cam.project_px(col, row + 1, w, h),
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
        pt = self.bench_slot_point(idx, w, h, shop_expanded=False, k=k)
        half_h = max(16, int(round(70.0 * self.base_scale(w, h) * k)))
        return self._clamp_rect(x1, pt.y - half_h, x2, pt.y + half_h, w, h)

    def bench_slot_norm_rect(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool = True, k: float = 1.0) -> list[float]:
        return self.bench_slot_rect(bench_idx, w, h, shop_expanded=shop_expanded, k=k).to_norm_rect(w, h)

    def equip_slot_rect(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool = True) -> PixelRect:
        """第 4 行装备区 0..4 号位视觉裁剪矩形。"""
        pt = self.equip_slot_point(eq_idx, w, h, shop_expanded=shop_expanded)
        s = self.base_scale(w, h)
        half_w = max(14, int(round(36.0 * s)))
        half_h = max(14, int(round(34.0 * s)))
        return self._clamp_rect(pt.x - half_w, pt.y - half_h, pt.x + half_w, pt.y + half_h, w, h)

    def equip_slot_norm_rect(self, eq_idx: int, w: int, h: int, *, shop_expanded: bool = True) -> list[float]:
        return self.equip_slot_rect(eq_idx, w, h, shop_expanded=shop_expanded).to_norm_rect(w, h)

    # ── 局内顶栏状态与详情栏固定左栏 ROI ─────────────────────────────────────
    def roi_hp_box(self, w: int, h: int) -> PixelRect:
        """顶栏玩家生命值图标与数字区（1280x720 居中缩放，对齐 CollectionHudReader.cs）。"""
        s = min(w / 1280.0, h / 720.0)
        x = int(round((w - 1280.0 * s) * 0.5 + 748.0 * s))
        y = int(round(16.0 * s))
        rw = max(1, int(round(58.0 * s)))
        rh = max(1, int(round(28.0 * s)))
        return self._clamp_rect(x, y, x + rw, y + rh, w, h)

    def roi_covenant_bar(self, w: int, h: int, k: float = 1.0) -> PixelRect:
        """顶栏盟约图标与层数条带 ROI（对齐 CovenantBarReader.cs）。"""
        s = (h / 1080.0) * k
        x1 = int(round(w * 0.5 - 420.0 * s))
        y1 = int(round(70.0 * s))
        x2 = int(round(x1 + 860.0 * s))
        y2 = int(round(y1 + 125.0 * s))
        return self._clamp_rect(x1, y1, x2, y2, w, h)

    def roi_detail_hp_bar(self, w: int, h: int) -> PixelRect:
        """详情栏左侧横贯蓝血条判定 ROI（对齐 FieldReader.HasDetailPanel）。"""
        s = self.base_scale(w, h)
        return self._clamp_rect(0, int(round(440.0 * s)), int(round(632.0 * s)), int(round(640.0 * s)), w, h)

    def roi_detail_title(self, w: int, h: int) -> PixelRect:
        """详情栏左栏干员/装备标题固定 ROI（避开下方特质正文干扰）。"""
        s = self.base_scale(w, h)
        return self._clamp_rect(0, int(round(260.0 * s)), int(round(360.0 * s)), int(round(355.0 * s)), w, h)

    def roi_detail_level(self, w: int, h: int) -> PixelRect:
        """详情栏左栏干员等级 LV 数字固定 ROI（对齐 StrongholdProtocol@DragLevelOcr）。"""
        s = self.base_scale(w, h)
        return self._clamp_rect(int(round(145.0 * s)), int(round(305.0 * s)), int(round(260.0 * s)), int(round(380.0 * s)), w, h)

    def roi_detail_trait(self, w: int, h: int) -> PixelRect:
        """详情栏左栏特质/天赋/特性标签固定 ROI（对齐 StrongholdProtocol@ShopTraitOcr/DragTraitOcr）。"""
        s = self.base_scale(w, h)
        return self._clamp_rect(0, int(round(250.0 * s)), int(round(700.0 * s)), int(round(620.0 * s)), w, h)
