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

from agent import classic_shop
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


def shop_upgrade_center(geo: Any, slots: int, w: int, h: int, *, k: float = 1.0,
                        theme: str = "terminal") -> tuple[int, int]:
    """The upgrade card is immediately left of the full, right-aligned shelf."""
    if slots not in (4, 5, 6):
        raise ValueError("unsupported shop capacity")
    first = geo.shop_card_rect(6 - slots, w, h, k=k, theme=theme)
    x = int(round(first.center.x - first.w * 192.0 / 208.0))
    y = int(round(first.center.y))
    if not (0 <= x < first.x and x < w and 0 <= y < h):
        raise ValueError("upgrade card outside the viewport")
    return x, y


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


class BoardSampling:
    """识别、调试视图共用的 7×4 透视校正和格内取样窗口。"""

    cell_width, cell_height = 64, 56
    size = (7 * cell_width, 4 * cell_height)

    @classmethod
    def matrix(cls, corners: tuple[PixelPoint, ...], width: int, height: int) -> np.ndarray | None:
        src = np.float32([(p.x, p.y) for p in corners])
        if (len(src) != 4 or cv2.contourArea(src) < 28 * 12 * 12 or np.any(src < 0)
                or np.any(src[:, 0] >= width) or np.any(src[:, 1] >= height)
                or not cv2.isContourConvex(src)):
            return None
        w, h = cls.size
        return cv2.getPerspectiveTransform(src, np.float32([(0, 0), (w, 0), (w, h), (0, h)]))

    @classmethod
    def window(cls, col: int, row: int) -> PixelRect:
        # 取躯干内部，排除脚下格线、上方装备徽标和侧边特效。
        return PixelRect(col * cls.cell_width + 14, row * cls.cell_height + 4, 36, 30)

    @classmethod
    def upper_window(cls, col: int, row: int) -> PixelRect:
        # y 可为负数。顶排立绘也超出地面边界，需投影回原始画面读取。
        return PixelRect(col * cls.cell_width + 20, row * cls.cell_height - 18, 24, 20)

    @classmethod
    def top_margin(cls, matrix: np.ndarray, width: int, height: int) -> int:
        """顶排取样区必须完整落在截图内，禁止拿补黑的像素当作空地。"""
        margin = -cls.upper_window(0, 0).y
        points = np.float32([[(0, -margin), (cls.size[0], -margin)]])
        top = cv2.perspectiveTransform(points, np.linalg.inv(matrix))[0]
        if not np.isfinite(top).all() or (top < 0).any() or (top >= (width, height)).any():
            return 0
        return margin

    @classmethod
    def core_window(cls, col: int, row: int) -> PixelRect:
        area = cls.window(col, row)
        return PixelRect(area.x + 8, area.y + 8, 20, 12)

    @classmethod
    def cells(cls, matrix: np.ndarray | None) -> list[dict]:
        if matrix is None:
            return []
        inverse = np.linalg.inv(matrix)

        def project(rect: PixelRect):
            x, y, width, height = rect.to_roi()
            points = np.float32([[(x, y), (x + width, y), (x + width, y + height), (x, y + height)]])
            mapped = cv2.perspectiveTransform(points, inverse)[0]
            return [[round(float(u), 2), round(float(v), 2)] for u, v in mapped]

        return [
            {"col": c, "row": r,
             "boundary": project(PixelRect(c * cls.cell_width, r * cls.cell_height, cls.cell_width, cls.cell_height)),
             "sample": project(cls.window(c, r)),
             "core": project(cls.core_window(c, r)),
             "upper": project(cls.upper_window(c, r))}
            for r in range(4) for c in range(7)
        ]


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

    @staticmethod
    def aspect_scale(width: int, height: int) -> tuple[float, float]:
        """与地图取样共用同一投影比例。窄屏上下补偿，宽屏左右补偿。"""
        ratio = width / max(height, 1)
        normal = 16.0 / 9.0
        if ratio < normal - 0.02:
            return 1.0, ratio / normal
        if ratio > normal + 0.02:
            return normal / ratio, 1.0
        return 1.0, 1.0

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
        sx, sy = self.aspect_scale(width, height)
        nx, ny = 0.5 + (nx - 0.5) * sx, 0.5 + (ny - 0.5) * sy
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
        self.set_board_layout(0, 0)

    def get_roi_config(self) -> dict[str, Any]:
        if self._manual_roi_cfg is not None:
            return self._manual_roi_cfg
        if self._roi_reader is not None:
            return self._roi_reader.load()
        return default_roi_config()

    def set_roi_config(self, raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
        """在内存中覆盖 ROI 配置（传入 None 则恢复跟随磁盘 presets/roi_overrides.json）。"""
        if raw_cfg is None:
            self.set_board_layout(0, 0)
            self._manual_roi_cfg = None
            return self.get_roi_config()
        norm, err = normalize_and_validate_roi_config(raw_cfg)
        if err is not None or norm is None:
            raise ValueError(err or "非法 ROI 配置")
        self.set_board_layout(0, 0)
        self._manual_roi_cfg = norm
        return norm

    def set_active_viewport(self, frame_w: int, frame_h: int, vx: int, vy: int, vw: int, vh: int) -> None:
        fw, fh = max(1, int(frame_w)), max(1, int(frame_h))
        x = max(0, min(fw - 1, int(vx)))
        y = max(0, min(fh - 1, int(vy)))
        w = max(1, min(fw - x, int(vw)))
        h = max(1, min(fh - y, int(vh)))
        self._auto_vp_cache = (fw, fh, x, y, w, h)
        self.set_board_layout(0, 0)

    def clear_active_viewport(self) -> None:
        self._auto_vp_cache = None
        self.set_board_layout(0, 0)

    def set_board_layout(self, w: int, h: int, *, mirrored: bool = False, shifted: bool = False) -> None:
        """Apply the layout to this frame size only. The reserve never flips."""
        self._mirrored_board_frame = (w, h) if mirrored else None
        self._shifted_hand_frame = (w, h) if shifted and not mirrored else None
        self._right_goal_frame: tuple[int, int, str] | None = None

    def overlay_right_goal(self, w: int, h: int) -> str:
        """右侧蓝门对应的镜头。战斗镜头只供悬浮窗显示。"""
        frame = self._right_goal_frame
        return frame[2] if frame and frame[:2] == (w, h) else ""

    @staticmethod
    def detect_right_goal(image: np.ndarray, vx: int, vy: int, vw: int, vh: int) -> str:
        """Locate the cyan goal on the right even if the boss health bar is hidden."""
        if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8 or vw < 320 or vh < 180:
            return ""
        sx, sy = BoardHomography.aspect_scale(vw, vh)
        # Aligned top and bottom edges distinguish the gate from floating effects,
        # health bars and the blue gadget ABOVE the final tile on the city map.
        for view, cx, top, bottom, span in (
            ("battle", 0.695, 0.537, 0.668, 0.080),
            ("collapsed", 0.645, 0.506, 0.622, 0.070),
            ("expanded", 0.590, 0.403, 0.492, 0.058),
        ):
            mid = vx + round((0.5 + (cx - 0.5) * sx) * vw)
            radius = round(span * vw * sx)
            padding = 0.035
            y0 = vy + round((0.5 + (top - 0.5 - padding) * sy) * vh)
            y1 = vy + round((0.5 + (bottom - 0.5 + padding) * sy) * vh)
            patch = image[y0:y1, mid - radius:mid + radius, :3]
            if not patch.size:
                continue
            mask = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (85, 70, 182), (112, 255, 255))
            edge = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(4, radius // 3)), np.uint8))
            rows = np.count_nonzero(edge, axis=1)
            peaks = np.flatnonzero((rows >= radius * 0.59) & (rows <= radius * 1.32))
            if len(peaks) < 2:
                continue
            gap = (bottom - top) * sy * vh
            if not (0.86 * gap <= peaks[-1] - peaks[0] <= 1.21 * gap) or len(peaks) > gap * 0.32:
                continue
            xa, xb = (float(np.flatnonzero(edge[y]).mean()) for y in (peaks[0], peaks[-1]))
            if abs(xa - xb) < 0.35 * radius and abs((xa + xb) / 2 - radius) < 0.51 * radius:
                return view
        return ""

    def confirm_boss_rest_camera(self, image: np.ndarray, *, shop_expanded: bool) -> bool:
        """仅由联机首领休整期调用。R14 的首领可能没有左侧红血条。"""
        if not isinstance(image, np.ndarray) or image.ndim < 2 or not image.size:
            return False
        h, w = image.shape[:2]
        if self.board_mirrored(w, h):
            return True
        goal = self.detect_right_goal(image, *self.resolve_viewport(w, h))
        if goal != ("expanded" if shop_expanded else "collapsed"):
            return False
        self.set_board_layout(w, h, mirrored=True)
        self._right_goal_frame = (w, h, goal)
        return True

    def bench_shifted_right(self, w: int, h: int) -> bool:
        """当前展开态镜头是否右移半格，导致第 9 格右半边被冻结按钮遮挡。"""
        return self._shifted_hand_frame == (w, h)

    def board_mirrored(self, w: int, h: int) -> bool:
        """当前帧是否为首领在左的联机右侧棋盘。整备和装备槽始终从左向右编号。"""
        return self._mirrored_board_frame == (w, h)

    @staticmethod
    def _board_mirrored_left_boss(image: np.ndarray, vx: int, vy: int, vw: int, vh: int) -> bool:
        """
        零 OCR 检测联机首领战右侧镜像布局（<1ms）：
        当玩家被分配至 Boss 右侧战场时，Boss 本体及其细长红色血条位于画面左侧（x ∈ [4%, 32%]，
        y ∈ [30%, 62%]，单行连续红条宽度 >= 8.5% 视口宽且纵向连续高度 2..20px@720p），
        而右侧对称区域无更长红条。
        """
        if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8 or vw < 160 or vh < 90:
            return False

        def _scan_bar(x_frac_0: float, x_frac_1: float) -> tuple[int, int]:
            x0 = vx + int(vw * x_frac_0)
            x1 = vx + int(vw * x_frac_1)
            y0 = vy + int(vh * 0.30)
            y1 = vy + int(vh * 0.62)
            roi = image[y0:y1, x0:x1, :3]
            if roi.size == 0:
                return 0, 0
            b = roi[:, :, 0]
            g = roi[:, :, 1]
            r = roi[:, :, 2]
            gb_max = np.maximum(g, b).astype(np.int16)
            red = ((r >= 130) & (g <= 75) & (b <= 75) & (r.astype(np.int16) - gb_max >= 80)).astype(np.uint8)
            k = max(3, int(round(3.0 * vw / 1280.0)))
            bridged = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((1, k), dtype=np.uint8))
            min_w = max(20, int(round(vw * 0.085)))
            row_sums = bridged.sum(axis=1)
            best_run = 0
            cur_streak = 0
            max_streak = 0
            for r_idx in range(bridged.shape[0]):
                if int(row_sums[r_idx]) < min_w:
                    cur_streak = 0
                    continue
                row = bridged[r_idx]
                padded = np.concatenate(([0], row, [0]))
                diffs = np.diff(padded.astype(np.int8))
                starts = np.nonzero(diffs == 1)[0]
                ends = np.nonzero(diffs == -1)[0]
                mx = int((ends - starts).max()) if len(starts) else 0
                if mx >= min_w:
                    cur_streak += 1
                    if cur_streak > max_streak:
                        max_streak = cur_streak
                    if mx > best_run:
                        best_run = mx
                else:
                    cur_streak = 0
            return best_run, max_streak

        left_run, left_h = _scan_bar(0.04, 0.32)
        min_bar_w = max(20, int(round(vw * 0.085)))
        max_bar_h = max(14, int(round(22.0 * vh / 720.0)))
        if left_run < min_bar_w or not (2 <= left_h <= max_bar_h):
            return False
        right_run, _right_h = _scan_bar(0.66, 0.96)
        return right_run < int(left_run * 0.6)

    @staticmethod
    def _hand_shifted_right(image: np.ndarray, hand: PixelRect) -> bool:
        """用当前帧的等级牌或地砖接缝判断整备区是否向右移动半格。"""
        if (image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8
                or hand.h < 24 or hand.w < 100):
            return False
        width = hand.w / 10
        y = hand.y - round(hand.h * 0.74)
        radius = round(hand.h * 0.32)
        if y < radius or hand.x + hand.w + width / 2 > image.shape[1]:
            return False
        band = image[y - radius:y + radius, hand.x:hand.x + hand.w, :3]
        dark = cv2.inRange(band, (0, 0, 0), (82, 82, 82))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shifted = set()
        for contour in contours:
            x, top, w, h = cv2.boundingRect(contour)
            if not (0.24 * width <= w <= 0.35 * width and 0.24 * width <= h <= 0.35 * width
                    and abs(top + h / 2 - radius) <= 0.10 * width
                    and cv2.contourArea(contour) >= 0.72 * w * h):
                continue
            # 深色底板内部还须存在亮色等级字样，排除冰面接缝和实心暗块。
            if np.count_nonzero(dark[top:top+h, x:x+w] == 0) < 0.06 * w * h:
                continue
            pos = (x + w / 2) / width
            if abs(pos % 1 - 0.13) < 0.08:
                return False
            if abs(pos % 1 - 0.63) < 0.08:
                shifted.add(int(pos))
        if len(shifted) >= 2:
            return True

        # 空整备区或等级牌被遮挡时，比较两种镜头下的地砖接缝。
        # 统一到每格 40 列，仅看中间 8 格，避开左侧场景和右侧冻结按钮。
        band = image[hand.y + round(hand.h * 0.25):hand.y + round(hand.h * 0.84),
                     hand.x:hand.x + hand.w, :3]
        strip = cv2.resize(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), (400, 16), interpolation=cv2.INTER_AREA)

        def seam_count(start: int) -> int:
            cells = strip[:, start:start + 320].reshape(16, 8, 40)
            center = cells[:, :, 16:24].min(axis=2)
            sides = np.minimum(cells[:, :, 6:12].mean(axis=2), cells[:, :, 28:34].mean(axis=2))
            # 接缝必须在至少 12 行中持续比两侧都暗，排除局部阴影。
            return int(np.count_nonzero(np.count_nonzero(sides - center > 30, axis=0) >= 12))

        # 右移后接缝落在原格心。两种位置都有密集竖纹时保持默认坐标。
        sc_shifted = seam_count(40)
        sc_default = seam_count(20)
        if sc_shifted >= 5 and sc_default <= 2:
            return True
        if sc_default >= 3:
            return False
        # 无明显竖向地砖接缝的平滑木板/沙地整备区（如沙漠 m04）在整备人数 <= 1 时，
        # 通过整备区左边缘相对默认 hand.x 的 +0.5 格亮度阶跃位置判定首领战右移镜头（避开右侧提示条与弹窗）。
        x0 = max(0, hand.x - round(width * 0.35))
        x1 = min(image.shape[1], hand.x + round(width * 0.85))
        y0 = hand.y + round(hand.h * 0.25)
        y1 = min(image.shape[0], hand.y + round(hand.h * 0.80))
        step = max(2, round(width * 0.065))
        if y1 - y0 >= 8 and x1 - x0 > step + 4:
            edge_gray = cv2.cvtColor(image[y0:y1, x0:x1, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
            diff = edge_gray[:, step:].mean(axis=0) - edge_gray[:, :-step].mean(axis=0)
            idx = int(np.argmax(diff))
            peak = float(diff[idx])
            offset = (x0 + idx + step * 0.5 - hand.x) / width
            if 0.38 <= offset <= 0.68 and peak >= 22.0:
                return True
        return False

    def update_viewport_from_image(self, image: Any, *, k: float = 1.0) -> tuple[int, int, int, int]:
        """从实机截图刷新自动黑边视口缓存，并返回最终生效的 (vx, vy, vw, vh)。"""
        self.set_board_layout(0, 0)
        if not isinstance(image, np.ndarray) or image.ndim < 2 or not image.size:
            return (0, 0, 1280, 720)
        h, w = image.shape[:2]
        cfg = self.get_roi_config()
        if cfg.get("aspect_mode", "auto") == "auto" and not cfg.get("viewport"):
            det = detect_active_viewport(image)
            # 16:10 的经典商店也可能铺满屏幕。仅当企鹅框实际延伸到下边缘才跳过居中裁边。
            if 1.57 <= w / h <= 1.63 and classic_shop.panel_scale(image, self, full_frame=True):
                det = (0, 0, w, h)
            if det is not None:
                self.set_active_viewport(w, h, *det)
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        goal = self.detect_right_goal(image, vx, vy, vw, vh)
        if goal:
            self._right_goal_frame = (w, h, goal)
        if self._board_mirrored_left_boss(image, vx, vy, vw, vh):
            # 联机首领战右侧镜像棋盘。整备区保持原位，装备区整体左移。
            self._mirrored_board_frame = (w, h)
        elif self._hand_shifted_right(
            image,
            self.roi_hand_area(w, h, k, _ignore_override=True, _ignore_viewport_override=False),
        ):
            self._shifted_hand_frame = (w, h)
        return (vx, vy, vw, vh)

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

    def _expanded_col_shift(self, w: int, h: int, *, shop_expanded: bool, ignore_override: bool = False) -> float:
        """首领战展开态镜头整体右移半格（与整备区 bench_shifted_right 同步）。"""
        if shop_expanded and not ignore_override and self.bench_shifted_right(w, h):
            return 0.5
        return 0.0

    def _map_board_x(
        self,
        x: float,
        w: int,
        h: int,
        *,
        shop_expanded: bool,
        ignore_override: bool = False,
    ) -> float:
        """
        将规范化棋盘/装备世界坐标 x 映射为当前投影坐标：
          - 联机首领战右侧镜像棋盘（Boss 在左侧）：3D 棋盘绕整备中心 x=2.0 水平镜像；
          - 单人/左侧首领战：展开态整体右移 +0.5 格；
          - 普通回合：原值不变。
        """
        if self.board_mirrored(w, h):
            return 4.0 - x
        return x + self._expanded_col_shift(w, h, shop_expanded=shop_expanded, ignore_override=ignore_override)

    def _raw_board_bbox(self, w: int, h: int, *, shop_expanded: bool) -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        x0 = self._map_board_x(0.0, w, h, shop_expanded=shop_expanded)
        x1 = self._map_board_x(7.0, w, h, shop_expanded=shop_expanded)
        xl, xr = min(x0, x1), max(x0, x1)
        pts = (
            cam.project_px(xl, 0, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(xr, 0, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(xr, 4, vw, vh, offset_x=vx, offset_y=vy),
            cam.project_px(xl, 4, vw, vh, offset_x=vx, offset_y=vy),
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
        # 1280×720、100% UI 的文字中心约为 (1216, 458)，从视口右下角缩放。
        return self.hud_point(w, h, 96.0, 393.0, from_bottom=True, ui_scale=k)

    def freeze_btn(self, w: int, h: int, k: float = 1.0) -> PixelPoint:
        return self.hud_point(w, h, 321.0, 393.0, from_bottom=True, ui_scale=k)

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

    # ── 商店 6 卡位与升级按钮矩形（对齐 ShopLayout.cs：原公式以 90% UI 为 k_rel=1.0，此处将 ui_scale 折算为 k/0.9）──
    def classic_card_row(self, w: int, h: int, k: float = 1.0, *, ignore_overrides=False) -> PixelRect:
        """Right-aligned six-slot footprint, including locked/empty positions."""
        custom = self._override_rect("classic_cards", w, h, ignore_overrides=ignore_overrides)
        if custom is not None:
            return custom
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=ignore_overrides)
        s = self.base_scale(vw, vh) * max(0.75, float(k) / 0.9)
        first = self._classic_card(vx, vy, vw, vh, s, 0)
        last = self._classic_card(vx, vy, vw, vh, s, 5)
        return PixelRect(first.x, first.y, last.x + last.w - first.x, first.h)

    @staticmethod
    def _classic_card(vx: int, vy: int, vw: int, vh: int, scale: float, slot: int) -> PixelRect:
        cx = vx + vw - (360 + (5 - slot) * 218.7) * scale
        return PixelRect(round(cx - 104 * scale), round(vy + vh - 266 * scale),
                         round(208 * scale), round(252 * scale))

    def shop_card_rect(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelRect:
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        bs = self.base_scale(vw, vh)
        k_rel = max(0.75, float(k) / 0.9)
        s = bs * k_rel
        if theme == "terminal":
            row = self._override_rect("classic_cards", w, h)
            card = self._classic_card(vx, vy, vw, vh, s, slot)
            if row is None:
                return card
            # 以实测原始六格做统一缩放。只移动父框 1 px 时六个格子应各自恰好移动 1 px。
            first = self._classic_card(vx, vy, vw, vh, s, 0)
            last = self._classic_card(vx, vy, vw, vh, s, 5)
            ratio = row.w / max(1, last.x + last.w - first.x)
            left = round((card.x - first.x) * ratio)
            right = round((card.x + card.w - first.x) * ratio)
            return PixelRect(row.x + left, row.y, max(1, right - left), row.h)
        top, bottom = (815.0, 1068.0) if theme == "ursus" else (808.0, 1070.0)
        anchor = (k_rel - 1.0) * bs
        left = vx + vw - 960.0 * s + (-599.0 + slot * 220.0) * s - 72.0 * anchor
        y_top = vy + vh - (1080.0 - top) * s - 36.0 * anchor
        rw = 210.0 * s
        rh = (bottom - top) * s + 36.0 * anchor
        return PixelRect(int(round(left)), int(round(y_top)), int(round(rw)), int(round(rh)))

    def shop_card_tap(self, slot: int, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        r = self.shop_card_rect(slot, w, h, k, theme)
        return PixelPoint(r.x + r.w // 2, int(round(r.y + r.h * 0.64)))

    def upgrade_btn_fallback(self, w: int, h: int, k: float = 1.0, theme: str = "terminal") -> PixelPoint:
        """升级卡槽位 0 的默认点击点（对齐 LEVEL/「升级」文字中心，不能偏到槽位 0 左侧空白处）。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        first = self.shop_card_rect(0, w, h, k, theme)
        s_ui = self.base_scale(vw, vh) * max(0.75, float(k))
        x = int(round(first.x + first.w * 0.63))
        y = int(round(vy + vh - 100.0 * s_ui))
        return PixelPoint(x, y)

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
        gx = self._map_board_x(col + 0.5, w, h, shop_expanded=shop_expanded)
        pt = cam.project_px(gx, row + (0.38 if is_drag_start else 0.50), vw, vh, offset_x=vx, offset_y=vy)
        return self._remap_board_pt(pt, w, h, shop_expanded=shop_expanded)

    def bench_slot_point(self, bench_idx: int, w: int, h: int, *, shop_expanded: bool, k: float = 1.0) -> PixelPoint:
        """整备区 0..9 号位（从左到右，游戏新买干员默认从最右 9 号位向左排队）身体正中坐标。"""
        idx = max(0, min(9, int(bench_idx)))
        if shop_expanded:
            hand = self.roi_hand_area(w, h, k, shop_expanded=True)
            slot_w = hand.w / 10.0
            cx = hand.x + int(round((idx + 0.5) * slot_w))
            cy = hand.y + int(round(hand.h * 0.55))
            return PixelPoint(cx, cy)
        # 收起态 3D 镜头拉远加宽整备区（1920x1080: x=205 + idx*149.5, y=906），
        # 直接复用与 ActionCompiler.cs 对齐的收起态格心，消除边缘槽位（#0/#9）高达 57px 的横向偏移。
        return self.recall_bench_drop_point(idx, w, h)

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
        if self.board_mirrored(w, h):
            # 右侧首领战装备栏整体靠左，但 #0 仍在最左边。1280×720 实机中
            # 收起态两端约 x=255/642，展开态约 x=292/607，间距略宽于棋盘格。
            gx = 2.5 + (idx - 4) * (1.05 if shop_expanded else 1.09)
        else:
            gx = self._map_board_x((idx + 1) + 0.5, w, h, shop_expanded=shop_expanded)
        return cam.project_px(gx, 4.22, vw, vh, offset_x=vx, offset_y=vy)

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
        return self.board_cell_point(to_col, to_row, w, h, shop_expanded=False)

    def facing_aim_segment(
        self,
        col: int,
        row: int,
        facing: str,
        w: int,
        h: int,
    ) -> tuple[PixelPoint, PixelPoint]:
        """计算干员落格后沿 2.5D 透视网格方向原地滑出的定朝向起终点（1080p 下拉出 360–430px / 720p 约 240–287px，稳稳越过白菱形边界；联机右侧镜像棋盘自动翻转 left/right）。"""
        f_norm = (facing or "right").strip().lower()
        if f_norm not in ("left", "right", "up", "down"):
            f_norm = "right"
        mirrored = self.board_mirrored(w, h)
        if mirrored:
            if f_norm == "left":
                f_norm = "right"
            elif f_norm == "right":
                f_norm = "left"
        dc = -1 if f_norm == "left" else (1 if f_norm == "right" else 0)
        dr = -1 if f_norm == "up" else (1 if f_norm == "down" else 0)
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        p0 = self.deploy_drag_target(col, row, w, h, shop_expanded=False)
        gx = self._map_board_x(col + 0.5, w, h, shop_expanded=False)
        adjacent = self.collapsed.project_px(gx + dc, row + 0.5 + dr, vw, vh, offset_x=vx, offset_y=vy)
        dx, dy = adjacent.x - p0.x, adjacent.y - p0.y
        norm = max(1e-6, math.hypot(dx, dy))
        dist_px = (360.0 if dc == 0 else 430.0) * self.base_scale(vw, vh)
        pad = max(1, round(16 * self.base_scale(vw, vh)))
        tx = max(vx + pad, min(vx + vw - pad, int(round(p0.x + dx / norm * dist_px))))
        ty = max(vy + pad, min(vy + vh - pad, int(round(p0.y + dy / norm * dist_px))))
        return p0, PixelPoint(tx, ty)

    # ── OCR 核心识别区域（对齐 EconomyReader.cs & ActionCompiler.cs）────────────
    def roi_top_banner(self, w: int, h: int, *, _ignore_override: bool = False) -> PixelRect:
        ovr = self._override_rect("top_banner", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        vx, vy, vw, vh = self.resolve_viewport(w, h, ignore_overrides=_ignore_override)
        return PixelRect(vx + int(vw * 0.12), vy, int(vw * 0.54), int(vh * 0.11))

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

    def roi_hand_area(
        self,
        w: int,
        h: int,
        k: float = 1.0,
        *,
        shop_expanded: bool = True,
        _ignore_override: bool = False,
        _ignore_viewport_override: bool | None = None,
    ) -> PixelRect:
        """展开态整备区 10 格横条 ROI（实测 1280x720: x=154..963, y=446..512，避开上方第 4 行装备区与右侧冻结按钮）。"""
        ovr = self._override_rect("hand_area", w, h, ignore_overrides=_ignore_override)
        if ovr is not None:
            return ovr
        norm = (0.1234, 0.6250, 0.6280, 0.0950) if k <= 0.95 else (0.1200, 0.6200, 0.6320, 0.0920)
        vp_ignore = _ignore_override if _ignore_viewport_override is None else bool(_ignore_viewport_override)
        rect = self._norm_rect(w, h, norm, ignore_overrides=vp_ignore)
        if shop_expanded and not _ignore_override and self.bench_shifted_right(w, h):
            return PixelRect(rect.x + round(rect.w / 20), rect.y, rect.w, rect.h)
        return rect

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

    def board_corners(self, w: int, h: int, *, shop_expanded: bool) -> tuple[PixelPoint, ...]:
        """7×4 棋盘在当前视口的逻辑四角（(0,0)->(7,0)->(7,4)->(0,4)），含手动校准与联机右侧镜像适配。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        x0 = self._map_board_x(0.0, w, h, shop_expanded=shop_expanded)
        x1 = self._map_board_x(7.0, w, h, shop_expanded=shop_expanded)
        return tuple(
            self._remap_board_pt(cam.project_px(x, y, vw, vh, offset_x=vx, offset_y=vy),
                                 w, h, shop_expanded=shop_expanded)
            for x, y in ((x0, 0), (x1, 0), (x1, 4), (x0, 4))
        )

    def board_cell_rect(self, col: int, row: int, w: int, h: int, *, shop_expanded: bool = True) -> PixelRect:
        """单应投影棋盘格 (col 0..6, row 0..3) 四角外接矩形。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        cam = self.expanded if shop_expanded else self.collapsed
        corners = tuple(
            self._remap_board_pt(
                cam.project_px(self._map_board_x(float(cc), w, h, shop_expanded=shop_expanded), rr, vw, vh, offset_x=vx, offset_y=vy),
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
        if shop_expanded:
            hand = self.roi_hand_area(w, h, k, shop_expanded=True)
            slot_w = hand.w / 10.0
            x1 = hand.x + int(round(idx * slot_w))
            x2 = hand.x + int(round((idx + 1) * slot_w))
            return self._clamp_rect(x1, hand.y, x2, hand.y + hand.h, w, h)
        _vx, _vy, vw, vh = self.resolve_viewport(w, h)
        pt = self.recall_bench_drop_point(idx, w, h)
        s = self.base_scale(vw, vh)
        half_w = max(16, int(round(74.75 * s)))
        half_h = max(16, int(round(70.0 * s * k)))
        return self._clamp_rect(pt.x - half_w, pt.y - half_h, pt.x + half_w, pt.y + half_h, w, h)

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
        if self.board_mirrored(w, h) and not _ignore_override:
            xa = 2.5 - 4.0 * (1.05 if shop_expanded else 1.09)
            xb = 2.5
        else:
            xa = self._map_board_x(1.5, w, h, shop_expanded=shop_expanded, ignore_override=_ignore_override)
            xb = self._map_board_x(5.5, w, h, shop_expanded=shop_expanded, ignore_override=_ignore_override)
        p_left = cam.project_px(min(xa, xb), 4.22, vw, vh, offset_x=vx, offset_y=vy)
        p_right = cam.project_px(max(xa, xb), 4.22, vw, vh, offset_x=vx, offset_y=vy)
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
        # 首领战顶部血条会把保护塔向右推到 x≈811，需包含右侧耐久数字。
        rw = max(1, int(round(116.0 * s)))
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

    def roi_detail_level_digits(self, w: int, h: int) -> PixelRect:
        """详情栏左栏干员等级纯数字子区 ROI：避开左侧小字 LV 与上方长干员名底部笔画，防 160/M1/7 粘连误读。"""
        vx, vy, vw, vh = self.resolve_viewport(w, h)
        s = self.base_scale(vw, vh)
        return self._clamp_rect(vx + int(round(168.0 * s)), vy + int(round(316.0 * s)), vx + int(round(260.0 * s)), vy + int(round(374.0 * s)), w, h)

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
            "classic_cards": self.classic_card_row(w, h, k, ignore_overrides=ignore_overrides).to_norm_rect(w, h),
            "shop_strip": self.roi_shop_strip(w, h, _ignore_override=ignore_overrides).to_norm_rect(w, h),
        }
