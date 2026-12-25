"""
===============================================================================
StrongholdMAA 棋盘透明悬浮窗（overlay_window.py）
===============================================================================
基于 PySide6 原生无边框透明顶层 QWidget + QPainter 矢量绘制：
  - Win32 WS_EX_LAYERED | WS_EX_TRANSPARENT 鼠标完全穿透 + Qt.WA_TransparentForMouseEvents；
  - Win32 RegisterHotKey + QAbstractNativeEventFilter 全局热键（Ctrl+Shift+O 显隐，
    Ctrl+Shift+L 锁定穿透 vs 微工具条拖拽解锁），热键注册失败时静默降级绝不崩溃；
  - 支持 PC 官服（UnityWndClass）与 MuMu 12 / 雷电 9 等模拟器 EnumChildWindows
    渲染子窗口精准定位，支持混合 DPI（GetDpiForWindow / 96.0）物理-逻辑换算；
  - 复用 StrongholdGeometry（collapsed / expanded 单应矩阵与黑边裁剪）投影 7×4 棋盘格、
    出怪路线、手操建议箭头与朝向扇形锥，以及能天使 Q 版预测 HUD 卡片；
  - 严格离线/无头兼容：缺少 PySide6 或 --headless 环境下导入绝不崩溃。
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

_ROOT = Path(__file__).resolve().parent
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for _p in (str(_ROOT), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.geometry import BoardHomography, PixelPoint, StrongholdGeometry  # noqa: E402

_LOGGER = logging.getLogger("stronghold_maa.overlay")

# ── Win32 常量 ────────────────────────────────────────────────────────────────
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000

WM_HOTKEY = 0x0312
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_O = 0x4F
VK_L = 0x4C

HOTKEY_TOGGLE_VISIBLE = 0x534F  # 'SO'
HOTKEY_TOGGLE_LOCK = 0x534C     # 'SL'

MONITOR_DEFAULTTONEAREST = 0x00000002
MDT_EFFECTIVE_DPI = 0

_NON_GAME_CLASSES: tuple[str, ...] = (
    "Chrome_WidgetWin",
    "MozillaWindowClass",
    "CabinetWClass",
    "Notepad",
    "ConsoleWindowClass",
    "CASCADIA_HOSTING_WINDOW_CLASS",
)
_SELF_TITLE_TOKENS: tuple[str, ...] = (
    "StrongholdOverlay",
    "StrongholdMAA",
    "卫戍协议 V7 实机战术控制台",
)
_EMULATOR_TITLE_TOKENS: tuple[str, ...] = (
    "MuMu",
    "雷电",
    "LDPlayer",
    "BlueStacks",
    "夜神",
)
_EMULATOR_CLASS_TOKENS: tuple[str, ...] = (
    "nemu",
    "ldplayer",
    "qt5156qwindowicon",
    "theRender".lower(),
)
_EMULATOR_RENDER_CLASS_TOKENS: tuple[str, ...] = (
    "nemuwin",
    "renderwindow",
    "therender",
    "subwin",
    "subrender",
    "dxrender",
    "opengl",
)

# ── 可选 PySide6 导入（便携无 Qt 环境绝不崩溃）─────────────────────────────────
try:
    from PySide6.QtCore import (
        QAbstractNativeEventFilter,
        QByteArray,
        QPoint,
        QPointF,
        QRectF,
        QTimer,
        Qt,
        Signal,
    )
    from PySide6.QtGui import (
        QColor,
        QFont,
        QFontMetricsF,
        QImage,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
        QPolygonF,
    )
    from PySide6.QtWidgets import (
        QApplication,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QWidget,
    )
    PYSIDE6_AVAILABLE = True
except Exception:  # pragma: no cover - 无 PySide6 环境降级
    QAbstractNativeEventFilter = object  # type: ignore[assignment,misc]
    QByteArray = Any  # type: ignore[assignment,misc]
    QPoint = Any  # type: ignore[assignment,misc]
    QPointF = Any  # type: ignore[assignment,misc]
    QRectF = Any  # type: ignore[assignment,misc]
    QTimer = Any  # type: ignore[assignment,misc]
    Qt = Any  # type: ignore[assignment,misc]
    Signal = None  # type: ignore[assignment,misc]
    QColor = Any  # type: ignore[assignment,misc]
    QFont = Any  # type: ignore[assignment,misc]
    QFontMetricsF = Any  # type: ignore[assignment,misc]
    QPainter = Any  # type: ignore[assignment,misc]
    QPainterPath = Any  # type: ignore[assignment,misc]
    QPen = Any  # type: ignore[assignment,misc]
    QPixmap = Any  # type: ignore[assignment,misc]
    QPolygonF = Any  # type: ignore[assignment,misc]
    QApplication = Any  # type: ignore[assignment,misc]
    QHBoxLayout = Any  # type: ignore[assignment,misc]
    QLabel = Any  # type: ignore[assignment,misc]
    QPushButton = Any  # type: ignore[assignment,misc]
    QWidget = object  # type: ignore[assignment,misc]
    PYSIDE6_AVAILABLE = False

try:
    from PySide6.QtSvg import QSvgRenderer
    QTSVG_AVAILABLE = True
except Exception:  # pragma: no cover
    QSvgRenderer = None  # type: ignore[assignment,misc]
    QTSVG_AVAILABLE = False


def overlay_available() -> bool:
    """当前 Python 运行时是否具备透明悬浮窗所需 PySide6 图形组件。"""
    return bool(PYSIDE6_AVAILABLE)


# ── 内置原创 Q 版能天使矢量 SVG（当 ui/assets 尚未就绪时兜底）──────────────────
EXUSIAI_CHIBI_SVGS: dict[str, str] = {
    "idle": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
        '<defs><radialGradient id="bg" cx="50%" cy="45%" r="55%">'
        '<stop offset="0%" stop-color="#262030"/><stop offset="100%" stop-color="#0d0e13"/>'
        '</radialGradient></defs>'
        '<circle cx="48" cy="48" r="46" fill="url(#bg)" stroke="#ffb84d" stroke-width="2.5"/>'
        '<ellipse cx="48" cy="14" rx="18" ry="4.5" fill="none" stroke="#ffb84d" stroke-width="3"/>'
        '<path d="M22 46 C20 26 34 18 48 18 C62 18 76 26 74 46 L70 62 L26 62 Z" fill="#ff4d4f"/>'
        '<circle cx="48" cy="48" r="19" fill="#ffe6d6"/>'
        '<path d="M28 43 C32 30 43 26 48 26 C53 26 64 30 68 43 C63 37 56 36 48 39 C40 36 33 37 28 43 Z" fill="#ff4d4f"/>'
        '<circle cx="41" cy="49" r="3" fill="#231c28"/><circle cx="55" cy="49" r="3" fill="#231c28"/>'
        '<circle cx="42" cy="48" r="1" fill="#ffb84d"/><circle cx="56" cy="48" r="1" fill="#ffb84d"/>'
        '<path d="M44 56 Q48 60 52 56" fill="none" stroke="#d9534f" stroke-width="2" stroke-linecap="round"/>'
        '<path d="M30 69 Q48 63 66 69 L69 84 Q48 90 27 84 Z" fill="#1d202d" stroke="#ff4d4f" stroke-width="1.8"/>'
        '<circle cx="67" cy="70" r="6" fill="#ff4d4f" stroke="#ffb84d" stroke-width="1.5"/>'
        '</svg>'
    ),
    "battle": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
        '<circle cx="48" cy="48" r="46" fill="#161822" stroke="#ff4d4f" stroke-width="2.5"/>'
        '<ellipse cx="48" cy="14" rx="20" ry="5" fill="none" stroke="#ffb84d" stroke-width="3.2"/>'
        '<path d="M22 46 C20 26 34 18 48 18 C62 18 76 26 74 46 L70 62 L26 62 Z" fill="#ff4d4f"/>'
        '<circle cx="48" cy="48" r="19" fill="#ffe6d6"/>'
        '<rect x="31" y="42" width="34" height="10" rx="5" fill="#161822" stroke="#ffb84d" stroke-width="2"/>'
        '<circle cx="41" cy="47" r="2.6" fill="#38d9a9"/><circle cx="55" cy="47" r="2.6" fill="#38d9a9"/>'
        '<path d="M43 57 L53 55" stroke="#d9534f" stroke-width="2.2" stroke-linecap="round"/>'
        '<path d="M30 69 Q48 63 66 69 L69 84 Q48 90 27 84 Z" fill="#1d202d" stroke="#ffb84d" stroke-width="1.8"/>'
        '</svg>'
    ),
    "alert": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
        '<circle cx="48" cy="48" r="46" fill="#1d1419" stroke="#ff4d4f" stroke-width="3"/>'
        '<ellipse cx="48" cy="14" rx="18" ry="4.5" fill="none" stroke="#ff7875" stroke-width="3"/>'
        '<path d="M22 46 C20 26 34 18 48 18 C62 18 76 26 74 46 L70 62 L26 62 Z" fill="#ff4d4f"/>'
        '<circle cx="48" cy="48" r="19" fill="#ffe6d6"/>'
        '<path d="M36 44 L44 46 M60 44 L52 46" stroke="#231c28" stroke-width="2.4" stroke-linecap="round"/>'
        '<circle cx="41" cy="50" r="2.8" fill="#ff4d4f"/><circle cx="55" cy="50" r="2.8" fill="#ff4d4f"/>'
        '<ellipse cx="48" cy="58" rx="3" ry="2.4" fill="#d9534f"/>'
        '<circle cx="74" cy="24" r="9" fill="#ff4d4f" stroke="#ffb84d" stroke-width="1.5"/>'
        '<text x="74" y="28" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">!</text>'
        '</svg>'
    ),
    "victory": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
        '<circle cx="48" cy="48" r="46" fill="#131f24" stroke="#38d9a9" stroke-width="2.5"/>'
        '<ellipse cx="48" cy="14" rx="20" ry="5" fill="none" stroke="#ffb84d" stroke-width="3.2"/>'
        '<path d="M22 46 C20 26 34 18 48 18 C62 18 76 26 74 46 L70 62 L26 62 Z" fill="#ff4d4f"/>'
        '<circle cx="48" cy="48" r="19" fill="#ffe6d6"/>'
        '<path d="M37 49 Q41 44 45 49 M51 49 Q55 44 59 49" fill="none" stroke="#231c28" stroke-width="2.4" stroke-linecap="round"/>'
        '<path d="M42 55 Q48 61 54 55" fill="none" stroke="#ff4d4f" stroke-width="2.3" stroke-linecap="round"/>'
        '<polygon points="75,20 77,25 82,25 78,28 79,33 75,30 71,33 72,28 68,25 73,25" fill="#ffb84d"/>'
        '</svg>'
    ),
}


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return default
        return int(val)
    try:
        s = str(val).strip()
        if not s:
            return default
        fv = float(s)
        if not math.isfinite(fv):
            return default
        return int(fv)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(fv):
        return default
    return fv


def _safe_cell_xy(cell: Any) -> tuple[int, int] | None:
    if not isinstance(cell, (list, tuple)) or len(cell) < 2:
        return None
    col = _safe_int(cell[0])
    row = _safe_int(cell[1])
    if col is None or row is None:
        return None
    return (col, row)


def resolve_exusiai_image_path(mood: str, assets_dir: Path | None = None) -> Path | None:
    """定位 ui/assets/exusiai_<mood>.png 路径，缺失或非合法 PNG 时返回 None。"""
    m = str(mood or "idle").strip().lower()
    if m not in EXUSIAI_CHIBI_SVGS:
        m = "idle"
    candidates = []
    if assets_dir is not None:
        candidates.append(Path(assets_dir) / f"exusiai_{m}.png")
    candidates.append(_ROOT / "ui" / "assets" / f"exusiai_{m}.png")
    for fp in candidates:
        try:
            if fp.is_file() and not fp.is_symlink():
                with fp.open("rb") as f:
                    if f.read(8) == b"\x89PNG\r\n\x1a\n":
                        return fp
        except Exception:
            continue
    return None


def load_exusiai_image_bytes(mood: str, assets_dir: Path | None = None) -> bytes | None:
    """优先从 ui/assets/exusiai_<mood>.png 加载透明底 Q 版头像，缺失时返回 None 以回退 SVG。"""
    fp = resolve_exusiai_image_path(mood, assets_dir)
    if fp is None:
        return None
    try:
        return fp.read_bytes()
    except Exception:
        return None


def load_exusiai_svg_bytes(mood: str, assets_dir: Path | None = None) -> bytes:
    """优先从 ui/assets/exusiai_<mood>.svg 加载，缺失时回退内置原创矢量 SVG。"""
    m = str(mood or "idle").strip().lower()
    if m not in EXUSIAI_CHIBI_SVGS:
        m = "idle"
    candidates = []
    if assets_dir is not None:
        candidates.append(Path(assets_dir) / f"exusiai_{m}.svg")
    candidates.append(_ROOT / "ui" / "assets" / f"exusiai_{m}.svg")
    for fp in candidates:
        try:
            if fp.is_file() and not fp.is_symlink():
                raw = fp.read_bytes()
                if b"<svg" in raw[:512]:
                    return raw
        except Exception:
            continue
    return EXUSIAI_CHIBI_SVGS[m].encode("utf-8")


# ── Win32 窗口数据模型与后端抽象 ──────────────────────────────────────────────
@dataclass(frozen=True)
class Win32WindowInfo:
    hwnd: int
    title: str
    class_name: str
    width: int
    height: int
    visible: bool = True
    iconic: bool = False
    client_rect_px: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class TargetWindowMatch:
    outer_hwnd: int
    render_hwnd: int
    window_match_kind: str  # "pc_client" | "emulator_child" | "emulator_outer_fallback" | "not_found"
    title: str
    class_name: str
    visible: bool
    minimized: bool
    client_rect_px: tuple[int, int, int, int] | None
    dpi: int = 96
    dpr: float = 1.0


class Win32WindowBackend(Protocol):
    def enum_windows(self) -> list[Win32WindowInfo]: ...
    def enum_child_windows(self, parent_hwnd: int) -> list[Win32WindowInfo]: ...
    def get_client_rect_screen(self, hwnd: int) -> tuple[int, int, int, int] | None: ...
    def is_window(self, hwnd: int) -> bool: ...
    def is_window_visible(self, hwnd: int) -> bool: ...
    def is_iconic(self, hwnd: int) -> bool: ...
    def get_dpi_for_window(self, hwnd: int) -> int: ...
    def apply_click_through(self, hwnd: int, enabled: bool) -> bool: ...
    def register_hotkey(self, hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool: ...
    def unregister_hotkey(self, hwnd: int, hotkey_id: int) -> bool: ...


class SystemWin32Backend:
    """Windows ctypes Win32 窗口与全局热键后端（支持注入 Mock user32/shcore）。"""

    def __init__(self, *, user32: Any = None, shcore: Any = None) -> None:
        if user32 is not None:
            self._user32 = user32
        elif sys.platform == "win32":
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        else:
            self._user32 = None

        if shcore is not None:
            self._shcore = shcore
        elif sys.platform == "win32":
            try:
                self._shcore = ctypes.WinDLL("shcore", use_last_error=True)
            except Exception:
                self._shcore = None
        else:
            self._shcore = None

    def is_foreground_game(self, match: TargetWindowMatch) -> bool:
        """Never sample an arbitrary window selected by a custom title filter."""
        u = self._user32
        if not u or not match.outer_hwnd or not match.render_hwnd or not match.visible or match.minimized:
            return False
        try:
            if u.GetForegroundWindow() != match.outer_hwnd or not u.IsWindow(match.render_hwnd):
                return False
            if match.render_hwnd != match.outer_hwnd and not u.IsChild(match.outer_hwnd, match.render_hwnd):
                return False
            title, cls = self._read_title_and_class(match.outer_hwnd)
            if _is_excluded_window(Win32WindowInfo(match.outer_hwnd, title, cls, 0, 0)):
                return False
            if match.window_match_kind == "pc_client":
                return "UnityWndClass" in cls and ("明日方舟" in title or "Arknights" in title)
            return match.window_match_kind.startswith("emulator_") and any(
                token in title for token in _EMULATOR_TITLE_TOKENS
            )
        except (AttributeError, OSError, TypeError):
            return False

    def _read_title_and_class(self, hwnd: int) -> tuple[str, str]:
        u = self._user32
        if u is None:
            return "", ""
        tbuf = ctypes.create_unicode_buffer(512)
        cbuf = ctypes.create_unicode_buffer(256)
        try:
            u.GetWindowTextW(hwnd, tbuf, len(tbuf))
        except Exception:
            pass
        try:
            u.GetClassNameW(hwnd, cbuf, len(cbuf))
        except Exception:
            pass
        return str(tbuf.value or ""), str(cbuf.value or "")

    def get_client_rect_screen(self, hwnd: int) -> tuple[int, int, int, int] | None:
        u = self._user32
        if u is None or not hwnd:
            return None
        rect = wintypes.RECT()
        pt = wintypes.POINT(0, 0)
        try:
            if not u.GetClientRect(hwnd, ctypes.byref(rect)):
                return None
            if not u.ClientToScreen(hwnd, ctypes.byref(pt)):
                return None
        except Exception:
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w <= 0 or h <= 0:
            return None
        return (int(pt.x), int(pt.y), w, h)

    def is_window(self, hwnd: int) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            return bool(u.IsWindow(hwnd))
        except Exception:
            return False

    def is_window_visible(self, hwnd: int) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            return bool(u.IsWindowVisible(hwnd))
        except Exception:
            return False

    def is_iconic(self, hwnd: int) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            return bool(u.IsIconic(hwnd))
        except Exception:
            return False

    def enum_windows(self) -> list[Win32WindowInfo]:
        u = self._user32
        if u is None:
            return []
        out: list[Win32WindowInfo] = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            vis = self.is_window_visible(hwnd)
            if not vis:
                return True
            title, cls = self._read_title_and_class(hwnd)
            iconic = self.is_iconic(hwnd)
            rc = None if iconic else self.get_client_rect_screen(hwnd)
            w, h = (rc[2], rc[3]) if rc else (0, 0)
            out.append(
                Win32WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    class_name=cls,
                    width=w,
                    height=h,
                    visible=vis,
                    iconic=iconic,
                    client_rect_px=rc,
                )
            )
            return True

        try:
            u.EnumWindows(enum_proc(_cb), 0)
        except Exception:
            pass
        return out

    def enum_child_windows(self, parent_hwnd: int) -> list[Win32WindowInfo]:
        u = self._user32
        if u is None or not parent_hwnd:
            return []
        out: list[Win32WindowInfo] = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            vis = self.is_window_visible(hwnd)
            if not vis:
                return True
            title, cls = self._read_title_and_class(hwnd)
            rc = self.get_client_rect_screen(hwnd)
            w, h = (rc[2], rc[3]) if rc else (0, 0)
            out.append(
                Win32WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    class_name=cls,
                    width=w,
                    height=h,
                    visible=vis,
                    iconic=False,
                    client_rect_px=rc,
                )
            )
            return True

        try:
            u.EnumChildWindows(parent_hwnd, enum_proc(_cb), 0)
        except Exception:
            pass
        return out

    def get_dpi_for_window(self, hwnd: int) -> int:
        u = self._user32
        if u is not None and hwnd:
            fn = getattr(u, "GetDpiForWindow", None)
            if fn is not None:
                try:
                    dpi = int(fn(hwnd))
                    if dpi >= 48:
                        return dpi
                except Exception:
                    pass
            mon_fn = getattr(u, "MonitorFromWindow", None)
            sh = self._shcore
            if mon_fn is not None and sh is not None and hasattr(sh, "GetDpiForMonitor"):
                try:
                    hmon = mon_fn(hwnd, MONITOR_DEFAULTTONEAREST)
                    if hmon:
                        dx = wintypes.UINT(96)
                        dy = wintypes.UINT(96)
                        hr = int(sh.GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, ctypes.byref(dx), ctypes.byref(dy)))
                        if hr == 0 and int(dx.value) >= 48:
                            return int(dx.value)
                except Exception:
                    pass
        return 96

    def apply_click_through(self, hwnd: int, enabled: bool) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            ex_style = int(u.GetWindowLongW(hwnd, GWL_EXSTYLE))
            if enabled:
                new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                new_style = (ex_style | WS_EX_LAYERED) & (0xFFFFFFFF ^ WS_EX_TRANSPARENT)
            u.SetWindowLongW(hwnd, GWL_EXSTYLE, int(new_style))
            return True
        except Exception:
            return False

    def register_hotkey(self, hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            if bool(u.RegisterHotKey(hwnd, int(hotkey_id), int(modifiers | MOD_NOREPEAT), int(vk))):
                return True
        except Exception:
            pass
        try:
            return bool(u.RegisterHotKey(hwnd, int(hotkey_id), int(modifiers), int(vk)))
        except Exception:
            return False

    def unregister_hotkey(self, hwnd: int, hotkey_id: int) -> bool:
        u = self._user32
        if u is None or not hwnd:
            return False
        try:
            return bool(u.UnregisterHotKey(hwnd, int(hotkey_id)))
        except Exception:
            return False


# ── 目标窗口匹配与混合 DPI 转换 ───────────────────────────────────────────────
def _is_excluded_window(win: Win32WindowInfo) -> bool:
    cls = win.class_name or ""
    title = win.title or ""
    if any(tok in cls for tok in _NON_GAME_CLASSES):
        return True
    if any(tok in title for tok in _SELF_TITLE_TOKENS):
        return True
    return False


def _is_emulator_window(win: Win32WindowInfo) -> bool:
    title = win.title or ""
    cls_low = (win.class_name or "").lower()
    if any(tok in title for tok in _EMULATOR_TITLE_TOKENS):
        return True
    if any(tok in cls_low for tok in _EMULATOR_CLASS_TOKENS):
        return True
    return False


def _pick_emulator_render_child(
    outer_rect: tuple[int, int, int, int],
    children: list[Win32WindowInfo],
) -> Win32WindowInfo | None:
    _ox, _oy, ow, oh = outer_rect
    outer_area = max(1, int(ow) * int(oh))
    target_ar = 16.0 / 9.0
    scored: list[tuple[tuple[int, float, float], Win32WindowInfo]] = []
    for ch in children:
        if not ch.visible:
            continue
        cw = ch.width if ch.width > 0 else (ch.client_rect_px[2] if ch.client_rect_px else 0)
        ch_h = ch.height if ch.height > 0 else (ch.client_rect_px[3] if ch.client_rect_px else 0)
        if cw < 200 or ch_h < 120:
            continue
        area = cw * ch_h
        area_ratio = area / float(outer_area)
        cls_low = (ch.class_name or "").lower()
        is_known = any(tok in cls_low for tok in _EMULATOR_RENDER_CLASS_TOKENS)
        if not ((is_known and area_ratio >= 0.40) or area_ratio >= 0.70):
            continue
        # 剔除窄长工具栏（高度或宽度不足外框 45%）
        if ch_h < 0.45 * oh or cw < 0.45 * ow:
            continue
        ar_err = abs((cw / float(max(1, ch_h))) - target_ar)
        scored.append(((0 if is_known else 1, ar_err, -area_ratio), ch))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    return scored[0][1]


def physical_rect_to_logical(
    client_rect_px: tuple[int, int, int, int],
    dpi: int,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int, int, int]:
    """按目标窗口所在显示器的 DPI（dpi / 96.0）将物理像素客户区矩形换算为 Qt 逻辑坐标。"""
    px, py, pw, ph = client_rect_px
    dpr = max(0.5, float(dpi or 96) / 96.0)
    lx = int(round((px + int(offset_x)) / dpr))
    ly = int(round((py + int(offset_y)) / dpr))
    lw = max(1, int(round(pw / dpr)))
    lh = max(1, int(round(ph / dpr)))
    return (lx, ly, lw, lh)


def resolve_target_window(
    backend: Win32WindowBackend,
    *,
    target_filter: str = "",
) -> TargetWindowMatch:
    """探测《明日方舟》PC 官服或安卓模拟器渲染子窗口，并返回客户区矩形与 DPI。"""
    wins = backend.enum_windows()
    filt = str(target_filter or "").strip().lower()

    pc_candidates: list[Win32WindowInfo] = []
    emu_candidates: list[Win32WindowInfo] = []
    filter_candidates: list[Win32WindowInfo] = []

    for w in wins:
        if not w.visible or _is_excluded_window(w):
            continue
        title = w.title or ""
        cls = w.class_name or ""
        if filt and (filt in title.lower() or filt in cls.lower()):
            filter_candidates.append(w)
        is_emu = _is_emulator_window(w)
        is_unity = "UnityWndClass" in cls
        is_ark = ("明日方舟" in title) or ("Arknights" in title)
        if is_unity and is_ark and not is_emu:
            pc_candidates.append(w)
        elif is_emu:
            emu_candidates.append(w)

    ordered = filter_candidates + pc_candidates + emu_candidates
    seen: set[int] = set()
    chosen: Win32WindowInfo | None = None
    for cand in ordered:
        if cand.hwnd in seen:
            continue
        seen.add(cand.hwnd)
        chosen = cand
        break

    if chosen is None:
        return TargetWindowMatch(
            outer_hwnd=0,
            render_hwnd=0,
            window_match_kind="not_found",
            title="",
            class_name="",
            visible=False,
            minimized=False,
            client_rect_px=None,
            dpi=96,
            dpr=1.0,
        )

    minimized = bool(chosen.iconic or backend.is_iconic(chosen.hwnd))
    visible = bool(chosen.visible and backend.is_window_visible(chosen.hwnd) and not minimized)
    is_emu = _is_emulator_window(chosen)
    is_pc = ("UnityWndClass" in (chosen.class_name or "")) and not is_emu

    if minimized or not visible:
        dpi = backend.get_dpi_for_window(chosen.hwnd)
        return TargetWindowMatch(
            outer_hwnd=chosen.hwnd,
            render_hwnd=chosen.hwnd,
            window_match_kind="pc_client" if is_pc else "emulator_outer_fallback",
            title=chosen.title,
            class_name=chosen.class_name,
            visible=False,
            minimized=True,
            client_rect_px=None,
            dpi=dpi,
            dpr=max(0.5, float(dpi) / 96.0),
        )

    outer_rect = chosen.client_rect_px or backend.get_client_rect_screen(chosen.hwnd)
    if outer_rect is None:
        return TargetWindowMatch(
            outer_hwnd=chosen.hwnd,
            render_hwnd=chosen.hwnd,
            window_match_kind="pc_client" if is_pc else "emulator_outer_fallback",
            title=chosen.title,
            class_name=chosen.class_name,
            visible=False,
            minimized=False,
            client_rect_px=None,
            dpi=96,
            dpr=1.0,
        )

    if is_pc:
        dpi = backend.get_dpi_for_window(chosen.hwnd)
        return TargetWindowMatch(
            outer_hwnd=chosen.hwnd,
            render_hwnd=chosen.hwnd,
            window_match_kind="pc_client",
            title=chosen.title,
            class_name=chosen.class_name,
            visible=True,
            minimized=False,
            client_rect_px=outer_rect,
            dpi=dpi,
            dpr=max(0.5, float(dpi) / 96.0),
        )

    children = backend.enum_child_windows(chosen.hwnd)
    render_child = _pick_emulator_render_child(outer_rect, children)
    if render_child is not None:
        child_rect = render_child.client_rect_px or backend.get_client_rect_screen(render_child.hwnd)
        if child_rect is not None:
            dpi = backend.get_dpi_for_window(render_child.hwnd)
            return TargetWindowMatch(
                outer_hwnd=chosen.hwnd,
                render_hwnd=render_child.hwnd,
                window_match_kind="emulator_child",
                title=chosen.title,
                class_name=chosen.class_name,
                visible=True,
                minimized=False,
                client_rect_px=child_rect,
                dpi=dpi,
                dpr=max(0.5, float(dpi) / 96.0),
            )

    dpi = backend.get_dpi_for_window(chosen.hwnd)
    return TargetWindowMatch(
        outer_hwnd=chosen.hwnd,
        render_hwnd=chosen.hwnd,
        window_match_kind="emulator_outer_fallback",
        title=chosen.title,
        class_name=chosen.class_name,
        visible=True,
        minimized=False,
        client_rect_px=outer_rect,
        dpi=dpi,
        dpr=max(0.5, float(dpi) / 96.0),
    )


# ── 棋盘几何与地图路线投影器 ───────────────────────────────────────────────────
class OverlayProjector:
    """复用 StrongholdGeometry 与 garrison_maps.json 将逻辑网格精确投影到悬浮窗像素坐标。"""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else (_RL_DIR / "data")
        self.geometry = StrongholdGeometry(self.data_dir, roi_config_path=None)
        # Right-hand boss combat zooms in relative to the collapsed shop camera.
        # Tile seams measured in the 16:9 game client, excluding emulator chrome.
        self._right_battle = BoardHomography([
            ((-2, 0), (0.228, 0.278)), ((4, 0), (0.622, 0.278)),
            ((-2, 4), (0.177, 0.714)), ((4, 4), (0.650, 0.714)),
        ])
        self._in_battle = False
        self.map_routes: dict[str, list[dict[str, Any]]] = {}
        maps_file = self.data_dir / "garrison_maps.json"
        if maps_file.is_file():
            try:
                raw = json.loads(maps_file.read_text(encoding="utf-8"))
                for item in raw.get("maps") or []:
                    mid = str(item.get("id") or "").strip()
                    if mid:
                        self.map_routes[mid] = list(item.get("routes") or [])
            except Exception:
                pass

    def set_layout(self, width: int, height: int, *, mirrored: bool, shifted: bool, battle: bool) -> None:
        self.geometry.set_board_layout(width, height, mirrored=mirrored, shifted=shifted)
        self._in_battle = battle

    def active_viewport(self, width: int, height: int) -> tuple[int, int, int, int]:
        return self.geometry.resolve_viewport(width, height)

    def project_board_point(
        self,
        col_f: float,
        row_f: float,
        width: int,
        height: int,
        *,
        shop_expanded: bool,
    ) -> tuple[float, float]:
        vx, vy, vw, vh = self.geometry.resolve_viewport(width, height)
        cam = self.geometry.expanded if shop_expanded else self.geometry.collapsed
        if self._in_battle and self.geometry.board_mirrored(width, height):
            cam = self._right_battle
        col = self.geometry._map_board_x(float(col_f), width, height, shop_expanded=shop_expanded)
        nx, ny = cam.project_norm(col, float(row_f))
        sx, sy = cam.aspect_scale(vw, vh)
        nx = 0.5 + (nx - 0.5) * sx
        ny = 0.5 + (ny - 0.5) * sy
        px = vx + nx * vw
        py = vy + ny * vh
        return float(px), float(py)

    def project_board_cell_quad(
        self,
        col: int,
        row: int,
        width: int,
        height: int,
        *,
        shop_expanded: bool,
    ) -> list[tuple[float, float]]:
        return [
            self.project_board_point(cc, rr, width, height, shop_expanded=shop_expanded)
            for cc, rr in ((col, row), (col + 1, row), (col + 1, row + 1), (col, row + 1))
        ]

    def project_route_polyline(
        self,
        cells: list[Any],
        width: int,
        height: int,
        *,
        shop_expanded: bool,
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for item in cells or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            cf = _safe_float(item[0])
            rf = _safe_float(item[1])
            if cf is None or rf is None:
                continue
            pts.append(self.project_board_point(cf + 0.5, rf + 0.5, width, height, shop_expanded=shop_expanded))
        return pts

    def resolve_source_point(
        self,
        kind: str,
        slot: Any,
        cell: Any,
        width: int,
        height: int,
        *,
        shop_expanded: bool,
    ) -> tuple[float, float] | None:
        k = str(kind or "").strip().lower()
        slot_int = _safe_int(slot)
        try:
            if k == "shop" and slot_int is not None:
                rc = self.geometry.shop_card_rect(slot_int, width, height)
                return (float(rc.x + rc.w * 0.5), float(rc.y + rc.h * 0.35))
            if k == "bench" and slot_int is not None:
                pt: PixelPoint = self.geometry.bench_slot_point(slot_int, width, height, shop_expanded=shop_expanded)
                return (float(pt.x), float(pt.y))
            if k == "equip" and slot_int is not None:
                pt = self.geometry.equip_slot_point(slot_int, width, height, shop_expanded=shop_expanded)
                return (float(pt.x), float(pt.y))
            if k == "board":
                xy = _safe_cell_xy(cell)
                if xy is not None:
                    return self.project_board_point(
                        float(xy[0]) + 0.5,
                        float(xy[1]) + 0.5,
                        width,
                        height,
                        shop_expanded=shop_expanded,
                    )
        except (TypeError, ValueError):
            return None
        return None

    def resolve_action_badge_point(
        self,
        action_kind: str,
        arrow: dict[str, Any] | None,
        width: int,
        height: int,
        *,
        shop_expanded: bool,
    ) -> tuple[float, float] | None:
        if arrow:
            pt = self.resolve_source_point(
                str(arrow.get("from_kind") or ""),
                arrow.get("from_slot"),
                arrow.get("from_cell"),
                width,
                height,
                shop_expanded=shop_expanded,
            )
            if pt is not None:
                return pt
            xy = _safe_cell_xy(arrow.get("to_cell"))
            if xy is not None:
                return self.project_board_point(
                    float(xy[0]) + 0.5,
                    float(xy[1]) + 0.5,
                    width,
                    height,
                    shop_expanded=shop_expanded,
                )
        ak = str(action_kind or "").strip().lower()
        if ak == "upgrade":
            p = self.geometry.upgrade_btn_fallback(width, height)
            return (float(p.x), float(p.y))
        if ak == "refresh":
            p = self.geometry.refresh_btn(width, height)
            return (float(p.x), float(p.y))
        if ak == "freeze":
            p = self.geometry.freeze_btn(width, height)
            return (float(p.x), float(p.y))
        if ak == "end":
            p = self.geometry.ready_btn(width, height)
            return (float(p.x), float(p.y))
        return None


# ── 状态规范化与本地无代理 HTTP 轮询 ───────────────────────────────────────────
def default_overlay_state() -> dict[str, Any]:
    return {
        "empty": True,
        "round": None,
        "map_id": "",
        "map_locked": False,
        "shop_expanded": False,
        "play_mode": "solo",
        "is_battle": False,
        "board_mirrored": False,
        "bench_shifted_right": False,
        "routes": [],
        "board_cells": [],
        "battle_prediction": None,
        "hand_advice": None,
        "exusiai_mood": "idle",
        "perception_mode": "ocr",
        "packet_status": None,
        "packet_trace": None,
        "overlay_config": None,
    }


def normalize_overlay_state(raw: Any, projector: OverlayProjector | None = None) -> dict[str, Any]:
    """兼容 /api/overlay-state 精简结构与 ai_memory_state 完整快照，返回统一安全字典。"""
    base = default_overlay_state()
    if not isinstance(raw, dict):
        return base

    match = raw.get("match") if isinstance(raw.get("match"), dict) else {}
    ocr = raw.get("ocr") if isinstance(raw.get("ocr"), dict) else {}
    board = raw.get("board") if isinstance(raw.get("board"), dict) else {}

    map_id = str(raw.get("map_id") if raw.get("map_id") is not None else (match.get("map_id") or "")).strip()
    map_locked = bool(raw.get("map_locked") if "map_locked" in raw else match.get("map_locked", bool(map_id)))
    shop_expanded = bool(raw.get("shop_expanded") if "shop_expanded" in raw else ocr.get("shop_expanded", False))
    rnd = raw.get("round")
    if rnd is None:
        rnd = ocr.get("round")
    if rnd is None and isinstance(raw.get("battle_prediction"), dict):
        rnd = raw["battle_prediction"].get("round_num")
    if rnd is None and isinstance(raw.get("hand_advice"), dict):
        rnd = raw["hand_advice"].get("round_num")

    routes = raw.get("routes") if isinstance(raw.get("routes"), list) else []
    if not routes and map_id and projector is not None:
        routes = list(projector.map_routes.get(map_id) or [])

    board_cells = raw.get("board_cells") if isinstance(raw.get("board_cells"), list) else (
        board.get("cells") if isinstance(board.get("cells"), list) else []
    )
    mood = str(raw.get("exusiai_mood") or "idle").strip().lower()
    if mood not in EXUSIAI_CHIBI_SVGS:
        mood = "idle"

    empty = bool(raw.get("empty", False))
    if "empty" not in raw:
        empty = not (
            bool(map_id)
            or rnd is not None
            or bool(board_cells)
            or isinstance(raw.get("battle_prediction"), dict)
            or isinstance(raw.get("hand_advice"), dict)
        )

    base.update(
        {
            "empty": empty,
            "round": int(rnd) if isinstance(rnd, (int, float)) and not isinstance(rnd, bool) else None,
            "map_id": map_id,
            "map_locked": map_locked,
            "shop_expanded": shop_expanded,
            "play_mode": "coop" if raw.get("play_mode", match.get("play_mode")) == "coop" else "solo",
            "is_battle": raw.get("is_battle", ocr.get("is_battle")) is True,
            "board_mirrored": raw.get("board_mirrored", ocr.get("board_mirrored")) is True,
            "bench_shifted_right": raw.get("bench_shifted_right", ocr.get("bench_shifted_right")) is True,
            "routes": routes,
            "board_cells": board_cells,
            "battle_prediction": raw.get("battle_prediction") if isinstance(raw.get("battle_prediction"), dict) else None,
            "hand_advice": raw.get("hand_advice") if isinstance(raw.get("hand_advice"), dict) else None,
            "exusiai_mood": mood,
            "perception_mode": str(raw.get("perception_mode") or "ocr").strip() or "ocr",
            "packet_status": raw.get("packet_status") if isinstance(raw.get("packet_status"), dict) else None,
            "packet_trace": raw.get("packet_trace") if isinstance(raw.get("packet_trace"), dict) else None,
            "overlay_config": raw.get("overlay_config") if isinstance(raw.get("overlay_config"), dict) else None,
        }
    )
    return base


class LocalOverlayApiClient:
    """绕过系统代理（ProxyHandler({})）轮询 /api/overlay-state。"""

    def __init__(self, api_base: str, *, timeout: float = 1.2) -> None:
        self.api_base = str(api_base or "http://127.0.0.1:8765").rstrip("/")
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_overlay_state(self) -> tuple[bool, dict[str, Any], str]:
        url = f"{self.api_base}/api/overlay-state"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                if int(getattr(resp, "status", 200)) != 200:
                    return False, default_overlay_state(), f"HTTP {resp.status}"
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw.strip() else {}
                return True, data if isinstance(data, dict) else {}, ""
        except urllib.error.URLError as exc:
            return False, default_overlay_state(), str(exc.reason or exc)
        except Exception as exc:
            return False, default_overlay_state(), str(exc)


# ── 全局热键原生事件过滤器 ────────────────────────────────────────────────────
class _HotkeyNativeEventFilter(QAbstractNativeEventFilter):
    """监听 Win32 WM_HOTKEY，使 WS_EX_TRANSPARENT 穿透状态下热键依然可靠生效。"""

    def __init__(self, on_hotkey_fn: Any) -> None:
        super().__init__()
        self._on_hotkey_fn = on_hotkey_fn

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:  # noqa: N802
        try:
            etype = bytes(eventType) if isinstance(eventType, (bytes, bytearray, QByteArray)) else str(eventType).encode("ascii", "ignore")
            if b"windows_generic_MSG" not in etype and b"windows_dispatcher_MSG" not in etype:
                return False, 0
            addr = int(message)
            msg = wintypes.MSG.from_address(addr)
            if int(msg.message) == WM_HOTKEY:
                self._on_hotkey_fn(int(msg.wParam))
                return True, 0
        except Exception:
            pass
        return False, 0


# ── 主悬浮窗 Widget ───────────────────────────────────────────────────────────
class StrongholdOverlayWindow(QWidget):
    """PySide6 原生无边框透明点击穿透战术悬浮窗。"""

    if PYSIDE6_AVAILABLE and Signal is not None:
        _poll_result_ready = Signal(bool, object, str)

    def __init__(
        self,
        *,
        api_base: str = "http://127.0.0.1:8765",
        win32_backend: Win32WindowBackend | None = None,
        projector: OverlayProjector | None = None,
        assets_dir: Path | None = None,
        target_filter: str = "",
        offset_x: int = 0,
        offset_y: int = 0,
        poll_ms: int = 350,
        track_ms: int = 250,
        enable_timers: bool = True,
        status_path: Path | None = None,
        on_window_match_changed: Any = None,
    ) -> None:
        if not PYSIDE6_AVAILABLE:
            raise RuntimeError("当前环境缺少 PySide6，无法创建棋盘透明悬浮窗")
        super().__init__(None)

        self.api_base = str(api_base or "http://127.0.0.1:8765").rstrip("/")
        self.backend: Win32WindowBackend = win32_backend or SystemWin32Backend()
        self.projector: OverlayProjector = projector or OverlayProjector()
        self.assets_dir = Path(assets_dir) if assets_dir is not None else (_ROOT / "ui" / "assets")
        self.target_filter = str(target_filter or "")
        self.offset_x = int(offset_x)
        self.offset_y = int(offset_y)
        self._status_path: Path | None = Path(status_path) if status_path is not None else None
        self._on_window_match_changed = on_window_match_changed
        self._last_applied_overlay_config: dict[str, Any] | None = None

        self._api_client = LocalOverlayApiClient(self.api_base)
        self._state: dict[str, Any] = default_overlay_state()
        self._connection_ok: bool = False
        self._connection_error: str = ""
        self._poll_failures: int = 0
        self._next_poll_ts: float = 0.0
        self._poll_in_flight: bool = False
        self._poll_closed: bool = False
        self._poll_thread: threading.Thread | None = None
        if hasattr(self, "_poll_result_ready"):
            self._poll_result_ready.connect(self._on_poll_result)

        self._boss_key: tuple | None = None
        self._boss_hint = ""
        self._side_choice = "auto"
        self._next_side_sample = 0.0
        self._user_hidden: bool = False
        self._click_through: bool = True
        self._hotkeys_registered: dict[int, bool] = {}
        self._hotkey_warnings: list[str] = []
        self._native_filter: _HotkeyNativeEventFilter | None = None
        self._drag_origin_global: QPoint | None = None
        self._drag_start_offset: tuple[int, int] = (0, 0)

        self._last_match: TargetWindowMatch = TargetWindowMatch(
            outer_hwnd=0,
            render_hwnd=0,
            window_match_kind="not_found",
            title="",
            class_name="",
            visible=False,
            minimized=False,
            client_rect_px=None,
        )

        self.setObjectName("StrongholdOverlay")
        self.setWindowTitle("StrongholdOverlay // 卫戍协议战术叠加层")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.resize(1280, 720)

        self._build_unlock_toolbar()
        self.apply_click_through(True)

        self._poll_timer: QTimer | None = None
        self._track_timer: QTimer | None = None
        if enable_timers:
            self._poll_timer = QTimer(self)
            self._poll_timer.setInterval(max(100, int(poll_ms)))
            self._poll_timer.timeout.connect(self.poll_async)
            self._poll_timer.start()

            self._track_timer = QTimer(self)
            self._track_timer.setInterval(max(80, int(track_ms)))
            self._track_timer.timeout.connect(self.sync_to_target_window)
            self._track_timer.start()

    def _build_unlock_toolbar(self) -> None:
        self._toolbar = QWidget(self)
        self._toolbar.setObjectName("overlayUnlockToolbar")
        self._toolbar.setStyleSheet(
            "#overlayUnlockToolbar {"
            "  background-color: rgba(13, 14, 19, 228);"
            "  border: 1.5px solid #ffb84d;"
            "  border-radius: 8px;"
            "}"
            "QLabel { color: #f1f5f9; font-size: 12px; font-weight: 600; }"
            "QPushButton {"
            "  background-color: #1d202d; color: #f8fafc;"
            "  border: 1px solid #ff4d4f; border-radius: 4px;"
            "  padding: 3px 8px; font-size: 11px;"
            "}"
            "QPushButton:hover { background-color: #ff4d4f; color: #ffffff; }"
        )
        lay = QHBoxLayout(self._toolbar)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(6)
        self._lbl_toolbar = QLabel("拖动微调偏移 (0, 0)", self._toolbar)
        self._btn_side = QPushButton("方位自动", self._toolbar)
        self._btn_side.setToolTip("首领战方位只影响悬浮窗，本回合结束后自动重置")
        self._btn_side.clicked.connect(self._cycle_side)
        self._btn_side.hide()
        btn_reset = QPushButton("重置偏移", self._toolbar)
        btn_lock = QPushButton("锁定穿透 Ctrl+Shift+L", self._toolbar)
        btn_hide = QPushButton("隐藏 Ctrl+Shift+O", self._toolbar)
        btn_reset.clicked.connect(self.reset_offset)
        btn_lock.clicked.connect(lambda: self.apply_click_through(True))
        btn_hide.clicked.connect(self.toggle_visibility)
        lay.addWidget(self._lbl_toolbar)
        lay.addWidget(self._btn_side)
        lay.addWidget(btn_reset)
        lay.addWidget(btn_lock)
        lay.addWidget(btn_hide)
        self._toolbar.adjustSize()
        self._toolbar.move(14, 14)
        self._toolbar.setVisible(False)

    # ── 状态属性与公共控制接口 ────────────────────────────────────────────────
    @property
    def click_through(self) -> bool:
        return self._click_through

    @property
    def user_hidden(self) -> bool:
        return self._user_hidden

    @property
    def window_match_kind(self) -> str:
        return self._last_match.window_match_kind

    @property
    def hotkey_warnings(self) -> list[str]:
        return list(self._hotkey_warnings)

    @property
    def current_state(self) -> dict[str, Any]:
        return dict(self._state)

    def set_offset(self, offset_x: int, offset_y: int) -> None:
        self.offset_x = int(offset_x)
        self.offset_y = int(offset_y)
        self._lbl_toolbar.setText(f"拖动微调偏移 ({self.offset_x}, {self.offset_y})")
        self._toolbar.adjustSize()
        self.sync_to_target_window()

    def reset_offset(self) -> None:
        self.set_offset(0, 0)

    def _apply_remote_overlay_config(self, raw_cfg: Any) -> bool:
        if not isinstance(raw_cfg, dict):
            return False
        norm: dict[str, Any] = {}
        ox = _safe_int(raw_cfg.get("offset_x"))
        if ox is not None:
            norm["offset_x"] = max(-2000, min(2000, ox))
        oy = _safe_int(raw_cfg.get("offset_y"))
        if oy is not None:
            norm["offset_y"] = max(-2000, min(2000, oy))
        if isinstance(raw_cfg.get("click_through"), bool):
            norm["click_through"] = bool(raw_cfg["click_through"])
        if "target_filter" in raw_cfg:
            tf = raw_cfg.get("target_filter")
            if tf is None:
                norm["target_filter"] = ""
            elif isinstance(tf, str):
                norm["target_filter"] = tf.strip()[:120]
        if not norm or norm == self._last_applied_overlay_config:
            return False

        self._last_applied_overlay_config = dict(norm)
        need_resync = False
        if "offset_x" in norm and norm["offset_x"] != self.offset_x:
            self.offset_x = int(norm["offset_x"])
            need_resync = True
        if "offset_y" in norm and norm["offset_y"] != self.offset_y:
            self.offset_y = int(norm["offset_y"])
            need_resync = True
        if "target_filter" in norm and norm["target_filter"] != self.target_filter:
            self.target_filter = str(norm["target_filter"])
            need_resync = True
        self._lbl_toolbar.setText(f"拖动微调偏移 ({self.offset_x}, {self.offset_y})")
        self._toolbar.adjustSize()
        if "click_through" in norm and norm["click_through"] != self._click_through:
            self.apply_click_through(bool(norm["click_through"]))
        if need_resync:
            self.sync_to_target_window()
        return True

    def _emit_window_match_status(self, match: TargetWindowMatch) -> None:
        if self._on_window_match_changed is not None:
            try:
                self._on_window_match_changed(match.window_match_kind)
            except Exception:
                pass
        if self._status_path is not None:
            try:
                self._status_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "window_match_kind": match.window_match_kind,
                    "outer_hwnd": int(match.outer_hwnd),
                    "render_hwnd": int(match.render_hwnd),
                    "dpi": int(match.dpi),
                    "click_through": bool(self._click_through),
                    "offset_x": int(self.offset_x),
                    "offset_y": int(self.offset_y),
                    "target_filter": str(self.target_filter),
                }
                tmp = self._status_path.with_name(f"{self._status_path.stem}.tmp.json")
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self._status_path)
            except Exception:
                pass

    def _cycle_side(self) -> None:
        self._side_choice = {"auto": "right", "right": "left", "left": "auto"}[self._side_choice]
        self._btn_side.setText({"auto": "方位自动", "right": "我在右侧", "left": "我在左侧"}[self._side_choice])
        self._toolbar.adjustSize()
        self.update()

    def _sample_boss_view(self) -> str:
        # Packet-only advice has no OCR frame or protocol field for the player's side.
        # Inspect only the foreground game client. Keep no image or pixel data.
        match = self._last_match
        if not isinstance(self.backend, SystemWin32Backend) or not self.backend.is_foreground_game(match):
            return ""
        try:
            import numpy as np

            pixmap = self.screen().grabWindow(match.render_hwnd)
            if pixmap.isNull():
                return ""
            img = pixmap.toImage().convertToFormat(QImage.Format.Format_BGR888)
            w, h = img.width(), img.height()
            data = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())
            frame = data[:, :w * 3].reshape(h, w, 3)
            geo = self.projector.geometry
            geo.update_viewport_from_image(frame)
            goal = geo.overlay_right_goal(w, h)
            if goal or geo.board_mirrored(w, h):
                return goal or "right"
            return "shifted" if geo.bench_shifted_right(w, h) else ""
        except (AttributeError, RuntimeError, TypeError, ValueError, OSError):
            return ""

    def _refresh_boss_view(self) -> None:
        state = self._state
        key = None
        if self._connection_ok and state["round"] in (14, 15) and not state["empty"]:
            key = (state["round"], state["map_id"], self._last_match.render_hwnd, state["play_mode"])
        if key != self._boss_key:
            self._boss_key = key
            self._side_choice = "auto"
            self._btn_side.setText("方位自动")
            self._btn_side.setVisible(key is not None)
            self._toolbar.adjustSize()
            self._boss_hint = ""
            self._next_side_sample = 0.0
        if key is None:
            return
        if state["board_mirrored"]:
            self._boss_hint = "battle" if state["is_battle"] else "right"
        elif state["bench_shifted_right"]:
            self._boss_hint = "shifted"
        now = time.monotonic()
        if (state["perception_mode"] == "packet_fast" and state["play_mode"] == "coop"
                and self._boss_hint != "battle" and not state["board_mirrored"]
                and self._side_choice == "auto" and self.isVisible() and not self._user_hidden
                and now >= self._next_side_sample):
            self._next_side_sample = now + 0.6
            self._boss_hint = self._sample_boss_view() or self._boss_hint

    def _apply_view_layout(self, w: int, h: int) -> bool:
        state = self._state
        mirrored = self._boss_hint in ("right", "battle", "expanded")
        shifted = self._boss_hint == "shifted"
        if self._side_choice != "auto":
            mirrored = self._side_choice == "right"
            shifted = not mirrored
        battle = state["is_battle"] or (mirrored and self._boss_hint == "battle")
        self.projector.set_layout(w, h, mirrored=mirrored, shifted=shifted, battle=battle)
        return state["shop_expanded"] and not battle

    def set_overlay_state(self, raw_state: Any, *, connection_ok: bool = True, error: str = "") -> None:
        self._state = normalize_overlay_state(raw_state, projector=self.projector)
        self._connection_ok = bool(connection_ok)
        self._connection_error = str(error or "")
        self._apply_remote_overlay_config(self._state.get("overlay_config"))
        self._refresh_boss_view()
        self.update()

    def apply_click_through(self, enabled: bool) -> None:
        self._click_through = bool(enabled)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, self._click_through)
        self._toolbar.setVisible(not self._click_through)
        self._lbl_toolbar.setText(f"拖动微调偏移 ({self.offset_x}, {self.offset_y})")
        self._toolbar.adjustSize()
        try:
            hwnd = int(self.winId())
        except Exception:
            hwnd = 0
        if hwnd:
            self.backend.apply_click_through(hwnd, self._click_through)
        self.update()

    def toggle_click_through(self) -> bool:
        self.apply_click_through(not self._click_through)
        return self._click_through

    def toggle_visibility(self) -> bool:
        self._user_hidden = not self._user_hidden
        if self._user_hidden:
            self.hide()
        else:
            self.sync_to_target_window()
            if self._last_match.visible and not self._last_match.minimized:
                self.show()
                self.apply_click_through(self._click_through)
        return not self._user_hidden

    def handle_hotkey(self, hotkey_id: int) -> None:
        if int(hotkey_id) == HOTKEY_TOGGLE_VISIBLE:
            self.toggle_visibility()
        elif int(hotkey_id) == HOTKEY_TOGGLE_LOCK:
            self.toggle_click_through()

    def register_global_hotkeys(self) -> dict[int, bool]:
        """注册 Ctrl+Shift+O / Ctrl+Shift+L；被占用时记录告警并静默降级，绝不崩溃。"""
        self._hotkey_warnings.clear()
        try:
            hwnd = int(self.winId())
        except Exception:
            hwnd = 0
        if not hwnd:
            self._hotkey_warnings.append("无法获取悬浮窗句柄，全局热键已降级至控制台切换")
            self._hotkeys_registered = {HOTKEY_TOGGLE_VISIBLE: False, HOTKEY_TOGGLE_LOCK: False}
            return dict(self._hotkeys_registered)

        app = QApplication.instance()
        if app is not None and self._native_filter is None:
            self._native_filter = _HotkeyNativeEventFilter(self.handle_hotkey)
            try:
                app.installNativeEventFilter(self._native_filter)
            except Exception as exc:
                self._hotkey_warnings.append(f"安装原生热键事件过滤器失败：{exc}")

        ok_vis = self.backend.register_hotkey(hwnd, HOTKEY_TOGGLE_VISIBLE, MOD_CONTROL | MOD_SHIFT, VK_O)
        ok_lock = self.backend.register_hotkey(hwnd, HOTKEY_TOGGLE_LOCK, MOD_CONTROL | MOD_SHIFT, VK_L)
        if not ok_vis:
            msg = "全局热键 Ctrl+Shift+O 注册失败或被占用，已静默降级为控制台按钮切换"
            self._hotkey_warnings.append(msg)
            _LOGGER.warning(msg)
        if not ok_lock:
            msg = "全局热键 Ctrl+Shift+L 注册失败或被占用，已静默降级为控制台按钮切换"
            self._hotkey_warnings.append(msg)
            _LOGGER.warning(msg)
        self._hotkeys_registered = {HOTKEY_TOGGLE_VISIBLE: ok_vis, HOTKEY_TOGGLE_LOCK: ok_lock}
        return dict(self._hotkeys_registered)

    def unregister_global_hotkeys(self) -> None:
        try:
            hwnd = int(self.winId())
        except Exception:
            hwnd = 0
        if hwnd:
            for hk_id in (HOTKEY_TOGGLE_VISIBLE, HOTKEY_TOGGLE_LOCK):
                if self._hotkeys_registered.get(hk_id):
                    try:
                        self.backend.unregister_hotkey(hwnd, hk_id)
                    except Exception:
                        pass
        self._hotkeys_registered.clear()
        app = QApplication.instance()
        if app is not None and self._native_filter is not None:
            try:
                app.removeNativeEventFilter(self._native_filter)
            except Exception:
                pass
            self._native_filter = None

    # ── 窗口定位追踪与轮询 ────────────────────────────────────────────────────
    def sync_to_target_window(self) -> TargetWindowMatch:
        prev_kind = self._last_match.window_match_kind
        match = resolve_target_window(self.backend, target_filter=self.target_filter)
        self._last_match = match
        if match.window_match_kind != prev_kind:
            self._emit_window_match_status(match)
        if self._user_hidden or not match.visible or match.minimized or match.client_rect_px is None:
            if self.isVisible():
                self.hide()
            return match

        lx, ly, lw, lh = physical_rect_to_logical(
            match.client_rect_px,
            match.dpi,
            offset_x=self.offset_x,
            offset_y=self.offset_y,
        )
        cur = self.geometry()
        if (cur.x(), cur.y(), cur.width(), cur.height()) != (lx, ly, lw, lh):
            self.setGeometry(lx, ly, lw, lh)
        if not self.isVisible():
            self.show()
            self.apply_click_through(self._click_through)
        self.update()
        return match

    def _on_poll_result(self, ok: bool, payload: Any, err: str) -> None:
        self._poll_in_flight = False
        if self._poll_closed:
            return
        if ok:
            self._poll_failures = 0
            self._next_poll_ts = 0.0
            self.set_overlay_state(payload, connection_ok=True, error="")
            return
        self._poll_failures += 1
        backoff = min(2.0, 0.35 * (1.5 ** min(4, self._poll_failures)))
        self._next_poll_ts = time.monotonic() + backoff
        self._connection_ok = False
        self._connection_error = str(err or "")
        self.update()

    def _poll_worker(self) -> None:
        try:
            ok, payload, err = self._api_client.fetch_overlay_state()
        except Exception as exc:
            ok, payload, err = False, default_overlay_state(), str(exc)
        if self._poll_closed:
            self._poll_in_flight = False
            return
        try:
            self._poll_result_ready.emit(bool(ok), payload, str(err or ""))
        except RuntimeError:
            self._poll_in_flight = False

    def poll_async(self) -> bool:
        """在后台线程拉取 /api/overlay-state 并经 Qt Signal 回传主线程刷新 UI，绝不阻塞 GUI 事件循环。"""
        if self._poll_closed or self._poll_in_flight:
            return False
        now = time.monotonic()
        if now < self._next_poll_ts:
            return False
        self._poll_in_flight = True
        th = threading.Thread(target=self._poll_worker, name="overlay-poll", daemon=True)
        self._poll_thread = th
        th.start()
        return True

    def poll_once(self, *, blocking: bool | None = None) -> bool:
        if blocking is None:
            blocking = self._poll_timer is None
        if not blocking:
            return self.poll_async()
        now = time.monotonic()
        if now < self._next_poll_ts:
            return False
        ok, payload, err = self._api_client.fetch_overlay_state()
        self._on_poll_result(ok, payload, err)
        return bool(ok)

    # ── 解锁态拖拽微调与生命周期事件 ──────────────────────────────────────────
    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if not self._click_through and event is not None:
            self._drag_origin_global = event.globalPosition().toPoint()
            self._drag_start_offset = (self.offset_x, self.offset_y)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if not self._click_through and self._drag_origin_global is not None and event is not None:
            cur = event.globalPosition().toPoint()
            dx_logical = cur.x() - self._drag_origin_global.x()
            dy_logical = cur.y() - self._drag_origin_global.y()
            dpr = self._last_match.dpr if self._last_match.dpr > 0 else 1.0
            self.set_offset(
                self._drag_start_offset[0] + int(round(dx_logical * dpr)),
                self._drag_start_offset[1] + int(round(dy_logical * dpr)),
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if not self._click_through and self._drag_origin_global is not None:
            self._drag_origin_global = None
            if event is not None:
                event.accept()
            return
        super().mouseReleaseEvent(event)

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        self.apply_click_through(self._click_through)
        if not self._hotkeys_registered:
            self.register_global_hotkeys()

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self._poll_closed = True
        if self._poll_timer is not None:
            self._poll_timer.stop()
        if self._track_timer is not None:
            self._track_timer.stop()
        self.unregister_global_hotkeys()
        super().closeEvent(event)

    # ── QPainter 矢量图层绘制 ─────────────────────────────────────────────────
    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        w = max(1, self.width())
        h = max(1, self.height())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        try:
            self.render_overlay(painter, w, h)
        finally:
            painter.end()

    def render_overlay(self, painter: QPainter, w: int, h: int) -> None:
        state = self._state
        shop_expanded = self._apply_view_layout(w, h)
        vx, vy, vw, vh = self.projector.active_viewport(w, h)

        # 解锁态绘制高可见对齐虚线框
        if not self._click_through:
            unlock_pen = QPen(QColor(255, 184, 77, 220), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(unlock_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(1.0, 1.0, max(1.0, w - 2.0), max(1.0, h - 2.0)))

        # 1. 出怪路线层
        routes = state.get("routes") or []
        if isinstance(routes, list) and routes:
            self._draw_spawn_routes(painter, routes, w, h, shop_expanded=shop_expanded)

        # 2. 手操 AI 建议层（落格高光、贝塞尔箭头、朝向扇形锥、编号气泡）
        hand_advice = state.get("hand_advice")
        if isinstance(hand_advice, dict):
            self._draw_hand_advice(painter, hand_advice, w, h, shop_expanded=shop_expanded)

        # 3. 能天使 Q 版预测 HUD 卡片（左上安全留白区）
        self._draw_exusiai_hud(painter, state, vx, vy, vw, vh)

    def _draw_spawn_routes(
        self,
        painter: QPainter,
        routes: list[dict[str, Any]],
        w: int,
        h: int,
        *,
        shop_expanded: bool,
    ) -> None:
        for idx, route in enumerate(routes):
            if not isinstance(route, dict):
                continue
            pts = self.projector.project_route_polyline(
                route.get("cells") or [],
                w,
                h,
                shop_expanded=shop_expanded,
            )
            if len(pts) < 2:
                continue
            path = QPainterPath(QPointF(pts[0][0], pts[0][1]))
            for px, py in pts[1:]:
                path.lineTo(QPointF(px, py))

            # 外层发光晕边
            glow_pen = QPen(QColor(255, 77, 79, 80), 7.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(glow_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            # 内层虚线主轨迹
            line_color = QColor(255, 107, 107, 215) if idx == 0 else QColor(255, 168, 77, 210)
            line_pen = QPen(line_color, 2.5, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(line_pen)
            painter.drawPath(path)

            # 沿线绘制方向箭头
            for i in range(len(pts) - 1):
                x1, y1 = pts[i]
                x2, y2 = pts[i + 1]
                seg_len = math.hypot(x2 - x1, y2 - y1)
                if seg_len < 14.0:
                    continue
                mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                ang = math.atan2(y2 - y1, x2 - x1)
                self._draw_arrowhead(painter, mx, my, ang, size=7.5, color=line_color)

            # 起点红门 & 终点蓝门标记
            sx, sy = pts[0]
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            painter.setBrush(QColor(255, 77, 79, 200))
            painter.drawEllipse(QPointF(sx, sy), 6.0, 6.0)

            dx, dy = pts[-1]
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            painter.setBrush(QColor(56, 217, 169, 200))
            painter.drawEllipse(QPointF(dx, dy), 6.0, 6.0)

    def _draw_hand_advice(
        self,
        painter: QPainter,
        hand_advice: dict[str, Any],
        w: int,
        h: int,
        *,
        shop_expanded: bool,
    ) -> None:
        # 先绘推荐站位格金框
        recs = hand_advice.get("recommended_placements") or []
        if not isinstance(recs, list):
            recs = []
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            col_i = _safe_int(rec.get("col"))
            row_i = _safe_int(rec.get("row"))
            if col_i is None or row_i is None:
                continue
            try:
                quad = self.projector.project_board_cell_quad(col_i, row_i, w, h, shop_expanded=shop_expanded)
            except (TypeError, ValueError):
                continue
            poly = QPolygonF([QPointF(x, y) for x, y in quad])
            painter.setPen(QPen(QColor(255, 184, 77, 205), 2.0))
            painter.setBrush(QColor(255, 184, 77, 36))
            painter.drawPolygon(poly)

        # 再绘 Top-3 建议箭头、朝向锥与编号气泡
        advices = hand_advice.get("advices") or []
        if not isinstance(advices, list):
            advices = []
        for adv in advices[:3]:
            if not isinstance(adv, dict):
                continue
            rank = _safe_int(adv.get("rank"), 1) or 1
            kind = str(adv.get("kind") or "").strip().lower()
            arrow = adv.get("board_arrow") if isinstance(adv.get("board_arrow"), dict) else None
            primary_color = QColor(255, 184, 77, 240) if rank == 1 else QColor(56, 217, 169, 215)

            if arrow is not None:
                to_xy = _safe_cell_xy(arrow.get("to_cell"))
                p_from = self.projector.resolve_source_point(
                    str(arrow.get("from_kind") or ""),
                    arrow.get("from_slot"),
                    arrow.get("from_cell"),
                    w,
                    h,
                    shop_expanded=shop_expanded,
                )
                p_to = None
                if to_xy is not None:
                    try:
                        p_to = self.projector.project_board_point(
                            float(to_xy[0]) + 0.5,
                            float(to_xy[1]) + 0.5,
                            w,
                            h,
                            shop_expanded=shop_expanded,
                        )
                        quad = self.projector.project_board_cell_quad(
                            to_xy[0], to_xy[1], w, h, shop_expanded=shop_expanded
                        )
                        poly = QPolygonF([QPointF(x, y) for x, y in quad])
                        painter.setPen(QPen(primary_color, 3.0 if rank == 1 else 2.0))
                        painter.setBrush(QColor(255, 184, 77, 52) if rank == 1 else QColor(56, 217, 169, 34))
                        painter.drawPolygon(poly)

                        facing = str(arrow.get("facing") or "").strip().lower()
                        if facing in ("left", "right", "up", "down"):
                            self._draw_facing_cone(
                                painter,
                                to_xy[0],
                                to_xy[1],
                                facing,
                                w,
                                h,
                                shop_expanded=shop_expanded,
                                color=primary_color,
                            )
                    except (TypeError, ValueError):
                        p_to = None

                if p_from is not None and p_to is not None:
                    self._draw_bezier_arrow(painter, p_from, p_to, color=primary_color, width=3.2 if rank == 1 else 2.2)

            badge_pt = self.projector.resolve_action_badge_point(
                kind, arrow, w, h, shop_expanded=shop_expanded
            )
            if badge_pt is not None:
                short_map = {
                    "buy": "买",
                    "sell": "卖",
                    "upgrade": "升本",
                    "refresh": "刷新",
                    "freeze": "冻结",
                    "deploy": "部署",
                    "reposition": "移防",
                    "equip": "穿装",
                    "end": "就绪",
                }
                tag = f"#{rank} {short_map.get(kind, kind or '建议')}"
                self._draw_pill_badge(painter, badge_pt[0], badge_pt[1], tag, accent=primary_color)

    def _draw_facing_cone(
        self,
        painter: QPainter,
        col: int,
        row: int,
        facing: str,
        w: int,
        h: int,
        *,
        shop_expanded: bool,
        color: QColor,
    ) -> None:
        dc = -1 if facing == "left" else (1 if facing == "right" else 0)
        dr = -1 if facing == "up" else (1 if facing == "down" else 0)
        cx, cy = self.projector.project_board_point(col + 0.5, row + 0.5, w, h, shop_expanded=shop_expanded)
        ax, ay = self.projector.project_board_point(col + 0.5 + dc, row + 0.5 + dr, w, h, shop_expanded=shop_expanded)
        ang = math.atan2(ay - cy, ax - cx)
        radius = max(24.0, min(58.0, math.hypot(ax - cx, ay - cy) * 0.68))
        spread = math.radians(26.0)
        cone = QPolygonF(
            [
                QPointF(cx, cy),
                QPointF(cx + math.cos(ang - spread) * radius, cy + math.sin(ang - spread) * radius),
                QPointF(cx + math.cos(ang) * (radius * 1.12), cy + math.sin(ang) * (radius * 1.12)),
                QPointF(cx + math.cos(ang + spread) * radius, cy + math.sin(ang + spread) * radius),
            ]
        )
        fill = QColor(color.red(), color.green(), color.blue(), 75)
        edge = QColor(color.red(), color.green(), color.blue(), 220)
        painter.setPen(QPen(edge, 1.6))
        painter.setBrush(fill)
        painter.drawPolygon(cone)

    @staticmethod
    def _draw_arrowhead(
        painter: QPainter,
        x: float,
        y: float,
        angle: float,
        *,
        size: float = 9.0,
        color: QColor,
    ) -> None:
        p1 = QPointF(x + math.cos(angle) * size, y + math.sin(angle) * size)
        p2 = QPointF(x + math.cos(angle + 2.55) * size, y + math.sin(angle + 2.55) * size)
        p3 = QPointF(x + math.cos(angle - 2.55) * size, y + math.sin(angle - 2.55) * size)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([p1, p2, p3]))

    def _draw_bezier_arrow(
        self,
        painter: QPainter,
        p_from: tuple[float, float],
        p_to: tuple[float, float],
        *,
        color: QColor,
        width: float = 3.0,
    ) -> None:
        x1, y1 = p_from
        x2, y2 = p_to
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        lift = min(75.0, dist * 0.24)
        cx = mx - (dy / dist) * lift * 0.35
        cy = my - abs(dx / dist) * lift - 18.0

        path = QPainterPath(QPointF(x1, y1))
        path.quadTo(QPointF(cx, cy), QPointF(x2, y2))

        painter.setPen(QPen(QColor(13, 14, 19, 190), width + 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)

        ang = math.atan2(y2 - cy, x2 - cx)
        self._draw_arrowhead(painter, x2, y2, ang, size=10.5, color=color)

    @staticmethod
    def _draw_pill_badge(
        painter: QPainter,
        cx: float,
        cy: float,
        text: str,
        *,
        accent: QColor,
    ) -> None:
        font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        rect = QRectF(cx - tw * 0.5 - 8.0, cy - th * 0.5 - 3.0, tw + 16.0, th + 6.0)
        painter.setPen(QPen(accent, 1.5))
        painter.setBrush(QColor(13, 14, 19, 224))
        painter.drawRoundedRect(rect, 9.0, 9.0)
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_exusiai_hud(
        self,
        painter: QPainter,
        state: dict[str, Any],
        vx: int,
        vy: int,
        vw: int,
        vh: int,
    ) -> None:
        s = max(0.65, min(1.35, min(vw / 1280.0, vh / 720.0)))
        card_x = vx + 14.0 * s
        card_y = vy + (58.0 if self._click_through else 64.0) * s
        card_w = 258.0 * s
        card_h = 132.0 * s
        card_rect = QRectF(card_x, card_y, card_w, card_h)

        mood = str(state.get("exusiai_mood") or "idle").lower()
        pred = state.get("battle_prediction")
        advice = state.get("hand_advice")
        pkt_status = state.get("packet_status")
        pmode = str(state.get("perception_mode") or "ocr")

        border_color = QColor(255, 77, 79, 210)
        if mood == "victory":
            border_color = QColor(56, 217, 169, 220)
        elif mood == "battle":
            border_color = QColor(255, 184, 77, 220)

        painter.setPen(QPen(border_color, 1.6))
        painter.setBrush(QColor(13, 14, 19, 218))
        painter.drawRoundedRect(card_rect, 10.0 * s, 10.0 * s)

        # 左上能天使 Q 版头像（优先 PNG 透明底 Q 版图并按 mtime 缓存热更新，缺失时回退 SVG）
        avatar_size = 44.0 * s
        avatar_rect = QRectF(card_x + 10.0 * s, card_y + 10.0 * s, avatar_size, avatar_size)
        drawn_avatar = False
        img_path = resolve_exusiai_image_path(mood, self.assets_dir)
        if img_path is not None:
            cache = getattr(self, "_avatar_pixmap_cache", None)
            if cache is None:
                cache = {}
                self._avatar_pixmap_cache = cache
            try:
                ckey = (str(img_path), img_path.stat().st_mtime_ns)
            except OSError:
                ckey = None
            pm = cache.get(ckey) if ckey is not None else None
            if pm is None:
                raw_png = load_exusiai_image_bytes(mood, self.assets_dir)
                if raw_png:
                    cand_pm = QPixmap()
                    if cand_pm.loadFromData(QByteArray(raw_png), "PNG") and not cand_pm.isNull():
                        pm = cand_pm
                        if ckey is not None:
                            cache.clear() if len(cache) > 16 else None
                            cache[ckey] = pm
            if pm is not None and not pm.isNull():
                painter.save()
                clip_path = QPainterPath()
                clip_path.addEllipse(avatar_rect)
                painter.setPen(QPen(border_color, 1.4))
                painter.setBrush(QColor(22, 24, 34, 240))
                painter.drawEllipse(avatar_rect)
                painter.setClipPath(clip_path)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawPixmap(avatar_rect.toRect(), pm)
                painter.restore()
                drawn_avatar = True
        if not drawn_avatar:
            svg_bytes = load_exusiai_svg_bytes(mood, self.assets_dir)
            if QTSVG_AVAILABLE and QSvgRenderer is not None:
                renderer = QSvgRenderer(QByteArray(svg_bytes))
                if renderer.isValid():
                    renderer.render(painter, avatar_rect)
                else:
                    self._draw_avatar_fallback(painter, avatar_rect)
            else:
                self._draw_avatar_fallback(painter, avatar_rect)

        tx = avatar_rect.right() + 9.0 * s
        tw = card_rect.right() - tx - 8.0 * s

        # 标题行
        rnd = state.get("round")
        mode_tag = "抓包" if pmode == "packet_fast" else "OCR"
        rnd_tag = f"R{rnd}" if rnd is not None else "待机"
        title_font = QFont("Microsoft YaHei UI", max(8, int(round(9.5 * s))), QFont.Weight.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(255, 184, 77))
        painter.drawText(QRectF(tx, card_y + 9.0 * s, tw, 18.0 * s), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"EXUSIAI · {rnd_tag} · {mode_tag}")

        sub_font = QFont("Microsoft YaHei UI", max(7, int(round(8.2 * s))))
        painter.setFont(sub_font)

        if isinstance(pkt_status, dict) and pkt_status.get("fallback_recommended"):
            painter.setPen(QColor(255, 120, 117))
            painter.drawText(
                QRectF(tx, card_y + 28.0 * s, tw, 30.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                "抓包受限，建议切回 OCR 模式",
            )
        elif isinstance(pred, dict):
            win_prob = max(0.0, min(1.0, _safe_float(pred.get("win_prob"), 0.0) or 0.0))
            win_pct = int(round(win_prob * 100.0))
            hp_loss = _safe_float(pred.get("expected_hp_loss"), 0.0) or 0.0
            hp_after = _safe_float(pred.get("projected_hp_after"), 0.0) or 0.0
            clear_prob = _safe_float(pred.get("projected_clear_prob"), 0.0) or 0.0
            clear_pct = int(round(max(0.0, min(1.0, clear_prob)) * 100.0))
            power = _safe_float(pred.get("combat_power_score"), 0.0) or 0.0

            win_color = QColor(56, 217, 169) if win_prob >= 0.7 else (QColor(255, 184, 77) if win_prob >= 0.4 else QColor(255, 77, 79))
            painter.setPen(win_color)
            painter.drawText(
                QRectF(tx, card_y + 27.0 * s, tw, 18.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"胜率 {win_pct}%  扣血 -{hp_loss:.1f}  余 {hp_after:.0f}",
            )
            painter.setPen(QColor(203, 213, 225))
            painter.drawText(
                QRectF(tx, card_y + 45.0 * s, tw, 16.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"通关预测 {clear_pct}% · 战力 {power:.0f}",
            )
        else:
            status_txt = "等待抓包/AI 对局同步..." if self._connection_ok else "等待本地控制台连接..."
            painter.setPen(QColor(148, 163, 184))
            painter.drawText(
                QRectF(tx, card_y + 30.0 * s, tw, 22.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                status_txt,
            )

        # 威胁提示或 Top-1 建议区
        y_cursor = card_y + 66.0 * s
        threats = pred.get("key_threats") if isinstance(pred, dict) and isinstance(pred.get("key_threats"), list) else []
        if threats:
            first_msg = str((threats[0] or {}).get("message") or "").strip()
            if first_msg:
                painter.setPen(QColor(255, 120, 117))
                painter.drawText(
                    QRectF(card_x + 10.0 * s, y_cursor, card_w - 20.0 * s, 18.0 * s),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    f"! {first_msg[:26]}",
                )
                y_cursor += 19.0 * s

        advices = advice.get("advices") if isinstance(advice, dict) and isinstance(advice.get("advices"), list) else []
        if advices and isinstance(advices[0], dict):
            top1_title = str(advices[0].get("title") or "").strip()
            top1_reason = str(advices[0].get("reason") or "").strip()
            painter.setPen(QColor(255, 184, 77))
            painter.drawText(
                QRectF(card_x + 10.0 * s, y_cursor, card_w - 20.0 * s, 18.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"▶ #1 {top1_title[:24]}",
            )
            if top1_reason:
                painter.setPen(QColor(148, 163, 184))
                painter.drawText(
                    QRectF(card_x + 10.0 * s, y_cursor + 17.0 * s, card_w - 20.0 * s, 18.0 * s),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    top1_reason[:28],
                )
        else:
            painter.setPen(QColor(148, 163, 184))
            painter.drawText(
                QRectF(card_x + 10.0 * s, y_cursor + 4.0 * s, card_w - 20.0 * s, 18.0 * s),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "热键: Ctrl+Shift+O 显隐 | L 解锁",
            )

    @staticmethod
    def _draw_avatar_fallback(painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QPen(QColor(255, 184, 77), 2.0))
        painter.setBrush(QColor(255, 77, 79, 210))
        painter.drawEllipse(rect)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "EX")


# ── CLI 启动入口 ──────────────────────────────────────────────────────────────
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StrongholdMAA 棋盘透明战术悬浮窗")
    parser.add_argument("--api", default="http://127.0.0.1:8765", help="本地控制台 HTTP 基址（默认 http://127.0.0.1:8765）")
    parser.add_argument("--target-filter", default="", help="可选目标游戏窗口标题或类名过滤")
    parser.add_argument("--offset-x", type=int, default=0, help="水平微调偏移像素")
    parser.add_argument("--offset-y", type=int, default=0, help="垂直微调偏移像素")
    parser.add_argument("--poll-ms", type=int, default=350, help="轮询 /api/overlay-state 间隔（毫秒）")
    parser.add_argument("--track-ms", type=int, default=250, help="窗口对齐追踪间隔（毫秒）")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if not PYSIDE6_AVAILABLE:
        print("当前环境未安装 PySide6，透明悬浮窗不可用。", file=sys.stderr, flush=True)
        return 1

    app = QApplication.instance() or QApplication(sys.argv)
    win = StrongholdOverlayWindow(
        api_base=args.api,
        target_filter=args.target_filter,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
        poll_ms=args.poll_ms,
        track_ms=args.track_ms,
        status_path=_ROOT / "debug" / "overlay_runtime.json",
    )
    win.poll_async()
    win.sync_to_target_window()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
