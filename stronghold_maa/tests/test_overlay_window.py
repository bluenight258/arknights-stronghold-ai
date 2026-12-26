"""
Milestone M3 棋盘透明悬浮窗（overlay_window.py & desktop_app.py）单元测试。
在 QT_QPA_PLATFORM=offscreen 下运行，全部使用独立 Mock/临时资源，零外部依赖。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

MAA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MAA_ROOT.parent
RL_DATA_DIR = WORKSPACE_ROOT / "stronghold_rl_ai" / "data"
for _p in (str(MAA_ROOT), str(WORKSPACE_ROOT / "stronghold_rl_ai")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from agent.geometry import StrongholdGeometry  # noqa: E402
import desktop_app  # noqa: E402
import overlay_window  # noqa: E402
from overlay_window import (  # noqa: E402
    GWL_EXSTYLE,
    HOTKEY_TOGGLE_LOCK,
    HOTKEY_TOGGLE_VISIBLE,
    OverlayProjector,
    StrongholdOverlayWindow,
    SystemWin32Backend,
    WM_HOTKEY,
    WS_EX_LAYERED,
    WS_EX_TRANSPARENT,
    Win32WindowInfo,
    _HotkeyNativeEventFilter,
    default_overlay_state,
    physical_rect_to_logical,
    resolve_target_window,
)


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


class _MockWin32Backend:
    """可编程 Mock Win32 窗口后端，用于模拟 PC 客户端、模拟器子窗口、混合 DPI 与热键。"""

    def __init__(self) -> None:
        self.windows: list[Win32WindowInfo] = []
        self.children: dict[int, list[Win32WindowInfo]] = {}
        self.dpi_by_hwnd: dict[int, int] = {}
        self.ex_styles: dict[int, int] = {}
        self.register_hotkey_result: bool = True
        self.registered_hotkeys: list[tuple[int, int, int, int]] = []
        self.unregistered_hotkeys: list[tuple[int, int]] = []

    def enum_windows(self) -> list[Win32WindowInfo]:
        return list(self.windows)

    def enum_child_windows(self, parent_hwnd: int) -> list[Win32WindowInfo]:
        return list(self.children.get(parent_hwnd, []))

    def get_client_rect_screen(self, hwnd: int) -> tuple[int, int, int, int] | None:
        for w in self.windows:
            if w.hwnd == hwnd:
                return w.client_rect_px
        for chs in self.children.values():
            for ch in chs:
                if ch.hwnd == hwnd:
                    return ch.client_rect_px
        return None

    def is_window(self, hwnd: int) -> bool:
        return self.get_client_rect_screen(hwnd) is not None

    def is_window_visible(self, hwnd: int) -> bool:
        for w in self.windows:
            if w.hwnd == hwnd:
                return w.visible
        for chs in self.children.values():
            for ch in chs:
                if ch.hwnd == hwnd:
                    return ch.visible
        return False

    def is_iconic(self, hwnd: int) -> bool:
        for w in self.windows:
            if w.hwnd == hwnd:
                return w.iconic
        return False

    def get_dpi_for_window(self, hwnd: int) -> int:
        return int(self.dpi_by_hwnd.get(hwnd, 96))

    def apply_click_through(self, hwnd: int, enabled: bool) -> bool:
        cur = self.ex_styles.get(hwnd, 0)
        if enabled:
            self.ex_styles[hwnd] = cur | WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            self.ex_styles[hwnd] = (cur | WS_EX_LAYERED) & (0xFFFFFFFF ^ WS_EX_TRANSPARENT)
        return True

    def register_hotkey(self, hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
        self.registered_hotkeys.append((hwnd, hotkey_id, modifiers, vk))
        return bool(self.register_hotkey_result)

    def unregister_hotkey(self, hwnd: int, hotkey_id: int) -> bool:
        self.unregistered_hotkeys.append((hwnd, hotkey_id))
        return True


class TestOverlayWindow(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _get_app()

    def test_window_flags_and_win32_set_window_long_click_through(self) -> None:
        class _MockUser32:
            def __init__(self) -> None:
                self.styles: dict[int, int] = {}
                self.calls: list[tuple[int, int, int]] = []

            def GetWindowLongW(self, hwnd: int, idx: int) -> int:  # noqa: N802
                self.assert_idx = idx
                return self.styles.get(hwnd, 0)

            def SetWindowLongW(self, hwnd: int, idx: int, val: int) -> int:  # noqa: N802
                self.calls.append((hwnd, idx, val))
                prev = self.styles.get(hwnd, 0)
                self.styles[hwnd] = val
                return prev

        u32 = _MockUser32()
        sys_backend = SystemWin32Backend(user32=u32)
        win = StrongholdOverlayWindow(win32_backend=sys_backend, enable_timers=False)
        try:
            flags = win.windowFlags()
            self.assertTrue(bool(flags & Qt.WindowType.FramelessWindowHint))
            self.assertTrue(bool(flags & Qt.WindowType.WindowStaysOnTopHint))
            self.assertTrue(bool(flags & Qt.WindowType.Tool))
            self.assertTrue(win.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
            self.assertTrue(win.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
            self.assertTrue(win.click_through)

            hwnd = int(win.winId())
            self.assertGreater(hwnd, 0)
            self.assertTrue(u32.calls)
            last_hwnd, last_idx, last_style = u32.calls[-1]
            self.assertEqual(last_hwnd, hwnd)
            self.assertEqual(last_idx, GWL_EXSTYLE)
            self.assertEqual(last_style & (WS_EX_LAYERED | WS_EX_TRANSPARENT), WS_EX_LAYERED | WS_EX_TRANSPARENT)

            # 解锁穿透：清除 WS_EX_TRANSPARENT 并取消 WA_TransparentForMouseEvents
            win.apply_click_through(False)
            self.assertFalse(win.click_through)
            self.assertFalse(win.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
            unlocked_style = u32.styles[hwnd]
            self.assertEqual(unlocked_style & WS_EX_LAYERED, WS_EX_LAYERED)
            self.assertEqual(unlocked_style & WS_EX_TRANSPARENT, 0)
        finally:
            win.close()

    def test_target_resolution_pc_emulator_child_fallback_and_mixed_dpi(self) -> None:
        backend = _MockWin32Backend()
        # 1) 干扰窗口 + PC 官服窗口（150% DPI = 144）
        backend.windows = [
            Win32WindowInfo(10, "明日方舟 - Google Chrome", "Chrome_WidgetWin_1", 1280, 720, True, False, (0, 0, 1280, 720)),
            Win32WindowInfo(20, "明日方舟", "UnityWndClass", 1920, 1080, True, False, (300, 150, 1920, 1080)),
        ]
        backend.dpi_by_hwnd[20] = 144

        m_pc = resolve_target_window(backend)
        self.assertEqual(m_pc.window_match_kind, "pc_client")
        self.assertEqual(m_pc.render_hwnd, 20)
        self.assertEqual(physical_rect_to_logical(m_pc.client_rect_px, m_pc.dpi), (200, 100, 1280, 720))

        # 2) MuMu 12 模拟器：忽略顶部工具栏子窗口，精准匹配 nemuwin 渲染子窗口
        backend.windows = [
            Win32WindowInfo(30, "MuMu模拟器12", "Qt5156QWindowIcon", 1340, 800, True, False, (100, 100, 1340, 800)),
        ]
        backend.children[30] = [
            Win32WindowInfo(31, "toolbar", "Qt5156QWindowIcon", 1340, 48, True, False, (100, 100, 1340, 48)),
            Win32WindowInfo(32, "MuMuPlayer", "nemuwin", 1280, 720, True, False, (130, 148, 1280, 720)),
        ]
        backend.dpi_by_hwnd[32] = 96
        m_emu = resolve_target_window(backend)
        self.assertEqual(m_emu.window_match_kind, "emulator_child")
        self.assertEqual(m_emu.outer_hwnd, 30)
        self.assertEqual(m_emu.render_hwnd, 32)
        self.assertEqual(m_emu.client_rect_px, (130, 148, 1280, 720))

        # 3) 模拟器无匹配渲染子窗口 -> 回退外层窗口并上报 emulator_outer_fallback
        backend.children[30] = [
            Win32WindowInfo(31, "toolbar", "Qt5156QWindowIcon", 1340, 48, True, False, (100, 100, 1340, 48)),
        ]
        backend.dpi_by_hwnd[30] = 144
        m_fb = resolve_target_window(backend)
        self.assertEqual(m_fb.window_match_kind, "emulator_outer_fallback")
        self.assertEqual(m_fb.render_hwnd, 30)

        # 4) 混合 DPI（150%）+ 偏移同步到窗口几何；最小化时自动隐藏
        win = StrongholdOverlayWindow(win32_backend=backend, offset_x=15, offset_y=-30, enable_timers=False)
        try:
            backend.children[30] = [
                Win32WindowInfo(32, "TheRender", "RenderWindow", 1920, 1080, True, False, (285, 180, 1920, 1080)),
            ]
            backend.dpi_by_hwnd[32] = 144  # 150% DPI
            matched = win.sync_to_target_window()
            self.assertEqual(matched.window_match_kind, "emulator_child")
            self.assertTrue(win.isVisible())
            geo = win.geometry()
            self.assertEqual((geo.x(), geo.y(), geo.width(), geo.height()), (200, 100, 1280, 720))

            # 最小化后自动隐藏
            backend.windows[0] = Win32WindowInfo(30, "MuMu模拟器12", "Qt5156QWindowIcon", 1340, 800, True, True, None)
            win.sync_to_target_window()
            self.assertFalse(win.isVisible())
        finally:
            win.close()

    def test_stronghold_geometry_7x4_projection_accuracy_under_2px(self) -> None:
        proj = OverlayProjector(RL_DATA_DIR)
        ref_geo = StrongholdGeometry(RL_DATA_DIR, roi_config_path=None)

        for width, height in ((1280, 720), (2560, 1080), (1920, 1200)):
            vx, vy, vw, vh = ref_geo.resolve_viewport(width, height)
            for shop_expanded in (False, True):
                cam = ref_geo.expanded if shop_expanded else ref_geo.collapsed
                for row in range(4):
                    for col in range(7):
                        quad = proj.project_board_cell_quad(col, row, width, height, shop_expanded=shop_expanded)
                        self.assertEqual(len(quad), 4)
                        expected_corners = (
                            cam.project_px(col, row, vw, vh, offset_x=vx, offset_y=vy),
                            cam.project_px(col + 1, row, vw, vh, offset_x=vx, offset_y=vy),
                            cam.project_px(col + 1, row + 1, vw, vh, offset_x=vx, offset_y=vy),
                            cam.project_px(col, row + 1, vw, vh, offset_x=vx, offset_y=vy),
                        )
                        for (gx, gy), ep in zip(quad, expected_corners):
                            err = math.hypot(gx - ep.x, gy - ep.y)
                            self.assertLess(err, 2.0, f"投影误差超标 ({width}x{height}, exp={shop_expanded}, {col},{row}): {err}")

    def test_hotkey_registration_failure_degrades_silently_and_wm_hotkey_toggles(self) -> None:
        backend = _MockWin32Backend()
        backend.windows = [
            Win32WindowInfo(99, "明日方舟", "UnityWndClass", 1280, 720, True, False, (0, 0, 1280, 720)),
        ]
        backend.register_hotkey_result = False
        win = StrongholdOverlayWindow(win32_backend=backend, enable_timers=False)
        try:
            res = win.register_global_hotkeys()
            self.assertEqual(res, {HOTKEY_TOGGLE_VISIBLE: False, HOTKEY_TOGGLE_LOCK: False})
            self.assertGreaterEqual(len(win.hotkey_warnings), 2)

            # 模拟注册成功 + 原生 WM_HOTKEY 回调触发
            backend.register_hotkey_result = True
            res_ok = win.register_global_hotkeys()
            self.assertEqual(res_ok, {HOTKEY_TOGGLE_VISIBLE: True, HOTKEY_TOGGLE_LOCK: True})

            win.sync_to_target_window()
            self.assertTrue(win.isVisible())
            self.assertTrue(win.click_through)

            flt = _HotkeyNativeEventFilter(win.handle_hotkey)
            msg = wintypes.MSG()
            msg.message = WM_HOTKEY
            msg.wParam = HOTKEY_TOGGLE_LOCK
            handled, _ = flt.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg))
            self.assertTrue(handled)
            self.assertFalse(win.click_through)

            msg.wParam = HOTKEY_TOGGLE_VISIBLE
            handled2, _ = flt.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg))
            self.assertTrue(handled2)
            self.assertTrue(win.user_hidden)
            self.assertFalse(win.isVisible())
        finally:
            win.close()

    def test_right_boss_camera_flips_routes_and_scales_with_window(self) -> None:
        win = StrongholdOverlayWindow(win32_backend=_MockWin32Backend(), enable_timers=False)
        self.addCleanup(win.close)
        win.set_overlay_state({
            "match": {"map_id": "m05", "play_mode": "coop"},
            "ocr": {"round": 14, "board_mirrored": True, "is_battle": True, "shop_expanded": True},
        })
        for w, h in ((1248, 702), (1920, 1080), (960, 540)):
            self.assertFalse(win._apply_view_layout(w, h))
            for route in win.projector.map_routes["m05"]:
                path = win.projector.project_route_polyline(route["cells"], w, h, shop_expanded=False)
                self.assertLess(path[0][0], path[-1][0])
                self.assertAlmostEqual(path[-1][0] / w, 0.685, delta=0.008)
                self.assertAlmostEqual(path[-1][1] / h, 0.650, delta=0.008)
            # Direction and cell outline share the same projection as route lines.
            quad = win.projector.project_board_cell_quad(2, 1, w, h, shop_expanded=False)
            self.assertGreater(quad[0][0], quad[1][0])
        win.set_overlay_state({"round": 1, "map_id": "m05", "board_mirrored": True})
        win._apply_view_layout(960, 540)
        self.assertFalse(win.projector.geometry.board_mirrored(960, 540))

    def test_boss_prep_mirrors_board_but_shifts_equipment_in_slot_order(self) -> None:
        win = StrongholdOverlayWindow(win32_backend=_MockWin32Backend(), enable_timers=False)
        self.addCleanup(win.close)
        proj = win.projector

        def point(kind):
            return proj.resolve_source_point(kind, 0, (1, 2), 1280, 720, shop_expanded=True)

        normal = {key: point(key) for key in ("board", "equip", "shop", "bench")}
        win.set_overlay_state({"map_id": "m05", "round": 14, "board_mirrored": True,
                               "shop_expanded": True, "bench_shifted_right": True})
        self.assertTrue(win._apply_view_layout(1280, 720))
        self.assertGreater(point("board")[0], normal["board"][0])
        self.assertLess(point("equip")[0], normal["equip"][0])
        # Right-side boss preparation keeps the item tray in left-to-right order.
        for expanded, centers in ((True, (292, 371, 449, 528, 607)), (False, (255, 353, 450, 547, 642))):
            for slot, x in enumerate(centers):
                actual = proj.resolve_source_point("equip", slot, (1, 2), 1280, 720, shop_expanded=expanded)
                self.assertAlmostEqual(actual[0], x, delta=4)
        for key in ("shop", "bench"):
            self.assertEqual(point(key), normal[key])
        win.set_overlay_state({"round": 15, "map_id": "m05", "bench_shifted_right": True, "shop_expanded": True})
        win._apply_view_layout(1280, 720)
        self.assertFalse(proj.geometry.board_mirrored(1280, 720))
        self.assertTrue(proj.geometry.bench_shifted_right(1280, 720))
        self.assertGreater(point("board")[0], normal["board"][0])
        self.assertGreater(point("bench")[0], normal["bench"][0])

    def test_packet_boss_sample_requires_a_visible_foreground_game(self) -> None:
        from unittest.mock import Mock

        api = Mock()
        api.GetForegroundWindow.return_value = 45
        api.IsWindow.return_value = api.IsChild.return_value = True
        backend = SystemWin32Backend(user32=api)
        target = overlay_window.TargetWindowMatch(
            45, 46, "emulator_child", "雷电模拟器", "LDPlayer", True, False, (0, 0, 1248, 702)
        )
        with patch.object(backend, "_read_title_and_class", return_value=("文本编辑器", "Qt5156QWindowIcon")):
            self.assertFalse(backend.is_foreground_game(target))
        with patch.object(backend, "_read_title_and_class", return_value=(target.title, target.class_name)):
            self.assertTrue(backend.is_foreground_game(target))
            api.GetForegroundWindow.return_value = 123
            self.assertFalse(backend.is_foreground_game(target))
            api.GetForegroundWindow.return_value = 45
            api.IsChild.return_value = False
            self.assertFalse(backend.is_foreground_game(target))

    def test_packet_boss_side_sample_manual_override_and_reset(self) -> None:
        win = StrongholdOverlayWindow(win32_backend=_MockWin32Backend(), enable_timers=False)
        self.addCleanup(win.close)
        state = {"map_id": "m05", "play_mode": "coop", "round": 14, "perception_mode": "packet_fast"}
        with patch.object(win, "_sample_boss_view", return_value="battle") as sample:
            win.set_overlay_state(state)
            sample.assert_not_called()
            win.show()
            win.set_overlay_state(dict(state, play_mode="solo"))
            win.set_overlay_state(dict(state, round=12))
            sample.assert_not_called()
            win.set_overlay_state(state)
            win.set_overlay_state(state)
            sample.assert_called_once()
            win._apply_view_layout(1280, 720)
            self.assertTrue(win.projector.geometry.board_mirrored(1280, 720))
            win._cycle_side()
            win._cycle_side()
            win._apply_view_layout(1280, 720)
            self.assertFalse(win.projector.geometry.board_mirrored(1280, 720))
            win.set_overlay_state({"map_id": "m05", "round": 1})
            win._apply_view_layout(1280, 720)
            self.assertEqual(win._side_choice, "auto")
            self.assertFalse(win.projector.geometry.bench_shifted_right(1280, 720))

    def test_http_poll_cold_start_and_full_render_routes_arrows_hud(self) -> None:
        payload_box: dict[str, object] = {"data": default_overlay_state()}

        class _OverlayHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/overlay-state":
                    body = json.dumps(payload_box["data"], ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *_args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _OverlayHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = int(srv.server_address[1])

        backend = _MockWin32Backend()
        win = StrongholdOverlayWindow(
            api_base=f"http://127.0.0.1:{port}",
            win32_backend=backend,
            enable_timers=False,
        )
        try:
            # 1) 即使存在死代理环境变量，ProxyHandler({}) 也能直连本地冷启动接口
            with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"}):
                self.assertTrue(win.poll_once())
            self.assertTrue(win.current_state["empty"])

            img_empty = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
            img_empty.fill(0)
            p1 = QPainter(img_empty)
            win.render_overlay(p1, 1280, 720)
            p1.end()

            # 2) 切换为完整作战态载荷（含出怪路线、手操箭头+朝向锥、胜率预测与警戒能天使）
            payload_box["data"] = {
                "empty": False,
                "round": 11,
                "map_id": "m01",
                "map_locked": True,
                "shop_expanded": True,
                "perception_mode": "packet_fast",
                "exusiai_mood": "alert",
                "battle_prediction": {
                    "round_num": 11,
                    "win_prob": 0.62,
                    "expected_hp_loss": 3.5,
                    "projected_hp_after": 16.5,
                    "projected_clear_prob": 0.74,
                    "combat_power_score": 81.2,
                    "key_threats": [
                        {"code": "flying_uncovered", "severity": "high", "message": "第 11 波含飞行怪，建议补高台对空", "lane": "upper"}
                    ],
                },
                "hand_advice": {
                    "round_num": 11,
                    "engine_name": "AlphaArk",
                    "recommended_placements": [
                        {"name": "能天使", "col": 4, "row": 1, "facing": "left", "is_move": False}
                    ],
                    "advices": [
                        {
                            "rank": 1,
                            "kind": "deploy",
                            "title": "部署 能天使 -> (4,1) 朝左",
                            "confidence": 0.86,
                            "score_delta": 1.4,
                            "reason": "优先覆盖上路对空高台",
                            "board_arrow": {
                                "from_kind": "bench",
                                "from_slot": 8,
                                "to_cell": [4, 1],
                                "facing": "left",
                            },
                        },
                        {
                            "rank": 2,
                            "kind": "buy",
                            "title": "购买 #2 歌蕾蒂娅 (4金)",
                            "confidence": 0.68,
                            "score_delta": 0.7,
                            "reason": "补足阿戈尔连携",
                            "board_arrow": {
                                "from_kind": "shop",
                                "from_slot": 1,
                                "to_cell": [3, 2],
                                "facing": "right",
                            },
                        },
                    ],
                },
            }
            self.assertTrue(win.poll_once())
            self.assertFalse(win.current_state["empty"])
            self.assertTrue(win.current_state["routes"], "应从 garrison_maps.json 自动补全 m01 出怪路线")

            img_full = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
            img_full.fill(0)
            p2 = QPainter(img_full)
            win.render_overlay(p2, 1280, 720)
            p2.end()

            raw_bytes = bytes(img_full.constBits())
            self.assertGreater(sum(raw_bytes), 0, "完整悬浮窗应绘制出可见像素")
        finally:
            win.close()
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_desktop_app_headless_and_overlay_process_lifecycle(self) -> None:
        # 1) desktop_app --headless --overlay --no-auto-open 绝不启动悬浮窗且输出通过锚点
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(MAA_ROOT / "desktop_app.py"), "--headless", "--no-auto-open", "--overlay", "--port", "0"],
            cwd=str(MAA_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=25.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("StrongholdMAA 桌面端无头自检通过", proc.stdout)

        # 2) 无 PySide6 便携环境安全降级（不崩溃）
        mgr_no_qt = desktop_app.OverlayProcessManager(root_dir=MAA_ROOT)
        with patch.object(desktop_app, "is_overlay_available", return_value=False):
            self.assertFalse(mgr_no_qt.available)
            self.assertFalse(mgr_no_qt.start("http://127.0.0.1:8765"))

        # 3) headless 标志阻断启动
        self.assertFalse(mgr_no_qt.start("http://127.0.0.1:8765", headless=True))

        # 4) 进程启动与确定性 stop() 回收
        captured: dict[str, object] = {}

        class _FakeProc:
            def __init__(self, cmd: list[str], **_kw: object) -> None:
                captured["cmd"] = cmd
                self.terminated = False
                self.waited = False

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                self.waited = True
                return 0

            def kill(self) -> None:
                self.terminated = True

        mgr = desktop_app.OverlayProcessManager(root_dir=MAA_ROOT, popen_fn=_FakeProc)
        self.assertTrue(mgr.start("http://127.0.0.1:8765", offset_x=4, offset_y=-2))
        self.assertTrue(mgr.running)
        self.assertIn("--api", captured["cmd"])
        mgr.stop()
        self.assertFalse(mgr.running)

    def test_malformed_hand_advice_and_prediction_render_safely(self) -> None:
        backend = _MockWin32Backend()
        win = StrongholdOverlayWindow(win32_backend=backend, enable_timers=False)
        try:
            win.set_overlay_state(
                {
                    "empty": False,
                    "round": "bad",
                    "map_id": "m01",
                    "shop_expanded": True,
                    "routes": [{"cells": [["bad", 0], [1, "oops"], [2, 2]]}],
                    "battle_prediction": {
                        "win_prob": "NaN",
                        "expected_hp_loss": "invalid",
                        "projected_hp_after": None,
                        "projected_clear_prob": "bad",
                        "combat_power_score": "inf",
                        "key_threats": [None, {"message": "安全测试"}],
                    },
                    "hand_advice": {
                        "recommended_placements": [
                            {"name": "能天使", "col": "bad", "row": 1},
                            {"name": "陈", "col": 2, "row": "bad"},
                            "not-a-dict",
                            {"name": "银灰", "col": 3, "row": 1},
                        ],
                        "advices": [
                            {
                                "rank": "oops",
                                "kind": "deploy",
                                "board_arrow": {
                                    "from_kind": "bench",
                                    "from_slot": "bad",
                                    "to_cell": ["bad", 1],
                                    "facing": "left",
                                },
                            },
                            {
                                "rank": 2,
                                "kind": "reposition",
                                "board_arrow": {
                                    "from_kind": "board",
                                    "from_cell": ["x", "y"],
                                    "to_cell": [4, "nan"],
                                    "facing": "right",
                                },
                            },
                            {
                                "rank": 3,
                                "kind": "buy",
                                "board_arrow": {
                                    "from_kind": "shop",
                                    "from_slot": True,
                                    "to_cell": [1, 2],
                                },
                            },
                        ],
                    },
                }
            )
            img = QImage(1280, 720, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(0)
            p = QPainter(img)
            win.render_overlay(p, 1280, 720)
            p.end()
            self.assertGreater(sum(bytes(img.constBits())), 0)
        finally:
            win.close()

    def test_overlay_config_hot_sync_and_match_kind_reporting(self) -> None:
        import tempfile

        backend = _MockWin32Backend()
        backend.windows = [
            Win32WindowInfo(201, "明日方舟", "UnityWndClass", 1280, 720, True, False, (100, 100, 1280, 720)),
            Win32WindowInfo(202, "MuMu模拟器12", "Qt5156QWindowIcon", 1340, 800, True, False, (200, 200, 1340, 800)),
        ]
        backend.children[202] = [
            Win32WindowInfo(203, "MuMuPlayer", "nemuwin", 1280, 720, True, False, (220, 240, 1280, 720)),
        ]
        seen_kinds: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            status_fp = Path(td) / "overlay_runtime.json"
            win = StrongholdOverlayWindow(
                win32_backend=backend,
                enable_timers=False,
                status_path=status_fp,
                on_window_match_changed=seen_kinds.append,
            )
            try:
                m1 = win.sync_to_target_window()
                self.assertEqual(m1.window_match_kind, "pc_client")
                self.assertEqual(seen_kinds[-1], "pc_client")
                disk1 = json.loads(status_fp.read_text(encoding="utf-8"))
                self.assertEqual(disk1["window_match_kind"], "pc_client")

                # 通过 overlay_config 热同步 offset、click_through 与 target_filter
                win.set_overlay_state(
                    {
                        "empty": False,
                        "overlay_config": {
                            "offset_x": 12,
                            "offset_y": -8,
                            "click_through": False,
                            "target_filter": "MuMu",
                        },
                    }
                )
                self.assertEqual(win.offset_x, 12)
                self.assertEqual(win.offset_y, -8)
                self.assertFalse(win.click_through)
                self.assertEqual(win.target_filter, "MuMu")
                self.assertEqual(win.window_match_kind, "emulator_child")
                self.assertEqual(seen_kinds[-1], "emulator_child")
                geo = win.geometry()
                self.assertEqual((geo.x(), geo.y()), (232, 232))

                # 相同 overlay_config 再次下发时不得覆盖本地热键切换的 click_through 状态
                win.apply_click_through(True)
                win.set_overlay_state(
                    {
                        "empty": False,
                        "overlay_config": {
                            "offset_x": 12,
                            "offset_y": -8,
                            "click_through": False,
                            "target_filter": "MuMu",
                        },
                    }
                )
                self.assertTrue(win.click_through)
            finally:
                win.close()

    def test_no_ascii_tilde_in_owned_files(self) -> None:
        for fp in (
            MAA_ROOT / "overlay_window.py",
            MAA_ROOT / "desktop_app.py",
            MAA_ROOT / "tests" / "test_overlay_window.py",
        ):
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("\x7e", txt, f"{fp.name} 发现禁止的裸 ASCII 波浪号")


if __name__ == "__main__":
    unittest.main()
