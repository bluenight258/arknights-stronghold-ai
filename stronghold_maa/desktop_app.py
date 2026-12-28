"""
===============================================================================
StrongholdMAA 独立 Windows 桌面应用外壳（desktop_app.py）
===============================================================================
基于 PySide6 (QMainWindow + QWebEngineView) 封装独立桌面窗口：
  - 零本地 PyTorch 依赖（纯 onnxruntime + 本地 HTTP/JSON 控制服务）
  - 兼容 pythonw.exe 无黑框直接启动
  - 支持 --host / --port / --headless / --no-auto-open 参数
  - 窗口关闭时确定性停止后台实机任务并立即释放 HTTP 服务端口
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
from ctypes import wintypes
import errno
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
_DEFAULT_PORT = 8765
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for _p in (str(_ROOT), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StrongholdMAA 独立桌面控制台")
    parser.add_argument("--host", default="127.0.0.1", help="本地内嵌服务监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, help=f"指定监听端口，0 自动分配。省略时优先使用 {_DEFAULT_PORT}，占用时自动换端口")
    parser.add_argument("--headless", action="store_true", help="无头自检模式：启动并验证服务与组件后立即安全退出")
    parser.add_argument("--no-auto-open", action="store_true", help="不弹出外部系统浏览器（桌面窗口仍内嵌加载控制台）")
    graphics = parser.add_mutually_exclusive_group()
    graphics.add_argument("--software-gpu", action="store_true", help="使用兼容渲染，避免黑块或残影")
    graphics.add_argument("--hardware-gpu", action="store_true", help="允许桌面端使用硬件加速")
    parser.add_argument("--overlay", action="store_true", help="随桌面控制台一并启动棋盘透明悬浮窗（无头模式忽略）")
    return parser


def is_overlay_available() -> bool:
    """安全探测当前环境是否支持棋盘透明悬浮窗（无 PySide6 时返回 False，绝不崩溃）。"""
    try:
        import overlay_window
        return bool(overlay_window.overlay_available())
    except Exception:
        return False


def _configure_rendering(args, env, *, windows: bool) -> bool:
    """Configure both the Chromium compositor and the Qt Quick scene before Qt loads."""
    _is_offscreen_or_headless = args.headless or env.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
    choice = env.get("STRONGHOLD_SOFTWARE_GPU", "").strip().lower()
    default_software = windows if not choice else choice in ("1", "true", "yes", "on")
    software = _is_offscreen_or_headless or args.software_gpu or (default_software and not args.hardware_gpu)
    # Qt Quick can still composite the web view on the GPU when Chromium alone
    # uses software rendering. Set both switches together, before QApplication.
    flags = env.get("QTWEBENGINE_CHROMIUM_FLAGS", "").strip()
    if software:
        env["QT_QUICK_BACKEND"] = "software"
        if "--disable-gpu" not in flags.split():
            flags = (flags + " --disable-gpu").strip()
        env["QTWEBENGINE_CHROMIUM_FLAGS"] = flags
    else:
        if args.hardware_gpu and env.get("QT_QUICK_BACKEND", "").lower() == "software":
            env.pop("QT_QUICK_BACKEND")
        if args.hardware_gpu and "--disable-gpu" in flags.split():
            import re
            flags = re.sub(r"(?<!\S)--disable-gpu(?!\S)", "", flags).strip()
        env["QTWEBENGINE_CHROMIUM_FLAGS"] = flags or (
            "--disable-gpu-rasterization --disable-gpu-memory-buffer-video-frames"
            " --disable-features=BackForwardCache --renderer-process-limit=1"
        )
    return software


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    class _BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class OverlayProcessManager:
    """受控管理独立透明悬浮窗子进程，支持 Windows JobObject 与确定性退场回收。"""

    def __init__(self, root_dir: Path | None = None, *, popen_fn: Any = None) -> None:
        self._root = Path(root_dir) if root_dir is not None else _ROOT
        self._popen = popen_fn or subprocess.Popen
        self._lock = threading.Lock()
        self._proc: Any = None
        self._job_handle: int = 0
        self._last_error: str = ""

    @property
    def available(self) -> bool:
        return is_overlay_available()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def last_error(self) -> str:
        return self._last_error

    def _attach_kill_on_close_job(self, proc: Any) -> None:
        if sys.platform != "win32":
            return
        handle = getattr(proc, "_handle", None)
        if not handle:
            return
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = int(k32.CreateJobObjectW(None, None) or 0)
            if not job:
                return
            info = _JobObjectExtendedLimitInformation()
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000, JobObjectExtendedLimitInformation = 9
            info.BasicLimitInformation.LimitFlags = 0x2000
            ok = bool(k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)))
            if ok and bool(k32.AssignProcessToJobObject(job, int(handle))):
                self._job_handle = job
            else:
                k32.CloseHandle(job)
        except Exception:
            pass

    def _close_job_handle(self) -> None:
        job = self._job_handle
        self._job_handle = 0
        if job and sys.platform == "win32":
            try:
                ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)
            except Exception:
                pass

    def start(
        self,
        api_url: str,
        *,
        offset_x: int = 0,
        offset_y: int = 0,
        target_filter: str = "",
        headless: bool = False,
    ) -> bool:
        if headless or not self.available:
            self._last_error = "无头模式或缺少 PySide6，已跳过启动悬浮窗"
            return False
        script = self._root / "overlay_window.py"
        if not script.is_file():
            self._last_error = f"缺少悬浮窗脚本：{script}"
            return False
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            cmd = [
                sys.executable,
                "-X",
                "utf8",
                str(script),
                "--api",
                str(api_url).rstrip("/"),
                "--offset-x",
                str(int(offset_x)),
                "--offset-y",
                str(int(offset_y)),
            ]
            if target_filter:
                cmd.extend(["--target-filter", str(target_filter)])
            kwargs: dict[str, Any] = {
                "cwd": str(self._root),
                "stdin": subprocess.DEVNULL,
            }
            if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = int(subprocess.CREATE_NO_WINDOW)
            try:
                proc = self._popen(cmd, **kwargs)
            except Exception as exc:
                self._last_error = f"启动悬浮窗失败：{exc}"
                return False
            self._proc = proc
            self._last_error = ""
            self._attach_kill_on_close_job(proc)
            return True

    def stop(self, timeout: float = 2.5) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=timeout)
                    except Exception:
                        proc.kill()
                        try:
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
            except Exception:
                pass
        self._close_job_handle()


def _shutdown_server_safely(server: Any, srv_thread: threading.Thread | None = None) -> None:
    """确定性停止后台任务并释放 HTTP 监听端口，防止端口残留与僵尸进程。"""
    ctrl = getattr(server, "controller", None)
    if ctrl is not None:
        try:
            ctrl.stop_task()
        except Exception:
            pass
    try:
        server.shutdown()
    except Exception:
        pass
    try:
        server.server_close()
    except Exception:
        pass
    if srv_thread is not None and srv_thread.is_alive():
        try:
            srv_thread.join(timeout=2.5)
        except Exception:
            pass


def _connect_host_for_bind(bind_host: str) -> str:
    """将通配绑定地址（0.0.0.0 / :: / 空串）映射为本机可访问的回环地址，防止 Windows [WinError 10049]。"""
    h = str(bind_host or "").strip()
    if h in ("", "0.0.0.0", "*"):
        return "127.0.0.1"
    if h in ("::", "[::]"):
        return "[::1]"
    if ":" in h and not h.startswith("["):
        return f"[{h}]"
    return h


def _run_headless_check(server: Any, host: str, actual_port: int, srv_thread: threading.Thread) -> int:
    """执行无头自检：验证 PySide6 WebEngine 可导入、首页及 /api/meta 可达后立即停服退出。"""
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: F401
        from PySide6.QtWidgets import QMainWindow  # noqa: F401
    except Exception as exc:
        print(f"桌面图形组件 PySide6 / QtWebEngine 加载失败：{exc}", file=sys.stderr, flush=True)
        _shutdown_server_safely(server, srv_thread)
        return 1

    connect_host = _connect_host_for_bind(host)
    base_url = f"http://{connect_host}:{actual_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url}/api/meta", timeout=15.0) as resp:
            if resp.status != 200:
                print(f"内嵌服务健康检查失败：/api/meta 返回状态码 {resp.status}", file=sys.stderr, flush=True)
                return 1
        with opener.open(f"{base_url}/", timeout=15.0) as resp_html:
            if resp_html.status != 200:
                print(f"内嵌服务健康检查失败：/ 返回状态码 {resp_html.status}", file=sys.stderr, flush=True)
                return 1
    except Exception as exc:
        print(f"内嵌服务健康检查异常：{exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        _shutdown_server_safely(server, srv_thread)

    print(f"StrongholdMAA 桌面端无头自检通过：{base_url}/", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.port is not None and not 0 <= args.port <= 65535:
        print(f"参数错误：端口号必须在 0 到 65535 之间，当前传入为 {args.port}", file=sys.stderr, flush=True)
        return 2

    software = _configure_rendering(args, os.environ, windows=os.name == "nt")
    from web_ui import StrongholdWebController, create_server

    # 重开窗口或端口被占用时保留用户纠正，重置只由启动任务时的勾选项触发。
    ctrl = StrongholdWebController(root_dir=_ROOT)
    port = _DEFAULT_PORT if args.port is None else args.port
    try:
        try:
            server = create_server(args.host, port, controller=ctrl)
        except OSError as exc:
            # 显式指定端口时不改变调用约定。默认端口冲突时由系统直接分配，避免探测后被抢占。
            if args.port is not None or exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            server = create_server(args.host, 0, controller=ctrl)
            ctrl.append_log("system", f"默认端口 {port} 不可用，桌面端已改用端口 {server.server_address[1]}。")
    except OSError as exc:
        message = f"端口 {port} 已被占用或无法绑定监听地址 {args.host}：{exc}"
        ctrl.append_log("error", message)
        print(message, file=sys.stderr, flush=True)
        return 1

    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    if args.headless:
        return _run_headless_check(server, args.host, actual_port, srv_thread)

    try:
        from PySide6.QtCore import QEvent, QUrl
        from PySide6.QtWebEngineCore import QWebEnginePage
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication, QMainWindow
    except Exception as exc:
        print(f"无法启动桌面窗口，PySide6 初始化失败：{exc}", file=sys.stderr, flush=True)
        _shutdown_server_safely(server, srv_thread)
        return 1

    app = QApplication.instance() or QApplication(sys.argv)
    connect_host = _connect_host_for_bind(args.host)
    url = f"http://{connect_host}:{actual_port}/"
    overlay_mgr = OverlayProcessManager(root_dir=_ROOT)
    atexit.register(overlay_mgr.stop)

    class _StrongholdMainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self._cleaned_up = False
            self._page_frozen = False
            self.overlay_manager = overlay_mgr
            self.setWindowTitle("卫戍协议 · 作战台 | StrongholdMAA" + (" · 兼容渲染" if software else ""))
            self.resize(1380, 900)
            self.view = QWebEngineView(self)
            self.setCentralWidget(self.view)
            self.view.load(QUrl(url))

        def start_overlay(self, *, offset_x: int = 0, offset_y: int = 0, target_filter: str = "") -> bool:
            return self.overlay_manager.start(
                url,
                offset_x=offset_x,
                offset_y=offset_y,
                target_filter=target_filter,
                headless=bool(args.headless),
            )

        def stop_overlay(self) -> None:
            self.overlay_manager.stop()

        def toggle_overlay(self) -> bool:
            if self.overlay_manager.running:
                self.stop_overlay()
                return False
            return self.start_overlay()

        def _set_page_frozen(self, frozen: bool) -> None:
            """最小化/隐藏时冻结 QtWebEngine 渲染生命周期（不影响后台 HTTP 服务与 run_live 托管）。"""
            if self._cleaned_up or frozen == self._page_frozen:
                return
            view = getattr(self, "view", None)
            if view is None:
                return
            self._page_frozen = frozen
            try:
                page = view.page()
                if frozen:
                    # Chromium 要求页面不可见后才能进入 Frozen 状态
                    view.setVisible(False)
                    if page is not None and hasattr(page, "setLifecycleState"):
                        page.setLifecycleState(QWebEnginePage.LifecycleState.Frozen)
                else:
                    if page is not None and hasattr(page, "setLifecycleState"):
                        page.setLifecycleState(QWebEnginePage.LifecycleState.Active)
                    view.setVisible(True)
            except Exception:
                try:
                    view.setVisible(not frozen)
                except Exception:
                    pass

        def changeEvent(self, event: Any) -> None:
            try:
                if event is not None and event.type() == QEvent.Type.WindowStateChange:
                    self._set_page_frozen(bool(self.isMinimized()))
            except Exception:
                pass
            super().changeEvent(event)

        def hideEvent(self, event: Any) -> None:
            self._set_page_frozen(True)
            super().hideEvent(event)

        def showEvent(self, event: Any) -> None:
            super().showEvent(event)
            if not self.isMinimized():
                self._set_page_frozen(False)

        def cleanup_and_stop(self) -> None:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            self.overlay_manager.stop()
            _shutdown_server_safely(server, srv_thread)
            try:
                if getattr(self, "view", None) is not None:
                    page = self.view.page()
                    if self._page_frozen and page is not None and hasattr(page, "setLifecycleState"):
                        try:
                            page.setLifecycleState(QWebEnginePage.LifecycleState.Active)
                        except Exception:
                            pass
                    self.view.stop()
                    self.view.setPage(None)
                    self.view.deleteLater()
            except Exception:
                pass

        def closeEvent(self, event: Any) -> None:
            self.cleanup_and_stop()
            super().closeEvent(event)

    win = _StrongholdMainWindow()
    win.show()
    if getattr(args, "overlay", False):
        win.start_overlay()

    try:
        rc = int(app.exec())
    finally:
        win.cleanup_and_stop()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
