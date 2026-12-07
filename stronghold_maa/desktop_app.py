"""
===============================================================================
StrongholdMAA V7 独立 Windows 桌面应用外壳（desktop_app.py）
===============================================================================
基于 PySide6 (QMainWindow + QWebEngineView) 封装独立桌面窗口：
  - 零本地 PyTorch 依赖（纯 onnxruntime + 本地 HTTP/JSON 控制服务）
  - 兼容 pythonw.exe 无黑框直接启动
  - 支持 --host / --port / --headless / --no-auto-open 参数
  - 窗口关闭时确定性停止后台实机任务并立即释放 HTTP 服务端口
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

# 仅在离屏/无头自检模式才附加 --disable-gpu；正常 Windows 桌面窗口保留 GPU 合成，避免 QtWebEngine 原生弹窗/下拉框失效
_is_offscreen_or_headless = (
    os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
    or "--headless" in sys.argv
)
_default_chromium_flags = "--no-sandbox --disable-gpu" if _is_offscreen_or_headless else "--no-sandbox"
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", _default_chromium_flags)

_ROOT = Path(__file__).resolve().parent
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for _p in (str(_ROOT), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StrongholdMAA V7 独立桌面控制台")
    parser.add_argument("--host", default="127.0.0.1", help="本地内嵌服务监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="本地内嵌服务监听端口（0 表示自动分配空闲端口）")
    parser.add_argument("--headless", action="store_true", help="无头自检模式：启动并验证服务与组件后立即安全退出")
    parser.add_argument("--no-auto-open", action="store_true", help="不弹出外部系统浏览器（桌面窗口仍内嵌加载控制台）")
    return parser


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
    try:
        with urllib.request.urlopen(f"{base_url}/api/meta", timeout=15.0) as resp:
            if resp.status != 200:
                print(f"内嵌服务健康检查失败：/api/meta 返回状态码 {resp.status}", file=sys.stderr, flush=True)
                return 1
        with urllib.request.urlopen(f"{base_url}/", timeout=15.0) as resp_html:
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

    if args.port < 0 or args.port > 65535:
        print(f"参数错误：端口号必须在 0 到 65535 之间，当前传入为 {args.port}", file=sys.stderr, flush=True)
        return 2

    from web_ui import StrongholdWebController, create_server

    ctrl = StrongholdWebController(root_dir=_ROOT, reset_memory_on_init=not bool(args.headless))
    try:
        server = create_server(args.host, args.port, controller=ctrl)
    except OSError as exc:
        print(f"端口 {args.port} 已被占用或无法绑定监听地址 {args.host}：{exc}", file=sys.stderr, flush=True)
        return 1

    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    if args.headless:
        return _run_headless_check(server, args.host, actual_port, srv_thread)

    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication, QMainWindow
    except Exception as exc:
        print(f"无法启动桌面窗口，PySide6 初始化失败：{exc}", file=sys.stderr, flush=True)
        _shutdown_server_safely(server, srv_thread)
        return 1

    app = QApplication.instance() or QApplication(sys.argv)
    connect_host = _connect_host_for_bind(args.host)
    url = f"http://{connect_host}:{actual_port}/"

    class _StrongholdMainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self._cleaned_up = False
            self.setWindowTitle("PRTS // 卫戍协议 V7 实机战术控制台 · StrongholdMAA")
            self.resize(1380, 900)
            self.view = QWebEngineView(self)
            self.setCentralWidget(self.view)
            self.view.load(QUrl(url))

        def cleanup_and_stop(self) -> None:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            _shutdown_server_safely(server, srv_thread)
            try:
                if getattr(self, "view", None) is not None:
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

    try:
        rc = int(app.exec())
    finally:
        win.cleanup_and_stop()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
