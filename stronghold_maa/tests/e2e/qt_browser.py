"""基于 PySide6 QWebEngineView (offscreen) 的轻量无头浏览器交互驱动。"""

from __future__ import annotations

import json
import os
import time
from typing import Any

# 确保无头环境在导入 QtWebEngineWidgets 前生效
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")

from PySide6.QtCore import QEventLoop, QTimer, QUrl  # noqa: E402
from PySide6.QtWebEngineCore import QWebEnginePage  # noqa: E402
from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


class _CapturingPage(QWebEnginePage):
    """捕获前端 JavaScript console 报错，防止静默 DOM 空指针缺陷逃逸。"""

    def __init__(self, parent: Any = None):
        super().__init__(parent)
        self.console_errors: list[str] = []
        self.console_messages: list[str] = []

    def javaScriptConsoleMessage(self, level: Any, message: str, lineNumber: int, sourceId: str) -> None:
        entry = f"[L{lineNumber}] {message}"
        self.console_messages.append(entry)
        # QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel == 2
        if int(getattr(level, "value", level)) >= 2:
            self.console_errors.append(entry)


class QtBrowserDriver:
    """封装 QWebEngineView 加载、JS 求值、条件等待、DOM 点击与表单修改，并确保安全析构。"""

    def __init__(self, app: QApplication):
        self.app = app
        self.view = QWebEngineView()
        self.view.resize(1366, 900)
        self.page = _CapturingPage(self.view)
        self.view.setPage(self.page)
        self.view.show()
        self._closed = False

    @property
    def console_errors(self) -> list[str]:
        return list(self.page.console_errors)

    def pump_events(self, ms: int = 50) -> None:
        if self._closed:
            return
        loop = QEventLoop()
        QTimer.singleShot(max(1, int(ms)), loop.quit)
        loop.exec()

    def open(self, url: str, timeout_sec: float = 10.0) -> bool:
        """加载指定 URL 并等待 loadFinished 信号。"""
        loop = QEventLoop()
        loaded = [False]

        def _on_finish(ok: bool) -> None:
            loaded[0] = bool(ok)
            if loop.isRunning():
                loop.quit()

        self.view.loadFinished.connect(_on_finish)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(int(timeout_sec * 1000))
        self.view.load(QUrl(url))
        loop.exec()
        try:
            self.view.loadFinished.disconnect(_on_finish)
        except Exception:
            pass
        self.pump_events(120)
        return loaded[0]

    def eval_js(self, script: str, timeout_sec: float = 4.0) -> Any:
        """同步执行一段 JavaScript 表达式并返回其反序列化结果（规避 PySide6 数组 QVariant 空串问题）。"""
        if self._closed:
            raise RuntimeError("QtBrowserDriver 已关闭")
        loop = QEventLoop()
        holder: dict[str, Any] = {"done": False, "val": None}

        def _cb(val: Any) -> None:
            holder["done"] = True
            holder["val"] = val
            if loop.isRunning():
                loop.quit()

        wrapped = (
            "(() => { try { const __v = ("
            + script
            + "); return JSON.stringify({ok: true, v: __v === undefined ? null : __v}); } "
            "catch (e) { return JSON.stringify({ok: false, err: String(e)}); } })()"
        )
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(int(timeout_sec * 1000))
        self.page.runJavaScript(wrapped, _cb)
        loop.exec()
        if not holder["done"]:
            raise TimeoutError(f"JS 执行超时: {script[:120]}")
        raw = holder["val"]
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and "ok" in parsed:
                    if not parsed["ok"]:
                        raise RuntimeError(f"JS 求值异常: {parsed.get('err')}")
                    return parsed.get("v")
            except json.JSONDecodeError:
                return raw
        return raw

    def wait_for(self, js_predicate: str, timeout_sec: float = 8.0, poll_ms: int = 100) -> Any:
        """轮询等待 JS 谓词返回真值，超时抛出 TimeoutError。"""
        deadline = time.monotonic() + max(0.2, timeout_sec)
        last_val = None
        while time.monotonic() < deadline:
            last_val = self.eval_js(js_predicate)
            if last_val:
                return last_val
            self.pump_events(poll_ms)
        raise TimeoutError(f"等待 JS 条件超时 ({timeout_sec}s): {js_predicate} | last={last_val!r}")

    def click(self, selector: str) -> bool:
        """在页面中触发匹配选择器的元素点击事件。"""
        sel_json = json.dumps(selector, ensure_ascii=False)
        res = self.eval_js(
            f"(() => {{ const el = document.querySelector({sel_json}); "
            f"if (!el) return false; el.click(); return true; }})()"
        )
        self.pump_events(80)
        return bool(res)

    def set_value(self, selector: str, value: Any) -> bool:
        """设置表单控件值并派发 input + change 事件。"""
        sel_json = json.dumps(selector, ensure_ascii=False)
        val_json = json.dumps(value, ensure_ascii=False)
        res = self.eval_js(
            f"(() => {{ const el = document.querySelector({sel_json}); if (!el) return false; "
            f"if (el.type === 'checkbox') {{ el.checked = Boolean({val_json}); }} "
            f"else {{ el.value = String({val_json}); }} "
            f"el.dispatchEvent(new Event('input', {{bubbles:true}})); "
            f"el.dispatchEvent(new Event('change', {{bubbles:true}})); return true; }})()"
        )
        self.pump_events(80)
        return bool(res)

    def close(self) -> None:
        """严格按先页后视图顺序释放 WebEngine 对象，避免 Qt 退出崩溃。"""
        if self._closed:
            return
        self._closed = True
        import gc
        from PySide6.QtCore import QCoreApplication, QEvent

        try:
            self.view.stop()
        except Exception:
            pass
        try:
            self.view.setPage(None)
        except Exception:
            pass
        try:
            if self.page is not None:
                self.page.deleteLater()
        except Exception:
            pass
        try:
            if self.view is not None:
                self.view.deleteLater()
        except Exception:
            pass
        self.page = None  # type: ignore[assignment]
        self.view = None  # type: ignore[assignment]
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()
        self.app.processEvents()
