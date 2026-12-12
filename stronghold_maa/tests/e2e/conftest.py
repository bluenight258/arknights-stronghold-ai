"""E2E 共享 pytest fixtures：隔离运行目录、动态端口 HTTP 服务、2.8.01 只读数据、无头 Qt 浏览器与只读基线。"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from .harness import (
    MAA_ROOT,
    READONLY_REFERENCE_DIRS,
    RL_DATA_DIR,
    WORKSPACE_ROOT,
    HttpApiClient,
    create_isolated_root,
    diff_tree_snapshots,
    ensure_maa_import_paths,
    snapshot_tree_hashes,
    unlink_junctions_in_root,
    wait_port_closed,
)


@pytest.fixture(scope="session")
def readonly_baseline() -> dict[str, dict[str, tuple[int, str]]]:
    """在测试会话开始时采集第三方参考目录与 2.8.01 数据目录哈希快照。"""
    snap: dict[str, dict[str, tuple[int, str]]] = {}
    for rel in READONLY_REFERENCE_DIRS:
        snap[rel] = snapshot_tree_hashes(WORKSPACE_ROOT / rel)
    snap["stronghold_rl_ai/data"] = snapshot_tree_hashes(RL_DATA_DIR)
    return snap


@pytest.fixture(scope="session", autouse=True)
def stronghold_debug_baseline() -> dict[str, tuple[int, str]]:
    """在会话起始即锁定仓库工作区 stronghold_maa/debug/ 基线（排除 MaaFramework 共用日志 maafw.log），供 E2E 隔离验证使用。"""
    return snapshot_tree_hashes(MAA_ROOT / "debug", ignore_names=("__pycache__", ".pytest_cache", "maafw.log"))


@pytest.fixture(scope="session")
def data_2801() -> dict[str, Any]:
    """只读加载 2.8.01 官方权威 JSON 数据。"""
    return {
        "operators": json.loads((RL_DATA_DIR / "operators.json").read_text(encoding="utf-8")),
        "operator_profiles": json.loads((RL_DATA_DIR / "operator_profiles.json").read_text(encoding="utf-8")),
        "strategies": json.loads((RL_DATA_DIR / "strategies.json").read_text(encoding="utf-8")),
        "garrison_maps": json.loads((RL_DATA_DIR / "garrison_maps.json").read_text(encoding="utf-8")),
        "covenants": json.loads((RL_DATA_DIR / "covenants.json").read_text(encoding="utf-8")),
        "covenant_effects": json.loads((RL_DATA_DIR / "covenant_effects.json").read_text(encoding="utf-8")),
        "equipment": json.loads((RL_DATA_DIR / "equipment.json").read_text(encoding="utf-8")),
    }


@pytest.fixture
def isolated_root(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """每个用例拥有独立的隔离根目录（含独立 debug/ 与 ui/），并在结束时安全卸载 Junction。"""
    # 禁止 Junction 的环境中，一份只读模型副本超过 1 GB。仅在本工作进程的
    # pytest 临时目录内复用这份副本，控制文件和日志仍按用例独立创建。
    base = tmp_path_factory.getbasetemp().resolve()
    cached = base / "readonly_models"
    root = create_isolated_root(tmp_path, models_mode="empty" if cached.is_dir() else "junction")
    models = root / "models"
    if cached.is_dir():
        if not cached.resolve().is_relative_to(base) or not models.resolve().is_relative_to(base):
            raise ValueError("测试模型目录超出 pytest 临时目录")
        models.rmdir()
        cached.rename(models)
    try:
        yield root
    finally:
        unlink_junctions_in_root(root)
        if models.is_dir() and models.resolve().is_relative_to(base) and not cached.exists():
            models.rename(cached)


@pytest.fixture
def make_isolated_root(tmp_path: Path) -> Iterator[Callable[..., Path]]:
    """按需构造自定义 models_mode 的隔离根目录工厂，并在用例结束时安全卸载全部 Junction。"""
    counter = {"n": 0}
    created_roots: list[Path] = []

    def _factory(**kwargs: Any) -> Path:
        counter["n"] += 1
        sub = tmp_path / f"case_{counter['n']}"
        sub.mkdir(parents=True, exist_ok=True)
        root = create_isolated_root(sub, **kwargs)
        created_roots.append(root)
        return root

    try:
        yield _factory
    finally:
        for root in reversed(created_roots):
            unlink_junctions_in_root(root)


@pytest.fixture
def live_server_factory() -> Iterator[Callable[..., dict[str, Any]]]:
    """启动绑定 127.0.0.1:0 的真实 web_ui 服务，并在用例结束时确定性关闭释放端口。"""
    ensure_maa_import_paths()
    from web_ui import StrongholdWebController, create_server

    started: list[tuple[Any, Any, threading.Thread, HttpApiClient, int]] = []

    def _start(root_dir: Path) -> dict[str, Any]:
        wctrl = StrongholdWebController(root_dir=root_dir)
        srv = create_server("127.0.0.1", 0, controller=wctrl)
        srv.daemon_threads = True
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base_url = f"http://127.0.0.1:{port}"
        client = HttpApiClient(base_url)
        started.append((srv, wctrl, th, client, port))
        return {
            "server": srv,
            "controller": wctrl,
            "base_url": base_url,
            "port": port,
            "client": client,
            "root_dir": root_dir,
        }

    yield _start

    def _run_bounded(fn: Callable[[], Any], timeout: float = 2.5) -> None:
        t = threading.Thread(target=fn, daemon=True)
        t.start()
        t.join(timeout=timeout)

    for srv, wctrl, th, client, port in reversed(started):
        try:
            client.close()
        except Exception:
            pass
        try:
            _run_bounded(wctrl.stop_task, timeout=2.5)
        except Exception:
            pass
        try:
            _run_bounded(srv.shutdown, timeout=2.5)
            srv.server_close()
        except Exception:
            pass
        try:
            th.join(timeout=3.0)
        except Exception:
            pass
        wait_port_closed(port, timeout_sec=3.0)


@pytest.fixture
def live_server(isolated_root: Path, live_server_factory: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """默认基于 isolated_root 启动一个本地 HTTP 控制台服务。"""
    return live_server_factory(isolated_root)


@pytest.fixture(scope="session")
def qt_app() -> Iterator[Any]:
    """会话级单一 QApplication 实例（offscreen 模式）。"""
    import gc

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    created = False
    if app is None:
        app = QApplication([])
        created = True
    yield app
    if created:
        try:
            app.closeAllWindows()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.processEvents()
            app.quit()
        except Exception:
            pass
        del app
        gc.collect()


@pytest.fixture
def qt_browser(qt_app: Any) -> Iterator[Any]:
    """每个用例提供独立的 QWebEngineView 无头浏览器驱动并在结束时安全销毁。"""
    from .qt_browser import QtBrowserDriver

    drv = QtBrowserDriver(qt_app)
    try:
        yield drv
    finally:
        drv.close()


def assert_readonly_dirs_intact(baseline: dict[str, dict[str, tuple[int, str]]]) -> None:
    """辅助校验：确保只读目录零新增/零删除/零篡改。"""
    for rel, before in baseline.items():
        after = snapshot_tree_hashes(WORKSPACE_ROOT / rel)
        diff = diff_tree_snapshots(before, after)
        assert diff == {"added": [], "removed": [], "modified": []}, f"只读目录 {rel} 被篡改: {diff}"
