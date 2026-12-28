"""Tier 1 E2E 功能覆盖测试套件（F1–F10 每项 5 例，共 50 例，严格不透明盒契约校验）。"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from .conftest import assert_readonly_dirs_intact
from .frame_factory import (
    SceneSpec,
    build_scene_frame_and_boxes,
    make_multiframe_ocr_fn,
    make_roi_ocr_fn,
)
from .harness import (
    MAA_ROOT,
    RL_DATA_DIR,
    WORKSPACE_ROOT,
    FakeScreenDevice,
    ensure_maa_import_paths,
    find_free_port,
    is_port_listening,
    preserve_stronghold_debug_dir,
    run_cli_subprocess,
    run_pytest_subprocess,
    wait_port_closed,
    write_png_file,
)


def _require_desktop_app(root: Path) -> Path:
    path = root / "desktop_app.py"
    if not path.is_file():
        pytest.fail("契约缺失：stronghold_maa/desktop_app.py 尚未合入（M4）")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# F1: 独立 Windows 桌面应用套壳 (T1-F1-01 .. T1-F1-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f1_01_desktop_headless_startup_no_torch(isolated_root: Path, tmp_path: Path) -> None:
    """T1-F1-01: 无 PyTorch 环境下运行 desktop_app.py --headless --port 0 退出码为 0。"""
    app_py = _require_desktop_app(isolated_root)
    res = run_cli_subprocess(
        app_py,
        ["--headless", "--port", "0"],
        cwd=isolated_root,
        block_torch=True,
        tmp_blocker_dir=tmp_path / "no_torch",
        timeout=20.0,
    )
    assert res.returncode == 0, f"desktop_app --headless 失败 (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ImportError" not in res.stderr
    assert "ModuleNotFoundError" not in res.stderr


def test_t1_f1_02_desktop_window_creates_qwebengine_and_loads_root(isolated_root: Path, tmp_path: Path) -> None:
    """T1-F1-02: 窗口模式创建 QMainWindow + QWebEngineView 并成功加载内嵌服务 /。"""
    _require_desktop_app(isolated_root)
    port = find_free_port()
    driver_script = tmp_path / "run_win_probe.py"
    driver_script.write_text(
        "import json, sys, requests\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "from PySide6.QtWebEngineWidgets import QWebEngineView\n"
        "import desktop_app\n"
        f"port = {port}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "result = {'checked': False, 'title': '', 'has_webview': False, 'http_ok': False, 'url': ''}\n"
        "tries = {'n': 0}\n"
        "def _probe():\n"
        "    tries['n'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if not wins:\n"
        "        if tries['n'] < 30:\n"
        "            QTimer.singleShot(150, _probe)\n"
        "        else:\n"
        "            print('PROBE_JSON:' + json.dumps(result, ensure_ascii=False))\n"
        "            app.quit()\n"
        "        return\n"
        "    win = wins[0]\n"
        "    view = win.findChild(QWebEngineView)\n"
        "    if view is None or not view.url().toString():\n"
        "        if tries['n'] < 30:\n"
        "            QTimer.singleShot(150, _probe)\n"
        "            return\n"
        "    result['checked'] = True\n"
        "    result['title'] = win.windowTitle()\n"
        "    result['has_webview'] = view is not None\n"
        "    result['url'] = view.url().toString() if view is not None else ''\n"
        "    try:\n"
        "        r = requests.get(f'http://127.0.0.1:{port}/', timeout=2.0)\n"
        "        result['http_ok'] = (r.status_code == 200 and ('Stronghold' in r.text or '卫戍' in r.text))\n"
        "    except Exception:\n"
        "        result['http_ok'] = False\n"
        "    win.close()\n"
        "    QTimer.singleShot(300, app.quit)\n"
        "QTimer.singleShot(300, _probe)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "rc = desktop_app.main()\n"
        "print('PROBE_JSON:' + json.dumps(result, ensure_ascii=False))\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    res = run_cli_subprocess(
        driver_script,
        cwd=isolated_root,
        block_torch=True,
        tmp_blocker_dir=tmp_path / "no_torch",
        timeout=25.0,
    )
    assert res.returncode == 0, f"窗口测试异常退出 (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
    probe_line = next((ln for ln in res.stdout.splitlines() if ln.startswith("PROBE_JSON:")), "")
    assert probe_line, f"未输出窗口探针结果:\n{res.stdout}"
    data = json.loads(probe_line.split("PROBE_JSON:", 1)[1])
    assert data["checked"] and data["has_webview"], f"未检测到 QMainWindow/QWebEngineView: {data}"
    assert data["http_ok"], f"内嵌服务首页不可达: {data}"
    assert ("卫戍" in data["title"]) or ("Stronghold" in data["title"]), f"窗口标题缺少标识: {data['title']!r}"


def test_t1_f1_03_desktop_close_releases_server_and_stops_task(isolated_root: Path, tmp_path: Path) -> None:
    """T1-F1-03: 触发窗口 closeEvent 后，内嵌 HTTP 服务端口被释放且运行中后台任务停止。"""
    _require_desktop_app(isolated_root)
    port = find_free_port()
    driver_script = tmp_path / "run_close_probe.py"
    driver_script.write_text(
        "import json, sys, requests\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "import desktop_app\n"
        f"port = {port}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "info = {'started_task': False, 'closed': False}\n"
        "tries = {'n': 0}\n"
        "def _step():\n"
        "    tries['n'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if not wins:\n"
        "        if tries['n'] < 30:\n"
        "            QTimer.singleShot(150, _step)\n"
        "        else:\n"
        "            app.quit()\n"
        "        return\n"
        "    try:\n"
        "        r = requests.post(f'http://127.0.0.1:{port}/api/start', json={'mode':'dry','brain':'rule'}, timeout=2.0)\n"
        "        info['started_task'] = (r.status_code in (200, 409))\n"
        "    except Exception:\n"
        "        pass\n"
        "    wins[0].close()\n"
        "    info['closed'] = True\n"
        "    QTimer.singleShot(350, app.quit)\n"
        "QTimer.singleShot(350, _step)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "rc = desktop_app.main()\n"
        "print('CLOSE_JSON:' + json.dumps(info))\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    res = run_cli_subprocess(
        driver_script,
        cwd=isolated_root,
        block_torch=True,
        tmp_blocker_dir=tmp_path / "no_torch",
        timeout=25.0,
    )
    assert res.returncode == 0, f"关窗生命周期失败:\n{res.stdout}\n{res.stderr}"
    assert wait_port_closed(port, timeout_sec=4.0), f"关闭窗口后端口 {port} 仍未释放"
    assert not is_port_listening(port)


def test_t1_f1_04_windows_pythonw_bat_launcher_exists() -> None:
    """T1-F1-04: 存在 Windows pythonw 无黑框启动 .bat 入口，且无阻塞 pause。"""
    bat_candidates = [
        *MAA_ROOT.glob("*.bat"),
        *(MAA_ROOT / "scripts").glob("*.bat"),
        *WORKSPACE_ROOT.glob("*.bat"),
    ]
    desktop_bats = [
        p
        for p in bat_candidates
        if p.is_file() and "desktop_app.py" in p.read_text(encoding="utf-8", errors="replace")
    ]
    assert desktop_bats, "未找到调用 desktop_app.py 的 Windows .bat 启动脚本（M4）"
    content = desktop_bats[0].read_text(encoding="utf-8", errors="replace").lower()
    assert "pythonw" in content, f"{desktop_bats[0].name} 未使用 pythonw 无黑框启动"
    lines_non_comment = [
        ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith(("rem ", "::", "@rem"))
    ]
    assert not any(ln == "pause" or ln.startswith("pause ") for ln in lines_non_comment), (
        f"{desktop_bats[0].name} 不应包含阻塞 pause"
    )


def test_t1_f1_05_meta_models_parsed_without_torch(live_server: dict[str, Any]) -> None:
    """T1-F1-05: 无 PyTorch 仅 onnxruntime 下 GET /api/meta 返回合法通用 V8 与可用虚拟引擎及维度。"""
    ensure_maa_import_paths()
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS

    resp = live_server["client"].get("/api/meta")
    assert resp.status_code == 200
    meta = resp.json()
    models = meta.get("models") or []
    assert len(models) >= 1, "models 列表为空"
    assert any(m.get("exists") for m in models), f"未发现任何存在的模型文件: {models}"

    aa_meta = meta.get("alphaark") or {}
    expected_virtual_ids = [
        vid
        for vid, flag_key in (
            ("alphaark", "available"),
            ("alphaark_stable", "stable_available"),
            ("alphaark_bloodwolf", "bloodwolf_available"),
            ("unified_metav3", "unified_metav3_available"),
            ("unified_metav3_carry", "unified_metav3_carry_available"),
            ("alphaark_carry_v2", "alphaark_carry_v2_available"),
            ("alphaark_carry_v23", "alphaark_carry_v23_available"),
            ("alphaark_carry_v4_amiya", "alphaark_carry_v4_amiya_available"),
            ("alphaark_carry_v4_bonus", "alphaark_carry_v4_bonus_available"),
            ("alphaark_rain_hs5", "alphaark_rain_hs5_available"),
        )
        if aa_meta.get(flag_key)
    ]
    assert set(expected_virtual_ids).issubset(set(UNIVERSAL_ALPHAARK_IDS))
    virtual_items = [m for m in models if m.get("virtual")]
    assert [m["id"] for m in virtual_items] == expected_virtual_ids, (
        f"虚拟引擎列表与 alphaark 可用状态不一致: got={[m['id'] for m in virtual_items]}, expected={expected_virtual_ids}"
    )
    for item in virtual_items:
        assert item["exists"] is True and item.get("kind") == "alphaark"
        assert (item["obs_dim"], item["num_actions"]) == (0, 0), f"虚拟引擎维度应为 0/0: {item}"

    onnx_items = [m for m in models if not m.get("virtual")]
    assert len(onnx_items) >= 1, f"默认模型列表缺少真实通用 V8 ONNX 模型: {models}"
    for item in onnx_items:
        assert item.get("exists") is True
        assert item["name"] == "local_e2e.onnx", f"默认列表混入非通用 ONNX 模型: {item}"
        assert (item["obs_dim"], item["num_actions"]) == (2119, 56), f"通用 V8 模型输入输出维度不匹配: {item}"


# ══════════════════════════════════════════════════════════════════════════════
# F2: 冗余旧版页面与控件清理 (T1-F2-01 .. T1-F2-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f2_01_ui_brain_selector_deduplicated(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F2-01: 真实浏览器渲染首页，#selBrain 仅含 onnx、astra、nana，不含冗余 teacher。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("document.querySelectorAll('#selBrain option').length === 3")
    vals = qt_browser.eval_js("[...document.querySelectorAll('#selBrain option')].map(o => o.value)")
    assert vals == ["onnx", "astra", "nana"], f"#selBrain 存在冗余或缺失选项: {vals}"
    assert "rule" not in vals and "teacher" not in vals


def test_t1_f2_02_legacy_v5_v6_text_cleaned(live_server: dict[str, Any]) -> None:
    """T1-F2-02: / 页面与 interface.json 已清理过期 V5/V6/48-Token 误导文案。"""
    html = live_server["client"].get("/").text
    iface_txt = (MAA_ROOT / "interface.json").read_text(encoding="utf-8")
    for banned in ("PRTS // V6", "48-Token", "V5 强化学习", "V5 规则老师"):
        assert banned not in html, f"ui/index.html 仍残留过时文案: {banned!r}"
        assert banned not in iface_txt, f"interface.json 仍残留过时文案: {banned!r}"
    iface = json.loads(iface_txt)
    cases = iface["option"]["决策大脑"]["cases"]
    brain_vals = [
        c.get("pipeline_override", {}).get("Stronghold_ExecuteRestTurn", {}).get("custom_action_param", {}).get("brain")
        for c in cases
    ]
    assert brain_vals == ["onnx", "astra", "nana"]


def test_t1_f2_03_ui_auto_next_control_passes_start_payload(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F2-03: 前端存在 auto_next 开关并在点击 #btnStart 时真实透传至 POST /api/start。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("document.getElementById('selStrategy').options.length > 1")
    auto_next_sel = "#chkAutoNext, [data-field=\"auto_next\"], input[name=\"auto_next\"]"
    has_ctrl = qt_browser.eval_js(f"Boolean(document.querySelector({json.dumps(auto_next_sel)}))")
    assert has_ctrl, "ui/index.html 缺少 auto_next 开关控件（F2）"

    assert qt_browser.set_value("#selBrain", "astra")
    assert qt_browser.click(".mode-opt[data-mode='check']")
    assert qt_browser.set_value(auto_next_sel, False)
    assert qt_browser.click("#btnStart")

    deadline = time.monotonic() + 6.0
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        qt_browser.pump_events(100)
        status = live_server["client"].get("/api/status").json()
        cfg = status.get("config") or {}
        if cfg.get("brain") == "astra" and cfg.get("mode") == "check" and "auto_next" in cfg:
            break
    live_server["client"].post("/api/stop")
    cfg = status.get("config") or {}
    assert cfg.get("brain") == "astra", f"点击 #btnStart 未启动 Astra 模式: {cfg}"
    assert cfg.get("auto_next") is False, f"取消勾选 auto_next 并点击 #btnStart 后未透传 auto_next=False: {cfg}"


def test_t1_f2_04_sync_model_script_updated_to_v7_2801() -> None:
    """T1-F2-04: sync_model_from_5090.bat 主路径已升级到 V7/2.8.01（仅 best.onnx 保留 V6 次选回退）。"""
    bat_text = (MAA_ROOT / "scripts" / "sync_model_from_5090.bat").read_text(encoding="utf-8", errors="replace")
    web_text = (MAA_ROOT / "web_ui.py").read_text(encoding="utf-8", errors="replace")

    assert "v7_2801" in bat_text and "v7_big" in bat_text and "v7_freeplay" in bat_text, (
        "sync_model_from_5090.bat 缺少 V7/2.8.01 主同步路径"
    )
    sync_lines = [ln.strip() for ln in bat_text.splitlines() if ln.strip().lower().startswith("call :sync_one")]
    assert len(sync_lines) >= 10, f"sync_model_from_5090.bat 同步条目不足: {len(sync_lines)}"
    v7_faction_lines = [ln for ln in sync_lines if "_v7_grid.onnx" in ln]
    assert len(v7_faction_lines) == 10, f"应覆盖 10 个阵营 V7 模型，实际={len(v7_faction_lines)}"
    for ln in v7_faction_lines:
        assert "v6_4_stable_ppo" not in ln, f"阵营主路径不应包含 V6 路径: {ln}"
        assert "v7_" in ln.lower(), f"阵营同步项未使用 V7 路径: {ln}"
    for ln in sync_lines:
        if "v6_4_stable_ppo" in ln:
            assert '"best.onnx"' in ln, f"v6_4_stable_ppo 仅允许作为 best.onnx 的次选回退: {ln}"
            assert "v7_freeplay" in ln and ln.index("v7_freeplay") < ln.index("v6_4_stable_ppo"), (
                f"best.onnx 首选必须为 v7_freeplay，v6_4_stable_ppo 仅允许作次选回退: {ln}"
            )
    assert "未能从 5090 拉取到任何 V6" not in web_text, "web_ui.py 仍残留旧 V6 同步文案"


def test_t1_f2_05_core_controls_devices_start_stop_logs(live_server: dict[str, Any]) -> None:
    """T1-F2-05: 核心控制链路 GET /api/devices、POST /api/start、POST /api/stop、日志与清理缓存可用。"""
    cli = live_server["client"]
    dev_r = cli.get("/api/devices")
    assert dev_r.status_code == 200
    dev_j = dev_r.json()
    assert "win32" in dev_j and "adb" in dev_j

    start_r = cli.post("/api/start", {"mode": "dry", "device": "auto", "brain": "rule"})
    assert start_r.status_code == 200 and start_r.json()["ok"] is True

    stop_r = cli.post("/api/stop")
    assert stop_r.status_code == 200 and stop_r.json()["ok"] is True

    st_r = cli.get("/api/status?since=0")
    assert st_r.status_code == 200
    assert isinstance(st_r.json().get("logs"), list)


# ══════════════════════════════════════════════════════════════════════════════
# F3: 取消「默认避开阿戈尔」默认值 (T1-F3-01 .. T1-F3-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f3_01_meta_default_avoid_is_empty(live_server: dict[str, Any]) -> None:
    """T1-F3-01: GET /api/meta 返回 default_avoid == []。"""
    meta = live_server["client"].get("/api/meta").json()
    assert meta.get("default_avoid") == [], f"默认避开阵营应为空，实际为: {meta.get('default_avoid')}"


def test_t1_f3_02_ui_initial_avoid_chips_none_selected(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F3-02: 前端初次加载，#avoidChips 中没有任何阵营带 .avoid，计数为 0。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("document.querySelectorAll('#avoidChips .chip').length === 10")
    active = qt_browser.eval_js("[...document.querySelectorAll('#avoidChips .chip.avoid')].map(e => e.textContent)")
    count_txt = qt_browser.eval_js("document.getElementById('avoidCount').textContent")
    assert active == [], f"初始不应默认选中避开阵营: {active}"
    assert ("0" in count_txt) or ("未禁用" in count_txt), f"计数文本异常: {count_txt!r}"


def test_t1_f3_03_brain_default_avoid_covenants_empty() -> None:
    """T1-F3-03: OnnxStrongholdBrain 默认构造时 avoid_covenants 为空集。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import DEFAULT_AVOID_COVENANTS, OnnxStrongholdBrain

    assert DEFAULT_AVOID_COVENANTS == frozenset(), f"DEFAULT_AVOID_COVENANTS 仍非空: {DEFAULT_AVOID_COVENANTS}"
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    assert brain.avoid_covenants == set()
    assert brain.env.banned_core == set()


def test_t1_f3_04_user_manual_avoid_selection_blocks_only_selected(isolated_root: Path, live_server: dict[str, Any]) -> None:
    """T1-F3-04: 用户手动传入 avoid_covenants=['阿戈尔','卡西米尔'] 时精准生效屏蔽。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState, ShopSlotReading

    resp = live_server["client"].post(
        "/api/start",
        {"mode": "check", "brain": "rule", "avoid_covenants": ["阿戈尔", "卡西米尔"]},
    )
    assert resp.status_code == 200
    assert live_server["client"].get("/api/status").json()["config"]["avoid_covenants"] == ["阿戈尔", "卡西米尔"]
    live_server["client"].post("/api/stop")

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    brain = ctrl._get_brain("rule", "rule:auto")
    brain.set_avoid_covenants(["阿戈尔", "卡西米尔"])
    st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=2,
        money=10,
        level=2,
        shop_cards={
            0: ShopSlotReading(slot=0, name="歌蕾蒂娅", kind="operator", price=4),
            1: ShopSlotReading(slot=1, name="砾", kind="operator", price=2),
            2: ShopSlotReading(slot=2, name="烈夏", kind="operator", price=2),
        },
    )
    brain.sync_live_state(st)
    ctrl._last_live_state = st
    snap = ctrl.build_ai_memory_snapshot()
    shop_by_slot = {s["slot"]: s for s in snap["shop"]}
    assert shop_by_slot[0]["avoid_blocked"] is True
    assert shop_by_slot[1]["avoid_blocked"] is True
    assert shop_by_slot[2]["avoid_blocked"] is False


def test_t1_f3_05_clear_avoid_allows_aegir_operator_in_shop(isolated_root: Path) -> None:
    """T1-F3-05: 不避开任何阵营时，商店中的阿戈尔干员不被 avoid_blocked 屏蔽。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState, ShopSlotReading

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    brain = ctrl._get_brain("rule", "rule:auto")
    assert brain.avoid_covenants == set()
    st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=1,
        money=10,
        level=1,
        shop_cards={0: ShopSlotReading(slot=0, name="歌蕾蒂娅", kind="operator", price=4)},
    )
    brain.sync_live_state(st)
    ctrl._last_live_state = st
    snap = ctrl.build_ai_memory_snapshot()
    assert snap["match"]["avoid_covenants"] == []
    assert snap["shop"][0]["avoid_blocked"] is False


# ══════════════════════════════════════════════════════════════════════════════
# F4: 2.8.01 新策略与 V7 十阵营适配 (T1-F4-01 .. T1-F4-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f4_01_meta_strategies_include_2801_additions_and_bonus_hp18(live_server: dict[str, Any]) -> None:
    """T1-F4-01: GET /api/meta 包含 15 基础策略 + band_closeout/band_kjerag2/band_clementia 且 band_bonus.hp == 18。"""
    meta = live_server["client"].get("/api/meta").json()
    by_id = {s["id"]: s for s in meta["strategies"]}
    for sid in ("band_amiya", "band_bonus", "band_closeout", "band_kjerag2", "band_clementia"):
        assert sid in by_id, f"/api/meta 缺少策略 {sid}"
    assert by_id["band_bonus"]["hp"] == 18
    assert by_id["band_kjerag2"]["linked_cov"] == "谢拉格"
    assert by_id["band_clementia"]["linked_cov"] == "阿戈尔"


def test_t1_f4_02_kjerag_old_vs_new_strategy_distinction() -> None:
    """T1-F4-02: 正确区分 band_kjerag（休露丝）与 band_kjerag2（耶拉）并合法编码 1227 维观测。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES, OnnxStrongholdBrain

    assert "band_kjerag2" in EXTRA_ACTIVE_STRATEGIES, "EXTRA_ACTIVE_STRATEGIES 缺少 band_kjerag2"
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    brain.env.enable_tile_placement = True
    brain.env.obs_dim = 1227
    brain.env.num_actions = 56

    brain.set_strategy("band_kjerag2")
    assert brain.env.strategy_id == "band_kjerag2"
    obs = brain.env.get_obs()
    assert obs.shape == (1227,)

    # 谢拉格模式选策应区分 band_kjerag（不生成雪山）与 band_kjerag2（获得耶拉+雪山）
    brain_kj = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR, focus_faction="谢拉格")
    picked, _ = brain_kj.predict_opening_strategy(["band_kjerag", "band_kjerag2"])
    assert picked == "band_kjerag2", f"谢拉格模式下应优先选择 band_kjerag2 而非吞巨人的 band_kjerag，实际={picked}"


def test_t1_f4_03_clementia_strategy_sync_and_snapshot(isolated_root: Path) -> None:
    """T1-F4-03: set_strategy('band_clementia') 生效且快照正确记录策略名称。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES

    assert "band_clementia" in EXTRA_ACTIVE_STRATEGIES, "EXTRA_ACTIVE_STRATEGIES 缺少 band_clementia"
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    brain = ctrl._get_brain("rule", "rule:阿戈尔", focus_faction="阿戈尔")
    brain.set_strategy("band_clementia")
    ctrl.match_strategy_id = "band_clementia"
    snap = ctrl.build_ai_memory_snapshot()
    assert snap["match"]["strategy_id"] == "band_clementia"
    assert "崇高牺牲" in snap["match"]["strategy_name"]


def test_t1_f4_04_ten_faction_v7_catalog_support(live_server: dict[str, Any]) -> None:
    """T1-F4-04: 默认展示表仅暴露通用 V8 与支持的 AlphaArk，同时保留十阵营 V7 路由与真实 inspect_model 维度解析。"""
    ensure_maa_import_paths()
    import web_ui
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS
    from agent.main import EXTENDED_SPECIALIST_MODEL_CANDIDATES, StrongholdAgentController

    from agent.model_registry import RETIRED_PACKAGE_IDS
    from policy_fixture import policy_bytes

    expected_factions = ("ursus", "sargon", "kazimierz", "kjerag", "leithanien", "yan", "iberia", "victoria", "siracusa", "aegir")
    models_dir = live_server["root_dir"] / "models"
    graph = policy_bytes(1227, 56)
    for fac in expected_factions:
        (models_dir / f"{fac}_v7_grid.onnx").write_bytes(graph)
    assert set(web_ui.MODEL_DISPLAY_CATALOG) == {key + ".onnx" for key in RETIRED_PACKAGE_IDS}
    meta = live_server["client"].get("/api/meta").json()
    for m in meta["models"]:
        if m.get("virtual"):
            assert m["id"] in UNIVERSAL_ALPHAARK_IDS and (m["obs_dim"], m["num_actions"]) == (0, 0)
        else:
            assert m["name"] == "local_e2e.onnx" and (m["obs_dim"], m["num_actions"]) == (2119, 56)

    assert len(EXTENDED_SPECIALIST_MODEL_CANDIDATES) == 10
    inferred_factions = set()
    for fac in expected_factions:
        assert any(any(fac in cand for cand in cands) for _, cands in EXTENDED_SPECIALIST_MODEL_CANDIDATES), (
            f"EXTENDED_SPECIALIST_MODEL_CANDIDATES 缺少 {fac} 阵营 V7 路由项"
        )
        fac_cn = StrongholdAgentController._infer_model_focus_faction(f"{fac}_v7_grid.onnx")
        assert fac_cn, f"未能从 {fac}_v7_grid.onnx 推断核心阵营"
        inferred_factions.add(fac_cn)
    assert len(inferred_factions) == 10

    wctrl = live_server["controller"]
    v7_files = [
        models_dir / fn
        for _fac_cn, cands in EXTENDED_SPECIALIST_MODEL_CANDIDATES
        for fn in cands
        if "_v7_" in fn and (models_dir / fn).is_file()
    ]
    assert len(set(v7_files)) == len(expected_factions)
    inspected_specialists = []
    for fp in v7_files:
        assert wctrl._resolve_allowed_model_rel(f"models/{fp.name}") == f"models/{fp.name}"
        info = wctrl.inspect_model(fp)
        assert info["exists"] is True
        assert (info["obs_dim"], info["num_actions"]) in {(1227, 56), (2119, 56)}, f"阵营逐格模型维度异常: {info}"
        inspected_specialists.append(info)

    v7_models = [m for m in inspected_specialists if m.get("obs_dim") == 1227]
    assert len(v7_models) == len(expected_factions)
    assert all(m.get("num_actions") == 56 and "V7 逐格选位" in m.get("arch_label", "") for m in v7_models)


def test_t1_f4_05_v7_model_ban_routing_and_legal_action(isolated_root: Path) -> None:
    """T1-F4-05: 禁用部分阵营后，专家路由选择未禁用阵营 V7 模型且动作落在 0..55 合法掩码内。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.match_banned_core = {"乌萨斯", "萨尔贡"}
    routed, fac = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        avoid_covenants=[],
    )
    assert fac not in ("乌萨斯", "萨尔贡")
    brain = ctrl._get_brain("onnx", routed)
    assert brain.is_v7_tile_model
    brain.sync_live_state(LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=2, money=6, level=2))
    act, _ = brain.predict_action()
    assert 0 <= act < 56


# ══════════════════════════════════════════════════════════════════════════════
# F5: 2.8.01 新干员、出池过滤与无高台地图 (T1-F5-01 .. T1-F5-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f5_01_new_2801_operators_matched_in_shop_and_detail() -> None:
    """T1-F5-01: CardNameMatcher 正确匹配 2.8.01 新增干员 截云 / 诗怀雅 / 镜匠。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    for name in ("截云", "诗怀雅", "镜匠"):
        assert matcher.match_with_confidence(name, in_shop_only=True) == (name, "operator", 1.0)
        assert matcher.match_with_confidence(name, in_shop_only=False) == (name, "operator", 1.0)


def test_t1_f5_02_out_of_pool_ops_filtered_in_shop_mode() -> None:
    """T1-F5-02: in_shop_only=True 时过滤出池干员 乌有 / 矩，且 read_state 不将其收入商店卡池。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import CardNameMatcher, StrongholdVision

    matcher = CardNameMatcher(RL_DATA_DIR)
    assert matcher.match_with_confidence("乌有", in_shop_only=True) is None
    assert matcher.match_with_confidence("矩", in_shop_only=True) is None

    spec = SceneSpec(
        round_text="回合 3 休整期",
        shop_items=[(0, "乌有", 3, []), (1, "矩", 3, []), (2, "截云", 3, [])],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = vision.read_state(None, img, read_shop=True)
    names = [c.name for c in st.shop_cards.values()]
    assert "乌有" not in names and "矩" not in names
    assert "截云" in names


def test_t1_f5_03_out_of_pool_ops_kept_for_detail_and_memory() -> None:
    """T1-F5-03: in_shop_only=False 时仍保留 乌有 / 矩 用于详情栏与全量记忆匹配。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    assert matcher.match_with_confidence("乌有", in_shop_only=False) == ("乌有", "operator", 1.0)
    assert matcher.match_with_confidence("矩", in_shop_only=False) == ("矩", "operator", 1.0)


def test_t1_f5_04_m12_no_high_tile_deploys_ranged_safely() -> None:
    """T1-F5-04: 无高台地图 m12 部署远程干员 截云 到合法地面/加速格位不崩溃。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain
    from env import UnitInst

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=MAA_ROOT / "models" / "kjerag_v7_grid.onnx", data_dir=RL_DATA_DIR)
    brain.set_map("m12")
    assert not brain.env.map_data.high_tiles
    brain.env.board = [UnitInst(spec=brain.env.catalog.operators["截云"])]
    planned = brain.plan_board_deployment("blue_turtle")
    assert len(planned) == 1
    tile = brain.env.map_data.tiles.get((planned[0].col, planned[0].row))
    assert tile is not None and not tile.is_high


def test_t1_f5_05_m09_hide_and_m12_speedup_terrain_in_snapshot(isolated_root: Path, data_2801: dict[str, Any]) -> None:
    """T1-F5-05: 快照正确标出 m09 隐匿格与 m12 加速格特殊地形。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    maps_by_id = {m["id"]: m for m in data_2801["garrison_maps"]["maps"]}
    expected_m09 = {tuple(pt) for pt in maps_by_id["m09"]["terrain"]["hide"]}
    expected_m12 = {tuple(pt) for pt in maps_by_id["m12"]["terrain"]["speedup"]}

    ctrl.match_map_id = "m09"
    snap_09 = ctrl.build_ai_memory_snapshot()
    got_09 = {(c["col"], c["row"]) for c in snap_09["board"]["cells"] if c.get("special") == "hide"}
    assert got_09 == expected_m09

    ctrl.match_map_id = "m12"
    snap_12 = ctrl.build_ai_memory_snapshot()
    got_12 = {(c["col"], c["row"]) for c in snap_12["board"]["cells"] if c.get("special") == "speedup"}
    assert got_12 == expected_m12


# ══════════════════════════════════════════════════════════════════════════════
# F6: 局内视觉检测增强与异常兜底 (T1-F6-01 .. T1-F6-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f6_01_frozen_shop_blue_mask_detected_and_cards_recalled() -> None:
    """T1-F6-01: 1280×720 商店冻结蓝罩合成图下真实触发红通道去蓝增强，识出 frozen=True 并召回 6 卡。"""
    ensure_maa_import_paths()
    from agent.geometry import PixelRect, StrongholdGeometry
    from agent.vision import OcrBox, StrongholdVision

    ops = ["截云", "诗怀雅", "镜匠", "烈夏", "角峰", "真理"]
    spec = SceneSpec(
        round_text="回合 5 休整期",
        level_roman="V",
        upgrade_cost_text="10",
        frozen=True,
        shop_items=[(i, nm, 3, []) for i, nm in enumerate(ops)],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    enh_hits: list[int] = []

    def _frozen_ocr_fn(sub_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        # 1) 整条商店宽 ROI：模拟冻结蓝色遮罩导致整条 OCR 无法直接识出卡名（仅读出非卡名控件）
        if rect.w > 400 and rect.y >= 480:
            return [
                b
                for b in boxes
                if b.text not in ops and rect.x <= b.cx <= rect.x + rect.w and rect.y <= b.cy <= rect.y + rect.h
            ]
        # 2) 单卡窄条重读 ROI：必须校验原图具备冻结蓝罩像素且传入 sub_img 已经过红通道去蓝增强
        if rect.y >= 650 and rect.w <= 200:
            raw_crop = img[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
            enh_crop = sub_img[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
            if raw_crop.size == 0 or enh_crop.size == 0:
                return []
            raw_b = float(raw_crop[:, :, 0].mean())
            raw_r = float(raw_crop[:, :, 2].mean())
            is_blue_masked = raw_b > 150.0 and (raw_b - raw_r) > 80.0
            is_enhanced_gray = bool(np.array_equal(enh_crop[:, :, 0], enh_crop[:, :, 2])) and float(
                enh_crop[:, :, 0].mean()
            ) < 40.0
            if not (is_blue_masked and is_enhanced_gray):
                return []
            matched_boxes = [
                OcrBox(b.text, b.x, rect.y + rect.h // 2 - b.h // 2, b.w, b.h, b.score)
                for b in boxes
                if b.text in ops and rect.x <= b.cx <= rect.x + rect.w
            ]
            if matched_boxes:
                enh_hits.append(rect.x)
            return matched_boxes
        # 3) 其余顶部/右侧 HUD ROI 正常返回
        return [b for b in boxes if rect.x <= b.cx <= rect.x + rect.w and rect.y <= b.cy <= rect.y + rect.h]

    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=_frozen_ocr_fn)
    st = vision.read_state(None, img, read_shop=True)
    assert st.frozen is True
    assert len(enh_hits) >= 6, f"未走冻结红通道增强重读路径: enh_hits={enh_hits}"
    assert [st.shop_cards[i].name for i in range(6)] == ops


def test_t1_f6_02_closure_theme_reads_level_upgrade_and_money() -> None:
    """T1-F6-02: 1280×720 可露希尔主题合成图正确读出 level/upgrade_cost/money。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    spec = SceneSpec(
        theme="closure",
        round_text="回合 6 休整期",
        money_text="17",
        level_roman="IV",
        upgrade_cost_text="6",
        shop_items=[(0, "镜匠", 2, []), (1, "截云", 3, [])],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = vision.read_state(None, img, read_shop=True)
    assert st.level == 4
    assert st.upgrade_cost == 6
    assert st.money == 17


def test_t1_f6_03_bench_occlusion_prevents_false_equip_detection() -> None:
    """T1-F6-03: 整备区干员遮挡第 4 行第 3 格装备位时，剔除误判（不把遮挡格当有装备）。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    spec = SceneSpec(
        bench_occupied=[7],  # x≈761 直接垂直遮挡 equip_slot 3 (x≈756)
        bench_occlude_equip=True,
        equip_occupied=[0],  # 仅槽 0 有真装备
    )
    img, _boxes = build_scene_frame_and_boxes(spec)
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR)
    occ = vision.detect_occupied_equip_slots(img, shop_expanded=True)
    assert 0 in occ
    assert 3 not in occ, f"整备区#7遮挡第4行装备#3不应被误报为装备: occ={occ}"


def test_t1_f6_04_top_hp_tower_and_covenant_bar_layers() -> None:
    """T1-F6-04: 顶部青色 HP 塔（窄 ROI 阻断 top_boxes 旁路）与盟约蓝环合成图正确读出 hp 与 covenant_layers。"""
    ensure_maa_import_paths()
    from agent.geometry import PixelRect, StrongholdGeometry
    from agent.vision import OcrBox, StrongholdVision

    spec = SceneSpec(
        round_text="回合 7 休整期",
        hp_value=23,
        covenant_layers={"炎": 12},
    )
    img, boxes = build_scene_frame_and_boxes(spec)

    def _hp_tower_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        out: list[OcrBox] = []
        for b in boxes:
            if b.text == "23":
                # 仅在青塔右侧窄 ROI (w<=45, h<=30, x>=755) 返回 "23"，防止 roi_top_banner/top_boxes 兜底旁路
                if (
                    rect.w <= 45
                    and rect.h <= 30
                    and rect.x >= 755
                    and rect.x <= b.cx <= rect.x + rect.w
                    and rect.y <= b.cy <= rect.y + rect.h
                ):
                    out.append(b)
            elif rect.x <= b.cx <= rect.x + rect.w and rect.y <= b.cy <= rect.y + rect.h:
                out.append(b)
        return out

    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=_hp_tower_ocr)
    st = vision.read_state(None, img, read_shop=True)
    assert getattr(st, "hp", None) == 23, f"LiveScreenState.hp 未通过青塔定位正确解析: {getattr(st, 'hp', '<missing>')}"
    layers = getattr(st, "covenant_layers", None) or {}
    assert layers.get("炎") == 12, f"LiveScreenState.covenant_layers 未正确解析: {layers}"

    # 负向对照：擦除青塔像素后（复用同一 _hp_tower_ocr），无法通过 top_boxes 旁路读出 hp
    img_no_tower = img.copy()
    img_no_tower[12:50, 742:820] = (18, 18, 22)
    st_no = vision.read_state(None, img_no_tower, read_shop=True)
    assert getattr(st_no, "hp", None) is None, f"青塔被擦除后仍读出 hp={getattr(st_no, 'hp', None)}，存在旁路！"


def test_t1_f6_05_question_round_and_remaining_deploy() -> None:
    """T1-F6-05: 终局 '回合 ? 休整期' 与 '剩余可放置角色:3' 正确置位 is_question_round 与 remaining_deploy。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    spec = SceneSpec(
        round_text="回合 ? 休整期",
        remaining_deploy=3,
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = vision.read_state(None, img, read_shop=True)
    assert getattr(st, "is_question_round", False) is True, "问号终局回合未置位 is_question_round=True"
    assert st.remaining_deploy == 3


# ══════════════════════════════════════════════════════════════════════════════
# F7: 点击详情栏二次确认机制完善 (T1-F7-01 .. T1-F7-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f7_01_has_detail_panel_blue_hp_bar_detection() -> None:
    """T1-F7-01: StrongholdVision.has_detail_panel 准确识别连续蓝血条存在与否。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR)
    assert hasattr(vision, "has_detail_panel"), "StrongholdVision 缺少 has_detail_panel 方法（M2）"

    img_yes, _ = build_scene_frame_and_boxes(SceneSpec(detail_visible=True, detail_blue_bar=True))
    img_no, _ = build_scene_frame_and_boxes(SceneSpec(detail_visible=False))
    assert vision.has_detail_panel(img_yes) is True
    assert vision.has_detail_panel(img_no) is False


def test_t1_f7_02_uncertain_shop_slot_confirmed_via_detail_panel(isolated_root: Path) -> None:
    """T1-F7-02: 低置信商店槽位（<0.85）先经 read_state 标为不确定，再点击详情栏确认为 诗怀雅。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 2 休整期", shop_items=[(1, "诗坏雅", 3, [])])
    )
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            round_text="回合 2 休整期",
            shop_items=[(1, "诗坏雅", 3, [])],
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="诗怀雅",
            detail_lv_text="1",
            detail_badges=["炎", "精准"],
        )
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(
        ctrl.geo,
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )

    st_before = ctrl.vision.read_state(None, before_img, read_shop=True)
    assert 1 in st_before.uncertain_shop_slots, f"诗坏雅 应被标记为不确定商店槽: {st_before.uncertain_shop_slots}"
    assert st_before.shop_cards[1].uncertain is True
    assert st_before.shop_cards[1].confidence < 0.85

    def _on_click(_x: int, _y: int, dev: FakeScreenDevice) -> None:
        if dev.current_image is before_img:
            dev.current_image = after_img

    dev = FakeScreenDevice(current_image=before_img, on_click_cb=_on_click)
    actor = NativeMaaActions(dev, ctrl.geo, 1280, 720, dry_run=False)
    tap_pt = ctrl.geo.shop_card_tap(1, 1280, 720)
    rd = ctrl.inspect_point_via_detail(None, dev, actor, tap_pt, expected_kind="operator", before_image=before_img, label="商店#1")
    assert rd.name == "诗怀雅"
    assert rd.kind == "operator"


def test_t1_f7_03_equip_slot_detail_inspection_role_dps() -> None:
    """T1-F7-03: 装备槽弹出详情栏 '精准狙击镜' 与效果文案，解析 equip_role='dps'。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(SceneSpec(equip_occupied=[4]))
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            equip_occupied=[4],
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="精准狙击镜",
            detail_desc_lines=["攻击距离自身3格及以上的敌人时，攻击力+35%"],
        )
    )
    vision = StrongholdVision(
        StrongholdGeometry(RL_DATA_DIR),
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )
    rd = vision.read_detail_panel(None, after_img, before_image=before_img, expected_kind="equipment")
    assert rd.name == "精准狙击镜"
    assert rd.kind == "equipment"
    assert rd.equip_role == "dps"


def test_t1_f7_04_board_unit_detail_inspection_updates_elite(isolated_root: Path) -> None:
    """T1-F7-04: 场上干员点击弹出左栏详情 '镜匠' + 精锐标记，更新记忆 elite 状态。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(SceneSpec(round_text="回合 4 休整期"))
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            round_text="回合 4 休整期",
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="镜匠",
            detail_lv_text="50",
            detail_badges=["协防干员", "精锐"],
        )
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(
        ctrl.geo,
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )
    assert hasattr(ctrl.vision, "has_detail_panel"), "缺少 has_detail_panel 校验"

    def _on_click(_x: int, _y: int, dev: FakeScreenDevice) -> None:
        dev.current_image = after_img

    dev = FakeScreenDevice(current_image=before_img, on_click_cb=_on_click)
    actor = NativeMaaActions(dev, ctrl.geo, 1280, 720, dry_run=False)
    pt = ctrl.geo.board_cell_point(2, 1, 1280, 720, shop_expanded=True)
    rd = ctrl.inspect_point_via_detail(None, dev, actor, pt, expected_kind="operator", before_image=before_img, label="棋盘(2,1)")
    assert rd.name == "镜匠"
    assert getattr(rd, "elite", None) == 1, f"DetailPanelReading 未解析精锐状态 elite=1: {rd}"


def test_t1_f7_05_dismiss_detail_safe_uses_empty_board_tap() -> None:
    """T1-F7-05: NativeMaaActions.dismiss_detail_safe 优先点击未占用的棋盘空闲格 (4,0) 关闭详情栏。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.geometry import StrongholdGeometry

    geo = StrongholdGeometry(RL_DATA_DIR)
    dev = FakeScreenDevice(current_image=np.zeros((720, 1280, 3), dtype=np.uint8))
    actor = NativeMaaActions(dev, geo, 1280, 720, dry_run=False)
    assert hasattr(actor, "dismiss_detail_safe"), "NativeMaaActions 缺少 dismiss_detail_safe 方法（M2）"

    actor.dismiss_detail_safe(occupied_cells={(0, 0), (1, 1)}, geo=geo)
    assert len(dev.clicks) >= 1
    cx, cy = dev.clicks[-1]
    assert 538 <= cx <= 998 and 115 <= cy <= 396, f"EmptyBoardTap 点击不在安全棋盘区域: {(cx, cy)}"


# ══════════════════════════════════════════════════════════════════════════════
# F8: 实时检测结果与不确定标记可视化 (T1-F8-01 .. T1-F8-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f8_01_snapshot_has_unified_overlay_fields(isolated_root: Path) -> None:
    """T1-F8-01: ai_memory_state.json 中 shop/board.cells/bench_slots/equip_slots 全部非空与已占格含 norm_rect/confidence/uncertain/inspect_status。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.board_unit_records = {(1, 2): "镜匠"}
    ctrl.occupied_board_cells = {(1, 2)}
    ctrl.live_bench_slots = [(0, "烈夏")]
    ctrl._last_detected_bench_occ = [0]
    ctrl._last_detected_equip_occ = [1]
    ctrl._inspected_equip_cache = {1: DetailPanelReading(name="精准狙击镜", kind="equipment", confidence=0.98, equip_role="dps")}
    ctrl._last_live_state = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", price=3, confidence=0.95)},
    )
    snap = ctrl.build_ai_memory_snapshot()
    section_checks = (
        ("shop", [x for x in snap["shop"] if x.get("ocr_name") or x.get("synced_name")]),
        ("board.cells", [x for x in snap["board"]["cells"] if x.get("live_occupied") or x.get("planned_unit")]),
        ("bench_slots", [x for x in snap["bench_slots"] if x.get("visual_occupied") or x.get("tracked_name")]),
        ("equip_slots", [x for x in snap["equip_slots"] if x.get("visual_occupied") or x.get("inspected_name")]),
    )
    for section_name, non_empty_items in section_checks:
        assert len(non_empty_items) > 0, f"{section_name} 缺少非空/已占条目"
        for idx, entry in enumerate(non_empty_items):
            for key in ("norm_rect", "confidence", "uncertain", "inspect_status"):
                assert key in entry, f"{section_name}[{idx}] 缺少可视化契约字段 {key!r}: {entry}"
            rect = entry["norm_rect"]
            assert isinstance(rect, list) and len(rect) == 4 and all(0.0 <= float(v) <= 1.0 for v in rect), (
                f"{section_name}[{idx}] norm_rect 非法: {rect!r}"
            )


def _write_overlay_fixture(root: Path, snapshot: dict[str, Any]) -> None:
    dbg = root / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    img, _ = build_scene_frame_and_boxes(SceneSpec(round_text="回合 5 休整期"))
    write_png_file(dbg / "last_self_check.png", img)
    (dbg / "ai_memory_state.json").write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")


def _sample_rich_snapshot() -> dict[str, Any]:
    return {
        "ts": 1700000100.5,
        "updated_at": "12:00:01",
        "phase": "休整阶段",
        "match": {
            "engine": "ONNX(ursus_v7_grid.onnx)",
            "is_v7": True,
            "strategy_id": "band_kjerag2",
            "strategy_name": "不融信念(耶拉)",
            "map_id": "m12",
            "map_name": "宫殿",
            "map_locked": True,
            "posture": "blue_turtle",
            "banned_core": [],
            "avoid_covenants": [],
        },
        "ocr": {
            "has_frame": True,
            "resolution": "1280x720",
            "width": 1280,
            "height": 720,
            "is_rest_phase": True,
            "is_ready": False,
            "shop_expanded": True,
            "in_promo_pick": False,
            "round": 5,
            "money": 11,
            "level": 4,
            "hp": 22,
            "frozen": False,
            "hand_full": False,
        },
        "board": {
            "live_count": 1,
            "named_count": 1,
            "cells": [
                {
                    "col": 1,
                    "row": 2,
                    "deployable": True,
                    "terrain_kind": "route",
                    "special": "",
                    "live_occupied": True,
                    "live_unit": "镜匠",
                    "name": "镜匠",
                    "elite": True,
                    "live_elite": True,
                    "facing": "right",
                    "live_facing": "right",
                    "equips": ["精准狙击镜"],
                    "norm_x": 0.45,
                    "norm_y": 0.42,
                    "norm_rect": [0.41, 0.37, 0.08, 0.10],
                    "confidence": 0.96,
                    "uncertain": False,
                    "inspect_status": "confirmed",
                }
            ],
        },
        "shop": [
            {
                "slot": 0,
                "ocr_name": "截云",
                "synced_name": "截云",
                "name": "截云",
                "kind": "operator",
                "synced_kind": "operator",
                "synced_price": 3,
                "bought": False,
                "confidence": 0.99,
                "uncertain": False,
                "inspect_status": "confirmed",
                "avoid_blocked": False,
                "norm_rect": [0.188, 0.754, 0.109, 0.232],
            },
            {
                "slot": 2,
                "ocr_name": "诗怀",
                "synced_name": "诗怀",
                "name": "诗怀",
                "kind": "operator",
                "synced_kind": "operator",
                "synced_price": 3,
                "bought": False,
                "confidence": 0.72,
                "uncertain": True,
                "inspect_status": "uninspected",
                "avoid_blocked": False,
                "norm_rect": [0.417, 0.754, 0.109, 0.232],
            },
            {
                "slot": 4,
                "ocr_name": "歌蕾蒂娅",
                "synced_name": "歌蕾蒂娅",
                "name": "歌蕾蒂娅",
                "kind": "operator",
                "synced_kind": "operator",
                "synced_price": 2,
                "bought": False,
                "confidence": 0.95,
                "uncertain": False,
                "inspect_status": "none",
                "avoid_blocked": True,
                "norm_rect": [0.646, 0.754, 0.109, 0.232],
            },
        ],
        "equip_slots": [
            {
                "slot": 3,
                "occupied": True,
                "visual_occupied": False,
                "occluded": True,
                "inspected_name": "",
                "name": "",
                "norm_x": 0.59,
                "norm_y": 0.56,
                "norm_rect": [0.56, 0.52, 0.06, 0.08],
                "confidence": 0.0,
                "uncertain": False,
                "inspect_status": "none",
            }
        ],
        "bench_slots": [
            {
                "slot": 9,
                "occupied": True,
                "visual_occupied": True,
                "tracked_name": "诗怀雅",
                "name": "诗怀雅",
                "elite": False,
                "norm_x": 0.72,
                "norm_y": 0.67,
                "norm_rect": [0.69, 0.62, 0.06, 0.09],
                "confidence": 0.90,
                "uncertain": False,
                "inspect_status": "none",
            }
        ],
        "shadow": {"covenants": [{"name": "炎", "count": 3, "threshold": 3, "stage": 1, "layers": 9, "is_core": True}], "board": [], "bench": [], "equip_bag": [], "deploy_cap": 8},
    }


def test_t1_f8_02_browser_renders_shot_overlay_boxes(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F8-02: 前端加载带截图与记忆快照后，#shotOverlay 渲染识别框与名称标签。"""
    _write_overlay_fixture(live_server["root_dir"], _sample_rich_snapshot())
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-tag').length >= 3", timeout_sec=8.0)
    txt = qt_browser.eval_js("document.getElementById('shotOverlay').textContent")
    assert "镜匠" in txt and "截云" in txt


def test_t1_f8_03_browser_distinguishes_uncertain_vs_confirmed_badges(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F8-03: #shotOverlay 与商店记忆区区分显示 uninspected 不确定黄标与 confirmed 已确认态。"""
    _write_overlay_fixture(live_server["root_dir"], _sample_rich_snapshot())
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-shop').length >= 2", timeout_sec=8.0)
    has_uncertain = qt_browser.eval_js("Boolean(document.querySelector('#shotOverlay .ar-shop.uncertain'))")
    has_confirmed_cls_or_badge = qt_browser.eval_js(
        "Boolean(document.querySelector('#shotOverlay .confirmed, #shotOverlay .ar-confirmed, #memShopGrid .confirmed') "
        "|| document.getElementById('shotOverlay').textContent.includes('已确认') "
        "|| document.getElementById('memShopGrid').textContent.includes('已确认'))"
    )
    assert has_uncertain, "缺少不确定黄色标记"
    assert has_confirmed_cls_or_badge, "前端未渲染 inspect_status='confirmed' 确认状态标识（F8）"


def test_t1_f8_04_browser_renders_board_unit_elite_facing_and_equips(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F8-04: 场上干员 (1,2) 的星级/朝向/装备信息在前端叠层与局内记录均正确展示。"""
    _write_overlay_fixture(live_server["root_dir"], _sample_rich_snapshot())
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-board-live').length >= 1", timeout_sec=8.0)
    board_live_txt = qt_browser.eval_js("document.querySelector('#shotOverlay .ar-board-live').textContent")
    assert qt_browser.click("#dtabShadow")
    grid_txt = qt_browser.eval_js("document.getElementById('currentRoster').textContent")
    assert ("★" in board_live_txt or "精锐" in board_live_txt) and "→" in board_live_txt, (
        f"#shotOverlay 实机棋盘标签未渲染星级与朝向: {board_live_txt!r}"
    )
    assert ("精准狙击镜" in grid_txt or "1装" in grid_txt or "装" in grid_txt) and "→" in grid_txt, (
        f"#currentRoster 未展示实机干员朝向/装备: {grid_txt!r}"
    )


def test_t1_f8_05_browser_renders_equip_occlusion_and_avoid_border(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F8-05: 装备区遮挡态 occluded=True 与商店 avoid_blocked=True 在前端正确高亮呈现。"""
    _write_overlay_fixture(live_server["root_dir"], _sample_rich_snapshot())
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-shop.avoid').length >= 1", timeout_sec=8.0)
    assert qt_browser.click("#dtabShadow")
    eq_txt = qt_browser.eval_js("document.getElementById('memEquipGrid').textContent")
    assert "遮挡" in eq_txt, f"#memEquipGrid 未显示装备槽遮挡标记: {eq_txt!r}"


# ══════════════════════════════════════════════════════════════════════════════
# F9: AI 记忆可视化与手动纠错即时覆盖同步 (T1-F9-01 .. T1-F9-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f9_01_browser_renders_full_ai_memory_sections(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F9-01: 前端页面完整渲染场上、整备、装备、商店、盟约、HP/资金/回合等记忆状态。"""
    _write_overlay_fixture(live_server["root_dir"], _sample_rich_snapshot())
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnDetails")
    qt_browser.wait_for("document.getElementById('currentRoster').textContent.includes('镜匠')", timeout_sec=8.0)
    for grid, expected in (("currentRoster", "镜匠"), ("memBenchGrid", "诗怀雅"),
                           ("memShopGrid", "截云"), ("memEquipGrid", "遮挡")):
        assert expected in qt_browser.eval_js(f"document.getElementById('{grid}').innerText")

    qt_browser.wait_for("!document.getElementById('dpaneShadow').hidden", timeout_sec=8.0)
    summary = qt_browser.eval_js("document.getElementById('memSummaryBar').innerText")
    for expected in ("不融信念", "R5", "11金", "22"):
        assert expected in summary, f"局内详情缺少关键字段值 {expected!r}: {summary!r}"


def test_t1_f9_02_post_ai_memory_updates_economy_and_persists(live_server: dict[str, Any]) -> None:
    """T1-F9-02: POST /api/ai-memory 修改回合/资金/本数/生命，立即持久化并同步返回。"""
    cli = live_server["client"]
    resp = cli.post(
        "/api/ai-memory",
        {"patch": {"ocr": {"round": 7, "money": 14, "level": 4, "hp": 19}}},
    )
    assert resp.status_code == 200, f"POST /api/ai-memory 失败: {resp.status_code} {resp.text}"
    body = resp.json()
    assert body.get("ok") is True
    ocr = body["ai_memory"]["ocr"]
    assert ocr["round"] == 7 and ocr["money"] == 14 and ocr["level"] == 4 and ocr["hp"] == 19

    dbg = live_server["root_dir"] / "debug"
    assert (dbg / "ai_memory_state.json").is_file()
    assert (dbg / "memory_override.json").is_file()
    saved = json.loads((dbg / "ai_memory_state.json").read_text(encoding="utf-8"))
    assert saved["ocr"]["money"] == 14


def test_t1_f9_03_apply_memory_override_syncs_board_elite_facing_equips(isolated_root: Path) -> None:
    """T1-F9-03: apply_memory_override 同步更新控制器与 brain.env 的棋盘干员/星级/朝向/装备。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    assert hasattr(ctrl, "apply_memory_override"), "StrongholdAgentController 缺少 apply_memory_override（M3）"
    brain = ctrl._get_brain("rule", "rule:auto")
    assert hasattr(brain, "apply_memory_override"), "OnnxStrongholdBrain 缺少 apply_memory_override（M1）"

    ctrl.apply_memory_override(
        {
            "round": 6,
            "money": 10,
            "board": [
                {"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "left", "equips": ["坚守盾牌"]}
            ],
        }
    )
    assert ctrl.board_unit_records.get((2, 1)) == "镜匠"
    assert any(u.spec.name == "镜匠" and u.elite and [e.spec.name for e in u.equips] == ["坚守盾牌"] for u in brain.env.board)
    snap = json.loads((isolated_root / "debug" / "ai_memory_state.json").read_text(encoding="utf-8"))
    cell = next(c for c in snap["board"]["cells"] if c["col"] == 2 and c["row"] == 1)
    assert cell.get("elite") is True or cell.get("live_elite") is True
    assert (cell.get("facing") or cell.get("live_facing")) == "left"


def test_t1_f9_04_override_money_and_shop_immediately_changes_next_prediction(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
) -> None:
    """T1-F9-04: 通过 POST /api/ai-memory 把资金从 0 改为 12 并注入含乌萨斯核心干员 烈夏(2金) 与 截云(3金) 的商店，trigger_predict 立刻改变动作。"""
    v7_root = make_isolated_root(models_mode="subset", subset_models=("ursus_v7_grid.onnx",))
    srv = live_server_factory(v7_root)
    cli = srv["client"]
    predict_cfg = {"brain": "onnx", "model_path": "models/ursus_v7_grid.onnx"}
    shop_payload = [
        {"slot": 0, "name": "烈夏", "kind": "operator", "cost": 2, "bought": False},
        {"slot": 1, "name": "截云", "kind": "operator", "cost": 3, "bought": False},
    ] + [{"slot": s, "name": "", "bought": True} for s in range(2, 6)]
    r0 = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "ocr": {"round": 3, "money": 0, "level": 2},
                "shop": shop_payload,
                "shop_replace": True,
            },
            "predict_config": predict_cfg,
            "trigger_predict": True,
        },
    )
    assert r0.status_code == 200, f"POST /api/ai-memory 失败: {r0.status_code} {r0.text}"
    act0 = r0.json().get("predicted_action")
    assert act0 is not None
    assert str(act0.get("engine", "")).startswith("ONNX("), f"未使用真实 ONNX 推理引擎: {act0}"
    act_before = act0.get("action")
    assert act_before not in range(0, 6), f"money=0 时不应输出买卡动作: {act_before}"

    r1 = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "ocr": {"round": 3, "money": 12, "level": 2},
                "shop": shop_payload,
                "shop_replace": True,
            },
            "predict_config": predict_cfg,
            "trigger_predict": True,
        },
    )
    assert r1.status_code == 200, f"POST /api/ai-memory 失败: {r1.status_code} {r1.text}"
    body1 = r1.json()
    mem1 = body1.get("ai_memory") or {}
    assert (mem1.get("ocr") or {}).get("money") == 12, f"ocr.money 未即时覆盖持久化为 12: {mem1}"
    assert (mem1.get("shadow") or {}).get("money") == 12, f"shadow.money 未同步覆盖为 12: {mem1}"
    act1 = body1.get("predicted_action")
    assert act1 is not None
    eng1 = str(act1.get("engine", ""))
    assert "ursus_v7_grid.onnx" in eng1 and "V7逐格选位" in eng1, f"未使用隔离 V7 乌萨斯模型推理: {act1}"
    act_after = act1.get("action")
    assert act_after != act_before and act_after in range(0, 6), (
        f"覆写 money=12 后预测动作未切换到买卡: before={act_before}, after={act_after}"
    )
    assert act_after == 0, f"money=12 且槽 0 为乌萨斯核心 烈夏(2金) 时应优先买中槽 0: {act1}"


def test_t1_f9_05_same_round_old_ocr_does_not_clobber_overridden_fields(isolated_root: Path) -> None:
    """T1-F9-05: 同回合提交手动覆盖后，再同步一帧旧 OCR 状态，被锁定字段不被回滚冲刷。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    brain = ctrl._get_brain("rule", "rule:auto")
    assert hasattr(brain, "apply_memory_override"), "缺少 apply_memory_override（M1）"

    brain.apply_memory_override({"round": 5, "money": 15, "level": 4})
    stale_ocr = LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=5, money=2, level=2)
    brain.sync_live_state(stale_ocr)
    assert brain.env.money == 15, f"同回合旧 OCR 冲刷了手动覆盖资金: {brain.env.money}"
    assert brain.env.level == 4, f"同回合旧 OCR 冲刷了手动覆盖等级: {brain.env.level}"


# ══════════════════════════════════════════════════════════════════════════════
# F10: 全量回归与 E2E 自动化验证 (T1-F10-01 .. T1-F10-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t1_f10_01_existing_unit_tests_pass_regression(tmp_path: Path) -> None:
    """T1-F10-01: 通过 -m pytest 运行原有 stronghold_maa/tests/test_stronghold_maa.py 全量通过无回归，且零污染 debug/。"""
    sub_cache_dir = tmp_path / "pytest_cache"
    with preserve_stronghold_debug_dir(MAA_ROOT / "debug"):
        res = run_pytest_subprocess(
            MAA_ROOT / "tests" / "test_stronghold_maa.py",
            cwd=MAA_ROOT,
            timeout=180.0,
            basetemp=tmp_path / "bt_stronghold_maa",
            cache_dir=sub_cache_dir,
        )
    assert res.returncode == 0, f"test_stronghold_maa.py 回归失败:\n{res.stdout}\n{res.stderr}"
    assert re.search(r"\b[1-9]\d*\s+passed\b", res.stdout), f"未检测到有效 pytest 通过用例:\n{res.stdout}"


def test_t1_f10_02_m2_and_m3_new_unit_test_suites_exist_and_pass(tmp_path: Path) -> None:
    """T1-F10-02: M2 视觉测试 test_vision_2801.py 与 M3 控制器同步测试 test_controller_sync.py 存在且全通过。"""
    sub_cache_dir = tmp_path / "pytest_cache"
    for fname in ("test_vision_2801.py", "test_controller_sync.py"):
        fpath = MAA_ROOT / "tests" / fname
        assert fpath.is_file(), f"缺少里程碑单测文件: {fpath}"
        res = run_pytest_subprocess(
            fpath,
            cwd=MAA_ROOT,
            timeout=120.0,
            basetemp=tmp_path / f"bt_{fpath.stem}",
            cache_dir=sub_cache_dir,
        )
        assert res.returncode == 0, f"{fname} 执行失败:\n{res.stdout}\n{res.stderr}"
        assert re.search(r"\b[1-9]\d*\s+passed\b", res.stdout), f"{fname} 未检测到有效 pytest 通过用例:\n{res.stdout}"


def test_t1_f10_03_e2e_tier1_and_tier2_discoverable_offline(tmp_path: Path) -> None:
    """T1-F10-03: Tier 1 与 Tier 2 共 100 个 E2E 用例可在无模拟器环境下独立发现且 0 错误。"""
    import subprocess

    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-o",
        f"cache_dir={tmp_path / 'pytest_cache'}",
        str(MAA_ROOT / "tests" / "e2e" / "test_e2e_tier1_features.py"),
        str(MAA_ROOT / "tests" / "e2e" / "test_e2e_tier2_boundaries.py"),
    ]
    res = subprocess.run(
        cmd,
        cwd=str(WORKSPACE_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30.0,
    )
    assert res.returncode == 0, f"Tier 1/2 收集失败:\n{res.stdout}\n{res.stderr}"
    assert "100 tests collected" in res.stdout, f"期望收集 100 例，输出:\n{res.stdout}"


def test_t1_f10_04_e2e_cross_layer_closed_loop_smoke(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T1-F10-04: HTTP 服务 + QWebEngineView + POST /api/ai-memory + V7 决策跨层小闭环。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    resp = live_server["client"].post(
        "/api/ai-memory",
        {"patch": {"ocr": {"round": 4, "money": 9, "level": 3}}, "trigger_predict": True},
    )
    assert resp.status_code == 200
    assert resp.json().get("ok") is True
    assert qt_browser.console_errors == []


def test_t1_f10_05_readonly_reference_dirs_untouched(readonly_baseline: dict[str, dict[str, tuple[int, str]]]) -> None:
    """T1-F10-05: 第三方参考目录 third_party/StrongholdAssistant/、third_party/MAA-AutoPick-Release/ 与 stronghold_rl_ai/data/ 零篡改。"""
    assert_readonly_dirs_intact(readonly_baseline)
