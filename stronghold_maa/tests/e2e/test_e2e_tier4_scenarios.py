"""Tier 4 E2E 真实用户端到端挂机场景测试套件（T4-01 .. T4-06，共 6 例）。"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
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
    diff_tree_snapshots,
    ensure_maa_import_paths,
    find_free_port,
    preserve_stronghold_debug_dir,
    run_cli_subprocess,
    run_pytest_subprocess,
    snapshot_tree_hashes,
    wait_port_closed,
    write_png_file,
)


def test_t4_01_first_launch_out_of_box_desktop_defaults_and_shutdown(isolated_root: Path, tmp_path: Path) -> None:
    """T4-01: 首次开箱即用——无 PyTorch 桌面端启动、DOM 默认配置校验与安全关窗。"""
    app_py = isolated_root / "desktop_app.py"
    if not app_py.is_file():
        pytest.fail("契约缺失：stronghold_maa/desktop_app.py 尚未合入（M4）")

    port = find_free_port()
    probe = tmp_path / "t4_01_out_of_box.py"
    probe.write_text(
        "import json, sys, requests\n"
        "from PySide6.QtCore import QEventLoop, QTimer\n"
        "from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineScript\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "from PySide6.QtWebEngineWidgets import QWebEngineView\n"
        "import desktop_app\n"
        f"port = {port}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "err_hook = QWebEngineScript()\n"
        "err_hook.setName('t401_err_hook')\n"
        "err_hook.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)\n"
        "err_hook.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)\n"
        "err_hook.setRunsOnSubFrames(True)\n"
        "err_hook.setSourceCode(\n"
        "    \"window.__t401_errors = [];\"\n"
        "    \"window.addEventListener('error', function(ev) { window.__t401_errors.push(String((ev && (ev.message || ev.error)) || 'error')); });\"\n"
        "    \"window.addEventListener('unhandledrejection', function(ev) { window.__t401_errors.push(String((ev && ev.reason) || 'rejection')); });\"\n"
        "    \"const __origErr = console.error;\"\n"
        "    \"console.error = function(...args) { window.__t401_errors.push(args.map(a => String(a)).join(' ')); return __origErr.apply(console, args); };\"\n"
        ")\n"
        "QWebEngineProfile.defaultProfile().scripts().insert(err_hook)\n"
        "res = {}\n"
        "tries = {'n': 0}\n"
        "def _eval_js(view, js):\n"
        "    lp = QEventLoop(); holder = [None]\n"
        "    wrapped = '(() => { try { return JSON.stringify({ok:true, v:(' + js + ')}); } catch (e) { return JSON.stringify({ok:false, err:String(e)}); } })()'\n"
        "    view.page().runJavaScript(wrapped, lambda v: (holder.__setitem__(0, v), lp.quit()))\n"
        "    QTimer.singleShot(3000, lp.quit); lp.exec()\n"
        "    raw = holder[0]\n"
        "    if isinstance(raw, str):\n"
        "        try:\n"
        "            parsed = json.loads(raw)\n"
        "            if isinstance(parsed, dict) and 'ok' in parsed:\n"
        "                return parsed.get('v') if parsed['ok'] else None\n"
        "        except Exception:\n"
        "            pass\n"
        "    return raw\n"
        "def _tick():\n"
        "    tries['n'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if not wins:\n"
        "        if tries['n'] < 40:\n"
        "            QTimer.singleShot(150, _tick)\n"
        "        else:\n"
        "            res['error'] = 'no_main_window'\n"
        "            app.quit()\n"
        "        return\n"
        "    view = wins[0].findChild(QWebEngineView)\n"
        "    if view is None:\n"
        "        if tries['n'] < 40:\n"
        "            QTimer.singleShot(150, _tick)\n"
        "        else:\n"
        "            res['error'] = 'no_webview'\n"
        "            wins[0].close()\n"
        "            QTimer.singleShot(300, app.quit)\n"
        "        return\n"
        "    ready = _eval_js(view, \"document.querySelectorAll('#avoidChips .chip').length === 10 && document.querySelectorAll('#selBrain option').length === 3\")\n"
        "    if not ready:\n"
        "        if tries['n'] < 40:\n"
        "            QTimer.singleShot(150, _tick)\n"
        "            return\n"
        "        res['error'] = 'dom_not_ready'\n"
        "    res['meta'] = requests.get(f'http://127.0.0.1:{port}/api/meta', timeout=2.0).json()\n"
        "    res['devices'] = requests.get(f'http://127.0.0.1:{port}/api/devices', timeout=2.0).json()\n"
        "    res['status'] = requests.get(f'http://127.0.0.1:{port}/api/status', timeout=2.0).json()\n"
        "    res['brains'] = _eval_js(view, \"[...document.querySelectorAll('#selBrain option')].map(o=>o.value)\")\n"
        "    res['avoid_chip_count'] = _eval_js(view, \"document.querySelectorAll('#avoidChips .chip').length\")\n"
        "    res['avoid_active'] = _eval_js(view, \"document.querySelectorAll('#avoidChips .chip.avoid').length\")\n"
        "    res['avoid_count_text'] = _eval_js(view, \"(document.getElementById('avoidCount') || {}).textContent || ''\")\n"
        "    res['aegir_chip'] = _eval_js(view, \"(() => { const c = [...document.querySelectorAll('#avoidChips .chip')].find(el => (el.textContent || '').includes('阿戈尔')); return c ? {found: true, avoid: c.classList.contains('avoid')} : {found: false, avoid: false}; })()\")\n"
        "    res['auto_next_checked'] = _eval_js(view, \"Boolean((document.getElementById('chkAutoNext') || {}).checked)\")\n"
        "    res['js_errors'] = _eval_js(view, \"Array.isArray(window.__t401_errors) ? window.__t401_errors : ['hook_missing']\")\n"
        "    wins[0].close()\n"
        "    QTimer.singleShot(300, app.quit)\n"
        "QTimer.singleShot(500, _tick)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "rc = desktop_app.main()\n"
        "print('T401_JSON:' + json.dumps(res, ensure_ascii=False))\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    proc = run_cli_subprocess(probe, cwd=isolated_root, tmp_blocker_dir=tmp_path / "no_torch", timeout=25.0)
    assert proc.returncode == 0, f"T4-01 运行失败:\n{proc.stdout}\n{proc.stderr}"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("T401_JSON:")), "")
    assert line
    data = json.loads(line.split("T401_JSON:", 1)[1])
    assert not data.get("error"), f"T4-01 探针未就绪: {data}"
    assert data.get("js_errors") == [], f"T4-01 页面存在 JS 报错: {data.get('js_errors')}"
    ensure_maa_import_paths()
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS

    assert "adb" in data["devices"] and "win32" in data["devices"]
    assert data["status"]["status"] == "idle"
    onnx_models = [m for m in data["meta"]["models"] if not m.get("virtual")]
    assert len(onnx_models) >= 1
    assert all(
        m.get("exists")
        and m.get("name") == "local_e2e.onnx"
        and (m.get("obs_dim"), m.get("num_actions")) == (2119, 56)
        for m in onnx_models
    )
    assert all(m.get("id") in UNIVERSAL_ALPHAARK_IDS for m in data["meta"]["models"] if m.get("virtual"))
    assert data["meta"]["default_avoid"] == []
    assert data["brains"] == ["onnx", "astra", "nana"]
    assert data["avoid_chip_count"] == 10
    assert data["avoid_active"] == 0
    assert "未禁用任何阵营" in str(data.get("avoid_count_text", ""))
    assert data.get("aegir_chip") == {"found": True, "avoid": False}
    assert data.get("auto_next_checked") is True
    strat_ids = {s["id"] for s in data["meta"]["strategies"]}
    assert {"band_kjerag2", "band_clementia", "band_closeout"}.issubset(strat_ids)
    assert wait_port_closed(port)


def test_t4_02_complex_2801_rest_turn_closure_freeze_m12_and_overlay(
    isolated_root: Path,
    live_server_factory: Any,
    qt_browser: Any,
) -> None:
    """T4-02: 2.8.01 复杂视觉回合全流程（Closure+冻结+新干员+出池过滤+整备遮挡+HP/盟约+m12）。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    spec = SceneSpec(
        theme="closure",
        round_text="回合 5 休整期",
        money_text="14",
        level_roman="IV",
        upgrade_cost_text="5",
        frozen=True,
        hp_value=24,
        covenant_layers={"炎": 9},
        remaining_deploy=2,
        bench_occupied=[7],
        bench_occlude_equip=True,
        equip_occupied=[0],
        shop_items=[
            (0, "截云", 3, []),
            (1, "诗怀雅", 3, []),
            (2, "镜匠", 2, []),
            (3, "乌有", 3, []),
        ],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "last_self_check.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.match_map_id = "m12"
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    dev = FakeScreenDevice(current_image=img)

    ctrl.execute_rest_turn(
        None,
        dev,
        {
            "brain": "onnx",
            "model_path": str(MAA_ROOT / "models" / "kjerag_v7_grid.onnx"),
            "map_id": "m12",
            "dry_run": True,
            "auto_ready": False,
            "max_actions_per_round": 2,
        },
    )
    snap = json.loads((isolated_root / "debug" / "ai_memory_state.json").read_text(encoding="utf-8"))
    shop_names = [s["ocr_name"] for s in snap["shop"] if s["ocr_name"]]
    assert "乌有" not in shop_names
    assert {"截云", "诗怀雅", "镜匠"}.issubset(set(shop_names))
    assert snap["is_v7"] is True
    assert snap["ocr"]["frozen"] is True
    assert snap["ocr"].get("hp") == 24
    assert (snap["ocr"].get("covenant_layers") or {}).get("炎") == 9
    assert snap["ocr"]["round"] == 5 and snap["ocr"]["level"] == 4 and snap["ocr"]["remaining_deploy_raw"] == 2
    # 预览只写入独立计划，实机棋盘和实机可放数均不得被模拟部署改动。
    assert snap["ocr"]["remaining_deploy"] == snap["ocr"]["remaining_deploy_eff"] == 2
    assert snap["preview"]["input_count"] == 0 and not dev.clicks and not dev.swipes
    assert snap["preview"]["actions"] and snap["board"]["live_count"] == 0
    assert snap["match"]["map_id"] == "m12"
    assert not any(c.get("terrain_kind") == "high" for c in snap["board"]["cells"])
    eq0 = next((e for e in snap["equip_slots"] if e["slot"] == 0), None)
    assert eq0 is not None and eq0["visual_occupied"] is True
    eq3 = next((e for e in snap["equip_slots"] if e["slot"] == 3), None)
    assert eq3 is not None and not eq3["visual_occupied"]
    assert eq3["occluded"] is True
    assert eq3["inspect_status"] == "uninspected"

    srv = live_server_factory(isolated_root)
    assert qt_browser.open(srv["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for(
        "document.querySelectorAll('#shotOverlay .ar-shop').length >= 3 "
        "&& document.querySelectorAll('#shotOverlay .ar-rect.occluded').length >= 1",
        timeout_sec=8.0,
    )
    assert qt_browser.click("#dtabShadow")
    qt_browser.wait_for("document.getElementById('memSummaryBar').textContent.includes('已冻结')")
    summary_txt = qt_browser.eval_js("document.getElementById('memSummaryBar').textContent")
    assert "24" in summary_txt
    assert "炎:9" in summary_txt
    assert "m12" in summary_txt
    assert "已冻结" in summary_txt
    assert qt_browser.console_errors == []


def test_t4_03_uncertain_detail_confirm_safe_dismiss_and_ui_sync(
    isolated_root: Path,
    live_server_factory: Any,
    qt_browser: Any,
) -> None:
    """T4-03: 低置信度目标 -> 点击详情栏二次确认 -> EmptyBoardTap 安全关闭 -> 前端实时由黄转绿。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState, ShopSlotReading, StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 3 休整期", shop_items=[(0, "诗坏雅", 3, [])], equip_occupied=[4])
    )
    after_op_img, after_op_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            round_text="回合 3 休整期",
            shop_items=[(0, "诗坏雅", 3, [])],
            equip_occupied=[4],
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="截云",
            detail_lv_text="55",
            detail_badges=["炎", "精准"],
        )
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "last_self_check.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.occupied_board_cells = {(4, 0), (5, 0)}
    ctrl.board_unit_records = {(4, 0): "角峰", (5, 0): "烈夏"}
    ctrl.vision = StrongholdVision(
        ctrl.geo,
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_op_img, after_op_boxes)]),
    )
    assert hasattr(ctrl.vision, "has_detail_panel")
    assert ctrl.vision.has_detail_panel(before_img) is False and ctrl.vision.has_detail_panel(after_op_img) is True

    # 确认前快照落盘
    ctrl._last_live_state = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        shop_cards={0: ShopSlotReading(slot=0, name="诗怀雅", kind="operator", price=3, confidence=0.67)},
        uncertain_shop_slots=[0],
    )
    write_png_file(isolated_root / "debug" / "last_self_check.png", before_img)
    ctrl._save_ai_memory_snapshot(phase="确认前", min_interval=0.0)

    srv = live_server_factory(isolated_root)
    assert qt_browser.open(srv["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("Boolean(document.querySelector('#shotOverlay .ar-shop.uncertain'))")

    dev = FakeScreenDevice(current_image=before_img, on_click_cb=lambda _x, _y, d: setattr(d, "current_image", after_op_img))
    actor = NativeMaaActions(dev, ctrl.geo, 1280, 720, dry_run=False)
    assert hasattr(actor, "dismiss_detail_safe")
    rd = ctrl.inspect_point_via_detail(
        None, dev, actor, ctrl.geo.shop_card_tap(0, 1280, 720), expected_kind="operator", before_image=before_img
    )
    assert rd.name == "截云" and getattr(rd, "elite", None) == 1
    # EmptyBoardTap 避开已被占用的 (4,0),(5,0) 且落在合法安全区
    dismiss_pt = dev.clicks[-1]
    occ_40 = ctrl.geo.board_cell_point(4, 0, 1280, 720, shop_expanded=True)
    occ_50 = ctrl.geo.board_cell_point(5, 0, 1280, 720, shop_expanded=True)
    assert dismiss_pt != (occ_40.x, occ_40.y) and dismiss_pt != (occ_50.x, occ_50.y)
    assert 0.42 <= (dismiss_pt[0] / 1280.0) <= 0.78
    assert 0.16 <= (dismiss_pt[1] / 720.0) <= 0.55

    ctrl._shop_inspect_status[0] = "confirmed"
    ctrl._last_live_state = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        shop_cards={
            0: ShopSlotReading(
                slot=0,
                name="截云",
                kind="operator",
                price=3,
                confidence=1.0,
                inspect_status="confirmed",
            )
        },
        uncertain_shop_slots=[],
    )
    ctrl._save_ai_memory_snapshot(phase="确认后", min_interval=0.0)
    qt_browser.wait_for(
        "document.querySelectorAll('#shotOverlay .ar-shop.uncertain').length === 0 "
        "&& document.querySelectorAll('#shotOverlay .ar-rect.uncertain').length === 0 "
        "&& document.querySelectorAll('#shotOverlay .ar-rect.confirmed').length >= 1 "
        "&& document.querySelectorAll('#shotOverlay .ar-shop.confirmed').length >= 1 "
        "&& document.getElementById('shotOverlay').textContent.includes('截云')"
    )
    assert qt_browser.console_errors == []


def test_t4_04_ai_memory_manual_correction_drives_next_v7_decision(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
    qt_browser: Any,
) -> None:
    """T4-04: AI 记忆全量纠错（资金/策略/场上星级朝向/商店卡）-> 持久化 -> 同回合护盾 -> 驱动下一帧逐格模型决策。"""
    v7_root = make_isolated_root(models_mode="subset", subset_models=("kjerag_v7_grid.onnx",))
    srv = live_server_factory(v7_root)
    dbg = v7_root / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec(round_text="回合 5 休整期"))
    write_png_file(dbg / "last_self_check.png", img)
    cli = srv["client"]

    meta = cli.get("/api/meta").json()
    assert meta["models"] == [], f"默认列表不应暴露旧专精模型: {meta.get('models')}"
    wctrl = srv["controller"]
    kjerag_info = wctrl.inspect_model(v7_root / "models" / "kjerag_v7_grid.onnx")
    assert kjerag_info["exists"] is True and kjerag_info["obs_dim"] in (1227, 2119) and kjerag_info["num_actions"] == 56
    assert wctrl._resolve_allowed_model_rel("models/kjerag_v7_grid.onnx") == "models/kjerag_v7_grid.onnx"
    selection = {"brain": "onnx", "model_path": "models/kjerag_v7_grid.onnx"}

    # 初始误记 state: strategy_id=band_bonus, money=1, refresh_cost=2, (2,1)=普通 陈 朝右, 商店全空/已买（确保不会买卡）
    r_init = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "match": {"strategy_id": "band_bonus"},
                "ocr": {"round": 5, "money": 1, "level": 3, "refresh_cost": 2},
                "board": [{"col": 2, "row": 1, "name": "陈", "elite": False, "facing": "right"}],
                "shop": [{"slot": s, "name": "", "bought": True} for s in range(6)],
                "shop_replace": True,
            },
            "predict_config": selection,
            "trigger_predict": True,
        },
    )
    assert r_init.status_code == 200
    init_pred = r_init.json()["predicted_action"]
    act_before = init_pred["action"]
    assert act_before not in range(0, 6), f"空商店且 money=1 时不应输出买卡动作: {act_before}"
    assert init_pred["is_v7"] is True
    assert "kjerag_v7_grid.onnx" in init_pred["engine"]
    assert f"obs={kjerag_info['obs_dim']}, act=56" in init_pred["engine"]
    assert "V7逐格选位" in init_pred["engine"]

    assert qt_browser.open(srv["base_url"] + "/")
    qt_browser.wait_for(
        "metadataReady "
        "&& document.getElementById('edMiniBoardGrid').textContent.includes('陈') "
        "&& document.querySelectorAll('#edStrategyId option').length > 16 "
        "&& Boolean(document.getElementById('edShop0Name'))"
    )
    qt_browser.eval_js(
        f"(() => {{ availableModels = [{json.dumps(kjerag_info, ensure_ascii=False)}]; "
        "populateModelOptionsForZone(); })()"
    )
    assert qt_browser.set_value("#selModel", "models/kjerag_v7_grid.onnx")
    assert qt_browser.eval_js("selectedBrainConfig().model_path") == "models/kjerag_v7_grid.onnx"
    assert qt_browser.click("#dtabEditor")

    # 通过真实 #memEditorCard DOM 交互提交全量纠错：money=10, band_kjerag2, (2,1)=镜匠★←, shop[0]=初雪(3金)
    assert qt_browser.set_value("#edMoney", 10)
    assert qt_browser.set_value("#edStrategyId", "band_kjerag2")
    assert qt_browser.set_value("#edBoardCol", 2)
    assert qt_browser.set_value("#edBoardRow", 1)
    assert qt_browser.set_value("#edBoardName", "镜匠")
    assert qt_browser.set_value("#edBoardElite", True)
    assert qt_browser.set_value("#edBoardFacing", "left")
    assert qt_browser.eval_js("(() => { upsertEditorBoardCell(); return true; })()") is True
    assert qt_browser.set_value("#edShop0Bought", False)
    assert qt_browser.set_value("#edShop0Name", "初雪")
    assert qt_browser.set_value("#edShop0Cost", 3)
    assert qt_browser.click("#btnApplyAiMemory")

    qt_browser.wait_for(
        "(() => { const p = document.getElementById('memPredictResult'); "
        "const g = document.getElementById('edMiniBoardGrid'); "
        "const txt = g ? g.textContent : ''; "
        "return Boolean(p && p.style.display !== 'none' && p.textContent.includes('买商店卡位#0') "
        "&& txt.includes('镜匠') && txt.includes('★') && txt.includes('←')); })()"
    )
    pred_text = qt_browser.eval_js("document.getElementById('memPredictResult').textContent")
    assert "买商店卡位#0" in pred_text
    assert "ONNX(kjerag_v7_grid.onnx" in pred_text
    assert "V7逐格选位" in pred_text

    # 校验 memory_override.json 与 ai_memory_state.json 持久化字段精确一致
    ovr_path = dbg / "memory_override.json"
    state_path = dbg / "ai_memory_state.json"
    assert ovr_path.is_file() and state_path.is_file()
    ovr_disk = json.loads(ovr_path.read_text(encoding="utf-8"))
    state_disk = json.loads(state_path.read_text(encoding="utf-8"))
    assert ovr_disk["ocr"]["money"] == 10
    assert ovr_disk["match"]["strategy_id"] == "band_kjerag2"
    ovr_cell = next((c for c in ovr_disk["board"] if c.get("col") == 2 and c.get("row") == 1), None)
    assert ovr_cell is not None and ovr_cell["name"] == "镜匠" and ovr_cell["elite"] is True and ovr_cell["facing"] == "left"
    ovr_s0 = next((s for s in ovr_disk["shop"] if s.get("slot") == 0), None)
    assert ovr_s0 is not None and ovr_s0["name"] == "初雪" and ovr_s0["bought"] is False

    assert state_disk["is_v7"] is True
    assert state_disk["ocr"]["money"] == 10
    assert state_disk["shadow"]["money"] == 10
    assert state_disk["match"]["strategy_id"] == "band_kjerag2"
    st_cell = next((c for c in state_disk["board"]["cells"] if c.get("col") == 2 and c.get("row") == 1), None)
    assert st_cell is not None and st_cell["name"] == "镜匠" and st_cell["elite"] is True and st_cell["facing"] == "left"
    st_s0 = next((s for s in state_disk["shop"] if s.get("slot") == 0), None)
    assert st_s0 is not None and st_s0["name"] == "初雪" and st_s0["bought"] is False

    # 同回合旧 OCR 防冲刷验证
    ensure_maa_import_paths()
    from agent.vision import LiveScreenState, ShopSlotReading

    shadow_ctrl = srv["controller"]._get_or_create_shadow_controller()
    active_brain = shadow_ctrl._active_brain
    assert active_brain is not None
    stale_st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=5,
        money=1,
        level=1,
        shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", price=3)},
    )
    active_brain.sync_live_state(stale_st)
    shadow_ctrl._reconcile_live_state_with_locks(stale_st, active_brain)
    assert active_brain.env.money == 10
    assert active_brain.env.strategy_id == "band_kjerag2"
    assert any(u.spec.name == "镜匠" and u.elite for u in active_brain.env.board)
    assert active_brain.env.shop[0].name == "初雪" and not active_brain.env.shop[0].bought
    act_shielded, _ = active_brain.predict_action()
    assert act_shielded == 0

    # 同一份记忆和模型，原始决策保留购买结果。只有规则辅助会屏蔽指定阵营。
    selection = {"brain": "onnx", "model_path": "models/kjerag_v7_grid.onnx"}
    correction = {"match": {"avoid_covenants": ["谢拉格"]}}
    raw = cli.post("/api/ai-memory", {
        "patch": correction, "trigger_predict": True,
        "predict_config": {**selection, "decision_mode": "model"},
    })
    assert raw.status_code == 200
    assert raw.json()["predicted_action"]["decision_mode"] == "model"
    assert raw.json()["predicted_action"]["action"] == 0

    r_cf = cli.post(
        "/api/ai-memory",
        {
            "patch": correction,
            "predict_config": {**selection, "decision_mode": "assisted"},
            "trigger_predict": True,
        },
    )
    assert r_cf.status_code == 200
    cf_pred = r_cf.json()["predicted_action"]
    assert cf_pred["decision_mode"] == "assisted"
    assert cf_pred["action"] != 0, f"禁用谢拉格后动作应立刻脱离买卡 0: {cf_pred}"
    assert qt_browser.console_errors == []


def test_t4_05_opening_ban_plus_2801_strategy_pick_and_v7_route(isolated_root: Path) -> None:
    """T4-05: 开局 Ban 5 阵营 + 2/3 选择策略(band_kjerag2/band_clementia) + V7 多阵营/2801 路由。"""
    ensure_maa_import_paths()
    from agent.geometry import PixelRect  # noqa: F401
    from agent.main import EXTENDED_SPECIALIST_MODEL_CANDIDATES, StrongholdAgentController
    from agent.vision import OcrBox, StrongholdVision

    ban_img, _ = build_scene_frame_and_boxes(SceneSpec(round_text=""))
    ban_boxes = [
        OcrBox("本局禁用盟约", 460, 40, 260, 32),
        OcrBox("炎 维多利亚 莱塔尼亚 萨尔贡 伊比利亚", 360, 240, 560, 40),
    ]
    strat_img, _ = build_scene_frame_and_boxes(SceneSpec(round_text=""))
    strat_boxes = [
        OcrBox("2/3选择策略", 460, 20, 220, 30),
        OcrBox("不融信念", 240, 260, 140, 32),
        OcrBox("崇高牺牲", 580, 260, 140, 32),
        OcrBox("众志合一", 920, 260, 140, 32),
        OcrBox("确认选择", 1040, 640, 140, 36),
    ]
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(ban_boxes))
    hit_ban, b_core, _ = ctrl.detect_and_store_bans(None, ban_img, force=True)
    assert hit_ban and b_core == {"炎", "维多利亚", "莱塔尼亚", "萨尔贡", "伊比利亚"}

    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(strat_boxes))
    dev = FakeScreenDevice(current_image=strat_img)
    picked = ctrl.execute_pick_strategy(
        None,
        dev,
        {
            "brain": "onnx",
            "model_path": str(MAA_ROOT / "models" / "kjerag_v7_grid.onnx"),
            "focus_faction": "谢拉格",
            "strategy_id": "auto",
            "avoid_covenants": [],
            "dry_run": True,
        },
    )
    assert picked["picked"] in ("band_kjerag2", "band_amiya", "band_clementia")

    # 1) 验证阿戈尔专精场景真实选中 band_clementia（使用独立控制器保证首轮尝试）
    ctrl_aegir = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview_aegir.png",
        control_path=isolated_root / "debug" / "manual_aegir.json",
        state_path=isolated_root / "debug" / "state_aegir.json",
    )
    ctrl_aegir.match_banned_core = b_core
    ctrl_aegir.vision = StrongholdVision(ctrl_aegir.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(strat_boxes))
    picked_aegir = ctrl_aegir.execute_pick_strategy(
        None,
        FakeScreenDevice(current_image=strat_img),
        {
            "brain": "rule",
            "focus_faction": "阿戈尔",
            "strategy_id": "auto",
            "avoid_covenants": [],
            "dry_run": True,
        },
    )
    assert picked_aegir["picked"] == "band_clementia"

    # 2) 验证 Ban/避开乌萨斯与卡西米尔后切换至 kjerag_v7_grid.onnx，以及全 Ban 回退 models/best.onnx
    ctrl.match_banned_core = b_core
    routed, fac = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        avoid_covenants=[],
    )
    assert fac not in b_core and routed.endswith(".onnx")

    routed_kjerag, fac_kjerag = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        avoid_covenants=["乌萨斯", "卡西米尔"],
    )
    assert fac_kjerag == "谢拉格" and Path(routed_kjerag).name == "kjerag_v7_grid.onnx"

    all_factions = [f for f, _ in EXTENDED_SPECIALIST_MODEL_CANDIDATES]
    routed_fb, fac_fb = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        avoid_covenants=all_factions,
    )
    assert routed_fb == "models/best.onnx" and fac_fb is None

    # 3) 在独立 isolated_root 下验证 *_v7_2801.onnx 优先于 *_v7_grid.onnx（绝不写仓库 models/）
    route_models = isolated_root / "route_2801_models"
    route_models.mkdir(parents=True, exist_ok=True)
    (route_models / "kjerag_v7_grid.onnx").write_bytes(b"grid")
    (route_models / "kjerag_v7_2801.onnx").write_bytes(b"2801")
    ctrl_route = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview_r.png",
        control_path=isolated_root / "debug" / "manual_r.json",
        state_path=isolated_root / "debug" / "state_r.json",
    )
    ctrl_route.match_banned_core = {"乌萨斯", "萨尔贡", "卡西米尔"}
    routed_2801, fac_2801 = ctrl_route.resolve_specialist_model_path(
        "models/best.onnx",
        models_dir=route_models,
        avoid_covenants=[],
    )
    assert fac_2801 == "谢拉格" and Path(routed_2801).name == "kjerag_v7_2801.onnx"


def test_t4_06_full_regression_and_readonly_zero_pollution(
    readonly_baseline: dict[str, dict[str, tuple[int, str]]],
    stronghold_debug_baseline: dict[str, tuple[int, str]],
    tmp_path: Path,
) -> None:
    """T4-06: 校验 E2E 与单测全量回归期间 stronghold_maa/debug/ 零污染、只读目录零修改与四层 E2E 及工作台测试的收集。"""
    # 1) 先校验 E2E 夹具与前置用例本身未污染仓库工作区 stronghold_maa/debug/ 与只读目录
    dbg_dir = MAA_ROOT / "debug"
    before_unit_dbg = snapshot_tree_hashes(dbg_dir, ignore_names=("__pycache__", ".pytest_cache", "maafw.log"))
    assert diff_tree_snapshots(stronghold_debug_baseline, before_unit_dbg) == {
        "added": [],
        "removed": [],
        "modified": [],
    }, "E2E 用例执行期间污染了仓库 stronghold_maa/debug/"
    assert_readonly_dirs_intact(readonly_baseline)

    # 2) 运行前备份 stronghold_maa/debug/（除共用 maafw.log），确保运行 test_stronghold_maa.py 后零污染恢复
    sub_cache_dir = tmp_path / "pytest_cache"
    with preserve_stronghold_debug_dir(dbg_dir):
        res_old = run_pytest_subprocess(
            MAA_ROOT / "tests" / "test_stronghold_maa.py",
            cwd=MAA_ROOT,
            timeout=180.0,
            basetemp=tmp_path / "bt_stronghold_maa",
            cache_dir=sub_cache_dir,
        )
        assert res_old.returncode == 0, f"test_stronghold_maa.py 回归失败:\n{res_old.stdout}\n{res_old.stderr}"
        assert re.search(r"\b[1-9]\d*\s+passed\b", res_old.stdout), f"test_stronghold_maa.py 未产生有效 passed:\n{res_old.stdout}"

        for m_test in ("test_vision_2801.py", "test_controller_sync.py"):
            tp = MAA_ROOT / "tests" / m_test
            assert tp.is_file(), f"缺少新单测文件: {tp}"
            r_m = run_pytest_subprocess(
                tp,
                cwd=MAA_ROOT,
                timeout=60.0,
                basetemp=tmp_path / f"bt_{tp.stem}",
                cache_dir=sub_cache_dir,
            )
            assert r_m.returncode == 0, f"{m_test} 失败:\n{r_m.stdout}\n{r_m.stderr}"
            assert re.search(r"\b[1-9]\d*\s+passed\b", r_m.stdout), f"{m_test} 未产生有效 passed:\n{r_m.stdout}"

        col = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-o",
                f"cache_dir={sub_cache_dir}",
                str(MAA_ROOT / "tests" / "e2e"),
            ],
            cwd=str(WORKSPACE_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30.0,
        )
        assert col.returncode == 0, f"E2E 收集异常:\n{col.stdout}\n{col.stderr}"

        # 单独核对各层基线，新增工作台或其他测试不能掩盖原有用例丢失。
        for tier, count in enumerate((50, 50, 12, 6), start=1):
            cases = [line for line in col.stdout.splitlines() if f"test_e2e_tier{tier}_" in line and "::" in line]
            assert len(cases) >= count, f"Tier {tier} 收集到 {len(cases)} 个用例，至少需要 {count} 个"
        assert col.stdout.count("test_workbench.py::") >= 4

    # 3) 全部回归完成后再次确认 stronghold_maa/debug/ 与第三方只读目录及 2.8.01 数据目录零修改
    after_unit_dbg = snapshot_tree_hashes(dbg_dir, ignore_names=("__pycache__", ".pytest_cache", "maafw.log"))
    assert diff_tree_snapshots(stronghold_debug_baseline, after_unit_dbg) == {
        "added": [],
        "removed": [],
        "modified": [],
    }, "T4-06 执行结束后 stronghold_maa/debug/ 未完全还原"
    assert_readonly_dirs_intact(readonly_baseline)
