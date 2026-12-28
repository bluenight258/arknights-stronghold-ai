"""Tier 3 E2E 跨特性两两组合（Pairwise Interaction）测试套件（T3-01 .. T3-12，共 12 例）。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pytest

from .frame_factory import (
    SceneSpec,
    build_scene_frame_and_boxes,
    make_multiframe_ocr_fn,
    make_roi_ocr_fn,
)
from .harness import (
    MAA_ROOT,
    RL_DATA_DIR,
    FakeScreenDevice,
    ensure_maa_import_paths,
    find_free_port,
    run_cli_subprocess,
    wait_port_closed,
    write_png_file,
)


def test_t3_01_f1_x_f3_desktop_no_torch_and_default_no_avoid_aegir(isolated_root: Path, tmp_path: Path) -> None:
    """T3-01 (F1×F3): 无 PyTorch 桌面端启动并校验 DOM 默认不避开阿戈尔、手动勾选提交不回退及关窗释放端口。"""
    app_py = isolated_root / "desktop_app.py"
    if not app_py.is_file():
        pytest.fail("契约缺失：stronghold_maa/desktop_app.py 尚未合入（M4）")

    port = find_free_port()
    probe = tmp_path / "t3_01_probe.py"
    probe.write_text(
        "import json, sys, requests\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWebEngineWidgets import QWebEngineView\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "import desktop_app\n"
        f"port = {port}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "out = {'stage': 'init'}\n"
        "state = {'tries': 0, 'stage': 0, 'js_busy': False}\n"
        "def _finish(win):\n"
        "    if win is not None:\n"
        "        win.close()\n"
        "    QTimer.singleShot(300, app.quit)\n"
        "def _tick():\n"
        "    state['tries'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if state['tries'] > 80:\n"
        "        out['timeout_stage'] = state['stage']\n"
        "        _finish(wins[0] if wins else None)\n"
        "        return\n"
        "    if not wins:\n"
        "        QTimer.singleShot(120, _tick); return\n"
        "    win = wins[0]\n"
        "    view = win.findChild(QWebEngineView)\n"
        "    if view is None:\n"
        "        QTimer.singleShot(120, _tick); return\n"
        "    if state['stage'] == 0:\n"
        "        try:\n"
        "            out['meta'] = requests.get(f'http://127.0.0.1:{port}/api/meta', timeout=2.0).json()\n"
        "        except Exception:\n"
        "            QTimer.singleShot(120, _tick); return\n"
        "        state['stage'] = 1\n"
        "    if state['stage'] == 1:\n"
        "        if state['js_busy']:\n"
        "            QTimer.singleShot(100, _tick); return\n"
        "        state['js_busy'] = True\n"
        "        js = '''(() => {\n"
        "            const chips = [...document.querySelectorAll('#avoidChips .chip')];\n"
        "            if (chips.length < 10) return JSON.stringify({ready: false});\n"
        "            const initSel = [...document.querySelectorAll('#avoidChips .chip.avoid')].map(e => e.textContent.trim());\n"
        "            const initCnt = (document.getElementById('avoidCount')?.textContent || '').trim();\n"
        "            const aegir = chips.find(e => e.textContent.trim() === '阿戈尔');\n"
        "            if (aegir) aegir.click();\n"
        "            const dryBtn = document.querySelector(\"#modeGrid .mode-opt[data-mode='dry']\");\n"
        "            if (dryBtn) dryBtn.click();\n"
        "            const afterSel = [...document.querySelectorAll('#avoidChips .chip.avoid')].map(e => e.textContent.trim());\n"
        "            const afterCnt = (document.getElementById('avoidCount')?.textContent || '').trim();\n"
        "            const startBtn = document.getElementById('btnStart');\n"
        "            if (startBtn) startBtn.click();\n"
        "            return JSON.stringify({ready: true, initSel, initCnt, afterSel, afterCnt});\n"
        "        })()'''\n"
        "        def _on_dom(raw):\n"
        "            state['js_busy'] = False\n"
        "            try:\n"
        "                d = json.loads(raw) if isinstance(raw, str) else {}\n"
        "            except Exception:\n"
        "                d = {}\n"
        "            if d.get('ready'):\n"
        "                out['dom'] = d\n"
        "                state['stage'] = 2\n"
        "            QTimer.singleShot(120, _tick)\n"
        "        view.page().runJavaScript(js, _on_dom)\n"
        "        return\n"
        "    if state['stage'] == 2:\n"
        "        try:\n"
        "            st = requests.get(f'http://127.0.0.1:{port}/api/status', timeout=2.0).json()\n"
        "            cfg = st.get('config') or {}\n"
        "            if cfg.get('avoid_covenants') == ['阿戈尔']:\n"
        "                out['status_started'] = cfg\n"
        "                requests.post(f'http://127.0.0.1:{port}/api/stop', timeout=2.0)\n"
        "                out['status_stopped'] = requests.get(f'http://127.0.0.1:{port}/api/status', timeout=2.0).json().get('config') or {}\n"
        "                _finish(win)\n"
        "                return\n"
        "        except Exception as e:\n"
        "            out['err'] = str(e)\n"
        "        QTimer.singleShot(120, _tick)\n"
        "QTimer.singleShot(250, _tick)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "rc = desktop_app.main()\n"
        "print('OUT_JSON:' + json.dumps(out, ensure_ascii=False))\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    res = run_cli_subprocess(probe, cwd=isolated_root, tmp_blocker_dir=tmp_path / "no_torch", timeout=30.0)
    assert res.returncode == 0, f"T3-01 桌面端运行失败:\n{res.stdout}\n{res.stderr}"
    line = next((x for x in res.stdout.splitlines() if x.startswith("OUT_JSON:")), "")
    assert line, f"未输出 OUT_JSON:\n{res.stdout}\n{res.stderr}"
    out = json.loads(line.split("OUT_JSON:", 1)[1])
    assert "timeout_stage" not in out, f"T3-01 探针超时: {out}"
    ensure_maa_import_paths()
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS

    meta = out["meta"]
    assert meta["default_avoid"] == []
    onnx_models = [m for m in meta["models"] if not m.get("virtual")]
    assert len(onnx_models) >= 1
    assert all(
        m.get("exists")
        and m.get("name") == "local_e2e.onnx"
        and (m.get("obs_dim"), m.get("num_actions")) == (2119, 56)
        for m in onnx_models
    )
    assert all(m.get("id") in UNIVERSAL_ALPHAARK_IDS for m in meta["models"] if m.get("virtual"))
    dom = out["dom"]
    assert dom["initSel"] == []
    assert dom["initCnt"] == "未禁用任何阵营"
    assert dom["afterSel"] == ["阿戈尔"]
    assert "阿戈尔" in dom["afterCnt"]
    assert out["status_started"]["avoid_covenants"] == ["阿戈尔"]
    assert out["status_stopped"]["avoid_covenants"] == ["阿戈尔"]
    assert wait_port_closed(port)


def test_t3_02_f2_x_f4_dedup_brain_modes_with_2801_strategies(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T3-02 (F2×F4): 去重后脑模式 (onnx/astra/nana)、专精阵营置顶星标与 2.8.01 新策略经 UI 点击启动透传及 teacher 兼容别名校验。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for(
        "document.querySelectorAll('#selStrategy option').length > 16 "
        "&& document.querySelectorAll('#selRuleFocus option').length > 10"
    )
    brains = qt_browser.eval_js("[...document.querySelectorAll('#selBrain option')].map(o => o.value)")
    strats = qt_browser.eval_js("[...document.querySelectorAll('#selStrategy option')].map(o => o.value)")
    assert brains == ["onnx", "astra", "nana"]
    assert "band_kjerag2" in strats and "band_clementia" in strats

    assert qt_browser.click("#modeGrid .mode-opt[data-mode='dry']")
    assert qt_browser.set_value("#selBrain", "astra")
    assert qt_browser.eval_js("getComputedStyle(document.getElementById('fieldRuleFocus')).display !== 'none'") is True
    assert qt_browser.set_value("#selRuleFocus", "谢拉格")
    kjerag2_opt = qt_browser.eval_js(
        "(() => { const opts = [...document.querySelectorAll('#selStrategy option')]; "
        "const idx = opts.findIndex(o => o.value === 'band_kjerag2'); "
        "const firstNonStar = opts.findIndex((o, i) => i > 0 && !o.textContent.includes('⭐')); "
        "return {idx, firstNonStar, text: idx >= 0 ? opts[idx].textContent : ''}; })()"
    )
    assert 1 <= kjerag2_opt["idx"] < kjerag2_opt["firstNonStar"] and "⭐" in kjerag2_opt["text"], (
        f"band_kjerag2 未置顶星标: {kjerag2_opt}"
    )
    assert qt_browser.set_value("#selStrategy", "band_kjerag2")
    assert qt_browser.click("#btnStart")

    cli = live_server["client"]
    deadline = time.monotonic() + 6.0
    cfg: dict[str, Any] = {}
    while time.monotonic() < deadline:
        cfg = cli.get("/api/status").json().get("config") or {}
        if cfg.get("strategy_id") == "band_kjerag2" and cfg.get("brain") == "astra":
            break
        qt_browser.pump_events(80)
    assert cfg.get("brain") == "astra"
    assert cfg.get("focus_faction") == "谢拉格"
    assert cfg.get("model_path") == "astra:谢拉格"
    assert cfg.get("strategy_id") == "band_kjerag2"

    cli.post("/api/stop")
    stop_deadline = time.monotonic() + 5.0
    while time.monotonic() < stop_deadline:
        if cli.get("/api/status").json().get("status") == "idle":
            break
        time.sleep(0.08)

    r_alias = cli.post("/api/start", {"mode": "dry", "brain": "teacher", "strategy_id": "band_clementia"})
    assert r_alias.status_code == 200
    alias_cfg = cli.get("/api/status").json()["config"]
    assert alias_cfg["brain"] == "rule"
    assert alias_cfg["strategy_id"] == "band_clementia"
    cli.post("/api/stop")
    assert qt_browser.console_errors == []


def test_t3_03_f3_x_f5_no_default_avoid_with_out_of_pool_and_new_ops(isolated_root: Path) -> None:
    """T3-03 (F3×F5): 默认不避开阿戈尔 + 商店同现 乌有(出池)/截云(在池)/歌蕾蒂娅(阿戈尔) 精确区分与动作掩码反事实验证。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    spec = SceneSpec(
        round_text="回合 2 休整期",
        shop_items=[(0, "乌有", 3, []), (1, "截云", 3, []), (2, "歌蕾蒂娅", 4, [])],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    brain = ctrl._get_brain("rule", "rule:auto")
    st = ctrl.vision.read_state(None, img, read_shop=True)
    brain.sync_live_state(st)
    ctrl._last_live_state = st
    snap = ctrl.build_ai_memory_snapshot()

    names = [s["ocr_name"] for s in snap["shop"] if s["ocr_name"]]
    assert snap["match"]["avoid_covenants"] == []
    assert "乌有" not in names
    assert "截云" in names and "歌蕾蒂娅" in names
    assert brain.env.shop[0].bought is True
    assert brain.env.shop[2].name == "歌蕾蒂娅"
    aegir_card = next(s for s in snap["shop"] if s["ocr_name"] == "歌蕾蒂娅")
    assert aegir_card["avoid_blocked"] is False

    brain.env.money = 10
    mask_open = brain._apply_avoid_mask(brain.env.action_mask())
    assert bool(mask_open[2]) is True

    brain.set_avoid_covenants(["阿戈尔"])
    mask_avoid = brain._apply_avoid_mask(brain.env.action_mask())
    assert bool(mask_avoid[2]) is False
    snap2 = ctrl.build_ai_memory_snapshot()
    aegir_card2 = next(s for s in snap2["shop"] if s["slot"] == 2)
    assert aegir_card2["avoid_blocked"] is True


def test_t3_04_f4_x_f5_kjerag2_on_m12_with_v7_placement() -> None:
    """T3-04 (F4×F5): band_kjerag2 策略 + m12 无高台地图 + 新旧两代逐格模型真实 ONNX 摆位与动作预测。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES, OnnxStrongholdBrain
    from env import UnitInst

    assert "band_kjerag2" in EXTRA_ACTIVE_STRATEGIES
    brain = OnnxStrongholdBrain(
        brain_mode="onnx",
        model_path=MAA_ROOT / "models" / "kjerag_v7_grid.onnx",
        data_dir=RL_DATA_DIR,
    )
    assert brain.session is not None and brain.is_v7_tile_model is True
    # 原文件名保留 v7_grid，但当前发布的谢拉格权重已经升级为 V8。
    obs_dim = int(brain.session.get_inputs()[0].shape[-1])
    assert obs_dim in (1227, 2119)
    assert brain.model_obs_dim == obs_dim and brain.model_num_actions == 56
    assert brain.is_v8_model == (obs_dim == 2119)

    brain.set_strategy("band_kjerag2")
    brain.set_map("m12")
    assert brain.env.strategy_id == "band_kjerag2"
    assert brain.env.map_data.map_id == "m12"
    assert len(brain.env.map_data.high_tiles) == 0

    brain.env.round_num = 4
    brain.env.board = [
        UnitInst(spec=brain.env.catalog.operators["耶拉"]),
        UnitInst(spec=brain.env.catalog.operators["截云"]),
    ]
    planned = brain.plan_board_deployment("blue_turtle")
    assert len(planned) == 2
    assert {pu.unit.name for pu in planned} == {"耶拉", "截云"}
    assert len({(pu.col, pu.row) for pu in planned}) == 2
    for pu in planned:
        assert pu.facing in ("left", "right", "up", "down")
        tile = brain.env.map_data.tiles.get((pu.col, pu.row))
        assert tile is not None and not tile.is_high

    obs = brain.env.get_obs()
    assert obs.shape == (obs_dim,)
    act, _conf = brain.predict_action()
    assert 0 <= int(act) < 56


def test_t3_05_f5_x_f6_closure_frozen_shop_with_jingjiang_and_ju_filter() -> None:
    """T3-05 (F5×F6): Closure 蓝顶栏 + 冻结蓝罩窄框重读旁路（不误施加红通道增强）识别 镜匠/诗怀雅 并过滤出池 矩。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import OcrBox, StrongholdVision

    spec = SceneSpec(
        theme="closure",
        round_text="回合 4 休整期",
        money_text="13",
        level_roman="III",
        upgrade_cost_text="4",
        frozen=True,
        shop_items=[(0, "镜匠", 2, []), (1, "矩", 3, []), (2, "诗怀雅", 3, [])],
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    geo = StrongholdGeometry(RL_DATA_DIR)

    # 首轮宽条模拟：槽0 镜匠漏识、槽2 诗怀雅低置信("诗坏雅", 0.67<0.85)，迫使进入窄框重读
    wide_boxes: list[OcrBox] = []
    for b in boxes:
        if b.text == "镜匠":
            continue
        if b.text == "诗怀雅":
            wide_boxes.append(OcrBox("诗坏雅", b.x, b.y, b.w, b.h, b.score))
        else:
            wide_boxes.append(b)

    narrow_rereads: list[tuple[int, float]] = []

    def _closure_reread_ocr(cur_img: np.ndarray, rect: Any) -> list[OcrBox]:
        x1, y1 = rect.x, rect.y
        x2, y2 = rect.x + rect.w, rect.y + rect.h
        if rect.h <= 35 and rect.y >= int(cur_img.shape[0] * 0.85):
            crop = cur_img[y1:y2, x1:x2]
            b_minus_r = float(crop[:, :, 0].astype(np.float32).mean() - crop[:, :, 2].astype(np.float32).mean())
            narrow_rereads.append((rect.x, b_minus_r))
            # Closure 主题冻结态不得被红通道二值化擦除，应保留原始蓝罩 B>R 像素特征
            if b_minus_r <= 30.0:
                return []
            return [b for b in boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]
        return [b for b in wide_boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]

    vision = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_closure_reread_ocr)
    st = vision.read_state(None, img, read_shop=True)
    assert st.theme == "closure"
    assert st.frozen is True
    assert st.level == 3 and st.money == 13
    assert len(narrow_rereads) >= 2, f"未触发窄框冻结重读路径: {narrow_rereads}"
    assert all(diff > 30.0 for _, diff in narrow_rereads)
    shop_names = {s: c.name for s, c in st.shop_cards.items()}
    assert shop_names.get(0) == "镜匠" and shop_names.get(2) == "诗怀雅"
    assert 1 not in shop_names

    # 对照组：terminal 主题冻结态窄框重读应施加红通道增强（BGR 三通道等值灰度化）
    term_spec = SceneSpec(
        theme="terminal",
        round_text="回合 4 休整期",
        money_text="13",
        level_roman="III",
        upgrade_cost_text="4",
        frozen=True,
        shop_items=[(0, "镜匠", 2, [])],
    )
    term_img, term_boxes = build_scene_frame_and_boxes(term_spec)
    term_wide = [b for b in term_boxes if b.text != "镜匠"]
    term_channel_diffs: list[int] = []

    def _term_reread_ocr(cur_img: np.ndarray, rect: Any) -> list[OcrBox]:
        x1, y1 = rect.x, rect.y
        x2, y2 = rect.x + rect.w, rect.y + rect.h
        if rect.h <= 35 and rect.y >= int(cur_img.shape[0] * 0.85):
            crop = cur_img[y1:y2, x1:x2]
            max_diff = int(np.max(np.abs(crop[:, :, 0].astype(np.int16) - crop[:, :, 2].astype(np.int16))))
            term_channel_diffs.append(max_diff)
            return [b for b in term_boxes if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]
        return [b for b in term_wide if x1 <= b.cx <= x2 and y1 <= b.cy <= y2]

    term_vision = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_term_reread_ocr)
    st_term = term_vision.read_state(None, term_img, read_shop=True)
    assert st_term.theme == "terminal"
    assert term_channel_diffs and all(d == 0 for d in term_channel_diffs)


def test_t3_06_f6_x_f7_bench_occlusion_filters_slot3_while_slot0_inspected(isolated_root: Path) -> None:
    """T3-06 (F6×F7): 控制器真实执行 inspect_equips 过滤整备#7遮挡的装备#3，仅点击#0触发蓝血条详情栏并避开占用格安全关闭。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(
        SceneSpec(bench_occupied=[7], bench_occlude_equip=True, equip_occupied=[0])
    )
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            bench_occupied=[7],
            bench_occlude_equip=True,
            equip_occupied=[0],
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="坚守盾牌",
            detail_desc_lines=["防御力+220，阻挡+1"],
        )
    )
    control_path = isolated_root / "debug" / "manual_control.json"
    control_path.write_text(
        json.dumps({"pending_commands": [{"cmd": "inspect_equips"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=control_path,
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(
        ctrl.geo,
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )
    assert ctrl.vision.has_detail_panel(before_img) is False
    assert ctrl.vision.has_detail_panel(after_img) is True

    # 占据 EmptyBoardTap 首选格 (4, 0)，校验安全关闭会跳过 (4, 0) 改点合法空闲棋盘区
    ctrl.occupied_board_cells = {(4, 0)}

    def _toggle_detail(_x: int, _y: int, d: FakeScreenDevice) -> None:
        d.current_image = after_img if d.current_image is before_img else before_img

    dev = FakeScreenDevice(current_image=before_img, on_click_cb=_toggle_detail)
    res = ctrl.execute_manual_control(None, dev, {"brain": "rule"})
    assert res["executed"] == ["inspect_equips:1"]

    pt0 = ctrl.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
    pt3 = ctrl.geo.equip_slot_point(3, 1280, 720, shop_expanded=True)
    assert len(dev.clicks) == 2
    assert dev.clicks[0] == (pt0.x, pt0.y)
    assert (pt3.x, pt3.y) not in dev.clicks

    nx40, ny40 = ctrl.geo.expanded.project_norm(4.5, 0.5)
    pt40 = (int(round(nx40 * 1280)), int(round(ny40 * 720)))
    assert dev.clicks[1] != pt40
    nx1, ny1 = dev.clicks[1][0] / 1280.0, dev.clicks[1][1] / 720.0
    assert 0.42 <= nx1 <= 0.78 and 0.16 <= ny1 <= 0.55

    snap = ctrl.build_ai_memory_snapshot()
    eq0 = next(e for e in snap["equip_slots"] if e["slot"] == 0)
    eq3 = next(e for e in snap["equip_slots"] if e["slot"] == 3)
    assert eq0["inspect_status"] == "confirmed" and eq0["inspected_name"] == "坚守盾牌" and eq0["equip_role"] == "tank"
    assert eq3["occluded"] is True and eq3["occupied"] is False


def test_t3_07_f7_x_f8_inspect_before_and_after_updates_overlay(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T3-07 (F7×F8): 二次确认前前端显示黄标 uncertain/uninspected，确认后实时转为 confirmed（含 .ar-rect）。"""
    dbg = live_server["root_dir"] / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec())
    write_png_file(dbg / "last_self_check.png", img)

    snap_before = {
        "ts": 1700000500.1,
        "ocr": {"has_frame": True, "shop_expanded": True},
        "board": {"cells": []},
        "shop": [{"slot": 0, "ocr_name": "诗坏雅", "synced_name": "诗怀雅", "bought": False, "confidence": 0.67, "uncertain": True, "inspect_status": "uninspected", "norm_rect": [0.188, 0.754, 0.109, 0.232]}],
        "equip_slots": [],
        "bench_slots": [],
        "shadow": {},
    }
    (dbg / "ai_memory_state.json").write_text(json.dumps(snap_before, ensure_ascii=False), encoding="utf-8")
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for(
        "Boolean(document.querySelector('#shotOverlay .ar-shop.uncertain')) "
        "&& Boolean(document.querySelector('#shotOverlay .ar-rect.uncertain'))"
    )

    snap_after = {
        "ts": 1700000501.2,
        "ocr": {"has_frame": True, "shop_expanded": True},
        "board": {"cells": []},
        "shop": [{"slot": 0, "ocr_name": "截云", "synced_name": "截云", "bought": False, "confidence": 0.99, "uncertain": False, "inspect_status": "confirmed", "norm_rect": [0.188, 0.754, 0.109, 0.232]}],
        "equip_slots": [],
        "bench_slots": [],
        "shadow": {},
    }
    (dbg / "ai_memory_state.json").write_text(json.dumps(snap_after, ensure_ascii=False), encoding="utf-8")
    qt_browser.wait_for(
        "document.querySelectorAll('#shotOverlay .ar-shop.uncertain').length === 0 "
        "&& document.querySelectorAll('#shotOverlay .ar-rect.uncertain').length === 0 "
        "&& Boolean(document.querySelector('#shotOverlay .ar-rect.confirmed')) "
        "&& document.getElementById('shotOverlay').textContent.includes('截云')"
    )
    has_confirmed = qt_browser.eval_js(
        "Boolean(document.querySelector('#shotOverlay .confirmed, #memShopGrid .confirmed') "
        "|| document.getElementById('shotOverlay').textContent.includes('已确认') "
        "|| document.getElementById('memShopGrid').textContent.includes('已确认'))"
    )
    assert has_confirmed
    assert qt_browser.console_errors == []


def test_t3_08_f8_x_f9_manual_board_edit_updates_overlay_and_roster(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T3-08 (F8×F9): POST /api/ai-memory 修改场上干员星级/朝向后，#shotOverlay(.ar-rect.confirmed) 与局内记录同步刷新。"""
    dbg = live_server["root_dir"] / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec())
    write_png_file(dbg / "last_self_check.png", img)
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")

    resp = live_server["client"].post(
        "/api/ai-memory",
        {"patch": {"ocr": {"round": 5, "money": 8}, "board": [{"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "left"}]}},
    )
    assert resp.status_code == 200

    qt_browser.wait_for("Boolean(document.querySelector('#shotOverlay .ar-rect.confirmed'))", timeout_sec=8.0)
    ov_txt = qt_browser.eval_js("document.getElementById('shotOverlay').textContent")
    assert qt_browser.click("#dtabShadow")
    qt_browser.wait_for("document.getElementById('currentRoster').textContent.includes('镜匠')", timeout_sec=8.0)
    assert "←" in qt_browser.eval_js("document.getElementById('currentRoster').textContent")
    assert "镜匠" in ov_txt and ("★" in ov_txt or "精锐" in ov_txt) and "←" in ov_txt
    assert qt_browser.console_errors == []


def test_t3_09_f4_x_f9_v7_model_repredicts_from_overridden_strategy_and_money(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
) -> None:
    """T3-09 (F4×F9): 隔离 V7 1227/56 模式下通过 POST /api/ai-memory 覆盖策略与资金并触发预测与反事实对比。"""
    v7_root = make_isolated_root(models_mode="subset", subset_models=("kjerag_v7_grid.onnx",))
    srv = live_server_factory(v7_root)
    cli = srv["client"]
    predict_cfg = {"brain": "onnx", "model_path": "models/kjerag_v7_grid.onnx"}
    shop_payload = [
        {"slot": 0, "name": "耶拉", "kind": "operator", "cost": 3, "bought": False},
    ] + [{"slot": s, "name": "", "bought": True} for s in range(1, 6)]

    r0 = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "match": {"strategy_id": "band_kjerag2", "map_id": "m12"},
                "ocr": {"round": 4, "money": 0, "level": 3},
                "shop": shop_payload,
                "shop_replace": True,
            },
            "predict_config": predict_cfg,
            "trigger_predict": True,
        },
    )
    assert r0.status_code == 200
    body0 = r0.json()
    pred0 = body0.get("predicted_action")
    assert pred0 is not None
    assert "ONNX(" in pred0["engine"] and "kjerag_v7_grid.onnx" in pred0["engine"]
    assert pred0["is_v7"] is True and body0["ai_memory"]["is_v7"] is True
    assert pred0["action"] not in range(0, 6)

    resp = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "match": {"strategy_id": "band_kjerag2", "map_id": "m12"},
                "ocr": {"round": 4, "money": 12, "level": 3},
                "shop": shop_payload,
                "shop_replace": True,
            },
            "predict_config": predict_cfg,
            "trigger_predict": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    mem = body["ai_memory"]
    assert mem["match"]["strategy_id"] == "band_kjerag2"
    assert mem["match"]["map_id"] == "m12"
    assert mem["ocr"]["money"] == 12
    assert mem["shadow"]["money"] == 12
    pred = body.get("predicted_action")
    assert pred is not None
    assert "ONNX(" in pred["engine"] and "V7逐格选位" in pred["engine"]
    assert pred["is_v7"] is True and mem["is_v7"] is True
    assert 0 <= pred["action"] < 56
    assert pred["action"] != pred0["action"] and pred["action"] == 0


def test_t3_10_f2_x_f9_auto_next_false_and_override_do_not_clobber_each_other(
    live_server: dict[str, Any],
    qt_browser: Any,
) -> None:
    """T3-10 (F2×F9): 通过 QWebEngineView DOM #memEditorCard 提交记忆覆盖并联动 #chkAutoNext=false 启动互不冲刷。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for(
        "metadataReady "
        "&& document.querySelectorAll('#selStrategy option').length > 16 "
        "&& document.querySelectorAll('#edStrategyId option').length > 16 "
        "&& document.querySelectorAll('#edMapId option').length > 5 "
        "&& Boolean(document.querySelector('#selModel option[value=\"models/local_e2e.onnx\"]'))"
    )

    assert qt_browser.set_value("#selBrain", "onnx")
    assert qt_browser.set_value("#selModel", "models/local_e2e.onnx")
    assert qt_browser.set_value("#chkAutoNext", False)
    assert qt_browser.click("#dtabEditor")
    assert qt_browser.set_value("#edRound", 6)
    assert qt_browser.set_value("#edMoney", 15)
    assert qt_browser.set_value("#edLevel", 3)
    assert qt_browser.set_value("#edStrategyId", "band_kjerag2")
    assert qt_browser.set_value("#edMapId", "m12")
    assert qt_browser.set_value("#edBoardCol", 2)
    assert qt_browser.set_value("#edBoardRow", 1)
    assert qt_browser.set_value("#edBoardName", "镜匠")
    assert qt_browser.set_value("#edBoardElite", True)
    assert qt_browser.set_value("#edBoardFacing", "left")
    assert qt_browser.click("#memEditorCard button[onclick='upsertEditorBoardCell()']")
    assert qt_browser.set_value("#edShop0Name", "烈夏")
    assert qt_browser.set_value("#edShop0Cost", 2)
    assert qt_browser.click("#btnApplyAiMemory")

    qt_browser.wait_for(
        "document.getElementById('memPredictResult').style.display !== 'none' "
        "&& document.getElementById('edMiniBoardGrid').textContent.includes('镜匠')",
        timeout_sec=8.0,
    )
    pred_txt = qt_browser.eval_js("document.getElementById('memPredictResult').textContent")
    board_txt = qt_browser.eval_js("document.getElementById('edMiniBoardGrid').textContent")
    assert "即时决策重算完成" in pred_txt and "ONNX(local_e2e.onnx" in pred_txt
    assert "镜匠" in board_txt and "★" in board_txt and "←" in board_txt
    assert qt_browser.eval_js("document.getElementById('chkAutoNext').checked") is False

    dbg = live_server["root_dir"] / "debug"
    assert (dbg / "ai_memory_state.json").is_file()
    assert (dbg / "memory_override.json").is_file()
    disk_mem = json.loads((dbg / "ai_memory_state.json").read_text(encoding="utf-8"))
    disk_ovr = json.loads((dbg / "memory_override.json").read_text(encoding="utf-8"))
    assert disk_mem["ocr"]["round"] == 6 and disk_mem["ocr"]["money"] == 15 and disk_mem["ocr"]["level"] == 3
    assert disk_mem["match"]["strategy_id"] == "band_kjerag2" and disk_mem["match"]["map_id"] == "m12"
    assert any(c.get("name") == "镜匠" and c.get("col") == 2 and c.get("row") == 1 for c in disk_mem["board"]["cells"])
    assert any(s.get("slot") == 0 and s.get("name") == "烈夏" for s in disk_ovr.get("shop") or [])

    assert qt_browser.click("#tabMain")
    assert qt_browser.click("#modeGrid .mode-opt[data-mode='dry']")
    assert qt_browser.set_value("#selBrain", "nana")
    assert qt_browser.eval_js("document.getElementById('chkAutoNext').checked") is False
    # 保留手工覆盖由独立的重置开关控制，与自动连开无关。
    assert qt_browser.set_value("#chkResetMemoryOnStart", False)
    assert qt_browser.click("#btnStart")

    cli = live_server["client"]
    deadline = time.monotonic() + 6.0
    st: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st = cli.get("/api/status").json()
        cfg = st.get("config") or {}
        if cfg.get("auto_next") is False and cfg.get("brain") == "nana":
            break
        qt_browser.pump_events(80)
    assert st["config"]["auto_next"] is False
    assert st["config"]["reset_memory"] is False
    assert st["config"]["brain"] == "nana"
    assert st["ai_memory"]["ocr"]["round"] == 6
    assert st["ai_memory"]["ocr"]["money"] == 15
    assert any(c.get("name") == "镜匠" for c in st["ai_memory"]["board"]["cells"])
    cli.post("/api/stop")
    assert qt_browser.console_errors == []


def test_t3_11_f1_x_f9_desktop_persists_override_across_close_and_reopen(
    isolated_root: Path,
    make_isolated_root: Callable[..., Path],
    tmp_path: Path,
) -> None:
    """T3-11 (F1×F9): 桌面端跨重启持久化，并验证先扁平后嵌套与先嵌套后扁平热覆盖合并均以最新值为准。"""
    app_py = isolated_root / "desktop_app.py"
    if not app_py.is_file():
        pytest.fail("契约缺失：stronghold_maa/desktop_app.py 尚未合入（M4）")

    p1 = find_free_port()
    s1 = tmp_path / "t3_11_s1.py"
    s1.write_text(
        "import sys, requests\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "import desktop_app\n"
        f"port = {p1}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "tries = {'n': 0}\n"
        "def _tick():\n"
        "    tries['n'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if not wins and tries['n'] < 30:\n"
        "        QTimer.singleShot(150, _tick); return\n"
        "    r_flat = requests.post(f'http://127.0.0.1:{port}/api/ai-memory', json={'round': 8, 'money': 10, 'strategy_id': 'band_kjerag'}, timeout=2.0)\n"
        "    assert r_flat.status_code == 200, r_flat.text\n"
        "    r_nest = requests.post(f'http://127.0.0.1:{port}/api/ai-memory', json={'patch': {'ocr': {'money': 19}, 'match': {'strategy_id': 'band_kjerag2'}}}, timeout=2.0)\n"
        "    assert r_nest.status_code == 200, r_nest.text\n"
        "    if wins: wins[0].close()\n"
        "    QTimer.singleShot(300, app.quit)\n"
        "QTimer.singleShot(300, _tick)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "sys.exit(desktop_app.main())\n",
        encoding="utf-8",
    )
    r1 = run_cli_subprocess(s1, cwd=isolated_root, tmp_blocker_dir=tmp_path / "no_torch_1", timeout=25.0)
    assert r1.returncode == 0, f"首次桌面会话失败:\n{r1.stdout}\n{r1.stderr}"
    assert wait_port_closed(p1)

    p2 = find_free_port()
    s2 = tmp_path / "t3_11_s2.py"
    s2.write_text(
        "import json, sys, requests\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication, QMainWindow\n"
        "import desktop_app\n"
        f"port = {p2}\n"
        "app = QApplication.instance() or QApplication([])\n"
        "tries = {'n': 0}\n"
        "def _tick():\n"
        "    tries['n'] += 1\n"
        "    wins = [w for w in app.topLevelWidgets() if isinstance(w, QMainWindow)]\n"
        "    if not wins and tries['n'] < 30:\n"
        "        QTimer.singleShot(150, _tick); return\n"
        "    mem = requests.get(f'http://127.0.0.1:{port}/api/ai-memory', timeout=2.0).json()\n"
        "    print('MEM_JSON:' + json.dumps(mem, ensure_ascii=False))\n"
        "    if wins: wins[0].close()\n"
        "    QTimer.singleShot(300, app.quit)\n"
        "QTimer.singleShot(300, _tick)\n"
        "sys.argv = ['desktop_app.py', '--port', str(port), '--no-auto-open']\n"
        "sys.exit(desktop_app.main())\n",
        encoding="utf-8",
    )
    r2 = run_cli_subprocess(s2, cwd=isolated_root, tmp_blocker_dir=tmp_path / "no_torch_2", timeout=25.0)
    assert r2.returncode == 0
    mem_line = next(ln for ln in r2.stdout.splitlines() if ln.startswith("MEM_JSON:"))
    mem = json.loads(mem_line.split("MEM_JSON:", 1)[1])
    assert mem["ocr"]["round"] == 8
    assert mem["ocr"]["money"] == 19
    assert mem["match"]["strategy_id"] == "band_kjerag2"

    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from web_ui import StrongholdWebController

    ctrl_after = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
        override_path=isolated_root / "debug" / "memory_override.json",
    )
    loaded = ctrl_after.load_pending_memory_override()
    assert loaded is not None
    assert loaded["ai_memory"]["ocr"]["round"] == 8
    assert loaded["ai_memory"]["ocr"]["money"] == 19
    assert loaded["ai_memory"]["match"]["strategy_id"] == "band_kjerag2"

    # 反向校验：先嵌套后扁平合入，最新扁平键同样胜出
    rev_root = make_isolated_root(models_mode="empty")
    wctrl = StrongholdWebController(root_dir=rev_root)
    ok1, _, _ = wctrl.apply_ai_memory_patch({"patch": {"ocr": {"money": 19, "round": 8}, "match": {"strategy_id": "band_kjerag2"}}})
    ok2, _, _ = wctrl.apply_ai_memory_patch({"money": 25, "strategy_id": "band_clementia"})
    assert ok1 and ok2
    rev_ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=rev_root / "debug" / "preview.png",
        control_path=rev_root / "debug" / "manual_control.json",
        state_path=rev_root / "debug" / "ai_memory_state.json",
        override_path=rev_root / "debug" / "memory_override.json",
    )
    rev_loaded = rev_ctrl.load_pending_memory_override()
    assert rev_loaded is not None
    assert rev_loaded["ai_memory"]["ocr"]["round"] == 8
    assert rev_loaded["ai_memory"]["ocr"]["money"] == 25
    assert rev_loaded["ai_memory"]["match"]["strategy_id"] == "band_clementia"

    # 回归场景 1：携带 None 的部分 patch（及 None 子节）不擦除已有非 None 键
    none_root = make_isolated_root(models_mode="empty")
    nwctrl = StrongholdWebController(root_dir=none_root)
    ok_n1, _, _ = nwctrl.apply_ai_memory_patch({"money": 19, "round": 8, "ocr": {"hp": 20}})
    ok_n2, _, _ = nwctrl.apply_ai_memory_patch({"money": None, "round": 9, "ocr": {"hp": None, "level": 4}, "match": None})
    assert ok_n1 and ok_n2
    none_disk = json.loads((none_root / "debug" / "memory_override.json").read_text(encoding="utf-8"))
    assert none_disk["money"] == 19 and none_disk["round"] == 9
    assert none_disk["ocr"]["hp"] == 20 and none_disk["ocr"]["level"] == 4
    none_ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=none_root / "debug" / "preview.png",
        control_path=none_root / "debug" / "manual_control.json",
        state_path=none_root / "debug" / "ai_memory_state.json",
        override_path=none_root / "debug" / "memory_override.json",
    )
    none_loaded = none_ctrl.load_pending_memory_override()
    assert none_loaded is not None
    assert none_loaded["ai_memory"]["ocr"]["money"] == 19
    assert none_loaded["ai_memory"]["ocr"]["hp"] == 20
    assert none_loaded["ai_memory"]["ocr"]["round"] == 9
    assert none_loaded["ai_memory"]["ocr"]["level"] == 4

    # 回归场景 2：顶层 covenant_layers 覆盖旧 match.layers 后被控制器正常解析并加锁
    cov_root = make_isolated_root(models_mode="empty")
    cwctrl = StrongholdWebController(root_dir=cov_root)
    ok_c1, _, _ = cwctrl.apply_ai_memory_patch({"match": {"layers": {"炎": 3}}, "layers_replace": True})
    ok_c2, _, _ = cwctrl.apply_ai_memory_patch({"covenant_layers": {"谢拉格": 5}})
    assert ok_c1 and ok_c2
    cov_ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=cov_root / "debug" / "preview.png",
        control_path=cov_root / "debug" / "manual_control.json",
        state_path=cov_root / "debug" / "ai_memory_state.json",
        override_path=cov_root / "debug" / "memory_override.json",
    )
    cov_loaded = cov_ctrl.load_pending_memory_override()
    assert cov_loaded is not None
    assert cov_loaded["ai_memory"]["match"]["layers"] == {"谢拉格": 5}
    assert "layers" in cov_loaded["locked_fields"]

    # 回归场景 3：连续未消费局部 unlock 合并去重并保留其余已锁字段，且支持重锁剔除与别名解锁
    ul_root = make_isolated_root(models_mode="empty")
    uwctrl = StrongholdWebController(root_dir=ul_root)
    uctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=ul_root / "debug" / "preview.png",
        control_path=ul_root / "debug" / "manual_control.json",
        state_path=ul_root / "debug" / "ai_memory_state.json",
        override_path=ul_root / "debug" / "memory_override.json",
    )
    uctrl.apply_memory_override({"money": 19, "round": 8, "level": 4, "bench": [{"slot": 0, "name": "镜匠"}]})
    assert set(uctrl._override_locked_fields) >= {"money", "round", "level", "bench"}
    ok_u0, _, _ = uwctrl.apply_ai_memory_patch({"money": 19, "round": 8, "level": 4})
    ok_u1, _, _ = uwctrl.apply_ai_memory_patch({"unlock": "money"})
    ok_u2, _, _ = uwctrl.apply_ai_memory_patch({"unlock": "round_num"})
    assert ok_u0 and ok_u1 and ok_u2
    ul_disk = json.loads((ul_root / "debug" / "memory_override.json").read_text(encoding="utf-8"))
    assert ul_disk["unlock"] == ["money", "round"]
    assert ul_disk["level"] == 4
    ul_loaded = uctrl.load_pending_memory_override()
    assert ul_loaded is not None
    assert "money" not in ul_loaded["locked_fields"] and "round" not in ul_loaded["locked_fields"]
    assert "level" in ul_loaded["locked_fields"] and "bench" in ul_loaded["locked_fields"]

    # 重锁 money 应仅从 pending unlock 中剔除 money，并校验 bench_slots / 顶层扩展别名兼容性
    uwctrl.apply_ai_memory_patch({"unlock": "money"})
    uwctrl.apply_ai_memory_patch({"unlock": "round_num"})
    uwctrl.apply_ai_memory_patch({"money": 25, "remaining_deploy_eff": 2, "upgrade_cost_synced": 4})
    relock_disk = json.loads((ul_root / "debug" / "memory_override.json").read_text(encoding="utf-8"))
    assert relock_disk["unlock"] == ["round"]
    assert relock_disk["money"] == 25
    assert relock_disk["upgrade_cost_synced"] == 4
    uctrl.apply_memory_override({"unlock": ["bench_slots"]})
    assert "bench" not in uctrl._override_locked_fields


def test_t3_12_f6_x_f9_vision_hp_covenant_plus_locked_money_override(isolated_root: Path) -> None:
    """T3-12 (F6×F9): ? 回合经 execute_rest_turn 同步 hp=18 与炎=6 进 brain.env/快照，同时锁定 money/星级/朝向/装备不被冲刷。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    state_path = isolated_root / "debug" / "ai_memory_state.json"
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=state_path,
    )
    brain = ctrl._get_brain("rule", "rule:auto")
    assert hasattr(ctrl, "apply_memory_override")
    ctrl.apply_memory_override({
        "round": 15,
        "money": 19,
        "board": [{"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "left", "equips": ["坚守盾牌"]}],
    })

    spec = SceneSpec(
        round_text="回合 ? 休整期",
        money_text="1",
        hp_value=18,
        covenant_layers={"炎": 6},
    )
    img, boxes = build_scene_frame_and_boxes(spec)
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = ctrl.vision.read_state(None, img, read_shop=True)
    assert getattr(st, "hp", None) == 18
    assert getattr(st, "is_question_round", False) is True
    assert (getattr(st, "covenant_layers", None) or {}).get("炎") == 6

    brain.sync_live_state(st)
    assert brain.env.money == 19

    dev = FakeScreenDevice(current_image=img)
    turn_res = ctrl.execute_rest_turn(None, dev, {"brain": "rule", "dry_run": True, "max_actions_per_round": 1})
    assert dev.clicks == []
    # 预览在独立副本里估算刷新费用，不能把未发送的点击扣到锁定的实机余额上。
    assert turn_res["actions"] == ["刷新商店"]
    assert brain.env.money == 19
    assert turn_res["preview"]["money_after_refresh"] == 19 - brain.env.refresh_cost
    assert brain.env.hp == 18
    assert brain.env.layers.get("炎") == 6

    snap = json.loads(state_path.read_text(encoding="utf-8"))
    assert snap["ocr"]["is_question_round"] is True
    assert snap["ocr"]["hp"] == 18
    assert snap["ocr"]["money"] == snap["shadow"]["money"] == 19
    assert snap["preview"] == turn_res["preview"]
    assert snap["match"]["layers"].get("炎") == 6
    cell = next(c for c in snap["board"]["cells"] if c["col"] == 2 and c["row"] == 1)
    assert cell["name"] == "镜匠" and cell["elite"] is True and cell["facing"] == "left" and cell["equips"] == ["坚守盾牌"]
