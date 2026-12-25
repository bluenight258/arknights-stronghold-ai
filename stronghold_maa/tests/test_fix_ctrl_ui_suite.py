"""CTRL-1 ~ CTRL-13 控制台、启动器、悬浮窗、前端 JS 与 interface.json 专项回归测试。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

import desktop_app
import run_live
import web_ui


def _run_node(script: str) -> dict:
    node = shutil.which("node") or shutil.which("node.exe")
    assert node, "需要本机 Node.js 运行前端 JS 回归测试"
    proc = subprocess.run(
        [node, "-e", script],
        cwd=str(MAA_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20.0,
    )
    assert proc.returncode == 0, f"Node 脚本执行失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# CTRL-1: editor.js 仅提交相对基线被修改的标量/对局字段
# ---------------------------------------------------------------------------
def test_ctrl1_editor_only_submits_dirty_scalar_fields() -> None:
    editor_path = (MAA_ROOT / "ui" / "editor.js").as_posix()
    state_path = (MAA_ROOT / "ui" / "state.js").as_posix()
    js = f"""
const fs = require("fs");
const vm = require("vm");

const elements = Object.create(null);
function makeEl(id, tag = "INPUT", value = "", checked = false) {{
  const el = {{
    id, tagName: tag, value, checked, innerHTML: "", textContent: "",
    style: {{}}, dataset: {{}}, children: [], options: [],
    listeners: Object.create(null),
    addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }},
    dispatchEvent(type, target) {{ (this.listeners[type] || []).forEach(fn => fn({{ target: target || this }})); }},
  }};
  elements[id] = el;
  return el;
}}

[
  "edRound", "edMoney", "edLevel", "edHp", "edDeployCap",
  "edUpgradeCost", "edRefreshCost", "edFreeRefreshes",
  "edStrategyId", "edMapId", "selMap", "edLayers",
  "edBenchInput", "edEquipInput", "edBoardCol", "edBoardRow",
  "edBoardName", "edBoardFacing", "edBoardEquips",
  "edShopGrid", "memEditorCard", "memEditorDirtyTag", "memPredictResult",
  "edBoardList", "edMiniBoardGrid", "edBoardInspector", "edLayerQuickBar",
  "edVisualBenchGrid", "edVisualEquipGrid", "edVisualPicker", "edTargetPill",
  "kpiAction",
].forEach(id => makeEl(id, id.startsWith("sel") || id === "edStrategyId" || id === "edMapId" ? "SELECT" : "INPUT"));
makeEl("edFrozen", "INPUT", "", false);
makeEl("edBoardElite", "INPUT", "", false);
makeEl("edShopReplace", "INPUT", "", false);
makeEl("chkResetMemoryOnStart", "INPUT", "", false);
for (let s = 0; s < 6; s++) {{
  makeEl(`edShop${{s}}Name`);
  makeEl(`edShop${{s}}Cost`);
  makeEl(`edShop${{s}}Bought`, "INPUT", "", false);
  makeEl(`edShop${{s}}Preview`, "DIV");
  makeEl(`edShopCard${{s}}`, "DIV");
}}

const postedBodies = [];
const sandbox = {{
  console,
  document: {{
    getElementById: id => elements[id] || null,
    querySelector: () => null,
    querySelectorAll: () => [],
    body: {{ appendChild() {{}} }},
  }},
  syncCustomSelect() {{}},
  selectedBrainConfig() {{ return {{ brain: "onnx", model_path: "alphaark" }}; }},
  renderAiMemory() {{}},
  getMapMeta() {{ return {{ id: "m01", cells: [], terrain: {{}}, routes: [] }}; }},
  buildMapTerrainInfo() {{ return {{ cells: [] }}; }},
  renderAvatarHtml() {{ return ""; }},
  fetch: async (_url, opts) => {{
    postedBodies.push(JSON.parse(opts.body));
    return {{ ok: true, status: 200, json: async () => ({{ ok: true, ai_memory: {{ ts: Date.now() }} }}) }};
  }},
}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(state_path)}, "utf8"), sandbox);
vm.runInContext(fs.readFileSync({json.dumps(editor_path)}, "utf8"), sandbox);

(async () => {{
  sandbox.latestAiMemory = {{
    ocr: {{
      round: 5, money: 14, level: 3, hp: 20,
      upgrade_cost_synced: 4, refresh_cost: 1, free_refreshes: 0, frozen: false,
    }},
    shadow: {{ deploy_cap: 8 }},
    match: {{ strategy_id: "band_bonus", map_id: "m01", map_locked: true, layers: {{}} }},
    board: {{ cells: [] }},
    bench_slots: [],
    equip_slots: [],
    shop: [],
  }};
  sandbox.loadMemoryToEditor(false);

  // 1) 仅修改 1 个棋盘格，不应提交 money 等 10 个标量/对局字段
  sandbox.setEdBoardUnitAt(1, 2, "能天使");
  await sandbox.submitMemoryOverride(false);

  // 2) 仅修改 money 与 map_id，只提交这两个改动字段
  elements.edMoney.value = "20";
  elements.memEditorCard.dispatchEvent("input", elements.edMoney);
  elements.edMapId.value = "m04";
  elements.memEditorCard.dispatchEvent("change", elements.edMapId);
  await sandbox.submitMemoryOverride(false);

  // 3) 第三次仅改备战席，已提交的新基线 money/map_id 不再重复提交
  elements.edBenchInput.value = "0:芬";
  elements.memEditorCard.dispatchEvent("input", elements.edBenchInput);
  await sandbox.submitMemoryOverride(false);

  console.log(JSON.stringify({{
    first: postedBodies[0].patch,
    second: postedBodies[1].patch,
    third: postedBodies[2].patch,
  }}));
}})();
"""
    res = _run_node(js)
    assert "board" in res["first"]
    assert "ocr" not in res["first"], f"局部改棋盘不应提交 ocr 标量：{res['first']}"
    assert "match" not in res["first"], f"局部改棋盘不应提交 match 字段：{res['first']}"
    assert res["second"] == {"ocr": {"money": 20}, "match": {"map_id": "m04"}}
    assert "bench" in res["third"]
    assert "ocr" not in res["third"]
    assert "match" not in res["third"]


# ---------------------------------------------------------------------------
# CTRL-2: interface.json 6 个选项使用 attach 在 override_pipeline() 下互不冲突
# ---------------------------------------------------------------------------
def test_ctrl2_interface_json_override_pipeline_preserves_all_options() -> None:
    from maa.resource import Resource

    iface = json.loads((MAA_ROOT / "interface.json").read_text(encoding="utf-8"))
    res = Resource()
    assert res.post_bundle(str(MAA_ROOT / "resource" / "base")).wait().succeeded

    selected = {
        "决策大脑": "gpt6.3Astra规则脚本",
        "ONNX 决策模式": "规则辅助",
        "买卖牌操作模式": "纯触控拖拽模式（点击刷新 / 拖拽出售）",
        "执行模式": "演练预览模式（仅识图与打印操作，不触控）",
        "自动点击准备就绪": "关闭（摆完阵等待手动开打）",
        "信息来源": "Node.js 抓包（实验，异常回退视觉）",
    }
    for opt_name, case_name in selected.items():
        case = next(c for c in iface["option"][opt_name]["cases"] if c["name"] == case_name)
        assert res.override_pipeline(case["pipeline_override"])

    rest_node = res.get_node_data("Stronghold_ExecuteRestTurn")
    rest_cap = rest_node["action"]["param"]["custom_action_param"]
    rest_attach = rest_node["attach"]
    assert rest_cap["auto_recover"] is True
    assert rest_attach == {
        "brain": "astra",
        "model_path": "astra:auto",
        "decision_mode": "assisted",
        "prefer_hotkeys": False,
        "dry_run": True,
        "auto_ready": False,
        "info_source": "packet",
    }

    single_node = res.get_node_data("Stronghold_ExecuteSingleTurn")
    single_cap = single_node["action"]["param"]["custom_action_param"]
    single_attach = single_node["attach"]
    assert single_cap["auto_ready"] is False
    assert single_attach == {
        "brain": "astra",
        "model_path": "astra:auto",
        "auto_ready": False,
        "decision_mode": "assisted",
        "prefer_hotkeys": False,
        "dry_run": True,
        "info_source": "packet",
    }

    # run_live._resolve_action_param 合并基础 custom_action_param 与 attach
    fake_ctx = SimpleNamespace(get_node_data=res.get_node_data)
    fake_argv = SimpleNamespace(
        node_name="Stronghold_ExecuteRestTurn",
        custom_action_param=json.dumps(rest_cap),
    )
    merged = run_live._resolve_action_param(fake_ctx, fake_argv)
    assert merged["auto_recover"] is True
    assert merged["brain"] == "astra"
    assert merged["decision_mode"] == "assisted"
    assert merged["prefer_hotkeys"] is False
    assert merged["dry_run"] is True
    assert merged["auto_ready"] is False
    assert merged["info_source"] == "packet"


# ---------------------------------------------------------------------------
# CTRL-3: web_ui.py per-task Job Object + 优雅停止与 Node 抓包 stop-file
# ---------------------------------------------------------------------------
def test_ctrl3_per_task_job_guard_and_graceful_stop(tmp_path: Path) -> None:
    web = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)
    created_jobs: list[Mock] = []

    def _make_job() -> Mock:
        j = Mock()
        created_jobs.append(j)
        return j

    events: list[str] = []

    class _GracefulProc:
        def __init__(self) -> None:
            self.pid = 42424
            self.stdout = None
            self._exited = threading.Event()

        def poll(self):
            return 0 if self._exited.is_set() else None

        def send_signal(self, sig) -> None:
            events.append(f"sig:{sig}")
            self._exited.set()

        def terminate(self) -> None:
            events.append("terminate")
            self._exited.set()

        def kill(self) -> None:
            events.append("kill")
            self._exited.set()

        def wait(self, timeout: float | None = None) -> int:
            self._exited.wait(timeout=timeout)
            return 0

    # 验证 _signal_node_sidecar_stop 向 Node 会话目录写入 live.stop
    node_tmp = tmp_path / "stronghold-packet"
    sess_dir = node_tmp / "s_999_abc"
    sess_dir.mkdir(parents=True)
    status_file = sess_dir / "live-status.json"
    status_file.write_text(json.dumps({"status": "running"}), encoding="utf-8")
    assert web_ui.StrongholdWebController._signal_node_sidecar_stop(
        started_at=time.time() - 5.0,
        wait_timeout=0.05,
        base_dir=node_tmp,
    ) is True
    assert (sess_dir / "live.stop").is_file()

    # 验证 start_task 分配独立 per-task Job Object，stop_task 优先写 STRONGHOLD_STOP_FILE 优雅停止再关闭 per-task Job
    overlay_job = web._job_guard
    proc = _GracefulProc()
    stop_file_seen: list[bool] = []
    orig_term = proc.terminate

    def _check_stop_file_before_term() -> None:
        stop_file_seen.append(bool(web._task_stop_file and web._task_stop_file.is_file()))
        orig_term()

    proc.terminate = _check_stop_file_before_term  # type: ignore[method-assign]
    with (
        patch.object(web, "_create_task_job_guard", side_effect=_make_job),
        patch("web_ui.subprocess.Popen", return_value=proc),
        patch.object(overlay_job, "close") as overlay_close,
    ):
        ok, msg = web.start_task({"mode": "dry", "brain": "rule"})
        assert ok, msg
        assert len(created_jobs) == 1
        created_jobs[0].bind.assert_called_once_with(proc)
        ok_stop, _ = web.stop_task()
        assert ok_stop
        created_jobs[0].close.assert_called_once()
        overlay_close.assert_not_called()
        assert stop_file_seen == [True]


def test_ctrl3_real_create_no_window_subprocess_graceful_stop_without_terminate(tmp_path: Path) -> None:
    """实测带 CREATE_NO_WINDOW 的真实子进程在 stop_task() 下通过 STRONGHOLD_STOP_FILE 优雅退出，不触发 terminate()。"""
    web = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)
    ready_file = tmp_path / "child_ready.flag"
    cleanup_file = tmp_path / "child_cleanup_done.flag"

    # 真实子进程直接复用 run_live._start_stop_file_watcher，模拟 tasker/packet_bridge 优雅清理后以 0 退出
    child_script = tmp_path / "run_live.py"
    child_script.write_text(
        "import pathlib, sys, threading\n"
        f"sys.path.insert(0, {json.dumps(str(MAA_ROOT))})\n"
        "import run_live\n"
        "stop_ev = threading.Event()\n"
        "done = run_live._start_stop_file_watcher(stop_ev.set)\n"
        f"pathlib.Path({json.dumps(str(ready_file))}).write_text('ready', encoding='utf-8')\n"
        "try:\n"
        "    stop_ev.wait(timeout=15.0)\n"
        "    if stop_ev.is_set():\n"
        f"        pathlib.Path({json.dumps(str(cleanup_file))}).write_text('graceful_ok', encoding='utf-8')\n"
        "finally:\n"
        "    done.set()\n"
        "raise SystemExit(0 if stop_ev.is_set() else 9)\n",
        encoding="utf-8",
    )

    ok_start, msg_start = web.start_task({"mode": "dry", "brain": "rule"})
    assert ok_start, msg_start
    real_proc = web._proc
    assert real_proc is not None

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not ready_file.is_file():
        time.sleep(0.05)
    assert ready_file.is_file(), "真实 CREATE_NO_WINDOW 子进程未就绪"

    terminate_called: list[bool] = []
    orig_terminate = real_proc.terminate

    def _spy_terminate() -> None:
        terminate_called.append(True)
        orig_terminate()

    real_proc.terminate = _spy_terminate  # type: ignore[method-assign]

    t0 = time.monotonic()
    ok_stop, msg_stop = web.stop_task()
    elapsed = time.monotonic() - t0

    assert ok_stop, msg_stop
    assert terminate_called == [], "应通过 STRONGHOLD_STOP_FILE 优雅退出，不应落入 terminate() 硬杀"
    assert cleanup_file.is_file() and cleanup_file.read_text(encoding="utf-8") == "graceful_ok"
    assert real_proc.returncode == 0
    assert elapsed < 1.5, f"优雅停止耗时过长（疑似超时等待）：{elapsed:.3f}s"
    assert web._status == "idle"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object 进程树回收仅适用于 Windows")
def test_ctrl3_real_windows_job_object_reclaims_grandchild_only(tmp_path: Path) -> None:
    """实测 Windows per-task Job Object 关闭时回收子孙进程，但不影响常驻 overlay Job 中的进程。"""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    def _pid_alive(pid: int) -> bool:
        h = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = wintypes.DWORD(0)
            if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return int(code.value) == 259  # STILL_ACTIVE
            return False
        finally:
            k32.CloseHandle(h)

    pid_file = tmp_path / "grandchild.pid"
    parent_code = (
        "import subprocess, sys, time, pathlib\n"
        f"gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({json.dumps(str(pid_file))}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )

    overlay_job = web_ui._WindowsJobGuard()
    task_job = web_ui._WindowsJobGuard()
    overlay_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    parent_proc = subprocess.Popen([sys.executable, "-c", parent_code])
    try:
        overlay_job.bind(overlay_proc)
        task_job.bind(parent_proc)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.is_file():
            time.sleep(0.05)
        assert pid_file.is_file(), "父进程未写出子孙 PID"
        gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _pid_alive(gc_pid), "子孙进程应存活"

        # 仅强杀父进程时子孙会残留，关闭 task_job 后子孙必须被内核回收，而 overlay_proc 仍存活
        parent_proc.terminate()
        parent_proc.wait(timeout=3.0)
        task_job.close()

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and _pid_alive(gc_pid):
            time.sleep(0.05)
        assert not _pid_alive(gc_pid), "关闭 per-task Job Object 后子孙进程仍残留"
        assert overlay_proc.poll() is None, "常驻 overlay Job 内的进程不应受影响"
    finally:
        task_job.close()
        overlay_job.close()
        for p in (parent_proc, overlay_proc):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# CTRL-4: start_task(mode="auto") 不再静默清除用户本会话开启的 pause_before_ready
# ---------------------------------------------------------------------------
def test_ctrl4_pause_before_ready_not_silently_reset(tmp_path: Path) -> None:
    class _DoneProc:
        stdout = iter(())

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    # 场景 1: 用户空闲态在当前会话勾选 pause_before_ready=True 后启动 mode="auto" -> 保留 True
    web = web_ui.StrongholdWebController(root_dir=tmp_path / "s1", reset_memory_on_init=False)
    ok_u, _, st_u = web.update_manual_control({"pause_before_ready": True})
    assert ok_u and st_u["pause_before_ready"] is True
    with patch("web_ui.subprocess.Popen", return_value=_DoneProc()):
        ok_s, msg_s = web.start_task({"mode": "auto", "brain": "rule"})
        assert ok_s, msg_s
    assert web.get_manual_control()["pause_before_ready"] is True
    assert web._current_cfg["pause_before_ready"] is True

    # 场景 2: 前端 payload 显式传入 pause_before_ready=True/False -> 严格遵从
    web2 = web_ui.StrongholdWebController(root_dir=tmp_path / "s2", reset_memory_on_init=False)
    with patch("web_ui.subprocess.Popen", return_value=_DoneProc()):
        assert web2.start_task({"mode": "auto", "brain": "rule", "pause_before_ready": True})[0]
        assert web2.get_manual_control()["pause_before_ready"] is True
        assert web2.start_task({"mode": "auto", "brain": "rule", "pause_before_ready": False})[0]
        assert web2.get_manual_control()["pause_before_ready"] is False

    # 场景 3: 跨进程残留的旧盘面 pause_before_ready=True（本会话未勾选、payload 未传）-> 复位并写显式日志提示
    web3 = web_ui.StrongholdWebController(root_dir=tmp_path / "s3", reset_memory_on_init=False)
    web3._write_manual_control({**web3.get_manual_control(), "pause_before_ready": True})
    with patch("web_ui.subprocess.Popen", return_value=_DoneProc()):
        assert web3.start_task({"mode": "auto", "brain": "rule"})[0]
    assert web3.get_manual_control()["pause_before_ready"] is False
    assert any("已自动复位上次会话残留" in item["text"] for item in web3.get_status()["logs"])


# ---------------------------------------------------------------------------
# CTRL-5: _hydrate_shadow_from_disk_if_newer & apply_ai_memory_patch 裁剪过期旧锁
# ---------------------------------------------------------------------------
def test_ctrl5_shadow_prunes_stale_locks_from_newer_disk_snapshot(tmp_path: Path) -> None:
    web = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)

    # R2 锁定 board / money / round
    ok1, code1, _ = web.apply_ai_memory_patch({
        "patch": {
            "ocr": {"round": 2, "money": 12},
            "board": [{"col": 0, "row": 1, "name": "慕斯", "elite": False, "facing": "right", "equips": []}],
        },
        "trigger_predict": False,
    })
    assert ok1 and code1 == 200
    assert {"board", "money", "round"}.issubset(web._shadow_controller._override_locked_fields)

    # 模拟 run_live.py 推进到 R5 并自动解锁写出新快照（shadow.override_active=False）
    r5_snap = {
        "ts": round(time.time(), 3) + 10.0,
        "phase": "休整期",
        "match": {"map_id": "m01", "map_locked": True, "strategy_id": "band_bonus", "matches_finished": 0, "layers": {}},
        "ocr": {"round": 5, "money": 35, "level": 3, "hp": 18, "is_rest_phase": True, "shop_expanded": True},
        "board": {
            "cells": [
                {"col": 2, "row": 2, "name": "星极", "live_occupied": True, "elite": True, "facing": "left", "equips": []},
            ],
        },
        "bench_slots": [],
        "equip_slots": [],
        "shop": [],
        "shadow": {"round": 5, "money": 35, "level": 3, "hp": 18, "deploy_cap": 8, "override_active": False},
    }
    web.ai_state_file.write_text(json.dumps(r5_snap, ensure_ascii=False), encoding="utf-8")
    # 确保 mtime_ns 推进
    os.utime(web.ai_state_file, ns=(time.time_ns() + 1_000_000_000, time.time_ns() + 1_000_000_000))

    # 此时用户仅切换地图下拉框 -> 不得倒灌 R2 的慕斯与 money=12
    ok2, code2, resp2 = web.apply_ai_memory_patch({"match": {"map_id": "m04"}})
    assert ok2 and code2 == 200
    assert resp2["locked_fields"] == ["map_id"]
    snap2 = resp2["ai_memory"]
    assert snap2["match"]["map_id"] == "m04"
    assert snap2["ocr"]["round"] == 5
    assert snap2["ocr"]["money"] == 35
    names = [c["name"] for c in snap2["board"]["cells"] if c.get("name")]
    assert names == ["星极"]

    # 同样验证显式 override.locked_fields 部分保留场景（只保留 map_id，裁剪其余）
    ok3, _, _ = web.apply_ai_memory_patch({"ocr": {"money": 99}})
    assert ok3 and {"map_id", "money"}.issubset(web._shadow_controller._override_locked_fields)
    r6_snap = {
        **r5_snap,
        "ocr": {**r5_snap["ocr"], "round": 6, "money": 42},
        "shadow": {**r5_snap["shadow"], "round": 6, "money": 42, "override_active": True},
        "override": {"locked_fields": ["map_id"]},
    }
    web.ai_state_file.write_text(json.dumps(r6_snap, ensure_ascii=False), encoding="utf-8")
    os.utime(web.ai_state_file, ns=(time.time_ns() + 2_000_000_000, time.time_ns() + 2_000_000_000))
    ok4, _, resp4 = web.apply_ai_memory_patch({"match": {"strategy_id": "band_amiya"}})
    assert ok4
    assert sorted(resp4["locked_fields"]) == ["map_id", "strategy_id"]
    assert resp4["ai_memory"]["ocr"]["money"] == 42

    # override_active=True 且回合推进（无显式 locked_fields）：仅裁剪回合级锁，保留对局级锁（map_id/strategy_id/deploy_cap）
    ok5, _, _ = web.apply_ai_memory_patch({"ocr": {"money": 88}, "shadow": {"deploy_cap": 9}})
    assert ok5 and {"map_id", "strategy_id", "deploy_cap", "money"}.issubset(web._shadow_controller._override_locked_fields)
    r8_snap = {
        **r5_snap,
        "ocr": {**r5_snap["ocr"], "round": 8, "money": 50},
        "shadow": {**r5_snap["shadow"], "round": 8, "money": 50, "deploy_cap": 8, "override_active": True},
    }
    web.ai_state_file.write_text(json.dumps(r8_snap, ensure_ascii=False), encoding="utf-8")
    os.utime(web.ai_state_file, ns=(time.time_ns() + 3_000_000_000, time.time_ns() + 3_000_000_000))
    ok6, _, resp6 = web.apply_ai_memory_patch({"ocr": {"hp": 15}})
    assert ok6
    assert sorted(resp6["locked_fields"]) == ["deploy_cap", "hp", "map_id", "strategy_id"]
    assert resp6["ai_memory"]["ocr"]["money"] == 50

    # 新对局跃迁（matches_finished 递增）：清空上一局全部旧锁（含对局级锁）
    new_match_snap = {
        **r5_snap,
        "match": {**r5_snap["match"], "map_id": "m01", "strategy_id": "band_bonus", "matches_finished": 1},
        "ocr": {**r5_snap["ocr"], "round": 1, "money": 10, "hp": 20},
        "shadow": {**r5_snap["shadow"], "round": 1, "money": 10, "hp": 20, "deploy_cap": 8, "override_active": True},
    }
    web.ai_state_file.write_text(json.dumps(new_match_snap, ensure_ascii=False), encoding="utf-8")
    os.utime(web.ai_state_file, ns=(time.time_ns() + 4_000_000_000, time.time_ns() + 4_000_000_000))
    ok7, _, resp7 = web.apply_ai_memory_patch({"ocr": {"money": 11}})
    assert ok7
    assert resp7["locked_fields"] == ["money"]
    assert resp7["ai_memory"]["match"]["map_id"] == "m01"
    assert resp7["ai_memory"]["ocr"]["hp"] == 20


# ---------------------------------------------------------------------------
# CTRL-6: run_live.py Node.js 抓包保留 packet_fast 状态与 active_brain 且无原生 _packet_bridge
# ---------------------------------------------------------------------------
def test_ctrl6_node_mode_sets_active_brain_without_native_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import packet_bridge
    from agent.main import StrongholdAgentController
    import maa.tasker

    helper = Mock(is_running=True)
    monkeypatch.setattr(packet_bridge, "PacketBridge", Mock(return_value=helper))
    monkeypatch.setattr(packet_bridge, "probe_node_sidecar", lambda **kw: {"available": True})
    monkeypatch.setattr(run_live, "_discover_targets", lambda: ([], []))
    monkeypatch.setattr(run_live, "_connect_target", lambda *a: ("win32", Mock(), 0))
    monkeypatch.setattr(run_live, "_register_local_resource", lambda core: Mock())
    monkeypatch.setattr(run_live, "cleanup_debug_cache", lambda: {"freed_mb": 0})
    monkeypatch.setattr(run_live, "_CLEANUP_EXIT_REGISTERED", True)

    core = StrongholdAgentController()
    fake_brain = Mock(avoid_covenants=set(), active_engine_name="RuleTeacher")
    monkeypatch.setattr(run_live, "StrongholdAgentController", lambda: core)
    monkeypatch.setattr(core, "_get_brain", Mock(return_value=fake_brain))

    tasker = Mock(inited=True)
    tasker.post_task.side_effect = KeyboardInterrupt
    monkeypatch.setattr(maa.tasker, "Tasker", lambda: tasker)

    rc = run_live.run_task.__wrapped__(
        "advisor",
        perception_mode="packet_fast",
        packet_engine="node",
        packet_source="live://auto",
        brain_mode="rule",
    )
    assert rc == 0
    assert core._perception_mode == "packet_fast"
    assert core._packet_bridge is None
    assert core._active_brain is fake_brain


# ---------------------------------------------------------------------------
# CTRL-7: run_live.py 将 --map / --strategy 透传至 _run_packet_fast_task 与混合 BackgroundPacketBridge
# ---------------------------------------------------------------------------
def test_ctrl7_packet_fast_and_hybrid_receive_explicit_map_and_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.packet_capture as pc
    import agent.packet_fast as pf_mod
    import maa.tasker

    # 1) 非混合 _run_packet_fast_task
    seeded: dict[str, object] = {}

    class _FakePF:
        def __init__(self, source, **kw) -> None:
            self.state = SimpleNamespace(map_id="", strategy_id="")

        def seed_initial_map(self, mid: str, *, force: bool = False) -> None:
            seeded["pf_map"] = (mid, force)
            self.state.map_id = mid

        def seed_initial_strategy(self, sid: str) -> None:
            seeded["pf_strategy"] = sid
            self.state.strategy_id = sid

        def run_check_or_dry(self, **kw) -> dict:
            return {"ok": True, "packet_status": {}, "trace": {}}

    fake_src = Mock()
    monkeypatch.setattr(pc, "create_packet_source", lambda uri: fake_src)
    monkeypatch.setattr(pf_mod, "PacketFastController", _FakePF)

    core1 = SimpleNamespace(match_map_id=None, match_strategy_id=None, geo=Mock(), vision=Mock())
    brain1 = Mock()
    rc1 = run_live._run_packet_fast_task(
        mode="check",
        core=core1,
        brain=brain1,
        packet_source="replay://sample.jsonl",
        prefer_device="auto",
        adb_address="",
        ld_touch="auto",
        prefer_hotkeys=True,
        ui_scale=1.0,
        eff_play_mode="solo",
        map_id="m04",
        strategy_id="band_amiya",
    )
    assert rc1 == 0
    assert seeded["pf_map"] == ("m04", True)
    assert seeded["pf_strategy"] == "band_amiya"
    assert core1.match_map_id == "m04"
    assert core1.match_strategy_id == "band_amiya"
    brain1.set_strategy.assert_called_once_with("band_amiya")

    # 2) 混合 BackgroundPacketBridge：显式 --map 优先于 boot_img 启发式
    bridge_calls: list[tuple] = []

    class _FakeBridge:
        def __init__(self, source, **kw) -> None:
            self.pf = SimpleNamespace(state=SimpleNamespace(map_id="", strategy_id=""))

        def seed_initial_map(self, mid: str, *, force: bool = False) -> None:
            bridge_calls.append(("map", mid, force))

        def seed_initial_strategy(self, sid: str) -> None:
            bridge_calls.append(("strategy", sid))

        def set_screen_size(self, w: int, h: int) -> None:
            bridge_calls.append(("size", w, h))

        def start(self) -> None:
            bridge_calls.append(("start",))

        def close(self) -> None:
            bridge_calls.append(("close",))

    monkeypatch.setattr(pf_mod, "BackgroundPacketBridge", _FakeBridge)
    monkeypatch.setattr(run_live, "_discover_targets", lambda: ([], []))
    fake_ctrl = Mock()
    fake_img = SimpleNamespace(shape=(720, 1280, 3))
    fake_ctrl.post_screencap.return_value.wait.return_value = SimpleNamespace(succeeded=True, get=lambda: fake_img)
    monkeypatch.setattr(run_live, "_connect_target", lambda *a: ("win32", fake_ctrl, 0))
    monkeypatch.setattr(run_live, "_register_local_resource", lambda core: Mock())
    monkeypatch.setattr(run_live, "cleanup_debug_cache", lambda: {"freed_mb": 0})
    monkeypatch.setattr(run_live, "_CLEANUP_EXIT_REGISTERED", True)

    core2 = run_live.StrongholdAgentController()
    core2.vision = Mock(recognize_board_map=Mock(side_effect=AssertionError("显式 --map 时不应被 boot_img 启发式覆盖")))
    brain2 = Mock(avoid_covenants=set(), active_engine_name="RuleTeacher")
    monkeypatch.setattr(run_live, "StrongholdAgentController", lambda: core2)
    monkeypatch.setattr(core2, "_get_brain", Mock(return_value=brain2))

    tasker = Mock(inited=True)
    tasker.post_task.return_value = SimpleNamespace(wait=lambda: None, succeeded=True)
    monkeypatch.setattr(maa.tasker, "Tasker", lambda: tasker)

    rc2 = run_live.run_task.__wrapped__(
        "auto",
        perception_mode="packet_fast",
        packet_source="live://auto",
        brain_mode="rule",
        map_id="m07",
        strategy_id="band_ursus",
    )
    assert rc2 == 0
    assert ("map", "m07", True) in bridge_calls
    assert ("strategy", "band_ursus") in bridge_calls
    assert ("size", 1280, 720) in bridge_calls


# ---------------------------------------------------------------------------
# CTRL-8: web_ui.py 拆锁毫秒响应 + overlay_window.py 后台线程异步轮询
# ---------------------------------------------------------------------------
def test_ctrl8_web_ui_stop_and_manual_control_unblocked_during_slow_predict_and_probe(tmp_path: Path) -> None:
    web = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)

    # 1) apply_ai_memory_patch(trigger_predict=True) 阻塞推理时，stop_task / update_manual_control / get_overlay_state 不受阻
    from agent.onnx_brain import OnnxStrongholdBrain

    entered = threading.Event()
    release = threading.Event()
    real_brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=web.data_dir)
    orig_predict = real_brain.predict_action

    def _slow_predict():
        entered.set()
        release.wait(timeout=5.0)
        return orig_predict()

    real_brain.predict_action = _slow_predict  # type: ignore[method-assign]
    patch_result: list[tuple] = []
    with patch.object(web, "_resolve_predict_brain", return_value=real_brain):
        t_pred = threading.Thread(
            target=lambda: patch_result.append(
                web.apply_ai_memory_patch({"patch": {"ocr": {"money": 15}}, "trigger_predict": True})
            ),
            daemon=True,
        )
        t_pred.start()
        assert entered.wait(timeout=3.0), "预测线程未进入阻塞点"
        try:
            t0 = time.monotonic()
            ok_mc, _, st_mc = web.update_manual_control({"paused": True})
            ok_st, _ = web.stop_task()
            ov_st = web.get_overlay_state()
            elapsed = time.monotonic() - t0
            assert ok_mc and st_mc["paused"] is True
            assert ok_st is True
            assert isinstance(ov_st, dict)
            assert elapsed < 0.25, f"慢推理期间快速控制被主锁阻塞：{elapsed:.3f}s"
        finally:
            release.set()
            t_pred.join(timeout=3.0)
    assert patch_result and patch_result[0][0] is True

    # 2) start_task() 执行慢速 probe_packet_capture 时，update_manual_control / stop_task 同样不受阻
    probe_entered = threading.Event()
    probe_release = threading.Event()

    def _slow_probe(*, force: bool = False) -> dict:
        probe_entered.set()
        probe_release.wait(timeout=5.0)
        return {"ok": True, "capturer_ready": True, "npcap_ready": False, "etw_ready": True}

    start_result: list[tuple] = []
    with patch.object(web, "probe_packet_capture", side_effect=_slow_probe):
        t_start = threading.Thread(
            target=lambda: start_result.append(
                web.start_task({
                    "mode": "auto",
                    "perception_mode": "packet_fast",
                    "packet_source": "live://npcap",
                    "brain": "rule",
                })
            ),
            daemon=True,
        )
        t_start.start()
        assert probe_entered.wait(timeout=3.0)
        try:
            t0 = time.monotonic()
            ok_mc2, _, st_mc2 = web.update_manual_control({"paused": False})
            ok_stop2, _ = web.stop_task()
            elapsed2 = time.monotonic() - t0
            assert ok_mc2 and st_mc2["paused"] is False
            assert ok_stop2 is True
            assert elapsed2 < 0.25, f"慢探针期间控制接口被主锁阻塞：{elapsed2:.3f}s"
        finally:
            probe_release.set()
            t_start.join(timeout=3.0)
    assert start_result and start_result[0][0] is False


def test_ctrl8_overlay_window_polls_in_background_thread_without_blocking_gui(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import overlay_window

    if not overlay_window.overlay_available():
        pytest.skip("当前环境未安装 PySide6")

    from PySide6.QtWidgets import QApplication

    class _SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/overlay-state":
                time.sleep(0.30)
                body = json.dumps({
                    "empty": False,
                    "round": 9,
                    "map_id": "m04",
                    "map_locked": True,
                    "shop_expanded": True,
                    "exusiai_mood": "battle",
                }).encode("utf-8")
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

    class _NoopWin32:
        def enum_windows(self): return []
        def enum_child_windows(self, _p): return []
        def get_client_rect_screen(self, _h): return None
        def is_window(self, _h): return False
        def is_window_visible(self, _h): return False
        def is_iconic(self, _h): return False
        def get_dpi_for_window(self, _h): return 96
        def apply_click_through(self, _h, _e): return True
        def register_hotkey(self, _h, _i, _m, _v): return True
        def unregister_hotkey(self, _h, _i): return True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = int(srv.server_address[1])
    qt_app = QApplication.instance() or QApplication([])
    win = overlay_window.StrongholdOverlayWindow(
        api_base=f"http://127.0.0.1:{port}",
        win32_backend=_NoopWin32(),
        enable_timers=True,
        poll_ms=5000,
        track_ms=5000,
    )
    try:
        # 计时器开启模式下 poll_once() 必须走后台线程立即返回（不阻塞主线程 0.30s）
        t0 = time.monotonic()
        dispatched = win.poll_once()
        dt_ms = (time.monotonic() - t0) * 1000.0
        assert dispatched is True
        assert dt_ms < 100.0, f"poll_once 阻塞主线程 {dt_ms:.1f}ms"

        # 轮询事件循环等待 Qt Signal 将结果送回主线程
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and win.current_state.get("round") != 9:
            qt_app.processEvents()
            time.sleep(0.02)
        assert win.current_state["round"] == 9
        assert win.current_state["map_id"] == "m04"
        assert win.current_state["exusiai_mood"] == "battle"
    finally:
        win.close()
        qt_app.processEvents()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


# ---------------------------------------------------------------------------
# CTRL-9: desktop_app.py --overlay 委托 ctrl.toggle_overlay 且退出调 ctrl.stop_overlay
# ---------------------------------------------------------------------------
def test_ctrl9_desktop_app_overlay_unified_and_shutdown_stops_overlay() -> None:
    fake_ctrl = Mock()
    fake_server = SimpleNamespace(controller=fake_ctrl, shutdown=Mock(), server_close=Mock())
    desktop_app._shutdown_server_safely(fake_server, None)
    fake_ctrl.stop_task.assert_called_once()
    fake_ctrl.stop_overlay.assert_called_once()

    src = (MAA_ROOT / "desktop_app.py").read_text(encoding="utf-8")
    assert 'ctrl.toggle_overlay({"enabled": True}, api_url=api_base)' in src
    assert "ctrl.stop_overlay()" in src
    assert "overlay_mgr = OverlayProcessManager" not in src


# ---------------------------------------------------------------------------
# CTRL-10: models.js syncCoopConfigFromStatus 不把内置预设写进 #inpPacketSource 并同步 packet_engine
# ---------------------------------------------------------------------------
def test_ctrl10_sync_coop_config_handles_packet_presets_and_engine() -> None:
    state_path = (MAA_ROOT / "ui" / "state.js").as_posix()
    advisor_path = (MAA_ROOT / "ui" / "advisor.js").as_posix()
    models_path = (MAA_ROOT / "ui" / "models.js").as_posix()
    js = f"""
const fs = require("fs");
const vm = require("vm");

const elements = Object.create(null);
function makeEl(id, tag = "INPUT") {{
  const el = {{
    id, tagName: tag, value: "", checked: false, hidden: false, disabled: false,
    textContent: "", innerHTML: "", title: "", className: "",
    style: {{}}, dataset: {{}}, options: [],
    classList: {{
      _set: new Set(),
      toggle(k, v) {{ if (v === undefined) {{ this._set.has(k) ? this._set.delete(k) : this._set.add(k); }} else if (v) this._set.add(k); else this._set.delete(k); }},
      add(k) {{ this._set.add(k); }},
      remove(k) {{ this._set.delete(k); }},
      contains(k) {{ return this._set.has(k); }},
    }},
    setAttribute() {{}},
    getAttribute() {{ return ""; }},
    querySelectorAll() {{ return []; }},
    appendChild(child) {{ this.options.push(child); }},
  }};
  elements[id] = el;
  return el;
}}
[
  "inpPacketSource", "packetEngineSwitch", "packetAdvancedFold",
  "packetPresetSwitch", "packetSourceTag", "packetProbeCard",
  "packetProbeBadge", "packetProbeSummary", "btnProbeRefresh", "btnNpcapHelp",
  "selBrain", "selModel", "selStrategy", "selRuleFocus", "selDecisionMode",
  "chkLockStrategy", "lockStrategyLabel", "btnZoneSolo", "btnZoneCoop",
  "lblModelSelect", "modelInfo", "coopModelGrid", "alphaArkInlineCard",
  "coopInlineCard", "coopFallbackChips", "selCoopExtraFallback",
].forEach(id => makeEl(id, id.startsWith("sel") ? "SELECT" : "DIV"));
elements.selBrain.value = "onnx";
elements.selModel.value = "alphaark";

let saveCount = 0;
let toastCount = 0;
const sandbox = {{
  console,
  document: {{
    body: {{ dataset: {{ soloPackage: "false" }}, classList: {{ toggle() {{}}, contains: () => false }} }},
    activeElement: null,
    getElementById: id => elements[id] || null,
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: tag => makeEl("tmp_" + tag, tag.toUpperCase()),
  }},
  localStorage: {{
    getItem: () => null,
    setItem: () => {{ saveCount++; }},
  }},
  syncCustomSelect() {{}},
  syncControls() {{}},
  showToast() {{ toastCount++; }},
  __incToast() {{ toastCount++; }},
  __incSave() {{ saveCount++; }},
}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(state_path)}, "utf8"), sandbox);
vm.runInContext(fs.readFileSync({json.dumps(advisor_path)}, "utf8"), sandbox);
vm.runInContext(fs.readFileSync({json.dumps(models_path)}, "utf8"), sandbox);

// 在 VM 词法作用域内执行，直接访问顶层 let 状态变量
vm.runInContext(`
  showToast = () => {{ __incToast(); }};
  savePerceptionPrefs = () => {{ __incSave(); }};
  saveCoopUiPrefs = () => {{}};
  metadataReady = true;
  availableModels = [{{ id: "alphaark", display_name: "AlphaArk", exists: true }}];
  coopModels = availableModels;

  // 1) 同步内置预设 live://etw + node 引擎 -> 不写入 #inpPacketSource，不触发保存与 toast
  syncCoopConfigFromStatus({{
    mode: "auto",
    play_mode: "solo",
    brain: "onnx",
    model_path: "alphaark",
    perception_mode: "packet_fast",
    packet_engine: "node",
    packet_source: "live://etw",
  }}, true);
  globalThis.__out_r1 = {{
    inp: byId("inpPacketSource").value,
    engine: selectedPacketEngine,
    preset: selectedPacketLiveSource,
  }};

  // 2) 同步自定义离线源 replay://demo.jsonl + native 引擎 -> 写入 #inpPacketSource 并切回 native
  syncCoopConfigFromStatus({{
    mode: "auto",
    play_mode: "solo",
    brain: "onnx",
    model_path: "alphaark",
    perception_mode: "packet_fast",
    packet_engine: "native",
    packet_source: "replay://demo.jsonl",
  }}, true);
  globalThis.__out_r2 = {{
    inp: byId("inpPacketSource").value,
    engine: selectedPacketEngine,
  }};
`, sandbox);
console.log(JSON.stringify({{
  r1: {{ ...sandbox.__out_r1, saveCount, toastCount }},
  r2: sandbox.__out_r2,
}}));
"""
    out = _run_node(js)
    assert out["r1"] == {
        "inp": "",
        "engine": "node",
        "preset": "live://etw",
        "saveCount": 0,
        "toastCount": 0,
    }
    assert out["r2"] == {"inp": "replay://demo.jsonl", "engine": "native"}


# ---------------------------------------------------------------------------
# CTRL-11: web_ui.py start_task 保存 adb_address 与 ld_touch 到 _current_cfg
# ---------------------------------------------------------------------------
def test_ctrl11_start_task_saves_adb_address_and_ld_touch_for_manual_tap(tmp_path: Path) -> None:
    web = web_ui.StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)

    class _DoneProc:
        stdout = iter(())

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with patch("web_ui.subprocess.Popen", return_value=_DoneProc()):
        ok, msg = web.start_task({
            "mode": "check",
            "device": "ldplayer9",
            "adb_address": "emulator-5554",
            "ld_touch": "maatouch",
            "brain": "rule",
        })
        assert ok, msg
    assert web._current_cfg["adb_address"] == "emulator-5554"
    assert web._current_cfg["ld_touch"] == "maatouch"

    captured: list[tuple] = []
    fake_maa = Mock()
    fake_maa.post_screencap.return_value.wait.return_value = SimpleNamespace(
        succeeded=True,
        get=lambda: SimpleNamespace(shape=(720, 1280, 3), size=720 * 1280 * 3),
    )
    fake_maa.post_click.return_value.wait.return_value = SimpleNamespace(succeeded=True)

    def _fake_connect(dev: str, addr: str, touch: str):
        captured.append((dev, addr, touch))
        return dev, fake_maa, ""

    with patch.object(web, "_connect_tap_controller", side_effect=_fake_connect):
        ok_tap, status_code, resp = web.manual_tap({"x": 100, "y": 200})
    assert ok_tap and status_code == 200 and resp["ok"] is True
    assert captured == [("ldplayer9", "emulator-5554", "maatouch")]


# ---------------------------------------------------------------------------
# CTRL-12: calibration.js captureFreshRoiFrame 轮询 /api/status 等待新截图再刷新
# ---------------------------------------------------------------------------
def test_ctrl12_capture_fresh_roi_frame_waits_for_screenshot_ts_advance() -> None:
    cal_path = (MAA_ROOT / "ui" / "calibration.js").as_posix()
    js = f"""
const fs = require("fs");
const vm = require("vm");

const dlg = {{ open: true }};
const btn = {{ disabled: false }};
const timeline = [];
let statusCalls = 0;

const sandbox = {{
  console,
  setTimeout,
  clearTimeout,
  Date,
  document: {{
    getElementById: id => (id === "roiEditorDialog" ? dlg : (id === "btnRoiGrab" ? btn : null)),
  }},
  selectedDevice: () => ({{ device: "auto" }}),
  showToast: msg => timeline.push("toast:" + msg),
  fetch: async (url, opts) => {{
    if (url === "/api/capture-frame") {{
      timeline.push("capture_post");
      return {{ ok: true, status: 200, json: async () => ({{ ok: true, message: "任务已启动" }}) }};
    }}
    if (url === "/api/status") {{
      statusCalls++;
      let payload;
      if (statusCalls === 1) payload = {{ status: "idle", screenshot_ts: 1000 }};
      else if (statusCalls === 2) payload = {{ status: "running", screenshot_ts: 1000 }};
      else payload = {{ status: "idle", screenshot_ts: 2000 }};
      timeline.push(`status:${{statusCalls}}:${{payload.status}}:${{payload.screenshot_ts}}`);
      return {{ ok: true, status: 200, json: async () => payload }};
    }}
    throw new Error("unexpected url " + url);
  }},
}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(cal_path)}, "utf8"), sandbox);
sandbox._fetchRoiConfig = async () => {{ timeline.push("fetch_roi_config"); return {{ id: "f2" }}; }};
sandbox._loadRoiSnapshotImage = () => {{ timeline.push("load_snapshot_img"); }};

(async () => {{
  await sandbox.captureFreshRoiFrame();
  console.log(JSON.stringify({{ timeline, btnDisabled: btn.disabled }}));
}})();
"""
    res = _run_node(js)
    tl = res["timeline"]
    assert res["btnDisabled"] is False
    assert tl.index("status:3:idle:2000") < tl.index("fetch_roi_config")
    assert tl.index("fetch_roi_config") < tl.index("load_snapshot_img")
    assert "toast:已抓取最新静帧" in tl


# ---------------------------------------------------------------------------
# CTRL-13: models.js validateAlphaArkStart 与 renderSelectedModelInfo 完整支持 ALPHAARK_STABLE_ID
# ---------------------------------------------------------------------------
def test_ctrl13_alphaark_stable_supported_in_validation_and_model_info() -> None:
    state_path = (MAA_ROOT / "ui" / "state.js").as_posix()
    models_path = (MAA_ROOT / "ui" / "models.js").as_posix()
    js = f"""
const fs = require("fs");
const vm = require("vm");

const elements = Object.create(null);
function makeEl(id, tag = "DIV") {{
  const el = {{
    id, tagName: tag, value: "", checked: false, hidden: false, disabled: false,
    textContent: "", innerHTML: "", title: "", className: "",
    style: {{}}, dataset: {{}}, options: [], selectedOptions: [{{ textContent: "" }}],
    classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains: () => false }},
    setAttribute() {{}}, appendChild(c) {{ this.options.push(c); }},
  }};
  elements[id] = el;
  return el;
}}
[
  "selBrain", "selModel", "selStrategy", "selRuleFocus", "selDecisionMode",
  "modelInfo", "coopModelGrid", "alphaArkInlineCard", "alphaArkInlineTitle",
  "alphaArkInlineState", "alphaArkInlineMeta", "alphaArkInlineWarn",
  "coopInlineCard", "coopFallbackChips", "selCoopExtraFallback",
  "chkLockStrategy", "lockStrategyLabel", "fieldDecisionMode",
  "decisionModeBadge", "decisionModeNote", "avoidModeHint",
  "presetAssistNotice", "manualModeNote",
].forEach(id => makeEl(id, id.startsWith("sel") ? "SELECT" : "DIV"));
elements.selBrain.value = "onnx";
elements.selModel.value = "alphaark_stable";

const sandbox = {{
  console,
  document: {{
    body: {{ dataset: {{ soloPackage: "false" }}, classList: {{ toggle() {{}}, contains: () => false }} }},
    getElementById: id => elements[id] || null,
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: tag => makeEl("tmp_" + tag, tag.toUpperCase()),
  }},
  syncCustomSelect() {{}},
  syncControls() {{}},
  showToast() {{}},
}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(state_path)}, "utf8"), sandbox);
vm.runInContext(fs.readFileSync({json.dumps(models_path)}, "utf8"), sandbox);

vm.runInContext(`
  alphaArkMeta.available = true;
  alphaArkMeta.error = "";
  alphaArkMeta.stable_available = false;
  alphaArkMeta.stable_error = "低换位模型权重缺失";
  alphaArkMeta.bloodwolf_available = true;

  const errUnavailable = validateAlphaArkStart({{ brain: "onnx", model_path: "alphaark_stable", focus_faction: "" }});
  const errBadSuffix = validateAlphaArkStart({{ brain: "onnx", model_path: "models/alphaark_stable.onnx", focus_faction: "" }});
  renderSelectedModelInfo();
  const htmlUnavailable = byId("modelInfo").innerHTML;

  alphaArkMeta.stable_available = true;
  alphaArkMeta.stable_error = "";
  presetsState = {{ enabled: true }};
  activePresetLive = {{ name: "测试预设" }};
  const errPreset = validateAlphaArkStart({{ brain: "onnx", model_path: "alphaark_stable", focus_faction: "" }});

  presetsState = {{ enabled: false }};
  activePresetLive = null;
  const errOk = validateAlphaArkStart({{ brain: "onnx", model_path: "alphaark_stable", focus_faction: "" }});
  renderSelectedModelInfo();
  const htmlReady = byId("modelInfo").innerHTML;

  globalThis.__ctrl13_res = {{
    errUnavailable,
    errBadSuffix,
    errPreset,
    errOk,
    htmlUnavailable,
    htmlReady,
  }};
`, sandbox);
console.log(JSON.stringify(sandbox.__ctrl13_res));
"""
    res = _run_node(js)
    assert "低换位模型权重缺失" in res["errUnavailable"]
    assert "alphaark_stable" in res["errBadSuffix"]
    assert "不支持与自定义预设阵容混用" in res["errPreset"]
    assert res["errOk"] == ""
    assert "AlphaArk · 原版低换位" in res["htmlUnavailable"]
    assert "低换位模型权重缺失" in res["htmlUnavailable"]
    assert "AlphaArk · 原版低换位" in res["htmlReady"]
    assert "引擎不可用" not in res["htmlReady"]
