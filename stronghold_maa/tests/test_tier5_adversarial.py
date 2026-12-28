"""
M5 Phase 2（Tier 5）白盒对抗与边界加固回归测试套件。
覆盖 T5-A1..T5-E3 共 10 项真实边界/异常场景，全部基于独立临时目录与公开接口执行，
严禁写入 stronghold_maa/debug/ 或修改只读第三方/数据/模型目录。
"""

from __future__ import annotations

import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

import numpy as np

MAA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MAA_ROOT.parent
RL_DIR = WORKSPACE_ROOT / "stronghold_rl_ai"
RL_DATA_DIR = RL_DIR / "data"
for _p in (str(MAA_ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.geometry import PixelRect, StrongholdGeometry
from agent.main import StrongholdAgentController
from agent.onnx_brain import ACT_END_TURTLE, OnnxStrongholdBrain
from agent.vision import LiveScreenState, OcrBox, StrongholdVision
from tests.e2e.frame_factory import SceneSpec, build_scene_frame_and_boxes
from tests.e2e.harness import (
    HttpApiClient,
    create_isolated_root,
    preserve_stronghold_debug_dir,
    run_cli_subprocess,
    safe_rmtree_preserving_junction_targets,
    write_png_file,
)


def _recv_all(sock: socket.socket) -> bytes:
    chunks: list[bytes] = []
    while True:
        part = sock.recv(4096)
        if not part:
            break
        chunks.append(part)
    return b"".join(chunks)


def _get_qt_app() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class TestTier5Adversarial(unittest.TestCase):
    """Tier 5 白盒对抗测试集（T5-A1 .. T5-E3）。"""

    def _make_root_and_server(
        self,
        tmp_root: Path,
        *,
        models_mode: str = "empty",
        subset_models: tuple[str, ...] = (),
    ) -> tuple[Path, dict[str, Any]]:
        from web_ui import StrongholdWebController, create_server

        iso = create_isolated_root(
            tmp_root,
            models_mode=models_mode,
            subset_models=subset_models,
        )
        wctrl = StrongholdWebController(root_dir=iso)
        srv = create_server("127.0.0.1", 0, controller=wctrl)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        port = int(srv.server_address[1])
        base_url = f"http://127.0.0.1:{port}"
        return iso, {
            "root": iso,
            "controller": wctrl,
            "server": srv,
            "thread": th,
            "port": port,
            "base_url": base_url,
            "client": HttpApiClient(base_url),
        }

    @staticmethod
    def _stop_server(srv_ctx: dict[str, Any]) -> None:
        try:
            srv_ctx["controller"].stop_task()
        except Exception:
            pass
        try:
            srv_ctx["server"].shutdown()
        except Exception:
            pass
        try:
            srv_ctx["server"].server_close()
        except Exception:
            pass
        th = srv_ctx.get("thread")
        if th is not None and th.is_alive():
            th.join(timeout=2.5)

    # ── T5-A1: safeNormRect 越界裁剪与非数组 equip_slots/bench_slots/shop 防御 ──
    def test_t5a_frontend_safe_norm_rect_and_non_array_equip_slots(self) -> None:
        from tests.e2e.qt_browser import QtBrowserDriver

        tmp_root = Path(tempfile.mkdtemp(prefix="t5a1_"))
        srv_ctx: dict[str, Any] | None = None
        browser: QtBrowserDriver | None = None
        try:
            iso, srv_ctx = self._make_root_and_server(tmp_root, models_mode="empty")
            img, _ = build_scene_frame_and_boxes(SceneSpec())
            write_png_file(iso / "debug" / "last_self_check.png", img)

            app = _get_qt_app()
            browser = QtBrowserDriver(app)
            self.assertTrue(browser.open(srv_ctx["base_url"] + "/"))
            self.assertTrue(browser.click("#btnViewShot"))
            browser.wait_for(
                "typeof safeNormRect === 'function' && typeof renderAiMemory === 'function' "
                "&& typeof getRenderedImageBox === 'function' && getRenderedImageBox() !== null"
            )

            rect_res = browser.eval_js(
                "({"
                "oob: safeNormRect({norm_rect: [1.5, 1.5, 0.1, 0.1]}),"
                "neg: safeNormRect({norm_rect: [-0.5, -0.5, 0.1, 0.1]}),"
                "clip_tl: safeNormRect({norm_rect: [-0.05, 0.1, 0.2, 0.3]}),"
                "clip_br: safeNormRect({norm_rect: [0.95, 0.95, 0.2, 0.2]}),"
                "zero_w: safeNormRect({norm_rect: [0.2, 0.2, 0, 0.1]}),"
                "nanv: safeNormRect({norm_rect: [NaN, 0.1, 0.1, 0.1]}),"
                "shortv: safeNormRect({norm_rect: [0.1, 0.2]}),"
                "oob_pt: safeNormRect({norm_x: 1.4, norm_y: 0.5})"
                "})"
            )
            self.assertIsNone(rect_res["oob"])
            self.assertIsNone(rect_res["neg"])
            self.assertIsNone(rect_res["zero_w"])
            self.assertIsNone(rect_res["nanv"])
            self.assertIsNone(rect_res["shortv"])
            self.assertIsNone(rect_res["oob_pt"])
            for k in ("clip_tl", "clip_br"):
                r = rect_res[k]
                self.assertIsInstance(r, list)
                rx, ry, rw, rh = r
                self.assertGreaterEqual(rx, 0.0)
                self.assertLess(rx, 1.0)
                self.assertGreaterEqual(ry, 0.0)
                self.assertLess(ry, 1.0)
                self.assertGreater(rw, 0.0)
                self.assertGreater(rh, 0.0)
                self.assertLessEqual(rx + rw, 1.0 + 1e-9)
                self.assertLessEqual(ry + rh, 1.0 + 1e-9)

            render_res = browser.eval_js(
                "(() => {"
                "  try {"
                "    renderAiMemory({"
                "      updated_at: '12:00:00',"
                "      phase: '休整',"
                "      ocr: {round: 4, money: 15, level: 3, hp: 20, shop_expanded: true, frozen: false},"
                "      match: {strategy_id: 'band_kjerag2', map_id: 'm12', layers: {'谢拉格': 3}, banned_core: 'bad', avoid_covenants: 123},"
                "      board: {live_count: 1, cells: [{col: 2, row: 1, name: '镜匠', elite: true, facing: 'left', equips: 'bad', norm_rect: [0.4, 0.3, 0.06, 0.08]}]},"
                "      equip_slots: {},"
                "      bench_slots: 'not_array',"
                "      shop: 42,"
                "      shadow: {deploy_cap: 8, board: 'bad', bench: {}, equip_bag: 1, covenants: {}}"
                "    });"
                "    return {ok: true, money: document.getElementById('edMoney').value, tags: document.querySelectorAll('#shotOverlay .ar-tag').length};"
                "  } catch (e) {"
                "    return {ok: false, err: String(e)};"
                "  }"
                "})()"
            )
            self.assertTrue(render_res["ok"], f"非数组容错失败: {render_res}")
            self.assertEqual(str(render_res["money"]), "15")
            self.assertEqual(int(render_res["tags"]), 1)
            self.assertEqual(browser.console_errors, [])
        finally:
            if browser is not None:
                browser.close()
            if srv_ctx is not None:
                self._stop_server(srv_ctx)
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-A2: 局部编辑不锁 frozen + 非法 #edLayers 阻断提交 ──
    def test_t5a_mem_editor_partial_edit_and_invalid_layers(self) -> None:
        from tests.e2e.qt_browser import QtBrowserDriver

        tmp_root = Path(tempfile.mkdtemp(prefix="t5a2_"))
        srv_ctx: dict[str, Any] | None = None
        browser: QtBrowserDriver | None = None
        try:
            iso, srv_ctx = self._make_root_and_server(tmp_root, models_mode="empty")
            dbg = iso / "debug"
            snap = {
                "ts": 1700001000.1,
                "updated_at": "12:00:00",
                "phase": "休整期",
                "ocr": {"round": 4, "money": 10, "level": 3, "hp": 20, "frozen": False},
                "match": {"strategy_id": "band_kjerag2", "map_id": "m12", "layers": {"炎": 3}},
                "board": {"cells": []},
                "bench_slots": [],
                "equip_slots": [],
                "shop": [],
                "shadow": {"deploy_cap": 8, "layers": {"炎": 3}},
            }
            (dbg / "ai_memory_state.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")

            app = _get_qt_app()
            browser = QtBrowserDriver(app)
            self.assertTrue(browser.open(srv_ctx["base_url"] + "/"))
            self.assertTrue(browser.click("#dtabEditor"))
            browser.wait_for("document.getElementById('edMoney').value === '10' && document.getElementById('edLayers').value.includes('炎:3')")

            # 1) 仅修改 #edMoney，不应将 frozen 或 layers 加入锁定字段，也不应发送 layers_replace
            self.assertTrue(browser.set_value("#edMoney", 42))
            self.assertTrue(browser.click("#btnApplyAiMemoryOnly"))
            browser.wait_for("document.getElementById('kpiMoney').textContent.includes('42')")
            ovr1 = json.loads((dbg / "memory_override.json").read_text(encoding="utf-8"))
            self.assertEqual(ovr1["ocr"]["money"], 42)
            self.assertNotIn("frozen", ovr1.get("ocr") or {})
            self.assertNotIn("layers", ovr1.get("match") or {})
            self.assertNotIn("layers_replace", ovr1.get("match") or {})
            mem1 = srv_ctx["client"].get("/api/ai-memory").json()
            self.assertNotIn("frozen", mem1.get("locked_fields") or [])
            self.assertNotIn("layers", mem1.get("locked_fields") or [])

            # 2) 输入非法/未知 #edLayers，应弹出校验提示并阻止提交（不写坏 memory_override.json）
            self.assertTrue(browser.set_value("#edLayers", "炎=abc, 不存在盟约:3, =5"))
            self.assertTrue(browser.click("#btnApplyAiMemoryOnly"))
            browser.wait_for("document.getElementById('toast').textContent.includes('盟约层数校验失败')")
            ovr2 = json.loads((dbg / "memory_override.json").read_text(encoding="utf-8"))
            self.assertNotIn("不存在盟约", json.dumps(ovr2, ensure_ascii=False))
            mem2 = srv_ctx["client"].get("/api/ai-memory").json()
            self.assertEqual(mem2["match"]["layers"], {"炎": 3})

            # 3) 修正为合法 #edLayers，应成功覆盖为新盟约层数，随后主动清空也可清除 layers
            self.assertTrue(browser.set_value("#edLayers", "谢拉格:5"))
            self.assertTrue(browser.click("#btnApplyAiMemoryOnly"))
            self.assertTrue(browser.click("#tabMain"))
            self.assertTrue(browser.click("#btnDetails"))
            browser.wait_for("document.getElementById('memSummaryBar').textContent.includes('谢拉格:5')")
            mem3 = srv_ctx["client"].get("/api/ai-memory").json()
            self.assertEqual(mem3["match"]["layers"], {"谢拉格": 5})

            self.assertTrue(browser.click("#utilityDock .icon-btn"))
            self.assertTrue(browser.click("#dtabEditor"))
            self.assertTrue(browser.set_value("#edLayers", ""))
            self.assertTrue(browser.click("#btnApplyAiMemoryOnly"))
            self.assertTrue(browser.click("#tabMain"))
            self.assertTrue(browser.click("#btnDetails"))
            browser.wait_for("!document.getElementById('memSummaryBar').textContent.includes('谢拉格:5')")
            mem4 = srv_ctx["client"].get("/api/ai-memory").json()
            self.assertEqual(mem4["match"]["layers"], {})
            self.assertEqual(browser.console_errors, [])
        finally:
            if browser is not None:
                browser.close()
            if srv_ctx is not None:
                self._stop_server(srv_ctx)
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-B1: 畸形 Content-Length 返回标准 HTTP 400 JSON 而非断连 ──
    def test_t5b_malformed_content_length_returns_400(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5b1_"))
        srv_ctx: dict[str, Any] | None = None
        try:
            _, srv_ctx = self._make_root_and_server(tmp_root, models_mode="empty")
            port = srv_ctx["port"]

            for path in ("/api/start", "/api/ai-memory"):
                for bad_cl in ("invalid", "-5", "999999999"):
                    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
                        req = (
                            f"POST {path} HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{port}\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {bad_cl}\r\n"
                            f"Connection: close\r\n\r\n{{}}"
                        ).encode("utf-8")
                        sock.sendall(req)
                        raw_resp = _recv_all(sock)
                    self.assertTrue(raw_resp, f"{path} Content-Length={bad_cl} 断连返回空响应")
                    head, _, body = raw_resp.partition(b"\r\n\r\n")
                    status_line = head.splitlines()[0].decode("latin1")
                    self.assertIn("400", status_line, f"{path} Content-Length={bad_cl} 状态行异常: {status_line}")
                    parsed = json.loads(body.decode("utf-8"))
                    self.assertFalse(parsed.get("ok"))
                    self.assertTrue(parsed.get("error"))
        finally:
            if srv_ctx is not None:
                self._stop_server(srv_ctx)
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-B2: POST /api/ai-memory 契约校验、layers_replace=None 不残留与 shop=[] 清空 ──
    def test_t5b_ai_memory_non_contract_types_and_shop_empty_clear(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5b2_"))
        srv_ctx: dict[str, Any] | None = None
        try:
            iso, srv_ctx = self._make_root_and_server(tmp_root, models_mode="empty")
            cli = srv_ctx["client"]
            ovr_path = iso / "debug" / "memory_override.json"

            # 1) 非契约类型/空列表/错位全 None 请求必须返回 400 且绝不写盘
            for bad_payload in (
                {"unlock": 123},
                {"unlock": []},
                {"unlock": [""]},
                {"clear_override": {"bad": 1}},
                {"clear_override": []},
                {"clear_override": 99},
                {"money": None},
                {"ocr": {"hp": None}},
                {"ocr": {"avoid_covenants": None}},
                {"strategy_id": 123},
                {"map_id": ["m01"]},
            ):
                r = cli.post("/api/ai-memory", bad_payload)
                self.assertEqual(r.status_code, 400, f"payload={bad_payload!r} 应返回 400, 实际 {r.status_code}: {r.text}")
                self.assertFalse(r.json().get("ok"))
                self.assertFalse(ovr_path.is_file(), f"payload={bad_payload!r} 不应写盘 memory_override.json")

            # 2) layers_replace=True 后再传入 layers_replace=None 不得残留 layers_replace=true
            r_l1 = cli.post("/api/ai-memory", {"layers": {"炎": 5}, "layers_replace": True})
            self.assertEqual(r_l1.status_code, 200)
            r_l2 = cli.post("/api/ai-memory", {"layers": {"谢拉格": 3}, "layers_replace": None})
            self.assertEqual(r_l2.status_code, 200)
            disk_ovr = json.loads(ovr_path.read_text(encoding="utf-8"))
            self.assertNotIn("layers_replace", disk_ovr)
            self.assertFalse((disk_ovr.get("match") or {}).get("layers_replace", False))
            self.assertEqual(r_l2.json()["ai_memory"]["match"]["layers"], {"炎": 5, "谢拉格": 3})

            # 验证后续控制器消费该 memory_override.json 时不会因残留 layers_replace=true 擦除已有盟约
            replay_ctrl = StrongholdAgentController(
                data_dir=RL_DATA_DIR,
                preview_path=iso / "debug" / "preview.png",
                control_path=iso / "debug" / "manual_control.json",
                state_path=iso / "debug" / "ai_memory_state.json",
                override_path=ovr_path,
            )
            replay_ctrl.match_layers = {"萨尔贡": 1, "炎": 5}
            loaded_ovr = replay_ctrl.load_pending_memory_override()
            self.assertIsNotNone(loaded_ovr)
            assert loaded_ovr is not None
            self.assertEqual(loaded_ovr["ai_memory"]["match"]["layers"], {"萨尔贡": 1, "炎": 5, "谢拉格": 3})

            # 3) 先设置商店槽0="截云"，再传 {"shop": [], "trigger_predict": True} 必须彻底清空 6 个商店槽
            r_s1 = cli.post(
                "/api/ai-memory",
                {"shop": [{"slot": 0, "name": "截云", "cost": 3, "bought": False}], "trigger_predict": True},
            )
            self.assertEqual(r_s1.status_code, 200)
            self.assertEqual(r_s1.json()["ai_memory"]["shop"][0]["name"], "截云")

            r_s2 = cli.post("/api/ai-memory", {"shop": [], "trigger_predict": True})
            self.assertEqual(r_s2.status_code, 200)
            body2 = r_s2.json()
            self.assertIn("shop", body2["locked_fields"])
            for s_item in body2["ai_memory"]["shop"]:
                self.assertTrue(s_item["bought"], f"商店槽位未清空: {s_item}")
                self.assertEqual(s_item["name"], "", f"商店槽位残留旧卡名: {s_item}")
        finally:
            if srv_ctx is not None:
                self._stop_server(srv_ctx)
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-B3: manual_equip 与 start_task 拒绝 NaN/Infinity 非有限浮点 ──
    def test_t5b_rejects_nan_inf_in_manual_equip_and_ui_scale(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5b3_"))
        srv_ctx: dict[str, Any] | None = None
        try:
            iso, srv_ctx = self._make_root_and_server(tmp_root, models_mode="empty")
            cli = srv_ctx["client"]
            ctrl = srv_ctx["controller"]

            r_raw = cli.post_raw(
                "/api/manual/command",
                b'{"cmd":"manual_equip","eq_slot":0,"norm_x":NaN,"norm_y":Infinity}',
            )
            self.assertEqual(r_raw.status_code, 400, f"NaN/Infinity 应返 400: {r_raw.text}")
            self.assertFalse(r_raw.json().get("ok"))

            for bad_body in (
                {"cmd": "manual_equip", "eq_slot": 0, "norm_x": "nan", "norm_y": "-inf"},
                {"cmd": "manual_equip", "eq_slot": True, "norm_x": 0.5, "norm_y": 0.5},
                {"cmd": "manual_equip", "eq_slot": 0, "norm_x": False, "norm_y": 0.5},
            ):
                r_bad = cli.post("/api/manual/command", bad_body)
                self.assertEqual(r_bad.status_code, 400, f"{bad_body} 应返 400: {r_bad.text}")
            self.assertEqual(ctrl.get_manual_control().get("pending_commands") or [], [])

            # start_task 传入非有限 ui_scale 应安全回退 1.0 而非钳位为 2.0
            launched_cmds: list[list[str]] = []

            class _DummyProc:
                pid = 999999

                def __init__(self) -> None:
                    self.stdout = io.StringIO("")

                def poll(self) -> int:
                    return 0

                def wait(self, _timeout: Any = None) -> int:
                    return 0

                def terminate(self) -> None:
                    return None

                def kill(self) -> None:
                    return None

            import subprocess as _sp

            orig_popen = _sp.Popen

            def _capture_popen(cmd: list[str], **_kw: Any) -> Any:
                launched_cmds.append(list(cmd))
                return _DummyProc()

            _sp.Popen = _capture_popen  # type: ignore[assignment]
            try:
                for bad_scale in ("nan", "inf", "-inf", float("nan"), float("inf"), True):
                    ok, msg = ctrl.start_task({"mode": "dry", "brain": "rule", "ui_scale": bad_scale})
                    self.assertTrue(ok, msg)
                    ctrl.stop_task()
                self.assertEqual(len(launched_cmds), 6)
                for cmd in launched_cmds:
                    idx = cmd.index("--ui-scale")
                    self.assertEqual(cmd[idx + 1], "1.00")
            finally:
                _sp.Popen = orig_popen  # type: ignore[assignment]
        finally:
            if srv_ctx is not None:
                self._stop_server(srv_ctx)
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-C1: desktop_app.py --headless --host 0.0.0.0 映射回环地址 ──
    def test_t5c_desktop_headless_wildcard_host_maps_to_loopback(self) -> None:
        from desktop_app import _connect_host_for_bind

        self.assertEqual(_connect_host_for_bind("0.0.0.0"), "127.0.0.1")
        self.assertEqual(_connect_host_for_bind(""), "127.0.0.1")
        self.assertEqual(_connect_host_for_bind("::"), "[::1]")
        self.assertEqual(_connect_host_for_bind("127.0.0.1"), "127.0.0.1")

        tmp_root = Path(tempfile.mkdtemp(prefix="t5c1_"))
        try:
            script = tmp_root / "run_headless_wildcard.py"
            script.write_text(
                "import sys\n"
                "import desktop_app\n"
                "sys.exit(desktop_app.main(['--headless', '--host', '0.0.0.0', '--port', '0']))\n",
                encoding="utf-8",
            )
            with preserve_stronghold_debug_dir(MAA_ROOT / "debug"):
                proc = run_cli_subprocess(
                    script,
                    cwd=MAA_ROOT,
                    tmp_blocker_dir=tmp_root / "no_torch",
                    timeout=25.0,
                )
            self.assertEqual(proc.returncode, 0, f"wildcard host headless 失败:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("http://127.0.0.1:", proc.stdout)
        finally:
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-C2: 完整真实 12+ 模型仓库环境下冷启动 desktop_app --headless 与 inspect_model / 5 通用展示契约精度 ──
    def test_t5c_desktop_headless_cold_start_with_all_real_models(self) -> None:
        import time
        from agent.model_registry import RETIRED_PACKAGE_IDS
        from web_ui import StrongholdWebController

        real_models = sorted((MAA_ROOT / "models").glob("*.onnx"))
        self.assertGreaterEqual(len(real_models), 12, f"真实 models 目录模型数异常: {[p.name for p in real_models]}")

        tmp_root = Path(tempfile.mkdtemp(prefix="t5c2_"))
        try:
            # 1) 冷启动应显示可用的原生引擎与已登记模型，并排除已下架的历史配置。
            with preserve_stronghold_debug_dir(MAA_ROOT / "debug"):
                wctrl = StrongholdWebController(root_dir=MAA_ROOT)
                t0 = time.perf_counter()
                meta = wctrl.get_meta()
                meta_elapsed = time.perf_counter() - t0
                inspected_by_name = {fp.name: wctrl.inspect_model(fp) for fp in real_models}
                inspect_elapsed = time.perf_counter() - t0
            self.assertLess(meta_elapsed, 15.0, f"冷态 get_meta 耗时过长: {meta_elapsed:.3f}s")
            self.assertLess(inspect_elapsed, 15.0, f"全盘 inspect_model 耗时过长: {inspect_elapsed:.3f}s")

            only_aa = (MAA_ROOT / "alphaark.only").is_file()
            virtual = [m["id"] for m in meta["models"] if m.get("virtual")]
            expected_virtual: list[str] = []
            if meta.get("alphaark", {}).get("available"):
                expected_virtual.append("alphaark")
            if (not only_aa) and wctrl.get_alphaark_stable_status().get("available"):
                expected_virtual.append("alphaark_stable")
            if (not only_aa) and wctrl.get_alphaark_bloodwolf_status().get("available"):
                expected_virtual.append("alphaark_bloodwolf")
            if (not only_aa) and wctrl.get_unified_metav3_status().get("available"):
                expected_virtual.append("unified_metav3")
            if (not only_aa) and wctrl.get_unified_metav3_status(carry=True).get("available"):
                expected_virtual.append("unified_metav3_carry")
            if (not only_aa) and wctrl.get_alphaark_carry_v2_status().get("available"):
                expected_virtual.append("alphaark_carry_v2")
            if (not only_aa) and wctrl.get_alphaark_carry_v23_status().get("available"):
                expected_virtual.append("alphaark_carry_v23")
            for key in ("alphaark_carry_v4_amiya", "alphaark_carry_v4_bonus"):
                if not only_aa and meta["alphaark"].get(key + "_available"):
                    expected_virtual.append(key)
            if not only_aa and meta.get("alphaark", {}).get("alphaark_rain_hs5_available"):
                expected_virtual.append("alphaark_rain_hs5")
            self.assertEqual(virtual, expected_virtual)
            self.assertNotIn("alphaark_damaztic", virtual)

            registered = wctrl.library.onnx_entries()
            for mode, rows in (("solo", meta["models"]), ("coop", meta["coop_models"])):
                expected = {name for name, entry in registered.items()
                            if not only_aa and entry.get("play_mode", "both") in ("both", mode)
                            and (MAA_ROOT / "models" / name).is_file()}
                shown = {r["name"]: r for r in rows if not r.get("virtual")}
                self.assertEqual(set(shown), expected)
                self.assertFalse(set(shown) & {key + ".onnx" for key in RETIRED_PACKAGE_IDS})
                self.assertEqual([r["id"] for r in rows if r.get("virtual")], expected_virtual)
                for item in shown.values():
                    self.assertTrue(item["exists"])
                    self.assertIn((item["obs_dim"], item["num_actions"]), ((879, 28), (1227, 56), (2119, 56)))

            # 2) 验证轻量 SessionOptions / 快速 Protobuf 头解析下 inspect_model 对盘上全部真实模型的维度识别 100% 准确
            self.assertEqual(len(inspected_by_name), len(real_models))
            v7_items = [m for nm, m in inspected_by_name.items() if nm.endswith("_v7_grid.onnx")]
            self.assertEqual(len(v7_items), 10)
            for item in v7_items:
                self.assertTrue(item["exists"])
                self.assertIn(item["obs_dim"], (1227, 2119), f"{item['name']} obs_dim 异常: {item}")
                self.assertEqual(item["num_actions"], 56, f"{item['name']} num_actions 异常: {item}")
            for v6_name in ("best.onnx", "ursus_dream6.onnx"):
                if v6_name in inspected_by_name:
                    self.assertEqual(inspected_by_name[v6_name]["obs_dim"], 879)
                    self.assertEqual(inspected_by_name[v6_name]["num_actions"], 28)

            # 3) 在全新子进程（屏蔽 torch）以真实 12+ 模型仓库冷启动 desktop_app --headless --port 0
            script = tmp_root / "run_headless_real_models.py"
            script.write_text(
                "import sys\n"
                "import desktop_app\n"
                "sys.exit(desktop_app.main(['--headless', '--port', '0']))\n",
                encoding="utf-8",
            )
            with preserve_stronghold_debug_dir(MAA_ROOT / "debug"):
                t1 = time.perf_counter()
                proc = run_cli_subprocess(
                    script,
                    cwd=MAA_ROOT,
                    tmp_blocker_dir=tmp_root / "no_torch",
                    timeout=25.0,
                )
                cold_elapsed = time.perf_counter() - t1
            self.assertEqual(proc.returncode, 0, f"真实 12 模型冷启动 headless 失败:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("StrongholdMAA 桌面端无头自检通过", proc.stdout)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertNotIn("timed out", proc.stderr)
            self.assertLess(cold_elapsed, 15.0, f"冷启动 headless 耗时异常: {cold_elapsed:.3f}s")
        finally:
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-D1: diff_roi 扫出杂框或错类型卡时仍触发左右兜底识别右侧弹窗 ──
    def test_t5d_read_detail_panel_diff_noise_and_wrong_kind_falls_back_to_right_panel(self) -> None:
        geo = StrongholdGeometry(RL_DATA_DIR)
        before = np.zeros((720, 1280, 3), dtype=np.uint8)
        after = before.copy()
        # 在左侧 (x=120..300, y=140..240) 制造明显帧差触发 diff_roi
        after[140:240, 120:300] = (70, 80, 95)

        def _make_ocr(left_text: str):
            def _ocr_fn(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                out: list[OcrBox] = []
                # diff_roi 落在左侧时返回杂框或错类型干员名
                if rect.x < 400 and rect.x + rect.w > 120 and rect.y <= 220 and rect.y + rect.h >= 160:
                    out.append(OcrBox(left_text, 140, 165, 110, 30, 0.96))
                # 右侧详情弹窗区域 (x >= 0.60 * 1280 = 768) 放置目标装备 "雪祀之衣"
                if rect.x + rect.w > 860 and rect.x <= 980 and rect.y <= 260 and rect.y + rect.h >= 190:
                    out.append(OcrBox("雪祀之衣", 860, 200, 120, 32, 0.95))
                    out.append(OcrBox("攻击力提升，寒霜强化", 840, 250, 200, 28, 0.90))
                return out

            return _ocr_fn

        # Case 1a: diff_roi 命中非卡牌杂框 "攻击范围"
        vis_noise = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_make_ocr("攻击范围"))
        rd_noise = vis_noise.read_detail_panel(None, after, before_image=before, expected_kind="equipment")
        self.assertEqual(rd_noise.name, "雪祀之衣")
        self.assertEqual(rd_noise.kind, "equipment")

        # Case 1b: diff_roi 命中错侧干员 "陈" 但 expected_kind="equipment"
        vis_wrong = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_make_ocr("陈"))
        rd_wrong = vis_wrong.read_detail_panel(None, after, before_image=before, expected_kind="equipment")
        self.assertEqual(rd_wrong.name, "雪祀之衣")
        self.assertEqual(rd_wrong.kind, "equipment")

    # ── T5-D1b: 左中部装备弹窗(cx < 0.55w)遇左侧杂错干员标题时不被过滤丢弃 ──
    def test_t5d_read_detail_panel_left_mid_equipment_not_dropped_by_stray_operator(self) -> None:
        geo = StrongholdGeometry(RL_DATA_DIR)
        before = np.zeros((720, 1280, 3), dtype=np.uint8)
        after = before.copy()
        after[140:260, 120:540] = (70, 80, 95)

        def _ocr_left_mid(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            out: list[OcrBox] = []
            if rect.x < 400 and rect.x + rect.w > 120 and rect.y <= 220 and rect.y + rect.h >= 160:
                out.append(OcrBox("陈", 140, 165, 110, 30, 0.99))
            if rect.x + rect.w > 400 and rect.x <= 520 and rect.y <= 260 and rect.y + rect.h >= 190:
                out.append(OcrBox("雪祀之衣", 400, 200, 120, 32, 0.92))
            return out

        vis = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_ocr_left_mid)
        rd = vis.read_detail_panel(None, after, before_image=before, expected_kind="equipment")
        self.assertEqual(rd.name, "雪祀之衣")
        self.assertEqual(rd.kind, "equipment")

    # ── T5-E1: load_pending_memory_override 遇到 1e309 / "inf" / NaN 不抛 OverflowError ──
    def test_t5e_load_pending_memory_override_handles_inf_nan_without_overflow(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5e1_"))
        try:
            dbg = tmp_root / "debug"
            dbg.mkdir(parents=True, exist_ok=True)
            ovr_path = dbg / "memory_override.json"
            ctrl = StrongholdAgentController(
                data_dir=RL_DATA_DIR,
                preview_path=dbg / "preview.png",
                control_path=dbg / "manual_control.json",
                state_path=dbg / "ai_memory_state.json",
                override_path=ovr_path,
            )

            ovr_path.write_text('{"money": 1e309}', encoding="utf-8")
            res1 = ctrl.load_pending_memory_override()
            self.assertIsInstance(res1, dict)
            self.assertFalse(ovr_path.is_file())

            ovr_path.write_text('{"money": "inf"}', encoding="utf-8")
            res2 = ctrl.load_pending_memory_override()
            self.assertIsInstance(res2, dict)

            ovr_path.write_text('{"money": NaN, "round": 5}', encoding="utf-8")
            res3 = ctrl.load_pending_memory_override()
            self.assertIsInstance(res3, dict)
            assert res3 is not None
            self.assertEqual(res3["round"], 5)
            self.assertNotIn("money", res3["locked_fields"])
        finally:
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-E2: onnx_brain.predict_action 在 ORT 运行时异常时安全回退规则老师 ──
    def test_t5e_onnx_runtime_error_falls_back_to_rule_teacher(self) -> None:
        v7_model = MAA_ROOT / "models" / "kjerag_v7_grid.onnx"
        self.assertTrue(v7_model.is_file(), f"缺少模型文件: {v7_model}")
        brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=v7_model, data_dir=RL_DATA_DIR)
        self.assertIsNotNone(brain.session)
        self.assertTrue(brain.is_v7_tile_model)

        class _FailingSession:
            def run(self, *_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("ORT runtime error: simulated shape mismatch")

        brain.session = _FailingSession()
        act, conf = brain.predict_action()
        self.assertIsInstance(act, int)
        self.assertGreaterEqual(act, 0)
        self.assertIsNone(brain.session)
        self.assertFalse(brain.is_v7_tile_model)
        self.assertIn("RuleTeacher", brain.active_engine_name)
        self.assertAlmostEqual(conf, 1.0, places=3)

    # ── T5-E2b: predict_opening_strategy 与 plan_board_deployment 在 ORT 异常时安全回退 ──
    def test_t5e_onnx_runtime_error_falls_back_in_strategy_pick_and_tile_placement(self) -> None:
        v7_model = MAA_ROOT / "models" / "kjerag_v7_grid.onnx"
        self.assertTrue(v7_model.is_file(), f"缺少模型文件: {v7_model}")

        class _FailingSession:
            def run(self, *_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("ORT runtime error: simulated op failure")

        # 1) 开局选策回退规则老师
        b1 = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=v7_model, data_dir=RL_DATA_DIR)
        self.assertIsNotNone(b1.session)
        b1.session = _FailingSession()
        cands = ["band_amiya", "band_bonus", "band_weakness"]
        picked, val = b1.predict_opening_strategy(cands)
        self.assertIn(picked, cands)
        self.assertIsInstance(val, float)
        self.assertIsNone(b1.session)
        self.assertFalse(b1.is_v7_tile_model)

        # 2) V7 逐格摆位回退 TacticalPlacer
        b2 = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=v7_model, data_dir=RL_DATA_DIR)
        b2.apply_memory_override(
            {
                "round": 4,
                "map_id": "m04",
                "board": [{"col": 2, "row": 1, "name": "银灰", "elite": True, "facing": "right"}],
            }
        )
        b2.session = _FailingSession()
        placed = b2.plan_board_deployment("blue_turtle")
        self.assertGreaterEqual(len(placed), 1)
        self.assertEqual(placed[0].unit.name, "银灰")
        self.assertIsNone(b2.session)
        self.assertFalse(b2.is_v7_tile_model)

    # ── T5-E3b: 仅锁 round 后 unlock=["round"]、clear_override=True/unlock=True 及待机解锁均恢复最新 OCR 回合且不清盘 ──
    def test_t5e_unlock_all_or_sole_round_restores_ocr_round_without_rollback_wipe(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5e3b_"))
        try:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            for idx, (lock_patch, unlock_patch) in enumerate(
                [
                    ({"round": 10}, {"unlock": ["round"]}),
                    ({"round": 10, "money": 99}, {"clear_override": True}),
                    ({"round": 10, "money": 99}, {"unlock": True}),
                    ({"round": 10, "money": 99}, {"unlock": ["round", "money"]}),
                ]
            ):
                dbg = tmp_root / f"case_{idx}" / "debug"
                dbg.mkdir(parents=True, exist_ok=True)
                ctrl = StrongholdAgentController(
                    data_dir=RL_DATA_DIR,
                    preview_path=dbg / "preview.png",
                    control_path=dbg / "manual_control.json",
                    state_path=dbg / "ai_memory_state.json",
                    override_path=dbg / "memory_override.json",
                )
                cur_ocr = {"round": 3, "money": 10}
                ctrl.vision.read_state = lambda *a, _ocr=cur_ocr, **kw: LiveScreenState(  # type: ignore[method-assign]
                    width=1280,
                    height=720,
                    is_rest_phase=True,
                    is_ready=False,
                    shop_expanded=True,
                    round_num=_ocr["round"],
                    money=_ocr["money"],
                    level=3,
                    remaining_deploy=0,
                )
                ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
                ctrl.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
                ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
                ctrl.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]

                brain = ctrl._get_brain("rule", "rule:auto")
                brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
                ctrl.apply_memory_override(
                    {
                        "strategy_id": "band_bonus",
                        "map_id": "m04",
                        "board": [{"col": 2, "row": 1, "name": "陈", "elite": False, "facing": "right"}],
                    }
                )
                ctrl.apply_memory_override({"clear_override": True})
                ctrl.check_rest_phase(None, img)
                brain.sync_live_state(LiveScreenState(1280, 720, round_num=3, money=10, level=3))

                # 在 R3 锁定 round=10（或同时锁 money=99），随后仅通过 sync_live_state（或 check_rest_phase）推进至 R6
                ctrl.apply_memory_override(lock_patch)
                cur_ocr["round"] = 6
                cur_ocr["money"] = 14
                if idx % 2 == 1:
                    ctrl.check_rest_phase(None, img)
                brain.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=14, level=3))

                # 解锁后必须立刻恢复至最新实机 OCR 回合 6，清空全部锁，且次帧不触发新局回滚清场
                res = ctrl.apply_memory_override(unlock_patch)
                self.assertEqual(res["round"], 6, f"case {idx} 解锁后未恢复回合 6: {res}")
                self.assertEqual(res["locked_fields"], [])
                self.assertIsNone(res["override_round"])
                self.assertEqual(brain.env.round_num, 6)
                self.assertEqual(brain._last_synced_round, 6)
                self.assertEqual(ctrl._last_turn_round, 6)

                brain.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=14, level=3))
                self.assertEqual(brain.env.map_data.map_id, "m04")
                self.assertEqual(brain.env.strategy_id, "band_bonus")

                class _NoopCtrl:
                    def post_screencap(self):
                        class _J:
                            def wait(self):
                                return self
                            def get(self):
                                return img
                        return _J()

                ctrl.execute_rest_turn(
                    None,
                    _NoopCtrl(),
                    {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
                )
                self.assertEqual(ctrl.board_unit_records, {(2, 1): "陈"})
                self.assertEqual(brain.env.map_data.map_id, "m04")
                self.assertEqual(ctrl._last_turn_round, 6)

            # 待机无脑态（brain is None）锁定 round=10 后推进至 R6 再 clear_override=True，ocr.round 与 shadow.round 同步为 6
            idle_dbg = tmp_root / "idle_case" / "debug"
            idle_dbg.mkdir(parents=True, exist_ok=True)
            idle_ctrl = StrongholdAgentController(
                data_dir=RL_DATA_DIR,
                preview_path=idle_dbg / "preview.png",
                control_path=idle_dbg / "manual_control.json",
                state_path=idle_dbg / "ai_memory_state.json",
                override_path=idle_dbg / "memory_override.json",
            )
            idle_ocr = {"round": 3, "money": 10}
            idle_ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=idle_ocr["round"],
                money=idle_ocr["money"],
                level=3,
            )
            idle_ctrl.check_rest_phase(None, img)
            idle_ctrl.apply_memory_override({"round": 10})
            idle_ocr["round"] = 6
            idle_ctrl.check_rest_phase(None, img)
            res_idle = idle_ctrl.apply_memory_override({"clear_override": True})
            self.assertEqual(res_idle["ai_memory"]["ocr"]["round"], 6)
            self.assertEqual(res_idle["ai_memory"]["shadow"]["round"], 6)
            self.assertEqual(res_idle["locked_fields"], [])
            self.assertIsNone(res_idle["override_round"])
        finally:
            safe_rmtree_preserving_junction_targets(tmp_root)

    # ── T5-E3: 锁 round 期间 OCR 跨回合推进后再局部 unlock=["round"] 保留最新 OCR 回合 ──
    def test_t5e_partial_unlock_round_preserves_progressed_ocr_round(self) -> None:
        tmp_root = Path(tempfile.mkdtemp(prefix="t5e3_"))
        try:
            dbg = tmp_root / "debug"
            dbg.mkdir(parents=True, exist_ok=True)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            ctrl = StrongholdAgentController(
                data_dir=RL_DATA_DIR,
                preview_path=dbg / "preview.png",
                control_path=dbg / "manual_control.json",
                state_path=dbg / "ai_memory_state.json",
                override_path=dbg / "memory_override.json",
            )
            cur_ocr = {"round": 3, "money": 10}
            ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=cur_ocr["round"],
                money=cur_ocr["money"],
                level=3,
            )
            brain = ctrl._get_brain("rule", "rule:auto")

            # R3 实机状态下锁定 round=10 与 money=99
            ctrl.check_rest_phase(None, img)
            brain.sync_live_state(LiveScreenState(1280, 720, round_num=3, money=10, level=3))
            ctrl.apply_memory_override({"round": 10, "money": 99})
            self.assertEqual(ctrl._last_observed_ocr_round, 3)

            # 游戏推进至 R6（仍在 unlock_ceil=10 内，money 与 round 保持锁定）
            cur_ocr["round"] = 6
            cur_ocr["money"] = 14
            ctrl.check_rest_phase(None, img)
            brain.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=14, level=3))
            self.assertEqual(ctrl._last_observed_ocr_round, 6)
            self.assertEqual(brain._last_live_ocr_round, 6)

            # 仅解锁 round，必须恢复到最新实际 OCR 回合 6 而非最初的 3，且继续锁住 money=99
            res = ctrl.apply_memory_override({"unlock": ["round"]})
            self.assertEqual(res["round"], 6)
            self.assertEqual(res["locked_fields"], ["money"])
            self.assertEqual(ctrl._last_observed_ocr_round, 6)
            self.assertEqual(brain.env.round_num, 6)
            self.assertEqual(ctrl._override_round, 6)
            self.assertEqual(brain.env.money, 99)

            # 推进至 R7，剩余 money 锁正常解除
            cur_ocr["round"] = 7
            cur_ocr["money"] = 18
            ctrl.check_rest_phase(None, img)
            brain.sync_live_state(LiveScreenState(1280, 720, round_num=7, money=18, level=3))
            self.assertEqual(ctrl._override_locked_fields, set())
            self.assertEqual(brain.env.round_num, 7)
            self.assertEqual(brain.env.money, 18)
        finally:
            safe_rmtree_preserving_junction_targets(tmp_root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
