"""
===============================================================================
AlphaArk 单人模式（mode_single_20）Web 前端、后端路由与防回退单元测试
===============================================================================
纯离线 stub 单元测试：
  - 不依赖真实 AlphaArk 权重安装文件；
  - 不连设备、不触控、不真实启动任何实机子进程；
  - 覆盖懒加载、list_available_models、portable.default、严格白名单与拒绝、
    命令行参数完整透传、HTTP API、记忆重算不回退、前端契约与打包脚本锚点校验。
"""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from ui_sources import workbench_sources
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import web_ui  # noqa: E402
from web_ui import (  # noqa: E402
    ALPHAARK_DISPLAY_NAME,
    ALPHAARK_MODEL_ID,
    StrongholdWebController,
    create_server,
)


class _DummyProc:
    """轻量伪子进程，绝不执行真实 run_live.py。"""

    def __init__(self) -> None:
        self.stdout = io.StringIO("")
        self._handle = 0

    def poll(self) -> int:
        return 0

    def wait(self, timeout=None) -> int:
        return 0


def _stub_runtime_module(status_fn):
    mod = types.ModuleType("agent.alphaark_runtime")
    mod.alphaark_status = status_fn
    return mod


def _prepare_temp_root(td: str, *, with_onnx: bool = True, portable_default: bool = False) -> Path:
    root = Path(td)
    (root / "models" / "coop").mkdir(parents=True, exist_ok=True)
    (root / "debug").mkdir(parents=True, exist_ok=True)
    (root / "presets").mkdir(parents=True, exist_ok=True)
    if with_onnx:
        (root / "models" / "solo20_junge_tiny3.onnx").write_bytes(b"stub-junge")
        (root / "models" / "generalist_v7_2801.onnx").write_bytes(b"stub-gen")
        (root / "models" / "best.onnx").write_bytes(b"stub-best")
    if portable_default:
        marker = root / "models" / "alphaark" / "portable.default"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("default=alphaark\n", encoding="utf-8")
    return root


def _write_enabled_preset(ctrl: StrongholdWebController, name: str = "测试自编预设") -> None:
    ctrl.presets_file.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "version": 1,
        "active_id": "preset_test_1",
        "enabled": True,
        "presets": [
            {
                "id": "preset_test_1",
                "name": name,
                "map_id": "m01",
                "mode": "assist",
                "lock_positions": True,
                "auto_sell_non_preset": False,
                "buy_extra_copies": True,
                "units": [],
                "reserve_ops": ["烈夏"],
                "notes": "",
            }
        ],
    }
    ctrl.presets_file.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


class TestAlphaArkWebIntegration(unittest.TestCase):
    """AlphaArk 工作台入口、状态核验、路由护栏与前端契约测试。"""

    def test_lazy_status_missing_unavailable_and_error_do_not_break_other_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) 模块不存在时：懒加载返回不可用且不影响其他模型扫描
            with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError("No module named 'agent.alphaark_runtime'", name="agent.alphaark_runtime")):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertTrue(bool(st["error"]))
                models = wctrl.list_available_models()
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in models])
                self.assertNotIn("models/solo20_junge_tiny3.onnx", [m["id"] for m in models])
                self.assertNotIn("models/generalist_v7_2801.onnx", [m["id"] for m in models])
                self.assertIsNone(wctrl._resolve_allowed_model_rel(ALPHAARK_MODEL_ID))

            # 2) alphaark_status() 返回 available=False 时：不出现在模型列表中
            stub_off = _stub_runtime_module(lambda: {"available": False, "error": "缺少经济权重文件"})
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertEqual(st["error"], "缺少经济权重文件")
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

            # 3) alphaark_status() 抛异常或返回非法类型时：安全兜底不崩
            stub_boom = _stub_runtime_module(lambda: (_ for _ in ()).throw(RuntimeError("probe boom")))
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_boom}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertIn("probe boom", st["error"])
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

            stub_bad = _stub_runtime_module(lambda: "not-a-dict")
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_bad}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

    def test_stable_versions_follow_the_installed_variant(self) -> None:
        for econ, placement in (("0.3.0", "0.1.0"), ("0.3.2", "0.2.0")):
            with self.subTest(econ=econ), tempfile.TemporaryDirectory() as td:
                root = _prepare_temp_root(td)
                st = root / "models" / "alphaark_stable"
                st.mkdir(parents=True, exist_ok=True)
                (st / "manifest.json").write_text("{}", encoding="utf-8")
                module = _stub_runtime_module(lambda: {"available": True, "econ": "0.3.1"})
                module.stable_status = lambda: {"available": True, "econ": econ, "placement": placement}
                with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": module}):
                    meta = StrongholdWebController(root_dir=root).get_meta()
                entry = next(m for m in meta["models"] if m["id"] == "alphaark_stable")
                self.assertIn("v" + econ, entry["desc"])
                self.assertIn("v" + placement, entry["arch_label"])
                self.assertEqual(entry["alphaark"]["economy_version"], "v" + econ)
                self.assertEqual(meta["alphaark"]["stable_economy_version"], "v" + econ)
                self.assertEqual(meta["alphaark"]["stable_placement_version"], "v" + placement + "-stable")

    def test_available_model_entry_metadata_and_portable_default_behavior(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "未安装权重"})

        # A) 本机无 portable.default：单人/联机共享通用最新模型表（含 alphaark，排除已下架和旧版模型）
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=False)
            wctrl = StrongholdWebController(root_dir=root)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                meta = wctrl.get_meta()
                ids = [m["id"] for m in meta["models"]]
                self.assertEqual(ids[0], ALPHAARK_MODEL_ID)
                self.assertNotIn("models/solo20_junge_tiny3.onnx", ids)
                self.assertNotIn("models/generalist_v7_2801.onnx", ids)
                self.assertEqual([m["id"] for m in meta["coop_models"]], ids)
                self.assertTrue(meta["alphaark"]["available"])
                self.assertFalse(meta["alphaark"]["portable_default"])
                self.assertEqual(meta["default_model_id"], "")

                aa_entry = next(m for m in meta["models"] if m["id"] == ALPHAARK_MODEL_ID)
                self.assertEqual(aa_entry["display_name"], ALPHAARK_DISPLAY_NAME)
                self.assertEqual(aa_entry["preferred_strategies"], ["二重奏(复奏)"])
                self.assertEqual(aa_entry["first_choice"], "二重奏(复奏)")
                self.assertIn("v0.3.2", aa_entry["desc"])
                self.assertIn("v0.2.0", aa_entry["desc"])
                self.assertEqual(wctrl._model_display_label(ALPHAARK_MODEL_ID), ALPHAARK_DISPLAY_NAME)
                self.assertEqual(wctrl._resolve_allowed_model_rel(ALPHAARK_MODEL_ID), ALPHAARK_MODEL_ID)

        # B) 分发包存在 portable.default 且引擎可用：返回 portable_default=True 与 default_model_id="alphaark"
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=True)
            wctrl = StrongholdWebController(root_dir=root)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                meta = wctrl.get_meta()
                self.assertTrue(meta["alphaark"]["portable_default"])
                self.assertEqual(meta["default_model_id"], ALPHAARK_MODEL_ID)

                # 服务器不改变其他显式选择
                captured: list[list[str]] = []
                with mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _DummyProc())[1]):
                    ok_gen, _ = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "models/generalist_v7_2801.onnx"})
                    self.assertTrue(ok_gen)
                    self.assertEqual(captured[-1][captured[-1].index("--model") + 1], "models/generalist_v7_2801.onnx")

                    ok_nana, _ = wctrl.start_task({"mode": "dry", "brain": "nana"})
                    self.assertTrue(ok_nana)
                    self.assertEqual(captured[-1][captured[-1].index("--brain") + 1], "nana")

            # portable.default 存在但引擎不可用时：portable_default 必须为 False
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                meta_off = wctrl.get_meta()
                self.assertFalse(meta_off["alphaark"]["available"])
                self.assertFalse(meta_off["alphaark"]["portable_default"])
                self.assertEqual(meta_off["default_model_id"], "")

    def test_start_task_alphaark_passthrough_preserves_exact_args(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=False)
            wctrl = StrongholdWebController(root_dir=root)
            captured: list[list[str]] = []

            def _fake_popen(cmd, **_kwargs):
                captured.append(list(cmd))
                return _DummyProc()

            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=_fake_popen):
                for mode in ("check", "dry", "single", "auto"):
                    ok, msg = wctrl.start_task({
                        "mode": mode,
                        "device": "win32",
                        "brain": "onnx",
                        "zone": "solo",
                        "game_mode": "mode_single_20",
                        "model_path": "alphaark",
                        "strategy_id": "band_bonus",
                        "map_id": "m01",
                        "avoid_covenants": ["阿戈尔"],
                        "prefer_hotkeys": False,
                        "auto_next": False,
                        "ui_scale": 0.9,
                    })
                    self.assertTrue(ok, f"mode={mode} 应允许启动: {msg}")
                    cmd = captured[-1]
                    self.assertEqual(cmd[cmd.index("--mode") + 1], mode)
                    self.assertEqual(cmd[cmd.index("--device") + 1], "win32")
                    self.assertEqual(cmd[cmd.index("--brain") + 1], "onnx")
                    self.assertEqual(cmd[cmd.index("--model") + 1], "alphaark")
                    self.assertNotIn("models/alphaark", cmd)
                    self.assertNotIn("alphaark.onnx", cmd)
                    self.assertEqual(cmd[cmd.index("--strategy") + 1], "band_bonus")
                    self.assertEqual(cmd[cmd.index("--map") + 1], "m01")
                    self.assertEqual(cmd[cmd.index("--ui-scale") + 1], "0.90")
                    self.assertEqual(cmd[cmd.index("--avoid-covenants") + 1], "阿戈尔")
                    self.assertIn("--no-hotkeys", cmd)
                    self.assertIn("--no-auto-next", cmd)
                    self.assertEqual(wctrl._current_cfg["model_path"], "alphaark")

                logs_text = "\n".join(x["text"] for x in wctrl.get_status()["logs"])
                self.assertIn(ALPHAARK_DISPLAY_NAME, logs_text)

    def test_start_task_rejects_invalid_variants_coop_scripts_preset_and_unavailable_without_fallback(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "权重未就绪"})

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) 引擎可用时的所有非法路由/形态必须明确拒绝且绝不触发 Popen
            bad_payloads = [
                ({"mode": "dry", "brain": "onnx", "model_path": "ALPHAARK"}, "精确小写"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/alphaark"}, "models/"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark.onnx"}, ".onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/alphaark.onnx"}, ".onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/coop/alphaark"}, "models/coop/"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "game_mode": "mode_coop_20"}, "未知对局模式"),
                ({"mode": "dry", "brain": "alphaark", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "nana", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "astra", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "rule", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "focus_faction": "维多利亚"}, "focus_faction"),
            ]
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen") as popen_mock:
                for payload, kw in bad_payloads:
                    ok, msg = wctrl.start_task(payload)
                    self.assertFalse(ok, f"应拒绝非法请求 {payload!r}")
                    self.assertIn(kw, msg, f"错误信息不明确: {msg!r}")
                    popen_mock.assert_not_called()

                # 白名单同样拒绝非法形态
                for bad_id in ("ALPHAARK", "models/alphaark", "alphaark.onnx", "models/coop/alphaark", "../alphaark", "alphaark:炎"):
                    self.assertIsNone(wctrl._resolve_allowed_model_rel(bad_id))

            # 2) 开启自定义预设阵容时：拒绝 AlphaArk，但不影响原模式与切回原模式
            _write_enabled_preset(wctrl, "炎六核预设")
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: _DummyProc()) as popen_mock:
                ok_aa, msg_aa = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "alphaark"})
                self.assertFalse(ok_aa)
                self.assertIn("预设", msg_aa)
                popen_mock.assert_not_called()

                # 切回原 ONNX 模型与 nana 均正常可用
                ok_orig, _ = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "models/generalist_v7_2801.onnx"})
                self.assertTrue(ok_orig)
                ok_nana, _ = wctrl.start_task({"mode": "dry", "brain": "nana"})
                self.assertTrue(ok_nana)

            # 3) 关闭预设后，但启动前 alphaark_status() 变为不可用时：明确拒绝，不回退 best.onnx
            wctrl.activate_preset({"enabled": False})
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}), \
                    mock.patch("web_ui.subprocess.Popen") as popen_mock:
                ok_off, msg_off = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "alphaark"})
                self.assertFalse(ok_off)
                self.assertIn("权重未就绪", msg_off)
                popen_mock.assert_not_called()

    def test_predict_brain_and_http_routes_never_fallback(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "模型缺失"})

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=True)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) _resolve_predict_brain 对不可用/冲突 alphaark 直接抛错，不静默回退 rule:auto
            fake_agent = mock.MagicMock()
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                with self.assertRaises(ValueError) as ctx:
                    wctrl._resolve_predict_brain(fake_agent, {"brain": "onnx", "model_path": "alphaark"})
                self.assertIn("模型缺失", str(ctx.exception))
                fake_agent._get_brain.assert_not_called()

                ok_patch, status_code, resp = wctrl.apply_ai_memory_patch({
                    "patch": {"ocr": {"money": 10}},
                    "trigger_predict": True,
                    "predict_config": {"brain": "onnx", "model_path": "alphaark"},
                })
                self.assertFalse(ok_patch)
                self.assertEqual(status_code, 409)
                self.assertIn("模型缺失", resp["error"])

            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                wctrl._resolve_predict_brain(fake_agent, {"brain": "onnx", "model_path": "alphaark"})
                fake_agent._get_brain.assert_called_once_with("onnx", "alphaark")

            # 2) 本地 HTTP 接口联调（绕过系统代理，绝不联网、不真实启进程）
            server = create_server("127.0.0.1", 0, controller=wctrl)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                    with opener.open(f"http://127.0.0.1:{port}/api/meta", timeout=5) as r:
                        meta = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(meta["alphaark"]["available"])
                    self.assertTrue(meta["alphaark"]["portable_default"])
                    self.assertEqual(meta["default_model_id"], "alphaark")
                    self.assertIn("alphaark", [m["id"] for m in meta["models"]])

                    # 非法拼接 models/coop/alphaark 返回 409 且明确说明原因
                    req_bad = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/start",
                        data=json.dumps({"mode": "dry", "brain": "onnx", "model_path": "models/coop/alphaark", "zone": "coop"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with mock.patch("web_ui.subprocess.Popen") as popen_mock:
                        with self.assertRaises(urllib.error.HTTPError) as http_err:
                            opener.open(req_bad, timeout=5)
                        self.assertEqual(http_err.exception.code, 409)
                        err_body = json.loads(http_err.exception.read().decode("utf-8"))
                        self.assertFalse(err_body["ok"])
                        self.assertIn("models/coop/", err_body["message"])
                        popen_mock.assert_not_called()

                    # 合法 dry 预览返回 200（Popen 已 stub）
                    captured_http: list[list[str]] = []
                    req_ok = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/start",
                        data=json.dumps({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "zone": "solo"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: (captured_http.append(list(cmd)), _DummyProc())[1]):
                        with opener.open(req_ok, timeout=5) as r:
                            start_body = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(start_body["ok"])
                        self.assertEqual(captured_http[-1][captured_http[-1].index("--model") + 1], "alphaark")

                    # 手动暂停与急停接口保持正常可用
                    req_pause = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/manual/settings",
                        data=json.dumps({"paused": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(req_pause, timeout=5) as r:
                        pause_body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(pause_body["ok"])
                    self.assertTrue(pause_body["manual"]["paused"])

                    req_stop = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/stop",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(req_stop, timeout=5) as r:
                        stop_body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(stop_body["ok"])
            finally:
                server.shutdown()
                server.server_close()

    def test_frontend_contract_redlines_and_portable_builder_anchors(self) -> None:
        html = workbench_sources(ROOT / "ui")
        web_py = (ROOT / "web_ui.py").read_text(encoding="utf-8")
        this_py = Path(__file__).read_text(encoding="utf-8")

        # 1) 前端文案与交互契约
        for token in (
            "AlphaArk · 原版（单人/联机通用）",
            "v0.3.2",
            "v0.2.0",
            "band_bonus",
            "二重奏(复奏)",
            "血狼电表倒转",
            "chkLockStrategy",
            "--lock-strategy",
            "人工接管",
            "画面自检",
            "演练预览",
            "alphaArkInlineCard",
            "validateAlphaArkStart",
            "portable_default",
        ):
            self.assertIn(token, html, f"ui/index.html 缺少必需内容: {token}")
        for forbidden in ("chkCoopModelHandoff", "--no-model-handoff", "严格锁定复奏"):
            self.assertNotIn(forbidden, html, f"ui/index.html 不应再包含已移除文案或控件: {forbidden}")

        # #selBrain 保持 ["onnx", "astra", "nana"]，不新增独立 brain 项
        m_sel = re.search(r'<select\s+id="selBrain"[^>]*>(.*?)</select>', html, flags=re.S)
        self.assertIsNotNone(m_sel)
        opts = re.findall(r'<option\s+value="([^"]+)"', m_sel.group(1))
        self.assertEqual(opts, ["onnx", "astra", "nana"])

        # 2) 红线：零 ASCII 波浪号、零 transition: all、零 aria-controls=
        for label, content in (("web_ui.py", web_py), ("ui/index.html", html), ("test_alphaark_web.py", this_py)):
            self.assertNotIn("\x7e", content, f"{label} 存在 ASCII 波浪号")
        self.assertNotIn("transition: all", html)
        self.assertNotIn("aria-controls=", html)

        # 3) 关键路由与前端锚点校验
        web_anchors = (
            '    _VIRTUAL_PIVOT_LABELS: dict[str, str] = {\n'
            '        "pivot_coop": "动态转型接力（先规则等核 → 4人叠层AI）",\n'
            '        "pivot_solo": "动态转型接力（先规则等核 → 单人V7 AI）",\n'
            '    }',
            '        elif len(parts) == 3 and parts[0] == "models" and parts[1] == "coop":\n'
            '            sub_dir = "models/coop"\n'
            '            fname = parts[2]',
            '    def list_coop_models(self) -> list[dict[str, Any]]:',
            'self.model_path = self.root_dir / "models" / "best.onnx"',
            '                        model_sel = "models/best.onnx"',
            '                    model_sel = resolved_rel or "models/best.onnx"',
        )
        for anchor in web_anchors:
            self.assertEqual(web_py.count(anchor), 1, f"web_ui.py 锚点未精确命中 1 次:\n{anchor}")

        html_anchors = (
            '<div class="brain-zone-switch" id="brainZoneSwitch" role="group" aria-label="对局模式">',
            '<label id="lblModelSelect" for="selModel">通用 AI 模型</label>',
            '<div class="dock-coop-sec" id="coopCompareSection">',
            "<body>",
            'const soloPackage = document.body.dataset.soloPackage === "true";',
            'const next = !soloPackage && zone === "coop" ? "coop" : "solo";',
            '<script src="/ui/workbench.js"></script>',
        )
        for anchor in html_anchors:
            self.assertEqual(html.count(anchor), 1, f"ui/index.html 锚点未精确命中 1 次:\n{anchor}")

    def test_bloodwolf_extension_strategies_in_meta_and_ai_memory_whitelist(self) -> None:
        """血狼 4 扩展策略必须完整暴露于 /api/meta 并通过 /api/ai-memory 与磁盘水合校验，未知策略仍返 400。"""
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            wctrl = StrongholdWebController(root_dir=root)
            meta = wctrl.get_meta()
            strat_map = {s["id"]: s for s in meta["strategies"]}
            expected = {
                "band_harold": "人才盲盒(哈洛德)",
                "band_damaztic": "变形同构(变形者集群)",
                "band_bond": "团伙行动(贾维)",
                "band_pepe": "博学多通(佩佩)",
            }
            for sid, label in expected.items():
                self.assertIn(sid, strat_map, f"meta.strategies 缺失血狼扩展策略: {sid}")
                self.assertEqual(strat_map[sid]["name"], label)
                ok, code, resp = wctrl.apply_ai_memory_patch({"match": {"strategy_id": sid}, "trigger_predict": False})
                self.assertTrue(ok, f"/api/ai-memory 应接受 {sid}: {resp}")
                self.assertEqual(code, 200)

            # 未知策略 ID 仍必须被拒绝为 400
            ok_bad, code_bad, resp_bad = wctrl.apply_ai_memory_patch(
                {"match": {"strategy_id": "band_not_real"}, "trigger_predict": False}
            )
            self.assertFalse(ok_bad)
            self.assertEqual(code_bad, 400)
            self.assertIn("未知策略 ID", resp_bad["error"])

            # 磁盘快照水合同样认可血狼 4 扩展策略、play_mode 与热切状态
            wctrl.ai_state_file.write_text(
                json.dumps(
                    {
                        "match": {
                            "strategy_id": "band_harold",
                            "play_mode": "coop",
                            "alphaark_handoff_model": "alphaark_bloodwolf",
                            "alphaark_handoff_reason": "联机复奏被抢切血狼",
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            wctrl._shadow_last_written_mtime_ns = 0
            wctrl._shadow_last_written_size = -1
            shadow_ctrl = wctrl._get_or_create_shadow_controller()
            wctrl._hydrate_shadow_from_disk_if_newer(shadow_ctrl, effective_locked=set())
            self.assertEqual(shadow_ctrl.match_strategy_id, "band_harold")
            self.assertEqual(shadow_ctrl._play_mode, "coop")
            self.assertEqual(shadow_ctrl._match_alphaark_handoff_model, "alphaark_bloodwolf")

    def test_meta_exposes_all_61_strategies_and_ai_memory_whitelist_full(self) -> None:
        """/api/meta 必须输出全 61 官方策略（30 passive / 30 active / 1 hybrid、band_protect 仅联机、band_jesica 22血），/api/ai-memory 全放通且拒未知 ID。"""
        from agent.strategy_catalog import ALL_STRATEGY_IDS, load_strategy_catalog

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            wctrl = StrongholdWebController(root_dir=root)
            meta = wctrl.get_meta()
            strategies = meta["strategies"]
            catalog = load_strategy_catalog(wctrl.data_dir)

            self.assertEqual(len(strategies), 61)
            self.assertEqual(len(ALL_STRATEGY_IDS), 61)
            self.assertEqual([s["id"] for s in strategies], [e.id for e in catalog])

            strat_map = {s["id"]: s for s in strategies}
            type_counts: dict[str, int] = {}
            required_keys = (
                "id", "name", "strategy_name", "initiator", "hp", "type",
                "linked_cov", "inactive_modes", "coop_only", "modeled_in_onnx",
                "sort_id", "is_eco", "is_cbt",
            )
            for item in strategies:
                for key in required_keys:
                    self.assertIn(key, item, f"meta.strategies 缺少字段 {key}: {item}")
                self.assertNotIn("\x7e", item["name"])
                self.assertFalse(item["name"].startswith("band_"), f"策略展示名不得退化为裸 ID: {item}")
                type_counts[item["type"]] = type_counts.get(item["type"], 0) + 1

            self.assertEqual(type_counts, {"passive": 30, "active": 30, "hybrid": 1})
            self.assertEqual(strat_map["band_equipment"]["type"], "hybrid")
            self.assertEqual([s["id"] for s in strategies if s["coop_only"]], ["band_protect"])
            self.assertTrue(strat_map["band_protect"]["coop_only"])
            self.assertTrue(
                {f"mode_single_{n}" for n in range(1, 21)}.issubset(set(strat_map["band_protect"]["inactive_modes"]))
            )
            self.assertEqual(strat_map["band_jesica"]["name"], "集结指示(杰西卡)")
            self.assertEqual(strat_map["band_jesica"]["hp"], 22)
            self.assertEqual(strat_map["band_bond"]["name"], "团伙行动(贾维)")
            self.assertEqual(strat_map["band_pepe"]["name"], "博学多通(佩佩)")

            # /api/ai-memory 必须放通全部 61 个官方策略，并拒绝未知策略 ID（400）
            for entry in catalog:
                ok, code, resp = wctrl.apply_ai_memory_patch(
                    {"match": {"strategy_id": entry.id}, "trigger_predict": False}
                )
                self.assertTrue(ok, f"/api/ai-memory 应接受官方策略 {entry.id}: {resp}")
                self.assertEqual(code, 200)

            for bad_sid in ("band_unknown_62", "not_a_valid_strategy"):
                ok_bad, code_bad, resp_bad = wctrl.apply_ai_memory_patch(
                    {"match": {"strategy_id": bad_sid}, "trigger_predict": False}
                )
                self.assertFalse(ok_bad)
                self.assertEqual(code_bad, 400)
                self.assertIn("未知策略 ID", resp_bad["error"])

    def test_coop_predict_brain_routing_solo_cli_gating_and_check_play_mode(self) -> None:
        """校验联机预测难度/热切感知、单人不拼联机 CLI 开关，以及画面自检 play_mode 透传。"""
        import run_live

        def _make_stub_mod(orig_ok: bool = True, bw_ok: bool = True):
            mod = types.ModuleType("agent.alphaark_runtime")
            mod.alphaark_status = lambda: {"available": orig_ok, "error": "" if orig_ok else "orig off"}
            mod.bloodwolf_status = lambda: {"available": bw_ok, "error": "" if bw_ok else "bw off"}
            return mod

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True)
            (root / "models" / "alphaark_bloodwolf").mkdir(parents=True, exist_ok=True)
            (root / "models" / "alphaark_bloodwolf" / "manifest.json").write_text("{}", encoding="utf-8")
            wctrl = StrongholdWebController(root_dir=root)

            # 1) 显式选择的 ONNX 在联机下传入对应难度，单人不传。
            (root / "models" / "solo20_custom.onnx").write_bytes(b"local-policy")
            fake_agent = mock.MagicMock()
            fake_brain = mock.MagicMock(session=object())
            fake_agent._get_brain.return_value = fake_brain
            wctrl._resolve_predict_brain(
                fake_agent,
                {"brain": "onnx", "model_path": "models/solo20_custom.onnx", "play_mode": "coop"},
            )
            _, coop_kw = fake_agent._get_brain.call_args
            self.assertEqual(coop_kw.get("difficulty_mode"), "mode_multi_abyss")

            fake_agent._get_brain.reset_mock()
            wctrl._resolve_predict_brain(
                fake_agent,
                {"brain": "onnx", "model_path": "models/solo20_custom.onnx", "play_mode": "solo"},
            )
            _, solo_kw = fake_agent._get_brain.call_args
            self.assertNotIn("difficulty_mode", solo_kw)

            # 2) 原版 AlphaArk 已解除复奏锁定：联机即使处于 band_amiya 或血狼不可用，预测重算也始终直走原版 alphaark + mode_multi_abyss
            wctrl.ai_state_file.write_text(
                json.dumps(
                    {
                        "match": {
                            "play_mode": "coop",
                            "strategy_id": "band_amiya",
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            wctrl._ai_state_cache = None
            wctrl._ai_state_mtime_ns = 0

            fake_agent._get_brain.reset_mock()
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": _make_stub_mod(True, False)}):
                wctrl._resolve_predict_brain(
                    fake_agent,
                    {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop"},
                )
                fake_agent._get_brain.assert_called_once_with(
                    "onnx", "alphaark", difficulty_mode="mode_multi_abyss"
                )

            # 3) start_task: 单人不拼联机参数；即使传入旧字段 allow_model_handoff=False 也不再拼 --no-model-handoff；
            #    人工 lock_strategy=True 在单人与联机均准确透传 --strategy 与 --lock-strategy
            captured: list[list[str]] = []
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": _make_stub_mod(True, True)}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _DummyProc())[1]):
                ok_solo, msg_solo = wctrl.start_task(
                    {
                        "mode": "dry",
                        "brain": "onnx",
                        "model_path": "alphaark",
                        "play_mode": "solo",
                        "strategy_id": "band_amiya",
                        "lock_strategy": True,
                        "strategy_fallbacks": ["band_bonus", "band_amiya"],
                        "allow_model_handoff": False,
                    }
                )
                self.assertTrue(ok_solo, msg_solo)
                solo_cmd = captured[-1]
                self.assertNotIn("--play-mode", solo_cmd)
                self.assertNotIn("--strategy-fallbacks", solo_cmd)
                self.assertNotIn("--no-model-handoff", solo_cmd)
                self.assertEqual(solo_cmd[solo_cmd.index("--strategy") + 1], "band_amiya")
                self.assertIn("--lock-strategy", solo_cmd)

                ok_coop, msg_coop = wctrl.start_task(
                    {
                        "mode": "dry",
                        "brain": "onnx",
                        "model_path": "alphaark",
                        "play_mode": "coop",
                        "strategy_id": "band_damaztic",
                        "lock_strategy": True,
                        "strategy_fallbacks": ["band_bonus", "band_amiya"],
                        "allow_model_handoff": False,
                    }
                )
                self.assertTrue(ok_coop, msg_coop)
                coop_cmd = captured[-1]
                self.assertEqual(coop_cmd[coop_cmd.index("--play-mode") + 1], "coop")
                self.assertEqual(coop_cmd[coop_cmd.index("--strategy-fallbacks") + 1], "band_bonus,band_amiya")
                self.assertEqual(coop_cmd[coop_cmd.index("--strategy") + 1], "band_damaztic")
                self.assertIn("--lock-strategy", coop_cmd)
                self.assertNotIn("--no-model-handoff", coop_cmd)

                # capture_frame 透传 play_mode=coop 给 check 任务
                ok_cap, msg_cap = wctrl.capture_frame("auto", "", "auto", play_mode="coop")
                self.assertTrue(ok_cap, msg_cap)
                cap_cmd = captured[-1]
                self.assertEqual(cap_cmd[cap_cmd.index("--mode") + 1], "check")
                self.assertEqual(cap_cmd[cap_cmd.index("--play-mode") + 1], "coop")

            # 4) run_live._build_check_override 透传 play_mode，且 web_ui 自检日志解析保留 play_mode
            chk_coop = run_live._build_check_override(0.9, "band_amiya", play_mode="coop")
            self.assertEqual(
                chk_coop["Stronghold_ScreenSelfCheck"]["custom_action_param"],
                {"ui_scale": 0.9, "strategy_id": "band_amiya", "play_mode": "coop"},
            )
            chk_solo = run_live._build_check_override(1.0, None)
            self.assertEqual(chk_solo["Stronghold_ScreenSelfCheck"]["custom_action_param"]["play_mode"], "solo")

            wctrl._current_cfg = {"play_mode": "coop"}
            wctrl._parse_metrics_from_line('[StrongholdMAA 自检报告] {"resolution":"1280x720","round":1,"money":5,"level":1}')
            self.assertEqual(wctrl._live_metrics["self_check"]["play_mode"], "coop")
            self.assertIn("联机", wctrl._live_metrics["last_action"])

    def test_frontend_coop_ui_persistence_handoff_and_full_chip_wiring(self) -> None:
        """校验前端联机持久化、状态回填、全量顺位渲染、热切显隐联动、防矛盾配置与旧文案清理。"""
        models_js = (ROOT / "ui" / "models.js").read_text(encoding="utf-8")
        console_js = (ROOT / "ui" / "console.js").read_text(encoding="utf-8")
        state_js = (ROOT / "ui" / "state.js").read_text(encoding="utf-8")
        index_html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        run_live_py = (ROOT / "run_live.py").read_text(encoding="utf-8")

        # 1) localStorage 持久化与 /api/status d.config 状态回填
        self.assertIn("COOP_UI_STORAGE_KEY", state_js)
        self.assertIn("localStorage.setItem(COOP_UI_STORAGE_KEY", models_js)
        self.assertIn("localStorage.getItem(COOP_UI_STORAGE_KEY)", models_js)
        self.assertIn("loadCoopUiPrefs()", console_js)
        self.assertIn("syncCoopConfigFromStatus(", console_js)
        self.assertIn("fallbackBucketKey(", models_js)

        # 2) renderCoopFallbackChips 全量展示（不再 slice(0, 8) 截断）
        self.assertNotIn("base.slice(0, 8)", models_js)

        # 3) 已移除 chkCoopModelHandoff 与 --no-model-handoff，新增 #chkLockStrategy 人工锁定策略刷联动
        self.assertNotIn("chkCoopModelHandoff", index_html)
        self.assertNotIn("chkCoopModelHandoff", models_js)
        self.assertNotIn("--no-model-handoff", models_js)
        self.assertNotIn("coopAllowModelHandoff", state_js)
        self.assertNotIn("selStrat.dataset.alphaArk", models_js)
        self.assertIn('id="chkLockStrategy"', index_html)
        self.assertIn('onchange="onLockStrategyChange()"', index_html)
        self.assertIn("function onLockStrategyChange()", models_js)
        self.assertIn("lock_strategy: isStrategyLockActive()", console_js)
        self.assertIn("--lock-strategy", models_js)

        # 4) 清理 onBrainChange 旧文案与 alphaark.only 强锁 solo
        self.assertNotIn("单人稳血", models_js)
        self.assertNotIn("单人兜底模型", models_js)
        m_sbz = re.search(r"function setBrainZone\([^)]*\)\s*\{(.*?)const next =", models_js, flags=re.S)
        self.assertIsNotNone(m_sbz)
        self.assertNotIn('zone = "solo"', m_sbz.group(1))
        self.assertNotIn("此便携版本只支持 AlphaArk 单人模式", run_live_py)

    def test_manual_tap_origin_validation_coords_and_device_states(self) -> None:
        """校验 POST /api/manual/tap 的本机 Origin 防护、坐标校验、错误码以及 idle/running/paused 点击契约。"""
        import numpy as np

        class _FakeJob:
            def __init__(self, succeeded: bool = True, value: object = None) -> None:
                self.succeeded = succeeded
                self._value = value

            def wait(self):
                return self

            def get(self):
                return self._value

        class _FakeMaaController:
            def __init__(self, width: int = 1280, height: int = 720, *, click_ok: bool = True, shot_ok: bool = True, click_exc: Exception | None = None) -> None:
                self.width = width
                self.height = height
                self.click_ok = click_ok
                self.shot_ok = shot_ok
                self.click_exc = click_exc
                self.connected = True
                self.clicks: list[tuple[int, int]] = []
                self.shots = 0

            def post_screencap(self):
                self.shots += 1
                if not self.shot_ok:
                    return _FakeJob(False, None)
                return _FakeJob(True, np.zeros((self.height, self.width, 3), dtype=np.uint8))

            def post_click(self, x: int, y: int):
                self.clicks.append((int(x), int(y)))
                if self.click_exc is not None:
                    raise self.click_exc
                return _FakeJob(self.click_ok, None)

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=False)
            wctrl = StrongholdWebController(root_dir=root)
            server = create_server("127.0.0.1", 0, controller=wctrl)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def _post_tap(body_bytes: bytes, headers: dict[str, str] | None = None, path: str = "/api/manual/tap") -> tuple[int, dict]:
                hdrs = {"Content-Type": "application/json"}
                if headers:
                    hdrs.update(headers)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=body_bytes,
                    headers=hdrs,
                    method="POST",
                )
                try:
                    with opener.open(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            try:
                fake_ctrl = _FakeMaaController(1280, 720)
                connect_calls = 0

                def _fake_connect(device: str, adb_address: str, ld_touch: str):
                    nonlocal connect_calls
                    connect_calls += 1
                    return "adb", fake_ctrl, ""

                # 1) 非法 Origin / Referer / Sec-Fetch-Site 必须返回 403 且绝不触发设备连接或点击
                with mock.patch.object(wctrl, "_connect_tap_controller", side_effect=_fake_connect) as m_conn:
                    for bad_hdrs in (
                        {"Origin": "https://evil.example"},
                        {"Origin": f"http://127.0.0.1:{port + 1}"},
                        {"Origin": "null"},
                        {"Sec-Fetch-Site": "cross-site"},
                        {"Referer": "https://evil.example/page"},
                    ):
                        code, body = _post_tap(json.dumps({"x": 100, "y": 100}).encode("utf-8"), headers=bad_hdrs)
                        self.assertEqual(code, 403, f"非法来源 {bad_hdrs!r} 应返回 403，实际 {code}: {body}")
                        self.assertFalse(body.get("ok"))
                    # /api/manual/command 复用同等 Origin 安全校验
                    code_cmd, body_cmd = _post_tap(
                        json.dumps({"cmd": "dismiss_detail"}).encode("utf-8"),
                        headers={"Origin": "https://evil.example"},
                        path="/api/manual/command",
                    )
                    self.assertEqual(code_cmd, 403)
                    self.assertFalse(body_cmd.get("ok"))
                    m_conn.assert_not_called()
                    self.assertEqual(fake_ctrl.clicks, [])

                # 2) 缺失/非法/越界坐标必须返回 400 且绝不触发 post_click
                valid_origin = {"Origin": f"http://127.0.0.1:{port}"}
                with mock.patch.object(wctrl, "_connect_tap_controller", side_effect=_fake_connect):
                    for bad_raw in (
                        b"",
                        b"{not-json",
                        b"[]",
                        json.dumps({}).encode("utf-8"),
                        json.dumps({"x": 100}).encode("utf-8"),
                        json.dumps({"nx": 0.5}).encode("utf-8"),
                        json.dumps({"x": 100, "y": 100, "nx": 0.5, "ny": 0.5}).encode("utf-8"),
                        json.dumps({"x": -1, "y": 10}).encode("utf-8"),
                        json.dumps({"x": True, "y": 10}).encode("utf-8"),
                        json.dumps({"x": 12.5, "y": 10}).encode("utf-8"),
                        json.dumps({"nx": -0.01, "ny": 0.5}).encode("utf-8"),
                        json.dumps({"nx": 1.01, "ny": 0.5}).encode("utf-8"),
                        json.dumps({"nx": "nan", "ny": 0.5}).encode("utf-8"),
                        json.dumps({"nx": True, "ny": 0.5}).encode("utf-8"),
                        json.dumps({"x": 100, "y": 100, "reason": 123}).encode("utf-8"),
                        json.dumps({"x": 1280, "y": 100}).encode("utf-8"),
                        json.dumps({"x": 100, "y": 720}).encode("utf-8"),
                    ):
                        code, body = _post_tap(bad_raw, headers=valid_origin)
                        self.assertEqual(code, 400, f"非法负载 {bad_raw!r} 应返回 400，实际 {code}: {body}")
                        self.assertFalse(body.get("ok"))
                    self.assertEqual(fake_ctrl.clicks, [])

                # 3) idle / running / paused 状态下像素与归一化点击均返回 200，且记录日志不调用外部 adb.exe
                with mock.patch.object(wctrl, "_connect_tap_controller", side_effect=_fake_connect), \
                        mock.patch("subprocess.run") as m_subrun, \
                        mock.patch("subprocess.Popen") as m_subpopen:
                    # 3a) idle 状态像素点击（复用同端口 localhost Origin）
                    code_idle, body_idle = _post_tap(
                        json.dumps({"x": 320, "y": 180, "reason": "点选联机大厅"}).encode("utf-8"),
                        headers={"Origin": f"http://localhost:{port}"},
                    )
                    self.assertEqual(code_idle, 200, body_idle)
                    self.assertEqual(
                        body_idle,
                        {"ok": True, "x": 320, "y": 180, "width": 1280, "height": 720, "reason": "点选联机大厅"},
                    )
                    self.assertEqual(fake_ctrl.clicks[-1], (320, 180))

                    # 3b) running 状态归一化坐标点击（1920x1080 画面映射 + 边界 0.0/1.0）
                    fake_ctrl.width = 1920
                    fake_ctrl.height = 1080
                    running_proc = mock.MagicMock()
                    running_proc.poll.return_value = None
                    wctrl._proc = running_proc
                    wctrl._status = "running"
                    code_run, body_run = _post_tap(
                        json.dumps({"nx": 0.5, "ny": 0.25, "reason": "联机发送左下角表情"}).encode("utf-8"),
                        headers=valid_origin,
                    )
                    self.assertEqual(code_run, 200, body_run)
                    self.assertEqual(
                        body_run,
                        {"ok": True, "x": 960, "y": 270, "width": 1920, "height": 1080, "reason": "联机发送左下角表情"},
                    )
                    self.assertEqual(fake_ctrl.clicks[-1], (960, 270))

                    # 边界 nx=0.0, ny=1.0 夹紧到 (0, 1079)
                    code_edge, body_edge = _post_tap(
                        json.dumps({"nx": 0.0, "ny": 1.0}).encode("utf-8"),
                        headers=valid_origin,
                    )
                    self.assertEqual(code_edge, 200, body_edge)
                    self.assertEqual((body_edge["x"], body_edge["y"]), (0, 1079))

                    # 3c) paused 状态下仍可立即安全点击，且缓存控制器未重复重连
                    wctrl.update_manual_control({"paused": True})
                    prev_conn = connect_calls
                    code_pause, body_pause = _post_tap(
                        json.dumps({"x": 64, "y": 660, "reason": "暂停态应急接管"}).encode("utf-8"),
                        headers=valid_origin,
                    )
                    self.assertEqual(code_pause, 200, body_pause)
                    self.assertEqual(connect_calls, prev_conn, "健康缓存控制器不应重复建连")

                    # 缓存控制器断连后自动重连恢复
                    fake_ctrl.connected = False
                    fake_ctrl2 = _FakeMaaController(1280, 720)
                    with mock.patch.object(wctrl, "_connect_tap_controller", return_value=("adb", fake_ctrl2, "")):
                        code_rec, body_rec = _post_tap(
                            json.dumps({"x": 100, "y": 200, "reason": "断线自动重连"}).encode("utf-8"),
                            headers=valid_origin,
                        )
                    self.assertEqual(code_rec, 200, body_rec)
                    self.assertEqual(fake_ctrl2.clicks, [(100, 200)])

                    m_subrun.assert_not_called()
                    m_subpopen.assert_not_called()
                    wctrl._proc = None
                    wctrl._status = "idle"

                logs_text = "\n".join(x["text"] for x in wctrl.get_status()["logs"])
                self.assertIn("点选联机大厅", logs_text)
                self.assertIn("[idle]", logs_text)
                self.assertIn("[running]", logs_text)
                self.assertIn("[paused]", logs_text)

                # 4) 设备未连接、截屏失败、点击失败或异常均必须返回 503
                wctrl._tap_controller = None
                wctrl._tap_controller_sig = None
                with mock.patch.dict("os.environ", {"STRONGHOLD_TEST_NO_DEVICES": "1"}):
                    code_nodev, body_nodev = _post_tap(
                        json.dumps({"x": 100, "y": 100}).encode("utf-8"),
                        headers=valid_origin,
                    )
                self.assertEqual(code_nodev, 503, body_nodev)
                self.assertFalse(body_nodev.get("ok"))

                bad_shot_ctrl = _FakeMaaController(1280, 720, shot_ok=False)
                with mock.patch.object(wctrl, "_connect_tap_controller", return_value=("adb", bad_shot_ctrl, "")):
                    code_shot, body_shot = _post_tap(
                        json.dumps({"nx": 0.5, "ny": 0.5}).encode("utf-8"),
                        headers=valid_origin,
                    )
                self.assertEqual(code_shot, 503, body_shot)

                bad_click_ctrl = _FakeMaaController(1280, 720, click_ok=False)
                with mock.patch.object(wctrl, "_connect_tap_controller", return_value=("adb", bad_click_ctrl, "")):
                    code_cfail, body_cfail = _post_tap(
                        json.dumps({"x": 50, "y": 50}).encode("utf-8"),
                        headers=valid_origin,
                    )
                self.assertEqual(code_cfail, 503, body_cfail)
                self.assertIsNone(wctrl._tap_controller)

                boom_click_ctrl = _FakeMaaController(1280, 720, click_exc=RuntimeError("ipc broken"))
                with mock.patch.object(wctrl, "_connect_tap_controller", return_value=("adb", boom_click_ctrl, "")):
                    code_cexc, body_cexc = _post_tap(
                        json.dumps({"x": 50, "y": 50}).encode("utf-8"),
                        headers=valid_origin,
                    )
                self.assertEqual(code_cexc, 503, body_cexc)
                self.assertIn("ipc broken", body_cexc.get("error", ""))
                self.assertIsNone(wctrl._tap_controller)
            finally:
                server.shutdown()
                server.server_close()

    def test_battle_sim_toggle_is_persistent_and_default_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            ctrl = StrongholdWebController(root_dir=root)
            self.assertIs(ctrl.get_manual_control()["battle_sim_rerank"], True)
            self.assertEqual(ctrl.get_manual_control()["battle_sim_level"], "auto")
            for level in ("fast", "balanced", "deep"):
                self.assertEqual(ctrl.update_manual_control({"battle_sim_level": level})[2]["battle_sim_level"], level)
            self.assertIn("深入档", ctrl._logs[-1]["text"])
            self.assertNotIn("AlphaArk 原版", ctrl._logs[-1]["text"])
            ok, _, state = ctrl.update_manual_control({"battle_sim_rerank": False})
            self.assertTrue(ok)
            self.assertIs(state["battle_sim_rerank"], False)
            ctrl.update_manual_control({"board_verify_mode": "high_risk"})
            self.assertIs(ctrl.get_manual_control()["battle_sim_rerank"], False)
            self.assertTrue(ctrl.update_manual_control({"battle_sim_rerank": True})[2]["battle_sim_rerank"])
            self.assertEqual(ctrl.get_manual_control()["battle_sim_level"], "deep")
            for invalid in (None, "max", 1, [], {}):
                ctrl.update_manual_control({"battle_sim_level": invalid})
                self.assertEqual(ctrl.get_manual_control()["battle_sim_level"], "auto")
        ui = Path(__file__).resolve().parents[1] / "ui"
        self.assertIn('id="chkBattleSimRerank"', (ui / "index.html").read_text(encoding="utf-8"))
        section = (ui / "index.html").read_text(encoding="utf-8").split('id="chkBattleSimRerank"', 1)[1].split("</details>", 1)[0]
        self.assertIn("MetaV3", section)
        self.assertNotIn("仅原版", section)
        self.assertIn('setC("chkBattleSimRerank", mc.battle_sim_rerank !== false);',
                      (ui / "console.js").read_text(encoding="utf-8"))

    def test_board_verify_mode_control_and_ui_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            ctrl = StrongholdWebController(root_dir=root)
            self.assertEqual(ctrl.get_manual_control()["board_verify_mode"], "full")
            ok, _msg, st = ctrl.update_manual_control({"board_verify_mode": "high_risk"})
            self.assertTrue(ok)
            self.assertEqual(st["board_verify_mode"], "high_risk")
            self.assertEqual(ctrl.get_manual_control()["board_verify_mode"], "high_risk")
            # 非法值回落到保守全量模式
            ok2, _msg2, st2 = ctrl.update_manual_control({"board_verify_mode": "invalid_xyz"})
            self.assertTrue(ok2)
            self.assertEqual(st2["board_verify_mode"], "full")
        html = (Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
        js = (Path(__file__).resolve().parents[1] / "ui" / "console.js").read_text(encoding="utf-8")
        self.assertIn('id="chkBoardVerifyHighRisk"', html)
        self.assertIn("board_verify_mode", html)
        self.assertIn('setC("chkBoardVerifyHighRisk", mc.board_verify_mode === "high_risk");', js)
        for txt in (html, js):
            self.assertNotIn("\x7e", txt)
            self.assertNotIn("transition: all", txt)
            self.assertNotIn("aria-controls=", txt)

    def test_community_native_validation_messages_and_solo_card_copy(self) -> None:
        """校验 web_ui 错误提示包含全部社区原生模型 ID，且单人专用模型卡片不误导显示联机顺位。"""
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            wctrl = StrongholdWebController(root_dir=root)
            err_bad_id = wctrl._validate_alphaark_request(
                raw_brain="onnx", raw_model="unknown_native", raw_focus=""
            )
            err_coop_prefix = wctrl._validate_alphaark_request(
                raw_brain="onnx", raw_model="models/coop/alphaark", raw_focus=""
            )
            self.assertIsNotNone(err_bad_id)
            self.assertIsNotNone(err_coop_prefix)
            for mid in ("alphaark_cond_v031", "siracusa_v23", "victoria_v1"):
                self.assertIn(mid, err_bad_id)
            self.assertIn("alphaark_cond_v031", err_coop_prefix)
            self.assertNotIn("siracusa_v23", err_coop_prefix)
            self.assertNotIn("victoria_v1", err_coop_prefix)

        models_js = (ROOT / "ui" / "models.js").read_text(encoding="utf-8")
        self.assertIn('m.supports_coop === false', models_js)
        self.assertIn('适用模式：仅单人模式（不参与联机）', models_js)
        self.assertNotIn('<div class="coop-strats">联机策略顺位：', models_js)


if __name__ == "__main__":
    unittest.main()
