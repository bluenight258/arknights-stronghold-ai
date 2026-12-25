"""
===============================================================================
联机改造全链路离线回归测试（test_coop_overhaul.py）
===============================================================================
纯离线运行（绝不触碰设备、实机进程、在线配置与磁盘权重）：
  1. 通用最新 AI 模型展示表（仅保留原版 AlphaArk、血狼多策略、3 款最新通用 tiny3；
     旧十阵营联机策略、旧 generalist_v7、单人阵营专精与单策略专精移出展示表，磁盘权重保留）；
  2. 联机自动选策：复奏优先 -> 阿米娅第一备选 -> 已核实血狼兼容备选；抢选失败/确认键未亮/
     确认后仍留选策页时核实切换并热切真实支持备选的血狼多策略权重，权重缺失时安全暂停不硬跑；
  3. 联机 6 选项悬赏/奖励动态布局识别：覆盖 2x3 与 1x6 两种布局、文案/视觉双通道置灰保护、
     等待队友门控、未识别/乱码/错位重叠反例，以及本地真实游戏画面像素核验；
  4. 联机专属低延时与防误进单人：CLI + 前后端完整传递 play_mode，保持单人默认三选一与正常时序。
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_live  # noqa: E402
import web_ui  # noqa: E402
from agent.actions import ActionTimings, COOP_ACTION_TIMINGS  # noqa: E402
from agent.coop_support import (  # noqa: E402
    BLOODWOLF_SUPPORTED_SET,
    COOP_ALPHAARK_DEFAULT_FALLBACKS,
    COOP_BLOODWOLF_DEFAULT_FALLBACKS,
    COOP_DISABLED_PIPELINE_NODES,
    COOP_PIPELINE_POST_DELAYS_MS,
    PLAY_MODE_COOP,
    PLAY_MODE_SOLO,
    build_coop_strategy_priority,
    cluster_coop_reward_options,
    normalize_play_mode,
)
from agent.geometry import StrongholdGeometry  # noqa: E402
from agent.main import StrongholdAgentController  # noqa: E402
from agent.onnx_brain import resolve_data_dir  # noqa: E402
from agent.vision import (  # noqa: E402
    OcrBox,
    RewardDecisionReading,
    RewardOptionReading,
    StrategyCandidateReading,
    StrongholdVision,
)
from ui_sources import workbench_sources  # noqa: E402


class _DummyProc:
    def __init__(self) -> None:
        self.stdout = io.StringIO("")
        self._handle = 0

    def poll(self) -> int:
        return 0

    def wait(self, timeout=None) -> int:
        return 0


class _FakeJob:
    def __init__(self, val):
        self._val = val

    def wait(self):
        return self

    def get(self):
        return self._val


class _FakeController:
    """离屏伪设备控制器：按队列返回预置帧并记录点击坐标。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = list(frames)
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.info: dict = {}

    def post_screencap(self):
        frame = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        return _FakeJob(frame)

    def post_click(self, x: int, y: int):
        self.clicks.append((int(x), int(y)))
        return _FakeJob(True)

    def post_swipe(self, x0: int, y0: int, x1: int, y1: int, dur_ms: int = 300):
        self.swipes.append((int(x0), int(y0), int(x1), int(y1), int(dur_ms)))
        return _FakeJob(True)


def _draw_card_patch(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    active: bool = True,
) -> None:
    """在合成 1280x720 画面中绘制接近实机风格的卡片（亮白边框+青色高亮 vs 暗灰置灰）。"""
    if active:
        cv2.rectangle(img, (x0, y0), (x1, y1), (28, 28, 30), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (235, 235, 235), 2)
        # 模拟亮白标题文字带与青色高亮词条
        cv2.rectangle(img, (x0 + 18, y0 + 18), (x1 - 18, y0 + 38), (242, 242, 242), -1)
        cv2.rectangle(img, (x0 + 18, y0 + 62), (x0 + max(36, (x1 - x0) // 2), y0 + 78), (220, 195, 45), -1)
    else:
        cv2.rectangle(img, (x0, y0), (x1, y1), (34, 34, 34), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (78, 78, 78), 2)
        cv2.rectangle(img, (x0 + 18, y0 + 18), (x1 - 18, y0 + 38), (86, 86, 86), -1)


def _draw_confirm_btn(img: np.ndarray, cx: int, cy: int, *, lit: bool = True) -> None:
    color = (165, 200, 60) if lit else (65, 65, 65)
    cv2.rectangle(img, (cx - 60, cy - 20), (cx + 60, cy + 20), color, -1)


def _stub_alphaark_runtime(*, orig_ok: bool = True, st_ok: bool = False, bw_ok: bool = True, bw_err: str = "未安装血狼权重"):
    mod = types.ModuleType("agent.alphaark_runtime")
    mod.alphaark_status = lambda: {"available": orig_ok, "error": "" if orig_ok else "原版未就绪"}
    mod.stable_status = lambda: {"available": st_ok, "error": "" if st_ok else "未安装原版低换位"}
    mod.bloodwolf_status = lambda: {"available": bw_ok, "error": "" if bw_ok else bw_err}
    mod.damaztic_status = lambda: {"available": True, "error": ""}

    class _FakeAlphaArkError(RuntimeError):
        pass

    mod.AlphaArkError = _FakeAlphaArkError
    return mod


class TestUniversalCatalogAndModeRouting(unittest.TestCase):
    """通用最新 AI 模型目录清理、磁盘权重保留与前后端/CLI 联机模式传递。"""

    def test_catalog_contains_only_latest_universal_models_and_disk_weights_preserved(self) -> None:
        self.assertEqual(
            set(web_ui.MODEL_DISPLAY_CATALOG.keys()),
            {"solo20_junge_tiny3.onnx", "solo20_tiny3_recruit.onnx", "solo20_tiny3_facing.onnx"},
        )
        self.assertEqual(web_ui.COOP_MODEL_DISPLAY_CATALOG, {})
        # 确认原磁盘旧权重全部保留未被删除
        self.assertTrue((ROOT / "models" / "generalist_v7_2801.onnx").is_file())
        self.assertTrue((ROOT / "models" / "best.onnx").is_file())
        self.assertTrue((ROOT / "models" / "coop" / "victoria_v7_sb.onnx").is_file())

    def test_list_available_and_coop_models_share_exact_5_universal_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models" / "coop").mkdir(parents=True)
            (root / "models" / "alphaark_bloodwolf").mkdir(parents=True)
            (root / "models" / "alphaark_bloodwolf" / "manifest.json").write_text("{}", encoding="utf-8")
            (root / "models" / "alphaark_damaztic").mkdir(parents=True)
            (root / "models" / "alphaark_damaztic" / "manifest.json").write_text("{}", encoding="utf-8")
            # 写入新款、旧款、旧联机与中间检查点
            for fn in (
                "solo20_junge_tiny3.onnx",
                "solo20_tiny3_recruit.onnx",
                "solo20_tiny3_facing.onnx",
                "solo20_tiny3.onnx",
                "generalist_v7_2801.onnx",
                "victoria_v7_grid.onnx",
                "best.onnx",
            ):
                (root / "models" / fn).write_bytes(b"stub")
            (root / "models" / "coop" / "victoria_v7_sb.onnx").write_bytes(b"stub")

            wctrl = web_ui.StrongholdWebController(root_dir=root)
            stub_mod = _stub_alphaark_runtime(orig_ok=True, bw_ok=True)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_mod}):
                meta = wctrl.get_meta()
                solo_ids = [m["id"] for m in meta["models"]]
                coop_ids = [m["id"] for m in meta["coop_models"]]

            expected = [
                "alphaark",
                "alphaark_bloodwolf",
                "models/solo20_junge_tiny3.onnx",
                "models/solo20_tiny3_recruit.onnx",
                "models/solo20_tiny3_facing.onnx",
            ]
            self.assertEqual(solo_ids, expected)
            self.assertEqual(coop_ids, expected)
            self.assertNotIn("alphaark_stable", solo_ids)
            self.assertNotIn("alphaark_damaztic", solo_ids)
            self.assertNotIn("models/generalist_v7_2801.onnx", solo_ids)
            self.assertNotIn("models/victoria_v7_grid.onnx", solo_ids)
            self.assertNotIn("models/coop/victoria_v7_sb.onnx", coop_ids)
            self.assertTrue(meta["alphaark"]["bloodwolf_available"])
            self.assertFalse(meta["alphaark"]["stable_available"])
            self.assertEqual(meta["default_coop_fallbacks"]["alphaark"][:2], ["band_bonus", "band_amiya"])

            # 安装 alphaark_stable 后应排在 alphaark 与 alphaark_bloodwolf 之间
            (root / "models" / "alphaark_stable").mkdir(parents=True)
            (root / "models" / "alphaark_stable" / "manifest.json").write_text("{}", encoding="utf-8")
            stub_st = _stub_alphaark_runtime(orig_ok=True, st_ok=True, bw_ok=True)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_st}):
                meta_st = wctrl.get_meta()
                solo_st = [m["id"] for m in meta_st["models"]]
                coop_st = [m["id"] for m in meta_st["coop_models"]]
            expected_st = [
                "alphaark",
                "alphaark_stable",
                "alphaark_bloodwolf",
                "models/solo20_junge_tiny3.onnx",
                "models/solo20_tiny3_recruit.onnx",
                "models/solo20_tiny3_facing.onnx",
            ]
            self.assertEqual(solo_st, expected_st)
            self.assertEqual(coop_st, expected_st)
            self.assertTrue(meta_st["alphaark"]["stable_available"])
            self.assertEqual(meta_st["default_coop_fallbacks"]["alphaark_stable"][:2], ["band_bonus", "band_amiya"])

    def test_start_task_propagates_coop_mode_fallbacks_and_rejects_invalid_coop_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models" / "coop").mkdir(parents=True)
            (root / "models" / "alphaark_bloodwolf").mkdir(parents=True)
            (root / "models" / "alphaark_bloodwolf" / "manifest.json").write_text("{}", encoding="utf-8")
            (root / "models" / "solo20_junge_tiny3.onnx").write_bytes(b"stub")
            wctrl = web_ui.StrongholdWebController(root_dir=root)
            stub_mod = _stub_alphaark_runtime(orig_ok=True, bw_ok=True)
            captured: list[list[str]] = []

            def _fake_popen(cmd, **_kw):
                captured.append(list(cmd))
                return _DummyProc()

            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_mod}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=_fake_popen):
                # 1) 联机允许原版 alphaark，完整透传 --play-mode coop 与备选顺位
                ok1, msg1 = wctrl.start_task({
                    "mode": "auto",
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "strategy_fallbacks": ["band_bonus", "band_amiya", "band_ioleta"],
                })
                self.assertTrue(ok1, msg1)
                cmd1 = captured[-1]
                self.assertEqual(cmd1[cmd1.index("--play-mode") + 1], "coop")
                self.assertEqual(cmd1[cmd1.index("--strategy-fallbacks") + 1], "band_bonus,band_amiya,band_ioleta")
                self.assertNotIn("--decision-mode", cmd1)

                # 2) 联机允许血狼多策略 alphaark_bloodwolf，不传 --decision-mode
                ok2, msg2 = wctrl.start_task({
                    "mode": "auto",
                    "brain": "onnx",
                    "model_path": "alphaark_bloodwolf",
                    "zone": "coop",
                })
                self.assertTrue(ok2, msg2)
                cmd2 = captured[-1]
                self.assertEqual(cmd2[cmd2.index("--model") + 1], "alphaark_bloodwolf")
                self.assertEqual(cmd2[cmd2.index("--play-mode") + 1], "coop")
                self.assertNotIn("--decision-mode", cmd2)

                # 3) 联机允许通用 tiny3 ONNX
                ok3, msg3 = wctrl.start_task({
                    "mode": "auto",
                    "brain": "onnx",
                    "model_path": "models/solo20_junge_tiny3.onnx",
                    "play_mode": "coop",
                })
                self.assertTrue(ok3, msg3)
                cmd3 = captured[-1]
                self.assertEqual(cmd3[cmd3.index("--play-mode") + 1], "coop")

                # 4) 拒绝单策略专精 alphaark_damaztic 进联机、拒绝非法 models/coop/alphaark
                ok_dm, msg_dm = wctrl.start_task({
                    "mode": "auto",
                    "brain": "onnx",
                    "model_path": "alphaark_damaztic",
                    "play_mode": "coop",
                })
                self.assertFalse(ok_dm)
                self.assertIn("专精", msg_dm)

                ok_bad, msg_bad = wctrl.start_task({
                    "mode": "auto",
                    "brain": "onnx",
                    "model_path": "models/coop/alphaark",
                    "play_mode": "coop",
                })
                self.assertFalse(ok_bad)
                self.assertIn("models/coop/", msg_bad)

    def test_frontend_ui_contract_clean_and_no_forbidden_patterns(self) -> None:
        all_text = workbench_sources(ROOT / "ui")
        self.assertNotIn("\x7e", all_text, "ui 源码含禁止的裸半角波浪号")
        self.assertNotIn("transition: all", all_text, "ui 源码含禁止的 transition: all")
        self.assertNotIn("aria-controls=", all_text, "ui 源码含禁止的 aria-controls=")
        models_js = (ROOT / "ui" / "models.js").read_text("utf-8")
        self.assertIn("ALPHAARK_BLOODWOLF_ID", models_js)
        self.assertIn("play_mode: playMode", models_js)
        self.assertIn("strategy_fallbacks", models_js)
        self.assertNotIn('pivotCoopOpt.value = "pivot_coop"', models_js)


class TestCoopStrategyFallbackAndBloodwolfHandoff(unittest.TestCase):
    """联机自动选策：复奏优先、阿米娅第一备选、抢选失败复核与血狼权重兼容热切。"""

    def _make_controller(self, td: str) -> StrongholdAgentController:
        ctrl = StrongholdAgentController()
        ctrl._preview_path = Path(td) / "preview.png"
        ctrl._ai_state_path = Path(td) / "ai_state.json"
        ctrl._control_path = Path(td) / "manual_control.json"
        ctrl._override_path = Path(td) / "override.json"
        ctrl._preset_path = Path(td) / "presets.json"
        return ctrl

    def _cands(self) -> list[StrategyCandidateReading]:
        return [
            StrategyCandidateReading("band_bonus", "二重奏(复奏)", "复奏", 18, (220, 320), 0.96, "portrait"),
            StrategyCandidateReading("band_amiya", "众志合一(阿米娅)", "阿米娅", 25, (360, 320), 0.95, "portrait"),
            StrategyCandidateReading("band_ioleta", "统御号令(伊奥莱塔)", "伊奥莱塔", 29, (500, 320), 0.94, "portrait"),
        ]

    def test_priority_list_allows_all_strategies_for_alphaark_and_bloodwolf(self) -> None:
        prio = build_coop_strategy_priority(
            "alphaark",
            user_fallbacks=["band_bonus", "band_amedic", "band_amiya", "band_ioleta"],
        )
        # 原版与新版血狼已解除复奏锁定，均保留用户启用的全策略顺位
        self.assertEqual(prio, ("band_bonus", "band_amedic", "band_amiya", "band_ioleta"))
        # 开启 lock_strategy=True 时，人工锁定策略优先级高于默认与自定义顺位
        self.assertEqual(
            build_coop_strategy_priority(
                "alphaark",
                explicit_strategy="band_damaztic",
                user_fallbacks=["band_bonus", "band_amiya"],
                lock_strategy=True,
            ),
            ("band_damaztic",),
        )

    def test_custom_fallbacks_never_append_disabled_defaults(self) -> None:
        for model in ("alphaark", "alphaark_bloodwolf", "models/solo20_junge_tiny3.onnx"):
            with self.subTest(model=model):
                self.assertEqual(
                    build_coop_strategy_priority(model, user_fallbacks="band_ioleta,band_ioleta", explicit_strategy="band_amiya"),
                    ("band_ioleta",),
                )
                self.assertEqual(
                    build_coop_strategy_priority(model, user_fallbacks=["band_ioleta", "band_amiya"], explicit_strategy="band_amiya"),
                    ("band_amiya", "band_ioleta"),
                )
        self.assertEqual(
            build_coop_strategy_priority("alphaark_bloodwolf", user_fallbacks=["band_bonus", "band_amedic"]),
            ("band_bonus", "band_amedic"),
        )
        self.assertEqual(build_coop_strategy_priority("alphaark", user_fallbacks=[]), COOP_ALPHAARK_DEFAULT_FALLBACKS)
        self.assertEqual(
            build_coop_strategy_priority("alphaark_bloodwolf", user_fallbacks=[])[0],
            "band_bonus",
        )

    def test_disabled_fallback_not_picked_after_last_enabled_strategy_is_taken(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            cands = self._cands()
            brain = mock.MagicMock(is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=brain)
            ctrl._is_bloodwolf_weights_available = mock.MagicMock(return_value=(True, ""))
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(side_effect=[(True, cands, (1080, 620)), (False, [], None)])
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(
                side_effect=[("band_bonus", (1080, 620), False), ("band_amiya", (1080, 620), True)]
            )
            ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(return_value=cands)
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
            res = ctrl.execute_pick_strategy(None, dev, {
                "model_path": "alphaark", "play_mode": "coop", "strategy_fallbacks": ["band_bonus"],
            })
            self.assertIsNone(res.get("picked"))
            self.assertEqual(dev.clicks, [cands[0].tap_point])
            self.assertIsNone(ctrl._match_alphaark_handoff_model)
            brain.set_strategy.assert_not_called()

    def test_no_enabled_candidate_cannot_fall_back_to_model_or_force_continue(self) -> None:
        for model in ("alphaark_bloodwolf", "models/solo20_junge_tiny3.onnx"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
                ctrl = self._make_controller(td)
                ctrl.set_play_mode(PLAY_MODE_COOP)
                brain = mock.MagicMock(model_only=False, avoid_covenants=set())
                brain.predict_opening_strategy.return_value = ("band_amiya", 1.0)
                ctrl._get_brain = mock.Mock(return_value=brain)
                ctrl._is_force_continue = mock.Mock(return_value=True)
                disabled = replace(self._cands()[1], source="ocr")
                ctrl.vision.read_strategy_pick_screen = mock.Mock(return_value=(True, [disabled], (1080, 620)))
                ctrl.vision.read_strategy_detail_panel = mock.Mock(return_value=("band_amiya", (1080, 620), True))
                dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
                res = ctrl.execute_pick_strategy(None, dev, {
                    "model_path": model, "play_mode": "coop", "strategy_fallbacks": ["band_ioleta"],
                    "strategy_id": "band_amiya",
                })
                self.assertIsNone(res["picked"])
                self.assertEqual(dev.clicks, [])
                brain.predict_opening_strategy.assert_not_called()
                brain.set_strategy.assert_not_called()

    def test_disabled_detail_never_confirmed_on_portrait_or_ocr(self) -> None:
        for source in ("portrait", "ocr"):
            for model in ("alphaark", "alphaark_bloodwolf", "models/solo20_junge_tiny3.onnx"):
                with self.subTest(source=source, model=model), tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
                    ctrl = self._make_controller(td)
                    ctrl.set_play_mode(PLAY_MODE_COOP)
                    brain = mock.MagicMock(model_only=False, avoid_covenants=set())
                    ctrl._get_brain = mock.Mock(return_value=brain)
                    ctrl._is_bloodwolf_weights_available = mock.Mock(return_value=(True, ""))
                    cands = [replace(c, source=source) for c in self._cands()]
                    ctrl.vision.read_strategy_pick_screen = mock.Mock(return_value=(True, cands, (1080, 620)))
                    ctrl.vision.read_strategy_detail_panel = mock.Mock(return_value=("band_amiya", (1080, 620), True))
                    dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
                    res = ctrl.execute_pick_strategy(None, dev, {
                        "model_path": model, "play_mode": "coop", "strategy_fallbacks": ["band_ioleta"],
                        "strategy_id": "band_amiya",
                    })
                    self.assertIsNone(res["picked"])
                    self.assertEqual(dev.clicks, [cands[2].tap_point])
                    self.assertIsNone(ctrl.match_strategy_id)
                    self.assertIsNone(ctrl._match_alphaark_handoff_model)
                    brain.set_strategy.assert_not_called()

    def test_coop_restricted_choice_needs_detail_identity_before_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            brain = mock.MagicMock(model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.Mock(return_value=brain)
            ctrl.vision.read_strategy_pick_screen = mock.Mock(return_value=(True, self._cands(), (1080, 620)))
            ctrl.vision.read_strategy_detail_panel = mock.Mock(return_value=(None, (1080, 620), True))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
            res = ctrl.execute_pick_strategy(None, dev, {
                "model_path": "alphaark", "play_mode": "coop", "strategy_fallbacks": ["band_bonus"],
            })
            self.assertIsNone(res["picked"])
            self.assertEqual(dev.clicks, [self._cands()[0].tap_point])
            brain.set_strategy.assert_not_called()

    def test_coop_alphaark_keeps_original_when_bonus_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            cands = self._cands()
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[(True, cands, (1080, 620)), (False, [], None)]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1080, 620), True))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)

            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(None, dev, {
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "dry_run": False,
                })

            self.assertEqual(res["picked"], "band_bonus")
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertIsNone(ctrl._match_alphaark_handoff_model)
            fake_orig.set_strategy.assert_called_with("band_bonus")

    def test_coop_alphaark_falls_back_to_amiya_on_original_weights_when_bonus_occupied(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            cands = self._cands()
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl._is_bloodwolf_weights_available = mock.MagicMock(return_value=(False, "缺失血狼权重不影响原版"))
            # 第 1 次点复奏 -> 确认键未亮（已被队友抢选）；第 2 次点阿米娅 -> 亮起并确认后离开选策页，保持原版权重直跑
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[(True, cands, (1080, 620)), (False, [], None)]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(
                side_effect=[
                    ("band_bonus", (1080, 620), False),
                    ("band_amiya", (1080, 620), True),
                ]
            )
            ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(return_value=cands)
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 6)

            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(None, dev, {
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "dry_run": False,
                })

            self.assertEqual(res["picked"], "band_amiya")
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertEqual(ctrl.match_strategy_id, "band_amiya")
            self.assertIsNone(ctrl._match_alphaark_handoff_model)
            fake_orig.set_strategy.assert_called_with("band_amiya")
            # 后续同局运行依然保持原版权重，不自动热切血狼
            self.assertEqual(
                ctrl._resolve_alphaark_runtime_model("alphaark", play_mode=PLAY_MODE_COOP, strategy_id="band_amiya"),
                "alphaark",
            )

    def test_coop_alphaark_retries_amiya_when_confirm_snatched_mid_click(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            cands = self._cands()
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl._is_bloodwolf_weights_available = mock.MagicMock(return_value=(False, "缺失血狼权重不影响原版"))
            # 复奏点确认后仍停留在选策页（被队友抢走）-> 实选核验失败 -> 立刻切阿米娅并保持原版权重离开选策页
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[
                    (True, cands, (1080, 620)),
                    (True, cands, (1080, 620)),  # 复奏确认后仍留选策页
                    (False, [], None),           # 阿米娅确认后离开选策页
                ]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(
                side_effect=[
                    ("band_bonus", (1080, 620), True),
                    ("band_amiya", (1080, 620), True),
                ]
            )
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 8)

            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(None, dev, {
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "dry_run": False,
                })

            self.assertEqual(res["picked"], "band_amiya")
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertIn("band_bonus", ctrl._unavailable_strategies)
            self.assertIsNone(ctrl._match_alphaark_handoff_model)

    def test_coop_alphaark_runs_amiya_even_when_bloodwolf_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_controller(td)
            ctrl.set_play_mode(PLAY_MODE_COOP)
            cands = [
                StrategyCandidateReading("band_amiya", "众志合一(阿米娅)", "阿米娅", 25, (360, 320), 0.95, "portrait"),
            ]
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl._is_bloodwolf_weights_available = mock.MagicMock(return_value=(False, "缺少 models/alphaark_bloodwolf"))
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, cands, (1080, 620)))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 2)

            res = ctrl.execute_pick_strategy(None, dev, {
                "brain": "onnx",
                "model_path": "alphaark",
                "play_mode": "coop",
                "dry_run": True,
            })
            self.assertEqual(res["picked"], "band_amiya")
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertIsNone(ctrl._match_alphaark_handoff_model)


class TestCoopSixOptionRewardAndBountyOcr(unittest.TestCase):
    """联机 6 选项悬赏/奖励动态布局识别（2x3 & 1x6）、置灰保护、错位/未识别反例与实机图核验。"""

    def setUp(self) -> None:
        data_dir = resolve_data_dir()
        self.vision = StrongholdVision(StrongholdGeometry(data_dir), data_dir)

    def test_2x3_six_option_layout_with_visual_and_text_grayout_protection(self) -> None:
        img = np.full((720, 1280, 3), 24, dtype=np.uint8)
        boxes: list[OcrBox] = []
        # 2 行 x 3 列，共 6 张悬赏卡；其中 #1 视觉置灰、#4 文案标注「已被选择」
        coords = [
            (120, 130, 390, 310),
            (465, 130, 735, 310),
            (810, 130, 1080, 310),
            (120, 355, 390, 535),
            (465, 355, 735, 535),
            (810, 355, 1080, 535),
        ]
        specs = [
            ("悬赏·持续I", "为自身接下来两场作战添加1只敌军，将其击倒者获得1资金", False, False),   # 视觉置灰
            ("悬赏·损伤II", "为自身接下来两场作战添加1只无畏盟清扫小队，将其击倒者获得2资金", True, False),
            ("悬赏·强攻III", "为自身接下来两场作战添加1只重装敌军，将其击倒者获得3资金", True, False),
            ("悬赏·持续I", "已被选择 为自身接下来两场作战添加1只敌军，获得1资金", True, True),        # 文案置灰
            ("悬赏·轻甲I", "为自身接下来两场作战添加1只萨卡兹枯朽战士，将其击倒者获得1资金", True, False),  # 最优活跃低难
            ("悬赏·突袭II", "当前选择 为自身接下来两场作战添加1只控潮术师，将其击倒者获得2资金", True, False), # 当前选择仍可选
        ]
        for (x0, y0, x1, y1), (title, desc, active_vis, _taken_txt) in zip(coords, specs):
            _draw_card_patch(img, x0, y0, x1, y1, active=active_vis)
            boxes.append(OcrBox(title, x0 + 80, y0 + 20, 140, 26, 0.98))
            boxes.append(OcrBox(desc[:18], x0 + 18, y0 + 70, 220, 24, 0.96))
            boxes.append(OcrBox(desc[18:], x0 + 18, y0 + 98, 220, 24, 0.96))
        _draw_confirm_btn(img, 626, 625, lit=True)
        boxes.append(OcrBox("确认选择", 576, 610, 100, 30, 0.99))
        # 右侧干扰 HUD
        boxes.append(OcrBox("收起", 1215, 330, 50, 30, 0.99))

        res = cluster_coop_reward_options(
            img, boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers, option_cls=RewardOptionReading
        )
        self.assertEqual(res.layout, "coop_2x3")
        self.assertFalse(res.waiting_for_others)
        self.assertEqual(len(res.all_options), 6)
        self.assertEqual(len(res.selectable_options), 4)
        self.assertFalse(res.all_options[0].available)
        self.assertIn("visual_grayed", res.all_options[0].unavailable_reason)
        self.assertFalse(res.all_options[3].available)
        self.assertEqual(res.all_options[3].unavailable_reason, "text_taken")
        # 「当前选择」的 #6 卡片必须保持可选
        self.assertTrue(res.all_options[5].available)
        # 活跃卡中最低资金/低难的 #5（col_idx=4）排第一，且 tap_point 严格落在该卡观测框内
        top = res.selectable_options[0]
        self.assertEqual(top.col_idx, 4)
        self.assertTrue(465 <= top.tap_point[0] <= 735 and 355 <= top.tap_point[1] <= 535)
        self.assertTrue(res.confirm_lit)

    def test_1x6_single_row_six_option_layout_and_grayout_protection(self) -> None:
        img = np.full((720, 1280, 3), 22, dtype=np.uint8)
        boxes: list[OcrBox] = []
        # 1 行 x 6 列紧凑卡片
        for i in range(6):
            x0 = 42 + i * 194
            x1 = x0 + 174
            y0, y1 = 210, 470
            is_active = i not in (1, 4)
            _draw_card_patch(img, x0, y0, x1, y1, active=is_active)
            title = f"装备补给#{i + 1}" if i != 2 else "精锐战术补给"
            desc = "最大可部署人数+1" if i == 2 else ("已占用" if i == 4 else f"获得{i + 1}资金")
            boxes.append(OcrBox(title, x0 + 16, y0 + 24, 140, 26, 0.98))
            boxes.append(OcrBox(desc, x0 + 16, y0 + 78, 140, 26, 0.96))
        _draw_confirm_btn(img, 640, 610, lit=True)
        boxes.append(OcrBox("确认选择", 590, 595, 100, 30, 0.99))

        res = cluster_coop_reward_options(
            img, boxes, kind="tactical_reward", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers, option_cls=RewardOptionReading
        )
        self.assertEqual(res.layout, "coop_1x6")
        self.assertEqual(len(res.all_options), 6)
        self.assertEqual(len(res.selectable_options), 4)
        self.assertFalse(res.all_options[1].available)
        self.assertFalse(res.all_options[4].available)
        # +1 部署上限的 #3（col_idx=2）排第一
        self.assertEqual(res.selectable_options[0].col_idx, 2)

    def test_negative_cases_waiting_unrecognized_garbled_and_misaligned(self) -> None:
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 1) 等待其他博士选择 -> 门控返回 waiting_for_others=True 且 options=[]
        wait_boxes = [
            OcrBox("等待其他博士选择", 500, 580, 240, 30, 0.99),
            OcrBox("悬赏·持续I", 200, 240, 120, 26, 0.95),
        ]
        res_wait = cluster_coop_reward_options(
            blank, wait_boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers, option_cls=RewardOptionReading
        )
        self.assertTrue(res_wait.waiting_for_others)
        self.assertEqual(res_wait.selectable_options, [])

        # 2) 纯乱码/空框 -> 不猜造任何默认坐标
        garbled_boxes = [OcrBox("...", 200, 240, 30, 20, 0.5), OcrBox("---", 520, 240, 30, 20, 0.5)]
        res_empty = cluster_coop_reward_options(
            blank, garbled_boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers, option_cls=RewardOptionReading
        )
        self.assertEqual(res_empty.selectable_options, [])

        # 3) 严重重叠错位（> 6 个异常碎片聚类）-> 拒绝点击
        too_many_boxes = [OcrBox(f"卡{i}", 60 + i * 140, 240, 100, 28, 0.95) for i in range(8)]
        res_mis = cluster_coop_reward_options(
            blank, too_many_boxes, kind="tactical_reward", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers, option_cls=RewardOptionReading
        )
        self.assertEqual(res_mis.layout, "coop_misaligned")
        self.assertEqual(res_mis.selectable_options, [])

    def test_real_local_bounty_screenshot_pixels_and_solo_default_unchanged(self) -> None:
        real_img_path = ROOT / "debug" / "relay1216" / "reg15_r2_reward_0217" / "last_self_check.png"
        self.assertTrue(real_img_path.is_file(), "缺少本地真实悬赏截图素材")
        img = cv2.imdecode(np.fromfile(str(real_img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        h, w = img.shape[:2]

        # 对齐实机画面中的 3 张悬赏卡与右侧 HUD 噪声
        top_boxes = [OcrBox("悬赏决策", int(w * 0.14), int(h * 0.04), int(w * 0.13), int(h * 0.06), 0.99)]
        body_boxes = [
            OcrBox("悬赏·持续I", int(w * 0.22), int(h * 0.40), int(w * 0.09), int(h * 0.04), 0.98),
            OcrBox("为自身接下来两场作战添加1只萨卡", int(w * 0.14), int(h * 0.50), int(w * 0.20), int(h * 0.03), 0.96),
            OcrBox("兹枯朽战士，将其击倒者获得1资金", int(w * 0.14), int(h * 0.54), int(w * 0.20), int(h * 0.03), 0.96),
            OcrBox("悬赏·损伤II", int(w * 0.49), int(h * 0.40), int(w * 0.09), int(h * 0.04), 0.98),
            OcrBox("为自身接下来两场作战添加1只无畏", int(w * 0.41), int(h * 0.50), int(w * 0.20), int(h * 0.03), 0.96),
            OcrBox("盟清扫小队，将其击倒者获得2资金", int(w * 0.41), int(h * 0.54), int(w * 0.20), int(h * 0.03), 0.96),
            OcrBox("悬赏·损伤II", int(w * 0.76), int(h * 0.40), int(w * 0.09), int(h * 0.04), 0.98),
            OcrBox("为自身接下来两场作战添加1只控潮", int(w * 0.68), int(h * 0.50), int(w * 0.20), int(h * 0.03), 0.96),
            OcrBox("术师，将其击倒者获得2资金", int(w * 0.68), int(h * 0.54), int(w * 0.19), int(h * 0.03), 0.96),
            OcrBox("收起", int(w * 0.95), int(h * 0.50), int(w * 0.04), int(h * 0.05), 0.99),
            OcrBox("可放置角色: 4", int(w * 0.89), int(h * 0.64), int(w * 0.10), int(h * 0.03), 0.95),
        ]

        with mock.patch.object(self.vision, "_run_ocr", side_effect=[top_boxes, body_boxes]):
            solo_rd = self.vision.read_reward_decision_screen(None, img)
        self.assertIsNotNone(solo_rd)
        self.assertEqual(solo_rd.layout, "solo_3")
        self.assertEqual(len(solo_rd.options), 3)
        self.assertEqual(solo_rd.options[0].col_idx, 0)

        with mock.patch.object(self.vision, "_run_ocr", side_effect=[top_boxes, body_boxes]):
            coop_rd = self.vision.read_reward_decision_screen(None, img, coop_mode=True)
        self.assertIsNotNone(coop_rd)
        self.assertEqual(coop_rd.layout, "coop_1x3")
        # 真实画面像素下 3 张活跃卡都不应被误判置灰，且收起/可放置角色 HUD 全部被滤除
        self.assertEqual(len(coop_rd.options), 3)
        self.assertTrue(all(o.available for o in coop_rd.options))
        self.assertEqual(coop_rd.options[0].col_idx, 0)

    def test_all_dim_cards_blocked_without_bright_reference(self) -> None:
        for count in (1, 3, 6):
            with self.subTest(count=count):
                img = np.full((720, 1280, 3), 22, dtype=np.uint8)
                boxes = []
                for i in range(count):
                    x, y = 160 + 330 * (i % 3), 145 + 210 * (i // 3)
                    _draw_card_patch(img, x, y, x + 270, y + 180, active=False)
                    boxes.extend([OcrBox("悬赏·持续I", x + 80, y + 20, 140, 26, 0.98),
                                  OcrBox("获得1资金", x + 18, y + 70, 220, 24, 0.96)])
                res = cluster_coop_reward_options(
                    img, boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers,
                    option_cls=RewardOptionReading,
                )
                self.assertEqual(len(res.all_options), count)
                self.assertEqual(res.selectable_options, [])
                self.assertTrue(all("visual_grayed" in o.unavailable_reason for o in res.all_options))

    def test_waiting_text_overrides_bright_confirm_button(self) -> None:
        img = np.full((720, 1280, 3), 22, dtype=np.uint8)
        _draw_card_patch(img, 180, 190, 450, 370)
        _draw_confirm_btn(img, 626, 625)
        boxes = [OcrBox("悬赏·持续I", 260, 210, 140, 26, 0.98), OcrBox("获得1资金", 198, 260, 220, 24, 0.96),
                 OcrBox("等待其他博士选择", 500, 560, 240, 30, 0.99), OcrBox("确认选择", 576, 610, 100, 30, 0.99)]
        res = cluster_coop_reward_options(
            img, boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers,
            option_cls=RewardOptionReading,
        )
        self.assertTrue(res.waiting_for_others)
        self.assertEqual(res.selectable_options, [])

    def test_only_sparse_bright_text_distinguishes_active_from_dim_card(self) -> None:
        img = np.full((720, 1280, 3), 30, dtype=np.uint8)
        boxes = []
        for x, value in ((180, 230), (510, 88)):
            cv2.putText(img, "ABC", (x + 70, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (value,) * 3, 2)
            boxes.extend([OcrBox("悬赏·持续I", x + 65, 210, 140, 26, 0.98),
                          OcrBox("获得1资金", x + 18, 260, 220, 24, 0.96)])
        img[580:670, 550:700] = 0
        boxes.append(OcrBox("确认选择", 576, 610, 100, 30, 0.99))
        res = cluster_coop_reward_options(
            img, boxes, kind="bounty", matcher=self.vision.matcher, equip_tiers=self.vision._equip_tiers,
            option_cls=RewardOptionReading,
        )
        self.assertEqual([o.available for o in res.all_options], [True, False])
        self.assertFalse(res.confirm_lit)

    def test_coop_reward_exhaustion_never_commits_an_unconfirmed_pick(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        btn = (626, 625)
        for count, point, lit in ((1, btn, False), (2, btn, False), (6, btn, False), (1, btn, True), (1, None, False)):
            with self.subTest(count=count, point=point, lit=lit), tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
                ctrl = StrongholdAgentController()
                ctrl._preview_path = Path(td) / "preview.png"
                ctrl._save_ai_memory_snapshot = mock.Mock()
                previous = {"picked": "上一轮"}
                ctrl._last_reward_info = previous
                opts = [RewardOptionReading(i, f"奖励{i}", (200 + 120 * i, 220), 10 - i, "获得1资金") for i in range(count)]
                rd = RewardDecisionReading("bounty", "悬赏决策", opts, point, "coop_2x3", False, lit)
                ctrl.vision.read_reward_decision_screen = mock.Mock(return_value=rd)
                dev = _FakeController([frame])
                res = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
                self.assertIsNone(res["picked"])
                self.assertEqual(res["reason"], "reward_unconfirmed")
                self.assertIs(ctrl._last_reward_info, previous)
                ctrl._save_ai_memory_snapshot.assert_not_called()
                expected = [o.tap_point for o in opts]
                if lit or point is None:
                    expected.append(point or opts[0].tap_point)
                self.assertEqual(dev.clicks, expected)

    def test_coop_reward_empty_capture_cannot_confirm_success(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        opt = RewardOptionReading(0, "悬赏", (250, 220), 20.0, "获得1资金")
        rd = RewardDecisionReading("bounty", "悬赏决策", [opt], (626, 625), "coop_2x3", False, True)
        for frames in ([frame, None], [frame, frame, np.empty((0, 0, 3), dtype=np.uint8)]):
            with self.subTest(n=len(frames)), tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
                ctrl = StrongholdAgentController()
                ctrl._preview_path = Path(td) / "preview.png"
                ctrl.vision.read_reward_decision_screen = mock.Mock(return_value=rd)
                res = ctrl.execute_pick_reward(None, _FakeController(frames), {"play_mode": "coop"})
                self.assertIsNone(res["picked"])
                self.assertEqual(res["reason"], "empty_frame")
                self.assertIsNone(ctrl._last_reward_info)

    def test_coop_reward_dry_run_and_stale_confirm_cannot_commit(self) -> None:
        opt = RewardOptionReading(0, "悬赏", (250, 220), 20.0, "获得1资金")
        rd = RewardDecisionReading("bounty", "悬赏决策", [opt], (626, 625), "coop_2x3", False, True)
        with tempfile.TemporaryDirectory() as td, mock.patch("time.sleep"):
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._save_ai_memory_snapshot = mock.Mock()
            ctrl.vision.read_reward_decision_screen = mock.Mock(side_effect=[rd, rd, replace(rd, options=[])])
            dev = _FakeController([np.full((720, 1280, 3), 24, dtype=np.uint8)])
            preview = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop", "dry_run": True})
            self.assertEqual(preview["picked"], opt.label)
            self.assertEqual(dev.clicks, [])
            res = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
            self.assertIsNone(res["picked"])
            self.assertEqual(dev.clicks, [opt.tap_point])
            self.assertIsNone(ctrl._last_reward_info)
            ctrl._save_ai_memory_snapshot.assert_not_called()

    def test_execute_pick_reward_coop_retries_next_when_confirm_unlit_and_blocks_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._ai_state_path = Path(td) / "ai_state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl.set_play_mode(PLAY_MODE_COOP)

            o0 = RewardOptionReading(0, "悬赏·持续I", (250, 220), 20.0, "获得1资金", True, "", "coop_2x3")
            o1 = RewardOptionReading(1, "悬赏·损伤II", (600, 220), 10.0, "获得2资金", True, "", "coop_2x3")
            rd_initial = RewardDecisionReading("bounty", "悬赏决策", [o0, o1], (626, 625), "coop_2x3", False, True)
            rd_unlit = RewardDecisionReading("bounty", "悬赏决策", [o0, o1], (626, 625), "coop_2x3", False, False)
            rd_lit = RewardDecisionReading("bounty", "悬赏决策", [o1], (626, 625), "coop_2x3", False, True)
            ctrl.vision.read_reward_decision_screen = mock.MagicMock(side_effect=[rd_initial, rd_unlit, rd_lit, None])
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)

            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_reward(None, dev, {"brain": "onnx", "model_path": "models/solo20_junge_tiny3.onnx", "play_mode": "coop"})

            self.assertEqual(res["picked"], "悬赏·损伤II")
            self.assertEqual(dev.clicks, [(250, 220), (600, 220), (626, 625)])

            # 反例：无可用选项时绝不点击任何坐标
            rd_none = RewardDecisionReading("bounty", "悬赏决策", [], None, "coop_misaligned", False, False, (), ("overlap",))
            ctrl.vision.read_reward_decision_screen = mock.MagicMock(return_value=rd_none)
            dev2 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
            res2 = ctrl.execute_pick_reward(None, dev2, {"brain": "onnx", "model_path": "models/solo20_junge_tiny3.onnx", "play_mode": "coop"})
            self.assertIsNone(res2["picked"])
            self.assertEqual(res2["reason"], "no_selectable_options")
            self.assertEqual(dev2.clicks, [])


class TestCoopTimingsPipelineAndSoloProtection(unittest.TestCase):
    """联机独立低延时、禁止误进单人、保留交易安全与单人默认零改动。"""

    def test_coop_pipeline_override_disables_solo_entry_and_tightens_delays_only_in_coop(self) -> None:
        common = {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop"}
        coop_ovr = run_live._auto_flow_override(True, common, play_mode=PLAY_MODE_COOP)
        solo_ovr = run_live._auto_flow_override(True, {**common, "play_mode": "solo"}, play_mode=PLAY_MODE_SOLO)

        for disabled_node in COOP_DISABLED_PIPELINE_NODES:
            self.assertEqual(coop_ovr[disabled_node]["enabled"], False)
            self.assertNotIn(disabled_node, solo_ovr)

        for node_name, expected_ms in COOP_PIPELINE_POST_DELAYS_MS.items():
            self.assertEqual(coop_ovr[node_name]["post_delay"], expected_ms)
            self.assertNotIn("post_delay", solo_ovr.get(node_name, {}))

        # 确认默认单人 ActionTimings 不变，联机 COOP_ACTION_TIMINGS 紧凑且保留完整卖牌重试安全
        solo_t = ActionTimings()
        self.assertEqual(solo_t.post_buy_wait_ms, 380)
        self.assertEqual(solo_t.action_interval_ms, 90)
        self.assertLess(COOP_ACTION_TIMINGS.post_buy_wait_ms, solo_t.post_buy_wait_ms)
        self.assertLess(COOP_ACTION_TIMINGS.action_interval_ms, solo_t.action_interval_ms)
        self.assertGreaterEqual(COOP_ACTION_TIMINGS.max_sell_retries, 3)

    def test_execute_match_flow_blocks_solo_entry_in_coop_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._ai_state_path = Path(td) / "ai_state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl.set_play_mode(PLAY_MODE_COOP)
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])

            for step in ("enter_solo", "start_sim"):
                res = ctrl.execute_match_flow(None, dev, {"step": step, "label": "单人入口", "play_mode": "coop"})
                self.assertFalse(res["clicked"])
                self.assertEqual(res["reason"], "coop_blocks_solo_entry")
            self.assertEqual(dev.clicks, [])

    def test_normalize_play_mode_defaults_solo(self) -> None:
        self.assertEqual(normalize_play_mode(), PLAY_MODE_SOLO)
        self.assertEqual(normalize_play_mode("coop"), PLAY_MODE_COOP)
        self.assertEqual(normalize_play_mode(None, coop_flag=True), PLAY_MODE_COOP)
        self.assertEqual(normalize_play_mode(None, game_mode="mode_multi_abyss"), PLAY_MODE_COOP)
        self.assertEqual(normalize_play_mode(None, game_mode="mode_single_20"), PLAY_MODE_SOLO)

    def test_alphaark_pick_reward_supports_six_coop_options_and_filters_grayed(self) -> None:
        from agent.alphaark_policy import AlphaArkBrain

        choices = json.loads((ROOT / "models" / "alphaark" / "data" / "choices.json").read_text("utf-8"))
        bounties = choices["cards"]["bounty"][:6]
        self.assertEqual(len(bounties), 6)

        opts = [
            RewardOptionReading(
                col_idx=i,
                label=b["name"],
                tap_point=(150 + i * 180, 320),
                score=10.0,
                raw_text=f"{b['name']} {b['desc']}",
                available=(i != 1),  # 第 2 张已置灰
                unavailable_reason="visual_grayed" if i == 1 else "",
                layout="coop_1x6",
            )
            for i, b in enumerate(bounties)
        ]
        reading = RewardDecisionReading(
            kind="bounty",
            title="悬赏决策",
            options=opts,
            confirm_point=(640, 620),
            layout="coop_1x6",
        )
        fake_runner = mock.MagicMock()

        def _req(op, state=None):
            if op == "status":
                return {"econ": "0.3.2", "placement": "0.2.0", "scorer": "0.1.0"}
            if op == "catalog":
                return {"operators": [], "items": []}
            if op == "card":
                # 确认置灰项已被过滤，仅向引擎送入 5 张可选卡
                self.assertEqual(len(state["cards"]), 5)
                return {"ranked": [{"kind": "card", "idx": 2, "logit": 1.2}]}
            raise AssertionError(op)

        fake_runner.request.side_effect = _req
        br = AlphaArkBrain(data_dir=resolve_data_dir(), runner=fake_runner, variant="alphaark_bloodwolf")
        picked = br.pick_reward(reading)
        # 跳过 col_idx=1 后，第 3 个可用项对应 col_idx=3
        self.assertEqual(picked.col_idx, 3)

    def test_cli_main_passes_play_mode_and_strategy_fallbacks(self) -> None:
        captured: dict = {}

        def _fake_run_task(mode, **kwargs):
            captured["mode"] = mode
            captured.update(kwargs)
            return 0

        argv = [
            "run_live.py",
            "--mode", "dry",
            "--brain", "onnx",
            "--model", "alphaark",
            "--play-mode", "coop",
            "--strategy-fallbacks", "band_bonus,band_amiya,band_ioleta",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(run_live, "run_task", side_effect=_fake_run_task):
            rc = run_live.main()
        self.assertEqual(rc, 0)
        self.assertEqual(captured["play_mode"], "coop")
        self.assertEqual(captured["strategy_fallbacks"], "band_bonus,band_amiya,band_ioleta")

    def test_coop_handoff_strategy_not_overwritten_by_startup_cfg(self) -> None:
        """联机开局复奏被抢并热切血狼+阿米娅后，后续休整回合不得被启动配置 strategy_id=band_bonus 覆盖。"""
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode("coop")
        ctrl._is_bloodwolf_weights_available = mock.MagicMock(return_value=(True, ""))
        ctrl.match_strategy_id = "band_amiya"
        ctrl._match_alphaark_handoff_model = "alphaark_bloodwolf"
        ctrl._match_alphaark_handoff_reason = "复奏被抢，已切阿米娅"

        seen_calls: list[tuple[str, str | None]] = []
        seen_strategies: list[str] = []
        fake_brain = mock.MagicMock()
        fake_brain.active_engine_name = "AlphaArk · 血狼无复奏多策略版"
        fake_brain.is_alphaark = False
        fake_brain.model_only = False
        fake_brain.avoid_covenants = set()
        fake_brain._override_locked_fields = set()
        fake_brain.env = mock.MagicMock()
        fake_brain.env.catalog = mock.MagicMock(maps={})
        fake_brain.env.strategy_id = ""
        fake_brain.set_strategy.side_effect = lambda sid: seen_strategies.append(sid)

        def _fake_get_brain(brain_mode, model_path, **kw):
            seen_calls.append((model_path, kw.get("difficulty_mode")))
            return fake_brain

        fake_controller = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
        ctrl._get_brain = _fake_get_brain
        ctrl.vision.read_state = mock.MagicMock(return_value=mock.MagicMock(is_rest_phase=False, is_ready=False, is_battle=True))
        ctrl._run_rest_turn(
            None,
            fake_controller,
            {
                "brain": "onnx",
                "model_path": "alphaark",
                "play_mode": "coop",
                "strategy_id": "band_bonus",
                "dry_run": True,
                "auto_ready": False,
            },
        )
        self.assertEqual(seen_calls, [("alphaark", "mode_multi_abyss")])
        self.assertEqual(seen_strategies, ["band_amiya"])

    def test_coop_strategy_snatched_on_first_page_scrolls_to_find_amiya(self) -> None:
        """首屏只有复奏和靠后备选（阿米娅在第二页），复奏确认键未亮时向下补翻找到阿米娅并保持原版权重直跑。"""
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode("coop")
        fake_orig = mock.MagicMock()
        fake_orig.active_engine_name = "AlphaArk"
        fake_orig.avoid_covenants = set()
        fake_orig._override_locked_fields = set()
        ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
        page1 = [
            StrategyCandidateReading("band_bonus", "复奏", "发起人", 25, (300, 260), 0.96, "portrait"),
            StrategyCandidateReading("band_bond", "同心协力", "发起人", 25, (480, 260), 0.93, "portrait"),
        ]
        page2 = [
            StrategyCandidateReading("band_amiya", "阿米娅", "阿米娅", 25, (320, 360), 0.95, "portrait"),
        ]
        ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
            side_effect=[
                (True, page1, (1080, 620)),  # 初始首屏（快停，因为复奏在首屏）
                (False, [], None),           # 阿米娅点确认后成功离页
            ]
        )
        ctrl.vision.read_strategy_detail_panel = mock.MagicMock(
            side_effect=[
                ("band_bonus", (1080, 620), False),  # 复奏已被队友占用 -> 确认键未亮
                ("band_amiya", (1080, 620), True),   # 补翻找到阿米娅 -> 确认键高亮
            ]
        )
        ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(
            side_effect=[
                page1,  # 复奏未亮后重扫展开态当前屏
                page2,  # 向下补翻后扫出第二页的阿米娅
            ]
        )
        fc = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
        with mock.patch("agent.vision.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()):
            res = ctrl.execute_pick_strategy(
                None,
                fc,
                {
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "strategy_fallbacks": "band_bonus,band_amiya,band_bond",
                },
            )
        self.assertTrue(res["confirmed"])
        self.assertEqual(res["picked"], "band_amiya")
        self.assertEqual(res["runtime_model"], "alphaark")
        self.assertEqual(ctrl.match_strategy_id, "band_amiya")
        self.assertIsNone(ctrl._match_alphaark_handoff_model)
        self.assertGreaterEqual(res["scrolls"], 1)

    def test_coop_reward_post_confirm_snatch_retries_next_option(self) -> None:
        """联机 6 选奖励点击确认瞬间被队友抢走（仍停留本奖励页），应在同一次执行内排除原列改选次优项。"""
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode("coop")
        opt1 = RewardOptionReading(0, "高分悬赏A", (250, 260), 90.0, "高分悬赏A", available=True, layout="coop_2x3")
        opt2 = RewardOptionReading(1, "次优悬赏B", (640, 260), 70.0, "次优悬赏B", available=True, layout="coop_2x3")
        r_init = RewardDecisionReading("bounty", "悬赏决策", [opt1, opt2], (640, 620), layout="coop_2x3", confirm_lit=True)
        r_after1 = RewardDecisionReading("bounty", "悬赏决策", [opt1, opt2], (640, 620), layout="coop_2x3", confirm_lit=True)
        # 点完确认后复核：仍留在选奖页，说明 opt1 同毫秒被队友抢走了
        r_snatched = RewardDecisionReading("bounty", "悬赏决策", [opt1, opt2], (640, 620), layout="coop_2x3", confirm_lit=True)
        r_after2 = RewardDecisionReading("bounty", "悬赏决策", [opt2], (640, 620), layout="coop_2x3", confirm_lit=True)
        r_waiting = RewardDecisionReading("bounty", "悬赏决策", [], None, layout="coop_waiting", waiting_for_others=True)
        ctrl.vision.read_reward_decision_screen = mock.MagicMock(
            side_effect=[r_init, r_after1, r_snatched, r_after2, r_waiting]
        )
        fc = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
        res = ctrl.execute_pick_reward(None, fc, {"play_mode": "coop", "model_path": "models/solo20_junge_tiny3.onnx"})
        self.assertEqual(res["picked"], "次优悬赏B")
        self.assertIn((250, 260), fc.clicks)
        self.assertIn((640, 260), fc.clicks)

    def test_coop_turn_budget_and_self_heal_guards(self) -> None:
        """联机回合倒计时预算与自愈上限：R1-3=65s/R15=215s，剩余不足时收口、禁启全盘对账且不空场就绪。"""
        from agent.coop_support import coop_turn_budget_status, coop_turn_prep_limit_sec

        self.assertEqual(coop_turn_prep_limit_sec(1), 65.0)
        self.assertEqual(coop_turn_prep_limit_sec(3), 65.0)
        self.assertEqual(coop_turn_prep_limit_sec(4), 95.0)
        self.assertEqual(coop_turn_prep_limit_sec(9), 125.0)
        self.assertEqual(coop_turn_prep_limit_sec(14), 195.0)
        self.assertEqual(coop_turn_prep_limit_sec(15), 215.0)

        early = coop_turn_budget_status(3, 15.0, is_alphaark=True)
        self.assertFalse(early["stop_shop"])
        self.assertTrue(early["allow_self_heal"])
        self.assertFalse(early["skip_reposition"])
        self.assertEqual(early["max_entry_verify_cells"], 5)

        tight = coop_turn_budget_status(3, 46.0, is_alphaark=True)
        self.assertTrue(tight["stop_shop"])
        self.assertFalse(tight["allow_self_heal"])
        self.assertFalse(tight["skip_reposition"])
        self.assertEqual(tight["max_entry_verify_cells"], 2)

        urgent = coop_turn_budget_status(3, 53.0, is_alphaark=True)
        self.assertTrue(urgent["stop_shop"])
        self.assertTrue(urgent["skip_reposition"])

        ctrl = StrongholdAgentController()
        err = RuntimeError("棋盘落点未确认")
        # 单人默认允许最多 3 次自愈
        self.assertTrue(ctrl._can_auto_reconcile_alphaark(err, {}, heal_count=2, is_coop=False))
        # 联机最多 1 次，且剩余 < 35s 禁止发起耗时的全盘对账
        self.assertTrue(ctrl._can_auto_reconcile_alphaark(err, {}, heal_count=0, is_coop=True, round_num=3, turn_elapsed_sec=20.0))
        self.assertFalse(ctrl._can_auto_reconcile_alphaark(err, {}, heal_count=1, is_coop=True, round_num=3, turn_elapsed_sec=20.0))
        self.assertFalse(ctrl._can_auto_reconcile_alphaark(err, {}, heal_count=0, is_coop=True, round_num=3, turn_elapsed_sec=35.0))

    def test_alphaark_finish_turn_under_budget_guards_empty_board_and_skip_reposition(self) -> None:
        """AlphaArk 联机限时收口：空场绝不提前就绪；有阵容且时间极紧时跳过重排直接安全就绪。"""
        from agent.alphaark_live import AlphaArkTurn

        owner = mock.MagicMock()
        owner.read_manual_control.return_value = {"pending_commands": [], "paused": False}
        brain = mock.MagicMock()
        empty_seat = mock.MagicMock(unknown_board=[], state={"board": []})
        nonempty_seat = mock.MagicMock(unknown_board=[], state={"board": [{"uid": 1, "name": "陨星"}]})
        brain.observe.side_effect = [empty_seat, nonempty_seat, nonempty_seat]

        turn = AlphaArkTurn(owner, brain, None, mock.MagicMock(), 1.0, [])
        turn._verify_previous = mock.MagicMock()
        turn._reposition = mock.MagicMock()
        turn._snapshot = mock.MagicMock()
        st = mock.MagicMock()

        # 空场拒绝收口
        self.assertFalse(turn.finish_turn_under_budget(mock.MagicMock(), st, None, set(), "m01", lambda _: True, skip_reposition=True))
        self.assertFalse(turn.ended)
        turn._reposition.assert_not_called()

        # 非空场且 skip_reposition=True：跳过重排直接就绪
        self.assertTrue(turn.finish_turn_under_budget(mock.MagicMock(), st, None, set(), "m01", lambda _: True, skip_reposition=True))
        self.assertTrue(turn.ended)
        turn._reposition.assert_not_called()

        # 非空场且 skip_reposition=False：正常执行一次摆位再就绪
        turn.ended = False
        self.assertTrue(turn.finish_turn_under_budget(mock.MagicMock(), st, None, set(), "m01", lambda _: True, skip_reposition=False))
        self.assertTrue(turn.ended)
        turn._reposition.assert_called_once_with(nonempty_seat)

    def test_coop_strategy_auto_layout_and_red_taken_badge_synthetic(self) -> None:
        """纯合成联机选策网格（零路人信息）：展开态/收起态 auto_layout 均全量识别，仅红标格标记 taken=True。"""
        dd = resolve_data_dir()
        vis = StrongholdVision(StrongholdGeometry(dd), dd)
        bank = vis._load_strategy_portrait_bank()
        self.assertIsNotNone(bank)
        # 直接从官方内置 .npz 特征库渲染 16 张策略头像合成联机展开态(x=457..876)与收起态(x=720..1140)画布
        chosen_ids = [
            "band_amiya", "band_sarkazb", "band_emperor", "band_qalaisa",
            "band_ioleta", "band_survive", "band_price", "band_transfer",
            "band_dance", "band_copy", "band_jenga", "band_evolve",
            "band_jesica", "band_takecare", "band_shield", "band_smith",
        ]
        id_to_idx = {sid: idx for idx, sid in enumerate(bank["ids"])}
        bgr32 = bank["bgr32"]

        def _render_grid(col_xs: list[int], taken_sid: str | None) -> np.ndarray:
            canvas = np.full((720, 1280, 3), 18, dtype=np.uint8)
            row_ys = [245, 388, 531, 662]
            idx = 0
            for cy in row_ys:
                for cx in col_xs:
                    sid = chosen_ids[idx]
                    idx += 1
                    raw_p = np.clip(bgr32[id_to_idx[sid]], 0, 255).astype(np.uint8)
                    tile = cv2.resize(raw_p, (120, 120), interpolation=cv2.INTER_CUBIC)
                    # 按实机 1280x720 圆形头像尺度(直径 120)贴到暗底模拟真实选策格
                    yy, xx = np.ogrid[:120, :120]
                    mask = ((xx - 60) ** 2 + (yy - 60) ** 2) <= (57 ** 2)
                    y0, x0 = cy - 60, cx - 60
                    y1, x1 = min(720, y0 + 120), min(1280, x0 + 120)
                    sub_m = mask[: y1 - y0, : x1 - x0]
                    canvas[y0:y1, x0:x1][sub_m] = tile[: y1 - y0, : x1 - x0][sub_m]
                    if sid == taken_sid:
                        # 实机 07b/08 标定：头像底部叠加暗红「已被选择」角标条 (cy+30..cy+57)
                        by0, by1 = min(720, cy + 30), min(720, cy + 57)
                        bx0, bx1 = max(0, cx - 56), min(1280, cx + 56)
                        canvas[by0:by1, bx0:bx1] = (25, 30, 125)
            return canvas

        img_exp = _render_grid([457, 594, 734, 876], taken_sid="band_jenga")
        img_col = _render_grid([720, 858, 998, 1140], taken_sid="band_jenga")
        img_clean = _render_grid([720, 858, 998, 1140], taken_sid=None)

        for img_case, init_exp, expect_taken in (
            (img_exp, False, {"band_jenga"}),
            (img_exp, True, {"band_jenga"}),
            (img_col, False, {"band_jenga"}),
            (img_col, True, {"band_jenga"}),
            (img_clean, False, set()),
        ):
            cands = vis.scan_strategy_grid_portraits(
                img_case,
                detail_expanded=init_exp,
                auto_layout=True,
                detect_taken=True,
            )
            self.assertEqual(len(cands), 16)
            self.assertEqual({c.strategy_id for c in cands if c.taken}, expect_taken)

    def test_coop_strategy_wait_turn_countdown_and_skip_button_guard(self) -> None:
        """联机选策轮次等待门控（严格按 ROI 矩形交集过滤）、己方回合优先、倒计时读取与防误点顶部跳过选择。"""
        dd = resolve_data_dir()
        vis = StrongholdVision(StrongholdGeometry(dd), dd)
        blank = np.full((720, 1280, 3), 20, dtype=np.uint8)

        def _roi_intersect_ocr(all_boxes: list[OcrBox]):
            def _run(_ctx, _img, roi):
                rx0, ry0 = int(roi.x), int(roi.y)
                rx1, ry1 = rx0 + int(roi.w), ry0 + int(roi.h)
                return [
                    b for b in all_boxes
                    if (b.x < rx1 and (b.x + b.w) > rx0 and b.y < ry1 and (b.y + b.h) > ry0)
                ]
            return _run

        # 反例 1：顶部右上显示他人「正在选择策略」(x=920..1040, y=48..73) + 右下「等待选择」-> 必须命中 top_roi 并返回 False
        vis._run_ocr = _roi_intersect_ocr([
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("正在选择策略", 920, 48, 120, 25, 0.99),
            OcrBox("等待选择", 1070, 645, 110, 32, 0.99),
        ])
        ok_w, cands_w, btn_w = vis.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertFalse(ok_w)
        self.assertEqual(cands_w, [])
        self.assertIsNone(btn_w)

        # 反例 2：即使仅顶部右上出现「正在选择策略」（无底部「等待选择」），拓宽后的 top_roi 也必须识别并等待
        vis._run_ocr = _roi_intersect_ocr([
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("正在选择策略", 920, 48, 120, 25, 0.99),
        ])
        ok_w2, cands_w2, btn_w2 = vis.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertFalse(ok_w2)
        self.assertEqual(cands_w2, [])
        self.assertIsNone(btn_w2)

        # 正例：轮到自己「请选择策略」(x=940..1080) + 左侧队友栏出现「等待选择」(cx < 0.55w) + 倒计时 12 秒 + 顶部「跳过选择」
        # 必须判定为己方回合且不把「跳过选择」当确认按钮
        vis._run_ocr = _roi_intersect_ocr([
            OcrBox("2/3选择策略", 560, 20, 140, 30, 0.99),
            OcrBox("请选择策略", 940, 20, 140, 32, 0.99),
            OcrBox("12", 1130, 22, 60, 50, 0.99),
            OcrBox("跳过选择", 960, 75, 120, 30, 0.99),
            OcrBox("等待选择", 120, 280, 110, 30, 0.99),
        ])
        ok_m, _cands_m, btn_m = vis.read_strategy_pick_screen(None, blank, coop_mode=True)
        self.assertTrue(ok_m)
        self.assertIsNone(btn_m)
        self.assertEqual(vis.read_strategy_countdown_sec(None, blank), 12)

    def test_coop_lock_strategy_and_manual_priority_override_ai(self) -> None:
        """人工锁定策略刷（lock_strategy=True）优先级严格高于 AI、备选池与 force_continue；未锁定但原版放开复奏时顺延原版直跑。"""
        # 1. 联机 lock_strategy=True 时仅认锁定策略，即使备选池只写了其他策略
        self.assertEqual(
            build_coop_strategy_priority(
                "alphaark",
                explicit_strategy="band_damaztic",
                user_fallbacks="band_amiya,band_ioleta",
                lock_strategy=True,
            ),
            ("band_damaztic",),
        )
        # 2. 联机锁定复奏且复奏被抢 -> 即使存在阿米娅也暂停不顺延
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode("coop")
        fake_orig = mock.MagicMock(active_engine_name="AlphaArk", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
        ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
        ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
            return_value=(
                True,
                [
                    StrategyCandidateReading("band_bonus", "复奏", "发起人", 25, (720, 245), 0.95, "portrait", taken=True),
                    StrategyCandidateReading("band_amiya", "阿米娅", "阿米娅", 25, (858, 245), 0.96, "portrait", taken=False),
                ],
                None,
            )
        )
        fc = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
        with self.assertRaises(ValueError):
            ctrl.execute_pick_strategy(
                None,
                fc,
                {
                    "brain": "onnx",
                    "model_path": "alphaark",
                    "play_mode": "coop",
                    "strategy_id": "band_bonus",
                    "lock_strategy": True,
                    "dry_run": True,
                },
            )
        # 3. 解除锁定后原版运行时不再对非复奏抛错也不切血狼
        self.assertEqual(
            ctrl._resolve_alphaark_runtime_model("alphaark", play_mode="coop", strategy_id="band_amiya"),
            "alphaark",
        )
        # 4. 单人人工锁定策略在候选含复奏时仍严格选人工指定策略；缺失或详情点歪时无视 force_continue 暂停
        with tempfile.TemporaryDirectory() as td:
            ctrl_s = StrongholdAgentController()
            ctrl_s._preview_path = Path(td) / "preview.png"
            ctrl_s._state_path = Path(td) / "state.json"
            ctrl_s._control_path = Path(td) / "manual_control.json"
            ctrl_s._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": true}', encoding="utf-8")
            fake_br = mock.MagicMock(active_engine_name="AlphaArk", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            fake_br.predict_opening_strategy.return_value = ("band_bonus", 0.0)
            ctrl_s._get_brain = mock.MagicMock(return_value=fake_br)
            both = [
                StrategyCandidateReading("band_bonus", "复奏", "发起人", 18, (300, 260), 0.96, "portrait"),
                StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (480, 260), 0.95, "portrait"),
            ]
            ctrl_s.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, both, (1080, 620)))
            res_ok = ctrl_s.execute_pick_strategy(
                None,
                fc,
                {"brain": "onnx", "model_path": "alphaark", "strategy_id": "band_amiya", "lock_strategy": True, "dry_run": True},
            )
            self.assertEqual(res_ok["picked"], "band_amiya")
            fake_br.predict_opening_strategy.assert_not_called()

            # 缺失锁定策略时即使 force_continue=True 也暂停绝不改选
            only_bonus = [StrategyCandidateReading("band_bonus", "复奏", "发起人", 18, (300, 260), 0.96, "portrait")]
            ctrl_s.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, only_bonus, (1080, 620)))
            ctrl_s.vision.scan_strategy_grid_portraits = mock.MagicMock(return_value=only_bonus)
            dev_m = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("agent.vision.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()), \
                 mock.patch("time.sleep", return_value=None), \
                 mock.patch.object(ctrl_s, "_pause_for_verification", side_effect=RuntimeError("locked_paused")) as m_pause:
                with self.assertRaises(RuntimeError):
                    ctrl_s.execute_pick_strategy(
                        None,
                        dev_m,
                        {"brain": "onnx", "model_path": "alphaark", "strategy_id": "band_amiya", "lock_strategy": True, "dry_run": False},
                    )
                m_pause.assert_called_once()
            self.assertEqual(dev_m.clicks, [])

            # 详情点歪时绝不确认
            ctrl_s.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, both, (1080, 620)))
            ctrl_s.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1080, 620), True))
            dev_w = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("time.sleep", return_value=None), \
                 mock.patch.object(ctrl_s, "_pause_for_verification", side_effect=RuntimeError("wrong_detail")) as m_pause2:
                with self.assertRaises(RuntimeError):
                    ctrl_s.execute_pick_strategy(
                        None,
                        dev_w,
                        {"brain": "onnx", "model_path": "alphaark", "strategy_id": "band_amiya", "lock_strategy": True, "dry_run": False},
                    )
                m_pause2.assert_called_once()
            self.assertEqual(dev_w.clicks, [(480, 260)])

        # 5. CLI --lock-strategy 与前端 #chkLockStrategy 完整透传
        captured: dict = {}
        argv = [
            "run_live.py",
            "--mode", "dry",
            "--brain", "onnx",
            "--model", "alphaark",
            "--strategy", "band_amiya",
            "--lock-strategy",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(run_live, "run_task", side_effect=lambda m, **kw: captured.update(kw) or 0):
            rc = run_live.main()
        self.assertEqual(rc, 0)
        self.assertTrue(captured["lock_strategy"])
        self.assertEqual(captured["strategy_id"], "band_amiya")

        src = workbench_sources(ROOT / "ui")
        self.assertIn("chkLockStrategy", src)
        self.assertIn("lock_strategy", src)
        self.assertNotIn("chkCoopModelHandoff", src)

    def test_coop_auto_override_deep_merge_preserves_custom_action_param_and_delays(self) -> None:
        """联机模式构造 Stronghold_AutoPlay 覆写时，深度合并必须同时保留 custom_action_param 与低延时 post_delay。"""
        common_param = {
            "brain": "onnx",
            "decision_mode": "model",
            "model_path": "alphaark",
            "focus_faction": None,
            "prefer_hotkeys": False,
            "ui_scale": 1.0,
            "play_mode": PLAY_MODE_COOP,
            "strategy_id": "band_bonus",
            "strategy_fallbacks": [],
            "allow_model_handoff": False,
            "map_id": None,
            "avoid_covenants": [],
        }
        ovr = run_live._build_auto_override(False, common_param, at_opening=False, play_mode=PLAY_MODE_COOP)

        for node_name in (
            "Stronghold_HandleManualControl",
            "Stronghold_PickReward",
            "Stronghold_PickStrategy",
            "Stronghold_AutoStrategyConfirm",
            "Stronghold_ExecuteRestTurn",
        ):
            self.assertIn(node_name, ovr)
            param = ovr[node_name].get("custom_action_param")
            self.assertIsInstance(param, dict, f"{node_name} 丢失 custom_action_param")
            self.assertEqual(param["model_path"], "alphaark", f"{node_name} 未绑定原版 alphaark")
            self.assertEqual(param["play_mode"], PLAY_MODE_COOP)
            self.assertIs(param["prefer_hotkeys"], False)
            self.assertIs(param["allow_model_handoff"], False)
            self.assertEqual(param["strategy_id"], "band_bonus")

        # 休整节点专有开关与全部联机 post_delay 必须并存不冲突
        self.assertIs(ovr["Stronghold_ExecuteRestTurn"]["custom_action_param"]["auto_ready"], True)
        self.assertIs(ovr["Stronghold_ExecuteRestTurn"]["custom_action_param"]["auto_recover"], True)
        for node_name, expected_ms in COOP_PIPELINE_POST_DELAYS_MS.items():
            self.assertEqual(ovr[node_name]["post_delay"], expected_ms)
        for disabled_node in COOP_DISABLED_PIPELINE_NODES:
            self.assertIs(ovr[disabled_node]["enabled"], False)

        # 单人模式仍保持无联机 post_delay、无禁用单人入口
        solo_ovr = run_live._build_auto_override(
            True, {**common_param, "play_mode": PLAY_MODE_SOLO}, at_opening=False, play_mode=PLAY_MODE_SOLO
        )
        self.assertEqual(solo_ovr["Stronghold_ExecuteRestTurn"]["custom_action_param"]["model_path"], "alphaark")
        self.assertNotIn("post_delay", solo_ovr["Stronghold_ExecuteRestTurn"])

    def test_locked_runtime_cfg_blocks_missing_or_mismatched_model_without_fallback_or_clicks(self) -> None:
        """显式锁定原版 alphaark + 人工锁定策略时，选策/选奖/休整若收到缺失或错误的 model_path/play_mode/strategy_id 必须安全暂停且零点击。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            ctrl.configure_runtime_lock(
                model_path="alphaark",
                play_mode=PLAY_MODE_COOP,
                brain_mode="onnx",
                strategy_id="band_bonus",
                lock_strategy=True,
            )
            ctrl._get_brain = mock.MagicMock(side_effect=AssertionError("参数校验失败前绝不允许加载任何大脑模型"))

            bad_cfgs = [
                {},
                {"brain": "onnx", "model_path": "models/best.onnx", "play_mode": "coop", "strategy_id": "band_bonus", "lock_strategy": True},
                {"brain": "onnx", "model_path": "models/solo20_junge_tiny3.onnx", "play_mode": "coop", "strategy_id": "band_bonus", "lock_strategy": True},
                {"brain": "onnx", "model_path": "alphaark_bloodwolf", "play_mode": "coop", "strategy_id": "band_bonus", "lock_strategy": True},
                {"brain": "onnx", "model_path": "alphaark", "play_mode": "solo", "strategy_id": "band_bonus", "lock_strategy": True},
            ]
            for bad in bad_cfgs:
                for fn_name in ("execute_pick_strategy", "execute_pick_reward", "execute_rest_turn"):
                    dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
                    with self.assertRaises(RuntimeError, msg=f"{fn_name} 未拦截 {bad}"):
                        getattr(ctrl, fn_name)(None, dev, {**bad, "dry_run": True})
                    self.assertEqual(dev.clicks, [], f"{fn_name} 在拦截前发生了误点")

                    with mock.patch.object(ctrl, "_pause_for_verification", side_effect=RuntimeError("paused")) as m_pause:
                        with self.assertRaises(RuntimeError):
                            getattr(ctrl, fn_name)(None, dev, {**bad, "dry_run": False})
                        m_pause.assert_called_once()
                    self.assertEqual(dev.clicks, [])
            # 选策节点若篡改 strategy_id 或关闭 lock_strategy，同样必须被拦截
            for bad_strat in (
                {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop", "strategy_id": "band_amiya", "lock_strategy": True},
                {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop", "strategy_id": "band_bonus", "lock_strategy": False},
            ):
                dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
                with self.assertRaises(RuntimeError):
                    ctrl.execute_pick_strategy(None, dev, {**bad_strat, "dry_run": True})
                self.assertEqual(dev.clicks, [])
            ctrl._get_brain.assert_not_called()

    def test_coop_preselected_scrollback_verifies_detail_identity_turn_and_lit_button(self) -> None:
        """联机预选后列表滚回第一页：仅在核实右侧详情为目标策略+本方轮次+确认键亮起时直确；任一反例均绝不误确认。"""
        page1_without_bonus = [
            StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (450, 245), 0.95, "portrait", taken=False),
            StrategyCandidateReading("band_ioleta", "精密构想", "伊奥莱塔", 25, (585, 245), 0.94, "portrait", taken=False),
        ]

        # 1) 正例：列表滚回第一页（无复奏），右侧详情栏核实为 band_bonus 且确认键亮绿 -> 零翻页 1 次点击直接确认
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            ctrl.configure_runtime_lock(model_path="alphaark", play_mode=PLAY_MODE_COOP, allow_model_handoff=False)
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk", is_alphaark=True, model_only=False, avoid_covenants=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[(True, page1_without_bonus, (1120, 665)), (False, [], None)]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1120, 665), True))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(
                    None,
                    dev,
                    {
                        "brain": "onnx",
                        "model_path": "alphaark",
                        "play_mode": "coop",
                        "strategy_id": "band_bonus",
                        "allow_model_handoff": False,
                    },
                )
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["picked"], "band_bonus")
            self.assertEqual(res["source"], "preselected_detail")
            self.assertEqual(res["scrolls"], 0)
            self.assertEqual(dev.clicks, [(1120, 665)])

        # 2) 反例：右侧详情栏为错误策略 / 无法识别(None) / 确认键未亮 -> 绝不点击确认按钮，拒绝错选
        for detail_ret in [
            ("band_amiya", (1120, 665), True),
            (None, (1120, 665), True),
            ("band_bonus", (1120, 665), False),
        ]:
            with tempfile.TemporaryDirectory() as td:
                ctrl = StrongholdAgentController()
                ctrl._preview_path = Path(td) / "preview.png"
                ctrl._state_path = Path(td) / "state.json"
                ctrl._control_path = Path(td) / "manual_control.json"
                ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
                ctrl.set_play_mode(PLAY_MODE_COOP)
                ctrl.configure_runtime_lock(
                    model_path="alphaark",
                    play_mode=PLAY_MODE_COOP,
                    strategy_id="band_bonus",
                    lock_strategy=True,
                )
                fake_orig = mock.MagicMock(active_engine_name="AlphaArk", is_alphaark=True, model_only=False, avoid_covenants=set())
                ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
                ctrl.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, page1_without_bonus, (1120, 665)))
                ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=detail_ret)
                ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(return_value=page1_without_bonus)
                dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
                with mock.patch("agent.vision.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()), \
                     mock.patch("time.sleep", return_value=None), \
                     mock.patch.object(ctrl, "_pause_for_verification", side_effect=RuntimeError("paused")) as m_pause:
                    with self.assertRaises(RuntimeError):
                        ctrl.execute_pick_strategy(
                            None,
                            dev,
                            {
                                "brain": "onnx",
                                "model_path": "alphaark",
                                "play_mode": "coop",
                                "strategy_id": "band_bonus",
                                "lock_strategy": True,
                            },
                        )
                    m_pause.assert_called_once()
                self.assertEqual(dev.clicks, [], f"反例 {detail_ret} 不应点击确认")

        # 3) 左侧第 4 列红标「已被选择」(cx < 0.75w) 不应误触发右侧详情栏锁定
        vision = StrongholdVision(StrongholdGeometry(resolve_data_dir()), resolve_data_dir())
        lit_img = np.full((720, 1280, 3), 24, dtype=np.uint8)
        _draw_confirm_btn(lit_img, 1120, 665, lit=True)
        with mock.patch.object(
            vision,
            "_run_ocr",
            return_value=[
                OcrBox("已被选择", 845, 540, 80, 24, 0.99),  # cx=885 < 960(0.75w)，属于第4列头像而非右侧详情
                OcrBox("复奏", 990, 370, 70, 28, 0.99),
                OcrBox("确认选择", 1060, 650, 120, 30, 0.99),
            ],
        ):
            sid_col4, pt_col4, lit_col4 = vision.read_strategy_detail_panel(None, lit_img)
        self.assertEqual(sid_col4, "band_bonus")
        self.assertIsNotNone(pt_col4)
        self.assertTrue(lit_col4)

    def test_coop_six_option_light_gray_avatar_top_turn_and_no_confirm_button_flow(self) -> None:
        """适配实机 R3/R9 联机六选项特征：顶部右上轮次栏、浅灰蒙层+占坑圆头像、以及无独立确认按钮直点与抢选重试。"""
        vision = StrongholdVision(StrongholdGeometry(resolve_data_dir()), resolve_data_dir())

        def _make_real_style_six_img(*, my_turn: bool, taken_idx: int | None) -> np.ndarray:
            img = np.full((720, 1280, 3), 22, dtype=np.uint8)
            # 顶部右上角轮次栏（本方轮次为亮青绿，队友轮次为暗灰）
            if my_turn:
                cv2.rectangle(img, (930, 28), (1105, 62), (165, 210, 60), -1)
            else:
                cv2.rectangle(img, (960, 28), (1090, 62), (72, 72, 72), -1)
            xs = [(172, 460), (516, 804), (858, 1146)]
            ys = [(95, 335), (390, 630)]
            idx = 0
            for y0, y1 in ys:
                for x0, x1 in xs:
                    if idx == taken_idx:
                        # 实机被占卡：浅灰蒙层 + 右上角彩色玩家圆头像
                        cv2.rectangle(img, (x0, y0), (x1, y1), (150, 150, 150), -1)
                        cv2.circle(img, (x1 - 42, y0 + 2), 20, (40, 120, 230), -1)
                    else:
                        # 实机正常活跃卡：深炭灰底 + 白色标题文字条
                        cv2.rectangle(img, (x0, y0), (x1, y1), (28, 28, 30), -1)
                        cv2.rectangle(img, (x0 + 115, y0 + 48), (x1 - 24, y0 + 70), (210, 210, 210), -1)
                        cv2.rectangle(img, (x0 + 18, y0 + 118), (x1 - 24, y0 + 132), (155, 155, 155), -1)
                    idx += 1
            return img

        xs = [(172, 460), (516, 804), (858, 1146)]
        ys = [(95, 335), (390, 630)]
        names = ["灵巧涡轮手套", "多功能补剂", "源石溶剂", "不屈弹射器", "信标", "精准狙击镜"]
        descs = [
            "部署后每秒攻击速度+2",
            "携带者每次造成伤害叠层+1",
            "攻击力+40%",
            "再部署时间-30%",
            "装备时销毁获得2名同阶干员",
            "攻击3格及以上伤害提高30%",
        ]
        body_boxes: list[OcrBox] = []
        idx = 0
        for y0, _y1 in ys:
            for x0, _x1 in xs:
                body_boxes.append(OcrBox(names[idx], x0 + 112, y0 + 44, 130, 28, 0.99))
                body_boxes.append(OcrBox(descs[idx], x0 + 16, y0 + 118, 240, 26, 0.97))
                idx += 1

        # 1) 本方轮次 + 道具补给标题 + 第 6 卡浅灰蒙层+头像 -> 准确放行 5 张深色卡、拦截第 6 张，且无确认按钮
        img_my = _make_real_style_six_img(my_turn=True, taken_idx=5)
        top_my = [
            OcrBox("道具补给", 180, 32, 160, 44, 0.99),
            OcrBox("当前轮到你决策", 945, 32, 145, 30, 0.99),
            OcrBox("10", 1145, 28, 46, 48, 0.99),
        ]
        with mock.patch.object(vision, "_run_ocr", side_effect=[top_my, body_boxes]):
            rd_my = vision.read_reward_decision_screen(None, img_my, coop_mode=True)
        self.assertIsNotNone(rd_my)
        self.assertEqual(rd_my.kind, "tactical_reward")
        self.assertEqual(rd_my.layout, "coop_2x3")
        self.assertFalse(rd_my.waiting_for_others)
        self.assertIsNone(rd_my.confirm_point)
        self.assertEqual(len(rd_my.all_options), 6)
        self.assertEqual(len(rd_my.options), 5)
        self.assertTrue(all(o.available for o in rd_my.all_options[:5]))
        self.assertFalse(rd_my.all_options[5].available)
        self.assertIn("visual_taken_avatar", rd_my.all_options[5].unavailable_reason)

        # 2) 队友轮次（顶部右上「正在决策…」或仅右上非青绿文字）-> 门控 waiting_for_others=True、options=[]
        img_wait = _make_real_style_six_img(my_turn=False, taken_idx=5)
        for top_wait in [
            [OcrBox("道具补给", 180, 32, 160, 44, 0.99), OcrBox("正在决策…", 980, 46, 95, 26, 0.99)],
            [OcrBox("道具补给", 180, 32, 160, 44, 0.99), OcrBox("队友A", 995, 30, 70, 24, 0.99)],
        ]:
            with mock.patch.object(vision, "_run_ocr", side_effect=[top_wait, body_boxes]):
                rd_w = vision.read_reward_decision_screen(None, img_wait, coop_mode=True)
            self.assertIsNotNone(rd_w)
            self.assertTrue(rd_w.waiting_for_others)
            self.assertEqual(rd_w.options, [])

        # 3) 无确认按钮直点流程：
        #    (a) 单击一次即进入等待队友 -> 绝不补点第二次；
        #    (b) 单击瞬间该卡被队友抢走置灰 -> 绝不对已占卡二次点击，立刻切下一可用卡
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode(PLAY_MODE_COOP)
        opt_a = RewardOptionReading(0, "高优道具A", (316, 215), 90.0, "高优道具A", available=True, layout="coop_2x3")
        opt_b = RewardOptionReading(1, "次优道具B", (660, 215), 70.0, "次优道具B", available=True, layout="coop_2x3")
        rd_open = RewardDecisionReading("tactical_reward", "道具补给", [opt_a, opt_b], None, "coop_2x3", False, False)
        rd_to_wait = RewardDecisionReading("tactical_reward", "道具补给", [], None, "coop_waiting", True, False)
        ctrl.vision.read_reward_decision_screen = mock.MagicMock(side_effect=[rd_open, rd_to_wait])
        dev1 = _FakeController([img_my, img_wait])
        with mock.patch("time.sleep", return_value=None):
            res1 = ctrl.execute_pick_reward(None, dev1, {"play_mode": "coop", "model_path": "models/solo20_junge_tiny3.onnx"})
        self.assertEqual(res1["picked"], "高优道具A")
        self.assertEqual(dev1.clicks, [(316, 215)])

        rd_a_snatched = RewardDecisionReading("tactical_reward", "道具补给", [opt_b], None, "coop_2x3", False, False)
        ctrl.vision.read_reward_decision_screen = mock.MagicMock(side_effect=[rd_open, rd_a_snatched, None])
        dev2 = _FakeController([img_my, img_my, np.zeros((720, 1280, 3), dtype=np.uint8)])
        with mock.patch("time.sleep", return_value=None):
            res2 = ctrl.execute_pick_reward(None, dev2, {"play_mode": "coop", "model_path": "models/solo20_junge_tiny3.onnx"})
        self.assertEqual(res2["picked"], "次优道具B")
        self.assertEqual(dev2.clicks, [(316, 215), (660, 215)])

    def test_coop_strategy_wait_gate_ignores_fallback_box_and_disables_blind_cells(self) -> None:
        """#5 P0-2：联机等待队友时无视 fallback_box 直接返回；联机禁用 FLOW_STRATEGY_CELLS 盲点并补齐 coop_mode 与血狼校验。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            fake_br = mock.MagicMock(active_engine_name="Rule", is_alphaark=False, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_br)

            # 1) is_coop and not is_page 且传入 fallback_box -> 必须无视 fallback_box 静默等待、零点击、不暂停
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(False, [], None))
            dev1 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
            res1 = ctrl.execute_pick_strategy(
                None,
                dev1,
                {"brain": "rule", "play_mode": "coop", "dry_run": False},
                fallback_box=(946, 572, 271, 148),
            )
            self.assertEqual(res1["reason"], "not_strategy_page")
            self.assertEqual(dev1.clicks, [])
            self.assertFalse(ctrl.read_manual_control()["paused"])

            # 2) is_coop and is_page 但 OCR 候选为空 -> 严禁回退 FLOW_STRATEGY_CELLS 盲点
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, [], None))
            dev2 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)])
            res2 = ctrl.execute_pick_strategy(
                None,
                dev2,
                {"brain": "rule", "play_mode": "coop", "dry_run": False},
                fallback_box=(946, 572, 271, 148),
            )
            self.assertEqual(res2["reason"], "coop_no_candidates")
            self.assertEqual(dev2.clicks, [])

            # 3) 联机 OCR 兜底分支：read_strategy_pick_screen 必须透传 coop_mode=True，且新版血狼已放开复奏（优先选 band_bonus）
            ocr_cands = [
                StrategyCandidateReading("band_bonus", "复奏", "发起人", 25, (300, 260), 0.95, "ocr"),
                StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (500, 260), 0.95, "ocr"),
            ]
            seen_coop_flags: list[bool] = []

            def _fake_read_pick(_ctx, _img, *, coop_mode=False):
                seen_coop_flags.append(bool(coop_mode))
                if len(seen_coop_flags) == 1:
                    return True, ocr_cands, (1080, 620)
                if len(seen_coop_flags) == 2:
                    return True, ocr_cands, (1080, 620)
                return False, [], None

            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(side_effect=_fake_read_pick)
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1080, 620), True))
            fake_bw = mock.MagicMock(active_engine_name="AlphaArk-BW", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_bw)
            dev3 = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("time.sleep", return_value=None):
                res3 = ctrl.execute_pick_strategy(
                    None,
                    dev3,
                    {"brain": "onnx", "model_path": "alphaark_bloodwolf", "play_mode": "coop", "dry_run": False},
                )
            self.assertTrue(res3["confirmed"])
            self.assertEqual(res3["picked"], "band_bonus")
            self.assertEqual(seen_coop_flags, [True, True, True])

    def test_coop_portrait_loop_checks_lock_before_confirm_and_blocks_stale_confirm_pt(self) -> None:
        """头像点击循环先检人工锁定策略再点确认；联机未识出详情与确认键时禁止沿用陈旧确认键或双击盲确。"""
        cands = [
            StrategyCandidateReading("band_bonus", "复奏", "发起人", 25, (300, 260), 0.96, "portrait"),
            StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (480, 260), 0.95, "portrait"),
        ]

        # 1) lock_strategy=True 锁复奏但右侧详情变成 band_amiya -> 必须在点击游戏内确认按钮前暂停
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, cands, (1080, 620)))
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_amiya", (1080, 620), True))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(
                    None,
                    dev,
                    {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop", "strategy_id": "band_bonus", "lock_strategy": True},
                )
            self.assertIsNone(res["picked"])
            self.assertTrue(ctrl.read_manual_control()["paused"])
            # 仅点了头像，绝不能点到确认按钮 (1080, 620)
            self.assertEqual(dev.clicks, [(300, 260)])

        # 2) 联机点到锁定格返回 (None, None, False) -> 即使存在陈旧 confirm_pt 和 fallback_box 也绝不误点或双击，标黑后改选阿米娅（原版权重直跑）
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[(True, cands, (1080, 620)), (False, [], None)]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(
                side_effect=[
                    (None, None, False),
                    ("band_amiya", (1110, 650), True),
                ]
            )
            ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(return_value=cands)
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 6)
            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(
                    None,
                    dev,
                    {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop"},
                    fallback_box=(1020, 590, 120, 60),
                )
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["picked"], "band_amiya")
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertIn("band_bonus", ctrl._unavailable_strategies)
            # 第 1 次仅点了复奏头像 (300,260)，未点陈旧 confirm_pt (1080,620) 也未双击 (300,260)；第 2 次点阿米娅+新确认键
            self.assertEqual(dev.clicks, [(300, 260), (480, 260), (1110, 650)])

    def test_coop_strategy_auto_resets_stale_match_preserving_new_bans(self) -> None:
        """#5 P1-7：新一局进入选策页时兜底自动 reset_match_state() 清除上局残留，同时保留本局刚识别的 Ban 阵营。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController()
            ctrl._preview_path = Path(td) / "preview.png"
            ctrl._state_path = Path(td) / "state.json"
            ctrl._control_path = Path(td) / "manual_control.json"
            ctrl._control_path.write_text('{"paused": false, "auto_pick_strategy": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            # 模拟上一局未走单人结算直接开新一局的残留状态
            ctrl._last_turn_round = 14
            ctrl.match_strategy_id = "band_amiya"
            ctrl._match_alphaark_handoff_model = "alphaark_bloodwolf"
            ctrl._match_alphaark_handoff_reason = "上局热切"
            ctrl._unavailable_strategies.add("band_bonus")
            ctrl.match_map_id = "m11"
            ctrl.board_unit_records = {(1, 1): "慕斯"}
            ctrl.occupied_board_cells = {(1, 1)}
            # 模拟本局选策前已扫到的 Ban 表
            ctrl.match_banned_core = {"乌萨斯"}
            ctrl.match_banned_add = {"坚守"}
            ctrl._ban_hit_once = True

            fake_orig = mock.MagicMock(active_engine_name="AlphaArk-orig", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
            ctrl._get_brain = mock.MagicMock(return_value=fake_orig)
            cands = [
                StrategyCandidateReading("band_bonus", "复奏", "发起人", 25, (300, 260), 0.96, "portrait"),
                StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (480, 260), 0.95, "portrait"),
            ]
            ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                side_effect=[(True, cands, (1080, 620)), (False, [], None)]
            )
            ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1080, 620), True))
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 4)
            with mock.patch("time.sleep", return_value=None):
                res = ctrl.execute_pick_strategy(
                    None,
                    dev,
                    {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop", "dry_run": False},
                )
            self.assertTrue(res["confirmed"])
            self.assertEqual(res["picked"], "band_bonus")
            self.assertEqual(res["runtime_model"], "alphaark")
            self.assertEqual(ctrl._last_turn_round, 0)
            self.assertIsNone(ctrl._match_alphaark_handoff_model)
            self.assertIsNone(ctrl.match_map_id)
            self.assertEqual(ctrl.board_unit_records, {})
            self.assertEqual(ctrl.match_banned_core, {"乌萨斯"})
            self.assertEqual(ctrl.match_banned_add, {"坚守"})
            fake_orig.set_banned_covenants.assert_called_with({"乌萨斯"}, {"坚守"})

    def test_init_bloodwolf_extra_strategies_snapshot_manual_equip_and_sync_board(self) -> None:
        """#5 P0-4 / P1-8 / P1-9(a) / P2：初始化属性、血狼 4 扩展策略、快照联机字段、equip_now 路由与 sync_board 清满装标记。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController(
                preview_path=Path(td) / "preview.png",
                state_path=Path(td) / "state.json",
                control_path=Path(td) / "manual_control.json",
                override_path=Path(td) / "memory_override.json",
            )
            # P0-4：__init__ 必须初始化 _last_equip_replace_dismissed 等属性（非死代码）
            self.assertIs(ctrl._last_equip_replace_dismissed, False)
            self.assertEqual(ctrl._confirmed_full_equip_cells, set())

            # P1-8 & P1-9(a)：血狼 4 扩展策略均合法并展示中文名，快照暴露 play_mode / handoff
            ctrl.set_play_mode(PLAY_MODE_COOP)
            ctrl._match_alphaark_handoff_model = "alphaark_bloodwolf"
            ctrl._match_alphaark_handoff_reason = "复奏未抢到热切血狼"
            for sid, expected_sub in (
                ("band_harold", "哈洛德"),
                ("band_damaztic", "变形者集群"),
                ("band_bond", "贾维"),
                ("band_pepe", "佩佩"),
            ):
                ctrl._override_path.write_text(json.dumps({"strategy_id": sid}, ensure_ascii=False), encoding="utf-8")
                ctrl.load_pending_memory_override()
                self.assertEqual(ctrl.match_strategy_id, sid)
                snap = ctrl.build_ai_memory_snapshot(phase="测试")
                self.assertIn(expected_sub, snap["match"]["strategy_name"])
                self.assertEqual(snap["match"]["play_mode"], PLAY_MODE_COOP)
                self.assertEqual(snap["match"]["alphaark_handoff_model"], "alphaark_bloodwolf")
                self.assertEqual(snap["match"]["alphaark_handoff_reason"], "复奏未抢到热切血狼")

            # P1-9(a)：_run_manual_control equip_now 正确接入原版 AlphaArk 复用/联机 difficulty_mode（不再自动热切血狼）
            ctrl._control_path.write_text(
                json.dumps({"paused": False, "pending_commands": [{"cmd": "equip_now"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            fake_orig_mc = mock.MagicMock(brain_mode="onnx", is_alphaark=True, variant="alphaark", model_loaded_path=None)
            ctrl._active_brain = fake_orig_mc
            ctrl._get_brain = mock.MagicMock(side_effect=AssertionError("命中同 variant AlphaArkBrain 应直接复用"))
            ctrl._auto_equip_remaining = mock.MagicMock(return_value=1)
            dev = _FakeController([np.zeros((720, 1280, 3), dtype=np.uint8)] * 2)
            res_eq = ctrl._run_manual_control(
                None,
                dev,
                {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop"},
            )
            self.assertEqual(res_eq["executed"], ["equip_now:1"])
            self.assertEqual(ctrl._auto_equip_remaining.call_args.kwargs["model_path"], "alphaark")

            # 联机 ONNX 未命中活动大脑时，_get_brain 必须收到 difficulty_mode="mode_multi_abyss"
            ctrl._active_brain = None
            ctrl._match_alphaark_handoff_model = None
            seen_get_brain: list[dict] = []
            fake_onnx = mock.MagicMock(brain_mode="onnx", is_alphaark=False, model_loaded_path="models/solo20_junge_tiny3.onnx")
            ctrl._get_brain = mock.MagicMock(side_effect=lambda *a, **kw: (seen_get_brain.append(kw) or fake_onnx))
            ctrl._control_path.write_text(
                json.dumps({"paused": False, "pending_commands": [{"cmd": "equip_now"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            ctrl._run_manual_control(
                None,
                dev,
                {"brain": "onnx", "model_path": "models/solo20_junge_tiny3.onnx", "play_mode": "coop"},
            )
            self.assertEqual(seen_get_brain[-1].get("difficulty_mode"), "mode_multi_abyss")

            # P2：sync_board(clear_board=True) 必须清空 _confirmed_full_equip_cells
            ctrl._confirmed_full_equip_cells = {(2, 1), (3, 2)}
            ctrl._control_path.write_text(
                json.dumps({"paused": False, "pending_commands": [{"cmd": "sync_board", "clear_board": True}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            ctrl._run_manual_control(None, dev, {"brain": "rule"})
            self.assertEqual(ctrl._confirmed_full_equip_cells, set())

    def test_coop_reward_six_tries_and_empty_after_reading_no_stale_click(self) -> None:
        """#5 P2：联机 6 选 1 最多支持 6 次重试；after_reading.options 为空时绝不回退过期 cur_reading 盲点。"""
        opts = [
            RewardOptionReading(i, f"奖励{i + 1}", (200 + i * 120, 220), float(100 - i * 10), f"奖励{i + 1}", available=True, layout="coop_2x3")
            for i in range(6)
        ]
        # 1) 前 5 项均被抢选置灰，第 6 次重试成功点中第 6 项
        ctrl = StrongholdAgentController()
        ctrl.set_play_mode(PLAY_MODE_COOP)
        reads = [RewardDecisionReading("tactical_reward", "道具补给", opts[i:], None, "coop_2x3", False, False) for i in range(6)]
        reads.append(RewardDecisionReading("tactical_reward", "道具补给", [], None, "coop_waiting", True, False))
        ctrl.vision.read_reward_decision_screen = mock.MagicMock(side_effect=reads)
        dev = _FakeController([np.full((720, 1280, 3), 25, dtype=np.uint8)] * 12)
        with mock.patch("time.sleep", return_value=None):
            res = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop", "model_path": "models/solo20_junge_tiny3.onnx"})
        self.assertEqual(res["picked"], "奖励6")
        self.assertEqual(len(dev.clicks), 6)

        # 2) after_reading.options 为空时不回退旧 cur_reading 坐标
        ctrl2 = StrongholdAgentController()
        ctrl2.set_play_mode(PLAY_MODE_COOP)
        rd_open = RewardDecisionReading("bounty", "悬赏决策", opts[:2], (640, 620), "coop_2x3", False, True)
        rd_empty_dim = RewardDecisionReading("bounty", "悬赏决策", [], (640, 620), "coop_2x3", False, False)
        ctrl2.vision.read_reward_decision_screen = mock.MagicMock(side_effect=[rd_open, rd_empty_dim])
        dev2 = _FakeController([np.full((720, 1280, 3), 25, dtype=np.uint8)] * 4)
        with mock.patch("time.sleep", return_value=None):
            res2 = ctrl2.execute_pick_reward(None, dev2, {"play_mode": "coop", "model_path": "models/solo20_junge_tiny3.onnx"})
        self.assertIsNone(res2["picked"])
        self.assertEqual(res2["reason"], "after_reading_empty")
        self.assertEqual(len(dev2.clicks), 1)

    def test_coop_budget_alphaark_false_or_error_skips_step_and_onnx_skips_slow_post_shop(self) -> None:
        """#5 P1-6：finish_turn_under_budget 返回 False/抛错时安全退出不进 alpha.step；ONNX 联机限时跳过换位/回核/穿装。"""
        from agent.alphaark_live import AlphaArkTurn
        from agent.alphaark_runtime import AlphaArkError
        from agent.onnx_brain import ACT_END_TURTLE
        from agent.vision import LiveScreenState

        st_r6 = LiveScreenState(
            is_rest_phase=True,
            is_ready=False,
            is_battle=False,
            shop_expanded=True,
            round_num=6,
            money=5,
            level=3,
            upgrade_cost=4,
            remaining_deploy=0,
            raw_banner="第6回合 休整",
            raw_ready="准备就绪",
            width=1280,
            height=720,
        )

        # 1) AlphaArk finish_turn_under_budget 返回 False 或抛 AlphaArkError -> 均不进入 alpha.step，直接安全暂停
        for side_eff in (False, AlphaArkError("收口重排失败")):
            with tempfile.TemporaryDirectory() as td:
                ctrl = StrongholdAgentController(
                    preview_path=Path(td) / "preview.png",
                    state_path=Path(td) / "state.json",
                    control_path=Path(td) / "manual_control.json",
                )
                ctrl._control_path.write_text('{"paused": false, "force_continue": false}', encoding="utf-8")
                ctrl.set_play_mode(PLAY_MODE_COOP)
                fake_alpha_br = mock.MagicMock(
                    active_engine_name="AlphaArk",
                    is_alphaark=True,
                    model_only=False,
                    avoid_covenants=set(),
                    _override_locked_fields=set(),
                )
                fake_alpha_br.env = mock.MagicMock(
                    round_num=6,
                    deploy_cap=5,
                    hp=25,
                    max_hp=25,
                    layers={},
                    strategy_id="band_bonus",
                    catalog=mock.MagicMock(maps={"m06": mock.MagicMock(tiles={})}, cov_index={}),
                )
                ctrl._get_brain = mock.MagicMock(return_value=fake_alpha_br)
                ctrl.vision.read_state = mock.MagicMock(return_value=st_r6)
                ctrl._verify_turn_money = mock.MagicMock(return_value=5)
                ctrl._recover_missing_roster = mock.MagicMock(return_value=False)
                step_spy = mock.MagicMock(side_effect=AssertionError("限时收口退出后不得再调用 alpha.step"))
                dev = _FakeController([np.full((720, 1280, 3), 24, dtype=np.uint8)] * 4)
                tight_budget = {
                    "limit_sec": 100.0,
                    "elapsed_sec": 88.0,
                    "remaining_sec": 12.0,
                    "reserve_sec": 20.0,
                    "stop_shop": True,
                    "allow_self_heal": False,
                    "skip_reposition": True,
                    "max_entry_verify_cells": 2,
                }
                with mock.patch("agent.main.coop_turn_budget_status", return_value=tight_budget), \
                     mock.patch("agent.main.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()), \
                     mock.patch.object(AlphaArkTurn, "finish_turn_under_budget", side_effect=[side_eff]), \
                     mock.patch.object(AlphaArkTurn, "step", step_spy), \
                     mock.patch("time.sleep", return_value=None):
                    res = ctrl.execute_rest_turn(
                        None,
                        dev,
                        {"brain": "onnx", "model_path": "alphaark", "play_mode": "coop", "map_id": "m06", "auto_ready": False},
                    )
                step_spy.assert_not_called()
                self.assertTrue(ctrl.read_manual_control()["paused"])
                self.assertIn("联机限时收口", res.get("reason", ""))

        # 2) 非 AlphaArk 联机后半段剩余 < 8s：跳过换人、Boss 前压、逐格回核与自动穿装，直接收尾
        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdAgentController(
                preview_path=Path(td) / "preview.png",
                state_path=Path(td) / "state.json",
                control_path=Path(td) / "manual_control.json",
            )
            ctrl._control_path.write_text('{"paused": false, "auto_equip": true, "force_continue": false}', encoding="utf-8")
            ctrl.set_play_mode(PLAY_MODE_COOP)
            ctrl.match_map_id = "m06"
            ctrl.board_unit_records = {(2, 1): "慕斯"}
            ctrl.occupied_board_cells = {(2, 1)}
            ctrl.live_bench_slots = [(9, "克洛丝")]
            st_r14 = LiveScreenState(
                is_rest_phase=True,
                is_ready=False,
                is_battle=False,
                shop_expanded=True,
                round_num=14,
                money=0,
                level=6,
                upgrade_cost=0,
                remaining_deploy=0,
                raw_banner="第14回合 休整",
                raw_ready="准备就绪",
                width=1280,
                height=720,
            )
            ctrl.vision.read_state = mock.MagicMock(return_value=st_r14)
            ctrl.vision.detect_occupied_bench_slots = mock.MagicMock(return_value=[9])
            ctrl._verify_turn_money = mock.MagicMock(return_value=0)
            ctrl._recover_missing_roster = mock.MagicMock(return_value=False)
            ctrl._pick_swap_pair = mock.MagicMock(side_effect=AssertionError("剩余时间极紧时应跳过 Stage B 换人"))
            ctrl._boss_reposition = mock.MagicMock(side_effect=AssertionError("剩余时间极紧时应跳过 Stage B2 首领前压"))
            ctrl._verify_operated_board_cells = mock.MagicMock(side_effect=AssertionError("剩余时间极紧时应跳过逐格回核"))
            ctrl._auto_equip_remaining = mock.MagicMock(side_effect=AssertionError("剩余 < 8s 时应跳过自动穿装"))
            ctrl._ready_after_deployment = mock.MagicMock()

            brain = ctrl._get_brain("rule", "rule", difficulty_mode="mode_multi_abyss")
            brain.predict_live_action = mock.MagicMock(return_value=(ACT_END_TURTLE, 0.0))
            dev = _FakeController([np.full((720, 1280, 3), 24, dtype=np.uint8)] * 4)
            urgent_budget = {
                "limit_sec": 195.0,
                "elapsed_sec": 189.0,
                "remaining_sec": 6.0,
                "reserve_sec": 18.0,
                "stop_shop": True,
                "allow_self_heal": False,
                "skip_reposition": True,
                "max_entry_verify_cells": 2,
            }
            with mock.patch("agent.main.coop_turn_budget_status", return_value=urgent_budget), \
                 mock.patch("agent.main.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()), \
                 mock.patch("time.sleep", return_value=None):
                ctrl.execute_rest_turn(
                    None,
                    dev,
                    {"brain": "rule", "play_mode": "coop", "map_id": "m06", "auto_ready": True},
                )
            ctrl._pick_swap_pair.assert_not_called()
            ctrl._boss_reposition.assert_not_called()
            ctrl._verify_operated_board_cells.assert_not_called()
            ctrl._auto_equip_remaining.assert_not_called()
            ctrl._ready_after_deployment.assert_called_once()

    def test_coop_all_61_extra_fallbacks_locked_tokens_and_cd_scroll_gate(self) -> None:
        """联机支持全 61 官方策略备选/显式首选（不复活已停用默认项）、锁定词扩展、倒计时翻页门控与前端额外备选接线。"""
        from agent import actions as actions_mod
        from agent.coop_support import COOP_STRATEGY_LOCKED_TOKENS

        # 1) 锁定关键词补齐
        for tok in ("尚未解锁", "解锁条件", "本模式不可用"):
            self.assertIn(tok, COOP_STRATEGY_LOCKED_TOKENS)

        # 2) 全 61 策略联机备选与显式首选顺位：放行非默认官方策略且绝不复活已停用默认项
        prio_extra = build_coop_strategy_priority(
            "alphaark",
            user_fallbacks=["band_bonus", "band_ursus", "band_closeout"],
        )
        self.assertEqual(prio_extra, ("band_bonus", "band_ursus", "band_closeout"))

        prio_explicit_extra = build_coop_strategy_priority(
            "alphaark",
            explicit_strategy="band_protect",
            user_fallbacks=["band_bonus", "band_ioleta"],
        )
        self.assertEqual(prio_explicit_extra, ("band_protect", "band_bonus", "band_ioleta"))

        # 默认池内用户显式停用的 band_amiya 绝不能被 explicit_strategy 复活
        prio_no_revive = build_coop_strategy_priority(
            "alphaark",
            explicit_strategy="band_amiya",
            user_fallbacks=["band_bonus", "band_ursus"],
        )
        self.assertEqual(prio_no_revive, ("band_bonus", "band_ursus"))

        # 3) 联机倒计时 cd_sec 门控：cd_sec=2 严禁翻页（0 拖拽）；cd_sec=5 总翻页严格不超过 2 次并可回翻确认首页备选
        class _ScrollCapDev(_FakeController):
            def __init__(self, total_pages: int = 12) -> None:
                super().__init__([np.zeros((720, 1280, 3), dtype=np.uint8)])
                self.total_pages = total_pages
                self.page = 0
                self.drags = 0
                self._y0 = 0
                self._y1 = 0

            def post_screencap(self):
                return _FakeJob(np.full((720, 1280, 3), self.page, dtype=np.uint8))

            def post_touch_down(self, _x, y, *_a, **_kw):
                self.drags += 1
                self._y0 = int(y)
                self._y1 = int(y)
                return _FakeJob(True)

            def post_touch_move(self, _x, y, *_a, **_kw):
                self._y1 = int(y)
                return _FakeJob(True)

            def post_touch_up(self, *_a, **_kw):
                if self._y1 < self._y0:
                    self.page = min(self.total_pages - 1, self.page + 1)
                elif self._y1 > self._y0:
                    self.page = max(0, self.page - 1)
                return _FakeJob(True)

        for cd_val, max_expected_scrolls in ((2, 0), (5, 2)):
            with self.subTest(cd_sec=cd_val), tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(actions_mod.NativeMaaActions, "_sleep", return_value=None), \
                 mock.patch("agent.vision.ShopChangeDetector.wait_for_stability", side_effect=lambda fn, **kw: fn()):
                ctrl = StrongholdAgentController()
                ctrl._preview_path = Path(td) / "preview.png"
                ctrl._ai_state_path = Path(td) / "ai_state.json"
                ctrl._control_path = Path(td) / "manual_control.json"
                ctrl.set_play_mode(PLAY_MODE_COOP)
                fake_br = mock.MagicMock(active_engine_name="AlphaArk", is_alphaark=True, model_only=False, avoid_covenants=set(), _override_locked_fields=set())
                ctrl._get_brain = mock.MagicMock(return_value=fake_br)
                pages = [
                    [StrategyCandidateReading("band_ursus", "铁血军规", "赫拉格", 25, (720, 260), 0.95, "portrait")],
                ] + [
                    [StrategyCandidateReading(f"band_tmp_{i}", f"tmp{i}", "", 25, (720, 260), 0.9, "portrait")]
                    for i in range(1, 12)
                ]
                ctrl.vision.read_strategy_pick_screen = mock.MagicMock(
                    side_effect=[(True, list(pages[0]), (1080, 620)), (False, [], None)]
                )
                ctrl.vision.read_strategy_countdown_sec = mock.MagicMock(return_value=cd_val)
                ctrl.vision.scan_strategy_grid_portraits = mock.MagicMock(
                    side_effect=lambda img, **kw: list(pages[int(img[0, 0, 0])])
                )
                ctrl.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_ursus", (1080, 620), True))
                dev = _ScrollCapDev(total_pages=len(pages))
                res = ctrl.execute_pick_strategy(
                    None,
                    dev,
                    {
                        "brain": "onnx",
                        "model_path": "alphaark",
                        "play_mode": "coop",
                        "strategy_fallbacks": ["band_bonus", "band_ursus"],
                    },
                )
                self.assertTrue(res["confirmed"])
                self.assertEqual(res["picked"], "band_ursus")
                self.assertLessEqual(res["scrolls"], max_expected_scrolls)
                if cd_val == 2:
                    self.assertEqual(dev.drags, 0)
                else:
                    self.assertEqual(res["scrolls"], 2)

        # 4) 前端联机全策略分组选单与追加下拉器接线校验（含零波浪号红线）
        ui_src = workbench_sources(ROOT / "ui")
        for token in (
            'id="selCoopExtraFallback"',
            "onCoopExtraFallbackChange",
            "populateGroupedStrategySelect",
            "renderEdStrategyOptions",
            "coop_only",
            "团伙行动(贾维)",
            "博学多通(佩佩)",
        ):
            self.assertIn(token, ui_src, f"ui/* 缺少必需接线: {token}")
        self.assertNotIn("\x7e", ui_src)


class TestDecisionScreenVisionAndCoopClusteringHardening(unittest.TestCase):
    """3选1/6选1 视觉与联机聚类加固回归：新标题、遮罩屏蔽、已选择不自否、暖色确认键、顶栏容错与单卡邻域消歧。"""

    def setUp(self) -> None:
        data_dir = resolve_data_dir()
        self.vision = StrongholdVision(StrongholdGeometry(data_dir), data_dir)

    def test_reward_titles_solo_body_range_and_read_state_overlay_mask(self) -> None:
        img = np.full((720, 1280, 3), 24, dtype=np.uint8)

        # 1) read_reward_decision_screen 识别「机密商店 / 更换指令 / 秘宝商店 / 道具选择」并放宽正文 cy 到 0.70h
        for title in ("机密商店", "更换指令", "秘宝商店", "道具选择"):
            with self.subTest(title=title):
                top_boxes = [OcrBox(title, 180, 32, 160, 40, 0.99)]
                body_boxes = [
                    OcrBox("维式重锤", 260, 290, 120, 26, 0.98),
                    OcrBox("攻击力+15%", 240, 480, 160, 24, 0.97),  # cy = 492 = 0.683h (在 0.65h..0.70h 新放宽区间内)
                    OcrBox("盟约之币", 580, 290, 120, 26, 0.98),
                    OcrBox("装备时销毁并获得1资金", 540, 482, 200, 24, 0.97),
                    OcrBox("人事部记录", 900, 290, 120, 26, 0.98),
                    OcrBox("确认选择", 590, 486, 100, 28, 0.99),  # cy = 500 >= 0.56h，必须先被识别为确认键且不污染正文
                ]
                with mock.patch.object(self.vision, "_run_ocr", side_effect=[top_boxes, body_boxes]):
                    rd = self.vision.read_reward_decision_screen(None, img)
                self.assertIsNotNone(rd)
                self.assertEqual(rd.kind, "tactical_reward")
                self.assertEqual(rd.confirm_point, (640, 500))
                raw_by_col = {o.col_idx: o.raw_text for o in rd.options}
                self.assertIn("攻击力+15%", raw_by_col[0])
                self.assertIn("装备时销毁", raw_by_col[1])
                self.assertNotIn("确认选择", raw_by_col[1])

        # 2) read_state 休整期遮罩屏蔽所有回合间决策弹窗标题
        for banner in ("战术决策", "道具补给", "装备补给", "机密商店", "更换指令", "悬赏决策"):
            with self.subTest(banner=banner):
                fake_boxes = [OcrBox(banner, 180, 24, 150, 36, 0.99)]
                with mock.patch.object(self.vision, "_run_ocr", return_value=fake_boxes), \
                     mock.patch.object(self.vision, "read_hp", side_effect=AssertionError("遮罩页不得继续读底层 HP")):
                    st = self.vision.read_state(None, img)
                self.assertFalse(st.is_rest_phase)
                self.assertFalse(st.is_ready)
                self.assertIn(banner, st.raw_banner)

        # 3) solo_reward_card_point 实证坐标与越界 clamp
        self.assertEqual(self.vision.solo_reward_card_point(-1, 1280, 720), (346, 317))
        self.assertEqual(self.vision.solo_reward_card_point(0, 1280, 720), (346, 317))
        self.assertEqual(self.vision.solo_reward_card_point(1, 1280, 720), (640, 317))
        self.assertEqual(self.vision.solo_reward_card_point(2, 1280, 720), (934, 317))
        self.assertEqual(self.vision.solo_reward_card_point(5, 1280, 720), (934, 317))

    def test_coop_selected_token_not_self_vetoed_and_warm_button_lit(self) -> None:
        from agent.coop_support import COOP_REWARD_TAKEN_TOKENS, _REWARD_HUD_NOISE_TOKENS, _check_button_lit

        self.assertNotIn("已选择", COOP_REWARD_TAKEN_TOKENS)
        self.assertNotIn("已选定", COOP_REWARD_TAKEN_TOKENS)
        for tok in ("已被选择", "已被选", "不可选", "已占用", "已领取", "已售罄", "已被队友", "他人已选"):
            self.assertIn(tok, COOP_REWARD_TAKEN_TOKENS)
        for tok in (
            "定悬赏目标",
            "计时结束仍未选定将自动分配",
            "计时结束仍未选定",
            "进行协同调整",
            "做好迎战准备",
            "倒计时结束",
            "当前选择",
            "已选择",
            "已选定",
        ):
            self.assertIn(tok, _REWARD_HUD_NOISE_TOKENS)

        # 1) _check_button_lit：青绿 / 琥珀金 / 暖黄 / 高对比亮白字 -> True；暗灰禁用 / 纯黑 / 暗灰字 -> False
        def _btn_img(bg_bgr, text_bgr=None):
            canvas = np.full((720, 1280, 3), 18, dtype=np.uint8)
            cv2.rectangle(canvas, (560, 595), (720, 655), bg_bgr, -1)
            if text_bgr is not None:
                cv2.putText(canvas, "OK!!", (596, 636), cv2.FONT_HERSHEY_SIMPLEX, 1.1, text_bgr, 3)
            return canvas

        self.assertTrue(_check_button_lit(_btn_img((165, 200, 60)), (640, 625)))          # 青绿
        self.assertTrue(_check_button_lit(_btn_img((30, 165, 220)), (640, 625)))          # 琥珀金
        self.assertTrue(_check_button_lit(_btn_img((40, 195, 235)), (640, 625)))          # 暖黄
        self.assertTrue(_check_button_lit(_btn_img((26, 26, 28), (242, 242, 242)), (640, 625)))  # 高对比亮白字
        self.assertFalse(_check_button_lit(_btn_img((65, 65, 65)), (640, 625)))           # 暗灰禁用
        self.assertFalse(_check_button_lit(_btn_img((45, 45, 45), (112, 112, 112)), (640, 625)))  # 暗底暗灰字禁用
        self.assertFalse(_check_button_lit(_btn_img((0, 0, 0)), (640, 625)))              # 纯黑

        # 2) 卡片出现「已选择」「已选定」绝不自我否决；「已被选择」仍稳定判为 text_taken
        img = np.full((720, 1280, 3), 24, dtype=np.uint8)
        coords = [(120, 140, 390, 310), (465, 140, 735, 310), (810, 140, 1080, 310)]
        for x0, y0, x1, y1 in coords:
            _draw_card_patch(img, x0, y0, x1, y1, active=True)
        # 琥珀金确认按钮
        cv2.rectangle(img, (580, 605), (700, 645), (30, 165, 220), -1)
        boxes = [
            OcrBox("已选择", 210, 145, 70, 22, 0.99),
            OcrBox("悬赏·飞行I", 190, 175, 130, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只妖怪，将其击倒者获得1资金", 138, 220, 230, 24, 0.96),
            OcrBox("已选定 悬赏·频次I", 535, 175, 160, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只磨砻，将其击倒者获得1资金", 483, 220, 230, 24, 0.96),
            OcrBox("已被选择", 900, 145, 80, 22, 0.99),
            OcrBox("悬赏·损伤II", 880, 175, 130, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只控潮术师，将其击倒者获得2资金", 828, 220, 230, 24, 0.96),
            OcrBox("确认选择", 590, 610, 100, 30, 0.99),
        ]
        res = cluster_coop_reward_options(
            img,
            boxes,
            kind="bounty",
            matcher=self.vision.matcher,
            equip_tiers=self.vision._equip_tiers,
            option_cls=RewardOptionReading,
        )
        self.assertTrue(res.confirm_lit)
        self.assertEqual([o.available for o in res.all_options], [True, True, False])
        self.assertEqual(res.all_options[2].unavailable_reason, "text_taken")

    def test_coop_top_banner_noise_and_split_fragment_recovery(self) -> None:
        """实机顶栏副标题噪点与卡片换行拆簇均能稳健恢复为 2x3 六卡，且不影响 8 卡错位拦截。"""
        img = np.full((720, 1280, 3), 24, dtype=np.uint8)
        coords = [
            (120, 145, 390, 325),
            (465, 145, 735, 325),
            (810, 145, 1080, 325),
            (120, 385, 390, 565),
            (465, 385, 735, 565),
            (810, 385, 1080, 565),
        ]
        boxes: list[OcrBox] = [
            # 实机常见顶栏残余副标题（直接进入噪声过滤 + 顶部残余横幅剔除）
            OcrBox("定悬赏目标，获取额外奖励", 180, 104, 240, 22, 0.96),
            OcrBox("计时结束仍未选定将自动分配", 480, 104, 260, 22, 0.96),
            OcrBox("进行协同调整，做好迎战准备", 780, 104, 240, 22, 0.96),
            OcrBox("请尽快做出你的选择", 480, 114, 220, 22, 0.95),  # cy=125 < 0.19*720=136.8，未在硬编码噪声中，由容错 1 剔除
        ]
        for idx, (x0, y0, x1, y1) in enumerate(coords):
            _draw_card_patch(img, x0, y0, x1, y1, active=True)
            boxes.append(OcrBox(f"悬赏·特异I", x0 + 80, y0 + 18, 130, 24, 0.98))
            # 第 0 张卡故意制造略大于 max_v_gap(75.6px) 的 96px 纵向裂隙，验证受限碎片合并容错 2
            desc_y = (y0 + 138) if idx == 0 else (y0 + 82)
            boxes.append(OcrBox(f"为自身接下来两场作战添加1只雪孩子获得1资金", x0 + 18, desc_y, 230, 24, 0.96))

        _draw_confirm_btn(img, 640, 635, lit=True)
        boxes.append(OcrBox("确认选择", 590, 620, 100, 30, 0.99))

        res = cluster_coop_reward_options(
            img,
            boxes,
            kind="bounty",
            matcher=self.vision.matcher,
            equip_tiers=self.vision._equip_tiers,
            option_cls=RewardOptionReading,
        )
        self.assertEqual(res.layout, "coop_2x3")
        self.assertEqual(len(res.all_options), 6)
        self.assertEqual(len(res.selectable_options), 6)
        self.assertTrue(any("top_banner_pruned" in r for r in res.skipped_reasons))
        self.assertTrue(any("fragment_merged" in r for r in res.skipped_reasons))

    def test_locate_decision_card_by_meta_duplicate_name_disambiguation_and_confirm(self) -> None:
        """轻量单卡目标定位：重名悬赏卡按邻域敌怪名/金币二次消歧、罗马阶防串台、无绿灯阈值提取确认键。"""
        # 故意使用暗底暖色按钮（非绿灯），确认 locate_decision_card_by_meta 不依赖绿灯阈值
        img = np.full((720, 1280, 3), 24, dtype=np.uint8)
        boxes = [
            # 左卡：悬赏·飞行II（暴鸰，2资金）
            OcrBox("悬赏·飞行II", 210, 190, 120, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只暴鸰", 150, 265, 240, 24, 0.96),
            OcrBox("将其击倒者获得2资金", 170, 298, 200, 24, 0.96),
            # 中卡：悬赏·飞行II（开天汽水瓶，2资金）
            OcrBox("悬赏·飞行II", 580, 190, 120, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只开天汽水瓶", 510, 265, 260, 24, 0.96),
            OcrBox("将其击倒者获得2资金", 540, 298, 200, 24, 0.96),
            # 右卡：悬赏·飞行I（妖怪，1资金）— 验证 I 不会误命中 II
            OcrBox("悬赏·飞行I", 940, 190, 110, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只妖怪", 880, 265, 240, 24, 0.96),
            OcrBox("将其击倒者获得1资金", 900, 298, 200, 24, 0.96),
            # 底部确认按钮
            OcrBox("确认选择", 590, 580, 100, 30, 0.99),
        ]
        target_cards = [
            {
                "opt_idx": 1,
                "oid": "enemyeffect_10_6",
                "kind": "bounty",
                "name": "悬赏·飞行II",
                "desc": "为自身接下来两场作战添加1只开天汽水瓶，将其击倒者获得2资金",
                "coin": 2,
            },
            {
                "opt_idx": 0,
                "oid": "enemyeffect_10_5",
                "kind": "bounty",
                "name": "悬赏·飞行II",
                "desc": "为自身接下来两场作战添加1只暴鸰，将其击倒者获得2资金",
                "coin": 2,
            },
            {
                "opt_idx": 2,
                "oid": "enemyeffect_10_4",
                "kind": "bounty",
                "name": "悬赏·飞行I",
                "desc": "为自身接下来两场作战添加1只妖怪，将其击倒者获得1资金",
                "coin": 1,
            },
        ]
        with mock.patch.object(self.vision, "_run_ocr", return_value=boxes) as m_ocr:
            loc = self.vision.locate_decision_card_by_meta(None, img, target_cards, coop_mode=True)

        m_ocr.assert_called_once()
        self.assertEqual(loc["ocr_box_count"], len(boxes))
        self.assertEqual(loc["confirm_point"], (640, 595))
        self.assertIsNotNone(loc["matched"])
        # rank 0 (开天汽水瓶) 精准落在中卡区域
        self.assertEqual(loc["matched"]["opt_idx"], 1)
        self.assertEqual(loc["matched"]["rank_index"], 0)
        self.assertIn("disambig", loc["matched"]["match_mode"])
        self.assertTrue(500 <= loc["matched"]["tap_point"][0] <= 780)
        # all_matches 3 张全命中且各自落在对应区域（暴鸰在左、妖怪在右）
        self.assertEqual(len(loc["all_matches"]), 3)
        by_opt = {m["opt_idx"]: m for m in loc["all_matches"]}
        self.assertTrue(140 <= by_opt[0]["tap_point"][0] <= 400)
        self.assertTrue(870 <= by_opt[2]["tap_point"][0] <= 1130)

        # 反例校验：当屏幕只有「悬赏·飞行II」时，搜索「悬赏·飞行I」不得因前缀子串串台误命中
        only_ii_boxes = [
            OcrBox("悬赏·飞行II", 580, 190, 120, 26, 0.98),
            OcrBox("为自身接下来两场作战添加1只开天汽水瓶，将其击倒者获得2资金", 510, 265, 260, 24, 0.96),
        ]
        with mock.patch.object(self.vision, "_run_ocr", return_value=only_ii_boxes):
            loc_no_bleed = self.vision.locate_decision_card_by_meta(
                None,
                img,
                [{"opt_idx": 2, "name": "悬赏·飞行I", "desc": "为自身接下来两场作战添加1只妖怪，将其击倒者获得1资金", "coin": 1}],
            )
        self.assertIsNone(loc_no_bleed["matched"])


if __name__ == "__main__":
    unittest.main()
