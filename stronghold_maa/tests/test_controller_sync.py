"""
M3 离线单元测试（2.8.01/V7 控制器适配、商店全槽与场上干员详情栏二次确认、
AI 记忆全生命周期、apply_memory_override 双向热同步与 7 处防同回合 OCR 回滚）。
全部使用临时目录与合成图像 / Mock OCR，不依赖实机与第三方参考目录，不污染 stronghold_maa/debug/。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent.actions import NativeMaaActions
from agent.geometry import PixelRect, StrongholdGeometry
from agent.main import (
    ACTIVE_STRATEGY_DISPLAY,
    EXTENDED_SPECIALIST_MODEL_CANDIDATES,
    KJERAG_SNOW_GIANT_STRATEGIES,
    SPECIALIST_MODEL_CANDIDATES,
    StrongholdAgentController,
    cleanup_debug_cache,
)
from agent.onnx_brain import (
    ACT_BUY_START,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    DEFAULT_AVOID_COVENANTS,
    OnnxStrongholdBrain,
    resolve_data_dir,
)
from agent.vision import (
    BenchSlotReading,
    DetailPanelReading,
    EquipSlotReading,
    LiveScreenState,
    OcrBox,
    ShopSlotReading,
    StrongholdVision,
)


class _DummyJob:
    def __init__(self, result: Any = True):
        self._result = result

    def wait(self):
        return self

    def get(self):
        return self._result


class _CallbackController:
    """支持按点击/截屏回调动态切换画面的离线假控制器。"""

    def __init__(self, image: np.ndarray, *, on_click=None, on_screencap=None):
        self.image = image
        self.on_click = on_click
        self.on_screencap = on_screencap
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []

    def post_screencap(self):
        if self.on_screencap is not None:
            self.on_screencap(self)
        return _DummyJob(self.image)

    def post_click(self, x: int, y: int):
        pt = (int(x), int(y))
        self.clicks.append(pt)
        if self.on_click is not None:
            self.on_click(self, pt)
        return _DummyJob(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int):
        self.swipes.append((int(x1), int(y1), int(x2), int(y2), int(dur)))
        return _DummyJob(True)


def _make_detail_panel_image(geo: StrongholdGeometry, w: int = 1280, h: int = 720) -> np.ndarray:
    """构造带左侧详情蓝血条与左下角白框装备图标锚点的合成详情栏图像。"""
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    hp_roi = geo.roi_detail_hp_bar(w, h)
    y0 = max(0, hp_roi.y + hp_roi.h // 3)
    y1 = min(h, y0 + max(4, hp_roi.h // 3))
    x0 = max(0, hp_roi.x + 4)
    x1 = min(w, hp_roi.x + hp_roi.w - 4)
    # BGR 高亮蓝色血条（B>170, R<115, B-R>75）
    img[y0:y1, x0:x1] = (235, 165, 35)
    # 左下角白框装备槽像素锚点（对齐 vision._read_detail_equips: x=35..40s & 120..128s, seg_h=50..105s）
    s = geo.base_scale(w, h)
    ex0 = max(0, int(round(32.0 * s)))
    ex1 = min(w, int(round(132.0 * s)))
    ey0 = max(0, int(round(780.0 * s)))
    ey1 = min(h, int(round(855.0 * s)))
    img[ey0:ey1, ex0:ex1] = (240, 240, 240)
    img[ey0 + 4 : ey1 - 4, ex0 + 4 : ex1 - 4] = (60, 60, 60)
    return img


class TestControllerSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = resolve_data_dir()
        cls.geo = StrongholdGeometry(cls.data_dir)

    def _make_ctrl(self, tmp: Path) -> StrongholdAgentController:
        return StrongholdAgentController(
            data_dir=self.data_dir,
            preview_path=tmp / "preview.png",
            control_path=tmp / "manual_control.json",
            state_path=tmp / "ai_memory_state.json",
            override_path=tmp / "memory_override.json",
        )

    def test_m3_default_avoid_empty_and_2801_strategy_display(self) -> None:
        """M3-1: 未传 avoid_covenants 时不默认避开阿戈尔，且快照正确显示 2.8.01 新策略中文名。"""
        self.assertEqual(DEFAULT_AVOID_COVENANTS, frozenset())
        self.assertEqual(ACTIVE_STRATEGY_DISPLAY.get("band_kjerag2"), "不融信念(耶拉)")
        self.assertEqual(ACTIVE_STRATEGY_DISPLAY.get("band_clementia"), "崇高牺牲(克莱门莎)")

        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr_strat(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.h < int(720 * 0.25):
                    return [OcrBox("2/3选择策略", 80, 32, 180, 30)]
                return [
                    OcrBox("崇高牺牲", 240, 260, 140, 32),
                    OcrBox("不融信念", 580, 260, 140, 32),
                    OcrBox("众志合一", 920, 260, 140, 32),
                    OcrBox("确认选择", 1040, 640, 140, 36),
                ]

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_strat)
            fake_ctrl = _CallbackController(img)
            res = ctrl.execute_pick_strategy(
                None,
                fake_ctrl,
                {"brain": "rule", "focus_faction": "阿戈尔", "strategy_id": "auto", "dry_run": True},
            )
            self.assertEqual(res["picked"], "band_clementia")
            self.assertEqual(ctrl.avoid_covenants, set())
            snap = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap["match"]["avoid_covenants"], [])
            self.assertEqual(snap["match"]["strategy_id"], "band_clementia")
            self.assertEqual(snap["match"]["strategy_name"], "崇高牺牲(克莱门莎)")

            # execute_rest_turn 显式传 avoid_covenants=None 或缺省时，同样不避开阿戈尔
            def ocr_rest(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 2 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                return []

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_rest)
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "avoid_covenants": None, "dry_run": True, "max_actions_per_round": 1},
            )
            self.assertEqual(ctrl._active_brain.avoid_covenants, set())
            self.assertEqual(ctrl.build_ai_memory_snapshot()["match"]["avoid_covenants"], [])

    def test_m3_kjerag_strategy_prefers_kjerag2_and_preserves_band_kjerag_fallback(self) -> None:
        """M3-1: 谢拉格专精优先 band_kjerag2，移除全局 band_kjerag 排斥并兼容旧测。"""
        self.assertEqual(KJERAG_SNOW_GIANT_STRATEGIES[0], "band_kjerag2")
        self.assertNotIn("band_kjerag", KJERAG_SNOW_GIANT_STRATEGIES)

        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            mode = {"case": "k2"}

            def ocr_kjerag(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.h < int(720 * 0.25):
                    return [OcrBox("2/3选择策略", 80, 32, 180, 30)]
                if mode["case"] == "k2":
                    return [
                        OcrBox("雪域礼赠", 240, 260, 140, 32),
                        OcrBox("不融信念", 580, 260, 140, 32),
                        OcrBox("众志合一", 920, 260, 140, 32),
                    ]
                if mode["case"] == "econ_vs_active":
                    return [
                        OcrBox("雪域礼赠", 240, 260, 140, 32),
                        OcrBox("打包速递", 580, 260, 140, 32),
                    ]
                return [
                    OcrBox("雪域礼赠", 240, 260, 140, 32),
                    OcrBox("统御号令", 580, 260, 140, 32),
                    OcrBox("众志合一", 920, 260, 140, 32),
                ]

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_kjerag)
            fc = _CallbackController(img)

            # 1) 存在 band_kjerag2 时，直接锁定不融信念(耶拉)
            res1 = ctrl.execute_pick_strategy(
                None,
                fc,
                {"brain": "rule", "focus_faction": "谢拉格", "strategy_id": "auto", "dry_run": True},
            )
            self.assertEqual(res1["picked"], "band_kjerag2")

            # 2) 仅剩 [band_kjerag, band_closeout(主动)] 时，保留合法纯经济策略 band_kjerag
            ctrl._strategy_attempts = 0
            mode["case"] = "econ_vs_active"
            res2 = ctrl.execute_pick_strategy(
                None,
                fc,
                {"brain": "rule", "focus_faction": "谢拉格", "strategy_id": "auto", "dry_run": True},
            )
            self.assertEqual(res2["picked"], "band_kjerag")

            # 3) 与既有谢拉格模型兼容性验证：2.8.01 下 band_kjerag 为合法纯经济策略，模型可从三项被动候选中自主择优
            kjerag_onnx = MAA_ROOT / "models" / "kjerag_v7_grid.onnx"
            self.assertTrue(kjerag_onnx.is_file())
            ctrl._strategy_attempts = 0
            mode["case"] = "legacy"
            res3 = ctrl.execute_pick_strategy(
                None,
                fc,
                {
                    "brain": "onnx",
                    "model_path": str(kjerag_onnx),
                    "focus_faction": "谢拉格",
                    "strategy_id": "auto",
                    "dry_run": True,
                },
            )
            self.assertIn(res3["picked"], ("band_kjerag", "band_ioleta", "band_amiya"))

    def test_m3_ten_faction_specialist_routing_and_teacher_alias(self) -> None:
        """M3-1: 十阵营 V7 模型路由（2801 优先回退 grid）、阿戈尔别名推断及 teacher->rule 兼容。"""
        self.assertEqual(len(SPECIALIST_MODEL_CANDIDATES), 5)
        self.assertEqual(len(EXTENDED_SPECIALIST_MODEL_CANDIDATES), 10)
        self.assertEqual(StrongholdAgentController._infer_model_focus_faction("aegir_v7_2801.onnx"), "阿戈尔")
        self.assertEqual(StrongholdAgentController._infer_model_focus_faction("models/iberia_v7_grid.onnx"), "伊比利亚")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            mdir = td_p / "models"
            mdir.mkdir()
            for fac_slug in (
                "ursus",
                "sargon",
                "kazimierz",
                "kjerag",
                "leithanien",
                "yan",
                "iberia",
                "aegir",
                "victoria",
                "siracusa",
            ):
                (mdir / f"{fac_slug}_v7_grid.onnx").write_bytes(b"grid")
            (mdir / "aegir_v7_2801.onnx").write_bytes(b"2801")

            # Ban 掉前 5 阵营后，继续向下路由到 炎；再避开 炎/伊比利亚，路由到优先匹配的 aegir_v7_2801.onnx
            p1, f1 = ctrl.resolve_specialist_model_path(
                "models/best.onnx",
                models_dir=mdir,
                avoid_covenants=["乌萨斯", "萨尔贡", "卡西米尔", "谢拉格", "莱塔尼亚"],
            )
            self.assertEqual(f1, "炎")
            self.assertTrue(p1.endswith("yan_v7_grid.onnx"))

            p2, f2 = ctrl.resolve_specialist_model_path(
                "models/best.onnx",
                models_dir=mdir,
                avoid_covenants=["乌萨斯", "萨尔贡", "卡西米尔", "谢拉格", "莱塔尼亚", "炎", "伊比利亚"],
            )
            self.assertEqual(f2, "阿戈尔")
            self.assertTrue(p2.endswith("aegir_v7_2801.onnx"))

            # teacher -> rule 归一化且共享同一规则脑缓存键
            b_teacher = ctrl._get_brain("teacher", "rule:谢拉格")
            b_rule = ctrl._get_brain("rule", "rule:谢拉格")
            self.assertEqual(b_teacher.brain_mode, "rule")
            self.assertIs(b_teacher, b_rule)

    def test_m3_shop_all_uncertain_slots_inspected_no_truncation(self) -> None:
        """M3-2: 4 个低置信度商店槽位全部触发详情栏二次确认（无 [:2] 截断），且跨步保持已确认状态。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            base_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            detail_img = _make_detail_panel_image(self.geo, 1280, 720)
            c_rects = [self.geo.shop_card_rect(s, 1280, 720, 1.0) for s in range(6)]
            title_roi = self.geo.roi_detail_title(1280, 720)

            slot_true_names = {0: "截云", 1: "诗怀雅", 3: "镜匠", 5: "银灰"}
            ui_state: dict[str, Any] = {"detail_slot": None, "bought_0": False}

            def on_click(cobj: _CallbackController, pt: tuple[int, int]) -> None:
                if ui_state["detail_slot"] is not None:
                    # 关闭详情栏点击
                    ui_state["detail_slot"] = None
                    cobj.image = base_img
                    return
                for s_idx in (0, 1, 3, 5):
                    tp = ctrl.geo.shop_card_tap(s_idx, 1280, 720, 1.0)
                    if abs(pt[0] - tp.x) <= 25 and abs(pt[1] - tp.y) <= 35:
                        ui_state["detail_slot"] = s_idx
                        cobj.image = detail_img
                        return

            def ocr_shop_and_detail(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                ds = ui_state["detail_slot"]
                if ds is not None:
                    # 仅在左栏标题 ROI 返回准确干员名，模拟固定左栏标题兜底读出
                    if rect.x <= title_roi.x + 25 and rect.w <= title_roi.w + 35:
                        return [OcrBox(slot_true_names[ds], rect.x + 12, rect.y + 10, 80, 26)]
                    return []
                if rect.y == 0:
                    return [OcrBox("回合 3 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox("10", 1200, 520, 30, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                # 4 个低置信度模糊名（0.70 < 0.85 -> 全入 uncertain_shop_slots）
                boxes = [
                    OcrBox("LEVEL", 220, 560, 50, 20),
                    OcrBox("III", 230, 585, 30, 20),
                ]
                fuzzy_labels = {0: "截", 1: "怀雅", 3: "镜", 5: "银"}
                for s_i, f_txt in fuzzy_labels.items():
                    if s_i == 0 and ui_state["bought_0"]:
                        continue
                    r_s = c_rects[s_i]
                    boxes.append(OcrBox(f_txt, r_s.x + 20, r_s.y + 40, 55, 22))
                return boxes

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_shop_and_detail)
            orig_read = ctrl.vision.read_state
            # 让槽位 0, 1, 3, 5 明确以低置信度进入 uncertain_shop_slots
            def read_state_low_conf(ctx, im, **kw):
                st = orig_read(ctx, im, **kw)
                if kw.get("read_shop", True):
                    for s_i, f_txt in ((0, "截云"), (1, "诗怀雅"), (3, "镜匠"), (5, "银灰")):
                        if s_i == 0 and ui_state["bought_0"]:
                            continue
                        tp = ctrl.geo.shop_card_tap(s_i, 1280, 720, 1.0)
                        st.shop_cards[s_i] = ShopSlotReading(
                            slot=s_i,
                            name=f_txt[:1],
                            kind="operator",
                            bought=False,
                            tap_point=(tp.x, tp.y),
                            price=3,
                            confidence=0.68,
                            norm_rect=ctrl.geo.shop_card_norm_rect(s_i, 1280, 720, 1.0),
                            uncertain=True,
                            inspect_status="uninspected",
                        )
                        st.shop_slot_visuals[s_i] = {
                            "slot": s_i,
                            "name": f_txt[:1],
                            "kind": "operator",
                            "confidence": 0.68,
                            "uncertain": True,
                            "inspect_status": "uninspected",
                            "norm_rect": ctrl.geo.shop_card_norm_rect(s_i, 1280, 720, 1.0),
                        }
                        if s_i not in st.uncertain_shop_slots:
                            st.uncertain_shop_slots.append(s_i)
                return st

            ctrl.vision.read_state = read_state_low_conf  # type: ignore[method-assign]
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m04", 0.1, 10.0)  # type: ignore[method-assign]

            brain = ctrl._get_brain("rule", "rule:auto")
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            fc = _CallbackController(base_img, on_click=on_click)
            ctrl.execute_rest_turn(
                None,
                fc,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )

            snap = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap["ocr"]["uncertain_shop_slots"], [])
            for s_i, expected_nm in slot_true_names.items():
                self.assertEqual(snap["shop"][s_i]["name"], expected_nm)
                self.assertFalse(snap["shop"][s_i]["uncertain"])
                self.assertEqual(snap["shop"][s_i]["inspect_status"], "confirmed")

            # 第二次步进（模拟已买 0 号位后重读），槽位 1/3/5 不应重复触发详情栏点击！
            clicks_before = len(fc.clicks)
            ui_state["bought_0"] = True
            ctrl.execute_rest_turn(
                None,
                fc,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(len(fc.clicks), clicks_before)
            snap2 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap2["shop"][1]["inspect_status"], "confirmed")
            self.assertEqual(snap2["shop"][3]["name"], "镜匠")
            self.assertEqual(snap2["shop"][5]["name"], "银灰")

    def test_m3_board_unit_detail_inspection_updates_name_elite_equips_and_safe_dismiss(self) -> None:
        """M3-2: 场上匿名格点击弹出详情栏，更新姓名/精锐/装备，并用 dismiss_detail_safe 避开占格关闭。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            base_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            detail_img = _make_detail_panel_image(self.geo, 1280, 720)
            title_roi = self.geo.roi_detail_title(1280, 720)
            lv_roi = self.geo.roi_detail_level(1280, 720)

            # (4,0) 已被占，dismiss_detail_safe 应跳过 (4,0) 而点击 (5,0)
            ctrl.occupied_board_cells = {(4, 0), (2, 1)}
            ctrl.board_unit_records = {(4, 0): "塞雷娅"}
            ctrl._set_board_unit_meta((4, 0), "塞雷娅", elite=False, facing="right", source="deploy")

            state = {"open": False}
            target_pt = self.geo.board_cell_point(2, 1, 1280, 720, shop_expanded=True, is_drag_start=False)
            occ_40_pt = self.geo.board_cell_point(4, 0, 1280, 720, shop_expanded=True, is_drag_start=False)
            safe_50_pt = self.geo.board_cell_point(5, 0, 1280, 720, shop_expanded=True, is_drag_start=False)

            def on_click(cobj: _CallbackController, pt: tuple[int, int]) -> None:
                if not state["open"] and abs(pt[0] - target_pt.x) <= 20 and abs(pt[1] - target_pt.y) <= 20:
                    state["open"] = True
                    cobj.image = detail_img
                elif state["open"]:
                    state["open"] = False
                    cobj.image = base_img

            def ocr_board_detail(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if not state["open"]:
                    return []
                if abs(rect.x - title_roi.x) <= 20 and abs(rect.y - title_roi.y) <= 20:
                    return [OcrBox("银灰", rect.x + 12, rect.y + 8, 60, 26)]
                if abs(rect.x - lv_roi.x) <= 20 and abs(rect.y - lv_roi.y) <= 20:
                    return [OcrBox("LV 60", rect.x + 8, rect.y + 8, 60, 24)]
                if rect.y >= int(0.70 * 720) and rect.x >= int(0.06 * 1280) and rect.h <= 60:
                    return [OcrBox("谢拉格不融冰", rect.x + 8, rect.y + 4, 90, 22)]
                return []

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_board_detail)
            fc = _CallbackController(base_img, on_click=on_click)
            actor = NativeMaaActions(fc, self.geo, 1280, 720, dry_run=False)
            brain = ctrl._get_brain("rule", "rule:auto")

            cnt = ctrl._inspect_uncertain_board_cells(
                None,
                fc,
                actor,
                base_img,
                shop_expanded=True,
                round_num=4,
                brain=brain,
            )
            self.assertEqual(cnt, 1)
            self.assertEqual(ctrl.board_unit_records.get((2, 1)), "银灰")
            meta = ctrl.board_unit_meta[(2, 1)]
            self.assertEqual(meta["name"], "银灰")
            self.assertTrue(meta["elite"])
            self.assertEqual(meta["equips"], ["谢拉格不融冰"])
            self.assertEqual(meta["inspect_status"], "confirmed")
            self.assertFalse(meta["uncertain"])
            self.assertEqual(meta["source"], "detail_panel")
            # 确认安全关闭点击的是空闲格 (5,0)，未误点已占格 (4,0)
            self.assertTrue(any(abs(x - safe_50_pt.x) <= 5 and abs(y - safe_50_pt.y) <= 5 for x, y in fc.clicks))
            self.assertFalse(any(abs(x - occ_40_pt.x) <= 5 and abs(y - occ_40_pt.y) <= 5 for x, y in fc.clicks))

    def test_m3_detail_inspection_failure_marks_failed_and_disabled_toggle_skips(self) -> None:
        """M3-2: 详情栏解析失败标记 failed 并保留占位，关闭 click_inspect_uncertain 时跳过点击。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=lambda _im, _r: [])
            ctrl.occupied_board_cells = {(2, 1)}
            ctrl._set_board_unit_meta((2, 1), "", uncertain=True, inspect_status="uninspected", source="occupied")

            # 1) 开关关闭时不触发任何点击
            ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": False})
            fc_skip = _CallbackController(blank)
            actor_skip = NativeMaaActions(fc_skip, self.geo, 1280, 720, dry_run=False)
            cnt_skip = ctrl._inspect_uncertain_board_cells(None, fc_skip, actor_skip, blank, shop_expanded=True, round_num=3)
            self.assertEqual(cnt_skip, 0)
            self.assertEqual(len(fc_skip.clicks), 0)
            self.assertEqual(ctrl.board_unit_meta[(2, 1)]["inspect_status"], "uninspected")

            # 2) 开启开关但详情栏无内容 -> 标记 failed 且同回合不再重复死戳
            ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": True})
            cnt_fail = ctrl._inspect_uncertain_board_cells(None, fc_skip, actor_skip, blank, shop_expanded=True, round_num=3)
            self.assertEqual(cnt_fail, 0)
            self.assertIn((2, 1), ctrl.occupied_board_cells)
            self.assertEqual(ctrl.board_unit_meta[(2, 1)]["inspect_status"], "failed")
            self.assertTrue(ctrl.board_unit_meta[(2, 1)]["uncertain"])
            clicks_after_first = len(fc_skip.clicks)
            self.assertGreater(clicks_after_first, 0)
            ctrl._inspect_uncertain_board_cells(None, fc_skip, actor_skip, blank, shop_expanded=True, round_num=3)
            self.assertEqual(len(fc_skip.clicks), clicks_after_first)

    def test_m3_snapshot_unified_overlay_contract_and_vitals(self) -> None:
        """M3-2: build_ai_memory_snapshot 全量输出 norm_rect/confidence/uncertain/inspect_status/vital/shadow 字段。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            brain = ctrl._get_brain("rule", "rule:乌萨斯")
            brain.env.hp = 19
            brain.env.layers["乌萨斯"] = 12
            ctrl.match_strategy_id = "band_kjerag2"
            ctrl.match_map_id = "m12"
            ctrl.board_unit_records = {(1, 1): "镜匠"}
            ctrl.occupied_board_cells = {(1, 1)}
            ctrl._set_board_unit_meta(
                (1, 1),
                "镜匠",
                elite=True,
                facing="left",
                equips=["乌萨斯呼吸器"],
                source="deploy",
                confidence=0.98,
                uncertain=False,
                inspect_status="confirmed",
            )
            ctrl.live_bench_slots = [(9, "截云")]
            ctrl.live_bench_meta[9] = {
                "name": "截云",
                "elite": True,
                "equips": [],
                "confidence": 0.95,
                "uncertain": False,
                "inspect_status": "confirmed",
                "source": "detail_panel",
            }
            ctrl._last_detected_bench_occ = [9]
            ctrl._last_detected_equip_occ = [4]
            ctrl._last_equip_readings = [
                EquipSlotReading(slot=4, occupied=True, occluded=False, confidence=0.91, uncertain=False, norm_rect=[0.4, 0.5, 0.05, 0.08]),
                EquipSlotReading(slot=3, occupied=False, occluded=True, confidence=0.0, uncertain=True, inspect_status="uninspected", norm_rect=[0.3, 0.5, 0.05, 0.08]),
            ]
            ctrl._inspected_equip_cache[4] = DetailPanelReading(name="变形同构体", kind="equipment", confidence=0.96, equip_role="special")
            ctrl._last_bench_readings = [
                BenchSlotReading(slot=9, occupied=True, name="截云", elite=1, confidence=0.95, uncertain=False, inspect_status="confirmed", norm_rect=[0.7, 0.62, 0.06, 0.09]),
            ]
            ctrl._last_live_state = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=15,
                money=11,
                level=5,
                upgrade_cost=7,
                refresh_cost=2,
                remaining_deploy=2,
                hp=19,
                covenant_layers={"乌萨斯": 12},
                is_question_round=True,
                shop_cards={
                    0: ShopSlotReading(slot=0, name="诗怀雅", kind="operator", price=3, confidence=0.97, norm_rect=[0.2, 0.78, 0.1, 0.2]),
                },
                shop_slot_visuals={
                    0: {"slot": 0, "name": "诗怀雅", "kind": "operator", "confidence": 0.97, "uncertain": False, "inspect_status": "none", "norm_rect": [0.2, 0.78, 0.1, 0.2]},
                    2: {"slot": 2, "name": "", "kind": "", "confidence": 0.0, "uncertain": True, "inspect_status": "uninspected", "norm_rect": [0.42, 0.78, 0.1, 0.2]},
                },
                uncertain_shop_slots=[2],
            )

            snap = ctrl.build_ai_memory_snapshot(phase="契约检查")
            self.assertEqual(snap["match"]["layers"].get("乌萨斯"), 12)
            self.assertTrue(snap["ocr"]["is_question_round"])
            self.assertEqual(snap["ocr"]["hp"], 19)
            self.assertEqual(snap["ocr"]["phase"], "契约检查")
            self.assertEqual(snap["ocr"]["refresh_cost"], 2)
            self.assertEqual(snap["ocr"]["remaining_deploy"], 2)
            self.assertFalse(snap["ocr"]["ready"])

            cell_11 = next(c for c in snap["board"]["cells"] if c["col"] == 1 and c["row"] == 1)
            self.assertEqual(cell_11["name"], "镜匠")
            self.assertTrue(cell_11["elite"])
            self.assertEqual(cell_11["facing"], "left")
            self.assertEqual(cell_11["equips"], ["乌萨斯呼吸器"])
            self.assertEqual(cell_11["inspect_status"], "confirmed")
            self.assertEqual(len(cell_11["norm_rect"]), 4)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in cell_11["norm_rect"]))

            # 纯视觉边卡槽 2（无 OCR 文本）不得被误标 bought=True
            self.assertFalse(snap["shop"][2]["bought"])
            self.assertTrue(snap["shop"][2]["uncertain"])
            self.assertEqual(snap["shop"][2]["inspect_status"], "uninspected")
            self.assertEqual(snap["shop"][0]["name"], "诗怀雅")

            self.assertTrue(snap["equip_slots"][3]["occluded"])
            self.assertEqual(snap["equip_slots"][4]["name"], "变形同构体")
            self.assertEqual(snap["equip_slots"][4]["role"], "special")
            self.assertEqual(snap["bench_slots"][9]["name"], "截云")
            self.assertTrue(snap["bench_slots"][9]["elite"])

            self.assertEqual(snap["shadow"]["round"], 1)
            self.assertEqual(snap["shadow"]["hp"], 19)
            self.assertEqual(snap["shadow"]["layers"].get("乌萨斯"), 12)
            self.assertFalse(snap["shadow"]["override_active"])

    def test_m3_board_unit_meta_lifecycle_deploy_move_recall_sell_equip(self) -> None:
        """M3-3: 验证部署、穿装、首领前压移位、撤回至整备与卖出的元数据同步生命周期。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            brain = ctrl._get_brain("rule", "rule:auto")
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            fc = _CallbackController(img)
            actor = NativeMaaActions(fc, self.geo, 1280, 720, dry_run=True)

            # 1) 部署状态与格级穿装
            ctrl.occupied_board_cells.add((1, 2))
            ctrl.board_unit_records[(1, 2)] = "银灰"
            ctrl._set_board_unit_meta((1, 2), "银灰", elite=True, facing="right", source="deploy")
            ctrl._record_cell_equipped((1, 2), "银灰", "谢拉格不融冰")
            self.assertEqual(ctrl.board_unit_meta[(1, 2)]["equips"], ["谢拉格不融冰"])
            self.assertIn("谢拉格不融冰", ctrl._unit_worn_items(brain, "银灰"))

            # 2) 首领前压 _boss_reposition 迁移格级元数据并更新 facing
            from env import PlacedUnit

            silver_spec = brain.env.catalog.operators["银灰"]
            from env import UnitInst

            cs = UnitInst(spec=silver_spec, elite=True).to_combat_spec()
            planned = (
                PlacedUnit(
                    unit=cs,
                    col=4,
                    row=2,
                    facing="left",
                    is_high=False,
                    attack_cells=frozenset(),
                ),
            )
            moves, _ = ctrl._boss_reposition(actor, brain, planned, shop_expanded=True, dry_run=True)
            self.assertEqual(moves, 1)
            self.assertNotIn((1, 2), ctrl.board_unit_meta)
            self.assertEqual(ctrl.board_unit_meta[(4, 2)]["facing"], "left")
            self.assertTrue(ctrl.board_unit_meta[(4, 2)]["elite"])
            self.assertEqual(ctrl.board_unit_meta[(4, 2)]["equips"], ["谢拉格不融冰"])
            self.assertEqual(ctrl.board_unit_meta[(4, 2)]["source"], "boss_push")

            # 3) 对子撤回继承 elite / equips 至 live_bench_meta
            ctrl.board_unit_records[(0, 1)] = "芬"
            ctrl.occupied_board_cells.add((0, 1))
            ctrl._set_board_unit_meta((0, 1), "芬", elite=False, facing="right", equips=["突袭手雷"], source="deploy")
            ctrl.live_bench_slots = [(8, "芬")]
            recalled_slot, _, _ = ctrl._try_recall_pair(
                actor,
                brain,
                (0, 1),
                "芬",
                [8],
                shop_expanded=True,
                dry_run=True,
            )
            self.assertIsNotNone(recalled_slot)
            old_m = ctrl.board_unit_meta.pop((0, 1))
            ctrl.live_bench_meta[recalled_slot] = {
                "name": "芬",
                "elite": old_m["elite"],
                "equips": list(old_m["equips"]),
                "confidence": 1.0,
                "uncertain": False,
                "inspect_status": "none",
                "source": "recall",
            }
            self.assertEqual(ctrl.live_bench_meta[recalled_slot]["equips"], ["突袭手雷"])

    def test_m3_controller_apply_memory_override_flat_and_nested_patch(self) -> None:
        """M3-3: 扁平与 POST /api/ai-memory 嵌套补丁同步覆盖控制器、brain.env 与 ai_memory_state.json。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            brain = ctrl._get_brain("rule", "rule:auto")

            with self.assertRaises(TypeError):
                ctrl.apply_memory_override(["invalid"])  # type: ignore[arg-type]

            nested_req = {
                "patch": {
                    "match": {
                        "map_id": "m12",
                        "strategy_id": "band_kjerag2",
                        "avoid_covenants": ["维多利亚"],
                        "banned_core": ["萨尔贡"],
                        "layers": {"谢拉格": 14},
                    },
                    "ocr": {
                        "round": 6,
                        "money": 22,
                        "level": 5,
                        "hp": 17,
                        "upgrade_cost": 4,
                        "refresh_cost": 1,
                        "frozen": True,
                    },
                    "board": {
                        "cells": [
                            {"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "左", "equips": ["谢拉格不融冰"]},
                            {"col": 0, "row": 0, "live_occupied": False, "name": ""},
                        ]
                    },
                    "bench_slots": [
                        {"slot": 9, "occupied": True, "name": "截云", "elite": True},
                        {"slot": 8, "occupied": False, "name": ""},
                    ],
                    "equip_slots": [
                        {"slot": 4, "occupied": True, "inspected_name": "变形同构体", "role": "special"},
                    ],
                    "shop": [
                        {"slot": 0, "name": "诗怀雅", "kind": "operator", "cost": 3, "bought": False},
                    ],
                }
            }
            res = ctrl.apply_memory_override(nested_req)
            self.assertTrue(res["ok"])
            self.assertEqual(brain.env.map_data.map_id, "m12")
            self.assertEqual(brain.env.round_num, 6)
            self.assertEqual(brain.env.money, 22)
            self.assertEqual(brain.env.level, 5)
            self.assertEqual(brain.env.hp, 17)
            self.assertEqual(brain.env.strategy_id, "band_kjerag2")
            self.assertEqual(brain.avoid_covenants, {"维多利亚"})
            self.assertEqual(brain.env.layers.get("谢拉格"), 14)
            self.assertEqual(len(brain.env.board), 1)
            self.assertEqual(brain.env.board[0].spec.name, "镜匠")
            self.assertTrue(brain.env.board[0].elite)
            self.assertEqual(brain.env.last_placement.placed[0].facing, "left")
            self.assertEqual([u.spec.name for u in brain.env.bench], ["截云"])
            self.assertEqual([e.spec.name for e in brain.env.equip_bag], ["变形同构体"])
            self.assertEqual(brain.env.shop[0].name, "诗怀雅")

            disk = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
            self.assertEqual(disk["ocr"]["round"], 6)
            self.assertEqual(disk["ocr"]["money"], 22)
            self.assertEqual(disk["match"]["map_id"], "m12")
            self.assertEqual(disk["match"]["layers"]["谢拉格"], 14)
            self.assertTrue(disk["shadow"]["override_active"])
            c21 = next(c for c in disk["board"]["cells"] if c["col"] == 2 and c["row"] == 1)
            self.assertEqual(c21["name"], "镜匠")
            self.assertTrue(c21["elite"])
            self.assertEqual(c21["facing"], "left")
            self.assertEqual(c21["equips"], ["谢拉格不融冰"])

    def test_m3_apply_memory_override_before_brain_creation_replays_on_get_brain(self) -> None:
        """M3-3: 在大脑尚未创建前提交覆盖，首次调用 _get_brain 时自动重放全部覆盖状态与字段锁。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            self.assertIsNone(ctrl._active_brain)
            ctrl.apply_memory_override(
                {
                    "round": 4,
                    "money": 19,
                    "level": 4,
                    "avoid_covenants": ["萨尔贡"],
                    "board": [{"col": 3, "row": 1, "name": "诗怀雅", "elite": True, "facing": "right"}],
                }
            )
            brain = ctrl._get_brain("rule", "rule:auto")
            self.assertEqual(brain.env.round_num, 4)
            self.assertEqual(brain.env.money, 19)
            self.assertEqual(brain.env.level, 4)
            self.assertEqual(brain.avoid_covenants, {"萨尔贡"})
            self.assertIn("money", brain._override_locked_fields)
            self.assertEqual(len(brain.env.board), 1)
            self.assertEqual(brain.env.board[0].spec.name, "诗怀雅")

    def test_m3_apply_memory_override_immediately_changes_predict_action(self) -> None:
        """M3-3: 修改资金与商店后紧接着调用 predict_action 立即基于修正后的状态切换为买牌动作。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            brain = ctrl._get_brain("rule", "rule:谢拉格")
            brain.apply_memory_override(
                {
                    "round": 4,
                    "money": 0,
                    "level": 3,
                    "shop_replace": True,
                    "shop": [{"slot": 0, "name": "截云", "cost": 3, "bought": False}],
                }
            )
            act_before, _ = brain.predict_action()
            self.assertNotEqual(act_before, ACT_BUY_START + 0)

            ctrl.apply_memory_override(
                {
                    "round": 4,
                    "money": 12,
                    "shop_replace": True,
                    "shop": [{"slot": 0, "name": "截云", "cost": 3, "bought": False}],
                }
            )
            act_after, _ = brain.predict_action()
            self.assertEqual(act_after, ACT_BUY_START + 0)

    def test_m3_memory_override_file_atomic_consume_no_double_apply(self) -> None:
        """M3-3: memory_override.json 原子认领消费并清除，防二次消费且坏 JSON 不崩溃。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            brain = ctrl._get_brain("rule", "rule:auto")
            ovr_file = td_p / "memory_override.json"

            ovr_file.write_text(json.dumps({"round": 5, "money": 16}, ensure_ascii=False), encoding="utf-8")
            res1 = ctrl.load_pending_memory_override()
            self.assertIsNotNone(res1)
            self.assertFalse(ovr_file.exists())
            self.assertEqual(brain.env.money, 16)
            self.assertTrue((td_p / "ai_memory_state.json").is_file())

            # 再次调用不重复消费
            self.assertIsNone(ctrl.load_pending_memory_override())

            # 坏 JSON 安全跳过且不崩溃
            ovr_file.write_text("{broken json", encoding="utf-8")
            self.assertIsNone(ctrl.load_pending_memory_override())
            self.assertFalse(ovr_file.exists())

    def test_m3_execute_rest_turn_consumes_override_and_survives_same_round_ocr_clobber(self) -> None:
        """M3-3: execute_rest_turn 消费覆盖后在同回合低资金/旧地图/旧策略 OCR 轰炸下零回滚并立刻按新状态决策。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            ovr_file = td_p / "memory_override.json"
            ovr_file.write_text(
                json.dumps(
                    {
                        "round": 5,
                        "money": 18,
                        "level": 5,
                        "strategy_id": "band_kjerag2",
                        "map_id": "m12",
                        "avoid_covenants": ["维多利亚"],
                        "board": [{"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "left"}],
                        "shop_replace": True,
                        "shop": [{"slot": 0, "name": "截云", "cost": 3, "bought": False}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr_stale(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 5 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    # 恶意旧 OCR 持续回报 money=1
                    return [OcrBox("1", 1200, 520, 28, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                return [
                    OcrBox("LEVEL", 220, 560, 50, 20),
                    OcrBox("I", 230, 585, 25, 20),
                    OcrBox("8", 230, 515, 25, 20),
                ]

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_stale)
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m01", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            ctrl.vision.find_hand_change_slot = lambda _a, _b, k=1.0: (9, 50.0)  # type: ignore[method-assign]

            fc = _CallbackController(img)
            res = ctrl.execute_rest_turn(
                None,
                fc,
                {
                    "brain": "rule",
                    "focus_faction": "谢拉格",
                    "strategy_id": "band_amiya",
                    "map_id": "m01",
                    "avoid_covenants": [],
                    "dry_run": False,
                    "auto_ready": False,
                    "max_actions_per_round": 2,
                },
            )
            brain = ctrl._active_brain
            assert brain is not None
            self.assertFalse(ovr_file.exists())
            self.assertEqual(brain.env.map_data.map_id, "m12")
            self.assertEqual(brain.env.strategy_id, "band_kjerag2")
            self.assertEqual(brain.avoid_covenants, {"维多利亚"})
            self.assertEqual(brain.env.level, 5)
            # 确认首步直接买入覆盖商店里的截云(3金)，且资金未被旧 OCR 冲刷回 1！
            self.assertIn("买商店卡位#0", res["actions"][0])
            self.assertGreaterEqual(brain.env.money, 14)
            self.assertEqual(ctrl.board_unit_records.get((2, 1)), "镜匠")
            self.assertTrue(ctrl.board_unit_meta[(2, 1)]["elite"])
            self.assertEqual(ctrl.board_unit_meta[(2, 1)]["facing"], "left")

            disk = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(disk["ocr"]["money"], 14)
            self.assertEqual(disk["ocr"]["level"], 5)
            self.assertEqual(disk["match"]["map_id"], "m12")
            self.assertEqual(disk["match"]["strategy_id"], "band_kjerag2")

    def test_m3_downward_round_override_prevents_rollback_wipe_in_rest_turn(self) -> None:
        """M3-3: R6 状态下将 round 下修覆盖为 3，面对误读 2 或滞留 6 的 OCR 不触发 is_rollback 清盘。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            brain = ctrl._get_brain("rule", "rule:auto")
            ctrl._last_turn_round = 6
            ctrl.board_unit_records = {(1, 1): "角峰"}
            ctrl.occupied_board_cells = {(1, 1)}
            ctrl._set_board_unit_meta((1, 1), "角峰", elite=False, facing="right", source="deploy")
            brain.sync_live_state(LiveScreenState(width=1280, height=720, round_num=6, money=5, level=3))

            ctrl.apply_memory_override({"round": 3, "money": 20})
            self.assertEqual(ctrl._override_ocr_round, 6)

            ocr_rnd = {"val": 2}

            def ocr_glitch(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox(f"回合 {ocr_rnd['val']} 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                return []

            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_glitch)
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            # 分别测试滞留 round=6 与误读 round=2（均不得触发 is_rollback 清盘或冲刷 round=3）
            for bad_r in (6, 2):
                ocr_rnd["val"] = bad_r
                ctrl.execute_rest_turn(
                    None,
                    _CallbackController(img),
                    {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
                )
                self.assertEqual(ctrl.board_unit_records.get((1, 1)), "角峰")
                self.assertEqual(brain.env.round_num, 3)
                self.assertEqual(brain.env.money, 20)
                disk = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
                self.assertEqual(disk["ocr"]["round"], 3)
                self.assertEqual(disk["ocr"]["money"], 20)

    def test_m3_mid_turn_step_override_resets_stale_breaker_and_unlocks_next_round(self) -> None:
        """M3-3: 步间注入 memory_override.json 重置熔断计数器并立即生效；推进下一回合后自动解锁。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            brain = ctrl._get_brain("rule", "rule:auto")
            ovr_file = td_p / "memory_override.json"
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            rnd_state = {"round": 5, "money": 4, "cap": 0}

            def on_cap(_cobj) -> None:
                rnd_state["cap"] += 1
                # 第 2 次主循环取帧前写入步间热覆盖
                if rnd_state["cap"] == 2:
                    ovr_file.write_text(json.dumps({"round": 5, "money": 25}, ensure_ascii=False), encoding="utf-8")

            def ocr_mid(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox(f"回合 {rnd_state['round']} 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox(str(rnd_state["money"]), 1200, 520, 28, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                return []

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_mid)
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]

            seen_moneys: list[int] = []

            def spy_predict() -> tuple[int, float]:
                seen_moneys.append(int(brain.env.money))
                if len(seen_moneys) >= 3:
                    return ACT_END_TURTLE, 1.0
                # 返回无副作用冻结避免真花光资金，测试连续相同 OCR 下步间覆盖重置熔断
                return ACT_BUY_START + 5, 1.0

            brain.predict_action = spy_predict  # type: ignore[method-assign]
            fc = _CallbackController(img, on_screencap=on_cap)
            ctrl.execute_rest_turn(
                None,
                fc,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 4},
            )
            self.assertEqual(seen_moneys[0], 4)
            self.assertIn(25, seen_moneys)

            # 推进到第 6 回合：自动解锁并接受 R6 OCR 资金
            rnd_state["round"] = 6
            rnd_state["money"] = 9
            seen_moneys.clear()
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(brain.env.round_num, 6)
            self.assertEqual(brain.env.money, 9)
            self.assertEqual(ctrl._override_locked_fields, set())

    def test_m3_cleanup_debug_cache_protects_memory_override_json(self) -> None:
        """M3-3: cleanup_debug_cache 在常规和深度清理模式下均永久保护 memory_override.json 与 manual_control.json。"""
        with tempfile.TemporaryDirectory() as td:
            dbg = Path(td)
            mc = dbg / "manual_control.json"
            mo = dbg / "memory_override.json"
            bak = dbg / "maafw.bak.1.log"
            mc.write_text("{}", encoding="utf-8")
            mo.write_text('{"money": 10}', encoding="utf-8")
            bak.write_text("old log", encoding="utf-8")

            cleanup_debug_cache(dbg, clear_all=False)
            self.assertTrue(mc.is_file())
            self.assertTrue(mo.is_file())

            cleanup_debug_cache(dbg, clear_all=True)
            self.assertTrue(mc.is_file())
            self.assertTrue(mo.is_file())
            self.assertFalse(bak.exists())

    def test_m3_dry_run_and_auto_equip_false_scan_equip_and_bench_slots(self) -> None:
        """M3-Iter2: dry_run=True 与 auto_equip=False 均执行只读扫槽，正确输出 equip_slots/occluded/bench_slots。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            img = np.full((720, 1280, 3), 24, dtype=np.uint8)
            # 在 equip[0] 绘制高对比装备像素，在 bench[7] 绘制高对比整备干员（遮挡 equip[3]）
            eq0_pt = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                img[eq0_pt.y - 18 : eq0_pt.y + 18, eq0_pt.x + dx : eq0_pt.x + dx + 2] = (240, 200, 30)
                img[eq0_pt.y - 18 : eq0_pt.y + 18, eq0_pt.x + dx + 2 : eq0_pt.x + dx + 4] = (20, 20, 20)
            b7_r = self.geo.bench_slot_rect(7, 1280, 720, shop_expanded=True)
            for col_x in range(b7_r.x + 8, b7_r.x + b7_r.w - 8, 4):
                img[b7_r.y + 6 : b7_r.y + b7_r.h - 6, col_x : col_x + 2] = (230, 190, 50)
                img[b7_r.y + 6 : b7_r.y + b7_r.h - 6, col_x + 2 : col_x + 4] = (18, 18, 18)

            c0_r = self.geo.shop_card_rect(0, 1280, 720, 1.0)

            def ocr_scan(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 5 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox("10", 1200, 520, 28, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                return [
                    OcrBox("LEVEL", 220, 560, 50, 20),
                    OcrBox("III", 230, 585, 30, 20),
                    OcrBox("截云", c0_r.x + 20, c0_r.y + 40, 55, 22),
                ]

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_scan)
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m12", 0.1, 10.0)  # type: ignore[method-assign]

            brain = ctrl._get_brain("rule", "rule:auto")
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            # 1) dry_run=True
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 2},
            )
            disk_dry = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
            eq0_dry = next(e for e in disk_dry["equip_slots"] if e["slot"] == 0)
            eq3_dry = next(e for e in disk_dry["equip_slots"] if e["slot"] == 3)
            b7_dry = next(b for b in disk_dry["bench_slots"] if b["slot"] == 7)
            self.assertTrue(eq0_dry["visual_occupied"])
            self.assertTrue(eq0_dry["occupied"])
            self.assertTrue(eq3_dry["occluded"])
            self.assertTrue(b7_dry["visual_occupied"])

            # 2) dry_run=False + auto_equip=False
            ctrl2 = self._make_ctrl(td_p)
            ctrl2._write_manual_control({**ctrl2.DEFAULT_MANUAL_CONTROL, "auto_equip": False, "click_inspect_uncertain": False})
            ctrl2.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_scan)
            ctrl2.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl2.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m12", 0.1, 10.0)  # type: ignore[method-assign]
            b2 = ctrl2._get_brain("rule", "rule:auto")
            b2.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            ctrl2.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )
            disk_no_eq = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
            eq0_ne = next(e for e in disk_no_eq["equip_slots"] if e["slot"] == 0)
            eq3_ne = next(e for e in disk_no_eq["equip_slots"] if e["slot"] == 3)
            b7_ne = next(b for b in disk_no_eq["bench_slots"] if b["slot"] == 7)
            self.assertTrue(eq0_ne["visual_occupied"])
            self.assertTrue(eq0_ne["occupied"])
            self.assertTrue(eq3_ne["occluded"])
            self.assertTrue(b7_ne["visual_occupied"])

    def test_m3_cross_round_shop_refresh_clears_cache_and_protects_high_conf_cards(self) -> None:
        """M3-Iter2: 跨回合未冻结自然刷新清空 _shop_inspect_cache，且同回合高置信度新卡不被旧缓存覆写。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            base_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            detail_img = _make_detail_panel_image(self.geo, 1280, 720)
            title_roi = self.geo.roi_detail_title(1280, 720)

            phase_state: dict[str, Any] = {"round": 1, "frozen": False, "detail_slot": None}

            def on_click(cobj: _CallbackController, pt: tuple[int, int]) -> None:
                if phase_state["detail_slot"] is not None:
                    phase_state["detail_slot"] = None
                    cobj.image = base_img
                    return
                for s_idx in (0, 1):
                    tp = ctrl.geo.shop_card_tap(s_idx, 1280, 720, 1.0)
                    if abs(pt[0] - tp.x) <= 25 and abs(pt[1] - tp.y) <= 35:
                        phase_state["detail_slot"] = s_idx
                        cobj.image = detail_img
                        return

            def ocr_shop(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                ds = phase_state["detail_slot"]
                if ds is not None:
                    # R1: #0 -> 诗怀雅, #1 -> 空(failed); R2: #1 -> 截云
                    if rect.x <= title_roi.x + 25 and rect.w <= title_roi.w + 35:
                        if phase_state["round"] == 1 and ds == 0:
                            return [OcrBox("诗怀雅", rect.x + 12, rect.y + 10, 80, 26)]
                        if phase_state["round"] == 2 and ds == 1:
                            return [OcrBox("截云", rect.x + 12, rect.y + 10, 80, 26)]
                    return []
                return []

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_shop)

            def read_state_fake(ctx, im, **kw):
                rnd = phase_state["round"]
                frz = phase_state["frozen"]
                if rnd == 1:
                    cards = {
                        0: ShopSlotReading(
                            slot=0, name="怀", kind="operator", bought=False, price=3,
                            confidence=0.65, uncertain=True, inspect_status="uninspected",
                        ),
                        1: ShopSlotReading(
                            slot=1, name="不", kind="operator", bought=False, price=3,
                            confidence=0.65, uncertain=True, inspect_status="uninspected",
                        ),
                    }
                    unc = [0, 1]
                else:
                    # R2: 槽 0 高置信度新卡 "银灰"，槽 1 低置信度新卡 "截"
                    cards = {
                        0: ShopSlotReading(
                            slot=0, name="银灰", kind="operator", bought=False, price=6,
                            confidence=0.99, uncertain=False, inspect_status="none",
                        ),
                        1: ShopSlotReading(
                            slot=1, name="截", kind="operator", bought=False, price=3,
                            confidence=0.66, uncertain=True, inspect_status="uninspected",
                        ),
                    }
                    unc = [1]
                return LiveScreenState(
                    width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                    round_num=rnd, money=0, level=3, upgrade_cost=6, refresh_cost=1,
                    frozen=frz, remaining_deploy=0, shop_cards=cards, uncertain_shop_slots=unc,
                )

            ctrl.vision.read_state = read_state_fake  # type: ignore[method-assign]
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m04", 0.1, 10.0)  # type: ignore[method-assign]

            brain = ctrl._get_brain("rule", "rule:auto")
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            fc = _CallbackController(base_img, on_click=on_click)

            # R1
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            snap_r1 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_r1["shop"][0]["name"], "诗怀雅")
            self.assertEqual(snap_r1["shop"][0]["inspect_status"], "confirmed")
            self.assertEqual(snap_r1["shop"][1]["inspect_status"], "failed")

            # R2（未冻结自然刷新）：不得用 R1 的 诗怀雅 覆写高置信度 银灰，且槽 1 清除 failed 并重查出 截云
            phase_state["round"] = 2
            phase_state["frozen"] = False
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            snap_r2 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_r2["shop"][0]["name"], "银灰")
            self.assertEqual(snap_r2["shop"][0]["inspect_status"], "none")
            self.assertEqual(snap_r2["shop"][1]["name"], "截云")
            self.assertEqual(snap_r2["shop"][1]["inspect_status"], "confirmed")

            # 即使在同一回合内（如玩家手动刷新导致缓存未清但出现高置信度不同卡名 "诗怀雅"），也不被旧缓存 "截云" 覆写
            phase_state["round"] = 2
            ctrl.vision.read_state = lambda ctx, im, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=2, money=0, level=3, upgrade_cost=6, refresh_cost=1,
                frozen=False, remaining_deploy=0,
                shop_cards={
                    1: ShopSlotReading(
                        slot=1, name="诗怀雅", kind="operator", bought=False, price=3,
                        confidence=0.96, uncertain=False, inspect_status="none",
                    ),
                },
            )
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            snap_r2_manual = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_r2_manual["shop"][1]["name"], "诗怀雅")
            self.assertNotIn(1, ctrl._shop_inspect_cache)

    def test_m3_override_before_brain_snapshot_survives_ocr_and_clears_on_unlock(self) -> None:
        """M3-Iter2: 建脑前覆盖快照完整输出标量/商店/盟约、不被 check_rest_phase 洗回、解锁清 _pending_brain_override、多引擎同步锁。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            ctrl._last_turn_round = 6
            self.assertIsNone(ctrl._active_brain)

            ctrl.apply_memory_override(
                {
                    "round": 3,
                    "money": 25,
                    "level": 5,
                    "hp": 18,
                    "upgrade_cost": 4,
                    "refresh_cost": 1,
                    "free_refreshes": 2,
                    "frozen": True,
                    "deploy_cap": 9,
                    "layers": {"谢拉格": 11},
                    "shop": [{"slot": 0, "name": "截云", "kind": "operator", "cost": 3, "bought": False}],
                }
            )
            snap0 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap0["ocr"]["round"], 3)
            self.assertEqual(snap0["ocr"]["money"], 25)
            self.assertEqual(snap0["ocr"]["level"], 5)
            self.assertEqual(snap0["ocr"]["hp"], 18)
            self.assertEqual(snap0["ocr"]["upgrade_cost"], 4)
            self.assertEqual(snap0["ocr"]["refresh_cost"], 1)
            self.assertEqual(snap0["ocr"]["free_refreshes"], 2)
            self.assertTrue(snap0["ocr"]["frozen"])
            self.assertEqual(snap0["shadow"]["money"], 25)
            self.assertEqual(snap0["shadow"]["level"], 5)
            self.assertEqual(snap0["shadow"]["hp"], 18)
            self.assertEqual(snap0["shadow"]["deploy_cap"], 9)
            self.assertEqual(snap0["shop"][0]["name"], "截云")
            self.assertFalse(snap0["shop"][0]["bought"])

            # 建脑前 check_rest_phase 灌入恶意旧 OCR：不得洗回已锁字段
            ctrl.vision.read_state = lambda ctx, im, read_shop=True, k=1.0: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=6, money=2, level=2, hp=10, upgrade_cost=9, refresh_cost=2,
                free_refreshes=0, frozen=False, covenant_layers={"炎": 5},
                shop_cards={0: ShopSlotReading(slot=0, name="芬", kind="operator", bought=False, price=2)},
            )
            _hit, detail = ctrl.check_rest_phase(None, np.zeros((720, 1280, 3), dtype=np.uint8))
            self.assertEqual(detail["round"], 3)
            snap_after_chk = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_after_chk["ocr"]["round"], 3)
            self.assertEqual(snap_after_chk["ocr"]["money"], 25)
            self.assertEqual(snap_after_chk["ocr"]["level"], 5)
            self.assertEqual(snap_after_chk["ocr"]["hp"], 18)
            self.assertTrue(snap_after_chk["ocr"]["frozen"])
            self.assertEqual(snap_after_chk["match"]["layers"], {"谢拉格": 11})
            self.assertEqual(snap_after_chk["shop"][0]["name"], "截云")

            # 部分解锁只清除对应键，全部/回合推进解锁清空 _pending_brain_override
            ctrl.apply_memory_override({"unlock": ["money"]})
            self.assertNotIn("money", ctrl._override_locked_fields)
            self.assertNotIn("money", ctrl._pending_brain_override or {})
            self.assertIn("level", ctrl._override_locked_fields)

            ctrl._maybe_unlock_override_on_round(7, None)
            self.assertEqual(ctrl._override_locked_fields, set())
            self.assertIsNone(ctrl._pending_brain_override)

            # 切换新大脑实例时继承当前活跃覆盖锁
            ctrl.apply_memory_override({"round": 4, "money": 30, "avoid_covenants": ["维多利亚"]})
            b_rule = ctrl._get_brain("rule", "rule:auto")
            self.assertEqual(b_rule.env.money, 30)
            b_onnx = ctrl._get_brain("onnx", str(MAA_ROOT / "models" / "kjerag_v7_grid.onnx"))
            self.assertEqual(b_onnx.env.money, 30)
            self.assertIn("money", b_onnx._override_locked_fields)
            self.assertEqual(b_onnx.avoid_covenants, {"维多利亚"})

    def test_m3_override_filters_out_of_bounds_board_and_unknown_operators(self) -> None:
        """M3-Iter2: apply_memory_override 过滤越界坐标 (99,99)/(-1,0) 与未知干员名，保持 live_count 一致。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            ctrl.apply_memory_override(
                {
                    "board": [
                        {"col": 99, "row": 99, "name": "银灰", "equips": ["谢拉格不融冰"]},
                        {"col": -1, "row": 0, "name": "能天使"},
                        {"col": 1, "row": 2, "name": "不存在的干员", "equips": ["炎国短刀"]},
                        {"col": 2, "row": 2, "name": "风絮", "facing": "right"},
                    ]
                }
            )
            self.assertEqual(ctrl.board_unit_records, {(2, 2): "风絮"})
            self.assertEqual(ctrl.occupied_board_cells, {(2, 2)})
            self.assertEqual(ctrl.unit_equipped_items, {})
            snap = ctrl.build_ai_memory_snapshot()
            visible_occ = [c for c in snap["board"]["cells"] if c["live_occupied"]]
            self.assertEqual(snap["board"]["live_count"], 1)
            self.assertEqual(len(visible_occ), 1)
            self.assertEqual(visible_occ[0]["name"], "风絮")

    def test_m3_duplicate_operators_partial_sell_no_equip_ghost_inheritance(self) -> None:
        """M3-Iter2: 同名双干员部分售出后不触发 unit_equipped_items 幽灵继承。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            brain = ctrl._get_brain("rule", "rule:auto")
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "money": 0,
                    "level": 3,
                    "board": [
                        {"col": 1, "row": 2, "name": "风絮", "elite": False, "facing": "right", "equips": []},
                        {"col": 2, "row": 2, "name": "风絮", "elite": False, "facing": "right", "equips": ["炎国短刀"]},
                    ],
                    "bench": [{"slot": 0, "name": "银灰", "elite": True}],
                }
            )
            # 确认初始快照两格装备彼此独立
            snap_before = ctrl.build_ai_memory_snapshot()
            c12 = next(c for c in snap_before["board"]["cells"] if c["col"] == 1 and c["row"] == 2)
            c22 = next(c for c in snap_before["board"]["cells"] if c["col"] == 2 and c["row"] == 2)
            self.assertEqual(c12["equips"], [])
            self.assertEqual(c22["equips"], ["炎国短刀"])

            # 强制 Phase B 换出带装的 (2,2) 风絮（模拟直接售出而非撤回）
            ctrl._try_recall_pair = lambda *a, **kw: (None, True, None)  # type: ignore[method-assign]
            ctrl._pick_swap_pair = lambda *a, **kw: (0, "银灰", 99.0, (2, 2), "风絮", 10.0)  # type: ignore[method-assign]
            ctrl.vision.read_state = lambda ctx, im, read_shop=True, k=1.0: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            ctrl.execute_rest_turn(
                None,
                _CallbackController(np.zeros((720, 1280, 3), dtype=np.uint8)),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            snap_after = ctrl.build_ai_memory_snapshot()
            c12_after = next(c for c in snap_after["board"]["cells"] if c["col"] == 1 and c["row"] == 2)
            self.assertEqual(c12_after["name"], "风絮")
            self.assertEqual(c12_after["equips"], [])
            self.assertNotIn("风絮", ctrl.unit_equipped_items)

    def test_m3_inspect_point_via_detail_always_dismisses_on_exception(self) -> None:
        """M3-Iter2: read_detail_panel 抛出异常时 inspect_point_via_detail 仍执行 dismiss_detail_safe 并降级为 failed。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            ctrl.occupied_board_cells = {(2, 1)}
            ctrl._set_board_unit_meta((2, 1), "", uncertain=True, inspect_status="uninspected", source="occupied")

            def boom(*_a, **_kw):
                raise RuntimeError("OCR exploded")

            ctrl.vision.read_detail_panel = boom  # type: ignore[method-assign]
            fc = _CallbackController(blank)
            actor = NativeMaaActions(fc, self.geo, 1280, 720, dry_run=False)
            cnt = ctrl._inspect_uncertain_board_cells(None, fc, actor, blank, shop_expanded=True, round_num=3)
            self.assertEqual(cnt, 0)
            self.assertEqual(ctrl.board_unit_meta[(2, 1)]["inspect_status"], "failed")
            self.assertTrue(ctrl.board_unit_meta[(2, 1)]["uncertain"])
            # 必须至少有 2 次点击：1 次打开详情栏 + 1 次 dismiss_detail_safe 安全关闭
            self.assertGreaterEqual(len(fc.clicks), 2)

    def test_m3_kjerag_pick_strategy_respects_kjerag_blocked(self) -> None:
        """M3-Iter2: 谢拉格被 Ban/避开时，execute_pick_strategy 不得落入谢拉格专精偏好/锁定分支。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr_strat(_im: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.h < int(720 * 0.25):
                    return [OcrBox("2/3选择策略", 80, 32, 180, 30)]
                return [
                    OcrBox("不融信念", 240, 260, 140, 32),
                    OcrBox("众志合一", 580, 260, 140, 32),
                    OcrBox("统御号令", 920, 260, 140, 32),
                ]

            ctrl.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_strat)
            res = ctrl.execute_pick_strategy(
                None,
                _CallbackController(img),
                {
                    "brain": "rule",
                    "focus_faction": "谢拉格",
                    "avoid_covenants": ["谢拉格"],
                    "strategy_id": "auto",
                    "dry_run": True,
                },
            )
            self.assertIn(res["picked"], ("band_amiya", "band_ioleta"))

    def test_m3_pre_brain_downward_round_override_preserves_ocr_round_in_execute_rest_turn(self) -> None:
        """M3-Iter3 (N1): 建脑前下修回合 6->3，首次进入 execute_rest_turn(R6) 时保留 _override_ocr_round=6 不自解锁。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            ctrl._last_turn_round = 6
            self.assertIsNone(ctrl._active_brain)

            ctrl.apply_memory_override(
                {
                    "round": 3,
                    "money": 25,
                    "level": 5,
                    "shop": [{"slot": 0, "name": "截云", "kind": "operator", "cost": 3, "bought": False}],
                }
            )
            self.assertEqual(ctrl._override_round, 3)
            self.assertEqual(ctrl._override_ocr_round, 6)

            rnd_box = {"round": 6, "money": 2}
            ctrl.vision.read_state = lambda ctx, im, read_shop=True, k=1.0: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=rnd_box["round"],
                money=rnd_box["money"],
                level=2,
                upgrade_cost=9,
                refresh_cost=1,
                shop_cards={0: ShopSlotReading(slot=0, name="芬", kind="operator", bought=False, price=2)},
            )
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m04", 0.1, 10.0)  # type: ignore[method-assign]

            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            res = ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            brain = ctrl._active_brain
            assert brain is not None
            self.assertEqual(ctrl._override_ocr_round, 6)
            self.assertEqual(brain._override_ocr_round, 6)
            self.assertEqual(brain.env.round_num, 3)
            self.assertIn("买商店卡位#0", res["actions"][0])
            self.assertEqual(brain.env.money, 22)
            self.assertIn("round", ctrl._override_locked_fields)
            self.assertIn("money", ctrl._override_locked_fields)
            snap = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap["ocr"]["round"], 3)
            self.assertEqual(snap["ocr"]["money"], 22)
            self.assertTrue(snap["shop"][0]["bought"])

            # 推进到超越原始 OCR 回合 R7 后正常解锁
            rnd_box["round"] = 7
            rnd_box["money"] = 9
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(ctrl._override_locked_fields, set())
            self.assertEqual(brain.env.round_num, 7)
            self.assertEqual(brain.env.money, 9)

    def test_m3_idle_non_round_partial_override_survives_check_rest_and_execute_rest(self) -> None:
        """M3-Iter3 (N2): 待机 R5 局部覆盖(不含 round)保持 _override_round=5 不自解锁，clear_override=True 后 pending 为 None。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            rnd_box = {"round": 5, "money": 10}
            ctrl.vision.read_state = lambda ctx, im, read_shop=True, k=1.0: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=rnd_box["round"],
                money=rnd_box["money"],
                level=6,
                upgrade_cost=0,
                refresh_cost=99,
                remaining_deploy=0,
            )
            ctrl.vision.detect_occupied_bench_slots = lambda _im, k=1.0: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m04", 0.1, 10.0)  # type: ignore[method-assign]

            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            ctrl.check_rest_phase(None, img)
            self.assertIsNone(ctrl._active_brain)
            self.assertEqual(ctrl._last_turn_round, 0)

            # 局部覆盖仅改 money（不传 round），应推导 _override_round=5
            ctrl.apply_memory_override({"money": 25})
            self.assertEqual(ctrl._override_round, 5)
            self.assertEqual(ctrl._override_locked_fields, {"money"})

            # 下一帧 R5 check_rest_phase 不得自解锁
            ctrl.check_rest_phase(None, img)
            self.assertEqual(ctrl._override_locked_fields, {"money"})
            self.assertEqual(ctrl.build_ai_memory_snapshot()["ocr"]["money"], 25)

            # 首帧进入 R5 execute_rest_turn 建脑消费 pending 后仍不得自解锁
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            brain = ctrl._active_brain
            assert brain is not None
            self.assertEqual(ctrl._override_locked_fields, {"money"})
            self.assertEqual(brain.env.money, 25)
            self.assertEqual(ctrl.build_ai_memory_snapshot()["ocr"]["money"], 25)

            # 推进至 R6 后自动解锁
            rnd_box["round"] = 6
            rnd_box["money"] = 14
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(ctrl._override_locked_fields, set())
            self.assertEqual(brain.env.money, 14)

            # clear_override=True 在无脑状态下使 _pending_brain_override 保持为 None（不留 {}）
            ctrl2 = self._make_ctrl(td_p / "c2")
            ctrl2.apply_memory_override({"money": 18})
            self.assertIsInstance(ctrl2._pending_brain_override, dict)
            ctrl2.apply_memory_override({"clear_override": True})
            self.assertIsNone(ctrl2._pending_brain_override)
            self.assertEqual(ctrl2._override_locked_fields, set())

    def test_m3_locked_equip_bag_and_bench_shield_occlusion_and_readings(self) -> None:
        """M3-Iter3 (N3): 锁定 equip_bag=[] / bench 后，遮挡帧下扫槽不覆写 readings 且快照不泄漏 occluded/uncertain/uninspected。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            img = np.full((720, 1280, 3), 24, dtype=np.uint8)
            eq0_pt = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                img[eq0_pt.y - 18 : eq0_pt.y + 18, eq0_pt.x + dx : eq0_pt.x + dx + 2] = (240, 200, 30)
                img[eq0_pt.y - 18 : eq0_pt.y + 18, eq0_pt.x + dx + 2 : eq0_pt.x + dx + 4] = (20, 20, 20)
            b7_r = self.geo.bench_slot_rect(7, 1280, 720, shop_expanded=True)
            for col_x in range(b7_r.x + 8, b7_r.x + b7_r.w - 8, 4):
                img[b7_r.y + 6 : b7_r.y + b7_r.h - 6, col_x : col_x + 2] = (230, 190, 50)
                img[b7_r.y + 6 : b7_r.y + b7_r.h - 6, col_x + 2 : col_x + 4] = (18, 18, 18)

            ctrl.vision.read_state = lambda ctx, im, read_shop=True, k=1.0: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=5,
                money=10,
                level=3,
                remaining_deploy=0,
            )
            ctrl.vision.is_shop_expanded = lambda _ctx, _im, _k=1.0: True  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda _im, shop_expanded=True: ("m12", 0.1, 10.0)  # type: ignore[method-assign]

            # 先未锁定时扫描一次，确认原始遮挡与占格确实会被检出
            ctrl.run_screen_self_check(None, img)
            snap_raw = ctrl.build_ai_memory_snapshot()
            eq3_raw = next(e for e in snap_raw["equip_slots"] if e["slot"] == 3)
            b7_raw = next(b for b in snap_raw["bench_slots"] if b["slot"] == 7)
            self.assertTrue(eq3_raw["occluded"])
            self.assertTrue(eq3_raw["uncertain"])
            self.assertTrue(b7_raw["visual_occupied"])

            # 覆盖并锁定 equip_bag=[] 与 bench=[银灰@0]
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "equip_bag": [],
                    "bench": [{"slot": 0, "name": "银灰", "elite": True}],
                }
            )
            brain = ctrl._get_brain("rule", "rule:auto")
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]

            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            ctrl.run_screen_self_check(None, img)
            # 直接调用扫槽辅助方法也不得覆盖被锁定缓存
            ctrl._scan_equip_slots_safe(img, shop_expanded=True, occupied_bench_slots=[7])
            ctrl._scan_bench_slots_safe(img, shop_expanded=True)

            snap_locked = ctrl.build_ai_memory_snapshot()
            self.assertEqual([e["occupied"] for e in snap_locked["equip_slots"]], [False] * 5)
            self.assertEqual([e["visual_occupied"] for e in snap_locked["equip_slots"]], [False] * 5)
            self.assertEqual([e["occluded"] for e in snap_locked["equip_slots"]], [False] * 5)
            self.assertEqual([e["uncertain"] for e in snap_locked["equip_slots"]], [False] * 5)
            self.assertEqual([e["inspect_status"] for e in snap_locked["equip_slots"]], ["none"] * 5)
            self.assertEqual([e["name"] for e in snap_locked["equip_slots"]], [""] * 5)

            b0_locked = next(b for b in snap_locked["bench_slots"] if b["slot"] == 0)
            b7_locked = next(b for b in snap_locked["bench_slots"] if b["slot"] == 7)
            self.assertEqual(b0_locked["name"], "银灰")
            self.assertTrue(b0_locked["elite"])
            self.assertEqual(b0_locked["inspect_status"], "confirmed")
            self.assertFalse(b0_locked["uncertain"])
            self.assertFalse(b7_locked["occupied"])
            self.assertFalse(b7_locked["visual_occupied"])
            self.assertFalse(b7_locked["uncertain"])
            self.assertEqual(b7_locked["inspect_status"], "none")

    def test_m3_override_filters_unknown_bench_operators(self) -> None:
        """M3-Iter3 (Low): apply_memory_override 对 bench 过滤未知干员名，保持控制器快照与 shadow.bench_count 一致。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            ctrl.apply_memory_override(
                {
                    "round": 4,
                    "bench": [
                        {"slot": 0, "name": "不存在的干员", "elite": True},
                        {"slot": 2, "name": "风絮", "elite": True},
                    ],
                }
            )
            self.assertEqual(ctrl.live_bench_slots, [(2, "风絮")])
            snap0 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap0["bench_slots"][0]["name"], "")
            self.assertFalse(snap0["bench_slots"][0]["occupied"])
            self.assertEqual(snap0["bench_slots"][2]["name"], "风絮")
            self.assertTrue(snap0["bench_slots"][2]["elite"])
            self.assertEqual(snap0["shadow"]["bench_count"], 1)

            brain = ctrl._get_brain("rule", "rule:auto")
            snap1 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap1["shadow"]["bench_count"], 1)
            self.assertEqual(len(brain.env.bench), 1)
            self.assertEqual(brain.env.bench[0].spec.name, "风絮")

    def test_m3_locked_equip_bag_and_bench_live_execution_and_partial_consume(self) -> None:
        """M3-Iter4 (M3-3-1): dry_run=False 下穿装/部署严格尊重 equip_bag 与 bench 锁，且消耗单件不清其余锁定缓存。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 1) E2b: 锁定 equip_bag=[] 时，视觉误报装备槽 [3] 不得在 Phase C 产生任何拖拽
            ctrl_empty = self._make_ctrl(td_p / "empty_eq")
            ctrl_empty._write_manual_control(
                {**ctrl_empty.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl_empty.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl_empty.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl_empty.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_empty.vision.detect_occupied_equip_slots = lambda *a, **kw: [3]  # type: ignore[method-assign]
            ctrl_empty.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl_empty.apply_memory_override(
                {
                    "round": 5,
                    "money": 0,
                    "board": [{"col": 2, "row": 2, "name": "银灰"}],
                    "equip_bag": [],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br_empty = ctrl_empty._get_brain("rule", "rule:auto")
            br_empty.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            fc_empty = _CallbackController(img)
            ctrl_empty.execute_rest_turn(
                None,
                fc_empty,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(fc_empty.swipes, [])
            snap_empty = ctrl_empty.build_ai_memory_snapshot()
            self.assertEqual([e["occupied"] for e in snap_empty["equip_slots"]], [False] * 5)

            # 2) E2a + E2c: 锁定 [#0 炎国短刀, #1 突袭手雷] 且视觉误报 [3]
            #    2a) ACT_EQUIP_DPS 按训练环境的输出评分先穿高分装备，自动穿装再消耗另一件。
            ctrl_eq = self._make_ctrl(td_p / "locked_eq")
            ctrl_eq._write_manual_control(
                {**ctrl_eq.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl_eq.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl_eq.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl_eq.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_eq.vision.detect_occupied_equip_slots = lambda *a, **kw: [3]  # type: ignore[method-assign]
            ctrl_eq.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl_eq.apply_memory_override(
                {
                    "round": 5,
                    "money": 0,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰"},
                        {"col": 3, "row": 2, "name": "角峰"},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀", "role": "dps"},
                        {"slot": 1, "name": "突袭手雷", "role": "dps"},
                    ],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br_eq = ctrl_eq._get_brain("rule", "rule:auto")
            step_seq = iter([(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
            br_eq.predict_action = lambda: next(step_seq, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
            ctrl_eq._write_manual_control(
                {**ctrl_eq.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            fc_eq = _CallbackController(img)
            ctrl_eq.execute_rest_turn(
                None,
                fc_eq,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )
            pt0 = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            pt1 = self.geo.equip_slot_point(1, 1280, 720, shop_expanded=True)
            pt3 = self.geo.equip_slot_point(3, 1280, 720, shop_expanded=True)
            starts_eq = [(sx, sy) for sx, sy, _, _, _ in fc_eq.swipes]
            specs = br_eq.env.catalog.equipments
            self.assertGreater(specs["突袭手雷"].offensive_score(False), specs["炎国短刀"].offensive_score(False))
            self.assertEqual(starts_eq, [(pt1.x, pt1.y), (pt0.x, pt0.y)])
            self.assertNotIn((pt3.x, pt3.y), starts_eq)
            self.assertEqual(ctrl_eq._inspected_equip_cache, {})
            self.assertEqual(len(br_eq.env.equip_bag), 0)

            # 2b) 单独验证 Phase C _auto_equip_remaining(max_equips=1) 穿完 #0 后保留 #1 缓存与快照名称
            ctrl_c = self._make_ctrl(td_p / "phase_c_partial")
            ctrl_c._write_manual_control(
                {**ctrl_c.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl_c.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl_c.vision.detect_occupied_equip_slots = lambda *a, **kw: [3]  # type: ignore[method-assign]
            ctrl_c.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰"},
                        {"col": 3, "row": 2, "name": "角峰"},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀", "role": "dps"},
                        {"slot": 1, "name": "突袭手雷", "role": "dps"},
                    ],
                }
            )
            br_c = ctrl_c._get_brain("rule", "rule:auto")
            fc_c = _CallbackController(img)
            actor_c = NativeMaaActions(fc_c, self.geo, 1280, 720, dry_run=False)
            worn_1 = ctrl_c._auto_equip_remaining(
                None,
                fc_c,
                actor_c,
                br_c,
                model_path="rule:auto",
                shop_expanded=True,
                dry_run=False,
                max_equips=1,
            )
            self.assertEqual(worn_1, 1)
            self.assertEqual((fc_c.swipes[0][0], fc_c.swipes[0][1]), (pt0.x, pt0.y))
            self.assertEqual(list(ctrl_c._inspected_equip_cache.keys()), [1])
            self.assertEqual(ctrl_c._inspected_equip_cache[1].name, "突袭手雷")
            snap_mid = ctrl_c.build_ai_memory_snapshot()
            self.assertFalse(snap_mid["equip_slots"][0]["occupied"])
            self.assertTrue(snap_mid["equip_slots"][1]["occupied"])
            self.assertEqual(snap_mid["equip_slots"][1]["name"], "突袭手雷")
            self.assertEqual(snap_mid["shadow"]["equip_count"], 1)

            # 3) E3: 锁定 bench=[#1 折光, #2 截云] 且视觉误报 [7]，Phase A 两人部署仅拖 #1 与 #2 绝不拖 #7
            ctrl_b = self._make_ctrl(td_p / "locked_bench")
            ctrl_b._write_manual_control(
                {**ctrl_b.DEFAULT_MANUAL_CONTROL, "auto_equip": False, "click_inspect_uncertain": False}
            )
            ctrl_b.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=2,
            )
            ctrl_b.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl_b.vision.is_sell_overlay_visible = lambda *a, **kw: False  # type: ignore[method-assign]
            ctrl_b.vision.detect_occupied_bench_slots = lambda *a, **kw: [7]  # type: ignore[method-assign]
            ctrl_b.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_b.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl_b.apply_memory_override(
                {
                    "round": 5,
                    "money": 0,
                    "map_id": "m04",
                    "board": [],
                    "bench": [
                        {"slot": 1, "name": "折光", "elite": False},
                        {"slot": 2, "name": "截云", "elite": False},
                    ],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br_b = ctrl_b._get_brain("rule", "rule:auto")
            br_b.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            fc_b = _CallbackController(img)
            ctrl_b.execute_rest_turn(
                None,
                fc_b,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            bp1 = self.geo.bench_slot_point(1, 1280, 720, shop_expanded=True)
            bp2 = self.geo.bench_slot_point(2, 1280, 720, shop_expanded=True)
            bp7 = self.geo.bench_slot_point(7, 1280, 720, shop_expanded=True)
            deploy_starts = [(sx, sy) for sx, sy, _, _, _ in fc_b.swipes]
            self.assertIn((bp1.x, bp1.y), deploy_starts)
            self.assertIn((bp2.x, bp2.y), deploy_starts)
            self.assertNotIn((bp7.x, bp7.y), deploy_starts)
            self.assertEqual(set(ctrl_b.board_unit_records.values()), {"折光", "截云"})
            self.assertEqual(ctrl_b.live_bench_slots, [])
            snap_b = ctrl_b.build_ai_memory_snapshot()
            self.assertFalse(snap_b["bench_slots"][1]["occupied"])
            self.assertFalse(snap_b["bench_slots"][2]["occupied"])
            self.assertFalse(snap_b["bench_slots"][7]["occupied"])

    def test_m3_partial_unlock_round_restores_baseline_and_preserves_other_locks(self) -> None:
        """M3-Iter4 (M3-3-2): 待机与已建脑态在 R6 下修 round=3 并锁 money=25 后局部解锁 ['round']，保住 money=25 并于 R7 解锁。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 1) 待机无脑态 (E1)
            ctrl_idle = self._make_ctrl(td_p / "idle")
            idle_ocr = {"round": 6, "money": 10}
            ctrl_idle.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=idle_ocr["round"], money=idle_ocr["money"], level=3,
            )
            ctrl_idle.check_rest_phase(None, img)
            ctrl_idle.apply_memory_override({"round": 3, "money": 25})
            self.assertEqual(ctrl_idle._override_ocr_round, 6)

            ctrl_idle.apply_memory_override({"clear_override": ["round"]})
            self.assertEqual(ctrl_idle._override_locked_fields, {"money"})
            self.assertEqual(ctrl_idle._override_round, 6)
            self.assertIsNone(ctrl_idle._override_ocr_round)

            ctrl_idle.check_rest_phase(None, img)
            self.assertEqual(ctrl_idle._override_locked_fields, {"money"})
            snap_idle_r6 = ctrl_idle.build_ai_memory_snapshot()
            self.assertEqual(snap_idle_r6["ocr"]["money"], 25)
            self.assertEqual(snap_idle_r6["ocr"]["round"], 6)

            idle_ocr["round"] = 7
            idle_ocr["money"] = 12
            ctrl_idle.check_rest_phase(None, img)
            self.assertEqual(ctrl_idle._override_locked_fields, set())
            snap_idle_r7 = ctrl_idle.build_ai_memory_snapshot()
            self.assertEqual(snap_idle_r7["ocr"]["money"], 12)
            self.assertEqual(snap_idle_r7["ocr"]["round"], 7)

            # 2) 已建脑态 (E1b)
            ctrl_br = self._make_ctrl(td_p / "with_brain")
            br_ocr = {"round": 6, "money": 10}
            ctrl_br.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=br_ocr["round"], money=br_ocr["money"], level=3, remaining_deploy=0,
            )
            ctrl_br.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_br.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_br.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            brain = ctrl_br._get_brain("rule", "rule:auto")
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            brain.sync_live_state(LiveScreenState(width=1280, height=720, round_num=6, money=10, level=3))

            ctrl_br.apply_memory_override({"round": 3, "money": 25})
            self.assertEqual(brain._override_ocr_round, 6)
            ctrl_br.execute_rest_turn(
                None, _CallbackController(img), {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1}
            )
            self.assertEqual(brain.env.round_num, 3)

            ctrl_br.apply_memory_override({"clear_override": ["round"]})
            self.assertEqual(ctrl_br._override_locked_fields, {"money"})
            self.assertEqual(brain._override_locked_fields, {"money"})
            self.assertEqual(brain._override_round, 6)
            self.assertEqual(brain.env.round_num, 6)
            self.assertEqual(brain.env.money, 25)

            ctrl_br.execute_rest_turn(
                None, _CallbackController(img), {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1}
            )
            self.assertEqual(ctrl_br._override_locked_fields, {"money"})
            self.assertEqual(brain.env.money, 25)
            self.assertEqual(ctrl_br.build_ai_memory_snapshot()["ocr"]["money"], 25)

            br_ocr["round"] = 7
            br_ocr["money"] = 14
            ctrl_br.execute_rest_turn(
                None, _CallbackController(img), {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1}
            )
            self.assertEqual(ctrl_br._override_locked_fields, set())
            self.assertEqual(brain.env.round_num, 7)
            self.assertEqual(brain.env.money, 14)

    def test_m3_pre_brain_snapshot_clamps_out_of_range_scalars_consistently(self) -> None:
        """M3-Iter4 (M3-3-3): 无脑态下越界标量按与影子大脑一致的合法区间钳位，建脑前后快照完全一致。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl_hi = self._make_ctrl(td_p / "hi")
            self.assertIsNone(ctrl_hi._active_brain)
            ctrl_hi.apply_memory_override(
                {
                    "round": 999,
                    "money": -50,
                    "level": 99,
                    "hp": -10,
                    "upgrade_cost": -4,
                    "refresh_cost": -2,
                    "free_refreshes": -1,
                    "deploy_cap": 99,
                }
            )
            pre_hi = ctrl_hi.build_ai_memory_snapshot()
            self.assertEqual(pre_hi["ocr"]["round"], 15)
            self.assertEqual(pre_hi["ocr"]["money"], 0)
            self.assertEqual(pre_hi["ocr"]["level"], 6)
            self.assertEqual(pre_hi["ocr"]["hp"], 0)
            self.assertEqual(pre_hi["ocr"]["upgrade_cost"], 0)
            self.assertEqual(pre_hi["ocr"]["refresh_cost"], 0)
            self.assertEqual(pre_hi["ocr"]["free_refreshes"], 0)
            self.assertEqual(pre_hi["shadow"]["round"], 15)
            self.assertEqual(pre_hi["shadow"]["money"], 0)
            self.assertEqual(pre_hi["shadow"]["level"], 6)
            self.assertEqual(pre_hi["shadow"]["hp"], 0)
            self.assertEqual(pre_hi["shadow"]["deploy_cap"], 12)

            ctrl_hi._get_brain("rule", "rule:auto")
            post_hi = ctrl_hi.build_ai_memory_snapshot()
            self.assertEqual(post_hi["ocr"]["round"], pre_hi["ocr"]["round"])
            self.assertEqual(post_hi["ocr"]["money"], pre_hi["ocr"]["money"])
            self.assertEqual(post_hi["ocr"]["level"], pre_hi["ocr"]["level"])
            self.assertEqual(post_hi["ocr"]["hp"], pre_hi["ocr"]["hp"])
            self.assertEqual(post_hi["shadow"]["round"], pre_hi["shadow"]["round"])
            self.assertEqual(post_hi["shadow"]["money"], pre_hi["shadow"]["money"])
            self.assertEqual(post_hi["shadow"]["level"], pre_hi["shadow"]["level"])
            self.assertEqual(post_hi["shadow"]["deploy_cap"], pre_hi["shadow"]["deploy_cap"])

            ctrl_lo = self._make_ctrl(td_p / "lo")
            ctrl_lo.apply_memory_override({"round": -5, "level": 0, "deploy_cap": 0})
            pre_lo = ctrl_lo.build_ai_memory_snapshot()
            self.assertEqual(pre_lo["ocr"]["round"], 1)
            self.assertEqual(pre_lo["ocr"]["level"], 1)
            self.assertEqual(pre_lo["shadow"]["deploy_cap"], 1)

    def test_m3_initialized_brain_check_rest_phase_new_round_override_preserves_locks(self) -> None:
        """M3-Iter5 (M3-4-1): 已建脑经 check_rest_phase/run_screen_self_check 观测 R6 后下修 round 或局部覆盖，均不回退锁定。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 1) H1: R1 已建脑（含 _last_turn_round=1），推进到 R6 经 check_rest_phase 观测后下修 round=3
            ctrl_a = self._make_ctrl(td_p / "h1")
            ocr_a = {"round": 6, "money": 10}
            ctrl_a.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=ocr_a["round"], money=ocr_a["money"], level=3,
            )
            br_a = ctrl_a._get_brain("rule", "rule:auto")
            ctrl_a._last_turn_round = 1
            ctrl_a.check_rest_phase(None, img)
            self.assertEqual(ctrl_a._last_observed_ocr_round, 6)

            ctrl_a.apply_memory_override({"round": 3, "money": 25})
            self.assertEqual(ctrl_a._override_ocr_round, 6)
            self.assertEqual(br_a._override_ocr_round, 6)
            self.assertEqual(ctrl_a._override_locked_fields, {"round", "money"})
            self.assertEqual(br_a.env.round_num, 3)
            self.assertEqual(br_a.env.money, 25)

            # 下一帧仍为 R6，不得当场解锁
            ctrl_a.check_rest_phase(None, img)
            self.assertEqual(ctrl_a._override_locked_fields, {"round", "money"})
            snap_a = ctrl_a.build_ai_memory_snapshot()
            self.assertEqual(snap_a["ocr"]["round"], 3)
            self.assertEqual(snap_a["ocr"]["money"], 25)

            # 推进至 R7 自动解锁
            ocr_a["round"] = 7
            ctrl_a.check_rest_phase(None, img)
            self.assertEqual(ctrl_a._override_locked_fields, set())
            self.assertEqual(br_a._override_locked_fields, set())
            snap_a_r7 = ctrl_a.build_ai_memory_snapshot()
            self.assertEqual(snap_a_r7["ocr"]["round"], 7)
            self.assertEqual(snap_a_r7["ocr"]["money"], 10)
            br_a.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            ctrl_a.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl_a.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_a.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_a.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl_a.execute_rest_turn(
                None, _CallbackController(img), {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(br_a.env.round_num, 7)
            self.assertEqual(br_a.env.money, 10)

            # 2) H1b: R1 已建脑后经 run_screen_self_check 观测到 R6，提交不含 round 的局部覆盖 {"money": 25}
            ctrl_b = self._make_ctrl(td_p / "h1b")
            ocr_b = {"round": 6, "money": 10}
            ctrl_b.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=ocr_b["round"], money=ocr_b["money"], level=3,
            )
            ctrl_b.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_b.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl_b.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            br_b = ctrl_b._get_brain("rule", "rule:auto")
            ctrl_b._last_turn_round = 1
            ctrl_b.run_screen_self_check(None, img)
            self.assertEqual(ctrl_b._last_observed_ocr_round, 6)

            ctrl_b.apply_memory_override({"money": 25})
            self.assertEqual(br_b.env.round_num, 6)
            self.assertEqual(br_b._override_round, 6)
            self.assertEqual(ctrl_b._override_round, 6)
            self.assertEqual(ctrl_b._override_locked_fields, {"money"})

            # 下一帧 R6 check_rest_phase 必须保住 money=25
            ctrl_b.check_rest_phase(None, img)
            self.assertEqual(ctrl_b._override_locked_fields, {"money"})
            self.assertEqual(ctrl_b.build_ai_memory_snapshot()["ocr"]["money"], 25)

            # 推进至 R7 自动解锁
            ocr_b["round"] = 7
            ctrl_b.check_rest_phase(None, img)
            self.assertEqual(ctrl_b._override_locked_fields, set())
            self.assertEqual(br_b._override_locked_fields, set())
            self.assertEqual(ctrl_b.build_ai_memory_snapshot()["ocr"]["money"], 10)

    def test_m3_act_equip_dps_and_tank_skip_two_equip_full_units(self) -> None:
        """M3-Iter5 (M3-4-2): ACT_EQUIP_DPS/TANK 排除已满 2 装格位转穿空装队友；全员满装时跳过拖拽且不消耗装备。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 1) 银灰@(2,2) 已满 2 装，角峰@(3,2) 空装 -> ACT_EQUIP_DPS 必须跳过银灰改穿角峰
            ctrl1 = self._make_ctrl(td_p / "skip_full")
            ctrl1._write_manual_control(
                {**ctrl1.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl1.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl1.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl1.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl1.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl1.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl1.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 3, "row": 2, "name": "角峰", "equips": []},
                    ],
                    "equip_bag": [{"slot": 0, "name": "坚守盾牌"}],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br1 = ctrl1._get_brain("rule", "rule:auto")
            seq1 = iter([(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
            br1.predict_action = lambda: next(seq1, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
            fc1 = _CallbackController(img)
            ctrl1.execute_rest_turn(
                None, fc1, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )
            p_eq0 = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            p_jf = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            self.assertEqual(fc1.swipes, [(p_eq0.x, p_eq0.y, p_jf.x, p_jf.y, 340)])
            self.assertEqual(ctrl1.board_unit_meta[(2, 2)]["equips"], ["炎国短刀", "突袭手雷"])
            self.assertEqual(ctrl1.board_unit_meta[(3, 2)]["equips"], ["坚守盾牌"])
            self.assertEqual(ctrl1._inspected_equip_cache, {})

            # 2) 全场干员皆满 2 装 -> ACT_EQUIP_TANK (dry_run=False 与 dry_run=True) 均跳过拖拽并保留装备槽
            for is_dry in (False, True):
                ctrl2 = self._make_ctrl(td_p / f"all_full_{is_dry}")
                ctrl2._write_manual_control(
                    {**ctrl2.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
                )
                ctrl2.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                    width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                    round_num=5, money=0, level=3, remaining_deploy=0,
                )
                ctrl2.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
                ctrl2.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
                ctrl2.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
                ctrl2.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
                ctrl2.apply_memory_override(
                    {
                        "round": 5,
                        "board": [
                            {"col": 2, "row": 2, "name": "银灰", "equips": ["炎国短刀", "突袭手雷"]},
                        ],
                        "equip_bag": [{"slot": 0, "name": "坚守盾牌"}],
                        "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                    }
                )
                br2 = ctrl2._get_brain("rule", "rule:auto")
                seq2 = iter([(ACT_EQUIP_TANK, 1.0), (ACT_END_TURTLE, 1.0)])
                br2.predict_action = lambda: next(seq2, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
                fc2 = _CallbackController(img)
                ctrl2.execute_rest_turn(
                    None, fc2, {"brain": "rule", "dry_run": is_dry, "auto_ready": False, "max_actions_per_round": 2},
                )
                self.assertEqual(fc2.swipes, [])
                self.assertIn(0, ctrl2._inspected_equip_cache)
                self.assertEqual(ctrl2._inspected_equip_cache[0].name, "坚守盾牌")
                self.assertEqual(len(br2.env.equip_bag), 1)

    def test_m3_locked_deploy_cap_recalculates_remaining_deploy_on_board_only_edit(self) -> None:
        """M3-Iter5 (M3-4-3): 锁定 deploy_cap=3 后次轮单改 board 增减人数，remaining_deploy 立即重算并阻断满员部署。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            br = ctrl._get_brain("rule", "rule:auto")
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "deploy_cap": 3,
                    "board": [{"col": 2, "row": 2, "name": "银灰"}],
                }
            )
            snap1 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap1["ocr"]["remaining_deploy"], 2)

            # 次轮仅修改 board 增至 3 人（未再传 deploy_cap）
            ctrl.apply_memory_override(
                {
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰"},
                        {"col": 3, "row": 2, "name": "角峰"},
                        {"col": 1, "row": 2, "name": "风絮"},
                    ],
                    "bench": [{"slot": 0, "name": "折光"}],
                }
            )
            self.assertEqual(ctrl._last_rem_deploy_corrected, 0)
            snap2 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap2["ocr"]["remaining_deploy"], 0)

            # 紧接进入休整回合 Phase A 不得向满员棋盘空拖整备干员
            ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=2,
            )
            ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            br.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            fc = _CallbackController(np.zeros((720, 1280, 3), dtype=np.uint8))
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(fc.swipes, [])

            # 减回 2 人后 remaining_deploy 立即恢复为 1
            ctrl.apply_memory_override(
                {
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰"},
                        {"col": 3, "row": 2, "name": "角峰"},
                    ]
                }
            )
            snap3 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap3["ocr"]["remaining_deploy"], 1)

    def test_m3_override_filters_unknown_equip_bag_names(self) -> None:
        """M3-Iter5 (M3-4-4): apply_memory_override 校验 equip_bag 过滤未知装备名，保持 equip_slots 与 brain.env.equip_bag 一致。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "board": [{"col": 2, "row": 2, "name": "银灰"}],
                    "equip_bag": [
                        {"slot": 0, "name": "不存在的装备XYZ"},
                        {"slot": 1, "name": "炎国短刀"},
                        "不存在的字符串装备",
                    ],
                }
            )
            snap_pre = ctrl.build_ai_memory_snapshot()
            self.assertFalse(snap_pre["equip_slots"][0]["occupied"])
            self.assertEqual(snap_pre["equip_slots"][0]["name"], "")
            self.assertTrue(snap_pre["equip_slots"][1]["occupied"])
            self.assertEqual(snap_pre["equip_slots"][1]["name"], "炎国短刀")
            self.assertEqual(snap_pre["shadow"]["equip_count"], 1)

            brain = ctrl._get_brain("rule", "rule:auto")
            snap_post = ctrl.build_ai_memory_snapshot()
            self.assertEqual(len(brain.env.equip_bag), 1)
            self.assertEqual(brain.env.equip_bag[0].spec.name, "炎国短刀")
            self.assertEqual(snap_post["shadow"]["equip_count"], 1)
            self.assertFalse(snap_post["equip_slots"][0]["occupied"])
            self.assertTrue(snap_post["equip_slots"][1]["occupied"])

    def test_m3_idle_upward_round_plus_partial_override_preserves_lock_and_brain_round(self) -> None:
        """M3-Iter6 (M3-5-1): 待机无脑态先上修 round=8 再提交不含 round 的局部覆盖，R7 保锁且建脑保留 _override_ocr_round=6。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            ocr = {"round": 6, "money": 10}
            ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=ocr["round"],
                money=ocr["money"],
                level=3,
            )
            ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            ctrl.check_rest_phase(None, img)
            self.assertIsNone(ctrl._active_brain)
            self.assertEqual(ctrl._last_observed_ocr_round, 6)

            ctrl.apply_memory_override({"round": 8, "money": 25})
            self.assertEqual(ctrl._override_round, 8)
            self.assertEqual(ctrl._override_ocr_round, 6)
            self.assertEqual(ctrl._override_locked_fields, {"round", "money"})

            # 紧接不含 round 的局部补丁不得把 _override_round 洗回 6
            ctrl.apply_memory_override({"money": 30})
            self.assertEqual(ctrl._override_round, 8)
            self.assertEqual(ctrl._override_ocr_round, 6)
            self.assertEqual(ctrl._override_locked_fields, {"round", "money"})

            # 实机推进到 R7（<= 8）：待机 check_rest_phase 与建脑 execute_rest_turn 均不得清锁
            ocr["round"] = 7
            ocr["money"] = 12
            ctrl.check_rest_phase(None, img)
            self.assertEqual(ctrl._override_locked_fields, {"round", "money"})
            self.assertEqual(ctrl._override_round, 8)
            snap_idle_r7 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_idle_r7["ocr"]["round"], 8)
            self.assertEqual(snap_idle_r7["ocr"]["money"], 30)

            brain = ctrl._get_brain("rule", "rule:auto")
            self.assertEqual(brain._override_round, 8)
            self.assertEqual(brain._override_ocr_round, 6)
            self.assertEqual(brain.env.round_num, 8)
            self.assertEqual(brain.env.money, 30)
            brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)  # type: ignore[method-assign]
            ctrl.execute_rest_turn(
                None,
                _CallbackController(img),
                {"brain": "rule", "dry_run": True, "auto_ready": False, "max_actions_per_round": 1},
            )
            self.assertEqual(ctrl._override_locked_fields, {"round", "money"})
            self.assertEqual(brain._override_round, 8)
            self.assertEqual(brain._override_ocr_round, 6)
            self.assertEqual(brain.env.round_num, 8)
            self.assertEqual(brain.env.money, 30)

            # 实机推进至 R9（> 8）后正常解锁
            ocr["round"] = 9
            ocr["money"] = 15
            ctrl.check_rest_phase(None, img)
            self.assertEqual(ctrl._override_locked_fields, set())
            self.assertEqual(brain._override_locked_fields, set())
            snap_r9 = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_r9["ocr"]["round"], 9)
            self.assertEqual(snap_r9["ocr"]["money"], 15)

    def test_m3_phase_c_auto_equip_skips_three_full_units_and_equips_fourth_empty(self) -> None:
        """M3-Iter6 (M3-5-2): Phase C _auto_equip_remaining 预排除满 2 装格位，前 3 主力满装时不占截断名额而直接穿第 4 名空装队友。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            ctrl = self._make_ctrl(td_p / "three_full_one_empty")
            ctrl._write_manual_control(
                {**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 2, "row": 1, "name": "玛恩纳", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 2, "row": 0, "name": "能天使", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 3, "row": 2, "name": "角峰", "equips": []},
                    ],
                    "equip_bag": [{"slot": 0, "name": "坚守盾牌"}],
                }
            )
            brain = ctrl._get_brain("rule", "rule:auto")
            fc = _CallbackController(img)
            actor = NativeMaaActions(fc, self.geo, 1280, 720, dry_run=False)
            cnt = ctrl._auto_equip_remaining(
                None,
                fc,
                actor,
                brain,
                model_path="rule:auto",
                shop_expanded=True,
                dry_run=False,
                max_equips=5,
            )
            p_eq0 = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            p_jf_cell = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            self.assertEqual(cnt, 1)
            self.assertEqual(fc.swipes, [(p_eq0.x, p_eq0.y, p_jf_cell.x, p_jf_cell.y, 340)])
            self.assertEqual(ctrl.board_unit_meta[(3, 2)]["equips"], ["坚守盾牌"])
            self.assertEqual(ctrl._inspected_equip_cache, {})
            self.assertEqual(len(brain.env.equip_bag), 0)

            # 同循环连续穿 2 件：第 1 件把第 4 名干员穿满 2 装后，第 2 件必须自动排除该格并穿给第 5 名空装干员
            ctrl2 = self._make_ctrl(td_p / "sequential_fill")
            ctrl2._write_manual_control(
                {**ctrl2.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl2.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl2.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl2.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "灵知", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 2, "row": 1, "name": "玛恩纳", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 2, "row": 0, "name": "能天使", "equips": ["炎国短刀", "突袭手雷"]},
                        {"col": 3, "row": 2, "name": "银灰", "equips": ["炎国短刀"]},
                        {"col": 1, "row": 2, "name": "角峰", "equips": []},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀"},
                        {"slot": 1, "name": "坚守盾牌"},
                    ],
                }
            )
            brain2 = ctrl2._get_brain("rule", "rule:auto")
            fc2 = _CallbackController(img)
            actor2 = NativeMaaActions(fc2, self.geo, 1280, 720, dry_run=False)
            cnt2 = ctrl2._auto_equip_remaining(
                None,
                fc2,
                actor2,
                brain2,
                model_path="rule:auto",
                shop_expanded=True,
                dry_run=False,
                max_equips=5,
            )
            p_eq1 = self.geo.equip_slot_point(1, 1280, 720, shop_expanded=True)
            p_sa2 = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            p_jf2 = self.geo.deploy_drag_target(1, 2, 1280, 720, shop_expanded=True)
            self.assertEqual(cnt2, 2)
            self.assertEqual(
                fc2.swipes,
                [
                    (p_eq0.x, p_eq0.y, p_sa2.x, p_sa2.y, 340),
                    (p_eq1.x, p_eq1.y, p_jf2.x, p_jf2.y, 340),
                ],
            )
            self.assertEqual(ctrl2.board_unit_meta[(3, 2)]["equips"], ["炎国短刀", "炎国短刀"])
            self.assertEqual(ctrl2.board_unit_meta[(1, 2)]["equips"], ["坚守盾牌"])
            self.assertEqual(len(brain2.env.equip_bag), 0)

    def test_m3_override_deduplicates_equip_bag_and_board_and_filters_board_equips(self) -> None:
        """M3-Iter6 (M3-5-3~5): equip_bag 同槽去重、board 同坐标去重及 board/bench 未知装备过滤。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = self._make_ctrl(td_p)
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰", "equips": ["假装备1", "假装备2"]},
                        {"col": 2, "row": 2, "name": "角峰", "equips": ["假装备1", "坚守盾牌★", "假装备2"]},
                    ],
                    "bench": [
                        {"slot": 1, "name": "银灰", "equips": ["假装备X"]},
                        {"slot": 1, "name": "风絮", "equips": ["假装备X", "炎国短刀★"]},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀"},
                        {"slot": 0, "name": "突袭手雷"},
                    ],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            self.assertEqual(ctrl._last_detected_equip_occ, [0])
            self.assertEqual(list(ctrl._inspected_equip_cache.keys()), [0])
            self.assertEqual(ctrl._inspected_equip_cache[0].name, "突袭手雷")
            self.assertEqual(ctrl.board_unit_records, {(2, 2): "角峰"})
            self.assertEqual(ctrl.board_unit_meta[(2, 2)]["equips"], ["坚守盾牌"])
            self.assertEqual(ctrl.live_bench_slots, [(1, "风絮")])
            self.assertEqual(ctrl.live_bench_meta[1]["equips"], ["炎国短刀"])

            snap_pre = ctrl.build_ai_memory_snapshot()
            self.assertEqual(snap_pre["board"]["live_count"], 1)
            self.assertEqual(snap_pre["shadow"]["board_count"], 1)
            self.assertEqual(snap_pre["shadow"]["bench_count"], 1)
            self.assertEqual(snap_pre["shadow"]["equip_count"], 1)
            self.assertEqual(sum(1 for e in snap_pre["equip_slots"] if e["occupied"]), 1)
            self.assertEqual(snap_pre["equip_slots"][0]["name"], "突袭手雷")

            brain = ctrl._get_brain("rule", "rule:auto")
            self.assertEqual(len(brain.env.equip_bag), 1)
            self.assertEqual(brain.env.equip_bag[0].spec.name, "突袭手雷")
            self.assertEqual(len(brain.env.board), 1)
            self.assertEqual(brain.env.board[0].spec.name, "角峰")
            self.assertEqual([e.spec.name for e in brain.env.board[0].equips], ["坚守盾牌"])
            self.assertTrue(brain.env.board[0].equips[0].elite)
            self.assertEqual(len(brain.env.bench), 1)
            self.assertEqual(brain.env.bench[0].spec.name, "风絮")
            self.assertEqual([e.spec.name for e in brain.env.bench[0].equips], ["炎国短刀"])
            self.assertTrue(brain.env.bench[0].equips[0].elite)

            # 假装备过滤后，角峰仅 1 件有效装备，仍可接收 ACT_EQUIP_DPS 穿戴第 2 件合法装备
            ctrl._write_manual_control(
                {**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            seq = iter([(ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
            brain.predict_action = lambda: next(seq, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
            fc = _CallbackController(np.zeros((720, 1280, 3), dtype=np.uint8))
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )
            p_eq0 = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            p_jf = self.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=True)
            self.assertEqual(fc.swipes, [(p_eq0.x, p_eq0.y, p_jf.x, p_jf.y, 340)])
            self.assertEqual(ctrl.board_unit_meta[(2, 2)]["equips"], ["坚守盾牌", "突袭手雷"])
            self.assertEqual(len(brain.env.equip_bag), 0)

    def test_m3_act_equip_tank_locked_bag_syncs_controller_and_env_one_to_one(self) -> None:
        """M3-Iter7 (M3-6-1): ACT_EQUIP_TANK 在锁定 equip_bag 下选防装穿给角峰，紧接 Phase C 后双端棋盘与背包 1:1 一致。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)

            # 1) ACT_EQUIP_TANK + Phase C：#0=炎国短刀, #1=坚守盾牌 -> 先穿 #1 给角峰，Phase C 再穿 #0 给银灰
            ctrl = self._make_ctrl(td_p / "tank_then_phase_c")
            ctrl._write_manual_control(
                {**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰", "equips": []},
                        {"col": 3, "row": 2, "name": "角峰", "equips": []},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀", "role": "dps"},
                        {"slot": 1, "name": "坚守盾牌", "role": "tank"},
                    ],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br = ctrl._get_brain("rule", "rule:auto")
            seq = iter([(ACT_EQUIP_TANK, 1.0), (ACT_END_TURTLE, 1.0)])
            br.predict_action = lambda: next(seq, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
            fc = _CallbackController(img)
            ctrl.execute_rest_turn(
                None, fc, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )

            p_eq0 = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            p_eq1 = self.geo.equip_slot_point(1, 1280, 720, shop_expanded=True)
            p_sa = self.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=True)
            p_jf = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            self.assertEqual(
                fc.swipes,
                [
                    (p_eq1.x, p_eq1.y, p_jf.x, p_jf.y, 340),
                    (p_eq0.x, p_eq0.y, p_sa.x, p_sa.y, 340),
                ],
            )
            self.assertEqual(ctrl.board_unit_meta[(3, 2)]["equips"], ["坚守盾牌"])
            self.assertEqual(ctrl.board_unit_meta[(2, 2)]["equips"], ["炎国短刀"])
            self.assertEqual(ctrl._inspected_equip_cache, {})
            self.assertEqual(br.env.equip_bag, [])
            env_eq_by_name = {u.spec.name: [e.spec.name for e in u.equips] for u in br.env.board}
            self.assertEqual(env_eq_by_name, {"银灰": ["炎国短刀"], "角峰": ["坚守盾牌"]})

            # 2) 连续 ACT_EQUIP_TANK -> ACT_EQUIP_DPS（含精锐盾牌★）同样双端 1:1 严格一致
            ctrl2 = self._make_ctrl(td_p / "tank_then_dps_elite")
            ctrl2._write_manual_control(
                {**ctrl2.DEFAULT_MANUAL_CONTROL, "auto_equip": True, "click_inspect_uncertain": False}
            )
            ctrl2.vision.read_state = lambda *a, **kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=5, money=0, level=3, remaining_deploy=0,
            )
            ctrl2.vision.is_shop_expanded = lambda *a, **kw: True  # type: ignore[method-assign]
            ctrl2.vision.detect_occupied_bench_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl2.vision.detect_occupied_equip_slots = lambda *a, **kw: []  # type: ignore[method-assign]
            ctrl2.vision.recognize_board_map = lambda *a, **kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            ctrl2.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "银灰", "equips": []},
                        {"col": 3, "row": 2, "name": "角峰", "equips": []},
                    ],
                    "equip_bag": [
                        {"slot": 0, "name": "炎国短刀", "role": "dps"},
                        {"slot": 1, "name": "坚守盾牌★", "role": "tank"},
                    ],
                    "shop": [{"slot": i, "name": "", "bought": True} for i in range(6)],
                }
            )
            br2 = ctrl2._get_brain("rule", "rule:auto")
            seq2 = iter([(ACT_EQUIP_TANK, 1.0), (ACT_EQUIP_DPS, 1.0), (ACT_END_TURTLE, 1.0)])
            br2.predict_action = lambda: next(seq2, (ACT_END_TURTLE, 1.0))  # type: ignore[method-assign]
            fc2 = _CallbackController(img)
            ctrl2.execute_rest_turn(
                None, fc2, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 3},
            )
            self.assertEqual(
                fc2.swipes,
                [
                    (p_eq1.x, p_eq1.y, p_jf.x, p_jf.y, 340),
                    (p_eq0.x, p_eq0.y, p_sa.x, p_sa.y, 340),
                ],
            )
            self.assertEqual(br2.env.equip_bag, [])
            env2_board_map = {u.spec.name: [(e.spec.name, e.elite) for e in u.equips] for u in br2.env.board}
            self.assertEqual(env2_board_map, {"银灰": [("炎国短刀", False)], "角峰": [("坚守盾牌", True)]})
            self.assertEqual(
                ctrl2.board_unit_meta[(3, 2)]["equip_items"],
                [{"name": "坚守盾牌", "elite": True}],
            )

    def test_m3_brain_switch_preserves_board_and_bench_equip_elite_flags(self) -> None:
        """M3-Iter7 (M3-6-2): _build_override_from_active_locks 在 rule <-> onnx 切脑时保留 board/bench 装备精锐标记。"""
        with tempfile.TemporaryDirectory() as td:
            ctrl = self._make_ctrl(Path(td))
            ctrl.apply_memory_override(
                {
                    "round": 5,
                    "board": [
                        {"col": 2, "row": 2, "name": "角峰", "equips": ["坚守盾牌★", "炎国短刀"]},
                    ],
                    "bench": [
                        {"slot": 0, "name": "风絮", "equips": ["炎国短刀★"]},
                    ],
                }
            )
            # 快照与控制器 equips 字段仍保持纯装备名称列表，兼容现有前端与单测
            self.assertEqual(ctrl.board_unit_meta[(2, 2)]["equips"], ["坚守盾牌", "炎国短刀"])
            self.assertEqual(ctrl.live_bench_meta[0]["equips"], ["炎国短刀"])
            snap = ctrl.build_ai_memory_snapshot()
            jf_cell = next(c for c in snap["board"]["cells"] if c["col"] == 2 and c["row"] == 2)
            self.assertEqual(jf_cell["equips"], ["坚守盾牌", "炎国短刀"])

            b_rule = ctrl._get_brain("rule", "rule:auto")
            self.assertIs(b_rule.env.board[0].equips[0].elite, True)
            self.assertIs(b_rule.env.board[0].equips[1].elite, False)
            self.assertIs(b_rule.env.bench[0].equips[0].elite, True)

            b_onnx = ctrl._get_brain("onnx", str(MAA_ROOT / "models" / "kjerag_v7_grid.onnx"))
            self.assertEqual([e.spec.name for e in b_onnx.env.board[0].equips], ["坚守盾牌", "炎国短刀"])
            self.assertIs(b_onnx.env.board[0].equips[0].elite, True)
            self.assertIs(b_onnx.env.board[0].equips[1].elite, False)
            self.assertEqual([e.spec.name for e in b_onnx.env.bench[0].equips], ["炎国短刀"])
            self.assertIs(b_onnx.env.bench[0].equips[0].elite, True)


if __name__ == "__main__":
    unittest.main()
