"""
回归测试：多长宽比视口自动裁边、自定义 ROI 热重载、地图宽屏比例与投票、
装备动态基线防虚空误报与遮挡/跨镜头框修复、青绿盟约环与字模、
干员三合一/二合一(星极)合精锐账本、购装记账、幽灵干员清理及 Web ROI API。
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_MAA_DIR = _TESTS_DIR.parent
_WS_DIR = _MAA_DIR.parent
_RL_DIR = _WS_DIR / "stronghold_rl_ai"
for _p in (str(_MAA_DIR), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.geometry import StrongholdGeometry  # noqa: E402
from agent.main import StrongholdAgentController  # noqa: E402
from agent.onnx_brain import resolve_data_dir  # noqa: E402
from agent.roi_store import (  # noqa: E402
    ROI_NODE_DEFS,
    RoiConfigReader,
    detect_active_viewport,
    normalize_and_validate_roi_config,
)
from agent.vision import (  # noqa: E402
    DetailPanelReading,
    EquipSlotReading,
    LiveScreenState,
    OcrBox,
    ShopSlotReading,
    StrongholdVision,
)
from web_ui import StrongholdWebController, create_server  # noqa: E402


def _make_board_image_from_ref(
    data_dir: Path,
    map_id: str,
    *,
    width: int = 1280,
    height: int = 720,
    shop_expanded: bool = False,
) -> np.ndarray:
    """用官方 garrison_board_refs.json 的 90 个采样点渲染一张标准 16:9 合成棋盘图。"""
    refs_doc = json.loads((data_dir / "garrison_board_refs.json").read_text(encoding="utf-8"))
    cam = "expanded" if shop_expanded else "collapsed"
    cam_corners = refs_doc["cameras"][cam]
    src = np.array([p[0] for p in cam_corners], dtype=np.float32)
    dst = np.array([p[1] for p in cam_corners], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    ref_list = refs_doc["maps"][map_id][cam]

    img = np.full((height, width, 3), (45, 50, 58), dtype=np.uint8)
    pts: list[list[float]] = []
    for r in range(5):
        for c in range(-1, 8):
            for sx, sy in ((0.32, 0.72), (0.72, 0.32)):
                pts.append([c + sx, r + sy])
    proj = cv2.perspectiveTransform(np.array([pts], dtype=np.float32), M)[0]
    rad = max(12, int(width * 0.018))
    for (nx, ny), rgb in zip(proj, ref_list):
        cx, cy = int(round(nx * width)), int(round(ny * height))
        bgr = (int(round(rgb[2])), int(round(rgb[1])), int(round(rgb[0])))
        cv2.circle(img, (cx, cy), rad, bgr, -1)
    return img


def _paint_equip_icon(img: np.ndarray, rect) -> None:
    """在指定装备格内绘制高梯度彩色棋盘纹图标模拟真实装备。"""
    x0, y0, x1, y1 = rect.x, rect.y, rect.x + rect.w, rect.y + rect.h
    cell = img[y0:y1, x0:x1]
    ch, cw = cell.shape[:2]
    for yy in range(0, ch, 4):
        for xx in range(0, cw, 4):
            c = (240, 210, 40) if ((yy // 4 + xx // 4) % 2 == 0) else (25, 35, 220)
            cell[yy : yy + 4, xx : xx + 4] = c


def _paint_snow_tile(img: np.ndarray, rect, seed: int) -> None:
    """绘制近似真实雪原空地砖的平滑亮灰蓝渐变（ee < 75, sc < 120）。"""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = rect.x, rect.y, rect.x + rect.w, rect.y + rect.h
    ch, cw = max(1, y1 - y0), max(1, x1 - x0)
    gx = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    base_b = 145.0 + 55.0 * gx + 20.0 * gy
    base_g = 132.0 + 48.0 * gx + 18.0 * gy
    base_r = 115.0 + 42.0 * gx + 15.0 * gy
    noise = rng.normal(0.0, 4.0, size=(ch, cw, 1)).astype(np.float32)
    tile = np.stack([base_b, base_g, base_r], axis=-1) + noise
    img[y0:y1, x0:x1] = np.clip(tile, 0, 255).astype(np.uint8)


class TestRoiStoreAndGeometry(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = resolve_data_dir()

    def test_roi_store_validation_and_hot_reload(self) -> None:
        norm, err = normalize_and_validate_roi_config({"aspect_mode": "invalid_ratio"})
        self.assertIsNone(norm)
        self.assertIsNotNone(err)

        norm2, err2 = normalize_and_validate_roi_config({"aspect_mode": "custom", "viewport": [0, 0, 1]})
        self.assertIsNone(norm2)
        self.assertIsNotNone(err2)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "roi_overrides.json"
            reader = RoiConfigReader(fp)
            self.assertEqual(reader.load()["aspect_mode"], "auto")

            saved, serr = reader.save(
                {
                    "aspect_mode": "custom",
                    "viewport": [0.05, 0.0, 0.90, 1.0],
                    "rois": {"money_box": [0.80, 0.72, 0.09, 0.06]},
                }
            )
            self.assertIsNone(serr)
            self.assertIsNotNone(saved)
            self.assertTrue(fp.is_file())

            # 另一个 reader 可热读到刚写入内容
            reader2 = RoiConfigReader(fp)
            loaded = reader2.load()
            self.assertEqual(loaded["aspect_mode"], "custom")
            self.assertEqual(loaded["rois"]["money_box"], [0.8, 0.72, 0.09, 0.06])

            # 重置
            reset_cfg = reader.reset(aspect_mode="20:9")
            self.assertEqual(reset_cfg["aspect_mode"], "20:9")
            self.assertIsNone(reset_cfg["viewport"])
            self.assertEqual(reset_cfg["rois"], {})

    def test_detect_active_viewport_ratios(self) -> None:
        # 1) 标准 16:9 零改动
        img_169 = np.full((720, 1280, 3), 120, dtype=np.uint8)
        self.assertEqual(detect_active_viewport(img_169), (0, 0, 1280, 720))

        # 2) 20:9 带左右黑边 -> 自动识别内层 16:9
        img_209 = np.zeros((540, 1200, 3), dtype=np.uint8)
        img_209[:, 120:1080] = 140
        vp = detect_active_viewport(img_209)
        self.assertIsNotNone(vp)
        vx, vy, vw, vh = vp  # type: ignore[misc]
        self.assertEqual(vy, 0)
        self.assertEqual(vh, 540)
        self.assertAlmostEqual(vw, 960, delta=4)
        self.assertAlmostEqual(vx, 120, delta=4)

        # 3) 16:10 带上下黑边 -> 自动识别内层 16:9
        img_1610 = np.zeros((800, 1280, 3), dtype=np.uint8)
        img_1610[40:760, :] = 135
        vp_tb = detect_active_viewport(img_1610)
        self.assertIsNotNone(vp_tb)
        self.assertEqual(vp_tb[0], 0)  # type: ignore[index]
        self.assertEqual(vp_tb[2], 1280)  # type: ignore[index]
        self.assertAlmostEqual(vp_tb[1], 40, delta=4)  # type: ignore[index]
        self.assertAlmostEqual(vp_tb[3], 720, delta=4)  # type: ignore[index]

        # 4) 全黑帧返回 None（不污染视口缓存）
        self.assertIsNone(detect_active_viewport(np.zeros((720, 1280, 3), dtype=np.uint8)))

    def test_geometry_custom_roi_overrides_and_nodes_norm(self) -> None:
        geo = StrongholdGeometry(self.data_dir, roi_config_path=None)
        self.assertEqual(geo.resolve_viewport(1280, 720), (0, 0, 1280, 720))

        geo.set_roi_config(
            {
                "aspect_mode": "custom",
                "viewport": [0.05, 0.0, 0.90, 1.0],
                "rois": {
                    "top_banner": [0.20, 0.01, 0.50, 0.08],
                    "money_box": [0.82, 0.70, 0.08, 0.06],
                    "equip_row": [0.30, 0.62, 0.40, 0.09],
                    "hand_area": [0.15, 0.72, 0.65, 0.12],
                    "board_area": [0.22, 0.20, 0.56, 0.40],
                },
            }
        )
        tb = geo.roi_top_banner(1000, 500)
        self.assertEqual((tb.x, tb.y, tb.w, tb.h), (200, 5, 500, 40))
        mb = geo.roi_money_box(1000, 500)
        self.assertEqual((mb.x, mb.y, mb.w, mb.h), (820, 350, 80, 30))

        nodes = geo.compute_roi_nodes_norm(1280, 720)
        expected_keys = {d["key"] for d in ROI_NODE_DEFS}
        self.assertEqual(set(nodes.keys()), expected_keys)
        for k, rc in nodes.items():
            self.assertEqual(len(rc), 4, msg=k)
            self.assertGreaterEqual(rc[0], 0.0)
            self.assertGreaterEqual(rc[1], 0.0)
            self.assertLessEqual(rc[0] + rc[2], 1.0001)
            self.assertLessEqual(rc[1] + rc[3], 1.0001)

        # 切到 16:9 强制铺满整帧，忽略 viewport 覆盖
        geo.set_roi_config({"aspect_mode": "16:9", "viewport": [0.1, 0.0, 0.8, 1.0], "rois": {}})
        self.assertEqual(geo.resolve_viewport(1280, 720), (0, 0, 1280, 720))


class TestVisionFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = resolve_data_dir()
        self.geo = StrongholdGeometry(self.data_dir, roi_config_path=None)
        self.vision = StrongholdVision(self.geo, self.data_dir)

    def test_free_promotion_clearance_warning_requires_text_and_visible_space(self):
        from unittest.mock import Mock

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        state = LiveScreenState(1280, 720, round_num=13, is_rest_phase=True, shop_expanded=True,
                                hand_full=True, in_promo_pick=True,
                                shop_cards={4: ShopSlotReading(4, "蕾缪安", "operator", price=0)})
        notice = [OcrBox("在休整期结束时将被清空", 620, 490, 180, 20),
                  OcrBox("当前存在无法放置的单位", 451, 490, 166, 20)]
        self.vision._run_ocr = Mock(return_value=notice)
        self.vision.detect_occupied_bench_slots = Mock(return_value=[9, 8, 7, 6, 5, 3, 1, 0])
        check = self.vision._is_promo_overflow_notice
        self.assertTrue(check(None, img, state, 1.0))
        for text in ("", "当前存在无法放置的单位", "干员已满，无法继续调度干员",
                     "满员，当前存在无法放置的单位，在休整期结束时将被清空"):
            self.vision._run_ocr.return_value = [OcrBox(text, 450, 490, 380, 20)]
            self.assertFalse(check(None, img, state, 1.0))
        self.vision._run_ocr.return_value = notice
        for slots in (list(range(10)), [], [-1, 3]):
            self.vision.detect_occupied_bench_slots.return_value = slots
            self.assertFalse(check(None, img, state, 1.0))
        self.vision._run_ocr.reset_mock()
        for key in ("is_ready", "is_battle", "hand_full", "shop_expanded", "in_promo_pick", "is_rest_phase"):
            setattr(state, key, not getattr(state, key))
            self.assertFalse(check(None, img, state, 1.0))
            setattr(state, key, not getattr(state, key))
        for field, value in (("kind", "equipment"), ("price", 1), ("price", None), ("name", ""),
                             ("uncertain", True), ("bought", True)):
            card = state.shop_cards[4]
            original = getattr(card, field)
            setattr(card, field, value)
            self.assertFalse(check(None, img, state, 1.0))
            setattr(card, field, original)
        self.vision._run_ocr.assert_not_called()

    def test_recognize_board_map_widescreen_and_blank_reject(self) -> None:
        # 全黑 / 纯色必须拒识
        mid_blk, _, _ = self.vision.recognize_board_map(np.zeros((720, 1280, 3), dtype=np.uint8), shop_expanded=False)
        self.assertIsNone(mid_blk)

        # 合成 m11 雪原 16:9 图，放入 20:9 左右黑边画布（1600×720）
        inner = _make_board_image_from_ref(self.data_dir, "m11", width=1280, height=720, shop_expanded=False)
        canvas = np.zeros((720, 1600, 3), dtype=np.uint8)
        canvas[:, 160:1440] = inner
        det_mid, det_sc, det_gap = self.vision.recognize_board_map(canvas, shop_expanded=False)
        self.assertEqual(det_mid, "m11", msg=f"20:9 黑边裁切后应认出 m11，实际={det_mid}, sc={det_sc}, gap={det_gap}")

        # 强制 16:9 不裁边但画面为 20:9 带亮边时，横轴 X 补偿仍能认出 m11（不反向拉伸 Y）
        self.geo.set_roi_config({"aspect_mode": "16:9", "viewport": None, "rois": {}})
        canvas_bright = np.full((720, 1600, 3), (120, 130, 140), dtype=np.uint8)
        canvas_bright[:, 160:1440] = inner
        det_mid2, det_sc2, det_gap2 = self.vision.recognize_board_map(canvas_bright, shop_expanded=False)
        self.assertEqual(det_mid2, "m11", msg=f"宽屏 X 补偿应认出 m11，实际={det_mid2}, sc={det_sc2}, gap={det_gap2}")

    def test_scan_equip_slots_dynamic_baseline_full_row_and_occlusion(self) -> None:
        # 1) 5 格全为空雪原高纹理地砖 -> 0/5 误报
        img_empty = np.full((720, 1280, 3), (140, 130, 115), dtype=np.uint8)
        for s in range(5):
            _paint_snow_tile(img_empty, self.geo.equip_slot_rect(s, 1280, 720, shop_expanded=False), seed=100 + s)
        rd_empty = self.vision.scan_equip_slots(img_empty, shop_expanded=False, occupied_bench_slots=[])
        self.assertEqual([r.slot for r in rd_empty if r.occupied], [])

        # 2) 在 #1 和 #3 放入高梯度图标装备 -> 仅检出 #3, #1
        img_two = img_empty.copy()
        _paint_equip_icon(img_two, self.geo.equip_slot_rect(1, 1280, 720, shop_expanded=False))
        _paint_equip_icon(img_two, self.geo.equip_slot_rect(3, 1280, 720, shop_expanded=False))
        occ_two = self.vision.detect_occupied_equip_slots(img_two, shop_expanded=False, occupied_bench_slots=[])
        self.assertEqual(occ_two, [3, 1])

        # 3) 5/5 满装场景：base_cap=115 封顶不自杀，5 格全部检出
        img_full = img_empty.copy()
        for s in range(5):
            _paint_equip_icon(img_full, self.geo.equip_slot_rect(s, 1280, 720, shop_expanded=True))
        occ_full = self.vision.detect_occupied_equip_slots(img_full, shop_expanded=True, occupied_bench_slots=[])
        self.assertEqual(occ_full, [4, 3, 2, 1, 0])

        # 4) 整备干员遮挡：被遮挡槽位必须 occluded=True 且 occupied=False
        rd_occ = self.vision.scan_equip_slots(img_full, shop_expanded=True, occupied_bench_slots=list(range(10)))
        occluded_slots = [r.slot for r in rd_occ if r.occluded]
        self.assertTrue(len(occluded_slots) > 0)
        for r in rd_occ:
            if r.occluded:
                self.assertFalse(r.occupied)

        # 5) 满装柔光装备（得分 ~150）在 540p/720p/1080p 下均被完整检出，不因 base_cap 自杀或高分辨率稀释漏检
        for w_res, h_res in ((960, 540), (1280, 720), (1920, 1080)):
            img_soft = np.full((h_res, w_res, 3), (95, 95, 95), dtype=np.uint8)
            for s in range(4):
                r = self.geo.equip_slot_rect(s, w_res, h_res, shop_expanded=True)
                # 绘制柔光色块（模拟拟态物质/蓝环等边缘较柔和的真实装备）
                cx, cy = r.x + r.w // 2, r.y + r.h // 2
                rad = max(5, min(r.w, r.h) // 4)
                cv2.circle(img_soft, (cx, cy), rad, (50, 210, 245), -1)
                cv2.circle(img_soft, (cx - rad // 3, cy - rad // 3), max(2, rad // 2), (245, 245, 255), -1)
                cv2.circle(img_soft, (cx, cy), rad, (30, 80, 110), max(1, rad // 4))
            occ_soft = self.vision.detect_occupied_equip_slots(img_soft, shop_expanded=True, occupied_bench_slots=[])
            self.assertEqual(occ_soft, [3, 2, 1, 0], msg=f"{w_res}x{h_res} 满装柔光装备不应漏检: {occ_soft}")

        # 6) 首领战右移态（_shifted_hand_frame=(w,h)）下，展开态装备区与棋盘坐标同步右移 +0.5 列，收起态保持不变
        self.geo._shifted_hand_frame = None
        eq0_norm = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
        bc_norm = self.geo.board_corners(1280, 720, shop_expanded=True)
        bp_norm = self.geo.board_cell_point(0, 0, 1280, 720, shop_expanded=True)
        eq_col_norm = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=False)
        bp_col_norm = self.geo.board_cell_point(0, 0, 1280, 720, shop_expanded=False)
        self.geo._shifted_hand_frame = (1280, 720)
        try:
            eq0_shift = self.geo.equip_slot_point(0, 1280, 720, shop_expanded=True)
            bc_shift = self.geo.board_corners(1280, 720, shop_expanded=True)
            bp_shift = self.geo.board_cell_point(0, 0, 1280, 720, shop_expanded=True)
            self.assertGreater(eq0_shift.x - eq0_norm.x, 25)
            self.assertLess(eq0_shift.x - eq0_norm.x, 50)
            self.assertEqual(eq0_shift.y, eq0_norm.y)
            self.assertGreater(bp_shift.x - bp_norm.x, 25)
            self.assertGreater(bc_shift[0].x - bc_norm[0].x, 25)
            # 收起态拖拽目标不受展开态右移影响
            self.assertEqual(self.geo.equip_slot_point(0, 1280, 720, shop_expanded=False), eq_col_norm)
            self.assertEqual(self.geo.board_cell_point(0, 0, 1280, 720, shop_expanded=False), bp_col_norm)
        finally:
            self.geo._shifted_hand_frame = None

    def test_covenant_bar_teal_ring_and_digit_templates(self) -> None:
        # 确认 Apache-2.0 字模已同步并可加载 30 个模板
        tmpl_path = self.data_dir / "covenant_bar_digits.json"
        self.assertTrue(tmpl_path.is_file(), "缺少 stronghold_rl_ai/data/covenant_bar_digits.json")
        tmpls = self.vision._load_covenant_digit_templates()
        self.assertEqual(len(tmpls), 30)

        # 绘制 2.8.01 实机青绿色圆环 RGB=[62, 172, 148] (BGR=[148, 172, 62])
        img = np.full((720, 1280, 3), (30, 30, 35), dtype=np.uint8)
        bar = self.geo.roi_covenant_bar(1280, 720, k=1.0)
        cx = bar.x + int(bar.w * 0.42)
        cy = bar.y + int(bar.h * 0.34)
        rad = max(12, int(bar.h * 0.24))
        cv2.circle(img, (cx, cy), rad, (148, 172, 62), 4)

        def fake_ocr(_crop, rect):
            # 顶栏提示检查区较大，返回空；名字框在下方返回「不屈」；数字框返回「6」
            if rect.w > bar.w * 0.5:
                return []
            if rect.y > bar.y + int(bar.h * 0.58):
                return [OcrBox(text="不屈", score=0.98, x=rect.x, y=rect.y, w=rect.w, h=rect.h)]
            return [OcrBox(text="6", score=0.95, x=rect.x, y=rect.y, w=rect.w, h=rect.h)]

        self.vision._custom_ocr_fn = fake_ocr
        layers = self.vision.read_covenant_bar(None, img, k=1.0)
        self.assertEqual(layers.get("不屈"), 6)


class TestControllerLedgerAndPruning(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.ctrl = StrongholdAgentController(
            preview_path=root / "debug" / "shot.png",
            state_path=root / "debug" / "state.json",
            control_path=root / "debug" / "ctrl.json",
            override_path=root / "debug" / "ovr.json",
            preset_path=root / "presets" / "presets.json",
        )

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_scan_equip_slots_safe_preserves_occlusion_and_cross_camera_rect(self) -> None:
        img = np.full((720, 1280, 3), (120, 120, 120), dtype=np.uint8)
        for s in range(5):
            _paint_equip_icon(img, self.ctrl.geo.equip_slot_rect(s, 1280, 720, shop_expanded=True))

        # 默认路径：传入整备占用，遮挡槽不返回 occupied
        occ = self.ctrl._scan_equip_slots_safe(img, shop_expanded=True, k=1.0, occupied_bench_slots=list(range(10)))
        occluded_slots = {r.slot for r in self.ctrl._last_equip_readings if r.occluded}
        self.assertTrue(len(occluded_slots) > 0)
        self.assertTrue(occluded_slots.isdisjoint(set(occ)))

        # monkeypatch 两参兼容路径：即使 mock 返回了被遮挡槽，也不得覆盖 rd.occluded 变成 occupied=True
        self.ctrl.vision.detect_occupied_equip_slots = lambda _im, shop_expanded=True: [4, 3, 2, 1, 0]
        occ_m = self.ctrl._scan_equip_slots_safe(img, shop_expanded=True, k=1.0, occupied_bench_slots=list(range(10)))
        for rd in self.ctrl._last_equip_readings:
            if rd.occluded:
                self.assertFalse(rd.occupied)
                self.assertNotIn(rd.slot, occ_m)

        # 跨镜头 norm_rect 校验：expanded 扫出来的矩形在 collapsed 战斗帧快照中必须重算为 collapsed 位置
        exp_rect_1 = self.ctrl.geo.equip_slot_norm_rect(1, 1280, 720, shop_expanded=True)
        col_rect_1 = self.ctrl.geo.equip_slot_norm_rect(1, 1280, 720, shop_expanded=False)
        self.assertNotEqual(exp_rect_1, col_rect_1)
        self.ctrl._last_equip_readings = [
            EquipSlotReading(slot=1, occupied=True, occluded=False, norm_rect=list(exp_rect_1))
        ]
        self.ctrl._last_equip_readings_expanded = True
        self.ctrl._last_detected_equip_occ = [1]
        self.ctrl._last_live_state = LiveScreenState(width=1280, height=720, shop_expanded=False)
        snap = self.ctrl.build_ai_memory_snapshot(phase="战斗中")
        eq1 = next(it for it in snap["equip_slots"] if it["slot"] == 1)
        self.assertEqual(eq1["norm_rect"], col_rect_1)

    def test_operator_merge_on_buy_3in1_and_2in1_astesia(self) -> None:
        # 场上 2 张幽灵鲨（带装备）买第 3 张 -> 保留 (1,1) 为精锐，清除 (2,2)，合并装备
        self.ctrl.occupied_board_cells = {(1, 1), (2, 2)}
        self.ctrl.board_unit_records = {(1, 1): "幽灵鲨", (2, 2): "幽灵鲨"}
        self.ctrl._set_board_unit_meta((1, 1), "幽灵鲨", elite=False, equips=["装备A"])
        self.ctrl._set_board_unit_meta((2, 2), "幽灵鲨", elite=False, equips=["装备B"])

        self.assertTrue(self.ctrl._reconcile_operator_merge_on_buy("幽灵鲨"))
        self.assertEqual(self.ctrl.occupied_board_cells, {(1, 1)})
        self.assertEqual(self.ctrl.board_unit_records, {(1, 1): "幽灵鲨"})
        self.assertTrue(self.ctrl.board_unit_meta[(1, 1)]["elite"])
        self.assertEqual(self.ctrl.board_unit_meta[(1, 1)]["equips"], ["装备A", "装备B"])

        # 再买 1 张普通幽灵鲨（此时场上只有精锐幽灵鲨）-> 不触发合并
        self.assertFalse(self.ctrl._reconcile_operator_merge_on_buy("幽灵鲨"))

        # 场上 1 张 + 整备 1 张 买第 3 张 -> 保留场上升级精锐，清除整备槽
        self.ctrl.occupied_board_cells = {(3, 1)}
        self.ctrl.board_unit_records = {(3, 1): "能天使"}
        self.ctrl._set_board_unit_meta((3, 1), "能天使", elite=False)
        self.ctrl.live_bench_slots = [(9, "能天使")]
        self.ctrl.live_bench_meta = {9: {"name": "能天使", "elite": False, "equips": []}}
        self.assertTrue(self.ctrl._reconcile_operator_merge_on_buy("能天使"))
        self.assertTrue(self.ctrl.board_unit_meta[(3, 1)]["elite"])
        self.assertEqual(self.ctrl.live_bench_slots, [])

        # 星极 2 合 1
        self.ctrl.occupied_board_cells = {(4, 2)}
        self.ctrl.board_unit_records = {(4, 2): "星极"}
        self.ctrl._set_board_unit_meta((4, 2), "星极", elite=False)
        self.assertTrue(self.ctrl._reconcile_operator_merge_on_buy("星极"))
        self.assertTrue(self.ctrl.board_unit_meta[(4, 2)]["elite"])

    def test_record_bought_equipment_and_2in1_merge(self) -> None:
        s1 = self.ctrl._record_bought_equipment("炎国护符", [], [4])
        self.assertEqual(s1, 4)
        self.assertEqual(self.ctrl._inspected_equip_cache[4].name, "炎国护符")
        self.assertEqual(self.ctrl._inspected_equip_cache[4].elite, 0)

        # 再买一件同名装备且视觉未新增槽位 -> 自动 2 合 1 升级精锐
        s2 = self.ctrl._record_bought_equipment("炎国护符", [4], [4])
        self.assertEqual(s2, 4)
        self.assertEqual(self.ctrl._inspected_equip_cache[4].elite, 1)

        # 买另一件不同名装备，视觉未检出新增 -> 自动落入从右往左首个空槽 #3
        s3 = self.ctrl._record_bought_equipment("破旧铁锤", [4], [4])
        self.assertEqual(s3, 3)
        self.assertEqual(self.ctrl._inspected_equip_cache[3].name, "破旧铁锤")

    def test_hidden_purchase_keeps_occlusion_separate_from_ledger(self) -> None:
        frame = np.full((720, 1280, 3), 110, dtype=np.uint8)
        self.ctrl._last_live_state = LiveScreenState(width=1280, height=720, shop_expanded=True)
        seen = self.ctrl._scan_equip_slots_safe(frame, occupied_bench_slots=[9, 8])
        self.assertNotIn(4, seen)
        self.assertEqual(self.ctrl._record_bought_equipment("坚守盾牌", seen, seen), 4)
        self.assertNotIn(4, self.ctrl._last_detected_equip_occ)
        self.assertFalse(next(r for r in self.ctrl._last_equip_readings if r.slot == 4).occupied)
        snap = self.ctrl.build_ai_memory_snapshot(phase="已购买")
        slot = next(r for r in snap["equip_slots"] if r["slot"] == 4)
        self.assertTrue(slot["occupied"] and slot["occluded"])
        self.assertFalse(slot["visual_occupied"])
        self.assertEqual(slot["name"], "坚守盾牌")

    def test_ghost_board_cell_pruning_contracts(self) -> None:
        actor = SimpleNamespace(dry_run=False, w=1280, h=720)
        clicks: list[tuple[int, int]] = []

        def fake_inspect(_ctx, _ctrl, _actor, pt, **_kw):
            clicks.append((pt.x, pt.y))
            return DetailPanelReading(name=None, kind=None, confidence=0.0)

        self.ctrl.inspect_point_via_detail = fake_inspect  # type: ignore[method-assign]
        self.ctrl.occupied_board_cells = {(2, 1)}
        self.ctrl.board_unit_records = {(2, 1): "幽灵鲨"}
        self.ctrl._set_board_unit_meta((2, 1), "幽灵鲨", uncertain=True, inspect_status="uninspected")

        # 1) R2 首次空点失败（无人口超记）-> 保留 (2,1) 为 failed（守住旧测试契约）
        self.ctrl._inspect_uncertain_board_cells(None, None, actor, None, shop_expanded=True, round_num=2)
        self.assertIn((2, 1), self.ctrl.occupied_board_cells)
        self.assertEqual(self.ctrl.board_unit_meta[(2, 1)]["inspect_status"], "failed")
        self.assertEqual(len(clicks), 1)

        # 2) R2 同回合重复调用 -> 不再点也不删
        self.ctrl._inspect_uncertain_board_cells(None, None, actor, None, shop_expanded=True, round_num=2)
        self.assertEqual(len(clicks), 1)
        self.assertIn((2, 1), self.ctrl.occupied_board_cells)

        # 3) R3 第二回合空点失败 -> 自动清除幽灵格
        self.ctrl._inspect_uncertain_board_cells(None, None, actor, None, shop_expanded=True, round_num=3)
        self.assertNotIn((2, 1), self.ctrl.occupied_board_cells)
        self.assertNotIn((2, 1), self.ctrl.board_unit_records)

        # 4) HUD 人口超记（deploy_cap=7, rem=6 -> 场上应仅 1 人，账本记 2 人）-> 首次空点即清除
        fake_brain = SimpleNamespace(env=SimpleNamespace(deploy_cap=7, board=[]))
        self.ctrl.occupied_board_cells = {(1, 1), (3, 2)}
        self.ctrl.board_unit_records = {(1, 1): "幽灵鲨", (3, 2): "幽灵鲨"}
        self.ctrl._set_board_unit_meta((1, 1), "幽灵鲨", uncertain=False, inspect_status="confirmed")
        self.ctrl._set_board_unit_meta((3, 2), "幽灵鲨", uncertain=True, inspect_status="uninspected")
        self.ctrl._inspect_uncertain_board_cells(
            None,
            None,
            actor,
            None,
            shop_expanded=True,
            round_num=4,
            brain=fake_brain,  # type: ignore[arg-type]
            remaining_deploy=6,
        )
        self.assertEqual(self.ctrl.occupied_board_cells, {(1, 1)})

    def test_map_multiframe_voting_logic(self) -> None:
        # 校验真实 _try_lock_detected_map：中等置信度需 2 票锁定，高置信度 (sc<=12, gap>=6) 首帧直锁
        set_calls: list[str] = []
        fake_brain = SimpleNamespace(set_map=lambda m: set_calls.append(m))

        locked1, v1 = self.ctrl._try_lock_detected_map("m11", 15.2, 4.7, brain=fake_brain)  # type: ignore[arg-type]
        self.assertFalse(locked1)
        self.assertEqual(v1, 1)
        self.assertIsNone(self.ctrl.match_map_id)
        self.assertEqual(set_calls, [])

        # 中间混入 1 帧不同候选不误锁
        locked_other, _ = self.ctrl._try_lock_detected_map("m02", 16.5, 4.6, brain=fake_brain)  # type: ignore[arg-type]
        self.assertFalse(locked_other)
        self.assertIsNone(self.ctrl.match_map_id)

        # 第二帧仍是 m11 -> 锁定并清空票池
        locked2, v2 = self.ctrl._try_lock_detected_map("m11", 14.8, 4.9, brain=fake_brain)  # type: ignore[arg-type]
        self.assertTrue(locked2)
        self.assertEqual(v2, 2)
        self.assertEqual(self.ctrl.match_map_id, "m11")
        self.assertEqual(self.ctrl._map_vote_counts, {})
        self.assertEqual(set_calls, ["m11"])

        # 重置后高置信度首帧直锁
        self.ctrl.match_map_id = None
        locked_hi, v_hi = self.ctrl._try_lock_detected_map("m04", 0.1, 10.0, brain=fake_brain)  # type: ignore[arg-type]
        self.assertTrue(locked_hi)
        self.assertEqual(v_hi, 1)
        self.assertEqual(self.ctrl.match_map_id, "m04")
        self.assertEqual(set_calls, ["m11", "m04"])

    def test_vacated_cell_requires_panel_and_population_room(self) -> None:
        actor = SimpleNamespace(dry_run=False, w=1280, h=720, _sleep=lambda _ms: None)
        brain = SimpleNamespace(env=SimpleNamespace(deploy_cap=8))
        for count, remaining, panel in ((8, None, True), (5, 3, True), (5, None, False)):
            with self.subTest(count=count, remaining=remaining, panel=panel):
                cells = {(i % 6, i // 6) for i in range(count)}
                self.ctrl.board_unit_records = {c: "霜叶" for c in cells}
                self.ctrl.occupied_board_cells = cells.copy()
                self.ctrl._mark_board_cell_operated((4, 3), "", op_kind="vacate", round_num=8)
                self.ctrl.inspect_point_via_detail = lambda *a, **kw: DetailPanelReading(
                    name="山", kind="operator", confidence=1.0, panel_opened=panel
                )
                st = self.ctrl._verify_operated_board_cells(
                    None, None, actor, None, shop_expanded=True, round_num=8, brain=brain,
                    remaining_deploy=remaining, allow_fallback_last_rem=False,
                )
                self.assertEqual(st["checked"], 1)
                self.assertEqual(st["restored"], 0)
                self.assertEqual(set(self.ctrl.board_unit_records), cells)
                self.assertEqual(self.ctrl.occupied_board_cells, cells)
                if panel:
                    # 实机详情确实打开但满员且无同名空旧格时，绝不撒谎标为已清空一致，必须标疑冲突待对账
                    self.assertEqual(st["matched"], 0)
                    self.assertEqual(st["uncertain"], 1)
                    self.assertEqual(self.ctrl._last_verify_issues["uncertain"][0]["reason"], "full_board_occupied_conflict")
                else:
                    self.assertEqual(st["matched"], 1)
                    self.assertEqual(st["uncertain"], 0)

    def test_full_board_vacated_cell_relocates_only_verified_empty_same_name_and_guards_duplicates(self) -> None:
        """满员 8/8 回核预期空格却实机确认有干员时：仅当实机点查同名旧格有唯一空格才迁移，绝不误合并同名或错位装备。"""
        actor = SimpleNamespace(dry_run=False, w=1280, h=720, _sleep=lambda _ms: None)
        brain = SimpleNamespace(env=SimpleNamespace(deploy_cap=8))

        # 1) 正例：还原 M06 R8 异客 (3,2)->(3,1) 满员 8/8 移位，(3,2) 实机确认为空 -> 迁移至 (3,1) 且保留装备/精锐
        base_8 = {
            (0, 3): "鸿雪", (2, 1): "承曦格雷伊", (2, 2): "华法琳", (2, 3): "霍尔海雅",
            (3, 2): "异客", (3, 3): "水灯心", (4, 3): "镜匠", (5, 2): "水灯心",
        }
        self.ctrl.board_unit_records = dict(base_8)
        self.ctrl.occupied_board_cells = set(base_8)
        self.ctrl.board_unit_meta = {
            c: {"name": nm, "elite": (c == (3, 2)), "facing": "down", "equips": (["萨尔贡浓茶"] if c == (3, 2) else [])}
            for c, nm in base_8.items()
        }
        self.ctrl._pending_board_verify.clear()
        self.ctrl._mark_board_cell_operated((3, 1), "", op_kind="vacate", round_num=8)

        def inspect_relocate(*_a, **kw):
            lbl = kw.get("label", "")
            if "(3,1)" in lbl:
                return DetailPanelReading(name="异客", kind="operator", confidence=1.0, elite=1, equips=[], panel_opened=True)
            if "(3,2)" in lbl:
                return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            raise AssertionError(f"unexpected inspect {lbl}")

        self.ctrl.inspect_point_via_detail = inspect_relocate
        st = self.ctrl._verify_operated_board_cells(
            None, None, actor, None, shop_expanded=True, round_num=8, brain=brain,
            remaining_deploy=0, allow_fallback_last_rem=False,
        )
        self.assertEqual(st["corrected"], 1)
        self.assertEqual(st["matched"], 0)
        self.assertEqual(st["uncertain"], 0)
        self.assertEqual(len(self.ctrl.board_unit_records), 8)
        self.assertNotIn((3, 2), self.ctrl.board_unit_records)
        self.assertEqual(self.ctrl.board_unit_records.get((3, 1)), "异客")
        self.assertEqual(self.ctrl.board_unit_meta[(3, 1)]["equips"], ["萨尔贡浓茶"])
        self.assertTrue(self.ctrl.board_unit_meta[(3, 1)]["elite"])

        # 2) 正例：同名双干员带不同装备，仅 (5,2) 水灯心移位至 (4,2)，(3,3) 仍在位 -> 绝不误动 (3,3) 或串装
        self.ctrl.board_unit_records = dict(base_8)
        self.ctrl.occupied_board_cells = set(base_8)
        self.ctrl.board_unit_meta = {
            c: {"name": nm, "elite": False, "facing": "right", "equips": []}
            for c, nm in base_8.items()
        }
        self.ctrl.board_unit_meta[(3, 3)]["equips"] = ["精准狙击镜"]
        self.ctrl.board_unit_meta[(5, 2)]["equips"] = ["萨尔贡浓茶"]
        self.ctrl._pending_board_verify.clear()
        self.ctrl._mark_board_cell_operated((4, 2), "", op_kind="vacate", round_num=8)

        def inspect_dup_one_empty(*_a, **kw):
            lbl = kw.get("label", "")
            if "(4,2)" in lbl:
                return DetailPanelReading(name="水灯心", kind="operator", confidence=1.0, elite=0, equips=["萨尔贡浓茶"], panel_opened=True)
            if "(3,3)" in lbl:
                return DetailPanelReading(name="水灯心", kind="operator", confidence=1.0, elite=0, equips=["精准狙击镜"], panel_opened=True)
            if "(5,2)" in lbl:
                return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            raise AssertionError(f"unexpected inspect {lbl}")

        self.ctrl.inspect_point_via_detail = inspect_dup_one_empty
        st2 = self.ctrl._verify_operated_board_cells(
            None, None, actor, None, shop_expanded=True, round_num=8, brain=brain,
            remaining_deploy=0, allow_fallback_last_rem=False,
        )
        self.assertEqual(st2["corrected"], 1)
        self.assertEqual(len(self.ctrl.board_unit_records), 8)
        self.assertNotIn((5, 2), self.ctrl.board_unit_records)
        self.assertEqual(self.ctrl.board_unit_records[(3, 3)], "水灯心")
        self.assertEqual(self.ctrl.board_unit_meta[(3, 3)]["equips"], ["精准狙击镜"])
        self.assertEqual(self.ctrl.board_unit_records[(4, 2)], "水灯心")
        self.assertEqual(self.ctrl.board_unit_meta[(4, 2)]["equips"], ["萨尔贡浓茶"])

        # 3) 反例：同名双干员均仍在位 OR 均为空（多格歧义）-> 绝不误删、绝不造第 9 人、绝不撒谎标已清空
        for both_empty in (False, True):
            with self.subTest(both_empty=both_empty):
                self.ctrl.board_unit_records = dict(base_8)
                self.ctrl.occupied_board_cells = set(base_8)
                self.ctrl._pending_board_verify.clear()
                self.ctrl._mark_board_cell_operated((4, 2), "", op_kind="vacate", round_num=8)

                def inspect_ambig(*_a, **kw):
                    lbl = kw.get("label", "")
                    if "(4,2)" in lbl:
                        return DetailPanelReading(name="水灯心", kind="operator", confidence=1.0, panel_opened=True)
                    if both_empty:
                        return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
                    return DetailPanelReading(name="水灯心", kind="operator", confidence=1.0, panel_opened=True)

                self.ctrl.inspect_point_via_detail = inspect_ambig
                st_bad = self.ctrl._verify_operated_board_cells(
                    None, None, actor, None, shop_expanded=True, round_num=8, brain=brain,
                    remaining_deploy=0, allow_fallback_last_rem=False,
                )
                self.assertEqual(st_bad["corrected"], 0)
                self.assertEqual(st_bad["restored"], 0)
                self.assertEqual(st_bad["matched"], 0)
                self.assertEqual(st_bad["uncertain"], 1)
                self.assertEqual(self.ctrl.board_unit_records, base_8)
                self.assertIn((4, 2), self.ctrl._pending_board_verify)
                self.assertEqual(self.ctrl._last_verify_issues["uncertain"][0]["reason"], "full_board_occupied_conflict")

    def test_post_turn_operated_board_cell_verify_and_sync(self) -> None:
        from agent.onnx_brain import OnnxStrongholdBrain
        from env import UnitInst

        actor = SimpleNamespace(dry_run=False, w=1280, h=720, _sleep=lambda _ms: None)
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=resolve_data_dir())
        brain.env.board.clear()
        brain.env.bench.clear()
        cat = brain.env.catalog.operators
        op_names = list(cat.keys())
        op_a, op_b, op_c = op_names[0], op_names[1], op_names[2]
        brain.env.board.append(UnitInst(spec=cat[op_a], elite=False))
        brain.env.board.append(UnitInst(spec=cat[op_b], elite=False))
        brain.env.bench.append(UnitInst(spec=cat[op_c], elite=False))

        # 场上 (0,1) 为早回合已确认且本回合未操作格 -> 绝不应被重复点击
        self.ctrl.occupied_board_cells = {(0, 1), (2, 1), (3, 1)}
        self.ctrl.board_unit_records = {(0, 1): op_a, (2, 1): op_b, (3, 1): op_a}
        self.ctrl._set_board_unit_meta((0, 1), op_a, uncertain=False, inspect_status="confirmed")
        self.ctrl._set_board_unit_meta((2, 1), op_b, uncertain=False, inspect_status="none")
        self.ctrl._set_board_unit_meta((3, 1), op_a, uncertain=False, inspect_status="none")

        # 仅登记本回合有操作记忆的 4 个格位：(2,1) 名字不符、(3,1) 实机空位(连空2次)、(1,1) 撤移失败、(4,2) 撤移成功
        self.ctrl._mark_board_cell_operated((2, 1), op_b, op_kind="deploy", round_num=3)
        self.ctrl._mark_board_cell_operated((3, 1), op_a, op_kind="deploy", round_num=3)
        self.ctrl._mark_board_cell_operated((1, 1), "", op_kind="vacate", round_num=3)
        self.ctrl._mark_board_cell_operated((4, 2), "", op_kind="vacate", round_num=3)

        clicked_labels: list[str] = []

        def fake_inspect(_ctx, _ctrl, _actor, _pt, **kw):
            lbl = str(kw.get("label") or "")
            clicked_labels.append(lbl)
            if "(2,1)" in lbl:
                return DetailPanelReading(name=op_c, kind="operator", confidence=0.96, elite=1, panel_opened=True)
            if "(3,1)" in lbl:
                return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            if "(1,1)" in lbl:
                return DetailPanelReading(name=op_a, kind="operator", confidence=0.93, elite=0, panel_opened=True)
            if "(4,2)" in lbl:
                return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            raise AssertionError(f"不应点击未操作格位: {lbl}")

        self.ctrl.inspect_point_via_detail = fake_inspect  # type: ignore[method-assign]
        st = self.ctrl._verify_operated_board_cells(
            None,
            None,
            actor,
            None,
            shop_expanded=True,
            round_num=3,
            brain=brain,
            remaining_deploy=None,
            allow_fallback_last_rem=False,
        )
        # (0,1) 未被点击；(3,1) 因 panel_opened=False 复点 1 次，共 5 次点击
        self.assertFalse(any("(0,1)" in x for x in clicked_labels))
        self.assertEqual(len(clicked_labels), 5)
        self.assertEqual(st, {"checked": 4, "matched": 1, "corrected": 1, "emptied": 1, "restored": 1, "uncertain": 0})
        self.assertEqual(self.ctrl._pending_board_verify, {})
        # (2,1) 纠偏为 op_c★；(3,1) 清空；(1,1) 恢复 op_a；(4,2) 保持清空
        self.assertEqual(self.ctrl.board_unit_records.get((2, 1)), op_c)
        self.assertTrue(self.ctrl.board_unit_meta[(2, 1)]["elite"])
        self.assertNotIn((3, 1), self.ctrl.board_unit_records)
        self.assertNotIn((3, 1), self.ctrl.occupied_board_cells)
        self.assertEqual(self.ctrl.board_unit_records.get((1, 1)), op_a)
        self.assertNotIn((4, 2), self.ctrl.occupied_board_cells)
        # 影子大脑同步：op_c 上场，op_b 退回整备，op_a 仍在场（(3,1)退整备 + (1,1)恢复上场）
        board_names = [u.spec.name for u in brain.env.board]
        bench_names = [u.spec.name for u in brain.env.bench]
        self.assertIn(op_c, board_names)
        self.assertIn(op_b, bench_names)
        self.assertIn(op_a, board_names)

        # 2) OCR 识别失误但面板确有弹出 (panel_opened=True, name=None) -> 保留占位并标疑，绝不误删
        self.ctrl.occupied_board_cells.add((5, 1))
        self.ctrl.board_unit_records[(5, 1)] = op_b
        self.ctrl._mark_board_cell_operated((5, 1), op_b, op_kind="deploy", round_num=4)
        self.ctrl.inspect_point_via_detail = (  # type: ignore[method-assign]
            lambda *_a, **_kw: DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=True)
        )
        st2 = self.ctrl._verify_operated_board_cells(
            None, None, actor, None, shop_expanded=True, round_num=4, brain=brain, allow_fallback_last_rem=False
        )
        self.assertEqual(st2["uncertain"], 1)
        self.assertIn((5, 1), self.ctrl.board_unit_records)
        self.assertEqual(self.ctrl.board_unit_meta[(5, 1)]["inspect_status"], "failed")

        # 3) 首次空点但复点命中真干员 -> 保留并确认一致
        retry_calls = {"n": 0}

        def fake_retry_hit(*_a, **_kw):
            retry_calls["n"] += 1
            if retry_calls["n"] == 1:
                return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            return DetailPanelReading(name=op_b, kind="operator", confidence=0.94, elite=0, panel_opened=True)

        self.ctrl._mark_board_cell_operated((5, 1), op_b, op_kind="swap", round_num=5)
        self.ctrl.inspect_point_via_detail = fake_retry_hit  # type: ignore[method-assign]
        st3 = self.ctrl._verify_operated_board_cells(
            None, None, actor, None, shop_expanded=True, round_num=5, brain=brain, allow_fallback_last_rem=False
        )
        self.assertEqual(retry_calls["n"], 2)
        self.assertEqual(st3["matched"], 1)
        self.assertEqual(self.ctrl.board_unit_meta[(5, 1)]["inspect_status"], "confirmed")

        # 4) 保护护栏：dry_run / 关闭点击查名 / board 锁定 均跳过点击；reset_match_state 清空待核队列
        self.ctrl._mark_board_cell_operated((2, 2), op_a, op_kind="deploy", round_num=6)
        dry_actor = SimpleNamespace(dry_run=True, w=1280, h=720)
        self.assertEqual(
            self.ctrl._verify_operated_board_cells(None, None, dry_actor, None, shop_expanded=True, round_num=6)["checked"],
            0,
        )
        self.ctrl._write_manual_control({**self.ctrl.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": False})
        self.assertEqual(
            self.ctrl._verify_operated_board_cells(None, None, actor, None, shop_expanded=True, round_num=6)["checked"],
            0,
        )
        self.ctrl._write_manual_control({**self.ctrl.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": True})
        self.ctrl._override_locked_fields.add("board")
        self.assertEqual(
            self.ctrl._verify_operated_board_cells(None, None, actor, None, shop_expanded=True, round_num=6)["checked"],
            0,
        )
        self.assertEqual(self.ctrl._pending_board_verify, {})
        self.ctrl._override_locked_fields.discard("board")

        # 5) 场上双副本三合一自动登记 merge_keep / merge_vacate，reset_match_state 自动清空
        self.ctrl.occupied_board_cells = {(1, 1), (2, 2)}
        self.ctrl.board_unit_records = {(1, 1): "幽灵鲨", (2, 2): "幽灵鲨"}
        self.ctrl.board_unit_meta.clear()
        self.ctrl._set_board_unit_meta((1, 1), "幽灵鲨", elite=False)
        self.ctrl._set_board_unit_meta((2, 2), "幽灵鲨", elite=False)
        self.assertTrue(self.ctrl._reconcile_operator_merge_on_buy("幽灵鲨"))
        self.assertEqual(self.ctrl._pending_board_verify[(1, 1)]["op_kind"], "merge_keep")
        self.assertEqual(self.ctrl._pending_board_verify[(2, 2)]["op_kind"], "merge_vacate")
        self.ctrl.reset_match_state()
        self.assertEqual(self.ctrl._pending_board_verify, {})

    def test_promo_reward_not_hijacked_and_zero_price_detected(self) -> None:
        from agent.vision import OcrBox, StrongholdVision

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        geo = self.ctrl.geo

        # 1) 复现 22-47-47 实机场景：顶栏「休息一下」+ 右上「请选择奖励」+ 底部 3 张 0 金 4 阶卡
        def fake_ocr_promo(_img, rect):
            if rect.y == 0 and rect.x >= 300:
                return [OcrBox("回合 9 休息一下", 440, 20, 240, 30)]
            if rect.x >= 1000 and rect.y <= 100:
                return [OcrBox("请选择奖励", 1090, 90, 130, 32)]
            if rect.y >= 480 and rect.x >= 1000:
                return [OcrBox("收起", 1160, 620, 60, 26)]
            if rect.y >= 480:
                return [
                    OcrBox("0", 720, 560, 24, 24),
                    OcrBox("霍尔海雅", 640, 660, 100, 24),
                    OcrBox("0", 880, 560, 24, 24),
                    OcrBox("山", 800, 660, 60, 24),
                    OcrBox("0", 1030, 560, 24, 24),
                    OcrBox("白铁", 960, 660, 80, 24),
                ]
            return []

        vis = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_promo)
        # 绝不能被 read_reward_decision_screen 误劫持为居中弹窗
        self.assertIsNone(vis.read_reward_decision_screen(None, blank))
        st = vis.read_state(None, blank, read_shop=True)
        self.assertTrue(st.is_rest_phase)
        self.assertFalse(st.is_ready)
        self.assertTrue(st.in_promo_pick)
        self.assertEqual(len(st.shop_cards), 3)
        self.assertTrue(all(c.price == 0 for c in st.shop_cards.values()))

        # 2) 「请选择奖励」退场变成「准备就绪」，但底部仍留着 3 张 0 金 4 阶卡 -> 强证据 D 仍锁 in_promo_pick=True
        def fake_ocr_zero_cards(_img, rect):
            if rect.y == 0 and rect.x >= 300:
                return [OcrBox("回合 9 休息一下", 440, 20, 240, 30)]
            if rect.x >= 1000 and rect.y <= 100:
                return [OcrBox("准备就绪", 1090, 90, 130, 32)]
            if rect.y >= 480 and rect.x >= 1000:
                return [OcrBox("收起", 1160, 620, 60, 26)]
            if rect.y >= 480:
                return [
                    OcrBox("0", 720, 560, 24, 24),
                    OcrBox("霍尔海雅", 640, 660, 100, 24),
                    OcrBox("0", 880, 560, 24, 24),
                    OcrBox("山", 800, 660, 60, 24),
                    OcrBox("0", 1030, 560, 24, 24),
                    OcrBox("白铁", 960, 660, 80, 24),
                ]
            return []

        vis2 = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_zero_cards)
        st2 = vis2.read_state(None, blank, read_shop=True)
        self.assertTrue(st2.in_promo_pick)
        self.assertEqual(len(st2.shop_cards), 3)

        # 3) 右上角「请选择奖励」存在但 OCR 漏扫卡名 -> 构造 3 个 0 金兜底可点卡位 (3, 4, 5)
        def fake_ocr_promo_empty(_img, rect):
            if rect.y == 0 and rect.x >= 300:
                return [OcrBox("回合 9 休息一下", 440, 20, 240, 30)]
            if rect.x >= 1000 and rect.y <= 100:
                return [OcrBox("请选择奖励", 1090, 90, 130, 32)]
            if rect.y >= 480 and rect.x >= 1000:
                return [OcrBox("收起", 1160, 620, 60, 26)]
            return []

        vis3 = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_promo_empty)
        st3 = vis3.read_state(None, blank, read_shop=True)
        self.assertTrue(st3.in_promo_pick)
        self.assertEqual(sorted(st3.shop_cards.keys()), [3, 4, 5])
        self.assertTrue(all(c.price == 0 and c.tap_point is not None for c in st3.shop_cards.values()))

    def test_overlay_detection_and_ready_confirm_dialog(self) -> None:
        from agent.vision import OcrBox, StrongholdVision

        geo = self.ctrl.geo
        # 1) 左侧干员详情蓝血条触发 is_sell_overlay_visible（零 OCR）
        img_hp = np.zeros((720, 1280, 3), dtype=np.uint8)
        hp_roi = geo.roi_detail_hp_bar(1280, 720)
        y_mid = hp_roi.y + hp_roi.h // 2
        img_hp[y_mid - 2 : y_mid + 3, hp_roi.x + 10 : hp_roi.x + 320] = (230, 140, 20)
        vis_no_ocr = StrongholdVision(geo, resolve_data_dir())
        self.assertTrue(vis_no_ocr.is_sell_overlay_visible(None, img_hp))
        self.assertFalse(vis_no_ocr.is_sell_overlay_visible(None, np.zeros((720, 1280, 3), dtype=np.uint8)))

        # 2) 中央「拖回中心区域取消」触发选朝向遮罩检测
        def fake_ocr_aim(_img, rect):
            if rect.y < 300:
                return [OcrBox("拖回中心区域取消", 360, 230, 180, 28)]
            return []

        vis_aim = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_aim)
        self.assertTrue(vis_aim.is_sell_overlay_visible(None, np.zeros((720, 1280, 3), dtype=np.uint8)))

        # 3) 「确认准备吗？剩余资金将在离开休整期时清空」二次确认弹窗定位右侧确认按钮
        def fake_ocr_ready_dlg(_img, _rect):
            return [
                OcrBox("确认准备吗？", 540, 360, 180, 30),
                OcrBox("剩余资金将在离开休整期时清空", 460, 400, 340, 26),
                OcrBox("取消", 420, 460, 70, 28),
                OcrBox("确认", 780, 460, 70, 28),
            ]

        vis_dlg = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_ready_dlg)
        pt_ok = vis_dlg.read_ready_confirm_dialog(None, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNotNone(pt_ok)
        self.assertEqual((pt_ok.x, pt_ok.y), (815, 474))

        # 3b) 长文案「临时整备区干员和装备将在进入战斗后自动销毁」确认弹窗（横跨 x=188..1089）
        seen_rects = []

        def fake_ocr_temp_bench_dlg(_img, rect):
            seen_rects.append(rect)
            return [
                OcrBox("确认准备就绪吗?当前仍处于临时整备区的干员和装备,将在进入战斗后自动销毁", 188, 290, 900, 34),
                OcrBox("取消", 280, 463, 80, 40),
                OcrBox("确认", 890, 463, 100, 40),
            ]

        vis_temp_dlg = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_temp_bench_dlg)
        pt_temp = vis_temp_dlg.read_ready_confirm_dialog(None, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNotNone(pt_temp)
        self.assertEqual((pt_temp.x, pt_temp.y), (940, 483))
        self.assertLessEqual(seen_rects[0].x, 180)
        self.assertGreaterEqual(seen_rects[0].x + seen_rects[0].w, 1100)

        # 3c) 无文字对勾图标兜底命中右侧确认按钮中心
        def fake_ocr_icon_only(_img, _rect):
            return [OcrBox("当前仍处于临时整备区的干员和装备将在进入战斗后自动销毁", 200, 290, 880, 34)]

        vis_icon_dlg = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_icon_only)
        pt_fb = vis_icon_dlg.read_ready_confirm_dialog(None, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNotNone(pt_fb)
        self.assertEqual((pt_fb.x, pt_fb.y), (947, 490))

        # 4) read_detail_panel 在全黑废帧上返回 panel_opened=None（防误删），在正常纹理静态画面上返回 False
        rd_black = vis_no_ocr.read_detail_panel(None, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNone(rd_black.panel_opened)
        textured = np.full((720, 1280, 3), 40, dtype=np.uint8)
        textured[100:200, 100:200] = 180
        rd_empty_board = vis_no_ocr.read_detail_panel(None, textured, before_image=textured.copy())
        self.assertIs(rd_empty_board.panel_opened, False)

        # 5) 无蓝血条且无任何详情关键词时，拦截棋盘/整备区阶数徽标（VI->W / III->山）单字干员误识
        def fake_ocr_badge_w(_img, _rect):
            return [
                OcrBox("W", 309, 381, 33, 31, 0.74),
                OcrBox("精准", 362, 113, 33, 20, 0.99),
                OcrBox("准备就绪", 1131, 102, 110, 25, 0.99),
            ]

        vis_badge_w = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_badge_w)
        rd_ghost = vis_badge_w.read_detail_panel(None, textured, before_image=textured.copy(), expected_kind="operator")
        self.assertIsNone(rd_ghost.name)
        self.assertIs(rd_ghost.panel_opened, False)

        # 有详情栏关键词（特质/攻击等）时，真实单字干员「W」仍能正常识别
        def fake_ocr_real_w(_img, _rect):
            return [
                OcrBox("W", 60, 290, 40, 32, 0.99),
                OcrBox("特质", 40, 380, 60, 24, 0.99),
                OcrBox("攻击", 40, 420, 60, 24, 0.99),
            ]

        vis_real_w = StrongholdVision(geo, resolve_data_dir(), ocr_fn=fake_ocr_real_w)
        rd_real = vis_real_w.read_detail_panel(None, textured, expected_kind="operator")
        self.assertEqual(rd_real.name, "W")
        self.assertEqual(rd_real.kind, "operator")

        # 6) 整备区底部叠加红色警示横幅（「当前存在无法放置的单位」）时，空槽不被红底白字误报为占用
        bench_img = np.full((720, 1280, 3), 55, dtype=np.uint8)
        rng_b = np.random.default_rng(77)
        for occ_slot in (2, 3, 5, 7, 8, 9):
            sr = geo.bench_slot_rect(occ_slot, 1280, 720, shop_expanded=True)
            bench_img[sr.y + 4 : sr.y + sr.h - 4, sr.x + 8 : sr.x + sr.w - 8] = rng_b.integers(
                10, 245, size=(sr.h - 8, sr.w - 16, 3), dtype=np.uint8
            )
        # 在整备区下半部（槽 3..8）叠加红底白字警示横幅，空槽 #4/#6 必须保持为空
        hand_r = geo.roi_hand_area(1280, 720, 1.0)
        y_ban = hand_r.y + int(hand_r.h * 0.56)
        x_ban_l = hand_r.x + int(hand_r.w * 0.25)
        x_ban_r = hand_r.x + int(hand_r.w * 0.88)
        bench_img[y_ban : hand_r.y + hand_r.h, x_ban_l:x_ban_r] = (35, 35, 195)
        bench_img[y_ban + 4 : hand_r.y + hand_r.h - 4 : 3, x_ban_l + 6 : x_ban_r - 6 : 4] = (240, 240, 245)
        self.assertEqual(vis_no_ocr.detect_occupied_bench_slots(bench_img, k=1.0), [9, 8, 7, 5, 3, 2])

        # 6b) 红条横幅裁切后仅剩少量干员（如仅 #8 在位）时，空槽顶部接缝/反光（得分 ~85–95）也不被误报
        sparse_img = np.full((720, 1280, 3), 60, dtype=np.uint8)
        sr8 = geo.bench_slot_rect(8, 1280, 720, shop_expanded=True)
        sparse_img[sr8.y + 4 : sr8.y + sr8.h - 4, sr8.x + 8 : sr8.x + sr8.w - 8] = rng_b.integers(
            10, 245, size=(sr8.h - 8, sr8.w - 16, 3), dtype=np.uint8
        )
        for noisy_empty in (2, 7, 9):
            srn = geo.bench_slot_rect(noisy_empty, 1280, 720, shop_expanded=True)
            # 模拟空地砖顶部接缝/金色纹饰（得分约 85–105，高于常规 ~82 门限但低于红条裁切底线 125）
            patch = sparse_img[srn.y + 4 : y_ban - 2, srn.x + 12 : srn.x + srn.w - 12]
            patch[:, ::3] = (82, 92, 100)
            patch[:, 1::3] = (55, 62, 68)
        sparse_img[y_ban : hand_r.y + hand_r.h, x_ban_l:x_ban_r] = (35, 35, 195)
        sparse_img[y_ban + 4 : hand_r.y + hand_r.h - 4 : 3, x_ban_l + 6 : x_ban_r - 6 : 4] = (240, 240, 245)
        self.assertEqual(vis_no_ocr.detect_occupied_bench_slots(sparse_img, k=1.0), [8])

        # 7) 棋盘经典遮挡：上下两格均有人（between_units=True）且同时压边（top10>=0.16, bottom>=0.15）
        # 但格心躯干平坦（core_detail<0.16, body.std<24）时判定为邻格遮挡；若格心有躯干细节则保留
        from agent.vision import BoardSampling
        bw, bh = BoardSampling.size
        flat_gray = np.full((bh, bw), 92, dtype=np.uint8)
        cell = (2, 1)
        area, core = BoardSampling.window(*cell), BoardSampling.core_window(*cell)
        # 模拟略带棋盘纹理的空地（body.std ~ 17 < 24 且 gap_std ~ 17 >= 12，不走 gap 分支）
        flat_gray[core.y : core.y + core.h, core.x : core.x + core.w : 2] = 75
        flat_gray[core.y : core.y + core.h, core.x + 1 : core.x + core.w : 2] = 109
        det_sandwiched = np.zeros((area.h, area.w), dtype=bool)
        det_sandwiched[:10, :12] = True   # 上邻格脚底/箭头压边 ~0.33
        det_sandwiched[-10:, :8] = True   # 下邻格帽檐/头饰压边 ~0.22（低于 0.25）
        det_sandwiched[12:18, 12:15] = True  # gap_det ~ 0.25 >= 0.10，而 core_detail < 0.16
        self.assertEqual(
            StrongholdVision._classic_overlap(flat_gray, cell, det_sandwiched, between_units=True),
            "core",
        )
        # 仅下方有人、上方无人时，不触发上下夹击规则
        self.assertIsNone(
            StrongholdVision._classic_overlap(flat_gray, cell, det_sandwiched, between_units=False),
        )
        # 格心有真实干员躯干纹理时绝不误杀
        det_real = det_sandwiched.copy()
        cy, cx = core.y - area.y, core.x - area.x
        det_real[cy : cy + core.h, cx : cx + core.w] = True
        self.assertIsNone(
            StrongholdVision._classic_overlap(flat_gray, cell, det_real, between_units=True),
        )

        # 7b) 高立绘干员下方侵入 + 阶数徽标压进 upper_window（crop.std~32 但底重顶空且躯干低对比）
        cell_u = (0, 1)
        area_u, core_u, upper_u = (
            BoardSampling.window(*cell_u),
            BoardSampling.core_window(*cell_u),
            BoardSampling.upper_window(*cell_u),
        )
        tall_gray = np.full((bh, bw), 95, dtype=np.uint8)
        # 躯干核心轻度对比（body.std ~ 25 < 32，高于 24 不走 gap 分支）
        tall_gray[core_u.y : core_u.y + core_u.h, core_u.x : core_u.x + core_u.w : 2] = 70
        tall_gray[core_u.y : core_u.y + core_u.h, core_u.x + 1 : core_u.x + core_u.w : 2] = 120
        # upper_window 左角模拟漂浮阶数徽标（crop.std ~ 31，高于 27 且 upper_lap < 0.32）
        tall_gray[upper_u.y : upper_u.y + upper_u.h, upper_u.x : upper_u.x + 6] = 25
        det_tall = np.zeros((area_u.h, area_u.w), dtype=bool)
        det_tall[-10:, :] = True           # bottom=1.0
        det_tall[:10, :3] = True           # top_edge~0.083 < 0.20
        det_tall[12:20, 8:28] = True       # core_det > 0.20，跳过 Rule 1
        self.assertEqual(
            StrongholdVision._classic_overlap(tall_gray, cell_u, det_tall, between_units=False),
            "upper",
        )
        # 真实干员顶部同样有高密度纹理（top_edge >= 0.50）时绝不误杀
        det_real_u = det_tall.copy()
        det_real_u[:10, :] = True
        self.assertIsNone(
            StrongholdVision._classic_overlap(tall_gray, cell_u, det_real_u, between_units=False),
        )

        # 7c) 顶排 row==0 的 upper_window 落入顶部盟约图标 HUD（高对比干扰）时，仍凭上半格空旷+底沿压边判为遮挡
        cell_top = (2, 0)
        area_t, core_t = BoardSampling.window(*cell_top), BoardSampling.core_window(*cell_top)
        margin_t = -BoardSampling.upper_window(0, 0).y
        hud_gray = np.full((bh + margin_t, bw), 95, dtype=np.uint8)
        # 在顶部 margin 区填充高对比盟约图标噪声（使 upper_window 的 std 与 lap 飙高）
        hud_gray[:margin_t, ::2] = 15
        hud_gray[:margin_t, 1::2] = 240
        hud_gray[core_t.y + margin_t : core_t.y + margin_t + core_t.h, core_t.x : core_t.x + core_t.w : 2] = 72
        hud_gray[core_t.y + margin_t : core_t.y + margin_t + core_t.h, core_t.x + 1 : core_t.x + core_t.w : 2] = 122
        det_top_empty = np.zeros((area_t.h, area_t.w), dtype=bool)
        det_top_empty[-10:, :16] = True   # 下方干员装备条/阶数徽标压底（bottom~0.44）
        det_top_empty[15:20, 8:24] = True  # 装备条延伸至格心下沿（core_detail>0.16，跳过 Rule 1）
        det_top_empty[:10, :3] = True     # 上半格几乎全空（top_edge~0.08, top15<0.18）
        self.assertEqual(
            StrongholdVision._classic_overlap(hud_gray, cell_top, det_top_empty, between_units=False),
            "upper",
        )
        # 顶排真实干员上半格同样高纹理时绝不误杀
        det_top_real = det_top_empty.copy()
        det_top_real[:15, :26] = True
        self.assertIsNone(
            StrongholdVision._classic_overlap(hud_gray, cell_top, det_top_real, between_units=False),
        )

    def test_reconcile_shadow_board_from_live_aligns_board_and_bench(self) -> None:
        from agent.onnx_brain import OnnxStrongholdBrain
        from env import UnitInst

        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=resolve_data_dir())
        brain.env.board.clear()
        brain.env.bench.clear()
        cat = brain.env.catalog.operators
        ops = list(cat.keys())[:4]
        for nm in ops:
            brain.env.board.append(UnitInst(spec=cat[nm], elite=False))

        # 实机场上仅落位 ops[0]★，其余 3 人实际仍在整备区
        changed = brain.reconcile_shadow_board_from_live(
            {(3, 3): ops[0]},
            {(3, 3): {"name": ops[0], "elite": True, "facing": "left", "equips": []}},
        )
        self.assertTrue(changed)
        self.assertEqual([u.spec.name for u in brain.env.board], [ops[0]])
        self.assertTrue(brain.env.board[0].elite)
        self.assertEqual(sorted(u.spec.name for u in brain.env.bench), sorted(ops[1:]))

        # board 锁定时禁止覆盖
        brain._override_locked_fields.add("board")
        self.assertFalse(brain.reconcile_shadow_board_from_live({(1, 1): ops[1]}, {}))
        self.assertEqual([u.spec.name for u in brain.env.board], [ops[0]])

    def test_hallucination_guards_money_price_buy_verify_and_equip_overlay(self) -> None:
        from agent.onnx_brain import OnnxStrongholdBrain
        from agent.vision import LiveScreenState, OcrBox, ShopSlotReading, StrongholdVision
        from env import ACT_BUY_START

        geo = self.ctrl.geo
        data_dir = resolve_data_dir()
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 资金读数防金币图标粘连：左侧图标误识为 "8" + 右侧真实数字 "2" -> 必须读出 2，绝不粘成 82！
        def fake_ocr_money(_img, _rect):
            return [OcrBox("8", 1140, 420, 18, 22), OcrBox("2", 1185, 420, 20, 22)]

        vis_m = StrongholdVision(geo, data_dir, ocr_fn=fake_ocr_money)
        self.assertEqual(vis_m.read_money(None, blank), 2)

        # 2) 常规商店卡左上角罗马数字 "I" 与图标 "O" 绝不被吸进价格带，单张 4 阶卡误检 0 绝不误判为免费晋级三选一！
        def fake_ocr_roman_and_single_zero(_img, rect):
            if rect.y == 0 and rect.x >= 300:
                return [OcrBox("回合 5 休息一下", 440, 20, 240, 30)]
            if rect.x >= 1000 and rect.y <= 100:
                return [OcrBox("准备就绪", 1090, 90, 130, 32)]
            if rect.y >= 480 and rect.x >= 1000:
                return [OcrBox("收起", 1160, 620, 60, 26)]
            if rect.y >= 480:
                return [
                    OcrBox("I", 640, 560, 16, 24),
                    OcrBox("0", 720, 560, 24, 24),
                    OcrBox("霍尔海雅", 640, 660, 100, 24),
                ]
            return []

        vis_p = StrongholdVision(geo, data_dir, ocr_fn=fake_ocr_roman_and_single_zero)
        st_p = vis_p.read_state(None, blank, read_shop=True)
        self.assertFalse(st_p.in_promo_pick)

        # 3) 常规商店同步严格锁死官方基准定价：2 块钱绝不能买 3 块钱干员（哪怕 OCR 错读 price=1/2）
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=data_dir)
        brain.env.strategy_id = "band_bonus"
        brain.env.layers.clear()
        t3_op = next(op for op in brain.env.catalog.operators.values() if op.tier == 3)
        st_sync = LiveScreenState(
            width=1280,
            height=720,
            is_rest_phase=True,
            shop_expanded=True,
            in_promo_pick=False,
            round_num=4,
            money=2,
            level=3,
            upgrade_cost=6,
            refresh_cost=2,
            shop_cards={0: ShopSlotReading(slot=0, name=t3_op.name, kind="operator", price=1)},
        )
        brain.sync_live_state(st_sync)
        self.assertEqual(brain.env.money, 2)
        self.assertEqual(brain.env.shop[0].price, 3)
        self.assertFalse(bool(brain.env.action_mask()[ACT_BUY_START + 0]))

        # 4) _auto_equip_remaining 在画面持续残留详情蓝血条遮罩时自动跳过，严防把场上干员误扫为装备
        img_hp = np.zeros((720, 1280, 3), dtype=np.uint8)
        hp_roi = geo.roi_detail_hp_bar(1280, 720)
        y_mid = hp_roi.y + hp_roi.h // 2
        img_hp[y_mid - 2 : y_mid + 3, hp_roi.x + 10 : hp_roi.x + 320] = (230, 140, 20)
        dismiss_calls: list[str] = []

        class _StaticOverlayCtrl:
            def post_screencap(self):
                return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: img_hp.copy()))

        fake_actor = SimpleNamespace(
            dry_run=False,
            w=1280,
            h=720,
            dismiss_detail_safe=lambda *_a, **_kw: dismiss_calls.append("safe"),
            dismiss_detail=lambda *_a, **_kw: dismiss_calls.append("top"),
            _sleep=lambda _ms: None,
        )
        self.ctrl.board_unit_records = {(2, 2): t3_op.name}
        eq_done = self.ctrl._auto_equip_remaining(
            None,
            _StaticOverlayCtrl(),
            fake_actor,
            brain,
            model_path="rule:auto",
            shop_expanded=False,
            dry_run=False,
        )
        self.assertEqual(eq_done, 0)
        self.assertEqual(dismiss_calls, ["safe", "top"])

        # 5) 控制台 append_log 自动落盘到 debug/agent_live.log
        with tempfile.TemporaryDirectory() as td_log:
            root_l = Path(td_log)
            (root_l / "ui").mkdir(parents=True, exist_ok=True)
            (root_l / "debug").mkdir(parents=True, exist_ok=True)
            (root_l / "presets").mkdir(parents=True, exist_ok=True)
            wc = StrongholdWebController(root_dir=root_l, reset_memory_on_init=False)
            wc.append_log("info", "[Step 01] R1 钱=2 测试落盘")
            log_file = root_l / "debug" / "agent_live.log"
            self.assertTrue(log_file.is_file())
            self.assertIn("[Step 01] R1 钱=2 测试落盘", log_file.read_text(encoding="utf-8"))

        # 6) execute_rest_turn 买前资金硬拦截（2金拒买3金卡）+ 买后真实画面无变化防虚空干员入影子
        with tempfile.TemporaryDirectory() as td_buy:
            from agent.main import StrongholdAgentController

            c_buy = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td_buy) / "buy.png")
            textured = np.full((720, 1280, 3), 40, dtype=np.uint8)
            textured[540:700, 220:380] = 175  # 模拟真实纹理商店卡

            class _StaticTexCtrl:
                def __init__(self, img):
                    self.img = img
                    self.clicks = []

                def post_screencap(self):
                    return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: self.img.copy()))

                def post_click(self, x, y):
                    self.clicks.append((x, y))
                    return SimpleNamespace(wait=lambda: None)

                def post_swipe(self, *a):
                    return SimpleNamespace(wait=lambda: None)

            # 6a: 2金企图买3金卡 -> 买前硬拦截，0点击、不入影子！
            st_2g = LiveScreenState(
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                in_promo_pick=False, round_num=4, money=2, level=3, upgrade_cost=6, refresh_cost=2,
                shop_cards={0: ShopSlotReading(slot=0, name=t3_op.name, kind="operator", price=3, tap_point=(300, 620), norm_rect=[0.18, 0.75, 0.11, 0.23])},
            )
            c_buy.vision.read_state = lambda *_a, **_kw: st_2g  # type: ignore[method-assign]
            c_buy.vision.is_shop_expanded = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c_buy.vision.detect_occupied_bench_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c_buy.vision.detect_occupied_equip_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c_buy.vision.recognize_board_map = lambda *_a, **_kw: ("m04", 0.1, 10.0)  # type: ignore[method-assign]
            br_guard = c_buy._get_brain("rule", "rule:auto")
            br_guard.predict_action = lambda: (ACT_BUY_START + 0, 1.0)  # type: ignore[method-assign]
            fc_2g = _StaticTexCtrl(textured)
            c_buy.execute_rest_turn(None, fc_2g, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2})
            self.assertEqual(fc_2g.clicks, [])
            self.assertEqual(len(br_guard.env.bench), 0)

            # 6b: 5金买3金卡但实机画面/整备/资金全无变化（点歪或卡顿未成交）-> 跳过记账与影子入队！
            st_5g = LiveScreenState(
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                in_promo_pick=False, round_num=4, money=5, level=3, upgrade_cost=6, refresh_cost=2,
                shop_cards={0: ShopSlotReading(slot=0, name=t3_op.name, kind="operator", price=3, tap_point=(300, 620), norm_rect=[0.18, 0.75, 0.11, 0.23])},
            )
            c_buy.vision.read_state = lambda *_a, **_kw: st_5g  # type: ignore[method-assign]
            c_buy.vision.read_money = lambda *_a, **_kw: 5  # type: ignore[method-assign]
            fc_5g = _StaticTexCtrl(textured)
            c_buy.execute_rest_turn(None, fc_5g, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1})
            self.assertGreaterEqual(len(fc_5g.clicks), 2)
            self.assertEqual(len(br_guard.env.bench), 0)
            self.assertEqual(c_buy.live_bench_slots, [])

    def test_full_bench_scan_and_banner_no_blindness(self) -> None:
        """回归 02-17-41 实机事故：10/10 满整备区不自抬门限失明 + 半透明橙底白字满手牌横幅检出 + 攻击范围斜条纹零误报。"""
        data_dir = resolve_data_dir()
        geo = StrongholdGeometry(data_dir)
        vis = StrongholdVision(geo, data_dir)

        # 1) 模拟高纹理宫殿地图 + 10/10 满整备区（最安静 3 格全为干员，旧 baseline*1.9 会飙至 230 判空）
        img_full = np.full((720, 1280, 3), 55, dtype=np.uint8)
        hand_r = geo.roi_hand_area(1280, 720, 1.0)
        slot_w = hand_r.w / 10.0
        for s_idx in range(10):
            oxs = hand_r.x + int(s_idx * slot_w) + 8
            oxe = hand_r.x + int((s_idx + 1) * slot_w) - 8
            for col_x in range(oxs, oxe, 4):
                img_full[hand_r.y + 8 : hand_r.y + hand_r.h - 8, col_x : min(oxe, col_x + 2)] = (220, 195, 50)
                img_full[hand_r.y + 8 : hand_r.y + hand_r.h - 8, min(oxe, col_x + 2) : min(oxe, col_x + 4)] = (25, 30, 35)
        self.assertEqual(vis.detect_occupied_bench_slots(img_full, k=1.0), [9, 8, 7, 6, 5, 4, 3, 2, 1, 0])

        # 2) 实机半透明橙底 + 居中白字横幅（均值 V ≈ 125 < 旧门限 140，但横向橙带占比 > 65%）-> 必须判 True
        banner = geo.roi_hand_full_banner(1280, 720, 1.0)
        img_banner = np.full((720, 1280, 3), 30, dtype=np.uint8)
        # 涂实机测得暗橙 BGR=(35, 100, 145)（HSV≈[17, 193, 145]），中间叠白字拉低平均亮度与饱和度
        img_banner[banner.y + 4 : banner.y + banner.h - 2, banner.x + 12 : banner.x + banner.w - 12] = (35, 100, 145)
        mid_y = banner.y + banner.h // 2
        img_banner[mid_y - 3 : mid_y + 3, banner.x + 60 : banner.x + banner.w - 60 : 3] = (230, 230, 230)
        self.assertTrue(vis.is_hand_full(img_banner, k=1.0))

        # 3) 攻击范围橙色斜条纹（仅约 35% 零散像素且非实心横带）-> 严禁误报满手牌
        img_stripe = np.full((720, 1280, 3), 30, dtype=np.uint8)
        for yy in range(banner.y, banner.y + banner.h):
            for xx in range(banner.x, banner.x + banner.w):
                if ((xx + yy) % 9) < 3:
                    img_stripe[yy, xx] = (35, 105, 155)
        self.assertFalse(vis.is_hand_full(img_stripe, k=1.0))

        # 4) 右上角『整备区已满，无法从调度中心购买』浮窗 OCR 识别
        vis_toast = StrongholdVision(
            geo,
            data_dir,
            ocr_fn=lambda _im, _r: [OcrBox("整备区已满，无法从调度中心购买", 860, 110, 240, 42)],
        )
        self.assertTrue(vis_toast.is_bench_full_toast(None, img_banner))
        vis_other = StrongholdVision(
            geo,
            data_dir,
            ocr_fn=lambda _im, _r: [OcrBox("准备就绪", 1120, 80, 90, 28)],
        )
        self.assertFalse(vis_other.is_bench_full_toast(None, img_banner))

    def test_paid_buy_unchanged_money_with_overlay_triggers_full_bench_recovery(self) -> None:
        """回归 R11 异客/仇白无限空买：弹出详情栏导致卡面 ROI 变化，但资金未扣且命中满手牌提示 -> 取消记账+关遮罩+主动卖最弱卡破锁。"""
        from agent.vision import ShopSlotReading
        from env import ACT_BUY_START

        data_dir = resolve_data_dir()
        brain_tmp = self.ctrl._get_brain("rule", "rule:auto")
        t1_op = next(op for op in brain_tmp.env.catalog.operators.values() if op.tier == 1)
        t4_op = next(op for op in brain_tmp.env.catalog.operators.values() if op.tier == 4)

        img_before = np.full((720, 1280, 3), 35, dtype=np.uint8)
        img_before[540:700, 220:380] = 170  # 商店卡区
        img_after_popup = img_before.copy()
        # 模拟买卡失败弹出左侧干员详情栏（盖住卡位 #0 使 diff>=8，且带蓝血条）
        img_after_popup[150:710, 0:460] = 60
        hp_roi = self.ctrl.geo.roi_detail_hp_bar(1280, 720)
        y_mid = hp_roi.y + hp_roi.h // 2
        img_after_popup[y_mid - 2 : y_mid + 3, hp_roi.x + 10 : hp_roi.x + 360] = (230, 140, 20)

        class _PopupCtrl:
            def __init__(self):
                self.clicks: list[tuple[int, int]] = []
                self.swipes: list[tuple[int, int, int, int]] = []
                self.bought_clicked = False

            def post_screencap(self):
                cur = img_after_popup if self.bought_clicked else img_before
                return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: cur.copy()))

            def post_click(self, x, y):
                self.clicks.append((x, y))
                if 200 <= x <= 400 and 540 <= y <= 700:
                    self.bought_clicked = True
                return SimpleNamespace(wait=lambda: None)

            def post_swipe(self, x1, y1, x2, y2, *_a):
                self.swipes.append((x1, y1, x2, y2))
                return SimpleNamespace(wait=lambda: None)

        with tempfile.TemporaryDirectory() as td:
            c = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "fb.png")
            st_7g = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                in_promo_pick=False,
                hand_full=False,
                round_num=11,
                money=7,
                level=4,
                upgrade_cost=9,
                refresh_cost=1,
                shop_cards={
                    0: ShopSlotReading(
                        slot=0,
                        name=t4_op.name,
                        kind="operator",
                        price=4,
                        tap_point=(300, 620),
                        norm_rect=[0.18, 0.75, 0.11, 0.23],
                    )
                },
            )
            c.live_bench_slots = [(2, t1_op.name), (9, t4_op.name)]
            c.vision.read_state = lambda *_a, **_kw: st_7g  # type: ignore[method-assign]
            c.vision.read_money = lambda *_a, **_kw: 7  # 资金一分未扣！ # type: ignore[method-assign]
            c.vision.is_shop_expanded = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c.vision.detect_occupied_bench_slots = lambda *_a, **_kw: [9, 2]  # type: ignore[method-assign]
            c.vision.detect_occupied_equip_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c.vision.find_hand_change_slot = lambda *_a, **_kw: None  # type: ignore[method-assign]
            c.vision.is_hand_full = lambda *_a, **_kw: False  # type: ignore[method-assign]
            c.vision.is_bench_full_toast = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c.vision.recognize_board_map = lambda *_a, **_kw: ("m10", 0.1, 10.0)  # type: ignore[method-assign]

            br = c._get_brain("rule", "rule:auto")
            br.predict_action = lambda: (ACT_BUY_START + 0, 1.0)  # type: ignore[method-assign]
            fc = _PopupCtrl()
            c.execute_rest_turn(
                None,
                fc,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
            )
            # 1) 未扣钱被精准拦截：绝不把 t4_op 塞进影子或整备区；
            self.assertEqual(len(br.env.bench), 0)
            self.assertNotIn((0, t4_op.name), c.live_bench_slots)
            # 2) 自动卖掉最弱的 #2 (t1_op) 破除满手牌死锁（sell_bench_unit 触发拖拽或点击），且关闭了详情遮罩！
            self.assertFalse(any(bs == 2 for bs, _ in c.live_bench_slots))
            self.assertGreaterEqual(len(fc.swipes), 1)
            self.assertTrue(st_7g.hand_full)

    def test_post_verify_active_repair_redeploy_reswap_and_wrong_unit(self) -> None:
        """回归主诉求：实机回核检出空位/撤卖失败/上错干员后，自动执行补部署/补换人/错人纠正并闭环复核。"""
        data_dir = resolve_data_dir()
        brain = self.ctrl._get_brain("rule", "rule:auto")
        brain.set_map("m10")
        melee_t1 = next(op for op in brain.env.catalog.operators.values() if op.is_melee and op.tier == 1 and not op.is_healer)
        melee_t6 = next(op for op in brain.env.catalog.operators.values() if op.is_melee and op.tier >= 5 and not op.is_healer)
        ranged_t4 = next(op for op in brain.env.catalog.operators.values() if (not op.is_melee) and op.tier >= 4 and not op.is_healer)

        tex_frame = np.full((720, 1280, 3), 45, dtype=np.uint8)
        tex_frame[100:200, 100:200] = 180

        # ── 场景 A：部署落空（emptied=1）-> 自动避开失败格补部署 + 闭环复核 + 单回合幂等防重 ──
        with tempfile.TemporaryDirectory() as td:
            c_a = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "rep_a.png")
            br_a = c_a._get_brain("rule", "rule:auto")
            br_a.set_map("m10")
            c_a.occupied_board_cells = {(2, 1)}
            c_a.board_unit_records = {(2, 1): ranged_t4.name}
            c_a._mark_board_cell_operated((2, 1), ranged_t4.name, op_kind="deploy", round_num=6)
            c_a.live_bench_slots = [(9, ranged_t4.name)]
            bench_state_a = {"occ": [9]}
            deploys_a: list[tuple[int, int, int, str]] = []

            def fake_deploy_a(slot, tc, tr, tf, **_kw):
                deploys_a.append((slot, tc, tr, tf))
                bench_state_a["occ"] = []

            actor_a = SimpleNamespace(
                dry_run=False,
                w=1280,
                h=720,
                deploy_from_bench=fake_deploy_a,
                sell_board_unit=lambda *_a, **_kw: None,
                recall_from_board=lambda *_a, **_kw: None,
                _sleep=lambda _ms: None,
            )
            inspect_phase = {"repaired": False}

            def fake_inspect_a(_ctx, _ctrl, _act, _pt, **kw):
                lbl = str(kw.get("label") or "")
                if "(2,1)" in lbl and not inspect_phase["repaired"]:
                    return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
                return DetailPanelReading(name=ranged_t4.name, kind="operator", confidence=0.95, elite=0, panel_opened=True)

            c_a.inspect_point_via_detail = fake_inspect_a  # type: ignore[method-assign]
            c_a.vision.read_state = lambda *_a, **_kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, remaining_deploy=(1 if bench_state_a["occ"] else 0)
            )
            vst_a = c_a._verify_operated_board_cells(
                None, None, actor_a, tex_frame, shop_expanded=True, round_num=6, brain=br_a, allow_fallback_last_rem=False
            )
            self.assertEqual(vst_a["emptied"], 1)
            inspect_phase["repaired"] = True
            rep_a, _, _ = c_a._repair_after_board_verify(
                None,
                None,
                actor_a,
                br_a,
                verify_stats=vst_a,
                chosen_posture="blue_turtle",
                focus_fac=None,
                safe_fallback_cells=[(0, 2, "right"), (0, 1, "right"), (2, 1, "right")],
                shop_expanded=True,
                round_num=6,
                capture_fn=lambda: tex_frame,
                ensure_expanded_and_scan_fn=lambda **_kw: (True, list(bench_state_a["occ"])),
            )
            self.assertEqual(rep_a["triggered"], 1)
            self.assertEqual(rep_a["redeployed"], 1)
            self.assertGreaterEqual(rep_a["reverified"], 1)
            self.assertEqual(len(deploys_a), 1)
            self.assertNotEqual((deploys_a[0][1], deploys_a[0][2]), (2, 1))
            self.assertIn(ranged_t4.name, c_a.board_unit_records.values())
            # 同一回合二次调用必须被幂等锁拦住，绝不无限循环
            rep_a2, _, _ = c_a._repair_after_board_verify(
                None, None, actor_a, br_a, verify_stats=vst_a, chosen_posture="blue_turtle", focus_fac=None,
                safe_fallback_cells=[(0, 2, "right")], shop_expanded=True, round_num=6, capture_fn=lambda: tex_frame,
            )
            self.assertEqual(rep_a2["triggered"], 0)

        # ── 场景 B：撤卖失败占格恢复（restored=1, op_kind=vacate）-> 重试售出并验位换上 6 阶核心 ──
        with tempfile.TemporaryDirectory() as td:
            c_b = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "rep_b.png")
            br_b = c_b._get_brain("rule", "rule:auto")
            br_b.set_map("m10")
            c_b._mark_board_cell_operated((1, 2), "", op_kind="vacate", round_num=8)
            c_b.live_bench_slots = [(8, melee_t6.name)]
            state_b = {"occ": [8], "rem": 0, "sold": [], "deployed": []}

            def fake_sell_b(col, row, **_kw):
                state_b["sold"].append((col, row))
                state_b["rem"] = 1

            def fake_deploy_b(slot, tc, tr, tf, **_kw):
                state_b["deployed"].append((slot, tc, tr))
                state_b["occ"] = []
                state_b["rem"] = 0

            actor_b = SimpleNamespace(
                dry_run=False, w=1280, h=720,
                deploy_from_bench=fake_deploy_b,
                sell_board_unit=fake_sell_b,
                recall_from_board=lambda *_a, **_kw: None,
                _sleep=lambda _ms: None,
            )

            def fake_inspect_b(_ctx, _ctrl, _act, _pt, **kw):
                if state_b["deployed"]:
                    return DetailPanelReading(name=melee_t6.name, kind="operator", confidence=0.96, elite=0, panel_opened=True)
                return DetailPanelReading(name=melee_t1.name, kind="operator", confidence=0.95, elite=0, panel_opened=True)

            c_b.inspect_point_via_detail = fake_inspect_b  # type: ignore[method-assign]
            c_b.vision.read_state = lambda *_a, **_kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, remaining_deploy=state_b["rem"]
            )
            vst_b = c_b._verify_operated_board_cells(
                None, None, actor_b, tex_frame, shop_expanded=True, round_num=8, brain=br_b, allow_fallback_last_rem=False
            )
            self.assertEqual(vst_b["restored"], 1)
            rep_b, _, _ = c_b._repair_after_board_verify(
                None, None, actor_b, br_b, verify_stats=vst_b, chosen_posture="blue_turtle", focus_fac=None,
                safe_fallback_cells=[(1, 2, "right"), (2, 2, "right")], shop_expanded=True, round_num=8,
                capture_fn=lambda: tex_frame,
                ensure_expanded_and_scan_fn=lambda **_kw: (True, list(state_b["occ"])),
            )
            self.assertEqual(rep_b["reswapped"], 1)
            self.assertEqual(state_b["sold"], [(1, 2)])
            self.assertEqual(c_b.board_unit_records.get((1, 2)), melee_t6.name)

        # ── 场景 C：上错同定位弱卡（corrected=1）且预期高阶核心仍在整备区 -> 自动撤回弱卡并换回强卡 ──
        with tempfile.TemporaryDirectory() as td:
            c_c = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "rep_c.png")
            br_c = c_c._get_brain("rule", "rule:auto")
            br_c.set_map("m10")
            c_c.occupied_board_cells = {(2, 2)}
            c_c.board_unit_records = {(2, 2): melee_t6.name}
            c_c._mark_board_cell_operated((2, 2), melee_t6.name, op_kind="deploy", round_num=9)
            c_c.live_bench_slots = [(7, melee_t6.name)]
            state_c = {"occ": [7], "recalled": [], "deployed": []}

            def fake_recall_c(col, row, to_slot, **_kw):
                state_c["recalled"].append((col, row, to_slot))
                state_c["occ"] = sorted(set(state_c["occ"] + [to_slot]), reverse=True)

            def fake_deploy_c(slot, tc, tr, tf, **_kw):
                state_c["deployed"].append((slot, tc, tr))
                state_c["occ"] = [s for s in state_c["occ"] if s != slot]

            actor_c = SimpleNamespace(
                dry_run=False, w=1280, h=720,
                deploy_from_bench=fake_deploy_c,
                sell_board_unit=lambda *_a, **_kw: None,
                recall_from_board=fake_recall_c,
                _sleep=lambda _ms: None,
            )

            def fake_inspect_c(_ctx, _ctrl, _act, _pt, **kw):
                lbl = str(kw.get("label") or "")
                if "整备#7" in lbl:
                    return DetailPanelReading(name=melee_t6.name, kind="operator", confidence=0.98, elite=0, panel_opened=True)
                if state_c["deployed"]:
                    return DetailPanelReading(name=melee_t6.name, kind="operator", confidence=0.98, elite=0, panel_opened=True)
                return DetailPanelReading(name=melee_t1.name, kind="operator", confidence=0.95, elite=0, panel_opened=True)

            c_c.inspect_point_via_detail = fake_inspect_c  # type: ignore[method-assign]
            c_c.vision.read_state = lambda *_a, **_kw: LiveScreenState(  # type: ignore[method-assign]
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, remaining_deploy=0
            )
            vst_c = c_c._verify_operated_board_cells(
                None, None, actor_c, tex_frame, shop_expanded=True, round_num=9, brain=br_c, allow_fallback_last_rem=False
            )
            self.assertEqual(vst_c["corrected"], 1)
            rep_c, _, _ = c_c._repair_after_board_verify(
                None, None, actor_c, br_c, verify_stats=vst_c, chosen_posture="blue_turtle", focus_fac=None,
                safe_fallback_cells=[(2, 2, "right")], shop_expanded=True, round_num=9,
                capture_fn=lambda: tex_frame,
                ensure_expanded_and_scan_fn=lambda **_kw: (True, list(state_c["occ"])),
            )
            self.assertEqual(rep_c["fixed_wrong"], 1)
            self.assertEqual(len(state_c["recalled"]), 1)
            self.assertEqual(c_c.board_unit_records.get((2, 2)), melee_t6.name)

    def test_swap_first_bounce_detects_phantom_cell_and_aborts_spam(self) -> None:
        """回归 R9 森蚺 6 连撞墙：满员换人卖出幽灵空位后首次落位弹回，检出剩余可放=0 且实为空格时立刻熔断中止！"""
        from env import ACT_END_BALANCED

        data_dir = resolve_data_dir()
        tex = np.full((720, 1280, 3), 40, dtype=np.uint8)
        tex[200:400, 200:400] = 160

        class _BounceCtrl:
            def __init__(self):
                self.swipes: list[tuple[int, int, int, int]] = []

            def post_screencap(self):
                return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: tex.copy()))

            def post_click(self, *_a):
                return SimpleNamespace(wait=lambda: None)

            def post_swipe(self, x1, y1, x2, y2, *_a):
                self.swipes.append((x1, y1, x2, y2))
                return SimpleNamespace(wait=lambda: None)

        with tempfile.TemporaryDirectory() as td:
            c = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "r9.png")
            br = c._get_brain("rule", "rule:auto")
            br.set_map("m10")
            melee_t1 = next(op for op in br.env.catalog.operators.values() if op.is_melee and op.tier == 1 and not op.is_healer)
            melee_t6 = next(op for op in br.env.catalog.operators.values() if op.is_melee and op.tier >= 5 and not op.is_healer)
            c.occupied_board_cells = {(2, 3)}
            c.board_unit_records = {(2, 3): melee_t1.name}
            c.live_bench_slots = [(4, melee_t6.name), (1, melee_t6.name)]
            c._last_turn_round = 9

            st_full = LiveScreenState(
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=9, money=0, level=4, remaining_deploy=0,
            )
            c.vision.read_state = lambda *_a, **_kw: st_full  # type: ignore[method-assign]
            c.vision.is_shop_expanded = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c.vision.is_sell_overlay_visible = lambda *_a, **_kw: False  # type: ignore[method-assign]
            # 模拟森蚺始终弹回整备区 [4, 1]（因为实机已满 8/8，卖出的 (2,3) 其实是幽灵空位）
            c.vision.detect_occupied_bench_slots = lambda *_a, **_kw: [4, 1]  # type: ignore[method-assign]
            c.vision.detect_occupied_equip_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c.vision.recognize_board_map = lambda *_a, **_kw: ("m10", 0.1, 10.0)  # type: ignore[method-assign]
            c.inspect_point_via_detail = (  # type: ignore[method-assign]
                lambda *_a, **_kw: DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)
            )
            br.predict_action = lambda: (ACT_END_BALANCED, 1.0)  # type: ignore[method-assign]

            fc = _BounceCtrl()
            c.execute_rest_turn(
                None,
                fc,
                {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1, "map_id": "m10"},
            )
            # 卖出(1次拖) + 首次落位(拖+定朝向=2次拖) = 共 3 次滑动，绝不会继续撞墙 6 次(12+ 次滑动)！
            self.assertLessEqual(len(fc.swipes), 4)

    def test_bench_summon_detection_no_sell_free_deploy_and_spawn_awareness(self) -> None:
        """回归待部署区召唤物全链路：详情识别不被召唤者反客为主 + 禁误卖 + 召唤者上场防误判弹回 + 免费部署占独立格 + 回核兼容。"""
        from env import ACT_END_BALANCED, ACT_SELL_START

        data_dir = resolve_data_dir()
        geo = StrongholdGeometry(data_dir)
        # 1) 详情栏识别：标题为「“打字机”」、特质正文提及「鸿雪」-> 必须判 kind='summon' 且绝不被正文干员名反客为主；商店模式绝不匹配召唤物
        img_panel = np.zeros((720, 1280, 3), dtype=np.uint8)
        hp_roi = geo.roi_detail_hp_bar(1280, 720)
        y_mid = hp_roi.y + hp_roi.h // 2
        img_panel[y_mid - 2 : y_mid + 3, hp_roi.x + 10 : hp_roi.x + 360] = (230, 140, 20)
        title_r = geo.roi_detail_title(1280, 720)
        trait_r = geo.roi_detail_trait(1280, 720)

        def fake_ocr_typewriter(_im, rect):
            if rect.y <= title_r.y + 10 and rect.h <= title_r.h + 10:
                return [OcrBox("“打字机”", title_r.x + 20, title_r.y + 10, 110, 30)]
            return [
                OcrBox("特质", trait_r.x + 10, trait_r.y + 150, 50, 22),
                OcrBox("不会受到攻击，放在鸿雪周围四格减防23%", trait_r.x + 10, trait_r.y + 185, 320, 28),
            ]

        vis_sum = StrongholdVision(geo, data_dir, ocr_fn=fake_ocr_typewriter)
        rd_tw = vis_sum.read_detail_panel(None, img_panel, expected_kind="operator")
        self.assertEqual(rd_tw.kind, "summon")
        self.assertEqual(rd_tw.name, "“打字机”")
        self.assertIsNone(vis_sum.matcher.match("打字机", in_shop_only=True))
        self.assertIn("鸿雪", vis_sum.summon_owner_ops)
        self.assertEqual(vis_sum.get_summon_meta("打字机")["position"], "RANGED")

        # 未知新召唤物文本启发式兜底
        vis_unk = StrongholdVision(
            geo,
            data_dir,
            ocr_fn=lambda _im, _r: [OcrBox("未知小装置：不会受到攻击，在待部署区独立部署", trait_r.x + 10, trait_r.y + 180, 320, 28)],
        )
        rd_unk = vis_unk.read_detail_panel(None, img_panel, expected_kind="operator")
        self.assertEqual(rd_unk.kind, "summon")
        self.assertEqual(rd_unk.name, "召唤物")

        # 2) 卖牌严格排除召唤物：仅剩召唤物时跳过无效卖牌（0 滑动）
        tex = np.full((720, 1280, 3), 45, dtype=np.uint8)
        tex[100:200, 100:200] = 175

        class _RecCtrl:
            def __init__(self):
                self.swipes: list[tuple[int, int, int, int]] = []
                self.clicks: list[tuple[int, int]] = []

            def post_screencap(self):
                return SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: tex.copy()))

            def post_click(self, x, y):
                self.clicks.append((x, y))
                return SimpleNamespace(wait=lambda: None)

            def post_swipe(self, x1, y1, x2, y2, *_a):
                self.swipes.append((x1, y1, x2, y2))
                return SimpleNamespace(wait=lambda: None)

        with tempfile.TemporaryDirectory() as td:
            c_s = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "sum_sell.png")
            c_s._record_bench_summon(8, "“打字机”")
            self.assertEqual(c_s._sellable_bench_slots([8, 3]), [3])
            self.assertEqual(c_s._sellable_bench_slots([8]), [])
            st_sell = LiveScreenState(
                width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                round_num=10, money=5, level=4, remaining_deploy=0,
            )
            c_s.vision.read_state = lambda *_a, **_kw: st_sell  # type: ignore[method-assign]
            c_s.vision.is_shop_expanded = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c_s.vision.detect_occupied_bench_slots = lambda *_a, **_kw: [8]  # type: ignore[method-assign]
            c_s.vision.detect_occupied_equip_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c_s.vision.recognize_board_map = lambda *_a, **_kw: ("m10", 0.1, 10.0)  # type: ignore[method-assign]
            br_s = c_s._get_brain("rule", "rule:auto")
            br_s.set_map("m10")
            # 模拟触发卖牌：仅 #8 召唤物在整备区 -> 严禁卖掉召唤物，且阶段 B1.5 自动把 #8 打字机免费部署上高台！
            seq_s = iter([(ACT_SELL_START + 0, 1.0), (ACT_END_BALANCED, 1.0)])
            br_s.predict_action = lambda: next(seq_s, (ACT_END_BALANCED, 1.0))  # type: ignore[method-assign]
            fc_s = _RecCtrl()
            # 模拟部署召唤物后 #8 离开整备区
            orig_swipe = fc_s.post_swipe
            def _swipe_free_sum(x1, y1, x2, y2, *a):
                c_s.vision.detect_occupied_bench_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
                return orig_swipe(x1, y1, x2, y2, *a)
            fc_s.post_swipe = _swipe_free_sum  # type: ignore[method-assign]
            c_s.execute_rest_turn(
                None, fc_s, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2, "map_id": "m10"}
            )
            # 召唤物已免费部署入 summon_board_cells，绝未污染真干员 board_unit_records！
            self.assertEqual(len(c_s.summon_board_cells), 1)
            self.assertEqual(next(iter(c_s.summon_board_cells.values())), "“打字机”")
            self.assertEqual(c_s.board_unit_records, {})
            self.assertEqual(c_s.live_bench_summon_slots, {})

        # 3) 召唤者干员（鸿雪）上场瞬间在原槽位 #8 刷出召唤物 -> 凭 remaining_deploy 减少确认上场成功（不误判弹回/不拉黑格位）并自动免费部署打字机！
        with tempfile.TemporaryDirectory() as td:
            c_h = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "sum_hongxue.png")
            br_h = c_h._get_brain("rule", "rule:auto")
            br_h.set_map("m10")
            c_h.live_bench_slots = [(8, "鸿雪")]
            st_box = {"rem": 1, "occ": [8], "step": 0}

            def _read_st_h(*_a, **_kw):
                return LiveScreenState(
                    width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                    round_num=9, money=0, level=4, remaining_deploy=st_box["rem"],
                )

            c_h.vision.read_state = _read_st_h  # type: ignore[method-assign]
            c_h.vision.is_shop_expanded = lambda *_a, **_kw: True  # type: ignore[method-assign]
            c_h.vision.is_sell_overlay_visible = lambda *_a, **_kw: False  # type: ignore[method-assign]
            c_h.vision.detect_occupied_bench_slots = lambda *_a, **_kw: list(st_box["occ"])  # type: ignore[method-assign]
            c_h.vision.detect_occupied_equip_slots = lambda *_a, **_kw: []  # type: ignore[method-assign]
            c_h.vision.recognize_board_map = lambda *_a, **_kw: ("m10", 0.1, 10.0)  # type: ignore[method-assign]
            c_h._write_manual_control({**c_h.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": False})
            br_h.predict_action = lambda: (ACT_END_BALANCED, 1.0)  # type: ignore[method-assign]

            fc_h = _RecCtrl()
            def _swipe_h(x1, y1, x2, y2, *a):
                fc_h.swipes.append((x1, y1, x2, y2))
                # 第 1 次部署（2 次滑动=拖放+定朝向）：鸿雪上场导致 rem 1->0，但 #8 立刻被新生成的打字机占住！
                # 第 2 次部署（第 3 次滑动起）：阶段 B1.5 免费把 #8 打字机部署上高台 -> #8 变空！
                if len(fc_h.swipes) == 2:
                    st_box["rem"] = 0
                    st_box["occ"] = [8]
                elif len(fc_h.swipes) >= 4:
                    st_box["occ"] = []
                return SimpleNamespace(wait=lambda: None)

            fc_h.post_swipe = _swipe_h  # type: ignore[method-assign]
            c_h.execute_rest_turn(
                None, fc_h, {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1, "map_id": "m10"}
            )
            self.assertIn("鸿雪", c_h.board_unit_records.values())
            self.assertEqual(len(c_h._match_blocked_ranged_cells), 0)
            self.assertEqual(len(c_h.summon_board_cells), 1)
            self.assertEqual(next(iter(c_h.summon_board_cells.values())), "“打字机”")

        # 4) 回核检出棋盘格实机是召唤物：预期真干员格释放真干员记账并归档召唤物格；预期清空格判一致并记录召唤物占格
        with tempfile.TemporaryDirectory() as td:
            c_v = StrongholdAgentController(data_dir=data_dir, preview_path=Path(td) / "sum_ver.png")
            br_v = c_v._get_brain("rule", "rule:auto")
            c_v.occupied_board_cells = {(0, 1)}
            c_v.board_unit_records = {(0, 1): "鸿雪"}
            c_v._mark_board_cell_operated((0, 1), "鸿雪", op_kind="deploy", round_num=9)
            c_v._mark_board_cell_operated((0, 2), "", op_kind="vacate", round_num=9)
            c_v.inspect_point_via_detail = (  # type: ignore[method-assign]
                lambda *_a, **_kw: DetailPanelReading(name="“打字机”", kind="summon", confidence=0.98, panel_opened=True)
            )
            actor_v = SimpleNamespace(dry_run=False, w=1280, h=720, _sleep=lambda _ms: None)
            vst_v = c_v._verify_operated_board_cells(
                None, None, actor_v, tex, shop_expanded=True, round_num=9, brain=br_v, allow_fallback_last_rem=False
            )
            self.assertEqual(vst_v["emptied"], 1)
            self.assertEqual(vst_v["matched"], 1)
            self.assertNotIn((0, 1), c_v.board_unit_records)
            self.assertEqual(c_v.summon_board_cells.get((0, 1)), "“打字机”")
            self.assertEqual(c_v.summon_board_cells.get((0, 2)), "“打字机”")




class TestWebUiRoiEndpoints(unittest.TestCase):
    def test_roi_config_http_get_post_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ui").mkdir(parents=True, exist_ok=True)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "presets").mkdir(parents=True, exist_ok=True)
            # 放一张 20:9 带左右黑边的预览图验证自动探测（用 imencode+tofile 兼容 Windows 中文路径）
            shot = np.zeros((540, 1200, 3), dtype=np.uint8)
            shot[:, 120:1080] = 150
            ok_enc, enc_buf = cv2.imencode(".png", shot)
            self.assertTrue(ok_enc)
            enc_buf.tofile(str(root / "debug" / "last_self_check.png"))

            wctrl = StrongholdWebController(root_dir=root, reset_memory_on_init=False)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1) GET /api/roi-config
                with urlopen(f"http://127.0.0.1:{port}/api/roi-config?aspect_mode=20:9") as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertEqual(data["frame"]["width"], 1200)
                self.assertEqual(data["frame"]["height"], 540)
                self.assertTrue(data["frame"]["has_screenshot"])
                self.assertIsNotNone(data["frame"]["auto_viewport"])
                self.assertEqual(len(data["nodes"]), len(ROI_NODE_DEFS))

                # 2) POST /api/roi-config（合法）
                req_ok = Request(
                    f"http://127.0.0.1:{port}/api/roi-config",
                    data=json.dumps(
                        {
                            "aspect_mode": "custom",
                            "viewport": [0.1, 0.0, 0.8, 1.0],
                            "rois": {"hp_box": [0.55, 0.02, 0.06, 0.05]},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_ok) as resp:
                    self.assertEqual(resp.status, 200)
                    saved = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(saved["config"]["aspect_mode"], "custom")
                self.assertEqual(saved["config"]["rois"]["hp_box"], [0.55, 0.02, 0.06, 0.05])
                self.assertTrue((root / "presets" / "roi_overrides.json").is_file())

                # 3) POST /api/roi-config（非法比例 -> 400 中文错误）
                req_bad = Request(
                    f"http://127.0.0.1:{port}/api/roi-config",
                    data=json.dumps({"aspect_mode": "99:1"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req_bad)
                self.assertEqual(ctx.exception.code, 400)
                err_body = json.loads(ctx.exception.read().decode("utf-8"))
                self.assertIn("不支持", err_body["error"])

                # 4) POST /api/roi-config/reset
                req_rst = Request(
                    f"http://127.0.0.1:{port}/api/roi-config/reset",
                    data=json.dumps({"aspect_mode": "auto"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_rst) as resp:
                    self.assertEqual(resp.status, 200)
                    rst_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rst_data["config"]["aspect_mode"], "auto")
                self.assertEqual(rst_data["config"]["rois"], {})
                self.assertIsNone(rst_data["config"]["viewport"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
