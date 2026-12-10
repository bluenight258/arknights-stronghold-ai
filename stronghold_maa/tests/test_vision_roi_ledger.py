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

        # 4) read_detail_panel 在全黑废帧上返回 panel_opened=None（防误删），在正常纹理静态画面上返回 False
        rd_black = vis_no_ocr.read_detail_panel(None, np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertIsNone(rd_black.panel_opened)
        textured = np.full((720, 1280, 3), 40, dtype=np.uint8)
        textured[100:200, 100:200] = 180
        rd_empty_board = vis_no_ocr.read_detail_panel(None, textured, before_image=textured.copy())
        self.assertIs(rd_empty_board.panel_opened, False)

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
