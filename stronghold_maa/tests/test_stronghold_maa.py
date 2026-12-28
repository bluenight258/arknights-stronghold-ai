"""StrongholdMAA 全链路离线单元测试（Project Interface V2 / 单应投影 / 模糊识图 / ONNX 推理 / 原生触控）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from ui_sources import workbench_sources

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.actions import VK_D, VK_F, VK_X, ActionTimings, NativeMaaActions
from agent.geometry import PixelRect, StrongholdGeometry
from agent.main import StrongholdAgentController
from agent.onnx_brain import OnnxStrongholdBrain, resolve_data_dir
from agent.vision import CardNameMatcher, OcrBox, ShopChangeDetector, StrongholdVision


class _FakeJob:
    def __init__(self, result=None):
        self._result = result

    def wait(self):
        return self

    def get(self):
        return self._result


class _FakeController:
    def __init__(self, image: np.ndarray):
        self.image = image
        self.clicks: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []

    def post_screencap(self):
        return _FakeJob(self.image)

    def post_click(self, x: int, y: int):
        self.clicks.append((x, y))
        return _FakeJob(True)

    def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int):
        self.swipes.append((x1, y1, x2, y2, dur))
        return _FakeJob(True)


class _FakeKeyboardController(_FakeController):
    """同时支持 MaaFramework 键盘事件（Win32 / 带键位模拟器）的模拟控制器。"""

    def __init__(self, image: np.ndarray):
        super().__init__(image)
        self.keys_down: list[int] = []
        self.keys_up: list[int] = []

    def post_key_down(self, vk: int):
        self.keys_down.append(vk)
        return _FakeJob(True)

    def post_key_up(self, vk: int):
        self.keys_up.append(vk)
        return _FakeJob(True)


class _FakeTouchController(_FakeController):
    """支持 MaaFramework 原生三段式触控（post_touch_down / move / up）的模拟控制器。"""

    def __init__(self, image: np.ndarray):
        super().__init__(image)
        self.downs: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []
        self.ups: int = 0

    def post_touch_down(self, x: int, y: int, contact: int = 0, pressure: int = 1):
        self.downs.append((x, y))
        return _FakeJob(True)

    def post_touch_move(self, x: int, y: int, contact: int = 0, pressure: int = 1):
        self.moves.append((x, y))
        return _FakeJob(True)

    def post_touch_up(self, contact: int = 0):
        self.ups += 1
        return _FakeJob(True)


class StrongholdMaaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = resolve_data_dir()
        self.geo = StrongholdGeometry(self.data_dir)

    def test_interface_v2_and_pipeline_schema(self) -> None:
        """校验 interface.json（Project Interface V2）与 pipeline JSON 节点完全对齐。"""
        iface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertEqual(iface["interface_version"], 2)
        self.assertIn("agent", iface)
        controllers = iface["controller"]
        self.assertGreaterEqual(len(controllers), 3)
        self.assertEqual(len({c["name"] for c in controllers}), len(controllers))
        mumu, pc, generic = controllers[:3]
        self.assertEqual(mumu["type"], "Adb")
        self.assertEqual(mumu["adb"]["screencap"], "EmulatorExtras")
        self.assertEqual(mumu["adb"]["input"], "EmulatorExtras")
        self.assertEqual(pc["type"], "Win32")
        self.assertEqual(pc["win32"]["class_regex"], "UnityWndClass")
        self.assertEqual(pc["win32"]["screencap"], "FramePool")
        self.assertIn("通用 ADB", generic["name"])
        self.assertEqual(generic["type"], "Adb")
        # PI V2 由 MaaFramework 为当前 ADB 设备自动选择截图和输入方式。
        self.assertEqual(generic["adb"], {})

        pipe = json.loads((ROOT / "resource" / "base" / "pipeline" / "stronghold.json").read_text(encoding="utf-8"))
        for task in iface["task"]:
            self.assertIn(task["entry"], pipe)
        self.assertIn("Stronghold_OCR_ROI", pipe)
        # 严禁将悬赏确认按钮挂在主循环顶层；Stronghold_PickStrategy 现已受独立开关+顶部横幅门控并排在休整期之后、AutoStrategyConfirm 之前！
        next_nodes = pipe["Stronghold_AutoPlay"]["next"]
        self.assertNotIn("Stronghold_ConfirmBountyBtn", next_nodes)
        self.assertIn("Stronghold_ConfirmBountyBtn", pipe["Stronghold_PickBounty"]["next"])
        self.assertIn("Stronghold_PickStrategy", next_nodes)
        self.assertLess(next_nodes.index("Stronghold_PickStrategy"), next_nodes.index("Stronghold_AutoStrategyConfirm"))
        expected_flow_nodes = (
            "Stronghold_FlowReturnHome",
            "Stronghold_FlowReturnHomeOcr",
            "Stronghold_FlowReconnect",
            "Stronghold_FlowEnterSoloSim",
            "Stronghold_FlowStartSimulation",
            "Stronghold_PickStrategy",
            "Stronghold_FlowConfirmInfo",
            "Stronghold_FlowConfirmSquad",
            "Stronghold_FlowConfirmInfoOcr",
            "Stronghold_AutoStrategyConfirm",
        )
        self.assertEqual(next_nodes[-1], "Stronghold_WaitRestPhase")
        rest_idx = next_nodes.index("Stronghold_ExecuteRestTurn")
        for fn in expected_flow_nodes:
            self.assertIn(fn, next_nodes)
            self.assertIn(fn, pipe)
            self.assertGreater(next_nodes.index(fn), rest_idx)
        self.assertNotIn("Stronghold_FlowEnterQuickSim", next_nodes)
        solo = pipe["Stronghold_FlowEnterSoloSim"]
        self.assertEqual(solo["recognition"], "OCR")
        self.assertEqual(solo["expected"], "^独立模拟$")
        self.assertEqual(solo["custom_action_param"]["step"], "enter_solo")
        self.assertGreater(solo["roi"][0], 970)
        flow_img_dir = ROOT / "resource" / "base" / "image" / "stronghold_flow"
        for tpl_name in (
            "ReturnHome.png",
            "StartSimulation.png",
            "ReadyScreen.png",
            "CustomOpersConfirm.png",
            "ConfirmSelect.png",
        ):
            self.assertTrue((flow_img_dir / tpl_name).is_file(), f"缺少模板图片: {tpl_name}")

    def test_16_9_homography_and_ui_coordinates(self) -> None:
        """校验 1920x1080 与 1280x720 棋盘单应投影、商店 6 卡、装备区与定朝向拖拽均在合法画面内。"""
        for w, h in ((1920, 1080), (1280, 720)):
            for col in range(7):
                for row in range(4):
                    p = self.geo.board_cell_point(col, row, w, h, shop_expanded=False)
                    self.assertTrue(0 < p.x < w and 0 < p.y < h)
            for slot in range(6):
                tap = self.geo.shop_card_tap(slot, w, h)
                self.assertTrue(0 < tap.x < w and h * 0.72 < tap.y < h)
            for eq in range(5):
                ep = self.geo.equip_slot_point(eq, w, h, shop_expanded=False)
                self.assertTrue(0 < ep.x < w and 0 < ep.y < h)
            for facing in ("right", "left", "up", "down"):
                p0, p1 = self.geo.facing_aim_segment(3, 2, facing, w, h)
                dist = ((p1.x - p0.x) ** 2 + (p1.y - p0.y) ** 2) ** 0.5
                self.assertGreater(dist, 50.0)

    def test_fuzzy_card_name_matching(self) -> None:
        """校验官方干员与装备名录精确及容错匹配。"""
        matcher = CardNameMatcher(self.data_dir)
        self.assertEqual(matcher.match("幽灵鲨"), ("幽灵鲨", "operator"))
        self.assertEqual(matcher.match("维式重锤"), ("维式重锤", "equipment"))
        self.assertEqual(matcher.match("3费 涤火杰西卡"), ("涤火杰西卡", "operator"))
        self.assertIsNone(matcher.match("无关按钮文字"))

    def test_vision_parses_rest_phase_and_shop(self) -> None:
        """校验 StrongholdVision 从模拟 MaaFramework OCR 框中完整读出回合、资金、等级与商店卡。"""
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        card0 = self.geo.shop_card_rect(0, 1920, 1080)
        card2 = self.geo.shop_card_rect(2, 1920, 1080)

        def fake_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 5 休整期", 640, 20, 220, 40)]
            if rect.y < 200 and rect.x > 1400:
                return [OcrBox("准备就绪", 1720, 110, 120, 40)]
            if rect.y > 500 and rect.x > 1400 and rect.h < 100:
                return [OcrBox("8", 1800, 815, 30, 30)]
            if rect.y > 500 and rect.x > 1400 and rect.h > 180:
                return [OcrBox("冻结", 1580, 700, 60, 30), OcrBox("剩余可放置角色: 3", 1600, 620, 200, 30), OcrBox("免费x1", 1760, 700, 60, 30)]
            if rect.x > 1500 and rect.y > 900:
                return [OcrBox("收起", 1780, 990, 60, 30)]
            return [
                OcrBox("LEVEL", 180, 840, 80, 30),
                OcrBox("III", 195, 880, 50, 30),
                OcrBox("6", 200, 810, 30, 28),
                OcrBox("霜叶", card0.x + 20, card0.y + 40, 80, 30),
                OcrBox("维式重锤", card2.x + 20, card2.y + 40, 110, 30),
            ]

        vis = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_ocr)
        st = vis.read_state(None, img, read_shop=True)
        self.assertTrue(st.is_rest_phase)
        self.assertFalse(st.is_ready)
        self.assertEqual(st.round_num, 5)
        self.assertEqual(st.money, 8)
        self.assertEqual(st.level, 3)
        self.assertEqual(st.upgrade_cost, 6)
        self.assertEqual(st.free_refreshes, 1)
        self.assertEqual(st.remaining_deploy, 3)
        self.assertEqual(st.shop_cards[0].name, "霜叶")
        self.assertEqual(st.shop_cards[2].name, "维式重锤")

    def test_brain_and_end_to_end_agent_execution(self) -> None:
        """校验从识图 → 影子同步 → 决策推理 → 原生触控买卡/部署/定朝向/准备的完整闭环。"""
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        card0 = self.geo.shop_card_rect(0, 1920, 1080)
        card1 = self.geo.shop_card_rect(1, 1920, 1080)

        def fake_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 640, 20, 220, 40)]
            if rect.y < 200 and rect.x > 1400:
                return [OcrBox("准备就绪", 1720, 110, 120, 40)]
            if rect.y > 500 and rect.x > 1400 and rect.h < 100:
                return [OcrBox("4", 1800, 815, 30, 30)]
            if rect.y > 500 and rect.x > 1400 and rect.h > 180:
                return [OcrBox("冻结", 1580, 700, 60, 30), OcrBox("剩余可放置角色: 2", 1600, 620, 200, 30)]
            if rect.x > 1500 and rect.y > 900:
                return [OcrBox("收起", 1780, 990, 60, 30)]
            return [
                OcrBox("LEVEL", 180, 840, 80, 30),
                OcrBox("I", 195, 880, 40, 30),
                OcrBox("4", 200, 810, 30, 28),
                OcrBox("霜叶", card0.x + 20, card0.y + 40, 80, 30),
                OcrBox("野鬃", card1.x + 20, card1.y + 40, 80, 30),
            ]

        import tempfile

        with tempfile.TemporaryDirectory() as tmpd:
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "preview.png")
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_ocr)

            # 1) 演练模式（dry_run=True）：绝不向 controller 发出任何真实点击或滑动
            ctrl_dry = _FakeController(img)
            res_dry = core.execute_rest_turn(None, ctrl_dry, {"brain": "teacher", "dry_run": True, "auto_ready": True})
            self.assertEqual(len(ctrl_dry.clicks), 0)
            self.assertEqual(len(ctrl_dry.swipes), 0)
            self.assertGreater(res_dry["gestures"], 0)
            self.assertTrue((Path(tmpd) / "preview.png").is_file())

            # 2) 实机模式（mock controller）：正常发出买卡点击、部署拖拽、定朝向拖拽与就绪点击
            ctrl_live = _FakeController(img)
            # 每次购买双击后扣 2 金。固定回报 4 金会正确触发两次未成交保护。
            core.vision.read_money = lambda *a, **kw: max(0, 4 - 2 * (len(ctrl_live.clicks) // 2))
            res_live = core.execute_rest_turn(None, ctrl_live, {"brain": "teacher", "dry_run": False, "auto_ready": True, "max_actions_per_round": 4})
            self.assertGreater(len(ctrl_live.clicks), 0)
            self.assertEqual(res_live["posture"], "blue_turtle")
            self.assertEqual(sum("买商店卡位" in a for a in res_live["actions"]), 2)


    def test_ban_covenant_detection_and_onnx_obs_sync(self) -> None:
        """校验开局 Ban 阵营识别与 ONNX 模型 obs[16:26] 10维禁选向量精准同步。"""
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        banned_list = ["乌萨斯", "伊比利亚", "萨尔贡", "谢拉格", "阿戈尔"]

        def fake_ban_ocr(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
            return [OcrBox("本局禁用盟约：乌萨斯 伊比利亚 萨尔贡 谢拉格 阿戈尔", 400, 200, 800, 50)]

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_prev = Path(tmpd) / "ban_preview.png"
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=tmp_prev,
                control_path=Path(tmpd) / "manual_control.json",
                state_path=Path(tmpd) / "ai_memory_state.json",
            )
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_ban_ocr)
            hit, b_core, _ = core.detect_and_store_bans(None, img)
            self.assertTrue(hit)
            self.assertEqual(b_core, set(banned_list))

            brain = core._get_brain("teacher", "")
            brain.set_banned_covenants(b_core)
            obs = brain.env.get_obs()
            # obs[16:26] 为 10 个核心盟约的 Ban 标志位，恰好应有 5 个 1.0
            self.assertEqual(int(obs[16:26].sum()), 5)
            for idx, cov in enumerate(brain.env.catalog.core_covenants):
                expected = 1.0 if cov in b_core else 0.0
                self.assertEqual(float(obs[16 + idx]), expected)

    def test_coop_joint_defense_layer_stacking_disabled_not_misread_as_ban_screen(self) -> None:
        """联防顶部『层数叠加已禁用』与玩家活跃盟约条绝不能误判为开局 Ban 阵营页，也不能覆盖本局已记录 Ban 表。"""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        initial_bans = {"乌萨斯", "伊比利亚", "萨尔贡", "谢拉格", "阿戈尔"}

        scenarios = [
            # 1) 真实联防界面顶部（含 回合6 + 层数叠加已禁用 + 活跃盟约条）
            [
                OcrBox("回合", 210, 26, 56, 28),
                OcrBox("6", 295, 26, 30, 28),
                OcrBox("0/7", 640, 24, 60, 28),
                OcrBox("层数叠加已禁用", 560, 122, 180, 28),
                OcrBox("灵巧", 90, 165, 50, 24),
                OcrBox("奥术", 215, 165, 50, 24),
                OcrBox("莱塔尼亚", 340, 165, 86, 24),
                OcrBox("奇迹", 480, 165, 50, 24),
                OcrBox("独行", 605, 165, 50, 24),
                OcrBox("绝技", 740, 165, 50, 24),
                OcrBox("精准", 870, 165, 50, 24),
            ],
            # 2) 仅扫出『层数叠加已禁用』而漏扫『回合』
            [
                OcrBox("层数叠加已禁用", 560, 122, 180, 28),
                OcrBox("莱塔尼亚", 340, 165, 86, 24),
                OcrBox("奇迹", 480, 165, 50, 24),
            ],
            # 3) 仅扫出『联防开始』+ 拆断的『叠加』『已禁用』
            [
                OcrBox("联防开始", 520, 32, 120, 28),
                OcrBox("叠加", 540, 122, 60, 28),
                OcrBox("已禁用", 620, 122, 80, 28),
                OcrBox("莱塔尼亚", 340, 165, 86, 24),
            ],
        ]

        with tempfile.TemporaryDirectory() as tmpd:
            for idx, boxes in enumerate(scenarios):
                with self.subTest(scenario=idx):
                    def _ocr(_img: np.ndarray, _rect: PixelRect, _boxes=boxes) -> list[OcrBox]:
                        return [
                            b for b in _boxes
                            if _rect.y <= b.cy <= _rect.y + _rect.h
                            and _rect.x <= b.cx <= _rect.x + _rect.w
                        ]

                    core = StrongholdAgentController(
                        data_dir=self.data_dir,
                        preview_path=Path(tmpd) / f"preview_{idx}.png",
                        control_path=Path(tmpd) / f"mc_{idx}.json",
                        state_path=Path(tmpd) / f"mem_{idx}.json",
                    )
                    core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr)
                    core._last_turn_round = 6
                    core.match_banned_core = set(initial_bans)
                    core.match_banned_add = {"远见"}

                    hit, b_core, b_add = core.detect_and_store_bans(None, img, force=True)
                    self.assertFalse(hit)
                    self.assertEqual(b_core, set())
                    self.assertEqual(b_add, set())
                    self.assertEqual(core.match_banned_core, initial_bans)
                    self.assertEqual(core.match_banned_add, {"远见"})

            # 4) 真实开局 Ban 页（哪怕正文带『每回合』说明字样）仍应准确识别
            real_ban_boxes = [
                OcrBox("本局已禁用盟约", 420, 60, 260, 36),
                OcrBox("规程说明：每回合敌方攻击提升", 400, 560, 420, 32),
                OcrBox("乌萨斯 伊比利亚 萨尔贡 谢拉格 阿戈尔", 360, 240, 600, 40),
            ]

            def _real_ban_ocr(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
                return [
                    b for b in real_ban_boxes
                    if _rect.y <= b.cy <= _rect.y + _rect.h
                    and _rect.x <= b.cx <= _rect.x + _rect.w
                ]

            vis_ok = StrongholdVision(self.geo, self.data_dir, ocr_fn=_real_ban_ocr)
            hit_real, real_core, _ = vis_ok.read_ban_screen(None, img)
            self.assertTrue(hit_real)
            self.assertEqual(real_core, initial_bans)

            # 5) 一旦正式开局（_last_turn_round >= 1），非强制轮询应直接 0 次 OCR 跳过，绝不再扫描或覆盖 Ban 表；
            #    reset_match_state() 归零后开新局才恢复扫描
            ocr_hits = {"n": 0}
            fake_mid_boxes = [
                OcrBox("本局禁用盟约：莱塔尼亚 维多利亚 炎 卡西米尔 叙拉古", 340, 120, 560, 32),
            ]

            def _mid_ocr(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
                ocr_hits["n"] += 1
                return [
                    b for b in fake_mid_boxes
                    if _rect.y <= b.cy <= _rect.y + _rect.h
                    and _rect.x <= b.cx <= _rect.x + _rect.w
                ]

            core_mid = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=Path(tmpd) / "preview_mid.png",
                control_path=Path(tmpd) / "mc_mid.json",
                state_path=Path(tmpd) / "mem_mid.json",
            )
            core_mid.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=_mid_ocr)
            core_mid._last_turn_round = 1
            core_mid.match_banned_core = set(initial_bans)
            core_mid.match_banned_add = {"远见"}
            hit_mid, b_core_mid, b_add_mid = core_mid.detect_and_store_bans(None, img, force=False)
            self.assertFalse(hit_mid)
            self.assertEqual(ocr_hits["n"], 0)
            self.assertEqual(b_core_mid, set())
            self.assertEqual(b_add_mid, set())
            self.assertEqual(core_mid.match_banned_core, initial_bans)
            self.assertEqual(core_mid.match_banned_add, {"远见"})

            # 结算/新局重置后恢复正常扫描新局 Ban 表
            core_mid.reset_match_state()
            hit_new, b_core_new, _ = core_mid.detect_and_store_bans(None, img, force=False)
            self.assertTrue(hit_new)
            self.assertGreater(ocr_hits["n"], 0)
            self.assertEqual(b_core_new, {"莱塔尼亚", "维多利亚", "炎", "卡西米尔", "叙拉古"})

    def test_maa_autoreverse_hand_full_and_slot_change_detection(self) -> None:
        """校验融合自 MaaAutoReverse 的橙红满手牌检测、10 格均值+方差新干员定位与 OCR 纠错。"""
        vis = StrongholdVision(self.geo, self.data_dir)
        base = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        self.assertFalse(vis.is_hand_full(base))

        # 1) 在手牌满警示条区域涂上高饱和橙色（BGR: 0, 140, 255）应秒判满手牌
        full_img = base.copy()
        banner = self.geo.roi_hand_full_banner(1920, 1080)
        full_img[banner.y : banner.y + banner.h, banner.x : banner.x + banner.w] = (0, 140, 255)
        self.assertTrue(vis.is_hand_full(full_img))

        # 2) 模拟买卡后第 6 号整备格落入新干员，其余格子有轻微待机动画波动
        after = base.copy()
        hand_r = self.geo.roi_hand_area(1920, 1080)
        slot_w = hand_r.w / 10.0
        xs = hand_r.x + int(6 * slot_w)
        xe = hand_r.x + int(7 * slot_w)
        after[hand_r.y : hand_r.y + hand_r.h, xs:xe] = (210, 185, 60)
        located = vis.find_hand_change_slot(base, after)
        self.assertIsNotNone(located)
        assert located is not None
        slot_idx, pt = located
        self.assertEqual(slot_idx, 6)
        self.assertTrue(xs <= pt.x <= xe)

        # 2.5) 校验整备区视觉现扫（仅 9、8 号最右格绘制高对比度小人纹理，应按从右往左返回 [9, 8]）
        occ_img = base.copy()
        for occ_slot in (8, 9):
            oxs = hand_r.x + int(occ_slot * slot_w) + 12
            oxe = hand_r.x + int((occ_slot + 1) * slot_w) - 12
            # 模拟小人 2px 宽黑白高对比边缘纹理（避免 1px 隔列导致 3x3 Sobel 抵消）
            for col_x in range(oxs, oxe, 4):
                occ_img[hand_r.y + 10 : hand_r.y + hand_r.h - 10, col_x : min(oxe, col_x + 2)] = (235, 220, 40)
                occ_img[hand_r.y + 10 : hand_r.y + hand_r.h - 10, min(oxe, col_x + 2) : min(oxe, col_x + 4)] = (20, 20, 20)
        self.assertEqual(vis.detect_occupied_bench_slots(occ_img), [9, 8])

        # 3) 校验 6 分区商店刷新检测（排除购买格 0 后，若其余 4 格变化即判为刷新）
        s_before = np.zeros((120, 600, 3), dtype=np.uint8)
        s_after = s_before.copy()
        for k in (1, 2, 3, 4):
            s_after[:, k * 100 : (k + 1) * 100] = 180
        refreshed, changed, checked = ShopChangeDetector.eval_shop_refresh(s_before, s_after, excluded_slot=0)
        self.assertTrue(refreshed)
        self.assertEqual(changed, 4)
        self.assertEqual(checked, 5)

        # 4) 校验单字干员与生僻字 OCR 视觉纠错（铜 -> 锏）
        matcher = CardNameMatcher(self.data_dir)
        if "锏" in matcher.op_names:
            self.assertEqual(matcher.match("铜"), ("锏", "operator"))
        for single_op in ("年", "令", "夕", "黑", "空"):
            if single_op in matcher.op_names:
                self.assertEqual(matcher.match(single_op), (single_op, "operator"))

    def test_hotkey_sell_refresh_and_buy_and_sell_fallback(self) -> None:
        """校验 Win32 快捷键（D 刷店 / X 极速卖牌）、纯触控自动降级及一键倒转闭环。"""
        base = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        fast_timings = ActionTimings(
            double_click_interval_ms=0,
            sell_click_wait_ms=0,
            key_hold_ms=0,
            post_buy_wait_ms=0,
            post_sell_wait_ms=0,
            post_refresh_wait_ms=0,
            action_interval_ms=0,
            max_sell_retries=2,
        )

        # 1) 支持键盘的控制器：刷店按 D、冻结按 F、卖牌单击选中后按 X
        kb_ctrl = _FakeKeyboardController(base)
        actor_kb = NativeMaaActions(kb_ctrl, self.geo, 1920, 1080, prefer_hotkeys=True, timings=fast_timings)
        actor_kb.refresh_shop(shop_expanded=True)
        self.assertIn(VK_D, kb_ctrl.keys_down)
        actor_kb.toggle_freeze(shop_expanded=True)
        self.assertIn(VK_F, kb_ctrl.keys_down)
        actor_kb.sell_bench_unit(3, shop_expanded=True)
        self.assertIn(VK_X, kb_ctrl.keys_down)
        self.assertEqual(len(kb_ctrl.swipes), 0)

        # 2) 纯触控控制器（无键盘接口）：自动无缝降级为点刷新按钮 / 拖拽到出售区
        touch_ctrl = _FakeController(base)
        actor_touch = NativeMaaActions(touch_ctrl, self.geo, 1920, 1080, prefer_hotkeys=True, timings=fast_timings)
        actor_touch.refresh_shop(shop_expanded=True)
        self.assertEqual(len(touch_ctrl.clicks), 1)
        actor_touch.sell_bench_unit(2, shop_expanded=True)
        self.assertEqual(len(touch_ctrl.swipes), 1)

        # 3) 一键倒转 buy_and_sell_card：买后自动用均值+方差锁定第 4 格并按 X 极速套现
        vis = StrongholdVision(self.geo, self.data_dir)
        after_buy = base.copy()
        hand_r = self.geo.roi_hand_area(1920, 1080)
        slot_w = hand_r.w / 10.0
        after_buy[hand_r.y : hand_r.y + hand_r.h, hand_r.x + int(4 * slot_w) : hand_r.x + int(5 * slot_w)] = (230, 190, 50)
        frames = iter([base, after_buy, base, base])
        kb_ctrl2 = _FakeKeyboardController(base)
        actor_rev = NativeMaaActions(kb_ctrl2, self.geo, 1920, 1080, prefer_hotkeys=True, timings=fast_timings)
        res = actor_rev.buy_and_sell_card(
            1,
            shop_expanded=True,
            vision=vis,
            capture_fn=lambda: next(frames, base),
            card_name="倒转测试干员",
        )
        self.assertTrue(res["sold"])
        self.assertEqual(res["located_slot"], 4)
        self.assertIn(VK_X, kb_ctrl2.keys_down)

        # 4) 校验三段式悬停拖拽（按住停顿 -> 多步平滑移动 -> 落点吸附停顿 -> 松手）
        fine_ctrl = _FakeTouchController(base)
        actor_fine = NativeMaaActions(fine_ctrl, self.geo, 1280, 720, prefer_hotkeys=False, timings=fast_timings)
        actor_fine.drag_with_hold(
            self.geo.bench_slot_point(9, 1280, 720, shop_expanded=True),
            self.geo.deploy_drag_target(1, 2, 1280, 720, shop_expanded=True),
            hold_start_ms=0,
            move_ms=0,
            hold_end_ms=0,
            steps=6,
            label="部署三段拖拽单测",
        )
        self.assertEqual(len(fine_ctrl.downs), 1)
        self.assertEqual(len(fine_ctrl.moves), 6)
        self.assertEqual(fine_ctrl.ups, 1)

    def test_card_price_ocr_promo_pick_and_bench_slot_tracking(self) -> None:
        """校验实机卡片真实标价 OCR（含打折/1费真理）、晋升 0 元 3 选 1 弹窗识别与策略同步。"""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 校验卡顶黄标真实价格匹配：谢拉格打折 1 费幽灵鲨 + 原价 2 费灰喉
        def fake_price_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 2 休息一下", 440, 20, 240, 35)]
            if rect.y < 180 and rect.x > 900:
                return [OcrBox("准备就绪", 1150, 95, 90, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1150, 655, 70, 25)]
            if rect.y > 460 and rect.x > 900 and rect.h < 90:
                return [OcrBox("3", 1200, 520, 30, 25)]
            if rect.y > 300 and rect.x > 800 and rect.h > 100 and rect.y < 500:
                return [OcrBox("冻结", 1040, 445, 45, 25), OcrBox("刷新", 1190, 445, 45, 25)]
            return [
                OcrBox("1", 700, 525, 22, 22),  # 幽灵鲨右上角打折标价 1
                OcrBox("幽灵鲨", 648, 666, 50, 20),
                OcrBox("2", 860, 525, 22, 22),  # 灰喉右上角标价 2
                OcrBox("灰喉", 808, 666, 38, 20),
            ]

        vis = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_price_ocr)
        st = vis.read_state(None, img, read_shop=True)
        prices_by_name = {c.name: c.price for c in st.shop_cards.values()}
        self.assertEqual(prices_by_name.get("幽灵鲨"), 1)
        self.assertEqual(prices_by_name.get("灰喉"), 2)

        # 1.5) 校验动态移动的升级卡（1-2本4卡偏右 x=385、3-4本5卡居中 x=224/240、5-6本6卡偏左 x=110，含可露希尔 I→T 与 5卡 III→I 纠错）
        for ux, roman, expected_lv, expected_cost in (
            (385, "T", 1, 0),
            (385, "II", 2, 4),
            (224, "I", 3, 8),
            (240, "IV", 4, 7),
            (110, "V", 5, 9),
        ):
            def _make_dyn_ocr(cx_val: int, rom: str, cost_v: int):
                def _fn(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                    if rect.y == 0:
                        return [OcrBox("回合 4 休息一下", 440, 20, 240, 35)]
                    if rect.y < 180 and rect.x > 900:
                        return [OcrBox("准备就绪", 1150, 95, 90, 28)]
                    if rect.x > 1000 and rect.y > 580:
                        return [OcrBox("收起", 1150, 655, 70, 25)]
                    if rect.y > 490 and rect.x == 0:
                        boxes = [
                            OcrBox(str(cost_v), cx_val - 10, 515, 20, 22),
                            OcrBox("LEVEL", cx_val - 20, 555, 40, 14),
                            OcrBox("升级", cx_val - 22, 645, 44, 24),
                            OcrBox("慕斯", 648, 666, 40, 20),
                        ]
                        if rom not in ("T", "I"):
                            boxes.append(OcrBox(rom, cx_val - 10, 580, 20, 24))
                        return boxes
                    # 模拟可露希尔局部小框 OCR 将罗马 I 误识为 T，或 5 卡 3 本 III 漏识为 I
                    if rect.w < 80 and rect.y > 540:
                        return [OcrBox(rom, cx_val - 10, 575, 20, 24)]
                    return []
                return _fn

            vis_d = StrongholdVision(self.geo, self.data_dir, ocr_fn=_make_dyn_ocr(ux, roman, expected_cost))
            st_d = vis_d.read_state(object(), img, read_shop=True)
            self.assertEqual(st_d.level, expected_lv)
            self.assertEqual(st_d.upgrade_cost, expected_cost)
            self.assertIsNotNone(st_d.upgrade_button_center)
            assert st_d.upgrade_button_center is not None
            self.assertAlmostEqual(st_d.upgrade_button_center[0], ux, delta=4)

        # 2) 校验晋升三合一 0 元 3 选 1 界面识别，映射到影子环境 in_promo_shop (slot 3..5, price=0)
        def fake_promo_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 3 晋升选择", 440, 20, 240, 35)]
            if rect.y < 180 and rect.x > 900:
                return [OcrBox("准备就绪", 1150, 95, 90, 28)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1150, 655, 70, 25)]
            if rect.y > 450 and rect.x == 0:
                return [
                    OcrBox("幽灵鲨", 420, 640, 60, 22),
                    OcrBox("灰喉", 640, 640, 50, 22),
                    OcrBox("霜叶", 860, 640, 50, 22),
                ]
            return []

        vis_p = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_promo_ocr)
        st_p = vis_p.read_state(None, img, read_shop=True)
        self.assertTrue(st_p.in_promo_pick)
        self.assertEqual(sorted(st_p.shop_cards.keys()), [3, 4, 5])
        self.assertTrue(all(c.price == 0 for c in st_p.shop_cards.values()))

        brain = OnnxStrongholdBrain(brain_mode="teacher", data_dir=self.data_dir)
        brain.set_strategy("band_amiya")
        brain.sync_live_state(st_p, map_id="m01")
        self.assertTrue(brain.env.in_promo_shop)
        self.assertEqual(brain.env.strategy_id, "band_amiya")
        act, _ = brain.predict_action()
        self.assertIn(act, (3, 4, 5))

        # 3) 校验 V6.2(879维) → V5(335维) 结构化降维防错位适配器（策略段与地图段严格保留，不截断错位！）
        obs879 = brain.env.get_obs().astype(np.float32)
        self.assertEqual(obs879.shape, (879,))
        obs335 = OnnxStrongholdBrain._adapt_obs_for_model(obs879, 335)
        self.assertEqual(obs335.shape, (335,))
        # 校验最后 70 维策略块原封不动对齐（包含已选 band_amiya One-Hot）
        np.testing.assert_allclose(obs335[-70:], obs879[-70:])
        # 校验 879 维原生直通
        obs_native = OnnxStrongholdBrain._adapt_obs_for_model(obs879, 879)
        np.testing.assert_allclose(obs_native, obs879)

        # 4) 校验长局跨回合步数与刷新计数器重置（防止打到 R6+ 累计满 45 步锁死动作掩码！）
        from agent.onnx_brain import ACT_UPGRADE
        from agent.vision import LiveScreenState

        brain.env.steps_this_round = 45
        brain.env.refreshes_this_round = 39
        if hasattr(brain.env, "paid_refreshes_this_round"):
            brain.env.paid_refreshes_this_round = 12
        self.assertFalse(bool(brain.env.action_mask()[ACT_UPGRADE]))
        brain.begin_rest_turn(round_num=6)
        self.assertEqual(brain.env.steps_this_round, 0)
        self.assertEqual(brain.env.refreshes_this_round, 0)
        if hasattr(brain.env, "paid_refreshes_this_round"):
            self.assertEqual(brain.env.paid_refreshes_this_round, 0)
        brain.env.money = 8
        brain.env.upgrade_cost = 0
        brain.env._saved_shop_before_promo = None
        self.assertTrue(bool(brain.env.action_mask()[ACT_UPGRADE]))
        # 默认不避开任何阵营；显式开启避开「阿戈尔」后，回合回退开启新一局 R1 应自动重置影子环境并保留避开设定
        self.assertEqual(brain.avoid_covenants, set())
        self.assertEqual(brain.env.banned_core, set())
        brain.set_avoid_covenants(["阿戈尔"])
        brain.begin_rest_turn(round_num=1)
        self.assertIn("阿戈尔", brain.env.banned_core)
        self.assertEqual(brain.env.steps_this_round, 0)

        # 5) 校验 ONNX 大脑在 0 元白嫖升本场景下必优先触发升级（不浪费免费升本）
        onnx_path = ROOT / "models" / "best.onnx"
        if onnx_path.is_file():
            onnx_brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=onnx_path, data_dir=self.data_dir)
            st_free_up = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                shop_expanded=True,
                round_num=7,
                money=8,
                level=1,
                upgrade_cost=0,
                refresh_cost=1,
            )
            onnx_brain.sync_live_state(st_free_up)
            act_up, _ = onnx_brain.predict_action()
            self.assertEqual(act_up, ACT_UPGRADE)

    def test_avoid_aegir_and_web_ui_api(self) -> None:
        """校验默认不避开任何阵营、显式避开「阿戈尔」双保险（观测 Ban 灯 + 掩码硬拦截）及本地 Web 前端全部 API。"""
        import json
        import threading
        import urllib.request

        from agent.onnx_brain import ACT_BUY_START, ShopCard
        from web_ui import StrongholdWebController, create_server

        # 1) 默认不避开任何阵营；显式启用避开阿戈尔后：观测 Ban 灯自动亮起、商店刷出纯阿戈尔卡不解除 Ban 灯且掩码硬拦截！
        brain = OnnxStrongholdBrain(brain_mode="teacher", data_dir=self.data_dir)
        self.assertEqual(brain.avoid_covenants, set())
        self.assertEqual(brain.env.banned_core, set())
        brain.set_avoid_covenants(["阿戈尔"])
        self.assertIn("阿戈尔", brain.avoid_covenants)
        self.assertIn("阿戈尔", brain.env.banned_core)
        aegir_op = next(
            op for op in brain.env.catalog.operators.values()
            if op.core_covenants == ("阿戈尔",)
        )
        other_op = next(
            op for op in brain.env.catalog.operators.values()
            if op.core_covenants == ("炎",) and op.tier <= 2
        )
        brain.env.money = 10
        brain.env.shop = [
            ShopCard(slot=0, kind="operator", name=aegir_op.name, tier=aegir_op.tier, price=2, op_spec=aegir_op),
            ShopCard(slot=1, kind="operator", name=other_op.name, tier=other_op.tier, price=2, op_spec=other_op),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(2, 6)]

        # 动作掩码精准封锁槽位 0（阿戈尔），保留槽位 1（炎）
        filtered_mask = brain._apply_avoid_mask(brain.env.action_mask())
        self.assertFalse(bool(filtered_mask[ACT_BUY_START + 0]))
        self.assertTrue(bool(filtered_mask[ACT_BUY_START + 1]))
        act, _ = brain.predict_action()
        self.assertNotEqual(act, ACT_BUY_START + 0)

        # 观测向量 obs[16:26] 中阿戈尔禁选位必须为 1.0
        aegir_idx = brain.env.catalog.core_covenants.index("阿戈尔")
        self.assertEqual(float(brain.env.get_obs()[16 + aegir_idx]), 1.0)

        # 2) 本地 Web 前端控制器与页面完整性自测（零网络依赖，离线也可稳定运行）
        ctrl = StrongholdWebController()
        html = workbench_sources(ctrl.ui_dir)
        self.assertIn("卫戍协议强化学习实机助手", html)
        self.assertIn("阿戈尔", html)
        self.assertIn("/api/start", html)
        self.assertNotIn("btnSyncModel", html)
        self.assertNotIn("/api/sync-model", html)
        self.assertIn("chkAutoPickStrategy", html)

        meta = ctrl.get_meta()
        strat_by_id = {s["id"]: s["name"] for s in meta["strategies"]}
        self.assertGreaterEqual(len(meta["strategies"]), 16)
        self.assertEqual(strat_by_id.get("band_closeout"), "打包速递(拜松)")
        self.assertEqual(len(meta["maps"]), 10)
        self.assertEqual(len(meta["core_covenants"]), 10)
        self.assertEqual(meta["default_avoid"], [])
        model_names = {m["name"]: m["display_name"] for m in meta.get("models", [])}

        # 校验通用最新 AI 模型目录完整挂载、旧十阵营与专精已移出展示表、无裸半角波浪号
        from web_ui import (
            ALPHAARK_BLOODWOLF_DISPLAY_NAME,
            ALPHAARK_CARRY_V2_DISPLAY_NAME,
            ALPHAARK_CARRY_V23_DISPLAY_NAME,
            RAIN_DISPLAY_NAME,
            UNIFIED_METAV3_DISPLAY_NAME,
            UNIFIED_CARRY_DISPLAY_NAME,
            ALPHAARK_DISPLAY_NAME,
            ALPHAARK_STABLE_DISPLAY_NAME,
            MODEL_DISPLAY_CATALOG,
        )

        expected_curated_models = {
            "solo20_junge_tiny3.onnx": "通用 3M · 血狼军哥特化版（自主朝向）",
            "solo20_tiny3_recruit.onnx": "通用 3M · 自主朝向＋检索采购",
            "solo20_tiny3_facing.onnx": "通用 3M · 自主朝向",
        }
        self.assertEqual(set(MODEL_DISPLAY_CATALOG.keys()), set(expected_curated_models.keys()))
        for m_fn, (disp_nm, desc_txt, _ord, pref_strats) in MODEL_DISPLAY_CATALOG.items():
            self.assertTrue(disp_nm, f"{m_fn} 缺少显示名")
            self.assertNotIn("~", disp_nm)
            self.assertNotIn("~", desc_txt)
            self.assertEqual(pref_strats, (), "通用最新 3M 模型保留自由开局，不注入旧阵营预设偏好")
        self.assertNotIn("~", (ROOT / "web_ui.py").read_text(encoding="utf-8"))
        for cur_fn, cur_disp in expected_curated_models.items():
            self.assertEqual(MODEL_DISPLAY_CATALOG[cur_fn][0], cur_disp)
            self.assertNotIn(cur_fn, model_names)

        # 保留旧日志名称解析。选择器只列出已安装的原生配置和登记的通用模型。
        real_models_dir = ROOT / "models"
        expected_names = {
            fn: entry["name"] for fn, entry in ctrl.library.onnx_entries().items()
            if (real_models_dir / fn).is_file() and entry.get("play_mode") != "coop"
        }
        if meta.get("alphaark", {}).get("available"):
            expected_names["alphaark"] = ALPHAARK_DISPLAY_NAME
        if ctrl.get_alphaark_stable_status().get("available"):
            expected_names["alphaark_stable"] = ALPHAARK_STABLE_DISPLAY_NAME
        if ctrl.get_alphaark_bloodwolf_status().get("available"):
            expected_names["alphaark_bloodwolf"] = ALPHAARK_BLOODWOLF_DISPLAY_NAME
        if ctrl.get_unified_metav3_status().get("available"):
            expected_names["unified_metav3"] = UNIFIED_METAV3_DISPLAY_NAME
        if ctrl.get_unified_metav3_status(carry=True).get("available"):
            expected_names["unified_metav3_carry"] = UNIFIED_CARRY_DISPLAY_NAME
        if ctrl.get_alphaark_carry_v2_status().get("available"):
            expected_names["alphaark_carry_v2"] = ALPHAARK_CARRY_V2_DISPLAY_NAME
        if ctrl.get_alphaark_carry_v23_status().get("available"):
            expected_names["alphaark_carry_v23"] = ALPHAARK_CARRY_V23_DISPLAY_NAME
        if ctrl._native_carry_status("alphaark_carry_v4_amiya").get("available"):
            expected_names["alphaark_carry_v4_amiya"] = "AlphaArk V4 · 阿米娅特化 S62 IT64"
        if ctrl._native_carry_status("alphaark_carry_v4_bonus").get("available"):
            expected_names["alphaark_carry_v4_bonus"] = "AlphaArk V4 · 复奏特化 S54 IT24"
        if meta.get("alphaark", {}).get("alphaark_rain_hs5_available"):
            expected_names["alphaark_rain_hs5"] = RAIN_DISPLAY_NAME
        self.assertEqual(model_names, expected_names)
        self.assertEqual(len(meta["models"]), len(expected_names))
        v7_specialists = (
            "ursus_v7_grid.onnx",
            "sargon_v7_grid.onnx",
            "kazimierz_v7_grid.onnx",
            "kjerag_v7_grid.onnx",
            "leithanien_v7_grid.onnx",
        )
        if all((real_models_dir / fn).is_file() for fn in v7_specialists):
            for fn in v7_specialists:
                self.assertNotIn(fn, model_names)

            route_core = StrongholdAgentController(data_dir=self.data_dir)
            route_core.match_banned_core = {"阿戈尔"}
            rp_urs, rf_urs = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((Path(rp_urs).name, rf_urs), ("ursus_v7_grid.onnx", "乌萨斯"))

            route_core.match_banned_core = {"乌萨斯"}
            rp_sarg, rf_sarg = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((Path(rp_sarg).name, rf_sarg), ("sargon_v7_grid.onnx", "萨尔贡"))

            route_core.match_banned_core = {"乌萨斯", "萨尔贡"}
            rp_kazi, rf_kazi = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((Path(rp_kazi).name, rf_kazi), ("kazimierz_v7_grid.onnx", "卡西米尔"))

            route_core.match_banned_core = {"乌萨斯", "萨尔贡", "卡西米尔"}
            rp_kjer, rf_kjer = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((Path(rp_kjer).name, rf_kjer), ("kjerag_v7_grid.onnx", "谢拉格"))

            route_core.match_banned_core = {"乌萨斯", "萨尔贡", "卡西米尔", "谢拉格"}
            rp_leit, rf_leit = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((Path(rp_leit).name, rf_leit), ("leithanien_v7_grid.onnx", "莱塔尼亚"))

            route_core.match_banned_core = set(meta["core_covenants"])
            rp_fb, rf_fb = route_core.resolve_specialist_model_path("models/best.onnx", models_dir=real_models_dir)
            self.assertEqual((rp_fb, rf_fb), ("models/best.onnx", None))

            for v7_fn in v7_specialists:
                v7_br = OnnxStrongholdBrain(brain_mode="onnx", model_path=real_models_dir / v7_fn, data_dir=self.data_dir)
                self.assertTrue(v7_br.is_v7_tile_model)
                self.assertIn(v7_br.model_obs_dim, (1227, 2119))
                self.assertEqual(v7_br.model_num_actions, 56)
                act_v7, _ = v7_br.predict_action()
                self.assertTrue(0 <= act_v7 < 28)
                self.assertIsInstance(v7_br.plan_board_deployment("blue_turtle"), tuple)

        gen_path = real_models_dir / "generalist_v7_2801.onnx"
        if gen_path.is_file():
            self.assertNotIn("generalist_v7_2801.onnx", model_names)
            gen_br = OnnxStrongholdBrain(brain_mode="onnx", model_path=gen_path, data_dir=self.data_dir)
            self.assertTrue(gen_br.is_v7_tile_model)
            self.assertIn(gen_br.model_obs_dim, (1227, 2119))
            self.assertEqual(gen_br.model_num_actions, 56)
            act_gen, _ = gen_br.predict_action()
            self.assertTrue(0 <= act_gen < 28)
            self.assertIsInstance(gen_br.plan_board_deployment("blue_turtle"), tuple)

        st = ctrl.get_status(since_seq=0)
        self.assertEqual(st["status"], "idle")
        self.assertGreaterEqual(len(st["logs"]), 1)

        ctrl.append_log("ok", "  [Step 03] R4 钱=9 本=3(升费=6) 晋升=False 满手牌=False -> 买商店卡位#2 (V=1.25)")
        st2 = ctrl.get_status(since_seq=0)
        self.assertEqual(st2["metrics"]["round"], "4")
        self.assertEqual(st2["metrics"]["money"], "9")
        self.assertEqual(st2["metrics"]["level"], "3")
        self.assertEqual(st2["metrics"]["steps"], 3)

        ctrl.clear_logs()
        self.assertEqual(len(ctrl.get_status(since_seq=0)["logs"]), 0)

        import tempfile

        # 3) 校验全模式实时画面预览原子写入与多绝活模型按 Ban 表自动路由
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_png = Path(tmpd) / "live_preview.png"
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=tmp_png)
            dummy_frame = np.zeros((36, 64, 3), dtype=np.uint8)
            self.assertTrue(core._save_live_preview(dummy_frame, min_interval=0.0))
            self.assertTrue(tmp_png.is_file())
            self.assertGreater(tmp_png.stat().st_size, 20)
            # 节流期内跳过重复落盘
            self.assertFalse(core._save_live_preview(dummy_frame, min_interval=60.0))

            # 模拟放入 ursus.onnx：乌萨斯未被 Ban 时优先命中，被 Ban 时回退默认 best.onnx
            fake_models_dir = Path(tmpd) / "models"
            fake_models_dir.mkdir(parents=True, exist_ok=True)
            (fake_models_dir / "ursus.onnx").write_bytes(b"mock")
            core.match_banned_core = {"阿戈尔", "萨尔贡"}
            r_path, r_fac = core.resolve_specialist_model_path("models/best.onnx", models_dir=fake_models_dir)
            self.assertEqual(r_fac, "乌萨斯")
            self.assertTrue(r_path.endswith("ursus.onnx"))
            core.match_banned_core = {"乌萨斯", "阿戈尔"}
            r_path2, r_fac2 = core.resolve_specialist_model_path("models/best.onnx", models_dir=fake_models_dir)
            self.assertIsNone(r_fac2)
            self.assertEqual(r_path2, "models/best.onnx")

    def test_auto_pick_opening_strategy_on_step_2_of_3(self) -> None:
        """校验开局 2/3 选择策略界面识别、AI（小乌萨斯/老师）自主选策、点击确认并同步影子策略！"""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)

        def fake_strat_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("2/3选择策略", 540, 20, 180, 34)]
            return [
                OcrBox("纸片替身", 250, 320, 110, 30),   # 主动指令策略（非 15 被动）
                OcrBox("优等生", 580, 320, 90, 30),      # Pith 被动策略（小乌萨斯黄金策略）
                OcrBox("众志合一", 920, 320, 110, 30),   # 阿米娅被动策略（小乌萨斯黄金策略）
                OcrBox("确认选择", 1040, 620, 110, 36),
            ]

        with tempfile.TemporaryDirectory() as tmpd:
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=Path(tmpd) / "strat_preview.png",
                control_path=Path(tmpd) / "manual_control.json",
                state_path=Path(tmpd) / "ai_memory_state.json",
            )
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_strat_ocr)

            hit, detail = core.detect_strategy_screen(None, img)
            self.assertTrue(hit)
            self.assertEqual(len(detail["candidates"]), 3)
            self.assertTrue(detail["has_confirm"])

            ctrl = _FakeController(img)
            model_p = "models/ursus_v7_grid.onnx" if (ROOT / "models" / "ursus_v7_grid.onnx").is_file() else "models/best.onnx"
            res = core.execute_pick_strategy(
                None,
                ctrl,
                {"brain": "onnx", "model_path": model_p, "dry_run": False},
            )
            # AI 必须避开未建模主动策略「纸片替身」，从两个被动策略中挑选并点击卡位 + 点击确认！
            self.assertIn(res["picked"], ("band_pith", "band_amiya"))
            self.assertEqual(core.match_strategy_id, res["picked"])
            self.assertEqual(len(ctrl.clicks), 2)
            self.assertEqual(ctrl.clicks[1], (1095, 638))

    def test_full_board_operator_swap_and_ranged_high_ground_matching(self) -> None:
        """校验实机满员换人（直接卖出低阶过渡卡换上高阶主力，不回手牌添乱）与远程干员优先匹配高台安全格。"""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 在展开态整备区 #9 号格绘制高对比度干员小人纹理（确保视觉现扫确认该格确实有人，避免空卖场上主力）
        hand_r = self.geo.roi_hand_area(1280, 720)
        slot_w = hand_r.w / 10.0
        oxs = hand_r.x + int(9 * slot_w) + 10
        oxe = hand_r.x + int(10 * slot_w) - 10
        for col_x in range(oxs, oxe, 4):
            img[hand_r.y + 8 : hand_r.y + hand_r.h - 8, col_x : min(oxe, col_x + 2)] = (235, 220, 40)
            img[hand_r.y + 8 : hand_r.y + hand_r.h - 8, min(oxe, col_x + 2) : min(oxe, col_x + 4)] = (20, 20, 20)

        def fake_full_board_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 8 休整期", 420, 15, 160, 28)]
            if rect.y < 140 and rect.x > 900:
                return [OcrBox("准备就绪", 1140, 80, 90, 30)]
            if rect.y > 350 and rect.x > 900 and rect.h < 80:
                return [OcrBox("0", 1200, 520, 25, 25)]
            if rect.y > 300 and rect.x > 800 and rect.h > 140:
                return [OcrBox("冻结", 1040, 460, 50, 24), OcrBox("剩余可放置角色: O", 1020, 410, 180, 24)]
            if rect.x > 1000 and rect.y > 600:
                return [OcrBox("收起", 1180, 660, 50, 24)]
            return [OcrBox("LEVEL", 120, 560, 60, 22), OcrBox("VI", 130, 588, 35, 22), OcrBox("已满级", 120, 620, 60, 22)]

        import tempfile

        with tempfile.TemporaryDirectory() as tmpd:
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "swap.png")
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_full_board_ocr)
            # 模拟满员状态：场上站着 1 阶过渡近战「芬」，整备区 #9 号格坐着 6 阶乌萨斯主力「塔露拉」
            core.occupied_board_cells = {(2, 2)}
            core.board_unit_records = {(2, 2): "芬"}
            core.live_bench_slots = [(9, "塔露拉")]
            core._last_turn_round = 8

            empty_img = np.zeros((720, 1280, 3), dtype=np.uint8)

            class _SwapFakeKeyboardController(_FakeKeyboardController):
                def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int):
                    job = super().post_swipe(x1, y1, x2, y2, dur)
                    # 模拟拖上棋盘后整备区 #9 号格变空，便于部署后视觉验槽确认落位成功
                    self.image = empty_img
                    return job

            ctrl = _SwapFakeKeyboardController(img)
            core.execute_rest_turn(
                None,
                ctrl,
                {
                    "brain": "teacher",
                    "model_path": "models/ursus.onnx",
                    "dry_run": False,
                    "auto_ready": False,
                    "max_actions_per_round": 2,
                    "map_id": "m05",
                },
            )
            # 满员换人优先单击选中弱势干员 + 按 X 键秒卖，再拖上塔露拉 + 定朝向，且场上记录已替换为塔露拉！
            self.assertIn(VK_X, ctrl.keys_down)
            self.assertGreaterEqual(len(ctrl.swipes), 2)
            self.assertIn("塔露拉", core.board_unit_records.values())
            self.assertNotIn("芬", core.board_unit_records.values())
            self.assertEqual(core._swaps_done_by_round.get(8), 1)

            # 纯触控控制器不支持键盘时，sell_board_unit 自动无缝降级为拖向右下出售区
            touch_only = _FakeController(img)
            actor_touch = NativeMaaActions(touch_only, self.geo, 1280, 720, prefer_hotkeys=True)
            actor_touch.sell_board_unit(2, 2, shop_expanded=True, unit_name="芬")
            sell_pt = self.geo.sell_drop_zone(1280, 720)
            self.assertEqual((touch_only.swipes[0][2], touch_only.swipes[0][3]), (sell_pt.x, sell_pt.y))

            # 校验远程干员（真理）在有高台格的地图（m05）上优先分配高台/非路径安全格，而非地面路径格
            brain = core._get_brain("teacher", "models/ursus.onnx")
            brain.env.map_data = brain.env.catalog.maps["m05"]
            cands_ranged = core._build_unit_candidate_cells(brain, "真理", (), set(), [(1, 2, "right")])
            self.assertTrue(cands_ranged)
            rc, rr, _ = cands_ranged[0]
            rtile = brain.env.map_data.tiles[(rc, rr)]
            self.assertTrue(rtile.is_high or rtile.is_sealed_ground or (not rtile.on_route))

            # 校验近战干员（烈夏）候选格绝不包含高台格 H
            cands_melee = core._build_unit_candidate_cells(brain, "烈夏", (), set(), [(1, 2, "right")])
            self.assertTrue(cands_melee)
            for mc, mr, _ in cands_melee:
                self.assertFalse(brain.env.map_data.tiles[(mc, mr)].is_high)

            # 校验 0 元免费升本兜底：当商店无事可做准备结束回合且升本费为 0 时，顺手白嫖升级，绝不打断正常买牌节奏！
            ursus_path = ROOT / "models" / "ursus_v7_grid.onnx"
            if not ursus_path.is_file():
                ursus_path = ROOT / "models" / "ursus_dream6.onnx"
            if ursus_path.is_file():
                from agent.onnx_brain import ACT_UPGRADE
                from agent.vision import LiveScreenState

                ub = OnnxStrongholdBrain(brain_mode="onnx", model_path=ursus_path, data_dir=self.data_dir)
                st_free = LiveScreenState(
                    width=1280, height=720, is_rest_phase=True, shop_expanded=True,
                    round_num=7, money=0, level=2, upgrade_cost=0, refresh_cost=1,
                )
                ub.sync_live_state(st_free)
                act_u, _ = ub.predict_action()
                self.assertEqual(act_u, ACT_UPGRADE)

            # 校验操作去噪：资金充裕或已冻结时过滤无效 ACT_FREEZE；纯触控器首次键盘失败后不再多点一下白弹详情；装备区现扫跳过空 0 格
            from agent.onnx_brain import ACT_FREEZE

            brain.env.money = 8
            brain.env.frozen = False
            m_clean = brain._apply_avoid_mask(brain.env.action_mask())
            self.assertFalse(bool(m_clean[ACT_FREEZE]))

            touch_c = _FakeController(img)
            act_t = NativeMaaActions(touch_c, self.geo, 1280, 720, prefer_hotkeys=True)
            act_t.sell_board_unit(2, 2, shop_expanded=True, unit_name="芬")
            clicks_after_first = len(touch_c.clicks)
            act_t.sell_board_unit(2, 2, shop_expanded=True, unit_name="芬")
            # 第二次直接拖拽，绝不再多发一次无效点击！
            self.assertEqual(len(touch_c.clicks), clicks_after_first)
            self.assertEqual(len(touch_c.swipes), 2)

            eq_img = np.full((720, 1280, 3), 30, dtype=np.uint8)
            vis_eq = StrongholdVision(self.geo, self.data_dir)
            self.assertEqual(vis_eq.detect_occupied_equip_slots(eq_img, shop_expanded=True), [])
            pt2 = self.geo.equip_slot_point(2, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                eq_img[pt2.y - 18 : pt2.y + 18, pt2.x + dx : pt2.x + dx + 2] = (240, 200, 30)
                eq_img[pt2.y - 18 : pt2.y + 18, pt2.x + dx + 2 : pt2.x + dx + 4] = (20, 20, 20)
            self.assertEqual(vis_eq.detect_occupied_equip_slots(eq_img, shop_expanded=True), [2])

    def test_reward_decision_auto_equip_and_manual_correction(self) -> None:
        """校验自动选奖励道具（战术决策/装备补给）、Phase C 视觉验槽穿装与实时手动纠正 API（暂停/指定优先/点图穿装）。"""
        import http.client
        import tempfile
        import threading
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_dir = Path(tmpd)
            ctrl_file = tmp_dir / "manual_control.json"
            preview_file = tmp_dir / "preview.png"

            # 1) 校验「战术决策 / 装备补给 / 请选择奖励」智能选奖励道具（优先 +1 部署人数神器并点击确认选择）
            blank_img = np.zeros((720, 1280, 3), dtype=np.uint8)

            def fake_reward_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [
                        OcrBox("战术决策", 176, 29, 172, 46),
                        OcrBox("无需消耗资金，获得装备补给。", 366, 33, 243, 22),
                    ]
                return [
                    OcrBox("雪祀之衣", 280, 310, 90, 26),
                    OcrBox("装备时销毁，最大可部署人数变为9", 560, 310, 180, 26),
                    OcrBox("便携电台", 900, 310, 90, 26),
                    OcrBox("确认选择", 626, 470, 97, 29),
                ]

            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=preview_file,
                control_path=ctrl_file,
            )
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_reward_ocr)

            hit, detail = core.detect_reward_decision(None, blank_img)
            self.assertTrue(hit)
            self.assertEqual(detail["kind"], "tactical_reward")
            self.assertTrue(detail["has_confirm"])

            fc = _FakeController(blank_img)
            res_rew = core.execute_pick_reward(None, fc, {"dry_run": False})
            self.assertIn("最大可部署人数", res_rew["picked"])
            self.assertEqual(len(fc.clicks), 2)
            # 第 1 下点中栏神器，第 2 下点「确认选择」(626+48, 470+14)
            self.assertEqual(fc.clicks[1], (674, 484))

            # 2) 校验 Phase C 自动穿装：先穿主人指定的「烈夏」，模拟烈夏已满 3 件未消耗后自动顺延穿给「塔露拉」！
            eq_full_img = np.full((720, 1280, 3), 25, dtype=np.uint8)
            pt4 = self.geo.equip_slot_point(4, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                eq_full_img[pt4.y - 18 : pt4.y + 18, pt4.x + dx : pt4.x + dx + 2] = (240, 200, 30)
                eq_full_img[pt4.y - 18 : pt4.y + 18, pt4.x + dx + 2 : pt4.x + dx + 4] = (20, 20, 20)
            eq_empty_img = np.full((720, 1280, 3), 25, dtype=np.uint8)

            class _EquipRetryController(_FakeController):
                def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int):
                    job = super().post_swipe(x1, y1, x2, y2, dur)
                    # 第 1 次拖拽（给满装的烈夏）保持装备不消失；第 2 次拖拽（顺延给塔露拉）装备消耗变空！
                    if len(self.swipes) >= 2:
                        self.image = eq_empty_img
                    return job

            core._write_manual_control(
                {
                    **core.DEFAULT_MANUAL_CONTROL,
                    "equip_priority_ops": ["烈夏"],
                }
            )
            core.board_unit_records = {(2, 2): "芬", (3, 2): "烈夏", (4, 2): "塔露拉"}
            eq_ctrl = _EquipRetryController(eq_full_img)
            actor_eq = NativeMaaActions(eq_ctrl, self.geo, 1280, 720, prefer_hotkeys=False)
            brain_eq = core._get_brain("teacher", "models/ursus.onnx")
            equipped_n = core._auto_equip_remaining(
                None,
                eq_ctrl,
                actor_eq,
                brain_eq,
                model_path="models/ursus.onnx",
                shop_expanded=True,
                dry_run=False,
                max_equips=3,
            )
            self.assertEqual(equipped_n, 1)
            self.assertEqual(len(eq_ctrl.swipes), 2)
            p_liexia = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            p_talulah = self.geo.deploy_drag_target(4, 2, 1280, 720, shop_expanded=True)
            self.assertEqual((eq_ctrl.swipes[0][2], eq_ctrl.swipes[0][3]), (p_liexia.x, p_liexia.y))
            self.assertEqual((eq_ctrl.swipes[1][2], eq_ctrl.swipes[1][3]), (p_talulah.x, p_talulah.y))

            # 3) 校验 Web UI 实时手动纠正 API（暂停接管 / 关闭自动选奖 / 点图穿装 / 重置棋盘记忆）
            web_ctrl = StrongholdWebController(root_dir=ROOT)
            web_ctrl.control_file = ctrl_file
            srv = create_server("127.0.0.1", 0, controller=web_ctrl)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def _post_json(path: str, payload: dict) -> dict:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        conn.request(
                            "POST",
                            path,
                            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        self.assertEqual(resp.status, 200)
                        return json.loads(resp.read().decode("utf-8"))
                    finally:
                        conn.close()

                r_set = _post_json(
                    "/api/manual/settings",
                    {"paused": True, "auto_pick_reward": False, "equip_priority_ops": "塔露拉, 维伊"},
                )
                self.assertTrue(r_set["ok"])
                self.assertTrue(r_set["manual"]["paused"])
                self.assertEqual(r_set["manual"]["equip_priority_ops"], ["塔露拉", "维伊"])

                # 暂停或关闭自动选奖后，detect_reward_decision 必须立即让权绝不误点！
                hit_paused, _ = core.detect_reward_decision(None, blank_img)
                self.assertFalse(hit_paused)

                # 下发「点图穿装」+「重置棋盘记忆」热指令并由 Agent 执行
                for cmd_body in (
                    {"cmd": "manual_equip", "eq_slot": 3, "norm_x": 0.5, "norm_y": 0.4},
                    {"cmd": "sync_board", "clear_board": True},
                ):
                    r_cmd = _post_json("/api/manual/command", cmd_body)
                    self.assertTrue(r_cmd["ok"])

                mc_hit, _ = core.check_manual_control(blank_img)
                self.assertTrue(mc_hit)
                man_ctrl = _FakeController(blank_img)
                res_mc = core.execute_manual_control(None, man_ctrl, {"dry_run": False})
                self.assertIn("manual_equip:3", res_mc["executed"])
                self.assertIn("sync_board", res_mc["executed"])
                self.assertEqual((man_ctrl.swipes[0][2], man_ctrl.swipes[0][3]), (640, 288))
                self.assertEqual(core.board_unit_records, {})
                self.assertEqual(core.read_manual_control()["pending_commands"], [])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_click_detail_inspection_and_continuous_deploy_gesture(self) -> None:
        """校验识别不清时点击详情栏查名（含坦装分流前排与点空白关闭）以及 2.5D 一笔不松手顺势定朝向手势。"""
        import tempfile

        # 1) 校验 2.5D 棋盘两段式「落格松手 → 原地顺势定朝向」部署手势：
        #    第 1 段拖到 2.5D 目标格心松手落格（触发四方向轮盘），第 2 段直接从目标格心原地起手（绝非屏幕中心！）滑向朝向终点！
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        touch_c = _FakeTouchController(blank)
        actor = NativeMaaActions(touch_c, self.geo, 1280, 720, prefer_hotkeys=False)
        actor.deploy_from_bench(9, 2, 2, "right", shop_expanded=True, unit_name="塔露拉")
        self.assertEqual(len(touch_c.downs), 2)
        self.assertEqual(touch_c.ups, 2)
        self.assertEqual(len(touch_c.moves), 11)  # 6 步落格 + 5 步原地加长定朝向（稳稳越过四方向箭头锁定半径）
        target_pt = self.geo.deploy_drag_target(2, 2, 1280, 720, shop_expanded=True)
        _, aim_end = self.geo.facing_aim_segment(2, 2, "right", 1280, 720)
        # 第 1 段第 6 步精确落于 2.5D 目标格心；第 2 段直接从 target_pt 原地按下（不找屏幕中心！）并滑足 >=120px 至 aim_end
        self.assertEqual(touch_c.moves[5], (target_pt.x, target_pt.y))
        self.assertEqual(touch_c.downs[1], (target_pt.x, target_pt.y))
        self.assertEqual(touch_c.moves[-1], (aim_end.x, aim_end.y))
        self.assertGreater(aim_end.x, target_pt.x + 120)

        # 1a) 校验 m05 城区障碍格过滤（绝不把花坛 X=(3,2)/(3,3) 或墙 X=(0,1) 当合法落点）与自动地图识别安全边界
        brain_m05 = OnnxStrongholdBrain(brain_mode="teacher", data_dir=self.data_dir)
        brain_m05.set_map("m05")
        cands_melee = StrongholdAgentController._build_unit_candidate_cells(
            brain_m05,
            "烈夏",
            (),
            set(),
            [(3, 2, "right"), (3, 3, "right"), (0, 1, "right"), (2, 2, "right"), (4, 2, "right")],
        )
        cand_xy = {(c, r) for c, r, _ in cands_melee}
        self.assertNotIn((3, 2), cand_xy)
        self.assertNotIn((3, 3), cand_xy)
        self.assertNotIn((0, 1), cand_xy)
        self.assertTrue(cand_xy.issubset(set(brain_m05.env.map_data.tiles.keys())))
        v_map = StrongholdVision(self.geo, self.data_dir)
        blank_mid, _, _ = v_map.recognize_board_map(blank, shop_expanded=True)
        self.assertIsNone(blank_mid)

        # 1aa) 校验悬赏决策默认选择「钱最少的」（最稳不翻车）
        def _fake_bounty_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("悬赏决策", 160, 30, 120, 28)]
            if rect.y > 80:
                return [
                    OcrBox("悬赏III 获得6资金", 260, 280, 160, 28),
                    OcrBox("悬赏I 获得2资金", 580, 280, 160, 28),
                    OcrBox("悬赏II 获得4资金", 900, 280, 160, 28),
                    OcrBox("确认选择", 600, 500, 100, 28),
                ]
            return []

        v_bounty = StrongholdVision(self.geo, self.data_dir, ocr_fn=_fake_bounty_ocr)
        b_read = v_bounty.read_reward_decision_screen(None, blank)
        self.assertIsNotNone(b_read)
        assert b_read is not None
        self.assertEqual(b_read.kind, "bounty")
        self.assertEqual(b_read.options[0].col_idx, 1)
        self.assertIn("2资金", b_read.options[0].label)

        # 1b) 校验 MuMu IPC 调试噪声过滤与进入对局后跳过 Ban 页战斗期无效 OCR
        from web_ui import StrongholdWebController

        self.assertTrue(
            StrongholdWebController._is_noisy_mumu_ipc_line(
                "x: 1512, y: 806, width: 2560, height: 1440, rotation: 90.000000, product_major: 0"
            )
        )
        self.assertTrue(StrongholdWebController._is_noisy_mumu_ipc_line("after convert, x_point: 634, y_point: 1512"))
        self.assertFalse(StrongholdWebController._is_noisy_mumu_ipc_line("[部署阶段] 阵型=balanced"))
        with tempfile.TemporaryDirectory() as tmpd_skip:
            core_skip = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=Path(tmpd_skip) / "skip_preview.png",
                control_path=Path(tmpd_skip) / "manual_control.json",
                state_path=Path(tmpd_skip) / "ai_memory_state.json",
            )
            core_skip._last_turn_round = 3
            ocr_called = {"n": 0}

            def _counting_ocr(_img: np.ndarray, _rect: PixelRect) -> list[OcrBox]:
                ocr_called["n"] += 1
                return []

            core_skip.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=_counting_ocr)
            # 正式开局后（_last_turn_round >= 1）本局 Ban 不会再变动，直接 0 次 OCR 跳过
            core_skip.detect_and_store_bans(None, blank)
            hit_ban, _, _ = core_skip.detect_and_store_bans(None, blank)
            self.assertFalse(hit_ban)
            self.assertEqual(ocr_called["n"], 0)
            # 开局前（_last_turn_round == 0）若已扫过一次 Ban 页，6 秒内再次轮询应 0ms 节流跳过
            core_skip._last_turn_round = 0
            core_skip._ban_hit_once = True
            core_skip._last_ban_scan_ts = 0.0
            core_skip.detect_and_store_bans(None, blank)
            hit_ban2, _, _ = core_skip.detect_and_store_bans(None, blank)
            self.assertFalse(hit_ban2)
            self.assertEqual(ocr_called["n"], 1)

        # 2) 校验点击详情栏查名：装备区未知装备单击后弹出右侧详情栏（含「雪祀之衣 + 最大生命值+50% + 防御力+200」）
        #    -> 识别为坦装(tank) -> 点空白关闭详情 -> 自动穿装精准分流给近战前排「烈夏」而非远程脆皮「真理」！
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_dir = Path(tmpd)
            eq_before = np.full((720, 1280, 3), 25, dtype=np.uint8)
            pt4 = self.geo.equip_slot_point(4, 1280, 720, shop_expanded=True)
            for dx in range(-20, 20, 4):
                eq_before[pt4.y - 18 : pt4.y + 18, pt4.x + dx : pt4.x + dx + 2] = (240, 200, 30)
                eq_before[pt4.y - 18 : pt4.y + 18, pt4.x + dx + 2 : pt4.x + dx + 4] = (20, 20, 20)
            eq_detail = eq_before.copy()
            # 模拟点击装备后右侧弹出高亮详情栏（触发帧差分精准锁定详情 ROI）
            eq_detail[120:460, 920:1240] = (220, 220, 220)
            eq_after_wear = np.full((720, 1280, 3), 25, dtype=np.uint8)

            def fake_detail_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                # 仅在详情栏区域（右侧）返回装备名与坦装效果
                if rect.x + rect.w > 880 and rect.y < 480:
                    return [
                        OcrBox("雪祀之衣", 960, 160, 100, 26),
                        OcrBox("最大生命值+50%，防御力+200", 960, 220, 220, 22),
                    ]
                return []

            class _DetailEquipController(_FakeController):
                def post_click(self, x: int, y: int):
                    job = super().post_click(x, y)
                    # 点装备弹详情，点空白收起详情
                    if abs(x - pt4.x) < 25 and abs(y - pt4.y) < 25:
                        self.image = eq_detail
                    else:
                        self.image = eq_before
                    return job

                def post_swipe(self, x1: int, y1: int, x2: int, y2: int, dur: int):
                    job = super().post_swipe(x1, y1, x2, y2, dur)
                    self.image = eq_after_wear
                    return job

            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=tmp_dir / "p.png",
                control_path=tmp_dir / "mc.json",
            )
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_detail_ocr)
            # 场上站着高阶远程「真理」与低阶近战「烈夏」；坦装必须优先穿给近战前排「烈夏」！
            core.board_unit_records = {(1, 1): "真理", (3, 2): "烈夏"}
            d_ctrl = _DetailEquipController(eq_before)
            d_actor = NativeMaaActions(d_ctrl, self.geo, 1280, 720, prefer_hotkeys=False)
            d_brain = core._get_brain("teacher", "models/ursus.onnx")
            n_eq = core._auto_equip_remaining(
                None,
                d_ctrl,
                d_actor,
                d_brain,
                model_path="models/ursus.onnx",
                shop_expanded=True,
                dry_run=False,
                max_equips=2,
            )
            self.assertEqual(n_eq, 1)
            # 确认发生了「单击装备查详情 -> 点空白关闭详情」2 次点击，随后把坦装拖给了近战「烈夏」(3,2)！
            self.assertEqual(len(d_ctrl.clicks), 2)
            self.assertEqual(d_ctrl.clicks[0], (pt4.x, pt4.y))
            p_melee = self.geo.deploy_drag_target(3, 2, 1280, 720, shop_expanded=True)
            self.assertEqual((d_ctrl.swipes[0][2], d_ctrl.swipes[0][3]), (p_melee.x, p_melee.y))

    def test_v7_onnx_brain_tile_planning_and_v6_compat(self) -> None:
        """校验实机端 OnnxStrongholdBrain 无缝支持 V7 (1227/56) 逐格选位模型且 100% 向下兼容 V6 (879/28) 模型。"""
        from env import ACT_PLACE_START, V7_NUM_ACTIONS, V7_OBS_DIM, UnitInst

        class _FakeV7Session:
            def __init__(self) -> None:
                self.calls = 0

            def run(self, _outputs, inputs):
                self.calls += 1
                obs = inputs["obs"]
                mask = inputs["action_mask"]
                assert obs.shape == (1, V7_OBS_DIM)
                assert mask.shape == (1, V7_NUM_ACTIONS)
                # 对每个合法动作赋递减分数，确保确定性选出合法棋盘格
                logits = np.arange(V7_NUM_ACTIONS, 0, -1, dtype=np.float32)[None, :]
                return [logits, np.array([1.25], dtype=np.float32)]

        brain = OnnxStrongholdBrain(brain_mode="teacher", data_dir=self.data_dir)
        fake_sess = _FakeV7Session()
        brain.session = fake_sess
        brain.model_obs_dim = V7_OBS_DIM
        brain.model_num_actions = V7_NUM_ACTIONS
        brain.model_loaded_path = Path("ursus_v7_grid.onnx")
        brain._sync_env_v7_mode()
        self.assertTrue(brain.is_v7_tile_model)
        self.assertIn("V7逐格选位", brain.active_engine_name)

        melee_op = next(op for op in brain.env.catalog.operators.values() if op.is_melee and not op.is_healer and not op.is_diy)
        ranged_op = next(op for op in brain.env.catalog.operators.values() if (not op.is_melee) and (not op.is_healer) and not op.is_diy)
        brain.env.board = [UnitInst(spec=melee_op, elite=False), UnitInst(spec=ranged_op, elite=False)]
        brain.env.bench = []
        brain.set_map("m05")

        planned = brain.plan_board_deployment("blue_turtle")
        self.assertGreaterEqual(len(planned), 2)
        self.assertGreaterEqual(fake_sess.calls, 2)
        # 校验近战未站高台、全员落格在合法地图格内且影子环境无副作用复位
        self.assertFalse(brain.env.in_placement_phase)
        for pu in planned:
            tile = brain.env.map_data.tiles.get((pu.col, pu.row))
            self.assertIsNotNone(tile)
            if pu.unit.is_melee:
                self.assertFalse(tile.is_high)
            self.assertIn(pu.facing, ("right", "left", "up", "down"))
        self.assertEqual(OnnxStrongholdBrain.action_name(ACT_PLACE_START + 9), "摆位->(2,1)")

        # 校验现有 V6.5 / V6.4 模型 ursus_dream6.onnx / best.onnx 仍以 879/28 模式无缝加载推理
        for v6_name in ("ursus_dream6.onnx", "best.onnx"):
            v6_path = Path(self.data_dir).parent / "models" / v6_name
            if not v6_path.is_file():
                v6_path = Path(__file__).resolve().parent.parent / "models" / v6_name
            if v6_path.is_file():
                b6 = OnnxStrongholdBrain(brain_mode="onnx", model_path=v6_path, data_dir=self.data_dir)
                self.assertIsNotNone(b6.session)
                self.assertFalse(b6.is_v7_tile_model)
                self.assertEqual(b6.model_obs_dim, 879)
                self.assertEqual(b6.model_num_actions, 28)
                act6, _ = b6.predict_action()
                self.assertTrue(0 <= act6 < 28)

    def test_pure_rule_engine_live_and_web_ui_integration(self) -> None:
        """校验纯规则专家引擎（brain_mode='rule'）仍支持旧配置和无模型回退，界面不再展示旧入口。"""
        from agent.onnx_brain import ACT_BUY_START, ShopCard
        from web_ui import StrongholdWebController

        # 1) 纯规则通才模式：无需 ONNX 文件即可选策、买牌、摆阵
        b_gen = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        self.assertIsNone(b_gen.session)
        self.assertIn("RulePolicy(纯规则", b_gen.active_engine_name)
        self.assertIsNone(b_gen.focus_faction)
        sid, _ = b_gen.predict_opening_strategy(["band_lmlee", "band_amedic", "band_kjerag"])
        self.assertEqual(sid, "band_amedic")

        # 2) 纯规则专精模式：锁定萨尔贡时选策偏好沙洲梦魇，且遇 Ban/避开时自动降级通才不死锁
        b_sarg = OnnxStrongholdBrain(brain_mode="rule", focus_faction="萨尔贡", data_dir=self.data_dir)
        self.assertEqual(b_sarg.focus_faction, "萨尔贡")
        self.assertIn("专精·萨尔贡", b_sarg.active_engine_name)
        sid_s, _ = b_sarg.predict_opening_strategy(["band_sargon", "band_lmlee", "band_victoria"])
        self.assertEqual(sid_s, "band_sargon")

        # 若专精阵营被 Ban/避开，predict_action 自动把 env.focus_faction 临时降级为 None 避免死锁
        b_sarg.set_avoid_covenants(["萨尔贡", "阿戈尔"])
        sarg_op = next(op for op in b_sarg.env.catalog.operators.values() if op.core_covenants == ("萨尔贡",))
        ursus_op = next(op for op in b_sarg.env.catalog.operators.values() if op.core_covenants == ("乌萨斯",) and op.tier == 1)
        b_sarg.env.money = 8
        b_sarg.env.shop = [
            ShopCard(slot=0, kind="operator", name=sarg_op.name, tier=sarg_op.tier, price=2, op_spec=sarg_op),
            ShopCard(slot=1, kind="operator", name=ursus_op.name, tier=ursus_op.tier, price=2, op_spec=ursus_op),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(2, 6)]
        act_fb, _ = b_sarg.predict_action()
        self.assertNotEqual(act_fb, ACT_BUY_START + 0)
        self.assertIsNone(b_sarg.env.focus_faction)

        # 3) 校验控制器按 rule:乌萨斯 解析专精阵营并能在 dry_run 下零触控跑通完整休整步
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        card0 = self.geo.shop_card_rect(0, 1920, 1080)

        def fake_rule_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("回合 1 休整期", 640, 20, 220, 40)]
            if rect.y < 200 and rect.x > 1400:
                return [OcrBox("准备就绪", 1720, 110, 120, 40)]
            if rect.y > 500 and rect.x > 1400 and rect.h < 100:
                return [OcrBox("6", 1800, 815, 30, 30)]
            if rect.y > 500 and rect.x > 1400 and rect.h > 180:
                return [OcrBox("冻结", 1580, 700, 60, 30), OcrBox("剩余可放置角色: 2", 1600, 620, 200, 30)]
            if rect.x > 1500 and rect.y > 900:
                return [OcrBox("收起", 1780, 990, 60, 30)]
            return [
                OcrBox("LEVEL", 180, 840, 80, 30),
                OcrBox("I", 195, 880, 40, 30),
                OcrBox("5", 200, 810, 30, 28),
                OcrBox("烈夏", card0.x + 20, card0.y + 40, 80, 30),
            ]

        import tempfile

        with tempfile.TemporaryDirectory() as tmpd:
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "rule_preview.png")
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_rule_ocr)
            ctrl_dry = _FakeController(img)
            res = core.execute_rest_turn(
                None,
                ctrl_dry,
                {"brain": "rule", "model_path": "rule:乌萨斯", "focus_faction": "乌萨斯", "dry_run": True, "auto_ready": False},
            )
            self.assertEqual(len(ctrl_dry.clicks), 0)
            self.assertGreater(res["gestures"], 0)
            self.assertEqual(core._infer_model_focus_faction("rule:炎"), "炎")

        # 4) 校验 Web 和 MFA 不再提供旧入口，保留 Astra 和奈奈共用的阵营选择
        wctrl = StrongholdWebController()
        html = workbench_sources(wctrl.ui_dir)
        self.assertNotIn('value="rule"', html)
        self.assertIn("selRuleFocus", html)
        self.assertNotIn("纯规则专家引擎", html)
        iface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        brain_cases = [c["name"] for c in iface["option"]["决策大脑"]["cases"]]
        self.assertFalse(any("纯规则专家引擎" in name for name in brain_cases))

    def test_live_bugfix_upgrade_equip_swap_guards(self) -> None:
        """校验实机 4 类保护修复：升本费纠偏与封锁、非晋升 0 金兜底、影子删卡、护奶同定位换人、装备区干员误判过滤。"""
        import tempfile
        from agent.onnx_brain import ACT_UPGRADE
        from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading
        from env import UnitInst

        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)

        # 1) 升本费纠偏：同回合同本突然跳低 >= 4 金或 upgrade_pending 时保留缓存值；换回合可正常更新
        st_r9 = LiveScreenState(
            width=1280, height=720, is_rest_phase=True, shop_expanded=True,
            round_num=9, money=6, level=3, upgrade_cost=9, refresh_cost=1,
        )
        brain.sync_live_state(st_r9)
        self.assertEqual(brain.env.upgrade_cost, 9)

        st_r9_glitch = LiveScreenState(
            width=1280, height=720, is_rest_phase=True, shop_expanded=True,
            round_num=9, money=6, level=3, upgrade_cost=0, refresh_cost=1,
        )
        brain.sync_live_state(st_r9_glitch)
        self.assertEqual(brain.env.upgrade_cost, 9)

        st_r9_pending = LiveScreenState(
            width=1280, height=720, is_rest_phase=True, shop_expanded=True,
            round_num=9, money=6, level=3, upgrade_cost=0, refresh_cost=1, upgrade_pending=True,
        )
        brain.sync_live_state(st_r9_pending)
        self.assertEqual(brain.env.upgrade_cost, 9)

        st_r10 = LiveScreenState(
            width=1280, height=720, is_rest_phase=True, shop_expanded=True,
            round_num=10, money=12, level=3, upgrade_cost=8, refresh_cost=1,
        )
        brain.sync_live_state(st_r10)
        self.assertEqual(brain.env.upgrade_cost, 8)

        # 2) 升本封锁：本回合封锁后即使升本费=0 也不选 ACT_UPGRADE；推进到下一回合自动解除封锁
        brain.env.money = 20
        brain.env.upgrade_cost = 0
        brain.block_upgrade_this_round()
        act_blk, _ = brain.predict_action()
        self.assertNotEqual(act_blk, ACT_UPGRADE)
        brain.env.round_num = 11
        self.assertNotEqual(brain.upgrade_blocked_round, brain.env.round_num)

        # 3) 非晋升状态下 OCR 读出 0 金自动回退官方真实定价（1 阶=2 金）
        op_t1 = next(op for op in brain.env.catalog.operators.values() if op.tier == 1)
        st_zero_p = LiveScreenState(
            width=1280, height=720, is_rest_phase=True, shop_expanded=True,
            in_promo_pick=False, round_num=2, money=6, level=1, upgrade_cost=4, refresh_cost=1,
            shop_cards={0: ShopSlotReading(slot=0, name=op_t1.name, kind="operator", price=0)},
        )
        brain.sync_live_state(st_zero_p)
        self.assertEqual(brain.env.shop[0].price, 2)

        # 4) remove_shadow_unit：换人卖人后同步清理影子环境，防止后续搜卡误判
        guiyan_spec = brain.env.catalog.operators["瑰盐"]
        brain.env.board.append(UnitInst(spec=guiyan_spec, elite=False))
        self.assertTrue(brain.remove_shadow_unit("瑰盐"))
        self.assertFalse(any(u.spec.name == "瑰盐" for u in brain.env._all_units()))

        # 5) _pick_swap_pair：严禁拆掉场上唯一医疗，且严格遵循同定位替换（近战换近战 / 远程换远程）
        core = StrongholdAgentController(data_dir=self.data_dir)
        xingji_spec = brain.env.catalog.operators["星极"]
        yezong_spec = brain.env.catalog.operators["野鬃"]
        self.assertTrue(xingji_spec.is_melee and yezong_spec.is_melee)
        self.assertTrue(guiyan_spec.is_healer and not guiyan_spec.is_melee)
        core.board_unit_records = {(2, 2): "瑰盐", (0, 3): "野鬃", (1, 1): "真理"}
        core.live_bench_slots = [(9, "星极")]
        pair = core._pick_swap_pair(brain, None, set(), [], True)
        self.assertIsNotNone(pair)
        assert pair is not None
        in_slot, in_name, _in_sc, _out_cell, out_name, _out_sc = pair
        self.assertEqual(in_slot, 9)
        self.assertEqual(in_name, "星极")
        self.assertNotEqual(out_name, "瑰盐")
        self.assertEqual(
            brain.env.catalog.operators[in_name].is_melee,
            brain.env.catalog.operators[out_name].is_melee,
        )

        # 补充验证：远程高阶输出（鸿雪）替换远程时，即使瑰盐是场上最低分医疗也绝不能卖，必须换同为远程输出的真理！
        hongxue_spec = brain.env.catalog.operators["鸿雪"]
        self.assertFalse(hongxue_spec.is_melee or hongxue_spec.is_healer)
        core.live_bench_slots = [(8, "鸿雪")]
        pair_ranged = core._pick_swap_pair(brain, None, set(), [], True)
        self.assertIsNotNone(pair_ranged)
        assert pair_ranged is not None
        self.assertEqual(pair_ranged[1], "鸿雪")
        self.assertEqual(pair_ranged[4], "真理")
        self.assertNotEqual(pair_ranged[4], "瑰盐")

        # 6) 装备区误判过滤：详情栏读到干员时直接跳过并截留标定图，绝不触发穿装拖拽
        with tempfile.TemporaryDirectory() as tmpd:
            img = np.full((720, 1280, 3), 30, dtype=np.uint8)
            core_eq = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "eq_prev.png")
            core_eq.board_unit_records = {(1, 1): "真理"}
            core_eq.vision.detect_occupied_equip_slots = lambda *a, **k: [2]  # type: ignore[method-assign]
            core_eq.inspect_point_via_detail = (  # type: ignore[method-assign]
                lambda *a, **k: DetailPanelReading(name="瑰盐", kind="operator", confidence=1.0)
            )
            ctrl_eq = _FakeController(img)
            actor_eq = NativeMaaActions(ctrl_eq, self.geo, 1280, 720, prefer_hotkeys=False)
            cnt_eq = core_eq._auto_equip_remaining(
                None,
                ctrl_eq,
                actor_eq,
                brain,
                model_path="rule:auto",
                shop_expanded=True,
                dry_run=False,
                force=True,
            )
            self.assertEqual(cnt_eq, 0)
            self.assertEqual(len(ctrl_eq.swipes), 0)
            self.assertTrue(any(Path(tmpd).glob("equip_calib_*.png")))

    def test_auto_next_match_flow(self) -> None:
        """校验结算清空状态、自动开局模板/兜底点击，以及纯图标策略页逐次选格兜底逻辑。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpd:
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "flow_prev.png")
            core.vision = StrongholdVision(
                self.geo,
                self.data_dir,
                ocr_fn=lambda _im, _rect: [OcrBox("模拟中断", 100, 200, 200, 60)],
            )
            brain = core._get_brain("rule", "")
            core._last_turn_round = 11
            core.match_banned_core = {"乌萨斯"}
            core.match_strategy_id = "band_pith"
            core.occupied_board_cells.add((1, 1))
            brain._last_synced_round = 11
            brain.upgrade_blocked_round = 11

            ctrl = _FakeController(img)
            res1 = core.execute_match_flow(
                None,
                ctrl,
                {"step": "settlement", "label": "返回主页"},
                box=(964, 590, 294, 130),
            )
            self.assertTrue(res1["clicked"])
            self.assertEqual(ctrl.clicks, [(1111, 655)])
            self.assertEqual(core._matches_finished, 1)
            self.assertEqual(core._match_results, ["模拟中断"])
            self.assertEqual(core._last_turn_round, 0)
            self.assertEqual(core.match_banned_core, set())
            self.assertIsNone(core.match_strategy_id)
            self.assertEqual(len(core.occupied_board_cells), 0)
            self.assertEqual(brain._last_synced_round, 1)
            self.assertIsNone(brain.upgrade_blocked_round)
            self.assertEqual(brain.env.banned_core, set())

            # 同一结算界面若动画未退出再次命中，只补点不重复记战绩
            core.execute_match_flow(
                None,
                ctrl,
                {"step": "settlement", "label": "返回主页"},
                box=(964, 590, 294, 130),
            )
            self.assertEqual(len(ctrl.clicks), 2)
            self.assertEqual(core._matches_finished, 1)

            # 结算动画尚未退出时，不能用旧坐标盲点。回到首页后按当前文字位置点独立模拟。
            self.assertFalse(core.execute_match_flow(None, ctrl, {"step": "enter_solo"})["clicked"])
            self.assertEqual(len(ctrl.clicks), 2)
            core.vision._custom_ocr_fn = lambda _im, _rect: [
                OcrBox("极速模拟", 819, 650, 136, 36), OcrBox("独立模拟", 1104, 650, 136, 36),
            ]
            core.execute_match_flow(None, ctrl, {"step": "enter_solo"}, box=(757, 615, 66, 70))
            self.assertEqual(ctrl.clicks[-1], (1172, 668))
            core.vision._custom_ocr_fn = lambda _im, _rect: [
                OcrBox("开始模拟", 1080, 640, 146, 36), OcrBox("规程等级14", 20, 674, 100, 30),
            ]
            core.execute_match_flow(None, ctrl, {"step": "start_sim"})
            self.assertEqual(ctrl.clicks[-1], (1153, 658))

            # 纯图标策略页：第 1 次点首格+确认 -> 第 2 次只确认 -> 第 3 次起换格+确认 -> 无门控不命中
            core2 = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "strat_prev.png")
            core2.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=lambda _im, _rect: [])
            c2 = _FakeController(img)

            core2.execute_pick_strategy(
                None,
                c2,
                {"brain": "rule", "model_path": "", "dry_run": False},
                fallback_box=(946, 572, 271, 148),
            )
            self.assertEqual(c2.clicks, [(1000, 387), (1081, 646)])

            prev_len = len(c2.clicks)
            core2.execute_pick_strategy(
                None,
                c2,
                {"brain": "rule", "model_path": "", "dry_run": False},
                fallback_box=(946, 572, 271, 148),
            )
            self.assertEqual(len(c2.clicks) - prev_len, 1)
            self.assertEqual(c2.clicks[-1], (1081, 646))

            prev_len = len(c2.clicks)
            core2.execute_pick_strategy(
                None,
                c2,
                {"brain": "rule", "model_path": "", "dry_run": False},
                fallback_box=(946, 572, 271, 148),
            )
            self.assertEqual(len(c2.clicks) - prev_len, 2)
            self.assertEqual(c2.clicks[-2:], [(860, 387), (1081, 646)])

            prev_len = len(c2.clicks)
            res_no_fb = core2.execute_pick_strategy(
                None,
                c2,
                {"brain": "rule", "model_path": "", "dry_run": False},
            )
            self.assertEqual(res_no_fb.get("reason"), "not_strategy_page")
            self.assertEqual(len(c2.clicks), prev_len)

    def test_pair_recall_and_boss_push(self) -> None:
        """校验低本未合精锐对子撤回整备区、首领回合判定及 boss_push 全员前压移位。"""
        from types import SimpleNamespace
        from combat_sim import TacticalPlacer
        from env import UnitInst

        core = StrongholdAgentController(data_dir=self.data_dir)
        self.assertEqual(core._posture_for_round(13), "blue_turtle")
        self.assertEqual(core._posture_for_round(14), "boss_push")
        self.assertEqual(core._posture_for_round(15), "boss_push")
        self.assertEqual(core._posture_for_round(None), "blue_turtle")

        # 2) 前压阵型相比蓝门龟缩整体更靠前（平均 dist_to_blue 更大）且 6 人全部落位
        brain = core._get_brain("rule", "")
        melee_ops = [s for s in brain.env.catalog.operators.values() if s.is_melee and not s.is_healer][:3]
        ranged_ops = [s for s in brain.env.catalog.operators.values() if (not s.is_melee) and not s.is_healer][:2]
        healer_ops = [s for s in brain.env.catalog.operators.values() if s.is_healer][:1]
        specs = [UnitInst(spec=s, elite=False).to_combat_spec() for s in (melee_ops + ranged_ops + healer_ops)]
        self.assertEqual(len(specs), 6)

        pl_boss = TacticalPlacer.place(brain.env.map_data, specs, posture="boss_push", has_flying=False)
        pl_turtle = TacticalPlacer.place(brain.env.map_data, specs, posture="blue_turtle", has_flying=False)
        self.assertEqual(len(pl_boss.placed), 6)
        self.assertEqual(len(pl_turtle.placed), 6)
        avg_boss = sum(brain.env.map_data.tiles[(p.col, p.row)].dist_to_blue for p in pl_boss.placed) / 6.0
        avg_turtle = sum(brain.env.map_data.tiles[(p.col, p.row)].dist_to_blue for p in pl_turtle.placed) / 6.0
        self.assertGreater(avg_boss, avg_turtle)

        # 3) 对子判定与整备空位选择
        core.board_unit_records = {(1, 1): "野鬃", (2, 1): "野鬃", (3, 3): "瑰盐"}
        self.assertTrue(core._is_unmerged_pair(brain, "野鬃"))
        self.assertFalse(core._is_unmerged_pair(brain, "瑰盐"))
        self.assertEqual(core._pick_free_bench_slot([0, 1, 2, 9]), 3)
        self.assertIsNone(core._pick_free_bench_slot(list(range(10))))

        # 4) _try_recall_pair 三种情况：有空位撤回成功 / 整备满 / 复扫未出现新槽位
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        ctrl = _FakeTouchController(img)
        actor = NativeMaaActions(ctrl, self.geo, 1280, 720, prefer_hotkeys=False)

        slot_ok, _exp, occ_ok = core._try_recall_pair(
            actor,
            brain,
            (1, 1),
            "野鬃",
            [0, 1, 2, 9],
            shop_expanded=True,
            dry_run=False,
            rescan_fn=lambda *a, **k: (True, [0, 1, 2, 9, 3]),
        )
        self.assertEqual(slot_ok, 3)
        self.assertEqual(occ_ok, [0, 1, 2, 9, 3])
        gestures_before = len(ctrl.downs) + len(ctrl.swipes)
        self.assertGreaterEqual(gestures_before, 1)

        slot_full, _exp2, _occ2 = core._try_recall_pair(
            actor,
            brain,
            (1, 1),
            "野鬃",
            list(range(10)),
            shop_expanded=True,
            dry_run=False,
            rescan_fn=lambda *a, **k: (True, list(range(10))),
        )
        self.assertIsNone(slot_full)
        self.assertEqual(len(ctrl.downs) + len(ctrl.swipes), gestures_before)

        slot_miss, _exp3, occ_miss = core._try_recall_pair(
            actor,
            brain,
            (1, 1),
            "野鬃",
            [0, 1, 2, 9],
            shop_expanded=True,
            dry_run=False,
            rescan_fn=lambda *a, **k: (True, [0, 1, 2, 9]),
        )
        self.assertIsNone(slot_miss)
        self.assertEqual(occ_miss, [0, 1, 2, 9])

        # 5) _boss_reposition (dry_run)
        core3 = StrongholdAgentController(data_dir=self.data_dir)
        core3.board_unit_records = {(0, 1): "野鬃"}
        core3.occupied_board_cells = {(0, 1)}
        planned_dummy = (SimpleNamespace(unit=SimpleNamespace(name="野鬃"), col=5, row=1, facing="left"),)
        actor_dry = NativeMaaActions(ctrl, self.geo, 1280, 720, dry_run=True, prefer_hotkeys=False)
        moves, _exp_out = core3._boss_reposition(actor_dry, brain, planned_dummy, shop_expanded=True, dry_run=True)
        self.assertEqual(moves, 1)
        self.assertEqual(core3.board_unit_records, {(5, 1): "野鬃"})

    def test_v7_real_model_locked_board_boss_push_and_waste_rescue(self) -> None:
        """校验真实 V7 ursus_v7_grid.onnx 的跨回合占位锁定、R14–R15 boss_push 与回合末尾款/未穿装备防浪费兜底。"""
        from agent.onnx_brain import ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_UPGRADE, OnnxStrongholdBrain
        from env import ACT_BUY_START, ACT_END_BALANCED, EquipInst, ShopCard, UnitInst

        model_path = ROOT / "models" / "ursus_v7_grid.onnx"
        if not model_path.is_file():
            self.skipTest("尚未拉回 ursus_v7_grid.onnx")

        brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=model_path, data_dir=self.data_dir)
        self.assertTrue(brain.is_v7_tile_model)
        self.assertIn(brain.model_obs_dim, (1227, 2119))
        self.assertEqual(brain.model_num_actions, 56)

        # 1) 验证 locked_board：已上场干员在合法格 (2,3) 与 (1,1) 时必须保持原格不变，只为未落位干员选新格
        brain.set_map("m05")
        zheya = brain.env.catalog.operators["折桠"]
        liexia = brain.env.catalog.operators["烈夏"]
        weiyi = brain.env.catalog.operators["维伊"]
        brain.env.board = [
            UnitInst(spec=zheya, elite=True),
            UnitInst(spec=liexia, elite=True),
            UnitInst(spec=weiyi, elite=False),
        ]
        brain.env.bench = []
        locked = {(2, 3): "折桠", (1, 1): "维伊"}
        planned = brain.plan_board_deployment("blue_turtle", locked_board=locked)
        by_name = {p.unit.name: (p.col, p.row) for p in planned}
        self.assertEqual(by_name.get("折桠"), (2, 3))
        self.assertEqual(by_name.get("维伊"), (1, 1))
        self.assertIn("烈夏", by_name)
        self.assertNotIn(by_name["烈夏"], {(2, 3), (1, 1)})
        self.assertFalse(brain.env.in_placement_phase)

        # 2) 验证 R14–R15 boss_push 在 V7 模型下同样会切换全员前压阵型（而非返回蓝门龟缩）
        pl_boss = brain.plan_board_deployment("boss_push")
        avg_boss = sum(brain.env.map_data.tiles[(p.col, p.row)].dist_to_blue for p in pl_boss) / max(1, len(pl_boss))
        avg_locked = sum(brain.env.map_data.tiles[(p.col, p.row)].dist_to_blue for p in planned) / max(1, len(planned))
        self.assertGreaterEqual(avg_boss, avg_locked)

        # 3) 验证回合末尾款/未穿装备防浪费兜底（_rescue_end_of_round_waste）
        brain.env._saved_shop_before_promo = None
        brain.env.strategy_id = "band_amiya"
        brain.env.round_num = 10
        brain.env.level = 4
        brain.env.upgrade_cost = 3
        brain.env.money = 5
        brain.env.equip_bag = [EquipInst(spec=next(iter(brain.env.catalog.equipments.values())), elite=False)]
        mask = brain.env.action_mask()
        rescued_eq = brain._rescue_end_of_round_waste(mask)
        self.assertIn(rescued_eq, (ACT_EQUIP_DPS, ACT_EQUIP_TANK))

        brain.env.equip_bag = []
        brain.env.shop = [
            ShopCard(slot=0, kind="operator", name="折桠", tier=1, price=2, op_spec=zheya, bought=False)
            for _ in range(1)
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        # 先无待买三合一卡且有低费升本，兜底优先升本冲 5 本；有盟约之币时优先买正期望神器
        brain.env.shop[0] = ShopCard(
            slot=0,
            kind="equipment",
            name="盟约之币",
            tier=1,
            price=1,
            eq_spec=brain.env.catalog.equipments["盟约之币"],
            bought=False,
        )
        mask2 = brain.env.action_mask()
        self.assertEqual(brain._rescue_end_of_round_waste(mask2), ACT_BUY_START + 0)
        brain.env.shop[0].bought = True
        mask3 = brain.env.action_mask()
        # 仅 3 人时防裸升不触发；满 4 人后自动触发余钱冲本
        self.assertIsNone(brain._rescue_end_of_round_waste(mask3))
        aoerjia = brain.env.catalog.operators["奥尔佳"]
        brain.env.board.append(UnitInst(spec=aoerjia, elite=False))
        mask4 = brain.env.action_mask()
        self.assertEqual(brain._rescue_end_of_round_waste(mask4), ACT_UPGRADE)

    def test_ai_memory_snapshot_and_web_visualizer(self) -> None:
        """校验实机 AI 记忆与识别快照落盘、自检刷新、Web API 暴露 (/api/status & /api/ai-memory) 及前端透视节点。"""
        import tempfile
        import threading
        import urllib.request

        from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading
        from env import EquipInst, ShopCard, UnitInst
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_path = Path(tmpd)
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=tmp_path / "prev.png",
            )
            brain = core._get_brain("rule", "")
            brain.set_map("m04")
            core.match_map_id = "m04"
            core.match_banned_core = {"谢拉格"}
            brain.set_banned_covenants({"谢拉格"})
            brain.set_avoid_covenants(["阿戈尔"])
            core.match_strategy_id = "band_amiya"
            brain.set_strategy("band_amiya")

            aegir_op = next(op for op in brain.env.catalog.operators.values() if op.core_covenants == ("阿戈尔",))
            ursus_op = brain.env.catalog.operators["折桠"]
            melee_op = brain.env.catalog.operators["烈夏"]
            heal_op = brain.env.catalog.operators["瑰盐"]

            brain.env.board = [
                UnitInst(spec=ursus_op, elite=True),
                UnitInst(spec=melee_op, elite=False),
            ]
            brain.env.bench = [UnitInst(spec=heal_op, elite=False)]
            first_eq = next(iter(brain.env.catalog.equipments.values()))
            brain.env.equip_bag = [EquipInst(spec=first_eq, elite=False)]
            brain.env.layers["乌萨斯"] = 36
            brain.env.shop = [
                ShopCard(slot=0, kind="operator", name=aegir_op.name, tier=aegir_op.tier, price=aegir_op.tier, op_spec=aegir_op),
                ShopCard(slot=1, kind="operator", name=ursus_op.name, tier=ursus_op.tier, price=2, op_spec=ursus_op),
            ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(2, 6)]

            core._last_live_state = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                is_ready=False,
                shop_expanded=True,
                round_num=7,
                money=9,
                level=4,
                upgrade_cost=6,
                remaining_deploy=3,
                shop_cards={
                    0: ShopSlotReading(slot=0, name=aegir_op.name, kind="operator", price=3, confidence=0.95),
                    1: ShopSlotReading(slot=1, name=ursus_op.name, kind="operator", price=2, confidence=0.91),
                },
                uncertain_shop_slots=[1],
            )
            core.board_unit_records = {(1, 1): "折桠", (3, 2): "烈夏"}
            core.occupied_board_cells = {(1, 1), (3, 2), (2, 1)}  # (2,1) 为仅有占位但未知姓名的棋盘格
            core.live_bench_slots = [(9, "瑰盐")]
            core._last_detected_bench_occ = [9, 8]  # #8 为视觉有人但未记名
            core._last_detected_equip_occ = [4, 2]
            core._inspected_equip_cache = {
                4: DetailPanelReading(name="维式重锤", kind="equipment", confidence=0.96, equip_role="tank"),
                2: DetailPanelReading(name="烈夏", kind="operator", confidence=0.92, equip_role="any"),
            }
            core._last_planned_units = brain.plan_board_deployment("blue_turtle")

            self.assertTrue(core._save_ai_memory_snapshot(phase="单测快照", min_interval=0.0))
            state_file = tmp_path / "ai_memory_state.json"
            self.assertTrue(state_file.is_file())
            snap = json.loads(state_file.read_text(encoding="utf-8"))

            self.assertEqual(snap["phase"], "单测快照")
            self.assertEqual(snap["match"]["map_id"], "m04")
            self.assertEqual(snap["match"]["strategy_id"], "band_amiya")
            self.assertEqual(len(snap["board"]["cells"]), 28)
            self.assertEqual(snap["board"]["live_count"], 3)
            self.assertEqual(snap["board"]["named_count"], 2)
            for cell in snap["board"]["cells"]:
                self.assertTrue(0.0 < cell["norm_x"] < 1.0)
                self.assertTrue(0.0 < cell["norm_y"] < 1.0)
            anon_cell = next(c for c in snap["board"]["cells"] if c["col"] == 2 and c["row"] == 1)
            self.assertTrue(anon_cell["live_occupied"])
            self.assertEqual(anon_cell["live_unit"], "")
            self.assertTrue(any(c["special"] == "infection" for c in snap["board"]["cells"]))

            self.assertTrue(snap["shop"][0]["avoid_blocked"])
            self.assertTrue(snap["shop"][1]["uncertain"])
            self.assertEqual(snap["equip_slots"][4]["inspected_name"], "维式重锤")
            self.assertEqual(snap["equip_slots"][4]["equip_role"], "tank")
            self.assertEqual(snap["equip_slots"][2]["inspected_kind"], "operator")
            self.assertEqual(snap["bench_slots"][9]["tracked_name"], "瑰盐")
            self.assertTrue(snap["bench_slots"][8]["visual_occupied"])
            self.assertEqual(snap["bench_slots"][8]["tracked_name"], "")
            ursus_cov = next((c for c in snap["shadow"]["covenants"] if c["name"] == "乌萨斯"), None)
            self.assertIsNotNone(ursus_cov)
            self.assertEqual(ursus_cov["layers"], 36)

            # 校验 Web 控制器与 /api/status / /api/ai-memory 接口暴露
            wctrl = StrongholdWebController()
            wctrl.ai_state_file = state_file
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                port = srv.server_address[1]
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ai-memory", timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    mem_api = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(mem_api["match"]["map_id"], "m04")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status?since=0", timeout=3.0) as resp2:
                    self.assertEqual(resp2.status, 200)
                    st_api = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(st_api["ai_memory"]["board"]["live_count"], 3)
            finally:
                srv.shutdown()
                srv.server_close()

            # 校验 run_screen_self_check 会自动刷新并落盘快照
            core2 = StrongholdAgentController(data_dir=self.data_dir, preview_path=tmp_path / "selfchk.png")
            core2.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=lambda _im, _rect: [])
            img_chk = np.zeros((720, 1280, 3), dtype=np.uint8)
            rep = core2.run_screen_self_check(None, img_chk)
            self.assertEqual(rep["resolution"], "1280x720")
            self.assertTrue((tmp_path / "ai_memory_state.json").is_file())
            snap_chk = json.loads((tmp_path / "ai_memory_state.json").read_text(encoding="utf-8"))
            self.assertEqual(snap_chk["phase"], "画面自检")

            # 校验前端页面关键可视化节点与防删除线规范（无裸半角波浪号）
            html = workbench_sources(ROOT / "ui")
            self.assertIn("shotOverlay", html)
            self.assertNotIn("memBoardGrid", html)
            self.assertIn("currentRoster", html)
            self.assertIn("memShadowBox", html)
            self.assertIn("memShopGrid", html)
            self.assertIn("memEquipGrid", html)
            self.assertIn("memBenchGrid", html)
            self.assertIn("cleanCache", html)
            self.assertNotIn("~", html)

    def test_auto_and_manual_cache_cleanup(self) -> None:
        """校验自动限额清理、深度一键清理、用户配置保护及 Web API (/api/clean-cache & cache_mb)。"""
        import os
        import tempfile
        import threading
        import urllib.request

        from agent.main import cleanup_debug_cache
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as tmpd:
            ws = Path(tmpd)
            dbg = ws / "stronghold_maa" / "debug"
            err_dir = dbg / "on_error"
            err_dir.mkdir(parents=True, exist_ok=True)
            pycache_dir = ws / "stronghold_rl_ai" / "__pycache__"
            pycache_dir.mkdir(parents=True, exist_ok=True)
            (pycache_dir / "env.cpython-314.pyc").write_bytes(b"pycdata")

            # 受保护文件
            (dbg / "manual_control.json").write_text('{"paused": false}', encoding="utf-8")
            (dbg / "last_self_check.png").write_bytes(b"preview")
            (dbg / "ai_memory_state.json").write_text("{}", encoding="utf-8")
            (dbg / "maafw.tmp.123.json").write_text("tmp", encoding="utf-8")

            # 3 个轮转备份日志（按修改时间区分新旧）与 1 个超限大日志
            for idx, mtime in enumerate((1000, 2000, 3000)):
                p = dbg / f"maafw.bak.{idx}.log"
                p.write_bytes(b"x" * 200)
                os.utime(p, (mtime, mtime))

            # 10 张报错截图 + 10 张标定图
            for idx in range(10):
                ep = err_dir / f"err_{idx:02d}.png"
                ep.write_bytes(b"e" * 100)
                os.utime(ep, (1000 + idx, 1000 + idx))
                cp = dbg / f"equip_calib_{idx:02d}.png"
                cp.write_bytes(b"c" * 100)
                os.utime(cp, (1000 + idx, 1000 + idx))

            # 1) 自动限额清理：保留最新 1 份不超限 bak 日志与各 8 张诊断图，并保留受保护文件
            res_auto = cleanup_debug_cache(dbg, max_bak_logs=1, max_diag_images=8, max_log_mb=1.0, clear_all=False)
            self.assertGreater(res_auto["removed_files"], 0)
            self.assertFalse((dbg / "maafw.tmp.123.json").is_file())
            self.assertEqual([p.name for p in dbg.glob("maafw.bak.*.log")], ["maafw.bak.2.log"])
            self.assertEqual(len(list(err_dir.glob("*.png"))), 8)
            self.assertEqual(len(list(dbg.glob("equip_calib_*.png"))), 8)
            self.assertTrue((dbg / "manual_control.json").is_file())
            self.assertTrue((dbg / "last_self_check.png").is_file())
            self.assertTrue((dbg / "ai_memory_state.json").is_file())

            # 2) 超限阈值测试（max_log_mb=0.0001）：超过 ~104B 的 bak 日志也一并清理
            res_oversize = cleanup_debug_cache(dbg, max_bak_logs=1, max_diag_images=8, max_log_mb=0.0001, clear_all=False)
            self.assertGreater(res_oversize["removed_files"], 0)
            self.assertEqual(list(dbg.glob("maafw.bak.*.log")), [])

            # 3) 深度一键清理：清空所有诊断图与 __pycache__，仍严密保护 manual_control.json
            res_deep = cleanup_debug_cache(dbg, clear_all=True, remove_pycache=True, workspace_dir=ws)
            self.assertGreater(res_deep["removed_files"], 0)
            self.assertFalse(err_dir.exists())
            self.assertEqual(list(dbg.glob("equip_calib_*.png")), [])
            self.assertFalse(pycache_dir.exists())
            self.assertTrue((dbg / "manual_control.json").is_file())

            # 4) Web API /api/clean-cache 与 /api/status.cache_mb 验证
            wctrl = StrongholdWebController(root_dir=ws / "stronghold_maa")
            (dbg / "maafw.bak.999.log").write_bytes(b"z" * 4096)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                port = srv.server_address[1]
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/clean-cache", data=b"{}", method="POST")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    cleaned = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(cleaned["ok"])
                self.assertFalse((dbg / "maafw.bak.999.log").is_file())
                self.assertTrue((dbg / "manual_control.json").is_file())
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status?since=0", timeout=3.0) as resp2:
                    st_api = json.loads(resp2.read().decode("utf-8"))
                self.assertIn("cache_mb", st_api)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_defender_avoids_sealed_ground_and_unlocks_to_route(self) -> None:
        """校验实机端重装/3阻挡干员候选格严格避开封锁地面格优先路径阻挡格，且 V7 locked_board 会释放误站封锁格的重装。"""
        from types import SimpleNamespace
        from env import V7_NUM_ACTIONS, V7_OBS_DIM, UnitInst

        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        sealed_map = next(
            m
            for m in brain.env.catalog.maps.values()
            if any(t.is_sealed_ground for t in m.tiles.values()) and len(m.ground_route_tiles) >= 4
        )
        brain.set_map(sealed_map.map_id)
        sealed_tile = next(t for t in sealed_map.tiles.values() if t.is_sealed_ground)

        defender_op = next(
            op
            for op in brain.env.catalog.operators.values()
            if op.profession == "重装" and op.n_block >= 3 and not op.is_diy
        )
        duelist_def = brain.env.catalog.operators.get("森蚺")

        # 1) _build_unit_candidate_cells：即使 preferred_cell 与 planned 均指向封锁地面格，重装也必须跳过并优先返回路径阻挡格
        planned_on_sealed = (
            SimpleNamespace(
                unit=SimpleNamespace(name=defender_op.name, is_melee=True),
                col=sealed_tile.col,
                row=sealed_tile.row,
                facing="right",
                is_sealed_ground=True,
            ),
        )
        cands_def = StrongholdAgentController._build_unit_candidate_cells(
            brain,
            defender_op.name,
            planned_on_sealed,
            set(),
            [(sealed_tile.col, sealed_tile.row, "right")],
            preferred_cell=(sealed_tile.col, sealed_tile.row),
            prioritize_preferred=True,
        )
        self.assertGreaterEqual(len(cands_def), 4)
        for c, r, _f in cands_def:
            t = sealed_map.tiles[(c, r)]
            self.assertFalse(t.is_sealed_ground, f"重装在路径格充裕时不应优先选封锁格 ({c},{r})")
            self.assertTrue(t.on_route)

        if duelist_def is not None:
            cands_duel = StrongholdAgentController._build_unit_candidate_cells(
                brain,
                duelist_def.name,
                planned_on_sealed,
                set(),
                [],
                preferred_cell=(sealed_tile.col, sealed_tile.row),
                prioritize_preferred=True,
            )
            self.assertTrue(all(not sealed_map.tiles[(c, r)].is_sealed_ground for c, r, _ in cands_duel))

        # 当全场所有非封锁地面格均已被占满时，重装才允许以封锁地面格作为最后合法兜底
        all_non_sealed_ground = {
            (c, r)
            for (c, r), t in sealed_map.tiles.items()
            if (not t.is_high) and (not t.is_sealed_ground)
        }
        cands_full = StrongholdAgentController._build_unit_candidate_cells(
            brain,
            defender_op.name,
            (),
            all_non_sealed_ground,
            [],
            preferred_cell=(sealed_tile.col, sealed_tile.row),
            prioritize_preferred=True,
        )
        self.assertTrue(cands_full)
        fc, fr, _ = cands_full[0]
        self.assertTrue(sealed_map.tiles[(fc, fr)].is_sealed_ground)

        # 2) V7 _plan_v7_model_tiles：locked_board 中误站封锁格的重装在有空余路径格时必须解除锁定并移回路径格
        sealed_act = 28 + sealed_tile.row * 7 + sealed_tile.col

        class _ForceSealedV7Session:
            def run(self, _outputs, inputs):
                obs = inputs["obs"]
                mask = inputs["action_mask"]
                assert obs.shape == (1, V7_OBS_DIM)
                assert mask.shape == (1, V7_NUM_ACTIONS)
                logits = np.zeros((1, V7_NUM_ACTIONS), dtype=np.float32)
                logits[0, sealed_act] = 100.0
                return [logits, np.array([1.0], dtype=np.float32)]

        v7_brain = OnnxStrongholdBrain(brain_mode="teacher", data_dir=self.data_dir)
        v7_brain.session = _ForceSealedV7Session()
        v7_brain.model_obs_dim = V7_OBS_DIM
        v7_brain.model_num_actions = V7_NUM_ACTIONS
        v7_brain.model_loaded_path = Path("ursus_v7_grid.onnx")
        v7_brain._sync_env_v7_mode()
        v7_brain.set_map(sealed_map.map_id)
        v7_brain.env.board = [UnitInst(spec=defender_op, elite=False)]
        v7_brain.env.bench = []

        planned_v7 = v7_brain.plan_board_deployment(
            "blue_turtle",
            locked_board={(sealed_tile.col, sealed_tile.row): defender_op.name},
        )
        self.assertEqual(len(planned_v7), 1)
        placed_def = planned_v7[0]
        placed_tile = sealed_map.tiles[(placed_def.col, placed_def.row)]
        self.assertTrue(placed_tile.on_route)
        self.assertFalse(placed_tile.is_sealed_ground)

    def test_band_closeout_bison_pick_and_fengxu_rest_sweep(self) -> None:
        """校验拜松『打包速递(band_closeout)』右上主动策略坐标、开局优先选策与休整期拿到风絮后每回合点一下扫店闭环。"""
        import tempfile

        # 1) 校验 16:9 休整期右上主动策略圆形按钮精确坐标（对齐 MatchStrategyReader.cs 锚点）
        p1080 = self.geo.active_strategy_btn(1920, 1080, k=1.0)
        p720 = self.geo.active_strategy_btn(1280, 720, k=1.0)
        self.assertEqual((p1080.x, p1080.y), (1852, 315))
        self.assertEqual((p720.x, p720.y), (1235, 210))
        self.assertAlmostEqual(p1080.x / 1920.0, 0.9646, places=3)
        self.assertAlmostEqual(p1080.y / 1080.0, 0.2917, places=3)

        # 2) 校验 OCR 文本识别『打包速递 / 拜松 / 已选定策略拜松 / 【打包速递】』
        vis_txt = StrongholdVision(self.geo, self.data_dir)
        for sample in ("打包速递", "拜松", "已选定策略 拜松", "【打包速递】"):
            self.assertEqual(vis_txt.match_strategy_text(sample), "band_closeout")

        # 3) 校验 2/3 选择策略阶段：炎国模型(yan.onnx)在 auto 策略及显式指定 band_closeout 时均最高优先级选中拜松
        strat_img = np.zeros((720, 1280, 3), dtype=np.uint8)

        def fake_bison_strat_ocr(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0:
                return [OcrBox("2/3选择策略", 540, 20, 180, 34)]
            return [
                OcrBox("外勤医疗", 250, 320, 110, 30),
                OcrBox("打包速递", 580, 320, 110, 30),
                OcrBox("众志合一", 920, 320, 110, 30),
                OcrBox("确认选择", 1040, 620, 110, 36),
            ]

        with tempfile.TemporaryDirectory() as tmpd_pick:
            core_pick = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=Path(tmpd_pick) / "pick_preview.png",
                control_path=Path(tmpd_pick) / "manual_control.json",
                state_path=Path(tmpd_pick) / "ai_memory_state.json",
            )
            core_pick.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_bison_strat_ocr)
            ctrl_pick = _FakeController(strat_img)
            res_yan_auto = core_pick.execute_pick_strategy(
                None,
                ctrl_pick,
                {"brain": "onnx", "decision_mode": "assisted", "model_path": "models/yan.onnx", "strategy_id": "", "dry_run": False},
            )
            self.assertEqual(res_yan_auto["picked"], "band_closeout")
            self.assertEqual(core_pick.match_strategy_id, "band_closeout")
            self.assertEqual(core_pick._closeout_cost, 9)
            self.assertEqual(ctrl_pick.clicks[0], (635, 335))

            core_pick2 = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=Path(tmpd_pick) / "pick2_preview.png",
                control_path=Path(tmpd_pick) / "manual_control2.json",
                state_path=Path(tmpd_pick) / "ai_memory_state2.json",
            )
            core_pick2.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=fake_bison_strat_ocr)
            ctrl_pick2 = _FakeController(strat_img)
            res_explicit = core_pick2.execute_pick_strategy(
                None,
                ctrl_pick2,
                {"brain": "rule", "model_path": "rule:auto", "strategy_id": "band_closeout", "dry_run": False},
            )
            self.assertEqual(res_explicit["picked"], "band_closeout")

        # 4) 校验休整期宏规则：未拿到风絮前绝不点主动策略且回合末消耗 -1；拿到风絮且 money >= _closeout_cost & 商店干员 >= 3 时自动点 1 下扫店！
        with tempfile.TemporaryDirectory() as tmpd:
            core = StrongholdAgentController(data_dir=self.data_dir, preview_path=Path(tmpd) / "closeout.png")
            core.match_strategy_id = "band_closeout"
            img_r1 = np.zeros((720, 1280, 3), dtype=np.uint8)
            card0 = self.geo.shop_card_rect(0, 1280, 720)
            card1 = self.geo.shop_card_rect(1, 1280, 720)
            card2 = self.geo.shop_card_rect(2, 1280, 720)
            card3 = self.geo.shop_card_rect(3, 1280, 720)

            # R1：无风絮（即使给足 10 金 + 3 名干员也绝不提前点打包速递），回合结束消耗应从 9 降至 8
            def ocr_r1_no_fengxu(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 1 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox("0", 1200, 520, 28, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                return [
                    OcrBox("LEVEL", 250, 560, 50, 20),
                    OcrBox("I", 260, 585, 25, 20),
                    OcrBox("5", 260, 515, 25, 20),
                    OcrBox("拜松", card0.x + 20, card0.y + 40, 55, 22),
                    OcrBox("截云", card1.x + 20, card1.y + 40, 40, 22),
                    OcrBox("霜叶", card2.x + 20, card2.y + 40, 55, 22),
                ]

            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_r1_no_fengxu)
            ctrl_r1 = _FakeController(img_r1)
            core.execute_rest_turn(
                None,
                ctrl_r1,
                {"brain": "rule", "focus_faction": "炎", "strategy_id": "band_closeout", "dry_run": False, "auto_ready": False, "max_actions_per_round": 2},
            )
            strat_pt_720 = (p720.x, p720.y)
            self.assertNotIn(strat_pt_720, ctrl_r1.clicks)
            self.assertEqual(core._closeout_cost, 8)
            self.assertEqual(core._closeout_used_round, 0)

            # R4（跳过 R2/R3 自动补扣 2 -> 进 R4 时消耗=6）：场上已有风絮、资金=7 >= 6、商店有 4 名未买干员 -> 自动点 1 下右上主动策略扫店！
            state_box = {"swept": False}
            after_sweep_img = np.zeros((720, 1280, 3), dtype=np.uint8)
            hand_r = self.geo.roi_hand_area(1280, 720)
            slot_w = hand_r.w / 10.0
            for occ_s in (9, 8, 7, 6):
                oxs = hand_r.x + int(occ_s * slot_w) + 10
                oxe = hand_r.x + int((occ_s + 1) * slot_w) - 10
                for col_x in range(oxs, oxe, 4):
                    after_sweep_img[hand_r.y + 8 : hand_r.y + hand_r.h - 8, col_x : min(oxe, col_x + 2)] = (235, 220, 40)
                    after_sweep_img[hand_r.y + 8 : hand_r.y + hand_r.h - 8, min(oxe, col_x + 2) : min(oxe, col_x + 4)] = (20, 20, 20)

            def ocr_r4_with_fengxu(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 4 休整期", 440, 20, 200, 32)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1140, 88, 95, 28)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1160, 655, 60, 24)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox("1" if state_box["swept"] else "7", 1200, 520, 28, 24)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1040, 448, 45, 24), OcrBox("剩余可放置角色: 0", 1020, 405, 180, 24)]
                if state_box["swept"]:
                    return [
                        OcrBox("LEVEL", 220, 560, 50, 20),
                        OcrBox("III", 230, 585, 30, 20),
                        OcrBox("8", 230, 515, 25, 20),
                    ]
                return [
                    OcrBox("LEVEL", 220, 560, 50, 20),
                    OcrBox("III", 230, 585, 30, 20),
                    OcrBox("8", 230, 515, 25, 20),
                    OcrBox("拜松", card0.x + 20, card0.y + 40, 55, 22),
                    OcrBox("截云", card1.x + 20, card1.y + 40, 40, 22),
                    OcrBox("诗怀雅", card2.x + 20, card2.y + 40, 55, 22),
                    OcrBox("仇白", card3.x + 20, card3.y + 40, 55, 22),
                ]

            class _CloseoutController(_FakeController):
                def post_click(self, x: int, y: int):
                    job = super().post_click(x, y)
                    if (x, y) == strat_pt_720:
                        state_box["swept"] = True
                        self.image = after_sweep_img
                    return job

            core.board_unit_records = {(2, 2): "风絮"}
            core.occupied_board_cells = {(2, 2)}
            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_r4_with_fengxu)
            ctrl_r4 = _CloseoutController(img_r1)
            res_r4 = core.execute_rest_turn(
                None,
                ctrl_r4,
                {"brain": "rule", "focus_faction": "炎", "strategy_id": "band_closeout", "dry_run": False, "auto_ready": False, "max_actions_per_round": 3},
            )
            # 确认恰好点击 1 次右上主动策略按钮，扫入 4 名炎干员，重置消耗 9 并在回合末减 1 变为 8！
            self.assertEqual(ctrl_r4.clicks.count(strat_pt_720), 1)
            self.assertTrue(any("主动策略:打包速递(6金->4人)" in a for a in res_r4["actions"]))
            self.assertEqual(core._closeout_used_round, 4)
            self.assertEqual(core._closeout_cost, 8)
            tracked_names = {bn for _bs, bn in core.live_bench_slots}
            self.assertEqual(tracked_names, {"拜松", "截云", "诗怀雅", "仇白"})

            # 结算重置后 _closeout_cost 与 _closeout_used_round 恢复初值
            core.reset_match_state()
            self.assertEqual(core._closeout_cost, 9)
            self.assertEqual(core._closeout_used_round, 0)

    def test_transform_emblem_target_ranking_and_kjerag_snow_giant_guard(self) -> None:
        """校验仅当搭配『变形同构体』时才触发搭档转职给非本家主C，普通单穿『谢拉格不融冰』直接优先给高频/本家核心主C，以及谢拉格开局防吞雪山巨人选策保护。"""
        import tempfile
        from agent.main import (
            ISOMORPH_EQUIP_NAME,
            KJERAG_SNOW_GIANT_STRATEGIES,
            TRANSFORM_EQUIP_TO_COVENANT,
            StrongholdAgentController,
        )
        from agent.vision import DetailPanelReading
        from web_ui import MODEL_DISPLAY_CATALOG

        # 1) 官方『变形同构体』搭档装备映射完整性校验
        expected_transforms = {
            "谢拉格不融冰": "谢拉格",
            "炎国短刀": "炎",
            "萨尔贡浓茶": "萨尔贡",
            "卡西米尔竞技旗": "卡西米尔",
            "叙拉古正装": "叙拉古",
            "维式重锤": "维多利亚",
            "灼燃维式重锤": "维多利亚",
            "坚固维式重锤": "维多利亚",
            "加速维式重锤": "维多利亚",
            "战栗维式重锤": "维多利亚",
            "坚守盾牌": "坚守",
            "奥术法阵": "奥术",
        }
        for eq_nm, cov_nm in expected_transforms.items():
            self.assertEqual(TRANSFORM_EQUIP_TO_COVENANT.get(eq_nm), cov_nm)

        # 谢拉格专精开局防吞巨人守卫仍严禁包含会吞巨人的『雪域礼赠(休露丝)』
        self.assertNotIn("band_kjerag", KJERAG_SNOW_GIANT_STRATEGIES)
        self.assertNotIn("kjerag_v7_grid.onnx", MODEL_DISPLAY_CATALOG)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=td_path / "preview.png",
                control_path=td_path / "manual_control.json",
                state_path=td_path / "ai_state.json",
            )
            brain = core._get_brain("rule", "rule:谢拉格", focus_faction="谢拉格")

            # 2) 普通单穿场景（无『变形同构体』）：『谢拉格不融冰』无任何转职效果，绝不排斥谢拉格本家干员，优先穿给本家高频/范围主C！
            core.board_unit_records = {
                (1, 1): "银灰",
                (1, 0): "耶拉",
                (0, 2): "流明",
                (2, 2): "塞雷娅",
                (2, 1): "玛恩纳",
            }
            core.occupied_board_cells = set(core.board_unit_records.keys())

            ranked_normal = core._select_equip_targets(brain, "谢拉格", equip_name="谢拉格不融冰")
            self.assertEqual(ranked_normal[0][1], "银灰")
            # 单穿『谢拉格不融冰』绝不赋予玛恩纳【谢拉格】盟约计数
            core._record_unit_equipped("玛恩纳", "谢拉格不融冰")
            has_kj_single, _ = core._unit_covenant_status(brain, "玛恩纳", "谢拉格")
            self.assertFalse(has_kj_single)
            core.unit_equipped_items.clear()

            # 3) 『变形同构体』双件联动场景：
            #    3a) 当非本家高阶主C『塔露拉』已穿有『变形同构体』时，『谢拉格不融冰』最高优先级配给塔露拉激活 +1 谢拉格！
            core.board_unit_records[(3, 1)] = "塔露拉"
            core._record_unit_equipped("塔露拉", ISOMORPH_EQUIP_NAME)
            ranked_iso_on_board = core._select_equip_targets(
                brain,
                "谢拉格",
                priority_ops=["银灰"],
                equip_name="谢拉格不融冰",
            )
            self.assertEqual(ranked_iso_on_board[0][1], "塔露拉")
            core._record_unit_equipped("塔露拉", "谢拉格不融冰")
            has_kj_paired, _ = core._unit_covenant_status(brain, "塔露拉", "谢拉格")
            self.assertTrue(has_kj_paired)

            #    3b) 当待穿装备区同时存在 [谢拉格不融冰, 变形同构体] 时，_auto_equip_remaining 自动将两件装备先后同穿给尚未拥有谢拉格的玛恩纳合体转职！
            img_eq = np.zeros((720, 1280, 3), dtype=np.uint8)
            eq_state = {"slots": [4, 3]}

            class _EquipController(_FakeController):
                def post_swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 300):
                    if eq_state["slots"]:
                        eq_state["slots"].pop(0)
                    return super().post_swipe(x1, y1, x2, y2, duration)

            slot_readings = {
                4: DetailPanelReading(name="谢拉格不融冰", kind="equipment", equip_role="dps", confidence=1.0),
                3: DetailPanelReading(name=ISOMORPH_EQUIP_NAME, kind="equipment", equip_role="special", confidence=1.0),
            }
            core.vision.detect_occupied_equip_slots = lambda _img, shop_expanded=True: list(eq_state["slots"])  # type: ignore[method-assign]
            core.vision.is_shop_expanded = lambda _ctx, _img, _k=1.0: True  # type: ignore[method-assign]
            core._inspected_equip_cache.update(slot_readings)

            def _fake_inspect(_ctx, _ctrl, _act, _pt, **_kw):
                lbl = str(_kw.get("label", ""))
                s_id = 3 if "#3" in lbl else 4
                return slot_readings[s_id]

            core.inspect_point_via_detail = _fake_inspect  # type: ignore[method-assign]
            from agent.actions import NativeMaaActions

            ctrl_eq = _EquipController(img_eq)
            actor_eq = NativeMaaActions(ctrl_eq, self.geo, 1280, 720, dry_run=False)
            worn = core._auto_equip_remaining(
                None,
                ctrl_eq,
                actor_eq,
                brain,
                model_path="models/kjerag.onnx",
                shop_expanded=True,
                max_equips=2,
                force=True,
            )
            self.assertEqual(worn, 2)
            self.assertEqual(core.unit_equipped_items.get("玛恩纳"), ["谢拉格不融冰", ISOMORPH_EQUIP_NAME])
            has_kj_mlynar, _ = core._unit_covenant_status(brain, "玛恩纳", "谢拉格")
            self.assertTrue(has_kj_mlynar)

            # 4) 谢拉格 2/3 开局选策：2.8.01 下『雪域礼赠(band_kjerag)』已改为纯经济策略且不再吞雪山巨人，
            # 实机 V8/V7 模型在 auto 模式下可从三项建模被动策略中自主打分择优
            img_strat = np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr_kjerag_strat(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.h < int(720 * 0.25):
                    return [OcrBox("2/3选择策略", 80, 32, 180, 30)]
                return [
                    OcrBox("雪域礼赠", 240, 260, 140, 32),
                    OcrBox("统御号令", 580, 260, 140, 32),
                    OcrBox("众志合一", 920, 260, 140, 32),
                    OcrBox("确认选择", 1040, 640, 140, 36),
                ]

            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=ocr_kjerag_strat)
            ctrl_st = _FakeController(img_strat)
            kjerag_model = str(ROOT / "models" / "kjerag_v7_grid.onnx")
            self.assertTrue(Path(kjerag_model).is_file(), f"缺少谢拉格模型: {kjerag_model}")
            res_kj = core.execute_pick_strategy(
                None,
                ctrl_st,
                {"brain": "onnx", "model_path": kjerag_model, "focus_faction": "谢拉格", "strategy_id": "auto", "dry_run": False},
            )
            self.assertIn(res_kj["picked"], ("band_kjerag", "band_ioleta", "band_amiya"))

            # 若用户手动显式指定 band_kjerag，则依然尊重手动覆盖
            core._strategy_attempts = 0
            res_explicit = core.execute_pick_strategy(
                None,
                ctrl_st,
                {"brain": "rule", "focus_faction": "谢拉格", "strategy_id": "band_kjerag", "dry_run": True},
            )
            self.assertEqual(res_explicit["picked"], "band_kjerag")

    def test_equip_inst_name_bug_and_confirm_ready_popup_fallback(self) -> None:
        """复现并校验 EquipInst.name 崩溃修复、动作异常日志兜底与确认准备弹窗超时不打挂主循环。"""
        import tempfile
        from agent.vision import DetailPanelReading
        from env import ACT_END_TURTLE, ACT_EQUIP_TANK, EquipInst, UnitInst

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=td_path / "preview.png",
                control_path=td_path / "manual_control.json",
                state_path=td_path / "ai_state.json",
            )
            brain = core._get_brain("rule", "rule:乌萨斯", focus_faction="乌萨斯")
            ursus_eq = brain.env.catalog.equipments["乌萨斯呼吸器"]
            liexia = brain.env.catalog.operators["烈夏"]

            # 1) _unit_worn_items 面对真实 EquipInst 实例时绝不抛 AttributeError
            brain.env.board = [UnitInst(spec=liexia, elite=True, equips=[EquipInst(spec=ursus_eq, elite=False)])]
            worn = core._unit_worn_items(brain, "烈夏")
            self.assertEqual(worn, ["乌萨斯呼吸器"])

            # 2) execute_rest_turn 实机 + dry_run 两条 ACT_EQUIP_TANK 路径在 equip_bag 非空时均不抛 AttributeError
            core.board_unit_records = {(0, 3): "烈夏"}
            core.occupied_board_cells = {(0, 3)}
            core._last_turn_round = 7
            core._inspected_equip_cache[4] = DetailPanelReading(
                name="乌萨斯呼吸器",
                kind="equipment",
                equip_role="tank",
                confidence=1.0,
            )

            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            eq_state = {"slots": [4]}
            call_count = {"n": 0}

            def _ocr_r7(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
                if rect.y == 0:
                    return [OcrBox("回合 7 休息一下", 446, 22, 240, 26)]
                if rect.y < 160 and rect.x > 900:
                    return [OcrBox("准备就绪", 1164, 102, 80, 24)]
                if rect.x > 1000 and rect.y > 580:
                    return [OcrBox("收起", 1152, 655, 76, 29)]
                if rect.y > 460 and rect.x > 900 and rect.h < 90:
                    return [OcrBox("7", 1181, 513, 30, 28)]
                if rect.y > 300 and rect.x > 800 and rect.h > 120:
                    return [OcrBox("冻结", 1042, 446, 47, 26), OcrBox("剩余可放置角色：0", 1108, 379, 160, 21)]
                return [
                    OcrBox("LEVEL", 212, 557, 34, 13),
                    OcrBox("III", 211, 573, 30, 26),
                    OcrBox("9", 201, 516, 43, 29),
                ]

            core.vision = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_r7)
            core.vision.detect_occupied_equip_slots = lambda _img, shop_expanded=True: list(eq_state["slots"])  # type: ignore[method-assign]
            core.vision.detect_occupied_bench_slots = lambda _img, k=1.0: []  # type: ignore[method-assign]
            core.vision.is_hand_full = lambda _img, k=1.0: False  # type: ignore[method-assign]
            core.vision.is_sell_overlay_visible = lambda _ctx, _img: False  # type: ignore[method-assign]

            class _RestEquipController(_FakeController):
                def post_swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 300):
                    if eq_state["slots"]:
                        eq_state["slots"].pop(0)
                    return super().post_swipe(x1, y1, x2, y2, duration)

            # 注入 R7 背包装备，首步强制预测 ACT_EQUIP_TANK，次步结束休整
            brain.env.board = [UnitInst(spec=liexia, elite=True)]
            brain.env.equip_bag = [EquipInst(spec=ursus_eq, elite=False)]
            brain._last_synced_round = 7

            def _forced_predict() -> tuple[int, float]:
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return ACT_EQUIP_TANK, 14.0
                return ACT_END_TURTLE, 1.0

            brain.predict_action = _forced_predict  # type: ignore[method-assign]

            ctrl_live = _RestEquipController(img)
            res_live = core.execute_rest_turn(
                None,
                ctrl_live,
                {"brain": "rule", "model_path": "rule:乌萨斯", "focus_faction": "乌萨斯", "dry_run": False, "auto_ready": False},
            )
            self.assertGreaterEqual(len(ctrl_live.swipes), 1)
            self.assertIn("乌萨斯呼吸器", core.unit_equipped_items.get("烈夏", []))
            self.assertIn("给主坦穿防装", res_live["actions"])

            # dry_run 分支也必须安全读出 equip_bag[0] 名称而不崩溃
            call_count["n"] = 0
            brain.env.equip_bag = [EquipInst(spec=ursus_eq, elite=False)]
            ctrl_dry = _FakeController(img)
            res_dry = core.execute_rest_turn(
                None,
                ctrl_dry,
                {"brain": "rule", "model_path": "rule:乌萨斯", "focus_faction": "乌萨斯", "dry_run": True, "auto_ready": False},
            )
            self.assertIn("给主坦穿防装", res_dry["actions"])

            # 3) Phase C _auto_equip_remaining 在 equip_bag 非空时也必须安全
            eq_state["slots"] = [4]
            core._inspected_equip_cache[4] = DetailPanelReading(
                name="乌萨斯呼吸器",
                kind="equipment",
                equip_role="tank",
                confidence=1.0,
            )
            brain.env.equip_bag = [EquipInst(spec=ursus_eq, elite=False)]
            actor_c = NativeMaaActions(_RestEquipController(img), self.geo, 1280, 720, dry_run=False)
            worn_cnt = core._auto_equip_remaining(
                None,
                actor_c.ctrl,
                actor_c,
                brain,
                model_path="rule:乌萨斯",
                shop_expanded=True,
                max_equips=1,
                force=True,
            )
            self.assertEqual(worn_cnt, 1)

        # 4) stronghold.json 确认准备弹窗需含快捷超时、图标兜底点击与 on_error 回主循环
        pipe = json.loads((ROOT / "resource" / "base" / "pipeline" / "stronghold.json").read_text(encoding="utf-8"))
        popup_node = pipe["Stronghold_ConfirmReadyPopup"]
        self.assertLessEqual(int(popup_node.get("timeout", 99999)), 5000)
        self.assertIn("Stronghold_ClickConfirmBtn", popup_node.get("next", []))
        self.assertIn("Stronghold_ClickConfirmIconFallback", popup_node.get("next", []))
        self.assertIn("Stronghold_AutoPlay", popup_node.get("on_error", []))
        fb_node = pipe["Stronghold_ClickConfirmIconFallback"]
        self.assertEqual(fb_node.get("expected"), "确认准备")
        self.assertEqual(fb_node.get("action"), "Click")
        self.assertTrue(isinstance(fb_node.get("target"), list) and len(fb_node["target"]) == 4)

        # 5) 自定义动作异常安全封装：内部异常被捕获记录而不泄漏给 ctypes 回调
        from agent.main import run_custom_action_safely

        def _boom():
            raise RuntimeError("simulated_action_failure")

        self.assertTrue(run_custom_action_safely("Stronghold_TestAction", _boom))

    def test_goal_bugfix_regressions_vision_brain_main_webui(self) -> None:
        """全量回归校验实机托管、识图、手势、大脑桥接与前端控制台的核心缺陷修复。"""
        import os
        import tempfile
        from agent.actions import NativeMaaActions
        from agent.geometry import PixelPoint
        from agent.main import _is_pid_alive
        from agent.onnx_brain import ACT_BUY_START, ShopCard
        from agent.vision import LiveScreenState
        from web_ui import StrongholdWebController

        # 1) Windows 安全进程存活检测（绝不误发 CTRL_C_EVENT）
        self.assertTrue(_is_pid_alive(os.getpid()))
        self.assertFalse(_is_pid_alive(-1))
        self.assertFalse(_is_pid_alive(99999999))

        # 2) detect_occupied_bench_slots 面对极小空裁片不触发 2-tuple 解包 ValueError
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        v_plain = StrongholdVision(self.geo, self.data_dir)
        self.assertEqual(v_plain.detect_occupied_bench_slots(tiny, k=1.0), [])

        # 3) 盟约标签误匹配拦截 + 同槽位重框去重 + upgrade_pending 整条罗马数字减 1 + 0 金 O 纠错 + UI 缩放 k=0.9
        img720 = np.zeros((720, 1280, 3), dtype=np.uint8)
        seen_rects: list[PixelRect] = []
        r0 = self.geo.shop_card_rect(0, 1280, 720, 0.9)
        r1 = self.geo.shop_card_rect(1, 1280, 720, 0.9)

        def _ocr_shop_bugs(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            seen_rects.append(rect)
            if rect.y == 0:
                return [OcrBox("回合 8 休整阶段", 440, 20, 220, 26)]
            if rect.y < 160 and rect.x > 900:
                return [OcrBox("准备就绪", 1160, 100, 80, 24)]
            if rect.x > 1000 and rect.y > 580:
                return [OcrBox("收起", 1150, 650, 70, 28)]
            if rect.y > 460 and rect.x > 900 and rect.h < 90:
                return [OcrBox("6", rect.x + 10, rect.y + 4, 24, 24)]
            if rect.y > 300 and rect.x > 800 and rect.h > 120:
                return [OcrBox("冻结", rect.x + 20, rect.y + 30, 50, 26)]
            return [
                OcrBox("LEVEL", 210, 560, 34, 14),
                OcrBox("确认升级", 205, 620, 54, 18),
                OcrBox("IV", 215, 580, 28, 22),
                OcrBox("O", 215, 520, 20, 22),
                # 74 类高频盟约假命中文本
                OcrBox("维多利亚不屈", r0.x + 10, r0.y + 30, 80, 18),
                OcrBox("卡西米尔1", r0.x + 10, r0.y + 52, 70, 18),
                OcrBox("伊比利亚(3)", r0.x + 10, r0.y + 74, 70, 18),
                OcrBox("谢拉格", r0.x + 10, r0.y + 92, 60, 18),
                OcrBox("盟约", r0.x + 10, r0.y + 108, 40, 18),
                # 真正卡名 + 同槽位低置信噪声（不应把同槽重框溢出到空槽）
                OcrBox("维娜·维多利亚", r0.x + 20, r0.y + 130, 90, 20),
                OcrBox("烈夏", r1.x + 25, r1.y + 130, 60, 20),
                OcrBox("烈夏", r1.x + 20, r1.y + 110, 60, 20),
            ]

        v_bug = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_shop_bugs)
        st_bug = v_bug.read_state(None, img720, read_shop=True, k=0.9)
        self.assertEqual(st_bug.level, 3)  # 确认升级预览 IV 应还原为当前 3 本
        self.assertEqual(st_bug.upgrade_cost, 0)  # 'O' 应纠偏为 0 金
        self.assertEqual(set(st_bug.shop_cards.keys()), {0, 1})
        self.assertEqual(st_bug.shop_cards[0].name, "维娜·维多利亚")
        self.assertEqual(st_bug.shop_cards[1].name, "烈夏")
        self.assertIn(self.geo.roi_money_box(1280, 720, 0.9), seen_rects)

        # 4) OnnxStrongholdBrain：清空 seed=2026 随机假 Ban（默认空集）+ 刷新跨回合波次预览 + 抑制拜松单步误扫店 + 避开阵营策略过滤
        b = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        self.assertEqual(b.env.banned_core, set())
        b.sync_live_state(LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=14, money=8, level=5))
        self.assertTrue(b.env.current_preview.is_boss)
        # 回合回退开启新局同样不应引入随机假 Ban
        b.begin_rest_turn(round_num=1)
        self.assertEqual(b.env.banned_core, set())
        self.assertFalse(b.env.current_preview.is_boss)
        # 显式避开阿戈尔时不应强选 band_clementia
        b.set_avoid_covenants(["阿戈尔"])
        picked_sid, _ = b.predict_opening_strategy(["band_clementia", "band_ursus"])
        self.assertEqual(picked_sid, "band_ursus")
        # 拜松单步买卡 apply_shadow_action 不得提前触发全店扫货
        b.set_strategy("band_closeout")
        b.env.money = 12
        b.env.round_num = 4
        b.env._closeout_cost = 0
        b.env._closeout_used_this_round = False
        b.env.shop = [
            ShopCard(slot=0, kind="operator", name="风絮", tier=3, price=3, op_spec=b.env.catalog.operators["风絮"]),
            ShopCard(slot=1, kind="operator", name="烈夏", tier=1, price=2, op_spec=b.env.catalog.operators["烈夏"]),
            ShopCard(slot=2, kind="operator", name="角峰", tier=1, price=2, op_spec=b.env.catalog.operators["角峰"]),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(3, 6)]
        b.apply_shadow_action(ACT_BUY_START + 0)
        self.assertFalse(b.env.shop[1].bought)
        self.assertFalse(b.env.shop[2].bought)

        # 5) V7 逐格选位面对未知占位格绝不重叠，且加载坏 ONNX 失败后正确重置 V7 标志
        v7_path = ROOT / "models" / "ursus_v7_grid.onnx"
        if v7_path.is_file():
            b7 = OnnxStrongholdBrain(brain_mode="onnx", model_path=v7_path, data_dir=self.data_dir)
            from env import UnitInst

            b7.env.board = [
                UnitInst(spec=b7.env.catalog.operators["角峰"]),
                UnitInst(spec=b7.env.catalog.operators["真理"]),
            ]
            # 在两个常见核心格放未知占位，V7 规划结果不得与任何未知占位重叠
            unknown_occ = {(1, 2): "", (2, 2): "未记名友方"}
            planned = b7.plan_board_deployment("blue_turtle", locked_board=unknown_occ)
            placed_coords = {(p.col, p.row) for p in planned}
            self.assertEqual(placed_coords & set(unknown_occ.keys()), set())
            self.assertTrue(all(p.unit.name != "__LOCKED_UNKNOWN__" for p in planned))
            # 模拟损坏 ONNX 加载失败必须重置 is_v7_tile_model=False
            with tempfile.TemporaryDirectory() as td_bad:
                bad_onnx = Path(td_bad) / "corrupt.onnx"
                bad_onnx.write_bytes(b"not_an_onnx_file")
                b7._try_load_onnx(bad_onnx)
                self.assertIsNone(b7.session)
                self.assertFalse(b7.is_v7_tile_model)
                self.assertEqual(b7.model_obs_dim, 879)

        # 6) 拖拽/按键异常中断必须释放触控与按键；非法朝向不产生零长度滑动
        class _FailMidCtrl:
            def __init__(self) -> None:
                self.touch_up_called = False
                self.key_up_called = False

            def post_touch_down(self, x: int, y: int):
                return None

            def post_touch_move(self, x: int, y: int):
                raise RuntimeError("mid_drag_fail")

            def post_touch_up(self):
                self.touch_up_called = True
                return None

            def post_key_down(self, vk: int):
                return None

            def post_key_up(self, vk: int):
                self.key_up_called = True
                return None

        fail_ctrl = _FailMidCtrl()
        act_guard = NativeMaaActions(fail_ctrl, self.geo, 1280, 720, dry_run=False)
        with self.assertRaises(RuntimeError):
            act_guard.drag_with_hold(PixelPoint(100, 100), PixelPoint(200, 200), hold_start_ms=0, move_ms=0, hold_end_ms=0)
        self.assertTrue(fail_ctrl.touch_up_called)
        p0, p1 = self.geo.facing_aim_segment(2, 2, "INVALID_DIR", 1280, 720)
        self.assertNotEqual(p0, p1)

        # 7) resolve_specialist_model_path 遵守 avoid_covenants；equip_now(model_path='auto') 不覆盖活跃大脑；web_ui 防非法参数崩溃
        with tempfile.TemporaryDirectory() as td_ui:
            td_p = Path(td_ui)
            core = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=td_p / "preview.png",
                control_path=td_p / "manual_control.json",
                state_path=td_p / "ai_state.json",
            )
            fake_mdir = td_p / "models"
            fake_mdir.mkdir()
            (fake_mdir / "ursus_v7_grid.onnx").write_bytes(b"mock")
            (fake_mdir / "sargon_v7_grid.onnx").write_bytes(b"mock")
            rp, rf = core.resolve_specialist_model_path(
                "models/best.onnx",
                models_dir=fake_mdir,
                avoid_covenants=["乌萨斯"],
            )
            self.assertEqual(rf, "萨尔贡")
            self.assertTrue(rp.endswith("sargon_v7_grid.onnx"))

            # 预先挂载活跃大脑，确认 execute_manual_control(equip_now, model_path='auto') 不会将其覆写为无效空脑
            active_b = core._get_brain("rule", "rule:乌萨斯", focus_faction="乌萨斯")
            core._active_brain = active_b
            ctrl_w = StrongholdWebController(root_dir=ROOT)
            ctrl_w.control_file = td_p / "manual_control.json"
            ok_bad, _msg_bad, _ = ctrl_w.enqueue_manual_command({"cmd": "manual_equip", "eq_slot": "abc", "norm_x": "bad"})
            self.assertFalse(ok_bad)

    def test_m1_default_avoid_empty_and_bidirectional_toggle(self) -> None:
        """校验默认不避开任何阵营，以及 set_avoid_covenants 双向增删与彻底清空对卡池的同步修复。"""
        from agent.onnx_brain import DEFAULT_AVOID_COVENANTS

        self.assertEqual(DEFAULT_AVOID_COVENANTS, frozenset())
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        self.assertEqual(brain.avoid_covenants, set())
        self.assertEqual(brain.env.banned_core, set())

        # 先设置本局 Ban 「萨尔贡」，再叠加避开「阿戈尔」「炎」
        brain.set_banned_covenants({"萨尔贡"}, set())
        brain.set_avoid_covenants(["阿戈尔", "炎"])
        self.assertEqual(brain.avoid_covenants, {"阿戈尔", "炎"})
        self.assertEqual(brain.env.banned_core, {"萨尔贡", "阿戈尔", "炎"})
        all_allowed = [op for ops in brain.env.allowed_ops_by_tier.values() for op in ops]
        self.assertFalse(any(op.core_covenants == ("阿戈尔",) for op in all_allowed))
        self.assertFalse(any(op.core_covenants == ("炎",) for op in all_allowed))

        # 缩减避开名单仅保留「炎」：应把「阿戈尔」移出 banned_core 并恢复卡池，但保留本局 Ban「萨尔贡」
        brain.set_avoid_covenants(["炎"])
        self.assertEqual(brain.avoid_covenants, {"炎"})
        self.assertEqual(brain.env.banned_core, {"萨尔贡", "炎"})
        all_allowed_after_shrink = [op for ops in brain.env.allowed_ops_by_tier.values() for op in ops]
        self.assertTrue(any(op.core_covenants == ("阿戈尔",) for op in all_allowed_after_shrink))

        # 彻底清空避开名单：应把「炎」移出 banned_core 并恢复卡池，仍保留本局 Ban「萨尔贡」
        brain.set_avoid_covenants([])
        self.assertEqual(brain.avoid_covenants, set())
        self.assertEqual(brain.env.banned_core, {"萨尔贡"})
        all_allowed_after_clear = [op for ops in brain.env.allowed_ops_by_tier.values() for op in ops]
        self.assertTrue(any(op.core_covenants == ("炎",) for op in all_allowed_after_clear))

    def test_m1_2801_strategies_and_kjerag_selection(self) -> None:
        """校验 2.8.01 扩展策略注册及谢拉格选策（优先 band_kjerag2 且不误杀 band_kjerag）。"""
        from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES

        self.assertIn("band_closeout", EXTRA_ACTIVE_STRATEGIES)
        self.assertIn("band_kjerag2", EXTRA_ACTIVE_STRATEGIES)
        self.assertIn("band_clementia", EXTRA_ACTIVE_STRATEGIES)
        self.assertEqual(EXTRA_ACTIVE_STRATEGIES["band_kjerag2"][2], "谢拉格")
        self.assertEqual(EXTRA_ACTIVE_STRATEGIES["band_clementia"][2], "阿戈尔")

        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir, focus_faction="谢拉格")
        brain.set_strategy("band_kjerag2")
        self.assertEqual(brain.env.strategy_id, "band_kjerag2")
        self.assertFalse(brain.env.in_strategy_pick)
        brain.set_strategy("band_clementia")
        self.assertEqual(brain.env.strategy_id, "band_clementia")

        # 谢拉格模式：同时出现 band_kjerag2 与 band_kjerag 时优先选择 band_kjerag2
        picked_kj2, _ = brain.predict_opening_strategy(["band_kjerag", "band_kjerag2", "band_amiya"])
        self.assertEqual(picked_kj2, "band_kjerag2")

        # 2.8.01 中 band_kjerag 为合法经济策略，不再被谢拉格模式误杀排除
        picked_kj1, _ = brain.predict_opening_strategy(["band_kjerag", "band_lmlee"])
        self.assertEqual(picked_kj1, "band_kjerag")

        # 若本局 Ban 掉谢拉格，应自动过滤 band_kjerag2 改选其他合法策略
        brain.set_banned_covenants({"谢拉格"}, set())
        picked_banned, _ = brain.predict_opening_strategy(["band_kjerag2", "band_amiya"])
        self.assertEqual(picked_banned, "band_amiya")

    def test_m1_m12_no_high_tiles_v7_safe(self) -> None:
        """校验 2.8.01 无高台地图 m12 下 V7 模型与规则引擎 predict_action + plan_board_deployment 安全无异常。"""
        from env import ACT_END_BALANCED, V7_NUM_ACTIONS, V7_OBS_DIM, UnitInst

        # 1) 规则引擎 + m12 无高台安全校验
        rule_brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        rule_brain.set_map("m12")
        self.assertEqual(len(rule_brain.env.map_data.high_tiles), 0)
        rule_brain.env.board = [
            UnitInst(spec=rule_brain.env.catalog.operators["角峰"]),
            UnitInst(spec=rule_brain.env.catalog.operators["真理"]),
            UnitInst(spec=rule_brain.env.catalog.operators["瑰盐"]),
        ]
        act_r, val_r = rule_brain.predict_action()
        self.assertGreaterEqual(act_r, 0)
        self.assertTrue(np.isfinite(val_r))
        placed_r = rule_brain.plan_board_deployment("blue_turtle")
        self.assertEqual(len(placed_r), 3)
        self.assertTrue(all(not p.is_high for p in placed_r))
        self.assertTrue(all((p.col, p.row) in rule_brain.env.map_data.tiles for p in placed_r))

        # 2) V7 ONNX 模型 + m12 无高台逐格选位 + 空掩码兜底校验
        v7_path = ROOT / "models" / "ursus_v7_grid.onnx"
        if v7_path.is_file():
            v7_brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=v7_path, data_dir=self.data_dir)
            self.assertTrue(v7_brain.is_v7_tile_model)
            v7_brain.set_map("m12")
            self.assertEqual(len(v7_brain.env.map_data.high_tiles), 0)
            v7_brain.env.board = [
                UnitInst(spec=v7_brain.env.catalog.operators["角峰"]),
                UnitInst(spec=v7_brain.env.catalog.operators["真理"]),
                UnitInst(spec=v7_brain.env.catalog.operators["瑰盐"]),
            ]
            act_v7, val_v7 = v7_brain.predict_action()
            self.assertGreaterEqual(act_v7, 0)
            self.assertLess(act_v7, V7_NUM_ACTIONS)
            self.assertTrue(np.isfinite(val_v7))
            placed_v7 = v7_brain.plan_board_deployment("blue_turtle")
            self.assertEqual(len(placed_v7), 3)
            self.assertTrue(all(not p.is_high for p in placed_v7))
            self.assertEqual(len({(p.col, p.row) for p in placed_v7}), 3)

        # 3) 模拟 ONNX session 空掩码时 _predict_action_impl 必须回退 ACT_END_BALANCED
        class _FakeZeroMaskSession:
            def run(self, _names: Any, feeds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
                logits = np.zeros((1, V7_NUM_ACTIONS), dtype=np.float32)
                logits[0, 0] = 99.0
                return logits, np.array([0.5], dtype=np.float32)

        fb_brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        fb_brain.session = _FakeZeroMaskSession()
        fb_brain.model_obs_dim = V7_OBS_DIM
        fb_brain.model_num_actions = V7_NUM_ACTIONS
        fb_brain.is_v7_tile_model = True
        fb_brain.env.enable_tile_placement = True
        fb_brain.env.obs_dim = V7_OBS_DIM
        fb_brain.env.num_actions = V7_NUM_ACTIONS
        fb_brain._apply_avoid_mask = lambda _m: np.zeros(V7_NUM_ACTIONS, dtype=np.bool_)  # type: ignore[method-assign]
        act_fb, _ = fb_brain.predict_action()
        self.assertEqual(act_fb, ACT_END_BALANCED)

    def test_m1_apply_memory_override_and_round_lock(self) -> None:
        """校验 apply_memory_override 全字段写入（含 _deploy_cap 与 last_placement）、同回合防 OCR 冲刷及跨回合解锁。"""
        from agent.onnx_brain import ACT_REFRESH
        from agent.vision import LiveScreenState, ShopSlotReading
        from env import BOARD_COLS, OBS_DIM, PLACE_UNIT_FEAT_DIM, TILE_FEAT_DIM, V7_NUM_ACTIONS, V7_OBS_DIM

        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain.env.enable_tile_placement = True
        brain.env.obs_dim = V7_OBS_DIM
        brain.env.num_actions = V7_NUM_ACTIONS

        summary = brain.apply_memory_override(
            {
                "map_id": "m12",
                "round": 6,
                "money": 18,
                "level": 5,
                "hp": 35,
                "upgrade_cost": 4,
                "refresh_cost": 1,
                "free_refreshes": 2,
                "frozen": True,
                "deploy_cap": 9,
                "strategy_id": "band_kjerag2",
                "banned_core": ["炎"],
                "layers": {"谢拉格": 25},
                "board": [
                    {"col": 1, "row": 1, "name": "折桠", "elite": True, "facing": "左", "equips": ["维式重锤★"]},
                    {"col": 4, "row": 2, "name": "真理", "elite": False, "facing": "right", "equips": ["精准狙击镜"]},
                ],
                "bench": [
                    {"slot": 2, "name": "烈夏", "elite": True},
                    {"slot": 1, "name": "", "occupied": False},
                    {"slot": 0, "name": "瑰盐", "elite": False},
                ],
                "equip_bag": [
                    {"slot": 1, "name": "炎国短刀★"},
                    {"slot": 0, "name": "坚守盾牌"},
                ],
                "shop": [
                    {"slot": 0, "name": "角峰", "cost": 2},
                    {"slot": 1, "name": "维式重锤", "price": 1, "kind": "equipment"},
                    {"slot": 2, "name": "", "bought": True},
                ],
            }
        )

        self.assertTrue(summary["ok"])
        self.assertEqual(summary["round"], 6)
        self.assertEqual(summary["deploy_cap"], 9)
        self.assertEqual(brain.env._deploy_cap, 9)
        self.assertEqual(brain.env.deploy_cap, 9)
        self.assertEqual(brain.env.max_hp, 35)
        self.assertEqual(brain.env.map_data.map_id, "m12")
        self.assertEqual(brain.env.strategy_id, "band_kjerag2")
        self.assertEqual(brain.env.banned_core, {"炎"})
        self.assertEqual(brain.env.layers["谢拉格"], 25)
        # board 与 bench 严禁被 _auto_select_roster 自动合并重排
        self.assertEqual([u.spec.name for u in brain.env.board], ["折桠", "真理"])
        self.assertTrue(brain.env.board[0].elite)
        self.assertTrue(brain.env.board[0].equips[0].elite)
        self.assertEqual([u.spec.name for u in brain.env.bench], ["瑰盐", "烈夏"])
        self.assertEqual([e.spec.name for e in brain.env.equip_bag], ["坚守盾牌", "炎国短刀"])
        self.assertTrue(brain.env.equip_bag[1].elite)
        self.assertEqual(len(brain.env.last_placement.placed), 2)
        self.assertEqual(brain.env.last_placement.placed[0].facing, "left")
        self.assertEqual(brain.env.shop[0].name, "角峰")
        self.assertEqual(brain.env.shop[1].name, "维式重锤")
        self.assertEqual(brain.env.shop[1].kind, "equipment")

        # 确认 V7 观测已同步棋盘站位
        obs_v7 = brain.env.get_obs()
        self.assertEqual(obs_v7.shape[0], V7_OBS_DIM)
        base_11 = OBS_DIM + PLACE_UNIT_FEAT_DIM + (1 * BOARD_COLS + 1) * TILE_FEAT_DIM
        base_42 = OBS_DIM + PLACE_UNIT_FEAT_DIM + (2 * BOARD_COLS + 4) * TILE_FEAT_DIM
        self.assertEqual(float(obs_v7[base_11 + 10]), 1.0)
        self.assertEqual(float(obs_v7[base_42 + 11]), 1.0)

        # 同回合紧接 sync_live_state（模拟低钱/误读状态）不得冲刷已锁定的覆盖字段
        brain.sync_live_state(
            LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                shop_expanded=True,
                round_num=6,
                money=1,
                level=1,
                upgrade_cost=9,
                refresh_cost=5,
                free_refreshes=0,
                frozen=False,
                shop_cards={0: ShopSlotReading(slot=0, name="烈夏", kind="operator", price=2)},
            ),
            map_id="m01",
            banned_core={"维多利亚"},
        )
        self.assertEqual(brain.env.money, 18)
        self.assertEqual(brain.env.level, 5)
        self.assertEqual(brain.env.upgrade_cost, 4)
        self.assertTrue(brain.env.frozen)
        self.assertEqual(brain.env.map_data.map_id, "m12")
        self.assertEqual(brain.env.banned_core, {"炎"})
        self.assertEqual(brain.env.shop[0].name, "角峰")

        # 紧邻 predict_action 立即基于覆盖后的新状态决策
        act, _ = brain.predict_action()
        self.assertGreaterEqual(act, 0)

        # apply_shadow_action(ACT_REFRESH) 后解除 shop 锁
        brain.apply_shadow_action(ACT_REFRESH)
        self.assertNotIn("shop", brain._override_locked_fields)

        # 回合推进至 R7 时自动解锁，后续 OCR 正常生效
        brain.sync_live_state(
            LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                shop_expanded=True,
                round_num=7,
                money=12,
                level=6,
                upgrade_cost=0,
                refresh_cost=1,
                free_refreshes=0,
                frozen=False,
                shop_cards={0: ShopSlotReading(slot=0, name="烈夏", kind="operator", price=2)},
            ),
            map_id="m04",
            banned_core={"维多利亚"},
        )
        self.assertEqual(brain._override_locked_fields, set())
        self.assertIsNone(brain._override_round)
        self.assertEqual(brain.env.round_num, 7)
        self.assertEqual(brain.env.money, 12)
        self.assertEqual(brain.env.level, 6)
        self.assertEqual(brain.env.map_data.map_id, "m04")
        self.assertEqual(brain.env.shop[0].name, "烈夏")

        # 显式 clear_memory_override 也应立即清理锁
        brain.apply_memory_override({"money": 20})
        self.assertIn("money", brain._override_locked_fields)
        brain.clear_memory_override()
        self.assertEqual(brain._override_locked_fields, set())
        self.assertIsNone(brain._override_round)

    def test_m1_run_live_avoid_covenants_cli_and_default(self) -> None:
        """校验 run_live.py 默认 avoid_covenants 为空且显式 --avoid-covenants 传参正常生效。"""
        from unittest import mock
        import run_live
        from agent.onnx_brain import DEFAULT_AVOID_COVENANTS

        self.assertEqual(sorted(DEFAULT_AVOID_COVENANTS), [])

        captured_calls: list[dict[str, Any]] = []

        def _fake_run_task(mode: str, **kwargs: Any) -> int:
            captured_calls.append({"mode": mode, **kwargs})
            return 0

        with mock.patch.object(run_live, "run_task", side_effect=_fake_run_task):
            with mock.patch.object(sys, "argv", ["run_live.py", "--mode", "dry"]):
                rc_default = run_live.main()
            with mock.patch.object(sys, "argv", ["run_live.py", "--mode", "dry", "--avoid-covenants", "阿戈尔,伊比利亚"]):
                rc_explicit = run_live.main()
            with mock.patch.object(sys, "argv", ["run_live.py", "--mode", "dry", "--avoid-covenants", "none"]):
                rc_none = run_live.main()

        self.assertEqual(rc_default, 0)
        self.assertEqual(rc_explicit, 0)
        self.assertEqual(rc_none, 0)
        self.assertEqual(captured_calls[0]["avoid_covenants"], [])
        self.assertEqual(captured_calls[1]["avoid_covenants"], ["阿戈尔", "伊比利亚"])
        self.assertEqual(captured_calls[2]["avoid_covenants"], [])

    def test_m1_empty_mask_real_v7_onnx_fallback_to_end_balanced(self) -> None:
        """校验真实 V7 ONNX 模型在空动作掩码下先置位 ACT_END_BALANCED 再推理，返回 22 而非非法动作 0。"""
        from env import ACT_END_BALANCED, V7_NUM_ACTIONS

        v7_path = ROOT / "models" / "kjerag_v7_grid.onnx"
        if not v7_path.is_file():
            self.skipTest("缺少 models/kjerag_v7_grid.onnx")
        brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=v7_path, data_dir=self.data_dir)
        brain.env.action_mask = lambda: np.zeros(V7_NUM_ACTIONS, dtype=np.bool_)  # type: ignore[method-assign]
        act, _val = brain.predict_action()
        self.assertEqual(act, ACT_END_BALANCED)

    def test_m1_downward_round_override_survives_stale_high_ocr_and_unlocks(self) -> None:
        """校验向下修正 round 后不被同回合误读高回合 OCR 冲刷，且真跨回合或 OCR 恢复后推进均正常解锁。"""
        from agent.vision import LiveScreenState

        # 分支 1：R6 误读 -> 手动修回 R3 -> 下一帧仍误读 R6 不冲刷 -> 实机推至 R7 解锁
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        brain.apply_memory_override({"round": 3, "money": 25})
        brain.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=1))
        self.assertEqual(brain.env.round_num, 3)
        self.assertEqual(brain.env.money, 25)
        self.assertIn("round", brain._override_locked_fields)

        brain.sync_live_state(LiveScreenState(1280, 720, round_num=7, money=2))
        self.assertEqual(brain.env.round_num, 7)
        self.assertEqual(brain.env.money, 2)
        self.assertEqual(brain._override_locked_fields, set())
        self.assertIsNone(brain._override_ocr_round)

        # 分支 2：R6 误读 -> 手动修回 R3 -> 误读 R6 保锁 -> OCR 恢复 R3 对齐基线 -> 升至 R4 正常解锁
        brain2 = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain2.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        brain2.apply_memory_override({"round": 3, "money": 25})
        brain2.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=1))
        self.assertEqual(brain2.env.round_num, 3)
        brain2.sync_live_state(LiveScreenState(1280, 720, round_num=3, money=1))
        self.assertEqual(brain2.env.round_num, 3)
        self.assertEqual(brain2.env.money, 25)
        self.assertEqual(brain2._override_ocr_round, 3)

        brain2.sync_live_state(LiveScreenState(1280, 720, round_num=4, money=9))
        self.assertEqual(brain2.env.round_num, 4)
        self.assertEqual(brain2.env.money, 9)
        self.assertEqual(brain2._override_locked_fields, set())

    def test_m1_locked_roster_buy_preserves_manual_board_without_auto_shuffle(self) -> None:
        """校验锁定 board/bench 后通过 apply_shadow_action 买卡不会触发 _auto_select_roster 踢掉手动上场干员。"""
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain.apply_memory_override(
            {
                "round": 6,
                "money": 20,
                "level": 5,
                "deploy_cap": 1,
                "board": [{"name": "角峰", "col": 3, "row": 1}],
                "bench": [{"slot": 0, "name": "圣聆初雪", "elite": True}],
                "shop_replace": True,
                "shop": [{"slot": 0, "name": "灵知", "cost": 3, "bought": False}],
            }
        )
        brain.apply_shadow_action(0)
        self.assertEqual([u.spec.name for u in brain.env.board], ["角峰"])
        self.assertEqual([u.spec.name for u in brain.env.bench], ["圣聆初雪", "灵知"])
        self.assertNotIn("_auto_select_roster", brain.env.__dict__)

        # deploy_cap=2 有空位时买卡仅追加至 board，不洗回或拉入备战区高战力精锐
        brain.apply_memory_override(
            {
                "deploy_cap": 2,
                "board": [{"name": "角峰", "col": 3, "row": 1}],
                "bench": [{"slot": 0, "name": "圣聆初雪", "elite": True}],
                "shop_replace": True,
                "shop": [{"slot": 0, "name": "灵知", "cost": 3, "bought": False}],
            }
        )
        brain.apply_shadow_action(0)
        self.assertEqual([u.spec.name for u in brain.env.board], ["角峰", "灵知"])
        self.assertEqual([u.spec.name for u in brain.env.bench], ["圣聆初雪"])
        self.assertNotIn("_auto_select_roster", brain.env.__dict__)

    def test_m1_override_boundary_guards_and_independent_match_bans(self) -> None:
        """校验不可部署格过滤、脏字符串类型容错及本局真实 Ban 与 avoid_covenants 独立分离。"""
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)

        # 1) m01 不可部署格 (2, 1) 不应写入 last_placement.placed；有效格 (1, 1) 正常保留
        brain.apply_memory_override(
            {
                "map_id": "m01",
                "board": [
                    {"name": "角峰", "col": 2, "row": 1},
                    {"name": "真理", "col": 1, "row": 1},
                ],
            }
        )
        self.assertEqual([u.spec.name for u in brain.env.board], ["角峰", "真理"])
        self.assertEqual([(p.col, p.row) for p in brain.env.last_placement.placed], [(1, 1)])

        # 2) 脏数值字符串安全跳过不抛 ValueError；非 dict 仍抛 TypeError
        with self.assertRaises(TypeError):
            brain.apply_memory_override("invalid_payload")  # type: ignore[arg-type]
        brain.apply_memory_override(
            {
                "round": "abc",
                "money": "abc",
                "level": "",
                "hp": "bad",
                "upgrade_cost": "bad",
                "refresh_cost": "bad",
                "free_refreshes": "bad",
                "deploy_cap": "bad",
                "layers": {"乌萨斯": "bad"},
                "board": [{"name": "角峰", "col": "", "row": 1}],
                "bench": [{"slot": "bad", "name": "圣聆初雪"}],
                "equip_bag": [{"slot": "bad", "name": "坚守盾牌"}],
                "shop_replace": True,
                "shop": [
                    {"slot": "bad", "name": "角峰"},
                    {"slot": 0, "name": "角峰", "cost": "bad"},
                ],
            }
        )
        self.assertEqual([u.spec.name for u in brain.env.board], ["角峰"])
        self.assertEqual(len(brain.env.last_placement.placed), 0)
        self.assertEqual([u.spec.name for u in brain.env.bench], ["圣聆初雪"])
        self.assertEqual([e.spec.name for e in brain.env.equip_bag], ["坚守盾牌"])
        self.assertEqual(brain.env.shop[0].name, "角峰")
        self.assertEqual(brain.env.shop[0].price, 2)

        # 3) 本局真实 Ban 与 avoid_covenants 独立维护：取消叠加避开阵营时不得抹除同阵营真实 Ban
        brain2 = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain2.set_banned_covenants({"阿戈尔", "乌萨斯"}, set())
        brain2.set_avoid_covenants(["阿戈尔", "炎"])
        self.assertEqual(brain2.env.banned_core, {"阿戈尔", "乌萨斯", "炎"})
        brain2.set_avoid_covenants(["炎"])
        self.assertEqual(brain2.env.banned_core, {"阿戈尔", "乌萨斯", "炎"})
        brain2.set_avoid_covenants([])
        self.assertEqual(brain2.env.banned_core, {"阿戈尔", "乌萨斯"})

    def test_m1_begin_rest_turn_respects_round_lock_and_unlocks(self) -> None:
        """校验 round 锁定时 begin_rest_turn 不被低回合抖动清盘、不被滞留高回合洗牌改层，超阈值后正常解锁。"""
        from agent.vision import LiveScreenState

        # 1) 低回合 OCR 抖动 begin_rest_turn(2) 不得触发清盘重置
        b_low = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b_low.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        b_low.apply_memory_override(
            {"round": 3, "money": 25, "board": [{"name": "角峰", "col": 3, "row": 1}]}
        )
        b_low.begin_rest_turn(2)
        self.assertEqual(b_low.env.round_num, 3)
        self.assertEqual(b_low.env.money, 25)
        self.assertEqual([u.spec.name for u in b_low.env.board], ["角峰"])
        self.assertEqual(b_low._last_synced_round, 3)
        self.assertTrue({"round", "money", "board"}.issubset(b_low._override_locked_fields))

        # 2) 滞留高回合 begin_rest_turn(6) 不得触发 _advance_shadow_layers 洗牌或篡改锁定层数
        b_high = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b_high.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        b_high.apply_memory_override(
            {
                "round": 3,
                "money": 25,
                "deploy_cap": 1,
                "layers": {"乌萨斯": 1},
                "layers_replace": True,
                "board": [{"name": "角峰", "col": 3, "row": 1}],
                "bench": [{"slot": 0, "name": "圣聆初雪", "elite": True}],
            }
        )
        b_high.begin_rest_turn(6)
        self.assertEqual(b_high.env.round_num, 3)
        self.assertEqual([u.spec.name for u in b_high.env.board], ["角峰"])
        self.assertEqual(b_high.env.layers.get("乌萨斯", 0), 1)
        self.assertIn("round", b_high._override_locked_fields)

        b_layers = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b_layers.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        b_layers.apply_memory_override(
            {
                "round": 3,
                "money": 25,
                "deploy_cap": 4,
                "layers": {"乌萨斯": 1},
                "layers_replace": True,
                "board": [
                    {"name": "折桠", "col": 0, "row": 0},
                    {"name": "乌啾", "col": 0, "row": 1},
                    {"name": "赫拉格", "col": 0, "row": 2},
                    {"name": "维伊", "col": 0, "row": 3},
                ],
                "bench": [{"slot": 0, "name": "圣聆初雪", "elite": True}],
            }
        )
        b_layers.begin_rest_turn(6)
        self.assertEqual(b_layers.env.layers.get("乌萨斯", 0), 1)
        self.assertEqual([u.spec.name for u in b_layers.env.board], ["折桠", "乌啾", "赫拉格", "维伊"])

        # 3) 跨过 unlock_ceil=6 调用 begin_rest_turn(7) 应正常解锁并推进
        b_layers.begin_rest_turn(7)
        self.assertEqual(b_layers._override_locked_fields, set())
        self.assertIsNone(b_layers._override_round)
        self.assertEqual(b_layers._last_synced_round, 7)

    def test_m1_upward_then_downward_round_override_unlocks(self) -> None:
        """校验先上修再下修 round 时不被虚假抬高 _override_ocr_round，后续推进均正常解锁。"""
        from agent.vision import LiveScreenState

        # 场景 1: sync(1) -> override(8) -> sync(1) -> override(3) -> sync(4)
        b1 = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b1.sync_live_state(LiveScreenState(1280, 720, round_num=1, money=5))
        b1.apply_memory_override({"round": 8, "money": 30})
        b1.sync_live_state(LiveScreenState(1280, 720, round_num=1, money=5))
        self.assertEqual(b1._override_ocr_round, 1)
        b1.apply_memory_override({"round": 3, "money": 25})
        self.assertEqual(b1._override_ocr_round, 1)
        b1.sync_live_state(LiveScreenState(1280, 720, round_num=4, money=9))
        self.assertEqual(b1.env.round_num, 4)
        self.assertEqual(b1.env.money, 9)
        self.assertEqual(b1._override_locked_fields, set())

        # 场景 2: sync(6) -> override(8) -> sync(6) -> override(3) -> sync(7)
        b2 = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b2.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        b2.apply_memory_override({"round": 8, "money": 30})
        b2.sync_live_state(LiveScreenState(1280, 720, round_num=6, money=5))
        self.assertEqual(b2._override_ocr_round, 6)
        b2.apply_memory_override({"round": 3, "money": 25})
        b2.sync_live_state(LiveScreenState(1280, 720, round_num=7, money=12))
        self.assertEqual(b2.env.round_num, 7)
        self.assertEqual(b2.env.money, 12)
        self.assertEqual(b2._override_locked_fields, set())

        # 场景 3: 无先验 sync 直接 override(8) -> sync(1) -> override(3) -> sync(4)
        b3 = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        b3.apply_memory_override({"round": 8, "money": 30})
        b3.sync_live_state(LiveScreenState(1280, 720, round_num=1, money=5))
        self.assertEqual(b3._override_ocr_round, 1)
        b3.apply_memory_override({"round": 3, "money": 25})
        b3.sync_live_state(LiveScreenState(1280, 720, round_num=4, money=9))
        self.assertEqual(b3.env.round_num, 4)
        self.assertEqual(b3.env.money, 9)
        self.assertEqual(b3._override_locked_fields, set())

    def test_m1_override_scalar_container_guards(self) -> None:
        """校验 apply_memory_override 对容器字段传入标量/非预期类型时安全跳过不抛 TypeError 也不加锁。"""
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        summary = brain.apply_memory_override(
            {
                "clear_override": 123,
                "board": 123,
                "bench": 123,
                "equip_bag": 123,
                "shop": 123,
                "layers": 123,
                "banned_core": 123,
                "banned_add": 123,
                "avoid_covenants": 123,
            }
        )
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["locked_fields"], [])

        # 列表内混入非 dict 项或 equips=123 也必须安全跳过，有效条目照常写入
        summary2 = brain.apply_memory_override(
            {
                "board": [123, {"name": "角峰", "col": 0, "row": 0, "equips": 123}],
                "bench": [123, {"name": "真理", "equips": 123}],
                "equip_bag": [123, {"name": "坚守盾牌"}],
                "shop_replace": True,
                "shop": [123, {"slot": 0, "name": "灵知", "cost": 3}],
            }
        )
        self.assertTrue(summary2["ok"])
        self.assertEqual([u.spec.name for u in brain.env.board], ["角峰"])
        self.assertEqual([u.spec.name for u in brain.env.bench], ["真理"])
        self.assertEqual([e.spec.name for e in brain.env.equip_bag], ["坚守盾牌"])
        self.assertEqual(brain.env.shop[0].name, "灵知")

    def test_m4_web_ui_rlock_no_deadlock_teacher_norm_and_meta_2801(self) -> None:
        """M4: 校验 RLock 无死锁、teacher->rule 归一化、auto_next 透传及 2.8.01 /api/meta 契约。"""
        import shutil
        import tempfile
        from web_ui import StrongholdWebController

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            if (ROOT / "models" / "ursus_v7_grid.onnx").is_file():
                shutil.copy2(ROOT / "models" / "ursus_v7_grid.onnx", root / "models" / "ursus_v7_grid.onnx")
            shutil.copy2(ROOT / "run_live.py", root / "run_live.py")

            wctrl = StrongholdWebController(root_dir=root)
            meta = wctrl.get_meta()
            self.assertEqual(meta["default_avoid"], [])
            self.assertEqual([b["id"] for b in meta.get("brain_modes", [])], ["onnx", "astra", "nana"])
            strat_ids = {s["id"] for s in meta["strategies"]}
            self.assertTrue({"band_closeout", "band_kjerag2", "band_clementia"}.issubset(strat_ids))

            # 1) 不传 model_path 且 brain='onnx' 时，start_task 内部调用 list_available_models/inspect_model 不得死锁
            ok, msg = wctrl.start_task({"mode": "check", "brain": "onnx", "auto_next": False})
            try:
                self.assertTrue(ok, msg)
                cfg = wctrl.get_status()["config"]
                self.assertEqual(cfg["brain"], "onnx")
                self.assertFalse(cfg["auto_next"])
            finally:
                wctrl.stop_task()

            # 2) teacher 兼容归一化为 rule
            ok2, msg2 = wctrl.start_task({"mode": "dry", "brain": "teacher"})
            try:
                self.assertTrue(ok2, msg2)
                self.assertEqual(wctrl.get_status()["config"]["brain"], "rule")
            finally:
                wctrl.stop_task()

    def test_m4_post_ai_memory_validation_persistence_and_trigger_predict(self) -> None:
        """M4: 校验 POST /api/ai-memory 严格参数校验(400不落盘)、合法原子落盘与 trigger_predict 即时重算。"""
        import json
        import shutil
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            v7_src = ROOT / "models" / "kjerag_v7_grid.onnx"
            if v7_src.is_file():
                shutil.copy2(v7_src, root / "models" / "kjerag_v7_grid.onnx")
            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            port = int(srv.server_address[1])
            base = f"http://127.0.0.1:{port}"
            ovr_file = root / "debug" / "memory_override.json"

            def _post_raw(raw_bytes: bytes) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=raw_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as r:
                        return r.status, json.loads(r.read().decode("utf-8"))
                except urllib.error.HTTPError as he:
                    return he.code, json.loads(he.read().decode("utf-8"))

            try:
                # 1) 非法 JSON / 空对象 / 负资金 / 越界坐标 / 未知干员均返回 400 且绝不写 memory_override.json
                for bad_bytes in (
                    b"{not json",
                    b"{}",
                    json.dumps({"patch": {"ocr": {"money": -5}}}).encode("utf-8"),
                    json.dumps({"patch": {"board": [{"col": 7, "row": 4, "name": "镜匠"}]}}).encode("utf-8"),
                    json.dumps({"patch": {"board": [{"col": 1, "row": 1, "name": "不存在的干员XYZ"}]}}).encode("utf-8"),
                ):
                    code, body = _post_raw(bad_bytes)
                    self.assertEqual(code, 400, f"预期 400，实际 {code}: {body}")
                    self.assertFalse(body.get("ok"))
                self.assertFalse(ovr_file.is_file())

                # 2) 合法覆盖 + trigger_predict=True：money=0 -> 非买卡；money=10 + 商店耶拉(3金) -> 切换为买卡
                shop_6 = [{"slot": 0, "name": "耶拉", "kind": "operator", "cost": 3, "bought": False}] + [
                    {"slot": s, "name": "", "bought": True} for s in range(1, 6)
                ]
                c0, b0 = _post_raw(
                    json.dumps(
                        {
                            "patch": {
                                "ocr": {"round": 5, "money": 0, "level": 3},
                                "board": [{"col": 2, "row": 1, "name": "镜匠", "elite": True, "facing": "left"}],
                                "shop": shop_6,
                                "shop_replace": True,
                            },
                            "trigger_predict": True,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                )
                self.assertEqual(c0, 200, b0)
                self.assertTrue(ovr_file.is_file())
                act0 = b0["predicted_action"]["action"]
                self.assertNotIn(act0, range(0, 6))

                c1, b1 = _post_raw(
                    json.dumps(
                        {
                            "patch": {"ocr": {"round": 5, "money": 10, "level": 3}, "shop": shop_6, "shop_replace": True},
                            "trigger_predict": True,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                )
                self.assertEqual(c1, 200, b1)
                act1 = b1["predicted_action"]["action"]
                self.assertIn(act1, range(0, 6))
                self.assertNotEqual(act1, act0)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_desktop_busy_default_port_falls_back_without_taking_over(self) -> None:
        """模拟其他本地服务占用默认端口，桌面端仍能在独立端口完成首页和 API 自检。"""
        import socket
        from unittest.mock import patch
        import desktop_app
        import web_ui

        with socket.socket() as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen(1)
            busy = holder.getsockname()[1]
            with patch.object(desktop_app, "_DEFAULT_PORT", busy), \
                    patch.object(web_ui, "create_server", wraps=web_ui.create_server) as bind:
                self.assertEqual(desktop_app.main(["--headless"]), 0)
                self.assertEqual([call.args[1] for call in bind.call_args_list], [busy, 0])
            self.assertEqual(holder.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN), 1)

    def test_m4_desktop_app_headless_and_cli_validation(self) -> None:
        """M4: 校验 desktop_app.py --headless --port 0 启动自检、非法/占用端口报错无 Traceback 及 .bat 启动器。"""
        import socket
        import subprocess
        import sys

        app_py = ROOT / "desktop_app.py"
        self.assertTrue(app_py.is_file())

        r_ok = subprocess.run(
            [sys.executable, "-X", "utf8", str(app_py), "--headless", "--port", "0"],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20.0,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)

        r_bad = subprocess.run(
            [sys.executable, "-X", "utf8", str(app_py), "--headless", "--port", "-1"],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15.0,
        )
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertNotIn("Traceback", r_bad.stderr)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("127.0.0.1", 0))
            holder.listen(1)
            busy = int(holder.getsockname()[1])
            r_busy = subprocess.run(
                [sys.executable, "-X", "utf8", str(app_py), "--headless", "--port", str(busy)],
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15.0,
            )
        self.assertNotEqual(r_busy.returncode, 0)
        self.assertNotIn("Traceback", r_busy.stderr)
        self.assertIn("端口", r_busy.stderr)

        bat = ROOT.parent / "一键启动卫戍V7实机桌面端.bat"
        self.assertTrue(bat.is_file())
        bat_txt = bat.read_text(encoding="utf-8").lower()
        self.assertIn("pythonw", bat_txt)
        self.assertIn("desktop_app.py", bat_txt)
        self.assertNotIn("pause", [ln.strip() for ln in bat_txt.splitlines() if ln.strip()])

    def test_m4_ui_html_v7_overlay_and_memory_editor_contracts(self) -> None:
        """M4: 校验 ui/index.html 清理旧文案、含 auto_next、.ar-rect 与 .ar-tag 分离及静态记忆编辑器。"""
        html = workbench_sources(ROOT / "ui")
        self.assertNotIn("~", html)
        for banned in ("PRTS // V6", "48-Token", "V5 强化学习", "V5 规则老师", 'value="teacher"', "默认自动避开阿戈尔"):
            self.assertNotIn(banned, html)
        for required in ("chkAutoNext", "memEditorCard", "/api/ai-memory", "safeNormRect", "ar-rect", "ar-tag", "let avoidSet = new Set();"):
            self.assertIn(required, html)

    def test_m4_windows_exclusive_port_blocks_duplicate_desktop_launch(self) -> None:
        """M4-r2: 校验同一端口已有服务监听时，desktop_app 拒绝双开抢占，释放后可连续顺序重启。"""
        import shutil
        import subprocess
        import sys
        import tempfile
        import threading
        from web_ui import StrongholdWebController, create_server

        app_py = ROOT / "desktop_app.py"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "run_live.py", root / "run_live.py")

            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            busy_port = int(srv.server_address[1])
            try:
                r_dup = subprocess.run(
                    [sys.executable, "-X", "utf8", str(app_py), "--headless", "--port", str(busy_port)],
                    cwd=str(ROOT),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15.0,
                )
                self.assertNotEqual(r_dup.returncode, 0, f"已有监听服务时不应允许双开抢占端口 {busy_port}")
                self.assertNotIn("Traceback", r_dup.stderr)
                self.assertIn("端口", r_dup.stderr)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

            for seq in range(2):
                r_seq = subprocess.run(
                    [sys.executable, "-X", "utf8", str(app_py), "--headless", "--port", str(busy_port)],
                    cwd=str(ROOT),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=20.0,
                )
                self.assertEqual(r_seq.returncode, 0, f"第 {seq + 1} 次顺序重启端口 {busy_port} 失败: {r_seq.stderr}")

    def test_m4_concurrent_clean_cache_and_ai_memory_atomic_no_race(self) -> None:
        """M4-r2: 校验多线程并发 clean_cache + POST /api/ai-memory + get_status 无临时文件删除竞态。"""
        import concurrent.futures
        import json
        import tempfile
        import threading
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            errors: list[str] = []

            def _writer(tid: int) -> None:
                for step in range(20):
                    try:
                        payload = json.dumps(
                            {"patch": {"ocr": {"round": (step % 15) + 1, "money": tid * 100 + step}}},
                            ensure_ascii=False,
                        ).encode("utf-8")
                        req = urllib.request.Request(
                            f"{base}/api/ai-memory",
                            data=payload,
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5.0) as resp:
                            if resp.status != 200:
                                errors.append(f"writer-{tid}-{step}: status={resp.status}")
                    except Exception as exc:
                        errors.append(f"writer-{tid}-{step}: {type(exc).__name__}: {exc}")

            def _cleaner() -> None:
                for step in range(20):
                    try:
                        (root / "debug" / "last_self_check.png").write_bytes(b"png")
                        wctrl.clean_cache(clear_all=False)
                        wctrl.get_status()
                    except Exception as exc:
                        errors.append(f"cleaner-{step}: {type(exc).__name__}: {exc}")

            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    futs = [pool.submit(_writer, i) for i in range(4)] + [pool.submit(_cleaner) for _ in range(2)]
                    for fut in futs:
                        fut.result()
                self.assertEqual(errors, [], f"并发清理与原子写出现竞态异常: {errors[:5]}")
                ovr_path = root / "debug" / "memory_override.json"
                self.assertTrue(ovr_path.is_file())
                parsed = json.loads(ovr_path.read_text(encoding="utf-8"))
                self.assertIn("ocr", parsed)
                self.assertEqual(list((root / "debug").glob("*.tmp*")), [])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_post_ai_memory_rejects_more_than_two_equips_with_400(self) -> None:
        """M4-r2: 校验 board/bench/bench_slots 传入超过 2 件装备时返回 400 且不写盘，2 件装备正常通过。"""
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"
            ovr_file = root / "debug" / "memory_override.json"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as he:
                    return he.code, json.loads(he.read().decode("utf-8"))

            try:
                three_eq = ["维式重锤", "坚守盾牌", "盟约之币"]
                for payload in (
                    {"board": [{"col": 0, "row": 0, "name": "陈", "equips": three_eq}]},
                    {"bench": [{"slot": 0, "name": "陈", "equips": three_eq}]},
                    {"bench_slots": [{"slot": 1, "name": "诗怀雅", "equips": three_eq}]},
                ):
                    code, body = _post(payload)
                    self.assertEqual(code, 400, f"超过 2 件装备应返回 400，实际 {code}: {body}")
                    self.assertFalse(body.get("ok"))
                    self.assertIn("2 件装备", str(body.get("error") or ""))
                self.assertFalse(ovr_file.is_file())

                ok_code, ok_body = _post(
                    {"board": [{"col": 0, "row": 0, "name": "陈", "equips": ["维式重锤", "坚守盾牌"]}]}
                )
                self.assertEqual(ok_code, 200, ok_body)
                self.assertTrue(ok_body.get("ok"))
                self.assertTrue(ovr_file.is_file())
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_ui_html_partial_edit_null_coord_and_score_formatting(self) -> None:
        """M4-r2: 校验 ui/index.html 修复局部修改回写旧棋盘、null 坐标防护及 ONNX 评分格式化。"""
        html = workbench_sources(ROOT / "ui")
        self.assertNotIn("~", html)
        self.assertNotIn("edBoardTouched || edBoardItems.length", html)
        self.assertIn("if (edBoardTouched)", html)
        self.assertIn("function finiteOrNull(", html)
        self.assertIn('v !== null && v !== undefined && v !== ""', html)
        self.assertIn("memEditorLoadedOnce = false;", html)
        self.assertIn("评分 ${", html)
        self.assertIn("置信度 ${(confVal * 100).toFixed(1)}%", html)

    def test_m4_shadow_hydrate_partial_patch_preserves_disk_ocr_probe_5b(self) -> None:
        """M4-r3: 校验 Probe 5B —— 初始化 _last_live_state 后外部推进回合/资金/备战/装备/商店，再发局部补丁不回滚旧状态。"""
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            state_file = root / "debug" / "ai_memory_state.json"

            def _write_disk(
                *,
                rnd: int,
                money: int,
                level: int,
                hp: int,
                upg: int,
                ref: int,
                free_ref: int,
                frozen: bool,
                bench_name: str,
                equip_name: str,
                shop_name: str,
                layer_cnt: int,
            ) -> None:
                prev_ns = state_file.stat().st_mtime_ns if state_file.is_file() else 0
                payload = {
                    "match": {
                        "map_id": "m01",
                        "strategy_id": "band_kjerag2",
                        "layers": {"谢拉格": layer_cnt},
                    },
                    "ocr": {
                        "round": rnd,
                        "money": money,
                        "level": level,
                        "hp": hp,
                        "upgrade_cost": upg,
                        "refresh_cost": ref,
                        "free_refreshes": free_ref,
                        "frozen": frozen,
                        "is_rest_phase": True,
                        "shop_expanded": True,
                    },
                    "board": {"cells": []},
                    "bench_slots": [{"slot": 0, "occupied": True, "visual_occupied": True, "name": bench_name, "elite": False}],
                    "equip_slots": [{"slot": 0, "occupied": True, "visual_occupied": True, "name": equip_name, "role": "tank"}],
                    "shop": [{"slot": 0, "name": shop_name, "kind": "operator", "cost": 3, "bought": False}]
                    + [{"slot": s, "name": "", "bought": True} for s in range(1, 6)],
                    "shadow": {"deploy_cap": 8},
                }
                state_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                if state_file.stat().st_mtime_ns == prev_ns:
                    os.utime(state_file, ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))

            _write_disk(
                rnd=3,
                money=10,
                level=2,
                hp=18,
                upg=6,
                ref=1,
                free_ref=1,
                frozen=False,
                bench_name="烈夏",
                equip_name="坚守盾牌",
                shop_name="角峰",
                layer_cnt=4,
            )

            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                # 1) 首次调用初始化 ctrl._last_live_state 并保持无锁
                c0, b0 = _post({"clear_override": True})
                self.assertEqual(c0, 200)
                self.assertEqual(b0["ai_memory"]["ocr"]["round"], 3)

                # 2) 外部推进磁盘快照至 Round 8 / 35 金 / 4 本及新备战/装备/商店
                time.sleep(0.01)
                _write_disk(
                    rnd=8,
                    money=35,
                    level=4,
                    hp=12,
                    upg=8,
                    ref=2,
                    free_ref=0,
                    frozen=True,
                    bench_name="灵知",
                    equip_name="维式重锤",
                    shop_name="耶拉",
                    layer_cnt=18,
                )

                # 3) 仅提交局部 deploy_cap=7：必须保留 R8 / 35 金 / 4 本等全量未锁定磁盘状态
                c1, b1 = _post({"deploy_cap": 7})
                self.assertEqual(c1, 200)
                self.assertEqual(b1["locked_fields"], ["deploy_cap"])
                mem1 = b1["ai_memory"]
                self.assertEqual(mem1["ocr"]["round"], 8)
                self.assertEqual(mem1["ocr"]["money"], 35)
                self.assertEqual(mem1["ocr"]["level"], 4)
                self.assertEqual(mem1["ocr"]["hp"], 12)
                self.assertEqual(mem1["ocr"]["upgrade_cost"], 8)
                self.assertEqual(mem1["ocr"]["refresh_cost"], 2)
                self.assertEqual(mem1["ocr"]["free_refreshes"], 0)
                self.assertTrue(mem1["ocr"]["frozen"])
                self.assertEqual(mem1["shadow"]["deploy_cap"], 7)
                self.assertEqual(mem1["shadow"]["round"], 8)
                self.assertEqual(mem1["match"]["layers"].get("谢拉格"), 18)
                self.assertEqual(mem1["bench_slots"][0]["name"], "灵知")
                self.assertEqual(mem1["equip_slots"][0]["name"], "维式重锤")
                self.assertEqual(mem1["shop"][0]["name"], "耶拉")

                disk1 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(disk1["ocr"]["round"], 8)
                self.assertEqual(disk1["ocr"]["money"], 35)
                self.assertEqual(disk1["ocr"]["level"], 4)
                self.assertEqual(disk1["shadow"]["deploy_cap"], 7)

                # 4) 再次推进磁盘至 Round 9 / 40 金 / 5 本并触发 trigger_predict=True：同步新 brain.env 且不丢失新磁盘状态
                time.sleep(0.01)
                _write_disk(
                    rnd=9,
                    money=40,
                    level=5,
                    hp=11,
                    upg=4,
                    ref=1,
                    free_ref=1,
                    frozen=False,
                    bench_name="圣聆初雪",
                    equip_name="谢拉格不融冰",
                    shop_name="耶拉",
                    layer_cnt=24,
                )
                c2, b2 = _post({"patch": {"deploy_cap": 6}, "trigger_predict": True})
                self.assertEqual(c2, 200)
                self.assertIn("predicted_action", b2)
                mem2 = b2["ai_memory"]
                self.assertEqual(mem2["ocr"]["round"], 9)
                self.assertEqual(mem2["ocr"]["money"], 40)
                self.assertEqual(mem2["ocr"]["level"], 5)
                self.assertEqual(mem2["shadow"]["round"], 9)
                self.assertEqual(mem2["shadow"]["money"], 40)
                self.assertEqual(mem2["shadow"]["level"], 5)
                self.assertEqual(mem2["shadow"]["deploy_cap"], 6)
                self.assertEqual(mem2["bench_slots"][0]["name"], "圣聆初雪")
                self.assertEqual(mem2["equip_slots"][0]["name"], "谢拉格不融冰")
                self.assertEqual(mem2["shop"][0]["name"], "耶拉")
                shadow_roster_2 = [u["name"] for u in mem2["shadow"]["board"]] + [
                    u["name"] for u in mem2["shadow"]["bench"]
                ]
                self.assertEqual(shadow_roster_2, ["圣聆初雪"])
                self.assertEqual([e["name"] for e in mem2["shadow"]["equip_bag"]], ["谢拉格不融冰"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_shadow_hydrate_unlock_before_override_preserves_disk_board_probe_3e(self) -> None:
        """M4-r3: 校验 Probe 3E —— 锁定棋盘后外部更新磁盘为耶拉，局部 unlock=['board'] 与全量 clear_override 均先回水新棋盘。"""
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            state_file = root / "debug" / "ai_memory_state.json"

            wctrl = StrongholdWebController(root_dir=root)
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            def _active_board_names(mem: dict) -> list[str]:
                return [
                    str(c.get("name") or "")
                    for c in (mem.get("board") or {}).get("cells", [])
                    if c.get("live_occupied") and (c.get("name") or c.get("live_unit"))
                ]

            def _write_disk_board(unit_name: str, col: int, row: int, *, rnd: int, money: int) -> None:
                prev_ns = state_file.stat().st_mtime_ns if state_file.is_file() else 0
                payload = {
                    "match": {"map_id": "m01", "strategy_id": "band_kjerag2", "layers": {"谢拉格": 12}},
                    "ocr": {"round": rnd, "money": money, "level": 3, "hp": 18, "is_rest_phase": True, "shop_expanded": True},
                    "board": {
                        "cells": [
                            {
                                "col": col,
                                "row": row,
                                "live_occupied": True,
                                "live_unit": unit_name,
                                "name": unit_name,
                                "elite": True,
                                "facing": "right",
                                "equips": [],
                                "source": "detail_panel",
                            }
                        ]
                    },
                    "bench_slots": [{"slot": 0, "occupied": True, "visual_occupied": True, "name": "灵知", "elite": False}],
                    "equip_slots": [{"slot": 0, "occupied": True, "visual_occupied": True, "name": "坚守盾牌", "role": "tank"}],
                }
                state_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                if state_file.stat().st_mtime_ns == prev_ns:
                    os.utime(state_file, ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))

            try:
                # 1) 锁定 board=(0,0)陈 与 money=99
                c0, b0 = _post({"board": [{"col": 0, "row": 0, "name": "陈"}], "money": 99})
                self.assertEqual(c0, 200)
                self.assertEqual(_active_board_names(b0["ai_memory"]), ["陈"])

                # 2) 外部磁盘推进至 round=6, money=5, board=(1,1)耶拉，再局部解锁 board
                time.sleep(0.01)
                _write_disk_board("耶拉", 1, 1, rnd=6, money=5)
                c1, b1 = _post({"unlock": ["board"]})
                self.assertEqual(c1, 200)
                self.assertEqual(b1["locked_fields"], ["money"])
                self.assertEqual(_active_board_names(b1["ai_memory"]), ["耶拉"])
                self.assertEqual(b1["ai_memory"]["ocr"]["round"], 6)
                self.assertEqual(b1["ai_memory"]["ocr"]["money"], 99)
                self.assertEqual(b1["ai_memory"]["bench_slots"][0]["name"], "灵知")
                self.assertEqual(b1["ai_memory"]["equip_slots"][0]["name"], "坚守盾牌")

                disk1 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(_active_board_names(disk1), ["耶拉"])

                # 3) 再次锁定 board=陈 后外部磁盘更新为耶拉，点击 clear_override=true (+ trigger_predict=True) 绝不反写陈
                c2, _ = _post({"board": [{"col": 0, "row": 0, "name": "陈"}]})
                self.assertEqual(c2, 200)
                time.sleep(0.01)
                _write_disk_board("耶拉", 1, 1, rnd=7, money=20)

                c3, b3 = _post({"clear_override": True, "trigger_predict": True})
                self.assertEqual(c3, 200)
                self.assertEqual(b3["locked_fields"], [])
                self.assertEqual(_active_board_names(b3["ai_memory"]), ["耶拉"])
                shadow_board_3 = [u["name"] for u in b3["ai_memory"]["shadow"]["board"]]
                self.assertIn("耶拉", shadow_board_3)
                self.assertNotIn("陈", shadow_board_3)
                self.assertEqual(b3["ai_memory"]["bench_slots"][0]["name"], "灵知")
                self.assertEqual(b3["ai_memory"]["equip_slots"][0]["name"], "坚守盾牌")
                self.assertEqual(b3["ai_memory"]["ocr"]["round"], 7)
                self.assertEqual(b3["ai_memory"]["ocr"]["money"], 20)
                self.assertIn("predicted_action", b3)

                disk3 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(_active_board_names(disk3), ["耶拉"])
                self.assertEqual(disk3["ocr"]["round"], 7)
                self.assertEqual(disk3["ocr"]["money"], 20)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_partial_unlock_round_preserves_disk_round_with_existing_brain_probe_b(self) -> None:
        """M4-r4: 校验 PROBE_B/B2/B3 —— 已有 brain 且锁定 round+money 后磁盘推进回合，局部解锁 round 不回退旧回合。"""
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        cases = [
            ("probe_b", {"unlock": ["round"]}),
            ("probe_b2", {"unlock": ["round"], "trigger_predict": True}),
            ("probe_b3", {"unlock": ["round_num"]}),
        ]
        for label, unlock_payload in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "debug").mkdir(parents=True, exist_ok=True)
                    (root / "models").mkdir(parents=True, exist_ok=True)
                    state_file = root / "debug" / "ai_memory_state.json"

                    def _write_disk(rnd: int, money: int) -> None:
                        prev_ns = state_file.stat().st_mtime_ns if state_file.is_file() else 0
                        payload = {
                            "match": {"map_id": "m01", "strategy_id": "band_kjerag2", "layers": {"谢拉格": 4}},
                            "ocr": {
                                "round": rnd,
                                "money": money,
                                "level": 3,
                                "hp": 18,
                                "is_rest_phase": True,
                                "shop_expanded": True,
                            },
                            "board": {"cells": []},
                            "bench_slots": [],
                            "equip_slots": [],
                            "shop": [],
                            "shadow": {"deploy_cap": 8},
                        }
                        state_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                        if state_file.stat().st_mtime_ns == prev_ns:
                            os.utime(state_file, ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))

                    _write_disk(3, 10)
                    wctrl = StrongholdWebController(root_dir=root)
                    wctrl._current_cfg = {"brain": "rule", "focus_faction": "谢拉格"}
                    srv = create_server("127.0.0.1", 0, controller=wctrl)
                    th = threading.Thread(target=srv.serve_forever, daemon=True)
                    th.start()
                    base = f"http://127.0.0.1:{int(srv.server_address[1])}"

                    def _post(obj: dict) -> tuple[int, dict]:
                        req = urllib.request.Request(
                            f"{base}/api/ai-memory",
                            data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5.0) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))

                    try:
                        # 1) 锁定 round=10 与 money=99 并实例化 brain（记录 prev_ocr_round=3）
                        c0, b0 = _post({"round": 10, "money": 99, "trigger_predict": True})
                        self.assertEqual(c0, 200)
                        self.assertEqual(sorted(b0["locked_fields"]), ["money", "round"])
                        self.assertEqual(b0["ai_memory"]["ocr"]["round"], 10)

                        # 2) 外部推进磁盘至 round=8
                        time.sleep(0.01)
                        _write_disk(8, 10)

                        # 3) 局部解锁 round（保留 money=99 锁）
                        c1, b1 = _post(unlock_payload)
                        self.assertEqual(c1, 200)
                        self.assertEqual(b1["locked_fields"], ["money"])
                        self.assertEqual(b1["ai_memory"]["ocr"]["round"], 8)
                        self.assertEqual(b1["ai_memory"]["shadow"]["round"], 8)
                        self.assertEqual(b1["ai_memory"]["ocr"]["money"], 99)
                        if unlock_payload.get("trigger_predict"):
                            self.assertIn("predicted_action", b1)
                        self.assertIsNotNone(wctrl._shadow_controller._active_brain)
                        self.assertEqual(int(wctrl._shadow_controller._active_brain.env.round_num), 8)

                        disk1 = json.loads(state_file.read_text(encoding="utf-8"))
                        self.assertEqual(disk1["ocr"]["round"], 8)
                        self.assertEqual(disk1["shadow"]["round"], 8)
                        self.assertEqual(disk1["ocr"]["money"], 99)
                    finally:
                        srv.shutdown()
                        srv.server_close()
                        th.join(timeout=2.0)

    def test_m4_switch_brain_preserves_locked_deploy_cap_probe_g(self) -> None:
        """M4-r4: 校验 PROBE_G —— 锁定 deploy_cap=5 后外部磁盘更新且切换新建 brain，不覆写已锁定的 deploy_cap。"""
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            state_file = root / "debug" / "ai_memory_state.json"

            def _write_disk(rnd: int, deploy_cap: int) -> None:
                prev_ns = state_file.stat().st_mtime_ns if state_file.is_file() else 0
                payload = {
                    "match": {"map_id": "m01", "strategy_id": "band_kjerag2", "layers": {"谢拉格": 4}},
                    "ocr": {
                        "round": rnd,
                        "money": 10,
                        "level": 3,
                        "hp": 18,
                        "is_rest_phase": True,
                        "shop_expanded": True,
                    },
                    "board": {"cells": []},
                    "bench_slots": [],
                    "equip_slots": [],
                    "shop": [],
                    "shadow": {"deploy_cap": deploy_cap},
                }
                state_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                if state_file.stat().st_mtime_ns == prev_ns:
                    os.utime(state_file, ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))

            _write_disk(3, 8)
            wctrl = StrongholdWebController(root_dir=root)
            wctrl._current_cfg = {"brain": "rule", "focus_faction": "谢拉格"}
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                # 1) 在 谢拉格 brain 上锁定 deploy_cap=5 并触发预测（消费 _pending_brain_override）
                c0, b0 = _post({"deploy_cap": 5, "trigger_predict": True})
                self.assertEqual(c0, 200)
                self.assertEqual(b0["locked_fields"], ["deploy_cap"])
                self.assertEqual(b0["ai_memory"]["shadow"]["deploy_cap"], 5)

                # 2) 外部更新磁盘至 round=8, shadow.deploy_cap=8
                time.sleep(0.01)
                _write_disk(8, 8)

                # 3) 切换 focus_faction="乌萨斯" 新建 brain，同时仅提交 money=99 + trigger_predict=True
                wctrl._current_cfg["focus_faction"] = "乌萨斯"
                c1, b1 = _post({"money": 99, "trigger_predict": True})
                self.assertEqual(c1, 200)
                self.assertEqual(b1["locked_fields"], ["deploy_cap", "money"])
                self.assertEqual(b1["ai_memory"]["shadow"]["deploy_cap"], 5)
                self.assertEqual(b1["ai_memory"]["ocr"]["round"], 8)
                self.assertEqual(b1["ai_memory"]["ocr"]["money"], 99)
                self.assertIn("predicted_action", b1)
                self.assertEqual(int(wctrl._shadow_controller._active_brain.env.deploy_cap), 5)

                disk1 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(disk1["shadow"]["deploy_cap"], 5)
                self.assertEqual(disk1["ocr"]["round"], 8)

                # 4) 再次外部更新磁盘至 round=9, shadow.deploy_cap=8，并切换至 萨尔贡 新建 brain 且显式解锁 deploy_cap：此时应从磁盘恢复为 8
                time.sleep(0.01)
                _write_disk(9, 8)
                wctrl._current_cfg["focus_faction"] = "萨尔贡"
                c2, b2 = _post({"unlock": ["deploy_cap"], "trigger_predict": True})
                self.assertEqual(c2, 200)
                self.assertEqual(b2["locked_fields"], ["money"])
                self.assertEqual(b2["ai_memory"]["ocr"]["round"], 9)
                self.assertEqual(b2["ai_memory"]["shadow"]["deploy_cap"], 8)
                self.assertEqual(int(wctrl._shadow_controller._active_brain.env.deploy_cap), 8)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_nopred_lock_then_unlock_round_and_first_brain_init_preserves_locks(self) -> None:
        """M4-r5: 校验无预测先锁多字段后外部推进再 unlock=['round'] + trigger_predict=True 建脑，已锁字段不丢失。"""
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            state_file = root / "debug" / "ai_memory_state.json"

            def _write_disk(rnd: int, money: int, level: int, hp: int, frozen: bool, shop0: str) -> None:
                prev_ns = state_file.stat().st_mtime_ns if state_file.is_file() else 0
                payload = {
                    "match": {"map_id": "m01", "strategy_id": "band_kjerag2", "layers": {"谢拉格": 4}},
                    "ocr": {
                        "round": rnd,
                        "money": money,
                        "level": level,
                        "hp": hp,
                        "frozen": frozen,
                        "is_rest_phase": True,
                        "shop_expanded": True,
                    },
                    "board": {"cells": []},
                    "bench_slots": [],
                    "equip_slots": [],
                    "shop": [{"slot": 0, "name": shop0, "kind": "operator", "cost": 3, "bought": False}],
                    "shadow": {"deploy_cap": 8},
                }
                state_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                if state_file.stat().st_mtime_ns == prev_ns:
                    os.utime(state_file, ns=(prev_ns + 1_000_000, prev_ns + 1_000_000))

            _write_disk(3, 10, 2, 18, False, "截云")
            wctrl = StrongholdWebController(root_dir=root)
            wctrl._current_cfg = {"brain": "rule", "focus_faction": "谢拉格"}
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                # 1) 尚无任何 brain 时，先无预测锁定多字段
                c0, b0 = _post(
                    {
                        "round": 10,
                        "money": 99,
                        "level": 5,
                        "hp": 11,
                        "frozen": True,
                        "deploy_cap": 4,
                        "shop": [{"slot": 0, "name": "诗怀雅", "cost": 4}],
                        "trigger_predict": False,
                    }
                )
                self.assertEqual(c0, 200)
                self.assertEqual(
                    b0["locked_fields"],
                    ["deploy_cap", "frozen", "hp", "level", "money", "round", "shop"],
                )
                self.assertIsNone(wctrl._shadow_controller._active_brain)

                # 2) 外部磁盘推进至 round=8 及新状态
                time.sleep(0.01)
                _write_disk(8, 10, 2, 18, False, "截云")

                # 3) 解锁 round 并首次建脑预测
                c1, b1 = _post({"unlock": ["round"], "trigger_predict": True})
                self.assertEqual(c1, 200)
                self.assertEqual(
                    b1["locked_fields"],
                    ["deploy_cap", "frozen", "hp", "level", "money", "shop"],
                )
                self.assertIn("predicted_action", b1)
                mem1 = b1["ai_memory"]
                self.assertEqual(mem1["ocr"]["round"], 8)
                self.assertEqual(mem1["ocr"]["money"], 99)
                self.assertEqual(mem1["ocr"]["level"], 5)
                self.assertEqual(mem1["ocr"]["hp"], 11)
                self.assertIs(mem1["ocr"]["frozen"], True)
                self.assertEqual(mem1["shadow"]["deploy_cap"], 4)
                self.assertEqual(mem1["shop"][0]["name"], "诗怀雅")

                br = wctrl._shadow_controller._active_brain
                self.assertIsNotNone(br)
                self.assertEqual(int(br.env.round_num), 8)
                self.assertEqual(int(br.env.money), 99)
                self.assertEqual(int(br.env.level), 5)
                self.assertEqual(int(br.env.hp), 11)
                self.assertIs(bool(br.env.frozen), True)
                self.assertEqual(int(br.env.deploy_cap), 4)
                self.assertEqual(br.env.shop[0].name, "诗怀雅")
                self.assertEqual(int(br._override_round), 8)

                disk1 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(disk1["ocr"]["round"], 8)
                self.assertEqual(disk1["ocr"]["money"], 99)
                self.assertEqual(disk1["ocr"]["level"], 5)
                self.assertEqual(disk1["ocr"]["hp"], 11)
                self.assertIs(disk1["ocr"]["frozen"], True)
                self.assertEqual(disk1["shadow"]["deploy_cap"], 4)
                self.assertEqual(disk1["shop"][0]["name"], "诗怀雅")
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_m4_consecutive_nopred_locks_retained_on_first_predict_brain_init(self) -> None:
        """M4-r5: 校验连续两次 trigger_predict=False 锁定后首次 trigger_predict=True 建脑保留全部 3 项锁定值。"""
        import json
        import tempfile
        import threading
        import urllib.request
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            state_file = root / "debug" / "ai_memory_state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "match": {"map_id": "m01", "strategy_id": "band_kjerag2", "layers": {"谢拉格": 4}},
                        "ocr": {"round": 4, "money": 10, "level": 2, "hp": 18, "is_rest_phase": True, "shop_expanded": True},
                        "board": {"cells": []},
                        "bench_slots": [],
                        "equip_slots": [],
                        "shop": [],
                        "shadow": {"deploy_cap": 8},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            wctrl = StrongholdWebController(root_dir=root)
            wctrl._current_cfg = {"brain": "rule", "focus_faction": "谢拉格"}
            srv = create_server("127.0.0.1", 0, controller=wctrl)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{int(srv.server_address[1])}"

            def _post(obj: dict) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"{base}/api/ai-memory",
                    data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                c0, b0 = _post({"money": 99, "trigger_predict": False})
                self.assertEqual(c0, 200)
                self.assertEqual(b0["locked_fields"], ["money"])
                self.assertEqual(b0["ai_memory"]["ocr"]["money"], 99)

                c1, b1 = _post({"level": 5, "trigger_predict": False})
                self.assertEqual(c1, 200)
                self.assertEqual(b1["locked_fields"], ["level", "money"])
                self.assertEqual(b1["ai_memory"]["ocr"]["money"], 99)
                self.assertEqual(b1["ai_memory"]["ocr"]["level"], 5)
                self.assertIsNone(wctrl._shadow_controller._active_brain)

                c2, b2 = _post({"hp": 12, "trigger_predict": True})
                self.assertEqual(c2, 200)
                self.assertEqual(b2["locked_fields"], ["hp", "level", "money"])
                self.assertIn("predicted_action", b2)
                mem2 = b2["ai_memory"]
                self.assertEqual(mem2["ocr"]["money"], 99)
                self.assertEqual(mem2["ocr"]["level"], 5)
                self.assertEqual(mem2["ocr"]["hp"], 12)

                br = wctrl._shadow_controller._active_brain
                self.assertIsNotNone(br)
                self.assertEqual(int(br.env.money), 99)
                self.assertEqual(int(br.env.level), 5)
                self.assertEqual(int(br.env.hp), 12)

                disk2 = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(disk2["ocr"]["money"], 99)
                self.assertEqual(disk2["ocr"]["level"], 5)
                self.assertEqual(disk2["ocr"]["hp"], 12)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

    def test_titleless_promo_pick_detection_zero_gold_and_anti_false_positive(self) -> None:
        """复现 5090 实机三合一免费三选一（无「晋升/特招」标题）：左 3 格 no more + 右 3 格无标价同阶干员，0 金必解锁买牌且普通商店零误判。"""
        from agent.vision import OcrBox, StrongholdVision
        from env import ACT_BUY_START, ACT_END_BALANCED, ACT_FREEZE, ACT_REFRESH

        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 精确复现 5090 R10 (12:22:14) 实机 OCR：4 本 + 剩 0/2 金 + 左 3 空 no more + 右 3 无标价 5 阶神卡（阿米娅/贝洛内/Mon3tr）
        def _ocr_r10_promo(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0 and rect.w > 300:
                return [OcrBox("休整期 10", 540, 20, 120, 28)]
            if rect.x > 1000 and rect.y < 160:
                return [OcrBox("准备就绪", 1165, 103, 80, 24)]
            if rect.x > 1000 and rect.y > 600:
                return [OcrBox("收起", 1152, 654, 74, 30)]
            if rect.x > 1100 and 480 <= rect.y <= 560:
                return [OcrBox("0", 1189, 517, 18, 22)]
            if rect.y > 450 and rect.w > 800:
                return [
                    OcrBox("升级", 39, 643, 46, 27),
                    OcrBox("IV", 37, 584, 51, 36),
                    OcrBox("no mre", 178, 629, 42, 6),
                    OcrBox("no Iro", 338, 628, 47, 8),
                    OcrBox("no Iro", 502, 629, 39, 6),
                    OcrBox("阿米娅", 645, 666, 54, 21),
                    OcrBox("贝洛内", 808, 665, 53, 21),
                    OcrBox("Mon3tr", 969, 665, 63, 21),
                ]
            return []

        vis_r10 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_r10_promo)
        st_r10 = vis_r10.read_state(None, blank, read_shop=True)
        self.assertTrue(st_r10.in_promo_pick)
        self.assertEqual(sorted(st_r10.shop_cards.keys()), [3, 4, 5])
        self.assertEqual([st_r10.shop_cards[s].name for s in (3, 4, 5)], ["阿米娅", "贝洛内", "Mon3tr"])
        self.assertTrue(all(st_r10.shop_cards[s].price == 0 for s in (3, 4, 5)))

        # 同步到大脑：即使手里只有 0 金，in_promo_shop=True 且 3 张 5 阶神卡全解锁，刷新/冻结/结束全部锁死！
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain.sync_live_state(st_r10)
        self.assertTrue(brain.env.in_promo_shop)
        self.assertEqual(brain.env.money, 0)
        self.assertEqual([brain.env.shop[s].price for s in (3, 4, 5)], [0, 0, 0])
        mask = brain.env.action_mask()
        for s in (3, 4, 5):
            self.assertTrue(bool(mask[ACT_BUY_START + s]))
        self.assertFalse(bool(mask[ACT_REFRESH]))
        self.assertFalse(bool(mask[ACT_FREEZE]))
        self.assertFalse(bool(mask[ACT_END_BALANCED]))
        act, _ = brain.predict_action()
        self.assertIn(act, (ACT_BUY_START + 3, ACT_BUY_START + 4, ACT_BUY_START + 5))

        # 2) 6 本碰出 6 阶无标题（等阶不大于本数，靠左侧 >=2 个 no more + 右侧无标价同阶纯干员识别）
        def _ocr_lv6_promo(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0 and rect.w > 300:
                return [OcrBox("休整期 13", 540, 20, 120, 28)]
            if rect.x > 1000 and rect.y < 160:
                return [OcrBox("准备就绪", 1165, 103, 80, 24)]
            if rect.x > 1000 and rect.y > 600:
                return [OcrBox("收起", 1152, 654, 74, 30)]
            if rect.x > 1100 and 480 <= rect.y <= 560:
                return [OcrBox("1", 1189, 517, 18, 22)]
            if rect.y > 450 and rect.w > 800:
                return [
                    OcrBox("已满级", 39, 643, 56, 27),
                    OcrBox("ne mrre", 178, 629, 42, 6),
                    OcrBox("ne Fre", 339, 629, 45, 6),
                    OcrBox("no mre", 502, 629, 39, 6),
                    OcrBox("烛煌", 645, 666, 42, 21),
                    OcrBox("耀骑士临光", 808, 665, 86, 21),
                    OcrBox("荒芜拉普兰德", 969, 665, 102, 21),
                ]
            return []

        vis_lv6 = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_lv6_promo)
        st_lv6 = vis_lv6.read_state(None, blank, read_shop=True)
        self.assertTrue(st_lv6.in_promo_pick)
        self.assertEqual([st_lv6.shop_cards[s].price for s in (3, 4, 5)], [0, 0, 0])

        # 3) 负样本防误判：4 本普通商店手动买空左 3 格，右 3 格保留着带价格标签的普通卡 -> 绝不误判为免费三选一！
        def _ocr_normal_left_empty(_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
            if rect.y == 0 and rect.w > 300:
                return [OcrBox("休整期 8", 540, 20, 120, 28)]
            if rect.x > 1000 and rect.y < 160:
                return [OcrBox("准备就绪", 1165, 103, 80, 24)]
            if rect.x > 1000 and rect.y > 600:
                return [OcrBox("收起", 1152, 654, 74, 30)]
            if rect.y > 450 and rect.w > 800:
                return [
                    OcrBox("升级", 39, 643, 46, 27),
                    OcrBox("IV", 37, 584, 51, 36),
                    OcrBox("no mre", 178, 629, 42, 6),
                    OcrBox("no Iro", 338, 628, 47, 8),
                    OcrBox("3", 685, 550, 16, 18),
                    OcrBox("3", 848, 550, 16, 18),
                    OcrBox("3", 1010, 550, 16, 18),
                    OcrBox("奥尔佳", 645, 666, 54, 21),
                    OcrBox("忍冬", 808, 665, 42, 21),
                    OcrBox("赫拉格", 969, 665, 54, 21),
                ]
            return []

        vis_norm = StrongholdVision(self.geo, self.data_dir, ocr_fn=_ocr_normal_left_empty)
        st_norm = vis_norm.read_state(None, blank, read_shop=True)
        self.assertFalse(st_norm.in_promo_pick)

    def test_cross_step_promo_pick_fallback_and_hand_full_auto_sell(self) -> None:
        """校验跨步补证（买牌后商店突变为无价同阶干员自动解锁 0 金三选一）与满手牌自动腾位拿免费高阶卡。"""
        from agent.main import StrongholdAgentController
        from agent.vision import LiveScreenState, ShopSlotReading
        from env import ACT_BUY_START

        class _FakeJob:
            def __init__(self, val: Any):
                self._val = val

            def wait(self) -> "_FakeJob":
                return self

            def get(self) -> Any:
                return self._val

        class _FakeCtrl:
            def __init__(self, frame: np.ndarray):
                self.frame = frame
                self.taps: list[tuple[int, int]] = []
                self.swipes: list[tuple[int, int, int, int]] = []
                self.touch_downs: list[tuple[int, int]] = []

            def post_screencap(self) -> _FakeJob:
                return _FakeJob(self.frame)

            def post_click(self, x: int, y: int) -> _FakeJob:
                self.taps.append((int(x), int(y)))
                return _FakeJob(True)

            def post_swipe(self, x1: int, y1: int, x2: int, y2: int, _dur: int = 200) -> _FakeJob:
                self.swipes.append((int(x1), int(y1), int(x2), int(y2)))
                return _FakeJob(True)

            def post_touch_down(self, x: int, y: int, *_a: Any, **_kw: Any) -> _FakeJob:
                self.touch_downs.append((int(x), int(y)))
                return _FakeJob(True)

            def post_touch_move(self, *_a: Any, **_kw: Any) -> _FakeJob:
                return _FakeJob(True)

            def post_touch_up(self, *_a: Any, **_kw: Any) -> _FakeJob:
                return _FakeJob(True)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ctrl = StrongholdAgentController(data_dir=self.data_dir)
        ctrl.match_map_id = "m04"
        # 模拟 3 步状态序列：Step0 普通商店(买乌啾) -> Step1 跨步突变无价同阶3张但满手牌 -> Step2 腾位后 0 金拿下免费卡 -> Step3 结束
        states = [
            LiveScreenState(
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, in_promo_pick=False,
                round_num=8, money=3, level=4, upgrade_cost=9, refresh_cost=1, hand_full=False,
                shop_cards={
                    0: ShopSlotReading(0, "乌啾", "operator", False, (300, 620), 3),
                    1: ShopSlotReading(1, "真理", "operator", False, (450, 620), 1),
                    2: ShopSlotReading(2, "霜叶", "operator", False, (600, 620), 2),
                },
            ),
            # 注意：刻意让 in_promo_pick=False、且卡阶=3 <= level=4（连强证据A/B都不触发），纯测强证据C跨步补证 + 满手牌自动卖整备腾位！
            LiveScreenState(
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, in_promo_pick=False,
                round_num=8, money=0, level=4, upgrade_cost=9, refresh_cost=1, hand_full=True,
                shop_cards={
                    2: ShopSlotReading(2, "车尔尼", "operator", False, (670, 630), None),
                    4: ShopSlotReading(4, "卡涅利安", "operator", False, (830, 630), None),
                    5: ShopSlotReading(5, "极光", "operator", False, (990, 630), None),
                },
            ),
            LiveScreenState(
                width=1280, height=720, is_rest_phase=True, shop_expanded=True, in_promo_pick=True,
                round_num=8, money=0, level=4, upgrade_cost=9, refresh_cost=1, hand_full=False,
                shop_cards={
                    3: ShopSlotReading(3, "车尔尼", "operator", False, (670, 630), 0),
                    4: ShopSlotReading(4, "卡涅利安", "operator", False, (830, 630), 0),
                    5: ShopSlotReading(5, "极光", "operator", False, (990, 630), 0),
                },
            ),
            LiveScreenState(
                width=1280, height=720, is_rest_phase=False, is_ready=True, shop_expanded=False,
                round_num=8, money=0, level=4,
            ),
        ]
        state_idx = {"i": 0}

        def _fake_read_state(*_a: Any, **_kw: Any) -> LiveScreenState:
            idx = min(state_idx["i"], len(states) - 1)
            state_idx["i"] += 1
            return states[idx]

        ctrl.vision.read_state = _fake_read_state  # type: ignore[method-assign]
        ctrl.vision.find_hand_change_slot = lambda *_a, **_kw: (9, 10.0)  # type: ignore[method-assign]
        ctrl.vision.is_hand_full = lambda *_a, **_kw: False  # type: ignore[method-assign]
        ctrl._scan_bench_slots_safe = lambda *_a, **_kw: [0, 1]  # type: ignore[method-assign]
        ctrl._scan_equip_slots_safe = lambda *_a, **_kw: []  # type: ignore[method-assign]
        ctrl.live_bench_slots = [(0, "霜叶"), (1, "真理")]

        # 替换大脑首步固定买 #0 乌啾，后续用真实规则大脑选免费三选一
        brain = ctrl._get_brain("rule", "")
        orig_predict = brain.predict_action
        step_calls = {"n": 0}

        def _guided_predict() -> tuple[int, float]:
            step_calls["n"] += 1
            if step_calls["n"] == 1:
                return ACT_BUY_START + 0, 1.0
            return orig_predict()

        brain.predict_action = _guided_predict  # type: ignore[method-assign]
        # 加速单测，不真实 sleep
        from agent import actions as actions_mod
        orig_sleep = actions_mod.NativeMaaActions._sleep
        actions_mod.NativeMaaActions._sleep = lambda _self, _ms: None  # type: ignore[method-assign]
        orig_wait = actions_mod.__dict__.get("_unused")
        from agent import vision as vision_mod
        orig_wait_stab = vision_mod.ShopChangeDetector.wait_for_stability
        vision_mod.ShopChangeDetector.wait_for_stability = classmethod(lambda cls, fn, **_kw: fn())  # type: ignore[assignment]
        try:
            fake_c = _FakeCtrl(frame)
            res = ctrl.execute_rest_turn(
                None,
                fake_c,
                json.dumps({"brain": "rule", "dry_run": False, "auto_ready": False, "map_id": "m04"}),
            )
        finally:
            actions_mod.NativeMaaActions._sleep = orig_sleep  # type: ignore[method-assign]
            vision_mod.ShopChangeDetector.wait_for_stability = orig_wait_stab  # type: ignore[assignment]
            _ = orig_wait

        # 校验：Step1 满手牌时自动拖拽售出整备腾位（touch_down/move/up），Step2 0 金稳稳点中免费三选一干员（670/830/990, 630）！
        self.assertGreaterEqual(len(fake_c.touch_downs) + len(fake_c.swipes), 1, "满手牌遇三合一免费选牌应先卖整备腾位")
        self.assertNotIn((0, "霜叶"), ctrl.live_bench_slots, "最弱过渡干员霜叶应已被卖出腾出整备位")
        promo_taps = [pt for pt in fake_c.taps if pt[1] == 630 and pt[0] in (670, 830, 990)]
        self.assertGreaterEqual(len(promo_taps), 1, f"0金下应成功点击免费三选一卡片，实际点击={fake_c.taps}")
        self.assertTrue(any("买商店卡位#3" in a or "买商店卡位#4" in a or "买商店卡位#5" in a for a in res["actions"]))

    def test_m01_board_map_recognition_and_bounce_self_learning(self) -> None:
        """校验 m01 中央木箱地图识别（彻底根治 70% 截尾均值误丢木箱格）及实机撞箱弹回地形自学习闭环。"""
        import cv2
        from agent.main import StrongholdAgentController
        from agent.vision import StrongholdVision

        v_map = StrongholdVision(self.geo, self.data_dir)
        refs_doc = v_map._load_board_refs()
        self.assertIsNotNone(refs_doc)
        assert refs_doc is not None

        # 1) 构造高保真合成 m01 棋盘图（每个采样点涂上官方 m01 RGB 值 + 轻微实机光照偏色），校验 100% 锁死 m01 而非回退 m02！
        w0, h0 = 1280, 720
        tw, th = 400, 225
        synth = np.zeros((th, tw, 3), dtype=np.uint8)
        cam_corners = refs_doc["cameras"]["expanded"]
        src = np.array([p[0] for p in cam_corners], dtype=np.float32)
        dst = np.array([p[1] for p in cam_corners], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        pts, pts2 = [], []
        for r in range(5):
            for c in range(-1, 8):
                for sx, sy in ((0.32, 0.72), (0.72, 0.32)):
                    pts.append([c + sx, r + sy])
                    pts2.append([c + sx + 0.1, r + sy])
        p1 = cv2.perspectiveTransform(np.array([pts], dtype=np.float32), M)[0]
        p2 = cv2.perspectiveTransform(np.array([pts2], dtype=np.float32), M)[0]
        m01_ref = refs_doc["maps"]["m01"]["expanded"]
        for (nx, ny), (nx2, _), rgb in zip(p1, p2, m01_ref):
            cx, cy = int(nx * tw), int(ny * th)
            rad = max(2, int(abs(nx2 - nx) * tw))
            # 叠加轻微实机偏色 (+6, +4, -3) 模拟真实模拟器色彩差异
            bgr = (
                int(np.clip(rgb[2] - 3, 0, 255)),
                int(np.clip(rgb[1] + 4, 0, 255)),
                int(np.clip(rgb[0] + 6, 0, 255)),
            )
            synth[max(0, cy - rad) : min(th, cy + rad + 1), max(0, cx - rad) : min(tw, cx + rad + 1)] = bgr
        synth_hd = cv2.resize(synth, (w0, h0), interpolation=cv2.INTER_NEAREST)
        det_mid, det_sc, det_gap = v_map.recognize_board_map(synth_hd, shop_expanded=True)
        self.assertEqual(det_mid, "m01", f"应精准识别为 m01，实际={det_mid} (err={det_sc:.2f}, gap={det_gap:.2f})")
        self.assertGreaterEqual(det_gap, 5.0)

        # 纯黑/纯灰图仍严格返回 None 零误报
        for bad_val in (0, 128, 255):
            bad_img = np.full((720, 1280, 3), bad_val, dtype=np.uint8)
            bad_mid, _, _ = v_map.recognize_board_map(bad_img, shop_expanded=True)
            self.assertIsNone(bad_mid)

        # 若本地 third_party 存在 StrongholdAssistant 真实 m01 截图，同步真图回归验证
        real_m01 = (
            self.data_dir.parent.parent
            / "third_party"
            / "StrongholdAssistant"
            / "src"
            / "StrongholdAssistant.Tests"
            / "TestData"
            / "field-368-64.png"
        )
        if real_m01.is_file():
            raw_m01 = np.fromfile(str(real_m01), dtype=np.uint8)
            img_m01 = cv2.imdecode(raw_m01, cv2.IMREAD_COLOR)
            real_det, _, real_gap = v_map.recognize_board_map(img_m01, shop_expanded=True)
            self.assertEqual(real_det, "m01")
            self.assertGreaterEqual(real_gap, 5.0)

        # 2) 校验实机撞箱弹回地形自学习：远程被拉黑的障碍格同时避让近战与远程，近战拉黑格不误伤远程，新局/换图清空
        ctrl = StrongholdAgentController(data_dir=self.data_dir)
        brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
        brain.set_map("m02")
        ctrl._match_blocked_ranged_cells.add((3, 2))
        ctrl._match_blocked_melee_cells.add((2, 1))
        cands_r = StrongholdAgentController._build_unit_candidate_cells(
            brain, "截云", (), set(ctrl._match_blocked_ranged_cells), [(3, 2, "right"), (2, 1, "right"), (1, 1, "right")]
        )
        self.assertNotIn((3, 2), {(c, r) for c, r, _ in cands_r})
        cands_m = StrongholdAgentController._build_unit_candidate_cells(
            brain, "烈夏", (), ctrl._match_blocked_melee_cells | ctrl._match_blocked_ranged_cells, [(3, 2, "right"), (2, 1, "right"), (1, 2, "right")]
        )
        self.assertNotIn((3, 2), {(c, r) for c, r, _ in cands_m})
        self.assertNotIn((2, 1), {(c, r) for c, r, _ in cands_m})

        ctrl.reset_match_state()
        self.assertEqual(len(ctrl._match_blocked_melee_cells), 0)
        self.assertEqual(len(ctrl._match_blocked_ranged_cells), 0)

    def test_strategy_portrait_grid_recognition_and_active_portrait(self) -> None:
        """校验 61 策略头像特征库加载、4×4 含底行半截网格精准识图、「已选定策略」防误触及休整期右上头像识图。"""
        import cv2
        from agent.vision import OcrBox, StrongholdVision

        vis = StrongholdVision(self.geo, self.data_dir)
        bank = vis._load_strategy_portrait_bank()
        self.assertIsNotNone(bank, "应成功加载 strategy_portraits_v2.npz 特征库")
        assert bank is not None
        ids_list = bank["ids"]
        bgr32 = bank["bgr32"]
        self.assertGreaterEqual(len(ids_list), 61)

        # 1) 合成 1280x720 选策页 4x4 策略头像网格（带实机青绿偏色 + 第 4 行底部截断），校验 16/16 命中！
        pick_ids = [
            "band_amiya", "band_sarkazb", "band_cannot", "band_ioleta",
            "band_weakness", "band_smith", "band_amedic", "band_pith",
            "band_bonus", "band_lmlee", "band_victoria", "band_sargon",
            "band_kjerag", "band_mlynar", "band_siracusa", "band_closeout",
        ]
        id_to_idx = {sid: i for i, sid in enumerate(ids_list)}
        canvas = np.full((720, 1280, 3), (12, 16, 10), dtype=np.uint8)
        x0, y0, pitch_x, pitch_y, dia = 640, 220, 136, 134, 114
        yy, xx = np.ogrid[:dia, :dia]
        circ_mask = ((xx - dia / 2.0) ** 2 + (yy - dia / 2.0) ** 2) <= (dia * 0.46) ** 2
        for idx, sid in enumerate(pick_ids):
            r_i, c_i = divmod(idx, 4)
            cx = x0 + c_i * pitch_x
            cy = y0 + r_i * pitch_y
            patch = cv2.resize(bgr32[id_to_idx[sid]], (dia, dia), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            # 叠加轻微实机青绿 CRT 偏色
            patch[:, :, 0] = np.clip(patch[:, :, 0] * 0.96 + 8.0, 0, 255)
            patch[:, :, 1] = np.clip(patch[:, :, 1] * 1.04 + 12.0, 0, 255)
            patch[:, :, 2] = np.clip(patch[:, :, 2] * 0.90 + 4.0, 0, 255)
            patch_u8 = patch.astype(np.uint8)
            y_start = cy - dia // 2
            x_start = cx - dia // 2
            for dy in range(dia):
                py = y_start + dy
                if 0 <= py < 676:  # 模拟第 4 行底部被滚动框裁切
                    row_m = circ_mask[dy]
                    canvas[py, x_start : x_start + dia][row_m] = patch_u8[dy][row_m]

        found = vis.scan_strategy_grid_portraits(canvas, detail_expanded=False)
        found_ids = [c.strategy_id for c in found]
        self.assertEqual(len(found_ids), 16, f"应完整识别 16 个含截断底行头像，实际={found_ids}")
        self.assertEqual(set(found_ids), set(pick_ids))
        self.assertTrue(all(c.source == "portrait" and c.score >= 0.65 for c in found))

        # 2) 「已选定策略」等待页（顶部仍有 2/3 选择策略）必须返回 False，严禁重复点击！
        orig_ocr = vis._run_ocr
        try:
            vis._run_ocr = lambda _ctx, _img, roi: (  # type: ignore[method-assign]
                [OcrBox("2/3 选择策略", 500, 20, 180, 40)]
                if roi.y == 0
                else [OcrBox("已选定策略", 960, 280, 180, 50), OcrBox("暴躁铁皮", 780, 460, 120, 40)]
            )
            is_pg, cands_done, _btn = vis.read_strategy_pick_screen(None, canvas)
            self.assertFalse(is_pg)
            self.assertEqual(cands_done, [])
        finally:
            vis._run_ocr = orig_ocr  # type: ignore[method-assign]

        # 3) 若本地 third_party 存在官方真实休整期截图，校验右上角圆形头像秒认策略
        real_board = (
            self.data_dir.parent.parent
            / "third_party"
            / "StrongholdAssistant"
            / "src"
            / "StrongholdAssistant.Tests"
            / "TestData"
            / "strategy-board.jpg"
        )
        if real_board.is_file():
            img_b = cv2.imdecode(np.fromfile(str(real_board), dtype=np.uint8), cv2.IMREAD_COLOR)
            sid_b, sc_b, mg_b = vis.read_active_strategy_portrait(img_b)
            self.assertEqual(sid_b, "band_mech")
            self.assertGreaterEqual(sc_b, 0.85)
            self.assertGreaterEqual(mg_b, 0.20)

    def test_scrollable_strategy_picker_locked_fallback_and_toggle(self) -> None:
        """校验自动选策独立开关、翻页扫描寻找目标策略、未解锁自动切换次优策略重试闭环。"""
        import tempfile
        from agent import actions as actions_mod
        from agent import vision as vision_mod
        from agent.main import StrongholdAgentController
        from agent.vision import StrategyCandidateReading

        class _DoneJob:
            def __init__(self, val: Any = None) -> None:
                self._val = val

            def wait(self) -> "_DoneJob":
                return self

            def get(self) -> Any:
                return self._val

        class _SeqCtrl:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self.frames = frames
                self.idx = 0
                self.taps: list[tuple[int, int]] = []
                self.drags: list[tuple[int, int]] = []

            def post_screencap(self) -> _DoneJob:
                f = self.frames[min(self.idx, len(self.frames) - 1)]
                return _DoneJob(f)

            def post_click(self, x: int, y: int) -> _DoneJob:
                self.taps.append((int(x), int(y)))
                return _DoneJob(True)

            def post_touch_down(self, x: int, y: int, *_a: Any, **_kw: Any) -> _DoneJob:
                self.drags.append((int(x), int(y)))
                return _DoneJob(True)

            def post_touch_move(self, _x: int, _y: int, *_a: Any, **_kw: Any) -> _DoneJob:
                return _DoneJob(True)

            def post_touch_up(self, *_a: Any, **_kw: Any) -> _DoneJob:
                # 每次拖拽翻页完成推进到下一屏帧
                if self.idx + 1 < len(self.frames):
                    self.idx += 1
                return _DoneJob(True)

        with tempfile.TemporaryDirectory() as td:
            mc_path = Path(td) / "manual_control.json"
            ctrl = StrongholdAgentController(data_dir=self.data_dir)
            ctrl._control_path = mc_path

            # 1) 独立开关 auto_pick_strategy=False 时，即使处于选策页也绝不触发识图与点击
            mc_path.write_text(json.dumps({"paused": False, "auto_pick_strategy": False}), encoding="utf-8")
            blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            orig_read = ctrl.vision.read_strategy_pick_screen
            orig_scan = ctrl.vision.scan_strategy_grid_portraits
            orig_detail = ctrl.vision.read_strategy_detail_panel
            orig_sleep = actions_mod.NativeMaaActions._sleep
            orig_stab = vision_mod.ShopChangeDetector.wait_for_stability

            p0 = np.full((720, 1280, 3), 10, dtype=np.uint8)
            p1 = np.full((720, 1280, 3), 20, dtype=np.uint8)

            page0_cands = [
                StrategyCandidateReading("band_cannot", "利滚利", "坎诺特", 27, (700, 240), score=0.90, source="portrait"),
                StrategyCandidateReading("band_lmlee", "得闲饮茶", "老鲤", 27, (840, 240), score=0.88, source="portrait"),
            ]
            page1_cands = [
                StrategyCandidateReading("band_kjerag2", "不融信念", "耶拉", 23, (700, 380), score=0.92, source="portrait"),
                StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (840, 380), score=0.91, source="portrait"),
            ]

            try:
                ctrl.vision.read_strategy_pick_screen = lambda _ctx, _img: (True, list(page0_cands), None)  # type: ignore[method-assign]
                hit_off, _ = ctrl.detect_strategy_screen(None, blank)
                self.assertFalse(hit_off, "关闭 auto_pick_strategy 开关后应跳过选策检测")
                res_off = ctrl.execute_pick_strategy(
                    None, _SeqCtrl([p0]), json.dumps({"brain": "rule"}), fallback_box=(960, 600, 220, 70)
                )
                self.assertEqual(res_off.get("reason"), "paused")

                # 2) 开启开关 + 规则谢拉格专精：Page 0 无耶拉 -> 自动下翻 1 页命中耶拉 -> 模拟耶拉未解锁(confirm_lit=False) -> 自动降级改选阿米娅并点击确认！
                mc_path.write_text(json.dumps({"paused": False, "auto_pick_strategy": True}), encoding="utf-8")
                hit_on, _ = ctrl.detect_strategy_screen(None, p0)
                self.assertTrue(hit_on)

                def _fake_scan(img: np.ndarray, *, detail_expanded: bool = False) -> list[StrategyCandidateReading]:
                    if int(img[0, 0, 0]) == 20:
                        if detail_expanded:
                            return [
                                StrategyCandidateReading("band_kjerag2", "不融信念", "耶拉", 23, (500, 380), score=0.92, source="portrait"),
                                StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (620, 380), score=0.91, source="portrait"),
                            ]
                        return list(page1_cands)
                    return list(page0_cands)

                detail_calls = {"n": 0}

                def _fake_detail(_ctx: Any, _img: np.ndarray) -> tuple[str | None, tuple[int, int] | None, bool]:
                    detail_calls["n"] += 1
                    if detail_calls["n"] == 1:
                        return "band_kjerag2", (1050, 620), False  # 模拟耶拉尚未解锁，确认键灰暗
                    return "band_amiya", (1050, 620), True  # 次优阿米娅确认键亮起

                ctrl.vision.scan_strategy_grid_portraits = _fake_scan  # type: ignore[method-assign]
                ctrl.vision.read_strategy_detail_panel = _fake_detail  # type: ignore[method-assign]
                actions_mod.NativeMaaActions._sleep = lambda _self, _ms: None  # type: ignore[method-assign]
                vision_mod.ShopChangeDetector.wait_for_stability = classmethod(lambda cls, fn, **_kw: fn())  # type: ignore[assignment]

                seq = _SeqCtrl([p0, p1])
                res = ctrl.execute_pick_strategy(
                    None,
                    seq,
                    json.dumps({"brain": "rule", "focus_faction": "谢拉格", "dry_run": False}),
                )
                self.assertEqual(res["scrolls"], 1, "Page 1 命中耶拉后应立即停翻，仅下翻 1 次")
                self.assertIn("band_kjerag2", ctrl._unavailable_strategies, "未解锁策略应记入本局不可用黑名单")
                self.assertEqual(res["picked"], "band_amiya", "耶拉未解锁后应自动改选次优阿米娅")
                self.assertEqual(ctrl.match_strategy_id, "band_amiya")
                self.assertEqual(seq.taps, [(700, 380), (620, 380), (1050, 620)])
            finally:
                ctrl.vision.read_strategy_pick_screen = orig_read  # type: ignore[method-assign]
                ctrl.vision.scan_strategy_grid_portraits = orig_scan  # type: ignore[method-assign]
                ctrl.vision.read_strategy_detail_panel = orig_detail  # type: ignore[method-assign]
                actions_mod.NativeMaaActions._sleep = orig_sleep  # type: ignore[method-assign]
                vision_mod.ShopChangeDetector.wait_for_stability = orig_stab  # type: ignore[assignment]

    def test_ui_removed_sync_button_and_short_strategy_names(self) -> None:
        """校验已删除 5090 同步按钮、精简策略与阵营下拉名、且自动选策开关与后端 manual_control 完整联动。"""
        import tempfile
        from web_ui import StrongholdWebController

        with tempfile.TemporaryDirectory() as td:
            ctrl = StrongholdWebController()
            ctrl.control_file = Path(td) / "manual_control.json"
            mc0 = ctrl.get_manual_control()
            self.assertTrue(mc0["auto_pick_strategy"])
            ok, _msg, mc1 = ctrl.update_manual_control({"auto_pick_strategy": False})
            self.assertTrue(ok)
            self.assertFalse(mc1["auto_pick_strategy"])
            self.assertFalse(ctrl.get_manual_control()["auto_pick_strategy"])

        html = workbench_sources(ROOT / "ui")
        self.assertNotIn("btnSyncModel", html)
        self.assertNotIn("syncModel(", html)
        self.assertNotIn("从 5090 同步最新模型", html)
        self.assertIn("chkAutoPickStrategy", html)
        self.assertIn("auto_pick_strategy", html)
        self.assertNotIn("（${s.hp}血", html)
        self.assertNotIn("(${s.id})", html)
        self.assertNotIn("被 Ban/避开时自动降级通才", html)

        # 确认 web_ui.py 依然不含裸半角波浪号
        web_src = (ROOT / "web_ui.py").read_text(encoding="utf-8")
        self.assertNotIn("~", web_src)

    def test_cleanup_debug_cache_truncates_locked_maafw_log_and_custom_select_ui(self) -> None:
        """校验 Windows 句柄占用 maafw.log 时原地 truncate(0) 释放空间，以及纯 DOM 下拉框与桌面端 GPU 标志修复。"""
        import tempfile
        from agent.main import cleanup_debug_cache

        with tempfile.TemporaryDirectory() as td:
            dbg = Path(td)
            main_log = dbg / "maafw.log"
            bak_log = dbg / "maafw.bak.2026.12.04-15.41.42.647.log"
            mc_file = dbg / "manual_control.json"
            main_log.write_bytes(b"A" * (2 * 1024 * 1024))
            bak_log.write_bytes(b"B" * (2 * 1024 * 1024))
            mc_file.write_text('{"auto_pick_strategy": true}', encoding="utf-8")

            # 故意保持打开 maafw.log 文件句柄（复现 Windows 下 desktop_app/run_live 锁定 maafw.log 导致 unlink 报 WinError 32）
            with open(main_log, "r+b") as _locked_handle:
                stats = cleanup_debug_cache(dbg, clear_all=True)

            self.assertFalse(bak_log.exists(), "轮转历史日志应被直接删除")
            self.assertTrue(mc_file.is_file(), "manual_control.json 必须被永久保护")
            self.assertEqual(main_log.stat().st_size if main_log.exists() else 0, 0, "被占用的 maafw.log 应被原地截断至 0 字节")
            self.assertGreaterEqual(stats["freed_mb"], 3.9)
            self.assertLessEqual(stats["remaining_mb"], 0.05)

        html = workbench_sources(ROOT / "ui")
        self.assertIn("enhanceAllSelects()", html)
        self.assertIn("cselect-menu", html)
        self.assertIn("color-scheme: dark", html)

        desk_src = (ROOT / "desktop_app.py").read_text(encoding="utf-8")
        self.assertIn("_is_offscreen_or_headless", desk_src)

    def test_manual_map_selection_startup_hot_sync_and_cross_round_persistence(self) -> None:
        """校验人工选图全链路：启动 --map 立即锁图、战斗/休整期热切地图跨回合不丢失、切回自动正确解锁及前端联动。"""
        import tempfile
        from agent.main import StrongholdAgentController
        from agent.vision import LiveScreenState
        from web_ui import StrongholdWebController

        class _FakeJob:
            def __init__(self, v: Any = None) -> None:
                self._v = v

            def wait(self) -> "_FakeJob":
                return self

            def get(self) -> Any:
                return self._v

        class _FakeCtrl:
            def __init__(self, frame: np.ndarray) -> None:
                self._f = frame

            def post_screencap(self) -> _FakeJob:
                return _FakeJob(self._f)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ctrl = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=td_p / "last_self_check.png",
                state_path=td_p / "ai_memory_state.json",
                control_path=td_p / "manual_control.json",
                override_path=td_p / "memory_override.json",
            )
            orig_read = ctrl.vision.read_state

            def _make_state(rnd: int) -> LiveScreenState:
                return LiveScreenState(
                    width=1280,
                    height=720,
                    is_rest_phase=True,
                    is_ready=False,
                    round_num=rnd,
                    money=0,
                    level=3,
                    shop_expanded=True,
                    shop_cards={},
                )

            try:
                # 1) 启动前指定 --map m09：必须立刻锁定 match_map_id 与 brain.env.map_data，快照 map_locked=True
                ctrl.vision.read_state = lambda _c, _i, **_kw: _make_state(1)  # type: ignore[method-assign]
                ctrl.execute_rest_turn(
                    None,
                    _FakeCtrl(frame),
                    json.dumps({"brain": "rule", "map_id": "m09", "dry_run": True, "auto_ready": False}),
                )
                self.assertEqual(ctrl.match_map_id, "m09")
                self.assertIsNotNone(ctrl._active_brain)
                assert ctrl._active_brain is not None
                self.assertEqual(ctrl._active_brain.env.map_data.map_id, "m09")
                snap1 = json.loads((td_p / "ai_memory_state.json").read_text(encoding="utf-8"))
                self.assertEqual(snap1["match"]["map_id"], "m09")
                self.assertTrue(snap1["match"]["map_locked"])

                # 2) 运行中通过左侧 #selMap 热切地图（模拟 R6 战斗期写入 memory_override.json -> 进 R7 -> 再进 R8 全程不丢！）
                ctrl.reset_match_state()
                self.assertIsNone(ctrl.match_map_id)
                self.assertIsNone(ctrl._manual_map_id)
                ctrl.vision.read_state = lambda _c, _i, **_kw: _make_state(6)  # type: ignore[method-assign]
                ctrl.execute_rest_turn(
                    None,
                    _FakeCtrl(frame),
                    json.dumps({"brain": "rule", "dry_run": True, "auto_ready": False}),
                )
                # R6 战斗中主人手动改选 m10
                (td_p / "memory_override.json").write_text(
                    json.dumps({"match": {"map_id": "m10"}}, ensure_ascii=False), encoding="utf-8"
                )
                ctrl.vision.read_state = lambda _c, _i, **_kw: _make_state(7)  # type: ignore[method-assign]
                ctrl.execute_rest_turn(
                    None,
                    _FakeCtrl(frame),
                    json.dumps({"brain": "rule", "dry_run": True, "auto_ready": False}),
                )
                self.assertEqual(ctrl._manual_map_id, "m10")
                self.assertEqual(ctrl.match_map_id, "m10")
                self.assertEqual(ctrl._active_brain.env.map_data.map_id, "m10")

                # 进入 R8（跨回合解锁 per-round 锁后，手动选图依然持久化保留！）
                ctrl.vision.read_state = lambda _c, _i, **_kw: _make_state(8)  # type: ignore[method-assign]
                ctrl.execute_rest_turn(
                    None,
                    _FakeCtrl(frame),
                    json.dumps({"brain": "rule", "dry_run": True, "auto_ready": False}),
                )
                self.assertEqual(ctrl._manual_map_id, "m10")
                self.assertEqual(ctrl.match_map_id, "m10")
                self.assertEqual(ctrl._active_brain.env.map_data.map_id, "m10")

                # 3) 切回「自动 / 默认地图」发送 unlock=["map_id"] -> 立即清空手动地图锁
                (td_p / "memory_override.json").write_text(
                    json.dumps({"unlock": ["map_id"]}, ensure_ascii=False), encoding="utf-8"
                )
                ctrl.load_pending_memory_override()
                self.assertIsNone(ctrl._manual_map_id)
                self.assertIsNone(ctrl.match_map_id)
            finally:
                ctrl.vision.read_state = orig_read  # type: ignore[method-assign]

            # 4) WebController POST /api/ai-memory 同步更新快照、override 文件与 current_cfg
            wctrl = StrongholdWebController()
            wctrl.override_file = td_p / "w_override.json"
            wctrl.ai_state_file = td_p / "w_state.json"
            wctrl.control_file = td_p / "w_control.json"
            wctrl._shadow_controller = None
            ok, code, resp = wctrl.apply_ai_memory_patch({"match": {"map_id": "m09"}})
            self.assertTrue(ok)
            self.assertEqual(code, 200)
            self.assertEqual(resp["ai_memory"]["match"]["map_id"], "m09")
            self.assertTrue(resp["ai_memory"]["match"]["map_locked"])
            self.assertEqual(wctrl._current_cfg.get("map_id"), "m09")
            self.assertTrue(wctrl.override_file.is_file())

        html = workbench_sources(ROOT / "ui")
        self.assertIn('id="selMap" onchange="onSelMapChange()"', html)
        self.assertIn("async function onSelMapChange()", html)

    def test_ethan_auto_flip_onnx_brain_and_main_safe_skip(self) -> None:
        from agent.onnx_brain import _infer_model_focus_hint
        from env import (
            ACT_BUY_START,
            ACT_END_BALANCED,
            ACT_REFRESH,
            ACT_SELL_START,
            EquipInst,
            ShopCard,
            UnitInst,
        )

        # 1) 文件名前缀推断（绝不污染通才与兜底模型）
        self.assertEqual(_infer_model_focus_hint(Path("models/coop/yan_v7_sb.onnx")), "炎")
        self.assertEqual(_infer_model_focus_hint(Path("models/ursus_v7_2801.onnx")), "乌萨斯")
        self.assertEqual(_infer_model_focus_hint(Path("models/coop/siracusa_v7_sb.onnx")), "叙拉古")
        self.assertIsNone(_infer_model_focus_hint(Path("models/generalist_v7_2801.onnx")))
        self.assertIsNone(_infer_model_focus_hint(Path("models/best.onnx")))

        class _StubSession:
            def __init__(self, pref_action: int, n_act: int = 56, boom: bool = False):
                self.pref_action = pref_action
                self.n_act = n_act
                self.boom = boom

            def run(self, _outputs, inputs):
                if self.boom:
                    raise RuntimeError("simulated ORT failure")
                logits = np.full((1, self.n_act), -2.0, dtype=np.float32)
                logits[0, self.pref_action] = 9.0
                return logits, np.array([1.25], dtype=np.float32)

        br = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=None, data_dir=self.data_dir)
        br.model_obs_dim = 1227
        br.model_num_actions = 56
        br.session = _StubSession(ACT_REFRESH)
        br._model_focus_hint = "炎"
        br._sync_env_v7_mode()
        self.assertIsNone(br.focus_faction)  # 绝不修改 self.focus_faction

        cat = br.env.catalog
        ethan_spec = cat.operators["伊桑"]
        yan_ops = [o for o in cat.operators.values() if (not o.is_diy) and "炎" in o.core_covenants]
        non_yan = [
            o for o in cat.operators.values()
            if (not o.is_diy) and o.name != "伊桑" and "炎" not in o.core_covenants and "调和" not in o.all_covenants
        ]

        def _make_empty_shop() -> list[ShopCard]:
            return [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(6)]

        def _setup_board(n_yan: int = 4) -> None:
            br.env.round_num = 6
            br.env.level = 4
            br.env.steps_this_round = 1
            br.env.upgrade_cost = 6
            br.env.money = 10
            br.env.strategy_id = "band_amiya"
            br.env._deploy_cap = n_yan
            br.env.board = [UnitInst(spec=o, elite=False) for o in yan_ops[:n_yan]]
            br.env.bench = []
            br.env._saved_shop_before_promo = None
            br.env.in_placement_phase = False
            br._ethan_flip_round = 6
            br._ethan_flips_this_round = 0
            br._pending_ethan_flip_cov = None

        # 2) 刷店前自动买伊桑 -> apply_shadow_action -> 下步最高优先即卖！
        _setup_board(4)
        shop = _make_empty_shop()
        shop[2] = ShopCard(slot=2, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec)
        br.env.shop = shop
        act_buy, _ = br.predict_action()
        self.assertEqual(act_buy, ACT_BUY_START + 2)
        self.assertIn("伊桑", br.last_ethan_action_note)

        br.apply_shadow_action(act_buy)
        self.assertEqual(br._pending_ethan_flip_cov, "炎")
        self.assertTrue(any(u.spec.name == "伊桑" for u in br.env.bench))
        e_idx = next(i for i, u in enumerate(br.env.bench) if u.spec.name == "伊桑")

        act_sell, _ = br.predict_action()
        self.assertEqual(act_sell, ACT_SELL_START + e_idx)
        self.assertIn("立刻售出", br.last_ethan_action_note)

        br.apply_shadow_action(act_sell)
        self.assertEqual(br._ethan_flips_this_round, 1)
        self.assertIsNone(br._pending_ethan_flip_cov)

        # 3) 已穿装伊桑绝不自动售出
        _setup_board(4)
        eq_any = next(iter(cat.equipments.values()))
        br.env.bench = [UnitInst(spec=ethan_spec, elite=False, equips=[EquipInst(spec=eq_any, elite=False)])]
        br.env.shop = _make_empty_shop()
        act_eq, _ = br.predict_action()
        self.assertEqual(act_eq, ACT_REFRESH)

        # 4) 单回合上限 4 次，跨回合自动清零
        _setup_board(4)
        br._ethan_flips_this_round = 4
        br.env.bench = [UnitInst(spec=ethan_spec, elite=False)]
        br.env.shop = _make_empty_shop()
        self.assertEqual(br.predict_action()[0], ACT_REFRESH)
        br.env.round_num = 7
        self.assertEqual(br.predict_action()[0], ACT_SELL_START + 0)

        # 5) 坎诺特 R1-R13 利息保护（留 >= 5 金）
        _setup_board(4)
        br.env.strategy_id = "band_cannot"
        br.env.round_num = 8
        br.env.money = 7  # 7 - 3 = 4 < 5
        shop_c = _make_empty_shop()
        shop_c[0] = ShopCard(slot=0, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec)
        br.env.shop = shop_c
        self.assertEqual(br.predict_action()[0], ACT_REFRESH)
        br.env.money = 8  # 8 - 3 = 5 >= 5
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 0)

        # 6) 同店让路：存在未拥有本家核心 / 直接三合一 / 0 费卡时不抢买伊桑
        _setup_board(3)
        shop_p = _make_empty_shop()
        shop_p[0] = ShopCard(slot=0, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec)
        shop_p[1] = ShopCard(slot=1, kind="operator", name=yan_ops[3].name, tier=yan_ops[3].tier, price=3, op_spec=yan_ops[3])
        br.env.shop = shop_p
        self.assertEqual(br.predict_action()[0], ACT_REFRESH)

        # 7) 通才模型须已激活 >= 3 人一阶核心才买伊桑
        _setup_board(2)
        br._model_focus_hint = None
        shop_g = _make_empty_shop()
        shop_g[0] = ShopCard(slot=0, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec)
        br.env.shop = shop_g
        self.assertEqual(br.predict_action()[0], ACT_REFRESH)
        _setup_board(3)
        br.env.shop = shop_g
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 0)

        # 8) 晋升三选一兜底：无本家核心/调和/三合一时改拿伊桑；有本家核心时尊重原模型
        br._model_focus_hint = "炎"
        _setup_board(4)
        br.session = _StubSession(ACT_BUY_START + 0)
        br.env._saved_shop_before_promo = _make_empty_shop()
        promo_no_core = _make_empty_shop()
        promo_no_core[0] = ShopCard(slot=0, kind="operator", name=non_yan[0].name, tier=2, price=0, op_spec=non_yan[0])
        promo_no_core[1] = ShopCard(slot=1, kind="operator", name="伊桑", tier=ethan_spec.tier, price=0, op_spec=ethan_spec)
        br.env.shop = promo_no_core
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 1)

        promo_has_core = _make_empty_shop()
        promo_has_core[0] = ShopCard(slot=0, kind="operator", name=yan_ops[4].name, tier=yan_ops[4].tier, price=0, op_spec=yan_ops[4])
        promo_has_core[1] = ShopCard(slot=1, kind="operator", name="伊桑", tier=ethan_spec.tier, price=0, op_spec=ethan_spec)
        br.env.shop = promo_has_core
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 0)

        # 9) 回合末尾款兜底 2c-bis 买入伊桑
        _setup_board(4)
        br.session = _StubSession(ACT_END_BALANCED)
        br.env.money = 3
        shop_e = _make_empty_shop()
        shop_e[4] = ShopCard(slot=4, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec)
        br.env.shop = shop_e
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 4)

        # 10) ORT 推理异常时仍完整触发异常回退规则老师（绝不被伊桑即卖拦截吞掉异常）
        _setup_board(4)
        br.env.bench = [UnitInst(spec=ethan_spec, elite=False)]
        br.session = _StubSession(ACT_REFRESH, boom=True)
        br.predict_action()
        self.assertIsNone(br.session)
        self.assertIsNone(br._model_focus_hint)

        # 11) main.py 实机防盲卖伊桑护栏存在性校验
        main_src = (ROOT / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("[伊桑安全跳过]", main_src)
        self.assertIn("[伊桑即买即卖]", main_src)

    def test_coop_tab_catalog_and_model_path_whitelist(self) -> None:
        import tempfile
        from web_ui import COOP_MODEL_DISPLAY_CATALOG, MODEL_DISPLAY_CATALOG, StrongholdWebController

        self.assertEqual(COOP_MODEL_DISPLAY_CATALOG, {})
        self.assertEqual(
            set(MODEL_DISPLAY_CATALOG.keys()),
            {"solo20_junge_tiny3.onnx", "solo20_tiny3_recruit.onnx", "solo20_tiny3_facing.onnx"},
        )

        with tempfile.TemporaryDirectory() as td:
            root_p = Path(td)
            (root_p / "models" / "coop").mkdir(parents=True)
            (root_p / "models" / "sub").mkdir(parents=True)
            (root_p / "models" / "solo20_junge_tiny3.onnx").write_bytes(b"stub")
            (root_p / "models" / "best.onnx").write_bytes(b"stub")
            (root_p / "models" / "sub" / "evil.onnx").write_bytes(b"stub")
            (root_p / "models" / "coop" / "ursus_v7_sb.onnx").write_bytes(b"stub")
            (root_p / "models" / "coop" / "yan_v7_sb.onnx").write_bytes(b"stub")
            (root_p / "models" / "coop" / ".hidden.onnx").write_bytes(b"stub")
            (root_p / "evil.onnx").write_bytes(b"stub")

            wctrl = StrongholdWebController(root_dir=root_p)
            meta = wctrl.get_meta()

            # 旧模型仅保留在磁盘，不能进入任一选择器。
            self.assertEqual(meta["models"], [])
            self.assertEqual(meta["coop_models"], [])
            self.assertEqual((root_p / "models" / "solo20_junge_tiny3.onnx").read_bytes(), b"stub")

            # 严格白名单与目录穿越防护仍保留对显式磁盘权重的兼容校验
            self.assertEqual(wctrl._resolve_allowed_model_rel("best.onnx"), "models/best.onnx")
            self.assertEqual(wctrl._resolve_allowed_model_rel("models/best.onnx"), "models/best.onnx")
            self.assertEqual(wctrl._resolve_allowed_model_rel("models/coop/yan_v7_sb.onnx"), "models/coop/yan_v7_sb.onnx")
            self.assertEqual(wctrl._resolve_allowed_model_rel(r"models\coop\yan_v7_sb.onnx"), "models/coop/yan_v7_sb.onnx")
            for bad in (
                "",
                "../evil.onnx",
                "models/../evil.onnx",
                "models/coop/../../evil.onnx",
                "models/coop/../best.onnx",
                "models/sub/evil.onnx",
                "models/coop/.hidden.onnx",
                "models/coop/not_found.onnx",
                "/etc/passwd",
                "C:/evil.onnx",
                "models/best.txt",
            ):
                self.assertIsNone(wctrl._resolve_allowed_model_rel(bad), f"应拒绝非法路径: {bad!r}")

        # 前端双分页（常规托管 + 预设阵容）、双分区决策大脑（单人兜底 / 4人叠层）与右侧候补拖放校验
        html = workbench_sources(ROOT / "ui")
        self.assertIn('role="tablist" focusgroup="tablist nomemory"', html)
        self.assertIn('id="tabMain" role="tab" aria-selected="true" focusgroupstart', html)
        self.assertIn('id="tabPreset" role="tab" aria-selected="false"', html)
        self.assertNotIn('id="tabCoop"', html)
        self.assertNotIn('id="panelCoop"', html)
        self.assertIn('id="panelMain" class="tab-panel-shell" role="tabpanel" aria-labelledby="tabMain"', html)
        self.assertIn('id="panelPreset" class="tab-panel-shell" role="tabpanel" aria-labelledby="tabPreset" hidden="until-found"', html)
        self.assertIn('id="brainZoneSwitch"', html)
        self.assertIn('id="btnZoneSolo"', html)
        self.assertIn('id="btnZoneCoop"', html)
        self.assertIn("单人兜底", html)
        self.assertIn("4人叠层", html)
        self.assertIn('id="coopInlineCard"', html)
        self.assertIn('id="coopModelGrid"', html)
        self.assertIn("onReserveDragStart(", html)
        self.assertIn("onReserveZoneDrop(", html)
        self.assertIn("placeFromReserveToCell(", html)
        self.assertIn("beforematch", html)
        self.assertNotIn("aria-controls=", html)
        self.assertNotIn("~", (ROOT / "web_ui.py").read_text(encoding="utf-8"))
        self.assertNotIn("~", html)

    def test_custom_preset_store_brain_controller_and_web_api(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request
        from agent.preset_store import (
            PresetStoreReader,
            check_preset_map_warnings,
            normalize_and_validate_preset,
        )
        from env import (
            ACT_BUY_START,
            ACT_END_BALANCED,
            ACT_REFRESH,
            ACT_SELL_START,
            ACT_UPGRADE,
            BENCH_CAPACITY,
            ShopCard,
            UnitInst,
        )
        from web_ui import StrongholdWebController, create_server

        br = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=None, data_dir=self.data_dir)
        cat = br.env.catalog
        yan_melee = next(o for o in cat.operators.values() if (not o.is_diy) and o.is_melee and "炎" in o.core_covenants)
        yan_ranged = next(o for o in cat.operators.values() if (not o.is_diy) and (not o.is_melee) and "炎" in o.core_covenants)
        other_ops = [
            o for o in cat.operators.values()
            if (not o.is_diy) and o.name not in (yan_melee.name, yan_ranged.name, "伊桑") and o.tier <= 2
        ]
        self.assertGreaterEqual(len(other_ops), 4)
        ethan_spec = cat.operators["伊桑"]

        # 1) preset_store 校验（非法名/越界/重复格/空预设拒绝；合法规范化）
        _, err_bad_op = normalize_and_validate_preset(
            {"name": "测试", "units": [{"name": "不存在干员", "col": 1, "row": 1}]}, cat.operators
        )
        self.assertIsNotNone(err_bad_op)
        _, err_oob = normalize_and_validate_preset(
            {"name": "测试", "units": [{"name": yan_melee.name, "col": 7, "row": 0}]}, cat.operators
        )
        self.assertIsNotNone(err_oob)
        _, err_dup = normalize_and_validate_preset(
            {
                "name": "测试",
                "units": [
                    {"name": yan_melee.name, "col": 2, "row": 1},
                    {"name": yan_ranged.name, "col": 2, "row": 1},
                ],
            },
            cat.operators,
        )
        self.assertIsNotNone(err_dup)
        _, err_empty = normalize_and_validate_preset({"name": "空阵", "units": [], "reserve_ops": []}, cat.operators)
        self.assertIsNotNone(err_empty)

        # 找一个高台格和一个地面格
        m_hi = next(m for m in cat.maps.values() if m.high_tiles and m.ground_route_tiles)
        hi_t = m_hi.high_tiles[0]
        gd_t = m_hi.ground_route_tiles[0]
        preset_warn, err_ok = normalize_and_validate_preset(
            {"name": "冲突测试", "map_id": m_hi.map_id, "units": [{"name": yan_melee.name, "col": hi_t.col, "row": hi_t.row}]},
            cat.operators,
            set(cat.maps.keys()),
        )
        self.assertIsNone(err_ok)
        warns = check_preset_map_warnings(preset_warn, m_hi, cat.operators)
        self.assertTrue(any("高台" in w for w in warns))

        # 2) OnnxStrongholdBrain：买牌优先级 + 禁卖保护 + 伊桑预设保护 + 严格搜牌 + 精确摆位 + ORT 异常回退
        class _StubSess:
            def __init__(self, pref: int, boom: bool = False):
                self.pref = pref
                self.boom = boom

            def run(self, _o, _i):
                if self.boom:
                    raise RuntimeError("simulated preset ORT fail")
                lg = np.full((1, 56), -2.0, dtype=np.float32)
                lg[0, self.pref] = 9.0
                return lg, np.array([1.0], dtype=np.float32)

        def _empty_shop() -> list[ShopCard]:
            return [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(6)]

        br.model_obs_dim = 1227
        br.model_num_actions = 56
        br.session = _StubSess(ACT_REFRESH)
        br._sync_env_v7_mode()
        br.set_map(m_hi.map_id)
        br.set_custom_preset(
            {
                "id": "p_test",
                "name": "测试大炎阵",
                "map_id": m_hi.map_id,
                "mode": "assist",
                "lock_positions": True,
                "auto_sell_non_preset": True,
                "buy_extra_copies": True,
                "units": [
                    {"name": yan_melee.name, "col": gd_t.col, "row": gd_t.row, "facing": "left", "priority": "must", "elite_goal": True},
                    {"name": yan_ranged.name, "col": hi_t.col, "row": hi_t.row, "facing": "up", "priority": "high", "elite_goal": False},
                ],
                "reserve_ops": [other_ops[0].name],
            }
        )

        # 2a) must 优先于 high 优先于 reserve
        br.env.round_num = 6
        br.env.level = 6
        br.env.money = 12
        br.env.steps_this_round = 1
        br.env._deploy_cap = 6
        br.env.board = [UnitInst(spec=other_ops[1], elite=False)]
        br.env.bench = []
        sh = _empty_shop()
        sh[0] = ShopCard(slot=0, kind="operator", name=other_ops[0].name, tier=other_ops[0].tier, price=1, op_spec=other_ops[0])
        sh[1] = ShopCard(slot=1, kind="operator", name=yan_ranged.name, tier=yan_ranged.tier, price=3, op_spec=yan_ranged)
        sh[2] = ShopCard(slot=2, kind="operator", name=yan_melee.name, tier=yan_melee.tier, price=3, op_spec=yan_melee)
        br.env.shop = sh
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 2)
        self.assertIn(yan_melee.name, br.last_preset_action_note)

        # 2b) 晋升三选一优先拿预设缺卡
        br.env._saved_shop_before_promo = _empty_shop()
        sh_p = _empty_shop()
        sh_p[0] = ShopCard(slot=0, kind="operator", name=other_ops[2].name, tier=2, price=0, op_spec=other_ops[2])
        sh_p[1] = ShopCard(slot=1, kind="operator", name=yan_ranged.name, tier=yan_ranged.tier, price=0, op_spec=yan_ranged)
        br.env.shop = sh_p
        br.session = _StubSess(ACT_BUY_START + 0)
        self.assertEqual(br.predict_action()[0], ACT_BUY_START + 1)
        br.env._saved_shop_before_promo = None

        # 2c) 禁卖保护：ONNX 想卖整备#0 预设干员 -> 必须拦截！
        br.env.board = [UnitInst(spec=other_ops[1], elite=False)]
        br.env.bench = [UnitInst(spec=yan_melee, elite=False), UnitInst(spec=other_ops[2], elite=False)]
        br.env.shop = _empty_shop()
        br.session = _StubSess(ACT_SELL_START + 0)
        act_guard, _ = br.predict_action()
        self.assertNotEqual(act_guard, ACT_SELL_START + 0)
        self.assertIn("禁卖保护", br.last_preset_action_note)

        # 2d) auto_sell_non_preset：满整备买不下 must 卡时，自动先卖最弱非预设卡
        br.env.money = 12
        br.env._deploy_cap = 1
        br.env.board = [UnitInst(spec=other_ops[1], elite=False)]
        br.env.bench = [UnitInst(spec=other_ops[2], elite=False) for _ in range(BENCH_CAPACITY)]
        sh_full = _empty_shop()
        sh_full[0] = ShopCard(slot=0, kind="operator", name=yan_melee.name, tier=yan_melee.tier, price=3, op_spec=yan_melee)
        br.env.shop = sh_full
        br.session = _StubSess(ACT_END_BALANCED)
        act_free, _ = br.predict_action()
        self.assertTrue(ACT_SELL_START <= act_free < ACT_SELL_START + BENCH_CAPACITY)
        self.assertIn("腾位凑钱", br.last_preset_action_note)

        # 2e) strict 模式：缺口卡当前本数可刷出时，跳过无关付费卡改为刷新搜牌
        strict_p = dict(br.custom_preset)
        strict_p["mode"] = "strict"
        br.set_custom_preset(strict_p)
        br.env._deploy_cap = 4
        br.env.board = [UnitInst(spec=other_ops[i], elite=False) for i in range(1, 4)]
        br.env.bench = []
        br.env.level = max(yan_melee.tier, yan_ranged.tier)
        br.env.money = 10
        br.env.refresh_cost = 2
        br.env.frozen = False
        sh_irrel = _empty_shop()
        sh_irrel[0] = ShopCard(slot=0, kind="operator", name=other_ops[3].name, tier=other_ops[3].tier, price=2, op_spec=other_ops[3])
        br.env.shop = sh_irrel
        br.session = _StubSess(ACT_BUY_START + 0)
        self.assertIn(br.predict_action()[0], (ACT_REFRESH, ACT_UPGRADE))

        # 2f) 精确摆位：已拥有预设干员锁在精确 (col, row, facing)，其他干员不重叠
        br.env._deploy_cap = 4
        br.env.board = [
            UnitInst(spec=yan_melee, elite=False),
            UnitInst(spec=yan_ranged, elite=False),
            UnitInst(spec=other_ops[1], elite=False),
        ]
        br.env.bench = []
        placed = br.plan_board_deployment("blue_turtle")
        by_nm = {pu.unit.name: (pu.col, pu.row, pu.facing) for pu in placed}
        self.assertEqual(by_nm[yan_melee.name], (gd_t.col, gd_t.row, "left"))
        self.assertEqual(by_nm[yan_ranged.name], (hi_t.col, hi_t.row, "up"))
        self.assertEqual(len({(pu.col, pu.row) for pu in placed}), len(placed))

        # 2g) 伊桑若被主人亲手摆进预设棋盘，绝不触发即卖
        br.set_custom_preset(
            {
                "id": "p_eth",
                "name": "留伊桑",
                "map_id": m_hi.map_id,
                "mode": "assist",
                "units": [{"name": "伊桑", "col": gd_t.col, "row": gd_t.row, "facing": "right", "priority": "must"}],
            }
        )
        br.env.bench = [UnitInst(spec=ethan_spec, elite=False)]
        br.env.shop = _empty_shop()
        br.session = _StubSess(ACT_REFRESH)
        self.assertEqual(br.predict_action()[0], ACT_REFRESH)

        # 2h) ORT 推理异常时仍完整回退规则老师
        br.session = _StubSess(ACT_REFRESH, boom=True)
        br.predict_action()
        self.assertIsNone(br.session)

        # 3) main.py 控制器优先级、精确候选格与撤回占格非预设卡
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            ctrl_m = StrongholdAgentController(
                data_dir=self.data_dir,
                state_path=tp / "debug" / "ai_memory_state.json",
            )
            br_c = OnnxStrongholdBrain(brain_mode="rule", data_dir=self.data_dir)
            br_c.set_map(m_hi.map_id)
            br_c.set_custom_preset(
                {
                    "id": "p_main",
                    "name": "主控测试",
                    "map_id": m_hi.map_id,
                    "mode": "assist",
                    "lock_positions": True,
                    "units": [
                        {"name": yan_melee.name, "col": gd_t.col, "row": gd_t.row, "facing": "down", "priority": "must"}
                    ],
                }
            )
            self.assertGreater(
                ctrl_m._unit_deploy_priority(br_c, yan_melee.name),
                ctrl_m._unit_deploy_priority(br_c, other_ops[1].name) + 100.0,
            )
            cands = ctrl_m._build_unit_candidate_cells(br_c, yan_melee.name, (), set(), [])
            self.assertEqual(cands[0], (gd_t.col, gd_t.row, "down"))
            # 满员换人优先撤回霸占 (gd_t.col, gd_t.row) 的非预设卡
            ctrl_m.board_unit_records = {(gd_t.col, gd_t.row): other_ops[1].name}
            ctrl_m.live_bench_slots = [(0, yan_melee.name)]
            spair = ctrl_m._pick_swap_pair(br_c, None, set(), [0], True)
            self.assertIsNotNone(spair)
            assert spair is not None
            self.assertEqual(spair[1], yan_melee.name)
            self.assertEqual(spair[3], (gd_t.col, gd_t.row))

            # 4) Web API CRUD + clean_cache 保留预设 + JPEG 快图 + 头像防穿越
            (tp / "models").mkdir(parents=True, exist_ok=True)
            (tp / "ui").mkdir(parents=True, exist_ok=True)
            (tp / "debug").mkdir(parents=True, exist_ok=True)
            (tp / "ui" / "index.html").write_text((ROOT / "ui" / "index.html").read_text(encoding="utf-8"), encoding="utf-8")
            import cv2
            fake_img = np.zeros((180, 320, 3), dtype=np.uint8)
            fake_img[:, :] = (30, 80, 140)
            ok_e, png_buf = cv2.imencode(".png", fake_img)
            self.assertTrue(ok_e)
            (tp / "debug" / "last_self_check.png").write_bytes(png_buf.tobytes())

            wc = StrongholdWebController(root_dir=tp)
            meta = wc.get_meta()
            self.assertGreaterEqual(len(meta["operators"]), 140)
            self.assertTrue(all("cells" in m and "routes" in m for m in meta["maps"]))
            self.assertIn("炎", meta["cov_thresholds"])

            ok_s, code_s, resp_s = wc.save_preset(
                {
                    "preset": {
                        "name": "我的炎队",
                        "map_id": m_hi.map_id,
                        "mode": "strict",
                        "units": [{"name": yan_melee.name, "col": gd_t.col, "row": gd_t.row, "facing": "left", "priority": "must"}],
                        "reserve_ops": [other_ops[0].name],
                    },
                    "activate": True,
                    "enable": True,
                }
            )
            self.assertTrue(ok_s and code_s == 200)
            pid = resp_s["preset"]["id"]
            self.assertTrue(resp_s["summary"]["enabled"])
            self.assertTrue((tp / "presets" / "custom_presets.json").is_file())

            # 清理缓存绝不能删除预设文件！
            wc.clean_cache(clear_all=True)
            self.assertTrue((tp / "presets" / "custom_presets.json").is_file())
            self.assertEqual(len(PresetStoreReader(tp / "presets" / "custom_presets.json").load_state()["presets"]), 1)

            # 头像防目录穿越
            self.assertIsNone(wc.read_operator_avatar("../evil"))
            self.assertIsNone(wc.read_operator_avatar("a/b"))
            self.assertIsNone(wc.read_operator_avatar("不存在的干员"))

            # HTTP 端到端路由校验（/api/presets + /api/screenshot PNG/JPEG）
            (tp / "debug" / "last_self_check.png").write_bytes(png_buf.tobytes())
            srv = create_server("127.0.0.1", 0, wc)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/presets", timeout=5.0) as r_p:
                    jp = json.loads(r_p.read().decode("utf-8"))
                    self.assertTrue(jp["ok"] and jp["summary"]["name"] == "我的炎队")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/screenshot", timeout=5.0) as r_png:
                    self.assertEqual(r_png.headers.get("Content-Type"), "image/png")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/screenshot?fmt=jpeg&q=75", timeout=5.0) as r_jpg:
                    self.assertEqual(r_jpg.headers.get("Content-Type"), "image/jpeg")
            finally:
                srv.shutdown()
                srv.server_close()

            ok_a, _, resp_a = wc.activate_preset({"active_id": pid, "enabled": False})
            self.assertTrue(ok_a and not resp_a["summary"]["enabled"])
            ok_d, _, resp_d = wc.delete_preset({"id": pid})
            self.assertTrue(ok_d and resp_d["summary"]["total_presets"] == 0)

        # 前端保留预设和纠错编辑功能，作战台仅渲染运行记录
        html = workbench_sources(ROOT / "ui")
        self.assertIn('id="tabPreset" role="tab"', html)
        self.assertIn('id="panelPreset" class="tab-panel-shell" role="tabpanel"', html)
        self.assertIn('id="presetBoardGrid"', html)
        self.assertIn('id="presetOpGroups"', html)
        self.assertNotIn('id="tacticalTwin"', html)
        self.assertNotIn("renderLiveBoardTwin", html)
        self.assertIn('id="consoleApp"', html)
        self.assertIn('id="edMiniBoardGrid"', html)
        self.assertNotIn("transition: all", html)

    def test_startup_reset_memory_and_equipment_meta_catalog(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request
        from unittest import mock
        from web_ui import StrongholdWebController, create_server

        with tempfile.TemporaryDirectory(prefix="sh_reset_mem_") as tmp_s:
            tmp = Path(tmp_s)
            dbg = tmp / "debug"
            prs = tmp / "presets"
            dbg.mkdir(parents=True, exist_ok=True)
            prs.mkdir(parents=True, exist_ok=True)
            (tmp / "ui").mkdir(parents=True, exist_ok=True)
            (tmp / "models").mkdir(parents=True, exist_ok=True)

            ai_file = dbg / "ai_memory_state.json"
            ov_file = dbg / "memory_override.json"
            mc_file = dbg / "manual_control.json"
            pr_file = prs / "custom_presets.json"

            ai_file.write_text('{"round": 11, "ocr": {"round": 11, "money": 33}}', encoding="utf-8")
            ov_file.write_text('{"ocr": {"money": 33}}', encoding="utf-8")
            mc_file.write_text(
                json.dumps(
                    {
                        "auto_equip": False,
                        "auto_pick_strategy": False,
                        "pending_commands": [{"cmd": "click_ready", "ts": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            pr_file.write_text('{"version": 1, "active_id": "p1", "enabled": true, "presets": []}', encoding="utf-8")

            # 默认 reset_memory_on_init=False 保持测试夹具不变
            wc_keep = StrongholdWebController(root_dir=tmp)
            self.assertTrue(ai_file.is_file() and ov_file.is_file())
            self.assertIsNotNone(wc_keep.get_ai_memory_state())

            # reset_memory_on_init=True（桌面端/Web端启动路径）：清空旧记忆与残留指令，但保留预设与用户偏好
            wc = StrongholdWebController(root_dir=tmp, reset_memory_on_init=True)
            self.assertFalse(ai_file.exists())
            self.assertFalse(ov_file.exists())
            self.assertIsNone(wc.get_ai_memory_state())
            self.assertTrue(pr_file.is_file())
            mc_after = wc.get_manual_control()
            self.assertFalse(mc_after["auto_equip"])
            self.assertFalse(mc_after["auto_pick_strategy"])
            self.assertEqual(mc_after["pending_commands"], [])

            # 官方装备目录检查（供可视化记忆纠错免打字选装）
            meta = wc.get_meta()
            equips = meta.get("equipments") or []
            self.assertGreaterEqual(len(equips), 60)
            for eq in equips:
                self.assertIn(eq["role"], ("dps", "tank", "special"))
                self.assertNotIn("~", eq["name"])
                self.assertNotIn("~", eq["stat_tag"])

            # start_task 默认 reset_memory=True 会清空旧记忆；reset_memory=False 保留旧记忆；capture_frame 不清空
            class _FakeProc:
                def __init__(self) -> None:
                    self.stdout = iter(())

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with mock.patch("web_ui.subprocess.Popen", return_value=_FakeProc()):
                ai_file.write_text('{"round": 9}', encoding="utf-8")
                ov_file.write_text('{"ocr": {"money": 9}}', encoding="utf-8")
                ok1, _ = wc.start_task({"mode": "check", "brain": "rule", "reset_memory": False})
                self.assertTrue(ok1)
                self.assertTrue(ai_file.is_file() and ov_file.is_file())
                wc._proc = None

                ok_cap, _ = wc.capture_frame("auto")
                self.assertTrue(ok_cap)
                self.assertTrue(ai_file.is_file() and ov_file.is_file())
                wc._proc = None

                ok2, _ = wc.start_task({"mode": "auto", "brain": "rule"})
                self.assertTrue(ok2)
                self.assertFalse(ai_file.exists())
                self.assertFalse(ov_file.exists())
                self.assertTrue(pr_file.is_file())
                wc._proc = None

            # POST /api/reset-memory 接口校验
            ai_file.write_text('{"round": 6}', encoding="utf-8")
            ov_file.write_text('{"ocr": {"money": 18}}', encoding="utf-8")
            srv = create_server("127.0.0.1", 0, controller=wc)
            port = int(srv.server_address[1])
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/reset-memory", data=b"{}", method="POST")
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body.get("ok"))
                self.assertFalse(ai_file.exists())
                self.assertFalse(ov_file.exists())
                self.assertTrue(pr_file.is_file())
            finally:
                srv.shutdown()
                srv.server_close()

        # 前端启动重置开关与可视化记忆纠错控件检查
        html = workbench_sources(ROOT / "ui")
        for token in (
            'id="chkResetMemoryOnStart" checked',
            'id="btnResetMemoryNow"',
            'id="edMiniBoardGrid"',
            'id="edBoardInspector"',
            'id="edVisualBenchGrid"',
            'id="edVisualEquipGrid"',
            'id="edVisualPicker"',
            'id="edLayerQuickBar"',
            "function resetMemoryNow()",
            "function pickEdItem(",
        ):
            self.assertIn(token, html)
        self.assertNotIn("~", html)
        self.assertNotIn("~", (ROOT / "web_ui.py").read_text(encoding="utf-8"))

    def test_all_61_strategies_match_text_and_expanded_detail_panel_guards(self) -> None:
        """校验全部 61 官方策略 OCR 匹配（弯引号/全大写英文/伊奥莱塔简称/防误撞）、单人展开态全列扫与详情栏边界防护。"""
        import cv2
        from agent.strategy_catalog import load_strategy_catalog

        vis = StrongholdVision(self.geo, self.data_dir)
        catalog = load_strategy_catalog(self.data_dir)
        self.assertEqual(len(catalog), 61)
        self.assertEqual(len(vis.strategies_meta), 61)

        # 1) 全 61 策略名称与展示标签 100% 精准命中
        for entry in catalog:
            self.assertEqual(vis.match_strategy_text(entry.name), entry.id, f"策略名未命中: {entry.id}/{entry.name}")
            self.assertEqual(vis.match_strategy_text(entry.label), entry.id, f"展示名未命中: {entry.id}/{entry.label}")

        # 2) 弯引号、全大写英文发起人与中点简称别名
        special_cases = (
            ("“神秘顾客”", "band_ducklord"),
            ("【神秘顾客】被动效果", "band_ducklord"),
            ("“变形者集群”", "band_damaztic"),
            ("策略发起人变形者集群", "band_damaztic"),
            ("“追随者们”", "band_random"),
            ("策略发起人追随者们", "band_random"),
            ("TOUCH", "band_amedic"),
            ("策略发起人 TOUCH", "band_amedic"),
            ("PITH", "band_pith"),
            ("MISERY", "band_breakaway"),
            ("MECHANIST", "band_equipment"),
            ("伊奥莱塔", "band_ioleta"),
            ("策略发起人 伊奥莱塔", "band_ioleta"),
            ("统御号令(伊奥莱塔)", "band_ioleta"),
        )
        for raw, expected_sid in special_cases:
            with self.subTest(raw=raw):
                self.assertEqual(vis.match_strategy_text(raw), expected_sid)

        # 3) 防误撞：全 61 描述/解锁条件不得跨策略误命中，通用 UI 词与短截断词应返回 None
        for entry in catalog:
            for field, txt in (("desc", entry.description), ("unlock", entry.unlock_requirement)):
                if not txt:
                    continue
                hit = vis.match_strategy_text(txt)
                self.assertIn(hit, (None, entry.id), f"{entry.id}.{field} 误撞至其他策略 {hit}: {txt[:40]}")
        for noise in ("确认选择", "2/3选择策略", "等待队友选择", "伊奥", "神秘", "集群", "追随"):
            self.assertIsNone(vis.match_strategy_text(noise), f"干扰词不应误命中: {noise}")

        # 4) 单人 read_strategy_pick_screen(..., coop_mode=False) 展开态无关键词时仍应通过 auto_layout=True 扫满 4 列 16 项
        bank = vis._load_strategy_portrait_bank()
        self.assertIsNotNone(bank)
        assert bank is not None
        pick_ids = [e.id for e in catalog[:16]]
        id_to_idx = {sid: idx for idx, sid in enumerate(bank["ids"])}
        bgr32 = bank["bgr32"]
        canvas = np.full((720, 1280, 3), 18, dtype=np.uint8)
        col_xs = [457, 594, 734, 876]
        row_ys = [245, 388, 531, 662]
        yy, xx = np.ogrid[:120, :120]
        circ_mask = ((xx - 60) ** 2 + (yy - 60) ** 2) <= (57 ** 2)
        idx_c = 0
        for cy in row_ys:
            for cx in col_xs:
                sid = pick_ids[idx_c]
                idx_c += 1
                tile = cv2.resize(np.clip(bgr32[id_to_idx[sid]], 0, 255).astype(np.uint8), (120, 120), interpolation=cv2.INTER_CUBIC)
                y0, x0 = cy - 60, cx - 60
                y1, x1 = min(720, y0 + 120), min(1280, x0 + 120)
                canvas[y0:y1, x0:x1][circ_mask[: y1 - y0, : x1 - x0]] = tile[: y1 - y0, : x1 - x0][circ_mask[: y1 - y0, : x1 - x0]]

        orig_ocr = vis._run_ocr
        try:
            # 顶部仅给「2/3 选择策略」，故意不给「确认选择/被动效果」展开提示词，验证单人 auto_layout=True 仍扫满 16/16（含第 1-2 列）
            vis._run_ocr = lambda _ctx, _img, roi: (  # type: ignore[method-assign]
                [OcrBox("2/3 选择策略", 500, 20, 180, 40)] if roi.y == 0 else []
            )
            is_pg, cands_solo, _btn = vis.read_strategy_pick_screen(None, canvas, coop_mode=False)
            self.assertTrue(is_pg)
            self.assertEqual(len(cands_solo), 16, f"单人展开态应扫满全部 4 列 16 个头像，实际={len(cands_solo)}")
            self.assertEqual({c.strategy_id for c in cands_solo}, set(pick_ids))

            # 5) 详情区 read_strategy_detail_panel 的 b.cx >= 0.72w 防左侧第 4 列窜入 + 标题区优先
            blank = np.full((720, 1280, 3), 18, dtype=np.uint8)
            cv2.rectangle(blank, (1010, 595), (1150, 645), (165, 200, 60), -1)

            # 仅左侧第 4 列（cx=876 < 0.72*1280=921.6）有策略名时必须被过滤，返回 None
            vis._run_ocr = lambda _ctx, _img, _roi: [  # type: ignore[method-assign]
                OcrBox("坚不可摧", 846, 300, 60, 28),
                OcrBox("确认选择", 1040, 605, 80, 30),
            ]
            det_left, det_pt, det_lit = vis.read_strategy_detail_panel(None, blank)
            self.assertIsNone(det_left)
            self.assertIsNotNone(det_pt)
            self.assertTrue(det_lit)

            # 左侧第 4 列有「坚不可摧」，右侧正文区（cy=460 >= 0.58*720=417.6）有「博学多通」，右侧标题区（cy=340 < 417.6）有「众志合一」 -> 严格命中标题区 band_amiya
            vis._run_ocr = lambda _ctx, _img, _roi: [  # type: ignore[method-assign]
                OcrBox("坚不可摧", 846, 300, 60, 28),
                OcrBox("博学多通", 1040, 448, 80, 24),
                OcrBox("众志合一", 1040, 326, 80, 28),
                OcrBox("确认选择", 1040, 605, 80, 30),
            ]
            det_sid, _, det_lit2 = vis.read_strategy_detail_panel(None, blank)
            self.assertEqual(det_sid, "band_amiya")
            self.assertTrue(det_lit2)
        finally:
            vis._run_ocr = orig_ocr  # type: ignore[method-assign]

    def test_solo_strategy_picker_10_page_scroll_back_to_top_and_ondemand_rescan(self) -> None:
        """校验单人 16 行 10 页下翻触底、初始非置顶自动回顶补扫、单人 AlphaArk 零无效翻页与单人首屏未解锁按需下翻。"""
        import tempfile
        from unittest import mock
        from agent import actions as actions_mod
        from agent import vision as vision_mod
        from agent.main import StrongholdAgentController
        from agent.strategy_catalog import load_strategy_catalog
        from agent.vision import StrategyCandidateReading

        class _DoneJob:
            def __init__(self, val: Any = None) -> None:
                self._val = val

            def wait(self) -> "_DoneJob":
                return self

            def get(self) -> Any:
                return self._val

        class _PagedCtrl:
            def __init__(self, total_pages: int, start_page: int = 0) -> None:
                self.total_pages = total_pages
                self.page = start_page
                self.taps: list[tuple[int, int]] = []
                self.drag_dirs: list[str] = []
                self._touch_y0 = 0
                self._touch_y1 = 0

            def post_screencap(self) -> _DoneJob:
                return _DoneJob(np.full((720, 1280, 3), self.page, dtype=np.uint8))

            def post_click(self, x: int, y: int) -> _DoneJob:
                self.taps.append((int(x), int(y)))
                return _DoneJob(True)

            def post_touch_down(self, _x: int, y: int, *_a: Any, **_kw: Any) -> _DoneJob:
                self._touch_y0 = int(y)
                self._touch_y1 = int(y)
                return _DoneJob(True)

            def post_touch_move(self, _x: int, y: int, *_a: Any, **_kw: Any) -> _DoneJob:
                self._touch_y1 = int(y)
                return _DoneJob(True)

            def post_touch_up(self, *_a: Any, **_kw: Any) -> _DoneJob:
                if self._touch_y1 < self._touch_y0:
                    self.drag_dirs.append("down")
                    self.page = min(self.total_pages - 1, self.page + 1)
                elif self._touch_y1 > self._touch_y0:
                    self.drag_dirs.append("up")
                    self.page = max(0, self.page - 1)
                return _DoneJob(True)

        catalog = load_strategy_catalog(self.data_dir)
        other_ids = [e.id for e in catalog if e.id not in ("band_amiya", "band_bonus", "band_ursus")]

        def _cand(sid: str, x: int = 720, y: int = 260) -> StrategyCandidateReading:
            return StrategyCandidateReading(sid, sid, "", 25, (x, y), 0.95, "portrait")

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(actions_mod.NativeMaaActions, "_sleep", return_value=None), \
             mock.patch.object(vision_mod.ShopChangeDetector, "wait_for_stability", side_effect=lambda fn, **kw: fn()):
            # 场景 1：10 页列表（16 行全量范围），目标 band_ursus 在第 10 页（索引 9）-> 下翻 9 次精准找到并确认
            pages_10 = [[_cand(other_ids[i * 2]), _cand(other_ids[i * 2 + 1], 860, 260)] for i in range(9)]
            pages_10.append([_cand("band_ursus", 740, 340)])
            ctrl1 = StrongholdAgentController(data_dir=self.data_dir)
            ctrl1._control_path = Path(td) / "mc1.json"
            ctrl1._control_path.write_text('{"paused": false, "auto_pick_strategy": true}', encoding="utf-8")
            ctrl1.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, list(pages_10[0]), (1080, 620)))
            ctrl1.vision.scan_strategy_grid_portraits = mock.MagicMock(
                side_effect=lambda img, **kw: list(pages_10[int(img[0, 0, 0])])
            )
            ctrl1.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_ursus", (1080, 620), True))
            dev1 = _PagedCtrl(total_pages=10, start_page=0)
            res1 = ctrl1.execute_pick_strategy(
                None, dev1, {"brain": "rule", "play_mode": "solo", "strategy_id": "band_ursus"}
            )
            self.assertTrue(res1["confirmed"])
            self.assertEqual(res1["picked"], "band_ursus")
            self.assertEqual(res1["scrolls"], 9)
            self.assertEqual(dev1.drag_dirs, ["down"] * 9)

            # 场景 2：初始停在底页（page 5），目标 band_amiya 在顶部（page 0）-> 下翻触底早停后自动向上回顶补扫并确认
            pages_6 = [[_cand("band_amiya", 720, 260)]] + [
                [_cand(other_ids[20 + i * 2]), _cand(other_ids[20 + i * 2 + 1], 860, 260)] for i in range(5)
            ]
            ctrl2 = StrongholdAgentController(data_dir=self.data_dir)
            ctrl2._control_path = Path(td) / "mc2.json"
            ctrl2._control_path.write_text('{"paused": false, "auto_pick_strategy": true}', encoding="utf-8")
            ctrl2.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, list(pages_6[5]), (1080, 620)))
            ctrl2.vision.scan_strategy_grid_portraits = mock.MagicMock(
                side_effect=lambda img, **kw: list(pages_6[int(img[0, 0, 0])])
            )
            ctrl2.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_amiya", (1080, 620), True))
            dev2 = _PagedCtrl(total_pages=6, start_page=5)
            res2 = ctrl2.execute_pick_strategy(
                None, dev2, {"brain": "rule", "play_mode": "solo", "strategy_id": "band_amiya"}
            )
            self.assertTrue(res2["confirmed"])
            self.assertEqual(res2["picked"], "band_amiya")
            self.assertEqual(dev2.drag_dirs[0], "down")
            self.assertEqual(dev2.drag_dirs[1:], ["up"] * 5)

            # 场景 3：单人 AlphaArk 首页命中 band_bonus -> 0 次拖拽零翻页直选；若首屏 band_bonus 未解锁 -> 按需下翻并透传 auto_layout=True 选次页策略
            fake_aa = mock.MagicMock(
                active_engine_name="AlphaArk", is_alphaark=True, model_only=False,
                avoid_covenants=set(), _override_locked_fields=set(),
            )
            fake_aa.predict_opening_strategy.side_effect = lambda ids, **kw: ("band_bonus" if "band_bonus" in ids else ids[0], 1.0)
            ctrl3 = StrongholdAgentController(data_dir=self.data_dir)
            ctrl3._control_path = Path(td) / "mc3.json"
            ctrl3._control_path.write_text('{"paused": false, "auto_pick_strategy": true}', encoding="utf-8")
            ctrl3._get_brain = mock.MagicMock(return_value=fake_aa)
            ctrl3.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, [_cand("band_bonus")], (1080, 620)))
            ctrl3.vision.read_strategy_detail_panel = mock.MagicMock(return_value=("band_bonus", (1080, 620), True))
            dev3 = _PagedCtrl(total_pages=2, start_page=0)
            res3 = ctrl3.execute_pick_strategy(None, dev3, {"brain": "onnx", "model_path": "alphaark", "play_mode": "solo"})
            self.assertTrue(res3["confirmed"])
            self.assertEqual(res3["picked"], "band_bonus")
            self.assertEqual(res3["scrolls"], 0)
            self.assertEqual(dev3.drag_dirs, [])

            ctrl4 = StrongholdAgentController(data_dir=self.data_dir)
            ctrl4._control_path = Path(td) / "mc4.json"
            ctrl4._control_path.write_text('{"paused": false, "auto_pick_strategy": true}', encoding="utf-8")
            ctrl4._get_brain = mock.MagicMock(return_value=fake_aa)
            scan_kwargs_log: list[dict[str, Any]] = []
            pages_ondemand = [[_cand("band_bonus")], [_cand("band_ursus", 740, 340)]]

            def _scan_rec(img: np.ndarray, **kw: Any) -> list[StrategyCandidateReading]:
                scan_kwargs_log.append(dict(kw))
                return list(pages_ondemand[int(img[0, 0, 0])])

            ctrl4.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, list(pages_ondemand[0]), (1080, 620)))
            ctrl4.vision.scan_strategy_grid_portraits = mock.MagicMock(side_effect=_scan_rec)
            ctrl4.vision.read_strategy_detail_panel = mock.MagicMock(
                side_effect=[("band_bonus", (1080, 620), False), ("band_ursus", (1080, 620), True)]
            )
            dev4 = _PagedCtrl(total_pages=2, start_page=0)
            res4 = ctrl4.execute_pick_strategy(None, dev4, {"brain": "onnx", "model_path": "alphaark", "play_mode": "solo"})
            self.assertTrue(res4["confirmed"])
            self.assertEqual(res4["picked"], "band_ursus")
            self.assertEqual(res4["scrolls"], 1)
            self.assertEqual(dev4.drag_dirs, ["down"])
            self.assertTrue(any(kw.get("auto_layout") is True and kw.get("detect_taken") is False for kw in scan_kwargs_log))

            # 场景 4：连打上局实选在第二页，首页虽有默认策略也要翻页。目标锁灰时才回到首页。
            for available in (True, False):
                with self.subTest(repeat_available=available):
                    ctrl5 = StrongholdAgentController(
                        data_dir=self.data_dir, control_path=Path(td) / "mc5.json",
                        preview_path=Path(td) / "last5.png", state_path=Path(td) / "state5.json",
                    )
                    ctrl5._get_brain = mock.MagicMock(return_value=fake_aa)
                    ctrl5._next_opening_strategy = ("solo", "band_ursus")
                    ctrl5.vision.read_strategy_pick_screen = mock.MagicMock(return_value=(True, pages_ondemand[0], (1080, 620)))
                    ctrl5.vision.scan_strategy_grid_portraits = mock.MagicMock(side_effect=_scan_rec)
                    ctrl5.vision.read_strategy_detail_panel = mock.MagicMock(
                        side_effect=[("band_ursus", (1080, 620), available), ("band_bonus", (1080, 620), True)]
                    )
                    dev5 = _PagedCtrl(total_pages=2)
                    res5 = ctrl5.execute_pick_strategy(None, dev5, {"brain": "onnx", "model_path": "alphaark"})
                    self.assertTrue(res5["confirmed"])
                    self.assertEqual(res5["picked"], "band_ursus" if available else "band_bonus")
                    self.assertEqual(dev5.drag_dirs[0], "down")
                    self.assertEqual(dev5.taps[0], (740, 340))
                    self.assertEqual(dev5.taps.count((1080, 620)), 1)
                    self.assertEqual(dev5.taps[-2], (740, 340) if available else (720, 260))


if __name__ == "__main__":
    unittest.main(verbosity=2)
