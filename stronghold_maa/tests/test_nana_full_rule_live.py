"""
===============================================================================
奈奈纯规则全接管脚本（brain_mode="nana"）桌面端集成验收单测
===============================================================================
覆盖范围：
  1. OnnxStrongholdBrain(brain_mode="nana") 独立实例化 NanaFullRulePolicy，绝不加载 ONNX，
     且忽略控制台下拉框残留的旧 ONNX / 联机模型路径；
  2. 支持开局选策、休整期行动决策、专精阵营（focus_faction）与避开阵营（avoid_covenants）；
  3. 战前布阵自动走奈奈 V4 纯规则联合摆位（plan_wave_full），严格遵守地形合法性、
     不重格、保留锁定在场干员坐标与朝向、保留自定义预设锁位；
  4. 控制台 UI（#selBrain / web_ui / interface.json）已注册独立「奈奈纯规则脚本」大脑，
     且临时独立摆位下拉框 #selPlacement 与 placement_engines 已彻底移除，零裸半角波浪号；
  5. Astra 与其他大脑模式完全隔离且不受干扰。
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from ui_sources import workbench_sources

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT.parent
for _p in (ROOT, WS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agent.main import StrongholdAgentController
from agent.onnx_brain import NANA_LABEL, RULE_BRAIN_MODES, OnnxStrongholdBrain
from combat_sim import FACINGS, can_place_unit_on_tile
from env import ACT_BUY_START, ACT_END_BALANCED, ShopCard, UnitInst
from nana_placement.full_rule_agent import NanaFullRulePolicy
from web_ui import StrongholdWebController


class TestNanaFullRuleDesktopIntegration(unittest.TestCase):
    def test_nana_brain_initialization_and_isolation(self) -> None:
        """nana 大脑独立挂载 NanaFullRulePolicy，不加载 ONNX，且不受旧联机路径污染。"""
        self.assertIn("nana", RULE_BRAIN_MODES)
        brain = OnnxStrongholdBrain(
            brain_mode="nana",
            model_path="models/coop/victoria_v8_w22.onnx",
        )
        self.assertIsNone(brain.session)
        self.assertIsInstance(brain.teacher, NanaFullRulePolicy)
        self.assertEqual(brain.teacher.placement_variant, "default")
        self.assertEqual(brain.env.difficulty_mode, "mode_single_20")
        self.assertTrue(brain.uses_nana_placement())
        self.assertIn(NANA_LABEL, brain.active_engine_name)

        # 指定专精阵营（支持直接传或 nana:阵营 前缀）
        brain_vic = OnnxStrongholdBrain(brain_mode="nana", model_path="nana:谢拉格")
        self.assertEqual(brain_vic.focus_faction, "谢拉格")
        self.assertEqual(brain_vic.env.focus_faction, "谢拉格")
        self.assertIn("谢拉格", brain_vic.active_engine_name)

        # 非 nana 大脑绝不误触发 uses_nana_placement
        brain_rule = OnnxStrongholdBrain(brain_mode="rule")
        self.assertFalse(brain_rule.uses_nana_placement())

    def test_nana_opening_strategy_and_rest_decisions(self) -> None:
        """nana 大脑能正确执行开局选策、休整期买牌/决策并遵守 avoid_covenants。"""
        brain = OnnxStrongholdBrain(brain_mode="nana")
        brain.set_banned_covenants({"萨尔贡", "阿戈尔", "伊比利亚", "卡西米尔", "莱塔尼亚"})
        brain.set_avoid_covenants(["叙拉古"])

        # 开局选策应能挑出合法候选（含维多利亚开放时的 band_victoria）
        picked_sid, reason = brain.predict_opening_strategy(
            ["band_lmlee", "band_victoria", "band_sarkazb"],
        )
        self.assertEqual(picked_sid, "band_victoria")
        self.assertTrue(reason)

        # 休整期常规决策：塞一张维多利亚干员到商店，应该能产出合法动作且记录清晰原因
        brain.set_strategy("band_victoria")
        env = brain.env
        env.round_num = 1
        env.money = 10
        env.level = 1
        op_spec = env.catalog.operators["凯瑟琳"]
        env.shop = [
            ShopCard(slot=0, kind="operator", name=op_spec.name, tier=op_spec.tier, price=3, op_spec=op_spec)
        ] + [
            ShopCard(slot=i, kind="operator", name=op_spec.name, tier=op_spec.tier, price=3, op_spec=op_spec, bought=True)
            for i in range(1, 6)
        ]
        act, _val = brain.predict_action()
        self.assertEqual(act, ACT_BUY_START)
        self.assertTrue(brain.last_decision.get("reason"))

        # 避开阵营硬屏蔽：如果商店只有被避开阵营（叙拉古）的卡，绝不能买它
        sira_op = next(
            op for op in env.catalog.operators.values()
            if op.core_covenants == ("叙拉古",) and op.tier <= 2
        )
        env.shop[0] = ShopCard(slot=0, kind="operator", name=sira_op.name, tier=sira_op.tier, price=2, op_spec=sira_op)
        act2, _ = brain.predict_action()
        self.assertNotEqual(act2, ACT_BUY_START)

    def test_nana_live_placement_honors_locks_facings_and_presets(self) -> None:
        """nana 战前布阵自动走奈奈 V4 联合摆位，严格保留锁格、在场朝向与自定义预设锁位。"""
        brain = OnnxStrongholdBrain(brain_mode="nana")
        env = brain.env
        env.round_num = 8
        env.level = 4
        cat = env.catalog.operators

        # 构造真实阵型：重装/近卫 + 医疗 + 远程输出
        names = ["凯瑟琳", "白铁", "涤火杰西卡", "哈洛德", "澄闪"]
        env.board = [UnitInst(spec=cat[n], elite=(i < 2)) for i, n in enumerate(names) if n in cat]
        env.bench = []
        env._auto_select_roster()

        # 选用同时包含高台与可部署地面的标准地图，保证测试稳定可复现
        env.map_data = next(
            m for m in env.catalog.maps.values()
            if any(t.is_high and can_place_unit_on_tile(UnitInst(spec=cat["澄闪"]).to_combat_spec(), t) for t in m.tiles.values())
            and any((not t.is_high) and (not t.is_sealed_ground) and can_place_unit_on_tile(UnitInst(spec=cat["凯瑟琳"]).to_combat_spec(), t) for t in m.tiles.values())
        )
        # 找一个合法高台给澄闪作为在场锁定，找一个合法地面格给凯瑟琳作为自定义预设锁位
        high_tile = next(
            t for t in env.map_data.tiles.values()
            if t.is_high and can_place_unit_on_tile(UnitInst(spec=cat["澄闪"]).to_combat_spec(), t)
        )
        ground_tile = next(
            t for t in env.map_data.tiles.values()
            if (not t.is_high) and (not t.is_sealed_ground) and can_place_unit_on_tile(UnitInst(spec=cat["凯瑟琳"]).to_combat_spec(), t)
        )
        locked_cell = (high_tile.col, high_tile.row)
        preset_cell = (ground_tile.col, ground_tile.row)

        brain.set_custom_preset({
            "name": "测试预设",
            "lock_positions": True,
            "units": [
                {"name": "凯瑟琳", "col": preset_cell[0], "row": preset_cell[1], "facing": "up", "priority": "must"}
            ],
        })

        placed = brain.plan_board_deployment(
            "balanced",
            locked_board={locked_cell: "澄闪"},
            live_meta={locked_cell: {"name": "澄闪", "facing": "left"}},
        )
        self.assertEqual(len(placed), len(env.board))
        self.assertIn(NANA_LABEL, brain.last_lookahead_note)

        # 校验零重格、全部朝向合法、全部地形合法
        seen_cells: set[tuple[int, int]] = set()
        by_name = {}
        for pu in placed:
            cell = (pu.col, pu.row)
            self.assertNotIn(cell, seen_cells, f"出现重复格位 {cell}")
            seen_cells.add(cell)
            self.assertIn(pu.facing, FACINGS)
            tile = env.map_data.tiles.get(cell)
            self.assertIsNotNone(tile)
            self.assertTrue(can_place_unit_on_tile(pu.unit, tile))
            by_name[pu.unit.name] = pu

        # 预设锁位（凯瑟琳）精确锁定坐标与朝向
        self.assertEqual((by_name["凯瑟琳"].col, by_name["凯瑟琳"].row), preset_cell)
        self.assertEqual(by_name["凯瑟琳"].facing, "up")
        # 屏幕锁定在场干员（澄闪）保留原格与原朝向
        self.assertEqual((by_name["澄闪"].col, by_name["澄闪"].row), locked_cell)
        self.assertEqual(by_name["澄闪"].facing, "left")

    def test_nana_presets_never_displace_live_occupants(self) -> None:
        brain = OnnxStrongholdBrain(brain_mode="nana")
        env = brain.env
        env.map_data = env.catalog.maps["m05"]
        env.round_num, env.level = 8, 4
        env.board = [UnitInst(env.catalog.operators[n]) for n in ("凯瑟琳", "慕斯")]
        env.bench = []
        brain._override_locked_fields.update(("board", "bench"))
        target, other = (2, 0), (3, 0)
        brain.set_custom_preset({
            "name": "预设与实机冲突", "lock_positions": True,
            "units": [{"name": "凯瑟琳", "col": 2, "row": 0, "facing": "up", "priority": "must"}],
        })
        for cell, name in ((target, ""), (target, "慕斯"), (other, "凯瑟琳"), (target, "凯瑟琳")):
            with self.subTest(cell=cell, occupant=name):
                plan = brain.plan_board_deployment(
                    locked_board={cell: name}, live_meta={cell: {"name": name, "facing": "left"}},
                )
                placed = {(p.col, p.row): p for p in plan}
                self.assertEqual(len(placed), 2)
                self.assertCountEqual([p.unit.name for p in plan], ["凯瑟琳", "慕斯"])
                if name:
                    self.assertEqual((placed[cell].unit.name, placed[cell].facing), (name, "left"))
                else:
                    self.assertNotIn(cell, placed)

    def test_nana_duplicate_locks_survive_rescan_and_partial_elite_info(self) -> None:
        brain = OnnxStrongholdBrain(brain_mode="nana")
        env = brain.env
        env.map_data = env.catalog.maps["m05"]
        env.round_num, env.level = 8, 4
        env.board = [UnitInst(env.catalog.operators["凯瑟琳"], elite=flag) for flag in (True, False)]
        env.bench = []
        brain._override_locked_fields.update(("board", "bench"))
        a, b = (2, 0), (3, 0)
        # 前两次仅对调了格子，副本传入顺序仍是普通、精锐。第三次首格精锐标记漏读。
        for first, second, detected in ((a, b, False), (b, a, False), (a, b, None)):
            with self.subTest(first=first, detected=detected):
                plan = brain.plan_board_deployment(
                    locked_board={first: "凯瑟琳", second: "凯瑟琳"},
                    live_meta={first: {"elite": detected, "facing": "left"},
                               second: {"elite": True, "facing": "left"}},
                )
                self.assertEqual({(p.col, p.row): p.unit.elite for p in plan}, {first: False, second: True})

    def test_one_known_copy_stays_on_its_confirmed_tile(self) -> None:
        """名单只有一个精锐副本，两格报同名时，不能让先遍历的未确认格拿走它。"""
        a, b = (2, 0), (3, 0)
        for engine in ("nana", "astra"):
            for first_elite in (None, False):
                with self.subTest(engine=engine, first_elite=first_elite):
                    brain = OnnxStrongholdBrain(brain_mode=engine)
                    env = brain.env
                    env.map_data = env.catalog.maps["m05"]
                    env.round_num, env.level = 8, 4
                    env.board = [UnitInst(env.catalog.operators["凯瑟琳"], elite=True)]
                    env.bench = []
                    brain._override_locked_fields.update(("board", "bench"))
                    plan = brain.plan_board_deployment(
                        locked_board={a: "凯瑟琳", b: "凯瑟琳"},
                        live_meta={a: {"elite": first_elite, "facing": "up"},
                                   b: {"elite": True, "facing": "left"}},
                    )
                    self.assertEqual([(p.col, p.row, p.facing, p.unit.elite) for p in plan],
                                     [(*b, "left", True)])

    def test_controller_and_web_ui_nana_wiring_and_cleanup(self) -> None:
        """校验 Controller / WebUI / HTML / interface.json 已注册独立 nana 大脑并彻底移除临时摆位下拉框。"""
        ctrl = StrongholdAgentController()
        br = ctrl._get_brain("nana", "models/best.onnx", focus_faction="维多利亚")
        self.assertEqual(br.brain_mode, "nana")
        self.assertIsInstance(br.teacher, NanaFullRulePolicy)
        self.assertEqual(br.focus_faction, "维多利亚")
        self.assertTrue(br.uses_nana_placement())

        # HTML 校验：#selBrain 含 nana，且无临时 #selPlacement
        html = workbench_sources(ROOT / "ui")
        m_sel = re.search(r'<select\s+id="selBrain"[^>]*>(.*?)</select>', html, flags=re.S)
        self.assertIsNotNone(m_sel)
        opts = re.findall(r'<option\s+value="([^"]+)"', m_sel.group(1))
        self.assertEqual(opts, ["onnx", "astra", "nana"])
        self.assertNotIn("selPlacement", html)
        self.assertNotIn("fieldPlacementEngine", html)
        self.assertNotIn("\x7e", html)

        # interface.json 校验：决策大脑含 nana，已移除独立 摆位引擎 选项
        iface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        self.assertNotIn("摆位引擎", iface.get("option", {}))
        for t in iface.get("task", []):
            self.assertNotIn("摆位引擎", t.get("option", []))
        brain_cases = iface["option"]["决策大脑"]["cases"]
        nana_cases = [
            c for c in brain_cases
            if c.get("pipeline_override", {}).get("Stronghold_ExecuteRestTurn", {})
            .get("attach", {}).get("brain") == "nana"
        ]
        self.assertEqual(len(nana_cases), 1)

        # WebUI meta / _resolve_predict_brain 校验
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "run_live.py", root / "run_live.py")
            wctrl = StrongholdWebController(root_dir=root)
            meta = wctrl.get_meta()
            self.assertEqual([b["id"] for b in meta.get("brain_modes", [])], ["onnx", "astra", "nana"])
            self.assertNotIn("placement_engines", meta)

            pred_brain = wctrl._resolve_predict_brain(
                ctrl,
                {"brain": "nana", "focus_faction": "炎", "model_path": "nana:炎"},
            )
            self.assertEqual(pred_brain.brain_mode, "nana")
            self.assertIsInstance(pred_brain.teacher, NanaFullRulePolicy)
            self.assertEqual(pred_brain.focus_faction, "炎")
            self.assertTrue(pred_brain.uses_nana_placement())

            # 仅传 model_path="nana:谢拉格"（未重复传 focus_faction）也应正确解析专精阵营
            pred_from_model = wctrl._resolve_predict_brain(
                ctrl,
                {"brain": "nana", "model_path": "nana:谢拉格"},
            )
            self.assertEqual(pred_from_model.brain_mode, "nana")
            self.assertEqual(pred_from_model.focus_faction, "谢拉格")

    def test_nana_planner_failure_keeps_live_units_and_reserved_tiles(self) -> None:
        from unittest.mock import patch

        brain = OnnxStrongholdBrain(brain_mode="nana")
        env = brain.env
        env.map_data = env.catalog.maps["m05"]
        env.round_num, env.level = 10, 4
        names = ("凯瑟琳", "白铁", "涤火杰西卡", "澄闪")
        env.board = [UnitInst(env.catalog.operators[n]) for n in names]
        env.bench = []
        brain._override_locked_fields.update(("board", "bench"))
        taken, placed = (2, 0), (3, 0)
        brain.set_custom_preset({
            "name": "预设冲突", "lock_positions": True,
            "units": [{"name": "凯瑟琳", "col": 2, "row": 0, "facing": "up", "priority": "must"}],
        })
        with patch("agent.onnx_brain.plan_nana_wave_full", side_effect=RuntimeError("算不出阵型")) as planner:
            plan = brain.plan_board_deployment(
                locked_board={taken: "未识别", placed: "凯瑟琳"},
                live_meta={placed: {"name": "凯瑟琳", "facing": "left"}},
            )
        planner.assert_called_once()
        actual = {(p.col, p.row): p for p in plan}
        self.assertEqual(len(actual), len(names))
        self.assertCountEqual([p.unit.name for p in plan], names)
        self.assertNotIn(taken, actual)
        self.assertEqual((actual[placed].unit.name, actual[placed].facing), ("凯瑟琳", "left"))
        self.assertIn("回退", brain.last_lookahead_note)

    def test_nana_degradation_in_coop_and_missing_module(self) -> None:
        """联机难度或缺失 nana_placement 模块时，策略、引擎名与摆位路径均须一致降级。"""
        from unittest.mock import patch

        coop_brain = OnnxStrongholdBrain(brain_mode="nana", difficulty_mode="mode_multi_abyss")
        self.assertNotIsInstance(coop_brain.teacher, NanaFullRulePolicy)
        self.assertFalse(coop_brain.uses_nana_placement())
        self.assertNotIn(NANA_LABEL, coop_brain.active_engine_name)
        self.assertTrue(coop_brain.active_engine_name.startswith("RuleTeacher("))
        cat = coop_brain.env.catalog.operators
        coop_brain.env.board = [UnitInst(spec=cat["凯瑟琳"]), UnitInst(spec=cat["澄闪"])]
        coop_brain._override_locked_fields.update(("board", "bench"))
        with patch("agent.onnx_brain.plan_nana_wave_full", side_effect=AssertionError("联机降级不应调用奈奈摆位")):
            self.assertEqual(len(coop_brain.plan_board_deployment("balanced")), 2)

        with patch("agent.onnx_brain._HAS_NANA_FULL_RULE", False):
            missing_brain = OnnxStrongholdBrain(brain_mode="nana")
            self.assertNotIsInstance(missing_brain.teacher, NanaFullRulePolicy)
            self.assertFalse(missing_brain.uses_nana_placement())
            self.assertNotIn(NANA_LABEL, missing_brain.active_engine_name)
            self.assertTrue(missing_brain.active_engine_name.startswith("RuleTeacher("))


if __name__ == "__main__":
    unittest.main(verbosity=2)
