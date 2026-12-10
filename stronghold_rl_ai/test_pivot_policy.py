"""
《明日方舟·卫戍协议：盟约》Pivot 动态转型策略引擎与评测脚本单元测试。

运行方式：
  python -X utf8 -m unittest stronghold_rl_ai/test_pivot_policy.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np

from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_FREEZE,
    ACT_REFRESH,
    ACT_SELL_START,
    ACT_UPGRADE,
    GameCatalog,
    OP_PRICE_BY_TIER,
    SHOP_SLOTS,
    ShopCard,
    StrongholdRLEnv,
    UnitInst,
)
from eval_pivot_hybrid import build_eval_env, resolve_weight_map
from pivot_policy import (
    EXCLUDED_PIVOT_ECON_CARDS,
    FACTION_TO_COOP_ONNX,
    FACTION_TO_SOLO_ONNX,
    FACTION_TO_WAVE18_PT,
    FACTION_TO_WAVE19_PT,
    HybridPivotPolicy,
    PIVOT_CORE_CARDS,
    PivotRuleTeacher,
    SOLO_FACTION_PRIOR,
    WAVE18_FACTION_PRIOR,
    apply_transition_sell_guard,
)


def _make_empty_shop() -> list[ShopCard]:
    return [
        ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True)
        for s in range(SHOP_SLOTS)
    ]


def _make_op_card(env: StrongholdRLEnv, slot: int, name: str, price: int | None = None) -> ShopCard:
    spec = env.catalog.operators[name]
    p = OP_PRICE_BY_TIER[spec.tier] if price is None else int(price)
    return ShopCard(slot=slot, kind="operator", name=spec.name, tier=spec.tier, price=p, bought=False, op_spec=spec)


def _enter_rest_phase(env: StrongholdRLEnv, seed: int = 100, *, strategy_id: str = "band_amiya") -> None:
    env.reset(seed=seed)
    env.in_strategy_pick = False
    env.strategy_id = strategy_id
    env.banned_core = set()
    env.board = []
    env.bench = []
    env.equip_bag = []
    env.layers = {}
    env.frozen = False
    env.freeze_toggles_this_shop = 0
    env._saved_shop_before_promo = None
    env._pending_promo_tiers = []
    env._bonus_used_this_round = False
    env.steps_this_round = 0
    env.shop = _make_empty_shop()


class TestPivotPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = _THIS_DIR / "data"
        cls.catalog = GameCatalog.load(cls.data_dir)
        raw_ops = json.loads((cls.data_dir / "operators.json").read_text(encoding="utf-8"))
        cls.json_op_map = {item["name"]: item for item in raw_ops["operators"]}

    # -------------------------------------------------------------------------
    # 1. env.py level + 1 晋升修复验证
    # -------------------------------------------------------------------------
    def test_01_env_promo_tier_follows_level_plus_one(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=42, enable_tile_placement=True)
        _enter_rest_phase(env, seed=42, strategy_id="band_amiya")

        # 选一个 1 费干员
        t1_spec = env.allowed_ops_by_tier[1][0]

        # 场景 A：L4 合成 1 费三合一 -> 晋升三选一全部是 T5
        env.level = 4
        env.board = [UnitInst(spec=t1_spec), UnitInst(spec=t1_spec)]
        merged, _ = env._add_operator(t1_spec, allow_promo=True)
        self.assertTrue(merged)
        self.assertTrue(env.in_promo_shop)
        promo_cards_l4 = [c for c in env.shop if (not c.bought) and c.name]
        self.assertEqual(len(promo_cards_l4), 3)
        self.assertTrue(all(c.tier == 5 for c in promo_cards_l4), f"L4 晋升应全为 T5，实际 {[c.tier for c in promo_cards_l4]}")

        # 场景 B：先升到 L5 再合成 1 费三合一 -> 晋升三选一全部是 T6
        _enter_rest_phase(env, seed=43, strategy_id="band_amiya")
        t1_spec_b = env.allowed_ops_by_tier[1][0]
        env.level = 5
        env.board = [UnitInst(spec=t1_spec_b), UnitInst(spec=t1_spec_b)]
        merged_b, _ = env._add_operator(t1_spec_b, allow_promo=True)
        self.assertTrue(merged_b)
        self.assertTrue(env.in_promo_shop)
        promo_cards_l5 = [c for c in env.shop if (not c.bought) and c.name]
        self.assertEqual(len(promo_cards_l5), 3)
        self.assertTrue(all(c.tier == 6 for c in promo_cards_l5), f"L5 晋升应全为 T6，实际 {[c.tier for c in promo_cards_l5]}")

        # 场景 C：band_bonus（二重奏）在 L4 合成 -> 排队 2 次晋升都按合成瞬间 level + 1 (= T5)
        _enter_rest_phase(env, seed=44, strategy_id="band_bonus")
        t1_spec_c = env.allowed_ops_by_tier[1][0]
        env.level = 4
        env.board = [UnitInst(spec=t1_spec_c), UnitInst(spec=t1_spec_c)]
        merged_c, _ = env._add_operator(t1_spec_c, allow_promo=True)
        self.assertTrue(merged_c)
        self.assertTrue(env.in_promo_shop)
        self.assertEqual(env._pending_promo_tiers, [4])
        first_promo = [c for c in env.shop if (not c.bought) and c.name]
        self.assertEqual(len(first_promo), 3)
        self.assertTrue(all(c.tier == 5 for c in first_promo))

        # 故意改动 env.level 后买第 1 张，验证第 2 次排队晋升仍严格按合成瞬间 base_level=4 -> T5
        env.level = 2
        first_slot = first_promo[0].slot
        env.step(ACT_BUY_START + first_slot)
        self.assertTrue(env.in_promo_shop)
        second_promo = [c for c in env.shop if (not c.bought) and c.name]
        self.assertEqual(len(second_promo), 3)
        self.assertTrue(all(c.tier == 5 for c in second_promo), f"二重奏第2次晋升应仍为 T5，实际 {[c.tier for c in second_promo]}")

        # 买完第 2 张后退出晋升商店
        env.step(ACT_BUY_START + second_promo[0].slot)
        self.assertFalse(env.in_promo_shop)

    # -------------------------------------------------------------------------
    # 2. PIVOT_CORE_CARDS 与公共映射静态契约验证
    # -------------------------------------------------------------------------
    def test_02_core_cards_and_contracts_valid(self) -> None:
        expected_factions = set(self.catalog.core_covenants)
        self.assertEqual(len(expected_factions), 10)
        self.assertEqual(set(PIVOT_CORE_CARDS.keys()), expected_factions)
        self.assertEqual(set(WAVE18_FACTION_PRIOR.keys()), expected_factions)
        self.assertEqual(set(SOLO_FACTION_PRIOR.keys()), expected_factions)
        self.assertEqual(set(FACTION_TO_COOP_ONNX.keys()), expected_factions)
        self.assertEqual(set(FACTION_TO_SOLO_ONNX.keys()), expected_factions)
        self.assertEqual(set(FACTION_TO_WAVE18_PT.keys()), expected_factions)
        self.assertEqual(set(FACTION_TO_WAVE19_PT.keys()), expected_factions)

        expected_excluded = {"老鲤", "异客", "温蒂", "流明", "远牙", "归溟幽灵鲨", "水月"}
        self.assertEqual(EXCLUDED_PIVOT_ECON_CARDS, expected_excluded)
        for ex_name in EXCLUDED_PIVOT_ECON_CARDS:
            self.assertIn(ex_name, self.json_op_map, f"排除经济卡缺失: {ex_name}")

        tier_weight = {6: 3.0, 5: 2.0, 4: 1.5}
        for fac, tbl in PIVOT_CORE_CARDS.items():
            self.assertGreater(len(tbl), 0, f"阵营 {fac} 锚点表为空")
            self.assertEqual(set(tbl.keys()) & EXCLUDED_PIVOT_ECON_CARDS, set(), f"阵营 {fac} 混入了排除经济卡")
            for op_name, w in tbl.items():
                self.assertIn(op_name, self.json_op_map, f"data/operators.json 中找不到锚点干员: {op_name}")
                self.assertIn(op_name, self.catalog.operators, f"GameCatalog 中找不到锚点干员: {op_name}")
                spec = self.catalog.operators[op_name]
                self.assertIn(fac, spec.core_covenants, f"干员 {op_name} 不属于核心阵营 {fac}: {spec.core_covenants}")
                self.assertEqual(w, tier_weight[spec.tier], f"干员 {op_name} (T{spec.tier}) 权重应为 {tier_weight[spec.tier]}，实际 {w}")

        for fac in expected_factions:
            self.assertTrue(FACTION_TO_COOP_ONNX[fac].startswith("coop/"))
            self.assertTrue(FACTION_TO_COOP_ONNX[fac].endswith("_v7_sb.onnx"))
            self.assertTrue(FACTION_TO_SOLO_ONNX[fac].endswith("_v7_grid.onnx"))
            self.assertTrue(FACTION_TO_WAVE18_PT[fac].startswith("runs/v7_2801_sb_"))
            self.assertTrue(FACTION_TO_WAVE18_PT[fac].endswith("/checkpoints/best.pt"))
            self.assertTrue(FACTION_TO_WAVE19_PT[fac].startswith("runs/v7_2801_sb_p2_"))
            self.assertTrue(FACTION_TO_WAVE19_PT[fac].endswith("/checkpoints/best.pt"))

    # -------------------------------------------------------------------------
    # 3. 铁律「先上本后碰牌」：钱够时必先 ACT_UPGRADE，下一步立刻碰牌
    # -------------------------------------------------------------------------
    def test_03_upgrade_before_triple_when_affordable(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=101, enable_tile_placement=True)
        _enter_rest_phase(env, seed=101)
        env.round_num = 5
        env.level = 4
        env.upgrade_cost = 6
        env.money = 8  # 6(升本) + 2(T1 碰牌) = 8

        t1_name = "折桠"
        t1_spec = env.catalog.operators[t1_name]
        env.board = [UnitInst(spec=t1_spec), UnitInst(spec=t1_spec)]
        env.shop[0] = _make_op_card(env, 0, t1_name, price=2)

        teacher = PivotRuleTeacher(pool="coop")
        act1 = teacher.select_action(env)
        self.assertEqual(act1, ACT_UPGRADE)
        self.assertEqual(teacher.last_action_tag, "upgrade_before_triple")
        self.assertEqual(teacher.stats["upgrade_before_triple"], 1)

        env.step(act1)
        self.assertEqual(env.level, 5)
        self.assertEqual(env.money, 2)

        act2 = teacher.select_action(env)
        self.assertEqual(act2, ACT_BUY_START + 0)
        self.assertEqual(teacher.last_action_tag, "triple_buy")
        self.assertEqual(teacher.stats["triple_buys"], 1)

        env.step(act2)
        self.assertTrue(env.in_promo_shop)
        promos = [c for c in env.shop if (not c.bought) and c.name]
        self.assertTrue(all(c.tier == 6 for c in promos), "先升 L5 后碰牌应弹出全 T6 晋升商店")

        # 额外校验 星极（2 张即合精锐）同样遵守先升后碰
        _enter_rest_phase(env, seed=102)
        env.round_num = 4
        env.level = 3
        env.upgrade_cost = 5
        env.money = 8  # 5 + 3 = 8
        astesia = env.catalog.operators["星极"]
        env.board = [UnitInst(spec=astesia)]
        env.shop[1] = _make_op_card(env, 1, "星极", price=3)
        teacher.reset()
        self.assertEqual(teacher.select_action(env), ACT_UPGRADE)
        self.assertEqual(teacher.last_action_tag, "upgrade_before_triple")

    # -------------------------------------------------------------------------
    # 4. 缺 1–2 金卖非对子低价值打工卡凑上本+碰牌（严禁拆对子）
    # -------------------------------------------------------------------------
    def test_04_sell_disposable_for_upgrade_triple(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=110, enable_tile_placement=True)
        _enter_rest_phase(env, seed=110)
        env.round_num = 5
        env.level = 4
        env.upgrade_cost = 6
        env.money = 7  # 缺 1 金（6 + 2 - 7 = 1）

        triple_spec = env.catalog.operators["折桠"]
        pair_spec = env.catalog.operators["烈夏"]
        dummy_spec = env.catalog.operators["角峰"]
        env.board = [UnitInst(spec=triple_spec), UnitInst(spec=triple_spec), UnitInst(spec=pair_spec)]
        # bench[0] 是对子烈夏（不可拆），bench[1] 是低价值单卡角峰（应卖）
        env.bench = [UnitInst(spec=pair_spec), UnitInst(spec=dummy_spec)]
        env.shop[0] = _make_op_card(env, 0, "折桠", price=2)

        teacher = PivotRuleTeacher(pool="coop")
        act1 = teacher.select_action(env)
        self.assertEqual(act1, ACT_SELL_START + 1, "应出售非对子打工卡角峰，严禁拆烈夏对子")
        self.assertEqual(teacher.last_action_tag, "sell_for_upgrade_triple")
        self.assertEqual(teacher.stats["sell_for_upgrade_triple"], 1)

        env.step(act1)
        self.assertEqual(env.money, 8)
        self.assertEqual(teacher.select_action(env), ACT_UPGRADE)
        env.step(ACT_UPGRADE)
        self.assertEqual(teacher.select_action(env), ACT_BUY_START + 0)

        # 缺 2 金：出售售价为 2 的「铸铁」一步凑齐
        _enter_rest_phase(env, seed=111)
        env.round_num = 5
        env.level = 4
        env.upgrade_cost = 6
        env.money = 6  # 缺 2 金
        env.board = [UnitInst(spec=triple_spec), UnitInst(spec=triple_spec)]
        env.bench = [UnitInst(spec=env.catalog.operators["铸铁"])]
        env.shop[0] = _make_op_card(env, 0, "折桠", price=2)
        teacher.reset()
        act_cast = teacher.select_action(env)
        self.assertEqual(act_cast, ACT_SELL_START + 0)
        self.assertEqual(teacher.last_action_tag, "sell_for_upgrade_triple")
        env.step(act_cast)
        self.assertEqual(env.money, 8)
        self.assertEqual(teacher.select_action(env), ACT_UPGRADE)

        # 缺 2 金：整备区有 2 张 1 金非对子打工卡 -> 连续卖 2 张凑齐后先升后碰
        _enter_rest_phase(env, seed=112)
        env.round_num = 5
        env.level = 4
        env.upgrade_cost = 6
        env.money = 6  # 缺 2 金
        env.board = [UnitInst(spec=triple_spec), UnitInst(spec=triple_spec)]
        env.bench = [
            UnitInst(spec=env.catalog.operators["角峰"]),
            UnitInst(spec=env.catalog.operators["砾"]),
        ]
        env.shop[0] = _make_op_card(env, 0, "折桠", price=2)
        teacher.reset()
        s1 = teacher.select_action(env)
        self.assertIn(s1, (ACT_SELL_START + 0, ACT_SELL_START + 1))
        self.assertEqual(teacher.last_action_tag, "sell_for_upgrade_triple")
        env.step(s1)
        s2 = teacher.select_action(env)
        self.assertEqual(s2, ACT_SELL_START + 0)
        env.step(s2)
        self.assertEqual(env.money, 8)
        self.assertEqual(teacher.select_action(env), ACT_UPGRADE)

    # -------------------------------------------------------------------------
    # 5. 缺 1–3 金且无合适打工卡可卖 -> 锁店 ACT_FREEZE，且绝不反复解锁或提前买掉
    # -------------------------------------------------------------------------
    def test_05_freeze_for_upgrade_triple_no_unfreeze_loop(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=120, enable_tile_placement=True)
        _enter_rest_phase(env, seed=120)
        env.round_num = 5
        env.hp = 20
        env.level = 4
        env.upgrade_cost = 7
        env.money = 6  # 缺 3 金（7 + 2 - 6 = 3）

        triple_spec = env.catalog.operators["折桠"]
        pair_spec = env.catalog.operators["烈夏"]
        env.board = [UnitInst(spec=triple_spec), UnitInst(spec=triple_spec), UnitInst(spec=pair_spec)]
        env.bench = [UnitInst(spec=pair_spec)]  # 只有对子，无低价值散卡可卖
        env.shop[0] = _make_op_card(env, 0, "折桠", price=2)

        teacher = PivotRuleTeacher(pool="coop")
        act1 = teacher.select_action(env)
        self.assertEqual(act1, ACT_FREEZE)
        self.assertEqual(teacher.last_action_tag, "freeze_for_upgrade_triple")
        self.assertEqual(teacher.stats["freeze_for_upgrade_triple"], 1)

        env.step(act1)
        self.assertTrue(env.frozen)

        # 即使人为允许再次点击 freeze_toggles_this_shop=0，也绝不解锁、绝不刷新、绝不提前买 slot 0 碰牌
        env.freeze_toggles_this_shop = 0
        act2 = teacher.select_action(env)
        self.assertNotEqual(act2, ACT_FREEZE, "已冻结时绝不能反复解锁")
        self.assertNotEqual(act2, ACT_REFRESH, "已冻结等升碰时绝不能刷新洗店")
        self.assertNotEqual(act2, ACT_BUY_START + 0, "已冻结等升碰时绝不能同回合提前碰掉")
        self.assertEqual(act2, ACT_END_BALANCED)

    # -------------------------------------------------------------------------
    # 6. 纯经济/通用外挂卡绝不误触发转型
    # -------------------------------------------------------------------------
    def test_06_excluded_econ_cards_never_trigger_pivot(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=130, enable_tile_placement=True)
        teacher = PivotRuleTeacher(pool="coop")

        # 逐张单独检测
        for ex_name in sorted(EXCLUDED_PIVOT_ECON_CARDS):
            _enter_rest_phase(env, seed=130)
            env.round_num = 3
            env.board = [UnitInst(spec=env.catalog.operators[ex_name], elite=True)]
            fac, card, reason = teacher.detect_pivot_faction(env)
            self.assertIsNone(fac, f"纯经济卡 {ex_name} 误触发了转型 -> {fac}")
            self.assertIsNone(card)
            self.assertEqual(reason, "")

        # 7 张全部同时在场 + 整备区，依然绝不触发
        _enter_rest_phase(env, seed=131)
        env.round_num = 4
        ex_units = [UnitInst(spec=env.catalog.operators[n], elite=True) for n in sorted(EXCLUDED_PIVOT_ECON_CARDS)]
        env.board = ex_units[:4]
        env.bench = ex_units[4:]
        fac, card, reason = teacher.detect_pivot_faction(env)
        self.assertIsNone(fac)
        self.assertIsNone(card)
        self.assertEqual(reason, "")

    # -------------------------------------------------------------------------
    # 7. 多阵营核心卡决胜（锏 / 烛煌 / 薇薇安娜）与 Ban 表严格隔离
    # -------------------------------------------------------------------------
    def test_07_multi_faction_anchor_tiebreak_and_ban_filter(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=140, enable_tile_placement=True)
        teacher = PivotRuleTeacher(pool="coop")

        # (a) 锏（卡西米尔 0.68 / 谢拉格 0.65 / 莱塔尼亚 0.57）：无上下文按先验选卡西米尔
        _enter_rest_phase(env, seed=140, strategy_id="band_amiya")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["锏"])]
        fac, card, reason = teacher.detect_pivot_faction(env)
        self.assertEqual((fac, card, reason), ("卡西米尔", "锏", "anchor"))

        # (b) 锏 + 2 名谢拉格干员 -> 谢拉格反超
        env.board.append(UnitInst(spec=env.catalog.operators["角峰"]))
        env.bench.append(UnitInst(spec=env.catalog.operators["初雪"]))
        fac, card, reason = teacher.detect_pivot_faction(env)
        self.assertEqual((fac, card, reason), ("谢拉格", "锏", "anchor"))

        # (c) 锏 + 莱塔尼亚高叠层(30层 => +0.90) -> 莱塔尼亚反超
        _enter_rest_phase(env, seed=141, strategy_id="band_amiya")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["锏"])]
        env.layers = {"莱塔尼亚": 30}
        fac, card, reason = teacher.detect_pivot_faction(env)
        self.assertEqual((fac, card, reason), ("莱塔尼亚", "锏", "anchor"))

        # (d) 锏 + 策略关联谢拉格(+1.2) -> 谢拉格反超
        _enter_rest_phase(env, seed=142, strategy_id="band_kjerag2")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["锏"])]
        fac, card, reason = teacher.detect_pivot_faction(env)
        self.assertEqual((fac, card, reason), ("谢拉格", "锏", "anchor"))

        # (e) Ban 卡西米尔 -> 绝不选卡西米尔，改选谢拉格；同 Ban 卡西米尔+谢拉格 -> 莱塔尼亚；全 Ban -> None
        _enter_rest_phase(env, seed=143, strategy_id="band_amiya")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["锏"])]
        env.banned_core = {"卡西米尔"}
        self.assertEqual(teacher.detect_pivot_faction(env)[0], "谢拉格")
        env.banned_core = {"卡西米尔", "谢拉格"}
        self.assertEqual(teacher.detect_pivot_faction(env)[0], "莱塔尼亚")
        env.banned_core = {"卡西米尔", "谢拉格", "莱塔尼亚"}
        self.assertEqual(teacher.detect_pivot_faction(env), (None, None, ""))

        # (f) 烛煌（维多利亚 0.67 / 炎 0.60）
        _enter_rest_phase(env, seed=144, strategy_id="band_amiya")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["烛煌"])]
        self.assertEqual(teacher.detect_pivot_faction(env), ("维多利亚", "烛煌", "anchor"))
        env.bench = [UnitInst(spec=env.catalog.operators["拜松"]), UnitInst(spec=env.catalog.operators["风絮"])]
        self.assertEqual(teacher.detect_pivot_faction(env), ("炎", "烛煌", "anchor"))
        env.bench = []
        env.banned_core = {"维多利亚"}
        self.assertEqual(teacher.detect_pivot_faction(env), ("炎", "烛煌", "anchor"))

        # (g) 薇薇安娜（卡西米尔 0.68 / 莱塔尼亚 0.57）
        _enter_rest_phase(env, seed=145, strategy_id="band_amiya")
        env.round_num = 4
        env.board = [UnitInst(spec=env.catalog.operators["薇薇安娜"])]
        self.assertEqual(teacher.detect_pivot_faction(env), ("卡西米尔", "薇薇安娜", "anchor"))
        env.bench = [UnitInst(spec=env.catalog.operators["车尔尼"])]
        self.assertEqual(teacher.detect_pivot_faction(env), ("莱塔尼亚", "薇薇安娜", "anchor"))

    # -------------------------------------------------------------------------
    # 8. 过渡期防误卖护栏 apply_transition_sell_guard
    # -------------------------------------------------------------------------
    def test_08_transition_sell_guard(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=150, enable_tile_placement=True)
        _enter_rest_phase(env, seed=150)
        env.round_num = 6  # pivot_round=5 -> 在 +2 过渡窗口内
        env.bench = [
            UnitInst(spec=env.catalog.operators["塔露拉"]),              # 0: 乌萨斯核心锚点（永久拦截）
            UnitInst(spec=env.catalog.operators["折桠"]),                # 1: 乌萨斯唯一非核心（过渡拦截）
            UnitInst(spec=env.catalog.operators["烈夏"], elite=True),    # 2: 乌萨斯精锐（过渡拦截）
            UnitInst(spec=env.catalog.operators["真理"]),                # 3: 乌萨斯重复普通卡（场上再放 1 张 -> 放行）
            UnitInst(spec=env.catalog.operators["伊桑"]),                # 4: 伊桑（始终放行）
            UnitInst(spec=env.catalog.operators["角峰"]),                # 5: 异阵营卡（放行）
        ]
        env.board = [UnitInst(spec=env.catalog.operators["真理"])]
        mask = env.action_mask()

        # logits: 最高=卖塔露拉(0), 次高=卖折桠(1,也应被跳过!), 第三=卖角峰(5,安全!)
        logits = np.full(env.num_actions, -5.0, dtype=np.float32)
        logits[ACT_SELL_START + 0] = 100.0
        logits[ACT_SELL_START + 1] = 80.0
        logits[ACT_SELL_START + 2] = 60.0
        logits[ACT_SELL_START + 5] = 20.0
        logits[ACT_END_BALANCED] = 10.0

        safe_a, blocked, reason = apply_transition_sell_guard(
            env,
            ACT_SELL_START + 0,
            mask,
            locked_faction="乌萨斯",
            pivot_round=5,
            logits=logits,
            transition_guard_rounds=2,
        )
        self.assertTrue(blocked)
        self.assertIn("permanent_core_anchor", reason)
        self.assertEqual(safe_a, ACT_SELL_START + 5, "应跳过同被拦截的折桠/烈夏，选次优安全动作卖角峰")

        # 过渡期唯一同名折桠被拦截；无 logits 时使用 fallback_action
        safe_b, blocked_b, reason_b = apply_transition_sell_guard(
            env,
            ACT_SELL_START + 1,
            mask,
            locked_faction="乌萨斯",
            pivot_round=5,
            logits=None,
            transition_guard_rounds=2,
            fallback_action=ACT_SELL_START + 5,
        )
        self.assertTrue(blocked_b)
        self.assertIn("transition_faction_unique", reason_b)
        self.assertEqual(safe_b, ACT_SELL_START + 5)

        # 过渡期精锐烈夏被拦截
        _, blocked_e, reason_e = apply_transition_sell_guard(
            env, ACT_SELL_START + 2, mask, locked_faction="乌萨斯", pivot_round=5, transition_guard_rounds=2
        )
        self.assertTrue(blocked_e)
        self.assertIn("transition_faction_elite", reason_e)

        # 过渡期重复非精锐真理放行
        safe_dup, blocked_dup, _ = apply_transition_sell_guard(
            env, ACT_SELL_START + 3, mask, locked_faction="乌萨斯", pivot_round=5, transition_guard_rounds=2
        )
        self.assertFalse(blocked_dup)
        self.assertEqual(safe_dup, ACT_SELL_START + 3)

        # 伊桑秒卖始终放行
        safe_eth, blocked_eth, _ = apply_transition_sell_guard(
            env, ACT_SELL_START + 4, mask, locked_faction="乌萨斯", pivot_round=5, transition_guard_rounds=2
        )
        self.assertFalse(blocked_eth)
        self.assertEqual(safe_eth, ACT_SELL_START + 4)

        # 超过过渡窗口（round_num=8 > 5+2）：折桠放行，塔露拉依然永久拦截！
        env.round_num = 8
        _, blocked_z_late, _ = apply_transition_sell_guard(
            env, ACT_SELL_START + 1, mask, locked_faction="乌萨斯", pivot_round=5, transition_guard_rounds=2
        )
        self.assertFalse(blocked_z_late)
        safe_t_late, blocked_t_late, reason_t_late = apply_transition_sell_guard(
            env, ACT_SELL_START + 0, mask, locked_faction="乌萨斯", pivot_round=5, transition_guard_rounds=2
        )
        self.assertTrue(blocked_t_late)
        self.assertIn("permanent_core_anchor", reason_t_late)
        self.assertEqual(safe_t_late, ACT_END_BALANCED)

        # 全部合法动作都被拦截时的优雅降级放行
        only_anchor_mask = np.zeros(env.num_actions, dtype=np.bool_)
        only_anchor_mask[ACT_SELL_START + 0] = True
        deg_act, deg_blocked, deg_reason = apply_transition_sell_guard(
            env, ACT_SELL_START + 0, only_anchor_mask, locked_faction="乌萨斯", pivot_round=5
        )
        self.assertEqual(deg_act, ACT_SELL_START + 0)
        self.assertFalse(deg_blocked)
        self.assertIn("graceful_allow", deg_reason)

    # -------------------------------------------------------------------------
    # 9. R5 层数兜底转型 & R8 强制兜底转型
    # -------------------------------------------------------------------------
    def test_09_fallback_layers_r5_and_force_round_r8(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=160, enable_tile_placement=True)
        _enter_rest_phase(env, seed=160)
        teacher = PivotRuleTeacher(pool="coop")

        # 放 4 名低阶非锚点乌萨斯干员 + 25 层
        env.board = [
            UnitInst(spec=env.catalog.operators["折桠"]),
            UnitInst(spec=env.catalog.operators["烈夏"]),
            UnitInst(spec=env.catalog.operators["真理"]),
            UnitInst(spec=env.catalog.operators["乌啾"]),
        ]
        env.layers = {"乌萨斯": 25}

        # R4 尚未到兜底回合 -> 不触发
        env.round_num = 4
        self.assertEqual(teacher.detect_pivot_faction(env), (None, None, ""))

        # R5 层数不足 20 -> 不触发
        env.round_num = 5
        env.layers = {"乌萨斯": 19}
        self.assertEqual(teacher.detect_pivot_faction(env), (None, None, ""))

        # R5 层数 >= 20 且不重复 >= 4 -> 触发 fallback_layers
        env.layers = {"乌萨斯": 20}
        self.assertEqual(teacher.detect_pivot_faction(env), ("乌萨斯", None, "fallback_layers"))

        # 若乌萨斯被 Ban，即使达标也绝不触发
        env.banned_core = {"乌萨斯"}
        self.assertEqual(teacher.detect_pivot_faction(env), (None, None, ""))

        # R7 无锚点无层数达标 -> 不触发；R8 -> 强制选未禁综合最高分阵营
        _enter_rest_phase(env, seed=161)
        env.banned_core = {"乌萨斯"}
        env.board = [
            UnitInst(spec=env.catalog.operators["角峰"]),
            UnitInst(spec=env.catalog.operators["初雪"]),
        ]
        env.layers = {"谢拉格": 12}
        env.round_num = 7
        self.assertEqual(teacher.detect_pivot_faction(env), (None, None, ""))
        env.round_num = 8
        fac8, card8, reason8 = teacher.detect_pivot_faction(env)
        self.assertEqual((fac8, card8, reason8), ("谢拉格", None, "fallback_round"))

    # -------------------------------------------------------------------------
    # 10. 多随机种子完整 episode rollout（零非法动作 + 恶意 mock specialist 防误卖）
    # -------------------------------------------------------------------------
    def test_10_full_episode_rollouts_zero_illegal_actions(self) -> None:
        seeds = list(range(202610, 202618))  # 8 局

        # (a) PivotRuleTeacher 完整 8 局（前 4 局 stack_boss=True，后 4 局 stack_boss=False）
        for idx, sd in enumerate(seeds):
            sb = idx < 4
            env = StrongholdRLEnv(data_dir=self.data_dir, enable_tile_placement=True, stack_boss_reward=sb)
            _obs, info = env.reset(seed=sd)
            teacher = PivotRuleTeacher(pool="coop" if sb else "solo")
            done = False
            steps = 0
            while not done:
                mask = info["action_mask"]
                act = teacher.select_action(env)
                self.assertGreaterEqual(act, 0)
                self.assertLess(act, len(mask))
                self.assertTrue(bool(mask[act]), f"PivotRuleTeacher seed={sd} step={steps} 返回非法动作 {act}")
                _obs, _rew, done, _, info = env.step(act)
                steps += 1
                self.assertLess(steps, 1500, f"seed={sd} 疑似死循环")
            self.assertTrue(env.done)
            if teacher.locked_faction is not None:
                self.assertNotIn(teacher.locked_faction, env.banned_core)

        # (b) HybridPivotPolicy + 恶意 mock specialist（故意把所有合法 SELL 动作设最高 logit）
        def evil_sell_specialist(
            _fac: str, _env: StrongholdRLEnv, _obs: np.ndarray, mask: np.ndarray
        ) -> tuple[int, np.ndarray]:
            logits = np.zeros(len(mask), dtype=np.float32)
            for i in range(10):
                a_sell = ACT_SELL_START + i
                if a_sell < len(mask) and bool(mask[a_sell]):
                    logits[a_sell] = 999.0 - i
            logits[ACT_END_BALANCED] = 5.0
            valid = np.flatnonzero(mask)
            best = int(max(valid, key=lambda k: float(logits[int(k)])))
            return best, logits

        for idx, sd in enumerate(seeds):
            sb = idx < 4
            env = StrongholdRLEnv(data_dir=self.data_dir, enable_tile_placement=True, stack_boss_reward=sb)
            obs, info = env.reset(seed=sd)
            pol = HybridPivotPolicy(
                specialist_fn=evil_sell_specialist,
                pool="coop" if sb else "solo",
                transition_guard_rounds=2,
                sync_env_focus=True,
            )
            done = False
            steps = 0
            saw_just_pivoted = 0
            while not done:
                mask = info["action_mask"]
                act, meta = pol.select_action(env, obs=obs, mask=mask)
                self.assertTrue(bool(mask[act]), f"HybridPivotPolicy seed={sd} step={steps} 非法动作 {act}")
                for key in (
                    "phase",
                    "locked_faction",
                    "just_pivoted",
                    "pivot_round",
                    "pivot_trigger_card",
                    "pivot_reason",
                    "action_tag",
                    "guard_blocked",
                    "guard_reason",
                    "teacher_logits",
                ):
                    self.assertIn(key, meta)
                if meta["phase"] == "specialist":
                    t_lg = meta["teacher_logits"]
                    self.assertIsInstance(t_lg, np.ndarray)
                    self.assertEqual(t_lg.shape, (len(mask),))
                    self.assertEqual(t_lg.dtype, np.float32)
                else:
                    self.assertIsNone(meta["teacher_logits"])
                if meta["just_pivoted"]:
                    saw_just_pivoted += 1
                    self.assertEqual(env.focus_faction, meta["locked_faction"])
                    self.assertEqual(meta["phase"], "specialist")
                obs, _rew, done, _, info = env.step(act)
                steps += 1
                self.assertLess(steps, 1500, f"hybrid seed={sd} 疑似死循环")
            self.assertTrue(env.done)
            self.assertLessEqual(saw_just_pivoted, 1, "单局 just_pivoted 至多触发 1 次")

        # (c) 确定性验证：当步持核交棒 + 恶意 specialist 试图卖核心锚点 -> 立即拦截且锚点存活
        env_d = StrongholdRLEnv(data_dir=self.data_dir, enable_tile_placement=True, stack_boss_reward=True)
        _enter_rest_phase(env_d, seed=999)
        env_d.round_num = 5
        env_d.bench = [UnitInst(spec=env_d.catalog.operators["塔露拉"])]
        pol_d = HybridPivotPolicy(specialist_fn=evil_sell_specialist, pool="coop", sync_env_focus=True)
        act_d, meta_d = pol_d.select_action(env_d)
        self.assertTrue(meta_d["just_pivoted"])
        self.assertEqual(meta_d["locked_faction"], "乌萨斯")
        self.assertEqual(env_d.focus_faction, "乌萨斯")
        self.assertEqual(meta_d["phase"], "specialist")
        self.assertTrue(meta_d["guard_blocked"])
        self.assertEqual(act_d, ACT_END_BALANCED)
        self.assertEqual(pol_d.stats["guard_blocked"], 1)
        self.assertEqual(env_d.bench[0].spec.name, "塔露拉")

        # (d) specialist_fn=None 平滑回退 rule_fallback
        pol_fb = HybridPivotPolicy(specialist_fn=None, pool="coop", sync_env_focus=False)
        env_d.focus_faction = None
        act_fb, meta_fb = pol_fb.select_action(env_d)
        self.assertEqual(meta_fb["phase"], "rule_fallback")
        self.assertTrue(bool(env_d.action_mask()[act_fb]))
        self.assertIsNone(env_d.focus_faction, "sync_env_focus=False 时不应改动 env.focus_faction")

    # -------------------------------------------------------------------------
    # 11. eval_pivot_hybrid 辅助函数冒烟（不污染全局 GameCatalog 缓存）
    # -------------------------------------------------------------------------
    def test_11_eval_helpers_and_solo_isolation(self) -> None:
        w18 = resolve_weight_map(pool="coop", models_dir=_THIS_DIR, pt_map_arg="w18")
        self.assertEqual(len(w18), 10)
        self.assertTrue(str(w18["乌萨斯"]).replace("\\", "/").endswith("runs/v7_2801_sb_ursus/checkpoints/best.pt"))

        w19 = resolve_weight_map(pool="coop", models_dir=_THIS_DIR, pt_map_arg="w19")
        self.assertEqual(len(w19), 10)
        self.assertTrue(str(w19["炎"]).replace("\\", "/").endswith("runs/v7_2801_sb_p2_yan/checkpoints/best.pt"))

        inline = resolve_weight_map(pool="coop", models_dir=_THIS_DIR, pt_map_arg='{"ursus": "foo.pt"}')
        self.assertEqual(list(inline.keys()), ["乌萨斯"])

        env_abyss = build_eval_env(data_dir=self.data_dir, mode="abyss", stack_boss_reward=True, enable_tile_placement=True)
        env_solo = build_eval_env(data_dir=self.data_dir, mode="solo", stack_boss_reward=False, enable_tile_placement=True)
        self.assertEqual(env_abyss.catalog.waves.difficulty_mode, "mode_multi_abyss")
        self.assertEqual(env_solo.catalog.waves.difficulty_mode, "mode_single_20")
        self.assertEqual(GameCatalog.load(self.data_dir).waves.difficulty_mode, "mode_multi_abyss")


if __name__ == "__main__":
    unittest.main()
