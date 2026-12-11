"""卫戍协议 V5 顶配版（Entity Transformer / 15大被动策略自主选 / 联机终极模拟 / 飞行对空 / 4种官方特殊地形 / 26官方盟约）单元测试。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from combat_sim import (
    CombatUnitSpec,
    EnemySpawn,
    EnemyTemplate,
    PlacedUnit,
    TacticalPlacer,
    can_place_unit_on_tile,
    compute_attack_cells,
    load_maps,
    simulate_wave_combat,
)
from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_PICK_STRAT_START,
    ACT_REFRESH,
    ACT_UPGRADE,
    NUM_ACTIONS,
    OBS_DIM,
    StrongholdRLEnv,
)


class StrongholdRLV5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = Path(__file__).resolve().parent / "data"

    def test_catalog_v5_strategy_pick_and_obs_shape(self) -> None:
        """校验 15 大官方被动策略、第 0 步选策略掩码锁定与 335 维观测空间。"""
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=42)
        self.assertEqual(env.catalog.waves.difficulty_mode, "mode_multi_abyss")
        self.assertEqual(len(env.catalog.strategies), 15)
        # 2.8.01 (V3_1_1) 官方 config.json：mode_multi_abyss R15 常规敌血量倍率为 11.192754
        self.assertAlmostEqual(env.catalog.waves.round_buffs[14][1], 11.192754, places=4)
        obs, info = env.reset(seed=42)
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertTrue(np.isfinite(obs).all())
        mask = info["action_mask"]
        self.assertEqual(mask.shape, (NUM_ACTIONS,))
        # 第 0 步只能选策略 (25..27)，不能买卡/升本/开打！
        self.assertTrue(env.in_strategy_pick)
        self.assertTrue(mask[ACT_PICK_STRAT_START] and mask[ACT_PICK_STRAT_START + 1] and mask[ACT_PICK_STRAT_START + 2])
        self.assertFalse(mask[ACT_END_BALANCED] or mask[ACT_UPGRADE] or mask[ACT_REFRESH])

        # 选完策略后立刻进入 R1 休整期，策略选择动作严格屏蔽
        obs2, _, _, _, info2 = env.step(ACT_PICK_STRAT_START)
        self.assertFalse(env.in_strategy_pick)
        self.assertEqual(obs2.shape, (OBS_DIM,))
        m2 = info2["action_mask"]
        self.assertFalse(m2[ACT_PICK_STRAT_START])
        self.assertTrue(m2[ACT_END_BALANCED] and m2[ACT_END_FRONTPUSH] and m2[ACT_END_TURTLE])

    def test_v5_passive_strategies_mechanics(self) -> None:
        """校验优等生(Pith)、外勤医疗(Touch)、以己之长(陈)、得闲饮茶(老鲤)等开局策略真实生效。"""
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=17)
        env.reset(seed=17)
        env.strategy_candidates = ["band_pith", "band_amedic", "band_weakness"]
        env.step(ACT_PICK_STRAT_START)  # 选 优等生(Pith)
        self.assertEqual(env.strategy_id, "band_pith")
        self.assertEqual(env.max_hp, 24)
        self.assertTrue(any(u.spec.name == "Pith（优等生）" for u in env._all_units()))

        # 外勤医疗（Touch）：免费自带 1 名医疗进入战斗单位列表
        env.reset(seed=18)
        env.strategy_candidates = ["band_amedic", "band_weakness", "band_lmlee"]
        env.step(ACT_PICK_STRAT_START)
        specs = env._build_buffed_combat_units()
        self.assertTrue(any(u.is_healer and u.name == "预备干员-医疗" for u in specs))

        # 以己之长（陈）：全员获得弱点伤害
        env.reset(seed=19)
        env.strategy_candidates = ["band_weakness", "band_amedic", "band_lmlee"]
        env.step(ACT_PICK_STRAT_START)
        env._add_operator(env.catalog.operators["野鬃"])
        specs_w = env._build_buffed_combat_units()
        self.assertTrue(all(u.weakness_damage for u in specs_w))

    def test_placement_rules_high_ground_and_sealed_ground(self) -> None:
        """验证地面干员禁上高台 H、高台干员任意格可放、封锁地面两类皆可且免疫近战。"""
        maps = load_maps(self.data_dir)
        m10 = maps["m10"]
        high_tile = m10.high_tiles[0]
        sealed_tile = m10.ground_safe_tiles[0]
        route_tile = m10.ground_route_tiles[0]

        frail_melee = CombatUnitSpec(
            name="测试地面近战", tier=3, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=50.0, hp=100.0, defense=0.0, res=0.0, interval=1.5, aspd=100.0, block=2,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="1-1", range_offsets=((0, 0), (1, 0)),
            priority_score=10.0, anti_air=False, max_targets=1,
        )
        frail_ranged = CombatUnitSpec(
            name="测试高台狙击", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=50.0, hp=100.0, defense=0.0, res=0.0, interval=1.5, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0), (1, 0), (2, 0)),
            priority_score=10.0, anti_air=True, max_targets=1,
        )
        self.assertFalse(can_place_unit_on_tile(frail_melee, high_tile))
        self.assertTrue(can_place_unit_on_tile(frail_melee, sealed_tile))
        self.assertTrue(can_place_unit_on_tile(frail_melee, route_tile))
        self.assertTrue(can_place_unit_on_tile(frail_ranged, high_tile))
        self.assertTrue(can_place_unit_on_tile(frail_ranged, sealed_tile))
        self.assertTrue(can_place_unit_on_tile(frail_ranged, route_tile))

        melee_placement = TacticalPlacer.place(m10, [frail_melee for _ in range(8)], posture="balanced")
        self.assertEqual(melee_placement.high_ground_used, 0)

        illegal = PlacedUnit(
            unit=frail_melee, col=high_tile.col, row=high_tile.row, facing="right", is_high=True,
            attack_cells=compute_attack_cells(high_tile.col, high_tile.row, frail_melee.range_offsets, "right"),
        )
        melee_boss = EnemyTemplate(
            key="test_melee", name="近战测试怪", hp=50000.0, atk=9999.0, defense=500.0, res=0.0,
            speed=0.6, interval=1.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        spawns = tuple(EnemySpawn(spawn_time=1.0 + i * 2.0, gate="lower", enemy=melee_boss) for i in range(3))
        with self.assertRaises(ValueError):
            simulate_wave_combat(m10, (illegal,), spawns)

    def test_flying_enemies_unblockable_and_require_anti_air(self) -> None:
        maps = load_maps(self.data_dir)
        m10 = maps["m10"]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        ground_only = CombatUnitSpec(
            name="地面近卫", tier=6, elite=True, is_melee=True, is_healer=False, is_arts=False,
            atk=5000.0, hp=5000.0, defense=500.0, res=0.0, interval=0.5, aspd=100.0, block=3,
            skill_factor=1.5, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=50.0, anti_air=False, max_targets=3,
        )
        anti_air_sniper = CombatUnitSpec(
            name="对空狙击", tier=6, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=5000.0, hp=2000.0, defense=200.0, res=0.0, interval=0.5, aspd=100.0, block=1,
            skill_factor=1.5, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=50.0, anti_air=True, max_targets=1,
        )
        drone = EnemyTemplate(
            key="drone", name="测试妖怪无人机", hp=1200.0, atk=0.0, defense=50.0, res=0.0,
            speed=0.5, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False, flying=True,
        )
        spawns = tuple(EnemySpawn(spawn_time=1.0 + i * 2.0, gate="upper", enemy=drone) for i in range(4))
        res_ground = simulate_wave_combat(m10, (PlacedUnit(ground_only, 1, 1, "right", False, compute_attack_cells(1, 1, full_board, "right")),), spawns)
        res_aa = simulate_wave_combat(m10, (PlacedUnit(anti_air_sniper, 0, 0, "right", True, compute_attack_cells(0, 0, full_board, "right")),), spawns)
        self.assertEqual(res_ground.killed, 0)
        self.assertEqual(res_aa.killed, 4)

    def test_official_special_terrains_effects(self) -> None:
        maps = load_maps(self.data_dir)
        self.assertIn("infection", maps["m04"].special_kinds)
        self.assertIn("mire", maps["m06"].special_kinds)
        self.assertIn("hide", maps["m09"].special_kinds)
        self.assertIn("speedup", maps["m12"].special_kinds)

        # 校验萨尔贡动态开技能 +12 攻速叠栈封顶 +300，以及特殊地形攻速严格为加算且官方全局上限为 600（不再被 380 截断或与地形乘算膨胀）
        m12 = maps["m12"]
        sarg_rapid = CombatUnitSpec(
            name="萨尔贡叠速员", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=20.0, hp=3000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test",
            range_offsets=tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4)),
            priority_score=10.0, anti_air=True, max_targets=1,
            is_sargon=True, periodic_skill_iv=0.5, periodic_skill_init_cd=0.0, periodic_skill_mult=0.1,
        )
        m12_tile = m12.high_tiles[0] if m12.high_tiles else (m12.ground_safe_tiles[0] if m12.ground_safe_tiles else m12.ground_route_tiles[0])
        pu_rapid = PlacedUnit(
            unit=sarg_rapid, col=m12_tile.col, row=m12_tile.row, facing="right",
            is_high=m12_tile.is_high, attack_cells=frozenset((c, r) for c in range(-2, 10) for r in range(-2, 6)),
        )
        bag_aspd = EnemyTemplate(
            key="sarg_cap_t", name="叠速木桩", hp=50000.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=0, is_boss=False,
        )
        res_cap = simulate_wave_combat(
            m12, (pu_rapid,), (EnemySpawn(0.0, "upper", bag_aspd),),
            sargon_layers=300, sargon_stage=1, dt=0.5, max_time=16.0,
        )
        self.assertAlmostEqual(res_cap.sargon_peak_aspd, 300.0, places=3)

        # 踩蓝箭头优化模块（+25 攻速加算）：400 -> 425（等效 4.25x），而非旧乘算 400*1.25 = 500
        m12 = maps["m12"]
        sp_tile = next(t for t in m12.tiles.values() if t.special_terrain == "speedup")
        dummy_fast = CombatUnitSpec(
            name="萨尔贡攻速测试", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=100.0, hp=3000.0, defense=100.0, res=0.0, interval=4.25, aspd=400.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test",
            range_offsets=tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4)),
            priority_score=10.0, anti_air=True, max_targets=1,
        )
        pu_sp = PlacedUnit(
            unit=dummy_fast, col=sp_tile.col, row=sp_tile.row, facing="right",
            is_high=sp_tile.is_high,
            attack_cells=frozenset((c, r) for c in range(-2, 10) for r in range(-2, 6)),
            special_terrain="speedup",
        )
        # 攻击间隔 = 4.25 / (425/100) = 1.0s；在 0s, 1s, 2s, 3s, 4s 攻 5 次击杀 450 血怪，在 t=4.5s 结束（若按旧乘算 500 攻速则 0.85s 一刀，t=4.0s 内即击杀）
        e_dummy = EnemyTemplate(
            key="aspd_t", name="攻速测试怪", hp=450.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.05, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_sp = simulate_wave_combat(m12, (pu_sp,), (EnemySpawn(0.0, "upper", e_dummy),), dt=0.5, max_time=10.0)
        self.assertEqual(res_sp.killed, 1)
        self.assertAlmostEqual(res_sp.duration_sec, 4.5, places=2)

    def test_official_covenant_stacking_and_no_exploit(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=99)
        env.reset(seed=99)
        env.strategy_candidates = ["band_sarkazb", "band_cannot", "band_amiya"]
        env.step(ACT_PICK_STRAT_START)
        env.board.clear()
        env.bench.clear()
        diling = env.catalog.operators["地灵"]
        yezong = env.catalog.operators["野鬃"]
        env._add_operator(diling)
        env._add_operator(yezong)
        env.step(ACT_END_BALANCED)
        for cov in ("独行", "绝技", "调和", "协防干员"):
            self.assertEqual(env.layers.get(cov, 0), 0)
        self.assertEqual(env.layers.get("莱塔尼亚", 0), 0)
        self.assertEqual(env.layers.get("卡西米尔", 0), 0)

    def test_equipment_merge_to_elite_and_equip_actions(self) -> None:
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=11)
        env.reset(seed=11)
        env.step(ACT_PICK_STRAT_START)
        melee_op = next(op for op in env.allowed_ops_by_tier[2] if op.is_melee)
        ranged_op = next(op for op in env.allowed_ops_by_tier[2] if not op.is_melee)
        env._add_operator(melee_op)
        env._add_operator(ranged_op)
        eq = env.catalog.equipments["维式重锤"]
        env._acquire_equipment(eq)
        merged2, _ = env._acquire_equipment(eq)
        self.assertTrue(merged2)
        self.assertTrue(env.equip_bag[0].elite)
        env.step(ACT_EQUIP_DPS)
        self.assertEqual(sum(len(u.equips) for u in env.board), 1)

    def test_torch_entity_transformer_masking_and_onnx_if_available(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("本机未安装 torch（将在 5090 训练机上运行 Entity Transformer 与 ONNX 测试）")
        import torch
        from model import StrongholdActorCritic

        model = StrongholdActorCritic()
        self.assertGreater(model.param_count(), 8_000_000)
        obs = torch.randn(4, OBS_DIM)
        mask = torch.zeros(4, NUM_ACTIONS, dtype=torch.bool)
        mask[:, [25, 26, 27]] = True
        act, logp, val = model.act(obs, mask)
        self.assertEqual(act.shape, (4,))
        for a in act.tolist():
            self.assertIn(a, (25, 26, 27))
        lp2, ent, v2 = model.evaluate_actions(obs, mask, act)
        (-(lp2.mean()) + v2.pow(2).mean() - 0.01 * ent.mean()).backward()

    def test_v5_2_true_economy_and_operator_traits(self) -> None:
        """校验 V5.2 实机定价、星极2合1、乌有/奥斯塔获得时经济、波登可售出收益与防刷分穿装奖励。"""
        from env import ACT_BUY_START, ACT_SELL_START, OP_PRICE_BY_TIER, ShopCard, UnitInst

        self.assertEqual(OP_PRICE_BY_TIER, {1: 2, 2: 3, 3: 3, 4: 3, 5: 4, 6: 4})
        env = StrongholdRLEnv(seed=321)
        env.reset(seed=321)
        env.step(ACT_PICK_STRAT_START)
        # 1) 1本默认仅开放4个商店格，刷新1金
        self.assertEqual(env.refresh_cost, 1)
        self.assertEqual(sum(1 for c in env.shop if not c.bought and c.name), 4)
        # 2) 星极 2 合 1 合成精锐
        if "星极" in env.catalog.operators:
            xj = env.catalog.operators["星极"]
            m1, _ = env._add_operator(xj, allow_promo=False)
            m2, _ = env._add_operator(xj, allow_promo=False)
            self.assertFalse(m1)
            self.assertTrue(m2)
        # 3) 乌有获得时给盟约之币（+1金），奥斯塔获得时给1次免费刷新
        if "乌有" in env.catalog.operators:
            m_before = env.money
            env._add_operator(env.catalog.operators["乌有"], allow_promo=False)
            self.assertEqual(env.money, m_before + 1)
        if "奥斯塔" in env.catalog.operators:
            fr_before = env.free_refreshes
            env._add_operator(env.catalog.operators["奥斯塔"], allow_promo=False)
            self.assertEqual(env.free_refreshes, fr_before + 1)
        # 4) 波登可售出时挂账下回合+1金且普通干员卖价固定为1
        if "波登可" in env.catalog.operators:
            env.bench.append(UnitInst(spec=env.catalog.operators["波登可"], elite=False))
            sell_idx = len(env.bench) - 1
            m_b = env.money
            env.step(ACT_SELL_START + sell_idx)
            self.assertEqual(env.money, m_b + 1)
            self.assertEqual(env._pending_sell_gold, 1)
        # 5) 严格防刷分：买1阶普通装备即时奖励为0，穿装奖励仅0.01
        eq = env.catalog.equipments["维式重锤"]
        env.equip_bag.clear()
        env.money = 10
        env.shop[0] = ShopCard(slot=0, kind="equipment", name=eq.name, tier=1, price=1, eq_spec=eq)
        _, r_buy, _, _, _ = env.step(ACT_BUY_START)
        self.assertAlmostEqual(r_buy, 0.0, places=4)
        _, r_eq, _, _, _ = env.step(ACT_EQUIP_DPS)
        self.assertAlmostEqual(r_eq, 0.01, places=4)


    def test_v6_full_entity_semantics_and_999_layers(self) -> None:
        """校验 V6 879 维全实体语义：核心+次要盟约、职业/经济/倒转标记、折后价、星极2合1灯与999叠层上限。"""
        from env import BENCH_FEAT_DIM, LAYER_NORM_CAP, SHOP_FEAT_DIM, ShopCard, UnitInst

        self.assertEqual(OBS_DIM, 879)
        self.assertEqual(SHOP_FEAT_DIM, 48)
        self.assertEqual(BENCH_FEAT_DIM, 40)
        self.assertEqual(LAYER_NORM_CAP, 999.0)

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=666)
        env.reset(seed=666)
        env.strategy_candidates = ["band_kjerag", "band_amiya", "band_ioleta"]
        env.step(ACT_PICK_STRAT_START)  # 选休露丝（每回合首个谢拉格 1 金）
        env.money = 1

        # 1) 商店放一张谢拉格干员（原价 3 金，休露丝打折后实测 1 金，应点亮买得起灯！）
        kjerag_op = next(op for op in env.catalog.operators.values() if "谢拉格" in op.core_covenants and op.tier >= 2)
        env.shop[0] = ShopCard(slot=0, kind="operator", name=kjerag_op.name, tier=kjerag_op.tier, price=3, op_spec=kjerag_op)
        # 2) 商店放一张带次要盟约「精准」的对空干员灰喉，验证次要盟约 Multi-Hot 与 anti_air 灯全亮！
        grey = env.catalog.operators["灰喉"]
        env.shop[1] = ShopCard(slot=1, kind="operator", name=grey.name, tier=grey.tier, price=2, op_spec=grey)
        # 3) 手里放 1 张星极、商店放 1 张星极，验证星极 2 合 1 灯亮起！
        xj = env.catalog.operators["星极"]
        env.bench = [UnitInst(spec=xj, elite=False)]
        env.shop[2] = ShopCard(slot=2, kind="operator", name=xj.name, tier=xj.tier, price=3, op_spec=xj)
        # 4) 整备区放波登可，验证售出倒转灯 (offset 12) 亮起！
        if "波登可" in env.catalog.operators:
            env.bench.append(UnitInst(spec=env.catalog.operators["波登可"], elite=False))
        # 5) 设置 350 层精准叠层，验证不再在 80 层饱和，精准等于 350 / 999！
        env.layers["精准"] = 350

        obs = env.get_obs()
        self.assertEqual(obs.shape, (879,))
        # 校验精准叠层 = 350 / 999
        jz_idx = env.catalog.cov_index["精准"]
        self.assertAlmostEqual(float(obs[52 + jz_idx]), 350.0 / 999.0, places=5)
        # 校验商店 slot 0（谢拉格折后 1 金）
        s0 = 90
        self.assertAlmostEqual(float(obs[s0 + 4]), 1.0 / 6.0, places=5)
        self.assertEqual(float(obs[s0 + 13]), 1.0)
        # 校验商店 slot 1（灰喉：对空=1、精准次要盟约 Multi-Hot=1）
        s1 = 90 + SHOP_FEAT_DIM
        self.assertEqual(float(obs[s1 + 16]), 1.0)
        self.assertEqual(float(obs[s1 + 22 + jz_idx]), 1.0)
        # 校验商店 slot 2（星极：已有 1 张即点亮 2 合 1 合成灯！）
        s2 = 90 + 2 * SHOP_FEAT_DIM
        self.assertEqual(float(obs[s2 + 7]), 1.0)
        # 校验整备区波登可售出延迟下回合金币标记 (V6.1 offset 11 = 0.5)
        if len(env.bench) >= 2:
            b1 = 90 + 6 * SHOP_FEAT_DIM + BENCH_FEAT_DIM
            self.assertAlmostEqual(float(obs[b1 + 11]), 0.5, places=5)

    def test_v6_1_dynamic_economy_ledger(self) -> None:
        """校验 V6.1 动态经济账本：联动实时投资人倍率精准区分印钞/保本/延迟存钱/亏钱买装。"""
        from env import SHOP_FEAT_DIM, ShopCard, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=777)
        env.reset(seed=777)
        env.strategy_candidates = ["band_ioleta", "band_amiya", "band_pith"]
        env.step(ACT_PICK_STRAT_START)
        env.board.clear()
        env.bench.clear()
        env.layers.clear()

        wy = env.catalog.operators["诗怀雅"]
        zl = env.catalog.operators["真理"]
        cen = env.catalog.operators["车尔尼"]
        ast = env.catalog.operators["奥斯塔"]
        bdk = env.catalog.operators["波登可"]
        env.shop[0] = ShopCard(slot=0, kind="operator", name=wy.name, tier=wy.tier, price=3, op_spec=wy)
        env.shop[1] = ShopCard(slot=1, kind="operator", name=zl.name, tier=zl.tier, price=1, op_spec=zl)
        env.shop[2] = ShopCard(slot=2, kind="operator", name=cen.name, tier=cen.tier, price=3, op_spec=cen)
        env.shop[3] = ShopCard(slot=3, kind="operator", name=ast.name, tier=ast.tier, price=3, op_spec=ast)
        env.shop[4] = ShopCard(slot=4, kind="operator", name=bdk.name, tier=bdk.tier, price=2, op_spec=bdk)

        # 1) 未激活投资人 (inv_mult = 1)
        obs1 = env.get_obs()
        s0, s1, s2, s3, s4 = [90 + i * SHOP_FEAT_DIM for i in range(5)]
        # 诗怀雅 3买 - 1币 - 1卖 = -1 金 -> -0.25，非币装备=0
        self.assertAlmostEqual(float(obs1[s0 + 10]), -0.25, places=5)
        self.assertAlmostEqual(float(obs1[s0 + 21]), 0.0, places=5)
        # 真理 1买 - 1卖 = 0 金 -> 0.0
        self.assertAlmostEqual(float(obs1[s1 + 10]), 0.0, places=5)
        # 车尔尼 3买 - 1卖 = -2 金 -> -0.50，赠装备 = 1/3
        self.assertAlmostEqual(float(obs1[s2 + 10]), -0.50, places=5)
        self.assertAlmostEqual(float(obs1[s2 + 21]), 1.0 / 3.0, places=5)
        # 2.8.01 奥斯塔初始 1x 免费刷新 = 1/6（忍冬已改为获得时直叠盟约层数）
        self.assertAlmostEqual(float(obs1[s3 + 19]), 1.0 / 6.0, places=5)
        # 波登可 当回合净现金 = -0.25，延迟下回合现金 = 1/2 = 0.50
        self.assertAlmostEqual(float(obs1[s4 + 10]), -0.25, places=5)
        self.assertAlmostEqual(float(obs1[s4 + 20]), 0.50, places=5)

        # 2) 激活 2x 投资人（整备区也生效）：凑足投资人阈值人数
        inv_ops = [op for op in env.catalog.operators.values() if "投资人" in op.all_covenants]
        inv_th = env.catalog.cov_threshold.get("投资人", 2)
        env.bench = [UnitInst(spec=op, elite=False) for op in inv_ops[:inv_th]]
        obs2 = env.get_obs()
        # 2x 投资人：诗怀雅变成 0 成本白嫖，车尔尼赠 2 件装（必合精锐装），奥斯塔给 2 次刷新！
        self.assertAlmostEqual(float(obs2[s0 + 10]), 0.0, places=5)
        self.assertAlmostEqual(float(obs2[s2 + 21]), 2.0 / 3.0, places=5)
        self.assertAlmostEqual(float(obs2[s3 + 19]), 2.0 / 6.0, places=5)

        # 3) 投资人 100 层（3x 触发）：诗怀雅变成 +1 金印钞机 (+0.25)！
        env.layers["投资人"] = 100
        obs3 = env.get_obs()
        self.assertAlmostEqual(float(obs3[s0 + 10]), 0.25, places=5)
        self.assertAlmostEqual(float(obs3[s3 + 19]), 3.0 / 6.0, places=5)

        # 4) 合成精锐吞掉第 3 张普通、仅触发精锐 <获得时>（2 份：1+1+2 = 4 份，联动动态经济账本！）
        env.board.clear()
        env.bench.clear()
        env.layers.clear()
        env.equip_bag.clear()
        env.money = 10
        env._add_operator(wy, allow_promo=False)  # 第 1 张普通乌有：+1 币
        self.assertEqual(env.money, 11)
        env._add_operator(wy, allow_promo=False)  # 第 2 张普通乌有：+1 币
        self.assertEqual(env.money, 12)
        # 此时手里已有 2 张乌有，商店第 3 张乌有观测账本：精锐 2 币 + 卖 1 金 - 买 3 金 = 0.0（无损保本）！
        obs_m = env.get_obs()
        self.assertAlmostEqual(float(obs_m[s0 + 10]), 0.0, places=5)
        merged_wy, _ = env._add_operator(wy, allow_promo=False)  # 第 3 张合精锐乌有：吞普通，触发精锐 +2 币！
        self.assertTrue(merged_wy)
        self.assertEqual(env.money, 14)

        # 5) 合成精锐车尔尼：第 3 张触发精锐赠 2 件莱塔尼亚小鼓并直接自动合出精锐装备！
        env.equip_bag.clear()
        env._add_operator(cen, allow_promo=False)  # 1 件普通小鼓
        env._add_operator(cen, allow_promo=False)  # 自动合 1 件精锐小鼓
        env.equip_bag.clear()
        merged_cen, _ = env._add_operator(cen, allow_promo=False)  # 第 3 张合精锐：一次送 2 件自动合 1 件精锐小鼓！
        self.assertTrue(merged_cen)
        self.assertEqual(len(env.equip_bag), 1)
        self.assertTrue(env.equip_bag[0].elite)

    def test_v6_2_full_mechanics_and_999_combat(self) -> None:
        """校验 V6.2 全部 6 处 P0/P1 修复：温蒂/海沫、远见减费、奇迹保底、谢拉格送冰、铃兰/空弦/逻各斯、999层战斗无封顶与零banned_add。"""
        from env import SHOP_FEAT_DIM, ShopCard, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=888)
        env.reset(seed=888)
        env.strategy_candidates = ["band_ioleta", "band_amiya", "band_pith"]
        env.step(ACT_PICK_STRAT_START)

        # 1) 官方 V3_1_1 联机终极模拟副盟约 5-Ban（从 11 个 weight>0 的附加盟约中抽取 5 个）
        self.assertEqual(len(env.banned_add), 5)

        # 2) 温蒂账本：单买 3 卖 3 = 0.0，合精锐买 3 卖 6 = +0.75；海沫初始卖价为 1
        wd = env.catalog.operators["温蒂"]
        hm = env.catalog.operators["海沫"]
        self.assertEqual(UnitInst(spec=hm, elite=False).sell_value(), 1)
        env.board.clear()
        env.bench.clear()
        env.shop[0] = ShopCard(slot=0, kind="operator", name=wd.name, tier=wd.tier, price=3, op_spec=wd)
        obs_wd1 = env.get_obs()
        self.assertAlmostEqual(float(obs_wd1[90 + 10]), 0.0, places=5)
        env.bench = [UnitInst(spec=wd, elite=False), UnitInst(spec=wd, elite=False)]
        obs_wd3 = env.get_obs()
        self.assertAlmostEqual(float(obs_wd3[90 + 10]), 0.75, places=5)

        # 3) 逻各斯精确拆分多盟约叠层：普通 奥术+10 / 远见+5（不再把远见错加成 10！）
        logos = env.catalog.operators["逻各斯"]
        n_map = {tgts: amt for trig, tgts, amt, _ in logos.n_stack_rules if trig == "acquire"}
        self.assertEqual(n_map.get(("奥术",)), 10)
        self.assertEqual(n_map.get(("远见",)), 5)
        # 空弦 <进入休整期时> 叠层规则正确解析
        kx = env.catalog.operators["空弦"]
        self.assertTrue(any(trig == "enter_rest" and amt == 3 for trig, _, amt, _ in kx.n_stack_rules))

        # 4) 远见 80/150 层永久降价 + 奇迹 100 层保底本级 + 谢拉格 100 层送不融冰
        yj_ops = [op for op in env.catalog.operators.values() if "远见" in op.all_covenants]
        yj_th = env.catalog.cov_threshold.get("远见", 2)
        env.bench = [UnitInst(spec=op, elite=False) for op in yj_ops[:yj_th]]
        env.layers["远见"] = 150
        env._update_layer_milestones()
        self.assertEqual(env._foresight_discount, 2)
        yj_card = ShopCard(slot=0, kind="operator", name=yj_ops[0].name, tier=yj_ops[0].tier, price=3, op_spec=yj_ops[0])
        self.assertEqual(env._effective_card_price(yj_card), 1)

        env._miracle_100_unlocked = True
        env.level = 6
        env._roll_shop(allow_equip=True)
        self.assertTrue(any((not c.bought) and c.kind == "operator" and c.tier == 6 for c in env.shop))

        kj_ops = [op for op in env.catalog.operators.values() if "谢拉格" in op.core_covenants]
        env.board = [UnitInst(spec=op, elite=False) for op in kj_ops[:3]]
        env.equip_bag.clear()
        env.layers["谢拉格"] = 100
        env._update_layer_milestones()
        self.assertTrue(any(e.spec.name == "谢拉格不融冰" for e in env.equip_bag))

        # 5) 战斗面板彻底解除 220 层假上限：500 层炎的实战攻击力必须显著高于 220 层！
        yan_ops = [op for op in env.catalog.operators.values() if "炎" in op.core_covenants]
        env.board = [UnitInst(spec=op, elite=False) for op in yan_ops[:3]]
        env.layers["炎"] = 220
        atk_220 = env._build_buffed_combat_units()[0].atk
        env.layers["炎"] = 500
        atk_500 = env._build_buffed_combat_units()[0].atk
        self.assertGreater(atk_500, atk_220 * 1.6)

        # 6) 官方 V3_1_1 5 阶特邀池（diyCharLimitForLevels={"5": 2, "6": 2} -> T5 严格带入 2 名 diy 自选特邀干员）+ 杜绝 944 万血史尔特尔/Mon3tr 与 3 倍天赋溢出！
        diy_in_t5 = [op for op in env.allowed_ops_by_tier[5] if op.is_diy]
        self.assertEqual(len(diy_in_t5), 2)
        self.assertLessEqual(len(env.allowed_ops_by_tier[5]), 24)
        self.assertLess(max(op.n_hp for op in env.catalog.operators.values()), 20000.0)
        self.assertLess(max(op.e_hp for op in env.catalog.operators.values()), 35000.0)
        self.assertLess(max(op.n_atk for op in env.catalog.operators.values()), 3000.0)

        # 7) V6.4 补全魔王全核 +10/+20 叠层、伺夜战斗叠层与免费刷新不占付费上限！
        mw = env.catalog.operators["魔王"]
        sy = env.catalog.operators["伺夜"]
        self.assertTrue(any(r[0] == "rest" and r[1] == ("__CORES__",) and r[2] == 10 for r in mw.n_stack_rules))
        self.assertTrue(any(r[0] == "combat" and "叙拉古" in r[1] and "精准" in r[1] for r in sy.n_stack_rules))
        env.board = [UnitInst(spec=op, elite=False) for op in yan_ops[:3]] + [UnitInst(spec=mw, elite=True)]
        env.layers["炎"] = 0
        g_mw = env._apply_stack_rules("rest", env.board, {"炎"})
        self.assertGreaterEqual(g_mw, 20)
        self.assertGreaterEqual(env.layers["炎"], 20)
        env.paid_refreshes_this_round = 12
        env.refreshes_this_round = 12
        env.free_refreshes = 2
        env.steps_this_round = 15
        self.assertTrue(bool(env.action_mask()[ACT_REFRESH]))

    def test_v6_5_ursus_specialist_rewards_and_no_zhuli_exploit(self) -> None:
        """校验 V6.5：乌萨斯锁定不被Ban、策略池锁定、助力奖励归零、健康阶梯升本、折桠/乌啾转永久层与防刷分。"""
        from env import HEALTHY_UPGRADE_REWARDS, UnitInst

        ursus_strats = (
            "band_pith",
            "band_bonus",
            "band_weakness",
            "band_amedic",
            "band_amiya",
            "band_ioleta",
            "band_cannot",
        )
        env = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=2026,
            focus_faction="乌萨斯",
            allowed_strategies=ursus_strats,
        )
        # 1) 连续 40 局乌萨斯永不被 Ban、始终严格 Ban 5 个核心阵营、策略候选全在锁定池内，且阿戈尔仍可自然出现打工
        aegir_appeared = False
        for s in range(40):
            env.reset(seed=5000 + s)
            self.assertNotIn("乌萨斯", env.banned_core)
            self.assertEqual(len(env.banned_core), 5)
            self.assertTrue(all(sid in ursus_strats for sid in env.strategy_candidates))
            if "阿戈尔" not in env.banned_core:
                aegir_appeared = True
        self.assertTrue(aegir_appeared)

        # 2) 助力叠层与激活奖励彻底归零，核心阵营与乌萨斯专精高权重，且重复激活不刷分
        env.reset(seed=6001)
        env.step(ACT_PICK_STRAT_START)
        before_l = dict(env.layers)
        env.layers["助力"] = before_l.get("助力", 0) + 50
        self.assertAlmostEqual(env._score_layer_deltas(before_l), 0.0, places=6)
        env.layers["乌萨斯"] = before_l.get("乌萨斯", 0) + 10
        self.assertAlmostEqual(env._score_layer_deltas(before_l), 16.0, places=6)
        self.assertAlmostEqual(env._covenant_breakthrough_reward([("助力", 2)]), 0.0, places=6)
        r_u1 = env._covenant_breakthrough_reward([("乌萨斯", 1)])
        r_u1_dup = env._covenant_breakthrough_reward([("乌萨斯", 1)])
        r_u2 = env._covenant_breakthrough_reward([("乌萨斯", 2)])
        self.assertAlmostEqual(r_u1, 0.55, places=6)
        self.assertAlmostEqual(r_u1_dup, 0.0, places=6)
        self.assertAlmostEqual(r_u2, 1.25, places=6)

        # 3) 健康条件门控阶梯升本：空城裸升仅 0.10，站稳阵容升 2/3 本分别得 0.40/0.55
        env.board.clear()
        env.bench.clear()
        env.level = 1
        env.money = 20
        env.upgrade_cost = 5
        _, r_empty_up, _, _, _ = env.step(ACT_UPGRADE)
        self.assertAlmostEqual(r_empty_up, 0.10, places=5)
        ursus_ops = [op for op in env.catalog.operators.values() if "乌萨斯" in op.core_covenants and not op.is_diy]
        env.board = [UnitInst(spec=op, elite=False) for op in ursus_ops[:3]]
        env.hp = env.max_hp
        env.money = 20
        env.upgrade_cost = 7
        _, r_healthy_up, _, _, _ = env.step(ACT_UPGRADE)
        self.assertAlmostEqual(r_healthy_up, HEALTHY_UPGRADE_REWARDS[3], places=5)

        # 4) 严格按官方规则校验乌萨斯叠层：
        #    4a) 烈夏/塔露拉仅产生临时层数，n_stack_rules/e_stack_rules 必须为空（绝不白嫖永久层！）
        self.assertEqual(env.catalog.operators["烈夏"].n_stack_rules, ())
        self.assertEqual(env.catalog.operators["烈夏"].e_stack_rules, ())
        self.assertEqual(env.catalog.operators["塔露拉"].n_stack_rules, ())
        self.assertEqual(env.catalog.operators["塔露拉"].e_stack_rules, ())
        self.assertEqual(env.catalog.operators["赫拉格"].n_stack_rules, ())
        #    4b) 仅有烈夏+真理+奥尔佳（无折桠/乌啾转化）时，永久乌萨斯层必须为 0（彻底杜绝烈夏白嫖永久层！）
        env.board = [
            UnitInst(spec=env.catalog.operators["烈夏"], elite=True),
            UnitInst(spec=env.catalog.operators["真理"], elite=False),
            UnitInst(spec=env.catalog.operators["奥尔佳"], elite=False),
        ]
        env.layers["乌萨斯"] = 0
        env.step(ACT_END_BALANCED)
        self.assertEqual(env.layers.get("乌萨斯", 0), 0)
        #    4c) 折桠 + 乌啾把乌萨斯战斗临时层数真实转化为永久【乌萨斯】层数（折桠2 + 乌啾3 = 5）
        env.board = [
            UnitInst(spec=env.catalog.operators["折桠"], elite=False),
            UnitInst(spec=env.catalog.operators["乌啾"], elite=False),
            UnitInst(spec=env.catalog.operators["真理"], elite=False),
        ]
        env.layers["乌萨斯"] = 0
        env.step(ACT_END_BALANCED)
        self.assertEqual(env.layers.get("乌萨斯", 0), 5)
        #    4d) 赫拉格与【突袭】盟约联动：未开突袭且无阵亡单次部署 +4；激活【突袭】自动再部署叠加更多层！
        env.board = [
            UnitInst(spec=env.catalog.operators["赫拉格"], elite=False),
            UnitInst(spec=env.catalog.operators["烈夏"], elite=False),
            UnitInst(spec=env.catalog.operators["真理"], elite=False),
        ]
        env.layers["乌萨斯"] = 0
        env.layers["突袭"] = 0
        env.round_num = 1
        env.current_spawns, env.current_preview = env.catalog.waves.sample_wave(1, env.rng)
        env.step(ACT_END_BALANCED)
        self.assertIn(env.layers.get("乌萨斯", 0), (4, 8))  # 4（未阵亡单次部署）或 8（阵亡补再部署）
        #    4e) 精锐维伊攻速吃层翻倍（每1层+1 vs 普通每2层+1）
        env.board = [
            UnitInst(spec=env.catalog.operators["维伊"], elite=False),
            UnitInst(spec=env.catalog.operators["烈夏"], elite=False),
            UnitInst(spec=env.catalog.operators["真理"], elite=False),
        ]
        env.layers["乌萨斯"] = 100
        aspd_norm = env._build_buffed_combat_units()[0].aspd
        env.board[0].elite = True
        aspd_elite = env._build_buffed_combat_units()[0].aspd
        self.assertGreater(aspd_elite - aspd_norm, 40.0)
        #    4f) 官方特殊装备特性：多功能补剂(+12/+24战斗临时层)、卫戍推荐信(休整结束永久+1/+2)、乌萨斯呼吸器+突袭叠加阻挡、精打细算玩偶(每回合+1金)
        from env import EquipInst

        if "多功能补剂" in env.catalog.equipments:
            atk_no_supp = env._build_buffed_combat_units()[0].atk
            env.board[0].equips = [EquipInst(spec=env.catalog.equipments["多功能补剂"], elite=True)]
            atk_with_supp = env._build_buffed_combat_units()[0].atk
            self.assertGreater(atk_with_supp, atk_no_supp)
            env.board[0].equips = []
        if "卫戍推荐信" in env.catalog.equipments:
            env.board = [
                UnitInst(spec=env.catalog.operators["烈夏"], elite=False, equips=[EquipInst(spec=env.catalog.equipments["卫戍推荐信"], elite=True)]),
                UnitInst(spec=env.catalog.operators["真理"], elite=False),
                UnitInst(spec=env.catalog.operators["奥尔佳"], elite=False),
            ]
            env.layers["乌萨斯"] = 0
            env.step(ACT_END_BALANCED)
            self.assertEqual(env.layers.get("乌萨斯", 0), 2)
        if "乌萨斯呼吸器" in env.catalog.equipments:
            raid_ops = [op for op in env.catalog.operators.values() if "突袭" in op.all_covenants and op.name != "赫拉格"]
            if raid_ops:
                env.board = [
                    UnitInst(spec=env.catalog.operators["赫拉格"], elite=True, equips=[EquipInst(spec=env.catalog.equipments["乌萨斯呼吸器"], elite=True)]),
                    UnitInst(spec=raid_ops[0], elite=False),
                ]
                blk_with_raid = env._build_buffed_combat_units()[0].block
                env.board = [env.board[0]]
                blk_no_raid = env._build_buffed_combat_units()[0].block
                self.assertGreater(blk_with_raid, blk_no_raid)
        if "精打细算玩偶" in env.catalog.equipments:
            before_doll = env._doll_per_round_gold
            env._acquire_equipment(env.catalog.equipments["精打细算玩偶"])
            self.assertEqual(env._doll_per_round_gold, before_doll + 1)
        #    4g) _auto_select_roster 必须把凑齐 6 乌萨斯的 6 名不同名乌萨斯全摆上场，绝不能把第 4/5 名乌萨斯踢到整备区！
        env.round_num = 10  # 未吃人事部文档前全回合部署上限恒为 8
        self.assertEqual(env.deploy_cap, 8)
        six_ursus_names = ["折桠", "烈夏", "真理", "乌啾", "维伊", "冻河"]
        non_ursus_t6 = [op for op in env.catalog.operators.values() if "乌萨斯" not in op.core_covenants and op.tier >= 5][:5]
        env.board = [UnitInst(spec=op, elite=True) for op in non_ursus_t6]
        env.bench = [UnitInst(spec=env.catalog.operators[n], elite=False) for n in six_ursus_names]
        env._auto_select_roster()
        board_ursus_names = {u.spec.name for u in env.board if "乌萨斯" in u.spec.core_covenants}
        self.assertEqual(len(board_ursus_names), 6)

        #    4h) 校验单干员最多穿 2 件装备 & 「人事部文档」触发后最大可部署人数由 8 变为 9！
        from env import ACT_EQUIP_DPS, MAX_EQUIPS_PER_UNIT

        self.assertEqual(MAX_EQUIPS_PER_UNIT, 2)
        env.board = [UnitInst(spec=env.catalog.operators["烈夏"], elite=False)]
        env.bench = []
        eq_any = next(e for e in env.catalog.equipments.values() if (not e.is_coin) and (not e.is_id_card) and e.name not in ("人事部文档", "精打细算玩偶", "见钱眼开玩偶", "驮兽储蓄罐", "简易通讯机", "寻呼模块", "人事部记录"))
        env.equip_bag = [EquipInst(spec=eq_any, elite=False), EquipInst(spec=eq_any, elite=True), EquipInst(spec=eq_any, elite=True)]
        self.assertTrue(env._equip_from_bag(to_tank=False))
        self.assertTrue(env._equip_from_bag(to_tank=False))
        self.assertEqual(len(env.board[0].equips), 2)
        # 已穿满 2 件时，第 3 件必须无法继续穿戴且动作掩码封锁穿装
        self.assertFalse(env._equip_from_bag(to_tank=False))
        self.assertFalse(bool(env.action_mask()[ACT_EQUIP_DPS]))
        if "人事部文档" in env.catalog.equipments:
            self.assertEqual(env.deploy_cap, 8)
            env._acquire_equipment(env.catalog.equipments["人事部文档"])
            self.assertEqual(env.deploy_cap, 9)

        # 5) 校验定制胡局 6 乌萨斯教材生成器（零刷新直奔 6 本、高通关率与高 6 乌萨斯达成率）
        from dream_bc import collect_dream_bc_dataset

        obs_d, mask_d, act_d, ret_d, dstats = collect_dream_bc_dataset(
            data_dir=self.data_dir,
            faction="乌萨斯",
            episodes=5,
            seed_start=71000,
        )
        self.assertEqual(obs_d.shape[1], OBS_DIM)
        self.assertEqual(mask_d.shape[1], NUM_ACTIONS)
        self.assertEqual(len(act_d), len(ret_d))
        self.assertGreater(dstats["samples"], 0)
        # 接入官方 V3_1_1 独立 Boss 血池（R15 8.07M–14.08M）与真实击杀通关判定后，零刷新胡局仍应稳定达成 6 乌萨斯/满本/高叠层
        self.assertGreaterEqual(dstats["stage2_rate"], 0.8)
        self.assertGreaterEqual(dstats["avg_level"], 5.0)
        self.assertGreaterEqual(dstats["avg_focus_layers"], 200.0)

    def test_ranged_death_penalty_and_placement_protection(self) -> None:
        """校验远程/高台干员阵亡统计、奖励惩罚以及 TacticalPlacer 远程后排保护。"""
        from combat_sim import CombatUnitSpec, EnemySpawn, EnemyTemplate, PlacedUnit, TacticalPlacer, simulate_wave_combat
        from env import ACT_END_BALANCED, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=6060)
        env.reset(seed=6060)
        env.step(ACT_PICK_STRAT_START)
        # 选用包含高台格的官方地图（兼容全地图池）
        m = next(mp for mp in env.catalog.maps.values() if any(t.is_high for t in mp.tiles.values()))
        env.map_data = m

        # 1) 敌方远程狙击击杀高台脆皮远程干员时，ranged_deaths 必须 > 0；仅近战地面阵亡时 ranged_deaths == 0
        high_tiles = [t for t in m.tiles.values() if t.is_high]
        self.assertTrue(high_tiles)
        ht = high_tiles[0]
        fragile_ranged = CombatUnitSpec(
            name="脆皮远程", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=10.0, hp=120.0, defense=0.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test",
            range_offsets=((0, 0), (1, 0), (2, 0)), priority_score=10.0,
        )
        ranged_sniper = EnemyTemplate(
            key="test_sniper", name="测试狙击手", hp=2000.0, atk=500.0, defense=0.0, res=0.0,
            speed=0.6, interval=0.8, attack_range=8.0, arts=False, life_points=1, is_boss=False,
        )
        pu_ranged = PlacedUnit(
            unit=fragile_ranged, col=ht.col, row=ht.row, facing="right",
            is_high=True, attack_cells=frozenset({(ht.col, ht.row)}),
        )
        res_r = simulate_wave_combat(m, (pu_ranged,), (EnemySpawn(0.0, "upper", ranged_sniper),))
        self.assertGreater(res_r.ranged_deaths, 0)
        self.assertGreaterEqual(res_r.operator_deaths, res_r.ranged_deaths)

        route_tiles = [t for t in m.tiles.values() if (not t.is_high and not t.is_sealed_ground and t.on_route)]
        self.assertTrue(route_tiles)
        rt = route_tiles[0]
        fragile_melee = CombatUnitSpec(
            name="脆皮近战", tier=1, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=10.0, hp=120.0, defense=0.0, res=0.0, interval=1.0, aspd=100.0, block=2,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test",
            range_offsets=((0, 0), (1, 0)), priority_score=10.0,
        )
        melee_brute = EnemyTemplate(
            key="test_brute", name="测试近战", hp=2000.0, atk=500.0, defense=0.0, res=0.0,
            speed=1.0, interval=0.6, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        pu_melee = PlacedUnit(
            unit=fragile_melee, col=rt.col, row=rt.row, facing="right",
            is_high=False, attack_cells=frozenset({(rt.col, rt.row)}),
        )
        res_m = simulate_wave_combat(m, (pu_melee,), (EnemySpawn(0.0, "upper", melee_brute), EnemySpawn(0.0, "lower", melee_brute)))
        self.assertGreater(res_m.operator_deaths, 0)
        self.assertEqual(res_m.ranged_deaths, 0)

        # 2) 环境结算在远程阵亡时施加额外惩罚并在 info 中暴露 ranged_deaths
        env.board = [UnitInst(spec=env.catalog.operators["真理"], elite=False)]
        env.current_spawns = (EnemySpawn(0.0, "upper", ranged_sniper),)
        _, rew_ranged_dead, _, _, info_r = env.step(ACT_END_BALANCED)
        self.assertGreater(info_r["ranged_deaths"], 0)
        self.assertEqual(info_r["ranged_deaths"], env.total_ranged_deaths)

        # 3) TacticalPlacer 摆位优先把远程干员放到高台或封锁地面，而非暴露的地面路径格
        blocker_spec = CombatUnitSpec(
            name="重装前排", tier=2, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=400.0, hp=3000.0, defense=600.0, res=10.0, interval=1.2, aspd=100.0, block=3,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test",
            range_offsets=((0, 0), (1, 0)), priority_score=20.0,
        )
        placement = TacticalPlacer.place(m, [blocker_spec, fragile_ranged], posture="blue_turtle")
        ranged_placed = [p for p in placement.placed if not p.unit.is_melee]
        self.assertEqual(len(ranged_placed), 1)
        rp = ranged_placed[0]
        self.assertTrue(rp.is_high or rp.is_sealed_ground or (not m.tiles[(rp.col, rp.row)].on_route))

        # 4) 校验复奏（二重奏 band_bonus）：每回合首次精锐合成固定给 2 次 0 元三选一晋升（且不丢连环晋升）
        from env import ACT_BUY_START, ShopCard

        env.reset(seed=6061)
        env.strategy_candidates = ["band_bonus", "band_pith", "band_amiya"]
        env.step(ACT_PICK_STRAT_START)
        self.assertEqual(env.strategy_id, "band_bonus")
        env.board.clear()
        env.bench.clear()
        op1 = env.catalog.operators["折桠"]
        env.board = [UnitInst(spec=op1, elite=False), UnitInst(spec=op1, elite=False)]
        env.money = 10
        env.shop[0] = ShopCard(slot=0, kind="operator", name=op1.name, tier=op1.tier, price=2, op_spec=op1)
        # 买第 3 张合成精锐：立刻弹出第 1 次晋升，且队列里排着复奏赠送的第 2 次晋升！
        env.step(ACT_BUY_START + 0)
        self.assertTrue(env.in_promo_shop)
        self.assertEqual(len(env._pending_promo_tiers), 1)
        # 选第 1 次晋升卡（slot 3）→ 仍处于晋升态（复奏第 2 次！）
        env.step(ACT_BUY_START + 3)
        self.assertTrue(env.in_promo_shop)
        self.assertEqual(len(env._pending_promo_tiers), 0)
        # 选第 2 次晋升卡（slot 3）→ 2 次全部领完，恢复原商店！
        env.step(ACT_BUY_START + 3)
        self.assertFalse(env.in_promo_shop)

        # 5) 校验大乌萨斯 6 核专精模式（stage2_focus_weight=1.0）：4→5→6 核与 4-6 本健康升本给予明确正向引导
        env_big = StrongholdRLEnv(data_dir=self.data_dir, seed=6062, focus_faction="乌萨斯", stage2_focus_weight=1.0)
        env_big.reset(seed=6062)
        env_big.step(ACT_PICK_STRAT_START)
        u_ops = [op for op in env_big.catalog.operators.values() if "乌萨斯" in op.core_covenants and not op.is_diy]
        env_big.board = [UnitInst(spec=op, elite=False) for op in u_ops[:3]]
        env_big.level = 3
        env_big.hp = env_big.max_hp
        env_big.money = 20
        env_big.upgrade_cost = 6
        from env import ACT_UPGRADE, HEALTHY_UPGRADE_REWARDS
        _, r_big_up4, _, _, _ = env_big.step(ACT_UPGRADE)
        self.assertAlmostEqual(r_big_up4, HEALTHY_UPGRADE_REWARDS[4] + 0.30, places=5)

        # 6) 校验「一瘤到底」联机队友兜底模式（greedy_stack_mode=True）：队友兜底不扣血、漏怪和远程死亡不扣分，纯按核心叠层给正反馈
        env_greed = StrongholdRLEnv(data_dir=self.data_dir, seed=6063, focus_faction="乌萨斯", greedy_stack_mode=True)
        env_greed.reset(seed=6063)
        env_greed.step(ACT_PICK_STRAT_START)
        env_greed.map_data = m
        env_greed.board = [
            UnitInst(spec=env_greed.catalog.operators["折桠"], elite=False),
            UnitInst(spec=env_greed.catalog.operators["乌啾"], elite=False),
            UnitInst(spec=env_greed.catalog.operators["真理"], elite=False),
        ]
        hp_before_greed = env_greed.hp
        env_greed.money = 0
        env_greed.current_spawns = (EnemySpawn(0.0, "upper", ranged_sniper),)
        _, r_greed, done_g, _, info_g = env_greed.step(ACT_END_BALANCED)
        # 联机队友兜底绝不扣血且不暴毙，同时因折桠+乌啾叠了乌萨斯永久层获得纯正回报！
        self.assertFalse(done_g)
        self.assertEqual(env_greed.hp, hp_before_greed)
        self.assertGreater(r_greed, 0.0)
        self.assertGreater(info_g["focus_layers"], 0)


        # 7) 校验众志合一（band_amiya）计入百分比加法区，与统御号令（band_ioleta）及阵营盟约同区结算，不再外乘膨胀
        env_am = StrongholdRLEnv(data_dir=self.data_dir, seed=6064, focus_faction="乌萨斯")
        env_am.reset(seed=6064)
        env_am.strategy_candidates = ["band_amiya", "band_ioleta", "band_pith"]
        env_am.step(ACT_PICK_STRAT_START)
        # 显式放入 乌萨斯(3人) + 坚守(达阈值) + 助力(达阈值)，稳定激活 >=3 种盟约触发众志合一
        picked_ops = list(u_ops[:3])
        picked_names = {op.name for op in picked_ops}
        for cov_name in ("坚守", "助力"):
            th = env_am.catalog.cov_threshold.get(cov_name, 2)
            cands = [
                op for op in env_am.catalog.operators.values()
                if cov_name in op.all_covenants and op.name not in picked_names and not op.is_diy
            ]
            for op in cands[:th]:
                picked_ops.append(op)
                picked_names.add(op.name)
        env_am.board = [UnitInst(spec=op, elite=False) for op in picked_ops]
        env_am.layers["乌萨斯"] = 100
        am_active = dict(env_am._active_covenants(env_am._covenant_counts()))
        n_act = len(am_active)
        expected_b = 0.40 if n_act >= 5 else (0.30 if n_act == 4 else (0.20 if n_act == 3 else 0.0))
        self.assertGreater(expected_b, 0.0)
        u0_base = env_am.board[0].to_combat_spec()
        specs_amiya = env_am._build_buffed_combat_units()
        env_am.strategy_id = "band_cannot"  # 无战斗攻血加成的基准策略
        specs_base = env_am._build_buffed_combat_units()
        # 加法区精准差值：Δhp == base.hp * expected_b（绝不会乘上已有 hp_add 导致外乘膨胀）
        self.assertAlmostEqual(specs_amiya[0].hp - specs_base[0].hp, u0_base.hp * expected_b, delta=1e-2)

    def test_v7_sequential_tile_placement_and_dream_bc(self) -> None:
        """校验 V7 逐格选位架构：1227 维观测 / 56 动作 / 近战禁高台掩码 / 规则自动定朝向 / Dream-BC 采集与 V6 向下兼容。"""
        from dream_bc import collect_dream_bc_dataset
        from teacher import TeacherPolicy
        from env import (
            ACT_END_FRONTPUSH,
            ACT_END_TURTLE,
            ACT_PLACE_START,
            BOARD_COLS,
            BOARD_TILE_COUNT,
            V7_NUM_ACTIONS,
            V7_OBS_DIM,
            UnitInst,
        )

        # 1) V6 默认环境维度保持 879/28 零破坏
        env_v6 = StrongholdRLEnv(data_dir=self.data_dir, seed=7001)
        obs_v6, info_v6 = env_v6.reset(seed=7001)
        self.assertEqual(obs_v6.shape, (OBS_DIM,))
        self.assertEqual(info_v6["action_mask"].shape, (NUM_ACTIONS,))

        # 2) V7 逐格模式：1227 维观测 + 56 动作，休整期只开放单个 ACT_END_BALANCED(22) 进摆位
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=7002, focus_faction="乌萨斯", enable_tile_placement=True)
        obs, info = env.reset(seed=7002)
        self.assertEqual(obs.shape, (V7_OBS_DIM,))
        self.assertEqual(info["action_mask"].shape, (V7_NUM_ACTIONS,))
        self.assertEqual(V7_OBS_DIM, 1227)
        self.assertEqual(V7_NUM_ACTIONS, 56)

        obs, _, _, _, info = env.step(ACT_PICK_STRAT_START)
        shop_mask = info["action_mask"]
        self.assertTrue(bool(shop_mask[ACT_END_BALANCED]))
        self.assertFalse(bool(shop_mask[ACT_END_FRONTPUSH]))
        self.assertFalse(bool(shop_mask[ACT_END_TURTLE]))
        self.assertFalse(bool(shop_mask[ACT_PLACE_START:].any()))

        # 3) 放 1 名近战 + 1 名高台远程 + 1 名医疗，结束休整后进入逐格部署阶段
        melee_op = next(op for op in env.catalog.operators.values() if op.is_melee and not op.is_healer and not op.is_diy)
        ranged_op = next(op for op in env.catalog.operators.values() if (not op.is_melee) and (not op.is_healer) and not op.is_diy)
        healer_op = next(op for op in env.catalog.operators.values() if op.is_healer and not op.is_diy)
        env.board = [
            UnitInst(spec=melee_op, elite=False),
            UnitInst(spec=ranged_op, elite=False),
            UnitInst(spec=healer_op, elite=False),
        ]
        env.bench = []
        obs_p0, rew_p0, done_p0, _, info_p0 = env.step(ACT_END_BALANCED)
        self.assertFalse(done_p0)
        self.assertEqual(rew_p0, 0.0)
        self.assertTrue(env.in_placement_phase)
        self.assertTrue(info_p0["in_placement_phase"])
        self.assertEqual(obs_p0[OBS_DIM], 1.0)       # in_placement_phase 标志位
        self.assertEqual(obs_p0[OBS_DIM + 1], 1.0)   # 首位为近战阻挡者

        # 校验近战严禁高台 H 与障碍格：所有合法格必须满足 is_high == False 且在 map_data.tiles 内
        mask_p0 = info_p0["action_mask"]
        self.assertFalse(bool(mask_p0[:ACT_PLACE_START].any()))
        valid_cells = np.flatnonzero(mask_p0[ACT_PLACE_START : ACT_PLACE_START + BOARD_TILE_COUNT])
        self.assertGreater(len(valid_cells), 0)
        for ci in valid_cells:
            r_c, c_c = divmod(int(ci), BOARD_COLS)
            tile = env.map_data.tiles.get((c_c, r_c))
            self.assertIsNotNone(tile)
            self.assertFalse(tile.is_high)

        # 用规则老师依次选完所有干员格子，最后一名落格后自动开打并推进到 R2
        teacher = TeacherPolicy()
        guard = 0
        while env.in_placement_phase and guard < 20:
            act_tile = teacher.select_action(env)
            self.assertGreaterEqual(act_tile, ACT_PLACE_START)
            obs, rew, done, _, info = env.step(act_tile)
            guard += 1
        self.assertFalse(env.in_placement_phase)
        self.assertEqual(env.round_num, 2)
        self.assertEqual(len(env.last_placement.placed), len(env.board) + (1 if env.strategy_id == "band_amedic" else 0))

        # 4) 校验 V7 Dream-BC 采集（含逐格蓝门铁桶示范动作 28..55）
        d_obs, d_mask, d_act, d_ret, d_stats = collect_dream_bc_dataset(
            data_dir=self.data_dir,
            faction="乌萨斯",
            episodes=2,
            seed_start=71000,
            only_stage2_or_clear=False,
            enable_tile_placement=True,
        )
        self.assertEqual(d_obs.shape[1], V7_OBS_DIM)
        self.assertEqual(d_mask.shape[1], V7_NUM_ACTIONS)
        self.assertTrue(np.any(d_act >= ACT_PLACE_START))
        self.assertGreater(d_stats["samples"], 50)

    def test_v7_model_transfer_and_onnx_export(self) -> None:
        """校验 V7 Entity Transformer (77 Tokens + 棋盘指针头)、V6->V7 权重迁移加载与 ONNX opset 17 导出。"""
        try:
            import tempfile
            import torch
            from env import V7_NUM_ACTIONS, V7_OBS_DIM
            from model import StrongholdActorCritic
        except ImportError:
            self.skipTest("当前环境未安装 PyTorch，跳过 V7 模型与 ONNX 导出单测")

        v6 = StrongholdActorCritic(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=128, num_blocks=2)
        v7 = StrongholdActorCritic(obs_dim=V7_OBS_DIM, num_actions=V7_NUM_ACTIONS, hidden_dim=128, num_blocks=2)
        self.assertEqual(v7.total_tokens, 77)
        copied, partial_or_new = v7.load_pretrained_compatible(v6.state_dict())
        self.assertGreater(copied, 20)
        self.assertGreater(partial_or_new, 0)

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=7099, enable_tile_placement=True)
        obs, info = env.reset(seed=7099)
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        mask_t = torch.from_numpy(info["action_mask"]).unsqueeze(0)
        logits, val = v7(obs_t, mask_t)
        self.assertEqual(tuple(logits.shape), (1, V7_NUM_ACTIONS))
        self.assertEqual(tuple(val.shape), (1,))
        self.assertTrue(torch.isfinite(val).all())

        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "v7_test.onnx"
            v7.export_onnx(onnx_path)
            self.assertTrue(onnx_path.is_file())
            self.assertGreater(onnx_path.stat().st_size, 1024)

    def test_v7_placement_guards_and_rule_boss_push(self) -> None:
        """校验 V7 规则摆位护栏（远程禁路径/蓝门防堵红门/无奶避红地板）与 RulePolicy 首领前压同步。"""
        from combat_sim import TacticalPlacer
        from env import UnitInst
        from rule_policy import StrongholdRulePolicy

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=7201, enable_tile_placement=True)
        env.reset(seed=7201)
        env.step(ACT_PICK_STRAT_START)
        env.map_data = env.catalog.maps["m05"]

        melee_op = next(op for op in env.catalog.operators.values() if op.is_melee and not op.is_healer and not op.is_diy)
        ranged_op = next(op for op in env.catalog.operators.values() if (not op.is_melee) and (not op.is_healer) and not op.is_diy)
        melee_spec = UnitInst(spec=melee_op, elite=False).to_combat_spec()
        ranged_spec = UnitInst(spec=ranged_op, elite=False).to_combat_spec()

        # 1) 护栏 A：m05 仍有空高台 H(1,0/1/2)，若模型误将远程摆到路径格 (2,3)，必须被纠正至安全高台/封锁格
        pu_r = TacticalPlacer.sanitize_and_place_unit(
            env.map_data,
            ranged_spec,
            2,
            3,
            (),
            posture="blue_turtle",
            has_flying=False,
            has_healer=False,
        )
        self.assertIsNotNone(pu_r)
        tile_r = env.map_data.tiles[(pu_r.col, pu_r.row)]
        self.assertTrue(tile_r.is_high or tile_r.is_sealed_ground or (not tile_r.on_route))

        # 2) 护栏 B：m05 在 blue_turtle 下若模型把近战孤立堵到红门口 (6,3)，必须拉回蓝门前防线 (col <= 4)
        pu_m = TacticalPlacer.sanitize_and_place_unit(
            env.map_data,
            melee_spec,
            6,
            3,
            (),
            posture="blue_turtle",
            has_flying=False,
            has_healer=False,
        )
        self.assertIsNotNone(pu_m)
        self.assertLessEqual(pu_m.col, 4)

        # 3) 护栏 C：无医疗且踩活性源石(m04)时，若存在非红地板安全格，自动避开活性源石
        m04 = env.catalog.maps["m04"]
        inf_cell = next((pos for pos, t in m04.tiles.items() if t.special_terrain == "infection" and (not t.is_high)), None)
        if inf_cell is not None:
            pu_inf = TacticalPlacer.sanitize_and_place_unit(
                m04,
                melee_spec,
                inf_cell[0],
                inf_cell[1],
                (),
                posture="blue_turtle",
                has_flying=False,
                has_healer=False,
            )
            self.assertIsNotNone(pu_inf)
            self.assertNotEqual(pu_inf.special_terrain, "infection")

        # 4) 校验 RulePolicy R14/R15 首领回合自动切换 _planned_v7_posture == "boss_push"
        rp = StrongholdRulePolicy()
        env.round_num = 14
        env.board = [UnitInst(spec=melee_op, elite=False), UnitInst(spec=ranged_op, elite=False)]
        act_end = rp._pick_posture(env, env.action_mask())
        self.assertEqual(act_end, ACT_END_BALANCED)
        self.assertEqual(rp._planned_v7_posture, "boss_push")

    def test_v6_6_all_nine_factions_dream_blueprints_and_batch_orchestrator(self) -> None:
        """校验全部 10 个核心阵营（含阿戈尔）DREAM_BLUEPRINTS 100% 使用 diy=False 常驻干员、阶位合法，并跑通小规模采集与分波编排配置。"""
        import batch_train_factions as btf
        from dream_bc import DREAM_BLUEPRINTS, collect_dream_bc_dataset
        from env import STRAT_META

        expected_factions = {
            "乌萨斯",
            "萨尔贡",
            "炎",
            "谢拉格",
            "叙拉古",
            "卡西米尔",
            "莱塔尼亚",
            "伊比利亚",
            "维多利亚",
            "阿戈尔",
        }
        self.assertEqual(set(DREAM_BLUEPRINTS.keys()), expected_factions)

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=7600)
        cat = env.catalog

        for fc in sorted(expected_factions):
            bp = DREAM_BLUEPRINTS[fc]
            self.assertEqual(bp.faction, fc)
            self.assertEqual(set(bp.by_level.keys()), {1, 2, 3, 4, 5, 6})
            self.assertGreaterEqual(len(bp.core_roster), 6, f"{fc} core_roster 不足 6 人")
            self.assertGreaterEqual(len(bp.support_roster), 3, f"{fc} support_roster 过少")
            for sid in bp.preferred_strategies:
                self.assertIn(sid, STRAT_META, f"{fc} 包含非法策略 {sid}")

            for lv, names in bp.by_level.items():
                self.assertGreaterEqual(len(names), 2, f"{fc} L{lv} 候选过少")
                for n in names:
                    self.assertIn(n, cat.operators, f"{fc} L{lv} 干员不存在：{n}")
                    op = cat.operators[n]
                    self.assertFalse(op.is_diy, f"{fc} L{lv} 混入了 diy=True 干员：{n}")
                    self.assertLessEqual(op.tier, lv, f"{fc} L{lv} 干员 {n} 阶位 {op.tier} > {lv}")

            for n in bp.core_roster:
                self.assertIn(n, cat.operators, f"{fc} core_roster 干员不存在：{n}")
                op = cat.operators[n]
                self.assertFalse(op.is_diy, f"{fc} core_roster 混入了 diy=True 干员：{n}")
                self.assertIn(fc, op.core_covenants, f"{fc} core_roster 混入非本家干员：{n}")

            for n in bp.support_roster:
                self.assertIn(n, cat.operators, f"{fc} support_roster 干员不存在：{n}")
                self.assertFalse(cat.operators[n].is_diy, f"{fc} support_roster 混入了 diy=True 干员：{n}")

            obs_d, mask_d, act_d, ret_d, dstats = collect_dream_bc_dataset(
                data_dir=self.data_dir,
                faction=fc,
                episodes=2,
                seed_start=76000,
                only_stage2_or_clear=False,
            )
            self.assertEqual(obs_d.shape[1], OBS_DIM)
            self.assertEqual(mask_d.shape[1], NUM_ACTIONS)
            self.assertEqual(len(act_d), len(ret_d))
            self.assertEqual(dstats["episodes"], 2)
            self.assertGreater(dstats["samples"], 30)

        # 校验分波编排脚本 22 波共 86 个任务配置（含 Wave 14–21 + Wave 22 V8 官方规则校准与防裸奔热启动十阵营）
        all_specs = btf.select_target_specs("all", "")
        self.assertEqual(len(all_specs), 86)
        self.assertEqual(btf.parse_args(["--wave", "v7_stackboss_v311"]).wave, "v7_stackboss_v311")
        self.assertEqual(btf.parse_args(["--wave", "20"]).wave, "20")
        self.assertEqual(btf.parse_args(["--wave", "v8_stackboss_v311"]).wave, "v8_stackboss_v311")
        self.assertEqual(btf.parse_args(["--wave", "21"]).wave, "21")
        self.assertEqual(btf.parse_args(["--wave", "v8_stackboss_w22"]).wave, "v8_stackboss_w22")
        self.assertEqual(btf.parse_args(["--wave", "22"]).wave, "22")
        self.assertEqual(len(btf.select_target_specs("v7_stackboss_v311", "")), 10)
        self.assertEqual(len(btf.select_target_specs("v8_stackboss_v311", "")), 10)
        self.assertEqual(len(btf.select_target_specs("v8_stackboss_w22", "")), 10)
        self.assertEqual(
            [s.slug for s in all_specs],
            [
                "sargon", "yan", "kjerag", "siracusa", "kazimierz", "leithanien", "iberia", "victoria",
                "ursus", "yan_bison", "big_kjerag", "big_sargon", "kjerag_v7_grid", "sargon_v7_grid",
                "big_kazimierz", "big_leithanien", "kazimierz_v7_grid", "leithanien_v7_grid", "big_kazimierz_v3",
                "freeplay_v7_zero",
                "sargon_v7_nowaste", "kjerag_v7_nowaste", "ursus_v7_nowaste", "kazimierz_v7_nowaste", "leithanien_v7_nowaste",
                "victoria_v7_grid", "iberia_v7_grid", "siracusa_v7_grid", "yan_v7_grid", "aegir_v7_grid",
                "kjerag_v7_2801", "kazimierz_v7_2801", "yan_v7_2801", "iberia_v7_2801", "aegir_v7_2801",
                "generalist_v7_2801",
                "ursus_v7_sb", "sargon_v7_sb", "siracusa_v7_sb", "victoria_v7_sb", "leithanien_v7_sb",
                "kjerag_v7_sb", "yan_v7_sb", "kazimierz_v7_sb", "iberia_v7_sb", "aegir_v7_sb",
                "ursus_v7_sb_p2", "sargon_v7_sb_p2", "siracusa_v7_sb_p2", "victoria_v7_sb_p2", "leithanien_v7_sb_p2",
                "kjerag_v7_sb_p2", "yan_v7_sb_p2", "kazimierz_v7_sb_p2", "iberia_v7_sb_p2", "aegir_v7_sb_p2",
                "ursus_v7_sb_v311", "sargon_v7_sb_v311", "siracusa_v7_sb_v311", "victoria_v7_sb_v311", "leithanien_v7_sb_v311",
                "kjerag_v7_sb_v311", "yan_v7_sb_v311", "kazimierz_v7_sb_v311", "iberia_v7_sb_v311", "aegir_v7_sb_v311",
                "ursus_v8_v311", "victoria_v8_v311", "sargon_v8_v311", "siracusa_v8_v311", "leithanien_v8_v311",
                "kjerag_v8_v311", "yan_v8_v311", "kazimierz_v8_v311", "iberia_v8_v311", "aegir_v8_v311",
                "aegir_v8_w22", "victoria_v8_w22", "iberia_v8_w22", "yan_v8_w22", "kazimierz_v8_w22",
                "leithanien_v8_w22", "siracusa_v8_w22", "sargon_v8_w22", "kjerag_v8_w22", "ursus_v8_w22",
            ],
        )
        parsed = btf.parse_args(["--wave", "1"])
        cmd_sargon = btf.build_train_command(
            all_specs[0],
            parsed,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v6_6_sargon").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(all_specs[0], parsed),
        )
        self.assertNotIn("--enable-tile-placement", cmd_sargon)
        self.assertIn("--warm-bc-episodes", cmd_sargon)
        self.assertIn("240", cmd_sargon)
        self.assertIn("--dream-bc-episodes", cmd_sargon)
        self.assertIn("180", cmd_sargon)
        self.assertIn("--stage2-focus-weight", cmd_sargon)
        self.assertIn("1.5", cmd_sargon)

        wave5_specs = btf.select_target_specs("5", "")
        self.assertEqual([s.slug for s in wave5_specs], ["ursus"])
        parsed_w5 = btf.parse_args(["--wave", "5"])
        cmd_ursus = btf.build_train_command(
            wave5_specs[0],
            parsed_w5,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v6_6_ursus").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(wave5_specs[0], parsed_w5),
        )
        self.assertNotIn("--enable-tile-placement", cmd_ursus)
        self.assertIn("2.5", cmd_ursus)
        self.assertIn("12", cmd_ursus)

        bison_specs = btf.select_target_specs("6", "")
        self.assertEqual([s.slug for s in bison_specs], ["yan_bison"])
        parsed_w6 = btf.parse_args(["--wave", "6"])
        cmd_bison = btf.build_train_command(
            bison_specs[0],
            parsed_w6,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v6_6_yan_bison").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(bison_specs[0], parsed_w6),
        )
        self.assertNotIn("--enable-tile-placement", cmd_bison)
        self.assertIn("runs/v6_6_yan_bison", cmd_bison)
        self.assertIn("炎", cmd_bison)
        self.assertIn("480", cmd_bison)
        self.assertIn("band_closeout", cmd_bison)
        self.assertIn("0.7", cmd_bison)

        big_kj_specs = btf.select_target_specs("big_kjerag", "")
        self.assertEqual([s.slug for s in big_kj_specs], ["big_kjerag"])
        parsed_w7 = btf.parse_args(["--factions", "big_kjerag", "--max-parallel", "1"])
        cmd_big_kj = btf.build_train_command(
            big_kj_specs[0],
            parsed_w7,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v6_6_big_kjerag").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(big_kj_specs[0], parsed_w7),
            co_scheduled=False,
        )
        self.assertNotIn("--enable-tile-placement", cmd_big_kj)
        self.assertIn("runs/v6_6_big_kjerag", cmd_big_kj)
        self.assertIn("谢拉格", cmd_big_kj)
        self.assertIn("2000", cmd_big_kj)
        self.assertIn("2.5", cmd_big_kj)
        self.assertIn("220", cmd_big_kj)
        self.assertIn("14", cmd_big_kj)
        self.assertIn("80", cmd_big_kj)
        self.assertEqual(cmd_big_kj[cmd_big_kj.index("--warm-bc-episodes") + 1], "0")
        self.assertEqual(cmd_big_kj[cmd_big_kj.index("--dream-bc-epochs") + 1], "1")

        big_sg_specs = btf.select_target_specs("big_sargon", "")
        self.assertEqual([s.slug for s in big_sg_specs], ["big_sargon"])
        self.assertEqual([s.slug for s in btf.select_target_specs("8", "")], ["big_sargon"])
        parsed_w8 = btf.parse_args(["--factions", "big_sargon", "--max-parallel", "1"])
        cmd_big_sg = btf.build_train_command(
            big_sg_specs[0],
            parsed_w8,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v6_6_big_sargon").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(big_sg_specs[0], parsed_w8),
            co_scheduled=False,
        )
        self.assertNotIn("--enable-tile-placement", cmd_big_sg)
        self.assertIn("runs/v6_6_big_sargon", cmd_big_sg)
        self.assertIn("萨尔贡", cmd_big_sg)
        self.assertIn("2000", cmd_big_sg)
        self.assertIn("2.5", cmd_big_sg)
        self.assertIn("220", cmd_big_sg)
        self.assertIn("14", cmd_big_sg)
        self.assertIn("80", cmd_big_sg)
        self.assertEqual(cmd_big_sg[cmd_big_sg.index("--warm-bc-episodes") + 1], "0")
        self.assertEqual(cmd_big_sg[cmd_big_sg.index("--dream-bc-epochs") + 1], "1")

        # 校验 Wave 9（kjerag_v7_grid + sargon_v7_grid）V7 1227/56 升级命令与目录映射
        v7_specs = btf.select_target_specs("v7_grid", "")
        self.assertEqual([s.slug for s in v7_specs], ["kjerag_v7_grid", "sargon_v7_grid"])
        self.assertEqual([s.slug for s in btf.select_target_specs("9", "")], ["kjerag_v7_grid", "sargon_v7_grid"])
        parsed_w9 = btf.parse_args(["--factions", "kjerag_v7_grid,sargon_v7_grid", "--max-parallel", "2"])
        cmd_kj_v7 = btf.build_train_command(
            v7_specs[0],
            parsed_w9,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v7_big_kjerag_grid").resolve(),
            init_from_path=(btf.ROOT_DIR / "runs/v6_6_big_kjerag/checkpoints/best.pt").resolve(),
            co_scheduled=True,
        )
        cmd_sg_v7 = btf.build_train_command(
            v7_specs[1],
            parsed_w9,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v7_big_sargon_grid").resolve(),
            init_from_path=(btf.ROOT_DIR / "runs/v6_6_big_sargon/checkpoints/best.pt").resolve(),
            co_scheduled=True,
        )
        for cmd_v7, exp_out, exp_fc in (
            (cmd_kj_v7, "runs/v7_big_kjerag_grid", "谢拉格"),
            (cmd_sg_v7, "runs/v7_big_sargon_grid", "萨尔贡"),
        ):
            self.assertIn("--enable-tile-placement", cmd_v7)
            self.assertEqual(cmd_v7[cmd_v7.index("--out-dir") + 1], exp_out)
            self.assertEqual(cmd_v7[cmd_v7.index("--focus-faction") + 1], exp_fc)
            self.assertEqual(cmd_v7[cmd_v7.index("--dream-bc-episodes") + 1], "260")
            self.assertEqual(cmd_v7[cmd_v7.index("--dream-bc-epochs") + 1], "2")
            self.assertEqual(cmd_v7[cmd_v7.index("--dream-bc-lr") + 1], "8e-05")
            self.assertEqual(cmd_v7[cmd_v7.index("--warm-bc-episodes") + 1], "0")
            self.assertEqual(cmd_v7[cmd_v7.index("--ppo-updates") + 1], "2000")
            self.assertEqual(cmd_v7[cmd_v7.index("--lr") + 1], "0.00012")
            self.assertEqual(cmd_v7[cmd_v7.index("--stage2-focus-weight") + 1], "2.5")
            self.assertEqual(cmd_v7[cmd_v7.index("--eval-interval") + 1], "80")

    def test_v6_6_band_closeout_fengxu_macro_and_yan_mechanics(self) -> None:
        """校验 #15 拜松『打包速递』(band_closeout) 全0正交编码、拿到风絮后每回合自动扫店1次、炎国动态叠层与 Dream->Warm 预热顺序。"""
        from env import NUM_STRATEGIES, ShopCard, UnitInst
        from rule_policy import StrongholdRulePolicy

        # 1) 维度与 15 维全 0 正交编码 100% 兼容校验
        self.assertEqual(OBS_DIM, 879)
        self.assertEqual(NUM_ACTIONS, 28)
        env = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=8601,
            focus_faction="炎",
            allowed_strategies=("band_amedic", "band_pith", "band_ioleta", "band_amiya"),
            force_strategy="band_closeout",
            force_strategy_prob=1.0,
        )
        obs0, _ = env.reset(seed=8601)
        self.assertEqual(obs0.shape, (879,))
        self.assertEqual(len(env.catalog.strategies), 15)
        self.assertIn("band_closeout", env.strategy_candidates)

        rp = StrongholdRulePolicy()
        pick_act = rp.select_action(env)
        obs1, _, _, _, info1 = env.step(pick_act)
        self.assertEqual(env.strategy_id, "band_closeout")
        self.assertEqual(env.max_hp, 23)
        self.assertEqual(env.hp, 23)
        self.assertEqual(info1["closeout_cost"], 9)
        self.assertFalse(info1["closeout_used"])
        # 策略块起始下标 = 879 - (1 + 15 + 3*18) = 809；810..825 为当前策略 15 维向量，band_closeout 必须全 0！
        strat_slice = obs1[810 : 810 + NUM_STRATEGIES]
        self.assertTrue(np.all(strat_slice == 0.0))

        # 2) 未拿到风絮前：即便资金充足且商店有 >=3 名干员，也绝不提前点打包速递，且每回合结束消耗 -1！
        baison = env.catalog.operators["拜松"]
        ju = env.catalog.operators["矩"]
        wuyou = env.catalog.operators["乌有"]
        fengxu = env.catalog.operators["风絮"]
        eq_any = env.catalog.equipments["维式重锤"]

        env.board = [UnitInst(spec=baison, elite=False)]
        env.bench = []
        env.money = 15
        env.shop = [
            ShopCard(slot=0, kind="operator", name=baison.name, tier=1, price=2, op_spec=baison),
            ShopCard(slot=1, kind="operator", name=ju.name, tier=2, price=3, op_spec=ju),
            ShopCard(slot=2, kind="operator", name=wuyou.name, tier=3, price=3, op_spec=wuyou),
            ShopCard(slot=3, kind="equipment", name=eq_any.name, tier=1, price=1, eq_spec=eq_any),
            ShopCard(slot=4, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=5, kind="operator", name="", tier=1, price=99, bought=True),
        ]
        env.step(ACT_BUY_START + 3)  # 买 1 件装备触发重检，但尚未持有风絮 -> 不得触发！
        self.assertFalse(env._closeout_used_this_round)
        self.assertEqual(env.closeout_cost, 9)
        self.assertEqual(sum(1 for c in env.shop[:3] if not c.bought), 3)

        # 结束第 1 回合休整 -> closeout_cost 从 9 降至 8
        env.hp = 23
        env.step(ACT_END_BALANCED)
        self.assertEqual(env.closeout_cost, 8)
        self.assertFalse(env._closeout_used_this_round)

        # 3) 买下风絮后立刻重检并自动触发 1 次打包速递（扫空剩余 >=3 名干员、保留未买装备、触发乌有+1币与矩按本数叠层、重置费用为9）
        env.level = 4
        env.money = 11  # 买风絮花 3 金剩 8 金 == closeout_cost(8)！
        env.board = [UnitInst(spec=baison, elite=False), UnitInst(spec=env.catalog.operators["余"], elite=False)]
        env.bench = []
        env.layers["炎"] = 0
        env.layers["聚合"] = 0
        env._ops_acquired_this_round = 0
        env.shop = [
            ShopCard(slot=0, kind="operator", name=fengxu.name, tier=3, price=3, op_spec=fengxu),
            ShopCard(slot=1, kind="operator", name=baison.name, tier=1, price=2, op_spec=baison),
            ShopCard(slot=2, kind="operator", name=ju.name, tier=2, price=3, op_spec=ju),
            ShopCard(slot=3, kind="operator", name=wuyou.name, tier=3, price=3, op_spec=wuyou),
            ShopCard(slot=4, kind="equipment", name=eq_any.name, tier=1, price=1, eq_spec=eq_any),
            ShopCard(slot=5, kind="operator", name="", tier=1, price=99, bought=True),
        ]
        env.step(ACT_BUY_START + 0)  # 买下风絮(3金) -> 剩8金且剩余3名干员 -> 自动触发打包速递！
        self.assertTrue(env._closeout_used_this_round)
        self.assertEqual(env.closeout_cost, 9)
        # 8 - 8(打包速递) + 1(乌有盟约之币) = 1 金！
        self.assertEqual(env.money, 1)
        # 槽位 1..3 的干员全被扫空，槽位 4 的装备原封不动保留！
        self.assertTrue(all(env.shop[s].bought for s in (0, 1, 2, 3)))
        self.assertFalse(env.shop[4].bought)
        # 本回合共获得 4 名干员（风絮 + 拜松 + 矩 + 乌有），且矩在 4 本获得 +4 炎层、拜松 +2 炎层 -> 共 +6 炎层
        self.assertEqual(env._ops_acquired_this_round, 4)
        self.assertEqual(env.layers["炎"], 6)

        # 官方 aceffect_band_75：打包速递使用后重置为 9 金且同回合资金 >= 9 且商店干员 >= 3 时可再次触发！
        env.money = 20
        env.shop = [
            ShopCard(slot=s, kind="operator", name=baison.name, tier=1, price=2, op_spec=baison)
            for s in range(4)
        ] + [
            ShopCard(slot=4, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=5, kind="operator", name="", tier=1, price=99, bought=True),
        ]
        env.step(ACT_FREEZE)
        self.assertEqual(env._closeout_uses_this_round, 2)
        self.assertEqual(env.money, 11)
        self.assertEqual(env.closeout_cost, 9)
        # 二次打包拿到 4 个拜松合成精锐并弹出三选一晋升商店；清理晋升态继续测风絮/夕叠层
        env._saved_shop_before_promo = None
        env._pending_promo_tiers = []

        # 4) 校验风絮与夕在 <休整期结束时> 严格按本回合实际获得干员数动态叠层（含上限钳制）及老鲤战斗加攻
        xi = env.catalog.operators["夕"]
        laoli = env.catalog.operators["老鲤"]
        ng_op = env.catalog.operators["夜莺"]
        vv_op = env.catalog.operators["薇薇安娜"]
        ng_extra = sum(a for t, tgts, a, _ in ng_op.n_stack_rules if t in ("rest", "combat") and ("聚合" in tgts or tgts == ("__SELF__",)))
        vv_extra = sum(a for t, tgts, a, _ in vv_op.n_stack_rules if t in ("rest", "combat") and ("奥术" in tgts or tgts == ("__SELF__",)))
        env.board = [
            UnitInst(spec=fengxu, elite=False),
            UnitInst(spec=xi, elite=True),
            UnitInst(spec=laoli, elite=True),
            UnitInst(spec=ng_op, elite=False),  # 凑 2 聚合激活
            UnitInst(spec=vv_op, elite=False),  # 凑 2 奥术激活
        ]
        env.bench = []
        env.layers["炎"] = 0
        env.layers["聚合"] = 0
        env.layers["奥术"] = 0
        env._ops_acquired_this_round = 5  # 普通风絮 +2*5=10(<=16)，精锐夕 +4*5=20(<=48)
        ctx_5 = env._prepare_pre_combat_ctx()
        self.assertEqual(env.layers["聚合"], 10 + ng_extra)
        self.assertEqual(env.layers["奥术"], 20 + vv_extra)
        self.assertEqual(env.layers["炎"], 30)
        # 再验证上限钳制：本回合获得 15 名干员时，普通风絮严格封顶 16、精锐夕严格封顶 48
        env.layers["炎"] = 0
        env.layers["聚合"] = 0
        env.layers["奥术"] = 0
        env._ops_acquired_this_round = 15
        env._prepare_pre_combat_ctx()
        self.assertEqual(env.layers["聚合"], 16 + ng_extra)
        self.assertEqual(env.layers["奥术"], 48 + vv_extra)
        self.assertEqual(env.layers["炎"], 64)
        # 2.8.01 老鲤已重做为休整期结束下回合 +1/+2 资金（整备区也生效）；校验其下回合加金生效
        self.assertGreaterEqual(ctx_5["next_bonus_gold"], 2)

        # 5) 校验 70% band_closeout + 30% 常规被动混合采样率
        env_mix = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=8699,
            focus_faction="炎",
            allowed_strategies=("band_amedic", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_cannot"),
            force_strategy="band_closeout",
            force_strategy_prob=0.70,
        )
        hits_closeout = 0
        for s_i in range(200):
            env_mix.reset(seed=88000 + s_i)
            if "band_closeout" in env_mix.strategy_candidates:
                hits_closeout += 1
        self.assertGreaterEqual(hits_closeout, 115)
        self.assertLessEqual(hits_closeout, 165)

        # 6) 静态校验 train.py 热启动分支顺序：run_dream_bc_injection 必须在 run_bc_pretraining 之前
        train_src = (Path(__file__).resolve().parent / "train.py").read_text(encoding="utf-8")
        init_seg = train_src.split("elif args.init_from:", 1)[1].split("init_eval = evaluate_model(", 1)[0]
        self.assertLess(init_seg.index("run_dream_bc_injection("), init_seg.index("run_bc_pretraining("))

    def test_v6_6_defender_penalized_on_sealed_ground_and_guard_d(self) -> None:
        """校验 #6 重装干员（斥罪/森蚺/角峰/折桠）严禁在有空余路径格时落入封锁地面格，且 Guard D 自动拉回路径格。"""
        from env import UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=7700)
        env.reset(seed=7700)
        env.step(ACT_PICK_STRAT_START)
        cat = env.catalog

        # 1) 校验 is_defender 在 UnitInst.to_combat_spec() 与 _build_buffed_combat_units() 中均精准标记重装职业（含1阻挡决斗者森蚺）
        defenders = [cat.operators[n] for n in ("斥罪", "森蚺", "角峰", "折桠") if n in cat.operators]
        self.assertEqual(len(defenders), 4)
        for d_op in defenders:
            self.assertEqual(d_op.profession, "重装")
            self.assertTrue(UnitInst(spec=d_op, elite=False).to_combat_spec().is_defender)

        guards = [op for op in cat.operators.values() if op.is_melee and not op.is_healer and op.profession != "重装" and not op.is_diy][:3]
        env.board = [UnitInst(spec=op, elite=False) for op in guards] + [UnitInst(spec=d, elite=True) for d in defenders]
        buffed_specs = env._build_buffed_combat_units()
        defender_names = {d.name for d in defenders}
        for sp in buffed_specs:
            if sp.name in defender_names:
                self.assertTrue(sp.is_defender, f"{sp.name} 应标记为 is_defender=True")

        # 2) 遍历所有带封锁地面格的官方地图：即便队伍中有大量近战溢出，重装干员在有空余路径格时绝不落入 is_sealed_ground！
        maps_with_sealed = [mp for mp in cat.maps.values() if mp.ground_safe_tiles and len(mp.ground_route_tiles) >= len(defenders)]
        self.assertGreater(len(maps_with_sealed), 0)
        for mp in maps_with_sealed:
            for posture in ("balanced", "blue_turtle", "front_push", "boss_push"):
                pl = TacticalPlacer.place(mp, buffed_specs, posture=posture)
                for pu in pl.placed:
                    if pu.unit.is_defender:
                        self.assertFalse(
                            pu.is_sealed_ground,
                            f"地图 {mp.map_id} ({posture}) 下重装 {pu.unit.name} 误落入封锁死格 ({pu.col},{pu.row})",
                        )
                        self.assertTrue(mp.tiles[(pu.col, pu.row)].on_route)

        # 3) 校验 Guard D：将重装（斥罪/森蚺/角峰）人为指定到封锁地面格时，sanitize_and_place_unit 强制拉回路径阻挡格
        m_test = maps_with_sealed[0]
        sealed_t = m_test.ground_safe_tiles[0]
        for d_op in defenders:
            d_spec = UnitInst(spec=d_op, elite=True).to_combat_spec()
            pu_fixed = TacticalPlacer.sanitize_and_place_unit(
                m_test,
                d_spec,
                sealed_t.col,
                sealed_t.row,
                (),
                posture="blue_turtle",
                has_flying=False,
                has_healer=True,
            )
            self.assertIsNotNone(pu_fixed)
            self.assertFalse(pu_fixed.is_sealed_ground, f"Guard D 未拦截误放封锁格的重装 {d_op.name}")
            self.assertTrue(m_test.tiles[(pu_fixed.col, pu_fixed.row)].on_route)

    def test_v6_6_official_kjerag_mechanics_and_snow_giant(self) -> None:
        """校验 #37/#38/#39 谢拉格全链路官方机制：125% vs (135+层数)% 寒冻增伤、寒冷->冻结状态机、100层送冰与转职优先穿非谢拉格、6核雪山巨人法术溅射(不解冻)与 band_kjerag 寒风替换、灵知/极光/初雪/圣聆初雪/凛御银灰/哈洛德/锏完整词条。"""
        from combat_sim import front_cell_of
        from env import EquipInst, ShopCard, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=9100, focus_faction="big_kjerag", stage2_focus_weight=2.5)
        obs0, _ = env.reset(seed=9100)
        self.assertEqual(env.focus_faction, "谢拉格")
        self.assertEqual(obs0.shape, (OBS_DIM,))
        env.strategy_candidates = ["band_ioleta", "band_amiya", "band_amedic"]
        env.step(ACT_PICK_STRAT_START)

        m = env.catalog.maps["m10"]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        full_cells = frozenset((c, r) for c in range(-1, 8) for r in range(0, 4))

        # 1) 校验 3 谢拉格基础伤害 125%，对寒冷/冻结敌人动态切换为 (135 + 1*层数)%！
        kj_tester = CombatUnitSpec(
            name="谢拉格测伤员", tier=4, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=1000.0, hp=3000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_kjerag=True,
        )
        chiller = CombatUnitSpec(
            name="上寒助手", tier=4, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=20.0, hp=3000.0, defense=100.0, res=0.0, interval=0.5, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=10.0, anti_air=True, max_targets=1, chill_on_hit_prob=1.0, chill_on_hit_dur=5.0,
        )
        bag_enemy = EnemyTemplate(
            key="kj_bag", name="木桩测试怪", hp=5000.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        ht = m.high_tiles[0]
        ht2 = m.high_tiles[1]
        pu_kj = PlacedUnit(kj_tester, ht.col, ht.row, "right", True, full_cells)
        pu_ch = PlacedUnit(chiller, ht2.col, ht2.row, "right", True, full_cells)
        # 未寒冻：1000 * 1.25 = 1250/击，击杀 5000 血需 4 击 (t=0, 1, 2, 3 -> duration=3.5s)
        res_warm = simulate_wave_combat(m, (pu_kj,), (EnemySpawn(0.0, "upper", bag_enemy),), kjerag_layers=165, dt=0.5, max_time=20.0)
        self.assertEqual(res_warm.killed, 1)
        self.assertAlmostEqual(res_warm.duration_sec, 3.5, places=2)
        # 寒冷+冻结（165 层 -> (135 + 165)% = 300% = 3000/击！先由 pu_ch 上寒，第 2 击即 3000 秒杀，duration <= 1.5s，且产生冻结！）
        res_cold = simulate_wave_combat(m, (pu_ch, pu_kj), (EnemySpawn(0.0, "upper", bag_enemy),), kjerag_layers=165, dt=0.5, max_time=20.0)
        self.assertEqual(res_cold.killed, 1)
        self.assertGreaterEqual(res_cold.total_freezes, 1)
        self.assertLessEqual(res_cold.duration_sec, 1.5)

        # 2) 校验冻结状态机：敌人被冻结期间无法移动、无法攻击，且减少 15 法抗！
        arts_sniper = CombatUnitSpec(
            name="测法抗冻结师", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=500.0, hp=500.0, defense=0.0, res=0.0, interval=0.5, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1,
            periodic_skill_iv=1.0, periodic_skill_init_cd=0.0, periodic_skill_mult=0.1,
            periodic_skill_targets=3, periodic_skill_arts=True, periodic_skill_chill_dur=6.0, periodic_skill_chill_layers=2,
        )
        deadly_ranged_enemy = EnemyTemplate(
            key="frz_en", name="高危远程怪", hp=4000.0, atk=9999.0, defense=0.0, res=15.0,
            speed=2.0, interval=0.5, attack_range=10.0, arts=False, life_points=1, is_boss=False,
        )
        res_frz = simulate_wave_combat(
            m,
            (PlacedUnit(arts_sniper, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", deadly_ranged_enemy),),
            dt=0.5,
            max_time=20.0,
        )
        self.assertEqual(res_frz.killed, 1)
        self.assertEqual(res_frz.operator_deaths, 0)  # 全程永冻，9999攻远程怪一枪都开不出！

        # 3) 校验 6 谢拉格召唤『雪山巨人』（全程巨人形态：自主移动 + 远程法术溅射 Arts + 不解除敌人冻结）及 band_kjerag 25s 寒风替换！
        high_def_low_res = EnemyTemplate(
            key="iron_en", name="万吨重甲怪", hp=12000.0, atk=0.0, defense=9999.0, res=10.0,
            speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_giant = simulate_wave_combat(
            m,
            (pu_ch,),
            (EnemySpawn(0.0, "upper", high_def_low_res), EnemySpawn(0.0, "upper", high_def_low_res)),
            kjerag_layers=120,
            summon_snow_giant=True,
            dt=0.5,
            max_time=25.0,
        )
        self.assertTrue(res_giant.snow_giant_spawned)
        self.assertEqual(res_giant.snow_giant_shatters, 0)  # 全程巨人形态，绝不破冰解除冻结！
        self.assertEqual(res_giant.killed, 2)  # 9999 物防怪被雪山巨人远程法术溅射双杀！

        # 验证 band_kjerag 25s 寒风替换：不召唤雪山巨人，但每 25s 吹寒风给敌人上寒冷（配合单寒冷源直接冻住敌人）
        slow_enemy = EnemyTemplate(
            key="wind_en", name="寒风测试怪", hp=80000.0, atk=0.0, defense=9999.0, res=90.0,
            speed=0.05, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_wind = simulate_wave_combat(
            m,
            (pu_ch,),
            (EnemySpawn(0.0, "upper", slow_enemy),),
            summon_snow_giant=False,
            chill_wind_interval=25.0,
            dt=0.5,
            max_time=30.0,
        )
        self.assertFalse(res_wind.snow_giant_spawned)
        self.assertGreaterEqual(res_wind.total_freezes, 1)

        # 4) 校验 #42 官方勘误铁律：
        #    - 单穿『谢拉格不融冰』绝不增加谢拉格盟约人口（仅优先穿给高频/核心不融冰驾驶员挂寒冷）！
        #    - 唯有同一个干员同时佩戴『变形同构体 + 谢拉格不融冰』时，才赋予 +1 谢拉格盟约计数凑齐 6 核！
        five_kj = [env.catalog.operators[n] for n in ("角峰", "雪猎", "初雪", "极光", "灵知")]
        mon3tr = env.catalog.operators["Mon3tr"]
        logos = env.catalog.operators["逻各斯"]
        logos_solo_ice = UnitInst(
            spec=logos,
            elite=True,
            equips=[EquipInst(spec=env.catalog.equipments["谢拉格不融冰"], elite=False)],
        )
        env.board = [UnitInst(spec=op, elite=False) for op in five_kj] + [
            logos_solo_ice,
            UnitInst(spec=mon3tr, elite=True),
        ]
        env.bench = []
        # 4a) 逻各斯单穿『谢拉格不融冰』：effective_covenants 不含谢拉格，场上谢拉格计数严格保持 5（绝不假凑 6 核！）
        self.assertNotIn("谢拉格", logos_solo_ice.effective_covenants())
        self.assertEqual(env._covenant_counts(env.board).get("谢拉格", 0), 5)

        # 4b) 无变形同构体时自动穿戴『谢拉格不融冰』：优先穿给谢拉格高频/多段驾驶员（如灵知/初雪/雪猎），而非刻意塞给非本家干员
        logos_solo_ice.equips = []
        env.equip_bag = [EquipInst(spec=env.catalog.equipments["谢拉格不融冰"], elite=False)]
        env._equip_from_bag(to_tank=False)
        ice_holder = next(u for u in env.board if any(e.spec.name == "谢拉格不融冰" for e in u.equips))
        self.assertIn("谢拉格", ice_holder.spec.all_covenants)
        self.assertEqual(env._covenant_counts(env.board).get("谢拉格", 0), 5)

        # 4c) 给非谢拉格主C『逻各斯』先穿『变形同构体』，再穿『谢拉格不融冰』 -> 真实触发变形同构转职，谢拉格计数由 5 升至 6！
        ice_holder.equips = []
        logos_inst = next(u for u in env.board if u.spec.name == "逻各斯")
        logos_inst.equips = [EquipInst(spec=env.catalog.equipments["变形同构体"], elite=False)]
        env.equip_bag = [EquipInst(spec=env.catalog.equipments["谢拉格不融冰"], elite=False)]
        env._equip_from_bag(to_tank=False)
        self.assertEqual(len(logos_inst.equips), 2)
        self.assertIn("谢拉格", logos_inst.effective_covenants())
        self.assertEqual(env._covenant_counts(env.board).get("谢拉格", 0), 6)

        # 2.8.01 6 谢拉格 ↔ 耶拉『不融信念(band_kjerag2)』互换：
        # 基础 6 谢拉格（含 band_ioleta / band_kjerag）不召唤不眠雪山，改为每 25s 全场寒风；仅 band_kjerag2 召唤强化不眠雪山！
        env.strategy_id = "band_ioleta"
        env.current_spawns = (EnemySpawn(0.0, "upper", bag_enemy),)
        env.step(ACT_END_BALANCED)
        self.assertFalse(env.last_combat.snow_giant_spawned)

        env.strategy_id = "band_kjerag2"
        env.board = [UnitInst(spec=op, elite=False) for op in five_kj] + [logos_inst]
        env.current_spawns = (EnemySpawn(0.0, "upper", bag_enemy),)
        env.step(ACT_END_BALANCED)
        self.assertTrue(env.last_combat.snow_giant_spawned)

        # 5) 校验谢拉格核心干员专属特质：
        #    5a) 2.8.01 角峰 <获得时> 逐次升级并严格封顶 8 层（1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 8）
        env.reset(seed=9105)
        env.strategy_candidates = ["band_ioleta", "band_amiya", "band_amedic"]
        env.step(ACT_PICK_STRAT_START)
        matterhorn = env.catalog.operators["角峰"]
        mh_deltas: list[int] = []
        for _ in range(9):
            env.board = []
            env.bench = []
            before_kj = env.layers["谢拉格"]
            env._add_operator(matterhorn, allow_promo=False)
            mh_deltas.append(env.layers["谢拉格"] - before_kj)
        self.assertEqual(mh_deltas, [1, 2, 3, 4, 5, 6, 7, 8, 8])

        #    5b) 灵知 <获得时> 特殊刷新（V3_1_1：不赠送免费刷新次数，仅挂入下次刷新保底谢拉格：普通 >=1 / 精锐 >=2）！
        gnosis = env.catalog.operators["灵知"]
        env.level = 5
        env.free_refreshes = 0
        env._gnosis_special_refreshes.clear()
        env.board = [UnitInst(spec=gnosis, elite=False), UnitInst(spec=gnosis, elite=False)]
        env.bench = []
        merged_gn, _ = env._add_operator(gnosis, allow_promo=False)  # 第 3 张合精锐触发精锐获得时（至少 2 名谢拉格）！
        self.assertTrue(merged_gn)
        self.assertEqual(env.free_refreshes, 0)
        self.assertIn(2, env._gnosis_special_refreshes)
        env._roll_shop(allow_equip=True)
        kj_in_shop = sum(
            1 for c in env.shop if (not c.bought) and c.kind == "operator" and c.op_spec is not None and "谢拉格" in c.op_spec.all_covenants
        )
        self.assertGreaterEqual(kj_in_shop, 2)

        #    5c) 圣聆初雪真实冻结叠层 + 凛御银灰「身前一格叠层上限 +150%」(精锐 48 -> 120 层) + 跨 100 层战后立即送不融冰！
        sa_alter = env.catalog.operators["凛御银灰"]
        pram_alter = env.catalog.operators["圣聆初雪"]
        pram = env.catalog.operators["初雪"]
        env.strategy_id = "band_ioleta"
        env.board = [
            UnitInst(spec=sa_alter, elite=True),
            UnitInst(spec=pram_alter, elite=True),
            UnitInst(spec=pram, elite=True),
            UnitInst(spec=gnosis, elite=True),
        ]
        env.bench = []
        env.equip_bag = []
        env.layers["谢拉格"] = 0
        env._kjerag_ices_given = 0
        ctx_kj = env._prepare_pre_combat_ctx()
        env._pre_combat_ctx = ctx_kj
        sp_map = {u.name: u for u in ctx_kj["combat_units"]}
        # 将精锐凛御银灰摆在 (1, 1) 朝右 -> 身前一格为 (2, 1)，放精锐圣聆初雪！
        pu_sa = PlacedUnit(sp_map["凛御银灰"], 1, 1, "right", m.tiles[(1, 1)].is_high, full_cells)
        fc_sa = front_cell_of(1, 1, "right")
        self.assertEqual(fc_sa, (2, 1))
        pu_pa = PlacedUnit(sp_map["圣聆初雪"], 2, 1, "right", m.tiles[(2, 1)].is_high, full_cells)
        pu_gn = PlacedUnit(sp_map["灵知"], 0, 1, "right", m.tiles[(0, 1)].is_high, full_cells)
        pl_manual = TacticalPlacer.summarize_placements(m, (pu_sa, pu_pa, pu_gn))
        # 放出 35 只耐打怪让灵知+圣聆初雪反复触发 >30 次冻结，突破原 48 层上限直冲 >60 层，并在跨过 100 层时发不融冰！
        tough_mob = EnemyTemplate(
            key="frz_stack_mob", name="叠冰测试怪", hp=60000.0, atk=0.0, defense=500.0, res=30.0,
            speed=0.08, interval=2.0, attack_range=0.0, arts=False, life_points=0, is_boss=False,
        )
        env.current_spawns = tuple(EnemySpawn(0.5 * i, "upper", tough_mob) for i in range(35))
        env._finalize_round_after_placement(pl_manual)
        # 若无凛御银灰身前 +150%，精锐圣聆初雪单场最多 +48 层；有精锐凛御银灰身前加成后上限扩至 120 层！
        self.assertGreater(env.layers["谢拉格"], 48)
        self.assertLessEqual(env.layers["谢拉格"], 120)
        if env.layers["谢拉格"] >= 100:
            self.assertGreaterEqual(env._kjerag_ices_given, 1)

        #    5d) 2.8.01 哈洛德（每5层+1%/+2%攻）与锏（获得时直叠+8/+16 & 部署时叠自身激活盟约）校验
        harold = env.catalog.operators["哈洛德"]
        jian = env.catalog.operators["锏"]
        env.board = [
            UnitInst(spec=harold, elite=True),
            UnitInst(spec=jian, elite=True),
            UnitInst(spec=env.catalog.operators["角峰"], elite=False),
        ]
        env.layers["谢拉格"] = 0
        sp_0 = {u.name: u for u in env._build_buffed_combat_units()}
        env.layers["谢拉格"] = 150
        sp_150 = {u.name: u for u in env._build_buffed_combat_units()}
        harold_base = UnitInst(spec=harold, elite=True).to_combat_spec()
        self.assertAlmostEqual(sp_150["哈洛德"].atk - sp_0["哈洛德"].atk, harold_base.atk * 0.60, delta=1e-2)
        env.board = []
        env.bench = []
        env.layers["谢拉格"] = 0
        env.layers["卡西米尔"] = 0
        env.layers["莱塔尼亚"] = 0
        env._add_operator(jian, allow_promo=False)
        self.assertEqual(env.layers["谢拉格"], 8)
        self.assertEqual(env.layers["卡西米尔"], 8)
        self.assertEqual(env.layers["莱塔尼亚"], 8)

    def test_v6_6_official_sargon_quicksand_and_operators(self) -> None:
        """校验 #49/#50 萨尔贡 100% 官方还原：3人开技能+12攻速(持续5+0.22*层数,封顶+300)、6人流沙地面(迟钝/技能期2倍迟钝+(800+4*层数)每秒法伤/每5s(5000+25*层数)法伤+1s束缚)、band_sargon流沙替换与每3人-3升本、萨尔贡浓茶技力回转且单穿不加人口、莎草/佩佩/真言/异客/拟态物质全链路。"""
        from combat_sim import behind_cell_of, front_cell_of
        from env import EquipInst, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=9200, focus_faction="big_sargon", stage2_focus_weight=2.5)
        obs0, _ = env.reset(seed=9200)
        self.assertEqual(env.focus_faction, "萨尔贡")
        self.assertEqual(obs0.shape, (OBS_DIM,))
        env.strategy_candidates = ["band_ioleta", "band_amiya", "band_amedic"]
        env.step(ACT_PICK_STRAT_START)

        m = env.catalog.maps["m10"]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        full_cells = frozenset((c, r) for c in range(-1, 8) for r in range(0, 4))
        ht = m.high_tiles[0]
        ht2 = m.high_tiles[1]

        # 1) 校验 3 萨尔贡动态技能攻速：每次开技能全员 +12 攻速，持续 (5 + 0.22*层数)s，显著缩短攻击间隔！
        caster_once = CombatUnitSpec(
            name="萨尔贡开技员", tier=4, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=500.0, hp=3000.0, defense=100.0, res=0.0, interval=2.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_sargon=True,
            periodic_skill_iv=1.5, periodic_skill_init_cd=0.0, periodic_skill_dur=1.5, periodic_skill_mult=0.0,
        )
        pu_cast = PlacedUnit(caster_once, ht.col, ht.row, "right", True, full_cells)
        hp_enemy = EnemyTemplate(
            key="sg_hp", name="攻速测伤桩", hp=8000.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_no_sg = simulate_wave_combat(m, (pu_cast,), (EnemySpawn(0.0, "upper", hp_enemy),), sargon_stage=0, dt=0.5, max_time=40.0)
        res_3_sg = simulate_wave_combat(m, (pu_cast,), (EnemySpawn(0.0, "upper", hp_enemy),), sargon_stage=1, sargon_layers=100, dt=0.5, max_time=40.0)
        self.assertGreaterEqual(res_3_sg.sargon_peak_aspd, 48.0)
        self.assertLess(res_3_sg.duration_sec, res_no_sg.duration_sec)

        # 2) 校验 6 萨尔贡【流沙地面】严格逐次铺设：单次开技能精确制造 1 格流沙地面；高频开技能铺开流沙后，9999 物防怪在 0 输出干员面前纯靠流沙 (800+4*层数)/s 法伤 + 每5s (5000+25*层数) 法伤与 1s 束缚融化！
        single_qs_sargon = CombatUnitSpec(
            name="单发铺沙员", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=20.0, hp=3000.0, defense=100.0, res=0.0, interval=5.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_sargon=True,
            periodic_skill_iv=99.0, periodic_skill_init_cd=0.0, periodic_skill_dur=8.0, periodic_skill_mult=0.0,
        )
        res_one_tile = simulate_wave_combat(
            m,
            (PlacedUnit(single_qs_sargon, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", hp_enemy),),
            sargon_stage=2, sargon_layers=100, sargon_6_mode="quicksand", dt=0.5, max_time=3.0,
        )
        self.assertEqual(res_one_tile.unit_skill_casts[0], 1)
        self.assertEqual(res_one_tile.quicksand_tiles_count, 1)  # 1 次开技能严格只造 1 个流沙地面！

        zero_dps_sargon = CombatUnitSpec(
            name="流沙制造员", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=20.0, hp=3000.0, defense=100.0, res=0.0, interval=5.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_sargon=True,
            periodic_skill_iv=1.5, periodic_skill_init_cd=0.0, periodic_skill_dur=8.0, periodic_skill_mult=0.0,
            skill_charges_during_dur=True,
        )
        pu_qs = PlacedUnit(zero_dps_sargon, ht.col, ht.row, "right", True, full_cells)
        iron_runner = EnemyTemplate(
            key="qs_iron", name="流沙测试铁甲怪", hp=18000.0, atk=0.0, defense=9999.0, res=0.0,
            speed=0.65, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        # 无流沙时：20攻刮痧 9999 防怪必漏怪；6 萨尔贡连续开技能逐格铺开流沙（100层：技能期 1200/s 法伤 + 2倍迟钝45%减速 + 5s脉冲 7500 法伤并束缚 1s）直接控死融化！
        res_no_qs = simulate_wave_combat(m, (pu_qs,), (EnemySpawn(0.0, "upper", iron_runner),), sargon_stage=1, sargon_layers=100, dt=0.5, max_time=30.0)
        res_qs = simulate_wave_combat(m, (pu_qs,), (EnemySpawn(0.0, "upper", iron_runner),), sargon_stage=2, sargon_layers=100, sargon_6_mode="quicksand", dt=0.5, max_time=30.0)
        self.assertEqual(res_no_qs.killed, 0)
        self.assertFalse(res_no_qs.quicksand_spawned)
        self.assertTrue(res_qs.quicksand_spawned)
        self.assertGreaterEqual(res_qs.quicksand_tiles_count, 3)
        self.assertEqual(res_qs.killed, 1)
        self.assertEqual(res_qs.leaks, 0)

        # 3) 校验 band_sargon（沙洲梦魇·娜仁图亚）100% 严格对齐官方双规则：
        #    3a) <在场6名不同【萨尔贡】干员>（V3_1_1）：band_sargon 6 核替换流沙地面为开技能全体加攻（不再生出流沙，0秒绝无静态白嫖！）
        res_band_sg = simulate_wave_combat(
            m, (pu_cast,), (EnemySpawn(0.0, "upper", hp_enemy),),
            sargon_stage=2, sargon_layers=100, sargon_6_mode="band_sargon", band_sargon_6=True, dt=0.5, max_time=40.0,
        )
        self.assertFalse(res_band_sg.quicksand_spawned)
        self.assertLess(res_band_sg.duration_sec, res_3_sg.duration_sec)

        #    3b) 未达 6 名不同萨尔贡在场前：每级调度中心获得 3 名萨尔贡使当前升本消耗 -3（每等级至多生效 1 次）；一旦在场达到 6 名不同萨尔贡，策略效果替换，不再减免升本费用！
        env_bs = StrongholdRLEnv(data_dir=self.data_dir, seed=9205, focus_faction="萨尔贡")
        env_bs.reset(seed=9205)
        env_bs.strategy_candidates = ["band_sargon", "band_ioleta", "band_amiya"]
        env_bs.step(ACT_PICK_STRAT_START)
        self.assertEqual(env_bs.strategy_id, "band_sargon")
        self.assertEqual(env_bs.max_hp, 24)
        self.assertEqual(env_bs.upgrade_cost, 5)
        estelle = env_bs.catalog.operators["艾丝黛尔"]
        bubble = env_bs.catalog.operators["泡泡"]
        papyrus = env_bs.catalog.operators["莎草"]
        env_bs._add_operator(estelle, allow_promo=False)
        env_bs._add_operator(bubble, allow_promo=False)
        self.assertEqual(env_bs.upgrade_cost, 5)  # 仅获得 2 名萨尔贡，尚未减费
        env_bs._add_operator(papyrus, allow_promo=False)
        self.assertEqual(env_bs.upgrade_cost, 2)  # 满 3 名萨尔贡：L1 升本费 5 -> 2！
        # 在 L1 继续获得第 4 名萨尔贡（仍在 L1）：每个等级至多生效 1 次，不得二次减费！
        env_bs._add_operator(env_bs.catalog.operators["卡涅利安"], allow_promo=False)
        self.assertEqual(env_bs.upgrade_cost, 2)
        env_bs.money = 50
        env_bs.step(ACT_UPGRADE)  # L1 -> L2（V3_1_1 新等级重置当前等级 0/3 计数，基础费 8）
        self.assertEqual(env_bs.level, 2)
        self.assertEqual(env_bs.upgrade_cost, 8)
        self.assertEqual(env_bs._sargon_buys, 0)
        # 在 L2 再获得 3 名萨尔贡（包含对子，场上仅 4 名不同萨尔贡 < 6 人）：正常触发 L2 升本 -3 (8 -> 5)！
        env_bs._add_operator(estelle, allow_promo=False)
        env_bs._add_operator(bubble, allow_promo=False)
        env_bs._add_operator(env_bs.catalog.operators["至简"], allow_promo=False)
        self.assertEqual(env_bs.upgrade_cost, 5)  # 8 - 3 = 5（场上共 5 名不同萨尔贡）
        env_bs.step(ACT_UPGRADE)  # L2 -> L3（V3_1_1 基础费 11）
        self.assertEqual(env_bs.level, 3)
        self.assertEqual(env_bs.upgrade_cost, 11)
        # 上齐第 6 名不同萨尔贡（森蚺）触发 <在场6名不同【萨尔贡】干员>：策略被动已替换为战斗开技能加攻，即使在 L3 买满 3 名萨尔贡也不再减升本费！
        env_bs._add_operator(env_bs.catalog.operators["森蚺"], allow_promo=False)
        self.assertEqual(env_bs._covenant_counts(env_bs.board).get("萨尔贡", 0), 6)
        env_bs._add_operator(papyrus, allow_promo=False)
        env_bs._add_operator(env_bs.catalog.operators["异客"], allow_promo=False)
        self.assertEqual(env_bs.upgrade_cost, 11)  # 6 萨尔贡在场替换生效，升本费严格保持 11 不再 -3！
        # 且 0 秒未开技能面板严禁出现任何捏造静态常驻加攻或 1.18/0.88 乘区！
        bs_specs = {s.name: s for s in env_bs._build_buffed_combat_units()}
        env_bs.strategy_id = "band_sarkazb"
        plain_specs = {s.name: s for s in env_bs._build_buffed_combat_units()}
        self.assertAlmostEqual(bs_specs["森蚺"].atk, plain_specs["森蚺"].atk, places=4)
        self.assertAlmostEqual(bs_specs["森蚺"].aspd, plain_specs["森蚺"].aspd, places=4)
        self.assertAlmostEqual(bs_specs["森蚺"].extra_arts_ratio, 0.0, places=4)
        self.assertAlmostEqual(bs_specs["森蚺"].dmg_taken_mult, plain_specs["森蚺"].dmg_taken_mult, places=4)

        # 3c) 校验 3 萨尔贡 +12 攻速持续时间 (5 + 0.22*层数)s 到期严格过期回落！
        expire_tester = CombatUnitSpec(
            name="过期校验员", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=100.0, hp=3000.0, defense=100.0, res=0.0, interval=1.12, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=10.0, anti_air=True, max_targets=1, is_sargon=True,
            periodic_skill_iv=99.0, periodic_skill_init_cd=0.0, periodic_skill_dur=1.0, periodic_skill_mult=0.0,
        )
        # 0 层时开 1 次技能：+12 攻速持续 5.0s（0~5s 内攻速 112 -> 间隔 1.0s，5s 过期回落 100 -> 间隔 1.12s）；对比 100 层持续 27s 全程保持 112 攻速！
        exp_bag = EnemyTemplate(
            key="exp_t", name="过期测桩", hp=1200.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=0, is_boss=False,
        )
        res_exp_0 = simulate_wave_combat(
            m, (PlacedUnit(expire_tester, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", exp_bag),), sargon_stage=1, sargon_layers=0, dt=0.5, max_time=20.0,
        )
        res_exp_100 = simulate_wave_combat(
            m, (PlacedUnit(expire_tester, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", exp_bag),), sargon_stage=1, sargon_layers=100, dt=0.5, max_time=20.0,
        )
        self.assertAlmostEqual(res_exp_0.sargon_peak_aspd, 12.0, places=3)
        self.assertGreater(res_exp_0.duration_sec, res_exp_100.duration_sec)

        # 4) 校验『萨尔贡浓茶』官方规则：0 假攻血，仅 +0.15/+0.25/s 技力自然回复；单穿不加萨尔贡人口，唯有配『变形同构体』才转职 +1 萨尔贡！
        tea_spec = env.catalog.equipments["萨尔贡浓茶"]
        self.assertEqual(tea_spec.n_atk, 0.0)
        self.assertEqual(tea_spec.n_hp, 0.0)
        self.assertAlmostEqual(tea_spec.n_sp_rate, 0.15, places=3)
        self.assertAlmostEqual(tea_spec.e_sp_rate, 0.25, places=3)

        five_sg = [env.catalog.operators[n] for n in ("艾丝黛尔", "泡泡", "莎草", "卡涅利安", "异客")]
        logos = env.catalog.operators["逻各斯"]
        logos_u = UnitInst(spec=logos, elite=True, equips=[EquipInst(spec=tea_spec, elite=True)])
        env.board = [UnitInst(spec=o, elite=False) for o in five_sg] + [logos_u]
        env.bench = []
        self.assertNotIn("萨尔贡", logos_u.effective_covenants())
        self.assertEqual(env._covenant_counts(env.board).get("萨尔贡", 0), 5)

        # 无变形同构体时穿戴萨尔贡浓茶 -> 优先穿给萨尔贡自动回复技能手（如异客），提升其 periodic_skill_sp_rate
        logos_u.equips = []
        env.equip_bag = [EquipInst(spec=tea_spec, elite=True)]
        env._equip_from_bag(to_tank=False)
        passenger_u = next(u for u in env.board if u.spec.name == "异客")
        self.assertEqual(len(passenger_u.equips), 1)
        sp_with_tea = next(s for s in env._build_buffed_combat_units() if s.name == "异客")
        self.assertAlmostEqual(sp_with_tea.periodic_skill_sp_rate, 1.25, places=3)

        # 逻各斯同时穿戴『变形同构体 + 萨尔贡浓茶』 -> 真实凑齐 6 萨尔贡！
        logos_u.equips = [EquipInst(spec=env.catalog.equipments["变形同构体"], elite=False), EquipInst(spec=tea_spec, elite=False)]
        self.assertIn("萨尔贡", logos_u.effective_covenants())
        self.assertEqual(env._covenant_counts(env.board).get("萨尔贡", 0), 6)

        # 5) 校验佩佩（近卫光环 + 周围8格眩晕使自身与身后一格友军同步叠层）、莎草（身前一格回技力）、真言（每5层+1%/+2%攻）与拟态物质！
        pepe = env.catalog.operators["佩佩"]
        poz = env.catalog.operators["鸿雪"]
        zhenyan = env.catalog.operators["真言"]
        eunectes = env.catalog.operators["森蚺"]
        env.strategy_id = "band_ioleta"
        env.board = [
            UnitInst(spec=pepe, elite=True),
            UnitInst(spec=poz, elite=True),
            UnitInst(spec=papyrus, elite=True),
            UnitInst(spec=zhenyan, elite=True),
            UnitInst(spec=eunectes, elite=True),
            UnitInst(spec= env.catalog.operators["异客"], elite=True),
        ]
        env.layers = {c: 0 for c in env.catalog.all_covenants}
        sp_zy_0 = {u.name: u for u in env._build_buffed_combat_units()}
        env.layers["萨尔贡"] = 100
        sp_zy_100 = {u.name: u for u in env._build_buffed_combat_units()}
        zy_base = UnitInst(spec=zhenyan, elite=True).to_combat_spec()
        # 精锐真言：100 层萨尔贡 = 20 个 5 层 -> +40% 基础攻击力加算！
        self.assertAlmostEqual(sp_zy_100["真言"].atk - sp_zy_0["真言"].atk, zy_base.atk * 0.40, delta=1e-2)
        self.assertTrue(sp_zy_100["真言"].sp_on_attack)

        # 手动验证佩佩周围 8 格眩晕 -> 自身（萨尔贡+灵巧）与身后一格精锐鸿雪（萨尔贡）双倍叠加萨尔贡层数，且莎草朝向佩佩为其充能回技力！
        env.layers = {c: 0 for c in env.catalog.all_covenants}
        # 加 1 名灵巧干员（云迹）与 1 名精准干员（远牙）使灵巧/精准同时激活，验证佩佩自身叠灵巧、身后鸿雪叠精准！
        env.board.append(UnitInst(spec=env.catalog.operators["云迹"], elite=False))
        env.board.append(UnitInst(spec=env.catalog.operators["远牙"], elite=False))
        env.map_data = m
        ctx_sg = env._prepare_pre_combat_ctx()
        env._pre_combat_ctx = ctx_sg
        sp_sg_map = {u.name: u for u in ctx_sg["combat_units"]}
        # 找一个路径地面格放佩佩朝右 (col, row)，身后一格 (col-1, row) 放鸿雪，莎草放在能朝向佩佩的位置！
        pepe_cell = next(
            (rt.col, rt.row)
            for rt in m.ground_route_tiles
            if rt.col >= 2 and (rt.col - 1, rt.row) in m.tiles and (rt.col, rt.row - 1 if rt.row > 0 else rt.row + 1) in m.tiles
        )
        pp_col, pp_row = pepe_cell
        bh_col, bh_row = behind_cell_of(pp_col, pp_row, "right")
        self.assertEqual((bh_col, bh_row), (pp_col - 1, pp_row))
        pap_row = pp_row - 1 if pp_row > 0 else pp_row + 1
        pap_facing = "down" if pap_row < pp_row else "up"
        self.assertEqual(front_cell_of(pp_col, pap_row, pap_facing), (pp_col, pp_row))

        pu_pp = PlacedUnit(
            sp_sg_map["佩佩"], pp_col, pp_row, "right", False,
            compute_attack_cells(pp_col, pp_row, sp_sg_map["佩佩"].range_offsets, "right"),
        )
        pu_pz = PlacedUnit(sp_sg_map["鸿雪"], bh_col, bh_row, "right", m.tiles[(bh_col, bh_row)].is_high, full_cells)
        pu_pa = PlacedUnit(sp_sg_map["莎草"], pp_col, pap_row, pap_facing, m.tiles[(pp_col, pap_row)].is_high, full_cells)
        pu_eu = PlacedUnit(sp_sg_map["森蚺"], m.ground_route_tiles[-1].col, m.ground_route_tiles[-1].row, "right", False, full_cells)
        pl_sg = TacticalPlacer.summarize_placements(m, (pu_pp, pu_pz, pu_pa, pu_eu))
        stun_mob = EnemyTemplate(
            key="stun_mob", name="眩晕测试怪", hp=85000.0, atk=100.0, defense=600.0, res=30.0,
            speed=0.55, interval=2.0, attack_range=0.0, arts=False, life_points=0, is_boss=False,
        )
        env.current_spawns = tuple(
            EnemySpawn(0.6 * i, "upper" if i % 2 == 0 else "lower", stun_mob) for i in range(16)
        )
        lingqiao_before = env.layers["灵巧"]
        jingzhun_before = env.layers["精准"]
        sargon_before = env.layers["萨尔贡"]
        env._finalize_round_after_placement(pl_sg)
        self.assertGreater(env.last_combat.unit_stun_witness[0], 0)
        # 佩佩自身叠灵巧+萨尔贡，身后一格鸿雪同步叠精准+萨尔贡，森蚺部署叠萨尔贡(+8)！
        self.assertGreater(env.layers["灵巧"], lingqiao_before)
        self.assertGreater(env.layers["精准"], jingzhun_before)
        self.assertGreaterEqual(env.layers["萨尔贡"] - sargon_before, 16)

        # 6) 校验『拟态物质』：当持有 2 张同名普通干员对子时，获得拟态物质立刻销毁并补发第 3 张直升精锐；无对子时随机补发 1 名同阶干员！
        env.board = [UnitInst(spec=poz, elite=False), UnitInst(spec=poz, elite=False)]
        env.bench = []
        env._acquire_equipment(env.catalog.equipments["拟态物质"])
        self.assertTrue(any(u.spec.name == "鸿雪" and u.elite for u in env._all_units()))

        env.board = [UnitInst(spec=zhenyan, elite=False)]
        env.bench = []
        env._acquire_equipment(env.catalog.equipments["拟态物质"])
        self.assertEqual(len(env._all_units()), 2)
        self.assertTrue(all(u.spec.tier == zhenyan.tier for u in env._all_units()))

        # 7) 校验莎草精确回技力 (+2 / 精锐 +4)、艾丝黛尔/泡泡每回合叠层上限、卡涅利安『迅捷作战粮』同盟约初始技力与缇缇咒愈师攻奶一体！
        ration_spec = env.catalog.equipments["迅捷作战粮"]
        carn = env.catalog.operators["卡涅利安"]
        titi = env.catalog.operators["缇缇"]
        env.board = [
            UnitInst(spec=carn, elite=False, equips=[EquipInst(spec=ration_spec, elite=False)]),
            UnitInst(spec=estelle, elite=False),
            UnitInst(spec=bubble, elite=False),
            UnitInst(spec=titi, elite=True),
        ]
        sp_c4 = {s.name: s for s in env._build_buffed_combat_units()}
        # 卡涅利安（spCost=21, initSp=8 -> 初始剩余13s），佩戴普通迅捷作战粮且场上有 3 名同盟约队友 -> 额外减免 3*(1+3)=12s 初始冷却 -> 剩 1.0s！
        self.assertAlmostEqual(sp_c4["卡涅利安"].periodic_skill_init_cd, 1.0, places=3)
        # 艾丝黛尔（spCost=20, initSp=0）唯一独行激活 -> +15 初始技力 -> 初始剩余冷却 5.0s！
        self.assertAlmostEqual(sp_c4["艾丝黛尔"].periodic_skill_init_cd, 5.0, places=3)
        # 缇缇（咒愈师）具备对敌法伤 + 治疗受伤友军 + 沉睡触发佩佩能力
        self.assertTrue(sp_c4["缇缇"].incantation_medic)
        self.assertGreater(env.last_combat.front_sp_restored, 0.0)

    def test_v7_kjerag_sargon_spatial_guards_and_split_kl(self) -> None:
        """校验 #71 V7 逐格选位升级：重装点封锁格即时负奖励+护栏拉回路径、凛御银灰/佩佩/莎草逐格方位推荐联动、V6->V7分段KL与1227/56 ONNX维度校验。"""
        from combat_sim import TacticalPlacer, behind_cell_of, front_cell_of
        from env import ACT_PLACE_START, BOARD_COLS, V7_NUM_ACTIONS, V7_OBS_DIM, UnitInst

        # 1) 校验 V7 逐格落子阶段：角峰/极光/泡泡/森蚺被点到封锁死格时触发即时负奖励 (-0.12) 并被护栏拉回真实地面路径阻挡格！
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=9700, focus_faction="谢拉格", enable_tile_placement=True)
        obs0, _ = env.reset(seed=9700)
        self.assertEqual(obs0.shape, (V7_OBS_DIM,))
        env.step(ACT_PICK_STRAT_START)
        m_sealed = next(mp for mp in env.catalog.maps.values() if mp.ground_safe_tiles and mp.ground_route_tiles)
        env.map_data = m_sealed
        sealed_t = m_sealed.ground_safe_tiles[0]

        for def_name in ("角峰", "极光", "泡泡", "森蚺"):
            env.in_placement_phase = False
            env.board = [
                UnitInst(spec=env.catalog.operators[def_name], elite=True),
                UnitInst(spec=env.catalog.operators["灵知"], elite=True),
            ]
            env.bench = []
            _, rew_enter, _, _, _ = env.step(ACT_END_BALANCED)
            self.assertEqual(rew_enter, 0.0)
            self.assertTrue(env.in_placement_phase)
            self.assertEqual(env._pending_place_units[0].name, def_name)
            self.assertTrue(env._pending_place_units[0].is_defender)

            act_sealed = ACT_PLACE_START + sealed_t.row * BOARD_COLS + sealed_t.col
            _, rew_bad, _, _, _ = env.step(act_sealed)
            # 点封锁死格必须扣 -0.12，同时护栏将重装拉回真实路径格！
            self.assertAlmostEqual(rew_bad, -0.12, places=4)
            placed_def = env._placed_this_wave[0]
            self.assertFalse(placed_def.is_sealed_ground)
            self.assertTrue(m_sealed.tiles[(placed_def.col, placed_def.row)].on_route)

        # 2) 校验 recommend_cell_for_unit 在 V7 逐格示范中感知凛御银灰身前格、佩佩身后格与莎草身前充能队友！
        m10 = env.catalog.maps["m10"]
        env.board = [
            UnitInst(spec=env.catalog.operators["佩佩"], elite=True),
            UnitInst(spec=env.catalog.operators["鸿雪"], elite=True),
            UnitInst(spec=env.catalog.operators["莎草"], elite=True),
        ]
        sp_3 = {u.name: u for u in env._build_buffed_combat_units()}
        rec_pp = TacticalPlacer.recommend_cell_for_unit(m10, sp_3["佩佩"], (), posture="blue_turtle")
        self.assertIsNotNone(rec_pp)
        rec_pz = TacticalPlacer.recommend_cell_for_unit(m10, sp_3["鸿雪"], (rec_pp,), posture="blue_turtle")
        self.assertIsNotNone(rec_pz)
        rec_pa = TacticalPlacer.recommend_cell_for_unit(m10, sp_3["莎草"], (rec_pp, rec_pz), posture="blue_turtle")
        self.assertIsNotNone(rec_pa)
        # 校验静态代码：train.py 的 run_dream_bc_injection 包含 split_v7_kl 分阶段 KL (act < ACT_PLACE_START 保留 KL，摆位步 1.0*pi 零 KL)
        train_src = (Path(__file__).resolve().parent / "train.py").read_text(encoding="utf-8")
        self.assertIn("migrated_tile_head", train_src)
        self.assertIn("act_mb < ACT_PLACE_START", train_src)
        self.assertIn("0.30 * pi_shop + 1.80 * kl_shop", train_src)

        # 3) 若当前环境安装有 PyTorch，直接端到端验证 V6->V7 分段 KL Dream-BC 与 batch_train_factions.verify_onnx_io_dims(expect_v7=True)！
        try:
            import tempfile
            import torch
            import batch_train_factions as btf
            from model import StrongholdActorCritic
            from train import TrainLogger, run_dream_bc_injection
        except ImportError:
            return

        v6_m = StrongholdActorCritic(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_blocks=1)
        v7_m = StrongholdActorCritic(obs_dim=V7_OBS_DIM, num_actions=V7_NUM_ACTIONS, hidden_dim=64, num_blocks=1)
        _, n_new = v7_m.load_pretrained_compatible(v6_m.state_dict())
        self.assertGreater(n_new, 0)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tlog = TrainLogger(td_p / "logs")
            try:
                run_dream_bc_injection(
                    model=v7_m,
                    device=torch.device("cpu"),
                    data_dir=self.data_dir,
                    faction="萨尔贡",
                    episodes=2,
                    epochs=1,
                    batch_size=64,
                    lr=1e-4,
                    allowed_strategies=("band_sargon", "band_ioleta", "band_pith"),
                    logger=tlog,
                    enable_tile_placement=True,
                    migrated_tile_head=True,
                )
            finally:
                tlog.close()
            v7_onnx = td_p / "v7.onnx"
            v7_m.export_onnx(v7_onnx)
            self.assertTrue(v7_onnx.is_file())

    def test_v6_6_official_kazimierz_and_leithanien_mechanics(self) -> None:
        """校验 #82 卡西米尔与莱塔尼亚 100% 官方全链路机制（3/6卡动态部署增攻+最右侧整备召唤+65%真伤、3/6莱小节/乐部召唤与攻速、装备转职与小鼓/竞技旗/天马之耀、Wave 10/11 配置）。"""
        import batch_train_factions as btf
        from combat_sim import EnemySpawn, EnemyTemplate, PlacedUnit, simulate_wave_combat
        from env import ACT_REFRESH, EquipInst, UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=8201, focus_faction="卡西米尔")
        env.reset(seed=8201)
        env.in_strategy_pick = False
        cat = env.catalog
        m10 = cat.maps["m10"]
        route_t = m10.ground_route_tiles[min(2, len(m10.ground_route_tiles) - 1)]
        high_t = m10.high_tiles[0]

        # 1) 卡西米尔竞技旗 / 莱塔尼亚小鼓：单穿绝不加额外盟约，仅同穿变形同构体时转职；天马之盔+天马之枪自动合成天马之耀
        u_non_kaz = UnitInst(spec=cat.operators["摆渡人"], elite=True, equips=[EquipInst(spec=cat.equipments["卡西米尔竞技旗"], elite=False)])
        self.assertNotIn("卡西米尔", u_non_kaz.effective_covenants())
        u_non_kaz.equips.append(EquipInst(spec=cat.equipments["变形同构体"], elite=False))
        self.assertIn("卡西米尔", u_non_kaz.effective_covenants())

        u_non_lei = UnitInst(spec=cat.operators["摆渡人"], elite=True, equips=[EquipInst(spec=cat.equipments["莱塔尼亚小鼓"], elite=False)])
        self.assertNotIn("莱塔尼亚", u_non_lei.effective_covenants())
        u_non_lei.equips.append(EquipInst(spec=cat.equipments["变形同构体"], elite=False))
        self.assertIn("莱塔尼亚", u_non_lei.effective_covenants())

        env.equip_bag = []
        env._acquire_equipment(cat.equipments["天马之盔"])
        merged_peg, _ = env._acquire_equipment(cat.equipments["天马之枪"])
        self.assertTrue(merged_peg)
        self.assertEqual(len(env.equip_bag), 1)
        self.assertEqual(env.equip_bag[0].spec.name, "天马之耀")

        # 2) 卡西米尔 3核动态部署+20%攻（绝非0部署直接拉满）+ 6核最右侧整备区召唤 + 65% 真实伤害穿透高甲高抗
        env.board = [
            UnitInst(spec=cat.operators["野鬃"], elite=False),
            UnitInst(spec=cat.operators["砾"], elite=False),
            UnitInst(spec=cat.operators["历阵锐枪芬"], elite=False),
            UnitInst(spec=cat.operators["瑕光"], elite=False),
            UnitInst(spec=cat.operators["玛恩纳"], elite=True),
            UnitInst(spec=cat.operators["远牙"], elite=True),
        ]
        # 玛恩纳基础攻血随卡西米尔每5层+20攻/+100血 & S3 可对空
        env.layers["卡西米尔"] = 100
        sp_m0 = {u.name: u for u in env._build_buffed_combat_units()}["玛恩纳"]
        env.layers["卡西米尔"] = 200
        sp_m1 = {u.name: u for u in env._build_buffed_combat_units()}["玛恩纳"]
        self.assertGreater(sp_m1.atk, sp_m0.atk + 300.0)
        self.assertGreater(sp_m1.hp, sp_m0.hp + 1500.0)
        self.assertTrue(sp_m1.skill_anti_air)

        # 校验 3 卡按实际部署递增（1人部署=+20%，200层上限+250%不会被1人白嫖拉满）+ 6卡高甲高抗真实伤害 + 整备区最右侧召唤
        kaz_6_specs = {u.name: u for u in env._build_buffed_combat_units()}
        left_res = env._build_buffed_combat_units(source_units=[UnitInst(spec=cat.operators["野鬃"], elite=False)])[0]
        right_res = env._build_buffed_combat_units(source_units=[UnitInst(spec=cat.operators["耀骑士临光"], elite=True)])[0]
        boss_tank = EnemyTemplate(
            key="test_kaz_boss", name="高甲高抗重骑", hp=80000.0, atk=12000.0, defense=5000.0, res=95.0,
            speed=0.45, interval=1.0, attack_range=0.0, arts=False, life_points=1, is_boss=True, weight=5,
        )
        # 确保砾放在上路红门后的第一格路径，且战斗时间足够高攻重骑抵达并击倒砾触发最右侧耀骑士临光召唤！
        upper_t = m10.tiles.get((int(m10.upper_route[1][0]), int(m10.upper_route[1][1]))) or route_t
        p_gravel = PlacedUnit(
            unit=kaz_6_specs["砾"], col=upper_t.col, row=upper_t.row, facing="right", is_high=False,
            attack_cells=frozenset({(upper_t.col, upper_t.row), (upper_t.col + 1, upper_t.row), (upper_t.col - 1, upper_t.row)}),
        )
        res_kaz = simulate_wave_combat(
            m10,
            (p_gravel,),
            (EnemySpawn(spawn_time=0.0, gate="upper", enemy=boss_tank),),
            kazimierz_layers=200,
            kazimierz_stage=2,
            kazimierz_bench_reserves=(left_res, right_res),
            rng_seed=42,
            max_time=25.0,
        )
        # 砾被高攻Boss击倒后，必须优先召唤整备区最右侧的耀骑士临光入场，部署次数递增并触发大量65%真伤！
        self.assertGreaterEqual(res_kaz.kazimierz_bench_summons, 1)
        self.assertIn("耀骑士临光", dict(res_kaz.bench_unit_deploys))
        self.assertGreaterEqual(res_kaz.kazimierz_deploys, 2)
        self.assertLess(res_kaz.kazimierz_peak_atk_bonus, 2.50)  # 证实非静态拉满 +250%
        self.assertGreater(res_kaz.kazimierz_true_dmg_total, 2000.0)

        # 2.8.01 焰尾 <休整期结束时> 整备区每人【卡西米尔】+2/精锐+4（整备区 4 人 -> 精锐焰尾 +16 层 -> 26）
        env.board = [
            UnitInst(spec=cat.operators["焰尾"], elite=True),
            UnitInst(spec=cat.operators["野鬃"], elite=False),
            UnitInst(spec=cat.operators["砾"], elite=False),
        ]
        env.bench = [UnitInst(spec=cat.operators["野鬃"], elite=False) for _ in range(4)]
        env.layers["卡西米尔"] = 10
        env._apply_stack_rules("rest", env._all_units(), {"卡西米尔"})
        self.assertEqual(env.layers["卡西米尔"], 26)

        # 3) 莱塔尼亚 3/6 核『一个小节』/『一个乐部』召唤、上限 10/20、乐部 +20 攻速与『莱塔尼亚小鼓』回技力 + 复奏首刷修正 + 艾雅法拉层数加速
        env_l = StrongholdRLEnv(data_dir=self.data_dir, seed=8202, focus_faction="莱塔尼亚")
        env_l.reset(seed=8202)
        env_l.in_strategy_pick = False
        env_l.board = [
            UnitInst(spec=cat.operators["地灵"], elite=False),
            UnitInst(spec=cat.operators["折光"], elite=False),
            UnitInst(spec=cat.operators["复奏"], elite=True),
            UnitInst(spec=cat.operators["车尔尼"], elite=True),
            UnitInst(spec=cat.operators["艾雅法拉"], elite=True, equips=[EquipInst(spec=cat.equipments["莱塔尼亚小鼓"], elite=True)]),
            UnitInst(spec=cat.operators["纯烬艾雅法拉"], elite=True),
        ]
        # 2.8.01 复奏：先用免费刷新再用本回合首次付费主动刷新，必须触发精锐复奏 +6 莱塔尼亚层数！
        env_l.layers["莱塔尼亚"] = 20
        env_l.money = 10
        env_l.free_refreshes = 1
        env_l.step(ACT_REFRESH)  # 免费刷新不触发复奏
        self.assertEqual(env_l.layers["莱塔尼亚"], 20)
        env_l.step(ACT_REFRESH)  # 首次付费主动刷新触发精锐复奏 +6
        self.assertEqual(env_l.layers["莱塔尼亚"], 26)

        # 艾雅法拉层数成长验证：莱塔尼亚+奥术每1层(精锐) +0.02/s 技力回复与 +1% 攻击力
        env_l.layers["莱塔尼亚"] = 100
        sp_eyja = {u.name: u for u in env_l._build_buffed_combat_units()}["艾雅法拉"]
        self.assertGreaterEqual(sp_eyja.periodic_skill_sp_rate, 2.95)

        # 3莱 vs 6莱召唤物实战验证：3莱只出小节(<=10, 无乐部)；6莱按(30+0.1*层)%升级乐部(<=20, 攻速>=20, 小鼓回技>0)
        swarm_e = EnemyTemplate(
            key="test_lei_mob", name="源石虫", hp=400.0, atk=10.0, defense=0.0, res=0.0,
            speed=0.4, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False, weight=1,
        )
        spawns_18 = tuple(EnemySpawn(spawn_time=0.5 * i, gate="upper", enemy=swarm_e) for i in range(18))
        p_eyja = PlacedUnit(
            unit=sp_eyja, col=high_t.col, row=high_t.row, facing="right", is_high=True,
            attack_cells=frozenset(m10.tiles.keys()),
        )
        res_l3 = simulate_wave_combat(m10, (p_eyja,), spawns_18, leithanien_layers=100, leithanien_stage=1, rng_seed=99, max_time=30.0)
        self.assertGreater(res_l3.leithanien_xiaojie_spawned, 0)
        self.assertEqual(res_l3.leithanien_yuebu_spawned, 0)
        self.assertLessEqual(res_l3.leithanien_peak_summons, 10)
        self.assertGreater(res_l3.drum_sp_restored, 0.0)

        res_l6 = simulate_wave_combat(m10, (p_eyja,), spawns_18, leithanien_layers=200, leithanien_stage=2, rng_seed=99, max_time=30.0)
        self.assertGreater(res_l6.leithanien_yuebu_spawned, 0)
        self.assertGreaterEqual(res_l6.leithanien_peak_aspd, 20.0)
        self.assertLessEqual(res_l6.leithanien_peak_summons, 20)

        # 4) 校验 Wave 10 (V6 2000轮冷启动：轻KL Dream-BC(0.5)->强 Warm-BC(1200×12)) 与 Wave 11 (V7 1227/56 2000轮) 编排命令
        w10 = btf.select_target_specs("10", "")
        self.assertEqual([s.slug for s in w10], ["big_kazimierz", "big_leithanien"])
        p10 = btf.parse_args(["--wave", "10", "--max-parallel", "2"])
        for sp10, exp_out in zip(w10, ("runs/v6_6_big_kazimierz", "runs/v6_6_big_leithanien")):
            c10 = btf.build_train_command(
                sp10, p10, mode="fresh", out_dir=(btf.ROOT_DIR / exp_out).resolve(),
                init_from_path=btf.resolve_init_from_for_spec(sp10, p10), co_scheduled=True,
            )
            self.assertNotIn("--enable-tile-placement", c10)
            self.assertIn(exp_out, c10)
            self.assertNotIn("--warm-bc-first", c10)
            self.assertEqual(c10[c10.index("--ppo-updates") + 1], "2000")
            self.assertEqual(c10[c10.index("--warm-bc-episodes") + 1], "1200")
            self.assertEqual(c10[c10.index("--warm-bc-epochs") + 1], "12")
            self.assertEqual(c10[c10.index("--warm-bc-lr") + 1], "0.00035")
            self.assertEqual(c10[c10.index("--dream-bc-episodes") + 1], "240")
            self.assertEqual(c10[c10.index("--dream-bc-epochs") + 1], "2")
            self.assertEqual(c10[c10.index("--dream-bc-kl-weight") + 1], "0.5")
        p10_wbf = btf.parse_args(["--factions", "big_kazimierz", "--warm-bc-first"])
        c10_wbf = btf.build_train_command(
            w10[0], p10_wbf, mode="fresh", out_dir=(btf.ROOT_DIR / "runs/v6_6_big_kazimierz").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(w10[0], p10_wbf), co_scheduled=False,
        )
        self.assertIn("--warm-bc-first", c10_wbf)

        w11 = btf.select_target_specs("11", "")
        self.assertEqual([s.slug for s in w11], ["kazimierz_v7_grid", "leithanien_v7_grid"])
        p11 = btf.parse_args(["--wave", "11", "--max-parallel", "2"])
        for sp11, exp_out in zip(w11, ("runs/v7_big_kazimierz_grid", "runs/v7_big_leithanien_grid")):
            c11 = btf.build_train_command(
                sp11, p11, mode="fresh", out_dir=(btf.ROOT_DIR / exp_out).resolve(),
                init_from_path=btf.resolve_init_from_for_spec(sp11, p11), co_scheduled=True,
            )
            self.assertIn("--enable-tile-placement", c11)
            self.assertNotIn("--warm-bc-first", c11)
            self.assertNotIn("--dream-bc-kl-weight", c11)
            self.assertIn(exp_out, c11)
            self.assertEqual(c11[c11.index("--ppo-updates") + 1], "2000")
            self.assertEqual(c11[c11.index("--warm-bc-episodes") + 1], "0")
            self.assertEqual(c11[c11.index("--dream-bc-episodes") + 1], "260")
            self.assertEqual(c11[c11.index("--env-workers") + 1], "9")

        # 5) 校验 #90 3核首阶 0 漏怪平滑过渡奖励 (+0.04 * stage2_focus_weight) 与 train.py 冷启动参数
        env_s3 = StrongholdRLEnv(data_dir=self.data_dir, seed=9001, focus_faction="卡西米尔", stage2_focus_weight=2.5)
        env_s3.reset(seed=9001)
        env_s3.in_strategy_pick = False
        env_s3.strategy_id = "band_sarkazb"
        env_s3.round_num = 1
        env_s3.money = 0
        weak_mob = EnemyTemplate(
            key="test_s3_mob", name="弱怪", hp=100.0, atk=1.0, defense=0.0, res=0.0,
            speed=0.2, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False, weight=1,
        )
        # 对比 2 卡西米尔 vs 3 卡西米尔在 0 漏怪下的回合奖励：精确包含 +0.04 * 2.5 = +0.10 阶梯增量（不含额外叠层干扰）
        def _eval_round_rew(ops_list: list[str]) -> float:
            e = StrongholdRLEnv(data_dir=self.data_dir, seed=9001, focus_faction="卡西米尔", stage2_focus_weight=2.5)
            e.reset(seed=9001)
            e.in_strategy_pick = False
            e.strategy_id = "band_sarkazb"
            e.round_num = 2
            e.money = 0
            e.board = [UnitInst(spec=e.catalog.operators[n], elite=True) for n in ops_list]
            e.bench = []
            # 预设满档突破标记防止首通突破奖励混入
            e._peak_cov_stages["卡西米尔"] = 2
            e.current_spawns = (EnemySpawn(spawn_time=0.0, gate="upper", enemy=weak_mob),)
            _, r_out, _, _, _ = e.step(ACT_END_BALANCED)
            return float(r_out)

        rew_2 = _eval_round_rew(["历阵锐枪芬", "远牙"])
        rew_3 = _eval_round_rew(["历阵锐枪芬", "远牙", "玛恩纳"])
        self.assertGreaterEqual(rew_3 - rew_2, 0.095)

        train_src = (Path(__file__).resolve().parent / "train.py").read_text(encoding="utf-8")
        self.assertIn("--dream-bc-kl-weight", train_src)
        self.assertIn("--warm-bc-first", train_src)
        self.assertIn("--upgrade-elite-gate", train_src)
        self.assertIn("--vf-warmup-updates", train_src)
        self.assertIn("kl_weight: float = 3.20", train_src)
        self.assertIn("if args.warm_bc_first:", train_src)

        # 6) 校验 #101 抗裸升本精锐门控（opt-in 默认关闭不影响 leithanien_v7_grid；开启时 L4>=1、L5>=2、L6>=3 精锐才发额外升本奖）
        from env import ACT_UPGRADE, HEALTHY_UPGRADE_REWARDS

        def _test_upgrade_reward(gate: bool, from_level: int, n_elites: int) -> float:
            e = StrongholdRLEnv(
                data_dir=self.data_dir,
                seed=10101,
                focus_faction="卡西米尔",
                stage2_focus_weight=1.8,
                upgrade_elite_gate=gate,
            )
            e.reset(seed=10101)
            e.in_strategy_pick = False
            e.level = from_level
            e.upgrade_cost = 1
            e.money = 10
            e.hp = e.max_hp
            op_names = ["野鬃", "砾", "历阵锐枪芬", "瑕光", "玛恩纳"]
            e.board = [UnitInst(spec=e.catalog.operators[op_names[i]], elite=(i < n_elites)) for i in range(4)]
            e.bench = []
            _, r_up, _, _, _ = e.step(ACT_UPGRADE)
            return float(r_up)

        # 默认关闭（gate=False）：即使 0 精锐裸升 L4/L5/L6 仍保持原行为，确保运行中的 leithanien_v7_grid 零改动
        self.assertAlmostEqual(_test_upgrade_reward(False, 3, 0), HEALTHY_UPGRADE_REWARDS[4] + 0.30 * 1.8, places=4)
        self.assertAlmostEqual(_test_upgrade_reward(False, 4, 1), HEALTHY_UPGRADE_REWARDS[5] + 0.45 * 1.8, places=4)
        self.assertAlmostEqual(_test_upgrade_reward(False, 5, 2), HEALTHY_UPGRADE_REWARDS[6] + 0.45 * 1.8, places=4)
        # 开启门控（gate=True）：未达标仅给基础健康升本分，达标才给额外 stage2_focus_weight 升本奖
        self.assertAlmostEqual(_test_upgrade_reward(True, 3, 0), HEALTHY_UPGRADE_REWARDS[4], places=4)
        self.assertAlmostEqual(_test_upgrade_reward(True, 3, 1), HEALTHY_UPGRADE_REWARDS[4] + 0.30 * 1.8, places=4)
        self.assertAlmostEqual(_test_upgrade_reward(True, 4, 1), HEALTHY_UPGRADE_REWARDS[5], places=4)
        self.assertAlmostEqual(_test_upgrade_reward(True, 4, 2), HEALTHY_UPGRADE_REWARDS[5] + 0.45 * 1.8, places=4)
        self.assertAlmostEqual(_test_upgrade_reward(True, 5, 2), HEALTHY_UPGRADE_REWARDS[6], places=4)
        self.assertAlmostEqual(_test_upgrade_reward(True, 5, 3), HEALTHY_UPGRADE_REWARDS[6] + 0.45 * 1.8, places=4)

        # 7) 校验 Wave 12 big_kazimierz_v3 独立配置与 kazimierz_v7_grid 优先继承 v3 底座
        w12 = btf.select_target_specs("big_kazimierz_v3", "")
        self.assertEqual([s.slug for s in w12], ["big_kazimierz_v3"])
        self.assertEqual([s.slug for s in btf.select_target_specs("12", "")], ["big_kazimierz_v3"])
        p12 = btf.parse_args(["--factions", "big_kazimierz_v3", "--max-parallel", "1"])
        c12 = btf.build_train_command(
            w12[0], p12, mode="fresh", out_dir=(btf.ROOT_DIR / "runs/v6_6_big_kazimierz_v3").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(w12[0], p12), co_scheduled=False,
        )
        self.assertNotIn("--enable-tile-placement", c12)
        self.assertIn("--upgrade-elite-gate", c12)
        self.assertEqual(c12[c12.index("--vf-warmup-updates") + 1], "12")
        self.assertEqual(c12[c12.index("--stage2-focus-weight") + 1], "1.8")
        self.assertEqual(c12[c12.index("--lr") + 1], "9e-05")
        self.assertEqual(c12[c12.index("--env-workers") + 1], "8")
        self.assertEqual(c12[c12.index("--out-dir") + 1], "runs/v6_6_big_kazimierz_v3")
        # 确认 leithanien_v7_grid 与 big_leithanien 不带 --upgrade-elite-gate / --vf-warmup-updates
        self.assertNotIn("--upgrade-elite-gate", c11)
        self.assertNotIn("--vf-warmup-updates", c11)
        # 确认 kazimierz_v7_grid 首选 init_from 为 v6_6_big_kazimierz_v3，次选兜底 v6_6_big_kazimierz
        self.assertEqual(
            btf.SPEC_BY_SLUG["kazimierz_v7_grid"].init_from_candidates,
            ("runs/v6_6_big_kazimierz_v3/checkpoints/best.pt", "runs/v6_6_big_kazimierz/checkpoints/best.pt"),
        )

    def test_v7_official_aegir_mechanics_and_pure_outcome_zero_bc(self) -> None:
        """校验 #121 100% 官方阿戈尔吞噬/6核前3复活/全10人特质/崇高牺牲/重刃转职、pure_outcome_reward 零塑形纯胜负、Wave 13 freeplay_v7_zero 与 0-BC 冒烟。"""
        import batch_train_factions as btf
        from combat_sim import EnemySpawn, EnemyTemplate, PlacedUnit, simulate_wave_combat
        from env import (
            ACT_BUY_START,
            ACT_END_BALANCED,
            ACT_EQUIP_DPS,
            ACT_PLACE_START,
            ACT_SELL_START,
            ACT_UPGRADE,
            BOARD_COLS,
            NUM_STRATEGIES,
            STRAT_META,
            V7_OBS_DIM,
            ShopCard,
            EquipInst,
            UnitInst,
        )

        # 1) 维度与 15 被动策略完全兼容（绝不破坏已有 18 个 ONNX 模型）+ band_clementia 注册校验
        self.assertEqual(OBS_DIM, 879)
        self.assertEqual(V7_OBS_DIM, 1227)
        self.assertEqual(NUM_STRATEGIES, 15)
        self.assertIn("band_clementia", STRAT_META)
        self.assertEqual(STRAT_META["band_clementia"][0], -1)

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=12101, focus_faction="阿戈尔")
        env.reset(seed=12101)
        env.in_strategy_pick = False
        cat = env.catalog
        self.assertEqual(len(cat.strategies), 15)
        m10 = cat.maps["m10"]

        # 2) 阿戈尔重刃：单穿绝不转职，仅同穿变形同构体才获得【阿戈尔】盟约
        u_test_ag = UnitInst(spec=cat.operators["摆渡人"], elite=True, equips=[EquipInst(spec=cat.equipments["阿戈尔重刃"], elite=False)])
        self.assertNotIn("阿戈尔", u_test_ag.effective_covenants())
        u_test_ag.equips.append(EquipInst(spec=cat.equipments["变形同构体"], elite=False))
        self.assertIn("阿戈尔", u_test_ag.effective_covenants())

        # 3) 3 阿戈尔战斗开始真实空间吞噬（5000物伤 + 继承基础攻/阻挡 + 按被吞噬者等阶叠层 + 更靠左和靠上优先）& 6 阿戈尔前3名首次被击倒立刻复活 + 归溟幽灵鲨8格回技力 + 崇高牺牲！
        env.strategy_id = "band_clementia"
        env.board = [
            UnitInst(spec=cat.operators["幽灵鲨"], elite=True),
            UnitInst(spec=cat.operators["安哲拉"], elite=False),
            UnitInst(spec=cat.operators["斯卡蒂"], elite=True),
            UnitInst(spec=cat.operators["深巡"], elite=True),
            UnitInst(spec=cat.operators["归溟幽灵鲨"], elite=True),
            UnitInst(spec=cat.operators["乌尔比安"], elite=True),
        ]
        env.bench = []
        env.layers["阿戈尔"] = 60
        ag_specs = {u.name: u for u in env._build_buffed_combat_units()}
        self.assertTrue(ag_specs["乌尔比安"].is_aegir)
        self.assertTrue(ag_specs["幽灵鲨"].skill_unkillable)
        self.assertEqual(ag_specs["归溟幽灵鲨"].aegir_death_sp_8adj, 10.0)
        self.assertEqual(ag_specs["深巡"].aegir_deploy_aspd_div, 10)
        self.assertEqual(ag_specs["乌尔比安"].aegir_deploy_atk_div, 10)

        # 链式摆放验证：乌尔比安(1,1)->面向右吞噬(2,1)安哲拉(低血T2，被5000物伤秒杀后触发6阿戈尔立刻复活！)；归溟幽灵鲨(2,2)->面向右吞噬(3,2)脆皮；并验证归溟幽灵鲨被击倒给周围8格阿戈尔回技力
        full_cells = frozenset(m10.tiles.keys())
        p_ulp = PlacedUnit(ag_specs["乌尔比安"], col=1, row=1, facing="right", is_high=False, attack_cells=full_cells)
        p_ang = PlacedUnit(ag_specs["安哲拉"], col=2, row=1, facing="right", is_high=False, attack_cells=full_cells)
        p_sp2 = PlacedUnit(ag_specs["归溟幽灵鲨"], col=1, row=2, facing="right", is_high=False, attack_cells=full_cells)
        p_skd = PlacedUnit(ag_specs["斯卡蒂"], col=2, row=2, facing="right", is_high=False, attack_cells=full_cells)
        killer_en = EnemyTemplate(
            key="ag_killer", name="深海重锤手", hp=20000.0, atk=9000.0, defense=200.0, res=0.0,
            speed=0.5, interval=0.8, attack_range=3.0, arts=False, life_points=1, is_boss=False, weight=3,
        )
        res_ag = simulate_wave_combat(
            m10,
            (p_ulp, p_ang, p_sp2, p_skd),
            (EnemySpawn(0.0, "upper", killer_en),),
            aegir_layers=60,
            aegir_stage=2,
            rng_seed=121,
            max_time=12.0,
        )
        # 乌尔比安吞安哲拉(T2) + 归溟幽灵鲨吞斯卡蒂(T3) => 至少 2 次吞噬、等阶叠层 >= 5、安哲拉被吞噬致死后立刻触发 6 阿戈尔满血复活！
        self.assertEqual(res_ag.aegir_devour_count, 2)
        self.assertEqual(res_ag.aegir_devour_layers, 5)
        self.assertGreaterEqual(res_ag.aegir_revives, 1)
        self.assertLessEqual(res_ag.aegir_revives, 3)
        self.assertIn(2, res_ag.aegir_knockdown_tiers)

        # 验证 6 阿戈尔最多仅复活 3 名（4 名低血阿戈尔被高攻秒杀 -> aegir_revives 严格等于 3）
        fragile_ag = [
            CombatUnitSpec(
                name=f"脆皮阿戈尔{i}", tier=2, elite=False, is_melee=False, is_healer=False, is_arts=False,
                atk=50.0, hp=500.0, defense=0.0, res=0.0, interval=1.0, aspd=100.0, block=1,
                skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=(),
                priority_score=10.0, is_aegir=True, aegir_base_atk=50.0, aegir_base_block=1,
            )
            for i in range(4)
        ]
        p_4frag = tuple(
            PlacedUnit(fragile_ag[i], col=i, row=0, facing="right", is_high=False, attack_cells=frozenset())
            for i in range(4)
        )
        one_shot_en = EnemyTemplate(
            key="ag_4shot", name="秒杀测试怪", hp=999999.0, atk=99999.0, defense=0.0, res=0.0,
            speed=0.05, interval=0.5, attack_range=10.0, arts=False, life_points=1, is_boss=False,
        )
        res_cap3 = simulate_wave_combat(m10, p_4frag, (EnemySpawn(0.0, "upper", one_shot_en),), aegir_layers=50, aegir_stage=2, max_time=10.0)
        self.assertEqual(res_cap3.aegir_revives, 3)

        # 验证 band_clementia（崇高牺牲）与吞噬叠层在 env 战后真实落袋至 self.layers["阿戈尔"]
        env_cl = StrongholdRLEnv(data_dir=self.data_dir, seed=12102, focus_faction="阿戈尔", enable_tile_placement=True, pure_outcome_reward=True)
        env_cl.reset(seed=12102)
        env_cl.in_strategy_pick = False
        env_cl.strategy_id = "band_clementia"
        env_cl.round_num = 3
        env_cl.board = [
            UnitInst(spec=cat.operators["乌尔比安"], elite=True),
            UnitInst(spec=cat.operators["安哲拉"], elite=False),
            UnitInst(spec=cat.operators["幽灵鲨"], elite=False),
        ]
        env_cl.bench = []
        env_cl.layers["阿戈尔"] = 10
        weak_m = EnemyTemplate(key="ag_w", name="小怪", hp=100.0, atk=1.0, defense=0.0, res=0.0, speed=0.2, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False)
        env_cl.current_spawns = (EnemySpawn(0.0, "upper", weak_m),)
        # 进入 V7 摆位并手动把乌尔比安放到 (1,1)、安哲拉放到其身前格 (2,1) 触发吞噬！
        env_cl.step(ACT_END_BALANCED)
        # 逐格把所有待摆干员放上去，保证至少有一对左右相邻
        placed_coords = [(1, 1), (2, 1), (3, 1)]
        ci = 0
        while env_cl.in_placement_phase:
            c_t, r_t = placed_coords[ci % len(placed_coords)]
            ci += 1
            act_p = ACT_PLACE_START + r_t * BOARD_COLS + c_t
            if not env_cl.action_mask()[act_p]:
                act_p = int(np.flatnonzero(env_cl.action_mask())[0])
            env_cl.step(act_p)
        # 战后应保留至少 1 次真实吞噬且阿戈尔层数显著增长（含吞噬等阶层 + 崇高牺牲/幽灵鲨/安哲拉）
        self.assertGreaterEqual(env_cl.last_combat.aegir_devour_count, 1)
        self.assertGreater(env_cl.layers["阿戈尔"], 12)

        # 4) 校验 --pure-outcome-reward：一切中间动作奖励严格为 0.0，波次完防/漏怪/阵亡/通关严格按纯胜负公式！
        env_po = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=12103,
            focus_faction=None,
            stage2_focus_weight=0.0,
            enable_tile_placement=True,
            pure_outcome_reward=True,
        )
        env_po.reset(seed=12103)
        # 第 0 步选策略 -> 奖励严格 0.0
        _, r_st, _, _, _ = env_po.step(ACT_PICK_STRAT_START)
        self.assertEqual(r_st, 0.0)
        # 买牌三合一精锐 + 升本 + 穿装 + 卖牌 -> 全部奖励严格 0.0！
        op_g = env_po.catalog.operators["幽灵鲨"]
        eq_h = env_po.catalog.equipments["维式重锤"]
        env_po.money = 30
        env_po.board = [UnitInst(spec=op_g, elite=False), UnitInst(spec=op_g, elite=False)]
        env_po.bench = [UnitInst(spec=env_po.catalog.operators["野鬃"], elite=False)]
        env_po.shop = [
            ShopCard(slot=0, kind="operator", name=op_g.name, tier=1, price=2, op_spec=op_g),
            ShopCard(slot=1, kind="equipment", name=eq_h.name, tier=1, price=1, eq_spec=eq_h),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(2, 6)]
        _, r_merge, _, _, _ = env_po.step(ACT_BUY_START + 0)
        self.assertEqual(r_merge, 0.0)
        if env_po.in_promo_shop:
            _, r_pr, _, _, _ = env_po.step(int(np.flatnonzero(env_po.action_mask())[0]))
            self.assertEqual(r_pr, 0.0)
        _, r_eqb, _, _, _ = env_po.step(ACT_BUY_START + 1)
        self.assertEqual(r_eqb, 0.0)
        _, r_eqw, _, _, _ = env_po.step(ACT_EQUIP_DPS)
        self.assertEqual(r_eqw, 0.0)
        _, r_up, _, _, _ = env_po.step(ACT_UPGRADE)
        self.assertEqual(r_up, 0.0)
        if env_po.bench:
            _, r_sell, _, _, _ = env_po.step(ACT_SELL_START + 0)
            self.assertEqual(r_sell, 0.0)

        # 验证无人工惩罚 V7 重装踩封锁格 + 远程上高台生态统计 + R10 完防纯胜负奖：
        m_sealed = next(mp for mp in env_po.catalog.maps.values() if mp.ground_safe_tiles and mp.ground_route_tiles and mp.high_tiles)
        env_po.map_data = m_sealed
        env_po.strategy_id = "band_sarkazb"
        env_po.round_num = 10
        env_po.money = 5  # 故意留 5 废钱验证无废钱惩罚！
        env_po.board = [
            UnitInst(spec=env_po.catalog.operators["角峰"], elite=True),
            UnitInst(spec=env_po.catalog.operators["远牙"], elite=True),
        ]
        env_po.bench = []
        env_po.current_spawns = (EnemySpawn(0.0, "upper", weak_m),)
        env_po.step(ACT_END_BALANCED)
        st_tile = m_sealed.ground_safe_tiles[0]
        hi_tile = m_sealed.high_tiles[0]
        # 第 1 个待摆是重装角峰 -> 故意点封锁格，奖励严格 0.0（无 -0.12 惩罚）且不被护栏拉回！
        _, r_p1, _, _, _ = env_po.step(ACT_PLACE_START + st_tile.row * BOARD_COLS + st_tile.col)
        self.assertEqual(r_p1, 0.0)
        # 第 2 个待摆是远程远牙 -> 放高台完防结算，R10 纯完防奖励严格 = 1.0 + 0.08 * (10 - 8) = 1.16！
        _, r_wave_hold, _, _, info_po = env_po.step(ACT_PLACE_START + hi_tile.row * BOARD_COLS + hi_tile.col)
        # 若远牙射程碰巧未覆盖上路导致漏怪，再精确断言两种分支公式皆 100% 匹配纯胜负公式！
        if env_po.last_combat.hp_damage <= 0:
            self.assertAlmostEqual(r_wave_hold, 1.16, places=4)
        else:
            kr = env_po.last_combat.killed / max(1, env_po.last_combat.total_enemies)
            self.assertAlmostEqual(r_wave_hold, 0.35 * kr - 0.25 * env_po.last_combat.hp_damage, places=4)
        self.assertGreaterEqual(info_po["defender_sealed"], 1)
        self.assertEqual(info_po["defender_placements"], info_po["defender_sealed"])
        self.assertGreaterEqual(info_po["ranged_high"], 1)

        # R15 通关胜利奖励：+1.0 + 0.08*(15-8) + 20.0 + 0.35*hp
        env_po.round_num = 15
        env_po.hp = 20
        env_po.money = 9
        env_po.board = [UnitInst(spec=env_po.catalog.operators["乌尔比安"], elite=True)]
        env_po.bench = []
        env_po.current_spawns = (EnemySpawn(0.0, "upper", weak_m),)
        env_po.step(ACT_END_BALANCED)
        u_route_c, u_route_r = int(m_sealed.upper_route[1][0]), int(m_sealed.upper_route[1][1])
        rt_tile = m_sealed.tiles.get((u_route_c, u_route_r)) or m_sealed.ground_route_tiles[0]
        _, r_win, done_win, _, info_win = env_po.step(ACT_PLACE_START + rt_tile.row * BOARD_COLS + rt_tile.col)
        self.assertTrue(done_win)
        self.assertTrue(info_win["cleared"])
        self.assertAlmostEqual(r_win, 1.0 + 0.08 * 7 + 20.0 + 0.35 * 20, places=4)

        # 验证阵亡出局惩罚：hp<=0 时精确扣 -8.0！
        env_die = StrongholdRLEnv(data_dir=self.data_dir, seed=12104, enable_tile_placement=False, pure_outcome_reward=True)
        env_die.reset(seed=12104)
        env_die.in_strategy_pick = False
        env_die.strategy_id = "band_sarkazb"
        env_die.hp = 1
        env_die.board = []
        env_die.bench = []
        env_die.current_spawns = (EnemySpawn(0.0, "upper", weak_m),)
        _, r_die, done_die, _, info_die = env_die.step(ACT_END_BALANCED)
        self.assertTrue(done_die)
        self.assertFalse(info_die["cleared"])
        self.assertAlmostEqual(r_die, 0.35 * 0.0 - 0.25 * 1 - 8.0, places=4)

        # 5) 校验 Wave 13 freeplay_v7_zero 命令生成（0-BC / 0-Dream / 无 --init-from / 无 --focus-faction / --pure-outcome-reward / --enable-tile-placement / 3000 轮）
        w13 = btf.select_target_specs("13", "")
        self.assertEqual([s.slug for s in w13], ["freeplay_v7_zero"])
        self.assertEqual([s.slug for s in btf.select_target_specs("freeplay_v7_zero", "")], ["freeplay_v7_zero"])
        p13 = btf.parse_args(["--factions", "freeplay_v7_zero", "--max-parallel", "1"])
        c13 = btf.build_train_command(
            w13[0],
            p13,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / "runs/v7_freeplay_zero_10fac").resolve(),
            init_from_path=btf.resolve_init_from_for_spec(w13[0], p13),
            co_scheduled=False,
        )
        self.assertIn("--enable-tile-placement", c13)
        self.assertIn("--pure-outcome-reward", c13)
        self.assertNotIn("--init-from", c13)
        self.assertNotIn("--focus-faction", c13)
        self.assertNotIn("--allowed-strategies", c13)
        self.assertEqual(c13[c13.index("--bc-episodes") + 1], "0")
        self.assertEqual(c13[c13.index("--warm-bc-episodes") + 1], "0")
        self.assertEqual(c13[c13.index("--dream-bc-episodes") + 1], "0")
        self.assertEqual(c13[c13.index("--stage2-focus-weight") + 1], "0.0")
        self.assertEqual(c13[c13.index("--ppo-updates") + 1], "3000")
        self.assertEqual(c13[c13.index("--eval-interval") + 1], "100")
        self.assertEqual(c13[c13.index("--env-workers") + 1], "12")
        self.assertEqual(c13[c13.index("--lr") + 1], "0.00025")
        self.assertEqual(c13[c13.index("--out-dir") + 1], "runs/v7_freeplay_zero_10fac")

        # 6) 10 阵营全开（含阿戈尔/炎/维多利亚/伊比利亚/叙拉古）V7 纯胜负随机滚动 10 局零崩溃压力测试
        env_10 = StrongholdRLEnv(data_dir=self.data_dir, seed=12199, enable_tile_placement=True, pure_outcome_reward=True)
        seen_aegir_open = False
        for ep_i in range(12):
            obs_e, inf_e = env_10.reset(seed=12199 + ep_i)
            self.assertEqual(obs_e.shape, (V7_OBS_DIM,))
            if "阿戈尔" not in env_10.banned_core:
                seen_aegir_open = True
            done_e = False
            steps_e = 0
            while not done_e and steps_e < 600:
                valid_a = np.flatnonzero(inf_e["action_mask"])
                a_pick = int(valid_a[steps_e % len(valid_a)])
                obs_e, rew_e, done_e, _, inf_e = env_10.step(a_pick)
                self.assertTrue(np.isfinite(rew_e))
                steps_e += 1
        self.assertTrue(seen_aegir_open)

    def test_v7_nowaste_gold_penalty_anti_cheat_freeze_and_wave14(self) -> None:
        """校验 #131 严惩余钱(-min(4.0,0.35*wasted))、全15回合含R15、防作弊锁核心卡免罚4条件与 Wave 14 五大 V7 精修配置。"""
        import batch_train_factions as btf
        from env import GameCatalog, ShopCard, UnitInst

        weak_m = EnemyTemplate(
            key="test_nowaste_weak", name="测试弱怪", hp=120.0, atk=10.0, defense=0.0, res=0.0,
            speed=0.45, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )

        def _make_focus_env(
            focus: str | None = "萨尔贡",
            *,
            strategy_id: str = "band_sarkazb",
            round_num: int = 5,
            money: int = 4,
            pure_outcome: bool = False,
            greedy_stack: bool = False,
            shop_cards: list[ShopCard] | None = None,
            board_units: list[UnitInst] | None = None,
            frozen: bool = False,
            level: int = 3,
            paid_refreshes: int = 0,
        ) -> StrongholdRLEnv:
            e = StrongholdRLEnv(
                data_dir=self.data_dir,
                seed=13101,
                focus_faction=focus,
                stage2_focus_weight=2.5 if focus else 0.0,
                enable_tile_placement=False,
                pure_outcome_reward=pure_outcome,
                greedy_stack_mode=greedy_stack,
            )
            e.reset(seed=13101)
            e.in_strategy_pick = False
            e.strategy_id = strategy_id
            e.round_num = round_num
            e.level = level
            e.hp = 20
            e.money = money
            e.frozen = frozen
            e.paid_refreshes_this_round = paid_refreshes
            e.free_refreshes = 0
            e.board = list(board_units) if board_units is not None else [
                UnitInst(spec=e.catalog.operators["乌尔比安"], elite=True)
            ]
            e.bench = []
            e.current_spawns = (EnemySpawn(0.0, "upper", weak_m),)
            if shop_cards is not None:
                e.shop = list(shop_cards)
            return e

        cat = GameCatalog(self.data_dir)
        op_sargon_5 = next(o for o in cat.operators.values() if (not o.is_diy) and "萨尔贡" in o.core_covenants and o.tier >= 5)
        op_other_5 = next(o for o in cat.operators.values() if (not o.is_diy) and "萨尔贡" not in o.core_covenants and "调和" not in o.all_covenants and o.tier >= 5)
        op_tiaohe_6 = cat.operators["魔王"]
        op_kjerag_5 = next(o for o in cat.operators.values() if (not o.is_diy) and "谢拉格" in o.core_covenants and o.tier >= 5)
        eq_5 = next(e for e in cat.equipments.values() if e.tier >= 4)

        empty_tail = [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        sargon_card_5 = [ShopCard(slot=0, kind="operator", name=op_sargon_5.name, tier=op_sargon_5.tier, price=5, op_spec=op_sargon_5)] + empty_tail
        other_card_5 = [ShopCard(slot=0, kind="operator", name=op_other_5.name, tier=op_other_5.tier, price=5, op_spec=op_other_5)] + empty_tail
        tiaohe_card_6 = [ShopCard(slot=0, kind="operator", name=op_tiaohe_6.name, tier=6, price=6, op_spec=op_tiaohe_6)] + empty_tail
        eq_card_5 = [ShopCard(slot=0, kind="equipment", name=eq_5.name, tier=eq_5.tier, price=5, eq_spec=eq_5)] + empty_tail

        # 1) 未锁店废金重罚（含上限 4.00 与 R15 决战波照罚）
        e0 = _make_focus_env(money=0, shop_cards=sargon_card_5, frozen=False)
        _, r_zero, _, _, inf0 = e0.step(ACT_END_BALANCED)
        self.assertEqual(inf0["gold_wasted"], 0)

        e4 = _make_focus_env(money=4, shop_cards=sargon_card_5, frozen=False)
        _, r_w4, _, _, inf4 = e4.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_w4, 0.35 * 4, places=4)
        self.assertEqual(inf4["gold_wasted"], 4)
        self.assertEqual(inf4["frozen_exempt_gold"], 0)
        self.assertEqual(inf4["frozen_exempt_rounds"], 0)

        e15g = _make_focus_env(money=15, shop_cards=sargon_card_5, frozen=False)
        _, r_w15g, _, _, inf15g = e15g.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_w15g, 4.00, places=4)
        self.assertEqual(inf15g["gold_wasted"], 15)

        # R15 未锁店与锁店均照罚（防作弊③：R15 锁店绝不免罚！）
        e_r15_0 = _make_focus_env(round_num=15, money=0, shop_cards=sargon_card_5, frozen=False)
        _, r_r15_0, done15, _, _ = e_r15_0.step(ACT_END_BALANCED)
        self.assertTrue(done15)
        e_r15_unfrozen = _make_focus_env(round_num=15, money=4, shop_cards=sargon_card_5, frozen=False)
        _, r_r15_uf, _, _, inf_r15_uf = e_r15_unfrozen.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_r15_0 - r_r15_uf, 0.35 * 4, places=4)
        self.assertEqual(inf_r15_uf["gold_wasted"], 4)

        e_r15_frozen = _make_focus_env(round_num=15, money=4, shop_cards=sargon_card_5, frozen=True)
        self.assertFalse(e_r15_frozen._has_frozen_unaffordable_core_card())
        _, r_r15_fr, _, _, inf_r15_fr = e_r15_frozen.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_r15_0 - r_r15_fr, 0.35 * 4, places=4)
        self.assertEqual(inf_r15_fr["gold_wasted"], 4)
        self.assertEqual(inf_r15_fr["frozen_exempt_gold"], 0)

        # 2) 合法「锁核心卡免罚」（R1-R14 + frozen + 未购非精锐核心卡 + 买不起）：0 惩罚且记入 frozen_exempt_gold，不计入 gold_wasted！
        e_ok = _make_focus_env(money=4, shop_cards=sargon_card_5, frozen=True)
        self.assertTrue(e_ok._has_frozen_unaffordable_core_card())
        _, r_ok, _, _, inf_ok = e_ok.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_ok, 0.0, places=4)
        self.assertEqual(inf_ok["gold_wasted"], 0)
        self.assertEqual(inf_ok["frozen_exempt_gold"], 4)
        self.assertEqual(inf_ok["frozen_exempt_rounds"], 1)

        # 合法情形补充：核心未满 6 人锁买不起的调和卡（魔王）-> 免罚；核心已满 6 人再锁调和 -> 照罚！
        e_th_need = _make_focus_env(money=4, shop_cards=tiaohe_card_6, frozen=True)
        self.assertTrue(e_th_need._has_frozen_unaffordable_core_card())
        sargon_6_ops = [o for o in cat.operators.values() if (not o.is_diy) and "萨尔贡" in o.core_covenants][:6]
        e_th_full = _make_focus_env(
            money=4, shop_cards=tiaohe_card_6, frozen=True,
            board_units=[UnitInst(spec=o, elite=False) for o in sargon_6_ops],
        )
        self.assertFalse(e_th_full._has_frozen_unaffordable_core_card())

        # 合法情形补充：专精模式持有 >=1 张非精锐 tier>=4 大核对子锁买不起的同名卡 -> 免罚！
        e_pair4 = _make_focus_env(
            money=4, shop_cards=other_card_5, frozen=True,
            board_units=[UnitInst(spec=cat.operators["乌尔比安"], elite=True), UnitInst(spec=op_other_5, elite=False)],
        )
        self.assertTrue(e_pair4._has_frozen_unaffordable_core_card())

        # 合法情形补充：通才模式锁当前场上最高核心盟约买不起的卡 -> 免罚；锁无关阵营卡 -> 照罚！
        e_gen_ok = _make_focus_env(
            focus=None, money=4, shop_cards=sargon_card_5, frozen=True,
            board_units=[UnitInst(spec=sargon_6_ops[0], elite=False), UnitInst(spec=sargon_6_ops[1], elite=False)],
        )
        self.assertTrue(e_gen_ok._has_frozen_unaffordable_core_card())
        e_gen_bad = _make_focus_env(
            focus=None, money=4, shop_cards=other_card_5, frozen=True,
            board_units=[UnitInst(spec=cat.operators["佩佩"], elite=False)],
        )
        self.assertFalse(e_gen_bad._has_frozen_unaffordable_core_card())

        # 3) 防作弊①：手里钱够买（eff_price <= money）却故意锁店 -> 绝不免罚，照扣无误！
        e_cheat_afford = _make_focus_env(money=5, shop_cards=sargon_card_5, frozen=True)
        self.assertFalse(e_cheat_afford._has_frozen_unaffordable_core_card())
        _, r_ca, _, _, inf_ca = e_cheat_afford.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_ca, 0.35 * 5, places=4)
        self.assertEqual(inf_ca["gold_wasted"], 5)

        # 防作弊①进阶：band_kjerag 首张谢拉格折后仅 1 金，手里 2 金明明买得起却锁店 -> 绝不免罚！
        kj_card_5 = [ShopCard(slot=0, kind="operator", name=op_kjerag_5.name, tier=op_kjerag_5.tier, price=5, op_spec=op_kjerag_5)] + empty_tail
        e_cheat_disc = _make_focus_env(focus="谢拉格", strategy_id="band_kjerag", money=2, shop_cards=kj_card_5, frozen=True)
        self.assertEqual(e_cheat_disc._effective_card_price(kj_card_5[0]), 1)
        self.assertFalse(e_cheat_disc._has_frozen_unaffordable_core_card())

        # 4) 防作弊②：锁非核心卡 / 锁已拥有精锐成品的本家核心卡 / 锁装备卡 -> 绝不免罚！
        e_cheat_noncore = _make_focus_env(money=4, shop_cards=other_card_5, frozen=True)
        self.assertFalse(e_cheat_noncore._has_frozen_unaffordable_core_card())
        _, r_nc, _, _, _ = e_cheat_noncore.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_nc, 0.35 * 4, places=4)

        e_cheat_elite = _make_focus_env(
            money=4, shop_cards=sargon_card_5, frozen=True,
            board_units=[UnitInst(spec=cat.operators["乌尔比安"], elite=True), UnitInst(spec=op_sargon_5, elite=True)],
        )
        self.assertFalse(e_cheat_elite._has_frozen_unaffordable_core_card())

        e_cheat_eq = _make_focus_env(money=4, shop_cards=eq_card_5, frozen=True)
        self.assertFalse(e_cheat_eq._has_frozen_unaffordable_core_card())

        # 5) 利滚利（band_cannot，V3_1_1）：非终局回合余钱全额无上限结转（仅利息封顶 +1），不产生废金惩罚！
        e_cn_5 = _make_focus_env(strategy_id="band_cannot", money=5, shop_cards=sargon_card_5, frozen=False)
        _, r_cn5, _, _, inf_cn5 = e_cn_5.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_cn5, 0.0, places=4)
        self.assertEqual(inf_cn5["gold_wasted"], 0)

        e_cn_7 = _make_focus_env(strategy_id="band_cannot", money=7, shop_cards=sargon_card_5, frozen=False)
        _, r_cn7, _, _, inf_cn7 = e_cn_7.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_cn7, 0.0, places=4)
        self.assertEqual(inf_cn7["gold_wasted"], 0)

        # 6) 无任何合法花钱路径（6本 + 12次付费刷新用满 + 0免费刷新 + 买不起商店卡）-> 不施加无解死罚！
        e_dead = _make_focus_env(money=3, level=6, paid_refreshes=12, shop_cards=sargon_card_5, frozen=False)
        self.assertFalse(e_dead._has_legal_gold_spend_path())
        _, r_dead, _, _, _ = e_dead.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_zero - r_dead, 0.0, places=4)

        # 7) --pure-outcome-reward 与 greedy_stack_mode 均严格保持 0 余钱惩罚！
        e_po_0 = _make_focus_env(focus=None, money=0, pure_outcome=True, shop_cards=sargon_card_5, frozen=False)
        _, r_po0, _, _, _ = e_po_0.step(ACT_END_BALANCED)
        e_po_9 = _make_focus_env(focus=None, money=9, pure_outcome=True, shop_cards=sargon_card_5, frozen=False)
        _, r_po9, _, _, _ = e_po_9.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_po0, r_po9, places=5)

        e_gs_0 = _make_focus_env(money=0, greedy_stack=True, shop_cards=sargon_card_5, frozen=False)
        _, r_gs0, _, _, _ = e_gs_0.step(ACT_END_BALANCED)
        e_gs_9 = _make_focus_env(money=9, greedy_stack=True, shop_cards=sargon_card_5, frozen=False)
        _, r_gs9, _, _, _ = e_gs_9.step(ACT_END_BALANCED)
        self.assertAlmostEqual(r_gs0, r_gs9, places=5)

        # 8) 校验 Wave 14 五大 V7 逐格无废金精修配置与命令生成
        w14 = btf.select_target_specs("14", "")
        self.assertEqual(
            [s.slug for s in w14],
            ["sargon_v7_nowaste", "kjerag_v7_nowaste", "ursus_v7_nowaste", "kazimierz_v7_nowaste", "leithanien_v7_nowaste"],
        )
        self.assertEqual([s.slug for s in btf.select_target_specs("v7_nowaste", "")], [s.slug for s in w14])
        p14 = btf.parse_args(["--wave", "14", "--max-parallel", "2"])
        expected_inits = {
            "sargon_v7_nowaste": "runs/v7_big_sargon_grid/checkpoints/best.pt",
            "kjerag_v7_nowaste": "runs/v7_big_kjerag_grid/checkpoints/best.pt",
            "ursus_v7_nowaste": "runs/v7_big_ursus_grid/checkpoints/best.pt",
            "kazimierz_v7_nowaste": "runs/v7_big_kazimierz_grid/checkpoints/best.pt",
            "leithanien_v7_nowaste": "runs/v7_big_leithanien_grid/checkpoints/best.pt",
        }
        expected_outs = {
            "sargon_v7_nowaste": "runs/v7_big_sargon_nowaste",
            "kjerag_v7_nowaste": "runs/v7_big_kjerag_nowaste",
            "ursus_v7_nowaste": "runs/v7_big_ursus_nowaste",
            "kazimierz_v7_nowaste": "runs/v7_big_kazimierz_nowaste",
            "leithanien_v7_nowaste": "runs/v7_big_leithanien_nowaste",
        }
        for sp in w14:
            self.assertTrue(sp.enable_tile_placement)
            self.assertEqual(sp.init_from_candidates, (expected_inits[sp.slug],))
            self.assertEqual(sp.out_dir_name, expected_outs[sp.slug])
            cmd14 = btf.build_train_command(
                sp,
                p14,
                mode="fresh",
                out_dir=(btf.ROOT_DIR / expected_outs[sp.slug]).resolve(),
                init_from_path=(btf.ROOT_DIR / expected_inits[sp.slug]).resolve(),
                co_scheduled=True,
            )
            self.assertIn("--enable-tile-placement", cmd14)
            self.assertIn("--init-from", cmd14)
            self.assertNotIn("--pure-outcome-reward", cmd14)
            self.assertEqual(cmd14[cmd14.index("--vf-warmup-updates") + 1], "12")
            self.assertEqual(cmd14[cmd14.index("--lr") + 1], "6e-05")
            self.assertEqual(cmd14[cmd14.index("--ppo-updates") + 1], "400")
            self.assertEqual(cmd14[cmd14.index("--eval-interval") + 1], "40")
            self.assertEqual(cmd14[cmd14.index("--stage2-focus-weight") + 1], "2.5")
            self.assertEqual(cmd14[cmd14.index("--warm-bc-episodes") + 1], "0")
            self.assertEqual(cmd14[cmd14.index("--dream-bc-episodes") + 1], "0")
            self.assertEqual(cmd14[cmd14.index("--env-workers") + 1], "9")
            self.assertEqual(cmd14[cmd14.index("--out-dir") + 1], expected_outs[sp.slug])

    def test_goal_bugfix_regressions_combat_and_env(self) -> None:
        """全面回归校验 Step 4 修复的战斗仿真引擎与环境规则缺陷。"""
        from env import (
            ACT_BUY_START,
            ACT_END_BALANCED,
            ACT_PICK_STRAT_START,
            EQUIP_BAG_CAPACITY,
            NON_ELITE_EQUIPS,
            EquipInst,
            ShopCard,
            UnitInst,
        )

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=202601)
        env.reset(seed=202601)
        env.step(ACT_PICK_STRAT_START)
        cat = env.catalog
        m = cat.maps["m10"]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        full_cells = frozenset((c, r) for c in range(-1, 8) for r in range(0, 4))

        # 1) 专属/不可用条目隔离：Pith（优等生）、暴躁铁皮绝不混入常规按阶商店池；天马套件属于 NON_ELITE_EQUIPS
        all_tier_ops = {op.name for tier_ops in cat.ops_by_tier.values() for op in tier_ops}
        self.assertNotIn("Pith（优等生）", all_tier_ops)
        self.assertNotIn("暴躁铁皮", all_tier_ops)
        self.assertIn("天马之盔", NON_ELITE_EQUIPS)
        self.assertIn("天马之枪", NON_ELITE_EQUIPS)
        self.assertIn("天马之耀", NON_ELITE_EQUIPS)

        # 2) 天马之盔 + 天马之枪在装备袋满格时依然允许买下原地合成为天马之耀，且白铁不得把 NON_ELITE_EQUIPS 升精锐
        eq_helm = cat.equipments["天马之盔"]
        eq_lance = cat.equipments["天马之枪"]
        eq_glory = cat.equipments["天马之耀"]
        eq_filler = cat.equipments["维式重锤"]
        env.equip_bag = [EquipInst(spec=eq_helm, elite=False)] + [
            EquipInst(spec=eq_filler, elite=False) for _ in range(EQUIP_BAG_CAPACITY - 1)
        ]
        env.money = 10
        env.shop = [
            ShopCard(slot=0, kind="equipment", name=eq_lance.name, tier=eq_lance.tier, price=3, eq_spec=eq_lance),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        self.assertTrue(env._can_equip_combine_in_place(eq_lance))
        self.assertTrue(env.action_mask()[ACT_BUY_START + 0])
        self.assertTrue(env._has_legal_gold_spend_path())
        # 白铁进入下回合休整期时：正常晋升普通装备（维式重锤），但严禁把天马之耀等 NON_ELITE_EQUIPS 升为精锐！
        env.round_num = 1
        env.hp = 26
        env.board = [
            UnitInst(
                spec=cat.operators["白铁"],
                elite=True,
                equips=[EquipInst(spec=eq_glory, elite=False), EquipInst(spec=eq_filler, elite=False)],
            )
        ]
        env.bench = []
        env.equip_bag = []
        env.step(ACT_END_BALANCED)
        bt_u = next(u for u in env._all_units() if u.spec.name == "白铁")
        eq_glory_after = next(e for e in bt_u.equips if e.spec.name == "天马之耀")
        eq_hammer_after = next(e for e in bt_u.equips if e.spec.name == "维式重锤")
        self.assertFalse(eq_glory_after.elite)
        self.assertTrue(eq_hammer_after.elite)

        # 3) 阿戈尔 10 干员配可靠怀表应吃到初动/CD 缩减
        if "乌尔比安" in cat.operators and "可靠怀表" in cat.equipments:
            u_plain = UnitInst(spec=cat.operators["乌尔比安"], elite=True)
            u_watch = UnitInst(
                spec=cat.operators["乌尔比安"],
                elite=True,
                equips=[EquipInst(spec=cat.equipments["可靠怀表"], elite=True)],
            )
            env.board = [u_plain]
            env.bench = []
            sp_plain = env._build_buffed_combat_units()[0]
            env.board = [u_watch]
            sp_watch = env._build_buffed_combat_units()[0]
            self.assertGreater(sp_plain.periodic_skill_iv, 0.0)
            self.assertLess(sp_watch.periodic_skill_iv, sp_plain.periodic_skill_iv)

        # 4) 备战区投资人/远见计入盟约计数；_auto_select_roster 惩罚第 2 名独行防止熄灭独行
        inv_ops = [o for o in cat.operators.values() if (not o.is_diy) and "投资人" in o.all_covenants][:2]
        if len(inv_ops) == 2:
            env.board = [UnitInst(spec=inv_ops[0], elite=False)]
            env.bench = [UnitInst(spec=inv_ops[1], elite=False)]
            self.assertGreaterEqual(env._covenant_counts().get("投资人", 0), 2)

        lone_ops = [o for o in cat.operators.values() if (not o.is_diy) and "独行" in o.all_covenants][:2]
        non_lone = [o for o in cat.operators.values() if (not o.is_diy) and "独行" not in o.all_covenants and o.tier >= 3][:2]
        if len(lone_ops) == 2 and len(non_lone) >= 1:
            env._deploy_cap = 2
            env.board = [UnitInst(spec=lone_ops[0], elite=False), UnitInst(spec=lone_ops[1], elite=False)]
            env.bench = [UnitInst(spec=non_lone[0], elite=False)]
            env._auto_select_roster()
            lone_on_board = sum(1 for u in env.board if "独行" in u.effective_covenants())
            self.assertEqual(lone_on_board, 1)

        # 5) steps_this_round >= 45 与 band_cannot R15 废金边界
        env_stepcap = StrongholdRLEnv(data_dir=self.data_dir, seed=202602)
        env_stepcap.reset(seed=202602)
        env_stepcap.step(ACT_PICK_STRAT_START)
        env_stepcap.money = 10
        env_stepcap.steps_this_round = 45
        self.assertFalse(env_stepcap._has_legal_gold_spend_path())

        env_cn15 = StrongholdRLEnv(data_dir=self.data_dir, seed=202603, allowed_strategies=("band_cannot",))
        env_cn15.reset(seed=202603)
        env_cn15.step(ACT_PICK_STRAT_START)
        env_cn15.round_num = 15
        env_cn15.level = 5
        env_cn15.money = 5
        env_cn15.board = [UnitInst(spec=cat.operators["乌尔比安"], elite=True)]
        _, _, _, _, inf_cn15 = env_cn15.step(ACT_END_BALANCED)
        self.assertEqual(inf_cn15["gold_wasted"], 5)

        # 6) band_lmlee R3 赠卡（2阶与4阶各1名）触发晋升商店时，不覆写晋升商店且资金非负
        env_lm = StrongholdRLEnv(data_dir=self.data_dir, seed=202604, allowed_strategies=("band_lmlee",))
        env_lm.reset(seed=202604)
        lm_idx = env_lm.strategy_candidates.index("band_lmlee")
        env_lm.step(ACT_PICK_STRAT_START + lm_idx)
        self.assertEqual(env_lm.strategy_id, "band_lmlee")
        env_lm.round_num = 2
        env_lm.level = 4
        env_lm.money = 0
        env_lm.hp = 26
        t2_op = env_lm.allowed_ops_by_tier[2][0]
        env_lm.allowed_ops_by_tier[2] = [t2_op]
        env_lm.board = [UnitInst(spec=t2_op, elite=False), UnitInst(spec=t2_op, elite=False)]
        env_lm.bench = []
        env_lm.step(ACT_END_BALANCED)
        self.assertEqual(env_lm.round_num, 3)
        self.assertTrue(env_lm.in_promo_shop)
        self.assertGreaterEqual(env_lm.money, 0)
        self.assertTrue(all(c.price == 0 for c in env_lm.shop if not c.bought))
        # 买走一张晋升卡后恢复被保存的 R3 正常商店，且资金依然非负
        promo_slot = next(s for s, c in enumerate(env_lm.shop) if not c.bought)
        env_lm.step(ACT_BUY_START + promo_slot)
        self.assertFalse(env_lm.in_promo_shop)
        self.assertGreaterEqual(env_lm.money, 0)

        # 7) 水月 + 6 卡西米尔备战换入零除崩溃回归测试
        rt_tile = m.ground_route_tiles[0]
        hi_tile = m.high_tiles[0]
        fragile_kaz = CombatUnitSpec(
            name="脆弱骑士", tier=3, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=300.0, hp=100.0, defense=0.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=10.0, anti_air=True, max_targets=1, is_kazimierz=True,
        )
        bench_mizuki = CombatUnitSpec(
            name="水月", tier=5, elite=True, is_melee=True, is_healer=False, is_arts=True,
            atk=1200.0, hp=4000.0, defense=200.0, res=20.0, interval=2.0, aspd=100.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=30.0, anti_air=True, max_targets=4, is_aegir=True, is_kazimierz=True,
        )
        heavy_hitter = EnemyTemplate(
            key="kaz_hit", name="重锤测试怪", hp=4000.0, atk=500.0, defense=0.0, res=0.0,
            speed=0.5, interval=0.5, attack_range=12.0, arts=False, life_points=1, is_boss=False,
        )
        res_miz = simulate_wave_combat(
            m,
            (PlacedUnit(fragile_kaz, rt_tile.col, rt_tile.row, "right", False, full_cells),),
            (EnemySpawn(0.0, "upper", heavy_hitter),),
            kazimierz_stage=2,
            kazimierz_layers=40,
            kazimierz_bench_reserves=(bench_mizuki,),
            dt=0.5,
            max_time=15.0,
        )
        self.assertGreaterEqual(res_miz.operator_deaths, 1)

        # 8) 波次间歇医疗依然治疗残血友军，且 6 卡西米尔 t>30s 放技能仍可吃到 30s 真伤窗口
        hurt_tank = CombatUnitSpec(
            name="测试肉盾", tier=3, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=10.0, hp=2000.0, defense=0.0, res=0.0, interval=2.0, aspd=100.0, block=3,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=10.0, anti_air=False, max_targets=1,
        )
        healer_u = CombatUnitSpec(
            name="测试医疗", tier=4, elite=True, is_melee=False, is_healer=True, is_arts=False,
            atk=600.0, hp=2000.0, defense=0.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=15.0, anti_air=True, max_targets=2,
        )
        burst_e1 = EnemyTemplate(
            key="gap_e1", name="先手脆怪", hp=1.0, atk=1500.0, defense=0.0, res=0.0,
            speed=0.5, interval=0.5, attack_range=8.0, arts=False, life_points=1, is_boss=False,
        )
        burst_e2 = EnemyTemplate(
            key="gap_e2", name="后手脆怪", hp=1.0, atk=1500.0, defense=0.0, res=0.0,
            speed=0.5, interval=0.5, attack_range=8.0, arts=False, life_points=1, is_boss=False,
        )
        res_heal_gap = simulate_wave_combat(
            m,
            (
                PlacedUnit(hurt_tank, rt_tile.col, rt_tile.row, "right", False, full_cells),
                PlacedUnit(healer_u, hi_tile.col, hi_tile.row, "right", True, full_cells),
            ),
            (EnemySpawn(0.0, "upper", burst_e1), EnemySpawn(10.0, "upper", burst_e2)),
            dt=0.5,
            max_time=15.0,
        )
        self.assertEqual(res_heal_gap.operator_deaths, 0)

        # 6 卡西米尔 t>30s 放技能打极高物防怪（只有真伤才能迅速秒杀）
        late_kaz = CombatUnitSpec(
            name="后期真伤骑士", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=1000.0, hp=3000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_kazimierz=True,
            periodic_skill_iv=40.0, periodic_skill_init_cd=35.0, periodic_skill_dur=5.0,
            periodic_skill_mult=1.0, periodic_skill_targets=1, periodic_skill_arts=False,
        )
        armor_wall = EnemyTemplate(
            key="armor_wall", name="万甲木桩", hp=5000.0, atk=0.0, defense=9999.0, res=99.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_kaz_late = simulate_wave_combat(
            m,
            (PlacedUnit(late_kaz, hi_tile.col, hi_tile.row, "right", True, full_cells),),
            (EnemySpawn(34.0, "upper", armor_wall),),
            kazimierz_stage=2,
            kazimierz_layers=10,
            dt=0.5,
            max_time=55.0,
        )
        self.assertEqual(res_kaz_late.killed, 1)

        # 9) 反隐干员阵亡后不得继续提供全图反隐
        dead_revealer = CombatUnitSpec(
            name="脆皮反隐员", tier=4, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=1.0, hp=10.0, defense=0.0, res=0.0, interval=2.0, aspd=100.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=10.0, anti_air=True, max_targets=1, reveals_invis=True, redeploy_sec=999.0,
        )
        sniper_only = CombatUnitSpec(
            name="远程狙击", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=5000.0, hp=3000.0, defense=100.0, res=0.0, interval=0.5, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1,
        )
        killer_en = EnemyTemplate(
            key="kill_rev", name="点杀怪", hp=12000.0, atk=500.0, defense=0.0, res=0.0,
            speed=0.2, interval=0.5, attack_range=12.0, arts=False, life_points=1, is_boss=False,
        )
        stealth_en = EnemyTemplate(
            key="stealth_en", name="隐匿怪", hp=500.0, atk=0.0, defense=0.0, res=0.0,
            speed=2.0, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False, invisible=True,
        )
        near_red_rt = max(m.ground_route_tiles, key=lambda t: t.col)
        far_blue_hi = min(m.high_tiles, key=lambda t: t.col)
        res_stealth = simulate_wave_combat(
            m,
            (
                PlacedUnit(sniper_only, far_blue_hi.col, far_blue_hi.row, "right", True, full_cells),
                PlacedUnit(dead_revealer, near_red_rt.col, near_red_rt.row, "right", False, full_cells),
            ),
            (EnemySpawn(0.0, "upper", killer_en), EnemySpawn(5.0, "upper", stealth_en)),
            dt=0.5,
            max_time=30.0,
        )
        # 脆皮反隐员被点杀怪击杀后，点杀怪被狙击清掉，而 5s 刷出的隐匿怪在无阻挡下不能被远程狙击打死
        self.assertGreaterEqual(res_stealth.operator_deaths, 1)
        self.assertEqual(res_stealth.killed, 1)
        self.assertEqual(res_stealth.leaks, 1)

    def test_goal_bugfix_regressions_policy_and_tooling(self) -> None:
        """全面回归校验 rule_policy、dream_bc、batch_train_factions、replay_match 与 model 修复。"""
        import batch_train_factions as btf
        from dream_bc import DREAM_BLUEPRINTS, inject_dream_shop
        from env import ACT_END_BALANCED, ACT_PICK_STRAT_START, ACT_REFRESH, ShopCard, UnitInst
        from replay_match import describe_action
        from rule_policy import StrongholdRulePolicy

        # 1) rule_policy：冻店后不会当回合立刻自毁刷新；晋升商店兜底返回 ACT_END_BALANCED
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=202611, focus_faction="萨尔贡")
        env.reset(seed=202611)
        env.step(ACT_PICK_STRAT_START)
        cat = env.catalog
        rp = StrongholdRulePolicy()
        op_sarg = next(o for o in cat.operators.values() if (not o.is_diy) and "萨尔贡" in o.core_covenants and o.tier == 5)
        env.level = 5
        env.money = 3
        env.frozen = True
        env.board = [UnitInst(spec=cat.operators["乌尔比安"], elite=True)]
        env.shop = [
            ShopCard(slot=0, kind="operator", name=op_sarg.name, tier=5, price=5, op_spec=op_sarg),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        act_after_freeze = rp.select_action(env)
        self.assertNotEqual(act_after_freeze, ACT_REFRESH)

        # 晋升商店满员全屏蔽兜底必须返回合法动作 ACT_END_BALANCED（绝非 ACT_END_TURTLE）
        env._saved_shop_before_promo = []
        env.board = [UnitInst(spec=cat.operators["乌尔比安"], elite=True)] * env.deploy_cap
        env.bench = []
        env.shop = [ShopCard(slot=s, kind="operator", name="", tier=1, price=0, bought=True) for s in range(6)]
        self.assertEqual(rp.select_action(env), ACT_END_BALANCED)

        # 2) dream_bc：inject_dream_shop 严禁注入所有核心盟约都被 banned_core 禁用的干员
        env_db = StrongholdRLEnv(data_dir=self.data_dir, seed=202612, focus_faction="萨尔贡")
        env_db.reset(seed=202612)
        env_db.step(ACT_PICK_STRAT_START)
        env_db.level = 6
        inject_dream_shop(env_db, DREAM_BLUEPRINTS["萨尔贡"])
        for c in env_db.shop:
            if (not c.bought) and c.kind == "operator" and c.op_spec is not None and c.op_spec.core_covenants:
                self.assertFalse(all(cov in env_db.banned_core for cov in c.op_spec.core_covenants))

        # 3) batch_train_factions：CLI 显式参数覆盖 Spec、候选权重全缺不回退默认、--smoke 隔离输出目录
        sp_w14 = btf.SPEC_BY_SLUG["sargon_v7_nowaste"]
        p_override = btf.parse_args(["--factions", "sargon_v7_nowaste", "--lr", "0.0002", "--stage2-focus-weight", "1.0"])
        cmd_ov = btf.build_train_command(
            sp_w14,
            p_override,
            mode="fresh",
            out_dir=(btf.ROOT_DIR / btf.default_out_rel_for_spec(sp_w14)).resolve(),
            init_from_path=btf.resolve_init_from_for_spec(sp_w14, p_override),
        )
        self.assertEqual(cmd_ov[cmd_ov.index("--lr") + 1], "0.0002")
        self.assertEqual(cmd_ov[cmd_ov.index("--stage2-focus-weight") + 1], "1.0")

        fake_spec = btf.FactionTrainSpec(
            wave=99, slug="fake_missing_init", cn_name="乌萨斯", allowed_strategies="",
            init_from_candidates=("runs/__definitely_missing__/checkpoints/best.pt",),
        )
        p_def = btf.parse_args(["--factions", "sargon_v7_nowaste"])
        resolved_missing = btf.resolve_init_from_for_spec(fake_spec, p_def)
        self.assertIn("__definitely_missing__", str(resolved_missing))

        p_smoke = btf.parse_args(["--factions", "sargon_v7_nowaste", "--smoke"])
        self.assertTrue(btf.default_out_rel_for_spec(sp_w14, smoke=True).endswith("_smoke"))
        self.assertEqual(btf.resolve_ppo_updates(sp_w14, p_smoke), 4)

        # 4) replay_match：describe_action 正确展示折后实付价格且备战卖牌越界不崩溃
        env_rep = StrongholdRLEnv(data_dir=self.data_dir, seed=202613, focus_faction="谢拉格", allowed_strategies=("band_kjerag",))
        env_rep.reset(seed=202613)
        kj_idx = env_rep.strategy_candidates.index("band_kjerag")
        env_rep.step(ACT_PICK_STRAT_START + kj_idx)
        self.assertEqual(env_rep.strategy_id, "band_kjerag")
        op_kj = next(o for o in cat.operators.values() if (not o.is_diy) and "谢拉格" in o.core_covenants and o.tier >= 3)
        env_rep.shop[0] = ShopCard(slot=0, kind="operator", name=op_kj.name, tier=op_kj.tier, price=4, op_spec=op_kj)
        desc_buy = describe_action(env_rep, ACT_BUY_START + 0)
        self.assertIn("1费(原4)", desc_buy)
        env_rep.bench = []
        self.assertIn("空", describe_action(env_rep, 15))

        # 5) model.py（有 PyTorch 时执行）：FP16/全False 掩码安全、前缀剥离与单结束头非均值继承、export_onnx 恢复 train 模式
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None:
            import tempfile
            from env import V7_NUM_ACTIONS, V7_OBS_DIM
            from model import StrongholdActorCritic

            m_v6 = StrongholdActorCritic(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_blocks=1)
            m_v6.train()
            obs_f16 = torch.zeros((2, OBS_DIM), dtype=torch.float16)
            mask_empty = torch.zeros((2, NUM_ACTIONS), dtype=torch.bool)
            m_v6_h = StrongholdActorCritic(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_blocks=1).half()
            logits_h, vals_h = m_v6_h(obs_f16, mask_empty)
            self.assertTrue(torch.isfinite(logits_h).all())
            self.assertTrue(torch.isfinite(vals_h).all())
            self.assertEqual(int(logits_h[0].argmax().item()), ACT_END_BALANCED)

            # _orig_mod. 前缀剥离 + V6->V7 结束头选最大 bias 行（非均值）
            sd_prefixed = {f"_orig_mod.{k}": v.clone() for k, v in m_v6.state_dict().items()}
            with torch.no_grad():
                sd_prefixed["_orig_mod.policy_global.bias"][ACT_END_BALANCED] = -1.0
                sd_prefixed["_orig_mod.policy_global.bias"][ACT_END_BALANCED + 1] = 3.5
                sd_prefixed["_orig_mod.policy_global.bias"][ACT_END_BALANCED + 2] = -2.0
            m_v7 = StrongholdActorCritic(obs_dim=V7_OBS_DIM, num_actions=V7_NUM_ACTIONS, hidden_dim=64, num_blocks=1)
            copied, _ = m_v7.load_pretrained_compatible(sd_prefixed)
            self.assertGreater(copied, 0)
            self.assertAlmostEqual(float(m_v7.policy_global.bias[ACT_END_BALANCED].item()), 3.5, places=4)

            # export_onnx 保持调用前 training 状态不泄露
            m_v6.train()
            with tempfile.TemporaryDirectory() as td:
                onnx_p = Path(td) / "mode_restore.onnx"
                m_v6.export_onnx(onnx_p)
                self.assertTrue(onnx_p.is_file())
                self.assertTrue(m_v6.training)

    def test_v7_remaining_five_factions_official_mechanics_and_wave15(self) -> None:
        """校验剩余五阵营（炎/叙拉古/伊比利亚/维多利亚/阿戈尔）100% 官方战斗、动态叠层、特殊重锤、阿戈尔防误吞摆位与 Wave 15 编排。"""
        import batch_train_factions as btf
        from combat_sim import CombatUnitSpec, EnemySpawn, EnemyTemplate, PlacedUnit, simulate_wave_combat
        from dream_bc import DREAM_BLUEPRINTS, collect_dream_bc_dataset
        from env import EquipInst, SPECIAL_VICTORIA_HAMMERS, UnitInst, normalize_faction_name
        from rule_policy import StrongholdRulePolicy

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=202615, focus_faction="维多利亚")
        env.reset(seed=202615)
        cat = env.catalog
        m = cat.maps["m10"]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        full_cells = frozenset((c, r) for c in range(-1, 8) for r in range(0, 4))
        ht = m.high_tiles[0]

        # 1) 别名标准化覆盖全部 Wave 15 slug
        for slug, cn in (
            ("victoria_v7_grid", "维多利亚"),
            ("iberia_v7_grid", "伊比利亚"),
            ("siracusa_v7_grid", "叙拉古"),
            ("yan_v7_grid", "炎"),
            ("aegir_v7_grid", "阿戈尔"),
        ):
            self.assertEqual(normalize_faction_name(slug), cn)

        # 2) 维多利亚：涤火杰西卡（按装备人数叠层）、维娜（按不同阶维多利亚数叠层）、水灯心弱点伤害、25层特殊重锤、终极重锤与坚固重锤8秒锁血！
        env.board = [
            UnitInst(spec=cat.operators["涤火杰西卡"], elite=True, equips=[EquipInst(spec=cat.equipments["坚固维式重锤"], elite=False)]),
            UnitInst(spec=cat.operators["维娜·维多利亚"], elite=True, equips=[EquipInst(spec=cat.equipments["加速维式重锤"], elite=False)]),
            UnitInst(spec=cat.operators["水灯心"], elite=False, equips=[EquipInst(spec=cat.equipments["维式重锤"], elite=False)]),
            UnitInst(spec=cat.operators["慕斯"], elite=False),
            UnitInst(spec=cat.operators["白铁"], elite=False, equips=[EquipInst(spec=cat.equipments["终极维式重锤"], elite=False)]),
            UnitInst(spec=cat.operators["烛煌"], elite=False),
        ]
        env.bench = []
        env.layers = {c: 0 for c in cat.all_covenants}
        env._apply_stack_rules("rest", env.board, {"维多利亚", "坚守", "奇迹"})
        # 4 名持装干员 * 4(精锐杰西卡) = 16 + 5 个不同阶(T1/T3/T4/T5/T6) * 4(精锐维娜) = 20 + 慕斯 1 = 37 层！
        self.assertGreaterEqual(env.layers["维多利亚"], 37)
        self.assertGreaterEqual(env.layers["坚守"], 16)
        self.assertGreaterEqual(env.layers["奇迹"], 20)
        env.equip_bag = []
        env._victoria_hammers_given = 0
        env._update_layer_milestones({"维多利亚": 2})
        # V3_1_1 支持与干员已穿戴同名普通装备自动二合一合成精锐：要么进背包 1 把，要么直接把场上已穿重锤升精锐！
        merged_worn_hammer = any(
            eq.elite and eq.spec.name in SPECIAL_VICTORIA_HAMMERS
            for u_b in env.board
            for eq in u_b.equips
        )
        if len(env.equip_bag) == 1:
            self.assertIn(env.equip_bag[0].spec.name, SPECIAL_VICTORIA_HAMMERS)
        else:
            self.assertEqual(len(env.equip_bag), 0)
            self.assertTrue(merged_worn_hammer)
        vic_specs = {s.name: s for s in env._build_buffed_combat_units()}
        self.assertTrue(vic_specs["水灯心"].weakness_damage)
        self.assertTrue(vic_specs["维娜·维多利亚"].skill_true_dmg)
        self.assertGreaterEqual(vic_specs["涤火杰西卡"].victoria_sturdy_dur, 8.0)

        # 3) 伊比利亚：蓝毒(精锐1层+1%攻)/瑰盐(3层+2%攻)、骨刺刀附加法伤、流明战后存活叠层、6伊比利亚DOT+减速+弹射
        env_ib = StrongholdRLEnv(data_dir=self.data_dir, seed=202616, focus_faction="伊比利亚")
        env_ib.reset(seed=202616)
        env_ib.board = [
            UnitInst(spec=cat.operators["蓝毒"], elite=True, equips=[EquipInst(spec=cat.equipments["伊比利亚骨刺刀"], elite=True)]),
            UnitInst(spec=cat.operators["瑰盐"], elite=True),
            UnitInst(spec=cat.operators["流明"], elite=True),
            UnitInst(spec=cat.operators["棘刺"], elite=True),
            UnitInst(spec=cat.operators["海沫"], elite=True),
            UnitInst(spec=cat.operators["引星棘刺"], elite=True),
        ]
        env_ib.layers = {c: 0 for c in cat.all_covenants}
        sp_ib_0 = {s.name: s for s in env_ib._build_buffed_combat_units()}
        env_ib.layers["伊比利亚"] = 120
        sp_ib_120 = {s.name: s for s in env_ib._build_buffed_combat_units()}
        bp_base = UnitInst(spec=cat.operators["蓝毒"], elite=True, equips=[EquipInst(spec=cat.equipments["伊比利亚骨刺刀"], elite=True)]).to_combat_spec()
        self.assertAlmostEqual(sp_ib_120["蓝毒"].atk - sp_ib_0["蓝毒"].atk, bp_base.atk * 1.20, delta=1.0)
        self.assertGreaterEqual(sp_ib_120["蓝毒"].extra_arts_ratio, 0.50)
        self.assertGreater(sp_ib_120["瑰盐"].atk, sp_ib_0["瑰盐"].atk * 1.5)
        self.assertTrue(sp_ib_120["蓝毒"].is_iberia)

        # 4) 叙拉古：斥罪/贝洛内3层+2%攻、伺夜弱点伤害、安洁莉娜按刷新次数叠层、6叙拉古>=2异常真伤AOE！
        env_sr = StrongholdRLEnv(data_dir=self.data_dir, seed=202617, focus_faction="叙拉古")
        env_sr.reset(seed=202617)
        env_sr.board = [
            UnitInst(spec=cat.operators["斥罪"], elite=True),
            UnitInst(spec=cat.operators["贝洛内"], elite=True),
            UnitInst(spec=cat.operators["伺夜"], elite=True),
            UnitInst(spec=cat.operators["安洁莉娜"], elite=True),
            UnitInst(spec=cat.operators["铃兰"], elite=True),
            UnitInst(spec=cat.operators["荒芜拉普兰德"], elite=True),
        ]
        env_sr.layers = {c: 0 for c in cat.all_covenants}
        sp_sr_0 = {s.name: s for s in env_sr._build_buffed_combat_units()}
        env_sr.layers["叙拉古"] = 90
        sp_sr_90 = {s.name: s for s in env_sr._build_buffed_combat_units()}
        self.assertGreater(sp_sr_90["斥罪"].atk, sp_sr_0["斥罪"].atk * 1.4)
        self.assertGreater(sp_sr_90["贝洛内"].atk, sp_sr_0["贝洛内"].atk * 1.4)
        self.assertTrue(sp_sr_90["伺夜"].weakness_damage)
        env_sr.refreshes_this_round = 3
        env_sr.layers["叙拉古"] = 0
        env_sr._apply_stack_rules("rest", env_sr.board, {"叙拉古", "奇迹"})
        self.assertEqual(env_sr.layers["叙拉古"], 12)
        sira_u = CombatUnitSpec(
            name="叙拉古测试员", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=50.0, hp=3000.0, defense=100.0, res=0.0, interval=0.5, aspd=200.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=2, is_siracusa=True, decel_slow_dur=2.0,
        )
        armor_dummy = EnemyTemplate(
            key="sr_t", name="高甲真伤桩", hp=12000.0, atk=0.0, defense=9999.0, res=99.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_sr = simulate_wave_combat(
            m, (PlacedUnit(sira_u, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", armor_dummy),), siracusa_stage=2, siracusa_layers=120,
            band_siracusa_6=True, dt=0.5, max_time=30.0,
        )
        self.assertGreater(res_sr.siracusa_true_aoe_dmg, 5000.0)
        self.assertEqual(res_sr.killed, 1)

        # 5) 炎：6炎元素爆发 + 炎国短刀开技能叠攻 + 余/烛煌爆发叠层
        yan_u = CombatUnitSpec(
            name="烛煌", tier=6, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=2500.0, hp=3000.0, defense=100.0, res=20.0, interval=0.8, aspd=150.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=30.0, anti_air=True, max_targets=3, is_yan=True,
            yan_dagger_per_cast=0.08, elem_buildup_ratio=0.30, witness_elem_burst_mode="range",
            periodic_skill_iv=4.0, periodic_skill_init_cd=0.0, periodic_skill_dur=2.0,
        )
        res_yan = simulate_wave_combat(
            m, (PlacedUnit(yan_u, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", armor_dummy),), yan_stage=2, yan_layers=150, dt=0.5, max_time=25.0,
        )
        self.assertGreaterEqual(res_yan.yan_elem_bursts, 1)
        self.assertGreaterEqual(res_yan.unit_elem_burst_witness[0], 1)

        # 6) 阿戈尔 Dream 采集 + Wave 15 五阵营 V7 编排完整性
        self.assertIn("阿戈尔", DREAM_BLUEPRINTS)
        obs_ag, _, act_ag, _, st_ag = collect_dream_bc_dataset(
            data_dir=self.data_dir, faction="阿戈尔", episodes=2, seed_start=77800,
            only_stage2_or_clear=False, enable_tile_placement=True,
        )
        self.assertGreater(len(act_ag), 20)
        self.assertEqual(obs_ag.shape[1], 1227)
        self.assertGreaterEqual(st_ag["episodes"], 2)

        w15 = btf.select_target_specs("15", "")
        self.assertEqual([s.slug for s in w15], ["victoria_v7_grid", "iberia_v7_grid", "siracusa_v7_grid", "yan_v7_grid", "aegir_v7_grid"])
        self.assertEqual(btf.select_target_specs("v7_remaining5", ""), w15)
        for sp15 in w15:
            self.assertTrue(sp15.enable_tile_placement)
            self.assertTrue(sp15.upgrade_elite_gate)
            self.assertEqual(sp15.vf_warmup_updates, 12)
            self.assertEqual(sp15.ppo_updates, 1000)
            self.assertTrue(sp15.out_dir_name and sp15.out_dir_name.startswith("runs/v7_big_"))

    def test_v6_8_patch_2026_12_02_updates(self) -> None:
        """全面校验 2026-12-02 (2.8.01 / V3_1_1) 卫戍协议平衡更新与全维度兼容性（不破坏任何现有 V7 1227/56 模型）。"""
        from combat_sim import (
            BOSS_V3_1_1_HP_SCALE,
            KAZIMIERZ_6_TRUE_RATIO,
            V3_1_1_REMOVED_PACK_KEYS,
            XIAOJIE_DRAIN_PCT,
            YUEBU_DRAIN_PCT,
            CombatUnitSpec,
            EnemySpawn,
            EnemyTemplate,
            PlacedUnit,
            simulate_wave_combat,
        )
        from dream_bc import DREAM_BLUEPRINTS
        from env import (
            ACT_SELL_START,
            NUM_ACTIONS,
            NUM_STRATEGIES,
            OBS_DIM,
            STRAT_META,
            V7_NUM_ACTIONS,
            V7_OBS_DIM,
            GameCatalog,
            UnitInst,
        )

        # 1) 维度与策略编码 100% 向下兼容 + 复奏 HP 24->18 + 耶拉不融信念注册
        self.assertEqual((OBS_DIM, V7_OBS_DIM, NUM_ACTIONS, V7_NUM_ACTIONS, NUM_STRATEGIES), (879, 1227, 28, 56, 15))
        self.assertEqual(STRAT_META["band_bonus"][2], 18)
        self.assertIn("band_kjerag2", STRAT_META)
        self.assertEqual(STRAT_META["band_kjerag2"][0], -1)

        # 2) 卡池轮换与盟约归属：截云/诗怀雅/镜匠进池；乌有/矩出商店池；莱塔尼亚/炎/叙拉古/阿戈尔/伊比利亚盟约归属同步
        cat = GameCatalog.load(self.data_dir)
        pool_names = {op.name for tier_ops in cat.ops_by_tier.values() for op in tier_ops}
        for added_op in ("截云", "诗怀雅", "镜匠"):
            self.assertIn(added_op, pool_names)
        for removed_op in ("乌有", "矩"):
            self.assertIn(removed_op, cat.operators)
            self.assertNotIn(removed_op, pool_names)
        self.assertIn("截云", DREAM_BLUEPRINTS["炎"].core_roster)
        self.assertIn("诗怀雅", DREAM_BLUEPRINTS["炎"].core_roster)
        self.assertNotIn("矩", DREAM_BLUEPRINTS["炎"].core_roster)
        self.assertNotIn("乌有", DREAM_BLUEPRINTS["炎"].core_roster)
        self.assertNotIn("精准", cat.operators["黑键"].all_covenants)
        self.assertIn("精准", cat.operators["折光"].all_covenants)
        self.assertIn("独行", cat.operators["艾丽妮"].all_covenants)
        self.assertIn("奥术", cat.operators["荒芜拉普兰德"].all_covenants)
        self.assertIn("聚合", cat.operators["铃兰"].all_covenants)
        self.assertNotIn("不屈", cat.operators["归溟幽灵鲨"].all_covenants)
        self.assertIn("不屈", cat.operators["幽灵鲨"].all_covenants)

        # 3) 物理常量与波次：6卡55%真伤、小节/乐部15%掉血、移除左手泰特斯怪组、m12 零高台
        self.assertAlmostEqual(KAZIMIERZ_6_TRUE_RATIO, 0.55, places=4)
        self.assertAlmostEqual(XIAOJIE_DRAIN_PCT, 0.15, places=4)
        self.assertAlmostEqual(YUEBU_DRAIN_PCT, 0.15, places=4)
        self.assertAlmostEqual(BOSS_V3_1_1_HP_SCALE["enemy_9021_acduml_2"], 1.30, places=4)
        self.assertEqual(len(cat.maps["m12"].high_tiles), 0)
        for r_chk in range(8, 14):
            for _, acts_g, _ in cat.waves.groups_by_round[r_chk]:
                for act_e in acts_g:
                    self.assertNotIn(act_e.get("enemy"), V3_1_1_REMOVED_PACK_KEYS)

        # 4) 6 叙拉古基础隐匿保护 + 3%真伤恐惧 vs 裁度(band_siracusa_6)异常真伤AOE
        m10 = cat.maps["m10"]
        ht = m10.high_tiles[0]
        full_board = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
        full_cells = frozenset((c, r) for c in range(-1, 8) for r in range(0, 4))
        fragile_sira = CombatUnitSpec(
            name="隐匿叙拉古", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=40.0, hp=500.0, defense=0.0, res=0.0, interval=0.3, aspd=300.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_siracusa=True,
        )
        sniper_enemy = EnemyTemplate(
            key="sniper_e", name="远程秒杀怪", hp=80000.0, atk=9999.0, defense=9999.0, res=99.0,
            speed=0.01, interval=1.0, attack_range=8.0, arts=False, life_points=1, is_boss=False,
        )
        res_stealth = simulate_wave_combat(
            m10, (PlacedUnit(fragile_sira, ht.col, ht.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", sniper_enemy),), siracusa_stage=2, siracusa_layers=100,
            band_siracusa_6=False, dt=0.5, max_time=25.0, rng_seed=777,
        )
        # 部署后隐匿 32+0.4*100=72s：9999 攻远程怪全程无法选中该干员，0 阵亡且 3% 概率触发 5000+50*100=10000 真伤！
        self.assertEqual(res_stealth.operator_deaths, 0)
        self.assertGreater(res_stealth.siracusa_true_aoe_dmg, 0.0)

        # 5) 2.8.01 经济与干员新特质：截云按本数叠炎、镜匠叠附加盟约、忍冬直叠不给刷、奥斯塔升级刷、褐果售出加金、铸铁2/4金、宴涨价、艾丽妮按伊比利亚层加攻、杰克弱点+25%/50%
        env = StrongholdRLEnv(data_dir=self.data_dir, seed=20261202)
        env.reset(seed=20261202)
        env.in_strategy_pick = False
        env.level = 4
        env.board = []
        env.bench = []
        env.layers = {c: 0 for c in cat.all_covenants}
        env._add_operator(cat.operators["截云"], allow_promo=False)
        self.assertEqual(env.layers["炎"], 4)

        env.free_refreshes = 0
        env._add_operator(cat.operators["忍冬"], allow_promo=False)
        self.assertEqual(env.free_refreshes, 0)
        self.assertEqual(env.layers["叙拉古"], 6)
        self.assertEqual(env.layers["迅捷"], 6)

        env._aosta_acquire_step = 0
        env.free_refreshes = 0
        aosta_gains: list[int] = []
        for _ in range(5):
            env.board = []
            env.bench = []
            prev_f = env.free_refreshes
            env._add_operator(cat.operators["奥斯塔"], allow_promo=False)
            aosta_gains.append(env.free_refreshes - prev_f)
        self.assertEqual(aosta_gains, [1, 1, 2, 2, 3])

        # 镜匠精锐整备区也生效：使已激活附加盟约 +1
        env.board = [
            UnitInst(spec=cat.operators["蓝毒"], elite=False),
            UnitInst(spec=cat.operators["空弦"], elite=False),  # 2 精准激活
        ]
        env.bench = [UnitInst(spec=cat.operators["镜匠"], elite=True)]
        env.layers["精准"] = 0
        env._apply_stack_rules("rest", env._all_units(), {"精准"})
        self.assertEqual(env.layers["精准"], 1)

        # 铸铁售价 2/4、宴售价成长、褐果售出下回合 +1/+2 金
        self.assertEqual(UnitInst(spec=cat.operators["铸铁"], elite=False).sell_value(), 2)
        self.assertEqual(UnitInst(spec=cat.operators["铸铁"], elite=True).sell_value(), 4)
        ut = UnitInst(spec=cat.operators["宴"], elite=False)
        self.assertEqual(ut.sell_value(), 1)
        ut.sell_bonus = 2
        self.assertEqual(ut.sell_value(), 3)
        env.board = []
        env.bench = [UnitInst(spec=cat.operators["褐果"], elite=True)]
        env._pending_sell_gold = 0
        env.step(ACT_SELL_START)
        self.assertEqual(env._pending_sell_gold, 2)

        # 艾丽妮按伊比利亚层加攻 + 杰克弱点/+50%攻血 + 极光首击寒冷 8s
        env.board = [
            UnitInst(spec=cat.operators["艾丽妮"], elite=True),
            UnitInst(spec=cat.operators["杰克"], elite=True),
            UnitInst(spec=cat.operators["极光"], elite=True),
        ]
        env.layers["伊比利亚"] = 0
        sp0 = {u.name: u for u in env._build_buffed_combat_units()}
        env.layers["伊比利亚"] = 100
        sp100 = {u.name: u for u in env._build_buffed_combat_units()}
        irene_base = UnitInst(spec=cat.operators["艾丽妮"], elite=True).to_combat_spec()
        self.assertAlmostEqual(sp100["艾丽妮"].atk - sp0["艾丽妮"].atk, irene_base.atk * 1.00, delta=1.0)
        self.assertTrue(sp100["杰克"].weakness_damage)
        self.assertAlmostEqual(sp100["极光"].first_hit_chill_dur, 8.0, places=3)

        # 6) 校验 Wave 16 (v7_patch2801) 五阵营热启精修编排完整且绝不覆写历史 runs/v7_big_* 目录
        import batch_train_factions as btf

        w16 = btf.select_target_specs("16", "")
        self.assertEqual(
            [s.slug for s in w16],
            ["kjerag_v7_2801", "kazimierz_v7_2801", "yan_v7_2801", "iberia_v7_2801", "aegir_v7_2801"],
        )
        self.assertEqual(btf.select_target_specs("v7_patch2801", ""), w16)
        self.assertEqual(w16[0].force_strategy, "band_kjerag2")
        self.assertGreater(w16[0].force_strategy_prob, 0.3)
        for sp16 in w16:
            self.assertTrue(sp16.enable_tile_placement)
            self.assertEqual(sp16.warm_bc_episodes, 0)
            self.assertEqual(sp16.vf_warmup_updates, 12)
            self.assertEqual(sp16.ppo_updates, 400)
            self.assertTrue(sp16.out_dir_name and sp16.out_dir_name.startswith("runs/v7_2801_"))
            self.assertTrue(len(sp16.init_from_candidates) >= 1)

    def test_v7_generalist_symmetric_core6_reward(self) -> None:
        """校验全能通才模式下（focus_faction=None）对称任意未禁6核阶梯奖、R15终局奖、Ban过滤与纯胜负隔离。"""
        from combat_sim import PlacementSummary
        from env import UnitInst
        from env import UnitInst

        def _make_board_for(cat, faction: str) -> list[UnitInst]:
            ops = [op for op in cat.operators.values() if faction in op.core_covenants][:6]
            self.assertEqual(len(ops), 6, f"{faction} 不足 6 名干员")
            return [UnitInst(spec=op, elite=True) for op in ops]

        def _run_one_wave(
            *,
            faction: str,
            stage2_w: float,
            banned: set[str],
            round_num: int,
            pure_outcome: bool = False,
        ) -> tuple[float, dict]:
            env = StrongholdRLEnv(
                data_dir=self.data_dir,
                seed=20261203,
                focus_faction=None,
                stage2_focus_weight=stage2_w,
                pure_outcome_reward=pure_outcome,
            )
            env.reset(seed=20261203)
            env.in_strategy_pick = False
            env.strategy_id = "band_amiya"
            env.banned_core = set(banned)
            env.round_num = round_num
            env.money = 0
            env.hp = 20
            env.max_hp = 26
            env.board = _make_board_for(env.catalog, faction)
            env.bench = []
            env.layers = {c: 0 for c in env.catalog.all_covenants}
            env.current_spawns = []
            counts = env._covenant_counts()
            active_map = dict(env._active_covenants(counts))
            env._pre_combat_ctx = {
                "counts": counts,
                "active_map": active_map,
                "next_bonus_gold": 0,
                "next_free_ref": 0,
                "weighted_layer_gain": 0.0,
            }
            rew = env._finalize_round_after_placement(
                PlacementSummary(
                    placed=[],
                    route_coverage_ratio=0.0,
                    total_ground_block=0,
                    healer_covered_blockers=0,
                    high_ground_used=0,
                )
            )
            return float(rew), env._build_info()

        w = 0.55
        # 1) 未禁阵营 6 核守住单波（R5）：乌萨斯与伊比利亚获得严格对称的 +0.45 * w 增量
        r_urs_w, info_urs = _run_one_wave(faction="乌萨斯", stage2_w=w, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=5)
        r_urs_0, _ = _run_one_wave(faction="乌萨斯", stage2_w=0.0, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=5)
        r_ibe_w, info_ibe = _run_one_wave(faction="伊比利亚", stage2_w=w, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=5)
        r_ibe_0, _ = _run_one_wave(faction="伊比利亚", stage2_w=0.0, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=5)
        self.assertAlmostEqual(r_urs_w - r_urs_0, 0.45 * w, places=5)
        self.assertAlmostEqual(r_ibe_w - r_ibe_0, 0.45 * w, places=5)
        self.assertEqual(info_urs["focus_stage"], 0)
        self.assertEqual(info_urs["best_core_stage"], 2)
        self.assertEqual(info_urs["best_core_faction"], "乌萨斯")
        self.assertEqual(info_ibe["best_core_stage"], 2)
        self.assertEqual(info_ibe["best_core_faction"], "伊比利亚")

        # 2) 被 Ban 核心阵营即使在场上凑齐 6 人也不得触发对称 6 核奖励
        r_ban_w, info_ban = _run_one_wave(faction="乌萨斯", stage2_w=w, banned={"乌萨斯", "炎", "谢拉格", "阿戈尔", "萨尔贡"}, round_num=5)
        r_ban_0, _ = _run_one_wave(faction="乌萨斯", stage2_w=0.0, banned={"乌萨斯", "炎", "谢拉格", "阿戈尔", "萨尔贡"}, round_num=5)
        self.assertAlmostEqual(r_ban_w - r_ban_0, 0.0, places=5)
        self.assertEqual(info_ban["best_core_stage"], 0)

        # 3) R15 通关终局奖：叠加 0.45 * w（本波） + (3.5 + 4.5 * w)（终局 6 核通关奖）
        r15_w, _ = _run_one_wave(faction="伊比利亚", stage2_w=w, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=15)
        r15_0, _ = _run_one_wave(faction="伊比利亚", stage2_w=0.0, banned={"炎", "谢拉格", "阿戈尔", "萨尔贡", "卡西米尔"}, round_num=15)
        self.assertAlmostEqual(r15_w - r15_0, 0.45 * w + (3.5 + 4.5 * w), places=5)

        # 4) pure_outcome_reward=True 严格隔离，不受 stage2_focus_weight 影响
        rp_w, _ = _run_one_wave(faction="乌萨斯", stage2_w=w, banned={"炎"}, round_num=15, pure_outcome=True)
        rp_0, _ = _run_one_wave(faction="乌萨斯", stage2_w=0.0, banned={"炎"}, round_num=15, pure_outcome=True)
        self.assertAlmostEqual(rp_w - rp_0, 0.0, places=5)

    def test_v7_generalist_eval_score_and_anchor_kl(self) -> None:
        """校验全能通才防坍缩选模评分（活跃6核>=3%门槛 + 封锁格/废金惩罚）与分段参考 KL 防遗忘锚定。"""
        import train as train_mod

        base_ev = {
            "clear_rate": 0.65,
            "avg_reward": 20.0,
            "pure_6core_rate": 0.72,
            "defender_sealed_rate": 0.0,
            "avg_gold_wasted": 1.2,
            "core_6c_rates": {
                "乌萨斯": 0.22,
                "炎": 0.16,
                "谢拉格": 0.12,
                "维多利亚": 0.11,
                "叙拉古": 0.08,
                "阿戈尔": 0.02,  # < 3% 不计入活跃阵营
            },
        }
        collapsed_ev = dict(
            base_ev,
            core_6c_rates={"乌萨斯": 0.45, "炎": 0.27},  # 仅 2 个活跃阵营
        )
        sealed_ev = dict(base_ev, defender_sealed_rate=0.04)
        wasted_ev = dict(base_ev, avg_gold_wasted=4.0)

        sc_good = train_mod.compute_generalist_eval_score(base_ev, stage2_focus_weight=0.55)
        sc_col = train_mod.compute_generalist_eval_score(collapsed_ev, stage2_focus_weight=0.55)
        sc_seal = train_mod.compute_generalist_eval_score(sealed_ev, stage2_focus_weight=0.55)
        sc_waste = train_mod.compute_generalist_eval_score(wasted_ev, stage2_focus_weight=0.55)

        # 5 个活跃阵营 vs 2 个活跃阵营：差值应为 (5 - 2) * 1.5 = 4.5
        self.assertAlmostEqual(sc_good - sc_col, 4.5, places=5)
        # 重装踩封锁 4% (> 1%) 扣分 (0.04 - 0.01) * 200 = 6.0
        self.assertAlmostEqual(sc_good - sc_seal, 6.0, places=5)
        # 废金 4.0 (> 2.0) 扣分 (4.0 - 2.0) * 3.0 = 6.0
        self.assertAlmostEqual(sc_good - sc_waste, 6.0, places=5)

        if train_mod.torch is not None:
            from env import TOTAL_ROUNDS, V7_NUM_ACTIONS, V7_OBS_DIM

            torch = train_mod.torch
            # 校验单合法动作 mask.sum()==1 无 NaN，且 R1/选策步权重为 0.15x、R3+ 为 1.0x
            obs = torch.zeros((3, V7_OBS_DIM), dtype=torch.float32)
            obs[0, 0] = 1.0 / float(TOTAL_ROUNDS)  # R1 (early)
            obs[1, 0] = 5.0 / float(TOTAL_ROUNDS)  # R5 (late)
            obs[2, 0] = 5.0 / float(TOTAL_ROUNDS)  # R5 单合法动作
            mask = torch.zeros((3, V7_NUM_ACTIONS), dtype=torch.bool)
            mask[0, [0, 1, 2]] = True
            mask[1, [0, 1, 2]] = True
            mask[2, [7]] = True  # 单合法动作
            s_logits = torch.full((3, V7_NUM_ACTIONS), -1e9)
            a_logits = torch.full((3, V7_NUM_ACTIONS), -1e9)
            s_logits[0, :3] = torch.tensor([0.2, 0.8, 0.0])
            a_logits[0, :3] = torch.tensor([1.5, 0.0, 0.0])
            s_logits[1, :3] = torch.tensor([0.2, 0.8, 0.0])
            a_logits[1, :3] = torch.tensor([1.5, 0.0, 0.0])
            s_logits[2, 7] = 1.0
            a_logits[2, 7] = 2.0

            kl_all = train_mod.compute_segmented_anchor_kl(s_logits, a_logits, mask, obs, base_coef=1.0, early_mult=0.15)
            self.assertTrue(torch.isfinite(kl_all).item())
            kl_early = train_mod.compute_segmented_anchor_kl(s_logits[:1], a_logits[:1], mask[:1], obs[:1], base_coef=1.0, early_mult=0.15)
            kl_late = train_mod.compute_segmented_anchor_kl(s_logits[1:2], a_logits[1:2], mask[1:2], obs[1:2], base_coef=1.0, early_mult=0.15)
            kl_single = train_mod.compute_segmented_anchor_kl(s_logits[2:3], a_logits[2:3], mask[2:3], obs[2:3], base_coef=1.0, early_mult=0.15)
            self.assertAlmostEqual(float(kl_early.item()) / max(1e-8, float(kl_late.item())), 0.15, places=4)
            self.assertAlmostEqual(float(kl_single.item()), 0.0, places=6)

    def test_v7_generalist_distill_smoke_and_wave17_spec(self) -> None:
        """校验 Wave 17 全能自主择阵配置完整性，以及十专精蒸馏小样本端到端冒烟（含单合法动作无 NaN 与 512 维 ONNX 导出）。"""
        import tempfile
        import batch_train_factions as btf
        import distill_teachers as dt

        self.assertEqual(len(dt.DEFAULT_V7_2801_TEACHERS), 10)
        self.assertEqual(len({fac for fac, _ in dt.DEFAULT_V7_2801_TEACHERS}), 10)

        specs_w = btf.select_target_specs("v7_generalist", "")
        specs_17 = btf.select_target_specs("17", "")
        self.assertEqual(len(specs_w), 1)
        self.assertEqual(specs_w[0].slug, "generalist_v7_2801")
        self.assertEqual(specs_17[0].slug, "generalist_v7_2801")
        sp = specs_w[0]
        self.assertEqual(sp.cn_name, "")
        self.assertEqual(sp.allowed_strategies, "")
        self.assertEqual(sp.hidden_dim, 512)
        self.assertEqual(sp.ppo_updates, 800)
        self.assertAlmostEqual(float(sp.stage2_focus_weight or 0.0), 1.35, places=5)
        self.assertTrue(sp.upgrade_elite_gate)
        self.assertTrue(sp.enable_tile_placement)
        self.assertEqual(sp.vf_warmup_updates, 16)
        self.assertAlmostEqual(sp.ent_coef_start, 0.009, places=5)
        self.assertAlmostEqual(sp.anchor_kl_coef, 0.025, places=5)
        self.assertAlmostEqual(sp.anchor_kl_end, 0.005, places=5)
        self.assertEqual(sp.snapshot_interval, 200)

        args = btf.parse_args(["--wave", "v7_generalist"])
        cmd = btf.build_train_command(
            sp,
            args,
            mode="init",
            out_dir=(btf.ROOT_DIR / "runs/v7_2801_generalist").resolve(),
            init_from_path=(btf.ROOT_DIR / "runs/v7_2801_generalist/checkpoints/post_distill.pt").resolve(),
        )
        self.assertNotIn("--focus-faction", cmd)
        self.assertIn("--hidden-dim", cmd)
        self.assertEqual(cmd[cmd.index("--hidden-dim") + 1], "512")
        self.assertIn("--anchor-ckpt", cmd)
        self.assertIn("--snapshot-interval", cmd)

        if dt.torch is not None:
            from env import V7_NUM_ACTIONS, V7_OBS_DIM

            torch = dt.torch
            from model import StrongholdActorCritic
            from train import save_checkpoint

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                # 1) 构造 2 个临时 V7 老师权重（hidden_dim=64 快速冒烟）
                t_paths: list[tuple[str, Path]] = []
                for fac in ("乌萨斯", "炎"):
                    tm = StrongholdActorCritic(
                        obs_dim=V7_OBS_DIM,
                        num_actions=V7_NUM_ACTIONS,
                        hidden_dim=64,
                        num_blocks=1,
                    ).to(device)
                    tp = td_p / f"{fac}_best.pt"
                    save_checkpoint(tm, None, tp, {"stage": "smoke_teacher"})
                    t_paths.append((fac, tp))

                # 2) 真实采集 2 阵营各 1 局 + 合并 + 单合法动作边界 loss 校验 + 512 维 ONNX 导出
                ds_list = []
                for idx_f, (fac, tp) in enumerate(t_paths):
                    ds_f, st_f = dt.collect_teacher_trajectories(
                        faction=fac,
                        ckpt_path=tp,
                        data_dir=self.data_dir,
                        device=device,
                        target_episodes=1,
                        max_attempts=2,
                        batch_envs=1,
                        seed_base=41000 + idx_f * 100,
                    )
                    self.assertEqual(st_f["selected_episodes"], 1)
                    self.assertGreater(st_f["samples"], 0)
                    ds_list.append(ds_f)
                merged = dt.merge_datasets(ds_list)

                # 验证单合法动作 + 极小/全0概率边界下蒸馏 loss 无 NaN
                one_mask = torch.zeros((2, V7_NUM_ACTIONS), dtype=torch.bool, device=device)
                one_mask[0, 7] = True
                one_mask[1, [0, 7]] = True
                one_logits = torch.randn((2, V7_NUM_ACTIONS), device=device)
                one_vals = torch.zeros((2,), device=device)
                one_act = torch.tensor([7, 0], dtype=torch.long, device=device)
                zero_probs = torch.zeros((2, V7_NUM_ACTIONS), dtype=torch.float32, device=device)
                loss_edge, _ = dt.compute_distill_batch_loss(
                    one_logits,
                    one_vals,
                    one_mask,
                    one_act,
                    zero_probs,
                    torch.tensor([True, False], device=device),
                    torch.zeros((2,), device=device),
                    torch.ones((2,), device=device),
                )
                self.assertTrue(torch.isfinite(loss_edge).item())

                student, hist = dt.train_distilled_student(
                    merged,
                    hidden_dim=512,
                    num_blocks=4,
                    device=device,
                    epochs=1,
                    batch_size=64,
                    lr=3e-4,
                )
                self.assertEqual(len(hist), 1)
                self.assertTrue(np.isfinite(hist[0]["loss"]))
                out_onnx = td_p / "post_distill_512.onnx"
                save_checkpoint(student, None, td_p / "post_distill.pt", {"stage": "smoke"}, out_onnx)
                self.assertTrue(out_onnx.is_file())
                self.assertGreater(out_onnx.stat().st_size, 80_000_000)
                self.assertTrue(btf.verify_onnx_io_dims(out_onnx, expect_v7=True))

    def test_v7_kazimierz_realism_bugfixes(self) -> None:
        """校验卡西米尔三项拟真修复：6卡55%真伤按面板攻(不叠乘skill_factor)、玛恩纳解放者关技能0阻挡不攻击且取消双倍叠乘、耀骑士临光限时25s落地爆发。"""
        from dataclasses import replace as dc_replace
        from combat_sim import CombatUnitSpec, EnemySpawn, EnemyTemplate, PlacedUnit, simulate_wave_combat
        from env import UnitInst

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=9201, focus_faction="卡西米尔")
        env.reset(seed=9201)
        cat = env.catalog
        m = next(mp for mp in cat.maps.values() if mp.high_tiles)
        route_t = next(t for t in m.ground_route_tiles if not t.is_sealed_ground)
        hi_t = m.high_tiles[0]
        full_board = tuple((dc, dr) for dc in range(-12, 13) for dr in range(-8, 9))
        full_cells = frozenset((c, r) for c in range(0, 14) for r in range(0, 10))

        # 1) 校验玛恩纳与耀骑士临光的真实面板/机制构建
        env.board = [
            UnitInst(spec=cat.operators["玛恩纳"], elite=True),
            UnitInst(spec=cat.operators["耀骑士临光"], elite=True),
        ]
        env.layers["卡西米尔"] = 0
        specs = {u.name: u for u in env._build_buffed_combat_units()}
        sp_ml = specs["玛恩纳"]
        sp_nl = specs["耀骑士临光"]

        self.assertTrue(sp_ml.liberator_mode)
        self.assertEqual(sp_ml.block, 0)
        self.assertEqual(sp_ml.skill_extra_block, 3)
        self.assertAlmostEqual(sp_ml.skill_factor, 1.0, places=5)
        self.assertAlmostEqual(sp_ml.skill_atk_mult, 3.20, places=5)

        self.assertAlmostEqual(sp_nl.skill_factor, 1.0, places=5)
        self.assertAlmostEqual(sp_nl.deploy_atk_mult, 2.60, places=5)
        self.assertAlmostEqual(sp_nl.deploy_atk_dur, 25.0, places=5)

        # 2) 玛恩纳解放者关技能期(t<20s)：0阻挡且绝不普攻，1血快跑敌兵也必须无伤穿过并漏怪；开技能期(init_cd=0)：立即阻挡并击杀！
        runner_1hp = EnemyTemplate(
            key="kaz_runner_1hp", name="一血快跑试探兵", hp=1.0, atk=10.0, defense=0.0, res=0.0,
            speed=1.5, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        runner_mid = EnemyTemplate(
            key="kaz_runner_mid", name="普通快跑试探兵", hp=1200.0, atk=10.0, defense=0.0, res=0.0,
            speed=1.5, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        upper_t = m.tiles.get((int(m.upper_route[1][0]), int(m.upper_route[1][1]))) or route_t
        ml_placed_off = PlacedUnit(
            unit=sp_ml, col=upper_t.col, row=upper_t.row, facing="right", is_high=False,
            attack_cells=full_cells,
        )
        res_ml_off = simulate_wave_combat(
            m, (ml_placed_off,), (EnemySpawn(0.0, "upper", runner_1hp),), dt=0.5, max_time=15.0,
        )
        self.assertEqual(res_ml_off.killed, 0)
        self.assertEqual(res_ml_off.leaks, 1)

        sp_ml_ready = dc_replace(sp_ml, periodic_skill_init_cd=0.0)
        ml_placed_on = PlacedUnit(
            unit=sp_ml_ready, col=upper_t.col, row=upper_t.row, facing="right", is_high=False,
            attack_cells=full_cells,
        )
        res_ml_on = simulate_wave_combat(
            m, (ml_placed_on,), (EnemySpawn(0.0, "upper", runner_mid),), dt=0.5, max_time=15.0,
        )
        self.assertEqual(res_ml_on.killed, 1)
        self.assertEqual(res_ml_on.leaks, 0)
        self.assertEqual(res_ml_on.unit_skill_casts, (1,))

        # 3) 耀骑士临光限时25秒落地爆发：8秒窗口内落地2.6倍可击杀 9×面板攻 木桩，30秒爆发结束后同8秒窗口绝无法击杀！
        thresh_hp = sp_nl.atk * 9.0
        dummy_zero_def = EnemyTemplate(
            key="nl_dummy", name="零甲测试木桩", hp=thresh_hp, atk=0.0, defense=0.0, res=0.0,
            speed=0.001, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        nl_placed = PlacedUnit(
            unit=sp_nl, col=upper_t.col, row=upper_t.row, facing="right", is_high=False,
            attack_cells=full_cells,
        )
        res_nl_early = simulate_wave_combat(
            m, (nl_placed,), (EnemySpawn(0.0, "upper", dummy_zero_def),), dt=0.5, max_time=8.5,
        )
        res_nl_late = simulate_wave_combat(
            m, (nl_placed,), (EnemySpawn(30.0, "upper", dummy_zero_def),), dt=0.5, max_time=38.5,
        )
        self.assertEqual(res_nl_early.killed, 1)
        self.assertEqual(res_nl_late.killed, 0)

        # 4) 6 卡西米尔 55% 真伤严格按面板攻击力 live_panel_a 结算，绝不叠乘 skill_factor=4.0！
        high_sf_kaz = CombatUnitSpec(
            name="高倍率卡西米尔测试员", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=1000.0, hp=3000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=4.0, regen_flat=0.0, no_heal=False, range_id="test", range_offsets=full_board,
            priority_score=20.0, anti_air=True, max_targets=1, is_kazimierz=True, kaz_base_atk=1000.0,
        )
        armor_dummy = EnemyTemplate(
            key="kaz_armor_dummy", name="万甲真伤校验桩", hp=500000.0, atk=0.0, defense=99999.0, res=99.0,
            speed=0.001, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_true_sf = simulate_wave_combat(
            m,
            (PlacedUnit(high_sf_kaz, hi_t.col, hi_t.row, "right", True, full_cells),),
            (EnemySpawn(0.0, "upper", armor_dummy),),
            kazimierz_stage=2,
            kazimierz_layers=0,
            dt=0.5,
            max_time=5.0,
        )
        # 5秒内约普攻 5 次：1人部署使面板攻=1000*(1+0.2)=1200，每击真伤=1200*0.55=660，5击总真伤约3300（若错乘sf=4.0则高达13200）
        self.assertGreater(res_true_sf.kazimierz_true_dmg_total, 2000.0)
        self.assertLess(res_true_sf.kazimierz_true_dmg_total, 5000.0)

    def test_v3_1_1_abyss_plus20_ethan_and_stack_boss_reward(self) -> None:
        """校验 2.8.01 终极模拟(+20)Boss 1.50x/去攻移速、6叙拉古强化、伊桑排除绝技+三合一晋升+全阵营翻牌，以及 stack_boss_reward & Wave 18。"""
        import batch_train_factions as btf
        from combat_sim import (
            ABYSS_V3_1_1_BOSS_HP_MULT,
            BOSS_V3_1_1_HP_SCALE,
            SIRACUSA_6_BAND_PROB,
            SIRACUSA_6_BAND_TRUE_BASE,
            SIRACUSA_6_BAND_TRUE_PER_STACK,
            WaveCatalog,
        )
        from env import ACT_BUY_START, ACT_END_BALANCED, ACT_SELL_START, ShopCard, UnitInst
        from rule_policy import StrongholdRulePolicy

        # 1) 终极模拟(+20)：全 15 回合敌人攻速/移速加成归零，Boss 读取官方独立 bloodPoint 血池（unaffectedByEnemyScale: true，不乘回合 hp_m）
        wc_abyss = WaveCatalog(self.data_dir, difficulty_mode="mode_multi_abyss")
        wc_hard = WaveCatalog(self.data_dir, difficulty_mode="mode_multi_hard")
        self.assertAlmostEqual(ABYSS_V3_1_1_BOSS_HP_MULT, 1.50, places=6)
        for rb in wc_abyss.round_buffs:
            self.assertEqual(rb[2], 0.0)
            self.assertEqual(rb[3], 1.0)
        guan_abyss = wc_abyss._build_enemy("enemy_9021_acduml_2", 15, True)
        self.assertAlmostEqual(guan_abyss.hp, 14079000.0, places=1)
        self.assertEqual(guan_abyss.life_points, 2)
        guan_hard = wc_hard._build_enemy("enemy_9021_acduml_2", 15, True)
        self.assertAlmostEqual(
            guan_hard.hp,
            float(wc_hard.boss_blood_points["enemy_9021_acduml_2"]["HARD"]),
            places=1,
        )
        jushou_abyss = wc_abyss._build_enemy("enemy_2124_dyjsfg", 14, True)
        self.assertAlmostEqual(jushou_abyss.hp, 2486250.0, places=1)
        self.assertEqual(jushou_abyss.life_points, 30)
        # 单人 20 难（mode_single_20）：绝不能静默回退到 1.50x ABYSS，必须精确还原为 ABYSS / 1.50
        wc_solo20 = WaveCatalog(self.data_dir, difficulty_mode="mode_single_20")
        self.assertAlmostEqual(wc_solo20._build_enemy("enemy_9013_acstmk", 14, True).hp, 4334000.0, places=1)
        self.assertAlmostEqual(wc_solo20._build_enemy("enemy_9021_acduml", 14, True).hp, 4410000.0, places=1)
        self.assertAlmostEqual(wc_solo20._build_enemy("enemy_2124_dyjsfg", 14, True).hp, 1657500.0, places=1)
        self.assertAlmostEqual(wc_solo20._build_enemy("enemy_9013_acstmk_2", 15, True).hp, 7182000.0, places=1)
        self.assertAlmostEqual(wc_solo20._build_enemy("enemy_9021_acduml_2", 15, True).hp, 9386000.0, places=1)
        for bk, bp_entry in wc_solo20.boss_blood_points.items():
            r_num = 15 if bk.endswith("_2") else 14
            expected_solo_hp = float(round(float(bp_entry["ABYSS"]) / ABYSS_V3_1_1_BOSS_HP_MULT))
            self.assertAlmostEqual(wc_solo20._build_enemy(bk, r_num, True).hp, expected_solo_hp, places=1)
        # 6 叙拉古 2.8.01 常量核验
        self.assertAlmostEqual(SIRACUSA_6_BAND_PROB, 0.65, places=4)
        self.assertAlmostEqual(SIRACUSA_6_BAND_TRUE_BASE, 1400.0, places=4)
        self.assertAlmostEqual(SIRACUSA_6_BAND_TRUE_PER_STACK, 12.0, places=4)

        # 2) 伊桑：场上 8 名精锐（绝技=8 > 炎=6）时 _most_common_covenant 必须排除「绝技」返回「炎」
        env_e = StrongholdRLEnv(data_dir=self.data_dir, seed=202612, focus_faction="炎", stack_boss_reward=True)
        env_e.reset(seed=202612)
        env_e.step(ACT_PICK_STRAT_START)
        env_e.level = 5
        env_e.money = 10
        yan_ops = [o for o in env_e.catalog.operators.values() if "炎" in o.core_covenants and not o.is_diy][:6]
        aux_ops = [o for o in env_e.catalog.operators.values() if "炎" not in o.all_covenants and o.name != "伊桑" and not o.is_diy][:2]
        env_e.board = [UnitInst(spec=o, elite=True) for o in (yan_ops + aux_ops)]
        env_e.bench = []
        self.assertEqual(env_e._covenant_counts().get("绝技"), 8)
        self.assertEqual(env_e._most_common_covenant(exclude_name="伊桑"), "炎")
        top_c, pool = env_e._ethan_draw_pool()
        self.assertEqual(top_c, "炎")
        self.assertTrue(pool and all("炎" in o.all_covenants and o.name != "伊桑" and o.tier <= 5 for o in pool))

        # 2b) 售出伊桑抽到第 3 张同名卡必须触发三合一并弹出晋升三选一 (allow_promo=True) + 正向奖励
        ethan_spec = env_e.catalog.operators["伊桑"]
        target_yan = pool[0]
        # 仅保留 target_yan 作为 炎 池唯一干员，其他阶保留非炎干员供晋升三选一正常发牌
        env_e.allowed_ops_by_tier = {
            t: (
                ([target_yan] if t == target_yan.tier else [])
                + [o for o in env_e.catalog.ops_by_tier[t] if "炎" not in o.all_covenants and o.name != "伊桑"][:4]
            )
            for t in range(1, 7)
        }
        env_e.bench = [
            UnitInst(spec=target_yan, elite=False),
            UnitInst(spec=target_yan, elite=False),
            UnitInst(spec=ethan_spec, elite=False),
        ]
        _, rew_e, _, _, info_e = env_e.step(ACT_SELL_START + 2)
        self.assertTrue(env_e.in_promo_shop)
        self.assertEqual(info_e["ethan_flips"], 1)
        self.assertEqual(info_e["ethan_focus_hits"], 1)
        self.assertGreater(rew_e, 0.1)

        # 2c) StrongholdRulePolicy 在非卡西米尔阵营（如 炎）端到端 select_action：高分买入伊桑→落板凳→下步立刻卖出抽炎卡
        env_r = StrongholdRLEnv(data_dir=self.data_dir, seed=202613, focus_faction="炎", stack_boss_reward=True)
        env_r.reset(seed=202613)
        env_r.step(ACT_PICK_STRAT_START)
        env_r.level = 4
        env_r.money = 3
        env_r.free_refreshes = 0
        env_r.upgrade_cost = 99
        env_r.board = [UnitInst(spec=o, elite=True) for o in (yan_ops + aux_ops)]
        env_r.bench = []
        off_op = aux_ops[0]
        env_r.shop = [
            ShopCard(slot=0, kind="operator", name="伊桑", tier=3, price=3, op_spec=ethan_spec),
            *[ShopCard(slot=si, kind="operator", name=off_op.name, tier=off_op.tier, price=3, op_spec=off_op, bought=True) for si in range(1, 6)],
        ]
        pol = StrongholdRulePolicy()
        eth_ev = pol._score_ethan_flip(env_r, ethan_spec, "炎", 3)
        self.assertGreaterEqual(eth_ev, 80.0)
        buy_act = pol.select_action(env_r)
        self.assertEqual(buy_act, ACT_BUY_START)
        env_r.step(buy_act)
        self.assertTrue(any(u.spec.name == "伊桑" for u in env_r.bench))
        sell_act = pol.select_action(env_r)
        ethan_idx = next(i for i, u in enumerate(env_r.bench) if u.spec.name == "伊桑")
        self.assertEqual(sell_act, ACT_SELL_START + ethan_idx)
        _, _, _, _, info_r = env_r.step(sell_act)
        self.assertEqual(info_r["ethan_flips"], 1)
        self.assertEqual(info_r["ethan_focus_hits"], 1)

        # 3) stack_boss_reward：R1–R14 漏光血仍锁 1 血继续推进、漏怪扣分极微弱、R15 击杀 Boss 与未击杀 Boss 分差巨大
        env_sb = StrongholdRLEnv(
            data_dir=self.data_dir, seed=202614, focus_faction="谢拉格",
            stage2_focus_weight=2.5, stack_boss_reward=True,
        )
        env_sb.reset(seed=202614)
        env_sb.step(ACT_PICK_STRAT_START)
        env_sb.hp = 2
        env_sb.round_num = 10
        env_sb.money = 0
        env_sb.board = []
        env_sb.bench = []
        lethal_mob = EnemyTemplate(
            key="sb_lethal", name="致死测试怪", hp=1e7, atk=100.0, defense=0.0, res=0.0,
            speed=10.0, interval=2.0, attack_range=0.0, arts=False, life_points=10, is_boss=False,
        )
        env_sb.current_spawns = (EnemySpawn(0.0, "upper", lethal_mob),)
        _, r_leak, done_r10, _, info_r10 = env_sb.step(ACT_END_BALANCED)
        self.assertFalse(done_r10)
        self.assertEqual(env_sb.hp, 1)
        self.assertTrue(info_r10["would_have_died"])
        # V7.1 红线分段扣血：hp_before=2 (<10) 触发 4x 倍率，R10 单回合扣血上限 10 -> -0.08 * 4 * 10 = -3.20
        self.assertAlmostEqual(r_leak, -3.20, places=4)

        # R15 杀 Boss vs 漏 Boss 奖励对比
        def _run_r15_boss(boss_hp: float) -> tuple[float, dict[str, Any]]:
            e = StrongholdRLEnv(
                data_dir=self.data_dir, seed=202615, focus_faction="炎",
                stage2_focus_weight=2.5, stack_boss_reward=True,
            )
            e.reset(seed=202615)
            e.step(ACT_PICK_STRAT_START)
            e.round_num = 15
            e.hp = 1
            e.money = 0
            e.layers["炎"] = 200
            e.board = [UnitInst(spec=o, elite=True) for o in yan_ops]
            e.bench = []
            bt = EnemyTemplate(
                key="sb_boss", name="测试Boss", hp=boss_hp, atk=10.0, defense=0.0, res=0.0,
                speed=0.5, interval=2.0, attack_range=0.0, arts=False, life_points=20, is_boss=True,
            )
            e.current_spawns = (EnemySpawn(0.0, "upper", bt),)
            _, r_end, d_end, _, inf = e.step(ACT_END_BALANCED)
            self.assertTrue(d_end)
            return r_end, inf

        rew_kill, inf_kill = _run_r15_boss(100.0)
        rew_miss, inf_miss = _run_r15_boss(1e10)
        self.assertTrue(inf_kill["cleared"] and inf_kill["r15_boss_cleared"])
        self.assertFalse(inf_miss["cleared"] or inf_miss["r15_boss_cleared"])
        self.assertGreater(rew_kill - rew_miss, 30.0)

        # 4) Wave 18 (v7_stackboss) 完整覆盖 10 大核心阵营且开启 --stack-boss-reward
        w18 = btf.select_target_specs("v7_stackboss", "")
        self.assertEqual(len(w18), 10)
        self.assertEqual(len({s.cn_name for s in w18}), 10)
        self.assertTrue(all(s.stack_boss_reward and s.enable_tile_placement and s.ppo_updates == 400 for s in w18))
        args_cli = btf.parse_args(["--wave", "v7_stackboss"])
        cmd0 = btf.build_train_command(
            w18[0], args_cli, mode="fresh",
            out_dir=(btf.ROOT_DIR / w18[0].out_dir_name).resolve(),
            init_from_path=Path("dummy_best.pt"),
            co_scheduled=True,
        )
        self.assertIn("--stack-boss-reward", cmd0)
        self.assertIn("--enable-tile-placement", cmd0)

    def test_ethan_virtual_covenant_obs_and_rule_instant_sell(self) -> None:
        from env import ACT_SELL_START, ShopCard, UnitInst
        from rule_policy import StrongholdRulePolicy

        env_off = StrongholdRLEnv(data_dir=self.data_dir, seed=202620, ethan_virtual_cov_obs=False)
        env_off.reset(seed=202620)
        env_off.step(ACT_PICK_STRAT_START)
        env_off.banned_core = set()
        cat = env_off.catalog
        env_off.allowed_ops_by_tier = {t: list(ops) for t, ops in cat.ops_by_tier.items()}
        ethan_spec = cat.operators["伊桑"]
        yan_ops = [o for o in cat.operators.values() if (not o.is_diy) and "炎" in o.core_covenants][:5]
        self.assertEqual(len(yan_ops), 5)

        # 1) 1本不触发虚拟阵营；2本及以上返回最高人数核心阵营，且绝不虚增真实 _covenant_counts (5 绝不变 6)
        env_off.level = 1
        env_off.board = [UnitInst(spec=o, elite=False) for o in yan_ops]
        env_off.bench = [UnitInst(spec=ethan_spec, elite=False)]
        self.assertIsNone(env_off.ethan_virtual_covenant())

        env_off.level = 3
        self.assertEqual(env_off.ethan_virtual_covenant(), "炎")
        counts_now = env_off._covenant_counts()
        self.assertEqual(counts_now.get("炎", 0), 5)
        active_map = dict(env_off._active_covenants(counts_now))
        self.assertNotEqual(active_map.get("炎"), 2)

        # 被 Ban 核心绝不作为虚拟阵营返回
        env_off.banned_core = {"炎"}
        self.assertNotEqual(env_off.ethan_virtual_covenant(), "炎")
        env_off.banned_core = set()

        # 2) ethan_virtual_cov_obs 开关对比：仅点亮商店槽伊桑的等效核心位/top_cov/syn_gain，维度不变
        shop_with_ethan = [
            ShopCard(slot=0, kind="operator", name="伊桑", tier=ethan_spec.tier, price=3, op_spec=ethan_spec),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        env_off.money = 10
        env_off.shop = [ShopCard(**c.__dict__) for c in shop_with_ethan]
        obs_off = env_off.get_obs()

        env_off.ethan_virtual_cov_obs = True
        obs_on = env_off.get_obs()
        self.assertEqual(obs_off.shape, obs_on.shape)
        changed = np.flatnonzero(np.abs(obs_on - obs_off) > 1e-6)
        self.assertGreaterEqual(len(changed), 3)
        self.assertTrue(np.all(obs_on[changed] >= obs_off[changed]))
        # 至少有一个 0->1 的核心 Multi-Hot 槽位被点亮
        self.assertTrue(any(obs_off[i] == 0.0 and obs_on[i] == 1.0 for i in changed))

        # 3) 规则引擎 1b 强优先即卖：整备区有伊桑且主阵营锁定为炎时，先卖伊桑再买高优消耗品
        env_off.focus_faction = "炎"
        doc_spec = cat.equipments["人事部文档"]
        env_off.shop = [
            ShopCard(slot=0, kind="equipment", name=doc_spec.name, tier=doc_spec.tier, price=2, eq_spec=doc_spec),
        ] + [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, 6)]
        env_off.bench = [UnitInst(spec=ethan_spec, elite=False)]
        pol = StrongholdRulePolicy()
        act = pol.select_action(env_off)
        self.assertEqual(act, ACT_SELL_START + 0)

    def test_v71_damage_cap_tiered_hp_aux_covenants_and_outcome_gated_stack(self) -> None:
        from combat_sim import EnemySpawn, EnemyTemplate
        from env import (
            ACT_END_BALANCED,
            HIGH_VALUE_AUX_COVENANTS,
            UnitInst,
            cap_round_hp_damage,
            hp_loss_tier_multiplier,
        )
        from train import _clear_rate_rank_key, compute_stack_boss_eval_score

        # 1) 官方 V3_1_1 单回合扣血上限：常规回合（R1–R13）统一封顶 10，Boss 回合（R14/R15）不设上限
        self.assertEqual(cap_round_hp_damage(1, 0), 0)
        self.assertEqual(cap_round_hp_damage(1, 4), 4)
        self.assertEqual(cap_round_hp_damage(5, 18), 10)
        self.assertEqual(cap_round_hp_damage(6, 7), 7)
        self.assertEqual(cap_round_hp_damage(13, 25), 10)
        self.assertEqual(cap_round_hp_damage(14, 30), 30)
        self.assertEqual(cap_round_hp_damage(15, 99), 99)

        # 2) 按扣血前血量单档查表（不跨档分段积分）：>20 -> 0x、10..20 -> 1x、<10 -> 4x
        self.assertEqual(hp_loss_tier_multiplier(30), 0.0)
        self.assertEqual(hp_loss_tier_multiplier(21), 0.0)
        self.assertEqual(hp_loss_tier_multiplier(20), 1.0)
        self.assertEqual(hp_loss_tier_multiplier(15), 1.0)
        self.assertEqual(hp_loss_tier_multiplier(10), 1.0)
        self.assertEqual(hp_loss_tier_multiplier(9), 4.0)
        self.assertEqual(hp_loss_tier_multiplier(1), 4.0)

        # 3) 精准/奥术/灵巧 与 10 大核心共享 1.2（通才）/ 0.8（专精）倍率；助力恒 0；支持 active_covenants 过滤
        self.assertEqual(HIGH_VALUE_AUX_COVENANTS, frozenset({"精准", "奥术", "灵巧"}))
        env_gen = StrongholdRLEnv(data_dir=self.data_dir, seed=202630, stack_boss_reward=True)
        env_gen.reset(seed=202630)
        env_gen.step(ACT_PICK_STRAT_START)
        before = dict(env_gen.layers)
        env_gen.layers["维多利亚"] = before.get("维多利亚", 0) + 10
        env_gen.layers["精准"] = before.get("精准", 0) + 10
        env_gen.layers["奥术"] = before.get("奥术", 0) + 10
        env_gen.layers["灵巧"] = before.get("灵巧", 0) + 10
        env_gen.layers["助力"] = before.get("助力", 0) + 50
        self.assertAlmostEqual(env_gen._score_layer_deltas(before), 40 * 1.2, places=6)
        self.assertAlmostEqual(
            env_gen._score_layer_deltas(before, active_covenants={"精准", "灵巧"}),
            20 * 1.2,
            places=6,
        )

        env_sp = StrongholdRLEnv(data_dir=self.data_dir, seed=202631, focus_faction="乌萨斯", stack_boss_reward=True)
        env_sp.reset(seed=202631)
        env_sp.step(ACT_PICK_STRAT_START)
        b_sp = dict(env_sp.layers)
        env_sp.layers["乌萨斯"] = b_sp.get("乌萨斯", 0) + 10
        env_sp.layers["精准"] = b_sp.get("精准", 0) + 10
        env_sp.layers["维多利亚"] = b_sp.get("维多利亚", 0) + 10
        self.assertAlmostEqual(env_sp._score_layer_deltas(b_sp), 10 * 1.6 + 10 * 0.8 + 10 * 0.8, places=6)

        # 4) 实战单回合扣血上限与单档倍率（不跨档积分：22 血掉 10 血按 22->0x 计 0 惩罚；15 血掉 10 按 1x=-0.80；9 血掉 10 按 4x=-3.20）
        def _leak_step(round_num: int, hp_start: int, raw_lp: int, stack_boss: bool) -> tuple[float, int, dict[str, Any]]:
            e = StrongholdRLEnv(data_dir=self.data_dir, seed=202632, stack_boss_reward=stack_boss)
            e.reset(seed=202632)
            e.step(ACT_PICK_STRAT_START)
            e.round_num = round_num
            e.hp = hp_start
            e.money = 0
            e.board = []
            e.bench = []
            mob = EnemyTemplate(
                key="cap_mob", name="封顶怪", hp=1e8, atk=10.0, defense=0.0, res=0.0,
                speed=12.0, interval=2.0, attack_range=0.0, arts=False, life_points=raw_lp, is_boss=False,
            )
            e.current_spawns = (EnemySpawn(0.0, "upper", mob),)
            _, rew, _, _, inf = e.step(ACT_END_BALANCED)
            return rew, e.hp, inf

        r_r3, hp_r3, inf_r3 = _leak_step(3, 25, 18, stack_boss=True)
        self.assertEqual(hp_r3, 15)  # R3 常规回合统一封顶扣 10
        self.assertEqual(inf_r3["hp_damage_taken"], 10)
        self.assertAlmostEqual(r_r3, 0.0, places=4)  # 25 > 20 -> 0x

        r_r8_hi, hp_r8_hi, _ = _leak_step(8, 22, 15, stack_boss=True)
        self.assertEqual(hp_r8_hi, 12)  # R8 封顶扣 10（22->12）
        self.assertAlmostEqual(r_r8_hi, 0.0, places=4)  # 扣血前 22 > 20，不跨档积分，直接 0x

        r_r8_mid, hp_r8_mid, _ = _leak_step(8, 15, 15, stack_boss=True)
        self.assertEqual(hp_r8_mid, 5)
        self.assertAlmostEqual(r_r8_mid, -0.80, places=4)  # 15 在 10..20 -> 1x = -0.08*10

        r_r8_low, hp_r8_low, _ = _leak_step(8, 9, 15, stack_boss=True)
        self.assertEqual(hp_r8_low, 1)  # stack_boss_reward R1–R14 锁 1 血
        self.assertAlmostEqual(r_r8_low, -3.20, places=4)  # 9 < 10 -> 4x = -0.32*10

        # 5) 10..20 血时健康叠层收益 > 1x 扣血惩罚；<10 血时 4x 扣血惩罚 > 单波叠层上限
        mid_stack_rew = min(1.45, (35 * 1.2) * 0.020)
        self.assertGreater(mid_stack_rew, 0.08 * 1.0 * 6)
        self.assertGreater(0.08 * 4.0 * 6, 1.45)

        # 6) 单人真实血量模式：hp_before >= 10 解锁防卖血断崖门控（R4 封顶扣 10，22 血按 0x 不扣惩罚）
        r_solo_hi, hp_solo_hi, _ = _leak_step(4, 22, 12, stack_boss=False)
        self.assertEqual(hp_solo_hi, 12)
        self.assertAlmostEqual(r_solo_hi, 0.0, places=4)
        r_solo_mid, hp_solo_mid, _ = _leak_step(4, 15, 12, stack_boss=False)
        self.assertEqual(hp_solo_mid, 5)
        self.assertAlmostEqual(r_solo_mid, -0.80, places=4)
        r_solo_low, hp_solo_low, _ = _leak_step(4, 8, 5, stack_boss=False)
        self.assertEqual(hp_solo_low, 3)
        self.assertAlmostEqual(r_solo_low, -1.60, places=4)

        # 7) Outcome-Gated 终局叠层门控 + 扣血封顶绝不把漏 Boss 误判为击杀
        cat = env_gen.catalog
        prec_ops = [o for o in cat.operators.values() if (not o.is_diy) and "精准" in o.all_covenants][:3]
        self.assertGreaterEqual(len(prec_ops), 2)

        def _r15_gen(boss_hp: float, prec_layers: int) -> tuple[float, dict[str, Any]]:
            e = StrongholdRLEnv(data_dir=self.data_dir, seed=202633, stack_boss_reward=True, stage2_focus_weight=0.55)
            e.reset(seed=202633)
            e.step(ACT_PICK_STRAT_START)
            e.round_num = 15
            e.hp = 25
            e.money = 0
            e.layers["精准"] = prec_layers
            e.layers["维多利亚"] = 300  # 未激活盟约，不应计入终局通才 stack_score
            e.board = [UnitInst(spec=o, elite=True) for o in prec_ops]
            e.bench = []
            bt = EnemyTemplate(
                key="og_boss", name="门控Boss", hp=boss_hp, atk=1.0, defense=0.0, res=0.0,
                speed=0.8, interval=2.0, attack_range=0.0, arts=False, life_points=30, is_boss=True,
            )
            e.current_spawns = (EnemySpawn(0.0, "upper", bt),)
            _, rew, done_flag, _, inf = e.step(ACT_END_BALANCED)
            self.assertTrue(done_flag)
            return rew, inf

        r_kill_hi, inf_kh = _r15_gen(100.0, 500)
        r_kill_lo, inf_kl = _r15_gen(100.0, 100)
        r_miss_hi, inf_mh = _r15_gen(1e10, 500)
        r_miss_lo, inf_ml = _r15_gen(1e10, 100)
        self.assertTrue(inf_kh["r15_boss_cleared"] and inf_kh["cleared"])
        self.assertFalse(inf_mh["r15_boss_cleared"] or inf_mh["cleared"])  # 漏 Boss 严格判未通关！
        self.assertEqual(inf_mh["hp"], 0)  # R15 Boss 回合不设扣血上限：25 - 30 -> 0
        # 击杀时 500 vs 100 精准层应兑现 100% 差额 (400 * 0.018 = 7.20)
        self.assertAlmostEqual(r_kill_hi - r_kill_lo, 7.20, delta=0.8)
        # 未击杀且削血约 0 时，500 vs 100 层差额被门控压到接近 0（<= 0.5）
        self.assertLess(r_miss_hi - r_miss_lo, 0.5)
        # 低层击杀 Boss 远高于高层漏 Boss（杜绝宁可输 Boss 也要贪叠层）
        self.assertGreater(r_kill_lo - r_miss_hi, 38.0)

        # 8) compute_stack_boss_eval_score 与 _clear_rate_rank_key 复现 W19 通才选模排序：@250(67%/651L) > @600(59%/673L) > @400(55%/688L)
        ev_250 = {"clear_rate": 0.67, "r14_clear_rate": 0.78, "r15_boss_dmg_ratio": 0.85, "avg_core_layers": 651.2, "avg_reward": 50.0, "core_6c_rates": {"维多利亚": 0.2, "乌萨斯": 0.1, "炎": 0.1}, "core_3c_rates": {"谢拉格": 0.3, "卡西米尔": 0.2}}
        ev_600 = {"clear_rate": 0.59, "r14_clear_rate": 0.72, "r15_boss_dmg_ratio": 0.80, "avg_core_layers": 673.4, "avg_reward": 55.0, "core_6c_rates": {"维多利亚": 0.2, "乌萨斯": 0.1, "炎": 0.1}, "core_3c_rates": {"谢拉格": 0.3, "卡西米尔": 0.2}}
        ev_400 = {"clear_rate": 0.55, "r14_clear_rate": 0.70, "r15_boss_dmg_ratio": 0.78, "avg_core_layers": 688.1, "avg_reward": 60.0, "core_6c_rates": {"维多利亚": 0.2, "乌萨斯": 0.1, "炎": 0.1}, "core_3c_rates": {"谢拉格": 0.3, "卡西米尔": 0.2}}
        s250 = compute_stack_boss_eval_score(ev_250, is_generalist=True, stage2_focus_weight=0.55)
        s600 = compute_stack_boss_eval_score(ev_600, is_generalist=True, stage2_focus_weight=0.55)
        s400 = compute_stack_boss_eval_score(ev_400, is_generalist=True, stage2_focus_weight=0.55)
        self.assertGreater(s250, s600)
        self.assertGreater(s600, s400)
        self.assertGreater(_clear_rate_rank_key(ev_250), _clear_rate_rank_key(ev_600))
        self.assertGreater(_clear_rate_rank_key(ev_600), _clear_rate_rank_key(ev_400))

    def test_v3_1_1_official_protocol_alignment(self) -> None:
        """全面校验 act3autochess@V3_1_1 (Client 2.8.01) 10 项 P0 与核心 P1 官方规则对齐，且 V7 维度契约不变。"""
        from combat_sim import (
            CombatUnitSpec,
            EnemySpawn,
            EnemyTemplate,
            PLACE_ON_RANGED_MELEE_OPS,
            PlacedUnit,
            PlacementSummary,
            can_place_unit_on_tile,
            simulate_wave_combat,
        )
        from env import (
            ACT_END_BALANCED,
            ACT_REFRESH,
            ADDON_BAN_ELIGIBLE_COVENANTS,
            BASE_UPGRADE_COSTS,
            EquipInst,
            NUM_ACTIONS,
            OBS_DIM,
            SHOP_SLOTS,
            SHOP_SLOTS_BY_LEVEL,
            ShopCard,
            UnitInst,
            get_equipment_price,
        )

        # 0) 严格保持 V6/V7 观测与动作契约不变（V6=879/28，V7=1227/56）
        self.assertEqual(OBS_DIM, 879)
        self.assertEqual(NUM_ACTIONS, 28)
        env_v7_chk = StrongholdRLEnv(data_dir=self.data_dir, seed=202690, enable_tile_placement=True)
        self.assertEqual(env_v7_chk.obs_dim, 1227)
        self.assertEqual(env_v7_chk.num_actions, 56)
        self.assertEqual(SHOP_SLOTS, 6)

        # 1) P0-#8 升本费用总计 49 金 + P1-#1 商店槽位与固定 1 装备槽 + 独立装备定价与 goldenOnly 排除
        self.assertEqual(BASE_UPGRADE_COSTS, {1: 5, 2: 8, 3: 11, 4: 12, 5: 13})
        self.assertEqual(sum(BASE_UPGRADE_COSTS.values()), 49)
        self.assertEqual(SHOP_SLOTS_BY_LEVEL, {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 6})

        env = StrongholdRLEnv(data_dir=self.data_dir, seed=202691)
        env.reset(seed=202691)
        env.step(ACT_PICK_STRAT_START)
        cat = env.catalog
        self.assertEqual(get_equipment_price(cat.equipments["天马之枪"]), 3)
        self.assertEqual(get_equipment_price(cat.equipments["人事部文档"]), 4)
        for g_name in ("不退者卫护系统", "动能轰击弩", "汲取者之镰", "驱逐者防暴装备", "天马之耀"):
            self.assertTrue(cat.equipments[g_name].shop_excluded)
            self.assertNotIn(cat.equipments[g_name], cat.shop_equip_pool(6))
        for lv, expected_open in SHOP_SLOTS_BY_LEVEL.items():
            env.level = lv
            env._miracle_100_unlocked = True
            env._gnosis_special_refreshes = [1]
            env._roll_shop(allow_equip=True)
            open_cards = env.shop[:expected_open]
            self.assertTrue(all(not c.bought for c in open_cards))
            self.assertEqual(sum(1 for c in open_cards if c.kind == "equipment"), 1)
            self.assertEqual(open_cards[-1].kind, "equipment")
            self.assertEqual(open_cards[-1].price, get_equipment_price(open_cards[-1].eq_spec))
            self.assertTrue(all(c.bought for c in env.shop[expected_open:]))

        # 2) P1-#2 副盟约 5-Ban 仅剔除无核心盟约且全副盟约被 Ban 的干员，绝不误杀核心干员
        self.assertEqual(len(env.banned_add), 5)
        self.assertTrue(env.banned_add.issubset(set(ADDON_BAN_ELIGIBLE_COVENANTS)))
        for t in range(1, 7):
            for op in env.allowed_ops_by_tier[t]:
                if not op.core_covenants and op.all_covenants:
                    self.assertFalse(all(c in env.banned_add for c in op.all_covenants))

        # 3) P0-#2 单人模式 R15 漏掉 lpr=2 的 Boss 且剩余血量 > 0 时，绝不能误判通关！
        env_solo = StrongholdRLEnv(data_dir=self.data_dir, seed=202692, stack_boss_reward=False)
        env_solo.reset(seed=202692)
        env_solo.step(ACT_PICK_STRAT_START)
        env_solo.round_num = 15
        env_solo.hp = 25
        env_solo.money = 0
        env_solo.board = []
        env_solo.bench = []
        boss_lpr2 = EnemyTemplate(
            key="boss_leak_chk", name="低扣血Boss", hp=1e9, atk=1.0, defense=0.0, res=0.0,
            speed=10.0, interval=2.0, attack_range=0.0, arts=False, life_points=2, is_boss=True,
        )
        env_solo.current_spawns = (EnemySpawn(0.0, "upper", boss_lpr2),)
        _, rew_solo_leak, done_solo, _, inf_solo = env_solo.step(ACT_END_BALANCED)
        self.assertTrue(done_solo)
        self.assertEqual(inf_solo["hp"], 23)
        self.assertFalse(inf_solo["r15_boss_cleared"])
        self.assertFalse(inf_solo["cleared"])
        self.assertLess(rew_solo_leak, 0.0)

        # 4) P0-#4 band_kjerag2 第 4 回合赠耶拉三合一晋升商店不被 _roll_shop 覆写 + 冻结解冻补空槽
        env_kj = StrongholdRLEnv(data_dir=self.data_dir, seed=202693, force_strategy="band_kjerag2")
        env_kj.reset(seed=202693)
        env_kj.step(ACT_PICK_STRAT_START)
        env_kj.strategy_id = "band_kjerag2"
        env_kj.round_num = 3
        env_kj.level = 3
        env_kj.money = 0
        yera = cat.operators["耶拉"]
        env_kj.bench = [UnitInst(spec=yera, elite=False), UnitInst(spec=yera, elite=False)]
        env_kj.board = []
        weak_mob = EnemyTemplate(
            key="w_mob", name="测试小怪", hp=10.0, atk=0.0, defense=0.0, res=0.0,
            speed=10.0, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        env_kj.current_spawns = (EnemySpawn(0.0, "upper", weak_mob),)
        env_kj.step(ACT_END_BALANCED)
        self.assertEqual(env_kj.round_num, 4)
        self.assertTrue(env_kj.in_promo_shop)
        self.assertTrue(any(u.spec.name == "耶拉" and u.elite for u in env_kj._all_units()))

        # 冻结解冻保留未买卡并补齐已买空槽
        env_frz = StrongholdRLEnv(data_dir=self.data_dir, seed=202694)
        env_frz.reset(seed=202694)
        env_frz.step(ACT_PICK_STRAT_START)
        env_frz.level = 2  # open_slots = 5
        env_frz._roll_shop(allow_equip=True)
        kept_name = env_frz.shop[0].name
        env_frz.shop[1].bought = True
        env_frz.shop[4].bought = True
        env_frz.frozen = True
        env_frz.money = 0
        env_frz.board = []
        env_frz.bench = []
        env_frz.current_spawns = (EnemySpawn(0.0, "upper", weak_mob),)
        env_frz.step(ACT_END_BALANCED)
        self.assertFalse(env_frz.frozen)
        self.assertEqual(env_frz.shop[0].name, kept_name)
        self.assertFalse(env_frz.shop[0].bought)
        self.assertFalse(env_frz.shop[1].bought)
        self.assertFalse(env_frz.shop[4].bought)
        self.assertEqual(env_frz.shop[4].kind, "equipment")

        # 5) P0-#5 p_witness_kill 不再被重复重置 + 精锐荒芜拉普兰德仅计叙拉古击杀
        env_sr = StrongholdRLEnv(data_dir=self.data_dir, seed=202695)
        env_sr.reset(seed=202695)
        env_sr.step(ACT_PICK_STRAT_START)
        env_sr.board = [
            UnitInst(spec=cat.operators["荒芜拉普兰德"], elite=True),
            UnitInst(spec=cat.operators["伺夜"], elite=False),
            UnitInst(spec=cat.operators["拉普兰德"], elite=False),
        ]
        sr_specs = {s.name: s for s in env_sr._build_buffed_combat_units()}
        self.assertTrue(sr_specs["伺夜"].witness_kill_in_range)
        self.assertTrue(sr_specs["拉普兰德"].witness_kill_in_range)

        m = next(mp for mp in cat.maps.values() if any(t.is_high for t in mp.tiles.values()))
        full_cells = frozenset((c, r) for c in range(-2, 12) for r in range(-2, 8))
        killer_non_sira = CombatUnitSpec(
            name="非叙拉古输出", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=99999.0, hp=5000.0, defense=200.0, res=0.0, interval=0.5, aspd=200.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True, is_siracusa=False,
        )
        zero_sira = CombatUnitSpec(
            name="荒芜拉普兰德", tier=6, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=0.0, hp=5000.0, defense=200.0, res=0.0, interval=5.0, aspd=100.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True, is_siracusa=True, unit_covs=("叙拉古", "奥术"),
        )
        zero_ang = CombatUnitSpec(
            name="安哲拉", tier=2, elite=False, is_melee=False, is_healer=False, is_arts=False,
            atk=0.0, hp=5000.0, defense=200.0, res=0.0, interval=5.0, aspd=100.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True, is_aegir=True, witness_kill_in_range=True, unit_covs=("阿戈尔", "助力"),
        )
        dummy_foe = EnemyTemplate(
            key="f_die", name="脆皮怪", hp=100.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.2, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False,
        )
        res_kills = simulate_wave_combat(
            m,
            (
                PlacedUnit(killer_non_sira, 1, 1, "right", False, full_cells),
                PlacedUnit(zero_sira, 2, 1, "right", False, full_cells),
                PlacedUnit(zero_ang, 3, 1, "right", False, full_cells),
            ),
            (EnemySpawn(0.0, "upper", dummy_foe), EnemySpawn(0.2, "upper", dummy_foe)),
            dt=0.25,
            max_time=10.0,
        )
        self.assertEqual(res_kills.killed, 2)
        self.assertEqual(res_kills.unit_direct_kills[0], 2)
        self.assertEqual(res_kills.unit_direct_kills[1], 0)
        self.assertEqual(res_kills.unit_direct_kills[2], 0)  # P0-#6 安哲拉非 killer 不得蹭击杀！
        self.assertEqual(res_kills.siracusa_kills, 0)        # 非叙拉古击杀不计入 siracusa_kills

        # 6) P0-#3 阿戈尔两阶段 BFS 互吞不死循环 + 死亡回调先于 6 阿戈尔复活 + 吞噬加攻为终值加法
        ag_a = CombatUnitSpec(
            name="乌尔比安", tier=6, elite=True, is_melee=True, is_healer=False, is_arts=False,
            atk=1000.0, hp=20000.0, defense=200.0, res=0.0, interval=1.5, aspd=100.0, block=2,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="1-1", range_offsets=((0, 0),),
            priority_score=20.0, anti_air=False, is_aegir=True, aegir_base_atk=1000.0, aegir_base_block=2,
        )
        ag_b = CombatUnitSpec(
            name="安哲拉", tier=2, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=400.0, hp=1000.0, defense=100.0, res=0.0, interval=1.5, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="1-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=False, is_aegir=True, aegir_base_atk=400.0, aegir_base_block=1,
        )
        res_mut = simulate_wave_combat(
            m,
            (
                PlacedUnit(ag_a, 1, 1, "right", False, full_cells),
                PlacedUnit(ag_b, 2, 1, "left", False, full_cells),
            ),
            (EnemySpawn(0.0, "upper", dummy_foe),),
            aegir_stage=2,
            aegir_layers=20,
            dt=0.25,
            max_time=5.0,
        )
        self.assertEqual(res_mut.aegir_devour_count, 1)
        self.assertEqual(res_mut.aegir_devour_layers, 2)
        self.assertEqual(res_mut.aegir_revives, 1)
        self.assertGreaterEqual(res_mut.unit_direct_kills[0], 1)

        # 7) P0-#7 band_cannot 无上限结转 + P0-#10 绝技 5 精锐不再重复乘 skill_mult
        env_cn = StrongholdRLEnv(data_dir=self.data_dir, seed=202696, allowed_strategies=("band_cannot",))
        env_cn.reset(seed=202696)
        env_cn.step(ACT_PICK_STRAT_START)
        env_cn.strategy_id = "band_cannot"
        env_cn.round_num = 2
        env_cn.money = 12
        env_cn.board = []
        env_cn.bench = []
        env_cn.current_spawns = (EnemySpawn(0.0, "upper", weak_mob),)
        _, _, _, _, inf_cn = env_cn.step(ACT_END_BALANCED)
        self.assertEqual(inf_cn["gold_wasted"], 0)
        expected_inc_r3 = env_cn.catalog.round_income.get(3, 11)
        self.assertEqual(env_cn.money, expected_inc_r3 + 12 + 1)

        env_jj = StrongholdRLEnv(data_dir=self.data_dir, seed=202697)
        env_jj.reset(seed=202697)
        env_jj.step(ACT_PICK_STRAT_START)
        elites_pool = [o for o in cat.operators.values() if not o.is_diy and o.name != "锏"][:5]
        env_jj.board = [UnitInst(spec=o, elite=True) for o in elites_pool[:3]]
        sf_3 = env_jj._build_buffed_combat_units()[0].skill_factor
        env_jj.board = [UnitInst(spec=o, elite=True) for o in elites_pool[:5]]
        sf_5 = env_jj._build_buffed_combat_units()[0].skill_factor
        self.assertAlmostEqual(sf_3, sf_5, places=5)

        # 8) 核心 P1：高台近战豁免 / 3 奥术减高抗且 0 抗下限不转负 / 6 伊比利亚单目标不自弹 / 策略替换与边界 / 调和不扩散补剂与推荐信
        hi_tile = next(t for t in m.tiles.values() if t.is_high)
        for nm in PLACE_ON_RANGED_MELEE_OPS:
            if nm in cat.operators:
                self.assertTrue(can_place_unit_on_tile(UnitInst(spec=cat.operators[nm], elite=False).to_combat_spec(), hi_tile))
        self.assertFalse(can_place_unit_on_tile(UnitInst(spec=cat.operators["角峰"], elite=False).to_combat_spec(), hi_tile))

        # 3 奥术按官方 MAGIC_RESISTANCE 默认下限 0 结算：能显著削减高法抗靶（60 -> 20），且对 0 法抗靶绝不降为负法抗反向增伤！
        fast_arts = CombatUnitSpec(
            name="测试法伤", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=True,
            atk=1000.0, hp=5000.0, defense=100.0, res=0.0, interval=0.5, aspd=200.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True,
        )
        tank_0res = EnemyTemplate(
            key="arc_t", name="零抗靶", hp=200000.0, atk=0.0, defense=0.0, res=0.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=True,
        )
        tank_60res = EnemyTemplate(
            key="arc_t60", name="高抗靶", hp=200000.0, atk=0.0, defense=0.0, res=60.0,
            speed=0.01, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=True,
        )
        r_no_arc0 = simulate_wave_combat(m, (PlacedUnit(fast_arts, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_0res),), arcane_stage=0, arcane_layers=0, dt=0.25, max_time=15.0)
        r_arc3_0 = simulate_wave_combat(m, (PlacedUnit(fast_arts, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_0res),), arcane_stage=2, arcane_layers=200, dt=0.25, max_time=15.0)
        self.assertAlmostEqual(r_arc3_0.boss_hp_remaining, r_no_arc0.boss_hp_remaining, delta=1e-3)
        r_no_arc60 = simulate_wave_combat(m, (PlacedUnit(fast_arts, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_60res),), arcane_stage=0, arcane_layers=0, dt=0.25, max_time=15.0)
        r_arc3_60 = simulate_wave_combat(m, (PlacedUnit(fast_arts, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_60res),), arcane_stage=2, arcane_layers=200, dt=0.25, max_time=15.0)
        self.assertLess(r_arc3_60.boss_hp_remaining, r_no_arc60.boss_hp_remaining - 5000.0)

        # 6 伊比利亚单目标绝不自弹射
        ib_solo = CombatUnitSpec(
            name="蓝毒", tier=2, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=1000.0, hp=5000.0, defense=100.0, res=0.0, interval=0.5, aspd=200.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True, is_iberia=True,
        )
        r_ib_1 = simulate_wave_combat(m, (PlacedUnit(ib_solo, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_0res),), iberia_stage=2, iberia_layers=50, dt=0.25, max_time=12.0, rng_seed=77)
        self.assertEqual(r_ib_1.iberia_bounces, 0)

        # band_siracusa 免费首次刷新也返 +1 金；奇迹在已有待用免费刷新时不叠加
        env_ref = StrongholdRLEnv(data_dir=self.data_dir, seed=202698, allowed_strategies=("band_siracusa",))
        env_ref.reset(seed=202698)
        env_ref.step(ACT_PICK_STRAT_START)
        env_ref.strategy_id = "band_siracusa"
        env_ref.money = 3
        env_ref.free_refreshes = 2
        mira_ops = [o for o in cat.operators.values() if not o.is_diy and "奇迹" in o.all_covenants][:2]
        env_ref.board = [UnitInst(spec=o, elite=False) for o in mira_ops]
        env_ref.layers["奇迹"] = 999
        env_ref.step(ACT_REFRESH)
        self.assertEqual(env_ref.money, 4)          # 免费首刷仍返 +1 金
        self.assertEqual(env_ref.free_refreshes, 1) # 扣 1 后仍剩 1（>0），奇迹跳过不叠加

        # band_ioleta 取消 0.70 封顶（8 精锐 = +80%）
        env_io = StrongholdRLEnv(data_dir=self.data_dir, seed=202699, allowed_strategies=("band_ioleta",))
        env_io.reset(seed=202699)
        env_io.step(ACT_PICK_STRAT_START)
        env_io.strategy_id = "band_ioleta"
        eight_ops = [o for o in cat.operators.values() if not o.is_diy and not o.core_covenants][:8]
        if len(eight_ops) < 8:
            seen_c: set[str] = set()
            eight_ops = []
            for o in cat.operators.values():
                if o.is_diy or o.name in ("浊心斯卡蒂", "阿米娅", "哈洛德", "怒潮凛冬"):
                    continue
                if any(c in seen_c for c in o.core_covenants):
                    continue
                eight_ops.append(o)
                seen_c.update(o.core_covenants)
                if len(eight_ops) == 8:
                    break
        env_io.board = [UnitInst(spec=o, elite=True) for o in eight_ops]
        u0_base = env_io.board[0].to_combat_spec().atk
        u0_buff = env_io._build_buffed_combat_units()[0].atk
        # 含 3 绝技 +30% 与 8 精锐 +80%（若仍封顶 70% 则仅 2.00x 而非 >=2.10x）
        self.assertGreaterEqual(u0_buff / u0_base, 2.09)

        # 调和佩戴卫戍推荐信不再扩散到其他核心盟约
        env_th = StrongholdRLEnv(data_dir=self.data_dir, seed=202700)
        env_th.reset(seed=202700)
        env_th.step(ACT_PICK_STRAT_START)
        amiya_op = cat.operators["阿米娅"]
        yan_ops = [o for o in cat.operators.values() if not o.is_diy and "炎" in o.core_covenants and o.name not in ("风絮", "夕")][:3]
        env_th.board = [
            UnitInst(spec=amiya_op, elite=False, equips=[EquipInst(spec=cat.equipments["卫戍推荐信"], elite=False)]),
            *[UnitInst(spec=o, elite=False) for o in yan_ops],
        ]
        env_th.layers = {c: 0 for c in cat.all_covenants}
        yan_before_no_rec = 0
        env_th.board[0].equips = []
        env_th._prepare_pre_combat_ctx()
        yan_before_no_rec = env_th.layers["炎"]
        env_th.layers = {c: 0 for c in cat.all_covenants}
        env_th.board[0].equips = [EquipInst(spec=cat.equipments["卫戍推荐信"], elite=False)]
        env_th._prepare_pre_combat_ctx()
        self.assertEqual(env_th.layers["炎"], yan_before_no_rec)

        # 6 炎 5 种独立元素槽与 band_closeout 接受「夕」
        yan_fast = CombatUnitSpec(
            name="炎测试", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=5000.0, hp=5000.0, defense=100.0, res=0.0, interval=0.5, aspd=200.0, block=0,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="3-1", range_offsets=((0, 0),),
            priority_score=10.0, anti_air=True, is_yan=True,
        )
        r_yan = simulate_wave_combat(m, (PlacedUnit(yan_fast, 1, 1, "right", False, full_cells),), (EnemySpawn(0.0, "upper", tank_0res),), yan_stage=2, yan_layers=100, dt=0.25, max_time=15.0, rng_seed=123)
        self.assertGreater(r_yan.yan_elem_bursts, 0)

        # 6 乌萨斯仅阻挡期间每秒法伤（非阻挡 extra_arts_ratio 为 0，ursus_block_arts_ratio > 0）
        env_ur = StrongholdRLEnv(data_dir=self.data_dir, seed=202702)
        env_ur.reset(seed=202702)
        env_ur.step(ACT_PICK_STRAT_START)
        ursus_6 = [o for o in cat.operators.values() if not o.is_diy and "乌萨斯" in o.core_covenants][:6]
        env_ur.board = [UnitInst(spec=o, elite=False) for o in ursus_6]
        env_ur.layers["乌萨斯"] = 40
        ur_sp = env_ur._build_buffed_combat_units()[0]
        self.assertTrue(ur_sp.is_ursus)
        self.assertGreater(ur_sp.ursus_block_arts_ratio, 0.59)
        self.assertEqual(ur_sp.extra_arts_ratio, 0.0)

        # 灵巧光环：<40 层 wide=False(4邻格)，>=40 层 wide=True(8邻格)
        env_sk = StrongholdRLEnv(data_dir=self.data_dir, seed=202703)
        env_sk.reset(seed=202703)
        env_sk.step(ACT_PICK_STRAT_START)
        sk_ops = [o for o in cat.operators.values() if not o.is_diy and "灵巧" in o.all_covenants][:2]
        env_sk.board = [UnitInst(spec=o, elite=False) for o in sk_ops]
        env_sk.layers["灵巧"] = 20
        sp_sk_lo = env_sk._build_buffed_combat_units()[0]
        self.assertAlmostEqual(sp_sk_lo.skillful_aura_aspd, 30.0, places=4)
        self.assertFalse(sp_sk_lo.skillful_aura_wide)
        env_sk.layers["灵巧"] = 45
        sp_sk_hi = env_sk._build_buffed_combat_units()[0]
        self.assertAlmostEqual(sp_sk_hi.skillful_aura_aspd, 55.0, places=4)
        self.assertTrue(sp_sk_hi.skillful_aura_wide)

        # band_victoria 6 维替换常规每件 +40%/+80%（双精锐装 +160% 变为 +45% 邻格光环，不双吃叠加！）
        env_vc = StrongholdRLEnv(data_dir=self.data_dir, seed=202704)
        env_vc.reset(seed=202704)
        env_vc.step(ACT_PICK_STRAT_START)
        vic_6 = [o for o in cat.operators.values() if not o.is_diy and "维多利亚" in o.core_covenants][:6]
        t1_eq = cat.equipments["维式重锤"]
        env_vc.board = [
            UnitInst(spec=vic_6[0], elite=False, equips=[EquipInst(spec=t1_eq, elite=True), EquipInst(spec=t1_eq, elite=True)]),
            *[UnitInst(spec=o, elite=False) for o in vic_6[1:]],
        ]
        env_vc.strategy_id = "band_cannot"
        atk_std_6v = env_vc._build_buffed_combat_units()[0].atk
        env_vc.strategy_id = "band_victoria"
        atk_band_6v = env_vc._build_buffed_combat_units()[0].atk
        self.assertLess(atk_band_6v, atk_std_6v)

        env_xi = StrongholdRLEnv(data_dir=self.data_dir, seed=202701, force_strategy="band_closeout")
        env_xi.reset(seed=202701)
        env_xi.step(ACT_PICK_STRAT_START)
        env_xi.strategy_id = "band_closeout"
        env_xi.money = 9
        env_xi.closeout_cost = 9
        env_xi.board = [UnitInst(spec=cat.operators["夕"], elite=False)]
        env_xi.bench = []
        t1_op = cat.ops_by_tier[1][0]
        env_xi.shop = [
            ShopCard(slot=s, kind="operator", name=t1_op.name, tier=1, price=2, op_spec=t1_op)
            if s < 3
            else ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True)
            for s in range(SHOP_SLOTS)
        ]
        env_xi._maybe_trigger_closeout()
        self.assertTrue(env_xi._closeout_used_this_round)
        self.assertTrue(all(c.bought for c in env_xi.shop[:3]))

    def test_solo20_locked1hp_negative_hp_penalty_and_r14_primary_clear(self) -> None:
        """校验单人 20 难缓存隔离、锁 1 血负血持续重罚（virtual_hp 可为负数）以及 R14 正式通关/R15 隐秘核心奖励口径。"""
        from combat_sim import EnemySpawn, EnemyTemplate
        from env import (
            ACT_END_BALANCED,
            ACT_PICK_STRAT_START,
            GameCatalog,
            StrongholdRLEnv,
            UnitInst,
            compute_signed_hp_penalty,
        )
        from train import _clear_rate_rank_key, compute_stack_boss_eval_score

        # 1) 分段负血惩罚精确核算
        self.assertAlmostEqual(compute_signed_hp_penalty(25, 5), -0.20, places=5)
        self.assertAlmostEqual(compute_signed_hp_penalty(5, 10), -(5 * 0.22 + 5 * 0.38 + 4.0), places=5)
        self.assertAlmostEqual(compute_signed_hp_penalty(-5, 10), -(10 * 0.38), places=5)
        self.assertAlmostEqual(compute_signed_hp_penalty(5, 30, is_bonus_round=True), -1.5, places=5)
        self.assertAlmostEqual(compute_signed_hp_penalty(15, 30, max_penalty_dmg=10), -(5 * 0.10 + 5 * 0.22 + 4.0), places=5)

        # 2) difficulty_mode="mode_single_20" 与默认 mode_multi_abyss 缓存严格隔离
        env_s = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=202801,
            stack_boss_reward=True,
            smooth_boss_reward=True,
            difficulty_mode="mode_single_20",
            negative_hp_penalty=True,
            r14_primary_clear=True,
        )
        self.assertEqual(env_s.catalog.waves.difficulty_mode, "mode_single_20")
        self.assertEqual(GameCatalog.load(self.data_dir).waves.difficulty_mode, "mode_multi_abyss")
        self.assertAlmostEqual(env_s.catalog.waves._build_enemy("enemy_9013_acstmk", 14, True).hp, 4334000.0, places=1)

        # 3) 锁 1 血继续练后期 + 虚拟负血持续扣分（不中断对局）
        env_s.reset(seed=202801)
        env_s.step(ACT_PICK_STRAT_START)
        env_s.round_num = 10
        env_s.hp = 5
        env_s.virtual_hp = 5
        env_s.money = 0
        env_s.board = []
        env_s.bench = []
        leak10 = EnemyTemplate(
            key="leak10", name="十血漏怪", hp=1e9, atk=1.0, defense=0.0, res=0.0,
            speed=10.0, interval=2.0, attack_range=0.0, arts=False, life_points=10, is_boss=False,
        )
        env_s.current_spawns = (EnemySpawn(0.0, "upper", leak10),)
        _, rew_cross0, done1, _, inf1 = env_s.step(ACT_END_BALANCED)
        self.assertFalse(done1)
        self.assertEqual(inf1["hp"], 1)
        self.assertEqual(inf1["virtual_hp"], -5)
        self.assertTrue(inf1["would_have_died"])
        self.assertTrue(inf1["died_by_r14"])
        self.assertLess(rew_cross0, -6.5)

        env_s.money = 0
        env_s.current_spawns = (EnemySpawn(0.0, "upper", leak10),)
        _, rew_neg, done2, _, inf2 = env_s.step(ACT_END_BALANCED)
        self.assertFalse(done2)
        self.assertEqual(inf2["hp"], 1)
        self.assertEqual(inf2["virtual_hp"], -15)
        self.assertLess(rew_neg, -3.5)

        # 4) 真存活打过 R14 即正式通关：即使 R15 隐秘核心漏怪跌破 0 血，real_r14_cleared 与 cleared 仍为 True！
        env_win = StrongholdRLEnv(
            data_dir=self.data_dir,
            seed=202802,
            stack_boss_reward=True,
            smooth_boss_reward=True,
            difficulty_mode="mode_single_20",
            negative_hp_penalty=True,
            r14_primary_clear=True,
        )
        env_win.reset(seed=202802)
        env_win.step(ACT_PICK_STRAT_START)
        env_win.round_num = 14
        env_win.hp = 12
        env_win.virtual_hp = 12
        env_win.money = 0
        cat = env_win.catalog
        env_win.board = [UnitInst(spec=cat.operators["玛恩纳"], elite=True)]
        env_win.bench = []
        tiny_boss = EnemyTemplate(
            key="tiny_r14_boss", name="脆皮R14首领", hp=100.0, atk=1.0, defense=0.0, res=0.0,
            speed=0.2, interval=2.0, attack_range=0.0, arts=False, life_points=30, is_boss=True,
        )
        env_win.current_spawns = (EnemySpawn(0.0, "upper", tiny_boss),)
        _, rew_r14_alive, done_r14, _, inf_r14 = env_win.step(ACT_END_BALANCED)
        self.assertFalse(done_r14)
        self.assertTrue(inf_r14["r14_boss_cleared"])
        self.assertTrue(inf_r14["real_r14_cleared"])
        self.assertGreater(rew_r14_alive, 25.0)  # prog(+5) + kill(+16) + alive(+8)

        # 进入 R15 隐秘核心：即便被 R15 漏掉 30 血，也不剥夺 R14 正式通关，且仅受轻度奖励回合扣分
        env_win.money = 0
        env_win.board = []
        huge_r15 = EnemyTemplate(
            key="huge_r15_boss", name="隐秘核心首领", hp=1e9, atk=1.0, defense=0.0, res=0.0,
            speed=10.0, interval=2.0, attack_range=0.0, arts=False, life_points=30, is_boss=True,
        )
        env_win.current_spawns = (EnemySpawn(0.0, "upper", huge_r15),)
        _, rew_r15_miss, done_r15, _, inf_r15 = env_win.step(ACT_END_BALANCED)
        self.assertTrue(done_r15)
        self.assertTrue(inf_r15["real_r14_cleared"])
        self.assertTrue(inf_r15["cleared"])
        self.assertFalse(inf_r15["r15_boss_cleared"])
        self.assertGreater(rew_r15_miss, -2.5)  # 绝不触发 -4.0 暴毙重罚

        # 5) train.py R14 主通关选模评分与排序键
        s_hi = compute_stack_boss_eval_score(
            {"clear_rate": 0.45, "r14_clear_rate": 0.55, "r15_clear_rate": 0.10, "r14_boss_dmg_ratio": 0.80},
            is_generalist=True,
            r14_primary_clear=True,
        )
        s_lo = compute_stack_boss_eval_score(
            {"clear_rate": 0.25, "r14_clear_rate": 0.55, "r15_clear_rate": 0.15, "r14_boss_dmg_ratio": 0.80},
            is_generalist=True,
            r14_primary_clear=True,
        )
        self.assertGreater(s_hi, s_lo)
        k_hi = _clear_rate_rank_key(
            {"clear_rate": 0.45, "r14_clear_rate": 0.55, "r15_clear_rate": 0.10, "avg_reward": 12.0},
            r14_primary_clear=True,
        )
        k_lo = _clear_rate_rank_key(
            {"clear_rate": 0.30, "r14_clear_rate": 0.60, "r15_clear_rate": 0.20, "avg_reward": 20.0},
            r14_primary_clear=True,
        )
        self.assertGreater(k_hi, k_lo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
