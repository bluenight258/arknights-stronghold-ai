"""
V8 下一代训练与推理栈（P0 + P1 + P2）完整回归与契约单测（test_v8_nextgen.py）
- 纯 NumPy/环境/实机大脑/编排器测试在无 PyTorch 环境即可全量运行；
- PyTorch 架构、V7->V8 零破坏热迁移与 ONNX opset 17 导出测试自动在安装 torch 的环境激活。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RL_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = RL_DIR.parent
MAA_DIR = WORKSPACE_DIR / "stronghold_maa"
for _p in (RL_DIR, WORKSPACE_DIR, MAA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from combat_sim import (
    CombatUnitSpec,
    EnemySpawn,
    EnemyTemplate,
    PlacedUnit,
    TacticalPlacer,
    can_place_unit_on_tile,
    compute_attack_cells,
    search_lookahead_placement,
    simulate_wave_combat,
)
from env import (
    ACQUIRE_EQUIP_BY_OP,
    ACT_END_BALANCED,
    ACT_PLACE_START,
    EquipInst,
    NUM_ACTIONS,
    OBS_DIM,
    StrongholdRLEnv,
    UnitInst,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
)
from teacher import TeacherPolicy
from v8_algo import (
    AdaptiveBossCurriculum,
    EliteTrajectorySILBuffer,
    UnbiasedSymlogHLGauss,
    blend_crn_group_advantages,
    compute_discounted_mc_returns,
    compute_phase_loss_weights,
    compute_round_level_gae,
    normalized_entropy_np,
)


class TestV8ObservationAndEnv(unittest.TestCase):
    def test_v8_obs_dim_and_zero_drift_prefix_vs_v7(self) -> None:
        self.assertEqual(V8_OBS_DIM, 2119)
        self.assertEqual(V8_NUM_ACTIONS, 56)

        env_v7 = StrongholdRLEnv(seed=202604, enable_tile_placement=True, stack_boss_reward=True)
        env_v8 = StrongholdRLEnv(seed=202604, enable_v8_obs=True, stack_boss_reward=True)
        self.assertTrue(env_v8.enable_tile_placement)
        self.assertEqual(env_v8.obs_dim, V8_OBS_DIM)
        self.assertEqual(env_v8.num_actions, V8_NUM_ACTIONS)

        obs7, info7 = env_v7.reset(seed=202604)
        obs8, info8 = env_v8.reset(seed=202604)
        self.assertEqual(obs7.shape, (V7_OBS_DIM,))
        self.assertEqual(obs8.shape, (V8_OBS_DIM,))
        np.testing.assert_array_equal(obs8[:V7_OBS_DIM], obs7)
        np.testing.assert_array_equal(info8["action_mask"], info7["action_mask"])

        teacher = TeacherPolicy()
        seen_board_nonzero = False
        seen_tile_extra_nonzero = False
        seen_round_end = False
        for _ in range(120):
            act = teacher.select_action(env_v7)
            obs7, r7, d7, _, info7 = env_v7.step(act)
            obs8, r8, d8, _, info8 = env_v8.step(act)
            self.assertAlmostEqual(r7, r8, places=6)
            self.assertEqual(d7, d8)
            np.testing.assert_array_equal(obs8[:V7_OBS_DIM], obs7)
            v8_tail = obs8[V7_OBS_DIM:]
            self.assertTrue(np.all(np.isfinite(v8_tail)))
            self.assertGreaterEqual(float(v8_tail.min()), -1.0 - 1e-6)
            self.assertLessEqual(float(v8_tail.max()), 1.0 + 1e-6)
            if float(obs8[1319:1759].sum()) > 0.0:
                seen_board_nonzero = True
            if float(obs8[1839:2119].sum()) > 0.0:
                seen_tile_extra_nonzero = True
            if info8.get("round_ended", False):
                seen_round_end = True
            if d7:
                break
        self.assertTrue(seen_board_nonzero, "V8 场上 10 槽实体块应在中盘被正确填充")
        self.assertTrue(seen_tile_extra_nonzero, "V8 28 格已落子扩展块应在战斗/摆位后有非零特征")
        self.assertTrue(seen_round_end, "round_ended 信号应在回合战斗结算时置 True")

    def test_zero_semantic_cache_invalidation(self) -> None:
        env = StrongholdRLEnv(seed=1337, enable_tile_placement=True)
        env.reset(seed=1337)
        teacher = TeacherPolicy()
        for _ in range(60):
            act = teacher.select_action(env)
            _, _, done, _, _ = env.step(act)
            if env.board or done:
                break
        self.assertTrue(len(env.board) >= 1)
        u = env.board[0]
        cp1 = u.combat_power
        ec1 = u.effective_covenants()
        dps1 = env._estimate_team_dps()
        # 修改精锐状态与装备后缓存必须立即更新
        u.elite = not u.elite
        cp2 = u.combat_power
        self.assertNotAlmostEqual(cp1, cp2, places=4)
        # 佩戴「变形同构体」+ 搭档装备验证 effective_covenants 缓存立即失效刷新
        from env import TRANSFORM_EQUIP_COVENANT

        tr_eq = env.catalog.equipments.get("变形同构体")
        partner_pair = next(
            (
                (env.catalog.equipments[enm], cov)
                for enm, cov in TRANSFORM_EQUIP_COVENANT.items()
                if enm in env.catalog.equipments and cov not in ec1
            ),
            None,
        )
        if tr_eq is not None and partner_pair is not None:
            p_eq, p_cov = partner_pair
            u.equips = [EquipInst(spec=tr_eq, elite=False), EquipInst(spec=p_eq, elite=False)]
            ec2 = u.effective_covenants()
            self.assertIn(p_cov, ec2)
        dps2 = env._estimate_team_dps()
        self.assertNotAlmostEqual(dps1, dps2, places=4)

    def test_boss_hp_scale_and_smooth_reward_kwargs(self) -> None:
        env_full = StrongholdRLEnv(seed=777, stack_boss_reward=True, boss_hp_scale=1.0)
        env_half = StrongholdRLEnv(seed=777, stack_boss_reward=True, smooth_boss_reward=True, boss_hp_scale=0.5)
        env_full.reset(seed=777)
        env_half.reset(seed=777)
        # 直接核验波次目录对 R15 Boss 血量缩放生效
        sp_full, pv_full = env_full.catalog.waves.sample_wave(15, env_full.rng, boss_hp_scale=1.0)
        sp_half, pv_half = env_half.catalog.waves.sample_wave(15, env_half.rng, boss_hp_scale=0.5)
        self.assertTrue(pv_full.is_boss and pv_half.is_boss)
        self.assertLess(pv_half.total_hp, pv_full.total_hp * 0.75)
        env_half.set_boss_hp_scale(0.85)
        self.assertAlmostEqual(env_half.boss_hp_scale, 0.85, places=4)
        kwargs = env_half.build_combat_kwargs()
        self.assertIn("sargon_layers", kwargs)
        self.assertIn("raid_active", kwargs)


class TestV8AlgoAndVecEnv(unittest.TestCase):
    def test_round_gae_crn_phase_hl_curriculum_sil(self) -> None:
        T, N = 30, 4
        rews = np.zeros((T, N), dtype=np.float32)
        rews[-1, :] = 40.0
        vals = np.zeros((T, N), dtype=np.float32)
        dones = np.zeros((T, N), dtype=np.bool_)
        dones[-1, :] = True
        re = np.zeros((T, N), dtype=np.bool_)
        re[[9, 19, 29], :] = True
        adv, ret = compute_round_level_gae(rews, vals, dones, re, np.zeros(N, dtype=np.float32), gamma_round=0.96, lam_round=0.95)
        # 仅跨 3 个回合边界，Turn 0 仍保留约 (0.96*0.95)^2 * 40 ≈ 33.2
        self.assertGreater(float(adv[0, 0]), 30.0)
        mc = compute_discounted_mc_returns(rews[:, 0], re[:, 0], gamma_round=0.96)
        self.assertGreater(float(mc[0]), 35.0)

        gids = np.array([1, 1, 2, 2, -1], dtype=np.int64)
        ep_r = np.array([10.0, 30.0, 5.0, 25.0, 0.0], dtype=np.float32)
        blended = blend_crn_group_advantages(np.zeros(5, dtype=np.float32), gids, ep_r, crn_alpha=0.5)
        self.assertLess(float(blended[0]), float(blended[1]))
        self.assertAlmostEqual(float(blended[4]), 0.0, places=5)

        mask = np.zeros((3, 56), dtype=np.bool_)
        mask[0, 25:28] = True  # strategy
        mask[1, 0:4] = True    # shop
        mask[2, 28:48] = True  # placement
        pw = compute_phase_loss_weights(mask, strat_weight=4.0, place_weight=0.75)
        self.assertGreater(float(pw[0]), float(pw[1]))
        self.assertGreater(float(pw[1]), float(pw[2]))
        ent = normalized_entropy_np(np.zeros((3, 56), dtype=np.float32), mask)
        self.assertAlmostEqual(float(ent[0]), 1.0, places=4)
        self.assertAlmostEqual(float(ent[2]), 1.0, places=4)

        hl = UnbiasedSymlogHLGauss(num_bins=51)
        y_bimodal = np.array([-6.0] * 70 + [46.0] * 30, dtype=np.float32)
        q_mean = hl.encode_targets_np(y_bimodal).mean(axis=0, keepdims=True)
        ev = float(hl.expected_value_np(np.log(np.clip(q_mean, 1e-8, 1.0)))[0])
        self.assertLess(abs(ev - float(y_bimodal.mean())), 2.5)

        curr = AdaptiveBossCurriculum(current_scale=0.45, anchor_full_ratio=0.30, min_episodes_per_stage=20, window_size=20)
        scales = curr.assign_env_scales(16, crn_group_size=4)
        self.assertEqual(scales[:4], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(scales[4:], [0.45] * 12)
        changed_any = False
        for _ in range(25):
            ch, sc = curr.record_episode(cleared=True, env_scale=0.45)
            if ch:
                changed_any = True
                self.assertGreater(sc, 0.45)
                break
        self.assertTrue(changed_any)

        sil = EliteTrajectorySILBuffer(max_episodes=8, max_per_faction=4)
        ok = sil.add_episode(
            obs=np.zeros((10, 16), dtype=np.float32),
            mask=np.ones((10, 8), dtype=np.bool_),
            actions=np.zeros(10, dtype=np.int64),
            mc_returns=np.ones(10, dtype=np.float32) * 20.0,
            cleared=True,
            r15_boss_dmg_ratio=1.0,
            episode_return=42.0,
            faction="乌萨斯",
        )
        self.assertTrue(ok)
        sb = sil.sample_batch(6, rng=np.random.default_rng(7))
        self.assertIsNotNone(sb)
        assert sb is not None
        self.assertEqual(sb["obs"].shape, (6, 16))

    def test_vectorized_envs_crn_same_seed_and_scales(self) -> None:
        from train import VectorizedEnvs

        vec = VectorizedEnvs(
            num_envs=4,
            data_dir=RL_DIR / "data",
            seed_base=5000,
            enable_v8_obs=True,
            stack_boss_reward=True,
            crn_group_size=2,
        )
        self.assertEqual(vec.obs_dim, V8_OBS_DIM)
        self.assertEqual(vec.num_actions, V8_NUM_ACTIONS)
        vec.set_boss_hp_scales([1.0, 1.0, 0.5, 0.5])
        obs, mask = vec.reset_all()
        # 同组 [0,1] 与 [2,3] 必须拿到相同初始种子（观测逐位一致）
        np.testing.assert_array_equal(obs[0], obs[1])
        np.testing.assert_array_equal(obs[2], obs[3])
        self.assertEqual(int(vec.last_seed_groups[0]), int(vec.last_seed_groups[1]))
        self.assertNotEqual(int(vec.last_seed_groups[0]), int(vec.last_seed_groups[2]))
        acts = np.array([int(np.flatnonzero(mask[i])[0]) for i in range(4)], dtype=np.int64)
        o2, m2, r2, d2, fin = vec.step_all(acts)
        self.assertEqual(o2.shape, (4, V8_OBS_DIM))
        self.assertEqual(m2.shape, (4, V8_NUM_ACTIONS))
        self.assertEqual(vec.last_round_ends.shape, (4,))
        self.assertAlmostEqual(float(vec.last_boss_scales[2]), 0.5, places=4)


class TestLookaheadAndMAAIntegration(unittest.TestCase):
    def test_lookahead_respects_locked_cells_and_never_regresses(self) -> None:
        env = StrongholdRLEnv(seed=31415, enable_tile_placement=True, stack_boss_reward=True)
        env.reset(seed=31415)
        teacher = TeacherPolicy()
        # 推进到有 4+ 干员的波次
        for _ in range(180):
            act = teacher.select_action(env)
            _, _, done, _, _ = env.step(act)
            if len(env.board) >= 4 and not env.in_placement_phase:
                break
            if done:
                break
        units = env._build_buffed_combat_units()
        self.assertGreaterEqual(len(units), 3)
        seed_pl = TacticalPlacer.place(env.map_data, units, posture="boss_push", has_flying=env.current_preview.has_flying)
        lock_u = seed_pl.placed[0]
        locked = {(lock_u.col, lock_u.row)}
        best_pl, meta = search_lookahead_placement(
            env.map_data,
            units,
            env.current_spawns,
            seed_placement=seed_pl,
            has_flying=env.current_preview.has_flying,
            combat_kwargs=env.build_combat_kwargs(),
            n_trials=10,
            locked_cells=locked,
        )
        self.assertEqual(len(best_pl.placed), len(seed_pl.placed))
        # 被锁定坐标的干员位置不能被破坏
        self.assertTrue(any(p.col == lock_u.col and p.row == lock_u.row and p.unit.name == lock_u.unit.name for p in best_pl.placed))
        for p in best_pl.placed:
            tile = env.map_data.tiles.get((p.col, p.row))
            self.assertIsNotNone(tile)
            self.assertTrue(can_place_unit_on_tile(p.unit, tile))
        self.assertGreaterEqual(meta["evals_used"], 1)

    def test_maa_onnx_brain_v8_detection_and_critical_lookahead(self) -> None:
        from stronghold_maa.agent.onnx_brain import OnnxStrongholdBrain

        brain = OnnxStrongholdBrain(model_path=None, brain_mode="rule")
        # 模拟加载 V8 (2119/56) 会话对象
        brain.session = object()
        brain.model_obs_dim = V8_OBS_DIM
        brain.model_num_actions = V8_NUM_ACTIONS
        brain._sync_env_v7_mode()
        self.assertTrue(brain.is_v8_model)
        self.assertTrue(brain.is_v7_tile_model)
        self.assertTrue(brain.env.enable_v8_obs)
        self.assertEqual(brain.env.obs_dim, V8_OBS_DIM)
        self.assertEqual(brain.env.get_obs().shape, (V8_OBS_DIM,))

        # 恢复无 session 规则模式并验证关键波前瞻布阵安全运行
        brain.session = None
        brain._sync_env_v7_mode()
        self.assertFalse(brain.is_v8_model)
        brain.env.round_num = 15
        brain.env.current_spawns, brain.env.current_preview = brain.env.catalog.waves.sample_wave(
            15, brain.env.rng
        )
        # 填充 4 名干员
        ops = list(brain.env.catalog.operators.values())[:4]
        from env import UnitInst

        brain.env.board = [UnitInst(spec=op, elite=False) for op in ops]
        placed = brain.plan_board_deployment(posture="boss_push", lookahead_trials=8)
        self.assertEqual(len(placed), len(brain.env.board))
        cells = [(p.col, p.row) for p in placed]
        self.assertEqual(len(cells), len(set(cells)))


class TestWave21AndAblationScripts(unittest.TestCase):
    def test_batch_train_wave21_and_ablation_commands(self) -> None:
        import batch_train_factions as btf
        import run_v8_ablation_5090 as abl

        specs = btf.select_target_specs("v8_stackboss_v311", "")
        self.assertEqual(len(specs), 10)
        self.assertEqual(specs, btf.select_target_specs("21", ""))
        args = btf.parse_args(["--wave", "21"])
        cmd = btf.build_train_command(
            specs[0],
            args,
            mode="fresh",
            out_dir=RL_DIR / "runs/v8_v311_sb_ursus",
            init_from_path=RL_DIR / "runs/v7_v311_sb_ursus/checkpoints/best.pt",
        )
        self.assertIn("--enable-v8-obs", cmd)
        self.assertIn("--v8-recipe", cmd)
        self.assertIn("--exit-placement-interval", cmd)
        self.assertIn("--stack-boss-reward", cmd)

        self.assertEqual(len(abl.ABLATION_ARMS), 4)
        for arm in abl.ABLATION_ARMS:
            acmd = abl.build_arm_command(
                faction="乌萨斯",
                arm=arm,
                out_dir=RL_DIR / f"runs/_tmp_{arm.name}",
                init_ckpt=None,
                ppo_updates=10,
                num_envs=8,
                env_workers=1,
                eval_interval=5,
                eval_episodes=10,
                lr=8e-5,
                smoke=True,
            )
            self.assertIn("--focus-faction", acmd)
            self.assertIn("--smoke", acmd)


@unittest.skipUnless(torch is not None, "本地环境未安装 PyTorch，跳过神经网络与 ONNX 导出测试")
class TestV8ModelTorchAndONNX(unittest.TestCase):
    def test_v8_96token_hl_gauss_aux_transfer_and_onnx_export(self) -> None:
        from model import StrongholdActorCritic

        v7_model = StrongholdActorCritic(obs_dim=V7_OBS_DIM, num_actions=V7_NUM_ACTIONS, hidden_dim=128, num_blocks=2)
        v8_model = StrongholdActorCritic(
            obs_dim=V8_OBS_DIM,
            num_actions=V8_NUM_ACTIONS,
            hidden_dim=128,
            num_blocks=2,
            use_hl_gauss_value=True,
            use_aux_heads=True,
            use_simba_norm=True,
            use_sdpa=True,
        )
        self.assertTrue(v8_model.is_v8)
        self.assertEqual(v8_model.total_tokens, 96)

        copied, partial = v8_model.load_pretrained_compatible(v7_model.state_dict())
        self.assertGreater(copied, 30)
        self.assertGreater(partial, 0)
        # 验证扩维列零初始化（step-0 零抖动）
        self.assertEqual(float(v8_model.enc_shop[1].weight[:, 48:].abs().max().item()), 0.0)
        self.assertEqual(float(v8_model.enc_tile[1].weight[:, 12:].abs().max().item()), 0.0)

        obs = torch.rand(4, V8_OBS_DIM, dtype=torch.float32)
        mask = torch.ones(4, V8_NUM_ACTIONS, dtype=torch.bool)
        acts = torch.tensor([0, 1, 28, 29], dtype=torch.long)
        logp, ent, val, v_logits, aux_out, logits = v8_model.evaluate_actions_full(obs, mask, acts)
        self.assertEqual(logits.shape, (4, V8_NUM_ACTIONS))
        self.assertEqual(val.shape, (4,))
        self.assertIsNotNone(v_logits)
        assert v_logits is not None
        self.assertEqual(v_logits.shape, (4, 51))
        self.assertIsNotNone(aux_out)
        assert aux_out is not None
        self.assertEqual(aux_out.shape, (4, 3))

        v_loss = v8_model.hl_gauss_value_loss(v_logits, torch.tensor([-6.0, 10.0, 42.0, 0.0]))
        total_loss = -logp.mean() + v_loss + aux_out.pow(2).mean()
        total_loss.backward()
        self.assertTrue(torch.isfinite(total_loss))
        self.assertIsNotNone(v8_model.enc_board[1].weight.grad)

        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "v8_test.onnx"
            v8_model.export_onnx(onnx_path)
            self.assertTrue(onnx_path.is_file())
            self.assertGreater(onnx_path.stat().st_size, 100_000)
            # 确认导出后 SDPA 标志自动恢复为 True
            self.assertTrue(all(blk.use_sdpa for blk in v8_model.layers))


class TestCombatFormulaParityAndNoExploit(unittest.TestCase):
    """全面回归校验全阵营乘区/面板/装备/双算 Bug 修复（P0-1 ~ P0-8 + 关键 P1）。"""

    def test_p0_1_victoria_dmg_mult_not_in_atk_and_no_fake_pierce_or_mega_heal(self) -> None:
        env = StrongholdRLEnv(seed=202690, enable_v8_obs=True)
        env.reset(seed=202690)
        cat = env.catalog
        env.strategy_id = "band_cannot"
        env.layers = {c: 0 for c in cat.all_covenants}
        env.layers["维多利亚"] = 200  # 3维多利亚倍率 = 1.25 + 0.008*200 = 2.85

        # 1) 哈洛德（医疗）穿 1 件普通维式重锤(+15%攻)：面板攻击绝不能乘 2.85，而应严格按同区加算且 dmg_deal_mult=2.85
        env.board = [
            UnitInst(spec=cat.operators["哈洛德"], elite=True, equips=[EquipInst(spec=cat.equipments["维式重锤"], elite=False)]),
            UnitInst(spec=cat.operators["慕斯"], elite=False),
            UnitInst(spec=cat.operators["水灯心"], elite=False),
        ]
        sp_map = {s.name: s for s in env._build_buffed_combat_units()}
        harold_sp = sp_map["哈洛德"]
        bare_h_atk = cat.operators["哈洛德"].e_atk
        # 哈洛德精锐自身特质：每5层维多利亚 +2% 攻 -> 200//5 * 0.02 = +80%，维式重锤普通 +15% -> 总加成 +95%
        expected_h_atk = bare_h_atk * (1.0 + 0.80 + cat.equipments["维式重锤"].n_atk)
        self.assertAlmostEqual(harold_sp.atk, expected_h_atk, delta=2.0)
        self.assertAlmostEqual(harold_sp.dmg_deal_mult, 2.85, places=4)

        # 2) 物理攻击扣防后再乘 dmg_deal_mult，绝不假破甲：(1000 - 900) * 3.0 = 300，而非 1000*3.0 - 900 = 2100
        md = env.map_data
        rt = md.ground_route_tiles[len(md.ground_route_tiles) // 2]
        full_rng = tuple((dc, dr) for dc in range(-12, 13) for dr in range(-12, 13))
        atk_cells = compute_attack_cells(rt.col, rt.row, full_rng, "right")

        def _run_hit(dmg_m: float, flag_m: float = 1.0) -> float:
            u = CombatUnitSpec(
                name="测试物理", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
                atk=1000.0, hp=5000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
                skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=full_rng,
                priority_score=10.0, anti_air=True, dmg_deal_mult=dmg_m, kaz_flag_dmg_mult=flag_m,
            )
            pu = PlacedUnit(unit=u, col=rt.col, row=rt.row, facing="right", is_high=True, attack_cells=atk_cells)
            boss = EnemyTemplate(
                key="b_def", name="高甲测试桩", hp=100000.0, atk=0.0, defense=900.0, res=99.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True,
                flying=False, weight=5,
            )
            res = simulate_wave_combat(md, [pu], [EnemySpawn(0.0, "upper", boss)], max_time=10.0, rng_seed=42)
            return res.boss_hp_total - res.boss_hp_remaining

        dmg_1x = _run_hit(1.0)
        dmg_3x = _run_hit(3.0)
        dmg_flag = _run_hit(1.0, flag_m=1.60)
        # 严格成 3.0 倍和 1.6 倍比例（若误乘进面板，dmg_3x/dmg_1x 会暴涨到 21.0 倍！）
        self.assertAlmostEqual(dmg_3x / max(1.0, dmg_1x), 3.0, delta=0.05)
        self.assertAlmostEqual(dmg_flag / max(1.0, dmg_1x), 1.6, delta=0.05)

    def test_p0_2_to_p0_5_no_skill_factor_double_count_equip_additive_and_real_stats(self) -> None:
        env = StrongholdRLEnv(seed=202691, enable_v8_obs=True)
        env.reset(seed=202691)
        cat = env.catalog
        env.strategy_id = "band_cannot"
        env.layers = {c: 0 for c in cat.all_covenants}

        # 1) 装备静态词条修正 & 去除假属性
        resp = cat.equipments["乌萨斯呼吸器"]
        self.assertEqual(resp.n_block, 1)
        self.assertEqual(resp.e_block, 1)
        self.assertAlmostEqual(resp.n_atk, 0.20, places=4)
        self.assertAlmostEqual(resp.e_atk, 0.30, places=4)
        self.assertAlmostEqual(resp.n_hp, 0.0, places=4)

        elec = cat.equipments["电流维式重锤"]
        self.assertAlmostEqual(elec.n_atk, 0.30, places=4)
        self.assertAlmostEqual(elec.e_atk, 0.50, places=4)
        self.assertAlmostEqual(elec.n_hp, 0.0, places=4)

        for zero_stat_eq in ("终极维式重锤", "炎国短刀", "伊比利亚骨刺刀", "紧急调度券", "定期存折"):
            if zero_stat_eq in cat.equipments:
                eq_s = cat.equipments[zero_stat_eq]
                self.assertAlmostEqual(eq_s.n_atk, 0.0, places=4, msg=zero_stat_eq)
                self.assertAlmostEqual(eq_s.n_hp, 0.0, places=4, msg=zero_stat_eq)

        # 2) P0-2：手写动态技能干员不再平方双算 skill_factor；Mon3tr 医疗不溢出
        env.board = [
            UnitInst(spec=cat.operators["维娜·维多利亚"], elite=True, equips=[EquipInst(spec=elec, elite=True), EquipInst(spec=elec, elite=True)]),
            UnitInst(spec=cat.operators["慕斯"], elite=True),
            UnitInst(spec=cat.operators["水灯心"], elite=True),
            UnitInst(spec=cat.operators["白铁"], elite=True),
            UnitInst(spec=cat.operators["酒神"], elite=True),
            UnitInst(spec=cat.operators["涤火杰西卡"], elite=True),
        ]
        specs6 = {s.name: s for s in env._build_buffed_combat_units()}
        vina = specs6["维娜·维多利亚"]
        self.assertAlmostEqual(vina.skill_factor, 1.0, places=4)
        self.assertAlmostEqual(vina.def_ignore_ratio, 0.0, places=4)
        self.assertAlmostEqual(vina.res_ignore_ratio, 0.0, places=4)
        self.assertAlmostEqual(vina.paralyze_ignore_ratio, 0.30, places=4)
        # P0-3：装备 +100%(2*0.50) 与 6维 +160%(2*0.80) + 绝技30% 严格同区加算 -> 1 + 1.0 + 1.6 + 0.3 = 3.90（绝非外乘 2.0 * 2.9 = 5.80！）
        expected_vina_atk = cat.operators["维娜·维多利亚"].e_atk * (1.0 + 1.00 + 1.60 + 0.30)
        self.assertAlmostEqual(vina.atk, expected_vina_atk, delta=2.0)

        # 3) 双模机械臂弱点伤害 + 乌尔比安/风絮不双算 + 咒愈师焰影苇草/阿米娅 + 浊心斯卡蒂单光环 + Mon3tr 奶量封顶
        env.board = [
            UnitInst(spec=cat.operators["乌尔比安"], elite=True, equips=[EquipInst(spec=cat.equipments["双模机械臂"], elite=False)]),
            UnitInst(spec=cat.operators["风絮"], elite=True),
            UnitInst(spec=cat.operators["浊心斯卡蒂"], elite=True),
            UnitInst(spec=cat.operators["焰影苇草"], elite=True),
            UnitInst(spec=cat.operators["阿米娅"], elite=True),
        ]
        if "Mon3tr" in cat.operators:
            env.board.append(UnitInst(spec=cat.operators["Mon3tr"], elite=True))
        sp_b = {s.name: s for s in env._build_buffed_combat_units()}
        self.assertAlmostEqual(sp_b["乌尔比安"].skill_factor, 1.0, places=4)
        self.assertTrue(sp_b["乌尔比安"].weakness_damage)
        self.assertAlmostEqual(sp_b["风絮"].skill_factor, 1.0, places=4)
        self.assertTrue(sp_b["焰影苇草"].incantation_medic)
        self.assertTrue(sp_b["阿米娅"].incantation_medic)
        if "Mon3tr" in sp_b:
            self.assertLessEqual(sp_b["Mon3tr"].skill_factor, 1.80)
        # P0-5：浊心斯卡蒂自身不吃鼓舞且不再有重复 skadi2_atk_pct(+20%)；仅吃 3 精锐绝技(+30%)
        sk2_expected = cat.operators["浊心斯卡蒂"].e_atk * 1.30
        self.assertAlmostEqual(sp_b["浊心斯卡蒂"].atk, sk2_expected, delta=2.0)
        # P1：缪尔赛思送变形同构体
        self.assertEqual(ACQUIRE_EQUIP_BY_OP.get("缪尔赛思"), "变形同构体")

    def test_p0_6_p0_8_arcane_neg_res_snow_giant_no_square_and_healer_no_kjerag_mult(self) -> None:
        env = StrongholdRLEnv(seed=202692, enable_v8_obs=True)
        env.reset(seed=202692)
        md = env.map_data
        rt = md.ground_route_tiles[len(md.ground_route_tiles) // 2]
        full_rng = tuple((dc, dr) for dc in range(-12, 13) for dr in range(-12, 13))
        atk_cells = compute_attack_cells(rt.col, rt.row, full_rng, "right")

        # 1) P0-6：周期法术爆发技能接入 3 奥术减抗（对高抗怪提伤、对 0 抗怪严格锁死下限 0 不增伤）并归属直接击杀
        caster = CombatUnitSpec(
            name="爆发术师", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=True,
            atk=100.0, hp=3000.0, defense=100.0, res=0.0, interval=99.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=full_rng,
            priority_score=10.0, anti_air=True,
            periodic_skill_iv=1.0, periodic_skill_init_cd=0.0, periodic_skill_mult=10.0,
            periodic_skill_targets=1, periodic_skill_arts=True, skill_charges_during_dur=True,
            is_siracusa=True, unit_covs=("叙拉古", "奥术"),
        )
        pu_c = PlacedUnit(unit=caster, col=rt.col, row=rt.row, facing="right", is_high=True, attack_cells=atk_cells)
        res_no_arc = simulate_wave_combat(
            md, [pu_c],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="e1", name="高法抗桩", hp=100000.0, atk=0.0, defense=0.0, res=60.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=12.0, rng_seed=7, arcane_stage=0, arcane_layers=0,
        )
        res_with_arc = simulate_wave_combat(
            md, [pu_c],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="e1", name="高法抗桩", hp=100000.0, atk=0.0, defense=0.0, res=60.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=12.0, rng_seed=7, arcane_stage=2, arcane_layers=200,
        )
        dmg_no_arc = res_no_arc.boss_hp_total - res_no_arc.boss_hp_remaining
        dmg_with_arc = res_with_arc.boss_hp_total - res_with_arc.boss_hp_remaining
        self.assertGreater(dmg_with_arc, dmg_no_arc * 1.10)
        # 0 法抗桩绝不出现负法抗增伤
        res_zero_no = simulate_wave_combat(
            md, [pu_c],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="e0", name="零抗桩", hp=100000.0, atk=0.0, defense=0.0, res=0.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=12.0, rng_seed=7, arcane_stage=0, arcane_layers=0,
        )
        res_zero_arc = simulate_wave_combat(
            md, [pu_c],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="e0", name="零抗桩", hp=100000.0, atk=0.0, defense=0.0, res=0.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=12.0, rng_seed=7, arcane_stage=2, arcane_layers=200,
        )
        self.assertAlmostEqual(res_zero_arc.boss_hp_remaining, res_zero_no.boss_hp_remaining, delta=1e-3)

        # 验证周期技能击杀正确归属 killer_idx 与 siracusa_kills
        res_kill = simulate_wave_combat(
            md, [pu_c],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="e2", name="脆皮", hp=500.0, atk=0.0, defense=0.0, res=0.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=1, is_boss=False, weight=1,
            ))],
            max_time=5.0, rng_seed=7,
        )
        self.assertEqual(res_kill.killed, 1)
        self.assertEqual(res_kill.unit_direct_kills[0], 1)
        self.assertEqual(res_kill.siracusa_kills, 1)

        # 2) P0-8：雪山巨人不再二次叠乘 3 谢拉格 kj_g_m（200 层 1500*3.5=5250/击，10 秒约 6 击 ≈ 31500，绝非 ×3.35 = 105000！）
        dummy_op = CombatUnitSpec(
            name="站桩", tier=1, elite=False, is_melee=True, is_healer=False, is_arts=False,
            atk=1.0, hp=50000.0, defense=500.0, res=0.0, interval=99.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=((0, 0),),
            priority_score=1.0, anti_air=False, is_kjerag=True,
        )
        pu_d = PlacedUnit(unit=dummy_op, col=rt.col, row=rt.row, facing="right", is_high=False, attack_cells=frozenset({(rt.col, rt.row)}))
        res_sg = simulate_wave_combat(
            md, [pu_d],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="sg_t", name="巨人桩", hp=200000.0, atk=0.0, defense=0.0, res=0.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=10.0, rng_seed=9, kjerag_layers=200, summon_snow_giant=True,
        )
        sg_dealt = res_sg.boss_hp_total - res_sg.boss_hp_remaining
        self.assertGreater(sg_dealt, 10000.0)
        self.assertLess(sg_dealt, 50000.0)

        # 3) P0-1d：extra_arts_ratio（骨刺刀/奥术）按面板攻 live_panel_a 结算，绝不叠乘 skill_factor=3.0！
        u_ea = CombatUnitSpec(
            name="骨刺测试", tier=4, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=1000.0, hp=5000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=3.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=full_rng,
            priority_score=10.0, anti_air=True, extra_arts_ratio=0.50,
        )
        pu_ea = PlacedUnit(unit=u_ea, col=rt.col, row=rt.row, facing="right", is_high=True, attack_cells=atk_cells)
        res_ea = simulate_wave_combat(
            md, [pu_ea],
            [EnemySpawn(0.0, "upper", EnemyTemplate(
                key="ea_t", name="超高甲0抗桩", hp=100000.0, atk=0.0, defense=99999.0, res=0.0,
                speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5,
            ))],
            max_time=5.0, rng_seed=11,
        )
        # 每次普攻物理保底 3000*0.05=150，骨刺刀附法按 panel 1000*0.50=500 -> 单击 650（5 秒约 5–6 击 ≈ 3250–3900，绝非按 hit_atk 3000*0.50=1500 飙到 9900！）
        ea_dealt = res_ea.boss_hp_total - res_ea.boss_hp_remaining
        self.assertGreater(ea_dealt, 2500.0)
        self.assertLess(ea_dealt, 4800.0)

    def test_v3_1_1_official_pool_swift_jixing_merge_lolo_and_abyss_alignment(self) -> None:
        from combat_sim import (
            IBERIA_6_BOUNCE_RADIUS,
            SIRACUSA_6_BAND_CD,
            SIRACUSA_6_BAND_RADIUS,
            can_place_unit_on_tile,
        )
        from env import (
            ACT_BUY_START,
            ACT_END_BALANCED,
            ACT_PICK_STRAT_START,
            ACT_SELL_START,
            CARD_POOL_COPIES_PER_OP,
            EQUIP_BAG_CAPACITY,
            EquipInst,
            UnitInst,
        )

        # 1) 共享有限卡池（每种 25 张）：抽空不再出、同轮商店不超额占位、售卡退 1/2(星极)/3 张
        env = StrongholdRLEnv(seed=202699, enable_v8_obs=True)
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        self.assertEqual(CARD_POOL_COPIES_PER_OP, 25)
        t1_pool = list(env.allowed_ops_by_tier[1])
        self.assertGreaterEqual(len(t1_pool), 2)
        op_ex = t1_pool[0]
        self.assertEqual(env.card_pool[op_ex.name], 25)
        # 抽空 op_ex（保留同阶其他牌）-> 连续刷新 120 次均绝不再抽到 op_ex
        env.card_pool[op_ex.name] = 0
        env.level = 1
        for _ in range(120):
            env._roll_shop(allow_equip=True)
            self.assertFalse(any(c.kind == "operator" and c.name == op_ex.name for c in env.shop))
        # 单轮商店 reserved 防超额展示：仅剩 1 张时，单次开店至多出现 1 张该牌
        env.card_pool[op_ex.name] = 1
        for o_other in t1_pool[1:]:
            env.card_pool[o_other.name] = 1
        for _ in range(40):
            env._roll_shop(allow_equip=True)
            cnt_ex = sum(1 for c in env.shop if (not c.bought) and c.kind == "operator" and c.name == op_ex.name)
            self.assertLessEqual(cnt_ex, 1)
        # 买入扣 1、售普通退 1、售精锐退 3、售精锐星极退 2
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        cat = env.catalog
        op_norm = env.allowed_ops_by_tier[1][0]
        env.card_pool[op_norm.name] = 20
        env._add_operator(op_norm, allow_promo=False)
        self.assertEqual(env.card_pool[op_norm.name], 19)
        env.bench = [UnitInst(spec=op_norm, elite=False)]
        env.step(ACT_SELL_START + 0)
        self.assertEqual(env.card_pool[op_norm.name], 20)
        env.bench = [UnitInst(spec=op_norm, elite=True)]
        env.step(ACT_SELL_START + 0)
        self.assertEqual(env.card_pool[op_norm.name], 23)
        astesia = cat.operators["星极"]
        env.card_pool["星极"] = 20
        env.bench = [UnitInst(spec=astesia, elite=True)]
        env.step(ACT_SELL_START + 0)
        self.assertEqual(env.card_pool["星极"], 22)

        # 2) 【迅捷】官方 act1autochess_bond_eff_swift：无假 skill_mult 膨胀，严格仅按 (20+0.35*L)% 回 12 / 15 / 27 技力
        swift_ops = [o for o in cat.operators.values() if (not o.is_diy) and ("迅捷" in o.all_covenants)]
        non_swift_ops = [o for o in cat.operators.values() if (not o.is_diy) and ("迅捷" not in o.all_covenants) and (not o.is_healer)]
        env.board = [UnitInst(spec=swift_ops[0], elite=False), UnitInst(spec=swift_ops[1], elite=False), UnitInst(spec=non_swift_ops[0], elite=False)]
        env.bench = []
        env.layers["迅捷"] = 20
        sp_sw20 = {s.name: s for s in env._build_buffed_combat_units()}
        self.assertAlmostEqual(sp_sw20[swift_ops[0].name].swift_sp_prob, 0.27, places=4)
        self.assertAlmostEqual(sp_sw20[swift_ops[0].name].swift_sp_refund, 12.0, places=4)
        self.assertAlmostEqual(sp_sw20[non_swift_ops[0].name].swift_sp_refund, 0.0, places=4)
        env.layers["迅捷"] = 40
        sp_sw40 = {s.name: s for s in env._build_buffed_combat_units()}
        self.assertAlmostEqual(sp_sw40[swift_ops[0].name].swift_sp_prob, 0.34, places=4)
        self.assertAlmostEqual(sp_sw40[swift_ops[0].name].swift_sp_refund, 27.0, places=4)
        self.assertAlmostEqual(sp_sw40[non_swift_ops[0].name].swift_sp_prob, 0.34, places=4)
        self.assertAlmostEqual(sp_sw40[non_swift_ops[0].name].swift_sp_refund, 15.0, places=4)
        # 验证无周期技能干员（如强制置 0 sp_cost 的测试检查）绝不会因迅捷触发假 skill_mult 膨胀
        passive_cands = [o for o in non_swift_ops if o.n_sp_cost <= 0.0]
        if passive_cands:
            p_op = passive_cands[0]
            env.board = [UnitInst(spec=p_op, elite=False)]
            env.layers["迅捷"] = 0
            sf_off = env._build_buffed_combat_units()[0].skill_factor
            env.board = [UnitInst(spec=swift_ops[0], elite=False), UnitInst(spec=swift_ops[1], elite=False), UnitInst(spec=p_op, elite=False)]
            env.layers["迅捷"] = 120
            sf_on = {s.name: s for s in env._build_buffed_combat_units()}[p_op.name].skill_factor
            self.assertAlmostEqual(sf_on, sf_off, places=6)

        # 3) 三合一合成卸载全部装备回背包 + 同名普通装自动二合一升精锐 + 卖卡退装自动合成 + 满包穿戴合并校验
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        hammer = cat.equipments["维式重锤"]
        env.equip_bag = []
        env.total_equip_merged = 0
        env.board = [
            UnitInst(spec=op_norm, elite=False, equips=[EquipInst(spec=hammer, elite=False)]),
            UnitInst(spec=op_norm, elite=False, equips=[EquipInst(spec=hammer, elite=False)]),
        ]
        env.bench = []
        merged_3, _ = env._add_operator(op_norm, allow_promo=False)
        self.assertTrue(merged_3)
        elite_u = next(u for u in env._all_units() if u.spec.name == op_norm.name and u.elite)
        self.assertEqual(len(elite_u.equips), 0)
        self.assertEqual(len(env.equip_bag), 1)
        self.assertTrue(env.equip_bag[0].elite)
        self.assertEqual(env.equip_bag[0].spec.name, "维式重锤")
        self.assertEqual(env.total_equip_merged, 1)
        # 卖卡退装自动合并
        env.equip_bag = [EquipInst(spec=hammer, elite=False)]
        env.bench = [UnitInst(spec=op_norm, elite=False, equips=[EquipInst(spec=hammer, elite=False)])]
        env.step(ACT_SELL_START + 0)
        self.assertEqual(len(env.equip_bag), 1)
        self.assertTrue(env.equip_bag[0].elite)
        # 满包时，干员身上穿着同名普通装备应允许原地购买合成
        env.equip_bag = [EquipInst(spec=hammer, elite=True) for _ in range(EQUIP_BAG_CAPACITY)]
        env.board = [UnitInst(spec=op_norm, elite=False, equips=[EquipInst(spec=hammer, elite=False)])]
        self.assertTrue(env._can_equip_combine_in_place(hammer))

        # 4) 拟态物质/通讯机 allow_promo=True + 吉星售出打开 0 金三选一（普通 1 阶 / 精锐 5 阶）
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        env.board = [UnitInst(spec=op_norm, elite=False), UnitInst(spec=op_norm, elite=False)]
        env.bench = []
        self.assertFalse(env.in_promo_shop)
        env._acquire_equipment(cat.equipments["拟态物质"])
        self.assertTrue(env.in_promo_shop)

        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        jixing = cat.operators["吉星"]
        env.bench = [UnitInst(spec=jixing, elite=False)]
        env.step(ACT_SELL_START + 0)
        self.assertTrue(env.in_promo_shop)
        self.assertTrue(all((not c.bought) and c.price == 0 and c.tier == 1 for c in env.shop[3:]))
        # 选中 1 名后退出三选一
        env.step(ACT_BUY_START + 3)
        self.assertFalse(env.in_promo_shop)
        # 精锐吉星售出 -> 0 金 5 阶三选一
        env.bench = [UnitInst(spec=jixing, elite=True)]
        env.step(ACT_SELL_START + 0)
        self.assertTrue(env.in_promo_shop)
        self.assertTrue(all((not c.bought) and c.price == 0 and c.tier == 5 for c in env.shop[3:]))

        # 5) 洛洛 band_victoria 6 维：零静态 +0.45 假攻，开技能动态共享穿戴装备给周围 8 格友军（不含远处友军）
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        vic_6 = [o for o in cat.operators.values() if (not o.is_diy) and "维多利亚" in o.core_covenants][:6]
        env.strategy_id = "band_victoria"
        env.layers["维多利亚"] = 100
        env.board = [
            UnitInst(spec=vic_6[0], elite=False, equips=[EquipInst(spec=hammer, elite=True)]),
            *[UnitInst(spec=o, elite=False) for o in vic_6[1:]],
        ]
        sp_lolo = env._build_buffed_combat_units()[0]
        self.assertAlmostEqual(sp_lolo.victoria_share_dur, 40.0, places=4)
        self.assertAlmostEqual(sp_lolo.victoria_share_atk_pct, 0.25, places=4)
        # 静面板不含假 +0.45（仅含精锐维式重锤 +25%）
        self.assertAlmostEqual(sp_lolo.atk, vic_6[0].n_atk * 1.25, delta=1.5)

        # 战斗仿真验证：维多利亚干员在 (2,1) 开技能，(3,1) 8邻格友军吃共享 +100% 攻伤害远高于 (5,1) 远处友军！
        md = env.map_data
        full_rng = tuple((dc, dr) for dc in range(-10, 11) for dr in range(-10, 11))
        vic_caster = CombatUnitSpec(
            name="洛洛共享源", tier=5, elite=True, is_melee=False, is_healer=False, is_arts=False,
            atk=10.0, hp=5000.0, defense=100.0, res=0.0, interval=99.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=full_rng,
            priority_score=10.0, anti_air=True,
            periodic_skill_iv=10.0, periodic_skill_init_cd=0.0, periodic_skill_dur=5.0,
            victoria_share_dur=40.0, victoria_share_atk_pct=1.00,
        )
        ally_unit = CombatUnitSpec(
            name="邻格打手", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=True,
            atk=500.0, hp=5000.0, defense=100.0, res=0.0, interval=1.0, aspd=100.0, block=1,
            skill_factor=1.0, regen_flat=0.0, no_heal=False, range_id="t", range_offsets=full_rng,
            priority_score=10.0, anti_air=True,
        )
        pu_src = PlacedUnit(unit=vic_caster, col=2, row=1, facing="right", is_high=True, attack_cells=compute_attack_cells(2, 1, full_rng, "right"))
        pu_near = PlacedUnit(unit=ally_unit, col=3, row=1, facing="right", is_high=True, attack_cells=compute_attack_cells(3, 1, full_rng, "right"))
        pu_far = PlacedUnit(unit=ally_unit, col=5, row=1, facing="right", is_high=True, attack_cells=compute_attack_cells(5, 1, full_rng, "right"))
        boss_t = EnemyTemplate(key="lv", name="共享测试桩", hp=100000.0, atk=0.0, defense=0.0, res=0.0, speed=0.02, interval=2.0, attack_range=0.0, arts=False, life_points=5, is_boss=True, weight=5)
        res_near = simulate_wave_combat(md, [pu_src, pu_near], [EnemySpawn(0.0, "upper", boss_t)], max_time=6.0, rng_seed=19)
        res_far = simulate_wave_combat(md, [pu_src, pu_far], [EnemySpawn(0.0, "upper", boss_t)], max_time=6.0, rng_seed=19)
        dmg_near = res_near.boss_hp_total - res_near.boss_hp_remaining
        dmg_far = res_far.boss_hp_total - res_far.boss_hp_remaining
        self.assertGreater(dmg_near, dmg_far * 1.75)

        # 6) 官方 mode_multi_abyss 9 图池排除 m01 + 裁度6叙(CD=0.2/r=1.1) + 6伊比利亚(r=1.7) + 钩索/推击高台 + 老鲤 R2 保留额外资金/R3=15
        seen_maps = set()
        for sd in range(100, 180):
            env.reset(seed=sd)
            seen_maps.add(env.map_data.map_id)
        self.assertNotIn("m01", seen_maps)
        self.assertAlmostEqual(SIRACUSA_6_BAND_CD, 0.2, places=4)
        self.assertAlmostEqual(SIRACUSA_6_BAND_RADIUS, 1.1, places=4)
        self.assertAlmostEqual(IBERIA_6_BOUNCE_RADIUS, 1.7, places=4)
        high_tile = env.map_data.high_tiles[0]
        for hg_name in ("歌蕾蒂娅", "温蒂"):
            sp_hg = UnitInst(spec=cat.operators[hg_name], elite=False).to_combat_spec()
            self.assertTrue(can_place_unit_on_tile(sp_hg, high_tile), msg=hg_name)
        env_lm = StrongholdRLEnv(seed=202710, allowed_strategies=("band_lmlee",), enable_v8_obs=True)
        env_lm.reset(seed=202710)
        env_lm.step(ACT_PICK_STRAT_START + env_lm.strategy_candidates.index("band_lmlee"))
        self.assertEqual(env_lm.money, 0)
        env_lm._pending_sell_gold = 3
        env_lm.step(ACT_END_BALANCED)
        # 进入 R2：基础收入为 0，但额外 3 金完整保留不被清零！
        self.assertEqual(env_lm.round_num, 2)
        self.assertEqual(env_lm.money, 3)
        env_lm.step(ACT_END_BALANCED)
        # 进入 R3：基础收入固定 15 金！
        self.assertEqual(env_lm.round_num, 3)
        self.assertGreaterEqual(env_lm.money, 15)


        # 7) 官方 bondeffect_egir 阿戈尔核心生命上限 +(35% + 1% × 层数)
        aeg_ops = [o for o in cat.operators.values() if (not o.is_diy) and "阿戈尔" in o.core_covenants][:3]
        env.reset(seed=202699)
        env.step(ACT_PICK_STRAT_START)
        env.board = [UnitInst(spec=o, elite=False) for o in aeg_ops]
        env.bench = []
        env.layers["阿戈尔"] = 300
        hp_aeg = env._build_buffed_combat_units()[0].hp
        self.assertAlmostEqual(hp_aeg, aeg_ops[0].n_hp * (1.0 + 0.35 + 3.0), delta=2.0)

        # 8) Wave 22 轻调奖励天平：买单件普通装仍为 0 防白刷，二合一升精装 +0.22，且 Wave 22 10 阵营热启动配置正确
        from batch_train_factions import select_target_specs
        from env import ShopCard

        w22 = select_target_specs("v8_stackboss_w22", "")
        self.assertEqual(len(w22), 10)
        self.assertTrue(all(s.wave == 22 and s.ppo_updates == 300 and s.v8_recipe and s.enable_v8_obs for s in w22))
        self.assertTrue(all(s.init_from_candidates[0].startswith("runs/v8_v311_sb_") for s in w22))
        self.assertTrue(all((s.out_dir_name or "").startswith("runs/v8_v311_w22_") for s in w22))

        env_w22 = StrongholdRLEnv(seed=202699, stack_boss_reward=True, smooth_boss_reward=True, enable_v8_obs=True)
        env_w22.reset(seed=202699)
        env_w22.step(ACT_PICK_STRAT_START)
        eq_plain = cat.equipments["阿戈尔重刃"]
        env_w22.money = 20
        env_w22.equip_bag = []
        env_w22.shop[0] = ShopCard(slot=0, kind="equipment", name=eq_plain.name, tier=eq_plain.tier, price=2, eq_spec=eq_plain)
        env_w22.shop[1] = ShopCard(slot=1, kind="equipment", name=eq_plain.name, tier=eq_plain.tier, price=2, eq_spec=eq_plain)
        _, r_buy1, _, _, _ = env_w22.step(ACT_BUY_START + 0)
        self.assertAlmostEqual(r_buy1, 0.0, places=5)
        _, r_buy2, _, _, _ = env_w22.step(ACT_BUY_START + 1)
        self.assertAlmostEqual(r_buy2, 0.22, places=5)


if __name__ == "__main__":
    unittest.main()
