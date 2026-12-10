"""
stronghold_rl_ai/experiments/nextgen_training.py 单元测试（不依赖 PyTorch，全量验证数值与接口契约）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_EXP_DIR = Path(__file__).resolve().parent
_RL_DIR = _EXP_DIR.parent
for _p in (str(_EXP_DIR), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nextgen_training import (  # noqa: E402
    AdaptiveBossCurriculum,
    CombatSimLookaheadPlacer,
    EliteTrajectorySILBuffer,
    EnvZeroSemanticSpeedup,
    UnbiasedSymlogHLGauss,
    blend_crn_group_advantages,
    classify_step_phases,
    compute_phase_loss_weights,
    compute_round_level_gae,
    normalized_entropy_np,
    shaped_boss_terminal_reward,
)


class TestNextGenTraining(unittest.TestCase):
    def test_round_level_gae_preserves_long_horizon_credit(self) -> None:
        T, N = 240, 2
        rews = np.zeros((T, N), dtype=np.float32)
        vals = np.zeros((T, N), dtype=np.float32)
        dones = np.zeros((T, N), dtype=np.bool_)
        rends = np.zeros((T, N), dtype=np.bool_)
        for r in range(15):
            rends[(r + 1) * 16 - 1, :] = True
        dones[-1, :] = True
        rews[-1, :] = 40.0
        next_v = np.zeros(N, dtype=np.float32)

        adv, ret = compute_round_level_gae(rews, vals, dones, rends, next_v, gamma_round=0.96, lam_round=0.95)
        # 14 次跨回合衰减：(0.96 * 0.95)^14 ≈ 0.2754 -> 40 * 0.2754 ≈ 11.02
        self.assertGreater(float(adv[0, 0]), 10.5)
        self.assertLess(float(adv[0, 0]), 11.6)
        # 同一回合内不衰减
        self.assertAlmostEqual(float(adv[0, 0]), float(adv[10, 0]), places=4)
        self.assertAlmostEqual(float(ret[-1, 0]), 40.0, places=4)

    def test_crn_group_advantage_cancels_seed_offset(self) -> None:
        # 两组不同种子：组 0 天胡（基础回报 +30），组 1 天谴（基础回报 -20），同组内索引奇数为好动作 (+10)
        step_adv = np.zeros(4, dtype=np.float32)
        gids = np.array([0, 0, 1, 1])
        ep_rets = np.array([25.0, 35.0, -25.0, -15.0], dtype=np.float32)
        blended = blend_crn_group_advantages(step_adv, gids, ep_rets, crn_alpha=1.0)
        # 组 1 烂牌里的好动作 (-15) 与组 0 好牌里的好动作 (+35) 获得同样正优势！
        self.assertGreater(float(blended[1]), 0.9)
        self.assertGreater(float(blended[3]), 0.9)
        self.assertAlmostEqual(float(blended[1]), float(blended[3]), places=4)
        self.assertLess(float(blended[0]), -0.9)
        self.assertLess(float(blended[2]), -0.9)

    def test_phase_classification_weights_and_normalized_entropy(self) -> None:
        mask = np.zeros((3, 56), dtype=np.bool_)
        mask[0, 25:28] = True  # strategy
        mask[1, 0:6] = True    # shop
        mask[2, 28:48] = True  # placement (20 valid)

        is_s, is_sh, is_p = classify_step_phases(mask)
        self.assertEqual(is_s.tolist(), [True, False, False])
        self.assertEqual(is_sh.tolist(), [False, True, False])
        self.assertEqual(is_p.tolist(), [False, False, True])

        w = compute_phase_loss_weights(mask, strat_weight=4.0, shop_weight=1.0, place_weight=0.5)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
        self.assertGreater(float(w[0]), float(w[1]))
        self.assertGreater(float(w[1]), float(w[2]))

        # 均匀 logits 下三者归一化熵应严格均为 1.0（消除 20 格 vs 3 选 1 尺度偏差）
        logits = np.zeros((3, 56), dtype=np.float32)
        hn = normalized_entropy_np(logits, mask)
        for i in range(3):
            self.assertAlmostEqual(float(hn[i]), 1.0, places=4)

        # 单合法动作行返回 0.0 无 NaN
        m1 = np.zeros((1, 56), dtype=np.bool_)
        m1[0, 22] = True
        self.assertEqual(float(normalized_entropy_np(np.zeros((1, 56)), m1)[0]), 0.0)

    def test_unbiased_symlog_hl_gauss_on_bimodal_returns(self) -> None:
        hl = UnbiasedSymlogHLGauss(num_bins=51, v_min=-5.5, v_max=5.5)
        rng = np.random.default_rng(7)
        wins = rng.random(2048) < 0.30
        y = np.where(wins, rng.normal(46.0, 4.0, 2048), rng.normal(-6.0, 2.5, 2048))
        true_mean = float(y.mean())

        q = hl.encode_targets_np(y)
        self.assertEqual(q.shape, (2048, 51))
        np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-5)

        # 用平均目标分布作为完美分类预测的 log-prob，无偏期望值应精准逼近真实均值（彻底规避 Jensen -10 偏差！）
        mean_q = np.clip(q.mean(axis=0, keepdims=True), 1e-8, 1.0)
        perfect_logits = np.log(mean_q)
        pred = float(hl.expected_value_np(perfect_logits)[0])
        self.assertLess(abs(pred - true_mean), 0.35, msg=f"pred={pred}, true={true_mean}")

    def test_adaptive_boss_curriculum_and_shaped_reward(self) -> None:
        cur = AdaptiveBossCurriculum(current_scale=0.45, step_up=0.10, anchor_full_ratio=0.30, min_episodes_per_stage=20, window_size=20)
        scales = cur.assign_env_scales(10)
        self.assertEqual(scales[:3], [1.0, 1.0, 1.0])
        self.assertEqual(scales[3:], [0.45] * 7)

        # 锚定环境 (1.00) 结果不触发课程档位统计
        for _ in range(30):
            changed, sc = cur.record_episode(cleared=False, env_scale=1.0)
            self.assertFalse(changed)
            self.assertAlmostEqual(sc, 0.45)

        # 课程环境连续 20 局通关率 60% >= 45% -> 升档 0.45 -> 0.55
        promoted = False
        for i in range(20):
            changed, sc = cur.record_episode(cleared=(i < 12), env_scale=0.45)
            if changed:
                promoted = True
        self.assertTrue(promoted)
        self.assertAlmostEqual(cur.current_scale, 0.55, places=4)

        # 凸进度 Boss 奖励单调递增且击杀严格高于未击杀
        r0 = shaped_boss_terminal_reward(0.0, False)
        r50 = shaped_boss_terminal_reward(0.5, False)
        r99 = shaped_boss_terminal_reward(0.99, False)
        r_win = shaped_boss_terminal_reward(1.0, True)
        self.assertLess(r0, r50)
        self.assertLess(r50, r99)
        self.assertGreater(r_win - r99, 14.0)

    def test_elite_sil_buffer_priority_and_faction_cap(self) -> None:
        buf = EliteTrajectorySILBuffer(max_episodes=6, max_per_faction=2, min_dmg_threshold=0.40)
        obs = np.zeros((10, 8), dtype=np.float32)
        mask = np.ones((10, 4), dtype=np.bool_)
        acts = np.zeros(10, dtype=np.int64)
        rets = np.ones(10, dtype=np.float32) * 20.0

        # 低于削血阈值且未通关被拒
        self.assertFalse(buf.add_episode(obs=obs, mask=mask, actions=acts, mc_returns=rets, cleared=False, r15_boss_dmg_ratio=0.20, episode_return=5.0, faction="乌萨斯"))
        # 塞入 3 局同阵营 -> 最多保留 2 局最优
        self.assertTrue(buf.add_episode(obs=obs, mask=mask, actions=acts, mc_returns=rets, cleared=False, r15_boss_dmg_ratio=0.50, episode_return=10.0, faction="乌萨斯"))
        self.assertTrue(buf.add_episode(obs=obs, mask=mask, actions=acts, mc_returns=rets, cleared=False, r15_boss_dmg_ratio=0.70, episode_return=15.0, faction="乌萨斯"))
        self.assertTrue(buf.add_episode(obs=obs, mask=mask, actions=acts, mc_returns=rets, cleared=True, r15_boss_dmg_ratio=1.00, episode_return=45.0, faction="乌萨斯"))
        self.assertEqual(len(buf), 2)
        # 抽样合法
        batch = buf.sample_batch(16, rng=np.random.default_rng(1))
        self.assertIsNotNone(batch)
        self.assertEqual(batch["obs"].shape, (16, 8))  # type: ignore[index]

    def test_speedup_patch_bit_exact_and_lookahead_placer_smoke(self) -> None:
        from env import StrongholdRLEnv
        from teacher import TeacherPolicy

        data_dir = _RL_DIR / "data"

        def _rollout_one():
            env = StrongholdRLEnv(data_dir=data_dir, enable_tile_placement=True, stack_boss_reward=True)
            pol = TeacherPolicy()
            o, inf = env.reset(seed=1234)
            obs_s = float(o.sum())
            rew_s = 0.0
            steps = 0
            done = False
            while not done:
                a = pol.select_action(env)
                o, r, done, _, inf = env.step(a)
                obs_s += float(o.sum())
                rew_s += r
                steps += 1
            return steps, round(obs_s, 4), round(rew_s, 4), env

        s0, oh0, rs0, _ = _rollout_one()
        with EnvZeroSemanticSpeedup():
            s1, oh1, rs1, env_end = _rollout_one()
            # 在终局 R15 局面冒烟验证 CombatSimLookaheadPlacer
            placer = CombatSimLookaheadPlacer(n_trials=6, seed=7)
            best_pl, st = placer.search(env_end, seed_placement=env_end.last_placement, combat_rng_seed=777)
            self.assertTrue(len(best_pl.placed) > 0)
            self.assertGreaterEqual(st["evals_used"], 1)
            self.assertGreaterEqual(st["dmg_ratio"], 0.0)
        self.assertEqual((s0, oh0, rs0), (s1, oh1, rs1))


if __name__ == "__main__":
    unittest.main()
