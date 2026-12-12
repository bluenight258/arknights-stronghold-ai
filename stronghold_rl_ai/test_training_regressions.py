"""训练与部署回归测试。除可选的端到端训练外均可在 CPU 上独立运行。"""
from __future__ import annotations

import json
import pickle
import random
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
for path in (ROOT, ROOT.parent, ROOT.parent / "stronghold_maa"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import batch_train_factions
import distill_pivot_generalist as distill
import run_v8_ablation_5090 as ablation
import train
from checkpoint_config import evaluation_kwargs, model_kwargs
from combat_sim import EnemySpawn, EnemyTemplate
from env import (
    ACT_END_BALANCED, ACT_PICK_STRAT_START, ACT_REFRESH, SHOP_SLOTS, StrongholdRLEnv,
    SHOP_OBS_OFFSET, UnitInst, V7_NUM_ACTIONS, V7_OBS_DIM, V8_CTX_DIM, V8_OBS_DIM, V8_SHOP_EXTRA_DIM,
    generalist_observations,
)
from v8_algo import blend_crn_group_advantages, compute_training_returns


class SimulationTests(unittest.TestCase):
    def test_zero_values_and_immediate_spawn(self):
        waves = StrongholdRLEnv(data_dir=DATA).catalog.waves
        for key, raw in waves.enemies_raw.items():
            if raw.get("atk") == 0 or raw.get("def") == 0:
                enemy = waves._build_enemy(key, 1, False)
                if raw.get("atk") == 0:
                    self.assertEqual(enemy.atk, 0)
                if raw.get("def") == 0:
                    self.assertEqual(enemy.defense, 0)
        spawns, _ = waves.sample_wave(14, random.Random(31))
        self.assertEqual(spawns[0].spawn_time, 0)

    def test_r14_without_hp_lock(self):
        tiny = EnemyTemplate(
            key="tiny", name="tiny", hp=100., atk=1., defense=0., res=0., speed=.2,
            interval=2., attack_range=0., arts=False, life_points=30, is_boss=True,
        )
        huge = replace(tiny, hp=1e9, speed=10.)
        for won in (False, True):
            env = StrongholdRLEnv(data_dir=DATA, r14_primary_clear=True,
                                  stack_boss_reward=False, difficulty_mode="mode_single_20")
            env.reset(seed=202802)
            env.step(ACT_PICK_STRAT_START)
            env.round_num = 14
            env.hp = env.virtual_hp = 12
            env.money = 0
            env.board = [UnitInst(spec=env.catalog.operators["玛恩纳"], elite=True)] if won else []
            env.bench = []
            env.current_spawns = (EnemySpawn(0., "upper", tiny if won else huge),)
            _, _, done, _, info = env.step(ACT_END_BALANCED)
            self.assertEqual(info["real_r14_cleared"], won)
            self.assertEqual(done, not won)
            if not won:
                self.assertFalse(info["cleared"])
                continue
            env.money = 0
            env.board = []
            env.current_spawns = (EnemySpawn(0., "upper", huge),)
            _, _, done, _, info = env.step(ACT_END_BALANCED)
            self.assertTrue(done and info["cleared"])
            self.assertFalse(info["r15_boss_cleared"])

    def test_extra_refresh_does_not_change_opponents(self):
        envs = [StrongholdRLEnv(data_dir=DATA, stack_boss_reward=True) for _ in range(2)]
        for env in envs:
            env.reset(seed=90000)
            _, _, _, _, info = env.step(ACT_PICK_STRAT_START)
        self.assertTrue(info["action_mask"][ACT_REFRESH])
        envs[1].step(ACT_REFRESH)
        for r in range(1, 16):
            self.assertEqual(envs[0].round_num, r)
            self.assertEqual(envs[0].current_spawns, envs[1].current_spawns)
            self.assertEqual(envs[0]._combat_rng.getstate(), envs[1]._combat_rng.getstate())
            for env in envs:
                env.step(ACT_END_BALANCED)

    def test_live_difficulty_and_enemy_hint(self):
        from stronghold_maa.agent.onnx_brain import OnnxStrongholdBrain
        solo = OnnxStrongholdBrain(brain_mode="rule", model_path="generalist_v7_2801.onnx")
        coop = OnnxStrongholdBrain(brain_mode="rule", model_path="coop/ursus_v7_sb.onnx")
        self.assertEqual(solo.env.difficulty_mode, "mode_single_20")
        self.assertEqual(coop.env.difficulty_mode, "mode_multi_abyss")
        key = next(sp.enemy.key for sp in solo.env.catalog.waves.sample_wave(14, random.Random(31))[0]
                   if sp.enemy.is_boss)
        hp = []
        for brain in (solo, coop):
            brain._refresh_wave_preview(14)
            brain._refresh_wave_preview(14, key)
            hp.append(next(s.enemy.hp for s in brain.env.current_spawns if s.enemy.key == key))
        self.assertAlmostEqual(hp[1] / hp[0], 1.5, places=4)


class TrainingTests(unittest.TestCase):
    @unittest.skipUnless(train.torch is not None, "必须安装 PyTorch 才能验证 PPO 权重续训")
    def test_ppo_resume_matches_uninterrupted_cpu(self):
        # 先跑完两轮，再从第一轮的快照重跑第二轮。两次使用相同的学习率时间表。
        torch = train.torch
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(
            train.StrongholdActorCritic, "export_onnx"
        ):
            root = Path(tmp)
            args = [
                "train.py", "--out-dir", tmp, "--device", "cpu", "--seed", "37",
                "--hidden-dim", "32", "--num-blocks", "1", "--bc-episodes", "0",
                "--num-envs", "2", "--env-workers", "1", "--steps-per-env", "4",
                "--minibatch-size", "8", "--ppo-epochs", "1", "--ppo-updates", "2",
                "--snapshot-interval", "1", "--snapshot-full-state", "--eval-episodes", "1", "--eval-interval", "2",
                "--crn-group-size", "2", "--sil-buffer-size", "2", "--v8-recipe",
            ]
            with patch.object(sys, "argv", args):
                self.assertEqual(train.main(), 0)
            ckpts = root / "checkpoints"
            resumed = root / "resumed"
            args = ["train.py", "--resume", str(ckpts / "upd_0001.pt"),
                    "--out-dir", str(resumed), "--device", "cpu"]
            with patch.object(sys, "argv", args):
                self.assertEqual(train.main(), 0)
            first = torch.load(ckpts / "latest.pt", map_location="cpu", weights_only=False)
            second = torch.load(resumed / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(second["meta"]["env_steps"], 16)
            for name, param in first["model_state"].items():
                torch.testing.assert_close(param, second["model_state"][name], rtol=0, atol=0)
            for x, y in zip(first["training_state"]["obs_mask"], second["training_state"]["obs_mask"]):
                np.testing.assert_array_equal(x, y)

    def test_crn_per_episode_weight_and_equal_returns(self):
        ids = np.array([0] + [1] * 99)
        groups = np.ones_like(ids)
        values = ids.astype(float) * 10
        result = blend_crn_group_advantages(np.zeros(100), groups, values, episode_ids=ids, crn_alpha=1)
        np.testing.assert_allclose(result, 2 * ids - 1, atol=1e-6)
        equal = np.full(100, 123.456, dtype=np.float32)
        adv = np.arange(100)
        np.testing.assert_array_equal(
            blend_crn_group_advantages(adv, groups, equal, episode_ids=ids),
            blend_crn_group_advantages(adv, groups, equal, crn_alpha=0),
        )

    def test_curriculum_changes_only_at_reset_and_stays_paired(self):
        vec = train.VectorizedEnvs(2, DATA, crn_group_size=2)
        vec.reset_all()
        vec.step_all(np.full(2, ACT_PICK_STRAT_START))
        vec.set_boss_hp_scales([.55, .55])
        self.assertEqual([e.boss_hp_scale for e in vec.envs], [1., 1.])
        first = vec._alloc_seed_for_slot(0)
        vec.set_boss_hp_scales([.9, .9])
        self.assertEqual(first, vec._alloc_seed_for_slot(1))
        self.assertEqual(first[2], .55)
        vec.reset_all()
        np.testing.assert_allclose(vec.last_boss_scales, .9)

    def test_resume_serial(self):
        self._check_resume(train.VectorizedEnvs)

    def test_resume_multiprocessing(self):
        self._check_resume(train.SubprocVecEnv, num_workers=2)

    def _check_resume(self, constructor, **kwargs):
        vec = constructor(num_envs=4, data_dir=DATA, crn_group_size=2, stack_boss_reward=True, **kwargs)
        self.addCleanup(vec.close)
        vec.reset_all()
        vec.step_all(np.full(4, ACT_PICK_STRAT_START))
        vec.step_all(np.array([ACT_REFRESH, ACT_END_BALANCED] * 2))
        vec.set_boss_hp_scales([.65] * 4)
        saved = pickle.dumps(vec.state_dict())

        def rollout():
            rows = []
            for _ in range(16):
                actions = np.full(4, ACT_END_BALANCED)
                if rows:
                    actions[rows[-1][1][:, ACT_PICK_STRAT_START]] = ACT_PICK_STRAT_START
                o, m, r, d, finished = vec.step_all(actions)
                rows.append((o, m, r, d, vec.last_seed_groups.copy(), vec.last_boss_scales.copy(),
                             [f["episode_return"] for f in finished]))
            return rows

        expected = rollout()
        self.assertTrue(any(row[-1] for row in expected))
        vec.load_state_dict(pickle.loads(saved))
        for before, after in zip(expected, rollout()):
            for x, y in zip(before, after):
                np.testing.assert_array_equal(x, y)

    def test_discount_units(self):
        rewards = [1., 2., 3.]
        ends = [False, True, True]
        np.testing.assert_allclose(compute_training_returns(rewards, ends, .5), [4.5, 3.5, 3.])
        np.testing.assert_allclose(compute_training_returns(rewards, ends, None, step_gamma=.5),
                                   [2.75, 3.5, 3.])

    def test_distillation_hides_teacher_focus_including_cached_data(self):
        obs = np.ones((2, V8_OBS_DIM), dtype=np.float32)
        offset = V7_OBS_DIM + V8_CTX_DIM + 1
        obs[0, SHOP_OBS_OFFSET + 1] = 0  # 装备，保留攻速词条。
        obs[0, offset] = .35
        expected = obs.copy()
        expected[:, offset + np.arange(SHOP_SLOTS) * V8_SHOP_EXTRA_DIM] = 0
        expected[0, offset] = .35
        np.testing.assert_array_equal(generalist_observations(obs), expected)
        self.assertTrue(np.all(obs[1] == 1.))
        np.testing.assert_array_equal(generalist_observations(obs[0]), expected[0])
        v7 = obs[:, :V7_OBS_DIM]
        np.testing.assert_array_equal(generalist_observations(v7), v7)
        with TemporaryDirectory() as tmp:
            data = {k: np.ones(2) for k in distill.DATASET_KEYS}
            data.update(obs=obs, mask=np.ones((2, V7_NUM_ACTIONS)), teacher_probs=np.ones((2, V7_NUM_ACTIONS)))
            path = Path(tmp) / "dataset.npz"
            np.savez(path, **data)
            loaded, _ = distill.load_dataset_npz(path)
            np.testing.assert_array_equal(loaded["obs"], expected)

    def test_generalist_matches_unfocused_env(self):
        env = StrongholdRLEnv(data_dir=DATA, enable_v8_obs=True)
        env.reset(seed=90000)
        env.step(ACT_PICK_STRAT_START)
        original = env.get_obs()
        env.focus_faction = next(c for card in env.shop if card.op_spec
                                 for c in card.op_spec.core_covenants)
        focused = env.get_obs()
        self.assertFalse(np.array_equal(original, focused))
        np.testing.assert_array_equal(generalist_observations(focused), original)

    def test_checkpoint_configuration(self):
        meta = dict(difficulty_mode="mode_single_20", r14_primary_clear=True, negative_hp_penalty=True,
                    use_simba_norm=True, use_hl_gauss_value=True, use_aux_heads=True, hl_num_bins=101)
        ckpt = dict(meta=meta, obs_dim=V8_OBS_DIM, num_actions=V7_NUM_ACTIONS)
        model = model_kwargs(ckpt)
        env = evaluation_kwargs(ckpt)
        self.assertTrue(model["use_hl_gauss_value"] and model["use_simba_norm"] and model["use_aux_heads"])
        self.assertEqual(model["hl_num_bins"], 101)
        self.assertTrue(env["enable_v8_obs"] and env["negative_hp_penalty"] and env["r14_primary_clear"])
        self.assertEqual(env["difficulty_mode"], "mode_single_20")
        with self.assertRaises(ValueError):
            model_kwargs(dict(ckpt, num_actions=28))

    def test_atomic_save_and_export_errors(self):
        def partial_save(data, filename):
            Path(filename).write_bytes(b"partial")
            raise OSError("disk full")

        with TemporaryDirectory() as tmp, patch.object(train, "torch") as fake:
            path = Path(tmp) / "latest.pt"
            path.write_bytes(b"previous")
            fake.save.side_effect = partial_save
            with self.assertRaisesRegex(OSError, "disk full"):
                train._write_checkpoint(path, {})
            self.assertEqual(path.read_bytes(), b"previous")
            fake.save.side_effect = lambda data, f: Path(f).write_bytes(b"saved")
            model = Mock(hl_num_bins=51)
            model.export_onnx.side_effect = ValueError("bad export")
            with self.assertRaisesRegex(RuntimeError, "ONNX"):
                train.save_checkpoint(model, None, path, {}, path.with_suffix(".onnx"))
            self.assertEqual(path.read_bytes(), b"saved")
            with patch.dict(sys.modules, {"onnx": None, "onnxruntime": None}):
                self.assertFalse(batch_train_factions.verify_onnx_io_dims(path))
                with self.assertRaisesRegex(RuntimeError, "无法验证"):
                    distill.verify_v7_onnx_file(path)

    def test_invalid_latest_never_silently_restarts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoints" / "latest.pt"
            path.parent.mkdir()
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(RuntimeError, "无法读取已有断点"):
                batch_train_factions.inspect_checkpoint_state(Path(tmp), 100)

    def test_pivot_eval_uses_consistent_solo_mode(self):
        from eval_pivot_hybrid import build_eval_env
        solo = build_eval_env(data_dir=DATA, mode="solo", stack_boss_reward=True, enable_tile_placement=True)
        self.assertEqual(solo.difficulty_mode, solo.catalog.waves.difficulty_mode)
        self.assertTrue(solo.r14_primary_clear and solo.negative_hp_penalty)

    def test_ablation_seeds_and_failure_isolation(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            arm = ablation.ABLATION_ARMS[0].name
            args = ["--out-root", tmp, "--factions", "乌萨斯", "--arms", arm, "--smoke", "--seed", "81"]
            def run_child(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index("--seed") + 1], "81")
                self.assertEqual(kwargs["env"]["PYTHONHASHSEED"], "81")
                log = Path(cmd[cmd.index("--out-dir") + 1]) / "logs"
                log.mkdir()
                (log / "metrics.jsonl").write_text('{"stage":"ppo_eval","clear_rate":1}', encoding="utf8")
                return 0
            report = Path(tmp) / "ablation_summary.json"
            with patch.object(ablation.subprocess, "call", side_effect=run_child):
                self.assertEqual(ablation.main(args), 0)
            first = json.loads(report.read_text("utf8"))[0]
            with patch.object(ablation.subprocess, "call", return_value=3):
                self.assertEqual(ablation.main(args), 1)
            failed = json.loads(report.read_text("utf8"))[0]
            self.assertNotEqual(first["run_dir"], failed["run_dir"])
            self.assertEqual(failed["status"], "failed")
            self.assertNotIn("peak_clear_pct", failed)


if __name__ == "__main__":
    unittest.main()
