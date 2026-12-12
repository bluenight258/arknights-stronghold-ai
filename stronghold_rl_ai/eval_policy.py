"""
卫戍协议强化学习 AI 独立评测脚本：
在完全相同的固定随机种子集上，正面对比：
  1. 随机合法策略（Random）
  2. 启发式规则老师（TeacherPolicy）
  3. 已训练好的本地小模型（checkpoints/best.pt）
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from env import StrongholdRLEnv, TOTAL_ROUNDS, NUM_ACTIONS, OBS_DIM, normalize_faction_name
from checkpoint_config import evaluation_kwargs, load_model
from train import EvalStats, _evaluate_loop, evaluate_model, evaluate_teacher


def evaluate_random(
    data_dir: Path,
    num_episodes: int,
    seed_base: int = 90000,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    stage2_focus_weight: float = 0.0,
    greedy_stack_mode: bool = False,
    enable_tile_placement: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    **env_kwargs: Any,
) -> EvalStats:
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        stage2_focus_weight=stage2_focus_weight,
        greedy_stack_mode=greedy_stack_mode,
        enable_tile_placement=enable_tile_placement,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        **env_kwargs,
    )
    rng = np.random.default_rng(12345)

    def _rand_act(_obs: np.ndarray, mask: np.ndarray, _e: StrongholdRLEnv) -> int:
        valid = np.flatnonzero(mask)
        return int(rng.choice(valid))

    return _evaluate_loop(env, _rand_act, num_episodes, seed_base)


def _fmt(name: str, s: EvalStats) -> str:
    return (
        f"{name:<14s} | 通关率={100 * s.clear_rate:5.1f}% | 均回={s.avg_round:5.2f}/{TOTAL_ROUNDS} | "
        f"均本={s.avg_level:4.2f} | 均血={s.avg_hp:4.1f} | 均回报={s.avg_reward:6.2f} | 精锐={s.avg_elites:4.2f} | "
        f"远死={s.avg_ranged_deaths:4.2f} | 核层={s.avg_core_layers:5.1f} | 助力={s.avg_zhuli_layers:4.1f} | 浪费金={s.avg_gold_wasted:4.1f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="评测卫戍协议强化学习小模型")
    parser.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent / "runs" / "default" / "checkpoints" / "best.pt"))
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--focus-faction", default=None, help="专精评测阵营（锁定不被 Ban；留空自动沿用 checkpoint meta）")
    parser.add_argument("--exclude-factions", default=None, help="评测时强制 Ban 掉的阵营（逗号分隔；留空自动沿用 checkpoint meta）")
    parser.add_argument("--allowed-strategies", default=None, help="锁定评测策略池（逗号分隔；留空自动沿用 checkpoint meta）")
    args = parser.parse_args()

    episodes = max(1, int(args.episodes))
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.checkpoint)
    env_options = evaluation_kwargs({"obs_dim": OBS_DIM, "num_actions": NUM_ACTIONS})
    ckpt: dict[str, Any] | None = None
    device: Any = None
    meta: dict[str, Any] = {}
    if ckpt_path.is_file():
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        env_options = evaluation_kwargs(ckpt)
        meta = ckpt.get("meta") or {}

    if args.focus_faction is not None:
        focus = normalize_faction_name(args.focus_faction)
    else:
        focus = normalize_faction_name(meta.get("focus_faction"))

    if args.exclude_factions is not None:
        raw_excl = [x.strip() for x in str(args.exclude_factions).replace("，", ",").split(",") if x.strip()]
    else:
        raw_excl = [str(x).strip() for x in (meta.get("exclude_factions") or ()) if str(x).strip()]
    excl = tuple(x for x in (normalize_faction_name(s) for s in raw_excl) if x)

    if args.allowed_strategies is not None:
        strats = tuple(x.strip() for x in str(args.allowed_strategies).replace("，", ",").split(",") if x.strip())
    else:
        strats = tuple(str(x).strip() for x in (meta.get("allowed_strategies") or ()) if str(x).strip())

    pure_outcome = bool(meta.get("pure_outcome_reward", False))
    upgrade_gate = bool(meta.get("upgrade_elite_gate", False))
    greedy_stack = bool(meta.get("greedy_stack_mode", False))
    force_strat = str(meta.get("force_strategy") or "").strip() or None
    force_prob = float(meta.get("force_strategy_prob", 0.0) or 0.0) if force_strat else 0.0
    if "stage2_focus_weight" in meta and meta["stage2_focus_weight"] is not None:
        s2_weight = float(meta["stage2_focus_weight"])
    else:
        s2_weight = 0.0 if pure_outcome else (1.5 if focus else 0.0)

    eval_kwargs = dict(
        focus_faction=focus,
        exclude_factions=excl,
        allowed_strategies=strats,
        stage2_focus_weight=s2_weight,
        greedy_stack_mode=greedy_stack,
        **env_options,
        force_strategy=force_strat,
        force_strategy_prob=force_prob,
        upgrade_elite_gate=upgrade_gate,
        pure_outcome_reward=pure_outcome,
    )

    arch = "V8" if env_options["enable_v8_obs"] else ("V7" if env_options["enable_tile_placement"] else "V6")
    goal = "R14" if env_options["r14_primary_clear"] else "R15"
    print(f"=== 卫戍协议 AI 正面评测（固定 {episodes} 局 | 专精={focus or '通才'} | "
          f"架构={arch} | 难度={env_options['difficulty_mode']} | 通关={goal}）===")
    print(_fmt("Random随机", evaluate_random(data_dir, episodes, **eval_kwargs)))
    print(_fmt("规则老师Teacher", evaluate_teacher(data_dir, episodes, **eval_kwargs)))

    if ckpt is not None:
        model = load_model(ckpt, device)
        print(_fmt("训练后RL小模型", evaluate_model(model, device, data_dir, episodes, **eval_kwargs)))
    else:
        print(f"（未找到权重文件 {ckpt_path}，仅展示了 Random 与规则老师基准）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
