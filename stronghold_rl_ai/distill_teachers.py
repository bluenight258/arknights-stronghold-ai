"""
===============================================================================
十专精 V7 冠军离线采集与软硬混合蒸馏工具（distill_teachers.py）
===============================================================================
核心目标（Wave 17 阶段 1）：
  1. 加载 5090 现成的 10 位 2.8.01 V7 (1227/56) 专精冠军，在真实 2.8.01 仿真环境中
     采用统一的 15 项纯被动策略（force_strategy=None，杜绝 1227 维零向量策略别名碰撞），
     用 GPU 批推理高速采集每阵营 120 局高质量通关/高轮轨迹（十阵营合计 1,200 局）；
  2. 记录老师在合法动作掩码内的软概率分布（T=1.2）、示范动作与蒙特卡洛折扣回报；
  3. 对 R1–R2 / 开局选策步偏重软 KL（0.85 KL + 0.15 CE）保留健康多阵营开局先验，
     对 R3–R15 成阵/摆位步加大权重（1.20x，0.65 KL + 0.35 CE）无损灌入 10 套 6 核运营与逐格摆位；
  4. 蒸馏至单一 hidden_dim=512 的 V7 (1227/56) 全能网络，导出 post_distill.pt / post_distill.onnx，
     并立刻执行 100 局全随机 5 Ban 零样本早检门控，达标后方可放行阶段 2 自由择阵 PPO！
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from env import (
    ACT_PICK_STRAT_START,
    NUM_STRAT_CANDIDATES,
    StrongholdRLEnv,
    TOTAL_ROUNDS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_OBS_DIM,
)
if torch is not None:
    from model import StrongholdActorCritic
else:
    StrongholdActorCritic = Any  # type: ignore[misc,assignment]
from train import (
    EvalStats,
    compute_generalist_eval_score,
    evaluate_model,
    save_checkpoint,
)

ROOT_DIR = Path(__file__).resolve().parent

# 已核实存于 5090 的 10 位 2.8.01 V7 (1227/56) 专精冠军清单
DEFAULT_V7_2801_TEACHERS: tuple[tuple[str, str], ...] = (
    ("乌萨斯", "runs/v7_big_ursus_nowaste/checkpoints/best.pt"),
    ("炎", "runs/v7_2801_yan/checkpoints/best.pt"),
    ("谢拉格", "runs/v7_2801_kjerag/checkpoints/best.pt"),
    ("维多利亚", "runs/v7_big_victoria_grid/checkpoints/best.pt"),
    ("叙拉古", "runs/v7_big_siracusa_grid/checkpoints/best.pt"),
    ("卡西米尔", "runs/v7_2801_kazimierz/checkpoints/best.pt"),
    ("萨尔贡", "runs/v7_big_sargon_nowaste/checkpoints/best.pt"),
    ("伊比利亚", "runs/v7_2801_iberia/checkpoints/best.pt"),
    ("莱塔尼亚", "runs/v7_big_leithanien_nowaste/checkpoints/best.pt"),
    ("阿戈尔", "runs/v7_2801_aegir/checkpoints/best.pt"),
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _load_v7_model(ckpt_path: Path, device: Any) -> StrongholdActorCritic:
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法加载专精老师权重。")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", V7_OBS_DIM))
    num_actions = int(ckpt.get("num_actions", V7_NUM_ACTIONS))
    hidden_dim = int(ckpt.get("hidden_dim", 384))
    num_blocks = int(ckpt.get("num_blocks", 4))
    if obs_dim not in (V7_OBS_DIM, V8_OBS_DIM) or num_actions != V7_NUM_ACTIONS:
        raise ValueError(f"老师权重非 V7/V8 (1227|2119 / 56) 架构：{ckpt_path} ({obs_dim}/{num_actions})")
    model = StrongholdActorCritic(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        use_hl_gauss_value=bool(ckpt.get("use_hl_gauss_value", False)),
        hl_num_bins=int(ckpt.get("hl_num_bins", 51)),
        use_aux_heads=bool(ckpt.get("use_aux_heads", False)),
        use_simba_norm=bool(ckpt.get("use_simba_norm", False)),
    ).to(device)
    model.load_pretrained_compatible(ckpt["model_state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _compute_mc_returns(rewards: list[float], gamma: float = 0.99) -> np.ndarray:
    n = len(rewards)
    out = np.zeros(n, dtype=np.float32)
    g = 0.0
    for i in range(n - 1, -1, -1):
        g = float(rewards[i]) + gamma * g
        out[i] = g
    return out


def collect_teacher_trajectories(
    faction: str,
    ckpt_path: Path,
    data_dir: Path,
    device: Any,
    *,
    target_episodes: int = 120,
    max_attempts: int = 300,
    temperature: float = 1.2,
    sample_prob: float = 0.15,
    sample_temp: float = 0.7,
    batch_envs: int = 16,
    gamma: float = 0.99,
    seed_base: int = 20000,
    stage2_focus_weight: float = 0.55,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """使用单阵营 V7 老师在统一 15 纯被动策略下批量采集高质量示范轨迹。"""
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法采集教师轨迹。")
    teacher = _load_v7_model(ckpt_path, device)
    t0 = time.perf_counter()
    target_episodes = max(1, int(target_episodes))
    max_attempts = max(target_episodes, int(max_attempts))
    n_envs = max(1, min(int(batch_envs), max_attempts))
    rng = np.random.default_rng(seed_base)

    envs = [
        StrongholdRLEnv(
            data_dir=data_dir,
            seed=seed_base + i,
            focus_faction=faction,
            stage2_focus_weight=stage2_focus_weight,
            upgrade_elite_gate=True,
            enable_tile_placement=True,
            force_strategy=None,
            force_strategy_prob=0.0,
        )
        for i in range(n_envs)
    ]

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    ep_buffers: list[dict[str, list[Any]]] = []
    seed_cursor = seed_base + 1000
    for env in envs:
        ob, info = env.reset(seed=seed_cursor)
        seed_cursor += 1
        obs_list.append(ob.astype(np.float32))
        mask_list.append(info["action_mask"].astype(np.bool_))
        ep_buffers.append(
            {"obs": [], "mask": [], "act": [], "probs": [], "is_early": [], "rew": []}
        )

    finished_episodes: list[dict[str, Any]] = []
    cleared_count = 0
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=device)

    with torch.no_grad():
        while len(finished_episodes) < max_attempts and cleared_count < target_episodes:
            obs_batch = np.stack(obs_list, axis=0)
            mask_batch = np.stack(mask_list, axis=0)
            obs_t = torch.from_numpy(obs_batch).to(device)
            mask_t = torch.from_numpy(mask_batch).to(device)
            logits, _ = teacher(obs_t, mask_t)

            # 1) 蒸馏目标软分布（T=temperature，严格掩码内归一化防 NaN）
            scaled_logits = torch.where(mask_t, logits.float() / float(temperature), neg_large)
            soft_probs = torch.softmax(scaled_logits, dim=-1)
            soft_probs = torch.where(mask_t, soft_probs, torch.zeros_like(soft_probs))
            soft_probs = soft_probs / soft_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            probs_np = soft_probs.cpu().numpy().astype(np.float16)

            # 2) 动作采样（85% argmax + 15% 低温探索防窄流形过拟合）
            greedy_act = torch.argmax(torch.where(mask_t, logits.float(), neg_large), dim=-1).cpu().numpy()
            samp_logits = torch.where(mask_t, logits.float() / float(sample_temp), neg_large)
            samp_probs = torch.softmax(samp_logits, dim=-1)
            samp_act = torch.multinomial(samp_probs, num_samples=1).squeeze(-1).cpu().numpy()

            for i, env in enumerate(envs):
                if len(finished_episodes) >= max_attempts or cleared_count >= target_episodes:
                    break
                act_i = int(samp_act[i]) if (sample_prob > 0.0 and rng.random() < sample_prob) else int(greedy_act[i])
                if not mask_batch[i, act_i]:
                    act_i = int(greedy_act[i])
                is_early = bool(env.round_num <= 2 or env.in_strategy_pick)

                buf = ep_buffers[i]
                buf["obs"].append(obs_batch[i].copy())
                buf["mask"].append(mask_batch[i].copy())
                buf["act"].append(act_i)
                buf["probs"].append(probs_np[i].copy())
                buf["is_early"].append(is_early)

                next_ob, rew, done, _trunc, info = env.step(act_i)
                buf["rew"].append(float(rew))

                if done:
                    cleared = bool(info.get("cleared", False))
                    rnd = int(info.get("round", 1))
                    focus_stg = int(info.get("focus_stage", 0))
                    ep_ret = float(sum(buf["rew"]))
                    if cleared:
                        cleared_count += 1
                    finished_episodes.append(
                        {
                            "cleared": cleared,
                            "round": rnd,
                            "focus_stage": focus_stg,
                            "ep_return": ep_ret,
                            "obs": np.stack(buf["obs"], axis=0).astype(np.float32),
                            "mask": np.stack(buf["mask"], axis=0).astype(np.bool_),
                            "act": np.asarray(buf["act"], dtype=np.int64),
                            "probs": np.stack(buf["probs"], axis=0).astype(np.float16),
                            "is_early": np.asarray(buf["is_early"], dtype=np.bool_),
                            "mc_return": _compute_mc_returns(buf["rew"], gamma=gamma),
                        }
                    )
                    ob_new, info_new = env.reset(seed=seed_cursor)
                    seed_cursor += 1
                    obs_list[i] = ob_new.astype(np.float32)
                    mask_list[i] = info_new["action_mask"].astype(np.bool_)
                    ep_buffers[i] = {"obs": [], "mask": [], "act": [], "probs": [], "is_early": [], "rew": []}
                else:
                    obs_list[i] = next_ob.astype(np.float32)
                    mask_list[i] = info["action_mask"].astype(np.bool_)

    # 优先收录通关局，不足时按 (cleared, round, focus_stage, ep_return) 降序补足高质量高轮局
    finished_episodes.sort(
        key=lambda e: (1 if e["cleared"] else 0, e["round"], e["focus_stage"], e["ep_return"]),
        reverse=True,
    )
    selected = finished_episodes[:target_episodes]

    obs_parts, mask_parts, act_parts, prob_parts, early_parts, ret_parts, w_parts = [], [], [], [], [], [], []
    sel_cleared = 0
    for ep in selected:
        if ep["cleared"]:
            sel_cleared += 1
        base_w = 1.25 if ep["cleared"] else 0.75
        round_mult = np.where(ep["is_early"], 1.0, 1.20).astype(np.float32)
        sw = (base_w * round_mult).astype(np.float32)
        obs_parts.append(ep["obs"])
        mask_parts.append(ep["mask"])
        act_parts.append(ep["act"])
        prob_parts.append(ep["probs"])
        early_parts.append(ep["is_early"])
        ret_parts.append(ep["mc_return"])
        w_parts.append(sw)

    dataset = {
        "obs": np.concatenate(obs_parts, axis=0),
        "mask": np.concatenate(mask_parts, axis=0),
        "act": np.concatenate(act_parts, axis=0),
        "teacher_probs": np.concatenate(prob_parts, axis=0),
        "is_early": np.concatenate(early_parts, axis=0),
        "mc_return": np.concatenate(ret_parts, axis=0),
        "sample_weight": np.concatenate(w_parts, axis=0),
    }
    stats = {
        "faction": faction,
        "attempts": len(finished_episodes),
        "selected_episodes": len(selected),
        "selected_cleared": sel_cleared,
        "raw_clear_rate": round(cleared_count / max(1, len(finished_episodes)), 4),
        "selected_clear_rate": round(sel_cleared / max(1, len(selected)), 4),
        "samples": int(dataset["act"].shape[0]),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    del teacher
    return dataset, stats


def merge_datasets(datasets: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = ("obs", "mask", "act", "teacher_probs", "is_early", "mc_return", "sample_weight")
    return {k: np.concatenate([d[k] for d in datasets], axis=0) for k in keys}


def compute_distill_batch_loss(
    student_logits: Any,
    student_values: Any,
    mask: Any,
    teacher_act: Any,
    teacher_probs: Any,
    is_early: Any,
    mc_return: Any,
    sample_weight: Any,
) -> tuple[Any, dict[str, float]]:
    """计算严格掩码内的分段软 KL + 硬 CE + 平滑 L1 价值蒸馏损失（零 NaN 保障）。"""
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=student_logits.device)
    s_masked = torch.where(mask, student_logits.float(), neg_large)
    log_p_s = F.log_softmax(s_masked, dim=-1)

    p_t = torch.where(mask, teacher_probs.float().clamp_min(0.0), torch.zeros_like(log_p_s))
    p_t_sum = p_t.sum(dim=-1, keepdim=True)
    # 极端防护：若某行全为 0，用 one-hot(teacher_act) 兜底
    fallback_oh = F.one_hot(teacher_act, num_classes=log_p_s.shape[-1]).float()
    p_t = torch.where(p_t_sum > 1e-6, p_t / p_t_sum.clamp_min(1e-8), fallback_oh)
    log_p_t = torch.log(p_t.clamp_min(1e-8))

    kl_diff = torch.where(mask, log_p_t - log_p_s, torch.zeros_like(log_p_s))
    kl_step = (p_t * kl_diff).sum(dim=-1).clamp_min(0.0)
    ce_step = F.cross_entropy(s_masked, teacher_act, reduction="none")

    w_kl = torch.where(is_early, torch.full_like(kl_step, 0.85), torch.full_like(kl_step, 0.65))
    w_ce = 1.0 - w_kl
    pi_loss = (sample_weight.float() * (w_kl * kl_step + w_ce * ce_step)).mean()
    v_loss = F.smooth_l1_loss(student_values.float(), mc_return.float(), beta=5.0)
    loss = pi_loss + 0.04 * v_loss

    with torch.no_grad():
        acc = float((s_masked.argmax(dim=-1) == teacher_act).float().mean().item())
    return loss, {
        "loss": float(loss.item()),
        "pi_loss": float(pi_loss.item()),
        "kl": float(kl_step.mean().item()),
        "ce": float(ce_step.mean().item()),
        "v_loss": float(v_loss.item()),
        "acc": acc,
    }


def train_distilled_student(
    dataset: dict[str, np.ndarray],
    *,
    hidden_dim: int = 512,
    num_blocks: int = 4,
    device: Any,
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 3.0e-4,
    weight_decay: float = 1e-4,
) -> tuple[StrongholdActorCritic, list[dict[str, float]]]:
    """用合并后的十专精轨迹训练单一 V7 全能学生模型。"""
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法执行蒸馏训练。")
    student = StrongholdActorCritic(
        obs_dim=V7_OBS_DIM,
        num_actions=V7_NUM_ACTIONS,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
    ).to(device)

    n_samples = int(dataset["act"].shape[0])
    # 全部样本常驻内存/显存（50万 × 1227 × 4B ≈ 2.4GB，RTX 5090 32GB 显存可整块直驻零搬运开销）
    use_gpu_resident = (device.type == "cuda") and (n_samples <= 900_000)
    store_dev = device if use_gpu_resident else torch.device("cpu")
    obs_all = torch.from_numpy(dataset["obs"]).to(store_dev)
    mask_all = torch.from_numpy(dataset["mask"]).to(store_dev)
    act_all = torch.from_numpy(dataset["act"]).to(store_dev)
    probs_all = torch.from_numpy(dataset["teacher_probs"]).to(store_dev)
    early_all = torch.from_numpy(dataset["is_early"]).to(store_dev)
    ret_all = torch.from_numpy(dataset["mc_return"]).to(store_dev)
    sw_all = torch.from_numpy(dataset["sample_weight"]).to(store_dev)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.10)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    history: list[dict[str, float]] = []
    student.train()
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        perm = torch.randperm(n_samples, device=store_dev)
        acc_metrics = {"loss": 0.0, "pi_loss": 0.0, "kl": 0.0, "ce": 0.0, "v_loss": 0.0, "acc": 0.0}
        batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            b_obs = obs_all[idx].to(device, non_blocking=True)
            b_mask = mask_all[idx].to(device, non_blocking=True)
            b_act = act_all[idx].to(device, non_blocking=True)
            b_probs = probs_all[idx].to(device, non_blocking=True)
            b_early = early_all[idx].to(device, non_blocking=True)
            b_ret = ret_all[idx].to(device, non_blocking=True)
            b_sw = sw_all[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_logits, s_val = student(b_obs, b_mask)
            else:
                s_logits, s_val = student(b_obs, b_mask)
            loss, m = compute_distill_batch_loss(s_logits, s_val, b_mask, b_act, b_probs, b_early, b_ret, b_sw)
            if not torch.isfinite(loss):
                raise RuntimeError(f"蒸馏损失出现非有限值：{loss.item()}")
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            for k, v in m.items():
                acc_metrics[k] += v
            batches += 1
        sched.step()
        ep_avg = {k: round(v / max(1, batches), 5) for k, v in acc_metrics.items()}
        ep_avg["epoch"] = ep
        ep_avg["lr"] = round(float(opt.param_groups[0]["lr"]), 7)
        ep_avg["elapsed_sec"] = round(time.perf_counter() - t_ep, 1)
        history.append(ep_avg)
        _log(
            f"  [Distill Epoch {ep:02d}/{epochs:02d}] loss={ep_avg['loss']:.4f} "
            f"(kl={ep_avg['kl']:.4f} ce={ep_avg['ce']:.4f} v={ep_avg['v_loss']:.3f}) | "
            f"模仿准确率={100.0 * ep_avg['acc']:.1f}% | lr={ep_avg['lr']:.2e} | {ep_avg['elapsed_sec']:.1f}s"
        )
    return student, history


def _format_eval_summary(ev: EvalStats, stage2_focus_weight: float) -> tuple[str, int, float]:
    c6_top = sorted([(k, v) for k, v in ev.core_6c_rates.items() if v > 0.0], key=lambda x: x[1], reverse=True)
    active_6c = sum(1 for v in ev.core_6c_rates.values() if float(v) >= 0.03)
    c6_str = " ".join(f"{k}:{100 * v:.0f}%" for k, v in c6_top[:8]) or "无"
    st_str = " ".join(f"{k}:{v}" for k, v in list(ev.top_strategies.items())[:5]) or "无"
    score = compute_generalist_eval_score(asdict(ev), stage2_focus_weight)
    msg = (
        f"通关率={100 * ev.clear_rate:.1f}% | 纯6核={100 * ev.pure_6core_rate:.1f}% (活跃阵营={active_6c}) | "
        f"双3核={100 * ev.dual_3core_rate:.1f}% | 混搭={100 * ev.flex_mix_rate:.1f}% | "
        f"均回={ev.avg_round:.2f}/{TOTAL_ROUNDS} | 均本={ev.avg_level:.2f} | 废金={ev.avg_gold_wasted:.2f} | "
        f"重装踩封锁={100 * ev.defender_sealed_rate:.2f}% | 综合分={score:.2f} | 6核Top=[{c6_str}] | 策略Top=[{st_str}]"
    )
    return msg, active_6c, score


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="十专精 V7 冠军离线采集与全能 V7 (1227/56) 软硬混合蒸馏")
    p.add_argument("--data-dir", default=str(ROOT_DIR / "data"), help="游戏静态数据目录")
    p.add_argument("--out-dir", default=str(ROOT_DIR / "runs" / "v7_2801_generalist"), help="蒸馏产物输出目录")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="运行设备")
    p.add_argument("--hidden-dim", type=int, default=512, help="学生网络 Entity Transformer 宽度（默认 512 ≈ 21.5M 参数）")
    p.add_argument("--num-blocks", type=int, default=4, help="学生网络 Transformer 层数")
    p.add_argument("--episodes-per-faction", type=int, default=120, help="每个阵营收录的高质量局数")
    p.add_argument("--max-attempts-per-faction", type=int, default=300, help="每个阵营最大采样局数上限")
    p.add_argument("--batch-envs", type=int, default=16, help="采集时并行环境数（批送 GPU 推理）")
    p.add_argument("--temperature", type=float, default=1.2, help="教师软标签温度")
    p.add_argument("--sample-prob", type=float, default=0.15, help="采集时低温探索采样比例")
    p.add_argument("--epochs", type=int, default=8, help="蒸馏训练轮数")
    p.add_argument("--batch-size", type=int, default=1024, help="蒸馏小批量大小")
    p.add_argument("--lr", type=float, default=3.0e-4, help="蒸馏初始学习率")
    p.add_argument("--stage2-focus-weight", type=float, default=0.55, help="通用对称 6 核奖励权重（用于采集回报与评测口径对齐）")
    p.add_argument("--eval-episodes", type=int, default=100, help="蒸馏后全随机 5 Ban 零样本早检评测局数")
    p.add_argument("--cache-npz", default="", help="可选蒸馏数据集 .npz 缓存路径（存在则直接复用，不存在则采集后写入）")
    p.add_argument("--gate-min-clear", type=float, default=0.42, help="早检门控最低通关率")
    p.add_argument("--gate-min-core6", type=float, default=0.45, help="早检门控最低纯 6 核率")
    p.add_argument("--gate-max-sealed", type=float, default=0.02, help="早检门控最高重装踩封锁率")
    p.add_argument("--no-fail-on-gate", action="store_true", help="即使未过早检门槛也返回 0（仅记录结果）")
    p.add_argument("--smoke", action="store_true", help="快速冒烟验证模式（2 阵营 × 2 局 + 2 epoch）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if torch is None:
        raise RuntimeError("当前 Python 环境未安装 PyTorch，请在 5090 GPU 环境运行 distill_teachers.py。")

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _log(f"🚀 十专精 V7 蒸馏启动 | GPU={torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    else:
        _log(f"💻 十专精 V7 蒸馏启动 | CPU | PyTorch {torch.__version__}")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    teachers = list(DEFAULT_V7_2801_TEACHERS)
    if args.smoke:
        teachers = teachers[:2]
        args.episodes_per_faction = min(args.episodes_per_faction, 2)
        args.max_attempts_per_faction = min(args.max_attempts_per_faction, 4)
        args.batch_envs = min(args.batch_envs, 2)
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 128)
        args.eval_episodes = min(args.eval_episodes, 8)

    cache_path = Path(args.cache_npz) if args.cache_npz else (out_dir / "distill_dataset.npz")
    collect_stats: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    if args.cache_npz and cache_path.is_file():
        _log(f"📦 直接复用已有蒸馏数据集缓存：{cache_path}")
        loaded = np.load(cache_path)
        merged = {k: loaded[k] for k in loaded.files}
    else:
        ds_list: list[dict[str, np.ndarray]] = []
        for idx_t, (fac, rel_ckpt) in enumerate(teachers):
            ckpt_p = Path(rel_ckpt)
            if not ckpt_p.is_absolute():
                ckpt_p = (ROOT_DIR / ckpt_p).resolve()
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"缺少专精老师权重 [{fac}]：{ckpt_p}")
            ds_f, st_f = collect_teacher_trajectories(
                faction=fac,
                ckpt_path=ckpt_p,
                data_dir=data_dir,
                device=device,
                target_episodes=args.episodes_per_faction,
                max_attempts=args.max_attempts_per_faction,
                temperature=args.temperature,
                sample_prob=args.sample_prob,
                batch_envs=args.batch_envs,
                seed_base=20000 + idx_t * 5000,
                stage2_focus_weight=args.stage2_focus_weight,
            )
            ds_list.append(ds_f)
            collect_stats.append(st_f)
            _log(
                f"  ✅ [{idx_t + 1:02d}/{len(teachers):02d}] {fac:<4s} | 尝试={st_f['attempts']:3d}局 "
                f"原始通关={100 * st_f['raw_clear_rate']:5.1f}% -> 收录={st_f['selected_episodes']}局"
                f"(通关={st_f['selected_cleared']}) | 样本={st_f['samples']:,} | {st_f['elapsed_sec']:.1f}s"
            )
        merged = merge_datasets(ds_list)
        if not args.smoke:
            np.savez_compressed(cache_path, **merged)
            _log(f"💾 已缓存十专精蒸馏数据集：{cache_path} ({cache_path.stat().st_size / 1024 / 1024:.1f} MB | 总样本={len(merged['act']):,})")

    _log(
        f"🧠 开始训练单一 V7 全能学生模型：d_model={args.hidden_dim}, layers={args.num_blocks}, "
        f"总样本={len(merged['act']):,}, epochs={args.epochs}, bs={args.batch_size}, lr={args.lr:.2e}"
    )
    student, history = train_distilled_student(
        merged,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    _log(f"📊 蒸馏完成！正在执行 {args.eval_episodes} 局全随机 5 Ban（focus_faction=None）零样本早检评测...")
    ev = evaluate_model(
        student,
        device,
        data_dir,
        num_episodes=args.eval_episodes,
        focus_faction=None,
        stage2_focus_weight=args.stage2_focus_weight,
        upgrade_elite_gate=True,
        enable_tile_placement=True,
        force_strategy=None,
        force_strategy_prob=0.0,
    )
    ev_msg, active_6c, score = _format_eval_summary(ev, args.stage2_focus_weight)
    _log(f"🎯 [阶段 1 蒸馏零样本早检] {ev_msg}")

    passed_gate = bool(
        ev.clear_rate >= args.gate_min_clear
        and ev.pure_6core_rate >= args.gate_min_core6
        and ev.defender_sealed_rate <= args.gate_max_sealed
    )
    if args.smoke:
        passed_gate = True

    meta = {
        "stage": "post_distill",
        "enable_tile_placement": True,
        "upgrade_elite_gate": True,
        "stage2_focus_weight": args.stage2_focus_weight,
        "focus_faction": None,
        "allowed_strategies": [],
        "force_strategy": None,
        "force_strategy_prob": 0.0,
        "teachers": [f for f, _ in teachers],
        "distill_samples": int(len(merged["act"])),
        "distill_epochs": int(args.epochs),
        "passed_gate": passed_gate,
        "active_6core_factions": active_6c,
        "generalist_score": round(score, 3),
        "eval": asdict(ev),
    }
    post_pt = ckpt_dir / "post_distill.pt"
    post_onnx = ckpt_dir / "post_distill.onnx"
    save_checkpoint(student, None, post_pt, meta, post_onnx)
    _log(f"💾 已导出蒸馏权重：{post_pt} | ONNX：{post_onnx} ({post_onnx.stat().st_size:,} B)")

    summary = {
        "passed_gate": passed_gate,
        "gate_thresholds": {
            "min_clear": args.gate_min_clear,
            "min_core6": args.gate_min_core6,
            "max_sealed": args.gate_max_sealed,
        },
        "hidden_dim": args.hidden_dim,
        "num_blocks": args.num_blocks,
        "total_samples": int(len(merged["act"])),
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "collect_stats": collect_stats,
        "train_history": history,
        "eval": asdict(ev),
        "active_6core_factions": active_6c,
        "generalist_score": round(score, 3),
    }
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if passed_gate:
        _log(f"✅ 阶段 1 早检门控通过！（耗时 {summary['elapsed_min']:.1f} 分钟）可放行进入阶段 2 自由择阵 PPO！")
        return 0
    _log(
        f"❌ 阶段 1 早检未达标：clear={100*ev.clear_rate:.1f}% (需>={100*args.gate_min_clear:.0f}%), "
        f"pure6={100*ev.pure_6core_rate:.1f}% (需>={100*args.gate_min_core6:.0f}%), "
        f"sealed={100*ev.defender_sealed_rate:.2f}% (需<={100*args.gate_max_sealed:.1f}%)"
    )
    return 0 if args.no_fail_on_gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
