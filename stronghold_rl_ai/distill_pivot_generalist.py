"""
===============================================================================
随机 5 Ban「前期节奏 + 先升后碰 + 锚点转型 + 十专精交棒」通才蒸馏管线
（distill_pivot_generalist.py）
===============================================================================
核心流程：
  1. 混合教师离线采集（collect_pivot_hybrid_trajectories）：
     - 全随机 5 Ban（每局 env.reset() 前强制还原 env.focus_faction = None）、
       统一 15 项纯被动策略（force_strategy=None，杜绝零向量别名碰撞）、
       V7 逐格选位（1227 维观测 / 56 维动作）；
     - 一次性将 10 位 V7 专精老师（Wave 19 / Wave 18 / auto / 自定义 JSON）加载到 GPU；
     - 借助 HybridPivotPolicy 在转型前由 PivotRuleTeacher 执行确定性运营与「先升后碰」铁律，
       命中高阶锚点卡后同步锁定阵营（sync_env_focus=True）并平滑交棒对应专精老师
       （仅专精阶段启用轻度低温探索采样，护栏拦截步自动转为安全动作硬 CE）；
     - 按质量过滤与阵营均衡配额筛选轨迹，支持 dataset.npz 原子缓存与 --reuse-dataset 复用。
  2. 软硬混合蒸馏训练（train_pivot_student）：
     - 严格在合法动作掩码内计算分段软 KL + 硬 CE + Smooth L1 价值损失（单合法动作行零 NaN）；
     - 转型前与护栏拦截步采用纯硬 CE（kl=0.0, ce=1.0）并对关键决策加权，
       转型后专精步采用软硬混合（kl=0.65, ce=0.35, w=1.15, T=1.2）；
     - 支持 --init-from 热启动（兼容 load_pretrained_compatible），BF16 AMP、梯度裁剪 1.0、
       余弦学习率衰减，导出 checkpoints/post_distill.pt 与 checkpoints/post_distill.onnx
       （opset 17 + 严格维度与数值校验），生成 distill_summary.json。
  3. 随机 5 Ban 评估门控：
     - 输出 stack_boss_reward 终局过 Boss 率、6 核率、活跃阵营数、平均主阵营层数、
       平均回合、平均余钱与真实血量参考摘要（可选追加独立真实血量评测）。
  4. 可选 Stage 2 PPO 自动衔接（--then-ppo-updates N）：
     - 以 post_distill.pt 热启动并挂载分段参考 KL 锚定，调用 train.py 子进程输出至
       <out_dir>/ppo_stage2，并回写最终 best.pt / best.onnx 至 distill_summary.json。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from distill_teachers import _load_v7_model, _log
from v8_algo import compute_training_returns
from env import (
    generalist_observations,
    ACT_END_BALANCED,
    StrongholdRLEnv,
    TOTAL_ROUNDS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_OBS_DIM,
)
from train import (
    EvalStats,
    _evaluate_loop,
    compute_generalist_eval_score,
    evaluate_model,
    save_checkpoint,
)

if torch is not None:
    from model import StrongholdActorCritic, predict_single
else:
    StrongholdActorCritic = Any  # type: ignore[misc,assignment]
    predict_single = None  # type: ignore[assignment]


# ── 转型前关键动作标签权重与默认蒸馏超参 ─────────────────────────────────────
PRE_PIVOT_TAG_WEIGHTS: dict[str, float] = {
    "upgrade_before_triple": 2.0,
    "sell_for_upgrade_triple": 1.8,
    "freeze_for_upgrade_triple": 1.8,
    "promo_anchor": 1.6,
    "shop_anchor": 1.6,
    "triple_buy": 1.3,
    "pair_buy": 1.3,
}
DEFAULT_PRE_PIVOT_WEIGHT: float = 1.0
SPECIALIST_WEIGHT: float = 1.15
GUARD_BLOCKED_WEIGHT: float = 1.4
RULE_FALLBACK_WEIGHT: float = 1.0

DEFAULT_PRE_PIVOT_KL_WEIGHT: float = 0.0
DEFAULT_PRE_PIVOT_CE_WEIGHT: float = 1.0
DEFAULT_SPECIALIST_KL_WEIGHT: float = 0.65
DEFAULT_SPECIALIST_CE_WEIGHT: float = 0.35
DEFAULT_TEMPERATURE: float = 1.2
DEFAULT_GAMMA: float = 0.99

UPGRADE_TRIPLE_TAGS: tuple[str, ...] = (
    "upgrade_before_triple",
    "sell_for_upgrade_triple",
    "freeze_for_upgrade_triple",
)
ANCHOR_TAGS: tuple[str, ...] = ("promo_anchor", "shop_anchor")
UNPIVOTED_BUCKET: str = "__unpivoted__"

DATASET_KEYS: tuple[str, ...] = (
    "obs",
    "mask",
    "action",
    "teacher_probs",
    "kl_weight",
    "ce_weight",
    "sample_weight",
    "mc_return",
)

# 已逐行核实存在于 train.py (argparse 定义) 中的 Stage 2 PPO 参数白名单
VERIFIED_TRAIN_CLI_FLAGS: frozenset[str] = frozenset({
    "--data-dir",
    "--seed",
    "--out-dir",
    "--device",
    "--hidden-dim",
    "--num-blocks",
    "--bc-episodes",
    "--ppo-updates",
    "--num-envs",
    "--env-workers",
    "--steps-per-env",
    "--ppo-epochs",
    "--minibatch-size",
    "--lr",
    "--eval-interval",
    "--eval-episodes",
    "--init-from",
    "--stage2-focus-weight",
    "--upgrade-elite-gate",
    "--vf-warmup-updates",
    "--ent-coef-start",
    "--ent-coef-end",
    "--target-kl",
    "--stack-boss-reward",
    "--smooth-boss-reward",
    "--enable-tile-placement",
    "--enable-v8-obs",
    "--v8-recipe",
    "--round-gae",
    "--hl-gauss-value",
    "--use-aux-heads",
    "--phase-balance",
    "--crn-group-size",
    "--boss-curriculum",
    "--sil-buffer-size",
    "--exit-placement-interval",
    "--amp-bf16",
    "--anchor-ckpt",
    "--anchor-kl-coef",
    "--anchor-kl-end",
    "--anchor-early-mult",
    "--snapshot-interval",
})


def _import_pivot_policy() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str], Any, Any]:
    """延迟导入 pivot_policy，确保无 torch 或单独查看 --help 时不被阻塞。"""
    from pivot_policy import (
        FACTION_TO_WAVE18_PT,
        FACTION_TO_WAVE19_PT,
        FACTION_TO_WAVE21_PT,
        FACTION_TO_WAVE22_PT,
        HybridPivotPolicy,
        PivotRuleTeacher,
    )

    return FACTION_TO_WAVE18_PT, FACTION_TO_WAVE19_PT, FACTION_TO_WAVE21_PT, FACTION_TO_WAVE22_PT, HybridPivotPolicy, PivotRuleTeacher


def _resolve_path(raw: str | Path, base_dir: Path = ROOT_DIR) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _pick_safe_valid_action(mask: np.ndarray) -> int:
    """从合法动作掩码中选择兜底安全动作（优先 ACT_END_BALANCED）。"""
    m = np.asarray(mask, dtype=np.bool_)
    if ACT_END_BALANCED < m.shape[0] and bool(m[ACT_END_BALANCED]):
        return int(ACT_END_BALANCED)
    valid_idx = np.flatnonzero(m)
    if valid_idx.size == 0:
        raise ValueError("动作掩码中不存在任何合法动作（全 False）。")
    return int(valid_idx[0])


# ── 纯 NumPy 监督目标与权重构造（无 PyTorch 也可直接单测）───────────────────
def build_masked_one_hot(
    action: int,
    mask: np.ndarray,
    label_smoothing: float = 0.0,
) -> np.ndarray:
    """在合法掩码子空间内构造 one-hot 或轻度标签平滑概率分布（float32）。"""
    m = np.asarray(mask, dtype=np.bool_)
    num_actions = int(m.shape[0])
    valid_idx = np.flatnonzero(m)
    if valid_idx.size == 0:
        raise ValueError("build_masked_one_hot 收到全 False 掩码。")

    act = int(action)
    if not (0 <= act < num_actions and bool(m[act])):
        act = _pick_safe_valid_action(m)

    eps = max(0.0, min(0.20, float(label_smoothing)))
    probs = np.zeros(num_actions, dtype=np.float32)
    if valid_idx.size == 1 or eps <= 0.0:
        probs[act] = 1.0
        return probs

    off_val = eps / float(valid_idx.size - 1)
    probs[valid_idx] = off_val
    probs[act] = 1.0 - eps
    total = float(probs.sum())
    if total > 0.0:
        probs /= total
    return probs.astype(np.float32, copy=False)


def build_masked_soft_probs(
    logits: np.ndarray,
    mask: np.ndarray,
    temperature: float = DEFAULT_TEMPERATURE,
    fallback_action: int | None = None,
) -> np.ndarray:
    """严格在合法掩码子空间内计算数值稳定的 softmax(logits / T)（float32，零 NaN）。"""
    m = np.asarray(mask, dtype=np.bool_)
    num_actions = int(m.shape[0])
    valid_idx = np.flatnonzero(m)
    if valid_idx.size == 0:
        raise ValueError("build_masked_soft_probs 收到全 False 掩码。")

    fb_act = _pick_safe_valid_action(m) if fallback_action is None else int(fallback_action)
    if valid_idx.size == 1:
        return build_masked_one_hot(int(valid_idx[0]), m, label_smoothing=0.0)

    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.shape[0] != num_actions:
        return build_masked_one_hot(fb_act, m, label_smoothing=0.0)

    vals = arr[valid_idx].copy()
    finite_flags = np.isfinite(vals)
    if not bool(finite_flags.any()):
        return build_masked_one_hot(fb_act, m, label_smoothing=0.0)
    if not bool(finite_flags.all()):
        min_fin = float(np.min(vals[finite_flags]))
        vals[np.logical_not(finite_flags)] = min_fin - 1e4

    temp = max(1e-4, float(temperature))
    scaled = vals / temp
    scaled -= float(np.max(scaled))
    exps = np.exp(np.clip(scaled, -80.0, 0.0))
    denom = float(exps.sum())
    if (not math.isfinite(denom)) or denom <= 1e-12:
        return build_masked_one_hot(fb_act, m, label_smoothing=0.0)

    out = np.zeros(num_actions, dtype=np.float32)
    out[valid_idx] = (exps / denom).astype(np.float32)
    out_sum = float(out.sum())
    if (not math.isfinite(out_sum)) or out_sum <= 1e-6:
        return build_masked_one_hot(fb_act, m, label_smoothing=0.0)
    out /= out_sum
    return out


def compute_step_supervision(
    action: int,
    mask: np.ndarray,
    meta: dict[str, Any] | None,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    pre_pivot_label_smoothing: float = 0.0,
    specialist_kl_weight: float = DEFAULT_SPECIALIST_KL_WEIGHT,
    specialist_ce_weight: float = DEFAULT_SPECIALIST_CE_WEIGHT,
) -> tuple[np.ndarray, float, float, float, str]:
    """
    根据 HybridPivotPolicy 返回的 meta 构造单步蒸馏监督目标与损失权重。

    返回：(teacher_probs_f32, kl_weight, ce_weight, sample_weight, mode_tag)
      - guard_blocked=True：强制改用护栏安全动作硬 CE（kl=0.0, ce=1.0, w=1.4），
        杜绝学生学到老师企图误卖核心卡的 logits；
      - phase=="specialist" 且具备合法 teacher_logits：软硬混合（kl=0.65, ce=0.35, w=1.15）；
      - phase=="specialist" 但无 teacher_logits：退化为硬 CE（kl=0.0, ce=1.0, w=1.15）；
      - phase=="pre_pivot" / "rule_fallback"：纯硬 CE（kl=0.0, ce=1.0），按 action_tag 分档加权。
    """
    info_meta = meta or {}
    phase = str(info_meta.get("phase") or "pre_pivot")
    action_tag = str(info_meta.get("action_tag") or "")
    guard_blocked = bool(info_meta.get("guard_blocked", False))
    teacher_logits = info_meta.get("teacher_logits")

    if guard_blocked:
        probs = build_masked_one_hot(action, mask, label_smoothing=0.0)
        return (
            probs,
            DEFAULT_PRE_PIVOT_KL_WEIGHT,
            DEFAULT_PRE_PIVOT_CE_WEIGHT,
            GUARD_BLOCKED_WEIGHT,
            "guard_override",
        )

    if phase == "specialist":
        if teacher_logits is not None:
            logits_arr = np.asarray(teacher_logits, dtype=np.float32).reshape(-1)
            if logits_arr.shape[0] == mask.shape[0]:
                probs = build_masked_soft_probs(
                    logits_arr,
                    mask,
                    temperature=temperature,
                    fallback_action=action,
                )
                return (
                    probs,
                    float(specialist_kl_weight),
                    float(specialist_ce_weight),
                    SPECIALIST_WEIGHT,
                    "specialist_soft",
                )
        probs = build_masked_one_hot(action, mask, label_smoothing=0.0)
        return (
            probs,
            DEFAULT_PRE_PIVOT_KL_WEIGHT,
            DEFAULT_PRE_PIVOT_CE_WEIGHT,
            SPECIALIST_WEIGHT,
            "specialist_hard_fallback",
        )

    if phase == "rule_fallback":
        sw = float(PRE_PIVOT_TAG_WEIGHTS.get(action_tag, RULE_FALLBACK_WEIGHT))
        probs = build_masked_one_hot(action, mask, label_smoothing=pre_pivot_label_smoothing)
        return (
            probs,
            DEFAULT_PRE_PIVOT_KL_WEIGHT,
            DEFAULT_PRE_PIVOT_CE_WEIGHT,
            sw,
            "rule_fallback",
        )

    sw = float(PRE_PIVOT_TAG_WEIGHTS.get(action_tag, DEFAULT_PRE_PIVOT_WEIGHT))
    probs = build_masked_one_hot(action, mask, label_smoothing=pre_pivot_label_smoothing)
    return (
        probs,
        DEFAULT_PRE_PIVOT_KL_WEIGHT,
        DEFAULT_PRE_PIVOT_CE_WEIGHT,
        sw,
        "pre_pivot_hard",
    )


def _episode_quality_key(ep: dict[str, Any], stack_boss_reward: bool) -> tuple[Any, ...]:
    """生成用于轨迹排序与择优筛选的质量比较键（越大越优）。"""
    cleared = 1 if bool(ep.get("cleared", False)) else 0
    rnd = int(ep.get("round", 1))
    stage2 = 1 if int(ep.get("best_core_stage", 0)) >= 2 else 0
    main_layers = int(ep.get("main_faction_layers", 0))
    ep_ret = float(ep.get("ep_return", 0.0))
    if stack_boss_reward:
        r14 = 1 if bool(ep.get("r14_cleared", False)) else 0
        boss_dmg = round(float(ep.get("r15_boss_dmg_ratio", 0.0)), 4)
        return (cleared, r14, stage2, boss_dmg, main_layers, rnd, ep_ret)
    return (cleared, rnd, stage2, main_layers, ep_ret)


def filter_and_balance_episodes(
    episodes: list[dict[str, Any]],
    core_covenants: list[str] | tuple[str, ...],
    *,
    keep_top_frac: float = 0.80,
    min_round: int = 12,
    max_faction_share: float = 0.25,
    stack_boss_reward: bool = True,
    disable_filter: bool = False,
) -> list[dict[str, Any]]:
    """
    质量过滤 + 阵营分层均衡筛选：
      - --smoke 或 disable_filter=True 时保留全部轨迹，确保必定采满；
      - 优先筛选 round >= min_round 的高质量对局（若全部低于阈值则自动放宽至全局）；
      - 对每个已采到的真实核心阵营保底至少 1 局（防止弱势/稀有阵营归零）；
      - 单阵营保留占比受 max_faction_share 上限约束（防止热门阵营样本爆炸），
        若全局可用阵营过少导致总量不足目标一半时自动放宽上限补足。
    """
    if not episodes:
        return []
    frac = max(0.05, min(1.0, float(keep_top_frac)))
    share_cap = max(0.05, min(1.0, float(max_faction_share)))
    min_r = max(1, int(min_round))

    if disable_filter or (frac >= 0.9999 and min_r <= 1 and share_cap >= 0.9999):
        return list(episodes)

    core_set = set(core_covenants)
    indexed = list(enumerate(episodes))
    q_keys = {idx: _episode_quality_key(ep, stack_boss_reward) for idx, ep in indexed}

    def _bucket_of(ep: dict[str, Any]) -> str:
        lf = str(ep.get("locked_faction") or "")
        if lf in core_set:
            return lf
        bf = str(ep.get("best_core_faction") or "")
        if bf in core_set:
            return bf
        return UNPIVOTED_BUCKET

    eligible_ids = [idx for idx, ep in indexed if int(ep.get("round", 1)) >= min_r]
    if not eligible_ids:
        eligible_ids = [idx for idx, _ in indexed]
    eligible_set = set(eligible_ids)

    target_keep = max(1, int(round(len(episodes) * frac)))
    cap_per_faction = max(1, int(math.ceil(target_keep * share_cap)))

    raw_by_bucket: dict[str, list[int]] = {}
    elig_by_bucket: dict[str, list[int]] = {}
    for idx, ep in indexed:
        b = _bucket_of(ep)
        raw_by_bucket.setdefault(b, []).append(idx)
        if idx in eligible_set:
            elig_by_bucket.setdefault(b, []).append(idx)

    for grp in raw_by_bucket.values():
        grp.sort(key=lambda i: q_keys[i], reverse=True)
    for grp in elig_by_bucket.values():
        grp.sort(key=lambda i: q_keys[i], reverse=True)

    selected_by_bucket: dict[str, list[int]] = {}
    selected_set: set[int] = set()

    # 1) 真实核心阵营：按阵营内 top frac 与单阵营上限收录，已出现阵营至少保底 1 局
    for b, raw_grp in raw_by_bucket.items():
        if b == UNPIVOTED_BUCKET:
            continue
        elig_grp = elig_by_bucket.get(b, [])
        if elig_grp:
            want = max(1, int(round(len(elig_grp) * frac)))
            take = min(len(elig_grp), want, cap_per_faction)
            picked = elig_grp[:take]
        else:
            # 该阵营全部未达 min_round 时仍抢救最优 1 局，避免阵营样本归零
            picked = raw_grp[:1]
        selected_by_bucket[b] = list(picked)
        selected_set.update(picked)

    # 2) 未转型对局：减半比例收录高质量局，防止冲淡锚点转型信号
    unpiv_elig = elig_by_bucket.get(UNPIVOTED_BUCKET, [])
    if unpiv_elig:
        want_u = int(round(len(unpiv_elig) * frac * 0.5))
        take_u = min(len(unpiv_elig), max(0, want_u), cap_per_faction)
        if not selected_set and take_u == 0:
            take_u = min(len(unpiv_elig), max(1, int(round(len(unpiv_elig) * frac))))
        if take_u > 0:
            picked_u = unpiv_elig[:take_u]
            selected_by_bucket[UNPIVOTED_BUCKET] = list(picked_u)
            selected_set.update(picked_u)

    # 3) 若某阵营被 cap 截断导致总量不足 target_keep，优先从其他未触顶阵营按质量补足
    if len(selected_set) < min(target_keep, len(eligible_ids)):
        rem_elig = [i for i in eligible_ids if i not in selected_set]
        rem_elig.sort(key=lambda i: q_keys[i], reverse=True)
        for i in rem_elig:
            if len(selected_set) >= target_keep:
                break
            b = _bucket_of(episodes[i])
            cur_len = len(selected_by_bucket.get(b, []))
            if b == UNPIVOTED_BUCKET:
                continue
            if cur_len < cap_per_faction:
                selected_by_bucket.setdefault(b, []).append(i)
                selected_set.add(i)

        # 若因可用阵营数极少仍不足目标一半，放宽上限以免丢失过多有效样本
        min_reasonable = min(len(eligible_ids), max(1, target_keep // 2))
        if len(selected_set) < min_reasonable:
            for i in rem_elig:
                if len(selected_set) >= target_keep:
                    break
                if i in selected_set:
                    continue
                b = _bucket_of(episodes[i])
                selected_by_bucket.setdefault(b, []).append(i)
                selected_set.add(i)

    # 4) 若因各阵营保底导致总量略超 target_keep，先裁未转型局，再从 count > 1 桶裁最低质量局
    while len(selected_set) > target_keep:
        u_list = selected_by_bucket.get(UNPIVOTED_BUCKET)
        if u_list:
            drop_id = min(u_list, key=lambda i: q_keys[i])
            u_list.remove(drop_id)
            selected_set.remove(drop_id)
            continue
        candidates = [
            (q_keys[min(ids, key=lambda i: q_keys[i])], -len(ids), b, min(ids, key=lambda i: q_keys[i]))
            for b, ids in selected_by_bucket.items()
            if b != UNPIVOTED_BUCKET and len(ids) > 1
        ]
        if not candidates:
            break
        candidates.sort(key=lambda t: (t[0], t[1]))
        _, _, drop_b, drop_id = candidates[0]
        selected_by_bucket[drop_b].remove(drop_id)
        selected_set.remove(drop_id)

    ordered_ids = sorted(selected_set)
    return [episodes[i] for i in ordered_ids]


# ── 专精老师权重解析与 GPU 一次性加载 ───────────────────────────────────────
def resolve_teacher_checkpoints(
    teacher_source: str,
    *,
    root_dir: Path = ROOT_DIR,
    strict: bool = True,
) -> tuple[dict[str, Path], dict[str, str], list[str]]:
    """
    解析 10 位专精老师 .pt 路径：
      - "w19"       : 严格使用 pivot_policy.FACTION_TO_WAVE19_PT
      - "w18"       : 严格使用 pivot_policy.FACTION_TO_WAVE18_PT
      - "auto"      : 优先 w19，单阵营缺失时自动回退至 w18
      - "<json>"    : 自定义 JSON 映射（{faction_cn: ckpt_path} 或 {"teachers": {...}}）
    返回：(resolved_paths, source_tags, missing_factions)
    """
    src = str(teacher_source or "auto").strip()
    low = src.lower()

    resolved: dict[str, Path] = {}
    tags: dict[str, str] = {}
    missing: list[str] = []
    missing_detail: list[str] = []

    if low in ("w22", "w21", "w19", "w18", "auto"):
        w18_map, w19_map, w21_map, w22_map, _, _ = _import_pivot_policy()
        if low in ("w22", "w21", "w19", "w18"):
            src_map = {"w22": w22_map, "w21": w21_map, "w19": w19_map, "w18": w18_map}[low]
            for fac, rel in src_map.items():
                p = _resolve_path(rel, root_dir)
                if p.is_file():
                    resolved[fac] = p
                    tags[fac] = low
                else:
                    missing.append(fac)
                    missing_detail.append(f"{fac}: {p}")
        else:
            all_factions = list(dict.fromkeys(list(w19_map.keys()) + list(w18_map.keys())))
            for fac in all_factions:
                p19 = _resolve_path(w19_map[fac], root_dir) if fac in w19_map else None
                p18 = _resolve_path(w18_map[fac], root_dir) if fac in w18_map else None
                if p19 is not None and p19.is_file():
                    resolved[fac] = p19
                    tags[fac] = "w19"
                elif p18 is not None and p18.is_file():
                    resolved[fac] = p18
                    tags[fac] = "w18"
                else:
                    missing.append(fac)
                    missing_detail.append(f"{fac}: w19={p19} / w18={p18}")
    else:
        raw_p = Path(src)
        json_path = raw_p.resolve() if raw_p.is_file() else _resolve_path(src, root_dir)
        if not json_path.is_file():
            raise FileNotFoundError(f"指定的教师映射 JSON 不存在：{src}（已查 {json_path}）")
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("teachers"), dict):
            mapping = loaded["teachers"]
        elif isinstance(loaded, dict):
            mapping = loaded
        else:
            raise ValueError(f"教师映射 JSON 格式错误（需为对象字典）：{json_path}")
        if not mapping:
            raise ValueError(f"教师映射 JSON 为空：{json_path}")
        for fac, rel in mapping.items():
            cand_root = _resolve_path(str(rel), root_dir)
            cand_rel = _resolve_path(str(rel), json_path.parent)
            if cand_root.is_file():
                resolved[str(fac)] = cand_root
                tags[str(fac)] = "json"
            elif cand_rel.is_file():
                resolved[str(fac)] = cand_rel
                tags[str(fac)] = "json"
            else:
                missing.append(str(fac))
                missing_detail.append(f"{fac}: {cand_root}")

    if strict and missing:
        raise FileNotFoundError(
            f"缺少 {len(missing)} 位专精老师权重（teacher_source={teacher_source}）："
            + " | ".join(missing_detail)
        )
    if not resolved and strict:
        raise RuntimeError(f"未能解析出任何可用专精老师权重（teacher_source={teacher_source}）。")
    return resolved, tags, missing


def load_specialist_teachers(
    teacher_paths: dict[str, Path],
    device: Any,
) -> dict[str, StrongholdActorCritic]:
    """一次性将全部 V7 专精老师加载至目标设备（eval + requires_grad=False）。"""
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法加载 V7 专精老师权重。")
    models: dict[str, StrongholdActorCritic] = {}
    for fac, ckpt_p in teacher_paths.items():
        models[fac] = _load_v7_model(ckpt_p, device)
    return models


def make_specialist_fn(
    teachers: dict[str, StrongholdActorCritic],
    device: Any,
    *,
    sample_prob: float = 0.12,
    sample_temp: float = 0.7,
    rng: np.random.Generator | None = None,
) -> Any:
    """
    构造符合 HybridPivotPolicy 契约的 specialist_fn：
      (faction, env, obs, mask) -> (action, masked_logits_f32 | None)
    仅对专精老师阶段执行轻度低温探索采样以增强状态覆盖；返回原始 masked logits 供软 KL 蒸馏。
    """
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法构造专精老师推理回调。")
    local_rng = rng if rng is not None else np.random.default_rng(12345)
    s_prob = max(0.0, min(1.0, float(sample_prob)))
    s_temp = max(1e-4, float(sample_temp))
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=device)

    def _specialist_fn(
        faction: str,
        _env: StrongholdRLEnv,
        obs: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, np.ndarray | None]:
        mask_bool = np.asarray(mask, dtype=np.bool_)
        model = teachers.get(faction)
        if model is None:
            return _pick_safe_valid_action(mask_bool), None

        obs_arr = np.asarray(obs, dtype=np.float32)
        with torch.inference_mode():
            obs_t = torch.from_numpy(obs_arr).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask_bool).unsqueeze(0).to(device)
            logits_t, _ = model(obs_t, mask_t)
            m_row = mask_t.squeeze(0)
            masked_logits = torch.where(m_row, logits_t.squeeze(0).float(), neg_large)
            greedy_act = int(torch.argmax(masked_logits).item())
            act = greedy_act

            if s_prob > 0.0 and int(mask_bool.sum()) > 1 and float(local_rng.random()) < s_prob:
                samp_probs = torch.softmax(masked_logits / s_temp, dim=-1)
                samp_probs = torch.where(m_row, samp_probs, torch.zeros_like(samp_probs))
                p_sum = float(samp_probs.sum().item())
                if math.isfinite(p_sum) and p_sum > 1e-6:
                    cand = int(torch.multinomial(samp_probs / p_sum, num_samples=1).item())
                    if 0 <= cand < mask_bool.shape[0] and bool(mask_bool[cand]):
                        act = cand

            if not (0 <= act < mask_bool.shape[0] and bool(mask_bool[act])):
                act = _pick_safe_valid_action(mask_bool)
            logits_np = masked_logits.detach().cpu().numpy().astype(np.float32)
        return act, logits_np

    return _specialist_fn


# ── 数据集保存 / 复用 ────────────────────────────────────────────────────────
def save_dataset_npz(
    dataset: dict[str, np.ndarray],
    path: Path,
    collect_stats: dict[str, Any] | None = None,
) -> Path:
    """原子写入压缩 dataset.npz，并同步保存伴随的 dataset_meta.json 统计摘要。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = path.with_name(path.stem + ".tmp.npz")
    payload = {k: dataset[k] for k in DATASET_KEYS}
    np.savez_compressed(tmp_npz, **payload)
    os.replace(tmp_npz, path)
    if collect_stats is not None:
        meta_path = path.with_suffix(".meta.json")
        _write_json_atomic(meta_path, collect_stats)
    return path


def load_dataset_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """读取缓存 dataset.npz（兼容旧版 act 键名）及可选 .meta.json。"""
    if not path.is_file():
        raise FileNotFoundError(f"指定的蒸馏数据集缓存不存在：{path}")
    with np.load(path) as loaded:
        files = set(loaded.files)
        ds: dict[str, np.ndarray] = {}
        for k in DATASET_KEYS:
            if k in files:
                ds[k] = np.array(loaded[k])
            elif k == "action" and "act" in files:
                ds["action"] = np.array(loaded["act"])
            else:
                raise KeyError(f"缓存数据集缺少必需字段 '{k}'（已有字段：{sorted(files)}）")

    ds["obs"] = ds["obs"].astype(np.float32, copy=False)
    ds["mask"] = ds["mask"].astype(np.bool_, copy=False)
    ds["action"] = ds["action"].astype(np.int64, copy=False)
    ds["teacher_probs"] = ds["teacher_probs"].astype(np.float32, copy=False)
    ds["kl_weight"] = ds["kl_weight"].astype(np.float32, copy=False)
    ds["ce_weight"] = ds["ce_weight"].astype(np.float32, copy=False)
    ds["sample_weight"] = ds["sample_weight"].astype(np.float32, copy=False)
    ds["mc_return"] = ds["mc_return"].astype(np.float32, copy=False)

    n = int(ds["action"].shape[0])
    if n <= 0:
        raise ValueError(f"缓存数据集为空：{path}")
    if ds["obs"].ndim != 2 or ds["obs"].shape[0] != n or ds["obs"].shape[1] not in (V7_OBS_DIM, V8_OBS_DIM) or ds["mask"].shape != (n, V7_NUM_ACTIONS):
        raise ValueError(
            f"缓存数据集维度非 V7/V8 (1227|2119 / 56)：obs={ds['obs'].shape}, mask={ds['mask'].shape}"
        )
    if ds["teacher_probs"].shape != (n, V7_NUM_ACTIONS):
        raise ValueError(f"teacher_probs 维度异常：{ds['teacher_probs'].shape}")

    meta_path = path.with_suffix(".meta.json")
    meta: dict[str, Any] | None = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None
    generalist_observations(ds["obs"], copy=False)
    return ds, meta


# ── 核心：全随机 5 Ban 混合教师轨迹采集 ──────────────────────────────────────
def _aggregate_collection_stats(
    raw_episodes: list[dict[str, Any]],
    kept_episodes: list[dict[str, Any]],
    core_covenants: list[str],
    ban_counter: Counter[str],
    *,
    teacher_source: str,
    source_tags: dict[str, str],
    teacher_paths: dict[str, Path],
    missing_teachers: list[str],
    elapsed_sec: float,
    dataset: dict[str, np.ndarray],
) -> dict[str, Any]:
    raw_n = max(1, len(raw_episodes))
    kept_n = max(1, len(kept_episodes))
    kept_steps_total = max(1, int(dataset["action"].shape[0]))

    raw_phase_cnt: Counter[str] = Counter()
    kept_phase_cnt: Counter[str] = Counter()
    kept_mode_cnt: Counter[str] = Counter()
    raw_tag_cnt: Counter[str] = Counter()
    kept_tag_cnt: Counter[str] = Counter()
    raw_guard_reasons: Counter[str] = Counter()
    kept_guard_reasons: Counter[str] = Counter()
    raw_trigger_cards: Counter[str] = Counter()
    kept_trigger_cards: Counter[str] = Counter()
    raw_pivot_reasons: Counter[str] = Counter()
    kept_pivot_reasons: Counter[str] = Counter()
    kept_pivot_round_hist: Counter[str] = Counter()

    raw_fac_eps: dict[str, list[dict[str, Any]]] = {c: [] for c in core_covenants}
    raw_fac_eps[UNPIVOTED_BUCKET] = []
    kept_fac_eps: dict[str, list[dict[str, Any]]] = {c: [] for c in core_covenants}
    kept_fac_eps[UNPIVOTED_BUCKET] = []

    core_set = set(core_covenants)

    def _fac_key(ep: dict[str, Any]) -> str:
        lf = str(ep.get("locked_faction") or "")
        return lf if lf in core_set else UNPIVOTED_BUCKET

    for ep in raw_episodes:
        raw_phase_cnt.update(ep["phase_counts"])
        raw_tag_cnt.update(ep["tag_counts"])
        raw_guard_reasons.update(ep["guard_reasons"])
        if ep["locked_faction"]:
            raw_trigger_cards[str(ep["pivot_trigger_card"] or "未知")] += 1
            raw_pivot_reasons[str(ep["pivot_reason"] or "未知")] += 1
        raw_fac_eps[_fac_key(ep)].append(ep)

    for ep in kept_episodes:
        kept_phase_cnt.update(ep["phase_counts"])
        kept_mode_cnt.update(ep["mode_counts"])
        kept_tag_cnt.update(ep["tag_counts"])
        kept_guard_reasons.update(ep["guard_reasons"])
        if ep["locked_faction"]:
            kept_trigger_cards[str(ep["pivot_trigger_card"] or "未知")] += 1
            kept_pivot_reasons[str(ep["pivot_reason"] or "未知")] += 1
            pr = ep["pivot_round"]
            if pr is not None:
                kept_pivot_round_hist[f"R{int(pr)}"] += 1
        kept_fac_eps[_fac_key(ep)].append(ep)

    faction_dist: dict[str, dict[str, Any]] = {}
    zero_sample_factions: list[str] = []
    for key in list(core_covenants) + [UNPIVOTED_BUCKET]:
        r_list = raw_fac_eps[key]
        k_list = kept_fac_eps[key]
        k_steps = sum(int(e["action"].shape[0]) for e in k_list)
        k_pivot_rounds = [int(e["pivot_round"]) for e in k_list if e["pivot_round"] is not None]
        banned_cnt = int(ban_counter.get(key, 0)) if key in core_set else 0
        if key in core_set and len(k_list) == 0:
            zero_sample_factions.append(key)
        faction_dist[key] = {
            "banned_episodes": banned_cnt,
            "unbanned_episodes": (len(raw_episodes) - banned_cnt) if key in core_set else len(raw_episodes),
            "raw_episodes": len(r_list),
            "kept_episodes": len(k_list),
            "kept_episode_share": round(len(k_list) / kept_n, 4),
            "kept_steps": k_steps,
            "kept_step_share": round(k_steps / kept_steps_total, 4),
            "raw_clear_rate": round(sum(1 for e in r_list if e["cleared"]) / max(1, len(r_list)), 4),
            "kept_clear_rate": round(sum(1 for e in k_list if e["cleared"]) / max(1, len(k_list)), 4),
            "kept_avg_pivot_round": round(float(np.mean(k_pivot_rounds)), 2) if k_pivot_rounds else None,
            "kept_avg_main_layers": round(
                float(np.mean([e["main_faction_layers"] for e in k_list])), 1
            )
            if k_list
            else 0.0,
        }

    raw_piv_rounds = [int(e["pivot_round"]) for e in raw_episodes if e["pivot_round"] is not None]
    kept_piv_rounds = [int(e["pivot_round"]) for e in kept_episodes if e["pivot_round"] is not None]

    up_triple_raw = {t: int(raw_tag_cnt.get(t, 0)) for t in UPGRADE_TRIPLE_TAGS}
    up_triple_kept = {t: int(kept_tag_cnt.get(t, 0)) for t in UPGRADE_TRIPLE_TAGS}
    up_triple_raw["total"] = sum(up_triple_raw.values())
    up_triple_kept["total"] = sum(up_triple_kept.values())

    return {
        "teacher_source_arg": teacher_source,
        "teacher_sources": dict(source_tags),
        "teacher_paths": {k: str(v) for k, v in teacher_paths.items()},
        "missing_teachers": list(missing_teachers),
        "raw_episodes": len(raw_episodes),
        "kept_episodes": len(kept_episodes),
        "keep_ratio": round(len(kept_episodes) / raw_n, 4),
        "raw_total_steps": sum(int(e["action"].shape[0]) for e in raw_episodes),
        "kept_total_steps": int(dataset["action"].shape[0]),
        "raw_clear_rate": round(sum(1 for e in raw_episodes if e["cleared"]) / raw_n, 4),
        "kept_clear_rate": round(sum(1 for e in kept_episodes if e["cleared"]) / kept_n, 4),
        "raw_r14_clear_rate": round(sum(1 for e in raw_episodes if e["r14_cleared"]) / raw_n, 4),
        "kept_r14_clear_rate": round(sum(1 for e in kept_episodes if e["r14_cleared"]) / kept_n, 4),
        "kept_r15_boss_dmg_ratio": round(
            float(np.mean([e["r15_boss_dmg_ratio"] for e in kept_episodes])), 4
        ),
        "kept_pure_6core_rate": round(
            sum(1 for e in kept_episodes if int(e["best_core_stage"]) >= 2) / kept_n, 4
        ),
        "kept_avg_round": round(float(np.mean([e["round"] for e in kept_episodes])), 2),
        "kept_avg_level": round(float(np.mean([e["level"] for e in kept_episodes])), 2),
        "kept_avg_main_faction_layers": round(
            float(np.mean([e["main_faction_layers"] for e in kept_episodes])), 1
        ),
        "kept_avg_core_layers": round(
            float(np.mean([e["core_layers"] for e in kept_episodes])), 1
        ),
        "kept_avg_money_left": round(
            float(np.mean([e["money_left"] for e in kept_episodes])), 2
        ),
        "kept_avg_gold_wasted": round(
            float(np.mean([e["gold_wasted"] for e in kept_episodes])), 2
        ),
        "kept_would_die_rate": round(
            sum(1 for e in kept_episodes if e["would_have_died"]) / kept_n, 4
        ),
        "raw_pivot_rate": round(sum(1 for e in raw_episodes if e["locked_faction"]) / raw_n, 4),
        "kept_pivot_rate": round(sum(1 for e in kept_episodes if e["locked_faction"]) / kept_n, 4),
        "raw_avg_pivot_round": round(float(np.mean(raw_piv_rounds)), 2) if raw_piv_rounds else None,
        "kept_avg_pivot_round": round(float(np.mean(kept_piv_rounds)), 2) if kept_piv_rounds else None,
        "kept_pivot_round_hist": dict(
            sorted(kept_pivot_round_hist.items(), key=lambda kv: int(kv[0][1:]))
        ),
        "phase_step_counts_raw": dict(raw_phase_cnt),
        "phase_step_counts_kept": dict(kept_phase_cnt),
        "mode_step_counts_kept": dict(kept_mode_cnt),
        "action_tag_counts_raw": dict(raw_tag_cnt.most_common()),
        "action_tag_counts_kept": dict(kept_tag_cnt.most_common()),
        "upgrade_before_triple_samples": {
            "raw": up_triple_raw,
            "kept": up_triple_kept,
        },
        "guard_blocked_samples": {
            "raw": int(sum(int(e["guard_blocked_steps"]) for e in raw_episodes)),
            "kept": int(sum(int(e["guard_blocked_steps"]) for e in kept_episodes)),
            "reasons_raw": dict(raw_guard_reasons.most_common()),
            "reasons_kept": dict(kept_guard_reasons.most_common()),
        },
        "anchor_distribution": {
            "pivot_trigger_cards_raw": dict(raw_trigger_cards.most_common()),
            "pivot_trigger_cards_kept": dict(kept_trigger_cards.most_common()),
            "pivot_reasons_raw": dict(raw_pivot_reasons.most_common()),
            "pivot_reasons_kept": dict(kept_pivot_reasons.most_common()),
            "anchor_action_tags_kept": {t: int(kept_tag_cnt.get(t, 0)) for t in ANCHOR_TAGS},
        },
        "faction_distribution": faction_dist,
        "zero_sample_factions": zero_sample_factions,
        "avg_sample_weight": round(float(np.mean(dataset["sample_weight"])), 4),
        "avg_kl_weight": round(float(np.mean(dataset["kl_weight"])), 4),
        "avg_ce_weight": round(float(np.mean(dataset["ce_weight"])), 4),
        "elapsed_sec": round(elapsed_sec, 1),
    }


def collect_pivot_hybrid_trajectories(
    data_dir: Path,
    device: Any,
    *,
    teacher_source: str = "auto",
    episodes: int = 1200,
    stack_boss_reward: bool = True,
    smooth_boss_reward: bool = False,
    enable_v8_obs: bool | None = None,
    stage2_focus_weight: float = 0.55,
    pool: str = "coop",
    transition_guard_rounds: int = 2,
    sync_env_focus: bool = True,
    keep_top_frac: float = 0.80,
    min_round: int = 12,
    max_faction_share: float = 0.25,
    clear_weight_mult: float = 1.0,
    temperature: float = DEFAULT_TEMPERATURE,
    pre_pivot_label_smoothing: float = 0.0,
    specialist_kl_weight: float = DEFAULT_SPECIALIST_KL_WEIGHT,
    specialist_ce_weight: float = DEFAULT_SPECIALIST_CE_WEIGHT,
    sample_prob: float = 0.12,
    sample_temp: float = 0.7,
    gamma: float = DEFAULT_GAMMA,
    round_gamma: float | None = None,
    seed_base: int = 30000,
    smoke: bool = False,
    allow_missing_teachers: bool = False,
    root_dir: Path = ROOT_DIR,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    在全随机 5 Ban、统一 15 纯被动策略、V7 逐格选位环境下采集混合转型教师轨迹。

    关键约束：
      - 初始 focus_faction=None，每局 env.reset() 前必须显式还原 env.focus_faction = None；
      - 转型前由 PivotRuleTeacher 保持确定性铁律；
      - 转型后交棒已常驻 GPU 的 10 位 V7 专精老师，支持轻度低温探索采样；
      - 过渡护栏拦截（guard_blocked=True）强制切换为安全动作硬 CE（w=1.4）。
    """
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法采集专精混合教师轨迹。")

    _, _, _, _, HybridPivotPolicy, _ = _import_pivot_policy()
    teacher_paths, source_tags, missing_factions = resolve_teacher_checkpoints(
        teacher_source,
        root_dir=root_dir,
        strict=(not allow_missing_teachers),
    )
    if missing_factions:
        _log(f"⚠️ 警告：以下阵营缺少专精权重，交棒时将触发安全兜底：{missing_factions}")

    t_load = time.perf_counter()
    torch.manual_seed(int(seed_base))
    teachers = load_specialist_teachers(teacher_paths, device)
    teacher_dims = {int(getattr(m, "obs_dim", V7_OBS_DIM)) for m in teachers.values()}
    if len(teacher_dims) > 1:
        raise ValueError(f"专精老师观测维度不一致（禁止混用 V7/V8）：{teacher_dims}")
    use_v8 = (V8_OBS_DIM in teacher_dims) if enable_v8_obs is None else bool(enable_v8_obs)
    if teacher_dims and (V8_OBS_DIM if use_v8 else V7_OBS_DIM) not in teacher_dims:
        raise ValueError(f"环境维度 ({V8_OBS_DIM if use_v8 else V7_OBS_DIM}) 与老师维度 ({teacher_dims}) 不匹配！")
    src_summary = Counter(source_tags.values())
    _log(
        f"🎓 已一次性加载 {len(teachers)} 位 {'V8' if use_v8 else 'V7'} 专精老师至 {device} "
        f"(obs={V8_OBS_DIM if use_v8 else V7_OBS_DIM} | 来源分布={dict(src_summary)} | 耗时 {time.perf_counter() - t_load:.1f}s)"
    )

    n_episodes = max(1, int(episodes))
    rng = np.random.default_rng(int(seed_base))
    specialist_fn = make_specialist_fn(
        teachers,
        device,
        sample_prob=sample_prob,
        sample_temp=sample_temp,
        rng=rng,
    )

    env = StrongholdRLEnv(
        data_dir=data_dir,
        seed=int(seed_base),
        focus_faction=None,
        stage2_focus_weight=float(stage2_focus_weight),
        upgrade_elite_gate=True,
        enable_tile_placement=True,
        enable_v8_obs=use_v8,
        force_strategy=None,
        force_strategy_prob=0.0,
        stack_boss_reward=bool(stack_boss_reward),
        smooth_boss_reward=bool(smooth_boss_reward or use_v8),
    )
    core_covenants = list(env.catalog.core_covenants)
    policy = HybridPivotPolicy(
        specialist_fn,
        pool=str(pool),
        transition_guard_rounds=int(transition_guard_rounds),
        sync_env_focus=bool(sync_env_focus),
    )

    raw_episodes: list[dict[str, Any]] = []
    ban_counter: Counter[str] = Counter()
    log_every = max(1, min(100, n_episodes // 10 if n_episodes >= 10 else 1))
    t0 = time.perf_counter()

    try:
        for ep_idx in range(n_episodes):
            # 关键：HybridPivotPolicy(sync_env_focus=True) 会在交棒后改写 env.focus_faction，
            # 每局 reset 前必须还原为 None，确保开局为真正均匀随机 5 Ban 通才局面！
            env.focus_faction = None
            obs, info = env.reset(seed=int(seed_base) + 1000 + ep_idx)
            if env.focus_faction is not None:
                raise RuntimeError(f"第 {ep_idx} 局 reset 后 env.focus_faction 未归零：{env.focus_faction}")
            policy.reset()
            for banned_c in env.banned_core:
                ban_counter[str(banned_c)] += 1

            ep_obs: list[np.ndarray] = []
            ep_mask: list[np.ndarray] = []
            ep_act: list[int] = []
            ep_probs: list[np.ndarray] = []
            ep_kl_w: list[float] = []
            ep_ce_w: list[float] = []
            ep_sw: list[float] = []
            ep_rew: list[float] = []
            ep_boundaries: list[bool] = []

            phase_counts: Counter[str] = Counter()
            mode_counts: Counter[str] = Counter()
            tag_counts: Counter[str] = Counter()
            guard_reasons: Counter[str] = Counter()
            guard_blocked_steps = 0

            locked_faction = ""
            pivot_round: int | None = None
            pivot_trigger_card = ""
            pivot_reason = ""

            done = False
            while not done:
                obs_f32 = np.asarray(obs, dtype=np.float32)
                mask_bool = np.asarray(info["action_mask"], dtype=np.bool_)
                act, meta = policy.select_action(env, obs_f32, mask_bool)
                meta_d = dict(meta) if isinstance(meta, dict) else {}

                act_int = int(act)
                if not (0 <= act_int < V7_NUM_ACTIONS and bool(mask_bool[act_int])):
                    act_int = _pick_safe_valid_action(mask_bool)
                    meta_d["guard_blocked"] = True
                    meta_d["guard_reason"] = str(meta_d.get("guard_reason") or "invalid_mask_fallback")

                probs_f32, kl_w, ce_w, sw, mode_tag = compute_step_supervision(
                    act_int,
                    mask_bool,
                    meta_d,
                    temperature=temperature,
                    pre_pivot_label_smoothing=pre_pivot_label_smoothing,
                    specialist_kl_weight=specialist_kl_weight,
                    specialist_ce_weight=specialist_ce_weight,
                )

                phase_str = str(meta_d.get("phase") or "pre_pivot")
                tag_str = str(meta_d.get("action_tag") or "")
                phase_counts[phase_str] += 1
                mode_counts[mode_tag] += 1
                if tag_str:
                    tag_counts[tag_str] += 1
                if bool(meta_d.get("guard_blocked", False)):
                    guard_blocked_steps += 1
                    guard_reasons[str(meta_d.get("guard_reason") or "unspecified")] += 1

                cur_locked = str(meta_d.get("locked_faction") or "")
                if (bool(meta_d.get("just_pivoted", False)) or (cur_locked and not locked_faction)) and cur_locked:
                    locked_faction = cur_locked
                    pr_val = meta_d.get("pivot_round")
                    pivot_round = int(pr_val) if pr_val is not None else int(env.round_num)
                    pivot_trigger_card = str(meta_d.get("pivot_trigger_card") or "")
                    pivot_reason = str(meta_d.get("pivot_reason") or "")

                ep_obs.append(generalist_observations(obs_f32))
                ep_mask.append(mask_bool.copy())
                ep_act.append(act_int)
                ep_probs.append(probs_f32)
                ep_kl_w.append(float(kl_w))
                ep_ce_w.append(float(ce_w))
                ep_sw.append(float(sw))

                obs, rew, done, _trunc, info = env.step(act_int)
                ep_rew.append(float(rew))
                ep_boundaries.append(bool(info["round_ended"]))

            main_layers = max((int(env.layers.get(c, 0)) for c in core_covenants), default=0)
            cleared = bool(info.get("cleared", False))
            sw_arr = np.asarray(ep_sw, dtype=np.float32)
            if cleared and abs(float(clear_weight_mult) - 1.0) > 1e-6:
                sw_arr = (sw_arr * float(clear_weight_mult)).astype(np.float32)

            raw_episodes.append(
                {
                    "cleared": cleared,
                    "r14_cleared": bool(info.get("r14_boss_cleared", False)),
                    "r15_boss_dmg_ratio": float(info.get("r15_boss_dmg_ratio", 0.0)),
                    "round": int(info.get("round", 1)),
                    "level": int(info.get("level", 1)),
                    "best_core_stage": int(info.get("best_core_stage", 0)),
                    "best_core_faction": str(info.get("best_core_faction") or ""),
                    "core_layers": int(info.get("core_layers", 0)),
                    "main_faction_layers": main_layers,
                    "money_left": float(getattr(env, "money", 0.0)),
                    "gold_wasted": float(info.get("gold_wasted", 0.0)),
                    "would_have_died": bool(info.get("would_have_died", False)),
                    "ep_return": float(sum(ep_rew)),
                    "locked_faction": locked_faction,
                    "pivot_round": pivot_round,
                    "pivot_trigger_card": pivot_trigger_card,
                    "pivot_reason": pivot_reason,
                    "phase_counts": phase_counts,
                    "mode_counts": mode_counts,
                    "tag_counts": tag_counts,
                    "guard_reasons": guard_reasons,
                    "guard_blocked_steps": guard_blocked_steps,
                    "obs": np.stack(ep_obs, axis=0).astype(np.float32),
                    "mask": np.stack(ep_mask, axis=0).astype(np.bool_),
                    "action": np.asarray(ep_act, dtype=np.int64),
                    "teacher_probs": np.stack(ep_probs, axis=0).astype(np.float32),
                    "kl_weight": np.asarray(ep_kl_w, dtype=np.float32),
                    "ce_weight": np.asarray(ep_ce_w, dtype=np.float32),
                    "sample_weight": sw_arr,
                    "mc_return": compute_training_returns(ep_rew, ep_boundaries, round_gamma, step_gamma=gamma),
                }
            )

            done_cnt = ep_idx + 1
            if done_cnt == n_episodes or done_cnt % log_every == 0:
                elapsed = time.perf_counter() - t0
                eta = elapsed / done_cnt * (n_episodes - done_cnt)
                clr_now = sum(1 for e in raw_episodes if e["cleared"]) / done_cnt
                piv_now = sum(1 for e in raw_episodes if e["locked_faction"]) / done_cnt
                seen_f = len({e["locked_faction"] for e in raw_episodes if e["locked_faction"]})
                steps_now = sum(int(e["action"].shape[0]) for e in raw_episodes)
                _log(
                    f"  [采集 {done_cnt:4d}/{n_episodes:4d}] 过Boss/通关={100 * clr_now:5.1f}% | "
                    f"转型率={100 * piv_now:5.1f}% (已见阵营={seen_f}/10) | "
                    f"总步数={steps_now:,} | 用时={elapsed:.1f}s | 预计剩余={eta:.1f}s"
                )
    finally:
        # 采集结束后还原 focus_faction 并释放 10 位老师显存
        env.focus_faction = None
        teachers.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    kept_episodes = filter_and_balance_episodes(
        raw_episodes,
        core_covenants,
        keep_top_frac=keep_top_frac,
        min_round=min_round,
        max_faction_share=max_faction_share,
        stack_boss_reward=stack_boss_reward,
        disable_filter=smoke,
    )
    if not kept_episodes:
        raise RuntimeError("轨迹过滤后结果为空，请检查 --keep-top-frac 与 --min-round 设置。")

    dataset: dict[str, np.ndarray] = {
        k: np.concatenate([ep[k] for ep in kept_episodes], axis=0) for k in DATASET_KEYS
    }
    stats = _aggregate_collection_stats(
        raw_episodes,
        kept_episodes,
        core_covenants,
        ban_counter,
        teacher_source=teacher_source,
        source_tags=source_tags,
        teacher_paths=teacher_paths,
        missing_teachers=missing_factions,
        elapsed_sec=time.perf_counter() - t0,
        dataset=dataset,
    )

    _log(
        f"📦 轨迹筛选完成：{stats['raw_episodes']} -> {stats['kept_episodes']} 局 "
        f"({100 * stats['keep_ratio']:.1f}% | 样本={stats['kept_total_steps']:,}) | "
        f"原始/保留通关={100 * stats['raw_clear_rate']:.1f}% -> {100 * stats['kept_clear_rate']:.1f}% | "
        f"6核={100 * stats['kept_pure_6core_rate']:.1f}% | 主层={stats['kept_avg_main_faction_layers']:.1f} | "
        f"转型率={100 * stats['kept_pivot_rate']:.1f}% (均回={stats['kept_avg_pivot_round']})"
    )
    up_k = stats["upgrade_before_triple_samples"]["kept"]
    gb_k = stats["guard_blocked_samples"]["kept"]
    _log(
        f"   🔑 关键样本：先升后碰合计={up_k['total']:,} "
        f"(升本={up_k['upgrade_before_triple']:,}, 卖卡升={up_k['sell_for_upgrade_triple']:,}, "
        f"锁店升={up_k['freeze_for_upgrade_triple']:,}) | 护栏硬CE替换={gb_k:,} | "
        f"锚点动作={stats['anchor_distribution']['anchor_action_tags_kept']}"
    )
    fac_parts = []
    for c in core_covenants:
        fd = stats["faction_distribution"][c]
        fac_parts.append(
            f"{c}:{fd['kept_episodes']}/{fd['raw_episodes']}({100 * fd['kept_episode_share']:.1f}%,过{100 * fd['kept_clear_rate']:.0f}%)"
        )
    unp_d = stats["faction_distribution"][UNPIVOTED_BUCKET]
    fac_parts.append(f"未转型:{unp_d['kept_episodes']}/{unp_d['raw_episodes']}")
    _log("   🧭 阵营分布：" + " | ".join(fac_parts))
    if stats["zero_sample_factions"] and not smoke:
        _log(f"⚠️ 警告：以下核心阵营保留样本为 0：{stats['zero_sample_factions']}")

    stats["round_gamma"] = round_gamma
    stats["gamma"] = float(gamma)
    return dataset, stats


# ── 软硬混合蒸馏损失与训练循环 ───────────────────────────────────────────────
def compute_pivot_distill_loss(
    student_logits: Any,
    student_values: Any,
    mask: Any,
    teacher_act: Any,
    teacher_probs: Any,
    kl_weight: Any,
    ce_weight: Any,
    sample_weight: Any,
    mc_return: Any,
    *,
    value_coef: float = 0.15,
    custom_v_loss: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """
    计算严格掩码内的软硬混合蒸馏损失（单合法动作行零 NaN 保障）：
      - 所有 log_softmax / KL / CE / SmoothL1 均在 float32 下完成；
      - 使用 masked_fill(torch.logical_not(safe_mask), -1e9) 屏蔽非法槽，杜绝 0 * (-inf)；
      - 策略损失按 sample_weight 加权平均，保持相对权重 2.0/1.8/1.6/1.4/1.3/1.15/1.0 精确且尺度稳定。
    """
    num_actions = student_logits.shape[-1]
    m_bool = mask.bool()
    safe_act = teacher_act.long().clamp(0, num_actions - 1)
    act_oh_bool = F.one_hot(safe_act, num_classes=num_actions).bool()
    has_any = m_bool.any(dim=-1, keepdim=True)
    safe_mask = torch.where(has_any, m_bool, act_oh_bool)
    safe_mask = torch.logical_or(safe_mask, act_oh_bool)
    inv_mask = torch.logical_not(safe_mask)

    s_masked = student_logits.float().masked_fill(inv_mask, -1e9)
    log_p_s = F.log_softmax(s_masked, dim=-1)

    p_t_raw = teacher_probs.float().clamp_min(0.0).masked_fill(inv_mask, 0.0)
    p_t_sum = p_t_raw.sum(dim=-1, keepdim=True)
    fallback_oh = act_oh_bool.float()
    p_t = torch.where(p_t_sum > 1e-6, p_t_raw / p_t_sum.clamp_min(1e-8), fallback_oh)
    log_p_t = torch.log(p_t.clamp_min(1e-8))

    kl_diff = torch.where(safe_mask, log_p_t - log_p_s, torch.zeros_like(log_p_s))
    kl_step = (p_t * kl_diff).sum(dim=-1).clamp_min(0.0)
    ce_step = F.cross_entropy(s_masked, safe_act, reduction="none")

    w_kl = kl_weight.float().clamp_min(0.0)
    w_ce = ce_weight.float().clamp_min(0.0)
    sw = sample_weight.float().clamp_min(0.0)
    step_pi = w_kl * kl_step + w_ce * ce_step
    pi_loss = (sw * step_pi).sum() / sw.sum().clamp_min(1e-8)

    v_loss = custom_v_loss if custom_v_loss is not None else F.smooth_l1_loss(student_values.float(), mc_return.float(), beta=5.0)
    loss = pi_loss + float(value_coef) * v_loss

    with torch.no_grad():
        preds = s_masked.argmax(dim=-1)
        correct = (preds == safe_act).float()
        acc = float(correct.mean().item())
        is_soft = w_kl > 1e-6
        is_hard = torch.logical_not(is_soft)
        is_up_triple = sw >= 1.79
        soft_cnt = int(is_soft.sum().item())
        hard_cnt = int(is_hard.sum().item())
        up_cnt = int(is_up_triple.sum().item())
        soft_hit = float(correct[is_soft].sum().item()) if soft_cnt > 0 else 0.0
        hard_hit = float(correct[is_hard].sum().item()) if hard_cnt > 0 else 0.0
        up_hit = float(correct[is_up_triple].sum().item()) if up_cnt > 0 else 0.0

    return loss, {
        "loss": float(loss.item()),
        "pi_loss": float(pi_loss.item()),
        "kl": float(kl_step.mean().item()),
        "ce": float(ce_step.mean().item()),
        "v_loss": float(v_loss.item()),
        "acc": acc,
        "soft_cnt": float(soft_cnt),
        "soft_hit": soft_hit,
        "hard_cnt": float(hard_cnt),
        "hard_hit": hard_hit,
        "up_cnt": float(up_cnt),
        "up_hit": up_hit,
    }


def train_pivot_student(
    dataset: dict[str, np.ndarray],
    *,
    device: Any,
    hidden_dim: int = 512,
    num_blocks: int = 4,
    use_hl_gauss_value: bool = False,
    use_aux_heads: bool = False,
    init_from: str | Path | None = None,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 3.0e-4,
    weight_decay: float = 1.0e-4,
    value_coef: float = 0.15,
    grad_clip: float = 1.0,
    use_amp: bool = True,
    seed: int = 42,
) -> tuple[StrongholdActorCritic, list[dict[str, Any]], dict[str, Any]]:
    """使用混合转型教师数据集训练单一 V7 (1227/56) 或 V8 (2119/56) 全能通才学生模型。"""
    if torch is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法执行蒸馏训练。")

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    obs_dim_ds = int(dataset["obs"].shape[1])
    student = StrongholdActorCritic(
        obs_dim=obs_dim_ds,
        num_actions=V7_NUM_ACTIONS,
        hidden_dim=int(hidden_dim),
        num_blocks=int(num_blocks),
        use_hl_gauss_value=bool(use_hl_gauss_value),
        use_aux_heads=bool(use_aux_heads),
    ).to(device)

    init_info: dict[str, Any] = {"used": False, "path": None, "copied": 0, "partial_or_new": 0}
    if init_from:
        init_path = Path(init_from)
        if not init_path.is_file():
            init_path = _resolve_path(init_from, ROOT_DIR)
        if not init_path.is_file():
            raise FileNotFoundError(f"热启动权重 --init-from 不存在：{init_from}")
        ckpt = torch.load(init_path, map_location=device, weights_only=False)
        sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        copied, partial_or_new = student.load_pretrained_compatible(sd)
        if copied == 0:
            raise RuntimeError(
                f"热启动权重 {init_path} 与当前学生架构 (hidden_dim={hidden_dim}, num_blocks={num_blocks}) "
                f"未命中任何同维层（copied=0），请核对维度参数。"
            )
        init_info = {
            "used": True,
            "path": str(init_path),
            "src_obs_dim": int(ckpt.get("obs_dim", 0)) if isinstance(ckpt, dict) else 0,
            "src_num_actions": int(ckpt.get("num_actions", 0)) if isinstance(ckpt, dict) else 0,
            "src_hidden_dim": int(ckpt.get("hidden_dim", 0)) if isinstance(ckpt, dict) else 0,
            "src_num_blocks": int(ckpt.get("num_blocks", 0)) if isinstance(ckpt, dict) else 0,
            "copied": int(copied),
            "partial_or_new": int(partial_or_new),
        }
        _log(
            f"🔥 已热启动学生权重：{init_path} "
            f"(无损继承={copied} 层, 局部/新增={partial_or_new} 层)"
        )

    n_samples = int(dataset["action"].shape[0])
    est_bytes = n_samples * (obs_dim_ds * 4 + V7_NUM_ACTIONS * 5 + 8 + 16)
    use_gpu_resident = False
    if device.type == "cuda" and n_samples <= 900_000:
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        use_gpu_resident = total_vram >= est_bytes * 3
    store_dev = device if use_gpu_resident else torch.device("cpu")
    pin_mem = (device.type == "cuda") and (not use_gpu_resident)

    def _to_store(arr: np.ndarray) -> Any:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if use_gpu_resident:
            return t.to(store_dev)
        return t.pin_memory() if pin_mem else t

    obs_all = _to_store(dataset["obs"])
    mask_all = _to_store(dataset["mask"])
    act_all = _to_store(dataset["action"])
    probs_all = _to_store(dataset["teacher_probs"])
    kl_w_all = _to_store(dataset["kl_weight"])
    ce_w_all = _to_store(dataset["ce_weight"])
    sw_all = _to_store(dataset["sample_weight"])
    ret_all = _to_store(dataset["mc_return"])

    n_epochs = max(1, int(epochs))
    bs = max(1, int(batch_size))
    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=n_epochs,
        eta_min=float(lr) * 0.10,
    )
    use_bf16 = bool(use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    _log(
        f"🧠 学生网络就绪：d_model={hidden_dim}, layers={num_blocks}, "
        f"参数量={student.param_count():,} | 样本={n_samples:,} "
        f"(常驻={'GPU' if use_gpu_resident else 'CPU'}, 约 {est_bytes / 1024 / 1024:.1f} MB) | "
        f"AMP={'bf16' if use_bf16 else 'fp32'} | epochs={n_epochs}, bs={bs}, "
        f"lr={lr:.2e}, value_coef={value_coef:.3f}, grad_clip={grad_clip:.2f}"
    )

    history: list[dict[str, Any]] = []
    student.train()
    for ep in range(1, n_epochs + 1):
        t_ep = time.perf_counter()
        lr_epoch = float(opt.param_groups[0]["lr"])
        perm = torch.randperm(n_samples, device=store_dev)

        sums = {"loss": 0.0, "pi_loss": 0.0, "kl": 0.0, "ce": 0.0, "v_loss": 0.0, "acc": 0.0}
        soft_cnt = 0.0
        soft_hit = 0.0
        hard_cnt = 0.0
        hard_hit = 0.0
        up_cnt = 0.0
        up_hit = 0.0
        batches = 0

        for start in range(0, n_samples, bs):
            idx = perm[start : start + bs]
            b_obs = obs_all[idx].to(device, non_blocking=True)
            b_mask = mask_all[idx].to(device, non_blocking=True)
            b_act = act_all[idx].to(device, non_blocking=True)
            b_probs = probs_all[idx].to(device, non_blocking=True)
            b_kl_w = kl_w_all[idx].to(device, non_blocking=True)
            b_ce_w = ce_w_all[idx].to(device, non_blocking=True)
            b_sw = sw_all[idx].to(device, non_blocking=True)
            b_ret = ret_all[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            v_logits = None
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if getattr(student, "use_hl_gauss_value", False):
                        s_logits, s_val, v_logits, _ = student.forward_train(b_obs, b_mask)
                    else:
                        s_logits, s_val = student(b_obs, b_mask)
            else:
                if getattr(student, "use_hl_gauss_value", False):
                    s_logits, s_val, v_logits, _ = student.forward_train(b_obs, b_mask)
                else:
                    s_logits, s_val = student(b_obs, b_mask)

            hl_v_loss = (
                student.hl_gauss_value_loss(v_logits.float(), b_ret.float())
                if (v_logits is not None and getattr(student, "use_hl_gauss_value", False))
                else None
            )
            loss, m = compute_pivot_distill_loss(
                s_logits,
                s_val,
                b_mask,
                b_act,
                b_probs,
                b_kl_w,
                b_ce_w,
                b_sw,
                b_ret,
                value_coef=value_coef,
                custom_v_loss=hl_v_loss,
            )
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"第 {ep} 轮蒸馏损失出现非有限值：{loss.item()}")

            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(student.parameters(), float(grad_clip))
            opt.step()

            for k in sums:
                sums[k] += m[k]
            soft_cnt += m["soft_cnt"]
            soft_hit += m["soft_hit"]
            hard_cnt += m["hard_cnt"]
            hard_hit += m["hard_hit"]
            up_cnt += m["up_cnt"]
            up_hit += m["up_hit"]
            batches += 1

        sched.step()
        denom = max(1, batches)
        rec: dict[str, Any] = {
            "epoch": ep,
            "loss": round(sums["loss"] / denom, 5),
            "pi_loss": round(sums["pi_loss"] / denom, 5),
            "kl": round(sums["kl"] / denom, 5),
            "ce": round(sums["ce"] / denom, 5),
            "v_loss": round(sums["v_loss"] / denom, 5),
            "top1_acc": round(sums["acc"] / denom, 5),
            "hard_ce_acc": round(hard_hit / hard_cnt, 5) if hard_cnt > 0 else None,
            "specialist_acc": round(soft_hit / soft_cnt, 5) if soft_cnt > 0 else None,
            "upgrade_triple_acc": round(up_hit / up_cnt, 5) if up_cnt > 0 else None,
            "lr": round(lr_epoch, 7),
            "elapsed_sec": round(time.perf_counter() - t_ep, 1),
        }
        history.append(rec)

        hard_s = f"{100 * rec['hard_ce_acc']:.1f}%" if rec["hard_ce_acc"] is not None else "N/A"
        spec_s = f"{100 * rec['specialist_acc']:.1f}%" if rec["specialist_acc"] is not None else "N/A"
        up_s = f"{100 * rec['upgrade_triple_acc']:.1f}%" if rec["upgrade_triple_acc"] is not None else "N/A"
        _log(
            f"  [Distill {ep:02d}/{n_epochs:02d}] loss={rec['loss']:.4f} "
            f"(pi={rec['pi_loss']:.4f} kl={rec['kl']:.4f} ce={rec['ce']:.4f} v={rec['v_loss']:.3f}) | "
            f"Top1={100 * rec['top1_acc']:.1f}% (前/护栏={hard_s}, 专精={spec_s}, 升碰={up_s}) | "
            f"lr={lr_epoch:.2e} | {rec['elapsed_sec']:.1f}s"
        )

    return student, history, init_info


# ── ONNX opset 17 导出与维度 / 数值校验 ──────────────────────────────────────
def verify_v7_onnx_file(
    onnx_path: Path,
    *,
    ref_model: Any | None = None,
    device: Any | None = None,
    expected_obs_dim: int | None = None,
) -> dict[str, Any]:
    """校验导出 ONNX 文件存在性、V7(1227/56) 或 V8(2119/56) I/O 维度、opset 17 及可选 ORT 推理一致性。"""
    exp_obs = (
        int(expected_obs_dim)
        if expected_obs_dim is not None
        else int(getattr(ref_model, "obs_dim", V7_OBS_DIM))
        if ref_model is not None
        else V7_OBS_DIM
    )
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX 文件不存在：{onnx_path}")
    size_bytes = int(onnx_path.stat().st_size)
    if size_bytes <= 0:
        raise RuntimeError(f"ONNX 文件为空（0 字节）：{onnx_path}")

    report: dict[str, Any] = {
        "path": str(onnx_path),
        "bytes": size_bytes,
        "obs_dim": exp_obs,
        "opset_version": None,
        "onnx_checked": False,
        "ort_checked": False,
        "max_logits_diff": None,
        "max_value_diff": None,
        "single_action_finite": None,
    }

    try:
        import onnx

        onnx.checker.check_model(str(onnx_path))
        m = onnx.load_model(str(onnx_path), load_external_data=False)
        inps = m.graph.input
        outs = m.graph.output
        if len(inps) < 2 or len(outs) < 2:
            raise RuntimeError(f"ONNX 输入/输出数量异常：in={len(inps)}, out={len(outs)}")
        obs_dim = int(inps[0].type.tensor_type.shape.dim[1].dim_value)
        mask_dim = int(inps[1].type.tensor_type.shape.dim[1].dim_value)
        logit_dim = int(outs[0].type.tensor_type.shape.dim[1].dim_value)
        if (obs_dim, mask_dim, logit_dim) != (exp_obs, V7_NUM_ACTIONS, V7_NUM_ACTIONS):
            raise RuntimeError(
                f"ONNX 维度不匹配：got=({obs_dim}, {mask_dim}, {logit_dim}) "
                f"expect=({exp_obs}, {V7_NUM_ACTIONS}, {V7_NUM_ACTIONS})"
            )
        opset_ver = None
        for imp in m.opset_import:
            if imp.domain in ("", "ai.onnx"):
                opset_ver = int(imp.version)
                break
        if opset_ver is not None and opset_ver != 17:
            raise RuntimeError(f"ONNX opset 版本非 17：got={opset_ver}")
        report["opset_version"] = opset_ver
        report["onnx_checked"] = True
    except ImportError:
        pass

    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        inps = sess.get_inputs()
        outs = sess.get_outputs()
        if len(inps) < 2 or len(outs) < 2:
            raise RuntimeError(f"ORT 输入/输出数量异常：in={len(inps)}, out={len(outs)}")
        obs_d = int(inps[0].shape[1])
        mask_d = int(inps[1].shape[1])
        logit_d = int(outs[0].shape[1])
        if (obs_d, mask_d, logit_d) != (exp_obs, V7_NUM_ACTIONS, V7_NUM_ACTIONS):
            raise RuntimeError(
                f"ORT 维度不匹配：got=({obs_d}, {mask_d}, {logit_d}) "
                f"expect=({exp_obs}, {V7_NUM_ACTIONS}, {V7_NUM_ACTIONS})"
            )

        rng = np.random.default_rng(7)
        dummy_obs = rng.normal(0.0, 0.2, size=(2, exp_obs)).astype(np.float32)
        dummy_mask = np.zeros((2, V7_NUM_ACTIONS), dtype=np.bool_)
        dummy_mask[0, :10] = True
        dummy_mask[0, ACT_END_BALANCED] = True
        dummy_mask[1, ACT_END_BALANCED] = True  # 单合法动作行零 NaN 验证

        ort_logits, ort_val = sess.run(
            None,
            {inps[0].name: dummy_obs, inps[1].name: dummy_mask},
        )
        if tuple(ort_logits.shape) != (2, V7_NUM_ACTIONS) or tuple(ort_val.shape) != (2,):
            raise RuntimeError(f"ORT 推理输出形状异常：logits={ort_logits.shape}, val={ort_val.shape}")
        if not (bool(np.isfinite(ort_logits).all()) and bool(np.isfinite(ort_val).all())):
            raise RuntimeError("ORT 推理输出包含 NaN/Inf！")
        report["single_action_finite"] = True
        report["ort_checked"] = True

        if ref_model is not None and torch is not None:
            dev = device if device is not None else next(ref_model.parameters()).device
            was_train = ref_model.training
            ref_model.eval()
            try:
                with torch.no_grad():
                    pt_l, pt_v = ref_model(
                        torch.from_numpy(dummy_obs).to(dev),
                        torch.from_numpy(dummy_mask).to(dev),
                    )
                pt_l_np = pt_l.float().cpu().numpy()
                pt_v_np = pt_v.float().cpu().numpy()
                max_l_diff = float(np.max(np.abs(ort_logits[dummy_mask] - pt_l_np[dummy_mask])))
                max_v_diff = float(np.max(np.abs(ort_val - pt_v_np)))
                report["max_logits_diff"] = round(max_l_diff, 6)
                report["max_value_diff"] = round(max_v_diff, 6)
            finally:
                if was_train:
                    ref_model.train()
    except ImportError:
        pass

    if not (report["onnx_checked"] or report["ort_checked"]):
        raise RuntimeError("缺少 onnx 和 onnxruntime，无法验证导出模型")
    return report


def export_and_verify_v7_onnx(
    model: StrongholdActorCritic,
    onnx_path: Path,
    *,
    device: Any | None = None,
) -> dict[str, Any]:
    """显式导出 V7 opset 17 ONNX（不吞异常）并执行严格维度校验。"""
    model.export_onnx(onnx_path)
    return verify_v7_onnx_file(onnx_path, ref_model=model, device=device)


# ── 随机 5 Ban 评估（复用 train._evaluate_loop 并补充主阵营层数与余钱）───────
class _EvalEnvProxy:
    """轻量代理环境：复用 train._evaluate_loop 并在每局结束采集主阵营层数与终局余钱。"""

    def __init__(self, env: StrongholdRLEnv):
        self._env = env
        self._core_covs = list(env.catalog.core_covenants)
        self.main_faction_layers: list[int] = []
        self.best_core_layers: list[int] = []
        self.money_left: list[float] = []
        self.main_faction_counter: Counter[str] = Counter()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self._env.focus_faction = None
        return self._env.reset(seed=seed)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, rew, done, trunc, info = self._env.step(action)
        if done:
            best_c = ""
            best_l = -1
            for c in self._core_covs:
                lv = int(self._env.layers.get(c, 0))
                if lv > best_l:
                    best_l = lv
                    best_c = c
            main_l = max(0, best_l)
            self.main_faction_layers.append(main_l)
            if best_c and main_l > 0:
                self.main_faction_counter[best_c] += 1
            bf = str(info.get("best_core_faction") or "")
            self.best_core_layers.append(int(self._env.layers.get(bf, 0)) if bf else main_l)
            self.money_left.append(float(getattr(self._env, "money", 0.0)))
        return obs, rew, done, trunc, info


def evaluate_pivot_generalist(
    model: StrongholdActorCritic,
    device: Any,
    data_dir: Path,
    *,
    num_episodes: int = 100,
    seed_base: int = 90000,
    stage2_focus_weight: float = 0.55,
    stack_boss_reward: bool = True,
    smooth_boss_reward: bool = False,
) -> tuple[EvalStats, dict[str, Any]]:
    """全随机 5 Ban 零样本评测：完整复用 train._evaluate_loop 并返回主阵营层数/余钱扩展指标。"""
    if torch is None or predict_single is None:
        raise RuntimeError("当前环境未安装 PyTorch，无法执行模型评测。")
    use_v8 = int(getattr(model, "obs_dim", V7_OBS_DIM)) == V8_OBS_DIM
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=None,
        stage2_focus_weight=float(stage2_focus_weight),
        upgrade_elite_gate=True,
        enable_tile_placement=True,
        enable_v8_obs=use_v8,
        force_strategy=None,
        force_strategy_prob=0.0,
        stack_boss_reward=bool(stack_boss_reward),
        smooth_boss_reward=bool(smooth_boss_reward or use_v8),
    )
    proxy = _EvalEnvProxy(env)
    was_training = model.training
    model.eval()
    try:
        ev = _evaluate_loop(
            proxy,  # type: ignore[arg-type]
            lambda o, m, _e: predict_single(model, o, m, device, deterministic=True),
            int(num_episodes),
            int(seed_base),
        )
    finally:
        if was_training:
            model.train()

    active_6c = sum(1 for v in ev.core_6c_rates.values() if float(v) >= 0.03)
    score = compute_generalist_eval_score(asdict(ev), float(stage2_focus_weight))
    extras = {
        "active_6core_factions": int(active_6c),
        "generalist_score": round(float(score), 3),
        "avg_main_faction_layers": round(
            float(np.mean(proxy.main_faction_layers)) if proxy.main_faction_layers else 0.0, 2
        ),
        "avg_best_core_layers": round(
            float(np.mean(proxy.best_core_layers)) if proxy.best_core_layers else 0.0, 2
        ),
        "avg_money_left": round(
            float(np.mean(proxy.money_left)) if proxy.money_left else 0.0, 2
        ),
        "est_real_hp_survive_rate": round(max(0.0, 1.0 - float(ev.would_die_rate)), 4),
        "main_faction_top": dict(proxy.main_faction_counter.most_common(10)),
    }
    return ev, extras


def _format_pivot_eval_line(
    ev: EvalStats,
    extras: dict[str, Any],
    *,
    stack_boss_reward: bool,
) -> str:
    c6_top = sorted(
        [(k, v) for k, v in ev.core_6c_rates.items() if v > 0.0],
        key=lambda x: x[1],
        reverse=True,
    )
    c6_str = " ".join(f"{k}:{100 * v:.0f}%" for k, v in c6_top[:8]) or "无"
    st_str = " ".join(f"{k}:{v}" for k, v in list(ev.top_strategies.items())[:5]) or "无"
    clr_label = "终局过Boss" if stack_boss_reward else "真实血量通关"
    sb_part = (
        f" (R14过={100 * ev.r14_clear_rate:.1f}% R15削血={100 * ev.r15_boss_dmg_ratio:.1f}%)"
        if stack_boss_reward
        else ""
    )
    real_hp_part = (
        f" | 真实血量参考[估算存活={100 * extras['est_real_hp_survive_rate']:.1f}%, "
        f"原死={100 * ev.would_die_rate:.1f}%, 均掉血={ev.avg_hp_damage:.1f}, 均漏={ev.avg_leaks:.1f}]"
        if stack_boss_reward
        else f" | 均血={ev.avg_hp:.1f} 均掉血={ev.avg_hp_damage:.1f} 均漏={ev.avg_leaks:.1f}"
    )
    return (
        f"{clr_label}={100 * ev.clear_rate:.1f}%{sb_part} | "
        f"6核={100 * ev.pure_6core_rate:.1f}% (活跃阵营={extras['active_6core_factions']}/10, "
        f"双3核={100 * ev.dual_3core_rate:.1f}%, 混搭={100 * ev.flex_mix_rate:.1f}%) | "
        f"主阵营均层={extras['avg_main_faction_layers']:.1f} (核总层={ev.avg_core_layers:.1f}) | "
        f"均回={ev.avg_round:.2f}/{TOTAL_ROUNDS} | 均本={ev.avg_level:.2f} | "
        f"均余钱={extras['avg_money_left']:.2f} (废金={ev.avg_gold_wasted:.2f}) | "
        f"重装踩封锁={100 * ev.defender_sealed_rate:.2f}% | "
        f"伊桑={ev.avg_ethan_flips:.2f} | 综合分={extras['generalist_score']:.2f}"
        f"{real_hp_part} | 6核Top=[{c6_str}] | 策略Top=[{st_str}]"
    )


# ── Stage 2 PPO 子进程平滑衔接（仅传递经核实存在于 train.py 的参数）──────────
def build_stage2_ppo_cmd(
    args: argparse.Namespace,
    post_pt: Path,
    ppo_out_dir: Path,
    *,
    python_exe: str | None = None,
) -> list[str]:
    """构造 train.py Stage 2 PPO 微调命令，并逐项校验参数名均在白名单内。"""
    exe = python_exe or sys.executable
    ppo_updates = max(1, int(args.then_ppo_updates))
    num_envs = int(args.ppo_num_envs)
    env_workers = int(args.ppo_env_workers)
    steps_per_env = int(args.ppo_steps_per_env)
    minibatch_size = int(args.ppo_minibatch_size)
    eval_interval = int(args.ppo_eval_interval)
    eval_episodes = int(args.ppo_eval_episodes) if int(args.ppo_eval_episodes) > 0 else int(args.eval_episodes)
    vf_warmup = int(args.ppo_vf_warmup_updates)
    snapshot_interval = int(args.ppo_snapshot_interval)

    if bool(args.smoke):
        num_envs = min(num_envs, 8)
        env_workers = 1
        steps_per_env = min(steps_per_env, 64)
        minibatch_size = min(minibatch_size, 128)
        eval_interval = min(eval_interval, max(1, ppo_updates))
        eval_episodes = min(eval_episodes, 4)
        vf_warmup = min(vf_warmup, 1)
        snapshot_interval = 0

    cmd: list[str] = [
        exe,
        "-X",
        "utf8",
        str(ROOT_DIR / "train.py"),
        "--seed",
        str(int(getattr(args, "seed", 0))),
        "--data-dir",
        str(Path(args.data_dir)),
        "--out-dir",
        str(ppo_out_dir),
        "--device",
        str(args.device),
        "--hidden-dim",
        str(int(args.hidden_dim)),
        "--num-blocks",
        str(int(args.num_blocks)),
        "--bc-episodes",
        "0",
        "--ppo-updates",
        str(ppo_updates),
        "--num-envs",
        str(num_envs),
        "--env-workers",
        str(env_workers),
        "--steps-per-env",
        str(steps_per_env),
        "--ppo-epochs",
        str(int(args.ppo_epochs)),
        "--minibatch-size",
        str(minibatch_size),
        "--lr",
        f"{float(args.ppo_lr):.8g}",
        "--eval-interval",
        str(max(1, eval_interval)),
        "--eval-episodes",
        str(max(1, eval_episodes)),
        "--init-from",
        str(post_pt),
        "--stage2-focus-weight",
        f"{float(args.stage2_focus_weight):.6g}",
        "--upgrade-elite-gate",
        "--vf-warmup-updates",
        str(max(0, vf_warmup)),
        "--ent-coef-start",
        f"{float(args.ppo_ent_coef_start):.6g}",
        "--ent-coef-end",
        f"{float(args.ppo_ent_coef_end):.6g}",
        "--enable-tile-placement",
        "--snapshot-interval",
        str(max(0, snapshot_interval)),
    ]

    if args.ppo_target_kl is not None:
        cmd.extend(["--target-kl", f"{float(args.ppo_target_kl):.6g}"])
    if bool(args.stack_boss_reward):
        cmd.append("--stack-boss-reward")
    if bool(getattr(args, "enable_v8_obs", False)) or bool(getattr(args, "v8_recipe", False)):
        cmd.append("--enable-v8-obs")
    if bool(getattr(args, "v8_recipe", False)):
        cmd.append("--v8-recipe")
        if int(getattr(args, "ppo_exit_interval", 0) or 0) > 0:
            cmd.extend(["--exit-placement-interval", str(int(args.ppo_exit_interval))])
    elif bool(getattr(args, "smooth_boss_reward", False) or getattr(args, "enable_v8_obs", False)):
        cmd.append("--smooth-boss-reward")
    if float(args.ppo_anchor_kl_coef) > 0.0:
        cmd.extend([
            "--anchor-ckpt",
            str(post_pt),
            "--anchor-kl-coef",
            f"{float(args.ppo_anchor_kl_coef):.6g}",
            "--anchor-kl-end",
            f"{float(args.ppo_anchor_kl_end):.6g}",
            "--anchor-early-mult",
            f"{float(args.ppo_anchor_early_mult):.6g}",
        ])

    # 防编造参数自检：跳过 python / -X / utf8 / train.py 四个前缀，只校验 --flag
    unknown = [tok for tok in cmd[4:] if tok.startswith("--") and tok not in VERIFIED_TRAIN_CLI_FLAGS]
    if unknown:
        raise ValueError(f"检测到未核实的 train.py CLI 参数：{unknown}")
    return cmd


def run_stage2_ppo(
    args: argparse.Namespace,
    post_pt: Path,
    ppo_out_dir: Path,
    *,
    device: Any | None = None,
) -> dict[str, Any]:
    """启动 train.py 子进程执行 Stage 2 PPO 微调，并核验/补导 best.onnx。"""
    cmd = build_stage2_ppo_cmd(args, post_pt, ppo_out_dir)
    _log(f"🚀 自动衔接 Stage 2 PPO 微调（{args.then_ppo_updates} 轮）-> {ppo_out_dir}")
    _log("   CMD: " + " ".join(cmd))

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), stdin=subprocess.DEVNULL, check=False)
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)

    ckpt_dir = ppo_out_dir / "checkpoints"
    best_pt = ckpt_dir / "best.pt"
    best_onnx = ckpt_dir / "best.onnx"
    onnx_verify: dict[str, Any] | None = None
    final_eval: dict[str, Any] | None = None

    status = int(proc.returncode)
    if status == 0 and not best_pt.is_file():
        status = 1
        _log(f"未生成 Stage 2 权重 {best_pt}")
    if status == 0 and torch is not None:
        try:
            b_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            meta = b_ckpt.get("meta") or {}
            if isinstance(meta.get("eval"), dict):
                final_eval = meta["eval"]
            b_obs_dim = int(b_ckpt.get("obs_dim", V8_OBS_DIM if bool(getattr(args, "enable_v8_obs", False)) else V7_OBS_DIM))
            need_export = not best_onnx.is_file() or best_onnx.stat().st_mtime_ns < best_pt.stat().st_mtime_ns
            if not need_export:
                try:
                    onnx_verify = verify_v7_onnx_file(best_onnx, expected_obs_dim=b_obs_dim)
                except Exception:
                    need_export = True
            if need_export:
                _log(f"🔧 Stage 2 best.onnx 缺失或维度异常，正在从 {best_pt} 显式补导...")
                m_dev = device if device is not None else torch.device("cpu")
                m_best = _load_v7_model(best_pt, m_dev)
                onnx_verify = export_and_verify_v7_onnx(m_best, best_onnx, device=m_dev)
                del m_best
        except Exception as exc:
            status = 1
            _log(f"⚠️ 读取或补导 Stage 2 best 产物时出错：{exc}")

    return {
        "enabled": True,
        "returncode": status,
        "elapsed_min": elapsed_min,
        "out_dir": str(ppo_out_dir),
        "cmd": cmd,
        "best_pt": str(best_pt),
        "best_pt_exists": best_pt.is_file(),
        "best_onnx": str(best_onnx),
        "best_onnx_exists": best_onnx.is_file(),
        "best_onnx_bytes": int(best_onnx.stat().st_size) if best_onnx.is_file() else 0,
        "onnx_verify": onnx_verify,
        "final_best_eval": final_eval,
    }


# ── CLI 解析与主入口 ─────────────────────────────────────────────────────────
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="全随机 5 Ban「先升后碰 + 锚点转型 + 十专精交棒」V7 (1227/56) 通才软硬混合蒸馏管线"
    )
    p.add_argument("--data-dir", default=str(ROOT_DIR / "data"), help="游戏静态数据目录")
    p.add_argument(
        "--out-dir",
        default=str(ROOT_DIR / "runs" / "v7_2801_pivot_generalist"),
        help="蒸馏产物输出目录（含 checkpoints/、dataset.npz、distill_summary.json）",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="运行设备")
    p.add_argument("--seed", type=int, default=42, help="全局随机种子")

    # 采集与教师设置
    p.add_argument(
        "--teacher-source",
        default="auto",
        help="专精老师权重来源：w22 | w21 | w19 | w18 | auto（优先 w19 缺失回退 w18）| 自定义 <json_path>",
    )
    p.add_argument("--enable-v8-obs", action="store_true", help="显式启用 V8 全实体观测 (2119/56)（加载 V8 老师或数据集时也会自动启用）")
    p.add_argument("--v8-recipe", action="store_true", help="启用 V8 完整通才配方（2119/56 + HL-Gauss 价值头 + 辅助头 + smooth_boss_reward + V8 Stage 2 PPO）")
    p.add_argument("--smooth-boss-reward", action="store_true", help="启用 V8 平滑凸进度 R15 Boss 奖励与防裸奔精装转化门控")
    p.add_argument("--ppo-exit-interval", type=int, default=50, help="V8 Stage 2 PPO ExIt 摆位蒸馏间隔轮数（默认 50，0=关闭）")
    p.add_argument("--pool", default="coop", help="传给 HybridPivotPolicy 的卡池/模式标识（默认 coop）")
    p.add_argument(
        "--transition-guard-rounds",
        type=int,
        default=2,
        help="转型交棒后的防误卖过渡护栏持续回合数（默认 2）",
    )
    p.add_argument(
        "--no-sync-env-focus",
        action="store_true",
        help="禁用交棒后 env.focus_faction 同步（默认开启以对齐自动备战与装备辅助）",
    )
    p.add_argument(
        "--allow-missing-teachers",
        action="store_true",
        help="允许缺失部分阵营老师权重并降级兜底（默认严格要求 10 阵营齐全）",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=1200,
        help="随机 5 Ban 混合教师采集总局数（默认 1200；--smoke 缩为 6）",
    )
    p.add_argument(
        "--stack-boss-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="开启 4 人叠层 Boss 决战奖励（默认开启；用 --no-stack-boss-reward 切换单人真实血量模式）",
    )
    p.add_argument(
        "--stage2-focus-weight",
        type=float,
        default=0.55,
        help="通用对称 6 核奖励权重（默认 0.55，采集/评测/Stage 2 PPO 口径一致）",
    )
    p.add_argument(
        "--keep-top-frac",
        type=float,
        default=0.80,
        help="质量过滤保留比例（0.05 到 1.0，默认 0.80；--smoke 自动禁用严苛过滤）",
    )
    p.add_argument(
        "--min-round",
        type=int,
        default=12,
        help="质量过滤最低存活回合门槛（默认 12；若全部低于门槛自动放宽）",
    )
    p.add_argument(
        "--max-faction-share",
        type=float,
        default=0.25,
        help="单阵营保留局数最高占比上限（默认 0.25，防止热门阵营样本爆炸）",
    )
    p.add_argument(
        "--clear-weight-mult",
        type=float,
        default=1.0,
        help="通关/过 Boss 局额外样本权重乘子（默认 1.0，保持原始动作标签权重不变）",
    )
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="专精老师软标签温度 T（默认 1.2）")
    p.add_argument(
        "--pre-pivot-label-smoothing",
        type=float,
        default=0.0,
        help="转型前 teacher_probs 的 mask 内轻度标签平滑系数（0.0 到 0.2，默认 0.0 纯 one-hot）",
    )
    p.add_argument(
        "--specialist-kl-weight",
        type=float,
        default=DEFAULT_SPECIALIST_KL_WEIGHT,
        help="转型后专精步软 KL 权重（默认 0.65）",
    )
    p.add_argument(
        "--specialist-ce-weight",
        type=float,
        default=DEFAULT_SPECIALIST_CE_WEIGHT,
        help="转型后专精步硬 CE 权重（默认 0.35）",
    )
    p.add_argument(
        "--sample-prob",
        type=float,
        default=0.12,
        help="仅专精老师阶段的轻度探索采样概率（默认 0.12；转型前始终保持确定性铁律）",
    )
    p.add_argument("--sample-temp", type=float, default=0.7, help="专精老师探索采样温度（默认 0.7）")
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="蒙特卡洛回报折扣因子（默认 0.99）")

    # 数据集缓存
    p.add_argument(
        "--dataset-path",
        default="",
        help="自定义 dataset.npz 缓存路径（默认 <out-dir>/dataset.npz）",
    )
    p.add_argument(
        "--reuse-dataset",
        action="store_true",
        help="跳过采集，直接复用已有 dataset.npz 缓存进行蒸馏训练",
    )
    p.add_argument(
        "--no-save-dataset",
        action="store_true",
        help="采集后不写入 dataset.npz（磁盘空间紧张时使用）",
    )

    # 学生网络与训练超参
    p.add_argument("--hidden-dim", type=int, default=512, help="学生 Entity Transformer 宽度 d_model（默认 512）")
    p.add_argument("--num-blocks", type=int, default=4, help="学生 Transformer 层数（默认 4）")
    p.add_argument(
        "--init-from",
        default="",
        help="可选学生热启动权重 .pt（如 runs/v7_2801_generalist/checkpoints/best.pt；留空则从零蒸馏）",
    )
    p.add_argument("--epochs", type=int, default=16, help="蒸馏训练轮数（默认 16；--smoke 缩为 2）")
    p.add_argument("--batch-size", type=int, default=512, help="蒸馏小批量大小（默认 512）")
    p.add_argument("--lr", type=float, default=3.0e-4, help="蒸馏初始学习率（默认 3.0e-4，余弦衰减至 0.1x）")
    p.add_argument("--weight-decay", type=float, default=1.0e-4, help="AdamW 权重衰减（默认 1.0e-4）")
    p.add_argument("--value-coef", type=float, default=0.15, help="价值头 Smooth L1 损失系数（默认 0.15）")
    p.add_argument("--grad-clip", type=float, default=1.0, help="梯度范数裁剪上限（默认 1.0）")
    p.add_argument("--no-amp", action="store_true", help="禁用 BF16 AMP 自动混合精度，强制 FP32")

    # 评估与早检门控
    p.add_argument("--eval-episodes", type=int, default=100, help="蒸馏后随机 5 Ban 评估局数（默认 100；--smoke 缩为 4）")
    p.add_argument(
        "--real-hp-eval-episodes",
        type=int,
        default=0,
        help="可选追加独立真实血量（stack_boss_reward=False）随机 5 Ban 评测局数（默认 0=仅打印内置真实血量参考）",
    )
    p.add_argument("--eval-seed-base", type=int, default=90000, help="固定评估随机种子起点（默认 90000）")
    p.add_argument("--gate-min-clear", type=float, default=0.35, help="早检门控最低过 Boss/通关率（默认 0.35）")
    p.add_argument("--gate-min-core6", type=float, default=0.45, help="早检门控最低纯 6 核率（默认 0.45）")
    p.add_argument("--gate-min-active-factions", type=int, default=5, help="早检门控最低活跃 6 核阵营数（默认 5）")
    p.add_argument("--gate-max-sealed", type=float, default=0.02, help="早检门控最高重装踩封锁率（默认 0.02）")
    p.add_argument("--no-fail-on-gate", action="store_true", help="即使未过门控也返回 0 并允许衔接 Stage 2 PPO")

    # 可选 Stage 2 PPO 自动衔接（严格对应 train.py 真实 CLI 参数）
    p.add_argument("--then-ppo-updates", type=int, default=0, help="蒸馏后自动衔接 train.py PPO 微调轮数（0=不启动）")
    p.add_argument("--ppo-out-dir", default="", help="Stage 2 PPO 输出目录（默认 <out-dir>/ppo_stage2）")
    p.add_argument("--ppo-lr", type=float, default=7.0e-5, help="Stage 2 PPO 初始学习率（默认 7.0e-5）")
    p.add_argument("--ppo-num-envs", type=int, default=64, help="Stage 2 PPO 并行环境数（默认 64）")
    p.add_argument("--ppo-env-workers", type=int, default=12, help="Stage 2 PPO 采样进程数（默认 12）")
    p.add_argument("--ppo-steps-per-env", type=int, default=256, help="Stage 2 PPO 每轮每环境步数（默认 256）")
    p.add_argument("--ppo-epochs", type=int, default=4, help="Stage 2 PPO 每轮复训次数（默认 4）")
    p.add_argument("--ppo-minibatch-size", type=int, default=1024, help="Stage 2 PPO 小批量大小（默认 1024）")
    p.add_argument("--ppo-eval-interval", type=int, default=50, help="Stage 2 PPO 评测间隔轮数（默认 50）")
    p.add_argument("--ppo-eval-episodes", type=int, default=0, help="Stage 2 PPO 每次评测局数（0=复用 --eval-episodes）")
    p.add_argument("--ppo-vf-warmup-updates", type=int, default=16, help="Stage 2 PPO 价值头预热冻结轮数（默认 16）")
    p.add_argument("--ppo-ent-coef-start", type=float, default=0.009, help="Stage 2 PPO 起始熵系数（默认 0.009）")
    p.add_argument("--ppo-ent-coef-end", type=float, default=0.002, help="Stage 2 PPO 终止熵系数（默认 0.002）")
    p.add_argument("--ppo-target-kl", type=float, default=None, help="Stage 2 PPO 早停 KL 阈值（默认跟随 train.py）")
    p.add_argument(
        "--ppo-anchor-kl-coef",
        type=float,
        default=0.025,
        help="Stage 2 PPO 分段参考 KL 起始权重（对应 train.py --anchor-kl-coef，0=关闭，默认 0.025）",
    )
    p.add_argument(
        "--ppo-anchor-kl-end",
        type=float,
        default=0.005,
        help="Stage 2 PPO 分段参考 KL 终止权重（对应 train.py --anchor-kl-end，默认 0.005）",
    )
    p.add_argument(
        "--ppo-anchor-early-mult",
        type=float,
        default=0.15,
        help="Stage 2 PPO 前期 R1–R2 与选策步参考 KL 缩放系数（对应 train.py --anchor-early-mult，默认 0.15）",
    )
    p.add_argument("--ppo-snapshot-interval", type=int, default=200, help="Stage 2 PPO 里程碑快照间隔（默认 200）")

    p.add_argument("--smoke", action="store_true", help="快速冒烟模式（6 局采集 / 2 epoch / 4 局评测 / 禁用严苛过滤）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if torch is None:
        raise RuntimeError(
            "当前 Python 环境未安装 PyTorch，请在已安装 torch 的 GPU 环境（如 5090）运行 distill_pivot_generalist.py。"
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _log(
            f"🚀 随机 5 Ban 混合转型通才蒸馏启动 | GPU={torch.cuda.get_device_name(0)} | "
            f"PyTorch {torch.__version__} | stack_boss_reward={args.stack_boss_reward}"
        )
    else:
        _log(
            f"💻 随机 5 Ban 混合转型通才蒸馏启动 | CPU | PyTorch {torch.__version__} | "
            f"stack_boss_reward={args.stack_boss_reward}"
        )

    if args.smoke:
        args.episodes = min(int(args.episodes), 6)
        args.epochs = min(int(args.epochs), 2)
        args.batch_size = min(int(args.batch_size), 128)
        args.eval_episodes = min(int(args.eval_episodes), 4)
        if int(args.real_hp_eval_episodes) > 0:
            args.real_hp_eval_episodes = min(int(args.real_hp_eval_episodes), 4)
        _log(
            f"🧪 已启用 --smoke 冒烟模式：episodes={args.episodes}, epochs={args.epochs}, "
            f"batch_size={args.batch_size}, eval_episodes={args.eval_episodes}, 禁用严苛过滤"
        )

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset_path) if args.dataset_path else (out_dir / "dataset.npz")

    t_all = time.perf_counter()
    round_gamma = 0.96 if args.v8_recipe else None
    if args.reuse_dataset:
        _log(f"📦 直接复用已有蒸馏数据集缓存：{dataset_path}")
        dataset, cached_stats = load_dataset_npz(dataset_path)
        cache_meta = cached_stats or {}
        if (args.enable_v8_obs or args.v8_recipe) and dataset["obs"].shape[1] != V8_OBS_DIM:
            raise ValueError("V8 蒸馏要求 V8 数据集，请移除 --reuse-dataset 重新采集")
        if (cache_meta.get("round_gamma") != round_gamma or
                (round_gamma is None and float(cache_meta.get("gamma", DEFAULT_GAMMA)) != args.gamma)):
            raise ValueError("缓存中的回报折扣与当前配置不符，请移除 --reuse-dataset 重新采集")
        collect_stats: dict[str, Any] = cached_stats if cached_stats is not None else {
            "reused_dataset_only": True,
            "dataset_path": str(dataset_path),
            "kept_total_steps": int(dataset["action"].shape[0]),
            "avg_sample_weight": round(float(np.mean(dataset["sample_weight"])), 4),
            "avg_kl_weight": round(float(np.mean(dataset["kl_weight"])), 4),
            "avg_ce_weight": round(float(np.mean(dataset["ce_weight"])), 4),
        }
        collect_stats["reused_from_cache"] = True
        _log(f"   ✅ 已加载缓存样本：{int(dataset['action'].shape[0]):,} 条")
    else:
        dataset, collect_stats = collect_pivot_hybrid_trajectories(
            data_dir=data_dir,
            device=device,
            teacher_source=args.teacher_source,
            episodes=args.episodes,
            stack_boss_reward=args.stack_boss_reward,
            smooth_boss_reward=bool(args.smooth_boss_reward or args.v8_recipe),
            enable_v8_obs=(True if (args.enable_v8_obs or args.v8_recipe) else None),
            stage2_focus_weight=args.stage2_focus_weight,
            pool=args.pool,
            transition_guard_rounds=args.transition_guard_rounds,
            sync_env_focus=(not args.no_sync_env_focus),
            keep_top_frac=args.keep_top_frac,
            min_round=args.min_round,
            max_faction_share=args.max_faction_share,
            clear_weight_mult=args.clear_weight_mult,
            temperature=args.temperature,
            pre_pivot_label_smoothing=args.pre_pivot_label_smoothing,
            specialist_kl_weight=args.specialist_kl_weight,
            specialist_ce_weight=args.specialist_ce_weight,
            sample_prob=args.sample_prob,
            sample_temp=args.sample_temp,
            gamma=args.gamma,
            round_gamma=round_gamma,
            seed_base=30000 + int(args.seed) * 100,
            smoke=args.smoke,
            allow_missing_teachers=args.allow_missing_teachers,
            root_dir=ROOT_DIR,
        )
        collect_stats["reused_from_cache"] = False
        if not args.no_save_dataset:
            save_dataset_npz(dataset, dataset_path, collect_stats=collect_stats)
            size_mb = dataset_path.stat().st_size / (1024 * 1024)
            _log(f"💾 已缓存数据集：{dataset_path} ({size_mb:.1f} MB)")

    ds_is_v8 = int(dataset["obs"].shape[1]) == V8_OBS_DIM
    if ds_is_v8:
        args.enable_v8_obs = True
    use_v8_hl = bool(args.v8_recipe)
    student, history, init_info = train_pivot_student(
        dataset,
        device=device,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        use_hl_gauss_value=use_v8_hl,
        use_aux_heads=use_v8_hl,
        init_from=(args.init_from or None),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        value_coef=args.value_coef,
        grad_clip=args.grad_clip,
        use_amp=(not args.no_amp),
        seed=args.seed,
    )

    _log(
        f"📊 蒸馏完成，开始 {args.eval_episodes} 局全随机 5 Ban（focus_faction=None, "
        f"stack_boss_reward={args.stack_boss_reward}, obs={student.obs_dim}）零样本评估..."
    )
    ev, ev_extras = evaluate_pivot_generalist(
        student,
        device,
        data_dir,
        num_episodes=args.eval_episodes,
        seed_base=args.eval_seed_base,
        stage2_focus_weight=args.stage2_focus_weight,
        stack_boss_reward=args.stack_boss_reward,
        smooth_boss_reward=bool(args.smooth_boss_reward or args.v8_recipe or ds_is_v8),
    )
    _log(f"🎯 [蒸馏零样本评估] {_format_pivot_eval_line(ev, ev_extras, stack_boss_reward=args.stack_boss_reward)}")

    eval_real_hp_dict: dict[str, Any] | None = None
    if args.stack_boss_reward and int(args.real_hp_eval_episodes) > 0:
        _log(f"🩺 追加 {args.real_hp_eval_episodes} 局独立真实血量（stack_boss_reward=False）参考评估...")
        ev_real = evaluate_model(
            student,
            device,
            data_dir,
            num_episodes=int(args.real_hp_eval_episodes),
            seed_base=int(args.eval_seed_base) + 5000,
            focus_faction=None,
            stage2_focus_weight=float(args.stage2_focus_weight),
            upgrade_elite_gate=True,
            enable_tile_placement=True,
            enable_v8_obs=ds_is_v8,
            force_strategy=None,
            force_strategy_prob=0.0,
            stack_boss_reward=False,
        )
        eval_real_hp_dict = asdict(ev_real)
        active_real = sum(1 for v in ev_real.core_6c_rates.values() if float(v) >= 0.03)
        _log(
            f"   🩺 [独立真实血量参考] 通关={100 * ev_real.clear_rate:.1f}% | "
            f"6核={100 * ev_real.pure_6core_rate:.1f}% (活跃={active_real}/10) | "
            f"均回={ev_real.avg_round:.2f}/{TOTAL_ROUNDS} | 均血={ev_real.avg_hp:.1f} | "
            f"均掉血={ev_real.avg_hp_damage:.1f} | 均漏={ev_real.avg_leaks:.1f} | "
            f"废金={ev_real.avg_gold_wasted:.2f}"
        )

    passed_gate = bool(
        ev.clear_rate >= float(args.gate_min_clear)
        and ev.pure_6core_rate >= float(args.gate_min_core6)
        and ev_extras["active_6core_factions"] >= int(args.gate_min_active_factions)
        and ev.defender_sealed_rate <= float(args.gate_max_sealed)
    )
    if args.smoke:
        passed_gate = True

    post_pt = ckpt_dir / "post_distill.pt"
    post_onnx = ckpt_dir / "post_distill.onnx"
    ckpt_meta: dict[str, Any] = {
        "stage": "post_pivot_distill",
        "enable_tile_placement": True,
        "enable_v8_obs": bool(ds_is_v8),
        "use_hl_gauss_value": bool(student.use_hl_gauss_value),
        "use_aux_heads": bool(student.use_aux_heads),
        "upgrade_elite_gate": True,
        "stack_boss_reward": bool(args.stack_boss_reward),
        "smooth_boss_reward": bool(args.smooth_boss_reward or args.v8_recipe or ds_is_v8),
        "stage2_focus_weight": float(args.stage2_focus_weight),
        "focus_faction": None,
        "allowed_strategies": [],
        "force_strategy": None,
        "force_strategy_prob": 0.0,
        "teacher_source": str(args.teacher_source),
        "pool": str(args.pool),
        "transition_guard_rounds": int(args.transition_guard_rounds),
        "distill_samples": int(dataset["action"].shape[0]),
        "distill_epochs": int(args.epochs),
        "init_from": init_info,
        "passed_gate": passed_gate,
        "active_6core_factions": ev_extras["active_6core_factions"],
        "generalist_score": ev_extras["generalist_score"],
        "avg_main_faction_layers": ev_extras["avg_main_faction_layers"],
        "avg_money_left": ev_extras["avg_money_left"],
        "eval": asdict(ev),
    }
    if eval_real_hp_dict is not None:
        ckpt_meta["eval_real_hp"] = eval_real_hp_dict

    save_checkpoint(student, None, post_pt, ckpt_meta, export_onnx_path=None)
    onnx_verify = export_and_verify_v7_onnx(student, post_onnx, device=device)
    _log(
        f"💾 已导出蒸馏权重：{post_pt} | ONNX：{post_onnx} "
        f"({onnx_verify['bytes']:,} B | opset={onnx_verify['opset_version']} | "
        f"onnx校验={onnx_verify['onnx_checked']} | ort校验={onnx_verify['ort_checked']} | "
        f"max_diff={onnx_verify['max_logits_diff']})"
    )

    summary: dict[str, Any] = {
        "pipeline": "pivot_hybrid_generalist_distill",
        "smoke": bool(args.smoke),
        "stack_boss_reward": bool(args.stack_boss_reward),
        "stage2_focus_weight": float(args.stage2_focus_weight),
        "hidden_dim": int(args.hidden_dim),
        "num_blocks": int(args.num_blocks),
        "total_samples": int(dataset["action"].shape[0]),
        "dataset_path": str(dataset_path),
        "init_from": init_info,
        "weighting_config": {
            "pre_pivot_tag_weights": dict(PRE_PIVOT_TAG_WEIGHTS),
            "default_pre_pivot_weight": DEFAULT_PRE_PIVOT_WEIGHT,
            "specialist_weight": SPECIALIST_WEIGHT,
            "guard_blocked_weight": GUARD_BLOCKED_WEIGHT,
            "rule_fallback_weight": RULE_FALLBACK_WEIGHT,
            "pre_pivot_kl_weight": DEFAULT_PRE_PIVOT_KL_WEIGHT,
            "pre_pivot_ce_weight": DEFAULT_PRE_PIVOT_CE_WEIGHT,
            "specialist_kl_weight": float(args.specialist_kl_weight),
            "specialist_ce_weight": float(args.specialist_ce_weight),
            "temperature": float(args.temperature),
            "pre_pivot_label_smoothing": float(args.pre_pivot_label_smoothing),
            "clear_weight_mult": float(args.clear_weight_mult),
            "value_coef": float(args.value_coef),
            "gamma": float(args.gamma),
            "round_gamma": round_gamma,
        },
        "collect_stats": collect_stats,
        "train_history": history,
        "eval": asdict(ev),
        "eval_extras": ev_extras,
        "eval_real_hp": eval_real_hp_dict,
        "passed_gate": passed_gate,
        "gate_thresholds": {
            "min_clear": float(args.gate_min_clear),
            "min_core6": float(args.gate_min_core6),
            "min_active_factions": int(args.gate_min_active_factions),
            "max_sealed": float(args.gate_max_sealed),
        },
        "post_distill_pt": str(post_pt),
        "post_distill_onnx": str(post_onnx),
        "post_distill_onnx_verify": onnx_verify,
        "stage2_ppo": {"enabled": False},
        "final_best_pt": str(post_pt),
        "final_best_onnx": str(post_onnx),
        "distill_elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "total_elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    summary_path = out_dir / "distill_summary.json"
    _write_json_atomic(summary_path, summary)

    if not passed_gate:
        _log(
            f"❌ 蒸馏门控未达标：clear={100 * ev.clear_rate:.1f}% (需>={100 * args.gate_min_clear:.0f}%), "
            f"pure6={100 * ev.pure_6core_rate:.1f}% (需>={100 * args.gate_min_core6:.0f}%), "
            f"active={ev_extras['active_6core_factions']} (需>={args.gate_min_active_factions}), "
            f"sealed={100 * ev.defender_sealed_rate:.2f}% (需<={100 * args.gate_max_sealed:.1f}%)"
        )
        if not args.no_fail_on_gate:
            if int(args.then_ppo_updates) > 0:
                _log("🛑 已阻止自动启动 Stage 2 PPO（如需强行衔接请加 --no-fail-on-gate）。")
            return 2

    exit_code = 0
    if int(args.then_ppo_updates) > 0:
        # 释放蒸馏期模型与数据集引用，避免 Stage 2 PPO 子进程争抢 GPU 显存
        del student
        dataset.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ppo_out_dir = Path(args.ppo_out_dir) if args.ppo_out_dir else (out_dir / "ppo_stage2")
        ppo_res = run_stage2_ppo(args, post_pt, ppo_out_dir, device=device)
        summary["stage2_ppo"] = ppo_res
        if ppo_res["returncode"] == 0 and ppo_res["best_pt_exists"]:
            summary["final_best_pt"] = ppo_res["best_pt"]
            if ppo_res["best_onnx_exists"]:
                summary["final_best_onnx"] = ppo_res["best_onnx"]
            _log(
                f"✅ Stage 2 PPO 完成（{ppo_res['elapsed_min']:.1f} 分钟）| "
                f"最终最优：{summary['final_best_pt']} | ONNX：{summary['final_best_onnx']}"
            )
        else:
            _log(f"❌ Stage 2 PPO 子进程异常退出：returncode={ppo_res['returncode']}")
            exit_code = int(ppo_res["returncode"]) if int(ppo_res["returncode"]) != 0 else 1

        summary["total_elapsed_min"] = round((time.perf_counter() - t_all) / 60.0, 2)
        _write_json_atomic(summary_path, summary)
    else:
        _log(
            f"✅ 混合转型通才蒸馏完成（耗时 {summary['total_elapsed_min']:.1f} 分钟）| "
            f"摘要：{summary_path}"
        )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
