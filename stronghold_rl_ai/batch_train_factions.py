"""
===============================================================================
《明日方舟·卫戍协议》V6.6 全阵营专精 AI 分波并发训练编排器（batch_train_factions.py）
===============================================================================
核心职责：
  - 内置 6 个波次（Wave 1–4 共 8 个待训阵营双并发 + Wave 5 乌萨斯重装精修 + Wave 6 炎国拜松打包速递特化）：
      * Wave 1: sargon (萨尔贡), yan (炎)
      * Wave 2: kjerag (谢拉格), siracusa (叙拉古)
      * Wave 3: kazimierz (卡西米尔), leithanien (莱塔尼亚)
      * Wave 4: iberia (伊比利亚), victoria (维多利亚)
      * Wave 5: ursus (乌萨斯·重装封锁格修正精修，320 轮)
      * Wave 6: yan_bison (炎·70% 拜松打包速递 + 30% 被动混合特化，480 轮，输出 runs/v6_6_yan_bison)
  - 采用 V6.5 阵型架构（obs=879, act=28 + 升级版重装路径优先 TacticalPlacer），按优化顺序执行
    「定制胡局 Dream-BC 注入 6 核特征 -> 最新 StrongholdRulePolicy 真实商店蒸馏恢复存活节奏 -> 多核并行 PPO」；
  - 支持断点续训自动接力（latest.pt 未满目标 ppo_updates 自动改用 --resume；已完成且存在 best.onnx 自动跳过）；
  - 子进程日志重定向至 runs/v6_6_<slug>/console.log，父进程每隔 30s 打印最新进度行，
    单阵营训练完成后自动执行 100 局 replay_match.py 战术复盘并输出最终 JSON 汇总摘要。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INIT_FROM = "runs/v6_4_stable_ppo/checkpoints/best.pt"
DEFAULT_PPO_UPDATES = 320
DEFAULT_STAGE2_FOCUS_WEIGHT = 1.5
DEFAULT_WARM_BC_EPISODES = 240
DEFAULT_WARM_BC_EPOCHS = 3
DEFAULT_WARM_BC_LR = 1.0e-4
DEFAULT_DREAM_BC_EPISODES = 180
DEFAULT_DREAM_BC_EPOCHS = 2
DEFAULT_DREAM_BC_LR = 6.0e-5
DEFAULT_LR = 1.2e-4
DEFAULT_NUM_ENVS = 64
DEFAULT_ENV_WORKERS = 8
DEFAULT_EVAL_INTERVAL = 40


@dataclass(frozen=True)
class FactionTrainSpec:
    wave: int
    slug: str
    cn_name: str
    allowed_strategies: str
    init_from_candidates: tuple[str, ...] = ()
    ppo_updates: int | None = None
    force_strategy: str | None = None
    force_strategy_prob: float = 0.0
    stage2_focus_weight: float | None = None
    warm_bc_episodes: int | None = None
    warm_bc_epochs: int | None = None
    warm_bc_lr: float | None = None
    dream_bc_episodes: int | None = None
    dream_bc_epochs: int | None = None
    dream_bc_lr: float | None = None
    dream_bc_kl_weight: float | None = None
    warm_bc_first: bool = False
    lr: float | None = None
    num_envs: int | None = None
    env_workers: int | None = None
    eval_interval: int | None = None
    enable_tile_placement: bool = False
    upgrade_elite_gate: bool = False
    vf_warmup_updates: int = 0
    pure_outcome_reward: bool = False
    stack_boss_reward: bool = False
    from_scratch: bool = False
    bc_episodes: int | None = None
    bc_epochs: int | None = None
    hidden_dim: int | None = None
    ent_coef_start: float | None = None
    anchor_ckpt: str | None = None
    anchor_kl_coef: float = 0.0
    anchor_kl_end: float = 0.002
    anchor_early_mult: float = 0.15
    snapshot_interval: int = 0
    out_dir_name: str | None = None
    enable_v8_obs: bool = False
    v8_recipe: bool = False
    round_gae: bool = False
    hl_gauss_value: bool = False
    use_aux_heads: bool = False
    phase_balance: bool = False
    crn_group_size: int = 0
    boss_curriculum: bool = False
    boss_scale_start: float | None = None
    smooth_boss_reward: bool = False
    sil_buffer_size: int = 0
    exit_placement_interval: int = 0
    amp_bf16: bool = False


FACTION_SPECS: tuple[FactionTrainSpec, ...] = (
    # Wave 1
    FactionTrainSpec(
        wave=1,
        slug="sargon",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta",
    ),
    FactionTrainSpec(
        wave=1,
        slug="yan",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
    ),
    # Wave 2
    FactionTrainSpec(
        wave=2,
        slug="kjerag",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_cannot",
    ),
    FactionTrainSpec(
        wave=2,
        slug="siracusa",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
    ),
    # Wave 3
    FactionTrainSpec(
        wave=3,
        slug="kazimierz",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_sarkazb",
    ),
    FactionTrainSpec(
        wave=3,
        slug="leithanien",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_sarkazb,band_amiya,band_weakness,band_bonus",
    ),
    # Wave 4
    FactionTrainSpec(
        wave=4,
        slug="iberia",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
    ),
    FactionTrainSpec(
        wave=4,
        slug="victoria",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
    ),
    # Wave 5: 乌萨斯重装封锁格修正精修（单阵营运行时独享 12 采样进程）
    FactionTrainSpec(
        wave=5,
        slug="ursus",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v6_5_big_ursus_overnight_v2/checkpoints/best.pt",
            "runs/v6_5_ursus_ranged_guard/checkpoints/best.pt",
        ),
        stage2_focus_weight=2.5,
        warm_bc_episodes=160,
        warm_bc_epochs=2,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=160,
        dream_bc_epochs=1,
        dream_bc_lr=5.0e-5,
        lr=1.0e-4,
        num_envs=64,
        env_workers=12,
    ),
    # Wave 6: 炎国『拜松·打包速递(band_closeout)』风絮联动特化版（70% 拜松 + 30% 被动混合，480 轮）
    FactionTrainSpec(
        wave=6,
        slug="yan_bison",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        ppo_updates=480,
        force_strategy="band_closeout",
        force_strategy_prob=0.70,
        stage2_focus_weight=1.5,
        warm_bc_episodes=240,
        warm_bc_epochs=3,
        warm_bc_lr=1.0e-4,
        dream_bc_episodes=180,
        dream_bc_epochs=2,
        dream_bc_lr=6.0e-5,
        lr=1.2e-4,
        num_envs=64,
        env_workers=12,
    ),
    # Wave 7: 大谢拉格『雪山巨人 + 全链路寒冻专精版』（100% 复刻 v6_5_big_ursus_overnight_v2 炼丹配方，2000 轮）
    FactionTrainSpec(
        wave=7,
        slug="big_kjerag",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=5.0e-5,
        dream_bc_episodes=220,
        dream_bc_epochs=1,
        dream_bc_lr=5.0e-5,
        lr=1.5e-4,
        num_envs=64,
        env_workers=14,
        eval_interval=80,
    ),
    # Wave 8: 大萨尔贡『300攻速叠栈 + 6核流沙地面 + 全13人官方机制专精版』（2000 轮）
    FactionTrainSpec(
        wave=8,
        slug="big_sargon",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=5.0e-5,
        dream_bc_episodes=220,
        dream_bc_epochs=1,
        dream_bc_lr=5.0e-5,
        lr=1.5e-4,
        num_envs=64,
        env_workers=14,
        eval_interval=80,
    ),
    # Wave 9: V7 逐格选位（1227维 / 56动作）双王热迁移升级版（大谢拉格 + 大萨尔贡，各 2000 轮）
    FactionTrainSpec(
        wave=9,
        slug="kjerag_v7_grid",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=("runs/v6_6_big_kjerag/checkpoints/best.pt",),
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=8.0e-5,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=8.0e-5,
        lr=1.2e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=80,
        enable_tile_placement=True,
        out_dir_name="runs/v7_big_kjerag_grid",
    ),
    FactionTrainSpec(
        wave=9,
        slug="sargon_v7_grid",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=("runs/v6_6_big_sargon/checkpoints/best.pt",),
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=8.0e-5,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=8.0e-5,
        lr=1.2e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=80,
        enable_tile_placement=True,
        out_dir_name="runs/v7_big_sargon_grid",
    ),
    # Wave 10: V6 满配底座双并发（大卡西米尔 + 大莱塔尼亚：轻KL Dream-BC 建 6 核终局表征 -> 强 Warm-BC(1200×12) 彻底对齐真实商店节奏，各 2000 轮）
    FactionTrainSpec(
        wave=10,
        slug="big_kazimierz",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        warm_bc_episodes=1200,
        warm_bc_epochs=12,
        warm_bc_lr=3.5e-4,
        dream_bc_episodes=240,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.50,
        lr=1.5e-4,
        num_envs=64,
        env_workers=10,
        eval_interval=80,
        out_dir_name="runs/v6_6_big_kazimierz",
    ),
    FactionTrainSpec(
        wave=10,
        slug="big_leithanien",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        warm_bc_episodes=1200,
        warm_bc_epochs=12,
        warm_bc_lr=3.5e-4,
        dream_bc_episodes=240,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.50,
        lr=1.5e-4,
        num_envs=64,
        env_workers=10,
        eval_interval=80,
        out_dir_name="runs/v6_6_big_leithanien",
    ),
    # Wave 11: V7 逐格选位（1227维 / 56动作）双并发热迁移升级版（大卡西米尔 + 大莱塔尼亚，沿用 Wave 9 分阶段 KL 锚定配方，各 2000 轮）
    FactionTrainSpec(
        wave=11,
        slug="kazimierz_v7_grid",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v6_6_big_kazimierz_v3/checkpoints/best.pt",
            "runs/v6_6_big_kazimierz/checkpoints/best.pt",
        ),
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=8.0e-5,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=8.0e-5,
        lr=1.2e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=80,
        enable_tile_placement=True,
        out_dir_name="runs/v7_big_kazimierz_grid",
    ),
    FactionTrainSpec(
        wave=11,
        slug="leithanien_v7_grid",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        init_from_candidates=("runs/v6_6_big_leithanien/checkpoints/best.pt",),
        ppo_updates=2000,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=8.0e-5,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=8.0e-5,
        lr=1.2e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=80,
        enable_tile_placement=True,
        out_dir_name="runs/v7_big_leithanien_grid",
    ),
    # Wave 12: #101 大卡西米尔 v3 抗裸升本满配精修版（L1 速3精锐 + 延迟同回合二合精锐装备 + 抗裸升本精锐门控 + VF 预热，与 leithanien_v7_grid 同卡并行 8 workers）
    FactionTrainSpec(
        wave=12,
        slug="big_kazimierz_v3",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        ppo_updates=2000,
        stage2_focus_weight=1.80,
        warm_bc_first=False,
        warm_bc_episodes=1200,
        warm_bc_epochs=12,
        warm_bc_lr=3.5e-4,
        dream_bc_episodes=240,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.50,
        lr=9.0e-5,
        num_envs=64,
        env_workers=8,
        eval_interval=80,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v6_6_big_kazimierz_v3",
    ),
    # Wave 13: #121 10 大阵营全开（含完整阿戈尔吞噬/6核复活）+ 100% 白纸从零自悟（随机权重 + 0-BC + 0-Dream + 纯胜负零引导 + V7 1227/56，3000 轮）
    FactionTrainSpec(
        wave=13,
        slug="freeplay_v7_zero",
        cn_name="",
        allowed_strategies="",
        ppo_updates=3000,
        stage2_focus_weight=0.0,
        from_scratch=True,
        pure_outcome_reward=True,
        bc_episodes=0,
        bc_epochs=0,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        lr=2.5e-4,
        num_envs=64,
        env_workers=12,
        eval_interval=100,
        enable_tile_placement=True,
        out_dir_name="runs/v7_freeplay_zero_10fac",
    ),
    # Wave 14: #131 五大 V7 逐格神模「严惩废金 + 锁核心卡免罚」补充精修（承接原 V7 best.pt + vf_warmup=12 + lr=6e-5 + 400 轮，全新目录不覆写原模型）
    FactionTrainSpec(
        wave=14,
        slug="sargon_v7_nowaste",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=("runs/v7_big_sargon_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_sargon_nowaste",
    ),
    FactionTrainSpec(
        wave=14,
        slug="kjerag_v7_nowaste",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=("runs/v7_big_kjerag_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_kjerag_nowaste",
    ),
    FactionTrainSpec(
        wave=14,
        slug="ursus_v7_nowaste",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=("runs/v7_big_ursus_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_ursus_nowaste",
    ),
    FactionTrainSpec(
        wave=14,
        slug="kazimierz_v7_nowaste",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=("runs/v7_big_kazimierz_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_kazimierz_nowaste",
    ),
    FactionTrainSpec(
        wave=14,
        slug="leithanien_v7_nowaste",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        init_from_candidates=("runs/v7_big_leithanien_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_leithanien_nowaste",
    ),
    # Wave 15: 剩余五大阵营（维多利亚/伊比利亚/叙拉古/炎/阿戈尔）V7 逐格热启动底座（承接 Wave 14 无废金 V7 底座 + 攻略级 Dream-BC + Warm-BC + VF预热 + 1000 轮 PPO）
    FactionTrainSpec(
        wave=15,
        slug="victoria_v7_grid",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=1000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.25,
        warm_bc_episodes=800,
        warm_bc_epochs=8,
        warm_bc_lr=2.5e-4,
        lr=1.0e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_victoria_grid",
    ),
    FactionTrainSpec(
        wave=15,
        slug="iberia_v7_grid",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=1000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.25,
        warm_bc_episodes=800,
        warm_bc_epochs=8,
        warm_bc_lr=2.5e-4,
        lr=1.0e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_iberia_grid",
    ),
    FactionTrainSpec(
        wave=15,
        slug="siracusa_v7_grid",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=1000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.25,
        warm_bc_episodes=800,
        warm_bc_epochs=8,
        warm_bc_lr=2.5e-4,
        lr=1.0e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_siracusa_grid",
    ),
    FactionTrainSpec(
        wave=15,
        slug="yan_v7_grid",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.40,
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=1000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.25,
        warm_bc_episodes=800,
        warm_bc_epochs=8,
        warm_bc_lr=2.5e-4,
        lr=1.0e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_yan_grid",
    ),
    FactionTrainSpec(
        wave=15,
        slug="aegir_v7_grid",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=1000,
        stage2_focus_weight=2.50,
        warm_bc_first=False,
        dream_bc_episodes=260,
        dream_bc_epochs=2,
        dream_bc_lr=1.0e-4,
        dream_bc_kl_weight=0.25,
        warm_bc_episodes=800,
        warm_bc_epochs=8,
        warm_bc_lr=2.5e-4,
        lr=1.0e-4,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_big_aegir_grid",
    ),
    # Wave 16: 2026-12-02 (2.8.01 / V3_1_1) 五阵营 V7 轻度热启精修（P1 谢拉格[含耶拉band_kjerag2不眠雪山]+卡西米尔；P2 炎[截云/诗怀雅]+伊比利亚+阿戈尔）
    # 全部从各自最新 V7 best.pt 无损热启动，0 Warm-BC 避免拉低超人类策略，仅对新增实体的谢拉格/炎做强 KL 锚定微 Dream-BC，各 400 轮全新目录绝不覆写旧档！
    FactionTrainSpec(
        wave=16,
        slug="kjerag_v7_2801",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        force_strategy="band_kjerag2",
        force_strategy_prob=0.45,
        init_from_candidates=(
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=5.0e-5,
        dream_bc_episodes=140,
        dream_bc_epochs=1,
        dream_bc_lr=5.0e-5,
        dream_bc_kl_weight=1.50,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_2801_kjerag",
    ),
    FactionTrainSpec(
        wave=16,
        slug="kazimierz_v7_2801",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_big_kazimierz_nowaste/checkpoints/best.pt",
            "runs/v7_big_kazimierz_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_2801_kazimierz",
    ),
    FactionTrainSpec(
        wave=16,
        slug="yan_v7_2801",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.40,
        init_from_candidates=("runs/v7_big_yan_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=5.0e-5,
        dream_bc_episodes=140,
        dream_bc_epochs=1,
        dream_bc_lr=5.0e-5,
        dream_bc_kl_weight=1.50,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_2801_yan",
    ),
    FactionTrainSpec(
        wave=16,
        slug="iberia_v7_2801",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=("runs/v7_big_iberia_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=5.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=5.0e-5,
        lr=5.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_2801_iberia",
    ),
    FactionTrainSpec(
        wave=16,
        slug="aegir_v7_2801",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=("runs/v7_big_aegir_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=12,
        out_dir_name="runs/v7_2801_aegir",
    ),
    # Wave 17: 2.8.01 全阵营自主择阵 V7 主模型（十专精冠军蒸馏打底 post_distill.pt -> d_model=512 对称任意6核自由择阵 PPO）
    FactionTrainSpec(
        wave=17,
        slug="generalist_v7_2801",
        cn_name="",
        allowed_strategies="",
        init_from_candidates=("runs/v7_2801_generalist/checkpoints/post_distill.pt",),
        ppo_updates=800,
        stage2_focus_weight=1.35,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        num_envs=64,
        env_workers=12,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        hidden_dim=512,
        ent_coef_start=0.009,
        anchor_ckpt="runs/v7_2801_generalist/checkpoints/post_distill.pt",
        anchor_kl_coef=0.025,
        anchor_kl_end=0.005,
        anchor_early_mult=0.15,
        snapshot_interval=200,
        out_dir_name="runs/v7_2801_generalist",
    ),
    # Wave 18: 2026-12-06 (2.8.01 / 模拟强度+20 / 伊桑全阵营抽卡修复 / stack_boss_reward 极限叠层+Boss决战) 全部 10 大阵营 V7 热启动微调
    # 顺序先训 5 个 2.8.01 尚未精修的阵营（乌萨斯/萨尔贡/叙拉古/维多利亚/莱塔尼亚），再训谢拉格/炎/卡西米尔/伊比利亚/阿戈尔，各 400 轮全新目录绝不覆写旧档！
    FactionTrainSpec(
        wave=18,
        slug="ursus_v7_sb",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
            "runs/v7_big_ursus_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_ursus",
    ),
    FactionTrainSpec(
        wave=18,
        slug="sargon_v7_sb",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
            "runs/v7_big_sargon_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_sargon",
    ),
    FactionTrainSpec(
        wave=18,
        slug="siracusa_v7_sb",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=("runs/v7_big_siracusa_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_siracusa",
    ),
    FactionTrainSpec(
        wave=18,
        slug="victoria_v7_sb",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=("runs/v7_big_victoria_grid/checkpoints/best.pt",),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_victoria",
    ),
    FactionTrainSpec(
        wave=18,
        slug="leithanien_v7_sb",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_big_leithanien_nowaste/checkpoints/best.pt",
            "runs/v7_big_leithanien_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_leithanien",
    ),
    FactionTrainSpec(
        wave=18,
        slug="kjerag_v7_sb",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        force_strategy="band_kjerag2",
        force_strategy_prob=0.45,
        init_from_candidates=(
            "runs/v7_2801_kjerag/checkpoints/best.pt",
            "runs/v7_big_kjerag_nowaste/checkpoints/best.pt",
            "runs/v7_big_kjerag_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_kjerag",
    ),
    FactionTrainSpec(
        wave=18,
        slug="yan_v7_sb",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.40,
        init_from_candidates=(
            "runs/v7_2801_yan/checkpoints/best.pt",
            "runs/v7_big_yan_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_yan",
    ),
    FactionTrainSpec(
        wave=18,
        slug="kazimierz_v7_sb",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_kazimierz/checkpoints/best.pt",
            "runs/v7_big_kazimierz_nowaste/checkpoints/best.pt",
            "runs/v7_big_kazimierz_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_kazimierz",
    ),
    FactionTrainSpec(
        wave=18,
        slug="iberia_v7_sb",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_iberia/checkpoints/best.pt",
            "runs/v7_big_iberia_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_iberia",
    ),
    FactionTrainSpec(
        wave=18,
        slug="aegir_v7_sb",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_2801_aegir/checkpoints/best.pt",
            "runs/v7_big_aegir_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=40,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_aegir",
    ),
    # Wave 19: 2026-12-08 晋升三选一阶位修复（min(6, level + 1) 按当前本数出高阶卡）后，
    # 全部 10 大 4 人叠层 Boss 专精模型承接 Wave 18 best.pt 热启动重训（全新 v7_2801_sb_p2_* 目录，绝不覆写 Wave 18！）
    # ent_coef_start 略抬至 0.014 鼓励探索「先上本后碰牌」高回报节奏，vf_warmup=16 重校准价值头，eval_interval=50。
    FactionTrainSpec(
        wave=19,
        slug="ursus_v7_sb_p2",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_ursus/checkpoints/best.pt",
            "runs/v7_big_ursus_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_ursus",
    ),
    FactionTrainSpec(
        wave=19,
        slug="sargon_v7_sb_p2",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_sargon/checkpoints/best.pt",
            "runs/v7_big_sargon_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_sargon",
    ),
    FactionTrainSpec(
        wave=19,
        slug="siracusa_v7_sb_p2",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=(
            "runs/v7_2801_sb_siracusa/checkpoints/best.pt",
            "runs/v7_big_siracusa_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_siracusa",
    ),
    FactionTrainSpec(
        wave=19,
        slug="victoria_v7_sb_p2",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=(
            "runs/v7_2801_sb_victoria/checkpoints/best.pt",
            "runs/v7_big_victoria_grid/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_victoria",
    ),
    FactionTrainSpec(
        wave=19,
        slug="leithanien_v7_sb_p2",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_leithanien/checkpoints/best.pt",
            "runs/v7_big_leithanien_nowaste/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_leithanien",
    ),
    FactionTrainSpec(
        wave=19,
        slug="kjerag_v7_sb_p2",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        force_strategy="band_kjerag2",
        force_strategy_prob=0.45,
        init_from_candidates=(
            "runs/v7_2801_sb_kjerag/checkpoints/best.pt",
            "runs/v7_2801_kjerag/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_kjerag",
    ),
    FactionTrainSpec(
        wave=19,
        slug="yan_v7_sb_p2",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.40,
        init_from_candidates=(
            "runs/v7_2801_sb_yan/checkpoints/best.pt",
            "runs/v7_2801_yan/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_yan",
    ),
    FactionTrainSpec(
        wave=19,
        slug="kazimierz_v7_sb_p2",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_kazimierz/checkpoints/best.pt",
            "runs/v7_2801_kazimierz/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_kazimierz",
    ),
    FactionTrainSpec(
        wave=19,
        slug="iberia_v7_sb_p2",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_iberia/checkpoints/best.pt",
            "runs/v7_2801_iberia/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_iberia",
    ),
    FactionTrainSpec(
        wave=19,
        slug="aegir_v7_sb_p2",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_2801_sb_aegir/checkpoints/best.pt",
            "runs/v7_2801_aegir/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.014,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=16,
        stack_boss_reward=True,
        out_dir_name="runs/v7_2801_sb_p2_aegir",
    ),
    # Wave 20: 2026-12-09 (act3autochess@V3_1_1 / Client 2.8.01 全量官方规则对齐：独立 per-player 首领血池 8.07M–14.08M、
    # 升本 49 金、固定 1 装备槽 + 独立定价、副盟约 5-Ban、R1–R13 扣血封顶 10 / Boss 无上限、阿戈尔两阶段 BFS 吞噬、
    # 6 炎 5 独立元素槽、3 奥术负法抗、6 乌萨斯仅阻挡法伤、灵巧 4/8 邻格光环、6 伊比利亚禁自弹等)
    # 10 大 4 人叠层 Boss 专精从 Wave 19 best.pt 无损热启动重训至全新 runs/v7_v311_sb_<slug>/（绝不覆写 W18/W19！）
    # lr=7e-5 / ent_coef_start=0.016 / vf_warmup_updates=20，适配新经济与新 Boss 血量分布。
    FactionTrainSpec(
        wave=20,
        slug="ursus_v7_sb_v311",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_ursus/checkpoints/best.pt",
            "runs/v7_2801_sb_ursus/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_ursus",
    ),
    FactionTrainSpec(
        wave=20,
        slug="sargon_v7_sb_v311",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_sargon/checkpoints/best.pt",
            "runs/v7_2801_sb_sargon/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_sargon",
    ),
    FactionTrainSpec(
        wave=20,
        slug="siracusa_v7_sb_v311",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_siracusa/checkpoints/best.pt",
            "runs/v7_2801_sb_siracusa/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_siracusa",
    ),
    FactionTrainSpec(
        wave=20,
        slug="victoria_v7_sb_v311",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_victoria/checkpoints/best.pt",
            "runs/v7_2801_sb_victoria/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_victoria",
    ),
    FactionTrainSpec(
        wave=20,
        slug="leithanien_v7_sb_v311",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_leithanien/checkpoints/best.pt",
            "runs/v7_2801_sb_leithanien/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_leithanien",
    ),
    FactionTrainSpec(
        wave=20,
        slug="kjerag_v7_sb_v311",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        force_strategy="band_kjerag2",
        force_strategy_prob=0.45,
        init_from_candidates=(
            "runs/v7_2801_sb_p2_kjerag/checkpoints/best.pt",
            "runs/v7_2801_sb_kjerag/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_kjerag",
    ),
    FactionTrainSpec(
        wave=20,
        slug="yan_v7_sb_v311",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.40,
        init_from_candidates=(
            "runs/v7_2801_sb_p2_yan/checkpoints/best.pt",
            "runs/v7_2801_sb_yan/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_yan",
    ),
    FactionTrainSpec(
        wave=20,
        slug="kazimierz_v7_sb_v311",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_ioleta,band_amiya,band_amedic,band_weakness,band_pith,band_bonus,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_kazimierz/checkpoints/best.pt",
            "runs/v7_2801_sb_kazimierz/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_kazimierz",
    ),
    FactionTrainSpec(
        wave=20,
        slug="iberia_v7_sb_v311",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_2801_sb_p2_iberia/checkpoints/best.pt",
            "runs/v7_2801_sb_iberia/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_iberia",
    ),
    FactionTrainSpec(
        wave=20,
        slug="aegir_v7_sb_v311",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_2801_sb_p2_aegir/checkpoints/best.pt",
            "runs/v7_2801_sb_aegir/checkpoints/best.pt",
        ),
        ppo_updates=400,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=7.0e-5,
        ent_coef_start=0.016,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=20,
        stack_boss_reward=True,
        out_dir_name="runs/v7_v311_sb_aegir",
    ),
    # =========================================================================
    # Wave 21: V8 次世代全实体 96-Token (2119/56) + 无偏 HL-Gauss + Round-GAE +
    #          CRN 同种子降噪 + 自适应 Boss 课程 + SIL 精英回放 + ExIt 摆位蒸馏
    #          10 阵营 V3_1_1 全队列（从 Wave 20 V7 零破坏热迁移，支持双并发 5090）
    # =========================================================================
    FactionTrainSpec(
        wave=21,
        slug="ursus_v8_v311",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v7_v311_sb_ursus/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_ursus/checkpoints/best.pt",
            "runs/v7_2801_sb_ursus/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_ursus",
    ),
    FactionTrainSpec(
        wave=21,
        slug="victoria_v8_v311",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=(
            "runs/v7_v311_sb_victoria/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_victoria/checkpoints/best.pt",
            "runs/v7_2801_sb_victoria/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_victoria",
    ),
    FactionTrainSpec(
        wave=21,
        slug="sargon_v8_v311",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta",
        init_from_candidates=(
            "runs/v7_v311_sb_sargon/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_sargon/checkpoints/best.pt",
            "runs/v7_2801_sb_sargon/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_sargon",
    ),
    FactionTrainSpec(
        wave=21,
        slug="siracusa_v8_v311",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=(
            "runs/v7_v311_sb_siracusa/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_siracusa/checkpoints/best.pt",
            "runs/v7_2801_sb_siracusa/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_siracusa",
    ),
    FactionTrainSpec(
        wave=21,
        slug="leithanien_v8_v311",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_sarkazb,band_amiya,band_weakness,band_bonus",
        init_from_candidates=(
            "runs/v7_v311_sb_leithanien/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_leithanien/checkpoints/best.pt",
            "runs/v7_2801_sb_leithanien/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_leithanien",
    ),
    FactionTrainSpec(
        wave=21,
        slug="kjerag_v8_v311",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag2,band_kjerag,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_v311_sb_kjerag/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_kjerag/checkpoints/best.pt",
            "runs/v7_2801_sb_kjerag/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_kjerag",
    ),
    FactionTrainSpec(
        wave=21,
        slug="yan_v8_v311",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_v311_sb_yan/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_yan/checkpoints/best.pt",
            "runs/v7_2801_sb_yan/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_yan",
    ),
    FactionTrainSpec(
        wave=21,
        slug="kazimierz_v8_v311",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_sarkazb",
        init_from_candidates=(
            "runs/v7_v311_sb_kazimierz/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_kazimierz/checkpoints/best.pt",
            "runs/v7_2801_sb_kazimierz/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_kazimierz",
    ),
    FactionTrainSpec(
        wave=21,
        slug="iberia_v8_v311",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v7_v311_sb_iberia/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_iberia/checkpoints/best.pt",
            "runs/v7_2801_sb_iberia/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_iberia",
    ),
    FactionTrainSpec(
        wave=21,
        slug="aegir_v8_v311",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v7_v311_sb_aegir/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_aegir/checkpoints/best.pt",
            "runs/v7_2801_sb_aegir/checkpoints/best.pt",
        ),
        ppo_updates=500,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=7.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=7.0e-5,
        lr=8.0e-5,
        ent_coef_start=0.012,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_sb_aegir",
    ),
    # =========================================================================
    # Wave 22: 官方 V3_1_1 全量规则校准（法抗>=0 / 25张共享有限卡池 / 迅捷去假倍率 /
    #          洛洛动态8邻格共享 / 吉星0金3选1 / 三合一卸装合装 / 深渊9图 / 阿戈尔op62*sf）
    #          + 轻调奖励天平防裸奔（压缩无条件叠层过程分 + 二合一精装与R15削血门控精装转化）
    #          全 10 阵营从 Wave 21 best.pt 直接热启动续训 300 轮（不覆盖 Wave 21 产物）
    # =========================================================================
    FactionTrainSpec(
        wave=22,
        slug="aegir_v8_w22",
        cn_name="阿戈尔",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_bonus",
        force_strategy="band_clementia",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v8_v311_sb_aegir/checkpoints/best.pt",
            "runs/v8_v311_sb_aegir/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_aegir/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_aegir",
    ),
    FactionTrainSpec(
        wave=22,
        slug="victoria_v8_w22",
        cn_name="维多利亚",
        allowed_strategies="band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        init_from_candidates=(
            "runs/v8_v311_sb_victoria/checkpoints/best.pt",
            "runs/v8_v311_sb_victoria/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_victoria/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_victoria",
    ),
    FactionTrainSpec(
        wave=22,
        slug="iberia_v8_w22",
        cn_name="伊比利亚",
        allowed_strategies="band_pith,band_bonus,band_ioleta,band_amedic,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v8_v311_sb_iberia/checkpoints/best.pt",
            "runs/v8_v311_sb_iberia/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_iberia/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_iberia",
    ),
    FactionTrainSpec(
        wave=22,
        slug="yan_v8_w22",
        cn_name="炎",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_amiya,band_weakness,band_sarkazb,band_cannot",
        force_strategy="band_closeout",
        force_strategy_prob=0.35,
        init_from_candidates=(
            "runs/v8_v311_sb_yan/checkpoints/best.pt",
            "runs/v8_v311_sb_yan/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_yan/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_yan",
    ),
    FactionTrainSpec(
        wave=22,
        slug="kazimierz_v8_w22",
        cn_name="卡西米尔",
        allowed_strategies="band_mlynar,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_sarkazb",
        init_from_candidates=(
            "runs/v8_v311_sb_kazimierz/checkpoints/best.pt",
            "runs/v8_v311_sb_kazimierz/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_kazimierz/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_kazimierz",
    ),
    FactionTrainSpec(
        wave=22,
        slug="leithanien_v8_w22",
        cn_name="莱塔尼亚",
        allowed_strategies="band_amedic,band_pith,band_ioleta,band_sarkazb,band_amiya,band_weakness,band_bonus",
        init_from_candidates=(
            "runs/v8_v311_sb_leithanien/checkpoints/best.pt",
            "runs/v8_v311_sb_leithanien/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_leithanien/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_leithanien",
    ),
    FactionTrainSpec(
        wave=22,
        slug="siracusa_v8_w22",
        cn_name="叙拉古",
        allowed_strategies="band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        init_from_candidates=(
            "runs/v8_v311_sb_siracusa/checkpoints/best.pt",
            "runs/v8_v311_sb_siracusa/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_siracusa/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_siracusa",
    ),
    FactionTrainSpec(
        wave=22,
        slug="sargon_v8_w22",
        cn_name="萨尔贡",
        allowed_strategies="band_sargon,band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta",
        init_from_candidates=(
            "runs/v8_v311_sb_sargon/checkpoints/best.pt",
            "runs/v8_v311_sb_sargon/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_sargon/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_sargon",
    ),
    FactionTrainSpec(
        wave=22,
        slug="kjerag_v8_w22",
        cn_name="谢拉格",
        allowed_strategies="band_kjerag2,band_kjerag,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya,band_cannot",
        init_from_candidates=(
            "runs/v8_v311_sb_kjerag/checkpoints/best.pt",
            "runs/v8_v311_sb_kjerag/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_kjerag/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_kjerag",
    ),
    FactionTrainSpec(
        wave=22,
        slug="ursus_v8_w22",
        cn_name="乌萨斯",
        allowed_strategies="band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        init_from_candidates=(
            "runs/v8_v311_sb_ursus/checkpoints/best.pt",
            "runs/v8_v311_sb_ursus/checkpoints/best_clear.pt",
            "runs/v7_v311_sb_ursus/checkpoints/best.pt",
        ),
        ppo_updates=300,
        stage2_focus_weight=2.50,
        warm_bc_episodes=0,
        warm_bc_epochs=0,
        warm_bc_lr=6.0e-5,
        dream_bc_episodes=0,
        dream_bc_epochs=0,
        dream_bc_lr=6.0e-5,
        lr=6.0e-5,
        ent_coef_start=0.015,
        num_envs=64,
        env_workers=9,
        eval_interval=50,
        enable_tile_placement=True,
        enable_v8_obs=True,
        v8_recipe=True,
        upgrade_elite_gate=True,
        vf_warmup_updates=15,
        stack_boss_reward=True,
        exit_placement_interval=50,
        out_dir_name="runs/v8_v311_w22_ursus",
    ),
)

SPEC_BY_SLUG: dict[str, FactionTrainSpec] = {s.slug: s for s in FACTION_SPECS}
# 中文名默认指向常规主条目
SPEC_BY_CN: dict[str, FactionTrainSpec] = {}
for _s in FACTION_SPECS:
    if _s.cn_name:
        SPEC_BY_CN.setdefault(_s.cn_name, _s)

WAVES: dict[int, tuple[FactionTrainSpec, ...]] = {
    w: tuple(s for s in FACTION_SPECS if s.wave == w)
    for w in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
}


def default_out_rel_for_spec(spec: FactionTrainSpec, *, smoke: bool = False) -> str:
    base = spec.out_dir_name or f"runs/v6_6_{spec.slug}"
    return f"{base}_smoke" if smoke else base


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def _pick_override(cli_val: Any, spec_val: Any, default_val: Any) -> Any:
    """严格按 CLI 显式参数 > 阵营 Spec 定制 > 全局默认 的优先级取值。"""
    if cli_val is not None:
        return cli_val
    if spec_val is not None:
        return spec_val
    return default_val


def resolve_ppo_updates(spec: FactionTrainSpec, args: argparse.Namespace) -> int:
    if args.ppo_updates is not None:
        return int(args.ppo_updates)
    if getattr(args, "smoke", False):
        return 4
    return int(spec.ppo_updates) if spec.ppo_updates is not None else DEFAULT_PPO_UPDATES


def resolve_init_from_for_spec(spec: FactionTrainSpec, args: argparse.Namespace) -> Path:
    if args.init_from is not None:
        return _resolve_path(args.init_from)
    if spec.init_from_candidates:
        for cand in spec.init_from_candidates:
            p = _resolve_path(cand)
            if p.is_file():
                return p
        # 严格禁止静默回退到无关的旧版 DEFAULT_INIT_FROM，返回首候选让调用方立刻 FileNotFoundError 快速失败！
        return _resolve_path(spec.init_from_candidates[0])
    return _resolve_path(DEFAULT_INIT_FROM)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def select_target_specs(wave_arg: str, factions_arg: str) -> list[FactionTrainSpec]:
    if factions_arg.strip():
        picked: list[FactionTrainSpec] = []
        seen: set[str] = set()
        for tok in factions_arg.replace("，", ",").split(","):
            key = tok.strip()
            if not key:
                continue
            spec = SPEC_BY_SLUG.get(key.lower()) or SPEC_BY_CN.get(key)
            if spec is None:
                raise ValueError(
                    f"未知待训阵营 '{key}'，可选列表：{[s.slug for s in FACTION_SPECS]}"
                )
            if spec.slug not in seen:
                seen.add(spec.slug)
                picked.append(spec)
        return picked

    w = wave_arg.strip().lower()
    if w == "all":
        return list(FACTION_SPECS)
    if w == "v7_grid":
        return list(WAVES[9])
    if w == "v7_kaz_lei":
        return list(WAVES[11])
    if w == "v7_nowaste":
        return list(WAVES[14])
    if w == "v7_remaining5":
        return list(WAVES[15])
    if w == "v7_patch2801":
        return list(WAVES[16])
    if w == "v7_generalist":
        return list(WAVES[17])
    if w == "v7_stackboss":
        return list(WAVES[18])
    if w == "v7_stackboss_p2":
        return list(WAVES[19])
    if w == "v7_stackboss_v311":
        return list(WAVES[20])
    if w == "v8_stackboss_v311":
        return list(WAVES[21])
    if w == "v8_stackboss_w22":
        return list(WAVES[22])
    if w in (
        "yan_bison", "big_kjerag", "big_sargon", "kjerag_v7_grid", "sargon_v7_grid",
        "big_kazimierz", "big_kazimierz_v3", "big_leithanien", "kazimierz_v7_grid", "leithanien_v7_grid",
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
        "ursus_v8_v311", "sargon_v8_v311", "siracusa_v8_v311", "victoria_v8_v311", "leithanien_v8_v311",
        "kjerag_v8_v311", "yan_v8_v311", "kazimierz_v8_v311", "iberia_v8_v311", "aegir_v8_v311",
        "ursus_v8_w22", "sargon_v8_w22", "siracusa_v8_w22", "victoria_v8_w22", "leithanien_v8_w22",
        "kjerag_v8_w22", "yan_v8_w22", "kazimierz_v8_w22", "iberia_v8_w22", "aegir_v8_w22",
    ):
        return [SPEC_BY_SLUG[w]]
    if w in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22"):
        return list(WAVES[int(w)])
    raise ValueError(
        f"非法 --wave 参数 '{wave_arg}'，仅支持 1..22|yan_bison|big_kjerag|big_sargon|v7_grid|v7_kaz_lei|v7_nowaste|v7_remaining5|v7_patch2801|v7_generalist|v7_stackboss|v7_stackboss_p2|v7_stackboss_v311|v8_stackboss_v311|v8_stackboss_w22|*_v7_grid|*_v7_nowaste|*_v7_2801|*_v7_sb|*_v7_sb_p2|*_v7_sb_v311|*_v8_v311|*_v8_w22|freeplay_v7_zero|all"
    )


def verify_onnx_io_dims(onnx_path: Path, *, expect_v7: bool = False, expect_v8: bool = False) -> bool:
    """严格校验导出的 best.onnx 文件完好且输入/动作维度匹配（V6=879/28，V7=1227/56，V8=2119/56）。"""
    if not onnx_path.is_file():
        return False
    min_bytes = 48_000_000 if expect_v8 else (47_500_000 if expect_v7 else 40_000_000)
    if onnx_path.stat().st_size < min_bytes:
        return False
    exp_obs = 2119 if expect_v8 else (1227 if expect_v7 else 879)
    exp_act = 56 if (expect_v7 or expect_v8) else 28
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path.read_bytes(), providers=["CPUExecutionProvider"])
        inps = sess.get_inputs()
        outs = sess.get_outputs()
        if len(inps) < 2 or len(outs) < 1:
            return False
        obs_d = inps[0].shape[1] if len(inps[0].shape) >= 2 else None
        act_d = inps[1].shape[1] if len(inps[1].shape) >= 2 else None
        out_d = outs[0].shape[1] if len(outs[0].shape) >= 2 else None
        return int(obs_d) == exp_obs and int(act_d) == exp_act and int(out_d) == exp_act
    except ImportError:
        try:
            import onnx

            m = onnx.load_model(str(onnx_path), load_external_data=False)
            inps = m.graph.input
            outs = m.graph.output
            if len(inps) < 2 or len(outs) < 1:
                return False
            obs_d = inps[0].type.tensor_type.shape.dim[1].dim_value
            act_d = inps[1].type.tensor_type.shape.dim[1].dim_value
            out_d = outs[0].type.tensor_type.shape.dim[1].dim_value
            return int(obs_d) == exp_obs and int(act_d) == exp_act and int(out_d) == exp_act
        except ImportError:
            return True
        except Exception:
            return False
    except Exception:
        return False


def inspect_checkpoint_state(
    out_dir: Path,
    target_updates: int,
    *,
    expect_v7: bool = False,
    expect_v8: bool = False,
) -> tuple[str, int]:
    """
    检查当前阵营输出目录的训练状态：
      - ("done", update)    : latest.pt 已达到 target_updates 且 best.onnx 维度完好
      - ("resume", update)  : latest.pt 存在且 0 < update < target_updates（或达到轮次但缺合法 best.onnx）
      - ("fresh", 0)        : 全新热启动训练
    """
    ckpt_dir = out_dir / "checkpoints"
    latest_pt = ckpt_dir / "latest.pt"
    best_onnx = ckpt_dir / "best.onnx"
    if not latest_pt.is_file():
        return ("fresh", 0)

    try:
        import torch

        ckpt = torch.load(latest_pt, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta") or {}
        upd = int(meta.get("update", 0))
    except Exception:
        return ("fresh", 0)

    if upd >= target_updates and verify_onnx_io_dims(best_onnx, expect_v7=expect_v7, expect_v8=expect_v8):
        return ("done", upd)
    return ("resume", upd)


def ensure_best_onnx_exported(out_dir: Path, *, expect_v7: bool = False, expect_v8: bool = False) -> None:
    ckpt_dir = out_dir / "checkpoints"
    best_pt = ckpt_dir / "best.pt"
    best_onnx = ckpt_dir / "best.onnx"
    if verify_onnx_io_dims(best_onnx, expect_v7=expect_v7, expect_v8=expect_v8):
        return
    if not best_pt.is_file():
        return
    try:
        import torch
        from env import NUM_ACTIONS, OBS_DIM, V7_NUM_ACTIONS, V7_OBS_DIM, V8_NUM_ACTIONS, V8_OBS_DIM
        from model import StrongholdActorCritic

        ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta") or {}
        default_obs = V8_OBS_DIM if expect_v8 else (V7_OBS_DIM if expect_v7 else OBS_DIM)
        default_act = V8_NUM_ACTIONS if expect_v8 else (V7_NUM_ACTIONS if expect_v7 else NUM_ACTIONS)
        model = StrongholdActorCritic(
            obs_dim=int(ckpt.get("obs_dim", default_obs)),
            num_actions=int(ckpt.get("num_actions", default_act)),
            hidden_dim=int(ckpt.get("hidden_dim", 384)),
            num_blocks=int(ckpt.get("num_blocks", 4)),
            use_hl_gauss_value=bool(ckpt.get("use_hl_gauss_value", meta.get("use_hl_gauss_value", False))),
            hl_num_bins=int(ckpt.get("hl_num_bins", meta.get("hl_num_bins", 51))),
            use_aux_heads=bool(ckpt.get("use_aux_heads", meta.get("use_aux_heads", False))),
            use_simba_norm=bool(ckpt.get("use_simba_norm", meta.get("use_simba_norm", False))),
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        model.export_onnx(best_onnx)
        if not verify_onnx_io_dims(best_onnx, expect_v7=expect_v7, expect_v8=expect_v8):
            _log(f"⚠️ 补导后的 best.onnx 未通过 V7={expect_v7}/V8={expect_v8} 维度校验: {best_onnx}")
    except Exception as exc:
        _log(f"⚠️ 补导 best.onnx 失败 ({best_pt}): {exc}")


def collect_faction_summary(
    spec: FactionTrainSpec,
    out_dir: Path,
    *,
    target_updates: int,
    status: str,
    returncode: int = 0,
    elapsed_sec: float = 0.0,
) -> dict[str, Any]:
    ckpt_dir = out_dir / "checkpoints"
    best_pt = ckpt_dir / "best.pt"
    latest_pt = ckpt_dir / "latest.pt"
    best_onnx = ckpt_dir / "best.onnx"
    replay_txt = out_dir / "replay_report.txt"
    metrics_jsonl = out_dir / "logs" / "metrics.jsonl"

    teacher_clear: float | None = None
    if metrics_jsonl.is_file():
        try:
            for line in metrics_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("stage") == "teacher_baseline" and "clear_rate" in rec:
                    teacher_clear = float(rec["clear_rate"])
        except Exception:
            pass

    best_meta: dict[str, Any] = {}
    latest_update = 0
    if best_pt.is_file():
        try:
            import torch

            b_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            best_meta = b_ckpt.get("meta") or {}
        except Exception:
            pass
    if latest_pt.is_file():
        try:
            import torch

            l_ckpt = torch.load(latest_pt, map_location="cpu", weights_only=False)
            latest_update = int((l_ckpt.get("meta") or {}).get("update", 0))
        except Exception:
            pass

    ev = best_meta.get("eval") or {}
    clear_rate = float(ev["clear_rate"]) if "clear_rate" in ev else None
    delta_vs_teacher = (
        round((clear_rate - teacher_clear) * 100.0, 2)
        if (clear_rate is not None and teacher_clear is not None)
        else None
    )

    summary = {
        "wave": spec.wave,
        "slug": spec.slug,
        "faction": spec.cn_name,
        "force_strategy": spec.force_strategy,
        "force_strategy_prob": spec.force_strategy_prob if spec.force_strategy else 0.0,
        "target_updates": target_updates,
        "status": status,
        "returncode": returncode,
        "elapsed_sec": round(elapsed_sec, 1),
        "out_dir": str(out_dir),
        "best_pt": str(best_pt),
        "best_onnx": str(best_onnx),
        "best_onnx_exists": best_onnx.is_file(),
        "best_onnx_bytes": best_onnx.stat().st_size if best_onnx.is_file() else 0,
        "replay_report": str(replay_txt),
        "replay_report_exists": replay_txt.is_file(),
        "latest_update": latest_update,
        "best_stage": best_meta.get("stage"),
        "best_update": int(best_meta.get("update", 0)),
        "clear_rate": round(clear_rate, 4) if clear_rate is not None else None,
        "clear_rate_pct": round(clear_rate * 100.0, 1) if clear_rate is not None else None,
        "teacher_clear_rate_pct": round(teacher_clear * 100.0, 1) if teacher_clear is not None else None,
        "delta_vs_teacher_pct": delta_vs_teacher,
        "focus_stage2_rate_pct": round(float(ev.get("focus_stage2_rate", 0.0)) * 100.0, 1) if ev else None,
        "avg_focus_layers": round(float(ev.get("avg_focus_layers", 0.0)), 1) if ev else None,
        "avg_core_layers": round(float(ev.get("avg_core_layers", 0.0)), 1) if ev else None,
        "avg_level": round(float(ev.get("avg_level", 0.0)), 2) if ev else None,
        "avg_round": round(float(ev.get("avg_round", 0.0)), 2) if ev else None,
        "avg_hp": round(float(ev.get("avg_hp", 0.0)), 1) if ev else None,
        "avg_elites": round(float(ev.get("avg_elites", 0.0)), 2) if ev else None,
        "avg_equip_worn": round(float(ev.get("avg_equip_worn", 0.0)), 2) if ev else None,
        "avg_gold_wasted": round(float(ev.get("avg_gold_wasted", 0.0)), 2) if ev else None,
        "avg_frozen_exempt_gold": round(float(ev.get("avg_frozen_exempt_gold", 0.0)), 2) if ev else None,
        "avg_frozen_exempt_rounds": round(float(ev.get("avg_frozen_exempt_rounds", 0.0)), 2) if ev else None,
        "avg_reward": round(float(ev.get("avg_reward", 0.0)), 2) if ev else None,
        "pure_6core_rate_pct": round(float(ev.get("pure_6core_rate", 0.0)) * 100.0, 1) if ev else None,
        "dual_3core_rate_pct": round(float(ev.get("dual_3core_rate", 0.0)) * 100.0, 1) if ev else None,
        "flex_mix_rate_pct": round(float(ev.get("flex_mix_rate", 0.0)) * 100.0, 1) if ev else None,
        "defender_sealed_rate_pct": round(float(ev.get("defender_sealed_rate", 0.0)) * 100.0, 1) if ev else None,
        "ranged_high_rate_pct": round(float(ev.get("ranged_high_rate", 0.0)) * 100.0, 1) if ev else None,
        "core_3c_rates": ev.get("core_3c_rates") if ev else None,
        "core_6c_rates": ev.get("core_6c_rates") if ev else None,
        "top_strategies": ev.get("top_strategies") if ev else None,
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass
    return summary


def build_train_command(
    spec: FactionTrainSpec,
    args: argparse.Namespace,
    *,
    mode: str,
    out_dir: Path,
    init_from_path: Path,
    co_scheduled: bool = False,
) -> list[str]:
    def_rel = default_out_rel_for_spec(spec, smoke=bool(getattr(args, "smoke", False)))
    rel_out = def_rel if out_dir == (ROOT_DIR / def_rel).resolve() else str(out_dir)
    target_updates = resolve_ppo_updates(spec, args)
    s2_weight = _pick_override(args.stage2_focus_weight, spec.stage2_focus_weight, DEFAULT_STAGE2_FOCUS_WEIGHT)
    w_bc_eps = _pick_override(args.warm_bc_episodes, spec.warm_bc_episodes, DEFAULT_WARM_BC_EPISODES)
    w_bc_epc = _pick_override(args.warm_bc_epochs, spec.warm_bc_epochs, DEFAULT_WARM_BC_EPOCHS)
    w_bc_lr = _pick_override(args.warm_bc_lr, spec.warm_bc_lr, DEFAULT_WARM_BC_LR)
    d_bc_eps = _pick_override(args.dream_bc_episodes, spec.dream_bc_episodes, DEFAULT_DREAM_BC_EPISODES)
    d_bc_epc = _pick_override(args.dream_bc_epochs, spec.dream_bc_epochs, DEFAULT_DREAM_BC_EPOCHS)
    d_bc_lr = _pick_override(args.dream_bc_lr, spec.dream_bc_lr, DEFAULT_DREAM_BC_LR)
    ppo_lr = _pick_override(args.lr, spec.lr, DEFAULT_LR)
    n_envs = _pick_override(args.num_envs, spec.num_envs, DEFAULT_NUM_ENVS)
    n_workers = _pick_override(args.env_workers, spec.env_workers, DEFAULT_ENV_WORKERS)
    eval_iv = _pick_override(args.eval_interval, spec.eval_interval, DEFAULT_EVAL_INTERVAL)
    max_co_workers = 9 if spec.enable_tile_placement else 8
    if co_scheduled and n_workers > max_co_workers:
        n_workers = max_co_workers

    focus_arg = spec.slug if spec.slug in ("sargon", "yan", "kjerag", "siracusa", "kazimierz", "leithanien", "iberia", "victoria", "ursus") else spec.cn_name
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        str(ROOT_DIR / "train.py"),
        "--out-dir",
        rel_out,
    ]
    if focus_arg:
        cmd.extend(["--focus-faction", focus_arg])
    if spec.allowed_strategies:
        cmd.extend(["--allowed-strategies", spec.allowed_strategies])
    if spec.bc_episodes is not None:
        cmd.extend(["--bc-episodes", str(spec.bc_episodes)])
    if spec.bc_epochs is not None:
        cmd.extend(["--bc-epochs", str(spec.bc_epochs)])
    cmd.extend([
        "--stage2-focus-weight",
        str(s2_weight),
        "--warm-bc-episodes",
        str(w_bc_eps),
        "--warm-bc-epochs",
        str(w_bc_epc),
        "--warm-bc-lr",
        str(w_bc_lr),
        "--warm-bc-workers",
        str(args.warm_bc_workers),
        "--dream-bc-episodes",
        str(d_bc_eps),
        "--dream-bc-epochs",
        str(d_bc_epc),
        "--dream-bc-lr",
        str(d_bc_lr),
        "--ppo-updates",
        str(target_updates),
        "--lr",
        str(ppo_lr),
        "--num-envs",
        str(n_envs),
        "--env-workers",
        str(n_workers),
        "--steps-per-env",
        str(args.steps_per_env),
        "--minibatch-size",
        str(args.minibatch_size),
        "--eval-interval",
        str(eval_iv),
        "--eval-episodes",
        str(args.eval_episodes),
    ])
    if spec.warm_bc_first or getattr(args, "warm_bc_first", False):
        cmd.append("--warm-bc-first")
    d_bc_kl = _pick_override(getattr(args, "dream_bc_kl_weight", None), spec.dream_bc_kl_weight, None)
    if d_bc_kl is not None:
        cmd.extend(["--dream-bc-kl-weight", str(d_bc_kl)])
    if spec.enable_tile_placement:
        cmd.append("--enable-tile-placement")
    if spec.enable_v8_obs:
        cmd.append("--enable-v8-obs")
    if spec.v8_recipe:
        cmd.append("--v8-recipe")
    if spec.round_gae:
        cmd.append("--round-gae")
    if spec.hl_gauss_value:
        cmd.append("--hl-gauss-value")
    if spec.use_aux_heads:
        cmd.append("--use-aux-heads")
    if spec.phase_balance:
        cmd.append("--phase-balance")
    if spec.crn_group_size > 0:
        cmd.extend(["--crn-group-size", str(spec.crn_group_size)])
    if spec.boss_curriculum:
        cmd.append("--boss-curriculum")
    if spec.boss_scale_start is not None:
        cmd.extend(["--boss-scale-start", str(spec.boss_scale_start)])
    if spec.smooth_boss_reward:
        cmd.append("--smooth-boss-reward")
    if spec.sil_buffer_size > 0:
        cmd.extend(["--sil-buffer-size", str(spec.sil_buffer_size)])
    if spec.exit_placement_interval > 0:
        cmd.extend(["--exit-placement-interval", str(spec.exit_placement_interval)])
    if spec.amp_bf16:
        cmd.append("--amp-bf16")
    if spec.upgrade_elite_gate or getattr(args, "upgrade_elite_gate", False):
        cmd.append("--upgrade-elite-gate")
    vf_wu = spec.vf_warmup_updates if spec.vf_warmup_updates > 0 else int(getattr(args, "vf_warmup_updates", 0) or 0)
    if vf_wu > 0:
        cmd.extend(["--vf-warmup-updates", str(vf_wu)])
    if spec.pure_outcome_reward or getattr(args, "pure_outcome_reward", False):
        cmd.append("--pure-outcome-reward")
    if spec.stack_boss_reward or getattr(args, "stack_boss_reward", False):
        cmd.append("--stack-boss-reward")
    if spec.hidden_dim is not None:
        cmd.extend(["--hidden-dim", str(spec.hidden_dim)])
    if spec.ent_coef_start is not None:
        cmd.extend(["--ent-coef-start", str(spec.ent_coef_start)])
    if spec.anchor_ckpt and float(spec.anchor_kl_coef) > 0.0:
        cmd.extend([
            "--anchor-ckpt",
            str(_resolve_path(spec.anchor_ckpt)),
            "--anchor-kl-coef",
            str(spec.anchor_kl_coef),
            "--anchor-kl-end",
            str(spec.anchor_kl_end),
            "--anchor-early-mult",
            str(spec.anchor_early_mult),
        ])
    if spec.snapshot_interval > 0:
        cmd.extend(["--snapshot-interval", str(spec.snapshot_interval)])
    if spec.force_strategy:
        cmd.extend([
            "--force-strategy",
            spec.force_strategy,
            "--force-strategy-prob",
            str(spec.force_strategy_prob),
        ])
    if mode == "resume":
        latest_rel = f"{rel_out}/checkpoints/latest.pt"
        cmd.extend(["--resume", latest_rel])
    elif not spec.from_scratch:
        cmd.extend(["--init-from", str(init_from_path)])
    if args.smoke:
        cmd.append("--smoke")
    return cmd


def build_replay_command(spec: FactionTrainSpec, out_dir: Path, replay_episodes: int) -> list[str]:
    def_rel = default_out_rel_for_spec(spec)
    rel_out = def_rel if out_dir == (ROOT_DIR / def_rel).resolve() else str(out_dir)
    return [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        str(ROOT_DIR / "replay_match.py"),
        "--checkpoint",
        f"{rel_out}/checkpoints/best.pt",
        "--episodes",
        str(replay_episodes),
        "--out",
        f"{rel_out}/replay_report.txt",
    ]


def tail_last_line(path: Path, max_bytes: int = 8192) -> str:
    if not path.is_file():
        return "(waiting for log output...)"
    try:
        with path.open("rb") as fp:
            fp.seek(0, os.SEEK_END)
            size = fp.tell()
            fp.seek(max(0, size - max_bytes), os.SEEK_SET)
            chunk = fp.read().decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        return lines[-1] if lines else "(log empty)"
    except Exception as exc:
        return f"(log read err: {exc})"


@dataclass
class ActiveJob:
    spec: FactionTrainSpec
    target_updates: int
    out_dir: Path
    console_log: Path
    log_fp: Any
    proc: subprocess.Popen[Any]
    phase: str  # "train" | "replay"
    start_time: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="《明日方舟·卫戍协议》V6.6 / V7 分波并发训练编排脚本")
    parser.add_argument(
        "--wave",
        default="all",
        choices=[
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22",
            "yan_bison", "big_kjerag", "big_sargon", "v7_grid", "v7_kaz_lei", "v7_nowaste", "v7_remaining5", "v7_patch2801", "v7_generalist", "v7_stackboss", "v7_stackboss_p2", "v7_stackboss_v311", "v8_stackboss_v311", "v8_stackboss_w22",
            "kjerag_v7_grid", "sargon_v7_grid",
            "big_kazimierz", "big_kazimierz_v3", "big_leithanien", "kazimierz_v7_grid", "leithanien_v7_grid",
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
            "ursus_v8_v311", "sargon_v8_v311", "siracusa_v8_v311", "victoria_v8_v311", "leithanien_v8_v311",
            "kjerag_v8_v311", "yan_v8_v311", "kazimierz_v8_v311", "iberia_v8_v311", "aegir_v8_v311",
            "ursus_v8_w22", "sargon_v8_w22", "siracusa_v8_w22", "victoria_v8_w22", "leithanien_v8_w22",
            "kjerag_v8_w22", "yan_v8_w22", "kazimierz_v8_w22", "iberia_v8_w22", "aegir_v8_w22",
            "all",
        ],
        help="选择训练波次：1..22|v8_stackboss_w22|v8_stackboss_v311|*_v8_w22|*_v8_v311|v7_stackboss_v311|...|all",
    )
    parser.add_argument("--factions", default="", help="按阵营英文缩写或中文名精确指定，逗号分隔（优先级高于 --wave，如 yan_bison 或 ursus,yan_bison）")
    parser.add_argument("--max-parallel", type=int, default=2, help="最大并发训练子任务数（默认 2）")
    parser.add_argument("--ppo-updates", type=int, default=None, help="全局覆盖 Stage 2 PPO 更新总轮数（默认按各波次配置：常规 320，yan_bison 480）")
    parser.add_argument("--init-from", default=None, help=f"显式覆盖热启动基础权重路径（不传则优先按阵营候选链，否则默认 {DEFAULT_INIT_FROM}）")
    parser.add_argument("--stage2-focus-weight", type=float, default=None, help=f"显式覆盖 6核大阵专精权重（不传优先用阵营 Spec，默认 {DEFAULT_STAGE2_FOCUS_WEIGHT}）")
    parser.add_argument("--warm-bc-episodes", type=int, default=None, help=f"显式覆盖热启动规则蒸馏局数（默认 {DEFAULT_WARM_BC_EPISODES}）")
    parser.add_argument("--warm-bc-epochs", type=int, default=None, help=f"显式覆盖热启动规则蒸馏轮数（默认 {DEFAULT_WARM_BC_EPOCHS}）")
    parser.add_argument("--warm-bc-lr", type=float, default=None, help=f"显式覆盖热启动规则蒸馏学习率（默认 {DEFAULT_WARM_BC_LR}）")
    parser.add_argument("--warm-bc-workers", type=int, default=6, help="热启动规则蒸馏采样进程数")
    parser.add_argument("--dream-bc-episodes", type=int, default=None, help=f"显式覆盖定制胡局 BC 注入局数（默认 {DEFAULT_DREAM_BC_EPISODES}）")
    parser.add_argument("--dream-bc-epochs", type=int, default=None, help=f"显式覆盖定制胡局 BC 注入轮数（默认 {DEFAULT_DREAM_BC_EPOCHS}）")
    parser.add_argument("--dream-bc-lr", type=float, default=None, help=f"显式覆盖定制胡局 BC 注入学习率（默认 {DEFAULT_DREAM_BC_LR}）")
    parser.add_argument("--dream-bc-kl-weight", type=float, default=None, help="显式覆盖定制胡局 BC 同维 KL 锚定权重（优先级高于阵营默认）")
    parser.add_argument("--warm-bc-first", action="store_true", help="强制开启先 Warm-BC 后 Dream-BC 预热顺序")
    parser.add_argument("--stack-boss-reward", action="store_true", help="强制开启「极限叠层 + R14/R15 Boss 决战」奖励模式（R1–R14 锁 1 血，道中漏怪极微弱扣分）")
    parser.add_argument("--lr", type=float, default=None, help=f"显式覆盖 PPO 学习率（默认 {DEFAULT_LR}）")
    parser.add_argument("--num-envs", type=int, default=None, help=f"显式覆盖单阵营并行仿真环境数（默认 {DEFAULT_NUM_ENVS}）")
    parser.add_argument("--env-workers", type=int, default=None, help=f"显式覆盖单阵营采样工作进程数（默认 {DEFAULT_ENV_WORKERS}）")
    parser.add_argument("--steps-per-env", type=int, default=256, help="每轮每环境采样步数")
    parser.add_argument("--minibatch-size", type=int, default=1024, help="小批量大小")
    parser.add_argument("--eval-interval", type=int, default=None, help=f"显式覆盖每隔多少轮 PPO 执行固定集评测（默认 {DEFAULT_EVAL_INTERVAL}）")
    parser.add_argument("--eval-episodes", type=int, default=100, help="每次评测对局数")
    parser.add_argument("--replay-episodes", type=int, default=100, help="训练完成后 replay_match.py 对局数（默认 100）")
    parser.add_argument("--poll-interval", type=float, default=30.0, help="父进程进度轮询打印间隔秒数（默认 30s）")
    parser.add_argument("--smoke", action="store_true", help="快速冒烟测试模式")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    targets = select_target_specs(args.wave, args.factions)
    max_parallel = max(1, int(args.max_parallel))
    replay_eps = 10 if args.smoke else int(args.replay_episodes)
    co_scheduled = max_parallel >= 2 and len(targets) >= 2

    _log(
        f"🚀 V6.6 专精分波训练编排器启动 | 目标阵营={[f'{s.slug}({s.cn_name}@{resolve_ppo_updates(s, args)}轮)' for s in targets]} | "
        f"max_parallel={max_parallel}"
    )

    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    queue: list[tuple[FactionTrainSpec, str, int, Path, Path]] = []
    summaries: dict[str, dict[str, Any]] = {}

    for spec in targets:
        out_dir = (ROOT_DIR / default_out_rel_for_spec(spec, smoke=bool(args.smoke))).resolve()
        target_updates = resolve_ppo_updates(spec, args)
        init_from_path = resolve_init_from_for_spec(spec, args)
        mode, done_upd = inspect_checkpoint_state(
            out_dir,
            target_updates,
            expect_v7=spec.enable_tile_placement,
            expect_v8=(spec.enable_v8_obs or spec.v8_recipe),
        )
        if mode == "done":
            s_rec = collect_faction_summary(
                spec, out_dir, target_updates=target_updates, status="skipped_completed", returncode=0, elapsed_sec=0.0
            )
            summaries[spec.slug] = s_rec
            _log(
                f"✅ [{spec.slug}/{spec.cn_name}] 已完成 (latest={done_upd}/{target_updates}, best.onnx={s_rec['best_onnx_bytes']:,}B) | "
                f"通关率={s_rec['clear_rate_pct']}% ({s_rec['delta_vs_teacher_pct']:+}% vs 老师) | "
                f"6核={s_rec['focus_stage2_rate_pct']}% | 专精层={s_rec['avg_focus_layers']} | 均本={s_rec['avg_level']} -> 跳过重训！"
                if s_rec["delta_vs_teacher_pct"] is not None
                else f"✅ [{spec.slug}/{spec.cn_name}] 已完成 (latest={done_upd}/{target_updates}, best.onnx={s_rec['best_onnx_bytes']:,}B) | "
                f"通关率={s_rec['clear_rate_pct']}% -> 跳过重训！"
            )
            continue
        if mode == "fresh" and (not spec.from_scratch) and not init_from_path.is_file():
            raise FileNotFoundError(f"未找到 [{spec.slug}] 热启动预训练权重文件：{init_from_path}")
        queue.append((spec, mode, target_updates, out_dir, init_from_path))

    active: list[ActiveJob] = []
    last_report_ts = time.monotonic()
    overall_rc = 0

    def _launch_next() -> None:
        while queue and len(active) < max_parallel:
            spec, mode, target_updates, out_dir, init_from_path = queue.pop(0)
            out_dir.mkdir(parents=True, exist_ok=True)
            console_log = out_dir / "console.log"
            cmd = build_train_command(
                spec,
                args,
                mode=mode,
                out_dir=out_dir,
                init_from_path=init_from_path,
                co_scheduled=co_scheduled,
            )
            log_fp = console_log.open("a", encoding="utf-8", buffering=1)
            banner = (
                f"\n{'=' * 88}\n"
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] LAUNCH {spec.slug} ({spec.cn_name}) | mode={mode} | updates={target_updates} | init_from={init_from_path}\n"
                f"CMD: {' '.join(cmd)}\n"
                f"{'=' * 88}\n"
            )
            log_fp.write(banner)
            log_fp.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
            active.append(
                ActiveJob(
                    spec=spec,
                    target_updates=target_updates,
                    out_dir=out_dir,
                    console_log=console_log,
                    log_fp=log_fp,
                    proc=proc,
                    phase="train",
                    start_time=time.monotonic(),
                )
            )
            _log(
                f"▶️ 已启动 [{spec.slug}/{spec.cn_name}] (Wave {spec.wave}, mode={mode}, updates={target_updates}, pid={proc.pid}, init={init_from_path.parent.parent.name}) -> 日志: {console_log}"
            )

    try:
        _launch_next()
        while active:
            time.sleep(1.0)
            still_running: list[ActiveJob] = []
            for job in active:
                rc = job.proc.poll()
                if rc is None:
                    still_running.append(job)
                    continue

                if job.phase == "train":
                    if rc != 0:
                        job.log_fp.close()
                        overall_rc = rc
                        elapsed = time.monotonic() - job.start_time
                        s_rec = collect_faction_summary(
                            job.spec,
                            job.out_dir,
                            target_updates=job.target_updates,
                            status="train_failed",
                            returncode=rc,
                            elapsed_sec=elapsed,
                        )
                        summaries[job.spec.slug] = s_rec
                        _log(
                            f"❌ [{job.spec.slug}/{job.spec.cn_name}] 训练异常退出 (rc={rc}, 耗时 {elapsed / 60:.1f}m) | "
                            f"最后日志: {tail_last_line(job.console_log)}"
                        )
                        continue

                    ensure_best_onnx_exported(
                        job.out_dir,
                        expect_v7=job.spec.enable_tile_placement,
                        expect_v8=(job.spec.enable_v8_obs or job.spec.v8_recipe),
                    )
                    replay_cmd = build_replay_command(job.spec, job.out_dir, replay_eps)
                    job.log_fp.write(
                        f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] RUN REPLAY: {' '.join(replay_cmd)}\n"
                    )
                    job.log_fp.flush()
                    _log(
                        f"🎬 [{job.spec.slug}/{job.spec.cn_name}] PPO 训练完成！正在生成 {replay_eps} 局战术复盘报告 replay_report.txt..."
                    )
                    rep_proc = subprocess.Popen(
                        replay_cmd,
                        cwd=str(ROOT_DIR),
                        stdout=job.log_fp,
                        stderr=subprocess.STDOUT,
                        env=child_env,
                    )
                    job.proc = rep_proc
                    job.phase = "replay"
                    still_running.append(job)
                else:
                    job.log_fp.close()
                    elapsed = time.monotonic() - job.start_time
                    st = "completed" if rc == 0 else "completed_replay_warn"
                    if rc != 0:
                        _log(f"⚠️ [{job.spec.slug}/{job.spec.cn_name}] replay_match.py 返回码 rc={rc}，请检查 {job.console_log}")
                    s_rec = collect_faction_summary(
                        job.spec,
                        job.out_dir,
                        target_updates=job.target_updates,
                        status=st,
                        returncode=rc,
                        elapsed_sec=elapsed,
                    )
                    summaries[job.spec.slug] = s_rec
                    delta_txt = (
                        f"{s_rec['delta_vs_teacher_pct']:+.1f}% vs 老师"
                        if s_rec["delta_vs_teacher_pct"] is not None
                        else "vs 老师 N/A"
                    )
                    _log(
                        f"🏁 [{job.spec.slug}/{job.spec.cn_name}] 全部完成（耗时 {elapsed / 60:.1f}m）| "
                        f"最佳轮次=@{s_rec['best_update']} | 通关率={s_rec['clear_rate_pct']}% ({delta_txt}) | "
                        f"6核率={s_rec['focus_stage2_rate_pct']}% | 专精层={s_rec['avg_focus_layers']} | "
                        f"均本={s_rec['avg_level']} | 废金={s_rec['avg_gold_wasted']} | "
                        f"锁免={s_rec['avg_frozen_exempt_rounds']}次({s_rec['avg_frozen_exempt_gold']}金) | "
                        f"best.onnx={s_rec['best_onnx_bytes']:,}B"
                    )

            active = still_running
            _launch_next()

            now = time.monotonic()
            if active and (now - last_report_ts) >= max(2.0, float(args.poll_interval)):
                last_report_ts = now
                for job in active:
                    el_m = (now - job.start_time) / 60.0
                    _log(
                        f"⏱️ [{job.spec.slug}/{job.spec.cn_name} | {job.phase} | {el_m:.1f}m] {tail_last_line(job.console_log)}"
                    )
    except KeyboardInterrupt:
        _log("⚠️ 收到中断信号，正在安全终止活动子进程树...")
        for job in active:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(job.proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                else:
                    job.proc.terminate()
                    try:
                        job.proc.wait(timeout=3.0)
                    except Exception:
                        job.proc.kill()
            except Exception:
                pass
            finally:
                try:
                    job.log_fp.close()
                except Exception:
                    pass
        return 130

    ordered_results = [summaries[s.slug] for s in targets if s.slug in summaries]
    final_payload = {
        "wave": args.wave,
        "target_factions": [s.slug for s in targets],
        "ppo_updates": args.ppo_updates,
        "all_succeeded": overall_rc == 0 and all(
            r.get("best_onnx_exists") and r.get("status") in ("completed", "skipped_completed", "completed_replay_warn")
            for r in ordered_results
        ),
        "results": ordered_results,
    }
    print("=== BATCH_TRAIN_SUMMARY_JSON ===", flush=True)
    print(json.dumps(final_payload, ensure_ascii=False, indent=2), flush=True)
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
