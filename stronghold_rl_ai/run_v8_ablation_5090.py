"""
===============================================================================
《明日方舟·卫戍协议 V3_1_1》V8 下一代训练体系 4 组同种子 A/B 消融实验脚本
（stronghold_rl_ai/run_v8_ablation_5090.py）
===============================================================================
待 RTX 5090 上 Wave 20 全部完成后手动启动（切勿与 Wave 20 并发抢显存！）：
  python -X utf8 stronghold_rl_ai/run_v8_ablation_5090.py --factions 乌萨斯,维多利亚 --ppo-updates 250

4 组严格同种子消融对照（全部从同一 V7 best.pt 热启动，100 局满血深渊固定集评测）：
  - arm0_baseline : 原版 V7 (1227/56) + Step-GAE + MSE Value Clip + 批量评测（纯基线）
  - arm1_p1_credit: + Round-GAE + 无偏 Symlog HL-Gauss + Phase-Balance + 辅助头 + BF16
  - arm2_p1_full  : arm1 + 自适应 Boss 课程 + 平滑凸 Boss 奖 + CRN 同种子分组(4) + SIL 精英回放(128)
  - arm3_p2_v8full: arm2 + V8 全实体 96-Token (2119/56) 热迁移 + ExIt 前瞻摆位蒸馏(每50轮)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent

FACTION_PRESETS: dict[str, dict[str, Any]] = {
    "乌萨斯": {
        "slug": "ursus",
        "allowed_strategies": "band_ioleta,band_amiya,band_amedic,band_weakness,band_bonus,band_pith,band_cannot",
        "init_candidates": (
            "runs/v7_v311_sb_ursus/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_ursus/checkpoints/best.pt",
            "runs/v7_2801_sb_ursus/checkpoints/best.pt",
        ),
    },
    "维多利亚": {
        "slug": "victoria",
        "allowed_strategies": "band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
        "init_candidates": (
            "runs/v7_v311_sb_victoria/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_victoria/checkpoints/best.pt",
            "runs/v7_2801_sb_victoria/checkpoints/best.pt",
        ),
    },
    "萨尔贡": {
        "slug": "sargon",
        "allowed_strategies": "band_sargon,band_pith,band_bonus,band_weakness,band_amedic,band_amiya,band_ioleta",
        "init_candidates": (
            "runs/v7_v311_sb_sargon/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_sargon/checkpoints/best.pt",
        ),
    },
    "叙拉古": {
        "slug": "siracusa",
        "allowed_strategies": "band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
        "init_candidates": (
            "runs/v7_v311_sb_siracusa/checkpoints/best.pt",
            "runs/v7_2801_sb_p2_siracusa/checkpoints/best.pt",
        ),
    },
}


@dataclass(frozen=True)
class AblationArm:
    name: str
    desc: str
    extra_flags: tuple[str, ...]


ABLATION_ARMS: tuple[AblationArm, ...] = (
    AblationArm(
        name="arm0_baseline",
        desc="V7 基线（Step-GAE + MSE Clip + 批量评测）",
        extra_flags=("--enable-tile-placement", "--amp-bf16"),
    ),
    AblationArm(
        name="arm1_p1_credit",
        desc="P1 信用+Critic（Round-GAE + 无偏 HL-Gauss + Phase-Balance + 辅助头）",
        extra_flags=(
            "--enable-tile-placement",
            "--round-gae",
            "--hl-gauss-value",
            "--no-value-clip",
            "--use-aux-heads",
            "--phase-balance",
            "--amp-bf16",
        ),
    ),
    AblationArm(
        name="arm2_p1_full",
        desc="P1 全量（arm1 + 自适应 Boss 课程 + 平滑奖 + CRN4 + SIL128）",
        extra_flags=(
            "--enable-tile-placement",
            "--round-gae",
            "--hl-gauss-value",
            "--no-value-clip",
            "--use-aux-heads",
            "--phase-balance",
            "--boss-curriculum",
            "--smooth-boss-reward",
            "--crn-group-size",
            "4",
            "--sil-buffer-size",
            "128",
            "--amp-bf16",
        ),
    ),
    AblationArm(
        name="arm3_p2_v8full",
        desc="P2 全量（V8 全实体 96-Token 2119/56 + v8-recipe + ExIt 摆位蒸馏）",
        extra_flags=(
            "--v8-recipe",
            "--exit-placement-interval",
            "50",
        ),
    ),
)


def resolve_init_ckpt(faction: str, override: str | None = None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_absolute() else (ROOT_DIR / p).resolve()
    preset = FACTION_PRESETS.get(faction)
    if not preset:
        return None
    for cand in preset["init_candidates"]:
        p = (ROOT_DIR / cand).resolve()
        if p.is_file():
            return p
    return None


def build_arm_command(
    *,
    faction: str,
    arm: AblationArm,
    out_dir: Path,
    init_ckpt: Path | None,
    ppo_updates: int,
    num_envs: int,
    env_workers: int,
    eval_interval: int,
    eval_episodes: int,
    lr: float,
    smoke: bool,
    seed: int = 0,
) -> list[str]:
    preset = FACTION_PRESETS[faction]
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        str(ROOT_DIR / "train.py"),
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        "--focus-faction",
        faction,
        "--allowed-strategies",
        preset["allowed_strategies"],
        "--stack-boss-reward",
        "--upgrade-elite-gate",
        "--stage2-focus-weight",
        "2.50",
        "--vf-warmup-updates",
        "15",
        "--warm-bc-episodes",
        "0",
        "--dream-bc-episodes",
        "0",
        "--bc-episodes",
        "0",
        "--bc-epochs",
        "0",
        "--ppo-updates",
        str(ppo_updates),
        "--lr",
        str(lr),
        "--num-envs",
        str(num_envs),
        "--env-workers",
        str(env_workers),
        "--eval-interval",
        str(eval_interval),
        "--eval-episodes",
        str(eval_episodes),
    ]
    cmd.extend(arm.extra_flags)
    if init_ckpt is not None:
        cmd.extend(["--init-from", str(init_ckpt)])
    if smoke:
        cmd.append("--smoke")
    return cmd


def parse_metrics_summary(out_dir: Path) -> dict[str, Any]:
    mpath = out_dir / "logs" / "metrics.jsonl"
    if not mpath.is_file():
        return {"status": "missing"}
    evals: list[dict[str, Any]] = []
    train_sps: list[float] = []
    for line in mpath.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("stage") in ("ppo_eval", "init_eval"):
            evals.append(rec)
        elif rec.get("stage") == "ppo_train" and "sps" in rec:
            train_sps.append(float(rec["sps"]))
    if not evals:
        return {"status": "no_eval"}
    best_ev = max(evals, key=lambda r: (float(r.get("clear_rate", 0.0)), float(r.get("r15_boss_dmg_ratio", 0.0))))
    last_ev = evals[-1]
    return {
        "status": "ok",
        "peak_clear_pct": round(100.0 * float(best_ev.get("clear_rate", 0.0)), 1),
        "peak_update": int(best_ev.get("update", 0)),
        "peak_r15_dmg_pct": round(100.0 * float(best_ev.get("r15_boss_dmg_ratio", 0.0)), 1),
        "last_clear_pct": round(100.0 * float(last_ev.get("clear_rate", 0.0)), 1),
        "last_r15_dmg_pct": round(100.0 * float(last_ev.get("r15_boss_dmg_ratio", 0.0)), 1),
        "last_focus_layers": round(float(last_ev.get("avg_focus_layers", 0.0)), 1),
        "avg_sps": round(sum(train_sps) / max(1, len(train_sps)), 1) if train_sps else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V8 次世代训练架构 4 组同种子 A/B 消融实验脚本")
    parser.add_argument("--seed", type=int, default=0, help="所有消融组共享的随机种子")
    parser.add_argument("--factions", default="乌萨斯,维多利亚", help="消融测试阵营列表，逗号分隔（默认 乌萨斯,维多利亚）")
    parser.add_argument("--arms", default="all", help="运行哪几组消融：all 或逗号分隔 arm 名称")
    parser.add_argument("--out-root", default=str(ROOT_DIR / "runs" / "v8_ablation"), help="消融输出根目录")
    parser.add_argument("--init-from", default=None, help="显式指定热启动源 checkpoint（不传则自动查找 Wave 20/19 best.pt）")
    parser.add_argument("--ppo-updates", type=int, default=250, help="每组 PPO 轮数（默认 250）")
    parser.add_argument("--num-envs", type=int, default=64, help="并行环境数（默认 64）")
    parser.add_argument("--env-workers", type=int, default=12, help="多核采样进程数（默认 12）")
    parser.add_argument("--eval-interval", type=int, default=25, help="固定集评测间隔（默认 25）")
    parser.add_argument("--eval-episodes", type=int, default=100, help="评测对局数（默认 100）")
    parser.add_argument("--lr", type=float, default=8.0e-5, help="学习率（默认 8e-5）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印所有命令不实际运行")
    parser.add_argument("--smoke", action="store_true", help="冒烟验证模式")
    args = parser.parse_args(argv)

    factions = list(dict.fromkeys(f.strip() for f in args.factions.replace("，", ",").split(",") if f.strip()))
    if not factions or not 0 <= args.seed < 2**32:
        parser.error("请指定阵营，并使用 0 到 4294967295 的种子")
    for fac in factions:
        if fac not in FACTION_PRESETS:
            raise ValueError(f"暂未预设阵营「{fac}」，可选：{list(FACTION_PRESETS.keys())}")

    if args.arms.strip().lower() == "all":
        arms = list(ABLATION_ARMS)
    else:
        wanted = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [a for a in ABLATION_ARMS if a.name in wanted]
        if not arms or len(arms) != len(wanted):
            raise ValueError(f"未匹配到消融组：{args.arms}，可选：{[a.name for a in ABLATION_ARMS]}")

    out_root = Path(args.out_root).resolve()
    initial = {fac: resolve_init_ckpt(fac, args.init_from) for fac in factions}
    if not args.dry_run:
        for fac, path in initial.items():
            if (path is None and not args.smoke) or (path is not None and not path.is_file()):
                raise FileNotFoundError(f"缺少 {fac} 热启动权重，请指定 --init-from 或使用 --smoke")
        out_root.mkdir(parents=True, exist_ok=True)
        run_root = Path(tempfile.mkdtemp(prefix=f"run_{args.seed}_", dir=out_root))
    else:
        run_root = out_root / "dry_run"
    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONHASHSEED"] = str(args.seed)
    child_env["PYTHONIOENCODING"] = "utf-8"

    rows: list[dict[str, Any]] = []
    for fac in factions:
        slug = FACTION_PRESETS[fac]["slug"]
        init_ckpt = initial[fac]
        for arm in arms:
            run_dir = run_root / f"{slug}_{arm.name}"
            cmd = build_arm_command(
                faction=fac,
                arm=arm,
                out_dir=run_dir,
                init_ckpt=init_ckpt,
                ppo_updates=args.ppo_updates,
                num_envs=args.num_envs,
                env_workers=args.env_workers,
                eval_interval=args.eval_interval,
                eval_episodes=args.eval_episodes,
                lr=args.lr,
                smoke=args.smoke,
                seed=args.seed,
            )
            print(f"\n[{fac} | {arm.name}] {arm.desc}", flush=True)
            print(f"  CMD: {' '.join(cmd)}", flush=True)
            if args.dry_run:
                continue
            run_dir.mkdir(parents=True, exist_ok=False)
            t0 = time.perf_counter()
            with (run_dir / "console.log").open("a", encoding="utf-8", buffering=1) as fp:
                rc = subprocess.call(cmd, cwd=str(ROOT_DIR), stdout=fp, stderr=subprocess.STDOUT, env=child_env)
            elapsed_m = round((time.perf_counter() - t0) / 60.0, 2)
            try:
                stat = {"status": "failed"} if rc else parse_metrics_summary(run_dir)
            except (ValueError, TypeError, OSError) as exc:
                stat = {"status": "invalid_metrics", "error": str(exc)}
            row = {"faction": fac, "arm": arm.name, "desc": arm.desc, "rc": rc, "elapsed_min": elapsed_m, **stat}
            row.update(seed=args.seed, run_dir=str(run_dir), init_from=str(init_ckpt) if init_ckpt else None)
            rows.append(row)
            print(f"  DONE rc={rc} ({elapsed_m}m) -> {stat}", flush=True)

    if not args.dry_run and rows:
        md_lines = [
            "# V8 下一代训练体系 4 组同种子 A/B 消融报告",
            "",
            f"随机种子 {args.seed}，批次 {run_root.name}",
            "",
            "| 阵营 | 实验组 | 状态 | 峰值通关率 | 峰值轮次 | 峰值 R15 削血 | 末轮通关率 | 末轮专精层 | 均速 (SPS) | 耗时 (m) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['faction']} | {r['arm']} | {r['status']} | {r.get('peak_clear_pct', '-')}% | @{r.get('peak_update', '-')} | "
                f"{r.get('peak_r15_dmg_pct', '-')}% | {r.get('last_clear_pct', '-')}% | {r.get('last_focus_layers', '-')} | "
                f"{r.get('avg_sps', '-')} | {r.get('elapsed_min', '-')} |"
            )
        report_md = out_root / "ablation_report.md"
        report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        (out_root / "ablation_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[已生成消融对比报告] {report_md}", flush=True)
    return int(any(r["rc"] != 0 or r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
