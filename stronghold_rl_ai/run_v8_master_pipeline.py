"""
===============================================================================
《明日方舟·卫戍协议 V3_1_1》V8 全自动主控管线（run_v8_master_pipeline.py）
===============================================================================
在 Wave 20 全线完工后的 5090 上脱离 SSH 后台常驻运行，自动串联两阶段：
  - Phase A (ablation_v8):
      对「乌萨斯(W20 3%)」与「维多利亚(W20 39%)」跑 3 组严格同种子消融
      (arm0_baseline vs arm2_p1_full vs arm3_p2_v8full，各 150 轮，100 局满血深渊评测)，
      生成 runs/v8_ablation/ablation_report.md 实证对比报表；
  - Phase B (wave21_v8_10factions):
      无缝接力启动 batch_train_factions.py --wave v8_stackboss_v311 --max-parallel 2，
      从 Wave 20 best.pt 零破坏热迁移训练全部 10 阵营 V8 96-Token 模型，
      输出至 runs/v8_v311_sb_<slug>/checkpoints/{best,best_clear}.onnx（绝不覆盖线上模型）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _run_stage(cmd: list[str], *, log_fp: Any, env: dict[str, str], label: str) -> tuple[int, float]:
    banner = f"\n{'=' * 88}\n[{_now()}] START STAGE: {label}\nCMD: {' '.join(cmd)}\n{'=' * 88}\n"
    print(banner, flush=True)
    log_fp.write(banner)
    log_fp.flush()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=env,
    )
    rc = proc.wait()
    elapsed = time.perf_counter() - t0
    tail = f"\n[{_now()}] END STAGE: {label} | rc={rc} | elapsed={elapsed / 60.0:.2f}m\n"
    print(tail, flush=True)
    log_fp.write(tail)
    log_fp.flush()
    return rc, elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V8 全自动主控管线（Phase A 消融 -> Phase B Wave 21 十阵营）")
    parser.add_argument("--status-path", default="runs/v8_master_status.json", help="状态 JSON 路径")
    parser.add_argument("--log-path", default="runs/v8_master.log", help="主控总日志路径")
    parser.add_argument("--skip-ablation", action="store_true", help="跳过 Phase A 消融，直接开跑 Wave 21")
    parser.add_argument("--ablation-factions", default="乌萨斯,维多利亚", help="Phase A 消融阵营")
    parser.add_argument("--ablation-arms", default="arm0_baseline,arm2_p1_full,arm3_p2_v8full", help="Phase A 消融实验组")
    parser.add_argument("--ablation-updates", type=int, default=150, help="Phase A 每组 PPO 轮数（默认 150）")
    parser.add_argument("--ablation-eval-interval", type=int, default=25, help="Phase A 评测间隔（默认 25）")
    parser.add_argument("--ablation-workers", type=int, default=12, help="Phase A 采样工作进程数（默认 12）")
    parser.add_argument("--max-parallel", type=int, default=2, help="Phase B Wave 21 最大并发数（默认 2）")
    parser.add_argument("--wave21-updates", type=int, default=None, help="覆盖 Wave 21 每阵营 PPO 轮数（默认 500）")
    args = parser.parse_args(argv)

    status_path = (ROOT_DIR / args.status_path).resolve()
    log_path = (ROOT_DIR / args.log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    status: dict[str, Any] = {
        "state": "running",
        "pid": os.getpid(),
        "started_at": _now(),
        "current_stage": "init",
        "auto_deploy_improved": False,
        "stages": [],
    }
    _write_status(status_path, status)

    overall_rc = 0
    with log_path.open("a", encoding="utf-8", buffering=1) as log_fp:
        # Phase A: 3 组同种子实证消融（乌萨斯 + 维多利亚）
        if not args.skip_ablation:
            status["current_stage"] = "ablation_v8"
            _write_status(status_path, status)
            ablation_cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                str(ROOT_DIR / "run_v8_ablation_5090.py"),
                "--factions",
                args.ablation_factions,
                "--arms",
                args.ablation_arms,
                "--ppo-updates",
                str(args.ablation_updates),
                "--eval-interval",
                str(args.ablation_eval_interval),
                "--eval-episodes",
                "100",
                "--env-workers",
                str(args.ablation_workers),
            ]
            rc_a, el_a = _run_stage(ablation_cmd, log_fp=log_fp, env=child_env, label="ablation_v8")
            status["stages"].append({
                "name": "ablation_v8",
                "status": "done" if rc_a == 0 else "failed",
                "rc": rc_a,
                "elapsed_sec": round(el_a, 1),
                "finished_at": _now(),
                "report_path": str((ROOT_DIR / "runs/v8_ablation/ablation_report.md").resolve()),
            })
            _write_status(status_path, status)
            if rc_a != 0:
                overall_rc = rc_a

        # Phase B: Wave 21 全 10 阵营 V8 96-Token 并发训练（仅在 Phase A 成功或跳过时继续）
        if overall_rc == 0:
            status["current_stage"] = "wave21_v8_10factions"
            _write_status(status_path, status)
            w21_cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                str(ROOT_DIR / "batch_train_factions.py"),
                "--wave",
                "v8_stackboss_v311",
                "--max-parallel",
                str(args.max_parallel),
                "--eval-episodes",
                "100",
                "--replay-episodes",
                "100",
            ]
            if args.wave21_updates is not None:
                w21_cmd.extend(["--ppo-updates", str(args.wave21_updates)])
            rc_b, el_b = _run_stage(w21_cmd, log_fp=log_fp, env=child_env, label="wave21_v8_10factions")
            status["stages"].append({
                "name": "wave21_v8_10factions",
                "status": "done" if rc_b == 0 else "failed",
                "rc": rc_b,
                "elapsed_sec": round(el_b, 1),
                "finished_at": _now(),
            })
            if rc_b != 0:
                overall_rc = rc_b

    status["state"] = "completed" if overall_rc == 0 else "failed"
    status["current_stage"] = "done" if overall_rc == 0 else "failed"
    status["finished_at"] = _now()
    status["returncode"] = overall_rc
    _write_status(status_path, status)
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
