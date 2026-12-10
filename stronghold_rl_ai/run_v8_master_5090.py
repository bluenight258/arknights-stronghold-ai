"""
===============================================================================
《明日方舟·卫戍协议 V3_1_1》V8 次世代训练总控管线（run_v8_master_5090.py）
===============================================================================
自动串联执行：
  - Phase A: 4 组同种子 A/B 消融验证（默认 乌萨斯 200 轮，同从 Wave 20 best.pt 热启动，
             量化对比 V7 基线 vs P1 信用/HL-Gauss vs P1 课程/CRN/SIL vs P2 V8 96-Token/ExIt）
  - Phase B: Wave 21（v8_stackboss_v311）全部 10 阵营 V8 全实体 96-Token 双并发大练兵
             （自动断点续训，从 Wave 20 best.pt 零破坏热迁移，全部带 100 局满血深渊评测与复盘）

实时状态写入：runs/v8_master_status.json 与 runs/v8_master.log。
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


def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _write_status(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def _run_stage(
    name: str,
    cmd: list[str],
    log_fp: Any,
    child_env: dict[str, str],
) -> tuple[int, float]:
    t0 = time.perf_counter()
    banner = (
        f"\n{'=' * 92}\n"
        f"[{_now_str()}] START STAGE: {name}\n"
        f"CMD: {' '.join(cmd)}\n"
        f"{'=' * 92}\n"
    )
    print(banner, end="", flush=True)
    log_fp.write(banner)
    log_fp.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=child_env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
        log_fp.flush()
    rc = proc.wait()
    elapsed = time.perf_counter() - t0
    footer = f"[{_now_str()}] END STAGE: {name} | rc={rc} | elapsed={elapsed / 60.0:.2f}m\n"
    print(footer, end="", flush=True)
    log_fp.write(footer)
    log_fp.flush()
    return rc, elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V8 次世代训练总控管线（Phase A 消融 -> Phase B Wave 21 十阵营）")
    parser.add_argument("--ablation-factions", default="乌萨斯", help="Phase A 消融测试阵营，逗号分隔（默认 乌萨斯）")
    parser.add_argument("--ablation-updates", type=int, default=200, help="Phase A 每臂 PPO 轮数（默认 200）")
    parser.add_argument("--ablation-eval-interval", type=int, default=25, help="Phase A 评测间隔（默认 25）")
    parser.add_argument("--skip-ablation", action="store_true", help="跳过 Phase A 消融，直冲 Phase B Wave 21")
    parser.add_argument("--skip-wave21", action="store_true", help="仅运行 Phase A 消融")
    parser.add_argument("--wave21-updates", type=int, default=500, help="Phase B Wave 21 每阵营 PPO 轮数（默认 500）")
    parser.add_argument("--max-parallel", type=int, default=2, help="Wave 21 最大并发数（默认 2）")
    parser.add_argument("--eval-episodes", type=int, default=100, help="固定集评测局数（默认 100）")
    parser.add_argument("--replay-episodes", type=int, default=100, help="训练后复盘局数（默认 100）")
    args = parser.parse_args(argv)

    runs_dir = ROOT_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / "v8_master.log"
    status_path = runs_dir / "v8_master_status.json"

    child_env = dict(os.environ)
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    status: dict[str, Any] = {
        "state": "running",
        "pid": os.getpid(),
        "started_at": _now_str(),
        "current_stage": "init",
        "args": vars(args),
        "stages": [],
    }
    _write_status(status_path, status)

    overall_rc = 0
    with log_path.open("a", encoding="utf-8", buffering=1) as log_fp:
        # Phase A: 4 组同种子 A/B 消融验证
        if not args.skip_ablation:
            status["current_stage"] = "phase_a_ablation"
            _write_status(status_path, status)
            abl_cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                str(ROOT_DIR / "run_v8_ablation_5090.py"),
                "--factions",
                args.ablation_factions,
                "--out-root",
                str(runs_dir / "v8_ablation"),
                "--ppo-updates",
                str(args.ablation_updates),
                "--num-envs",
                "64",
                "--env-workers",
                "12",
                "--eval-interval",
                str(args.ablation_eval_interval),
                "--eval-episodes",
                str(args.eval_episodes),
            ]
            rc, elapsed = _run_stage("phase_a_ablation", abl_cmd, log_fp, child_env)
            status["stages"].append({
                "name": "phase_a_ablation",
                "status": "done" if rc == 0 else "failed",
                "rc": rc,
                "elapsed_sec": round(elapsed, 1),
                "finished_at": _now_str(),
            })
            _write_status(status_path, status)
            if rc != 0:
                overall_rc = rc

        # Phase B: Wave 21 全部 10 阵营 V8 训练（即使 Phase A 某臂异常也不阻断主线，除非手动中断）
        if not args.skip_wave21:
            status["current_stage"] = "phase_b_wave21"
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
                "--ppo-updates",
                str(args.wave21_updates),
                "--eval-episodes",
                str(args.eval_episodes),
                "--replay-episodes",
                str(args.replay_episodes),
            ]
            rc, elapsed = _run_stage("phase_b_wave21", w21_cmd, log_fp, child_env)
            status["stages"].append({
                "name": "phase_b_wave21",
                "status": "done" if rc == 0 else "failed",
                "rc": rc,
                "elapsed_sec": round(elapsed, 1),
                "finished_at": _now_str(),
            })
            if rc != 0:
                overall_rc = rc

    status["state"] = "completed" if overall_rc == 0 else "completed_with_errors"
    status["current_stage"] = "done"
    status["finished_at"] = _now_str()
    status["overall_rc"] = overall_rc
    _write_status(status_path, status)
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
