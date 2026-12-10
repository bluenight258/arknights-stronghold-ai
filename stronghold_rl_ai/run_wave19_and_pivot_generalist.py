"""
===============================================================================
Wave 19 晋升修复十阵营重训 + Pivot 接力评测 + 全能通才混合蒸馏 全自动流水线
===============================================================================
执行顺序（全程支持断点续跑，绝不覆写任何 Wave 18 历史 runs/* 目录）：
  阶段 0 (baseline_hybrid) : 在修复后的 min(6, level + 1) 晋升规则下，运行 100 局全随机 5 Ban
                             对比评测：rule vs pivot_rule vs hybrid(->Wave 18)
  阶段 1 (wave19_retrain)  : 调用 batch_train_factions.py --wave v7_stackboss_p2 --max-parallel 2
                             将 10 个 4 人叠层专精模型从 Wave 18 best.pt 热启动重训至
                             全新目录 runs/v7_2801_sb_p2_<slug>/（已完成自动跳过、中断自动续跑）
  阶段 2 (compare_w18_w19) : 在同一修复后环境与固定种子下，逐阵营公平对比 Wave 18 vs Wave 19，
                             并将通过 V7 维度校验的 Wave 19 best.onnx 暂存至
                             runs/wave19_pipeline/staged_coop_onnx/<slug>_v7_sb.onnx
                             （仅当显式传入 --auto-deploy-improved 时，才按阵营把不退步的模型
                             同步覆盖到 stronghold_maa/models/coop/）
  阶段 3 (w19_hybrid_eval) : 运行 100 局同种子全随机 5 Ban 对比：hybrid(->Wave 19)
  阶段 4 (pivot_generalist): 调用 distill_pivot_generalist.py（--teacher-source w19）
                             采集全随机 5 Ban 混合教师轨迹（先升后碰/拿核/留对子加权硬 CE +
                             Wave 19 十专精软 KL/CE + 护栏拦截步安全硬 CE），蒸馏 hidden_dim=512
                             通才底座，并可选自动衔接 Stage 2 PPO 微调至
                             runs/v7_pivot_generalist_w19/
  阶段 5 (write_report)    : 汇总写入 runs/wave19_pivot_report.md 与 pipeline_status.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from batch_train_factions import WAVES, verify_onnx_io_dims  # noqa: E402

# 10 大核心阵营 slug 与中文名映射（保持与 Wave 18 / 19 顺序一致）
COOP_FACTIONS: tuple[tuple[str, str], ...] = (
    ("ursus", "乌萨斯"),
    ("sargon", "萨尔贡"),
    ("siracusa", "叙拉古"),
    ("victoria", "维多利亚"),
    ("leithanien", "莱塔尼亚"),
    ("kjerag", "谢拉格"),
    ("yan", "炎"),
    ("kazimierz", "卡西米尔"),
    ("iberia", "伊比利亚"),
    ("aegir", "阿戈尔"),
)


def _now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_now_str()}] {msg}", flush=True)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_step_subprocess(
    cmd: list[str],
    *,
    stage_name: str,
    log_path: Path | None = None,
) -> tuple[int, float]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    _log(f"▶️ [{stage_name}] 启动命令: {' '.join(cmd)}")
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as fp:
            fp.write(f"\n{'=' * 88}\n[{_now_str()}] STAGE={stage_name}\nCMD: {' '.join(cmd)}\n{'=' * 88}\n")
            fp.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                fp.write(line)
                print(line, end="", flush=True)
            rc = int(proc.wait())
    else:
        proc_r = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            stdin=subprocess.DEVNULL,
            env=env,
            check=False,
        )
        rc = int(proc_r.returncode)
    elapsed = round(time.perf_counter() - t0, 1)
    if rc == 0:
        _log(f"✅ [{stage_name}] 完成（rc=0，耗时 {elapsed / 60.0:.1f} min）")
    else:
        _log(f"❌ [{stage_name}] 异常退出（rc={rc}，耗时 {elapsed / 60.0:.1f} min）")
    return rc, elapsed


def _eval_w18_vs_w19_per_faction(
    *,
    data_dir: Path,
    out_json: Path,
    episodes: int,
    seed_base: int,
    device_str: str,
    w19_smoke_suffix: bool = False,
) -> dict[str, Any]:
    """在修复后的 min(6, level + 1) 环境下，用完全一致的种子公平对比 Wave 18 与 Wave 19。"""
    import torch
    from distill_teachers import _load_v7_model
    from train import evaluate_model

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    w19_specs = {s.cn_name: s for s in WAVES[19]}
    rows: list[dict[str, Any]] = []
    for slug, cn_name in COOP_FACTIONS:
        spec = w19_specs[cn_name]
        w18_dir = ROOT_DIR / f"runs/v7_2801_sb_{slug}"
        w19_dir = ROOT_DIR / (f"runs/v7_2801_sb_p2_{slug}_smoke" if w19_smoke_suffix else f"runs/v7_2801_sb_p2_{slug}")
        w18_pt = w18_dir / "checkpoints/best.pt"
        w19_pt = w19_dir / "checkpoints/best.pt"
        w19_onnx = w19_dir / "checkpoints/best.onnx"
        w18_hist = _read_json_if_exists(w18_dir / "summary.json") or {}
        w19_sum = _read_json_if_exists(w19_dir / "summary.json") or {}

        allowed = tuple(tok.strip() for tok in spec.allowed_strategies.split(",") if tok.strip())
        eval_kwargs = dict(
            device=device,
            data_dir=data_dir,
            num_episodes=episodes,
            seed_base=seed_base,
            focus_faction=cn_name,
            allowed_strategies=allowed,
            stage2_focus_weight=float(spec.stage2_focus_weight or 2.5),
            enable_tile_placement=True,
            force_strategy=spec.force_strategy,
            force_strategy_prob=float(spec.force_strategy_prob or 0.0),
            upgrade_elite_gate=bool(spec.upgrade_elite_gate),
            stack_boss_reward=True,
        )

        row: dict[str, Any] = {
            "slug": slug,
            "faction": cn_name,
            "w18_hist_clear_pct": w18_hist.get("clear_rate_pct"),
            "w18_hist_layers": w18_hist.get("avg_focus_layers"),
            "w19_best_update": w19_sum.get("best_update"),
            "w19_onnx_valid": verify_onnx_io_dims(w19_onnx, expect_v7=True),
            "w19_onnx_bytes": w19_onnx.stat().st_size if w19_onnx.is_file() else 0,
            "w19_pt_exists": w19_pt.is_file(),
        }

        if w18_pt.is_file():
            m18 = _load_v7_model(w18_pt, device)
            s18 = evaluate_model(m18, **eval_kwargs)
            row["w18_fixed_clear_pct"] = round(float(s18.clear_rate) * 100.0, 1)
            row["w18_fixed_stage2_pct"] = round(float(s18.focus_stage2_rate) * 100.0, 1)
            row["w18_fixed_layers"] = round(float(s18.avg_focus_layers), 1)
            row["w18_fixed_level"] = round(float(s18.avg_level), 2)
            del m18
        if w19_pt.is_file():
            m19 = _load_v7_model(w19_pt, device)
            s19 = evaluate_model(m19, **eval_kwargs)
            row["w19_fixed_clear_pct"] = round(float(s19.clear_rate) * 100.0, 1)
            row["w19_fixed_stage2_pct"] = round(float(s19.focus_stage2_rate) * 100.0, 1)
            row["w19_fixed_layers"] = round(float(s19.avg_focus_layers), 1)
            row["w19_fixed_level"] = round(float(s19.avg_level), 2)
            del m19
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if "w18_fixed_clear_pct" in row and "w19_fixed_clear_pct" in row:
            row["delta_clear_pct"] = round(row["w19_fixed_clear_pct"] - row["w18_fixed_clear_pct"], 1)
            row["delta_layers"] = round(row["w19_fixed_layers"] - row["w18_fixed_layers"], 1)
            row["improved_or_equal"] = bool(row["w19_fixed_clear_pct"] >= row["w18_fixed_clear_pct"])
        else:
            row["delta_clear_pct"] = None
            row["delta_layers"] = None
            row["improved_or_equal"] = False

        _log(
            f"📊 [{cn_name}/{slug}] 同环境({episodes}局) W18={row.get('w18_fixed_clear_pct')}% (层 {row.get('w18_fixed_layers')}) "
            f"-> W19={row.get('w19_fixed_clear_pct')}% (层 {row.get('w19_fixed_layers')}) | "
            f"Δ通关={row.get('delta_clear_pct')}% | onnx_ok={row['w19_onnx_valid']}"
        )
        rows.append(row)

    w18_vals = [r["w18_fixed_clear_pct"] for r in rows if r.get("w18_fixed_clear_pct") is not None]
    w19_vals = [r["w19_fixed_clear_pct"] for r in rows if r.get("w19_fixed_clear_pct") is not None]
    w18_lay = [r["w18_fixed_layers"] for r in rows if r.get("w18_fixed_layers") is not None]
    w19_lay = [r["w19_fixed_layers"] for r in rows if r.get("w19_fixed_layers") is not None]
    payload = {
        "episodes": episodes,
        "seed_base": seed_base,
        "generated_at": _now_str(),
        "avg_w18_fixed_clear_pct": round(sum(w18_vals) / len(w18_vals), 2) if w18_vals else None,
        "avg_w19_fixed_clear_pct": round(sum(w19_vals) / len(w19_vals), 2) if w19_vals else None,
        "avg_w18_fixed_layers": round(sum(w18_lay) / len(w18_lay), 1) if w18_lay else None,
        "avg_w19_fixed_layers": round(sum(w19_lay) / len(w19_lay), 1) if w19_lay else None,
        "rows": rows,
    }
    _write_json_atomic(out_json, payload)
    return payload


def _stage_and_optionally_deploy_onnx(
    *,
    stage_dir: Path,
    compare_payload: dict[str, Any] | None,
    auto_deploy_improved: bool,
    maa_coop_dir: Path,
    w19_smoke_suffix: bool = False,
) -> dict[str, Any]:
    """将通过 V7 维度校验的 Wave 19 best.onnx 暂存并计算 SHA256；仅按开关部署不退步阵营。"""
    stage_dir.mkdir(parents=True, exist_ok=True)
    cmp_by_slug = {r["slug"]: r for r in (compare_payload or {}).get("rows", [])}
    staged: list[dict[str, Any]] = []
    deployed: list[str] = []

    for slug, cn_name in COOP_FACTIONS:
        src = ROOT_DIR / (
            f"runs/v7_2801_sb_p2_{slug}_smoke/checkpoints/best.onnx"
            if w19_smoke_suffix
            else f"runs/v7_2801_sb_p2_{slug}/checkpoints/best.onnx"
        )
        ok = verify_onnx_io_dims(src, expect_v7=True)
        dst = stage_dir / f"{slug}_v7_sb.onnx"
        rec: dict[str, Any] = {"slug": slug, "faction": cn_name, "src": str(src), "valid": ok, "deployed": False}
        if ok:
            shutil.copy2(src, dst)
            rec["staged_path"] = str(dst)
            rec["bytes"] = dst.stat().st_size
            rec["sha256"] = _sha256_file(dst)
            row = cmp_by_slug.get(slug) or {}
            if auto_deploy_improved and (not w19_smoke_suffix) and row.get("improved_or_equal"):
                maa_coop_dir.mkdir(parents=True, exist_ok=True)
                target = maa_coop_dir / f"{slug}_v7_sb.onnx"
                shutil.copy2(dst, target)
                rec["deployed"] = True
                rec["deployed_path"] = str(target)
                deployed.append(f"{cn_name}({slug})")
        staged.append(rec)

    manifest = {
        "generated_at": _now_str(),
        "auto_deploy_improved": bool(auto_deploy_improved),
        "staged_count": sum(1 for r in staged if r["valid"]),
        "deployed_count": len(deployed),
        "deployed_factions": deployed,
        "items": staged,
    }
    _write_json_atomic(stage_dir / "manifest.json", manifest)
    return manifest


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100.0:.1f}%"


def _fmt_num(val: Any, digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def _write_markdown_report(
    *,
    report_path: Path,
    status_payload: dict[str, Any],
    w18_hybrid: dict[str, Any] | None,
    w19_hybrid: dict[str, Any] | None,
    compare_payload: dict[str, Any] | None,
    stage_manifest: dict[str, Any] | None,
    distill_summary: dict[str, Any] | None,
) -> None:
    """生成简体中文总结报告（严格零裸半角波浪号）。"""
    lines: list[str] = [
        "# Wave 19 晋升修复重训与 Pivot 全能通才流水线报告",
        "",
        f"- 生成时间：`{_now_str()}`",
        f"- 整体状态：`{status_payload.get('state')}`",
        f"- 启动时间：`{status_payload.get('started_at')}` | 结束时间：`{status_payload.get('finished_at', '进行中')}`",
        f"- 核心规则修复：`StrongholdRLEnv._open_promo_shop` 已按官方规则改为 `min(6, level + 1)`（含二重奏排队晋升）。",
        "",
        "## 一、Wave 18 vs Wave 19 逐阵营同环境公平对比（修复后晋升规则）",
        "",
    ]

    if compare_payload and compare_payload.get("rows"):
        lines.append(
            f"> 评测口径：每阵营 `{compare_payload.get('episodes')}` 局，`seed_base={compare_payload.get('seed_base')}`，"
            f"`stack_boss_reward=True`，均采用修复后的 `level + 1` 晋升规则。"
        )
        lines.append("")
        lines.append("| 阵营 | W18 历史旧env | W18 修复后通关 | W19 重训后通关 | Δ通关 | W18 层数 | W19 层数 | W19 最佳轮 | ONNX 校验 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in compare_payload["rows"]:
            d = r.get("delta_clear_pct")
            d_str = f"{d:+.1f}%" if isinstance(d, (int, float)) else "N/A"
            lines.append(
                f"| {r['faction']} (`{r['slug']}`) "
                f"| {r.get('w18_hist_clear_pct', 'N/A')}% "
                f"| {r.get('w18_fixed_clear_pct', 'N/A')}% "
                f"| {r.get('w19_fixed_clear_pct', 'N/A')}% "
                f"| {d_str} "
                f"| {r.get('w18_fixed_layers', 'N/A')} "
                f"| {r.get('w19_fixed_layers', 'N/A')} "
                f"| {r.get('w19_best_update', 'N/A')} "
                f"| {'OK' if r.get('w19_onnx_valid') else 'FAIL'} |"
            )
        lines.append("")
        lines.append(
            f"- **10 阵营均值**：W18 修复后 **`{compare_payload.get('avg_w18_fixed_clear_pct')}%`**（均层 `{compare_payload.get('avg_w18_fixed_layers')}`）"
            f" -> W19 重训后 **`{compare_payload.get('avg_w19_fixed_clear_pct')}%`**（均层 `{compare_payload.get('avg_w19_fixed_layers')}`）"
        )
    else:
        lines.append("（尚未生成逐阵营公平对比结果）")

    lines.extend(["", "## 二、全随机 5 Ban 混合转型接力对比（`eval_pivot_hybrid.py`）", ""])
    hyb_rows: list[tuple[str, dict[str, Any]]] = []
    if w18_hybrid:
        for r in w18_hybrid.get("results", []):
            tag = "hybrid (->Wave 18)" if r.get("policy") == "hybrid" else str(r.get("policy"))
            hyb_rows.append((tag, r))
    if w19_hybrid:
        for r in w19_hybrid.get("results", []):
            tag = "hybrid (->Wave 19)" if r.get("policy") == "hybrid" else f"{r.get('policy')} (w19 pass)"
            hyb_rows.append((tag, r))
    if hyb_rows:
        lines.append("| 策略 | 局数 | R15过Boss | R14过Boss | 6核率 | 主阵均层 | R15Boss伤 | 均转回合 | 先升后碰 | 锁等升碰 | 护栏拦截 | 非法动作 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, r in hyb_rows:
            lines.append(
                f"| {label} | {r.get('episodes')} | {_fmt_pct(r.get('r15_boss_rate'))} "
                f"| {_fmt_pct(r.get('r14_boss_rate'))} | {_fmt_pct(r.get('stage2_rate'))} "
                f"| {_fmt_num(r.get('avg_main_layers'))} | {_fmt_pct(r.get('avg_r15_boss_dmg'))} "
                f"| {_fmt_num(r.get('avg_pivot_round'), 2)} | {r.get('total_upgrade_before_triple', 0)} "
                f"| {r.get('total_freeze_for_upgrade_triple', 0)} | {r.get('total_guard_blocked', 0)} "
                f"| {r.get('illegal_actions', 0)} |"
            )
    else:
        lines.append("（尚未生成混合接力对比结果）")

    lines.extend(["", "## 三、新全能通才（Pivot 混合蒸馏 + Stage 2 PPO）", ""])
    if distill_summary:
        ev = distill_summary.get("eval") or {}
        ev_ex = distill_summary.get("eval_extras") or {}
        if ev:
            lines.append(
                f"- **蒸馏后（`post_distill`）**：过 Boss/通关 `{_fmt_pct(ev.get('clear_rate'))}` | "
                f"纯 6 核 `{_fmt_pct(ev.get('pure_6core_rate'))}` | "
                f"活跃阵营 `{ev_ex.get('active_6core_factions', 'N/A')}` | "
                f"主阵均层 `{_fmt_num(ev_ex.get('avg_main_faction_layers', ev.get('avg_core_layers')))}` | "
                f"均回 `{_fmt_num(ev.get('avg_round'), 2)}`"
            )
        real_ev = distill_summary.get("eval_real_hp") or {}
        if real_ev:
            rev = real_ev.get("eval") if isinstance(real_ev.get("eval"), dict) else real_ev
            lines.append(
                f"- **蒸馏后真实血量参考**：通关 `{_fmt_pct(rev.get('clear_rate'))}` | "
                f"均回 `{_fmt_num(rev.get('avg_round'), 2)}` | 纯 6 核 `{_fmt_pct(rev.get('pure_6core_rate'))}`"
            )
        ppo = distill_summary.get("stage2_ppo") or {}
        if ppo.get("enabled"):
            f_ev = ppo.get("final_best_eval") or {}
            lines.append(
                f"- **Stage 2 PPO**：rc=`{ppo.get('returncode')}` | 耗时=`{ppo.get('elapsed_min', 'N/A')} min` | "
                f"通关 `{_fmt_pct(f_ev.get('clear_rate'))}` | 纯 6 核 `{_fmt_pct(f_ev.get('pure_6core_rate'))}` | "
                f"均回 `{_fmt_num(f_ev.get('avg_round'), 2)}`"
            )
        else:
            lines.append("- **Stage 2 PPO**：未启用")
        lines.append(f"- **最终 ONNX**：`{distill_summary.get('final_best_onnx', 'N/A')}`")
    else:
        lines.append("（尚未完成 Pivot 通才蒸馏阶段）")

    lines.extend(["", "## 四、Wave 19 暂存与部署清单", ""])
    if stage_manifest:
        lines.append(
            f"- 暂存通过数：`{stage_manifest.get('staged_count', 0)}/10` | "
            f"自动部署开关：`{stage_manifest.get('auto_deploy_improved')}` | "
            f"已部署：`{stage_manifest.get('deployed_factions', [])}`"
        )
    else:
        lines.append("（尚未暂存 ONNX）")

    lines.extend(["", "## 五、阶段耗时日志", ""])
    for st in status_payload.get("stages", []):
        lines.append(
            f"- `{st.get('name')}`：status=`{st.get('status')}` | rc=`{st.get('rc')}` | "
            f"耗时=`{round(float(st.get('elapsed_sec', 0.0)) / 60.0, 1)} min`"
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, report_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 19 十阵营重训 + Pivot 接力评测 + 全能通才蒸馏全自动编排")
    p.add_argument("--work-dir", default="runs/wave19_pipeline", help="流水线状态、对比 JSON 与暂存目录")
    p.add_argument("--report-path", default="runs/wave19_pivot_report.md", help="最终 Markdown 汇报路径")
    p.add_argument("--generalist-out-dir", default="runs/v7_pivot_generalist_w19", help="新通才蒸馏与 PPO 输出目录")
    p.add_argument("--max-parallel", type=int, default=2, help="Wave 19 最大并发阵营数（20 核推荐 2）")
    p.add_argument("--ppo-updates", type=int, default=400, help="Wave 19 每阵营 PPO 轮数（默认 400）")
    p.add_argument("--eval-interval", type=int, default=50, help="Wave 19 每阵营评测间隔（默认 50）")
    p.add_argument("--eval-episodes", type=int, default=100, help="离线对比与评测局数（默认 100）")
    p.add_argument("--replay-episodes", type=int, default=100, help="Wave 19 每阵营复盘局数（默认 100）")
    p.add_argument("--seed-base", type=int, default=202600, help="Hybrid 对比固定随机种子起点")
    p.add_argument("--compare-seed-base", type=int, default=50000, help="逐阵营 W18 vs W19 公平对比随机种子起点")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"), help="推理与训练设备")
    p.add_argument("--distill-episodes", type=int, default=1200, help="新通才混合教师采集局数（默认 1200）")
    p.add_argument("--distill-epochs", type=int, default=16, help="新通才蒸馏轮数（默认 16）")
    p.add_argument("--distill-batch-size", type=int, default=512, help="新通才蒸馏 batch size（默认 512）")
    p.add_argument("--distill-lr", type=float, default=3.0e-4, help="新通才蒸馏初始学习率（默认 3e-4）")
    p.add_argument("--student-init-from", default="", help="可选：通才学生热启动权重（留空默认从零蒸馏避免旧偏置）")
    p.add_argument("--ppo-generalist-updates", type=int, default=600, help="新通才 Stage 2 自由择阵 PPO 轮数（默认 600，0=仅蒸馏）")
    p.add_argument("--real-hp-eval-episodes", type=int, default=50, help="新通才蒸馏后追加真实血量参考评测局数（默认 50）")
    p.add_argument("--skip-baseline", action="store_true", help="跳过阶段 0 Wave 18 混合基线评测")
    p.add_argument("--skip-wave19", action="store_true", help="跳过阶段 1 Wave 19 训练（仅用于已完成训练后重跑评测/蒸馏）")
    p.add_argument("--skip-compare", action="store_true", help="跳过阶段 2 逐阵营 W18 vs W19 公平对比")
    p.add_argument("--skip-generalist", action="store_true", help="跳过阶段 4 新通才蒸馏与 PPO")
    p.add_argument("--force-eval", action="store_true", help="忽略已有评测 JSON 缓存强制重跑")
    p.add_argument("--auto-deploy-improved", action="store_true", help="将同环境对比不退步的 Wave 19 best.onnx 自动复制到 stronghold_maa/models/coop/")
    p.add_argument("--maa-coop-dir", default=str(ROOT_DIR.parent / "stronghold_maa/models/coop"), help="可选自动部署目标目录")
    p.add_argument("--smoke", action="store_true", help="端到端快速冒烟（仅校验流程，不覆盖正式目录）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    work_dir = (ROOT_DIR / args.work_dir).resolve()
    report_path = (ROOT_DIR / args.report_path).resolve()
    gen_out_rel = f"{args.generalist_out_dir}_smoke" if args.smoke else args.generalist_out_dir
    gen_out_dir = (ROOT_DIR / gen_out_rel).resolve()
    data_dir = (ROOT_DIR / "data").resolve()
    if args.smoke:
        work_dir = (ROOT_DIR / f"{args.work_dir}_smoke").resolve()
        report_path = work_dir / "wave19_pivot_report_smoke.md"

    work_dir.mkdir(parents=True, exist_ok=True)
    status_path = work_dir / "pipeline_status.json"
    eval_eps = 4 if args.smoke else max(1, int(args.eval_episodes))
    py = sys.executable

    status_payload: dict[str, Any] = {
        "state": "running",
        "pid": os.getpid(),
        "started_at": _now_str(),
        "current_stage": "init",
        "smoke": bool(args.smoke),
        "args": vars(args),
        "stages": [],
    }
    _write_json_atomic(status_path, status_payload)

    def _record_stage(name: str, status: str, rc: int = 0, elapsed_sec: float = 0.0, note: str = "") -> None:
        status_payload["stages"].append({
            "name": name,
            "status": status,
            "rc": rc,
            "elapsed_sec": elapsed_sec,
            "finished_at": _now_str(),
            "note": note,
        })
        _write_json_atomic(status_path, status_payload)

    w18_hyb_path = work_dir / f"eval_w18_hybrid_{eval_eps}.json"
    w19_hyb_path = work_dir / f"eval_w19_hybrid_{eval_eps}.json"
    cmp_json_path = work_dir / f"compare_w18_vs_w19_{eval_eps}.json"
    stage_dir = work_dir / "staged_coop_onnx"

    w18_hybrid: dict[str, Any] | None = _read_json_if_exists(w18_hyb_path)
    w19_hybrid: dict[str, Any] | None = _read_json_if_exists(w19_hyb_path)
    compare_payload: dict[str, Any] | None = _read_json_if_exists(cmp_json_path)
    stage_manifest: dict[str, Any] | None = _read_json_if_exists(stage_dir / "manifest.json")
    distill_summary: dict[str, Any] | None = _read_json_if_exists(gen_out_dir / "distill_summary.json")

    def _flush_report() -> None:
        _write_markdown_report(
            report_path=report_path,
            status_payload=status_payload,
            w18_hybrid=w18_hybrid,
            w19_hybrid=w19_hybrid,
            compare_payload=compare_payload,
            stage_manifest=stage_manifest,
            distill_summary=distill_summary,
        )

    _log(f"🚀 Wave 19 + Pivot 通才全自动流水线启动 | pid={os.getpid()} | smoke={args.smoke} | work_dir={work_dir}")

    # ── 阶段 0：Wave 18 混合接力基线评测 ──────────────────────────────────────
    if args.skip_baseline:
        _record_stage("baseline_hybrid", "skipped_flag")
    elif w18_hybrid is not None and not args.force_eval:
        _log(f"⏭️ [baseline_hybrid] 复用已有基线报告：{w18_hyb_path}")
        _record_stage("baseline_hybrid", "skipped_cached")
    else:
        status_payload["current_stage"] = "baseline_hybrid"
        _write_json_atomic(status_path, status_payload)
        cmd0 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "eval_pivot_hybrid.py"),
            "--episodes", str(eval_eps),
            "--seed-base", str(args.seed_base),
            "--mode", "abyss",
            "--stack-boss-reward",
            "--pool", "coop",
            "--pt-map", "w18",
            "--device", args.device,
            "--policies", "rule,pivot_rule,hybrid",
            "--json-out", str(w18_hyb_path),
        ]
        rc0, el0 = _run_step_subprocess(cmd0, stage_name="baseline_hybrid", log_path=work_dir / "stage0_baseline.log")
        _record_stage("baseline_hybrid", "done" if rc0 == 0 else "failed", rc0, el0)
        if rc0 != 0:
            status_payload["state"] = "failed_baseline_hybrid"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return rc0
        w18_hybrid = _read_json_if_exists(w18_hyb_path)
        _flush_report()

    # ── 阶段 1：Wave 19 十阵营重训（不覆写 Wave 18）────────────────────────────
    if args.skip_wave19:
        _record_stage("wave19_retrain", "skipped_flag")
    else:
        status_payload["current_stage"] = "wave19_retrain"
        _write_json_atomic(status_path, status_payload)
        cmd1 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "batch_train_factions.py"),
            "--wave", "v7_stackboss_p2",
            "--max-parallel", str(max(1, int(args.max_parallel))),
            "--eval-interval", str(2 if args.smoke else int(args.eval_interval)),
            "--eval-episodes", str(eval_eps),
            "--replay-episodes", str(4 if args.smoke else int(args.replay_episodes)),
        ]
        if args.smoke:
            cmd1.extend(["--ppo-updates", "2", "--smoke"])
        else:
            cmd1.extend(["--ppo-updates", str(int(args.ppo_updates))])
        rc1, el1 = _run_step_subprocess(cmd1, stage_name="wave19_retrain", log_path=work_dir / "stage1_wave19.log")
        _record_stage("wave19_retrain", "done" if rc1 == 0 else "failed", rc1, el1)
        if rc1 != 0:
            status_payload["state"] = "failed_wave19_retrain"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return rc1

        missing_pts = []
        for slug, cn_name in COOP_FACTIONS:
            pt = ROOT_DIR / (
                f"runs/v7_2801_sb_p2_{slug}_smoke/checkpoints/best.pt"
                if args.smoke
                else f"runs/v7_2801_sb_p2_{slug}/checkpoints/best.pt"
            )
            if not pt.is_file():
                missing_pts.append(f"{cn_name}:{pt}")
        if missing_pts:
            _log(f"❌ Wave 19 完成后仍缺权重：{missing_pts}")
            status_payload["state"] = "failed_wave19_missing_ckpt"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return 3

    # ── 阶段 2：逐阵营 W18 vs W19 同环境公平对比 + ONNX 暂存 ───────────────────
    if args.skip_compare:
        _record_stage("compare_w18_w19", "skipped_flag")
    elif compare_payload is not None and not args.force_eval:
        _log(f"⏭️ [compare_w18_w19] 复用已有逐阵营对比：{cmp_json_path}")
        _record_stage("compare_w18_w19", "skipped_cached")
    else:
        status_payload["current_stage"] = "compare_w18_w19"
        _write_json_atomic(status_path, status_payload)
        t2 = time.perf_counter()
        compare_payload = _eval_w18_vs_w19_per_faction(
            data_dir=data_dir,
            out_json=cmp_json_path,
            episodes=eval_eps,
            seed_base=int(args.compare_seed_base),
            device_str=args.device,
            w19_smoke_suffix=bool(args.smoke),
        )
        _record_stage("compare_w18_w19", "done", 0, round(time.perf_counter() - t2, 1))

    stage_manifest = _stage_and_optionally_deploy_onnx(
        stage_dir=stage_dir,
        compare_payload=compare_payload,
        auto_deploy_improved=bool(args.auto_deploy_improved),
        maa_coop_dir=Path(args.maa_coop_dir),
        w19_smoke_suffix=bool(args.smoke),
    )
    _flush_report()

    # ── 阶段 3：Wave 19 混合转型接力对比评测 ───────────────────────────────────
    if w19_hybrid is not None and not args.force_eval:
        _log(f"⏭️ [w19_hybrid_eval] 复用已有 Wave 19 接力报告：{w19_hyb_path}")
        _record_stage("w19_hybrid_eval", "skipped_cached")
    else:
        status_payload["current_stage"] = "w19_hybrid_eval"
        _write_json_atomic(status_path, status_payload)
        pt_map_arg = "w19"
        if args.smoke:
            smoke_map_path = work_dir / "w19_smoke_map.json"
            _write_json_atomic(
                smoke_map_path,
                {cn: f"runs/v7_2801_sb_p2_{slug}_smoke/checkpoints/best.pt" for slug, cn in COOP_FACTIONS},
            )
            pt_map_arg = str(smoke_map_path)
        cmd3 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "eval_pivot_hybrid.py"),
            "--episodes", str(eval_eps),
            "--seed-base", str(args.seed_base),
            "--mode", "abyss",
            "--stack-boss-reward",
            "--pool", "coop",
            "--pt-map", pt_map_arg,
            "--device", args.device,
            "--policies", "hybrid",
            "--json-out", str(w19_hyb_path),
        ]
        rc3, el3 = _run_step_subprocess(cmd3, stage_name="w19_hybrid_eval", log_path=work_dir / "stage3_w19_hybrid.log")
        _record_stage("w19_hybrid_eval", "done" if rc3 == 0 else "warn", rc3, el3)
        w19_hybrid = _read_json_if_exists(w19_hyb_path)
        _flush_report()

    # ── 阶段 4：Pivot 全能通才混合蒸馏 + Stage 2 PPO 微调 ──────────────────────
    if args.skip_generalist:
        _record_stage("pivot_generalist", "skipped_flag")
    else:
        ppo_done_already = False
        if distill_summary is not None:
            ppo_info = distill_summary.get("stage2_ppo") or {}
            final_onnx = Path(str(distill_summary.get("final_best_onnx") or ""))
            want_ppo = (0 if args.smoke else int(args.ppo_generalist_updates)) > 0
            if want_ppo:
                ppo_done_already = bool(ppo_info.get("returncode") == 0 and final_onnx.is_file())
            else:
                ppo_done_already = bool(final_onnx.is_file())

        if ppo_done_already and not args.force_eval:
            _log(f"⏭️ [pivot_generalist] 检测到已完成产物：{distill_summary.get('final_best_onnx')}")
            _record_stage("pivot_generalist", "skipped_completed")
        else:
            status_payload["current_stage"] = "pivot_generalist"
            _write_json_atomic(status_path, status_payload)
            teacher_src = "w19"
            if args.smoke:
                smoke_map_path = work_dir / "w19_smoke_map.json"
                if not smoke_map_path.is_file():
                    _write_json_atomic(
                        smoke_map_path,
                        {cn: f"runs/v7_2801_sb_p2_{slug}_smoke/checkpoints/best.pt" for slug, cn in COOP_FACTIONS},
                    )
                teacher_src = str(smoke_map_path)
            cmd4 = [
                py, "-X", "utf8", "-u", str(ROOT_DIR / "distill_pivot_generalist.py"),
                "--out-dir", gen_out_rel,
                "--device", args.device,
                "--teacher-source", teacher_src,
                "--pool", "coop",
                "--stack-boss-reward",
                "--hidden-dim", "512",
                "--num-blocks", "4",
                "--no-fail-on-gate",
            ]
            if args.student_init_from.strip():
                cmd4.extend(["--init-from", args.student_init_from.strip()])
            dataset_cache = gen_out_dir / "dataset.npz"
            if dataset_cache.is_file() and not args.smoke:
                cmd4.append("--reuse-dataset")
            if args.smoke:
                cmd4.extend(["--smoke", "--then-ppo-updates", "0"])
            else:
                cmd4.extend([
                    "--episodes", str(int(args.distill_episodes)),
                    "--epochs", str(int(args.distill_epochs)),
                    "--batch-size", str(int(args.distill_batch_size)),
                    "--lr", str(float(args.distill_lr)),
                    "--eval-episodes", str(eval_eps),
                    "--real-hp-eval-episodes", str(max(0, int(args.real_hp_eval_episodes))),
                    "--then-ppo-updates", str(max(0, int(args.ppo_generalist_updates))),
                    "--ppo-env-workers", "12",
                    "--ppo-eval-interval", "50",
                    "--ppo-vf-warmup-updates", "16",
                    "--ppo-anchor-kl-coef", "0.025",
                    "--ppo-anchor-kl-end", "0.005",
                    "--ppo-anchor-early-mult", "0.15",
                ])
            rc4, el4 = _run_step_subprocess(
                cmd4,
                stage_name="pivot_generalist",
                log_path=work_dir / "stage4_pivot_generalist.log",
            )
            _record_stage("pivot_generalist", "done" if rc4 == 0 else "failed", rc4, el4)
            distill_summary = _read_json_if_exists(gen_out_dir / "distill_summary.json")
            if rc4 != 0:
                status_payload["state"] = "failed_pivot_generalist"
                status_payload["finished_at"] = _now_str()
                _write_json_atomic(status_path, status_payload)
                _flush_report()
                return rc4

    status_payload["state"] = "completed"
    status_payload["current_stage"] = "done"
    status_payload["finished_at"] = _now_str()
    _write_json_atomic(status_path, status_payload)
    _flush_report()
    _log(f"🎉 全部流水线阶段顺利完成！报告已写入：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
