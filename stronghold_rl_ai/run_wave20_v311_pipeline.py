"""
===============================================================================
Wave 20 (act3autochess@V3_1_1 / Client 2.8.01 官方规则对齐) 十阵营重训 +
Pivot 接力评测 + 全能通才混合蒸馏 全自动流水线
===============================================================================
执行顺序（全程支持断点续跑，绝不覆写任何 Wave 18 / Wave 19 历史 runs/* 目录，
默认绝不覆盖 stronghold_maa/models/coop/*.onnx）：
  阶段 0 (baseline_hybrid_v311) : 在新版 V3_1_1 规则下，运行 100 局全随机 5 Ban
                                  基线评测：rule vs pivot_rule vs hybrid(->Wave 19)
  阶段 1 (wave20_retrain)       : 调用 batch_train_factions.py --wave v7_stackboss_v311
                                  将 10 个 4 人叠层专精从 Wave 19 best.pt 无损热启动重训至
                                  全新目录 runs/v7_v311_sb_<slug>/（同步产出 best 与 best_clear）
  阶段 2 (compare_w19_w20)      : 在同一 V3_1_1 环境与固定种子下逐阵营对比 W19 vs W20
                                  （记录 R15 通关 / R14 通关 / R15 Boss 削血 / 层数 / 均血 / 原死率），
                                  将通过 V7 维度校验的 W20 best.onnx（及 best_clear.onnx）暂存至
                                  runs/wave20_v311_pipeline/staged_coop_onnx/
  阶段 3 (w20_hybrid_eval)      : 运行 100 局同种子全随机 5 Ban 对比：hybrid(->Wave 20)
  阶段 4 (pivot_generalist_v311): 调用 distill_pivot_generalist.py，以 W20 十专精为教师
                                  蒸馏 d512x4 全能通才，并衔接 600 轮 Stage 2 PPO（含每 100 轮快照
                                  与独立 best_clear.pt/.onnx）输出至 runs/v7_pivot_generalist_v311/
  阶段 5 (write_report)         : 原子写入 runs/wave20_v311_report.md 与 pipeline_status.json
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
        proc_r = subprocess.run(cmd, cwd=str(ROOT_DIR), stdin=subprocess.DEVNULL, env=env, check=False)
        rc = int(proc_r.returncode)
    elapsed = round(time.perf_counter() - t0, 1)
    if rc == 0:
        _log(f"✅ [{stage_name}] 完成（rc=0，耗时 {elapsed / 60.0:.1f} min）")
    else:
        _log(f"❌ [{stage_name}] 异常退出（rc={rc}，耗时 {elapsed / 60.0:.1f} min）")
    return rc, elapsed


def _w20_run_dir(slug: str, *, smoke: bool = False) -> Path:
    return ROOT_DIR / (f"runs/v7_v311_sb_{slug}_smoke" if smoke else f"runs/v7_v311_sb_{slug}")


def _eval_w19_vs_w20_per_faction(
    *,
    data_dir: Path,
    out_json: Path,
    episodes: int,
    seed_base: int,
    device_str: str,
    smoke: bool = False,
) -> dict[str, Any]:
    """在官方 V3_1_1 环境下用完全一致的种子公平对比 Wave 19 与 Wave 20。"""
    import torch
    from distill_teachers import _load_v7_model
    from train import evaluate_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    w20_specs = {s.cn_name: s for s in WAVES[20]}
    rows: list[dict[str, Any]] = []

    for slug, cn_name in COOP_FACTIONS:
        spec = w20_specs[cn_name]
        w19_dir = ROOT_DIR / f"runs/v7_2801_sb_p2_{slug}"
        w20_dir = _w20_run_dir(slug, smoke=smoke)
        w19_pt = w19_dir / "checkpoints/best.pt"
        w20_pt = w20_dir / "checkpoints/best.pt"
        w20_onnx = w20_dir / "checkpoints/best.onnx"
        w20_clear_onnx = w20_dir / "checkpoints/best_clear.onnx"
        w20_sum = _read_json_if_exists(w20_dir / "summary.json") or {}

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
            "w20_best_update": w20_sum.get("best_update"),
            "w20_onnx_valid": verify_onnx_io_dims(w20_onnx, expect_v7=True),
            "w20_onnx_bytes": w20_onnx.stat().st_size if w20_onnx.is_file() else 0,
            "w20_clear_onnx_valid": verify_onnx_io_dims(w20_clear_onnx, expect_v7=True),
            "w20_pt_exists": w20_pt.is_file(),
        }

        if w19_pt.is_file():
            m19 = _load_v7_model(w19_pt, device)
            s19 = evaluate_model(m19, **eval_kwargs)
            row["w19_v311_clear_pct"] = round(float(s19.clear_rate) * 100.0, 1)
            row["w19_v311_r14_pct"] = round(float(s19.r14_clear_rate) * 100.0, 1)
            row["w19_v311_boss_dmg_pct"] = round(float(s19.r15_boss_dmg_ratio) * 100.0, 1)
            row["w19_v311_stage2_pct"] = round(float(s19.focus_stage2_rate) * 100.0, 1)
            row["w19_v311_layers"] = round(float(s19.avg_focus_layers), 1)
            row["w19_v311_hp"] = round(float(s19.avg_hp), 2)
            del m19
        if w20_pt.is_file():
            m20 = _load_v7_model(w20_pt, device)
            s20 = evaluate_model(m20, **eval_kwargs)
            row["w20_v311_clear_pct"] = round(float(s20.clear_rate) * 100.0, 1)
            row["w20_v311_r14_pct"] = round(float(s20.r14_clear_rate) * 100.0, 1)
            row["w20_v311_boss_dmg_pct"] = round(float(s20.r15_boss_dmg_ratio) * 100.0, 1)
            row["w20_v311_stage2_pct"] = round(float(s20.focus_stage2_rate) * 100.0, 1)
            row["w20_v311_layers"] = round(float(s20.avg_focus_layers), 1)
            row["w20_v311_hp"] = round(float(s20.avg_hp), 2)
            row["w20_v311_would_die_pct"] = round(float(s20.would_die_rate) * 100.0, 1)
            del m20
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if "w19_v311_clear_pct" in row and "w20_v311_clear_pct" in row:
            row["delta_clear_pct"] = round(row["w20_v311_clear_pct"] - row["w19_v311_clear_pct"], 1)
            row["delta_boss_dmg_pct"] = round(row["w20_v311_boss_dmg_pct"] - row["w19_v311_boss_dmg_pct"], 1)
            row["delta_layers"] = round(row["w20_v311_layers"] - row["w19_v311_layers"], 1)
            row["improved_or_equal"] = bool(
                row["w20_v311_clear_pct"] > row["w19_v311_clear_pct"]
                or (
                    row["w20_v311_clear_pct"] == row["w19_v311_clear_pct"]
                    and row["w20_v311_boss_dmg_pct"] >= row["w19_v311_boss_dmg_pct"]
                )
            )
        else:
            row["delta_clear_pct"] = None
            row["delta_boss_dmg_pct"] = None
            row["delta_layers"] = None
            row["improved_or_equal"] = False

        _log(
            f"📊 [{cn_name}/{slug}] V3_1_1({episodes}局) "
            f"W19={row.get('w19_v311_clear_pct')}% (R14={row.get('w19_v311_r14_pct')}%, 伤={row.get('w19_v311_boss_dmg_pct')}%, 层={row.get('w19_v311_layers')}) "
            f"-> W20={row.get('w20_v311_clear_pct')}% (R14={row.get('w20_v311_r14_pct')}%, 伤={row.get('w20_v311_boss_dmg_pct')}%, 层={row.get('w20_v311_layers')}) | "
            f"Δ通关={row.get('delta_clear_pct')}% Δ削血={row.get('delta_boss_dmg_pct')}%"
        )
        rows.append(row)

    def _avg(key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    payload = {
        "episodes": episodes,
        "seed_base": seed_base,
        "generated_at": _now_str(),
        "avg_w19_clear_pct": _avg("w19_v311_clear_pct"),
        "avg_w20_clear_pct": _avg("w20_v311_clear_pct"),
        "avg_w19_r14_pct": _avg("w19_v311_r14_pct"),
        "avg_w20_r14_pct": _avg("w20_v311_r14_pct"),
        "avg_w19_boss_dmg_pct": _avg("w19_v311_boss_dmg_pct"),
        "avg_w20_boss_dmg_pct": _avg("w20_v311_boss_dmg_pct"),
        "avg_w19_layers": _avg("w19_v311_layers"),
        "avg_w20_layers": _avg("w20_v311_layers"),
        "rows": rows,
    }
    _write_json_atomic(out_json, payload)
    return payload


def _stage_onnx(
    *,
    stage_dir: Path,
    compare_payload: dict[str, Any] | None,
    auto_deploy_improved: bool,
    maa_coop_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """暂存通过 V7 维度校验的 Wave 20 best.onnx 与 best_clear.onnx，默认绝不覆写线上目录。"""
    stage_dir.mkdir(parents=True, exist_ok=True)
    cmp_by_slug = {r["slug"]: r for r in (compare_payload or {}).get("rows", [])}
    staged: list[dict[str, Any]] = []
    deployed: list[str] = []

    for slug, cn_name in COOP_FACTIONS:
        rdir = _w20_run_dir(slug, smoke=smoke)
        src = rdir / "checkpoints/best.onnx"
        src_clear = rdir / "checkpoints/best_clear.onnx"
        ok = verify_onnx_io_dims(src, expect_v7=True)
        dst = stage_dir / f"{slug}_v7_sb.onnx"
        rec: dict[str, Any] = {"slug": slug, "faction": cn_name, "src": str(src), "valid": ok, "deployed": False}
        if ok:
            shutil.copy2(src, dst)
            rec["staged_path"] = str(dst)
            rec["bytes"] = dst.stat().st_size
            rec["sha256"] = _sha256_file(dst)
            row = cmp_by_slug.get(slug) or {}
            if auto_deploy_improved and (not smoke) and row.get("improved_or_equal"):
                maa_coop_dir.mkdir(parents=True, exist_ok=True)
                target = maa_coop_dir / f"{slug}_v7_sb.onnx"
                shutil.copy2(dst, target)
                rec["deployed"] = True
                rec["deployed_path"] = str(target)
                deployed.append(f"{cn_name}({slug})")
        if verify_onnx_io_dims(src_clear, expect_v7=True):
            dst_clear = stage_dir / f"{slug}_v7_sb_best_clear.onnx"
            shutil.copy2(src_clear, dst_clear)
            rec["best_clear_staged_path"] = str(dst_clear)
            rec["best_clear_sha256"] = _sha256_file(dst_clear)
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
    return "N/A" if val is None else f"{float(val) * 100.0:.1f}%"


def _fmt_num(val: Any, digits: int = 1) -> str:
    return "N/A" if val is None else f"{float(val):.{digits}f}"


def _write_markdown_report(
    *,
    report_path: Path,
    status_payload: dict[str, Any],
    w19_hybrid: dict[str, Any] | None,
    w20_hybrid: dict[str, Any] | None,
    compare_payload: dict[str, Any] | None,
    stage_manifest: dict[str, Any] | None,
    distill_summary: dict[str, Any] | None,
) -> None:
    lines: list[str] = [
        "# Wave 20 (`act3autochess@V3_1_1`) 全量重训与 Pivot 全能通才报告",
        "",
        f"- 生成时间：`{_now_str()}`",
        f"- 整体状态：`{status_payload.get('state')}` | 当前阶段：`{status_payload.get('current_stage')}`",
        f"- 启动时间：`{status_payload.get('started_at')}` | 结束时间：`{status_payload.get('finished_at', '进行中')}`",
        "- 规则版本：`act3autochess@V3_1_1`（Client `2.8.01`，独立首领血池 `R14 2.49M–6.67M / R15 8.07M–14.08M`、升本 `49` 金、固定 1 装备槽 + 独立定价、副盟约 5-Ban、`R1–R13` 扣血封顶 `10` / Boss 无上限、6 乌萨斯仅阻挡法伤、3 奥术负法抗、灵巧 4/8 邻格光环、6 炎 5 独立元素槽、阿戈尔两阶段 BFS 吞噬）。",
        "",
        "## 一、Wave 19 vs Wave 20 逐阵营同环境公平对比（`V3_1_1`）",
        "",
    ]

    if compare_payload and compare_payload.get("rows"):
        lines.append(f"> 评测口径：每阵营 `{compare_payload.get('episodes')}` 局，`seed_base={compare_payload.get('seed_base')}`，`stack_boss_reward=True`。")
        lines.append("")
        lines.append("| 阵营 | W19 通关 | W20 通关 | Δ通关 | W19 R14 | W20 R14 | W19 削血 | W20 削血 | W19 层 | W20 层 | W20 均血(原死) | 最佳轮 | ONNX |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in compare_payload["rows"]:
            dc = r.get("delta_clear_pct")
            dc_s = f"{dc:+.1f}%" if isinstance(dc, (int, float)) else "N/A"
            lines.append(
                f"| {r['faction']} (`{r['slug']}`) "
                f"| {r.get('w19_v311_clear_pct', 'N/A')}% "
                f"| {r.get('w20_v311_clear_pct', 'N/A')}% "
                f"| {dc_s} "
                f"| {r.get('w19_v311_r14_pct', 'N/A')}% "
                f"| {r.get('w20_v311_r14_pct', 'N/A')}% "
                f"| {r.get('w19_v311_boss_dmg_pct', 'N/A')}% "
                f"| {r.get('w20_v311_boss_dmg_pct', 'N/A')}% "
                f"| {r.get('w19_v311_layers', 'N/A')} "
                f"| {r.get('w20_v311_layers', 'N/A')} "
                f"| {r.get('w20_v311_hp', 'N/A')} ({r.get('w20_v311_would_die_pct', 'N/A')}%) "
                f"| {r.get('w20_best_update', 'N/A')} "
                f"| {'OK' if r.get('w20_onnx_valid') else 'FAIL'} |"
            )
        lines.append("")
        lines.append(
            f"- **10 阵营均值**：W19 通关 **`{compare_payload.get('avg_w19_clear_pct')}%`**（R14 `{compare_payload.get('avg_w19_r14_pct')}%` / 削血 `{compare_payload.get('avg_w19_boss_dmg_pct')}%` / 层 `{compare_payload.get('avg_w19_layers')}`）"
            f" -> W20 通关 **`{compare_payload.get('avg_w20_clear_pct')}%`**（R14 `{compare_payload.get('avg_w20_r14_pct')}%` / 削血 `{compare_payload.get('avg_w20_boss_dmg_pct')}%` / 层 `{compare_payload.get('avg_w20_layers')}`）"
        )
    else:
        lines.append("（尚未生成逐阵营公平对比结果）")

    lines.extend(["", "## 二、全随机 5 Ban 混合转型接力对比（`V3_1_1`）", ""])
    hyb_rows: list[tuple[str, dict[str, Any]]] = []
    if w19_hybrid:
        for r in w19_hybrid.get("results", []):
            tag = "hybrid (->Wave 19)" if r.get("policy") == "hybrid" else str(r.get("policy"))
            hyb_rows.append((tag, r))
    if w20_hybrid:
        for r in w20_hybrid.get("results", []):
            tag = "hybrid (->Wave 20)" if r.get("policy") == "hybrid" else f"{r.get('policy')} (w20)"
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

    lines.extend(["", "## 三、新版全能通才（Pivot 混合蒸馏 + Stage 2 PPO）", ""])
    if distill_summary:
        ev = distill_summary.get("eval") or {}
        ev_ex = distill_summary.get("eval_extras") or {}
        if ev:
            lines.append(
                f"- **蒸馏后（`post_distill`）**：过 Boss `{_fmt_pct(ev.get('clear_rate'))}` | "
                f"R14 `{_fmt_pct(ev.get('r14_clear_rate'))}` | R15 削血 `{_fmt_pct(ev.get('r15_boss_dmg_ratio'))}` | "
                f"纯 6 核 `{_fmt_pct(ev.get('pure_6core_rate'))}` | 活跃阵营 `{ev_ex.get('active_6core_factions', 'N/A')}` | "
                f"主阵均层 `{_fmt_num(ev_ex.get('avg_main_faction_layers', ev.get('avg_core_layers')))}`"
            )
        ppo = distill_summary.get("stage2_ppo") or {}
        if ppo.get("enabled"):
            f_ev = ppo.get("final_best_eval") or {}
            lines.append(
                f"- **Stage 2 PPO**：rc=`{ppo.get('returncode')}` | 耗时=`{ppo.get('elapsed_min', 'N/A')} min` | "
                f"过 Boss `{_fmt_pct(f_ev.get('clear_rate'))}` | R14 `{_fmt_pct(f_ev.get('r14_clear_rate'))}` | "
                f"R15 削血 `{_fmt_pct(f_ev.get('r15_boss_dmg_ratio'))}` | 纯 6 核 `{_fmt_pct(f_ev.get('pure_6core_rate'))}`"
            )
        lines.append(f"- **最终 ONNX**：`{distill_summary.get('final_best_onnx', 'N/A')}`")
    else:
        lines.append("（尚未完成新版 Pivot 通才蒸馏阶段）")

    lines.extend(["", "## 四、Wave 20 暂存清单", ""])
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
    tmp = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, report_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 20 (V3_1_1) 十阵营重训 + Pivot 接力评测 + 全能通才蒸馏全自动编排")
    p.add_argument("--work-dir", default="runs/wave20_v311_pipeline", help="流水线状态、对比 JSON 与暂存目录")
    p.add_argument("--report-path", default="runs/wave20_v311_report.md", help="最终 Markdown 汇报路径")
    p.add_argument("--generalist-out-dir", default="runs/v7_pivot_generalist_v311", help="新版通才蒸馏与 PPO 输出目录")
    p.add_argument("--max-parallel", type=int, default=2, help="Wave 20 最大并发阵营数（20 核推荐 2）")
    p.add_argument("--ppo-updates", type=int, default=400, help="Wave 20 每阵营 PPO 轮数（默认 400）")
    p.add_argument("--eval-interval", type=int, default=50, help="Wave 20 每阵营评测间隔（默认 50）")
    p.add_argument("--eval-episodes", type=int, default=100, help="离线对比与评测局数（默认 100）")
    p.add_argument("--replay-episodes", type=int, default=100, help="Wave 20 每阵营复盘局数（默认 100）")
    p.add_argument("--seed-base", type=int, default=202600, help="Hybrid 对比固定随机种子起点")
    p.add_argument("--compare-seed-base", type=int, default=50000, help="逐阵营 W19 vs W20 公平对比随机种子起点")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"), help="推理与训练设备")
    p.add_argument("--distill-episodes", type=int, default=1200, help="新版通才混合教师采集局数（默认 1200）")
    p.add_argument("--distill-epochs", type=int, default=16, help="新版通才蒸馏轮数（默认 16）")
    p.add_argument("--distill-batch-size", type=int, default=512, help="新版通才蒸馏 batch size（默认 512）")
    p.add_argument("--distill-lr", type=float, default=3.0e-4, help="新版通才蒸馏初始学习率（默认 3e-4）")
    p.add_argument("--ppo-generalist-updates", type=int, default=600, help="新版通才 Stage 2 PPO 轮数（默认 600，0=仅蒸馏）")
    p.add_argument("--real-hp-eval-episodes", type=int, default=50, help="蒸馏后追加真实血量参考评测局数（默认 50）")
    p.add_argument("--skip-baseline", action="store_true", help="跳过阶段 0 基线评测")
    p.add_argument("--skip-wave20", action="store_true", help="跳过阶段 1 Wave 20 十阵营训练")
    p.add_argument("--skip-compare", action="store_true", help="跳过阶段 2 逐阵营 W19 vs W20 公平对比")
    p.add_argument("--skip-generalist", action="store_true", help="跳过阶段 4 新版通才蒸馏与 PPO")
    p.add_argument("--force-eval", action="store_true", help="忽略已有评测 JSON 缓存强制重跑")
    p.add_argument("--auto-deploy-improved", action="store_true", help="显式开启时才把不退步的 ONNX 复制到 stronghold_maa/models/coop/")
    p.add_argument("--maa-coop-dir", default=str(ROOT_DIR.parent / "stronghold_maa/models/coop"), help="可选自动部署目标目录")
    p.add_argument("--smoke", action="store_true", help="端到端快速冒烟（不覆盖正式目录）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    work_dir = (ROOT_DIR / (f"{args.work_dir}_smoke" if args.smoke else args.work_dir)).resolve()
    report_path = (work_dir / "wave20_v311_report_smoke.md") if args.smoke else (ROOT_DIR / args.report_path).resolve()
    gen_out_rel = f"{args.generalist_out_dir}_smoke" if args.smoke else args.generalist_out_dir
    gen_out_dir = (ROOT_DIR / gen_out_rel).resolve()
    data_dir = (ROOT_DIR / "data").resolve()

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

    w19_hyb_path = work_dir / f"eval_w19_hybrid_v311_{eval_eps}.json"
    w20_hyb_path = work_dir / f"eval_w20_hybrid_v311_{eval_eps}.json"
    cmp_json_path = work_dir / f"compare_w19_vs_w20_v311_{eval_eps}.json"
    w20_map_path = work_dir / "w20_pt_map.json"
    stage_dir = work_dir / "staged_coop_onnx"

    w19_hybrid = _read_json_if_exists(w19_hyb_path)
    w20_hybrid = _read_json_if_exists(w20_hyb_path)
    compare_payload = _read_json_if_exists(cmp_json_path)
    stage_manifest = _read_json_if_exists(stage_dir / "manifest.json")
    distill_summary = _read_json_if_exists(gen_out_dir / "distill_summary.json")

    def _flush_report() -> None:
        _write_markdown_report(
            report_path=report_path,
            status_payload=status_payload,
            w19_hybrid=w19_hybrid,
            w20_hybrid=w20_hybrid,
            compare_payload=compare_payload,
            stage_manifest=stage_manifest,
            distill_summary=distill_summary,
        )

    _log(f"🚀 Wave 20 (V3_1_1) + Pivot 通才全自动流水线启动 | pid={os.getpid()} | smoke={args.smoke} | work_dir={work_dir}")
    _flush_report()

    # ── 阶段 0：V3_1_1 新环境下的 W19 基线评测 ────────────────────────────────
    if args.skip_baseline:
        _record_stage("baseline_hybrid_v311", "skipped_flag")
    elif w19_hybrid is not None and not args.force_eval:
        _log(f"⏭️ [baseline_hybrid_v311] 复用已有基线报告：{w19_hyb_path}")
        _record_stage("baseline_hybrid_v311", "skipped_cached")
    else:
        status_payload["current_stage"] = "baseline_hybrid_v311"
        _write_json_atomic(status_path, status_payload)
        cmd0 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "eval_pivot_hybrid.py"),
            "--episodes", str(eval_eps),
            "--seed-base", str(args.seed_base),
            "--mode", "abyss",
            "--stack-boss-reward",
            "--pool", "coop",
            "--pt-map", "w19",
            "--device", args.device,
            "--policies", "rule,pivot_rule,hybrid",
            "--json-out", str(w19_hyb_path),
        ]
        rc0, el0 = _run_step_subprocess(cmd0, stage_name="baseline_hybrid_v311", log_path=work_dir / "stage0_baseline.log")
        _record_stage("baseline_hybrid_v311", "done" if rc0 == 0 else "failed", rc0, el0)
        if rc0 != 0:
            status_payload["state"] = "failed_baseline_hybrid_v311"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return rc0
        w19_hybrid = _read_json_if_exists(w19_hyb_path)
        _flush_report()

    # ── 阶段 1：Wave 20 十阵营热启动重训（绝不覆写 W18/W19）──────────────────
    if args.skip_wave20:
        _record_stage("wave20_retrain", "skipped_flag")
    else:
        status_payload["current_stage"] = "wave20_retrain"
        _write_json_atomic(status_path, status_payload)
        cmd1 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "batch_train_factions.py"),
            "--wave", "v7_stackboss_v311",
            "--max-parallel", str(max(1, int(args.max_parallel))),
            "--eval-interval", str(2 if args.smoke else int(args.eval_interval)),
            "--eval-episodes", str(eval_eps),
            "--replay-episodes", str(2 if args.smoke else int(args.replay_episodes)),
        ]
        if args.smoke:
            cmd1.extend(["--ppo-updates", "2", "--smoke"])
        else:
            cmd1.extend(["--ppo-updates", str(int(args.ppo_updates))])
        rc1, el1 = _run_step_subprocess(cmd1, stage_name="wave20_retrain", log_path=work_dir / "stage1_wave20.log")
        _record_stage("wave20_retrain", "done" if rc1 == 0 else "failed", rc1, el1)
        if rc1 != 0:
            status_payload["state"] = "failed_wave20_retrain"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return rc1

        missing_pts = []
        for slug, cn_name in COOP_FACTIONS:
            pt = _w20_run_dir(slug, smoke=bool(args.smoke)) / "checkpoints/best.pt"
            if not pt.is_file():
                missing_pts.append(f"{cn_name}:{pt}")
        if missing_pts:
            _log(f"❌ Wave 20 完成后仍缺权重：{missing_pts}")
            status_payload["state"] = "failed_wave20_missing_ckpt"
            status_payload["finished_at"] = _now_str()
            _write_json_atomic(status_path, status_payload)
            _flush_report()
            return 3

    _write_json_atomic(
        w20_map_path,
        {
            cn: (
                f"runs/v7_v311_sb_{slug}_smoke/checkpoints/best.pt"
                if args.smoke
                else f"runs/v7_v311_sb_{slug}/checkpoints/best.pt"
            )
            for slug, cn in COOP_FACTIONS
        },
    )

    # ── 阶段 2：逐阵营 W19 vs W20 同环境公平对比 + ONNX 暂存 ──────────────────
    if args.skip_compare:
        _record_stage("compare_w19_w20", "skipped_flag")
    elif compare_payload is not None and not args.force_eval:
        _log(f"⏭️ [compare_w19_w20] 复用已有逐阵营对比：{cmp_json_path}")
        _record_stage("compare_w19_w20", "skipped_cached")
    else:
        status_payload["current_stage"] = "compare_w19_w20"
        _write_json_atomic(status_path, status_payload)
        t2 = time.perf_counter()
        compare_payload = _eval_w19_vs_w20_per_faction(
            data_dir=data_dir,
            out_json=cmp_json_path,
            episodes=eval_eps,
            seed_base=int(args.compare_seed_base),
            device_str=args.device,
            smoke=bool(args.smoke),
        )
        _record_stage("compare_w19_w20", "done", 0, round(time.perf_counter() - t2, 1))

    stage_manifest = _stage_onnx(
        stage_dir=stage_dir,
        compare_payload=compare_payload,
        auto_deploy_improved=bool(args.auto_deploy_improved),
        maa_coop_dir=Path(args.maa_coop_dir),
        smoke=bool(args.smoke),
    )
    _flush_report()

    # ── 阶段 3：Wave 20 混合转型接力对比评测 ──────────────────────────────────
    if w20_hybrid is not None and not args.force_eval:
        _log(f"⏭️ [w20_hybrid_eval] 复用已有 Wave 20 接力报告：{w20_hyb_path}")
        _record_stage("w20_hybrid_eval", "skipped_cached")
    else:
        status_payload["current_stage"] = "w20_hybrid_eval"
        _write_json_atomic(status_path, status_payload)
        cmd3 = [
            py, "-X", "utf8", "-u", str(ROOT_DIR / "eval_pivot_hybrid.py"),
            "--episodes", str(eval_eps),
            "--seed-base", str(args.seed_base),
            "--mode", "abyss",
            "--stack-boss-reward",
            "--pool", "coop",
            "--pt-map", str(w20_map_path),
            "--device", args.device,
            "--policies", "hybrid",
            "--json-out", str(w20_hyb_path),
        ]
        rc3, el3 = _run_step_subprocess(cmd3, stage_name="w20_hybrid_eval", log_path=work_dir / "stage3_w20_hybrid.log")
        _record_stage("w20_hybrid_eval", "done" if rc3 == 0 else "warn", rc3, el3)
        w20_hybrid = _read_json_if_exists(w20_hyb_path)
        _flush_report()

    # ── 阶段 4：新版 Pivot 全能通才混合蒸馏 + Stage 2 PPO 微调 ────────────────
    if args.skip_generalist:
        _record_stage("pivot_generalist_v311", "skipped_flag")
    else:
        ppo_done_already = False
        if distill_summary is not None:
            ppo_info = distill_summary.get("stage2_ppo") or {}
            final_onnx = Path(str(distill_summary.get("final_best_onnx") or ""))
            want_ppo = (0 if args.smoke else int(args.ppo_generalist_updates)) > 0
            ppo_done_already = bool(
                (ppo_info.get("returncode") == 0 and final_onnx.is_file()) if want_ppo else final_onnx.is_file()
            )

        if ppo_done_already and not args.force_eval:
            _log(f"⏭️ [pivot_generalist_v311] 检测到已完成产物：{distill_summary.get('final_best_onnx')}")
            _record_stage("pivot_generalist_v311", "skipped_completed")
        else:
            status_payload["current_stage"] = "pivot_generalist_v311"
            _write_json_atomic(status_path, status_payload)
            cmd4 = [
                py, "-X", "utf8", "-u", str(ROOT_DIR / "distill_pivot_generalist.py"),
                "--out-dir", gen_out_rel,
                "--device", args.device,
                "--teacher-source", str(w20_map_path),
                "--pool", "coop",
                "--stack-boss-reward",
                "--hidden-dim", "512",
                "--num-blocks", "4",
                "--no-fail-on-gate",
            ]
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
                    "--ppo-vf-warmup-updates", "20",
                    "--ppo-snapshot-interval", "100",
                    "--ppo-anchor-kl-coef", "0.025",
                    "--ppo-anchor-kl-end", "0.005",
                    "--ppo-anchor-early-mult", "0.15",
                ])
            rc4, el4 = _run_step_subprocess(
                cmd4,
                stage_name="pivot_generalist_v311",
                log_path=work_dir / "stage4_pivot_generalist.log",
            )
            _record_stage("pivot_generalist_v311", "done" if rc4 == 0 else "failed", rc4, el4)
            distill_summary = _read_json_if_exists(gen_out_dir / "distill_summary.json")
            if rc4 != 0:
                status_payload["state"] = "failed_pivot_generalist_v311"
                status_payload["finished_at"] = _now_str()
                _write_json_atomic(status_path, status_payload)
                _flush_report()
                return rc4

    status_payload["state"] = "completed"
    status_payload["current_stage"] = "done"
    status_payload["finished_at"] = _now_str()
    _write_json_atomic(status_path, status_payload)
    _flush_report()
    _log(f"🎉 Wave 20 (V3_1_1) 全部流水线阶段顺利完成！报告已写入：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
