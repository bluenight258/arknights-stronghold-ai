"""
===============================================================================
《明日方舟·卫戍协议：盟约》Pivot 混合转型策略离线对比评测脚本
===============================================================================

在完全相同的随机种子序列（相同地图、Ban 表、候选策略与商店抽样）上对比：
  - rule       : 纯规则专家基线（StrongholdRulePolicy）
  - pivot_rule : 转型前「先上本后碰牌 + 看核心锚点」+ 转型后规则（PivotRuleTeacher）
  - hybrid     : 转型前 PivotRuleTeacher + 命中核心立刻交棒阵营专精 RL 模型（ONNX 或 PT）
                 + 过渡期防误卖护栏（HybridPivotPolicy）

支持双后端：
  - .onnx（onnxruntime，默认，无需 PyTorch，本机开箱即用）
  - .pt  （torch 动态可选导入，供 5090 GPU 机器直接评测 Wave 18 / Wave 19 checkpoint）

示例：
  python -X utf8 stronghold_rl_ai/eval_pivot_hybrid.py --episodes 100 --mode abyss --stack-boss-reward --pool coop
  python -X utf8 stronghold_rl_ai/eval_pivot_hybrid.py --episodes 100 --pt-map w18 --stack-boss-reward --json-out out.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np

from combat_sim import WaveCatalog
from env import (
    OBS_DIM,
    StrongholdRLEnv,
    TOTAL_ROUNDS,
    V7_OBS_DIM,
    V8_OBS_DIM,
    normalize_faction_name,
)
from pivot_policy import (
    FACTION_TO_COOP_ONNX,
    FACTION_TO_SOLO_ONNX,
    FACTION_TO_W22_STAGING_ONNX,
    FACTION_TO_WAVE18_PT,
    FACTION_TO_WAVE19_PT,
    FACTION_TO_WAVE21_PT,
    FACTION_TO_WAVE22_PT,
    HybridPivotPolicy,
    PIVOT_CORE_CARDS,
    PivotRuleTeacher,
)
from rule_policy import StrongholdRulePolicy


# =============================================================================
# CJK 终端对齐辅助
# =============================================================================


def _display_width(text: str) -> int:
    w = 0
    for ch in text:
        w += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return w


def _pad_left(text: str, width: int) -> str:
    return " " * max(0, width - _display_width(text)) + text


def _pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


# =============================================================================
# 专精模型路由加载器（同时支持 ONNX 与可选 PyTorch PT，按需懒加载缓存）
# =============================================================================


def resolve_weight_map(
    *,
    pool: str,
    models_dir: Path,
    pt_map_arg: str,
    base_dir: Path = _THIS_DIR,
) -> dict[str, Path]:
    """解析 10 大阵营权重文件路径映射（支持 --pt-map w18|w19|json 或 --models-dir ONNX）。"""
    spec = (pt_map_arg or "").strip()
    raw_map: dict[str, str] = {}

    if spec:
        low = spec.lower()
        if low == "w18":
            raw_map = dict(FACTION_TO_WAVE18_PT)
        elif low == "w19":
            raw_map = dict(FACTION_TO_WAVE19_PT)
        elif low == "w21":
            raw_map = dict(FACTION_TO_WAVE21_PT)
        elif low == "w22":
            raw_map = dict(FACTION_TO_WAVE22_PT)
        elif spec.startswith("{"):
            parsed = json.loads(spec)
            if not isinstance(parsed, dict):
                raise ValueError("--pt-map 内联 JSON 必须是对象字典 {阵营: 路径}")
            raw_map = {str(k): str(v) for k, v in parsed.items()}
        else:
            json_path = Path(spec)
            if not json_path.is_file():
                alt = base_dir / spec
                if alt.is_file():
                    json_path = alt
                else:
                    raise FileNotFoundError(f"找不到 --pt-map 指定的 JSON 文件：{spec}")
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"--pt-map 文件内容必须是字典：{json_path}")
            raw_map = {str(k): str(v) for k, v in parsed.items()}

        resolved: dict[str, Path] = {}
        for k, v in raw_map.items():
            fac = normalize_faction_name(k)
            if fac not in PIVOT_CORE_CARDS:
                continue
            p = Path(v)
            if not p.is_absolute():
                p_base = base_dir / p
                p_mod = models_dir / p
                p = p_base if p_base.is_file() else (p_mod if p_mod.is_file() else p_base)
            resolved[fac] = p
        return resolved

    # 默认走 ONNX 目录（支持 coop / solo / w22_staging）
    if pool == "w22_staging":
        rel_tbl = FACTION_TO_W22_STAGING_ONNX
    elif pool == "solo":
        rel_tbl = FACTION_TO_SOLO_ONNX
    else:
        rel_tbl = FACTION_TO_COOP_ONNX
    return {fac: (models_dir / rel) for fac, rel in rel_tbl.items()}


class SpecialistRouter:
    """按阵营懒加载并缓存 ONNX / PT 专精模型，输出 (best_action, logits_np)。"""

    def __init__(self, weight_map: dict[str, Path], *, device: str = "auto") -> None:
        self.weight_map: dict[str, Path] = dict(weight_map)
        self.device_pref: str = str(device or "auto")
        self._onnx_cache: dict[str, Any] = {}
        self._pt_cache: dict[str, tuple[Any, Any]] = {}
        self._missing: set[str] = set()
        self._ort_mod: Any = None
        self._torch_mod: Any = None
        self._torch_device: Any = None
        self.loaded_factions: list[str] = []
        self.load_errors: dict[str, str] = {}

    def available_factions(self) -> list[str]:
        return [fac for fac, p in self.weight_map.items() if p.is_file()]

    def detect_obs_dim(self, default_dim: int = V7_OBS_DIM) -> int:
        """从首个存在的权重文件探测观测维度（2119=V8 / 1227=V7 / 879=V6）。"""
        for fac in self.weight_map:
            p = self.weight_map[fac]
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf == ".onnx":
                sess = self._get_onnx(fac, p)
                if sess is not None:
                    shp = sess.get_inputs()[0].shape
                    if len(shp) >= 2 and isinstance(shp[1], int):
                        return int(shp[1])
                    return default_dim
            elif suf == ".pt":
                item = self._get_pt(fac, p)
                if item is not None:
                    model_obj, _ = item
                    return int(getattr(model_obj, "obs_dim", default_dim))
        return default_dim

    def detect_is_v7(self, default_v7: bool = True) -> bool:
        """向下兼容：返回首个存在权重是否启用逐格选位（V7 或 V8）。"""
        dim = self.detect_obs_dim(default_dim=V7_OBS_DIM if default_v7 else OBS_DIM)
        return dim in (V7_OBS_DIM, V8_OBS_DIM)

    def _get_onnx(self, fac: str, path: Path) -> Any:
        if fac in self._onnx_cache:
            return self._onnx_cache[fac]
        if fac in self._missing:
            return None
        try:
            if self._ort_mod is None:
                import onnxruntime as ort

                self._ort_mod = ort
            opts = self._ort_mod.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = self._ort_mod.GraphOptimizationLevel.ORT_DISABLE_ALL
            sess = self._ort_mod.InferenceSession(
                str(path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._onnx_cache[fac] = sess
            if fac not in self.loaded_factions:
                self.loaded_factions.append(fac)
            return sess
        except Exception as exc:
            self._missing.add(fac)
            self.load_errors[fac] = f"ONNX 加载失败 ({path.name}): {exc}"
            return None

    def _get_pt(self, fac: str, path: Path) -> tuple[Any, Any] | None:
        if fac in self._pt_cache:
            return self._pt_cache[fac]
        if fac in self._missing:
            return None
        try:
            if self._torch_mod is None:
                import torch

                self._torch_mod = torch
                if self.device_pref == "auto":
                    self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                else:
                    self._torch_device = torch.device(self.device_pref)
            from model import StrongholdActorCritic

            torch = self._torch_mod
            dev = self._torch_device
            ckpt = torch.load(path, map_location=dev, weights_only=False)
            obs_dim = int(ckpt.get("obs_dim", V7_OBS_DIM))
            num_actions = int(ckpt.get("num_actions", 56 if obs_dim in (V7_OBS_DIM, V8_OBS_DIM) else 28))
            hidden_dim = int(ckpt.get("hidden_dim", ckpt.get("d_model", 384)))
            num_blocks = int(ckpt.get("num_blocks", 4))
            model_obj = StrongholdActorCritic(
                obs_dim=obs_dim,
                num_actions=num_actions,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
                use_hl_gauss_value=bool(ckpt.get("use_hl_gauss_value", False)),
                hl_num_bins=int(ckpt.get("hl_num_bins", 51)),
                use_aux_heads=bool(ckpt.get("use_aux_heads", False)),
                use_simba_norm=bool(ckpt.get("use_simba_norm", False)),
            ).to(dev)
            model_obj.load_pretrained_compatible(ckpt["model_state"])
            model_obj.eval()
            pair = (model_obj, dev)
            self._pt_cache[fac] = pair
            if fac not in self.loaded_factions:
                self.loaded_factions.append(fac)
            return pair
        except Exception as exc:
            self._missing.add(fac)
            self.load_errors[fac] = f"PT 加载失败 ({path.name}): {exc}"
            return None

    def __call__(
        self,
        faction: str,
        env: StrongholdRLEnv,
        obs: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, np.ndarray | None] | None:
        path = self.weight_map.get(faction)
        if path is None or not path.is_file():
            self._missing.add(faction)
            return None

        mask_bool = np.asarray(mask, dtype=np.bool_).reshape(-1)
        obs_f32 = np.asarray(obs, dtype=np.float32).reshape(-1)
        suf = path.suffix.lower()

        if suf == ".onnx":
            sess = self._get_onnx(faction, path)
            if sess is None:
                return None
            in_obs = sess.get_inputs()[0]
            in_mask = sess.get_inputs()[1]
            exp_obs = in_obs.shape[1] if len(in_obs.shape) >= 2 and isinstance(in_obs.shape[1], int) else obs_f32.shape[0]
            exp_act = in_mask.shape[1] if len(in_mask.shape) >= 2 and isinstance(in_mask.shape[1], int) else mask_bool.shape[0]
            if obs_f32.shape[0] != exp_obs or mask_bool.shape[0] != exp_act:
                self.load_errors[faction] = (
                    f"维度不匹配: env=({obs_f32.shape[0]},{mask_bool.shape[0]}) vs onnx=({exp_obs},{exp_act})"
                )
                self._missing.add(faction)
                return None
            outs = sess.run(
                None,
                {
                    in_obs.name: obs_f32[None, :],
                    in_mask.name: mask_bool[None, :],
                },
            )
            logits = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        elif suf == ".pt":
            item = self._get_pt(faction, path)
            if item is None:
                return None
            model_obj, dev = item
            if obs_f32.shape[0] != int(model_obj.obs_dim) or mask_bool.shape[0] != int(model_obj.num_actions):
                self.load_errors[faction] = (
                    f"维度不匹配: env=({obs_f32.shape[0]},{mask_bool.shape[0]}) "
                    f"vs pt=({model_obj.obs_dim},{model_obj.num_actions})"
                )
                self._missing.add(faction)
                return None
            torch = self._torch_mod
            with torch.no_grad():
                obs_t = torch.from_numpy(obs_f32).unsqueeze(0).to(dev)
                mask_t = torch.from_numpy(mask_bool).unsqueeze(0).to(dev)
                logits_t, _val = model_obj(obs_t, mask_t)
                logits = logits_t.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            return None

        valid = np.flatnonzero(mask_bool)
        if len(valid) == 0:
            return None
        best_act = int(
            max(
                (int(i) for i in valid),
                key=lambda i: (float(logits[i]) if np.isfinite(logits[i]) else -1e30, -i),
            )
        )
        return best_act, logits


# =============================================================================
# 环境构造与单策略评测循环（口径严格对齐 train.py _evaluate_loop）
# =============================================================================


def build_eval_env(
    *,
    data_dir: Path,
    mode: str,
    stack_boss_reward: bool,
    enable_tile_placement: bool,
    enable_v8_obs: bool = False,
) -> StrongholdRLEnv:
    """构造独立评测环境；solo 模式通过浅拷贝 catalog 切换 mode_single_20，绝不污染全局缓存。"""
    env = StrongholdRLEnv(
        data_dir=data_dir,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        stack_boss_reward=stack_boss_reward,
    )
    if mode == "solo":
        cat_copy = copy.copy(env.catalog)
        cat_copy.waves = WaveCatalog(data_dir, difficulty_mode="mode_single_20")
        env.catalog = cat_copy
    return env


def run_policy_eval(
    policy_name: str,
    *,
    data_dir: Path,
    episodes: int,
    seed_base: int,
    mode: str,
    stack_boss_reward: bool,
    pool: str,
    enable_tile_placement: bool,
    enable_v8_obs: bool = False,
    router: SpecialistRouter | None = None,
    transition_guard_rounds: int = 2,
) -> dict[str, Any]:
    """在固定种子 [seed_base, seed_base + episodes) 上评测单个策略并返回汇总字典。"""
    env = build_eval_env(
        data_dir=data_dir,
        mode=mode,
        stack_boss_reward=stack_boss_reward,
        enable_tile_placement=enable_tile_placement,
        enable_v8_obs=enable_v8_obs,
    )

    pivot_pool = "solo" if pool == "solo" else "coop"
    rule_pol = StrongholdRulePolicy() if policy_name == "rule" else None
    pivot_teacher = PivotRuleTeacher(pool=pivot_pool) if policy_name == "pivot_rule" else None
    hybrid_pol = (
        HybridPivotPolicy(
            specialist_fn=router,
            pool=pivot_pool,
            transition_guard_rounds=transition_guard_rounds,
            sync_env_focus=True,
        )
        if policy_name == "hybrid"
        else None
    )

    t0 = time.perf_counter()
    clears = 0
    r15_boss_clears = 0
    r14_boss_clears = 0
    stage2_any = 0
    stage2_focus = 0
    would_dies = 0
    illegal_actions = 0

    rounds: list[int] = []
    hps: list[int] = []
    levels: list[int] = []
    elites: list[int] = []
    main_layers_list: list[int] = []
    core_layers_list: list[int] = []
    leaks_list: list[int] = []
    hp_dmg_list: list[int] = []
    r15_dmg_list: list[float] = []
    gold_wasted_list: list[int] = []
    ethan_flips_list: list[int] = []
    pivot_rounds: list[int] = []

    tot_upg_triple = 0
    tot_freeze_triple = 0
    tot_sell_triple = 0
    tot_triple_buys = 0
    tot_guard_blocked = 0
    tot_spec_steps = 0
    tot_fb_steps = 0
    tot_teacher_steps = 0

    anchor_counter: Counter[str] = Counter()
    faction_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()

    for i in range(episodes):
        # 严防上一局 sync_env_focus 污染下一局的随机 Ban 表！
        env.focus_faction = None
        obs, info = env.reset(seed=seed_base + i)

        if rule_pol is not None:
            rule_pol.reset_episode_state()
        elif pivot_teacher is not None:
            pivot_teacher.reset()
        elif hybrid_pol is not None:
            hybrid_pol.reset()

        done = False
        while not done:
            mask = info["action_mask"]
            if rule_pol is not None:
                act = rule_pol.select_action(env)
            elif pivot_teacher is not None:
                act = pivot_teacher.select_action(env)
            elif hybrid_pol is not None:
                act, _meta = hybrid_pol.select_action(env, obs=obs, mask=mask)
            else:
                raise ValueError(f"未知策略名：{policy_name}")

            if act < 0 or act >= len(mask) or not bool(mask[act]):
                illegal_actions += 1
            obs, _rew, done, _, info = env.step(act)

        if info.get("cleared", False):
            clears += 1
        if info.get("r15_boss_cleared", False):
            r15_boss_clears += 1
        if info.get("r14_boss_cleared", False):
            r14_boss_clears += 1
        if info.get("would_have_died", False):
            would_dies += 1

        c_stages: dict[str, int] = info.get("core_stages") or {}
        if any(st >= 2 for st in c_stages.values()):
            stage2_any += 1

        locked_fac: str | None = None
        if pivot_teacher is not None:
            locked_fac = pivot_teacher.locked_faction
            if pivot_teacher.pivot_round is not None:
                pivot_rounds.append(int(pivot_teacher.pivot_round))
            if pivot_teacher.pivot_trigger_card:
                anchor_counter[pivot_teacher.pivot_trigger_card] += 1
            if locked_fac:
                faction_counter[locked_fac] += 1
            if pivot_teacher.pivot_reason:
                reason_counter[pivot_teacher.pivot_reason] += 1
            st = pivot_teacher.stats
            tot_upg_triple += int(st.get("upgrade_before_triple", 0))
            tot_freeze_triple += int(st.get("freeze_for_upgrade_triple", 0))
            tot_sell_triple += int(st.get("sell_for_upgrade_triple", 0))
            tot_triple_buys += int(st.get("triple_buys", 0))
        elif hybrid_pol is not None:
            locked_fac = hybrid_pol.locked_faction
            if hybrid_pol.pivot_round is not None:
                pivot_rounds.append(int(hybrid_pol.pivot_round))
            if hybrid_pol.pivot_trigger_card:
                anchor_counter[hybrid_pol.pivot_trigger_card] += 1
            if locked_fac:
                faction_counter[locked_fac] += 1
            if hybrid_pol.pivot_reason:
                reason_counter[hybrid_pol.pivot_reason] += 1
            st = hybrid_pol.stats
            tot_upg_triple += int(st.get("upgrade_before_triple", 0))
            tot_freeze_triple += int(st.get("freeze_for_upgrade_triple", 0))
            tot_sell_triple += int(st.get("sell_for_upgrade_triple", 0))
            tot_triple_buys += int(st.get("triple_buys", 0))
            tot_guard_blocked += int(st.get("guard_blocked", 0))
            tot_spec_steps += int(st.get("specialist_steps", 0))
            tot_fb_steps += int(st.get("fallback_steps", 0))
            tot_teacher_steps += int(st.get("teacher_steps", 0))
        else:
            best_cf = str(info.get("best_core_faction") or "")
            if best_cf:
                faction_counter[best_cf] += 1

        # 主阵营层数口径：已锁定阵营取该阵营层数；未锁定基线取终局最高档位核心阵营层数（若无则取最大核心层数）
        if locked_fac:
            main_l = int(env.layers.get(locked_fac, 0))
            if int(c_stages.get(locked_fac, 0)) >= 2:
                stage2_focus += 1
        else:
            best_cf = str(info.get("best_core_faction") or "")
            if best_cf:
                main_l = int(env.layers.get(best_cf, 0))
            else:
                main_l = max((int(env.layers.get(c, 0)) for c in env.catalog.core_covenants), default=0)
            if any(st >= 2 for st in c_stages.values()):
                stage2_focus += 1

        rounds.append(int(info["round"]))
        hps.append(int(info["hp"]))
        levels.append(int(info["level"]))
        elites.append(int(info["elites"]))
        main_layers_list.append(main_l)
        core_layers_list.append(int(info.get("core_layers", 0)))
        leaks_list.append(int(info.get("leaks", 0)))
        hp_dmg_list.append(int(info.get("hp_damage_taken", 0)))
        r15_dmg_list.append(float(info.get("r15_boss_dmg_ratio", 0.0)))
        gold_wasted_list.append(int(info.get("gold_wasted", 0)))
        ethan_flips_list.append(int(info.get("ethan_flips", 0)))

    elapsed = time.perf_counter() - t0
    denom = max(1, episodes)
    return {
        "policy": policy_name,
        "episodes": episodes,
        "elapsed_sec": round(elapsed, 2),
        "r15_boss_rate": round(r15_boss_clears / denom, 4),
        "clear_rate": round(clears / denom, 4),
        "r14_boss_rate": round(r14_boss_clears / denom, 4),
        "stage2_rate": round(stage2_any / denom, 4),
        "focus_stage2_rate": round(stage2_focus / denom, 4),
        "avg_main_layers": round(float(np.mean(main_layers_list)), 2),
        "avg_core_layers": round(float(np.mean(core_layers_list)), 2),
        "avg_round": round(float(np.mean(rounds)), 2),
        "avg_level": round(float(np.mean(levels)), 2),
        "avg_hp": round(float(np.mean(hps)), 2),
        "avg_elites": round(float(np.mean(elites)), 2),
        "avg_leaks": round(float(np.mean(leaks_list)), 2),
        "avg_hp_damage": round(float(np.mean(hp_dmg_list)), 2),
        "would_die_rate": round(would_dies / denom, 4),
        "avg_r15_boss_dmg": round(float(np.mean(r15_dmg_list)), 4),
        "avg_gold_wasted": round(float(np.mean(gold_wasted_list)), 2),
        "avg_ethan_flips": round(float(np.mean(ethan_flips_list)), 2),
        "illegal_actions": illegal_actions,
        "pivot_rate": round(len(pivot_rounds) / denom, 4),
        "avg_pivot_round": round(float(np.mean(pivot_rounds)), 2) if pivot_rounds else 0.0,
        "total_upgrade_before_triple": tot_upg_triple,
        "avg_upgrade_before_triple": round(tot_upg_triple / denom, 2),
        "total_freeze_for_upgrade_triple": tot_freeze_triple,
        "avg_freeze_for_upgrade_triple": round(tot_freeze_triple / denom, 2),
        "total_sell_for_upgrade_triple": tot_sell_triple,
        "avg_sell_for_upgrade_triple": round(tot_sell_triple / denom, 2),
        "total_triple_buys": tot_triple_buys,
        "avg_triple_buys": round(tot_triple_buys / denom, 2),
        "total_guard_blocked": tot_guard_blocked,
        "avg_guard_blocked": round(tot_guard_blocked / denom, 2),
        "teacher_steps": tot_teacher_steps,
        "specialist_steps": tot_spec_steps,
        "fallback_steps": tot_fb_steps,
        "pivot_reasons": dict(reason_counter.most_common()),
        "top_anchors": anchor_counter.most_common(8),
        "faction_dist": dict(faction_counter.most_common()),
    }


def print_summary_table(results: list[dict[str, Any]], *, header_note: str) -> None:
    print()
    print("=" * 138)
    print(f"卫戍协议 Pivot 混合转型策略对比评测 | {header_note}")
    print("=" * 138)
    cols = [
        ("策略", 12, "left"),
        ("R15过Boss", 9, "right"),
        ("通关%", 7, "right"),
        ("R14%", 7, "right"),
        ("主阵层", 7, "right"),
        ("6核率%", 7, "right"),
        ("均漏怪", 7, "right"),
        ("虚死%", 7, "right"),
        ("均转回", 7, "right"),
        ("升后碰", 8, "right"),
        ("锁等碰", 8, "right"),
        ("卖凑碰", 8, "right"),
        ("护栏拦", 8, "right"),
        ("耗时s", 7, "right"),
    ]
    head_line = " | ".join(
        _pad_right(name, w) if align == "left" else _pad_left(name, w) for name, w, align in cols
    )
    print(head_line)
    print("-" * len(head_line.encode("gbk", errors="replace")))

    for r in results:
        pivot_str = f"R{r['avg_pivot_round']:.2f}" if r["pivot_rate"] > 0 else "-"
        vals = [
            r["policy"],
            f"{100.0 * r['r15_boss_rate']:5.1f}%",
            f"{100.0 * r['clear_rate']:5.1f}%",
            f"{100.0 * r['r14_boss_rate']:5.1f}%",
            f"{r['avg_main_layers']:6.1f}",
            f"{100.0 * r['stage2_rate']:5.1f}%",
            f"{r['avg_leaks']:5.2f}",
            f"{100.0 * r['would_die_rate']:5.1f}%",
            pivot_str,
            f"{r['total_upgrade_before_triple']}({r['avg_upgrade_before_triple']:.1f})",
            f"{r['total_freeze_for_upgrade_triple']}({r['avg_freeze_for_upgrade_triple']:.1f})",
            f"{r['total_sell_for_upgrade_triple']}({r['avg_sell_for_upgrade_triple']:.1f})",
            f"{r['total_guard_blocked']}({r['avg_guard_blocked']:.1f})",
            f"{r['elapsed_sec']:5.1f}",
        ]
        line = " | ".join(
            _pad_right(v, w) if align == "left" else _pad_left(v, w)
            for v, (_n, w, align) in zip(vals, cols)
        )
        print(line)

    print("=" * 138)
    for r in results:
        print(
            f"[{r['policy']}] 均回={r['avg_round']:.2f}/{TOTAL_ROUNDS} | 均本={r['avg_level']:.2f} | "
            f"均血={r['avg_hp']:.1f} | 精锐={r['avg_elites']:.2f} | R15Boss伤={100.0 * r['avg_r15_boss_dmg']:.1f}% | "
            f"废金={r['avg_gold_wasted']:.1f} | 伊桑翻={r['avg_ethan_flips']:.2f} | 非法动作={r['illegal_actions']}"
        )
        if r["pivot_reasons"]:
            rs = ", ".join(f"{k}:{v}" for k, v in r["pivot_reasons"].items())
            print(f"  转型触发分布: {rs} (覆盖率 {100.0 * r['pivot_rate']:.1f}%)")
        if r["top_anchors"]:
            ta = ", ".join(f"{name}:{cnt}" for name, cnt in r["top_anchors"])
            print(f"  锚点卡 Top 8: {ta}")
        if r["faction_dist"]:
            fd = ", ".join(f"{fac}:{cnt}" for fac, cnt in r["faction_dist"].items())
            label = "锁阵营分布" if r["policy"] != "rule" else "终局主阵营"
            print(f"  {label}: {fd}")
        if r["policy"] == "hybrid":
            print(
                f"  交棒步数: teacher={r['teacher_steps']} | specialist={r['specialist_steps']} | "
                f"rule_fallback={r['fallback_steps']}"
            )
    print()


def main(argv: list[str] | None = None) -> int:
    default_models_dir = _THIS_DIR.parent / "stronghold_maa" / "models"
    parser = argparse.ArgumentParser(description="卫戍协议 Pivot 混合转型策略离线对比评测")
    parser.add_argument("--episodes", type=int, default=100, help="评测局数（默认 100）")
    parser.add_argument("--seed-base", type=int, default=202600, help="固定起始随机种子（默认 202600）")
    parser.add_argument("--mode", choices=("abyss", "solo"), default="abyss", help="波次难度模式：abyss(mode_multi_abyss) 或 solo(mode_single_20)")
    parser.add_argument("--stack-boss-reward", action="store_true", help="启用 R1–R14 锁 1 血叠层决战模式")
    parser.add_argument("--pool", choices=("coop", "solo", "w22_staging"), default="coop", help="阵营先验与默认 ONNX 模型池（coop/solo/w22_staging）")
    parser.add_argument("--models-dir", type=str, default=str(default_models_dir), help="ONNX 权重根目录")
    parser.add_argument("--pt-map", type=str, default="", help="可选权重映射：w18 | w19 | w21 | w22 | JSON 文件路径 | 内联 JSON 字典")
    parser.add_argument("--policies", type=str, default="rule,pivot_rule,hybrid", help="逗号分隔策略列表：rule,pivot_rule,hybrid")
    parser.add_argument("--json-out", type=str, default="", help="可选导出 JSON 报告路径")
    parser.add_argument("--data-dir", type=str, default=str(_THIS_DIR / "data"), help="游戏数据目录")
    parser.add_argument("--transition-guard-rounds", type=int, default=2, help="交棒后防误卖过渡护栏回合数（默认 2）")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch .pt 推理设备（auto/cpu/cuda）")
    parser.add_argument("--v6", action="store_true", help="强制使用 V6 阵型模式（默认自动探测/V7 逐格摆位）")
    args = parser.parse_args(argv)

    episodes = max(1, int(args.episodes))
    seed_base = int(args.seed_base)
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    policies = [
        p.strip()
        for p in str(args.policies).replace("，", ",").split(",")
        if p.strip()
    ]
    valid_policies = {"rule", "pivot_rule", "hybrid"}
    for p in policies:
        if p not in valid_policies:
            raise ValueError(f"不支持的策略名 '{p}'，可选：{sorted(valid_policies)}")

    router: SpecialistRouter | None = None
    detected_dim = OBS_DIM if bool(args.v6) else V7_OBS_DIM
    enable_v7 = not bool(args.v6)
    enable_v8 = False
    if "hybrid" in policies:
        wmap = resolve_weight_map(
            pool=args.pool,
            models_dir=models_dir,
            pt_map_arg=args.pt_map,
            base_dir=_THIS_DIR,
        )
        router = SpecialistRouter(wmap, device=args.device)
        avail = router.available_factions()
        if avail:
            if not args.v6:
                detected_dim = router.detect_obs_dim(default_dim=V7_OBS_DIM)
                enable_v8 = (detected_dim == V8_OBS_DIM)
                enable_v7 = detected_dim in (V7_OBS_DIM, V8_OBS_DIM)
            print(f"已发现 {len(avail)}/10 个阵营专精权重 (obs={detected_dim}): {', '.join(avail)}")
        else:
            print(f"警告：未在指定位置找到任何专精权重（models_dir={models_dir}, pt_map={args.pt_map!r}），hybrid 将全部回退规则策略。")

    results: list[dict[str, Any]] = []
    for pol in policies:
        res = run_policy_eval(
            pol,
            data_dir=data_dir,
            episodes=episodes,
            seed_base=seed_base,
            mode=args.mode,
            stack_boss_reward=bool(args.stack_boss_reward),
            pool=args.pool,
            enable_tile_placement=enable_v7,
            enable_v8_obs=enable_v8,
            router=router,
            transition_guard_rounds=int(args.transition_guard_rounds),
        )
        results.append(res)

    if router is not None and router.load_errors:
        print("模型加载警告：")
        for fac, msg in router.load_errors.items():
            print(f"  - {fac}: {msg}")

    arch_str = f"V8({V8_OBS_DIM}/56)" if enable_v8 else (f"V7({V7_OBS_DIM}/56)" if enable_v7 else f"V6({OBS_DIM}/28)")
    header_note = (
        f"局数={episodes} | 种子={seed_base}–{seed_base + episodes - 1} | "
        f"难度={args.mode} | stack_boss={bool(args.stack_boss_reward)} | "
        f"pool={args.pool} | 架构={arch_str}"
    )
    print_summary_table(results, header_note=header_note)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "episodes": episodes,
                "seed_base": seed_base,
                "mode": args.mode,
                "stack_boss_reward": bool(args.stack_boss_reward),
                "pool": args.pool,
                "models_dir": str(models_dir),
                "pt_map": args.pt_map,
                "enable_tile_placement": enable_v7,
                "transition_guard_rounds": int(args.transition_guard_rounds),
                "policies": policies,
            },
            "available_specialists": router.available_factions() if router else [],
            "load_errors": router.load_errors if router else {},
            "results": results,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"评测结果已写入：{out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
