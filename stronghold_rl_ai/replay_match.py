"""
===============================================================================
《明日方舟·卫戍协议》V2 高保真对局日志与战术复盘生成器（replay_match.py）
===============================================================================
功能：
  1. 在相同随机种子（相同地图、相同 5+5 禁选、相同初始发牌与波次）下，对比评测
     V2 强化学习模型（best.pt）与 V2 规则老师（TeacherPolicy）的 100 局战术统计：
     - 通关率 / 均回 / 均血 / 精锐数 / 穿戴装备数 / 精锐装备合成数 / 叠层 / 废钱
     - 3 种阵型选择分布（均衡高台 / 前压集火 / 蓝门铁桶）
     - 10 张官方地图分图通关率 + 阵亡回合分布
  2. 自动挑选 1 局「RL 完胜而老师翻车」的经典运营局 + 1 局「RL 惜败翻车」的诊断局，
     输出逐回合运营流水、7x4 真实地图站位俯视图（含高台 H / 封锁地面 S / 路径 . / 朝向箭头）、
     敌人波次清单与逐波战斗战报！
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    BOARD_COLS,
    BOARD_TILE_COUNT,
    NUM_STRAT_CANDIDATES,
    SHOP_SLOTS,
    STRAT_META,
    StrongholdRLEnv,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
    normalize_faction_name,
)
from teacher import TeacherPolicy

FACING_ARROW = {"right": "→", "left": "←", "down": "↓", "up": "↑"}
POSTURE_CN = {
    ACT_END_BALANCED: "均衡高台(balanced)",
    ACT_END_FRONTPUSH: "前压集火(front_push)",
    ACT_END_TURTLE: "蓝门铁桶(blue_turtle)",
}
STRATEGY_CN = {sid: meta[1] for sid, meta in STRAT_META.items()}


def describe_action(env: StrongholdRLEnv, action: int) -> str:
    if ACT_PICK_STRAT_START <= action < ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES:
        idx = action - ACT_PICK_STRAT_START
        sid = env.strategy_candidates[idx] if idx < len(env.strategy_candidates) else ""
        return f"开局选策略「{STRATEGY_CN.get(sid, sid)}」"
    if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
        c = env.shop[action - ACT_BUY_START]
        eff_price = env._effective_card_price(c)
        if env.in_promo_shop or c.price == 0:
            tag = "[晋升0元]"
        elif eff_price != c.price:
            tag = f"[{eff_price}费(原{c.price})]"
        else:
            tag = f"[{eff_price}费]"
        kind = "装备" if c.kind == "equipment" else f"{c.tier}阶"
        return f"买{kind}「{c.name}」{tag}"
    if action == ACT_UPGRADE:
        return f"升本({env.level}->{env.level + 1},花{env.upgrade_cost}费)"
    if action == ACT_REFRESH:
        cost = "免费" if env.free_refreshes > 0 else f"{env.refresh_cost}费"
        return f"刷店({cost})"
    if action == ACT_FREEZE:
        return "取消冻结" if env.frozen else "冻结商店"
    if ACT_SELL_START <= action < ACT_SELL_START + BENCH_CAPACITY:
        idx = action - ACT_SELL_START
        if 0 <= idx < len(env.bench):
            u = env.bench[idx]
            star = "★" if u.elite else ""
            return f"卖备战「{u.spec.name}{star}」(+{u.sell_value()}费)"
        return f"卖备战#{idx}(空)"
    if action == ACT_EQUIP_DPS:
        return "穿攻装给主C"
    if action == ACT_EQUIP_TANK:
        return "穿防装给主坦"
    if action == ACT_SELL_EQUIP:
        return "卖多余装备"
    if action in POSTURE_CN:
        return "进入逐格摆位" if getattr(env, "enable_tile_placement", False) else f"开打[{POSTURE_CN[action]}]"
    if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT:
        row, col = divmod(action - ACT_PLACE_START, BOARD_COLS)
        u_name = ""
        if getattr(env, "in_placement_phase", False) and len(env._placed_this_wave) < len(env._pending_place_units):
            u_name = env._pending_place_units[len(env._placed_this_wave)].name
        return f"摆位「{u_name}」->({col},{row})" if u_name else f"摆位->({col},{row})"
    return f"动作#{action}"


SPECIAL_TAG = {"infection": "红", "speedup": "蓝", "mire": "沼", "hide": "隐"}


def render_board_ascii(env: StrongholdRLEnv) -> list[str]:
    """绘制 7x4 真实地图站位图：显示地形(H高台/S封锁/.路径/红蓝沼隐特殊格/X障碍)与已部署干员编号及朝向。"""
    md = env.map_data
    placed_map = {(p.col, p.row): (i + 1, p) for i, p in enumerate(env.last_placement.placed)}
    lines = ["    列:   c0       c1       c2       c3       c4       c5       c6"]
    for row in range(4):
        row_cells = []
        for col in range(7):
            tile = md.tiles.get((col, row))
            if tile is None:
                cell_str = "  [XXXX]"
            else:
                t_ch = SPECIAL_TAG.get(tile.special_terrain) or ("H" if tile.is_high else ("S" if tile.is_sealed_ground else "."))
                if (col, row) in placed_map:
                    idx, pu = placed_map[(col, row)]
                    arr = FACING_ARROW.get(pu.facing, "?")
                    role = "奶" if pu.unit.is_healer else ("近" if pu.unit.is_melee else "远")
                    cell_str = f"{t_ch}:{idx:02d}{role}{arr} "
                else:
                    cell_str = f"  [{t_ch}   ]"
            row_cells.append(f"{cell_str:<8}")
        lines.append(f"    r{row}: " + " ".join(row_cells))
    return lines


def summarize_wave(spawns) -> str:
    cnt = Counter()
    bosses = set()
    flyers = set()
    for sp in spawns:
        cnt[sp.enemy.name] += 1
        if sp.enemy.is_boss:
            bosses.add(sp.enemy.name)
        if sp.enemy.flying:
            flyers.add(sp.enemy.name)
    parts = []
    for name, n in cnt.most_common(6):
        tag = "[首领]" if name in bosses else ("[飞行]" if name in flyers else "")
        parts.append(f"{name}{tag}x{n}")
    if len(cnt) > 6:
        parts.append(f"等共{len(spawns)}只")
    return "、".join(parts)


def run_policy_episode(
    env: StrongholdRLEnv,
    seed: int,
    *,
    model: Any | None = None,
    device: Any | None = None,
    teacher: TeacherPolicy | None = None,
    record_log: bool = False,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    done = False
    posture_counts = Counter()
    round_logs: list[dict[str, Any]] = []
    cur_actions: list[str] = []
    cur_round = 1
    cur_start_money = env.money
    cur_start_hp = env.hp
    cur_spawns = env.current_spawns
    cur_preview = env.current_preview
    level_snap = env.level
    money_left = env.money
    posture_label = POSTURE_CN[ACT_END_BALANCED]

    predict_fn = None
    if model is not None and device is not None:
        from model import predict_single as predict_fn

    while not done:
        mask = info["action_mask"]
        if model is not None and device is not None and predict_fn is not None:
            act = predict_fn(model, obs, mask, device, deterministic=True)
        elif teacher is not None:
            act = teacher.select_action(env)
        else:
            raise ValueError("必须提供 model 或 teacher")

        if record_log:
            cur_actions.append(describe_action(env, act))

        was_in_strat_pick = bool(env.in_strategy_pick)
        was_end_trigger = act in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE)
        if was_end_trigger:
            posture_counts[act] += 1
            level_snap = env.level
            money_left = env.money
            posture_label = "V7模型逐格选位" if getattr(env, "enable_tile_placement", False) else POSTURE_CN[act]

        prev_round = env.round_num
        obs, rew, done, _, info = env.step(act)
        # Turn-0 策略选择会改写初始最大血量与 R1 资金（如老鲤存钱、拜松23血、大特等），选完策略后刷新本回合起始血钱
        if was_in_strat_pick and (not env.in_strategy_pick):
            cur_start_money = env.money
            cur_start_hp = env.hp

        round_settled = (env.round_num != prev_round) or done

        if round_settled and record_log:
            # 此时 _auto_select_roster() 已完成排阵，env.board 为本波真实上场阵容，env._covenant_counts() 含整备区远见/奇迹/投资人
            board_for_round = list(env.board)
            counts = env._covenant_counts()
            active = env._active_covenants(counts)
            active_str = "、".join(
                f"{c}({counts[c]}人/{env.layers.get(c, 0)}层)"
                for c, _ in sorted(active, key=lambda x: env.layers.get(x[0], 0), reverse=True)
            ) or "无"
            units_desc = []
            used_bu_ids: set[int] = set()
            for idx, pu in enumerate(env.last_placement.placed, 1):
                terrain_cn = "高台H" if pu.is_high else ("封锁S" if pu.is_sealed_ground else "路径G")
                star = "★" if pu.unit.elite else ""
                arr = FACING_ARROW.get(pu.facing, "?")
                # 找回穿戴的装备名（按实例防同名重复单位撞衫）
                eq_names = []
                for bi, bu in enumerate(board_for_round):
                    if bi not in used_bu_ids and bu.spec.name == pu.unit.name and bu.elite == pu.unit.elite:
                        eq_names = [f"{e.spec.name}{'★' if e.elite else ''}" for e in bu.equips]
                        used_bu_ids.add(bi)
                        break
                eq_txt = f" 装[{','.join(eq_names)}]" if eq_names else ""
                units_desc.append(
                    f"#{idx:02d} {pu.unit.name}{star}({pu.unit.tier}阶) @({pu.col},{pu.row}){terrain_cn}{arr} 攻{int(pu.unit.atk)} 阻{pu.unit.block}{eq_txt}"
                )

            round_logs.append(
                {
                    "round": cur_round,
                    "level": level_snap,
                    "start_money": cur_start_money,
                    "end_money": money_left,
                    "hp_before": cur_start_hp,
                    "hp_after": env.hp,
                    "posture": posture_label,
                    "actions": list(cur_actions),
                    "wave_str": summarize_wave(cur_spawns),
                    "wave_preview": cur_preview,
                    "combat": env.last_combat,
                    "placement": env.last_placement,
                    "board_ascii": render_board_ascii(env),
                    "units_desc": units_desc,
                    "active_cov": active_str,
                }
            )
            cur_actions = []
            cur_round = env.round_num
            cur_start_money = env.money
            cur_start_hp = env.hp
            cur_spawns = env.current_spawns
            cur_preview = env.current_preview

    return {
        "seed": seed,
        "map_id": env.map_data.map_id,
        "map_name": env.map_data.name,
        "high_cnt": len(env.map_data.high_tiles),
        "sealed_cnt": len(env.map_data.ground_safe_tiles),
        "strategy": STRATEGY_CN.get(env.strategy_id, env.strategy_id),
        "banned_core": sorted(env.banned_core),
        "cleared": info["cleared"],
        "round": info["round"],
        "level": info["level"],
        "hp": info["hp"],
        "elites": info["elites"],
        "equip_worn": info["equip_worn"],
        "equip_merged": info["equip_merged"],
        "total_layers": info["total_layers"],
        "active_covenants": info["active_covenants"],
        "core_stages": dict(info.get("core_stages") or {}),
        "defender_placements": int(info.get("defender_placements", 0)),
        "defender_sealed": int(info.get("defender_sealed", 0)),
        "ranged_placements": int(info.get("ranged_placements", 0)),
        "ranged_high": int(info.get("ranged_high", 0)),
        "gold_wasted": info["gold_wasted"],
        "frozen_exempt_gold": int(info.get("frozen_exempt_gold", 0)),
        "frozen_exempt_rounds": int(info.get("frozen_exempt_rounds", 0)),
        "leaks": info["leaks"],
        "posture_counts": posture_counts,
        "round_logs": round_logs,
    }


def format_match_replay(title: str, rec: dict[str, Any], key_rounds_only: bool = False) -> str:
    out: list[str] = []
    status = f"通关成功 (剩{rec['hp']}血)" if rec["cleared"] else f"倒在第 {rec['round']} 回合 (0血)"
    out.append("=" * 84)
    out.append(f"【{title}】 Seed={rec['seed']} | 结果：{status}")
    out.append(
        f"地图：{rec['map_id']} {rec['map_name']}（高台H={rec['high_cnt']}格 / 封锁地面S={rec['sealed_cnt']}格）"
        f" | 策略：{rec['strategy']}"
    )
    out.append(f"本局禁用核心盟约：{'、'.join(rec['banned_core'])}")
    out.append(
        f"终局总览：精锐={rec['elites']} | 穿戴装备={rec['equip_worn']}（二合一精锐装={rec['equip_merged']}）"
        f" | 盟约={rec['active_covenants']}个/{rec['total_layers']}层 | 总漏怪={rec['leaks']}"
        f" | 浪费金币={rec['gold_wasted']} | 锁核免罚={rec.get('frozen_exempt_rounds', 0)}次({rec.get('frozen_exempt_gold', 0)}金)"
    )
    out.append("=" * 84)

    logs = rec["round_logs"]
    for idx, rl in enumerate(logs):
        r = rl["round"]
        cb = rl["combat"]
        pl = rl["placement"]
        is_key = (
            (not key_rounds_only)
            or r in (1, 4, 7, 10, 12, 13, 14, 15)
            or cb.leaks > 0
            or idx == len(logs) - 1
        )
        leak_flag = f"⚠ 漏怪{cb.leaks}只(-{cb.hp_damage}血)" if cb.leaks > 0 else "✓ 零漏完防"
        out.append(
            f"\n--- R{r:02d} | {rl['level']}本 | 资金:{rl['start_money']}->剩{rl['end_money']} | 血量:{rl['hp_before']}->{rl['hp_after']} | {rl['posture']} ---"
        )
        out.append(f"  运营操作：{' -> '.join(rl['actions'])}")
        out.append(
            f"  敌方波次：{rl['wave_str']}（均防{int(rl['wave_preview'].avg_def)} 均抗{int(rl['wave_preview'].avg_res)} 远程占比{rl['wave_preview'].ranged_ratio*100:.0f}%）"
        )
        out.append(
            f"  战斗结算：{leak_flag} | 击杀 {cb.killed}/{cb.total_enemies} | 我方阵亡 {cb.operator_deaths} 次 | 耗时 {cb.duration_sec:.1f}s"
            f" | 路径覆盖 {pl.route_coverage_ratio*100:.0f}% (高台用{pl.high_ground_used}/封锁用{pl.sealed_ground_used}/阻挡{pl.total_ground_block}/奶保前排{pl.healer_covered_blockers})"
        )
        out.append(f"  激活盟约：{rl['active_cov']}")
        if is_key:
            out.append("  [地图站位俯视图] (H=高台 S=封锁地面 .=路径 X=障碍)")
            out.extend(rl["board_ascii"])
            for ud in rl["units_desc"]:
                out.append(f"    {ud}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="《卫戍协议》V2 对局日志与战术复盘")
    parser.add_argument("--checkpoint", type=str, default="runs/v2_tactical/checkpoints/best.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=90000)
    parser.add_argument("--out", type=str, default="runs/v2_tactical/replay_report.txt")
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError(f"--episodes 必须 >= 1，当前为 {args.episodes}")

    import torch
    from model import StrongholdActorCritic

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    meta = ckpt.get("meta") or {}
    model = StrongholdActorCritic(
        obs_dim=int(ckpt["obs_dim"]),
        num_actions=int(ckpt["num_actions"]),
        hidden_dim=int(ckpt.get("hidden_dim", 384)),
        num_blocks=int(ckpt.get("num_blocks", 4)),
        use_hl_gauss_value=bool(ckpt.get("use_hl_gauss_value", meta.get("use_hl_gauss_value", False))),
        hl_num_bins=int(ckpt.get("hl_num_bins", meta.get("hl_num_bins", 51))),
        use_aux_heads=bool(ckpt.get("use_aux_heads", meta.get("use_aux_heads", False))),
        use_simba_norm=bool(ckpt.get("use_simba_norm", meta.get("use_simba_norm", False))),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    teacher = TeacherPolicy()
    is_v8 = int(ckpt["obs_dim"]) == V8_OBS_DIM and int(ckpt["num_actions"]) == V8_NUM_ACTIONS
    is_v7 = is_v8 or (int(ckpt["obs_dim"]) == V7_OBS_DIM and int(ckpt["num_actions"]) == V7_NUM_ACTIONS)
    focus_fac = normalize_faction_name(meta.get("focus_faction"))
    excl_facs = tuple(
        x for x in (normalize_faction_name(s) for s in (meta.get("exclude_factions") or ())) if x
    )
    pure_outcome = bool(meta.get("pure_outcome_reward", False))
    if "stage2_focus_weight" in meta and meta["stage2_focus_weight"] is not None:
        s2_weight = float(meta["stage2_focus_weight"])
    else:
        s2_weight = 0.0 if pure_outcome else (1.5 if focus_fac else 0.0)
    force_strat = str(meta.get("force_strategy") or "").strip() or None
    force_prob = float(meta.get("force_strategy_prob", 0.0) or 0.0) if force_strat else 0.0
    env = StrongholdRLEnv(
        seed=0,
        focus_faction=focus_fac,
        exclude_factions=excl_facs,
        allowed_strategies=meta.get("allowed_strategies") or None,
        stage2_focus_weight=s2_weight,
        greedy_stack_mode=bool(meta.get("greedy_stack_mode", False)),
        enable_tile_placement=is_v7,
        enable_v8_obs=is_v8,
        force_strategy=force_strat,
        force_strategy_prob=force_prob,
        upgrade_elite_gate=bool(meta.get("upgrade_elite_gate", False)),
        pure_outcome_reward=pure_outcome,
        stack_boss_reward=bool(meta.get("stack_boss_reward", False)),
        smooth_boss_reward=bool(meta.get("smooth_boss_reward", False)),
    )

    rl_stats: list[dict[str, Any]] = []
    tc_stats: list[dict[str, Any]] = []
    for i in range(args.episodes):
        sd = args.seed_base + i
        rl_stats.append(run_policy_episode(env, sd, model=model, device=device, record_log=False))
        tc_stats.append(run_policy_episode(env, sd, teacher=teacher, record_log=False))

    lines: list[str] = []
    lines.append("####################################################################################")
    lines.append(f"《卫戍协议》V2 高保真 100 局同种子正面复盘对比（Seed {args.seed_base}..{args.seed_base + args.episodes - 1}）")
    lines.append("####################################################################################")

    for name, arr in [("V2 规则老师", tc_stats), ("V2 强化学习 AI (best.pt)", rl_stats)]:
        n = len(arr)
        p_tot = Counter()
        for x in arr:
            p_tot.update(x["posture_counts"])
        p_sum = max(1, sum(p_tot.values()))
        loss_rounds = Counter(x["round"] for x in arr if not x["cleared"])
        lines.append(f"\n▶ 【{name}】")
        lines.append(
            f"  通关率: {sum(x['cleared'] for x in arr)/n*100:5.1f}% | 均回: {sum(x['round'] for x in arr)/n:5.2f}/15"
            f" | 均血: {sum(x['hp'] for x in arr)/n:4.1f} | 总漏怪均值: {sum(x['leaks'] for x in arr)/n:4.1f}"
        )
        lines.append(
            f"  均精锐: {sum(x['elites'] for x in arr)/n:4.2f} | 均穿装备: {sum(x['equip_worn'] for x in arr)/n:4.2f}"
            f" (精锐装合成 {sum(x['equip_merged'] for x in arr)/n:4.2f}) | 均叠层: {sum(x['total_layers'] for x in arr)/n:5.1f}"
            f" | 均浪费金币: {sum(x['gold_wasted'] for x in arr)/n:4.2f}"
            f" | 均锁核免罚: {sum(x.get('frozen_exempt_rounds', 0) for x in arr)/n:4.2f}次({sum(x.get('frozen_exempt_gold', 0) for x in arr)/n:4.2f}金)"
        )
        lines.append(
            f"  阵型占比: 均衡高台 {p_tot[ACT_END_BALANCED]/p_sum*100:4.1f}% | 前压集火 {p_tot[ACT_END_FRONTPUSH]/p_sum*100:4.1f}%"
            f" | 蓝门铁桶 {p_tot[ACT_END_TURTLE]/p_sum*100:4.1f}%"
        )
        if loss_rounds:
            lr_str = "、".join(f"R{r}:{c}局" for r, c in sorted(loss_rounds.items()))
            lines.append(f"  阵亡回合分布: {lr_str}")

    # AI 自悟打法生态统计（10大核心阵营3/6核激活、构筑形态、均本/精锐/装备、自悟摆位重装踩封锁与远程上高台）
    lines.append("\n▶ 【AI 自悟打法生态统计（RL AI）】")
    n_rl = max(1, len(rl_stats))
    pure_6c = sum(1 for x in rl_stats if any(st >= 2 for st in x["core_stages"].values()))
    dual_3c = sum(
        1
        for x in rl_stats
        if (not any(st >= 2 for st in x["core_stages"].values()))
        and sum(1 for st in x["core_stages"].values() if st >= 1) >= 2
    )
    flex_mix = len(rl_stats) - pure_6c - dual_3c
    def_pl = sum(x["defender_placements"] for x in rl_stats)
    def_sl = sum(x["defender_sealed"] for x in rl_stats)
    rng_pl = sum(x["ranged_placements"] for x in rl_stats)
    rng_hi = sum(x["ranged_high"] for x in rl_stats)
    lines.append(
        f"  构筑形态分布: 纯6核 {pure_6c/n_rl*100:5.1f}% ({pure_6c}局) | 双3核 {dual_3c/n_rl*100:5.1f}% ({dual_3c}局) | 单3/混搭 {flex_mix/n_rl*100:5.1f}% ({flex_mix}局)"
    )
    lines.append(
        f"  经济与成型均值: 均本 {sum(x['level'] for x in rl_stats)/n_rl:.2f} | 均精锐 {sum(x['elites'] for x in rl_stats)/n_rl:.2f} | 均穿装 {sum(x['equip_worn'] for x in rl_stats)/n_rl:.2f}"
    )
    lines.append(
        f"  自悟摆位生态: 重装踩封锁格 {def_sl}/{def_pl} ({def_sl/max(1, def_pl)*100:4.1f}%) | 远程上高台 {rng_hi}/{rng_pl} ({rng_hi/max(1, rng_pl)*100:4.1f}%)"
    )
    lines.append("  10 大核心阵营激活占比（3核 / 6核）:")
    for fc in env.catalog.core_covenants:
        c3 = sum(1 for x in rl_stats if x["core_stages"].get(fc, 0) >= 1)
        c6 = sum(1 for x in rl_stats if x["core_stages"].get(fc, 0) >= 2)
        lines.append(f"    {fc:<6}: 3核 {c3/n_rl*100:5.1f}% ({c3:3d}局) | 6核 {c6/n_rl*100:5.1f}% ({c6:3d}局)")

    # 分开局策略选用率与通关率统计（揭晓 AI 眼中的 T0 开局策略！）
    lines.append("\n▶ 【V5 开局策略选用率与分策略通关率统计（RL AI）】")
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for r in rl_stats:
        by_strat.setdefault(r["strategy"], []).append(r)
    for sk, arr in sorted(by_strat.items(), key=lambda kv: len(kv[1]), reverse=True):
        sc = sum(x["cleared"] for x in arr) / len(arr) * 100
        lines.append(f"  {sk:<22} : 选用 {len(arr):2d} 次 | 通关率 {sc:5.1f}% | 均回 {sum(x['round'] for x in arr)/len(arr):5.2f}")

    # 分地图通关率对比
    lines.append("\n▶ 【10 张官方地图分图通关率对比（RL AI vs 规则老师）】")
    by_map_rl: dict[str, list[dict[str, Any]]] = {}
    by_map_tc: dict[str, list[dict[str, Any]]] = {}
    for r, t in zip(rl_stats, tc_stats):
        key = f"{r['map_id']} {r['map_name']} (H={r['high_cnt']},S={r['sealed_cnt']})"
        by_map_rl.setdefault(key, []).append(r)
        by_map_tc.setdefault(key, []).append(t)
    for k in sorted(by_map_rl.keys()):
        ra, ta = by_map_rl[k], by_map_tc[k]
        rc = sum(x["cleared"] for x in ra) / len(ra) * 100
        tc = sum(x["cleared"] for x in ta) / len(ta) * 100
        lines.append(f"  {k:<32} (共{len(ra):2d}局): RL {rc:5.1f}%  vs  老师 {tc:5.1f}%  ({rc - tc:+5.1f}%)")

    # 挑选 1 局「RL 完胜而老师阵亡」的高光局（优先选有高台 H 且有装备与高精锐的局）
    win_candidates = [
        (r, t) for r, t in zip(rl_stats, tc_stats)
        if r["cleared"] and (not t["cleared"]) and r["high_cnt"] >= 3
    ]
    if not win_candidates:
        win_candidates = [(r, t) for r, t in zip(rl_stats, tc_stats) if r["cleared"] and not t["cleared"]]
    win_candidates.sort(key=lambda pair: (pair[0]["hp"], pair[0]["equip_worn"], pair[0]["elites"]), reverse=True)
    win_seed = win_candidates[0][0]["seed"] if win_candidates else args.seed_base

    # 挑选 1 局「RL 惜败阵亡（优先 R14/R15 或高台图）」的诊断复盘局；若 100% 全胜则挑剩余血量最低的险胜局
    loss_candidates = [r for r in rl_stats if not r["cleared"]]
    if loss_candidates:
        loss_candidates.sort(key=lambda r: (r["round"], r["high_cnt"], r["elites"]), reverse=True)
        loss_seed = loss_candidates[0]["seed"]
    else:
        close_wins = sorted(rl_stats, key=lambda r: (r["hp"], -r["leaks"], r["seed"]))
        loss_seed = close_wins[0]["seed"] if close_wins else args.seed_base

    win_rl_full = run_policy_episode(env, win_seed, model=model, device=device, record_log=True)
    win_tc_full = run_policy_episode(env, win_seed, teacher=teacher, record_log=True)
    loss_rl_full = run_policy_episode(env, loss_seed, model=model, device=device, record_log=True)

    if win_rl_full["cleared"] and not win_tc_full["cleared"]:
        case1_title = f"复盘案例一：RL 完胜局（同种子下规则老师死于 R{win_tc_full['round']}）"
    elif win_rl_full["cleared"]:
        case1_title = f"复盘案例一：RL 通关代表局（剩{win_rl_full['hp']}血，同种子规则老师剩{win_tc_full['hp']}血）"
    else:
        case1_title = f"复盘案例一：代表对局（RL 止步 R{win_rl_full['round']}）"

    if loss_rl_full["cleared"]:
        case2_title = f"复盘案例二：RL 100% 全胜险胜诊断局（通关剩 {loss_rl_full['hp']} 血，总漏怪 {loss_rl_full['leaks']}）"
    else:
        case2_title = f"复盘案例二：RL 后期惜败诊断局（死于 R{loss_rl_full['round']}）"

    lines.append("\n\n" + format_match_replay(case1_title, win_rl_full, key_rounds_only=True))
    lines.append("\n\n" + format_match_replay(case2_title, loss_rl_full, key_rounds_only=True))

    report = "\n".join(lines)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n[已保存完整复盘报告到: {out_path.resolve()}]")


if __name__ == "__main__":
    main()
