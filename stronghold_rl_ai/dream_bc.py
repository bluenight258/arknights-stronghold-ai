"""
===============================================================================
理论最胡毕业阵容定制胡局教材生成器（dream_bc.py）
===============================================================================
核心作用：
  - 彻底解决 PPO 在真实随机发牌中难以探索到「5~6 本 + 6 核心大羁绊 + 终极终端」的探索盲区；
  - 严格隔离：仅在 Stage 1 / 热启动轻度 BC 示范采集阶段按等阶定向发放毕业组件（零盲目刷新），
    进入 Stage 2 PPO 训练与固定集评测后 100% 切回官方真实随机卡池！
  - 可轻松扩展至任意阵营（乌萨斯 / 萨尔贡 / 伊比利亚 等）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from combat_sim import TacticalPlacer
from v8_algo import compute_training_returns
from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_REFRESH,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    BOARD_COLS,
    NUM_STRAT_CANDIDATES,
    OP_PRICE_BY_TIER,
    SHOP_SLOTS,
    SHOP_SLOTS_BY_LEVEL,
    SPECIAL_ONE_GOLD_OPS,
    SPECIAL_VICTORIA_HAMMERS,
    STRAT_META,
    ShopCard,
    StrongholdRLEnv,
)


@dataclass(frozen=True)
class DreamBlueprint:
    """单阵营理论最胡毕业蓝图：按 1~6 本划分必发组件与核心/外挂优先级。"""

    faction: str
    # 每个本数商店里优先发出的毕业组件（仅从对应阶及以下取）
    by_level: dict[int, tuple[str, ...]]
    # 最终 10 人毕业目标名单（按重要度排序）
    core_roster: tuple[str, ...]
    support_roster: tuple[str, ...]
    preferred_strategies: tuple[str, ...]


# 全网公认终极模拟最强毕业阵容蓝图（100% 核对 data/operators.json 真实常驻 diy=False 干员名与等阶）
DREAM_BLUEPRINTS: dict[str, DreamBlueprint] = {
    "乌萨斯": DreamBlueprint(
        faction="乌萨斯",
        by_level={
            1: ("折桠", "烈夏"),
            2: ("真理", "折桠", "烈夏"),
            3: ("乌啾", "奥尔佳", "青枳", "忍冬"),
            4: ("维伊", "赫拉格", "霍尔海雅"),
            5: ("冻河", "怒潮凛冬", "维伊", "乌啾"),
            6: ("塔露拉", "魔王", "冻河", "怒潮凛冬", "逻各斯"),
        },
        core_roster=("塔露拉", "冻河", "怒潮凛冬", "维伊", "乌啾", "折桠", "赫拉格", "奥尔佳", "真理", "烈夏"),
        support_roster=("魔王", "霍尔海雅", "逻各斯", "青枳", "忍冬"),
        preferred_strategies=("band_pith", "band_bonus", "band_weakness", "band_amedic", "band_amiya", "band_ioleta", "band_cannot"),
    ),
    "萨尔贡": DreamBlueprint(
        faction="萨尔贡",
        by_level={
            1: ("艾丝黛尔", "摆渡人"),
            2: ("莎草", "泡泡", "艾丝黛尔", "摆渡人"),
            3: ("卡涅利安", "至简", "泡泡", "Pith（优等生）"),
            4: ("森蚺", "异客", "卡涅利安", "莎草"),
            5: ("佩佩", "鸿雪", "Mon3tr", "异客", "森蚺"),
            6: ("真言", "魔王", "佩佩", "鸿雪", "逻各斯"),
        },
        core_roster=("佩佩", "真言", "鸿雪", "异客", "森蚺", "卡涅利安", "莎草", "至简", "艾丝黛尔", "泡泡"),
        support_roster=("魔王", "Mon3tr", "Pith（优等生）", "逻各斯", "云迹", "摆渡人"),
        preferred_strategies=("band_pith", "band_cannot", "band_amedic", "band_ioleta", "band_amiya", "band_weakness", "band_bonus", "band_sargon"),
    ),
    "炎": DreamBlueprint(
        faction="炎",
        by_level={
            1: ("拜松", "摆渡人", "霜叶"),
            2: ("截云", "云迹", "莎草", "拜松"),
            3: ("风絮", "诗怀雅", "Pith（优等生）", "截云"),
            4: ("余", "仇白", "夜莺", "风絮"),
            5: ("黍", "老鲤", "Mon3tr", "余", "仇白"),
            6: ("夕", "烛煌", "魔王", "黍", "余", "逻各斯"),
        },
        core_roster=("夕", "烛煌", "余", "风絮", "黍", "仇白", "老鲤", "截云", "拜松", "诗怀雅"),
        support_roster=("魔王", "Mon3tr", "Pith（优等生）", "夜莺", "云迹", "莎草", "逻各斯"),
        preferred_strategies=("band_closeout", "band_amedic", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_cannot"),
    ),
    "谢拉格": DreamBlueprint(
        faction="谢拉格",
        by_level={
            1: ("角峰", "摆渡人"),
            2: ("雪猎", "莎草", "角峰", "摆渡人"),
            3: ("初雪", "极光", "耶拉", "Pith（优等生）"),
            4: ("灵知", "初雪", "极光", "耶拉"),
            5: ("圣聆初雪", "凛御银灰", "Mon3tr", "灵知"),
            6: ("锏", "魔王", "圣聆初雪", "凛御银灰", "逻各斯"),
        },
        core_roster=("圣聆初雪", "锏", "灵知", "初雪", "凛御银灰", "耶拉", "极光", "角峰", "雪猎", "哈洛德"),
        support_roster=("魔王", "Mon3tr", "Pith（优等生）", "逻各斯", "莎草", "摆渡人"),
        preferred_strategies=("band_kjerag2", "band_kjerag", "band_pith", "band_cannot", "band_amedic", "band_ioleta", "band_amiya", "band_weakness", "band_bonus"),
    ),
    "叙拉古": DreamBlueprint(
        faction="叙拉古",
        by_level={
            1: ("拉普兰德", "摆渡人", "霜叶"),
            2: ("奥斯塔", "复奏", "莎草", "云迹"),
            3: ("伺夜", "忍冬", "空弦", "Pith（优等生）"),
            4: ("斥罪", "安洁莉娜", "霍尔海雅", "夜莺", "伺夜"),
            5: ("贝洛内", "铃兰", "Mon3tr", "斥罪", "空弦"),
            6: ("荒芜拉普兰德", "魔王", "贝洛内", "铃兰", "Mon3tr", "斥罪"),
        },
        core_roster=("荒芜拉普兰德", "斥罪", "贝洛内", "铃兰", "伺夜", "安洁莉娜", "拉普兰德", "忍冬", "奥斯塔", "复奏"),
        support_roster=("魔王", "Mon3tr", "夜莺", "空弦", "霍尔海雅", "Pith（优等生）", "莎草", "云迹"),
        preferred_strategies=("band_siracusa", "band_amedic", "band_pith", "band_ioleta", "band_weakness", "band_bonus", "band_amiya"),
    ),
    "卡西米尔": DreamBlueprint(
        faction="卡西米尔",
        by_level={
            1: ("野鬃", "灰喉", "霜叶"),
            2: ("砾", "云迹", "莎草", "灰喉"),
            3: ("瑕光", "历阵锐枪芬", "空弦", "Pith（优等生）"),
            4: ("玛恩纳", "远牙", "空弦", "瑕光"),
            5: ("薇薇安娜", "焰尾", "Mon3tr", "玛恩纳"),
            6: ("耀骑士临光", "锏", "魔王", "玛恩纳", "空弦"),
        },
        core_roster=("玛恩纳", "耀骑士临光", "瑕光", "远牙", "锏", "薇薇安娜", "焰尾", "历阵锐枪芬", "砾", "野鬃"),
        support_roster=("魔王", "空弦", "Mon3tr", "Pith（优等生）", "云迹", "灰喉", "莎草", "霜叶"),
        preferred_strategies=("band_mlynar", "band_ioleta", "band_amiya", "band_amedic", "band_weakness", "band_pith", "band_bonus", "band_cannot"),
    ),
    "莱塔尼亚": DreamBlueprint(
        faction="莱塔尼亚",
        by_level={
            1: ("地灵", "摆渡人", "霜叶"),
            2: ("折光", "复奏", "云迹", "莎草"),
            3: ("车尔尼", "卡涅利安", "Pith（优等生）"),
            4: ("艾雅法拉", "黑键", "车尔尼", "卡涅利安"),
            5: ("纯烬艾雅法拉", "薇薇安娜", "Mon3tr", "艾雅法拉"),
            6: ("锏", "魔王", "纯烬艾雅法拉", "艾雅法拉", "薇薇安娜"),
        },
        core_roster=("艾雅法拉", "纯烬艾雅法拉", "车尔尼", "卡涅利安", "薇薇安娜", "锏", "黑键", "折光", "复奏", "地灵"),
        support_roster=("魔王", "Mon3tr", "Pith（优等生）", "云迹", "莎草", "摆渡人"),
        preferred_strategies=("band_amedic", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_bonus", "band_cannot"),
    ),
    "伊比利亚": DreamBlueprint(
        faction="伊比利亚",
        by_level={
            1: ("深靛", "摆渡人", "霜叶"),
            2: ("蓝毒", "瑰盐", "云迹"),
            3: ("海沫", "旅骨", "空弦", "Pith（优等生）"),
            4: ("流明", "蓝毒", "瑰盐", "空弦", "海沫"),
            5: ("棘刺", "艾丽妮", "Mon3tr", "海沫", "流明"),
            6: ("引星棘刺", "魔王", "逻各斯", "棘刺", "艾丽妮", "蓝毒"),
        },
        core_roster=("蓝毒", "引星棘刺", "棘刺", "艾丽妮", "海沫", "流明", "瑰盐", "旅骨", "深靛", "温蒂"),
        support_roster=("魔王", "逻各斯", "空弦", "Mon3tr", "Pith（优等生）", "云迹", "摆渡人", "霜叶"),
        preferred_strategies=("band_pith", "band_bonus", "band_ioleta", "band_amedic", "band_weakness", "band_amiya", "band_cannot"),
    ),
    "维多利亚": DreamBlueprint(
        faction="维多利亚",
        by_level={
            1: ("慕斯", "摆渡人", "霜叶"),
            2: ("Miss.Christine", "哈洛德", "云迹", "莎草"),
            3: ("凯瑟琳", "水灯心", "Pith（优等生）", "Miss.Christine"),
            4: ("涤火杰西卡", "白铁", "夜莺", "凯瑟琳"),
            5: ("维娜·维多利亚", "Mon3tr", "涤火杰西卡", "白铁"),
            6: ("烛煌", "酒神", "魔王", "维娜·维多利亚", "涤火杰西卡"),
        },
        core_roster=("维娜·维多利亚", "烛煌", "酒神", "涤火杰西卡", "白铁", "凯瑟琳", "水灯心", "Miss.Christine", "慕斯", "哈洛德"),
        support_roster=("魔王", "Mon3tr", "Pith（优等生）", "夜莺", "云迹", "莎草", "摆渡人", "霜叶"),
        preferred_strategies=("band_victoria", "band_smith", "band_amedic", "band_pith", "band_ioleta", "band_weakness", "band_amiya"),
    ),
    "阿戈尔": DreamBlueprint(
        faction="阿戈尔",
        by_level={
            1: ("幽灵鲨", "摆渡人", "霜叶"),
            2: ("安哲拉", "云迹", "莎草", "幽灵鲨"),
            3: ("深巡", "斯卡蒂", "Pith（优等生）", "幽灵鲨"),
            4: ("归溟幽灵鲨", "霍尔海雅", "夜莺", "深巡", "安哲拉"),
            5: ("乌尔比安", "歌蕾蒂娅", "Mon3tr", "归溟幽灵鲨"),
            6: ("克莱门莎", "浊心斯卡蒂", "魔王", "逻各斯", "乌尔比安", "歌蕾蒂娅"),
        },
        core_roster=("乌尔比安", "克莱门莎", "浊心斯卡蒂", "歌蕾蒂娅", "归溟幽灵鲨", "深巡", "安哲拉", "斯卡蒂", "幽灵鲨", "水月"),
        support_roster=("魔王", "逻各斯", "霍尔海雅", "Mon3tr", "Pith（优等生）", "夜莺", "云迹", "莎草", "摆渡人"),
        preferred_strategies=("band_amedic", "band_clementia", "band_pith", "band_ioleta", "band_amiya", "band_weakness", "band_sarkazb", "band_bonus"),
    ),
}


def inject_dream_shop(env: StrongholdRLEnv, bp: DreamBlueprint) -> None:
    """
    在不改变游戏经济与战斗物理规则的前提下，将当前本数的理论最胡毕业组件直接发进商店（零盲刷）：
      - 优先发本局尚未凑齐的新核心干员（冲 6 核），其次发已有 1~2 张的高价值组件帮凑精锐；
      - 保留最后 1 格为随机原商店卡/装备，保持观测分布自然多样！
    """
    if env.in_promo_shop or env.in_strategy_pick:
        return
    open_slots = SHOP_SLOTS_BY_LEVEL.get(env.level, SHOP_SLOTS)
    if open_slots <= 0:
        return

    all_units = env._all_units()
    owned_names = {u.spec.name for u in all_units}
    elite_names = {u.spec.name for u in all_units if u.elite}

    # 汇总当前本数及以下合法毕业候选（优先未持有的核心凑 6 核 -> 其次未精锐的强核凑三合一 -> 最后外挂组件；严格跳过被本局 Ban 掉的核心干员）
    pool_names: list[str] = []
    for lv in range(env.level, 0, -1):
        for n in bp.by_level.get(lv, ()):
            if n in env.catalog.operators and n not in pool_names:
                op = env.catalog.operators[n]
                if op.tier > env.level:
                    continue
                if op.core_covenants and all(c in env.banned_core for c in op.core_covenants):
                    continue
                pool_names.append(n)

    def _priority(name: str) -> tuple[int, int, int, int, float]:
        op = env.catalog.operators[name]
        already_elite = 1 if name in elite_names else 0
        is_core = 1 if (bp.faction in op.core_covenants or ("调和" in op.all_covenants and op.tier >= 6)) else 0
        is_missing_core = 1 if (is_core and name not in owned_names) else 0
        non_e_cnt = env._count_non_elite(name)
        can_merge_now = 1 if (non_e_cnt >= 2 and not already_elite) else 0
        need_copy = 1 if (not already_elite and (is_core or name in bp.support_roster)) else 0
        return (1 - already_elite, can_merge_now, is_missing_core, is_core * 2 + need_copy, op.tier + env.rng.random() * 0.25)

    pool_names.sort(key=_priority, reverse=True)
    inject_count = max(2, open_slots - 1)  # 留 1 格原汁原味随机卡/装备
    chosen = pool_names[:inject_count]

    new_shop = list(env.shop)
    while len(new_shop) < SHOP_SLOTS:
        new_shop.append(ShopCard(slot=len(new_shop), kind="operator", name="", tier=1, price=99, bought=True))

    for s, name in enumerate(chosen):
        op = env.catalog.operators[name]
        op_price = 1 if op.name in SPECIAL_ONE_GOLD_OPS else OP_PRICE_BY_TIER[op.tier]
        new_shop[s] = ShopCard(
            slot=s,
            kind="operator",
            name=op.name,
            tier=op.tier,
            price=op_price,
            op_spec=op,
            bought=False,
        )
    env.shop = new_shop


class DreamLineupTeacher:
    """零刷新定制胡局示范专家：示范健康上 1→6 本、优先凑 6 核 + 黄金副盟约 + 精锐终端 + 穿装选阵。"""

    def __init__(self, bp: DreamBlueprint):
        self.bp = bp
        self.core_rank = {n: len(bp.core_roster) - i for i, n in enumerate(bp.core_roster)}
        self.sup_rank = {n: len(bp.support_roster) - i for i, n in enumerate(bp.support_roster)}
        self._v7_helper: Any = None

    def select_action(self, env: StrongholdRLEnv) -> int:
        mask = env.action_mask()

        # V7 逐格部署阶段：复用 StrongholdRulePolicy 四步协同前瞻摆位器（咽喉锁路 + 奶位预留 + 阿戈尔吞噬链避坑 + 佩佩/旅骨/正装协同）！
        if getattr(env, "in_placement_phase", False):
            if self._v7_helper is None:
                from rule_policy import StrongholdRulePolicy

                self._v7_helper = StrongholdRulePolicy()
            return self._v7_helper._pick_v7_placement_tile(env, mask)

        # 0. 第 0 步选开局策略：优先选优等生/二重奏/以己之长/外勤医疗/众志合一等毕业策略
        if env.in_strategy_pick:
            best_act = ACT_PICK_STRAT_START
            best_sc = -1e9
            pref = self.bp.preferred_strategies
            for i in range(min(NUM_STRAT_CANDIDATES, len(env.strategy_candidates))):
                act = ACT_PICK_STRAT_START + i
                if not mask[act]:
                    continue
                sid = env.strategy_candidates[i]
                sc = (len(pref) - pref.index(sid)) * 10.0 if sid in pref else 1.0
                if sc > best_sc:
                    best_sc = sc
                    best_act = act
            return best_act

        # 1. 0 元三选一晋升商店：优先抓未持有的核心、高阶核心或缺失群奶，严禁抓已精锐的重复卡！
        if env.in_promo_shop:
            best_act = -1
            best_sc = -1e9
            all_u_p = env._all_units()
            owned = {u.spec.name for u in all_u_p}
            elites_p = {u.spec.name for u in all_u_p if u.elite}
            has_healer_p = env.strategy_id == "band_amedic" or any(u.spec.is_healer for u in all_u_p)
            for s in range(SHOP_SLOTS):
                act = ACT_BUY_START + s
                if not mask[act]:
                    continue
                c = env.shop[s]
                sc = c.tier * 10.0
                if c.op_spec is not None:
                    if c.name in elites_p:
                        sc -= 80.0
                    else:
                        if self.bp.faction in c.op_spec.core_covenants:
                            sc += 65.0 if c.name not in owned else 35.0
                        elif c.name in self.sup_rank:
                            sc += 34.0
                        if not has_healer_p and c.op_spec.is_healer:
                            sc += 48.0
                        if env._count_non_elite(c.name) >= 2:
                            sc += 70.0
                if sc > best_sc:
                    best_sc = sc
                    best_act = act
            if best_act >= 0:
                return best_act
            sell_a = self._pick_sell(env, mask)
            return sell_a if sell_a >= 0 else ACT_END_BALANCED

        # 2. 有未穿装备立即给主C/主坦穿上
        if env.equip_bag and (mask[ACT_EQUIP_DPS] or mask[ACT_EQUIP_TANK]):
            top_eq = env.equip_bag[0]
            if top_eq.spec.defensive_score(top_eq.elite) > top_eq.spec.offensive_score(top_eq.elite) and mask[ACT_EQUIP_TANK]:
                return ACT_EQUIP_TANK
            if mask[ACT_EQUIP_DPS]:
                return ACT_EQUIP_DPS
            if mask[ACT_EQUIP_TANK]:
                return ACT_EQUIP_TANK

        owned_names = {u.spec.name for u in env._all_units()}
        elite_names = {u.spec.name for u in env._all_units() if u.elite}

        # 3. 稳步健康升本节奏（R1 先买 2 人站场；R2 起按回合稳健冲 2→3→4→5→6 本，绝不裸升暴毙也不卡 1 本！）
        target_level = min(6, 1 + (env.round_num + 1) // 2)
        if mask[ACT_UPGRADE]:
            if env.upgrade_cost == 0:
                return ACT_UPGRADE
            healthy = len(env.board) >= min(env.deploy_cap, 3) and env.hp >= max(10, env.max_hp // 2)
            if healthy and env.level < target_level:
                # 若商店里有立即可合成精锐的关键卡先买，否则果断升本！
                has_instant_merge = any(
                    mask[ACT_BUY_START + s]
                    and env.shop[s].op_spec is not None
                    and env._count_non_elite(env.shop[s].name) >= 2
                    and (self.bp.faction in env.shop[s].op_spec.core_covenants or env.shop[s].name in self.sup_rank)
                    for s in range(SHOP_SLOTS)
                )
                if not has_instant_merge:
                    return ACT_UPGRADE

        # 4. 商店买牌（绝对优先：未持有的本家核心凑 6 核 > 立即合精锐 > 急缺单群奶 > 凑本家对子 > 黄金外挂；严禁重复买已精锐或第 2/3 个冗余奶妈！）
        all_owned_u = env._all_units()
        healer_units = [u for u in all_owned_u if u.spec.is_healer]
        has_any_healer = env.strategy_id == "band_amedic" or len(healer_units) >= 1
        has_top_healer = env.strategy_id == "band_amedic" or any(u.spec.name == "Mon3tr" or (u.spec.is_healer and u.elite) for u in all_owned_u)
        has_mawang = any(u.spec.name == "魔王" for u in all_owned_u)
        best_buy = -1
        best_buy_sc = -1e9
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            sc = 0.0
            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                is_core = self.bp.faction in op.core_covenants
                copies = env._count_non_elite(op.name)
                if op.name in elite_names or (op.name == "Pith（优等生）" and (has_mawang or op.name in owned_names)):
                    sc = -50.0
                elif (not is_core) and op.is_healer and has_top_healer and copies == 0:
                    # 已有 Touch/Mon3tr/精锐奶时，绝不再买新的非本家奶妈挤占输出位！
                    sc = -35.0
                elif (not is_core) and op.tier <= 2 and env.level >= 4 and copies < 2:
                    # 4 本以后不再新抓 1~2 阶非本家低费打工仔（如 0 星摆渡人）污染高本阵容
                    sc = -25.0
                else:
                    if not has_any_healer and op.is_healer:
                        sc += 55.0 + op.max_targets * 8.0
                    if is_core or (op.name == "魔王"):
                        sc += 45.0 + self.core_rank.get(op.name, 8) * 3.0
                        if op.name not in owned_names:
                            sc += 85.0  # 没拿过的本家核心或魔王无脑拿，极速点亮 6 核与强对空！
                        if copies >= 2:
                            sc += 95.0 + op.tier * 6.0
                        elif copies == 1:
                            sc += 35.0
                    elif op.name in self.sup_rank:
                        sc += 35.0 + self.sup_rank[op.name] * 3.0
                        if op.name not in owned_names:
                            sc += 45.0
                        if copies >= 2:
                            sc += 65.0
                    else:
                        # 非毕业组件仅前期缺人时拿来保血过渡
                        sc += (22.0 + op.normal_power * 0.5) if len(env.board) < env.deploy_cap else -5.0
            elif card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                is_vic_hammer = eq.name in ("维式重锤", "终极维式重锤") or eq.name in SPECIAL_VICTORIA_HAMMERS
                is_faction_sig = (
                    (self.bp.faction == "炎" and eq.name == "炎国短刀")
                    or (self.bp.faction == "叙拉古" and eq.name == "叙拉古正装")
                    or (self.bp.faction == "伊比利亚" and eq.name == "伊比利亚骨刺刀")
                    or (self.bp.faction == "阿戈尔" and eq.name == "阿戈尔重刃")
                    or (self.bp.faction == "维多利亚" and is_vic_hammer)
                )
                if eq.is_coin or eq.is_id_card or eq.name in ("人事部文档", "驮兽储蓄罐", "精打细算玩偶"):
                    sc += 48.0
                elif eq.n_no_heal:
                    sc -= 40.0
                elif self.bp.faction == "维多利亚" and (is_vic_hammer or any("维多利亚" in u.effective_covenants() and not u.equips for u in env.board)):
                    sc += 42.0 + eq.tier * 4.0
                elif is_faction_sig:
                    sc += 36.0 + eq.tier * 3.0
                elif len(env.board) >= env.deploy_cap:
                    sc += 20.0 + eq.tier * 3.0
            if sc > best_buy_sc:
                best_buy_sc = sc
                best_buy = act

        if best_buy >= 0 and best_buy_sc >= 15.0:
            return best_buy

        # 4b. 叙拉古/通用：有白嫖免费刷新时主动触发安洁莉娜/复奏刷新叠层！
        if mask[ACT_REFRESH] and env.free_refreshes > 0 and env.refreshes_this_round < 6:
            return ACT_REFRESH

        # 5. 整备区满且商店中确实存在买得起、未购买但被满格卡住的毕业核心/外挂组件时，再卖掉非毕业/最弱整备位腾格子
        if len(env.bench) >= BENCH_CAPACITY - 1:
            has_blocked_desired_card = False
            for s in range(SHOP_SLOTS):
                act = ACT_BUY_START + s
                card = env.shop[s]
                if card.bought or card.kind != "operator" or card.op_spec is None or mask[act]:
                    continue
                op = card.op_spec
                if op.name in elite_names:
                    continue
                eff_price = env._effective_card_price(card)
                if env.money < eff_price:
                    continue
                is_desired = (
                    (self.bp.faction in op.core_covenants)
                    or (op.name in self.sup_rank)
                    or ((not has_any_healer) and op.is_healer)
                )
                if is_desired:
                    has_blocked_desired_card = True
                    break
            if has_blocked_desired_card:
                sell_a = self._pick_sell(env, mask)
                if sell_a >= 0:
                    return sell_a

        # 6. 剩余资金若够继续升本则升本，彻底零盲刷！
        if mask[ACT_UPGRADE] and len(env.board) >= 2:
            return ACT_UPGRADE

        # 7. 按波次选阵开打（V7 逐格部署模式统一由 ACT_END_BALANCED 进入逐格选位）
        if getattr(env, "enable_tile_placement", False):
            return ACT_END_BALANCED
        pv = env.current_preview
        if pv.is_boss:
            return ACT_END_BALANCED
        if pv.max_atk >= 950.0 or (pv.enemy_count >= 25 and pv.ranged_ratio < 0.25 and not pv.has_flying):
            return ACT_END_TURTLE
        if pv.ranged_ratio >= 0.45:
            return ACT_END_FRONTPUSH
        return ACT_END_BALANCED

    def _pick_sell(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        best_act = -1
        best_key = (999, 999, 999.0)
        for i, u in enumerate(env.bench):
            act = ACT_SELL_START + i
            if not mask[act]:
                continue
            is_core = 1 if self.bp.faction in u.spec.core_covenants else 0
            is_sup = 1 if u.spec.name in self.sup_rank else 0
            # 保护已精锐的毕业核心，优先卖非本家打工仔
            key = (is_core * 2 + is_sup, 1 if u.elite else 0, u.spec.tier * 10.0 + u.combat_power)
            if key < best_key:
                best_key = key
                best_act = act
        return best_act


def collect_dream_bc_dataset(
    *,
    data_dir: Path,
    faction: str,
    episodes: int = 300,
    seed_start: int = 70000,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    only_stage2_or_clear: bool = True,
    enable_tile_placement: bool = False,
    enable_v8_obs: bool = False,
    force_strategy: str | None = None,
    force_strategy_prob: float = 0.0,
    stage2_focus_weight: float = 0.0,
    upgrade_elite_gate: bool = False,
    pure_outcome_reward: bool = False,
    stack_boss_reward: bool = False,
    smooth_boss_reward: bool = False,
    round_gamma: float | None = None,
    difficulty_mode: str = "mode_multi_abyss",
    negative_hp_penalty: bool = False,
    r14_primary_clear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    批量采集定制胡局毕业示范轨迹（零盲刷）：
      - 仅保留达到 6 核或通关 R15 的精品局（若不足则放宽保底，绝不返回空集）；
      - 返回 (obs, mask, actions, returns, summary_stats)。
    """
    bp = DREAM_BLUEPRINTS.get(faction)
    if bp is None:
        raise ValueError(f"暂未配置阵营「{faction}」的定制胡局蓝图，已支持：{sorted(DREAM_BLUEPRINTS.keys())}")

    strats = allowed_strategies or bp.preferred_strategies
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=faction,
        exclude_factions=exclude_factions,
        allowed_strategies=strats,
        stage2_focus_weight=stage2_focus_weight,
        enable_tile_placement=enable_tile_placement or enable_v8_obs,
        enable_v8_obs=enable_v8_obs,
        force_strategy=force_strategy,
        force_strategy_prob=force_strategy_prob,
        upgrade_elite_gate=upgrade_elite_gate,
        pure_outcome_reward=pure_outcome_reward,
        stack_boss_reward=stack_boss_reward,
        smooth_boss_reward=smooth_boss_reward,
        difficulty_mode=difficulty_mode,
        negative_hp_penalty=negative_hp_penalty,
        r14_primary_clear=r14_primary_clear,
    )
    teacher = DreamLineupTeacher(bp)

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ret_list: list[float] = []

    kept_eps = 0
    cleared_eps = 0
    stage2_eps = 0
    final_levels: list[int] = []
    final_layers: list[int] = []

    max_attempts = max(episodes, int(episodes * 2.2))
    for i in range(max_attempts):
        if kept_eps >= episodes:
            break
        obs, info = env.reset(seed=seed_start + i)
        ep_obs: list[np.ndarray] = []
        ep_masks: list[np.ndarray] = []
        ep_acts: list[int] = []
        ep_rews: list[float] = []
        ep_boundaries: list[bool] = []
        done = False
        last_round = 0
        last_level = 0
        while not done:
            # 每次进入新回合或刚升级商店，将定制胡局组件直接发入商店（不需老师刷店！逐格摆位阶段不改动商店）
            if (not env.in_strategy_pick) and (not env.in_promo_shop) and (not env.in_placement_phase):
                if env.round_num != last_round or env.level != last_level:
                    inject_dream_shop(env, bp)
                    obs = env.get_obs()
                    info = env._build_info()
                    last_round = env.round_num
                    last_level = env.level
            mask = info["action_mask"]
            act = teacher.select_action(env)
            ep_obs.append(obs)
            ep_masks.append(mask)
            ep_acts.append(act)
            obs, rew, done, _, info = env.step(act)
            ep_rews.append(rew)
            ep_boundaries.append(info["round_ended"])

        is_s2 = info.get("focus_stage", 0) >= 2
        is_clr = bool(info.get("cleared", False))
        if only_stage2_or_clear and not (is_s2 or is_clr) and (max_attempts - i) > (episodes - kept_eps):
            continue

        kept_eps += 1
        if is_clr:
            cleared_eps += 1
        if is_s2:
            stage2_eps += 1
        final_levels.append(int(info.get("level", 1)))
        final_layers.append(int(info.get("focus_layers", 0)))

        ep_rets = compute_training_returns(ep_rews, ep_boundaries, round_gamma)
        obs_list.extend(ep_obs)
        mask_list.extend(ep_masks)
        act_list.extend(ep_acts)
        ret_list.extend(ep_rets)

    stats = {
        "episodes": kept_eps,
        "samples": len(act_list),
        "clear_rate": cleared_eps / max(1, kept_eps),
        "stage2_rate": stage2_eps / max(1, kept_eps),
        "avg_level": float(np.mean(final_levels)) if final_levels else 0.0,
        "avg_focus_layers": float(np.mean(final_layers)) if final_layers else 0.0,
    }
    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(mask_list, dtype=np.bool_),
        np.asarray(act_list, dtype=np.int64),
        np.asarray(ret_list, dtype=np.float32),
        stats,
    )
