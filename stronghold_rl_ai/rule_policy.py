"""
===============================================================================
《明日方舟·卫戍协议：盟约》纯规则专家通关脚本（StrongholdRulePolicy）
===============================================================================

核心设计原则（100% 公平合规，可直接对接实机决策逻辑）：
  - 仅读取公开可见的局内状态（回合/血量/资金/本数/升本与刷店费/商店6卡/场上与整备区/
    装备区/26盟约人数与层数/Ban表/3候选策略/公开地图地形/下波公开预告 current_preview）；
  - 绝不窥探 env.rng 或隐藏波次列表 env.current_spawns，绝不修改模拟器任何规则。

核心制胜机制（经多路正交消融与官方机制严格对齐）：
  1. 「Ban 表动态感知选策 + 双王同 Ban 三强梯队」：
     - 乌萨斯 / 萨尔贡未 Ban 时稳锁双王，杜绝沙洲梦魇越级劫持乌萨斯与裁度误绑叙拉古；
     - 双王同 Ban 时按实测胜率优先锁定 谢拉格 > 阿戈尔 > 莱塔尼亚（联合覆盖 98.2% 随机 5-Ban 局）。
  2. 「双阶段精锐与 6 核节奏 + 公开选阵精确预演防呆」：
     - 阶段一（R1–R9，L1→L2→L3）：利用低本小卡池集中经济合出 4–5 名永驻核心精锐点亮 5 绝技；
     - 阶段二（R10–R15，L4→L5→L6）：健康血量冲高本补齐主阵营 6 核大阵 + 顶级终端（含萨尔贡流沙/真言/娜仁图亚）；
     - 镜像预演自动上场选拔：全回合严防凑出异名双【独行】焊死场上，严防非主核散件借副盟约踢走唯一医疗或第 5 精锐。
  3. 「严格变形同构转职 + 装备边际战力路由 + 差钱关键牌护锁」：
     - 严格遵循官方规则：唯有搭配『变形同构体』时才抢购主阵营转职搭档装凑 6 核（100% 豁免双 T1 乌萨斯前期买纹章）；
     - 精准模拟 DPS/TANK 穿戴真实落点（将输出/充能装从 0 星远程挂件夺回给精锐主 C，保留乌萨斯呼吸器走突袭近战精锐，0 损销毁禁疗毒装）；
     - 守护买不起的三合一/人事部文档/魔王/第 6 核免遭盲刷洗走，精准利用『拟态物质』直升核心高阶对子精锐。
  4. 「首领波铁桶咽喉集火 + V7 四步协同前瞻逐格摆位」：
     - 修复首领波错误前压覆盖并重罚零高台路径裸奔；V7 逐格模式协同规划前排锁喉、主力群奶预留位、莎草充能/佩佩身后叠层与杀伤区集火。
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from combat_sim import (
    MapData,
    PlacedUnit,
    PlacementSummary,
    TacticalPlacer,
    behind_cell_of,
    can_place_unit_on_tile,
    front_cell_of,
)
from env import (
    ACQUIRE_EQUIP_BY_OP,
    ACT_BUY_START,
    ACT_END_BALANCED,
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
    BENCH_ACTIVE_COVENANTS,
    BENCH_CAPACITY,
    BOARD_COLS,
    EQUIP_BAG_CAPACITY,
    MAX_EQUIPS_PER_UNIT,
    NON_STACKABLE_COVENANTS,
    NUM_STRAT_CANDIDATES,
    SHOP_SLOTS,
    SPECIAL_ONE_GOLD_OPS,
    SPECIAL_VICTORIA_HAMMERS,
    STRAT_META,
    TOTAL_ROUNDS,
    TRANSFORM_EQUIP_COVENANT,
    TWO_MERGE_ELITE_OPS,
    NON_ELITE_EQUIPS,
    EquipInst,
    EquipmentSpec,
    OperatorSpec,
    StrongholdRLEnv,
    UnitInst,
)

# 15 大纯被动 + 特化主动开局策略先验（按实测通关率与 Ban 表协同校准）
STRATEGY_PRIOR: dict[str, float] = {
    "band_amedic": 131.0,     # Touch·外勤医疗：不占 8 人口位的 3 目标群奶 + 28 血（双王同 Ban 断档第一）
    "band_sarkazb": 128.0,    # 歌利亚·坚不可摧：40 血超大容错
    "band_ioleta": 125.0,     # 伊奥莱塔·统御号令：29 高血 + 精锐攻血（6 谢拉格雪山巨人/双王均极强）
    "band_amiya": 121.0,      # 阿米娅·众志合一：5 盟约全员 +40% 攻血
    "band_weakness": 118.0,   # 陈·以己之长：全员弱点伤害破后期高甲/高法抗 + 精锐攻速
    "band_closeout": 116.0,   # 拜松·打包速递：拿到风絮后每回合低价扫店狂叠炎/聚合 + 极速 5 精锐
    "band_cannot": 114.0,     # 坎诺特·利滚利：27 血 + 稳定利息
    "band_siracusa": 113.0,   # 裁度·量体裁衣：26 血 + 每回合首刷返 1 金（无视叙拉古 Ban 表 100% 生效！）
    "band_pith": 112.0,       # Pith·优等生：开局白嫖调和，全核心 +1 人冲 6 核仅需 5 人
    "band_bonus": 106.0,      # 复奏·二重奏（2.8.01 初始血 24→18）：高收益但容错收窄
    "band_sargon": 104.0,     # 娜仁图亚·沙洲梦魇（仅乌萨斯被 Ban 时动态抬升至第一，杜绝越级劫持乌萨斯！）
    "band_smith": 98.0,       # 奥达·全力熔铸：白嫖 5 件本级装备
    "band_mlynar": 92.0,      # 玛恩纳·业务指标
    "band_victoria": 86.0,    # 洛洛·自发制造
    "band_clementia": 110.0,  # 克莱门莎·崇高牺牲（阿戈尔击倒叠加等阶层数）
    "band_kjerag2": 108.0,    # 耶拉·不融信念（2.8.01 送耶拉 + 6谢拉格召唤强化不眠雪山）
    "band_kjerag": 94.0,      # 休露丝·雪域礼赠（2.8.01 纯经济 1 金购谢拉格，不再替换不眠雪山）
    "band_lmlee": 40.0,       # 老鲤·得闲饮茶（R1-R2 零资金空城高危）
}

# 10 大核心阵营通才模式选阵先验（双王覆盖 78.7%；双王同 Ban 时 谢拉格>阿戈尔>莱塔尼亚 联合覆盖 98.2%！）
FACTION_POWER_PRIOR: dict[str, float] = {
    "乌萨斯": 54.0,      # S++：双T1核心(折桠/近战对空烈夏) + 1金真理 + 乌啾3奶 + 赫拉格/维伊/冻河/塔露拉
    "萨尔贡": 50.0,      # S++：开技能+300攻速 & 6核流沙地面 + 艾丝黛尔/莎草/卡涅利安/至简/异客/森蚺/佩佩/鸿雪/娜仁图亚/真言
    "谢拉格": 36.0,      # S：6谢拉格雪山巨人法术溅射 + 寒冷冻结控制链 + 圣聆初雪免死冰封，双Ban第一主力！
    "阿戈尔": 28.0,      # A+：幽灵鲨+安哲拉+斯卡蒂+深巡+歌蕾蒂娅每回合送人+乌尔比安/克莱门莎/浊蒂，双Ban第二主力！
    "莱塔尼亚": 24.0,    # A-：车尔尼+卡涅利安+艾雅法拉+薇薇安娜+纯烬3奶+锏/止颂，双Ban第三主力！
    "炎": 19.0,          # B+：拜松/余双3阻挡坦+矩/风絮/仇白/夕/烛煌/老鲤/重岳
    "卡西米尔": 18.0,    # B：砾+瑕光+玛恩纳+远牙+耀骑士临光+锏
    "伊比利亚": 16.0,    # B-：瑰盐3奶+海沫+温蒂+棘刺+引星棘刺
    "维多利亚": 15.0,    # C+：装备乘区+凯瑟琳/白铁/酒神/维娜
    "叙拉古": 14.0,      # C：拉普兰德+奥斯塔+斥罪+忍冬+铃兰+荒芜拉普兰德
}

# 永驻场上的极少数通用神卡
TRUE_FLEX_GODS: dict[str, float] = {
    "魔王": 80.0,          # T6 调和：+1所有核心人数 + 4目标对空法伤 + 每回合全核心+10/+20层
    "Pith（优等生）": 56.0, # T3 调和：+1所有核心人数
    "Mon3tr": 66.0,        # T5 3目标超级群奶 + 周围8格叠层上限+30%/+60% + 协防
    "云迹": 42.0,          # T2 近战对空(elite_power=31.3 稳站场上!) + 灵巧/奇迹双叠层
    "夜莺": 36.0,          # T4 3目标群奶 + 聚合 + 协防
}

THREE_TARGET_HEALERS: frozenset[str] = frozenset({"乌啾", "莎草", "瑰盐", "夜莺", "Mon3tr", "纯烬艾雅法拉"})

# 单 T1 核心阵营（如萨尔贡/谢拉格/阿戈尔等）在低本可额外借力的优质前期精锐外挂（含云迹总上限严格 <=2）
EARLY_FLEX_HELPERS: dict[str, float] = {
    "摆渡人": 30.0,        # T1 3目标AOE近战 + 坚守/不屈，强力保前期与清 R12 怪海
    "霜叶": 26.0,          # T1 近战对空 + 灵巧（与云迹/佩佩联动全队攻速）
    "星极": 28.0,          # T2 仅需 2 张合精锐 + 奇迹（联动云迹免费刷新 + 送 T3 晋升）
}

# 卡西米尔专属安全白名单、L1 速3精锐池、顶级大核、神装池与无劫持倒转工具人
KAZ_ALLOWED_FLEX: frozenset[str] = frozenset({"云迹", "摆渡人", "霜叶", "空弦", "星极", "艾丝黛尔", "水灯心", "赫拉格"})
KAZ_L1_HYPERROLL: frozenset[str] = frozenset({"艾丝黛尔", "烈夏", "幽灵鲨", "折桠", "摆渡人", "拉普兰德", "霜叶", "拜松", "角峰"})
KAZ_L1_TOP5: frozenset[str] = frozenset({"艾丝黛尔", "烈夏", "幽灵鲨", "折桠", "摆渡人"})
KAZ_SOLO_DUXING: frozenset[str] = frozenset({"艾丝黛尔", "水灯心", "赫拉格"})
KAZ_CORE_GODS: frozenset[str] = frozenset({"玛恩纳", "耀骑士临光", "锏", "远牙"})
KAZ_ECO_FLIPS: frozenset[str] = frozenset({"波登可", "褐果", "伊桑", "奥斯塔", "诗怀雅", "铸铁"})
KAZ_GOD_EQUIPS: frozenset[str] = frozenset({
    "天马之耀", "天马之枪", "天马之盔", "汲取者之心", "加速维式重锤",
    "阿戈尔重刃", "灼燃维式重锤", "双模机械臂", "佣兵名牌", "卡西米尔竞技旗",
})
KAZ_SPECIAL_EQUIPS: frozenset[str] = KAZ_GOD_EQUIPS | frozenset({
    "人事部文档", "盟约之币", "驮兽储蓄罐", "精打细算玩偶", "寻呼模块", "简易通讯机", "拟态物质", "变形同构体",
})

# 各阵营核心组件（完整覆盖常驻与特邀核心）
FACTION_KEY_ENGINES: dict[str, frozenset[str]] = {
    "萨尔贡": frozenset({
        "艾丝黛尔", "泡泡", "莎草", "卡涅利安", "至简", "异客", "森蚺",
        "佩佩", "鸿雪", "真言", "娜仁图亚", "百炼嘉维尔", "缇缇",
    }),
    "乌萨斯": frozenset({"折桠", "烈夏", "真理", "乌啾", "奥尔佳", "维伊", "赫拉格", "冻河", "怒潮凛冬", "塔露拉"}),
    "炎": frozenset({"拜松", "截云", "诗怀雅", "风絮", "仇白", "余", "黍", "夕", "烛煌", "老鲤", "重岳", "煌"}),
    "莱塔尼亚": frozenset({"折光", "复奏", "卡涅利安", "车尔尼", "艾雅法拉", "黑键", "纯烬艾雅法拉", "薇薇安娜", "锏", "止颂"}),
    "叙拉古": frozenset({"拉普兰德", "奥斯塔", "伺夜", "忍冬", "安洁莉娜", "斥罪", "贝洛内", "铃兰", "荒芜拉普兰德", "复奏", "予愿安洁莉娜"}),
    "谢拉格": frozenset({"角峰", "哈洛德", "雪猎", "初雪", "极光", "耶拉", "灵知", "凛御银灰", "圣聆初雪", "锏", "银灰"}),
    "阿戈尔": frozenset({"幽灵鲨", "安哲拉", "斯卡蒂", "深巡", "归溟幽灵鲨", "乌尔比安", "歌蕾蒂娅", "浊心斯卡蒂", "克莱门莎"}),
    "伊比利亚": frozenset({"深靛", "瑰盐", "蓝毒", "旅骨", "海沫", "流明", "温蒂", "棘刺", "引星棘刺"}),
    "卡西米尔": frozenset({"野鬃", "砾", "历阵锐枪芬", "瑕光", "玛恩纳", "远牙", "焰尾", "薇薇安娜", "耀骑士临光", "锏"}),
    "维多利亚": frozenset({"慕斯", "Miss.Christine", "哈洛德", "凯瑟琳", "涤火杰西卡", "白铁", "维娜·维多利亚", "酒神", "烛煌", "水灯心", "风笛", "号角"}),
}

FACTION_FINISHERS: frozenset[str] = frozenset({
    "塔露拉", "冻河", "怒潮凛冬", "赫拉格", "维伊",
    "真言", "娜仁图亚", "佩佩", "鸿雪", "森蚺", "异客", "百炼嘉维尔", "缇缇",
    "乌尔比安", "歌蕾蒂娅", "浊心斯卡蒂", "克莱门莎",
    "夕", "烛煌", "余", "老鲤", "重岳",
    "圣聆初雪", "初雪", "凛御银灰", "银灰",
    "荒芜拉普兰德", "斥罪", "贝洛内", "予愿安洁莉娜",
    "耀骑士临光", "引星棘刺", "棘刺",
    "纯烬艾雅法拉", "止颂", "锏",
    "维娜·维多利亚", "酒神",
})

HIGH_TIER_TERMINALS: frozenset[str] = frozenset({
    "塔露拉", "赫拉格",
    "真言", "娜仁图亚", "佩佩", "鸿雪", "森蚺", "百炼嘉维尔",
    "乌尔比安", "浊心斯卡蒂", "克莱门莎",
    "圣聆初雪", "凛御银灰", "银灰",
    "夕", "老鲤", "重岳",
    "耀骑士临光", "锏", "止颂",
    "维娜·维多利亚", "酒神",
    "棘刺", "引星棘刺",
    "纯烬艾雅法拉", "荒芜拉普兰德", "贝洛内", "予愿安洁莉娜",
})

# 成型后/决战波高价值 S 级战斗装评分（扣除 eff_price*2 后仍严格 >= buy_th=42.0，杜绝成型后空刷洗走神装）
S_TIER_EQUIPS: dict[str, float] = {
    "终极维式重锤": 62.0,
    "天马之耀": 60.0,
    "汲取者之心": 56.0,
    "天马之枪": 54.0,
    "佣兵名牌": 54.0,
    "电流维式重锤": 54.0,
    "多功能补剂": 52.0,
    "加速维式重锤": 52.0,
    "伊比利亚骨刺刀": 52.0,
    "阿戈尔重刃": 50.0,
    "坚固维式重锤": 50.0,
    "炎国短刀": 50.0,
    "叙拉古正装": 50.0,
    "天马之盔": 50.0,
    "双模机械臂": 50.0,
    "灼燃维式重锤": 50.0,
    "卫戍推荐信": 48.0,
}

INSTANT_CONSUMABLES: frozenset[str] = frozenset({
    "盟约之币",
    "随身身份牌",
    "精打细算玩偶",
    "见钱眼开玩偶",
    "驮兽储蓄罐",
    "人事部文档",
    "简易通讯机",
    "寻呼模块",
})

# =============================================================================
# 十大核心阵营专属构建画像（FACTION_PROFILES）
# =============================================================================
FACTION_PROFILES: dict[str, dict[str, Any]] = {
    "乌萨斯": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": (),
        "priority_ops": {
            "折桠": 12.0, "烈夏": 14.0, "真理": 12.0, "乌啾": 18.0,
            "维伊": 18.0, "赫拉格": 20.0, "冻河": 16.0, "怒潮凛冬": 16.0, "塔露拉": 24.0,
        },
        "low_prio_ops": frozenset(),
        "preferred_strats": {"band_amedic": 12.0, "band_pith": 14.0, "band_ioleta": 10.0, "band_sarkazb": 8.0},
    },
    "萨尔贡": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": (),
        "priority_ops": {
            "艾丝黛尔": 16.0, "泡泡": 14.0, "莎草": 22.0, "卡涅利安": 22.0,
            "至简": 16.0, "异客": 22.0, "森蚺": 24.0, "佩佩": 28.0, "鸿雪": 26.0,
            "娜仁图亚": 32.0, "百炼嘉维尔": 24.0, "缇缇": 20.0, "真言": 36.0,
        },
        "low_prio_ops": frozenset(),
        "preferred_strats": {"band_sargon": 38.0, "band_amedic": 10.0, "band_pith": 14.0, "band_ioleta": 10.0},
    },
    "阿戈尔": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 3,
        "need_early_equip": False,
        "extra_helpers": ("空弦", "霍尔海雅", "逻各斯"),
        "priority_ops": {
            "幽灵鲨": 22.0, "安哲拉": 30.0, "深巡": 28.0, "斯卡蒂": 30.0,
            "归溟幽灵鲨": 26.0, "歌蕾蒂娅": 34.0, "乌尔比安": 42.0, "克莱门莎": 40.0, "浊心斯卡蒂": 40.0,
            "空弦": 34.0, "霍尔海雅": 30.0, "逻各斯": 36.0,
        },
        "low_prio_ops": frozenset({"水月"}),
        "preferred_strats": {"band_amedic": 28.0, "band_clementia": 30.0, "band_pith": 22.0, "band_ioleta": 16.0, "band_sarkazb": 12.0},
    },
    "炎": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": (),
        "priority_ops": {
            "拜松": 18.0, "截云": 22.0, "风絮": 32.0, "仇白": 26.0,
            "余": 34.0, "黍": 28.0, "夕": 38.0, "烛煌": 34.0, "诗怀雅": 18.0,
            "老鲤": 28.0, "重岳": 38.0,
        },
        "low_prio_ops": frozenset(),
        "preferred_strats": {"band_closeout": 64.0, "band_amedic": 22.0, "band_pith": 20.0, "band_ioleta": 16.0, "band_amiya": 14.0},
    },
    "谢拉格": {
        "upgrade_tempo": "standard",
        "min_melee": 3,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": (),
        "priority_ops": {
            "角峰": 22.0, "雪猎": 18.0, "初雪": 28.0, "极光": 26.0,
            "耶拉": 26.0, "灵知": 26.0, "凛御银灰": 26.0, "圣聆初雪": 40.0, "锏": 30.0, "银灰": 24.0,
        },
        "low_prio_ops": frozenset({"哈洛德"}),
        "preferred_strats": {"band_kjerag2": 42.0, "band_ioleta": 28.0, "band_amedic": 26.0, "band_pith": 24.0, "band_kjerag": 24.0, "band_amiya": 22.0, "band_weakness": 18.0, "band_bonus": 12.0},
    },
    "叙拉古": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": ("空弦", "霍尔海雅"),
        "priority_ops": {
            "拉普兰德": 24.0, "奥斯塔": 22.0, "复奏": 20.0, "伺夜": 28.0,
            "忍冬": 24.0, "斥罪": 36.0, "安洁莉娜": 26.0, "贝洛内": 36.0, "铃兰": 30.0, "荒芜拉普兰德": 44.0,
            "予愿安洁莉娜": 34.0, "空弦": 28.0, "霍尔海雅": 26.0,
        },
        "low_prio_ops": frozenset(),
        "preferred_strats": {"band_siracusa": 38.0, "band_amedic": 28.0, "band_pith": 20.0, "band_ioleta": 16.0},
    },
    "卡西米尔": {
        "upgrade_tempo": "kazimierz",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": ("空弦", "艾丝黛尔", "水灯心"),
        "priority_ops": {
            "野鬃": 16.0, "砾": 28.0, "历阵锐枪芬": 26.0, "瑕光": 34.0,
            "玛恩纳": 50.0, "远牙": 38.0, "焰尾": 36.0, "薇薇安娜": 36.0, "耀骑士临光": 54.0, "锏": 42.0,
            "空弦": 38.0,
        },
        "low_prio_ops": frozenset(),
        "preferred_strats": {
            "band_amedic": 100.0, "band_sarkazb": 92.0, "band_ioleta": 80.0, "band_weakness": 68.0,
            "band_amiya": 64.0, "band_bonus": 62.0, "band_cannot": 50.0, "band_mlynar": 20.0, "band_pith": -40.0,
        },
    },
    "莱塔尼亚": {
        "upgrade_tempo": "standard",
        "min_melee": 3,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": (),
        "priority_ops": {
            "复奏": 24.0, "折光": 28.0, "卡涅利安": 30.0, "车尔尼": 36.0,
            "艾雅法拉": 40.0, "黑键": 26.0, "纯烬艾雅法拉": 42.0, "薇薇安娜": 34.0, "锏": 34.0, "止颂": 28.0,
        },
        "low_prio_ops": frozenset({"地灵"}),
        "preferred_strats": {
            "band_amedic": 28.0, "band_pith": 24.0, "band_ioleta": 22.0,
            "band_amiya": 20.0, "band_weakness": 18.0, "band_sarkazb": 16.0, "band_bonus": 16.0,
        },
    },
    "伊比利亚": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": False,
        "extra_helpers": ("空弦",),
        "priority_ops": {
            "瑰盐": 28.0, "蓝毒": 36.0, "旅骨": 26.0, "海沫": 32.0,
            "流明": 28.0, "温蒂": 26.0, "棘刺": 38.0, "艾丽妮": 32.0, "引星棘刺": 40.0, "空弦": 24.0,
        },
        "low_prio_ops": frozenset({"深靛"}),
        "preferred_strats": {"band_pith": 24.0, "band_bonus": 20.0, "band_ioleta": 18.0, "band_amedic": 16.0, "band_weakness": 16.0},
    },
    "维多利亚": {
        "upgrade_tempo": "standard",
        "min_melee": 2,
        "min_aa": 2,
        "need_early_equip": True,
        "extra_helpers": (),
        "priority_ops": {
            "慕斯": 18.0, "Miss.Christine": 26.0, "凯瑟琳": 32.0, "涤火杰西卡": 36.0,
            "白铁": 34.0, "维娜·维多利亚": 44.0, "烛煌": 38.0, "酒神": 38.0, "水灯心": 30.0,
        },
        "low_prio_ops": frozenset({"哈洛德"}),
        "preferred_strats": {"band_victoria": 44.0, "band_smith": 32.0, "band_amedic": 22.0, "band_pith": 20.0},
    },
}


def _extract_lane_cells(map_data: MapData) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """从公开地图路径折线中提取上/下分路的地面路径格序列（100% 公开地形数据）。"""
    upper_cells: list[tuple[int, int]] = []
    for x, y in map_data.upper_route:
        c, r = int(math.floor(x)), int(math.floor(y))
        if (c, r) in map_data.tiles and map_data.tiles[(c, r)].on_route:
            if not upper_cells or upper_cells[-1] != (c, r):
                upper_cells.append((c, r))
    lower_cells: list[tuple[int, int]] = []
    for x, y in map_data.lower_route:
        c, r = int(math.floor(x)), int(math.floor(y))
        if (c, r) in map_data.tiles and map_data.tiles[(c, r)].on_route:
            if not lower_cells or lower_cells[-1] != (c, r):
                lower_cells.append((c, r))
    return upper_cells, lower_cells


class StrongholdRulePolicy:
    """卫戍协议纯规则专家通关策略：全 10 阵营专属构建 + 双阶段 5 精锐绝技 + 6 核大阵 + V7 协同逐格摆位。"""

    def __init__(self, *, debug: bool = False):
        self.debug = debug
        self._locked_faction: str | None = None
        self._last_round_seen: int = 99
        self._planned_v7_posture: str = "blue_turtle"
        self._v7_plan_cache: dict[int, tuple[int, int]] = {}
        self._v7_plan_sig: tuple[int, int, int] = (-1, -1, -1)

    def reset_episode_state(self) -> None:
        self._locked_faction = None
        self._last_round_seen = 0
        self._planned_v7_posture = "blue_turtle"
        self._v7_plan_cache = {}
        self._v7_plan_sig = (-1, -1, -1)

    @staticmethod
    def _profile(primary: str) -> dict[str, Any]:
        return FACTION_PROFILES.get(primary, FACTION_PROFILES["乌萨斯"])

    def select_action(self, env: StrongholdRLEnv) -> int:
        mask = env.action_mask()

        # V7 逐格部署阶段：四步协同前瞻规划全队落格并返回精确合法棋盘格动作 (28..55)
        if getattr(env, "in_placement_phase", False):
            return self._pick_v7_placement_tile(env, mask)

        if env.in_strategy_pick or env.round_num < self._last_round_seen:
            self.reset_episode_state()
        self._last_round_seen = env.round_num

        # 0. Turn 0 开局选策
        if env.in_strategy_pick:
            return self._pick_strategy(env, mask)

        primary = self._resolve_primary_faction(env)
        reserve = self._compute_gold_reserve(env)

        # 1. 0 元三选一晋升商店
        if env.in_promo_shop:
            return self._pick_promo_action(env, mask, primary)

        # 1b. 伊桑即买即卖强优先：整备区存在伊桑且当前人数最多盟约已锁定为主阵营时立刻卖出抽体系卡（防止占满整备或误攒三合一）
        if env.level >= 2 and env.bench:
            top_c_eth_now = env._most_common_covenant(exclude_name="伊桑", prefer_active=True)
            if top_c_eth_now == primary:
                for _ei, _eu in enumerate(env.bench):
                    _ea = ACT_SELL_START + _ei
                    if _eu.spec.name == "伊桑" and _ea < mask.shape[0] and mask[_ea]:
                        return _ea

        # 2. 必抢神器与正期望消耗品（含持有高价值对子时秒抢『拟态物质』直升精锐）
        eco_act = self._pick_urgent_consumable_or_artifact(env, mask, primary, reserve)
        if eco_act >= 0:
            return eco_act

        # 3. 禁疗毒装销毁、顶级装备二合一与精准边际战力穿戴路由
        eq_act = self._handle_equipment(env, mask, primary, reserve)
        if eq_act >= 0:
            return eq_act

        # 4. 整备区纯净清理、套现与反劫持解救
        clean_act = self._clean_bench_and_cashout(env, mask, primary)
        if clean_act >= 0:
            return clean_act

        # 5. 对商店可买卡牌打分
        scored_buys = self._score_shop_cards(env, mask, primary, reserve)

        # 5a. 超高优先必买卡
        if scored_buys and scored_buys[0][0] >= 84.0:
            return scored_buys[0][2]

        # 5b. 缺 1~4 金买下关键三合一/6核核心/魔王/Mon3tr/变形同构转职搭档/高阶拟态物质 -> 卖闲置整备位凑钱！
        sell_key = self._sell_to_afford_key_card(env, mask, primary)
        if sell_key >= 0:
            return sell_key

        # 6. 双阶段精准升本（含沙洲梦魇减费跳本与残血防裸升护本）
        if self._should_upgrade_now(env, mask, primary, reserve, scored_buys):
            return ACT_UPGRADE

        # 7. 购买中高价值卡
        el_board = sum(1 for u in env.board if u.elite)
        buy_th = 34.0 if env.round_num <= 4 else (38.0 if el_board < 5 else 42.0)
        if scored_buys and scored_buys[0][0] >= buy_th:
            return scored_buys[0][2]

        # 8. 积极 D 牌刷新（含差钱关键牌护锁与 avail==2 尾款让渡）
        if self._should_refresh_now(env, mask, primary, reserve, scored_buys):
            nindong_act = self._find_free_roll_operator_buy(env, mask, primary, reserve)
            if nindong_act >= 0:
                return nindong_act
            return ACT_REFRESH

        # 9. 回合末榨干尾款（0 浪费金）
        tail_act = self._spend_remaining_gold(env, mask, primary, reserve, scored_buys)
        if tail_act >= 0:
            return tail_act

        # 9b. 坎诺特（利滚利）回合末差 1 金凑满 5 金吃利息时，变现 1 张闲置 0 星散卡
        if env.strategy_id == "band_cannot" and env.round_num < 14 and env.money == 4:
            topup_sell = self._sell_disposable_for_cannot_interest(env, mask, primary)
            if topup_sell >= 0:
                return topup_sell

        # 10. 冻结下回合必买卡
        if self._should_freeze_shop(env, mask, primary):
            return ACT_FREEZE

        # 11. 公开地图特殊地形 + 咽喉保护评估择优阵型
        return self._pick_posture(env, mask)

    # =========================================================================
    # 0. Ban 表动态感知开局选策
    # =========================================================================
    def _pick_strategy(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        focus = env.focus_faction
        prof = self._profile(focus) if focus else None
        ursus_in = "乌萨斯" not in env.banned_core
        sargon_in = "萨尔贡" not in env.banned_core
        both_banned = (not ursus_in) and (not sargon_in)

        best_act = ACT_PICK_STRAT_START
        best_sc = -1e9

        for i in range(min(NUM_STRAT_CANDIDATES, len(env.strategy_candidates))):
            act = ACT_PICK_STRAT_START + i
            if not mask[act]:
                continue
            sid = env.strategy_candidates[i]
            s_hp = STRAT_META[sid][2]
            linked_cov = STRAT_META[sid][3]
            sc = STRATEGY_PRIOR.get(sid, 75.0)

            if focus is None and both_banned:
                if sid == "band_amedic":
                    sc += 18.0
                elif sid == "band_ioleta" and "谢拉格" not in env.banned_core:
                    sc += 10.0
                elif sid == "band_sarkazb":
                    sc += 6.0
                elif sid == "band_bonus":
                    sc += 14.0
                elif sid == "band_pith":
                    sc += 8.0
            elif focus is not None and focus not in ("乌萨斯", "萨尔贡", "伊比利亚"):
                if sid == "band_amedic":
                    sc += 12.0

            if linked_cov is not None:
                if linked_cov in env.banned_core:
                    if sid == "band_siracusa":
                        # 裁度「每回合首刷返 1 金 + 26 血」无视叙拉古 Ban 表 100% 生效！
                        sc -= 5.0
                    else:
                        sc = 46.0 + s_hp * 1.2
                elif focus is not None:
                    if linked_cov == focus:
                        sc += 36.0
                    elif sid == "band_siracusa":
                        sc -= 4.0
                    else:
                        sc -= 24.0
                else:
                    if sid == "band_sargon":
                        # 仅当乌萨斯被 Ban、萨尔贡担任唯一大王时抬升至第一，杜绝双王均在时越级劫持乌萨斯！
                        if not ursus_in:
                            sc += 31.0
                    elif sid in ("band_siracusa", "band_kjerag"):
                        sc += 2.0
                    elif both_banned:
                        sc += 4.0 + FACTION_POWER_PRIOR.get(linked_cov, 12.0) * 0.35

            if focus is not None and prof is not None and (linked_cov is None or linked_cov not in env.banned_core):
                sc += float(prof["preferred_strats"].get(sid, 0.0)) * 0.5
            if getattr(env, "force_strategy", None) == sid:
                sc += 120.0

            if sc > best_sc:
                best_sc = sc
                best_act = act
        return best_act

    # =========================================================================
    # 1. 动态主阵营锁定（防策略反向绑死 + 有效转职盟约感知）
    # =========================================================================
    def _resolve_primary_faction(self, env: StrongholdRLEnv) -> str:
        if env.focus_faction:
            self._locked_faction = env.focus_faction
            return env.focus_faction

        unbanned = [c for c in env.catalog.core_covenants if c not in env.banned_core]
        if not unbanned:
            return env.catalog.core_covenants[0]

        all_u = env._all_units()
        linked_cov = STRAT_META.get(env.strategy_id, (0, "", 26, None, False, False))[3]
        ursus_in = "乌萨斯" in unbanned

        scores: dict[str, float] = {}
        for fc in unbanned:
            sc = FACTION_POWER_PRIOR.get(fc, 12.0) * 2.2
            if linked_cov == fc:
                if env.strategy_id == "band_siracusa":
                    sc += 4.0
                elif env.strategy_id == "band_sargon" and ursus_in:
                    sc += 4.0
                elif fc in ("炎", "叙拉古", "卡西米尔", "维多利亚") and any(
                    t in unbanned for t in ("谢拉格", "阿戈尔", "莱塔尼亚")
                ):
                    sc += 10.0
                else:
                    sc += 26.0

            real_names = {u.spec.name for u in all_u if fc in u.effective_covenants()}
            real_elites = sum(1 for u in all_u if fc in u.effective_covenants() and u.elite)
            layers = env.layers.get(fc, 0)

            sc += len(real_names) * 16.0 + real_elites * 30.0 + layers * 0.70
            if len(real_names) >= 3:
                sc += 28.0
            if len(real_names) >= 4:
                sc += 44.0
            if len(real_names) >= 5:
                sc += 68.0

            if env.round_num <= 2:
                for c in env.shop:
                    if not c.bought and c.op_spec and fc in c.op_spec.core_covenants:
                        sc += 4.5

            if self._locked_faction == fc:
                sc += 34.0 if env.round_num >= 3 else 14.0
            scores[fc] = sc

        best_fc = max(unbanned, key=lambda fc: scores[fc])

        if self._locked_faction in unbanned and env.round_num >= 3:
            locked_names = {u.spec.name for u in all_u if self._locked_faction in u.effective_covenants()}
            if len(locked_names) >= 2 and scores[best_fc] < scores[self._locked_faction] + 48.0:
                return self._locked_faction

        self._locked_faction = best_fc
        return best_fc

    def _compute_gold_reserve(self, env: StrongholdRLEnv) -> int:
        if (
            env.strategy_id == "band_closeout"
            and not getattr(env, "_closeout_used_this_round", True)
            and any(u.spec.name == "风絮" for u in env._all_units())
        ):
            c_cost = int(getattr(env, "closeout_cost", 9))
            if c_cost <= 6 and env.money >= c_cost + env.refresh_cost:
                return c_cost
        if env.strategy_id != "band_cannot":
            return 0
        if env.round_num >= 14 or env.hp <= 15:
            return 0
        if env.round_num <= 2 and len(env.board) < 3:
            return 0
        return 5

    @staticmethod
    def _primary_has_multi_t1(env: StrongholdRLEnv, primary: str) -> bool:
        """判断主阵营在 1 阶池中是否自带 >=2 名本家干员（如乌萨斯=折桠+烈夏）；单 T1 阵营允许借力低费外挂！"""
        cnt = sum(1 for op in env.allowed_ops_by_tier.get(1, ()) if primary in op.core_covenants)
        return cnt >= 2

    # =========================================================================
    # 公开状态下的自动上场选人镜像预演 & 变形同构体真实配对判定
    # =========================================================================
    @staticmethod
    def _simulate_auto_roster(
        env: StrongholdRLEnv,
        *,
        extra_unit: UnitInst | None = None,
        exclude_bench_idx: int | None = None,
    ) -> list[UnitInst]:
        """完全基于公开状态镜像 env._auto_select_roster，精准预演买牌/卖牌后的上场 8/9 人名单。"""
        all_u = list(env.board) + [
            u for idx, u in enumerate(env.bench) if idx != exclude_bench_idx
        ]
        if extra_unit is not None:
            all_u.append(extra_unit)
        cap = env.deploy_cap
        if len(all_u) <= cap:
            return all_u

        roster_cov = env._covenant_counts(all_u)
        core_set_r = set(env.catalog.core_covenants)
        chosen: list[UnitInst] = []
        remaining = list(all_u)
        chosen_names: set[str] = set()
        cur_cov: dict[str, int] = {}
        melee_cnt = 0
        healer_cnt = 0
        aa_cnt = 0
        need_aa = 3 if env.current_preview.has_flying else 1

        for _ in range(cap):
            best_idx = 0
            best_score = -1e9
            has_harmony_now = cur_cov.get("调和", 0) >= 1
            for idx, u in enumerate(remaining):
                score = u.combat_power
                if u.spec.name == "伊桑" and (not u.elite) and (not u.equips):
                    score -= 18.0 if env.focus_faction else 14.0
                if u.spec.name in chosen_names:
                    score -= 12.0
                else:
                    u_eff_covs = u.effective_covenants()
                    u_has_harmony = "调和" in u_eff_covs
                    for cov in u_eff_covs:
                        th = env.catalog.cov_threshold.get(cov, 3)
                        raw_now = cur_cov.get(cov, 0)
                        c_now = raw_now + (1 if (has_harmony_now and cov in core_set_r and raw_now >= 1) else 0)
                        if cov == "调和":
                            if not has_harmony_now:
                                completes_s2 = any(cur_cov.get(fc, 0) == 5 for fc in core_set_r)
                                completes_focus_s2 = bool(env.focus_faction and cur_cov.get(env.focus_faction, 0) == 5)
                                if completes_s2:
                                    score += 95.0 + (45.0 if completes_focus_s2 else 0.0)
                                elif any(roster_cov.get(fc, 0) >= 5 for fc in core_set_r):
                                    score += 75.0
                                else:
                                    score += 25.0
                        elif c_now + 1 == th or (u_has_harmony and not has_harmony_now and cov in core_set_r and raw_now + 2 == th):
                            score += 24.0 + 0.16 * env.layers.get(cov, 0)
                        elif c_now + 1 == th * 2 or (u_has_harmony and not has_harmony_now and cov in core_set_r and raw_now + 2 == th * 2):
                            score += 85.0 + 0.30 * env.layers.get(cov, 0)
                            if env.focus_faction and cov == env.focus_faction:
                                score += 45.0
                        elif roster_cov.get(cov, 0) >= th * 2 and c_now < th * 2:
                            score += 60.0 + 0.22 * env.layers.get(cov, 0)
                            if env.focus_faction and cov == env.focus_faction:
                                score += 40.0
                        elif env.focus_faction and cov == env.focus_faction and env.stage2_focus_weight > 0.0 and c_now < 6:
                            score += 22.0 + 0.10 * env.layers.get(cov, 0)
                        elif roster_cov.get(cov, 0) >= th and c_now < th:
                            score += 10.0
                if u.spec.is_melee and not u.spec.is_healer and melee_cnt < min(3, max(1, cap // 3)):
                    score += 7.5
                if u.spec.is_healer and healer_cnt < 1 and cap >= 4:
                    score += 11.0
                if u.spec.anti_air and not u.spec.is_healer and aa_cnt < need_aa:
                    score += 10.0 if env.current_preview.has_flying else 3.5
                if score > best_score:
                    best_score = score
                    best_idx = idx
            pick = remaining.pop(best_idx)
            chosen.append(pick)
            if pick.spec.is_melee and not pick.spec.is_healer:
                melee_cnt += 1
            if pick.spec.is_healer:
                healer_cnt += 1
            if pick.spec.anti_air and not pick.spec.is_healer:
                aa_cnt += 1
            if pick.spec.name not in chosen_names:
                chosen_names.add(pick.spec.name)
                for cov in pick.effective_covenants():
                    cur_cov[cov] = cur_cov.get(cov, 0) + 1
        return chosen

    def _can_safely_flip_bench(self, env: StrongholdRLEnv, op: OperatorSpec) -> bool:
        """公开预演：满编且整备有空位时，买入该工具人是否 100% 落入整备区而不劫持任何场上干员。"""
        if len(env.board) < env.deploy_cap or len(env.bench) >= BENCH_CAPACITY - 1:
            return False
        b_now = self._simulate_auto_roster(env)
        b_after = self._simulate_auto_roster(env, extra_unit=UnitInst(spec=op, elite=False))
        return {id(u) for u in b_now} == {id(u) for u in b_after}

    def _score_ethan_flip(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        primary: str,
        eff_price: int,
    ) -> float:
        """
        全 10 大阵营通用「伊桑」买→卖随机抽体系卡算法评分：
          - 仅当本数 >=2、价格 <=3、整备有翻牌空位、满编落板凳不劫持场上主力，且当前人数最多盟约严格等于主阵营时触发；
          - 按当前本数实际可抽池（env._ethan_draw_pool）精确计算 4 项期望收益：
            1) 缺 6 核未拥有干员命中率（primary_cnt ∈ {3,4,5}）；
            2) 听牌三合一/凑对子命中率；
            3) 高阶（4–6 阶）主力命中率；
            4) 带 <获得时> 叠层规则的体系干员命中率（投资人 2x/3x 时放大 1.35 倍）。
          - 官方普通与精锐伊桑售出均仅给 1 张卡，绝不攒 3 合精锐；整备区已有未卖伊桑时返回 0 等卖牌阶段先卖。
        """
        if op.name != "伊桑" or env.level < 2 or eff_price > 3:
            return 0.0
        if any(u.spec.name == "伊桑" and not u.elite for u in env.bench):
            return 0.0
        if not self._can_safely_flip_bench(env, op):
            return 0.0
        top_cov, pool = env._ethan_draw_pool()
        if top_cov != primary or not pool:
            return 0.0

        n_pool = float(len(pool))
        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        primary_cnt = env._covenant_counts(all_u).get(primary, 0)

        unowned_hits = sum(1 for o in pool if o.name not in owned_names)
        triple_hits = sum(
            1
            for o in pool
            if (o.name not in elite_names)
            and env._count_non_elite(o.name) >= (1 if o.name in TWO_MERGE_ELITE_OPS else 2)
        )
        pair_hits = sum(
            1
            for o in pool
            if (o.name not in elite_names)
            and o.name not in TWO_MERGE_ELITE_OPS
            and env._count_non_elite(o.name) == 1
        )
        high_tier_hits = sum(1 for o in pool if o.tier >= 4)
        acq_stack_hits = sum(
            1 for o in pool if any(r[0] == "acquire" for r in o.n_stack_rules)
        )
        inv_boost = 1.35 if env._current_investor_mult() >= 2 else 1.0

        ev = 82.0 + 6.0 * max(0, env.level - 2)
        if primary_cnt in (3, 4, 5) and unowned_hits > 0:
            ev += 32.0 * (unowned_hits / n_pool) + (18.0 if primary_cnt == 5 else (10.0 if primary_cnt == 4 else 0.0))
        ev += 45.0 * (triple_hits / n_pool) + 18.0 * (pair_hits / n_pool)
        ev += 24.0 * (high_tier_hits / n_pool)
        ev += 34.0 * (acq_stack_hits / n_pool) * inv_boost
        if eff_price == 0:
            ev += 28.0
        return min(155.0, max(80.0, ev))

    def _eval_off_faction_hijack_penalty(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        primary: str,
    ) -> float:
        """
        全回合防破【独行】铁律 + 满编非主核散件劫持护盾：
          1. 严禁凑出 2 名异名【独行】干员触发 th*2=2 (+85分) 将废卡焊死场上并废掉艾丝黛尔★/水灯心★ +60% 攻血与 +15 初技；
          2. 主阵营核心卡、调和神卡、Mon3tr 100% 豁免，绝不阻碍 6 核与顶级终端；
          3. 满编买入新非主核散件前预演是否踢掉唯一奶妈、破坏 5 精锐绝技、降低主盟约档位或漏对空。
        """
        all_u = env._all_units()
        is_primary = primary in op.core_covenants

        if "独行" in op.additional_covenants:
            owned_duxing = {u.spec.name for u in all_u if "独行" in u.effective_covenants()}
            if owned_duxing and op.name not in owned_duxing:
                return -280.0
            if primary == "卡西米尔" and not is_primary and op.name not in KAZ_SOLO_DUXING:
                return -220.0
            if op.name == "地灵" and not is_primary and ("萨尔贡" not in env.banned_core or primary == "维多利亚"):
                return -90.0

        if is_primary or "调和" in op.all_covenants or op.name == "Mon3tr":
            return 0.0

        kaz_cap_pen = 0.0
        if primary == "卡西米尔":
            # 通用防掉精锐护盾：禁止无合并非医疗散件买进后把场上精锐挤下场
            if not op.is_healer:
                need_m_k = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                if len(all_u) >= env.deploy_cap and env._count_non_elite(op.name) < need_m_k:
                    b_now_k = self._simulate_auto_roster(env)
                    b_after_k = self._simulate_auto_roster(env, extra_unit=UnitInst(spec=op, elite=False))
                    if sum(1 for u in b_after_k if u.elite) < sum(1 for u in b_now_k if u.elite):
                        return -300.0
            owned_names_k = {u.spec.name for u in all_u}
            flex_el_k = self._kaz_non_core_elites(env)
            allow_l1_k = env.level == 1 or (op.name in KAZ_L1_HYPERROLL and op.name in owned_names_k and flex_el_k < 3)
            eff_flex_k = (KAZ_ALLOWED_FLEX | KAZ_L1_HYPERROLL) if allow_l1_k else KAZ_ALLOWED_FLEX
            if op.is_healer:
                if env.strategy_id == "band_amedic":
                    return -220.0
                has_3h = any(u.spec.is_healer and u.spec.max_targets >= 3 for u in all_u)
                owned_h = {u.spec.name for u in all_u if u.spec.is_healer}
                if has_3h and op.name not in owned_h:
                    return -220.0
                if op.max_targets < 3 and owned_h and op.name not in owned_h:
                    return -220.0
            elif op.name in KAZ_ECO_FLIPS:
                if self._can_safely_flip_bench(env, op):
                    return 0.0
                return -220.0
            else:
                if flex_el_k >= 3 and op.name not in owned_names_k:
                    return -220.0
                if env.level >= 2 and op.name in KAZ_L1_HYPERROLL and op.name not in KAZ_ALLOWED_FLEX and env._count_non_elite(op.name) == 0:
                    return -200.0
                if op.name not in eff_flex_k:
                    if len(env.board) >= 2 or env.round_num >= 3:
                        kaz_cap_pen = min(kaz_cap_pen, -180.0)
                    if op.name in ("蛇屠箱", "泡泡", "夏栎", "地灵"):
                        kaz_cap_pen = min(kaz_cap_pen, -180.0)
                if env.in_promo_shop and op.name not in eff_flex_k and len(all_u) >= env.deploy_cap:
                    b_now_p = self._simulate_auto_roster(env)
                    b_after_p = self._simulate_auto_roster(env, extra_unit=UnitInst(spec=op, elite=False))
                    if {id(u) for u in b_now_p} != {id(u) for u in b_after_p}:
                        kaz_cap_pen = min(kaz_cap_pen, -260.0)
                if kaz_cap_pen < 0.0:
                    return kaz_cap_pen
                if any("调和" in u.spec.all_covenants for u in all_u) and op.core_covenants:
                    all_cov_h = env._covenant_counts(all_u)
                    if any(c != primary and all_cov_h.get(c, 0) >= 1 for c in op.core_covenants):
                        return -180.0

        if op.name == "伊桑" and self._can_safely_flip_bench(env, op):
            if env._most_common_covenant(exclude_name="伊桑") == primary:
                return 0.0
        if len(all_u) < env.deploy_cap:
            return 0.0
        need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
        if env._count_non_elite(op.name) >= need_m:
            return 0.0
        if any(u.spec.name == op.name for u in all_u):
            return 0.0

        board_now = self._simulate_auto_roster(env)
        board_after = self._simulate_auto_roster(env, extra_unit=UnitInst(spec=op, elite=False))
        if {id(u) for u in board_now} == {id(u) for u in board_after}:
            return 0.0

        pen = 0.0
        has_med_strat = env.strategy_id == "band_amedic"
        heal_before = has_med_strat or any(u.spec.is_healer for u in board_now)
        heal_after = has_med_strat or any(u.spec.is_healer for u in board_after)
        if heal_before and not heal_after:
            pen -= 180.0

        el_before = sum(1 for u in board_now if u.elite)
        el_after = sum(1 for u in board_after if u.elite)
        if el_before >= 5 and el_after < 5:
            pen -= 150.0
        elif el_after < el_before and not op.is_healer:
            pen -= 85.0

        cov_before = dict(env._active_covenants(env._covenant_counts(board_now)))
        cov_after = dict(env._active_covenants(env._covenant_counts(board_after)))
        if cov_after.get(primary, 0) < cov_before.get(primary, 0):
            pen -= 170.0
        if cov_before.get("独行", 0) > cov_after.get("独行", 0):
            pen -= 160.0

        if env.current_preview.has_flying:
            aa_before = sum(1 for u in board_now if u.spec.anti_air and not u.spec.is_healer)
            aa_after = sum(1 for u in board_after if u.spec.anti_air and not u.spec.is_healer)
            if aa_after < aa_before and aa_after < 3:
                pen -= 80.0

        return pen

    @staticmethod
    def _damaztic_ready_carriers(env: StrongholdRLEnv, primary: str) -> list[UnitInst]:
        """严格对齐 env.py：唯有场上干员已佩戴『变形同构体』且尚有空装备槽、尚未拥有主盟约时，搭档装备才真实增加主盟约人口！"""
        return [
            u
            for u in env.board
            if len(u.equips) < MAX_EQUIPS_PER_UNIT
            and any(e.spec.name == "变形同构体" for e in u.equips)
            and primary not in u.effective_covenants()
        ]

    @classmethod
    def _has_damaztic_anywhere_for_primary(cls, env: StrongholdRLEnv, primary: str) -> bool:
        if cls._damaztic_ready_carriers(env, primary):
            return True
        if any(e.spec.name == "变形同构体" for e in env.equip_bag):
            return any(len(u.equips) == 0 and primary not in u.spec.all_covenants for u in env.board)
        return False

    @staticmethod
    def _has_primary_partner_emblem_waiting(env: StrongholdRLEnv, primary: str) -> bool:
        return any(TRANSFORM_EQUIP_COVENANT.get(e.spec.name) == primary for e in env.equip_bag) or any(
            len(u.equips) < MAX_EQUIPS_PER_UNIT
            and primary not in u.spec.all_covenants
            and any(TRANSFORM_EQUIP_COVENANT.get(e.spec.name) == primary for e in u.equips)
            for u in env.board
        )

    @staticmethod
    def _find_best_mimic_pair(env: StrongholdRLEnv) -> OperatorSpec | None:
        """镜像 env._acquire_equipment 对『拟态物质』的目标对子选择规则。"""
        pair_specs: dict[str, OperatorSpec] = {}
        for u_p in env._all_units():
            if (not u_p.elite) and env._count_non_elite(u_p.spec.name) >= 2:
                pair_specs[u_p.spec.name] = u_p.spec
        if not pair_specs:
            return None
        return max(
            pair_specs.values(),
            key=lambda o: (
                bool(env.focus_faction and env.focus_faction in o.core_covenants),
                o.tier,
                o.normal_power,
            ),
        )

    # =========================================================================
    # 2. 0 元三选一晋升商店
    # =========================================================================
    def _pick_promo_action(self, env: StrongholdRLEnv, mask: np.ndarray, primary: str) -> int:
        best_act = -1
        best_sc = -1e9

        prof = self._profile(primary)
        prio_ops: dict[str, float] = prof["priority_ops"]
        low_ops: frozenset[str] = prof["low_prio_ops"]
        extra_helpers: tuple[str, ...] = prof["extra_helpers"]

        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        board_names = {u.spec.name for u in env.board}
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)

        # 卡西米尔晋升商店未满 6 核时：最高优先级抢未拥有调和（Pith/魔王）与未拥有卡西米尔新面孔！
        if primary == "卡西米尔" and primary_cnt < 6:
            kaz_best_a = -1
            kaz_best_p = -1e9
            for s in range(SHOP_SLOTS):
                act_k = ACT_BUY_START + s
                if not mask[act_k] or env.shop[s].op_spec is None:
                    continue
                op_k = env.shop[s].op_spec
                if "调和" in op_k.all_covenants and op_k.name not in owned_names:
                    sc_k = 500.0 + op_k.tier * 10.0
                    if sc_k > kaz_best_p:
                        kaz_best_p = sc_k
                        kaz_best_a = act_k
                elif primary in op_k.core_covenants and op_k.name not in owned_names:
                    sc_k = 420.0 + op_k.tier * 15.0 + (30.0 if op_k.name in KAZ_CORE_GODS else 0.0)
                    if sc_k > kaz_best_p:
                        kaz_best_p = sc_k
                        kaz_best_a = act_k
            if kaz_best_a >= 0:
                return kaz_best_a
        has_any_healer = self._has_any_healer_on_board(env)
        has_strong_healer = self._has_strong_healer_for(env, primary)
        aa_cnt = self._count_anti_air(env)
        melee_cnt = self._count_melee(env)
        allow_early_flex = not self._primary_has_multi_t1(env, primary)
        max_flex_elites = 3 if prof["upgrade_tempo"] == "mid_fast" else 2
        flex_elites = self._count_flex_elites(env, primary)

        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            if card.op_spec is None:
                continue
            op = card.op_spec
            sc = op.tier * 10.0 + op.normal_power * 0.35

            copies = env._count_non_elite(op.name)
            need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
            is_primary = primary in op.core_covenants
            is_harmony = "调和" in op.all_covenants

            if is_harmony:
                if op.name not in owned_names:
                    sc += 168.0
                elif op.name not in elite_names:
                    sc += 135.0 if copies >= need_m else 78.0
                else:
                    sc += 8.0
            elif is_primary:
                sc += 98.0 + prio_ops.get(op.name, 0.0) * 0.75
                if op.name not in owned_names:
                    sc += 135.0 if primary_cnt < 6 else (48.0 if op.name in FACTION_FINISHERS else 18.0)
                if op.name not in elite_names:
                    on_b_bonus = 24.0 if op.name in board_names else 0.0
                    low_pen = -40.0 if (op.name in low_ops and op.name in owned_names) else 0.0
                    if copies >= need_m:
                        sc += 165.0 + op.tier * 12.0 + on_b_bonus + low_pen
                    elif copies == 1:
                        sc += 82.0 + op.tier * 5.0 + on_b_bonus + low_pen
                if op.n_stack_rules or op.name in FACTION_KEY_ENGINES.get(primary, ()):
                    sc += 26.0
                if op.max_targets >= 3:
                    sc += 18.0
            else:
                if op.is_healer and not has_any_healer:
                    sc += 120.0 if op.max_targets >= 3 else 72.0
                elif op.is_healer and not has_strong_healer and op.max_targets >= 3:
                    sc += 86.0
                elif op.name in TRUE_FLEX_GODS:
                    if op.name == "云迹" and allow_early_flex and flex_elites >= 2 and op.name not in board_names:
                        sc -= 60.0
                    elif op.name not in elite_names:
                        if copies >= need_m:
                            sc += 132.0
                        elif copies == 1:
                            sc += 64.0
                        else:
                            sc += TRUE_FLEX_GODS[op.name] * 1.25
                elif allow_early_flex and (op.name in EARLY_FLEX_HELPERS or op.name in extra_helpers) and flex_elites < max_flex_elites and op.name not in elite_names:
                    if copies >= need_m:
                        sc += 118.0
                    elif copies == 1:
                        sc += 54.0
                    elif op.name in extra_helpers:
                        sc += 32.0
                elif op.name == "温蒂":
                    sc += 46.0
                elif copies >= need_m and op.tier >= 3 and op.name not in elite_names:
                    sc += 68.0

                if aa_cnt < prof["min_aa"] and op.anti_air and not op.is_healer:
                    sc += 32.0
                if melee_cnt < prof["min_melee"] and op.is_melee and not op.is_healer and op.n_block >= 2:
                    sc += 32.0 + (12.0 if op.n_block >= 3 else 0.0)
                if primary == "乌萨斯" and "突袭" in op.additional_covenants and "赫拉格" in owned_names:
                    if all_cov.get("突袭", 0) < 2 and op.tier >= 3:
                        sc += 38.0

            sc += self._eval_off_faction_hijack_penalty(env, op, primary)

            if sc > best_sc:
                best_sc = sc
                best_act = act

        if best_act >= 0:
            return best_act

        sell_act = self._pick_weakest_sell(env, mask, primary)
        return sell_act if sell_act >= 0 else ACT_END_BALANCED

    # =========================================================================
    # 3. 必买神器与正期望消耗品
    # =========================================================================
    def _pick_urgent_consumable_or_artifact(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
    ) -> int:
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            card = env.shop[s]
            if card.bought or card.kind != "equipment" or card.eq_spec is None:
                continue
            if card.eq_spec.name == "人事部文档" and env.deploy_cap < 9:
                if mask[act]:
                    return act
                eff_p = env._effective_card_price(card)
                if env.money < eff_p and env.bench:
                    avail_sell = sum(u.sell_value() for u in env.bench if self._is_disposable_unit(env, u, primary, strict=False))
                    if env.money + avail_sell >= eff_p:
                        sell_a = self._pick_weakest_sell(env, mask, primary, only_disposable=True)
                        if sell_a >= 0:
                            return sell_a

        all_u = env._all_units()
        elite_names = {u.spec.name for u in all_u if u.elite}
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        elites_board = sum(1 for u in env.board if u.elite)

        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            if card.kind != "equipment" or card.eq_spec is None:
                continue
            name = card.eq_spec.name
            eff_p = env._effective_card_price(card)
            if name == "盟约之币":
                return act
            if name == "驮兽储蓄罐" and env.money - eff_p >= max(0, reserve - 2):
                return act
            if name == "精打细算玩偶" and env.round_num <= 11 and env.money - eff_p >= max(0, reserve - 1):
                return act
            if name == "拟态物质":
                best_pair = self._find_best_mimic_pair(env)
                if best_pair is not None:
                    is_key_pair = (
                        primary in best_pair.core_covenants
                        or "调和" in best_pair.all_covenants
                        or best_pair.name in TRUE_FLEX_GODS
                    )
                    if is_key_pair and (best_pair.name not in elite_names or elites_board < 5):
                        if best_pair.tier >= 3 or (elites_board == 4 and env.round_num >= 8):
                            return act
            if name in ("寻呼模块", "简易通讯机") and env.level >= 3 and env.money - eff_p >= reserve:
                top_c = env.focus_faction or env._most_common_covenant()
                if top_c == primary and (primary_cnt < 6 or name == "寻呼模块"):
                    if len(env.board) < env.deploy_cap or len(env.bench) < BENCH_CAPACITY - 1:
                        return act
            if name == "随身身份牌" and len(env.board) >= 2 and env.money - eff_p >= reserve:
                top_u = max(all_u, key=lambda u: u.combat_power, default=None)
                if top_u is not None and top_u.spec.all_covenants:
                    fc = top_u.spec.all_covenants[0]
                    if fc == primary:
                        return act
        return -1

    # =========================================================================
    # 4. 毒装销毁、顶级装二合一与精准边际战力穿戴路由（100% 镜像最新 env._equip_from_bag）
    # =========================================================================
    @staticmethod
    def _simulate_env_equip_choice(env: StrongholdRLEnv, to_tank: bool) -> tuple[EquipInst, UnitInst] | None:
        """100% 镜像最新 env._equip_from_bag 的目标装备与穿戴干员选择逻辑（含变形同构体、不融冰与萨尔贡浓茶路由）。"""
        if not env.equip_bag or not env.board:
            return None
        open_units = [u for u in env.board if len(u.equips) < MAX_EQUIPS_PER_UNIT]
        if not open_units:
            return None

        has_damaztic_carrier = any(
            any(e.spec.name == "变形同构体" for e in u.equips) for u in open_units
        )
        board_cov_now = env._covenant_counts(env.board)
        focus_emblem_idx = -1
        if has_damaztic_carrier and env.focus_faction and board_cov_now.get(env.focus_faction, 0) < 6:
            for idx_e, e_inst in enumerate(env.equip_bag):
                if TRANSFORM_EQUIP_COVENANT.get(e_inst.spec.name) == env.focus_faction:
                    if focus_emblem_idx < 0 or (e_inst.elite and not env.equip_bag[focus_emblem_idx].elite):
                        focus_emblem_idx = idx_e

        if focus_emblem_idx >= 0:
            eq_idx = focus_emblem_idx
        elif to_tank:
            eq_idx = max(range(len(env.equip_bag)), key=lambda i: env.equip_bag[i].spec.defensive_score(env.equip_bag[i].elite))
        else:
            eq_idx = max(range(len(env.equip_bag)), key=lambda i: env.equip_bag[i].spec.offensive_score(env.equip_bag[i].elite))

        chosen_eq = env.equip_bag[eq_idx]
        eq_name = chosen_eq.spec.name
        eq_cov = TRANSFORM_EQUIP_COVENANT.get(eq_name)

        damaztic_holders = (
            [u for u in open_units if any(e.spec.name == "变形同构体" for e in u.equips) and eq_cov not in u.effective_covenants()]
            if eq_cov
            else []
        )
        if eq_name == "变形同构体":
            partner_holders = [
                u for u in open_units
                if any(
                    (c_p := TRANSFORM_EQUIP_COVENANT.get(e.spec.name)) is not None and c_p not in u.spec.all_covenants
                    for e in u.equips
                )
            ]
            pool_d = partner_holders or [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(
                pool_d,
                key=lambda u: (
                    any(TRANSFORM_EQUIP_COVENANT.get(e.spec.name) == env.focus_faction for e in u.equips) if env.focus_faction else False,
                    u.elite,
                    u.spec.tier,
                    u.combat_power,
                ),
            )
        elif damaztic_holders:
            role_pool = (
                ([u for u in damaztic_holders if not u.spec.is_healer] or damaztic_holders)
                if not to_tank
                else ([u for u in damaztic_holders if u.spec.is_melee] or damaztic_holders)
            )
            target = max(role_pool, key=lambda u: (u.elite, u.spec.tier, u.combat_power))
        elif eq_name == "谢拉格不融冰":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=env._ice_driver_key)
        elif eq_name == "萨尔贡浓茶":
            target = max(open_units, key=env._sargon_tea_driver_key)
        elif eq_name == "莱塔尼亚小鼓":
            target = max(open_units, key=env._leithanien_drum_driver_key)
        elif eq_name == "卡西米尔竞技旗":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=env._kazimierz_flag_driver_key)
        elif eq_name in ("维式重锤", "终极维式重锤") or eq_name in SPECIAL_VICTORIA_HAMMERS:
            vic_open = [u for u in open_units if "维多利亚" in u.effective_covenants()]
            cands = vic_open or [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(
                cands,
                key=lambda u: (
                    1 if (u.spec.name == "白铁" and not chosen_eq.elite and eq_name not in NON_ELITE_EQUIPS and env.round_num < TOTAL_ROUNDS) else 0,
                    1 if len(u.equips) == 0 else 0,
                    1 if not u.spec.is_healer else 0,
                    u.elite,
                    u.spec.tier,
                    u.combat_power,
                ),
            )
        elif eq_name == "炎国短刀":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: ("炎" in u.effective_covenants(), u.elite, u.spec.tier, u.combat_power))
        elif eq_name == "伊比利亚骨刺刀":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: (u.spec.name in ("蓝毒", "棘刺", "海沫", "引星棘刺"), "伊比利亚" in u.effective_covenants(), u.elite, u.combat_power))
        elif eq_name == "叙拉古正装":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: ("叙拉古" in u.effective_covenants(), u.elite, u.spec.tier, u.combat_power))
        elif eq_name == "阿戈尔重刃":
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: (u.spec.name in ("乌尔比安", "克莱门莎", "斯卡蒂", "归溟幽灵鲨", "幽灵鲨"), "阿戈尔" in u.effective_covenants(), u.elite, u.combat_power))
        elif to_tank:
            cands = [u for u in open_units if u.spec.is_melee] or open_units
            target = max(cands, key=lambda u: (1 if (u.spec.name == "白铁" and not chosen_eq.elite and eq_name not in NON_ELITE_EQUIPS and env.round_num < TOTAL_ROUNDS) else 0, 1 if ("维多利亚" in u.effective_covenants() and len(u.equips) == 0 and board_cov_now.get("维多利亚", 0) >= 3) else 0, u.spec.n_block, u.elite, u.combat_power))
        else:
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: (1 if ("维多利亚" in u.effective_covenants() and len(u.equips) == 0 and board_cov_now.get("维多利亚", 0) >= 3) else 0, not u.spec.is_melee, u.elite, u.spec.tier, u.combat_power))
        return chosen_eq, target

    def _eval_equip_on_unit(
        self,
        env: StrongholdRLEnv,
        eq_inst: EquipInst,
        u: UnitInst,
        primary: str,
    ) -> float:
        es = eq_inst.spec
        is_el_eq = eq_inst.elite
        s = u.spec
        has_healer = self._has_any_healer_on_board(env)

        no_heal = es.e_no_heal if is_el_eq else es.n_no_heal
        if no_heal and has_healer:
            return -200.0 if s.is_melee else -80.0
        if es.name == "源石溶剂" and (not has_healer) and env.round_num <= 6:
            return -100.0

        atk_g = es.e_atk if is_el_eq else es.n_atk
        hp_g = es.e_hp if is_el_eq else es.n_hp
        def_g = es.e_def if is_el_eq else es.n_def
        aspd_g = es.e_aspd if is_el_eq else es.n_aspd
        blk_g = es.e_block if is_el_eq else es.n_block
        reg_g = es.e_regen_flat if is_el_eq else es.n_regen_flat
        sp_rate_g = es.e_sp_rate if is_el_eq else es.n_sp_rate
        shared_init_sp_g = es.e_shared_init_sp if is_el_eq else es.n_shared_init_sp

        if reg_g < 0 and s.is_melee and not self._has_strong_healer_for(env, primary):
            return -40.0

        u_atk = s.e_atk if u.elite else s.n_atk
        u_iv = s.e_interval if u.elite else s.n_interval
        u_sf = s.e_skill_factor if u.elite else s.n_skill_factor
        u_aspd = s.e_aspd if u.elite else s.n_aspd
        u_hp = s.e_hp if u.elite else s.n_hp
        u_def = s.e_def if u.elite else s.n_def

        eff_covs_now = set(u.effective_covenants())
        has_damaztic_on_u = any(e.spec.name == "变形同构体" for e in u.equips) or es.name == "变形同构体"
        gained_covs: set[str] = set()
        if has_damaztic_on_u:
            if es.name == "变形同构体":
                for e in u.equips:
                    c_p = TRANSFORM_EQUIP_COVENANT.get(e.spec.name)
                    if c_p and c_p not in eff_covs_now:
                        gained_covs.add(c_p)
            else:
                eq_cov = TRANSFORM_EQUIP_COVENANT.get(es.name)
                if eq_cov and eq_cov not in eff_covs_now:
                    gained_covs.add(eq_cov)
        eff_covs_after = eff_covs_now | gained_covs

        raw_dps = (u_atk / max(0.3, u_iv)) * u_sf * (u_aspd / 100.0) * (1.0 + 0.45 * max(0, s.max_targets - 1))
        if s.is_healer and s.name != "缇缇":
            raw_dps *= 0.25
        cov_mult = 1.45 if primary in eff_covs_after else 1.0
        el_mult = 1.45 if u.elite else 0.72
        dps_carrier = (raw_dps / 600.0) * cov_mult * el_mult

        tank_carrier = (
            ((u_hp / 2200.0) + (u_def / 450.0))
            * (1.85 if (s.is_melee and not s.is_healer) else 0.55)
            * (1.25 if s.n_block >= 3 else 1.0)
            * (1.30 if u.elite else 0.85)
        )

        val = (atk_g * 2.4 + aspd_g / 80.0) * dps_carrier + (
            hp_g * 1.9 + def_g * 1.9 + blk_g * 0.45 + max(0.0, reg_g) / 220.0
        ) * tank_carrier

        counts = env._covenant_counts(env.board)
        active_map = dict(env._active_covenants(counts))

        for gc in gained_covs:
            if gc == primary:
                val += 45.0 + 18.0 * dps_carrier
            elif counts.get(gc, 0) + 1 in (env.catalog.cov_threshold.get(gc, 2), 3):
                val += 16.0

        ucovs = set(eff_covs_after)
        if "调和" in ucovs and "调和" in active_map:
            ucovs |= {c for c in active_map if c in env.catalog.core_covenants}

        # 萨尔贡浓茶（技力自然回复）与迅捷作战粮（同盟约初始技力，卡涅利安赠送）精准载具评估
        sp_on_atk_u = s.e_sp_on_atk if u.elite else s.n_sp_on_atk
        if sp_rate_g > 0.0 and not sp_on_atk_u:
            val += sp_rate_g * 36.0 * (1.35 if "萨尔贡" in ucovs else 0.90) * (1.25 if u.elite else 0.90)
        if shared_init_sp_g > 0.0:
            shared_allies = sum(
                1 for bu in env.board if bu is not u and bool(ucovs & set(bu.effective_covenants()))
            )
            total_init_sp = shared_init_sp_g * (1 + shared_allies)
            sp_cost_u = s.e_sp_cost if u.elite else s.n_sp_cost
            init_sp_u = s.e_init_sp if u.elite else s.n_init_sp
            sp_need = 3.0 if s.name == "真言" else (max(3.0, sp_cost_u - init_sp_u) if sp_cost_u > 0.0 else 12.0)
            eff_sp_gain = min(total_init_sp, sp_need)
            val += eff_sp_gain * 0.95 * (1.35 if u.elite else 0.80) * (1.25 if primary in ucovs else 0.80)

        if es.name in ("多功能补剂", "卫戍推荐信"):
            for c in ucovs:
                if c in active_map and c not in NON_STACKABLE_COVENANTS:
                    val += 18.0 if c == primary else (10.0 if c in env.catalog.core_covenants else 3.5)
        elif es.name == "佣兵名牌":
            b_merc = (0.12 if is_el_eq else 0.06) * min(8, len(active_map))
            val += b_merc * 2.2 * (dps_carrier + 0.6 * tank_carrier)
        elif es.name == "乌萨斯呼吸器" and "突袭" in ucovs and active_map.get("突袭", 0) > 0:
            val += 18.0 + 8.0 * dps_carrier
        elif es.name == "谢拉格不融冰" and not s.is_healer:
            val += 14.0 * dps_carrier
        elif es.name == "莱塔尼亚小鼓":
            val += (18.0 if s.name == "纯烬艾雅法拉" else (16.0 * dps_carrier if not s.is_healer else 4.0))
        elif es.name == "卡西米尔竞技旗" and not s.is_healer:
            val += (18.0 + (10.0 if "卡西米尔" in ucovs else 0.0)) * dps_carrier
        elif es.name == "可靠怀表" and not sp_on_atk_u:
            dur_u = s.e_skill_dur if u.elite else s.n_skill_dur
            val += (22.0 if dur_u <= 1.0 else 8.0) * (dps_carrier + (6.0 if "萨尔贡" in ucovs else 0.0))
        elif es.name == "炎国短刀" and not s.is_healer:
            val += (18.0 + (10.0 if "炎" in ucovs else 0.0)) * dps_carrier
        elif es.name == "伊比利亚骨刺刀" and not s.is_healer:
            val += (22.0 + (12.0 if "伊比利亚" in ucovs else 0.0)) * dps_carrier
        elif es.name == "叙拉古正装" and not s.is_healer:
            val += (18.0 + (10.0 if "叙拉古" in ucovs else 0.0)) * dps_carrier
        elif es.name == "阿戈尔重刃" and not s.is_healer:
            val += (16.0 + (12.0 if "阿戈尔" in ucovs else 0.0)) * dps_carrier
        elif es.name in ("坚固维式重锤", "电流维式重锤", "终极维式重锤", "战栗维式重锤"):
            val += (26.0 if es.name == "终极维式重锤" else 16.0) * (dps_carrier + 0.4 * tank_carrier)

        if "维多利亚" in ucovs and ("维多利亚" in active_map or primary == "维多利亚"):
            if len(u.equips) == 0:
                val += 28.0 * (1.35 if u.elite else 1.0)
            elif active_map.get("维多利亚", 0) >= 2:
                val += 14.0 * dps_carrier

        if s.name == "白铁" and (not is_el_eq) and env.round_num < TOTAL_ROUNDS:
            val += 14.0

        if primary == "卡西米尔":
            # 卡西米尔大核定向穿装：压低 0 精 Pith 抢装，把高阶攻防装集中喂给玛恩纳/耀骑士临光/锏/瑕光/远牙！
            if s.name == "Pith（优等生）":
                val *= 0.25 if not u.elite else 0.55
            elif s.name == "玛恩纳":
                val *= 2.40 if u.elite else 1.85
            elif s.name in ("耀骑士临光", "锏"):
                val *= 2.20 if u.elite else 1.75
            elif s.name in ("远牙", "瑕光", "艾丝黛尔", "薇薇安娜"):
                val *= 1.55 if u.elite else 1.20
            elif s.name in ("野鬃", "砾") and not u.elite:
                val *= 0.65

        return val

    def _best_equip_action(self, env: StrongholdRLEnv, mask: np.ndarray, primary: str) -> tuple[int, float]:
        best_act = -1
        best_val = -1e9
        if mask[ACT_EQUIP_DPS]:
            sim_d = self._simulate_env_equip_choice(env, to_tank=False)
            if sim_d is not None:
                val_d = self._eval_equip_on_unit(env, sim_d[0], sim_d[1], primary)
                if val_d > best_val:
                    best_val = val_d
                    best_act = ACT_EQUIP_DPS
        if mask[ACT_EQUIP_TANK]:
            sim_t = self._simulate_env_equip_choice(env, to_tank=True)
            if sim_t is not None:
                val_t = self._eval_equip_on_unit(env, sim_t[0], sim_t[1], primary)
                if val_t > best_val:
                    best_val = val_t
                    best_act = ACT_EQUIP_TANK
        return best_act, best_val

    def _handle_equipment(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
    ) -> int:
        prof = self._profile(primary)
        victoria_mode = bool(prof["need_early_equip"])
        has_healer = self._has_any_healer_on_board(env)

        if primary == "卡西米尔":
            # 卡西米尔延迟穿装 + 同回合自动二合精锐装备（先在背包保留散件等同名卡凑精锐，休整结束前统一穿给主力大核！）
            if env.equip_bag and mask[ACT_SELL_EQUIP]:
                weak_idx = min(range(len(env.equip_bag)), key=lambda i: (env.equip_bag[i].elite, env.equip_bag[i].spec.tier))
                weak_eq = env.equip_bag[weak_idx]
                if (weak_eq.spec.e_no_heal if weak_eq.elite else weak_eq.spec.n_no_heal) and (has_healer or env.round_num >= 4):
                    return ACT_SELL_EQUIP
                if weak_eq.spec.name == "源石溶剂" and (not has_healer) and env.round_num <= 6:
                    return ACT_SELL_EQUIP
            if env.equip_bag:
                bag_mergeable = {
                    e.spec.name
                    for e in env.equip_bag
                    if (not e.elite)
                    and not e.spec.n_no_heal
                    and e.spec.name not in ("变形同构体", "拟态物质", "天马之盔", "天马之枪", "天马之耀", "源石溶剂")
                }
                if bag_mergeable:
                    for s in range(SHOP_SLOTS):
                        act = ACT_BUY_START + s
                        if mask[act] and env.shop[s].kind == "equipment" and env.shop[s].eq_spec and env.shop[s].eq_spec.name in bag_mergeable:
                            if env.money - env._effective_card_price(env.shop[s]) >= reserve:
                                return act
            must_now = (
                len(env.equip_bag) >= EQUIP_BAG_CAPACITY - 1
                or any(e.elite or e.spec.name in ("变形同构体", "天马之耀") for e in env.equip_bag)
            )
            if must_now and env.equip_bag and (mask[ACT_EQUIP_DPS] or mask[ACT_EQUIP_TANK]) and env.board:
                best_act, best_val = self._best_equip_action(env, mask, primary)
                if best_act >= 0 and best_val > -50.0:
                    return best_act
            if len(env.equip_bag) >= EQUIP_BAG_CAPACITY and mask[ACT_SELL_EQUIP]:
                return ACT_SELL_EQUIP
            return -1

        # 0 损主动销毁背包最弱槽位中的绝食禁疗毒装（虹彩活血饮料）及早期无奶烧血源石溶剂
        if env.equip_bag and mask[ACT_SELL_EQUIP]:
            weak_idx = min(range(len(env.equip_bag)), key=lambda i: (env.equip_bag[i].elite, env.equip_bag[i].spec.tier))
            weak_eq = env.equip_bag[weak_idx]
            is_noheal_cursed = (weak_eq.spec.e_no_heal if weak_eq.elite else weak_eq.spec.n_no_heal) and (
                has_healer or env.round_num >= 4
            ) and not victoria_mode
            is_burn_cursed = weak_eq.spec.name == "源石溶剂" and (not has_healer) and env.round_num <= 6
            if is_noheal_cursed or is_burn_cursed:
                return ACT_SELL_EQUIP

        if env.equip_bag:
            bag_s_normal = {
                e.spec.name
                for e in env.equip_bag
                if (not e.elite)
                and not e.spec.n_no_heal
                and not (e.spec.name == "源石溶剂" and not has_healer)
                and e.spec.name not in ("变形同构体", "拟态物质", "天马之盔", "天马之枪", "天马之耀")
                and (e.spec.name in S_TIER_EQUIPS or victoria_mode or env.round_num >= 14)
            }
            if bag_s_normal:
                for s in range(SHOP_SLOTS):
                    act = ACT_BUY_START + s
                    if not mask[act]:
                        continue
                    card = env.shop[s]
                    if card.kind == "equipment" and card.eq_spec is not None and card.eq_spec.name in bag_s_normal:
                        eff_p = env._effective_card_price(card)
                        if env.money - eff_p >= reserve:
                            return act

        if env.equip_bag and (mask[ACT_EQUIP_DPS] or mask[ACT_EQUIP_TANK]):
            if not env.board:
                return -1
            if (not victoria_mode) and env.round_num <= 2 and len(env.board) < 2 and len(env.equip_bag) < EQUIP_BAG_CAPACITY - 1 and env.money >= 2:
                return -1

            best_act = -1
            best_val = -1e9
            if mask[ACT_EQUIP_DPS]:
                sim_d = self._simulate_env_equip_choice(env, to_tank=False)
                if sim_d is not None:
                    val_d = self._eval_equip_on_unit(env, sim_d[0], sim_d[1], primary)
                    if val_d > best_val:
                        best_val = val_d
                        best_act = ACT_EQUIP_DPS
            if mask[ACT_EQUIP_TANK]:
                sim_t = self._simulate_env_equip_choice(env, to_tank=True)
                if sim_t is not None:
                    val_t = self._eval_equip_on_unit(env, sim_t[0], sim_t[1], primary)
                    if val_t > best_val:
                        best_val = val_t
                        best_act = ACT_EQUIP_TANK
            if best_act >= 0 and best_val > -50.0:
                return best_act

        if len(env.equip_bag) >= EQUIP_BAG_CAPACITY and mask[ACT_SELL_EQUIP]:
            return ACT_SELL_EQUIP

        return -1

    # =========================================================================
    # 5. 整备区纯净清理、套现与反劫持解救
    # =========================================================================
    def _clean_bench_and_cashout(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
    ) -> int:
        if not env.bench:
            return -1

        if primary == "卡西米尔":
            all_u_k0 = env._all_units()
            if env._covenant_counts(all_u_k0).get("卡西米尔", 0) >= 6 and len(env.bench) >= BENCH_CAPACITY - 3:
                for i, u in enumerate(env.bench):
                    s_act = ACT_SELL_START + i
                    if (
                        mask[s_act]
                        and "卡西米尔" not in u.effective_covenants()
                        and "调和" not in u.spec.all_covenants
                        and not u.spec.is_healer
                        and u.spec.name != "Mon3tr"
                    ):
                        return s_act
            for i, u in enumerate(env.bench):
                s_act = ACT_SELL_START + i
                if not mask[s_act]:
                    continue
                nm = u.spec.name
                if nm in ("波登可", "褐果") and not u.elite and len(env.board) >= env.deploy_cap:
                    return s_act
                if nm == "伊桑" and env._most_common_covenant(exclude_name="伊桑") == "卡西米尔" and env.level >= 2:
                    return s_act
                if nm in ("奥斯塔", "诗怀雅", "铸铁") and not u.elite and len(env.board) >= env.deploy_cap:
                    return s_act

        prof = self._profile(primary)
        all_u = env._all_units()
        board_healers = [u for u in env.board if u.spec.is_healer]
        is_multi_t1 = self._primary_has_multi_t1(env, primary)
        allow_early_flex = not is_multi_t1
        has_mon3tr = any(u.spec.name == "Mon3tr" for u in all_u)
        has_strong_h = self._has_strong_healer_for(env, primary)
        bench_crowded = len(env.bench) >= BENCH_CAPACITY - 2
        extra_h = set(prof["extra_helpers"]) if env.round_num <= 10 else set()
        protected_flex = (
            set(TRUE_FLEX_GODS.keys())
            | (set(EARLY_FLEX_HELPERS.keys()) if (allow_early_flex and env.round_num <= 9) else set())
            | extra_h
        )
        if allow_early_flex and not has_strong_h:
            protected_flex = protected_flex | set(THREE_TARGET_HEALERS)
        total_healers_owned = sum(1 for u in all_u if u.spec.is_healer)

        for i, u in enumerate(env.bench):
            act = ACT_SELL_START + i
            if not mask[act]:
                continue
            name = u.spec.name
            copies = env._count_non_elite(name)
            is_primary = primary in u.effective_covenants()

            # 1) 板上已有同名精锐调和 -> 立刻卖掉板凳重复调和精锐
            if u.elite and "调和" in u.spec.all_covenants:
                if any(bu.spec.name == name and bu.elite for bu in env.board):
                    return act

            # 2) 全 10 阵营伊桑定向抽主阵营体系卡（官方普通/精锐售出均给 1 张，不攒 3 合精锐，落板凳即卖！）
            if name == "伊桑" and env.level >= 2:
                top_c_eth = env._most_common_covenant(exclude_name="伊桑")
                if top_c_eth == primary:
                    return act
                if (not u.elite) and top_c_eth is not None and len(env.bench) >= BENCH_CAPACITY - 2 and env.money < 3:
                    return act

            # 3) 已吃完免费刷新/币/售出收益的非主阵营工具人立即套现
            if not is_primary and not u.elite and copies == 1 and len(env.board) >= env.deploy_cap:
                if name in ("诗怀雅", "奥斯塔", "褐果", "铸铁") or (name == "灵知" and env.round_num >= 6):
                    return act

            # 4) 温蒂 / 成熟海沫变现（非伊比利亚主阵营时）
            if name == "温蒂" and not is_primary:
                if u.elite or (copies == 1 and len(env.board) >= env.deploy_cap and env.round_num >= 4):
                    return act
            if name == "海沫" and not is_primary:
                if (u.elite and u.sell_value() >= 6) or (not u.elite and u.sell_value() >= 4 and copies == 1):
                    return act

            # 5) 清理已被挤到板凳的非核心杂牌（单 T1 阵营严格保护未上场的 3 目标群奶，消灭买完秒卖死循环）
            if not is_primary and name not in protected_flex:
                if is_multi_t1:
                    if u.spec.is_healer and not u.elite and copies == 1 and (has_mon3tr or len(board_healers) >= 1 or env.strategy_id == "band_amedic"):
                        return act
                else:
                    if u.spec.is_healer:
                        if not u.elite and copies == 1:
                            if has_strong_h:
                                return act
                            if len(board_healers) >= 1 and u.spec.max_targets < 3:
                                return act
                            if total_healers_owned >= 2 and u.spec.max_targets < 3:
                                return act
                        continue
                if len(env.board) >= env.deploy_cap and self._is_disposable_unit(env, u, primary, strict=True):
                    if (not u.elite and copies == 1 and env.round_num >= 4) or bench_crowded:
                        return act

            if bench_crowded and (is_multi_t1 or not u.spec.is_healer) and self._is_disposable_unit(env, u, primary, strict=True) and copies == 1:
                return act

        # 6) 反劫持解救：清理异名独行冲突卡、满溢重复低战力精锐，以及恢复被副盟约挤掉的 5 绝技/奶/独行/6 核
        board_now = self._simulate_auto_roster(env)
        has_med_strat = env.strategy_id == "band_amedic"
        heal_now = has_med_strat or any(u.spec.is_healer for u in board_now)
        el_now = sum(1 for u in board_now if u.elite)
        el_all = sum(1 for u in all_u if u.elite)
        cov_now = dict(env._active_covenants(env._covenant_counts(board_now)))
        prim_st_now = cov_now.get(primary, 0)
        duxing_names_board = {u.spec.name for u in board_now if "独行" in u.effective_covenants()}

        for i, u in enumerate(env.bench):
            sell_act = ACT_SELL_START + i
            if not mask[sell_act]:
                continue
            op = u.spec
            is_primary = primary in u.effective_covenants()
            copies = env._count_non_elite(op.name)

            if (not is_primary) and ("独行" in u.effective_covenants()):
                if any(x.spec.name != op.name and "独行" in x.effective_covenants() for x in all_u):
                    return sell_act

            if u.elite and op.elite_power < 26.0 and any(bu.spec.name == op.name and bu.elite for bu in env.board):
                if len(env.bench) >= BENCH_CAPACITY - 2 or env.round_num >= 14:
                    return sell_act

            need_rescue = (
                (el_all >= 5 and el_now < 5)
                or (not heal_now and any(x.spec.is_healer for x in all_u))
                or len(duxing_names_board) >= 2
                or (env._covenant_counts(all_u).get(primary, 0) >= 6 and prim_st_now < 2)
            )
            if need_rescue and (not is_primary) and (not u.elite) and copies == 1 and op.name not in TRUE_FLEX_GODS and not op.is_healer:
                board_fixed = self._simulate_auto_roster(env, exclude_bench_idx=i)
                el_fixed = sum(1 for x in board_fixed if x.elite)
                heal_fixed = has_med_strat or any(x.spec.is_healer for x in board_fixed)
                cov_fixed = dict(env._active_covenants(env._covenant_counts(board_fixed)))
                duxing_fixed = len({x.spec.name for x in board_fixed if "独行" in x.effective_covenants()})
                if (
                    (el_now < 5 and el_fixed >= 5)
                    or (not heal_now and heal_fixed)
                    or (len(duxing_names_board) >= 2 and duxing_fixed == 1)
                    or (prim_st_now < 2 and cov_fixed.get(primary, 0) >= 2)
                ):
                    return sell_act

        if primary == "卡西米尔":
            eff_flex_clean = (KAZ_ALLOWED_FLEX | KAZ_L1_HYPERROLL) if env.level <= 2 else KAZ_ALLOWED_FLEX
            for i, u in enumerate(env.bench):
                s_act = ACT_SELL_START + i
                if not mask[s_act]:
                    continue
                nm = u.spec.name
                if "卡西米尔" in u.effective_covenants() or "调和" in u.spec.all_covenants or nm == "Mon3tr":
                    continue
                if env.strategy_id == "band_amedic" and u.spec.is_healer:
                    return s_act
                if (not u.elite) and (not u.spec.is_healer) and nm not in eff_flex_clean and len(env.board) >= env.deploy_cap:
                    return s_act

        return -1

    # =========================================================================
    # 6. 商店买牌精细打分（全十阵营画像 + 官方萨尔贡联动 + 变形同构配对）
    # =========================================================================
    def _score_shop_cards(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
    ) -> list[tuple[float, int, int]]:
        prof = self._profile(primary)
        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        board_names = {u.spec.name for u in env.board}
        board_cov = env._covenant_counts(env.board)
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        elites_board = sum(1 for u in env.board if u.elite)
        is_multi_t1 = self._primary_has_multi_t1(env, primary)
        allow_early_flex = not is_multi_t1
        flex_elites = self._count_flex_elites(env, primary)

        damaztic_ready = self._damaztic_ready_carriers(env, primary)
        has_damaztic_any = self._has_damaztic_anywhere_for_primary(env, primary)
        partner_waiting = self._has_primary_partner_emblem_waiting(env, primary)

        has_any_healer = self._has_any_healer_on_board(env)
        has_strong_healer = self._has_strong_healer_for(env, primary)
        aa_cnt = self._count_anti_air(env)
        melee_cnt = self._count_melee(env)
        inv_mult = env._current_investor_mult(all_cov)
        linked_cov = STRAT_META.get(env.strategy_id, (0, "", 26, None, False, False))[3]
        pv = env.current_preview
        min_board_elite_pow = min((u.combat_power for u in env.board if u.elite), default=999.0)

        scored: list[tuple[float, int, int]] = []
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            eff_price = env._effective_card_price(card)

            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                copies = env._count_non_elite(op.name)
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                will_merge = copies >= need_m
                is_primary = primary in op.core_covenants
                is_zero_net = (op.name in SPECIAL_ONE_GOLD_OPS and is_primary) or (op.name == "温蒂") or (eff_price == 0)
                need_urgent_heal = (env.round_num >= 4 and not has_any_healer and op.is_healer)
                allow_break_reserve = (
                    (
                        will_merge
                        and (
                            is_primary
                            or op.name in TRUE_FLEX_GODS
                            or (allow_early_flex and (op.name in EARLY_FLEX_HELPERS or op.name in prof["extra_helpers"]))
                        )
                    )
                    or is_zero_net
                    or need_urgent_heal
                    or (is_primary and op.name not in owned_names and primary_cnt < 6)
                    or op.name in ("魔王", "Mon3tr", "云迹")
                    or (pv.has_flying and aa_cnt < prof["min_aa"] and op.anti_air and not op.is_healer)
                )
                if env.money - eff_price < reserve and not allow_break_reserve:
                    continue

                sc = self._score_operator_card(
                    env=env,
                    op=op,
                    eff_price=eff_price,
                    primary=primary,
                    primary_cnt=primary_cnt,
                    owned_names=owned_names,
                    elite_names=elite_names,
                    board_names=board_names,
                    board_cov=board_cov,
                    all_cov=all_cov,
                    elites_board=elites_board,
                    allow_early_flex=allow_early_flex,
                    flex_elites=flex_elites,
                    min_board_elite_pow=min_board_elite_pow,
                    has_strong_healer=has_strong_healer,
                    has_any_healer=has_any_healer,
                    aa_cnt=aa_cnt,
                    melee_cnt=melee_cnt,
                    inv_mult=inv_mult,
                    linked_cov=linked_cov,
                    pv=pv,
                )

                if (not is_multi_t1) and is_primary and op.name not in owned_names and primary_cnt <= 4 and has_damaztic_any:
                    if op.name in ("车尔尼", "耶拉") and len(env.equip_bag) < EQUIP_BAG_CAPACITY:
                        sc += 28.0

                if env.strategy_id == "band_bonus" and not env._bonus_used_this_round:
                    if will_merge and op.name not in elite_names:
                        sc += 28.0
                    elif copies == 1 and op.name not in elite_names and (is_primary or (allow_early_flex and op.name in EARLY_FLEX_HELPERS)):
                        sc += 14.0

                scored.append((sc, eff_price, act))

            elif card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                allow_emblem_break = (
                    primary_cnt < 6
                    and env.round_num >= 4
                    and (not is_multi_t1 or primary_cnt == 5)
                    and (
                        (TRANSFORM_EQUIP_COVENANT.get(eq.name) == primary and len(damaztic_ready) > 0)
                        or (eq.name == "变形同构体" and partner_waiting)
                    )
                )
                allow_mimic_break = eq.name == "拟态物质" and self._find_best_mimic_pair(env) is not None
                if env.money - eff_price < reserve and eq.name != "见钱眼开玩偶" and not (allow_emblem_break or allow_mimic_break):
                    continue
                sc = self._score_equipment_card(env, eq, eff_price, primary, elites_board, primary_cnt)
                if sc > 0.0:
                    scored.append((sc, eff_price, act))

        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
        return scored

    def _score_operator_card(
        self,
        *,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        eff_price: int,
        primary: str,
        primary_cnt: int,
        owned_names: set[str],
        elite_names: set[str],
        board_names: set[str],
        board_cov: dict[str, int],
        all_cov: dict[str, int],
        elites_board: int,
        allow_early_flex: bool,
        flex_elites: int,
        min_board_elite_pow: float,
        has_strong_healer: bool,
        has_any_healer: bool,
        aa_cnt: int,
        melee_cnt: int,
        inv_mult: int,
        linked_cov: str | None,
        pv: Any,
    ) -> float:
        prof = self._profile(primary)
        is_non_top2 = primary not in ("乌萨斯", "萨尔贡")
        prio_ops: dict[str, float] = prof["priority_ops"]
        low_ops: frozenset[str] = prof["low_prio_ops"]
        extra_helpers: tuple[str, ...] = prof["extra_helpers"]
        is_kaz_no_touch = (primary == "卡西米尔") and (env.strategy_id != "band_amedic")
        max_flex_elites = 2

        score = 0.0
        copies = env._count_non_elite(op.name)
        need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
        will_merge = copies >= need_m
        already_elite = op.name in elite_names
        is_primary = primary in op.core_covenants
        is_harmony = "调和" in op.all_covenants
        is_aa_dps = op.anti_air and not op.is_healer
        is_melee_aa = op.is_melee and op.anti_air and not op.is_healer
        is_aoe = (not op.is_healer) and (op.max_targets >= 3)
        is_true_flex = op.name in TRUE_FLEX_GODS
        is_early_helper = allow_early_flex and (op.name in EARLY_FLEX_HELPERS or op.name in extra_helpers)

        # ── A. 紧急防漏飞、前排肉盾防崩线 & 100% 医疗保底 ──
        if pv.has_flying and is_aa_dps and op.name not in owned_names:
            if aa_cnt < 2:
                score += 98.0
            elif aa_cnt < max(3, prof["min_aa"]):
                score += 56.0
        elif is_non_top2 and env.round_num >= 4 and is_aa_dps and aa_cnt < prof["min_aa"] and op.name not in owned_names:
            score += 24.0 + (12.0 if is_melee_aa else 0.0)

        if is_non_top2 and env.round_num >= 3 and melee_cnt < prof["min_melee"] and op.is_melee and not op.is_healer and op.n_block >= 2 and op.name not in owned_names:
            score += 22.0 + (14.0 if op.n_block >= 3 else 0.0)

        heal_start_r = 4 if is_non_top2 else 5
        has_3h_owned_any = any(u.spec.is_healer and u.spec.max_targets >= 3 for u in env._all_units())
        if op.is_healer and env.round_num >= heal_start_r and not has_any_healer:
            if op.name == "Mon3tr" or (not has_3h_owned_any) or (op.name in owned_names and not already_elite):
                score += 98.0 if op.max_targets >= 3 else 68.0

        # ── B. 主阵营干员（绝对第一优先级！）──
        if is_primary:
            on_board_now = op.name in board_names
            is_low_op = op.name in low_ops
            if will_merge:
                if not already_elite:
                    low_pen = -12.0 if (is_low_op and elites_board >= 4) else 0.0
                    score += 162.0 + op.tier * 12.0 + (20.0 if on_board_now else 0.0) + low_pen
                    if elites_board < 5:
                        score += 38.0
                    if env.strategy_id == "band_bonus" and not env._bonus_used_this_round:
                        score += 30.0
                    if env.strategy_id == "band_ioleta":
                        score += 24.0
                else:
                    if elites_board < 5 and op.elite_power >= 18.0 and not is_low_op:
                        score += 116.0 + op.tier * 8.0
                    elif (op.tier >= 3 or op.name in SPECIAL_ONE_GOLD_OPS) and not is_low_op:
                        score += 80.0 + op.tier * 6.0
                    else:
                        score += 18.0 if is_low_op else 32.0
            elif copies == 1:
                if not already_elite:
                    low_pen = -14.0 if (is_low_op and elites_board >= 3) else 0.0
                    score += 92.0 + op.tier * 5.0 + (16.0 if on_board_now else 0.0) + low_pen
                    if (is_aa_dps or op.is_healer or is_aoe) and not is_low_op:
                        score += 14.0
                elif elites_board < 5 and env.level <= 3 and op.elite_power >= 18.0 and len(env.bench) < BENCH_CAPACITY - 2 and not is_low_op:
                    score += 58.0

            if op.name not in owned_names:
                if primary_cnt < 3:
                    score += 88.0 if primary_cnt == 2 else 72.0
                elif primary_cnt < 6:
                    score += 130.0 if primary_cnt == 5 else (98.0 if primary_cnt == 4 else 80.0)
                else:
                    if len(env.board) >= env.deploy_cap and elites_board >= 4:
                        sim_after = self._simulate_auto_roster(env, extra_unit=UnitInst(spec=op, elite=False))
                        would_kick_elite = sum(1 for u in sim_after if u.elite) < min(5, elites_board)
                    else:
                        would_kick_elite = False
                    if op.name in FACTION_FINISHERS and not would_kick_elite:
                        score += 56.0 + op.tier * 4.0
                    elif op.name in HIGH_TIER_TERMINALS:
                        score += 48.0 if not would_kick_elite else 34.0
                    elif primary == "卡西米尔" and not any("卡西米尔" in u.effective_covenants() for u in env.bench) and len(env.bench) < BENCH_CAPACITY - 1:
                        # 6 卡西米尔整备区最右侧接力召唤与焰尾叠层：保证整备区至少有 1 名卡西米尔替补！
                        score += 48.0 + op.tier * 4.0
                    elif not would_kick_elite and not is_low_op:
                        score += 24.0
                    else:
                        score += 6.0
            elif copies == 0 and already_elite and elites_board < 5 and env.level <= 2 and op.elite_power >= 18.0 and not is_low_op:
                score += 44.0

            if op.n_stack_rules:
                stack_amt = sum(a for _, _, a, _ in op.n_stack_rules)
                score += min(38.0, stack_amt * 2.2 * (1.5 if env.round_num <= 10 else 0.85))
            if op.name in FACTION_KEY_ENGINES.get(primary, ()):
                score += 16.0 if op.name not in owned_names else 6.0
            if env.strategy_id == "band_closeout" and op.name == "风絮" and op.name not in owned_names:
                score += 80.0
            if primary != "乌萨斯" and op.name in prio_ops:
                w_prio = 0.65 if primary == "萨尔贡" else 0.75
                score += prio_ops[op.name] * (w_prio if not already_elite else 0.25)
            # 萨尔贡官方机制额外协同：真言按萨尔贡层数高额加攻+高频铺流沙，娜仁图亚永续强化流沙，莎草技力电池+群奶
            if primary == "萨尔贡":
                sarg_lay = env.layers.get("萨尔贡", 0)
                if op.name == "真言" and not already_elite:
                    score += 22.0 + min(24.0, sarg_lay * 0.12)
                elif op.name == "娜仁图亚" and not already_elite and primary_cnt >= 4:
                    score += 20.0
                elif op.name == "莎草" and not already_elite:
                    score += 14.0
            if is_melee_aa:
                score += 18.0
            if is_aoe:
                score += 18.0

        # ── C. 调和（魔王 / Pith）──
        elif is_harmony:
            if op.name not in owned_names:
                score += 196.0 if primary == "卡西米尔" else 156.0
            elif not already_elite:
                score += 136.0 if will_merge else (72.0 if copies == 1 else 48.0)
            else:
                score -= 25.0

        # ── D. 永驻通用神卡（云迹 / Mon3tr / 夜莺）──
        elif is_true_flex:
            is_healer_god = op.name in ("Mon3tr", "夜莺")
            if will_merge:
                if not already_elite:
                    score += 138.0 + op.tier * 10.0 + (26.0 if elites_board < 5 else 0.0)
                    if is_kaz_no_touch and op.name == "Mon3tr":
                        score += 42.0
                else:
                    score += 22.0
            elif copies == 1 and not already_elite:
                score += 76.0 if (op.name == "云迹" or is_healer_god) else 50.0
                if is_kaz_no_touch and op.name == "Mon3tr":
                    score += 36.0
            else:
                if op.name not in owned_names:
                    if is_healer_god:
                        if is_kaz_no_touch and op.name == "Mon3tr":
                            score += 118.0 if not has_strong_healer else 62.0
                        else:
                            score += 74.0 if not has_strong_healer else 28.0
                    elif op.name == "云迹":
                        score += 74.0 if (elites_board < 5 or env.level <= 4 or aa_cnt < prof["min_aa"]) else 32.0

        # ── D2. 单 T1 核心阵营前期借力精锐外挂（摆渡人 / 霜叶 / 星极 / 空弦，含云迹总上限 <=2）──
        elif is_early_helper:
            can_add = (
                (flex_elites < max_flex_elites)
                and (elites_board < 5)
                and (env.level <= (4 if op.name in extra_helpers else 3))
            )
            if will_merge and not already_elite and (flex_elites < max_flex_elites or elites_board < 5):
                score += 128.0 + op.tier * 8.0
            elif copies == 1 and not already_elite and can_add:
                score += 66.0 + (12.0 if op.name in ("摆渡人", "空弦") else 0.0)
            elif op.name not in owned_names and can_add:
                base_h = EARLY_FLEX_HELPERS.get(op.name, 26.0)
                score += base_h + (24.0 if op.name in ("星极", "空弦") else 20.0)

        # ── E. 其他非主阵营普通干员 ──
        else:
            if op.name in TWO_MERGE_ELITE_OPS and env.strategy_id == "band_bonus" and not env._bonus_used_this_round:
                if will_merge:
                    score += 96.0
                elif copies == 0 and not already_elite and env.round_num <= 8:
                    score += 48.0
            elif will_merge:
                if op.is_healer and not has_strong_healer:
                    score += 98.0
                elif op.name == "温蒂":
                    score += 82.0
                elif len(env.board) < env.deploy_cap and env.round_num <= 4:
                    score += 68.0
                else:
                    score += 10.0
            elif copies == 1 and not already_elite:
                if op.is_healer and not has_strong_healer and op.max_targets >= 3:
                    score += 58.0
                elif op.name == "温蒂" and env.level >= 4:
                    score += 42.0
                else:
                    score += 2.0

            if primary == "乌萨斯" and "赫拉格" in owned_names and "突袭" in op.additional_covenants:
                if all_cov.get("突袭", 0) < 2 and op.name not in owned_names and op.tier >= 4 and elites_board < 5:
                    score += 36.0

            if op.is_healer:
                if not has_any_healer:
                    score += 64.0 if op.max_targets >= 3 else 40.0
                elif not has_strong_healer and op.max_targets >= 3 and op.name not in owned_names:
                    score += 54.0
                else:
                    score -= 28.0

            if is_aa_dps and op.name not in owned_names and aa_cnt < max(3, prof["min_aa"]) and env.round_num <= 6:
                score += 28.0 + (12.0 if is_melee_aa else 0.0)

            if len(env.board) >= env.deploy_cap and not op.is_healer:
                if op.normal_power >= min_board_elite_pow * 0.90:
                    score -= 38.0
                elif op.is_melee and not is_aa_dps:
                    score -= 28.0

        # ── F. 前期 R1-R4 迅速铺人保血（卡西米尔 R3+ 避免买杂牌 0 星外盟约焊死场上挤走 6 卡/奶妈）──
        if len(env.board) < env.deploy_cap:
            kaz_junk_block = (
                primary == "卡西米尔"
                and env.round_num >= 3
                and len(env.board) >= 3
                and (not is_primary)
                and (not is_harmony)
                and (not is_true_flex)
                and (not is_early_helper)
                and (not op.is_healer)
            )
            if not kaz_junk_block:
                if env.round_num <= 2:
                    fill_urg = 44.0 if len(env.board) < 2 else (26.0 if len(env.board) < 4 else 12.0)
                elif env.round_num <= 4:
                    fill_urg = 24.0 if len(env.board) < 5 else 10.0
                else:
                    fill_urg = 16.0 if len(env.board) < 7 else 6.0
                dps_est = (op.n_atk * op.n_skill_factor * (op.n_aspd / 100.0) / op.n_interval) * (1.0 + 0.55 * (op.max_targets - 1))
                score += fill_urg + min(22.0, dps_est / 130.0)

        # ── G. 附加盟约补强 ──
        if op.name not in owned_names and (is_primary or is_true_flex or is_early_helper or len(env.board) < env.deploy_cap):
            score += self._aux_covenant_value(env, op, board_cov, all_cov, primary)

        # ── H. 精选经济倒转干员（2.8.01：奥斯塔升级刷店、诗怀雅产币、褐果/波登可售出加金、铸铁2金保本）──
        if op.name == "奥斯塔":
            if inv_mult >= 2:
                score += 60.0
            elif len(env.board) >= env.deploy_cap and len(env.bench) < BENCH_CAPACITY - 2 and env.level >= 2:
                score += 36.0
        elif op.name == "伊桑":
            eth_sc = self._score_ethan_flip(env, op, primary, eff_price)
            if eth_sc > 0.0:
                score = max(score, eth_sc)
        elif op.name == "诗怀雅" and inv_mult >= 2 and len(env.board) >= env.deploy_cap:
            score += 58.0
        elif op.name in ACQUIRE_EQUIP_BY_OP and op.name not in ("乌有", "诗怀雅") and (is_primary or inv_mult >= 2 or prof["need_early_equip"]):
            if len(env.equip_bag) < EQUIP_BAG_CAPACITY:
                score += 26.0 if (inv_mult >= 2 or will_merge or prof["need_early_equip"]) else 14.0

        # ── I. 开局策略联动（对齐官方沙洲梦魇每级满 3 人 -3 金及在场 6 萨尔贡替换停减费规则！）──
        if linked_cov and linked_cov in op.core_covenants:
            if not (env.strategy_id == "band_siracusa" and primary != "叙拉古"):
                score += 14.0
            if env.strategy_id == "band_mlynar" and env._mlynar_gold_this_round < 3:
                score += 22.0
            elif env.strategy_id == "band_sargon":
                active_board = dict(env._active_covenants(board_cov))
                sargon_discount_avail = (
                    env.level < 6
                    and env._sargon_discount_level < env.level
                    and active_board.get("萨尔贡", 0) < 2
                    and env._sargon_buys < 3
                )
                if sargon_discount_avail:
                    score += 42.0 if env._sargon_buys == 2 else 28.0
            elif env.strategy_id == "band_victoria":
                score += 14.0

        # ── J. 单 T1 阵营含云迹外挂精锐上限 <=2 + 防满编买奶/散卡进板凳秒卖死循环（100% 豁免乌萨斯）──
        if allow_early_flex and not is_primary and not is_harmony:
            board_full = len(env.board) >= env.deploy_cap
            if op.name == "云迹" and flex_elites >= max_flex_elites and op.name not in board_names:
                score -= 85.0
            elif op.name in EARLY_FLEX_HELPERS and ("云迹" in owned_names and "云迹" not in elite_names) and flex_elites >= max(1, max_flex_elites - 1) and op.name not in owned_names:
                score -= 60.0

            if op.is_healer:
                has_any_h_owned = any(u.spec.is_healer for u in env._all_units())
                has_3h_owned = any(u.spec.is_healer and u.spec.max_targets >= 3 for u in env._all_units())
                if op.max_targets < 3 and has_any_h_owned and not will_merge:
                    score -= 90.0
                elif op.max_targets >= 3 and has_3h_owned and op.name not in owned_names and op.name != "Mon3tr":
                    score -= 65.0
                elif op.max_targets >= 3 and not has_strong_healer and copies >= 1 and not already_elite:
                    score += 22.0
            elif board_full and not will_merge and op.name not in TRUE_FLEX_GODS and op.name not in ("温蒂", "奥斯塔", "伊桑", "诗怀雅", "褐果", "铸铁"):
                min_b_pow = min((u.combat_power for u in env.board), default=0.0)
                if op.normal_power + 10.0 < min_b_pow and op.name not in owned_names:
                    score -= 55.0

        # ── K. 公开选阵劫持护盾 & 防重复低战力板凳废精锐 ──
        score += self._eval_off_faction_hijack_penalty(env, op, primary)
        if is_primary and already_elite and op.elite_power < 22.0 and primary_cnt >= 5:
            score -= 85.0 if will_merge else 55.0

        score -= eff_price * 2.0
        if eff_price == 0:
            score += 36.0

        # ── L. 卡西米尔专属精锐绝技 + 无劫持倒转 + L4+ 冲 6 核定向加权 ──
        if primary == "卡西米尔":
            if env.strategy_id == "band_amedic" and op.is_healer and op.name != "Mon3tr":
                return -120.0
            if is_harmony and op.name not in owned_names and primary_cnt < 6:
                score = max(score, 280.0)
            if is_primary and op.tier <= 2 and already_elite and elites_board < 5 and env.level <= 3:
                if will_merge:
                    score = max(score, 125.0)
                elif copies == 1 and len(env.bench) < BENCH_CAPACITY - 2:
                    score = max(score, 64.0)
            if op.name in KAZ_ECO_FLIPS:
                if self._can_safely_flip_bench(env, op):
                    if op.name == "奥斯塔" and eff_price <= 3:
                        score = max(score, 106.0)
                    elif op.name == "伊桑" and env.level >= 2 and env._most_common_covenant(exclude_name="伊桑") == "卡西米尔":
                        score = max(score, max(96.0, self._score_ethan_flip(env, op, primary, eff_price)))
                    elif op.name in ("波登可", "褐果") and env.round_num < TOTAL_ROUNDS and eff_price <= 2:
                        if eff_price <= 1 or env.money - eff_price == 0:
                            score = max(score, 88.0 if eff_price <= 1 else 42.0)
                    elif op.name == "铸铁" and eff_price <= 2:
                        score = max(score, 84.0)
                    elif op.name == "诗怀雅" and (inv_mult >= 2 or eff_price <= 1):
                        score = max(score, 92.0)
                else:
                    return -180.0
            if env.level >= 4 and primary_cnt == 5:
                if (not is_primary) and (not is_harmony) and op.name != "Mon3tr" and op.name not in KAZ_ECO_FLIPS:
                    if not (will_merge and elites_board < 5):
                        return -40.0
            if op.name in KAZ_CORE_GODS:
                if op.name not in owned_names:
                    score = max(score, 185.0 if op.name == "耀骑士临光" else 155.0)
                elif not already_elite:
                    score = max(score, 240.0 if will_merge else (148.0 if copies == 1 else 112.0))
            if op.name in ("瑕光", "历阵锐枪芬") and not already_elite:
                if will_merge:
                    score = max(score, 215.0)
                elif copies == 1:
                    score = max(score, 128.0)
            # 卡西米尔全员无【独行】，允许引入 1 名孤狼【独行】大核（艾丝黛尔3目标AOE/水灯心对空/赫拉格联动瑕光2突袭）白嫖 +60% 攻血与 +15 初技！
            if op.name in KAZ_SOLO_DUXING:
                owned_dx = {u.spec.name for u in env._all_units() if "独行" in u.effective_covenants()}
                if not owned_dx or op.name in owned_dx:
                    if op.name == "艾丝黛尔" and not already_elite and flex_elites < 2 and env.level <= 3:
                        if will_merge:
                            score = max(score, 165.0)
                        elif copies == 1:
                            score = max(score, 98.0)
                        elif op.name not in owned_names:
                            score = max(score, 78.0)
                    elif op.name == "水灯心" and not already_elite and flex_elites < 2 and env.level <= 4:
                        if will_merge:
                            score = max(score, 175.0)
                        elif copies == 1:
                            score = max(score, 102.0)
                        elif op.name not in owned_names:
                            score = max(score, 80.0)
                    elif op.name == "赫拉格" and "瑕光" in owned_names:
                        if op.name not in owned_names and flex_elites < 2:
                            score = max(score, 115.0)
                        elif not already_elite and will_merge:
                            score = max(score, 190.0)
            if is_primary and op.name not in owned_names and primary_cnt < 6:
                score += 55.0 if primary_cnt == 5 else 38.0
            if env.strategy_id != "band_amedic" and op.is_healer and op.max_targets >= 3:
                if op.name in owned_names and not already_elite:
                    if will_merge:
                        score = max(score, 152.0)
                    elif copies == 1:
                        score = max(score, 80.0)
                elif op.name == "Mon3tr" and op.name not in owned_names:
                    score = max(score, 134.0)

            # #101 卡西米尔核心 & Pith 高优合精锐冲 5 绝技 + L1 1金速刷 3 精锐节奏（严控外援精锐上限 <=3）
            if (is_primary or op.name == "Pith（优等生）") and not already_elite:
                if will_merge:
                    score = max(score, 245.0 if op.tier >= 3 else 225.0)
                elif copies == 1:
                    score = max(score, 145.0 if op.tier >= 3 else 128.0)

            flex_el_k = self._kaz_non_core_elites(env)
            if op.name in KAZ_L1_HYPERROLL and (not already_elite) and flex_el_k < 3:
                if env.level == 1:
                    if will_merge:
                        score = max(score, 182.0)
                    elif copies == 1:
                        score = max(score, 114.0 if op.name in KAZ_L1_TOP5 else 96.0)
                    elif op.name not in owned_names:
                        in_prog = sum(1 for u in env._all_units() if (not u.elite) and u.spec.name in KAZ_L1_HYPERROLL)
                        if in_prog < 4:
                            score = max(score, 74.0 if op.name in KAZ_L1_TOP5 else 56.0)
                elif env.level == 2 and copies >= 1 and elites_board < 4:
                    if will_merge:
                        score = max(score, 170.0)
                    elif copies == 1:
                        score = max(score, 88.0)

        return score

    def _aux_covenant_value(
        self,
        env: StrongholdRLEnv,
        op: OperatorSpec,
        board_cov: dict[str, int],
        all_cov: dict[str, int],
        primary: str,
    ) -> float:
        bonus = 0.0
        aux_weights: dict[str, float] = {
            "聚合": 26.0,
            "坚守": 26.0 if primary in ("莱塔尼亚", "谢拉格", "炎", "叙拉古", "萨尔贡") else 24.0,
            "协防干员": 28.0,
            "奇迹": 28.0,
            "灵巧": 24.0 if primary in ("卡西米尔", "炎", "萨尔贡") else 22.0,
            "远见": 18.0,
            "突袭": 20.0 if primary in ("卡西米尔", "乌萨斯") else 18.0,
            "迅捷": 20.0 if primary == "萨尔贡" else 18.0,
            "精准": 22.0 if primary in ("卡西米尔", "谢拉格", "叙拉古", "萨尔贡") else 18.0,
            "奥术": 20.0 if primary in ("莱塔尼亚", "伊比利亚", "维多利亚", "萨尔贡") else 16.0,
            "投资人": 14.0,
            "不屈": 18.0 if primary in ("叙拉古", "卡西米尔", "伊比利亚", "萨尔贡") else 12.0,
            "助力": 26.0 if primary == "伊比利亚" else 14.0,
        }
        for cov in op.additional_covenants:
            w = aux_weights.get(cov, 5.0)
            th = env.catalog.cov_threshold.get(cov, 2)
            c_now = all_cov.get(cov, 0) if cov in BENCH_ACTIVE_COVENANTS else board_cov.get(cov, 0)
            if cov == "独行":
                continue
            if c_now + 1 == th:
                bonus += w
            elif cov in ("精准", "坚守", "助力", "不屈", "聚合", "奥术") and c_now + 1 == 3:
                bonus += w * 1.15
            elif c_now > 0:
                bonus += w * 0.20
        return bonus

    def _score_equipment_card(
        self,
        env: StrongholdRLEnv,
        eq: EquipmentSpec,
        eff_price: int,
        primary: str,
        elites_board: int,
        primary_cnt: int,
    ) -> float:
        prof = self._profile(primary)
        name = eq.name
        has_healer = self._has_any_healer_on_board(env)
        is_multi_t1 = self._primary_has_multi_t1(env, primary)

        if name == "人事部记录":
            return -10.0
        if name == "虹彩活血饮料" or (eq.n_no_heal and (has_healer or env.round_num >= 4) and not prof["need_early_equip"]):
            return -25.0
        if name == "源石溶剂" and (primary == "卡西米尔" or not has_healer):
            return -25.0 if primary == "卡西米尔" else -20.0
        if name == "见钱眼开玩偶":
            return 14.0 if env.round_num < TOTAL_ROUNDS else -10.0
        if name == "拟态物质":
            best_pair = self._find_best_mimic_pair(env)
            if best_pair is None:
                return -5.0
            elite_names = {u.spec.name for u in env._all_units() if u.elite}
            is_key = (
                primary in best_pair.core_covenants
                or "调和" in best_pair.all_covenants
                or best_pair.name in TRUE_FLEX_GODS
            )
            if is_key and (best_pair.name not in elite_names or elites_board < 5):
                return (132.0 if best_pair.tier >= 3 else 76.0) + best_pair.tier * 8.0 - eff_price * 2.0
            return -5.0
        if name in INSTANT_CONSUMABLES:
            if primary == "卡西米尔" and name == "随身身份牌" and elites_board < 5 and env.round_num < 11:
                return 6.0
            return 42.0

        # 严格对齐官方规则：唯有搭配『变形同构体』时，搭档转职装备才真实增加主盟约人口（且对双 T1 乌萨斯前期严格门控）！
        eq_cov = TRANSFORM_EQUIP_COVENANT.get(name)
        if primary_cnt < 6:
            if name == "变形同构体":
                if self._has_primary_partner_emblem_waiting(env, primary):
                    return (134.0 if primary_cnt == 5 else 92.0) - eff_price * 2.0
                if (
                    primary == "萨尔贡"
                    and primary_cnt == 5
                    and env.round_num < TOTAL_ROUNDS
                    and any(u.spec.name == "异客" for u in env.board)
                    and any(len(u.equips) == 0 and "萨尔贡" not in u.spec.all_covenants for u in env.board)
                ):
                    return 90.0 - eff_price * 2.0
            elif eq_cov == primary and primary != "维多利亚" and env.round_num >= 4 and (not is_multi_t1 or primary_cnt == 5):
                if self._has_damaztic_anywhere_for_primary(env, primary):
                    if primary_cnt == 5:
                        return 134.0 - eff_price * 2.0
                    if primary_cnt in (2, 4):
                        return 92.0 - eff_price * 2.0
                    if primary_cnt == 3 and env.round_num >= 6:
                        return 72.0 - eff_price * 2.0

        has_worn_space = any(len(u.equips) < MAX_EQUIPS_PER_UNIT for u in env.board)
        can_merge = (name not in ("变形同构体", "拟态物质", "天马之盔", "天马之枪", "天马之耀")) and any(
            e.spec.name == name and not e.elite for e in env.equip_bag
        )
        if not has_worn_space and not can_merge:
            return -5.0

        roster_ready = (elites_board >= 5 and primary_cnt >= 6) or (env.round_num >= 13)

        # 维多利亚专属核心机制：R7+ 且有 3 精锐后给裸装维多利亚核心买便宜装/二合一激活独立增伤乘区！
        if prof["need_early_equip"] and env.round_num >= 7 and elites_board >= 3:
            vic_units = [u for u in env.board if "维多利亚" in u.effective_covenants()]
            vic_naked = sum(1 for u in vic_units if len(u.equips) == 0)
            vic_open_slots = sum(MAX_EQUIPS_PER_UNIT - len(u.equips) for u in vic_units)
            if vic_naked > 0 and (eff_price <= 2 or can_merge or name in S_TIER_EQUIPS):
                base = S_TIER_EQUIPS.get(name, 42.0 + eq.tier * 3.0)
                return base + (26.0 if can_merge else 0.0) - eff_price * 2.0
            if vic_open_slots > 0 and (elites_board >= 4 or env.round_num >= 11) and (eff_price <= 2 or can_merge or name in S_TIER_EQUIPS):
                base = S_TIER_EQUIPS.get(name, 36.0 + eq.tier * 3.0)
                return base + (26.0 if can_merge else 0.0) - eff_price * 2.0

        # #101 卡西米尔专属装备节奏：5 精锐/R11 前仅买神装保精锐冲刺，成型后全力扫高阶战斗装并二合精锐！
        if primary == "卡西米尔" and self._kaz_is_good_battle_equip(eq):
            can_merge_k = (name not in ("变形同构体", "拟态物质", "天马之盔", "天马之枪", "天马之耀")) and any(
                e.spec.name == name and not e.elite for e in env.equip_bag
            )
            is_god_k = name in KAZ_SPECIAL_EQUIPS
            if (not is_god_k) and elites_board < 5 and env.round_num < 11:
                return 6.0
            surge_k = (
                (primary_cnt >= 6 and (elites_board >= 5 or env.round_num >= 11))
                or (elites_board >= 5 and env.round_num >= 10)
                or (env.round_num >= 11)
            )
            if is_god_k and (primary_cnt >= 6 or elites_board >= 5 or env.round_num >= 10):
                return max(66.0, S_TIER_EQUIPS.get(name, 56.0) + 18.0 + (32.0 if can_merge_k else 0.0) - eff_price * 2.0)
            if surge_k:
                off_s = eq.offensive_score(False)
                def_s = eq.defensive_score(False)
                if name in S_TIER_EQUIPS or name == "卡西米尔竞技旗" or can_merge_k:
                    return max(58.0, S_TIER_EQUIPS.get(name, 54.0) + 16.0 + (30.0 if can_merge_k else 0.0) - eff_price * 2.0)
                if eq.tier >= 2 or off_s >= 0.35 or def_s >= 0.38:
                    return max(48.0, 44.0 + eq.tier * 4.5 + off_s * 16.0 + def_s * 10.0 - eff_price * 2.0)

        # R14-R15 决战波：只要还有空装备位，高阶攻防装直接转化为当波即战力！
        if env.round_num >= 14:
            base = S_TIER_EQUIPS.get(name, 28.0 + eq.tier * 4.5 + max(eq.offensive_score(), eq.defensive_score()) * 18.0)
            if primary == "萨尔贡" and name in ("可靠怀表", "迅捷作战粮"):
                base = max(base, 50.0)
            return base + (28.0 if can_merge else 0.0) - eff_price * 2.0

        if primary == "萨尔贡" and name == "可靠怀表" and roster_ready:
            return 50.0 + (28.0 if can_merge else 0.0) - eff_price * 2.0
        if primary == "卡西米尔" and name == "卡西米尔竞技旗" and (roster_ready or (primary_cnt >= 3 and env.round_num >= 8)):
            return 48.0 + (26.0 if can_merge else 0.0) - eff_price * 2.0
        if name in ("天马之盔", "天马之枪"):
            partner_peg = "天马之枪" if name == "天马之盔" else "天马之盔"
            has_peg_partner = any(e.spec.name == partner_peg for e in env.equip_bag) or any(
                e.spec.name == partner_peg for u_p in env._all_units() for e in u_p.equips
            )
            if has_peg_partner:
                return 88.0 - eff_price * 2.0

        if name in S_TIER_EQUIPS:
            if roster_ready:
                return S_TIER_EQUIPS[name] + (28.0 if can_merge else 0.0) - eff_price * 2.0
            if name in ("多功能补剂", "卫戍推荐信") and primary_cnt >= 3 and env.round_num >= (
                5 if primary in ("伊比利亚", "维多利亚", "谢拉格", "萨尔贡") else 7
            ):
                return (52.0 if primary in ("伊比利亚", "维多利亚") else 44.0) - eff_price * 2.0
            if name in ("佣兵名牌", "天马之耀", "天马之枪", "汲取者之心", "加速维式重锤", "阿戈尔重刃") and elites_board >= 5 and env.round_num >= 10:
                return 52.0 - eff_price * 2.0
            return 12.0

        if roster_ready:
            return 22.0 + eq.tier * 4.0 + max(eq.offensive_score(), eq.defensive_score()) * 10.0 + (26.0 if can_merge else 0.0) - eff_price * 2.5

        return 6.0

    # =========================================================================
    # 6b. 卖闲置整备位凑钱买关键卡
    # =========================================================================
    def _sell_to_afford_key_card(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
    ) -> int:
        if not env.bench:
            return -1

        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        has_any_healer = self._has_any_healer_on_board(env)
        damaztic_ready = self._damaztic_ready_carriers(env, primary)
        partner_waiting = self._has_primary_partner_emblem_waiting(env, primary)

        for card in env.shop:
            if card.bought or not card.name:
                continue
            eff_p = env._effective_card_price(card)
            if env.money >= eff_p:
                continue
            deficit = eff_p - env.money
            if deficit > 4:
                continue

            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                is_primary = primary in op.core_covenants
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                is_instant_merge = (env._count_non_elite(op.name) >= need_m) and (is_primary or op.name in TRUE_FLEX_GODS)
                is_missing_6core = is_primary and (op.name not in owned_names) and (primary_cnt < 6)
                is_god = (
                    (op.name in ("魔王", "Mon3tr", "云迹") and op.name not in owned_names)
                    or (
                        primary == "卡西米尔"
                        and (
                            (op.name == "Pith（优等生）" and op.name not in owned_names and primary_cnt < 6)
                            or (op.name in KAZ_CORE_GODS and op.name not in elite_names)
                        )
                    )
                )
                is_urgent_heal = (env.round_num >= 5 and not has_any_healer and op.is_healer and op.max_targets >= 3)

                if is_instant_merge or is_missing_6core or is_god or is_urgent_heal:
                    disposable_gold = sum(
                        u.sell_value()
                        for u in env.bench
                        if u.spec.name != op.name and self._is_disposable_unit(env, u, primary, strict=False)
                    )
                    if disposable_gold >= deficit:
                        sell_a = self._pick_weakest_sell(env, mask, primary, exclude_name=op.name, only_disposable=True)
                        if sell_a >= 0:
                            return sell_a

            elif card.kind == "equipment" and card.eq_spec is not None:
                is_valid_combo = primary_cnt < 6 and (
                    (TRANSFORM_EQUIP_COVENANT.get(card.name) == primary and len(damaztic_ready) > 0)
                    or (card.name == "变形同构体" and partner_waiting)
                )
                best_mimic = self._find_best_mimic_pair(env) if card.name == "拟态物质" else None
                is_valid_mimic = (
                    best_mimic is not None
                    and best_mimic.tier >= 4
                    and best_mimic.name not in elite_names
                    and (primary in best_mimic.core_covenants or "调和" in best_mimic.all_covenants or best_mimic.name in TRUE_FLEX_GODS)
                )
                is_final_s_eq = (
                    env.round_num == TOTAL_ROUNDS
                    and card.eq_spec.name in S_TIER_EQUIPS
                    and any(len(u.equips) < MAX_EQUIPS_PER_UNIT for u in env.board)
                )
                is_kaz_tutor = (
                    primary == "卡西米尔"
                    and card.eq_spec.name in ("寻呼模块", "简易通讯机")
                    and primary_cnt < 6
                    and env.level >= 3
                )
                if is_valid_combo or is_valid_mimic or is_final_s_eq or is_kaz_tutor:
                    exclude_nm = best_mimic.name if best_mimic is not None else None
                    disposable_gold = sum(
                        u.sell_value()
                        for u in env.bench
                        if u.spec.name != exclude_nm and self._is_disposable_unit(env, u, primary, strict=False)
                    )
                    if disposable_gold >= deficit:
                        sell_a = self._pick_weakest_sell(env, mask, primary, exclude_name=exclude_nm, only_disposable=True)
                        if sell_a >= 0:
                            return sell_a
        return -1

    # =========================================================================
    # 7. 双阶段精准升本曲线（沙洲梦魇减费跳本 + R10 双对子护 5 精 + 残血护本）
    # =========================================================================
    def _should_upgrade_now(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
        scored_buys: list[tuple[float, int, int]],
    ) -> bool:
        if not mask[ACT_UPGRADE]:
            return False
        if env.upgrade_cost == 0:
            return True
        if env.money - env.upgrade_cost < reserve:
            return False

        # R15 决战波绝不花 >=4 金空升本（钱全拿去买终局合并与装备！）
        if env.round_num == TOTAL_ROUNDS and env.upgrade_cost >= 4:
            return False

        if scored_buys and scored_buys[0][0] >= 78.0:
            return False

        lv = env.level
        r = env.round_num
        cost = env.upgrade_cost
        el_b = sum(1 for u in env.board if u.elite)
        all_u = env._all_units()
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        tempo = self._profile(primary)["upgrade_tempo"]
        is_mid_fast = tempo == "mid_fast"
        is_kazimierz = tempo == "kazimierz"

        if is_kazimierz:
            # #101 L1 1金速刷 3 精锐 -> R6-R8 快跃 L3->L4 找玛恩纳/远牙/Pith 冲 6 卡西米尔 -> R11+ 满配穿装上 L5/L6！
            if lv == 1:
                return len(env.board) >= 3 and ((el_b >= 3 and cost <= 3) or r >= 5)
            if lv == 2:
                if len(env.board) < 5:
                    return False
                if el_b >= 3 and r >= 6 and cost <= 6:
                    return True
                return (el_b >= 4 and cost <= 6) or (el_b >= 2 and r >= 7 and cost <= 5) or (r >= 8)
            if lv == 3:
                if len(env.board) < 7:
                    return False
                if el_b >= 3 and env.hp >= 18 and r >= 8 and cost <= 7:
                    return True
                if (primary_cnt >= 5 or el_b >= 4) and r >= 8 and cost <= 6:
                    return True
                return (el_b >= 5 and cost <= 7) or (el_b >= 4 and r >= 9 and cost <= 6) or (r >= 10)
            if lv == 4:
                if len(env.board) < 8:
                    return False
                if env.hp <= 7 and cost >= 6 and el_b < 5:
                    return False
                return (
                    (el_b >= 5 and cost <= 7)
                    or (primary_cnt == 5 and el_b >= 4 and r >= 11 and cost <= 7)
                    or (r >= 12 and cost <= 6)
                    or (r >= 13)
                )
            if lv == 5:
                if len(env.board) < 8:
                    return False
                return (cost <= 4 and r >= 12) or (primary_cnt < 6 and r >= 12 and cost <= 8) or (el_b >= 5 and r >= 13 and cost <= 7)
            return False

        if is_mid_fast:
            if lv == 1:
                if len(env.board) < 3:
                    return False
                return (el_b >= 1 and cost <= 3) or (r >= 3 and cost <= 3) or (r >= 4)
            if lv == 2:
                if len(env.board) < 5:
                    return False
                return (el_b >= 2 and cost <= 5) or (r >= 5 and cost <= 4) or (r >= 6)
            if lv == 3:
                if len(env.board) < 7:
                    return False
                return (el_b >= 4 and cost <= 6) or (el_b >= 3 and r >= 8 and cost <= 5) or (r >= 9)
            if lv == 4:
                if len(env.board) < 8:
                    return False
                return (el_b >= 4 and cost <= 7) or (r >= 10 and cost <= 6) or (r >= 11)
            if lv == 5:
                if len(env.board) < 8:
                    return False
                if primary_cnt < 6 and r >= 11 and cost <= 8:
                    return True
                return (el_b >= 4 and r >= 12 and cost <= 7) or (r >= 13 and cost <= 8)
            return False

        if lv == 1:
            if len(env.board) < 3:
                return False
            if env.strategy_id == "band_sargon" and cost <= 2 and r >= 2:
                return True
            return (el_b >= 2 and cost <= 3) or (el_b >= 1 and r >= 4 and cost <= 2) or (r >= 5)

        if lv == 2:
            if len(env.board) < 5:
                return False
            if env.strategy_id == "band_sargon" and cost <= 2 and r >= 4:
                return True
            return (el_b >= 3 and cost <= 5) or (el_b >= 2 and r >= 6 and cost <= 4) or (r >= 7)

        if lv == 3:
            if len(env.board) < 7:
                return False
            if r == 10 and el_b < 5 and cost >= 5:
                low_pairs = sum(
                    1
                    for name in {u.spec.name for u in all_u if not u.elite and u.spec.tier <= 3 and primary in u.spec.core_covenants}
                    if env._count_non_elite(name) >= 2
                )
                if low_pairs >= 2:
                    return False
            return (el_b >= 5 and cost <= 6) or (el_b >= 4 and r >= 9 and cost <= 5) or (r >= 10)

        if lv == 4:
            if len(env.board) < 8:
                return False
            if env.hp <= 7 and cost >= 6 and el_b < 5:
                return False
            return (el_b >= 5 and cost <= 7) or (r >= 11 and cost <= 6) or (r >= 12)

        if lv == 5:
            if len(env.board) < 8:
                return False
            if cost <= 4 and r >= 12:
                return True
            if env.hp <= 8 and cost >= 7:
                return False
            if primary_cnt < 6 and r >= 12 and cost <= 8:
                return True
            if el_b <= 3 and cost >= 7:
                return False
            return (el_b >= 5 and r >= 12 and cost <= 7) or (r >= 13 and cost <= 8)

        return False

    # =========================================================================
    # 8. 差钱关键牌护锁 & 积极 D 牌刷新
    # =========================================================================
    def _has_unaffordable_critical_lock(self, env: StrongholdRLEnv, primary: str) -> bool:
        if env.round_num >= TOTAL_ROUNDS:
            return False

        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        elite_names = {u.spec.name for u in all_u if u.elite}
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        elites_board = sum(1 for u in env.board if u.elite)
        allow_early_flex = not self._primary_has_multi_t1(env, primary)
        damaztic_ready = self._damaztic_ready_carriers(env, primary)
        partner_waiting = self._has_primary_partner_emblem_waiting(env, primary)

        for card in env.shop:
            if card.bought or not card.name:
                continue
            eff_p = env._effective_card_price(card)
            if env.money >= eff_p:
                continue

            if card.kind == "equipment":
                if card.name == "人事部文档" and env.deploy_cap < 9:
                    return True
                if primary_cnt == 5 and (
                    (TRANSFORM_EQUIP_COVENANT.get(card.name) == primary and len(damaztic_ready) > 0)
                    or (card.name == "变形同构体" and partner_waiting)
                ):
                    return True
                if card.name == "拟态物质":
                    bp = self._find_best_mimic_pair(env)
                    if bp is not None and bp.tier >= 4 and bp.name not in elite_names and (
                        primary in bp.core_covenants or "调和" in bp.all_covenants or bp.name in TRUE_FLEX_GODS
                    ):
                        return True
                if primary == "卡西米尔" and card.name in ("寻呼模块", "简易通讯机") and primary_cnt < 6 and env.level >= 3:
                    return True
                continue

            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                is_primary = primary in op.core_covenants
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                will_merge = env._count_non_elite(op.name) >= need_m
                already_elite = op.name in elite_names

                if will_merge and (
                    (is_primary and (not already_elite or elites_board < 5))
                    or ("调和" in op.all_covenants and not already_elite)
                    or (op.name in TRUE_FLEX_GODS and not already_elite)
                    or (allow_early_flex and op.name in EARLY_FLEX_HELPERS and not already_elite and elites_board < 5)
                ):
                    return True
                if op.name == "魔王" and op.name not in owned_names:
                    return True
                if primary == "卡西米尔":
                    if op.name == "Pith（优等生）" and op.name not in owned_names and primary_cnt < 6:
                        return True
                    if op.name in KAZ_CORE_GODS and not already_elite and (op.name not in owned_names or env._count_non_elite(op.name) >= 1):
                        return True
                if is_primary and op.name not in owned_names and primary_cnt == 5:
                    return True
        return False

    def _should_refresh_now(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
        scored_buys: list[tuple[float, int, int]],
    ) -> bool:
        if not mask[ACT_REFRESH] or env.frozen:
            return False

        avail = env.money - reserve
        if primary == "卡西米尔" and env.free_refreshes <= 0:
            max_t = self._kaz_tail_eq_max_gold(env)
            if max_t > 0 and 1 <= avail <= max_t and any(len(u.equips) < MAX_EQUIPS_PER_UNIT for u in env.board):
                for s in range(SHOP_SLOTS):
                    a = ACT_BUY_START + s
                    if mask[a] and env.shop[s].kind == "equipment" and env.shop[s].eq_spec is not None:
                        if self._kaz_is_good_battle_equip(env.shop[s].eq_spec) and env._effective_card_price(env.shop[s]) <= avail:
                            return False
        if env.free_refreshes <= 0 and avail <= 2 and self._has_unaffordable_critical_lock(env, primary):
            return False

        if env.free_refreshes > 0:
            if avail == 0 and self._has_unaffordable_critical_lock(env, primary):
                return False
            return True
        if env.strategy_id == "band_siracusa" and not env._siracusa_refunded_this_round and env.money >= env.refresh_cost:
            return True
        if avail < env.refresh_cost:
            return False

        if env.round_num == 1:
            return (not scored_buys) and avail >= env.refresh_cost + 2

        if avail >= env.refresh_cost + 2 and env.paid_refreshes_this_round < 12:
            return True

        if avail >= env.refresh_cost + 1 and env.round_num >= 2 and env.paid_refreshes_this_round < 10:
            if env.round_num < TOTAL_ROUNDS:
                for s in range(SHOP_SLOTS):
                    if mask[ACT_BUY_START + s] and env.shop[s].kind == "equipment" and env.shop[s].name == "见钱眼开玩偶":
                        if env.money - env._effective_card_price(env.shop[s]) >= reserve:
                            return False
                if mask[ACT_UPGRADE] and env.upgrade_cost <= 2 and env.money - env.upgrade_cost >= reserve and len(env.board) >= 4:
                    if env.level >= 2 or env.round_num >= 3:
                        return False
            if not scored_buys or scored_buys[0][0] < 32.0:
                return True
        return False

    def _find_free_roll_operator_buy(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
    ) -> int:
        if len(env.board) < env.deploy_cap or len(env.bench) >= BENCH_CAPACITY - 1:
            return -1
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if not mask[act]:
                continue
            card = env.shop[s]
            if card.kind == "operator" and card.name == "奥斯塔" and card.op_spec is not None:
                if primary == "卡西米尔":
                    if not self._can_safely_flip_bench(env, card.op_spec):
                        continue
                elif self._eval_off_faction_hijack_penalty(env, card.op_spec, primary) <= -70.0:
                    continue
                eff_p = env._effective_card_price(card)
                if env.money - eff_p >= max(0, reserve - 1):
                    return act
        return -1

    # =========================================================================
    # 9. 回合末榨干尾款 & 坎诺特 4 金补息
    # =========================================================================
    def _spend_remaining_gold(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        reserve: int,
        scored_buys: list[tuple[float, int, int]],
    ) -> int:
        if primary == "卡西米尔":
            max_t = self._kaz_tail_eq_max_gold(env)
            avail_k = env.money - reserve
            if max_t > 0 and 1 <= avail_k <= max_t and any(len(u.equips) < MAX_EQUIPS_PER_UNIT for u in env.board):
                best_a = -1
                best_v = -1e9
                for s in range(SHOP_SLOTS):
                    a = ACT_BUY_START + s
                    if mask[a] and env.shop[s].kind == "equipment" and env.shop[s].eq_spec is not None:
                        eq_k = env.shop[s].eq_spec
                        if self._kaz_is_good_battle_equip(eq_k) and env._effective_card_price(env.shop[s]) <= avail_k:
                            can_m = any((not e.elite) and e.spec.name == eq_k.name for e in env.equip_bag)
                            v = eq_k.tier * 10.0 + eq_k.offensive_score(False) * 35.0 + (40.0 if can_m else 0.0) + (25.0 if eq_k.name in KAZ_GOD_EQUIPS else 0.0)
                            if v > best_v:
                                best_v = v
                                best_a = a
                if best_a >= 0:
                    return best_a
        if primary == "卡西米尔" and env.level >= 4 and env.round_num >= 10:
            all_u_k = env._all_units()
            if env._covenant_counts(all_u_k).get("卡西米尔", 0) in (4, 5) and env.money == 1 and env.free_refreshes == 0:
                if not self._has_unaffordable_critical_lock(env, primary):
                    for i, u in enumerate(env.bench):
                        s_act = ACT_SELL_START + i
                        if not mask[s_act]:
                            continue
                        if "卡西米尔" not in u.effective_covenants() and "调和" not in u.spec.all_covenants and u.spec.name != "Mon3tr":
                            if not u.elite and env._count_non_elite(u.spec.name) == 1 and not u.spec.is_healer:
                                return s_act
        surplus = env.money - reserve
        if surplus <= 0:
            return -1

        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            if mask[act] and env.shop[s].kind == "equipment" and env.shop[s].name == "见钱眼开玩偶":
                if env.money - env._effective_card_price(env.shop[s]) >= reserve and env.round_num < TOTAL_ROUNDS:
                    return act

        # 尾款优先买伊桑→下步秒卖抽 1 张 guaranteed 主阵营体系卡（优于盲刷商店！）
        for s in range(SHOP_SLOTS):
            act = ACT_BUY_START + s
            c_eth = env.shop[s]
            if mask[act] and c_eth.kind == "operator" and c_eth.op_spec is not None and c_eth.op_spec.name == "伊桑":
                eff_p_e = env._effective_card_price(c_eth)
                if env.money - eff_p_e >= reserve and self._score_ethan_flip(env, c_eth.op_spec, primary, eff_p_e) > 0.0:
                    return act

        if mask[ACT_UPGRADE] and env.money - env.upgrade_cost >= reserve and len(env.board) >= 4 and env.round_num < TOTAL_ROUNDS:
            if (env.level == 1 and env.round_num >= 3 and env.upgrade_cost <= 3) or (env.level >= 2 and env.upgrade_cost <= 3) or env.round_num >= 10:
                return ACT_UPGRADE

        if (not env.frozen) and mask[ACT_REFRESH] and surplus >= env.refresh_cost and env.paid_refreshes_this_round < 12:
            if not self._has_shop_worth_freezing(env, primary):
                return ACT_REFRESH

        allow_early_flex = not self._primary_has_multi_t1(env, primary)
        filtered_buys: list[tuple[float, int, int]] = []
        for sc, eff_p, act in scored_buys:
            card = env.shop[act - ACT_BUY_START]
            if card.kind == "operator" and card.op_spec is not None:
                if self._eval_off_faction_hijack_penalty(env, card.op_spec, primary) <= -70.0:
                    continue
            filtered_buys.append((sc, eff_p, act))

        for sc, eff_p, act in filtered_buys:
            if sc >= 14.0 and env.money - eff_p >= reserve:
                card = env.shop[act - ACT_BUY_START]
                if card.kind == "equipment":
                    return act
                if card.op_spec is not None and (
                    primary in card.op_spec.core_covenants
                    or card.op_spec.name in TRUE_FLEX_GODS
                    or (allow_early_flex and card.op_spec.name in EARLY_FLEX_HELPERS)
                    or len(env.board) < env.deploy_cap
                ):
                    if len(env.bench) < BENCH_CAPACITY - 1 or env._count_non_elite(card.name) >= 2:
                        return act

        for sc, eff_p, act in filtered_buys:
            if sc > 0.0 and env.money - eff_p >= reserve and env.shop[act - ACT_BUY_START].kind == "equipment":
                return act

        return -1

    def _sell_disposable_for_cannot_interest(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
    ) -> int:
        for i, u in enumerate(env.bench):
            act = ACT_SELL_START + i
            if not mask[act]:
                continue
            if (not u.elite) and env._count_non_elite(u.spec.name) == 1 and self._is_disposable_unit(env, u, primary, strict=True):
                if primary not in u.effective_covenants():
                    return act
        return -1

    # =========================================================================
    # 10. 冻结关键卡
    # =========================================================================
    def _has_shop_worth_freezing(self, env: StrongholdRLEnv, primary: str) -> bool:
        """独立判断当前商店是否存在值得锁定留到下回合的关键卡（不依赖 env.frozen/mask，彻底杜绝冻结后下一步反手刷店洗毁商店！）。"""
        if env.round_num >= TOTAL_ROUNDS:
            return False

        if self._has_unaffordable_critical_lock(env, primary):
            return True

        all_u = env._all_units()
        owned_names = {u.spec.name for u in all_u}
        all_cov = env._covenant_counts(all_u)
        primary_cnt = all_cov.get(primary, 0)
        allow_early_flex = not self._primary_has_multi_t1(env, primary)
        damaztic_ready = self._damaztic_ready_carriers(env, primary)
        partner_waiting = self._has_primary_partner_emblem_waiting(env, primary)

        for card in env.shop:
            if card.bought or not card.name:
                continue
            if card.kind == "equipment":
                if card.name == "人事部文档" and env.deploy_cap < 9:
                    return True
                if primary_cnt < 6 and (
                    (TRANSFORM_EQUIP_COVENANT.get(card.name) == primary and len(damaztic_ready) > 0)
                    or (card.name == "变形同构体" and partner_waiting)
                ):
                    return True
                if primary == "卡西米尔" and card.name in ("寻呼模块", "简易通讯机") and primary_cnt < 6 and env.level >= 3:
                    return True
                continue
            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                is_primary = primary in op.core_covenants
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                if env._count_non_elite(op.name) >= need_m and (
                    is_primary or op.name in TRUE_FLEX_GODS or (allow_early_flex and op.name in EARLY_FLEX_HELPERS)
                ):
                    return True
                if op.name in ("魔王", "Mon3tr", "云迹") and op.name not in owned_names:
                    return True
                if primary == "卡西米尔" and op.name == "Pith（优等生）" and op.name not in owned_names and primary_cnt < 6:
                    return True
                if is_primary and op.name not in owned_names and primary_cnt < 6:
                    return True
        return False

    def _should_freeze_shop(self, env: StrongholdRLEnv, mask: np.ndarray, primary: str) -> bool:
        if not mask[ACT_FREEZE] or env.frozen or env.round_num >= TOTAL_ROUNDS:
            return False
        return self._has_shop_worth_freezing(env, primary)

    # =========================================================================
    # 11. 公开地图阵型择优 & V7 四步协同前瞻逐格摆位器
    # =========================================================================
    def _build_v7_joint_plan(self, env: StrongholdRLEnv) -> dict[int, tuple[int, int]]:
        """
        V7 逐格协同前瞻摆位器（100% 仅读取 env.map_data 与 env.current_preview 公开状态）：
          Step A: 主坦锁双路咽喉 + 副近战盾后集火兜底 + 稀缺安全格让渡保护；
          Step B: 为首名纯治疗群奶虚拟预留中心安全格（防前序远程抢占黄金奶位）；
          Step C: 远程输出 & 咒愈师（缇缇）集火咽喉杀伤区，兼顾佩佩身后叠层位与凛御银灰身前增幅位；
          Step D: 医疗终局落位（最大化覆盖前排阻挡与远程队友，莎草优先贴近技能型队友充能回技力）。
        """
        map_data = env.map_data
        pv = env.current_preview
        pending = list(env._pending_place_units)
        if not pending:
            return {}

        upper_cells, lower_cells = _extract_lane_cells(map_data)
        upper_set = set(upper_cells)
        lower_set = set(lower_cells)
        has_two_lanes = bool(upper_set and lower_set and upper_set != lower_set)
        has_healer = any(u.is_healer for u in pending)

        n_non_melee = sum(1 for u in pending if not u.is_melee)
        n_safe_tiles = len(map_data.high_tiles) + len(map_data.ground_safe_tiles)
        conserve_safe_for_ranged = n_safe_tiles <= n_non_melee + 1
        need_route_backline = n_non_melee > n_safe_tiles

        # 咒愈师（如缇缇）靠攻击敌人按比例治疗友军，归入输出集火序列以覆盖咽喉敌群；纯治疗归入医疗序列
        healer_indices = [i for i, u in enumerate(pending) if u.is_healer and not getattr(u, "incantation_medic", False)]
        blocker_indices = [i for i, u in enumerate(pending) if u.is_melee and not u.is_healer]
        dps_indices = [
            i for i, u in enumerate(pending)
            if (not u.is_melee) and (not u.is_healer or getattr(u, "incantation_medic", False))
        ]

        plan: dict[int, tuple[int, int]] = {}
        placed_sim: list[PlacedUnit] = []
        occupied: set[tuple[int, int]] = set()
        blocker_cells: set[tuple[int, int]] = set()
        main_choke_dist: float | None = None

        if need_route_backline:
            ideal_dist = 3.0
        elif pv.ranged_ratio >= 0.35 and not pv.is_boss:
            ideal_dist = 2.6
        elif pv.is_boss or env.round_num >= 12:
            ideal_dist = 1.8
        else:
            ideal_dist = 2.0

        # Step A: 近战前排落位（含阿戈尔吞噬链协同：保护核心治疗与浊蒂/克莱门莎不被队友吞噬，同时让乌尔比安/克莱门莎吞噬可复活肉饵叠攻与层数！）
        aegir_active_pl = any(getattr(u_a, "is_aegir", False) for u_a in pending)
        aegir_vip_no_eat = frozenset({"浊心斯卡蒂", "克莱门莎", "魔王", "Mon3tr", "夜莺", "莎草", "安哲拉"})
        aegir_fodder_ok = frozenset({"幽灵鲨", "归溟幽灵鲨", "深巡", "斯卡蒂", "水月", "摆渡人", "霜叶"})
        aegir_eater_carries = frozenset({"乌尔比安", "克莱门莎", "斯卡蒂", "幽灵鲨"})

        def _aegir_devour_score(u_cand: Any, col_c: int, row_c: int, facing_c: str) -> float:
            if not aegir_active_pl:
                return 0.0
            delta_s = 0.0
            # 统计已形成的吞噬对数，超过 3 次（6阿戈尔仅复活前3人）后禁止额外互相吞噬以免开局减员！
            existing_devours = sum(
                1
                for p_e in placed_sim
                if getattr(p_e.unit, "is_aegir", False)
                and any((p_v.col, p_v.row) == front_cell_of(p_e.col, p_e.row, p_e.facing) for p_v in placed_sim if p_v is not p_e)
            )
            # 1) 检查自己是否会落入已摆阿戈尔干员的身前一格（被吞噬格）
            eater_behind = next(
                (p_e for p_e in placed_sim if getattr(p_e.unit, "is_aegir", False) and front_cell_of(p_e.col, p_e.row, p_e.facing) == (col_c, row_c)),
                None,
            )
            if eater_behind is not None:
                if u_cand.is_healer or u_cand.name in aegir_vip_no_eat or (not u_cand.is_melee):
                    delta_s -= 140.0  # 严禁让奶妈/浊心斯卡蒂/高台主C站在阿戈尔身前被开局5000物伤秒吃！
                elif existing_devours >= 4:
                    delta_s -= 45.0   # 超过 4 次吞噬后适度收敛防止减员过多
                elif eater_behind.unit.name in aegir_eater_carries and u_cand.name in aegir_fodder_ok:
                    delta_s += 28.0   # 鼓励把归溟/幽灵鲨/深巡喂给乌尔比安/克莱门莎吃攻+吃阻挡+触发6阿戈尔复活！
                else:
                    delta_s -= 16.0
            # 2) 若自身是阿戈尔干员，检查自己身前一格是否已有干员
            if getattr(u_cand, "is_aegir", False):
                fc_self = front_cell_of(col_c, row_c, facing_c)
                vic_ahead = next((p_v for p_v in placed_sim if (p_v.col, p_v.row) == fc_self), None)
                if vic_ahead is not None:
                    if vic_ahead.unit.is_healer or vic_ahead.unit.name in aegir_vip_no_eat or (not vic_ahead.unit.is_melee):
                        delta_s -= 140.0
                    elif existing_devours >= 4:
                        delta_s -= 45.0
                    elif u_cand.name in aegir_eater_carries and vic_ahead.unit.name in aegir_fodder_ok:
                        delta_s += 30.0
                    elif vic_ahead.unit.name == "乌尔比安":
                        delta_s -= 90.0
                    else:
                        delta_s -= 16.0
            return delta_s

        upper_blocked = False
        lower_blocked = False
        for rank_b, u_idx in enumerate(blocker_indices):
            u = pending[u_idx]
            best_cell: tuple[int, int] | None = None
            best_pu: PlacedUnit | None = None
            best_sc = -1e9

            want_on_route = conserve_safe_for_ranged or u.is_defender or u.block >= 2 or rank_b < 4
            for (col, row), tile in map_data.tiles.items():
                if (col, row) in occupied or not can_place_unit_on_tile(u, tile):
                    continue
                pu = TacticalPlacer.place_unit_at_cell(
                    map_data, u, col, row, placed_sim, has_flying=pv.has_flying
                )
                if pu is None:
                    continue

                sc = _aegir_devour_score(u, col, row, pu.facing)
                if want_on_route:
                    if tile.on_route:
                        sc += 52.0 + tile.route_hits * 15.0
                        if upper_blocked and lower_blocked and main_choke_dist is not None:
                            if tile.dist_to_blue <= main_choke_dist + 0.5:
                                sc += 10.0 - abs(tile.dist_to_blue - max(0.5, main_choke_dist - 1.0)) * 2.8
                            else:
                                sc -= (tile.dist_to_blue - main_choke_dist) * 6.5
                        else:
                            sc -= abs(tile.dist_to_blue - ideal_dist) * 3.2
                        if col >= 5 and tile.dist_to_blue >= 5.5:
                            sc -= 14.0
                        if has_two_lanes:
                            if (not upper_blocked) and (col, row) in upper_set:
                                sc += 16.0
                            if (not lower_blocked) and (col, row) in lower_set:
                                sc += 16.0
                    elif tile.is_sealed_ground:
                        sc -= 65.0 if conserve_safe_for_ranged else (40.0 if (u.is_defender or u.block >= 3) else 15.0)
                else:
                    if tile.is_sealed_ground and not conserve_safe_for_ranged:
                        sc += 24.0
                    elif tile.on_route:
                        sc += 18.0 - abs(tile.dist_to_blue - ideal_dist) * 2.2

                sp = tile.special_terrain
                if sp == "mire":
                    sc -= 10.0
                elif sp == "speedup":
                    sc += 7.0
                elif sp == "infection" and (not has_healer) and u.regen_flat < 50.0:
                    sc -= 16.0

                route_cov = len(pu.attack_cells & map_data.route_cell_set)
                choke_cov = len(pu.attack_cells & blocker_cells)
                sc += route_cov * 4.5 + choke_cov * 11.0
                if pv.has_flying and u.anti_air:
                    sc += len(pu.attack_cells & map_data.fly_cell_set) * 8.5

                if sc > best_sc:
                    best_sc = sc
                    best_cell = (col, row)
                    best_pu = pu

            if best_cell is not None and best_pu is not None:
                plan[u_idx] = best_cell
                occupied.add(best_cell)
                placed_sim.append(best_pu)
                if map_data.tiles[best_cell].on_route:
                    blocker_cells.add(best_cell)
                    if main_choke_dist is None:
                        main_choke_dist = map_data.tiles[best_cell].dist_to_blue
                    if best_cell in upper_set:
                        upper_blocked = True
                    if best_cell in lower_set:
                        lower_blocked = True

        unblocked_segments: list[tuple[int, int]] = []
        for cell in upper_cells:
            if cell in blocker_cells:
                break
            unblocked_segments.append(cell)
        for cell in lower_cells:
            if cell in blocker_cells:
                break
            unblocked_segments.append(cell)
        min_blk_dist = min((map_data.tiles[c].dist_to_blue for c in blocker_cells), default=0.0)
        max_blk_col = max((c for c, _ in blocker_cells), default=3)

        sa_front_cells: set[tuple[int, int]] = set()
        pepe_behind_cells: set[tuple[int, int]] = set()
        for p in placed_sim:
            if p.unit.name == "凛御银灰":
                sa_front_cells.add(front_cell_of(p.col, p.row, p.facing))
            if getattr(p.unit, "witness_stun_8adj", False):
                pepe_behind_cells.add(behind_cell_of(p.col, p.row, p.facing))

        # Step B: 为首名纯治疗群奶虚拟预留最佳中心位
        reserved_healer_cell: tuple[int, int] | None = None
        reserved_healer_cov: frozenset[tuple[int, int]] = frozenset()
        if healer_indices and blocker_cells:
            h0 = pending[healer_indices[0]]
            best_h_sc = -1e9
            for (col, row), tile in map_data.tiles.items():
                if (col, row) in occupied or not can_place_unit_on_tile(h0, tile):
                    continue
                pu_h = TacticalPlacer.place_unit_at_cell(
                    map_data, h0, col, row, placed_sim, has_flying=pv.has_flying
                )
                if pu_h is None:
                    continue
                hit_blk = len(pu_h.attack_cells & blocker_cells)
                if hit_blk == 0:
                    continue
                sc_h = hit_blk * 32.0 + _aegir_devour_score(h0, col, row, pu_h.facing)
                if tile.is_high:
                    sc_h += 38.0
                elif tile.is_sealed_ground:
                    sc_h += 28.0
                elif tile.on_route:
                    sc_h += -8.0 if tile.dist_to_blue < min_blk_dist else -45.0
                if tile.special_terrain == "hide":
                    sc_h += 14.0
                elif tile.special_terrain == "speedup":
                    sc_h += 12.0
                elif tile.special_terrain == "mire":
                    sc_h -= 18.0
                if getattr(h0, "front_ally_sp_on_skill", 0.0) > 0.0:
                    if front_cell_of(col, row, pu_h.facing) in occupied:
                        sc_h += 10.0
                if pv.ranged_ratio >= 0.15 and tile.special_terrain != "hide" and unblocked_segments:
                    md = min(math.hypot(col - uc, row - ur) for uc, ur in unblocked_segments)
                    if md <= 2.6:
                        sc_h -= (2.8 - md) * 10.0 * pv.ranged_ratio
                if sc_h > best_h_sc:
                    best_h_sc = sc_h
                    reserved_healer_cell = (col, row)
                    reserved_healer_cov = pu_h.attack_cells

        # Step C: 部署远程输出与咒愈师（集火咽喉杀伤区 + 安全格优先 + 佩佩身后/凛御银灰身前协同）
        covered_route: set[tuple[int, int]] = set()
        covered_fly: set[tuple[int, int]] = set()
        for p in placed_sim:
            covered_route.update(p.attack_cells & map_data.route_cell_set)
            if p.unit.anti_air:
                covered_fly.update(p.attack_cells & map_data.fly_cell_set)

        for u_idx in dps_indices:
            u = pending[u_idx]
            best_cell = None
            best_pu = None
            best_sc = -1e9

            for (col, row), tile in map_data.tiles.items():
                if (col, row) in occupied or not can_place_unit_on_tile(u, tile):
                    continue
                pu = TacticalPlacer.place_unit_at_cell(
                    map_data, u, col, row, placed_sim, has_flying=pv.has_flying
                )
                if pu is None:
                    continue

                sc = _aegir_devour_score(u, col, row, pu.facing)
                if reserved_healer_cell is not None and (col, row) == reserved_healer_cell:
                    sc -= 36.0

                is_safe_t = tile.is_high or tile.is_sealed_ground or (not tile.on_route)
                if tile.is_high:
                    sc += 40.0
                elif tile.is_sealed_ground:
                    sc += 30.0
                elif tile.on_route:
                    if blocker_cells and tile.dist_to_blue < min_blk_dist:
                        sc += 2.0 - tile.dist_to_blue * 2.5
                    else:
                        sc -= 42.0

                if col <= max_blk_col:
                    sc += 6.0
                elif col > max_blk_col + 1:
                    sc -= 9.0 * float(col - max_blk_col - 1)

                if is_safe_t:
                    if (col, row) in pepe_behind_cells:
                        sc += 14.0
                    if (col, row) in sa_front_cells and (getattr(u, "witness_freeze", False) or getattr(u, "witness_stun_8adj", False)):
                        sc += 16.0

                sp = tile.special_terrain
                in_heal = (col, row) in reserved_healer_cov
                if sp == "hide":
                    sc += 18.0
                elif sp == "speedup":
                    sc += 15.0
                elif sp == "mire":
                    sc -= 18.0
                elif sp == "infection":
                    sc += 9.0 if (in_heal or u.regen_flat >= 50.0) else -22.0

                if pv.ranged_ratio >= 0.15 and sp != "hide" and unblocked_segments:
                    md = min(math.hypot(col - uc, row - ur) for uc, ur in unblocked_segments)
                    if md <= 2.6:
                        sc -= (2.8 - md) * 9.5 * pv.ranged_ratio

                blk_hits = len(pu.attack_cells & blocker_cells)
                route_hits = pu.attack_cells & map_data.route_cell_set
                new_hits = len(route_hits - covered_route)
                choke_w = 20.0 if (pv.is_boss or env.round_num >= 11) else 13.5
                sc += blk_hits * choke_w + len(route_hits) * 5.0 + new_hits * 1.8

                if pv.has_flying and u.anti_air:
                    fly_hits = pu.attack_cells & map_data.fly_cell_set
                    fly_new = len(fly_hits - covered_fly)
                    sc += len(fly_hits) * 7.5 + fly_new * 4.5

                if sc > best_sc:
                    best_sc = sc
                    best_cell = (col, row)
                    best_pu = pu

            if best_cell is not None and best_pu is not None:
                plan[u_idx] = best_cell
                occupied.add(best_cell)
                placed_sim.append(best_pu)
                covered_route.update(best_pu.attack_cells & map_data.route_cell_set)
                if u.anti_air:
                    covered_fly.update(best_pu.attack_cells & map_data.fly_cell_set)

        # Step D: 部署医疗（最大化覆盖前排阻挡者与远程队友，莎草贴近技能型队友回技力）
        ranged_cells_now = {(p.col, p.row) for p in placed_sim if (not p.unit.is_melee) or p.is_high}
        skill_ally_cells = {
            (p.col, p.row)
            for p in placed_sim
            if getattr(p.unit, "periodic_skill_iv", 0.0) > 0.0 and not getattr(p.unit, "sp_on_attack", False)
        }
        for u_idx in healer_indices:
            u = pending[u_idx]
            best_cell = None
            best_pu = None
            best_sc = -1e9

            for (col, row), tile in map_data.tiles.items():
                if (col, row) in occupied or not can_place_unit_on_tile(u, tile):
                    continue
                pu = TacticalPlacer.place_unit_at_cell(
                    map_data, u, col, row, placed_sim, has_flying=pv.has_flying
                )
                if pu is None:
                    continue

                sc = _aegir_devour_score(u, col, row, pu.facing)
                if tile.is_high:
                    sc += 40.0
                elif tile.is_sealed_ground:
                    sc += 30.0
                elif tile.on_route:
                    sc += -6.0 if (blocker_cells and tile.dist_to_blue < min_blk_dist) else -45.0

                sp = tile.special_terrain
                if sp == "hide":
                    sc += 16.0
                elif sp == "speedup":
                    sc += 14.0
                elif sp == "mire":
                    sc -= 18.0
                elif sp == "infection" and (col, row) not in pu.attack_cells and u.regen_flat < 50.0:
                    sc -= 18.0

                if pv.ranged_ratio >= 0.15 and sp != "hide" and unblocked_segments:
                    md = min(math.hypot(col - uc, row - ur) for uc, ur in unblocked_segments)
                    if md <= 2.6:
                        sc -= (2.8 - md) * 11.0 * pv.ranged_ratio

                hit_blk = len(pu.attack_cells & blocker_cells)
                hit_rng = len(pu.attack_cells & ranged_cells_now)
                inf_allies = sum(1 for p in placed_sim if p.special_terrain == "infection" and (p.col, p.row) in pu.attack_cells)
                sc += hit_blk * 28.0 + hit_rng * 14.0 + inf_allies * 12.0

                if getattr(u, "front_ally_sp_on_skill", 0.0) > 0.0:
                    fc_h = front_cell_of(col, row, pu.facing)
                    if fc_h in skill_ally_cells:
                        sc += 12.0
                    elif fc_h in occupied:
                        sc += 6.0

                if sc > best_sc:
                    best_sc = sc
                    best_cell = (col, row)
                    best_pu = pu

            if best_cell is not None and best_pu is not None:
                plan[u_idx] = best_cell
                occupied.add(best_cell)
                placed_sim.append(best_pu)

        return plan

    def _pick_v7_placement_tile(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        """V7 逐格部署模式：执行四步协同前瞻规划并返回当前待部署干员的精确合法棋盘格动作。"""
        step_idx = len(env._placed_this_wave)
        cur_sig = (id(env), env.round_num, len(env._pending_place_units))
        if step_idx == 0 or self._v7_plan_sig != cur_sig:
            self._v7_plan_cache = self._build_v7_joint_plan(env)
            self._v7_plan_sig = cur_sig

        if step_idx in self._v7_plan_cache:
            col, row = self._v7_plan_cache[step_idx]
            act_tile = ACT_PLACE_START + row * BOARD_COLS + col
            if act_tile < len(mask) and mask[act_tile]:
                return act_tile

        if step_idx < len(env._pending_place_units):
            cur_u = env._pending_place_units[step_idx]
            fb_posture = "blue_turtle" if self._planned_v7_posture == "boss_push" else self._planned_v7_posture
            rec = TacticalPlacer.recommend_cell_for_unit(
                env.map_data,
                cur_u,
                env._placed_this_wave,
                posture=fb_posture,
                has_flying=env.current_preview.has_flying,
                has_healer=any(u.is_healer for u in env._pending_place_units),
            )
            if rec is not None:
                act_tile = ACT_PLACE_START + rec.row * BOARD_COLS + rec.col
                if act_tile < len(mask) and mask[act_tile]:
                    return act_tile
        valid = np.flatnonzero(mask)
        return int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

    def _pick_posture(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        if env.equip_bag and env.board and (env.focus_faction == "卡西米尔" or self._resolve_primary_faction(env) == "卡西米尔"):
            if mask[ACT_EQUIP_DPS] or mask[ACT_EQUIP_TANK]:
                best_act, best_val = self._best_equip_action(env, mask, "卡西米尔")
                if best_act >= 0 and best_val > -50.0:
                    return best_act
        is_v7 = bool(getattr(env, "enable_tile_placement", False))
        if (not is_v7) and not (mask[ACT_END_BALANCED] and mask[ACT_END_TURTLE]):
            return ACT_END_TURTLE if mask[ACT_END_TURTLE] else ACT_END_BALANCED

        pv = env.current_preview
        combat_units = env._build_buffed_combat_units()
        has_healer = any(u.is_healer for u in combat_units)
        pl_bal = TacticalPlacer.place(env.map_data, combat_units, posture="balanced", has_flying=pv.has_flying)
        pl_tur = TacticalPlacer.place(env.map_data, combat_units, posture="blue_turtle", has_flying=pv.has_flying)

        def _score_pl(pl: PlacementSummary, is_turtle: bool) -> float:
            blocker_cells = {
                (p.col, p.row)
                for p in pl.placed
                if (not p.is_high)
                and (not p.is_sealed_ground)
                and env.map_data.tiles[(p.col, p.row)].on_route
                and p.unit.block > 0
                and (not p.unit.is_healer)
            }
            max_blk_dist = max((env.map_data.tiles[c].dist_to_blue for c in blocker_cells), default=0.0)
            ranged_on_route = 0
            ranged_exposed = 0
            mire_pen = 0.0
            inf_pen = 0.0
            for p in pl.placed:
                sp = p.special_terrain
                tile = env.map_data.tiles[(p.col, p.row)]
                if (not p.unit.is_melee) and (not p.is_high) and (not p.is_sealed_ground) and tile.on_route:
                    ranged_on_route += 1
                    if (not blocker_cells) or tile.dist_to_blue >= max_blk_dist - 0.1:
                        ranged_exposed += 1
                if sp == "mire":
                    mire_pen += 6.0 if not p.unit.is_melee else 3.0
                elif sp == "infection" and (not has_healer) and p.unit.regen_flat < 50.0:
                    inf_pen += 10.0 if not p.unit.is_melee else 5.0
            sc = (
                pl.route_coverage_ratio * 28.0
                + pl.total_ground_block * 2.4
                + pl.healer_covered_blockers * 5.5
                + pl.high_ground_used * 2.0
                - ranged_on_route * 15.0
                - ranged_exposed * 12.0
                - mire_pen
                - inf_pen
            )
            if pv.has_flying:
                sc += pl.air_coverage_ratio * 34.0
            if is_turtle and (pv.is_boss or env.round_num in (14, 15) or pv.max_atk >= 950.0 or pv.enemy_count >= 18):
                sc += 6.0 if (pv.is_boss or env.round_num in (14, 15)) else 4.0
            return sc

        choose_turtle = _score_pl(pl_tur, True) >= _score_pl(pl_bal, False)
        if is_v7 and (pv.is_boss or env.round_num in (14, 15)):
            self._planned_v7_posture = "boss_push"
        else:
            self._planned_v7_posture = "blue_turtle" if choose_turtle else "balanced"

        if is_v7:
            return ACT_END_BALANCED
        return ACT_END_TURTLE if choose_turtle else ACT_END_BALANCED

    # =========================================================================
    # 辅助判断与卖出优先级
    # =========================================================================
    @staticmethod
    def _kaz_non_core_elites(env: StrongholdRLEnv) -> int:
        return sum(
            1
            for u in env._all_units()
            if u.elite
            and "卡西米尔" not in u.effective_covenants()
            and "调和" not in u.spec.all_covenants
            and not u.spec.is_healer
        )

    @staticmethod
    def _kaz_is_good_battle_equip(eq: EquipmentSpec) -> bool:
        if eq.name in ("人事部记录", "虹彩活血饮料", "源石溶剂", "变形同构体", "拟态物质") or eq.n_no_heal:
            return False
        if eq.name in INSTANT_CONSUMABLES:
            return False
        if eq.name in KAZ_GOD_EQUIPS or eq.name in S_TIER_EQUIPS or eq.name in ("卡西米尔竞技旗", "歌利亚头盔", "雪祀之衣", "维式重锤", "坚守盾牌"):
            return True
        return eq.offensive_score(False) >= 0.30 or eq.defensive_score(False) >= 0.35

    @staticmethod
    def _kaz_tail_eq_max_gold(env: StrongholdRLEnv) -> int:
        all_u = env._all_units()
        p_cnt = env._covenant_counts(all_u).get("卡西米尔", 0)
        el_b = sum(1 for u in env.board if u.elite)
        if env.round_num >= 11 or (p_cnt >= 6 and el_b >= 5):
            return 2
        if env.round_num >= 8 and p_cnt >= 6:
            return 1
        return 0

    @staticmethod
    def _has_any_healer_on_board(env: StrongholdRLEnv) -> bool:
        return env.strategy_id == "band_amedic" or any(u.spec.is_healer for u in env.board)

    @staticmethod
    def _has_strong_healer(env: StrongholdRLEnv) -> bool:
        if env.strategy_id == "band_amedic":
            return True
        for u in env.board:
            if u.spec.is_healer and (u.spec.max_targets >= 3 or u.elite or u.spec.tier >= 4):
                return True
        return False

    def _has_strong_healer_for(self, env: StrongholdRLEnv, primary: str) -> bool:
        if self._primary_has_multi_t1(env, primary):
            return self._has_strong_healer(env)
        if env.strategy_id == "band_amedic":
            return True
        for u in env.board:
            if u.spec.is_healer:
                if u.spec.max_targets >= 3:
                    return True
                if "聚合" in u.spec.all_covenants and (u.elite or u.spec.tier >= 5):
                    return True
        return False

    @staticmethod
    def _count_anti_air(env: StrongholdRLEnv) -> int:
        return sum(1 for u in env.board if u.spec.anti_air and not u.spec.is_healer)

    @staticmethod
    def _count_melee(env: StrongholdRLEnv) -> int:
        return sum(1 for u in env.board if u.spec.is_melee and not u.spec.is_healer)

    @staticmethod
    def _count_flex_elites(env: StrongholdRLEnv, primary: str) -> int:
        return sum(
            1
            for u in env._all_units()
            if u.elite
            and (primary not in u.effective_covenants())
            and ("调和" not in u.spec.all_covenants)
            and (not u.spec.is_healer)
        )

    def _is_disposable_unit(
        self,
        env: StrongholdRLEnv,
        u: UnitInst,
        primary: str,
        *,
        strict: bool = True,
    ) -> bool:
        op = u.spec
        if op.name in TRUE_FLEX_GODS:
            if u.elite and "调和" in op.all_covenants and any(bu.spec.name == op.name and bu.elite for bu in env.board):
                return True
            return False
        if primary in u.effective_covenants():
            has_elite_same = any(x.spec.name == op.name and x.elite for x in env._all_units())
            if not has_elite_same and env.round_num < TOTAL_ROUNDS:
                return False
        if op.is_healer and env.strategy_id != "band_amedic":
            if sum(1 for x in env._all_units() if x.spec.is_healer) <= 1:
                return False
        if u.elite and strict:
            return op.name in ("温蒂", "海沫") or (primary not in u.effective_covenants() and op.name not in TRUE_FLEX_GODS)
        if strict:
            if any(c in BENCH_ACTIVE_COVENANTS for c in op.additional_covenants):
                all_cov = env._covenant_counts(env._all_units())
                for c in op.additional_covenants:
                    if c in BENCH_ACTIVE_COVENANTS:
                        th = env.catalog.cov_threshold.get(c, 2)
                        if all_cov.get(c, 0) == th:
                            return False
        return True

    def _pick_weakest_sell(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        primary: str,
        *,
        exclude_name: str | None = None,
        only_disposable: bool = False,
    ) -> int:
        best_act = -1
        best_key: tuple[int, int, int, int, float] = (999, 999, 999, 999, 9999.0)
        all_u = env._all_units()
        total_healers = sum(1 for u in all_u if u.spec.is_healer)

        for i, u in enumerate(env.bench):
            act = ACT_SELL_START + i
            if not mask[act]:
                continue
            if exclude_name and u.spec.name == exclude_name:
                continue
            if only_disposable and not self._is_disposable_unit(env, u, primary, strict=False):
                continue

            op = u.spec
            is_primary = 1 if primary in u.effective_covenants() else 0
            is_dup_harmony = u.elite and "调和" in op.all_covenants and any(bu.spec.name == op.name and bu.elite for bu in env.board)
            is_god = 0 if is_dup_harmony else (1 if op.name in TRUE_FLEX_GODS else 0)
            protect_healer = 1 if (op.is_healer and total_healers <= 1 and env.strategy_id != "band_amedic") else 0
            copies = env._count_non_elite(op.name)
            is_pair = 1 if (copies >= 2 and not u.elite and (is_primary or op.name in TRUE_FLEX_GODS)) else 0
            is_bench_util = 1 if any(c in BENCH_ACTIVE_COVENANTS for c in op.additional_covenants) else 0

            eco_cashout_prio = 0 if (
                not is_primary
                and (op.name in ("诗怀雅", "奥斯塔", "褐果", "铸铁", "伊桑", "温蒂") or (op.name == "海沫" and u.sell_value() >= 4))
            ) else 1

            key = (
                is_god * 4 + protect_healer * 2 + is_primary,
                1 if (u.elite and (is_primary or op.name in TRUE_FLEX_GODS) and not is_dup_harmony) else 0,
                eco_cashout_prio,
                is_pair * 2 + is_bench_util,
                op.tier * 10.0 + u.combat_power,
            )
            if key < best_key:
                best_key = key
                best_act = act
        return best_act


# =============================================================================
# 独立评测入口
# =============================================================================
def evaluate_policy(
    policy: Any,
    data_dir: Path,
    num_episodes: int,
    seed_base: int = 90000,
    focus_faction: str | None = None,
    exclude_factions: tuple[str, ...] = (),
    allowed_strategies: tuple[str, ...] = (),
    enable_tile_placement: bool = False,
) -> dict[str, Any]:
    env = StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=focus_faction,
        exclude_factions=exclude_factions,
        allowed_strategies=allowed_strategies or None,
        enable_tile_placement=enable_tile_placement,
    )
    t0 = time.time()
    clears = 0
    s2_cnt = 0
    jj2_cnt = 0
    rounds: list[int] = []
    hps: list[int] = []
    levels: list[int] = []
    elites_board: list[int] = []
    elites_all: list[int] = []
    rdeaths: list[int] = []
    cores: list[int] = []
    wasted: list[int] = []
    fail_rounds: dict[int, int] = {}
    faction_stats: dict[str, list[int]] = {}

    for i in range(num_episodes):
        if hasattr(policy, "reset_episode_state"):
            policy.reset_episode_state()
        env.reset(seed=seed_base + i)
        done = False
        while not done:
            act = policy.select_action(env)
            _, _, term, trunc, info = env.step(act)
            done = term or trunc

        cleared = bool(info.get("cleared"))
        if cleared:
            clears += 1
        else:
            fr = env.round_num
            fail_rounds[fr] = fail_rounds.get(fr, 0) + 1

        active_map = dict(env._active_covenants(env._covenant_counts()))
        if active_map.get("绝技", 0) >= 2:
            jj2_cnt += 1
        eff_focus = env.focus_faction
        if eff_focus:
            if active_map.get(eff_focus, 0) >= 2:
                s2_cnt += 1
        else:
            if any(active_map.get(c, 0) >= 2 for c in env.catalog.core_covenants):
                s2_cnt += 1

        rounds.append(env.round_num)
        hps.append(env.hp)
        levels.append(env.level)
        elites_board.append(sum(1 for u in env.board if u.elite))
        elites_all.append(sum(1 for u in env._all_units() if u.elite))
        rdeaths.append(env.total_ranged_deaths)
        cores.append(int(info.get("core_layers", 0)))
        wasted.append(env.total_gold_wasted)

        locked_f = getattr(policy, "_locked_faction", None) or (eff_focus or "unknown")
        fs = faction_stats.setdefault(locked_f, [0, 0])
        fs[0] += 1
        if cleared:
            fs[1] += 1

    return {
        "episodes": num_episodes,
        "elapsed": time.time() - t0,
        "clear_rate": clears / max(1, num_episodes),
        "stage2_rate": s2_cnt / max(1, num_episodes),
        "jj2_rate": jj2_cnt / max(1, num_episodes),
        "avg_round": float(np.mean(rounds)),
        "avg_level": float(np.mean(levels)),
        "avg_hp": float(np.mean(hps)),
        "avg_elites": float(np.mean(elites_all)),
        "avg_board_elites": float(np.mean(elites_board)),
        "avg_ranged_deaths": float(np.mean(rdeaths)),
        "avg_core_layers": float(np.mean(cores)),
        "avg_gold_wasted": float(np.mean(wasted)),
        "fail_rounds": sorted(fail_rounds.items()),
        "faction_stats": faction_stats,
    }


def _fmt_res(name: str, r: dict[str, Any]) -> str:
    return (
        f"{name:<18s} | 通关率={100*r['clear_rate']:5.1f}% | 6核={100*r['stage2_rate']:4.0f}% | "
        f"5绝={100*r.get('jj2_rate',0):4.0f}% | 均回={r['avg_round']:5.2f}/{TOTAL_ROUNDS} | 均本={r['avg_level']:4.2f} | "
        f"均血={r['avg_hp']:4.1f} | 场精={r['avg_board_elites']:4.2f}/{r['avg_elites']:4.2f} | "
        f"远死={r['avg_ranged_deaths']:4.2f} | 核层={r['avg_core_layers']:5.1f} | 浪费={r['avg_gold_wasted']:3.1f} ({r['elapsed']:.1f}s)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="卫戍协议纯规则通关脚本独立评测")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed-base", type=int, default=90000)
    parser.add_argument("--focus-faction", default=None, help="专精阵营（留空为通才随机5Ban）")
    parser.add_argument("--enable-tile-placement", action="store_true", help="启用 V7 逐格部署模式")
    parser.add_argument("--compare-teacher", action="store_true", help="同时对比旧版 TeacherPolicy")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    focus = args.focus_faction.strip() if isinstance(args.focus_faction, str) and args.focus_faction.strip() else None

    print(f"=== 卫戍协议纯规则脚本评测（{args.episodes} 局 | 模式={focus or '通才随机5Ban'} | V7={args.enable_tile_placement}）===")
    if args.compare_teacher:
        from teacher import LegacyTeacherPolicy

        res_t = evaluate_policy(
            LegacyTeacherPolicy(),
            data_dir,
            args.episodes,
            args.seed_base,
            focus_faction=focus,
            enable_tile_placement=args.enable_tile_placement,
        )
        print(_fmt_res("旧版LegacyTeacher", res_t))

    policy = StrongholdRulePolicy()
    res = evaluate_policy(
        policy,
        data_dir,
        args.episodes,
        args.seed_base,
        focus_faction=focus,
        enable_tile_placement=args.enable_tile_placement,
    )
    print(_fmt_res("纯规则RulePolicy", res))
    if res["fail_rounds"]:
        print("阵亡回合分布:", res["fail_rounds"])
    print("主阵营表现:", {k: f"{v[1]}/{v[0]} ({100*v[1]/v[0]:.0f}%)" for k, v in sorted(res["faction_stats"].items(), key=lambda kv: -kv[1][0])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
