"""
===============================================================================
《明日方舟·卫戍协议：盟约》V3 终极高保真强化学习环境（StrongholdRLEnv）
===============================================================================

V3 核心升级（100% 联机终极模拟数值 + 飞行对空 + 官方 4 种特殊地形）：
  1. 联机终极模拟（mode_multi_abyss）+ 全部 225 种真实敌人（含 18 种飞行敌人）：
     - 完整还原 R1~R15 终极模拟血量/攻击/攻速/移速倍率与官方真实移速换算；
     - 飞行敌人沿空中航线直飞蓝门、不可阻挡，仅对空干员（远程非投掷手 / 领主 / 哨戒铁卫 / 巡空者）可攻击！
  2. 全部 10 张官方地图 + 严格地形规则 + 官方 4 种特殊地块（garrison_maps.json）：
     - 地面干员不可上高台 H；高台干员任意格可放；封锁地面格两类皆可放且敌人绕行不可进入；
     - 精确落实官方 stage_table 特殊地块：活性源石（infection）、优化模块（speedup）、沼泽地段（mire）、隐匿模块（hide）；
  3. 54 种官方攻击范围矩阵 + 4 方向旋转 + 真实多目标职业分支攻击/治疗 + 3 阵型切换；
  4. 真实第 4 行装备区与二合一精锐装备 + V3 强化经济惩罚与医疗/对空塑形引导！
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from combat_sim import (
    CombatResult,
    CombatUnitSpec,
    EnemySpawn,
    MapData,
    PLACE_ON_RANGED_MELEE_OPS,
    PlacedUnit,
    PlacementSummary,
    TacticalPlacer,
    WaveCatalog,
    WavePreview,
    behind_cell_of,
    can_place_unit_on_tile,
    front_cell_of,
    load_maps,
    simulate_wave_combat,
)

# ── V5 动作空间定义（28 个离散动作，严格合法动作掩码）──────────────────────────
#   0..5   : 购买商店第 0..5 号卡位（干员进队/三合一；装备进第 4 行装备区/自动二合一精锐）
#   6      : 升级指挥等级（升本）
#   7      : 刷新商店（D 牌）
#   8      : 切换冻结商店状态
#   9..18  : 卖出整备区第 0..9 号位干员
#   19     : 将装备区最优攻击/攻速类装备穿给场上主力输出干员
#   20     : 将装备区最优防御/血量/回血类装备穿给场上前排主坦干员
#   21     : 卖出装备区最弱的多余装备变现
#   22     : 休整结束并开打 — 均衡高台防线（balanced）
#   23     : 休整结束并开打 — 前压集火阵型（front_push）
#   24     : 休整结束并开打 — 蓝门铁桶死守（blue_turtle）
#   25..27 : 第 0 步开局自主选择第 0..2 号候选被动策略（仅开局阶段开放，其余阶段严格掩码屏蔽）
NUM_ACTIONS = 28
ACT_BUY_START = 0
ACT_UPGRADE = 6
ACT_REFRESH = 7
ACT_FREEZE = 8
ACT_SELL_START = 9
ACT_EQUIP_DPS = 19
ACT_EQUIP_TANK = 20
ACT_SELL_EQUIP = 21
ACT_END_BALANCED = 22
ACT_END_FRONTPUSH = 23
ACT_END_TURTLE = 24
ACT_END_REST = ACT_END_BALANCED  # 兼容旧测试常量名
ACT_PICK_STRAT_START = 25
NUM_STRAT_CANDIDATES = 3

# ── V7 逐格部署扩展空间（100% 向下兼容 V6 879/28！）────────────────────────────
#   28..55 : 逐格部署阶段将当前待部署干员放到棋盘第 (row * 7 + col) 号格，
#            再由规则摆位器 TacticalPlacer.place_unit_at_cell 自动定最佳朝向并执行！
BOARD_COLS = 7
BOARD_ROWS = 4
BOARD_TILE_COUNT = BOARD_COLS * BOARD_ROWS  # 28
ACT_PLACE_START = NUM_ACTIONS               # 28
V7_NUM_ACTIONS = NUM_ACTIONS + BOARD_TILE_COUNT  # 56
PLACE_UNIT_FEAT_DIM = 12
TILE_FEAT_DIM = 12

# ── V8 完整实体观测扩展（向后兼容 V6 879 / V7 1227，动作空间保持 56 维！）───────
V8_NUM_ACTIONS = V7_NUM_ACTIONS  # 56
V8_CTX_DIM = 20                  # 9 全局 V3.1.1 精确标量 + 11 附加盟约 banned_add
V8_SHOP_EXTRA_DIM = 12           # 商店 6 卡装备全词条与高阶特性扩展
V8_BOARD_SLOTS = 10              # 场上 10 干员独立实体槽位
V8_BOARD_FEAT_DIM = 44           # 18 干员/装备状态 + 26 全盟约 Multi-Hot
V8_BAG_SLOTS = 5                 # 装备背包 5 槽独立实体
V8_BAG_FEAT_DIM = 16             # 装备基础+全词条+合并灯+卖价
V8_TILE_EXTRA_DIM = 10           # 28 格棋盘已落子精细实体扩展
_V8_ADJ_AURA_OPS: frozenset[str] = frozenset({"佩佩", "凛御银灰", "Mon3tr", "旅骨", "艾丽妮"})

# V5 官方 15 大纯被动开局策略（100% 对齐 data/strategies.json）
# 字段：(id, 中文名, 初始血量, 关联核心阵营或None, 偏经济, 偏战斗)
V5_PASSIVE_STRATEGIES: tuple[tuple[str, str, int, str | None, bool, bool], ...] = (
    ("band_amiya", "众志合一(阿米娅)", 25, None, False, True),
    ("band_sarkazb", "坚不可摧(歌利亚)", 40, None, False, True),
    ("band_cannot", "利滚利(坎诺特)", 27, None, True, False),
    ("band_ioleta", "统御号令(伊奥莱塔)", 29, None, False, True),
    ("band_weakness", "以己之长(陈)", 26, None, False, True),
    ("band_smith", "全力熔铸(奥达)", 26, None, True, True),
    ("band_amedic", "外勤医疗(Touch)", 28, None, False, True),
    ("band_pith", "优等生(Pith)", 24, None, False, True),
    ("band_bonus", "二重奏(复奏)", 18, None, True, True),
    ("band_lmlee", "得闲饮茶(老鲤)", 27, None, True, False),
    ("band_victoria", "自发制造(洛洛)", 25, "维多利亚", True, True),
    ("band_sargon", "沙洲梦魇(娜仁图亚)", 24, "萨尔贡", True, True),
    ("band_kjerag", "雪域礼赠(休露丝)", 23, "谢拉格", True, False),
    ("band_mlynar", "业务指标(玛恩纳)", 28, "卡西米尔", True, False),
    ("band_siracusa", "量体裁衣(裁度)", 26, "叙拉古", True, True),
)
NUM_STRATEGIES = len(V5_PASSIVE_STRATEGIES)
STRAT_META: dict[str, tuple[int, str, int, str | None, bool, bool]] = {
    sid: (idx, cn, hp, cov, is_eco, is_cbt)
    for idx, (sid, cn, hp, cov, is_eco, is_cbt) in enumerate(V5_PASSIVE_STRATEGIES)
}
# 第 16/17/18 种特化策略：拜松『打包速递』(band_closeout)、克莱门莎『崇高牺牲』(band_clementia) 与耶拉『不融信念』(band_kjerag2)，15 维被动单热全 0 正交编码，100% 保持 OBS_DIM=879 / V7_OBS_DIM=1227 / NUM_STRATEGIES=15！
CLOSEOUT_BASE_COST = 9
STRAT_META["band_closeout"] = (-1, "打包速递(拜松)", 23, None, True, False)
STRAT_META["band_clementia"] = (-1, "崇高牺牲(克莱门莎)", 26, "阿戈尔", False, True)
STRAT_META["band_kjerag2"] = (-1, "不融信念(耶拉)", 23, "谢拉格", True, True)

# 官方无精锐版本、禁止同名二合一或被白铁升精锐的特殊装备
NON_ELITE_EQUIPS: frozenset[str] = frozenset({
    "变形同构体",
    "拟态物质",
    "天马之盔",
    "天马之枪",
    "天马之耀",
    "终极维式重锤",
})
SPECIAL_VICTORIA_HAMMERS: tuple[str, ...] = (
    "战栗维式重锤",
    "坚固维式重锤",
    "加速维式重锤",
    "灼燃维式重锤",
    "电流维式重锤",
)

BENCH_CAPACITY = 10
EQUIP_BAG_CAPACITY = 5
MAX_EQUIPS_PER_UNIT = 2   # 官方实机规则：常规干员最多穿戴 2 件装备
BASE_DEPLOY_CAP = 8       # 官方实机规则：未触发「人事部文档」前，全回合基础部署位上限均为 8
MAX_DEPLOY_CAP = 9        # 装备「人事部文档」（装备时销毁）后，最大可部署人数变为 9
SHOP_SLOTS = 6
TOTAL_ROUNDS = 15

# 2.8.01 (V3_1_1) 官方升本费用（1->6 总计 49 金）与商店槽位数（干员 3/4/4/5/5/5 + 固定 1 装备槽 = 4/5/5/6/6/6）
BASE_UPGRADE_COSTS: dict[int, int] = {1: 5, 2: 8, 3: 11, 4: 12, 5: 13}
SHOP_SLOTS_BY_LEVEL: dict[int, int] = {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 6}

SHOP_TIER_WEIGHTS: dict[int, list[tuple[int, float]]] = {
    1: [(1, 1.00)],
    2: [(1, 0.55), (2, 0.45)],
    3: [(1, 0.30), (2, 0.40), (3, 0.30)],
    4: [(1, 0.16), (2, 0.26), (3, 0.32), (4, 0.26)],
    5: [(1, 0.10), (2, 0.18), (3, 0.24), (4, 0.26), (5, 0.22)],
    6: [(1, 0.06), (2, 0.12), (3, 0.18), (4, 0.22), (5, 0.24), (6, 0.18)],
}

# 兼容旧引用：官方实机所有回合基础部署上限均为 8（仅触发「人事部文档」后变为 9）
DEPLOY_CAP_BY_ROUND: dict[int, int] = {r: BASE_DEPLOY_CAP for r in range(1, TOTAL_ROUNDS + 1)}

# V5.2 100% 实机真实定价：1阶干员=2金，2~4阶=3金，5~6阶=4金；特殊低价干员(真理/至简)=1金；装备1阶=1金，2~3阶=2金，4~5阶=3金，6阶=4金
OP_PRICE_BY_TIER: dict[int, int] = {1: 2, 2: 3, 3: 3, 4: 3, 5: 4, 6: 4}
EQ_PRICE_BY_TIER: dict[int, int] = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4}


def get_equipment_price(eq_spec: Any) -> int:
    """读取装备官方 V3_1_1 独立商店定价，缺失时回退至 EQ_PRICE_BY_TIER。"""
    raw_price = int(getattr(eq_spec, "price", 0) or 0)
    if raw_price > 0:
        return raw_price
    tier = int(getattr(eq_spec, "tier", 1) or 1)
    return int(EQ_PRICE_BY_TIER.get(tier, tier))
SPECIAL_ONE_GOLD_OPS: frozenset[str] = frozenset({"真理", "至简"})
TWO_MERGE_ELITE_OPS: frozenset[str] = frozenset({"星极"})

# V5.2/2.8.01 全量官方 <获得时> 整备能力表（100% 源自 operators.json 原文）
ACQUIRE_EQUIP_BY_OP: dict[str, str] = {
    "诗怀雅": "盟约之币",
    "乌有": "盟约之币",
    "车尔尼": "莱塔尼亚小鼓",
    "卡涅利安": "迅捷作战粮",
    "耶拉": "谢拉格不融冰",
    "承曦格雷伊": "精准狙击镜",
    "凯瑟琳": "维式重锤",
    "奥尔佳": "乌萨斯呼吸器",
    "缪尔赛思": "变形同构体",
}
ACQUIRE_FREE_REFRESH_BY_OP: dict[str, int] = {
    "奥斯塔": 1,
}
ACQUIRE_ECO_OPS: frozenset[str] = frozenset(ACQUIRE_EQUIP_BY_OP.keys()) | frozenset(ACQUIRE_FREE_REFRESH_BY_OP.keys()) | SPECIAL_ONE_GOLD_OPS | frozenset({"灵知"})
SELL_ECO_OPS: frozenset[str] = frozenset({"温蒂", "海沫", "波登可", "伊桑", "吉星", "褐果", "铸铁", "宴"})
REST_ECO_OPS: frozenset[str] = frozenset({"白铁", "酒神", "异客", "歌蕾蒂娅", "机械师", "铃兰", "老鲤"})
ALL_ECO_OPS: frozenset[str] = ACQUIRE_ECO_OPS | SELL_ECO_OPS | REST_ECO_OPS | TWO_MERGE_ELITE_OPS

# V6 全实体语义特征维度与叠层归一化上限
NUM_CORE_COVS = 10
NUM_AUX_COVS = 16
NUM_ALL_COVS = 26
SHOP_FEAT_DIM = 48   # 14 基础运营 + 8 职业/经济/叠层标记 + 10 核心阵营 + 16 次要盟约
BENCH_FEAT_DIM = 40  # 6 基础特征 + 8 职业/经济/叠层标记 + 10 核心阵营 + 16 次要盟约
LAYER_NORM_CAP = 999.0
DIY_LIMIT_BY_TIER: dict[int, int] = {5: 2, 6: 2}  # 官方 V3_1_1 constData.diyCharLimitForLevels = {"5": 2, "6": 2}
DIY_PICK_COUNT = 2   # 兼容旧引用：当前 operators.json 含 T5 特邀干员，按官方 5 阶上限取 2 名
CARD_POOL_COPIES_PER_OP: int = 25  # 官方牌库规则：每种干员共享有限牌库固定 25 张
# 官方 V3_1_1 stageDatasDict：act3autochess_m01 在联机终极模拟(mode_multi_abyss)中 in_abyss=False，默认随机池仅含其余 9 张地图
ABYSS_EXCLUDED_MAP_IDS: frozenset[str] = frozenset({"m01"})

# 官方盟约机制分类（100% 对齐 covenant_effects.json）：
#   - 独行/绝技/调和/协防干员 无叠层机制，永不叠层；
#   - 远见/奇迹/投资人 整备区干员同样计入激活人数；
#   - 精准/坚守/助力/不屈/聚合/奥术 2人1档、3人2档；10个核心阵营盟约 3人1档、6人2档。
NON_STACKABLE_COVENANTS: frozenset[str] = frozenset({"独行", "绝技", "调和", "协防干员"})
# 官方 activity_table.json bondInfoDict 中 noSelect=True 且 chessCnt=0 的盟约（绝不能被伊桑/机械师/通讯机选作「人数最多盟约」）
UNSELECTABLE_COVENANTS: frozenset[str] = frozenset({"绝技"})
BENCH_ACTIVE_COVENANTS: frozenset[str] = frozenset({"远见", "奇迹", "投资人"})
STAGE2_THREE_UNIT_COVENANTS: frozenset[str] = frozenset({"精准", "坚守", "助力", "不屈", "聚合", "奥术"})
# 高战力转化副盟约：精准 / 奥术 / 灵巧 在叠层塑形与通才终局叠层统计中享受与 10 大核心阵营相同倍率
HIGH_VALUE_AUX_COVENANTS: frozenset[str] = frozenset({"精准", "奥术", "灵巧"})

# 2.8.01 (V3_1_1) 联机终极模拟副盟约 5-Ban 候选（严格对应 bonds.json 中 weight > 0 的 11 个附加盟约）
ADDON_BAN_ELIGIBLE_COVENANTS: tuple[str, ...] = (
    "精准",
    "迅捷",
    "灵巧",
    "坚守",
    "助力",
    "远见",
    "奇迹",
    "突袭",
    "不屈",
    "聚合",
    "奥术",
)
ADDON_BAN_COUNT: int = 5

# 2.8.01 (V3_1_1) 官方单回合扣血上限（config.json lpCapPerRound=10）：
#   - 常规回合（R1–R13）：统一封顶 10 点（不再区分前 5 回合 5 点）
#   - 首领回合（R14 最终攻势 / R15 隐秘核心）：无单回合扣血上限，直接按真实漏怪 lpr 结算
NORMAL_ROUND_HP_DMG_CAP: int = 10
EARLY_ROUND_HP_DMG_CAP: int = 10
EARLY_ROUND_HP_DMG_CAP_LAST_ROUND: int = 5
LATE_ROUND_HP_DMG_CAP: int = 10
BOSS_ROUND_START: int = 14


def cap_round_hp_damage(
    round_num: int,
    raw_hp_damage: int,
    *,
    is_boss_round: bool | None = None,
) -> int:
    """按官方 V3_1_1 规则裁剪单回合扣血量：常规回合（R1–R13）统一封顶 10 点；Boss 回合（R14/R15）不设上限。"""
    dmg = max(0, int(raw_hp_damage))
    boss_flag = (int(round_num) >= BOSS_ROUND_START) if is_boss_round is None else bool(is_boss_round)
    if boss_flag:
        return dmg
    return min(dmg, NORMAL_ROUND_HP_DMG_CAP)


def hp_loss_tier_multiplier(hp_before: int) -> float:
    """按扣血前血量单档查表计惩罚倍率（不跨档分段积分）：>20 为 0 倍，10 到 20 为 1 倍，<10 为 4 倍。"""
    hp_val = int(hp_before)
    if hp_val > 20:
        return 0.0
    if hp_val >= 10:
        return 1.0
    return 4.0


def compute_signed_hp_penalty(
    vhp_before: int,
    eff_hp_damage: int,
    *,
    is_bonus_round: bool = False,
    max_penalty_dmg: int | None = None,
) -> float:
    """
    锁 1 血练后期 + 虚拟负血持续惩罚（按每 1 点真实扣血分段累计）：
      - 常规回合 / R14：
          * vhp > 20       : -0.04 / 点（保留轻度策略卖血发育空间）
          * 10 < vhp <= 20 : -0.10 / 点
          * 0 < vhp <= 10  : -0.22 / 点
          * 首次跌穿 0 血  : 额外 -4.00 虚拟暴毙重罚（仅跨 0 瞬间触发一次）
          * vhp <= 0 区间  : -0.38 / 点（血量继续变为负数并持续重罚，防止锁 1 血后摆烂）
      - R15 隐秘核心奖励回合（is_bonus_round=True）：
          * R14 打通即官方正式通关，R15 不触发首次暴毙重罚，仅作轻度守线提醒（-0.05/点，封顶 -1.5）。
    """
    dmg = max(0, int(eff_hp_damage))
    if dmg <= 0:
        return 0.0
    if is_bonus_round:
        return -min(1.5, 0.05 * float(dmg))
    vhp_after_true = int(vhp_before) - dmg
    dmg_counted = min(dmg, int(max_penalty_dmg)) if (max_penalty_dmg is not None and max_penalty_dmg > 0) else dmg
    pen = 0.0
    cur = int(vhp_before)
    for _ in range(dmg_counted):
        if cur > 20:
            pen -= 0.04
        elif cur > 10:
            pen -= 0.10
        elif cur > 0:
            pen -= 0.22
        else:
            pen -= 0.38
        cur -= 1
    if vhp_before > 0 and vhp_after_true <= 0:
        pen -= 4.0
    return pen

# 官方 24 件转职纹章装备 -> 额外盟约映射（100% 对齐 data/covenants.json 与 codex_extra.json）
TRANSFORM_EQUIP_COVENANT: dict[str, str] = {
    "维式重锤": "维多利亚",
    "战栗维式重锤": "维多利亚",
    "坚固维式重锤": "维多利亚",
    "加速维式重锤": "维多利亚",
    "灼燃维式重锤": "维多利亚",
    "电流维式重锤": "维多利亚",
    "终极维式重锤": "维多利亚",
    "萨尔贡浓茶": "萨尔贡",
    "叙拉古正装": "叙拉古",
    "炎国短刀": "炎",
    "阿戈尔重刃": "阿戈尔",
    "乌萨斯呼吸器": "乌萨斯",
    "伊比利亚骨刺刀": "伊比利亚",
    "卡西米尔竞技旗": "卡西米尔",
    "莱塔尼亚小鼓": "莱塔尼亚",
    "谢拉格不融冰": "谢拉格",
    "坚守盾牌": "坚守",
    "奥术法阵": "奥术",
    "迅捷作战粮": "迅捷",
    "不屈弹射器": "不屈",
    "精准狙击镜": "精准",
    "突袭手雷": "突袭",
    "聚合急救箱": "聚合",
    "灵巧涡轮手套": "灵巧",
}

# 单条干员叠层规则：(trigger: acquire|rest|combat|refresh, targets, amount, bench_ok)
StackRule = tuple[str, tuple[str, ...], int, bool]


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    tier: int
    profession: str
    sub_profession: str
    core_covenants: tuple[str, ...]
    additional_covenants: tuple[str, ...]
    all_covenants: tuple[str, ...]
    is_melee: bool
    is_healer: bool
    is_arts: bool
    anti_air: bool
    max_targets: int
    # 真实面板数值（普通 / 精锐）
    n_atk: float
    n_hp: float
    n_def: float
    n_res: float
    n_interval: float
    n_aspd: float
    n_block: int
    n_skill_factor: float
    n_range_id: str
    n_range_offsets: tuple[tuple[int, int], ...]
    e_atk: float
    e_hp: float
    e_def: float
    e_res: float
    e_interval: float
    e_aspd: float
    e_block: int
    e_skill_factor: float
    e_range_id: str
    e_range_offsets: tuple[tuple[int, int], ...]
    normal_power: float
    elite_power: float
    n_stack_rules: tuple[StackRule, ...]
    e_stack_rules: tuple[StackRule, ...]
    is_banker: bool
    is_diy: bool = False
    n_sp_cost: float = 0.0
    n_init_sp: float = 0.0
    n_skill_dur: float = 0.0
    n_sp_on_atk: bool = False
    e_sp_cost: float = 0.0
    e_init_sp: float = 0.0
    e_skill_dur: float = 0.0
    e_sp_on_atk: bool = False


@dataclass(frozen=True)
class EquipmentSpec:
    name: str
    tier: int
    is_coin: bool
    is_id_card: bool
    price: int = 0
    shop_excluded: bool = False
    # 真实普通 / 精锐战斗加成（来自 equipment_effects.json）
    n_atk: float = 0.0
    n_def: float = 0.0
    n_hp: float = 0.0
    n_aspd: float = 0.0
    n_res: float = 0.0
    n_block: int = 0
    n_regen_flat: float = 0.0
    n_no_heal: bool = False
    n_sp_rate: float = 0.0
    n_shared_init_sp: float = 0.0
    e_atk: float = 0.0
    e_def: float = 0.0
    e_hp: float = 0.0
    e_aspd: float = 0.0
    e_res: float = 0.0
    e_block: int = 0
    e_regen_flat: float = 0.0
    e_no_heal: bool = False
    e_sp_rate: float = 0.0
    e_shared_init_sp: float = 0.0

    def offensive_score(self, elite: bool = False) -> float:
        atk = self.e_atk if elite else self.n_atk
        aspd = self.e_aspd if elite else self.n_aspd
        sp_r = self.e_sp_rate if elite else self.n_sp_rate
        init_sp = self.e_shared_init_sp if elite else self.n_shared_init_sp
        return atk * 2.5 + (aspd / 100.0) * 1.8 + sp_r * 1.8 + init_sp * 0.08

    def defensive_score(self, elite: bool = False) -> float:
        df = self.e_def if elite else self.n_def
        hp = self.e_hp if elite else self.n_hp
        reg = self.e_regen_flat if elite else self.n_regen_flat
        blk = self.e_block if elite else self.n_block
        res = self.e_res if elite else self.n_res
        return df * 2.0 + hp * 2.0 + (reg / 100.0) * 1.2 + blk * 1.0 + (res / 50.0)


@dataclass
class EquipInst:
    spec: EquipmentSpec
    elite: bool = False

    def sell_value(self) -> int:
        # 实机官方规则：装备无法出售换钱，仅支持销毁腾格子（返还 0 资金）
        return 0


@dataclass
class UnitInst:
    spec: OperatorSpec
    elite: bool = False
    equips: list[EquipInst] = field(default_factory=list)
    sell_bonus: int = 0

    def effective_covenants(self) -> tuple[str, ...]:
        """返回干员当前生效的全部盟约（严格遵循官方规则：唯有同时佩戴『变形同构体』与特定搭档装备时，才获得对应额外盟约！单穿不融冰等绝不加盟约人口）。"""
        if len(self.equips) < 2:
            return self.spec.all_covenants
        eq_key = tuple(eq.spec.name for eq in self.equips)
        if getattr(self, "_ec_cache_key", None) == eq_key:
            return self._ec_cache_val  # type: ignore[attr-defined]
        if "变形同构体" not in eq_key:
            res = self.spec.all_covenants
        else:
            extra: list[str] = []
            for eq_nm in eq_key:
                if eq_nm == "变形同构体":
                    continue
                cov = TRANSFORM_EQUIP_COVENANT.get(eq_nm)
                if cov and cov not in self.spec.all_covenants and cov not in extra:
                    extra.append(cov)
            res = self.spec.all_covenants + tuple(extra) if extra else self.spec.all_covenants
        self._ec_cache_key = eq_key
        self._ec_cache_val = res
        return res

    def to_combat_spec(self) -> CombatUnitSpec:
        s = self.spec
        atk = s.e_atk if self.elite else s.n_atk
        hp = s.e_hp if self.elite else s.n_hp
        df = s.e_def if self.elite else s.n_def
        res = s.e_res if self.elite else s.n_res
        iv = s.e_interval if self.elite else s.n_interval
        aspd = s.e_aspd if self.elite else s.n_aspd
        blk = s.e_block if self.elite else s.n_block
        sf = s.e_skill_factor if self.elite else s.n_skill_factor
        rid = s.e_range_id if self.elite else s.n_range_id
        roffs = s.e_range_offsets if self.elite else s.n_range_offsets

        atk_m = 1.0
        hp_m = 1.0
        def_m = 1.0
        regen = 0.0
        no_heal = False
        for eq in self.equips:
            es = eq.spec
            atk_m += es.e_atk if eq.elite else es.n_atk
            hp_m += es.e_hp if eq.elite else es.n_hp
            def_m += es.e_def if eq.elite else es.n_def
            aspd += es.e_aspd if eq.elite else es.n_aspd
            res += es.e_res if eq.elite else es.n_res
            blk += es.e_block if eq.elite else es.n_block
            regen += es.e_regen_flat if eq.elite else es.n_regen_flat
            no_heal = no_heal or (es.e_no_heal if eq.elite else es.n_no_heal)

        return CombatUnitSpec(
            name=s.name,
            tier=s.tier,
            elite=self.elite,
            is_melee=s.is_melee,
            is_healer=s.is_healer,
            is_arts=s.is_arts,
            atk=atk * max(0.3, atk_m),
            hp=hp * max(0.3, hp_m),
            defense=df * max(0.3, def_m),
            res=min(90.0, res),
            interval=iv,
            aspd=max(30.0, aspd),
            block=max(0, blk),
            skill_factor=sf,
            regen_flat=regen,
            no_heal=no_heal,
            range_id=rid,
            range_offsets=roffs,
            priority_score=self.combat_power,
            anti_air=s.anti_air,
            max_targets=s.max_targets,
            is_defender=(s.profession == "重装"),
            place_on_ranged=(s.name in PLACE_ON_RANGED_MELEE_OPS),
        )

    @property
    def combat_power(self) -> float:
        key = (self.elite, tuple((e.spec.name, e.elite) for e in self.equips)) if self.equips else (self.elite, ())
        if getattr(self, "_cp_cache_key", None) == key:
            return float(self._cp_cache_val)  # type: ignore[attr-defined]
        base = self.spec.elite_power if self.elite else self.spec.normal_power
        eq_mult = 1.0 + sum(
            0.14 + 0.08 * (e.spec.tier + (1 if e.elite else 0)) for e in self.equips
        )
        val = base * min(2.2, eq_mult)
        self._cp_cache_key = key
        self._cp_cache_val = val
        return val

    def sell_value(self) -> int:
        name = self.spec.name
        if name == "温蒂":
            return 6 if self.elite else 3
        if name == "铸铁":
            # 2.8.01 官方词条：售出价格为 2（精锐 4）
            return 4 if self.elite else 2
        if name == "海沫":
            # 官方词条：休整期结束时售出价格+1（至多4），精锐+2（至多8）；刚买入初始基础售价为 1
            return min(8 if self.elite else 4, 1 + self.sell_bonus)
        if name == "宴":
            # 2.8.01 官方词条：休整期结束时自身售出价格+1（至多3），精锐+2（至多6）
            return min(6 if self.elite else 3, 1 + self.sell_bonus)
        # 实机官方铁律：除特殊理财干员外，无论普通或精锐一律固定返还 1 资金
        return 1


@dataclass
class ShopCard:
    slot: int
    kind: str  # "operator" | "equipment"
    name: str
    tier: int
    price: int
    bought: bool = False
    op_spec: OperatorSpec | None = None
    eq_spec: EquipmentSpec | None = None


class GameCatalog:
    """一次性加载全部官方真实数据（干员+范围+装备效果+地图+敌人波次+回合收入），进程内单例缓存。"""

    _CACHE: dict[str, "GameCatalog"] = {}
    _MODE_CACHE: dict[tuple[str, str], "GameCatalog"] = {}

    @classmethod
    def load(
        cls,
        data_dir: str | Path | None = None,
        *,
        difficulty_mode: str = "mode_multi_abyss",
    ) -> "GameCatalog":
        resolved = cls._resolve_dir(data_dir)
        key = str(resolved.resolve())
        if key not in cls._CACHE:
            cls._CACHE[key] = cls(resolved)
        base = cls._CACHE[key]
        dm = str(difficulty_mode or "mode_multi_abyss").strip() or "mode_multi_abyss"
        if dm == "mode_multi_abyss":
            return base
        mkey = (key, dm)
        if mkey not in cls._MODE_CACHE:
            cloned = copy.copy(base)
            cloned.waves = WaveCatalog(resolved, difficulty_mode=dm)
            cls._MODE_CACHE[mkey] = cloned
        return cls._MODE_CACHE[mkey]

    @staticmethod
    def _resolve_dir(data_dir: str | Path | None) -> Path:
        if data_dir is not None:
            p = Path(data_dir)
            if (p / "operators.json").is_file():
                return p
        here = Path(__file__).resolve().parent
        for cand in (here / "data",):
            if (cand / "operators.json").is_file():
                return cand
        raise FileNotFoundError("找不到卫戍协议 data/ 目录")

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        raw_covs = json.loads((data_dir / "covenants.json").read_text(encoding="utf-8"))["covenants"]
        self.core_covenants: list[str] = [c["name"] for c in raw_covs if c.get("bondType") == "SEASON"]
        self.additional_covenants: list[str] = [c["name"] for c in raw_covs if c.get("bondType") != "SEASON"]
        self.all_covenants: list[str] = self.core_covenants + self.additional_covenants
        self.cov_index: dict[str, int] = {n: i for i, n in enumerate(self.all_covenants)}
        self.cov_threshold: dict[str, int] = {
            c["name"]: int(c.get("activateCount") or (3 if c.get("bondType") == "SEASON" else 2))
            for c in raw_covs
        }

        prof_doc = json.loads((data_dir / "operator_profiles.json").read_text(encoding="utf-8"))
        raw_profiles: dict[str, Any] = prof_doc.get("operators") or {}
        raw_ranges: dict[str, list[list[int]]] = prof_doc.get("ranges") or {}
        self.ranges: dict[str, tuple[tuple[int, int], ...]] = {
            k: tuple((int(p[0]), int(p[1])) for p in pts) for k, pts in raw_ranges.items()
        }

        raw_ops = json.loads((data_dir / "operators.json").read_text(encoding="utf-8"))["operators"]
        self.operators: dict[str, OperatorSpec] = {}
        self.ops_by_tier: dict[int, list[OperatorSpec]] = {t: [] for t in range(1, 7)}

        for item in raw_ops:
            name = str(item["name"])
            tier = max(1, min(6, int(item.get("tier") or 1)))
            core = tuple(str(x) for x in (item.get("coreCovenants") or []) if x in self.cov_index)
            add = tuple(str(x) for x in (item.get("additionalCovenants") or []) if x in self.cov_index)
            all_c = tuple(dict.fromkeys(core + add))

            prof = raw_profiles.get(name) or {}
            profession = str(prof.get("profession") or "")
            sub_prof = str(prof.get("subProfession") or "")
            is_melee = str(prof.get("position") or "") == "近战"
            is_healer = profession == "医疗" or sub_prof in ("行医", "群愈师", "疗养师", "医师", "咒愈师")
            is_arts = profession in ("术师", "辅助") or sub_prof in ("术战者", "中坚术师", "扩散术师", "轰击术师", "链术师", "本源术师")
            anti_air = ((not is_melee) and (sub_prof != "投掷手")) or (sub_prof in ("领主", "哨戒铁卫", "巡空者"))
            if is_healer:
                max_targets = 3 if sub_prof in ("群愈师", "链愈师") else 1
            elif sub_prof == "吟游者":
                max_targets = 4
            elif sub_prof in (
                "扩散术师", "轰击术师", "炮手", "散射手", "链术师", "投掷手",
                "强攻手", "收割者", "重剑手", "解放者", "撼地者", "伏击客", "要塞", "阵法术师",
            ):
                max_targets = 3
            elif sub_prof in ("剑豪", "驭械术师"):
                max_targets = 2
            else:
                max_targets = 1

            ns = prof.get("normalStats") or {}
            es = prof.get("eliteStats") or ns

            default_rid = "1-1" if is_melee else "3-1"
            n_rid = str((prof.get("normalRange") or {}).get("base") or default_rid)
            e_rid = str((prof.get("eliteRange") or {}).get("base") or n_rid)
            n_roffs = self.ranges.get(n_rid) or self.ranges.get(default_rid) or ((0, 0), (1, 0))
            e_roffs = self.ranges.get(e_rid) or n_roffs

            def _read_st(st: dict[str, Any], is_e: bool) -> tuple[float, float, float, float, float, float, int, float]:
                # 严格读取最高潜能天赋（禁止把 pot=0/2/4 累加 3 倍！），且区分 skillHp/skillDef 固定加值(>5)与百分比(<=5)
                tals = [tl for tl in (st.get("talents") or []) if isinstance(tl, dict)]
                tal_atk = max((float(tl.get("atk") or 0.0) for tl in tals), default=0.0)
                tal_hp = max((float(tl.get("hp") or 0.0) for tl in tals), default=0.0)
                tal_def = max((float(tl.get("def") or 0.0) for tl in tals), default=0.0)
                tal_aspd = max((float(tl.get("aspd") or 0.0) for tl in tals), default=0.0)

                raw_sk_def = max(0.0, float(st.get("skillDef") or 0.0))
                raw_sk_hp = max(0.0, float(st.get("skillHp") or 0.0))
                sk_def_pct = raw_sk_def * 0.55 if raw_sk_def <= 5.0 else 0.0
                sk_def_flat = raw_sk_def * 0.55 if raw_sk_def > 5.0 else 0.0
                sk_hp_pct = raw_sk_hp * 0.55 if raw_sk_hp <= 5.0 else 0.0
                sk_hp_flat = raw_sk_hp * 0.55 if raw_sk_hp > 5.0 else 0.0

                atk = float(st.get("atk") or (320 + tier * 110)) * (1.0 + tal_atk) * 1.45 * (1.22 if is_e and st is ns else 1.0)
                hp = (float(st.get("hp") or (1300 + tier * 360)) * (1.0 + tal_hp + sk_hp_pct) + sk_hp_flat) * 1.55 * (1.22 if is_e and st is ns else 1.0)
                df = (float(st.get("def") or (160 + tier * 48)) * (1.0 + tal_def + sk_def_pct) + sk_def_flat) * 1.35
                res = float(st.get("res") or (10.0 if is_arts else 0.0))
                iv = max(0.45, float(st.get("interval") or (1.2 if is_melee else 1.5)))
                aspd = float(st.get("aspd") or 100.0) + tal_aspd
                blk = int(st.get("block") if st.get("block") is not None else (2 if is_melee else 1))
                sf = max(1.0, min(4.5, float(st.get("skillFactor") or 1.25)))
                return atk, hp, df, res, iv, aspd, blk, sf

            n_atk, n_hp, n_def, n_res, n_iv, n_aspd, n_blk, n_sf = _read_st(ns, False)
            e_atk, e_hp, e_def, e_res, e_iv, e_aspd, e_blk, e_sf = _read_st(es, True)
            # 精锐干员在卫戍协议内享有真实的金框属性跃升（让高阶三合一精锐主 C 在联机终极模拟中真正扛起大梁）
            e_atk = max(e_atk * 1.32, n_atk * 1.68)
            e_hp = max(e_hp * 1.30, n_hp * 1.58)

            n_pow = ((n_atk / n_iv) * n_sf / 85.0 * 0.68 + (n_hp * (1.0 + n_def / 650.0)) / 900.0 * 0.32) * (0.75 + 0.22 * tier)
            e_pow = ((e_atk / e_iv) * e_sf / 85.0 * 0.68 + (e_hp * (1.0 + e_def / 650.0)) / 900.0 * 0.32) * (0.75 + 0.22 * tier) * 1.45
            # 解放者(玛恩纳 S3 5目标+400%特性真伤)与剑豪(锏 10连斩爆发)的静态 profile skillFactor 未含爆发倍率，校准其真实战力权重避免被误放整备区！
            if name == "玛恩纳":
                n_pow *= 2.15
                e_pow *= 2.25
            elif name == "锏":
                n_pow *= 1.55
                e_pow *= 1.65

            stackable_covs = set(self.all_covenants) - NON_STACKABLE_COVENANTS

            def _parse_stack_rules(traits: list[dict[str, Any]] | None, op_name: str = "", is_elite_form: bool = False) -> tuple[StackRule, ...]:
                # 赫拉格「部署时叠层」需按【突袭】盟约联动与阵亡再部署动态结算，禁止走通用固定上限估算
                if op_name == "赫拉格":
                    return ()
                if op_name == "角峰":
                    # 2.8.01 角峰官方原文：<获得时>【谢拉格】层数+1（每次触发后升级，至多叠加8层）
                    return (("acquire", ("谢拉格",), 1, False),)
                rules: list[StackRule] = []
                for tr in traits or []:
                    full_desc = str(tr.get("traitDescription") or "")
                    for raw_seg in re.split(r"[\n；;]", full_desc):
                        desc = raw_seg.strip()
                        # 严格过滤「临时层数」（如烈夏战斗开始+4/+8临时层、塔露拉击杀临时层提升），严禁误当永久层数白嫖！
                        if not desc or "层数" not in desc or "每叠加" in desc or "转化" in desc or "临时层数" in desc:
                            continue
                        bench_ok = ("整备区也生效" in desc) or ("整备区也生效" in full_desc)
                        trigs: list[str] = []
                        if "<获得时>" in desc:
                            trigs.append("acquire")
                        if "<进入休整期时>" in desc or "<休整期开始时>" in desc:
                            trigs.append("enter_rest")
                        if "<休整期结束时>" in desc:
                            trigs.append("rest")
                        if "<刷新时>" in desc:
                            trigs.append("refresh")
                        if not trigs and ("<战斗" in desc or "每击倒一名敌人" in desc):
                            trigs.append("combat")
                        if not trigs:
                            continue

                        # 支持按子句拆解多盟约不同叠层值（如逻各斯：【奥术】层数+10，【远见】层数+5；安洁莉娜：【叙拉古】+2，【奇迹】+1；焰尾：【卡西米尔】+2，【迅捷】+1）
                        clause_matches = re.findall(
                            r"((?:【[^】]+】)+)[^，。；\n]*?层数\+(\d+)(?:[^，。；\n]*?至多叠加\s*(\d+)\s*层)?",
                            desc,
                        )
                        if clause_matches:
                            for cov_chunk, add_s, cap_s in clause_matches:
                                tgts = tuple(
                                    dict.fromkeys(
                                        m for m in re.findall(r"【([^】]+)】", cov_chunk) if m in stackable_covs
                                    )
                                )
                                if not tgts:
                                    continue
                                amt = max(1, int(round(int(cap_s) * 0.75))) if cap_s else int(add_s)
                                for trig in trigs:
                                    rules.append((trig, tgts, amt, bench_ok))
                            continue

                        mentioned = [m for m in re.findall(r"【([^】]+)】", desc) if m in stackable_covs]
                        if "层数最多的盟约" in desc:
                            targets: tuple[str, ...] = ("__MAX__",)
                        elif "已激活的附加盟约" in desc and not mentioned:
                            targets = ("__AUX__",)
                        elif "已激活的核心盟约" in desc and not mentioned:
                            targets = ("__CORES__",)
                        elif "自身所属盟约" in desc and not mentioned:
                            targets = ("__SELF_ALL__",)
                        elif "已激活的盟约" in desc and not mentioned:
                            targets = ("__SELF__",)
                        elif mentioned:
                            targets = tuple(dict.fromkeys(mentioned))
                        else:
                            continue
                        m_cap = re.search(r"至多叠加\s*(\d+)\s*层", desc)
                        m_add = re.search(r"层数\+(\d+)", desc)
                        if m_cap:
                            amt = max(1, int(round(int(m_cap.group(1)) * 0.75)))
                        elif m_add:
                            amt = int(m_add.group(1))
                        elif "等同于" in desc:
                            amt = 6 if is_elite_form else 3
                        else:
                            amt = 2
                        for trig in trigs:
                            rules.append((trig, targets, amt, bench_ok))
                return tuple(rules)

            n_stack_rules = _parse_stack_rules((item.get("normal") or {}).get("traits"), name, False)
            e_stack_rules = _parse_stack_rules((item.get("elite") or {}).get("traits"), name, True) or tuple(
                (t, tgts, a * 2, b) for t, tgts, a, b in n_stack_rules
            )

            nskill = prof.get("normalSkill") or {}
            eskill = prof.get("eliteSkill") or nskill
            n_spt = str(nskill.get("spType") or "")
            e_spt = str(eskill.get("spType") or n_spt)
            n_spc = float(nskill.get("spCost") or 0.0) if n_spt != "被动" else 0.0
            e_spc = float(eskill.get("spCost") or 0.0) if e_spt != "被动" else 0.0
            n_ini = max(0.0, float(nskill.get("initSp") or 0.0))
            e_ini = max(0.0, float(eskill.get("initSp") or 0.0))
            n_dur = max(0.0, float(nskill.get("duration") or 0.0))
            e_dur = max(0.0, float(eskill.get("duration") or 0.0))

            spec = OperatorSpec(
                name=name,
                tier=tier,
                profession=profession,
                sub_profession=sub_prof,
                core_covenants=core,
                additional_covenants=add,
                all_covenants=all_c,
                is_melee=is_melee,
                is_healer=is_healer,
                is_arts=is_arts,
                anti_air=anti_air,
                max_targets=max_targets,
                n_atk=n_atk, n_hp=n_hp, n_def=n_def, n_res=n_res,
                n_interval=n_iv, n_aspd=n_aspd, n_block=n_blk, n_skill_factor=n_sf,
                n_range_id=n_rid, n_range_offsets=n_roffs,
                e_atk=e_atk, e_hp=e_hp, e_def=e_def, e_res=e_res,
                e_interval=e_iv, e_aspd=e_aspd, e_block=e_blk, e_skill_factor=e_sf,
                e_range_id=e_rid, e_range_offsets=e_roffs,
                normal_power=n_pow,
                elite_power=e_pow,
                n_stack_rules=n_stack_rules,
                e_stack_rules=e_stack_rules,
                is_banker=(tier == 1 or name in ("温蒂", "海沫", "铸铁", "宴")),
                is_diy=bool(item.get("diy", False)),
                n_sp_cost=n_spc,
                n_init_sp=n_ini,
                n_skill_dur=n_dur,
                n_sp_on_atk=(n_spt == "攻击回复"),
                e_sp_cost=e_spc,
                e_init_sp=e_ini,
                e_skill_dur=e_dur,
                e_sp_on_atk=(e_spt == "攻击回复"),
            )
            self.operators[name] = spec
            # 策略专属赠送干员（如 Pith（优等生）、暴躁铁皮，带 obtain 字段）与 2.8.01 轮换出池干员（inShopPool=False，如 乌有/矩）不进入常规商店/晋升卡池
            if (not item.get("obtain")) and (item.get("inShopPool", True) is not False):
                self.ops_by_tier[tier].append(spec)

        # 真实装备效果（equipment.json + equipment_effects.json）
        raw_eq = json.loads((data_dir / "equipment.json").read_text(encoding="utf-8")).get("equipment") or []
        eq_eff = json.loads((data_dir / "equipment_effects.json").read_text(encoding="utf-8"))
        self.equipments: dict[str, EquipmentSpec] = {}
        self.eq_by_tier: dict[int, list[EquipmentSpec]] = {t: [] for t in range(1, 7)}
        self.shop_eq_by_tier: dict[int, list[EquipmentSpec]] = {t: [] for t in range(1, 7)}
        for item in raw_eq:
            name = str(item["name"])
            tier = max(1, min(6, int(item.get("tier") or 1)))
            is_coin = name == "盟约之币"
            is_id = name == "随身身份牌"
            eff = eq_eff.get(name) or {}
            ne = eff.get("normal") or {}
            ee = eff.get("elite") or ne

            def _p(d: dict[str, Any], k: str, default: float = 0.0) -> float:
                v = d.get(k)
                return float(v) if isinstance(v, (int, float)) else default

            # 官方实机静态属性表（补齐 equipment_effects.json 中标为 unsupported 但原文含明确静态词条的装备，严禁再塞假攻血！）
            # 格式: (n_atk, n_def, n_hp, n_aspd, n_res, n_blk, e_atk, e_def, e_hp, e_aspd, e_res, e_blk)
            official_eq_stat_overrides: dict[str, tuple[float, float, float, float, float, int, float, float, float, float, float, int]] = {
                "战栗维式重锤": (0.20, 0.0, 0.0, 0.0, 0.0, 0, 0.35, 0.0, 0.0, 0.0, 0.0, 0),
                "坚固维式重锤": (0.25, 0.0, 0.0, 0.0, 0.0, 0, 0.45, 0.0, 0.0, 0.0, 0.0, 0),
                "电流维式重锤": (0.30, 0.0, 0.0, 0.0, 0.0, 0, 0.50, 0.0, 0.0, 0.0, 0.0, 0),
                "乌萨斯呼吸器": (0.20, 0.0, 0.0, 0.0, 0.0, 1, 0.30, 0.0, 0.0, 0.0, 0.0, 1),
                "雪祀之衣": (0.0, 0.0, 0.15, 0.0, 0.0, -1, 0.0, 0.0, 0.25, 0.0, 0.0, -1),
                "不屈弹射器": (0.0, 0.0, -0.30, 0.0, 0.0, 0, 0.0, 0.0, -0.30, 0.0, 0.0, 0),
                "奥术法阵": (0.0, 0.0, 0.0, 0.0, 20.0, 0, 0.0, 0.0, 0.0, 0.0, 30.0, 0),
                "蜂鸣器": (0.0, 0.0, 0.40, 0.0, 0.0, 0, 0.0, 0.0, 0.60, 0.0, 0.0, 0),
                "不退者力场": (0.0, 0.20, 0.20, 0.0, 0.0, 2, 0.0, 0.20, 0.20, 0.0, 0.0, 2),
                "不退者卫护系统": (0.0, 0.25, 0.25, 0.0, 0.0, 2, 0.0, 0.25, 0.25, 0.0, 0.0, 2),
                "汲取者之镰": (0.30, 0.0, 0.0, 30.0, 0.0, 0, 0.30, 0.0, 0.0, 30.0, 0.0, 0),
            }
            ov_st = official_eq_stat_overrides.get(name)
            # 精确读取官方技力回复（萨尔贡浓茶 +0.15/+0.25）与同盟约初始技力（迅捷作战粮 +3/+6）；已逐机制完整仿真或 noCombat 消耗品不再填假攻血属性！
            n_atk = ov_st[0] if ov_st is not None else _p(ne, "atk")
            n_def = ov_st[1] if ov_st is not None else _p(ne, "def")
            n_hp = ov_st[2] if ov_st is not None else _p(ne, "hp")
            n_aspd = ov_st[3] if ov_st is not None else _p(ne, "aspd")
            n_res = ov_st[4] if ov_st is not None else _p(ne, "res")
            n_blk = ov_st[5] if ov_st is not None else int(_p(ne, "block"))
            n_reg = _p(ne, "regenFlat") - _p(ne, "lossFlat")
            n_sp_rate = _p(ne, "sp")
            n_init_sp = _p(ne, "sharedInitSp")
            is_no_combat = str(ne.get("status") or "") == "noCombat"
            exact_mech_eqs = (
                "萨尔贡浓茶",
                "谢拉格不融冰",
                "卡西米尔竞技旗",
                "莱塔尼亚小鼓",
                "天马之耀",
                "迅捷作战粮",
                "可靠怀表",
                "变形同构体",
                "拟态物质",
                "多功能补剂",
                "卫戍推荐信",
                "佣兵名牌",
                "驱逐者警棍",
                "驱逐者防暴装备",
                "人事部文档",
                "精打细算玩偶",
                "见钱眼开玩偶",
                "驮兽储蓄罐",
                "简易通讯机",
                "寻呼模块",
                "人事部记录",
                "炎国短刀",
                "伊比利亚骨刺刀",
                "终极维式重锤",
                "精准狙击镜",
                "瓶装烈性反应",
                "动能单手弩",
                "动能轰击弩",
                "汲取者之喙",
                "战栗维式重锤",
                "坚固维式重锤",
                "电流维式重锤",
                "乌萨斯呼吸器",
                "雪祀之衣",
                "不屈弹射器",
                "奥术法阵",
                "蜂鸣器",
                "不退者力场",
                "不退者卫护系统",
                "汲取者之镰",
            )
            if (
                not (is_coin or is_id or is_no_combat or name in exact_mech_eqs)
                and (abs(n_atk) + abs(n_def) + abs(n_hp) + abs(n_aspd) + abs(n_res) + abs(n_blk) + abs(n_reg) + abs(n_sp_rate) + abs(n_init_sp)) < 1e-6
            ):
                n_atk = 0.08 + 0.04 * tier
                n_hp = 0.06 + 0.03 * tier

            if ov_st is not None:
                e_atk, e_def, e_hp, e_aspd, e_res, e_blk = ov_st[6], ov_st[7], ov_st[8], ov_st[9], ov_st[10], ov_st[11]
                e_reg = n_reg if (ee.get("status") == "unavailable" or name in NON_ELITE_EQUIPS) else (_p(ee, "regenFlat", max(0.0, n_reg) * 1.6) - _p(ee, "lossFlat"))
                e_sp_rate = n_sp_rate
                e_init_sp = n_init_sp
            elif ee.get("status") == "unavailable" or name in NON_ELITE_EQUIPS:
                e_atk, e_def, e_hp, e_aspd, e_res = n_atk, n_def, n_hp, n_aspd, n_res
                e_blk, e_reg, e_sp_rate, e_init_sp = n_blk, n_reg, n_sp_rate, n_init_sp
            else:
                e_atk = _p(ee, "atk", n_atk * 1.55)
                e_def = _p(ee, "def", n_def * 1.55)
                e_hp = _p(ee, "hp", n_hp * 1.55)
                e_aspd = _p(ee, "aspd", n_aspd * 1.55)
                e_res = _p(ee, "res", n_res * 1.5)
                e_blk = int(_p(ee, "block", float(n_blk)))
                e_reg = _p(ee, "regenFlat", max(0.0, n_reg) * 1.6) - _p(ee, "lossFlat")
                e_sp_rate = _p(ee, "sp", n_sp_rate * 1.6667)
                e_init_sp = _p(ee, "sharedInitSp", n_init_sp * 2.0)

            raw_price = int(item.get("price") or 0)
            eq_price = raw_price if raw_price > 0 else int(EQ_PRICE_BY_TIER.get(tier, tier))
            is_shop_excl = bool(item.get("shopExcluded") or item.get("goldenOnly"))
            eq = EquipmentSpec(
                name=name,
                tier=tier,
                is_coin=is_coin,
                is_id_card=is_id,
                price=eq_price,
                shop_excluded=is_shop_excl,
                n_atk=n_atk, n_def=n_def, n_hp=n_hp, n_aspd=n_aspd, n_res=n_res,
                n_block=n_blk, n_regen_flat=n_reg, n_no_heal=bool(ne.get("noHeal", False)),
                n_sp_rate=n_sp_rate, n_shared_init_sp=n_init_sp,
                e_atk=e_atk, e_def=e_def, e_hp=e_hp, e_aspd=e_aspd, e_res=e_res,
                e_block=e_blk, e_regen_flat=e_reg, e_no_heal=bool(ee.get("noHeal", False)),
                e_sp_rate=e_sp_rate, e_shared_init_sp=e_init_sp,
            )
            self.equipments[name] = eq
            self.eq_by_tier[tier].append(eq)
            if not is_shop_excl:
                self.shop_eq_by_tier[tier].append(eq)

        raw_inc = json.loads((data_dir / "round_income.json").read_text(encoding="utf-8")).get("default") or {}
        self.round_income: dict[int, int] = {int(k): int(v) for k, v in raw_inc.items()}
        self.maps: dict[str, MapData] = load_maps(data_dir)
        self.map_ids: list[str] = sorted(self.maps.keys())
        # 采用官方联机终极模拟数值（mode_multi_abyss）+ 全部飞行/地面敌人波次
        self.waves = WaveCatalog(data_dir, difficulty_mode="mode_multi_abyss")
        self.strategies: list[str] = [s[0] for s in V5_PASSIVE_STRATEGIES]

    def shop_equip_pool(self, tier: int) -> list[EquipmentSpec]:
        """返回指定等阶可入店/可随机发放的装备池（剔除 goldenOnly / shopExcluded，不足时向下阶回退）。"""
        t_clamped = max(1, min(6, int(tier)))
        for t in range(t_clamped, 0, -1):
            pool = self.shop_eq_by_tier.get(t)
            if pool:
                return pool
        for t in range(t_clamped, 0, -1):
            pool = self.eq_by_tier.get(t)
            if pool:
                return pool
        return list(self.equipments.values())


# V5 观测向量维度（严格结构化切片，专供 Entity Transformer 编码器 + 残差融合头使用）：
#   0..16   (16): 全局经济/阶段
#  16..26   (10): 10 核心阵营 Ban 标志位
#  26..52   (26): 26 盟约激活人数进度
#  52..78   (26): 26 盟约当前叠层
#  78..90   (12): 阵容摘要
#  90..174  (84): 商店 6 卡实体 (6 * 14)
# 174..234  (60): 整备区 10 槽实体 (10 * 6)
# 234..265  (31): 地图/4种特殊地形/飞行与波次预告/装备区/站位战果反馈
# 265..335  (70): V5 策略系统 = 选策略阶段标志(1) + 当前策略One-Hot(15) + 3个候选策略实体(3 * 18)
# V6 完整实体语义观测维度（摘掉眼罩版，总计 879 维）：
#   16(全局) + 10(禁选核心) + 26(盟约人数) + 26(26盟约叠层,上限999) + 12(阵容摘要)
#   + 6*48(商店6卡全语义: 14基础+8职业经济+10核心+16次要)
#   + 10*40(整备区10卡全语义: 6基础+8职业经济+10核心+16次要)
#   + 31(地图/4特殊地形/飞行波次/装备区/站位反馈)
#   + 1(是否选策略) + 15(当前策略One-Hot) + 3*(15+3)(3候选策略实体) = 879
SHOP_OBS_OFFSET = 16 + NUM_CORE_COVS + 2 * NUM_ALL_COVS + 12
OBS_DIM = (
    SHOP_OBS_OFFSET
    + SHOP_SLOTS * SHOP_FEAT_DIM
    + BENCH_CAPACITY * BENCH_FEAT_DIM
    + 31
    + 1
    + NUM_STRATEGIES
    + NUM_STRAT_CANDIDATES * (NUM_STRATEGIES + 3)
)

# V7 逐格选位全景观测维度（1227 维 = V6 879 维 + 当前待部署干员 12 维 + 7x4 棋盘 28 格 * 12 维）
V7_OBS_DIM = OBS_DIM + PLACE_UNIT_FEAT_DIM + BOARD_TILE_COUNT * TILE_FEAT_DIM

# V8 全实体完整观测维度（2119 维 = V7 1227 + 全局V311/附加盟约Ban 20 + 商店装备词条 6*12 + 场上10干员 10*44 + 背包5装 5*16 + 棋盘占格扩展 28*10）
V8_OBS_DIM = (
    V7_OBS_DIM
    + V8_CTX_DIM
    + SHOP_SLOTS * V8_SHOP_EXTRA_DIM
    + V8_BOARD_SLOTS * V8_BOARD_FEAT_DIM
    + V8_BAG_SLOTS * V8_BAG_FEAT_DIM
    + BOARD_TILE_COUNT * V8_TILE_EXTRA_DIM
)


def generalist_observations(obs: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """通才部署时未指定专精阵营。仅清空 V8 商店的 is_focus_new，保留教师原始输入。"""
    result = obs.copy() if copy else obs
    if result.shape[-1] == V8_OBS_DIM:
        start = V7_OBS_DIM + V8_CTX_DIM + 1
        # 同一位置在装备卡上表示攻击速度，只有干员卡携带专精标志。
        for slot in range(SHOP_SLOTS):
            is_op = result[..., SHOP_OBS_OFFSET + slot * SHOP_FEAT_DIM + 1] > 0
            field = start + slot * V8_SHOP_EXTRA_DIM
            result[..., field] = np.where(is_op, 0., result[..., field])
    elif result.shape[-1] != V7_OBS_DIM:
        raise ValueError(f"未知的蒸馏观测维度 {result.shape[-1]}")
    return result


# V6.5 奖励重塑常量：彻底消除「助力」杂牌叠层刷分，鼓励健康阶梯上本与核心大核构筑
HEALTHY_UPGRADE_REWARDS: dict[int, float] = {2: 0.40, 3: 0.55, 4: 0.70, 5: 0.80, 6: 0.90}
ZERO_REWARD_COVENANTS: frozenset[str] = frozenset({"助力"})
FACTION_ALIASES: dict[str, str] = {
    "ursus": "乌萨斯",
    "big_ursus": "乌萨斯",
    "ursus_v7_grid": "乌萨斯",
    "sargon": "萨尔贡",
    "big_sargon": "萨尔贡",
    "sargon_v7_grid": "萨尔贡",
    "iberia": "伊比利亚",
    "big_iberia": "伊比利亚",
    "iberia_v7_grid": "伊比利亚",
    "victoria": "维多利亚",
    "big_victoria": "维多利亚",
    "victoria_v7_grid": "维多利亚",
    "siracusa": "叙拉古",
    "big_siracusa": "叙拉古",
    "siracusa_v7_grid": "叙拉古",
    "kjerag": "谢拉格",
    "big_kjerag": "谢拉格",
    "kjerag_v7_grid": "谢拉格",
    "yan": "炎",
    "big_yan": "炎",
    "yan_bison": "炎",
    "yan_v7_grid": "炎",
    "leithanien": "莱塔尼亚",
    "big_leithanien": "莱塔尼亚",
    "leithanien_v7_grid": "莱塔尼亚",
    "kazimierz": "卡西米尔",
    "big_kazimierz": "卡西米尔",
    "kazimierz_v7_grid": "卡西米尔",
    "aegir": "阿戈尔",
    "big_aegir": "阿戈尔",
    "aegir_v7_grid": "阿戈尔",
}


def normalize_faction_name(name: str | None) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    raw = name.strip()
    return FACTION_ALIASES.get(raw.lower(), raw)


class StrongholdRLEnv:
    """《卫戍协议：盟约》高保真 V6.5 强化学习环境（支持全阵营通才与单阵营绝活专精训练）。"""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        seed: int | None = None,
        focus_faction: str | None = None,
        exclude_factions: tuple[str, ...] | list[str] | set[str] | None = None,
        allowed_strategies: tuple[str, ...] | list[str] | set[str] | None = None,
        stage2_focus_weight: float = 0.0,
        greedy_stack_mode: bool = False,
        enable_tile_placement: bool = False,
        force_strategy: str | None = None,
        force_strategy_prob: float = 0.0,
        upgrade_elite_gate: bool = False,
        pure_outcome_reward: bool = False,
        stack_boss_reward: bool = False,
        ethan_virtual_cov_obs: bool = False,
        enable_v8_obs: bool = False,
        boss_hp_scale: float = 1.0,
        smooth_boss_reward: bool = False,
        difficulty_mode: str = "mode_multi_abyss",
        negative_hp_penalty: bool = False,
        r14_primary_clear: bool = False,
    ):
        self.difficulty_mode: str = str(difficulty_mode or "mode_multi_abyss").strip() or "mode_multi_abyss"
        self.catalog = GameCatalog.load(data_dir, difficulty_mode=self.difficulty_mode)
        self.rng = random.Random(seed)
        self._pending_boss_scale: float | None = None
        self._episode_rng = random.Random(seed)
        self._wave_rng = random.Random(seed)
        self._combat_rng = random.Random(seed)
        self._equipment_rng = random.Random(seed)
        self.enable_v8_obs: bool = bool(enable_v8_obs)
        self.enable_tile_placement: bool = bool(enable_tile_placement or self.enable_v8_obs)
        self.obs_dim = V8_OBS_DIM if self.enable_v8_obs else (V7_OBS_DIM if self.enable_tile_placement else OBS_DIM)
        self.num_actions = V8_NUM_ACTIONS if self.enable_v8_obs else (V7_NUM_ACTIONS if self.enable_tile_placement else NUM_ACTIONS)
        self.boss_hp_scale: float = max(0.05, min(2.0, float(boss_hp_scale)))
        self.smooth_boss_reward: bool = bool(smooth_boss_reward)
        self.negative_hp_penalty: bool = bool(negative_hp_penalty)
        self.r14_primary_clear: bool = bool(r14_primary_clear)
        self._last_step_round_ended: bool = False
        self._last_step_wave_leaked: bool = False
        self._cached_dps_sig: Any = None
        self._cached_dps_val: float = 0.0
        core_set = set(self.catalog.core_covenants)
        norm_focus = normalize_faction_name(focus_faction)
        self.focus_faction: str | None = norm_focus if norm_focus in core_set else None
        self.stage2_focus_weight: float = max(0.0, float(stage2_focus_weight))
        if greedy_stack_mode and r14_primary_clear:
            raise ValueError("纯叠层模式不记录生存血量，不能同时启用 R14 真实通关")
        self.greedy_stack_mode: bool = bool(greedy_stack_mode)
        self.upgrade_elite_gate: bool = bool(upgrade_elite_gate)
        self.pure_outcome_reward: bool = bool(pure_outcome_reward)
        self.stack_boss_reward: bool = bool(stack_boss_reward)
        self.ethan_virtual_cov_obs: bool = bool(ethan_virtual_cov_obs)
        self.ep_defender_placements: int = 0
        self.ep_defender_sealed: int = 0
        self.ep_ranged_placements: int = 0
        self.ep_ranged_high: int = 0
        self.exclude_factions: set[str] = {
            nf
            for c in (exclude_factions or ())
            if (nf := normalize_faction_name(str(c))) in core_set and nf != self.focus_faction
        }
        valid_strats = [str(s).strip() for s in (allowed_strategies or ()) if str(s).strip() in STRAT_META]
        self.allowed_strategies: list[str] = list(dict.fromkeys(valid_strats)) if valid_strats else list(self.catalog.strategies)
        fs_clean = str(force_strategy).strip() if force_strategy else ""
        self.force_strategy: str | None = fs_clean if fs_clean in STRAT_META else None
        self.force_strategy_prob: float = (
            max(0.0, min(1.0, float(force_strategy_prob) if float(force_strategy_prob) > 0.0 else 1.0))
            if self.force_strategy
            else 0.0
        )

        self.map_data: MapData = self.catalog.maps[self.catalog.map_ids[0]]
        self.round_num: int = 1
        self.hp: int = 30
        self.virtual_hp: int = 30
        self.max_hp: int = 30
        self.strategy_id: str = ""
        self.in_strategy_pick: bool = True
        self.strategy_candidates: list[str] = []
        self.money: int = 4
        self.level: int = 1
        self.upgrade_cost: int = BASE_UPGRADE_COSTS[1]
        self.refresh_cost: int = 1
        self.free_refreshes: int = 0
        self.frozen: bool = False
        self.freeze_toggles_this_shop: int = 0
        self.refreshes_this_round: int = 0
        self.paid_refreshes_this_round: int = 0
        self.steps_this_round: int = 0

        # V5 被动策略运行时状态追踪
        self._victoria_buys: int = 0
        self._sargon_buys: int = 0
        self._sargon_discount_level: int = 0
        self._kjerag_discounted_this_round: bool = False
        self._mlynar_gold_this_round: int = 0
        self._siracusa_refunded_this_round: bool = False
        self._bonus_used_this_round: bool = False
        self._pending_promo_tiers: list[int] = []
        self._lmlee_banked_gold: int = 0
        self._pending_sell_gold: int = 0
        self._victoria_hammers_given: int = 0
        self._kjerag_ices_given: int = 0
        self._foresight_gold_given: int = 0
        self._foresight_discount: int = 0
        self._miracle_100_unlocked: bool = False
        self._doll_per_round_gold: int = 0
        self.closeout_cost: int = CLOSEOUT_BASE_COST
        self._closeout_used_this_round: bool = False
        self._closeout_uses_this_round: int = 0
        self._ops_acquired_this_round: int = 0
        self._aurora_acquire_step: int = 0
        self._matterhorn_acquire_step: int = 0
        self._aosta_acquire_step: int = 0
        self._gnosis_special_refreshes: list[int] = []

        self.banned_core: set[str] = set()
        self.banned_add: set[str] = set()
        self.selected_diy_ops: list[OperatorSpec] = []
        self.allowed_ops_by_tier: dict[int, list[OperatorSpec]] = {}
        self.card_pool: dict[str, int] = {}

        self.board: list[UnitInst] = []
        self.bench: list[UnitInst] = []
        self.equip_bag: list[EquipInst] = []  # 第 4 行 5 格装备区
        self.shop: list[ShopCard] = []
        self._saved_shop_before_promo: list[ShopCard] | None = None
        self.layers: dict[str, int] = {}

        self.current_spawns: tuple[EnemySpawn, ...] = ()
        self.current_preview: WavePreview = WavePreview(0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
        self.last_placement: PlacementSummary = PlacementSummary((), 0.0, 0, 0, 0)
        self.last_combat: CombatResult = CombatResult(0, 0, 0, 0, 0, 0.0)

        self.total_elites_merged: int = 0
        self.total_equip_merged: int = 0
        self.total_gold_wasted: int = 0
        self.total_frozen_exempt_gold: int = 0
        self.total_frozen_exempt_rounds: int = 0
        self.total_leaks: int = 0
        self.total_ranged_deaths: int = 0
        self.total_hp_damage_taken: int = 0
        self.would_have_died: bool = False
        self.died_by_r14: bool = False
        self.real_r14_cleared: bool = False
        self.r14_boss_cleared: bool = False
        self.r15_boss_cleared: bool = False
        self.r14_boss_dmg_ratio: float = 0.0
        self.r15_boss_dmg_ratio: float = 0.0
        self.total_ethan_flips: int = 0
        self.total_ethan_focus_hits: int = 0
        self._peak_cov_stages: dict[str, int] = {}
        self._deploy_cap: int = BASE_DEPLOY_CAP
        self.in_placement_phase: bool = False
        self._pending_place_units: list[CombatUnitSpec] = []
        self._placed_this_wave: list[PlacedUnit] = []
        self._pre_combat_ctx: dict[str, Any] | None = None
        self.done: bool = False

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if self._pending_boss_scale is not None:
            self.boss_hp_scale = self._pending_boss_scale
            self._pending_boss_scale = None
        # 按局拆分随机流。刷店和装备事件不能改变随后抽到的敌人及战斗种子。
        if seed is not None:
            self._episode_rng.seed(seed)
        else:
            seed = self._episode_rng.getrandbits(64)
        self.rng.seed(seed)
        self._wave_rng.seed(f"{seed}:waves")
        self._combat_rng.seed(f"{seed}:combat")
        self._equipment_rng.seed(f"{seed}:equipment")

        # 2.8.01 (V3_1_1) 官方 mode_multi_abyss 地图池与权重：排除 in_abyss=False 的 m01，m09/m12 权重 10，其余 7 张地图权重 50
        abyss_map_ids = [mid for mid in self.catalog.map_ids if mid not in ABYSS_EXCLUDED_MAP_IDS] or list(self.catalog.map_ids)
        map_weights = [10.0 if mid in ("m09", "m12") else 50.0 for mid in abyss_map_ids]
        picked_map_id = self.rng.choices(abyss_map_ids, weights=map_weights, k=1)[0]
        self.map_data = self.catalog.maps[picked_map_id]
        self.round_num = 1
        self.strategy_id = ""
        self.in_strategy_pick = True
        base_pool = list(self.allowed_strategies)
        if len(base_pool) < NUM_STRAT_CANDIDATES:
            for s_extra in self.catalog.strategies:
                if s_extra not in base_pool:
                    base_pool.append(s_extra)
                if len(base_pool) >= NUM_STRAT_CANDIDATES:
                    break
        if self.force_strategy and self.rng.random() < self.force_strategy_prob:
            others = [s for s in base_pool if s != self.force_strategy]
            if len(others) < NUM_STRAT_CANDIDATES - 1:
                for s_extra in self.catalog.strategies:
                    if s_extra != self.force_strategy and s_extra not in others:
                        others.append(s_extra)
            cands = [self.force_strategy] + self.rng.sample(others, k=NUM_STRAT_CANDIDATES - 1)
            self.rng.shuffle(cands)
            self.strategy_candidates = cands
        else:
            non_forced = [s for s in base_pool if s != self.force_strategy] if self.force_strategy else base_pool
            if len(non_forced) < NUM_STRAT_CANDIDATES:
                non_forced = base_pool
            self.strategy_candidates = self.rng.sample(non_forced, k=NUM_STRAT_CANDIDATES)
        self.max_hp = 26
        self.hp = self.max_hp
        self.virtual_hp = self.max_hp
        self.money = self.catalog.round_income.get(1, 4)
        self.level = 1
        self.upgrade_cost = BASE_UPGRADE_COSTS[1]
        self.refresh_cost = 1
        self.free_refreshes = 0
        self.frozen = False
        self.freeze_toggles_this_shop = 0
        self.refreshes_this_round = 0
        self.paid_refreshes_this_round = 0
        self.steps_this_round = 0

        self._victoria_buys = 0
        self._sargon_buys = 0
        self._sargon_discount_level = 0
        self._kjerag_discounted_this_round = False
        self._mlynar_gold_this_round = 0
        self._siracusa_refunded_this_round = False
        self._bonus_used_this_round = False
        self._pending_promo_tiers = []
        self._lmlee_banked_gold = 0
        self._pending_sell_gold = 0

        # V6.5 专精阵营 Ban 池控制：保持 100% 真实卡池出率与每局 5 Ban 规则，仅锁定 focus_faction 永不被 Ban！
        protected = {self.focus_faction} if self.focus_faction else set()
        forced_ban = [c for c in self.catalog.core_covenants if c in self.exclude_factions and c not in protected]
        ban_candidates = [c for c in self.catalog.core_covenants if c not in protected and c not in forced_ban]
        self.rng.shuffle(ban_candidates)
        need_more = max(0, 5 - len(forced_ban))
        self.banned_core = set(forced_ban[:5]) | set(ban_candidates[:need_more])

        # 官方 V3_1_1 对齐：核心盟约 5-Ban + 附加盟约 5-Ban（仅排除无核心盟约且全部附加盟约均被 Ban 的纯副盟约干员，不影响核心干员）
        addon_candidates = [c for c in ADDON_BAN_ELIGIBLE_COVENANTS if c in self.catalog.cov_index]
        self.rng.shuffle(addon_candidates)
        self.banned_add = set(addon_candidates[: min(ADDON_BAN_COUNT, len(addon_candidates))])
        self.selected_diy_ops: list[OperatorSpec] = []

        self.allowed_ops_by_tier = {}
        diy_candidates: list[OperatorSpec] = []
        for t in range(1, 7):
            allowed = []
            for op in self.catalog.ops_by_tier[t]:
                if op.core_covenants:
                    banned = all(c in self.banned_core for c in op.core_covenants)
                else:
                    banned = bool(op.all_covenants) and all(c in self.banned_add for c in op.all_covenants)
                if banned:
                    continue
                if op.is_diy:
                    diy_candidates.append(op)
                else:
                    allowed.append(op)
            self.allowed_ops_by_tier[t] = allowed or [op for op in self.catalog.ops_by_tier[t] if not op.is_diy] or list(self.catalog.ops_by_tier[t])

        if diy_candidates:
            picked_diys: list[OperatorSpec] = []
            for t_diy, lim_diy in DIY_LIMIT_BY_TIER.items():
                if lim_diy <= 0:
                    continue
                tier_cands = [op for op in diy_candidates if op.tier == t_diy]
                if tier_cands:
                    picked_diys.extend(self.rng.sample(tier_cands, k=min(lim_diy, len(tier_cands))))
            self.selected_diy_ops = picked_diys
            for op in self.selected_diy_ops:
                self.allowed_ops_by_tier[op.tier].append(op)

        # 初始化共享有限牌库：每种可用干员固定 25 张，按剩余份数加权抽取并在买/获/卖时严格增减
        self.card_pool = {
            op.name: CARD_POOL_COPIES_PER_OP
            for t in range(1, 7)
            for op in self.allowed_ops_by_tier[t]
        }

        self.board = []
        self.bench = []
        self.equip_bag = []
        self.shop = []
        self._saved_shop_before_promo = None
        self.layers = {c: 0 for c in self.catalog.all_covenants}
        self._victoria_hammers_given: int = 0
        self._kjerag_ices_given: int = 0
        self._foresight_gold_given: int = 0
        self._foresight_discount: int = 0
        self._miracle_100_unlocked: bool = False
        self._doll_per_round_gold: int = 0
        self.closeout_cost: int = CLOSEOUT_BASE_COST
        self._closeout_used_this_round: bool = False
        self._closeout_uses_this_round: int = 0
        self._ops_acquired_this_round: int = 0
        self._aurora_acquire_step = 0
        self._matterhorn_acquire_step = 0
        self._aosta_acquire_step = 0
        self._gnosis_special_refreshes = []
        self.total_elites_merged = 0
        self.total_equip_merged = 0
        self.total_gold_wasted = 0
        self.total_frozen_exempt_gold = 0
        self.total_frozen_exempt_rounds = 0
        self.total_leaks = 0
        self.total_ranged_deaths = 0
        self.total_hp_damage_taken = 0
        self.would_have_died = False
        self.died_by_r14 = False
        self.real_r14_cleared = False
        self.r14_boss_cleared = False
        self.r15_boss_cleared = False
        self.r14_boss_dmg_ratio = 0.0
        self.r15_boss_dmg_ratio = 0.0
        self.total_ethan_flips = 0
        self.total_ethan_focus_hits = 0
        self.ep_defender_placements = 0
        self.ep_defender_sealed = 0
        self.ep_ranged_placements = 0
        self.ep_ranged_high = 0
        self._peak_cov_stages = {}
        self._deploy_cap = BASE_DEPLOY_CAP
        self.in_placement_phase = False
        self._pending_place_units = []
        self._placed_this_wave = []
        self._pre_combat_ctx = None
        self.done = False
        self._last_step_round_ended = False
        self._last_step_wave_leaked = False
        self._cached_dps_sig = None

        self._roll_shop(allow_equip=True)
        self.current_spawns, self.current_preview = self.catalog.waves.sample_wave(1, self._wave_rng, boss_hp_scale=self.boss_hp_scale)
        self.last_placement = PlacementSummary((), 0.0, 0, 0, 0)
        self.last_combat = CombatResult(0, 0, 0, 0, 0, 0.0)
        return self.get_obs(), self._build_info()

    def set_boss_hp_scale(self, scale: float) -> None:
        """已开打的局保留原倍率，下一局才应用新课程。"""
        value = max(0.05, min(2.0, float(scale)))
        if self.done or (self.in_strategy_pick and self.round_num == 1):
            self.boss_hp_scale = value
            self._pending_boss_scale = None
        else:
            self._pending_boss_scale = value

    def build_combat_kwargs(self) -> dict[str, Any]:
        """组装与 _finalize_round_after_placement 完全一致的 simulate_wave_combat 战斗参数，供前瞻摆位搜索复用。"""
        counts = self._covenant_counts()
        active_map = dict(self._active_covenants(counts))
        kjerag_st = active_map.get("谢拉格", 0)
        sarg_st = active_map.get("萨尔贡", 0)
        kaz_st = active_map.get("卡西米尔", 0)
        lei_st = active_map.get("莱塔尼亚", 0)
        aeg_st = active_map.get("阿戈尔", 0)
        yan_st = active_map.get("炎", 0)
        sir_st = active_map.get("叙拉古", 0)
        ibe_st = active_map.get("伊比利亚", 0)
        arc_st = active_map.get("奥术", 0)
        uny_st = active_map.get("不屈", 0)
        kaz_bench_src = [
            u for u in self.bench
            if ("卡西米尔" in u.effective_covenants() or "突袭" in u.effective_covenants())
        ]
        kaz_bench = self._build_buffed_combat_units(source_units=kaz_bench_src) if (kaz_st >= 2 and kaz_bench_src) else []
        summon_sg = (kjerag_st >= 2) and (self.strategy_id == "band_kjerag2")
        return {
            "team_atk_mult": 1.0,
            "team_hp_mult": 1.0,
            "team_aspd_add": 0.0,
            "kjerag_layers": min(999, self.layers.get("谢拉格", 0)) if kjerag_st >= 1 else 0,
            "summon_snow_giant": summon_sg,
            "chill_wind_interval": 25.0 if (kjerag_st >= 2 and not summon_sg) else 0.0,
            "sargon_layers": min(999, self.layers.get("萨尔贡", 0)) if sarg_st >= 1 else 0,
            "sargon_stage": sarg_st,
            "sargon_6_mode": "band_sargon" if (self.strategy_id == "band_sargon" and sarg_st >= 2) else "quicksand",
            "band_sargon_6": (self.strategy_id == "band_sargon" and sarg_st >= 2),
            "kazimierz_layers": min(999, self.layers.get("卡西米尔", 0)) if kaz_st >= 1 else 0,
            "kazimierz_stage": kaz_st,
            "kazimierz_bench_reserves": kaz_bench,
            "leithanien_layers": min(999, self.layers.get("莱塔尼亚", 0)) if lei_st >= 1 else 0,
            "leithanien_stage": lei_st,
            "aegir_layers": min(999, self.layers.get("阿戈尔", 0)) if aeg_st >= 1 else 0,
            "aegir_stage": aeg_st,
            "yan_layers": min(999, self.layers.get("炎", 0)) if yan_st >= 1 else 0,
            "yan_stage": yan_st,
            "siracusa_layers": min(999, self.layers.get("叙拉古", 0)) if sir_st >= 1 else 0,
            "siracusa_stage": sir_st,
            "band_siracusa_6": (self.strategy_id == "band_siracusa" and sir_st >= 2),
            "iberia_layers": min(999, self.layers.get("伊比利亚", 0)) if ibe_st >= 1 else 0,
            "iberia_stage": ibe_st,
            "arcane_layers": min(999, self.layers.get("奥术", 0)) if arc_st >= 1 else 0,
            "arcane_stage": arc_st,
            "unyielding_stage": uny_st,
            "raid_active": ("突袭" in active_map),
        }

    @property
    def deploy_cap(self) -> int:
        return self._deploy_cap

    @property
    def in_promo_shop(self) -> bool:
        return self._saved_shop_before_promo is not None

    def _all_units(self) -> list[UnitInst]:
        return self.board + self.bench

    def _count_non_elite(self, name: str) -> int:
        return sum(1 for u in self._all_units() if u.spec.name == name and not u.elite)

    def _pool_remaining(self, op_name: str, reserved: dict[str, int] | None = None) -> int:
        """返回干员在共享有限牌库中的当前可抽份数（扣除本轮商店已展示占位 reserved）。"""
        rem = self.card_pool.get(op_name, CARD_POOL_COPIES_PER_OP)
        if reserved:
            rem -= reserved.get(op_name, 0)
        return max(0, rem)

    def _take_from_pool(self, op_name: str, count: int = 1) -> None:
        if op_name in self.card_pool:
            self.card_pool[op_name] = max(0, self.card_pool[op_name] - count)

    def _return_to_pool(self, op_name: str, count: int = 1) -> None:
        if op_name in self.card_pool:
            self.card_pool[op_name] = min(CARD_POOL_COPIES_PER_OP, self.card_pool[op_name] + count)

    def _weighted_draw_op(
        self,
        candidates: list[OperatorSpec],
        reserved: dict[str, int] | None = None,
        *,
        fallback_uniform: bool = True,
    ) -> OperatorSpec | None:
        """按有限牌库剩余份数加权抽取 1 名干员；剩余为 0 的干员不会抽中，仅当全部候选用尽时按 fallback_uniform 兜底。"""
        if not candidates:
            return None
        weights = [self._pool_remaining(o.name, reserved) for o in candidates]
        if sum(weights) > 0:
            picked = self.rng.choices(candidates, weights=weights, k=1)[0]
            if reserved is not None:
                reserved[picked.name] = reserved.get(picked.name, 0) + 1
            return picked
        if fallback_uniform:
            picked = self.rng.choice(candidates)
            if reserved is not None:
                reserved[picked.name] = reserved.get(picked.name, 0) + 1
            return picked
        return None

    def _weighted_sample_distinct_ops(
        self,
        candidates: list[OperatorSpec],
        k: int,
        reserved: dict[str, int] | None = None,
    ) -> list[OperatorSpec]:
        """按有限牌库剩余份数无放回抽取至多 k 名不同干员（用于晋升/吉星三选一与寻呼模块）。"""
        if not candidates or k <= 0:
            return []
        rem_cands = list(candidates)
        picked_list: list[OperatorSpec] = []
        for _ in range(min(k, len(rem_cands))):
            ws = [self._pool_remaining(o.name, reserved) for o in rem_cands]
            if sum(ws) > 0:
                chosen = self.rng.choices(rem_cands, weights=ws, k=1)[0]
            else:
                chosen = self.rng.choice(rem_cands)
            picked_list.append(chosen)
            rem_cands.remove(chosen)
            if reserved is not None:
                reserved[chosen.name] = reserved.get(chosen.name, 0) + 1
        return picked_list

    def _sample_shop_card(self, slot: int, *, is_equip: bool, reserved: dict[str, int] | None = None) -> ShopCard:
        """按当前调度本数权重与共享有限牌库剩余份数抽取单张商店干员卡或装备卡（采用 V3_1_1 独立装备定价与 shop_excluded 过滤）。"""
        weights = SHOP_TIER_WEIGHTS[self.level]
        tiers = [t for t, _ in weights]
        probs = [p for _, p in weights]
        if is_equip:
            eq_t = min(self.level, self._equipment_rng.choices(tiers, weights=probs, k=1)[0])
            eq_pool = self.catalog.shop_equip_pool(eq_t)
            eq = self._equipment_rng.choice(eq_pool)
            return ShopCard(slot=slot, kind="equipment", name=eq.name, tier=eq.tier, price=get_equipment_price(eq), eq_spec=eq)
        # 仅在仍有剩余份数的等阶中按本数概率抽阶；若全部等阶耗尽再安全退回均匀兜底防崩溃
        avail_tiers: list[int] = []
        avail_probs: list[float] = []
        for t_i, p_i in weights:
            pool_i = self.allowed_ops_by_tier.get(t_i, ())
            if any(self._pool_remaining(o.name, reserved) > 0 for o in pool_i):
                avail_tiers.append(t_i)
                avail_probs.append(p_i)
        if avail_tiers:
            op_t = self.rng.choices(avail_tiers, weights=avail_probs, k=1)[0]
            op = self._weighted_draw_op(self.allowed_ops_by_tier[op_t], reserved=reserved, fallback_uniform=True)
        else:
            op_t = self.rng.choices(tiers, weights=probs, k=1)[0]
            op = self.rng.choice(self.allowed_ops_by_tier[op_t])
        assert op is not None
        op_price = 1 if op.name in SPECIAL_ONE_GOLD_OPS else OP_PRICE_BY_TIER[op.tier]
        return ShopCard(slot=slot, kind="operator", name=op.name, tier=op.tier, price=op_price, op_spec=op)

    def _roll_shop(self, allow_equip: bool = True) -> None:
        self.shop = []
        open_slots = SHOP_SLOTS_BY_LEVEL.get(self.level, SHOP_SLOTS)
        has_eq_slot = bool(allow_equip and open_slots >= 2)
        chess_slots = (open_slots - 1) if has_eq_slot else open_slots
        reserved_ops: dict[str, int] = {}

        for slot in range(SHOP_SLOTS):
            if slot >= open_slots:
                self.shop.append(ShopCard(slot=slot, kind="operator", name="", tier=1, price=99, bought=True))
                continue
            self.shop.append(self._sample_shop_card(slot, is_equip=(has_eq_slot and slot == open_slots - 1), reserved=reserved_ops))

        # 官方【奇迹】100 层永久被动：刷新/开店时至少出现 1 名等同于当前调度中心等级（本数）的干员（仅替换干员槽，不覆写固定装备槽）
        if self._miracle_100_unlocked and chess_slots > 0:
            has_cur_tier = any(
                (not c.bought) and c.kind == "operator" and c.tier == self.level
                for c in self.shop[:chess_slots]
            )
            if not has_cur_tier:
                pool_lv = self.allowed_ops_by_tier.get(self.level) or self.allowed_ops_by_tier[1]
                rep_slot = chess_slots - 1
                old_c = self.shop[rep_slot]
                if old_c.kind == "operator" and old_c.name:
                    reserved_ops[old_c.name] = max(0, reserved_ops.get(old_c.name, 0) - 1)
                op_m = self._weighted_draw_op(pool_lv, reserved=reserved_ops, fallback_uniform=True)
                assert op_m is not None
                op_price_m = 1 if op_m.name in SPECIAL_ONE_GOLD_OPS else OP_PRICE_BY_TIER[op_m.tier]
                self.shop[rep_slot] = ShopCard(
                    slot=rep_slot, kind="operator", name=op_m.name, tier=op_m.tier, price=op_price_m, op_spec=op_m
                )

        # 灵知官方 <获得时> 特殊刷新：下次刷新至少出现 1 名（精锐 2 名）谢拉格干员（仅替换干员槽，不覆写固定装备槽）
        if self._gnosis_special_refreshes and chess_slots > 0:
            min_kj = min(chess_slots, self._gnosis_special_refreshes.pop(0))
            kj_pool = [
                o
                for t in range(1, self.level + 1)
                for o in self.allowed_ops_by_tier.get(t, ())
                if "谢拉格" in o.all_covenants
            ] or [o for o in self.catalog.operators.values() if "谢拉格" in o.all_covenants and not o.is_diy and o.tier <= self.level]
            if kj_pool:
                cur_kj_slots = {
                    s
                    for s, c in enumerate(self.shop[:chess_slots])
                    if (not c.bought) and c.kind == "operator" and c.op_spec is not None and "谢拉格" in c.op_spec.all_covenants
                }
                need_kj = max(0, min_kj - len(cur_kj_slots))
                if need_kj > 0:
                    cand_slots = [s for s in range(chess_slots) if s not in cur_kj_slots]
                    for rep_s in cand_slots[:need_kj]:
                        old_k = self.shop[rep_s]
                        if old_k.kind == "operator" and old_k.name:
                            reserved_ops[old_k.name] = max(0, reserved_ops.get(old_k.name, 0) - 1)
                        op_k = self._weighted_draw_op(kj_pool, reserved=reserved_ops, fallback_uniform=True)
                        assert op_k is not None
                        p_k = 1 if op_k.name in SPECIAL_ONE_GOLD_OPS else OP_PRICE_BY_TIER[op_k.tier]
                        self.shop[rep_s] = ShopCard(
                            slot=rep_s, kind="operator", name=op_k.name, tier=op_k.tier, price=p_k, op_spec=op_k
                        )

        self.freeze_toggles_this_shop = 0

    def _open_promo_shop(self, base_level: int | None = None, *, exact_tier: int | None = None) -> None:
        """打开 0 金三选一招募/晋升商店：常规晋升发放 min(6, level+1) 阶；exact_tier（或负整数编码如 -1/-5）用于吉星精确等阶免费三选一。"""
        if self._saved_shop_before_promo is None:
            self._saved_shop_before_promo = list(self.shop)
        if exact_tier is not None:
            promo_tier = max(1, min(6, int(exact_tier)))
        elif base_level is not None and int(base_level) < 0:
            promo_tier = max(1, min(6, -int(base_level)))
        else:
            lvl = self.level if base_level is None else int(base_level)
            promo_tier = min(6, max(2, lvl + 1))
        pool = self.allowed_ops_by_tier.get(promo_tier) or []
        if not pool or not any(self._pool_remaining(o.name) > 0 for o in pool):
            for fallback_t in range(promo_tier - 1, 0, -1):
                cand = self.allowed_ops_by_tier.get(fallback_t) or []
                if cand and any(self._pool_remaining(o.name) > 0 for o in cand):
                    pool = cand
                    break
            if not pool:
                pool = self.allowed_ops_by_tier.get(promo_tier) or self.allowed_ops_by_tier[1]
        picks = self._weighted_sample_distinct_ops(pool, 3)
        while len(picks) < 3 and pool:
            picks.append(self._weighted_draw_op(pool, fallback_uniform=True) or self.rng.choice(pool))
        new_shop: list[ShopCard] = []
        for s in range(SHOP_SLOTS):
            if s < 3:
                new_shop.append(ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True))
            else:
                op = picks[s - 3]
                new_shop.append(ShopCard(slot=s, kind="operator", name=op.name, tier=op.tier, price=0, op_spec=op))
        self.shop = new_shop

    def _covenant_counts(self, units: list[UnitInst] | None = None) -> dict[str, int]:
        """严格按官方规则统计各盟约有效人数（含转职纹章装备赋予盟约，远见/奇迹/投资人整备区也计入，绝技按精锐人数计，调和为核心盟约+1）。"""
        src = self.board if units is None else units
        seen_names: set[str] = set()
        counts: dict[str, int] = {}
        elite_on_board = 0
        for u in src:
            if u.elite:
                elite_on_board += 1
            if u.spec.name in seen_names:
                continue
            seen_names.add(u.spec.name)
            for cov in u.effective_covenants():
                counts[cov] = counts.get(cov, 0) + 1

        # 远见 / 奇迹 / 投资人：整备区干员也可用于激活盟约
        if units is None and self.bench:
            for u in self.bench:
                if u.spec.name in seen_names:
                    continue
                for cov in u.effective_covenants():
                    if cov in BENCH_ACTIVE_COVENANTS:
                        counts[cov] = counts.get(cov, 0) + 1
                seen_names.add(u.spec.name)

        # 绝技：场上所有精锐干员均可激活（2人/5人）
        if elite_on_board > 0:
            counts["绝技"] = elite_on_board

        # 调和：激活时使场上已有至少 1 人的核心盟约激活人数 +1
        if counts.get("调和", 0) >= 1:
            for cov in self.catalog.core_covenants:
                if counts.get(cov, 0) >= 1:
                    counts[cov] += 1

        return counts

    def _active_covenants(self, counts: dict[str, int]) -> list[tuple[str, int]]:
        """严格按官方条件判定各盟约激活档位（独行严格恰好1人，核心3/6，精准等2/3，绝技2/5）。"""
        active: list[tuple[str, int]] = []
        core_set = set(self.catalog.core_covenants)
        for cov, cnt in counts.items():
            if cnt <= 0:
                continue
            if cov == "独行":
                if cnt == 1:
                    active.append((cov, 1))
            elif cov == "绝技":
                if cnt >= 5:
                    active.append((cov, 2))
                elif cnt >= 2:
                    active.append((cov, 1))
            elif cov in core_set:
                if cnt >= 6:
                    active.append((cov, 2))
                elif cnt >= 3:
                    active.append((cov, 1))
            elif cov in STAGE2_THREE_UNIT_COVENANTS:
                if cnt >= 3:
                    active.append((cov, 2))
                elif cnt >= 2:
                    active.append((cov, 1))
            else:
                th = self.catalog.cov_threshold.get(cov, 2)
                if cnt >= th:
                    active.append((cov, 1))
        return active

    def _covenant_stage2_threshold(self, cov: str) -> int | None:
        """返回盟约真实 2 档人数门槛（核心 6 / 精准等 3 / 绝技 5 / 独行与单档附加盟约无 2 档返回 None）。"""
        if cov in self.catalog.core_covenants:
            return 6
        if cov in STAGE2_THREE_UNIT_COVENANTS:
            return 3
        if cov == "绝技":
            return 5
        return None

    def _can_equip_combine_in_place(self, eq: EquipmentSpec) -> bool:
        """统一判定装备在满包时是否可不占新格原地合成（含天马之盔+天马之枪组合天马之耀，并同步检查背包与已穿戴同名普通装）。"""
        if eq.name in ("天马之盔", "天马之枪") and "天马之耀" in self.catalog.equipments:
            partner = "天马之枪" if eq.name == "天马之盔" else "天马之盔"
            if any(e.spec.name == partner for e in self.equip_bag):
                return True
            if any(w.spec.name == partner for u in self._all_units() for w in u.equips):
                return True
        if eq.name in NON_ELITE_EQUIPS:
            return False
        if any(e.spec.name == eq.name and not e.elite for e in self.equip_bag):
            return True
        return any(w.spec.name == eq.name and not w.elite for u in self._all_units() for w in u.equips)

    def _return_equip_to_bag(self, eq_inst: EquipInst) -> bool:
        """
        将干员三合一卸载或售出退回的装备放回第 4 行装备区，并严格执行自动合成检查：
          1. 天马之盔 + 天马之枪 -> 天马之耀；
          2. 同名普通装备（排除 NON_ELITE_EQUIPS）与背包或已穿戴同名普通装自动二合一升精锐；
          3. 否则若装备区未满则入包。返回 True 表示已存入或成功原地合成，False 表示装备区已满无法放入。
        """
        eq = eq_inst.spec
        if eq.name in ("天马之盔", "天马之枪") and "天马之耀" in self.catalog.equipments:
            partner_name = "天马之枪" if eq.name == "天马之盔" else "天马之盔"
            glory_spec = self.catalog.equipments["天马之耀"]
            for bi_p, existing_p in enumerate(self.equip_bag):
                if existing_p.spec.name == partner_name:
                    self.equip_bag[bi_p] = EquipInst(spec=glory_spec, elite=False)
                    self.total_equip_merged += 1
                    return True
            for u_p in self._all_units():
                for ei_p, worn_p in enumerate(u_p.equips):
                    if worn_p.spec.name == partner_name:
                        u_p.equips[ei_p] = EquipInst(spec=glory_spec, elite=False)
                        self.total_equip_merged += 1
                        return True
        if (not eq_inst.elite) and eq.name not in NON_ELITE_EQUIPS:
            for existing in self.equip_bag:
                if existing.spec.name == eq.name and not existing.elite:
                    existing.elite = True
                    self.total_equip_merged += 1
                    return True
            for u_eq in self._all_units():
                for worn_eq in u_eq.equips:
                    if worn_eq.spec.name == eq.name and not worn_eq.elite:
                        worn_eq.elite = True
                        self.total_equip_merged += 1
                        return True
        if len(self.equip_bag) < EQUIP_BAG_CAPACITY:
            self.equip_bag.append(eq_inst)
            return True
        return False

    def _apply_stack_rules(self, trigger: str, units: list[UnitInst], active_set: set[str], mult_override: int = 1) -> int:
        """严格按干员真实特质原文给指定的可叠层盟约叠加层数（绝不给独行/绝技/调和/协防叠层！）。"""
        gained = 0
        active_stackable = [c for c in active_set if c not in NON_STACKABLE_COVENANTS]
        core_set = set(self.catalog.core_covenants)
        board_ids = {id(u) for u in self.board}
        # T5 阿米娅战斗增幅：身前一格干员在战斗中叠层时额外 +2（精锐 +4）
        amiya_bonus = 0
        if trigger == "combat":
            for bu in self.board:
                if bu.spec.name == "阿米娅":
                    amiya_bonus = max(amiya_bonus, 4 if bu.elite else 2)
        amiya_used = False

        for u in units:
            on_board = id(u) in board_ids
            # 初雪/圣聆初雪、萨尔贡、卡西米尔(含锏)、莱塔尼亚、阿戈尔、炎(余/烛煌)、叙拉古(伺夜/荒芜拉普兰德)与伊比利亚(流明)战斗叠层干员均在物理战斗结束后按真实爆发/击倒/存活数精准结算！
            if trigger == "combat" and u.spec.name in (
                "初雪", "圣聆初雪",
                "艾丝黛尔", "泡泡", "鸿雪", "森蚺", "佩佩",
                "野鬃", "砾", "瑕光", "耀骑士临光", "锏",
                "地灵", "黑键", "纯烬艾雅法拉",
                "安哲拉", "斯卡蒂", "浊心斯卡蒂",
                "余", "烛煌",
                "伺夜", "荒芜拉普兰德",
                "流明",
            ):
                continue
            rules = u.spec.e_stack_rules if u.elite else u.spec.n_stack_rules
            for r_trig, targets, amt, bench_ok in rules:
                if r_trig != trigger:
                    continue
                if trigger != "acquire" and (not on_board) and (not bench_ok):
                    continue
                # 2.8.01 角峰官方原文：<获得时>【谢拉格】层数+1（每次触发后升级，至多叠加8层）
                if u.spec.name == "角峰" and r_trig == "acquire":
                    for _ in range(mult_override):
                        step_add = min(8, 1 + self._matterhorn_acquire_step)
                        self._matterhorn_acquire_step += 1
                        self.layers["谢拉格"] = self.layers.get("谢拉格", 0) + step_add
                        gained += step_add
                    continue
                # 旅骨官方原文：<休整期结束时>使自身及身前一格干员已激活的盟约叠加等同于其售出价格1x/2x的层数
                if u.spec.name == "旅骨" and r_trig == "rest":
                    sell_mult_lg = 2 if u.elite else 1
                    front_ally: UnitInst | None = None
                    if self.last_placement.placed:
                        lg_p = next((p_l for p_l in self.last_placement.placed if p_l.unit.name == "旅骨"), None)
                        if lg_p is not None:
                            fc_lg = front_cell_of(lg_p.col, lg_p.row, lg_p.facing)
                            fp_lg = next((p_f for p_f in self.last_placement.placed if (p_f.col, p_f.row) == fc_lg), None)
                            if fp_lg is not None:
                                front_ally = next((bu_f for bu_f in self.board if bu_f.spec.name == fp_lg.unit.name and bu_f is not u), None)
                    if front_ally is None:
                        other_b = [bu_f for bu_f in self.board if bu_f is not u]
                        if other_b:
                            front_ally = max(other_b, key=lambda x: (x.sell_value(), x.elite, x.spec.tier))
                    for tgt_u in ([u, front_ally] if front_ally is not None else [u]):
                        add_lg = tgt_u.sell_value() * sell_mult_lg * mult_override
                        if add_lg <= 0:
                            continue
                        for c_lg in tgt_u.effective_covenants():
                            if c_lg in active_set and c_lg not in NON_STACKABLE_COVENANTS:
                                self.layers[c_lg] = self.layers.get(c_lg, 0) + add_lg
                                gained += add_lg
                    continue
                # 炎/维多利亚/叙拉古/伊比利亚/焰尾真实动态叠层还原：
                if u.spec.name == "风絮" and r_trig == "rest":
                    per_op = 4 if u.elite else 2
                    cap_op = 32 if u.elite else 16
                    base_amt = min(cap_op, self._ops_acquired_this_round * per_op)
                elif u.spec.name == "夕" and r_trig == "rest":
                    per_op = 4 if u.elite else 2
                    cap_op = 48 if u.elite else 24
                    base_amt = min(cap_op, self._ops_acquired_this_round * per_op)
                elif u.spec.name in ("矩", "截云") and r_trig == "acquire":
                    base_amt = self.level * (2 if u.elite else 1)
                elif u.spec.name == "焰尾" and r_trig == "rest":
                    # 2.8.01 焰尾：整备区每有一名干员，【卡西米尔】+2/+4，【迅捷】+1/+2
                    if targets == ("卡西米尔",):
                        base_amt = len(self.bench) * (4 if u.elite else 2)
                    else:
                        base_amt = len(self.bench) * (2 if u.elite else 1)
                elif u.spec.name == "涤火杰西卡" and r_trig == "rest":
                    # 涤火杰西卡：场上每有一名携带装备的干员，使已激活的【维多利亚】【坚守】层数 +2/+4
                    eq_board_cnt = sum(1 for bu_e in self.board if bu_e.equips)
                    base_amt = eq_board_cnt * (4 if u.elite else 2)
                elif u.spec.name == "维娜·维多利亚" and r_trig == "rest":
                    # 维娜·维多利亚：场上每有一名不同阶的【维多利亚】干员，使已激活的【维多利亚】【奇迹】层数 +2/+4
                    vic_tiers = {bu_v.spec.tier for bu_v in self.board if "维多利亚" in bu_v.effective_covenants()}
                    base_amt = len(vic_tiers) * (4 if u.elite else 2)
                elif u.spec.name == "安洁莉娜" and r_trig == "rest":
                    # 安洁莉娜：本回合每刷新1次，叙拉古+2/+4(上限8/16)，奇迹+1/+2(上限4/8)
                    if targets == ("叙拉古",):
                        base_amt = min(16 if u.elite else 8, self.refreshes_this_round * (4 if u.elite else 2))
                    else:
                        base_amt = min(8 if u.elite else 4, self.refreshes_this_round * (2 if u.elite else 1))
                elif u.spec.name == "棘刺" and r_trig == "rest":
                    # 2.8.01 棘刺：等同于场上所有干员售出价格1x/2x的【伊比利亚】【奥术】层数（上限16/32）
                    board_sell_sum = sum(bu_s.sell_value() for bu_s in self.board)
                    base_amt = min(32 if u.elite else 16, board_sell_sum * (2 if u.elite else 1))
                else:
                    base_amt = amt
                if base_amt <= 0:
                    continue
                add = base_amt * mult_override
                if amiya_bonus > 0 and (not amiya_used) and u.spec.name != "阿米娅" and on_board:
                    add += amiya_bonus
                    amiya_used = True
                if targets == ("__MAX__",):
                    if active_stackable:
                        best_c = max(active_stackable, key=lambda c: (self.layers.get(c, 0), 1 if c in core_set else 0))
                        self.layers[best_c] = self.layers.get(best_c, 0) + add
                        gained += add
                elif targets == ("__AUX__",):
                    for c in active_stackable:
                        if c not in core_set:
                            self.layers[c] = self.layers.get(c, 0) + add
                            gained += add
                elif targets == ("__CORES__",):
                    for c in active_stackable:
                        if c in core_set:
                            self.layers[c] = self.layers.get(c, 0) + add
                            gained += add
                elif targets == ("__SELF_ALL__",):
                    # 2.8.01 忍冬/哈洛德/锏：自身所属盟约层数+X（无需激活盟约）
                    for c in u.effective_covenants():
                        if c not in NON_STACKABLE_COVENANTS:
                            self.layers[c] = self.layers.get(c, 0) + add
                            gained += add
                elif targets == ("__SELF__",):
                    for c in u.effective_covenants():
                        if c in active_set and c not in NON_STACKABLE_COVENANTS:
                            self.layers[c] = self.layers.get(c, 0) + add
                            gained += add
                else:
                    for c in targets:
                        if c in NON_STACKABLE_COVENANTS:
                            continue
                        if trigger == "acquire" or c in active_set:
                            self.layers[c] = self.layers.get(c, 0) + add
                            gained += add
        return gained

    def _build_buffed_combat_units(self, source_units: list[UnitInst] | None = None) -> list[CombatUnitSpec]:
        """
        100% 依据官方 covenant_effects.json 逐干员独立结算 26 个盟约真实效果与策略加成！
          - 每个阵营盟约（炎/维多利亚/莱塔尼亚/卡西米尔/乌萨斯/萨尔贡/谢拉格/阿戈尔/叙拉古/伊比利亚）
            只加成属于该盟约（或持有【调和】）的干员，绝不让全队白嫖低费小羁绊层数！
          - 【独行】仅加成唯一独行干员本人 +60% 攻血；【助力】只加全队防御与叠层速度，不加攻击！
          - 传入 source_units 时可复用完全一致的盟约/光环/装备面板构建整备区卡西米尔替补干员！
        """
        counts = self._covenant_counts()
        active_map = dict(self._active_covenants(counts))
        core_set = set(self.catalog.core_covenants)
        active_cores = {c for c in active_map if c in core_set}

        # 提前预计算「多功能补剂」为各已激活盟约提供的战斗临时层数（普通+12，精锐+24）与凛御银灰/佩佩/缇缇常驻光环，确保团队与单体全部战斗盟约均吃到临时层！
        temp_layers_by_cov: dict[str, int] = {}
        sa_def_flat = 0.0
        sa_regen_pct = 0.0
        pepe_guard_atk_pct = 0.0
        titi_sargon_aspd = 0.0
        board_special_hammers: set[str] = set()
        has_elite_lappland_alt = False
        shu_team_atk = 0.0
        shu_team_aspd = 0.0
        yu_firewall_elem = 0.0
        skadi_inspire_atk = 0.0
        skadi_inspire_regen = 0.0
        board_cov_sets: list[set[str]] = []
        for bu in self.board:
            if bu.spec.name == "凛御银灰":
                # 凛御银灰天赋：所有谢拉格干员 +60/+80 防御与 1.5%/2% 每秒回血，在场 15 秒后翻倍
                sa_def_flat = max(sa_def_flat, 135.0 if bu.elite else 105.0)
                sa_regen_pct = max(sa_regen_pct, 0.032 if bu.elite else 0.025)
            elif bu.spec.name == "佩佩":
                # 佩佩官方天赋：在场时所有【近卫】干员攻击力 +16%（精锐 +20%）
                pepe_guard_atk_pct = max(pepe_guard_atk_pct, 0.20 if bu.elite else 0.16)
            elif bu.spec.name == "缇缇":
                # 缇缇官方天赋：场上的【萨尔贡】干员生命高于50%时获得 +20 攻速精力充沛
                titi_sargon_aspd = max(titi_sargon_aspd, 20.0)
            elif bu.spec.name == "荒芜拉普兰德" and bu.elite:
                has_elite_lappland_alt = True
            elif bu.spec.name == "黍":
                # 黍『离离枯荣』播种地块全队攻/攻速光环
                shu_team_atk = max(shu_team_atk, 0.14 if bu.elite else 0.10)
                shu_team_aspd = max(shu_team_aspd, 14.0 if bu.elite else 10.0)
            elif bu.spec.name == "余":
                # 余『灶里乾坤』火墙使全队法术伤害附带灼燃元素损伤
                yu_firewall_elem = max(yu_firewall_elem, 0.07 if bu.elite else 0.05)
            elif bu.spec.name == "浊心斯卡蒂":
                # 浊心斯卡蒂官方吟游者鼓舞光环（同愿的颂歌：按自身攻击力60%为全队提供鼓舞攻击加成与每秒10%生命回复！）
                sk2_atk = bu.spec.e_atk if bu.elite else bu.spec.n_atk
                skadi_inspire_atk = max(skadi_inspire_atk, sk2_atk * (0.60 if bu.elite else 0.45))
                skadi_inspire_regen = max(skadi_inspire_regen, sk2_atk * (0.12 if bu.elite else 0.09))
            raw_bu_covs = set(bu.effective_covenants())
            bu_covs = (raw_bu_covs | active_cores) if ("调和" in raw_bu_covs and "调和" in active_map) else raw_bu_covs
            board_cov_sets.append(bu_covs)
            for eq in bu.equips:
                if eq.spec.name in SPECIAL_VICTORIA_HAMMERS:
                    board_special_hammers.add(eq.spec.name)
                if eq.spec.name == "多功能补剂":
                    # 官方 V3_1_1：多功能补剂仅读取携带者自身盟约，不因【调和】扩散到全部激活核心盟约
                    add_t = 24 if eq.elite else 12
                    for c_t in raw_bu_covs:
                        if c_t in active_map and c_t not in NON_STACKABLE_COVENANTS:
                            temp_layers_by_cov[c_t] = temp_layers_by_cov.get(c_t, 0) + add_t

        # 策略全局与分干员加成（与官方同类「攻击力、生命上限 +X%」一致，统一计入加法区避免外乘膨胀）
        team_atk_pct = 0.0
        team_hp_pct = 0.0
        elite_extra_atk = 0.0
        elite_extra_hp = 0.0
        elite_extra_aspd = 0.0
        use_weakness = self.strategy_id == "band_weakness"
        if self.strategy_id == "band_amiya":
            n_act = len(active_map)
            b = 0.40 if n_act >= 5 else (0.30 if n_act == 4 else (0.20 if n_act == 3 else 0.0))
            team_atk_pct += b
            team_hp_pct += b
        elif self.strategy_id == "band_ioleta":
            elites = sum(1 for u in self.board if u.elite)
            b = elites * 0.10
            elite_extra_atk += b
            elite_extra_hp += b
        elif self.strategy_id == "band_weakness":
            elite_extra_atk += 0.16
            elite_extra_aspd += 16.0

        # 团队共享型官方盟约效果（仅限文档明确写明「所有干员」的盟约）
        team_def_pct = 0.0
        team_aspd_add = 0.0
        team_dmg_taken = 1.0
        team_redeploy = 18.0
        team_regen_bonus = 0.0

        if "坚守" in active_map:
            lay = min(999, self.layers.get("坚守", 0) + temp_layers_by_cov.get("坚守", 0))
            team_hp_pct += 0.25 + 0.012 * lay
            if active_map["坚守"] >= 2:
                team_dmg_taken *= 0.85
        if "助力" in active_map:
            lay = min(999, self.layers.get("助力", 0) + temp_layers_by_cov.get("助力", 0))
            team_def_pct += 0.15 + 0.012 * lay
            team_redeploy *= 0.70
        if "协防干员" in active_map:
            team_dmg_taken *= 0.80
        if "突袭" in active_map and (self.layers.get("突袭", 0) + temp_layers_by_cov.get("突袭", 0)) >= 50:
            team_aspd_add += 50.0
        if "聚合" in active_map:
            lay = min(999, self.layers.get("聚合", 0) + temp_layers_by_cov.get("聚合", 0))
            team_regen_bonus += 60.0 + 0.8 * lay
            if active_map["聚合"] >= 2:
                team_dmg_taken *= max(0.50, 1.0 - (0.15 + 0.0008 * lay))
        unyielding_rev_p = 0.0
        if "不屈" in active_map:
            lay = min(999, self.layers.get("不屈", 0) + temp_layers_by_cov.get("不屈", 0))
            unyielding_rev_p = min(1.0, 0.18 + 0.004 * lay)

        # 精确计算每名上场干员的独立实战面板（V6.2 彻底解除 200/220 假天花板，999 层全量真实结算！）
        specs: list[CombatUnitSpec] = []

        # 乌萨斯战斗动态临时层数（严格联动波次敌数 + 3/6乌击杀临时层 + 普/精塔露拉 + 烈夏 + 多功能补剂）
        ursus_combat_temp = 0
        if "乌萨斯" in active_map:
            has_elite_tal = any(bu.spec.name == "塔露拉" and bu.elite for bu in self.board)
            has_tal = has_elite_tal or any(bu.spec.name == "塔露拉" for bu in self.board)
            if has_elite_tal:
                u_per_kill = 8 if active_map["乌萨斯"] >= 2 else 6
            elif has_tal:
                u_per_kill = 6 if active_map["乌萨斯"] >= 2 else 4
            else:
                u_per_kill = 4 if active_map["乌萨斯"] >= 2 else 2
            u_liexia = sum((8 if bu.elite else 4) for bu in self.board if bu.spec.name == "烈夏")
            u_kills = max(4, min(28, int(self.current_preview.enemy_count * 0.72)))
            u_supp = temp_layers_by_cov.get("乌萨斯", 0)
            ursus_combat_temp = u_liexia + u_supp + int(round(u_kills * u_per_kill * 0.55))

        # 歌蕾蒂娅阵营常驻天赋光环（浊心斯卡蒂官方鼓舞光环已在上方 L1738 精确结算，严禁在此重复叠第二套光环！）
        gladiia_regen_pct = 0.0
        gladiia_dmg_mult = 1.0
        for bu in self.board:
            if bu.spec.name == "歌蕾蒂娅":
                gladiia_regen_pct = max(gladiia_regen_pct, 0.035 if bu.elite else 0.025)
                gladiia_dmg_mult = min(gladiia_dmg_mult, 0.85 if bu.elite else 0.90)

        target_list = self.board if source_units is None else source_units
        for u_idx, u in enumerate(target_list):
            base = u.to_combat_spec()
            if source_units is None:
                ucovs = board_cov_sets[u_idx]
            else:
                ucovs = set(u.effective_covenants())
                if "调和" in ucovs and "调和" in active_map:
                    ucovs = ucovs | active_cores

            # 官方同区加算：从裸干员基础攻/血/防出发，把装备 %攻/%血/%防 并入 atk_add/hp_add/def_add，彻底消除装备×盟约外乘膨胀！
            bare_atk = u.spec.e_atk if u.elite else u.spec.n_atk
            bare_hp = u.spec.e_hp if u.elite else u.spec.n_hp
            bare_def = u.spec.e_def if u.elite else u.spec.n_def
            eq_atk_add = sum((eq.spec.e_atk if eq.elite else eq.spec.n_atk) for eq in u.equips)
            eq_hp_add = sum((eq.spec.e_hp if eq.elite else eq.spec.n_hp) for eq in u.equips)
            eq_def_add = sum((eq.spec.e_def if eq.elite else eq.spec.n_def) for eq in u.equips)

            base_atk_val = bare_atk
            base_hp_val = bare_hp
            atk_add = team_atk_pct + eq_atk_add
            dmg_mult = 1.0
            hp_add = team_hp_pct + eq_hp_add
            def_add = team_def_pct + eq_def_add
            def_flat_add = 0.0
            res_flat_add = 0.0
            regen_extra = 0.0
            aspd_add = team_aspd_add
            skill_mult = 1.0
            def_ign = 0.0
            res_ign = 0.0
            extra_arts = 0.0
            extra_true = 0.0
            dmg_taken = team_dmg_taken
            redeploy = team_redeploy
            reveals = False
            extra_block = 0
            max_tgts_override = base.max_targets

            # 谢拉格/寒冷/冻结、萨尔贡/流沙、卡西米尔/整备召唤/真伤、莱塔尼亚/小节乐部、阿戈尔/吞噬/6核复活 逐单位战斗机制参数
            is_kjerag_unit = ("谢拉格" in ucovs) and ("谢拉格" in active_map)
            is_sargon_unit = ("萨尔贡" in ucovs) and ("萨尔贡" in active_map)
            is_kazimierz_unit = ("卡西米尔" in ucovs) and ("卡西米尔" in active_map)
            is_leithanien_unit = ("莱塔尼亚" in ucovs) and ("莱塔尼亚" in active_map)
            is_aegir_unit = ("阿戈尔" in ucovs) and ("阿戈尔" in active_map)
            is_yan_unit = ("炎" in ucovs) and ("炎" in active_map)
            is_siracusa_unit = ("叙拉古" in ucovs) and ("叙拉古" in active_map)
            is_iberia_unit = ("伊比利亚" in ucovs) and ("伊比利亚" in active_map)
            is_ursus_unit = ("乌萨斯" in ucovs) and ("乌萨斯" in active_map)
            is_raid_unit_flag = ("突袭" in ucovs) and ("突袭" in active_map)
            p_ursus_block_arts = 0.0
            p_skillful_aura_aspd = 0.0
            p_skillful_aura_wide = False
            p_yan_dagger_pc = 0.0
            p_sira_suit_adj = 0.0
            p_vic_sturdy = 0.0
            p_vic_tremor = 0.0
            p_vic_elec = 0.0
            p_vic_burn = 0.0
            p_sk_true_dmg = False
            p_elem_buildup = yu_firewall_elem if base.is_arts else 0.0
            p_witness_elem_mode = ""
            p_irene_sp12 = 0.0
            p_unit_weakness = use_weakness
            p_witness_kill = False
            if has_elite_lappland_alt and ("叙拉古" in ucovs):
                p_witness_kill = True
            p_aegir_aspd_div = 0
            p_aegir_atk_div = 0
            p_aegir_death_sp = 0.0
            p_aegir_slow_div = 0
            p_witness_aegir_dep = False
            p_sk_unkillable = False
            chill_prob = 0.0
            chill_dur = 0.0
            first_hit_chill = 0.0
            p_sk_iv = 0.0
            p_sk_init = 0.0
            p_sk_sp_rate = 1.0
            p_sk_mult = 0.0
            p_sk_tgts = 1
            p_sk_arts = False
            p_sk_chill_dur = 0.0
            p_sk_chill_layers = 0
            p_sk_strip_invis = False
            p_sk_dur = 0.0
            p_sk_charges_dur = False
            p_sp_on_atk = False
            p_sp_on_hit = False
            p_sk_active_aspd_sub = 0.0
            p_sk_stun_prob = 0.0
            p_sk_stun_dur = 0.0
            p_front_sp = 0.0
            p_heal_self = 0.0
            p_reflect_def = 0.0
            p_witness_stun = False
            frozen_atk_m = 1.0
            aurora_m = False
            non_moving_m = 1.0
            aura_def_m = 1.0
            aura_res_s = 0.0
            aura_frag_b = 0.0
            aura_frag_c = 0.0
            aura_frag_f = 0.0
            cheat_death_frz = 0.0
            reflect_chill = 0.0
            snowfield_iv = 0.0
            witness_frz = False
            witness_frz_sp = 0.0
            # 卡西米尔 / 莱塔尼亚逐单位特有参数
            p_kaz_flag_m = 1.0
            p_drum_sp = 0.0
            p_kill_red_cd = 0.0
            p_summon_kaz = ""
            p_death_bench_cd_r = 0.0
            p_dep_def_b = 0.0
            p_dep_def_d = 0.0
            p_dep_blk = 0
            p_dep_blk_d = 0.0
            p_dep_shields = 0
            p_mlynar_true_r = 0.0
            p_sk_atk_m = 1.0
            p_sk_tgts_ov = 0
            p_sk_aspd_add = 0.0
            p_sk_dmg_taken_m = 1.0
            p_sk_global_blk = False
            p_sk_anti_air = False
            p_sk_extra_arts_r = 0.0
            p_sk_hit_heal_r = 0.0
            p_sk_end_aoe_m = 0.0
            p_decel_dur = 0.0
            p_liberator_mode = False
            p_dep_atk_m = 1.0
            p_dep_atk_d = 0.0
            p_sf_override: float | None = None
            p_block_override: int | None = None
            p_sk_bar_dmg_m = 1.0
            p_pegasus_regen_pct = 0.0
            p_ctrl_dmg_m = 1.0
            p_paralyze_ign = 0.0
            p_dist_dmg_m = 1.0
            p_elem_burst_dmg_m = 1.0
            p_swift_prob = 0.0
            p_swift_refund = 0.0
            p_eq_lifesteal = 0.0
            p_eq_crit_prob = 0.0
            p_vic_share_dur = 0.0
            p_vic_share_atk_pct = sum((e_s.spec.e_atk if e_s.elite else e_s.spec.n_atk) for e_s in u.equips)
            p_vic_share_aspd = sum((e_s.spec.e_aspd if e_s.elite else e_s.spec.n_aspd) for e_s in u.equips)
            p_vic_share_extra_arts = 0.0
            p_vic_share_extra_true = 0.0

            # 官方特殊装备战斗机制：佣兵名牌 + 乌萨斯呼吸器 + 谢拉格不融冰 + 萨尔贡浓茶 + 卡西米尔竞技旗 + 莱塔尼亚小鼓 + 天马之耀 + 迅捷作战粮 + 可靠怀表
            n_active_covs = min(8, len(active_map))
            raid_active_stage = active_map.get("突袭", 0)
            tea_sp_add = 0.0
            ration_init_sp = 0.0
            watch_sp_mult = 1.0
            shared_cov_allies = (
                sum(
                    1
                    for j_b, other_covs in enumerate(board_cov_sets)
                    if (source_units is not None or j_b != u_idx) and bool(ucovs & other_covs)
                )
                if any(e_q.spec.name == "迅捷作战粮" for e_q in u.equips)
                else 0
            )
            for eq in u.equips:
                eq_n = eq.spec.name
                if eq_n == "佣兵名牌":
                    b_merc = (0.12 if eq.elite else 0.06) * n_active_covs
                    atk_add += b_merc
                    hp_add += b_merc
                    p_vic_share_atk_pct += b_merc
                elif eq_n == "乌萨斯呼吸器" and "突袭" in ucovs and raid_active_stage > 0:
                    # 呼吸器基础 1 层已在 to_combat_spec 中计入；突袭自动再部署额外叠加 1 层（精锐+2档突袭叠加 2 层）
                    extra_stacks = (2 if (eq.elite and raid_active_stage >= 2) else 1)
                    extra_block += extra_stacks
                    atk_add += (0.30 if eq.elite else 0.20) * extra_stacks
                elif eq_n == "谢拉格不融冰":
                    p_ice = 0.20 if eq.elite else 0.12
                    chill_prob = 1.0 - (1.0 - chill_prob) * (1.0 - p_ice)
                    chill_dur = max(chill_dur, 1.5)
                elif eq_n in ("驱逐者警棍", "驱逐者防暴装备"):
                    # 官方：对晕眩、冻结、恐惧等异常状态敌人造成的伤害提升 30%（严格扣防抗后结算！）
                    p_ctrl_dmg_m *= 1.30
                elif eq_n == "双模机械臂":
                    # 官方：伤害转弱点伤害（自动取物理/法术较高值）
                    p_unit_weakness = True
                elif eq_n == "不屈弹射器":
                    # 官方：再部署时间 -30%/-50%（生命上限 -30% 已在静态词条中）
                    redeploy *= (0.50 if eq.elite else 0.70)
                elif eq_n == "精准狙击镜":
                    # 官方：攻击距离自身 >=3 格目标时伤害提高 30%/50%（严格按战斗距离结算，不给近战白嫖假攻血）
                    p_dist_dmg_m *= (1.50 if eq.elite else 1.30)
                elif eq_n == "瓶装烈性反应":
                    # 官方：对处于元素爆发状态的敌人伤害额外 +30%/+50%
                    p_elem_burst_dmg_m *= (1.50 if eq.elite else 1.30)
                elif eq_n in ("动能单手弩", "动能轰击弩"):
                    # 官方：造成伤害时 30% 概率使该次攻击力提升至 130%
                    p_eq_crit_prob = 1.0 - (1.0 - p_eq_crit_prob) * 0.70
                elif eq_n in ("汲取者之喙", "汲取者之镰"):
                    # 官方：每次造成伤害回复相当于造成伤害 5% 的生命值
                    p_eq_lifesteal += 0.05
                elif eq_n == "萨尔贡浓茶":
                    tea_sp_add += eq.spec.e_sp_rate if eq.elite else eq.spec.n_sp_rate
                elif eq_n == "迅捷作战粮":
                    per_ally_sp = eq.spec.e_shared_init_sp if eq.elite else eq.spec.n_shared_init_sp
                    ration_init_sp += per_ally_sp * (1 + shared_cov_allies)
                elif eq_n == "可靠怀表":
                    watch_sp_mult *= (0.60 if eq.elite else 0.80)
                    p_sk_active_aspd_sub += 25.0
                elif eq_n == "卡西米尔竞技旗":
                    # 官方：部署后15秒内造成的伤害提升至135%(精锐160%)，随后逐渐衰减（绝不附带假血量，仅同穿变形同构体才转职！）
                    p_kaz_flag_m *= (1.60 if eq.elite else 1.35)
                elif eq_n == "莱塔尼亚小鼓":
                    # 官方：携带者攻击范围内每次有单位（敌/友/召唤物）被击倒时回复 2/精锐4 技力（仅同穿变形同构体才转职！）
                    p_drum_sp += (4.0 if eq.elite else 2.0)
                elif eq_n == "天马之耀":
                    # 官方：生命上限+60%、攻击力+50%(已在to_combat_spec计入) + 每秒恢复8%最大生命 + 攻击附带30%攻击力真实伤害！
                    extra_true += 0.30
                    p_vic_share_extra_true += 0.30
                    p_pegasus_regen_pct += 0.08
                elif eq_n == "炎国短刀":
                    # 官方：每开启一次技能，获得 +5%（精锐 +8%）攻击力加成（最多叠加 10 次）
                    p_yan_dagger_pc += (0.08 if eq.elite else 0.05)
                elif eq_n == "叙拉古正装":
                    # 官方：自身攻速 +15/+25（已在to_combat_spec计入），左右两侧我方干员攻速 +10/+15
                    p_sira_suit_adj += (15.0 if eq.elite else 10.0)
                elif eq_n == "伊比利亚骨刺刀":
                    # 官方：每次造成伤害额外造成 1次/精锐2次 相当于攻击力 25% 的法术伤害
                    eq_arts_ib = 0.50 if eq.elite else 0.25
                    extra_arts += eq_arts_ib
                    p_vic_share_extra_arts += eq_arts_ib
                elif eq_n == "战栗维式重锤":
                    p_vic_tremor = max(p_vic_tremor, 0.10)
                elif eq_n == "坚固维式重锤":
                    p_vic_sturdy = max(p_vic_sturdy, 8.0)
                elif eq_n == "灼燃维式重锤":
                    p_vic_burn = max(p_vic_burn, 0.10)
                elif eq_n == "电流维式重锤":
                    # 官方：5% 概率使目标麻痹，仅对麻痹目标无视 30% 防御和法抗（严禁常驻无条件 18% 双穿！）
                    p_vic_elec = max(p_vic_elec, 0.05)
                    p_paralyze_ign = max(p_paralyze_ign, 0.30)
                elif eq_n == "终极维式重锤":
                    # 官方：获得当前场上所有维式重锤特殊效果，且每有一种特殊维式重锤自身攻击力额外 +20%
                    ult_h_atk = 0.20 * len(board_special_hammers)
                    atk_add += ult_h_atk
                    p_vic_share_atk_pct += ult_h_atk
                    if "战栗维式重锤" in board_special_hammers:
                        p_vic_tremor = max(p_vic_tremor, 0.10)
                    if "坚固维式重锤" in board_special_hammers:
                        p_vic_sturdy = max(p_vic_sturdy, 8.0)
                    if "加速维式重锤" in board_special_hammers:
                        aspd_add += 30.0
                        p_vic_share_aspd += 30.0
                    if "灼燃维式重锤" in board_special_hammers:
                        p_vic_burn = max(p_vic_burn, 0.10)
                    if "电流维式重锤" in board_special_hammers:
                        p_vic_elec = max(p_vic_elec, 0.05)
                        p_paralyze_ign = max(p_paralyze_ign, 0.30)

            # ── 10 个核心阵营盟约（严格仅对本阵营干员生效，解除 220 假封顶！）────
            if "炎" in ucovs and "炎" in active_map:
                lay = min(999, self.layers.get("炎", 0) + temp_layers_by_cov.get("炎", 0))
                atk_add += 0.23 + 0.009 * lay
                # 6炎 20%攻击力随机元素损伤爆发与恢复加速(80+1.5*层数%, 上限3000%)已由 combat_sim 精确结算！
            if shu_team_atk > 0.0:
                atk_add += shu_team_atk
                aspd_add += shu_team_aspd
            if "维多利亚" in ucovs and "维多利亚" in active_map:
                lay = min(999, self.layers.get("维多利亚", 0) + temp_layers_by_cov.get("维多利亚", 0))
                if u.equips:
                    dmg_mult *= (1.25 + 0.008 * lay)
                if active_map["维多利亚"] >= 2:
                    if self.strategy_id == "band_victoria":
                        # 官方 V3_1_1（act3autochess_bond_eff_victoria_power[share_equip]）：
                        # 洛洛『自发制造』6 维替换为开技能后向周围 8 格友军动态共享自身穿戴装备，持续 min(200, 30+0.1*L) 秒（不加静态 %ATK）
                        if u.equips:
                            p_vic_share_dur = min(200.0, 30.0 + 0.1 * lay)
                    else:
                        atk_add += sum(0.80 if eq.elite else 0.40 for eq in u.equips)
            if "莱塔尼亚" in ucovs and "莱塔尼亚" in active_map:
                # 3莱塔尼亚：干员与召唤物攻击力 +(30+1×层数)%；击倒敌人召唤『一个小节』(上限10)与 6莱『一个乐部』(+20攻速/个,上限20)全在 combat_sim 动态结算！
                lay = min(999, self.layers.get("莱塔尼亚", 0) + temp_layers_by_cov.get("莱塔尼亚", 0))
                atk_add += 0.30 + 0.010 * lay
            # 【卡西米尔】3核每次有干员部署+20%攻(至多+(50+1×层数)%)、6核地面击倒召唤整备最右侧与技能/部署30s内55%面板攻真伤已 100% 移入 combat_sim 实时动态结算！
            if "乌萨斯" in ucovs and "乌萨斯" in active_map:
                lay = min(999, self.layers.get("乌萨斯", 0) + ursus_combat_temp)
                atk_add += 0.35 + 0.0075 * lay
                hp_add += 0.10 + 0.003 * lay
                if active_map["乌萨斯"] >= 2:
                    # 6乌萨斯官方原文：仅对正在阻挡的敌人每秒造成 (50+0.25*层数)% 攻击力法伤（移入 combat_sim 阻挡循环实时结算）
                    p_ursus_block_arts = 0.50 + 0.0025 * lay
                    dmg_taken *= max(0.55, 1.0 - (0.15 + 0.0005 * lay))
                # 维伊：普通每 2 层 +1 攻速，精锐每 1 层 +1 攻速！
                if u.spec.name == "维伊":
                    aspd_add += min(260.0 if u.elite else 180.0, lay * (1.0 if u.elite else 0.5))
                # 怒潮凛冬：普通每 10 层 +1% 攻 / +0.1 技力回复，精锐翻倍至 +2% 攻 / +0.2 技力回复！（奇迹需已激活才计入）
                elif u.spec.name == "怒潮凛冬":
                    nr_layers = lay + (
                        min(999, self.layers.get("奇迹", 0) + temp_layers_by_cov.get("奇迹", 0))
                        if "奇迹" in active_map
                        else 0
                    )
                    atk_add += min(2.0 if u.elite else 1.0, (nr_layers // 10) * (0.02 if u.elite else 0.01))
                    p_sk_sp_rate += min(2.0 if u.elite else 1.0, (nr_layers // 10) * (0.20 if u.elite else 0.10))
            # 【萨尔贡】盟约（3人开技能全员+12攻速至多+300，6人流沙地面 + band_sargon 6人替换开技能全员加攻）已 100% 在 combat_sim.py 按真实技能释放动态结算（0秒绝无静态白嫖）！
            if pepe_guard_atk_pct > 0.0 and u.spec.profession == "近卫":
                atk_add += pepe_guard_atk_pct
            # 凛御银灰在场时为所有谢拉格阵营成员提供防御与每秒百分比回血光环
            if sa_def_flat > 0.0 and ("谢拉格" in ucovs):
                def_flat_add += sa_def_flat

            # ── 全部【谢拉格】干员与寒冷/冻结干员官方作战词条逐一还原 ──
            uname = u.spec.name
            if uname == "角峰":
                # 2.8.01 角峰：原首次命中寒冷已互换给极光；保留抗寒体质高血防法抗与精锐模组4阻挡
                hp_add += 0.55 if u.elite else 0.35
                def_add += 0.35 if u.elite else 0.20
                res_flat_add += 15.0 if u.elite else 7.0
                if u.elite:
                    extra_block += 1
            elif uname == "雪猎":
                # 猎手风雪连弩二连击 + 天赋裂云兽 150%/180% 物理伤害与 2s/3s 寒冷，对非移动目标增伤
                p_sk_iv = 12.0 if u.elite else 15.0
                p_sk_init = 5.0
                p_sk_mult = 5.40 if u.elite else 4.70
                p_sk_tgts = 1
                p_sk_arts = False
                p_sk_chill_dur = 3.0 if u.elite else 2.0
                p_sk_chill_layers = 1
                non_moving_m = 1.18 if u.elite else 1.15
            elif uname == "哈洛德":
                # <战斗中>已激活的【维多利亚】【谢拉格】每叠加 5 层，本干员攻击力 +1%（精锐 +2%）
                hr_layers = (
                    (min(999, self.layers.get("维多利亚", 0) + temp_layers_by_cov.get("维多利亚", 0)) if "维多利亚" in active_map else 0)
                    + (min(999, self.layers.get("谢拉格", 0) + temp_layers_by_cov.get("谢拉格", 0)) if "谢拉格" in active_map else 0)
                )
                atk_add += (hr_layers // 5) * (0.02 if u.elite else 0.01)
            elif uname == "极光":
                # 2.8.01 极光：<战斗中>对每名敌人首次造成伤害时使目标陷入 4s/精锐8s 寒冷 + 人工降雪冻结 250%/300% 爆发
                first_hit_chill = 8.0 if u.elite else 4.0
                aurora_m = True
                chill_prob = 1.0 - (1.0 - chill_prob) * (1.0 - 0.55)
                chill_dur = max(chill_dur, 2.5)
                frozen_atk_m *= (3.00 if u.elite else 2.50)
            elif uname == "耶拉":
                # 驭械术师浮游单元增幅(最高110%法伤协同攻击) + 心随意动双浮游单元与每次攻击 15%/精锐20% 概率施加 2.5 秒寒冷（避免与离线 skillFactor 叠乘）
                p_sf_override = 1.65 if u.elite else 1.45
                p_kj = 0.20 if u.elite else 0.15
                chill_prob = 1.0 - (1.0 - chill_prob) * (1.0 - p_kj)
                chill_dur = max(chill_dur, 2.5)
            elif uname == "初雪":
                # 双目标 + 脆弱 9% + 自然震慑削弱范围内敌人 40%/45% 防御与 23/26 法抗 + 范围内敌人进入冻结叠谢拉格层数
                max_tgts_override = max(max_tgts_override, 2)
                aura_frag_b = 0.09
                aura_def_m = 0.55 if u.elite else 0.60
                aura_res_s = 26.0 if u.elite else 23.0
                witness_frz = True
            elif uname == "灵知":
                # 普攻必带 1 秒寒冷 + 寒霜伴生脆弱(10% / 寒冷25% / 冻结50%) + 零度爆发蓄力双层寒冷直接全场冻结！
                chill_prob = 1.0
                chill_dur = max(chill_dur, 1.2)
                aura_frag_b = 0.10
                aura_frag_c = 0.25
                aura_frag_f = 0.50
                p_sk_iv = 7.0 if u.elite else 8.0
                p_sk_init = 3.0
                p_sk_mult = 1.60 if u.elite else 1.30
                p_sk_tgts = 6
                p_sk_arts = True
                p_sk_chill_dur = 3.0 if u.elite else 2.5
                p_sk_chill_layers = 2
            elif uname == "圣聆初雪":
                # 阵法术师全范围法伤 + 积雪减速法伤 + 受击反制寒冷 + 致命伤免死全场冻结 8s + 范围内冻结回技力并叠谢拉格层数
                max_tgts_override = max(max_tgts_override, 5)
                res_ign = max(res_ign, 0.15)
                snowfield_iv = 4.5 if u.elite else 5.5
                reflect_chill = 2.0 if u.elite else 1.5
                cheat_death_frz = 8.0
                witness_frz = True
                witness_frz_sp = 2.0 if u.elite else 1.0
                p_sk_iv = 14.0 if u.elite else 16.0
                p_sk_init = 6.0
                p_sk_mult = 2.40 if u.elite else 2.00
                p_sk_tgts = 6
                p_sk_arts = True
                p_sk_chill_dur = 2.5
                p_sk_chill_layers = 1
            elif uname == "凛御银灰":
                # 御敌的锋锐：最多 6 目标高额群物伤 + 4s/5s 寒冷 + 破除隐匿
                reveals = True
                p_sk_iv = 13.0 if u.elite else 15.0
                p_sk_init = 5.0
                p_sk_mult = 3.20 if u.elite else 2.60
                p_sk_tgts = 6
                p_sk_arts = False
                p_sk_chill_dur = 5.0 if u.elite else 4.0
                p_sk_chill_layers = 1
                p_sk_strip_invis = True
            elif uname == "锏":
                # 2.8.01 锏：原技力/血量按层成长已重做为获得时+部署时强力叠层（+8/+16，战内上限24/48）；保留归于宁静十连斩爆发与穿甲
                def_ign = max(def_ign, 0.12 if u.elite else 0.10)
                jueji_cd_m = 0.70 if (u.elite and active_map.get("绝技", 0) >= 2) else 1.0
                p_sk_iv = (23.0 if u.elite else 26.0) * jueji_cd_m
                p_sk_init = 6.0 if u.elite else 8.0
                p_sk_mult = 8.80 if u.elite else 7.20
                p_sk_tgts = 6 if u.elite else 5
                p_sk_arts = False
            elif uname == "银灰":
                # 鹰眼视觉反隐 + 真银斩多目标爆发（避免与离线 skillFactor 叠乘）
                reveals = True
                max_tgts_override = max(max_tgts_override, 6 if u.elite else 5)
                p_sf_override = 1.45 if u.elite else 1.30
            elif uname == "寒檀":
                chill_prob = 1.0 - (1.0 - chill_prob) * (1.0 - 0.35)
                chill_dur = max(chill_dur, 2.5)
            # ── 全部 13 名官方【萨尔贡】干员（10 常驻 + 3 特邀）100% 严格对齐 operators.json & operator_profiles.json ──
            p_sk_roffs: tuple[tuple[int, int], ...] = ()
            p_sargon_on_cast = 0
            p_sargon_cap = 0
            p_zy_atk_per_5 = 0.0
            p_duelist_sp = False
            p_sk_extra_blk = 0
            p_sk_regen_pct = 0.0
            p_sk_end_stun = 0.0
            p_sk_lifesteal = 0.0
            p_incant_medic = (u.spec.sub_profession == "咒愈师")
            p_vigor_aspd = 0.0

            if uname == "艾丝黛尔":
                # 舍身突击（spCost=20, initSp=0, 持续15s）+ 2.8.01 开技能叠萨尔贡 +3/+6（每回合上限3/6）
                p_sk_iv = 20.0
                p_sk_init = 20.0
                p_sk_dur = 15.0
                p_sargon_on_cast = 6 if u.elite else 3
                p_sargon_cap = 6 if u.elite else 3
                if u.elite:
                    dmg_taken *= 0.93
            elif uname == "泡泡":
                # “文学风暴”（spCost=35/30, initSp=15, 持续15s，受击反弹防御力物理伤害）+ 2.8.01 开技能叠萨尔贡/坚守 +5/+10（每回合上限5/10）
                def_add += 0.85 if u.elite else 0.65
                p_sk_iv = 30.0 if u.elite else 35.0
                p_sk_init = 15.0 if u.elite else 20.0
                p_sk_dur = 15.0
                p_reflect_def = 0.50 if u.elite else 0.40
                p_sargon_on_cast = 10 if u.elite else 5
                p_sargon_cap = 10 if u.elite else 5
            elif uname == "莎草":
                # 巧思乍现（spCost=9, initSp=0, 瞬发强化治疗 160%/175%）+ <战斗中>每次开启技能使身前一格干员回复 2/精锐4 点技力！
                dmg_taken *= 0.94
                p_sk_iv = 9.0
                p_sk_init = 9.0
                p_sk_dur = 0.0
                p_sk_charges_dur = True
                p_sk_mult = 1.75 if u.elite else 1.60
                p_front_sp = 4.0 if u.elite else 2.0
            elif uname == "卡涅利安":
                # 沙缚血（spCost=21/18, initSp=8/10, 持续18s，阵法术师全范围法伤，天赋 +0.6/s 技力回复，开启恢复生命）
                max_tgts_override = max(max_tgts_override, 5)
                p_sk_sp_rate += 0.60
                p_heal_self = 0.40
                p_sk_iv = 18.0 if u.elite else 21.0
                p_sk_init = 8.0 if u.elite else 13.0
                p_sk_dur = 18.0
            elif uname == "至简":
                # 1金整备特质 + 双倍工作（spCost=7/6, initSp=0, 瞬发充能法术爆发；动态技能已单独建模，不叠乘离线 skill_mult）
                p_sk_iv = 6.0 if u.elite else 7.0
                p_sk_init = 6.0 if u.elite else 7.0
                p_sk_dur = 0.0
                p_sk_charges_dur = True
                p_sk_mult = 2.60 if u.elite else 2.20
                p_sk_tgts = 1
                p_sk_arts = True
            elif uname == "森蚺":
                # 钢铁意志（决战者阻挡回技力，spCost=37/33, initSp=15/20, 持续35s，技能期阻挡+2且每秒回3%血，结束自晕5s触发佩佩叠层！）
                def_add += 0.90 if u.elite else 0.70
                dmg_taken *= 0.92
                p_sk_sp_rate += 0.20
                p_sk_iv = 33.0 if u.elite else 37.0
                p_sk_init = 13.0 if u.elite else 22.0
                p_sk_dur = 35.0
                p_duelist_sp = True
                p_sk_extra_blk = 2
                p_sk_regen_pct = 0.03
                p_sk_end_stun = 5.0
            elif uname == "异客":
                # 电能之触（spCost=6/5, initSp=0, 瞬发充能 4 目标链雷法伤）
                dmg_mult *= (1.10 if u.elite else 1.08)
                p_sk_iv = 5.0 if u.elite else 6.0
                p_sk_init = 5.0 if u.elite else 6.0
                p_sk_dur = 0.0
                p_sk_charges_dur = True
                p_sk_mult = 2.10 if u.elite else 1.80
                p_sk_tgts = 4
                p_sk_arts = True
            elif uname == "佩佩":
                # 时光震荡（spCost=35/32, initSp=15/20, 持续28s，每次攻击眩晕目标 1.0s/1.5s）；周围8格沉睡/眩晕使自身及身后一格干员已激活盟约 +1/+2（上限9/18）
                max_tgts_override = max(max_tgts_override, 4 if u.elite else 3)
                p_sk_iv = 32.0 if u.elite else 35.0
                p_sk_init = 12.0 if u.elite else 20.0
                p_sk_dur = 28.0
                p_sk_stun_prob = 1.0
                p_sk_stun_dur = 1.5 if u.elite else 1.0
                p_witness_stun = True
            elif uname == "鸿雪":
                # 点题（spCost=9/8, initSp=0, 瞬发 3-1 范围三连重射 + 无视防御；动态爆发已单独建模，不叠乘离线 skill_mult）；每次开技能叠萨尔贡/精准 +4/+8（每回合上限16/32）
                def_ign = max(def_ign, 0.25 if u.elite else 0.20)
                aura_def_m = min(aura_def_m, 0.77 if u.elite else 0.82)
                p_sk_iv = 8.0 if u.elite else 9.0
                p_sk_init = 8.0 if u.elite else 9.0
                p_sk_dur = 0.0
                p_sk_charges_dur = True
                p_sk_mult = 3.90 if u.elite else 3.30
                p_sk_tgts = 1
                p_sk_arts = False
                p_sk_roffs = self.catalog.ranges.get("3-1") or base.range_offsets
                p_sargon_on_cast = 8 if u.elite else 4
                p_sargon_cap = 32 if u.elite else 16
            elif uname == "真言":
                # <战斗中>【萨尔贡】每叠加 5 层，本干员攻击力 +1%（精锐 +2%，含场内实时新叠层！）+ 共鸣溃缩（攻击回复 spCost=3, initSp=0）
                zy_layers = self.layers.get("萨尔贡", 0) + (temp_layers_by_cov.get("萨尔贡", 0) if "萨尔贡" in active_map else 0)
                atk_add += (zy_layers // 5) * (0.02 if u.elite else 0.01)
                p_zy_atk_per_5 = 0.02 if u.elite else 0.01
                p_sp_on_atk = True
                p_sk_iv = 3.0
                p_sk_init = 3.0
                p_sk_dur = 0.0
                p_sk_charges_dur = True
                p_sk_mult = 4.35 if u.elite else 3.80
                p_sk_tgts = 2 if u.elite else 1
                p_sk_arts = True
            elif uname == "百炼嘉维尔":
                # 精准痛击（spCost=19/16, initSp=5/10, 持续25s，攻击伤害 30%/35% 治疗自身）
                atk_add += 0.12 if u.elite else 0.10
                def_add += 0.12 if u.elite else 0.10
                p_sk_iv = 16.0 if u.elite else 19.0
                p_sk_init = 6.0 if u.elite else 14.0
                p_sk_dur = 25.0
                p_sk_lifesteal = 0.35 if u.elite else 0.30
            elif uname == "缇缇":
                # 咒愈师（对敌法伤并按 50% 伤害治疗友军）+ 天赋萨尔贡生命>50%时 +20 攻速 + 缓蚀（spCost=30, initSp=10/15, 持续25s, 30%/40%概率沉睡 2.0/2.4s）
                p_incant_medic = True
                p_vigor_aspd = 20.0
                p_sk_iv = 30.0
                p_sk_init = 15.0 if u.elite else 20.0
                p_sk_dur = 25.0
                p_sk_stun_prob = 0.40 if u.elite else 0.30
                p_sk_stun_dur = 2.4 if u.elite else 2.0
            elif uname == "娜仁图亚":
                # 旋刃黑风（spCost=9/8, initSp=0, 切换永续 999s + y-7 环绕范围持续强化流沙地面！）
                atk_add += 0.35
                def_flat_add += 200.0
                dmg_taken *= 0.72
                p_sk_iv = 8.0 if u.elite else 9.0
                p_sk_init = 8.0 if u.elite else 9.0
                p_sk_dur = 999.0
                p_sk_charges_dur = False
                p_sk_roffs = self.catalog.ranges.get("y-7") or base.range_offsets
            # ── 全部 10 名官方【卡西米尔】干员与全部 9 名常驻【莱塔尼亚】干员 100% 官方词条与技能还原 ──
            elif uname == "野鬃":
                # 夹枪冲锋（sp=40, init=20/25, dur=20s, 范围扩大2-2, 攻+45%/+60%）
                p_sk_iv = 40.0
                p_sk_init = 15.0 if u.elite else 20.0
                p_sk_dur = 20.0
                p_sk_atk_m = 1.60 if u.elite else 1.45
                p_sk_roffs = self.catalog.ranges.get("2-2") or base.range_offsets
            elif uname == "砾":
                # 处决者极速再部署 + 影袭（部署后防御+270%/+340%，在7/8秒内衰减）
                redeploy = min(redeploy, 9.0 * (0.70 if "助力" in active_map else 1.0))
                p_dep_def_b = 3.40 if u.elite else 2.70
                p_dep_def_d = 8.0 if u.elite else 7.0
            elif uname == "历阵锐枪芬":
                # <战斗中>被击倒时召唤整备最右侧【卡西米尔】干员并使整备区再部署时间 -30%/-60% + 执守阵线(14/18s 阻挡+1、攻防提升、攻击所有阻挡敌)
                p_summon_kaz = "kaz"
                p_death_bench_cd_r = 0.60 if u.elite else 0.30
                p_dep_blk = 1
                p_dep_blk_d = 18.0 if u.elite else 14.0
                max_tgts_override = max(max_tgts_override, 2)
                def_add += 0.30 if u.elite else 0.25
            elif uname == "瑕光":
                # 先贤化身（受击回复 sp=29/28, init=15, dur=23/26s, 范围x-1, 攻+65%/+80%, 防+25%/+30%, 附带60%/70%法伤并治疗周围友军70%/80%攻）
                p_sk_iv = 28.0 if u.elite else 29.0
                p_sk_init = 13.0 if u.elite else 14.0
                p_sk_dur = 26.0 if u.elite else 23.0
                p_sp_on_hit = True
                p_sk_atk_m = 1.80 if u.elite else 1.65
                p_sk_extra_arts_r = 0.70 if u.elite else 0.60
                p_sk_hit_heal_r = 0.80 if u.elite else 0.70
                def_add += 0.30 if u.elite else 0.25
                p_sk_roffs = self.catalog.ranges.get("x-1") or base.range_offsets
            elif uname == "玛恩纳":
                # <战斗中>【卡西米尔】每叠加 5 层，基础攻击力 +10/精锐+20、基础生命上限 +50/精锐+100 + 未照耀的荣光(解放者：未开技能0阻挡且不攻击；开启S3后阻挡+3、对空5目标、取消skill_factor叠乘并按真实解放者倍率爆发 + 范围内卡西米尔附带玛恩纳10%/11%面板攻真伤)
                kaz_lay_m = min(999, self.layers.get("卡西米尔", 0) + temp_layers_by_cov.get("卡西米尔", 0))
                ml_steps = kaz_lay_m // 5
                base_atk_val += ml_steps * (20.0 if u.elite else 10.0)
                base_hp_val += ml_steps * (100.0 if u.elite else 50.0)
                p_liberator_mode = True
                p_block_override = 0
                p_sk_extra_blk = 3
                p_sf_override = 1.0
                p_sk_iv = 45.0 if u.elite else 50.0
                p_sk_init = 20.0 if u.elite else 28.0
                p_sk_dur = 26.0
                p_sk_atk_m = 3.20 if u.elite else 2.60
                p_sk_tgts_ov = 5
                p_sk_anti_air = True
                p_mlynar_true_r = 0.11 if u.elite else 0.10
                p_sk_roffs = self.catalog.ranges.get("3-18") or base.range_offsets
            elif uname == "远牙":
                # <战斗中>攻击范围内每击倒1敌使范围内及整备区干员再部署时间 -3s/-6s + 同盟支援(攻速+75/+90且全图攻击被阻挡敌人)
                p_kill_red_cd = 6.0 if u.elite else 3.0
                p_sk_iv = 40.0
                p_sk_init = 19.0 if u.elite else 22.0
                p_sk_dur = 31.0 if u.elite else 28.0
                p_sk_aspd_add = 90.0 if u.elite else 75.0
                p_sk_global_blk = True
            elif uname == "焰尾":
                # 焰心（sp=21/19, init=2/3, dur=8s, 攻+45%/+60%, 阻挡+1, 60%/80%物法闪避）
                p_sk_iv = 19.0 if u.elite else 21.0
                p_sk_init = 16.0 if u.elite else 19.0
                p_sk_dur = 8.0
                p_sk_atk_m = 1.60 if u.elite else 1.45
                p_sk_extra_blk = 1
                p_sk_dmg_taken_m = 0.20 if u.elite else 0.40
            elif uname == "薇薇安娜":
                # “明灭”（sp=32/30, init=9/12, dur=20s, 攻+55%/+75%二/三连击爆发 + 高防法抗护盾减伤）
                p_sk_iv = 30.0 if u.elite else 32.0
                p_sk_init = 18.0 if u.elite else 23.0
                p_sk_dur = 20.0
                p_sk_atk_m = 2.05 if u.elite else 1.75
                p_sk_dmg_taken_m = 0.55 if u.elite else 0.65
                def_add += 0.40 if u.elite else 0.25
                res_flat_add += 15.0 if u.elite else 10.0
            elif uname == "耀骑士临光":
                # <战斗中>被击倒时召唤整备区最右侧【卡西米尔】【突袭】干员并使双方激活盟约+6/+12层 + 逐夜烁光(部署3层护盾 + 限时25秒落地攻击爆发，取消常驻5.34倍普攻叠乘 + 卡西米尔短再部署)
                p_summon_kaz = "kaz_raid"
                p_dep_shields = 3
                p_sf_override = 1.0
                p_dep_atk_m = 2.60 if u.elite else 2.20
                p_dep_atk_d = 25.0
                if is_kazimierz_unit:
                    redeploy = min(redeploy, 13.0 * (0.70 if "助力" in active_map else 1.0))
            elif uname == "地灵":
                # 凝滞师普攻0.8s停顿 + 攻击范围内击倒敌人叠莱塔尼亚层数(每回合上限1/2 + 薇薇安娜加成)
                p_witness_kill = True
                p_decel_dur = 0.8
            elif uname == "复奏":
                # 直到终曲（sp=15/13, 瞬发3目标 130%/160% + 6s 15%/30%法伤DOT）
                p_sk_iv = 13.0 if u.elite else 15.0
                p_sk_init = 13.0 if u.elite else 15.0
                p_sk_mult = 2.20 if u.elite else 1.75
                p_sk_tgts = 3
                p_sk_arts = True
            elif uname == "折光":
                # 热处理变色（sp=40/37, init=10/15, dur=30/35s, 攻速+55/+75, 额外攻击1目标）
                p_sk_iv = 37.0 if u.elite else 40.0
                p_sk_init = 22.0 if u.elite else 30.0
                p_sk_dur = 35.0 if u.elite else 30.0
                p_sk_aspd_add = 75.0 if u.elite else 55.0
                p_sk_tgts_ov = 2
            elif uname == "车尔尼":
                # 曲惊四座（sp=37/34, init=3/6, dur=20s, 血+50%/+70%, 受击叠攻最高10层, 技能结束范围170%/190%法爆）
                hp_add += 0.35 if u.elite else 0.25
                p_sk_iv = 34.0 if u.elite else 37.0
                p_sk_init = 28.0 if u.elite else 34.0
                p_sk_dur = 20.0
                p_sk_dmg_taken_m = 0.65 if u.elite else 0.72
                p_sk_end_aoe_m = 1.90 if u.elite else 1.70
            elif uname == "艾雅法拉":
                # <战斗中>【莱塔尼亚】【奥术】每叠加 2层/精锐1层，技力自然回复速度 +0.02/秒，攻击力 +1% + 火山(x-3, 4/5目标高频熔岩爆发!)
                eyja_lay = (
                    self.layers.get("莱塔尼亚", 0)
                    + temp_layers_by_cov.get("莱塔尼亚", 0)
                    + self.layers.get("奥术", 0)
                    + temp_layers_by_cov.get("奥术", 0)
                )
                eyja_steps = eyja_lay // (1 if u.elite else 2)
                atk_add += 0.01 * eyja_steps
                p_sk_sp_rate += 0.02 * eyja_steps
                p_sk_iv = 80.0
                p_sk_init = 40.0 if u.elite else 47.0
                p_sk_dur = 15.0
                p_sk_atk_m = 1.85 if u.elite else 1.70
                p_sk_aspd_add = 160.0
                p_sk_tgts_ov = 5 if u.elite else 4
                p_sk_roffs = self.catalog.ranges.get("x-3") or base.range_offsets
            elif uname == "黑键":
                # 攻击范围内击倒敌人叠莱塔尼亚/精准 + 荒芜回响（sp=15/14, 召唤残影范围170%/200%法爆）
                p_witness_kill = True
                p_sk_iv = 14.0 if u.elite else 15.0
                p_sk_init = 14.0 if u.elite else 15.0
                p_sk_mult = 2.30 if u.elite else 1.95
                p_sk_tgts = 3
                p_sk_arts = True
            elif uname == "纯烬艾雅法拉":
                # 行医广域3-17范围击倒敌人叠莱塔尼亚/聚合(上限20/40) + 云霭荫佑(全范围群奶 + 12/14s 屏障减伤!)
                p_witness_kill = True
                p_sk_iv = 24.0 if u.elite else 27.0
                p_sk_init = 16.0 if u.elite else 20.0
                p_sk_dur = 14.0 if u.elite else 12.0
                p_sk_charges_dur = True
                p_sk_mult = 1.65 if u.elite else 1.45
                p_sk_tgts_ov = 9
                p_sk_bar_dmg_m = 0.75 if u.elite else 0.82

            # ── 全部 10 名【阿戈尔】官方干员作战特质与技能逐一还原（必须置于技力装备/盟约结算之前，让可靠怀表/5绝技/独行/迅捷作战粮正常生效！）──
            if "阿戈尔" in ucovs and "阿戈尔" in active_map:
                # 官方 3【阿戈尔】：生命值 +(35+1×层数)%；真实空间吞噬（5000物伤+继承基础攻/阻挡+叠等阶层）与 6【阿戈尔】前3名首次击倒立刻复活均在 combat_sim 精确结算！
                lay_ag = min(999, self.layers.get("阿戈尔", 0) + temp_layers_by_cov.get("阿戈尔", 0))
                hp_add += 0.35 + 0.010 * lay_ag
            if "阿戈尔" in ucovs and gladiia_dmg_mult < 1.0:
                dmg_taken *= gladiia_dmg_mult

            if uname == "幽灵鲨":
                # 肉斩骨断：技能期攻击力大幅提升、每秒自回血且生命不会降至 1 以下
                p_sk_iv = 35.0 if u.elite else 37.0
                p_sk_init = 25.0 if u.elite else 32.0
                p_sk_dur = 15.0 if u.elite else 10.0
                p_sk_atk_m = 2.20 if u.elite else 1.90
                p_sk_regen_pct = 0.03 if u.elite else 0.02
                p_sk_unkillable = True
            elif uname == "安哲拉":
                # 阻滞射击战术 + 攻击范围内击倒敌/友触发【阿戈尔】【助力】叠层
                p_witness_kill = True
                p_sk_iv = 35.0 if u.elite else 37.0
                p_sk_init = 25.0 if u.elite else 32.0
                p_sk_dur = 20.0
                p_sk_atk_m = 1.95 if u.elite else 1.65
                p_decel_dur = max(p_decel_dur, 1.5)
            elif uname == "斯卡蒂":
                # 跃浪击：高额攻击力爆发与较短再部署（配合突袭/6阿戈尔复活触发二次部署叠层）
                atk_add += 0.85 if u.elite else 0.55
                redeploy = min(redeploy, 12.0)
            elif uname == "深巡":
                # 部署时每 20/10 层阿戈尔使自身及周围四格干员攻速 +1（持续 30s）
                p_aegir_aspd_div = 10 if u.elite else 20
                p_sk_iv = 36.0 if u.elite else 39.0
                p_sk_init = 14.0 if u.elite else 18.0
                p_sk_dur = 15.0
                p_sk_dmg_taken_m = 0.70 if u.elite else 0.80
            elif uname == "归溟幽灵鲨":
                # 自身被击倒或复活时使周围八格【阿戈尔】干员回复 5/10 点技力
                p_aegir_death_sp = 10.0 if u.elite else 5.0
                p_sk_iv = 35.0 if u.elite else 40.0
                p_sk_init = 10.0 if u.elite else 20.0
                p_sk_dur = 17.0 if u.elite else 15.0
                p_sk_atk_m = 1.80 if u.elite else 1.55
                p_sk_dmg_taken_m = 0.60
            elif uname == "水月":
                # 每 20/10 层阿戈尔，自身及周围四格干员造成伤害时使目标移速 -1%（3s）；伏击客群攻附法伤
                p_aegir_slow_div = 10 if u.elite else 20
                max_tgts_override = max(max_tgts_override, 4)
                extra_arts += 0.35 if u.elite else 0.25
                p_sk_iv = 19.0 if u.elite else 22.0
                p_sk_init = 14.0 if u.elite else 17.0
                p_sk_dur = 19.0 if u.elite else 17.0
                p_sk_atk_m = 1.60 if u.elite else 1.40
            elif uname == "乌尔比安":
                # 部署时每 20/10 层阿戈尔使自身及周围四格干员攻击力 +1%（持续 30s）；重剑手高额群攻爆发与自回血
                p_aegir_atk_div = 10 if u.elite else 20
                p_sk_iv = 28.0 if u.elite else 29.0
                p_sk_init = 13.0 if u.elite else 19.0
                p_sk_dur = 25.0
                p_sk_atk_m = 2.20 if u.elite else 1.80
                p_sk_tgts_ov = 3
                p_sk_regen_pct = 0.04
            elif uname == "歌蕾蒂娅":
                # 缺水的碎漩狂舞：多目标聚怪法术爆发 + 深海猎人常驻百分比回血与减伤光环
                p_sk_iv = 39.0 if u.elite else 42.0
                p_sk_init = 15.0 if u.elite else 20.0
                p_sk_dur = 8.0
                p_sk_atk_m = 1.65 if u.elite else 1.45
                p_sk_tgts_ov = 3
            elif uname == "浊心斯卡蒂":
                # 攻击范围内每有我方干员部署叠 +2/+4 阿戈尔层（20/40 上限）+ 吟游者鼓舞光环
                p_witness_aegir_dep = True
                p_sk_iv = 38.0 if u.elite else 39.0
                p_sk_init = 23.0 if u.elite else 24.0
                p_sk_dur = 20.0
            elif uname == "克莱门莎":
                # 官方：战斗开始时每 20/10 层阿戈尔使全场敌人侵蚀损伤恢复速度 +1%（以合理侵蚀积蓄与小幅侵蚀破防近似，不再塞常驻 +80% 法伤附伤！）+ 风暴潮群攻爆发
                cl_lay = min(999, self.layers.get("阿戈尔", 0) + temp_layers_by_cov.get("阿戈尔", 0))
                cl_steps = cl_lay // (10 if u.elite else 20)
                aura_def_m = min(aura_def_m, max(0.88, 1.0 - 0.005 * cl_steps))
                p_elem_buildup = max(p_elem_buildup, min(0.28, 0.10 + 0.008 * cl_steps))
                p_sk_iv = 20.0 if u.elite else 22.0
                p_sk_init = 8.0 if u.elite else 13.0
                p_sk_dur = 16.0
                p_sk_atk_m = 1.95 if u.elite else 1.65
                p_sk_tgts_ov = 3
                p_sk_extra_arts_r = 0.45 if u.elite else 0.30

            # ── 全部【炎】【叙拉古】【伊比利亚】【维多利亚】官方干员作战特质与技能逐一还原 ──
            if uname == "拜松":
                p_sk_iv = 35.0 if u.elite else 40.0
                p_sk_init = 25.0 if u.elite else 35.0
                p_sk_dur = 40.0
                p_sk_dmg_taken_m = 0.72 if u.elite else 0.80
                def_add += 0.45 if u.elite else 0.30
            elif uname == "矩":
                p_sk_iv = 44.0 if u.elite else 47.0
                p_sk_init = 22.0 if u.elite else 26.0
                p_sk_dur = 30.0
                p_sk_atk_m = 1.75 if u.elite else 1.50
                p_sk_tgts_ov = 2
            elif uname == "乌有":
                p_sk_iv = 5.0 if u.elite else 7.0
                p_sk_init = 5.0 if u.elite else 7.0
                p_sk_dur = 999.0
                p_sk_atk_m = 1.40 if u.elite else 1.25
                p_sk_aspd_add = 25.0
                p_sk_extra_blk = 1
            elif uname == "风絮":
                max_tgts_override = max(max_tgts_override, 2)
                p_sk_iv = 40.0 if u.elite else 45.0
                p_sk_init = 20.0 if u.elite else 25.0
                p_sk_dur = 25.0
                p_sk_atk_m = 2.05 if u.elite else 1.75
                p_sk_tgts_ov = 3
            elif uname == "仇白":
                p_sk_iv = 58.0 if u.elite else 61.0
                p_sk_init = 20.0 if u.elite else 27.0
                p_sk_dur = 30.0
                p_sk_atk_m = 1.65 if u.elite else 1.45
                p_sk_aspd_add = 65.0 if u.elite else 45.0
                p_sk_tgts_ov = 3
                p_sk_extra_arts_r = 0.55 if u.elite else 0.40
                p_sk_roffs = self.catalog.ranges.get("3-1") or base.range_offsets
            elif uname == "余":
                # 余：周围八格触发元素损伤爆发叠自身激活盟约 + 灶里乾坤(血攻防+80% + 火墙全队灼燃)
                p_witness_elem_mode = "adj8"
                p_elem_buildup = max(p_elem_buildup, 0.14 if u.elite else 0.10)
                hp_add += 0.55 if u.elite else 0.35
                def_add += 0.55 if u.elite else 0.35
                p_sk_iv = 55.0
                p_sk_init = 22.0 if u.elite else 31.0
                p_sk_dur = 42.0
                p_sk_atk_m = 1.80 if u.elite else 1.55
                p_sk_dmg_taken_m = 0.72 if u.elite else 0.80
                p_sk_extra_arts_r = 0.40 if u.elite else 0.25
            elif uname == "老鲤":
                # 老鲤：3层炎/投资人+1%/+2%攻(已在上方计入) + 贵客盈门(x-4 攻防+37% + 远程闪避)
                def_add += 0.37 if u.elite else 0.25
                p_sk_iv = 10.0 if u.elite else 11.0
                p_sk_init = 10.0 if u.elite else 11.0
                p_sk_dur = 999.0
                p_sk_atk_m = 1.37 if u.elite else 1.25
                p_sk_dmg_taken_m = 0.65 if u.elite else 0.75
                p_sk_roffs = self.catalog.ranges.get("x-4") or base.range_offsets
            elif uname == "黍":
                # 黍：守护者范围奶 + 离离枯荣(x-2 攻+34% + 攻击治疗友军 + 减速拉回)
                p_sk_iv = 50.0 if u.elite else 55.0
                p_sk_init = 20.0 if u.elite else 30.0
                p_sk_dur = 30.0
                p_sk_atk_m = 1.34 if u.elite else 1.22
                p_sk_hit_heal_r = 0.80 if u.elite else 0.60
                p_sk_regen_pct = 0.03
                p_decel_dur = max(p_decel_dur, 1.5)
                p_sk_roffs = self.catalog.ranges.get("x-2") or base.range_offsets
            elif uname == "夕":
                # 夕：泼墨淋漓(3-3 全范围群攻 +40%攻 +40攻速 + 斩杀增伤)
                p_sk_iv = 44.0 if u.elite else 47.0
                p_sk_init = 29.0 if u.elite else 32.0
                p_sk_dur = 18.0
                p_sk_atk_m = 1.65 if u.elite else 1.45
                p_sk_aspd_add = 40.0
                p_sk_tgts_ov = 6
                p_sk_roffs = self.catalog.ranges.get("3-3") or base.range_offsets
            elif uname == "烛煌":
                # 烛煌：攻击范围内敌人触发元素爆发叠炎/维多利亚 + 沸血燎原(x-2 +120%攻 + 3目标 + 高额灼燃地段)
                p_witness_elem_mode = "range"
                p_elem_buildup = max(p_elem_buildup, 0.32 if u.elite else 0.22)
                p_sk_iv = 39.0 if u.elite else 42.0
                p_sk_init = 19.0 if u.elite else 27.0
                p_sk_dur = 35.0
                p_sk_atk_m = 2.20 if u.elite else 1.85
                p_sk_tgts_ov = 3
                p_sk_extra_arts_r = 0.35 if u.elite else 0.25
                p_decel_dur = max(p_decel_dur, 1.8)
                p_sk_roffs = self.catalog.ranges.get("x-2") or base.range_offsets
            elif uname == "拉普兰德":
                # 拉普兰德：狼魂(攻击回复 +90%攻 + 双目标法伤)
                p_sp_on_atk = True
                p_sk_iv = 24.0 if u.elite else 27.0
                p_sk_init = 24.0 if u.elite else 27.0
                p_sk_dur = 17.0
                p_sk_atk_m = 1.90 if u.elite else 1.60
                p_sk_tgts_ov = 2
                p_sk_extra_arts_r = 0.55 if u.elite else 0.40
            elif uname == "奥斯塔":
                # 奥斯塔：影钉(+50%攻 + 1.2s束缚/停顿 + 流血法伤)
                p_decel_dur = max(p_decel_dur, 1.2)
                p_sk_iv = 54.0 if u.elite else 57.0
                p_sk_init = 35.0 if u.elite else 42.0
                p_sk_dur = 22.0
                p_sk_atk_m = 1.65 if u.elite else 1.45
                p_sk_extra_arts_r = 0.35 if u.elite else 0.25
                p_sk_stun_prob = 0.45
                p_sk_stun_dur = 1.2
            elif uname == "伺夜":
                # 伺夜官方词条：伤害变为弱点伤害 + 击倒敌人叠叙拉古/精准(上限8/16) + 领袖的尊严三连击
                p_unit_weakness = True
                p_witness_kill = True
                p_sk_iv = 39.0 if u.elite else 42.0
                p_sk_init = 32.0 if u.elite else 36.0
                p_sk_dur = 15.0
                p_sk_atk_m = 2.40 if u.elite else 2.00
                p_sk_extra_arts_r = 0.30
            elif uname == "忍冬":
                # 忍冬：坠刃拷问(6目标245%法伤爆发 + 4.5s停顿/眩晕)
                p_decel_dur = max(p_decel_dur, 4.5)
                p_sk_iv = 21.0 if u.elite else 22.0
                p_sk_init = 4.0 if u.elite else 6.0
                p_sk_mult = 2.45 if u.elite else 2.00
                p_sk_tgts = 6
                p_sk_arts = True
                p_sk_roffs = self.catalog.ranges.get("3-12") or base.range_offsets
            elif uname == "安洁莉娜":
                # 安洁莉娜：凝滞停顿 + 反重力模式(y-4 +105%攻 + 5目标群法)
                p_decel_dur = max(p_decel_dur, 1.0)
                p_sk_iv = 25.0
                p_sk_init = 19.0 if u.elite else 22.0
                p_sk_dur = 18.0
                p_sk_atk_m = 2.05 if u.elite else 1.75
                p_sk_tgts_ov = 5
                p_sk_roffs = self.catalog.ranges.get("y-4") or base.range_offsets
            elif uname == "斥罪":
                # 斥罪官方作战能力：<战斗中>【叙拉古】【不屈】每叠加 3 层，攻击力 +1%（精锐 +2%）+ 坚心苦修(50%庇护 + 范围法伤 + 屏障)
                cz_lay = (
                    self.layers.get("叙拉古", 0)
                    + temp_layers_by_cov.get("叙拉古", 0)
                    + self.layers.get("不屈", 0)
                    + temp_layers_by_cov.get("不屈", 0)
                )
                atk_add += (cz_lay // 3) * (0.02 if u.elite else 0.01)
                hp_add += 0.30 if u.elite else 0.20
                p_sk_iv = 34.0 if u.elite else 37.0
                p_sk_init = 20.0 if u.elite else 25.0
                p_sk_dur = 20.0
                p_sk_atk_m = 1.45 if u.elite else 1.25
                p_sk_tgts_ov = 5
                p_sk_dmg_taken_m = 0.45 if u.elite else 0.55
                p_sk_extra_arts_r = 0.60 if u.elite else 0.45
                p_sk_roffs = self.catalog.ranges.get("x-4") or base.range_offsets
            elif uname == "截云":
                # 2.8.01 新增炎/精准 T2 炮手：范围群攻物理炮击
                max_tgts_override = max(max_tgts_override, 3)
                p_sk_iv = 30.0 if u.elite else 34.0
                p_sk_init = 15.0 if u.elite else 20.0
                p_sk_dur = 20.0
                p_sk_atk_m = 1.65 if u.elite else 1.40
                p_sk_tgts_ov = 3
            elif uname == "诗怀雅":
                # 2.8.01 新增炎 T3 教官：近战输出 + 技能提升攻防
                p_sk_iv = 32.0 if u.elite else 36.0
                p_sk_init = 14.0 if u.elite else 18.0
                p_sk_dur = 25.0
                p_sk_atk_m = 1.55 if u.elite else 1.35
                def_add += 0.20 if u.elite else 0.12
            elif uname == "镜匠":
                # 2.8.01 新增协防 T1 本源铁卫：高防阻挡前排
                def_add += 0.35 if u.elite else 0.20
                hp_add += 0.25 if u.elite else 0.15
                p_sk_iv = 35.0
                p_sk_init = 15.0
                p_sk_dur = 20.0
                p_sk_dmg_taken_m = 0.72 if u.elite else 0.80
            elif uname == "杰克":
                # 2.8.01 杰克：攻击力和生命上限 +25%/+50%，造成的伤害变为弱点伤害
                p_unit_weakness = True
                atk_add += 0.50 if u.elite else 0.25
                hp_add += 0.50 if u.elite else 0.25
            elif uname == "蕾缪安":
                # 2.8.01 蕾缪安：【精准】【迅捷】每叠加 5 层，本干员攻击力 +1%/+2%
                lm_lay = (
                    self.layers.get("精准", 0)
                    + temp_layers_by_cov.get("精准", 0)
                    + self.layers.get("迅捷", 0)
                    + temp_layers_by_cov.get("迅捷", 0)
                )
                atk_add += (lm_lay // 5) * (0.02 if u.elite else 0.01)
            elif uname == "贝洛内":
                # 2.8.01 贝洛内官方作战能力：<战斗中>【叙拉古】【突袭】每叠加 2 层，攻击力 +1%（精锐 +2%）+ 军师的手段(3-13 +60攻速 + 3目标170% + 降防停顿)
                bl_lay = (
                    self.layers.get("叙拉古", 0)
                    + temp_layers_by_cov.get("叙拉古", 0)
                    + self.layers.get("突袭", 0)
                    + temp_layers_by_cov.get("突袭", 0)
                )
                atk_add += (bl_lay // 2) * (0.02 if u.elite else 0.01)
                aura_def_m = min(aura_def_m, 0.72 if u.elite else 0.80)
                p_decel_dur = max(p_decel_dur, 1.0)
                p_sk_iv = 26.0 if u.elite else 29.0
                p_sk_init = 12.0 if u.elite else 15.0
                p_sk_dur = 18.0
                p_sk_atk_m = 1.70 if u.elite else 1.45
                p_sk_aspd_add = 60.0 if u.elite else 45.0
                p_sk_tgts_ov = 3
                p_sk_roffs = self.catalog.ranges.get("3-13") or base.range_offsets
            elif uname == "铃兰":
                # 铃兰：凝滞停顿 + 狐火渺然(y-8 广域停顿 + 40%脆弱光环 + 群体回血)
                p_decel_dur = max(p_decel_dur, 1.5)
                aura_frag_b = max(aura_frag_b, 0.34 if u.elite else 0.24)
                p_sk_iv = 70.0
                p_sk_init = 24.0 if u.elite else 27.0
                p_sk_dur = 29.0
                p_sk_tgts_ov = 5
                p_sk_hit_heal_r = 0.25 if u.elite else 0.18
                p_sk_roffs = self.catalog.ranges.get("y-8") or base.range_offsets
            elif uname == "荒芜拉普兰德":
                # 荒芜拉普兰德：击倒叠叙拉古(精锐全叙拉古共享+4上限40) + 终幕·浩劫(全图多浮游单元追击 + 恐惧 + 减速 + 高频法伤)
                p_witness_kill = True
                p_decel_dur = max(p_decel_dur, 1.6)
                p_sk_iv = 63.0 if u.elite else 69.0
                p_sk_init = 25.0 if u.elite else 31.0
                p_sk_dur = 40.0
                p_sk_atk_m = 2.05 if u.elite else 1.70
                p_sk_tgts_ov = 4
                p_sk_stun_prob = 0.45
                p_sk_stun_dur = 2.0
                p_sk_extra_arts_r = 0.50 if u.elite else 0.35
                p_sk_roffs = tuple((dx, dy) for dx in range(-6, 7) for dy in range(-3, 4))
            elif uname == "深靛":
                p_decel_dur = max(p_decel_dur, 1.0)
                p_sk_iv = 44.0 if u.elite else 47.0
                p_sk_init = 29.0 if u.elite else 37.0
                p_sk_dur = 20.0
                p_sk_aspd_add = 35.0
                p_sk_extra_arts_r = 0.30
            elif uname == "瑰盐":
                # 瑰盐官方作战能力：<战斗中>【伊比利亚】每叠加 3 层，攻击力 +1%（精锐 +2%）+ 群愈减伤
                gy_lay = self.layers.get("伊比利亚", 0) + temp_layers_by_cov.get("伊比利亚", 0)
                atk_add += (gy_lay // 3) * (0.02 if u.elite else 0.01)
                p_sk_iv = 40.0 if u.elite else 43.0
                p_sk_init = 19.0 if u.elite else 24.0
                p_sk_dur = 27.0
                p_sk_mult = 1.40 if u.elite else 1.25
                p_sk_tgts_ov = 3
                p_sk_bar_dmg_m = 0.80 if u.elite else 0.86
            elif uname == "蓝毒":
                # 蓝毒官方作战能力：<战斗中>【伊比利亚】每叠加 2层/精锐1层，本干员攻击力 +1% + 二重射击·自动(攻击回复3 -> 双目标155%)
                bp_lay = self.layers.get("伊比利亚", 0) + temp_layers_by_cov.get("伊比利亚", 0)
                atk_add += (bp_lay // (1 if u.elite else 2)) * 0.01
                p_sp_on_atk = True
                p_sk_iv = 3.0
                p_sk_init = 3.0
                p_sk_charges_dur = True
                p_sk_mult = 1.55 if u.elite else 1.35
                p_sk_tgts = 2
                p_sk_arts = False
            elif uname == "旅骨":
                p_decel_dur = max(p_decel_dur, 1.5)
                p_sk_iv = 32.0 if u.elite else 36.0
                p_sk_init = 16.0 if u.elite else 20.0
                p_sk_dur = 24.0
                p_sk_atk_m = 1.60 if u.elite else 1.35
                p_sk_tgts_ov = 3
            elif uname == "海沫":
                # 海沫：收割者3目标吸血 + 回首断舍(攻击回复3 -> 二连击135%)
                p_sp_on_atk = True
                p_sk_iv = 3.0
                p_sk_init = 3.0
                p_sk_charges_dur = True
                p_sk_mult = 2.70 if u.elite else 2.30
                p_sk_tgts = 3
                p_sk_arts = False
                p_sk_lifesteal = 0.15
            elif uname == "流明":
                p_sk_iv = 11.0 if u.elite else 12.0
                p_sk_init = 11.0 if u.elite else 12.0
                p_sk_charges_dur = True
                p_sk_mult = 1.55 if u.elite else 1.35
                p_sk_tgts_ov = 3
            elif uname == "温蒂":
                p_sk_iv = 37.0 if u.elite else 40.0
                p_sk_init = 21.0 if u.elite else 27.0
                p_sk_mult = 3.60 if u.elite else 3.00
                p_sk_tgts = 5
                p_sk_arts = True
                p_decel_dur = max(p_decel_dur, 2.0)
                p_sk_roffs = self.catalog.ranges.get("4-1") or base.range_offsets
            elif uname == "棘刺":
                # 棘刺：至高之术(攻击回复15 -> 3-3大范围 攻+80%/+120% 攻速+32 永续!)
                p_sp_on_atk = True
                p_sk_iv = 15.0
                p_sk_init = 15.0
                p_sk_dur = 999.0
                p_sk_atk_m = 2.10 if u.elite else 1.65
                p_sk_aspd_add = 32.0 if u.elite else 20.0
                p_sk_roffs = self.catalog.ranges.get("3-3") or base.range_offsets
            elif uname == "艾丽妮":
                # 2.8.01 艾丽妮官方作战能力：【伊比利亚】每叠加 2层/精锐1层，本干员攻击力 +1% + 判决(250%物伤浮空 + 10连230%群轰!)
                ir_lay = self.layers.get("伊比利亚", 0) + temp_layers_by_cov.get("伊比利亚", 0)
                atk_add += (ir_lay // (1 if u.elite else 2)) * 0.01
                p_sp_on_atk = True
                def_ign = max(def_ign, 0.50 if u.elite else 0.35)
                p_sk_iv = 30.0 if u.elite else 32.0
                p_sk_init = 14.0 if u.elite else 24.0
                p_sk_mult = 8.50 if u.elite else 6.50
                p_sk_tgts = 5
                p_sk_arts = False
                p_sk_roffs = self.catalog.ranges.get("x-1") or base.range_offsets
            elif uname == "引星棘刺":
                # 引星棘刺：解构涌潮(炼金单元广域持续法伤 + 友军回血)
                p_sk_iv = 24.0 if u.elite else 27.0
                p_sk_init = 11.0 if u.elite else 15.0
                p_sk_dur = 15.0
                p_sk_atk_m = 1.90 if u.elite else 1.55
                p_sk_tgts_ov = 4
                p_sk_hit_heal_r = 0.20
            elif uname == "慕斯":
                p_sp_on_atk = True
                p_sk_iv = 5.0
                p_sk_init = 5.0
                p_sk_charges_dur = True
                p_sk_mult = 1.60 if u.elite else 1.40
                p_sk_tgts = 1
                p_sk_arts = True
            elif uname == "Miss.Christine":
                p_elem_buildup = max(p_elem_buildup, 0.24 if u.elite else 0.16)
                p_sk_iv = 39.0 if u.elite else 42.0
                p_sk_init = 29.0 if u.elite else 37.0
                p_sk_dur = 20.0
                p_sk_atk_m = 1.55 if u.elite else 1.35
                p_sk_tgts_ov = 4
            elif uname == "凯瑟琳":
                hp_add += 0.35 if u.elite else 0.20
                p_sk_iv = 32.0 if u.elite else 35.0
                p_sk_init = 17.0 if u.elite else 20.0
                p_sk_dur = 30.0
                p_sk_dmg_taken_m = 0.65 if u.elite else 0.75
                p_sk_regen_pct = 0.04
            elif uname == "水灯心":
                # 水灯心官方词条：伤害变为弱点伤害 + 回环射手多段斩击停顿
                p_unit_weakness = True
                p_sp_on_atk = True
                p_decel_dur = max(p_decel_dur, 1.0)
                p_sk_iv = 28.0 if u.elite else 31.0
                p_sk_init = 13.0 if u.elite else 21.0
                p_sk_dur = 25.0
                p_sk_atk_m = 2.05 if u.elite else 1.75
            elif uname == "涤火杰西卡":
                # 涤火杰西卡：哨戒铁卫对空 + 饱和迸射(+270%攻 +65%防 + 炮弹5s眩晕!)
                def_add += 0.45 if u.elite else 0.30
                p_sk_iv = 45.0 if u.elite else 50.0
                p_sk_init = 20.0 if u.elite else 30.0
                p_sk_dur = 28.0
                p_sk_atk_m = 2.85 if u.elite else 2.25
                p_sk_tgts_ov = 2
                p_sk_stun_prob = 0.25
                p_sk_stun_dur = 2.5
                p_sk_dmg_taken_m = 0.72 if u.elite else 0.80
            elif uname == "白铁":
                p_sk_iv = 40.0 if u.elite else 45.0
                p_sk_init = 20.0 if u.elite else 30.0
                p_sk_dur = 30.0
                p_sk_atk_m = 1.65 if u.elite else 1.40
                p_sk_aspd_add = 40.0
                p_sk_tgts_ov = 3
            elif uname == "维娜·维多利亚":
                # 维娜·维多利亚：俱以我之名(+160%攻 + 3目标 + 真实伤害 + 攻速提升!)
                p_sk_iv = 60.0 if u.elite else 65.0
                p_sk_init = 30.0 if u.elite else 40.0
                p_sk_dur = 25.0
                p_sk_atk_m = 2.60 if u.elite else 2.15
                p_sk_aspd_add = 35.0
                p_sk_tgts_ov = 3
                p_sk_true_dmg = True
            elif uname == "酒神":
                # 酒神：空剧场(y-8 +95%攻 + 神经损伤爆发 + 迷狂牢笼控场)
                p_elem_buildup = max(p_elem_buildup, 0.30 if u.elite else 0.22)
                p_decel_dur = max(p_decel_dur, 1.5)
                p_sk_iv = 40.0
                p_sk_init = 22.0 if u.elite else 31.0
                p_sk_dur = 30.0
                p_sk_atk_m = 1.95 if u.elite else 1.65
                p_sk_tgts_ov = 4
                p_sk_stun_prob = 0.30
                p_sk_stun_dur = 1.5
                p_sk_roffs = self.catalog.ranges.get("y-8") or base.range_offsets

            # 通用干员真实技力条回退（源自 operator_profiles.json，确保莎草身前回技力与变形同构体+浓茶转职萨尔贡对全干员生效！）
            if p_sk_iv <= 0.0:
                prof_spc = u.spec.e_sp_cost if u.elite else u.spec.n_sp_cost
                prof_ini = u.spec.e_init_sp if u.elite else u.spec.n_init_sp
                prof_dur = u.spec.e_skill_dur if u.elite else u.spec.n_skill_dur
                prof_on_atk = u.spec.e_sp_on_atk if u.elite else u.spec.n_sp_on_atk
                if prof_spc > 0.0:
                    p_sk_iv = prof_spc
                    p_sk_init = max(0.0, prof_spc - prof_ini)
                    p_sk_dur = min(999.0, prof_dur)
                    p_sp_on_atk = prof_on_atk
                    p_sk_charges_dur = (p_sk_dur <= 0.0)
                elif is_sargon_unit:
                    p_sk_iv = 20.0 if u.elite else 24.0
                    p_sk_init = 8.0
                    p_sk_dur = 12.0

            lone_init_sp = 15.0 if ("独行" in active_map and "独行" in ucovs) else 0.0
            jueji_sp_m = 0.70 if (u.elite and active_map.get("绝技", 0) >= 2 and uname != "锏") else 1.0

            # 结算穿戴的萨尔贡浓茶(+0.15/+0.25/s自然回转)、可靠怀表(-20%/-40%所需技力)、5精锐绝技(-30%技力消耗)、独行(+15初始技力)与迅捷作战粮(同盟约初始技力)
            if p_sk_iv > 0.0:
                if (not p_sp_on_atk) and (not p_sp_on_hit):
                    p_sk_sp_rate += tea_sp_add
                sp_cost_m = watch_sp_mult * jueji_sp_m
                p_sk_iv = max(1.0, p_sk_iv * sp_cost_m)
                p_sk_init = max(0.0, p_sk_init * sp_cost_m - ration_init_sp - lone_init_sp)
            # 3 叙拉古部署后 +(25+0.8*层数) 攻速持续 (32+0.4*层数) 秒，与 6 叙拉古隐匿/真伤一并在 combat_sim 精确按部署计时结算！
            # 3/6伊比利亚 10层持续法伤DOT、至多80%减速与20% 300%法伤弹射已 100% 移入 combat_sim 精确结算！

            # ── 附加盟约精确生效范围（解除 200 假封顶并同步多功能补剂临时层！）─────────────────────────
            if "精准" in active_map:
                lay = min(999, self.layers.get("精准", 0) + temp_layers_by_cov.get("精准", 0))
                applies = ("精准" in ucovs) or (active_map["精准"] >= 2 and not u.spec.is_melee)
                if applies:
                    atk_add += 0.10 + 0.012 * lay
                    if active_map["精准"] >= 2:
                        def_ign = max(def_ign, 0.30)
                        res_ign = max(res_ign, 0.30)
            if "灵巧" in active_map and "灵巧" in ucovs:
                # 官方 V3_1_1：灵巧干员提供满额 +(10+1*层数) 攻速光环（<40 层周围 4 格，>=40 层周围 8 格，均含自身，由 combat_sim 实时结算）
                lay = min(999, self.layers.get("灵巧", 0) + temp_layers_by_cov.get("灵巧", 0))
                p_skillful_aura_aspd = 10.0 + 1.0 * lay
                p_skillful_aura_wide = lay >= 40
            if "奥术" in active_map:
                # 官方 V3_1_1：3 奥术改为每次非元素受击固定法抗 -1（最低 max(-100, -(30+0.05*L))，由 combat_sim 实时结算，不再叠加假百分比穿抗）
                lay = min(999, self.layers.get("奥术", 0) + temp_layers_by_cov.get("奥术", 0))
                if "奥术" in ucovs:
                    extra_arts += 0.20 + 0.004 * lay
                    if active_map["奥术"] >= 2:
                        reveals = True
            if "突袭" in active_map and "突袭" in ucovs:
                lay = min(999, self.layers.get("突袭", 0) + temp_layers_by_cov.get("突袭", 0))
                atk_add += 0.25 + 0.010 * lay
                hp_add += 0.25 + 0.010 * lay
            if "迅捷" in active_map:
                # 官方 V3_1_1（act1autochess_bond_eff_swift）：严格仅在技能结束时以 min(1.0, 0.20+0.0035*L) 概率回技力（迅捷 12，>=40 层全员额外 +15），严禁任何假 skill_mult 膨胀！
                lay = min(999, self.layers.get("迅捷", 0) + temp_layers_by_cov.get("迅捷", 0))
                if "迅捷" in ucovs or lay >= 40:
                    p_swift_prob = min(1.0, 0.20 + 0.0035 * lay)
                    p_swift_refund = (12.0 if "迅捷" in ucovs else 0.0) + (15.0 if lay >= 40 else 0.0)
            if "独行" in active_map and "独行" in ucovs:
                # 严格仅加成唯一独行干员本人 +60% 攻血！
                atk_add += 0.60
                hp_add += 0.60
            if "绝技" in active_map and u.elite:
                # 官方 V3_1_1：3 精锐 +30% 攻；5 精锐技力消耗 -30%（jueji_sp_m=0.70 已在上方结算，不再重复乘 skill_mult）
                atk_add += 0.30
            if "协防干员" in active_map and "协防干员" in ucovs:
                dmg_mult *= (1.40 if u.elite else 1.20)

            if u.elite:
                atk_add += elite_extra_atk
                hp_add += elite_extra_hp
                aspd_add += elite_extra_aspd

            # 严禁把最终伤害乘区 dmg_mult 乘进面板攻击 eff_atk（否则引发假破甲、医疗奶量翻倍、附伤/元素暴涨）！
            eff_atk = base_atk_val * max(0.3, 1.0 + atk_add)
            if skadi_inspire_atk > 0.0 and uname != "浊心斯卡蒂":
                eff_atk += skadi_inspire_atk * (1.25 if "阿戈尔" in ucovs else 1.0)
                regen_extra += skadi_inspire_regen
            eff_hp = base_hp_val * max(0.3, 1.0 + hp_add)
            eff_def = bare_def * max(0.3, 1.0 + def_add) + def_flat_add
            eff_res = min(90.0, base.res + res_flat_add)
            eff_aspd = max(20.0, min(600.0, base.aspd + aspd_add))
            if uname == "极光":
                regen_extra += eff_hp * 0.03
            elif uname == "艾丝黛尔":
                regen_extra += eff_hp * (0.025 if u.elite else 0.015)
            elif uname == "森蚺":
                regen_extra += eff_hp * 0.02
            elif uname == "百炼嘉维尔":
                regen_extra += eff_hp * (0.04 if u.elite else 0.03)
            if sa_regen_pct > 0.0 and ("谢拉格" in ucovs):
                regen_extra += eff_hp * sa_regen_pct
            if gladiia_regen_pct > 0.0 and ("阿戈尔" in ucovs):
                regen_extra += eff_hp * gladiia_regen_pct
            if p_pegasus_regen_pct > 0.0:
                regen_extra += eff_hp * p_pegasus_regen_pct
            has_explicit_dyn_skill = (
                p_sk_atk_m > 1.001
                or p_sk_mult > 0.0
                or p_sk_tgts_ov > 0
                or p_sk_aspd_add > 0.0
                or p_sk_extra_arts_r > 0.0
                or p_sk_true_dmg
                or p_sk_end_aoe_m > 0.0
            )
            if p_sf_override is not None:
                final_sf = p_sf_override
            elif has_explicit_dyn_skill:
                # 已手写动态持续/周期技能的干员统一将普攻基线设为 1.0，彻底杜绝与离线 skillFactor 平方双算！
                final_sf = 1.0
            else:
                final_sf = base.skill_factor * skill_mult
            if base.is_healer and not p_incant_medic:
                # 防止 Mon3tr 等输出向 profile skillFactor(4.46) 造成纯医疗普攻单跳 6400 奶量溢出
                final_sf = min(1.80, final_sf)

            specs.append(
                CombatUnitSpec(
                    name=base.name,
                    tier=base.tier,
                    elite=base.elite,
                    is_melee=base.is_melee,
                    is_healer=base.is_healer,
                    is_arts=base.is_arts,
                    atk=eff_atk,
                    hp=eff_hp,
                    defense=eff_def,
                    res=eff_res,
                    interval=base.interval,
                    aspd=eff_aspd,
                    block=(p_block_override if p_block_override is not None else (base.block + extra_block)),
                    skill_factor=final_sf,
                    regen_flat=base.regen_flat + team_regen_bonus + regen_extra,
                    no_heal=base.no_heal,
                    range_id=base.range_id,
                    range_offsets=base.range_offsets,
                    priority_score=base.priority_score,
                    anti_air=base.anti_air,
                    max_targets=max_tgts_override,
                    def_ignore_ratio=def_ign,
                    res_ignore_ratio=res_ign,
                    extra_arts_ratio=extra_arts,
                    dmg_taken_mult=dmg_taken,
                    redeploy_sec=redeploy,
                    reveals_invis=reveals,
                    weakness_damage=p_unit_weakness,
                    is_defender=(u.spec.profession == "重装"),
                    is_kjerag=is_kjerag_unit,
                    chill_on_hit_prob=chill_prob,
                    chill_on_hit_dur=chill_dur,
                    first_hit_chill_dur=first_hit_chill,
                    periodic_skill_iv=p_sk_iv,
                    periodic_skill_init_cd=p_sk_init,
                    periodic_skill_sp_rate=p_sk_sp_rate,
                    periodic_skill_mult=p_sk_mult,
                    periodic_skill_targets=p_sk_tgts,
                    periodic_skill_arts=p_sk_arts,
                    periodic_skill_chill_dur=p_sk_chill_dur,
                    periodic_skill_chill_layers=p_sk_chill_layers,
                    periodic_skill_strip_invis=p_sk_strip_invis,
                    frozen_atk_mult=frozen_atk_m,
                    aurora_mode=aurora_m,
                    non_moving_atk_mult=non_moving_m,
                    aura_def_mult=aura_def_m,
                    aura_res_sub=aura_res_s,
                    aura_fragile_base=aura_frag_b,
                    aura_fragile_chilled=aura_frag_c,
                    aura_fragile_frozen=aura_frag_f,
                    cheat_death_freeze_dur=cheat_death_frz,
                    reflect_chill_dur=reflect_chill,
                    snowfield_iv=snowfield_iv,
                    witness_freeze=witness_frz,
                    witness_freeze_sp=witness_frz_sp,
                    is_sargon=is_sargon_unit,
                    periodic_skill_dur=p_sk_dur,
                    skill_charges_during_dur=p_sk_charges_dur,
                    sp_on_attack=p_sp_on_atk,
                    skill_active_aspd_sub=p_sk_active_aspd_sub,
                    skill_attack_stun_prob=p_sk_stun_prob,
                    skill_attack_stun_dur=p_sk_stun_dur,
                    front_ally_sp_on_skill=p_front_sp,
                    heal_self_on_skill_ratio=p_heal_self,
                    reflect_phys_def_ratio=p_reflect_def,
                    witness_stun_8adj=p_witness_stun,
                    skill_range_offsets=p_sk_roffs,
                    sargon_stack_on_cast=p_sargon_on_cast,
                    sargon_stack_cap=p_sargon_cap,
                    zhenyan_atk_per_5=p_zy_atk_per_5,
                    duelist_sp_mode=p_duelist_sp,
                    skill_extra_block=(p_sk_extra_blk + extra_block if (p_liberator_mode and p_block_override == 0) else p_sk_extra_blk),
                    skill_self_regen_pct=p_sk_regen_pct,
                    skill_end_self_stun=p_sk_end_stun,
                    skill_lifesteal=p_sk_lifesteal,
                    incantation_medic=p_incant_medic,
                    sargon_vigor_aspd=p_vigor_aspd,
                    unit_covs=tuple(ucovs),
                    extra_true_ratio=extra_true,
                    is_kazimierz=is_kazimierz_unit,
                    kaz_base_atk=base_atk_val,
                    is_leithanien=is_leithanien_unit,
                    kaz_flag_dmg_mult=p_kaz_flag_m,
                    leithanien_drum_sp=p_drum_sp,
                    witness_kill_in_range=p_witness_kill,
                    kill_reduce_redeploy_sec=p_kill_red_cd,
                    summon_kaz_on_death=p_summon_kaz,
                    death_bench_cd_reduce_ratio=p_death_bench_cd_r,
                    is_raid_unit=is_raid_unit_flag,
                    deploy_def_bonus=p_dep_def_b,
                    deploy_def_dur=p_dep_def_d,
                    deploy_extra_block=p_dep_blk,
                    deploy_extra_block_dur=p_dep_blk_d,
                    deploy_shields=p_dep_shields,
                    liberator_mode=p_liberator_mode,
                    deploy_atk_mult=p_dep_atk_m,
                    deploy_atk_dur=p_dep_atk_d,
                    mlynar_true_aura_ratio=p_mlynar_true_r,
                    skill_atk_mult=p_sk_atk_m,
                    skill_targets_override=p_sk_tgts_ov,
                    skill_aspd_add=p_sk_aspd_add,
                    skill_dmg_taken_mult=p_sk_dmg_taken_m,
                    skill_global_blocked=p_sk_global_blk,
                    skill_anti_air=p_sk_anti_air,
                    skill_extra_arts_ratio=p_sk_extra_arts_r,
                    skill_hit_heal_ratio=p_sk_hit_heal_r,
                    skill_end_aoe_mult=p_sk_end_aoe_m,
                    sp_on_hit=p_sp_on_hit,
                    decel_slow_dur=p_decel_dur,
                    skill_barrier_dmg_mult=p_sk_bar_dmg_m,
                    unyielding_revive_prob=unyielding_rev_p if base.is_melee else 0.0,
                    is_aegir=is_aegir_unit,
                    aegir_base_atk=(u.spec.e_atk if u.elite else u.spec.n_atk),
                    aegir_base_block=(u.spec.e_block if u.elite else u.spec.n_block),
                    aegir_deploy_aspd_div=p_aegir_aspd_div,
                    aegir_deploy_atk_div=p_aegir_atk_div,
                    aegir_death_sp_8adj=p_aegir_death_sp,
                    aegir_slow_aura_div=p_aegir_slow_div,
                    witness_aegir_deploy_in_range=p_witness_aegir_dep,
                    skill_unkillable=p_sk_unkillable,
                    is_yan=is_yan_unit,
                    is_siracusa=is_siracusa_unit,
                    is_iberia=is_iberia_unit,
                    yan_dagger_per_cast=p_yan_dagger_pc,
                    siracusa_suit_adj_aspd=p_sira_suit_adj,
                    victoria_sturdy_dur=p_vic_sturdy,
                    victoria_tremor_prob=p_vic_tremor,
                    victoria_elec_prob=p_vic_elec,
                    victoria_burn_ratio=p_vic_burn,
                    skill_true_dmg=p_sk_true_dmg,
                    elem_buildup_ratio=p_elem_buildup,
                    witness_elem_burst_mode=p_witness_elem_mode,
                    irene_kill_sp_12=p_irene_sp12,
                    place_on_ranged=(base.name in PLACE_ON_RANGED_MELEE_OPS),
                    is_ursus=is_ursus_unit,
                    ursus_block_arts_ratio=p_ursus_block_arts,
                    skillful_aura_aspd=p_skillful_aura_aspd,
                    skillful_aura_wide=p_skillful_aura_wide,
                    dmg_deal_mult=dmg_mult,
                    control_dmg_mult=p_ctrl_dmg_m,
                    paralyze_ignore_ratio=p_paralyze_ign,
                    distant_dmg_mult=p_dist_dmg_m,
                    elem_burst_dmg_mult=p_elem_burst_dmg_m,
                    swift_sp_prob=p_swift_prob,
                    swift_sp_refund=p_swift_refund,
                    equip_lifesteal=p_eq_lifesteal,
                    equip_crit_prob=p_eq_crit_prob,
                    victoria_share_dur=p_vic_share_dur,
                    victoria_share_atk_pct=p_vic_share_atk_pct if p_vic_share_dur > 0.0 else 0.0,
                    victoria_share_aspd=p_vic_share_aspd if p_vic_share_dur > 0.0 else 0.0,
                    victoria_share_extra_arts=p_vic_share_extra_arts if p_vic_share_dur > 0.0 else 0.0,
                    victoria_share_extra_true=p_vic_share_extra_true if p_vic_share_dur > 0.0 else 0.0,
                    victoria_share_crit_prob=p_eq_crit_prob if p_vic_share_dur > 0.0 else 0.0,
                    victoria_share_lifesteal=p_eq_lifesteal if p_vic_share_dur > 0.0 else 0.0,
                )
            )

        # 外勤医疗（Touch）：场上免费参战 1 名预备干员-医疗；场上 >=2 名精锐时自动升级为强力群奶 Touch！
        if source_units is None and self.strategy_id == "band_amedic":
            elites_now = sum(1 for u in self.board if u.elite)
            is_touch = elites_now >= 2
            med_range = self.catalog.ranges.get("3-1") or ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))
            specs.append(
                CombatUnitSpec(
                    name="Touch" if is_touch else "预备干员-医疗",
                    tier=6 if is_touch else 2,
                    elite=is_touch,
                    is_melee=False,
                    is_healer=True,
                    is_arts=False,
                    atk=(920.0 if is_touch else 460.0) * (1.0 + team_atk_pct),
                    hp=(2600.0 if is_touch else 1500.0) * (1.0 + team_hp_pct),
                    defense=240.0 * (1.0 + team_def_pct),
                    res=15.0,
                    interval=2.2 if is_touch else 2.6,
                    aspd=max(20.0, min(600.0, 115.0 + team_aspd_add)),
                    block=1,
                    skill_factor=1.55 if is_touch else 1.2,
                    regen_flat=team_regen_bonus,
                    no_heal=False,
                    range_id="3-1",
                    range_offsets=med_range,
                    priority_score=35.0 if is_touch else 15.0,
                    anti_air=False,
                    max_targets=3 if is_touch else 1,
                    dmg_taken_mult=team_dmg_taken,
                    redeploy_sec=team_redeploy,
                )
            )
        return specs

    def _estimate_team_dps(self) -> float:
        if not self.board:
            return 0.0
        sig = (
            self.strategy_id,
            self.level,
            self.round_num,
            self.map_data.map_id,
            tuple((u.spec.name, u.elite, tuple((eq.spec.name, eq.elite) for eq in u.equips)) for u in self.board),
            tuple(sorted(self.layers.items())) if self.layers else (),
        )
        if self._cached_dps_sig == sig:
            return self._cached_dps_val
        units = self._build_buffed_combat_units()
        act_m = dict(self._active_covenants(self._covenant_counts(self.board)))
        sarg_stage = act_m.get("萨尔贡", 0)
        sarg_lay = min(999, self.layers.get("萨尔贡", 0))
        est_sarg_aspd = min(240.0, 36.0 + 0.65 * sarg_lay) if sarg_stage >= 1 else 0.0
        kaz_stage = act_m.get("卡西米尔", 0)
        kaz_lay = min(999, self.layers.get("卡西米尔", 0))
        est_kaz_atk = min(0.50 + 0.01 * kaz_lay, 0.20 * len(self.board)) if kaz_stage >= 1 else 0.0
        lei_stage = act_m.get("莱塔尼亚", 0)
        lei_lay = min(999, self.layers.get("莱塔尼亚", 0))
        est_lei_aspd = (60.0 + 0.2 * lei_lay) if lei_stage >= 2 else 0.0
        sira_stage = act_m.get("叙拉古", 0)
        sira_lay = min(999, self.layers.get("叙拉古", 0))
        est_sira_aspd = (25.0 + 0.8 * sira_lay) if sira_stage >= 1 else 0.0
        total_dps = 0.0
        for u in units:
            if u.is_healer and not u.incantation_medic:
                continue
            eff_a = min(600.0, u.aspd + (est_sarg_aspd if u.is_sargon else 0.0) + (est_lei_aspd if u.is_leithanien else 0.0) + (est_sira_aspd if u.is_siracusa else 0.0))
            eff_u_atk = u.atk + (u.kaz_base_atk * est_kaz_atk if (kaz_stage >= 1 and u.is_kazimierz) else 0.0)
            kaz_true_m = 1.55 if (kaz_stage >= 2 and u.is_kazimierz) else 1.0
            eff_sf = u.skill_factor
            if eff_sf <= 1.05:
                if u.skill_atk_mult > 1.05:
                    eff_sf = 1.0 + (u.skill_atk_mult - 1.0) * 0.45
                elif u.periodic_skill_mult > 1.0 and u.periodic_skill_iv > 0.0:
                    eff_sf = 1.0 + min(2.0, (u.periodic_skill_mult * u.interval) / max(3.0, u.periodic_skill_iv))
            flag_est = 1.0 + (u.kaz_flag_dmg_mult - 1.0) * 0.5
            total_dps += (eff_u_atk * eff_sf * u.dmg_deal_mult * flag_est * kaz_true_m * (eff_a / 100.0)) / max(0.25, u.interval)
        if sarg_stage >= 2:
            total_dps += 1200.0 + 8.0 * sarg_lay
        if lei_stage >= 1:
            total_dps += (1.30 + 0.01 * lei_lay) * (950.0 if lei_stage >= 2 else 350.0)
        self._cached_dps_sig = sig
        self._cached_dps_val = total_dps
        return total_dps

    def _auto_select_roster(self) -> None:
        """从全部持有干员中选出 deploy_cap 名上场干员（兼顾前排阻挡、医疗、对空、高战力输出与盟约激活）。"""
        all_u = self._all_units()
        cap = self.deploy_cap
        if len(all_u) <= cap:
            self.board = all_u
            self.bench = []
            return

        roster_cov = self._covenant_counts(all_u)
        core_set_r = set(self.catalog.core_covenants)
        chosen: list[UnitInst] = []
        remaining = list(all_u)
        chosen_names: set[str] = set()
        cur_cov: dict[str, int] = {}
        melee_cnt = 0
        healer_cnt = 0
        aa_cnt = 0
        need_aa = 3 if self.current_preview.has_flying else 1

        for _ in range(cap):
            best_idx = 0
            best_score = -1e9
            has_harmony_now = cur_cov.get("调和", 0) >= 1
            for idx, u in enumerate(remaining):
                score = u.combat_power
                if u.spec.name == "伊桑" and (not u.elite) and (not u.equips):
                    # 满编时优先让普通无装伊桑落入整备区，避免挤占主力导致无法立刻售出抽体系卡
                    score -= 18.0 if self.focus_faction else 14.0
                if u.spec.name in chosen_names:
                    # 同名第 2 个单位不提供任何额外盟约人数，微调降权防止挤掉凑 6 核或医疗的关键异名干员
                    score -= 12.0
                else:
                    u_eff_covs = u.effective_covenants()
                    u_has_harmony = "调和" in u_eff_covs
                    for cov in u_eff_covs:
                        th = self.catalog.cov_threshold.get(cov, 3)
                        th2 = self._covenant_stage2_threshold(cov)
                        raw_now = cur_cov.get(cov, 0)
                        c_now = raw_now + (1 if (has_harmony_now and cov in core_set_r and raw_now >= 1) else 0)
                        if cov == "调和":
                            if not has_harmony_now:
                                # 调和干员给全场已有核心盟约 +1 人：若能直接点亮 6 核（尤其专精阵营已有 5 人），给予等同第 6 核的最高优先级！
                                completes_s2 = any(cur_cov.get(fc, 0) == 5 for fc in core_set_r)
                                completes_focus_s2 = bool(self.focus_faction and cur_cov.get(self.focus_faction, 0) == 5)
                                if completes_s2:
                                    score += 95.0 + (45.0 if completes_focus_s2 else 0.0)
                                elif any(roster_cov.get(fc, 0) >= 5 for fc in core_set_r):
                                    score += 75.0
                                else:
                                    score += 25.0
                        elif cov == "独行":
                            if c_now == 0:
                                score += 24.0
                            else:
                                # 独行严格仅 1 人激活：上第 2 名独行干员会直接熄灭独行，给予重罚！
                                score -= 55.0
                        elif th2 is not None and (c_now + 1 == th2 or (u_has_harmony and not has_harmony_now and cov in core_set_r and raw_now + 2 == th2)):
                            score += 85.0 + 0.30 * self.layers.get(cov, 0)
                            if self.focus_faction and cov == self.focus_faction:
                                score += 80.0
                        elif th2 is not None and roster_cov.get(cov, 0) >= th2 and c_now < th2:
                            # 关键修复：手握 6 核（含 5 本家 + 1 调和）或 3 人 2 档完整组件时，优先把组件送齐上场（含第 3 人门槛，绝不因先命中 th==3 降为 +24 而被散卡挤掉第 6 核！）
                            score += 60.0 + 0.22 * self.layers.get(cov, 0)
                            if self.focus_faction and cov == self.focus_faction:
                                score += 60.0
                        elif c_now + 1 == th or (u_has_harmony and not has_harmony_now and cov in core_set_r and raw_now + 2 == th):
                            score += 24.0 + 0.16 * self.layers.get(cov, 0)
                        elif self.focus_faction and cov == self.focus_faction and self.stage2_focus_weight > 0.0 and c_now < 6:
                            score += 22.0 + 0.10 * self.layers.get(cov, 0)
                        elif roster_cov.get(cov, 0) >= th and c_now < th:
                            score += 10.0
                if u.spec.is_melee and not u.spec.is_healer and melee_cnt < min(3, max(1, cap // 3)):
                    score += 7.5
                if u.spec.is_healer and healer_cnt < 1 and cap >= 4:
                    score += 11.0
                if u.spec.anti_air and not u.spec.is_healer and aa_cnt < need_aa:
                    score += 10.0 if self.current_preview.has_flying else 3.5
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

        self.board = chosen
        remaining.sort(key=lambda u: (u.elite, u.spec.tier, u.combat_power), reverse=True)
        bench_picked = remaining[:BENCH_CAPACITY]
        # 官方【卡西米尔】整备区最右侧替补召唤机制（6卡/历阵锐枪芬/耀骑士临光）：
        # 卡西米尔激活或专精时，自动将最强的卡西米尔/突袭替补排至整备区最右侧（bench[-1]），确保击倒接力召唤最强骑士！
        if bench_picked and (
            cur_cov.get("卡西米尔", 0) >= 3
            or self.focus_faction == "卡西米尔"
            or any(u.spec.name in ("历阵锐枪芬", "耀骑士临光") for u in chosen)
        ):
            bench_picked.sort(
                key=lambda u: (
                    1 if ("卡西米尔" in u.effective_covenants()) else (0 if "突袭" in u.effective_covenants() else -1),
                    1 if u.spec.is_melee else 0,
                    1 if u.elite else 0,
                    u.spec.tier,
                    u.combat_power,
                )
            )
        self.bench = bench_picked

    def _acquire_eco_amounts(self, spec_name: str, elite: bool = False) -> tuple[int, int, int]:
        """
        100% 对齐 operators.json (2.8.01 / V3_1_1) 官方原文的 <获得时> 经济基础产出（未乘投资人倍率）：
          返回 (coins, free_refreshes, equip_count)
          - 诗怀雅 / 乌有：普通 1 枚盟约之币，精锐 2 枚盟约之币
          - 奥斯塔：获得 1 次免费刷新（每触发 2 次升级，至多 3 次）
          - 灵知：普通/精锐均 1 次特殊刷新
          - 车尔尼/卡涅利安/耶拉/承曦格雷伊/凯瑟琳/奥尔佳：普通 1 件装，精锐 2 件装（直接合精锐装！）
        """
        if spec_name in ("诗怀雅", "乌有"):
            return (2 if elite else 1, 0, 0)
        if spec_name == "奥斯塔":
            return (0, min(3, 1 + self._aosta_acquire_step // 2), 0)
        if spec_name == "灵知":
            # 官方 V3_1_1：灵知 <获得时> 仅附加下次刷新保底谢拉格（普通 1 / 精锐 2），不赠送免费刷新次数
            return (0, 0, 0)
        eq_name = ACQUIRE_EQUIP_BY_OP.get(spec_name)
        if eq_name and eq_name != "盟约之币":
            return (0, 0, 2 if elite else 1)
        return (0, 0, 0)

    def _trigger_acquire_economy(self, spec: OperatorSpec, mult: int = 1, elite: bool = False) -> None:
        """触发官方 <获得时> 经济/赠装备/免费刷新整备能力（支持精锐双倍与投资人 2x/3x 乘算）。"""
        coins, ref_add, eq_cnt = self._acquire_eco_amounts(spec.name, elite=elite)
        if coins > 0:
            self.money += coins * mult
        if eq_cnt > 0:
            if spec.name == "凯瑟琳":
                # 凯瑟琳官方原文：普通获得1件维式重锤（小概率特殊重锤）；精锐获得1件特殊维式重锤（小概率终极维式重锤）！
                sp_hammers = [self.catalog.equipments[h] for h in SPECIAL_VICTORIA_HAMMERS if h in self.catalog.equipments]
                base_h = self.catalog.equipments.get("维式重锤")
                ult_h = self.catalog.equipments.get("终极维式重锤")
                for _ in range(mult):
                    if elite:
                        if ult_h is not None and self._equipment_rng.random() < 0.20:
                            self._acquire_equipment(ult_h)
                        elif sp_hammers:
                            self._acquire_equipment(self._equipment_rng.choice(sp_hammers))
                        elif base_h is not None:
                            self._acquire_equipment(base_h)
                    else:
                        if sp_hammers and self._equipment_rng.random() < 0.20:
                            self._acquire_equipment(self._equipment_rng.choice(sp_hammers))
                        elif base_h is not None:
                            self._acquire_equipment(base_h)
            elif spec.name == "承曦格雷伊":
                # 2.8.01 承曦格雷伊官方原文：<获得时>获得一件(精锐两件)灵巧涡轮手套、精准狙击镜或随身身份牌
                greyy_pool = [
                    self.catalog.equipments[n]
                    for n in ("灵巧涡轮手套", "精准狙击镜", "随身身份牌")
                    if n in self.catalog.equipments
                ]
                if greyy_pool:
                    for _ in range(eq_cnt * mult):
                        self._acquire_equipment(self._equipment_rng.choice(greyy_pool))
            else:
                eq_name = ACQUIRE_EQUIP_BY_OP.get(spec.name)
                if eq_name and eq_name in self.catalog.equipments:
                    eq_spec = self.catalog.equipments[eq_name]
                    for _ in range(eq_cnt * mult):
                        self._acquire_equipment(eq_spec)
        if ref_add > 0:
            if spec.name == "奥斯塔":
                for _ in range(mult):
                    step_ref = min(3, 1 + self._aosta_acquire_step // 2)
                    self._aosta_acquire_step += 1
                    self.free_refreshes += step_ref
            else:
                self.free_refreshes += ref_add * mult
        if spec.name == "灵知":
            min_kj = 2 if elite else 1
            for _ in range(mult):
                self._gnosis_special_refreshes.append(min_kj)

    def _most_common_covenant(
        self,
        *,
        exclude_name: str | None = None,
        prefer_active: bool = True,
    ) -> str | None:
        """
        返回当前人数最多的可抽取盟约（严格对齐官方 SERVER_MOST_BOND 规则）：
          1. 剔除官方 noSelect=True / chessCnt=0 的【绝技】；
          2. 仅保留当前 <=level 卡池中实际存在可抽干员（若指定 exclude_name 则排除自身）的盟约；
          3. 场上已有激活盟约时优先在已激活盟约中比较人数，未激活任何盟约时回退到全部有效盟约；
          4. 同人数依次按「核心盟约优先 → 当前叠层更高 → 专精阵营优先」打破平局。
        """
        counts = self._covenant_counts()
        if not counts:
            return None
        drawable_covs: set[str] = set()
        for t in range(1, self.level + 1):
            for op in self.allowed_ops_by_tier.get(t, ()):
                if exclude_name and op.name == exclude_name:
                    continue
                drawable_covs.update(op.all_covenants)
        cands = [
            (cov, cnt)
            for cov, cnt in counts.items()
            if cnt > 0 and cov not in UNSELECTABLE_COVENANTS and (not drawable_covs or cov in drawable_covs)
        ]
        if not cands:
            cands = [(cov, cnt) for cov, cnt in counts.items() if cnt > 0 and cov not in UNSELECTABLE_COVENANTS]
        if not cands:
            return None
        if prefer_active:
            active_set = {cov for cov, _ in self._active_covenants(counts)}
            active_cands = [kv for kv in cands if kv[0] in active_set]
            if active_cands:
                cands = active_cands
        core_set = set(self.catalog.core_covenants)
        return max(
            cands,
            key=lambda kv: (
                kv[1],
                1 if kv[0] in core_set else 0,
                self.layers.get(kv[0], 0),
                1 if (self.focus_faction and kv[0] == self.focus_faction) else 0,
            ),
        )[0]

    def _ethan_draw_pool(self) -> tuple[str | None, list[OperatorSpec]]:
        """伊桑 <售出时> 真实定向抽卡池（普通与精锐官方均随机给 1 名不高于当前本数、非自身的最高人数盟约干员）。"""
        top_cov = self._most_common_covenant(exclude_name="伊桑", prefer_active=True)
        pool = [
            o
            for t in range(1, self.level + 1)
            for o in self.allowed_ops_by_tier.get(t, ())
            if o.name != "伊桑" and (top_cov is None or top_cov in o.all_covenants)
        ]
        if not pool:
            pool = [
                o
                for t in range(1, self.level + 1)
                for o in self.allowed_ops_by_tier.get(t, ())
                if o.name != "伊桑"
            ]
        return top_cov, pool

    def ethan_virtual_covenant(self) -> str | None:
        """
        动态判定伊桑在商店/整备决策中的「等效抽卡核心阵营」（绝不计入真实场上羁绊人数，不破坏 3/6 核激活规则）：
          - 要求调度中心等级 >= 2；
          - 当前人数最多（优先已激活、排除绝技）盟约属于 10 大核心阵营且未被本局 Ban 掉时返回该阵营，否则返回 None。
        """
        if self.level < 2:
            return None
        top_cov = self._most_common_covenant(exclude_name="伊桑", prefer_active=True)
        if top_cov and top_cov in self.catalog.core_covenants and top_cov not in self.banned_core:
            return top_cov
        return None

    def _current_investor_mult(self, counts: dict[str, int] | None = None) -> int:
        """查询当前局势下【投资人】盟约对『获得时』特质的真实触发倍率（1x / 2x / 100层3x）。"""
        if counts is None:
            counts = self._covenant_counts()
        active_map = dict(self._active_covenants(counts))
        if "投资人" in active_map:
            return 3 if self.layers.get("投资人", 0) >= 100 else 2
        return 1

    def _card_dynamic_economy(
        self,
        card: ShopCard,
        eff_price: int,
        inv_mult: int,
    ) -> tuple[float, float, float, float]:
        """
        V6.1 动态经济账本（严格联动当前折后价 + 投资人倍率 + 合成精锐双倍获得时，彻底区分印钞/保本/延迟/亏钱买装）：
          返回 (net_cash_norm, free_ref_norm, delayed_eco_norm, equip_gain_norm)
            1. net_cash_norm:    当回合买入后立刻卖掉的即时净现金流 / 4.0（带正负号！无投资人单买乌有=-0.25，合精锐第3张乌有=0.0，2x单买=0.0，2x合精锐=+0.50）
            2. free_ref_norm:    获得时实际可拿免费刷新数 / 6.0（忍冬/奥斯塔/灵知联动精锐与投资人）
            3. delayed_eco_norm: 延迟/跨回合经济与售出/休整产资源期望 / 2.0（波登可/玛恩纳卡西米尔/海沫/伊桑/吉星/白铁/酒神/异客/歌蕾蒂娅/机械师）
            4. equip_gain_norm:  获得时实际赠送的非币装备件数 / 3.0（车尔尼/耶拉等单买 1x=1/3，合精锐或 2x=2/3 直合精锐装）
        """
        if card.kind == "operator" and card.op_spec is not None:
            op = card.op_spec
            need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
            will_merge = self._count_non_elite(op.name) >= need_m
            coins_base, ref_base, eq_base = self._acquire_eco_amounts(op.name, elite=will_merge)
            imm_gold = coins_base * inv_mult
            if op.name == "温蒂":
                sell_back = 6 if will_merge else 3
            elif op.name == "铸铁":
                sell_back = 4 if will_merge else 2
            else:
                sell_back = 1
            net_cash_now = imm_gold + sell_back - eff_price

            ref_add = ref_base * inv_mult
            eq_cnt = eq_base * inv_mult

            delayed = 0.0
            if op.name in ("波登可", "褐果", "老鲤"):
                delayed += 2.0 if will_merge else 1.0
            elif op.name in ("海沫", "宴"):
                delayed += 1.0
            elif op.name in ("伊桑", "吉星"):
                delayed += 1.0 if (will_merge and op.name == "吉星") else 0.75
            elif op.name == "异客":
                delayed += 1.0 if will_merge else 0.5
            elif op.name in ("歌蕾蒂娅", "机械师", "铃兰"):
                delayed += 1.5 if (will_merge and op.name == "铃兰") else 1.0
            elif op.name in ("白铁", "酒神"):
                delayed += 1.25 if (will_merge and op.name == "酒神") else 0.75
            if (
                not self.in_promo_shop
                and self.strategy_id == "band_mlynar"
                and "卡西米尔" in op.core_covenants
                and self._mlynar_gold_this_round < 3
            ):
                delayed += 1.0

            return (
                max(-1.0, min(1.0, net_cash_now / 4.0)),
                min(6.0, float(ref_add)) / 6.0,
                min(2.0, delayed) / 2.0,
                min(3.0, float(eq_cnt)) / 3.0,
            )

        if card.kind == "equipment" and card.eq_spec is not None:
            imm_gold = 1 if card.eq_spec.is_coin else 0
            net_cash_now = imm_gold - eff_price
            return (
                max(-1.0, min(1.0, net_cash_now / 4.0)),
                0.0,
                0.0,
                0.0,
            )

        return (0.0, 0.0, 0.0, 0.0)

    def _try_apply_sargon_upgrade_discount(self) -> None:
        """
        官方『沙洲梦魇』(band_sargon)：
          - 未达到 <在场6名不同【萨尔贡】干员> 前：当前调度中心等级获得 3 名【萨尔贡】干员后使当前升本消耗 -3（每个等级至多生效 1 次）；
          - 达到 <在场6名不同【萨尔贡】干员> 后：策略效果替换为战斗内萨尔贡干员开技能使全体萨尔贡攻击力增加，不再减免升本费用！
        """
        if self.strategy_id != "band_sargon" or self.level >= 6 or self._sargon_discount_level >= self.level:
            return
        active_board = dict(self._active_covenants(self._covenant_counts(self.board)))
        if active_board.get("萨尔贡", 0) >= 2:
            return
        if self._sargon_buys >= 3:
            self._sargon_discount_level = self.level
            self.upgrade_cost = max(0, self.upgrade_cost - 3)

    def _add_operator(self, spec: OperatorSpec, *, allow_promo: bool = True) -> tuple[bool, int]:
        self._take_from_pool(spec.name, 1)
        self._ops_acquired_this_round += 1
        is_sargon_acq = "萨尔贡" in spec.all_covenants
        counts_before = self._covenant_counts()
        active_map = dict(self._active_covenants(counts_before))
        active_set = set(active_map.keys())
        # 投资人盟约：『获得时』类特质触发 2 次（达到 100 层触发 3 次）
        inv_mult = self._current_investor_mult(counts_before)

        need_existing = 1 if spec.name in TWO_MERGE_ELITE_OPS else 2
        non_b = [u for u in self.board if u.spec.name == spec.name and not u.elite]
        non_k = [u for u in self.bench if u.spec.name == spec.name and not u.elite]
        will_merge = (len(non_b) + len(non_k)) >= need_existing

        # 官方实机机制：第 3 张合成精锐时吞掉第 3 张普通获得时，改为结算精锐形态的 <获得时>（双倍叠层与双倍经济/赠装/刷新！）
        gained_layers = self._apply_stack_rules(
            "acquire",
            [UnitInst(spec=spec, elite=will_merge)],
            active_set,
            mult_override=inv_mult,
        )
        self._trigger_acquire_economy(spec, mult=inv_mult, elite=will_merge)
        if gained_layers > 0:
            self.money += self._update_layer_milestones(active_map)

        if will_merge:
            inherited_eq: list[EquipInst] = []
            removed = 0
            for u in list(non_b):
                if removed >= need_existing:
                    break
                inherited_eq.extend(u.equips)
                self.board.remove(u)
                removed += 1
            for u in list(non_k):
                if removed >= need_existing:
                    break
                inherited_eq.extend(u.equips)
                self.bench.remove(u)
                removed += 1
            # 官方 V3_1_1 规则：干员三合一（含星极二合一）晋升精锐时，被合并干员身上的全部装备卸载回装备区并自动触发同名/天马合成！
            # 仅当装备区满 10 格且无法原地合并时，兜底暂留新精锐身上防止精锐装无声丢失
            elite_unit = UnitInst(spec=spec, elite=True, equips=[])
            for eq_i in inherited_eq:
                if not self._return_equip_to_bag(eq_i) and len(elite_unit.equips) < MAX_EQUIPS_PER_UNIT:
                    elite_unit.equips.append(eq_i)
            if len(self.board) < self.deploy_cap:
                self.board.append(elite_unit)
            elif len(self.bench) < BENCH_CAPACITY:
                self.bench.append(elite_unit)
            else:
                self.board.append(elite_unit)
            self.total_elites_merged += 1
            self._auto_select_roster()
            if is_sargon_acq:
                self._sargon_buys += 1
                self._try_apply_sargon_upgrade_discount()
            if gained_layers > 0:
                self.money += self._update_layer_milestones()
            if allow_promo:
                # 若当前已处于晋升三选一界面，按合成瞬间当前本数 self.level 排队防覆盖；否则立刻弹出 min(6, level+1) 阶三选一
                promo_base_lvl = int(self.level)
                if self.in_promo_shop:
                    self._pending_promo_tiers.append(promo_base_lvl)
                else:
                    self._open_promo_shop(promo_base_lvl)
                # 二重奏（复奏）：每回合首次精锐合成固定给 2 次晋升三选一（1 次正常 + 1 次额外排队，绝不丢连环晋升！）
                if self.strategy_id == "band_bonus" and not self._bonus_used_this_round:
                    self._bonus_used_this_round = True
                    self._pending_promo_tiers.append(promo_base_lvl)
            return True, gained_layers

        new_unit = UnitInst(spec=spec, elite=False)
        if len(self.board) < self.deploy_cap:
            self.board.append(new_unit)
        elif len(self.bench) < BENCH_CAPACITY:
            self.bench.append(new_unit)
        self._auto_select_roster()
        if is_sargon_acq:
            self._sargon_buys += 1
            self._try_apply_sargon_upgrade_discount()
        if gained_layers > 0:
            self.money += self._update_layer_milestones()
        return False, gained_layers

    def _acquire_equipment(self, eq: EquipmentSpec) -> tuple[bool, int]:
        """购买装备进入第 4 行装备区：官方消耗品即时生效；同名普通装备 2 合 1 自动合成精锐装备！"""
        if eq.is_coin:
            self.money += 1
            return False, 0
        if eq.is_id_card:
            target = max(self._all_units(), key=lambda u: u.combat_power, default=None)
            if target is not None:
                active_id_set = {c for c, _ in self._active_covenants(self._covenant_counts())}
                cand_covs = [c for c in target.effective_covenants() if c not in NON_STACKABLE_COVENANTS]
                pick_c = next((c for c in cand_covs if c in active_id_set), cand_covs[0] if cand_covs else None)
                if pick_c is not None:
                    self.layers[pick_c] = self.layers.get(pick_c, 0) + 3
                    self.money += self._update_layer_milestones()
                    return False, 3
            return False, 0
        # 官方消耗型经济道具（装备时销毁）：精打细算玩偶(每回合+1金) / 见钱眼开玩偶(下回合+2金) / 驮兽储蓄罐(随机+1~6金)
        if eq.name == "精打细算玩偶":
            self._doll_per_round_gold += 1
            return False, 0
        if eq.name == "见钱眼开玩偶":
            self._pending_sell_gold += 2
            return False, 0
        if eq.name == "驮兽储蓄罐":
            self.money += self.rng.randint(1, 6)
            return False, 0
        # 官方 6 阶消耗神器「人事部文档」：装备时销毁，最大可部署人数变为 9（未触发前全回合均为 8！）
        if eq.name == "人事部文档":
            self._deploy_cap = MAX_DEPLOY_CAP
            return False, 0
        # 官方消耗型定向招募道具（装备时销毁，不再白占装备格！）：简易通讯机 / 寻呼模块 / 人事部记录
        if eq.name in ("简易通讯机", "寻呼模块", "人事部记录"):
            target_cov = self.focus_faction or self._most_common_covenant()
            pool_cov = [
                o
                for t in range(1, self.level + 1)
                for o in self.allowed_ops_by_tier[t]
                if target_cov and target_cov in o.all_covenants
            ]
            if not pool_cov:
                pool_cov = [o for t in range(1, self.level + 1) for o in self.allowed_ops_by_tier[t]]
            if eq.name == "简易通讯机" and pool_cov:
                # 严格按共享有限牌库抽取并允许触发三连晋升三选一
                picked_comm = self._weighted_draw_op(pool_cov, fallback_uniform=True)
                if picked_comm is not None:
                    self._add_operator(picked_comm, allow_promo=True)
            elif eq.name == "寻呼模块" and pool_cov:
                # 从至多 3 名同盟约候选中免费择优获取 1 名（按有限牌库无放回抽取，并允许触发三连晋升）
                cands = self._weighted_sample_distinct_ops(pool_cov, min(3, len(pool_cov)))
                owned_names = {u.spec.name for u in self._all_units()}
                best_pick = max(cands, key=lambda o: (o.name not in owned_names, o.tier, o.normal_power))
                self._add_operator(best_pick, allow_promo=True)
            elif eq.name == "人事部记录":
                self.free_refreshes += 1
            return False, 0

        # 官方 5 阶消耗品「拟态物质」（异客休整小概率发现）：装备时销毁，若已拥有至少2名该初始干员则再获得1名该初始干员（直合精锐并触发晋升三选一！），否则按有限牌库随机获得1名同阶干员！
        if eq.name == "拟态物质":
            pair_specs: dict[str, OperatorSpec] = {}
            for u_p in self._all_units():
                if (not u_p.elite) and self._count_non_elite(u_p.spec.name) >= 2:
                    pair_specs[u_p.spec.name] = u_p.spec
            if pair_specs:
                best_pair = max(
                    pair_specs.values(),
                    key=lambda o: (
                        bool(self.focus_faction and self.focus_faction in o.core_covenants),
                        o.tier,
                        o.normal_power,
                    ),
                )
                self._add_operator(best_pair, allow_promo=True)
            else:
                ref_u = max(
                    self._all_units(),
                    key=lambda u_r: (not u_r.elite, u_r.spec.tier, u_r.combat_power),
                    default=None,
                )
                tgt_t = ref_u.spec.tier if ref_u is not None else min(6, max(1, self.level))
                pool_m = self.allowed_ops_by_tier.get(tgt_t) or self.catalog.ops_by_tier.get(tgt_t) or self.allowed_ops_by_tier[1]
                if pool_m:
                    picked_m = self._weighted_draw_op(pool_m, fallback_uniform=True)
                    if picked_m is not None:
                        self._add_operator(picked_m, allow_promo=True)
            return False, 0

        # 官方组合神器：『天马之盔』+『天马之枪』同时持有时自动组合为『天马之耀』！
        if eq.name in ("天马之盔", "天马之枪") and "天马之耀" in self.catalog.equipments:
            partner_name = "天马之枪" if eq.name == "天马之盔" else "天马之盔"
            glory_spec = self.catalog.equipments["天马之耀"]
            for bi_p, existing_p in enumerate(self.equip_bag):
                if existing_p.spec.name == partner_name:
                    self.equip_bag[bi_p] = EquipInst(spec=glory_spec, elite=False)
                    self.total_equip_merged += 1
                    return True, 0
            for u_p in self._all_units():
                for ei_p, worn_p in enumerate(u_p.equips):
                    if worn_p.spec.name == partner_name:
                        u_p.equips[ei_p] = EquipInst(spec=glory_spec, elite=False)
                        self.total_equip_merged += 1
                        return True, 0

        # 检查装备区及干员已穿戴装备是否已有同名普通装备 -> 自动二合一合成精锐装备！（变形同构体/拟态物质/天马系列官方无精锐版本，不合并）
        if eq.name not in NON_ELITE_EQUIPS:
            for existing in self.equip_bag:
                if existing.spec.name == eq.name and not existing.elite:
                    existing.elite = True
                    self.total_equip_merged += 1
                    return True, 0
            for u_eq in self._all_units():
                for worn_eq in u_eq.equips:
                    if worn_eq.spec.name == eq.name and not worn_eq.elite:
                        worn_eq.elite = True
                        self.total_equip_merged += 1
                        return True, 0

        if len(self.equip_bag) < EQUIP_BAG_CAPACITY:
            self.equip_bag.append(EquipInst(spec=eq, elite=False))
        return False, 0

    @staticmethod
    def _ice_driver_key(u: UnitInst) -> tuple[int, float, int, int, float]:
        """评估『谢拉格不融冰』最佳高频/多目标寒冷驾驶员优先级（灵知/圣聆初雪/凛御银灰/银灰/锏/初雪/耶拉/雪猎及高频群攻主C优先）。"""
        s = u.spec
        is_prime_kj_driver = 1 if s.name in ("圣聆初雪", "灵知", "凛御银灰", "银灰", "锏", "初雪", "耶拉", "雪猎") else 0
        hit_rate = float(s.max_targets) * ((s.e_aspd if u.elite else s.n_aspd) / 100.0) / max(0.45, s.e_interval if u.elite else s.n_interval)
        return (is_prime_kj_driver, hit_rate, 1 if u.elite else 0, s.tier, u.combat_power)

    @staticmethod
    def _sargon_tea_driver_key(u: UnitInst) -> tuple[int, int, int, int, float]:
        """评估『萨尔贡浓茶』(+0.15/+0.25/s技力自然回复)最佳佩戴者优先级：自动回复型萨尔贡高频技能手优先（攻击回复的真言次之）。"""
        s = u.spec
        is_fast_sargon_caster = (
            2
            if s.name in ("异客", "鸿雪", "莎草", "卡涅利安", "佩佩", "至简", "娜仁图亚")
            else (1 if ("萨尔贡" in s.all_covenants and s.name != "真言") else 0)
        )
        is_sarg = 1 if "萨尔贡" in s.all_covenants else 0
        return (is_fast_sargon_caster, is_sarg, 1 if u.elite else 0, s.tier, u.combat_power)

    @staticmethod
    def _leithanien_drum_driver_key(u: UnitInst) -> tuple[int, int, int, int, float]:
        """评估『莱塔尼亚小鼓』(攻击范围内有单位被击倒+2/+4技力)最佳佩戴者：大范围高频技能核（艾雅法拉/纯烬/黑键/卡涅利安/车尔尼/锏/薇薇安娜）优先！"""
        s = u.spec
        prio = (
            2
            if s.name in ("艾雅法拉", "纯烬艾雅法拉", "卡涅利安", "黑键", "车尔尼", "锏", "薇薇安娜", "折光", "复奏")
            else (1 if (not s.is_healer and s.n_sp_cost > 0.0) else 0)
        )
        is_lei = 1 if "莱塔尼亚" in s.all_covenants else 0
        return (prio, is_lei, 1 if u.elite else 0, s.tier, u.combat_power)

    @staticmethod
    def _kazimierz_flag_driver_key(u: UnitInst) -> tuple[int, int, int, int, float]:
        """评估『卡西米尔竞技旗』(部署后15s伤害135%/160%)最佳佩戴者：高频空降/爆发卡西米尔主C优先！"""
        s = u.spec
        prio = (
            2
            if s.name in ("耀骑士临光", "玛恩纳", "锏", "远牙", "薇薇安娜", "瑕光", "焰尾", "历阵锐枪芬")
            else (1 if (not s.is_healer) else 0)
        )
        is_kaz = 1 if "卡西米尔" in s.all_covenants else 0
        return (prio, is_kaz, 1 if u.elite else 0, s.tier, u.combat_power)

    def _equip_from_bag(self, to_tank: bool) -> bool:
        if not self.equip_bag or not self.board:
            return False
        open_units = [u for u in self.board if len(u.equips) < MAX_EQUIPS_PER_UNIT]
        if not open_units:
            return False

        # 唯有场上已有干员佩戴『变形同构体』且尚有空栏位时，才优先取对应搭档装备完成真实转职！
        has_damaztic_carrier = any(
            any(e.spec.name == "变形同构体" for e in u.equips) for u in open_units
        )
        board_cov_now = self._covenant_counts(self.board)
        focus_emblem_idx = -1
        if has_damaztic_carrier and self.focus_faction and board_cov_now.get(self.focus_faction, 0) < 6:
            for idx_e, e_inst in enumerate(self.equip_bag):
                if TRANSFORM_EQUIP_COVENANT.get(e_inst.spec.name) == self.focus_faction:
                    if focus_emblem_idx < 0 or (e_inst.elite and not self.equip_bag[focus_emblem_idx].elite):
                        focus_emblem_idx = idx_e

        if focus_emblem_idx >= 0:
            eq_idx = focus_emblem_idx
        elif to_tank:
            eq_idx = max(range(len(self.equip_bag)), key=lambda i: self.equip_bag[i].spec.defensive_score(self.equip_bag[i].elite))
        else:
            eq_idx = max(range(len(self.equip_bag)), key=lambda i: self.equip_bag[i].spec.offensive_score(self.equip_bag[i].elite))

        chosen_eq = self.equip_bag[eq_idx]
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
                    any(TRANSFORM_EQUIP_COVENANT.get(e.spec.name) == self.focus_faction for e in u.equips) if self.focus_faction else False,
                    u.elite,
                    u.spec.tier,
                    u.combat_power,
                ),
            )
        elif damaztic_holders:
            role_pool = ([u for u in damaztic_holders if not u.spec.is_healer] or damaztic_holders) if not to_tank else ([u for u in damaztic_holders if u.spec.is_melee] or damaztic_holders)
            target = max(role_pool, key=lambda u: (u.elite, u.spec.tier, u.combat_power))
        elif eq_name == "谢拉格不融冰":
            # 无变形同构体时，谢拉格不融冰无转职效果：直接优先穿给高频/多段/范围技能型『不融冰驾驶员』最大化挂寒触发冻结！
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=self._ice_driver_key)
        elif eq_name == "萨尔贡浓茶":
            # 无变形同构体时，萨尔贡浓茶仅提供 +0.15/+0.25/s 技力自然回复：优先穿给自动回复型萨尔贡技能手高频叠攻速与铺流沙！
            target = max(open_units, key=self._sargon_tea_driver_key)
        elif eq_name == "莱塔尼亚小鼓":
            # 无变形同构体时，莱塔尼亚小鼓无转职效果：优先穿给覆盖击杀区的技能主C/纯烬艾雅法拉吃小节/乐部死亡回技力！
            target = max(open_units, key=self._leithanien_drum_driver_key)
        elif eq_name == "卡西米尔竞技旗":
            # 无变形同构体时，卡西米尔竞技旗无转职效果：优先穿给爆发主C享部署15s 135%/160% 增伤！
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=self._kazimierz_flag_driver_key)
        elif eq_name in ("维式重锤", "终极维式重锤") or eq_name in SPECIAL_VICTORIA_HAMMERS:
            # 维多利亚重锤优先保证每名【维多利亚】干员先穿满第1件激活(125+0.8×层数)%大乘区，其次优先塞给白铁升精锐或主C！
            vic_open = [u for u in open_units if "维多利亚" in u.effective_covenants()]
            cands = vic_open or [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(
                cands,
                key=lambda u: (
                    1 if (u.spec.name == "白铁" and not chosen_eq.elite and eq_name not in NON_ELITE_EQUIPS and self.round_num < TOTAL_ROUNDS) else 0,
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
            target = max(cands, key=lambda u: (1 if (u.spec.name == "白铁" and not chosen_eq.elite and eq_name not in NON_ELITE_EQUIPS and self.round_num < TOTAL_ROUNDS) else 0, 1 if ("维多利亚" in u.effective_covenants() and len(u.equips) == 0 and board_cov_now.get("维多利亚", 0) >= 3) else 0, u.spec.n_block, u.elite, u.combat_power))
        else:
            cands = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(cands, key=lambda u: (1 if ("维多利亚" in u.effective_covenants() and len(u.equips) == 0 and board_cov_now.get("维多利亚", 0) >= 3) else 0, not u.spec.is_melee, u.elite, u.spec.tier, u.combat_power))

        target.equips.append(self.equip_bag.pop(eq_idx))
        return True

    def _auto_equip_leithanien_drum(self) -> bool:
        """战前自动穿戴背包内的『莱塔尼亚小鼓』（车尔尼获得时产出）：有变形同构体时配对转职，常规情况下穿给大范围技能核加速循环！"""
        if not self.equip_bag or not self.board:
            return False
        changed = False
        i = 0
        while i < len(self.equip_bag):
            eq_inst = self.equip_bag[i]
            if eq_inst.spec.name != "莱塔尼亚小鼓":
                i += 1
                continue
            open_units = [u for u in self.board if len(u.equips) < MAX_EQUIPS_PER_UNIT]
            damaztic_non_lei = [
                u for u in open_units
                if any(e.spec.name == "变形同构体" for e in u.equips) and "莱塔尼亚" not in u.effective_covenants()
            ]
            if damaztic_non_lei:
                target = max(damaztic_non_lei, key=lambda u: (not u.spec.is_healer, u.elite, u.spec.tier, u.combat_power))
                target.equips.append(self.equip_bag.pop(i))
                changed = True
                continue
            if not eq_inst.elite:
                merged_worn = False
                for bu in self.board:
                    for worn in bu.equips:
                        if worn.spec.name == "莱塔尼亚小鼓" and not worn.elite:
                            worn.elite = True
                            self.total_equip_merged += 1
                            self.equip_bag.pop(i)
                            changed = True
                            merged_worn = True
                            break
                    if merged_worn:
                        break
                if merged_worn:
                    continue
            if not open_units:
                i += 1
                continue
            target = max(open_units, key=self._leithanien_drum_driver_key)
            target.equips.append(self.equip_bag.pop(i))
            changed = True
        return changed

    def _auto_equip_sargon_tea(self) -> bool:
        """战前自动穿戴背包内的『萨尔贡浓茶』（异客每回合产出）：仅在持有变形同构体时配对转职，常规情况下穿给萨尔贡自动回复技能手加速开技能！"""
        if not self.equip_bag or not self.board:
            return False
        changed = False
        i = 0
        while i < len(self.equip_bag):
            eq_inst = self.equip_bag[i]
            if eq_inst.spec.name != "萨尔贡浓茶":
                i += 1
                continue
            open_units = [u for u in self.board if len(u.equips) < MAX_EQUIPS_PER_UNIT]
            damaztic_non_sg = [
                u for u in open_units
                if any(e.spec.name == "变形同构体" for e in u.equips) and "萨尔贡" not in u.effective_covenants()
            ]
            if damaztic_non_sg:
                target = max(damaztic_non_sg, key=lambda u: (not u.spec.is_healer, u.elite, u.spec.tier, u.combat_power))
                target.equips.append(self.equip_bag.pop(i))
                changed = True
                continue
            if not eq_inst.elite:
                merged_worn = False
                for bu in self.board:
                    for worn in bu.equips:
                        if worn.spec.name == "萨尔贡浓茶" and not worn.elite:
                            worn.elite = True
                            self.total_equip_merged += 1
                            self.equip_bag.pop(i)
                            changed = True
                            merged_worn = True
                            break
                    if merged_worn:
                        break
                if merged_worn:
                    continue
            if not open_units:
                i += 1
                continue
            target = max(open_units, key=self._sargon_tea_driver_key)
            target.equips.append(self.equip_bag.pop(i))
            changed = True
        return changed

    def _auto_equip_kjerag_ice(self) -> bool:
        """战前自动穿戴背包内的『谢拉格不融冰』：仅在持有变形同构体时配对转职，常规情况下优先穿给高频群攻不融冰驾驶员触发双层寒冷冻结！"""
        if not self.equip_bag or not self.board:
            return False
        changed = False
        i = 0
        while i < len(self.equip_bag):
            eq_inst = self.equip_bag[i]
            if eq_inst.spec.name != "谢拉格不融冰":
                i += 1
                continue
            open_units = [u for u in self.board if len(u.equips) < MAX_EQUIPS_PER_UNIT]
            damaztic_non_kj = [
                u for u in open_units
                if any(e.spec.name == "变形同构体" for e in u.equips) and "谢拉格" not in u.effective_covenants()
            ]
            if damaztic_non_kj:
                target = max(damaztic_non_kj, key=lambda u: (not u.spec.is_healer, u.elite, u.spec.tier, u.combat_power))
                target.equips.append(self.equip_bag.pop(i))
                changed = True
                continue
            if (not eq_inst.elite) and not open_units:
                merged_worn = False
                for bu in self.board:
                    for worn in bu.equips:
                        if worn.spec.name == "谢拉格不融冰" and not worn.elite:
                            worn.elite = True
                            self.total_equip_merged += 1
                            self.equip_bag.pop(i)
                            changed = True
                            merged_worn = True
                            break
                    if merged_worn:
                        break
                if merged_worn:
                    continue
            if not open_units:
                i += 1
                continue
            pool_u = [u for u in open_units if not u.spec.is_healer] or open_units
            target = max(pool_u, key=self._ice_driver_key)
            target.equips.append(self.equip_bag.pop(i))
            changed = True
        return changed

    def _score_layer_deltas(
        self,
        before_layers: dict[str, int],
        *,
        active_covenants: set[str] | frozenset[str] | None = None,
    ) -> float:
        """
        V7.1 加权叠层塑形分（彻底清除「助力」叠层刷分漏洞，将精准/奥术/灵巧提至与核心阵营同倍率）：
          - 【助力】权重恒为 0.0（游戏机制照常生效，但奖励彻底归零）；
          - 若传入 active_covenants，仅统计当前已激活盟约的层数增量；
          - 10 大核心阵营 + 【精准/奥术/灵巧】共享高权重（通才 1.2；专精模式下 focus_faction=1.6、其余=0.8）；
          - 其余非助力附加盟约仅占微弱权重（0.12 到 0.15），防止 1 本杂牌小羁绊喧宾夺主。
        """
        core_set = set(self.catalog.core_covenants)
        score = 0.0
        for cov, cur_v in self.layers.items():
            delta = cur_v - before_layers.get(cov, 0)
            if delta <= 0 or cov in ZERO_REWARD_COVENANTS:
                continue
            if active_covenants is not None and cov not in active_covenants:
                continue
            if self.focus_faction and cov == self.focus_faction:
                score += delta * 1.6
            elif cov in core_set or cov in HIGH_VALUE_AUX_COVENANTS:
                score += delta * (0.8 if self.focus_faction else 1.2)
            else:
                score += delta * (0.12 if self.focus_faction else 0.15)
        return score

    def _covenant_breakthrough_reward(self, active_list: list[tuple[str, int]]) -> float:
        """
        V6.5 盟约档位首次突破奖励（防反复买卖刷分 + 彻底封杀 1 本 2 人助力杂牌激活刷分）：
          - 【助力】激活奖励恒为 0.0；
          - 核心阵营 1 档(3人)=0.30（专精=0.55），2 档(6人)=1.10（专精=1.80，突破 6 核重奖！）；
          - 非助力附加盟约 1 档=0.04，2 档=0.12。
        """
        core_set = set(self.catalog.core_covenants)
        bonus = 0.0
        for cov, stage in active_list:
            prev = self._peak_cov_stages.get(cov, 0)
            if stage <= prev:
                continue
            self._peak_cov_stages[cov] = stage
            if cov in ZERO_REWARD_COVENANTS:
                continue

            def _val(c: str, st: int) -> float:
                if st <= 0:
                    return 0.0
                if self.focus_faction and c == self.focus_faction:
                    return 1.80 if st >= 2 else 0.55
                if c in core_set:
                    return 1.10 if st >= 2 else 0.30
                return 0.12 if st >= 2 else 0.04

            bonus += max(0.0, _val(cov, stage) - _val(cov, prev))
        return bonus

    def _apply_opening_strategy(self, sid: str) -> None:
        """第 0 步选定开局策略后立即初始化对应血量与第 1 回合开局被动。"""
        self.strategy_id = sid
        self.in_strategy_pick = False
        meta = STRAT_META.get(sid)
        self.max_hp = meta[2] if meta else 26
        self.hp = self.max_hp
        self.virtual_hp = self.max_hp
        # 优等生（Pith）：第 1 回合直接获得特殊【调和】干员 Pith（优等生）
        if sid == "band_pith" and "Pith（优等生）" in self.catalog.operators:
            self._add_operator(self.catalog.operators["Pith（优等生）"])
        # 得闲饮茶（老鲤）：官方 give_coin_in_round 替换 R1=0、R2=0、R3=15 基础回合收入（绝不吞没额外售卡/远见资金！）
        elif sid == "band_lmlee":
            self.money = max(0, self.money - self.catalog.round_income.get(1, 4))
        # 打包速递（拜松）：初始血量 23，初始消耗 9，使用后重置为 9 且同回合资金足够时可再次使用
        elif sid == "band_closeout":
            self.closeout_cost = CLOSEOUT_BASE_COST
            self._closeout_used_this_round = False
            self._closeout_uses_this_round = 0

    def _maybe_trigger_closeout(self) -> float:
        """
        拜松『打包速递』(band_closeout) 黄金宏规则（对齐官方 aceffect_band_75）：
          - 未拥有『风絮』或『夕』前绝不提前点击，让费用每回合 -1 攒出超低价首波扫店；
          - 当场上或备战席已拥有『风絮』或『夕』、money >= closeout_cost、当前商店未买干员 >= 3 且有空位或可三连合成时自动扫店：
            扣除 closeout_cost，将当前商店全部未买干员收入囊中并清空对应槽位，closeout_cost 重置为 9；
            同回合刷新后若资金再次满足 >= 9 且满足条件可继续触发（安全上限 6 次/回合防死循环）。
        """
        if (
            self.strategy_id != "band_closeout"
            or self.done
            or self.in_strategy_pick
            or self.in_promo_shop
            or self.in_placement_phase
            or self._closeout_uses_this_round >= 6
        ):
            return 0.0
        if self.money < self.closeout_cost:
            return 0.0
        if not any(u.spec.name in ("风絮", "夕") for u in self._all_units()):
            return 0.0

        op_cards = [
            c for c in self.shop if (not c.bought) and c.kind == "operator" and c.op_spec is not None
        ]
        if len(op_cards) < 3:
            return 0.0

        has_space_or_merge = (
            len(self.board) < self.deploy_cap
            or len(self.bench) < BENCH_CAPACITY
            or any(
                self._count_non_elite(c.name) >= (1 if c.name in TWO_MERGE_ELITE_OPS else 2)
                for c in op_cards
            )
        )
        if not has_space_or_merge:
            return 0.0

        self.money -= self.closeout_cost
        self.closeout_cost = CLOSEOUT_BASE_COST
        self._closeout_used_this_round = True
        self._closeout_uses_this_round += 1

        # 优先结算可三连合成的干员（先腾出整备区格子，再收其余干员），并在触发晋升三选一快照前先清空本批干员槽位！
        op_cards.sort(
            key=lambda c: (
                self._count_non_elite(c.name) >= (1 if c.name in TWO_MERGE_ELITE_OPS else 2),
                bool(self.focus_faction and c.op_spec and self.focus_faction in c.op_spec.core_covenants),
                c.tier,
            ),
            reverse=True,
        )
        for c in op_cards:
            c.bought = True

        macro_rew = 0.0
        layers_before = dict(self.layers)
        for c in op_cards:
            op = c.op_spec
            if op is None:
                continue
            need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
            can_fit = (
                self._count_non_elite(op.name) >= need_m
                or len(self.board) < self.deploy_cap
                or len(self.bench) < BENCH_CAPACITY
            )
            if not can_fit:
                # 整备区满溢兜底：按实机溢出干员折算 1 资金并计入获得次数
                self.money += 1
                self._ops_acquired_this_round += 1
                continue

            already_has_elite_same = any(u.spec.name == op.name and u.elite for u in self._all_units())
            merged, _ = self._add_operator(op, allow_promo=True)
            if merged:
                if not (self.stage2_focus_weight > 0.0 and already_has_elite_same and op.tier <= 2):
                    macro_rew += 0.24 + 0.05 * op.tier
                    if self.focus_faction and self.focus_faction in op.core_covenants:
                        macro_rew += (0.24 if op.tier >= 3 else 0.10) if self.stage2_focus_weight > 0.0 else 0.18

        w_layers = self._score_layer_deltas(layers_before)
        if w_layers > 0:
            macro_rew += min(2.50, w_layers * 0.045) if self.greedy_stack_mode else min(0.28, w_layers * 0.012)
        macro_rew += self._covenant_breakthrough_reward(self._active_covenants(self._covenant_counts()))
        return 0.0 if self.pure_outcome_reward else macro_rew

    def _update_layer_milestones(self, active_map: dict[str, int] | None = None) -> int:
        """统一同步官方盟约层数里程碑（维多利亚25层重锤、谢拉格100层不融冰、远见10层+2金/80层-1金/150层-2金、奇迹100层保底本级）。"""
        if active_map is None:
            active_map = dict(self._active_covenants(self._covenant_counts()))
        bonus_gold = 0

        # 维多利亚：每叠加 25 层获得一件带有随机特殊效果的维式重锤
        if "维多利亚" in active_map:
            sp_hammers_m = [self.catalog.equipments[h] for h in SPECIAL_VICTORIA_HAMMERS if h in self.catalog.equipments]
            fallback_h = self.catalog.equipments.get("维式重锤")
            target_h = self.layers.get("维多利亚", 0) // 25
            while self._victoria_hammers_given < target_h:
                self._victoria_hammers_given += 1
                if sp_hammers_m:
                    self._acquire_equipment(self._equipment_rng.choice(sp_hammers_m))
                elif fallback_h is not None:
                    self._acquire_equipment(fallback_h)

        # 谢拉格：每叠加 100 层送一件『谢拉格不融冰』
        if "谢拉格" in active_map and "谢拉格不融冰" in self.catalog.equipments:
            target_ice = self.layers.get("谢拉格", 0) // 100
            while self._kjerag_ices_given < target_ice:
                self._kjerag_ices_given += 1
                self._acquire_equipment(self.catalog.equipments["谢拉格不融冰"])

        # 远见：每叠加 10 层 +2 资金；首次到达 80 层/150 层永久 -1/-2 资金
        if "远见" in active_map:
            yj_lay = self.layers.get("远见", 0)
            target_g = yj_lay // 10
            if target_g > self._foresight_gold_given:
                bonus_gold += 2 * (target_g - self._foresight_gold_given)
                self._foresight_gold_given = target_g
            if yj_lay >= 150:
                self._foresight_discount = max(self._foresight_discount, 2)
            elif yj_lay >= 80:
                self._foresight_discount = max(self._foresight_discount, 1)

        # 奇迹：首次到达 100 层永久解锁每次刷新至少出现 1 名当前本数干员
        if "奇迹" in active_map and self.layers.get("奇迹", 0) >= 100:
            self._miracle_100_unlocked = True

        return bonus_gold

    def _effective_card_price(self, card: ShopCard) -> int:
        if card.price <= 0:
            return 0
        price = card.price
        if (
            self.strategy_id == "band_kjerag"
            and not self._kjerag_discounted_this_round
            and card.kind == "operator"
            and card.op_spec is not None
            and "谢拉格" in card.op_spec.core_covenants
        ):
            price = 1
        # 官方【远见】80 层永久 -1 资金，150 层永久 -2 资金（最低 0 金）
        if (
            self._foresight_discount > 0
            and card.kind == "operator"
            and card.op_spec is not None
            and "远见" in card.op_spec.all_covenants
        ):
            price = max(0, price - self._foresight_discount)
        return price

    def _has_legal_gold_spend_path(self) -> bool:
        """检查当前是否至少存在一种合法花钱路径（升本 / 未达上限的刷新 / 买得起且有位的未购卡牌），防止无解死罚。"""
        if self.steps_this_round >= 45:
            return False
        if self.level < 6 and self.money >= self.upgrade_cost:
            return True
        if self.refreshes_this_round < 40 and (
            self.free_refreshes > 0
            or (self.paid_refreshes_this_round < 12 and self.money >= self.refresh_cost)
        ):
            return True
        for card in self.shop:
            if card.bought or not card.name:
                continue
            eff_price = self._effective_card_price(card)
            if self.money < eff_price:
                continue
            if card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                is_destroy_consumable = eq.is_coin or eq.is_id_card or eq.name in (
                    "拟态物质", "人事部文档", "精打细算玩偶", "见钱眼开玩偶", "驮兽储蓄罐", "简易通讯机", "寻呼模块", "人事部记录"
                )
                can_eq_merge = self._can_equip_combine_in_place(eq)
                if is_destroy_consumable or can_eq_merge or len(self.equip_bag) < EQUIP_BAG_CAPACITY:
                    return True
            elif card.kind == "operator":
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                can_merge = self._count_non_elite(card.name) >= need_m
                has_space = (len(self.board) < self.deploy_cap) or (len(self.bench) < BENCH_CAPACITY)
                if can_merge or has_space:
                    return True
        return False

    def _has_frozen_unaffordable_core_card(self) -> bool:
        """
        严格防作弊「锁商店核心卡免罚」判定（必须同时满足 4 项硬条件）：
          1. 仅限 R1..R14（self.round_num < TOTAL_ROUNDS），R15 锁店绝不免罚；
          2. 当前确实处于锁店状态（self.frozen is True）；
          3. 商店中存在至少一张未购买（not c.bought）且未拥有精锐成品（not already_elite）的核心干员卡：
             - 专精模式（focus_faction 非空）：属于 self.focus_faction，或（本专精核心未满 6 人时的）调和干员，
               或已持有 >=1 张非精锐的 tier>=4 核心大核对子；
             - 通才模式（focus_faction is None）：属于当前场上最高/已激活核心盟约的干员，
               或已持有 >=1 张非精锐的对子干员；
          4. 防作弊买不起硬门控：该卡真实折后价 self._effective_card_price(c) > self.money！
        """
        if self.round_num >= TOTAL_ROUNDS or not self.frozen:
            return False

        elite_names = {u.spec.name for u in self._all_units() if u.elite}
        counts_board = self._covenant_counts(self.board)
        if self.focus_faction:
            focus_need_tiaohe = counts_board.get(self.focus_faction, 0) < 6
            target_cores: set[str] = set()
        else:
            focus_need_tiaohe = False
            active_map = dict(self._active_covenants(counts_board))
            active_cores = {c for c in self.catalog.core_covenants if active_map.get(c, 0) >= 1}
            max_core_cnt = max((counts_board.get(c, 0) for c in self.catalog.core_covenants), default=0)
            top_cores = (
                {c for c in self.catalog.core_covenants if counts_board.get(c, 0) == max_core_cnt}
                if max_core_cnt > 0
                else set()
            )
            target_cores = active_cores | top_cores

        for card in self.shop:
            if card.bought or card.kind != "operator" or card.op_spec is None or not card.name:
                continue
            op = card.op_spec
            if op.name in elite_names:
                continue
            if self._effective_card_price(card) <= self.money:
                continue
            if self.focus_faction:
                is_core = (
                    (self.focus_faction in op.core_covenants)
                    or (focus_need_tiaohe and ("调和" in op.all_covenants))
                    or (op.tier >= 4 and self._count_non_elite(op.name) >= 1)
                )
            else:
                is_core = bool(target_cores.intersection(op.core_covenants)) or (
                    self._count_non_elite(op.name) >= 1
                )
            if is_core:
                return True
        return False

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=np.bool_)
        if self.done:
            mask[ACT_END_BALANCED] = True
            return mask

        # V7 逐格部署阶段：严格仅开放当前待部署干员可合法站立的空棋盘格 (28..55)
        if self.in_placement_phase:
            if len(self._placed_this_wave) < len(self._pending_place_units):
                cur_unit = self._pending_place_units[len(self._placed_this_wave)]
                occupied = {(p.col, p.row) for p in self._placed_this_wave}
                for (col, row), tile in self.map_data.tiles.items():
                    if (col, row) in occupied:
                        continue
                    if can_place_unit_on_tile(cur_unit, tile):
                        act_id = ACT_PLACE_START + row * BOARD_COLS + col
                        if act_id < self.num_actions:
                            mask[act_id] = True
            if not mask.any():
                mask[ACT_END_BALANCED] = True
            return mask

        # 第 0 步：看 Ban 阵营与地图自主选择 3 选 1 开局被动策略（屏蔽其余全部动作）
        if self.in_strategy_pick:
            for i in range(min(NUM_STRAT_CANDIDATES, len(self.strategy_candidates))):
                mask[ACT_PICK_STRAT_START + i] = True
            return mask

        if self.in_promo_shop:
            any_buyable = False
            for card in self.shop:
                if card.bought or not card.name:
                    continue
                need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                can_merge = card.kind == "operator" and self._count_non_elite(card.name) >= need_m
                has_space = (len(self.board) < self.deploy_cap) or (len(self.bench) < BENCH_CAPACITY)
                if card.kind == "equipment" or can_merge or has_space:
                    mask[ACT_BUY_START + card.slot] = True
                    any_buyable = True
            if not any_buyable:
                for i in range(len(self.bench)):
                    mask[ACT_SELL_START + i] = True
                if not mask.any():
                    mask[ACT_END_BALANCED] = True
            return mask

        if self.steps_this_round < 45:
            for card in self.shop:
                eff_price = self._effective_card_price(card)
                if card.bought or not card.name or self.money < eff_price:
                    continue
                if card.kind == "equipment" and card.eq_spec is not None:
                    eq = card.eq_spec
                    is_destroy_consumable = eq.is_coin or eq.is_id_card or eq.name in (
                        "拟态物质", "人事部文档", "精打细算玩偶", "见钱眼开玩偶", "驮兽储蓄罐", "简易通讯机", "寻呼模块", "人事部记录"
                    )
                    can_eq_merge = self._can_equip_combine_in_place(eq)
                    if is_destroy_consumable or can_eq_merge or len(self.equip_bag) < EQUIP_BAG_CAPACITY:
                        mask[ACT_BUY_START + card.slot] = True
                elif card.kind == "operator":
                    need_m = 1 if card.name in TWO_MERGE_ELITE_OPS else 2
                    can_merge = self._count_non_elite(card.name) >= need_m
                    has_space = (len(self.board) < self.deploy_cap) or (len(self.bench) < BENCH_CAPACITY)
                    if can_merge or has_space:
                        mask[ACT_BUY_START + card.slot] = True

            if self.level < 6 and self.money >= self.upgrade_cost:
                mask[ACT_UPGRADE] = True
            # 免费刷新不占付费刷新上限（奇迹/忍冬/奥斯塔畅通无阻），单回合总刷新硬上限 40 防死循环
            if self.refreshes_this_round < 40 and (
                self.free_refreshes > 0
                or (self.paid_refreshes_this_round < 12 and self.money >= self.refresh_cost)
            ):
                mask[ACT_REFRESH] = True
            if self.freeze_toggles_this_shop < 1 and any(not c.bought and c.name for c in self.shop):
                mask[ACT_FREEZE] = True
            for i in range(len(self.bench)):
                mask[ACT_SELL_START + i] = True

            # 装备区动作（仅当背包有未穿装备且场上有可穿戴干员时开启）
            if self.equip_bag:
                has_slot = any(len(u.equips) < MAX_EQUIPS_PER_UNIT for u in self.board)
                if has_slot:
                    mask[ACT_EQUIP_DPS] = True
                    mask[ACT_EQUIP_TANK] = True
                mask[ACT_SELL_EQUIP] = True

        mask[ACT_END_BALANCED] = True
        if not self.enable_tile_placement:
            # V6 阵型模式开放 3 个预设阵型；V7 逐格选位模式统一由 ACT_END_BALANCED(22) 进入逐格摆位，避免 3 按钮冗余分流熵
            mask[ACT_END_FRONTPUSH] = True
            mask[ACT_END_TURTLE] = True
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._last_step_round_ended = False
        self._last_step_wave_leaked = False
        if self.done:
            return self.get_obs(), 0.0, True, False, self._build_info()

        mask = self.action_mask()
        if action < 0 or action >= self.num_actions or not mask[action]:
            valid = np.flatnonzero(mask)
            action = int(valid[0]) if len(valid) > 0 else ACT_END_BALANCED

        reward = 0.0

        # V7 逐格部署阶段：模型每次选 1 个 (col, row) 格子，同步执行摆位即时塑形与规则护栏纠偏（100% 对齐实机 OnnxStrongholdBrain！）
        if self.in_placement_phase:
            if ACT_PLACE_START <= action < ACT_PLACE_START + BOARD_TILE_COUNT and len(self._placed_this_wave) < len(self._pending_place_units):
                cell_idx = action - ACT_PLACE_START
                row, col = divmod(cell_idx, BOARD_COLS)
                cur_unit = self._pending_place_units[len(self._placed_this_wave)]
                occ_before = {(p.col, p.row) for p in self._placed_this_wave}
                raw_tile = self.map_data.tiles.get((col, row))
                avail_now = [
                    tt
                    for (tc, tr), tt in self.map_data.tiles.items()
                    if (tc, tr) not in occ_before and can_place_unit_on_tile(cur_unit, tt)
                ]
                if raw_tile is not None and not self.greedy_stack_mode and not self.pure_outcome_reward:
                    if cur_unit.is_defender or cur_unit.block >= 3:
                        if raw_tile.is_sealed_ground and any(
                            tt.on_route and (not tt.is_high) and (not tt.is_sealed_ground) for tt in avail_now
                        ):
                            # 重装/3阻挡干员被模型点进封锁死格时直接给予逐格负反馈，迫使 V7 指针头学会将角峰/极光/泡泡/森蚺放上地面路径阻挡！
                            reward -= 0.12
                        elif raw_tile.on_route:
                            reward += 0.02
                    elif (not cur_unit.is_melee) and raw_tile.on_route and (not raw_tile.is_high) and (not raw_tile.is_sealed_ground):
                        if any(tt.is_high or tt.is_sealed_ground or (not tt.on_route) for tt in avail_now):
                            reward -= 0.10

                has_healer_wave = any(u_p.is_healer for u_p in self._pending_place_units)
                fb_posture = "boss_push" if self.current_preview.is_boss else "blue_turtle"
                if self.pure_outcome_reward:
                    # 纯胜负零引导自悟模式：100% 尊重模型亲手选定的合法格（零 Guard A/B/C/D 人工干涉），让 AI 自主悟出重装站路径/远程上高台/阿戈尔吞噬摆位！
                    pu = TacticalPlacer.place_unit_at_cell(
                        self.map_data,
                        cur_unit,
                        col,
                        row,
                        self._placed_this_wave,
                        has_flying=self.current_preview.has_flying,
                    )
                    if pu is None:
                        pu = TacticalPlacer.recommend_cell_for_unit(
                            self.map_data,
                            cur_unit,
                            self._placed_this_wave,
                            posture=fb_posture,
                            has_flying=self.current_preview.has_flying,
                            has_healer=has_healer_wave,
                        )
                else:
                    pu = TacticalPlacer.sanitize_and_place_unit(
                        self.map_data,
                        cur_unit,
                        col,
                        row,
                        self._placed_this_wave,
                        posture=fb_posture,
                        has_flying=self.current_preview.has_flying,
                        has_healer=has_healer_wave,
                    )
                if pu is not None:
                    self._placed_this_wave.append(pu)
            else:
                # 极少数无合法空位兜底：直接跳过当前及后续无位干员并结算本波
                self._pending_place_units = self._pending_place_units[: len(self._placed_this_wave)]

            # 若全部待部署干员均已落格，或剩余干员已无任何合法空格，立刻开打并结算回合！
            finished_placing = len(self._placed_this_wave) >= len(self._pending_place_units)
            if not finished_placing:
                nxt_unit = self._pending_place_units[len(self._placed_this_wave)]
                occ_now = {(p.col, p.row) for p in self._placed_this_wave}
                has_any_valid = any(
                    (c, r) not in occ_now and can_place_unit_on_tile(nxt_unit, t)
                    for (c, r), t in self.map_data.tiles.items()
                )
                if not has_any_valid:
                    finished_placing = True

            if finished_placing:
                placement = TacticalPlacer.summarize_placements(self.map_data, self._placed_this_wave)
                reward += self._finalize_round_after_placement(placement)
            return self.get_obs(), float(reward), self.done, False, self._build_info()

        # 第 0 步：自主选择开局被动策略
        if self.in_strategy_pick and ACT_PICK_STRAT_START <= action < ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES:
            pick_idx = action - ACT_PICK_STRAT_START
            sid = self.strategy_candidates[pick_idx]
            self._apply_opening_strategy(sid)
            if not self.pure_outcome_reward:
                if self.force_strategy and sid == self.force_strategy:
                    reward += 0.45
                # 若所选阵营专精策略的关联阵营本局未被 Ban，给予轻微正向对齐提示；若误选了被 Ban 阵营的专精策略则给轻微警示
                linked = STRAT_META[sid][3]
                if linked is not None:
                    if self.focus_faction and linked == self.focus_faction:
                        reward += 0.35
                    else:
                        reward += (-0.25 if linked in self.banned_core else 0.12)
            return self.get_obs(), float(reward), self.done, False, self._build_info()

        self.steps_this_round += 1

        if ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS:
            slot = action - ACT_BUY_START
            card = self.shop[slot]
            was_promo = self.in_promo_shop
            eff_price = self._effective_card_price(card)
            if (
                not was_promo
                and self.strategy_id == "band_kjerag"
                and not self._kjerag_discounted_this_round
                and card.kind == "operator"
                and card.op_spec is not None
                and "谢拉格" in card.op_spec.core_covenants
                and card.price > 1
            ):
                self._kjerag_discounted_this_round = True
            self.money -= eff_price
            card.bought = True
            layers_before_buy = dict(self.layers)

            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                already_has_elite_same = any(u.spec.name == op.name and u.elite for u in self._all_units())
                merged, _layers_add = self._add_operator(op)
                if merged and not self.pure_outcome_reward:
                    if self.stage2_focus_weight > 0.0 and already_has_elite_same and op.tier <= 2:
                        # 6核大阵专精模式：仅禁止靠重复合第 2/3 个同款 1-2 阶低费精锐（如重复 烈夏★）刷分
                        pass
                    else:
                        # 无论通才还是大阵专精，完整保留全部常规通关精锐合成基础分，专精大核在此之上纯叠加！
                        reward += 0.24 + 0.05 * op.tier
                        if self.focus_faction and self.focus_faction in op.core_covenants:
                            reward += (0.24 if op.tier >= 3 else 0.10) if self.stage2_focus_weight > 0.0 else 0.18
                w_layers = self._score_layer_deltas(layers_before_buy)
                if w_layers > 0 and not self.pure_outcome_reward:
                    if self.greedy_stack_mode:
                        reward += min(2.50, w_layers * 0.045)
                    elif self.stack_boss_reward:
                        if self.smooth_boss_reward:
                            reward += min(0.30, w_layers * 0.010)
                        else:
                            reward += min(0.55, w_layers * 0.018)
                    else:
                        reward += min(0.14, w_layers * 0.012)

                # 自发制造（洛洛）：每购买 3 名维多利亚干员获得 1 件当前本数随机装备
                if not was_promo and self.strategy_id == "band_victoria" and "维多利亚" in op.core_covenants:
                    self._victoria_buys += 1
                    if self._victoria_buys % 3 == 0:
                        eq_pool = self.catalog.shop_equip_pool(self.level)
                        self._acquire_equipment(self._equipment_rng.choice(eq_pool))

                # 业务指标（玛恩纳）：每购买 1 名卡西米尔干员下回合 +1 资金（最多 +3）
                if not was_promo and self.strategy_id == "band_mlynar" and "卡西米尔" in op.core_covenants:
                    self._mlynar_gold_this_round = min(3, self._mlynar_gold_this_round + 1)

            elif card.kind == "equipment" and card.eq_spec is not None:
                eq_merged, _layers_add = self._acquire_equipment(card.eq_spec)
                w_layers = self._score_layer_deltas(layers_before_buy)
                # P0-1 严格防刷分：买普通装备给 0 即时奖励，仅合成精锐装备与有效核心叠层给引导
                if not self.pure_outcome_reward:
                    if self.greedy_stack_mode:
                        eq_layer_rew = min(1.50, w_layers * 0.045)
                    elif self.stack_boss_reward:
                        if self.smooth_boss_reward:
                            eq_layer_rew = min(0.25, w_layers * 0.012)
                        else:
                            eq_layer_rew = min(0.35, w_layers * 0.018)
                    else:
                        eq_layer_rew = min(0.10, w_layers * 0.012)
                    eq_merge_rew = 0.22 if (self.stack_boss_reward and self.smooth_boss_reward) else 0.08
                    reward += (eq_merge_rew if eq_merged else 0.0) + eq_layer_rew

            if not self.pure_outcome_reward:
                reward += self._covenant_breakthrough_reward(self._active_covenants(self._covenant_counts()))

            if was_promo and self._saved_shop_before_promo is not None:
                if self.shop[slot].bought:
                    if self._pending_promo_tiers:
                        t_ex = self._pending_promo_tiers.pop(0)
                        self._open_promo_shop(t_ex)
                    else:
                        self.shop = self._saved_shop_before_promo
                        self._saved_shop_before_promo = None

        elif action == ACT_UPGRADE:
            self.money -= self.upgrade_cost
            self.level += 1
            self.upgrade_cost = BASE_UPGRADE_COSTS.get(self.level, 0)
            self._sargon_buys = 0
            if not self.pure_outcome_reward:
                # V6.5 健康条件门控阶梯升本奖：stack_boss_reward 下 R1–R13 锁 1 血兜底，仅校验场上站稳人数不再卡血量！
                healthy_board = (
                    len(self.board) >= min(self.deploy_cap, 3)
                    if self.stack_boss_reward
                    else (len(self.board) >= min(self.deploy_cap, 3) and self.hp >= max(10, self.max_hp // 2))
                )
                up_rew = HEALTHY_UPGRADE_REWARDS.get(self.level, 0.50) if healthy_board else 0.10
                if healthy_board and self.stage2_focus_weight > 0.0:
                    if self.upgrade_elite_gate:
                        # 抗裸升本精锐门控（opt-in，默认关闭）：要求 L4>=1、L5>=2、L6>=3 精锐才给额外升本奖，严防 2 精锐一路裸升 6 本！
                        n_elites = sum(1 for u in self._all_units() if u.elite)
                        if self.level >= 6:
                            if n_elites >= 3:
                                up_rew += 0.45 * self.stage2_focus_weight
                        elif self.level == 5:
                            if n_elites >= 2:
                                up_rew += 0.45 * self.stage2_focus_weight
                        elif self.level == 4:
                            if n_elites >= 1:
                                up_rew += 0.30 * self.stage2_focus_weight
                        elif self.level == 3:
                            up_rew += 0.18 * self.stage2_focus_weight
                    else:
                        if self.level >= 5:
                            up_rew += 0.45 * self.stage2_focus_weight
                        elif self.level == 4:
                            up_rew += 0.30 * self.stage2_focus_weight
                        elif self.level == 3:
                            up_rew += 0.18 * self.stage2_focus_weight
                reward += up_rew

        elif action == ACT_REFRESH:
            was_paid = self.free_refreshes <= 0
            if self.free_refreshes > 0:
                self.free_refreshes -= 1
            else:
                self.money -= self.refresh_cost
                self.paid_refreshes_this_round += 1
            self.refreshes_this_round += 1
            self.frozen = False
            # 复奏等『首次主动刷新』叠层特质 + 量体裁衣（裁度）首次主动刷新返还 +1 资金
            counts_ref = self._covenant_counts()
            active_ref = dict(self._active_covenants(counts_ref))
            if was_paid and self.paid_refreshes_this_round == 1:
                self._apply_stack_rules("refresh", self._all_units(), set(active_ref.keys()))
            if self.refreshes_this_round == 1 and self.strategy_id == "band_siracusa" and not self._siracusa_refunded_this_round:
                self._siracusa_refunded_this_round = True
                self.money += 1
            # 官方 V3_1_1 奇迹盟约：无待用免费刷新时，主动刷新以 min(1.0, 0.18 + 0.0025*层数) 概率送下次免费刷新
            if "奇迹" in active_ref and self.free_refreshes <= 0:
                prob = min(1.0, 0.18 + 0.0025 * self.layers.get("奇迹", 0))
                if self.rng.random() < prob:
                    self.free_refreshes += 1
            self._roll_shop(allow_equip=True)

        elif action == ACT_FREEZE:
            self.frozen = not self.frozen
            self.freeze_toggles_this_shop += 1

        elif ACT_SELL_START <= action < ACT_SELL_START + BENCH_CAPACITY:
            idx = action - ACT_SELL_START
            if idx < len(self.bench):
                unit = self.bench.pop(idx)
                self.money += unit.sell_value()
                # 共享有限牌库严格退还份数（普通 1 张，精锐星极 2 张，其他精锐 3 张，封顶 25 张）
                ret_copies = (2 if unit.spec.name in TWO_MERGE_ELITE_OPS else 3) if unit.elite else 1
                self._return_to_pool(unit.spec.name, ret_copies)
                # 官方规则：售出干员身上的装备自动退回装备区并同步触发同名/天马自动合成（不随人销毁）
                for eq_u in unit.equips:
                    self._return_equip_to_bag(eq_u)
                # V5.2 / 2.8.01 官方 <售出时> 倒转整备能力：波登可 / 褐果 / 伊桑 / 吉星
                if unit.spec.name in ("波登可", "褐果"):
                    self._pending_sell_gold += 2 if unit.elite else 1
                elif unit.spec.name == "伊桑":
                    layers_before_ethan = dict(self.layers)
                    _top_cov, pool = self._ethan_draw_pool()
                    if pool:
                        drawn = self._weighted_draw_op(pool, fallback_uniform=True)
                        assert drawn is not None
                        already_has_elite_drawn = any(
                            u_d.spec.name == drawn.name and u_d.elite for u_d in self._all_units()
                        )
                        merged_e, _ = self._add_operator(drawn, allow_promo=True)
                        self.total_ethan_flips += 1
                        if self.focus_faction and self.focus_faction in drawn.core_covenants:
                            self.total_ethan_focus_hits += 1
                        if not self.pure_outcome_reward:
                            if merged_e:
                                if not (self.stage2_focus_weight > 0.0 and already_has_elite_drawn and drawn.tier <= 2):
                                    reward += 0.24 + 0.05 * drawn.tier
                                    if self.focus_faction and self.focus_faction in drawn.core_covenants:
                                        reward += (
                                            (0.24 if drawn.tier >= 3 else 0.10)
                                            if self.stage2_focus_weight > 0.0
                                            else 0.18
                                        )
                            w_e = self._score_layer_deltas(layers_before_ethan)
                            if w_e > 0:
                                if self.greedy_stack_mode:
                                    reward += min(2.50, w_e * 0.045)
                                elif self.stack_boss_reward:
                                    if self.smooth_boss_reward:
                                        reward += min(0.30, w_e * 0.010)
                                    else:
                                        reward += min(0.55, w_e * 0.018)
                                else:
                                    reward += min(0.14, w_e * 0.012)
                            reward += self._covenant_breakthrough_reward(
                                self._active_covenants(self._covenant_counts())
                            )
                elif unit.spec.name == "吉星":
                    # 官方 V3_1_1（garrison_98_a/b）：售出吉星打开 0 金三选一免费招募（普通 1 阶，精锐 5 阶），选中时正常触发三连晋升！
                    tgt_tier = 5 if unit.elite else 1
                    if self.in_promo_shop:
                        self._pending_promo_tiers.append(-tgt_tier)
                    else:
                        self._open_promo_shop(exact_tier=tgt_tier)
                if not self.pure_outcome_reward and unit.spec.name != "伊桑":
                    reward -= 0.005

        elif action == ACT_EQUIP_DPS:
            if self._equip_from_bag(to_tank=False):
                # P0-1 严格防刷分：穿装备降至 +0.01，彻底禁止靠买穿 1 块杂装白刷奖励！
                if not self.pure_outcome_reward:
                    reward += 0.01

        elif action == ACT_EQUIP_TANK:
            if self._equip_from_bag(to_tank=True):
                if not self.pure_outcome_reward:
                    reward += 0.01

        elif action == ACT_SELL_EQUIP:
            if self.equip_bag:
                weak_idx = min(range(len(self.equip_bag)), key=lambda i: (self.equip_bag[i].elite, self.equip_bag[i].spec.tier))
                eq = self.equip_bag.pop(weak_idx)
                self.money += eq.sell_value()
                if not self.pure_outcome_reward:
                    reward -= 0.01

        elif action in (ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
            if self.enable_tile_placement:
                reward += self._begin_placement_phase()
            else:
                posture = "balanced" if action == ACT_END_BALANCED else ("front_push" if action == ACT_END_FRONTPUSH else "blue_turtle")
                reward += self._settle_round_and_advance(posture)
            return self.get_obs(), float(reward), self.done, False, self._build_info()

        # 买下风絮后、晋升三选一关闭后、刷新后、卖牌腾位/凑钱后自动重检拜松『打包速递』宏触发
        reward += self._maybe_trigger_closeout()
        return self.get_obs(), float(reward), self.done, False, self._build_info()

    def _prepare_pre_combat_ctx(self) -> dict[str, Any]:
        """统一执行休整期结束前的所有阵容选人、叠层、乌萨斯临时层、赫拉格突袭联动与里程碑结算。"""
        self._auto_select_roster()

        # 1. 休整期结束 & 战斗叠层（100% 按干员真实特质指向目标盟约，绝不给独行/绝技/调和/协防叠层！）
        counts = self._covenant_counts()
        active = self._active_covenants(counts)
        active_map = dict(active)
        active_set = set(active_map.keys())
        layers_before_settle = dict(self.layers)
        next_bonus_gold = 0
        next_free_ref = 0

        # 休整期结束干员特质（含夏栎/星源整备区生效）
        self._apply_stack_rules("rest", self._all_units(), active_set)

        # 助力盟约官方被动：休整期结束使所有已激活可叠层盟约 +2（3人 +4）；保留真实机制但奖励函数已把「助力」权重归零！
        if "助力" in active_map:
            zhuli_add = 4 if active_map["助力"] >= 2 else 2
            for c in active_set:
                if c not in NON_STACKABLE_COVENANTS:
                    self.layers[c] = self.layers.get(c, 0) + zhuli_add

        # 战斗叠层干员特质（仅场上生效）
        self._apply_stack_rules("combat", self.board, active_set)

        # 官方装备「卫戍推荐信」：<休整期结束时>使携带者自身已激活盟约层数 +1（精锐 +2，不因【调和】扩散到全部核心盟约）
        for u in self.board:
            u_covs_s = set(u.effective_covenants())
            for eq in u.equips:
                if eq.spec.name == "卫戍推荐信":
                    rec_add = 2 if eq.elite else 1
                    for c_r in u_covs_s:
                        if c_r in active_set and c_r not in NON_STACKABLE_COVENANTS:
                            self.layers[c_r] = self.layers.get(c_r, 0) + rec_add

        # 乌萨斯官方核心引擎：折桠（转2/4层）与乌啾（每名乌萨斯转1/2层）将战斗中产生的乌萨斯临时层数转化为永久层数！
        temp_ursus_pool = 0
        if "乌萨斯" in active_map:
            ursus_units_cnt = sum(1 for u in self.board if "乌萨斯" in u.effective_covenants() or "调和" in u.effective_covenants())
            has_elite_talulah = any(u.spec.name == "塔露拉" and u.elite for u in self.board)
            has_talulah = has_elite_talulah or any(u.spec.name == "塔露拉" for u in self.board)
            if has_elite_talulah:
                per_kill = 8 if active_map["乌萨斯"] >= 2 else 6
            elif has_talulah:
                per_kill = 6 if active_map["乌萨斯"] >= 2 else 4
            else:
                per_kill = 4 if active_map["乌萨斯"] >= 2 else 2
            liexia_init = sum((8 if u.elite else 4) for u in self.board if u.spec.name == "烈夏")
            supp_ursus_temp = sum(
                (24 if eq.elite else 12)
                for u in self.board
                if ("乌萨斯" in u.effective_covenants())
                for eq in u.equips
                if eq.spec.name == "多功能补剂"
            )
            est_kills = max(4, min(28, int(self.current_preview.enemy_count * 0.72)))
            temp_ursus_pool = liexia_init + supp_ursus_temp + est_kills * per_kill
            convert_cap = 0
            for u in self.board:
                if u.spec.name == "折桠":
                    convert_cap += 4 if u.elite else 2
                elif u.spec.name == "乌啾":
                    convert_cap += (2 if u.elite else 1) * max(1, ursus_units_cnt)
            converted = min(temp_ursus_pool, convert_cap)
            if converted > 0:
                self.layers["乌萨斯"] = self.layers.get("乌萨斯", 0) + converted

        # 赫拉格「部署时叠层」精准联动【突袭】盟约（技能好自动再部署到敌人位置）：
        # 未激活突袭=开局部署 1 次(+4/精锐+8)；1档突袭=2 次(+8/+16)；2档突袭=吃满 3 次(+12/+24)！
        hellagur_deploys_used = 0
        hellagur_units = [u for u in self.board if u.spec.name == "赫拉格"]
        if hellagur_units and ("乌萨斯" in active_map or "突袭" in active_map):
            raid_stage = active_map.get("突袭", 0)
            hellagur_deploys_used = 3 if raid_stage >= 2 else (2 if raid_stage == 1 else 1)
            for hu in hellagur_units:
                per_dep = 8 if hu.elite else 4
                cap_dep = 24 if hu.elite else 12
                add_h = min(cap_dep, per_dep * hellagur_deploys_used)
                if "乌萨斯" in active_map:
                    self.layers["乌萨斯"] = self.layers.get("乌萨斯", 0) + add_h
                if "突袭" in active_map:
                    self.layers["突袭"] = self.layers.get("突袭", 0) + add_h

        weighted_layer_gain = self._score_layer_deltas(
            layers_before_settle,
            active_covenants=set(active_map.keys()),
        )

        # 统一结算官方盟约里程碑（维多利亚25层重锤、谢拉格100层不融冰、远见10层+2金/80层-1金/150层-2金、奇迹100层保底本级）
        next_bonus_gold += self._update_layer_milestones(active_map)

        # 自动穿戴背包内『谢拉格不融冰』『萨尔贡浓茶』与『莱塔尼亚小鼓』（有变形同构体时配对转职，否则按最佳驾驶员精准分配）
        changed_kj_eq = self._auto_equip_kjerag_ice()
        changed_sg_eq = self._auto_equip_sargon_tea()
        changed_lei_eq = self._auto_equip_leithanien_drum()
        if changed_kj_eq or changed_sg_eq or changed_lei_eq:
            counts = self._covenant_counts()
            active = self._active_covenants(counts)
            active_map = dict(active)

        def _supp_temp_for(cov_name: str) -> int:
            if cov_name not in active_map:
                return 0
            return sum(
                (24 if eq.elite else 12)
                for u in self.board
                if (cov_name in u.effective_covenants())
                for eq in u.equips
                if eq.spec.name == "多功能补剂"
            )

        kjerag_temp_layers = _supp_temp_for("谢拉格")
        sargon_temp_layers = _supp_temp_for("萨尔贡")
        kazimierz_temp_layers = _supp_temp_for("卡西米尔")
        leithanien_temp_layers = _supp_temp_for("莱塔尼亚")
        aegir_temp_layers = _supp_temp_for("阿戈尔")
        yan_temp_layers = _supp_temp_for("炎")
        siracusa_temp_layers = _supp_temp_for("叙拉古")
        iberia_temp_layers = _supp_temp_for("伊比利亚")
        arcane_temp_layers = _supp_temp_for("奥术")

        # 2.8.01 老鲤：<休整期结束时>下个休整期额外获得 1/精锐2 资金（整备区也生效）
        for u in self._all_units():
            if u.spec.name == "老鲤":
                next_bonus_gold += 2 if u.elite else 1

        for u in self.board:
            if u.spec.name == "海沫":
                u.sell_bonus = min(7 if u.elite else 3, u.sell_bonus + (2 if u.elite else 1))
            elif u.spec.name == "宴":
                u.sell_bonus = min(5 if u.elite else 2, u.sell_bonus + (2 if u.elite else 1))

        combat_units = self._build_buffed_combat_units()
        # 构建整备区卡西米尔/突袭替补（保持从左到右顺序，最右侧 bench[-1] 优先被 6卡/历阵锐枪芬/耀骑士临光 召唤入场！）
        kaz_bench_src = [
            bu
            for bu in self.bench
            if ("卡西米尔" in bu.effective_covenants() or "突袭" in bu.effective_covenants())
        ]
        kaz_bench_specs = self._build_buffed_combat_units(source_units=kaz_bench_src) if kaz_bench_src else []
        return {
            "counts": counts,
            "active_map": active_map,
            "next_bonus_gold": next_bonus_gold,
            "next_free_ref": next_free_ref,
            "temp_ursus_pool": temp_ursus_pool,
            "kjerag_temp_layers": kjerag_temp_layers,
            "sargon_temp_layers": sargon_temp_layers,
            "kazimierz_temp_layers": kazimierz_temp_layers,
            "leithanien_temp_layers": leithanien_temp_layers,
            "aegir_temp_layers": aegir_temp_layers,
            "yan_temp_layers": yan_temp_layers,
            "siracusa_temp_layers": siracusa_temp_layers,
            "iberia_temp_layers": iberia_temp_layers,
            "arcane_temp_layers": arcane_temp_layers,
            "kaz_bench_src": kaz_bench_src,
            "kaz_bench_specs": kaz_bench_specs,
            "hellagur_units": hellagur_units,
            "hellagur_deploys_used": hellagur_deploys_used,
            "weighted_layer_gain": weighted_layer_gain,
            "combat_units": combat_units,
        }

    def _begin_placement_phase(self) -> float:
        """V7 进入逐格部署阶段：先结算战前叠层与面板，再按「阻挡前排 -> 输出 -> 医疗」交由模型逐格选位。"""
        ctx = self._prepare_pre_combat_ctx()
        ordered_units = TacticalPlacer.sort_units_for_placement(ctx["combat_units"])
        self._pre_combat_ctx = ctx
        self._pending_place_units = ordered_units
        self._placed_this_wave = []

        if ordered_units:
            first_u = ordered_units[0]
            has_valid = any(can_place_unit_on_tile(first_u, t) for t in self.map_data.tiles.values())
            if has_valid:
                self.in_placement_phase = True
                return 0.0

        # 空场或无合法格兜底：直接结算本波战斗
        empty_placement = TacticalPlacer.summarize_placements(self.map_data, ())
        return self._finalize_round_after_placement(empty_placement)

    def _settle_round_and_advance(self, posture: str) -> float:
        ctx = self._prepare_pre_combat_ctx()
        self._pre_combat_ctx = ctx
        placement = TacticalPlacer.place(
            self.map_data,
            ctx["combat_units"],
            posture=posture,
            has_flying=self.current_preview.has_flying,
        )
        return self._finalize_round_after_placement(placement)

    def _finalize_round_after_placement(self, placement: PlacementSummary) -> float:
        """拿到最终站位（无论来自 V6 规则摆位器还是 V7 模型逐格选位）后，执行物理战斗仿真与回合推进。"""
        ctx = self._pre_combat_ctx or {}
        self.in_placement_phase = False
        self._pending_place_units = []
        self._placed_this_wave = []
        self._pre_combat_ctx = None

        counts: dict[str, int] = ctx.get("counts", {})
        active_map: dict[str, int] = ctx.get("active_map", {})
        next_bonus_gold: int = int(ctx.get("next_bonus_gold", 0))
        next_free_ref: int = int(ctx.get("next_free_ref", 0))
        temp_ursus_pool: int = int(ctx.get("temp_ursus_pool", 0))
        kjerag_temp_layers: int = int(ctx.get("kjerag_temp_layers", 0))
        sargon_temp_layers: int = int(ctx.get("sargon_temp_layers", 0))
        kazimierz_temp_layers: int = int(ctx.get("kazimierz_temp_layers", 0))
        leithanien_temp_layers: int = int(ctx.get("leithanien_temp_layers", 0))
        aegir_temp_layers: int = int(ctx.get("aegir_temp_layers", 0))
        yan_temp_layers: int = int(ctx.get("yan_temp_layers", 0))
        siracusa_temp_layers: int = int(ctx.get("siracusa_temp_layers", 0))
        iberia_temp_layers: int = int(ctx.get("iberia_temp_layers", 0))
        arcane_temp_layers: int = int(ctx.get("arcane_temp_layers", 0))
        kaz_bench_src: list[UnitInst] = ctx.get("kaz_bench_src", [])
        kaz_bench_specs: list[CombatUnitSpec] = ctx.get("kaz_bench_specs", [])
        hellagur_units: list[UnitInst] = ctx.get("hellagur_units", [])
        hellagur_deploys_used: int = int(ctx.get("hellagur_deploys_used", 0))
        weighted_layer_gain: float = float(ctx.get("weighted_layer_gain", 0.0))

        kjerag_combat_layers = min(999, self.layers.get("谢拉格", 0) + kjerag_temp_layers) if "谢拉格" in active_map else 0
        has_6_kjerag = active_map.get("谢拉格", 0) >= 2
        # 2.8.01 (V3_1_1) 6 谢拉格 ↔ 耶拉『不融信念(band_kjerag2)』互换：
        # 基础 6 谢拉格为每 25s 全场寒风(寒冷 20+0.1×层数 秒)；仅耶拉『不融信念(band_kjerag2)』召唤强化版「不眠雪山」！
        summon_snow_giant = has_6_kjerag and (self.strategy_id == "band_kjerag2")
        chill_wind_iv = 25.0 if (has_6_kjerag and not summon_snow_giant) else 0.0

        sargon_stage = active_map.get("萨尔贡", 0)
        sargon_combat_layers = min(999, self.layers.get("萨尔贡", 0) + sargon_temp_layers) if sargon_stage >= 1 else 0
        sargon_6_mode = "band_sargon" if (self.strategy_id == "band_sargon" and sargon_stage >= 2) else "quicksand"

        kazimierz_stage = active_map.get("卡西米尔", 0)
        kazimierz_combat_layers = min(999, self.layers.get("卡西米尔", 0) + kazimierz_temp_layers) if kazimierz_stage >= 1 else 0
        leithanien_stage = active_map.get("莱塔尼亚", 0)
        leithanien_combat_layers = min(999, self.layers.get("莱塔尼亚", 0) + leithanien_temp_layers) if leithanien_stage >= 1 else 0
        aegir_stage = active_map.get("阿戈尔", 0)
        aegir_combat_layers = min(999, self.layers.get("阿戈尔", 0) + aegir_temp_layers) if aegir_stage >= 1 else 0
        yan_stage = active_map.get("炎", 0)
        yan_combat_layers = min(999, self.layers.get("炎", 0) + yan_temp_layers) if yan_stage >= 1 else 0
        siracusa_stage = active_map.get("叙拉古", 0)
        siracusa_combat_layers = min(999, self.layers.get("叙拉古", 0) + siracusa_temp_layers) if siracusa_stage >= 1 else 0
        iberia_stage = active_map.get("伊比利亚", 0)
        iberia_combat_layers = min(999, self.layers.get("伊比利亚", 0) + iberia_temp_layers) if iberia_stage >= 1 else 0
        arcane_stage = active_map.get("奥术", 0)
        arcane_combat_layers = min(999, self.layers.get("奥术", 0) + arcane_temp_layers) if arcane_stage >= 1 else 0
        unyielding_stage = active_map.get("不屈", 0)

        # 统计整局自悟摆位生态（重装踩封锁格率 & 远程上高台率）
        for pu_ec in placement.placed:
            if pu_ec.unit.is_defender:
                self.ep_defender_placements += 1
                if pu_ec.is_sealed_ground:
                    self.ep_defender_sealed += 1
            elif not pu_ec.unit.is_melee:
                self.ep_ranged_placements += 1
                if pu_ec.is_high:
                    self.ep_ranged_high += 1

        self.last_placement = placement
        result = simulate_wave_combat(
            self.map_data,
            placement.placed,
            self.current_spawns,
            team_atk_mult=1.0,
            team_hp_mult=1.0,
            team_aspd_add=0.0,
            kjerag_layers=kjerag_combat_layers,
            summon_snow_giant=summon_snow_giant,
            chill_wind_interval=chill_wind_iv,
            sargon_layers=sargon_combat_layers,
            sargon_stage=sargon_stage,
            sargon_6_mode=sargon_6_mode,
            band_sargon_6=(self.strategy_id == "band_sargon" and sargon_stage >= 2),
            kazimierz_layers=kazimierz_combat_layers,
            kazimierz_stage=kazimierz_stage,
            kazimierz_bench_reserves=kaz_bench_specs,
            leithanien_layers=leithanien_combat_layers,
            leithanien_stage=leithanien_stage,
            aegir_layers=aegir_combat_layers,
            aegir_stage=aegir_stage,
            yan_layers=yan_combat_layers,
            yan_stage=yan_stage,
            siracusa_layers=siracusa_combat_layers,
            siracusa_stage=siracusa_stage,
            band_siracusa_6=(self.strategy_id == "band_siracusa" and siracusa_stage >= 2),
            iberia_layers=iberia_combat_layers,
            iberia_stage=iberia_stage,
            arcane_layers=arcane_combat_layers,
            arcane_stage=arcane_stage,
            unyielding_stage=unyielding_stage,
            raid_active=("突袭" in active_map),
            rng_seed=self._combat_rng.randint(0, 1_000_000_000),
        )
        self.last_combat = result

        # 官方战后真实叠层结算（谢拉格冻结 / 萨尔贡开技能与佩佩8格眩晕 / 卡西米尔真实部署与耀骑士替补召唤 / 莱塔尼亚范围击倒）
        # 同步支持【凛御银灰】身前格倍率、【Mon3tr】周围8格倍率、【薇薇安娜】同盟约战斗叠层上限+7/+14、【阿米娅】额外叠层！
        sa_front_boost: dict[tuple[int, int], float] = {}
        mon3tr_adj_boost: dict[tuple[int, int], float] = {}
        placed_cell_map: dict[tuple[int, int], PlacedUnit] = {}
        viviana_units: list[tuple[int, set[str], int]] = []  # (pu_idx, covs, bonus_cap)
        for pu_idx_v, pu_s in enumerate(placement.placed):
            placed_cell_map[(pu_s.col, pu_s.row)] = pu_s
            if pu_s.unit.name == "凛御银灰":
                # 2.8.01 凛御银灰：自身及身前一格【谢拉格】【灵巧】干员每场战斗的叠层上限 +75%/+150%
                sa_m = 2.50 if pu_s.unit.elite else 1.75
                sa_front_boost[(pu_s.col, pu_s.row)] = max(sa_front_boost.get((pu_s.col, pu_s.row), 1.0), sa_m)
                fc_s = front_cell_of(pu_s.col, pu_s.row, pu_s.facing)
                sa_front_boost[fc_s] = max(sa_front_boost.get(fc_s, 1.0), sa_m)
            elif pu_s.unit.name == "Mon3tr":
                m_mult = 1.60 if pu_s.unit.elite else 1.30
                for mdx in (-1, 0, 1):
                    for mdy in (-1, 0, 1):
                        if mdx != 0 or mdy != 0:
                            mc = (pu_s.col + mdx, pu_s.row + mdy)
                            mon3tr_adj_boost[mc] = max(mon3tr_adj_boost.get(mc, 1.0), m_mult)
            elif pu_s.unit.name == "薇薇安娜":
                v_covs = set(pu_s.unit.unit_covs) or {"莱塔尼亚", "卡西米尔", "奥术"}
                viviana_units.append((pu_idx_v, v_covs, 14 if pu_s.unit.elite else 7))

        if (
            result.unit_freeze_witness
            or result.unit_skill_casts
            or result.unit_stun_witness
            or result.unit_kill_witness
            or result.nearl_summon_events
            or result.bench_unit_deploys
            or placement.placed
            or sa_front_boost
        ):
            post_kj_before = dict(self.layers)
            amiya_bonus_kj = 0
            for bu_a in self.board:
                if bu_a.spec.name == "阿米娅":
                    amiya_bonus_kj = max(amiya_bonus_kj, 4 if bu_a.elite else 2)
            amiya_used_kj = False
            core_set_post = set(self.catalog.core_covenants)
            active_cores_post = {c for c in active_map if c in core_set_post}

            def _placed_active_stackable_covs(pu_ref: PlacedUnit) -> list[str]:
                if pu_ref.unit.unit_covs:
                    cset = set(pu_ref.unit.unit_covs)
                else:
                    matched = [bu_m for bu_m in self.board if bu_m.spec.name == pu_ref.unit.name]
                    if matched:
                        cset = set(matched[0].effective_covenants())
                    elif pu_ref.unit.name in self.catalog.operators:
                        cset = set(self.catalog.operators[pu_ref.unit.name].all_covenants)
                    else:
                        return []
                if "调和" in cset and "调和" in active_map:
                    cset = cset | active_cores_post
                return [c_x for c_x in cset if c_x in active_map and c_x not in NON_STACKABLE_COVENANTS]

            def _viviana_cap_add(pu_idx_chk: int, u_covs_chk: set[str]) -> int:
                """薇薇安娜官方词条：场上其他与自身拥有相同盟约的干员在本回合战斗期的叠层上限 +7 / 精锐 +14。"""
                if not viviana_units:
                    return 0
                add_v = 0
                for v_idx, v_covs, v_cap in viviana_units:
                    if v_idx != pu_idx_chk and bool(u_covs_chk & v_covs):
                        add_v += v_cap
                return add_v

            for pu_idx, pu_c in enumerate(placement.placed):
                u_n = pu_c.unit.name
                cell_c = (pu_c.col, pu_c.row)
                cap_mult = sa_front_boost.get(cell_c, 1.0)
                m3_mult = mon3tr_adj_boost.get(cell_c, 1.0)
                u_cov_set = set(pu_c.unit.unit_covs) or set(_placed_active_stackable_covs(pu_c))
                viv_add = _viviana_cap_add(pu_idx, u_cov_set)
                if u_n in ("初雪", "圣聆初雪") and "谢拉格" in active_map:
                    seen_frz = result.unit_freeze_witness[pu_idx] if pu_idx < len(result.unit_freeze_witness) else 0
                    per_frz = 2 if pu_c.unit.elite else 1
                    base_cap = (48 if pu_c.unit.elite else 24) if u_n == "圣聆初雪" else (32 if pu_c.unit.elite else 16)
                    eff_cap = int(round((base_cap + viv_add) * cap_mult * m3_mult))
                    add_kj = min(eff_cap, seen_frz * per_frz)
                    if add_kj > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_kj += amiya_bonus_kj
                            amiya_used_kj = True
                        self.layers["谢拉格"] = self.layers.get("谢拉格", 0) + add_kj
                elif u_n == "艾丝黛尔" and "萨尔贡" in active_map:
                    # 2.8.01 艾丝黛尔：每次开技能叠萨尔贡 +3/+6（每回合上限 3/6）
                    casts_e = result.unit_skill_casts[pu_idx] if pu_idx < len(result.unit_skill_casts) else 0
                    eff_es_cap = int(round((6 if pu_c.unit.elite else 3) * m3_mult))
                    add_es = min(eff_es_cap, casts_e * (6 if pu_c.unit.elite else 3))
                    if add_es > 0:
                        self.layers["萨尔贡"] = self.layers.get("萨尔贡", 0) + add_es
                elif u_n == "泡泡":
                    # 2.8.01 泡泡：每次开技能叠萨尔贡/坚守 +5/+10（每回合上限 5/10）
                    casts_b = result.unit_skill_casts[pu_idx] if pu_idx < len(result.unit_skill_casts) else 0
                    eff_bb_cap = int(round((10 if pu_c.unit.elite else 5) * m3_mult))
                    add_bb = min(eff_bb_cap, casts_b * (10 if pu_c.unit.elite else 5))
                    if add_bb > 0:
                        for cov_bb in ("萨尔贡", "坚守"):
                            if cov_bb in active_map:
                                self.layers[cov_bb] = self.layers.get(cov_bb, 0) + add_bb
                elif u_n == "鸿雪":
                    casts_p = result.unit_skill_casts[pu_idx] if pu_idx < len(result.unit_skill_casts) else 0
                    eff_pz_cap = int(round((32 if pu_c.unit.elite else 16) * m3_mult))
                    add_pz = min(eff_pz_cap, casts_p * (8 if pu_c.unit.elite else 4))
                    if add_pz > 0:
                        for cov_pz in ("萨尔贡", "精准"):
                            if cov_pz in active_map:
                                self.layers[cov_pz] = self.layers.get(cov_pz, 0) + add_pz
                elif u_n == "森蚺":
                    # 2.8.01 森蚺：部署时叠萨尔贡/不屈 +6/+12（每回合上限 12/24），突袭再部署已计入 result.unit_redeploys
                    redeps = result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0
                    total_deps = 1 + redeps
                    eff_eu_cap = int(round((24 if pu_c.unit.elite else 12) * m3_mult))
                    add_eu = min(eff_eu_cap, total_deps * (12 if pu_c.unit.elite else 6))
                    if add_eu > 0:
                        for cov_eu in ("萨尔贡", "不屈"):
                            if cov_eu in active_map:
                                self.layers[cov_eu] = self.layers.get(cov_eu, 0) + add_eu
                elif u_n == "佩佩":
                    seen_st = result.unit_stun_witness[pu_idx] if pu_idx < len(result.unit_stun_witness) else 0
                    base_pp_cap = 18 if pu_c.unit.elite else 9
                    eff_pp_cap = int(round(base_pp_cap * cap_mult * m3_mult))
                    add_pp = min(eff_pp_cap, seen_st * (2 if pu_c.unit.elite else 1))
                    if add_pp > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_pp += amiya_bonus_kj
                            amiya_used_kj = True
                        for cov_self in _placed_active_stackable_covs(pu_c):
                            self.layers[cov_self] = self.layers.get(cov_self, 0) + add_pp
                        bc_pp = behind_cell_of(pu_c.col, pu_c.row, pu_c.facing)
                        behind_pu = placed_cell_map.get(bc_pp)
                        if behind_pu is not None:
                            for cov_bh in _placed_active_stackable_covs(behind_pu):
                                self.layers[cov_bh] = self.layers.get(cov_bh, 0) + add_pp
                elif u_n == "野鬃" and "卡西米尔" in active_map:
                    # 野鬃：<战斗中>部署时使已激活的【卡西米尔】层数+1/+2（每回合至多叠加2/4层 + 薇薇安娜加成）
                    redeps_w = result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0
                    eff_w_cap = int(round(((4 if pu_c.unit.elite else 2) + viv_add) * cap_mult * m3_mult))
                    add_w = min(eff_w_cap, (1 + redeps_w) * (2 if pu_c.unit.elite else 1))
                    if add_w > 0:
                        self.layers["卡西米尔"] = self.layers.get("卡西米尔", 0) + add_w
                elif u_n == "砾":
                    # 砾：<战斗中>部署时使已激活的【卡西米尔】【不屈】层数+2/+4（每场战斗至多叠加12/24层 + 薇薇安娜加成）
                    redeps_g = result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0
                    eff_g_cap = int(round(((24 if pu_c.unit.elite else 12) + viv_add) * cap_mult * m3_mult))
                    add_g = min(eff_g_cap, (1 + redeps_g) * (4 if pu_c.unit.elite else 2))
                    if add_g > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_g += amiya_bonus_kj
                            amiya_used_kj = True
                        for cov_g in ("卡西米尔", "不屈"):
                            if cov_g in active_map:
                                self.layers[cov_g] = self.layers.get(cov_g, 0) + add_g
                elif u_n == "瑕光":
                    # 瑕光：<战斗中>部署时使自身已激活的盟约层数+3/+6（每场战斗至多叠加9/18层 + 薇薇安娜加成）
                    redeps_bl = result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0
                    eff_bl_cap = int(round(((18 if pu_c.unit.elite else 9) + viv_add) * cap_mult * m3_mult))
                    add_bl = min(eff_bl_cap, (1 + redeps_bl) * (6 if pu_c.unit.elite else 3))
                    if add_bl > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_bl += amiya_bonus_kj
                            amiya_used_kj = True
                        for cov_bl in _placed_active_stackable_covs(pu_c):
                            self.layers[cov_bl] = self.layers.get(cov_bl, 0) + add_bl
                elif u_n == "锏":
                    # 2.8.01 锏：<战斗中>部署时使自身已激活的盟约层数+8/+16（每场战斗至多叠加24/48层 + 薇薇安娜/凛御银灰/Mon3tr）
                    redeps_jn = result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0
                    eff_jn_cap = int(round(((48 if pu_c.unit.elite else 24) + viv_add) * cap_mult * m3_mult))
                    add_jn = min(eff_jn_cap, (1 + redeps_jn) * (16 if pu_c.unit.elite else 8))
                    if add_jn > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_jn += amiya_bonus_kj
                            amiya_used_kj = True
                        for cov_jn in _placed_active_stackable_covs(pu_c):
                            self.layers[cov_jn] = self.layers.get(cov_jn, 0) + add_jn
                elif u_n == "地灵" and "莱塔尼亚" in active_map:
                    # 2.8.01 地灵：<战斗中>攻击范围内每击倒1敌使【莱塔尼亚】层数+2/+4（上限4/8 + 薇薇安娜加成）
                    kills_e = result.unit_kill_witness[pu_idx] if pu_idx < len(result.unit_kill_witness) else 0
                    eff_e_cap = int(round(((8 if pu_c.unit.elite else 4) + viv_add) * cap_mult * m3_mult))
                    add_e = min(eff_e_cap, kills_e * (4 if pu_c.unit.elite else 2))
                    if add_e > 0:
                        self.layers["莱塔尼亚"] = self.layers.get("莱塔尼亚", 0) + add_e
                elif u_n == "黑键" and "莱塔尼亚" in active_map:
                    # 2.8.01 黑键：移除精准，攻击范围内每击倒1敌使【莱塔尼亚】层数+1/+2（上限14/28 + 薇薇安娜加成）
                    kills_eb = result.unit_kill_witness[pu_idx] if pu_idx < len(result.unit_kill_witness) else 0
                    eff_eb_cap = int(round(((28 if pu_c.unit.elite else 14) + viv_add) * cap_mult * m3_mult))
                    add_eb = min(eff_eb_cap, kills_eb * (2 if pu_c.unit.elite else 1))
                    if add_eb > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_eb += amiya_bonus_kj
                            amiya_used_kj = True
                        self.layers["莱塔尼亚"] = self.layers.get("莱塔尼亚", 0) + add_eb
                elif u_n == "纯烬艾雅法拉":
                    # 纯烬艾雅法拉：<战斗中>广域3-17攻击范围内每击倒1敌使【莱塔尼亚】【聚合】层数+2/+4（上限20/40 + 薇薇安娜加成！）
                    kills_ea = result.unit_kill_witness[pu_idx] if pu_idx < len(result.unit_kill_witness) else 0
                    eff_ea_cap = int(round(((40 if pu_c.unit.elite else 20) + viv_add) * cap_mult * m3_mult))
                    add_ea = min(eff_ea_cap, kills_ea * (4 if pu_c.unit.elite else 2))
                    if add_ea > 0:
                        if amiya_bonus_kj > 0 and not amiya_used_kj:
                            add_ea += amiya_bonus_kj
                            amiya_used_kj = True
                        for cov_ea in ("莱塔尼亚", "聚合"):
                            if cov_ea in active_map:
                                self.layers[cov_ea] = self.layers.get(cov_ea, 0) + add_ea
                elif u_n == "斯卡蒂" and "阿戈尔" in active_map:
                    # 斯卡蒂：<战斗中>部署时使已激活【阿戈尔】+4/+8（上限 8/16 + 薇薇安娜/凛御银灰/Mon3tr！）
                    sk_deps = 1 + (result.unit_redeploys[pu_idx] if pu_idx < len(result.unit_redeploys) else 0)
                    eff_sk_cap = int(round(((16 if pu_c.unit.elite else 8) + viv_add) * cap_mult * m3_mult))
                    add_sk = min(eff_sk_cap, sk_deps * (8 if pu_c.unit.elite else 4))
                    if add_sk > 0:
                        self.layers["阿戈尔"] = self.layers.get("阿戈尔", 0) + add_sk
                elif u_n == "安哲拉":
                    # 官方 V3_1_1 安哲拉：<战斗中>仅统计 killer === 安哲拉 的直接击倒（含其吞噬击倒友军），使已激活【阿戈尔】【助力】+3/+6（上限 9/18）
                    kills_an = result.unit_direct_kills[pu_idx] if pu_idx < len(result.unit_direct_kills) else 0
                    eff_an_cap = int(round(((18 if pu_c.unit.elite else 9) + viv_add) * cap_mult * m3_mult))
                    add_an = min(eff_an_cap, kills_an * (6 if pu_c.unit.elite else 3))
                    if add_an > 0:
                        for cov_an in ("阿戈尔", "助力"):
                            if cov_an in active_map:
                                self.layers[cov_an] = self.layers.get(cov_an, 0) + add_an
                elif u_n == "浊心斯卡蒂" and "阿戈尔" in active_map:
                    # 浊心斯卡蒂：<战斗中>攻击范围内每有一名我方干员部署使已激活【阿戈尔】+2/+4（上限 20/40）
                    dep_s2 = result.unit_ally_deploy_witness[pu_idx] if pu_idx < len(result.unit_ally_deploy_witness) else 0
                    eff_s2_cap = int(round(((40 if pu_c.unit.elite else 20) + viv_add) * cap_mult * m3_mult))
                    add_s2 = min(eff_s2_cap, dep_s2 * (4 if pu_c.unit.elite else 2))
                    if add_s2 > 0:
                        self.layers["阿戈尔"] = self.layers.get("阿戈尔", 0) + add_s2
                elif u_n == "流明":
                    # 流明官方原文：<战斗结束时>每有一名存活的我方干员，使已激活的【伊比利亚】【聚合】层数 +1/+2
                    surv_lm = max(0, int(result.surviving_allies))
                    add_lm = int(round(surv_lm * (2 if pu_c.unit.elite else 1) * cap_mult * m3_mult))
                    if add_lm > 0:
                        for cov_lm in ("伊比利亚", "聚合"):
                            if cov_lm in active_map:
                                self.layers[cov_lm] = self.layers.get(cov_lm, 0) + add_lm
                elif u_n == "伺夜":
                    # 伺夜官方原文：<战斗中>每击倒一名敌人使已激活的【叙拉古】【精准】层数 +2/+4（每回合至多 8/16 层）
                    kills_sy = result.unit_kill_witness[pu_idx] if pu_idx < len(result.unit_kill_witness) else 0
                    eff_sy_cap = int(round(((16 if pu_c.unit.elite else 8) + viv_add) * cap_mult * m3_mult))
                    add_sy = min(eff_sy_cap, kills_sy * (4 if pu_c.unit.elite else 2))
                    if add_sy > 0:
                        for cov_sy in ("叙拉古", "精准"):
                            if cov_sy in active_map:
                                self.layers[cov_sy] = self.layers.get(cov_sy, 0) + add_sy
                elif u_n == "荒芜拉普兰德" and "叙拉古" in active_map:
                    # 官方 V3_1_1 荒芜拉普兰德：普通自身范围击倒 +2（上限 20）；精锐仅统计【叙拉古】干员实际击倒（上限 40）
                    if pu_c.unit.elite:
                        if result.siracusa_kills > 0 or result.unit_direct_kills:
                            kills_al = result.siracusa_kills
                        else:
                            kills_al = sum(
                                result.unit_kill_witness[idx_k]
                                for idx_k, p_k in enumerate(placement.placed)
                                if idx_k < len(result.unit_kill_witness) and "叙拉古" in p_k.unit.unit_covs
                            )
                    else:
                        kills_al = result.unit_kill_witness[pu_idx] if pu_idx < len(result.unit_kill_witness) else 0
                    eff_al_cap = int(round(((40 if pu_c.unit.elite else 20) + viv_add) * cap_mult * m3_mult))
                    add_al = min(eff_al_cap, kills_al * (4 if pu_c.unit.elite else 2))
                    if add_al > 0:
                        self.layers["叙拉古"] = self.layers.get("叙拉古", 0) + add_al
                elif u_n == "余":
                    # 余官方原文：<战斗中>周围八格每有一名敌人触发元素损伤爆发使自身已激活盟约+1/+2（上限 8/16 层）
                    eb_yu = result.unit_elem_burst_witness[pu_idx] if pu_idx < len(result.unit_elem_burst_witness) else 0
                    eff_yu_cap = int(round(((16 if pu_c.unit.elite else 8) + viv_add) * cap_mult * m3_mult))
                    add_yu = min(eff_yu_cap, eb_yu * (2 if pu_c.unit.elite else 1))
                    if add_yu > 0:
                        for cov_yu in _placed_active_stackable_covs(pu_c):
                            self.layers[cov_yu] = self.layers.get(cov_yu, 0) + add_yu
                elif u_n == "烛煌":
                    # 烛煌官方原文：<战斗中>攻击范围内每有一名敌人触发元素损伤爆发使已激活的【炎】【维多利亚】+1/+2（上限 12/24 层）
                    eb_zh = result.unit_elem_burst_witness[pu_idx] if pu_idx < len(result.unit_elem_burst_witness) else 0
                    eff_zh_cap = int(round(((24 if pu_c.unit.elite else 12) + viv_add) * cap_mult * m3_mult))
                    add_zh = min(eff_zh_cap, eb_zh * (2 if pu_c.unit.elite else 1))
                    if add_zh > 0:
                        for cov_zh in ("炎", "维多利亚"):
                            if cov_zh in active_map:
                                self.layers[cov_zh] = self.layers.get(cov_zh, 0) + add_zh

            # 【阿戈尔】真实空间吞噬叠层（等同被吞噬者等阶）+ 策略『崇高牺牲(band_clementia)』阿戈尔被击倒叠加等同其等阶层数！
            if "阿戈尔" in active_map:
                if result.aegir_devour_layers > 0:
                    self.layers["阿戈尔"] = self.layers.get("阿戈尔", 0) + result.aegir_devour_layers
                if self.strategy_id == "band_clementia" and result.aegir_knockdown_tiers:
                    self.layers["阿戈尔"] = self.layers.get("阿戈尔", 0) + sum(result.aegir_knockdown_tiers)

            # 耀骑士临光被击倒召唤整备最右侧【卡西米尔】【突袭】干员后，双方已激活盟约各 +6/精锐+12（每名干员每回合至多 12/24 层 + 薇薇安娜加成！）
            if result.nearl_summon_events:
                nearl_acc: dict[int, int] = {}
                summoned_acc: dict[str, int] = {}
                bench_by_name = {bu_b.spec.name: bu_b for bu_b in kaz_bench_src}
                for n_idx, sum_name in result.nearl_summon_events:
                    if n_idx >= len(placement.placed):
                        continue
                    pu_n = placement.placed[n_idx]
                    per_n = 12 if pu_n.unit.elite else 6
                    n_cov_set = set(pu_n.unit.unit_covs) or {"卡西米尔", "突袭"}
                    n_cap = (24 if pu_n.unit.elite else 12) + _viviana_cap_add(n_idx, n_cov_set)
                    prev_n = nearl_acc.get(n_idx, 0)
                    add_n = min(per_n, max(0, n_cap - prev_n))
                    if add_n > 0:
                        nearl_acc[n_idx] = prev_n + add_n
                        for cov_n in _placed_active_stackable_covs(pu_n):
                            self.layers[cov_n] = self.layers.get(cov_n, 0) + add_n
                    b_inst = bench_by_name.get(sum_name)
                    if b_inst is not None:
                        s_covs = set(b_inst.effective_covenants())
                        if "调和" in s_covs and "调和" in active_map:
                            s_covs = s_covs | active_cores_post
                        s_cap = (24 if pu_n.unit.elite else 12) + _viviana_cap_add(-1, s_covs)
                        prev_s = summoned_acc.get(sum_name, 0)
                        add_s = min(per_n, max(0, s_cap - prev_s))
                        if add_s > 0:
                            summoned_acc[sum_name] = prev_s + add_s
                            for cov_s in s_covs:
                                if cov_s in active_map and cov_s not in NON_STACKABLE_COVENANTS:
                                    self.layers[cov_s] = self.layers.get(cov_s, 0) + add_s

            # 整备区被召唤入场的【野鬃/砾/瑕光】同步结算其『部署时』叠层（兼容原场上换下后再次召回的干员）！
            if result.bench_unit_deploys:
                bench_by_name = {bu_b.spec.name: bu_b for bu_b in (list(self.board) + list(kaz_bench_src))}
                for b_name, b_cnt in result.bench_unit_deploys:
                    b_inst = bench_by_name.get(b_name)
                    if b_inst is None or b_cnt <= 0:
                        continue
                    b_covs = set(b_inst.effective_covenants())
                    b_viv = _viviana_cap_add(-1, b_covs)
                    if b_name == "野鬃" and "卡西米尔" in active_map:
                        self.layers["卡西米尔"] = self.layers.get("卡西米尔", 0) + min(
                            (4 if b_inst.elite else 2) + b_viv, b_cnt * (2 if b_inst.elite else 1)
                        )
                    elif b_name == "砾":
                        add_bg = min((24 if b_inst.elite else 12) + b_viv, b_cnt * (4 if b_inst.elite else 2))
                        for cov_bg in ("卡西米尔", "不屈"):
                            if cov_bg in active_map:
                                self.layers[cov_bg] = self.layers.get(cov_bg, 0) + add_bg
                    elif b_name == "瑕光":
                        add_bb2 = min((18 if b_inst.elite else 9) + b_viv, b_cnt * (6 if b_inst.elite else 3))
                        for cov_bb2 in b_covs:
                            if cov_bb2 in active_map and cov_bb2 not in NON_STACKABLE_COVENANTS:
                                self.layers[cov_bb2] = self.layers.get(cov_bb2, 0) + add_bb2
                    elif b_name == "锏":
                        add_jn2 = min((48 if b_inst.elite else 24) + b_viv, b_cnt * (16 if b_inst.elite else 8))
                        for cov_jn2 in b_covs:
                            if cov_jn2 in active_map and cov_jn2 not in NON_STACKABLE_COVENANTS:
                                self.layers[cov_jn2] = self.layers.get(cov_jn2, 0) + add_jn2

            post_kj_delta = self._score_layer_deltas(
                post_kj_before,
                active_covenants=set(active_map.keys()),
            )
            if post_kj_delta > 0.0:
                weighted_layer_gain += post_kj_delta
                next_bonus_gold += self._update_layer_milestones(active_map)

        # 赫拉格阵亡后再部署补触发：若未通过 2 档突袭吃满 3 次部署且本波存在干员阵亡，补触发 1 次再部署叠层（不超过单场 12/24 上限）
        if hellagur_units and 0 < hellagur_deploys_used < 3 and result.operator_deaths > 0:
            redeploy_before = dict(self.layers)
            for hu in hellagur_units:
                per_dep = 8 if hu.elite else 4
                if "乌萨斯" in active_map:
                    self.layers["乌萨斯"] = self.layers.get("乌萨斯", 0) + per_dep
                if "突袭" in active_map:
                    self.layers["突袭"] = self.layers.get("突袭", 0) + per_dep
            weighted_layer_gain += self._score_layer_deltas(
                redeploy_before,
                active_covenants=set(active_map.keys()),
            )

        has_healer_now = any(u.spec.is_healer for u in self.board)
        ranged_on_board = sum(1 for u in self.board if not u.spec.is_melee)
        self.total_ranged_deaths += result.ranged_deaths
        hp_before = int(self.hp)
        eff_hp_damage = cap_round_hp_damage(
            self.round_num,
            result.hp_damage,
            is_boss_round=(self.round_num >= BOSS_ROUND_START or result.boss_total > 0),
        )
        self.total_hp_damage_taken += eff_hp_damage
        self._last_step_round_ended = True
        self._last_step_wave_leaked = eff_hp_damage > 0

        # 精确追踪 R14 最终攻势 / R15 隐秘核心 Boss 击杀与削血进度（若合成测试波无 Boss 标记则回退按 0 漏怪判定）
        if result.boss_total > 0:
            wave_boss_cleared = (result.boss_leaks == 0) and (result.boss_killed >= result.boss_total)
            wave_boss_dmg_ratio = max(
                0.0,
                min(1.0, 1.0 - float(result.boss_hp_remaining) / max(1.0, float(result.boss_hp_total))),
            )
        else:
            wave_boss_cleared = result.hp_damage <= 0
            wave_boss_dmg_ratio = float(result.killed) / max(1, result.total_enemies)
        if self.round_num == 14:
            self.r14_boss_cleared = wave_boss_cleared
            self.r14_boss_dmg_ratio = wave_boss_dmg_ratio
        elif self.round_num >= TOTAL_ROUNDS:
            self.r15_boss_cleared = wave_boss_cleared
            self.r15_boss_dmg_ratio = wave_boss_dmg_ratio

        if self.greedy_stack_mode:
            # 「一瘤到底」联机队友兜底极限叠层模式：队友兜底绝不扣血、必打满 15 回合，完全无视掉血与远程死亡，全力冲核心高价值叠层！
            round_reward = min(6.0, weighted_layer_gain * 0.05)
        elif self.stack_boss_reward:
            # 「叠层 + Boss 决战」模式（V7.1 单次通关率主导 + 扣血前血量单档倍率 + 官方扣血上限）：
            #   - 官方 V3_1_1 单回合扣血上限：常规回合（R1–R13）统一封顶 10 点，Boss 回合（R14/R15）不设上限；
            #   - R1–R14 队友兜底锁 1 血，保证 100% 进入 R14/R15 Boss 战考核；
            #   - 扣血惩罚按扣血前血量 hp_before 单档查表（不跨档分段积分）：
            #       * hp_before > 20：0x（自由卖血发育区，保留微弱 kill_ratio 避免空场摆烂）
            #       * 10 <= hp_before <= 20：1x（-0.08/HP，健康叠层收益稳高于扣血惩罚）
            #       * hp_before < 10：4x（-0.32/HP，红线保血惩罚压过叠层收益）
            #   - 叠层权重下调为 0.020（单波封顶 1.45），且终局叠层奖受 Boss 实战击杀门控！
            kill_ratio = float(result.killed) / max(1, result.total_enemies)
            vhp_before = int(self.virtual_hp)
            if eff_hp_damage > 0:
                self.total_leaks += result.leaks
                self.virtual_hp = vhp_before - eff_hp_damage
                if self.virtual_hp <= 0 or (hp_before - eff_hp_damage <= 0):
                    self.would_have_died = True
                    if self.round_num <= BOSS_ROUND_START:
                        self.died_by_r14 = True
                if self.round_num < TOTAL_ROUNDS:
                    self.hp = max(1, hp_before - eff_hp_damage)
                else:
                    self.hp = max(0, hp_before - eff_hp_damage)
                if self.negative_hp_penalty:
                    hp_pen = compute_signed_hp_penalty(
                        vhp_before,
                        eff_hp_damage,
                        is_bonus_round=bool(self.r14_primary_clear and self.round_num >= TOTAL_ROUNDS),
                        max_penalty_dmg=(10 if self.round_num == BOSS_ROUND_START else None),
                    )
                else:
                    tier_mult = hp_loss_tier_multiplier(hp_before)
                    if self.smooth_boss_reward and tier_mult > 1.5:
                        # 联机叠层防近视保血：温和收紧红线倍率（4x -> 1.5x），避免 R1–R13 方差淹没 R15 Boss 战
                        tier_mult = 1.5
                    hp_pen = -0.08 * tier_mult * float(eff_hp_damage)
                leak_term = hp_pen + 0.18 * kill_ratio
            else:
                leak_term = 0.22 if self.round_num < 14 else 0.0
            if self.round_num == BOSS_ROUND_START:
                self.real_r14_cleared = bool(self.r14_boss_cleared and (not self.died_by_r14) and self.virtual_hp > 0)

            round_layer_rew = (
                min(0.85, weighted_layer_gain * 0.012)
                if self.smooth_boss_reward
                else min(1.45, weighted_layer_gain * 0.020)
            )
            round_reward = round_layer_rew + leak_term
            if temp_ursus_pool > 0 and (self.focus_faction in (None, "乌萨斯")):
                round_reward += min(0.35, temp_ursus_pool * 0.003)
            # 核心阵容阶梯引导：专精冲 6 核；通才公平支持 6 核与双 3 核（不歧视双 3 核 / 精准奥术灵巧流派）
            if self.stage2_focus_weight > 0.0:
                if self.focus_faction:
                    f_cnt_sb = counts.get(self.focus_faction, 0)
                    if f_cnt_sb >= 6:
                        round_reward += 0.35 * self.stage2_focus_weight
                    elif f_cnt_sb == 5:
                        round_reward += 0.18 * self.stage2_focus_weight
                    elif f_cnt_sb == 4:
                        round_reward += 0.08 * self.stage2_focus_weight
                    elif f_cnt_sb == 3:
                        round_reward += 0.04 * self.stage2_focus_weight
                else:
                    f_cnt_sb = max(
                        (counts.get(c, 0) for c in self.catalog.core_covenants if c not in self.banned_core),
                        default=0,
                    )
                    active_core_3c_cnt = sum(
                        1
                        for c in self.catalog.core_covenants
                        if c not in self.banned_core and active_map.get(c, 0) >= 1
                    )
                    if f_cnt_sb >= 6:
                        round_reward += 0.30 * self.stage2_focus_weight
                    elif active_core_3c_cnt >= 2:
                        round_reward += 0.22 * self.stage2_focus_weight
                    elif f_cnt_sb == 5:
                        round_reward += 0.16 * self.stage2_focus_weight
                    elif f_cnt_sb == 4:
                        round_reward += 0.08 * self.stage2_focus_weight
                    elif f_cnt_sb == 3:
                        round_reward += 0.04 * self.stage2_focus_weight
            # R14 最终攻势 Boss 考核奖：r14_primary_clear 时打过 R14 即官方正式通关（含真存活额外奖），否则沿用旧版 R15 主导口径
            if self.round_num == 14:
                if self.r14_primary_clear:
                    d_r14 = max(0.0, min(1.0, float(self.r14_boss_dmg_ratio)))
                    prog_r14 = -4.0 + 6.0 * min(d_r14, 0.5) + 12.0 * max(0.0, d_r14 - 0.5)
                    r14_kill_bonus = 16.0 if self.r14_boss_cleared else 0.0
                    r14_alive_bonus = 8.0 if self.real_r14_cleared else 0.0
                    round_reward += (
                        prog_r14
                        + r14_kill_bonus
                        + r14_alive_bonus
                        + (0.25 if (self.r14_boss_cleared and eff_hp_damage <= 0) else 0.0)
                    )
                elif self.r14_boss_cleared:
                    round_reward += 10.0 + (0.25 if eff_hp_damage <= 0 else 0.0)
                else:
                    round_reward += 4.5 * self.r14_boss_dmg_ratio - 2.5
        elif self.pure_outcome_reward:
            # #121 纯胜负零引导自悟模式：100% 剥离一切阵营偏置/升本/合精锐/穿装/叠层/摆位/废钱/远程阵亡人工塑形，仅按纯粹战斗结果打分！
            if eff_hp_damage <= 0:
                round_reward = 1.0 + 0.08 * max(0, self.round_num - 8)
            else:
                self.hp = max(0, hp_before - eff_hp_damage)
                self.total_leaks += result.leaks
                kill_ratio = result.killed / max(1, result.total_enemies)
                round_reward = 0.35 * kill_ratio - 0.25 * eff_hp_damage
        else:
            # V7.1 真实血量单人模式：单回合扣血上限（R1–R5=5、R6–R15=10）+ 按扣血前血量单档倍率（>20=0x、10..20=1x、<10=4x）
            # 且当 hp_before >= 10 时解锁防卖血断崖门控，允许 AI 在安全血量合理卖血发育叠层！
            late_bonus = 0.12 * max(0, self.round_num - 8)
            if eff_hp_damage <= 0:
                round_reward = 1.40 + late_bonus + min(0.42, weighted_layer_gain * 0.014)
                # 临时层数奖励敏感度：让 AI 明确感知 6 乌萨斯 / 塔露拉 / 烈夏 / 多功能补剂带来的额外临时层战斗与转化价值！
                if temp_ursus_pool > 0 and (self.focus_faction in (None, "乌萨斯")):
                    round_reward += min(0.55, temp_ursus_pool * 0.0045)
                # 大谢拉格（雪山巨人 + 全场冻结链）0 漏怪实战奖励敏感度：引导 AI 优先选保留雪山巨人的策略并组齐冻结控制链！
                if (result.snow_giant_spawned or result.total_freezes > 0) and (self.focus_faction in (None, "谢拉格")):
                    round_reward += (0.22 if result.snow_giant_spawned else 0.0) + min(0.35, result.total_freezes * 0.012)
                # 大萨尔贡（6核流沙地面 + 300攻速动态叠栈）0 漏怪实战奖励敏感度：引导 AI 高频开技能铺满流沙与攻速上限！
                if (result.quicksand_spawned or result.sargon_peak_aspd >= 60.0) and (self.focus_faction in (None, "萨尔贡")):
                    round_reward += (0.22 if result.quicksand_spawned else 0.0) + min(0.32, result.sargon_peak_aspd * 0.001)
                # 大卡西米尔（6核真伤 + 整备接力 + 3核部署增攻）0 漏怪实战奖励敏感度：引导 AI 保留整备区卡西米尔替补并打满 6 核真伤！
                if (result.kazimierz_true_dmg_total > 0.0 or result.kazimierz_bench_summons > 0) and (self.focus_faction in (None, "卡西米尔")):
                    round_reward += (0.18 if result.kazimierz_true_dmg_total > 0.0 else 0.0) + min(0.24, result.kazimierz_bench_summons * 0.08)
                # 大莱塔尼亚（6核一个乐部攻速光环 + 召唤海）0 漏怪实战奖励敏感度：引导 AI 凑齐 6 莱触发乐部群攻与小鼓技力永动！
                if (result.leithanien_yuebu_spawned > 0 or result.leithanien_peak_summons >= 4) and (self.focus_faction in (None, "莱塔尼亚")):
                    round_reward += (0.20 if result.leithanien_yuebu_spawned > 0 else 0.0) + min(0.26, result.leithanien_peak_aspd * 0.0012)
                # 炎/叙拉古/伊比利亚/维多利亚/阿戈尔 0 漏怪实战机制奖励敏感度（精准对齐已训五大阵营！）
                if result.yan_elem_bursts > 0 and (self.focus_faction in (None, "炎")):
                    round_reward += min(0.32, 0.10 + result.yan_elem_bursts * 0.025)
                if result.siracusa_true_aoe_dmg > 0.0 and (self.focus_faction in (None, "叙拉古")):
                    round_reward += min(0.34, 0.14 + result.siracusa_true_aoe_dmg * 1.5e-6)
                if result.iberia_bounces > 0 and (self.focus_faction in (None, "伊比利亚")):
                    round_reward += min(0.32, 0.12 + result.iberia_bounces * 0.015)
                if (result.aegir_devour_count > 0 or result.aegir_revives > 0) and (self.focus_faction in (None, "阿戈尔")):
                    round_reward += min(0.34, result.aegir_devour_count * 0.08 + result.aegir_revives * 0.08)
                if active_map.get("维多利亚", 0) >= 1 and (self.focus_faction in (None, "维多利亚")):
                    vic_eq_u = sum(1 for u_v in self.board if "维多利亚" in u_v.effective_covenants() and u_v.equips)
                    if vic_eq_u >= 2:
                        round_reward += min(0.32, vic_eq_u * 0.05)
                if self.round_num >= 6 and has_healer_now and result.operator_deaths == 0:
                    round_reward += 0.08
                if self.round_num >= 4 and ranged_on_board > 0 and result.ranged_deaths == 0:
                    # 保护远程高台核心零阵亡小额正反馈（不吓退买远程主C，同时鼓励配奶/前排/龟缩保护）
                    round_reward += 0.06
                if self.stage2_focus_weight > 0.0:
                    if self.focus_faction:
                        f_cnt_now = counts.get(self.focus_faction, 0)
                        if f_cnt_now >= 6:
                            round_reward += 0.45 * self.stage2_focus_weight
                        elif f_cnt_now == 5:
                            round_reward += 0.24 * self.stage2_focus_weight
                        elif f_cnt_now == 4:
                            round_reward += 0.10 * self.stage2_focus_weight
                        elif f_cnt_now == 3:
                            round_reward += 0.04 * self.stage2_focus_weight
                    else:
                        f_cnt_now = max(
                            (counts.get(c, 0) for c in self.catalog.core_covenants if c not in self.banned_core),
                            default=0,
                        )
                        active_core_3c_solo = sum(
                            1
                            for c in self.catalog.core_covenants
                            if c not in self.banned_core and active_map.get(c, 0) >= 1
                        )
                        if f_cnt_now >= 6:
                            round_reward += 0.45 * self.stage2_focus_weight
                        elif active_core_3c_solo >= 2:
                            round_reward += 0.32 * self.stage2_focus_weight
                        elif f_cnt_now == 5:
                            round_reward += 0.24 * self.stage2_focus_weight
                        elif f_cnt_now == 4:
                            round_reward += 0.10 * self.stage2_focus_weight
                        elif f_cnt_now == 3:
                            round_reward += 0.04 * self.stage2_focus_weight
            else:
                self.hp = max(0, hp_before - eff_hp_damage)
                self.total_leaks += result.leaks
                kill_ratio = result.killed / max(1, result.total_enemies)
                tier_mult = hp_loss_tier_multiplier(hp_before)
                if self.smooth_boss_reward and tier_mult > 1.5:
                    # 联机叠层防近视保血：温和收紧红线倍率（4x -> 1.5x），避免 R1–R13 方差淹没 R15 Boss 战
                    tier_mult = 1.5
                hp_pen = -0.08 * tier_mult * float(eff_hp_damage)
                if hp_before >= 10:
                    # 解锁安全/中血量防卖血门控：保留健康叠层收益（>20 血 0x 免罚，10 到 20 血 1x 轻罚且低于健康叠层）与 0.6x 核心阶梯
                    round_reward = 0.35 * kill_ratio + min(1.20, weighted_layer_gain * 0.020) + hp_pen
                    if self.stage2_focus_weight > 0.0:
                        if self.focus_faction:
                            f_cnt_leak = counts.get(self.focus_faction, 0)
                            ladder_raw = (
                                0.45 if f_cnt_leak >= 6 else (0.24 if f_cnt_leak == 5 else (0.10 if f_cnt_leak == 4 else (0.04 if f_cnt_leak == 3 else 0.0)))
                            )
                        else:
                            f_cnt_leak = max(
                                (counts.get(c, 0) for c in self.catalog.core_covenants if c not in self.banned_core),
                                default=0,
                            )
                            active_3c_leak = sum(
                                1
                                for c in self.catalog.core_covenants
                                if c not in self.banned_core and active_map.get(c, 0) >= 1
                            )
                            ladder_raw = (
                                0.45 if f_cnt_leak >= 6 else (0.32 if active_3c_leak >= 2 else (0.24 if f_cnt_leak == 5 else (0.10 if f_cnt_leak == 4 else (0.04 if f_cnt_leak == 3 else 0.0))))
                            )
                        round_reward += 0.6 * ladder_raw * self.stage2_focus_weight
                else:
                    # <10 血红线区（4x = -0.32/HP）：强制收紧叠层上限，保命守线优先
                    round_reward = 0.20 * kill_ratio + min(0.30, weighted_layer_gain * 0.012) + hp_pen

            # 远程/高台干员死亡惩罚：无论本波是否守住，送掉高台远程干员均扣分，迫使 AI 重视前排、医疗与站位保护
            if result.ranged_deaths > 0:
                round_reward -= min(1.25, 0.25 * result.ranged_deaths)

        # 3. 结算余钱清零或「利滚利」利息（#131 严惩废金 + 防作弊「锁核心卡免罚」规则，含 R15 决战波）
        carry_gold = 0
        if self.strategy_id == "band_cannot" and self.round_num < TOTAL_ROUNDS:
            # 官方 V3_1_1 利滚利（band_cannot）：所有剩余资金全额结转下回合（无 5 金结转上限），仅利息封顶 +1（>=5 金给 +1）
            interest = 1 if self.money >= 5 else 0
            carry_gold = self.money + interest
            wasted = 0
        else:
            wasted = self.money

        if wasted > 0:
            if self._has_frozen_unaffordable_core_card():
                self.total_frozen_exempt_gold += wasted
                self.total_frozen_exempt_rounds += 1
            else:
                self.total_gold_wasted += wasted
                if (
                    not self.pure_outcome_reward
                    and not self.greedy_stack_mode
                    and self._has_legal_gold_spend_path()
                ):
                    if self.stack_boss_reward:
                        round_reward -= min(1.80, 0.15 * wasted)
                    else:
                        round_reward -= min(4.00, 0.35 * wasted)

        # 未锁血时也按 R14 结算后的真实剩余血量记录正式通关。R15 不能推翻该结果。
        if not self.stack_boss_reward and not self.greedy_stack_mode:
            self.virtual_hp = self.hp
            self.would_have_died |= self.hp <= 0
            if self.round_num <= BOSS_ROUND_START:
                self.died_by_r14 |= self.hp <= 0
            if self.round_num == BOSS_ROUND_START:
                self.real_r14_cleared = self.r14_boss_cleared and not self.died_by_r14
            if self.r14_primary_clear and self.round_num == BOSS_ROUND_START:
                if not self.real_r14_cleared:
                    self.done = True
                    return round_reward - (8.0 if self.pure_outcome_reward else 10.0)
                round_reward += (20.0 + 0.35 * self.hp if self.pure_outcome_reward else 24.0 + 0.25 * self.hp)
            if self.r14_primary_clear and self.round_num >= TOTAL_ROUNDS:
                self.done = True
                return max(0.0, round_reward) + (12.0 if self.r15_boss_cleared else 0.0)

        # 4. 判定胜负终局
        if self.greedy_stack_mode:
            if self.round_num >= TOTAL_ROUNDS:
                self.done = True
                core_set_end = set(self.catalog.core_covenants)
                stack_score = (
                    float(self.layers.get(self.focus_faction, 0))
                    if self.focus_faction
                    else float(sum(v for k, v in self.layers.items() if k in core_set_end))
                )
                return round_reward + 0.05 * stack_score
        elif self.stack_boss_reward:
            if self.round_num >= TOTAL_ROUNDS:
                self.done = True
                core_set_end = set(self.catalog.core_covenants)
                if self.focus_faction:
                    stack_score = float(self.layers.get(self.focus_faction, 0))
                else:
                    valued_covs = core_set_end | HIGH_VALUE_AUX_COVENANTS
                    stack_score = min(
                        750.0,
                        float(sum(self.layers.get(c, 0) for c in active_map if c in valued_covs)),
                    )
                raw_terminal_stack = min(12.0, 0.018 * stack_score)
                # Outcome-Gated 战力转化门控：击杀 R15 Boss 兑现 100% 终局叠层奖；未击杀仅按削血比例兑现最多 25%
                if self.r15_boss_cleared:
                    terminal_stack = raw_terminal_stack
                else:
                    terminal_stack = raw_terminal_stack * (0.25 * self.r15_boss_dmg_ratio)
                focus_clear_bonus = 0.0
                if self.focus_faction:
                    f_stage_sb = active_map.get(self.focus_faction, 0)
                    if f_stage_sb >= 2:
                        focus_clear_bonus = 2.0 + 1.5 * self.stage2_focus_weight
                    elif f_stage_sb == 1:
                        focus_clear_bonus = 0.8
                elif self.stage2_focus_weight > 0.0:
                    best_stage_sb = max(
                        (active_map.get(c, 0) for c in self.catalog.core_covenants if c not in self.banned_core),
                        default=0,
                    )
                    active_core_3c_end = sum(
                        1
                        for c in self.catalog.core_covenants
                        if c not in self.banned_core and active_map.get(c, 0) >= 1
                    )
                    if best_stage_sb >= 2:
                        focus_clear_bonus = 2.0 + 1.5 * self.stage2_focus_weight
                    elif active_core_3c_end >= 2:
                        focus_clear_bonus = 1.5 + 1.0 * self.stage2_focus_weight
                    elif best_stage_sb == 1:
                        focus_clear_bonus = 0.8
                if self.r14_primary_clear:
                    # 官方单人规则：R14 最终攻势打过即正式通关，R15 隐秘核心为高额加赛奖励（不因 R15 未击杀倒扣正式通关成果）
                    d_r14 = max(0.0, min(1.0, float(self.r14_boss_dmg_ratio)))
                    d_r15 = max(0.0, min(1.0, float(self.r15_boss_dmg_ratio)))
                    elite_eq_worn = sum(
                        1
                        for u_b in self.board
                        for eq_b in u_b.equips
                        if eq_b.elite or eq_b.spec.name == "天马之耀"
                    )
                    eq_gate = 1.0 if self.r14_boss_cleared else max(d_r14, d_r15)
                    elite_eq_bonus = min(1.80, elite_eq_worn * 0.25) * eq_gate
                    terminal_stack = raw_terminal_stack if self.r14_boss_cleared else (raw_terminal_stack * (0.35 * d_r14))
                    perfect_both_bonus = (
                        2.0 if (self.r15_boss_cleared and self.real_r14_cleared and self.virtual_hp > 0) else 0.0
                    )
                    terminal_boss = (
                        4.0 * d_r15
                        + (12.0 if self.r15_boss_cleared else 0.0)
                        + perfect_both_bonus
                        + (focus_clear_bonus if self.r14_boss_cleared else 0.0)
                        + elite_eq_bonus
                    )
                elif self.smooth_boss_reward:
                    # V8 平滑凸进度 Boss 终局奖励：放大 50%–100% 冲斩斜率并缓解 +51.5 断崖
                    # Wave 22 防裸奔门控：场上已穿戴精锐/天马之耀装备按 R15 实际 Boss 削血比例兑现转化奖（绝不给杂装白刷分）
                    d_r15 = max(0.0, min(1.0, float(self.r15_boss_dmg_ratio)))
                    prog_r15 = -6.0 + 10.0 * min(d_r15, 0.5) + 18.0 * max(0.0, d_r15 - 0.5)
                    elite_eq_worn = sum(
                        1
                        for u_b in self.board
                        for eq_b in u_b.equips
                        if eq_b.elite or eq_b.spec.name == "天马之耀"
                    )
                    elite_eq_bonus = min(1.80, elite_eq_worn * 0.25) * (1.0 if self.r15_boss_cleared else d_r15)
                    if self.r15_boss_cleared:
                        terminal_boss = prog_r15 + 16.0 + focus_clear_bonus + elite_eq_bonus + (0.50 if eff_hp_damage <= 0 else 0.0)
                        terminal_stack = raw_terminal_stack
                    else:
                        terminal_boss = prog_r15 + elite_eq_bonus
                        terminal_stack = raw_terminal_stack * (0.35 * d_r15)
                elif self.r15_boss_cleared:
                    terminal_boss = 36.0 + focus_clear_bonus + (0.50 if eff_hp_damage <= 0 else 0.0)
                else:
                    terminal_boss = 8.0 * self.r15_boss_dmg_ratio - 8.0
                return round_reward + terminal_stack + terminal_boss
        elif self.pure_outcome_reward:
            if self.hp <= 0:
                self.done = True
                return round_reward - 8.0
            if self.round_num >= TOTAL_ROUNDS:
                self.done = True
                if result.boss_total > 0 and not self.r15_boss_cleared:
                    return round_reward - 8.0
                return round_reward + 20.0 + 0.35 * self.hp
        else:
            if self.hp <= 0:
                self.done = True
                return round_reward - 10.0

            if self.round_num >= TOTAL_ROUNDS:
                self.done = True
                if result.boss_total > 0 and not self.r15_boss_cleared:
                    return round_reward + 8.0 * self.r15_boss_dmg_ratio - 10.0
                focus_clear_bonus = 0.0
                if self.focus_faction:
                    f_stage = active_map.get(self.focus_faction, 0)
                    if f_stage >= 2:
                        focus_clear_bonus = 3.5 + 4.5 * self.stage2_focus_weight
                    elif f_stage == 1:
                        focus_clear_bonus = 1.5
                elif self.stage2_focus_weight > 0.0:
                    best_stage = max(
                        (active_map.get(c, 0) for c in self.catalog.core_covenants if c not in self.banned_core),
                        default=0,
                    )
                    active_core_3c_solo_end = sum(
                        1
                        for c in self.catalog.core_covenants
                        if c not in self.banned_core and active_map.get(c, 0) >= 1
                    )
                    if best_stage >= 2:
                        focus_clear_bonus = 3.5 + 4.5 * self.stage2_focus_weight
                    elif active_core_3c_solo_end >= 2:
                        focus_clear_bonus = 2.2 + 2.5 * self.stage2_focus_weight
                    elif best_stage == 1:
                        focus_clear_bonus = 1.5
                return round_reward + 24.0 + 0.25 * self.hp + focus_clear_bonus

        # 5. 推进到下一回合并结算新回合开局被动策略 + 全量干员 <进入休整期时> 整备能力
        if self.strategy_id == "band_closeout":
            self.closeout_cost = max(0, self.closeout_cost - 1)
        self.round_num += 1
        base_inc = self.catalog.round_income.get(self.round_num, 11)
        if self.strategy_id == "band_lmlee":
            # 官方 aceffect_band_8 (give_coin_in_round)：仅替换基础回合收入 R1=0、R2=0、R3=15，保留额外资金
            if self.round_num == 2:
                base_inc = 0
            elif self.round_num == 3:
                base_inc = 15
        self.money = (
            base_inc
            + carry_gold
            + next_bonus_gold
            + self._mlynar_gold_this_round
            + self._pending_sell_gold
            + self._doll_per_round_gold
        )
        self._pending_sell_gold = 0
        self.free_refreshes = next_free_ref
        if self.level < 6:
            self.upgrade_cost = max(0, self.upgrade_cost - 1)
        self.refreshes_this_round = 0
        self.paid_refreshes_this_round = 0
        self.steps_this_round = 0
        self._kjerag_discounted_this_round = False
        self._mlynar_gold_this_round = 0
        self._siracusa_refunded_this_round = False
        self._bonus_used_this_round = False
        self._closeout_used_this_round = False
        self._closeout_uses_this_round = 0
        self._ops_acquired_this_round = 0
        self._pending_promo_tiers = []

        # V6.2 全量官方干员 <进入休整期时> 整备与叠层能力（空弦/青枳叠层 + 白铁/铃兰先于开店；酒神/异客/band_smith/歌蕾蒂娅/机械师/耶拉/老鲤置于开店后防晋升商店被覆写）
        counts_enter = self._covenant_counts()
        active_enter_map = dict(self._active_covenants(counts_enter))
        active_enter_set = set(active_enter_map.keys())
        inv_mult_enter = self._current_investor_mult(counts_enter)

        # 空弦 / 青枳 等 <进入休整期时> 叠层
        layers_before_enter = dict(self.layers)
        enter_layers = self._apply_stack_rules("enter_rest", self.board, active_enter_set)
        if enter_layers > 0:
            self.money += self._update_layer_milestones(active_enter_map)
            if self.greedy_stack_mode or self.stack_boss_reward:
                w_enter = self._score_layer_deltas(
                    layers_before_enter,
                    active_covenants=active_enter_set,
                )
                if w_enter > 0:
                    if self.greedy_stack_mode:
                        round_reward += min(2.0, w_enter * 0.045)
                    else:
                        round_reward += min(0.60, w_enter * 0.018)

        board_snap = list(self.board)
        for u in board_snap:
            un = u.spec.name
            if un == "白铁":
                for eq_u in u.equips:
                    if not eq_u.elite and eq_u.spec.name not in NON_ELITE_EQUIPS:
                        eq_u.elite = True
            elif un == "铃兰":
                # 铃兰：<进入休整期时>触发身前 1 格（精锐 2 格）其他干员的 <获得时> 类效果（受投资人倍率乘算！）
                acq_allies = [
                    ally for ally in board_snap
                    if ally is not u and (
                        any(r[0] == "acquire" for r in (ally.spec.e_stack_rules if ally.elite else ally.spec.n_stack_rules))
                        or any(x > 0 for x in self._acquire_eco_amounts(ally.spec.name, elite=ally.elite))
                        or ally.spec.name == "灵知"
                    )
                ]
                acq_allies.sort(key=lambda a: (a.elite, a.spec.tier, a.combat_power), reverse=True)
                for ally in acq_allies[: (2 if u.elite else 1)]:
                    sz_layers = self._apply_stack_rules("acquire", [ally], active_enter_set, mult_override=inv_mult_enter)
                    self._trigger_acquire_economy(ally.spec, mult=inv_mult_enter, elite=ally.elite)
                    if sz_layers > 0:
                        self.money += self._update_layer_milestones(active_enter_map)

        # 先完成新回合商店刷新/解冻补槽，再发放所有可能触发三连晋升商店的赠装/赠卡（酒神/异客/奥达/歌蕾蒂娅/机械师/band_kjerag2/band_lmlee），彻底杜绝晋升商店被覆写！
        if not self.frozen:
            self._roll_shop(allow_equip=True)
        else:
            self.frozen = False
            self.freeze_toggles_this_shop = 0
            open_slots_ref = SHOP_SLOTS_BY_LEVEL.get(self.level, SHOP_SLOTS)
            if len(self.shop) != SHOP_SLOTS or all(c.bought for c in self.shop[:open_slots_ref]):
                self._roll_shop(allow_equip=True)
            else:
                has_eq_slot_ref = open_slots_ref >= 2
                reserved_ref: dict[str, int] = {}
                for c_r in self.shop[:open_slots_ref]:
                    if (not c_r.bought) and c_r.kind == "operator" and c_r.name:
                        reserved_ref[c_r.name] = reserved_ref.get(c_r.name, 0) + 1
                for s_ref in range(SHOP_SLOTS):
                    if s_ref >= open_slots_ref:
                        self.shop[s_ref] = ShopCard(slot=s_ref, kind="operator", name="", tier=1, price=99, bought=True)
                    elif self.shop[s_ref].bought:
                        self.shop[s_ref] = self._sample_shop_card(
                            s_ref,
                            is_equip=(has_eq_slot_ref and s_ref == open_slots_ref - 1),
                            reserved=reserved_ref,
                        )

        # 全力熔铸（奥达）：第 3、6、9、12、14 回合送 1 件当前本数随机装备（置于开店后，防止送通讯机/寻呼模块触发晋升被覆写）
        if self.strategy_id == "band_smith" and self.round_num in (3, 6, 9, 12, 14):
            eq_pool = self.catalog.shop_equip_pool(self.level)
            self._acquire_equipment(self._equipment_rng.choice(eq_pool))

        def _own_row_has_3(op_name: str) -> bool:
            """判定干员自身所在行是否有至少 3 名干员（无上次摆位记录时回退按场上总数 >=3）。"""
            placed_prev = self.last_placement.placed
            if not placed_prev:
                return len(board_snap) >= 3
            my_rows = [p_g.row for p_g in placed_prev if p_g.unit.name == op_name]
            if not my_rows:
                return len(board_snap) >= 3
            return any(sum(1 for p_g in placed_prev if p_g.row == r_m) >= 3 for r_m in my_rows)

        for u in board_snap:
            un = u.spec.name
            if un == "酒神":
                for _ in range(2 if u.elite else 1):
                    t_eq = self._equipment_rng.randint(1, self.level)
                    eq_pool = self.catalog.shop_equip_pool(t_eq)
                    self._acquire_equipment(self._equipment_rng.choice(eq_pool))
            elif un == "异客":
                # 异客官方整备原文：<进入休整期时>获得 1 件（精锐 2 件）【盟约之币】或【萨尔贡浓茶】，小概率改为【拟态物质】！
                cand_eq = [n for n in ("盟约之币", "萨尔贡浓茶") if n in self.catalog.equipments]
                has_mimic = "拟态物质" in self.catalog.equipments
                for _ in range(2 if u.elite else 1):
                    if has_mimic and self._equipment_rng.random() < 0.10:
                        self._acquire_equipment(self.catalog.equipments["拟态物质"])
                    elif cand_eq:
                        self._acquire_equipment(self.catalog.equipments[self._equipment_rng.choice(cand_eq)])
            elif un == "歌蕾蒂娅":
                # 官方原文：<进入休整期时>若自身所在行有 >=3 名干员（精锐无条件），获得 1 个幽灵鲨/安哲拉/深巡/斯卡蒂
                if u.elite or _own_row_has_3("歌蕾蒂娅"):
                    cand_ops = [self.catalog.operators[n] for n in ("幽灵鲨", "安哲拉", "深巡", "斯卡蒂") if n in self.catalog.operators]
                    if cand_ops:
                        picked_g = self._weighted_draw_op(cand_ops, fallback_uniform=True)
                        if picked_g is not None:
                            self._add_operator(picked_g, allow_promo=True)
            elif un == "机械师":
                # 官方原文：<进入休整期时>若自身所在行有 >=3 名干员（精锐无条件），获得 1 名当前人数最多盟约的随机干员
                if u.elite or _own_row_has_3("机械师"):
                    top_cov = self._most_common_covenant()
                    pool = [
                        o for t in range(1, self.level + 1)
                        for o in self.allowed_ops_by_tier[t]
                        if top_cov is None or top_cov in o.all_covenants
                    ] or self.allowed_ops_by_tier[1]
                    if pool:
                        picked_mech = self._weighted_draw_op(pool, fallback_uniform=True)
                        if picked_mech is not None:
                            self._add_operator(picked_mech, allow_promo=True)

        # 2.8.01 耶拉『不融信念(band_kjerag2)』：第 4、7、10、13 回合进入休整期时获得 1 名【谢拉格】干员<耶拉>（置于刷新后防覆写晋升商店）
        if self.strategy_id == "band_kjerag2" and self.round_num in (4, 7, 10, 13):
            yera_spec = self.catalog.operators.get("耶拉")
            if yera_spec is not None:
                self._add_operator(yera_spec)

        # 得闲饮茶（老鲤）：第 3 回合送 2 阶与 4 阶随机干员各 1 名（按有限牌库抽取，允许触发晋升）
        if self.strategy_id == "band_lmlee" and self.round_num == 3:
            for gt in (2, 4):
                pool_t = self.allowed_ops_by_tier.get(gt) or self.catalog.ops_by_tier[gt]
                if pool_t:
                    picked_lm = self._weighted_draw_op(pool_t, fallback_uniform=True)
                    if picked_lm is not None:
                        self._add_operator(picked_lm, allow_promo=True)

        self._auto_select_roster()
        round_reward += self._maybe_trigger_closeout()
        self.current_spawns, self.current_preview = self.catalog.waves.sample_wave(
            self.round_num, self._wave_rng, boss_hp_scale=self.boss_hp_scale
        )
        return round_reward

    def get_obs(self) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        # 1. 全局状态 (16)
        total_layers = sum(self.layers.values())
        est_team_dps = self._estimate_team_dps()
        wave_hp = max(1000.0, self.current_preview.total_hp)
        obs[idx : idx + 16] = [
            self.round_num / float(TOTAL_ROUNDS),
            self.hp / 40.0,
            min(30, self.money) / 30.0,
            self.level / 6.0,
            self.upgrade_cost / 12.0,
            self.refresh_cost / 3.0,
            min(5, self.free_refreshes) / 5.0,
            1.0 if self.frozen else 0.0,
            1.0 if self.in_promo_shop else 0.0,
            self.deploy_cap / 10.0,
            len(self.board) / 10.0,
            len(self.bench) / float(BENCH_CAPACITY),
            1.0 if self.strategy_id == "band_cannot" else 0.0,
            min(LAYER_NORM_CAP, total_layers) / LAYER_NORM_CAP,
            min(2.5, (est_team_dps * 35.0) / wave_hp) / 2.5,
            min(30, self.steps_this_round) / 30.0,
        ]
        idx += 16

        # 2. 禁选核心盟约 (10)
        for i, cov in enumerate(self.catalog.core_covenants):
            obs[idx + i] = 1.0 if cov in self.banned_core else 0.0
        idx += 10

        # 3. 全部 26 盟约人数 (26) + 26 盟约叠层 (26，上限放宽至 999 彻底告别 80 层饱和！含整备区生效的远见/奇迹/投资人)
        board_cov = self._covenant_counts()
        roster_cov = self._covenant_counts(self._all_units())
        active_cov = dict(self._active_covenants(board_cov))
        for i, cov in enumerate(self.catalog.all_covenants):
            th = self.catalog.cov_threshold.get(cov, 3)
            obs[idx + i] = min(2.0, board_cov.get(cov, 0) / float(th)) / 2.0
        idx += 26
        for i, cov in enumerate(self.catalog.all_covenants):
            obs[idx + i] = min(LAYER_NORM_CAP, self.layers.get(cov, 0)) / LAYER_NORM_CAP
        idx += 26

        # 4. 己方阵容摘要 (12)
        all_u = self._all_units()
        tier_hist = [0.0] * 6
        name_counts: dict[str, int] = {}
        elites = melee = ranged = healers = arts_dps = 0
        for u in all_u:
            tier_hist[u.spec.tier - 1] += 1.0
            if u.elite:
                elites += 1
            else:
                name_counts[u.spec.name] = name_counts.get(u.spec.name, 0) + 1
            if u.spec.is_melee:
                melee += 1
            else:
                ranged += 1
            if u.spec.is_healer:
                healers += 1
            if u.spec.is_arts:
                arts_dps += 1
        pairs = sum(1 for c in name_counts.values() if c >= 2)
        obs[idx : idx + 6] = [min(6.0, x) / 6.0 for x in tier_hist]
        obs[idx + 6] = min(6.0, elites) / 6.0
        obs[idx + 7] = min(6.0, melee) / 6.0
        obs[idx + 8] = min(6.0, ranged) / 6.0
        obs[idx + 9] = min(4.0, pairs) / 4.0
        obs[idx + 10] = min(6.0, len(active_cov)) / 6.0
        obs[idx + 11] = min(3.0, healers) / 3.0
        idx += 12

        top_covs = {c for c, _ in sorted(roster_cov.items(), key=lambda kv: kv[1], reverse=True)[:3]}
        inv_mult_now = self._current_investor_mult(roster_cov)

        # 5. V6.1 商店 6 卡完整语义实体 (6 * 48 = 288)
        #    [0..13] 基础运营(含实测折后价、星极2合1灯、[10]动态即时买+卖净现金流)
        #    [14..21] 职业与精确动态经济(近战/医疗/对空/法伤/叠层特质/实际免费刷新数/延迟与倒转经济/实际赠非币装备件数)
        #    [22..31] 10 大核心阵营 Multi-Hot
        #    [32..47] 16 大次要盟约 Multi-Hot（精准/奥术/灵巧/突袭/坚守/投资人/远见等全量直通！）
        for s in range(SHOP_SLOTS):
            base = idx + s * SHOP_FEAT_DIM
            if s >= len(self.shop):
                continue
            card = self.shop[s]
            if card.bought or not card.name:
                continue
            eff_price = self._effective_card_price(card)
            net_cash_norm, free_ref_norm, delayed_eco_norm, equip_gain_norm = self._card_dynamic_economy(
                card, eff_price, inv_mult_now
            )
            obs[base + 0] = 1.0
            obs[base + 1] = 1.0 if card.kind == "operator" else 0.0
            obs[base + 2] = 1.0 if card.kind == "equipment" else 0.0
            obs[base + 3] = card.tier / 6.0
            obs[base + 4] = eff_price / 6.0
            obs[base + 5] = 1.0 if eff_price == 0 else 0.0
            obs[base + 10] = net_cash_norm
            obs[base + 13] = 1.0 if self.money >= eff_price else 0.0
            obs[base + 19] = free_ref_norm
            obs[base + 20] = delayed_eco_norm
            obs[base + 21] = equip_gain_norm
            if card.kind == "operator" and card.op_spec is not None:
                op = card.op_spec
                copies = self._count_non_elite(op.name)
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                obs[base + 6] = min(need_m, copies) / float(need_m)
                obs[base + 7] = 1.0 if copies >= need_m else 0.0
                activates = 0.0
                syn_gain = 0.0
                if op.name not in {u.spec.name for u in all_u}:
                    for cov in op.all_covenants:
                        th = self.catalog.cov_threshold.get(cov, 3)
                        th2 = self._covenant_stage2_threshold(cov)
                        c_now = board_cov.get(cov, 0)
                        if cov == "独行":
                            if c_now == 0:
                                activates = 1.0
                        elif c_now + 1 == th or (th2 is not None and c_now + 1 == th2):
                            activates = 1.0
                        if c_now > 0 and cov != "独行":
                            syn_gain += 0.5
                obs[base + 8] = activates
                obs[base + 9] = min(2.0, syn_gain) / 2.0
                obs[base + 11] = min(40.0, op.normal_power) / 40.0
                obs[base + 12] = 1.0 if any(c in top_covs for c in op.all_covenants) else 0.0
                # 职业与叠层功能标记（经济 3 维已在上方精确填充）
                obs[base + 14] = 1.0 if op.is_melee else 0.0
                obs[base + 15] = 1.0 if op.is_healer else 0.0
                obs[base + 16] = 1.0 if op.anti_air else 0.0
                obs[base + 17] = 1.0 if op.is_arts else 0.0
                obs[base + 18] = 1.0 if (bool(op.n_stack_rules) or op.name == "赫拉格") else 0.0
                # 26 维全盟约 Multi-Hot（前 10 维核心阵营 + 后 16 维次要盟约）
                for cov in op.all_covenants:
                    ci_cov = self.catalog.cov_index.get(cov)
                    if ci_cov is not None and ci_cov < NUM_ALL_COVS:
                        obs[base + 22 + ci_cov] = 1.0
                # 可选训练观测增强：仅在商店 token 将伊桑动态点亮为当前最高人数核心阵营（不改真实羁绊人数；整备 token 保持原售出灯）
                if self.ethan_virtual_cov_obs and op.name == "伊桑":
                    vc_eth = self.ethan_virtual_covenant()
                    if vc_eth is not None:
                        ci_vc = self.catalog.cov_index.get(vc_eth)
                        if ci_vc is not None and ci_vc < NUM_CORE_COVS:
                            obs[base + 22 + ci_vc] = 1.0
                        if vc_eth in top_covs:
                            obs[base + 12] = 1.0
                        obs[base + 9] = max(float(obs[base + 9]), 0.25)
            elif card.kind == "equipment" and card.eq_spec is not None:
                eq = card.eq_spec
                obs[base + 7] = 1.0 if self._can_equip_combine_in_place(eq) else 0.0
                obs[base + 11] = min(1.0, eq.offensive_score(False))
                obs[base + 12] = min(1.0, eq.defensive_score(False))
                obs[base + 18] = 1.0 if eq.is_id_card else 0.0
        idx += SHOP_SLOTS * SHOP_FEAT_DIM

        # 6. V6.1 整备区 10 槽位完整语义实体 (10 * 40 = 400)
        #    [0..5] 基础特征(含即时卖价[3]) + [6..13] 8维职业/叠层/售出延迟金[11]/售出换卡[12]/休整产资源[13] + [14..23] 10核心 + [24..39] 16次要
        for i in range(BENCH_CAPACITY):
            base = idx + i * BENCH_FEAT_DIM
            if i >= len(self.bench):
                continue
            u = self.bench[i]
            op = u.spec
            need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
            obs[base + 0] = 1.0
            obs[base + 1] = op.tier / 6.0
            obs[base + 2] = 1.0 if u.elite else 0.0
            obs[base + 3] = min(8.0, u.sell_value()) / 8.0
            obs[base + 4] = min(need_m, self._count_non_elite(op.name)) / float(need_m)
            obs[base + 5] = 1.0 if any(c in top_covs for c in op.all_covenants) else 0.0
            obs[base + 6] = 1.0 if op.is_melee else 0.0
            obs[base + 7] = 1.0 if op.is_healer else 0.0
            obs[base + 8] = 1.0 if op.anti_air else 0.0
            obs[base + 9] = 1.0 if op.is_arts else 0.0
            obs[base + 10] = 1.0 if (bool(op.n_stack_rules) or op.name == "赫拉格") else 0.0
            obs[base + 11] = ((2.0 if u.elite else 1.0) / 2.0) if op.name == "波登可" else 0.0
            obs[base + 12] = 1.0 if op.name == "伊桑" else ((1.0 if u.elite else 0.5) if op.name == "吉星" else 0.0)
            obs[base + 13] = 1.0 if (op.name in REST_ECO_OPS or op.name == "海沫") else 0.0
            for cov in op.all_covenants:
                ci_cov = self.catalog.cov_index.get(cov)
                if ci_cov is not None and ci_cov < NUM_ALL_COVS:
                    obs[base + 14 + ci_cov] = 1.0
        idx += BENCH_CAPACITY * BENCH_FEAT_DIM

        # 7. V3 高保真空间/4种官方特殊地形/飞行波次预告/装备区/站位覆盖特征 (31)
        pv = self.current_preview
        bag_off = max((e.spec.offensive_score(e.elite) for e in self.equip_bag), default=0.0)
        bag_def = max((e.spec.defensive_score(e.elite) for e in self.equip_bag), default=0.0)
        bag_elites = sum(1 for e in self.equip_bag if e.elite)
        worn_eq_total = sum(len(u.equips) for u in self.board)
        ground_block_cap = sum(u.spec.n_block for u in self.board if u.spec.is_melee and not u.spec.is_healer)
        anti_air_cnt = sum(1 for u in self.board if u.spec.anti_air and not u.spec.is_healer)
        sp_kinds = self.map_data.special_kinds
        obs[idx : idx + 31] = [
            # 地图地形与 4 种特殊地块特征 (10)
            len(self.map_data.high_tiles) / 6.0,
            len(self.map_data.ground_route_tiles) / 20.0,
            len(self.map_data.ground_safe_tiles) / 10.0,
            min(20.0, self.map_data.avg_route_len) / 20.0,
            1.0 if self.map_data.upper_route != self.map_data.lower_route else 0.0,
            len(self.map_data.tiles) / 28.0,
            1.0 if "infection" in sp_kinds else 0.0,
            1.0 if "mire" in sp_kinds else 0.0,
            1.0 if "hide" in sp_kinds else 0.0,
            1.0 if "speedup" in sp_kinds else 0.0,
            # 下波真实地面+飞行敌人预告 (11)
            min(40, pv.enemy_count) / 40.0,
            min(1.0, pv.total_hp / 800000.0),
            min(1.0, pv.avg_def / 1500.0),
            min(1.0, pv.avg_res / 80.0),
            min(1.0, pv.max_atk / 3500.0),
            pv.ranged_ratio,
            1.0 if pv.is_boss else 0.0,
            min(4.0, arts_dps) / 4.0,
            pv.flying_ratio,
            1.0 if pv.has_flying else 0.0,
            min(5.0, anti_air_cnt) / 5.0,
            # 装备区特征 (5)
            len(self.equip_bag) / float(EQUIP_BAG_CAPACITY),
            min(1.0, bag_off),
            min(1.0, bag_def),
            bag_elites / float(EQUIP_BAG_CAPACITY),
            min(15, worn_eq_total) / 15.0,
            # 上回合真实地图站位与战斗反馈 (5)
            self.last_placement.route_coverage_ratio,
            min(12, ground_block_cap) / 12.0,
            min(4, self.last_placement.healer_covered_blockers) / 4.0,
            min(4, self.last_placement.high_ground_used) / 4.0,
            min(1.0, self.last_combat.killed / max(1.0, float(self.last_combat.total_enemies))),
        ]
        idx += 31

        # 8. V5 策略系统块 (70) = 选策略阶段(1) + 当前策略One-Hot(15；band_closeout为全0正交向量) + 3个候选策略实体(3 * 18)
        obs[idx] = 1.0 if self.in_strategy_pick else 0.0
        idx += 1
        if self.strategy_id in STRAT_META:
            cur_s_idx = STRAT_META[self.strategy_id][0]
            if 0 <= cur_s_idx < NUM_STRATEGIES:
                obs[idx + cur_s_idx] = 1.0
        idx += NUM_STRATEGIES

        stride = NUM_STRATEGIES + 3
        for ci in range(NUM_STRAT_CANDIDATES):
            base = idx + ci * stride
            if ci < len(self.strategy_candidates):
                sid = self.strategy_candidates[ci]
                s_idx, _, s_hp, linked_cov, is_eco, is_cbt = STRAT_META[sid]
                if 0 <= s_idx < NUM_STRATEGIES:
                    obs[base + s_idx] = 1.0
                obs[base + NUM_STRATEGIES + 0] = s_hp / 40.0
                obs[base + NUM_STRATEGIES + 1] = 1.0 if (linked_cov is None or linked_cov not in self.banned_core) else 0.0
                obs[base + NUM_STRATEGIES + 2] = 1.0 if is_eco else (0.5 if is_cbt else 0.0)
        idx += NUM_STRAT_CANDIDATES * stride

        # 9. V7 逐格选位棋盘观测块（仅 enable_tile_placement=True 时追加，共 12 + 28*12 = 348 维，总计 1227 维）
        if self.enable_tile_placement:
            # 9a. 当前待部署干员特征 (12)
            if self.in_placement_phase and len(self._placed_this_wave) < len(self._pending_place_units):
                cu = self._pending_place_units[len(self._placed_this_wave)]
                obs[idx : idx + PLACE_UNIT_FEAT_DIM] = [
                    1.0,
                    1.0 if cu.is_melee else 0.0,
                    1.0 if cu.is_healer else 0.0,
                    1.0 if cu.is_arts else 0.0,
                    1.0 if cu.anti_air else 0.0,
                    cu.tier / 6.0,
                    1.0 if cu.elite else 0.0,
                    min(4.0, float(cu.block)) / 4.0,
                    min(1.0, cu.atk / 3000.0),
                    min(1.0, cu.hp / 6000.0),
                    min(1.0, len(cu.range_offsets) / 18.0),
                    len(self._placed_this_wave) / max(1.0, float(len(self._pending_place_units))),
                ]
            idx += PLACE_UNIT_FEAT_DIM

            # 9b. 7x4 棋盘 28 格逐格实体特征 (28 * 12 = 336)
            placed_src = self._placed_this_wave if self.in_placement_phase else self.last_placement.placed
            placed_by_cell = {(p.col, p.row): p for p in placed_src}
            for row in range(BOARD_ROWS):
                for col in range(BOARD_COLS):
                    t_base = idx + (row * BOARD_COLS + col) * TILE_FEAT_DIM
                    tile = self.map_data.tiles.get((col, row))
                    if tile is None:
                        continue
                    sp = tile.special_terrain
                    occ_p = placed_by_cell.get((col, row))
                    obs[t_base + 0] = 1.0
                    obs[t_base + 1] = 1.0 if tile.is_high else 0.0
                    obs[t_base + 2] = 1.0 if tile.is_sealed_ground else 0.0
                    obs[t_base + 3] = 1.0 if tile.on_route else 0.0
                    obs[t_base + 4] = min(3.0, float(tile.route_hits)) / 3.0
                    obs[t_base + 5] = min(12.0, float(tile.dist_to_blue)) / 12.0
                    obs[t_base + 6] = 1.0 if sp == "infection" else 0.0
                    obs[t_base + 7] = 1.0 if sp == "speedup" else 0.0
                    obs[t_base + 8] = 1.0 if sp == "mire" else 0.0
                    obs[t_base + 9] = 1.0 if sp == "hide" else 0.0
                    if occ_p is not None:
                        if occ_p.unit.is_melee and not occ_p.unit.is_healer:
                            obs[t_base + 10] = 1.0
                        else:
                            obs[t_base + 11] = 1.0
            idx += BOARD_TILE_COUNT * TILE_FEAT_DIM

        # 10. V8 全实体完整观测增量块（仅 enable_v8_obs=True 时追加，0..1227 零改动，共 +892 维，总计 2119 维）
        if self.enable_v8_obs:
            # 10a. V3_1_1 全局精确语境 + 11 维附加盟约 banned_add (20)
            has_free_eq_slot = sum(1 for u in self.board if len(u.equips) < 2) / max(1.0, float(len(self.board)))
            board_fill = len(self.board) / max(1.0, float(self.deploy_cap))
            has_chestnut_bench = 1.0 if any(u.spec.name == "褐果" for u in self.bench) else 0.0
            hp_gap = max(0.0, pv.total_hp - est_team_dps * 35.0)
            obs[idx : idx + 9] = [
                min(1.0, math.log1p(max(0.0, pv.total_hp)) / 17.0),
                min(1.0, self.upgrade_cost / 13.0),
                min(1.0, self.boss_hp_scale),
                min(1.0, math.log1p(max(0.0, est_team_dps)) / 12.0),
                min(1.0, math.log1p(hp_gap) / 17.0),
                has_chestnut_bench,
                1.0 if self.round_num >= 14 else 0.0,
                min(1.0, has_free_eq_slot),
                min(1.0, board_fill),
            ]
            for ai, acov in enumerate(ADDON_BAN_ELIGIBLE_COVENANTS[:11]):
                obs[idx + 9 + ai] = 1.0 if acov in self.banned_add else 0.0
            idx += V8_CTX_DIM

            # 10b. 商店 6 卡装备词条与高阶特性扩展 (6 * 12 = 72)
            elite_names_v8 = {u.spec.name for u in all_u if u.elite}
            owned_names_v8 = {u.spec.name for u in all_u}
            for s in range(SHOP_SLOTS):
                sbase = idx + s * V8_SHOP_EXTRA_DIM
                if s >= len(self.shop):
                    continue
                card = self.shop[s]
                if card.bought or not card.name:
                    continue
                if card.kind == "equipment" and card.eq_spec is not None:
                    eq = card.eq_spec
                    obs[sbase : sbase + 12] = [
                        max(-1.0, min(1.0, eq.n_atk)),
                        max(-1.0, min(1.0, eq.n_aspd / 100.0)),
                        max(-1.0, min(1.0, eq.n_hp)),
                        max(-1.0, min(1.0, eq.n_def)),
                        max(-1.0, min(1.0, eq.n_res / 100.0)),
                        max(-1.0, min(1.0, eq.n_block / 3.0)),
                        max(-1.0, min(1.0, eq.n_sp_rate)),
                        max(-1.0, min(1.0, eq.n_shared_init_sp / 20.0)),
                        max(-1.0, min(1.0, eq.n_regen_flat / 200.0)),
                        1.0 if eq.is_coin else 0.0,
                        1.0 if eq.is_id_card else 0.0,
                        1.0 if self._can_equip_combine_in_place(eq) else 0.0,
                    ]
                elif card.kind == "operator" and card.op_spec is not None:
                    op = card.op_spec
                    is_focus_new = 1.0 if (self.focus_faction and self.focus_faction in op.core_covenants and op.name not in owned_names_v8) else 0.0
                    obs[sbase : sbase + 12] = [
                        1.0 if op.name in elite_names_v8 else 0.0,
                        is_focus_new,
                        1.0 if op.name in _V8_ADJ_AURA_OPS else 0.0,
                        1.0 if "阿戈尔" in op.core_covenants else 0.0,
                        1.0 if (op.is_healer and healers == 0) else 0.0,
                        1.0 if op.name == "褐果" else 0.0,
                        min(1.0, op.n_atk / 2500.0),
                        min(1.0, op.n_hp / 5000.0),
                        min(1.0, op.n_block / 4.0),
                        min(1.0, op.n_skill_factor / 3.0),
                        1.0 if op.name in PLACE_ON_RANGED_MELEE_OPS else 0.0,
                        1.0 if op.profession == "重装" else 0.0,
                    ]
            idx += SHOP_SLOTS * V8_SHOP_EXTRA_DIM

            # 10c. 场上已部署干员 10 槽完整独立实体 (10 * 44 = 440)
            for bi in range(V8_BOARD_SLOTS):
                bbase = idx + bi * V8_BOARD_FEAT_DIM
                if bi >= len(self.board):
                    continue
                u = self.board[bi]
                op = u.spec
                need_m = 1 if op.name in TWO_MERGE_ELITE_OPS else 2
                u_atk = op.e_atk if u.elite else op.n_atk
                u_hp = op.e_hp if u.elite else op.n_hp
                u_blk = op.e_block if u.elite else op.n_block
                n_eq = len(u.equips)
                obs[bbase : bbase + 18] = [
                    1.0,
                    op.tier / 6.0,
                    1.0 if u.elite else 0.0,
                    min(1.0, u.combat_power / 60.0),
                    min(1.0, u_atk / 4000.0),
                    min(1.0, u_hp / 8000.0),
                    min(1.0, u_blk / 4.0),
                    min(1.0, n_eq / 2.0),
                    1.0 if n_eq < 2 else 0.0,
                    min(need_m, self._count_non_elite(op.name)) / float(need_m),
                    1.0 if op.is_melee else 0.0,
                    1.0 if op.is_healer else 0.0,
                    1.0 if op.anti_air else 0.0,
                    1.0 if op.is_arts else 0.0,
                    1.0 if op.profession == "重装" else 0.0,
                    1.0 if (bool(op.n_stack_rules) or op.name == "赫拉格") else 0.0,
                    1.0 if op.name in _V8_ADJ_AURA_OPS else 0.0,
                    1.0 if "阿戈尔" in op.core_covenants else 0.0,
                ]
                for cov in u.effective_covenants():
                    ci_cov = self.catalog.cov_index.get(cov)
                    if ci_cov is not None and ci_cov < NUM_ALL_COVS:
                        obs[bbase + 18 + ci_cov] = 1.0
            idx += V8_BOARD_SLOTS * V8_BOARD_FEAT_DIM

            # 10d. 装备背包 5 槽完整独立实体 (5 * 16 = 80)
            for ei in range(V8_BAG_SLOTS):
                ebase = idx + ei * V8_BAG_FEAT_DIM
                if ei >= len(self.equip_bag):
                    continue
                eqi = self.equip_bag[ei]
                es = eqi.spec
                is_el = eqi.elite
                obs[ebase : ebase + 16] = [
                    1.0,
                    es.tier / 6.0,
                    1.0 if is_el else 0.0,
                    max(-1.0, min(1.0, es.offensive_score(is_el))),
                    max(-1.0, min(1.0, es.defensive_score(is_el))),
                    max(-1.0, min(1.0, es.e_atk if is_el else es.n_atk)),
                    max(-1.0, min(1.0, (es.e_aspd if is_el else es.n_aspd) / 100.0)),
                    max(-1.0, min(1.0, es.e_hp if is_el else es.n_hp)),
                    max(-1.0, min(1.0, es.e_def if is_el else es.n_def)),
                    max(-1.0, min(1.0, (es.e_res if is_el else es.n_res) / 100.0)),
                    max(-1.0, min(1.0, (es.e_block if is_el else es.n_block) / 3.0)),
                    max(-1.0, min(1.0, es.e_sp_rate if is_el else es.n_sp_rate)),
                    max(-1.0, min(1.0, (es.e_shared_init_sp if is_el else es.n_shared_init_sp) / 20.0)),
                    1.0 if es.is_coin else 0.0,
                    1.0 if es.is_id_card else 0.0,
                    min(1.0, eqi.sell_value() / 6.0),
                ]
            idx += V8_BAG_SLOTS * V8_BAG_FEAT_DIM

            # 10e. 28 格棋盘已落子精细实体扩展 (28 * 10 = 280)
            eq_cnt_by_name: dict[str, int] = {}
            for u_b in self.board:
                eq_cnt_by_name[u_b.spec.name] = max(eq_cnt_by_name.get(u_b.spec.name, 0), len(u_b.equips))
            for row in range(BOARD_ROWS):
                for col in range(BOARD_COLS):
                    te_base = idx + (row * BOARD_COLS + col) * V8_TILE_EXTRA_DIM
                    occ_p = placed_by_cell.get((col, row))
                    if occ_p is None:
                        continue
                    cu_o = occ_p.unit
                    obs[te_base : te_base + 10] = [
                        cu_o.tier / 6.0,
                        1.0 if cu_o.elite else 0.0,
                        1.0 if cu_o.is_defender else 0.0,
                        1.0 if cu_o.is_healer else 0.0,
                        1.0 if cu_o.is_arts else 0.0,
                        1.0 if cu_o.anti_air else 0.0,
                        min(1.0, eq_cnt_by_name.get(cu_o.name, 0) / 2.0),
                        1.0 if (cu_o.name in _V8_ADJ_AURA_OPS or cu_o.skillful_aura_aspd > 0.0) else 0.0,
                        1.0 if cu_o.is_aegir else 0.0,
                        min(1.0, cu_o.priority_score / 60.0),
                    ]
            idx += BOARD_TILE_COUNT * V8_TILE_EXTRA_DIM
        return obs

    def _build_info(self) -> dict[str, Any]:
        counts = self._covenant_counts()
        active = self._active_covenants(counts)
        active_map = dict(active)
        core_set = set(self.catalog.core_covenants)
        core_layers = sum(v for k, v in self.layers.items() if k in core_set)
        zhuli_layers = int(self.layers.get("助力", 0))
        focus_stage = int(active_map.get(self.focus_faction, 0)) if self.focus_faction else 0
        focus_layers = int(self.layers.get(self.focus_faction, 0)) if self.focus_faction else 0
        best_core_stage = 0
        best_core_faction = ""
        best_core_cnt_tie = -1
        for c_cov in self.catalog.core_covenants:
            if c_cov in self.banned_core:
                continue
            c_stg = int(active_map.get(c_cov, 0))
            c_cnt = int(counts.get(c_cov, 0))
            if (c_stg > best_core_stage) or (c_stg == best_core_stage and c_stg > 0 and c_cnt > best_core_cnt_tie):
                best_core_stage = c_stg
                best_core_faction = c_cov
                best_core_cnt_tie = c_cnt
        return {
            "map_id": self.map_data.map_id,
            "round": self.round_num,
            "hp": self.hp,
            "virtual_hp": int(self.virtual_hp),
            "died_by_r14": bool(self.died_by_r14),
            "real_r14_cleared": bool(self.real_r14_cleared),
            "cleared": bool(
                (self.done and self.round_num >= BOSS_ROUND_START and self.real_r14_cleared)
                if self.r14_primary_clear
                else (
                    self.done
                    and self.round_num >= TOTAL_ROUNDS
                    and (
                        self.r15_boss_cleared
                        if (self.stack_boss_reward or self.last_combat.boss_total > 0)
                        else True
                    )
                    and (True if self.stack_boss_reward else self.hp > 0)
                )
            ),
            "r14_boss_cleared": self.r14_boss_cleared,
            "r15_boss_cleared": self.r15_boss_cleared,
            "r14_boss_dmg_ratio": round(self.r14_boss_dmg_ratio, 4),
            "r15_boss_dmg_ratio": round(self.r15_boss_dmg_ratio, 4),
            "hp_damage_taken": self.total_hp_damage_taken,
            "would_have_died": self.would_have_died,
            "ethan_flips": self.total_ethan_flips,
            "ethan_focus_hits": self.total_ethan_focus_hits,
            "level": self.level,
            "elites": sum(1 for u in self._all_units() if u.elite),
            "equip_worn": sum(len(u.equips) for u in self.board),
            "equip_merged": self.total_equip_merged,
            "total_layers": sum(self.layers.values()),
            "core_layers": core_layers,
            "zhuli_layers": zhuli_layers,
            "focus_faction": self.focus_faction or "",
            "focus_stage": focus_stage,
            "focus_layers": focus_layers,
            "best_core_stage": best_core_stage,
            "best_core_faction": best_core_faction,
            "core_stages": {c: int(active_map[c]) for c in self.catalog.core_covenants if active_map.get(c, 0) > 0},
            "defender_placements": self.ep_defender_placements,
            "defender_sealed": self.ep_defender_sealed,
            "ranged_placements": self.ep_ranged_placements,
            "ranged_high": self.ep_ranged_high,
            "active_covenants": len(active),
            "gold_wasted": self.total_gold_wasted,
            "frozen_exempt_gold": self.total_frozen_exempt_gold,
            "frozen_exempt_rounds": self.total_frozen_exempt_rounds,
            "leaks": self.total_leaks,
            "ranged_deaths": self.total_ranged_deaths,
            "high_ground_used": self.last_placement.high_ground_used,
            "route_coverage": round(self.last_placement.route_coverage_ratio, 3),
            "strategy": self.strategy_id,
            "closeout_cost": self.closeout_cost,
            "closeout_used": self._closeout_used_this_round,
            "ops_acquired_this_round": self._ops_acquired_this_round,
            "in_placement_phase": self.in_placement_phase,
            "round_ended": bool(self._last_step_round_ended),
            "wave_leaked": bool(self._last_step_wave_leaked),
            "boss_hp_scale": float(self.boss_hp_scale),
            "action_mask": self.action_mask(),
        }
