"""
===============================================================================
《明日方舟·卫戍协议》V3 终极高保真地图战术站位与波次战斗仿真器（combat_sim.py）
===============================================================================

100% 驱动自官方真实游戏数据（stronghold_rl_ai/data/）：
  1. 全部 10 张官方地图（garrison_maps.json）：
     - 精确标注高台格（H）、封锁地面格（非路径安全地面格）、普通路径地面格（G/T）、红门（S）、蓝门（D）、障碍（X）；
     - 严格遵循卫戍协议规则：
       * 【地面干员（近战）】不可放置在高台格（H）上，但可放置在普通地面格与封锁地面格上；
       * 【高台干员（远程/医疗/辅助等）】哪里都能放（高台 H、封锁地面格、普通路径地面格均可）；
       * 【高台格 H 与封锁地面格】地面敌人均无法进入（严格沿官方 routes 绕行），免受近战伤害；
  2. 官方 4 种特殊地形格（stage_table tileInfo / garrison_maps.json -> terrain）：
     - infection（活性源石 / 红地板 m04）：干员与踩过的地面敌人 攻击×1.2、攻速×1.2、每秒 -70 真实伤害；
     - speedup  （优化模块 / 蓝箭头 m12）：干员攻速×1.25；经过的地面敌人移速×1.5；
     - mire     （沼泽地段 m06）：干员与踩过的地面敌人每秒叠 1 层（重量>=3 叠 2 层），每层 -5% 攻速（敌人亦 -5% 移速），最多 10 层；
     - hide     （隐匿模块 m09）：干员获得隐匿（免疫敌方远程选中）；地面敌人获得隐匿（未阻挡前无法被选中）；
  3. 联机终极模拟数值（mode_multi_abyss）+ 全部 225 种真实敌人（含全部 18 种飞行敌人！）：
     - 严格采用联机终极模拟回合增益（R1~R15 血量最高 15.96x / 攻击 2.14x / 攻速+30 / 移速 1.3x）与官方真实移速换算（TilesPerSecond = speed * 0.5）；
     - 飞行敌人沿红门→蓝门空中直飞路径，无视地形与阻挡，且仅可被【对空干员】（远程非投掷手 / 领主 / 哨戒铁卫 / 巡空者）攻击！
  4. 全部 54 种官方攻击范围矩阵（operator_profiles.json -> ranges）+ 4 方向旋转 + 真实多目标职业分支攻击/治疗。
"""

from __future__ import annotations

import functools
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

BOARD_COLS = 7  # col 0..6
BOARD_ROWS = 4  # row 0..3
FACINGS = ("right", "left", "down", "up")

# 官方特殊地形参数（100% 对齐明日方舟攻速加算公式与 level blackboards）
INFECTION_ATK = 1.2
INFECTION_ASPD_ADD = 20.0   # 活性源石（红地板）：攻击速度 +20（加算）
INFECTION_DPS = 70.0
SPEEDUP_ASPD_ADD = 25.0     # 优化模块（蓝箭头）：攻击速度 +25（加算）
SPEEDUP_MOVE = 1.5
MIRE_STACK = 0.05           # 沼泽移速减速：每层 -5% 移速（最多 10 层）
MIRE_ASPD_SUB = 5.0         # 沼泽攻速减益：每层 -5 攻速（加算，最多 10 层 -50）
MIRE_MAX_STACKS = 10
MIRE_HEAVY_WEIGHT = 3
ASPD_MIN = 20.0             # 明日方舟官方攻速下限 20
ASPD_MAX = 600.0            # 明日方舟官方攻速上限 600

# 明日方舟官方【寒冷 / 冻结】与 6 谢拉格【不眠雪山（耶拉策略）/ 25s 寒风】物理常量（2.8.01 / V3_1_1）
CHILL_ASPD_SUB = 30.0       # 寒冷：敌人攻击速度 -30
CHILL_MOVE_MULT = 0.75      # 寒冷：敌人移动速度降速乘区
FREEZE_RES_SUB = 15.0       # 冻结：无法移动/无法攻击，且目标法术抗性 -15
GIANT_FORM_CYCLE_SEC = 8.0  # 不眠雪山双形态周期转换间隔
GIANT_SHATTER_ARTS_MULT = 3.50  # 2.8.01 官方解包 FrozenBreak.atk_scale = 3.5

# 明日方舟官方【萨尔贡 / 流沙地面 / 沙洲梦魇】物理常量
SARGON_ASPD_PER_CAST = 12.0     # 3萨尔贡：萨尔贡干员开启技能时全体萨尔贡攻速 +12
SARGON_ASPD_CAP = 300.0         # 3萨尔贡：攻速加成上限 +300
BAND_SARGON_ATK_PER_CAST = 0.12 # 沙洲梦魇(6萨替换)：萨尔贡干员每次开启技能全体萨尔贡攻击力 +12%
BAND_SARGON_ATK_CAP = 3.00      # 沙洲梦魇(6萨替换)：攻击力加成上限 +300%
QUICKSAND_PULSE_IV = 5.0        # 6萨尔贡流沙地面：每 5.0 秒爆发一次法术伤害并束缚
QUICKSAND_BIND_DUR = 1.0        # 6萨尔贡流沙地面：5 秒脉冲施加 1.0 秒束缚
QUICKSAND_SLOW_CAP = 0.90       # 流沙双倍迟钝安全上限 90%

# 明日方舟官方【卡西米尔 / 整备区最右侧召唤 / 55% 真伤】物理常量（2.8.01 / V3_1_1）
KAZIMIERZ_DEPLOY_ATK_STEP = 0.20  # 3卡西米尔：每次有干员部署时卡西米尔干员攻击力 +20%（至多 +(50+1*层数)%）
KAZIMIERZ_6_TRUE_WINDOW = 30.0    # 6卡西米尔：开启技能或部署后 30 秒内
KAZIMIERZ_6_TRUE_RATIO = 0.55     # 6卡西米尔（2.8.01 调整）：攻击附带攻击力 55% 的真实伤害

# 明日方舟官方【莱塔尼亚 / 一个小节 / 一个乐部】物理常量（2.8.01 官方 enemy_database 解包）
LEITHANIEN_SUMMON_CAP_3 = 10      # 3莱塔尼亚：场上最多存在 10 个莱塔尼亚召唤物
LEITHANIEN_SUMMON_CAP_6 = 20      # 6莱塔尼亚：召唤物上限提升至 20 个
XIAOJIE_HP = 2350.0               # 『一个小节』：HP 2350 / ATK 450 / DEF 0 / RES 0 / 1阻挡近战法伤 / 每秒流失15%最大生命
XIAOJIE_ATK = 450.0
XIAOJIE_INTERVAL = 3.0
XIAOJIE_DRAIN_PCT = 0.15
XIAOJIE_MOVE_SPD = 0.70
YUEBU_HP = 8500.0                 # 『一个乐部』：HP 8500 / ATK 950 / DEF 450 / RES 30 / 2阻挡远程法伤 / 每秒流失15%最大生命 / 莱塔尼亚攻速+20
YUEBU_ATK = 950.0
YUEBU_DEF = 450.0
YUEBU_RES = 30.0
YUEBU_INTERVAL = 3.0
YUEBU_DRAIN_PCT = 0.15
YUEBU_MOVE_SPD = 0.50
YUEBU_ASPD_BONUS = 20.0
DECEL_SLOW_MULT = 0.20            # 凝滞师普攻停顿 0.8s（-80% 移速）

# 2.8.01 (V3_1_1) 官方首领血量相对倍率（源自 activity_table.json bossInfoDict V3_1_1 / V3_1 单板 mode_single_20 相对调整比例）
BOSS_V3_1_1_HP_SCALE: dict[str, float] = {
    "enemy_9013_acstmk": 1.10,    # boss_1  R14 假想敌：胄 (+10%)
    "enemy_9017_achunt": 0.90,    # boss_2  R14 假想敌：铳 (-10%)
    "enemy_9021_acduml": 1.05,    # boss_3  R14 假想敌：管 (+5%)
    "enemy_1521_dslily": 1.00,    # boss_4  R14 盐风主教昆图斯
    "enemy_9032_aclionk": 1.05,   # boss_6  R14 阿利斯泰尔 (+5%)
    "enemy_9033_acdeer": 1.10,    # boss_7  R14 “萨米的意志” (+10%)
    "enemy_9029_acfnc": 0.80,     # boss_11 R14 假想敌：械 (-20%)
    "enemy_9035_acspider": 1.00,  # boss_12 R14 假想敌：茧
    "enemy_9037_aceel": 1.10,     # boss_13 R14 假想敌：鳍 (+10%)
    "enemy_2124_dyjsfg": 0.85,    # boss_17 R14 矩兽 (-15%)
    "enemy_9013_acstmk_2": 1.05,  # boss_8  R15 假想敌：胄 (+5%)
    "enemy_9017_achunt_2": 0.90,  # boss_9  R15 假想敌：铳 (-10%)
    "enemy_9021_acduml_2": 1.30,  # boss_10 R15 假想敌：管 (+30%)
    "enemy_9029_acfnc_2": 1.05,   # boss_14 R15 假想敌：械 (+5%)
    "enemy_9035_acspider_2": 0.90,# boss_15 R15 假想敌：茧 (-10%)
    "enemy_9037_aceel_2": 0.885,  # boss_16 R15 假想敌：鳍 (-11.5%)
}
# 2.8.01 (V3_1_1) 官方解包：终极模拟（mode_multi_abyss / 模拟强度 +20）全 16 名首领血量相对 mode_single_20 统一上调 1.50x
ABYSS_V3_1_1_BOSS_HP_MULT: float = 1.50
# 2.8.01 (2026-12-02) 官方模式参数调整：敌人不再获得攻击速度和移动速度加成
V3_1_1_DISABLE_ENEMY_SPEED_BUFFS: bool = True
# 2.8.01 (V3_1_1) 官方解包 bondeffect_siracusa_2（裁度 6 叙拉古异常真伤强化）
SIRACUSA_6_BAND_PROB: float = 0.65
SIRACUSA_6_BAND_DUR_BASE: float = 1.5
SIRACUSA_6_BAND_DUR_PER_STACK: float = 0.003
SIRACUSA_6_BAND_TRUE_BASE: float = 1400.0
SIRACUSA_6_BAND_TRUE_PER_STACK: float = 12.0
SIRACUSA_6_BAND_CD: float = 0.2             # 官方 act3autochess_bond_eff_siracusa_power create_cd = 0.2s
SIRACUSA_6_BAND_RADIUS: float = 1.1         # 官方 act3autochess_bond_eff_siracusa_power[enemy] AOEDamage._radius = 1.1
IBERIA_6_BOUNCE_RADIUS: float = 1.7         # 官方 bondeffect_iberia range_radius = 1.7（严格排除目标自身随机弹射 1 名敌人）
# 2.8.01 (V3_1_1) 官方 specialEnemyInfoDict randomWeight=0 移除的怪组
V3_1_1_REMOVED_PACK_KEYS: frozenset[str] = frozenset({
    "enemy_1104_lfkght_3",  # “左手”泰特斯·白杨
    "enemy_1431_lrmzrd_2",
})


# 2.8.01 (V3_1_1) 官方特质「可以放置于远程位」的近战干员（钩索师/推击手分支，站高台时仍不阻挡）
PLACE_ON_RANGED_MELEE_OPS: frozenset[str] = frozenset({"歌蕾蒂娅", "温蒂", "崖心", "见行者"})
# 难度模式 -> bosses.json bloodPoint 键映射
_MODE_TO_BLOOD_KEY: dict[str, str] = {
    "mode_multi_funny": "FUNNY",
    "mode_multi_normal": "NORMAL",
    "mode_multi_hard": "HARD",
    "mode_multi_abyss": "ABYSS",
}
# 6 炎 5 种独立元素槽爆发伤害（0:灼燃 1:神经 2:侵蚀 3:凋亡[持续15s×800/s] 4:爆裂）
_YAN_ELEM_SLOT_COUNT: int = 5
_YAN_ELEM_INSTANT_DMG: tuple[float, ...] = (7000.0, 6000.0, 5000.0, 0.0, 7000.0)


@dataclass(frozen=True)
class TileInfo:
    col: int
    row: int
    terrain: str            # "H" | "G" | "T"
    is_high: bool           # True = 高台（仅高台干员可放，敌人不可进入，免疫近战攻击）
    is_sealed_ground: bool  # True = 封锁地面格（地面/高台干员均可放，敌人同样不可进入，免疫近战攻击）
    on_route: bool          # True = 常规地面路径格（地面/高台干员均可放，地面敌人经过并可被阻挡）
    route_hits: int         # 有几条地面路径经过此格（汇合点权重高）
    dist_to_blue: float     # 距离蓝门的行走步数（越小越靠近蓝门）
    special_terrain: str = ""  # "" | "infection" | "mire" | "hide" | "speedup"


@dataclass(frozen=True)
class MapData:
    map_id: str
    name: str
    tiles: dict[tuple[int, int], TileInfo]
    high_tiles: tuple[TileInfo, ...]
    ground_route_tiles: tuple[TileInfo, ...]
    ground_safe_tiles: tuple[TileInfo, ...]
    upper_route: tuple[tuple[float, float], ...]
    lower_route: tuple[tuple[float, float], ...]
    upper_fly_route: tuple[tuple[float, float], ...]
    lower_fly_route: tuple[tuple[float, float], ...]
    route_cell_set: frozenset[tuple[int, int]]
    fly_cell_set: frozenset[tuple[int, int]]
    special_terrain_map: dict[tuple[int, int], str]
    special_kinds: frozenset[str]
    avg_route_len: float


@dataclass(frozen=True)
class EnemyTemplate:
    key: str
    name: str
    hp: float
    atk: float
    defense: float
    res: float
    speed: float          # 实际每秒格数（官方 moveSpeed * 0.5 * mode_speed_mult）
    interval: float       # 攻击间隔（秒）
    attack_range: float   # 0 = 近战，>0 = 远程半径（格）
    arts: bool
    life_points: int
    is_boss: bool
    flying: bool = False
    weight: int = 1
    invisible: bool = False


@dataclass(frozen=True)
class EnemySpawn:
    spawn_time: float
    gate: str  # "upper" | "lower"
    enemy: EnemyTemplate


@dataclass(frozen=True)
class WavePreview:
    enemy_count: int
    total_hp: float
    avg_def: float
    avg_res: float
    max_atk: float
    ranged_ratio: float
    is_boss: bool
    flying_ratio: float = 0.0
    has_flying: bool = False


@dataclass(frozen=True)
class CombatUnitSpec:
    name: str
    tier: int
    elite: bool
    is_melee: bool
    is_healer: bool
    is_arts: bool
    atk: float
    hp: float
    defense: float
    res: float
    interval: float
    aspd: float
    block: int
    skill_factor: float
    regen_flat: float
    no_heal: bool
    range_id: str
    range_offsets: tuple[tuple[int, int], ...]
    priority_score: float
    anti_air: bool = False
    max_targets: int = 1
    def_ignore_ratio: float = 0.0    # 精准 3 人等无视防御比例
    res_ignore_ratio: float = 0.0    # 精准 3 人/奥术等无视法抗比例
    extra_arts_ratio: float = 0.0    # 奥术/伊比利亚/卡西米尔等额外附伤比例
    dmg_taken_mult: float = 1.0      # 协防/聚合庇护/坚守减伤倍率
    redeploy_sec: float = 18.0       # 助力 -30% / 不屈复活缩短再部署时间
    reveals_invis: bool = False      # 奥术 3 人 / 银灰破隐匿
    weakness_damage: bool = False    # 陈『以己之长』：自动取物理与法术伤害较高者
    is_defender: bool = False        # 重装职业标记：强制抢占地面路径阻挡位，严禁落入封锁死格丧失阻挡能力
    # ── 官方【谢拉格 / 寒冷 / 冻结】全链路逐单位战斗参数 ──
    is_kjerag: bool = False                  # 是否激活享受【谢拉格】盟约（未寒冻 125%，对寒冷/冻结敌人 135%+1%*层数）
    chill_on_hit_prob: float = 0.0           # 普攻命中附加寒冷概率（灵知=1.0，耶拉=0.15/0.20，叠加谢拉格不融冰 0.12/0.20）
    chill_on_hit_dur: float = 0.0            # 普攻命中寒冷持续时间（秒）
    first_hit_chill_dur: float = 0.0         # 角峰：对每名敌人首次造成伤害使其陷入 2s/4s 寒冷
    periodic_skill_iv: float = 0.0           # 周期爆发/控场技能冷却间隔（秒）
    periodic_skill_init_cd: float = 0.0      # 周期技能初始冷却（秒）
    periodic_skill_sp_rate: float = 1.0      # 技力自然回复速度倍率（锏每 6/3 层 +0.01/s）
    periodic_skill_mult: float = 0.0         # 周期技能伤害倍率
    periodic_skill_targets: int = 1          # 周期技能目标上限
    periodic_skill_arts: bool = False        # 周期技能是否为法术伤害
    periodic_skill_chill_dur: float = 0.0    # 周期技能附加寒冷秒数
    periodic_skill_chill_layers: int = 0     # 周期技能寒冷层数（1=寒冷，2=直接冻结，如灵知蓄力零度爆发）
    periodic_skill_strip_invis: bool = False # 凛御银灰：技能命中使目标隐匿失效
    frozen_atk_mult: float = 1.0             # 对已冻结敌人攻击力倍率（极光人工降雪 250%/300%，驱逐者警棍 130%）
    aurora_mode: bool = False                # 极光专属：对已冻结目标改为高倍率重击，不再重复上寒冷
    non_moving_atk_mult: float = 1.0         # 雪猎：对非移动（被阻挡/冻结）敌人增伤倍率
    aura_def_mult: float = 1.0               # 初雪：攻击范围内敌人防御力削弱乘数
    aura_res_sub: float = 0.0                # 初雪：攻击范围内敌人法术抗性削减
    aura_fragile_base: float = 0.0           # 攻击范围内基础脆弱加成
    aura_fragile_chilled: float = 0.0        # 灵知：寒冷敌人脆弱加成
    aura_fragile_frozen: float = 0.0         # 灵知：冻结敌人脆弱加成
    cheat_death_freeze_dur: float = 0.0      # 圣聆初雪：致命伤仅一次回满血并自冻 4s + 范围内全场敌人冻结 8s
    reflect_chill_dur: float = 0.0           # 圣聆初雪：受击使攻击来源寒冷 1.5s/2s
    snowfield_iv: float = 0.0                # 圣聆初雪：地面积雪周期法伤与减速
    witness_freeze: bool = False             # 初雪/圣聆初雪：记录范围内进入冻结的敌人数用于叠层
    witness_freeze_sp: float = 0.0           # 圣聆初雪：范围内敌人进入冻结时自身回复 1/2 点技力
    # ── 官方【萨尔贡 / 流沙地面 / 技能开启与眩晕联动】全链路逐单位战斗参数 ──
    is_sargon: bool = False                  # 是否激活享受【萨尔贡】盟约（含调和继承及变形同构体+萨尔贡浓茶转职）
    periodic_skill_dur: float = 0.0          # 技能持续时间（秒）：持续期间使攻击范围内流沙迟钝翻倍并每秒造成(800+4*层数)法伤
    skill_charges_during_dur: bool = False   # 充能/瞬发技能在表现窗口内是否继续回复技力
    sp_on_attack: bool = False               # 攻击回复技能（真言『共鸣溃缩』spCost=3，每次普攻+1技力）
    skill_active_aspd_sub: float = 0.0       # 可靠怀表：技能期间攻速 -25
    skill_attack_stun_prob: float = 0.0      # 技能持续期间普攻附加眩晕/沉睡概率（佩佩=1.0，缇缇=0.30/0.40）
    skill_attack_stun_dur: float = 0.0       # 技能持续期间普攻附加眩晕/沉睡秒数（佩佩=1.0/1.5s，缇缇=2.0/2.4s）
    front_ally_sp_on_skill: float = 0.0      # 莎草：开启技能时使身前一格干员回复 2/精锐4 点技力
    heal_self_on_skill_ratio: float = 0.0    # 卡涅利安：开启技能时恢复生命比例
    reflect_phys_def_ratio: float = 0.0      # 泡泡：技能期间受击反弹 40%/50% 防御力物理伤害
    witness_stun_8adj: bool = False          # 佩佩：周围八格每有敌人/干员进入沉睡或眩晕时记录叠层计数
    skill_range_offsets: tuple[tuple[int, int], ...] = ()  # 技能释放/持续期间攻击范围偏移（鸿雪 3-1 / 娜仁图亚 y-7）
    sargon_stack_on_cast: int = 0            # 艾丝黛尔(+1/+2)/泡泡(+2/+4)/鸿雪(+4/+8) 每次开技能实时叠加萨尔贡层数
    sargon_stack_cap: int = 0                # 单场战斗开技能叠层上限（2/4, 4/8, 16/32）
    zhenyan_atk_per_5: float = 0.0           # 真言：战斗内动态新增萨尔贡层数每满 5 层实时追加 +1%/+2% 攻击力
    duelist_sp_mode: bool = False            # 森蚺（决战者）：仅阻挡敌人时自然回复技力（额外技力回复如浓茶正常生效）
    skill_extra_block: int = 0               # 森蚺钢铁意志：技能期间阻挡数 +2
    skill_self_regen_pct: float = 0.0        # 森蚺钢铁意志：技能期间每秒恢复 3% 最大生命
    skill_end_self_stun: float = 0.0         # 森蚺钢铁意志：技能结束时自身眩晕 5 秒（可触发周围八格佩佩叠层！）
    skill_lifesteal: float = 0.0             # 百炼嘉维尔精准痛击：技能期间攻击按伤害比例治疗自身
    incantation_medic: bool = False          # 缇缇（咒愈师）：攻击敌人造成法伤并治疗范围内受伤友军 50% 伤害量
    sargon_vigor_aspd: float = 0.0           # 缇缇天赋：场上萨尔贡干员生命高于 50% 时获得 +20 攻速
    unit_covs: tuple[str, ...] = ()          # 干员当前生效全部盟约快照（供佩佩自身及身后一格干员/卡西米尔替补精准叠层）
    # ── 官方【卡西米尔 / 莱塔尼亚 / 通用干员真实特质与装备】全链路逐单位战斗参数 ──
    extra_true_ratio: float = 0.0            # 天马之耀 (+30% 攻击力真实伤害) 等常驻真实附伤比例
    is_kazimierz: bool = False               # 是否激活享受【卡西米尔】盟约（动态部署+20%攻 & 6卡55%真伤 & 地面击倒召唤整备最右侧）
    kaz_base_atk: float = 0.0                # 卡西米尔基础攻击力×dmg_mult（用于每次部署+20%加法区精准换算）
    liberator_mode: bool = False             # 解放者特性（玛恩纳等）：关技能时 0 阻挡且完全不普攻，开技能才阻挡并攻击
    deploy_atk_mult: float = 1.0             # 落地限时爆发倍率（耀骑士临光 S2 等：部署后 deploy_atk_dur 秒内生效）
    deploy_atk_dur: float = 0.0              # 落地限时爆发持续时间（秒）
    is_leithanien: bool = False              # 是否激活享受【莱塔尼亚】盟约（吃『一个乐部』在场+20攻速动态叠加）
    kaz_flag_dmg_mult: float = 1.0           # 『卡西米尔竞技旗』：部署后15秒内增伤至135%/160%，随后15秒线性衰减至100%
    leithanien_drum_sp: float = 0.0          # 『莱塔尼亚小鼓』：攻击范围内每次有单位（敌/友/召唤物）被击倒回复 2/4 技力
    witness_kill_in_range: bool = False      # 地灵/黑键/纯烬艾雅法拉：记录攻击范围内击倒敌人数用于真实战斗叠层
    kill_reduce_redeploy_sec: float = 0.0    # 远牙：攻击范围内每击倒1名敌人使范围内及整备区干员再部署时间 -3s / -6s
    summon_kaz_on_death: str = ""            # 击倒召唤整备最右侧："" | "kaz"(历阵锐枪芬) | "kaz_raid"(耀骑士临光)
    death_bench_cd_reduce_ratio: float = 0.0 # 历阵锐枪芬：被击倒时整备区干员当前再部署时间 -30% / -60%
    is_raid_unit: bool = False               # 属于已激活【突袭】盟约，允许战斗内自动突袭再部署（触发卡西米尔+20%攻与部署叠层）
    deploy_def_bonus: float = 0.0            # 砾影袭：部署后防御力加成比例（7/8s内衰减）
    deploy_def_dur: float = 0.0              # 部署防御衰减持续秒数
    deploy_extra_block: int = 0              # 历阵锐枪芬执守阵线：部署后限时阻挡+1
    deploy_extra_block_dur: float = 0.0      # 部署限时阻挡持续秒数
    deploy_shields: int = 0                  # 耀骑士临光逐夜烁光：部署获得3层抵挡伤害护盾
    mlynar_true_aura_ratio: float = 0.0      # 玛恩纳未照耀的荣光：技能期范围内敌人受卡西米尔攻击额外附带玛恩纳10%/11%攻击力真伤
    skill_atk_mult: float = 1.0              # 持续技能期间攻击力倍率（玛恩纳/艾雅法拉/薇薇安娜/野鬃/瑕光/焰尾/车尔尼）
    skill_targets_override: int = 0          # 持续技能期间攻击/治疗目标数覆盖（玛恩纳5/火山4-5/折光2/纯烬全范围）
    skill_aspd_add: float = 0.0              # 持续技能期间攻速加成（远牙+75/+90、折光+55/+75、火山高射速）
    skill_dmg_taken_mult: float = 1.0        # 持续技能期间承伤倍率（焰尾闪避/薇薇安娜/车尔尼减伤）
    skill_global_blocked: bool = False       # 远牙同盟支援：技能期可攻击全图任意被阻挡敌人
    skill_anti_air: bool = False             # 玛恩纳未照耀的荣光：技能持续期间可攻击飞行/空中敌人！
    skill_extra_arts_ratio: float = 0.0      # 瑕光先贤化身：技能期每次攻击附带 60%/70% 法术伤害
    skill_hit_heal_ratio: float = 0.0        # 瑕光先贤化身：技能期每次攻击治疗周围1名其他友军 70%/80% 攻击力
    skill_end_aoe_mult: float = 0.0          # 车尔尼曲惊四座：技能结束对周围所有敌人造成 170%/190% 攻击力法术伤害
    sp_on_hit: bool = False                  # 受击回复技力（瑕光先贤化身）
    decel_slow_dur: float = 0.0              # 凝滞师普攻停顿秒数（地灵 0.8s）
    skill_barrier_dmg_mult: float = 1.0      # 纯烬艾雅法拉云霭荫佑：全范围治疗并施加 12/14s 屏障减伤
    unyielding_revive_prob: float = 0.0      # 【不屈】盟约：地面干员被击倒时 (18+0.4*层数)% 概率立刻重新部署
    # ── 官方【阿戈尔 / 吞噬 / 6核复活 / 全10人真实特质】全链路逐单位战斗参数 ──
    is_aegir: bool = False                   # 是否激活享受【阿戈尔】盟约（含调和及变形同构体+阿戈尔重刃转职）
    aegir_base_atk: float = 0.0              # 干员自身基础攻击力（被阿戈尔吞噬时完整继承给吞噬者）
    aegir_base_block: int = 0                # 干员自身基础阻挡数（被阿戈尔吞噬时完整继承给吞噬者）
    aegir_deploy_aspd_div: int = 0           # 深巡：部署时每 20/10 层阿戈尔使自身及周围四格攻速+1（30s）
    aegir_deploy_atk_div: int = 0            # 乌尔比安：部署时每 20/10 层阿戈尔使自身及周围四格攻击力+1%（30s）
    aegir_death_sp_8adj: float = 0.0         # 归溟幽灵鲨：被击倒/复活时使周围八格阿戈尔干员回复 5/10 技力
    aegir_slow_aura_div: int = 0             # 水月：每 20/10 层阿戈尔使自身及周围四格干员命中目标移速-1%（3s）
    witness_aegir_deploy_in_range: bool = False  # 浊心斯卡蒂：攻击范围内每有我方干员部署叠 +2/+4 阿戈尔层
    skill_unkillable: bool = False           # 幽灵鲨肉斩骨断：技能持续期间生命值不会降至 1 以下
    # ── 官方【炎 / 叙拉古 / 伊比利亚 / 维多利亚】全链路逐单位战斗参数 ──
    is_yan: bool = False                     # 是否激活享受【炎】盟约（6炎 6%攻击力随机元素损伤爆发）
    is_siracusa: bool = False                # 是否激活享受【叙拉古】盟约（6叙拉古 30%附加异常 + >=2异常真伤AOE）
    is_iberia: bool = False                  # 是否激活享受【伊比利亚】盟约（3/6伊比利亚 10层法伤DOT + 80%减速 + 20% 300%法伤弹射）
    yan_dagger_per_cast: float = 0.0         # 『炎国短刀』：每次开技能 +5%/+8% 攻击力（上限10层）
    siracusa_suit_adj_aspd: float = 0.0      # 『叙拉古正装』：部署方向左右两侧我方干员攻速 +10/+15
    victoria_sturdy_dur: float = 0.0         # 『坚固维式重锤』：首次致命伤锁血不低于1，持续8秒
    victoria_tremor_prob: float = 0.0        # 『战栗维式重锤』：地面攻击10%使目标战栗2秒（无法普攻）
    victoria_elec_prob: float = 0.0          # 『电流维式重锤』：5%使目标麻痹并对其无视30%防/抗
    victoria_burn_ratio: float = 0.0         # 『灼燃维式重锤』：造成法术伤害附带10%伤害灼燃元素损伤
    skill_true_dmg: bool = False             # 维娜·维多利亚：技能期间普攻变为真实伤害
    elem_buildup_ratio: float = 0.0          # 烛煌/酒神/Miss.Christine/余等自带元素损伤积累系数
    witness_elem_burst_mode: str = ""        # "" | "adj8"(余周围8格) | "range"(烛煌攻击范围)
    irene_kill_sp_12: float = 0.0            # 艾丽妮：周围12格每击倒1名敌人回复 3/6 点技力
    place_on_ranged: bool = False            # 官方「可以放置于远程位」近战豁免（歌蕾蒂娅/温蒂/崖心/见行者）
    is_ursus: bool = False                   # 是否激活享受【乌萨斯】盟约
    ursus_block_arts_ratio: float = 0.0      # 6乌萨斯：仅对正在阻挡的敌人每秒造成 (50+0.25*层数)% 攻击力法伤
    skillful_aura_aspd: float = 0.0          # 【灵巧】光环攻速 +(10+1*层数)（满额）
    skillful_aura_wide: bool = False         # 【灵巧】<40层周围4格，>=40层周围8格（均含自身）
    # ── 独立最终伤害乘区 / 条件增伤 / 麻痹穿防抗 / 迅捷回技力（严格扣防抗后结算，绝不乘进面板攻或治疗！）──
    dmg_deal_mult: float = 1.0               # 3维多利亚 (125+0.8L)% / 协防干员 120%/140% / 异客 108%/110% 最终伤害乘区
    control_dmg_mult: float = 1.0            # 驱逐者警棍/防暴装备：对晕眩/冻结/束缚/麻痹/异常目标最终伤害 ×1.30
    paralyze_ignore_ratio: float = 0.0       # 电流/终极维式重锤：仅对麻痹目标无视 30% 防御与法抗
    distant_dmg_mult: float = 1.0            # 精准狙击镜：对曼哈顿距离 >=3 目标最终伤害 ×1.30/1.50
    elem_burst_dmg_mult: float = 1.0         # 瓶装烈性反应：对元素爆发期间目标最终伤害 ×1.30/1.50
    swift_sp_prob: float = 0.0               # 【迅捷】技能结束回技力概率 (20+0.35*L)%
    swift_sp_refund: float = 0.0             # 【迅捷】技能结束回复技力点数（迅捷12，>=40层全员+15）
    equip_lifesteal: float = 0.0             # 汲取者之喙/之镰：造成伤害回复生命比例 (5%)
    equip_crit_prob: float = 0.0             # 动能单手弩/轰击弩：30% 概率本次攻击力提升至 130%
    # ── 官方洛洛『自发制造』6【维多利亚】动态 8 邻格装备共享（act3autochess_bond_eff_victoria_power[share_equip]）──
    victoria_share_dur: float = 0.0          # 开启技能后共享自身穿戴装备给周围 8 格友军持续秒数 min(200, 30+0.1*L)
    victoria_share_atk_pct: float = 0.0      # 可共享的穿戴装备 %ATK 之和
    victoria_share_aspd: float = 0.0         # 可共享的穿戴装备 +ASPD 之和
    victoria_share_extra_arts: float = 0.0   # 可共享的穿戴装备额外法伤比例（如伊比利亚骨刺刀）
    victoria_share_extra_true: float = 0.0   # 可共享的穿戴装备额外真伤比例（如天马之耀）
    victoria_share_crit_prob: float = 0.0    # 可共享的穿戴装备暴击概率（如动能单手弩/轰击弩）
    victoria_share_lifesteal: float = 0.0    # 可共享的穿戴装备吸血比例（如汲取者之喙/之镰）


@dataclass(frozen=True)
class PlacedUnit:
    unit: CombatUnitSpec
    col: int
    row: int
    facing: str
    is_high: bool
    attack_cells: frozenset[tuple[int, int]]
    is_sealed_ground: bool = False
    special_terrain: str = ""
    skill_attack_cells: frozenset[tuple[int, int]] = frozenset()


@dataclass(frozen=True)
class PlacementSummary:
    placed: tuple[PlacedUnit, ...]
    route_coverage_ratio: float
    total_ground_block: int
    healer_covered_blockers: int
    high_ground_used: int
    sealed_ground_used: int = 0
    air_coverage_ratio: float = 0.0


@dataclass(frozen=True)
class CombatResult:
    leaks: int
    hp_damage: int
    killed: int
    total_enemies: int
    operator_deaths: int
    duration_sec: float
    flying_leaks: int = 0
    ranged_deaths: int = 0
    total_freezes: int = 0
    snow_giant_spawned: bool = False
    snow_giant_shatters: int = 0
    unit_freeze_witness: tuple[int, ...] = ()
    unit_skill_casts: tuple[int, ...] = ()
    unit_stun_witness: tuple[int, ...] = ()
    unit_redeploys: tuple[int, ...] = ()
    sargon_peak_aspd: float = 0.0
    quicksand_spawned: bool = False
    quicksand_tiles_count: int = 0
    quicksand_binds: int = 0
    sargon_skill_casts: int = 0
    front_sp_restored: float = 0.0
    unit_kill_witness: tuple[int, ...] = ()
    kazimierz_deploys: int = 0
    kazimierz_peak_atk_bonus: float = 0.0
    kazimierz_bench_summons: int = 0
    kazimierz_true_dmg_total: float = 0.0
    nearl_summon_events: tuple[tuple[int, str], ...] = ()
    bench_unit_deploys: tuple[tuple[str, int], ...] = ()
    leithanien_xiaojie_spawned: int = 0
    leithanien_yuebu_spawned: int = 0
    leithanien_peak_summons: int = 0
    leithanien_peak_aspd: float = 0.0
    drum_sp_restored: float = 0.0
    aegir_devour_count: int = 0
    aegir_devour_layers: int = 0
    aegir_revives: int = 0
    aegir_knockdown_tiers: tuple[int, ...] = ()
    ally_knockdowns_total: int = 0
    unit_ally_deploy_witness: tuple[int, ...] = ()
    aegir_sp_restored: float = 0.0
    unit_elem_burst_witness: tuple[int, ...] = ()
    surviving_allies: int = 0
    yan_elem_bursts: int = 0
    siracusa_true_aoe_dmg: float = 0.0
    iberia_bounces: int = 0
    boss_total: int = 0
    boss_killed: int = 0
    boss_leaks: int = 0
    boss_hp_total: float = 0.0
    boss_hp_remaining: float = 0.0
    unit_direct_kills: tuple[int, ...] = ()
    siracusa_kills: int = 0


def can_place_unit_on_tile(unit: CombatUnitSpec, tile: TileInfo) -> bool:
    """
    卫戍协议严格地形放置规则（对齐 V3_1_1 shared/highGround.js）：
      - 常规地面干员（is_melee=True）：不能放置在高台格（H），可放普通地面格与封锁地面格；
      - 具「可以放置于远程位」特性的钩索师/推击手（歌蕾蒂娅/温蒂/崖心/见行者）：允许放高台格（站高台不阻挡）；
      - 高台干员（is_melee=False）：任意格均可放。
    """
    if unit.is_melee and tile.is_high:
        if getattr(unit, "place_on_ranged", False) or getattr(unit, "name", "") in PLACE_ON_RANGED_MELEE_OPS:
            return True
        return False
    return True


@functools.lru_cache(maxsize=4096)
def rotate_offsets(offsets: tuple[tuple[int, int], ...], facing: str) -> tuple[tuple[int, int], ...]:
    """将默认朝右的攻击范围偏移表旋转到指定朝向（right/left/down/up）。"""
    if facing == "right":
        return offsets
    if facing == "left":
        return tuple((-dx, -dy) for dx, dy in offsets)
    if facing == "down":
        return tuple((-dy, dx) for dx, dy in offsets)
    if facing == "up":
        return tuple((dy, -dx) for dx, dy in offsets)
    return offsets


def front_cell_of(col: int, row: int, facing: str) -> tuple[int, int]:
    """返回干员当前朝向正前方一格（身前一格）的棋盘坐标。"""
    if facing == "left":
        return (col - 1, row)
    if facing == "down":
        return (col, row + 1)
    if facing == "up":
        return (col, row - 1)
    return (col + 1, row)


def behind_cell_of(col: int, row: int, facing: str) -> tuple[int, int]:
    """返回干员当前朝向正后方一格（身后一格）的棋盘坐标（供佩佩『自身及身后一格干员叠层』精准结算）。"""
    if facing == "left":
        return (col + 1, row)
    if facing == "down":
        return (col, row - 1)
    if facing == "up":
        return (col, row + 1)
    return (col - 1, row)


back_cell_of = behind_cell_of


@functools.lru_cache(maxsize=16384)
def compute_attack_cells(col: int, row: int, offsets: tuple[tuple[int, int], ...], facing: str) -> frozenset[tuple[int, int]]:
    cells: set[tuple[int, int]] = set()
    for dx, dy in rotate_offsets(offsets, facing):
        c, r = col + dx, row + dy
        if -1 <= c <= BOARD_COLS and 0 <= r < BOARD_ROWS:
            cells.add((c, r))
    return frozenset(cells)


def _sample_line_cells(start: tuple[float, float], end: tuple[float, float]) -> set[tuple[int, int]]:
    """采样飞行路线直线穿过的全部棋盘格子，供对空摆位器计算空中航线覆盖。"""
    cells: set[tuple[int, int]] = set()
    steps = 32
    for i in range(steps + 1):
        t = i / float(steps)
        x = start[0] + (end[0] - start[0]) * t
        y = start[1] + (end[1] - start[1]) * t
        c, r = int(math.floor(x)), int(math.floor(y))
        if 0 <= c < BOARD_COLS and 0 <= r < BOARD_ROWS:
            cells.add((c, r))
    return cells


def load_maps(data_dir: Path) -> dict[str, MapData]:
    """从 garrison_maps.json 加载全部 10 张官方卫戍地图、真实地面/空中路径及 4 种官方特殊地形。"""
    raw = json.loads((data_dir / "garrison_maps.json").read_text(encoding="utf-8"))
    maps: dict[str, MapData] = {}

    for m in raw["maps"]:
        mid = str(m["id"])
        name = str(m["name"])
        grid = m["cells"]
        routes_raw = m.get("routes") or []

        # 解析官方特殊地形字典（terrain: {kind: [[col, row], ...]}）
        special_map: dict[tuple[int, int], str] = {}
        special_kinds: set[str] = set()
        for kind, coords in (m.get("terrain") or {}).items():
            if kind in ("infection", "mire", "hide", "speedup"):
                special_kinds.add(kind)
                for c, r in coords:
                    special_map[(int(c), int(r))] = kind

        # 统计每条地面路径经过的格子以及距蓝门剩余步数
        route_polylines: list[tuple[tuple[float, float], ...]] = []
        cell_hits: dict[tuple[int, int], int] = {}
        cell_dist: dict[tuple[int, int], float] = {}

        for rinfo in routes_raw:
            pts = [(int(c), int(r)) for c, r in (rinfo.get("cells") or [])]
            if not pts:
                continue
            poly = tuple((c + 0.5, r + 0.5) for c, r in pts)
            route_polylines.append(poly)
            n = len(pts)
            for idx, (c, r) in enumerate(pts):
                if 0 <= c < BOARD_COLS and 0 <= r < BOARD_ROWS:
                    cell_hits[(c, r)] = cell_hits.get((c, r), 0) + 1
                    rem = float(n - 1 - idx)
                    if (c, r) not in cell_dist or rem < cell_dist[(c, r)]:
                        cell_dist[(c, r)] = rem

        if not route_polylines:
            fallback = tuple((c + 0.5, 1.5) for c in range(BOARD_COLS, -2, -1))
            route_polylines = [fallback]

        # 区分上路（起点 row 更小）与下路（起点 row 更大）
        route_polylines.sort(key=lambda p: p[0][1])
        upper = route_polylines[0]
        lower = route_polylines[-1]

        # 飞行路径：红门直飞蓝门（无视高台、障碍与地面特殊格）
        upper_fly = (upper[0], upper[-1])
        lower_fly = (lower[0], lower[-1])
        fly_cells = _sample_line_cells(upper_fly[0], upper_fly[1]) | _sample_line_cells(lower_fly[0], lower_fly[1])

        tiles: dict[tuple[int, int], TileInfo] = {}
        high_list: list[TileInfo] = []
        route_list: list[TileInfo] = []
        safe_list: list[TileInfo] = []

        for row in range(BOARD_ROWS):
            row_str = grid[row] if row < len(grid) else ""
            for col in range(BOARD_COLS):
                ch = row_str[col + 2] if (col + 2) < len(row_str) else "X"
                if ch not in ("G", "T", "H"):
                    continue
                is_high = ch == "H"
                hits = cell_hits.get((col, row), 0)
                on_route = (hits > 0) and (not is_high)
                is_sealed_ground = (not is_high) and (not on_route)
                dist = cell_dist.get((col, row), float(col + 1))
                sp_kind = special_map.get((col, row), "")
                ti = TileInfo(
                    col=col,
                    row=row,
                    terrain=ch,
                    is_high=is_high,
                    is_sealed_ground=is_sealed_ground,
                    on_route=on_route,
                    route_hits=hits,
                    dist_to_blue=dist,
                    special_terrain=sp_kind,
                )
                tiles[(col, row)] = ti
                if is_high:
                    high_list.append(ti)
                elif on_route:
                    route_list.append(ti)
                else:
                    safe_list.append(ti)

        def _poly_len(poly: tuple[tuple[float, float], ...]) -> float:
            total = 0.0
            for i in range(len(poly) - 1):
                total += math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1])
            return total

        avg_len = sum(_poly_len(p) for p in route_polylines) / len(route_polylines)
        maps[mid] = MapData(
            map_id=mid,
            name=name,
            tiles=tiles,
            high_tiles=tuple(high_list),
            ground_route_tiles=tuple(sorted(route_list, key=lambda t: (t.dist_to_blue, -t.route_hits))),
            ground_safe_tiles=tuple(safe_list),
            upper_route=upper,
            lower_route=lower,
            upper_fly_route=upper_fly,
            lower_fly_route=lower_fly,
            route_cell_set=frozenset(cell_hits.keys()),
            fly_cell_set=frozenset(fly_cells),
            special_terrain_map=special_map,
            special_kinds=frozenset(special_kinds),
            avg_route_len=avg_len,
        )

    return maps


def _number(obj: dict[str, Any], key: str, default: float) -> float:
    """数据中 0 是有效的攻防值和出场时间，仅缺失和 null 使用默认值。"""
    value = obj.get(key)
    return default if value is None else float(value)


class WaveCatalog:
    """从 garrison_spawns.json 加载全部 225 种真实敌人（含 18 种飞行怪）与联机终极模拟（mode_multi_abyss）数值。"""

    def __init__(
        self,
        data_dir: Path,
        difficulty_mode: str = "mode_multi_abyss",
        *,
        disable_enemy_speed_buffs: bool = V3_1_1_DISABLE_ENEMY_SPEED_BUFFS,
    ):
        raw = json.loads((data_dir / "garrison_spawns.json").read_text(encoding="utf-8"))
        self.difficulty_mode = difficulty_mode
        self.disable_enemy_speed_buffs = bool(disable_enemy_speed_buffs)
        buffs_all = raw.get("buffs") or {}
        raw_buffs: list[list[float]] = (
            buffs_all.get(difficulty_mode)
            or buffs_all.get("mode_multi_abyss")
            or [[1.1, 1.2, 0.0, 1.0]] * 15
        )
        self.raw_round_buffs: list[list[float]] = [
            [float(r[0]), float(r[1]), float(r[2]), float(r[3])] for r in raw_buffs
        ]
        # 2.8.01 (2026-12-02)：敌人不再获得攻速与移速加成，仅保留回合攻击/生命倍率
        if self.disable_enemy_speed_buffs:
            self.round_buffs: list[list[float]] = [
                [float(r[0]), float(r[1]), 0.0, 1.0] for r in raw_buffs
            ]
        else:
            self.round_buffs = [list(r) for r in self.raw_round_buffs]
        inactive_keys = set((raw.get("inactive") or {}).get(difficulty_mode) or [])

        self.enemies_raw: dict[str, dict[str, Any]] = raw.get("enemies") or {}
        self.rounds_raw: dict[str, list[dict[str, Any]]] = raw.get("rounds") or {}
        self.endgame_raw: dict[str, list[dict[str, Any]]] = raw.get("endgame") or {}
        self.boss_blood_points: dict[str, dict[str, int]] = raw.get("boss_blood_points") or {}
        self.boss_lpr: dict[str, int] = raw.get("boss_lpr") or {}

        # 全量加载地面 + 飞行波次（遵守模式 inactive 列表；mode_multi_abyss 全波次开启）
        self.groups_by_round: dict[int, list[tuple[float, list[dict[str, Any]], bool]]] = {}
        for r in range(1, 14):
            groups = self.rounds_raw.get(str(r)) or []
            parsed: list[tuple[float, list[dict[str, Any]], bool]] = []
            for g in groups:
                gkey = str(g.get("key") or "")
                if gkey in inactive_keys or gkey in V3_1_1_REMOVED_PACK_KEYS:
                    continue
                acts = self._filter_valid_acts(g.get("acts") or [])
                if acts:
                    w = float(g.get("prob") or g.get("weight") or 1.0)
                    parsed.append((max(1e-4, w), acts, False))
            self.groups_by_round[r] = parsed

        for r in (14, 15):
            groups = self.endgame_raw.get(str(r)) or []
            parsed = []
            for g in groups:
                acts = self._filter_valid_acts(g.get("actions") or [])
                if acts:
                    parsed.append((1.0, acts, True))
            self.groups_by_round[r] = parsed

    def _filter_valid_acts(self, acts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for a in acts:
            ek = str(a.get("enemy") or "")
            if ek not in self.enemies_raw:
                continue
            if int(a.get("count") or 0) <= 0:
                continue
            kept.append(a)
        return kept

    def _build_enemy(self, key: str, round_num: int, is_boss_round: bool) -> EnemyTemplate:
        e = self.enemies_raw[key]
        b_idx = min(len(self.round_buffs) - 1, max(0, round_num - 1))
        atk_m, hp_m, aspd_add, spd_m = self.round_buffs[b_idx]

        # 2.8.01 (V3_1_1) 官方独立 bloodPoint 血池（unaffectedByEnemyScale: true，不乘回合 hp_m！）
        # 官方解包：终极模拟（mode_multi_abyss / ABYSS）全 16 名首领血量相对单人 20 难（mode_single_20）统一 1.50x
        rank = str(e.get("rank") or "NORMAL")
        bp_map = self.boss_blood_points.get(key)
        bp_diff_key = _MODE_TO_BLOOD_KEY.get(self.difficulty_mode)
        if bp_map and bp_diff_key and bp_diff_key in bp_map:
            hp = float(bp_map[bp_diff_key])
        elif bp_map and self.difficulty_mode == "mode_single_20" and "ABYSS" in bp_map:
            hp = float(round(float(bp_map["ABYSS"]) / ABYSS_V3_1_1_BOSS_HP_MULT))
        elif bp_map and "ABYSS" in bp_map:
            hp = float(bp_map["ABYSS"])
        else:
            boss_hp_scale = BOSS_V3_1_1_HP_SCALE.get(key, 1.0)
            if self.difficulty_mode == "mode_multi_abyss" and (key in BOSS_V3_1_1_HP_SCALE or rank == "BOSS"):
                boss_hp_scale *= ABYSS_V3_1_1_BOSS_HP_MULT
            hp = _number(e, "hp", 2000) * float(hp_m) * boss_hp_scale
        atk = _number(e, "atk", 260) * float(atk_m)
        defense = _number(e, "def", 100)
        res = float(e.get("res") or 0)
        speed = max(0.18, _number(e, "speed", 0.8) * float(spd_m) * 0.5)
        base_iv = max(0.6, _number(e, "interval", 2.0))
        interval = max(0.45, base_iv / max(0.5, 1.0 + float(aspd_add) / 100.0))
        rng = float(e.get("range") or 0.0)
        arts = bool(e.get("arts", False))
        lp = max(1, int(self.boss_lpr.get(key) or e.get("lifePoints") or 1))
        flying = bool(e.get("flying", False))
        weight = int(_number(e, "weight", 1))
        traits = e.get("traits") or {}
        invisible = bool(traits.get("invisible", False))
        return EnemyTemplate(
            key=key,
            name=str(e.get("name") or key),
            hp=hp,
            atk=atk,
            defense=defense,
            res=res,
            speed=speed,
            interval=interval,
            attack_range=rng,
            arts=arts,
            life_points=lp,
            is_boss=(rank == "BOSS" or (is_boss_round and lp >= 2)),
            flying=flying,
            weight=weight,
            invisible=invisible,
        )

    def sample_wave(
        self,
        round_num: int,
        rng: random.Random,
        *,
        boss_hp_scale: float = 1.0,
    ) -> tuple[tuple[EnemySpawn, ...], WavePreview]:
        """按联机终极模拟真实回合出怪表随机抽取波次（含地面与飞行怪），支持训练课程 boss_hp_scale 缩放 Boss 血量。"""
        groups = self.groups_by_round.get(round_num) or self.groups_by_round[13]
        weights = [w for w, _, _ in groups]
        _, acts, is_boss_round = rng.choices(groups, weights=weights, k=1)[0]
        return self._build_wave(round_num, acts, is_boss_round, boss_hp_scale)

    def forecast_wave(self, round_num: int, enemy_key: str | None = None) -> tuple[tuple[EnemySpawn, ...], WavePreview]:
        """实机未知波次时，选取最接近加权平均特征的合法波次，供观测和前瞻共用。"""
        groups = self.groups_by_round.get(round_num) or self.groups_by_round[13]
        if enemy_key:
            groups = [g for g in groups if any(a["enemy"] == enemy_key for a in g[1])] or groups
        candidates = [self._build_wave(round_num, acts, boss, 1.0) for _, acts, boss in groups]
        if len(candidates) == 1:
            return candidates[0]
        features = [(p.total_hp, p.enemy_count, p.avg_def, p.avg_res, p.max_atk, p.ranged_ratio, p.flying_ratio)
                    for _, p in candidates]
        weights = [g[0] for g in groups]
        scores = [0.0] * len(groups)
        for col in zip(*features):
            span = max(col) - min(col)
            if span <= 0:
                continue
            mean = sum(x * w for x, w in zip(col, weights)) / sum(weights)
            for i, value in enumerate(col):
                scores[i] += ((value - mean) / span) ** 2
        return candidates[min(range(len(scores)), key=scores.__getitem__)]

    def _build_wave(
        self, round_num: int, acts: list[dict[str, Any]], is_boss_round: bool, boss_hp_scale: float,
    ) -> tuple[tuple[EnemySpawn, ...], WavePreview]:
        eff_boss_scale = max(0.05, min(2.0, float(boss_hp_scale)))
        scale_boss = abs(eff_boss_scale - 1.0) > 1e-6

        spawns: list[EnemySpawn] = []
        cache: dict[str, EnemyTemplate] = {}
        for a in acts:
            ek = str(a["enemy"])
            if ek not in cache:
                tmpl0 = self._build_enemy(ek, round_num, is_boss_round)
                if scale_boss and tmpl0.is_boss:
                    tmpl0 = replace(tmpl0, hp=max(1000.0, tmpl0.hp * eff_boss_scale))
                cache[ek] = tmpl0
            tmpl = cache[ek]
            gate = "upper" if str(a.get("gate") or "lower") == "upper" else "lower"
            cnt = min(14, int(_number(a, "count", 1)))
            pre = _number(a, "pre", 2.5)
            iv = max(0.8, _number(a, "interval", 2.5))
            for k in range(cnt):
                spawns.append(EnemySpawn(spawn_time=pre + k * iv, gate=gate, enemy=tmpl))

        spawns.sort(key=lambda s: s.spawn_time)
        n = max(1, len(spawns))
        fly_cnt = sum(1 for s in spawns if s.enemy.flying)
        preview = WavePreview(
            enemy_count=len(spawns),
            total_hp=sum(s.enemy.hp for s in spawns),
            avg_def=sum(s.enemy.defense for s in spawns) / n,
            avg_res=sum(s.enemy.res for s in spawns) / n,
            max_atk=max((s.enemy.atk for s in spawns), default=0.0),
            ranged_ratio=sum(1 for s in spawns if s.enemy.attack_range > 0) / n,
            is_boss=any(s.enemy.is_boss for s in spawns) or is_boss_round,
            flying_ratio=fly_cnt / n,
            has_flying=(fly_cnt > 0),
        )
        return tuple(spawns), preview


class TacticalPlacer:
    """
    V3 真实地图地形 + 对空航线 + 4 种特殊地块感知摆位器：
      - 严格遵守：地面干员不可上高台 H；高台干员任意格可放；封锁地面格两类皆可放；
      - 主动利用 speedup（蓝箭头 +25% 攻速）与 hide（隐匿格免远程狙击），避开 mire（沼泽 -50% 攻速）与无奶时的 infection（活性源石掉血）；
      - 本波含飞行敌人时，优先让对空干员覆盖空中直飞航线；
      - boss_push（首领回合全员前压）：全部近战抢占路径格，全体单位尽量前推压线集火首领（远程仍禁站路径格）。
    """

    @staticmethod
    def place(
        map_data: MapData,
        units: list[CombatUnitSpec],
        posture: str = "balanced",
        has_flying: bool = False,
    ) -> PlacementSummary:
        if not units:
            return PlacementSummary((), 0.0, 0, 0, 0, 0, 0.0)

        occupied: set[tuple[int, int]] = set()
        placed: list[PlacedUnit] = []
        blocker_cells: set[tuple[int, int]] = set()
        covered_route_cells: set[tuple[int, int]] = set()
        covered_fly_cells: set[tuple[int, int]] = set()

        has_healer_in_team = any(u.is_healer for u in units)

        blockers = [u for u in units if u.is_melee and not u.is_healer]
        healers = [u for u in units if u.is_healer]
        dps_units = [u for u in units if (not u.is_melee) and (not u.is_healer)]

        blockers.sort(key=lambda u: (1 if u.is_defender else 0, u.block, u.hp, u.priority_score), reverse=True)
        dps_units.sort(key=lambda u: (u.anti_air if has_flying else False, u.elite, u.tier, u.priority_score), reverse=True)
        healers.sort(key=lambda u: (u.elite, u.tier, u.atk), reverse=True)

        desired_ground_blockers = (
            len(blockers)
            if posture == "boss_push"
            else min(len(blockers), 4 if posture == "blue_turtle" else 3)
        )
        desired_ground_blockers = max(desired_ground_blockers, sum(1 for u in blockers if u.is_defender))

        # 1) 部署地面路径前排阻挡者
        for idx, u in enumerate(blockers):
            prefer_ground_route = idx < desired_ground_blockers
            pu = TacticalPlacer._pick_best_tile_and_facing(
                map_data=map_data,
                unit=u,
                occupied=occupied,
                role="blocker" if prefer_ground_route else "dps",
                posture=posture,
                blocker_cells=blocker_cells,
                already_covered=covered_route_cells,
                already_fly_covered=covered_fly_cells,
                has_flying=has_flying,
                has_healer=has_healer_in_team,
            )
            if pu is None:
                continue
            occupied.add((pu.col, pu.row))
            placed.append(pu)
            if (not pu.is_high) and (not pu.is_sealed_ground) and map_data.tiles[(pu.col, pu.row)].on_route:
                blocker_cells.add((pu.col, pu.row))
            covered_route_cells.update(pu.attack_cells & map_data.route_cell_set)
            if u.anti_air:
                covered_fly_cells.update(pu.attack_cells & map_data.fly_cell_set)

        # 2) 部署远程与核心输出（优先高台 H / 封锁地面 / 蓝箭头 / 隐匿格，远离敌方路径与红门前线）
        ranged_cells: set[tuple[int, int]] = set()
        sa_front_cells: set[tuple[int, int]] = set()
        pepe_behind_cells: set[tuple[int, int]] = set()
        facing_delta = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
        for p in placed:
            if (not p.unit.is_melee) or p.is_high:
                ranged_cells.add((p.col, p.row))
            if p.unit.name == "凛御银灰":
                fdx, fdy = facing_delta.get(p.facing, (1, 0))
                sa_front_cells.add((p.col + fdx, p.row + fdy))
            if p.unit.witness_stun_8adj:
                pepe_behind_cells.add(behind_cell_of(p.col, p.row, p.facing))

        for u in dps_units:
            pu = TacticalPlacer._pick_best_tile_and_facing(
                map_data=map_data,
                unit=u,
                occupied=occupied,
                role="dps",
                posture=posture,
                blocker_cells=blocker_cells,
                already_covered=covered_route_cells,
                already_fly_covered=covered_fly_cells,
                has_flying=has_flying,
                has_healer=has_healer_in_team,
                ranged_cells=ranged_cells,
                sa_front_cells=sa_front_cells,
                pepe_behind_cells=pepe_behind_cells,
            )
            if pu is None:
                continue
            occupied.add((pu.col, pu.row))
            placed.append(pu)
            if (not u.is_melee) or pu.is_high:
                ranged_cells.add((pu.col, pu.row))
            covered_route_cells.update(pu.attack_cells & map_data.route_cell_set)
            if u.anti_air:
                covered_fly_cells.update(pu.attack_cells & map_data.fly_cell_set)

        # 3) 部署医疗（优先安全格/蓝箭头/隐匿格，兼顾覆盖前排阻挡者与高台远程干员，莎草主动朝向技能型队友回技力）
        skill_ally_cells: set[tuple[int, int]] = {
            (p.col, p.row) for p in placed if p.unit.periodic_skill_iv > 0.0 and not p.unit.sp_on_attack
        }
        for u in healers:
            pu = TacticalPlacer._pick_best_tile_and_facing(
                map_data=map_data,
                unit=u,
                occupied=occupied,
                role="healer",
                posture=posture,
                blocker_cells=blocker_cells,
                already_covered=covered_route_cells,
                already_fly_covered=covered_fly_cells,
                has_flying=has_flying,
                has_healer=has_healer_in_team,
                ranged_cells=ranged_cells,
                pepe_behind_cells=pepe_behind_cells,
                skill_ally_cells=skill_ally_cells,
            )
            if pu is None:
                continue
            occupied.add((pu.col, pu.row))
            placed.append(pu)
            if (not u.is_melee) or pu.is_high:
                ranged_cells.add((pu.col, pu.row))

        total_route = max(1, len(map_data.route_cell_set))
        total_fly = max(1, len(map_data.fly_cell_set))
        total_block = sum(
            p.unit.block for p in placed if (not p.is_high and not p.is_sealed_ground and map_data.tiles[(p.col, p.row)].on_route)
        )
        healed_blockers: set[tuple[int, int]] = set()
        for p in placed:
            if p.unit.is_healer:
                healed_blockers.update(p.attack_cells & blocker_cells)
        high_used = sum(1 for p in placed if p.is_high)
        sealed_used = sum(1 for p in placed if p.is_sealed_ground)

        return PlacementSummary(
            placed=tuple(placed),
            route_coverage_ratio=len(covered_route_cells) / float(total_route),
            total_ground_block=total_block,
            healer_covered_blockers=len(healed_blockers),
            high_ground_used=high_used,
            sealed_ground_used=sealed_used,
            air_coverage_ratio=len(covered_fly_cells) / float(total_fly),
        )

    @staticmethod
    def _pick_best_tile_and_facing(
        *,
        map_data: MapData,
        unit: CombatUnitSpec,
        occupied: set[tuple[int, int]],
        role: str,
        posture: str,
        blocker_cells: set[tuple[int, int]],
        already_covered: set[tuple[int, int]],
        already_fly_covered: set[tuple[int, int]],
        has_flying: bool,
        has_healer: bool,
        ranged_cells: set[tuple[int, int]] | None = None,
        sa_front_cells: set[tuple[int, int]] | None = None,
        pepe_behind_cells: set[tuple[int, int]] | None = None,
        skill_ally_cells: set[tuple[int, int]] | None = None,
    ) -> PlacedUnit | None:
        best: PlacedUnit | None = None
        best_score = -1e9
        max_blocker_col = max((c for c, _ in blocker_cells), default=None)
        ranged_targets = ranged_cells or set()
        is_ranged_unit = not unit.is_melee

        for (col, row), tile in map_data.tiles.items():
            if (col, row) in occupied:
                continue
            if not can_place_unit_on_tile(unit, tile):
                continue

            is_heavy_blocker = bool(unit.is_defender or unit.block >= 3)
            tile_base = 0.0
            if role == "blocker":
                if tile.on_route:
                    tile_base += 45.0 + tile.route_hits * 12.0
                    if posture == "blue_turtle":
                        tile_base += max(0.0, 12.0 - tile.dist_to_blue * 2.2)
                    elif posture == "boss_push":
                        tile_base += min(20.0, tile.dist_to_blue * 2.5)
                    elif posture == "front_push":
                        tile_base += min(12.0, tile.dist_to_blue * 1.4)
                    else:
                        tile_base += 10.0 - abs(tile.dist_to_blue - 3.5) * 1.8
                elif tile.is_sealed_ground:
                    # 封锁地面格敌人绕行不可进入，重装/3阻挡干员落入将彻底丧失阻挡职责，必须重扣！
                    tile_base -= 38.0 if is_heavy_blocker else 18.0
                else:
                    tile_base += 4.0
            else:
                if tile.is_high:
                    tile_base += 36.0 if is_ranged_unit else 32.0
                elif tile.is_sealed_ground:
                    if is_heavy_blocker:
                        tile_base -= 38.0
                    else:
                        tile_base += 26.0 if is_ranged_unit else 24.0
                elif is_ranged_unit and tile.on_route:
                    # 严格防止脆皮远程被迫站到敌方行进路径上白白送死
                    tile_base -= 22.0
                else:
                    tile_base += 4.0

                # 远程干员后排保护：优先站在前排阻挡者身后/同列，重罚探出前排紧贴红门吃远程集火（首领前压除外）
                if is_ranged_unit and max_blocker_col is not None and posture != "boss_push":
                    if tile.col <= max_blocker_col:
                        tile_base += 9.0 if posture == "blue_turtle" else 5.0
                    elif tile.col > max_blocker_col + 1:
                        tile_base -= 8.0 * float(tile.col - max_blocker_col - 1)

                if posture == "blue_turtle":
                    tile_base += max(0.0, 6.0 - tile.dist_to_blue * 0.8)
                elif posture == "front_push":
                    tile_base += min(4.0 if is_ranged_unit else 6.0, tile.col * (0.5 if is_ranged_unit else 0.9))
                elif posture == "boss_push":
                    tile_base += min(10.0, tile.col * 1.2)

                # 凛御银灰「身前一格谢拉格/灵巧干员叠层上限 +75%/+150%」与佩佩「身后一格友军同步叠层」精准站位联动
                if sa_front_cells and (unit.witness_freeze or unit.witness_stun_8adj) and (col, row) in sa_front_cells and (tile.is_high or tile.is_sealed_ground or not tile.on_route):
                    tile_base += 18.0
                if pepe_behind_cells and (col, row) in pepe_behind_cells and (tile.is_high or tile.is_sealed_ground or not tile.on_route):
                    tile_base += 16.0

            # 官方 4 种特殊地形格战术加减分
            sp = tile.special_terrain
            if sp == "speedup":
                tile_base += 14.0 if role != "blocker" else 8.0
            elif sp == "hide":
                tile_base += 16.0 if is_ranged_unit else (12.0 if role != "blocker" else 4.0)
            elif sp == "mire":
                tile_base -= 16.0 if role != "blocker" else 8.0
            elif sp == "infection":
                if has_healer or unit.regen_flat >= 50.0:
                    tile_base += 8.0 if role == "dps" else 2.0
                else:
                    tile_base -= 20.0 if is_ranged_unit else 14.0  # 无奶时严防脆皮远程站活性源石烧死

            for facing in FACINGS:
                atk_cells = compute_attack_cells(col, row, unit.range_offsets, facing)
                sk_atk_cells = (
                    compute_attack_cells(col, row, unit.skill_range_offsets, facing)
                    if unit.skill_range_offsets
                    else atk_cells
                )
                front_sp_bonus = 0.0
                if unit.front_ally_sp_on_skill > 0.0:
                    fc_sp = front_cell_of(col, row, facing)
                    if skill_ally_cells and fc_sp in skill_ally_cells:
                        front_sp_bonus = 22.0
                    elif fc_sp in occupied:
                        front_sp_bonus = 12.0
                pepe_back_bonus = 0.0
                if unit.witness_stun_8adj:
                    bc_pp = behind_cell_of(col, row, facing)
                    bt_pp = map_data.tiles.get(bc_pp)
                    if bc_pp in occupied:
                        pepe_back_bonus = 8.0
                    elif bt_pp is not None and (bt_pp.is_high or bt_pp.is_sealed_ground):
                        pepe_back_bonus = 5.0
                if role == "healer" and not unit.incantation_medic:
                    hit_blockers = len(atk_cells & blocker_cells)
                    hit_ranged = len(atk_cells & ranged_targets)
                    hit_allies = len(atk_cells & occupied)
                    score = tile_base + hit_blockers * 24.0 + hit_ranged * 14.0 + hit_allies * 5.0 + front_sp_bonus
                else:
                    route_hits = atk_cells & map_data.route_cell_set
                    new_hits = len(route_hits - already_covered)
                    near_blocker_bonus = 6.0 if (atk_cells & blocker_cells) else 0.0
                    ally_heal_bonus = (len(atk_cells & blocker_cells) * 8.0) if unit.incantation_medic else 0.0
                    fly_bonus = 0.0
                    if has_flying and unit.anti_air:
                        fly_hits = atk_cells & map_data.fly_cell_set
                        fly_new = len(fly_hits - already_fly_covered)
                        fly_bonus = len(fly_hits) * 6.5 + fly_new * 4.0
                    sa_facing_bonus = 0.0
                    if unit.name == "凛御银灰":
                        fdx, fdy = (1, 0) if facing == "right" else ((-1, 0) if facing == "left" else ((0, 1) if facing == "down" else (0, -1)))
                        ft = map_data.tiles.get((col + fdx, row + fdy))
                        if ft is not None and (col + fdx, row + fdy) not in occupied and (ft.is_high or ft.is_sealed_ground):
                            sa_facing_bonus = 9.0
                    score = tile_base + len(route_hits) * 5.5 + new_hits * 2.5 + near_blocker_bonus + ally_heal_bonus + fly_bonus + sa_facing_bonus + front_sp_bonus + pepe_back_bonus

                if score > best_score:
                    best_score = score
                    best = PlacedUnit(
                        unit=unit,
                        col=col,
                        row=row,
                        facing=facing,
                        is_high=tile.is_high,
                        attack_cells=atk_cells,
                        is_sealed_ground=tile.is_sealed_ground,
                        special_terrain=sp,
                        skill_attack_cells=sk_atk_cells,
                    )

        return best

    @staticmethod
    def sort_units_for_placement(units: list[CombatUnitSpec]) -> list[CombatUnitSpec]:
        """V7 逐格部署统一顺序：地面阻挡前排 -> 远程/核心输出 -> 医疗（让后置输出与医疗能看见前排落位）。"""
        healers = [u for u in units if u.is_healer]
        blockers = [u for u in units if u.is_melee and not u.is_healer]
        dps_units = [u for u in units if not u.is_melee and not u.is_healer]

        blockers.sort(key=lambda u: (1 if u.is_defender else 0, u.block, u.hp, u.priority_score), reverse=True)
        dps_units.sort(key=lambda u: (u.anti_air, u.priority_score, u.atk), reverse=True)
        healers.sort(key=lambda u: (u.elite, u.tier, u.atk), reverse=True)
        return blockers + dps_units + healers

    @staticmethod
    def place_unit_at_cell(
        map_data: MapData,
        unit: CombatUnitSpec,
        col: int,
        row: int,
        placed_so_far: list[PlacedUnit] | tuple[PlacedUnit, ...],
        *,
        has_flying: bool = False,
    ) -> PlacedUnit | None:
        """
        V7 模型选格 + 规则定朝向核心接口：
        给定模型选出的棋盘格 (col, row)，校验合法地形后自动在 4 个朝向中择优计算最佳朝向与攻击覆盖范围。
        """
        tile = map_data.tiles.get((col, row))
        if tile is None or not can_place_unit_on_tile(unit, tile):
            return None

        occupied = {(p.col, p.row) for p in placed_so_far}
        if (col, row) in occupied:
            return None

        blocker_cells = {
            (p.col, p.row)
            for p in placed_so_far
            if (not p.is_high)
            and (not p.is_sealed_ground)
            and (p.col, p.row) in map_data.tiles
            and map_data.tiles[(p.col, p.row)].on_route
            and (not p.unit.is_healer)
        }
        ranged_cells = {(p.col, p.row) for p in placed_so_far if (not p.unit.is_melee) or p.is_high}
        covered_route: set[tuple[int, int]] = set()
        covered_fly: set[tuple[int, int]] = set()
        for p in placed_so_far:
            if not p.unit.is_healer:
                covered_route.update(p.attack_cells & map_data.route_cell_set)
                if p.unit.anti_air:
                    covered_fly.update(p.attack_cells & map_data.fly_cell_set)

        skill_ally_cells = {
            (p.col, p.row) for p in placed_so_far if p.unit.periodic_skill_iv > 0.0 and not p.unit.sp_on_attack
        }
        best: PlacedUnit | None = None
        best_score = -1e9
        for facing in FACINGS:
            atk_cells = compute_attack_cells(col, row, unit.range_offsets, facing)
            sk_atk_cells = (
                compute_attack_cells(col, row, unit.skill_range_offsets, facing)
                if unit.skill_range_offsets
                else atk_cells
            )
            tie_bias = 0.10 if facing == "right" else 0.0
            front_sp_bonus = 0.0
            if unit.front_ally_sp_on_skill > 0.0:
                fc_sp = front_cell_of(col, row, facing)
                if fc_sp in skill_ally_cells:
                    front_sp_bonus = 22.0
                elif fc_sp in occupied:
                    front_sp_bonus = 12.0
            pepe_back_bonus = 0.0
            if unit.witness_stun_8adj:
                bc_pp = behind_cell_of(col, row, facing)
                bt_pp = map_data.tiles.get(bc_pp)
                if bc_pp in occupied:
                    pepe_back_bonus = 8.0
                elif bt_pp is not None and (bt_pp.is_high or bt_pp.is_sealed_ground):
                    pepe_back_bonus = 5.0
            sa_facing_bonus = 0.0
            if unit.name == "凛御银灰":
                fc_sa = front_cell_of(col, row, facing)
                ft_sa = map_data.tiles.get(fc_sa)
                if ft_sa is not None and fc_sa not in occupied and (ft_sa.is_high or ft_sa.is_sealed_ground):
                    sa_facing_bonus = 9.0
            if unit.is_healer and not unit.incantation_medic:
                hit_blockers = len(atk_cells & blocker_cells)
                hit_ranged = len(atk_cells & ranged_cells)
                hit_allies = len(atk_cells & occupied)
                score = hit_blockers * 24.0 + hit_ranged * 14.0 + hit_allies * 5.0 + front_sp_bonus + tie_bias
            else:
                route_hits = atk_cells & map_data.route_cell_set
                new_hits = len(route_hits - covered_route)
                near_blocker_bonus = 6.0 if (atk_cells & blocker_cells) else 0.0
                ally_heal_bonus = (len(atk_cells & blocker_cells) * 8.0) if unit.incantation_medic else 0.0
                fly_bonus = 0.0
                if has_flying and unit.anti_air:
                    fly_hits = atk_cells & map_data.fly_cell_set
                    fly_new = len(fly_hits - covered_fly)
                    fly_bonus = len(fly_hits) * 6.5 + fly_new * 4.0
                score = len(route_hits) * 5.5 + new_hits * 2.5 + near_blocker_bonus + ally_heal_bonus + fly_bonus + front_sp_bonus + pepe_back_bonus + sa_facing_bonus + tie_bias

            if score > best_score:
                best_score = score
                best = PlacedUnit(
                    unit=unit,
                    col=col,
                    row=row,
                    facing=facing,
                    is_high=tile.is_high,
                    attack_cells=atk_cells,
                    is_sealed_ground=tile.is_sealed_ground,
                    special_terrain=tile.special_terrain,
                    skill_attack_cells=sk_atk_cells,
                )
        return best

    @staticmethod
    def sanitize_and_place_unit(
        map_data: MapData,
        unit: CombatUnitSpec,
        col: int,
        row: int,
        placed_so_far: list[PlacedUnit] | tuple[PlacedUnit, ...],
        *,
        posture: str = "blue_turtle",
        has_flying: bool = False,
        has_healer: bool = False,
        desired_ground_blockers: int = 4,
    ) -> PlacedUnit | None:
        """
        V7 模型选格 + 规则器站位护栏（免重训纠偏）：
          - 护栏 A：远程/医疗严禁放着可用高台 H / 封锁 S / 安全格不站而去踩路径格送死；
          - 护栏 B：blue_turtle 下严禁把主力孤零零堵在红门出口 (col>=5, dist>=6) 导致跨波次受阻；
          - 护栏 C：无医疗且无自回时，严禁让脆皮踩活性源石(infection)烧死；
          - 触发任一护栏或目标格不合法时自动交由 recommend_cell_for_unit 按 posture 择优，否则保留模型选格并自动定朝向。
        """
        tile = map_data.tiles.get((col, row))
        occupied = {(p.col, p.row) for p in placed_so_far}
        if tile is None or (col, row) in occupied or not can_place_unit_on_tile(unit, tile):
            return TacticalPlacer.recommend_cell_for_unit(
                map_data,
                unit,
                placed_so_far,
                posture=posture,
                has_flying=has_flying,
                has_healer=has_healer,
                desired_ground_blockers=desired_ground_blockers,
            )

        avail_tiles = [
            t
            for (c, r), t in map_data.tiles.items()
            if (c, r) not in occupied and can_place_unit_on_tile(unit, t)
        ]

        need_fallback = False
        # 护栏 A：远程/医疗尽量不站路径格送死（除非已无任何高台/封锁/安全格）
        if (not unit.is_melee) and tile.on_route and (not tile.is_high) and (not tile.is_sealed_ground):
            if any(t.is_high or t.is_sealed_ground or (not t.on_route) for t in avail_tiles):
                need_fallback = True

        # 护栏 B：常规蓝门铁桶下，防止把前期干员过深堵在红门口 (col>=5 且距蓝门>=6)
        if (not need_fallback) and posture == "blue_turtle" and col >= 5 and tile.dist_to_blue >= 6.0:
            if unit.is_melee:
                has_closer = any(
                    t.col <= 4 and (t.on_route if (unit.is_defender or unit.block >= 3) else (t.on_route or t.is_sealed_ground))
                    for t in avail_tiles
                )
            else:
                has_closer = any(t.col <= 4 and (t.is_high or t.is_sealed_ground or (not t.on_route)) for t in avail_tiles)
            if has_closer:
                need_fallback = True

        # 护栏 C：无奶且无自回时避免踩活性源石烧血
        if (not need_fallback) and tile.special_terrain == "infection" and (not has_healer) and unit.regen_flat < 50.0:
            if any(
                t.special_terrain != "infection" and (unit.is_melee or t.is_high or t.is_sealed_ground or (not t.on_route))
                for t in avail_tiles
            ):
                need_fallback = True

        # 护栏 D：重装或 >=3 阻挡干员误站封锁地面格且场上仍有未占用合法路径格时，强制改派至路径阻挡格
        if (not need_fallback) and (unit.is_defender or unit.block >= 3) and tile.is_sealed_ground:
            if any(t.on_route and (not t.is_high) and (not t.is_sealed_ground) for t in avail_tiles):
                need_fallback = True

        if need_fallback:
            rec = TacticalPlacer.recommend_cell_for_unit(
                map_data,
                unit,
                placed_so_far,
                posture=posture,
                has_flying=has_flying,
                has_healer=has_healer,
                desired_ground_blockers=desired_ground_blockers,
            )
            if rec is not None:
                return rec

        return TacticalPlacer.place_unit_at_cell(
            map_data,
            unit,
            col,
            row,
            placed_so_far,
            has_flying=has_flying,
        )

    @staticmethod
    def recommend_cell_for_unit(
        map_data: MapData,
        unit: CombatUnitSpec,
        placed_so_far: list[PlacedUnit] | tuple[PlacedUnit, ...],
        *,
        posture: str = "blue_turtle",
        has_flying: bool = False,
        has_healer: bool = False,
        desired_ground_blockers: int = 4,
    ) -> PlacedUnit | None:
        """为规则老师与 Dream-BC 生成当前单名干员的示范落格（默认蓝门铁桶死守），严格基于当前已摆盘面。"""
        occupied = {(p.col, p.row) for p in placed_so_far}
        blocker_cells = {
            (p.col, p.row)
            for p in placed_so_far
            if (not p.is_high)
            and (not p.is_sealed_ground)
            and (p.col, p.row) in map_data.tiles
            and map_data.tiles[(p.col, p.row)].on_route
            and (not p.unit.is_healer)
        }
        ranged_cells = {(p.col, p.row) for p in placed_so_far if (not p.unit.is_melee) or p.is_high}
        covered_route: set[tuple[int, int]] = set()
        covered_fly: set[tuple[int, int]] = set()
        sa_front_cells: set[tuple[int, int]] = set()
        pepe_behind_cells: set[tuple[int, int]] = set()
        skill_ally_cells: set[tuple[int, int]] = set()
        for p in placed_so_far:
            if not p.unit.is_healer:
                covered_route.update(p.attack_cells & map_data.route_cell_set)
                if p.unit.anti_air:
                    covered_fly.update(p.attack_cells & map_data.fly_cell_set)
            if p.unit.name == "凛御银灰":
                sa_front_cells.add(front_cell_of(p.col, p.row, p.facing))
            if p.unit.witness_stun_8adj:
                pepe_behind_cells.add(behind_cell_of(p.col, p.row, p.facing))
            if p.unit.periodic_skill_iv > 0.0 and not p.unit.sp_on_attack:
                skill_ally_cells.add((p.col, p.row))

        if unit.is_healer:
            role = "healer"
        elif unit.is_melee:
            melee_placed = sum(1 for p in placed_so_far if p.unit.is_melee and not p.unit.is_healer)
            role = "blocker" if (unit.is_defender or unit.block >= 3 or melee_placed < desired_ground_blockers) else "dps"
        else:
            role = "dps"

        return TacticalPlacer._pick_best_tile_and_facing(
            map_data=map_data,
            unit=unit,
            occupied=occupied,
            role=role,
            posture=posture,
            blocker_cells=blocker_cells,
            already_covered=covered_route,
            already_fly_covered=covered_fly,
            has_flying=has_flying,
            has_healer=has_healer,
            ranged_cells=ranged_cells,
            sa_front_cells=sa_front_cells,
            pepe_behind_cells=pepe_behind_cells,
            skill_ally_cells=skill_ally_cells,
        )

    @staticmethod
    def summarize_placements(map_data: MapData, placed: list[PlacedUnit] | tuple[PlacedUnit, ...]) -> PlacementSummary:
        """根据任意逐格部署结果汇总统计（路线覆盖率、总阻挡、奶覆盖前排数、高台/封锁格使用数、对空覆盖率）。"""
        placed_tuple = tuple(placed)
        blocker_cells = {
            (p.col, p.row)
            for p in placed_tuple
            if (not p.is_high)
            and (not p.is_sealed_ground)
            and (p.col, p.row) in map_data.tiles
            and map_data.tiles[(p.col, p.row)].on_route
            and (not p.unit.is_healer)
        }
        covered_route: set[tuple[int, int]] = set()
        covered_fly: set[tuple[int, int]] = set()
        for p in placed_tuple:
            if not p.unit.is_healer:
                covered_route.update(p.attack_cells & map_data.route_cell_set)
                if p.unit.anti_air:
                    covered_fly.update(p.attack_cells & map_data.fly_cell_set)
        healed_blockers: set[tuple[int, int]] = set()
        for p in placed_tuple:
            if p.unit.is_healer:
                healed_blockers.update(p.attack_cells & blocker_cells)

        total_route = max(1, len(map_data.route_cell_set))
        total_fly = max(1, len(map_data.fly_cell_set))
        total_block = sum(
            p.unit.block
            for p in placed_tuple
            if (not p.is_high)
            and (not p.is_sealed_ground)
            and (p.col, p.row) in map_data.tiles
            and map_data.tiles[(p.col, p.row)].on_route
        )
        high_used = sum(1 for p in placed_tuple if p.is_high)
        sealed_used = sum(1 for p in placed_tuple if p.is_sealed_ground)
        return PlacementSummary(
            placed=placed_tuple,
            route_coverage_ratio=len(covered_route) / float(total_route),
            total_ground_block=total_block,
            healer_covered_blockers=len(healed_blockers),
            high_ground_used=high_used,
            sealed_ground_used=sealed_used,
            air_coverage_ratio=len(covered_fly) / float(total_fly),
        )


def _build_route_lengths(poly: tuple[tuple[float, float], ...]) -> tuple[list[float], float]:
    cum = [0.0]
    for i in range(len(poly) - 1):
        cum.append(cum[-1] + math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]))
    return cum, cum[-1]


def _sample_pos(poly: tuple[tuple[float, float], ...], cum: list[float], dist: float) -> tuple[float, float]:
    if dist <= 0.0:
        return poly[0]
    if dist >= cum[-1]:
        return poly[-1]
    for i in range(len(cum) - 1):
        if dist <= cum[i + 1]:
            seg = max(1e-6, cum[i + 1] - cum[i])
            t = (dist - cum[i]) / seg
            x = poly[i][0] + (poly[i + 1][0] - poly[i][0]) * t
            y = poly[i][1] + (poly[i + 1][1] - poly[i][1]) * t
            return x, y
    return poly[-1]


def simulate_wave_combat(
    map_data: MapData,
    placements: tuple[PlacedUnit, ...],
    spawns: tuple[EnemySpawn, ...],
    *,
    team_atk_mult: float = 1.0,
    team_hp_mult: float = 1.0,
    team_aspd_add: float = 0.0,
    kjerag_layers: int = 0,
    summon_snow_giant: bool = False,
    chill_wind_interval: float = 0.0,
    sargon_layers: int = 0,
    sargon_stage: int = 0,
    sargon_6_mode: str = "quicksand",
    band_sargon_6: bool = False,
    kazimierz_layers: int = 0,
    kazimierz_stage: int = 0,
    kazimierz_bench_reserves: tuple[CombatUnitSpec, ...] | list[CombatUnitSpec] = (),
    leithanien_layers: int = 0,
    leithanien_stage: int = 0,
    aegir_layers: int = 0,
    aegir_stage: int = 0,
    yan_layers: int = 0,
    yan_stage: int = 0,
    siracusa_layers: int = 0,
    siracusa_stage: int = 0,
    band_siracusa_6: bool = False,
    iberia_layers: int = 0,
    iberia_stage: int = 0,
    arcane_layers: int = 0,
    arcane_stage: int = 0,
    unyielding_stage: int = 0,
    raid_active: bool = False,
    rng_seed: int | None = None,
    dt: float = 0.5,
    max_time: float = 165.0,
) -> CombatResult:
    """
    V3/V6.6/V7 高保真网格物理战斗仿真器：
      - 地面怪沿官方 ground routes（绕过 H / S / X）；飞行怪沿空中直飞路径无视阻挡与地面特殊格；
      - 地面干员禁上高台 H；高台 H 与封锁地面 S 免受近战伤害；
      - 严格判定对空（仅 anti_air=True 干员可打飞行怪）与多目标职业分支攻击/治疗；
      - 精确执行官方 4 种特殊地形效果：infection（活性源石）、speedup（蓝箭头）、mire（沼泽）、hide（隐匿格）；
      - 100% 还原【谢拉格】【萨尔贡】【卡西米尔】【莱塔尼亚】官方全链路物理战斗机制：
        * 【卡西米尔】3人每次有干员部署+20%攻（至多+(50+1×层数)%）；6人地面卡西米尔击倒离场召唤整备区最右侧卡西米尔且开技能/部署后30s内附带65%真伤；
        * 【莱塔尼亚】3人攻+(30+1×层数)%且击倒敌人召唤『一个小节』(上限10)；6人(30+0.1×层数)%升级『一个乐部』(在场使莱塔尼亚干员攻速+20，上限20，我方干员被击倒额外召唤小节)！
    """
    n_placed = len(placements)
    if not spawns:
        zeros_p = (0,) * n_placed
        return CombatResult(
            leaks=0,
            hp_damage=0,
            killed=0,
            total_enemies=0,
            operator_deaths=0,
            duration_sec=0.0,
            flying_leaks=0,
            ranged_deaths=0,
            total_freezes=0,
            snow_giant_spawned=summon_snow_giant,
            snow_giant_shatters=0,
            unit_freeze_witness=zeros_p,
            unit_skill_casts=zeros_p,
            unit_stun_witness=zeros_p,
            unit_redeploys=zeros_p,
            sargon_peak_aspd=0.0,
            quicksand_spawned=False,
            quicksand_tiles_count=0,
            quicksand_binds=0,
            sargon_skill_casts=0,
            front_sp_restored=0.0,
            unit_kill_witness=zeros_p,
            kazimierz_deploys=n_placed,
            unit_elem_burst_witness=zeros_p,
            surviving_allies=n_placed,
            unit_direct_kills=zeros_p,
            siracusa_kills=0,
        )

    sim_rng = random.Random(
        rng_seed
        if rng_seed is not None
        else (
            len(spawns) * 131
            + n_placed * 17
            + kjerag_layers
            + (sargon_layers * 7 if sargon_stage > 0 else 0)
            + (kazimierz_layers * 11 if kazimierz_stage > 0 else 0)
            + (leithanien_layers * 13 if leithanien_stage > 0 else 0)
        )
    )
    kjerag_eff_lay = max(0, min(999, int(kjerag_layers)))
    kjerag_cold_mult = 1.35 + 0.01 * kjerag_eff_lay
    base_sargon_lay = max(0, min(999, int(sargon_layers)))
    live_sargon_lay = base_sargon_lay
    use_band_sargon_6 = bool(band_sargon_6 or (sargon_6_mode == "band_sargon"))
    kaz_eff_lay = max(0, min(999, int(kazimierz_layers)))
    kaz_atk_cap = 0.50 + 0.01 * kaz_eff_lay
    lei_eff_lay = max(0, min(999, int(leithanien_layers)))
    lei_summon_cap = LEITHANIEN_SUMMON_CAP_6 if leithanien_stage >= 2 else (LEITHANIEN_SUMMON_CAP_3 if leithanien_stage >= 1 else 0)
    lei_yuebu_prob = min(1.0, 0.30 + 0.001 * lei_eff_lay) if leithanien_stage >= 2 else 0.0
    live_aegir_lay = max(0, min(999, int(aegir_layers)))
    aegir_devour_count: int = 0
    aegir_devour_layers: int = 0
    aegir_revives_used: int = 0
    aegir_revived_ops: set[int] = set()
    aegir_knockdown_tiers: list[int] = []
    ally_knockdowns_total: int = 0
    ally_deploy_witness_counts: list[int] = [0] * n_placed
    aegir_sp_restored: float = 0.0
    yan_eff_lay = max(0, min(999, int(yan_layers)))
    yan_recov_mult = (1.0 + min(30.0, 0.80 + 0.015 * yan_eff_lay)) if yan_stage >= 2 else 1.0
    sira_eff_lay = max(0, min(999, int(siracusa_layers)))
    sira_status_dur = max(1.0, SIRACUSA_6_BAND_DUR_BASE + SIRACUSA_6_BAND_DUR_PER_STACK * sira_eff_lay)
    sira_true_dps = SIRACUSA_6_BAND_TRUE_BASE + SIRACUSA_6_BAND_TRUE_PER_STACK * sira_eff_lay
    sira_stealth_dur = 32.0 + 0.4 * sira_eff_lay
    sira_fear_window = sira_stealth_dur + 10.0
    sira_stealth_true_dmg = 5000.0 + 50.0 * sira_eff_lay
    kjerag_wind_cold_dur = 20.0 + 0.1 * kjerag_eff_lay
    iberia_eff_lay = max(0, min(999, int(iberia_layers)))
    iberia_dot_ratio = (0.11 + 0.0006 * iberia_eff_lay) * (2.0 if iberia_stage >= 2 else 1.0)
    elem_burst_witness_counts: list[int] = [0] * n_placed
    yan_elem_bursts: int = 0
    siracusa_true_aoe_dmg: float = 0.0
    iberia_bounces: int = 0
    arcane_eff_lay = max(0, min(999, int(arcane_layers)))
    arcane_res_floor = max(-100.0, -(30.0 + 0.05 * arcane_eff_lay)) if arcane_stage >= 2 else 0.0
    direct_kill_counts: list[int] = [0] * n_placed
    siracusa_kills: int = 0
    pending_aegir_revives: list[int] = []

    upper_cum, upper_total = _build_route_lengths(map_data.upper_route)
    lower_cum, lower_total = _build_route_lengths(map_data.lower_route)
    ufly_cum, ufly_total = _build_route_lengths(map_data.upper_fly_route)
    lfly_cum, lfly_total = _build_route_lengths(map_data.lower_fly_route)
    special_map = map_data.special_terrain_map

    ops: list[list[Any]] = []
    ground_cell_to_op: dict[tuple[int, int], int] = {}
    reveal_cells: set[tuple[int, int]] = set()
    witness_indices: list[int] = []
    stun_witness_indices: list[int] = []
    freeze_witness_counts: list[int] = [0] * n_placed
    skill_cast_counts: list[int] = [0] * n_placed
    stun_witness_counts: list[int] = [0] * n_placed
    redeploy_counts: list[int] = [0] * n_placed
    kill_witness_counts: list[int] = [0] * n_placed
    sargon_aspd_expiries: list[float] = []
    cur_sargon_aspd: float = 0.0
    sargon_peak_aspd: float = 0.0
    sargon_skill_casts: int = 0
    quicksand_tiles: dict[tuple[int, int], float] = {}  # (col, row) -> next_5s_pulse_time
    quicksand_tiles_count: int = 0
    quicksand_binds: int = 0
    front_sp_restored: float = 0.0
    titi_vigor_bonus: float = max((p_u.unit.sargon_vigor_aspd for p_u in placements), default=0.0)
    aura_ops: list[tuple[frozenset[tuple[int, int]], float, float, float, float, float, int]] = []

    # 卡西米尔动态部署计数 & 整备区从左到右队列（最右侧索引为 -1）
    kaz_total_deploys: int = n_placed
    cur_kaz_atk_bonus: float = min(kaz_atk_cap, KAZIMIERZ_DEPLOY_ATK_STEP * kaz_total_deploys) if kazimierz_stage >= 1 else 0.0
    kazimierz_peak_atk_bonus: float = cur_kaz_atk_bonus
    kazimierz_bench_summons: int = 0
    kazimierz_true_dmg_total: float = 0.0
    nearl_summon_events: list[tuple[int, str]] = []
    bench_deploy_counter: dict[str, int] = {}
    kaz_bench_pool: list[list[Any]] = [[bs, 0.0] for bs in kazimierz_bench_reserves]

    # 莱塔尼亚动态召唤物队列：[0:is_yuebu, 1:x, 2:y, 3:col, 4:row, 5:max_hp, 6:hp, 7:atk, 8:def, 9:res, 10:atk_cd, 11:max_block, 12:used_block, 13:atk_cnt, 14:sid]
    lei_summons: list[list[Any]] = []
    next_lei_sid: int = 1
    leithanien_xiaojie_spawned: int = 0
    leithanien_yuebu_spawned: int = 0
    leithanien_peak_summons: int = 0
    leithanien_peak_aspd: float = 0.0
    cur_lei_aspd: float = 0.0
    drum_sp_restored: float = 0.0

    for p in placements:
        u = p.unit
        if p.is_high and u.is_melee and not (u.place_on_ranged or u.name in PLACE_ON_RANGED_MELEE_OPS):
            raise ValueError(f"卫戍协议规则禁止地面干员 {u.name} 放置在高台格（H）上")
        sp_t = p.special_terrain or special_map.get((p.col, p.row), "")
        max_hp = max(100.0, u.hp * team_hp_mult)
        raw_panel_atk = max(20.0, u.atk * team_atk_mult)
        eff_atk = max(20.0, raw_panel_atk * u.skill_factor)
        if sp_t == "infection":
            eff_atk *= INFECTION_ATK
            raw_panel_atk *= INFECTION_ATK

        # 明日方舟攻速严格加算：基础攻速 + 团队攻速 + 红地板(+20) / 蓝箭头(+25) - 沼泽(每层-5)，最终钳制在 [20, 600]
        base_aspd_val = u.aspd + team_aspd_add
        if sp_t == "infection":
            base_aspd_val += INFECTION_ASPD_ADD
        elif sp_t == "speedup":
            base_aspd_val += SPEEDUP_ASPD_ADD
        eff_iv = max(0.05, float(u.interval))
        eff_block = 0 if (p.is_high or p.is_sealed_ground) else max(0, u.block)
        sk_cells = (
            p.skill_attack_cells
            if p.skill_attack_cells
            else (compute_attack_cells(p.col, p.row, u.skill_range_offsets, p.facing) if u.skill_range_offsets else p.attack_cells)
        )

        idx = len(ops)
        if u.reveals_invis:
            reveal_cells.update(p.attack_cells)
        if u.witness_freeze:
            witness_indices.append(idx)
        if u.witness_stun_8adj:
            stun_witness_indices.append(idx)
        if (
            u.aura_def_mult < 0.999
            or u.aura_res_sub > 0.0
            or u.aura_fragile_base > 0.0
            or u.aura_fragile_chilled > 0.0
            or u.aura_fragile_frozen > 0.0
        ):
            aura_ops.append((
                p.attack_cells,
                u.aura_def_mult,
                u.aura_res_sub,
                u.aura_fragile_base,
                u.aura_fragile_chilled,
                u.aura_fragile_frozen,
                idx,
            ))

        ops.append([
            p.col + 0.5,       # 0: x
            p.row + 0.5,       # 1: y
            p.col,             # 2: col
            p.row,             # 3: row
            p.is_high,         # 4: is_high
            max_hp,            # 5: max_hp
            max_hp,            # 6: hp
            eff_atk,           # 7: atk (with skill_factor)
            u.defense,         # 8: def
            u.res,             # 9: res
            eff_iv,            # 10: base_interval
            eff_block,         # 11: max_block (dynamic during skill e.g. 森蚺 +2)
            u.is_healer,       # 12: is_healer
            u.is_arts,         # 13: is_arts
            u.regen_flat,      # 14: regen_flat
            u.no_heal,         # 15: no_heal
            0.0,               # 16: atk_cd
            0.0,               # 17: redeploy_timer
            p.attack_cells,    # 18: attack_cells
            0,                 # 19: used_block
            u.anti_air,        # 20: anti_air
            max(1, u.max_targets),  # 21: max_targets
            sp_t,              # 22: special_terrain
            1 if sp_t == "mire" else 0,  # 23: mire_stacks
            0.0,               # 24: mire_timer
            u.def_ignore_ratio,   # 25: def_ignore_ratio
            u.res_ignore_ratio,   # 26: res_ignore_ratio
            u.extra_arts_ratio,   # 27: extra_arts_ratio
            u.dmg_taken_mult,     # 28: dmg_taken_mult
            max(1.0, u.redeploy_sec),  # 29: redeploy_sec
            u.reveals_invis,      # 30: reveals_invis
            u.weakness_damage,    # 31: weakness_damage
            not u.is_melee,       # 32: is_ranged
            base_aspd_val,        # 33: base_aspd
            u,                    # 34: CombatUnitSpec ref (read-only)
            raw_panel_atk,        # 35: raw_panel_atk (for periodic skill burst)
            u.periodic_skill_init_cd if u.periodic_skill_iv > 0.0 else 9999.0,  # 36: periodic_skill_cd
            u.snowfield_iv if u.snowfield_iv > 0.0 else 9999.0,  # 37: snowfield_cd
            False,                # 38: cheat_death_used (圣聆初雪仅一次致命伤免死)
            0.0,                  # 39: self_freeze_timer (圣聆初雪免死自冻4s)
            0.0,                  # 40: skill_active_timer (萨尔贡等持续型技能剩余秒数)
            p.facing,             # 41: facing (莎草身前回技力等朝向检索)
            0.0,                  # 42: op_stun_timer (森蚺技能结束自晕5s等干员眩晕剩余秒数)
            0,                    # 43: sargon_stacked_this_wave (艾丝黛尔/泡泡/鸿雪本波已叠萨尔贡层数)
            sk_cells,             # 44: skill_attack_cells
            eff_block,            # 45: base_max_block
            (not p.is_high) and (not p.is_sealed_ground),  # 46: can_block_ground
            0.0,                  # 47: deploy_time
            u.deploy_shields,     # 48: shields
            0.0,                  # 49: raid_idle_timer
            0,                    # 50: cherny_hit_stacks
            0.0,                  # 51: barrier_timer
            1.0,                  # 52: barrier_dmg_mult
            0.0,                  # 53: aegir_aspd_buff (深巡周围4格30s攻速)
            0.0,                  # 54: aegir_aspd_timer
            0.0,                  # 55: aegir_atk_pct_buff (乌尔比安周围4格30s攻%)
            0.0,                  # 56: aegir_atk_timer
            -999.0,               # 57: last_skill_cast_time (6卡西米尔技能后30s真伤窗口)
            0,                    # 58: yan_dagger_stacks (炎国短刀开技能叠攻，上限10层)
            False,                # 59: sturdy_used (坚固维式重锤首次致命伤免死)
            0.0,                  # 60: sturdy_timer (坚固维式重锤8秒锁血计时)
            0.0,                  # 61: siracusa_suit_adj_aspd (来自左右邻格叙拉古正装的攻速加成)
            0.0,                  # 62: devour_atk_final (阿戈尔吞噬继承基础攻，最终加算不吃%ATK)
            0,                    # 63: deploy_gen (部署代次，用于取消已被击倒/复活干员的剩余吞噬标记)
            0.0,                  # 64: skillful_bonus_aspd (灵巧周围4/8格满额攻速光环)
            0.0,                  # 65: sira_ab_next_t (裁度6叙拉古异常施加 0.2s CD 下次可触发时间)
            0.0,                  # 66: vic_share_timer (洛洛6维开启技能后周围8格装备共享剩余秒数)
            0.0,                  # 67: vic_recv_atk_pct (接收自邻格维多利亚共享装备的 %ATK)
            0.0,                  # 68: vic_recv_aspd (接收自邻格维多利亚共享装备的 +ASPD)
            0.0,                  # 69: vic_recv_extra_arts (接收自邻格维多利亚共享装备的额外法伤比例)
            0.0,                  # 70: vic_recv_extra_true (接收自邻格维多利亚共享装备的额外真伤比例)
            0.0,                  # 71: vic_recv_crit_prob (接收自邻格维多利亚共享装备的暴击概率)
            0.0,                  # 72: vic_recv_lifesteal (接收自邻格维多利亚共享装备的吸血比例)
        ])
        if (not p.is_high) and (not p.is_sealed_ground) and (eff_block > 0 or u.skill_extra_block > 0 or u.deploy_extra_block > 0):
            ground_cell_to_op[(p.col, p.row)] = idx
            if u.deploy_extra_block > 0 and u.deploy_extra_block_dur > 0.0:
                ops[idx][11] = eff_block + u.deploy_extra_block

    # ── 6 谢拉格终极大招：召唤可自主行动的【雪山巨人】（全程巨人形态：自主移动 + 远程法术溅射 Arts，不解除敌人冻结！）──
    giant_idx = -1
    giant_poly = map_data.upper_route
    giant_cum = upper_cum
    giant_route_len = upper_total
    giant_dist = max(0.8, min(giant_route_len * 0.42, giant_route_len - 1.5))
    snow_giant_shatters = 0
    wind_cd = chill_wind_interval if chill_wind_interval > 0.0 else 99999.0

    if summon_snow_giant:
        # 出生在己方前排汇合路径点（优先选未被干员占用的中前段路径格）
        gx, gy = _sample_pos(giant_poly, giant_cum, giant_dist)
        for rt in map_data.ground_route_tiles:
            if (rt.col, rt.row) not in ground_cell_to_op and 1.5 <= rt.dist_to_blue <= 5.5:
                gx, gy = rt.col + 0.5, rt.row + 0.5
                best_d = 1e9
                for si, (px, py) in enumerate(giant_poly):
                    dd = (px - gx) ** 2 + (py - gy) ** 2
                    if dd < best_d:
                        best_d = dd
                        giant_dist = giant_cum[min(si, len(giant_cum) - 1)]
                break
        g_col, g_row = int(math.floor(gx)), int(math.floor(gy))
        # 2.8.01 (V3_1_1) 官方解包『不眠雪山』(enemy_9024_acsgnt)：HP 33000*(1+2%*层数), ATK 1500*(1.5+1%*层数), DEF 600, RES 30, 阻挡 5
        g_hp = max(33000.0, 33000.0 * (1.0 + 0.02 * kjerag_eff_lay) * team_hp_mult)
        g_atk = max(1500.0, 1500.0 * (1.5 + 0.01 * kjerag_eff_lay) * team_atk_mult)
        g_def = 600.0
        g_dummy_spec = CombatUnitSpec(
            name="不眠雪山",
            tier=6,
            elite=True,
            is_melee=True,
            is_healer=False,
            is_arts=True,
            atk=g_atk,
            hp=g_hp,
            defense=g_def,
            res=30.0,
            interval=1.7,
            aspd=100.0,
            block=5,
            skill_factor=1.0,
            regen_flat=g_hp * 0.025,
            no_heal=False,
            range_id="giant",
            range_offsets=(),
            priority_score=100.0,
            anti_air=True,
            max_targets=1,
            res_ignore_ratio=0.0,
            is_kjerag=True,
        )
        giant_idx = len(ops)
        ops.append([
            gx,                # 0: x
            gy,                # 1: y
            g_col,             # 2: col
            g_row,             # 3: row
            False,             # 4: is_high
            g_hp,              # 5: max_hp
            g_hp,              # 6: hp
            g_atk,             # 7: atk
            g_def,             # 8: def
            30.0,              # 9: res
            1.7,               # 10: base_interval
            0,                 # 11: max_block (全程巨人形态：0阻挡自主游走远程法术溅射)
            False,             # 12: is_healer
            True,              # 13: is_arts (法术溅射伤害，吃奥术与冻结减法抗联动！)
            g_hp * 0.025,      # 14: regen_flat
            False,             # 15: no_heal
            0.0,               # 16: atk_cd
            0.0,               # 17: redeploy_timer
            frozenset(),       # 18: attack_cells (雪山巨人按欧氏半径动态索敌)
            0,                 # 19: used_block
            True,              # 20: anti_air
            1,                 # 21: max_targets
            "",                # 22: special_terrain
            0,                 # 23: mire_stacks
            0.0,               # 24: mire_timer
            0.0,               # 25: def_ignore_ratio
            0.0,               # 26: res_ignore_ratio（3奥术减抗由 _calc_eff_res 统一结算，不再跨干员串台 team_res_ignore）
            0.0,               # 27: extra_arts_ratio
            0.82,              # 28: dmg_taken_mult
            22.0,              # 29: redeploy_sec
            False,             # 30: reveals_invis
            False,             # 31: weakness_damage
            False,             # 32: is_ranged (召唤物阵亡绝不计入干员/远程阵亡)
            100.0 + team_aspd_add,  # 33: base_aspd
            g_dummy_spec,      # 34: spec
            g_atk,             # 35: raw_panel_atk
            9999.0,            # 36
            9999.0,            # 37
            False,             # 38
            0.0,               # 39
            0.0,               # 40
            "right",           # 41
            0.0,               # 42
            0,                 # 43
            frozenset(),       # 44
            0,                 # 45
            False,             # 46
            0.0,               # 47
            0,                 # 48
            0.0,               # 49
            0,                 # 50
            0.0,               # 51
            1.0,               # 52
            0.0,               # 53
            0.0,               # 54
            0.0,               # 55
            0.0,               # 56
            -999.0,            # 57
            0,                 # 58
            False,             # 59
            0.0,               # 60
            0.0,               # 61
            0.0,               # 62
            0,                 # 63
            0.0,               # 64
            0.0,               # 65
            0.0,               # 66
            0.0,               # 67
            0.0,               # 68
            0.0,               # 69
            0.0,               # 70
            0.0,               # 71
            0.0,               # 72
        ])

    # 活跃敌人：[0:tmpl, 1:poly, 2:cum, 3:total_len, 4:dist, 5:x, 6:y, 7:hp, 8:atk_cd,
    #  9:blocked_by, 10:infected, 11:mire_stacks, 12:mire_timer, 13:tile_sp,
    #  14:chill_timer, 15:freeze_timer, 16:first_hit_mask, 17:invis_stripped, 18:snow_slow_timer,
    #  19:bind_timer(束缚), 20:stun_timer(眩晕/沉睡), 21:decel_slow_timer(凝滞停顿), 22:lei_blocked_sid(莱塔尼亚召唤物阻挡ID)]
    active_enemies: list[list[Any]] = []
    spawn_cursor = 0
    n_spawns = len(spawns)
    leaks = 0
    flying_leaks = 0
    hp_damage = 0
    killed = 0
    boss_total = sum(1 for sp_i in spawns if sp_i.enemy.is_boss)
    boss_hp_total = float(sum(sp_i.enemy.hp for sp_i in spawns if sp_i.enemy.is_boss))
    boss_killed = 0
    boss_leaks = 0
    boss_hp_remaining = 0.0
    op_deaths = 0
    ranged_deaths = 0
    total_freezes = 0
    t = 0.0

    def _record_deploy() -> None:
        nonlocal kaz_total_deploys, cur_kaz_atk_bonus, kazimierz_peak_atk_bonus
        kaz_total_deploys += 1
        if kazimierz_stage >= 1:
            cur_kaz_atk_bonus = min(kaz_atk_cap, KAZIMIERZ_DEPLOY_ATK_STEP * kaz_total_deploys)
            if cur_kaz_atk_bonus > kazimierz_peak_atk_bonus:
                kazimierz_peak_atk_bonus = cur_kaz_atk_bonus

    def _notify_unit_death_drum(dc: int, dr: int) -> None:
        """『莱塔尼亚小鼓』：携带者攻击范围内每次有单位（敌/友/召唤物）被击倒时回复 2/4 技力。"""
        nonlocal drum_sp_restored
        for oi_d, op_d in enumerate(ops):
            if oi_d == giant_idx or op_d[17] > 0.0:
                continue
            sp_gain = op_d[34].leithanien_drum_sp
            if sp_gain > 0.0 and op_d[36] < 9000.0:
                d_cells = op_d[44] if (op_d[40] > 0.0 and op_d[44]) else op_d[18]
                if (dc, dr) in d_cells:
                    op_d[36] = max(0.0, op_d[36] - sp_gain)
                    drum_sp_restored += sp_gain

    def _spawn_lei_summon(sx: float, sy: float) -> None:
        """3/6 莱塔尼亚：在击倒点附近召唤『一个小节』或 (30+0.1*层数)% 升级『一个乐部』（受上限 10/20 约束）。"""
        nonlocal next_lei_sid, leithanien_xiaojie_spawned, leithanien_yuebu_spawned, leithanien_peak_summons
        if lei_summon_cap <= 0 or len(lei_summons) >= lei_summon_cap:
            return
        sc = max(0, min(BOARD_COLS - 1, int(math.floor(sx))))
        sr = max(0, min(BOARD_ROWS - 1, int(math.floor(sy))))
        st_tile = map_data.tiles.get((sc, sr))
        if st_tile is None or st_tile.is_high:
            if map_data.ground_route_tiles:
                near_t = min(
                    map_data.ground_route_tiles,
                    key=lambda rt: (rt.col + 0.5 - sx) ** 2 + (rt.row + 0.5 - sy) ** 2,
                )
                sc, sr = near_t.col, near_t.row
                sx, sy = sc + 0.5, sr + 0.5
        is_yb = (leithanien_stage >= 2) and (sim_rng.random() < lei_yuebu_prob)
        lei_atk_mult = (1.0 + 0.30 + 0.01 * lei_eff_lay) * team_atk_mult
        if is_yb:
            s_hp = YUEBU_HP * team_hp_mult
            s_atk = YUEBU_ATK * lei_atk_mult
            s_def = YUEBU_DEF
            s_res = YUEBU_RES
            s_blk = 2
            leithanien_yuebu_spawned += 1
        else:
            s_hp = XIAOJIE_HP * team_hp_mult
            s_atk = XIAOJIE_ATK * lei_atk_mult
            s_def = 0.0
            s_res = 0.0
            s_blk = 1
            leithanien_xiaojie_spawned += 1
        sid = next_lei_sid
        next_lei_sid += 1
        lei_summons.append([
            is_yb,      # 0: is_yuebu
            sx,         # 1: x
            sy,         # 2: y
            sc,         # 3: col
            sr,         # 4: row
            s_hp,       # 5: max_hp
            s_hp,       # 6: hp
            s_atk,      # 7: atk
            s_def,      # 8: def
            s_res,      # 9: res
            0.5,        # 10: atk_cd
            s_blk,      # 11: max_block
            0,          # 12: used_block
            0,          # 13: atk_cnt (乐部每第4击2连击)
            sid,        # 14: unique summon id
        ])
        if len(lei_summons) > leithanien_peak_summons:
            leithanien_peak_summons = len(lei_summons)

    def _on_enemy_killed(en_k: list[Any], killer_idx: int = -1) -> None:
        nonlocal killed, boss_killed, siracusa_kills
        if en_k[7] <= -1e8:
            return
        en_k[7] = -1e9
        killed += 1
        if 0 <= killer_idx < n_placed and killer_idx != giant_idx:
            u_kill_src: CombatUnitSpec = ops[killer_idx][34]
            if u_kill_src is orig_slot_specs[killer_idx]:
                direct_kill_counts[killer_idx] += 1
            if u_kill_src.is_siracusa or ("叙拉古" in u_kill_src.unit_covs):
                siracusa_kills += 1
        if en_k[0].is_boss:
            boss_killed += 1
        if en_k[9] >= 0:
            ops[en_k[9]][19] = max(0, ops[en_k[9]][19] - 1)
            en_k[9] = -1
        if en_k[22] >= 0:
            bsid = en_k[22]
            en_k[22] = -1
            for ls_b in lei_summons:
                if ls_b[14] == bsid:
                    ls_b[12] = max(0, ls_b[12] - 1)
                    break
        ec_k, er_k = int(math.floor(en_k[5])), int(math.floor(en_k[6]))
        for oi_w, op_w in enumerate(ops):
            if oi_w == giant_idx or op_w[17] > 0.0:
                continue
            w_cells = op_w[44] if (op_w[40] > 0.0 and op_w[44]) else op_w[18]
            if (ec_k, er_k) in w_cells:
                u_w: CombatUnitSpec = op_w[34]
                if oi_w < n_placed and u_w.witness_kill_in_range and (u_w is orig_slot_specs[oi_w]):
                    kill_witness_counts[oi_w] += 1
                if u_w.kill_reduce_redeploy_sec > 0.0:
                    red_s = u_w.kill_reduce_redeploy_sec
                    for op_r in ops:
                        if op_r[17] > 0.0 and (op_r[2], op_r[3]) in w_cells:
                            op_r[17] = max(0.0, op_r[17] - red_s)
                    for b_ent in kaz_bench_pool:
                        if b_ent[1] > 0.0:
                            b_ent[1] = max(0.0, b_ent[1] - red_s)
            # 艾丽妮官方作战能力：周围 12 格（曼哈顿距离 <= 2 且非自身，或含自身 13 格范围）每有敌人被击倒自身回复 3/6 点技力！
            if op_w[34].irene_kill_sp_12 > 0.0 and (abs(ec_k - op_w[2]) + abs(er_k - op_w[3]) <= 2):
                if op_w[36] < 9000.0:
                    op_w[36] = max(0.0, op_w[36] - op_w[34].irene_kill_sp_12)
        _notify_unit_death_drum(ec_k, er_k)
        if leithanien_stage >= 1:
            _spawn_lei_summon(en_k[5], en_k[6])

    orig_slot_specs: list[CombatUnitSpec] = [p.unit for p in placements]
    mizuki_indices: list[int] = []

    def _rebuild_static_op_indices() -> None:
        """战前及 6 卡西米尔替补换入后统一重建光环/见证/水月索引表，杜绝陈旧槽位引发除零崩溃或误归属！"""
        witness_indices.clear()
        stun_witness_indices.clear()
        aura_ops.clear()
        mizuki_indices.clear()
        for oi_idx in range(n_placed):
            op_cur = ops[oi_idx]
            u_cur: CombatUnitSpec = op_cur[34]
            if u_cur.witness_freeze:
                witness_indices.append(oi_idx)
            if u_cur.witness_stun_8adj:
                stun_witness_indices.append(oi_idx)
            if u_cur.aegir_slow_aura_div > 0:
                mizuki_indices.append(oi_idx)
            if (
                u_cur.aura_def_mult < 0.999
                or u_cur.aura_res_sub > 0.0
                or u_cur.aura_fragile_base > 0.0
                or u_cur.aura_fragile_chilled > 0.0
                or u_cur.aura_fragile_frozen > 0.0
            ):
                aura_ops.append((
                    op_cur[18],
                    u_cur.aura_def_mult,
                    u_cur.aura_res_sub,
                    u_cur.aura_fragile_base,
                    u_cur.aura_fragile_chilled,
                    u_cur.aura_fragile_frozen,
                    oi_idx,
                ))

    def _op_live_atks(
        op_o: list[Any],
        band_sarg_pct: float = 0.0,
        zy_dyn_pct: float = 0.0,
        *,
        force_skill_active: bool = False,
    ) -> tuple[float, float]:
        """计算干员当前实时面板攻与普攻攻：动态 %ATK（3卡/6萨策略/真言/炎国短刀/乌尔比安光环）统一在基础攻加算区合并，绝不外乘，也不掺入最终伤害乘区！"""
        u_o: CombatUnitSpec = op_o[34]
        dyn_atk_pct = band_sarg_pct + zy_dyn_pct
        if kazimierz_stage >= 1 and u_o.is_kazimierz and cur_kaz_atk_bonus > 0.0:
            dyn_atk_pct += cur_kaz_atk_bonus
        if op_o[58] > 0 and u_o.yan_dagger_per_cast > 0.0:
            dyn_atk_pct += op_o[58] * u_o.yan_dagger_per_cast
        if op_o[56] > 0.0 and op_o[55] > 0.0:
            dyn_atk_pct += op_o[55]
        if op_o[67] > 0.0:
            dyn_atk_pct += op_o[67]
        dyn_add_p = 0.0
        if dyn_atk_pct > 0.0:
            base_p = (u_o.kaz_base_atk if u_o.kaz_base_atk > 0.0 else op_o[35]) * team_atk_mult
            if op_o[22] == "infection":
                base_p *= INFECTION_ATK
            dyn_add_p = base_p * dyn_atk_pct
        sk_active = force_skill_active or (op_o[40] > 0.0)
        sk_m = u_o.skill_atk_mult if sk_active else 1.0
        if op_o[50] > 0 and sk_active:
            sk_m *= (1.0 + op_o[50] * (0.24 if u_o.elite else 0.20))
        dep_atk_m = (
            u_o.deploy_atk_mult
            if (u_o.deploy_atk_mult > 1.0 and u_o.deploy_atk_dur > 0.0 and (t - op_o[47]) <= u_o.deploy_atk_dur)
            else 1.0
        )
        panel_a = (op_o[35] + dyn_add_p) * sk_m * dep_atk_m + op_o[62]
        hit_a = (op_o[7] + dyn_add_p * u_o.skill_factor) * sk_m * dep_atk_m + op_o[62] * u_o.skill_factor
        return panel_a, hit_a

    def _op_flag_dmg_mult(op_o: list[Any], u_o: CombatUnitSpec) -> float:
        """卡西米尔竞技旗（官方：部署后 15s 内造成的伤害提升至 135%/160%，随后衰减；仅作用于最终伤害，绝不放大面板/治疗/附伤）。"""
        if u_o.kaz_flag_dmg_mult <= 1.0:
            return 1.0
        el_f = max(0.0, t - op_o[47])
        decay_f = 1.0 if el_f <= 15.0 else max(0.0, 1.0 - (el_f - 15.0) / 15.0)
        return 1.0 + (u_o.kaz_flag_dmg_mult - 1.0) * decay_f

    def _enemy_cond_dmg_mult(op_o: list[Any], u_o: CombatUnitSpec, en_obj: list[Any], ec_i: int, er_i: int) -> float:
        """汇总扣防/扣抗后的最终伤害乘区：3维多利亚/协防/异客 dmg_deal_mult × 竞技旗 × 驱逐者异常增伤 × 精准狙击镜距离增伤 × 瓶装烈性反应元素爆发增伤。"""
        m = u_o.dmg_deal_mult * _op_flag_dmg_mult(op_o, u_o)
        if u_o.control_dmg_mult > 1.0:
            if (
                en_obj[15] > 0.0
                or en_obj[19] > 0.0
                or en_obj[20] > 0.0
                or en_obj[27] > 0
                or en_obj[39] > 0.0
            ):
                m *= u_o.control_dmg_mult
        if u_o.distant_dmg_mult > 1.0 and (abs(ec_i - op_o[2]) + abs(er_i - op_o[3])) >= 3:
            m *= u_o.distant_dmg_mult
        if u_o.elem_burst_dmg_mult > 1.0:
            if en_obj[36] > 0.0 or en_obj[37] > 0.0 or en_obj[38] > 0.0 or any(c_e > 0.0 for c_e in en_obj[34]):
                m *= u_o.elem_burst_dmg_mult
        return m

    def _refresh_skillful_aura() -> None:
        """官方【灵巧】光环：<40 层周围 4 格（含自身）满额 +(10+L)，>=40 层扩至周围 8 格（含自身）满额。"""
        for oi_r in range(n_placed):
            ops[oi_r][64] = 0.0
        sources = [
            (ops[i][2], ops[i][3], ops[i][34].skillful_aura_aspd, ops[i][34].skillful_aura_wide)
            for i in range(n_placed)
            if ops[i][17] <= 0.0 and ops[i][34].skillful_aura_aspd > 0.0
        ]
        if not sources:
            return
        for oi_r in range(n_placed):
            op_r = ops[oi_r]
            if op_r[17] > 0.0:
                continue
            rc, rr = op_r[2], op_r[3]
            best_v = 0.0
            for sc, sr, sv, wide in sources:
                if wide:
                    ok = max(abs(rc - sc), abs(rr - sr)) <= 1
                else:
                    ok = (abs(rc - sc) + abs(rr - sr)) <= 1
                if ok and sv > best_v:
                    best_v = sv
            op_r[64] = best_v

    def _refresh_victoria_share() -> None:
        """官方洛洛『自发制造』6【维多利亚】：开启技能后周围 8 格（不含自身）友军共享该维多利亚干员穿戴装备效果，持续 min(200, 30+0.1*L) 秒。"""
        for oi_v in range(n_placed):
            op_v = ops[oi_v]
            op_v[67] = 0.0
            op_v[68] = 0.0
            op_v[69] = 0.0
            op_v[70] = 0.0
            op_v[71] = 0.0
            op_v[72] = 0.0
        share_sources = [
            (i, ops[i][2], ops[i][3], ops[i][34])
            for i in range(n_placed)
            if ops[i][17] <= 0.0 and ops[i][66] > 0.0
        ]
        if not share_sources:
            return
        for oi_v in range(n_placed):
            op_v = ops[oi_v]
            if op_v[17] > 0.0:
                continue
            rc, rr = op_v[2], op_v[3]
            atk_s = 0.0
            aspd_s = 0.0
            arts_s = 0.0
            true_s = 0.0
            crit_miss = 1.0
            life_s = 0.0
            for si, sc, sr, su in share_sources:
                if si == oi_v:
                    continue
                if max(abs(rc - sc), abs(rr - sr)) <= 1:
                    atk_s += su.victoria_share_atk_pct
                    aspd_s += su.victoria_share_aspd
                    arts_s += su.victoria_share_extra_arts
                    true_s += su.victoria_share_extra_true
                    if su.victoria_share_crit_prob > 0.0:
                        crit_miss *= (1.0 - su.victoria_share_crit_prob)
                    life_s += su.victoria_share_lifesteal
            op_v[67] = atk_s
            op_v[68] = aspd_s
            op_v[69] = arts_s
            op_v[70] = true_s
            op_v[71] = 1.0 - crit_miss
            op_v[72] = life_s

    def _calc_eff_res(base_res: float, r_sub: float, arcane_acc: float, res_ignore_pct: float) -> float:
        """官方法抗结算（核实 buff_template_data.json）：3 奥术为普通 ADDITION 减抗（累计减抗量至多 -100），最终生效法抗严格遵循 MAGIC_RESISTANCE 默认区间 [0, 100]，绝不降为负数反向增伤！"""
        raw_r = float(base_res) - float(r_sub) + float(arcane_acc)
        if raw_r <= 0.0:
            return 0.0
        if res_ignore_pct > 0.0:
            raw_r *= (1.0 - float(res_ignore_pct))
        return max(0.0, min(100.0, raw_r))

    def _apply_arcane_res_shred(en_t: list[Any]) -> None:
        """官方 3【奥术】：敌人每次受到非元素伤害累计法抗减益 -1，减抗量上限 max(-100, -(30+0.05*L))（最终有效法抗仍由 _calc_eff_res 钳位在 >=0）。"""
        if arcane_stage >= 2 and en_t[7] > 0.0 and en_t[35] > arcane_res_floor:
            en_t[35] = max(arcane_res_floor, en_t[35] - 1.0)

    def _swap_in_bench_unit(oi_s: int, op_s: list[Any], res_u: CombatUnitSpec) -> None:
        """6 卡西米尔 / 历阵锐枪芬 / 耀骑士临光：将整备区最右侧替补干员无缝召唤到该格入场战斗（不改变盟约激活状态）。"""
        sp_s = op_s[22]
        c_s, r_s, f_s = op_s[2], op_s[3], op_s[41]
        is_h_s = op_s[4]
        can_blk_s = op_s[46]
        m_hp = max(100.0, res_u.hp * team_hp_mult)
        r_atk = max(20.0, res_u.atk * team_atk_mult)
        e_atk = max(20.0, r_atk * res_u.skill_factor)
        if sp_s == "infection":
            e_atk *= INFECTION_ATK
            r_atk *= INFECTION_ATK
        b_aspd = res_u.aspd + team_aspd_add
        if sp_s == "infection":
            b_aspd += INFECTION_ASPD_ADD
        elif sp_s == "speedup":
            b_aspd += SPEEDUP_ASPD_ADD
        e_blk = 0 if not can_blk_s else max(0, res_u.block)
        a_cells = compute_attack_cells(c_s, r_s, res_u.range_offsets, f_s)
        s_cells = compute_attack_cells(c_s, r_s, res_u.skill_range_offsets, f_s) if res_u.skill_range_offsets else a_cells
        op_s[5] = m_hp
        op_s[6] = m_hp
        op_s[7] = e_atk
        op_s[8] = res_u.defense
        op_s[9] = res_u.res
        op_s[10] = max(0.05, float(res_u.interval))
        op_s[11] = e_blk + (res_u.deploy_extra_block if (can_blk_s and res_u.deploy_extra_block_dur > 0.0) else 0)
        op_s[12] = res_u.is_healer
        op_s[13] = res_u.is_arts
        op_s[14] = res_u.regen_flat
        op_s[15] = res_u.no_heal
        op_s[16] = 0.0
        op_s[17] = 0.0
        op_s[18] = a_cells
        op_s[19] = 0
        op_s[20] = res_u.anti_air
        op_s[21] = max(1, res_u.max_targets)
        op_s[23] = 1 if sp_s == "mire" else 0
        op_s[24] = 0.0
        op_s[25] = res_u.def_ignore_ratio
        op_s[26] = res_u.res_ignore_ratio
        op_s[27] = res_u.extra_arts_ratio
        op_s[28] = res_u.dmg_taken_mult
        op_s[29] = max(1.0, res_u.redeploy_sec)
        op_s[30] = res_u.reveals_invis
        op_s[31] = res_u.weakness_damage
        op_s[32] = not res_u.is_melee
        op_s[33] = b_aspd
        op_s[34] = res_u
        op_s[35] = r_atk
        op_s[36] = res_u.periodic_skill_init_cd if res_u.periodic_skill_iv > 0.0 else 9999.0
        op_s[37] = res_u.snowfield_iv if res_u.snowfield_iv > 0.0 else 9999.0
        op_s[38] = False
        op_s[39] = 0.0
        op_s[40] = 0.0
        op_s[42] = 0.0
        op_s[43] = 0
        op_s[44] = s_cells
        op_s[45] = e_blk
        op_s[47] = t
        op_s[48] = res_u.deploy_shields
        op_s[49] = 0.0
        op_s[50] = 0
        op_s[51] = 0.0
        op_s[52] = 1.0
        op_s[53] = 0.0
        op_s[54] = 0.0
        op_s[55] = 0.0
        op_s[56] = 0.0
        op_s[57] = -999.0
        op_s[58] = 0
        op_s[59] = False
        op_s[60] = 0.0
        op_s[62] = 0.0
        op_s[63] += 1
        op_s[64] = 0.0
        op_s[65] = 0.0
        op_s[66] = 0.0
        op_s[67] = 0.0
        op_s[68] = 0.0
        op_s[69] = 0.0
        op_s[70] = 0.0
        op_s[71] = 0.0
        op_s[72] = 0.0
        if can_blk_s and (e_blk > 0 or res_u.skill_extra_block > 0 or res_u.deploy_extra_block > 0):
            ground_cell_to_op[(c_s, r_s)] = oi_s
        elif ground_cell_to_op.get((c_s, r_s)) == oi_s:
            ground_cell_to_op.pop((c_s, r_s), None)
        _rebuild_static_op_indices()
        _refresh_victoria_share()

    def _on_op_deployed(oi_dep: int, *, is_initial: bool = False) -> None:
        """统一结算干员部署/复活触发的阿戈尔空间联动（深巡周围4格+攻速30s、乌尔比安周围4格+攻%30s、浊心斯卡蒂攻击范围部署叠层）。"""
        if oi_dep < 0 or oi_dep >= len(ops) or oi_dep == giant_idx:
            return
        op_d = ops[oi_dep]
        u_d: CombatUnitSpec = op_d[34]
        dc_d, dr_d = op_d[2], op_d[3]
        if live_aegir_lay > 0:
            if u_d.aegir_deploy_aspd_div > 0:
                aspd_gain = float(live_aegir_lay // u_d.aegir_deploy_aspd_div)
                if aspd_gain > 0.0:
                    for ally_i, ally_o in enumerate(ops):
                        if ally_i == giant_idx or ally_o[17] > 0.0:
                            continue
                        if abs(ally_o[2] - dc_d) + abs(ally_o[3] - dr_d) <= 1:
                            ally_o[53] = max(ally_o[53], aspd_gain)
                            ally_o[54] = max(ally_o[54], 30.0)
            if u_d.aegir_deploy_atk_div > 0:
                atk_gain = (live_aegir_lay // u_d.aegir_deploy_atk_div) * 0.01
                if atk_gain > 0.0:
                    for ally_i, ally_o in enumerate(ops):
                        if ally_i == giant_idx or ally_o[17] > 0.0:
                            continue
                        if abs(ally_o[2] - dc_d) + abs(ally_o[3] - dr_d) <= 1:
                            ally_o[55] = max(ally_o[55], atk_gain)
                            ally_o[56] = max(ally_o[56], 30.0)
        for oi_sk in range(n_placed):
            op_sk = ops[oi_sk]
            if op_sk[17] > 0.0 or not op_sk[34].witness_aegir_deploy_in_range:
                continue
            if (dc_d, dr_d) in op_sk[18]:
                ally_deploy_witness_counts[oi_sk] += 1

    def _execute_aegir_6_revive(oi_rv: int) -> None:
        """执行官方 6【阿戈尔】满血复活（清空异常、增加部署代次、触发再部署联动）。"""
        nonlocal aegir_revives_used
        op_rv = ops[oi_rv]
        u_rv: CombatUnitSpec = op_rv[34]
        aegir_revives_used += 1
        aegir_revived_ops.add(oi_rv)
        for e2 in active_enemies:
            if e2[9] == oi_rv:
                e2[9] = -1
        op_rv[19] = 0
        op_rv[6] = op_rv[5]
        op_rv[17] = 0.0
        op_rv[23] = 0
        op_rv[24] = 0.0
        op_rv[39] = 0.0
        op_rv[40] = 0.0
        op_rv[42] = 0.0
        op_rv[47] = t
        op_rv[48] = u_rv.deploy_shields
        op_rv[50] = 0
        op_rv[63] += 1
        op_rv[11] = op_rv[45] + (u_rv.deploy_extra_block if (op_rv[46] and u_rv.deploy_extra_block_dur > 0.0) else 0)
        op_rv[36] = u_rv.periodic_skill_init_cd if u_rv.periodic_skill_iv > 0.0 else 9999.0
        if u_rv is orig_slot_specs[oi_rv]:
            redeploy_counts[oi_rv] += 1
        _record_deploy()
        _on_op_deployed(oi_rv)
        _refresh_skillful_aura()

    def _handle_op_knockdown(
        oi_k: int,
        *,
        from_devour: bool = False,
        killer_idx: int = -1,
        defer_aegir_revive: bool = False,
    ) -> None:
        """统一结算干员被击倒事件（对齐 V3_1_1：吞噬击杀归属 killer、死亡回调先于 6 阿戈尔复活、开局吞噬延后批处理复活、3 不屈地面倒下全队 +5 SP）。"""
        nonlocal op_deaths, ranged_deaths, kazimierz_bench_summons
        nonlocal aegir_revives_used, ally_knockdowns_total, aegir_sp_restored
        op_k = ops[oi_k]
        u_k: CombatUnitSpec = op_k[34]
        if (not from_devour) and op_k[40] > 0.0 and u_k.skill_unkillable:
            op_k[6] = 1.0
            return
        if (not from_devour) and op_k[60] > 0.0:
            op_k[6] = 1.0
            return
        if (not from_devour) and u_k.victoria_sturdy_dur > 0.0 and not op_k[59]:
            op_k[59] = True
            op_k[60] = u_k.victoria_sturdy_dur
            op_k[6] = 1.0
            return
        if u_k.cheat_death_freeze_dur > 0.0 and not op_k[38]:
            op_k[38] = True
            op_k[6] = op_k[5]
            op_k[39] = 4.0
            for en_cd in active_enemies:
                ec_cd, er_cd = int(math.floor(en_cd[5])), int(math.floor(en_cd[6]))
                if (ec_cd, er_cd) in op_k[18]:
                    _inflict_cold(en_cd, u_k.cheat_death_freeze_dur, 2, ec_cd, er_cd)
            return

        if oi_k != giant_idx:
            ally_knockdowns_total += 1
            if 0 <= killer_idx < n_placed and killer_idx != giant_idx:
                if ops[killer_idx][34] is orig_slot_specs[killer_idx]:
                    direct_kill_counts[killer_idx] += 1
            if u_k.is_aegir:
                aegir_knockdown_tiers.append(u_k.tier)
            if u_k.aegir_death_sp_8adj > 0.0:
                sp_a = u_k.aegir_death_sp_8adj
                for ai_s, ally_s in enumerate(ops):
                    if ai_s == oi_k or ai_s == giant_idx or ally_s[17] > 0.0:
                        continue
                    if ally_s[34].is_aegir and max(abs(ally_s[2] - op_k[2]), abs(ally_s[3] - op_k[3])) <= 1:
                        if ally_s[36] < 9000.0:
                            ally_s[36] = max(0.0, ally_s[36] - sp_a)
                        aegir_sp_restored += sp_a
            # 官方 3【不屈】：地面干员被击倒时，全队在场干员回复 5 点技力
            if unyielding_stage >= 2 and (not op_k[4]) and u_k.is_melee:
                for ai_u, ally_u in enumerate(ops):
                    if ai_u != oi_k and ai_u != giant_idx and ally_u[17] <= 0.0 and ally_u[36] < 9000.0:
                        ally_u[36] = max(0.0, ally_u[36] - 5.0)
            # 真击倒死亡回调（莱塔尼亚小鼓 / 6 莱塔尼亚死亡召唤）在 6 阿戈尔复活前正常触发
            _notify_unit_death_drum(op_k[2], op_k[3])
            if leithanien_stage >= 2:
                _spawn_lei_summon(op_k[0], op_k[1])

        can_aegir_revive = (
            aegir_stage >= 2
            and u_k.is_aegir
            and oi_k < n_placed
            and oi_k not in aegir_revived_ops
            and aegir_revives_used < 3
        )
        # 非开局吞噬期间：6【阿戈尔】前 3 名首次被击倒时立刻满血复活
        if can_aegir_revive and (not defer_aegir_revive):
            _execute_aegir_6_revive(oi_k)
            return

        for e2 in active_enemies:
            if e2[9] == oi_k:
                e2[9] = -1
        op_k[19] = 0
        op_k[40] = 0.0
        op_k[42] = 0.0
        op_k[50] = 0

        if oi_k != giant_idx:
            op_deaths += 1
            if op_k[32] or op_k[4]:
                ranged_deaths += 1

        if u_k.death_bench_cd_reduce_ratio > 0.0 and kaz_bench_pool:
            keep_r = max(0.0, 1.0 - u_k.death_bench_cd_reduce_ratio)
            for b_ent in kaz_bench_pool:
                b_ent[1] *= keep_r

        # 【不屈】盟约：地面干员被击倒时 min(1.0, 0.18+0.004*层数) 概率立刻重新部署（开局吞噬窗口内先于 6 阿戈尔批处理扫描）
        if (not op_k[4]) and u_k.unyielding_revive_prob > 0.0 and sim_rng.random() < u_k.unyielding_revive_prob:
            op_k[6] = op_k[5]
            op_k[17] = 0.0
            op_k[63] += 1
            op_k[11] = op_k[45] + (u_k.deploy_extra_block if (op_k[46] and u_k.deploy_extra_block_dur > 0.0) else 0)
            op_k[47] = t
            op_k[48] = u_k.deploy_shields
            op_k[36] = u_k.periodic_skill_init_cd if u_k.periodic_skill_iv > 0.0 else 9999.0
            if oi_k < n_placed and (u_k is orig_slot_specs[oi_k]):
                redeploy_counts[oi_k] += 1
            _record_deploy()
            _on_op_deployed(oi_k)
            _refresh_skillful_aura()
            _refresh_victoria_share()
            return

        if can_aegir_revive and defer_aegir_revive and (oi_k not in pending_aegir_revives):
            pending_aegir_revives.append(oi_k)

        # 6 卡西米尔 / 历阵锐枪芬 / 耀骑士临光：离场并召唤整备区最右侧匹配的干员加入战斗！
        summon_mode = ""
        if u_k.summon_kaz_on_death:
            summon_mode = u_k.summon_kaz_on_death
        elif kazimierz_stage >= 2 and u_k.is_kazimierz and (not op_k[4]) and u_k.is_melee:
            summon_mode = "kaz"

        if summon_mode and kaz_bench_pool:
            picked_bi = -1
            for bi in range(len(kaz_bench_pool) - 1, -1, -1):
                b_spec, b_cd = kaz_bench_pool[bi]
                if b_cd > 1e-9:
                    continue
                is_kaz_b = b_spec.is_kazimierz or ("卡西米尔" in b_spec.unit_covs)
                is_raid_b = b_spec.is_raid_unit or ("突袭" in b_spec.unit_covs)
                if summon_mode == "kaz_raid":
                    if is_kaz_b or is_raid_b:
                        picked_bi = bi
                        break
                elif is_kaz_b:
                    picked_bi = bi
                    break
            if picked_bi >= 0:
                res_spec = kaz_bench_pool.pop(picked_bi)[0]
                kaz_bench_pool.insert(0, [u_k, op_k[29]])
                _swap_in_bench_unit(oi_k, op_k, res_spec)
                kazimierz_bench_summons += 1
                bench_deploy_counter[res_spec.name] = bench_deploy_counter.get(res_spec.name, 0) + 1
                if u_k.summon_kaz_on_death == "kaz_raid" and (u_k is orig_slot_specs[oi_k]):
                    nearl_summon_events.append((oi_k, res_spec.name))
                _record_deploy()
                _on_op_deployed(oi_k)
                return

        op_k[6] = 0.0
        op_k[17] = op_k[29]
        op_k[11] = op_k[45]
        op_k[63] += 1
        if op_k[66] > 0.0:
            op_k[66] = 0.0
        _refresh_skillful_aura()
        _refresh_victoria_share()

    def _notify_stun_around8(c_i: int, r_i: int) -> None:
        """周围八格有敌人或干员陷入沉睡或眩晕时，触发在场佩佩的叠层计数。"""
        for w_idx in stun_witness_indices:
            w_op = ops[w_idx]
            if w_op[17] <= 0.0 and max(abs(c_i - w_op[2]), abs(r_i - w_op[3])) <= 1:
                if w_op[34] is orig_slot_specs[w_idx]:
                    stun_witness_counts[w_idx] += 1

    def _inflict_cold(en_obj: list[Any], dur: float, layers_add: int, ec_i: int, er_i: int) -> None:
        nonlocal total_freezes
        if layers_add <= 0 or dur <= 0.0 or en_obj[7] <= 0.0:
            return
        if en_obj[15] > 0.0:
            # 已处于冻结状态：小幅续期，不重复计为「新进入冻结」
            en_obj[15] = max(en_obj[15], dur * 0.5)
            return
        if layers_add >= 2 or en_obj[14] > 0.0:
            # 寒冷期间再次叠加寒冷（或直接两层寒冷） -> 升级为【冻结】！
            en_obj[15] = max(dur, en_obj[14])
            en_obj[14] = 0.0
            total_freezes += 1
            for w_idx in witness_indices:
                w_op = ops[w_idx]
                if w_op[17] <= 0.0 and (ec_i, er_i) in w_op[18]:
                    if w_op[34] is orig_slot_specs[w_idx]:
                        freeze_witness_counts[w_idx] += 1
                    w_sp = w_op[34].witness_freeze_sp
                    if w_sp > 0.0 and w_op[36] < 9000.0:
                        w_op[36] = max(0.0, w_op[36] - w_sp)
        else:
            en_obj[14] = max(en_obj[14], dur)

    def _inflict_stun(en_obj: list[Any], dur: float, ec_i: int, er_i: int) -> None:
        if dur <= 0.0 or en_obj[7] <= 0.0:
            return
        newly_stunned = en_obj[20] <= 0.0
        en_obj[20] = max(en_obj[20], dur)
        if newly_stunned:
            _notify_stun_around8(ec_i, er_i)

    def _apply_elem_damage(
        en_obj: list[Any],
        elem_amt: float,
        ec_i: int,
        er_i: int,
        *,
        elem_kind: int = 0,
    ) -> None:
        """
        官方 V3_1_1 五独立元素槽结算（0:灼燃 7000+减20抗 / 1:神经 6000+麻痹 / 2:侵蚀 5000+减120防 / 3:凋亡 15s×800/s / 4:爆裂 7000）。
        elem_kind < 0 时（6 炎随机元素）按等概率 20% 落入 5 种独立元素槽之一。
        """
        nonlocal yan_elem_bursts
        if elem_amt <= 0.0 or en_obj[7] <= 0.0:
            return
        slot = sim_rng.randrange(_YAN_ELEM_SLOT_COUNT) if elem_kind < 0 else (elem_kind % _YAN_ELEM_SLOT_COUNT)
        pools = en_obj[33]
        cds = en_obj[34]
        if cds[slot] > 0.0:
            return
        pools[slot] += elem_amt
        en_obj[25] = pools[0]
        burst_th = 2000.0 if en_obj[0].is_boss else 1000.0
        if pools[slot] >= burst_th:
            pools[slot] = 0.0
            cds[slot] = 10.0 / max(1.0, yan_recov_mult)
            en_obj[25] = pools[0]
            en_obj[26] = cds[0]
            inst_dmg = _YAN_ELEM_INSTANT_DMG[slot]
            if inst_dmg > 0.0:
                en_obj[7] -= inst_dmg
            if slot == 0:
                en_obj[36] = max(en_obj[36], 10.0)
            elif slot == 1:
                _inflict_stun(en_obj, 1.0, ec_i, er_i)
                en_obj[39] = max(en_obj[39], 3.0)
            elif slot == 2:
                en_obj[37] = max(en_obj[37], 10.0)
            elif slot == 3:
                en_obj[38] = max(en_obj[38], 15.0)
            yan_elem_bursts += 1
            for w_idx in range(n_placed):
                w_op = ops[w_idx]
                if w_op[17] > 0.0:
                    continue
                w_u: CombatUnitSpec = w_op[34]
                if w_u is not orig_slot_specs[w_idx]:
                    continue
                if w_u.witness_elem_burst_mode == "adj8":
                    if max(abs(ec_i - w_op[2]), abs(er_i - w_op[3])) <= 1:
                        elem_burst_witness_counts[w_idx] += 1
                elif w_u.witness_elem_burst_mode == "range":
                    w_cells = w_op[44] if (w_op[40] > 0.0 and w_op[44]) else w_op[18]
                    if (ec_i, er_i) in w_cells:
                        elem_burst_witness_counts[w_idx] += 1

    def _on_skill_cast(oi_cast: int, op_cast: list[Any], u_cast: CombatUnitSpec) -> None:
        nonlocal cur_sargon_aspd, sargon_peak_aspd, sargon_skill_casts, quicksand_tiles_count, live_sargon_lay, front_sp_restored
        op_cast[57] = t
        if u_cast.yan_dagger_per_cast > 0.0 and op_cast[58] < 10:
            op_cast[58] += 1
        if u_cast.victoria_share_dur > 0.0:
            op_cast[66] = max(op_cast[66], u_cast.victoria_share_dur)
            _refresh_victoria_share()
        if oi_cast < n_placed and (u_cast is orig_slot_specs[oi_cast]):
            skill_cast_counts[oi_cast] += 1
        if u_cast.periodic_skill_dur > 0.0:
            op_cast[40] = u_cast.periodic_skill_dur
            if u_cast.skill_extra_block > 0 and op_cast[46]:
                op_cast[11] = op_cast[45] + u_cast.skill_extra_block
        if u_cast.heal_self_on_skill_ratio > 0.0:
            op_cast[6] = min(op_cast[5], op_cast[6] + op_cast[5] * u_cast.heal_self_on_skill_ratio)
        if u_cast.front_ally_sp_on_skill > 0.0:
            fc_col, fc_row = front_cell_of(op_cast[2], op_cast[3], op_cast[41])
            for ally_idx, ally_op in enumerate(ops):
                if ally_idx != giant_idx and ally_op[17] <= 0.0 and ally_op[2] == fc_col and ally_op[3] == fc_row:
                    front_sp_restored += u_cast.front_ally_sp_on_skill
                    if ally_op[36] < 9000.0:
                        ally_op[36] = max(0.0, ally_op[36] - u_cast.front_ally_sp_on_skill)
                    break

        # 艾丝黛尔 / 泡泡 / 鸿雪：每次开启技能实时叠加场内萨尔贡层数（驱动真言加攻、3萨持续时间与6萨流沙实时成长）
        if sargon_stage >= 1 and u_cast.sargon_stack_on_cast > 0 and u_cast.sargon_stack_cap > op_cast[43]:
            gained_now = min(u_cast.sargon_stack_on_cast, u_cast.sargon_stack_cap - op_cast[43])
            op_cast[43] += gained_now
            live_sargon_lay = min(999, live_sargon_lay + gained_now)

        if u_cast.is_sargon:
            sargon_skill_casts += 1
            if sargon_stage >= 1:
                dur_s = 5.0 + 0.22 * live_sargon_lay
                sargon_aspd_expiries.append(t + dur_s)
                cur_sargon_aspd = min(SARGON_ASPD_CAP, SARGON_ASPD_PER_CAST * sum(1 for ex_t in sargon_aspd_expiries if ex_t > t + 1e-9))
                if cur_sargon_aspd > sargon_peak_aspd:
                    sargon_peak_aspd = cur_sargon_aspd
            if sargon_stage >= 2 and (not use_band_sargon_6):
                # 官方 6 萨尔贡（娜仁图亚策略 band_sargon 会用限时 +12% 攻替换流沙，不共存！）：每次开技能制造 1 格流沙地面
                cand_qcs: list[tuple[tuple[int, int, int, int, float, int, int], tuple[int, int]]] = []
                for qc in op_cast[44]:
                    if qc in quicksand_tiles:
                        continue
                    qt = map_data.tiles.get(qc)
                    if qt is None or qt.is_high:
                        continue
                    en_on_qc = sum(
                        1
                        for en_q in active_enemies
                        if en_q[7] > 0.0 and (not en_q[0].flying) and int(math.floor(en_q[5])) == qc[0] and int(math.floor(en_q[6])) == qc[1]
                    )
                    prio_key = (
                        1 if qt.on_route else 0,
                        en_on_qc,
                        1 if qc in ground_cell_to_op else 0,
                        qt.route_hits,
                        -qt.dist_to_blue,
                        -qc[0],
                        -qc[1],
                    )
                    cand_qcs.append((prio_key, qc))
                if cand_qcs:
                    best_qc = max(cand_qcs, key=lambda item: item[0])[1]
                    quicksand_tiles[best_qc] = t + QUICKSAND_PULSE_IV
                    quicksand_tiles_count += 1

    def _enemy_debuffs(ec_i: int, er_i: int, en_obj: list[Any]) -> tuple[float, float, float]:
        """汇总初雪/鸿雪降防减抗与灵知寒霜脆弱光环。"""
        d_mult = 1.0
        r_sub = (FREEZE_RES_SUB if en_obj[15] > 0.0 else 0.0) + (20.0 if en_obj[36] > 0.0 else 0.0)
        frag_bonus = 0.0
        if aura_ops:
            is_frz = en_obj[15] > 0.0
            is_chl = (not is_frz) and (en_obj[14] > 0.0)
            for a_cells, a_dm, a_rs, a_fb, a_fc, a_ff, a_idx in aura_ops:
                if ops[a_idx][17] <= 0.0 and (ec_i, er_i) in a_cells:
                    d_mult *= a_dm
                    r_sub += a_rs
                    if is_frz and a_ff > 0.0:
                        frag_bonus += a_ff
                    elif is_chl and a_fc > 0.0:
                        frag_bonus += a_fc
                    else:
                        frag_bonus += a_fb
        return d_mult, r_sub, 1.0 + frag_bonus

    # ── 战斗开始(t=0.0)：结算开局部署联动（深巡/乌尔比安周围4格光环、浊心斯卡蒂范围内人数、叙拉古正装左右邻格攻速）+ 3/6【阿戈尔】真实空间吞噬！──
    for oi_init in range(n_placed):
        op_suit = ops[oi_init]
        adj_aspd = op_suit[34].siracusa_suit_adj_aspd
        if adj_aspd > 0.0:
            sc_s, sr_s, sf_s = op_suit[2], op_suit[3], op_suit[41]
            lr_cells = ((sc_s, sr_s - 1), (sc_s, sr_s + 1)) if sf_s in ("left", "right") else ((sc_s - 1, sr_s), (sc_s + 1, sr_s))
            for ai_s, ally_s in enumerate(ops):
                if ai_s != oi_init and ai_s != giant_idx and (ally_s[2], ally_s[3]) in lr_cells:
                    ally_s[61] += adj_aspd
        _on_op_deployed(oi_init, is_initial=True)

    if aegir_stage >= 1 and n_placed >= 2:
        # 官方 V3_1_1 两阶段 BFS 吞噬 + 阶段三延后批处理 6 核复活（对齐 server/sim/content/bonds/core.js:385-520）：
        #   ① BFS 链式标记：按 (row, col, oi) 顺序，经已标记【阿戈尔】链式传递，跳过已标记与互吞环 (marked_by[t] 含 m)；
        #      继承基础攻击力为「最终加算」(op[62], 不吃 %ATK/技能倍率) 与基础阻挡数；
        #   ② 物理流失结算：5000 点受防衰减、无视护盾与免伤倍率；目标首次击倒即取消剩余未结算标记；layered 去重每人仅加 1 次等阶层数；
        #      击杀归属记在标记来源 m 上（供安哲拉精准计数）；
        #   ③ 6 核 3 次免费复活延后至全部吞噬 pass 结束后，按 (row, col, oi) 扫描仍倒地的阿戈尔执行。
        tile_to_op: dict[tuple[int, int], int] = {
            (ops[i][2], ops[i][3]): i for i in range(n_placed) if ops[i][17] <= 0.0
        }
        aegir_eaters = sorted(
            (i for i in range(n_placed) if ops[i][34].is_aegir and ops[i][17] <= 0.0),
            key=lambda i: (ops[i][3], ops[i][2], i),
        )
        marked_by: dict[int, set[int]] = {}
        marks: list[tuple[int, int]] = []
        for m_i in aegir_eaters:
            mine: list[int] = []
            seen: set[int] = {m_i}
            queue: list[int] = [m_i]
            guard = 0
            while queue and guard < 64:
                guard += 1
                cur_x = queue.pop(0)
                fc_x = front_cell_of(ops[cur_x][2], ops[cur_x][3], ops[cur_x][41])
                t_i = tile_to_op.get(fc_x)
                if t_i is None or t_i in seen:
                    continue
                if m_i in marked_by.get(t_i, ()):
                    continue
                seen.add(t_i)
                mine.append(t_i)
                if ops[t_i][34].is_aegir:
                    queue.append(t_i)
            marked_by[m_i] = set(mine)
            if not mine:
                continue
            eater_op = ops[m_i]
            add_atk_final = 0.0
            add_blk = 0
            for t_i in mine:
                u_t: CombatUnitSpec = ops[t_i][34]
                add_atk_final += (u_t.aegir_base_atk if u_t.aegir_base_atk > 0.0 else u_t.atk)
                add_blk += (u_t.aegir_base_block if u_t.aegir_base_block > 0 else max(0, u_t.block))
                marks.append((m_i, t_i))
            if add_atk_final > 0.0:
                eater_op[62] += add_atk_final
            if add_blk > 0 and eater_op[46]:
                eater_op[45] += add_blk
                eater_op[11] += add_blk
                ground_cell_to_op[(eater_op[2], eater_op[3])] = m_i

        init_gen = {t_i: ops[t_i][63] for _, t_i in marks}
        layered_victims: set[int] = set()
        for m_i, vic_i in marks:
            vic_op = ops[vic_i]
            # 若目标在本轮 pass 中已被击倒（离场或被不屈等重新部署导致代次改变），取消其剩余吞噬标记
            if vic_op[17] > 0.0 or vic_op[63] != init_gen[vic_i]:
                continue
            u_vic: CombatUnitSpec = vic_op[34]
            # 官方 5000 点物理流失：受目标当前防御力衰减，无视护盾与承伤倍率
            dmg_dev = max(5000.0 * 0.05, 5000.0 - vic_op[8])
            vic_op[6] -= dmg_dev
            aegir_devour_count += 1
            if vic_i not in layered_victims:
                layered_victims.add(vic_i)
                aegir_devour_layers += u_vic.tier
                live_aegir_lay = min(999, live_aegir_lay + u_vic.tier)
            if vic_op[6] <= 0.0:
                _handle_op_knockdown(vic_i, from_devour=True, killer_idx=m_i, defer_aegir_revive=True)

        # 阶段三：全部吞噬 pass 结束后，按棋盘顺序 (row, col, oi) 批处理 6 核 3 次免费复活（仅复活仍倒地者）
        if pending_aegir_revives and aegir_stage >= 2:
            pending_aegir_revives.sort(key=lambda i: (ops[i][3], ops[i][2], i))
            for rv_i in pending_aegir_revives:
                if aegir_revives_used >= 3:
                    break
                if rv_i in aegir_revived_ops or ops[rv_i][17] <= 0.0:
                    continue
                _execute_aegir_6_revive(rv_i)
            pending_aegir_revives.clear()

    _refresh_skillful_aura()

    # 战前统一建立静态索引表（含水月、光环与见证干员，替补换入时自动重建）
    _rebuild_static_op_indices()

    while t <= max_time and (spawn_cursor < n_spawns or active_enemies):
        # 动态计算当前存活反隐干员的破隐覆盖格（反隐干员阵亡/换下期间不生效！）
        live_reveal_cells: set[tuple[int, int]] = set()
        for op_rv in ops:
            if op_rv[17] <= 0.0 and op_rv[30]:
                live_reveal_cells.update(op_rv[44] if (op_rv[40] > 0.0 and op_rv[44]) else op_rv[18])
        # 1. 刷出到点敌人（地面走 ground route，飞行走 fly route）
        while spawn_cursor < n_spawns and spawns[spawn_cursor].spawn_time <= t:
            sp = spawns[spawn_cursor]
            spawn_cursor += 1
            if sp.enemy.flying:
                if sp.gate == "upper":
                    poly, cum, tot = map_data.upper_fly_route, ufly_cum, ufly_total
                else:
                    poly, cum, tot = map_data.lower_fly_route, lfly_cum, lfly_total
            else:
                if sp.gate == "upper":
                    poly, cum, tot = map_data.upper_route, upper_cum, upper_total
                else:
                    poly, cum, tot = map_data.lower_route, lower_cum, lower_total
            sx, sy = poly[0]
            active_enemies.append([
                sp.enemy, poly, cum, tot, 0.0, sx, sy, sp.enemy.hp, 0.0, -1, False, 0, 0.0, "",
                0.0, 0.0, 0, False, 0.0, 0.0, 0.0, 0.0, -1, 0.0, 0.0,
                0.0, 0.0, 0, 0.0, 0, 0.0, 0.0, 0,
                [0.0] * _YAN_ELEM_SLOT_COUNT, [0.0] * _YAN_ELEM_SLOT_COUNT, 0.0, 0.0, 0.0, 0.0, 0.0,
            ])

        # 1a. 维护 3 萨尔贡动态技能攻速栈（每次开技能 +12，至多 +300，独立持续 5+0.22*层数 秒）
        if sargon_aspd_expiries:
            sargon_aspd_expiries = [ex_t for ex_t in sargon_aspd_expiries if ex_t > t + 1e-9]
        cur_sargon_aspd = min(SARGON_ASPD_CAP, SARGON_ASPD_PER_CAST * len(sargon_aspd_expiries))
        if cur_sargon_aspd > sargon_peak_aspd:
            sargon_peak_aspd = cur_sargon_aspd

        # 1a2. 推进卡西米尔整备区替补再部署冷却 & 莱塔尼亚召唤物（『一个小节』/『一个乐部』）攻速光环、生命流失、阻挡与法术攻击
        if kaz_bench_pool:
            for b_ent in kaz_bench_pool:
                if b_ent[1] > 0.0:
                    b_ent[1] = max(0.0, b_ent[1] - dt)

        cur_lei_aspd = 0.0
        if lei_summons:
            n_prev_ls = len(lei_summons)
            alive_summons: list[list[Any]] = []
            n_yuebu_alive = 0
            for ls in lei_summons[:n_prev_ls]:
                drain_r = YUEBU_DRAIN_PCT if ls[0] else XIAOJIE_DRAIN_PCT
                ls[6] -= ls[5] * drain_r * dt
                if ls[6] <= 0.0:
                    sid_dead = ls[14]
                    for en_rel in active_enemies:
                        if en_rel[22] == sid_dead:
                            en_rel[22] = -1
                    _notify_unit_death_drum(ls[3], ls[4])
                    continue
                if ls[0]:
                    n_yuebu_alive += 1
                if ls[10] > 0.0:
                    ls[10] -= dt
                # 未满阻挡时向附近地面敌人缓慢推进并阻挡（小节阻挡1、乐部阻挡2）
                if active_enemies:
                    if ls[12] == 0:
                        g_cands = [e_g for e_g in active_enemies if e_g[7] > 0.0 and not e_g[0].flying]
                        if g_cands:
                            near_g = min(g_cands, key=lambda e_g: (e_g[5] - ls[1]) ** 2 + (e_g[6] - ls[2]) ** 2)
                            dgx, dgy = near_g[5] - ls[1], near_g[6] - ls[2]
                            dg_dist = math.hypot(dgx, dgy)
                            if dg_dist > 0.45:
                                m_step = min((YUEBU_MOVE_SPD if ls[0] else XIAOJIE_MOVE_SPD) * dt, dg_dist - 0.35)
                                nx_s = max(0.25, min(BOARD_COLS - 0.25, ls[1] + (dgx / dg_dist) * m_step))
                                ny_s = max(0.25, min(BOARD_ROWS - 0.25, ls[2] + (dgy / dg_dist) * m_step))
                                nc_s, nr_s = int(math.floor(nx_s)), int(math.floor(ny_s))
                                nt_s = map_data.tiles.get((nc_s, nr_s))
                                if nt_s is not None and not nt_s.is_high:
                                    ls[1], ls[2], ls[3], ls[4] = nx_s, ny_s, nc_s, nr_s
                    if ls[12] < ls[11]:
                        for en_blk in active_enemies:
                            if ls[12] >= ls[11]:
                                break
                            if en_blk[7] > 0.0 and (not en_blk[0].flying) and en_blk[9] < 0 and en_blk[22] < 0:
                                if (en_blk[5] - ls[1]) ** 2 + (en_blk[6] - ls[2]) ** 2 <= 0.85 ** 2:
                                    en_blk[22] = ls[14]
                                    ls[12] += 1
                    # 召唤物攻击：一个小节近战法伤(1.25格)；一个乐部远程法伤(2.35格可对空，每3次攻击后第4次为2连击！)
                    if ls[10] <= 0.0:
                        rng2 = (2.35 ** 2) if ls[0] else (1.25 ** 2)
                        tgt_e = None
                        best_d2_s = rng2
                        for en_s in active_enemies:
                            if en_s[7] <= 0.0:
                                continue
                            if en_s[0].flying and not ls[0]:
                                continue
                            if en_s[22] == ls[14]:
                                tgt_e = en_s
                                break
                            # 召唤物远程索敌尊重未阻挡敌人的隐匿与实时反隐状态
                            if (
                                (not en_s[17])
                                and (en_s[0].invisible or en_s[13] == "hide")
                                and (en_s[9] < 0)
                                and (en_s[22] < 0)
                                and ((int(math.floor(en_s[5])), int(math.floor(en_s[6]))) not in live_reveal_cells)
                            ):
                                continue
                            d2_s = (en_s[5] - ls[1]) ** 2 + (en_s[6] - ls[2]) ** 2
                            if d2_s <= best_d2_s:
                                best_d2_s = d2_s
                                tgt_e = en_s
                        if tgt_e is not None:
                            ec_s, er_s = int(math.floor(tgt_e[5])), int(math.floor(tgt_e[6]))
                            _, r_s_l, frag_l = _enemy_debuffs(ec_s, er_s, tgt_e)
                            eff_res_l = _calc_eff_res(tgt_e[0].res, r_s_l, tgt_e[35], 0.0)
                            hits_l = 1
                            if ls[0]:
                                ls[13] += 1
                                if ls[13] % 4 == 0:
                                    hits_l = 2
                            dmg_l = max(ls[7] * 0.05, ls[7] * (1.0 - eff_res_l / 100.0)) * frag_l * hits_l
                            tgt_e[7] -= dmg_l
                            _apply_arcane_res_shred(tgt_e)
                            ls[10] = YUEBU_INTERVAL if ls[0] else XIAOJIE_INTERVAL
                            if tgt_e[7] <= 0.0:
                                _on_enemy_killed(tgt_e)
                alive_summons.append(ls)
            newly_spawned_ls = lei_summons[n_prev_ls:]
            n_yuebu_alive += sum(1 for ls_n in newly_spawned_ls if ls_n[0])
            lei_summons = alive_summons + newly_spawned_ls
            cur_lei_aspd = YUEBU_ASPD_BONUS * n_yuebu_alive
            if cur_lei_aspd > leithanien_peak_aspd:
                leithanien_peak_aspd = cur_lei_aspd

        # 1b. 不眠雪山（耶拉策略 6 谢拉格）自主游走 + 基础 6 谢拉格「每 25 秒战场寒风，寒冷 (20+0.1×层数) 秒」
        if chill_wind_interval > 0.0:
            wind_cd -= dt
            if wind_cd <= 0.0:
                wind_cd += chill_wind_interval
                for en_w in active_enemies:
                    if en_w[7] > 0.0:
                        _inflict_cold(en_w, kjerag_wind_cold_dur, 1, int(math.floor(en_w[5])), int(math.floor(en_w[6])))

        if giant_idx >= 0:
            gop = ops[giant_idx]
            if gop[17] <= 0.0 and active_enemies:
                # 巨人形态：沿地面自主向最前排敌人方向推进/回防巡逻
                lead_en = max(active_enemies, key=lambda e: e[4] / max(1.0, e[3]))
                tx, ty = lead_en[5], lead_en[6]
                dx_g, dy_g = tx - gop[0], ty - gop[1]
                dist_g = math.hypot(dx_g, dy_g)
                if dist_g > 1.8:
                    step_g = min(0.75 * dt, dist_g - 1.5)
                    nx = max(0.5, min(BOARD_COLS - 0.5, gop[0] + (dx_g / dist_g) * step_g))
                    ny = max(0.5, min(BOARD_ROWS - 0.5, gop[1] + (dy_g / dist_g) * step_g))
                    nc, nr = int(math.floor(nx)), int(math.floor(ny))
                    ntile = map_data.tiles.get((nc, nr))
                    if ntile is not None and not ntile.is_high:
                        gop[0], gop[1], gop[2], gop[3] = nx, ny, nc, nr

        # 2. 干员再部署倒计时、自回血、活性源石烧血、沼泽叠层与周期/持续技能冷却
        for oi, op in enumerate(ops):
            if op[17] > 0.0:
                op[17] -= dt
                if op[17] <= 0.0:
                    u_re: CombatUnitSpec = op[34]
                    op[17] = 0.0
                    op[6] = op[5]
                    op[11] = op[45] + (u_re.deploy_extra_block if (op[46] and u_re.deploy_extra_block_dur > 0.0) else 0)
                    op[19] = 0
                    op[23] = 1 if op[22] == "mire" else 0
                    op[24] = 0.0
                    op[39] = 0.0
                    op[40] = 0.0
                    op[42] = 0.0
                    op[47] = t
                    op[48] = u_re.deploy_shields
                    op[49] = 0.0
                    op[50] = 0
                    op[36] = u_re.periodic_skill_init_cd if u_re.periodic_skill_iv > 0.0 else 9999.0
                    if oi < n_placed:
                        redeploy_counts[oi] += 1
                    if oi != giant_idx:
                        _record_deploy()
                        _on_op_deployed(oi)
                        _refresh_skillful_aura()
                        _refresh_victoria_share()
            else:
                u_sp: CombatUnitSpec = op[34]
                if op[54] > 0.0:
                    op[54] = max(0.0, op[54] - dt)
                    if op[54] <= 1e-9:
                        op[54] = 0.0
                        op[53] = 0.0
                if op[56] > 0.0:
                    op[56] = max(0.0, op[56] - dt)
                    if op[56] <= 1e-9:
                        op[56] = 0.0
                        op[55] = 0.0
                if op[39] > 0.0:
                    op[39] = max(0.0, op[39] - dt)
                if op[42] > 0.0:
                    op[42] = max(0.0, op[42] - dt)
                if op[51] > 0.0:
                    op[51] = max(0.0, op[51] - dt)
                    if op[51] <= 1e-9:
                        op[51] = 0.0
                        op[52] = 1.0
                if op[60] > 0.0:
                    op[60] = max(0.0, op[60] - dt)
                if op[66] > 0.0:
                    op[66] = max(0.0, op[66] - dt)
                    if op[66] <= 1e-9:
                        op[66] = 0.0
                        _refresh_victoria_share()
                if op[40] > 0.0:
                    if u_sp.skill_self_regen_pct > 0.0:
                        op[6] = min(op[5], op[6] + op[5] * u_sp.skill_self_regen_pct * dt)
                    op[40] = max(0.0, op[40] - dt)
                    if op[40] <= 1e-9:
                        if u_sp.skill_end_aoe_mult > 0.0 and active_enemies:
                            # 车尔尼『曲惊四座』技能结束对周围所有敌人造成 170%/190% 攻击力法术伤害（吃受击叠层与3奥术减抗！）
                            end_panel_a, _ = _op_live_atks(op, force_skill_active=True)
                            end_raw = end_panel_a * u_sp.skill_end_aoe_mult
                            for en_ch in active_enemies:
                                if en_ch[7] > 0.0 and (en_ch[5] - op[0]) ** 2 + (en_ch[6] - op[1]) ** 2 <= 1.75 ** 2:
                                    ec_ch, er_ch = int(math.floor(en_ch[5])), int(math.floor(en_ch[6]))
                                    _, r_s_ch, frag_ch = _enemy_debuffs(ec_ch, er_ch, en_ch)
                                    eff_res_ign_ch = max(op[26], u_sp.paralyze_ignore_ratio) if en_ch[39] > 0.0 else op[26]
                                    eff_res_ch = _calc_eff_res(en_ch[0].res, r_s_ch, en_ch[35], eff_res_ign_ch)
                                    cond_m_ch = _enemy_cond_dmg_mult(op, u_sp, en_ch, ec_ch, er_ch)
                                    en_ch[7] -= max(end_raw * 0.05, end_raw * (1.0 - eff_res_ch / 100.0)) * cond_m_ch * frag_ch
                                    _apply_arcane_res_shred(en_ch)
                                    if en_ch[7] <= 0.0:
                                        _on_enemy_killed(en_ch, killer_idx=oi)
                        op[40] = 0.0
                        op[50] = 0
                        if u_sp.swift_sp_refund > 0.0 and u_sp.swift_sp_prob > 0.0 and op[36] < 9000.0:
                            if sim_rng.random() < u_sp.swift_sp_prob:
                                op[36] = max(0.0, op[36] - u_sp.swift_sp_refund)
                        op[11] = op[45]
                        if op[19] > op[11]:
                            released = 0
                            need_rel = op[19] - op[11]
                            for en_r in active_enemies:
                                if en_r[9] == oi:
                                    en_r[9] = -1
                                    released += 1
                                    if released >= need_rel:
                                        break
                            op[19] = op[11]
                        if u_sp.skill_end_self_stun > 0.0:
                            op[42] = u_sp.skill_end_self_stun
                            op[11] = 0
                            op[19] = 0
                            for en_st in active_enemies:
                                if en_st[9] == oi:
                                    en_st[9] = -1
                            _notify_stun_around8(op[2], op[3])
                elif op[42] <= 0.0:
                    exp_blk = op[45] + (
                        u_sp.deploy_extra_block
                        if (op[46] and u_sp.deploy_extra_block > 0 and (t - op[47]) < u_sp.deploy_extra_block_dur)
                        else 0
                    )
                    if op[11] != exp_blk:
                        op[11] = exp_blk
                        if op[19] > op[11]:
                            released_d = 0
                            need_rel_d = op[19] - op[11]
                            for en_rd in active_enemies:
                                if en_rd[9] == oi:
                                    en_rd[9] = -1
                                    released_d += 1
                                    if released_d >= need_rel_d:
                                        break
                            op[19] = op[11]

                # 【突袭】盟约真实在场自动再部署：10秒内范围内无敌且场上有地面敌人 -> 保留技力立即再部署（同步触发3卡+20%攻、6卡30s真伤与瑕光部署叠层！）
                if raid_active and u_sp.is_raid_unit and oi != giant_idx and active_enemies:
                    has_en_near = any(
                        e_rd[7] > 0.0 and (int(math.floor(e_rd[5])), int(math.floor(e_rd[6]))) in op[18]
                        for e_rd in active_enemies
                    )
                    if has_en_near:
                        op[49] = 0.0
                    else:
                        op[49] += dt
                        if op[49] >= 10.0 and any(e_rd[7] > 0.0 and not e_rd[0].flying for e_rd in active_enemies):
                            op[49] = 0.0
                            op[47] = t
                            op[48] = u_sp.deploy_shields
                            if oi < n_placed and (u_sp is orig_slot_specs[oi]):
                                redeploy_counts[oi] += 1
                            _record_deploy()
                            _on_op_deployed(oi)

                net_hp_ps = op[14] - (INFECTION_DPS if op[22] == "infection" else 0.0)
                if net_hp_ps != 0.0:
                    op[6] = min(op[5], op[6] + net_hp_ps * dt)
                    if op[6] <= 0.0:
                        _handle_op_knockdown(oi)
                        continue
                if op[22] == "mire" and op[23] < MIRE_MAX_STACKS:
                    op[24] += dt
                    if op[24] >= 1.0:
                        op[24] -= 1.0
                        op[23] = min(MIRE_MAX_STACKS, op[23] + 1)
                if op[16] > 0.0 and op[39] <= 0.0 and op[42] <= 0.0:
                    op[16] -= dt
                if (
                    op[36] < 9000.0
                    and op[39] <= 0.0
                    and op[42] <= 0.0
                    and (not u_sp.sp_on_attack)
                    and (not u_sp.sp_on_hit)
                    and (op[40] <= 0.0 or u_sp.skill_charges_during_dur)
                ):
                    if u_sp.duelist_sp_mode:
                        extra_ps = max(0.0, u_sp.periodic_skill_sp_rate - 1.0)
                        sp_gain_ps = (1.2 if op[19] > 0 else 0.0) + extra_ps
                    else:
                        sp_gain_ps = u_sp.periodic_skill_sp_rate
                    if sp_gain_ps > 0.0:
                        op[36] -= dt * sp_gain_ps
                if op[37] < 9000.0 and op[39] <= 0.0 and op[42] <= 0.0:
                    op[37] -= dt

        # 2b. 预计算本帧 6 萨尔贡【流沙地面】强化区域（任意在场萨尔贡干员处于技能持续期间且攻击范围覆盖该流沙格）与每格独立 5 秒脉冲触发
        boosted_qs_cells: set[tuple[int, int]] = set()
        pulsing_qs_cells: set[tuple[int, int]] = set()
        if quicksand_tiles:
            qs_key_set = set(quicksand_tiles.keys())
            for op_q in ops:
                if op_q[17] <= 0.0 and op_q[39] <= 0.0 and op_q[42] <= 0.0 and op_q[40] > 0.0 and op_q[34].is_sargon:
                    boosted_qs_cells.update((op_q[44] | op_q[18]) & qs_key_set)
            for qc_cell, next_p_t in list(quicksand_tiles.items()):
                if t + 1e-9 >= next_p_t:
                    quicksand_tiles[qc_cell] = next_p_t + QUICKSAND_PULSE_IV
                    pulsing_qs_cells.add(qc_cell)

        # 3. 敌人寒冷/冻结/束缚/眩晕/凝滞计时、流沙法伤与束缚、推进、特殊地形结算、阻挡判定与漏怪结算
        tick_1s = int(t + 1e-9) != int(max(0.0, t - dt) + 1e-9)
        still_alive_enemies: list[list[Any]] = []
        live_lei_sids = {ls_i[14] for ls_i in lei_summons} if lei_summons else set()
        for en in active_enemies:
            if en[7] <= 0.0:
                _on_enemy_killed(en)
                continue
            tmpl: EnemyTemplate = en[0]
            b_idx: int = en[9]
            if b_idx >= 0 and (ops[b_idx][17] > 0.0 or ops[b_idx][11] <= 0 or ops[b_idx][42] > 0.0):
                ops[b_idx][19] = max(0, ops[b_idx][19] - 1)
                en[9] = -1
                b_idx = -1
            if en[22] >= 0 and en[22] not in live_lei_sids:
                en[22] = -1

            if en[14] > 0.0:
                en[14] = max(0.0, en[14] - dt)
            if en[15] > 0.0:
                en[15] = max(0.0, en[15] - dt)
            if en[18] > 0.0:
                en[18] = max(0.0, en[18] - dt)
            if en[19] > 0.0:
                en[19] = max(0.0, en[19] - dt)
            if en[20] > 0.0:
                en[20] = max(0.0, en[20] - dt)
            if en[21] > 0.0:
                en[21] = max(0.0, en[21] - dt)
            if en[23] > 0.0:
                en[23] = max(0.0, en[23] - dt)
                if en[23] <= 1e-9:
                    en[23] = 0.0
                    en[24] = 0.0
            cds_e = en[34]
            for si_e in range(_YAN_ELEM_SLOT_COUNT):
                if cds_e[si_e] > 0.0:
                    cds_e[si_e] = max(0.0, cds_e[si_e] - dt)
            en[26] = cds_e[0]
            if en[36] > 0.0:
                en[36] = max(0.0, en[36] - dt)
            if en[37] > 0.0:
                en[37] = max(0.0, en[37] - dt)
            if en[39] > 0.0:
                en[39] = max(0.0, en[39] - dt)
            if en[38] > 0.0:
                en[38] = max(0.0, en[38] - dt)
                en[7] -= 800.0 * dt
                if en[7] <= 0.0:
                    _on_enemy_killed(en)
                    continue
            # 官方 6【乌萨斯】：仅对正在阻挡的敌人每秒造成 (50+0.25*层数)% 攻击力法伤（含 3 奥术减抗，每秒最多触发 1 次减抗）
            if b_idx >= 0 and ops[b_idx][34].ursus_block_arts_ratio > 0.0:
                blk_op = ops[b_idx]
                bp_a, _ = _op_live_atks(blk_op)
                ec_u, er_u = int(math.floor(en[5])), int(math.floor(en[6]))
                _, r_su, frag_u = _enemy_debuffs(ec_u, er_u, en)
                eff_ru = _calc_eff_res(tmpl.res, r_su, en[35], blk_op[26])
                u_raw = bp_a * blk_op[34].ursus_block_arts_ratio * dt
                en[7] -= max(u_raw * 0.05, u_raw * (1.0 - eff_ru / 100.0)) * frag_u
                if tick_1s:
                    _apply_arcane_res_shred(en)
                if en[7] <= 0.0:
                    _on_enemy_killed(en, killer_idx=b_idx)
                    continue
            if en[28] > 0.0:
                en[28] = max(0.0, en[28] - dt)
                if en[28] <= 1e-9:
                    en[28] = 0.0
                    en[27] = 0
            if en[31] > 0.0:
                en[31] = max(0.0, en[31] - dt)
                if en[31] <= 1e-9:
                    en[31] = 0.0
                    en[29] = 0
                    en[30] = 0.0
                    en[32] = 0
            is_frozen = en[15] > 0.0
            is_chilled = (not is_frozen) and (en[14] > 0.0)
            is_bound = en[19] > 0.0
            is_stunned = en[20] > 0.0
            is_decel = en[21] > 0.0

            # 3/6 【伊比利亚】持续法术伤害 DOT（10秒，上限10层；接入3奥术减抗，绝不串台他人的穿抗！）
            if en[29] > 0 and en[30] > 0.0 and en[31] > 0.0:
                ec_ib, er_ib = int(math.floor(en[5])), int(math.floor(en[6]))
                _, r_s_ib, frag_ib = _enemy_debuffs(ec_ib, er_ib, en)
                eff_res_ib = _calc_eff_res(tmpl.res, r_s_ib, en[35], 0.0)
                dot_raw = en[29] * en[30] * dt
                en[7] -= max(dot_raw * 0.05, dot_raw * (1.0 - eff_res_ib / 100.0)) * frag_ib
                if tick_1s:
                    _apply_arcane_res_shred(en)
                if en[7] <= 0.0:
                    _on_enemy_killed(en)
                    continue

            # 2.8.01 (V3_1_1) 裁度『量体裁衣』6 【叙拉古】异常状态 >= 2 种时，每秒对自身及周围半径 1.1 格敌人造成 (1400+12×层数) 点真实伤害！
            if siracusa_stage >= 2 and band_siracusa_6:
                status_cnt = en[27] + (1 if (is_frozen or is_chilled) else 0) + (1 if is_bound else 0) + (1 if is_stunned else 0) + (1 if is_decel else 0)
                if status_cnt >= 2:
                    sira_tick_true = sira_true_dps * dt
                    for en_sa in active_enemies:
                        if en_sa[7] > 0.0 and (en_sa[5] - en[5]) ** 2 + (en_sa[6] - en[6]) ** 2 <= SIRACUSA_6_BAND_RADIUS ** 2:
                            en_sa[7] -= sira_tick_true
                            siracusa_true_aoe_dmg += sira_tick_true
                    if en[7] <= 0.0:
                        _on_enemy_killed(en)
                        continue

            # 地面敌人触发当前格特殊地形与 6 萨尔贡【流沙地面】（飞行怪无视地面地形与地面流沙）
            on_qs = False
            on_boosted_qs = False
            if not tmpl.flying:
                cell_now = (int(math.floor(en[5])), int(math.floor(en[6])))
                tile_sp = special_map.get(cell_now, "")
                en[13] = tile_sp
                if tile_sp == "infection":
                    en[10] = True
                if tile_sp == "mire":
                    if en[11] == 0:
                        add = 2 if tmpl.weight >= MIRE_HEAVY_WEIGHT else 1
                        en[11] = min(MIRE_MAX_STACKS, en[11] + add)
                        en[12] = 0.0
                    else:
                        en[12] += dt
                        if en[12] >= 1.0:
                            en[12] -= 1.0
                            add = 2 if tmpl.weight >= MIRE_HEAVY_WEIGHT else 1
                            en[11] = min(MIRE_MAX_STACKS, en[11] + add)
                else:
                    en[12] = 0.0
                if en[10]:  # 活性源石持续真实伤害
                    en[7] -= INFECTION_DPS * dt
                    if en[7] <= 0.0:
                        _on_enemy_killed(en)
                        continue
                if quicksand_tiles and cell_now in quicksand_tiles:
                    on_qs = True
                    on_boosted_qs = cell_now in boosted_qs_cells
                    fire_cell_pulse = cell_now in pulsing_qs_cells
                    if on_boosted_qs or fire_cell_pulse:
                        _, r_s_q, frag_m_q = _enemy_debuffs(cell_now[0], cell_now[1], en)
                        eff_res_q = _calc_eff_res(tmpl.res, r_s_q, en[35], 0.0)
                        qs_dmg = 0.0
                        if on_boosted_qs:
                            enh_raw = (1200.0 + 8.0 * live_sargon_lay) * dt
                            qs_dmg += max(enh_raw * 0.05, enh_raw * (1.0 - eff_res_q / 100.0)) * frag_m_q
                        if fire_cell_pulse:
                            pulse_raw = 5000.0 + 25.0 * live_sargon_lay
                            qs_dmg += max(pulse_raw * 0.05, pulse_raw * (1.0 - eff_res_q / 100.0)) * frag_m_q
                            en[19] = max(en[19], QUICKSAND_BIND_DUR)
                            quicksand_binds += 1
                            is_bound = True
                        en[7] -= qs_dmg
                        if fire_cell_pulse or (on_boosted_qs and tick_1s):
                            _apply_arcane_res_shred(en)
                        if en[7] <= 0.0:
                            _on_enemy_killed(en)
                            continue
            else:
                en[13] = ""

            # 冻结/束缚/眩晕/被干员或莱塔尼亚召唤物阻挡期间无法移动！
            if b_idx < 0 and en[22] < 0 and (not is_frozen) and (not is_bound) and (not is_stunned):
                mire_mult = 1.0 - MIRE_STACK * en[11]
                cold_move = CHILL_MOVE_MULT if is_chilled else 1.0
                snow_move = 0.68 if en[18] > 0.0 else 1.0
                decel_move = DECEL_SLOW_MULT if is_decel else 1.0
                aegir_move = max(0.40, 1.0 - en[24]) if en[23] > 0.0 else 1.0
                iberia_move = max(0.20, 1.0 - 0.04 * en[32]) if (iberia_stage >= 2 and en[32] > 0 and en[31] > 0.0) else 1.0
                qs_move = 1.0
                if on_qs:
                    base_qs_slow = min(QUICKSAND_SLOW_CAP, 0.20 + 0.00025 * live_sargon_lay)
                    eff_qs_slow = min(QUICKSAND_SLOW_CAP, base_qs_slow * (2.0 if on_boosted_qs else 1.0))
                    qs_move = max(0.05, 1.0 - eff_qs_slow)
                spd_mult = (SPEEDUP_MOVE if en[13] == "speedup" else 1.0) * mire_mult * cold_move * snow_move * decel_move * aegir_move * iberia_move * qs_move
                en[4] += tmpl.speed * spd_mult * dt
                if en[4] >= en[3]:
                    leaks += 1
                    if tmpl.flying:
                        flying_leaks += 1
                    if tmpl.is_boss:
                        boss_leaks += 1
                        boss_hp_remaining += max(0.0, float(en[7]))
                    hp_damage += tmpl.life_points
                    continue
                ex, ey = _sample_pos(en[1], en[2], en[4])
                en[5], en[6] = ex, ey
                # 仅非飞行敌人可被地面干员阻挡
                if not tmpl.flying:
                    cell = (int(math.floor(ex)), int(math.floor(ey)))
                    if b_idx < 0:
                        cand = ground_cell_to_op.get(cell)
                        if cand is not None:
                            op = ops[cand]
                            if op[17] <= 0.0 and op[42] <= 0.0 and op[19] < op[11]:
                                op[19] += 1
                                en[9] = cand

            if en[8] > 0.0 and (not is_frozen) and (not is_stunned):
                en[8] -= dt
            still_alive_enemies.append(en)
        active_enemies = still_alive_enemies

        # 4. 干员治疗 / 攻击 / 周期与持续技能 / 积雪领域 / 流沙制造 / 雪山巨人远程法术溅射（医疗与自增益技能在无怪间隙同样正常生效！）
        if ops:
            enemy_meta = (
                [
                    (
                        int(math.floor(en[5])),
                        int(math.floor(en[6])),
                        en[3] - en[4],
                        en[0].flying,
                        (not en[17])
                        and (en[0].invisible or en[13] == "hide")
                        and (en[9] < 0)
                        and (en[22] < 0)
                        and ((int(math.floor(en[5])), int(math.floor(en[6]))) not in live_reveal_cells),
                    )
                    for en in active_enemies
                ]
                if active_enemies
                else []
            )

            for oi, op in enumerate(ops):
                if op[17] > 0.0 or op[39] > 0.0 or op[42] > 0.0:
                    continue

                # 4a. 【雪山巨人】（全程巨人形态）远程法术溅射 Arts（联动谢拉格寒冻增伤、奥术与冻结减法抗，绝不解除目标冻结！）
                if oi == giant_idx:
                    if (not active_enemies) or op[16] > 0.0:
                        continue
                    cur_aspd_g = max(ASPD_MIN, min(ASPD_MAX, op[33]))
                    cur_iv_g = max(0.30, op[10] / (cur_aspd_g / 100.0))
                    max_r2 = 3.85 ** 2
                    splash_r2 = 1.65 ** 2
                    best_ei = -1
                    best_rem = 1e9
                    for ei, (ec, er, rem_d, is_fly, is_hidden) in enumerate(enemy_meta):
                        en_cand = active_enemies[ei]
                        if en_cand[7] <= 0.0 or is_hidden:
                            continue
                        d2_g = (en_cand[5] - op[0]) ** 2 + (en_cand[6] - op[1]) ** 2
                        if d2_g <= max_r2 and rem_d < best_rem:
                            best_rem = rem_d
                            best_ei = ei
                    if best_ei >= 0:
                        p_en = active_enemies[best_ei]
                        px, py = p_en[5], p_en[6]
                        for ei2, (ec2, er2, _, is_fly2, is_hid2) in enumerate(enemy_meta):
                            en2 = active_enemies[ei2]
                            if en2[7] <= 0.0 or is_hid2:
                                continue
                            if (en2[5] - px) ** 2 + (en2[6] - py) ** 2 <= splash_r2:
                                _, r_s, frag_m = _enemy_debuffs(ec2, er2, en2)
                                eff_res2 = _calc_eff_res(en2[0].res, r_s, en2[35], 0.0)
                                # 官方不眠雪山自身攻击已含 (1.5+0.01*L) 层数成长，不再二次叠乘 3 谢拉格干员倍率 kj_g_m！
                                dmg_g = max(op[7] * 0.05, op[7] * (1.0 - eff_res2 / 100.0)) * frag_m
                                en2[7] -= dmg_g
                                _apply_arcane_res_shred(en2)
                                if en2[7] <= 0.0:
                                    _on_enemy_killed(en2)
                        op[16] = cur_iv_g
                    continue

                u_sp = op[34]
                atk_cells: frozenset[tuple[int, int]] = op[44] if (op[40] > 0.0 and op[44]) else op[18]
                sk_cast_cells: frozenset[tuple[int, int]] = op[44] if op[44] else op[18]
                cur_band_atk_pct = min(BAND_SARGON_ATK_CAP, BAND_SARGON_ATK_PER_CAST * len(sargon_aspd_expiries)) if (use_band_sargon_6 and u_sp.is_sargon) else 0.0
                zy_dyn_pct = (
                    max(0, (live_sargon_lay // 5) - (base_sargon_lay // 5)) * u_sp.zhenyan_atk_per_5
                    if u_sp.zhenyan_atk_per_5 > 0.0
                    else 0.0
                )

                # 4b. 圣聆初雪：攻击范围内地面积雪周期生成（对范围内地面敌人造成 75% 攻击力法伤 + 减速 + 轻度积寒；接入 3 奥术减抗与击杀归属！）
                if op[37] <= 0.0 and active_enemies:
                    op[37] = u_sp.snowfield_iv
                    sn_panel, _ = _op_live_atks(op, cur_band_atk_pct, zy_dyn_pct)
                    for ei, (ec, er, _, is_fly, is_hidden) in enumerate(enemy_meta):
                        en_sn = active_enemies[ei]
                        if en_sn[7] <= 0.0 or is_fly or is_hidden:
                            continue
                        if (ec, er) in atk_cells:
                            _, r_s, frag_m = _enemy_debuffs(ec, er, en_sn)
                            eff_res_ign_sn = max(op[26], u_sp.paralyze_ignore_ratio) if en_sn[39] > 0.0 else op[26]
                            eff_res_sn = _calc_eff_res(en_sn[0].res, r_s, en_sn[35], eff_res_ign_sn)
                            sn_raw = sn_panel * 0.75
                            kj_sn = (kjerag_cold_mult if (en_sn[14] > 0.0 or en_sn[15] > 0.0) else 1.25) if u_sp.is_kjerag else 1.0
                            cond_m_sn = _enemy_cond_dmg_mult(op, u_sp, en_sn, ec, er)
                            en_sn[7] -= max(sn_raw * 0.05, sn_raw * (1.0 - eff_res_sn / 100.0)) * kj_sn * cond_m_sn * frag_m
                            _apply_arcane_res_shred(en_sn)
                            if en_sn[7] <= 0.0:
                                _on_enemy_killed(en_sn, killer_idx=oi)
                                continue
                            en_sn[18] = max(en_sn[18], 4.5)
                            _inflict_cold(en_sn, 1.2, 1, ec, er)

                # 4c. 周期爆发/控场/持续增益/治疗回技力技能（覆盖谢拉格全部爆发技与萨尔贡全部 13 名干员开技能判定）
                if op[36] <= 1e-9 and u_sp.periodic_skill_iv > 0.0 and (op[40] <= 0.0 or u_sp.skill_charges_during_dur):
                    if op[12] and (not u_sp.incantation_medic):  # 医疗技能（莎草『巧思乍现』等：强化治疗并给身前一格友军 +2/+4 技力，严禁叠乘 skill_factor 或谢拉格伤害倍率！）
                        ally_cands: list[tuple[float, list[Any]]] = []
                        for ally in ops:
                            if ally[17] > 0.0 or ally[15]:
                                continue
                            if (ally[2], ally[3]) in sk_cast_cells:
                                ally_cands.append((ally[6] / ally[5], ally))
                        if ally_cands or u_sp.front_ally_sp_on_skill > 0.0:
                            ally_cands.sort(key=lambda x: x[0])
                            op[36] = u_sp.periodic_skill_iv
                            _on_skill_cast(oi, op, u_sp)
                            if u_sp.periodic_skill_dur <= 0.0 and u_sp.swift_sp_refund > 0.0 and u_sp.swift_sp_prob > 0.0:
                                if sim_rng.random() < u_sp.swift_sp_prob:
                                    op[36] = max(0.0, op[36] - u_sp.swift_sp_refund)
                            atk_cells = op[44] if (op[40] > 0.0 and op[44]) else op[18]
                            cur_band_atk_pct = min(BAND_SARGON_ATK_CAP, BAND_SARGON_ATK_PER_CAST * len(sargon_aspd_expiries)) if (use_band_sargon_6 and u_sp.is_sargon) else 0.0
                            zy_dyn_pct = (
                                max(0, (live_sargon_lay // 5) - (base_sargon_lay // 5)) * u_sp.zhenyan_atk_per_5
                                if u_sp.zhenyan_atk_per_5 > 0.0
                                else 0.0
                            )
                            live_panel_h, _ = _op_live_atks(op, cur_band_atk_pct, zy_dyn_pct)
                            sk_heal = live_panel_h * max(1.0, u_sp.periodic_skill_mult)
                            healer_tgts = u_sp.skill_targets_override if u_sp.skill_targets_override > 0 else op[21]
                            for _, ally in ally_cands[:healer_tgts]:
                                ally[6] = min(ally[5], ally[6] + sk_heal)
                                if u_sp.skill_barrier_dmg_mult < 0.999 and u_sp.periodic_skill_dur > 0.0:
                                    ally[51] = max(ally[51], u_sp.periodic_skill_dur)
                                    ally[52] = min(ally[52], u_sp.skill_barrier_dmg_mult)
                    else:
                        sk_cands: list[tuple[int, float, int]] = []
                        for ei, (ec, er, rem_d, is_fly, is_hidden) in enumerate(enemy_meta):
                            if active_enemies[ei][7] <= 0.0:
                                continue
                            if is_fly and not (op[20] or u_sp.skill_anti_air):
                                continue
                            if is_hidden and not u_sp.periodic_skill_strip_invis:
                                continue
                            if (ec, er) in sk_cast_cells:
                                prio = 0 if active_enemies[ei][9] == oi else 1
                                sk_cands.append((prio, rem_d, ei))
                        can_self_buff_cast = (u_sp.periodic_skill_dur > 0.0 and u_sp.periodic_skill_mult <= 0.0 and (not u_sp.liberator_mode))
                        if sk_cands or can_self_buff_cast:
                            op[36] = u_sp.periodic_skill_iv
                            _on_skill_cast(oi, op, u_sp)
                            if u_sp.periodic_skill_dur <= 0.0 and u_sp.swift_sp_refund > 0.0 and u_sp.swift_sp_prob > 0.0:
                                if sim_rng.random() < u_sp.swift_sp_prob:
                                    op[36] = max(0.0, op[36] - u_sp.swift_sp_refund)
                            atk_cells = op[44] if (op[40] > 0.0 and op[44]) else op[18]
                            cur_band_atk_pct = min(BAND_SARGON_ATK_CAP, BAND_SARGON_ATK_PER_CAST * len(sargon_aspd_expiries)) if (use_band_sargon_6 and u_sp.is_sargon) else 0.0
                            zy_dyn_pct = (
                                max(0, (live_sargon_lay // 5) - (base_sargon_lay // 5)) * u_sp.zhenyan_atk_per_5
                                if u_sp.zhenyan_atk_per_5 > 0.0
                                else 0.0
                            )
                            if sk_cands and u_sp.periodic_skill_mult > 0.0:
                                sk_cands.sort()
                                live_panel_sk, _ = _op_live_atks(op, cur_band_atk_pct, zy_dyn_pct)
                                sk_total_dealt = 0.0
                                for _, _, ei in sk_cands[: u_sp.periodic_skill_targets]:
                                    en_sk = active_enemies[ei]
                                    ec_sk, er_sk = enemy_meta[ei][0], enemy_meta[ei][1]
                                    if u_sp.periodic_skill_strip_invis:
                                        en_sk[17] = True
                                    d_m, r_s, frag_m = _enemy_debuffs(ec_sk, er_sk, en_sk)
                                    was_cold_sk = (en_sk[14] > 0.0) or (en_sk[15] > 0.0)
                                    kj_m = (kjerag_cold_mult if was_cold_sk else 1.25) if u_sp.is_kjerag else 1.0
                                    non_mov_m = u_sp.non_moving_atk_mult if (en_sk[9] >= 0 or en_sk[22] >= 0 or en_sk[15] > 0.0 or en_sk[19] > 0.0 or en_sk[20] > 0.0) else 1.0
                                    sk_atk = live_panel_sk * u_sp.periodic_skill_mult * non_mov_m
                                    eff_def_ign_sk = max(op[25], u_sp.paralyze_ignore_ratio) if en_sk[39] > 0.0 else op[25]
                                    eff_res_ign_sk = max(op[26], u_sp.paralyze_ignore_ratio) if en_sk[39] > 0.0 else op[26]
                                    eff_res_sk = _calc_eff_res(en_sk[0].res, r_s, en_sk[35], eff_res_ign_sk)
                                    base_def_sk = max(0.0, en_sk[0].defense - (120.0 if en_sk[37] > 0.0 else 0.0))
                                    eff_def_sk = max(0.0, (base_def_sk * d_m) * (1.0 - eff_def_ign_sk))
                                    sk_dealt_arts = 0.0
                                    if op[31]:
                                        sk_phys = max(sk_atk * 0.05, sk_atk - eff_def_sk)
                                        sk_arts = max(sk_atk * 0.05, sk_atk * (1.0 - eff_res_sk / 100.0))
                                        sk_dmg = max(sk_phys, sk_arts)
                                        if sk_arts >= sk_phys:
                                            sk_dealt_arts = sk_arts
                                    elif u_sp.periodic_skill_arts:
                                        sk_dmg = max(sk_atk * 0.05, sk_atk * (1.0 - eff_res_sk / 100.0))
                                        sk_dealt_arts = sk_dmg
                                    else:
                                        sk_dmg = max(sk_atk * 0.05, sk_atk - eff_def_sk)
                                    cond_m_sk = _enemy_cond_dmg_mult(op, u_sp, en_sk, ec_sk, er_sk)
                                    sk_total_dmg = sk_dmg * kj_m * cond_m_sk * frag_m
                                    # 6 卡西米尔：开启技能瞬间攻击同样附带攻击力 55% 真实伤害！
                                    if kazimierz_stage >= 2 and u_sp.is_kazimierz:
                                        sk_true = live_panel_sk * KAZIMIERZ_6_TRUE_RATIO * frag_m
                                        sk_total_dmg += sk_true
                                        kazimierz_true_dmg_total += sk_true
                                    if u_sp.extra_true_ratio > 0.0:
                                        sk_eq_true = live_panel_sk * u_sp.extra_true_ratio * frag_m
                                        sk_total_dmg += sk_eq_true
                                        kazimierz_true_dmg_total += sk_eq_true
                                    en_sk[7] -= sk_total_dmg
                                    sk_total_dealt += sk_total_dmg
                                    _apply_arcane_res_shred(en_sk)
                                    if en_sk[7] <= 0.0:
                                        _on_enemy_killed(en_sk, killer_idx=oi)
                                        continue
                                    if en_sk[7] > 0.0:
                                        if u_sp.periodic_skill_chill_layers > 0:
                                            _inflict_cold(en_sk, u_sp.periodic_skill_chill_dur, u_sp.periodic_skill_chill_layers, ec_sk, er_sk)
                                        if u_sp.decel_slow_dur > 0.0:
                                            en_sk[21] = max(en_sk[21], u_sp.decel_slow_dur)
                                        if yan_stage >= 2 and u_sp.is_yan:
                                            _apply_elem_damage(en_sk, live_panel_sk * 0.20, ec_sk, er_sk, elem_kind=-1)
                                        sk_burn_add = 0.0
                                        if u_sp.elem_buildup_ratio > 0.0:
                                            sk_burn_add += live_panel_sk * u_sp.elem_buildup_ratio
                                        if u_sp.victoria_burn_ratio > 0.0 and sk_dealt_arts > 0.0:
                                            sk_burn_add += sk_dealt_arts * u_sp.victoria_burn_ratio
                                        if sk_burn_add > 0.0 and en_sk[7] > 0.0:
                                            _apply_elem_damage(en_sk, sk_burn_add, ec_sk, er_sk, elem_kind=0)
                                        if en_sk[7] <= 0.0:
                                            _on_enemy_killed(en_sk, killer_idx=oi)
                                            continue
                                        if siracusa_stage >= 2 and u_sp.is_siracusa:
                                            if band_siracusa_6:
                                                if t >= op[65] - 1e-9 and sim_rng.random() < SIRACUSA_6_BAND_PROB:
                                                    op[65] = t + SIRACUSA_6_BAND_CD
                                                    en_sk[27] = min(3, en_sk[27] + 1)
                                                    en_sk[28] = max(en_sk[28], sira_status_dur)
                                            elif (t - op[47]) <= sira_fear_window and sim_rng.random() < 0.03:
                                                en_sk[7] -= sira_stealth_true_dmg
                                                siracusa_true_aoe_dmg += sira_stealth_true_dmg
                                                en_sk[20] = max(en_sk[20], 3.0)
                                                en_sk[27] = min(3, en_sk[27] + 1)
                                                en_sk[28] = max(en_sk[28], 3.0)
                                                if en_sk[7] <= 0.0:
                                                    _on_enemy_killed(en_sk, killer_idx=oi)
                                                    continue
                                        if iberia_stage >= 1 and u_sp.is_iberia:
                                            en_sk[29] = min(10, en_sk[29] + 1)
                                            en_sk[30] = max(en_sk[30], live_panel_sk * iberia_dot_ratio)
                                            en_sk[31] = 10.0
                                            if iberia_stage >= 2:
                                                en_sk[32] = min(20, en_sk[32] + 1)
                                        if u_sp.victoria_elec_prob > 0.0 and sim_rng.random() < u_sp.victoria_elec_prob:
                                            en_sk[8] = max(en_sk[8], 1.2)
                                            en_sk[39] = max(en_sk[39], 3.0)
                                sk_life_r = u_sp.equip_lifesteal + op[72]
                                if sk_total_dealt > 0.0 and sk_life_r > 0.0 and not op[15]:
                                    op[6] = min(op[5], op[6] + sk_total_dealt * sk_life_r)

                if op[16] > 0.0:
                    continue
                sarg_aspd = cur_sargon_aspd if u_sp.is_sargon else 0.0
                lei_aspd = cur_lei_aspd if u_sp.is_leithanien else 0.0
                sira_aspd = (25.0 + 0.8 * sira_eff_lay) if (siracusa_stage >= 1 and u_sp.is_siracusa and (t - op[47]) <= sira_stealth_dur) else 0.0
                aegir_aspd = op[53] if op[54] > 0.0 else 0.0
                sk_aspd = u_sp.skill_aspd_add if op[40] > 0.0 else 0.0
                vigor_aspd = titi_vigor_bonus if (("萨尔贡" in u_sp.unit_covs or u_sp.is_sargon) and op[6] > 0.5 * op[5]) else 0.0
                watch_sub = u_sp.skill_active_aspd_sub if op[40] > 0.0 else 0.0
                suit_aspd = op[61] + op[64] + op[68]
                cur_aspd = max(ASPD_MIN, min(ASPD_MAX, op[33] + sarg_aspd + lei_aspd + sira_aspd + aegir_aspd + sk_aspd + vigor_aspd + suit_aspd - watch_sub - MIRE_ASPD_SUB * op[23]))
                cur_iv = max(0.15, op[10] / (cur_aspd / 100.0))
                max_tgts: int = (u_sp.skill_targets_override if (op[40] > 0.0 and u_sp.skill_targets_override > 0) else op[21])
                live_panel_a, live_hit_a = _op_live_atks(op, cur_band_atk_pct, zy_dyn_pct)

                if op[12] and (not u_sp.incantation_medic):  # 医疗：治疗范围内血量比例最低的最多 max_targets 名友军（绝不吃谢拉格/维多利亚伤害倍率！）
                    hurt_allies: list[tuple[float, list[Any]]] = []
                    for ally in ops:
                        if ally[17] > 0.0 or ally[15]:
                            continue
                        if (ally[2], ally[3]) in atk_cells:
                            ratio = ally[6] / ally[5]
                            if ratio < 0.999:
                                hurt_allies.append((ratio, ally))
                    if hurt_allies:
                        hurt_allies.sort(key=lambda x: x[0])
                        heal_amt = live_hit_a
                        for _, ally in hurt_allies[:max_tgts]:
                            ally[6] = min(ally[5], ally[6] + heal_amt)
                        op[16] = cur_iv
                elif active_enemies and not (u_sp.liberator_mode and op[40] <= 0.0):  # 普攻（解放者关技能不攻击；含咒愈师缇缇、6卡55%真伤、玛恩纳技能期对空+真伤光环、远牙全图、瑕光附法）
                    op_anti_air: bool = op[20] or (op[40] > 0.0 and u_sp.skill_anti_air)
                    can_global_blk = bool(op[40] > 0.0 and u_sp.skill_global_blocked)
                    cands: list[tuple[int, float, int]] = []
                    for ei, (ec, er, rem_d, is_fly, is_hidden) in enumerate(enemy_meta):
                        if active_enemies[ei][7] <= 0.0:
                            continue
                        if is_fly and not op_anti_air:
                            continue
                        if is_hidden:
                            continue
                        in_rng = (ec, er) in atk_cells
                        if not in_rng and can_global_blk and (active_enemies[ei][9] >= 0 or active_enemies[ei][22] >= 0):
                            in_rng = True
                        if in_rng:
                            prio = 0 if active_enemies[ei][9] == oi else 1
                            cands.append((prio, rem_d, ei))
                    if cands:
                        cands.sort()
                        if u_sp.sp_on_attack and op[36] < 9000.0:
                            op[36] = max(0.0, op[36] - 1.0)
                        kaz_6_true_now = bool(
                            kazimierz_stage >= 2
                            and u_sp.is_kazimierz
                            and (
                                op[40] > 0.0
                                or (t - op[47]) <= KAZIMIERZ_6_TRUE_WINDOW
                                or (t - op[57]) <= KAZIMIERZ_6_TRUE_WINDOW
                            )
                        )
                        total_dealt = 0.0
                        for _, _, ei in cands[:max_tgts]:
                            en = active_enemies[ei]
                            ec_hit, er_hit = enemy_meta[ei][0], enemy_meta[ei][1]
                            tmpl = en[0]
                            d_m, r_s, frag_m = _enemy_debuffs(ec_hit, er_hit, en)
                            was_frozen = en[15] > 0.0
                            was_cold = was_frozen or (en[14] > 0.0)
                            # 官方【谢拉格】基础效果：未寒冻时 125%，对寒冷和冻结敌人动态提升至 (135 + 1*层数)%！
                            kj_mult = (kjerag_cold_mult if was_cold else 1.25) if u_sp.is_kjerag else 1.0
                            hit_atk = live_hit_a
                            eff_crit_p = 1.0 - (1.0 - u_sp.equip_crit_prob) * (1.0 - op[71])
                            if eff_crit_p > 0.0 and sim_rng.random() < eff_crit_p:
                                hit_atk *= 1.30
                            if was_frozen and u_sp.frozen_atk_mult > 1.0:
                                hit_atk *= u_sp.frozen_atk_mult
                            if (en[9] >= 0 or en[22] >= 0 or was_frozen or en[19] > 0.0 or en[20] > 0.0) and u_sp.non_moving_atk_mult > 1.0:
                                hit_atk *= u_sp.non_moving_atk_mult

                            eff_def_ign = max(op[25], u_sp.paralyze_ignore_ratio) if en[39] > 0.0 else op[25]
                            eff_res_ign = max(op[26], u_sp.paralyze_ignore_ratio) if en[39] > 0.0 else op[26]
                            eff_res = _calc_eff_res(tmpl.res, r_s, en[35], eff_res_ign)
                            base_def_after_er = max(0.0, tmpl.defense - (120.0 if en[37] > 0.0 else 0.0))
                            eff_def = max(0.0, (base_def_after_er * d_m) * (1.0 - eff_def_ign))
                            is_skill_true = (op[40] > 0.0 and u_sp.skill_true_dmg)
                            dealt_arts_amt = 0.0
                            if is_skill_true:
                                dmg = hit_atk
                            elif op[31]:  # 陈『以己之长』/ 伺夜 / 水灯心 / 双模机械臂 弱点伤害：自动选物理与法术更高者
                                dmg_phys = max(hit_atk * 0.05, hit_atk - eff_def)
                                dmg_arts = max(hit_atk * 0.05, hit_atk * (1.0 - eff_res / 100.0))
                                dmg = max(dmg_phys, dmg_arts)
                                if dmg_arts >= dmg_phys:
                                    dealt_arts_amt = dmg_arts
                            elif op[13] or u_sp.incantation_medic:
                                dmg = max(hit_atk * 0.05, hit_atk * (1.0 - eff_res / 100.0))
                                dealt_arts_amt = dmg
                            else:
                                dmg = max(hit_atk * 0.05, hit_atk - eff_def)
                            # 奥术 / 骨刺刀 / 技能附法 / 洛洛6维共享装备严格按面板攻击力 live_panel_a 结算（不吃离线 skill_factor 与条件攻倍率！）
                            extra_arts_r = op[27] + op[69] + (u_sp.skill_extra_arts_ratio if op[40] > 0.0 else 0.0)
                            if extra_arts_r > 0.0:
                                extra_raw = live_panel_a * extra_arts_r
                                extra_a_dealt = max(extra_raw * 0.05, extra_raw * (1.0 - eff_res / 100.0))
                                dmg += extra_a_dealt
                                dealt_arts_amt += extra_a_dealt
                            cond_dmg_m = _enemy_cond_dmg_mult(op, u_sp, en, ec_hit, er_hit)
                            final_dmg = dmg * kj_mult * cond_dmg_m * frag_m

                            # 6 卡西米尔(攻击力 55% 真伤) + 天马之耀(攻击力 30% 真伤) + 玛恩纳技能期范围内卡西米尔攻击附带10%/11%玛恩纳攻击力真伤（严格按面板攻击力 live_panel_a，严禁叠乘 skill_factor！）
                            extra_true = 0.0
                            if kaz_6_true_now:
                                extra_true += live_panel_a * KAZIMIERZ_6_TRUE_RATIO * frag_m
                            if u_sp.extra_true_ratio > 0.0 or op[70] > 0.0:
                                extra_true += live_panel_a * (u_sp.extra_true_ratio + op[70]) * frag_m
                            if u_sp.is_kazimierz:
                                for op_ml in ops:
                                    if op_ml[17] <= 0.0 and op_ml[40] > 0.0 and op_ml[34].mlynar_true_aura_ratio > 0.0:
                                        if (ec_hit, er_hit) in op_ml[44]:
                                            ml_p, _ = _op_live_atks(op_ml)
                                            extra_true += ml_p * op_ml[34].mlynar_true_aura_ratio * frag_m
                            if extra_true > 0.0:
                                final_dmg += extra_true
                                kazimierz_true_dmg_total += extra_true

                            en[7] -= final_dmg
                            total_dealt += final_dmg
                            _apply_arcane_res_shred(en)
                            if en[7] <= 0.0:
                                _on_enemy_killed(en, killer_idx=oi)
                                continue

                            # 命中后结算：6炎20%随机5槽元素损伤 / 灼燃重锤 / 6叙拉古 / 3&6伊比利亚DOT+减速+弹射（不回弹自身！）
                            if en[7] > 0.0:
                                if yan_stage >= 2 and u_sp.is_yan:
                                    _apply_elem_damage(en, live_panel_a * 0.20, ec_hit, er_hit, elem_kind=-1)
                                burn_add = 0.0
                                if u_sp.elem_buildup_ratio > 0.0:
                                    burn_add += live_panel_a * u_sp.elem_buildup_ratio
                                if u_sp.victoria_burn_ratio > 0.0 and dealt_arts_amt > 0.0:
                                    burn_add += dealt_arts_amt * u_sp.victoria_burn_ratio
                                if burn_add > 0.0 and en[7] > 0.0:
                                    _apply_elem_damage(en, burn_add, ec_hit, er_hit, elem_kind=0)
                                if en[7] <= 0.0:
                                    _on_enemy_killed(en, killer_idx=oi)
                                    continue
                            if en[7] > 0.0 and siracusa_stage >= 2 and u_sp.is_siracusa:
                                if band_siracusa_6:
                                    if t >= op[65] - 1e-9 and sim_rng.random() < SIRACUSA_6_BAND_PROB:
                                        op[65] = t + SIRACUSA_6_BAND_CD
                                        en[27] = min(3, en[27] + 1)
                                        en[28] = max(en[28], sira_status_dur)
                                elif (t - op[47]) <= sira_fear_window and sim_rng.random() < 0.03:
                                    en[7] -= sira_stealth_true_dmg
                                    siracusa_true_aoe_dmg += sira_stealth_true_dmg
                                    en[20] = max(en[20], 3.0)
                                    en[27] = min(3, en[27] + 1)
                                    en[28] = max(en[28], 3.0)
                            if iberia_stage >= 1 and u_sp.is_iberia:
                                if en[7] > 0.0:
                                    per_st_dps = live_panel_a * iberia_dot_ratio
                                    en[29] = min(10, en[29] + 1)
                                    en[30] = max(en[30], per_st_dps)
                                    en[31] = 10.0
                                    if iberia_stage >= 2:
                                        en[32] = min(20, en[32] + 1)
                                if iberia_stage >= 2 and sim_rng.random() < 0.20:
                                    # 官方 V3_1_1 6 伊比利亚弹射：bondeffect_iberia range_radius=1.7，严格排除目标自身并随机弹射 1 名敌人
                                    bounce_raw = live_panel_a * 3.0
                                    bounce_cands = [
                                        en_b
                                        for en_b in active_enemies
                                        if en_b is not en
                                        and en_b[7] > 0.0
                                        and (en_b[5] - en[5]) ** 2 + (en_b[6] - en[6]) ** 2 <= IBERIA_6_BOUNCE_RADIUS ** 2
                                    ]
                                    if bounce_cands:
                                        en_b = sim_rng.choice(bounce_cands) if len(bounce_cands) > 1 else bounce_cands[0]
                                        ec_b, er_b = int(math.floor(en_b[5])), int(math.floor(en_b[6]))
                                        _, r_sb, frag_b = _enemy_debuffs(ec_b, er_b, en_b)
                                        eff_res_b = _calc_eff_res(en_b[0].res, r_sb, en_b[35], op[26])
                                        en_b[7] -= max(bounce_raw * 0.05, bounce_raw * (1.0 - eff_res_b / 100.0)) * frag_b
                                        _apply_arcane_res_shred(en_b)
                                        iberia_bounces += 1
                                        if en_b[7] <= 0.0:
                                            _on_enemy_killed(en_b, killer_idx=oi)
                            if en[7] > 0.0:
                                if u_sp.victoria_tremor_prob > 0.0 and u_sp.is_melee and sim_rng.random() < u_sp.victoria_tremor_prob:
                                    en[8] = max(en[8], 2.0)
                                if u_sp.victoria_elec_prob > 0.0 and sim_rng.random() < u_sp.victoria_elec_prob:
                                    en[8] = max(en[8], 1.2)
                                    en[39] = max(en[39], 3.0)
                                if u_sp.decel_slow_dur > 0.0:
                                    en[21] = max(en[21], u_sp.decel_slow_dur)
                                if mizuki_indices and live_aegir_lay > 0:
                                    mz_slow = 0.0
                                    for m_idx in mizuki_indices:
                                        m_op = ops[m_idx]
                                        div_m = m_op[34].aegir_slow_aura_div
                                        if div_m > 0 and m_op[17] <= 0.0 and abs(op[2] - m_op[2]) + abs(op[3] - m_op[3]) <= 1:
                                            mz_slow = max(mz_slow, min(0.50, (live_aegir_lay // div_m) * 0.01))
                                    if mz_slow > 0.0:
                                        en[23] = max(en[23], 3.0)
                                        en[24] = max(en[24], mz_slow)
                                if op[40] > 0.0 and u_sp.skill_attack_stun_prob > 0.0:
                                    if u_sp.skill_attack_stun_prob >= 1.0 or sim_rng.random() < u_sp.skill_attack_stun_prob:
                                        _inflict_stun(en, u_sp.skill_attack_stun_dur, ec_hit, er_hit)
                                if u_sp.first_hit_chill_dur > 0.0 and oi < 30 and not (en[16] & (1 << oi)):
                                    en[16] |= (1 << oi)
                                    _inflict_cold(en, u_sp.first_hit_chill_dur, 1, ec_hit, er_hit)
                                elif u_sp.chill_on_hit_prob > 0.0 and not (u_sp.aurora_mode and was_frozen):
                                    if u_sp.chill_on_hit_prob >= 1.0 or sim_rng.random() < u_sp.chill_on_hit_prob:
                                        _inflict_cold(en, u_sp.chill_on_hit_dur, 1, ec_hit, er_hit)

                        if total_dealt > 0.0:
                            if op[40] > 0.0 and u_sp.skill_lifesteal > 0.0 and not op[15]:
                                op[6] = min(op[5], op[6] + total_dealt * u_sp.skill_lifesteal)
                            atk_life_r = u_sp.equip_lifesteal + op[72]
                            if atk_life_r > 0.0 and not op[15]:
                                op[6] = min(op[5], op[6] + total_dealt * atk_life_r)
                            if op[40] > 0.0 and u_sp.skill_hit_heal_ratio > 0.0:
                                # 瑕光『先贤化身』：技能期每次攻击治疗周围一名其他友方单位 70%/80% 攻击力生命
                                best_ally_h = None
                                best_r_h = 1.0
                                for oi_a, ally_h in enumerate(ops):
                                    if oi_a == oi or ally_h[17] > 0.0 or ally_h[15]:
                                        continue
                                    if max(abs(ally_h[2] - op[2]), abs(ally_h[3] - op[3])) <= 1:
                                        ra_h = ally_h[6] / ally_h[5]
                                        if ra_h < best_r_h:
                                            best_r_h = ra_h
                                            best_ally_h = ally_h
                                if best_ally_h is not None:
                                    best_ally_h[6] = min(best_ally_h[5], best_ally_h[6] + live_panel_a * u_sp.skill_hit_heal_ratio)
                            if u_sp.incantation_medic:
                                best_ally = None
                                best_ratio = 1.0
                                for ally in ops:
                                    if ally[17] > 0.0 or ally[15]:
                                        continue
                                    if (ally[2], ally[3]) in atk_cells:
                                        r_a = ally[6] / ally[5]
                                        if r_a < best_ratio - 1e-4:
                                            best_ratio = r_a
                                            best_ally = ally
                                if best_ally is not None:
                                    inc_heal = total_dealt * (0.60 if op[40] > 0.0 else 0.50)
                                    best_ally[6] = min(best_ally[5], best_ally[6] + inc_heal)
                        op[16] = cur_iv

            survivors: list[list[Any]] = []
            for en in active_enemies:
                if en[7] <= 0.0:
                    _on_enemy_killed(en)
                else:
                    survivors.append(en)
            active_enemies = survivors

        # 5. 敌人反击（处于冻结 en[15]>0 或眩晕/沉睡 en[20]>0 时无法攻击！束缚 en[19]>0 仍可攻击；隐匿格 hide 免疫远程选中！）
        post_counter_enemies: list[list[Any]] = []
        for en in active_enemies:
            if en[15] > 0.0 or en[20] > 0.0 or en[8] > 0.0:
                post_counter_enemies.append(en)
                continue
            tmpl = en[0]
            if tmpl.atk <= 0.0:
                post_counter_enemies.append(en)
                continue
            target_idx = -1
            target_summon = None
            if en[9] >= 0 and ops[en[9]][17] <= 0.0:
                target_idx = en[9]
            elif en[22] >= 0 and lei_summons:
                for ls_t in lei_summons:
                    if ls_t[14] == en[22] and ls_t[6] > 0.0:
                        target_summon = ls_t
                        break
            elif tmpl.attack_range > 0.0:
                best_d2 = (tmpl.attack_range + 0.25) ** 2
                ex, ey = en[5], en[6]
                for oi, op in enumerate(ops):
                    sira_stealthed = (
                        siracusa_stage >= 2
                        and (not band_siracusa_6)
                        and op[34].is_siracusa
                        and (t - op[47]) <= sira_stealth_dur
                    )
                    if op[17] > 0.0 or op[22] == "hide" or sira_stealthed:  # 隐匿格 / 基础6叙拉古隐匿免疫敌方远程选中！
                        continue
                    d2 = (op[0] - ex) ** 2 + (op[1] - ey) ** 2
                    if d2 <= best_d2:
                        best_d2 = d2
                        target_idx = oi
            if target_summon is not None:
                eff_e_atk = tmpl.atk * (INFECTION_ATK if en[10] else 1.0)
                if tmpl.arts:
                    s_dmg = max(eff_e_atk * 0.05, eff_e_atk * (1.0 - target_summon[9] / 100.0))
                else:
                    s_dmg = max(eff_e_atk * 0.05, eff_e_atk - target_summon[8])
                target_summon[6] -= s_dmg
                chill_sub = CHILL_ASPD_SUB if en[14] > 0.0 else 0.0
                enemy_aspd = max(ASPD_MIN, min(ASPD_MAX, 100.0 + (INFECTION_ASPD_ADD if en[10] else 0.0) - MIRE_ASPD_SUB * en[11] - chill_sub))
                en[8] = tmpl.interval / (enemy_aspd / 100.0)
                if target_summon[6] <= 0.0:
                    dead_sid = target_summon[14]
                    for e_rel in active_enemies:
                        if e_rel[22] == dead_sid:
                            e_rel[22] = -1
                    _notify_unit_death_drum(target_summon[3], target_summon[4])
                    lei_summons = [ls_x for ls_x in lei_summons if ls_x[14] != dead_sid]
            elif target_idx >= 0:
                op = ops[target_idx]
                u_sp_t: CombatUnitSpec = op[34]
                eff_e_atk = tmpl.atk * (INFECTION_ATK if en[10] else 1.0)
                eff_op_def = op[8]
                if u_sp_t.deploy_def_bonus > 0.0 and u_sp_t.deploy_def_dur > 0.0:
                    el_d = max(0.0, t - op[47])
                    if el_d < u_sp_t.deploy_def_dur:
                        eff_op_def *= (1.0 + u_sp_t.deploy_def_bonus * (1.0 - el_d / u_sp_t.deploy_def_dur))
                if op[48] > 0:
                    op[48] -= 1
                    dmg_applied = 0.0
                else:
                    if tmpl.arts:
                        dmg = max(eff_e_atk * 0.05, eff_e_atk * (1.0 - op[9] / 100.0))
                    else:
                        dmg = max(eff_e_atk * 0.05, eff_e_atk - eff_op_def)
                    sk_dt = u_sp_t.skill_dmg_taken_mult if op[40] > 0.0 else 1.0
                    bar_dt = op[52] if op[51] > 0.0 else 1.0
                    dmg_applied = dmg * op[28] * sk_dt * bar_dt
                op[6] -= dmg_applied
                chill_sub = CHILL_ASPD_SUB if en[14] > 0.0 else 0.0
                enemy_aspd = max(ASPD_MIN, min(ASPD_MAX, 100.0 + (INFECTION_ASPD_ADD if en[10] else 0.0) - MIRE_ASPD_SUB * en[11] - chill_sub))
                en[8] = tmpl.interval / (enemy_aspd / 100.0)

                if u_sp_t.sp_on_hit and op[36] < 9000.0 and op[40] <= 0.0:
                    op[36] = max(0.0, op[36] - 1.0)
                if u_sp_t.name == "车尔尼" and op[40] > 0.0:
                    op[50] = min(10, op[50] + 1)
                if u_sp_t.reflect_chill_dur > 0.0 and en[7] > 0.0:
                    _inflict_cold(en, u_sp_t.reflect_chill_dur, 1, int(math.floor(en[5])), int(math.floor(en[6])))
                if op[40] > 0.0 and u_sp_t.reflect_phys_def_ratio > 0.0 and en[7] > 0.0:
                    ref_raw = op[8] * u_sp_t.reflect_phys_def_ratio
                    en[7] -= max(ref_raw * 0.05, ref_raw - tmpl.defense)

                if op[6] <= 0.0:
                    _handle_op_knockdown(target_idx)
                if en[7] <= 0.0:
                    _on_enemy_killed(en)
                    continue
            post_counter_enemies.append(en)
        active_enemies = post_counter_enemies

        t += dt

    # 若超时仍有残存敌人（含未刷出的敌人），计为漏怪
    for en in active_enemies:
        leaks += 1
        if en[0].flying:
            flying_leaks += 1
        if en[0].is_boss:
            boss_leaks += 1
            boss_hp_remaining += max(0.0, float(en[7]))
        hp_damage += en[0].life_points
    for sp_rem in spawns[spawn_cursor:]:
        leaks += 1
        flying_leaks += int(sp_rem.enemy.flying)
        hp_damage += sp_rem.enemy.life_points
        if sp_rem.enemy.is_boss:
            boss_leaks += 1
            boss_hp_remaining += max(0.0, float(sp_rem.enemy.hp))

    return CombatResult(
        leaks=leaks,
        hp_damage=hp_damage,
        killed=killed,
        total_enemies=n_spawns,
        operator_deaths=op_deaths,
        duration_sec=t,
        flying_leaks=flying_leaks,
        ranged_deaths=ranged_deaths,
        total_freezes=total_freezes,
        snow_giant_spawned=(giant_idx >= 0),
        snow_giant_shatters=snow_giant_shatters,
        unit_freeze_witness=tuple(freeze_witness_counts),
        unit_skill_casts=tuple(skill_cast_counts),
        unit_stun_witness=tuple(stun_witness_counts),
        unit_redeploys=tuple(redeploy_counts),
        sargon_peak_aspd=sargon_peak_aspd,
        quicksand_spawned=(quicksand_tiles_count > 0),
        quicksand_tiles_count=quicksand_tiles_count,
        quicksand_binds=quicksand_binds,
        sargon_skill_casts=sargon_skill_casts,
        front_sp_restored=front_sp_restored,
        unit_kill_witness=tuple(kill_witness_counts),
        kazimierz_deploys=kaz_total_deploys,
        kazimierz_peak_atk_bonus=kazimierz_peak_atk_bonus,
        kazimierz_bench_summons=kazimierz_bench_summons,
        kazimierz_true_dmg_total=kazimierz_true_dmg_total,
        nearl_summon_events=tuple(nearl_summon_events),
        bench_unit_deploys=tuple(bench_deploy_counter.items()),
        leithanien_xiaojie_spawned=leithanien_xiaojie_spawned,
        leithanien_yuebu_spawned=leithanien_yuebu_spawned,
        leithanien_peak_summons=leithanien_peak_summons,
        leithanien_peak_aspd=leithanien_peak_aspd,
        drum_sp_restored=drum_sp_restored,
        aegir_devour_count=aegir_devour_count,
        aegir_devour_layers=aegir_devour_layers,
        aegir_revives=aegir_revives_used,
        aegir_knockdown_tiers=tuple(aegir_knockdown_tiers),
        ally_knockdowns_total=ally_knockdowns_total,
        unit_ally_deploy_witness=tuple(ally_deploy_witness_counts),
        aegir_sp_restored=aegir_sp_restored,
        unit_elem_burst_witness=tuple(elem_burst_witness_counts),
        surviving_allies=sum(1 for oi_sv in range(n_placed) if ops[oi_sv][17] <= 0.0 and ops[oi_sv][6] > 0.0),
        yan_elem_bursts=yan_elem_bursts,
        siracusa_true_aoe_dmg=siracusa_true_aoe_dmg,
        iberia_bounces=iberia_bounces,
        boss_total=boss_total,
        boss_killed=boss_killed,
        boss_leaks=boss_leaks,
        boss_hp_total=boss_hp_total,
        boss_hp_remaining=boss_hp_remaining,
        unit_direct_kills=tuple(direct_kill_counts),
        siracusa_kills=siracusa_kills,
    )


def search_lookahead_placement(
    map_data: MapData,
    units: list[CombatUnitSpec] | tuple[CombatUnitSpec, ...],
    spawns: tuple[EnemySpawn, ...],
    *,
    seed_placement: PlacementSummary | None = None,
    has_flying: bool = False,
    combat_kwargs: dict[str, Any] | None = None,
    n_trials: int = 20,
    search_seed: int = 42,
    combat_rng_seed: int = 12345,
    locked_cells: set[tuple[int, int]] | None = None,
) -> tuple[PlacementSummary, dict[str, Any]]:
    """
    战斗仿真前瞻摆位搜索器（Test-Time Compute & Expert Iteration 超人类摆位教师）：
      - 候选池同时纳入神经网络/预设种子摆位与标准阵型（boss_push / blue_turtle / balanced），保证只优不劣；
      - 其余预算做单干员移位 + 双干员换位局部爬山（严格尊重 locked_cells 不动锁格干员）；
      - 命中 0 漏击杀 Boss 立即早停，典型耗时 0.1–0.35s。
    """
    if not units or not spawns:
        base_pl = seed_placement or TacticalPlacer.place(map_data, list(units), posture="blue_turtle", has_flying=has_flying)
        return base_pl, {"cleared": False, "dmg_ratio": 0.0, "hp_damage": 0, "evals_used": 0, "improved": False}

    ckw = dict(combat_kwargs or {})
    ckw["rng_seed"] = int(combat_rng_seed)
    locked = set(locked_cells or ())

    def _score_pl(pl: PlacementSummary) -> tuple[int, float, int]:
        res = simulate_wave_combat(map_data, pl.placed, spawns, **ckw)
        if res.boss_total > 0:
            clr = 1 if (res.boss_leaks == 0 and res.boss_killed >= res.boss_total) else 0
            dmg = max(0.0, min(1.0, 1.0 - float(res.boss_hp_remaining) / max(1.0, float(res.boss_hp_total))))
        else:
            clr = 1 if res.hp_damage <= 0 else 0
            dmg = float(res.killed) / max(1, res.total_enemies)
        return (clr, dmg, -int(res.hp_damage))

    cands: list[PlacementSummary] = []
    if seed_placement is not None and seed_placement.placed:
        cands.append(seed_placement)
    if not locked:
        for pos in ("boss_push", "blue_turtle", "balanced"):
            cands.append(TacticalPlacer.place(map_data, list(units), posture=pos, has_flying=has_flying))
    elif not cands:
        cands.append(TacticalPlacer.place(map_data, list(units), posture="boss_push", has_flying=has_flying))

    best_pl = cands[0]
    base_key = _score_pl(best_pl)
    best_key = base_key
    evals_used = 1
    for pl in cands[1:]:
        if evals_used >= max(1, int(n_trials)):
            break
        key = _score_pl(pl)
        evals_used += 1
        if key > best_key:
            best_key = key
            best_pl = pl

    rng = random.Random(int(search_seed))
    all_tiles = list(map_data.tiles.values())
    budget = max(1, int(n_trials))
    while evals_used < budget:
        if best_key[0] == 1 and best_key[2] == 0:
            break
        placed_list = list(best_pl.placed)
        movable = [i for i, p in enumerate(placed_list) if (p.col, p.row) not in locked]
        if not movable:
            break
        if len(movable) >= 2 and rng.random() >= 0.60:
            i, j = rng.sample(movable, 2)
            pi, pj = placed_list[i], placed_list[j]
            ti = map_data.tiles.get((pi.col, pi.row))
            tj = map_data.tiles.get((pj.col, pj.row))
            if ti is None or tj is None or not (can_place_unit_on_tile(pi.unit, tj) and can_place_unit_on_tile(pj.unit, ti)):
                evals_used += 1
                continue
            others = [p for k, p in enumerate(placed_list) if k not in (i, j)]
            npi = TacticalPlacer.place_unit_at_cell(map_data, pi.unit, tj.col, tj.row, others, has_flying=has_flying)
            if npi is None:
                evals_used += 1
                continue
            npj = TacticalPlacer.place_unit_at_cell(map_data, pj.unit, ti.col, ti.row, others + [npi], has_flying=has_flying)
            if npj is None:
                evals_used += 1
                continue
            placed_list[i] = npi
            placed_list[j] = npj
        else:
            idx = rng.choice(movable)
            pu = placed_list[idx]
            occ = {(p.col, p.row) for j, p in enumerate(placed_list) if j != idx}
            legals = [t for t in all_tiles if (t.col, t.row) not in occ and can_place_unit_on_tile(pu.unit, t)]
            if not legals:
                evals_used += 1
                continue
            nt = rng.choice(legals)
            others = [p for j, p in enumerate(placed_list) if j != idx]
            new_pu = TacticalPlacer.place_unit_at_cell(map_data, pu.unit, nt.col, nt.row, others, has_flying=has_flying)
            if new_pu is None:
                evals_used += 1
                continue
            placed_list[idx] = new_pu

        cand_pl = TacticalPlacer.summarize_placements(map_data, placed_list)
        key = _score_pl(cand_pl)
        evals_used += 1
        if key > best_key:
            best_key = key
            best_pl = cand_pl

    return best_pl, {
        "cleared": bool(best_key[0] == 1),
        "dmg_ratio": round(float(best_key[1]), 4),
        "hp_damage": int(-best_key[2]),
        "evals_used": evals_used,
        "improved": bool(best_key > base_key),
    }
